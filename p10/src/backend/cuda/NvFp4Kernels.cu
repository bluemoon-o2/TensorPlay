// CUDA kernels for the narrow four-bit weight-only matrix-vector product.
//
// The weight is held as E2M1 codes, two per byte, together with one E4M3 scale
// per sixteen neighbouring codes along the reduction axis and one global float
// scale for the whole weight.  A decoded weight element is therefore
//
//     w[n, k] = e2m1(code[n, k]) * block_scale[n, k / 16] * global_scale
//
// which is the layout a per-block four-bit quantizer produces.  Decoding happens
// inside the kernel: the value is only ever needed next to the product it feeds,
// so materializing a wide form of the weight would move four times the bytes for
// no arithmetic gain.
//
// The schedule serves a short activation (a decode step), where the call is
// bound by weight bytes rather than by math: one warp owns an output row and
// walks the packed row in 16-byte loads, so a warp step covers 512 contiguous
// bytes of the weight.  Every activation row of the call is carried in
// registers, so the packed weight is decoded once and spent on all of them: a
// step that serves eight rows costs no more weight traffic than a step that
// serves one.  The activation is read eight values at a time, which keeps its
// load count an eighth of the code count.

#include "CUDAContext.h"
#include "CUDARuntime.h"
#include "Dispatcher.h"
#include "DType.h"
#include "Exception.h"
#include "Tensor.h"

#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_fp8.h>
#include <cuda_runtime.h>

#include <cstdint>

namespace tensorplay {
namespace cuda {
namespace {

// Codes sharing one block scale, and the widest activation the warp-per-row
// schedule is launched for.
constexpr int64_t kNvFp4BlockElems = 16;
constexpr int kNvFp4MaxRows = 16;
// Codes one lane consumes per step, so a warp step is 32 * 32 codes.
constexpr int kNvFp4CodesPerLane = 32;
constexpr int kNvFp4WarpsPerBlock = 8;
// Output columns one warp owns.  Each of them costs a packed weight stream but
// shares the activation load, so the factor trades registers for activation
// traffic.
constexpr int kNvFp4ColumnsPerWarp = 4;

// Magnitude of an E2M1 code: one sign bit, two exponent bits, one mantissa bit,
// with an exponent bias that puts the largest magnitude at six.
__device__ __forceinline__ float nvFp4Magnitude(int code) {
    const int exponent = code >> 1;
    const int mantissa = code & 1;
    if (exponent == 0) {
        return 0.5f * static_cast<float>(mantissa);
    }
    return ldexpf(1.0f + 0.5f * static_cast<float>(mantissa), exponent - 1);
}

// E4M3 block scale to float: four exponent bits biased by seven, three mantissa
// bits, and a subnormal range whose unit is 2^-9.
__device__ __forceinline__ float nvFp4BlockScale(uint8_t bits) {
    const int sign = (bits >> 7) & 1;
    const int exponent = (bits >> 3) & 15;
    const int mantissa = bits & 7;
    float value;
    if (exponent == 0) {
        value = static_cast<float>(mantissa) * (1.0f / 512.0f);
    } else {
        value = (1.0f + 0.125f * static_cast<float>(mantissa)) *
                exp2f(static_cast<float>(exponent) - 7.0f);
    }
    return sign ? -value : value;
}

// The low and the high half of a 32-bit word hold two neighbouring reduction
// positions.  Both are handed back as floats without touching memory: a wide
// value's top half is already a float, and a narrow one needs one shift or one
// conversion.  Staying in registers matters here because the same eight
// activation values are spent on every output column of the block.
template <bool kBFloat16>
__device__ __forceinline__ float lowHalf(uint32_t word) {
    if (kBFloat16) {
        return __uint_as_float((word & 0xffffu) << 16);
    }
    return __half2float(__ushort_as_half(static_cast<unsigned short>(word & 0xffffu)));
}

template <bool kBFloat16>
__device__ __forceinline__ float highHalf(uint32_t word) {
    if (kBFloat16) {
        return __uint_as_float(word & 0xffff0000u);
    }
    return __half2float(__ushort_as_half(static_cast<unsigned short>(word >> 16)));
}

template <bool kBFloat16>
__device__ __forceinline__ uint16_t storeResult(float value) {
    if (kBFloat16) {
        uint32_t bits = __float_as_uint(value);
        // Round to nearest even at the 16-bit boundary.
        bits += 0x7fffu + ((bits >> 16) & 1u);
        return static_cast<uint16_t>(bits >> 16);
    }
    return __half_as_ushort(__float2half(value));
}

template <bool kBFloat16, int kRows, int kCols>
__global__ void nvFp4GemvKernel(const uint16_t* __restrict__ x,
                                const uint8_t* __restrict__ packed,
                                const uint8_t* __restrict__ block_scales,
                                const float* __restrict__ global_scale,
                                uint16_t* __restrict__ out,
                                int64_t out_features,
                                int64_t reduction) {
    // Every code a byte can hold, with the sign bit applied, so the inner loop
    // turns a nibble into a value with one shared-memory read.
    __shared__ float magnitude[16];
    if (threadIdx.x < 16) {
        const int code = threadIdx.x;
        const float value = nvFp4Magnitude(code & 7);
        magnitude[code] = (code & 8) ? -value : value;
    }
    __syncthreads();

    const int lane = threadIdx.x & 31;
    const int warp = threadIdx.x >> 5;
    const int64_t column =
        (static_cast<int64_t>(blockIdx.x) * kNvFp4WarpsPerBlock + warp) * kCols;
    if (column >= out_features) {
        return;
    }
    // One word, read once per thread and served from cache for the rest of the
    // block's walks: the scale is uniform over the whole weight.
    const float global = __ldg(global_scale);

    const uint4* __restrict__ packed_row[kCols];
    const uint8_t* __restrict__ scale_row[kCols];
    #pragma unroll
    for (int c = 0; c < kCols; ++c) {
        const int64_t owner = (column + c < out_features) ? column + c : column;
        packed_row[c] = reinterpret_cast<const uint4*>(packed + owner * (reduction / 2));
        scale_row[c] = block_scales + owner * (reduction / kNvFp4BlockElems);
    }

    float accumulator[kCols][kRows];
    #pragma unroll
    for (int c = 0; c < kCols; ++c) {
        #pragma unroll
        for (int row = 0; row < kRows; ++row) {
            accumulator[c][row] = 0.0f;
        }
    }

    // A step covers 32 codes per lane, held as four 32-bit words.  One word is
    // eight codes, which is exactly eight reduction positions, so one aligned
    // 16-byte activation load per row pairs with it and serves every column the
    // warp owns -- that reuse is what keeps a multi-row step from paying the
    // activation once per column.
    constexpr int64_t kStep = kNvFp4CodesPerLane * 32;
    for (int64_t base = lane * kNvFp4CodesPerLane; base + kNvFp4CodesPerLane <= reduction;
         base += kStep) {
        uint32_t words[kCols][4];
        float scale_low[kCols];
        float scale_high[kCols];
        #pragma unroll
        for (int c = 0; c < kCols; ++c) {
            const uint4 raw = packed_row[c][base >> 5];
            words[c][0] = raw.x;
            words[c][1] = raw.y;
            words[c][2] = raw.z;
            words[c][3] = raw.w;
            // Eight bytes of a word share one block scale, so a step needs the
            // two scales its sixteen bytes fall into.
            const int64_t scale_index = base >> 4;
            scale_low[c] = nvFp4BlockScale(scale_row[c][scale_index]) * global;
            scale_high[c] = nvFp4BlockScale(scale_row[c][scale_index + 1]) * global;
        }

        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            // One row's eight reduction positions at a time: the same window
            // then serves every column the warp owns, and a wide batch does not
            // need a window per row resident at once.
            #pragma unroll
            for (int row = 0; row < kRows; ++row) {
                const uint4 packed_activation = *reinterpret_cast<const uint4*>(
                    x + static_cast<int64_t>(row) * reduction + base + 8 * i);
                float activation[8];
                activation[0] = lowHalf<kBFloat16>(packed_activation.x);
                activation[1] = highHalf<kBFloat16>(packed_activation.x);
                activation[2] = lowHalf<kBFloat16>(packed_activation.y);
                activation[3] = highHalf<kBFloat16>(packed_activation.y);
                activation[4] = lowHalf<kBFloat16>(packed_activation.z);
                activation[5] = highHalf<kBFloat16>(packed_activation.z);
                activation[6] = lowHalf<kBFloat16>(packed_activation.w);
                activation[7] = highHalf<kBFloat16>(packed_activation.w);

                #pragma unroll
                for (int c = 0; c < kCols; ++c) {
                    const float scale = (i < 2) ? scale_low[c] : scale_high[c];
                    const uint32_t word = words[c][i];
                    #pragma unroll
                    for (int b = 0; b < 4; ++b) {
                        const int code_byte = static_cast<int>((word >> (8 * b)) & 0xffu);
                        const float weight_low = magnitude[code_byte & 15] * scale;
                        const float weight_high = magnitude[code_byte >> 4] * scale;
                        accumulator[c][row] =
                            fmaf(activation[2 * b], weight_low, accumulator[c][row]);
                        accumulator[c][row] = fmaf(activation[2 * b + 1], weight_high,
                                                   accumulator[c][row]);
                    }
                }
            }
        }
    }

    // The row is reduced across the lanes that walked it before it is written.
    #pragma unroll
    for (int c = 0; c < kCols; ++c) {
        const int64_t owner = column + c;
        if (owner >= out_features) {
            continue;
        }
        #pragma unroll
        for (int row = 0; row < kRows; ++row) {
            float total = accumulator[c][row];
            #pragma unroll
            for (int offset = 16; offset > 0; offset >>= 1) {
                total += __shfl_down_sync(0xffffffffffffffffull, total, offset);
            }
            if (lane == 0) {
                out[static_cast<int64_t>(row) * out_features + owner] =
                    storeResult<kBFloat16>(total);
            }
        }
    }
}

template <bool kBFloat16, int kRows>
void launchNvFp4Rows(const uint16_t* x, const uint8_t* packed, const uint8_t* scales,
                     const float* global, uint16_t* out, int64_t out_features,
                     int64_t reduction, cudaStream_t stream) {
    constexpr int kCols = kNvFp4ColumnsPerWarp;
    const dim3 block(kNvFp4WarpsPerBlock * 32);
    const dim3 grid(static_cast<unsigned>(
        (out_features + kNvFp4WarpsPerBlock * kCols - 1) / (kNvFp4WarpsPerBlock * kCols)));
    nvFp4GemvKernel<kBFloat16, kRows, kCols><<<grid, block, 0, stream>>>(
        x, packed, scales, global, out, out_features, reduction);
}

template <bool kBFloat16>
void launchNvFp4Gemv(const uint16_t* x, const uint8_t* packed,
                     const uint8_t* scales, const float* global, uint16_t* out,
                     int64_t rows, int64_t out_features, int64_t reduction,
                     cudaStream_t stream) {
    switch (rows) {
        case 1:
            launchNvFp4Rows<kBFloat16, 1>(x, packed, scales, global, out,
                                            out_features, reduction, stream);
            return;
        case 2:
            launchNvFp4Rows<kBFloat16, 2>(x, packed, scales, global, out,
                                            out_features, reduction, stream);
            return;
        case 3:
            launchNvFp4Rows<kBFloat16, 3>(x, packed, scales, global, out,
                                            out_features, reduction, stream);
            return;
        case 4:
            launchNvFp4Rows<kBFloat16, 4>(x, packed, scales, global, out,
                                            out_features, reduction, stream);
            return;
        case 5:
            launchNvFp4Rows<kBFloat16, 5>(x, packed, scales, global, out,
                                            out_features, reduction, stream);
            return;
        case 6:
            launchNvFp4Rows<kBFloat16, 6>(x, packed, scales, global, out,
                                            out_features, reduction, stream);
            return;
        case 7:
            launchNvFp4Rows<kBFloat16, 7>(x, packed, scales, global, out,
                                            out_features, reduction, stream);
            return;
        case 8:
            launchNvFp4Rows<kBFloat16, 8>(x, packed, scales, global, out,
                                            out_features, reduction, stream);
            return;
        case 9:
            launchNvFp4Rows<kBFloat16, 9>(x, packed, scales, global, out,
                                            out_features, reduction, stream);
            return;
        case 10:
            launchNvFp4Rows<kBFloat16, 10>(x, packed, scales, global, out,
                                            out_features, reduction, stream);
            return;
        case 11:
            launchNvFp4Rows<kBFloat16, 11>(x, packed, scales, global, out,
                                            out_features, reduction, stream);
            return;
        case 12:
            launchNvFp4Rows<kBFloat16, 12>(x, packed, scales, global, out,
                                            out_features, reduction, stream);
            return;
        case 13:
            launchNvFp4Rows<kBFloat16, 13>(x, packed, scales, global, out,
                                            out_features, reduction, stream);
            return;
        case 14:
            launchNvFp4Rows<kBFloat16, 14>(x, packed, scales, global, out,
                                            out_features, reduction, stream);
            return;
        case 15:
            launchNvFp4Rows<kBFloat16, 15>(x, packed, scales, global, out,
                                            out_features, reduction, stream);
            return;
        default:
            launchNvFp4Rows<kBFloat16, 16>(x, packed, scales, global, out,
                                           out_features, reduction, stream);
            return;
    }
}

Tensor nvfp4Gemv(const Tensor& self, const Tensor& packed,
                 const Tensor& block_scales, const Tensor& global_scale) {
    TP_CHECK(self.dim() == 2, "nvfp4 gemv expects a 2-D activation");
    TP_CHECK(packed.dim() == 2, "nvfp4 gemv expects a 2-D packed weight");
    TP_CHECK(block_scales.dim() == 2, "nvfp4 gemv expects 2-D block scales");
    TP_CHECK(self.device().is_cuda() && packed.device().is_cuda() &&
                 block_scales.device().is_cuda() && global_scale.device().is_cuda(),
             "nvfp4 gemv expects CUDA tensors");
    TP_CHECK(packed.dtype() == DType::Byte, "nvfp4 gemv expects packed bytes");
    TP_CHECK(block_scales.dtype() == DType::Float8_e4m3fn,
             "nvfp4 gemv expects E4M3 block scales");
    TP_CHECK(global_scale.dtype() == DType::Float32 && global_scale.numel() == 1,
             "nvfp4 gemv expects a single float global scale");
    TP_CHECK(self.dtype() == DType::BFloat16 || self.dtype() == DType::Float16,
             "nvfp4 gemv expects a half-precision activation");
    TP_CHECK(self.size(1) == packed.size(1) * 2,
             "nvfp4 gemv packed weight does not match the reduction extent");
    TP_CHECK(self.size(1) == block_scales.size(1) * kNvFp4BlockElems,
             "nvfp4 gemv block scales do not match the reduction extent");
    TP_CHECK(self.size(0) >= 1 && self.size(0) <= kNvFp4MaxRows,
             "nvfp4 gemv serves between one and sixteen activation rows");
    TP_CHECK(self.size(1) % (kNvFp4CodesPerLane * 2) == 0,
             "nvfp4 gemv reduction extent must be a multiple of 64");

    const Tensor self_contig = self.contiguous();
    const Tensor packed_contig = packed.contiguous();
    const Tensor scales_contig = block_scales.contiguous();
    const Tensor global_contig = global_scale.contiguous();

    const int64_t rows = self_contig.size(0);
    const int64_t out_features = packed_contig.size(0);
    const int64_t reduction = self_contig.size(1);

    Tensor out = Tensor::empty({rows, out_features}, self_contig.dtype(),
                               self_contig.device());

    // The scale stays on the device: the kernel reads it, so the call never
    // waits for a word to travel back to the host.
    const float* global_ptr = static_cast<const float*>(global_contig.data_ptr());
    const uint16_t* x_ptr = reinterpret_cast<const uint16_t*>(self_contig.data_ptr());
    uint16_t* out_ptr = reinterpret_cast<uint16_t*>(out.data_ptr());
    const uint8_t* packed_ptr = static_cast<const uint8_t*>(packed_contig.data_ptr());
    const uint8_t* scales_ptr = reinterpret_cast<const uint8_t*>(scales_contig.data_ptr());
    cudaStream_t stream = getCurrentCUDAStream().stream();

    if (self_contig.dtype() == DType::BFloat16) {
        launchNvFp4Gemv<true>(x_ptr, packed_ptr, scales_ptr, global_ptr, out_ptr, rows,
                              out_features, reduction, stream);
    } else {
        launchNvFp4Gemv<false>(x_ptr, packed_ptr, scales_ptr, global_ptr, out_ptr, rows,
                               out_features, reduction, stream);
    }
    const cudaError_t status = cudaGetLastError();
    if (status != cudaSuccess) {
        TP_THROW(RuntimeError, cudaGetErrorString(status));
    }
    return out;
}

// ---------------------------------------------------------------------------
// Fast GPU NVFP4 pack & dequant kernels.
// ---------------------------------------------------------------------------

__device__ __forceinline__ uint8_t encodeE2M1Scalar(float value) {
    const uint8_t sign = (value < 0.0f) ? 8u : 0u;
    const float mag = fabsf(value);
    // Midpoints between [0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0]
    uint8_t code;
    if (mag <= 0.25f) code = 0u;
    else if (mag <= 0.75f) code = 1u;
    else if (mag <= 1.25f) code = 2u;
    else if (mag <= 1.75f) code = 3u;
    else if (mag <= 2.5f) code = 4u;
    else if (mag <= 3.5f) code = 5u;
    else if (mag <= 5.0f) code = 6u;
    else code = 7u;
    return static_cast<uint8_t>(code | sign);
}

template <typename SrcT>
__global__ void nvfp4BlockScalePass1Kernel(const SrcT* __restrict__ w,
                                           float* __restrict__ block_max_out,
                                           uint32_t* __restrict__ global_max_bits,
                                           int64_t num_blocks) {
    const int64_t b = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    float local_scale = 0.0f;
    if (b < num_blocks) {
        const SrcT* base = w + b * kNvFp4BlockElems;
        float amax = 0.0f;
#pragma unroll
        for (int i = 0; i < kNvFp4BlockElems; ++i) {
            amax = fmaxf(amax, fabsf(static_cast<float>(base[i])));
        }
        local_scale = fmaxf(amax / 6.0f, 1.17549435e-38f);
        block_max_out[b] = local_scale;
    }
    // Warp-reduce before a single atomicMax per warp.
    for (int offset = 16; offset > 0; offset >>= 1) {
        local_scale = fmaxf(local_scale,
                            __shfl_down_sync(0xffffffffffffffffull, local_scale, offset));
    }
    if ((threadIdx.x & 31) == 0 && local_scale > 0.0f) {
        atomicMax(global_max_bits, __float_as_uint(local_scale));
    }
}

template <typename SrcT>
__global__ void nvfp4PackPass2Kernel(const SrcT* __restrict__ w,
                                     const float* __restrict__ raw_scales,
                                     const float* __restrict__ global_scale,
                                     uint8_t* __restrict__ packed,
                                     uint8_t* __restrict__ e4m3_scales,
                                     int64_t num_blocks) {
    const int64_t b = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (b >= num_blocks) return;
    const float gscale = fmaxf(__ldg(global_scale), 1.17549435e-38f);
    const float norm_scale = raw_scales[b] / gscale;
    const __nv_fp8_storage_t s_bits =
        __nv_cvt_float_to_fp8(norm_scale, __NV_SATFINITE, __NV_E4M3);
    e4m3_scales[b] = static_cast<uint8_t>(s_bits);
    const float eff = fmaxf(nvFp4BlockScale(static_cast<uint8_t>(s_bits)) * gscale,
                            1.17549435e-38f);
    const float inv_eff = 1.0f / eff;

    const SrcT* src = w + b * kNvFp4BlockElems;
    uint8_t* dst = packed + b * (kNvFp4BlockElems / 2);
#pragma unroll
    for (int i = 0; i < kNvFp4BlockElems; i += 2) {
        const uint8_t lo = encodeE2M1Scalar(static_cast<float>(src[i]) * inv_eff);
        const uint8_t hi = encodeE2M1Scalar(static_cast<float>(src[i + 1]) * inv_eff);
        dst[i >> 1] = static_cast<uint8_t>((lo & 0x0Fu) | ((hi & 0x0Fu) << 4));
    }
}

std::tuple<Tensor, Tensor, Tensor> nvfp4PackCuda(const Tensor& weight) {
    TP_CHECK(weight.dim() == 2 && weight.device().is_cuda(),
             "_nvfp4_pack: expected 2-D CUDA weight");
    const int64_t N = weight.size(0);
    const int64_t K = weight.size(1);
    TP_CHECK(K % (2 * kNvFp4BlockElems) == 0,
             "_nvfp4_pack: K must be a multiple of 32");
    const Tensor w = weight.contiguous();
    const int64_t num_blocks = N * (K / kNvFp4BlockElems);
    Tensor packed = Tensor::empty({N, K / 2}, DType::UInt8, w.device());
    Tensor e4m3_scales =
        Tensor::empty({N, K / kNvFp4BlockElems}, DType::Float8_e4m3fn, w.device());
    Tensor global_scale = Tensor::zeros({1}, DType::Float32, w.device());
    if (num_blocks == 0) {
        return {packed, e4m3_scales, global_scale};
    }
    Tensor raw_scales = Tensor::empty({num_blocks}, DType::Float32, w.device());
    constexpr int kThreads = 256;
    const unsigned grid = static_cast<unsigned>((num_blocks + kThreads - 1) / kThreads);
    cudaStream_t stream = getCurrentCUDAStream().stream();

    auto launch = [&](auto tag) {
        using SrcT = decltype(tag);
        const auto* w_ptr = static_cast<const SrcT*>(w.data_ptr());
        nvfp4BlockScalePass1Kernel<SrcT><<<grid, kThreads, 0, stream>>>(
            w_ptr, raw_scales.data_ptr<float>(),
            reinterpret_cast<uint32_t*>(global_scale.data_ptr()), num_blocks);
        nvfp4PackPass2Kernel<SrcT><<<grid, kThreads, 0, stream>>>(
            w_ptr, raw_scales.data_ptr<float>(), global_scale.data_ptr<float>(),
            static_cast<uint8_t*>(packed.data_ptr()),
            static_cast<uint8_t*>(e4m3_scales.data_ptr()), num_blocks);
    };
    if (w.dtype() == DType::BFloat16) launch(tensorplay::BFloat16{});
    else if (w.dtype() == DType::Float16) launch(tensorplay::Half{});
    else {
        Tensor wf = w.dtype() == DType::Float32 ? w : w.to(DType::Float32).contiguous();
        const auto* w_ptr = static_cast<const float*>(wf.data_ptr());
        nvfp4BlockScalePass1Kernel<float><<<grid, kThreads, 0, stream>>>(
            w_ptr, raw_scales.data_ptr<float>(),
            reinterpret_cast<uint32_t*>(global_scale.data_ptr()), num_blocks);
        nvfp4PackPass2Kernel<float><<<grid, kThreads, 0, stream>>>(
            w_ptr, raw_scales.data_ptr<float>(), global_scale.data_ptr<float>(),
            static_cast<uint8_t*>(packed.data_ptr()),
            static_cast<uint8_t*>(e4m3_scales.data_ptr()), num_blocks);
    }
    const cudaError_t status = cudaGetLastError();
    if (status != cudaSuccess) {
        TP_THROW(RuntimeError, cudaGetErrorString(status));
    }
    return {packed, e4m3_scales, global_scale};
}

template <typename OutT>
__global__ void nvfp4DequantKernel(const uint8_t* __restrict__ packed,
                                   const uint8_t* __restrict__ e4m3_scales,
                                   const float* __restrict__ global_scale,
                                   OutT* __restrict__ out,
                                   int64_t num_blocks) {
    __shared__ float lut[16];
    if (threadIdx.x < 16) {
        const int code = threadIdx.x;
        const float mag = nvFp4Magnitude(code & 7);
        lut[code] = (code & 8) ? -mag : mag;
    }
    __syncthreads();

    const int64_t b = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (b >= num_blocks) return;
    const float eff = nvFp4BlockScale(e4m3_scales[b]) * __ldg(global_scale);
    const uint2 raw = reinterpret_cast<const uint2*>(packed)[b];
    const uint32_t words[2] = {raw.x, raw.y};
    if constexpr (sizeof(OutT) == 2) {
        OutT vals[16];
#pragma unroll
        for (int w = 0; w < 2; ++w) {
            const uint32_t word = words[w];
#pragma unroll
            for (int i = 0; i < 4; ++i) {
                const uint8_t byte = static_cast<uint8_t>((word >> (8 * i)) & 0xffu);
                vals[w * 8 + i * 2 + 0] = static_cast<OutT>(lut[byte & 0x0Fu] * eff);
                vals[w * 8 + i * 2 + 1] = static_cast<OutT>(lut[byte >> 4] * eff);
            }
        }
        const uint4* src_u4 = reinterpret_cast<const uint4*>(vals);
        uint4* dst_u4 = reinterpret_cast<uint4*>(out) + b * 2;
        dst_u4[0] = src_u4[0];
        dst_u4[1] = src_u4[1];
    } else {
        OutT* dst = out + b * kNvFp4BlockElems;
#pragma unroll
        for (int w = 0; w < 2; ++w) {
            const uint32_t word = words[w];
#pragma unroll
            for (int i = 0; i < 4; ++i) {
                const uint8_t byte = static_cast<uint8_t>((word >> (8 * i)) & 0xffu);
                dst[w * 8 + i * 2 + 0] = static_cast<OutT>(lut[byte & 0x0Fu] * eff);
                dst[w * 8 + i * 2 + 1] = static_cast<OutT>(lut[byte >> 4] * eff);
            }
        }
    }
}

Tensor nvfp4DequantCuda(const Tensor& packed, const Tensor& block_scales,
                        const Tensor& global_scale, int64_t out_dtype_code) {
    TP_CHECK(packed.dim() == 2 && block_scales.dim() == 2 && packed.device().is_cuda(),
             "_nvfp4_dequant: expected 2-D CUDA tensors");
    const int64_t N = packed.size(0);
    const int64_t K = packed.size(1) * 2;
    DType out_dtype = DType::Float32;
    if (out_dtype_code == 1) out_dtype = DType::Float16;
    else if (out_dtype_code == 2) out_dtype = DType::BFloat16;
    Tensor out = Tensor::empty({N, K}, out_dtype, packed.device());
    const int64_t num_blocks = N * (K / kNvFp4BlockElems);
    if (num_blocks == 0) return out;
    const Tensor p_c = packed.contiguous();
    const Tensor s_c = block_scales.contiguous();
    const Tensor g_c = global_scale.contiguous();
    constexpr int kThreads = 256;
    const unsigned grid = static_cast<unsigned>((num_blocks + kThreads - 1) / kThreads);
    cudaStream_t stream = getCurrentCUDAStream().stream();
    if (out_dtype == DType::BFloat16) {
        nvfp4DequantKernel<tensorplay::BFloat16><<<grid, kThreads, 0, stream>>>(
            static_cast<const uint8_t*>(p_c.data_ptr()),
            static_cast<const uint8_t*>(s_c.data_ptr()),
            g_c.data_ptr<float>(),
            static_cast<tensorplay::BFloat16*>(out.data_ptr()), num_blocks);
    } else if (out_dtype == DType::Float16) {
        nvfp4DequantKernel<tensorplay::Half><<<grid, kThreads, 0, stream>>>(
            static_cast<const uint8_t*>(p_c.data_ptr()),
            static_cast<const uint8_t*>(s_c.data_ptr()),
            g_c.data_ptr<float>(),
            static_cast<tensorplay::Half*>(out.data_ptr()), num_blocks);
    } else {
        nvfp4DequantKernel<float><<<grid, kThreads, 0, stream>>>(
            static_cast<const uint8_t*>(p_c.data_ptr()),
            static_cast<const uint8_t*>(s_c.data_ptr()),
            g_c.data_ptr<float>(),
            out.data_ptr<float>(), num_blocks);
    }
    const cudaError_t status = cudaGetLastError();
    if (status != cudaSuccess) {
        TP_THROW(RuntimeError, cudaGetErrorString(status));
    }
    return out;
}

// ---------------------------------------------------------------------------
// Native CUDA MXFP4 (E2M1 + E8M0), MXFP8 (E4M3 + E8M0), and NF4 kernels
// ---------------------------------------------------------------------------

__device__ __forceinline__ uint8_t encodeE8M0(float amax, float max_normal) {
    const float ratio = fmaxf(amax / max_normal, ldexpf(1.0f, -126));
    const int biased = static_cast<int>(ceilf(log2f(ratio))) + 127;
    const int clamped = biased < 1 ? 1 : (biased > 254 ? 254 : biased);
    return static_cast<uint8_t>(clamped);
}

__device__ __forceinline__ float decodeE8M0(uint8_t e8m0) {
    return __uint_as_float(static_cast<uint32_t>(e8m0) << 23);
}

// QLoRA NormalFloat4 16-level codebook and midpoints.
__device__ __constant__ float kNf4Levels[16] = {
    -1.0f,
    -0.6961928009986877f,
    -0.5250730514526367f,
    -0.39491748809814453f,
    -0.28444138169288635f,
    -0.18477343022823334f,
    -0.09105003625154495f,
    0.0f,
    0.07958029955625534f,
    0.16093020141124725f,
    0.24611230194568634f,
    0.33791524171829224f,
    0.44070982933044434f,
    0.5626170039176941f,
    0.7229568362236023f,
    1.0f,
};

__device__ __constant__ float kNf4Midpoints[15] = {
    -0.8480964004993439f,
    -0.6106329262256622f,
    -0.4599952697753906f,
    -0.33967943489551544f,
    -0.23460740596055984f,
    -0.13791173323988914f,
    -0.045525018125772476f,
    0.03979014977812767f,
    0.1202552504837513f,
    0.2035212516784668f,
    0.2920137718319893f,
    0.3893125355243683f,
    0.5016634166240692f,
    0.6427869200706482f,
    0.8614784181118011f,
};

__device__ __forceinline__ uint8_t encodeNf4Scalar(float norm_val) {
    // 4-step binary search across the 15 sorted midpoints.
    int lo = 0;
    int hi = 15;
    #pragma unroll
    for (int step = 0; step < 4; ++step) {
        int mid = (lo + hi) >> 1;
        if (norm_val > kNf4Midpoints[mid]) {
            lo = mid + 1;
        } else {
            hi = mid;
        }
    }
    return static_cast<uint8_t>(lo);
}

// --- MXFP4 pack / dequant / gemv ---

template <typename SrcT>
__global__ void mxfp4PackKernel(const SrcT* __restrict__ w,
                                uint8_t* __restrict__ packed,
                                uint8_t* __restrict__ e8m0_out,
                                int64_t num_blocks,
                                int block_size) {
    const int64_t b = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (b >= num_blocks) return;
    const SrcT* src = w + b * static_cast<int64_t>(block_size);
    float amax = 0.0f;
    for (int i = 0; i < block_size; ++i) {
        amax = fmaxf(amax, fabsf(static_cast<float>(src[i])));
    }
    const uint8_t e8 = encodeE8M0(amax, 6.0f);
    e8m0_out[b] = e8;
    const float inv_scale = 1.0f / decodeE8M0(e8);
    uint8_t* dst = packed + b * static_cast<int64_t>(block_size >> 1);
    for (int i = 0; i < block_size; i += 2) {
        const uint8_t lo = encodeE2M1Scalar(static_cast<float>(src[i]) * inv_scale);
        const uint8_t hi = encodeE2M1Scalar(static_cast<float>(src[i + 1]) * inv_scale);
        dst[i >> 1] = static_cast<uint8_t>((lo & 0x0Fu) | ((hi & 0x0Fu) << 4));
    }
}

template <typename OutT>
__global__ void mxfp4DequantKernel(const uint8_t* __restrict__ packed,
                                   const uint8_t* __restrict__ e8m0,
                                   OutT* __restrict__ out,
                                   int64_t num_bytes,
                                   int half_bs) {
    __shared__ float lut[16];
    if (threadIdx.x < 16) {
        const int code = threadIdx.x;
        const float mag = nvFp4Magnitude(code & 7);
        lut[code] = (code & 8) ? -mag : mag;
    }
    __syncthreads();
    const int64_t idx = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (idx >= num_bytes) return;
    const float scale = decodeE8M0(e8m0[idx / half_bs]);
    const uint8_t byte = packed[idx];
    out[idx * 2 + 0] = static_cast<OutT>(lut[byte & 0x0Fu] * scale);
    out[idx * 2 + 1] = static_cast<OutT>(lut[byte >> 4] * scale);
}

template <bool kBFloat16, int kRows, int kCols>
__global__ void mxfp4GemvKernel(const uint16_t* __restrict__ x,
                                const uint8_t* __restrict__ packed,
                                const uint8_t* __restrict__ e8m0,
                                uint16_t* __restrict__ out,
                                int64_t out_features,
                                int64_t reduction,
                                int block_size) {
    __shared__ float magnitude[16];
    if (threadIdx.x < 16) {
        const int code = threadIdx.x;
        const float value = nvFp4Magnitude(code & 7);
        magnitude[code] = (code & 8) ? -value : value;
    }
    __syncthreads();

    const int lane = threadIdx.x & 31;
    const int warp = threadIdx.x >> 5;
    const int64_t column =
        (static_cast<int64_t>(blockIdx.x) * kNvFp4WarpsPerBlock + warp) * kCols;
    if (column >= out_features) return;

    const int64_t blocks_per_row = reduction / block_size;
    const uint4* __restrict__ packed_row[kCols];
    const uint8_t* __restrict__ scale_row[kCols];
    #pragma unroll
    for (int c = 0; c < kCols; ++c) {
        const int64_t owner = (column + c < out_features) ? column + c : column;
        packed_row[c] = reinterpret_cast<const uint4*>(packed + owner * (reduction / 2));
        scale_row[c] = e8m0 + owner * blocks_per_row;
    }

    float accumulator[kCols][kRows];
    #pragma unroll
    for (int c = 0; c < kCols; ++c) {
        #pragma unroll
        for (int row = 0; row < kRows; ++row) {
            accumulator[c][row] = 0.0f;
        }
    }

    constexpr int64_t kStep = kNvFp4CodesPerLane * 32;
    for (int64_t base = lane * kNvFp4CodesPerLane; base + kNvFp4CodesPerLane <= reduction;
         base += kStep) {
        uint32_t words[kCols][4];
        float scale_low[kCols];
        float scale_high[kCols];
        const int64_t sb0 = base / block_size;
        const int64_t sb1 = (base + 16) / block_size;
        #pragma unroll
        for (int c = 0; c < kCols; ++c) {
            const uint4 raw = packed_row[c][base >> 5];
            words[c][0] = raw.x;
            words[c][1] = raw.y;
            words[c][2] = raw.z;
            words[c][3] = raw.w;
            scale_low[c] = decodeE8M0(scale_row[c][sb0]);
            scale_high[c] = (sb1 == sb0) ? scale_low[c] : decodeE8M0(scale_row[c][sb1]);
        }

        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            #pragma unroll
            for (int row = 0; row < kRows; ++row) {
                const uint4 packed_activation = *reinterpret_cast<const uint4*>(
                    x + static_cast<int64_t>(row) * reduction + base + 8 * i);
                float activation[8];
                activation[0] = lowHalf<kBFloat16>(packed_activation.x);
                activation[1] = highHalf<kBFloat16>(packed_activation.x);
                activation[2] = lowHalf<kBFloat16>(packed_activation.y);
                activation[3] = highHalf<kBFloat16>(packed_activation.y);
                activation[4] = lowHalf<kBFloat16>(packed_activation.z);
                activation[5] = highHalf<kBFloat16>(packed_activation.z);
                activation[6] = lowHalf<kBFloat16>(packed_activation.w);
                activation[7] = highHalf<kBFloat16>(packed_activation.w);

                #pragma unroll
                for (int c = 0; c < kCols; ++c) {
                    const float scale = (i < 2) ? scale_low[c] : scale_high[c];
                    const uint32_t word = words[c][i];
                    #pragma unroll
                    for (int b = 0; b < 4; ++b) {
                        const int code_byte = static_cast<int>((word >> (8 * b)) & 0xffu);
                        accumulator[c][row] =
                            fmaf(activation[2 * b], magnitude[code_byte & 15] * scale, accumulator[c][row]);
                        accumulator[c][row] =
                            fmaf(activation[2 * b + 1], magnitude[code_byte >> 4] * scale, accumulator[c][row]);
                    }
                }
            }
        }
    }

    #pragma unroll
    for (int c = 0; c < kCols; ++c) {
        const int64_t owner = column + c;
        if (owner >= out_features) continue;
        #pragma unroll
        for (int row = 0; row < kRows; ++row) {
            float total = accumulator[c][row];
            #pragma unroll
            for (int offset = 16; offset > 0; offset >>= 1) {
                total += __shfl_down_sync(0xffffffffffffffffull, total, offset);
            }
            if (lane == 0) {
                out[static_cast<int64_t>(row) * out_features + owner] =
                    storeResult<kBFloat16>(total);
            }
        }
    }
}

template <bool kBFloat16, int kRows>
void launchMxFp4Rows(const uint16_t* x, const uint8_t* packed, const uint8_t* e8m0,
                     uint16_t* out, int64_t out_features, int64_t reduction,
                     int block_size, cudaStream_t stream) {
    constexpr int kCols = kNvFp4ColumnsPerWarp;
    const dim3 block(kNvFp4WarpsPerBlock * 32);
    const dim3 grid(static_cast<unsigned>(
        (out_features + kNvFp4WarpsPerBlock * kCols - 1) / (kNvFp4WarpsPerBlock * kCols)));
    mxfp4GemvKernel<kBFloat16, kRows, kCols><<<grid, block, 0, stream>>>(
        x, packed, e8m0, out, out_features, reduction, block_size);
}

template <bool kBFloat16>
void launchMxFp4Gemv(const uint16_t* x, const uint8_t* packed, const uint8_t* e8m0,
                     uint16_t* out, int64_t rows, int64_t out_features,
                     int64_t reduction, int block_size, cudaStream_t stream) {
    switch (rows) {
        case 1: launchMxFp4Rows<kBFloat16, 1>(x, packed, e8m0, out, out_features, reduction, block_size, stream); return;
        case 2: launchMxFp4Rows<kBFloat16, 2>(x, packed, e8m0, out, out_features, reduction, block_size, stream); return;
        case 3: launchMxFp4Rows<kBFloat16, 3>(x, packed, e8m0, out, out_features, reduction, block_size, stream); return;
        case 4: launchMxFp4Rows<kBFloat16, 4>(x, packed, e8m0, out, out_features, reduction, block_size, stream); return;
        case 5: launchMxFp4Rows<kBFloat16, 5>(x, packed, e8m0, out, out_features, reduction, block_size, stream); return;
        case 6: launchMxFp4Rows<kBFloat16, 6>(x, packed, e8m0, out, out_features, reduction, block_size, stream); return;
        case 7: launchMxFp4Rows<kBFloat16, 7>(x, packed, e8m0, out, out_features, reduction, block_size, stream); return;
        case 8: launchMxFp4Rows<kBFloat16, 8>(x, packed, e8m0, out, out_features, reduction, block_size, stream); return;
        case 9: launchMxFp4Rows<kBFloat16, 9>(x, packed, e8m0, out, out_features, reduction, block_size, stream); return;
        case 10: launchMxFp4Rows<kBFloat16, 10>(x, packed, e8m0, out, out_features, reduction, block_size, stream); return;
        case 11: launchMxFp4Rows<kBFloat16, 11>(x, packed, e8m0, out, out_features, reduction, block_size, stream); return;
        case 12: launchMxFp4Rows<kBFloat16, 12>(x, packed, e8m0, out, out_features, reduction, block_size, stream); return;
        case 13: launchMxFp4Rows<kBFloat16, 13>(x, packed, e8m0, out, out_features, reduction, block_size, stream); return;
        case 14: launchMxFp4Rows<kBFloat16, 14>(x, packed, e8m0, out, out_features, reduction, block_size, stream); return;
        case 15: launchMxFp4Rows<kBFloat16, 15>(x, packed, e8m0, out, out_features, reduction, block_size, stream); return;
        default: launchMxFp4Rows<kBFloat16, 16>(x, packed, e8m0, out, out_features, reduction, block_size, stream); return;
    }
}

std::tuple<Tensor, Tensor> mxfp4PackCuda(const Tensor& weight, int64_t block_size) {
    TP_CHECK(weight.dim() == 2 && weight.device().is_cuda(),
             "_mxfp4_pack: expected 2-D CUDA weight");
    const int64_t N = weight.size(0);
    const int64_t K = weight.size(1);
    TP_CHECK(block_size > 0 && (block_size % 2) == 0 && (K % block_size) == 0,
             "_mxfp4_pack: K must be a multiple of even block_size");
    const Tensor w = weight.contiguous();
    const int64_t num_blocks = N * (K / block_size);
    Tensor packed = Tensor::empty({N, K / 2}, DType::UInt8, w.device());
    Tensor e8m0 = Tensor::empty({N, K / block_size}, DType::UInt8, w.device());
    if (num_blocks == 0) return {packed, e8m0};
    constexpr int kThreads = 256;
    const unsigned grid = static_cast<unsigned>((num_blocks + kThreads - 1) / kThreads);
    cudaStream_t stream = getCurrentCUDAStream().stream();
    if (w.dtype() == DType::BFloat16) {
        mxfp4PackKernel<tensorplay::BFloat16><<<grid, kThreads, 0, stream>>>(
            static_cast<const tensorplay::BFloat16*>(w.data_ptr()),
            static_cast<uint8_t*>(packed.data_ptr()),
            static_cast<uint8_t*>(e8m0.data_ptr()),
            num_blocks, static_cast<int>(block_size));
    } else if (w.dtype() == DType::Float16) {
        mxfp4PackKernel<tensorplay::Half><<<grid, kThreads, 0, stream>>>(
            static_cast<const tensorplay::Half*>(w.data_ptr()),
            static_cast<uint8_t*>(packed.data_ptr()),
            static_cast<uint8_t*>(e8m0.data_ptr()),
            num_blocks, static_cast<int>(block_size));
    } else {
        Tensor wf = w.dtype() == DType::Float32 ? w : w.to(DType::Float32).contiguous();
        mxfp4PackKernel<float><<<grid, kThreads, 0, stream>>>(
            wf.data_ptr<float>(),
            static_cast<uint8_t*>(packed.data_ptr()),
            static_cast<uint8_t*>(e8m0.data_ptr()),
            num_blocks, static_cast<int>(block_size));
    }
    const cudaError_t status = cudaGetLastError();
    if (status != cudaSuccess) TP_THROW(RuntimeError, cudaGetErrorString(status));
    return {packed, e8m0};
}

Tensor mxfp4DequantCuda(const Tensor& packed, const Tensor& e8m0,
                        int64_t block_size, int64_t out_dtype_code) {
    TP_CHECK(packed.dim() == 2 && e8m0.dim() == 2 && packed.device().is_cuda(),
             "_mxfp4_dequant: expected 2-D CUDA tensors");
    const int64_t N = packed.size(0);
    const int64_t K = packed.size(1) * 2;
    TP_CHECK(block_size > 0 && (block_size % 2) == 0 && (K % block_size) == 0,
             "_mxfp4_dequant: invalid block_size");
    DType out_dtype = (out_dtype_code == 1) ? DType::Float16
                    : (out_dtype_code == 2) ? DType::BFloat16
                    : DType::Float32;
    Tensor out = Tensor::empty({N, K}, out_dtype, packed.device());
    const int64_t num_bytes = N * (K / 2);
    if (num_bytes == 0) return out;
    const Tensor p_c = packed.contiguous();
    const Tensor s_c = e8m0.contiguous();
    constexpr int kThreads = 256;
    const unsigned grid = static_cast<unsigned>((num_bytes + kThreads - 1) / kThreads);
    cudaStream_t stream = getCurrentCUDAStream().stream();
    const int half_bs = static_cast<int>(block_size >> 1);
    if (out_dtype == DType::BFloat16) {
        mxfp4DequantKernel<tensorplay::BFloat16><<<grid, kThreads, 0, stream>>>(
            static_cast<const uint8_t*>(p_c.data_ptr()),
            static_cast<const uint8_t*>(s_c.data_ptr()),
            static_cast<tensorplay::BFloat16*>(out.data_ptr()),
            num_bytes, half_bs);
    } else if (out_dtype == DType::Float16) {
        mxfp4DequantKernel<tensorplay::Half><<<grid, kThreads, 0, stream>>>(
            static_cast<const uint8_t*>(p_c.data_ptr()),
            static_cast<const uint8_t*>(s_c.data_ptr()),
            static_cast<tensorplay::Half*>(out.data_ptr()),
            num_bytes, half_bs);
    } else {
        mxfp4DequantKernel<float><<<grid, kThreads, 0, stream>>>(
            static_cast<const uint8_t*>(p_c.data_ptr()),
            static_cast<const uint8_t*>(s_c.data_ptr()),
            out.data_ptr<float>(),
            num_bytes, half_bs);
    }
    const cudaError_t status = cudaGetLastError();
    if (status != cudaSuccess) TP_THROW(RuntimeError, cudaGetErrorString(status));
    return out;
}

Tensor mxfp4GemvCuda(const Tensor& x, const Tensor& packed, const Tensor& e8m0,
                     int64_t block_size) {
    TP_CHECK(x.dim() == 2 && packed.dim() == 2 && e8m0.dim() == 2,
             "_mxfp4_gemv: expected 2-D tensors");
    TP_CHECK(x.device().is_cuda() && packed.device().is_cuda() && e8m0.device().is_cuda(),
             "_mxfp4_gemv: expected CUDA tensors");
    TP_CHECK(x.dtype() == DType::BFloat16 || x.dtype() == DType::Float16,
             "_mxfp4_gemv: activation must be bfloat16 or float16");
    TP_CHECK(x.size(0) >= 1 && x.size(0) <= kNvFp4MaxRows,
             "_mxfp4_gemv: M must be in [1, 16]");
    TP_CHECK(x.size(1) == packed.size(1) * 2 && (x.size(1) % 64) == 0,
             "_mxfp4_gemv: K must match packed weight and be a multiple of 64");
    TP_CHECK(block_size >= 16 && (block_size % 16) == 0 && (x.size(1) % block_size) == 0,
             "_mxfp4_gemv: block_size must be a multiple of 16 dividing K");
    const Tensor xc = x.contiguous();
    const Tensor pc = packed.contiguous();
    const Tensor sc = e8m0.contiguous();
    Tensor out = Tensor::empty({xc.size(0), pc.size(0)}, xc.dtype(), xc.device());
    cudaStream_t stream = getCurrentCUDAStream().stream();
    if (xc.dtype() == DType::BFloat16) {
        launchMxFp4Gemv<true>(reinterpret_cast<const uint16_t*>(xc.data_ptr()),
                              static_cast<const uint8_t*>(pc.data_ptr()),
                              static_cast<const uint8_t*>(sc.data_ptr()),
                              reinterpret_cast<uint16_t*>(out.data_ptr()),
                              xc.size(0), pc.size(0), xc.size(1),
                              static_cast<int>(block_size), stream);
    } else {
        launchMxFp4Gemv<false>(reinterpret_cast<const uint16_t*>(xc.data_ptr()),
                               static_cast<const uint8_t*>(pc.data_ptr()),
                               static_cast<const uint8_t*>(sc.data_ptr()),
                               reinterpret_cast<uint16_t*>(out.data_ptr()),
                               xc.size(0), pc.size(0), xc.size(1),
                               static_cast<int>(block_size), stream);
    }
    const cudaError_t status = cudaGetLastError();
    if (status != cudaSuccess) TP_THROW(RuntimeError, cudaGetErrorString(status));
    return out;
}

// --- MXFP8 pack / dequant / gemv ---

template <typename SrcT>
__global__ void mxfp8PackKernel(const SrcT* __restrict__ w,
                                uint8_t* __restrict__ qdata,
                                uint8_t* __restrict__ e8m0_out,
                                int64_t num_blocks,
                                int block_size) {
    const int64_t b = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (b >= num_blocks) return;
    const SrcT* src = w + b * static_cast<int64_t>(block_size);
    float amax = 0.0f;
    for (int i = 0; i < block_size; ++i) {
        amax = fmaxf(amax, fabsf(static_cast<float>(src[i])));
    }
    const uint8_t e8 = encodeE8M0(amax, 448.0f);
    e8m0_out[b] = e8;
    const float inv_scale = 1.0f / decodeE8M0(e8);
    uint8_t* dst = qdata + b * static_cast<int64_t>(block_size);
    for (int i = 0; i < block_size; ++i) {
        const float scaled = fminf(fmaxf(static_cast<float>(src[i]) * inv_scale, -448.0f), 448.0f);
        dst[i] = static_cast<uint8_t>(__nv_cvt_float_to_fp8(scaled, __NV_SATFINITE, __NV_E4M3));
    }
}

template <typename OutT>
__global__ void mxfp8DequantKernel(const uint8_t* __restrict__ qdata,
                                   const uint8_t* __restrict__ e8m0,
                                   OutT* __restrict__ out,
                                   int64_t num_elems,
                                   int block_size) {
    __shared__ float fp8_lut[256];
    if (threadIdx.x < 256) {
        fp8_lut[threadIdx.x] = nvFp4BlockScale(static_cast<uint8_t>(threadIdx.x));
    }
    __syncthreads();
    const int64_t idx = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (idx >= num_elems) return;
    const float scale = decodeE8M0(e8m0[idx / block_size]);
    out[idx] = static_cast<OutT>(fp8_lut[qdata[idx]] * scale);
}

template <bool kBFloat16, int kRows, int kCols>
__global__ void mxfp8GemvKernel(const uint16_t* __restrict__ x,
                                const uint8_t* __restrict__ qdata,
                                const uint8_t* __restrict__ e8m0,
                                uint16_t* __restrict__ out,
                                int64_t out_features,
                                int64_t reduction,
                                int block_size) {
    __shared__ float fp8_lut[256];
    if (threadIdx.x < 256) {
        fp8_lut[threadIdx.x] = nvFp4BlockScale(static_cast<uint8_t>(threadIdx.x));
    }
    __syncthreads();

    const int lane = threadIdx.x & 31;
    const int warp = threadIdx.x >> 5;
    const int64_t column =
        (static_cast<int64_t>(blockIdx.x) * kNvFp4WarpsPerBlock + warp) * kCols;
    if (column >= out_features) return;

    const int64_t blocks_per_row = reduction / block_size;
    const uint4* __restrict__ q_row[kCols];
    const uint8_t* __restrict__ s_row[kCols];
    #pragma unroll
    for (int c = 0; c < kCols; ++c) {
        const int64_t owner = (column + c < out_features) ? column + c : column;
        q_row[c] = reinterpret_cast<const uint4*>(qdata + owner * reduction);
        s_row[c] = e8m0 + owner * blocks_per_row;
    }

    float accumulator[kCols][kRows];
    #pragma unroll
    for (int c = 0; c < kCols; ++c) {
        #pragma unroll
        for (int row = 0; row < kRows; ++row) {
            accumulator[c][row] = 0.0f;
        }
    }

    // Each lane consumes 16 FP8 weights per step (1 x uint4 = 16 bytes),
    // paired with 2 x uint4 activation loads (16 half-precision values).
    constexpr int64_t kCodesPerLane = 16;
    constexpr int64_t kStep = kCodesPerLane * 32;
    for (int64_t base = lane * kCodesPerLane; base + kCodesPerLane <= reduction;
         base += kStep) {
        uint32_t words[kCols][4];
        float scales[kCols];
        const int64_t sb = base / block_size;
        #pragma unroll
        for (int c = 0; c < kCols; ++c) {
            const uint4 raw = q_row[c][base >> 4];
            words[c][0] = raw.x;
            words[c][1] = raw.y;
            words[c][2] = raw.z;
            words[c][3] = raw.w;
            scales[c] = decodeE8M0(s_row[c][sb]);
        }

        #pragma unroll
        for (int half_idx = 0; half_idx < 2; ++half_idx) {
            #pragma unroll
            for (int row = 0; row < kRows; ++row) {
                const uint4 act_u4 = *reinterpret_cast<const uint4*>(
                    x + static_cast<int64_t>(row) * reduction + base + 8 * half_idx);
                float act[8];
                act[0] = lowHalf<kBFloat16>(act_u4.x);
                act[1] = highHalf<kBFloat16>(act_u4.x);
                act[2] = lowHalf<kBFloat16>(act_u4.y);
                act[3] = highHalf<kBFloat16>(act_u4.y);
                act[4] = lowHalf<kBFloat16>(act_u4.z);
                act[5] = highHalf<kBFloat16>(act_u4.z);
                act[6] = lowHalf<kBFloat16>(act_u4.w);
                act[7] = highHalf<kBFloat16>(act_u4.w);

                #pragma unroll
                for (int c = 0; c < kCols; ++c) {
                    const float sc = scales[c];
                    const uint32_t w0 = words[c][2 * half_idx + 0];
                    const uint32_t w1 = words[c][2 * half_idx + 1];
                    #pragma unroll
                    for (int b = 0; b < 4; ++b) {
                        accumulator[c][row] = fmaf(
                            act[b], fp8_lut[(w0 >> (8 * b)) & 0xffu] * sc, accumulator[c][row]);
                        accumulator[c][row] = fmaf(
                            act[4 + b], fp8_lut[(w1 >> (8 * b)) & 0xffu] * sc, accumulator[c][row]);
                    }
                }
            }
        }
    }

    #pragma unroll
    for (int c = 0; c < kCols; ++c) {
        const int64_t owner = column + c;
        if (owner >= out_features) continue;
        #pragma unroll
        for (int row = 0; row < kRows; ++row) {
            float total = accumulator[c][row];
            #pragma unroll
            for (int offset = 16; offset > 0; offset >>= 1) {
                total += __shfl_down_sync(0xffffffffffffffffull, total, offset);
            }
            if (lane == 0) {
                out[static_cast<int64_t>(row) * out_features + owner] =
                    storeResult<kBFloat16>(total);
            }
        }
    }
}

template <bool kBFloat16, int kRows>
void launchMxFp8Rows(const uint16_t* x, const uint8_t* qdata, const uint8_t* e8m0,
                     uint16_t* out, int64_t out_features, int64_t reduction,
                     int block_size, cudaStream_t stream) {
    constexpr int kCols = kNvFp4ColumnsPerWarp;
    const dim3 block(kNvFp4WarpsPerBlock * 32);
    const dim3 grid(static_cast<unsigned>(
        (out_features + kNvFp4WarpsPerBlock * kCols - 1) / (kNvFp4WarpsPerBlock * kCols)));
    mxfp8GemvKernel<kBFloat16, kRows, kCols><<<grid, block, 0, stream>>>(
        x, qdata, e8m0, out, out_features, reduction, block_size);
}

template <bool kBFloat16>
void launchMxFp8Gemv(const uint16_t* x, const uint8_t* qdata, const uint8_t* e8m0,
                     uint16_t* out, int64_t rows, int64_t out_features,
                     int64_t reduction, int block_size, cudaStream_t stream) {
    switch (rows) {
        case 1: launchMxFp8Rows<kBFloat16, 1>(x, qdata, e8m0, out, out_features, reduction, block_size, stream); return;
        case 2: launchMxFp8Rows<kBFloat16, 2>(x, qdata, e8m0, out, out_features, reduction, block_size, stream); return;
        case 3: launchMxFp8Rows<kBFloat16, 3>(x, qdata, e8m0, out, out_features, reduction, block_size, stream); return;
        case 4: launchMxFp8Rows<kBFloat16, 4>(x, qdata, e8m0, out, out_features, reduction, block_size, stream); return;
        case 5: launchMxFp8Rows<kBFloat16, 5>(x, qdata, e8m0, out, out_features, reduction, block_size, stream); return;
        case 6: launchMxFp8Rows<kBFloat16, 6>(x, qdata, e8m0, out, out_features, reduction, block_size, stream); return;
        case 7: launchMxFp8Rows<kBFloat16, 7>(x, qdata, e8m0, out, out_features, reduction, block_size, stream); return;
        case 8: launchMxFp8Rows<kBFloat16, 8>(x, qdata, e8m0, out, out_features, reduction, block_size, stream); return;
        case 9: launchMxFp8Rows<kBFloat16, 9>(x, qdata, e8m0, out, out_features, reduction, block_size, stream); return;
        case 10: launchMxFp8Rows<kBFloat16, 10>(x, qdata, e8m0, out, out_features, reduction, block_size, stream); return;
        case 11: launchMxFp8Rows<kBFloat16, 11>(x, qdata, e8m0, out, out_features, reduction, block_size, stream); return;
        case 12: launchMxFp8Rows<kBFloat16, 12>(x, qdata, e8m0, out, out_features, reduction, block_size, stream); return;
        case 13: launchMxFp8Rows<kBFloat16, 13>(x, qdata, e8m0, out, out_features, reduction, block_size, stream); return;
        case 14: launchMxFp8Rows<kBFloat16, 14>(x, qdata, e8m0, out, out_features, reduction, block_size, stream); return;
        case 15: launchMxFp8Rows<kBFloat16, 15>(x, qdata, e8m0, out, out_features, reduction, block_size, stream); return;
        default: launchMxFp8Rows<kBFloat16, 16>(x, qdata, e8m0, out, out_features, reduction, block_size, stream); return;
    }
}

std::tuple<Tensor, Tensor> mxfp8PackCuda(const Tensor& weight, int64_t block_size) {
    TP_CHECK(weight.dim() == 2 && weight.device().is_cuda(),
             "_mxfp8_pack: expected 2-D CUDA weight");
    const int64_t N = weight.size(0);
    const int64_t K = weight.size(1);
    TP_CHECK(block_size > 0 && (K % block_size) == 0,
             "_mxfp8_pack: K must be a multiple of block_size");
    const Tensor w = weight.contiguous();
    const int64_t num_blocks = N * (K / block_size);
    Tensor qdata = Tensor::empty({N, K}, DType::Float8_e4m3fn, w.device());
    Tensor e8m0 = Tensor::empty({N, K / block_size}, DType::UInt8, w.device());
    if (num_blocks == 0) return {qdata, e8m0};
    constexpr int kThreads = 256;
    const unsigned grid = static_cast<unsigned>((num_blocks + kThreads - 1) / kThreads);
    cudaStream_t stream = getCurrentCUDAStream().stream();
    if (w.dtype() == DType::BFloat16) {
        mxfp8PackKernel<tensorplay::BFloat16><<<grid, kThreads, 0, stream>>>(
            static_cast<const tensorplay::BFloat16*>(w.data_ptr()),
            static_cast<uint8_t*>(qdata.data_ptr()),
            static_cast<uint8_t*>(e8m0.data_ptr()),
            num_blocks, static_cast<int>(block_size));
    } else if (w.dtype() == DType::Float16) {
        mxfp8PackKernel<tensorplay::Half><<<grid, kThreads, 0, stream>>>(
            static_cast<const tensorplay::Half*>(w.data_ptr()),
            static_cast<uint8_t*>(qdata.data_ptr()),
            static_cast<uint8_t*>(e8m0.data_ptr()),
            num_blocks, static_cast<int>(block_size));
    } else {
        Tensor wf = w.dtype() == DType::Float32 ? w : w.to(DType::Float32).contiguous();
        mxfp8PackKernel<float><<<grid, kThreads, 0, stream>>>(
            wf.data_ptr<float>(),
            static_cast<uint8_t*>(qdata.data_ptr()),
            static_cast<uint8_t*>(e8m0.data_ptr()),
            num_blocks, static_cast<int>(block_size));
    }
    const cudaError_t status = cudaGetLastError();
    if (status != cudaSuccess) TP_THROW(RuntimeError, cudaGetErrorString(status));
    return {qdata, e8m0};
}

Tensor mxfp8DequantCuda(const Tensor& qdata, const Tensor& e8m0,
                        int64_t block_size, int64_t out_dtype_code) {
    TP_CHECK(qdata.dim() == 2 && e8m0.dim() == 2 && qdata.device().is_cuda(),
             "_mxfp8_dequant: expected 2-D CUDA tensors");
    const int64_t N = qdata.size(0);
    const int64_t K = qdata.size(1);
    TP_CHECK(block_size > 0 && (K % block_size) == 0,
             "_mxfp8_dequant: invalid block_size");
    DType out_dtype = (out_dtype_code == 1) ? DType::Float16
                    : (out_dtype_code == 2) ? DType::BFloat16
                    : DType::Float32;
    Tensor out = Tensor::empty({N, K}, out_dtype, qdata.device());
    const int64_t num_elems = N * K;
    if (num_elems == 0) return out;
    const Tensor q_c = qdata.contiguous();
    const Tensor s_c = e8m0.contiguous();
    constexpr int kThreads = 256;
    const unsigned grid = static_cast<unsigned>((num_elems + kThreads - 1) / kThreads);
    cudaStream_t stream = getCurrentCUDAStream().stream();
    if (out_dtype == DType::BFloat16) {
        mxfp8DequantKernel<tensorplay::BFloat16><<<grid, kThreads, 0, stream>>>(
            static_cast<const uint8_t*>(q_c.data_ptr()),
            static_cast<const uint8_t*>(s_c.data_ptr()),
            static_cast<tensorplay::BFloat16*>(out.data_ptr()),
            num_elems, static_cast<int>(block_size));
    } else if (out_dtype == DType::Float16) {
        mxfp8DequantKernel<tensorplay::Half><<<grid, kThreads, 0, stream>>>(
            static_cast<const uint8_t*>(q_c.data_ptr()),
            static_cast<const uint8_t*>(s_c.data_ptr()),
            static_cast<tensorplay::Half*>(out.data_ptr()),
            num_elems, static_cast<int>(block_size));
    } else {
        mxfp8DequantKernel<float><<<grid, kThreads, 0, stream>>>(
            static_cast<const uint8_t*>(q_c.data_ptr()),
            static_cast<const uint8_t*>(s_c.data_ptr()),
            out.data_ptr<float>(),
            num_elems, static_cast<int>(block_size));
    }
    const cudaError_t status = cudaGetLastError();
    if (status != cudaSuccess) TP_THROW(RuntimeError, cudaGetErrorString(status));
    return out;
}

Tensor mxfp8GemvCuda(const Tensor& x, const Tensor& qdata, const Tensor& e8m0,
                     int64_t block_size) {
    TP_CHECK(x.dim() == 2 && qdata.dim() == 2 && e8m0.dim() == 2,
             "_mxfp8_gemv: expected 2-D tensors");
    TP_CHECK(x.device().is_cuda() && qdata.device().is_cuda() && e8m0.device().is_cuda(),
             "_mxfp8_gemv: expected CUDA tensors");
    TP_CHECK(x.dtype() == DType::BFloat16 || x.dtype() == DType::Float16,
             "_mxfp8_gemv: activation must be bfloat16 or float16");
    TP_CHECK(x.size(0) >= 1 && x.size(0) <= kNvFp4MaxRows,
             "_mxfp8_gemv: M must be in [1, 16]");
    TP_CHECK(x.size(1) == qdata.size(1) && (x.size(1) % 32) == 0,
             "_mxfp8_gemv: K must match weight and be a multiple of 32");
    TP_CHECK(block_size >= 16 && (block_size % 16) == 0 && (x.size(1) % block_size) == 0,
             "_mxfp8_gemv: block_size must be a multiple of 16 dividing K");
    const Tensor xc = x.contiguous();
    const Tensor qc = qdata.contiguous();
    const Tensor sc = e8m0.contiguous();
    Tensor out = Tensor::empty({xc.size(0), qc.size(0)}, xc.dtype(), xc.device());
    cudaStream_t stream = getCurrentCUDAStream().stream();
    if (xc.dtype() == DType::BFloat16) {
        launchMxFp8Gemv<true>(reinterpret_cast<const uint16_t*>(xc.data_ptr()),
                              static_cast<const uint8_t*>(qc.data_ptr()),
                              static_cast<const uint8_t*>(sc.data_ptr()),
                              reinterpret_cast<uint16_t*>(out.data_ptr()),
                              xc.size(0), qc.size(0), xc.size(1),
                              static_cast<int>(block_size), stream);
    } else {
        launchMxFp8Gemv<false>(reinterpret_cast<const uint16_t*>(xc.data_ptr()),
                               static_cast<const uint8_t*>(qc.data_ptr()),
                               static_cast<const uint8_t*>(sc.data_ptr()),
                               reinterpret_cast<uint16_t*>(out.data_ptr()),
                               xc.size(0), qc.size(0), xc.size(1),
                               static_cast<int>(block_size), stream);
    }
    const cudaError_t status = cudaGetLastError();
    if (status != cudaSuccess) TP_THROW(RuntimeError, cudaGetErrorString(status));
    return out;
}

// --- NF4 pack / dequant / gemv (with optional double quantization) ---

template <typename SrcT>
__global__ void nf4PackPass1Kernel(const SrcT* __restrict__ w,
                                   uint8_t* __restrict__ packed,
                                   float* __restrict__ absmax_out,
                                   int64_t num_blocks,
                                   int block_size) {
    const int64_t b = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (b >= num_blocks) return;
    const SrcT* src = w + b * static_cast<int64_t>(block_size);
    float amax = 0.0f;
    for (int i = 0; i < block_size; ++i) {
        amax = fmaxf(amax, fabsf(static_cast<float>(src[i])));
    }
    const float sc = fmaxf(amax, 1e-12f);
    absmax_out[b] = sc;
    const float inv_sc = 1.0f / sc;
    uint8_t* dst = packed + b * static_cast<int64_t>(block_size >> 1);
    for (int i = 0; i < block_size; i += 2) {
        const float v0 = fminf(fmaxf(static_cast<float>(src[i]) * inv_sc, -1.0f), 1.0f);
        const float v1 = fminf(fmaxf(static_cast<float>(src[i + 1]) * inv_sc, -1.0f), 1.0f);
        const uint8_t lo = encodeNf4Scalar(v0);
        const uint8_t hi = encodeNf4Scalar(v1);
        dst[i >> 1] = static_cast<uint8_t>((lo & 0x0Fu) | ((hi & 0x0Fu) << 4));
    }
}

__global__ void nf4DoubleQuantRowKernel(const float* __restrict__ absmax,
                                        uint8_t* __restrict__ s1_u8,
                                        float* __restrict__ s2_out,
                                        int64_t N,
                                        int64_t blocks_per_row) {
    const int64_t row = static_cast<int64_t>(blockIdx.x);
    if (row >= N) return;
    const float* rptr = absmax + row * blocks_per_row;
    float local_max = 0.0f;
    for (int64_t c = threadIdx.x; c < blocks_per_row; c += blockDim.x) {
        local_max = fmaxf(local_max, rptr[c]);
    }
    // Warp + block reduction (blockDim.x <= 256, 8 warps max).
    __shared__ float warp_max[8];
    const int lane = threadIdx.x & 31;
    const int warp = threadIdx.x >> 5;
    const int nwarps = (blockDim.x + 31) >> 5;
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        local_max = fmaxf(local_max, __shfl_down_sync(0xffffffffffffffffull, local_max, off));
    }
    if (lane == 0) warp_max[warp] = local_max;
    __syncthreads();
    if (warp == 0) {
        float v = (lane < nwarps) ? warp_max[lane] : 0.0f;
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            v = fmaxf(v, __shfl_down_sync(0xffffffffffffffffull, v, off));
        }
        if (lane == 0) warp_max[0] = v;
    }
    __syncthreads();
    const float s2 = fmaxf(warp_max[0] / 255.0f, 1e-12f);
    if (threadIdx.x == 0) s2_out[row] = s2;
    const float inv_s2 = 1.0f / s2;
    uint8_t* dptr = s1_u8 + row * blocks_per_row;
    for (int64_t c = threadIdx.x; c < blocks_per_row; c += blockDim.x) {
        const float q = rintf(fminf(fmaxf(rptr[c] * inv_s2, 1.0f), 255.0f));
        dptr[c] = static_cast<uint8_t>(static_cast<int>(q));
    }
}

template <typename OutT, bool kDoubleQuant>
__global__ void nf4DequantKernel(const uint8_t* __restrict__ packed,
                                 const void* __restrict__ scale_ptr,
                                 const float* __restrict__ s2_ptr,
                                 OutT* __restrict__ out,
                                 int64_t num_bytes,
                                 int64_t bytes_per_row,
                                 int64_t blocks_per_row,
                                 int half_bs) {
    __shared__ float lut[16];
    if (threadIdx.x < 16) {
        lut[threadIdx.x] = kNf4Levels[threadIdx.x];
    }
    __syncthreads();
    const int64_t idx = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (idx >= num_bytes) return;
    const int64_t row = idx / bytes_per_row;
    const int64_t col_byte = idx - row * bytes_per_row;
    const int64_t blk = col_byte / half_bs;
    const int64_t sidx = row * blocks_per_row + blk;
    float sc;
    if constexpr (kDoubleQuant) {
        sc = static_cast<float>(static_cast<const uint8_t*>(scale_ptr)[sidx]) * s2_ptr[row];
    } else {
        sc = static_cast<const float*>(scale_ptr)[sidx];
    }
    const uint8_t byte = packed[idx];
    out[idx * 2 + 0] = static_cast<OutT>(lut[byte & 0x0Fu] * sc);
    out[idx * 2 + 1] = static_cast<OutT>(lut[byte >> 4] * sc);
}

template <bool kBFloat16, bool kDoubleQuant, int kRows, int kCols>
__global__ void nf4GemvKernel(const uint16_t* __restrict__ x,
                              const uint8_t* __restrict__ packed,
                              const void* __restrict__ scale_ptr,
                              const float* __restrict__ s2_ptr,
                              uint16_t* __restrict__ out,
                              int64_t out_features,
                              int64_t reduction,
                              int block_size) {
    __shared__ float lut[16];
    if (threadIdx.x < 16) {
        lut[threadIdx.x] = kNf4Levels[threadIdx.x];
    }
    __syncthreads();

    const int lane = threadIdx.x & 31;
    const int warp = threadIdx.x >> 5;
    const int64_t column =
        (static_cast<int64_t>(blockIdx.x) * kNvFp4WarpsPerBlock + warp) * kCols;
    if (column >= out_features) return;

    const int64_t blocks_per_row = reduction / block_size;
    const uint4* __restrict__ packed_row[kCols];
    int64_t owner_rows[kCols];
    float s2_vals[kCols];
    #pragma unroll
    for (int c = 0; c < kCols; ++c) {
        const int64_t owner = (column + c < out_features) ? column + c : column;
        owner_rows[c] = owner;
        packed_row[c] = reinterpret_cast<const uint4*>(packed + owner * (reduction / 2));
        s2_vals[c] = kDoubleQuant ? __ldg(s2_ptr + owner) : 1.0f;
    }

    float accumulator[kCols][kRows];
    #pragma unroll
    for (int c = 0; c < kCols; ++c) {
        #pragma unroll
        for (int row = 0; row < kRows; ++row) {
            accumulator[c][row] = 0.0f;
        }
    }

    constexpr int64_t kStep = kNvFp4CodesPerLane * 32;
    for (int64_t base = lane * kNvFp4CodesPerLane; base + kNvFp4CodesPerLane <= reduction;
         base += kStep) {
        uint32_t words[kCols][4];
        float scale_low[kCols];
        float scale_high[kCols];
        const int64_t sb0 = base / block_size;
        const int64_t sb1 = (base + 16) / block_size;
        #pragma unroll
        for (int c = 0; c < kCols; ++c) {
            const uint4 raw = packed_row[c][base >> 5];
            words[c][0] = raw.x;
            words[c][1] = raw.y;
            words[c][2] = raw.z;
            words[c][3] = raw.w;
            const int64_t sidx0 = owner_rows[c] * blocks_per_row + sb0;
            const int64_t sidx1 = owner_rows[c] * blocks_per_row + sb1;
            if constexpr (kDoubleQuant) {
                const auto* u8_sc = static_cast<const uint8_t*>(scale_ptr);
                scale_low[c] = static_cast<float>(u8_sc[sidx0]) * s2_vals[c];
                scale_high[c] = (sb1 == sb0)
                    ? scale_low[c]
                    : (static_cast<float>(u8_sc[sidx1]) * s2_vals[c]);
            } else {
                const auto* f_sc = static_cast<const float*>(scale_ptr);
                scale_low[c] = f_sc[sidx0];
                scale_high[c] = (sb1 == sb0) ? scale_low[c] : f_sc[sidx1];
            }
        }

        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            #pragma unroll
            for (int row = 0; row < kRows; ++row) {
                const uint4 packed_activation = *reinterpret_cast<const uint4*>(
                    x + static_cast<int64_t>(row) * reduction + base + 8 * i);
                float activation[8];
                activation[0] = lowHalf<kBFloat16>(packed_activation.x);
                activation[1] = highHalf<kBFloat16>(packed_activation.x);
                activation[2] = lowHalf<kBFloat16>(packed_activation.y);
                activation[3] = highHalf<kBFloat16>(packed_activation.y);
                activation[4] = lowHalf<kBFloat16>(packed_activation.z);
                activation[5] = highHalf<kBFloat16>(packed_activation.z);
                activation[6] = lowHalf<kBFloat16>(packed_activation.w);
                activation[7] = highHalf<kBFloat16>(packed_activation.w);

                #pragma unroll
                for (int c = 0; c < kCols; ++c) {
                    const float scale = (i < 2) ? scale_low[c] : scale_high[c];
                    const uint32_t word = words[c][i];
                    #pragma unroll
                    for (int b = 0; b < 4; ++b) {
                        const int code_byte = static_cast<int>((word >> (8 * b)) & 0xffu);
                        accumulator[c][row] =
                            fmaf(activation[2 * b], lut[code_byte & 15] * scale, accumulator[c][row]);
                        accumulator[c][row] =
                            fmaf(activation[2 * b + 1], lut[code_byte >> 4] * scale, accumulator[c][row]);
                    }
                }
            }
        }
    }

    #pragma unroll
    for (int c = 0; c < kCols; ++c) {
        const int64_t owner = column + c;
        if (owner >= out_features) continue;
        #pragma unroll
        for (int row = 0; row < kRows; ++row) {
            float total = accumulator[c][row];
            #pragma unroll
            for (int offset = 16; offset > 0; offset >>= 1) {
                total += __shfl_down_sync(0xffffffffffffffffull, total, offset);
            }
            if (lane == 0) {
                out[static_cast<int64_t>(row) * out_features + owner] =
                    storeResult<kBFloat16>(total);
            }
        }
    }
}

template <bool kBFloat16, bool kDoubleQuant, int kRows>
void launchNf4Rows(const uint16_t* x, const uint8_t* packed, const void* scale_ptr,
                   const float* s2_ptr, uint16_t* out, int64_t out_features,
                   int64_t reduction, int block_size, cudaStream_t stream) {
    constexpr int kCols = kNvFp4ColumnsPerWarp;
    const dim3 block(kNvFp4WarpsPerBlock * 32);
    const dim3 grid(static_cast<unsigned>(
        (out_features + kNvFp4WarpsPerBlock * kCols - 1) / (kNvFp4WarpsPerBlock * kCols)));
    nf4GemvKernel<kBFloat16, kDoubleQuant, kRows, kCols><<<grid, block, 0, stream>>>(
        x, packed, scale_ptr, s2_ptr, out, out_features, reduction, block_size);
}

template <bool kBFloat16, bool kDoubleQuant>
void launchNf4Gemv(const uint16_t* x, const uint8_t* packed, const void* scale_ptr,
                   const float* s2_ptr, uint16_t* out, int64_t rows,
                   int64_t out_features, int64_t reduction, int block_size,
                   cudaStream_t stream) {
    switch (rows) {
        case 1: launchNf4Rows<kBFloat16, kDoubleQuant, 1>(x, packed, scale_ptr, s2_ptr, out, out_features, reduction, block_size, stream); return;
        case 2: launchNf4Rows<kBFloat16, kDoubleQuant, 2>(x, packed, scale_ptr, s2_ptr, out, out_features, reduction, block_size, stream); return;
        case 3: launchNf4Rows<kBFloat16, kDoubleQuant, 3>(x, packed, scale_ptr, s2_ptr, out, out_features, reduction, block_size, stream); return;
        case 4: launchNf4Rows<kBFloat16, kDoubleQuant, 4>(x, packed, scale_ptr, s2_ptr, out, out_features, reduction, block_size, stream); return;
        case 5: launchNf4Rows<kBFloat16, kDoubleQuant, 5>(x, packed, scale_ptr, s2_ptr, out, out_features, reduction, block_size, stream); return;
        case 6: launchNf4Rows<kBFloat16, kDoubleQuant, 6>(x, packed, scale_ptr, s2_ptr, out, out_features, reduction, block_size, stream); return;
        case 7: launchNf4Rows<kBFloat16, kDoubleQuant, 7>(x, packed, scale_ptr, s2_ptr, out, out_features, reduction, block_size, stream); return;
        case 8: launchNf4Rows<kBFloat16, kDoubleQuant, 8>(x, packed, scale_ptr, s2_ptr, out, out_features, reduction, block_size, stream); return;
        case 9: launchNf4Rows<kBFloat16, kDoubleQuant, 9>(x, packed, scale_ptr, s2_ptr, out, out_features, reduction, block_size, stream); return;
        case 10: launchNf4Rows<kBFloat16, kDoubleQuant, 10>(x, packed, scale_ptr, s2_ptr, out, out_features, reduction, block_size, stream); return;
        case 11: launchNf4Rows<kBFloat16, kDoubleQuant, 11>(x, packed, scale_ptr, s2_ptr, out, out_features, reduction, block_size, stream); return;
        case 12: launchNf4Rows<kBFloat16, kDoubleQuant, 12>(x, packed, scale_ptr, s2_ptr, out, out_features, reduction, block_size, stream); return;
        case 13: launchNf4Rows<kBFloat16, kDoubleQuant, 13>(x, packed, scale_ptr, s2_ptr, out, out_features, reduction, block_size, stream); return;
        case 14: launchNf4Rows<kBFloat16, kDoubleQuant, 14>(x, packed, scale_ptr, s2_ptr, out, out_features, reduction, block_size, stream); return;
        case 15: launchNf4Rows<kBFloat16, kDoubleQuant, 15>(x, packed, scale_ptr, s2_ptr, out, out_features, reduction, block_size, stream); return;
        default: launchNf4Rows<kBFloat16, kDoubleQuant, 16>(x, packed, scale_ptr, s2_ptr, out, out_features, reduction, block_size, stream); return;
    }
}

std::tuple<Tensor, Tensor, Tensor> nf4PackCuda(const Tensor& weight,
                                               int64_t block_size,
                                               bool double_quant) {
    TP_CHECK(weight.dim() == 2 && weight.device().is_cuda(),
             "_nf4_pack: expected 2-D CUDA weight");
    const int64_t N = weight.size(0);
    const int64_t K = weight.size(1);
    TP_CHECK(block_size > 0 && (block_size % 2) == 0 && (K % block_size) == 0,
             "_nf4_pack: K must be a multiple of even block_size");
    const Tensor w = weight.contiguous();
    const int64_t blocks_per_row = K / block_size;
    const int64_t num_blocks = N * blocks_per_row;
    Tensor packed = Tensor::empty({N, K / 2}, DType::UInt8, w.device());
    Tensor raw_absmax = Tensor::empty({N, blocks_per_row}, DType::Float32, w.device());
    cudaStream_t stream = getCurrentCUDAStream().stream();

    if (num_blocks > 0) {
        constexpr int kThreads = 256;
        const unsigned grid = static_cast<unsigned>((num_blocks + kThreads - 1) / kThreads);
        if (w.dtype() == DType::BFloat16) {
            nf4PackPass1Kernel<tensorplay::BFloat16><<<grid, kThreads, 0, stream>>>(
                static_cast<const tensorplay::BFloat16*>(w.data_ptr()),
                static_cast<uint8_t*>(packed.data_ptr()),
                raw_absmax.data_ptr<float>(), num_blocks, static_cast<int>(block_size));
        } else if (w.dtype() == DType::Float16) {
            nf4PackPass1Kernel<tensorplay::Half><<<grid, kThreads, 0, stream>>>(
                static_cast<const tensorplay::Half*>(w.data_ptr()),
                static_cast<uint8_t*>(packed.data_ptr()),
                raw_absmax.data_ptr<float>(), num_blocks, static_cast<int>(block_size));
        } else {
            Tensor wf = w.dtype() == DType::Float32 ? w : w.to(DType::Float32).contiguous();
            nf4PackPass1Kernel<float><<<grid, kThreads, 0, stream>>>(
                wf.data_ptr<float>(),
                static_cast<uint8_t*>(packed.data_ptr()),
                raw_absmax.data_ptr<float>(), num_blocks, static_cast<int>(block_size));
        }
    }

    if (double_quant) {
        Tensor s1_u8 = Tensor::empty({N, blocks_per_row}, DType::UInt8, w.device());
        Tensor s2 = Tensor::empty({N, 1}, DType::Float32, w.device());
        if (N > 0 && blocks_per_row > 0) {
            const int threads = (blocks_per_row <= 32) ? 32 : ((blocks_per_row <= 128) ? 128 : 256);
            nf4DoubleQuantRowKernel<<<static_cast<unsigned>(N), threads, 0, stream>>>(
                raw_absmax.data_ptr<float>(),
                static_cast<uint8_t*>(s1_u8.data_ptr()),
                s2.data_ptr<float>(), N, blocks_per_row);
        }
        const cudaError_t status = cudaGetLastError();
        if (status != cudaSuccess) TP_THROW(RuntimeError, cudaGetErrorString(status));
        return {packed, s1_u8, s2};
    }

    Tensor empty_s2 = Tensor::empty({0}, DType::Float32, w.device());
    const cudaError_t status = cudaGetLastError();
    if (status != cudaSuccess) TP_THROW(RuntimeError, cudaGetErrorString(status));
    return {packed, raw_absmax, empty_s2};
}

Tensor nf4DequantCuda(const Tensor& packed, const Tensor& scale,
                      const std::optional<Tensor>& zero_opt,
                      int64_t block_size, int64_t out_dtype_code) {
    TP_CHECK(packed.dim() == 2 && scale.dim() == 2 && packed.device().is_cuda(),
             "_nf4_dequant: expected 2-D CUDA tensors");
    const int64_t N = packed.size(0);
    const int64_t K = packed.size(1) * 2;
    TP_CHECK(block_size > 0 && (block_size % 2) == 0 && (K % block_size) == 0,
             "_nf4_dequant: invalid block_size");
    DType out_dtype = (out_dtype_code == 1) ? DType::Float16
                    : (out_dtype_code == 2) ? DType::BFloat16
                    : DType::Float32;
    Tensor out = Tensor::empty({N, K}, out_dtype, packed.device());
    const int64_t num_bytes = N * (K / 2);
    if (num_bytes == 0) return out;
    const bool is_dq = zero_opt.has_value() && zero_opt->defined() && zero_opt->numel() > 0;
    const Tensor p_c = packed.contiguous();
    const Tensor s_c = is_dq
        ? scale.contiguous()
        : (scale.dtype() == DType::Float32 ? scale.contiguous() : scale.to(DType::Float32).contiguous());
    Tensor s2_c;
    const float* s2_ptr = nullptr;
    if (is_dq) {
        s2_c = zero_opt->dtype() == DType::Float32 ? zero_opt->contiguous() : zero_opt->to(DType::Float32).contiguous();
        s2_ptr = s2_c.data_ptr<float>();
    }
    constexpr int kThreads = 256;
    const unsigned grid = static_cast<unsigned>((num_bytes + kThreads - 1) / kThreads);
    cudaStream_t stream = getCurrentCUDAStream().stream();
    const int64_t bytes_per_row = K / 2;
    const int64_t blocks_per_row = K / block_size;
    const int half_bs = static_cast<int>(block_size >> 1);

    auto launch = [&](auto tag) {
        using OutT = decltype(tag);
        if (is_dq) {
            nf4DequantKernel<OutT, true><<<grid, kThreads, 0, stream>>>(
                static_cast<const uint8_t*>(p_c.data_ptr()),
                s_c.data_ptr(), s2_ptr,
                static_cast<OutT*>(out.data_ptr()),
                num_bytes, bytes_per_row, blocks_per_row, half_bs);
        } else {
            nf4DequantKernel<OutT, false><<<grid, kThreads, 0, stream>>>(
                static_cast<const uint8_t*>(p_c.data_ptr()),
                s_c.data_ptr(), nullptr,
                static_cast<OutT*>(out.data_ptr()),
                num_bytes, bytes_per_row, blocks_per_row, half_bs);
        }
    };
    if (out_dtype == DType::BFloat16) launch(tensorplay::BFloat16{});
    else if (out_dtype == DType::Float16) launch(tensorplay::Half{});
    else launch(float{});

    const cudaError_t status = cudaGetLastError();
    if (status != cudaSuccess) TP_THROW(RuntimeError, cudaGetErrorString(status));
    return out;
}

Tensor nf4GemvCuda(const Tensor& x, const Tensor& packed, const Tensor& scale,
                   const std::optional<Tensor>& zero_opt, int64_t block_size) {
    TP_CHECK(x.dim() == 2 && packed.dim() == 2 && scale.dim() == 2,
             "_nf4_gemv: expected 2-D tensors");
    TP_CHECK(x.device().is_cuda() && packed.device().is_cuda() && scale.device().is_cuda(),
             "_nf4_gemv: expected CUDA tensors");
    TP_CHECK(x.dtype() == DType::BFloat16 || x.dtype() == DType::Float16,
             "_nf4_gemv: activation must be bfloat16 or float16");
    TP_CHECK(x.size(0) >= 1 && x.size(0) <= kNvFp4MaxRows,
             "_nf4_gemv: M must be in [1, 16]");
    TP_CHECK(x.size(1) == packed.size(1) * 2 && (x.size(1) % 64) == 0,
             "_nf4_gemv: K must match packed weight and be a multiple of 64");
    TP_CHECK(block_size >= 16 && (block_size % 16) == 0 && (x.size(1) % block_size) == 0,
             "_nf4_gemv: block_size must be a multiple of 16 dividing K");
    const bool is_dq = zero_opt.has_value() && zero_opt->defined() && zero_opt->numel() > 0;
    const Tensor xc = x.contiguous();
    const Tensor pc = packed.contiguous();
    const Tensor sc = is_dq
        ? scale.contiguous()
        : (scale.dtype() == DType::Float32 ? scale.contiguous() : scale.to(DType::Float32).contiguous());
    Tensor s2_c;
    const float* s2_ptr = nullptr;
    if (is_dq) {
        s2_c = zero_opt->dtype() == DType::Float32 ? zero_opt->contiguous() : zero_opt->to(DType::Float32).contiguous();
        s2_ptr = s2_c.data_ptr<float>();
    }
    Tensor out = Tensor::empty({xc.size(0), pc.size(0)}, xc.dtype(), xc.device());
    cudaStream_t stream = getCurrentCUDAStream().stream();
    const auto* x_ptr = reinterpret_cast<const uint16_t*>(xc.data_ptr());
    const auto* p_ptr = static_cast<const uint8_t*>(pc.data_ptr());
    auto* o_ptr = reinterpret_cast<uint16_t*>(out.data_ptr());
    if (xc.dtype() == DType::BFloat16) {
        if (is_dq) {
            launchNf4Gemv<true, true>(x_ptr, p_ptr, sc.data_ptr(), s2_ptr, o_ptr,
                                      xc.size(0), pc.size(0), xc.size(1),
                                      static_cast<int>(block_size), stream);
        } else {
            launchNf4Gemv<true, false>(x_ptr, p_ptr, sc.data_ptr(), nullptr, o_ptr,
                                       xc.size(0), pc.size(0), xc.size(1),
                                       static_cast<int>(block_size), stream);
        }
    } else {
        if (is_dq) {
            launchNf4Gemv<false, true>(x_ptr, p_ptr, sc.data_ptr(), s2_ptr, o_ptr,
                                       xc.size(0), pc.size(0), xc.size(1),
                                       static_cast<int>(block_size), stream);
        } else {
            launchNf4Gemv<false, false>(x_ptr, p_ptr, sc.data_ptr(), nullptr, o_ptr,
                                        xc.size(0), pc.size(0), xc.size(1),
                                        static_cast<int>(block_size), stream);
        }
    }
    const cudaError_t status = cudaGetLastError();
    if (status != cudaSuccess) TP_THROW(RuntimeError, cudaGetErrorString(status));
    return out;
}

}  // namespace

TENSORPLAY_LIBRARY_IMPL(CUDA, NvFp4Kernels) {
    m.impl("_nvfp4_gemv", nvfp4Gemv);
    m.impl("_nvfp4_pack", nvfp4PackCuda);
    m.impl("_nvfp4_dequant", nvfp4DequantCuda);
    m.impl("_mxfp4_pack", mxfp4PackCuda);
    m.impl("_mxfp4_dequant", mxfp4DequantCuda);
    m.impl("_mxfp4_gemv", mxfp4GemvCuda);
    m.impl("_mxfp8_pack", mxfp8PackCuda);
    m.impl("_mxfp8_dequant", mxfp8DequantCuda);
    m.impl("_mxfp8_gemv", mxfp8GemvCuda);
    m.impl("_nf4_pack", nf4PackCuda);
    m.impl("_nf4_dequant", nf4DequantCuda);
    m.impl("_nf4_gemv", nf4GemvCuda);
}

}  // namespace cuda
}  // namespace tensorplay
