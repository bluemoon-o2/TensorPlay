// Device code for the narrow-batch eight-bit weight-only product.
//
// The weight stays in eight-bit form and is decoded where it is used: at this
// batch size the call is bound by weight bytes, so materializing a wide copy
// would move twice the bytes for arithmetic the machine already has spare.
//
// Two properties decide the schedule.  A lane reads four neighbouring output
// columns at once, so one instruction covers a full 128-byte row segment of the
// weight instead of a sliver of it.  And because the strip of columns a block
// owns is fixed by the output width, the reduction axis is split across blocks
// whenever the width alone would not fill the machine; the partial sums are then
// combined in one short pass.  Without the split a narrow output leaves most of
// the multiprocessors with nothing to do.
//
// The weight scale is applied in the final pass and stays on the device: the
// call never waits for a scalar to travel back to the host.

#include "Fp8GemmKernels.h"

#include "CudaBlasCompat.h"
#include "CudaGemm.h"
#include "CUDAContext.h"
#include "CUDARuntime.h"
#include "Dispatcher.h"
#include "DType.h"
#include "DTypeNames.h"
#include "Exception.h"
#include "Float8_e4m3fn.h"
#include "Float8_e4m3fnuz.h"
#include "Float8_e5m2.h"
#include "Float8_e5m2fnuz.h"
#include "Tensor.h"
#include "tensorplay/ops/TPXOpsGenerated.h"

#include <cuda_bf16.h>
#include <cuda_fp8.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <cstdint>
#include <optional>
#include <vector>

namespace tensorplay {
namespace cuda {
namespace {

#if defined(__HIP_PLATFORM_AMD__) || defined(USE_ROCM)
constexpr unsigned long long kFp8SubWarpMask = 0xffffffffffffffffull;
#else
constexpr unsigned int kFp8SubWarpMask = 0xffffffffu;
#endif

constexpr int kFp8ColumnsPerLane = 4;
constexpr int kFp8ColumnsPerBlock = 32 * kFp8ColumnsPerLane;
constexpr int kFp8WarpsPerBlock = 8;
constexpr int kFp8Threads = kFp8WarpsPerBlock * 32;
// Loading a run of reduction steps before spending them keeps several requests
// per warp in flight, which is what a stream of this size needs to reach rate.
constexpr int kFp8Unroll = 8;
// Blocks wanted in total: enough to fill the machine, few enough that the
// partial sums stay small.
constexpr int kFp8TargetBlocks = 256;
constexpr int64_t kFp8MinChunk = 64;

// The epilogue reads one bias value per column, so its storage kind is a
// runtime detail rather than a template parameter.
constexpr int kFp8BiasNone = 0;
constexpr int kFp8BiasFloat = 1;
constexpr int kFp8BiasHalf = 2;
constexpr int kFp8BiasBFloat16 = 3;

// The device converts a pair of eight-bit values to half in one instruction on
// CUDA, while MetaX and Hygon DCU use the exact bit-level Float8 decoders
// (which also seed the 256-entry shared LUT once per block with zero
// inner-loop overhead).
enum class Fp8Fmt : int {
    E4M3FN = 0,
    E5M2 = 1,
    E4M3FNUZ = 2,
    E5M2FNUZ = 3,
};

inline std::optional<Fp8Fmt> dtypeToFp8Fmt(DType dt) {
    switch (dt) {
        case DType::Float8_e4m3fn:
            return Fp8Fmt::E4M3FN;
        case DType::Float8_e5m2:
            return Fp8Fmt::E5M2;
        case DType::Float8_e4m3fnuz:
            return Fp8Fmt::E4M3FNUZ;
        case DType::Float8_e5m2fnuz:
            return Fp8Fmt::E5M2FNUZ;
        default:
            return std::nullopt;
    }
}

template <bool kE5M2>
__device__ __forceinline__ void decodePair(uint16_t raw, float* first, float* second) {
#if defined(USE_METAX) || defined(USE_DCU)
    const uint8_t lo = static_cast<uint8_t>(raw & 0xFFu);
    const uint8_t hi = static_cast<uint8_t>(raw >> 8);
    if constexpr (kE5M2) {
        *first = tensorplay::detail::fp8e5m2_to_fp32_value(lo);
        *second = tensorplay::detail::fp8e5m2_to_fp32_value(hi);
    } else {
        *first = tensorplay::detail::fp8e4m3fn_to_fp32_value(lo);
        *second = tensorplay::detail::fp8e4m3fn_to_fp32_value(hi);
    }
#else
    const __half2 pair = __nv_cvt_fp8x2_to_halfraw2(
        static_cast<__nv_fp8x2_storage_t>(raw), kE5M2 ? __NV_E5M2 : __NV_E4M3);
    const float2 wide = __half22float2(pair);
    *first = wide.x;
    *second = wide.y;
#endif
}

template <bool kE5M2>
__device__ __forceinline__ float narrowToFloat(uint8_t raw) {
#if defined(USE_METAX) || defined(USE_DCU)
    if constexpr (kE5M2) {
        return tensorplay::detail::fp8e5m2_to_fp32_value(raw);
    } else {
        return tensorplay::detail::fp8e4m3fn_to_fp32_value(raw);
    }
#else
    float first = 0.0f;
    float second = 0.0f;
    decodePair<kE5M2>(raw, &first, &second);
    return first;
#endif
}

template <Fp8Fmt kFmt>
__device__ __forceinline__ float narrowToFloatFmt(uint8_t raw) {
    if constexpr (kFmt == Fp8Fmt::E4M3FN) {
        return narrowToFloat<false>(raw);
    } else if constexpr (kFmt == Fp8Fmt::E5M2) {
        return narrowToFloat<true>(raw);
    } else if constexpr (kFmt == Fp8Fmt::E4M3FNUZ) {
        return tensorplay::detail::fp8_fnuz_to_fp32_value<4, 3>(raw);
    } else {
        return tensorplay::detail::fp8_fnuz_to_fp32_value<5, 2>(raw);
    }
}

__device__ __forceinline__ float biasAt(const void* bias, int kind, int64_t col) {
    if (kind == kFp8BiasFloat) {
        return __ldg(static_cast<const float*>(bias) + col);
    }
    if (kind == kFp8BiasHalf) {
        return __half2float(__ldg(static_cast<const __half*>(bias) + col));
    }
    if (kind == kFp8BiasBFloat16) {
#if defined(USE_METAX) || defined(USE_DCU)
        return tensorplay::detail::bfloat16_to_float_bits(
            __ldg(static_cast<const uint16_t*>(bias) + col));
#elif defined(USE_ROCM)
        // ROCm's __ldg overload set does not include __hip_bfloat16.
        return __bfloat162float(static_cast<const __nv_bfloat16*>(bias)[col]);
#else
        return __bfloat162float(__ldg(static_cast<const __nv_bfloat16*>(bias) + col));
#endif
    }
    return 0.0f;
}

// Walks the reduction for one strip of columns.  Shared by the two epilogues
// below: one writes the product of a single block, the other a partial sum.
template <int kRows, bool kE5M2>
__device__ __forceinline__ void accumulateColumns(
    const uint8_t* __restrict__ activation,
    const uint8_t* __restrict__ weight,
    int64_t reduction,
    int64_t out_features,
    int64_t begin,
    int64_t end,
    int64_t columns,
    int warp,
    bool active,
    float acc[kRows][kFp8ColumnsPerLane]) {
    // A lane past the end of the output width sits out the walk.  It must stay
    // in the block: every thread takes part in clearing the shared sum below.
    if (!active) {
        return;
    }
    // The warps of a block take interleaved reduction steps, so the block reads
    // one contiguous run of the weight rather than eight strided streams.
    int64_t k = begin + warp;
    const int64_t unrolled_end = end - (kFp8Unroll - 1) * kFp8WarpsPerBlock;
    for (; k < unrolled_end; k += kFp8Unroll * kFp8WarpsPerBlock) {
        uint32_t raw[kFp8Unroll];
#pragma unroll
        for (int u = 0; u < kFp8Unroll; ++u) {
            const int64_t step = k + u * kFp8WarpsPerBlock;
            raw[u] = *reinterpret_cast<const uint32_t*>(
                weight + step * out_features + columns);
        }
#pragma unroll
        for (int u = 0; u < kFp8Unroll; ++u) {
            const int64_t step = k + u * kFp8WarpsPerBlock;
            float weight_value[kFp8ColumnsPerLane];
            decodePair<kE5M2>(static_cast<uint16_t>(raw[u] & 0xFFFFu),
                              &weight_value[0], &weight_value[1]);
            decodePair<kE5M2>(static_cast<uint16_t>(raw[u] >> 16),
                              &weight_value[2], &weight_value[3]);
#pragma unroll
            for (int r = 0; r < kRows; ++r) {
                const float activation_value = narrowToFloat<kE5M2>(
                    __ldg(activation + r * reduction + step));
#pragma unroll
                for (int c = 0; c < kFp8ColumnsPerLane; ++c) {
                    acc[r][c] = fmaf(activation_value, weight_value[c], acc[r][c]);
                }
            }
        }
    }
    for (; k < end; k += kFp8WarpsPerBlock) {
        const uint32_t raw = *reinterpret_cast<const uint32_t*>(
            weight + k * out_features + columns);
        float weight_value[kFp8ColumnsPerLane];
        decodePair<kE5M2>(static_cast<uint16_t>(raw & 0xFFFFu),
                          &weight_value[0], &weight_value[1]);
        decodePair<kE5M2>(static_cast<uint16_t>(raw >> 16),
                          &weight_value[2], &weight_value[3]);
#pragma unroll
        for (int r = 0; r < kRows; ++r) {
            const float activation_value = narrowToFloat<kE5M2>(
                __ldg(activation + r * reduction + k));
#pragma unroll
            for (int c = 0; c < kFp8ColumnsPerLane; ++c) {
                acc[r][c] = fmaf(activation_value, weight_value[c], acc[r][c]);
            }
        }
    }
}

template <int kRows, bool kE5M2>
__global__ void fp8WeightGemmSplitKernel(const uint8_t* __restrict__ activation,
                                         const uint8_t* __restrict__ weight,
                                         float* __restrict__ partial,
                                         int64_t reduction,
                                         int64_t out_features,
                                         int64_t chunk) {
    const int lane = threadIdx.x & 31;
    const int warp = threadIdx.x >> 5;
    const int64_t columns =
        static_cast<int64_t>(blockIdx.x) * kFp8ColumnsPerBlock +
        lane * kFp8ColumnsPerLane;
    const bool active = columns < out_features;
    const int64_t begin = static_cast<int64_t>(blockIdx.y) * chunk;
    const int64_t end = begin + chunk < reduction ? begin + chunk : reduction;

    float acc[kRows][kFp8ColumnsPerLane];
#pragma unroll
    for (int r = 0; r < kRows; ++r) {
#pragma unroll
        for (int c = 0; c < kFp8ColumnsPerLane; ++c) {
            acc[r][c] = 0.0f;
        }
    }
    accumulateColumns<kRows, kE5M2>(activation, weight, reduction, out_features,
                                    begin, end, columns, warp, active, acc);

    // The warps of a block split the reduction, so their partial products meet
    // in shared memory before anything leaves the block.
    __shared__ float reduced[kRows][kFp8ColumnsPerBlock];
    float* flat = &reduced[0][0];
    for (int i = threadIdx.x; i < kRows * kFp8ColumnsPerBlock; i += blockDim.x) {
        flat[i] = 0.0f;
    }
    __syncthreads();
    const int lane_column = lane * kFp8ColumnsPerLane;
    if (active) {
#pragma unroll
        for (int r = 0; r < kRows; ++r) {
#pragma unroll
            for (int c = 0; c < kFp8ColumnsPerLane; ++c) {
                atomicAdd(&reduced[r][lane_column + c], acc[r][c]);
            }
        }
    }
    __syncthreads();

    const int64_t base = static_cast<int64_t>(blockIdx.y) * kRows * out_features;
    for (int i = threadIdx.x; i < kRows * kFp8ColumnsPerBlock; i += blockDim.x) {
        const int64_t col = static_cast<int64_t>(blockIdx.x) * kFp8ColumnsPerBlock +
                            (i % kFp8ColumnsPerBlock);
        if (col >= out_features) {
            continue;
        }
        const int row = i / kFp8ColumnsPerBlock;
        partial[base + static_cast<int64_t>(row) * out_features + col] = flat[i];
    }
}

template <int kRows, typename OutT, bool kE5M2>
__global__ void fp8WeightGemmDirectKernel(
    const uint8_t* __restrict__ activation,
    const uint8_t* __restrict__ weight,
    const float* __restrict__ scale_a,
    const float* __restrict__ scale_b,
    const void* __restrict__ bias,
    int bias_kind,
    const float* __restrict__ scale_result,
    OutT* __restrict__ out,
    int64_t reduction,
    int64_t out_features) {
    const int lane = threadIdx.x & 31;
    const int warp = threadIdx.x >> 5;
    const int64_t columns =
        static_cast<int64_t>(blockIdx.x) * kFp8ColumnsPerBlock +
        lane * kFp8ColumnsPerLane;
    const bool active = columns < out_features;
    float acc[kRows][kFp8ColumnsPerLane];
#pragma unroll
    for (int r = 0; r < kRows; ++r) {
#pragma unroll
        for (int c = 0; c < kFp8ColumnsPerLane; ++c) {
            acc[r][c] = 0.0f;
        }
    }
    accumulateColumns<kRows, kE5M2>(activation, weight, reduction, out_features,
                                    0, reduction, columns, warp, active, acc);

    __shared__ float reduced[kRows][kFp8ColumnsPerBlock];
    float* flat = &reduced[0][0];
    for (int i = threadIdx.x; i < kRows * kFp8ColumnsPerBlock; i += blockDim.x) {
        flat[i] = 0.0f;
    }
    __syncthreads();
    const int lane_column = lane * kFp8ColumnsPerLane;
    if (active) {
#pragma unroll
        for (int r = 0; r < kRows; ++r) {
#pragma unroll
            for (int c = 0; c < kFp8ColumnsPerLane; ++c) {
                atomicAdd(&reduced[r][lane_column + c], acc[r][c]);
            }
        }
    }
    __syncthreads();

    const float combined = __ldg(scale_a) * __ldg(scale_b);
    const float result_scale =
        scale_result == nullptr ? 1.0f : __ldg(scale_result);
    for (int i = threadIdx.x; i < kRows * kFp8ColumnsPerBlock; i += blockDim.x) {
        const int64_t col = static_cast<int64_t>(blockIdx.x) * kFp8ColumnsPerBlock +
                            (i % kFp8ColumnsPerBlock);
        if (col >= out_features) {
            continue;
        }
        float value = flat[i] * combined;
        if (bias != nullptr) {
            value += biasAt(bias, bias_kind, col);
        }
        const int row = i / kFp8ColumnsPerBlock;
        out[static_cast<int64_t>(row) * out_features + col] =
            static_cast<OutT>(value * result_scale);
    }
}

template <typename OutT>
__global__ void fp8CombineKernel(const float* __restrict__ partial,
                                 const float* __restrict__ scale_a,
                                 const float* __restrict__ scale_b,
                                 const void* __restrict__ bias,
                                 int bias_kind,
                                 const float* __restrict__ scale_result,
                                 OutT* __restrict__ out,
                                 int64_t elements,
                                 int64_t out_features,
                                 int64_t splits) {
    const float combined = __ldg(scale_a) * __ldg(scale_b);
    const float result_scale =
        scale_result == nullptr ? 1.0f : __ldg(scale_result);
    for (int64_t index = static_cast<int64_t>(blockIdx.x) * blockDim.x +
                         threadIdx.x;
         index < elements;
         index += static_cast<int64_t>(gridDim.x) * blockDim.x) {
        float sum = 0.0f;
        for (int64_t split = 0; split < splits; ++split) {
            sum += partial[split * elements + index];
        }
        float value = sum * combined;
        if (bias != nullptr) {
            value += biasAt(bias, bias_kind, index % out_features);
        }
        out[index] = static_cast<OutT>(value * result_scale);
    }
}

int64_t pickSplits(int64_t column_blocks, int64_t reduction) {
    int64_t splits = (kFp8TargetBlocks + column_blocks - 1) / column_blocks;
    const int64_t cap = reduction / kFp8MinChunk;
    if (splits > cap) {
        splits = cap;
    }
    return splits < 1 ? 1 : splits;
}

template <int kRows, typename OutT, bool kE5M2>
void launchKernels(const uint8_t* activation,
                   const uint8_t* weight,
                   const float* scale_a,
                   const float* scale_b,
                   const void* bias,
                   int bias_kind,
                   const float* scale_result,
                   OutT* out,
                   float* partial,
                   int64_t splits,
                   int64_t reduction,
                   int64_t out_features,
                   cudaStream_t stream) {
    const int64_t column_blocks =
        (out_features + kFp8ColumnsPerBlock - 1) / kFp8ColumnsPerBlock;
    const dim3 grid(static_cast<unsigned>(column_blocks),
                    static_cast<unsigned>(splits));
    if (splits == 1) {
        fp8WeightGemmDirectKernel<kRows, OutT, kE5M2>
            <<<grid, kFp8Threads, 0, stream>>>(activation, weight, scale_a,
                                               scale_b, bias, bias_kind,
                                               scale_result, out, reduction,
                                               out_features);
        return;
    }
    const int64_t chunk = (reduction + splits - 1) / splits;
    fp8WeightGemmSplitKernel<kRows, kE5M2><<<grid, kFp8Threads, 0, stream>>>(
        activation, weight, partial, reduction, out_features, chunk);
    const int64_t elements = kRows * out_features;
    const int64_t wanted = (elements + 255) / 256;
    const dim3 combine_grid(static_cast<unsigned>(wanted > 1024 ? 1024 : wanted));
    fp8CombineKernel<OutT><<<combine_grid, 256, 0, stream>>>(
        partial, scale_a, scale_b, bias, bias_kind, scale_result, out, elements,
        out_features, splits);
}

template <int kRows>
void launchByDType(const uint8_t* activation,
                   const uint8_t* weight,
                   const float* scale_a,
                   const float* scale_b,
                   const void* bias,
                   int bias_kind,
                   const float* scale_result,
                   void* out,
                   float* partial,
                   int64_t splits,
                   DType out_dtype,
                   bool e5m2,
                   int64_t reduction,
                   int64_t out_features,
                   cudaStream_t stream) {
#define TENSORPLAY_LAUNCH_FP8_DTYPE(OUT_TYPE, IS_E5M2)                         \
    launchKernels<kRows, OUT_TYPE, IS_E5M2>(                                   \
        activation, weight, scale_a, scale_b, bias, bias_kind, scale_result,   \
        static_cast<OUT_TYPE*>(out), partial, splits, reduction, out_features, \
        stream)
    if (e5m2) {
        if (out_dtype == DType::Float32) {
            TENSORPLAY_LAUNCH_FP8_DTYPE(float, true);
        } else if (out_dtype == DType::Float16) {
            TENSORPLAY_LAUNCH_FP8_DTYPE(Half, true);
        } else {
            TENSORPLAY_LAUNCH_FP8_DTYPE(BFloat16, true);
        }
        return;
    }
    if (out_dtype == DType::Float32) {
        TENSORPLAY_LAUNCH_FP8_DTYPE(float, false);
    } else if (out_dtype == DType::Float16) {
        TENSORPLAY_LAUNCH_FP8_DTYPE(Half, false);
    } else {
        TENSORPLAY_LAUNCH_FP8_DTYPE(BFloat16, false);
    }
#undef TENSORPLAY_LAUNCH_FP8_DTYPE
}

}  // namespace

namespace {
bool try_fp8_transposed_gemv(const Tensor& self, const Tensor& mat2,
                             const Tensor& scale_a, const Tensor& scale_b,
                             const std::optional<Tensor>& bias,
                             const std::optional<Tensor>& scale_result,
                             Tensor& out);
}  // namespace

bool try_fp8_weight_gemv(const Tensor& self,
                         const Tensor& mat2,
                         const Tensor& scale_a,
                         const Tensor& scale_b,
                         const std::optional<Tensor>& bias,
                         const std::optional<Tensor>& scale_result,
                         Tensor& out) {
    if (!self.device().is_cuda() || !mat2.device().is_cuda() ||
        !out.device().is_cuda()) {
        return false;
    }
    const DType a_dtype = self.dtype();
    const auto a_fmt = dtypeToFp8Fmt(a_dtype);
    if (!a_fmt.has_value() || mat2.dtype() != a_dtype) {
        return false;
    }
    if (self.dim() != 2 || mat2.dim() != 2 || out.dim() != 2) {
        return false;
    }
    const int64_t rows = self.size(0);
    const int64_t reduction = self.size(1);
    const int64_t out_features = mat2.size(1);
    if (mat2.size(0) != reduction) {
        return false;
    }
#if defined(USE_DCU)
    constexpr int64_t kMaxTransposedGemvRows = 32;
#else
    constexpr int64_t kMaxTransposedGemvRows = 16;
#endif
    if (rows < 1 || rows > kMaxTransposedGemvRows) {
        return false;
    }
    // Live transposed [N, K] row-major weight view (supports TensorWise AND
    // RowWise scaling without materializing a [K, N] transpose copy).
    if (mat2.stride(0) == 1 && mat2.stride(1) == reduction) {
        if (try_fp8_transposed_gemv(self, mat2, scale_a, scale_b, bias,
                                    scale_result, out)) {
            return true;
        }
    }
    if (rows > 16 ||
        (a_dtype != DType::Float8_e4m3fn && a_dtype != DType::Float8_e5m2)) {
        return false;
    }
    // The cut stays on the row count, not on the work.  A row-major weight is
    // not what the matrix pipe accepts, so the library call underneath has to
    // transpose the whole operand first, and that copy costs more than the
    // arithmetic this path spends: at 14336 by 4096 the transpose alone is
    // about 130 us against a library call of 18 us.  Declining on work would
    // hand those shapes to the transpose, so the narrow path takes every batch
    // it can hold.
    if (reduction < 256 || out_features < kFp8ColumnsPerBlock) {
        return false;
    }
    // Each lane reads four weight bytes at once, so a width that is not a
    // multiple of four would have the last lane read past the end of its row.
    if (out_features % kFp8ColumnsPerLane != 0) {
        return false;
    }
    if (scale_a.numel() != 1 || scale_b.numel() != 1) {
        return false;
    }
    if (scale_result.has_value() && scale_result->numel() != 1) {
        return false;
    }
    int bias_kind = kFp8BiasNone;
    if (bias.has_value()) {
        if (bias->numel() != out_features || !bias->is_contiguous()) {
            return false;
        }
        if (bias->dtype() == DType::Float32) {
            bias_kind = kFp8BiasFloat;
        } else if (bias->dtype() == DType::Float16) {
            bias_kind = kFp8BiasHalf;
        } else if (bias->dtype() == DType::BFloat16) {
            bias_kind = kFp8BiasBFloat16;
        } else {
            return false;
        }
    }
    const DType out_dtype = out.dtype();
    if (out_dtype != DType::Float32 && out_dtype != DType::Float16 &&
        out_dtype != DType::BFloat16) {
        return false;
    }
    if (self.stride(1) != 1 || self.stride(0) != reduction) {
        return false;
    }
    if (mat2.stride(1) != 1 || mat2.stride(0) != out_features) {
        return false;
    }
    if (!out.is_contiguous() || out.numel() != rows * out_features) {
        return false;
    }

    const bool e5m2 = a_dtype == DType::Float8_e5m2;
    const std::optional<Tensor> result_scale_holder =
        scale_result.has_value()
            ? std::optional<Tensor>(scale_result->contiguous())
            : std::nullopt;
    const std::optional<Tensor> bias_holder =
        bias.has_value() ? std::optional<Tensor>(bias->contiguous()) : std::nullopt;

    const int64_t column_blocks =
        (out_features + kFp8ColumnsPerBlock - 1) / kFp8ColumnsPerBlock;
    const int64_t splits = pickSplits(column_blocks, reduction);
    std::optional<Tensor> partial_holder;
    if (splits > 1) {
        partial_holder = Tensor::empty({splits, rows, out_features},
                                       DType::Float32, self.device());
    }

    const uint8_t* activation_ptr = static_cast<const uint8_t*>(self.data_ptr());
    const uint8_t* weight_ptr = static_cast<const uint8_t*>(mat2.data_ptr());
    const float* scale_a_ptr = static_cast<const float*>(scale_a.data_ptr());
    const float* scale_b_ptr = static_cast<const float*>(scale_b.data_ptr());
    const void* bias_ptr =
        bias_holder.has_value() ? bias_holder->data_ptr() : nullptr;
    const float* result_scale_ptr =
        result_scale_holder.has_value()
            ? static_cast<const float*>(result_scale_holder->data_ptr())
            : nullptr;
    float* partial_ptr =
        partial_holder.has_value()
            ? static_cast<float*>(partial_holder->data_ptr())
            : nullptr;
    void* out_ptr = out.data_ptr();
    const cudaStream_t stream = getCurrentCUDAStream().stream();

    // Every row count the path accepts is instantiated at its own width.  A
    // shared wider kernel would either read activation rows the batch does not
    // have or, with a runtime bound inside the unrolled row loop, lose the
    // unrolling altogether -- the same kernel measured 74 us instead of 34 us on
    // a 4096 square.
    switch (rows) {
        case 1:
            launchByDType<1>(activation_ptr, weight_ptr, scale_a_ptr,
                             scale_b_ptr, bias_ptr, bias_kind, result_scale_ptr,
                             out_ptr, partial_ptr, splits, out_dtype, e5m2,
                             reduction, out_features, stream);
            break;
        case 2:
            launchByDType<2>(activation_ptr, weight_ptr, scale_a_ptr,
                             scale_b_ptr, bias_ptr, bias_kind, result_scale_ptr,
                             out_ptr, partial_ptr, splits, out_dtype, e5m2,
                             reduction, out_features, stream);
            break;
        case 3:
            launchByDType<3>(activation_ptr, weight_ptr, scale_a_ptr,
                             scale_b_ptr, bias_ptr, bias_kind, result_scale_ptr,
                             out_ptr, partial_ptr, splits, out_dtype, e5m2,
                             reduction, out_features, stream);
            break;
        case 4:
            launchByDType<4>(activation_ptr, weight_ptr, scale_a_ptr,
                             scale_b_ptr, bias_ptr, bias_kind, result_scale_ptr,
                             out_ptr, partial_ptr, splits, out_dtype, e5m2,
                             reduction, out_features, stream);
            break;
        case 5:
            launchByDType<5>(activation_ptr, weight_ptr, scale_a_ptr,
                             scale_b_ptr, bias_ptr, bias_kind, result_scale_ptr,
                             out_ptr, partial_ptr, splits, out_dtype, e5m2,
                             reduction, out_features, stream);
            break;
        case 6:
            launchByDType<6>(activation_ptr, weight_ptr, scale_a_ptr,
                             scale_b_ptr, bias_ptr, bias_kind, result_scale_ptr,
                             out_ptr, partial_ptr, splits, out_dtype, e5m2,
                             reduction, out_features, stream);
            break;
        case 7:
            launchByDType<7>(activation_ptr, weight_ptr, scale_a_ptr,
                             scale_b_ptr, bias_ptr, bias_kind, result_scale_ptr,
                             out_ptr, partial_ptr, splits, out_dtype, e5m2,
                             reduction, out_features, stream);
            break;
        case 8:
            launchByDType<8>(activation_ptr, weight_ptr, scale_a_ptr,
                             scale_b_ptr, bias_ptr, bias_kind, result_scale_ptr,
                             out_ptr, partial_ptr, splits, out_dtype, e5m2,
                             reduction, out_features, stream);
            break;
        case 9:
            launchByDType<9>(activation_ptr, weight_ptr, scale_a_ptr,
                             scale_b_ptr, bias_ptr, bias_kind, result_scale_ptr,
                             out_ptr, partial_ptr, splits, out_dtype, e5m2,
                             reduction, out_features, stream);
            break;
        case 10:
            launchByDType<10>(activation_ptr, weight_ptr, scale_a_ptr,
                             scale_b_ptr, bias_ptr, bias_kind, result_scale_ptr,
                             out_ptr, partial_ptr, splits, out_dtype, e5m2,
                             reduction, out_features, stream);
            break;
        case 11:
            launchByDType<11>(activation_ptr, weight_ptr, scale_a_ptr,
                             scale_b_ptr, bias_ptr, bias_kind, result_scale_ptr,
                             out_ptr, partial_ptr, splits, out_dtype, e5m2,
                             reduction, out_features, stream);
            break;
        case 12:
            launchByDType<12>(activation_ptr, weight_ptr, scale_a_ptr,
                             scale_b_ptr, bias_ptr, bias_kind, result_scale_ptr,
                             out_ptr, partial_ptr, splits, out_dtype, e5m2,
                             reduction, out_features, stream);
            break;
        case 13:
            launchByDType<13>(activation_ptr, weight_ptr, scale_a_ptr,
                             scale_b_ptr, bias_ptr, bias_kind, result_scale_ptr,
                             out_ptr, partial_ptr, splits, out_dtype, e5m2,
                             reduction, out_features, stream);
            break;
        case 14:
            launchByDType<14>(activation_ptr, weight_ptr, scale_a_ptr,
                             scale_b_ptr, bias_ptr, bias_kind, result_scale_ptr,
                             out_ptr, partial_ptr, splits, out_dtype, e5m2,
                             reduction, out_features, stream);
            break;
        case 15:
            launchByDType<15>(activation_ptr, weight_ptr, scale_a_ptr,
                             scale_b_ptr, bias_ptr, bias_kind, result_scale_ptr,
                             out_ptr, partial_ptr, splits, out_dtype, e5m2,
                             reduction, out_features, stream);
            break;
        case 16:
            launchByDType<16>(activation_ptr, weight_ptr, scale_a_ptr,
                             scale_b_ptr, bias_ptr, bias_kind, result_scale_ptr,
                             out_ptr, partial_ptr, splits, out_dtype, e5m2,
                             reduction, out_features, stream);
            break;
    }
    const cudaError_t status = cudaGetLastError();
    if (status != cudaSuccess) {
        TP_THROW(RuntimeError, cudaGetErrorString(status));
    }
    return true;
}

// ---------------------------------------------------------------------------
// Transposed row-major [N, K] FP8 kernels:
//   1. FP8 x FP8 warp-per-row GEMV (M <= 16, TensorWise or RowWise scales,
//      zero transpose copy of weight).
//   2. BF16/FP16 x FP8 weight-only warp-per-row GEMV (M <= 16) + wide
//      vectorized dequant + cuBLAS (M > 16) via `_weight_fp8_mm`.
//   3. Vectorized FP8 -> BF16/FP16 dequant + cuBLAS TC GEMM for pre-sm89
//      emulated `_scaled_mm`.
// ---------------------------------------------------------------------------

namespace {

constexpr int kFp8RowWarpsPerBlock = 8;
constexpr int kFp8RowColsPerWarp = 4;

template <bool kBFloat16>
__device__ __forceinline__ float fp8HalfLo(uint32_t word) {
    if constexpr (kBFloat16) {
        return __uint_as_float((word & 0xffffu) << 16);
    } else {
        return __half2float(
            __ushort_as_half(static_cast<unsigned short>(word & 0xffffu)));
    }
}

template <bool kBFloat16>
__device__ __forceinline__ float fp8HalfHi(uint32_t word) {
    if constexpr (kBFloat16) {
        return __uint_as_float(word & 0xffff0000u);
    } else {
        return __half2float(
            __ushort_as_half(static_cast<unsigned short>(word >> 16)));
    }
}

template <bool kE5M2>
__device__ __forceinline__ void decodeFp8x4(uint32_t word, float out[4]) {
    decodePair<kE5M2>(static_cast<uint16_t>(word & 0xffffu), &out[0], &out[1]);
    decodePair<kE5M2>(static_cast<uint16_t>(word >> 16), &out[2], &out[3]);
}

template <int kRows, int kCols, typename OutT, Fp8Fmt kFmt>
__global__ void fp8TransposedGemvKernel(
    const uint8_t* __restrict__ act, const uint8_t* __restrict__ w_rowmajor,
    const float* __restrict__ scale_a, bool rowwise_a,
    const float* __restrict__ scale_b, bool rowwise_b,
    const void* __restrict__ bias, int bias_kind,
    const float* __restrict__ scale_result, OutT* __restrict__ out,
    int64_t K, int64_t N) {
    __shared__ float lut[256];
    lut[threadIdx.x] = narrowToFloatFmt<kFmt>(static_cast<uint8_t>(threadIdx.x));
    __syncthreads();

    const int lane = threadIdx.x & 31;
    const int warp = threadIdx.x >> 5;
    const int64_t col_base =
        (static_cast<int64_t>(blockIdx.x) * kFp8RowWarpsPerBlock + warp) * kCols;
    if (col_base >= N) return;

    const int64_t npackets = K >> 4;
    const uint4* __restrict__ w_rows[kCols];
#pragma unroll
    for (int c = 0; c < kCols; ++c) {
        const int64_t owner = (col_base + c < N) ? (col_base + c) : col_base;
        w_rows[c] = reinterpret_cast<const uint4*>(w_rowmajor + owner * K);
    }

    float acc[kCols][kRows];
#pragma unroll
    for (int c = 0; c < kCols; ++c)
#pragma unroll
        for (int r = 0; r < kRows; ++r) acc[c][r] = 0.0f;

    for (int64_t p = lane; p < npackets; p += 32) {
        uint32_t ww[kCols][4];
#pragma unroll
        for (int c = 0; c < kCols; ++c) {
            const uint4 raw = w_rows[c][p];
            ww[c][0] = raw.x;
            ww[c][1] = raw.y;
            ww[c][2] = raw.z;
            ww[c][3] = raw.w;
        }
#pragma unroll
        for (int r = 0; r < kRows; ++r) {
            const uint4 raw_a =
                reinterpret_cast<const uint4*>(act + r * K)[p];
            const uint32_t aw[4] = {raw_a.x, raw_a.y, raw_a.z, raw_a.w};
#pragma unroll
            for (int g = 0; g < 4; ++g) {
                const uint32_t qa = aw[g];
                const float a0 = lut[qa & 0xffu];
                const float a1 = lut[(qa >> 8) & 0xffu];
                const float a2 = lut[(qa >> 16) & 0xffu];
                const float a3 = lut[qa >> 24];
#pragma unroll
                for (int c = 0; c < kCols; ++c) {
                    const uint32_t qw = ww[c][g];
                    float s = acc[c][r];
                    s = fmaf(a0, lut[qw & 0xffu], s);
                    s = fmaf(a1, lut[(qw >> 8) & 0xffu], s);
                    s = fmaf(a2, lut[(qw >> 16) & 0xffu], s);
                    s = fmaf(a3, lut[qw >> 24], s);
                    acc[c][r] = s;
                }
            }
        }
    }

    const float res_sc = scale_result ? __ldg(scale_result) : 1.0f;
#pragma unroll
    for (int c = 0; c < kCols; ++c) {
        const int64_t owner = col_base + c;
        if (owner >= N) continue;
        const float sb = rowwise_b ? __ldg(scale_b + owner) : __ldg(scale_b);
        const float b_val = bias ? biasAt(bias, bias_kind, owner) : 0.0f;
#pragma unroll
        for (int r = 0; r < kRows; ++r) {
            float total = acc[c][r];
#pragma unroll
            for (int offset = 16; offset > 0; offset >>= 1) {
                total += __shfl_down_sync(kFp8SubWarpMask, total, offset, 32);
            }
            if (lane == 0) {
                const float sa = rowwise_a ? __ldg(scale_a + r) : __ldg(scale_a);
                out[static_cast<int64_t>(r) * N + owner] =
                    static_cast<OutT>((total * (sa * sb) + b_val) * res_sc);
            }
        }
    }
}

template <int kRows, typename OutT, Fp8Fmt kFmt>
void launchFp8Transposed(const uint8_t* act, const uint8_t* w,
                         const float* sa, bool row_a, const float* sb,
                         bool row_b, const void* bias, int bias_kind,
                         const float* sr, void* out, int64_t K, int64_t N,
                         cudaStream_t stream) {
    // Keep accumulators spill-free: kCols=1 for kRows>=8, kCols=2 for kRows>=4.
    constexpr int kCols =
        (kRows >= 8) ? 1 : ((kRows >= 4) ? 2 : kFp8RowColsPerWarp);
    constexpr int kColsPerBlock = kFp8RowWarpsPerBlock * kCols;
    const dim3 block(kFp8RowWarpsPerBlock * 32);
    const dim3 grid(static_cast<unsigned>((N + kColsPerBlock - 1) / kColsPerBlock));
    fp8TransposedGemvKernel<kRows, kCols, OutT, kFmt>
        <<<grid, block, 0, stream>>>(act, w, sa, row_a, sb, row_b, bias,
                                     bias_kind, sr, static_cast<OutT*>(out), K,
                                     N);
}

template <int kRows, Fp8Fmt kFmt>
void launchFp8TransposedFmtOut(const uint8_t* act, const uint8_t* w,
                               const float* sa, bool row_a, const float* sb,
                               bool row_b, const void* bias, int bias_kind,
                               const float* sr, void* out, DType out_dtype,
                               int64_t K, int64_t N, cudaStream_t stream) {
    if (out_dtype == DType::BFloat16)
        launchFp8Transposed<kRows, BFloat16, kFmt>(act, w, sa, row_a, sb, row_b, bias, bias_kind, sr, out, K, N, stream);
    else if (out_dtype == DType::Float16)
        launchFp8Transposed<kRows, Half, kFmt>(act, w, sa, row_a, sb, row_b, bias, bias_kind, sr, out, K, N, stream);
    else
        launchFp8Transposed<kRows, float, kFmt>(act, w, sa, row_a, sb, row_b, bias, bias_kind, sr, out, K, N, stream);
}

template <int kRows>
void launchFp8TransposedDType(const uint8_t* act, const uint8_t* w,
                              const float* sa, bool row_a, const float* sb,
                              bool row_b, const void* bias, int bias_kind,
                              const float* sr, void* out, DType out_dtype,
                              Fp8Fmt fmt, int64_t K, int64_t N,
                              cudaStream_t stream) {
    switch (fmt) {
        case Fp8Fmt::E4M3FN:
            launchFp8TransposedFmtOut<kRows, Fp8Fmt::E4M3FN>(act, w, sa, row_a, sb, row_b, bias, bias_kind, sr, out, out_dtype, K, N, stream);
            break;
        case Fp8Fmt::E5M2:
            launchFp8TransposedFmtOut<kRows, Fp8Fmt::E5M2>(act, w, sa, row_a, sb, row_b, bias, bias_kind, sr, out, out_dtype, K, N, stream);
            break;
        case Fp8Fmt::E4M3FNUZ:
            launchFp8TransposedFmtOut<kRows, Fp8Fmt::E4M3FNUZ>(act, w, sa, row_a, sb, row_b, bias, bias_kind, sr, out, out_dtype, K, N, stream);
            break;
        case Fp8Fmt::E5M2FNUZ:
            launchFp8TransposedFmtOut<kRows, Fp8Fmt::E5M2FNUZ>(act, w, sa, row_a, sb, row_b, bias, bias_kind, sr, out, out_dtype, K, N, stream);
            break;
    }
}

bool try_fp8_transposed_gemv(const Tensor& self, const Tensor& mat2,
                             const Tensor& scale_a, const Tensor& scale_b,
                             const std::optional<Tensor>& bias,
                             const std::optional<Tensor>& scale_result,
                             Tensor& out) {
    const int64_t rows = self.size(0);
    const int64_t K = self.size(1);
    const int64_t N = mat2.size(1);
#if defined(USE_DCU)
    constexpr int64_t kMaxRows = 32;
#else
    constexpr int64_t kMaxRows = 16;
#endif
    if (rows < 1 || rows > kMaxRows || (K % 16) != 0 || K == 0 || N == 0) return false;
    const auto fmt_opt = dtypeToFp8Fmt(self.dtype());
    if (!fmt_opt.has_value() || mat2.dtype() != self.dtype()) return false;
    // mat2 must be a transposed view of a contiguous [N, K] tensor.
    if (mat2.stride(0) != 1 || mat2.stride(1) != K) return false;
    if (!self.is_contiguous() || !out.is_contiguous()) return false;
    if (((reinterpret_cast<uintptr_t>(self.data_ptr()) |
          reinterpret_cast<uintptr_t>(mat2.data_ptr())) &
         15u) != 0) {
        return false;
    }
    const bool row_a = scale_a.numel() == rows && rows > 1;
    const bool row_b = scale_b.numel() == N && N > 1;
    if (scale_a.numel() != 1 && scale_a.numel() != rows) return false;
    if (scale_b.numel() != 1 && scale_b.numel() != N) return false;
    if (scale_result.has_value() && scale_result->numel() != 1) return false;

    int bias_kind = kFp8BiasNone;
    std::optional<Tensor> bias_holder;
    if (bias.has_value()) {
        if (bias->numel() != N) return false;
        bias_holder = bias->contiguous();
        if (bias_holder->dtype() == DType::Float32) bias_kind = kFp8BiasFloat;
        else if (bias_holder->dtype() == DType::Float16) bias_kind = kFp8BiasHalf;
        else if (bias_holder->dtype() == DType::BFloat16) bias_kind = kFp8BiasBFloat16;
        else return false;
    }
    const DType out_dtype = out.dtype();
    if (out_dtype != DType::Float32 && out_dtype != DType::Float16 &&
        out_dtype != DType::BFloat16) {
        return false;
    }

    const Tensor sa_c = scale_a.dtype() == DType::Float32
                            ? scale_a.contiguous()
                            : scale_a.to(DType::Float32).contiguous();
    const Tensor sb_c = scale_b.dtype() == DType::Float32
                            ? scale_b.contiguous()
                            : scale_b.to(DType::Float32).contiguous();
    std::optional<Tensor> sr_c;
    if (scale_result.has_value()) {
        sr_c = scale_result->dtype() == DType::Float32
                   ? scale_result->contiguous()
                   : scale_result->to(DType::Float32).contiguous();
    }
    const Fp8Fmt fmt = *fmt_opt;
    const auto* act_ptr = static_cast<const uint8_t*>(self.data_ptr());
    const auto* w_ptr = static_cast<const uint8_t*>(mat2.data_ptr());
    const auto* sa_ptr = static_cast<const float*>(sa_c.data_ptr());
    const auto* sb_ptr = static_cast<const float*>(sb_c.data_ptr());
    const void* b_ptr = bias_holder ? bias_holder->data_ptr() : nullptr;
    const auto* sr_ptr = sr_c ? static_cast<const float*>(sr_c->data_ptr()) : nullptr;
    void* out_ptr = out.data_ptr();
    cudaStream_t stream = getCurrentCUDAStream().stream();

#define TP_LAUNCH_FP8_T(R)                                                    \
    launchFp8TransposedDType<R>(act_ptr, w_ptr, sa_ptr, row_a, sb_ptr, row_b, \
                                b_ptr, bias_kind, sr_ptr, out_ptr, out_dtype, \
                                fmt, K, N, stream)
    if (rows == 1) {
        TP_LAUNCH_FP8_T(1);
    } else if (rows == 2) {
        TP_LAUNCH_FP8_T(2);
    } else if (rows == 4) {
        TP_LAUNCH_FP8_T(4);
    } else if (rows == 8) {
        TP_LAUNCH_FP8_T(8);
    } else {
        // Process rows in chunks of <= 8 to stay spill-free in registers.
        int64_t r0 = 0;
        const size_t out_elem =
            out_dtype == DType::Float32 ? sizeof(float) : sizeof(uint16_t);
        while (r0 < rows) {
            const int64_t rem = rows - r0;
            const int64_t step = (rem >= 8) ? 8 : (rem >= 4) ? 4 : (rem >= 2) ? 2 : 1;
            const uint8_t* a_sub = act_ptr + r0 * K;
            const float* sa_sub = row_a ? (sa_ptr + r0) : sa_ptr;
            void* o_sub = static_cast<uint8_t*>(out_ptr) + r0 * N * out_elem;
            if (step == 8) launchFp8TransposedDType<8>(a_sub, w_ptr, sa_sub, row_a, sb_ptr, row_b, b_ptr, bias_kind, sr_ptr, o_sub, out_dtype, fmt, K, N, stream);
            else if (step == 4) launchFp8TransposedDType<4>(a_sub, w_ptr, sa_sub, row_a, sb_ptr, row_b, b_ptr, bias_kind, sr_ptr, o_sub, out_dtype, fmt, K, N, stream);
            else if (step == 2) launchFp8TransposedDType<2>(a_sub, w_ptr, sa_sub, row_a, sb_ptr, row_b, b_ptr, bias_kind, sr_ptr, o_sub, out_dtype, fmt, K, N, stream);
            else launchFp8TransposedDType<1>(a_sub, w_ptr, sa_sub, row_a, sb_ptr, row_b, b_ptr, bias_kind, sr_ptr, o_sub, out_dtype, fmt, K, N, stream);
            r0 += step;
        }
    }
#undef TP_LAUNCH_FP8_T
    const cudaError_t status = cudaGetLastError();
    if (status != cudaSuccess) {
        TP_THROW(RuntimeError, cudaGetErrorString(status));
    }
    return true;
}

// --- Weight-only BF16/FP16 x FP8 GEMV (M <= 16) ---
template <bool kBFloat16, int kRows, int kCols, bool kE5M2>
__global__ void fp8WeightOnlyGemvKernel(
    const uint16_t* __restrict__ x, const uint8_t* __restrict__ w_rowmajor,
    const float* __restrict__ scales, bool per_row_scale,
    const void* __restrict__ bias, int bias_kind, uint16_t* __restrict__ out,
    int64_t K, int64_t N) {
    __shared__ float lut[256];
    lut[threadIdx.x] = narrowToFloat<kE5M2>(static_cast<uint8_t>(threadIdx.x));
    __syncthreads();

    const int lane = threadIdx.x & 31;
    const int warp = threadIdx.x >> 5;
    const int64_t col_base =
        (static_cast<int64_t>(blockIdx.x) * kFp8RowWarpsPerBlock + warp) * kCols;
    if (col_base >= N) return;

    const int64_t npackets = K >> 4;
    const uint4* __restrict__ w_rows[kCols];
#pragma unroll
    for (int c = 0; c < kCols; ++c) {
        const int64_t owner = (col_base + c < N) ? (col_base + c) : col_base;
        w_rows[c] = reinterpret_cast<const uint4*>(w_rowmajor + owner * K);
    }

    float acc[kCols][kRows];
#pragma unroll
    for (int c = 0; c < kCols; ++c)
#pragma unroll
        for (int r = 0; r < kRows; ++r) acc[c][r] = 0.0f;

    for (int64_t p = lane; p < npackets; p += 32) {
        uint32_t ww[kCols][4];
#pragma unroll
        for (int c = 0; c < kCols; ++c) {
            const uint4 raw = w_rows[c][p];
            ww[c][0] = raw.x;
            ww[c][1] = raw.y;
            ww[c][2] = raw.z;
            ww[c][3] = raw.w;
        }
        const int64_t k_off = p << 4;
#pragma unroll
        for (int r = 0; r < kRows; ++r) {
            const uint4 x0 = *reinterpret_cast<const uint4*>(
                x + static_cast<int64_t>(r) * K + k_off);
            const uint4 x1 = *reinterpret_cast<const uint4*>(
                x + static_cast<int64_t>(r) * K + k_off + 8);
            const uint32_t xw[8] = {x0.x, x0.y, x0.z, x0.w,
                                    x1.x, x1.y, x1.z, x1.w};
#pragma unroll
            for (int g = 0; g < 4; ++g) {
                const float xv0 = fp8HalfLo<kBFloat16>(xw[g * 2 + 0]);
                const float xv1 = fp8HalfHi<kBFloat16>(xw[g * 2 + 0]);
                const float xv2 = fp8HalfLo<kBFloat16>(xw[g * 2 + 1]);
                const float xv3 = fp8HalfHi<kBFloat16>(xw[g * 2 + 1]);
#pragma unroll
                for (int c = 0; c < kCols; ++c) {
                    const uint32_t qw = ww[c][g];
                    float s = acc[c][r];
                    s = fmaf(xv0, lut[qw & 0xffu], s);
                    s = fmaf(xv1, lut[(qw >> 8) & 0xffu], s);
                    s = fmaf(xv2, lut[(qw >> 16) & 0xffu], s);
                    s = fmaf(xv3, lut[qw >> 24], s);
                    acc[c][r] = s;
                }
            }
        }
    }

#pragma unroll
    for (int c = 0; c < kCols; ++c) {
        const int64_t owner = col_base + c;
        if (owner >= N) continue;
        const float sc = per_row_scale ? __ldg(scales + owner) : __ldg(scales);
        const float b_val = bias ? biasAt(bias, bias_kind, owner) : 0.0f;
#pragma unroll
        for (int r = 0; r < kRows; ++r) {
            float total = acc[c][r];
#pragma unroll
            for (int offset = 16; offset > 0; offset >>= 1) {
                total += __shfl_down_sync(kFp8SubWarpMask, total, offset, 32);
            }
            if (lane == 0) {
                const float val = total * sc + b_val;
                if constexpr (kBFloat16) {
                    uint32_t bits = __float_as_uint(val);
                    bits += 0x7fffu + ((bits >> 16) & 1u);
                    out[static_cast<int64_t>(r) * N + owner] =
                        static_cast<uint16_t>(bits >> 16);
                } else {
                    out[static_cast<int64_t>(r) * N + owner] =
                        __half_as_ushort(__float2half(val));
                }
            }
        }
    }
}

template <bool kBFloat16, int kRows, bool kE5M2>
void launchFp8WoRows(const uint16_t* x, const uint8_t* w, const float* sc,
                     bool per_row, const void* bias, int bias_kind,
                     uint16_t* out, int64_t K, int64_t N,
                     cudaStream_t stream) {
    // Use kCols=2 for kRows>=4 to stay completely spill-free in registers.
    constexpr int kCols = (kRows >= 4) ? 2 : kFp8RowColsPerWarp;
    constexpr int kColsPerBlock = kFp8RowWarpsPerBlock * kCols;
    const dim3 block(kFp8RowWarpsPerBlock * 32);
    const dim3 grid(static_cast<unsigned>((N + kColsPerBlock - 1) / kColsPerBlock));
    fp8WeightOnlyGemvKernel<kBFloat16, kRows, kCols, kE5M2>
        <<<grid, block, 0, stream>>>(x, w, sc, per_row, bias, bias_kind, out, K,
                                     N);
}

template <bool kBFloat16, bool kE5M2>
void launchFp8WoGemv(const uint16_t* x, const uint8_t* w, const float* sc,
                     bool per_row, const void* bias, int bias_kind,
                     uint16_t* out, int64_t M, int64_t K, int64_t N,
                     cudaStream_t stream) {
    int64_t r0 = 0;
    while (r0 < M) {
        const int64_t rem = M - r0;
        const int64_t step = (rem >= 4) ? 4 : (rem >= 2) ? 2 : 1;
        const uint16_t* x_sub = x + r0 * K;
        uint16_t* o_sub = out + r0 * N;
        if (step == 4) launchFp8WoRows<kBFloat16, 4, kE5M2>(x_sub, w, sc, per_row, bias, bias_kind, o_sub, K, N, stream);
        else if (step == 2) launchFp8WoRows<kBFloat16, 2, kE5M2>(x_sub, w, sc, per_row, bias, bias_kind, o_sub, K, N, stream);
        else launchFp8WoRows<kBFloat16, 1, kE5M2>(x_sub, w, sc, per_row, bias, bias_kind, o_sub, K, N, stream);
        r0 += step;
    }
}

template <typename HalfT>
__device__ __forceinline__ uint16_t fp8FloatToHalfBits(float v);

template <>
__device__ __forceinline__ uint16_t fp8FloatToHalfBits<__nv_bfloat16>(float v) {
#if defined(USE_METAX) || defined(USE_DCU)
    return tensorplay::detail::float_to_bfloat16_bits(v);
#else
    return __bfloat16_as_ushort(__float2bfloat16(v));
#endif
}

template <>
__device__ __forceinline__ uint16_t fp8FloatToHalfBits<__half>(float v) {
    return __half_as_ushort(__float2half(v));
}

template <typename HalfT>
__device__ __forceinline__ HalfT fp8FloatToHalf(float v);

template <>
__device__ __forceinline__ __nv_bfloat16 fp8FloatToHalf<__nv_bfloat16>(float v) {
#if defined(USE_METAX) || defined(USE_DCU)
    const uint16_t bits = tensorplay::detail::float_to_bfloat16_bits(v);
    return *reinterpret_cast<const __nv_bfloat16*>(&bits);
#else
    return __float2bfloat16(v);
#endif
}

template <>
__device__ __forceinline__ __half fp8FloatToHalf<__half>(float v) {
    return __float2half(v);
}

__device__ __forceinline__ float load_fp8_row_scale(
    const float* __restrict__ scales,
    int scale_mode,
    bool scale_transposed,
    int64_t scale_stride0,
    int shift_r,
    int shift_c,
    int64_t r,
    int64_t c) {
    if (scale_mode == 0) {
        return __ldg(scales);
    }
    if (scale_mode == 1) {
        return __ldg(scales + r);
    }
    if (scale_mode == 2) {
        // BlockWise1xB: [M, k_blocks] for lhs, [k_blocks, N] for transposed rhs.
        if (scale_transposed) {
            return __ldg(scales + (c >> shift_c) * scale_stride0 + r);
        }
        return __ldg(scales + r * scale_stride0 + (c >> shift_c));
    }
    // BlockWiseBxB: [m_blocks, k_blocks] for lhs, [k_blocks, n_blocks] for transposed rhs.
    if (scale_transposed) {
        return __ldg(scales + (c >> shift_c) * scale_stride0 + (r >> shift_r));
    }
    return __ldg(scales + (r >> shift_r) * scale_stride0 + (c >> shift_c));
}

// Vectorized 16-element FP8 -> BF16/FP16 scaled dequantization kernel.
// Because every supported block size is a multiple of 16, each 16-element
// vector pack along `cols` shares a single scale factor for TensorWise,
// RowWise, 1xB, and BxB scaling.
template <typename HalfT, Fp8Fmt kFmt>
__global__ void fp8_dequant_vec16_kernel(const uint8_t* __restrict__ src,
                                         const float* __restrict__ scales,
                                         int scale_mode,
                                         bool scale_transposed,
                                         int64_t scale_stride0,
                                         int shift_r,
                                         int shift_c,
                                         int64_t rows,
                                         int64_t cols,
                                         HalfT* __restrict__ dst) {
    __shared__ float lut[256];
    lut[threadIdx.x] = narrowToFloatFmt<kFmt>(static_cast<uint8_t>(threadIdx.x));
    __syncthreads();

    const int64_t c_packs = cols >> 4;
    const int64_t total = rows * c_packs;
    const uint4* src_v = reinterpret_cast<const uint4*>(src);
    uint4* dst_v = reinterpret_cast<uint4*>(dst);
    for (int64_t idx = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
         idx < total;
         idx += static_cast<int64_t>(gridDim.x) * blockDim.x) {
        const int64_t r = idx / c_packs;
        const int64_t c = (idx - r * c_packs) << 4;
        const float sc = load_fp8_row_scale(
            scales, scale_mode, scale_transposed, scale_stride0,
            shift_r, shift_c, r, c);
        const uint4 raw = src_v[idx];
        const uint32_t words[4] = {raw.x, raw.y, raw.z, raw.w};
        uint32_t out_w[8];
#pragma unroll
        for (int g = 0; g < 4; ++g) {
            const uint32_t qw = words[g];
            const uint16_t h0 = fp8FloatToHalfBits<HalfT>(lut[qw & 0xffu] * sc);
            const uint16_t h1 = fp8FloatToHalfBits<HalfT>(lut[(qw >> 8) & 0xffu] * sc);
            const uint16_t h2 = fp8FloatToHalfBits<HalfT>(lut[(qw >> 16) & 0xffu] * sc);
            const uint16_t h3 = fp8FloatToHalfBits<HalfT>(lut[qw >> 24] * sc);
            out_w[g * 2 + 0] =
                static_cast<uint32_t>(h0) | (static_cast<uint32_t>(h1) << 16);
            out_w[g * 2 + 1] =
                static_cast<uint32_t>(h2) | (static_cast<uint32_t>(h3) << 16);
        }
        dst_v[idx * 2 + 0] = make_uint4(out_w[0], out_w[1], out_w[2], out_w[3]);
        dst_v[idx * 2 + 1] = make_uint4(out_w[4], out_w[5], out_w[6], out_w[7]);
    }
}

template <typename HalfT, Fp8Fmt kFmt>
__global__ void fp8_dequant_scalar_kernel(const uint8_t* __restrict__ src,
                                          const float* __restrict__ scales,
                                          int scale_mode,
                                          bool scale_transposed,
                                          int64_t scale_stride0,
                                          int shift_r,
                                          int shift_c,
                                          int64_t rows,
                                          int64_t cols,
                                          HalfT* __restrict__ dst) {
    __shared__ float lut[256];
    lut[threadIdx.x] = narrowToFloatFmt<kFmt>(static_cast<uint8_t>(threadIdx.x));
    __syncthreads();

    const int64_t total = rows * cols;
    for (int64_t i = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
         i < total;
         i += static_cast<int64_t>(gridDim.x) * blockDim.x) {
        const int64_t r = i / cols;
        const int64_t c = i - r * cols;
        const float sc = load_fp8_row_scale(
            scales, scale_mode, scale_transposed, scale_stride0,
            shift_r, shift_c, r, c);
        dst[i] = fp8FloatToHalf<HalfT>(lut[src[i]] * sc);
    }
}

// Vectorized 16-element scale variant for non-transposed [K, N] FP8 rhs matrix.
template <typename HalfT, Fp8Fmt kFmt>
__global__ void fp8_dequant_colscale_vec16_kernel(
    const uint8_t* __restrict__ src,
    const float* __restrict__ scales,
    int scale_mode,
    int64_t scale_stride0,
    int shift_r,
    int shift_c,
    int64_t rows,
    int64_t cols,
    HalfT* __restrict__ dst) {
    __shared__ float lut[256];
    lut[threadIdx.x] = narrowToFloatFmt<kFmt>(static_cast<uint8_t>(threadIdx.x));
    __syncthreads();

    const int64_t c_packs = cols >> 4;
    const int64_t total = rows * c_packs;
    const uint4* src_v = reinterpret_cast<const uint4*>(src);
    uint4* dst_v = reinterpret_cast<uint4*>(dst);
    for (int64_t idx = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
         idx < total;
         idx += static_cast<int64_t>(gridDim.x) * blockDim.x) {
        const int64_t r = idx / c_packs;
        const int64_t c = (idx - r * c_packs) << 4;
        const uint4 raw = src_v[idx];
        const uint32_t words[4] = {raw.x, raw.y, raw.z, raw.w};
        uint32_t out_w[8];
        if (scale_mode == 0 || scale_mode == 3) {
            const float sc = (scale_mode == 0)
                ? __ldg(scales)
                : __ldg(scales + (r >> shift_r) * scale_stride0 + (c >> shift_c));
#pragma unroll
            for (int g = 0; g < 4; ++g) {
                const uint32_t qw = words[g];
                const uint16_t h0 = fp8FloatToHalfBits<HalfT>(lut[qw & 0xffu] * sc);
                const uint16_t h1 = fp8FloatToHalfBits<HalfT>(lut[(qw >> 8) & 0xffu] * sc);
                const uint16_t h2 = fp8FloatToHalfBits<HalfT>(lut[(qw >> 16) & 0xffu] * sc);
                const uint16_t h3 = fp8FloatToHalfBits<HalfT>(lut[qw >> 24] * sc);
                out_w[g * 2 + 0] =
                    static_cast<uint32_t>(h0) | (static_cast<uint32_t>(h1) << 16);
                out_w[g * 2 + 1] =
                    static_cast<uint32_t>(h2) | (static_cast<uint32_t>(h3) << 16);
            }
        } else {
            const float* sc_row = (scale_mode == 1)
                ? (scales + c)
                : (scales + (r >> shift_r) * scale_stride0 + c);
#pragma unroll
            for (int g = 0; g < 4; ++g) {
                const uint32_t qw = words[g];
                const float s0 = __ldg(sc_row + g * 4 + 0);
                const float s1 = __ldg(sc_row + g * 4 + 1);
                const float s2 = __ldg(sc_row + g * 4 + 2);
                const float s3 = __ldg(sc_row + g * 4 + 3);
                const uint16_t h0 = fp8FloatToHalfBits<HalfT>(lut[qw & 0xffu] * s0);
                const uint16_t h1 = fp8FloatToHalfBits<HalfT>(lut[(qw >> 8) & 0xffu] * s1);
                const uint16_t h2 = fp8FloatToHalfBits<HalfT>(lut[(qw >> 16) & 0xffu] * s2);
                const uint16_t h3 = fp8FloatToHalfBits<HalfT>(lut[qw >> 24] * s3);
                out_w[g * 2 + 0] =
                    static_cast<uint32_t>(h0) | (static_cast<uint32_t>(h1) << 16);
                out_w[g * 2 + 1] =
                    static_cast<uint32_t>(h2) | (static_cast<uint32_t>(h3) << 16);
            }
        }
        dst_v[idx * 2 + 0] = make_uint4(out_w[0], out_w[1], out_w[2], out_w[3]);
        dst_v[idx * 2 + 1] = make_uint4(out_w[4], out_w[5], out_w[6], out_w[7]);
    }
}

// Scalar fallback scale variant for non-transposed [K, N] FP8 rhs matrix.
template <typename HalfT, Fp8Fmt kFmt>
__global__ void fp8_dequant_colscale_kernel(const uint8_t* __restrict__ src,
                                            const float* __restrict__ scales,
                                            int scale_mode,
                                            int64_t scale_stride0,
                                            int shift_r,
                                            int shift_c,
                                            int64_t rows,
                                            int64_t cols,
                                            HalfT* __restrict__ dst) {
    __shared__ float lut[256];
    lut[threadIdx.x] = narrowToFloatFmt<kFmt>(static_cast<uint8_t>(threadIdx.x));
    __syncthreads();

    const int64_t total = rows * cols;
    for (int64_t i = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
         i < total;
         i += static_cast<int64_t>(gridDim.x) * blockDim.x) {
        const int64_t r = i / cols;
        const int64_t c = i - r * cols;
        float sc;
        if (scale_mode == 0) {
            sc = __ldg(scales);
        } else if (scale_mode == 1) {
            sc = __ldg(scales + c);
        } else if (scale_mode == 2) {
            // BlockWise1xB: [k_blocks, N]
            sc = __ldg(scales + (r >> shift_r) * scale_stride0 + c);
        } else {
            // BlockWiseBxB: [k_blocks, n_blocks]
            sc = __ldg(scales + (r >> shift_r) * scale_stride0 + (c >> shift_c));
        }
        dst[i] = fp8FloatToHalf<HalfT>(lut[src[i]] * sc);
    }
}

template <typename HalfT>
__global__ void add_bias_rows_kernel(HalfT* __restrict__ out,
                                     const void* __restrict__ bias,
                                     int bias_kind, int64_t M, int64_t N) {
    const int64_t total = M * N;
    for (int64_t i = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
         i < total;
         i += static_cast<int64_t>(gridDim.x) * blockDim.x) {
        const int64_t col = i % N;
        float v;
        if constexpr (std::is_same_v<HalfT, __nv_bfloat16>) {
#if defined(USE_METAX) || defined(USE_DCU)
            v = tensorplay::detail::bfloat16_to_float_bits(
                *reinterpret_cast<const uint16_t*>(&out[i]));
#else
            v = __bfloat162float(out[i]);
#endif
        } else {
            v = __half2float(out[i]);
        }
        out[i] = fp8FloatToHalf<HalfT>(v + biasAt(bias, bias_kind, col));
    }
}

template <typename HalfT, Fp8Fmt kFmt>
void launchFp8DequantRowFmt(const uint8_t* src, const float* scales,
                            int scale_mode, bool scale_transposed,
                            int64_t scale_stride0, int shift_r, int shift_c,
                            int64_t rows, int64_t cols, HalfT* dst,
                            cudaStream_t stream) {
    const bool vec16 = (cols % 16 == 0) &&
                       ((reinterpret_cast<uintptr_t>(src) & 15u) == 0) &&
                       ((reinterpret_cast<uintptr_t>(dst) & 15u) == 0);
    if (vec16) {
        const int64_t total = rows * (cols >> 4);
        const int64_t blocks = (total + 255) / 256;
        fp8_dequant_vec16_kernel<HalfT, kFmt>
            <<<static_cast<unsigned>(blocks > 65535 ? 65535 : blocks), 256, 0,
               stream>>>(src, scales, scale_mode, scale_transposed,
                         scale_stride0, shift_r, shift_c, rows, cols, dst);
    } else {
        const int64_t total = rows * cols;
        const int64_t blocks = (total + 255) / 256;
        fp8_dequant_scalar_kernel<HalfT, kFmt>
            <<<static_cast<unsigned>(blocks > 65535 ? 65535 : blocks), 256, 0,
               stream>>>(src, scales, scale_mode, scale_transposed,
                         scale_stride0, shift_r, shift_c, rows, cols, dst);
    }
}

template <typename HalfT>
void launchFp8DequantRowByFmt(Fp8Fmt fmt, const uint8_t* src,
                              const float* scales, int scale_mode,
                              bool scale_transposed, int64_t scale_stride0,
                              int shift_r, int shift_c, int64_t rows,
                              int64_t cols, HalfT* dst, cudaStream_t stream) {
    switch (fmt) {
        case Fp8Fmt::E4M3FN:
            launchFp8DequantRowFmt<HalfT, Fp8Fmt::E4M3FN>(
                src, scales, scale_mode, scale_transposed, scale_stride0,
                shift_r, shift_c, rows, cols, dst, stream);
            break;
        case Fp8Fmt::E5M2:
            launchFp8DequantRowFmt<HalfT, Fp8Fmt::E5M2>(
                src, scales, scale_mode, scale_transposed, scale_stride0,
                shift_r, shift_c, rows, cols, dst, stream);
            break;
        case Fp8Fmt::E4M3FNUZ:
            launchFp8DequantRowFmt<HalfT, Fp8Fmt::E4M3FNUZ>(
                src, scales, scale_mode, scale_transposed, scale_stride0,
                shift_r, shift_c, rows, cols, dst, stream);
            break;
        case Fp8Fmt::E5M2FNUZ:
            launchFp8DequantRowFmt<HalfT, Fp8Fmt::E5M2FNUZ>(
                src, scales, scale_mode, scale_transposed, scale_stride0,
                shift_r, shift_c, rows, cols, dst, stream);
            break;
    }
}

template <typename HalfT, Fp8Fmt kFmt>
void launchFp8DequantColFmt(const uint8_t* src, const float* scales,
                            int scale_mode, int64_t scale_stride0,
                            int shift_r, int shift_c, int64_t rows,
                            int64_t cols, HalfT* dst, cudaStream_t stream) {
    const bool vec16 = (cols % 16 == 0) &&
                       ((reinterpret_cast<uintptr_t>(src) & 15u) == 0) &&
                       ((reinterpret_cast<uintptr_t>(dst) & 15u) == 0);
    if (vec16) {
        const int64_t total = rows * (cols >> 4);
        const int64_t blocks = (total + 255) / 256;
        fp8_dequant_colscale_vec16_kernel<HalfT, kFmt>
            <<<static_cast<unsigned>(blocks > 65535 ? 65535 : blocks), 256, 0,
               stream>>>(src, scales, scale_mode, scale_stride0,
                         shift_r, shift_c, rows, cols, dst);
    } else {
        const int64_t total = rows * cols;
        const int64_t blocks = (total + 255) / 256;
        fp8_dequant_colscale_kernel<HalfT, kFmt>
            <<<static_cast<unsigned>(blocks > 65535 ? 65535 : blocks), 256, 0,
               stream>>>(src, scales, scale_mode, scale_stride0,
                         shift_r, shift_c, rows, cols, dst);
    }
}

template <typename HalfT>
void launchFp8DequantColByFmt(Fp8Fmt fmt, const uint8_t* src,
                              const float* scales, int scale_mode,
                              int64_t scale_stride0, int shift_r, int shift_c,
                              int64_t rows, int64_t cols, HalfT* dst,
                              cudaStream_t stream) {
    switch (fmt) {
        case Fp8Fmt::E4M3FN:
            launchFp8DequantColFmt<HalfT, Fp8Fmt::E4M3FN>(
                src, scales, scale_mode, scale_stride0, shift_r, shift_c,
                rows, cols, dst, stream);
            break;
        case Fp8Fmt::E5M2:
            launchFp8DequantColFmt<HalfT, Fp8Fmt::E5M2>(
                src, scales, scale_mode, scale_stride0, shift_r, shift_c,
                rows, cols, dst, stream);
            break;
        case Fp8Fmt::E4M3FNUZ:
            launchFp8DequantColFmt<HalfT, Fp8Fmt::E4M3FNUZ>(
                src, scales, scale_mode, scale_stride0, shift_r, shift_c,
                rows, cols, dst, stream);
            break;
        case Fp8Fmt::E5M2FNUZ:
            launchFp8DequantColFmt<HalfT, Fp8Fmt::E5M2FNUZ>(
                src, scales, scale_mode, scale_stride0, shift_r, shift_c,
                rows, cols, dst, stream);
            break;
    }
}

template <typename HalfT, bool kE5M2>
void launchFp8DequantRow(const uint8_t* src, const float* scales,
                         int scale_mode, bool scale_transposed,
                         int64_t scale_stride0, int64_t rows, int64_t cols,
                         HalfT* dst, cudaStream_t stream) {
    launchFp8DequantRowFmt<HalfT, kE5M2 ? Fp8Fmt::E5M2 : Fp8Fmt::E4M3FN>(
        src, scales, scale_mode, scale_transposed, scale_stride0, 7, 7,
        rows, cols, dst, stream);
}

inline int fp8_pow2_shift(int block_size) {
    if (block_size < 16 || (block_size & (block_size - 1)) != 0) {
        return -1;
    }
    int s = 0;
    while ((1 << s) < block_size) {
        ++s;
    }
    return s;
}

}  // namespace

bool try_fp8_emulated_half_mm(const Tensor& mat1, const Tensor& mat2,
                              const Tensor& scale_a, const Tensor& scale_b,
                              Fp8EmulatedScaleMode mode_a,
                              Fp8EmulatedScaleMode mode_b,
                              const std::optional<Tensor>& bias,
                              const std::optional<Tensor>& scale_result,
                              Tensor& out,
                              int block_size_k,
                              int block_size_mn) {
    if (scale_result.has_value()) return false;
    const DType out_dtype = out.dtype();
    if (out_dtype != DType::BFloat16 && out_dtype != DType::Float16) return false;
    if (!mat1.device().is_cuda() || !mat2.device().is_cuda() || !out.device().is_cuda())
        return false;
    const auto a_fmt_opt = dtypeToFp8Fmt(mat1.dtype());
    const auto b_fmt_opt = dtypeToFp8Fmt(mat2.dtype());
    if (!a_fmt_opt.has_value() || !b_fmt_opt.has_value())
        return false;

    const int shift_k = fp8_pow2_shift(block_size_k);
    const int shift_mn = fp8_pow2_shift(block_size_mn);
    if (shift_k < 0 || shift_mn < 0) return false;

    const int64_t M = mat1.size(0);
    const int64_t K = mat1.size(1);
    const int64_t N = mat2.size(1);
    if (M == 0 || K == 0 || N == 0) return false;

    const int sa_mode = static_cast<int>(mode_a);
    const int sb_mode = static_cast<int>(mode_b);
    const int64_t k_blocks = (K + block_size_k - 1) / block_size_k;
    const int64_t n_blocks = (N + block_size_mn - 1) / block_size_mn;
    const int64_t sa_stride0 =
        (mode_a == Fp8EmulatedScaleMode::BlockWise1x128 ||
         mode_a == Fp8EmulatedScaleMode::BlockWise128x128)
            ? k_blocks
            : 1;
    const int64_t sb_stride0 =
        (mode_b == Fp8EmulatedScaleMode::BlockWise1x128)
            ? N
            : (mode_b == Fp8EmulatedScaleMode::BlockWise128x128 ? n_blocks : 1);

    const Tensor a_c = mat1.contiguous();
    const Tensor sa_c = scale_a.dtype() == DType::Float32
                            ? scale_a.contiguous()
                            : scale_a.to(DType::Float32).contiguous();
    const Tensor sb_c = scale_b.dtype() == DType::Float32
                            ? scale_b.contiguous()
                            : scale_b.to(DType::Float32).contiguous();
    const bool mat2_transposed =
        !mat2.is_contiguous() && mat2.dim() == 2 &&
        mat2.stride(0) == 1 && mat2.stride(1) == K;

    const Fp8Fmt a_fmt = *a_fmt_opt;
    const Fp8Fmt b_fmt = *b_fmt_opt;
    cudaStream_t stream = getCurrentCUDAStream().stream();

    Tensor a_half = Tensor::empty({M, K}, out_dtype, mat1.device());
    Tensor b_half = mat2_transposed
                        ? Tensor::empty({N, K}, out_dtype, mat2.device())
                        : Tensor::empty({K, N}, out_dtype, mat2.device());
    const Tensor b_src = mat2_transposed ? mat2 : mat2.contiguous();
    const bool out_was_contig = out.is_contiguous();
    Tensor out_work = out_was_contig ? out : Tensor::empty({M, N}, out_dtype, out.device());

    auto run_dequant_and_gemm = [&](auto tag) -> bool {
        using HalfT = decltype(tag);
        launchFp8DequantRowByFmt<HalfT>(
            a_fmt, static_cast<const uint8_t*>(a_c.data_ptr()),
            static_cast<const float*>(sa_c.data_ptr()), sa_mode, false,
            sa_stride0, shift_mn, shift_k, M, K,
            reinterpret_cast<HalfT*>(a_half.data_ptr()), stream);
        if (mat2_transposed) {
            launchFp8DequantRowByFmt<HalfT>(
                b_fmt, static_cast<const uint8_t*>(b_src.data_ptr()),
                static_cast<const float*>(sb_c.data_ptr()), sb_mode, true,
                sb_stride0, shift_mn, shift_k, N, K,
                reinterpret_cast<HalfT*>(b_half.data_ptr()), stream);
        } else {
            launchFp8DequantColByFmt<HalfT>(
                b_fmt, static_cast<const uint8_t*>(b_src.data_ptr()),
                static_cast<const float*>(sb_c.data_ptr()), sb_mode, sb_stride0,
                shift_k, shift_mn, K, N,
                reinterpret_cast<HalfT*>(b_half.data_ptr()), stream);
        }

#if defined(USE_DCU)
        // Route through the cached hipBLASLt matrix-core GEMM path on DCU
        // (supports fused bias epilogue when bias dtype matches output dtype).
        const Tensor b_view = mat2_transposed ? b_half.transpose(0, 1) : b_half;
        const bool can_fuse_bias =
            bias.has_value() && bias->dtype() == out_dtype;
        Tensor bias_c;
        if (can_fuse_bias) {
            bias_c = bias->contiguous();
        }
        gemm_impl(a_half, b_view, out_work, 1.0, 0.0,
                  can_fuse_bias ? &bias_c : nullptr);
        if (bias.has_value() && !can_fuse_bias) {
            const Tensor bc = bias->contiguous();
            int bkind = kFp8BiasFloat;
            if (bc.dtype() == DType::Float16) bkind = kFp8BiasHalf;
            else if (bc.dtype() == DType::BFloat16) bkind = kFp8BiasBFloat16;
            const int64_t total = M * N;
            const int64_t blocks = (total + 255) / 256;
            add_bias_rows_kernel<HalfT>
                <<<static_cast<unsigned>(blocks > 65535 ? 65535 : blocks), 256,
                   0, stream>>>(reinterpret_cast<HalfT*>(out_work.data_ptr()),
                                bc.data_ptr(), bkind, M, N);
        }
        return true;
#else
        const cudaDataType_t cuda_t =
            std::is_same_v<HalfT, __nv_bfloat16> ? CUDA_R_16BF : CUDA_R_16F;
        const auto handle = CUDAContext::getCublasHandle();
        if (cublasSetStream(handle, stream) != CUBLAS_STATUS_SUCCESS)
            return false;
        cublasSetPointerMode(handle, CUBLAS_POINTER_MODE_HOST);
        const float alpha = 1.0f;
        const float beta = 0.0f;
        const cublasOperation_t op_b = mat2_transposed ? CUBLAS_OP_T : CUBLAS_OP_N;
        const int ldb = static_cast<int>(mat2_transposed ? K : N);
        const auto st = cublasGemmEx(
            handle, op_b, CUBLAS_OP_N, static_cast<int>(N), static_cast<int>(M),
            static_cast<int>(K), &alpha, b_half.data_ptr(), cuda_t, ldb,
            a_half.data_ptr(), cuda_t, static_cast<int>(K), &beta,
            out_work.data_ptr(), cuda_t, static_cast<int>(N), CUBLAS_COMPUTE_32F,
            CUBLAS_GEMM_DEFAULT_TENSOR_OP);
        if (st != CUBLAS_STATUS_SUCCESS) return false;

        if (bias.has_value()) {
            const Tensor bc = bias->contiguous();
            int bkind = kFp8BiasFloat;
            if (bc.dtype() == DType::Float16) bkind = kFp8BiasHalf;
            else if (bc.dtype() == DType::BFloat16) bkind = kFp8BiasBFloat16;
            const int64_t total = M * N;
            const int64_t blocks = (total + 255) / 256;
            add_bias_rows_kernel<HalfT>
                <<<static_cast<unsigned>(blocks > 65535 ? 65535 : blocks), 256,
                   0, stream>>>(reinterpret_cast<HalfT*>(out_work.data_ptr()),
                                bc.data_ptr(), bkind, M, N);
        }
        return true;
#endif
    };

    bool ok = false;
    if (out_dtype == DType::BFloat16) {
        ok = run_dequant_and_gemm(__nv_bfloat16{});
    } else {
        ok = run_dequant_and_gemm(__half{});
    }
    if (ok) {
        const cudaError_t status = cudaGetLastError();
        if (status != cudaSuccess) {
            TP_THROW(RuntimeError, cudaGetErrorString(status));
        }
        if (!out_was_contig) {
            out.copy_(out_work);
        }
    }
    return ok;
}

Tensor _weight_fp8_mm_cuda(const Tensor& self, const Tensor& weight_fp8,
                           const Tensor& scale,
                           const std::optional<Tensor>& bias) {
    TP_CHECK(self.dim() == 2 && weight_fp8.dim() == 2,
             "_weight_fp8_mm: expected 2-D activation [M, K] and weight [N, K]");
    TP_CHECK(self.device().is_cuda() && weight_fp8.device().is_cuda(),
             "_weight_fp8_mm: expected CUDA tensors");
    TP_CHECK(weight_fp8.dtype() == DType::Float8_e4m3fn ||
                 weight_fp8.dtype() == DType::Float8_e5m2,
             "_weight_fp8_mm: expected FP8 weight");
    const int64_t M = self.size(0);
    const int64_t K = self.size(1);
    const int64_t N = weight_fp8.size(0);
    TP_CHECK(weight_fp8.size(1) == K, "_weight_fp8_mm: K mismatch");
    if (M == 0 || N == 0 || K == 0) {
        return Tensor::empty({M, N}, self.dtype(), self.device());
    }

    const Tensor x_c = self.contiguous();
    const Tensor w_c = weight_fp8.contiguous();
    const Tensor sc_c = scale.dtype() == DType::Float32
                            ? scale.contiguous()
                            : scale.to(DType::Float32).contiguous();
    const bool per_row = (sc_c.numel() == N && N > 1) ||
                         (sc_c.numel() == N && sc_c.numel() != 1);
    const bool e5m2 = (w_c.dtype() == DType::Float8_e5m2);

    int bias_kind = kFp8BiasNone;
    std::optional<Tensor> bias_c;
    if (bias.has_value()) {
        bias_c = bias->contiguous();
        if (bias_c->dtype() == DType::Float32) bias_kind = kFp8BiasFloat;
        else if (bias_c->dtype() == DType::Float16) bias_kind = kFp8BiasHalf;
        else if (bias_c->dtype() == DType::BFloat16) bias_kind = kFp8BiasBFloat16;
        else {
            bias_c = bias_c->to(DType::Float32).contiguous();
            bias_kind = kFp8BiasFloat;
        }
    }
    const void* b_ptr = bias_c ? bias_c->data_ptr() : nullptr;
    cudaStream_t stream = getCurrentCUDAStream().stream();

    // Narrow-batch fused warp-per-row FP8 weight-only GEMV (M <= 16).
    if (M <= 16 && (K % 16 == 0) &&
        (x_c.dtype() == DType::BFloat16 || x_c.dtype() == DType::Float16) &&
        ((reinterpret_cast<uintptr_t>(x_c.data_ptr()) |
          reinterpret_cast<uintptr_t>(w_c.data_ptr())) &
         15u) == 0) {
        Tensor out = Tensor::empty({M, N}, x_c.dtype(), x_c.device());
        const auto* x_ptr = reinterpret_cast<const uint16_t*>(x_c.data_ptr());
        const auto* w_ptr = static_cast<const uint8_t*>(w_c.data_ptr());
        const auto* sc_ptr = static_cast<const float*>(sc_c.data_ptr());
        auto* o_ptr = reinterpret_cast<uint16_t*>(out.data_ptr());
        if (x_c.dtype() == DType::BFloat16) {
            if (e5m2) launchFp8WoGemv<true, true>(x_ptr, w_ptr, sc_ptr, per_row, b_ptr, bias_kind, o_ptr, M, K, N, stream);
            else launchFp8WoGemv<true, false>(x_ptr, w_ptr, sc_ptr, per_row, b_ptr, bias_kind, o_ptr, M, K, N, stream);
        } else {
            if (e5m2) launchFp8WoGemv<false, true>(x_ptr, w_ptr, sc_ptr, per_row, b_ptr, bias_kind, o_ptr, M, K, N, stream);
            else launchFp8WoGemv<false, false>(x_ptr, w_ptr, sc_ptr, per_row, b_ptr, bias_kind, o_ptr, M, K, N, stream);
        }
        const cudaError_t status = cudaGetLastError();
        if (status != cudaSuccess) {
            TP_THROW(RuntimeError, cudaGetErrorString(status));
        }
        return out;
    }

    // Wide-batch fast path: vectorized FP8 -> BF16/FP16 row dequant + cuBLAS.
    const DType work_dtype =
        x_c.dtype() == DType::Float16 ? DType::Float16 : DType::BFloat16;
    const Tensor x_work =
        x_c.dtype() == work_dtype ? x_c : x_c.to(work_dtype).contiguous();
    Tensor w_half = Tensor::empty({N, K}, work_dtype, w_c.device());
    Tensor out_work = Tensor::empty({M, N}, work_dtype, x_c.device());

    auto run_wide = [&](auto tag) {
        using HalfT = decltype(tag);
        const cudaDataType_t cuda_t =
            std::is_same_v<HalfT, __nv_bfloat16> ? CUDA_R_16BF : CUDA_R_16F;
        if (e5m2) {
            launchFp8DequantRow<HalfT, true>(
                static_cast<const uint8_t*>(w_c.data_ptr()),
                static_cast<const float*>(sc_c.data_ptr()), per_row ? 1 : 0,
                false, 1, N, K, reinterpret_cast<HalfT*>(w_half.data_ptr()),
                stream);
        } else {
            launchFp8DequantRow<HalfT, false>(
                static_cast<const uint8_t*>(w_c.data_ptr()),
                static_cast<const float*>(sc_c.data_ptr()), per_row ? 1 : 0,
                false, 1, N, K, reinterpret_cast<HalfT*>(w_half.data_ptr()),
                stream);
        }
        const auto handle = CUDAContext::getCublasHandle();
        cublasSetStream(handle, stream);
        cublasSetPointerMode(handle, CUBLAS_POINTER_MODE_HOST);
        const float alpha = 1.0f;
        const float beta = 0.0f;
        const auto st = cublasGemmEx(
            handle, CUBLAS_OP_T, CUBLAS_OP_N, static_cast<int>(N),
            static_cast<int>(M), static_cast<int>(K), &alpha, w_half.data_ptr(),
            cuda_t, static_cast<int>(K), x_work.data_ptr(), cuda_t,
            static_cast<int>(K), &beta, out_work.data_ptr(), cuda_t,
            static_cast<int>(N), CUBLAS_COMPUTE_32F,
            CUBLAS_GEMM_DEFAULT_TENSOR_OP);
        TP_CHECK(st == CUBLAS_STATUS_SUCCESS,
                 "_weight_fp8_mm: cuBLAS GEMM failed");
        if (b_ptr != nullptr) {
            const int64_t total = M * N;
            const int64_t blocks = (total + 255) / 256;
            add_bias_rows_kernel<HalfT>
                <<<static_cast<unsigned>(blocks > 65535 ? 65535 : blocks), 256,
                   0, stream>>>(reinterpret_cast<HalfT*>(out_work.data_ptr()),
                                b_ptr, bias_kind, M, N);
        }
    };
    if (work_dtype == DType::BFloat16) run_wide(__nv_bfloat16{});
    else run_wide(__half{});
    const cudaError_t status = cudaGetLastError();
    if (status != cudaSuccess) {
        TP_THROW(RuntimeError, cudaGetErrorString(status));
    }
    return x_c.dtype() == work_dtype ? out_work : out_work.to(x_c.dtype());
}

// Fused single-pass rowwise FP8 quantization (replaces slow choose_scale +
// quantize_affine_float8 two-kernel path: ~6 us vs ~1700 us).
template <typename SrcT, bool kE5M2>
__global__ void quantize_fp8_rowwise_shared_kernel(
    const SrcT* __restrict__ x, uint8_t* __restrict__ codes,
    float* __restrict__ scales, int64_t K, float eps, float fp8_max) {
    extern __shared__ float s_row[];
    const int64_t row = static_cast<int64_t>(blockIdx.x);
    const int tid = threadIdx.x;
    const int nthreads = blockDim.x;
    const SrcT* row_ptr = x + row * K;

    float absmax = 0.0f;
    for (int64_t i = tid; i < K; i += nthreads) {
        const float v = static_cast<float>(row_ptr[i]);
        s_row[i] = v;
        absmax = fmaxf(absmax, fabsf(v));
    }
    for (int offset = 16; offset > 0; offset >>= 1) {
        absmax = fmaxf(absmax, __shfl_down_sync(kFp8SubWarpMask, absmax, offset, 32));
    }
    __shared__ float s_max[32];
    const int lane = tid & 31;
    const int warp = tid >> 5;
    if (lane == 0) s_max[warp] = absmax;
    __syncthreads();
    if (warp == 0) {
        absmax = (lane < (nthreads >> 5)) ? s_max[lane] : 0.0f;
        for (int offset = 16; offset > 0; offset >>= 1) {
            absmax = fmaxf(absmax, __shfl_down_sync(kFp8SubWarpMask, absmax, offset, 32));
        }
        if (lane == 0) s_max[0] = absmax;
    }
    __syncthreads();

    const float scale = fmaxf(s_max[0] / fp8_max, eps);
    if (tid == 0) scales[row] = scale;
    const float inv_scale = 1.0f / scale;

    uint8_t* dst = codes + row * K;
    for (int64_t i = tid; i < K; i += nthreads) {
        const float scaled = s_row[i] * inv_scale;
#if defined(USE_METAX) || defined(USE_DCU)
        dst[i] = kE5M2 ? tensorplay::detail::fp8e5m2_from_fp32_value(scaled)
                       : tensorplay::detail::fp8e4m3fn_from_fp32_value(scaled);
#else
        dst[i] = static_cast<uint8_t>(__nv_cvt_float_to_fp8(
            scaled, __NV_SATFINITE, kE5M2 ? __NV_E5M2 : __NV_E4M3));
#endif
    }
}

template <typename SrcT, bool kE5M2>
__global__ void quantize_fp8_rowwise_kernel(
    const SrcT* __restrict__ x, uint8_t* __restrict__ codes,
    float* __restrict__ scales, int64_t K, float eps, float fp8_max) {
    const int64_t row = static_cast<int64_t>(blockIdx.x);
    const int tid = threadIdx.x;
    const int nthreads = blockDim.x;
    const SrcT* row_ptr = x + row * K;

    float absmax = 0.0f;
    for (int64_t i = tid; i < K; i += nthreads) {
        absmax = fmaxf(absmax, fabsf(static_cast<float>(row_ptr[i])));
    }
    for (int offset = 16; offset > 0; offset >>= 1) {
        absmax = fmaxf(absmax, __shfl_down_sync(kFp8SubWarpMask, absmax, offset, 32));
    }
    __shared__ float s_max[32];
    const int lane = tid & 31;
    const int warp = tid >> 5;
    if (lane == 0) s_max[warp] = absmax;
    __syncthreads();
    if (warp == 0) {
        absmax = (lane < (nthreads >> 5)) ? s_max[lane] : 0.0f;
        for (int offset = 16; offset > 0; offset >>= 1) {
            absmax = fmaxf(absmax, __shfl_down_sync(kFp8SubWarpMask, absmax, offset, 32));
        }
        if (lane == 0) s_max[0] = absmax;
    }
    __syncthreads();

    const float scale = fmaxf(s_max[0] / fp8_max, eps);
    if (tid == 0) scales[row] = scale;
    const float inv_scale = 1.0f / scale;

    uint8_t* dst = codes + row * K;
    for (int64_t i = tid; i < K; i += nthreads) {
        const float scaled = static_cast<float>(row_ptr[i]) * inv_scale;
#if defined(USE_METAX) || defined(USE_DCU)
        dst[i] = kE5M2 ? tensorplay::detail::fp8e5m2_from_fp32_value(scaled)
                       : tensorplay::detail::fp8e4m3fn_from_fp32_value(scaled);
#else
        dst[i] = static_cast<uint8_t>(__nv_cvt_float_to_fp8(
            scaled, __NV_SATFINITE, kE5M2 ? __NV_E5M2 : __NV_E4M3));
#endif
    }
}

std::tuple<Tensor, Tensor> _quantize_fp8_rowwise_cuda(const Tensor& self,
                                                      int64_t fp8_code,
                                                      double eps) {
    TP_CHECK(self.dim() == 2 && self.device().is_cuda(),
             "_quantize_fp8_rowwise: expected 2-D CUDA tensor");
    const int64_t M = self.size(0);
    const int64_t K = self.size(1);
    const bool e5m2 = (fp8_code == 1);
    const DType fp8_dtype = e5m2 ? DType::Float8_e5m2 : DType::Float8_e4m3fn;
    const float fp8_max = e5m2 ? 57344.0f : 448.0f;
    const Tensor x = self.contiguous();
    Tensor codes = Tensor::empty({M, K}, fp8_dtype, self.device());
    Tensor scales = Tensor::empty({M, 1}, DType::Float32, self.device());
    if (M == 0 || K == 0) return {codes, scales};

    constexpr int kThreads = 256;
    const unsigned blocks = static_cast<unsigned>(M);
    const bool use_shared = K * static_cast<int64_t>(sizeof(float)) <= (48 * 1024);
    cudaStream_t stream = getCurrentCUDAStream().stream();

    auto launch = [&](auto tag) {
        using SrcT = decltype(tag);
        const auto* xp = static_cast<const SrcT*>(x.data_ptr());
        auto* cp = static_cast<uint8_t*>(codes.data_ptr());
        auto* sp = scales.data_ptr<float>();
        if (e5m2) {
            if (use_shared)
                quantize_fp8_rowwise_shared_kernel<SrcT, true>
                    <<<blocks, kThreads, K * sizeof(float), stream>>>(
                        xp, cp, sp, K, static_cast<float>(eps), fp8_max);
            else
                quantize_fp8_rowwise_kernel<SrcT, true>
                    <<<blocks, kThreads, 0, stream>>>(
                        xp, cp, sp, K, static_cast<float>(eps), fp8_max);
        } else {
            if (use_shared)
                quantize_fp8_rowwise_shared_kernel<SrcT, false>
                    <<<blocks, kThreads, K * sizeof(float), stream>>>(
                        xp, cp, sp, K, static_cast<float>(eps), fp8_max);
            else
                quantize_fp8_rowwise_kernel<SrcT, false>
                    <<<blocks, kThreads, 0, stream>>>(
                        xp, cp, sp, K, static_cast<float>(eps), fp8_max);
        }
    };
    if (x.dtype() == DType::BFloat16) launch(tensorplay::BFloat16{});
    else if (x.dtype() == DType::Float16) launch(tensorplay::Half{});
    else if (x.dtype() == DType::Float32) launch(float{});
    else {
        Tensor xf = x.to(DType::Float32).contiguous();
        const auto* xp = static_cast<const float*>(xf.data_ptr());
        auto* cp = static_cast<uint8_t*>(codes.data_ptr());
        auto* sp = scales.data_ptr<float>();
        if (e5m2) {
            quantize_fp8_rowwise_kernel<float, true><<<blocks, kThreads, 0, stream>>>(
                xp, cp, sp, K, static_cast<float>(eps), fp8_max);
        } else {
            quantize_fp8_rowwise_kernel<float, false><<<blocks, kThreads, 0, stream>>>(
                xp, cp, sp, K, static_cast<float>(eps), fp8_max);
        }
    }
    const cudaError_t status = cudaGetLastError();
    if (status != cudaSuccess) {
        TP_THROW(RuntimeError, cudaGetErrorString(status));
    }
    return {codes, scales};
}

// ---------------------------------------------------------------------------
// Native CUDA _scaled_grouped_mm:
// Supports FP8 (float8_e4m3fn / float8_e5m2) operands with TensorWise and
// RowWise FP32 scales across all four rank combinations (2Dx3D, 3Dx2D, 2Dx2D,
// 3Dx3D).  All scaling and FP8 decoding run on-device with zero host sync,
// preserving transposed layouts for zero-copy consumption by _grouped_mm.
// ---------------------------------------------------------------------------

namespace {

struct GroupedScaleDesc {
    Tensor data;
    int64_t s0 = 0;
    int64_t s1 = 0;
    int64_t s2 = 0;
};

template <typename OutT>
__device__ __forceinline__ OutT fp8FloatToOut(float v);

template <>
__device__ __forceinline__ float fp8FloatToOut<float>(float v) {
    return v;
}

template <>
__device__ __forceinline__ __nv_bfloat16 fp8FloatToOut<__nv_bfloat16>(float v) {
    return fp8FloatToHalf<__nv_bfloat16>(v);
}

template <>
__device__ __forceinline__ __half fp8FloatToOut<__half>(float v) {
    return fp8FloatToHalf<__half>(v);
}

template <typename InT>
__device__ __forceinline__ float fp8InToFloat(InT v);

template <>
__device__ __forceinline__ float fp8InToFloat<float>(float v) {
    return v;
}

template <>
__device__ __forceinline__ float fp8InToFloat<__nv_bfloat16>(__nv_bfloat16 v) {
#if defined(USE_METAX) || defined(USE_DCU)
    return tensorplay::detail::bfloat16_to_float_bits(
        *reinterpret_cast<const uint16_t*>(&v));
#else
    return __bfloat162float(v);
#endif
}

template <>
__device__ __forceinline__ float fp8InToFloat<__half>(__half v) {
    return __half2float(v);
}

template <bool kE5M2>
__global__ void fp8_dequant_3d_bf16_vec16_kernel(
    const uint8_t* __restrict__ src,
    const float* __restrict__ scales,
    int64_t s0,
    int64_t s1,
    int64_t D0,
    int64_t D1,
    int64_t D2,
    __nv_bfloat16* __restrict__ dst) {
    __shared__ float lut[256];
    lut[threadIdx.x] = narrowToFloat<kE5M2>(static_cast<uint8_t>(threadIdx.x));
    __syncthreads();

    const int64_t c_packs = D2 >> 4;
    const int64_t total = D0 * D1 * c_packs;
    const uint4* src_v = reinterpret_cast<const uint4*>(src);
    uint4* dst_v = reinterpret_cast<uint4*>(dst);
    for (int64_t idx = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
         idx < total;
         idx += static_cast<int64_t>(gridDim.x) * blockDim.x) {
        const int64_t row = idx / c_packs;
        const int64_t d0 = row / D1;
        const int64_t d1 = row - d0 * D1;
        const float sc = scales ? __ldg(scales + d0 * s0 + d1 * s1) : 1.0f;
        const uint4 raw = src_v[idx];
        const uint32_t words[4] = {raw.x, raw.y, raw.z, raw.w};
        uint32_t out_w[8];
#pragma unroll
        for (int g = 0; g < 4; ++g) {
            const uint32_t qw = words[g];
            const uint16_t h0 = fp8FloatToHalfBits<__nv_bfloat16>(lut[qw & 0xffu] * sc);
            const uint16_t h1 = fp8FloatToHalfBits<__nv_bfloat16>(lut[(qw >> 8) & 0xffu] * sc);
            const uint16_t h2 = fp8FloatToHalfBits<__nv_bfloat16>(lut[(qw >> 16) & 0xffu] * sc);
            const uint16_t h3 = fp8FloatToHalfBits<__nv_bfloat16>(lut[qw >> 24] * sc);
            out_w[g * 2 + 0] =
                static_cast<uint32_t>(h0) | (static_cast<uint32_t>(h1) << 16);
            out_w[g * 2 + 1] =
                static_cast<uint32_t>(h2) | (static_cast<uint32_t>(h3) << 16);
        }
        dst_v[idx * 2 + 0] = make_uint4(out_w[0], out_w[1], out_w[2], out_w[3]);
        dst_v[idx * 2 + 1] = make_uint4(out_w[4], out_w[5], out_w[6], out_w[7]);
    }
}

template <typename OutT, bool kE5M2>
__global__ void fp8_dequant_3d_general_kernel(
    const uint8_t* __restrict__ src,
    const float* __restrict__ scales,
    int64_t s0,
    int64_t s1,
    int64_t s2,
    int64_t D0,
    int64_t D1,
    int64_t D2,
    OutT* __restrict__ dst) {
    __shared__ float lut[256];
    lut[threadIdx.x] = narrowToFloat<kE5M2>(static_cast<uint8_t>(threadIdx.x));
    __syncthreads();

    const int64_t total = D0 * D1 * D2;
    for (int64_t idx = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
         idx < total;
         idx += static_cast<int64_t>(gridDim.x) * blockDim.x) {
        const int64_t d2 = idx % D2;
        const int64_t rem = idx / D2;
        const int64_t d1 = rem % D1;
        const int64_t d0 = rem / D1;
        const float sc =
            scales ? __ldg(scales + d0 * s0 + d1 * s1 + d2 * s2) : 1.0f;
        dst[idx] = fp8FloatToOut<OutT>(lut[src[idx]] * sc);
    }
}

template <typename InT, typename OutT>
__global__ void grouped_2d2d_postscale_kernel(
    const InT* __restrict__ in,
    const float* __restrict__ scale_a,
    int64_t sa0,
    int64_t sa1,
    const float* __restrict__ scale_b,
    int64_t sb0,
    int64_t sb2,
    const float* __restrict__ scale_result,
    int64_t G,
    int64_t M,
    int64_t N,
    OutT* __restrict__ out) {
    const float sr = scale_result ? __ldg(scale_result) : 1.0f;
    const int64_t total = G * M * N;
    for (int64_t idx = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
         idx < total;
         idx += static_cast<int64_t>(gridDim.x) * blockDim.x) {
        const int64_t n = idx % N;
        const int64_t rem = idx / N;
        const int64_t m = rem % M;
        const int64_t g = rem / M;
        const float sa = __ldg(scale_a + g * sa0 + m * sa1);
        const float sb = __ldg(scale_b + g * sb0 + n * sb2);
        out[idx] = fp8FloatToOut<OutT>(fp8InToFloat<InT>(in[idx]) * (sa * sb) * sr);
    }
}

template <typename InT, typename OutT>
__global__ void grouped_scalar_scale_cast_kernel(
    const InT* __restrict__ in,
    const float* __restrict__ scale_result,
    int64_t total,
    OutT* __restrict__ out) {
    const float sr = __ldg(scale_result);
    for (int64_t idx = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
         idx < total;
         idx += static_cast<int64_t>(gridDim.x) * blockDim.x) {
        out[idx] = fp8FloatToOut<OutT>(fp8InToFloat<InT>(in[idx]) * sr);
    }
}

GroupedScaleDesc parse_left_scale(const Tensor& scale, bool is_3d,
                                  int64_t G, int64_t M) {
    const Tensor sc = scale.contiguous();
    const int64_t n = sc.numel();
    if (n == 1) {
        return {sc, 0, 0, 0};
    }
    if (!is_3d) {
        if ((sc.dim() == 1 && sc.size(0) == M) ||
            (sc.dim() == 2 && sc.size(0) == M && sc.size(1) == 1)) {
            return {sc, 0, 1, 0};
        }
    } else {
        if ((sc.dim() == 2 && sc.size(0) == G && sc.size(1) == M) ||
            (sc.dim() == 3 && sc.size(0) == G && sc.size(1) == M && sc.size(2) == 1)) {
            return {sc, M, 1, 0};
        }
        if ((sc.dim() == 2 && sc.size(0) == 1 && sc.size(1) == M) ||
            (sc.dim() == 2 && sc.size(0) == M && sc.size(1) == 1) ||
            (sc.dim() == 3 && sc.size(0) == 1 && sc.size(1) == M && sc.size(2) == 1)) {
            return {sc, 0, 1, 0};
        }
        if ((sc.dim() == 2 && sc.size(0) == G && sc.size(1) == 1) ||
            (sc.dim() == 3 && sc.size(0) == G && sc.size(1) == 1 && sc.size(2) == 1)) {
            return {sc, 1, 0, 0};
        }
        if (sc.dim() == 1 && sc.size(0) == M) {
            return {sc, 0, 1, 0};
        }
        if (sc.dim() == 1 && sc.size(0) == G) {
            return {sc, 1, 0, 0};
        }
    }
    TP_THROW(ValueError,
             "_scaled_grouped_mm: incompatible scale_a shape for mat_a");
}

GroupedScaleDesc parse_right_scale(const Tensor& scale, bool is_3d,
                                   int64_t G, int64_t N) {
    const Tensor sc = scale.contiguous();
    const int64_t n = sc.numel();
    if (n == 1) {
        return {sc, 0, 0, 0};
    }
    if (!is_3d) {
        if ((sc.dim() == 1 && sc.size(0) == N) ||
            (sc.dim() == 2 && sc.size(0) == 1 && sc.size(1) == N)) {
            return {sc, 0, 0, 1};
        }
    } else {
        if ((sc.dim() == 2 && sc.size(0) == G && sc.size(1) == N) ||
            (sc.dim() == 3 && sc.size(0) == G && sc.size(1) == 1 && sc.size(2) == N)) {
            return {sc, N, 0, 1};
        }
        if ((sc.dim() == 2 && sc.size(0) == 1 && sc.size(1) == N) ||
            (sc.dim() == 3 && sc.size(0) == 1 && sc.size(1) == 1 && sc.size(2) == N)) {
            return {sc, 0, 0, 1};
        }
        if ((sc.dim() == 2 && sc.size(0) == G && sc.size(1) == 1) ||
            (sc.dim() == 3 && sc.size(0) == G && sc.size(1) == 1 && sc.size(2) == 1)) {
            return {sc, 1, 0, 0};
        }
        if (sc.dim() == 1 && sc.size(0) == N) {
            return {sc, 0, 0, 1};
        }
        if (sc.dim() == 1 && sc.size(0) == G) {
            return {sc, 1, 0, 0};
        }
    }
    TP_THROW(ValueError,
             "_scaled_grouped_mm: incompatible scale_b shape for mat_b");
}

GroupedScaleDesc parse_2d2d_out_scale(const Tensor& scale, int64_t G,
                                      int64_t free_dim, bool is_left) {
    const Tensor sc = scale.contiguous();
    if (sc.numel() == 1) {
        return {sc, 0, 0, 0};
    }
    const bool per_group_rowwise =
        (sc.dim() == 2 && sc.size(0) == G && sc.size(1) == free_dim) ||
        (sc.dim() == 1 && G > 1 && sc.size(0) == G * free_dim) ||
        (is_left && sc.dim() == 3 && sc.size(0) == G &&
         sc.size(1) == free_dim && sc.size(2) == 1) ||
        (!is_left && sc.dim() == 3 && sc.size(0) == G &&
         sc.size(1) == 1 && sc.size(2) == free_dim);
    if (per_group_rowwise) {
        return is_left ? GroupedScaleDesc{sc, free_dim, 1, 0}
                       : GroupedScaleDesc{sc, free_dim, 0, 1};
    }
    const bool shared_rowwise =
        (sc.dim() == 1 && sc.size(0) == free_dim) ||
        (sc.dim() == 2 && sc.size(0) == 1 && sc.size(1) == free_dim) ||
        (is_left && sc.dim() == 2 && sc.size(0) == free_dim && sc.size(1) == 1) ||
        (is_left && sc.dim() == 3 && sc.size(0) == 1 &&
         sc.size(1) == free_dim && sc.size(2) == 1) ||
        (!is_left && sc.dim() == 3 && sc.size(0) == 1 &&
         sc.size(1) == 1 && sc.size(2) == free_dim);
    if (shared_rowwise) {
        return is_left ? GroupedScaleDesc{sc, 0, 1, 0}
                       : GroupedScaleDesc{sc, 0, 0, 1};
    }
    const bool per_group_tensorwise =
        (sc.dim() == 1 && sc.size(0) == G) ||
        (sc.dim() == 2 && sc.size(0) == G && sc.size(1) == 1) ||
        (sc.dim() == 3 && sc.size(0) == G && sc.size(1) == 1 && sc.size(2) == 1);
    if (per_group_tensorwise) {
        return {sc, 1, 0, 0};
    }
    TP_THROW(ValueError,
             "_scaled_grouped_mm: incompatible scale shape for 2D x 2D grouped GEMM");
}

void launch_fp8_dequant_3d(const uint8_t* src,
                           bool e5m2,
                           const float* scales,
                           int64_t s0,
                           int64_t s1,
                           int64_t s2,
                           int64_t D0,
                           int64_t D1,
                           int64_t D2,
                           DType dst_dtype,
                           void* dst,
                           cudaStream_t stream) {
    const int64_t total = D0 * D1 * D2;
    if (total == 0) return;

    if (dst_dtype == DType::BFloat16) {
        auto* out_bf16 = reinterpret_cast<__nv_bfloat16*>(dst);
        const bool vec16 = (s2 == 0) && ((D2 & 15) == 0) &&
                           ((reinterpret_cast<uintptr_t>(src) & 15u) == 0) &&
                           ((reinterpret_cast<uintptr_t>(out_bf16) & 15u) == 0);
        if (vec16) {
            const int64_t packs = D0 * D1 * (D2 >> 4);
            const int64_t blocks = (packs + 255) / 256;
            const unsigned grid = static_cast<unsigned>(blocks > 65535 ? 65535 : blocks);
            if (e5m2) {
                fp8_dequant_3d_bf16_vec16_kernel<true><<<grid, 256, 0, stream>>>(
                    src, scales, s0, s1, D0, D1, D2, out_bf16);
            } else {
                fp8_dequant_3d_bf16_vec16_kernel<false><<<grid, 256, 0, stream>>>(
                    src, scales, s0, s1, D0, D1, D2, out_bf16);
            }
            return;
        }
        const int64_t blocks = (total + 255) / 256;
        const unsigned grid = static_cast<unsigned>(blocks > 65535 ? 65535 : blocks);
        if (e5m2) {
            fp8_dequant_3d_general_kernel<__nv_bfloat16, true><<<grid, 256, 0, stream>>>(
                src, scales, s0, s1, s2, D0, D1, D2, out_bf16);
        } else {
            fp8_dequant_3d_general_kernel<__nv_bfloat16, false><<<grid, 256, 0, stream>>>(
                src, scales, s0, s1, s2, D0, D1, D2, out_bf16);
        }
        return;
    }

    auto* out_f32 = static_cast<float*>(dst);
    const int64_t blocks = (total + 255) / 256;
    const unsigned grid = static_cast<unsigned>(blocks > 65535 ? 65535 : blocks);
    if (e5m2) {
        fp8_dequant_3d_general_kernel<float, true><<<grid, 256, 0, stream>>>(
            src, scales, s0, s1, s2, D0, D1, D2, out_f32);
    } else {
        fp8_dequant_3d_general_kernel<float, false><<<grid, 256, 0, stream>>>(
            src, scales, s0, s1, s2, D0, D1, D2, out_f32);
    }
}

// Decode + scale an FP8 2D or 3D operand into `work_dtype` (BF16 or FP32).
// Preserves transposed-contiguous layout when present so downstream grouped
// GEMM kernels consume column-major operands without an extra transpose copy.
Tensor dequant_grouped_operand(const Tensor& mat,
                               const GroupedScaleDesc* sc,
                               DType work_dtype,
                               cudaStream_t stream) {
    const bool e5m2 = (mat.dtype() == DType::Float8_e5m2);
    const float* sc_ptr = sc ? static_cast<const float*>(sc->data.data_ptr()) : nullptr;
    const int64_t s0 = sc ? sc->s0 : 0;
    const int64_t s1 = sc ? sc->s1 : 0;
    const int64_t s2 = sc ? sc->s2 : 0;

    if (mat.dim() == 2) {
        const int64_t R = mat.size(0);
        const int64_t C = mat.size(1);
        const bool is_transposed_contig =
            !mat.is_contiguous() && mat.stride(0) == 1 && mat.stride(1) == R;
        if (is_transposed_contig) {
            // Underlying storage is contiguous [C, R]; swap scale strides (s1, s2).
            Tensor dst_t = Tensor::empty({C, R}, work_dtype, mat.device());
            launch_fp8_dequant_3d(
                static_cast<const uint8_t*>(mat.data_ptr()), e5m2,
                sc_ptr, s0, s2, s1, 1, C, R, work_dtype, dst_t.data_ptr(),
                stream);
            return dst_t.transpose(0, 1);
        }
        const Tensor src_c = mat.is_contiguous() ? mat : mat.contiguous();
        Tensor dst = Tensor::empty({R, C}, work_dtype, mat.device());
        launch_fp8_dequant_3d(
            static_cast<const uint8_t*>(src_c.data_ptr()), e5m2,
            sc_ptr, s0, s1, s2, 1, R, C, work_dtype, dst.data_ptr(), stream);
        return dst;
    }

    const int64_t G = mat.size(0);
    const int64_t R = mat.size(1);
    const int64_t C = mat.size(2);
    const int64_t batch_span = R * C;
    const bool dense_stack = (G == 1) || (mat.stride(0) == batch_span);
    const bool is_transposed_contig =
        dense_stack && mat.stride(1) == 1 && mat.stride(2) == R;
    if (is_transposed_contig) {
        // Underlying storage is contiguous [G, C, R]; swap scale strides (s1, s2).
        Tensor dst_t = Tensor::empty({G, C, R}, work_dtype, mat.device());
        launch_fp8_dequant_3d(
            static_cast<const uint8_t*>(mat.data_ptr()), e5m2,
            sc_ptr, s0, s2, s1, G, C, R, work_dtype, dst_t.data_ptr(), stream);
        return dst_t.transpose(1, 2);
    }
    const Tensor src_c = mat.is_contiguous() ? mat : mat.contiguous();
    Tensor dst = Tensor::empty({G, R, C}, work_dtype, mat.device());
    launch_fp8_dequant_3d(
        static_cast<const uint8_t*>(src_c.data_ptr()), e5m2,
        sc_ptr, s0, s1, s2, G, R, C, work_dtype, dst.data_ptr(), stream);
    return dst;
}

template <typename InT>
void launch_2d2d_postscale(const Tensor& in,
                           const GroupedScaleDesc& sa,
                           const GroupedScaleDesc& sb,
                           const float* sr_ptr,
                           int64_t G,
                           int64_t M,
                           int64_t N,
                           Tensor& out,
                           cudaStream_t stream) {
    const int64_t total = G * M * N;
    if (total == 0) return;
    const int64_t blocks = (total + 255) / 256;
    const unsigned grid = static_cast<unsigned>(blocks > 65535 ? 65535 : blocks);
    const auto* in_ptr = reinterpret_cast<const InT*>(in.data_ptr());
    const auto* sa_ptr = static_cast<const float*>(sa.data.data_ptr());
    const auto* sb_ptr = static_cast<const float*>(sb.data.data_ptr());
    if (out.dtype() == DType::BFloat16) {
        grouped_2d2d_postscale_kernel<InT, __nv_bfloat16><<<grid, 256, 0, stream>>>(
            in_ptr, sa_ptr, sa.s0, sa.s1, sb_ptr, sb.s0, sb.s2, sr_ptr,
            G, M, N, reinterpret_cast<__nv_bfloat16*>(out.data_ptr()));
    } else if (out.dtype() == DType::Float16) {
        grouped_2d2d_postscale_kernel<InT, __half><<<grid, 256, 0, stream>>>(
            in_ptr, sa_ptr, sa.s0, sa.s1, sb_ptr, sb.s0, sb.s2, sr_ptr,
            G, M, N, reinterpret_cast<__half*>(out.data_ptr()));
    } else {
        grouped_2d2d_postscale_kernel<InT, float><<<grid, 256, 0, stream>>>(
            in_ptr, sa_ptr, sa.s0, sa.s1, sb_ptr, sb.s0, sb.s2, sr_ptr,
            G, M, N, static_cast<float*>(out.data_ptr()));
    }
}

template <typename InT>
void launch_scalar_scale_cast(const Tensor& in,
                              const float* sr_ptr,
                              Tensor& out,
                              cudaStream_t stream) {
    const int64_t total = in.numel();
    if (total == 0) return;
    const int64_t blocks = (total + 255) / 256;
    const unsigned grid = static_cast<unsigned>(blocks > 65535 ? 65535 : blocks);
    const auto* in_ptr = reinterpret_cast<const InT*>(in.data_ptr());
    if (out.dtype() == DType::BFloat16) {
        grouped_scalar_scale_cast_kernel<InT, __nv_bfloat16><<<grid, 256, 0, stream>>>(
            in_ptr, sr_ptr, total,
            reinterpret_cast<__nv_bfloat16*>(out.data_ptr()));
    } else if (out.dtype() == DType::Float16) {
        grouped_scalar_scale_cast_kernel<InT, __half><<<grid, 256, 0, stream>>>(
            in_ptr, sr_ptr, total, reinterpret_cast<__half*>(out.data_ptr()));
    } else {
        grouped_scalar_scale_cast_kernel<InT, float><<<grid, 256, 0, stream>>>(
            in_ptr, sr_ptr, total, static_cast<float*>(out.data_ptr()));
    }
}

}  // namespace

Tensor _scaled_grouped_mm_cuda(const Tensor& self,
                               const Tensor& mat2,
                               const Tensor& scale_a,
                               const Tensor& scale_b,
                               const std::optional<Tensor>& offs,
                               const std::optional<Tensor>& bias,
                               const std::optional<Tensor>& scale_result,
                               std::optional<DType> out_dtype,
                               bool /*use_fast_accum*/) {
    TP_CHECK_VALUE(!bias.has_value(),
                   "_scaled_grouped_mm: bias is not supported");
    TP_CHECK(self.device().is_cuda() && mat2.device().is_cuda() &&
                 scale_a.device().is_cuda() && scale_b.device().is_cuda(),
             "_scaled_grouped_mm: operands and scales must reside on CUDA");
    TP_CHECK_VALUE(
        (self.dtype() == DType::Float8_e4m3fn ||
         self.dtype() == DType::Float8_e5m2) &&
            (mat2.dtype() == DType::Float8_e4m3fn ||
             mat2.dtype() == DType::Float8_e5m2),
        "_scaled_grouped_mm: expected float8_e4m3fn or float8_e5m2 operands, got ",
        scalarTypeName(self.dtype()), " and ", scalarTypeName(mat2.dtype()));
    TP_CHECK_VALUE(
        scale_a.dtype() == DType::Float32 && scale_b.dtype() == DType::Float32,
        "_scaled_grouped_mm: scale_a and scale_b must be float32, got ",
        scalarTypeName(scale_a.dtype()), " and ",
        scalarTypeName(scale_b.dtype()));
    TP_CHECK_VALUE(self.dim() == 2 || self.dim() == 3,
                   "_scaled_grouped_mm: self must be 2D or 3D, got ",
                   self.dim(), "D");
    TP_CHECK_VALUE(mat2.dim() == 2 || mat2.dim() == 3,
                   "_scaled_grouped_mm: mat2 must be 2D or 3D, got ",
                   mat2.dim(), "D");

    const bool a_is_2d = self.dim() == 2;
    const bool b_is_2d = mat2.dim() == 2;
    TP_CHECK_VALUE(
        offs.has_value() == (a_is_2d || b_is_2d),
        "_scaled_grouped_mm: offs must be provided iff at least one operand is 2D");
    if (offs.has_value()) {
        TP_CHECK_VALUE(offs->dim() == 1,
                       "_scaled_grouped_mm: offs must be 1D, got ",
                       offs->dim(), "D");
        TP_CHECK_VALUE(offs->dtype() == DType::Int32 ||
                           offs->dtype() == DType::Int64,
                       "_scaled_grouped_mm: offs must be int32 or int64");
    }

    std::optional<Tensor> sr_c;
    if (scale_result.has_value()) {
        TP_CHECK_VALUE(scale_result->numel() == 1 &&
                           scale_result->dtype() == DType::Float32 &&
                           scale_result->device().is_cuda(),
                       "_scaled_grouped_mm: scale_result must be a single float32 CUDA element");
        sr_c = scale_result->contiguous();
    }

    const DType resolved_out_dtype = out_dtype.value_or(DType::BFloat16);
    TP_CHECK_VALUE(resolved_out_dtype == DType::BFloat16 ||
                       resolved_out_dtype == DType::Float16 ||
                       resolved_out_dtype == DType::Float32,
                   "_scaled_grouped_mm: unsupported out_dtype ",
                   scalarTypeName(resolved_out_dtype));

    const DType work_dtype =
        (resolved_out_dtype == DType::Float32) ? DType::Float32 : DType::BFloat16;
    cudaStream_t stream = getCurrentCUDAStream().stream();

    if (a_is_2d && b_is_2d) {
        // 2D x 2D: [M, K_total] x [K_total, N], offs[G] -> [G, M, N]
        const int64_t M = self.size(0);
        const int64_t K = self.size(1);
        const int64_t N = mat2.size(1);
        const int64_t G = offs->size(0);
        TP_CHECK_VALUE(mat2.size(0) == K,
                       "_scaled_grouped_mm: contraction dimensions must match");
        GroupedScaleDesc sa = parse_2d2d_out_scale(scale_a, G, M, true);
        GroupedScaleDesc sb = parse_2d2d_out_scale(scale_b, G, N, false);
        if (G == 0 || M == 0 || N == 0) {
            return Tensor::empty({G, M, N}, resolved_out_dtype, self.device());
        }
        if (K == 0) {
            Tensor z = Tensor::empty({G, M, N}, resolved_out_dtype, self.device());
            z.zero_();
            return z;
        }
        Tensor a_work = dequant_grouped_operand(self, nullptr, work_dtype, stream);
        Tensor b_work = dequant_grouped_operand(mat2, nullptr, work_dtype, stream);
        Tensor raw = tpx::ops::_grouped_mm(a_work, b_work, offs, std::nullopt, work_dtype);
        Tensor raw_c = raw.is_contiguous() ? raw : raw.contiguous();
        Tensor out = Tensor::empty({G, M, N}, resolved_out_dtype, self.device());
        const float* sr_ptr =
            sr_c.has_value() ? static_cast<const float*>(sr_c->data_ptr()) : nullptr;
        if (work_dtype == DType::BFloat16) {
            launch_2d2d_postscale<__nv_bfloat16>(
                raw_c, sa, sb, sr_ptr, G, M, N, out, stream);
        } else {
            launch_2d2d_postscale<float>(
                raw_c, sa, sb, sr_ptr, G, M, N, out, stream);
        }
        const cudaError_t st = cudaGetLastError();
        if (st != cudaSuccess) {
            TP_THROW(RuntimeError, cudaGetErrorString(st));
        }
        return out;
    }

    GroupedScaleDesc sa;
    GroupedScaleDesc sb;
    std::vector<int64_t> out_shape;
    int64_t K = 0;
    if (a_is_2d && !b_is_2d) {
        // 2D x 3D: [M, K] x [G, K, N], offs[G] -> [M, N]
        const int64_t M = self.size(0);
        K = self.size(1);
        const int64_t G = mat2.size(0);
        const int64_t N = mat2.size(2);
        TP_CHECK_VALUE(mat2.size(1) == K,
                       "_scaled_grouped_mm: contraction dimensions must match");
        TP_CHECK_VALUE(offs->size(0) == G,
                       "_scaled_grouped_mm: offs length must match mat2.size(0)");
        sa = parse_left_scale(scale_a, false, 1, M);
        sb = parse_right_scale(scale_b, true, G, N);
        out_shape = {M, N};
    } else if (!a_is_2d && b_is_2d) {
        // 3D x 2D: [G, M, K] x [K, N], offs[G] -> [M, N]
        const int64_t G = self.size(0);
        const int64_t M = self.size(1);
        K = self.size(2);
        const int64_t N = mat2.size(1);
        TP_CHECK_VALUE(mat2.size(0) == K,
                       "_scaled_grouped_mm: contraction dimensions must match");
        TP_CHECK_VALUE(offs->size(0) == G,
                       "_scaled_grouped_mm: offs length must match self.size(0)");
        sa = parse_left_scale(scale_a, true, G, M);
        sb = parse_right_scale(scale_b, false, 1, N);
        out_shape = {M, N};
    } else {
        // 3D x 3D: [G, M, K] x [G, K, N] -> [G, M, N]
        const int64_t G = self.size(0);
        const int64_t M = self.size(1);
        K = self.size(2);
        const int64_t N = mat2.size(2);
        TP_CHECK_VALUE(mat2.size(0) == G,
                       "_scaled_grouped_mm: batch dimensions must match");
        TP_CHECK_VALUE(mat2.size(1) == K,
                       "_scaled_grouped_mm: contraction dimensions must match");
        sa = parse_left_scale(scale_a, true, G, M);
        sb = parse_right_scale(scale_b, true, G, N);
        out_shape = {G, M, N};
    }

    int64_t out_numel = 1;
    for (int64_t d : out_shape) out_numel *= d;
    if (out_numel == 0) {
        return Tensor::empty(out_shape, resolved_out_dtype, self.device());
    }
    if (K == 0) {
        Tensor z = Tensor::empty(out_shape, resolved_out_dtype, self.device());
        z.zero_();
        return z;
    }

    Tensor a_work = dequant_grouped_operand(self, &sa, work_dtype, stream);
    Tensor b_work = dequant_grouped_operand(mat2, &sb, work_dtype, stream);
    const cudaError_t deq_st = cudaGetLastError();
    if (deq_st != cudaSuccess) {
        TP_THROW(RuntimeError, cudaGetErrorString(deq_st));
    }

    Tensor out = tpx::ops::_grouped_mm(a_work, b_work, offs, std::nullopt, work_dtype);
    if (sr_c.has_value()) {
        Tensor out_c = out.is_contiguous() ? out : out.contiguous();
        Tensor scaled = Tensor::empty(out_shape, resolved_out_dtype, self.device());
        const float* sr_ptr = static_cast<const float*>(sr_c->data_ptr());
        if (work_dtype == DType::BFloat16) {
            launch_scalar_scale_cast<__nv_bfloat16>(out_c, sr_ptr, scaled, stream);
        } else {
            launch_scalar_scale_cast<float>(out_c, sr_ptr, scaled, stream);
        }
        const cudaError_t sc_st = cudaGetLastError();
        if (sc_st != cudaSuccess) {
            TP_THROW(RuntimeError, cudaGetErrorString(sc_st));
        }
        return scaled;
    }
    return out.dtype() == resolved_out_dtype ? out : out.to(resolved_out_dtype);
}

TENSORPLAY_LIBRARY_IMPL(CUDA, Fp8GemmKernels) {
    m.impl("_weight_fp8_mm", _weight_fp8_mm_cuda);
    m.impl("_quantize_fp8_rowwise", _quantize_fp8_rowwise_cuda);
    m.impl("_scaled_grouped_mm", _scaled_grouped_mm_cuda);
}

}  // namespace cuda
}  // namespace tensorplay
