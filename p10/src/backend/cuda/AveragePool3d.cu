#include "QuantNative.h"
#include "QuantTensorOperators.h"
// Native CUDA average-pooling implementation. The two kernels keep the
// window arithmetic: the divisor includes the padded part when
// count_include_pad is true, and ceil_mode applies the last-window correction
// before accumulation. The backward path uses output-parallel scatter and
// dtype-aware CUDA atomics.

#include "Tensor.h"
#include "Dispatcher.h"
#include "Exception.h"
#include "CUDARuntime.h"
#include "Atomic.cuh"

#include <cuda_runtime.h>

#include <algorithm>
#include <array>
#include <climits>
#include <cstdint>
#include <cstring>
#include <iterator>
#include <limits>
#include <optional>
#include <string>
#include <type_traits>
#include <vector>
#include "OutWrite.h"

namespace tensorplay {
namespace cuda {
namespace {

template <typename T>
inline T div_rtn(T a, T b) {
    T q = a / b;
    if ((a % b != 0) && ((a < 0) != (b < 0))) --q;
    return q;
}

inline int64_t pooling_output_shape(int64_t input, int64_t kernel,
                                    int64_t pad, int64_t stride,
                                    bool ceil_mode) {
    if (stride == 0) {
        TP_THROW(ValueError, "avg_pool3d: stride should not be zero");
    }
    if (pad < 0) {
        TP_THROW(ValueError, "avg_pool3d: pad must be non-negative");
    }
    if (kernel <= 0) {
        TP_THROW(ValueError, "avg_pool3d: kernel_size must be greater than zero");
    }
    if (pad > kernel / 2) {
        TP_THROW(ValueError,
                 "avg_pool3d: pad should be at most half of the kernel size");
    }
    int64_t output = div_rtn<int64_t>(
        input + 2 * pad - kernel - 1 + (ceil_mode ? stride - 1 : 0) + 1,
        stride) + 1;
    if (ceil_mode && (output - 1) * stride >= input + pad) {
        --output;
    }
    return output;
}

inline std::array<int64_t, 3> expand_pool_parameter(
    const std::vector<int64_t>& value, const char* name,
    int64_t default_value, bool allow_empty) {
    if (value.empty()) {
        if (!allow_empty) {
            TP_THROW(ValueError, std::string("avg_pool3d: ") + name +
                     " must have one or three values");
        }
        return {default_value, default_value, default_value};
    }
    if (value.size() == 1) {
        return {value[0], value[0], value[0]};
    }
    if (value.size() == 3) {
        return {value[0], value[1], value[2]};
    }
    TP_THROW(ValueError, std::string("avg_pool3d: ") + name +
             " must have one or three values");
}

struct Pool3dParams {
    std::array<int64_t, 3> kernel;
    std::array<int64_t, 3> stride;
    std::array<int64_t, 3> padding;
};

Pool3dParams check_pool3d_args(const Tensor& input,
                               const std::vector<int64_t>& kernel_size,
                               const std::vector<int64_t>& stride,
                               const std::vector<int64_t>& padding,
                               bool ceil_mode,
                               const char* op) {
    if (kernel_size.empty() ||
        (kernel_size.size() != 1 && kernel_size.size() != 3)) {
        TP_THROW(ValueError, std::string(op) +
                 ": kernel_size must be a single int, or a tuple of three ints");
    }
    if (input.dim() != 4 && input.dim() != 5) {
        TP_THROW(ValueError, std::string(op) +
                 ": expected a non-empty 4D or 5D tensor");
    }
    const auto kernel = expand_pool_parameter(kernel_size, "kernel_size", 0, false);
    const auto stride_values = stride.empty()
        ? std::array<int64_t, 3>{kernel[0], kernel[1], kernel[2]}
        : expand_pool_parameter(stride, "stride", 0, false);
    const auto padding_values = expand_pool_parameter(padding, "padding", 0, true);

    for (int64_t d = 0; d < 3; ++d) {
        if (kernel[d] <= 0 || stride_values[d] <= 0) {
            TP_THROW(ValueError, std::string(op) +
                     ": kernel_size and stride must be greater than zero");
        }
        if (padding_values[d] < 0 ||
            padding_values[d] > kernel[d] / 2) {
            TP_THROW(ValueError, std::string(op) +
                     ": padding must be non-negative and at most half the kernel");
        }
        if (input.size(input.dim() - 3 + d) <= 0) {
            TP_THROW(ValueError, std::string(op) +
                     ": non-batch dimensions must be non-zero");
        }
    }

    const int64_t d_out = pooling_output_shape(
        input.size(-3), kernel[0], padding_values[0], stride_values[0], ceil_mode);
    const int64_t h_out = pooling_output_shape(
        input.size(-2), kernel[1], padding_values[1], stride_values[1], ceil_mode);
    const int64_t w_out = pooling_output_shape(
        input.size(-1), kernel[2], padding_values[2], stride_values[2], ceil_mode);
    if (d_out <= 0 || h_out <= 0 || w_out <= 0) {
        TP_THROW(ValueError, std::string(op) +
                 ": calculated output size is too small");
    }
    return {kernel, stride_values, padding_values};
}

template <typename T>
struct PoolAccum {
    using type = T;
};

template <>
struct PoolAccum<tensorplay::Half> {
    using type = float;
};

template <>
struct PoolAccum<tensorplay::BFloat16> {
    using type = float;
};

template <typename scalar_t, typename acc_t, typename DimT>
__global__ void avg_pool3d_forward_kernel(
    DimT total,
    const scalar_t* __restrict__ input,
    scalar_t* __restrict__ output,
    DimT input_d, DimT input_h, DimT input_w,
    DimT output_d, DimT output_h, DimT output_w,
    DimT kernel_d, DimT kernel_h, DimT kernel_w,
    DimT stride_d, DimT stride_h, DimT stride_w,
    DimT pad_d, DimT pad_h, DimT pad_w,
    bool count_include_pad, int64_t divisor_override) {
    const DimT stride = blockDim.x * gridDim.x;
    for (DimT index = blockIdx.x * blockDim.x + threadIdx.x;
         index < total; index += stride) {
        const DimT ow = index % output_w;
        const DimT oh = (index / output_w) % output_h;
        const DimT od = (index / (output_w * output_h)) % output_d;
        const DimT nc = index / (output_w * output_h * output_d);

        const DimT d_start_raw = od * stride_d - pad_d;
        const DimT h_start_raw = oh * stride_h - pad_h;
        const DimT w_start_raw = ow * stride_w - pad_w;
        const DimT d_end_raw = min(d_start_raw + kernel_d, input_d + pad_d);
        const DimT h_end_raw = min(h_start_raw + kernel_h, input_h + pad_h);
        const DimT w_end_raw = min(w_start_raw + kernel_w, input_w + pad_w);

        const DimT pool_size = (d_end_raw - d_start_raw) *
                               (h_end_raw - h_start_raw) *
                               (w_end_raw - w_start_raw);
        const DimT d_start = max(d_start_raw, DimT(0));
        const DimT h_start = max(h_start_raw, DimT(0));
        const DimT w_start = max(w_start_raw, DimT(0));
        const DimT d_end = min(d_end_raw, input_d);
        const DimT h_end = min(h_end_raw, input_h);
        const DimT w_end = min(w_end_raw, input_w);

        if (d_start >= d_end || h_start >= h_end || w_start >= w_end) {
            output[index] = static_cast<scalar_t>(0);
            continue;
        }

        const DimT valid_size = (d_end - d_start) *
                                (h_end - h_start) *
                                (w_end - w_start);
        const int64_t divisor = divisor_override != 0
            ? divisor_override
            : static_cast<int64_t>(count_include_pad ? pool_size : valid_size);
        const scalar_t* input_plane = input + nc * input_d * input_h * input_w;
        acc_t sum = static_cast<acc_t>(0);
        for (DimT d = d_start; d < d_end; ++d) {
            for (DimT h = h_start; h < h_end; ++h) {
                const scalar_t* row = input_plane + (d * input_h + h) * input_w;
                for (DimT w = w_start; w < w_end; ++w) {
                    sum += static_cast<acc_t>(row[w]);
                }
            }
        }
        output[index] = static_cast<scalar_t>(sum / static_cast<acc_t>(divisor));
    }
}

template <typename scalar_t, typename acc_t>
__global__ void avg_pool3d_backward_kernel(
    int64_t total,
    const scalar_t* __restrict__ grad_output,
    scalar_t* __restrict__ grad_input,
    int64_t input_d, int64_t input_h, int64_t input_w,
    int64_t output_d, int64_t output_h, int64_t output_w,
    int64_t kernel_d, int64_t kernel_h, int64_t kernel_w,
    int64_t stride_d, int64_t stride_h, int64_t stride_w,
    int64_t pad_d, int64_t pad_h, int64_t pad_w,
    bool count_include_pad, int64_t divisor_override) {
    const int64_t stride = static_cast<int64_t>(blockDim.x) * gridDim.x;
    for (int64_t index = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
         index < total; index += stride) {
        const int64_t ow = index % output_w;
        const int64_t oh = (index / output_w) % output_h;
        const int64_t od = (index / (output_w * output_h)) % output_d;
        const int64_t nc = index / (output_w * output_h * output_d);

        const int64_t d_start_raw = od * stride_d - pad_d;
        const int64_t h_start_raw = oh * stride_h - pad_h;
        const int64_t w_start_raw = ow * stride_w - pad_w;
        const int64_t d_end_raw = min(d_start_raw + kernel_d, input_d + pad_d);
        const int64_t h_end_raw = min(h_start_raw + kernel_h, input_h + pad_h);
        const int64_t w_end_raw = min(w_start_raw + kernel_w, input_w + pad_w);
        const int64_t pool_size = (d_end_raw - d_start_raw) *
                                  (h_end_raw - h_start_raw) *
                                  (w_end_raw - w_start_raw);
        const int64_t d_start = max(d_start_raw, int64_t(0));
        const int64_t h_start = max(h_start_raw, int64_t(0));
        const int64_t w_start = max(w_start_raw, int64_t(0));
        const int64_t d_end = min(d_end_raw, input_d);
        const int64_t h_end = min(h_end_raw, input_h);
        const int64_t w_end = min(w_end_raw, input_w);
        if (d_start >= d_end || h_start >= h_end || w_start >= w_end) continue;

        const int64_t valid_size = (d_end - d_start) *
                                   (h_end - h_start) *
                                   (w_end - w_start);
        const int64_t divisor = divisor_override != 0
            ? divisor_override
            : (count_include_pad ? pool_size : valid_size);
        const acc_t value = static_cast<acc_t>(grad_output[index]) /
                            static_cast<acc_t>(divisor);
        scalar_t* input_plane = grad_input + nc * input_d * input_h * input_w;
        for (int64_t d = d_start; d < d_end; ++d) {
            for (int64_t h = h_start; h < h_end; ++h) {
                scalar_t* row = input_plane + (d * input_h + h) * input_w;
                for (int64_t w = w_start; w < w_end; ++w) {
                    gpuAtomicAddNoReturn(&row[w], static_cast<scalar_t>(value));
                }
            }
        }
    }
}

// A small output pool would otherwise get one wide block per 256 outputs,
// leaving most multiprocessors idle behind a serial window walk.  Halving the
// block keeps one output per thread while multiplying the block count, down
// to a single warp per block.
int avg_pool_threads(int64_t total) {
    constexpr int widest = 256;
    constexpr int narrowest = 32;
    static thread_local int sm_count = 0;
    if (sm_count == 0) {
        checkCuda(cudaDeviceGetAttribute(&sm_count, cudaDevAttrMultiProcessorCount,
                                         currentDevice()),
                  "avg_pool multiprocessor count");
    }
    int threads = widest;
    while (threads > narrowest &&
           (total + threads - 1) / threads < 4 * sm_count) {
        threads >>= 1;
    }
    return threads;
}

template <typename scalar_t, typename DimT>
void launch_avg_pool3d_forward_typed(
    const Tensor& input, Tensor& output, const Pool3dParams& params,
    bool count_include_pad, int64_t divisor_override,
    int64_t input_d, int64_t input_h, int64_t input_w,
    int64_t output_d, int64_t output_h, int64_t output_w, int64_t total,
    int blocks, int threads) {
    using acc_t = typename PoolAccum<scalar_t>::type;
    avg_pool3d_forward_kernel<scalar_t, acc_t, DimT><<<blocks, threads, 0,
                                                     getCurrentCUDAStream().stream()>>>(
        static_cast<DimT>(total), input.data_ptr<scalar_t>(),
        output.data_ptr<scalar_t>(),
        static_cast<DimT>(input_d), static_cast<DimT>(input_h),
        static_cast<DimT>(input_w), static_cast<DimT>(output_d),
        static_cast<DimT>(output_h), static_cast<DimT>(output_w),
        static_cast<DimT>(params.kernel[0]), static_cast<DimT>(params.kernel[1]),
        static_cast<DimT>(params.kernel[2]), static_cast<DimT>(params.stride[0]),
        static_cast<DimT>(params.stride[1]), static_cast<DimT>(params.stride[2]),
        static_cast<DimT>(params.padding[0]), static_cast<DimT>(params.padding[1]),
        static_cast<DimT>(params.padding[2]), count_include_pad, divisor_override);
    const auto error = cudaGetLastError();
    if (error != cudaSuccess) {
        TP_THROW(RuntimeError, std::string("avg_pool3d CUDA kernel: ") +
                 cudaGetErrorString(error));
    }
}

template <typename scalar_t>
void launch_avg_pool3d_forward(const Tensor& input, Tensor& output,
                               const Pool3dParams& params, bool ceil_mode,
                               bool count_include_pad,
                               std::optional<int64_t> divisor_override) {
    const int64_t input_d = input.size(-3);
    const int64_t input_h = input.size(-2);
    const int64_t input_w = input.size(-1);
    const int64_t output_d = pooling_output_shape(
        input_d, params.kernel[0], params.padding[0], params.stride[0], ceil_mode);
    const int64_t output_h = pooling_output_shape(
        input_h, params.kernel[1], params.padding[1], params.stride[1], ceil_mode);
    const int64_t output_w = pooling_output_shape(
        input_w, params.kernel[2], params.padding[2], params.stride[2], ceil_mode);
    const int64_t total = output.numel();
    if (total == 0) return;
    const int threads = avg_pool_threads(total);
    const int blocks = static_cast<int>(
        std::min<int64_t>((total + threads - 1) / threads, 65535));
    const int64_t divisor = divisor_override.value_or(0);

    // The window walk multiplies positions per tap; keeping them in 32 bits
    // halves that arithmetic.  The narrow form is used whenever every position
    // and every intermediate product the walk forms is representable.
    const int64_t extents[] = {
        total, input.numel(), input_d, input_h, input_w,
        output_d, output_h, output_w,
        input_d + params.padding[0], input_h + params.padding[1],
        input_w + params.padding[2]};
    const int64_t widest =
        *std::max_element(std::begin(extents), std::end(extents));
    if (widest <= std::numeric_limits<int32_t>::max()) {
        switch (input.dtype()) {
            case DType::Float32:
                launch_avg_pool3d_forward_typed<float, int32_t>(
                    input, output, params, count_include_pad, divisor,
                    input_d, input_h, input_w, output_d, output_h, output_w,
                    total, blocks, threads);
                break;
            case DType::Float64:
                launch_avg_pool3d_forward_typed<double, int32_t>(
                    input, output, params, count_include_pad, divisor,
                    input_d, input_h, input_w, output_d, output_h, output_w,
                    total, blocks, threads);
                break;
            case DType::Float16:
                launch_avg_pool3d_forward_typed<tensorplay::Half, int32_t>(
                    input, output, params, count_include_pad, divisor,
                    input_d, input_h, input_w, output_d, output_h, output_w,
                    total, blocks, threads);
                break;
            case DType::BFloat16:
                launch_avg_pool3d_forward_typed<tensorplay::BFloat16, int32_t>(
                    input, output, params, count_include_pad, divisor,
                    input_d, input_h, input_w, output_d, output_h, output_w,
                    total, blocks, threads);
                break;
            default:
                TP_THROW(RuntimeError,
                         "avg_pool3d CUDA supports Float32/Float64/Float16/BFloat16 only");
        }
    } else {
        switch (input.dtype()) {
            case DType::Float32:
                launch_avg_pool3d_forward_typed<float, int64_t>(
                    input, output, params, count_include_pad, divisor,
                    input_d, input_h, input_w, output_d, output_h, output_w,
                    total, blocks, threads);
                break;
            case DType::Float64:
                launch_avg_pool3d_forward_typed<double, int64_t>(
                    input, output, params, count_include_pad, divisor,
                    input_d, input_h, input_w, output_d, output_h, output_w,
                    total, blocks, threads);
                break;
            case DType::Float16:
                launch_avg_pool3d_forward_typed<tensorplay::Half, int64_t>(
                    input, output, params, count_include_pad, divisor,
                    input_d, input_h, input_w, output_d, output_h, output_w,
                    total, blocks, threads);
                break;
            case DType::BFloat16:
                launch_avg_pool3d_forward_typed<tensorplay::BFloat16, int64_t>(
                    input, output, params, count_include_pad, divisor,
                    input_d, input_h, input_w, output_d, output_h, output_w,
                    total, blocks, threads);
                break;
            default:
                TP_THROW(RuntimeError,
                         "avg_pool3d CUDA supports Float32/Float64/Float16/BFloat16 only");
        }
    }
}

// Atomic-free gather backward for 1D depth-window stride-1 avg_pool3d
// (kH == kW == 1, sD == sH == sW == 1, pH == pW == 0, !ceil_mode).
// Each block processes one (nc, d) slice with uniform [od_start, od_end) loop
// bounds and coalesced hw indexing; skips Tensor::zeros and all global atomics.
template <typename scalar_t, typename acc_t>
__global__ void avg_pool3d_depth1d_s1_bwd_kernel(
    const scalar_t* __restrict__ grad_output,
    scalar_t* __restrict__ grad_input,
    int32_t in_d, int32_t out_d, int32_t hw,
    int32_t kD, int32_t pD,
    bool count_include_pad, bool has_div_override, acc_t div_override,
    bool uniform_div, acc_t inv_div) {
    const int32_t hw_idx = static_cast<int32_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (hw_idx >= hw) return;
    const int32_t nc_d = static_cast<int32_t>(blockIdx.y);
    const int32_t nc = nc_d / in_d;
    const int32_t d = nc_d - nc * in_d;
    const int32_t od_start = max(0, d + pD - kD + 1);
    const int32_t od_end = min(out_d, d + pD + 1);
    const int64_t out_base = static_cast<int64_t>(nc) * out_d * hw + hw_idx;
    acc_t sum = acc_t(0);
    if (uniform_div) {
        for (int32_t od = od_start; od < od_end; ++od) {
            sum += static_cast<acc_t>(grad_output[out_base + static_cast<int64_t>(od) * hw]);
        }
        sum *= inv_div;
    } else {
        for (int32_t od = od_start; od < od_end; ++od) {
            const int32_t ds_raw = od - pD;
            const int32_t de_raw = min(ds_raw + kD, in_d + pD);
            const acc_t div = has_div_override
                ? div_override
                : static_cast<acc_t>(count_include_pad
                    ? (de_raw - ds_raw)
                    : (min(de_raw, in_d) - max(ds_raw, 0)));
            sum += static_cast<acc_t>(grad_output[out_base + static_cast<int64_t>(od) * hw]) / div;
        }
    }
    grad_input[static_cast<int64_t>(nc_d) * hw + hw_idx] = static_cast<scalar_t>(sum);
}

template <typename scalar_t>
void launch_avg_pool3d_depth1d_s1_backward(
    const Tensor& grad_output, Tensor& grad_input, const Pool3dParams& params,
    bool count_include_pad, std::optional<int64_t> divisor_override) {
    using acc_t = typename PoolAccum<scalar_t>::type;
    const int64_t nc = grad_input.size(0) * grad_input.size(1);
    const int64_t in_d = grad_input.size(2);
    const int64_t out_d = grad_output.size(2);
    const int64_t hw = grad_input.size(3) * grad_input.size(4);
    if (nc == 0 || in_d == 0 || hw == 0) return;
    const bool has_div = divisor_override.has_value();
    const bool uniform_div =
        has_div ||
        (count_include_pad && in_d == out_d && params.kernel[0] == 2 * params.padding[0] + 1);
    const acc_t div_ov = has_div ? static_cast<acc_t>(*divisor_override) : acc_t(1);
    const acc_t inv_div = uniform_div
        ? static_cast<acc_t>(1.0 / static_cast<double>(has_div ? *divisor_override : params.kernel[0]))
        : acc_t(1);
    const dim3 grid(static_cast<unsigned>((hw + 255) / 256),
                    static_cast<unsigned>(nc * in_d));
    avg_pool3d_depth1d_s1_bwd_kernel<scalar_t, acc_t>
        <<<grid, 256, 0, getCurrentCUDAStream().stream()>>>(
            grad_output.data_ptr<scalar_t>(), grad_input.data_ptr<scalar_t>(),
            static_cast<int32_t>(in_d), static_cast<int32_t>(out_d),
            static_cast<int32_t>(hw),
            static_cast<int32_t>(params.kernel[0]),
            static_cast<int32_t>(params.padding[0]),
            count_include_pad, has_div, div_ov, uniform_div, inv_div);
    const auto error = cudaGetLastError();
    if (error != cudaSuccess) {
        TP_THROW(RuntimeError,
                 std::string("avg_pool3d_backward CUDA kernel: ") +
                 cudaGetErrorString(error));
    }
}

// Gather backward for exact 2x2x2 non-overlapping zero-padding avg_pool3d:
// one grad_output read per 8 grad_input writes with coalesced pair stores
// (uint32_t for 2-byte types, float2 for float32) and no atomics/zeroing.
template <typename scalar_t, typename acc_t, typename PairT>
__device__ __forceinline__ PairT pack_pair(scalar_t v);

template <>
__device__ __forceinline__ uint32_t pack_pair<tensorplay::Half, float, uint32_t>(
    tensorplay::Half v) {
    uint16_t b = 0;
    memcpy(&b, &v, sizeof(b));
    return static_cast<uint32_t>(b) | (static_cast<uint32_t>(b) << 16);
}

template <>
__device__ __forceinline__ uint32_t pack_pair<tensorplay::BFloat16, float, uint32_t>(
    tensorplay::BFloat16 v) {
    uint16_t b = 0;
    memcpy(&b, &v, sizeof(b));
    return static_cast<uint32_t>(b) | (static_cast<uint32_t>(b) << 16);
}

template <>
__device__ __forceinline__ float2 pack_pair<float, float, float2>(float v) {
    return make_float2(v, v);
}

template <typename scalar_t, typename acc_t, typename PairT>
__global__ void avg_pool3d_k2s2_bwd_vec_kernel(
    int32_t total_out, const scalar_t* __restrict__ grad_output,
    PairT* __restrict__ grad_input_pair,
    int32_t out_h, int32_t out_w,
    acc_t inv_div, acc_t div_val, bool exact_mul) {
    const int32_t out_hw = out_h * out_w;
    const int32_t step = static_cast<int32_t>(blockDim.x) * gridDim.x;
    for (int32_t idx = static_cast<int32_t>(blockIdx.x) * blockDim.x + threadIdx.x;
         idx < total_out; idx += step) {
        const int32_t nc_od = idx / out_hw;
        const int32_t rem = idx - nc_od * out_hw;
        const int32_t oh = rem / out_w;
        const int32_t ow = rem - oh * out_w;
        const acc_t g = static_cast<acc_t>(grad_output[idx]);
        const scalar_t val = static_cast<scalar_t>(exact_mul ? (g * inv_div) : (g / div_val));
        const PairT pair = pack_pair<scalar_t, acc_t, PairT>(val);
        // in_w / 2 == out_w, so PairT stride per input row is out_w and per input depth is 2 * out_hw.
        const int64_t d_stride = static_cast<int64_t>(out_hw) * 2;
        const int64_t base =
            static_cast<int64_t>(nc_od) * (d_stride * 2) +
            static_cast<int64_t>(oh) * (out_w * 2) + ow;
        grad_input_pair[base] = pair;
        grad_input_pair[base + out_w] = pair;
        grad_input_pair[base + d_stride] = pair;
        grad_input_pair[base + d_stride + out_w] = pair;
    }
}

// Gather backward for non-overlapping zero-padding avg_pool3d (e.g. k2s2):
// zero atomics and zero pre-zeroing of grad_input.
template <typename scalar_t, typename acc_t>
__global__ void avg_pool3d_nonoverlap_bwd_kernel(
    int32_t total_in, const scalar_t* __restrict__ grad_output,
    scalar_t* __restrict__ grad_input,
    int32_t input_d, int32_t input_h, int32_t input_w,
    int32_t output_d, int32_t output_h, int32_t output_w,
    int32_t kD, int32_t kH, int32_t kW,
    int32_t sD, int32_t sH, int32_t sW,
    acc_t inv_div) {
    const int32_t in_hw = input_h * input_w;
    const int32_t in_vol = input_d * in_hw;
    const int32_t out_hw = output_h * output_w;
    const int32_t out_vol = output_d * out_hw;
    const int32_t step = static_cast<int32_t>(blockDim.x) * gridDim.x;
    for (int32_t idx = static_cast<int32_t>(blockIdx.x) * blockDim.x + threadIdx.x;
         idx < total_in; idx += step) {
        const int32_t nc = idx / in_vol;
        const int32_t rem0 = idx - nc * in_vol;
        const int32_t d = rem0 / in_hw;
        const int32_t rem1 = rem0 - d * in_hw;
        const int32_t h = rem1 / input_w;
        const int32_t w = rem1 - h * input_w;
        const int32_t od = d / sD;
        const int32_t oh = h / sH;
        const int32_t ow = w / sW;
        const bool hit =
            (d - od * sD < kD) && (h - oh * sH < kH) && (w - ow * sW < kW) &&
            od < output_d && oh < output_h && ow < output_w;
        if (hit) {
            const int64_t out_idx =
                static_cast<int64_t>(nc) * out_vol + od * out_hw + oh * output_w + ow;
            grad_input[idx] =
                static_cast<scalar_t>(static_cast<acc_t>(grad_output[out_idx]) * inv_div);
        } else {
            grad_input[idx] = scalar_t(0);
        }
    }
}

template <typename scalar_t>
void launch_avg_pool3d_nonoverlap_backward(
    const Tensor& grad_output, Tensor& grad_input, const Pool3dParams& params,
    int64_t divisor_val) {
    using acc_t = typename PoolAccum<scalar_t>::type;
    const int64_t total_in = grad_input.numel();
    if (total_in == 0) return;
    const int64_t in_d = grad_input.size(-3);
    const int64_t in_h = grad_input.size(-2);
    const int64_t in_w = grad_input.size(-1);
    const int64_t out_d = grad_output.size(-3);
    const int64_t out_h = grad_output.size(-2);
    const int64_t out_w = grad_output.size(-1);
    const int64_t total_out = grad_output.numel();
    const bool k2s2_exact =
        params.kernel[0] == 2 && params.kernel[1] == 2 && params.kernel[2] == 2 &&
        params.stride[0] == 2 && params.stride[1] == 2 && params.stride[2] == 2 &&
        in_d == out_d * 2 && in_h == out_h * 2 && in_w == out_w * 2 &&
        total_out > 0 && total_out <= INT32_MAX;
    if constexpr (std::is_same_v<scalar_t, tensorplay::Half> ||
                  std::is_same_v<scalar_t, tensorplay::BFloat16>) {
        if (k2s2_exact &&
            (reinterpret_cast<uintptr_t>(grad_input.data_ptr()) & 3u) == 0u) {
            const int64_t blocks = std::min<int64_t>((total_out + 255) / 256, 65535);
            const acc_t inv_div = static_cast<acc_t>(1.0 / static_cast<double>(divisor_val));
            avg_pool3d_k2s2_bwd_vec_kernel<scalar_t, acc_t, uint32_t>
                <<<static_cast<unsigned>(blocks), 256, 0, getCurrentCUDAStream().stream()>>>(
                    static_cast<int32_t>(total_out), grad_output.data_ptr<scalar_t>(),
                    static_cast<uint32_t*>(grad_input.data_ptr()),
                    static_cast<int32_t>(out_h),
                    static_cast<int32_t>(out_w), inv_div, static_cast<acc_t>(divisor_val),
                    divisor_val == 8);
            const auto error = cudaGetLastError();
            if (error != cudaSuccess) {
                TP_THROW(RuntimeError,
                         std::string("avg_pool3d_backward CUDA kernel: ") +
                         cudaGetErrorString(error));
            }
            return;
        }
    } else if constexpr (std::is_same_v<scalar_t, float>) {
        if (k2s2_exact &&
            (reinterpret_cast<uintptr_t>(grad_input.data_ptr()) & 7u) == 0u) {
            const int64_t blocks = std::min<int64_t>((total_out + 255) / 256, 65535);
            const acc_t inv_div = static_cast<acc_t>(1.0 / static_cast<double>(divisor_val));
            avg_pool3d_k2s2_bwd_vec_kernel<float, float, float2>
                <<<static_cast<unsigned>(blocks), 256, 0, getCurrentCUDAStream().stream()>>>(
                    static_cast<int32_t>(total_out), grad_output.data_ptr<float>(),
                    static_cast<float2*>(grad_input.data_ptr()),
                    static_cast<int32_t>(out_h),
                    static_cast<int32_t>(out_w), inv_div, static_cast<float>(divisor_val),
                    divisor_val == 8);
            const auto error = cudaGetLastError();
            if (error != cudaSuccess) {
                TP_THROW(RuntimeError,
                         std::string("avg_pool3d_backward CUDA kernel: ") +
                         cudaGetErrorString(error));
            }
            return;
        }
    }
    const int64_t blocks = std::min<int64_t>((total_in + 255) / 256, 65535);
    const acc_t inv_div = static_cast<acc_t>(1.0 / static_cast<double>(divisor_val));
    avg_pool3d_nonoverlap_bwd_kernel<scalar_t, acc_t>
        <<<static_cast<unsigned>(blocks), 256, 0, getCurrentCUDAStream().stream()>>>(
            static_cast<int32_t>(total_in), grad_output.data_ptr<scalar_t>(),
            grad_input.data_ptr<scalar_t>(),
            static_cast<int32_t>(grad_input.size(-3)),
            static_cast<int32_t>(grad_input.size(-2)),
            static_cast<int32_t>(grad_input.size(-1)),
            static_cast<int32_t>(grad_output.size(-3)),
            static_cast<int32_t>(grad_output.size(-2)),
            static_cast<int32_t>(grad_output.size(-1)),
            static_cast<int32_t>(params.kernel[0]),
            static_cast<int32_t>(params.kernel[1]),
            static_cast<int32_t>(params.kernel[2]),
            static_cast<int32_t>(params.stride[0]),
            static_cast<int32_t>(params.stride[1]),
            static_cast<int32_t>(params.stride[2]),
            inv_div);
    const auto error = cudaGetLastError();
    if (error != cudaSuccess) {
        TP_THROW(RuntimeError,
                 std::string("avg_pool3d_backward CUDA kernel: ") +
                 cudaGetErrorString(error));
    }
}

template <typename scalar_t>
void launch_avg_pool3d_backward(const Tensor& grad_output, Tensor& grad_input,
                                const Pool3dParams& params, bool ceil_mode,
                                bool count_include_pad,
                                std::optional<int64_t> divisor_override) {
    using acc_t = typename PoolAccum<scalar_t>::type;
    const int64_t input_d = grad_input.size(-3);
    const int64_t input_h = grad_input.size(-2);
    const int64_t input_w = grad_input.size(-1);
    const int64_t output_d = pooling_output_shape(
        input_d, params.kernel[0], params.padding[0], params.stride[0], ceil_mode);
    const int64_t output_h = pooling_output_shape(
        input_h, params.kernel[1], params.padding[1], params.stride[1], ceil_mode);
    const int64_t output_w = pooling_output_shape(
        input_w, params.kernel[2], params.padding[2], params.stride[2], ceil_mode);
    const int64_t total = grad_output.numel();
    if (total == 0) return;
    const int64_t blocks = std::min<int64_t>((total + 255) / 256, 65535);
    avg_pool3d_backward_kernel<scalar_t, acc_t><<<static_cast<unsigned>(blocks), 256,
                                                    0, getCurrentCUDAStream().stream()>>>(
        total, grad_output.data_ptr<scalar_t>(), grad_input.data_ptr<scalar_t>(),
        input_d, input_h, input_w, output_d, output_h, output_w,
        params.kernel[0], params.kernel[1], params.kernel[2],
        params.stride[0], params.stride[1], params.stride[2],
        params.padding[0], params.padding[1], params.padding[2],
        count_include_pad, divisor_override.value_or(0));
    const auto error = cudaGetLastError();
    if (error != cudaSuccess) {
        TP_THROW(RuntimeError, std::string("avg_pool3d_backward CUDA kernel: ") +
                 cudaGetErrorString(error));
    }
}

Tensor avg_pool3d_native_cuda(const Tensor& input,
                              const std::vector<int64_t>& kernel_size,
                              const std::vector<int64_t>& stride,
                              const std::vector<int64_t>& padding,
                              bool ceil_mode, bool count_include_pad,
                              std::optional<int64_t> divisor_override) {
    if (isQuantizedType(input.dtype())) return quant::pool_cuda(input, kernel_size.size() == 1 ? std::vector<int64_t>(3, kernel_size[0]) : kernel_size, stride, padding, {}, ceil_mode, count_include_pad, divisor_override, 0);

    if (input.dim() == 4) {
        return avg_pool3d_native_cuda(input.unsqueeze(0), kernel_size, stride,
                                      padding, ceil_mode, count_include_pad,
                                      divisor_override).squeeze(0);
    }
    const Pool3dParams params = check_pool3d_args(
        input, kernel_size, stride, padding, ceil_mode, "avg_pool3d");
    if (divisor_override.has_value() && *divisor_override == 0) {
        TP_THROW(ValueError, "avg_pool3d: divisor must be not zero");
    }
    const int64_t output_d = pooling_output_shape(
        input.size(-3), params.kernel[0], params.padding[0], params.stride[0], ceil_mode);
    const int64_t output_h = pooling_output_shape(
        input.size(-2), params.kernel[1], params.padding[1], params.stride[1], ceil_mode);
    const int64_t output_w = pooling_output_shape(
        input.size(-1), params.kernel[2], params.padding[2], params.stride[2], ceil_mode);
    Tensor input_c = input.is_contiguous() ? input : input.contiguous();
    Tensor output = Tensor::empty({input.size(0), input.size(1), output_d,
                                   output_h, output_w}, input.dtype(), input.device());
    switch (input.dtype()) {
        case DType::Float32:
            launch_avg_pool3d_forward<float>(input_c, output, params, ceil_mode,
                                              count_include_pad, divisor_override);
            break;
        case DType::Float64:
            launch_avg_pool3d_forward<double>(input_c, output, params, ceil_mode,
                                               count_include_pad, divisor_override);
            break;
        case DType::Float16:
            launch_avg_pool3d_forward<tensorplay::Half>(input_c, output, params, ceil_mode,
                                                         count_include_pad, divisor_override);
            break;
        case DType::BFloat16:
            launch_avg_pool3d_forward<tensorplay::BFloat16>(input_c, output, params, ceil_mode,
                                                            count_include_pad, divisor_override);
            break;
        default:
            TP_THROW(NotImplementedError,
                     "avg_pool3d CUDA supports Float32/Float64/Float16/BFloat16 only");
    }
    return output;
}

Tensor avg_pool3d_backward_native_cuda(
    const Tensor& grad_output, const Tensor& input,
    const std::vector<int64_t>& kernel_size, const std::vector<int64_t>& stride,
    const std::vector<int64_t>& padding, bool ceil_mode, bool count_include_pad,
    std::optional<int64_t> divisor_override) {
    if (input.dim() == 4 && grad_output.dim() == 4) {
        return avg_pool3d_backward_native_cuda(
            grad_output.unsqueeze(0), input.unsqueeze(0), kernel_size, stride,
            padding, ceil_mode, count_include_pad, divisor_override).squeeze(0);
    }
    const Pool3dParams params = check_pool3d_args(
        input, kernel_size, stride, padding, ceil_mode, "avg_pool3d_backward");
    if (divisor_override.has_value() && *divisor_override == 0) {
        TP_THROW(ValueError, "avg_pool3d_backward: divisor must be not zero");
    }
    const int64_t output_d = pooling_output_shape(
        input.size(-3), params.kernel[0], params.padding[0], params.stride[0], ceil_mode);
    const int64_t output_h = pooling_output_shape(
        input.size(-2), params.kernel[1], params.padding[1], params.stride[1], ceil_mode);
    const int64_t output_w = pooling_output_shape(
        input.size(-1), params.kernel[2], params.padding[2], params.stride[2], ceil_mode);
    if (grad_output.dim() != 5 || grad_output.size(-3) != output_d ||
        grad_output.size(-2) != output_h || grad_output.size(-1) != output_w) {
        TP_THROW(ValueError, "avg_pool3d_backward: grad_output has invalid shape");
    }
    Tensor grad_output_c = grad_output.is_contiguous() ? grad_output : grad_output.contiguous();
    const bool non_overlap =
        !ceil_mode &&
        params.padding[0] == 0 && params.padding[1] == 0 && params.padding[2] == 0 &&
        params.stride[0] >= params.kernel[0] &&
        params.stride[1] >= params.kernel[1] &&
        params.stride[2] >= params.kernel[2] &&
        input.numel() <= INT32_MAX;
    if (non_overlap) {
        Tensor grad_input = Tensor::empty(
            static_cast<std::vector<int64_t>>(input.shape()), input.dtype(), input.device());
        const int64_t div_val = divisor_override.has_value()
            ? *divisor_override
            : (params.kernel[0] * params.kernel[1] * params.kernel[2]);
        switch (input.dtype()) {
            case DType::Float32:
                launch_avg_pool3d_nonoverlap_backward<float>(grad_output_c, grad_input, params, div_val);
                break;
            case DType::Float64:
                launch_avg_pool3d_nonoverlap_backward<double>(grad_output_c, grad_input, params, div_val);
                break;
            case DType::Float16:
                launch_avg_pool3d_nonoverlap_backward<tensorplay::Half>(grad_output_c, grad_input, params, div_val);
                break;
            case DType::BFloat16:
                launch_avg_pool3d_nonoverlap_backward<tensorplay::BFloat16>(grad_output_c, grad_input, params, div_val);
                break;
            default:
                TP_THROW(NotImplementedError,
                         "avg_pool3d_backward CUDA supports Float32/Float64/Float16/BFloat16 only");
        }
        return grad_input;
    }
    const bool depth1d_s1 =
        !ceil_mode &&
        params.kernel[1] == 1 && params.kernel[2] == 1 &&
        params.stride[0] == 1 && params.stride[1] == 1 && params.stride[2] == 1 &&
        params.padding[1] == 0 && params.padding[2] == 0 &&
        input.size(0) * input.size(1) * input.size(2) <= 65535 &&
        input.size(3) * input.size(4) <= INT32_MAX &&
        input.numel() <= INT32_MAX && grad_output.numel() <= INT32_MAX;
    if (depth1d_s1) {
        Tensor grad_input = Tensor::empty(
            static_cast<std::vector<int64_t>>(input.shape()), input.dtype(), input.device());
        switch (input.dtype()) {
            case DType::Float32:
                launch_avg_pool3d_depth1d_s1_backward<float>(
                    grad_output_c, grad_input, params, count_include_pad, divisor_override);
                break;
            case DType::Float64:
                launch_avg_pool3d_depth1d_s1_backward<double>(
                    grad_output_c, grad_input, params, count_include_pad, divisor_override);
                break;
            case DType::Float16:
                launch_avg_pool3d_depth1d_s1_backward<tensorplay::Half>(
                    grad_output_c, grad_input, params, count_include_pad, divisor_override);
                break;
            case DType::BFloat16:
                launch_avg_pool3d_depth1d_s1_backward<tensorplay::BFloat16>(
                    grad_output_c, grad_input, params, count_include_pad, divisor_override);
                break;
            default:
                TP_THROW(NotImplementedError,
                         "avg_pool3d_backward CUDA supports Float32/Float64/Float16/BFloat16 only");
        }
        return grad_input;
    }
    Tensor grad_input = Tensor::zeros(
        static_cast<std::vector<int64_t>>(input.shape()), input.dtype(), input.device());
    switch (input.dtype()) {
        case DType::Float32:
            launch_avg_pool3d_backward<float>(grad_output_c, grad_input, params, ceil_mode,
                                               count_include_pad, divisor_override);
            break;
        case DType::Float64:
            launch_avg_pool3d_backward<double>(grad_output_c, grad_input, params, ceil_mode,
                                                count_include_pad, divisor_override);
            break;
        case DType::Float16:
            launch_avg_pool3d_backward<tensorplay::Half>(grad_output_c, grad_input, params,
                                                          ceil_mode, count_include_pad,
                                                          divisor_override);
            break;
        case DType::BFloat16:
            launch_avg_pool3d_backward<tensorplay::BFloat16>(grad_output_c, grad_input, params,
                                                             ceil_mode, count_include_pad,
                                                             divisor_override);
            break;
        default:
            TP_THROW(NotImplementedError,
                     "avg_pool3d_backward CUDA supports Float32/Float64/Float16/BFloat16 only");
    }
    return grad_input;
}

} // namespace

namespace {

Tensor& avg_pool3d_out_cuda(const Tensor& self,
                            const std::vector<int64_t>& kernel_size,
                            const std::vector<int64_t>& stride,
                            const std::vector<int64_t>& padding,
                            bool ceil_mode, bool count_include_pad,
                            std::optional<int64_t> divisor_override,
                            Tensor& out) {
    write_out(out, avg_pool3d_native_cuda(self, kernel_size, stride, padding, ceil_mode,
                                 count_include_pad, divisor_override));
    return out;
}

Tensor& avg_pool3d_backward_grad_input_cuda(
    const Tensor& grad_output, const Tensor& input,
    const std::vector<int64_t>& kernel_size,
    const std::vector<int64_t>& stride, const std::vector<int64_t>& padding,
    bool ceil_mode, bool count_include_pad,
    std::optional<int64_t> divisor_override, Tensor& grad_input) {
    write_out(grad_input, avg_pool3d_backward_native_cuda(
        grad_output, input, kernel_size, stride, padding, ceil_mode,
        count_include_pad, divisor_override));
    return grad_input;
}

} // namespace

TENSORPLAY_LIBRARY_IMPL(CUDA, NativeAveragePool3d) {
    m.impl("avg_pool3d", avg_pool3d_native_cuda);
    m.impl("avg_pool3d_backward", avg_pool3d_backward_native_cuda);
    m.impl("avg_pool3d.out", avg_pool3d_out_cuda);
    m.impl("avg_pool3d_backward.grad_input",
           avg_pool3d_backward_grad_input_cuda);
}

} // namespace cuda
} // namespace tensorplay
