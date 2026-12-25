#pragma once

// Shared norm reduction kernel templates instantiated per dtype in
// reduce_norm/*.cu.

#include "ReduceNormDecl.cuh"
#include "ReduceEngine.cuh"

#include <algorithm>
#include <limits>

namespace tensorplay {
namespace cuda {
namespace reduce_family {

template <typename T>
Tensor norm_same_dtype(
        const Tensor& input, const ReductionSpec& spec, bool keepdim, double p) {
    using AccT = same_dtype_acc_t<T>;
    if (input.numel() == 0) {
        if (spec.reduced_numel == 0 &&
            (p < 0.0 || p == std::numeric_limits<double>::infinity())) {
            TP_THROW(RuntimeError,
                     "norm cannot reduce an empty dimension for this order");
        }
        return Tensor::zeros(
            reduction_output_shape(input, spec, keepdim), input.dtype(), input.device());
    }
    if (p == 0.0) {
        return run_reduction_typed<T, AccT, T>(
            input, spec, keepdim, input.dtype(), NormZeroOps<T, AccT, T>{}, AccT(0));
    }
    if (p == 1.0) {
        return run_reduction_typed<T, AccT, T>(
            input, spec, keepdim, input.dtype(), NormOneOps<T, AccT, T>{}, AccT(0));
    }
    if (p == 2.0) {
        return run_reduction_typed<T, AccT, T>(
            input, spec, keepdim, input.dtype(), NormTwoOps<AccT, T>{}, AccT(0));
    }
    if (p == std::numeric_limits<double>::infinity()) {
        return run_reduction_typed<T, AccT, T>(
            input, spec, keepdim, input.dtype(), AbsMaxOps<T, AccT, T>{}, AccT(0));
    }
    if (p == -std::numeric_limits<double>::infinity()) {
        return run_reduction_typed<T, AccT, T>(
            input, spec, keepdim, input.dtype(), AbsMinOps<T, AccT, T>{},
            std::numeric_limits<AccT>::infinity());
    }
    return run_reduction_typed<T, AccT, T>(
        input, spec, keepdim, input.dtype(), NormOps<T, AccT, T>{static_cast<AccT>(p)},
        AccT(0));
}

template <typename InputT, typename AccT>
__device__ __forceinline__ AccT norm2_thread_sum(
        int64_t n, const InputT* input, int64_t first, int64_t stride) {
    constexpr int kSpan = 16 / static_cast<int>(sizeof(InputT));
    union Span {
        uint4 raw;
        InputT elems[kSpan];
    };
    AccT value = AccT(0);
    if ((reinterpret_cast<uintptr_t>(input) & 15u) == 0) {
        const int64_t spans = n / kSpan;
        for (int64_t span = first; span < spans; span += stride) {
            Span loaded;
            loaded.raw = *reinterpret_cast<const uint4*>(input + span * kSpan);
#pragma unroll
            for (int j = 0; j < kSpan; ++j) {
                const AccT v = static_cast<AccT>(loaded.elems[j]);
                value += v * v;
            }
        }
        if (first == 0) {
            for (int64_t i = spans * kSpan; i < n; ++i) {
                const AccT v = static_cast<AccT>(input[i]);
                value += v * v;
            }
        }
        return value;
    }
    for (int64_t i = first; i < n; i += stride) {
        const AccT v = static_cast<AccT>(input[i]);
        value += v * v;
    }
    return value;
}

template <typename InputT, typename AccT, typename OutputT>
__global__ void norm2_single_block_kernel(
        int64_t n, const InputT* input, OutputT* output) {
    AccT value = norm2_thread_sum<InputT, AccT>(
        n, input, threadIdx.x, blockDim.x);

    const int lane = threadIdx.x & 31;
    const int warp = threadIdx.x >> 5;
    for (int offset = 16; offset > 0; offset >>= 1) {
        value += __shfl_down_sync(0xffffffffffffffffull, value, offset);
    }
    __shared__ AccT warp_values[32];
    if (lane == 0) warp_values[warp] = value;
    __syncthreads();

    if (warp == 0) {
        const int warp_count = (blockDim.x + 31) / 32;
        value = lane < warp_count ? warp_values[lane] : AccT(0);
        for (int offset = 16; offset > 0; offset >>= 1) {
            value += __shfl_down_sync(0xffffffffffffffffull, value, offset);
        }
        if (lane == 0) {
            if constexpr (std::is_same_v<AccT, float>) {
                output[0] = static_cast<OutputT>(sqrtf(value));
            } else {
                output[0] = static_cast<OutputT>(::sqrt(value));
            }
        }
    }
}

template <typename InputT, typename AccT>
__global__ void norm2_atomic_kernel(
        int64_t n, const InputT* input, AccT* accumulator) {
    const int64_t first =
        static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    const int64_t stride = static_cast<int64_t>(blockDim.x) * gridDim.x;
    AccT value = norm2_thread_sum<InputT, AccT>(n, input, first, stride);

    const int lane = threadIdx.x & 31;
    const int warp = threadIdx.x >> 5;
    for (int offset = 16; offset > 0; offset >>= 1) {
        value += __shfl_down_sync(0xffffffffffffffffull, value, offset);
    }
    __shared__ AccT warp_values[32];
    if (lane == 0) warp_values[warp] = value;
    __syncthreads();

    if (warp == 0) {
        const int warp_count = (blockDim.x + 31) / 32;
        value = lane < warp_count ? warp_values[lane] : AccT(0);
        for (int offset = 16; offset > 0; offset >>= 1) {
            value += __shfl_down_sync(0xffffffffffffffffull, value, offset);
        }
        if (lane == 0) atomicAdd(accumulator, value);
    }
}

template <typename AccT, typename OutputT>
__global__ void norm2_finalize_scalar_kernel(
        const AccT* accumulator, OutputT* output) {
    if (threadIdx.x == 0) {
        const AccT value = *accumulator;
        if constexpr (std::is_same_v<AccT, float>) {
            output[0] = static_cast<OutputT>(sqrtf(value));
        } else {
            output[0] = static_cast<OutputT>(::sqrt(value));
        }
    }
}

template <typename InputT, typename AccT>
Tensor norm2_global_fast_typed(const Tensor& self) {
    Tensor result = Tensor::empty({}, self.dtype(), self.device());
    const int64_t n = self.numel();
    if (n == 0) {
        result.zero_();
        return result;
    }

    constexpr int block_size = 256;
    const auto stream = getCurrentCUDAStream().stream();

    constexpr int64_t single_block_limit = 64 * 1024;
    if (n <= single_block_limit) {
        const int single_block_threads = n > 64 * 1024 ? 512 : block_size;
        norm2_single_block_kernel<InputT, AccT, InputT><<<1, single_block_threads, 0, stream>>>(
            n, static_cast<const InputT*>(self.data_ptr()),
            static_cast<InputT*>(result.data_ptr()));
        CUDA_CHECK(cudaGetLastError());
        return result;
    }

    constexpr int elements_per_thread = 8;
    const int64_t needed =
        (n + static_cast<int64_t>(block_size * elements_per_thread) - 1) /
        static_cast<int64_t>(block_size * elements_per_thread);
    constexpr int64_t target = 1024;
    const int blocks = static_cast<int>(std::max<int64_t>(1, std::min<int64_t>(needed, target)));

    const DType accumulator_dtype =
        std::is_same_v<AccT, float> ? DType::Float32 : DType::Float64;
    Tensor accumulator = Tensor::empty({}, accumulator_dtype, self.device());
    CUDA_CHECK(cudaMemsetAsync(accumulator.data_ptr(), 0, sizeof(AccT), stream));
    norm2_atomic_kernel<InputT, AccT><<<blocks, block_size, 0, stream>>>(
        n, static_cast<const InputT*>(self.data_ptr()),
        static_cast<AccT*>(accumulator.data_ptr()));
    CUDA_CHECK(cudaGetLastError());
    norm2_finalize_scalar_kernel<AccT, InputT><<<1, 32, 0, stream>>>(
        static_cast<const AccT*>(accumulator.data_ptr()),
        static_cast<InputT*>(result.data_ptr()));
    CUDA_CHECK(cudaGetLastError());
    return result;
}

} // namespace reduce_family
} // namespace cuda
} // namespace tensorplay

#define TP_DEFINE_NORM_DTYPE(FN, T, AccT)                                        \
    Tensor FN(const Tensor& self, const std::vector<int64_t>& dim, double p,     \
              bool keepdim, bool try_fast_global) {                              \
        if (try_fast_global) {                                                   \
            return reduce_family::norm2_global_fast_typed<T, AccT>(self);        \
        }                                                                        \
        const reduce_family::ReductionSpec spec =                                \
            reduce_family::make_reduction_spec(self, dim);                       \
        return reduce_family::norm_same_dtype<T>(self, spec, keepdim, p);        \
    }
