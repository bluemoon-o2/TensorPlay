#include "ReduceMoment.cuh"

#include <algorithm>
#include <vector>

namespace tensorplay {
namespace cuda {

using namespace reduce_family;

namespace {

using FloatMoment = WelfordData<float, int32_t>;
using FloatMomentOps = WelfordOps<float, float, int32_t>;

__global__ void welford_full_float_kernel(
        const float* input, int count, FloatMomentOps ops,
        float* moment, float* mean) {
    constexpr int warp_size = reduction::kWarpSize;
    __shared__ FloatMoment warp_moments[reduction::kMaxReduceThreads / warp_size];
    const int lane = threadIdx.x % warp_size;
    const int warp = threadIdx.x / warp_size;
    const int pairs = count / 2;
    const auto* values = reinterpret_cast<const float2*>(input);
    FloatMoment even{};
    FloatMoment odd{};
    for (int i = threadIdx.x; i < pairs; i += blockDim.x) {
        const float2 val = values[i];
        even = ops.reduce(even, val.x, 2 * i);
        odd = ops.reduce(odd, val.y, 2 * i + 1);
    }
    if (threadIdx.x == 0 && count % 2 != 0) {
        even = ops.reduce(even, input[count - 1], count - 1);
    }
    FloatMoment value = ops.combine(even, odd);
    for (int offset = warp_size / 2; offset > 0; offset /= 2) {
        value = ops.combine(value, reduction::reduce_warp_shuffle_down(value, TP_WARP_MASK, offset));
    }
    if (blockDim.x > warp_size) {
        if (lane == 0) warp_moments[warp] = value;
        __syncthreads();
        if (warp != 0) return;
        value = lane < blockDim.x / warp_size ? warp_moments[lane] : FloatMoment{};
        for (int offset = warp_size / 2; offset > 0; offset /= 2) {
            value = ops.combine(value, reduction::reduce_warp_shuffle_down(value, TP_WARP_MASK, offset));
        }
    }
    if (threadIdx.x == 0) {
        *moment = ops.project(value);
        if (mean != nullptr) *mean = ops.project_second(value);
    }
}

bool use_single_block_moments(const Tensor& input, const ReductionSpec& spec) {
    constexpr int max_elements = 16 * reduction::kMaxReduceThreads;
    return input.dtype() == DType::Float32 && input.numel() > 0 &&
           spec.reduced_numel == input.numel() && input.numel() <= max_elements &&
           input.is_contiguous() &&
           reinterpret_cast<uintptr_t>(input.data_ptr<float>()) % alignof(float2) == 0;
}

Tensor welford_full_float(
        const Tensor& input, const ReductionSpec& spec, bool keepdim,
        int64_t correction, bool take_sqrt, Tensor* mean = nullptr) {
    const auto shape = reduction_output_shape(input, spec, keepdim);
    Tensor moment = Tensor::empty(shape, DType::Float32, input.device());
    if (mean != nullptr) *mean = Tensor::empty(shape, DType::Float32, input.device());
    const int count = static_cast<int>(input.numel());
    const int threads = std::clamp(
        reduction::reduction_last_pow2(count / 2),
        reduction::kWarpSize, reduction::kMaxReduceThreads);
    welford_full_float_kernel<<<1, threads, 0, getCurrentCUDAStream().stream()>>>(
        input.data_ptr<float>(), count, FloatMomentOps{static_cast<float>(correction), take_sqrt},
        moment.data_ptr<float>(), mean == nullptr ? nullptr : mean->data_ptr<float>());
    checkCuda(cudaGetLastError(), "CUDA moment reduction launch");
    return moment;
}

__global__ void welford_rows_float_kernel(
        const float* input, int slice, FloatMomentOps ops,
        float* moment, float* mean) {
    constexpr int warp_size = reduction::kWarpSize;
    __shared__ FloatMoment warp_moments[reduction::kMaxReduceThreads / warp_size];
    const float* values = input + static_cast<int64_t>(blockIdx.x) * slice;
    const int lane = threadIdx.x % warp_size;
    const int warp = threadIdx.x / warp_size;
    FloatMoment value{};
    for (int i = threadIdx.x; i < slice; i += blockDim.x) {
        value = ops.reduce(value, values[i], i);
    }
    for (int offset = warp_size / 2; offset > 0; offset /= 2) {
        value = ops.combine(value, reduction::reduce_warp_shuffle_down(value, TP_WARP_MASK, offset));
    }
    if (blockDim.x > warp_size) {
        if (lane == 0) warp_moments[warp] = value;
        __syncthreads();
        if (warp != 0) return;
        value = lane < static_cast<int>(blockDim.x / warp_size) ? warp_moments[lane] : FloatMoment{};
        for (int offset = warp_size / 2; offset > 0; offset /= 2) {
            value = ops.combine(value, reduction::reduce_warp_shuffle_down(value, TP_WARP_MASK, offset));
        }
    }
    if (threadIdx.x == 0) {
        const int64_t row = blockIdx.x;
        moment[row] = ops.project(value);
        if (mean != nullptr) mean[row] = ops.project_second(value);
    }
}

struct RowMomentPlan {
    int64_t rows = 0;
    int64_t slice = 0;
    bool usable = false;
};

bool plan_row_moments(const Tensor& input, const ReductionSpec& spec,
                      RowMomentPlan& plan) {
    constexpr int64_t max_slice = 16 * reduction::kMaxReduceThreads;
    constexpr int64_t max_rows = 1 << 20;
    plan = RowMomentPlan{};
    if (input.dtype() != DType::Float32 || input.numel() <= 0 ||
        !input.is_contiguous() || spec.reduced_numel <= 0) {
        return false;
    }
    const auto shape = static_cast<std::vector<int64_t>>(input.shape());
    size_t first_reduced = shape.size();
    for (size_t dim = 0; dim < shape.size(); ++dim) {
        if (spec.mask[dim]) {
            if (first_reduced == shape.size()) first_reduced = dim;
        } else if (first_reduced != shape.size()) {
            return false;
        }
    }
    if (first_reduced == shape.size()) return false;
    int64_t slice = 1, rows = 1;
    for (size_t dim = 0; dim < shape.size(); ++dim) {
        (dim < first_reduced ? rows : slice) *= shape[dim];
    }
    if (slice <= 0 || slice > max_slice || rows <= 0 || rows > max_rows) return false;
    plan.rows = rows;
    plan.slice = slice;
    plan.usable = true;
    return true;
}

__device__ __forceinline__ FloatMoment combine_equal_count(
        FloatMoment a, FloatMoment b) {
    const float delta = b.mean - a.mean;
    const float new_count = a.nf + b.nf;
    return {
        fmaf(0.5f, delta, a.mean),
        fmaf(delta * delta, 0.5f * a.nf, a.m2 + b.m2),
        -1,
        new_count};
}

// Vectorized single-pass row reduction: keeps each thread's float4 loads in
// registers and computes a shifted local (mean, m2) before merging across the
// block with parallel variance combination, avoiding one division per element.
// Any non-finite local result falls back to serial Welford over the registers.
template <int Threads, int MaxVecs, bool FullTile>
__global__ void __launch_bounds__(Threads)
welford_rows_float_vec4_kernel(
        const float* __restrict__ input, int slice, FloatMomentOps ops,
        float* __restrict__ moment, float* __restrict__ mean) {
    constexpr int warp_size = reduction::kWarpSize;
    constexpr int num_warps = Threads / warp_size;
    __shared__ FloatMoment warp_moments[num_warps];
    const int nvec = slice >> 2;
    const auto* vecs = reinterpret_cast<const float4*>(
        input + static_cast<int64_t>(blockIdx.x) * slice);

    float4 loaded[MaxVecs];
    int count = 0;
    if constexpr (FullTile) {
        #pragma unroll
        for (int k = 0; k < MaxVecs; ++k) {
            loaded[k] = vecs[threadIdx.x + k * Threads];
        }
        count = MaxVecs * 4;
    } else {
        #pragma unroll
        for (int k = 0; k < MaxVecs; ++k) {
            const int idx = threadIdx.x + k * Threads;
            if (idx < nvec) {
                loaded[k] = vecs[idx];
                count += 4;
            }
        }
    }

    FloatMoment value{};
    if constexpr (FullTile) {
        constexpr int kElems = MaxVecs * 4;
        constexpr float kInvElems = 1.0f / static_cast<float>(kElems);
        const float ref = loaded[0].x;
        float sum_d =
            (loaded[0].y - ref) + (loaded[0].z - ref) + (loaded[0].w - ref);
        #pragma unroll
        for (int k = 1; k < MaxVecs; ++k) {
            sum_d += (loaded[k].x - ref) + (loaded[k].y - ref) +
                     (loaded[k].z - ref) + (loaded[k].w - ref);
        }
        const float local_mean = fmaf(sum_d, kInvElems, ref);
        float local_m2 = 0.0f;
        #pragma unroll
        for (int k = 0; k < MaxVecs; ++k) {
            const float d0 = loaded[k].x - local_mean;
            const float d1 = loaded[k].y - local_mean;
            const float d2 = loaded[k].z - local_mean;
            const float d3 = loaded[k].w - local_mean;
            local_m2 = fmaf(d0, d0, local_m2);
            local_m2 = fmaf(d1, d1, local_m2);
            local_m2 = fmaf(d2, d2, local_m2);
            local_m2 = fmaf(d3, d3, local_m2);
        }
        if (isfinite(ref) && isfinite(local_mean) && isfinite(local_m2)) {
            value = {local_mean, local_m2, kElems, static_cast<float>(kElems)};
        } else {
            #pragma unroll
            for (int k = 0; k < MaxVecs; ++k) {
                value = ops.reduce(value, loaded[k].x, 0);
                value = ops.reduce(value, loaded[k].y, 0);
                value = ops.reduce(value, loaded[k].z, 0);
                value = ops.reduce(value, loaded[k].w, 0);
            }
        }
    } else if (count > 0) {
        const float ref = loaded[0].x;
        float sum_d = (loaded[0].y - ref) + (loaded[0].z - ref) + (loaded[0].w - ref);
        #pragma unroll
        for (int k = 1; k < MaxVecs; ++k) {
            if (threadIdx.x + k * Threads < nvec) {
                sum_d += (loaded[k].x - ref) + (loaded[k].y - ref) +
                         (loaded[k].z - ref) + (loaded[k].w - ref);
            }
        }
        const float local_mean = fmaf(sum_d, 1.0f / static_cast<float>(count), ref);
        float local_m2 = 0.0f;
        #pragma unroll
        for (int k = 0; k < MaxVecs; ++k) {
            if (threadIdx.x + k * Threads < nvec) {
                const float d0 = loaded[k].x - local_mean;
                const float d1 = loaded[k].y - local_mean;
                const float d2 = loaded[k].z - local_mean;
                const float d3 = loaded[k].w - local_mean;
                local_m2 = fmaf(d0, d0, local_m2);
                local_m2 = fmaf(d1, d1, local_m2);
                local_m2 = fmaf(d2, d2, local_m2);
                local_m2 = fmaf(d3, d3, local_m2);
            }
        }
        if (isfinite(ref) && isfinite(local_mean) && isfinite(local_m2)) {
            value = {local_mean, local_m2, count, static_cast<float>(count)};
        } else {
            #pragma unroll
            for (int k = 0; k < MaxVecs; ++k) {
                if (threadIdx.x + k * Threads < nvec) {
                    value = ops.reduce(value, loaded[k].x, 0);
                    value = ops.reduce(value, loaded[k].y, 0);
                    value = ops.reduce(value, loaded[k].z, 0);
                    value = ops.reduce(value, loaded[k].w, 0);
                }
            }
        }
    }

    const int lane = threadIdx.x % warp_size;
    const int warp = threadIdx.x / warp_size;
    #pragma unroll
    for (int offset = warp_size / 2; offset > 0; offset >>= 1) {
        const FloatMoment other =
            reduction::reduce_warp_shuffle_down(value, TP_WARP_MASK, offset);
        if constexpr (FullTile) {
            value = combine_equal_count(value, other);
        } else {
            value = ops.combine(value, other);
        }
    }
    if constexpr (num_warps > 1) {
        if (lane == 0) warp_moments[warp] = value;
        __syncthreads();
        if (warp != 0) return;
        value = lane < num_warps ? warp_moments[lane] : FloatMoment{};
        #pragma unroll
        for (int offset = num_warps / 2; offset > 0; offset >>= 1) {
            const FloatMoment other =
                reduction::reduce_warp_shuffle_down(value, TP_WARP_MASK, offset);
            if constexpr (FullTile) {
                value = combine_equal_count(value, other);
            } else {
                value = ops.combine(value, other);
            }
        }
    }
    if (threadIdx.x == 0) {
        const int64_t row = blockIdx.x;
        moment[row] = ops.project(value);
        if (mean != nullptr) mean[row] = ops.project_second(value);
    }
}

// Sub-warp / single-warp vectorized reduction for short aligned float32 rows
// (16 <= slice < 512, slice % 4 == 0). Avoids scalar per-element divisions,
// shared memory, and block barriers on high-row-count shapes such as (M, N, 64).
template <int LanesPerRow, int VecsPerLane, bool FullTile>
__global__ void __launch_bounds__(256)
welford_rows_float_subwarp_vec4_kernel(
        const float* __restrict__ input, int64_t rows, int slice,
        FloatMomentOps ops, float* __restrict__ moment,
        float* __restrict__ mean) {
    static_assert(256 % LanesPerRow == 0, "block size divides rows per block");
    constexpr int kRowsPerBlock = 256 / LanesPerRow;
    const int row_in_block = static_cast<int>(threadIdx.x) / LanesPerRow;
    const int lane_in_row = static_cast<int>(threadIdx.x) & (LanesPerRow - 1);
    const int64_t row =
        static_cast<int64_t>(blockIdx.x) * kRowsPerBlock + row_in_block;
    const int nvec = slice >> 2;

    FloatMoment value{};
    if (row < rows) {
        const auto* vecs = reinterpret_cast<const float4*>(input + row * slice);
        float4 loaded[VecsPerLane];
        int count = 0;
        if constexpr (FullTile) {
            #pragma unroll
            for (int k = 0; k < VecsPerLane; ++k) {
                loaded[k] = vecs[lane_in_row + k * LanesPerRow];
            }
            count = VecsPerLane * 4;
        } else {
            #pragma unroll
            for (int k = 0; k < VecsPerLane; ++k) {
                const int idx = lane_in_row + k * LanesPerRow;
                if (idx < nvec) {
                    loaded[k] = vecs[idx];
                    count += 4;
                }
            }
        }

        if constexpr (FullTile) {
            constexpr int kElems = VecsPerLane * 4;
            constexpr float kInvElems = 1.0f / static_cast<float>(kElems);
            const float ref = loaded[0].x;
            float sum_d =
                (loaded[0].y - ref) + (loaded[0].z - ref) + (loaded[0].w - ref);
            #pragma unroll
            for (int k = 1; k < VecsPerLane; ++k) {
                sum_d += (loaded[k].x - ref) + (loaded[k].y - ref) +
                         (loaded[k].z - ref) + (loaded[k].w - ref);
            }
            const float local_mean = fmaf(sum_d, kInvElems, ref);
            float local_m2 = 0.0f;
            #pragma unroll
            for (int k = 0; k < VecsPerLane; ++k) {
                const float d0 = loaded[k].x - local_mean;
                const float d1 = loaded[k].y - local_mean;
                const float d2 = loaded[k].z - local_mean;
                const float d3 = loaded[k].w - local_mean;
                local_m2 = fmaf(d0, d0, local_m2);
                local_m2 = fmaf(d1, d1, local_m2);
                local_m2 = fmaf(d2, d2, local_m2);
                local_m2 = fmaf(d3, d3, local_m2);
            }
            if (isfinite(ref) && isfinite(local_mean) && isfinite(local_m2)) {
                value = {local_mean, local_m2, kElems, static_cast<float>(kElems)};
            } else {
                #pragma unroll
                for (int k = 0; k < VecsPerLane; ++k) {
                    value = ops.reduce(value, loaded[k].x, 0);
                    value = ops.reduce(value, loaded[k].y, 0);
                    value = ops.reduce(value, loaded[k].z, 0);
                    value = ops.reduce(value, loaded[k].w, 0);
                }
            }
        } else if (count > 0) {
            const float ref = loaded[0].x;
            float sum_d =
                (loaded[0].y - ref) + (loaded[0].z - ref) + (loaded[0].w - ref);
            #pragma unroll
            for (int k = 1; k < VecsPerLane; ++k) {
                if (lane_in_row + k * LanesPerRow < nvec) {
                    sum_d += (loaded[k].x - ref) + (loaded[k].y - ref) +
                             (loaded[k].z - ref) + (loaded[k].w - ref);
                }
            }
            const float local_mean =
                fmaf(sum_d, 1.0f / static_cast<float>(count), ref);
            float local_m2 = 0.0f;
            #pragma unroll
            for (int k = 0; k < VecsPerLane; ++k) {
                if (lane_in_row + k * LanesPerRow < nvec) {
                    const float d0 = loaded[k].x - local_mean;
                    const float d1 = loaded[k].y - local_mean;
                    const float d2 = loaded[k].z - local_mean;
                    const float d3 = loaded[k].w - local_mean;
                    local_m2 = fmaf(d0, d0, local_m2);
                    local_m2 = fmaf(d1, d1, local_m2);
                    local_m2 = fmaf(d2, d2, local_m2);
                    local_m2 = fmaf(d3, d3, local_m2);
                }
            }
            if (isfinite(ref) && isfinite(local_mean) && isfinite(local_m2)) {
                value = {local_mean, local_m2, count, static_cast<float>(count)};
            } else {
                #pragma unroll
                for (int k = 0; k < VecsPerLane; ++k) {
                    if (lane_in_row + k * LanesPerRow < nvec) {
                        value = ops.reduce(value, loaded[k].x, 0);
                        value = ops.reduce(value, loaded[k].y, 0);
                        value = ops.reduce(value, loaded[k].z, 0);
                        value = ops.reduce(value, loaded[k].w, 0);
                    }
                }
            }
        }
    }

    #pragma unroll
    for (int offset = LanesPerRow / 2; offset > 0; offset >>= 1) {
        const FloatMoment other =
            reduction::reduce_warp_shuffle_down(value, TP_WARP_MASK, offset);
        if constexpr (FullTile) {
            value = combine_equal_count(value, other);
        } else {
            value = ops.combine(value, other);
        }
    }
    if (lane_in_row == 0 && row < rows) {
        moment[row] = ops.project(value);
        if (mean != nullptr) mean[row] = ops.project_second(value);
    }
}

Tensor welford_rows_float(
        const Tensor& input, const ReductionSpec& spec, const RowMomentPlan& plan,
        bool keepdim, int64_t correction, bool take_sqrt, Tensor* mean = nullptr) {
    Tensor moment = Tensor::empty(reduction_output_shape(input, spec, keepdim),
                                  DType::Float32, input.device());
    if (mean != nullptr) {
        *mean = Tensor::empty(reduction_output_shape(input, spec, keepdim),
                              DType::Float32, input.device());
    }
    const int slice = static_cast<int>(plan.slice);
    const float* in_ptr = input.data_ptr<float>();
    float* moment_ptr = moment.data_ptr<float>();
    float* mean_ptr = mean == nullptr ? nullptr : mean->data_ptr<float>();
    const FloatMomentOps ops{static_cast<float>(correction), take_sqrt};
    const auto stream = getCurrentCUDAStream().stream();
    const unsigned grid = static_cast<unsigned>(plan.rows);
    const bool subwarp_ok =
        slice >= 16 && slice < 512 && (slice % 4 == 0) &&
        (reinterpret_cast<uintptr_t>(in_ptr) % alignof(float4) == 0);
    if (subwarp_ok) {
        if (slice == 32) {
            const unsigned g = static_cast<unsigned>((plan.rows + 31) / 32);
            welford_rows_float_subwarp_vec4_kernel<8, 1, true><<<g, 256, 0, stream>>>(
                in_ptr, plan.rows, slice, ops, moment_ptr, mean_ptr);
        } else if (slice == 64) {
            const unsigned g = static_cast<unsigned>((plan.rows + 15) / 16);
            welford_rows_float_subwarp_vec4_kernel<16, 1, true><<<g, 256, 0, stream>>>(
                in_ptr, plan.rows, slice, ops, moment_ptr, mean_ptr);
        } else if (slice == 128) {
            const unsigned g = static_cast<unsigned>((plan.rows + 7) / 8);
            welford_rows_float_subwarp_vec4_kernel<32, 1, true><<<g, 256, 0, stream>>>(
                in_ptr, plan.rows, slice, ops, moment_ptr, mean_ptr);
        } else if (slice == 256) {
            const unsigned g = static_cast<unsigned>((plan.rows + 7) / 8);
            welford_rows_float_subwarp_vec4_kernel<32, 2, true><<<g, 256, 0, stream>>>(
                in_ptr, plan.rows, slice, ops, moment_ptr, mean_ptr);
        } else {
            const unsigned g = static_cast<unsigned>((plan.rows + 7) / 8);
            welford_rows_float_subwarp_vec4_kernel<32, 4, false><<<g, 256, 0, stream>>>(
                in_ptr, plan.rows, slice, ops, moment_ptr, mean_ptr);
        }
        checkCuda(cudaGetLastError(), "CUDA moment row reduction launch");
        return moment;
    }
    const bool vec4_ok =
        slice >= 512 && slice <= 8192 && (slice % 4 == 0) &&
        (reinterpret_cast<uintptr_t>(in_ptr) % alignof(float4) == 0);
    if (vec4_ok) {
        if (slice == 4096) {
            welford_rows_float_vec4_kernel<256, 4, true><<<grid, 256, 0, stream>>>(
                in_ptr, slice, ops, moment_ptr, mean_ptr);
        } else if (slice == 2048) {
            welford_rows_float_vec4_kernel<128, 4, true><<<grid, 128, 0, stream>>>(
                in_ptr, slice, ops, moment_ptr, mean_ptr);
        } else if (slice == 1024) {
            welford_rows_float_vec4_kernel<128, 2, true><<<grid, 128, 0, stream>>>(
                in_ptr, slice, ops, moment_ptr, mean_ptr);
        } else if (slice == 8192) {
            welford_rows_float_vec4_kernel<256, 8, true><<<grid, 256, 0, stream>>>(
                in_ptr, slice, ops, moment_ptr, mean_ptr);
        } else if (slice <= 1024) {
            welford_rows_float_vec4_kernel<128, 2, false><<<grid, 128, 0, stream>>>(
                in_ptr, slice, ops, moment_ptr, mean_ptr);
        } else if (slice <= 4096) {
            welford_rows_float_vec4_kernel<256, 4, false><<<grid, 256, 0, stream>>>(
                in_ptr, slice, ops, moment_ptr, mean_ptr);
        } else {
            welford_rows_float_vec4_kernel<256, 8, false><<<grid, 256, 0, stream>>>(
                in_ptr, slice, ops, moment_ptr, mean_ptr);
        }
        checkCuda(cudaGetLastError(), "CUDA moment row reduction launch");
        return moment;
    }
    const int threads = std::clamp(
        reduction::reduction_last_pow2(slice / 2),
        reduction::kWarpSize, reduction::kMaxReduceThreads);
    welford_rows_float_kernel<<<grid, threads, 0, stream>>>(
        in_ptr, slice, ops, moment_ptr, mean_ptr);
    checkCuda(cudaGetLastError(), "CUDA moment row reduction launch");
    return moment;
}

__global__ void var_two_pass_kernel(int64_t n, double divisor,
                                    const float* __restrict__ mean_ptr,
                                    const float* __restrict__ input,
                                    float* __restrict__ accumulator) {
    const double mean = mean_ptr[0];
    double value = 0.0;
    for (int64_t i = static_cast<int64_t>(blockIdx.x) * blockDim.x +
                     threadIdx.x;
         i < n; i += static_cast<int64_t>(gridDim.x) * blockDim.x) {
        const double d = static_cast<double>(input[i]) - mean;
        value += d * d;
    }
    const int lane = threadIdx.x & 31;
    const int warp = threadIdx.x >> 5;
    for (int offset = 16; offset > 0; offset >>= 1) {
        value += __shfl_down_sync(0xffffffffffffffffull, value, offset);
    }
    __shared__ double warp_values[32];
    if (lane == 0) warp_values[warp] = value;
    __syncthreads();
    if (warp == 0) {
        const int warp_count = (blockDim.x + 31) / 32;
        value = lane < warp_count ? warp_values[lane] : 0.0;
        for (int offset = 16; offset > 0; offset >>= 1) {
            value += __shfl_down_sync(0xffffffffffffffffull, value, offset);
        }
        if (lane == 0) {
            atomicAdd(accumulator, static_cast<float>(value / divisor));
        }
    }
}

Tensor var_two_pass_from_mean(const Tensor& self, Tensor& mean_t,
                              int64_t correction) {
    Tensor out = Tensor::empty({}, DType::Float32, self.device());
    out.zero_();
    const int64_t n = self.numel();
    const int threads = 64;
    const int64_t blocks =
        std::min<int64_t>((n + threads * 4 - 1) / (threads * 4), 256);
    var_two_pass_kernel<<<static_cast<unsigned>(blocks), threads, 0,
                           getCurrentCUDAStream().stream()>>>(
        n, static_cast<double>(n) - static_cast<double>(correction), mean_t.data_ptr<float>(),
        self.data_ptr<float>(), out.data_ptr<float>());
    return out;
}

Tensor var_two_pass(const Tensor& self, int64_t correction) {
    Tensor mean_t = mean_dim_kernel(self, {}, false, DType::Float32);
    return var_two_pass_from_mean(self, mean_t, correction);
}

bool can_use_two_pass_variance(
        const Tensor& self, const std::vector<int64_t>& dim, int64_t correction, bool keepdim) {
    return dim.empty() && !keepdim && self.dtype() == DType::Float32 &&
           self.is_contiguous() && self.numel() > std::max<int64_t>(0, correction);
}

} // namespace

Tensor welford_kernel_float32(
        const Tensor& self, const std::vector<int64_t>& dim, bool keepdim,
        int64_t correction, bool take_sqrt) {
    const ReductionSpec spec = make_reduction_spec(self, dim);
    if (use_single_block_moments(self, spec)) {
        return welford_full_float(self, spec, keepdim, correction, take_sqrt);
    }
    RowMomentPlan rows;
    if (plan_row_moments(self, spec, rows)) {
        return welford_rows_float(self, spec, rows, keepdim, correction, take_sqrt);
    }
    if (can_use_two_pass_variance(self, dim, correction, keepdim)) {
        Tensor var = var_two_pass(self, correction);
        return take_sqrt ? var.sqrt() : var;
    }
    return welford_dispatch<float>(self, spec, keepdim, correction, take_sqrt);
}

std::tuple<Tensor, Tensor> welford_var_mean_kernel_float32(
        const Tensor& self, const std::vector<int64_t>& dim, bool keepdim,
        int64_t correction, bool take_sqrt) {
    const ReductionSpec spec = make_reduction_spec(self, dim);
    if (use_single_block_moments(self, spec)) {
        Tensor mean;
        Tensor moment = welford_full_float(self, spec, keepdim, correction, take_sqrt, &mean);
        return {moment, mean};
    }
    RowMomentPlan rows;
    if (plan_row_moments(self, spec, rows)) {
        Tensor mean;
        Tensor moment = welford_rows_float(self, spec, rows, keepdim, correction, take_sqrt, &mean);
        return {moment, mean};
    }
    if (!take_sqrt && can_use_two_pass_variance(self, dim, correction, keepdim)) {
        Tensor mean_t = mean_dim_kernel(self, {}, false, DType::Float32);
        Tensor var = var_two_pass_from_mean(self, mean_t, correction);
        return {var, mean_t};
    }
    return welford_var_mean_dispatch<float>(self, spec, keepdim, correction, take_sqrt);
}

} // namespace cuda
} // namespace tensorplay
