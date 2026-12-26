#include "Tensor.h"
#include "Dispatcher.h"
#include "CUDARuntime.h"
#include "Exception.h"
#include "Half.h"
#include "BFloat16.h"

#include <cuda_runtime.h>

#include <cstdint>
#include <optional>
#include <string>
#include <tuple>
#include <type_traits>
#include <vector>

namespace tensorplay {
namespace cuda {

Tensor batch_norm_cuda(
    const Tensor& input,
    const std::optional<Tensor>& weight_opt,
    const std::optional<Tensor>& bias_opt,
    const std::optional<Tensor>& running_mean_opt,
    const std::optional<Tensor>& running_var_opt,
    bool training,
    double momentum,
    double eps);

std::tuple<Tensor, Tensor, Tensor> batch_norm_backward_cuda(
    const Tensor& grad_output,
    const Tensor& input,
    const std::optional<Tensor>& weight_opt,
    const std::optional<Tensor>& running_mean_opt,
    const std::optional<Tensor>& running_var_opt,
    bool training,
    double eps);

Tensor group_norm_cuda(
    const Tensor& input, int64_t num_groups,
    const std::optional<Tensor>& weight_opt,
    const std::optional<Tensor>& bias_opt, double eps);

std::tuple<Tensor, Tensor, Tensor> group_norm_backward_cuda(
    const Tensor& grad_output,
    const Tensor& input,
    int64_t num_groups,
    const std::optional<Tensor>& weight_opt,
    const std::optional<Tensor>& bias_opt,
    double eps);

namespace {

constexpr int kInstanceThreads = 256;

void check_instance_norm_cuda_status(cudaError_t error, const char* operation) {
    if (error != cudaSuccess) {
        TP_THROW(RuntimeError, std::string(operation) + ": " +
                                   cudaGetErrorString(error));
    }
}

void check_instance_norm_cuda_launch(const char* operation) {
    check_instance_norm_cuda_status(cudaGetLastError(), operation);
}

template <typename ACC>
__device__ inline ACC instance_block_reduce(ACC v, ACC* smem) {
#if defined(USE_ROCM)
    constexpr unsigned long long kWarpMask = 0xffffffffffffffffull;
#else
    constexpr unsigned kWarpMask = 0xffffffffu;
#endif
    const int lane = static_cast<int>(threadIdx.x) & 31;
    const int wid = static_cast<int>(threadIdx.x) >> 5;
#pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1) {
        v += __shfl_down_sync(kWarpMask, v, offset);
    }
    if (lane == 0) {
        smem[wid] = v;
    }
    __syncthreads();
    const int nw = static_cast<int>(blockDim.x >> 5);
    v = lane < nw ? smem[lane] : ACC(0);
#pragma unroll
    for (int offset = 4; offset > 0; offset >>= 1) {
        v += __shfl_down_sync(kWarpMask, v, offset);
    }
    if (threadIdx.x == 0) {
        smem[0] = v;
    }
    __syncthreads();
    const ACC out = smem[0];
    __syncthreads();
    return out;
}

// Two-pass centered moments in ACC precision so variance is non-negative and
// immune to catastrophic cancellation on Float16/BFloat16 inputs with large
// offsets.
template <typename T, typename ACC>
__global__ void instance_moments_impl(int64_t spatial,
                                      const T* __restrict__ input,
                                      ACC* __restrict__ mean_out,
                                      ACC* __restrict__ var_out) {
    __shared__ ACC smem[kInstanceThreads / 32];
    const int64_t row = blockIdx.x;
    const T* x = input + row * spatial;
    ACC sum = ACC(0);
    for (int64_t i = threadIdx.x; i < spatial; i += blockDim.x) {
        sum += static_cast<ACC>(x[i]);
    }
    const ACC mean = instance_block_reduce(sum, smem) / static_cast<ACC>(spatial);
    ACC sq_diff = ACC(0);
    for (int64_t i = threadIdx.x; i < spatial; i += blockDim.x) {
        const ACC diff = static_cast<ACC>(x[i]) - mean;
        sq_diff += diff * diff;
    }
    const ACC var = instance_block_reduce(sq_diff, smem) / static_cast<ACC>(spatial);
    if (threadIdx.x == 0) {
        mean_out[row] = mean;
        var_out[row] = var;
    }
}

template <typename ACC, typename StatT>
__global__ void instance_running_stats_impl(
    int64_t N, int64_t C, int64_t spatial, double momentum,
    const ACC* __restrict__ mean, const ACC* __restrict__ var,
    StatT* __restrict__ running_mean, StatT* __restrict__ running_var) {
    const int64_t c = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (c >= C) return;
    const ACC m = static_cast<ACC>(momentum);
    ACC batch_mean = ACC(0);
    ACC batch_var = ACC(0);
    for (int64_t n = 0; n < N; ++n) {
        batch_mean += mean[n * C + c];
        batch_var += var[n * C + c];
    }
    batch_mean /= static_cast<ACC>(N);
    batch_var /= static_cast<ACC>(N);
    if (spatial > 1) {
        batch_var = batch_var * static_cast<ACC>(spatial) /
                    static_cast<ACC>(spatial - 1);
    }
    const ACC prev_mean = static_cast<ACC>(running_mean[c]);
    const ACC prev_var = static_cast<ACC>(running_var[c]);
    running_mean[c] = static_cast<StatT>((ACC(1) - m) * prev_mean + m * batch_mean);
    running_var[c] = static_cast<StatT>((ACC(1) - m) * prev_var + m * batch_var);
}

template <typename ACC>
void launch_instance_running_stats_update(
    int64_t N, int64_t C, int64_t spatial, double momentum,
    const ACC* mean, const ACC* var,
    const Tensor& running_mean_orig, const Tensor& running_var_orig,
    cudaStream_t stream) {
    TP_CHECK(running_mean_orig.numel() == C && running_var_orig.numel() == C,
             "instance_norm: running_mean and running_var must match channel count");
    TP_CHECK(running_mean_orig.dtype() == running_var_orig.dtype(),
             "instance_norm: running_mean and running_var must have the same dtype");
    const bool rm_contig = running_mean_orig.is_contiguous();
    const bool rv_contig = running_var_orig.is_contiguous();
    Tensor rm_work = rm_contig ? running_mean_orig : running_mean_orig.contiguous();
    Tensor rv_work = rv_contig ? running_var_orig : running_var_orig.contiguous();
    const dim3 grid((C + 255) / 256);
    switch (rm_work.dtype()) {
        case DType::Float16:
            instance_running_stats_impl<ACC, Half><<<grid, 256, 0, stream>>>(
                N, C, spatial, momentum, mean, var,
                rm_work.data_ptr<Half>(), rv_work.data_ptr<Half>());
            break;
        case DType::BFloat16:
            instance_running_stats_impl<ACC, BFloat16><<<grid, 256, 0, stream>>>(
                N, C, spatial, momentum, mean, var,
                rm_work.data_ptr<BFloat16>(), rv_work.data_ptr<BFloat16>());
            break;
        case DType::Float32:
            instance_running_stats_impl<ACC, float><<<grid, 256, 0, stream>>>(
                N, C, spatial, momentum, mean, var,
                rm_work.data_ptr<float>(), rv_work.data_ptr<float>());
            break;
        case DType::Float64:
            instance_running_stats_impl<ACC, double><<<grid, 256, 0, stream>>>(
                N, C, spatial, momentum, mean, var,
                rm_work.data_ptr<double>(), rv_work.data_ptr<double>());
            break;
        default:
            TP_THROW(NotImplementedError,
                     "instance_norm running stats support Float16, BFloat16, Float32, and Float64");
    }
    check_instance_norm_cuda_launch("instance_norm running statistics");
    if (!rm_contig) {
        const_cast<Tensor&>(running_mean_orig).copy_(rm_work);
    }
    if (!rv_contig) {
        const_cast<Tensor&>(running_var_orig).copy_(rv_work);
    }
}

template <typename T, typename ACC>
void update_instance_running_stats(
    const Tensor& x, int64_t N, int64_t C, int64_t spatial, double momentum,
    const Tensor& running_mean, const Tensor& running_var,
    cudaStream_t stream) {
    const DType acc_dtype =
        std::is_same_v<ACC, double> ? DType::Float64 : DType::Float32;
    Tensor stats = Tensor::empty({N * C * 2}, acc_dtype, x.device());
    ACC* mean = stats.data_ptr<ACC>();
    ACC* var = mean + N * C;
    instance_moments_impl<T, ACC><<<N * C, kInstanceThreads, 0, stream>>>(
        spatial, x.data_ptr<T>(), mean, var);
    check_instance_norm_cuda_launch("instance_norm moments");
    launch_instance_running_stats_update<ACC>(
        N, C, spatial, momentum, mean, var, running_mean, running_var, stream);
}

}  // namespace

Tensor instance_norm_cuda(
    const Tensor& input,
    const std::optional<Tensor>& weight_opt,
    const std::optional<Tensor>& bias_opt,
    const std::optional<Tensor>& running_mean_opt,
    const std::optional<Tensor>& running_var_opt,
    bool use_input_stats, double momentum, double eps) {
    TP_CHECK(input.dim() >= 2,
             "instance_norm expects an input with at least 2 dimensions");
    if (!use_input_stats) {
        return batch_norm_cuda(input, weight_opt, bias_opt, running_mean_opt,
                               running_var_opt, false, momentum, eps);
    }

    const int64_t C = input.size(1);
    Tensor x = input.contiguous();
    Tensor out = group_norm_cuda(x, C, weight_opt, bias_opt, eps);
    if (out.dtype() != x.dtype()) {
        out = out.to(x.dtype());
    }

    if (running_mean_opt.has_value() && running_mean_opt->defined() &&
        running_var_opt.has_value() && running_var_opt->defined()) {
        const int64_t N = x.size(0);
        if (N > 0 && C > 0) {
            const int64_t spatial = x.numel() / (N * C);
            if (spatial > 0) {
                const auto stream = getCurrentCUDAStream().stream();
                switch (x.dtype()) {
                    case DType::Float16:
                        update_instance_running_stats<Half, float>(
                            x, N, C, spatial, momentum,
                            *running_mean_opt, *running_var_opt, stream);
                        break;
                    case DType::BFloat16:
                        update_instance_running_stats<BFloat16, float>(
                            x, N, C, spatial, momentum,
                            *running_mean_opt, *running_var_opt, stream);
                        break;
                    case DType::Float32:
                        update_instance_running_stats<float, float>(
                            x, N, C, spatial, momentum,
                            *running_mean_opt, *running_var_opt, stream);
                        break;
                    case DType::Float64:
                        update_instance_running_stats<double, double>(
                            x, N, C, spatial, momentum,
                            *running_mean_opt, *running_var_opt, stream);
                        break;
                    default:
                        TP_THROW(NotImplementedError,
                                 "instance_norm CUDA supports Float16, BFloat16, Float32, and Float64");
                }
            }
        }
    }
    return out;
}

std::tuple<Tensor, Tensor, Tensor> instance_norm_backward_cuda(
    const Tensor& grad_output,
    const Tensor& input,
    const std::optional<Tensor>& weight_opt,
    const std::optional<Tensor>& bias_opt,
    const std::optional<Tensor>& running_mean_opt,
    const std::optional<Tensor>& running_var_opt,
    bool use_input_stats, double eps) {
    TP_CHECK(input.dim() >= 2,
             "instance_norm_backward expects an input with at least 2 dimensions");
    if (use_input_stats) {
        const int64_t C = input.size(1);
        const bool is_half_input =
            input.dtype() == DType::Float16 || input.dtype() == DType::BFloat16;
        const bool has_weight = weight_opt.has_value() && weight_opt->defined();
        const bool has_bias = bias_opt.has_value() && bias_opt->defined();
        const bool weight_fp32 = has_weight && weight_opt->dtype() == DType::Float32;
        const bool bias_fp32 = has_bias && bias_opt->dtype() == DType::Float32;
        if (is_half_input && (weight_fp32 || bias_fp32)) {
            Tensor grad_f32 = grad_output.dtype() == DType::Float32
                ? grad_output : grad_output.to(DType::Float32);
            std::optional<Tensor> w_f32;
            if (has_weight) {
                w_f32 = weight_fp32 ? *weight_opt : weight_opt->to(DType::Float32);
            }
            std::optional<Tensor> b_f32;
            if (has_bias) {
                b_f32 = bias_fp32 ? *bias_opt : bias_opt->to(DType::Float32);
            }
            auto result = group_norm_backward_cuda(
                grad_f32, input, C, w_f32, b_f32, eps);
            Tensor grad_w = std::get<1>(result);
            Tensor grad_b = std::get<2>(result);
            if (has_weight && grad_w.defined() && grad_w.dtype() != weight_opt->dtype()) {
                grad_w = grad_w.to(weight_opt->dtype());
            }
            if (has_bias && grad_b.defined() && grad_b.dtype() != bias_opt->dtype()) {
                grad_b = grad_b.to(bias_opt->dtype());
            }
            return {std::get<0>(result), grad_w, grad_b};
        }
        return group_norm_backward_cuda(grad_output, input, C, weight_opt,
                                        bias_opt, eps);
    }
    Tensor dy = grad_output.dtype() == input.dtype()
        ? grad_output : grad_output.to(input.dtype());
    return batch_norm_backward_cuda(dy, input, weight_opt,
                                    running_mean_opt, running_var_opt, false,
                                    eps);
}

TENSORPLAY_LIBRARY_IMPL(CUDA, InstanceNormKernels) {
    m.impl("instance_norm", instance_norm_cuda);
    m.impl("instance_norm_backward", instance_norm_backward_cuda);
}

}
}
