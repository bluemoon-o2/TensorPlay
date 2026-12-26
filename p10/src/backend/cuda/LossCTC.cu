// Native CUDA connectionist-temporal-classification implementation. The
// alpha/beta recurrences use log-space arithmetic. Generated schemas store
// padded targets as a (batch, max_target_length) int64 tensor, so this path
// keeps that layout while using state-parallel kernels.

#include "Tensor.h"
#include "Dispatcher.h"
#include "Exception.h"
#include "CUDARuntime.h"
#include "Half.h"
#include "BFloat16.h"
#include "../composite/AttentionComposite.h"

#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <limits>
#include <string>
#include <tuple>
#include <type_traits>
#include <vector>

namespace tensorplay {
namespace cuda {
namespace {

template <typename acc_t>
__device__ inline acc_t ctc_exp(acc_t x) {
    if constexpr (std::is_same_v<acc_t, float>) {
        return expf(x);
    } else {
        return ::exp(x);
    }
}

template <typename acc_t>
__device__ inline acc_t ctc_log(acc_t x) {
    if constexpr (std::is_same_v<acc_t, float>) {
        return logf(x);
    } else {
        return ::log(x);
    }
}

template <typename target_t>
__device__ inline int64_t get_target_prime(const target_t* targets,
                                           int64_t batch_offset,
                                           int64_t target_stride,
                                           int64_t index, int64_t blank) {
    return (index & 1) == 0
        ? blank : targets[batch_offset + (index / 2) * target_stride];
}

template <typename scalar_t, typename acc_t, typename target_t>
__global__ void ctc_loss_log_alpha_gpu_kernel(
        acc_t* __restrict__ log_alpha,
        const scalar_t* __restrict__ log_probs,
        const int64_t* __restrict__ input_lengths,
        const target_t* __restrict__ targets,
        const int64_t* __restrict__ target_offsets,
        const int64_t* __restrict__ target_lengths,
        scalar_t* __restrict__ neg_log_likelihood,
        acc_t* __restrict__ neg_log_likelihood_acc,
        int64_t max_input_length, int64_t num_labels,
        int64_t target_stride,
        int64_t max_target_length,
        int64_t batch_size, int64_t blank) {
    constexpr acc_t neginf = -std::numeric_limits<acc_t>::infinity();

    const int64_t b = static_cast<int64_t>(threadIdx.y) +
                      static_cast<int64_t>(blockIdx.y) * blockDim.y;
    const bool valid_batch = b < batch_size;
    const int64_t input_length = valid_batch ? input_lengths[b] : 0;
    const int64_t target_length = valid_batch ? target_lengths[b] : 0;
    const int64_t states = 2 * max_target_length + 1;
    const int64_t state_stride = states;
    const int64_t batch_alpha_offset = b * max_input_length * state_stride;

    // Every thread in the block must reach every barrier.  Invalid y-lanes
    // in the last batch block therefore execute the same recurrence with an
    // empty sequence instead of returning early.
    for (int64_t block_s = 0; block_s < states; block_s += blockDim.x) {
        const int64_t s = block_s + threadIdx.x;
        acc_t value = neginf;
        if (valid_batch && input_length > 0 && s == 0) {
            value = static_cast<acc_t>(log_probs[b * num_labels + blank]);
        } else if (valid_batch && input_length > 0 && s == 1 && target_length > 0) {
            const int64_t target = get_target_prime(
                    targets, target_offsets[b], target_stride, 1, blank);
            value = static_cast<acc_t>(log_probs[b * num_labels + target]);
        }
        if (valid_batch && s < states) {
            log_alpha[batch_alpha_offset + s] = value;
        }
        __syncthreads();
    }

    for (int64_t block_s = 0; block_s < states; block_s += blockDim.x) {
        const int64_t s = block_s + threadIdx.x;
        int64_t current_char = blank;
        bool have_three = false;
        if (valid_batch && target_length > 0 && s < 2 * target_length + 1) {
            current_char = get_target_prime(
                    targets, target_offsets[b], target_stride, s, blank);
            have_three = s > 1 &&
                get_target_prime(targets, target_offsets[b], target_stride,
                                 s - 2, blank) != current_char;
        }

        for (int64_t t = 1; t < max_input_length; ++t) {
            __syncthreads();
            if (valid_batch && input_length > t && s < 2 * target_length + 1) {
                const acc_t la1 = log_alpha[
                    batch_alpha_offset + (t - 1) * state_stride + s];
                acc_t lamax = la1;
                acc_t la2 = neginf;
                acc_t la3 = neginf;
                if (s > 0) {
                    la2 = log_alpha[
                        batch_alpha_offset + (t - 1) * state_stride + s - 1];
                    if (la2 > lamax) lamax = la2;
                }
                if (have_three) {
                    la3 = log_alpha[
                        batch_alpha_offset + (t - 1) * state_stride + s - 2];
                    if (la3 > lamax) lamax = la3;
                }
                if (lamax == neginf) lamax = static_cast<acc_t>(0);
                const acc_t sum = ctc_exp(la1 - lamax) +
                                  ctc_exp(la2 - lamax) +
                                  ctc_exp(la3 - lamax);
                log_alpha[batch_alpha_offset + t * state_stride + s] =
                    ctc_log(sum) + lamax +
                    static_cast<acc_t>(
                        log_probs[(t * batch_size + b) * num_labels + current_char]);
            } else if (valid_batch && s < states) {
                log_alpha[batch_alpha_offset + t * state_stride + s] = neginf;
            }
        }
        __syncthreads();
    }

    if (valid_batch && threadIdx.x == 0) {
        acc_t nll_val;
        if (input_length == 0) {
            nll_val = target_length == 0 ? static_cast<acc_t>(0) : -neginf;
        } else {
            const int64_t last = input_length - 1;
            const acc_t l1 = log_alpha[
                batch_alpha_offset + last * state_stride + 2 * target_length];
            const acc_t l2 = target_length > 0
                ? log_alpha[batch_alpha_offset + last * state_stride +
                            2 * target_length - 1]
                : neginf;
            acc_t m = l1 > l2 ? l1 : l2;
            if (m == neginf) m = static_cast<acc_t>(0);
            const acc_t log_likelihood =
                ctc_log(ctc_exp(l1 - m) + ctc_exp(l2 - m)) + m;
            nll_val = -log_likelihood;
        }
        if (neg_log_likelihood != nullptr) {
            neg_log_likelihood[b] = static_cast<scalar_t>(nll_val);
        }
        if (neg_log_likelihood_acc != nullptr) {
            neg_log_likelihood_acc[b] = nll_val;
        }
    }
}

template <typename scalar_t, typename acc_t, typename target_t>
__global__ void ctc_loss_backward_log_beta_gpu_kernel(
        acc_t* __restrict__ log_beta,
        const scalar_t* __restrict__ log_probs,
        const int64_t* __restrict__ input_lengths,
        const target_t* __restrict__ targets,
        const int64_t* __restrict__ target_offsets,
        const int64_t* __restrict__ target_lengths,
        int64_t max_input_length, int64_t num_labels,
        int64_t target_stride,
        int64_t max_target_length,
        int64_t batch_size, int64_t blank) {
    constexpr acc_t neginf = -std::numeric_limits<acc_t>::infinity();

    const int64_t b = static_cast<int64_t>(threadIdx.y) +
                      static_cast<int64_t>(blockIdx.y) * blockDim.y;
    const bool valid_batch = b < batch_size;
    const int64_t input_length = valid_batch ? input_lengths[b] : 0;
    const int64_t target_length = valid_batch ? target_lengths[b] : 0;
    const int64_t states = 2 * max_target_length + 1;
    const int64_t batch_beta_offset = b * max_input_length * states;
    const int64_t last_block = states - 1 - (states - 1) % blockDim.x;
    for (int64_t block_s = last_block; block_s >= 0; block_s -= blockDim.x) {
        const int64_t s = block_s + threadIdx.x;
        acc_t value = neginf;
        if (valid_batch && input_length > 0 && s == 2 * target_length) {
            value = static_cast<acc_t>(
                log_probs[((input_length - 1) * batch_size + b) * num_labels + blank]);
        } else if (valid_batch && input_length > 0 &&
                   s == 2 * target_length - 1) {
            const int64_t target = get_target_prime(
                targets, target_offsets[b], target_stride, s, blank);
            value = static_cast<acc_t>(
                log_probs[((input_length - 1) * batch_size + b) * num_labels + target]);
        }
        if (valid_batch && s < states) {
            log_beta[batch_beta_offset +
                     (input_length > 0 ? input_length - 1 : 0) * states + s] = value;
        }
        __syncthreads();

        int64_t current_char = blank;
        bool have_three = false;
        if (valid_batch && target_length > 0 && s < 2 * target_length + 1) {
            current_char = get_target_prime(
                targets, target_offsets[b], target_stride, s, blank);
            have_three = s < 2 * target_length - 1 &&
                get_target_prime(targets, target_offsets[b], target_stride,
                                 s + 2, blank) !=
                current_char;
        }

        for (int64_t t = max_input_length - 2; t >= 0; --t) {
            __syncthreads();
            if (valid_batch && t < input_length - 1 &&
                s < 2 * target_length + 1) {
                const acc_t lb1 = log_beta[
                    batch_beta_offset + (t + 1) * states + s];
                acc_t lbmax = lb1;
                acc_t lb2 = neginf;
                acc_t lb3 = neginf;
                if (s < 2 * target_length) {
                    lb2 = log_beta[
                        batch_beta_offset + (t + 1) * states + s + 1];
                    if (lb2 > lbmax) lbmax = lb2;
                }
                if (have_three) {
                    lb3 = log_beta[
                        batch_beta_offset + (t + 1) * states + s + 2];
                    if (lb3 > lbmax) lbmax = lb3;
                }
                if (lbmax == neginf) lbmax = static_cast<acc_t>(0);
                log_beta[batch_beta_offset + t * states + s] =
                    ctc_log(ctc_exp(lb1 - lbmax) +
                            ctc_exp(lb2 - lbmax) +
                            ctc_exp(lb3 - lbmax)) + lbmax +
                    static_cast<acc_t>(
                        log_probs[(t * batch_size + b) * num_labels + current_char]);
            } else if (valid_batch && s < states &&
                       (s >= 2 * target_length + 1 || t >= input_length)) {
                log_beta[batch_beta_offset + t * states + s] = neginf;
            }
        }
        __syncthreads();
    }
}

template <typename scalar_t, typename acc_t, typename target_t>
__global__ void ctc_loss_backward_collect_gpu_kernel(
        scalar_t* gradient_out,
        acc_t* grad_workspace,
        const scalar_t* __restrict__ grad_out,
        int64_t grad_stride,
        const acc_t* __restrict__ log_alpha,
        const acc_t* __restrict__ log_beta,
        const scalar_t* __restrict__ log_probs,
        const int64_t* __restrict__ input_lengths,
        const target_t* __restrict__ targets,
        const int64_t* __restrict__ target_offsets,
        const int64_t* __restrict__ target_lengths,
        const acc_t* __restrict__ neg_log_likelihood_acc,
        const scalar_t* __restrict__ neg_log_likelihood_orig,
        int64_t max_input_length, int64_t batch_size, int64_t num_labels,
        int64_t target_stride,
        int64_t max_target_length, int64_t blank,
        bool zero_infinity) {
    constexpr acc_t neginf = -std::numeric_limits<acc_t>::infinity();
    constexpr acc_t posinf = std::numeric_limits<acc_t>::infinity();
    const int64_t t = static_cast<int64_t>(threadIdx.x) +
                      static_cast<int64_t>(blockIdx.x) * blockDim.x;
    const int64_t b = static_cast<int64_t>(threadIdx.y) +
                      static_cast<int64_t>(blockIdx.y) * blockDim.y;
    if (t >= max_input_length || b >= batch_size) return;

    const int64_t input_length = input_lengths[b];
    const int64_t target_length = target_lengths[b];
    const int64_t states = 2 * max_target_length + 1;
    const int64_t lp_offset = (t * batch_size + b) * num_labels;
    const int64_t alpha_offset = (b * max_input_length + t) * states;
    const int64_t beta_offset = alpha_offset;
    const int64_t grad_offset = lp_offset;
    // Collect log(alpha * beta) in accumulation precision for all augmented
    // states sharing a label. One thread owns one (batch, timestep) row, so
    // the label collection is deterministic and needs no atomic adds.
    for (int64_t s = 0; s < 2 * target_length + 1; ++s) {
        const int64_t label = get_target_prime(
            targets, target_offsets[b], target_stride, s, blank);
        const acc_t log_alpha_beta =
            log_alpha[alpha_offset + s] + log_beta[beta_offset + s];
        acc_t& collected = grad_workspace[grad_offset + label];
        if (collected == neginf) {
            collected = log_alpha_beta;
        } else {
            const acc_t m = collected > log_alpha_beta
                ? collected : log_alpha_beta;
            collected = ctc_log(ctc_exp(collected - m) +
                                ctc_exp(log_alpha_beta - m)) + m;
        }
    }

    const acc_t nll = neg_log_likelihood_acc[b];
    const bool nll_is_inf =
        (nll == posinf) ||
        (neg_log_likelihood_orig != nullptr &&
         static_cast<acc_t>(neg_log_likelihood_orig[b]) == posinf);
    const acc_t grad_scale = static_cast<acc_t>(grad_out[b * grad_stride]);
    for (int64_t c = 0; c < num_labels; ++c) {
        const acc_t collected = grad_workspace[grad_offset + c];
        if (t < input_length && (!zero_infinity || !nll_is_inf)) {
            const acc_t lp = static_cast<acc_t>(log_probs[lp_offset + c]);
            const acc_t res = (ctc_exp(lp) -
                               ctc_exp(collected + nll - lp)) * grad_scale;
            gradient_out[grad_offset + c] = static_cast<scalar_t>(res);
        } else {
            gradient_out[grad_offset + c] = static_cast<scalar_t>(0);
        }
    }
}

struct CtcPrepared {
    Tensor log_probs;
    Tensor targets;
    Tensor target_offsets;
    Tensor input_lengths;
    Tensor target_lengths;
    std::vector<int64_t> input_lengths_host;
    std::vector<int64_t> target_lengths_host;
    int64_t max_target_length = 0;
};

int64_t ctc_target_stride(const CtcPrepared& prepared) {
    return prepared.targets.dim() == 1
        ? prepared.targets.stride(0) : prepared.targets.stride(1);
}

std::vector<int64_t> read_lengths(const Tensor& lengths, int64_t batch_size,
                                  const char* name) {
    if (!lengths.defined() || lengths.numel() != batch_size) {
        TP_THROW(ValueError, name, " must have one value per batch item");
    }
    Tensor host = lengths.to(Device(DeviceType::CPU), DType::Int64).contiguous();
    const auto* data = host.data_ptr<int64_t>();
    return std::vector<int64_t>(data, data + host.numel());
}

CtcPrepared prepare_ctc(const Tensor& log_probs, const Tensor& targets,
                        const Tensor& input_lengths, const Tensor& target_lengths,
                        int64_t blank) {
    if (log_probs.dim() != 3) {
        TP_THROW(ValueError, "_ctc_loss: log_probs must be 3-dimensional");
    }
    if (log_probs.numel() == 0) {
        TP_THROW(ValueError, "_ctc_loss: log_probs tensor must not be empty");
    }
    if (targets.dim() != 1 && targets.dim() != 2) {
        TP_THROW(ValueError,
                 "_ctc_loss: targets must be a 1-dimensional concatenated "
                 "tensor or a 2-dimensional padded tensor");
    }
    if (targets.dim() == 2 && targets.size(0) != log_probs.size(1)) {
        TP_THROW(ValueError, "_ctc_loss: targets batch dimension must match log_probs");
    }
    if (targets.dtype() != DType::Int64 && targets.dtype() != DType::Int32) {
        TP_THROW(TypeError, "_ctc_loss: targets must have Int32 or Int64 dtype");
    }
    if (blank < 0 || blank >= log_probs.size(2)) {
        TP_THROW(ValueError, "_ctc_loss: blank must be in the label range");
    }
    if (log_probs.dtype() != DType::Float16 &&
        log_probs.dtype() != DType::BFloat16 &&
        log_probs.dtype() != DType::Float32 &&
        log_probs.dtype() != DType::Float64) {
        TP_THROW(NotImplementedError,
                 "_ctc_loss CUDA supports Float16, BFloat16, Float32, and Float64 only");
    }

    const int64_t batch_size = log_probs.size(1);
    auto input_lengths_host = read_lengths(input_lengths, batch_size, "input_lengths");
    auto target_lengths_host = read_lengths(target_lengths, batch_size, "target_lengths");
    int64_t max_target_length = 0;
    for (int64_t b = 0; b < batch_size; ++b) {
        if (input_lengths_host[b] < 0 || input_lengths_host[b] > log_probs.size(0)) {
            TP_THROW(ValueError, "_ctc_loss: input_lengths out of range");
        }
        const int64_t target_capacity = targets.dim() == 1
            ? targets.numel() : targets.size(1);
        if (target_lengths_host[b] < 0 || target_lengths_host[b] > target_capacity) {
            TP_THROW(ValueError, "_ctc_loss: target_lengths out of range");
        }
        max_target_length = std::max(max_target_length, target_lengths_host[b]);
    }

    const Device device = log_probs.device();
    Tensor target_device = targets.to(device).contiguous();
    Tensor target_offsets_cpu = Tensor::empty(
        {batch_size}, DType::Int64, Device(DeviceType::CPU));
    int64_t* target_offsets_data = target_offsets_cpu.data_ptr<int64_t>();
    const int64_t target_stride = target_device.dim() == 1
        ? target_device.stride(0) : target_device.stride(1);
    if (target_device.dim() == 1) {
        int64_t offset = 0;
        for (int64_t b = 0; b < batch_size; ++b) {
            target_offsets_data[b] = offset;
            offset += target_lengths_host[b];
        }
        if (offset != target_device.numel()) {
            TP_THROW(ValueError,
                     "_ctc_loss: concatenated targets size must equal the "
                     "sum of target_lengths");
        }
    } else {
        for (int64_t b = 0; b < batch_size; ++b) {
            target_offsets_data[b] = b * target_device.stride(0);
        }
    }
    CtcPrepared result{
        log_probs.is_contiguous() ? log_probs : log_probs.contiguous(),
        std::move(target_device),
        target_offsets_cpu.to(device).contiguous(),
        input_lengths.to(device, DType::Int64).contiguous(),
        target_lengths.to(device, DType::Int64).contiguous(),
        std::move(input_lengths_host), std::move(target_lengths_host),
        max_target_length};
    return result;
}

struct CtcStateLaunch {
    int threads_state;
    int threads_batch;
};

CtcStateLaunch state_launch(int64_t states, int64_t batch_size) {
    int threads_state = 1;
    while (threads_state < states && threads_state < 256) threads_state <<= 1;
    threads_state = std::min(threads_state, 256);
    const int threads_batch = std::max(
        1, std::min(256 / threads_state, static_cast<int>(batch_size)));
    return {threads_state, threads_batch};
}

void check_ctc_launch(const char* op) {
    const cudaError_t error = cudaGetLastError();
    if (error != cudaSuccess) {
        TP_THROW(RuntimeError, op, ": ", cudaGetErrorString(error));
    }
}

template <typename scalar_t, typename acc_t, typename target_t>
std::tuple<Tensor, Tensor> ctc_loss_cuda_impl(const CtcPrepared& prepared,
                                              int64_t blank) {
    const int64_t max_input_length = prepared.log_probs.size(0);
    const int64_t batch_size = prepared.log_probs.size(1);
    const int64_t num_labels = prepared.log_probs.size(2);
    const int64_t states = 2 * prepared.max_target_length + 1;
    const DType out_dtype = prepared.log_probs.dtype();
    const DType acc_dtype = std::is_same_v<acc_t, double> ? DType::Float64 : DType::Float32;
    const Device device = prepared.log_probs.device();
    Tensor neg_log_likelihood = Tensor::empty({batch_size}, out_dtype, device);
    Tensor log_alpha_acc = Tensor::empty(
        {batch_size, max_input_length, states}, acc_dtype, device);

    const CtcStateLaunch launch = state_launch(states, batch_size);
    const dim3 block(launch.threads_state, launch.threads_batch);
    const dim3 grid(1, (batch_size + launch.threads_batch - 1) /
                           launch.threads_batch);
    ctc_loss_log_alpha_gpu_kernel<scalar_t, acc_t, target_t><<<
        grid, block, 0, getCurrentCUDAStream().stream()>>>(
        log_alpha_acc.data_ptr<acc_t>(),
        prepared.log_probs.data_ptr<scalar_t>(),
        prepared.input_lengths.data_ptr<int64_t>(),
        prepared.targets.data_ptr<target_t>(),
        prepared.target_offsets.data_ptr<int64_t>(),
        prepared.target_lengths.data_ptr<int64_t>(),
        neg_log_likelihood.data_ptr<scalar_t>(),
        nullptr,
        max_input_length, num_labels, ctc_target_stride(prepared),
        prepared.max_target_length, batch_size, blank);
    check_ctc_launch("_ctc_loss CUDA alpha kernel");
    if constexpr (std::is_same_v<scalar_t, acc_t>) {
        return {neg_log_likelihood, log_alpha_acc};
    } else {
        return {neg_log_likelihood, log_alpha_acc.to(out_dtype)};
    }
}

template <typename scalar_t, typename acc_t, typename target_t>
Tensor ctc_loss_backward_cuda_impl(const Tensor& grad,
                                   const CtcPrepared& prepared,
                                   const Tensor& neg_log_likelihood,
                                   const Tensor& log_alpha, int64_t blank,
                                   bool zero_infinity) {
    const DType out_dtype = prepared.log_probs.dtype();
    const DType acc_dtype = std::is_same_v<acc_t, double> ? DType::Float64 : DType::Float32;
    const Device device = prepared.log_probs.device();
    const Tensor grad_c = (grad.dtype() == out_dtype ? grad : grad.to(out_dtype)).contiguous();
    const Tensor nll_c = (neg_log_likelihood.dtype() == out_dtype
                              ? neg_log_likelihood
                              : neg_log_likelihood.to(out_dtype))
                             .contiguous();
    const Tensor alpha_c = log_alpha.contiguous();
    const int64_t max_input_length = prepared.log_probs.size(0);
    const int64_t batch_size = prepared.log_probs.size(1);
    const int64_t num_labels = prepared.log_probs.size(2);
    const int64_t states = 2 * prepared.max_target_length + 1;
    if (alpha_c.dim() != 3 || alpha_c.size(0) != batch_size ||
        alpha_c.size(1) != max_input_length || alpha_c.size(2) != states) {
        TP_THROW(ValueError, "_ctc_loss_backward: invalid log_alpha shape");
    }
    if (grad_c.numel() != 1 && grad_c.numel() != batch_size) {
        TP_THROW(RuntimeError,
                 "_ctc_loss_backward: grad_output must hold one entry per sequence");
    }
    if (nll_c.numel() != batch_size) {
        TP_THROW(ValueError, "_ctc_loss_backward: nll must match the batch size");
    }
    const int64_t grad_stride = grad_c.numel() == 1 ? 0 : 1;

    const auto stream = getCurrentCUDAStream().stream();
    const CtcStateLaunch state_cfg = state_launch(states, batch_size);
    const dim3 state_block(state_cfg.threads_state, state_cfg.threads_batch);
    const dim3 state_grid(1, (batch_size + state_cfg.threads_batch - 1) /
                              state_cfg.threads_batch);

    constexpr acc_t neginf = -std::numeric_limits<acc_t>::infinity();
    // For reduced-precision inputs (Float16/BFloat16), recompute log_alpha and
    // nll in float32 so exp(log_alpha + log_beta + nll - lp) avoids half-precision
    // exponent cancellation while preserving exact log_alpha output dtype.
    Tensor alpha_acc;
    Tensor nll_acc;
    const scalar_t* nll_orig_ptr = nullptr;
    if constexpr (std::is_same_v<scalar_t, acc_t>) {
        alpha_acc = alpha_c.dtype() == acc_dtype ? alpha_c : alpha_c.to(acc_dtype).contiguous();
        nll_acc = nll_c;
    } else {
        alpha_acc = Tensor::empty({batch_size, max_input_length, states}, acc_dtype, device);
        nll_acc = Tensor::empty({batch_size}, acc_dtype, device);
        ctc_loss_log_alpha_gpu_kernel<scalar_t, acc_t, target_t><<<
            state_grid, state_block, 0, stream>>>(
            alpha_acc.data_ptr<acc_t>(),
            prepared.log_probs.data_ptr<scalar_t>(),
            prepared.input_lengths.data_ptr<int64_t>(),
            prepared.targets.data_ptr<target_t>(),
            prepared.target_offsets.data_ptr<int64_t>(),
            prepared.target_lengths.data_ptr<int64_t>(),
            nullptr,
            nll_acc.data_ptr<acc_t>(),
            max_input_length, num_labels, ctc_target_stride(prepared),
            prepared.max_target_length, batch_size, blank);
        check_ctc_launch("_ctc_loss_backward CUDA alpha recompute kernel");
        nll_orig_ptr = nll_c.data_ptr<scalar_t>();
    }

    Tensor log_beta = Tensor::full(
        {batch_size, max_input_length, states},
        Scalar(static_cast<double>(neginf)), acc_dtype, device);
    Tensor gradient;
    Tensor grad_workspace;
    if constexpr (std::is_same_v<scalar_t, acc_t>) {
        gradient = Tensor::full_like(
            prepared.log_probs, Scalar(static_cast<double>(neginf)));
        grad_workspace = gradient;
    } else {
        gradient = Tensor::empty_like(prepared.log_probs);
        grad_workspace = Tensor::full(
            prepared.log_probs.shape(),
            Scalar(static_cast<double>(neginf)), acc_dtype, device);
    }

    ctc_loss_backward_log_beta_gpu_kernel<scalar_t, acc_t, target_t><<<
        state_grid, state_block, 0, stream>>>(
        log_beta.data_ptr<acc_t>(),
        prepared.log_probs.data_ptr<scalar_t>(),
        prepared.input_lengths.data_ptr<int64_t>(),
        prepared.targets.data_ptr<target_t>(),
        prepared.target_offsets.data_ptr<int64_t>(),
        prepared.target_lengths.data_ptr<int64_t>(),
        max_input_length, num_labels, ctc_target_stride(prepared),
        prepared.max_target_length, batch_size, blank);
    check_ctc_launch("_ctc_loss_backward CUDA beta kernel");

    const int threads_time = static_cast<int>(std::max<int64_t>(
        1, std::min<int64_t>(256, max_input_length)));
    const int threads_batch = std::max(
        1, std::min(1024 / threads_time, static_cast<int>(batch_size)));
    const dim3 collect_block(threads_time, threads_batch);
    const dim3 collect_grid(
        (max_input_length + threads_time - 1) / threads_time,
        (batch_size + threads_batch - 1) / threads_batch);
    ctc_loss_backward_collect_gpu_kernel<scalar_t, acc_t, target_t><<<
        collect_grid, collect_block, 0, stream>>>(
        gradient.data_ptr<scalar_t>(),
        grad_workspace.data_ptr<acc_t>(),
        grad_c.data_ptr<scalar_t>(),
        grad_stride,
        alpha_acc.data_ptr<acc_t>(),
        log_beta.data_ptr<acc_t>(),
        prepared.log_probs.data_ptr<scalar_t>(),
        prepared.input_lengths.data_ptr<int64_t>(),
        prepared.targets.data_ptr<target_t>(),
        prepared.target_offsets.data_ptr<int64_t>(),
        prepared.target_lengths.data_ptr<int64_t>(),
        nll_acc.data_ptr<acc_t>(),
        nll_orig_ptr,
        max_input_length, batch_size, num_labels,
        ctc_target_stride(prepared),
        prepared.max_target_length, blank,
        zero_infinity);
    check_ctc_launch("_ctc_loss_backward CUDA collect kernel");
    return gradient;
}

template <typename scalar_t, typename acc_t>
std::tuple<Tensor, Tensor> dispatch_ctc_loss_target(const CtcPrepared& prepared,
                                                    int64_t blank) {
    if (prepared.targets.dtype() == DType::Int64) {
        return ctc_loss_cuda_impl<scalar_t, acc_t, int64_t>(prepared, blank);
    }
    return ctc_loss_cuda_impl<scalar_t, acc_t, int32_t>(prepared, blank);
}

template <typename scalar_t, typename acc_t>
Tensor dispatch_ctc_loss_backward_target(const Tensor& grad,
                                         const CtcPrepared& prepared,
                                         const Tensor& neg_log_likelihood,
                                         const Tensor& log_alpha,
                                         int64_t blank, bool zero_infinity) {
    if (prepared.targets.dtype() == DType::Int64) {
        return ctc_loss_backward_cuda_impl<scalar_t, acc_t, int64_t>(
            grad, prepared, neg_log_likelihood, log_alpha, blank, zero_infinity);
    }
    return ctc_loss_backward_cuda_impl<scalar_t, acc_t, int32_t>(
        grad, prepared, neg_log_likelihood, log_alpha, blank, zero_infinity);
}

}  // namespace

std::tuple<Tensor, Tensor> _ctc_loss_cuda(const Tensor& log_probs,
                                          const Tensor& targets,
                                          const Tensor& input_lengths,
                                          const Tensor& target_lengths,
                                          int64_t blank, bool zero_infinity) {
    (void)zero_infinity;
    CtcPrepared prepared = prepare_ctc(
        log_probs, targets, input_lengths, target_lengths, blank);
    switch (prepared.log_probs.dtype()) {
        case DType::Float16:
            return dispatch_ctc_loss_target<Half, float>(prepared, blank);
        case DType::BFloat16:
            return dispatch_ctc_loss_target<BFloat16, float>(prepared, blank);
        case DType::Float32:
            return dispatch_ctc_loss_target<float, float>(prepared, blank);
        case DType::Float64:
            return dispatch_ctc_loss_target<double, double>(prepared, blank);
        default:
            TP_THROW(NotImplementedError,
                     "_ctc_loss CUDA supports Float16, BFloat16, Float32, and Float64 only");
    }
}

Tensor _ctc_loss_backward_cuda(const Tensor& grad, const Tensor& log_probs,
                               const Tensor& targets,
                               const Tensor& input_lengths,
                               const Tensor& target_lengths,
                               const Tensor& neg_log_likelihood,
                               const Tensor& log_alpha, int64_t blank,
                               bool zero_infinity) {
    CtcPrepared prepared = prepare_ctc(
        log_probs, targets, input_lengths, target_lengths, blank);
    if (neg_log_likelihood.device() != prepared.log_probs.device() ||
        log_alpha.device() != prepared.log_probs.device() ||
        grad.device() != prepared.log_probs.device()) {
        TP_THROW(DeviceMismatchError,
                 "_ctc_loss_backward: all CUDA tensors must be on the same device");
    }
    switch (prepared.log_probs.dtype()) {
        case DType::Float16:
            return dispatch_ctc_loss_backward_target<Half, float>(
                grad, prepared, neg_log_likelihood, log_alpha, blank, zero_infinity);
        case DType::BFloat16:
            return dispatch_ctc_loss_backward_target<BFloat16, float>(
                grad, prepared, neg_log_likelihood, log_alpha, blank, zero_infinity);
        case DType::Float32:
            return dispatch_ctc_loss_backward_target<float, float>(
                grad, prepared, neg_log_likelihood, log_alpha, blank, zero_infinity);
        case DType::Float64:
            return dispatch_ctc_loss_backward_target<double, double>(
                grad, prepared, neg_log_likelihood, log_alpha, blank, zero_infinity);
        default:
            TP_THROW(NotImplementedError,
                     "_ctc_loss_backward CUDA supports Float16, BFloat16, Float32, and Float64 only");
    }
}


// Public-op composites shared with the CPU registration; the inner `_ctc_loss`
// dispatches to the CUDA kernel above.
Tensor ctc_loss_intlist_cuda(const Tensor& log_probs, const Tensor& targets,
                             const std::vector<int64_t>& input_lengths,
                             const std::vector<int64_t>& target_lengths,
                             int64_t blank, int64_t reduction,
                             bool zero_infinity) {
  Tensor il = Tensor::tensor(input_lengths, DType::Int64,
                             Device(DeviceType::CPU)).to(log_probs.device());
  Tensor tl = Tensor::tensor(target_lengths, DType::Int64,
                             Device(DeviceType::CPU)).to(log_probs.device());
  return tensorplay::composite::ctc_loss_compose(log_probs, targets, il, tl,
                                                 blank, reduction,
                                                 zero_infinity);
}

Tensor ctc_loss_tensor_cuda(const Tensor& log_probs, const Tensor& targets,
                            const Tensor& input_lengths,
                            const Tensor& target_lengths, int64_t blank,
                            int64_t reduction, bool zero_infinity) {
  return tensorplay::composite::ctc_loss_compose(log_probs, targets,
                                                 input_lengths, target_lengths,
                                                 blank, reduction,
                                                 zero_infinity);
}

TENSORPLAY_LIBRARY_IMPL(CUDA, NativeCTCLoss) {
    m.impl("_ctc_loss", _ctc_loss_cuda);
    m.impl("_ctc_loss_backward", _ctc_loss_backward_cuda);
    m.impl("ctc_loss.IntList", ctc_loss_intlist_cuda);
    m.impl("ctc_loss.Tensor", ctc_loss_tensor_cuda);
}

}  // namespace cuda
}  // namespace tensorplay
