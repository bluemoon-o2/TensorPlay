#include "BatchNormNativeKernels.cuh"
#include "Tensor.h"
#include "Dispatcher.h"
#include "CUDARuntime.h"
#include "CUDAContext.h"
#include "GradMode.h"
#include "InferenceMode.h"
#include "Exception.h"
#include "CUDNNUtils.h"
#include "Half.h"
#include "tensorplay/ops/TPXOpsGenerated.h"
#include "BFloat16.h"
#include "Scalar.h"

#include <cuda_runtime.h>
#ifdef USE_CUDNN
#include <cudnn.h>
#ifndef CUDNN_BN_MIN_EPSILON
#define CUDNN_BN_MIN_EPSILON 1e-5
#endif
#endif

#include <algorithm>
#include <array>
#include <cstdint>
#include <limits>
#include <mutex>
#include <optional>
#include <string>
#include <tuple>
#include <type_traits>
#include <vector>
#include "CudaDispatchHelpers.cuh"
#include "IntegerDivider.cuh"
#include "StreamingAccess.cuh"

namespace tensorplay {
namespace cuda {

namespace ops = tensorplay::tpx::ops;

namespace {

// A normalization forward derives the batch statistics its backward needs,
// and the two calls share the same operand.  Keeping the derived pair until
// the backward asks for it spares a second reduction of that operand.
// Storing a weak reference to the operand's TensorImpl prevents ABA pointer
// reuse while allowing its device storage to be released immediately when no
// strong reference remains; the version counter guards against in-place edits.
struct RememberedStatistics {
    weak_intrusive_ptr<TensorImpl> operand_weak;
    const TensorImpl* operand_ptr = nullptr;
    Tensor mean;
    Tensor invstd;
    uint32_t version = 0;
    const void* stream = nullptr;
    double eps = 0.0;

    void clear() {
        operand_weak.reset();
        operand_ptr = nullptr;
        mean = Tensor();
        invstd = Tensor();
        version = 0;
        stream = nullptr;
        eps = 0.0;
    }

    bool expired() const noexcept {
        return operand_ptr == nullptr || operand_weak.expired();
    }
};

constexpr size_t kStatisticsSlots = 256;

// One instance per program: the extended routine and the dense routine of
// this file are emitted separately, so the storage lives behind an inline
// accessor whose local static the linker keeps once.
struct StatisticsSlots {
    std::mutex mutex;
    std::array<RememberedStatistics, kStatisticsSlots> slots;
    size_t next = 0;
};

inline StatisticsSlots& statistics_slots() {
    static StatisticsSlots storage;
    return storage;
}

bool batch_norm_needs_grad(const Tensor& input,
                           const std::optional<Tensor>& weight,
                           const std::optional<Tensor>& bias) {
    if (!GradMode::is_enabled() || InferenceMode::is_enabled() ||
        autograd_dispatch_excluded()) {
        return false;
    }
    if (input.requires_grad()) return true;
    if (weight.has_value() && weight->defined() && weight->requires_grad()) {
        return true;
    }
    if (bias.has_value() && bias->defined() && bias->requires_grad()) {
        return true;
    }
    return false;
}

void remember_batch_statistics(const Tensor& operand, const Tensor& mean,
                               const Tensor& invstd, double eps) {
    if (!operand.defined() || !GradMode::is_enabled() ||
        InferenceMode::is_enabled() || autograd_dispatch_excluded()) {
        return;
    }
    const TensorImpl* key = operand.impl().get();
    const void* stream = getCurrentCUDAStream().stream();
    StatisticsSlots& cache = statistics_slots();
    std::lock_guard<std::mutex> lock(cache.mutex);
    // One entry per operand: a second forward of the same tensor replaces the
    // pair its predecessor left, so a lookup always answers with the most
    // recent derivation instead of an older one that still matches.
    RememberedStatistics* found = nullptr;
    RememberedStatistics* reusable = nullptr;
    for (RememberedStatistics& candidate : cache.slots) {
        if (candidate.expired()) {
            if (candidate.operand_ptr != nullptr) {
                candidate.clear();
            }
            if (reusable == nullptr) {
                reusable = &candidate;
            }
            continue;
        }
        if (candidate.operand_ptr == key) {
            found = &candidate;
            break;
        }
    }
    RememberedStatistics& slot = found != nullptr
        ? *found
        : (reusable != nullptr
               ? *reusable
               : cache.slots[cache.next++ % kStatisticsSlots]);
    slot.operand_weak =
        weak_intrusive_ptr<TensorImpl>(operand.unsafeGetTensorImpl());
    slot.operand_ptr = key;
    // The backward consumes the pair as values the forward derived, not as a
    // path back to the operand, so it carries no dependency of its own.
    slot.mean = mean.detach();
    slot.invstd = invstd.detach();
    slot.version = operand._version();
    slot.stream = stream;
    slot.eps = eps;
}

bool recall_batch_statistics(const Tensor& operand, double eps, Tensor& mean,
                             Tensor& invstd) {
    if (!operand.defined() || !operand.impl()->version_counter().is_enabled()) {
        return false;
    }
    const TensorImpl* key = operand.impl().get();
    const uint32_t version = operand._version();
    const void* stream = getCurrentCUDAStream().stream();
    StatisticsSlots& cache = statistics_slots();
    std::lock_guard<std::mutex> lock(cache.mutex);
    for (RememberedStatistics& slot : cache.slots) {
        if (slot.expired()) {
            if (slot.operand_ptr != nullptr) {
                slot.clear();
            }
            continue;
        }
        if (slot.operand_ptr == key &&
            slot.version == version && slot.stream == stream &&
            slot.eps == eps) {
            mean = std::move(slot.mean);
            invstd = std::move(slot.invstd);
            slot.clear();
            return true;
        }
    }
    return false;
}

}  // namespace

#ifdef USE_CUDNN

namespace {

bool defined(const std::optional<Tensor>& value) {
    return value.has_value() && value->defined();
}

cudnnTensorDescriptor_t derive_bn_descriptor(cudnnTensorDescriptor_t x_desc) {
    cudnnTensorDescriptor_t bn_desc;
    CUDNN_CHECK(cudnnCreateTensorDescriptor(&bn_desc));
    CUDNN_CHECK(cudnnDeriveBNTensorDescriptor(
        bn_desc, x_desc, CUDNN_BATCHNORM_SPATIAL));
    return bn_desc;
}

Tensor batch_norm_view(const Tensor& input) {
    std::vector<int64_t> shape = static_cast<std::vector<int64_t>>(input.shape());
    while (shape.size() < 4) shape.push_back(1);
    if (shape.size() > 5) {
        TP_THROW(RuntimeError, "batch_norm CUDA supports 2D through 5D inputs");
    }
    if (shape.size() == static_cast<size_t>(input.dim())) return input;
    return input.reshape(shape);
}

void check_batch_norm_input(const Tensor& input) {
    if (input.dim() < 2 || input.dim() > 5) {
        TP_THROW(RuntimeError, "batch_norm CUDA supports 2D through 5D inputs");
    }
    if (input.dtype() != DType::Float32 && input.dtype() != DType::Float16) {
        TP_THROW(NotImplementedError,
                 "batch_norm cuDNN CUDA supports Float32 and Float16 inputs");
    }
}

__global__ void inverse_variance_kernel(
    int64_t channels, const float* variance, float* inverse_variance, float eps) {
    int64_t channel = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (channel < channels) {
        inverse_variance[channel] = 1.0f / sqrtf(variance[channel] + eps);
    }
}

void check_cuda_launch(const char* name) {
    cudaError_t error = cudaGetLastError();
    if (error != cudaSuccess) {
        TP_THROW(RuntimeError, std::string(name) + ": " + cudaGetErrorString(error));
    }
}

}

namespace batch_norm {
std::tuple<Tensor, Tensor> batch_norm_stats_cuda(const Tensor& input,
                                                 double epsilon);
}

Tensor batch_norm_cudnn(
    const Tensor& input,
    const std::optional<Tensor>& weight_opt,
    const std::optional<Tensor>& bias_opt,
    const std::optional<Tensor>& running_mean_opt,
    const std::optional<Tensor>& running_var_opt,
    bool training,
    double momentum,
    double eps) {
    check_batch_norm_input(input);

    // A channel-last operand is read where it lies through the NHWC form, with
    // the persistent spatial routine the channel-last engines want; a
    // row-major operand uses the dense routine.  The result keeps the order it
    // arrived in, so the operators around it keep reading that order.
    const bool channel_last = is_channel_last_4d(input);
    Tensor input_contig = (channel_last || input.is_contiguous())
                              ? input
                              : input.contiguous();
    Tensor input_bn = batch_norm_view(input_contig);
    Tensor output = channel_last
        ? empty_like_preserving_format(input_contig)
        : Tensor::empty_like(input_contig, DType::Undefined, input_contig.device());
    Tensor output_bn = batch_norm_view(output);

    int64_t channels = input.size(1);
    Tensor scale = defined(weight_opt)
        ? *weight_opt
        : Tensor::ones({channels}, DType::Float32, input.device());
    Tensor bias = defined(bias_opt)
        ? *bias_opt
        : Tensor::zeros({channels}, DType::Float32, input.device());
    Tensor running_mean = defined(running_mean_opt)
        ? *running_mean_opt
        : Tensor::zeros({channels}, DType::Float32, input.device());
    Tensor running_var = defined(running_var_opt)
        ? *running_var_opt
        : Tensor::ones({channels}, DType::Float32, input.device());

    cudnnHandle_t handle = CUDAContext::getCudnnHandle();
    cudnnTensorDescriptor_t x_desc = channel_last
        ? createTensorDescriptorPreservingFormat(input_bn)
        : createTensorDescriptor(input_bn);
    cudnnTensorDescriptor_t y_desc = channel_last
        ? createTensorDescriptorPreservingFormat(output_bn)
        : createTensorDescriptor(output_bn);
    cudnnTensorDescriptor_t bn_desc = derive_bn_descriptor(x_desc);
    const cudnnBatchNormMode_t bn_mode = channel_last
        ? CUDNN_BATCHNORM_SPATIAL_PERSISTENT
        : CUDNN_BATCHNORM_SPATIAL;

    float alpha = 1.0f;
    float beta = 0.0f;
    Tensor saved_mean;
    Tensor saved_inverse_variance;

    if (training) {
        saved_mean = Tensor::empty({channels}, DType::Float32, input.device());
        saved_inverse_variance = Tensor::empty({channels}, DType::Float32, input.device());
        if (channel_last) {
            // The extended routine carries the persistent spatial mode that
            // the channel-last engines serve, which takes its own workspace
            // and reserve buffers.
            const cudnnBatchNormOps_t ops = CUDNN_BATCHNORM_OPS_BN;
            size_t workspace_size = 0;
            CUDNN_CHECK(cudnnGetBatchNormalizationForwardTrainingExWorkspaceSize(
                handle, bn_mode, ops, x_desc, x_desc, y_desc, bn_desc, nullptr,
                &workspace_size));
            size_t reserve_size = 0;
            CUDNN_CHECK(cudnnGetBatchNormalizationTrainingExReserveSpaceSize(
                handle, bn_mode, ops, nullptr, x_desc, &reserve_size));
            Tensor workspace = Tensor::empty({static_cast<int64_t>(workspace_size)},
                                             DType::UInt8, input.device());
            Tensor reserve = Tensor::empty({static_cast<int64_t>(reserve_size)},
                                           DType::UInt8, input.device());
            CUDNN_CHECK(cudnnBatchNormalizationForwardTrainingEx(
                handle, bn_mode, ops, &alpha, &beta,
                x_desc, input_bn.data_ptr(),
                nullptr, nullptr,
                y_desc, output_bn.data_ptr(),
                bn_desc, scale.data_ptr(), bias.data_ptr(),
                momentum, running_mean.data_ptr(), running_var.data_ptr(),
                eps, saved_mean.data_ptr(), saved_inverse_variance.data_ptr(),
                nullptr,
                workspace_size ? workspace.data_ptr() : nullptr, workspace_size,
                reserve_size ? reserve.data_ptr() : nullptr, reserve_size));
        } else {
            CUDNN_CHECK(cudnnBatchNormalizationForwardTraining(
                handle, bn_mode, &alpha, &beta,
                x_desc, input_bn.data_ptr(),
                y_desc, output_bn.data_ptr(),
                bn_desc, scale.data_ptr(), bias.data_ptr(),
                momentum, running_mean.data_ptr(), running_var.data_ptr(),
                eps, saved_mean.data_ptr(), saved_inverse_variance.data_ptr()));
        }
    } else {
        CUDNN_CHECK(cudnnBatchNormalizationForwardInference(
            handle,
            CUDNN_BATCHNORM_SPATIAL,
            &alpha,
            &beta,
            x_desc,
            input_bn.data_ptr(),
            y_desc,
            output_bn.data_ptr(),
            bn_desc,
            scale.data_ptr(),
            bias.data_ptr(),
            running_mean.data_ptr(),
            running_var.data_ptr(),
            eps));
    }

    CUDNN_CHECK(cudnnDestroyTensorDescriptor(bn_desc));
    CUDNN_CHECK(cudnnDestroyTensorDescriptor(y_desc));
    CUDNN_CHECK(cudnnDestroyTensorDescriptor(x_desc));
    if (training && batch_norm_needs_grad(input, weight_opt, bias_opt)) {
        remember_batch_statistics(input, saved_mean, saved_inverse_variance,
                                  eps);
    }
    return output;
}

std::tuple<Tensor, Tensor, Tensor> batch_norm_backward_cudnn(
    const Tensor& grad_output,
    const Tensor& input,
    const std::optional<Tensor>& weight_opt,
    const std::optional<Tensor>& running_mean_opt,
    const std::optional<Tensor>& running_var_opt,
    bool training,
    double eps) {
    check_batch_norm_input(input);
    if (grad_output.dtype() != DType::Float32 || grad_output.numel() != input.numel()) {
        TP_THROW(RuntimeError, "batch_norm_backward CUDA expects a Float32 gradient matching input");
    }

    const bool channel_last = is_channel_last_4d(input);
    Tensor input_contig = (channel_last || input.is_contiguous())
                              ? input
                              : input.contiguous();
    Tensor grad_output_contig = channel_last
        ? (grad_output.is_contiguous(MemoryFormat::ChannelsLast)
               ? grad_output
               : grad_output.contiguous(
                     static_cast<int64_t>(MemoryFormat::ChannelsLast)))
        : (grad_output.is_contiguous() ? grad_output
                                       : grad_output.contiguous());
    Tensor input_bn = batch_norm_view(input_contig);
    Tensor grad_output_bn = batch_norm_view(grad_output_contig);
    Tensor grad_input = channel_last
        ? empty_like_preserving_format(input_contig)
        : Tensor::empty_like(input_contig, DType::Undefined, input_contig.device());
    Tensor grad_input_bn = batch_norm_view(grad_input);

    int64_t channels = input.size(1);
    bool has_weight = defined(weight_opt);
    Tensor scale = has_weight
        ? *weight_opt
        : Tensor::ones({channels}, DType::Float32, input.device());
    Tensor grad_scale = Tensor::empty({channels}, DType::Float32, input.device());
    Tensor grad_bias = Tensor::empty({channels}, DType::Float32, input.device());

    Tensor saved_mean;
    Tensor saved_inverse_variance;
    if (training) {
        // The forward derived the batch statistics and left them for this
        // call; only a miss falls back to reducing the operand again.
        if (!recall_batch_statistics(input, eps, saved_mean,
                                     saved_inverse_variance)) {
            std::tie(saved_mean, saved_inverse_variance) =
                batch_norm::batch_norm_stats_cuda(input_bn, eps);
        }
    } else {
        saved_mean = Tensor::empty({channels}, DType::Float32, input.device());
        saved_inverse_variance = Tensor::empty({channels}, DType::Float32, input.device());
        if (!defined(running_mean_opt) || !defined(running_var_opt)) {
            TP_THROW(RuntimeError, "batch_norm_backward CUDA eval mode requires running statistics");
        }
        Tensor running_mean = *running_mean_opt;
        Tensor running_var = *running_var_opt;
        int threads = 256;
        int blocks = static_cast<int>((channels + threads - 1) / threads);
        inverse_variance_kernel<<<blocks, threads, 0, getCurrentCUDAStream().stream()>>>(
            channels,
            running_var.data_ptr<float>(),
            saved_inverse_variance.data_ptr<float>(),
            static_cast<float>(eps));
        cudaMemcpyAsync(
            saved_mean.data_ptr<float>(),
            running_mean.data_ptr<float>(),
            static_cast<size_t>(channels) * sizeof(float),
            cudaMemcpyDeviceToDevice,
            getCurrentCUDAStream().stream());
        check_cuda_launch("batch_norm_backward eval statistics");
    }

    cudnnHandle_t handle = CUDAContext::getCudnnHandle();
    cudnnTensorDescriptor_t x_desc = channel_last
        ? createTensorDescriptorPreservingFormat(input_bn)
        : createTensorDescriptor(input_bn);
    cudnnTensorDescriptor_t dy_desc = channel_last
        ? createTensorDescriptorPreservingFormat(grad_output_bn)
        : createTensorDescriptor(grad_output_bn);
    cudnnTensorDescriptor_t dx_desc = channel_last
        ? createTensorDescriptorPreservingFormat(grad_input_bn)
        : createTensorDescriptor(grad_input_bn);
    cudnnTensorDescriptor_t bn_desc = derive_bn_descriptor(x_desc);
    const cudnnBatchNormMode_t bn_mode = channel_last
        ? CUDNN_BATCHNORM_SPATIAL_PERSISTENT
        : CUDNN_BATCHNORM_SPATIAL;
    float alpha_data = 1.0f;
    float beta_data = 0.0f;
    float alpha_param = 1.0f;
    float beta_param = 0.0f;
    if (channel_last) {
        // The extended routine carries the persistent spatial mode the
        // channel-last engines serve, so the operands are read where they lie.
        const cudnnBatchNormOps_t ops = CUDNN_BATCHNORM_OPS_BN;
        size_t workspace_size = 0;
        CUDNN_CHECK(cudnnGetBatchNormalizationBackwardExWorkspaceSize(
            handle, bn_mode, ops, x_desc, x_desc, x_desc, nullptr, dy_desc,
            bn_desc, nullptr, &workspace_size));
        Tensor workspace = Tensor::empty({static_cast<int64_t>(workspace_size)},
                                         DType::UInt8, input.device());
        CUDNN_CHECK(cudnnBatchNormalizationBackwardEx(
            handle, bn_mode, ops,
            &alpha_data, &beta_data, &alpha_param, &beta_param,
            x_desc, input_bn.data_ptr(),
            nullptr, nullptr,
            dy_desc, grad_output_bn.data_ptr(),
            nullptr, nullptr,
            dx_desc, grad_input_bn.data_ptr(),
            bn_desc, scale.data_ptr(), nullptr,
            grad_scale.data_ptr(), grad_bias.data_ptr(),
            eps, saved_mean.data_ptr(), saved_inverse_variance.data_ptr(),
            nullptr,
            workspace_size ? workspace.data_ptr() : nullptr, workspace_size,
            nullptr, 0));
    } else {
        CUDNN_CHECK(cudnnBatchNormalizationBackward(
            handle,
            bn_mode,
            &alpha_data,
            &beta_data,
            &alpha_param,
            &beta_param,
            x_desc,
            input_bn.data_ptr(),
            dy_desc,
            grad_output_bn.data_ptr(),
            dx_desc,
            grad_input_bn.data_ptr(),
            bn_desc,
            scale.data_ptr(),
            grad_scale.data_ptr(),
            grad_bias.data_ptr(),
            eps,
            saved_mean.data_ptr(),
            saved_inverse_variance.data_ptr()));
    }

    CUDNN_CHECK(cudnnDestroyTensorDescriptor(bn_desc));
    CUDNN_CHECK(cudnnDestroyTensorDescriptor(dx_desc));
    CUDNN_CHECK(cudnnDestroyTensorDescriptor(dy_desc));
    CUDNN_CHECK(cudnnDestroyTensorDescriptor(x_desc));

    if (!has_weight) {
        grad_scale = Tensor();
        grad_bias = Tensor();
    }
    return std::make_tuple(grad_input, grad_scale, grad_bias);
}

#endif

namespace batch_norm {
namespace {

void check_bn_status(cudaError_t error, const char* operation) {
    if (error != cudaSuccess) {
        TP_THROW(RuntimeError,
                 std::string(operation) + ": " + cudaGetErrorString(error));
    }
}

void check_bn_launch(const char* operation) {
    check_bn_status(cudaGetLastError(), operation);
}

// Parameters wider than the data select the accumulate type for the whole
// kernel; otherwise the statistics share the operand type.
bool is_mixed_type(const Tensor& input, const std::optional<Tensor>& param) {
    if (!param.has_value() || !param->defined()) return false;
    return param->dtype() != input.dtype();
}

DType accumulate_dtype(DType dtype) {
    return dtype == DType::Float64 ? DType::Float64 : DType::Float32;
}

#define TP_BN_DISPATCH_FLOATING(DTYPE, NAME, ...)                           \
    switch (DTYPE) {                                                       \
        case DType::Float32: {                                             \
            using scalar_t = float;                                        \
            using accscalar_t = float;                                     \
            __VA_ARGS__;                                                   \
            break;                                                         \
        }                                                                  \
        case DType::Float64: {                                             \
            using scalar_t = double;                                       \
            using accscalar_t = double;                                    \
            __VA_ARGS__;                                                   \
            break;                                                         \
        }                                                                  \
        case DType::Float16: {                                             \
            using scalar_t = tensorplay::Half;                             \
            using accscalar_t = float;                                     \
            __VA_ARGS__;                                                   \
            break;                                                         \
        }                                                                  \
        case DType::BFloat16: {                                            \
            using scalar_t = tensorplay::BFloat16;                         \
            using accscalar_t = float;                                     \
            __VA_ARGS__;                                                   \
            break;                                                         \
        }                                                                  \
        default:                                                           \
            TP_THROW(NotImplementedError,                                  \
                     std::string(NAME) +                                   \
                         " supports floating-point dtypes only");           \
    }

// Layout classes mirror the operand layout: the dense kernels treat the
// channel axis as the plane, the channels-last kernels walk the reduction
// axis with C contiguous lanes, and the strided kernel addresses every
// operand through explicit strides.
enum class Layout { Contiguous, ChannelsLast, General };

bool is_channels_last(const Tensor& t) {
    return t.is_contiguous(MemoryFormat::ChannelsLast) ||
           t.is_contiguous(MemoryFormat::ChannelsLast3d) ||
           (t.is_contiguous() && t.dim() > 1 && t.strides()[1] == 1);
}

Layout choose_layout(const Tensor& t) {
    if (t.numel() > static_cast<int64_t>(std::numeric_limits<int32_t>::max())) {
        return Layout::General;
    }
    if (t.is_contiguous()) {
        return t.strides()[1] == 1 ? Layout::ChannelsLast : Layout::Contiguous;
    }
    if (t.is_contiguous(MemoryFormat::ChannelsLast) ||
        t.is_contiguous(MemoryFormat::ChannelsLast3d)) {
        return Layout::ChannelsLast;
    }
    return Layout::General;
}

Layout choose_layout(const Tensor& a, const Tensor& b) {
    const Layout la = choose_layout(a);
    const Layout lb = choose_layout(b);
    if (la == Layout::General || lb == Layout::General) return Layout::General;
    return la == lb ? la : Layout::General;
}

// (batch, channel, feature) view: the trailing dimensions are merged.
Tensor merge_features(const Tensor& t) {
    if (t.dim() == 3) return t;
    int64_t tail = 1;
    for (int64_t d = 2; d < static_cast<int64_t>(t.dim()); ++d) {
        tail *= t.size(d);
    }
    return t.contiguous().view({t.size(0), t.size(1), tail});
}

BnStridedLayout make_strided_layout(const Tensor& input, const Tensor& out) {
    BnStridedLayout layout;
    const int64_t ndim = static_cast<int64_t>(input.dim());
    layout.ndim = static_cast<int>(ndim);
    layout.numel = input.numel();
    const std::vector<int64_t> in_strides = input.strides();
    const std::vector<int64_t> out_strides = out.strides();
    for (int64_t d = 0; d < ndim; ++d) {
        layout.sizes[d] = input.size(d);
        layout.in_stride[d] = in_strides[d];
        layout.out_stride[d] = out_strides[d];
    }
    layout.channel_size = ndim > 1 ? input.size(1) : 1;
    int64_t tail = 1;
    for (int64_t d = 2; d < ndim; ++d) tail *= input.size(d);
    layout.channel_div = tail;
    return layout;
}

int pointwise_threads_x(int64_t feature_size) {
    return std::max(bn_get_num_threads(feature_size / 4),
                    std::min(bn_get_num_threads(feature_size), 64));
}

int pointwise_threads_y(int threads_x) { return std::max(64 / threads_x, 1); }

// Tile geometry for the channels-last kernels: the channel axis wants a
// narrow tile, the reduction axis a deep one, and the reduction axis is
// capped so a single block can finish the merge in shared memory.
void flexible_launch_configs(int64_t reduction, int64_t stride, dim3* block,
                             dim3* grid, bool coop_flag = false) {
    int block_x = std::min(bn_last_pow2(stride), kBnOptimalTileW);
    int block_y = std::min(
        bn_last_pow2(bn_ceil_div(reduction, kBnElementsPerIter)),
        kBnMaxBlockSize / block_x);
    if (block_x * block_y != kBnMaxBlockSize) {
        block_x = std::min(bn_last_pow2(stride), kBnMaxBlockSize / block_y);
    }
    int grid_x = static_cast<int>(bn_ceil_div(stride, block_x));
    int grid_y = std::min(
        static_cast<int>(bn_ceil_div(reduction, block_y * kBnElementsPerIter)),
        kBnMaxHBlock);
    if (coop_flag) {
        grid_y = grid_y < 8 ? 1 : grid_y;
    }
    block->x = static_cast<unsigned int>(block_x);
    block->y = static_cast<unsigned int>(block_y);
    block->z = 1;
    grid->x = static_cast<unsigned int>(grid_x);
    grid->y = static_cast<unsigned int>(grid_y);
    grid->z = 1;
}

dim3 pointwise_blocks(int64_t channels, int64_t batch, int threads_y) {
    const int64_t by_batch = bn_ceil_div(batch, threads_y);
    const int64_t per_channel = (256 * 1024) / std::max<int64_t>(channels, 1);
    dim3 blocks(static_cast<unsigned int>(channels),
                static_cast<unsigned int>(
                    std::max<int64_t>(1, std::min(per_channel, by_batch))));
    blocks.y = std::min<unsigned int>(blocks.y, kBnMaxGridSize);
    return blocks;
}

}  // namespace

// ---------------------------------------------------------------------------
// batch_norm_stats: per-channel mean and reciprocal standard deviation
// ---------------------------------------------------------------------------

template <typename scalar_t, typename accscalar_t, typename VarTransform,
          typename index_t>
void launch_collect_statistics(Tensor& save_mean, Tensor& save_transformed_var,
                               const Tensor& input, double epsilon) {
    const Tensor input_reshaped = merge_features(input);
    auto in_acc = bn_acc3<const scalar_t, index_t>(input_reshaped);
    auto mean_acc = bn_acc1<accscalar_t, index_t>(save_mean);
    auto var_acc = bn_acc1<accscalar_t, index_t>(save_transformed_var);
    cudaStream_t stream = getCurrentCUDAStream().stream();
    const dim3 blocks(static_cast<unsigned int>(in_acc.size(1)));
    const int tf = bn_get_num_threads(in_acc.size(2));
    const dim3 threads(static_cast<unsigned int>(tf),
                       static_cast<unsigned int>(
                           std::max(1, kBnMaxBlockSize / tf)));
    bn_collect_statistics_kernel<VarTransform, scalar_t, scalar_t, accscalar_t,
                                 index_t>
        <<<blocks, threads, 0, stream>>>(in_acc, epsilon,
                                         static_cast<accscalar_t>(0), mean_acc,
                                         var_acc);
    check_bn_launch("batch_norm_stats");
}

template <typename scalar_t, typename accscalar_t, typename VarTransform>
void launch_collect_statistics_channels_last(Tensor& save_mean,
                                             Tensor& save_transformed_var,
                                             const Tensor& input,
                                             double epsilon) {
    const int64_t stride = input.size(1);
    const int64_t reduction_size = input.numel() / std::max<int64_t>(stride, 1);
    dim3 block;
    dim3 grid;
    flexible_launch_configs(reduction_size, stride, &block, &grid, true);

    Tensor staging_data;
    Tensor semaphores;
    if (grid.y > 1) {
        staging_data = Tensor::empty({4 * stride * grid.y}, save_mean.dtype(),
                                     save_mean.device());
        semaphores = Tensor::zeros({grid.x}, DType::Int32, input.device());
    }
    accscalar_t* staging_ptr =
        grid.y > 1 ? staging_data.data_ptr<accscalar_t>() : nullptr;
    int* semaphores_ptr = grid.y > 1 ? semaphores.data_ptr<int32_t>() : nullptr;
    cudaStream_t stream = getCurrentCUDAStream().stream();
    bn_collect_statistics_channels_last_kernel<VarTransform, scalar_t,
                                               accscalar_t,
                                               kBnElementsPerIter>
        <<<grid, block, 0, stream>>>(
            input.data_ptr<scalar_t>(), save_mean.data_ptr<accscalar_t>(),
            save_transformed_var.data_ptr<accscalar_t>(), staging_ptr,
            semaphores_ptr, static_cast<int>(reduction_size),
            static_cast<int>(stride), static_cast<accscalar_t>(epsilon));
    check_bn_launch("batch_norm_stats channels-last");
}

template <typename scalar_t, typename accscalar_t, typename VarTransform,
          typename index_t>
void collect_statistics_layout(const Tensor& input, Tensor& save_mean,
                               Tensor& save_transformed_var, double epsilon) {
    if (is_channels_last(input)) {
        // A layout with a unit channel stride already stores the reduction
        // axis contiguously, so the channels-last kernels read it as is.
        launch_collect_statistics_channels_last<scalar_t, accscalar_t,
                                                VarTransform>(
            save_mean, save_transformed_var, input, epsilon);
        return;
    }
    launch_collect_statistics<scalar_t, accscalar_t, VarTransform, index_t>(
        save_mean, save_transformed_var, input, epsilon);
}

template <typename scalar_t, typename accscalar_t, typename VarTransform>
void collect_statistics(const Tensor& input, Tensor& save_mean,
                        Tensor& save_transformed_var, double epsilon) {
    if (input.numel() <= static_cast<int64_t>(std::numeric_limits<int32_t>::max())) {
        collect_statistics_layout<scalar_t, accscalar_t, VarTransform, int32_t>(
            input, save_mean, save_transformed_var, epsilon);
    } else {
        collect_statistics_layout<scalar_t, accscalar_t, VarTransform, int64_t>(
            input, save_mean, save_transformed_var, epsilon);
    }
}

std::tuple<Tensor, Tensor> batch_norm_stats_cuda(const Tensor& input,
                                                 double epsilon) {
    const int64_t channels = input.size(1);
    const DType acc_dtype = accumulate_dtype(input.dtype());
    Tensor save_mean =
        Tensor::empty({channels}, acc_dtype, input.device());
    Tensor save_invstd =
        Tensor::empty({channels}, acc_dtype, input.device());
    TP_BN_DISPATCH_FLOATING(input.dtype(), "batch_norm_stats", {
        collect_statistics<scalar_t, accscalar_t, BnInvStd>(
            input, save_mean, save_invstd, epsilon);
    });
    return std::make_tuple(save_mean, save_invstd);
}

// ---------------------------------------------------------------------------
// batch_norm_elemt: affine transform with precomputed statistics
// ---------------------------------------------------------------------------

template <typename input_scalar_t, typename stat_scalar_t,
          typename stat_accscalar_t, typename index_t>
void launch_transform_input(const Tensor& input, Tensor& output,
                            const std::optional<Tensor>& weight,
                            const std::optional<Tensor>& bias,
                            const Tensor& mean, const Tensor& invstd) {
    const Tensor input_reshaped = merge_features(input);
    const std::vector<int64_t> out_shape = {input_reshaped.size(0),
                                            input_reshaped.size(1),
                                            input_reshaped.size(2)};
    Tensor output_reshaped = static_cast<std::vector<int64_t>>(output.shape()) ==
                                     out_shape
                                 ? output
                                 : output.view(out_shape);
    auto in_acc = bn_acc3<const input_scalar_t, index_t>(input_reshaped);
    auto out_acc = bn_acc3<input_scalar_t, index_t>(output_reshaped);
    auto mean_acc =
        bn_acc_or_dummy<stat_accscalar_t, index_t>(std::make_optional(mean));
    auto invstd_acc =
        bn_acc_or_dummy<stat_accscalar_t, index_t>(std::make_optional(invstd));
    auto weight_acc = bn_acc_or_dummy<stat_scalar_t, index_t>(weight);
    auto bias_acc = bn_acc_or_dummy<stat_scalar_t, index_t>(bias);
    cudaStream_t stream = getCurrentCUDAStream().stream();
    const int tf = pointwise_threads_x(in_acc.size(2));
    const int tb = pointwise_threads_y(tf);
    const dim3 blocks =
        pointwise_blocks(in_acc.size(1), in_acc.size(0), tb);
    const dim3 threads(static_cast<unsigned int>(tf),
                       static_cast<unsigned int>(tb));
    // The transform reads a precomputed inverse deviation, so epsilon is
    // unused on this path.
    bn_transform_input_kernel<input_scalar_t, stat_scalar_t, stat_accscalar_t,
                              true, index_t>
        <<<blocks, threads, 0, stream>>>(
            in_acc, out_acc, mean_acc, invstd_acc, weight_acc, bias_acc,
            static_cast<stat_accscalar_t>(1e-5));
    check_bn_launch("batch_norm_elemt");
}

template <typename input_scalar_t, typename stat_scalar_t,
          typename stat_accscalar_t, typename index_t>
void launch_elementwise_strided(const Tensor& input, Tensor& output,
                                const std::optional<Tensor>& weight,
                                const std::optional<Tensor>& bias,
                                const Tensor& mean, const Tensor& invstd) {
    const BnStridedLayout layout = make_strided_layout(input, output);
    const int threads = 256;
    const int blocks = static_cast<int>(
        bn_ceil_div(layout.numel, static_cast<int64_t>(threads)));
    cudaStream_t stream = getCurrentCUDAStream().stream();
    const stat_scalar_t* weight_p =
        (weight.has_value() && weight->defined()) ? weight->data_ptr<stat_scalar_t>()
                                                  : nullptr;
    const stat_scalar_t* bias_p =
        (bias.has_value() && bias->defined()) ? bias->data_ptr<stat_scalar_t>()
                                              : nullptr;
    const stat_accscalar_t* mean_p = mean.data_ptr<stat_accscalar_t>();
    const stat_accscalar_t* invstd_p = invstd.data_ptr<stat_accscalar_t>();
    bn_elementwise_strided_kernel<input_scalar_t, stat_scalar_t,
                                  stat_accscalar_t>
        <<<blocks, threads, 0, stream>>>(layout, input.data_ptr<input_scalar_t>(),
                                         output.data_ptr<input_scalar_t>(),
                                         weight_p, bias_p, mean_p, invstd_p);
    check_bn_launch("batch_norm_elemt strided");
}

template <typename input_scalar_t, typename stat_scalar_t,
          typename stat_accscalar_t>
void launch_transform_input_channels_last(const Tensor& input, Tensor& output,
                                          const std::optional<Tensor>& weight,
                                          const std::optional<Tensor>& bias,
                                          const Tensor& mean,
                                          const Tensor& invstd) {
    const int64_t stride = input.size(1);
    const int64_t reduction_size = input.numel() / std::max<int64_t>(stride, 1);
    dim3 block;
    dim3 grid;
    flexible_launch_configs(reduction_size, stride, &block, &grid);
    const bool weight_defined = weight.has_value() && weight->defined();
    const bool bias_defined = bias.has_value() && bias->defined();
    const stat_scalar_t* weight_ptr =
        weight_defined ? weight->data_ptr<stat_scalar_t>() : nullptr;
    const stat_scalar_t* bias_ptr =
        bias_defined ? bias->data_ptr<stat_scalar_t>() : nullptr;
    cudaStream_t stream = getCurrentCUDAStream().stream();
    bn_transform_input_channels_last_kernel<input_scalar_t, stat_accscalar_t,
                                            stat_scalar_t, kBnElementsPerIter>
        <<<grid, block, 0, stream>>>(
            input.data_ptr<input_scalar_t>(),
            mean.data_ptr<stat_accscalar_t>(),
            invstd.data_ptr<stat_accscalar_t>(), weight_ptr, bias_ptr,
            output.data_ptr<input_scalar_t>(), static_cast<int>(reduction_size),
            static_cast<int>(stride));
    check_bn_launch("batch_norm_elemt channels-last");
}

template <typename input_scalar_t, typename stat_accscalar_t>
void elementwise_dispatch(const Tensor& input, Tensor& output,
                          const std::optional<Tensor>& weight,
                          const std::optional<Tensor>& bias,
                          const Tensor& mean, const Tensor& invstd) {
    if (choose_layout(input) == Layout::General) {
        if (input.numel() <= static_cast<int64_t>(std::numeric_limits<int32_t>::max())) {
            launch_elementwise_strided<input_scalar_t, input_scalar_t,
                                       stat_accscalar_t, int32_t>(
                input, output, weight, bias, mean, invstd);
        } else {
            launch_elementwise_strided<input_scalar_t, input_scalar_t,
                                       stat_accscalar_t, int64_t>(
                input, output, weight, bias, mean, invstd);
        }
        return;
    }
    const bool mixed = is_mixed_type(input, weight) || is_mixed_type(input, bias);
    if (is_channels_last(input)) {
        const DType second_dtype =
            (weight.has_value() && weight->defined())
                ? weight->dtype()
                : ((bias.has_value() && bias->defined()) ? bias->dtype()
                                                          : input.dtype());
        if (mixed || second_dtype != input.dtype()) {
            launch_transform_input_channels_last<input_scalar_t, stat_accscalar_t,
                                                stat_accscalar_t>(
                input, output, weight, bias, mean, invstd);
        } else {
            launch_transform_input_channels_last<input_scalar_t, input_scalar_t,
                                                stat_accscalar_t>(
                input, output, weight, bias, mean, invstd);
        }
        return;
    }
    const Tensor input_dense = merge_features(input);
    if (mixed) {
        if (input.numel() <= static_cast<int64_t>(std::numeric_limits<int32_t>::max())) {
            launch_transform_input<input_scalar_t, stat_accscalar_t,
                                   stat_accscalar_t, int32_t>(
                input_dense, output, weight, bias, mean, invstd);
        } else {
            launch_transform_input<input_scalar_t, stat_accscalar_t,
                                   stat_accscalar_t, int64_t>(
                input_dense, output, weight, bias, mean, invstd);
        }
    } else {
        if (input.numel() <= static_cast<int64_t>(std::numeric_limits<int32_t>::max())) {
            launch_transform_input<input_scalar_t, input_scalar_t,
                                   stat_accscalar_t, int32_t>(
                input_dense, output, weight, bias, mean, invstd);
        } else {
            launch_transform_input<input_scalar_t, input_scalar_t,
                                   stat_accscalar_t, int64_t>(
                input_dense, output, weight, bias, mean, invstd);
        }
    }
}

void batch_norm_elementwise(Tensor& output, const Tensor& input,
                            const std::optional<Tensor>& weight,
                            const std::optional<Tensor>& bias,
                            const Tensor& mean, const Tensor& invstd) {
    TP_BN_DISPATCH_FLOATING(input.dtype(), "batch_norm_elemt", {
        elementwise_dispatch<scalar_t, accscalar_t>(input, output, weight, bias,
                                                    mean, invstd);
    });
}

Tensor batch_norm_elemt_cuda(const Tensor& input,
                             const std::optional<Tensor>& weight,
                             const std::optional<Tensor>& bias,
                             const Tensor& mean, const Tensor& invstd,
                             double epsilon) {
    (void)epsilon;
    Tensor output = Tensor::empty_like(input);
    batch_norm_elementwise(output, input, weight, bias, mean, invstd);
    return output;
}

Tensor& batch_norm_elemt_cuda_out(const Tensor& input,
                                  const std::optional<Tensor>& weight,
                                  const std::optional<Tensor>& bias,
                                  const Tensor& mean, const Tensor& invstd,
                                  double epsilon, Tensor& output) {
    (void)epsilon;
    if (static_cast<std::vector<int64_t>>(output.shape()) !=
        static_cast<std::vector<int64_t>>(input.shape())) {
        output = Tensor::empty(input.shape(), input.dtype(), input.device());
    }
    batch_norm_elementwise(output, input, weight, bias, mean, invstd);
    return output;
}

// ---------------------------------------------------------------------------
// batch_norm_gather_stats: fold per-rank statistics into the running buffers
// ---------------------------------------------------------------------------

template <typename scalar_t, typename accscalar_t, typename index_t>
void launch_reduce_statistics(const Tensor& mean, const Tensor& invstd,
                              const std::optional<Tensor>& running_mean,
                              const std::optional<Tensor>& running_var,
                              double momentum, double epsilon,
                              const Tensor& counts, Tensor& save_mean,
                              Tensor& save_invstd) {
    const int64_t features = mean.size(1);
    auto mean_acc = bn_acc2<accscalar_t, index_t>(mean);
    auto invstd_acc = bn_acc2<accscalar_t, index_t>(invstd);
    auto save_mean_acc = bn_acc1<accscalar_t, index_t>(save_mean);
    auto save_invstd_acc = bn_acc1<accscalar_t, index_t>(save_invstd);
    auto running_mean_acc = bn_acc_or_dummy<scalar_t, index_t>(running_mean);
    auto running_var_acc = bn_acc_or_dummy<scalar_t, index_t>(running_var);
    auto counts_acc = bn_acc_or_dummy<scalar_t, index_t>(
        std::make_optional(counts));
    cudaStream_t stream = getCurrentCUDAStream().stream();
    const int block = bn_get_num_threads(features);
    const int grid =
        std::max<int>(1, static_cast<int>(bn_ceil_div(features, block)));
    bn_reduce_statistics_kernel<scalar_t, accscalar_t, index_t>
        <<<grid, block, 0, stream>>>(
            mean_acc, invstd_acc, save_mean_acc, save_invstd_acc,
            running_mean_acc, running_var_acc,
            static_cast<accscalar_t>(epsilon),
            static_cast<accscalar_t>(momentum), counts_acc);
    check_bn_launch("batch_norm_gather_stats");
}

std::tuple<Tensor, Tensor> batch_norm_gather_stats_with_counts_cuda(
        const Tensor& input, const Tensor& mean, const Tensor& invstd,
        const std::optional<Tensor>& running_mean,
        const std::optional<Tensor>& running_var, double momentum,
        double epsilon, const Tensor& counts) {
    TP_CHECK(mean.dim() == 2,
             "batch_norm_gather_stats_with_counts: expected mean to be "
             "2-dimensional (world_size, num_features)");
    TP_CHECK(static_cast<std::vector<int64_t>>(invstd.shape()) ==
                 static_cast<std::vector<int64_t>>(mean.shape()),
             "batch_norm_gather_stats_with_counts: expected invstd to have the "
             "same shape as mean");
    TP_CHECK(counts.numel() >= mean.size(0),
             "batch_norm_gather_stats_with_counts: expected counts to have at "
             "least one element per entry in mean's first dimension");

    const bool running_defined =
        running_mean.has_value() && running_mean->defined();
    const DType scalar_dtype =
        running_defined ? running_mean->dtype() : input.dtype();
    const DType acc_dtype = accumulate_dtype(mean.dtype());
    const int64_t features = mean.size(1);
    Tensor save_mean =
        Tensor::empty({features}, acc_dtype, mean.device());
    Tensor save_invstd =
        Tensor::empty({features}, acc_dtype, mean.device());
    TP_BN_DISPATCH_FLOATING(scalar_dtype, "batch_norm_gather_stats", {
        if (mean.numel() <=
            static_cast<int64_t>(std::numeric_limits<int32_t>::max())) {
            launch_reduce_statistics<scalar_t, accscalar_t, int32_t>(
                mean, invstd, running_mean, running_var, momentum, epsilon,
                counts, save_mean, save_invstd);
        } else {
            launch_reduce_statistics<scalar_t, accscalar_t, int64_t>(
                mean, invstd, running_mean, running_var, momentum, epsilon,
                counts, save_mean, save_invstd);
        }
    });
    return std::make_tuple(save_mean, save_invstd);
}

std::tuple<Tensor, Tensor> batch_norm_gather_stats_cuda(
        const Tensor& input, const Tensor& mean, const Tensor& invstd,
        const std::optional<Tensor>& running_mean,
        const std::optional<Tensor>& running_var, double momentum,
        double epsilon, int64_t count) {
    TP_CHECK(mean.dim() == 2,
             "batch_norm_gather_stats: expected mean to be 2-dimensional "
             "(world_size, num_features)");
    const bool running_defined =
        running_mean.has_value() && running_mean->defined();
    const DType counts_dtype = running_defined ? running_mean->dtype()
                                               : input.dtype();
    Tensor counts = Tensor::full({mean.size(0)}, Scalar(count), counts_dtype,
                                 input.device());
    return batch_norm_gather_stats_with_counts_cuda(
        input, mean, invstd, running_mean, running_var, momentum, epsilon,
        counts);
}

// ---------------------------------------------------------------------------
// batch_norm_update_stats: batch statistics plus the running-buffer update
// ---------------------------------------------------------------------------

void batch_norm_mean_var(const Tensor& input, Tensor& save_mean,
                         Tensor& save_var) {
    // The variance transform is the identity here; epsilon is unused.
    if (choose_layout(input) == Layout::General) {
        std::vector<int64_t> reduce_dims;
        reduce_dims.push_back(0);
        for (int64_t d = 2; d < static_cast<int64_t>(input.dim()); ++d) {
            reduce_dims.push_back(d);
        }
        save_var = ops::var(input, reduce_dims, 0, false);
        save_mean = ops::mean(input, reduce_dims, false);
        return;
    }
    const double dummy_epsilon = 1e-5;
    TP_BN_DISPATCH_FLOATING(input.dtype(), "batch_norm_update_stats", {
        collect_statistics<scalar_t, accscalar_t, BnVar>(input, save_mean,
                                                         save_var,
                                                         dummy_epsilon);
    });
}

void batch_norm_update_running(const Tensor& save_mean, const Tensor& save_var,
                               const Tensor& running_mean,
                               const Tensor& running_var, double momentum,
                               int64_t n) {
    const int64_t count = save_mean.numel();
    const int threads = 256;
    const int blocks =
        static_cast<int>(bn_ceil_div(count, static_cast<int64_t>(threads)));
    cudaStream_t stream = getCurrentCUDAStream().stream();
    TP_BN_DISPATCH_FLOATING(running_mean.dtype(), "batch_norm_update_stats", {
        const accscalar_t bessel = static_cast<accscalar_t>(
            static_cast<double>(n) / static_cast<double>(n - 1));
        const accscalar_t mom = static_cast<accscalar_t>(momentum);
        bn_update_stats_kernel<scalar_t, scalar_t, accscalar_t>
            <<<blocks, threads, 0, stream>>>(
                count, save_mean.data_ptr<accscalar_t>(),
                save_var.data_ptr<accscalar_t>(),
                running_mean.data_ptr<scalar_t>(),
                running_var.data_ptr<scalar_t>(), bessel, mom);
    });
    check_bn_launch("batch_norm_update_stats");
}

template <typename scalar_t, typename accscalar_t>
__global__ void bn_update_stats_invstd_kernel(
        int64_t n,
        const accscalar_t* __restrict__ save_mean,
        const accscalar_t* __restrict__ save_var,
        scalar_t* __restrict__ running_mean,
        scalar_t* __restrict__ running_var,
        accscalar_t* __restrict__ save_invstd,
        const accscalar_t bessel,
        const accscalar_t momentum,
        const accscalar_t eps_acc) {
    const int64_t idx =
        static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (idx >= n) return;
    const accscalar_t mean = save_mean[idx];
    const accscalar_t var = save_var[idx];
    const accscalar_t unbiased_var = var * bessel;
    if (running_mean != nullptr) {
        running_mean[idx] = static_cast<scalar_t>(
            mean * momentum +
            (static_cast<accscalar_t>(1) - momentum) *
                static_cast<accscalar_t>(running_mean[idx]));
    }
    if (running_var != nullptr) {
        running_var[idx] = static_cast<scalar_t>(
            unbiased_var * momentum +
            (static_cast<accscalar_t>(1) - momentum) *
                static_cast<accscalar_t>(running_var[idx]));
    }
    save_invstd[idx] = BnInvStd()(var, static_cast<double>(eps_acc));
}

std::tuple<Tensor, Tensor> batch_norm_update_stats_invstd_cuda(
        const Tensor& input, const std::optional<Tensor>& running_mean,
        const std::optional<Tensor>& running_var, double momentum, double eps) {
    const int64_t channels = input.size(1);
    TP_CHECK(input.numel() != 0,
             "input tensor must have at least one element");
    const bool running_defined =
        running_mean.has_value() && running_mean->defined();
    TP_CHECK(running_defined == (running_var.has_value() && running_var->defined()),
             "running_mean and running_var must both be defined or both undefined");
    if (!running_defined) {
        return batch_norm_stats_cuda(input, eps);
    }
    const DType acc_dtype = accumulate_dtype(input.dtype());
    Tensor save_mean = Tensor::empty({channels}, acc_dtype, input.device());
    Tensor save_var = Tensor::empty({channels}, acc_dtype, input.device());
    batch_norm_mean_var(input, save_mean, save_var);
    const int64_t n = input.numel() / save_mean.numel();
    const int threads = 256;
    const int blocks =
        static_cast<int>(bn_ceil_div(channels, static_cast<int64_t>(threads)));
    cudaStream_t stream = getCurrentCUDAStream().stream();
    TP_BN_DISPATCH_FLOATING(running_mean->dtype(), "batch_norm_update_stats", {
        const accscalar_t bessel = static_cast<accscalar_t>(
            static_cast<double>(n) / static_cast<double>(n - 1));
        const accscalar_t mom = static_cast<accscalar_t>(momentum);
        const accscalar_t eps_acc = static_cast<accscalar_t>(eps);
        bn_update_stats_invstd_kernel<scalar_t, accscalar_t>
            <<<blocks, threads, 0, stream>>>(
                channels, save_mean.data_ptr<accscalar_t>(),
                save_var.data_ptr<accscalar_t>(),
                running_mean->data_ptr<scalar_t>(),
                running_var->data_ptr<scalar_t>(),
                save_var.data_ptr<accscalar_t>(),
                bessel, mom, eps_acc);
    });
    check_bn_launch("batch_norm_update_stats");
    return std::make_tuple(save_mean, save_var);
}

std::tuple<Tensor, Tensor> batch_norm_update_stats_cuda(
        const Tensor& input, const std::optional<Tensor>& running_mean,
        const std::optional<Tensor>& running_var, double momentum) {
    const int64_t channels = input.size(1);
    TP_CHECK(input.numel() != 0,
             "input tensor must have at least one element");
    const DType acc_dtype = accumulate_dtype(input.dtype());
    Tensor save_mean = Tensor::empty({channels}, acc_dtype, input.device());
    Tensor save_var = Tensor::empty({channels}, acc_dtype, input.device());
    batch_norm_mean_var(input, save_mean, save_var);
    const bool running_defined =
        running_mean.has_value() && running_mean->defined();
    TP_CHECK(running_defined == (running_var.has_value() && running_var->defined()),
             "running_mean and running_var must both be defined or both undefined");
    if (running_defined) {
        const int64_t n = input.numel() / save_mean.numel();
        batch_norm_update_running(save_mean, save_var, *running_mean,
                                  *running_var, momentum, n);
    }
    return std::make_tuple(save_mean, save_var);
}

// ---------------------------------------------------------------------------
// batch_norm_backward_reduce: per-channel reduction for the elementwise pass
// ---------------------------------------------------------------------------

template <typename input_scalar_t, typename stat_scalar_t,
          typename stat_accscalar_t, typename index_t>
void launch_backward_reduce(const Tensor& grad_output, const Tensor& input,
                            const Tensor& mean, const Tensor& invstd,
                            const std::optional<Tensor>& weight, bool input_g,
                            bool weight_g, bool bias_g, Tensor& sum_dy,
                            Tensor& sum_dy_xmu, Tensor& grad_weight,
                            Tensor& grad_bias) {
    const int64_t channels = input.size(1);
    const Tensor input_reshaped = merge_features(input);
    const Tensor grad_reshaped = merge_features(grad_output);
    if (input_g) {
        sum_dy = Tensor::empty_like(mean);
        sum_dy_xmu = Tensor::empty_like(mean);
    }
    if (weight_g) {
        grad_weight = Tensor::empty({channels}, weight->dtype(),
                                    weight->device());
    }
    if (bias_g) {
        grad_bias = Tensor::empty({channels}, weight->dtype(),
                                  weight->device());
    }

    auto in_acc = bn_acc3<input_scalar_t, index_t>(input_reshaped);
    auto go_acc = bn_acc3<input_scalar_t, index_t>(grad_reshaped);
    auto mean_acc = bn_acc_or_dummy<stat_accscalar_t, index_t>(
        std::make_optional(mean));
    auto invstd_acc = bn_acc_or_dummy<stat_accscalar_t, index_t>(
        std::make_optional(invstd));
    auto sum_dy_acc = bn_acc_or_dummy<stat_accscalar_t, index_t>(
        std::make_optional(sum_dy));
    auto sum_dy_xmu_acc = bn_acc_or_dummy<stat_accscalar_t, index_t>(
        std::make_optional(sum_dy_xmu));
    auto grad_weight_acc = bn_acc_or_dummy<stat_scalar_t, index_t>(
        std::make_optional(grad_weight));
    auto grad_bias_acc = bn_acc_or_dummy<stat_scalar_t, index_t>(
        std::make_optional(grad_bias));
    cudaStream_t stream = getCurrentCUDAStream().stream();

    const int64_t batch_size = in_acc.size(0);
    const int64_t feature_size = in_acc.size(2);
    int block_y = std::min<int>(bn_last_pow2(batch_size),
                                kBnMaxBlockSize / kBnWarpSize);
    int block_x = std::min<int>(
        std::max<int>(bn_get_num_threads(feature_size), kBnWarpSize),
        kBnMaxBlockSize / block_y);
    const dim3 block(static_cast<unsigned int>(block_x),
                     static_cast<unsigned int>(block_y));
    const dim3 grid(static_cast<unsigned int>(channels));
    bn_backward_reduce_kernel<input_scalar_t, stat_scalar_t, stat_accscalar_t,
                              index_t>
        <<<grid, block, 0, stream>>>(in_acc, go_acc, mean_acc, invstd_acc,
                                     sum_dy_acc, sum_dy_xmu_acc,
                                     grad_weight_acc, grad_bias_acc);
    check_bn_launch("batch_norm_backward_reduce");
}

template <typename input_scalar_t, typename stat_scalar_t,
          typename stat_accscalar_t>
void launch_backward_reduce_channels_last(
        const Tensor& grad_output, const Tensor& input, const Tensor& mean,
        const Tensor& invstd, const std::optional<Tensor>& weight,
        Tensor& sum_dy, Tensor& sum_dy_xmu, Tensor& grad_weight,
        Tensor& grad_bias) {
    const int64_t stride = input.size(1);
    const int64_t reduction_size = input.numel() / std::max<int64_t>(stride, 1);
    const bool weight_defined = weight.has_value() && weight->defined();
    const DType param_dtype =
        weight_defined ? weight->dtype() : mean.dtype();
    sum_dy = Tensor::empty({stride}, mean.dtype(), mean.device());
    sum_dy_xmu = Tensor::empty({stride}, mean.dtype(), mean.device());
    if (weight_defined) {
        grad_weight = Tensor::empty({stride}, param_dtype, mean.device());
        grad_bias = Tensor::empty({stride}, param_dtype, mean.device());
    } else {
        grad_weight = Tensor::empty({0}, mean.dtype(), mean.device());
        grad_bias = Tensor::empty({0}, mean.dtype(), mean.device());
    }

    dim3 block;
    dim3 grid;
    flexible_launch_configs(reduction_size, stride, &block, &grid, true);

    Tensor staging_data;
    Tensor semaphores;
    if (grid.y > 1) {
        staging_data = Tensor::empty({2 * stride * grid.y}, mean.dtype(),
                                     mean.device());
        semaphores = Tensor::zeros({grid.x}, DType::Int32, input.device());
    }
    stat_accscalar_t* staging_ptr =
        grid.y > 1 ? staging_data.data_ptr<stat_accscalar_t>() : nullptr;
    int* semaphores_ptr = grid.y > 1 ? semaphores.data_ptr<int32_t>() : nullptr;
    cudaStream_t stream = getCurrentCUDAStream().stream();
    const stat_scalar_t* weight_ptr =
        weight_defined ? weight->data_ptr<stat_scalar_t>() : nullptr;
    stat_scalar_t* grad_weight_ptr =
        weight_defined ? grad_weight.data_ptr<stat_scalar_t>() : nullptr;
    stat_scalar_t* grad_bias_ptr =
        weight_defined ? grad_bias.data_ptr<stat_scalar_t>() : nullptr;
    bn_backward_reduce_channels_last_kernel<kBnElementsPerIter, input_scalar_t,
                                           stat_accscalar_t, stat_scalar_t>
        <<<grid, block, 0, stream>>>(
            input.data_ptr<input_scalar_t>(),
            grad_output.data_ptr<input_scalar_t>(),
            mean.data_ptr<stat_accscalar_t>(),
            invstd.data_ptr<stat_accscalar_t>(),
            sum_dy.data_ptr<stat_accscalar_t>(),
            sum_dy_xmu.data_ptr<stat_accscalar_t>(), grad_weight_ptr,
            grad_bias_ptr, staging_ptr, semaphores_ptr,
            static_cast<int>(reduction_size), static_cast<int>(stride));
    check_bn_launch("batch_norm_backward_reduce channels-last");
}

std::tuple<Tensor, Tensor, Tensor, Tensor> batch_norm_backward_reduce_cuda(
        const Tensor& grad_output, const Tensor& input, const Tensor& mean,
        const Tensor& invstd, const std::optional<Tensor>& weight,
        bool input_g, bool weight_g, bool bias_g) {
    TP_CHECK(mean.dtype() == invstd.dtype(),
             "mean and invstd need to have the same data types");
    const bool weight_defined = weight.has_value() && weight->defined();
    if (choose_layout(grad_output, input) == Layout::ChannelsLast &&
        (!weight_defined || weight->is_contiguous()) &&
        mean.is_contiguous() && invstd.is_contiguous()) {
        Tensor sum_dy_cl;
        Tensor sum_dy_xmu_cl;
        Tensor grad_weight_cl;
        Tensor grad_bias_cl;
        TP_BN_DISPATCH_FLOATING(
            grad_output.dtype(), "batch_norm_backward_reduce", {
                const bool mixed_cl = is_mixed_type(input, weight);
                if (mixed_cl) {
                    launch_backward_reduce_channels_last<scalar_t, accscalar_t,
                                                        accscalar_t>(
                        grad_output, input, mean, invstd, weight, sum_dy_cl,
                        sum_dy_xmu_cl, grad_weight_cl, grad_bias_cl);
                } else {
                    launch_backward_reduce_channels_last<scalar_t, scalar_t,
                                                        accscalar_t>(
                        grad_output, input, mean, invstd, weight, sum_dy_cl,
                        sum_dy_xmu_cl, grad_weight_cl, grad_bias_cl);
                }
            });
        return std::make_tuple(sum_dy_cl, sum_dy_xmu_cl, grad_weight_cl,
                               grad_bias_cl);
    }
    const bool mixed = is_mixed_type(input, weight);
    Tensor sum_dy;
    Tensor sum_dy_xmu;
    Tensor grad_weight;
    Tensor grad_bias;
    TP_BN_DISPATCH_FLOATING(grad_output.dtype(), "batch_norm_backward_reduce", {
        const bool use_32bit =
            grad_output.numel() <=
            static_cast<int64_t>(std::numeric_limits<int32_t>::max());
        if (mixed) {
            if (use_32bit) {
                launch_backward_reduce<scalar_t, accscalar_t, accscalar_t,
                                       int32_t>(grad_output, input, mean, invstd,
                                                weight, input_g, weight_g,
                                                bias_g, sum_dy, sum_dy_xmu,
                                                grad_weight, grad_bias);
            } else {
                launch_backward_reduce<scalar_t, accscalar_t, accscalar_t,
                                       int64_t>(grad_output, input, mean, invstd,
                                                weight, input_g, weight_g,
                                                bias_g, sum_dy, sum_dy_xmu,
                                                grad_weight, grad_bias);
            }
        } else {
            if (use_32bit) {
                launch_backward_reduce<scalar_t, scalar_t, accscalar_t,
                                       int32_t>(grad_output, input, mean, invstd,
                                                weight, input_g, weight_g,
                                                bias_g, sum_dy, sum_dy_xmu,
                                                grad_weight, grad_bias);
            } else {
                launch_backward_reduce<scalar_t, scalar_t, accscalar_t,
                                       int64_t>(grad_output, input, mean, invstd,
                                                weight, input_g, weight_g,
                                                bias_g, sum_dy, sum_dy_xmu,
                                                grad_weight, grad_bias);
            }
        }
    });
    return std::make_tuple(sum_dy, sum_dy_xmu, grad_weight, grad_bias);
}

// ---------------------------------------------------------------------------
// batch_norm_backward_elemt: input gradient from the reductions
// ---------------------------------------------------------------------------

template <typename input_scalar_t, typename stat_scalar_t,
          typename stat_accscalar_t, typename index_t>
void launch_backward_elemt(const Tensor& grad_output, const Tensor& input,
                           const Tensor& mean, const Tensor& invstd,
                           const std::optional<Tensor>& weight,
                           const Tensor& sum_dy, const Tensor& sum_dy_xmu,
                           const Tensor& count, Tensor& grad_input) {
    const Tensor input_reshaped = merge_features(input);
    const Tensor grad_reshaped = merge_features(grad_output);
    const std::vector<int64_t> out_shape = {input_reshaped.size(0),
                                            input_reshaped.size(1),
                                            input_reshaped.size(2)};
    grad_input = Tensor::empty(out_shape, input.dtype(), input.device());
    auto in_acc = bn_acc3<input_scalar_t, index_t>(input_reshaped);
    auto go_acc = bn_acc3<input_scalar_t, index_t>(grad_reshaped);
    auto gi_acc = bn_acc3<input_scalar_t, index_t>(grad_input);
    auto mean_acc = bn_acc_or_dummy<stat_accscalar_t, index_t>(
        std::make_optional(mean));
    auto invstd_acc = bn_acc_or_dummy<stat_accscalar_t, index_t>(
        std::make_optional(invstd));
    auto weight_acc = bn_acc_or_dummy<stat_scalar_t, index_t>(weight);
    auto sum_dy_acc = bn_acc_or_dummy<stat_accscalar_t, index_t>(
        std::make_optional(sum_dy));
    auto sum_dy_xmu_acc = bn_acc_or_dummy<stat_accscalar_t, index_t>(
        std::make_optional(sum_dy_xmu));
    cudaStream_t stream = getCurrentCUDAStream().stream();

    const int tf = pointwise_threads_x(in_acc.size(2));
    const int tb = pointwise_threads_y(tf);
    const dim3 blocks =
        pointwise_blocks(in_acc.size(1), in_acc.size(0), tb);
    const dim3 threads(static_cast<unsigned int>(tf),
                       static_cast<unsigned int>(tb));
    bn_backward_elemt_kernel<input_scalar_t, stat_scalar_t, stat_accscalar_t,
                             index_t>
        <<<blocks, threads, 0, stream>>>(
            in_acc, go_acc, mean_acc, invstd_acc, weight_acc, sum_dy_acc,
            sum_dy_xmu_acc, gi_acc, count.data_ptr<int32_t>(),
            static_cast<int>(count.numel()));
    check_bn_launch("batch_norm_backward_elemt");
    grad_input = grad_input.view(input.shape());
}

template <typename input_scalar_t, typename stat_scalar_t,
          typename stat_accscalar_t>
void backward_elemt_strided(const Tensor& grad_output, const Tensor& input,
                            const std::optional<Tensor>& weight,
                            const Tensor& mean, const Tensor& invstd,
                            const Tensor& sum_dy, const Tensor& sum_dy_xmu,
                            const Tensor& count, Tensor& grad_input) {
    const Tensor input_dense = input.contiguous();
    grad_input = Tensor::empty(input.shape(), input.dtype(), input.device());
    const BnStridedLayout layout = make_strided_layout(input, grad_input);
    const int threads = 256;
    const int blocks = static_cast<int>(
        bn_ceil_div(layout.numel, static_cast<int64_t>(threads)));
    cudaStream_t stream = getCurrentCUDAStream().stream();
    const stat_scalar_t* weight_p =
        (weight.has_value() && weight->defined()) ? weight->data_ptr<stat_scalar_t>()
                                                  : nullptr;
    bn_backward_elemt_strided_kernel<input_scalar_t, stat_scalar_t,
                                     stat_accscalar_t>
        <<<blocks, threads, 0, stream>>>(
            layout, grad_output.contiguous().data_ptr<input_scalar_t>(),
            input_dense.data_ptr<input_scalar_t>(),
            grad_input.data_ptr<input_scalar_t>(), weight_p,
            mean.data_ptr<stat_accscalar_t>(),
            invstd.data_ptr<stat_accscalar_t>(),
            sum_dy.data_ptr<stat_accscalar_t>(),
            sum_dy_xmu.data_ptr<stat_accscalar_t>(), count.data_ptr<int32_t>(),
            static_cast<int>(count.numel()));
    check_bn_launch("batch_norm_backward_elemt strided");
}

template <typename input_scalar_t, typename stat_scalar_t,
          typename stat_accscalar_t>
void launch_backward_elemt_channels_last(
        const Tensor& grad_output, const Tensor& input, const Tensor& mean,
        const Tensor& invstd, const std::optional<Tensor>& weight,
        const Tensor& sum_dy, const Tensor& sum_dy_xmu, const Tensor& count,
        Tensor& grad_input) {
    const int64_t stride = input.size(1);
    const int64_t reduction_size = input.numel() / std::max<int64_t>(stride, 1);
    grad_input = Tensor::empty_like(input);
    dim3 block;
    dim3 grid;
    flexible_launch_configs(reduction_size, stride, &block, &grid);
    const bool weight_defined = weight.has_value() && weight->defined();
    const stat_scalar_t* weight_ptr =
        weight_defined ? weight->data_ptr<stat_scalar_t>() : nullptr;
    cudaStream_t stream = getCurrentCUDAStream().stream();
    // The normalization factor comes from the element tally carried by the
    // count operand, so a distributed reduction keeps its own scale.
    bn_backward_elemt_channels_last_kernel<kBnElementsPerIter, input_scalar_t,
                                           stat_accscalar_t, stat_scalar_t>
        <<<grid, block, 0, stream>>>(
            grad_output.data_ptr<input_scalar_t>(),
            input.data_ptr<input_scalar_t>(), mean.data_ptr<stat_accscalar_t>(),
            invstd.data_ptr<stat_accscalar_t>(), weight_ptr,
            sum_dy.data_ptr<stat_accscalar_t>(),
            sum_dy_xmu.data_ptr<stat_accscalar_t>(),
            count.data_ptr<int32_t>(), grad_input.data_ptr<input_scalar_t>(),
            static_cast<int64_t>(count.numel()),
            static_cast<int>(reduction_size), static_cast<int>(stride));
    check_bn_launch("batch_norm_backward_elemt channels-last");
}

Tensor batch_norm_backward_elemt_cuda(
        const Tensor& grad_output, const Tensor& input, const Tensor& mean,
        const Tensor& invstd, const std::optional<Tensor>& weight,
        const Tensor& sum_dy, const Tensor& sum_dy_xmu, const Tensor& count) {
    // The per-plane normalization factor comes from the element tally carried
    // by the count operand on every layout path.
    TP_CHECK(mean.dtype() == invstd.dtype(),
             "mean and invstd need to have the same data types");
    const bool mixed = is_mixed_type(input, weight) ||
                       is_mixed_type(grad_output, weight);
    Tensor grad_input;
    if (choose_layout(input, grad_output) == Layout::ChannelsLast &&
        count.dtype() == DType::Int32) {
        TP_BN_DISPATCH_FLOATING(input.dtype(), "batch_norm_backward_elemt", {
            if (mixed) {
                launch_backward_elemt_channels_last<scalar_t, accscalar_t,
                                                   accscalar_t>(
                    grad_output, input, mean, invstd, weight, sum_dy,
                    sum_dy_xmu, count, grad_input);
            } else {
                launch_backward_elemt_channels_last<scalar_t, scalar_t,
                                                   accscalar_t>(
                    grad_output, input, mean, invstd, weight, sum_dy,
                    sum_dy_xmu, count, grad_input);
            }
        });
        return grad_input;
    }
    if (choose_layout(input, grad_output) == Layout::General) {
        TP_BN_DISPATCH_FLOATING(input.dtype(), "batch_norm_backward_elemt", {
            if (mixed) {
                backward_elemt_strided<scalar_t, accscalar_t, accscalar_t>(
                    grad_output, input, weight, mean, invstd, sum_dy,
                    sum_dy_xmu, count, grad_input);
            } else {
                backward_elemt_strided<scalar_t, scalar_t, accscalar_t>(
                    grad_output, input, weight, mean, invstd, sum_dy,
                    sum_dy_xmu, count, grad_input);
            }
        });
        return grad_input;
    }
    const bool use_32bit =
        input.numel() <= static_cast<int64_t>(std::numeric_limits<int32_t>::max());
    TP_BN_DISPATCH_FLOATING(input.dtype(), "batch_norm_backward_elemt", {
        if (mixed) {
            if (use_32bit) {
                launch_backward_elemt<scalar_t, accscalar_t, accscalar_t,
                                      int32_t>(grad_output, input, mean, invstd,
                                               weight, sum_dy, sum_dy_xmu, count,
                                               grad_input);
            } else {
                launch_backward_elemt<scalar_t, accscalar_t, accscalar_t,
                                      int64_t>(grad_output, input, mean, invstd,
                                               weight, sum_dy, sum_dy_xmu, count,
                                               grad_input);
            }
        } else {
            if (use_32bit) {
                launch_backward_elemt<scalar_t, scalar_t, accscalar_t,
                                      int32_t>(grad_output, input, mean, invstd,
                                               weight, sum_dy, sum_dy_xmu, count,
                                               grad_input);
            } else {
                launch_backward_elemt<scalar_t, scalar_t, accscalar_t,
                                      int64_t>(grad_output, input, mean, invstd,
                                               weight, sum_dy, sum_dy_xmu, count,
                                               grad_input);
            }
        }
    });
    return grad_input;
}

template <typename input_scalar_t, typename stat_scalar_t,
          typename stat_accscalar_t, typename index_t>
void launch_backward_elemt_scalar(const Tensor& grad_output, const Tensor& input,
                                  const Tensor& mean, const Tensor& invstd,
                                  const std::optional<Tensor>& weight,
                                  const Tensor& sum_dy, const Tensor& sum_dy_xmu,
                                  int64_t per_channel, Tensor& grad_input) {
    const Tensor input_reshaped = merge_features(input);
    const Tensor grad_reshaped = merge_features(grad_output);
    const std::vector<int64_t> out_shape = {input_reshaped.size(0),
                                            input_reshaped.size(1),
                                            input_reshaped.size(2)};
    grad_input = Tensor::empty(out_shape, input.dtype(), input.device());
    auto in_acc = bn_acc3<input_scalar_t, index_t>(input_reshaped);
    auto go_acc = bn_acc3<input_scalar_t, index_t>(grad_reshaped);
    auto gi_acc = bn_acc3<input_scalar_t, index_t>(grad_input);
    auto mean_acc = bn_acc_or_dummy<stat_accscalar_t, index_t>(
        std::make_optional(mean));
    auto invstd_acc = bn_acc_or_dummy<stat_accscalar_t, index_t>(
        std::make_optional(invstd));
    auto weight_acc = bn_acc_or_dummy<stat_scalar_t, index_t>(weight);
    auto sum_dy_acc = bn_acc_or_dummy<stat_accscalar_t, index_t>(
        std::make_optional(sum_dy));
    auto sum_dy_xmu_acc = bn_acc_or_dummy<stat_accscalar_t, index_t>(
        std::make_optional(sum_dy_xmu));
    cudaStream_t stream = getCurrentCUDAStream().stream();

    const int tf = pointwise_threads_x(in_acc.size(2));
    const int tb = pointwise_threads_y(tf);
    const dim3 blocks =
        pointwise_blocks(in_acc.size(1), in_acc.size(0), tb);
    const dim3 threads(static_cast<unsigned int>(tf),
                       static_cast<unsigned int>(tb));
    const stat_accscalar_t norm_fct =
        static_cast<stat_accscalar_t>(1) /
        static_cast<stat_accscalar_t>(per_channel);
    bn_backward_elemt_kernel<input_scalar_t, stat_scalar_t, stat_accscalar_t,
                             index_t>
        <<<blocks, threads, 0, stream>>>(
            in_acc, go_acc, mean_acc, invstd_acc, weight_acc, sum_dy_acc,
            sum_dy_xmu_acc, gi_acc, norm_fct);
    check_bn_launch("batch_norm_backward_elemt");
    grad_input = grad_input.view(input.shape());
}

Tensor batch_norm_backward_elemt_scalar_cuda(
        const Tensor& grad_output, const Tensor& input, const Tensor& mean,
        const Tensor& invstd, const std::optional<Tensor>& weight,
        const Tensor& sum_dy, const Tensor& sum_dy_xmu, int64_t per_channel) {
    if (choose_layout(input, grad_output) != Layout::Contiguous) {
        Tensor count = Tensor::full({1}, Scalar(per_channel), DType::Int32,
                                    input.device());
        return batch_norm_backward_elemt_cuda(
            grad_output, input, mean, invstd, weight, sum_dy, sum_dy_xmu, count);
    }
    TP_CHECK(mean.dtype() == invstd.dtype(),
             "mean and invstd need to have the same data types");
    const bool mixed = is_mixed_type(input, weight) ||
                       is_mixed_type(grad_output, weight);
    const bool use_32bit =
        input.numel() <= static_cast<int64_t>(std::numeric_limits<int32_t>::max());
    Tensor grad_input;
    TP_BN_DISPATCH_FLOATING(input.dtype(), "batch_norm_backward_elemt", {
        if (mixed) {
            if (use_32bit) {
                launch_backward_elemt_scalar<scalar_t, accscalar_t, accscalar_t,
                                             int32_t>(
                    grad_output, input, mean, invstd, weight, sum_dy,
                    sum_dy_xmu, per_channel, grad_input);
            } else {
                launch_backward_elemt_scalar<scalar_t, accscalar_t, accscalar_t,
                                             int64_t>(
                    grad_output, input, mean, invstd, weight, sum_dy,
                    sum_dy_xmu, per_channel, grad_input);
            }
        } else {
            if (use_32bit) {
                launch_backward_elemt_scalar<scalar_t, scalar_t, accscalar_t,
                                             int32_t>(
                    grad_output, input, mean, invstd, weight, sum_dy,
                    sum_dy_xmu, per_channel, grad_input);
            } else {
                launch_backward_elemt_scalar<scalar_t, scalar_t, accscalar_t,
                                             int64_t>(
                    grad_output, input, mean, invstd, weight, sum_dy,
                    sum_dy_xmu, per_channel, grad_input);
            }
        }
    });
    return grad_input;
}

}  // namespace batch_norm

namespace {

bool float32_or_absent(const std::optional<Tensor>& value) {
    return !value.has_value() || !value->defined() ||
           (value->dtype() == DType::Float32 && value->is_contiguous());
}

// The cuDNN forward routines serve float32 and float16 operands with float32
// parameters (cuDNN spatial batch norm fuses stats + affine transform in a
// single pass).  Backward keeps cuDNN for float32 and uses the native mixed-
// precision kernels for float16/bfloat16, which read the remembered float32
// (mean, invstd) directly without recomputing batch statistics.
bool cudnn_serves(const Tensor& input, const std::optional<Tensor>& weight,
                  const std::optional<Tensor>& bias,
                  const std::optional<Tensor>& running_mean,
                  const std::optional<Tensor>& running_var,
                  bool training,
                  double eps,
                  bool allow_fp16 = false) {
#ifdef USE_CUDNN
    const bool is_fp16 = input.dtype() == DType::Float16;
    const bool dtype_ok =
        input.dtype() == DType::Float32 || (allow_fp16 && is_fp16);
    if (!dtype_ok || input.dim() < 2 || input.dim() > 5 ||
        input.numel() <= 0 ||
        input.numel() >= std::numeric_limits<int32_t>::max() ||
        eps < CUDNN_BN_MIN_EPSILON ||
        !float32_or_absent(weight) || !float32_or_absent(bias) ||
        !float32_or_absent(running_mean) || !float32_or_absent(running_var)) {
        return false;
    }
    if (is_fp16) {
        const bool has_running = defined(running_mean) && defined(running_var);
        const bool no_running = !defined(running_mean) && !defined(running_var);
        const bool running_ok = has_running || (no_running && training);
        const bool batch_ok =
            training ? (input.size(0) <= 880801) : (input.size(0) <= 65535);
        const bool cl_ok =
            !is_channel_last_4d(input) || (input.size(1) % 4 == 0);
        if (input.dim() < 3 || !running_ok || !batch_ok || !cl_ok) {
            return false;
        }
    }
    return true;
#else
    (void)input; (void)weight; (void)bias; (void)running_mean; (void)running_var;
    (void)training; (void)eps; (void)allow_fp16;
    return false;
#endif
}

// The native kernels address dense and channels-last operands directly; any
// other arrangement is laid out densely first.
Tensor native_operand(const Tensor& t) {
    return batch_norm::choose_layout(t) == batch_norm::Layout::General
        ? t.contiguous() : t;
}

// Running statistics read as the per-channel mean and reciprocal standard
// deviation, in the accumulation type the native kernels take.
std::tuple<Tensor, Tensor> running_statistics(
        const Tensor& input, const std::optional<Tensor>& running_mean,
        const std::optional<Tensor>& running_var, double eps) {
    TP_CHECK(running_mean.has_value() && running_mean->defined() &&
                 running_var.has_value() && running_var->defined(),
             "batch_norm in evaluation mode requires running statistics");
    const DType acc = batch_norm::accumulate_dtype(input.dtype());
    Tensor mean = running_mean->to(acc);
    Tensor invstd = ops::rsqrt(running_var->to(acc) + Scalar(eps));
    return std::make_tuple(mean, invstd);
}

// Single-launch vectorized inference batch norm: fuses running-stat rsqrt,
// affine scale/shift precomputation (a = gamma * invstd, b = beta - mean * a),
// and 16-byte packet streaming so eval skips the 4 temp ops in
// running_statistics().
template <typename T, typename StatT, int kVec, bool Streaming>
__global__ void bn_eval_vec16_kernel(
    const T* __restrict__ in,
    T* __restrict__ out,
    const StatT* __restrict__ weight,
    const StatT* __restrict__ bias,
    const StatT* __restrict__ running_mean,
    const StatT* __restrict__ running_var,
    uint32_t total_c_vecs,
    uint32_t c_count,
    uint32_t spatial_vecs,
    detail::IntDividerU32 spatial_div,
    float eps) {
    const uint32_t c = blockIdx.y;
    const float g = weight ? static_cast<float>(weight[c]) : 1.0f;
    const float b0 = bias ? static_cast<float>(bias[c]) : 0.0f;
    const float m = static_cast<float>(running_mean[c]);
    const float inv = rsqrtf(static_cast<float>(running_var[c]) + eps);
    const float a = g * inv;
    const float b = b0 - m * a;
    const uint4* in_v = reinterpret_cast<const uint4*>(in);
    uint4* out_v = reinterpret_cast<uint4*>(out);
    const uint32_t stride = blockDim.x * gridDim.x;
    for (uint32_t idx = blockIdx.x * blockDim.x + threadIdx.x;
         idx < total_c_vecs; idx += stride) {
        const detail::DivModU32 dm = spatial_div.divmod(idx);
        const uint64_t off =
            (static_cast<uint64_t>(dm.div) * c_count + c) * spatial_vecs + dm.mod;
        union { uint4 u; T v[kVec]; } src, dst;
        src.u = Streaming ? tp_ldcs(in_v + off) : in_v[off];
#pragma unroll
        for (int k = 0; k < kVec; ++k) {
            dst.v[k] = static_cast<T>(fmaf(static_cast<float>(src.v[k]), a, b));
        }
        tp_stcs(out_v + off, dst.u);
    }
}

template <typename T, typename StatT>
void launch_bn_eval_vec16(
    const Tensor& input,
    Tensor& output,
    const std::optional<Tensor>& weight,
    const std::optional<Tensor>& bias,
    const Tensor& running_mean,
    const Tensor& running_var,
    double eps,
    uint32_t spatial_vecs,
    uint32_t total_c_vecs,
    cudaStream_t stream) {
    constexpr int kVec = 16 / static_cast<int>(sizeof(T));
    const StatT* wp = (weight.has_value() && weight->defined())
        ? weight->data_ptr<StatT>() : nullptr;
    const StatT* bp = (bias.has_value() && bias->defined())
        ? bias->data_ptr<StatT>() : nullptr;
    const uint32_t c_count = static_cast<uint32_t>(input.size(1));
    const detail::IntDividerU32 spatial_div(spatial_vecs);
    constexpr int kThreads = 256;
    const uint32_t raw_blocks = (total_c_vecs + kThreads - 1) / kThreads;
    const uint32_t blocks_x = raw_blocks < 1 ? 1u : (raw_blocks > 16u ? 16u : raw_blocks);
    const dim3 grid(blocks_x, c_count);
    static thread_local int cached_dev = -1;
    static thread_local int64_t cached_l2 = 0;
    const int dev = currentDevice();
    if (cached_dev != dev) {
        int l2 = 0;
        if (cudaDeviceGetAttribute(&l2, cudaDevAttrL2CacheSize, dev) != cudaSuccess) {
            cudaGetLastError();
            l2 = 0;
        }
        cached_dev = dev;
        cached_l2 = l2 > 0 ? static_cast<int64_t>(l2) : 0;
    }
    const bool streaming =
        cached_l2 > 0 &&
        input.numel() * (2 * static_cast<int64_t>(sizeof(T))) >= 4 * cached_l2;
    if (streaming) {
        bn_eval_vec16_kernel<T, StatT, kVec, true><<<grid, kThreads, 0, stream>>>(
            input.data_ptr<T>(), output.data_ptr<T>(), wp, bp,
            running_mean.data_ptr<StatT>(), running_var.data_ptr<StatT>(),
            total_c_vecs, c_count, spatial_vecs, spatial_div, static_cast<float>(eps));
    } else {
        bn_eval_vec16_kernel<T, StatT, kVec, false><<<grid, kThreads, 0, stream>>>(
            input.data_ptr<T>(), output.data_ptr<T>(), wp, bp,
            running_mean.data_ptr<StatT>(), running_var.data_ptr<StatT>(),
            total_c_vecs, c_count, spatial_vecs, spatial_div, static_cast<float>(eps));
    }
    check_cuda_launch("batch_norm_eval_vec16");
}

// Vectorized 128-bit training backward reduce + elementwise kernels for
// contiguous NCHW inputs.  Accumulates in float32 directly (avoiding the
// Half/BFloat16 truncation inside the scalar Float2 helper) and uses
// split-grid partial atomics when C alone under-fills the SMs.
__device__ __forceinline__ void bn_bwd_block_reduce2(float& s0, float& s1,
                                                     float* sm0, float* sm1) {
#if defined(USE_ROCM)
    constexpr unsigned long long kMask = 0xffffffffffffffffull;
#else
    constexpr unsigned kMask = 0xffffffffu;
#endif
    const int lane = static_cast<int>(threadIdx.x) & 31;
    const int wid = static_cast<int>(threadIdx.x) >> 5;
#pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1) {
        s0 += __shfl_down_sync(kMask, s0, offset);
        s1 += __shfl_down_sync(kMask, s1, offset);
    }
    if (lane == 0) {
        sm0[wid] = s0;
        sm1[wid] = s1;
    }
    __syncthreads();
    const int nw = static_cast<int>(blockDim.x >> 5);
    s0 = lane < nw ? sm0[lane] : 0.0f;
    s1 = lane < nw ? sm1[lane] : 0.0f;
#pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1) {
        s0 += __shfl_down_sync(kMask, s0, offset);
        s1 += __shfl_down_sync(kMask, s1, offset);
    }
}

template <typename T, typename StatT, int kVec, bool SplitAtomic, bool Streaming>
__global__ void bn_bwd_reduce_vec16_kernel(
    const T* __restrict__ input,
    const T* __restrict__ grad_output,
    const float* __restrict__ mean,
    const float* __restrict__ invstd,
    float* __restrict__ sum_dy_out,
    float* __restrict__ sum_dy_xmu_out,
    StatT* __restrict__ grad_weight,
    StatT* __restrict__ grad_bias,
    int32_t N, int32_t C, int32_t spatial_vecs) {
    __shared__ float sm0[16];
    __shared__ float sm1[16];
    const int32_t c = static_cast<int32_t>(blockIdx.x);
    const float m = mean[c];
    const uint4* x_v = reinterpret_cast<const uint4*>(input);
    const uint4* dy_v = reinterpret_cast<const uint4*>(grad_output);

    float s_dy = 0.0f;
    float s_dx = 0.0f;
    const int64_t plane_stride = static_cast<int64_t>(C) * spatial_vecs;
    for (int32_t n = static_cast<int32_t>(blockIdx.y); n < N;
         n += static_cast<int32_t>(gridDim.y)) {
        const int64_t base = static_cast<int64_t>(n) * plane_stride +
                             static_cast<int64_t>(c) * spatial_vecs;
        for (int32_t sv = static_cast<int32_t>(threadIdx.x); sv < spatial_vecs;
             sv += static_cast<int32_t>(blockDim.x)) {
            union { uint4 u; T v[kVec]; } xv, gv;
            xv.u = Streaming ? tp_ldcs(x_v + base + sv) : x_v[base + sv];
            gv.u = Streaming ? tp_ldcs(dy_v + base + sv) : dy_v[base + sv];
#pragma unroll
            for (int k = 0; k < kVec; ++k) {
                const float g = static_cast<float>(gv.v[k]);
                const float x = static_cast<float>(xv.v[k]);
                s_dy += g;
                s_dx += g * (x - m);
            }
        }
    }
    bn_bwd_block_reduce2(s_dy, s_dx, sm0, sm1);
    if (threadIdx.x == 0) {
        if constexpr (SplitAtomic) {
            atomicAdd(sum_dy_out + c, s_dy);
            atomicAdd(sum_dy_xmu_out + c, s_dx);
        } else {
            if (sum_dy_out) sum_dy_out[c] = s_dy;
            if (sum_dy_xmu_out) sum_dy_xmu_out[c] = s_dx;
            if (grad_bias) grad_bias[c] = static_cast<StatT>(s_dy);
            if (grad_weight) {
                grad_weight[c] = static_cast<StatT>(s_dx * invstd[c]);
            }
        }
    }
}

template <typename StatT>
__global__ void bn_bwd_reduce_finalize_kernel(
    int32_t C,
    const float* __restrict__ invstd,
    const float* __restrict__ sum_dy,
    const float* __restrict__ sum_dy_xmu,
    StatT* __restrict__ grad_weight,
    StatT* __restrict__ grad_bias) {
    const int32_t c = static_cast<int32_t>(blockIdx.x) * static_cast<int32_t>(blockDim.x) +
                      static_cast<int32_t>(threadIdx.x);
    if (c >= C) return;
    if (grad_bias) grad_bias[c] = static_cast<StatT>(sum_dy[c]);
    if (grad_weight) grad_weight[c] = static_cast<StatT>(sum_dy_xmu[c] * invstd[c]);
}

template <typename T, typename StatT, int kVec, bool Streaming>
__global__ void bn_bwd_elemt_vec16_kernel(
    const T* __restrict__ input,
    const T* __restrict__ grad_output,
    const float* __restrict__ mean,
    const float* __restrict__ invstd,
    const StatT* __restrict__ weight,
    const float* __restrict__ sum_dy,
    const float* __restrict__ sum_dy_xmu,
    T* __restrict__ grad_input,
    uint32_t total_c_vecs,
    uint32_t c_count,
    uint32_t spatial_vecs,
    detail::IntDividerU32 spatial_div,
    float norm_fct) {
    const uint32_t c = blockIdx.y;
    const float m_c = mean[c];
    const float m_dy_c = sum_dy[c] * norm_fct;
    const float inv_c = invstd[c];
    const float w_c = weight ? static_cast<float>(weight[c]) : 1.0f;
    const float factor_2_c = w_c * inv_c;
    const float factor_1_c = inv_c * inv_c * sum_dy_xmu[c] * norm_fct;
    const float bias_c = m_c * factor_1_c - m_dy_c;

    const uint4* in_v = reinterpret_cast<const uint4*>(input);
    const uint4* go_v = reinterpret_cast<const uint4*>(grad_output);
    uint4* gi_v = reinterpret_cast<uint4*>(grad_input);
    const uint32_t stride = blockDim.x * gridDim.x;
    for (uint32_t idx = blockIdx.x * blockDim.x + threadIdx.x;
         idx < total_c_vecs; idx += stride) {
        const detail::DivModU32 dm = spatial_div.divmod(idx);
        const uint64_t off =
            (static_cast<uint64_t>(dm.div) * c_count + c) * spatial_vecs + dm.mod;
        union { uint4 u; T v[kVec]; } xv, gv, ov;
        xv.u = Streaming ? tp_ldcs(in_v + off) : in_v[off];
        gv.u = Streaming ? tp_ldcs(go_v + off) : go_v[off];
#pragma unroll
        for (int k = 0; k < kVec; ++k) {
            const float dy = static_cast<float>(gv.v[k]);
            const float x = static_cast<float>(xv.v[k]);
            ov.v[k] = static_cast<T>(fmaf(-x, factor_1_c, dy + bias_c) * factor_2_c);
        }
        tp_stcs(gi_v + off, ov.u);
    }
}

inline int64_t bn_l2_cache_bytes() {
    static thread_local int cached_dev = -1;
    static thread_local int64_t cached_l2 = 0;
    const int dev = currentDevice();
    if (cached_dev != dev) {
        int l2 = 0;
        if (cudaDeviceGetAttribute(&l2, cudaDevAttrL2CacheSize, dev) != cudaSuccess) {
            cudaGetLastError();
            l2 = 0;
        }
        cached_dev = dev;
        cached_l2 = l2 > 0 ? static_cast<int64_t>(l2) : 0;
    }
    return cached_l2;
}

inline int bn_sm_count() {
    static thread_local int cached_dev = -1;
    static thread_local int cached_sms = 1;
    const int dev = currentDevice();
    if (cached_dev != dev) {
        int sms = 1;
        if (cudaDeviceGetAttribute(&sms, cudaDevAttrMultiProcessorCount, dev) != cudaSuccess) {
            cudaGetLastError();
            sms = 1;
        }
        cached_dev = dev;
        cached_sms = sms > 0 ? sms : 1;
    }
    return cached_sms;
}

template <typename T, typename StatT>
void launch_bn_bwd_reduce_vec16(
    const Tensor& input, const Tensor& grad_output,
    const Tensor& mean, const Tensor& invstd,
    const std::optional<Tensor>& weight,
    bool input_g, bool weight_g, bool bias_g,
    Tensor& sum_dy, Tensor& sum_dy_xmu,
    Tensor& grad_weight, Tensor& grad_bias,
    int32_t N, int32_t C, int32_t spatial_vecs,
    cudaStream_t stream) {
    constexpr int kVec = 16 / static_cast<int>(sizeof(T));
    const Device dev = input.device();
    const DType stat_dt = std::is_same_v<StatT, float> ? DType::Float32 : input.dtype();
    if (weight_g) grad_weight = Tensor::empty({C}, stat_dt, dev);
    if (bias_g) grad_bias = Tensor::empty({C}, stat_dt, dev);
    const int sms = bn_sm_count();
    int32_t splits = 1;
    // Skip split-atomic reduction on moderate channel counts (e.g. C=64 on 82
    // SMs) where 2x memset + atomicAdd + finalize launches outweigh the 22%
    // SM gap; keep splits for very narrow C or very large reductions.
    if (N >= 4 &&
        ((C < sms / 2 && static_cast<int64_t>(N) * spatial_vecs >= 2048) ||
         (C < 2 * sms && static_cast<int64_t>(N) * spatial_vecs >= 32768))) {
        splits = std::min<int32_t>(
            std::min<int32_t>(N, 8),
            std::max<int32_t>(2, (4 * sms + C - 1) / C));
    }
    const bool use_atomic = (splits > 1);
    if (input_g || use_atomic) {
        sum_dy = Tensor::empty({C}, DType::Float32, dev);
        sum_dy_xmu = Tensor::empty({C}, DType::Float32, dev);
    }
    const int64_t l2 = bn_l2_cache_bytes();
    const bool streaming =
        l2 > 0 &&
        input.numel() * (2 * static_cast<int64_t>(sizeof(T))) >= 4 * l2;
    const dim3 grid(static_cast<unsigned>(C), static_cast<unsigned>(splits));
    constexpr int kThreads = 256;
    StatT* gw_p = weight_g ? grad_weight.data_ptr<StatT>() : nullptr;
    StatT* gb_p = bias_g ? grad_bias.data_ptr<StatT>() : nullptr;
    float* sdy_p = sum_dy.defined() ? sum_dy.data_ptr<float>() : nullptr;
    float* sdx_p = sum_dy_xmu.defined() ? sum_dy_xmu.data_ptr<float>() : nullptr;
    if (use_atomic) {
        const cudaError_t err0 = cudaMemsetAsync(
            sdy_p, 0, static_cast<size_t>(C) * sizeof(float), stream);
        if (err0 != cudaSuccess) {
            TP_THROW(RuntimeError, std::string("batch_norm_bwd_reduce_vec16 memset: ") +
                                   cudaGetErrorString(err0));
        }
        const cudaError_t err1 = cudaMemsetAsync(
            sdx_p, 0, static_cast<size_t>(C) * sizeof(float), stream);
        if (err1 != cudaSuccess) {
            TP_THROW(RuntimeError, std::string("batch_norm_bwd_reduce_vec16 memset: ") +
                                   cudaGetErrorString(err1));
        }
        if (streaming) {
            bn_bwd_reduce_vec16_kernel<T, StatT, kVec, true, true><<<grid, kThreads, 0, stream>>>(
                input.data_ptr<T>(), grad_output.data_ptr<T>(),
                mean.data_ptr<float>(), invstd.data_ptr<float>(),
                sdy_p, sdx_p, nullptr, nullptr, N, C, spatial_vecs);
        } else {
            bn_bwd_reduce_vec16_kernel<T, StatT, kVec, true, false><<<grid, kThreads, 0, stream>>>(
                input.data_ptr<T>(), grad_output.data_ptr<T>(),
                mean.data_ptr<float>(), invstd.data_ptr<float>(),
                sdy_p, sdx_p, nullptr, nullptr, N, C, spatial_vecs);
        }
        check_cuda_launch("batch_norm_bwd_reduce_vec16");
        if (weight_g || bias_g) {
            const unsigned fg = static_cast<unsigned>((C + 255) / 256);
            bn_bwd_reduce_finalize_kernel<StatT><<<fg, 256, 0, stream>>>(
                C, invstd.data_ptr<float>(), sdy_p, sdx_p, gw_p, gb_p);
            check_cuda_launch("batch_norm_bwd_reduce_finalize");
        }
    } else {
        if (streaming) {
            bn_bwd_reduce_vec16_kernel<T, StatT, kVec, false, true><<<grid, kThreads, 0, stream>>>(
                input.data_ptr<T>(), grad_output.data_ptr<T>(),
                mean.data_ptr<float>(), invstd.data_ptr<float>(),
                sdy_p, sdx_p, gw_p, gb_p, N, C, spatial_vecs);
        } else {
            bn_bwd_reduce_vec16_kernel<T, StatT, kVec, false, false><<<grid, kThreads, 0, stream>>>(
                input.data_ptr<T>(), grad_output.data_ptr<T>(),
                mean.data_ptr<float>(), invstd.data_ptr<float>(),
                sdy_p, sdx_p, gw_p, gb_p, N, C, spatial_vecs);
        }
        check_cuda_launch("batch_norm_bwd_reduce_vec16");
    }
    if (!input_g) {
        sum_dy = Tensor();
        sum_dy_xmu = Tensor();
    }
}

bool try_batch_norm_bwd_reduce_vec16(
    const Tensor& grad_output, const Tensor& input,
    const Tensor& mean, const Tensor& invstd,
    const std::optional<Tensor>& weight,
    bool input_g, bool weight_g, bool bias_g,
    Tensor& sum_dy, Tensor& sum_dy_xmu,
    Tensor& grad_weight, Tensor& grad_bias) {
    if (!input.is_contiguous() || !grad_output.is_contiguous()) return false;
    if (input.dim() < 3 || input.dtype() != grad_output.dtype()) return false;
    const DType dt = input.dtype();
    if (dt != DType::Float16 && dt != DType::BFloat16 && dt != DType::Float32) {
        return false;
    }
    if (mean.dtype() != DType::Float32 || invstd.dtype() != DType::Float32) return false;
    if (!mean.is_contiguous() || !invstd.is_contiguous()) return false;
    const int64_t N = input.size(0);
    const int64_t C = input.size(1);
    if (N <= 0 || C <= 0 || C > 65535 || N > std::numeric_limits<int32_t>::max()) return false;
    if (mean.numel() != C || invstd.numel() != C) return false;
    const bool has_w = weight.has_value() && weight->defined();
    DType stat_dt = dt;
    if (has_w) {
        stat_dt = weight->dtype();
        if (stat_dt != dt && stat_dt != DType::Float32) return false;
        if (!weight->is_contiguous() || weight->numel() != C) return false;
    } else if (weight_g || bias_g) {
        return false;
    }
    const int64_t kVec = 16 / static_cast<int64_t>(input.itemsize());
    const int64_t spatial = input.numel() / (N * C);
    if (spatial <= 0 || (spatial % kVec) != 0) return false;
    const int64_t spatial_vecs = spatial / kVec;
    if (spatial_vecs > std::numeric_limits<int32_t>::max()) return false;
    const uintptr_t align_mask =
        reinterpret_cast<uintptr_t>(input.data_ptr()) |
        reinterpret_cast<uintptr_t>(grad_output.data_ptr());
    if ((align_mask & 15u) != 0) return false;
    const cudaStream_t stream = getCurrentCUDAStream().stream();
#define TP_BN_BWD_RED_DISPATCH(T, ST) \
    launch_bn_bwd_reduce_vec16<T, ST>( \
        input, grad_output, mean, invstd, weight, input_g, weight_g, bias_g, \
        sum_dy, sum_dy_xmu, grad_weight, grad_bias, \
        static_cast<int32_t>(N), static_cast<int32_t>(C), \
        static_cast<int32_t>(spatial_vecs), stream); \
    return true
    if (dt == DType::Float16) {
        if (stat_dt == DType::Float16) { TP_BN_BWD_RED_DISPATCH(Half, Half); }
        TP_BN_BWD_RED_DISPATCH(Half, float);
    } else if (dt == DType::BFloat16) {
        if (stat_dt == DType::BFloat16) { TP_BN_BWD_RED_DISPATCH(BFloat16, BFloat16); }
        TP_BN_BWD_RED_DISPATCH(BFloat16, float);
    } else {
        TP_BN_BWD_RED_DISPATCH(float, float);
    }
#undef TP_BN_BWD_RED_DISPATCH
}

template <typename T, typename StatT>
void launch_bn_bwd_elemt_vec16(
    const Tensor& input, const Tensor& grad_output,
    const Tensor& mean, const Tensor& invstd,
    const std::optional<Tensor>& weight,
    const Tensor& sum_dy, const Tensor& sum_dy_xmu,
    int64_t per_channel, Tensor& grad_input,
    uint32_t spatial_vecs, uint32_t total_c_vecs,
    cudaStream_t stream) {
    constexpr int kVec = 16 / static_cast<int>(sizeof(T));
    const StatT* wp = (weight.has_value() && weight->defined())
        ? weight->data_ptr<StatT>() : nullptr;
    const uint32_t c_count = static_cast<uint32_t>(input.size(1));
    const detail::IntDividerU32 spatial_div(spatial_vecs);
    constexpr int kThreads = 256;
    const uint32_t raw_blocks = (total_c_vecs + kThreads - 1) / kThreads;
    const uint32_t blocks_x = raw_blocks < 1 ? 1u : (raw_blocks > 16u ? 16u : raw_blocks);
    const dim3 grid(blocks_x, c_count);
    const float norm_fct = 1.0f / static_cast<float>(per_channel);
    const int64_t l2 = bn_l2_cache_bytes();
    const bool streaming =
        l2 > 0 &&
        input.numel() * (3 * static_cast<int64_t>(sizeof(T))) >= 4 * l2;
    if (streaming) {
        bn_bwd_elemt_vec16_kernel<T, StatT, kVec, true><<<grid, kThreads, 0, stream>>>(
            input.data_ptr<T>(), grad_output.data_ptr<T>(),
            mean.data_ptr<float>(), invstd.data_ptr<float>(), wp,
            sum_dy.data_ptr<float>(), sum_dy_xmu.data_ptr<float>(),
            grad_input.data_ptr<T>(), total_c_vecs, c_count, spatial_vecs,
            spatial_div, norm_fct);
    } else {
        bn_bwd_elemt_vec16_kernel<T, StatT, kVec, false><<<grid, kThreads, 0, stream>>>(
            input.data_ptr<T>(), grad_output.data_ptr<T>(),
            mean.data_ptr<float>(), invstd.data_ptr<float>(), wp,
            sum_dy.data_ptr<float>(), sum_dy_xmu.data_ptr<float>(),
            grad_input.data_ptr<T>(), total_c_vecs, c_count, spatial_vecs,
            spatial_div, norm_fct);
    }
    check_cuda_launch("batch_norm_bwd_elemt_vec16");
}

bool try_batch_norm_bwd_elemt_vec16(
    const Tensor& grad_output, const Tensor& input,
    const Tensor& mean, const Tensor& invstd,
    const std::optional<Tensor>& weight,
    const Tensor& sum_dy, const Tensor& sum_dy_xmu,
    int64_t per_channel, Tensor& grad_input) {
    if (!input.is_contiguous() || !grad_output.is_contiguous()) return false;
    if (input.dim() < 3 || input.dtype() != grad_output.dtype()) return false;
    const DType dt = input.dtype();
    if (dt != DType::Float16 && dt != DType::BFloat16 && dt != DType::Float32) {
        return false;
    }
    if (mean.dtype() != DType::Float32 || invstd.dtype() != DType::Float32 ||
        sum_dy.dtype() != DType::Float32 || sum_dy_xmu.dtype() != DType::Float32) {
        return false;
    }
    if (!mean.is_contiguous() || !invstd.is_contiguous() ||
        !sum_dy.is_contiguous() || !sum_dy_xmu.is_contiguous()) {
        return false;
    }
    const int64_t N = input.size(0);
    const int64_t C = input.size(1);
    if (N <= 0 || C <= 0 || C > 65535 || per_channel <= 0) return false;
    if (mean.numel() != C || invstd.numel() != C ||
        sum_dy.numel() != C || sum_dy_xmu.numel() != C) {
        return false;
    }
    const bool has_w = weight.has_value() && weight->defined();
    DType stat_dt = dt;
    if (has_w) {
        stat_dt = weight->dtype();
        if (stat_dt != dt && stat_dt != DType::Float32) return false;
        if (!weight->is_contiguous() || weight->numel() != C) return false;
    }
    const int64_t kVec = 16 / static_cast<int64_t>(input.itemsize());
    const int64_t spatial = input.numel() / (N * C);
    if (spatial <= 0 || (spatial % kVec) != 0) return false;
    const int64_t spatial_vecs = spatial / kVec;
    const int64_t total_c_vecs = N * spatial_vecs;
    if (spatial_vecs > std::numeric_limits<int32_t>::max() ||
        total_c_vecs > std::numeric_limits<int32_t>::max()) {
        return false;
    }
    const uintptr_t in_mask =
        reinterpret_cast<uintptr_t>(input.data_ptr()) |
        reinterpret_cast<uintptr_t>(grad_output.data_ptr());
    if ((in_mask & 15u) != 0) return false;
    grad_input = Tensor::empty_like(input);
    if ((reinterpret_cast<uintptr_t>(grad_input.data_ptr()) & 15u) != 0) {
        return false;
    }
    const cudaStream_t stream = getCurrentCUDAStream().stream();
#define TP_BN_BWD_EL_DISPATCH(T, ST) \
    launch_bn_bwd_elemt_vec16<T, ST>( \
        input, grad_output, mean, invstd, weight, sum_dy, sum_dy_xmu, \
        per_channel, grad_input, \
        static_cast<uint32_t>(spatial_vecs), \
        static_cast<uint32_t>(total_c_vecs), stream); \
    return true
    if (dt == DType::Float16) {
        if (stat_dt == DType::Float16) { TP_BN_BWD_EL_DISPATCH(Half, Half); }
        TP_BN_BWD_EL_DISPATCH(Half, float);
    } else if (dt == DType::BFloat16) {
        if (stat_dt == DType::BFloat16) { TP_BN_BWD_EL_DISPATCH(BFloat16, BFloat16); }
        TP_BN_BWD_EL_DISPATCH(BFloat16, float);
    } else {
        TP_BN_BWD_EL_DISPATCH(float, float);
    }
#undef TP_BN_BWD_EL_DISPATCH
}

bool try_batch_norm_eval_vec16(
    const Tensor& input,
    const std::optional<Tensor>& weight,
    const std::optional<Tensor>& bias,
    const std::optional<Tensor>& running_mean,
    const std::optional<Tensor>& running_var,
    double eps,
    Tensor& output) {
    if (!input.is_contiguous() || input.dim() < 3) return false;
    if (!defined(running_mean) || !defined(running_var)) return false;
    const DType dt = input.dtype();
    if (dt != DType::Float16 && dt != DType::BFloat16 && dt != DType::Float32) {
        return false;
    }
    const int64_t N = input.size(0);
    const int64_t C = input.size(1);
    if (N <= 0 || C <= 0 || C > 65535) return false;
    const Device dev = input.device();
    if (!running_mean->is_contiguous() || !running_var->is_contiguous()) return false;
    if (running_mean->device() != dev || running_var->device() != dev) return false;
    if (running_mean->numel() != C || running_var->numel() != C) return false;
    const DType st = running_mean->dtype();
    if (running_var->dtype() != st) return false;
    if (st != dt && st != DType::Float32) return false;
    if (defined(weight) && (!weight->is_contiguous() || weight->dtype() != st ||
                            weight->device() != dev || weight->numel() != C)) {
        return false;
    }
    if (defined(bias) && (!bias->is_contiguous() || bias->dtype() != st ||
                          bias->device() != dev || bias->numel() != C)) {
        return false;
    }
    const int64_t es = static_cast<int64_t>(input.itemsize());
    const int64_t kVec = 16 / es;
    const int64_t spatial = input.numel() / (N * C);
    if (spatial <= 0 || (spatial % kVec) != 0) return false;
    const int64_t spatial_vecs = spatial / kVec;
    const int64_t total_c_vecs = N * spatial_vecs;
    if (spatial_vecs > std::numeric_limits<int32_t>::max() ||
        total_c_vecs > std::numeric_limits<int32_t>::max()) {
        return false;
    }
    if ((reinterpret_cast<uintptr_t>(input.data_ptr()) & 15u) != 0) {
        return false;
    }
    output = Tensor::empty_like(input);
    if ((reinterpret_cast<uintptr_t>(output.data_ptr()) & 15u) != 0) {
        return false;
    }
    const cudaStream_t stream = getCurrentCUDAStream().stream();
#define TP_BN_EVAL_DISPATCH(T, STAT_T) \
    launch_bn_eval_vec16<T, STAT_T>( \
        input, output, weight, bias, *running_mean, *running_var, eps, \
        static_cast<uint32_t>(spatial_vecs), static_cast<uint32_t>(total_c_vecs), stream); \
    return true
    if (dt == DType::Float16) {
        if (st == DType::Float16) { TP_BN_EVAL_DISPATCH(Half, Half); }
        TP_BN_EVAL_DISPATCH(Half, float);
    } else if (dt == DType::BFloat16) {
        if (st == DType::BFloat16) { TP_BN_EVAL_DISPATCH(BFloat16, BFloat16); }
        TP_BN_EVAL_DISPATCH(BFloat16, float);
    } else {
        TP_BN_EVAL_DISPATCH(float, float);
    }
#undef TP_BN_EVAL_DISPATCH
}

}  // namespace

Tensor batch_norm_cuda(
    const Tensor& input,
    const std::optional<Tensor>& weight,
    const std::optional<Tensor>& bias,
    const std::optional<Tensor>& running_mean,
    const std::optional<Tensor>& running_var,
    bool training,
    double momentum,
    double eps) {
    if (!training) {
        Tensor eval_out;
        if (try_batch_norm_eval_vec16(input, weight, bias, running_mean,
                                      running_var, eps, eval_out)) {
            return eval_out;
        }
    }
#ifdef USE_CUDNN
    if (cudnn_serves(input, weight, bias, running_mean, running_var, training,
                     eps, /*allow_fp16=*/true)) {
        return batch_norm_cudnn(input, weight, bias, running_mean, running_var,
                                training, momentum, eps);
    }
#endif
    TP_CHECK(input.dim() >= 2, "batch_norm expects an input with a channel axis");
    const Tensor x = native_operand(input);
    Tensor mean;
    Tensor invstd;
    if (training) {
        // Batch statistics, folded into the running buffers and converted to
        // inverse standard deviation in one pass.
        std::tie(mean, invstd) = batch_norm::batch_norm_update_stats_invstd_cuda(
            x, running_mean, running_var, momentum, eps);
        // The backward asks for the same pair, so leave it keyed on the
        // operand it belongs to when a backward pass may follow.
        if (batch_norm_needs_grad(input, weight, bias)) {
            remember_batch_statistics(input, mean, invstd, eps);
        }
    } else {
        std::tie(mean, invstd) = running_statistics(x, running_mean, running_var, eps);
    }
    return batch_norm::batch_norm_elemt_cuda(x, weight, bias, mean, invstd, eps);
}

std::tuple<Tensor, Tensor, Tensor> batch_norm_backward_cuda(
    const Tensor& grad_output,
    const Tensor& input,
    const std::optional<Tensor>& weight,
    const std::optional<Tensor>& running_mean,
    const std::optional<Tensor>& running_var,
    bool training,
    double eps) {
#ifdef USE_CUDNN
    // Route qualifying contiguous NCHW Float32 training backward through the
    // native vec16 kernels instead of cuDNN (which pays descriptor setup and
    // slower reduction kernels on sm_86); channels-last and general shapes stay
    // on cuDNN.
    const bool f32_vec16_ok =
        training && grad_output.dtype() == DType::Float32 &&
        input.dtype() == DType::Float32 && !is_channel_last_4d(input) &&
        input.is_contiguous() && grad_output.is_contiguous() &&
        input.dim() >= 3 && input.size(0) > 0 && input.size(1) > 0 &&
        input.size(0) <= std::numeric_limits<int32_t>::max() &&
        input.size(1) <= 65535 &&
        ((input.numel() / (input.size(0) * input.size(1))) % 4 == 0) &&
        ((input.numel() / (input.size(0) * input.size(1))) / 4) <=
            std::numeric_limits<int32_t>::max() &&
        (((reinterpret_cast<uintptr_t>(input.data_ptr()) |
           reinterpret_cast<uintptr_t>(grad_output.data_ptr())) & 15u) == 0) &&
        (!defined(weight) ||
         (weight->dtype() == DType::Float32 && weight->is_contiguous() &&
          weight->numel() == input.size(1)));
    // cuDNN's backward differentiates through batch statistics, so it only
    // answers for training mode.
    if (training && grad_output.dtype() == DType::Float32 && !f32_vec16_ok &&
        cudnn_serves(input, weight, std::nullopt, running_mean, running_var,
                     training, eps, /*allow_fp16=*/false)) {
        return batch_norm_backward_cudnn(grad_output, input, weight, running_mean,
                                         running_var, training, eps);
    }
#endif
    TP_CHECK(grad_output.numel() == input.numel(),
             "batch_norm_backward expects a gradient matching the input");
    const Tensor x = native_operand(input);
    const Tensor dy = native_operand(grad_output);
    const bool has_weight = weight.has_value() && weight->defined();
    Tensor mean;
    Tensor invstd;
    if (training) {
        // The forward derived this pair and left it for this call; only a miss
        // reduces the operand again.
        if (!recall_batch_statistics(input, eps, mean, invstd)) {
            std::tie(mean, invstd) = batch_norm::batch_norm_stats_cuda(x, eps);
        }
    } else {
        std::tie(mean, invstd) = running_statistics(x, running_mean, running_var, eps);
    }
    Tensor sum_dy;
    Tensor sum_dy_xmu;
    Tensor grad_weight;
    Tensor grad_bias;
    const bool used_vec_reduce = try_batch_norm_bwd_reduce_vec16(
        dy, x, mean, invstd, weight, /*input_g=*/training,
        /*weight_g=*/has_weight, /*bias_g=*/has_weight,
        sum_dy, sum_dy_xmu, grad_weight, grad_bias);
    if (!used_vec_reduce) {
        std::tie(sum_dy, sum_dy_xmu, grad_weight, grad_bias) =
            batch_norm::batch_norm_backward_reduce_cuda(
                dy, x, mean, invstd, weight, /*input_g=*/training,
                /*weight_g=*/has_weight, /*bias_g=*/has_weight);
    }
    Tensor grad_input;
    if (training) {
        const int64_t per_channel = x.numel() / x.size(1);
        if (!try_batch_norm_bwd_elemt_vec16(
                dy, x, mean, invstd, weight, sum_dy, sum_dy_xmu,
                per_channel, grad_input)) {
            grad_input = batch_norm::batch_norm_backward_elemt_scalar_cuda(
                dy, x, mean, invstd, weight, sum_dy, sum_dy_xmu, per_channel);
        }
    } else {
        // With frozen statistics the normalization is an affine map per
        // channel and its input gradient is dy * weight * invstd.
        Tensor zero = Tensor::zeros({x.size(1)}, mean.dtype(), x.device());
        grad_input = batch_norm::batch_norm_elemt_cuda(
            dy, weight, std::nullopt, zero, invstd, eps);
    }
    if (!has_weight) {
        grad_weight = Tensor();
        grad_bias = Tensor();
    }
    return std::make_tuple(grad_input, grad_weight, grad_bias);
}

TENSORPLAY_LIBRARY_IMPL(CUDA, BatchNormKernels) {
    m.impl("batch_norm", batch_norm_cuda);
    m.impl("batch_norm_backward", batch_norm_backward_cuda);
    m.impl("batch_norm_stats", batch_norm::batch_norm_stats_cuda);
    m.impl("batch_norm_elemt", batch_norm::batch_norm_elemt_cuda);
    m.impl("batch_norm_elemt.out", batch_norm::batch_norm_elemt_cuda_out);
    m.impl("batch_norm_gather_stats",
           batch_norm::batch_norm_gather_stats_cuda);
    m.impl("batch_norm_gather_stats_with_counts",
           batch_norm::batch_norm_gather_stats_with_counts_cuda);
    m.impl("batch_norm_update_stats",
           batch_norm::batch_norm_update_stats_cuda);
    m.impl("batch_norm_backward_reduce",
           batch_norm::batch_norm_backward_reduce_cuda);
    m.impl("batch_norm_backward_elemt",
           batch_norm::batch_norm_backward_elemt_cuda);
}

namespace {


// Channel statistics for batch normalization: mean/variance over every
// dimension except the channel axis, collapsed to one value per channel.
std::tuple<Tensor, Tensor> batch_norm_channel_stats(const Tensor& input) {
    const int64_t C = input.size(1);
    std::vector<int64_t> reduce_dims;
    for (int64_t d = 0; d < input.dim(); ++d) {
        if (d != 1) reduce_dims.push_back(d);
    }
    Tensor mean = ops::mean(input, reduce_dims, true).reshape({C});
    Tensor var = ops::var(input, reduce_dims, 0, true).reshape({C});
    return std::make_tuple(mean, var);
}


// Broadcast a per-channel (C,) parameter into input's layout: channel values
// line up with dim 1, remaining dims broadcast.
Tensor expand_channel_param(const Tensor& param, const Tensor& like) {
    std::vector<int64_t> sizes(static_cast<size_t>(like.dim()), 1);
    sizes[1] = like.size(1);
    return param.reshape(sizes);
}


// Forward pass shared by the native_batch_norm spellings.  The public
// batch_norm kernel updates the caller's running buffers in place during
// training; when no buffers are supplied it works on internal scratch and
// leaves the (optional) statistics untouched.
std::tuple<Tensor, Tensor, Tensor> batch_norm_forward_impl(
        const Tensor& input, const std::optional<Tensor>& weight,
        const std::optional<Tensor>& bias,
        const std::optional<Tensor>& running_mean,
        const std::optional<Tensor>& running_var, bool training,
        double momentum, double eps) {
    Tensor out = ops::batch_norm(input, weight, bias, running_mean,
                                 running_var, training, momentum, eps);
    if (!training) {
        // Eval mode has no batch statistics to save.
        return std::make_tuple(out, Tensor(), Tensor());
    }
    Tensor mean;
    Tensor var;
    std::tie(mean, var) = batch_norm_channel_stats(input);
    Tensor invstd = ops::rsqrt(var + Scalar(eps));
    return std::make_tuple(out, mean, invstd);
}


// ---------------------------------------------------------------------------
// native_batch_norm family: the public batch_norm kernel plus the saved
// batch statistics (mean, reciprocal standard deviation) for training mode.
// ---------------------------------------------------------------------------

std::tuple<Tensor, Tensor, Tensor> interop_native_batch_norm_cuda(
        const Tensor& input, const std::optional<Tensor>& weight,
        const std::optional<Tensor>& bias,
        const std::optional<Tensor>& running_mean,
        const std::optional<Tensor>& running_var, bool training,
        double momentum, double eps) {
    return batch_norm_forward_impl(input, weight, bias, running_mean,
                                   running_var, training, momentum, eps);
}


std::tuple<Tensor, Tensor, Tensor> interop_native_batch_norm_out_cuda(
        const Tensor& input, const std::optional<Tensor>& weight,
        const std::optional<Tensor>& bias,
        const std::optional<Tensor>& running_mean,
        const std::optional<Tensor>& running_var, bool training,
        double momentum, double eps, Tensor& out, Tensor& save_mean,
        Tensor& save_invstd) {
    {
        auto __tp_result = batch_norm_forward_impl(
        input, weight, bias, running_mean, running_var, training, momentum,
        eps);
        write_out(out, std::get<0>(__tp_result));
        write_out(save_mean, std::get<1>(__tp_result));
        write_out(save_invstd, std::get<2>(__tp_result));
    }
    return std::make_tuple(out, save_mean, save_invstd);
}


std::tuple<Tensor, Tensor, Tensor> interop__native_batch_norm_legit_cuda(
        const Tensor& input, const std::optional<Tensor>& weight,
        const std::optional<Tensor>& bias, Tensor& running_mean,
        Tensor& running_var, bool training, double momentum, double eps) {
    return batch_norm_forward_impl(input, weight, bias, running_mean,
                                   running_var, training, momentum, eps);
}


std::tuple<Tensor, Tensor, Tensor> interop__native_batch_norm_legit_out_cuda(
        const Tensor& input, const std::optional<Tensor>& weight,
        const std::optional<Tensor>& bias, Tensor& running_mean,
        Tensor& running_var, bool training, double momentum, double eps,
        Tensor& out, Tensor& save_mean, Tensor& save_invstd) {
    {
        auto __tp_result = batch_norm_forward_impl(
        input, weight, bias, running_mean, running_var, training, momentum,
        eps);
        write_out(out, std::get<0>(__tp_result));
        write_out(save_mean, std::get<1>(__tp_result));
        write_out(save_invstd, std::get<2>(__tp_result));
    }
    return std::make_tuple(out, save_mean, save_invstd);
}


std::tuple<Tensor, Tensor, Tensor>
interop__native_batch_norm_legit_no_stats_cuda(
        const Tensor& input, const std::optional<Tensor>& weight,
        const std::optional<Tensor>& bias, bool training, double momentum,
        double eps) {
    // No running statistics to maintain: the kernel runs on internal scratch.
    return batch_norm_forward_impl(input, weight, bias, std::nullopt,
                                   std::nullopt, training, momentum, eps);
}


std::tuple<Tensor, Tensor, Tensor>
interop__native_batch_norm_legit_no_stats_out_cuda(
        const Tensor& input, const std::optional<Tensor>& weight,
        const std::optional<Tensor>& bias, bool training, double momentum,
        double eps, Tensor& out, Tensor& save_mean, Tensor& save_invstd) {
    std::tie(out, save_mean, save_invstd) = batch_norm_forward_impl(
        input, weight, bias, std::nullopt, std::nullopt, training, momentum,
        eps);
    return std::make_tuple(out, save_mean, save_invstd);
}


std::tuple<Tensor, Tensor, Tensor, Tensor> interop__batch_norm_with_update_cuda(
        const Tensor& input, const std::optional<Tensor>& weight,
        const std::optional<Tensor>& bias, Tensor& running_mean,
        Tensor& running_var, double momentum, double eps) {
    Tensor out;
    Tensor save_mean;
    Tensor save_invstd;
    std::tie(out, save_mean, save_invstd) = batch_norm_forward_impl(
        input, weight, bias, running_mean, running_var, true, momentum, eps);
    // The fourth slot is an opaque reserve buffer nothing consumes here.
    Tensor reserve;
    return std::make_tuple(out, save_mean, save_invstd, reserve);
}


std::tuple<Tensor, Tensor, Tensor, Tensor> interop__batch_norm_no_update_cuda(
        const Tensor& input, const std::optional<Tensor>& weight,
        const std::optional<Tensor>& bias,
        const std::optional<Tensor>& running_mean,
        const std::optional<Tensor>& running_var, double momentum,
        double eps) {
    // Evaluation-style normalization with the running statistics, which are
    // read but never updated; the fourth output is the (empty) reserve.
    TP_CHECK(running_mean.has_value() && running_mean->defined(),
             "running_mean must be defined in evaluation mode");
    TP_CHECK(running_var.has_value() && running_var->defined(),
             "running_var must be defined in evaluation mode");
    auto result = batch_norm_forward_impl(input, weight, bias, running_mean,
                                          running_var, false, momentum, eps);
    // Evaluation keeps no batch statistics: the saved values are empty.
    Tensor save_mean = Tensor::empty({0}, input.dtype(), input.device());
    Tensor save_var = Tensor::empty({0}, input.dtype(), input.device());
    Tensor reserve = Tensor::empty({0}, DType::UInt8, input.device());
    return std::make_tuple(std::get<0>(result), save_mean, save_var, reserve);
}

} // namespace

TENSORPLAY_LIBRARY_IMPL(CUDA, BatchNormInterop) {
    // batch normalization family
    m.impl("native_batch_norm", interop_native_batch_norm_cuda);
    m.impl("native_batch_norm.out", interop_native_batch_norm_out_cuda);
    m.impl("_native_batch_norm_legit", interop__native_batch_norm_legit_cuda);
    m.impl("_native_batch_norm_legit.out", interop__native_batch_norm_legit_out_cuda);
    m.impl("_native_batch_norm_legit.no_stats", interop__native_batch_norm_legit_no_stats_cuda);
    m.impl("_native_batch_norm_legit.no_stats_out", interop__native_batch_norm_legit_no_stats_out_cuda);
    m.impl("_batch_norm_with_update", interop__batch_norm_with_update_cuda);
    m.impl("_batch_norm_no_update", interop__batch_norm_no_update_cuda);
}

}
}
