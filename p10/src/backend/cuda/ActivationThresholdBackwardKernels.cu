// Activation kernels: the threshold gradient.
#include "QuantTensorOperators.h"
#include "OpsPointwiseCommon.cuh"
#include "OpsPointwiseFunctors.cuh"
#include "PointwiseCommon.cuh"
#include "Tensor.h"
#include "Dispatcher.h"
#include "CUDARuntime.h"
#include "CUDAContext.h"
#include "Exception.h"
#include "CUDAComplex.cuh"
#include "CUDALoops.cuh"
#include "PackedPointwise.cuh"
#include "CUDNNUtils.h"
#ifdef USE_CUDNN
#include <cudnn.h>
#endif
#include <type_traits>
#include <limits>
#include "OutWrite.h"

namespace tensorplay {
namespace cuda {

template <typename T>
inline void run_threshold_backward_iter(TensorIteratorBase& iter, T threshold) {
    gpu_kernel(iter, [threshold] __host__ __device__(T output_value, T grad_value) -> T {
        return output_value <= threshold ? T(0) : grad_value;
    });
}

template <typename T>
inline void launch_threshold_backward_fast(const Tensor& output_cast,
                                           const Tensor& grad_output,
                                           Tensor& grad_input,
                                           T threshold) {
    if constexpr (std::is_same_v<T, Half> || std::is_same_v<T, BFloat16>) {
        const float thr_f = static_cast<float>(threshold);
        if (packed_pointwise_destination(output_cast, grad_output, grad_input)) {
            launch_packed_binary(
                output_cast, grad_output, grad_input,
                [thr_f] __host__ __device__(T o, T g) -> T {
                    return static_cast<float>(o) <= thr_f ? static_cast<T>(0.0f) : g;
                });
            return;
        }
    } else if (packed_pointwise_destination(output_cast, grad_output, grad_input)) {
        launch_packed_binary(
            output_cast, grad_output, grad_input,
            [threshold] __host__ __device__(T o, T g) -> T {
                return o <= threshold ? T(0) : g;
            });
        return;
    }
    TensorIterator iter = TensorIteratorConfig()
        .set_check_mem_overlap(false)
        .check_all_same_dtype(true)
        .resize_outputs(false)
        .add_output(grad_input)
        .add_const_input(output_cast)
        .add_const_input(grad_output)
        .build();
    run_threshold_backward_iter<T>(iter, threshold);
}

Tensor threshold_backward_kernel(const Tensor& grad_output, const Tensor& output, const Scalar& threshold) {
    if (grad_output.numel() != output.numel()) {
        TP_THROW(RuntimeError, "threshold_backward: grad_output and output must have same size");
    }

    if (grad_output.dtype() != DType::Float32 &&
        grad_output.dtype() != DType::Float64 &&
        grad_output.dtype() != DType::Float16 &&
        grad_output.dtype() != DType::BFloat16) {
        TP_THROW(NotImplementedError,
                 "threshold_backward: only float32/float64/fp16/bf16 supported");
    }

    Tensor grad_input = Tensor::empty_like(
        grad_output, DType::Undefined, grad_output.device());
    if (grad_input.numel() == 0) return grad_input;
    Tensor output_cast = output.dtype() == grad_output.dtype()
        ? output
        : output.to(grad_output.dtype());
    switch (grad_output.dtype()) {
        case DType::Float32:
            launch_threshold_backward_fast<float>(
                output_cast, grad_output, grad_input, threshold.to<float>());
            break;
        case DType::Float64:
            launch_threshold_backward_fast<double>(
                output_cast, grad_output, grad_input, threshold.to<double>());
            break;
        case DType::Float16:
            launch_threshold_backward_fast<Half>(
                output_cast, grad_output, grad_input, threshold.to<Half>());
            break;
        case DType::BFloat16:
            launch_threshold_backward_fast<BFloat16>(
                output_cast, grad_output, grad_input, threshold.to<BFloat16>());
            break;
        default:
            TP_THROW(NotImplementedError,
                     "threshold_backward: only float32/float64/fp16/bf16 supported");
    }

    return grad_input;
}

TENSORPLAY_LIBRARY_IMPL(CUDA, ActivationKernels) {
    m.impl("threshold_backward", threshold_backward_kernel);
}

}  // namespace cuda
}  // namespace tensorplay
