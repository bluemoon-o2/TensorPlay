#include "ReduceKernels.cuh"
#include "ReduceMomentDecl.cuh"

#include "QuantTensorOperators.h"

#include <vector>

namespace tensorplay {
namespace cuda {

std::tuple<Tensor, Tensor> std_mean_dim_kernel(
        const Tensor& self, const std::vector<int64_t>& dim,
        int64_t correction, bool keepdim);

namespace {

Tensor dispatch_welford_float(
        const Tensor& self, const std::vector<int64_t>& dim, bool keepdim,
        int64_t correction, bool take_sqrt) {
    switch (self.dtype()) {
        case DType::Float32:
            return welford_kernel_float32(self, dim, keepdim, correction, take_sqrt);
        case DType::Float64:
            return welford_kernel_float64(self, dim, keepdim, correction, take_sqrt);
        case DType::Float16:
            return welford_kernel_float16(self, dim, keepdim, correction, take_sqrt);
        case DType::BFloat16:
            return welford_kernel_bfloat16(self, dim, keepdim, correction, take_sqrt);
        default:
            TP_THROW(NotImplementedError, "CUDA reduction: floating dtype required");
    }
}

std::tuple<Tensor, Tensor> dispatch_welford_var_mean_float(
        const Tensor& self, const std::vector<int64_t>& dim, bool keepdim,
        int64_t correction, bool take_sqrt) {
    switch (self.dtype()) {
        case DType::Float32:
            return welford_var_mean_kernel_float32(self, dim, keepdim, correction, take_sqrt);
        case DType::Float64:
            return welford_var_mean_kernel_float64(self, dim, keepdim, correction, take_sqrt);
        case DType::Float16:
            return welford_var_mean_kernel_float16(self, dim, keepdim, correction, take_sqrt);
        case DType::BFloat16:
            return welford_var_mean_kernel_bfloat16(self, dim, keepdim, correction, take_sqrt);
        default:
            TP_THROW(NotImplementedError, "CUDA reduction: floating dtype required");
    }
}

std::tuple<Tensor, Tensor> var_mean_cuda(const Tensor& self, const std::vector<int64_t>& dim,
                                         bool unbiased, bool keepdim) {
    return var_mean_dim_kernel(self, dim, unbiased ? 1 : 0, keepdim);
}

std::tuple<Tensor, Tensor> std_mean_cuda(const Tensor& self, const std::vector<int64_t>& dim,
                                         bool unbiased, bool keepdim) {
    return std_mean_dim_kernel(self, dim, unbiased ? 1 : 0, keepdim);
}

} // namespace

Tensor var_dim_kernel(const Tensor& self, const std::vector<int64_t>& dim, int64_t correction, bool keepdim) {
    if (isComplexType(self.dtype())) {
        Tensor real = tensorplay::tpx::ops::real(self);
        Tensor imag = tensorplay::tpx::ops::imag(self);
        return var_dim_kernel(real, dim, correction, keepdim) +
               var_dim_kernel(imag, dim, correction, keepdim);
    }
    return dispatch_welford_float(self, dim, keepdim, correction, false);
}

std::tuple<Tensor, Tensor> var_mean_dim_kernel(
        const Tensor& self, const std::vector<int64_t>& dim,
        int64_t correction, bool keepdim) {
    if (isComplexType(self.dtype())) {
        return {var_dim_kernel(self, dim, correction, keepdim),
                mean_dim_kernel(self, dim, keepdim, DType::Undefined)};
    }
    return dispatch_welford_var_mean_float(self, dim, keepdim, correction, false);
}

std::tuple<Tensor, Tensor> std_mean_dim_kernel(
        const Tensor& self, const std::vector<int64_t>& dim,
        int64_t correction, bool keepdim) {
    if (isComplexType(self.dtype())) {
        return {var_dim_kernel(self, dim, correction, keepdim).sqrt(),
                mean_dim_kernel(self, dim, keepdim, DType::Undefined)};
    }
    return dispatch_welford_var_mean_float(self, dim, keepdim, correction, true);
}

Tensor var_kernel(const Tensor& self, int64_t correction) {
    return var_dim_kernel(self, {}, correction, false);
}

Tensor std_dim_kernel(const Tensor& self, const std::vector<int64_t>& dim, int64_t correction, bool keepdim) {
    if (isQuantizedType(self.dtype())) return quantized::moment(self, dim, keepdim, true, correction);

    if (isComplexType(self.dtype())) {
        return var_dim_kernel(self, dim, correction, keepdim).sqrt();
    }
    return dispatch_welford_float(self, dim, keepdim, correction, true);
}

Tensor std_kernel(const Tensor& self, int64_t correction) {
    if (isQuantizedType(self.dtype())) return quantized::moment(self, {}, false, true, correction);

    if (isComplexType(self.dtype())) {
        return var_kernel(self, correction).sqrt();
    }
    return std_dim_kernel(self, {}, correction, false);
}

TENSORPLAY_LIBRARY_IMPL(CUDA, ReduceMomentKernels) {
    m.impl("var_mean", var_mean_cuda);
    m.impl("std_mean", std_mean_cuda);
    m.impl("var", var_kernel);
    m.impl("var.dim", var_dim_kernel);
    m.impl("std", std_kernel);
    m.impl("std.dim", std_dim_kernel);
}

} // namespace cuda
} // namespace tensorplay
