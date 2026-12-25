#include "ReduceKernels.cuh"
#include "ReduceNormDecl.cuh"
#include "OutWrite.h"

namespace tensorplay {
namespace cuda {

namespace {

Tensor dispatch_norm_float(const Tensor& self, const std::vector<int64_t>& dim,
                           double p, bool keepdim, bool try_fast_global) {
    switch (self.dtype()) {
        case DType::Float32:
            return norm_kernel_float32(self, dim, p, keepdim, try_fast_global);
        case DType::Float64:
            return norm_kernel_float64(self, dim, p, keepdim, try_fast_global);
        case DType::Float16:
            return norm_kernel_float16(self, dim, p, keepdim, try_fast_global);
        case DType::BFloat16:
            return norm_kernel_bfloat16(self, dim, p, keepdim, try_fast_global);
        default:
            TP_THROW(NotImplementedError, "CUDA reduction: floating dtype required");
    }
}

} // namespace

Tensor norm_global_kernel(const Tensor& self, double p) {
    if (isComplexType(self.dtype())) {
        Tensor areal = self.abs();
        return norm_global_kernel(areal, p);
    }
    const bool dense_storage =
        self.is_contiguous() ||
        (self.dim() == 2 && self.stride(0) == 1 &&
         self.stride(1) == self.size(0));
    const bool try_fast_global = (p == 2.0 && dense_storage);
    return dispatch_norm_float(self, {}, p, false, try_fast_global);
}

Tensor norm_dim_kernel(const Tensor& self, const std::vector<int64_t>& dim, double p, bool keepdim) {
    if (isComplexType(self.dtype())) {
        Tensor areal = self.abs();
        return norm_dim_kernel(areal, dim, p, keepdim);
    }
    return dispatch_norm_float(self, dim, p, keepdim, false);
}

Tensor frobenius_norm_dim_kernel(const Tensor& self,
                                 const std::vector<int64_t>& dim,
                                 bool keepdim) {
    if (dim.size() > 2) {
        TP_THROW(ValueError, "frobenius_norm: Expected at most 2 dimensions, but got ",
                 dim.size(), " dimensions instead");
    }
    return norm_dim_kernel(self, dim, 2.0, keepdim);
}

Tensor& frobenius_norm_out_kernel(const Tensor& self,
                                  const std::vector<int64_t>& dim,
                                  bool keepdim, Tensor& out) {
    write_out(out, frobenius_norm_dim_kernel(self, dim, keepdim));
    return out;
}

TENSORPLAY_LIBRARY_IMPL(CUDA, ReduceNormKernels) {
    m.impl("norm", norm_global_kernel);
    m.impl("norm.dim", norm_dim_kernel);
    m.impl("frobenius_norm.dim", frobenius_norm_dim_kernel);
    m.impl("frobenius_norm.out", frobenius_norm_out_kernel);
}

} // namespace cuda
} // namespace tensorplay
