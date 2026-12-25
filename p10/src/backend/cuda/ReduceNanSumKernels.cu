// Reduction CUDA kernels: the NaN-skipping sum.
#include "ReduceKernels.cuh"
#include "ReduceSumProdDecl.cuh"

#include <vector>

namespace tensorplay {
namespace cuda {

Tensor nansum_dim_kernel(const Tensor& self, const std::vector<int64_t>& dim,
                         bool keepdim, DType dtype) {
    DType out_dtype = dtype;
    if (out_dtype == DType::Undefined) {
        out_dtype = isFloatingOrComplexType(self.dtype()) ? self.dtype() : DType::Int64;
    }
    if ((self.dtype() == DType::Float16 || self.dtype() == DType::BFloat16) &&
        out_dtype == DType::Float32) {
        return nansum_kernel_float_half(self, dim, keepdim, out_dtype);
    }
    if (self.dtype() == DType::ComplexHalf || self.dtype() == DType::BComplex32) {
        return nansum_kernel_signed_int_complex(self, dim, keepdim, out_dtype);
    }
    Tensor input = self.dtype() == out_dtype ? self : self.to(out_dtype);
    switch (input.dtype()) {
        case DType::Float32:
        case DType::Float64:
        case DType::Float16:
        case DType::BFloat16:
            return nansum_kernel_float_half(input, dim, keepdim, out_dtype);
        case DType::Int8:
        case DType::Int16:
        case DType::Int32:
        case DType::Int64:
        case DType::ComplexFloat:
        case DType::ComplexDouble:
            return nansum_kernel_signed_int_complex(input, dim, keepdim, out_dtype);
        case DType::UInt8:
        case DType::UInt16:
        case DType::UInt32:
        case DType::UInt64:
        case DType::Bool:
            return nansum_kernel_unsigned_int_bool(input, dim, keepdim, out_dtype);
        default:
            TP_THROW(NotImplementedError, "CUDA reduction: unsupported dtype");
    }
}

Tensor nansum_cuda2(const Tensor& self, const std::vector<int64_t>& dim_in, bool keepdim) {
    return nansum_dim_kernel(self, dim_in, keepdim, DType::Undefined);
}

TENSORPLAY_LIBRARY_IMPL(CUDA, ReduceSumProdKernels) {
    m.impl("nansum", nansum_cuda2);
}

}  // namespace cuda
}  // namespace tensorplay
