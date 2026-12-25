// Reduction CUDA kernels: the sum family.
#include "ReduceKernels.cuh"
#include "ReduceSumProdDecl.cuh"

#include <vector>

namespace tensorplay {
namespace cuda {

Tensor sum_dim_kernel(const Tensor& self, const std::vector<int64_t>& dim, bool keepdim, DType dtype) {
    DType out_dtype = dtype;
    if (out_dtype == DType::Undefined) {
        out_dtype = isIntegralType(self.dtype(), true) ? DType::Int64 : self.dtype();
    }
    if ((self.dtype() == DType::Float16 || self.dtype() == DType::BFloat16) &&
        out_dtype == DType::Float32) {
        return sum_kernel_float_half(self, dim, keepdim, out_dtype);
    }
    if (self.dtype() == DType::ComplexHalf || self.dtype() == DType::BComplex32) {
        return sum_kernel_signed_int_complex(self, dim, keepdim, out_dtype);
    }
    Tensor input = self.dtype() != out_dtype ? self.to(out_dtype) : self;
    switch (input.dtype()) {
        case DType::Float32:
        case DType::Float64:
        case DType::Float16:
        case DType::BFloat16:
            return sum_kernel_float_half(input, dim, keepdim, out_dtype);
        case DType::Int8:
        case DType::Int16:
        case DType::Int32:
        case DType::Int64:
        case DType::ComplexFloat:
        case DType::ComplexDouble:
            return sum_kernel_signed_int_complex(input, dim, keepdim, out_dtype);
        case DType::UInt8:
        case DType::UInt16:
        case DType::UInt32:
        case DType::UInt64:
        case DType::Bool:
            return sum_kernel_unsigned_int_bool(input, dim, keepdim, out_dtype);
        default:
            TP_THROW(NotImplementedError, "CUDA reduction: unsupported dtype");
    }
}

Tensor sum_kernel(const Tensor& self, DType dtype) {
    return sum_dim_kernel(self, {}, false, dtype);
}

TENSORPLAY_LIBRARY_IMPL(CUDA, ReduceSumProdKernels) {
    m.impl("sum", sum_kernel);
    m.impl("sum.dim_IntList", sum_dim_kernel);
}

}  // namespace cuda
}  // namespace tensorplay
