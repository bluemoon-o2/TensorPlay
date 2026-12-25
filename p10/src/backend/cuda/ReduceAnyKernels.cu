// Reduction CUDA kernels: the any predicate.
#include "ReduceKernels.cuh"
#include "ReduceLogicDecl.cuh"

namespace tensorplay {
namespace cuda {

Tensor any_dim_kernel(const Tensor& self, const std::vector<int64_t>& dim, bool keepdim) {
    switch (self.dtype()) {
        case DType::Float32:
        case DType::Float64:
        case DType::Float16:
        case DType::BFloat16:
        case DType::ComplexHalf:
        case DType::ComplexFloat:
        case DType::ComplexDouble:
        case DType::BComplex32:
            return any_kernel_float_complex(self, dim, keepdim);
        case DType::Int8:
        case DType::Int16:
        case DType::Int32:
        case DType::Int64:
            return any_kernel_signed_int(self, dim, keepdim);
        case DType::UInt8:
        case DType::UInt16:
        case DType::UInt32:
        case DType::UInt64:
        case DType::Bool:
            return any_kernel_unsigned_int_bool(self, dim, keepdim);
        default:
            TP_THROW(NotImplementedError, "CUDA reduction: unsupported dtype");
    }
}

Tensor any_dim_int_kernel(const Tensor& self, int64_t dim, bool keepdim) {
    return any_dim_kernel(self, std::vector<int64_t>{dim}, keepdim);
}

Tensor any_kernel(const Tensor& self) {
    return any_dim_kernel(self, {}, false);
}

TENSORPLAY_LIBRARY_IMPL(CUDA, ReduceLogicKernels) {
    m.impl("any", any_kernel);
    m.impl("any.dim", any_dim_int_kernel);
}

} // namespace cuda
} // namespace tensorplay
