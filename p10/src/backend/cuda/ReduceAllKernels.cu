// Reduction CUDA kernels: the all predicate.
#include "ReduceKernels.cuh"
#include "ReduceLogicDecl.cuh"

namespace tensorplay {
namespace cuda {

Tensor all_dim_kernel(const Tensor& self, const std::vector<int64_t>& dim, bool keepdim) {
    switch (self.dtype()) {
        case DType::Float32:
        case DType::Float64:
        case DType::Float16:
        case DType::BFloat16:
        case DType::ComplexHalf:
        case DType::ComplexFloat:
        case DType::ComplexDouble:
        case DType::BComplex32:
            return all_kernel_float_complex(self, dim, keepdim);
        case DType::Int8:
        case DType::Int16:
        case DType::Int32:
        case DType::Int64:
            return all_kernel_signed_int(self, dim, keepdim);
        case DType::UInt8:
        case DType::UInt16:
        case DType::UInt32:
        case DType::UInt64:
        case DType::Bool:
            return all_kernel_unsigned_int_bool(self, dim, keepdim);
        default:
            TP_THROW(NotImplementedError, "CUDA reduction: unsupported dtype");
    }
}

Tensor all_dim_int_kernel(const Tensor& self, int64_t dim, bool keepdim) {
    return all_dim_kernel(self, std::vector<int64_t>{dim}, keepdim);
}

Tensor all_kernel(const Tensor& self) {
    return all_dim_kernel(self, {}, false);
}

TENSORPLAY_LIBRARY_IMPL(CUDA, ReduceLogicKernels) {
    m.impl("all", all_kernel);
    m.impl("all.dim", all_dim_int_kernel);
}

} // namespace cuda
} // namespace tensorplay
