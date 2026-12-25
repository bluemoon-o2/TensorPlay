#include "ReduceKernels.cuh"
#include "ReduceExtremaDecl.cuh"

#include "QuantTensorOperators.h"

namespace tensorplay {
namespace cuda {

Tensor amin_dim_kernel(const Tensor& self, const std::vector<int64_t>& dim,
                       bool keepdim) {
    switch (self.dtype()) {
        case DType::Float32:
        case DType::Float64:
            return min_values_kernel_float(self, dim, keepdim);
        case DType::Float16:
        case DType::BFloat16:
            return min_values_kernel_half(self, dim, keepdim);
        case DType::Int8:
        case DType::Int16:
        case DType::Int32:
        case DType::Int64:
            return min_values_kernel_signed_int(self, dim, keepdim);
        case DType::UInt8:
        case DType::UInt16:
        case DType::UInt32:
        case DType::UInt64:
        case DType::Bool:
            return min_values_kernel_unsigned_int_bool(self, dim, keepdim);
        default:
            TP_THROW(NotImplementedError, "CUDA reduction: unsupported dtype");
    }
}

// Min
std::tuple<Tensor, Tensor> min_dim_kernel(const Tensor& self, int64_t dim0, bool keepdim) {
    if (isQuantizedType(self.dtype())) return quantized::extrema_dim(self, dim0, keepdim, false);

    const int64_t nd = self.dim();
    TP_CHECK(nd > 0, "min(): Expected input to have at least one dimension");
    const int64_t dim = dim0 < 0 ? dim0 + nd : dim0;
    TP_CHECK(dim >= 0 && dim < nd,
             "Dimension out of range (expected to be in range of [-", nd, ", ", nd - 1, "], but got ", dim0, ")");
    if (self.size(dim) == 0) {
        TP_THROW(IndexError, "min(): Expected reduction dim ", dim, " to have non-zero size.");
    }
    switch (self.dtype()) {
        case DType::Float32:
        case DType::Float64:
            return min_with_indices_kernel_float(self, dim, keepdim);
        case DType::Float16:
        case DType::BFloat16:
            return min_with_indices_kernel_half(self, dim, keepdim);
        case DType::Int8:
        case DType::Int16:
        case DType::Int32:
        case DType::Int64:
            return min_with_indices_kernel_signed_int(self, dim, keepdim);
        case DType::UInt8:
        case DType::UInt16:
        case DType::UInt32:
        case DType::UInt64:
        case DType::Bool:
            return min_with_indices_kernel_unsigned_int_bool(self, dim, keepdim);
        default:
            TP_THROW(NotImplementedError, "CUDA reduction: unsupported dtype");
    }
}

Tensor min_kernel(const Tensor& self) {
    if (isQuantizedType(self.dtype())) return quantized::extrema(self, false);

    if (self.numel() == 0) {
        TP_THROW(RuntimeError, "min(): Expected reduction dim to be specified for input.numel() == 0. "
                 "Specify the reduction dim with the 'dim' argument.");
    }
    return amin_dim_kernel(self, {}, false);
}

Tensor amin_cuda2(const Tensor& self, const std::vector<int64_t>& dim, bool keepdim) {
    if (self.numel() == 0) zero_numel_check_dims(self, dim, "amin()");
    return amin_dim_kernel(self, dim, keepdim);
}

TENSORPLAY_LIBRARY_IMPL(CUDA, ReduceMinValuesKernels) {
    m.impl("amin", amin_cuda2);
    m.impl("min", min_kernel);
    m.impl("min.dim", min_dim_kernel);
}

} // namespace cuda
} // namespace tensorplay
