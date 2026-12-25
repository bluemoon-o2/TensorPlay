#include "ReduceExtrema.cuh"

namespace tensorplay {
namespace cuda {

Tensor min_values_kernel_unsigned_int_bool(const Tensor& self,
                                           const std::vector<int64_t>& dim,
                                           bool keepdim) {
    const reduce_family::ReductionSpec spec =
        reduce_family::make_reduction_spec(self, dim);
    switch (self.dtype()) {
        case DType::UInt8:
            return reduce_family::min_same_dtype<uint8_t>(self, spec, keepdim);
        case DType::UInt16:
            return reduce_family::min_same_dtype<uint16_t>(self, spec, keepdim);
        case DType::UInt32:
            return reduce_family::min_same_dtype<uint32_t>(self, spec, keepdim);
        case DType::UInt64:
            return reduce_family::min_same_dtype<uint64_t>(self, spec, keepdim);
        case DType::Bool:
            return reduce_family::min_same_dtype<bool>(self, spec, keepdim);
        default:
            TP_THROW(NotImplementedError, "CUDA reduction: unsupported dtype");
    }
}

std::tuple<Tensor, Tensor> min_with_indices_kernel_unsigned_int_bool(
        const Tensor& self, int64_t dim, bool keepdim) {
    const reduce_family::ReductionSpec spec =
        reduce_family::make_reduction_spec(self, {dim});
    switch (self.dtype()) {
        case DType::UInt8:
            return reduce_family::min_with_indices_same_dtype<uint8_t>(
                self, spec, keepdim);
        case DType::UInt16:
            return reduce_family::min_with_indices_same_dtype<uint16_t>(
                self, spec, keepdim);
        case DType::UInt32:
            return reduce_family::min_with_indices_same_dtype<uint32_t>(
                self, spec, keepdim);
        case DType::UInt64:
            return reduce_family::min_with_indices_same_dtype<uint64_t>(
                self, spec, keepdim);
        case DType::Bool:
            return reduce_family::min_with_indices_same_dtype<bool>(
                self, spec, keepdim);
        default:
            TP_THROW(NotImplementedError, "CUDA reduction: unsupported dtype");
    }
}

} // namespace cuda
} // namespace tensorplay
