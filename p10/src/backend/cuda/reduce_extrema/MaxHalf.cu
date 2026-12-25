#include "ReduceExtrema.cuh"

namespace tensorplay {
namespace cuda {

Tensor max_values_kernel_half(const Tensor& self,
                              const std::vector<int64_t>& dim,
                              bool keepdim) {
    const reduce_family::ReductionSpec spec =
        reduce_family::make_reduction_spec(self, dim);
    switch (self.dtype()) {
        case DType::Float16:
            return reduce_family::max_same_dtype<Half>(self, spec, keepdim);
        case DType::BFloat16:
            return reduce_family::max_same_dtype<BFloat16>(self, spec, keepdim);
        default:
            TP_THROW(NotImplementedError, "CUDA reduction: unsupported dtype");
    }
}

std::tuple<Tensor, Tensor> max_with_indices_kernel_half(
        const Tensor& self, int64_t dim, bool keepdim) {
    const reduce_family::ReductionSpec spec =
        reduce_family::make_reduction_spec(self, {dim});
    switch (self.dtype()) {
        case DType::Float16:
            return reduce_family::max_with_indices_same_dtype<Half>(
                self, spec, keepdim);
        case DType::BFloat16:
            return reduce_family::max_with_indices_same_dtype<BFloat16>(
                self, spec, keepdim);
        default:
            TP_THROW(NotImplementedError, "CUDA reduction: unsupported dtype");
    }
}

} // namespace cuda
} // namespace tensorplay
