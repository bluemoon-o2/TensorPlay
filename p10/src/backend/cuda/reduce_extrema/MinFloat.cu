#include "ReduceExtrema.cuh"

namespace tensorplay {
namespace cuda {

Tensor min_values_kernel_float(const Tensor& self,
                               const std::vector<int64_t>& dim,
                               bool keepdim) {
    const reduce_family::ReductionSpec spec =
        reduce_family::make_reduction_spec(self, dim);
    switch (self.dtype()) {
        case DType::Float32:
            return reduce_family::min_same_dtype<float>(self, spec, keepdim);
        case DType::Float64:
            return reduce_family::min_same_dtype<double>(self, spec, keepdim);
        default:
            TP_THROW(NotImplementedError, "CUDA reduction: unsupported dtype");
    }
}

std::tuple<Tensor, Tensor> min_with_indices_kernel_float(
        const Tensor& self, int64_t dim, bool keepdim) {
    const reduce_family::ReductionSpec spec =
        reduce_family::make_reduction_spec(self, {dim});
    switch (self.dtype()) {
        case DType::Float32:
            return reduce_family::min_with_indices_same_dtype<float>(
                self, spec, keepdim);
        case DType::Float64:
            return reduce_family::min_with_indices_same_dtype<double>(
                self, spec, keepdim);
        default:
            TP_THROW(NotImplementedError, "CUDA reduction: unsupported dtype");
    }
}

} // namespace cuda
} // namespace tensorplay
