#include "ReduceKernels.cuh"
#include "ReduceArgDecl.cuh"

#include <optional>

namespace tensorplay {
namespace cuda {

Tensor argmax_kernel(const Tensor& self, std::optional<int64_t> dim, bool keepdim) {
    if (!dim.has_value()) {
        TP_CHECK_INDEX(self.numel() != 0,
                       "argmax(): Expected reduction dim to be specified for input.numel() == 0.");
    } else {
        const int64_t d = *dim < 0 ? *dim + self.dim() : *dim;
        TP_CHECK_INDEX(self.size(d) != 0,
                       "argmax(): Expected reduction dim ", d, " to have non-zero size.");
    }
    Tensor input = self;
    if (!dim.has_value() && !input.is_contiguous()) input = input.contiguous();
    const std::vector<int64_t> dims =
        dim.has_value() ? std::vector<int64_t>{*dim} : std::vector<int64_t>{};
    switch (input.dtype()) {
        case DType::Float32:
        case DType::Float64:
        case DType::Float16:
        case DType::BFloat16:
            return argmax_kernel_float_half(input, dims, keepdim);
        case DType::Int8:
        case DType::Int16:
        case DType::Int32:
        case DType::Int64:
            return argmax_kernel_signed_int(input, dims, keepdim);
        case DType::UInt8:
        case DType::UInt16:
        case DType::UInt32:
        case DType::UInt64:
            return argmax_kernel_unsigned_int(input, dims, keepdim);
        case DType::Bool:
            return argmax_kernel_unsigned_int(input.to(DType::UInt8), dims, keepdim);
        default:
            TP_THROW(NotImplementedError, "CUDA reduction: unsupported dtype");
    }
}

TENSORPLAY_LIBRARY_IMPL(CUDA, ReduceArgMaxKernels) {
    m.impl("argmax", argmax_kernel);
}

} // namespace cuda
} // namespace tensorplay
