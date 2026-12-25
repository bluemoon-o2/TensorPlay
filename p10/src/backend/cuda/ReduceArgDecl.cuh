#pragma once

// Per-dtype-group entry points for CUDA argmax and argmin reductions.
// Definitions live in separate translation units under reduce_arg/.

#include <cstdint>
#include <vector>

namespace tensorplay {

class Tensor;

namespace cuda {

#define TP_DECLARE_ARG_GROUP(PREFIX)                                             \
    Tensor PREFIX##_kernel_float_half(                                           \
        const Tensor& input, const std::vector<int64_t>& dim, bool keepdim);     \
    Tensor PREFIX##_kernel_signed_int(                                           \
        const Tensor& input, const std::vector<int64_t>& dim, bool keepdim);     \
    Tensor PREFIX##_kernel_unsigned_int(                                         \
        const Tensor& input, const std::vector<int64_t>& dim, bool keepdim)

TP_DECLARE_ARG_GROUP(argmax);
TP_DECLARE_ARG_GROUP(argmin);

#undef TP_DECLARE_ARG_GROUP

} // namespace cuda
} // namespace tensorplay
