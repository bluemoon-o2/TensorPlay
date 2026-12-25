#pragma once

// Per-dtype-group entry points for CUDA max/min/amax/amin reductions.
// Definitions live in separate translation units under reduce_extrema/ so
// ptxas compiles smaller kernel sets in parallel across the cuda_compile pool.

#include <cstdint>
#include <tuple>
#include <vector>

namespace tensorplay {

class Tensor;

namespace cuda {

#define TP_DECLARE_EXTREMA_GROUP(PREFIX)                                   \
    Tensor PREFIX##_values_kernel_float(                                   \
        const Tensor& self, const std::vector<int64_t>& dim, bool keepdim); \
    Tensor PREFIX##_values_kernel_half(                                    \
        const Tensor& self, const std::vector<int64_t>& dim, bool keepdim); \
    Tensor PREFIX##_values_kernel_signed_int(                              \
        const Tensor& self, const std::vector<int64_t>& dim, bool keepdim); \
    Tensor PREFIX##_values_kernel_unsigned_int_bool(                       \
        const Tensor& self, const std::vector<int64_t>& dim, bool keepdim); \
    std::tuple<Tensor, Tensor> PREFIX##_with_indices_kernel_float(         \
        const Tensor& self, int64_t dim, bool keepdim);                    \
    std::tuple<Tensor, Tensor> PREFIX##_with_indices_kernel_half(          \
        const Tensor& self, int64_t dim, bool keepdim);                    \
    std::tuple<Tensor, Tensor> PREFIX##_with_indices_kernel_signed_int(    \
        const Tensor& self, int64_t dim, bool keepdim);                    \
    std::tuple<Tensor, Tensor> PREFIX##_with_indices_kernel_unsigned_int_bool( \
        const Tensor& self, int64_t dim, bool keepdim)

TP_DECLARE_EXTREMA_GROUP(max);
TP_DECLARE_EXTREMA_GROUP(min);

#undef TP_DECLARE_EXTREMA_GROUP

} // namespace cuda
} // namespace tensorplay
