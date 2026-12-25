#pragma once

// Per-dtype-group entry points for CUDA sum, nansum, and prod reductions.
// Definitions live in separate translation units under reduce_sumprod/ so
// ptxas compiles smaller kernel sets in parallel.

#include "DType.h"

#include <cstdint>
#include <vector>

namespace tensorplay {

class Tensor;

namespace cuda {

#define TP_DECLARE_SUMPROD_GROUP(PREFIX)                                         \
    Tensor PREFIX##_kernel_float_half(                                           \
        const Tensor& input, const std::vector<int64_t>& dim, bool keepdim,      \
        DType out_dtype);                                                        \
    Tensor PREFIX##_kernel_signed_int_complex(                                   \
        const Tensor& input, const std::vector<int64_t>& dim, bool keepdim,      \
        DType out_dtype);                                                        \
    Tensor PREFIX##_kernel_unsigned_int_bool(                                    \
        const Tensor& input, const std::vector<int64_t>& dim, bool keepdim,      \
        DType out_dtype)

TP_DECLARE_SUMPROD_GROUP(sum);
TP_DECLARE_SUMPROD_GROUP(nansum);
TP_DECLARE_SUMPROD_GROUP(prod);

#undef TP_DECLARE_SUMPROD_GROUP

} // namespace cuda
} // namespace tensorplay
