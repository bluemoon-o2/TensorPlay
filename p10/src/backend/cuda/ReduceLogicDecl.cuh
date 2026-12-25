#pragma once

// Per-dtype-group entry points for CUDA all and any logic reductions.
// Definitions live in separate translation units under reduce_logic/.

#include <cstdint>
#include <vector>

namespace tensorplay {

class Tensor;

namespace cuda {

#define TP_DECLARE_LOGIC_GROUP(PREFIX)                                           \
    Tensor PREFIX##_kernel_float_complex(                                        \
        const Tensor& self, const std::vector<int64_t>& dim, bool keepdim);      \
    Tensor PREFIX##_kernel_signed_int(                                           \
        const Tensor& self, const std::vector<int64_t>& dim, bool keepdim);      \
    Tensor PREFIX##_kernel_unsigned_int_bool(                                    \
        const Tensor& self, const std::vector<int64_t>& dim, bool keepdim)

TP_DECLARE_LOGIC_GROUP(all);
TP_DECLARE_LOGIC_GROUP(any);

#undef TP_DECLARE_LOGIC_GROUP

} // namespace cuda
} // namespace tensorplay
