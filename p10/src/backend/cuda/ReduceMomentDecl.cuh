#pragma once

// Per-dtype Welford moment entry points for CUDA var/std/var_mean/std_mean.
// Definitions live in separate translation units under reduce_moment/ so ptxas
// compiles each floating dtype's Welford kernels in parallel.

#include <cstdint>
#include <tuple>
#include <vector>

namespace tensorplay {

class Tensor;

namespace cuda {

#define TP_DECLARE_WELFORD_DTYPE(SUFFIX)                                         \
    Tensor welford_kernel_##SUFFIX(                                              \
        const Tensor& self, const std::vector<int64_t>& dim, bool keepdim,       \
        int64_t correction, bool take_sqrt);                                     \
    std::tuple<Tensor, Tensor> welford_var_mean_kernel_##SUFFIX(                 \
        const Tensor& self, const std::vector<int64_t>& dim, bool keepdim,       \
        int64_t correction, bool take_sqrt)

TP_DECLARE_WELFORD_DTYPE(float32);
TP_DECLARE_WELFORD_DTYPE(float64);
TP_DECLARE_WELFORD_DTYPE(float16);
TP_DECLARE_WELFORD_DTYPE(bfloat16);

#undef TP_DECLARE_WELFORD_DTYPE

} // namespace cuda
} // namespace tensorplay
