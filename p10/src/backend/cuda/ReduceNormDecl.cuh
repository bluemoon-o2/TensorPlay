#pragma once

// Per-dtype entry points for CUDA norm reductions. Definitions live in
// separate translation units under reduce_norm/ so ptxas compiles one dtype's
// norm kernel set per TU in parallel.

#include <cstdint>
#include <vector>

namespace tensorplay {

class Tensor;

namespace cuda {

Tensor norm_kernel_float32(const Tensor& self, const std::vector<int64_t>& dim,
                           double p, bool keepdim, bool try_fast_global);
Tensor norm_kernel_float64(const Tensor& self, const std::vector<int64_t>& dim,
                           double p, bool keepdim, bool try_fast_global);
Tensor norm_kernel_float16(const Tensor& self, const std::vector<int64_t>& dim,
                           double p, bool keepdim, bool try_fast_global);
Tensor norm_kernel_bfloat16(const Tensor& self, const std::vector<int64_t>& dim,
                            double p, bool keepdim, bool try_fast_global);

} // namespace cuda
} // namespace tensorplay
