#pragma once

// Per-dtype aminmax entry points.  Their definitions live in separate
// translation units under reduce_aminmax/ so ptxas never optimizes the
// whole dtype instantiation tree at once; see ReduceAminMax.cuh for the
// pipeline rationale.

#include <cstdint>
#include <tuple>
#include <vector>

namespace tensorplay {

class Tensor;

namespace cuda {

#define TP_DECLARE_AMINMAX_DTYPE(FN) \
    std::tuple<Tensor, Tensor> FN(const Tensor& self, \
                                  const std::vector<int64_t>& dim, bool keepdim)

TP_DECLARE_AMINMAX_DTYPE(aminmax_dim_kernel_uint8);
TP_DECLARE_AMINMAX_DTYPE(aminmax_dim_kernel_int8);
TP_DECLARE_AMINMAX_DTYPE(aminmax_dim_kernel_int16);
TP_DECLARE_AMINMAX_DTYPE(aminmax_dim_kernel_int32);
TP_DECLARE_AMINMAX_DTYPE(aminmax_dim_kernel_int64);
TP_DECLARE_AMINMAX_DTYPE(aminmax_dim_kernel_uint16);
TP_DECLARE_AMINMAX_DTYPE(aminmax_dim_kernel_uint32);
TP_DECLARE_AMINMAX_DTYPE(aminmax_dim_kernel_uint64);
TP_DECLARE_AMINMAX_DTYPE(aminmax_dim_kernel_float32);
TP_DECLARE_AMINMAX_DTYPE(aminmax_dim_kernel_float64);
TP_DECLARE_AMINMAX_DTYPE(aminmax_dim_kernel_float16);
TP_DECLARE_AMINMAX_DTYPE(aminmax_dim_kernel_bfloat16);
TP_DECLARE_AMINMAX_DTYPE(aminmax_dim_kernel_bool);

#undef TP_DECLARE_AMINMAX_DTYPE

}  // namespace cuda

}  // namespace tensorplay
