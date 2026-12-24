#include "ReduceAminMax.cuh"

namespace tensorplay {
namespace cuda {
TP_DEFINE_AMINMAX_DTYPE(aminmax_dim_kernel_bfloat16, BFloat16);
}  // namespace cuda
}  // namespace tensorplay
