#include "ReduceAminMax.cuh"

namespace tensorplay {
namespace cuda {
TP_DEFINE_AMINMAX_DTYPE(aminmax_dim_kernel_float16, Half);
}  // namespace cuda
}  // namespace tensorplay
