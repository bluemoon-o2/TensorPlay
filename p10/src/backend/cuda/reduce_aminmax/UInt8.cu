#include "ReduceAminMax.cuh"

namespace tensorplay {
namespace cuda {
TP_DEFINE_AMINMAX_DTYPE(aminmax_dim_kernel_uint8, uint8_t);
}  // namespace cuda
}  // namespace tensorplay
