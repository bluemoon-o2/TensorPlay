#include "ReduceNorm.cuh"

namespace tensorplay {
namespace cuda {
TP_DEFINE_NORM_DTYPE(norm_kernel_bfloat16, BFloat16, float);
} // namespace cuda
} // namespace tensorplay
