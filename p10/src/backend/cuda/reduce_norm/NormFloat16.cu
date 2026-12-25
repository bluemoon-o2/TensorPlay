#include "ReduceNorm.cuh"

namespace tensorplay {
namespace cuda {
TP_DEFINE_NORM_DTYPE(norm_kernel_float16, Half, float);
} // namespace cuda
} // namespace tensorplay
