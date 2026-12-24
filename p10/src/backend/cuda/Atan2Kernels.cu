// Pointwise CUDA kernels: the two-argument arctangent.
#include "PointwiseCommon.cuh"
#include "OpsPointwiseCommon.cuh"

#include "tensorplay/ops/TPXOpsGenerated.h"

namespace tensorplay {
namespace cuda {
namespace {

#if defined(USE_ROCM)
// Keep the float atan2 call out of line on ROCm.  Otherwise LLVM narrows the
// fptrunc(atan2f(fpext half, fpext half)) pattern back to a half atan2 and the
// AMDGPU backend fails to select the f16 fcopysign in its quadrant fixup.
__attribute__((noinline)) __host__ __device__ static float tp_atan2f_rocm(
        float y, float x) {
    return ::atan2f(y, x);
}
#endif

// The angle of a pair, computed in the width the answer is carried in: float
// for every narrower dtype and for integer inputs, double only for a double
// pair.  The float wide form is what makes the packed walk worth taking.
struct Atan2Fn {
    __host__ __device__ double operator()(double y, double x) const {
        return ::atan2(y, x);
    }
    __host__ __device__ float runf(float y, float x) const {
#if defined(USE_ROCM)
        return tp_atan2f_rocm(y, x);
#else
        return ::atan2f(y, x);
#endif
    }
};

}  // namespace

Tensor atan2_kernel_cuda(const Tensor& self, const Tensor& other) {
    return binary_float_cuda(self, other, Atan2Fn{}, "atan2");
}

Tensor& atan2_out_kernel_cuda(const Tensor& self, const Tensor& other, Tensor& out) {
    return binary_float_cuda_out(self, other, out, Atan2Fn{}, "atan2");
}

TENSORPLAY_LIBRARY_IMPL(CUDA, PointwiseKernels) {
    m.impl("atan2", atan2_kernel_cuda);
    m.impl("atan2.out", atan2_out_kernel_cuda);
}

}  // namespace cuda
}  // namespace tensorplay
