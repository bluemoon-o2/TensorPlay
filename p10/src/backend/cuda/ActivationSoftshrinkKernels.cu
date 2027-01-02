// Pointwise CUDA kernels: the soft shrink map and its gradient.
// Activation kernels: the hard and soft shrink maps and their gradients.
#include "QuantTensorOperators.h"
#include "DTypeNames.h"
#include "OpsPointwiseCommon.cuh"
#include "OpsPointwiseFunctors.cuh"
#include "PointwiseCommon.cuh"
#include "Tensor.h"
#include "Dispatcher.h"
#include "CUDARuntime.h"
#include "CUDAContext.h"
#include "Exception.h"
#include "CUDAComplex.cuh"
#include "CUDALoops.cuh"
#include "CUDNNUtils.h"
#ifdef USE_CUDNN
#include <cudnn.h>
#endif
#include <type_traits>
#include <cmath>
#include <limits>
#include "OutWrite.h"

namespace tensorplay {
namespace cuda {

// The shrink maps are defined on the half, bfloat16, float and double
// elements.  A reduced-precision float has no band to compare against, and an
// integral, boolean or complex element has none either, so every other element
// is refused rather than answered in kind.
inline void check_shrink_dtype(const Tensor& self, const char* name) {
    const DType dtype = self.dtype();
    if (!isFloatingType(dtype) || isFloat8Type(dtype)) {
        TP_THROW(NotImplementedError, name, " not implemented for '",
                 scalarTypeName(dtype), "'");
    }
}

// The shrink maps and threshold compute in the element width rather than
// widening to double, but only for the full-precision floats.  A double
// compare and double add run on the device's double-precision units, which
// consumer cards expose at a fraction of the single-precision rate, so the
// shrink maps -- pure compares and adds -- ran well behind the reference even
// though their arithmetic is trivial.  A reduced-precision float instead keeps
// the widening path: the scalar has to be rounded to the element type before it
// is compared, and rounding it to float first would move the boundary.

inline bool full_precision_float(DType dtype) {
    return dtype == DType::Float32 || dtype == DType::Float64;
}

struct SoftshrinkFunctor {
    double l_;
    __host__ __device__ SoftshrinkFunctor(double l) : l_(l) {}
    template <typename T> __device__ T operator()(T x) const {
        const T l = static_cast<T>(l_);
        if (x > l) return static_cast<T>(x - l);
        if (x < -l) return static_cast<T>(x + l);
        return static_cast<T>(x * static_cast<T>(0));
    }
};
struct SoftshrinkFastFn {
    float l_;
    __host__ __device__ explicit SoftshrinkFastFn(float l) : l_(l) {}
    template <typename T>
    __host__ __device__ T operator()(T x) const {
        const float lt = static_cast<float>(static_cast<T>(l_));
        const float v = static_cast<float>(x);
        if (v > lt) return static_cast<T>(v - lt);
        if (v < -lt) return static_cast<T>(v + lt);
        return static_cast<T>(v * 0.0f);
    }
};

struct SoftshrinkBwdFastFn {
    float l_;
    __host__ __device__ explicit SoftshrinkBwdFastFn(float l) : l_(l) {}
    template <typename T>
    __host__ __device__ T operator()(T g, T s) const {
        const float lt = static_cast<float>(static_cast<T>(l_));
        const float v = static_cast<float>(s);
        return (v >= -lt && v <= lt) ? static_cast<T>(0.0f) : g;
    }
};

Tensor softshrink_cuda(const Tensor& self, const Scalar& lambd) {
    check_shrink_dtype(self, "softshrink");
    double l = lambd.toDouble();
    if (full_precision_float(self.dtype())) {
        return unary_float_op_kernel_v2(self, SoftshrinkFunctor{l});
    }
    if (std::isfinite(l)) {
        return dtype_unary_cuda(
            self, SoftshrinkFastFn{static_cast<float>(l)}, "softshrink");
    }
    return dtype_unary_cuda(self, HFn55{l}, "softshrink");
}

Tensor softshrink_backward_cuda(const Tensor& grad_output, const Tensor& self, const Scalar& lambd) {
    check_shrink_dtype(self, "softshrink_backward");
    double l = lambd.toDouble();
    if ((self.dtype() == DType::Float16 || self.dtype() == DType::BFloat16 ||
         self.dtype() == DType::Float32) &&
        grad_output.dtype() == self.dtype() && std::isfinite(l)) {
        return binary_same_cuda(grad_output, self,
                                SoftshrinkBwdFastFn{static_cast<float>(l)},
                                "softshrink_backward");
    }
    return binary_same_cuda(grad_output, self,
                            HFn57{l},
                            "softshrink_backward");
}
TENSORPLAY_LIBRARY_IMPL(CUDA, ActivationKernels) {
    m.impl("softshrink", softshrink_cuda);
    m.impl("softshrink_backward", softshrink_backward_cuda);
}

} // namespace cuda
} // namespace tensorplay
