// Floating-point predicate operators - CUDA kernels.
#include "OpsPointwiseCommon.cuh"
#include "Tensor.h"
#include "Dispatcher.h"
#include "Exception.h"
#include "CUDARuntime.h"
#include "CUDALoops.cuh"

#include <cuda_runtime.h>
#include <cmath>
#include <limits>

namespace tensorplay {
namespace cuda {
namespace {

enum class FloatPredOp : int {
    SIGNBIT = 0,
    ISFINITE = 1,
    ISINF = 2,
    ISNAN = 3,
    ISNEGINF = 4,
    ISPOSINF = 5,
};

// The predicate is a compile-time parameter so each instantiation carries a
// single branch instead of the full switch.
template <FloatPredOp Op>
struct FloatPredFunctor {
    template <typename T>
    __host__ __device__ __forceinline__ bool operator()(T x) const {
        if constexpr (is_complex_type_v<T>) {
            if constexpr (Op == FloatPredOp::SIGNBIT || Op == FloatPredOp::ISNEGINF ||
                          Op == FloatPredOp::ISPOSINF) {
                return false;
            } else {
                const double re = static_cast<double>(x.real());
                const double im = static_cast<double>(x.imag());
                const double inf = std::numeric_limits<double>::infinity();
                if constexpr (Op == FloatPredOp::ISFINITE) {
                    return re == re && re != inf && re != -inf &&
                           im == im && im != inf && im != -inf;
                } else if constexpr (Op == FloatPredOp::ISINF) {
                    return re == inf || re == -inf || im == inf || im == -inf;
                } else {
                    return re != re || im != im;
                }
            }
        } else {
            const double d = static_cast<double>(x);
            const double inf = std::numeric_limits<double>::infinity();
            if constexpr (Op == FloatPredOp::SIGNBIT) {
                return ::signbit(d) != 0;
            } else if constexpr (Op == FloatPredOp::ISFINITE) {
                return d == d && d != inf && d != -inf;
            } else if constexpr (Op == FloatPredOp::ISINF) {
                return d == inf || d == -inf;
            } else if constexpr (Op == FloatPredOp::ISNAN) {
                return d != d;
            } else if constexpr (Op == FloatPredOp::ISNEGINF) {
                return d == -inf;
            } else {
                return d == inf;
            }
        }
    }
};

// Complex-capable predicate path: the iterator lane converts each element
// through the shared scalar conversion, and the functor handles the complex
// lane itself.  Kept local to this unit so the real-only predicate helpers in
// the shared pointwise header need not enumerate complex dtypes.
template <typename Pred>
Tensor complex_bool_unary_cuda(const Tensor& self, Pred pred, const char* name) {
    Tensor out = Tensor::empty(shape_of(self), DType::Bool, self.device());
    if (self.numel() == 0) return out;
    TensorIterator iter = TensorIteratorConfig()
        .check_all_same_dtype(false)
        .add_output(out)
        .add_const_input(self)
        .build();
#define TP_CBU(ctype, name_) \
    case DType::name_: \
        gpu_kernel(iter, [pred] __host__ __device__(ctype value) -> bool { \
            return pred(value); \
        }); \
        break;
    switch (self.dtype()) {
        TP_CBU(tensorplay::complex<Half>, ComplexHalf)
        TP_CBU(tensorplay::complex<float>, ComplexFloat)
        TP_CBU(tensorplay::complex<double>, ComplexDouble)
        TP_CBU(tensorplay::complex<BFloat16>, BComplex32)
        default:
            TP_THROW(TypeError, name, ": unsupported dtype");
    }
#undef TP_CBU
    CUDA_CHECK(cudaGetLastError());
    return out;
}

Tensor signbit_cuda(const Tensor& self) {
    return bool_unary_cuda(self, FloatPredFunctor<FloatPredOp::SIGNBIT>{}, "signbit");
}

Tensor isfinite_cuda(const Tensor& self) {
    if (isComplexType(self.dtype())) {
        return complex_bool_unary_cuda(self, FloatPredFunctor<FloatPredOp::ISFINITE>{}, "isfinite");
    }
    return bool_unary_cuda(self, FloatPredFunctor<FloatPredOp::ISFINITE>{}, "isfinite");
}

Tensor isinf_cuda(const Tensor& self) {
    if (isComplexType(self.dtype())) {
        return complex_bool_unary_cuda(self, FloatPredFunctor<FloatPredOp::ISINF>{}, "isinf");
    }
    return bool_unary_cuda(self, FloatPredFunctor<FloatPredOp::ISINF>{}, "isinf");
}

Tensor isnan_cuda(const Tensor& self) {
    if (isComplexType(self.dtype())) {
        return complex_bool_unary_cuda(self, FloatPredFunctor<FloatPredOp::ISNAN>{}, "isnan");
    }
    return bool_unary_cuda(self, FloatPredFunctor<FloatPredOp::ISNAN>{}, "isnan");
}

Tensor isneginf_cuda(const Tensor& self) {
    return bool_unary_cuda(self, FloatPredFunctor<FloatPredOp::ISNEGINF>{}, "isneginf");
}

Tensor isposinf_cuda(const Tensor& self) {
    return bool_unary_cuda(self, FloatPredFunctor<FloatPredOp::ISPOSINF>{}, "isposinf");
}

} // namespace

TENSORPLAY_LIBRARY_IMPL(CUDA, FloatPredicateKernels) {
    m.impl("signbit", signbit_cuda);
    m.impl("isfinite", isfinite_cuda);
    m.impl("isinf", isinf_cuda);
    m.impl("isnan", isnan_cuda);
    m.impl("isneginf", isneginf_cuda);
    m.impl("isposinf", isposinf_cuda);
}

} // namespace cuda
} // namespace tensorplay
