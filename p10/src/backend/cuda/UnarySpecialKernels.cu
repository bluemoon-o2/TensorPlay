// Unary special functions - CUDA kernels.
#include "OpsPointwiseCommon.cuh"
#include "OpsPointwiseFunctors.cuh"
#include "Tensor.h"
#include "Dispatcher.h"
#include "Scalar.h"
#include "Exception.h"
#include "Utils.h"
#include "TypePromotion.h"
#include "CUDARuntime.h"
#include "CUDALoops.cuh"
#include <cuda_runtime.h>

#include <vector>
#include <algorithm>
#include <cmath>
#include <tuple>
#include <type_traits>
#include <optional>
#include <string>

namespace tensorplay {
namespace cuda {
namespace {

// Reflection to a positive argument, recurrence up to ten, then the
// asymptotic series in 1/v^2.  The poles are compile-time constants: a signed
// zero keeps its one-sided limit and a negative integer has no finite value.
// The series is written out rather than looped over a coefficient table so the
// device backend keeps it in registers.
struct DigammaWideFn : GenFnBase<DigammaWideFn> {
    __host__ __device__ double run(double v) const {
#if defined(USE_COREX)
        // This device has no wide transcendental functions: log and exp return
        // constants for double arguments, so the finite value is evaluated in
        // single precision.  Poles and non-finite inputs are assembled from
        // their double bit patterns, because widening a single-precision
        // special value does not preserve it on this device.
        const unsigned long long bits =
            __builtin_bit_cast(unsigned long long, v);
        const unsigned long long exponent = (bits >> 52) & 0x7ffull;
        const unsigned long long mantissa = bits & 0x000fffffffffffffull;
        if (exponent == 0x7ffull) {  // infinity or NaN
            const bool positive_infinity = mantissa == 0 && (bits >> 63) == 0;
            return __builtin_bit_cast(
                double, positive_infinity ? 0x7ff0000000000000ull
                                          : 0x7ff8000000000000ull);
        }
        if (bits == 0ull) {  // +0
            return __builtin_bit_cast(double, 0xfff0000000000000ull);
        }
        if (bits == 0x8000000000000000ull) {  // -0
            return __builtin_bit_cast(double, 0x7ff0000000000000ull);
        }
        if ((bits >> 63) != 0 && exponent >= 1023 && mantissa == 0) {
            // A negative integer is a pole.
            return __builtin_bit_cast(double, 0x7ff8000000000000ull);
        }
        return static_cast<double>(runf(static_cast<float>(v)));
#else
        double result = 0.0;
        if (v == 0.0) return ::copysign(HUGE_VAL, -v);
        if (v < 0.0) {
            if (v == ::trunc(v)) return NAN;
            double whole = 0.0;
            const double frac = ::modf(v, &whole);
            constexpr double kPi = 3.14159265358979323846;
            result = -kPi / ::tan(kPi * frac);
            v = 1.0 - v;
        }
        while (v < 10.0) {
            result -= 1.0 / v;
            v += 1.0;
        }
        double y = 0.0;
        if (v < 1.0e17) {
            const double z = 1.0 / (v * v);
            y = 8.33333333333333333333e-2;
            y = y * z + -2.10927960927960927961e-2;
            y = y * z + 7.57575757575757575758e-3;
            y = y * z + -4.16666666666666666667e-3;
            y = y * z + 3.96825396825396825397e-3;
            y = y * z + -8.33333333333333333333e-3;
            y = y * z + 8.33333333333333333333e-2;
            y = z * y;
        }
        return ::log(v) - (0.5 / v) - y + result;
#endif
    }

#if defined(USE_COREX)
    __host__ __device__ float runf(float v) const {
        float result = 0.0f;
        if (v == 0.0f) return ::copysignf(HUGE_VALF, -v);
        if (v < 0.0f) {
            if (v == ::truncf(v)) return NAN;
            float whole = 0.0f;
            const float frac = ::modff(v, &whole);
            constexpr float kPiF = 3.14159265358979323846f;
            result = -kPiF / ::tanf(kPiF * frac);
            v = 1.0f - v;
        }
        while (v < 10.0f) {
            result -= 1.0f / v;
            v += 1.0f;
        }
        float y = 0.0f;
        if (v < 1.0e17f) {
            const float z = 1.0f / (v * v);
            y = 8.33333333333333333333e-2f;
            y = y * z + -2.10927960927960927961e-2f;
            y = y * z + 7.57575757575757575758e-3f;
            y = y * z + -4.16666666666666666667e-3f;
            y = y * z + 3.96825396825396825397e-3f;
            y = y * z + -8.33333333333333333333e-3f;
            y = y * z + 8.33333333333333333333e-2f;
            y = z * y;
        }
        return ::logf(v) - (0.5f / v) - y + result;
    }
#endif
};

struct DigammaFastFn : GenFnBase<DigammaFastFn> {
    __host__ __device__ double run(double v) const {
        return static_cast<double>(runf(static_cast<float>(v)));
    }
    __host__ __device__ float runf(float v) const {
        if (v == 0.0f) {
            return ::copysignf(std::numeric_limits<float>::infinity(), -v);
        }
        if (v != v) {
            return v;
        }
        float result = 0.0f;
        if (v < 0.0f) {
            if (v == ::truncf(v)) {
                return ::nanf("");
            }
            float whole = 0.0f;
            const float frac = ::modff(v, &whole);
#ifdef __CUDA_ARCH__
            float s = 0.0f;
            float c = 0.0f;
            ::sincospif(frac, &s, &c);
            result = -3.14159265358979323846f * (c / s);
#else
            constexpr float kPiF = 3.14159265358979323846f;
            result = -kPiF / ::tanf(kPiF * frac);
#endif
            v = 1.0f - v;
        }
        if (v < 1.0e-6f) {
            return result - 1.0f / v - 0.5772156649015328606f;
        }
        while (v < 4.0f) {
            result -= (v * (3.0f * v + 6.0f) + 2.0f) / (v * (v + 1.0f) * (v + 2.0f));
            v += 3.0f;
        }
        if (v < 5.0f) {
            result -= (2.0f * v + 1.0f) / (v * (v + 1.0f));
            v += 2.0f;
        }
        if (v < 6.0f) {
            result -= 1.0f / v;
            v += 1.0f;
        }
        float y = 0.0f;
        if (v < 1.0e17f) {
            const float inv = 1.0f / v;
            const float z = inv * inv;
            y = 8.33333333333333333333e-2f;
            y = y * z - 2.10927960927960927961e-2f;
            y = y * z + 7.57575757575757575758e-3f;
            y = y * z - 4.16666666666666666667e-3f;
            y = y * z + 3.96825396825396825397e-3f;
            y = y * z - 8.33333333333333333333e-3f;
            y = y * z + 8.33333333333333333333e-2f;
            y = z * y;
        }
        return result + ::logf(v) - (0.5f / v) - y;
    }
};

struct I0FastFn : GenFnBase<I0FastFn> {
    template <int N>
    __host__ __device__ static float chbevl_u(float x, const float (&c)[N]) {
        float b0 = c[0];
        float b1 = 0.0f;
        float b2 = 0.0f;
        #pragma unroll
        for (int i = 1; i < N; ++i) {
            b2 = b1;
            b1 = b0;
            b0 = x * b1 - b2 + c[i];
        }
        return 0.5f * (b0 - b2);
    }
    __host__ __device__ auto run(double v) const {
        return tensorplay::special_math::modified_bessel_i0_forward(v);
    }
    __host__ __device__ float runf(float v) const {
        const float x = ::fabsf(v);
        if (x <= 8.0f) {
            static constexpr float A[30] = {
                -4.41534164647933937950e-18f, +3.33079451882223809783e-17f,
                -2.43127984654795469359e-16f, +1.71539128555513303061e-15f,
                -1.16853328779934516808e-14f, +7.67618549860493561688e-14f,
                -4.85644678311192946090e-13f, +2.95505266312963983461e-12f,
                -1.72682629144155570723e-11f, +9.67580903537323691224e-11f,
                -5.18979560163526290666e-10f, +2.65982372468238665035e-09f,
                -1.30002500998624804212e-08f, +6.04699502254191894932e-08f,
                -2.67079385394061173391e-07f, +1.11738753912010371815e-06f,
                -4.41673835845875056359e-06f, +1.64484480707288970893e-05f,
                -5.75419501008210370398e-05f, +1.88502885095841655729e-04f,
                -5.76375574538582365885e-04f, +1.63947561694133579842e-03f,
                -4.32430999505057594430e-03f, +1.05464603945949983183e-02f,
                -2.37374148058994688156e-02f, +4.93052842396707084878e-02f,
                -9.49010970480476444210e-02f, +1.71620901522208775349e-01f,
                -3.04682672343198398683e-01f, +6.76795274409476084995e-01f,
            };
            return ::expf(x) * chbevl_u(x * 0.5f - 2.0f, A);
        }
        static constexpr float B[25] = {
            -7.23318048787475395456e-18f, -4.83050448594418207126e-18f,
            +4.46562142029675999901e-17f, +3.46122286769746109310e-17f,
            -2.82762398051658348494e-16f, -3.42548561967721913462e-16f,
            +1.77256013305652638360e-15f, +3.81168066935262242075e-15f,
            -9.55484669882830764870e-15f, -4.15056934728722208663e-14f,
            +1.54008621752140982691e-14f, +3.85277838274214270114e-13f,
            +7.18012445138366623367e-13f, -1.79417853150680611778e-12f,
            -1.32158118404477131188e-11f, -3.14991652796324136454e-11f,
            +1.18891471078464383424e-11f, +4.94060238822496958910e-10f,
            +3.39623202570838634515e-09f, +2.26666899049817806459e-08f,
            +2.04891858946906374183e-07f, +2.89137052083475648297e-06f,
            +6.88975834691682398426e-05f, +3.36911647825569408990e-03f,
            +8.04490411014108831608e-01f,
        };
        return ::expf(x) * chbevl_u(32.0f / x - 2.0f, B) / ::sqrtf(x);
    }
};

Tensor digamma_cuda(const Tensor& self) {
#if !defined(USE_COREX)
    if (self.dtype() != DType::Float64) {
        return float_math_cuda(self, DigammaFastFn{}, "digamma");
    }
#endif
    return float_math_cuda(self, DigammaWideFn{}, "digamma");
}

Tensor& digamma_inplace_cuda(Tensor& self) {
    // In-place takes the same staging-buffer route as the allocating form: the
    // elementwise iterator is built for disjoint operands, so aliased
    // output/input is served by compute-and-hand-over.
    return write_out(self, digamma_cuda(self));
}

Tensor i0_cuda(const Tensor& self) {
    // Chebyshev expansion, valid over the whole range; see i0_cpu.
    return float_math_cuda(self, I0FastFn{}, "i0");
}

Tensor& i0_out_cuda(const Tensor& self, Tensor& out) {
    // The destination is written by the same launch that reads the operand, so
    // the in-place form needs no staging copy.
    return float_math_out(self, out, I0FastFn{}, "i0");
}

void nan_to_num_into(const Tensor& self, Tensor& out, double nan_v,
                     const std::optional<double>& posinf, const std::optional<double>& neginf) {
    if (out.numel() == 0) return;
    if (isIntegralType(self.dtype(), true)) {
        out.copy_(self);
        return;
    }

    TensorIterator iter = TensorIteratorConfig()
        .check_all_same_dtype(true)
        .add_output(out)
        .add_const_input(self)
        .build();
    if (isComplexType(self.dtype())) {
        switch (self.dtype()) {
            case DType::ComplexFloat: {
                using value_t = float;
                using complex_t = tensorplay::complex<value_t>;
                value_t nan_replacement = static_cast<value_t>(nan_v);
                value_t posinf_replacement = posinf.has_value()
                    ? static_cast<value_t>(*posinf)
                    : std::numeric_limits<value_t>::max();
                value_t neginf_replacement = neginf.has_value()
                    ? static_cast<value_t>(*neginf)
                    : std::numeric_limits<value_t>::lowest();
                gpu_kernel(iter, [nan_replacement, posinf_replacement, neginf_replacement] __host__ __device__(tensorplay::complex<float> value) -> tensorplay::complex<float> {
                    return tensorplay::complex<float>(
                        nan_to_num_replace_cuda(
                            value.real(), nan_replacement, posinf_replacement,
                            neginf_replacement),
                        nan_to_num_replace_cuda(
                            value.imag(), nan_replacement, posinf_replacement,
                            neginf_replacement));
                });
                break;
            }
            case DType::ComplexDouble: {
                using value_t = double;
                using complex_t = tensorplay::complex<value_t>;
                value_t nan_replacement = static_cast<value_t>(nan_v);
                value_t posinf_replacement = posinf.has_value()
                    ? static_cast<value_t>(*posinf)
                    : std::numeric_limits<value_t>::max();
                value_t neginf_replacement = neginf.has_value()
                    ? static_cast<value_t>(*neginf)
                    : std::numeric_limits<value_t>::lowest();
                gpu_kernel(iter, [nan_replacement, posinf_replacement, neginf_replacement] __host__ __device__(tensorplay::complex<double> value) -> tensorplay::complex<double> {
                    return tensorplay::complex<double>(
                        nan_to_num_replace_cuda(
                            value.real(), nan_replacement, posinf_replacement,
                            neginf_replacement),
                        nan_to_num_replace_cuda(
                            value.imag(), nan_replacement, posinf_replacement,
                            neginf_replacement));
                });
                break;
            }
            default:
                TP_THROW(NotImplementedError,
                         "nan_to_num: reduced complex types are not supported on CUDA");
        }
    } else {
#define TP_NTN_FLOAT(ctype, name_) \
        case DType::name_: { \
            ctype nan_replacement = static_cast<ctype>(nan_v); \
            ctype posinf_replacement = posinf.has_value() \
                ? static_cast<ctype>(*posinf) \
                : std::numeric_limits<ctype>::max(); \
            ctype neginf_replacement = neginf.has_value() \
                ? static_cast<ctype>(*neginf) \
                : std::numeric_limits<ctype>::lowest(); \
            gpu_kernel(iter, [nan_replacement, posinf_replacement, neginf_replacement] __host__ __device__(ctype value) -> ctype { \
                return nan_to_num_replace_cuda( \
                    value, nan_replacement, posinf_replacement, \
                    neginf_replacement); \
            }); \
            break; \
        }
        switch (self.dtype()) {
            TP_NTN_FLOAT(float, Float32)
            TP_NTN_FLOAT(double, Float64)
            TP_NTN_FLOAT(Half, Float16)
            TP_NTN_FLOAT(BFloat16, BFloat16)
            default: TP_THROW(TypeError, "nan_to_num: unsupported dtype");
        }
#undef TP_NTN_FLOAT
    }
    CUDA_CHECK(cudaGetLastError());
}

Tensor nan_to_num_cuda(const Tensor& self, const Scalar& nan,
                       const std::optional<Scalar>& posinf, const std::optional<Scalar>& neginf) {
    Tensor out = Tensor::empty(shape_of(self), self.dtype(), self.device());
    nan_to_num_into(self, out, nan.toDouble(),
                    posinf.has_value() ? std::optional<double>(posinf->toDouble()) : std::nullopt,
                    neginf.has_value() ? std::optional<double>(neginf->toDouble()) : std::nullopt);
    return out;
}

Tensor& nan_to_num_out_cuda(const Tensor& self, std::optional<double> nan,
                            std::optional<double> posinf,
                            std::optional<double> neginf, Tensor& out) {
    if (destination_takes(out, self.device(), self.dtype(), shape_of(self)) &&
        read_while_write_is_safe(self, out)) {
        nan_to_num_into(self, out, nan.value_or(0.0), posinf, neginf);
        return out;
    }
    return write_out(out, nan_to_num_cuda(self, Scalar(nan.value_or(0.0)),
                                          posinf.has_value() ? std::optional<Scalar>(Scalar(*posinf)) : std::nullopt,
                                          neginf.has_value() ? std::optional<Scalar>(Scalar(*neginf)) : std::nullopt));
}

}  // namespace

TENSORPLAY_LIBRARY_IMPL(CUDA, UnaryMathKernels) {
    m.impl("digamma", digamma_cuda);
    m.impl("digamma_", digamma_inplace_cuda);
    m.impl("i0", i0_cuda);
    m.impl("i0.out", i0_out_cuda);
    m.impl("nan_to_num", nan_to_num_cuda);
    m.impl("nan_to_num.out", nan_to_num_out_cuda);
}

}  // namespace cuda
}  // namespace tensorplay
