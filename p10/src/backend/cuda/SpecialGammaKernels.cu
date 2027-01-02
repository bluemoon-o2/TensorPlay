// Special unary CUDA kernels: the Airy function, the polygamma family and
// the mantissa/exponent split.
#include "SpecialKernelUtils.cuh"
#include "CUDALoops.cuh"

#include <SpecialMath.h>

#include <cstdint>
#include <limits>
#include <tuple>

namespace tensorplay::cuda {
namespace {

using special_detail::typed_math_cuda;
using tensorplay::special_math::airy_ai_forward;
using tensorplay::special_math::bessel_j0_forward;
using tensorplay::special_math::bessel_j1_forward;
using tensorplay::special_math::bessel_y0_forward;
using tensorplay::special_math::bessel_y1_forward;
using tensorplay::special_math::calc_entr;
using tensorplay::special_math::calc_erfcx;
using tensorplay::special_math::calc_i0e;
using tensorplay::special_math::calc_i1e;
using tensorplay::special_math::calc_log_ndtr;
using tensorplay::special_math::calc_ndtr;
using tensorplay::special_math::calc_ndtri;
using tensorplay::special_math::calc_polygamma;
using tensorplay::special_math::modified_bessel_i0_forward;
using tensorplay::special_math::modified_bessel_i1_forward;
using tensorplay::special_math::modified_bessel_k0_forward;
using tensorplay::special_math::modified_bessel_k1_forward;
using tensorplay::special_math::scaled_modified_bessel_k0_forward;
using tensorplay::special_math::scaled_modified_bessel_k1_forward;
using tensorplay::special_math::spherical_bessel_j0_forward;

struct AiryAiFn {
    template <typename T>
    __device__ T operator()(T x) const { return airy_ai_forward(x); }
};

__device__ inline double polygamma_digamma(double x) {
    if (x == 0.0) {
        return ::copysign(std::numeric_limits<double>::infinity(), -x);
    }
    if (x < 0.0) {
        if (x == ::trunc(x)) {
            return ::nan("");
        }
        double integer_part = 0.0;
        const double fraction = ::modf(x, &integer_part);
        return polygamma_digamma(1.0 - x) -
            (M_PI / ::tan(M_PI * fraction));
    }
    double result = 0.0;
    while (x < 10.0) {
        result -= 1.0 / x;
        x += 1.0;
    }
    if (x == 10.0) {
        return result + 2.25175258906672110764;
    }
    const double inverse = 1.0 / x;
    const double inverse_square = inverse * inverse;
    result += ::log(x) - 0.5 * inverse - inverse_square * (
        1.0 / 12.0 - inverse_square * (
            1.0 / 120.0 - inverse_square * (
                1.0 / 252.0 - inverse_square * (
                    1.0 / 240.0 - inverse_square / 132.0))));
    return result;
}

__device__ inline double polygamma_trigamma(double x) {
    double sign = 1.0;
    double result = 0.0;
    if (x < 0.5) {
        sign = -1.0;
        const double sine = ::sin(M_PI * x);
        result -= (M_PI * M_PI) / (sine * sine);
        x = 1.0 - x;
    }
    for (int i = 0; i < 6; ++i) {
        result += 1.0 / (x * x);
        x += 1.0;
    }
    const double inverse_square = 1.0 / (x * x);
    result += (1.0 + 0.5 / x + inverse_square * (
        1.0 / 6.0 - inverse_square * (
            1.0 / 30.0 - inverse_square / 42.0))) / x;
    return sign * result;
}

__device__ inline float polygamma_digamma_f32(float x) {
    if (x == 0.0f) {
        return ::copysignf(std::numeric_limits<float>::infinity(), -x);
    }
    if (x != x) {
        return x;
    }
    float result = 0.0f;
    if (x < 0.0f) {
        if (x == ::truncf(x)) {
            return ::nanf("");
        }
        float integer_part = 0.0f;
        const float fraction = ::modff(x, &integer_part);
        float s = 0.0f;
        float c = 0.0f;
        ::sincospif(fraction, &s, &c);
        result = -3.14159265358979323846f * (c / s);
        x = 1.0f - x;
    }
    if (x < 1.0e-6f) {
        return result - 1.0f / x - 0.5772156649015328606f;
    }
    while (x < 4.0f) {
        result -= (x * (3.0f * x + 6.0f) + 2.0f) / (x * (x + 1.0f) * (x + 2.0f));
        x += 3.0f;
    }
    if (x < 5.0f) {
        result -= (2.0f * x + 1.0f) / (x * (x + 1.0f));
        x += 2.0f;
    }
    if (x < 6.0f) {
        result -= 1.0f / x;
        x += 1.0f;
    }
    float y = 0.0f;
    if (x < 1.0e17f) {
        const float inv = 1.0f / x;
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
    return result + ::logf(x) - (0.5f / x) - y;
}

__device__ inline float polygamma_trigamma_f32(float x) {
    float sign = 1.0f;
    float result = 0.0f;
    if (x < 0.5f) {
        sign = -1.0f;
        const float sine = ::sinpif(x);
        result -= 9.86960440108935861883f / (sine * sine);
        x = 1.0f - x;
    }
    #pragma unroll
    for (int i = 0; i < 6; ++i) {
        result += 1.0f / (x * x);
        x += 1.0f;
    }
    const float inv = 1.0f / x;
    const float inverse_square = inv * inv;
    result += inv * (1.0f + 0.5f * inv + inverse_square * (
        (1.0f / 6.0f) - inverse_square * (
            (1.0f / 30.0f) - inverse_square * (1.0f / 42.0f))));
    return sign * result;
}

__device__ inline float pow_neg_int_f32(float a, int m) {
    const float inv0 = 1.0f / a;
    if (m == 3) {
        return (inv0 * inv0) * inv0;
    }
    if (m == 4) {
        const float inv2 = inv0 * inv0;
        return inv2 * inv2;
    }
    float inv = inv0;
    float r = 1.0f;
    int e = m;
    while (e > 0) {
        if (e & 1) r *= inv;
        e >>= 1;
        if (e > 0) inv *= inv;
    }
    return r;
}

__device__ inline float zeta_int_f32(int m, float q) {
    constexpr float kMachEps = 2.98023223876953125e-8f;
    static constexpr float kBernoulliDenom[12] = {
        12.0f,
        -720.0f,
        30240.0f,
        -1209600.0f,
        47900160.0f,
        -1.8924375803183791606e9f,
        7.47242496e10f,
        -2.950130727918164224e12f,
        1.1646782814350067249e14f,
        -4.5979787224074726105e15f,
        1.8152105401943546773e17f,
        -7.1661652561756670113e18f,
    };
    if (q != q) {
        return q;
    }
    if (q <= 0.0f && q == ::floorf(q)) {
        return std::numeric_limits<float>::infinity();
    }
    float s = pow_neg_int_f32(q, m);
    float a = q;
    float b = 0.0f;
    int i = 0;
    while ((i < 9) || (a <= 9.0f)) {
        ++i;
        a += 1.0f;
        b = pow_neg_int_f32(a, m);
        s += b;
        if ((-kMachEps * s < b) && (b < kMachEps * s)) {
            return s;
        }
    }
    const float w = a;
    const float inv_w = 1.0f / w;
    const float x = static_cast<float>(m);
    s += b * w / (x - 1.0f);
    s -= 0.5f * b;
    a = 1.0f;
    float k = 0.0f;
    for (int j = 0; j < 12; ++j) {
        a *= x + k;
        b *= inv_w;
        float t = a * b / kBernoulliDenom[j];
        s += t;
        t = ::fabsf(t / s);
        if (t < kMachEps) {
            return s;
        }
        k += 1.0f;
        a *= x + k;
        b *= inv_w;
        k += 1.0f;
    }
    return s;
}

struct PolygammaFn {
    int n;
    float signed_fac_f32;

    __device__ float operator()(float x) const {
        if (n == 0) {
            return polygamma_digamma_f32(x);
        }
        if (n == 1) {
            return polygamma_trigamma_f32(x);
        }
        return signed_fac_f32 * zeta_int_f32(n + 1, x);
    }

    __device__ double operator()(double x) const {
        if (n == 0) {
            return polygamma_digamma(x);
        }
        if (n == 1) {
            return polygamma_trigamma(x);
        }
        return calc_polygamma(x, n);
    }
};

Tensor airy_ai_cuda(const Tensor& self) {
    return typed_math_cuda(self, AiryAiFn{});
}

Tensor polygamma_cuda(int64_t n, const Tensor& self) {
    if (n < 0) {
        TP_THROW(RuntimeError, "polygamma(n, x) does not support negative n");
    }
    if (n > std::numeric_limits<int>::max()) {
        TP_THROW(RuntimeError, "polygamma order is too large: ", n);
    }
    const int order = static_cast<int>(n);
    const float signed_fac = order >= 2
        ? ((order & 1) ? 1.0f : -1.0f) *
              std::exp(std::lgamma(static_cast<float>(order) + 1.0f))
        : 0.0f;
    return typed_math_cuda(self, PolygammaFn{order, signed_fac});
}

std::tuple<Tensor, Tensor> frexp_cuda(const Tensor& self) {
    if (!isFloatingType(self.dtype())) {
        TP_THROW(RuntimeError, "frexp(): only supports floating-point dtypes");
    }
    const DType compute_dtype = self.dtype() == DType::Float64
        ? DType::Float64 : DType::Float32;
    Tensor input = self.dtype() == compute_dtype
        ? self : self.to(compute_dtype);
    Tensor mantissa = Tensor::empty(
        special_detail::shape_of(input), compute_dtype, input.device());
    Tensor exponent = Tensor::empty(
        special_detail::shape_of(input), DType::Int32, input.device());
    if (input.numel() > 0) {
        TensorIterator iter = TensorIteratorConfig()
            .check_all_same_dtype(false)
            .add_output(mantissa)
            .add_output(exponent)
            .add_input(input)
            .build();
        if (compute_dtype == DType::Float64) {
            gpu_kernel_multiple_outputs(
                iter, [] __host__ __device__ (double value) -> std::tuple<double, int32_t> {
                    int exponent_value = 0;
                    const double mantissa_value = ::frexp(value, &exponent_value);
                    return {mantissa_value, static_cast<int32_t>(exponent_value)};
                });
        } else {
            gpu_kernel_multiple_outputs(
                iter, [] __host__ __device__ (float value) -> std::tuple<float, int32_t> {
                    int exponent_value = 0;
                    const float mantissa_value = ::frexp(value, &exponent_value);
                    return {mantissa_value, static_cast<int32_t>(exponent_value)};
                });
        }
    }
    if (compute_dtype != self.dtype()) {
        mantissa = mantissa.to(self.dtype());
    }
    return {mantissa, exponent};
}
}  // namespace

TENSORPLAY_LIBRARY_IMPL(CUDA, SpecialUnaryKernels) {
    m.impl("airy_ai", airy_ai_cuda);
    m.impl("polygamma", polygamma_cuda);
    m.impl("frexp", frexp_cuda);
}

}  // namespace tensorplay::cuda
