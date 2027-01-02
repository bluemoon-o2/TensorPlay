// Special unary CUDA kernels: the Gaussian distribution functions and the
// entropy term.
#include "SpecialKernelUtils.cuh"

#include <SpecialMath.h>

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

struct ErfcxFn {
    template <typename T>
    __device__ T operator()(T x) const { return calc_erfcx(x); }
    // Single precision answers through the device erfcx: the shared rational
    // walks its coefficients in the wide type, which costs more than the
    // element pass it feeds.
    __device__ float operator()(float x) const {
#ifdef __CUDA_ARCH__
        return ::erfcxf(x);
#else
        return calc_erfcx(x);
#endif
    }
};
template <int N>
__device__ inline float polevl_f32(float x, const float (&c)[N]) {
    float r = c[0];
    #pragma unroll
    for (int i = 1; i < N; ++i) {
        r = r * x + c[i];
    }
    return r;
}

struct NdtrFn {
    template <typename T>
    __device__ T operator()(T x) const { return calc_ndtr(x); }
    __device__ float operator()(float x) const {
        return 0.5f * ::erfcf(-x * 0.70710678118654752440f);
    }
};
struct NdtriFn {
    template <typename T>
    __device__ T operator()(T x) const { return calc_ndtri(x); }
    __device__ float operator()(float y0) const {
        constexpr float kSqrt2Pi = 2.50662827463100050242f;
        constexpr float kExpNeg2 = 0.13533528323661269189f;
        static constexpr float P0[5] = {
            -5.99633501014107895267e1f,
            9.80010754185999661536e1f,
            -5.66762857469070293439e1f,
            1.39312609387279679503e1f,
            -1.23916583867381258016e0f,
        };
        static constexpr float Q0[9] = {
            1.00000000000000000000e0f,
            1.95448858338141759834e0f,
            4.67627912898881538453e0f,
            8.63602421390890590575e1f,
            -2.25462687854119370527e2f,
            2.00260212380060660359e2f,
            -8.20372256168333339912e1f,
            1.59056225126211695515e1f,
            -1.18331621121330003142e0f,
        };
        static constexpr float P1[9] = {
            4.05544892305962419923e0f,
            3.15251094599893866154e1f,
            5.71628192246421288162e1f,
            4.40805073893200834700e1f,
            1.46849561928858024014e1f,
            2.18663306850790267539e0f,
            -1.40256079171354495875e-1f,
            -3.50424626827848203418e-2f,
            -8.57456785154685413611e-4f,
        };
        static constexpr float Q1[9] = {
            1.00000000000000000000e0f,
            1.57799883256466749731e1f,
            4.53907635128879210584e1f,
            4.13172038254672030440e1f,
            1.50425385692907503408e1f,
            2.50464946208309415979e0f,
            -1.42182922854787788574e-1f,
            -3.80806407691578277194e-2f,
            -9.33259480895457427372e-4f,
        };
        static constexpr float P2[9] = {
            3.23774891776946035970e0f,
            6.91522889068984211695e0f,
            3.93881025292474443415e0f,
            1.33303460815807542389e0f,
            2.01485389549179081538e-1f,
            1.23716634817820021358e-2f,
            3.01581553508235416007e-4f,
            2.65806974686737550832e-6f,
            6.23974539184983293730e-9f,
        };
        static constexpr float Q2[9] = {
            1.00000000000000000000e0f,
            6.02427039364742014255e0f,
            3.67983563856160859403e0f,
            1.37702099489081330271e0f,
            2.16236993594496635890e-1f,
            1.34204006088543189037e-2f,
            3.28014464682127739104e-4f,
            2.89247864745380683936e-6f,
            6.79019408009981274425e-9f,
        };
        if (y0 == 0.0f) return -std::numeric_limits<float>::infinity();
        if (y0 == 1.0f) return std::numeric_limits<float>::infinity();
        if (y0 < 0.0f || y0 > 1.0f || y0 != y0) return std::numeric_limits<float>::quiet_NaN();
        bool left = true;
        float y = y0;
        if (y > 1.0f - kExpNeg2) {
            y = 1.0f - y;
            left = false;
        }
        if (y > kExpNeg2) {
            y -= 0.5f;
            const float y2 = y * y;
            const float x = y + y * (y2 * polevl_f32(y2, P0) / polevl_f32(y2, Q0));
            return x * kSqrt2Pi;
        }
        float x = ::sqrtf(-2.0f * ::logf(y));
        const float x0 = x - ::logf(x) / x;
        const float z = 1.0f / x;
        const float x1 = (x < 8.0f)
            ? z * polevl_f32(z, P1) / polevl_f32(z, Q1)
            : z * polevl_f32(z, P2) / polevl_f32(z, Q2);
        x = x0 - x1;
        return left ? -x : x;
    }
};
struct LogNdtrFn {
    template <typename T>
    __device__ T operator()(T x) const { return calc_log_ndtr(x); }
    // The same split as the wide form, with the single-precision device
    // functions for both tails; the far left keeps its relative digits
    // because erfcx is evaluated before the square is subtracted.
    __device__ float operator()(float x) const {
#ifdef __CUDA_ARCH__
        const float t = x * 0.70710678118654752440f;
        if (x < -1.0f) {
            return ::logf(::erfcxf(-t) * 0.5f) - t * t;
        }
        return ::log1pf(-::erfcf(t) * 0.5f);
#else
        return calc_log_ndtr(x);
#endif
    }
};
struct EntrFn {
    template <typename T>
    __device__ T operator()(T x) const { return calc_entr(x); }
    __device__ float operator()(float x) const {
        if (x != x) return x;
        if (x > 0.0f) return -x * ::logf(x);
        if (x == 0.0f) return 0.0f;
        return -std::numeric_limits<float>::infinity();
    }
};

Tensor erfcx_cuda(const Tensor& self) {
    return typed_math_cuda(self, ErfcxFn{});
}
Tensor ndtr_cuda(const Tensor& self) {
    return typed_math_cuda(self, NdtrFn{});
}
Tensor ndtri_cuda(const Tensor& self) {
    return typed_math_cuda(self, NdtriFn{});
}
Tensor log_ndtr_cuda(const Tensor& self) {
    return typed_math_cuda(self, LogNdtrFn{});
}
Tensor entr_cuda(const Tensor& self) {
    return typed_math_cuda(self, EntrFn{});
}
}  // namespace

TENSORPLAY_LIBRARY_IMPL(CUDA, SpecialUnaryKernels) {
    m.impl("erfcx", erfcx_cuda);
    m.impl("ndtr", ndtr_cuda);
    m.impl("ndtri", ndtri_cuda);
    m.impl("log_ndtr", log_ndtr_cuda);
    m.impl("entr", entr_cuda);
}

}  // namespace tensorplay::cuda
