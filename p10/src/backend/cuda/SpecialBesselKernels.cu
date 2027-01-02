// Special unary CUDA kernels: the ordinary and spherical Bessel functions.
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

template <int N>
__device__ inline float bessel_polevl_f32(float x, const float (&c)[N]) {
    float r = c[0];
    #pragma unroll
    for (int i = 1; i < N; ++i) {
        r = r * x + c[i];
    }
    return r;
}

__device__ inline float bessel_j1_small_f32(float x) {
    static constexpr float kRP[4] = {
        -8.99971225705559398224e+08f,
        +4.52228297998194034323e+11f,
        -7.27494245221818276015e+13f,
        +3.68295732863852883286e+15f,
    };
    static constexpr float kRQ[8] = {
        +6.20836478118054335476e+02f,
        +2.56987256757748830383e+05f,
        +8.35146791431949253037e+07f,
        +2.21511595479792499675e+10f,
        +4.74914122079991414898e+12f,
        +7.84369607876235854894e+14f,
        +8.95222336184627338078e+16f,
        +5.32278620332680085395e+18f,
    };
    const float x2 = x * x;
    return (bessel_polevl_f32(x2, kRP) / bessel_polevl_f32(x2, kRQ)) * x *
           (x2 - 1.46819706421238932572e+01f) *
           (x2 - 4.92184563216946036703e+01f);
}

__device__ inline float bessel_j1_asymp_f32(float x, bool is_y1) {
    if (::isinf(x)) return 0.0f;
    static constexpr float kPP[7] = {
        +7.62125616208173112003e-04f,
        +7.31397056940917570436e-02f,
        +1.12719608129684925192e+00f,
        +5.11207951146807644818e+00f,
        +8.42404590141772420927e+00f,
        +5.21451598682361504063e+00f,
        +1.00000000000000000254e+00f,
    };
    static constexpr float kPQ[7] = {
        +5.71323128072548699714e-04f,
        +6.88455908754495404082e-02f,
        +1.10514232634061696926e+00f,
        +5.07386386128601488557e+00f,
        +8.39985554327604159757e+00f,
        +5.20982848682361821619e+00f,
        +9.99999999999999997461e-01f,
    };
    static constexpr float kQP[8] = {
        +5.10862594750176621635e-02f,
        +4.98213872951233449420e+00f,
        +7.58238284132545283818e+01f,
        +3.66779609360150777800e+02f,
        +7.10856304998926107277e+02f,
        +5.97489612400613639965e+02f,
        +2.11688757100572135698e+02f,
        +2.52070205858023719784e+01f,
    };
    static constexpr float kQQ[7] = {
        +7.42373277035675149943e+01f,
        +1.05644886038262816351e+03f,
        +4.98641058337653607651e+03f,
        +9.56231892404756170795e+03f,
        +7.99704160447350683650e+03f,
        +2.82619278517639096600e+03f,
        +3.36093607810698293419e+02f,
    };
    const float inv = 5.0f / x;
    const float z = inv * inv;
    const float p = bessel_polevl_f32(z, kPP) / bessel_polevl_f32(z, kPQ);
    const float q = inv * (bessel_polevl_f32(z, kQP) / bessel_polevl_f32(z, kQQ));
    float s = 0.0f;
    float c = 0.0f;
    ::sincosf(x - 2.35619449019234492885f, &s, &c);
    const float trig = is_y1 ? (p * s + q * c) : (p * c - q * s);
    return trig * 0.79788456080286535588f / ::sqrtf(x);
}

__device__ inline float bessel_j1_f32(float v) {
    const float x = ::fabsf(v);
    const float mag = (x <= 5.0f) ? bessel_j1_small_f32(x)
                                  : bessel_j1_asymp_f32(x, false);
    return ::copysignf(mag, v);
}

__device__ inline float bessel_y1_f32(float x) {
    if (x <= 5.0f) {
        if (x == 0.0f) return -std::numeric_limits<float>::infinity();
        if (x < 0.0f) return std::numeric_limits<float>::quiet_NaN();
        static constexpr float kYP[6] = {
            +1.26320474790178026440e+09f,
            -6.47355876379160291031e+11f,
            +1.14509511541823727583e+14f,
            -8.12770255501325109621e+15f,
            +2.02439475713594898196e+17f,
            -7.78877196265950026825e+17f,
        };
        static constexpr float kYQ[8] = {
            +5.94301592346128195359e+02f,
            +2.35564092943068577943e+05f,
            +7.34811944459721705660e+07f,
            +1.87601316108706159478e+10f,
            +3.88231277496238566008e+12f,
            +6.20557727146953693363e+14f,
            +6.87141087355300489866e+16f,
            +3.97270608116560655612e+18f,
        };
        const float x2 = x * x;
        return x * (bessel_polevl_f32(x2, kYP) / bessel_polevl_f32(x2, kYQ)) +
               0.63661977236758134308f * (bessel_j1_small_f32(x) * ::logf(x) - 1.0f / x);
    }
    return bessel_j1_asymp_f32(x, true);
}

struct BesselJ0Fn {
    template <typename T>
    __device__ T operator()(T x) const { return bessel_j0_forward(x); }
};
struct BesselJ1Fn {
    template <typename T>
    __device__ T operator()(T x) const { return bessel_j1_forward(x); }
    __device__ float operator()(float x) const { return bessel_j1_f32(x); }
};
struct BesselY0Fn {
    template <typename T>
    __device__ T operator()(T x) const { return bessel_y0_forward(x); }
};
struct BesselY1Fn {
    template <typename T>
    __device__ T operator()(T x) const { return bessel_y1_forward(x); }
    __device__ float operator()(float x) const { return bessel_y1_f32(x); }
};
struct SphericalBesselJ0Fn {
    template <typename T>
    __device__ T operator()(T x) const { return spherical_bessel_j0_forward(x); }
};

Tensor bessel_j0_cuda(const Tensor& self) {
    return typed_math_cuda(self, BesselJ0Fn{});
}
Tensor bessel_j1_cuda(const Tensor& self) {
    return typed_math_cuda(self, BesselJ1Fn{});
}
Tensor bessel_y0_cuda(const Tensor& self) {
    return typed_math_cuda(self, BesselY0Fn{});
}
Tensor bessel_y1_cuda(const Tensor& self) {
    return typed_math_cuda(self, BesselY1Fn{});
}
Tensor spherical_bessel_j0_cuda(const Tensor& self) {
    return typed_math_cuda(self, SphericalBesselJ0Fn{});
}
}  // namespace

TENSORPLAY_LIBRARY_IMPL(CUDA, SpecialUnaryKernels) {
    m.impl("bessel_j0", bessel_j0_cuda);
    m.impl("bessel_j1", bessel_j1_cuda);
    m.impl("bessel_y0", bessel_y0_cuda);
    m.impl("bessel_y1", bessel_y1_cuda);
    m.impl("spherical_bessel_j0", spherical_bessel_j0_cuda);
}

}  // namespace tensorplay::cuda
