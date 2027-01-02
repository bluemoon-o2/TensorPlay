// Special binary CUDA kernels: the Hermite, Laguerre and Legendre
// polynomials.
#include "SpecialKernelUtils.cuh"

#include <SpecialMath.h>
#include "OutWrite.h"

namespace tensorplay::cuda {
namespace {

using special_detail::binary_float_cuda;
using special_detail::shape_of;
using special_detail::typed_binary_cuda;
using special_detail::TypedMathBinary;
using tensorplay::special_math::calc_xlog1py;
using tensorplay::special_math::calc_xlogy;
using tensorplay::special_math::chebyshev_polynomial_t_forward;
using tensorplay::special_math::chebyshev_polynomial_u_forward;
using tensorplay::special_math::chebyshev_polynomial_v_forward;
using tensorplay::special_math::chebyshev_polynomial_w_forward;
using tensorplay::special_math::hermite_polynomial_h_forward;
using tensorplay::special_math::hermite_polynomial_he_forward;
using tensorplay::special_math::laguerre_polynomial_l_forward;
using tensorplay::special_math::legendre_polynomial_p_forward;
using tensorplay::special_math::shifted_chebyshev_polynomial_t_forward;
using tensorplay::special_math::shifted_chebyshev_polynomial_u_forward;
using tensorplay::special_math::shifted_chebyshev_polynomial_v_forward;
using tensorplay::special_math::shifted_chebyshev_polynomial_w_forward;
using tensorplay::special_math::zeta;
using tensorplay::special_math::zeta_scalar;

struct HermiteHFn {
    __host__ __device__ double operator()(double a, double b) const {
        return hermite_polynomial_h_forward(a, b);
    }
    __host__ __device__ float runf(float a, float b) const {
        if (!(b >= 0.0f && b <= 128.0f)) {
            return hermite_polynomial_h_forward(a, b);
        }
        const int n = static_cast<int>(b);
        if (n == 0) return 1.0f;
        const float two_x = a + a;
        if (n == 1) return two_x;
        const float x2 = a * a;
        if (n == 2) return 4.0f * x2 - 2.0f;
        if (n == 3) return (8.0f * x2 - 12.0f) * a;
        float p = 1.0f;
        float q = two_x;
        float r = 0.0f;
        const int limit = n + n;
        for (int k = 2; k < limit; k += 2) {
            r = two_x * q - static_cast<float>(k) * p;
            p = q;
            q = r;
        }
        return r;
    }
};

struct HermiteHeFn {
    __host__ __device__ double operator()(double a, double b) const {
        return hermite_polynomial_he_forward(a, b);
    }
    __host__ __device__ float runf(float a, float b) const {
        if (!(b >= 0.0f && b <= 128.0f)) {
            return hermite_polynomial_he_forward(a, b);
        }
        const int n = static_cast<int>(b);
        if (n == 0) return 1.0f;
        if (n == 1) return a;
        float p = 1.0f;
        float q = a;
        float r = a;
        for (int k = 1; k < n; ++k) {
            r = a * q - static_cast<float>(k) * p;
            p = q;
            q = r;
        }
        return r;
    }
};

struct LaguerreLFn {
    __host__ __device__ double operator()(double a, double b) const {
        return laguerre_polynomial_l_forward(a, b);
    }
    __host__ __device__ float runf(float a, float b) const {
        if (!(b >= 0.0f && b <= 16777216.0f)) {
            return laguerre_polynomial_l_forward(a, b);
        }
        const int n = static_cast<int>(b);
        if (a == 0.0f || n == 0) return 1.0f;
        const float one_minus_x = 1.0f - a;
        if (n == 1) return one_minus_x;
        float p = 1.0f;
        float q = one_minus_x;
        float r = q;
        float fk = 1.0f;
        for (int k = 1; k < n && (q == q); ++k) {
            const float fkp1 = fk + 1.0f;
            r = (((fk + fk) + one_minus_x) * q - fk * p) / fkp1;
            p = q;
            q = r;
            fk = fkp1;
        }
        return r;
    }
};

struct LegendrePFn {
    __host__ __device__ double operator()(double a, double b) const {
        return legendre_polynomial_p_forward(a, b);
    }
    __host__ __device__ float runf(float a, float b) const {
        if (!(b >= 0.0f && b <= 16777216.0f)) {
            return legendre_polynomial_p_forward(a, b);
        }
        const int n = static_cast<int>(b);
        if (::fabsf(a) == 1.0f) {
            return (a > 0.0f || (n & 1) == 0) ? 1.0f : -1.0f;
        }
        if (n == 0) return 1.0f;
        if (n == 1) return a;
        float p = 1.0f;
        float q = a;
        float r = q;
        float fk = 1.0f;
        for (int k = 1; k < n && (q == q); ++k) {
            const float fkp1 = fk + 1.0f;
            r = ((fk + fkp1) * a * q - fk * p) / fkp1;
            p = q;
            q = r;
            fk = fkp1;
        }
        return r;
    }
};

Tensor hermite_polynomial_h_cuda(const Tensor& x, const Tensor& n) {
    return binary_float_cuda(x, n, HermiteHFn{}, "hermite_polynomial_h");
}
Tensor hermite_polynomial_he_cuda(const Tensor& x, const Tensor& n) {
    return binary_float_cuda(x, n, HermiteHeFn{}, "hermite_polynomial_he");
}
Tensor laguerre_polynomial_l_cuda(const Tensor& x, const Tensor& n) {
    return binary_float_cuda(x, n, LaguerreLFn{}, "laguerre_polynomial_l");
}
Tensor legendre_polynomial_p_cuda(const Tensor& x, const Tensor& n) {
    return binary_float_cuda(x, n, LegendrePFn{}, "legendre_polynomial_p");
}

Tensor special_hermite_polynomial_h_n_scalar_cuda(const Tensor& x, const Scalar& n) {
    return special_detail::binary_float_scalar_rhs_cuda(x, n, HermiteHFn{}, "hermite_polynomial_h");
}
Tensor special_hermite_polynomial_he_n_scalar_cuda(const Tensor& x, const Scalar& n) {
    return special_detail::binary_float_scalar_rhs_cuda(x, n, HermiteHeFn{}, "hermite_polynomial_he");
}
Tensor special_laguerre_polynomial_l_n_scalar_cuda(const Tensor& x, const Scalar& n) {
    return special_detail::binary_float_scalar_rhs_cuda(x, n, LaguerreLFn{}, "laguerre_polynomial_l");
}
Tensor special_legendre_polynomial_p_n_scalar_cuda(const Tensor& x, const Scalar& n) {
    return special_detail::binary_float_scalar_rhs_cuda(x, n, LegendrePFn{}, "legendre_polynomial_p");
}
}  // namespace

TENSORPLAY_LIBRARY_IMPL(CUDA, SpecialBinaryKernels) {
    m.impl("hermite_polynomial_h", hermite_polynomial_h_cuda);
    m.impl("hermite_polynomial_he", hermite_polynomial_he_cuda);
    m.impl("laguerre_polynomial_l", laguerre_polynomial_l_cuda);
    m.impl("legendre_polynomial_p", legendre_polynomial_p_cuda);
    m.impl("special_hermite_polynomial_h.n_scalar", special_hermite_polynomial_h_n_scalar_cuda);
    m.impl("special_hermite_polynomial_he.n_scalar", special_hermite_polynomial_he_n_scalar_cuda);
    m.impl("special_laguerre_polynomial_l.n_scalar", special_laguerre_polynomial_l_n_scalar_cuda);
    m.impl("special_legendre_polynomial_p.n_scalar", special_legendre_polynomial_p_n_scalar_cuda);
}

}  // namespace tensorplay::cuda
