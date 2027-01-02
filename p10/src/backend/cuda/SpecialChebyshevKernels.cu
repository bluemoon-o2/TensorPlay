// Special binary CUDA kernels: the Chebyshev polynomials and their shifted
// variants.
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

struct ChebyshevTFn {
    __host__ __device__ double operator()(double a, double b) const {
        return chebyshev_polynomial_t_forward(a, b);
    }
    __host__ __device__ float runf(float a, float b) const {
        if (!(b >= 0.0f && b <= 16777216.0f)) {
            return chebyshev_polynomial_t_forward(a, b);
        }
        const int n = static_cast<int>(b);
        if (::fabsf(a) == 1.0f) {
            return (a > 0.0f || (n & 1) == 0) ? 1.0f : -1.0f;
        }
        if (n > 6 && ::fabsf(a) < 1.0f) {
            return ::cosf(static_cast<float>(n) * ::acosf(a));
        }
        if (n == 0) return 1.0f;
        if (n == 1) return a;
        const float two_x = a + a;
        float p = 1.0f;
        float q = a;
        float r = a;
        for (int k = 2; k <= n && (q == q); ++k) {
            r = two_x * q - p;
            p = q;
            q = r;
        }
        return r;
    }
};

struct ChebyshevUFn {
    __host__ __device__ double operator()(double a, double b) const {
        return chebyshev_polynomial_u_forward(a, b);
    }
    __host__ __device__ float runf(float a, float b) const {
        if (!(b >= 0.0f && b <= 16777216.0f)) {
            return chebyshev_polynomial_u_forward(a, b);
        }
        const int n = static_cast<int>(b);
        if (::fabsf(a) == 1.0f) {
            const float np1 = static_cast<float>(n + 1);
            return (a > 0.0f || (n & 1) == 0) ? np1 : -np1;
        }
        if (n > 8 && ::fabsf(a) < 1.0f) {
            const float theta = ::acosf(a);
            const float s = ::sinf(theta);
            const float np1 = static_cast<float>(n + 1);
            if (s != 0.0f) {
                return ::sinf(np1 * theta) / s;
            }
            return np1 * ::cosf(np1 * theta) / a;
        }
        if (n == 0) return 1.0f;
        const float two_x = a + a;
        if (n == 1) return two_x;
        float p = 1.0f;
        float q = two_x;
        float r = q;
        for (int k = 2; k <= n && (q == q); ++k) {
            r = two_x * q - p;
            p = q;
            q = r;
        }
        return r;
    }
};

struct ChebyshevVFn {
    __host__ __device__ double operator()(double a, double b) const {
        return chebyshev_polynomial_v_forward(a, b);
    }
    __host__ __device__ float runf(float a, float b) const {
        if (!(b >= 0.0f && b <= 16777216.0f)) {
            return chebyshev_polynomial_v_forward(a, b);
        }
        const int n = static_cast<int>(b);
        if (::fabsf(a) == 1.0f) {
            if (a > 0.0f) return 1.0f;
            const float v = static_cast<float>(n + n + 1);
            return ((n & 1) == 0) ? v : -v;
        }
        if (n > 8 && ::fabsf(a) < 1.0f) {
            const float theta = ::acosf(a);
            const float half_theta = theta * 0.5f;
            if (::sinf(half_theta) != 1.0f) {
                return ::cosf((static_cast<float>(n) + 0.5f) * theta) / ::cosf(half_theta);
            }
            const float v = static_cast<float>(n + n + 1);
            return ((n & 1) == 0) ? v : -v;
        }
        if (n == 0) return 1.0f;
        const float two_x = a + a;
        if (n == 1) return two_x - 1.0f;
        float p = 1.0f;
        float q = two_x - 1.0f;
        float r = q;
        for (int k = 2; k <= n && (q == q); ++k) {
            r = two_x * q - p;
            p = q;
            q = r;
        }
        return r;
    }
};

struct ChebyshevWFn {
    __host__ __device__ double operator()(double a, double b) const {
        return chebyshev_polynomial_w_forward(a, b);
    }
    __host__ __device__ float runf(float a, float b) const {
        if (!(b >= 0.0f && b <= 16777216.0f)) {
            return chebyshev_polynomial_w_forward(a, b);
        }
        const int n = static_cast<int>(b);
        if (::fabsf(a) == 1.0f) {
            if (a > 0.0f) return static_cast<float>(n + n + 1);
            return ((n & 1) == 0) ? 1.0f : -1.0f;
        }
        if (n > 8 && ::fabsf(a) < 1.0f) {
            const float theta = ::acosf(a);
            const float half_theta = theta * 0.5f;
            if (::cosf(half_theta) != 1.0f) {
                return ::sinf((static_cast<float>(n) + 0.5f) * theta) / ::sinf(half_theta);
            }
            if (a > 0.0f) return static_cast<float>(n + n + 1);
            return ((n & 1) == 0) ? 1.0f : -1.0f;
        }
        if (n == 0) return 1.0f;
        const float two_x = a + a;
        if (n == 1) return two_x + 1.0f;
        float p = 1.0f;
        float q = two_x + 1.0f;
        float r = q;
        for (int k = 2; k <= n && (q == q); ++k) {
            r = two_x * q - p;
            p = q;
            q = r;
        }
        return r;
    }
};

struct ShiftedChebyshevTFn {
    __host__ __device__ double operator()(double a, double b) const {
        return shifted_chebyshev_polynomial_t_forward(a, b);
    }
    __host__ __device__ float runf(float a, float b) const {
        if (!(b >= 0.0f && b <= 16777216.0f)) {
            return shifted_chebyshev_polynomial_t_forward(a, b);
        }
        const int n = static_cast<int>(b);
        if (a == 1.0f) return 1.0f;
        if (a == 0.0f) return ((n & 1) == 0) ? 1.0f : -1.0f;
        const float t = a + a - 1.0f;
        if (n > 6 && ::fabsf(t) < 1.0f) {
            return ::cosf(static_cast<float>(n) * ::acosf(t));
        }
        if (n == 0) return 1.0f;
        if (n == 1) return t;
        const float two_t = t + t;
        float p = 1.0f;
        float q = t;
        float r = q;
        for (int k = 2; k <= n && (q == q); ++k) {
            r = two_t * q - p;
            p = q;
            q = r;
        }
        return r;
    }
};

struct ShiftedChebyshevUFn {
    __host__ __device__ double operator()(double a, double b) const {
        return shifted_chebyshev_polynomial_u_forward(a, b);
    }
    __host__ __device__ float runf(float a, float b) const {
        if (!(b >= 0.0f && b <= 16777216.0f)) {
            return shifted_chebyshev_polynomial_u_forward(a, b);
        }
        const int n = static_cast<int>(b);
        if (a == 1.0f) return static_cast<float>(n + 1);
        if (a == 0.0f) {
            const float np1 = static_cast<float>(n + 1);
            return ((n & 1) == 0) ? np1 : -np1;
        }
        const float t = a + a - 1.0f;
        if (n > 6 && ::fabsf(t) < 1.0f) {
            const float theta = ::acosf(t);
            const float s = ::sinf(theta);
            const float np1 = static_cast<float>(n + 1);
            if (s != 0.0f) {
                return ::sinf(np1 * theta) / s;
            }
            return np1 * ::cosf(np1 * theta) / t;
        }
        if (n == 0) return 1.0f;
        const float two_t = t + t;
        if (n == 1) return two_t;
        float p = 1.0f;
        float q = two_t;
        float r = q;
        for (int k = 2; k <= n && (q == q); ++k) {
            r = two_t * q - p;
            p = q;
            q = r;
        }
        return r;
    }
};

struct ShiftedChebyshevVFn {
    __host__ __device__ double operator()(double a, double b) const {
        return shifted_chebyshev_polynomial_v_forward(a, b);
    }
    __host__ __device__ float runf(float a, float b) const {
        if (!(b >= 0.0f && b <= 16777216.0f)) {
            return shifted_chebyshev_polynomial_v_forward(a, b);
        }
        const int n = static_cast<int>(b);
        if (a == 1.0f) return 1.0f;
        if (a == 0.0f) {
            const float v = static_cast<float>(n + n + 1);
            return ((n & 1) == 0) ? v : -v;
        }
        const float t = a + a - 1.0f;
        if (n > 6 && ::fabsf(t) < 1.0f) {
            const float theta = ::acosf(t);
            const float half_theta = theta * 0.5f;
            if (::sinf(half_theta) != 1.0f) {
                return ::cosf((static_cast<float>(n) + 0.5f) * theta) / ::cosf(half_theta);
            }
            const float v = static_cast<float>(n + n + 1);
            return ((n & 1) == 0) ? v : -v;
        }
        if (n == 0) return 1.0f;
        const float two_t = t + t;
        if (n == 1) return two_t - 1.0f;
        float p = 1.0f;
        float q = two_t - 1.0f;
        float r = q;
        for (int k = 2; k <= n && (q == q); ++k) {
            r = two_t * q - p;
            p = q;
            q = r;
        }
        return r;
    }
};

struct ShiftedChebyshevWFn {
    __host__ __device__ double operator()(double a, double b) const {
        return shifted_chebyshev_polynomial_w_forward(a, b);
    }
    __host__ __device__ float runf(float a, float b) const {
        if (!(b >= 0.0f && b <= 16777216.0f)) {
            return shifted_chebyshev_polynomial_w_forward(a, b);
        }
        const int n = static_cast<int>(b);
        if (a == 1.0f) return static_cast<float>(n + n + 1);
        if (a == 0.0f) return ((n & 1) == 0) ? 1.0f : -1.0f;
        const float t = a + a - 1.0f;
        if (n > 4 && ::fabsf(t) < 1.0f) {
            const float theta = ::acosf(t);
            const float half_theta = theta * 0.5f;
            if (::cosf(half_theta) != 1.0f) {
                return ::sinf((static_cast<float>(n) + 0.5f) * theta) / ::sinf(half_theta);
            }
            return ((n & 1) == 0) ? 1.0f : -1.0f;
        }
        if (n == 0) return 1.0f;
        const float two_t = t + t;
        if (n == 1) return two_t + 1.0f;
        float p = 1.0f;
        float q = two_t + 1.0f;
        float r = q;
        for (int k = 2; k <= n && (q == q); ++k) {
            r = two_t * q - p;
            p = q;
            q = r;
        }
        return r;
    }
};

Tensor chebyshev_polynomial_t_cuda(const Tensor& x, const Tensor& n) {
    return binary_float_cuda(x, n, ChebyshevTFn{}, "chebyshev_polynomial_t");
}
Tensor chebyshev_polynomial_u_cuda(const Tensor& x, const Tensor& n) {
    return binary_float_cuda(x, n, ChebyshevUFn{}, "chebyshev_polynomial_u");
}
Tensor chebyshev_polynomial_v_cuda(const Tensor& x, const Tensor& n) {
    return binary_float_cuda(x, n, ChebyshevVFn{}, "chebyshev_polynomial_v");
}
Tensor chebyshev_polynomial_w_cuda(const Tensor& x, const Tensor& n) {
    return binary_float_cuda(x, n, ChebyshevWFn{}, "chebyshev_polynomial_w");
}
Tensor shifted_chebyshev_polynomial_t_cuda(const Tensor& x, const Tensor& n) {
    return binary_float_cuda(x, n, ShiftedChebyshevTFn{}, "shifted_chebyshev_polynomial_t");
}
Tensor shifted_chebyshev_polynomial_u_cuda(const Tensor& x, const Tensor& n) {
    return binary_float_cuda(x, n, ShiftedChebyshevUFn{}, "shifted_chebyshev_polynomial_u");
}
Tensor shifted_chebyshev_polynomial_v_cuda(const Tensor& x, const Tensor& n) {
    return binary_float_cuda(x, n, ShiftedChebyshevVFn{}, "shifted_chebyshev_polynomial_v");
}
Tensor shifted_chebyshev_polynomial_w_cuda(const Tensor& x, const Tensor& n) {
    return binary_float_cuda(x, n, ShiftedChebyshevWFn{}, "shifted_chebyshev_polynomial_w");
}

Tensor special_chebyshev_polynomial_t_n_scalar_cuda(const Tensor& x, const Scalar& n) {
    return special_detail::binary_float_scalar_rhs_cuda(x, n, ChebyshevTFn{}, "chebyshev_polynomial_t");
}
Tensor special_chebyshev_polynomial_u_n_scalar_cuda(const Tensor& x, const Scalar& n) {
    return special_detail::binary_float_scalar_rhs_cuda(x, n, ChebyshevUFn{}, "chebyshev_polynomial_u");
}
Tensor special_chebyshev_polynomial_v_n_scalar_cuda(const Tensor& x, const Scalar& n) {
    return special_detail::binary_float_scalar_rhs_cuda(x, n, ChebyshevVFn{}, "chebyshev_polynomial_v");
}
Tensor special_chebyshev_polynomial_w_n_scalar_cuda(const Tensor& x, const Scalar& n) {
    return special_detail::binary_float_scalar_rhs_cuda(x, n, ChebyshevWFn{}, "chebyshev_polynomial_w");
}
Tensor special_shifted_chebyshev_polynomial_t_n_scalar_cuda(const Tensor& x, const Scalar& n) {
    return special_detail::binary_float_scalar_rhs_cuda(x, n, ShiftedChebyshevTFn{}, "shifted_chebyshev_polynomial_t");
}
Tensor special_shifted_chebyshev_polynomial_u_n_scalar_cuda(const Tensor& x, const Scalar& n) {
    return special_detail::binary_float_scalar_rhs_cuda(x, n, ShiftedChebyshevUFn{}, "shifted_chebyshev_polynomial_u");
}
Tensor special_shifted_chebyshev_polynomial_v_n_scalar_cuda(const Tensor& x, const Scalar& n) {
    return special_detail::binary_float_scalar_rhs_cuda(x, n, ShiftedChebyshevVFn{}, "shifted_chebyshev_polynomial_v");
}
Tensor special_shifted_chebyshev_polynomial_w_n_scalar_cuda(const Tensor& x, const Scalar& n) {
    return special_detail::binary_float_scalar_rhs_cuda(x, n, ShiftedChebyshevWFn{}, "shifted_chebyshev_polynomial_w");
}
}  // namespace

TENSORPLAY_LIBRARY_IMPL(CUDA, SpecialBinaryKernels) {
    m.impl("chebyshev_polynomial_t", chebyshev_polynomial_t_cuda);
    m.impl("chebyshev_polynomial_u", chebyshev_polynomial_u_cuda);
    m.impl("chebyshev_polynomial_v", chebyshev_polynomial_v_cuda);
    m.impl("chebyshev_polynomial_w", chebyshev_polynomial_w_cuda);
    m.impl("shifted_chebyshev_polynomial_t", shifted_chebyshev_polynomial_t_cuda);
    m.impl("shifted_chebyshev_polynomial_u", shifted_chebyshev_polynomial_u_cuda);
    m.impl("shifted_chebyshev_polynomial_v", shifted_chebyshev_polynomial_v_cuda);
    m.impl("shifted_chebyshev_polynomial_w", shifted_chebyshev_polynomial_w_cuda);
    m.impl("special_chebyshev_polynomial_t.n_scalar", special_chebyshev_polynomial_t_n_scalar_cuda);
    m.impl("special_chebyshev_polynomial_u.n_scalar", special_chebyshev_polynomial_u_n_scalar_cuda);
    m.impl("special_chebyshev_polynomial_v.n_scalar", special_chebyshev_polynomial_v_n_scalar_cuda);
    m.impl("special_chebyshev_polynomial_w.n_scalar", special_chebyshev_polynomial_w_n_scalar_cuda);
    m.impl("special_shifted_chebyshev_polynomial_t.n_scalar", special_shifted_chebyshev_polynomial_t_n_scalar_cuda);
    m.impl("special_shifted_chebyshev_polynomial_u.n_scalar", special_shifted_chebyshev_polynomial_u_n_scalar_cuda);
    m.impl("special_shifted_chebyshev_polynomial_v.n_scalar", special_shifted_chebyshev_polynomial_v_n_scalar_cuda);
    m.impl("special_shifted_chebyshev_polynomial_w.n_scalar", special_shifted_chebyshev_polynomial_w_n_scalar_cuda);
}

}  // namespace tensorplay::cuda
