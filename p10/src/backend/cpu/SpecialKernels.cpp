//
// (2.15.0a0) via p10/include/SpecialMath.h; the wrappers use the common
// float_math_kernel / binary_float_kernel helper pattern.
#include "Tensor.h"
#include "Allocator.h"
#include "Dispatcher.h"
#include "Scalar.h"
#include "Utils.h"
#include "Exception.h"
#include "Parallel.h"
#include "TypePromotion.h"

#include <SpecialMath.h>

#include "cpu/FloatMathLoops.h"
#include "cpu/VecUnary.h"
#if defined(__x86_64__)
#include <immintrin.h>
#elif defined(__aarch64__)
#include <arm_neon.h>
#endif

#include <cmath>
#include <cstdint>
#include <limits>
#include <tuple>
#include <vector>

namespace tensorplay {
namespace {

using namespace tensorplay::parallel;

using tensorplay::special_math::airy_ai_forward;
using tensorplay::special_math::bessel_j0_forward;
using tensorplay::special_math::bessel_j1_forward;
using tensorplay::special_math::bessel_y0_forward;
using tensorplay::special_math::bessel_y1_forward;
using tensorplay::special_math::calc_entr;
using tensorplay::special_math::calc_erfcx;
using tensorplay::special_math::calc_digamma;
using tensorplay::special_math::trigamma;
using tensorplay::special_math::calc_i0e;
using tensorplay::special_math::calc_log_ndtr;
using tensorplay::special_math::calc_ndtr;
using tensorplay::special_math::calc_ndtri;
using tensorplay::special_math::calc_xlog1py;
using tensorplay::special_math::calc_i1e;
using tensorplay::special_math::calc_igamma;
using tensorplay::special_math::calc_igammac;
using tensorplay::special_math::calc_polygamma;
using tensorplay::special_math::chebyshev_polynomial_t_forward;
using tensorplay::special_math::chebyshev_polynomial_u_forward;
using tensorplay::special_math::chebyshev_polynomial_v_forward;
using tensorplay::special_math::chebyshev_polynomial_w_forward;
using tensorplay::special_math::hermite_polynomial_h_forward;
using tensorplay::special_math::hermite_polynomial_he_forward;
using tensorplay::special_math::laguerre_polynomial_l_forward;
using tensorplay::special_math::legendre_polynomial_p_forward;
using tensorplay::special_math::modified_bessel_i0_forward;
using tensorplay::special_math::modified_bessel_i1_forward;
using tensorplay::special_math::modified_bessel_k0_forward;
using tensorplay::special_math::modified_bessel_k1_forward;
using tensorplay::special_math::scaled_modified_bessel_k0_forward;
using tensorplay::special_math::scaled_modified_bessel_k1_forward;
using tensorplay::special_math::shifted_chebyshev_polynomial_t_forward;
using tensorplay::special_math::shifted_chebyshev_polynomial_u_forward;
using tensorplay::special_math::shifted_chebyshev_polynomial_v_forward;
using tensorplay::special_math::shifted_chebyshev_polynomial_w_forward;
using tensorplay::special_math::spherical_bessel_j0_forward;
using tensorplay::special_math::zeta;

// The flat loops that answer a float-math map, and the destination judgement
// each makes, are shared with the arithmetic kernels in cpu/FloatMathLoops.h:
// both evaluate in Float32 (Float64 for a double pair) and narrow once at the
// end, so only a destination already holding that width takes the pass.
using tensorplay::cpu::binary_float_kernel;
using tensorplay::cpu::binary_float_out_kernel;
using tensorplay::cpu::float_math_kernel;
using tensorplay::cpu::float_math_out_kernel;
using tensorplay::cpu::float_math_vec_kernel;

// ---------------------------------------------------------------------------
// Unary specials
// ---------------------------------------------------------------------------

Tensor airy_ai_cpu(const Tensor& self) {
    return float_math_kernel(self, [](auto x) { return airy_ai_forward(x); }, "airy_ai");
}
Tensor bessel_j0_cpu(const Tensor& self) {
    return float_math_kernel(self, [](auto x) { return bessel_j0_forward(x); }, "bessel_j0");
}
Tensor bessel_j1_cpu(const Tensor& self) {
    return float_math_kernel(self, [](auto x) { return bessel_j1_forward(x); }, "bessel_j1");
}
Tensor bessel_y0_cpu(const Tensor& self) {
    return float_math_kernel(self, [](auto x) { return bessel_y0_forward(x); }, "bessel_y0");
}
Tensor bessel_y1_cpu(const Tensor& self) {
    return float_math_kernel(self, [](auto x) { return bessel_y1_forward(x); }, "bessel_y1");
}
Tensor spherical_bessel_j0_cpu(const Tensor& self) {
    return float_math_vec_kernel(
        self, [](double x) { return spherical_bessel_j0_forward(x); },
        "spherical_bessel_j0", cpu::vecunary::VOp::SphBesselJ0);
}
Tensor modified_bessel_i0_cpu(const Tensor& self) {
    return float_math_vec_kernel(
        self, [](double x) { return modified_bessel_i0_forward(x); },
        "modified_bessel_i0", cpu::vecunary::VOp::I0);
}
Tensor modified_bessel_i1_cpu(const Tensor& self) {
    return float_math_vec_kernel(
        self, [](double x) { return modified_bessel_i1_forward(x); },
        "modified_bessel_i1", cpu::vecunary::VOp::I1);
}
Tensor modified_bessel_k0_cpu(const Tensor& self) {
    return float_math_kernel(self,
                             [](auto x) { return modified_bessel_k0_forward(x); },
                             "modified_bessel_k0");
}
Tensor modified_bessel_k1_cpu(const Tensor& self) {
    return float_math_kernel(self,
                             [](auto x) { return modified_bessel_k1_forward(x); },
                             "modified_bessel_k1");
}
Tensor scaled_modified_bessel_k0_cpu(const Tensor& self) {
    return float_math_kernel(self,
                             [](auto x) { return scaled_modified_bessel_k0_forward(x); },
                             "scaled_modified_bessel_k0");
}
Tensor scaled_modified_bessel_k1_cpu(const Tensor& self) {
    return float_math_kernel(self,
                             [](auto x) { return scaled_modified_bessel_k1_forward(x); },
                             "scaled_modified_bessel_k1");
}
Tensor i0e_cpu(const Tensor& self) {
    if (self.dtype() == DType::Float16 || self.dtype() == DType::BFloat16) {
        return float_math_vec_kernel(self.to(DType::Float32),
                                     [](double x) { return calc_i0e(x); }, "i0e",
                                     cpu::vecunary::VOp::I0e).to(self.dtype());
    }
    return float_math_vec_kernel(self, [](double x) { return calc_i0e(x); }, "i0e",
                                 cpu::vecunary::VOp::I0e);
}
Tensor i1_cpu(const Tensor& self) {
    return float_math_vec_kernel(
        self, [](double x) { return modified_bessel_i1_forward(x); }, "i1",
        cpu::vecunary::VOp::I1);
}
Tensor i1e_cpu(const Tensor& self) {
    if (self.dtype() == DType::Float16 || self.dtype() == DType::BFloat16) {
        return float_math_vec_kernel(self.to(DType::Float32),
                                     [](double x) { return calc_i1e(x); }, "i1e",
                                     cpu::vecunary::VOp::I1e).to(self.dtype());
    }
    return float_math_vec_kernel(self, [](double x) { return calc_i1e(x); }, "i1e",
                                 cpu::vecunary::VOp::I1e);
}

// ---------------------------------------------------------------------------
// Error-function tail and normal-distribution family
// ---------------------------------------------------------------------------

Tensor erfcx_cpu(const Tensor& self) {
    return float_math_vec_kernel(self, [](double x) { return calc_erfcx(x); },
                                 "erfcx", cpu::vecunary::VOp::Erfcx);
}
Tensor ndtr_cpu(const Tensor& self) {
    return float_math_vec_kernel(self, [](double x) { return calc_ndtr(x); },
                                 "ndtr", cpu::vecunary::VOp::Ndtr);
}
Tensor ndtri_cpu(const Tensor& self) {
    return float_math_vec_kernel(self, [](double x) { return calc_ndtri(x); },
                                 "ndtri", cpu::vecunary::VOp::NdtrI);
}
Tensor log_ndtr_cpu(const Tensor& self) {
    return float_math_kernel(self, [](auto x) { return calc_log_ndtr(x); }, "log_ndtr");
}
Tensor entr_cpu(const Tensor& self) {
    return float_math_vec_kernel(self, [](double x) { return calc_entr(x); }, "entr",
                                 cpu::vecunary::VOp::Entr);
}
Tensor xlog1py_cpu(const Tensor& a, const Tensor& b) {
    return binary_float_kernel(a, b,
                               [](auto x, auto y) { return calc_xlog1py(x, y); },
                               "xlog1py");
}

// ---------------------------------------------------------------------------
// ---------------------------------------------------------------------------

Tensor chebyshev_polynomial_t_cpu(const Tensor& x, const Tensor& n) {
    return binary_float_kernel(x, n.to(x.dtype()), [](auto a, auto b) {
        return chebyshev_polynomial_t_forward(a, b);
    }, "chebyshev_polynomial_t");
}
Tensor chebyshev_polynomial_u_cpu(const Tensor& x, const Tensor& n) {
    return binary_float_kernel(x, n.to(x.dtype()), [](auto a, auto b) {
        return chebyshev_polynomial_u_forward(a, b);
    }, "chebyshev_polynomial_u");
}
Tensor chebyshev_polynomial_v_cpu(const Tensor& x, const Tensor& n) {
    return binary_float_kernel(x, n.to(x.dtype()), [](auto a, auto b) {
        return chebyshev_polynomial_v_forward(a, b);
    }, "chebyshev_polynomial_v");
}
Tensor chebyshev_polynomial_w_cpu(const Tensor& x, const Tensor& n) {
    return binary_float_kernel(x, n.to(x.dtype()), [](auto a, auto b) {
        return chebyshev_polynomial_w_forward(a, b);
    }, "chebyshev_polynomial_w");
}
Tensor shifted_chebyshev_polynomial_t_cpu(const Tensor& x, const Tensor& n) {
    return binary_float_kernel(x, n.to(x.dtype()), [](auto a, auto b) {
        return shifted_chebyshev_polynomial_t_forward(a, b);
    }, "shifted_chebyshev_polynomial_t");
}
Tensor shifted_chebyshev_polynomial_u_cpu(const Tensor& x, const Tensor& n) {
    return binary_float_kernel(x, n.to(x.dtype()), [](auto a, auto b) {
        return shifted_chebyshev_polynomial_u_forward(a, b);
    }, "shifted_chebyshev_polynomial_u");
}
Tensor shifted_chebyshev_polynomial_v_cpu(const Tensor& x, const Tensor& n) {
    return binary_float_kernel(x, n.to(x.dtype()), [](auto a, auto b) {
        return shifted_chebyshev_polynomial_v_forward(a, b);
    }, "shifted_chebyshev_polynomial_v");
}
Tensor shifted_chebyshev_polynomial_w_cpu(const Tensor& x, const Tensor& n) {
    return binary_float_kernel(x, n.to(x.dtype()), [](auto a, auto b) {
        return shifted_chebyshev_polynomial_w_forward(a, b);
    }, "shifted_chebyshev_polynomial_w");
}
Tensor hermite_polynomial_h_cpu(const Tensor& x, const Tensor& n) {
    return binary_float_kernel(x, n.to(x.dtype()), [](auto a, auto b) {
        return hermite_polynomial_h_forward(a, b);
    }, "hermite_polynomial_h");
}
Tensor hermite_polynomial_he_cpu(const Tensor& x, const Tensor& n) {
    return binary_float_kernel(x, n.to(x.dtype()), [](auto a, auto b) {
        return hermite_polynomial_he_forward(a, b);
    }, "hermite_polynomial_he");
}
Tensor laguerre_polynomial_l_cpu(const Tensor& x, const Tensor& n) {
    return binary_float_kernel(x, n.to(x.dtype()), [](auto a, auto b) {
        return laguerre_polynomial_l_forward(a, b);
    }, "laguerre_polynomial_l");
}
Tensor legendre_polynomial_p_cpu(const Tensor& x, const Tensor& n) {
    return binary_float_kernel(x, n.to(x.dtype()), [](auto a, auto b) {
        return legendre_polynomial_p_forward(a, b);
    }, "legendre_polynomial_p");
}

// ---------------------------------------------------------------------------
// Two-tensor specials
// ---------------------------------------------------------------------------

Tensor zeta_cpu(const Tensor& s, const Tensor& q) {
    return binary_float_kernel(s, q, [](auto a, auto b) {
        return zeta(a, b);
    }, "zeta");
}
Tensor gammainc_cpu(const Tensor& a, const Tensor& x) {
    return binary_float_kernel(a, x, [](auto p, auto v) {
        return calc_igamma(p, v);
    }, "gammainc");
}
Tensor gammaincc_cpu(const Tensor& a, const Tensor& x) {
    return binary_float_kernel(a, x, [](auto p, auto v) {
        return calc_igammac(p, v);
    }, "gammaincc");
}
// The n-th derivative of the log-gamma, held by both the form that allocates
// its answer and the form that is handed one: order 0 and order 1 have series
// of their own, so the branch is part of the map rather than of the caller.
struct PolygammaMap {
    int64_t n;

    // Each order has a single-precision form, so a float tensor is evaluated
    // in float rather than widened and narrowed around the call.
    template <typename T>
    T operator()(T v) const {
        if (n == 0) return calc_digamma(v);
        if (n == 1) return trigamma(v);
        return calc_polygamma(v, static_cast<int>(n));
    }
};

// An order the recurrence cannot be run for is refused by both spellings.
static void require_polygamma_order(int64_t n) {
    if (n < 0) {
        TP_THROW(RuntimeError, "polygamma(n, x) does not support negative n");
    }
    if (n > std::numeric_limits<int>::max()) {
        TP_THROW(RuntimeError, "polygamma order is too large: ", n);
    }
}

static inline Tensor alloc_contiguous_cpu_special(const Tensor& like, DType dt) {
    const IntArrayRef sz = like.sizes();
    const size_t nbytes = static_cast<size_t>(like.numel()) * elementSize(dt);
    Storage storage(nbytes, getAllocator(DeviceType::CPU), Device(DeviceType::CPU));
    auto out_impl = make_intrusive<TensorImpl>(
        std::move(storage),
        std::vector<int64_t>(sz.begin(), sz.end()),
        dt);
    return Tensor(std::move(out_impl));
}

#if defined(__x86_64__) && (defined(__GNUC__) || defined(__clang__))
__attribute__((target("avx512f,avx512dq"), always_inline))
static inline __m512 trigamma_pos_f32_512(__m512 x) {
    const __m512 one = _mm512_set1_ps(1.0f);
    __m512 res = _mm512_setzero_ps();
    for (int k = 0; k < 6; ++k) {
        res = _mm512_add_ps(res, _mm512_div_ps(one, _mm512_mul_ps(x, x)));
        x = _mm512_add_ps(x, one);
    }
    const __m512 inv = _mm512_div_ps(one, x);
    const __m512 ixx = _mm512_mul_ps(inv, inv);
    __m512 asym = _mm512_fnmadd_ps(ixx, _mm512_set1_ps(1.0f / 42.0f), _mm512_set1_ps(1.0f / 30.0f));
    asym = _mm512_fnmadd_ps(ixx, asym, _mm512_set1_ps(1.0f / 6.0f));
    asym = _mm512_fmadd_ps(ixx, asym, _mm512_fmadd_ps(_mm512_set1_ps(0.5f), inv, one));
    return _mm512_fmadd_ps(asym, inv, res);
}

__attribute__((target("avx512f,avx512dq"), noinline))
static void trigamma_f32_avx512(const float* s, float* d, int64_t n) {
    const __m512 lo = _mm512_set1_ps(0.5f);
    const __m512 hi = _mm512_set1_ps(1.0e18f);
    const __m512 one = _mm512_set1_ps(1.0f);
    int64_t i = 0;
    for (; i + 32 <= n; i += 32) {
        const __m512 x0 = _mm512_loadu_ps(s + i);
        const __m512 x1 = _mm512_loadu_ps(s + i + 16);
        const __mmask16 bad0 = _mm512_cmp_ps_mask(x0, lo, _CMP_NGE_UQ) |
                               _mm512_cmp_ps_mask(x0, hi, _CMP_NLT_UQ);
        const __mmask16 bad1 = _mm512_cmp_ps_mask(x1, lo, _CMP_NGE_UQ) |
                               _mm512_cmp_ps_mask(x1, hi, _CMP_NLT_UQ);
        if (__builtin_expect((bad0 | bad1) == 0, 1)) {
            const __m512 y0 = trigamma_pos_f32_512(x0);
            const __m512 y1 = trigamma_pos_f32_512(x1);
            _mm512_storeu_ps(d + i,      y0);
            _mm512_storeu_ps(d + i + 16, y1);
        } else {
            alignas(64) float xs0[16], xs1[16];
            if (bad0 == static_cast<__mmask16>(0xffff)) {
                _mm512_store_ps(xs0, x0);
                for (int k = 0; k < 16; ++k) d[i + k] = trigamma(xs0[k]);
            } else {
                if (bad0) _mm512_store_ps(xs0, x0);
                _mm512_storeu_ps(d + i, trigamma_pos_f32_512(_mm512_mask_blend_ps(bad0, x0, one)));
                for (unsigned m = bad0; m; m &= m - 1) {
                    const int k = __builtin_ctz(m);
                    d[i + k] = trigamma(xs0[k]);
                }
            }
            if (bad1 == static_cast<__mmask16>(0xffff)) {
                _mm512_store_ps(xs1, x1);
                for (int k = 0; k < 16; ++k) d[i + 16 + k] = trigamma(xs1[k]);
            } else {
                if (bad1) _mm512_store_ps(xs1, x1);
                _mm512_storeu_ps(d + i + 16, trigamma_pos_f32_512(_mm512_mask_blend_ps(bad1, x1, one)));
                for (unsigned m = bad1; m; m &= m - 1) {
                    const int k = __builtin_ctz(m);
                    d[i + 16 + k] = trigamma(xs1[k]);
                }
            }
        }
    }
    for (; i + 16 <= n; i += 16) {
        const __m512 x = _mm512_loadu_ps(s + i);
        const __mmask16 bad = _mm512_cmp_ps_mask(x, lo, _CMP_NGE_UQ) |
                              _mm512_cmp_ps_mask(x, hi, _CMP_NLT_UQ);
        if (bad == 0) {
            _mm512_storeu_ps(d + i, trigamma_pos_f32_512(x));
        } else {
            alignas(64) float xs[16];
            _mm512_store_ps(xs, x);
            if (bad == static_cast<__mmask16>(0xffff)) {
                for (int k = 0; k < 16; ++k) d[i + k] = trigamma(xs[k]);
            } else {
                _mm512_storeu_ps(d + i, trigamma_pos_f32_512(_mm512_mask_blend_ps(bad, x, one)));
                for (unsigned m = bad; m; m &= m - 1) {
                    const int k = __builtin_ctz(m);
                    d[i + k] = trigamma(xs[k]);
                }
            }
        }
    }
    for (; i < n; ++i) d[i] = trigamma(s[i]);
}

__attribute__((target("avx2,fma"), always_inline))
static inline __m256 trigamma_pos_f32_256(__m256 x) {
    const __m256 one = _mm256_set1_ps(1.0f);
    __m256 res = _mm256_setzero_ps();
    for (int k = 0; k < 6; ++k) {
        res = _mm256_add_ps(res, _mm256_div_ps(one, _mm256_mul_ps(x, x)));
        x = _mm256_add_ps(x, one);
    }
    const __m256 inv = _mm256_div_ps(one, x);
    const __m256 ixx = _mm256_mul_ps(inv, inv);
    __m256 asym = _mm256_fnmadd_ps(ixx, _mm256_set1_ps(1.0f / 42.0f), _mm256_set1_ps(1.0f / 30.0f));
    asym = _mm256_fnmadd_ps(ixx, asym, _mm256_set1_ps(1.0f / 6.0f));
    asym = _mm256_fmadd_ps(ixx, asym, _mm256_fmadd_ps(_mm256_set1_ps(0.5f), inv, one));
    return _mm256_fmadd_ps(asym, inv, res);
}

__attribute__((target("avx2,fma"), noinline))
static void trigamma_f32_avx2(const float* s, float* d, int64_t n) {
    const __m256 lo = _mm256_set1_ps(0.5f);
    const __m256 hi = _mm256_set1_ps(1.0e18f);
    const __m256 one = _mm256_set1_ps(1.0f);
    int64_t i = 0;
    for (; i + 16 <= n; i += 16) {
        const __m256 x0 = _mm256_loadu_ps(s + i);
        const __m256 x1 = _mm256_loadu_ps(s + i + 8);
        const __m256 b0 = _mm256_or_ps(_mm256_cmp_ps(x0, lo, _CMP_NGE_UQ),
                                       _mm256_cmp_ps(x0, hi, _CMP_NLT_UQ));
        const __m256 b1 = _mm256_or_ps(_mm256_cmp_ps(x1, lo, _CMP_NGE_UQ),
                                       _mm256_cmp_ps(x1, hi, _CMP_NLT_UQ));
        const int m0 = _mm256_movemask_ps(b0);
        const int m1 = _mm256_movemask_ps(b1);
        if (__builtin_expect((m0 | m1) == 0, 1)) {
            const __m256 y0 = trigamma_pos_f32_256(x0);
            const __m256 y1 = trigamma_pos_f32_256(x1);
            _mm256_storeu_ps(d + i,     y0);
            _mm256_storeu_ps(d + i + 8, y1);
        } else {
            alignas(32) float xs0[8], xs1[8];
            if (m0 == 0xff) {
                _mm256_store_ps(xs0, x0);
                for (int k = 0; k < 8; ++k) d[i + k] = trigamma(xs0[k]);
            } else {
                if (m0) _mm256_store_ps(xs0, x0);
                _mm256_storeu_ps(d + i, trigamma_pos_f32_256(_mm256_blendv_ps(x0, one, b0)));
                for (unsigned m = static_cast<unsigned>(m0); m; m &= m - 1) {
                    const int k = __builtin_ctz(m);
                    d[i + k] = trigamma(xs0[k]);
                }
            }
            if (m1 == 0xff) {
                _mm256_store_ps(xs1, x1);
                for (int k = 0; k < 8; ++k) d[i + 8 + k] = trigamma(xs1[k]);
            } else {
                if (m1) _mm256_store_ps(xs1, x1);
                _mm256_storeu_ps(d + i + 8, trigamma_pos_f32_256(_mm256_blendv_ps(x1, one, b1)));
                for (unsigned m = static_cast<unsigned>(m1); m; m &= m - 1) {
                    const int k = __builtin_ctz(m);
                    d[i + 8 + k] = trigamma(xs1[k]);
                }
            }
        }
    }
    for (; i + 8 <= n; i += 8) {
        const __m256 x = _mm256_loadu_ps(s + i);
        const __m256 b = _mm256_or_ps(_mm256_cmp_ps(x, lo, _CMP_NGE_UQ),
                                      _mm256_cmp_ps(x, hi, _CMP_NLT_UQ));
        const int mask = _mm256_movemask_ps(b);
        if (mask == 0) {
            _mm256_storeu_ps(d + i, trigamma_pos_f32_256(x));
        } else {
            alignas(32) float xs[8];
            _mm256_store_ps(xs, x);
            if (mask == 0xff) {
                for (int k = 0; k < 8; ++k) d[i + k] = trigamma(xs[k]);
            } else {
                _mm256_storeu_ps(d + i, trigamma_pos_f32_256(_mm256_blendv_ps(x, one, b)));
                for (unsigned m = static_cast<unsigned>(mask); m; m &= m - 1) {
                    const int k = __builtin_ctz(m);
                    d[i + k] = trigamma(xs[k]);
                }
            }
        }
    }
    for (; i < n; ++i) d[i] = trigamma(s[i]);
}
#elif defined(__aarch64__)
static inline float32x4_t trigamma_pos_f32_neon(float32x4_t x) {
    const float32x4_t one = vdupq_n_f32(1.0f);
    float32x4_t res = vdupq_n_f32(0.0f);
    for (int k = 0; k < 6; ++k) {
        res = vaddq_f32(res, vdivq_f32(one, vmulq_f32(x, x)));
        x = vaddq_f32(x, one);
    }
    const float32x4_t inv = vdivq_f32(one, x);
    const float32x4_t ixx = vmulq_f32(inv, inv);
    float32x4_t asym = vfmsq_f32(vdupq_n_f32(1.0f / 30.0f), ixx, vdupq_n_f32(1.0f / 42.0f));
    asym = vfmsq_f32(vdupq_n_f32(1.0f / 6.0f), ixx, asym);
    asym = vfmaq_f32(vfmaq_f32(one, vdupq_n_f32(0.5f), inv), ixx, asym);
    return vfmaq_f32(res, asym, inv);
}

__attribute__((noinline))
static void trigamma_f32_neon(const float* s, float* d, int64_t n) {
    const float32x4_t lo = vdupq_n_f32(0.5f);
    const float32x4_t hi = vdupq_n_f32(1.0e18f);
    const float32x4_t one = vdupq_n_f32(1.0f);
    int64_t i = 0;
    for (; i + 8 <= n; i += 8) {
        const float32x4_t x0 = vld1q_f32(s + i);
        const float32x4_t x1 = vld1q_f32(s + i + 4);
        const uint32x4_t ok0 = vandq_u32(vcgeq_f32(x0, lo), vcltq_f32(x0, hi));
        const uint32x4_t ok1 = vandq_u32(vcgeq_f32(x1, lo), vcltq_f32(x1, hi));
        if (__builtin_expect(vminvq_u32(vandq_u32(ok0, ok1)) != 0, 1)) {
            const float32x4_t y0 = trigamma_pos_f32_neon(x0);
            const float32x4_t y1 = trigamma_pos_f32_neon(x1);
            vst1q_f32(d + i,     y0);
            vst1q_f32(d + i + 4, y1);
        } else {
            alignas(16) float xs[4];
            alignas(16) uint32_t ok_arr[4];
            if (vmaxvq_u32(ok0) == 0) {
                vst1q_f32(xs, x0);
                for (int k = 0; k < 4; ++k) d[i + k] = trigamma(xs[k]);
            } else {
                const bool has_bad = (vminvq_u32(ok0) == 0);
                if (has_bad) { vst1q_f32(xs, x0); vst1q_u32(ok_arr, ok0); }
                vst1q_f32(d + i, trigamma_pos_f32_neon(vbslq_f32(ok0, x0, one)));
                if (has_bad) {
                    for (int k = 0; k < 4; ++k) if (!ok_arr[k]) d[i + k] = trigamma(xs[k]);
                }
            }
            if (vmaxvq_u32(ok1) == 0) {
                vst1q_f32(xs, x1);
                for (int k = 0; k < 4; ++k) d[i + 4 + k] = trigamma(xs[k]);
            } else {
                const bool has_bad = (vminvq_u32(ok1) == 0);
                if (has_bad) { vst1q_f32(xs, x1); vst1q_u32(ok_arr, ok1); }
                vst1q_f32(d + i + 4, trigamma_pos_f32_neon(vbslq_f32(ok1, x1, one)));
                if (has_bad) {
                    for (int k = 0; k < 4; ++k) if (!ok_arr[k]) d[i + 4 + k] = trigamma(xs[k]);
                }
            }
        }
    }
    for (; i + 4 <= n; i += 4) {
        const float32x4_t x = vld1q_f32(s + i);
        const uint32x4_t ok = vandq_u32(vcgeq_f32(x, lo), vcltq_f32(x, hi));
        if (vminvq_u32(ok) != 0) {
            vst1q_f32(d + i, trigamma_pos_f32_neon(x));
        } else {
            alignas(16) float xs[4];
            alignas(16) uint32_t ok_arr[4];
            vst1q_f32(xs, x);
            vst1q_u32(ok_arr, ok);
            if (vmaxvq_u32(ok) == 0) {
                for (int k = 0; k < 4; ++k) d[i + k] = trigamma(xs[k]);
            } else {
                vst1q_f32(d + i, trigamma_pos_f32_neon(vbslq_f32(ok, x, one)));
                for (int k = 0; k < 4; ++k) if (!ok_arr[k]) d[i + k] = trigamma(xs[k]);
            }
        }
    }
    for (; i < n; ++i) d[i] = trigamma(s[i]);
}
#endif

static inline void run_trigamma_f32_flat(const float* s, float* d, int64_t numel) {
    if (numel == 0) return;
#if defined(__x86_64__) && (defined(__GNUC__) || defined(__clang__))
    const bool use_512 = cpu::vecunary::avx512_available();
    const bool use_256 = !use_512 && ::tp_cpu_supports_avx2() && ::tp_cpu_supports_fma();
    if (use_512 || use_256) {
        if (numel <= GRAIN_SIZE) {
            if (use_512) trigamma_f32_avx512(s, d, numel);
            else trigamma_f32_avx2(s, d, numel);
        } else {
            parallel_for(0, numel, GRAIN_SIZE, [&](int64_t beg, int64_t end) {
                if (use_512) trigamma_f32_avx512(s + beg, d + beg, end - beg);
                else trigamma_f32_avx2(s + beg, d + beg, end - beg);
            });
        }
        return;
    }
#elif defined(__aarch64__)
    if (numel <= GRAIN_SIZE) {
        trigamma_f32_neon(s, d, numel);
    } else {
        parallel_for(0, numel, GRAIN_SIZE, [&](int64_t beg, int64_t end) {
            trigamma_f32_neon(s + beg, d + beg, end - beg);
        });
    }
    return;
#endif
    parallel_for(0, numel, GRAIN_SIZE, [&](int64_t beg, int64_t end) {
        for (int64_t i = beg; i < end; ++i) d[i] = trigamma(s[i]);
    });
}

Tensor polygamma_cpu(int64_t n, const Tensor& x) {
    require_polygamma_order(n);
    if (n == 1 && x.dtype() == DType::Float32 && x.is_contiguous() && x.device().is_cpu()) {
        Tensor out = alloc_contiguous_cpu_special(x, DType::Float32);
        run_trigamma_f32_flat(x.data_ptr<float>(), out.data_ptr<float>(), x.numel());
        return out;
    }
    return float_math_kernel(x, PolygammaMap{n}, "polygamma");
}
Tensor& polygamma_out_cpu(int64_t n, const Tensor& x, Tensor& out) {
    require_polygamma_order(n);
    if (n == 1 && x.dtype() == DType::Float32 && out.dtype() == DType::Float32 &&
        x.is_contiguous() && out.is_contiguous() &&
        x.device().is_cpu() && out.device().is_cpu() && x.sizes() == out.sizes()) {
        const int64_t numel = x.numel();
        const float* s = x.data_ptr<float>();
        float* d = out.data_ptr<float>();
        const auto ps = reinterpret_cast<uintptr_t>(s);
        const auto pd = reinterpret_cast<uintptr_t>(d);
        const size_t nbytes = static_cast<size_t>(numel) * sizeof(float);
        if (pd == ps || pd + nbytes <= ps || ps + nbytes <= pd) {
            run_trigamma_f32_flat(s, d, numel);
            return out;
        }
    }
    return float_math_out_kernel(
        x, out, [n](const Tensor& v) { return polygamma_cpu(n, v); },
        PolygammaMap{n}, "polygamma");
}

}  // namespace

// External linkage: the backend-neutral composite layer uses
// non-CPU inputs through these kernels (Pointwise.cpp declarations).
namespace cpu {

// Public names of the regularized incomplete gamma pair; the same
// calc_igamma / calc_igammac implementations as gammainc / gammaincc.
// One map each, held by both the form that allocates its answer and the form
// that is handed one.
// The single-precision form answers in float rather than widening and
// narrowing around a double call; the continued fraction converges in
// fewer steps at the float machine epsilon.
struct IgammaPair {
    template <typename T>
    T operator()(T a, T x) const { return calc_igamma(a, x); }
};
struct IgammacPair {
    template <typename T>
    T operator()(T a, T x) const { return calc_igammac(a, x); }
};

Tensor igamma_cpu(const Tensor& a, const Tensor& x) {
    return binary_float_kernel(a, x, IgammaPair{}, "igamma");
}
Tensor& igamma_out_cpu(const Tensor& a, const Tensor& x, Tensor& out) {
    return binary_float_out_kernel(a, x, out, igamma_cpu, IgammaPair{}, "igamma");
}
Tensor igammac_cpu(const Tensor& a, const Tensor& x) {
    return binary_float_kernel(a, x, IgammacPair{}, "igammac");
}
Tensor& igammac_out_cpu(const Tensor& a, const Tensor& x, Tensor& out) {
    return binary_float_out_kernel(a, x, out, igammac_cpu, IgammacPair{}, "igammac");
}

// mantissa in [0.5, 1) (or exactly 0), exponent as int32; computed via
// std::frexp in Float64 -- the decomposition of a Float32/16 input is exact
// on the double path and casts back losslessly.
std::tuple<Tensor, Tensor> frexp_cpu(const Tensor& self) {
    if (!isFloatingType(self.dtype())) {
        TP_THROW(RuntimeError, "frexp(): only supports floating-point dtypes");
    }
    const std::vector<int64_t> shape(self.shape());
    Tensor mantissa = Tensor::empty(shape, self.dtype(), self.device());
    Tensor exponent = Tensor::empty(shape, DType::Int32, self.device());
    const int64_t n = self.numel();
    if (n == 0) return {mantissa, exponent};
    Tensor s32 = (self.dtype() == DType::Float64 || self.dtype() == DType::Float32)
        ? self.contiguous() : self.to(DType::Float32).contiguous();
    Tensor mant32 = (self.dtype() == DType::Float32)
        ? mantissa : Tensor::empty(shape, DType::Float32, self.device());

    if (self.dtype() == DType::Float64) {
        const double* sp = s32.data_ptr<double>();
        double* mp = mantissa.data_ptr<double>();
        int32_t* ep = exponent.data_ptr<int32_t>();
        parallel_for(0, n, GRAIN_SIZE, [&](int64_t b, int64_t e) {
            for (int64_t i = b; i < e; ++i) {
                int ex = 0;
                mp[i] = std::frexp(sp[i], &ex);
                ep[i] = ex;
            }
        });
    } else {
        const float* sp = s32.data_ptr<float>();
        float* mp = mant32.data_ptr<float>();
        int32_t* ep = exponent.data_ptr<int32_t>();
        parallel_for(0, n, GRAIN_SIZE, [&](int64_t b, int64_t e) {
            for (int64_t i = b; i < e; ++i) {
                // The bit walk: split exponent and fraction fields directly
                // instead of paying a libm call per element.  Subnormals ride
                // through a 2^128 rescale that makes them normal.
                float x = sp[i];
                uint32_t bits;
                std::memcpy(&bits, &x, 4);
                int32_t e_field = static_cast<int32_t>((bits >> 23) & 0xff);
                int32_t ex = 0;
                if (e_field == 0xff) {
                    // inf and nan keep their payload with exponent zero.
                } else if (e_field == 0) {
                    if (x != 0.0f) {
                        // Two 2^64 steps: 2^128 itself overflows the float
                        // type, so a single scaling would ride an inf.
                        x *= 0x1p64f;
                        x *= 0x1p64f;
                        std::memcpy(&bits, &x, 4);
                        e_field = static_cast<int32_t>((bits >> 23) & 0xff);
                        ex = e_field - 126 - 128;
                    }
                } else {
                    ex = e_field - 126;
                }
                if (x != 0.0f && e_field != 0xff) {
                    uint32_t m_bits = (bits & ~0x7f800000u) | 0x3f000000u;
                    std::memcpy(mp + i, &m_bits, 4);
                } else {
                    mp[i] = x;
                }
                ep[i] = ex;
            }
        });
        if (self.dtype() != DType::Float32) {
            mantissa = mant32.to(self.dtype());
        }
    }
    return {mantissa, exponent};
}

}  // namespace cpu

TENSORPLAY_LIBRARY_IMPL(CPU, SpecialKernels) {
    // Unary specials
    m.impl("bessel_j0", bessel_j0_cpu);
    m.impl("bessel_j1", bessel_j1_cpu);
    m.impl("bessel_y0", bessel_y0_cpu);
    m.impl("bessel_y1", bessel_y1_cpu);
    m.impl("airy_ai", airy_ai_cpu);
    m.impl("spherical_bessel_j0", spherical_bessel_j0_cpu);
    m.impl("modified_bessel_i0", modified_bessel_i0_cpu);
    m.impl("modified_bessel_i1", modified_bessel_i1_cpu);
    m.impl("modified_bessel_k0", modified_bessel_k0_cpu);
    m.impl("modified_bessel_k1", modified_bessel_k1_cpu);
    m.impl("scaled_modified_bessel_k0", scaled_modified_bessel_k0_cpu);
    m.impl("scaled_modified_bessel_k1", scaled_modified_bessel_k1_cpu);
    m.impl("i0e", i0e_cpu);
    m.impl("i1", i1_cpu);
    m.impl("i1e", i1e_cpu);
    // Error-function tail / normal distribution
    m.impl("erfcx", erfcx_cpu);
    m.impl("ndtr", ndtr_cpu);
    m.impl("ndtri", ndtri_cpu);
    m.impl("log_ndtr", log_ndtr_cpu);
    m.impl("entr", entr_cpu);
    m.impl("xlog1py", xlog1py_cpu);
    // Polynomial family
    m.impl("chebyshev_polynomial_t", chebyshev_polynomial_t_cpu);
    m.impl("chebyshev_polynomial_u", chebyshev_polynomial_u_cpu);
    m.impl("chebyshev_polynomial_v", chebyshev_polynomial_v_cpu);
    m.impl("chebyshev_polynomial_w", chebyshev_polynomial_w_cpu);
    m.impl("shifted_chebyshev_polynomial_t", shifted_chebyshev_polynomial_t_cpu);
    m.impl("shifted_chebyshev_polynomial_u", shifted_chebyshev_polynomial_u_cpu);
    m.impl("shifted_chebyshev_polynomial_v", shifted_chebyshev_polynomial_v_cpu);
    m.impl("shifted_chebyshev_polynomial_w", shifted_chebyshev_polynomial_w_cpu);
    m.impl("hermite_polynomial_h", hermite_polynomial_h_cpu);
    m.impl("hermite_polynomial_he", hermite_polynomial_he_cpu);
    m.impl("laguerre_polynomial_l", laguerre_polynomial_l_cpu);
    m.impl("legendre_polynomial_p", legendre_polynomial_p_cpu);
    // Two-tensor / parametric
    m.impl("zeta", zeta_cpu);
    m.impl("gammainc", gammainc_cpu);
    m.impl("gammaincc", gammaincc_cpu);
    m.impl("polygamma", polygamma_cpu);
    m.impl("polygamma.out", polygamma_out_cpu);
    // Public names of the regularized incomplete gamma pair; the
    // kernels are the same calc_igamma / calc_igammac implementations.
    m.impl("igamma", cpu::igamma_cpu);
    m.impl("igammac", cpu::igammac_cpu);
    m.impl("igamma.out", cpu::igamma_out_cpu);
    m.impl("igammac.out", cpu::igammac_out_cpu);
    m.impl("frexp", cpu::frexp_cpu);
}

}  // namespace tensorplay
