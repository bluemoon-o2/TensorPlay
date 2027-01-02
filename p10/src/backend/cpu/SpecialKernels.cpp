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

#include <algorithm>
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

// ---------------------------------------------------------------------------
// Vectorized Float32 regularized incomplete gamma (igamma / igammac).
//
// Uses rational Lanczos (g = 5, strictly positive coefficients -> 1 division):
//   fac(a, x) = x^a * exp(-x) / Gamma(a)
//             = exp(a * log(x / t) + (t - x)) * sqrt(t) * D(a) / N_s(a)
// with t = a + 4.5.  Since max_{x>0} (a*log(x/t) + t - x) <= 4.5, the exponent
// never overflows.  Stack-local 256-element mini-tile bucketing separates
// series (x < a + 1) and Modified Lentz continued-fraction (x >= a + 1) lanes
// so every SIMD vector executes homogeneously without branch divergence.
// Boundary/asymptotic/tiny-a/non-convergent lanes fall back to exact scalar
// calc_igamma / calc_igammac.
// ---------------------------------------------------------------------------

#if defined(__x86_64__) && (defined(__GNUC__) || defined(__clang__))
__attribute__((target("avx512f,avx512dq"), always_inline))
static inline __m512 igam_log_f32_512(__m512 x) {
    const __m512i ix = _mm512_castps_si512(x);
    const __m512i biased = _mm512_srli_epi32(_mm512_add_epi32(ix, _mm512_set1_epi32(0x00400000)), 23);
    const __m512i ei = _mm512_sub_epi32(biased, _mm512_set1_epi32(127));
    const __m512 m = _mm512_castsi512_ps(_mm512_sub_epi32(ix, _mm512_slli_epi32(ei, 23)));
    const __m512 u = _mm512_sub_ps(m, _mm512_set1_ps(1.0f));
    __m512 p = _mm512_set1_ps(-4.413553457e-2f);
    p = _mm512_fmadd_ps(p, u, _mm512_set1_ps(1.032194468e-1f));
    p = _mm512_fmadd_ps(p, u, _mm512_set1_ps(-1.310681637e-1f));
    p = _mm512_fmadd_ps(p, u, _mm512_set1_ps(1.448485294e-1f));
    p = _mm512_fmadd_ps(p, u, _mm512_set1_ps(-1.665304757e-1f));
    p = _mm512_fmadd_ps(p, u, _mm512_set1_ps(1.999078531e-1f));
    p = _mm512_fmadd_ps(p, u, _mm512_set1_ps(-2.499990939e-1f));
    p = _mm512_fmadd_ps(p, u, _mm512_set1_ps(3.333346255e-1f));
    p = _mm512_fmadd_ps(p, u, _mm512_set1_ps(-5.000000213e-1f));
    p = _mm512_fmadd_ps(p, u, _mm512_set1_ps(9.999999972e-1f));
    return _mm512_fmadd_ps(_mm512_cvtepi32_ps(ei), _mm512_set1_ps(0.693147182464599609375f),
                           _mm512_mul_ps(u, p));
}

__attribute__((target("avx512f,avx512dq"), always_inline))
static inline __m512 igam_exp_f32_512(__m512 x) {
    const __m512 one = _mm512_set1_ps(1.0f);
    const __m512 k = _mm512_roundscale_ps(_mm512_mul_ps(x, _mm512_set1_ps(1.44269504088896341f)),
                                          _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC);
    const __m512i ki = _mm512_cvtps_epi32(k);
    __m512 r = _mm512_fnmadd_ps(k, _mm512_set1_ps(0.693145751953125f), x);
    r = _mm512_fnmadd_ps(k, _mm512_set1_ps(1.428606765330187e-6f), r);
    __m512 p = _mm512_set1_ps(1.3888889e-3f);
    p = _mm512_fmadd_ps(p, r, _mm512_set1_ps(8.3333338e-3f));
    p = _mm512_fmadd_ps(p, r, _mm512_set1_ps(4.1666668e-2f));
    p = _mm512_fmadd_ps(p, r, _mm512_set1_ps(1.6666667e-1f));
    p = _mm512_fmadd_ps(p, r, _mm512_set1_ps(0.5f));
    p = _mm512_fmadd_ps(p, r, one);
    p = _mm512_fmadd_ps(p, r, one);
    const __m512 s = _mm512_castsi512_ps(_mm512_slli_epi32(_mm512_add_epi32(ki, _mm512_set1_epi32(127)), 23));
    return _mm512_mul_ps(p, s);
}

__attribute__((target("avx512f,avx512dq"), always_inline))
static inline __m512 igam_fac_f32_512(__m512 a, __m512 x) {
    const __m512 t = _mm512_add_ps(a, _mm512_set1_ps(4.5f));
    const __m512 arg = _mm512_fmadd_ps(a, igam_log_f32_512(_mm512_div_ps(x, t)), _mm512_sub_ps(t, x));
    const __mmask16 alive = _mm512_cmp_ps_mask(arg, _mm512_set1_ps(-87.0f), _CMP_GE_OQ);
    const __m512 e = igam_exp_f32_512(_mm512_max_ps(arg, _mm512_set1_ps(-87.0f)));
    __m512 den = _mm512_add_ps(a, _mm512_set1_ps(15.0f));
    den = _mm512_fmadd_ps(den, a, _mm512_set1_ps(85.0f));
    den = _mm512_fmadd_ps(den, a, _mm512_set1_ps(225.0f));
    den = _mm512_fmadd_ps(den, a, _mm512_set1_ps(274.0f));
    den = _mm512_fmadd_ps(den, a, _mm512_set1_ps(120.0f));
    den = _mm512_mul_ps(den, a);
    __m512 num = _mm512_set1_ps(2.506628275107297f);
    num = _mm512_fmadd_ps(num, a, _mm512_set1_ps(68.8278346917514f));
    num = _mm512_fmadd_ps(num, a, _mm512_set1_ps(787.1878972068438f));
    num = _mm512_fmadd_ps(num, a, _mm512_set1_ps(4800.082795806557f));
    num = _mm512_fmadd_ps(num, a, _mm512_set1_ps(16459.041605996215f));
    num = _mm512_fmadd_ps(num, a, _mm512_set1_ps(30090.36576389956f));
    num = _mm512_fmadd_ps(num, a, _mm512_set1_ps(22914.620627169163f));
    const __m512 res = _mm512_div_ps(_mm512_mul_ps(_mm512_mul_ps(e, _mm512_sqrt_ps(t)), den), num);
    return _mm512_maskz_mov_ps(alive, res);
}

template <bool IsGamma>
__attribute__((target("avx512f,avx512dq"), noinline))
static void igamma_f32_avx512(const float* ap, const float* xp, float* dp, int64_t n) {
    constexpr int kTile = 256;
    alignas(64) float sa[kTile + 16], sx[kTile + 16], sout[kTile + 16];
    alignas(64) float ca[kTile + 16], cx[kTile + 16], cout[kTile + 16];
    uint16_t sidx[kTile], cidx[kTile];
    const float qnan = std::numeric_limits<float>::quiet_NaN();
    const __m512 zero = _mm512_setzero_ps();
    const __m512 one = _mm512_set1_ps(1.0f);
    const __m512 two = _mm512_set1_ps(2.0f);
    const __m512 eps_ser = _mm512_set1_ps(1.2e-7f);
    const __m512 eps_cf = _mm512_set1_ps(2.4e-7f);
    const __m512 tiny = _mm512_set1_ps(1.0e-30f);
    const __m512 huge = _mm512_set1_ps(1.0e30f);

    for (int64_t base = 0; base < n; base += kTile) {
        const int len = static_cast<int>(std::min<int64_t>(kTile, n - base));
        int ns = 0, nc = 0;
        for (int j = 0; j < len; ++j) {
            const float a = ap[base + j];
            const float x = xp[base + j];
            if (a < 0.0f || x < 0.0f) {
                dp[base + j] = qnan;
            } else if (a >= 0.05f && a < 20.0f && x >= 1.0e-34f && x < 40.0f) {
                if (x < a + 1.0f) {
                    if (IsGamma || a >= 0.8f || x < 0.5f * a) {
                        sa[ns] = a; sx[ns] = x; sidx[ns] = static_cast<uint16_t>(j); ++ns;
                    } else {
                        dp[base + j] = calc_igammac(a, x);
                    }
                } else {
                    ca[nc] = a; cx[nc] = x; cidx[nc] = static_cast<uint16_t>(j); ++nc;
                }
            } else {
                dp[base + j] = IsGamma ? calc_igamma(a, x) : calc_igammac(a, x);
            }
        }
        if (ns > 0) {
            const int nsp = (ns + 15) & ~15;
            for (int k = ns; k < nsp; ++k) { sa[k] = 1.0f; sx[k] = 0.5f; }
            for (int k = 0; k < nsp; k += 16) {
                const __m512 a = _mm512_load_ps(sa + k);
                const __m512 x = _mm512_load_ps(sx + k);
                const __m512 fac = igam_fac_f32_512(a, x);
                __m512 r = a, c = one, ans = one;
                bool conv = false;
                for (int it = 0; it < 80; ++it) {
                    r = _mm512_add_ps(r, one);
                    c = _mm512_mul_ps(c, _mm512_div_ps(x, r));
                    ans = _mm512_add_ps(ans, c);
                    if (_mm512_cmp_ps_mask(c, _mm512_mul_ps(eps_ser, ans), _CMP_NLE_UQ) == 0) {
                        conv = true;
                        break;
                    }
                }
                if (__builtin_expect(conv, 1)) {
                    __m512 p = _mm512_div_ps(_mm512_mul_ps(ans, fac), a);
                    p = _mm512_min_ps(one, _mm512_max_ps(zero, p));
                    _mm512_store_ps(sout + k, IsGamma ? p : _mm512_sub_ps(one, p));
                } else {
                    for (int m = 0; m < 16 && k + m < ns; ++m) {
                        sout[k + m] = IsGamma ? calc_igamma(sa[k + m], sx[k + m])
                                              : calc_igammac(sa[k + m], sx[k + m]);
                    }
                }
            }
            for (int k = 0; k < ns; ++k) dp[base + sidx[k]] = sout[k];
        }
        if (nc > 0) {
            const int ncp = (nc + 15) & ~15;
            for (int k = nc; k < ncp; ++k) { ca[k] = 1.0f; cx[k] = 3.0f; }
            for (int k = 0; k < ncp; k += 16) {
                const __m512 a = _mm512_load_ps(ca + k);
                const __m512 x = _mm512_load_ps(cx + k);
                const __m512 fac = igam_fac_f32_512(a, x);
                __m512 b = _mm512_sub_ps(_mm512_add_ps(x, one), a);
                __m512 c = huge;
                __m512 d = _mm512_div_ps(one, b);
                __m512 h = d;
                bool conv = false;
                for (int it = 1; it <= 80; ++it) {
                    const __m512 fi = _mm512_set1_ps(static_cast<float>(it));
                    const __m512 an = _mm512_mul_ps(fi, _mm512_sub_ps(a, fi));
                    b = _mm512_add_ps(b, two);
                    d = _mm512_fmadd_ps(an, d, b);
                    d = _mm512_mask_blend_ps(_mm512_cmp_ps_mask(_mm512_abs_ps(d), tiny, _CMP_LT_OQ), d, tiny);
                    c = _mm512_add_ps(b, _mm512_div_ps(an, c));
                    c = _mm512_mask_blend_ps(_mm512_cmp_ps_mask(_mm512_abs_ps(c), tiny, _CMP_LT_OQ), c, tiny);
                    d = _mm512_div_ps(one, d);
                    const __m512 delta = _mm512_mul_ps(d, c);
                    h = _mm512_mul_ps(h, delta);
                    if (_mm512_cmp_ps_mask(_mm512_abs_ps(_mm512_sub_ps(delta, one)), eps_cf, _CMP_NLE_UQ) == 0) {
                        conv = true;
                        break;
                    }
                }
                if (__builtin_expect(conv, 1)) {
                    __m512 q = _mm512_mul_ps(h, fac);
                    q = _mm512_min_ps(one, _mm512_max_ps(zero, q));
                    _mm512_store_ps(cout + k, IsGamma ? _mm512_sub_ps(one, q) : q);
                } else {
                    for (int m = 0; m < 16 && k + m < nc; ++m) {
                        cout[k + m] = IsGamma ? calc_igamma(ca[k + m], cx[k + m])
                                              : calc_igammac(ca[k + m], cx[k + m]);
                    }
                }
            }
            for (int k = 0; k < nc; ++k) dp[base + cidx[k]] = cout[k];
        }
    }
}

__attribute__((target("avx2,fma"), always_inline))
static inline __m256 igam_log_f32_256(__m256 x) {
    const __m256i ix = _mm256_castps_si256(x);
    const __m256i biased = _mm256_srli_epi32(_mm256_add_epi32(ix, _mm256_set1_epi32(0x00400000)), 23);
    const __m256i ei = _mm256_sub_epi32(biased, _mm256_set1_epi32(127));
    const __m256 m = _mm256_castsi256_ps(_mm256_sub_epi32(ix, _mm256_slli_epi32(ei, 23)));
    const __m256 u = _mm256_sub_ps(m, _mm256_set1_ps(1.0f));
    __m256 p = _mm256_set1_ps(-4.413553457e-2f);
    p = _mm256_fmadd_ps(p, u, _mm256_set1_ps(1.032194468e-1f));
    p = _mm256_fmadd_ps(p, u, _mm256_set1_ps(-1.310681637e-1f));
    p = _mm256_fmadd_ps(p, u, _mm256_set1_ps(1.448485294e-1f));
    p = _mm256_fmadd_ps(p, u, _mm256_set1_ps(-1.665304757e-1f));
    p = _mm256_fmadd_ps(p, u, _mm256_set1_ps(1.999078531e-1f));
    p = _mm256_fmadd_ps(p, u, _mm256_set1_ps(-2.499990939e-1f));
    p = _mm256_fmadd_ps(p, u, _mm256_set1_ps(3.333346255e-1f));
    p = _mm256_fmadd_ps(p, u, _mm256_set1_ps(-5.000000213e-1f));
    p = _mm256_fmadd_ps(p, u, _mm256_set1_ps(9.999999972e-1f));
    return _mm256_fmadd_ps(_mm256_cvtepi32_ps(ei), _mm256_set1_ps(0.693147182464599609375f),
                           _mm256_mul_ps(u, p));
}

__attribute__((target("avx2,fma"), always_inline))
static inline __m256 igam_exp_f32_256(__m256 x) {
    const __m256 one = _mm256_set1_ps(1.0f);
    const __m256 k = _mm256_round_ps(_mm256_mul_ps(x, _mm256_set1_ps(1.44269504088896341f)),
                                     _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC);
    const __m256i ki = _mm256_cvtps_epi32(k);
    __m256 r = _mm256_fnmadd_ps(k, _mm256_set1_ps(0.693145751953125f), x);
    r = _mm256_fnmadd_ps(k, _mm256_set1_ps(1.428606765330187e-6f), r);
    __m256 p = _mm256_set1_ps(1.3888889e-3f);
    p = _mm256_fmadd_ps(p, r, _mm256_set1_ps(8.3333338e-3f));
    p = _mm256_fmadd_ps(p, r, _mm256_set1_ps(4.1666668e-2f));
    p = _mm256_fmadd_ps(p, r, _mm256_set1_ps(1.6666667e-1f));
    p = _mm256_fmadd_ps(p, r, _mm256_set1_ps(0.5f));
    p = _mm256_fmadd_ps(p, r, one);
    p = _mm256_fmadd_ps(p, r, one);
    const __m256 s = _mm256_castsi256_ps(_mm256_slli_epi32(_mm256_add_epi32(ki, _mm256_set1_epi32(127)), 23));
    return _mm256_mul_ps(p, s);
}

__attribute__((target("avx2,fma"), always_inline))
static inline __m256 igam_fac_f32_256(__m256 a, __m256 x) {
    const __m256 t = _mm256_add_ps(a, _mm256_set1_ps(4.5f));
    const __m256 arg = _mm256_fmadd_ps(a, igam_log_f32_256(_mm256_div_ps(x, t)), _mm256_sub_ps(t, x));
    const __m256 alive = _mm256_cmp_ps(arg, _mm256_set1_ps(-87.0f), _CMP_GE_OQ);
    const __m256 e = igam_exp_f32_256(_mm256_max_ps(arg, _mm256_set1_ps(-87.0f)));
    __m256 den = _mm256_add_ps(a, _mm256_set1_ps(15.0f));
    den = _mm256_fmadd_ps(den, a, _mm256_set1_ps(85.0f));
    den = _mm256_fmadd_ps(den, a, _mm256_set1_ps(225.0f));
    den = _mm256_fmadd_ps(den, a, _mm256_set1_ps(274.0f));
    den = _mm256_fmadd_ps(den, a, _mm256_set1_ps(120.0f));
    den = _mm256_mul_ps(den, a);
    __m256 num = _mm256_set1_ps(2.506628275107297f);
    num = _mm256_fmadd_ps(num, a, _mm256_set1_ps(68.8278346917514f));
    num = _mm256_fmadd_ps(num, a, _mm256_set1_ps(787.1878972068438f));
    num = _mm256_fmadd_ps(num, a, _mm256_set1_ps(4800.082795806557f));
    num = _mm256_fmadd_ps(num, a, _mm256_set1_ps(16459.041605996215f));
    num = _mm256_fmadd_ps(num, a, _mm256_set1_ps(30090.36576389956f));
    num = _mm256_fmadd_ps(num, a, _mm256_set1_ps(22914.620627169163f));
    const __m256 res = _mm256_div_ps(_mm256_mul_ps(_mm256_mul_ps(e, _mm256_sqrt_ps(t)), den), num);
    return _mm256_and_ps(alive, res);
}

template <bool IsGamma>
__attribute__((target("avx2,fma"), noinline))
static void igamma_f32_avx2(const float* ap, const float* xp, float* dp, int64_t n) {
    constexpr int kTile = 256;
    alignas(32) float sa[kTile + 8], sx[kTile + 8], sout[kTile + 8];
    alignas(32) float ca[kTile + 8], cx[kTile + 8], cout[kTile + 8];
    uint16_t sidx[kTile], cidx[kTile];
    const float qnan = std::numeric_limits<float>::quiet_NaN();
    const __m256 zero = _mm256_setzero_ps();
    const __m256 one = _mm256_set1_ps(1.0f);
    const __m256 two = _mm256_set1_ps(2.0f);
    const __m256 signbit = _mm256_set1_ps(-0.0f);
    const __m256 eps_ser = _mm256_set1_ps(1.2e-7f);
    const __m256 eps_cf = _mm256_set1_ps(2.4e-7f);
    const __m256 tiny = _mm256_set1_ps(1.0e-30f);
    const __m256 huge = _mm256_set1_ps(1.0e30f);

    for (int64_t base = 0; base < n; base += kTile) {
        const int len = static_cast<int>(std::min<int64_t>(kTile, n - base));
        int ns = 0, nc = 0;
        for (int j = 0; j < len; ++j) {
            const float a = ap[base + j];
            const float x = xp[base + j];
            if (a < 0.0f || x < 0.0f) {
                dp[base + j] = qnan;
            } else if (a >= 0.05f && a < 20.0f && x >= 1.0e-34f && x < 40.0f) {
                if (x < a + 1.0f) {
                    if (IsGamma || a >= 0.8f || x < 0.5f * a) {
                        sa[ns] = a; sx[ns] = x; sidx[ns] = static_cast<uint16_t>(j); ++ns;
                    } else {
                        dp[base + j] = calc_igammac(a, x);
                    }
                } else {
                    ca[nc] = a; cx[nc] = x; cidx[nc] = static_cast<uint16_t>(j); ++nc;
                }
            } else {
                dp[base + j] = IsGamma ? calc_igamma(a, x) : calc_igammac(a, x);
            }
        }
        if (ns > 0) {
            const int nsp = (ns + 7) & ~7;
            for (int k = ns; k < nsp; ++k) { sa[k] = 1.0f; sx[k] = 0.5f; }
            for (int k = 0; k < nsp; k += 8) {
                const __m256 a = _mm256_load_ps(sa + k);
                const __m256 x = _mm256_load_ps(sx + k);
                const __m256 fac = igam_fac_f32_256(a, x);
                __m256 r = a, c = one, ans = one;
                bool conv = false;
                for (int it = 0; it < 80; ++it) {
                    r = _mm256_add_ps(r, one);
                    c = _mm256_mul_ps(c, _mm256_div_ps(x, r));
                    ans = _mm256_add_ps(ans, c);
                    if (_mm256_movemask_ps(_mm256_cmp_ps(c, _mm256_mul_ps(eps_ser, ans), _CMP_NLE_UQ)) == 0) {
                        conv = true;
                        break;
                    }
                }
                if (__builtin_expect(conv, 1)) {
                    __m256 p = _mm256_div_ps(_mm256_mul_ps(ans, fac), a);
                    p = _mm256_min_ps(one, _mm256_max_ps(zero, p));
                    _mm256_store_ps(sout + k, IsGamma ? p : _mm256_sub_ps(one, p));
                } else {
                    for (int m = 0; m < 8 && k + m < ns; ++m) {
                        sout[k + m] = IsGamma ? calc_igamma(sa[k + m], sx[k + m])
                                              : calc_igammac(sa[k + m], sx[k + m]);
                    }
                }
            }
            for (int k = 0; k < ns; ++k) dp[base + sidx[k]] = sout[k];
        }
        if (nc > 0) {
            const int ncp = (nc + 7) & ~7;
            for (int k = nc; k < ncp; ++k) { ca[k] = 1.0f; cx[k] = 3.0f; }
            for (int k = 0; k < ncp; k += 8) {
                const __m256 a = _mm256_load_ps(ca + k);
                const __m256 x = _mm256_load_ps(cx + k);
                const __m256 fac = igam_fac_f32_256(a, x);
                __m256 b = _mm256_sub_ps(_mm256_add_ps(x, one), a);
                __m256 c = huge;
                __m256 d = _mm256_div_ps(one, b);
                __m256 h = d;
                bool conv = false;
                for (int it = 1; it <= 80; ++it) {
                    const __m256 fi = _mm256_set1_ps(static_cast<float>(it));
                    const __m256 an = _mm256_mul_ps(fi, _mm256_sub_ps(a, fi));
                    b = _mm256_add_ps(b, two);
                    d = _mm256_fmadd_ps(an, d, b);
                    d = _mm256_blendv_ps(d, tiny, _mm256_cmp_ps(_mm256_andnot_ps(signbit, d), tiny, _CMP_LT_OQ));
                    c = _mm256_add_ps(b, _mm256_div_ps(an, c));
                    c = _mm256_blendv_ps(c, tiny, _mm256_cmp_ps(_mm256_andnot_ps(signbit, c), tiny, _CMP_LT_OQ));
                    d = _mm256_div_ps(one, d);
                    const __m256 delta = _mm256_mul_ps(d, c);
                    h = _mm256_mul_ps(h, delta);
                    if (_mm256_movemask_ps(_mm256_cmp_ps(_mm256_andnot_ps(signbit, _mm256_sub_ps(delta, one)), eps_cf, _CMP_NLE_UQ)) == 0) {
                        conv = true;
                        break;
                    }
                }
                if (__builtin_expect(conv, 1)) {
                    __m256 q = _mm256_mul_ps(h, fac);
                    q = _mm256_min_ps(one, _mm256_max_ps(zero, q));
                    _mm256_store_ps(cout + k, IsGamma ? _mm256_sub_ps(one, q) : q);
                } else {
                    for (int m = 0; m < 8 && k + m < nc; ++m) {
                        cout[k + m] = IsGamma ? calc_igamma(ca[k + m], cx[k + m])
                                              : calc_igammac(ca[k + m], cx[k + m]);
                    }
                }
            }
            for (int k = 0; k < nc; ++k) dp[base + cidx[k]] = cout[k];
        }
    }
}
#elif defined(__aarch64__)
static inline float32x4_t igam_log_f32_neon(float32x4_t x) {
    const uint32x4_t ux = vreinterpretq_u32_f32(x);
    const uint32x4_t biased = vshrq_n_u32(vaddq_u32(ux, vdupq_n_u32(0x00400000u)), 23);
    const int32x4_t ei = vsubq_s32(vreinterpretq_s32_u32(biased), vdupq_n_s32(127));
    const float32x4_t m = vreinterpretq_f32_u32(vsubq_u32(ux, vreinterpretq_u32_s32(vshlq_n_s32(ei, 23))));
    const float32x4_t u = vsubq_f32(m, vdupq_n_f32(1.0f));
    float32x4_t p = vdupq_n_f32(-4.413553457e-2f);
    p = vfmaq_f32(vdupq_n_f32(1.032194468e-1f), p, u);
    p = vfmaq_f32(vdupq_n_f32(-1.310681637e-1f), p, u);
    p = vfmaq_f32(vdupq_n_f32(1.448485294e-1f), p, u);
    p = vfmaq_f32(vdupq_n_f32(-1.665304757e-1f), p, u);
    p = vfmaq_f32(vdupq_n_f32(1.999078531e-1f), p, u);
    p = vfmaq_f32(vdupq_n_f32(-2.499990939e-1f), p, u);
    p = vfmaq_f32(vdupq_n_f32(3.333346255e-1f), p, u);
    p = vfmaq_f32(vdupq_n_f32(-5.000000213e-1f), p, u);
    p = vfmaq_f32(vdupq_n_f32(9.999999972e-1f), p, u);
    return vfmaq_f32(vmulq_f32(u, p), vcvtq_f32_s32(ei), vdupq_n_f32(0.693147182464599609375f));
}

static inline float32x4_t igam_exp_f32_neon(float32x4_t x) {
    const float32x4_t one = vdupq_n_f32(1.0f);
    const float32x4_t k = vrndnq_f32(vmulq_f32(x, vdupq_n_f32(1.44269504088896341f)));
    const int32x4_t ki = vcvtq_s32_f32(k);
    float32x4_t r = vfmsq_f32(x, k, vdupq_n_f32(0.693145751953125f));
    r = vfmsq_f32(r, k, vdupq_n_f32(1.428606765330187e-6f));
    float32x4_t p = vdupq_n_f32(1.3888889e-3f);
    p = vfmaq_f32(vdupq_n_f32(8.3333338e-3f), p, r);
    p = vfmaq_f32(vdupq_n_f32(4.1666668e-2f), p, r);
    p = vfmaq_f32(vdupq_n_f32(1.6666667e-1f), p, r);
    p = vfmaq_f32(vdupq_n_f32(0.5f), p, r);
    p = vfmaq_f32(one, p, r);
    p = vfmaq_f32(one, p, r);
    const float32x4_t s = vreinterpretq_f32_s32(vshlq_n_s32(vaddq_s32(ki, vdupq_n_s32(127)), 23));
    return vmulq_f32(p, s);
}

static inline float32x4_t igam_fac_f32_neon(float32x4_t a, float32x4_t x) {
    const float32x4_t t = vaddq_f32(a, vdupq_n_f32(4.5f));
    const float32x4_t arg = vfmaq_f32(vsubq_f32(t, x), a, igam_log_f32_neon(vdivq_f32(x, t)));
    const uint32x4_t alive = vcgeq_f32(arg, vdupq_n_f32(-87.0f));
    const float32x4_t e = igam_exp_f32_neon(vmaxq_f32(arg, vdupq_n_f32(-87.0f)));
    float32x4_t den = vaddq_f32(a, vdupq_n_f32(15.0f));
    den = vfmaq_f32(vdupq_n_f32(85.0f), den, a);
    den = vfmaq_f32(vdupq_n_f32(225.0f), den, a);
    den = vfmaq_f32(vdupq_n_f32(274.0f), den, a);
    den = vfmaq_f32(vdupq_n_f32(120.0f), den, a);
    den = vmulq_f32(den, a);
    float32x4_t num = vdupq_n_f32(2.506628275107297f);
    num = vfmaq_f32(vdupq_n_f32(68.8278346917514f), num, a);
    num = vfmaq_f32(vdupq_n_f32(787.1878972068438f), num, a);
    num = vfmaq_f32(vdupq_n_f32(4800.082795806557f), num, a);
    num = vfmaq_f32(vdupq_n_f32(16459.041605996215f), num, a);
    num = vfmaq_f32(vdupq_n_f32(30090.36576389956f), num, a);
    num = vfmaq_f32(vdupq_n_f32(22914.620627169163f), num, a);
    const float32x4_t res = vdivq_f32(vmulq_f32(vmulq_f32(e, vsqrtq_f32(t)), den), num);
    return vreinterpretq_f32_u32(vandq_u32(alive, vreinterpretq_u32_f32(res)));
}

template <bool IsGamma>
__attribute__((noinline))
static void igamma_f32_neon(const float* ap, const float* xp, float* dp, int64_t n) {
    constexpr int kTile = 256;
    alignas(16) float sa[kTile + 4], sx[kTile + 4], sout[kTile + 4];
    alignas(16) float ca[kTile + 4], cx[kTile + 4], cout[kTile + 4];
    uint16_t sidx[kTile], cidx[kTile];
    const float qnan = std::numeric_limits<float>::quiet_NaN();
    const float32x4_t zero = vdupq_n_f32(0.0f);
    const float32x4_t one = vdupq_n_f32(1.0f);
    const float32x4_t two = vdupq_n_f32(2.0f);
    const float32x4_t eps_ser = vdupq_n_f32(1.2e-7f);
    const float32x4_t eps_cf = vdupq_n_f32(2.4e-7f);
    const float32x4_t tiny = vdupq_n_f32(1.0e-30f);
    const float32x4_t huge = vdupq_n_f32(1.0e30f);

    for (int64_t base = 0; base < n; base += kTile) {
        const int len = static_cast<int>(std::min<int64_t>(kTile, n - base));
        int ns = 0, nc = 0;
        for (int j = 0; j < len; ++j) {
            const float a = ap[base + j];
            const float x = xp[base + j];
            if (a < 0.0f || x < 0.0f) {
                dp[base + j] = qnan;
            } else if (a >= 0.05f && a < 20.0f && x >= 1.0e-34f && x < 40.0f) {
                if (x < a + 1.0f) {
                    if (IsGamma || a >= 0.8f || x < 0.5f * a) {
                        sa[ns] = a; sx[ns] = x; sidx[ns] = static_cast<uint16_t>(j); ++ns;
                    } else {
                        dp[base + j] = calc_igammac(a, x);
                    }
                } else {
                    ca[nc] = a; cx[nc] = x; cidx[nc] = static_cast<uint16_t>(j); ++nc;
                }
            } else {
                dp[base + j] = IsGamma ? calc_igamma(a, x) : calc_igammac(a, x);
            }
        }
        if (ns > 0) {
            const int nsp = (ns + 3) & ~3;
            for (int k = ns; k < nsp; ++k) { sa[k] = 1.0f; sx[k] = 0.5f; }
            for (int k = 0; k < nsp; k += 4) {
                const float32x4_t a = vld1q_f32(sa + k);
                const float32x4_t x = vld1q_f32(sx + k);
                const float32x4_t fac = igam_fac_f32_neon(a, x);
                float32x4_t r = a, c = one, ans = one;
                bool conv = false;
                for (int it = 0; it < 80; ++it) {
                    r = vaddq_f32(r, one);
                    c = vmulq_f32(c, vdivq_f32(x, r));
                    ans = vaddq_f32(ans, c);
                    if (vminvq_u32(vcleq_f32(c, vmulq_f32(eps_ser, ans))) != 0) {
                        conv = true;
                        break;
                    }
                }
                if (__builtin_expect(conv, 1)) {
                    float32x4_t p = vdivq_f32(vmulq_f32(ans, fac), a);
                    p = vminq_f32(one, vmaxq_f32(zero, p));
                    vst1q_f32(sout + k, IsGamma ? p : vsubq_f32(one, p));
                } else {
                    for (int m = 0; m < 4 && k + m < ns; ++m) {
                        sout[k + m] = IsGamma ? calc_igamma(sa[k + m], sx[k + m])
                                              : calc_igammac(sa[k + m], sx[k + m]);
                    }
                }
            }
            for (int k = 0; k < ns; ++k) dp[base + sidx[k]] = sout[k];
        }
        if (nc > 0) {
            const int ncp = (nc + 3) & ~3;
            for (int k = nc; k < ncp; ++k) { ca[k] = 1.0f; cx[k] = 3.0f; }
            for (int k = 0; k < ncp; k += 4) {
                const float32x4_t a = vld1q_f32(ca + k);
                const float32x4_t x = vld1q_f32(cx + k);
                const float32x4_t fac = igam_fac_f32_neon(a, x);
                float32x4_t b = vsubq_f32(vaddq_f32(x, one), a);
                float32x4_t c = huge;
                float32x4_t d = vdivq_f32(one, b);
                float32x4_t h = d;
                bool conv = false;
                for (int it = 1; it <= 80; ++it) {
                    const float32x4_t fi = vdupq_n_f32(static_cast<float>(it));
                    const float32x4_t an = vmulq_f32(fi, vsubq_f32(a, fi));
                    b = vaddq_f32(b, two);
                    d = vfmaq_f32(b, an, d);
                    d = vbslq_f32(vcltq_f32(vabsq_f32(d), tiny), tiny, d);
                    c = vaddq_f32(b, vdivq_f32(an, c));
                    c = vbslq_f32(vcltq_f32(vabsq_f32(c), tiny), tiny, c);
                    d = vdivq_f32(one, d);
                    const float32x4_t delta = vmulq_f32(d, c);
                    h = vmulq_f32(h, delta);
                    if (vminvq_u32(vcleq_f32(vabsq_f32(vsubq_f32(delta, one)), eps_cf)) != 0) {
                        conv = true;
                        break;
                    }
                }
                if (__builtin_expect(conv, 1)) {
                    float32x4_t q = vmulq_f32(h, fac);
                    q = vminq_f32(one, vmaxq_f32(zero, q));
                    vst1q_f32(cout + k, IsGamma ? vsubq_f32(one, q) : q);
                } else {
                    for (int m = 0; m < 4 && k + m < nc; ++m) {
                        cout[k + m] = IsGamma ? calc_igamma(ca[k + m], cx[k + m])
                                              : calc_igammac(ca[k + m], cx[k + m]);
                    }
                }
            }
            for (int k = 0; k < nc; ++k) dp[base + cidx[k]] = cout[k];
        }
    }
}
#endif

template <bool IsGamma>
static inline void run_igamma_f32_flat(const float* ap, const float* xp, float* dp, int64_t numel) {
    if (numel == 0) return;
    constexpr int64_t kIgammaGrain = 2048;
#if defined(__x86_64__) && (defined(__GNUC__) || defined(__clang__))
    const bool use_512 = cpu::vecunary::avx512_available();
    const bool use_256 = !use_512 && ::tp_cpu_supports_avx2() && ::tp_cpu_supports_fma();
    if (use_512 || use_256) {
        if (numel <= kIgammaGrain) {
            if (use_512) igamma_f32_avx512<IsGamma>(ap, xp, dp, numel);
            else igamma_f32_avx2<IsGamma>(ap, xp, dp, numel);
        } else {
            parallel_for(0, numel, kIgammaGrain, [&](int64_t beg, int64_t end) {
                if (use_512) igamma_f32_avx512<IsGamma>(ap + beg, xp + beg, dp + beg, end - beg);
                else igamma_f32_avx2<IsGamma>(ap + beg, xp + beg, dp + beg, end - beg);
            });
        }
        return;
    }
#elif defined(__aarch64__)
    if (numel <= kIgammaGrain) {
        igamma_f32_neon<IsGamma>(ap, xp, dp, numel);
    } else {
        parallel_for(0, numel, kIgammaGrain, [&](int64_t beg, int64_t end) {
            igamma_f32_neon<IsGamma>(ap + beg, xp + beg, dp + beg, end - beg);
        });
    }
    return;
#endif
    parallel_for(0, numel, kIgammaGrain, [&](int64_t beg, int64_t end) {
        for (int64_t i = beg; i < end; ++i) {
            dp[i] = IsGamma ? calc_igamma(ap[i], xp[i]) : calc_igammac(ap[i], xp[i]);
        }
    });
}

// ---------------------------------------------------------------------------
// Vectorized Float32 Hurwitz zeta(x, q) = sum_{k=0}^{inf} (q + k)^{-x}.
//
// Stack-local 256-element tile bucketing isolates the main finite domain
// (1.001 < x < 12, 0.05 < q < 32), where every term's exponent -x*log(q+k)
// stays strictly inside (-44, +36) (zero overflow/underflow) and 6 direct
// terms + 5 Bernoulli Euler-Maclaurin terms match Cephes double zeta() to
// < 2e-6 relative error.  Pole/domain/boundary/NaN/Inf lanes either return
// in O(1) (x < 1 -> NaN, x == 1 -> +Inf) or fall back to exact scalar zeta().
// ---------------------------------------------------------------------------

#if defined(__x86_64__) && (defined(__GNUC__) || defined(__clang__))
__attribute__((target("avx512f,avx512dq"), noinline))
static void zeta_f32_avx512(const float* sp, const float* qp,
                            float* __restrict dp, int64_t n) {
    constexpr int kTile = 256;
    alignas(64) float bx[kTile], bq[kTile], by[kTile];
    int bidx[kTile];
    const __m512 one = _mm512_set1_ps(1.0f);
    const __m512 half = _mm512_set1_ps(0.5f);
    const __m512 two = _mm512_set1_ps(2.0f);
    const __m512 three = _mm512_set1_ps(3.0f);
    const __m512 four = _mm512_set1_ps(4.0f);
    const __m512 five = _mm512_set1_ps(5.0f);
    const __m512 six = _mm512_set1_ps(6.0f);
    const __m512 seven = _mm512_set1_ps(7.0f);
    const __m512 eight = _mm512_set1_ps(8.0f);
    const __m512 c0 = _mm512_set1_ps(1.0f / 12.0f);
    const __m512 c1 = _mm512_set1_ps(-1.0f / 720.0f);
    const __m512 c2 = _mm512_set1_ps(1.0f / 30240.0f);
    const __m512 c3 = _mm512_set1_ps(-1.0f / 1209600.0f);
    const __m512 c4 = _mm512_set1_ps(1.0f / 47900160.0f);
    const float qnan = std::numeric_limits<float>::quiet_NaN();
    const float pinf = std::numeric_limits<float>::infinity();

    for (int64_t base = 0; base < n; base += kTile) {
        const int len = static_cast<int>(std::min<int64_t>(kTile, n - base));
        int nb = 0;
        for (int j = 0; j < len; ++j) {
            const float x = sp[base + j];
            const float qv = qp[base + j];
            if (x > 1.001f && x < 12.0f && qv > 0.05f && qv < 32.0f) {
                bx[nb] = x;
                bq[nb] = qv;
                bidx[nb] = j;
                ++nb;
            } else if (x < 1.0f) {
                dp[base + j] = qnan;
            } else if (x == 1.0f) {
                dp[base + j] = pinf;
            } else {
                dp[base + j] = zeta<float>(x, qv);
            }
        }
        if (nb == 0) continue;
        const int nbp = (nb + 15) & ~15;
        for (int k = nb; k < nbp; ++k) { bx[k] = 2.0f; bq[k] = 1.0f; }
        for (int k = 0; k < nbp; k += 16) {
            const __m512 x = _mm512_load_ps(bx + k);
            const __m512 q = _mm512_load_ps(bq + k);
            const __m512 nx = _mm512_sub_ps(_mm512_setzero_ps(), x);
            __m512 acc = igam_exp_f32_512(_mm512_mul_ps(nx, igam_log_f32_512(q)));
            acc = _mm512_add_ps(acc, igam_exp_f32_512(_mm512_mul_ps(nx, igam_log_f32_512(_mm512_add_ps(q, one)))));
            acc = _mm512_add_ps(acc, igam_exp_f32_512(_mm512_mul_ps(nx, igam_log_f32_512(_mm512_add_ps(q, two)))));
            acc = _mm512_add_ps(acc, igam_exp_f32_512(_mm512_mul_ps(nx, igam_log_f32_512(_mm512_add_ps(q, three)))));
            acc = _mm512_add_ps(acc, igam_exp_f32_512(_mm512_mul_ps(nx, igam_log_f32_512(_mm512_add_ps(q, four)))));
            const __m512 w = _mm512_add_ps(q, five);
            __m512 b = igam_exp_f32_512(_mm512_mul_ps(nx, igam_log_f32_512(w)));
            acc = _mm512_add_ps(acc, b);
            const __m512 inv_w = _mm512_div_ps(one, w);
            const __m512 inv_w2 = _mm512_mul_ps(inv_w, inv_w);
            acc = _mm512_add_ps(acc, _mm512_div_ps(_mm512_mul_ps(b, w), _mm512_sub_ps(x, one)));
            acc = _mm512_fnmadd_ps(half, b, acc);
            __m512 a = x;
            b = _mm512_mul_ps(b, inv_w);
            acc = _mm512_fmadd_ps(_mm512_mul_ps(a, b), c0, acc);
            a = _mm512_mul_ps(a, _mm512_mul_ps(_mm512_add_ps(x, one), _mm512_add_ps(x, two)));
            b = _mm512_mul_ps(b, inv_w2);
            acc = _mm512_fmadd_ps(_mm512_mul_ps(a, b), c1, acc);
            a = _mm512_mul_ps(a, _mm512_mul_ps(_mm512_add_ps(x, three), _mm512_add_ps(x, four)));
            b = _mm512_mul_ps(b, inv_w2);
            acc = _mm512_fmadd_ps(_mm512_mul_ps(a, b), c2, acc);
            a = _mm512_mul_ps(a, _mm512_mul_ps(_mm512_add_ps(x, five), _mm512_add_ps(x, six)));
            b = _mm512_mul_ps(b, inv_w2);
            acc = _mm512_fmadd_ps(_mm512_mul_ps(a, b), c3, acc);
            a = _mm512_mul_ps(a, _mm512_mul_ps(_mm512_add_ps(x, seven), _mm512_add_ps(x, eight)));
            b = _mm512_mul_ps(b, inv_w2);
            acc = _mm512_fmadd_ps(_mm512_mul_ps(a, b), c4, acc);
            _mm512_store_ps(by + k, acc);
        }
        for (int k = 0; k < nb; ++k) dp[base + bidx[k]] = by[k];
    }
}

__attribute__((target("avx2,fma"), noinline))
static void zeta_f32_avx2(const float* sp, const float* qp,
                          float* __restrict dp, int64_t n) {
    constexpr int kTile = 256;
    alignas(32) float bx[kTile], bq[kTile], by[kTile];
    int bidx[kTile];
    const __m256 one = _mm256_set1_ps(1.0f);
    const __m256 half = _mm256_set1_ps(0.5f);
    const __m256 two = _mm256_set1_ps(2.0f);
    const __m256 three = _mm256_set1_ps(3.0f);
    const __m256 four = _mm256_set1_ps(4.0f);
    const __m256 five = _mm256_set1_ps(5.0f);
    const __m256 six = _mm256_set1_ps(6.0f);
    const __m256 seven = _mm256_set1_ps(7.0f);
    const __m256 eight = _mm256_set1_ps(8.0f);
    const __m256 c0 = _mm256_set1_ps(1.0f / 12.0f);
    const __m256 c1 = _mm256_set1_ps(-1.0f / 720.0f);
    const __m256 c2 = _mm256_set1_ps(1.0f / 30240.0f);
    const __m256 c3 = _mm256_set1_ps(-1.0f / 1209600.0f);
    const __m256 c4 = _mm256_set1_ps(1.0f / 47900160.0f);
    const float qnan = std::numeric_limits<float>::quiet_NaN();
    const float pinf = std::numeric_limits<float>::infinity();

    for (int64_t base = 0; base < n; base += kTile) {
        const int len = static_cast<int>(std::min<int64_t>(kTile, n - base));
        int nb = 0;
        for (int j = 0; j < len; ++j) {
            const float x = sp[base + j];
            const float qv = qp[base + j];
            if (x > 1.001f && x < 12.0f && qv > 0.05f && qv < 32.0f) {
                bx[nb] = x;
                bq[nb] = qv;
                bidx[nb] = j;
                ++nb;
            } else if (x < 1.0f) {
                dp[base + j] = qnan;
            } else if (x == 1.0f) {
                dp[base + j] = pinf;
            } else {
                dp[base + j] = zeta<float>(x, qv);
            }
        }
        if (nb == 0) continue;
        const int nbp = (nb + 7) & ~7;
        for (int k = nb; k < nbp; ++k) { bx[k] = 2.0f; bq[k] = 1.0f; }
        for (int k = 0; k < nbp; k += 8) {
            const __m256 x = _mm256_load_ps(bx + k);
            const __m256 q = _mm256_load_ps(bq + k);
            const __m256 nx = _mm256_sub_ps(_mm256_setzero_ps(), x);
            __m256 acc = igam_exp_f32_256(_mm256_mul_ps(nx, igam_log_f32_256(q)));
            acc = _mm256_add_ps(acc, igam_exp_f32_256(_mm256_mul_ps(nx, igam_log_f32_256(_mm256_add_ps(q, one)))));
            acc = _mm256_add_ps(acc, igam_exp_f32_256(_mm256_mul_ps(nx, igam_log_f32_256(_mm256_add_ps(q, two)))));
            acc = _mm256_add_ps(acc, igam_exp_f32_256(_mm256_mul_ps(nx, igam_log_f32_256(_mm256_add_ps(q, three)))));
            acc = _mm256_add_ps(acc, igam_exp_f32_256(_mm256_mul_ps(nx, igam_log_f32_256(_mm256_add_ps(q, four)))));
            const __m256 w = _mm256_add_ps(q, five);
            __m256 b = igam_exp_f32_256(_mm256_mul_ps(nx, igam_log_f32_256(w)));
            acc = _mm256_add_ps(acc, b);
            const __m256 inv_w = _mm256_div_ps(one, w);
            const __m256 inv_w2 = _mm256_mul_ps(inv_w, inv_w);
            acc = _mm256_add_ps(acc, _mm256_div_ps(_mm256_mul_ps(b, w), _mm256_sub_ps(x, one)));
            acc = _mm256_fnmadd_ps(half, b, acc);
            __m256 a = x;
            b = _mm256_mul_ps(b, inv_w);
            acc = _mm256_fmadd_ps(_mm256_mul_ps(a, b), c0, acc);
            a = _mm256_mul_ps(a, _mm256_mul_ps(_mm256_add_ps(x, one), _mm256_add_ps(x, two)));
            b = _mm256_mul_ps(b, inv_w2);
            acc = _mm256_fmadd_ps(_mm256_mul_ps(a, b), c1, acc);
            a = _mm256_mul_ps(a, _mm256_mul_ps(_mm256_add_ps(x, three), _mm256_add_ps(x, four)));
            b = _mm256_mul_ps(b, inv_w2);
            acc = _mm256_fmadd_ps(_mm256_mul_ps(a, b), c2, acc);
            a = _mm256_mul_ps(a, _mm256_mul_ps(_mm256_add_ps(x, five), _mm256_add_ps(x, six)));
            b = _mm256_mul_ps(b, inv_w2);
            acc = _mm256_fmadd_ps(_mm256_mul_ps(a, b), c3, acc);
            a = _mm256_mul_ps(a, _mm256_mul_ps(_mm256_add_ps(x, seven), _mm256_add_ps(x, eight)));
            b = _mm256_mul_ps(b, inv_w2);
            acc = _mm256_fmadd_ps(_mm256_mul_ps(a, b), c4, acc);
            _mm256_store_ps(by + k, acc);
        }
        for (int k = 0; k < nb; ++k) dp[base + bidx[k]] = by[k];
    }
}
#elif defined(__aarch64__)
__attribute__((noinline))
static void zeta_f32_neon(const float* sp, const float* qp,
                          float* __restrict dp, int64_t n) {
    constexpr int kTile = 256;
    alignas(16) float bx[kTile], bq[kTile], by[kTile];
    int bidx[kTile];
    const float32x4_t one = vdupq_n_f32(1.0f);
    const float32x4_t half = vdupq_n_f32(0.5f);
    const float32x4_t two = vdupq_n_f32(2.0f);
    const float32x4_t three = vdupq_n_f32(3.0f);
    const float32x4_t four = vdupq_n_f32(4.0f);
    const float32x4_t five = vdupq_n_f32(5.0f);
    const float32x4_t six = vdupq_n_f32(6.0f);
    const float32x4_t seven = vdupq_n_f32(7.0f);
    const float32x4_t eight = vdupq_n_f32(8.0f);
    const float32x4_t c0 = vdupq_n_f32(1.0f / 12.0f);
    const float32x4_t c1 = vdupq_n_f32(-1.0f / 720.0f);
    const float32x4_t c2 = vdupq_n_f32(1.0f / 30240.0f);
    const float32x4_t c3 = vdupq_n_f32(-1.0f / 1209600.0f);
    const float32x4_t c4 = vdupq_n_f32(1.0f / 47900160.0f);
    const float qnan = std::numeric_limits<float>::quiet_NaN();
    const float pinf = std::numeric_limits<float>::infinity();

    for (int64_t base = 0; base < n; base += kTile) {
        const int len = static_cast<int>(std::min<int64_t>(kTile, n - base));
        int nb = 0;
        for (int j = 0; j < len; ++j) {
            const float x = sp[base + j];
            const float qv = qp[base + j];
            if (x > 1.001f && x < 12.0f && qv > 0.05f && qv < 32.0f) {
                bx[nb] = x;
                bq[nb] = qv;
                bidx[nb] = j;
                ++nb;
            } else if (x < 1.0f) {
                dp[base + j] = qnan;
            } else if (x == 1.0f) {
                dp[base + j] = pinf;
            } else {
                dp[base + j] = zeta<float>(x, qv);
            }
        }
        if (nb == 0) continue;
        const int nbp = (nb + 3) & ~3;
        for (int k = nb; k < nbp; ++k) { bx[k] = 2.0f; bq[k] = 1.0f; }
        for (int k = 0; k < nbp; k += 4) {
            const float32x4_t x = vld1q_f32(bx + k);
            const float32x4_t q = vld1q_f32(bq + k);
            const float32x4_t nx = vnegq_f32(x);
            float32x4_t acc = igam_exp_f32_neon(vmulq_f32(nx, igam_log_f32_neon(q)));
            acc = vaddq_f32(acc, igam_exp_f32_neon(vmulq_f32(nx, igam_log_f32_neon(vaddq_f32(q, one)))));
            acc = vaddq_f32(acc, igam_exp_f32_neon(vmulq_f32(nx, igam_log_f32_neon(vaddq_f32(q, two)))));
            acc = vaddq_f32(acc, igam_exp_f32_neon(vmulq_f32(nx, igam_log_f32_neon(vaddq_f32(q, three)))));
            acc = vaddq_f32(acc, igam_exp_f32_neon(vmulq_f32(nx, igam_log_f32_neon(vaddq_f32(q, four)))));
            const float32x4_t w = vaddq_f32(q, five);
            float32x4_t b = igam_exp_f32_neon(vmulq_f32(nx, igam_log_f32_neon(w)));
            acc = vaddq_f32(acc, b);
            const float32x4_t inv_w = vdivq_f32(one, w);
            const float32x4_t inv_w2 = vmulq_f32(inv_w, inv_w);
            acc = vaddq_f32(acc, vdivq_f32(vmulq_f32(b, w), vsubq_f32(x, one)));
            acc = vfmsq_f32(acc, half, b);
            float32x4_t a = x;
            b = vmulq_f32(b, inv_w);
            acc = vfmaq_f32(acc, vmulq_f32(a, b), c0);
            a = vmulq_f32(a, vmulq_f32(vaddq_f32(x, one), vaddq_f32(x, two)));
            b = vmulq_f32(b, inv_w2);
            acc = vfmaq_f32(acc, vmulq_f32(a, b), c1);
            a = vmulq_f32(a, vmulq_f32(vaddq_f32(x, three), vaddq_f32(x, four)));
            b = vmulq_f32(b, inv_w2);
            acc = vfmaq_f32(acc, vmulq_f32(a, b), c2);
            a = vmulq_f32(a, vmulq_f32(vaddq_f32(x, five), vaddq_f32(x, six)));
            b = vmulq_f32(b, inv_w2);
            acc = vfmaq_f32(acc, vmulq_f32(a, b), c3);
            a = vmulq_f32(a, vmulq_f32(vaddq_f32(x, seven), vaddq_f32(x, eight)));
            b = vmulq_f32(b, inv_w2);
            acc = vfmaq_f32(acc, vmulq_f32(a, b), c4);
            vst1q_f32(by + k, acc);
        }
        for (int k = 0; k < nb; ++k) dp[base + bidx[k]] = by[k];
    }
}
#endif

static inline void run_zeta_f32_flat(const float* sp, const float* qp, float* dp, int64_t numel) {
    if (numel == 0) return;
    constexpr int64_t kZetaGrain = 2048;
#if defined(__x86_64__) && (defined(__GNUC__) || defined(__clang__))
    const bool use_512 = cpu::vecunary::avx512_available();
    const bool use_256 = !use_512 && ::tp_cpu_supports_avx2() && ::tp_cpu_supports_fma();
    if (use_512 || use_256) {
        if (numel <= kZetaGrain) {
            if (use_512) zeta_f32_avx512(sp, qp, dp, numel);
            else zeta_f32_avx2(sp, qp, dp, numel);
        } else {
            parallel_for(0, numel, kZetaGrain, [&](int64_t beg, int64_t end) {
                if (use_512) zeta_f32_avx512(sp + beg, qp + beg, dp + beg, end - beg);
                else zeta_f32_avx2(sp + beg, qp + beg, dp + beg, end - beg);
            });
        }
        return;
    }
#elif defined(__aarch64__)
    if (numel <= kZetaGrain) {
        zeta_f32_neon(sp, qp, dp, numel);
    } else {
        parallel_for(0, numel, kZetaGrain, [&](int64_t beg, int64_t end) {
            zeta_f32_neon(sp + beg, qp + beg, dp + beg, end - beg);
        });
    }
    return;
#endif
    parallel_for(0, numel, kZetaGrain, [&](int64_t beg, int64_t end) {
        for (int64_t i = beg; i < end; ++i) dp[i] = zeta<float>(sp[i], qp[i]);
    });
}

Tensor zeta_cpu(const Tensor& s, const Tensor& q) {
    if (s.dtype() == DType::Float32 && q.dtype() == DType::Float32 &&
        s.is_contiguous() && q.is_contiguous() &&
        s.device().is_cpu() && q.device().is_cpu() && s.sizes() == q.sizes()) {
        Tensor out = alloc_contiguous_cpu_special(s, DType::Float32);
        run_zeta_f32_flat(s.data_ptr<float>(), q.data_ptr<float>(),
                          out.data_ptr<float>(), s.numel());
        return out;
    }
    return binary_float_kernel(s, q, [](auto a, auto b) {
        return zeta(a, b);
    }, "zeta");
}

Tensor gammainc_cpu(const Tensor& a, const Tensor& x) {
    if (a.dtype() == DType::Float32 && x.dtype() == DType::Float32 &&
        a.is_contiguous() && x.is_contiguous() &&
        a.device().is_cpu() && x.device().is_cpu() && a.sizes() == x.sizes()) {
        Tensor out = alloc_contiguous_cpu_special(a, DType::Float32);
        run_igamma_f32_flat<true>(a.data_ptr<float>(), x.data_ptr<float>(),
                                  out.data_ptr<float>(), a.numel());
        return out;
    }
    return binary_float_kernel(a, x, [](auto p, auto v) {
        return calc_igamma(p, v);
    }, "gammainc");
}
Tensor gammaincc_cpu(const Tensor& a, const Tensor& x) {
    if (a.dtype() == DType::Float32 && x.dtype() == DType::Float32 &&
        a.is_contiguous() && x.is_contiguous() &&
        a.device().is_cpu() && x.device().is_cpu() && a.sizes() == x.sizes()) {
        Tensor out = alloc_contiguous_cpu_special(a, DType::Float32);
        run_igamma_f32_flat<false>(a.data_ptr<float>(), x.data_ptr<float>(),
                                   out.data_ptr<float>(), a.numel());
        return out;
    }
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
    if (a.dtype() == DType::Float32 && x.dtype() == DType::Float32 &&
        a.is_contiguous() && x.is_contiguous() &&
        a.device().is_cpu() && x.device().is_cpu() && a.sizes() == x.sizes()) {
        Tensor out = alloc_contiguous_cpu_special(a, DType::Float32);
        run_igamma_f32_flat<true>(a.data_ptr<float>(), x.data_ptr<float>(),
                                  out.data_ptr<float>(), a.numel());
        return out;
    }
    return binary_float_kernel(a, x, IgammaPair{}, "igamma");
}
Tensor& igamma_out_cpu(const Tensor& a, const Tensor& x, Tensor& out) {
    if (a.dtype() == DType::Float32 && x.dtype() == DType::Float32 &&
        out.dtype() == DType::Float32 && a.is_contiguous() && x.is_contiguous() &&
        out.is_contiguous() && a.device().is_cpu() && x.device().is_cpu() &&
        out.device().is_cpu() && a.sizes() == x.sizes() && a.sizes() == out.sizes()) {
        const int64_t numel = a.numel();
        const float* ap = a.data_ptr<float>();
        const float* xp = x.data_ptr<float>();
        float* dp = out.data_ptr<float>();
        const auto pa = reinterpret_cast<uintptr_t>(ap);
        const auto px = reinterpret_cast<uintptr_t>(xp);
        const auto pd = reinterpret_cast<uintptr_t>(dp);
        const size_t nbytes = static_cast<size_t>(numel) * sizeof(float);
        const bool ok_a = (pd == pa || pd + nbytes <= pa || pa + nbytes <= pd);
        const bool ok_x = (pd == px || pd + nbytes <= px || px + nbytes <= pd);
        if (ok_a && ok_x) {
            run_igamma_f32_flat<true>(ap, xp, dp, numel);
            return out;
        }
    }
    return binary_float_out_kernel(a, x, out, igamma_cpu, IgammaPair{}, "igamma");
}
Tensor igammac_cpu(const Tensor& a, const Tensor& x) {
    if (a.dtype() == DType::Float32 && x.dtype() == DType::Float32 &&
        a.is_contiguous() && x.is_contiguous() &&
        a.device().is_cpu() && x.device().is_cpu() && a.sizes() == x.sizes()) {
        Tensor out = alloc_contiguous_cpu_special(a, DType::Float32);
        run_igamma_f32_flat<false>(a.data_ptr<float>(), x.data_ptr<float>(),
                                   out.data_ptr<float>(), a.numel());
        return out;
    }
    return binary_float_kernel(a, x, IgammacPair{}, "igammac");
}
Tensor& igammac_out_cpu(const Tensor& a, const Tensor& x, Tensor& out) {
    if (a.dtype() == DType::Float32 && x.dtype() == DType::Float32 &&
        out.dtype() == DType::Float32 && a.is_contiguous() && x.is_contiguous() &&
        out.is_contiguous() && a.device().is_cpu() && x.device().is_cpu() &&
        out.device().is_cpu() && a.sizes() == x.sizes() && a.sizes() == out.sizes()) {
        const int64_t numel = a.numel();
        const float* ap = a.data_ptr<float>();
        const float* xp = x.data_ptr<float>();
        float* dp = out.data_ptr<float>();
        const auto pa = reinterpret_cast<uintptr_t>(ap);
        const auto px = reinterpret_cast<uintptr_t>(xp);
        const auto pd = reinterpret_cast<uintptr_t>(dp);
        const size_t nbytes = static_cast<size_t>(numel) * sizeof(float);
        const bool ok_a = (pd == pa || pd + nbytes <= pa || pa + nbytes <= pd);
        const bool ok_x = (pd == px || pd + nbytes <= px || px + nbytes <= pd);
        if (ok_a && ok_x) {
            run_igamma_f32_flat<false>(ap, xp, dp, numel);
            return out;
        }
    }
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
