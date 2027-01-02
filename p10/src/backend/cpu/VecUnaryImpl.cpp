// Out-of-line implementation of the CPU vectorized unary engine
// (AVX2/AVX-512/SLEEF/MKL VML). Compiled once into p10 so callers
// including cpu/VecUnary.h do not recompile 3,600+ lines of SIMD loops.

#include "cpu/VecUnary.h"
#include "cpu/VecUnaryPrimitives.h"
#include "cpu/vec/ErfPoly.h"
#include "cpu/vec/SleefShims.h"
#if defined(__x86_64__) && (defined(__GNUC__) || defined(__clang__))
#include <cpuid.h>
#elif defined(__aarch64__)
#include <arm_neon.h>
#endif

namespace tensorplay {
namespace cpu {
namespace vecunary {

static inline float scalar_apply_simple_f32(VOp op, VParams prm, float x) {
    switch (op) {
        case VOp::Abs: return std::abs(x);
        case VOp::Neg: return -x;
        case VOp::Sign: return x > 0.0f ? 1.0f : (x < 0.0f ? -1.0f : 0.0f);
        case VOp::Square: return x * x;
        case VOp::Floor: return std::floor(x);
        case VOp::Ceil: return std::ceil(x);
        case VOp::Trunc: return std::trunc(x);
        case VOp::Round: return std::nearbyint(x);
        case VOp::Frac: return x - std::trunc(x);
        case VOp::Relu: return x < 0.0f ? 0.0f : x;
        case VOp::Relu6: return x < 0.0f ? 0.0f : (x > 6.0f ? 6.0f : x);
        case VOp::Hardtanh: {
            const float lo = static_cast<float>(prm.p0);
            const float hi = static_cast<float>(prm.p1);
            return x < lo ? lo : (x > hi ? hi : x);
        }
        case VOp::LeakyRelu: {
            const float slope = static_cast<float>(prm.p0);
            return x < 0.0f ? slope * x : x;
        }
        case VOp::Hardswish: {
            const float v = x + 3.0f;
            const float cl = v < 0.0f ? 0.0f : (v > 6.0f ? 6.0f : v);
            return x * cl / 6.0f;
        }
        case VOp::Hardsigmoid: {
            const float v = x + 3.0f;
            const float cl = v < 0.0f ? 0.0f : (v > 6.0f ? 6.0f : v);
            return cl / 6.0f;
        }
        case VOp::Threshold: {
            const float thr = static_cast<float>(prm.p0);
            const float val = static_cast<float>(prm.p1);
            return x <= thr ? val : x;
        }
        case VOp::Hardshrink: {
            const float hi = static_cast<float>(prm.p0);
            const float lo = static_cast<float>(-prm.p0);
            return (x >= lo && x <= hi) ? 0.0f : x;
        }
        case VOp::Softshrink: {
            const float lam = static_cast<float>(prm.p0);
            return x > lam ? x - lam : (x < -lam ? x + lam : x * 0.0f);
        }
#ifdef TP_VECUNARY_NEON
        case VOp::Sqrt: return std::sqrt(x);
        case VOp::Reciprocal: return 1.0f / x;
#endif
        default: return x;
    }
}

#ifdef TP_VECUNARY_SLEEF

constexpr float kSignBitF = -0.0f;

// Natural logarithm of a float vector, and its base-2 and base-10 scalings.
//
// The input is split as 2^e * m with e = round(log2 x), so m lands in
// [0.75, 1.5).  Rounding the exponent instead of truncating it is what keeps
// inputs near 1 accurate: they reduce to e = 0 and m close to 1, and the
// result is then formed from a leading term that already is the answer rather
// than from the difference of two numbers near 0.7.
//
// Under that reduction log(m) = log(1 + u) = u * P(u) with u = m - 1 in
// [-0.25, 0.5).  The fitted P keeps its constant term at 1, so the relative
// error stays bounded as u approaches zero; the worst relative error over the
// interval is 1.2e-8, about 0.1 ulp.
//
// The base only scales P and changes the exponent term, so all three come out
// of one template.  Base 2 adds the integer exponent straight to the mantissa
// term; the other two fold the log of their base into P, which keeps the
// mantissa product free of an extra scaling multiply.
enum class LogBase { E, Two, Ten };

template <LogBase Base>
constexpr float log_poly_scale() {
    if constexpr (Base == LogBase::Two) {
        return 1.44269504088896341f;
    } else if constexpr (Base == LogBase::Ten) {
        return 0.4342944819032518f;
    } else {
        return 1.0f;
    }
}

// Fast drops the subnormal rescale and the domain fix-up; the caller then
// guarantees every lane is a positive normal float.
template <LogBase Base, bool Fast>
__attribute__((target("avx2,fma"), always_inline))
inline __m256 v_log_impl(__m256 x) {
    constexpr float kScale = log_poly_scale<Base>();
    __m256i ix;
    __m256 tiny = _mm256_setzero_ps();
    if constexpr (Fast) {
        ix = _mm256_castps_si256(x);
    } else {
        // A subnormal leaves the exponent field at zero and its leading bit
        // in the mantissa, so it is scaled into the normal range first and
        // the factor is paid back out of the exponent.
        tiny = _mm256_cmp_ps(x, _mm256_set1_ps(1.1754944e-38f), _CMP_LT_OQ);
        ix = _mm256_castps_si256(
            _mm256_blendv_ps(x, _mm256_mul_ps(x, _mm256_set1_ps(1.8446744e19f)), tiny));
    }
    // Adding half a mantissa range before shifting rounds the exponent to
    // nearest.  Subtracting the exponent field from the original bit pattern
    // then leaves 0.75 <= m < 1.5.
    const __m256i biased =
        _mm256_srli_epi32(_mm256_add_epi32(ix, _mm256_set1_epi32(0x00400000)), 23);
    const __m256i ei = _mm256_sub_epi32(biased, _mm256_set1_epi32(127));
    // Removing the exponent field leaves x / 2^ei in [0.75, 1.5).  Taking the
    // bias out first keeps the mantissa rebuild to one shift and one
    // subtract; the shift is a logical one, which is still correct for a
    // negative exponent because the arithmetic is modulo 2^32.
    const __m256 m = _mm256_castsi256_ps(
        _mm256_sub_epi32(ix, _mm256_slli_epi32(ei, 23)));
    __m256 e = _mm256_cvtepi32_ps(ei);
    if constexpr (!Fast) {
        e = _mm256_sub_ps(e, _mm256_and_ps(tiny, _mm256_set1_ps(64.0f)));
    }

    const __m256 u = _mm256_sub_ps(m, _mm256_set1_ps(1.0f));
    __m256 p = _mm256_set1_ps(-4.413553457e-2f * kScale);
    p = _mm256_fmadd_ps(p, u, _mm256_set1_ps(1.032194468e-1f * kScale));
    p = _mm256_fmadd_ps(p, u, _mm256_set1_ps(-1.310681637e-1f * kScale));
    p = _mm256_fmadd_ps(p, u, _mm256_set1_ps(1.448485294e-1f * kScale));
    p = _mm256_fmadd_ps(p, u, _mm256_set1_ps(-1.665304757e-1f * kScale));
    p = _mm256_fmadd_ps(p, u, _mm256_set1_ps(1.999078531e-1f * kScale));
    p = _mm256_fmadd_ps(p, u, _mm256_set1_ps(-2.499990939e-1f * kScale));
    p = _mm256_fmadd_ps(p, u, _mm256_set1_ps(3.333346255e-1f * kScale));
    p = _mm256_fmadd_ps(p, u, _mm256_set1_ps(-5.000000213e-1f * kScale));
    p = _mm256_fmadd_ps(p, u, _mm256_set1_ps(9.999999972e-1f * kScale));

    __m256 r;
    if constexpr (Base == LogBase::Two) {
        r = _mm256_add_ps(e, _mm256_mul_ps(u, p));
    } else {
        // One FMA is enough here: the exponent term's relative error is
        // |c - c_float| / c whatever the exponent, unlike in exp where the
        // reduced argument feeds straight into the result.
        constexpr float kHi = Base == LogBase::Ten ? 0.30102999566398119521f
                                                   : 0.693147182464599609375f;
        r = _mm256_fmadd_ps(e, _mm256_set1_ps(kHi), _mm256_mul_ps(u, p));
    }

    if constexpr (!Fast) {
        // log(0) is -inf, log(+inf) is +inf, and negative or NaN inputs give
        // NaN.  max(x, 0) returns 0 for a NaN first operand, so one compare
        // covers both the negative and the unordered cases.
        const __m256 zero = _mm256_setzero_ps();
        const __m256 bad = _mm256_cmp_ps(_mm256_max_ps(x, zero), x, _CMP_NEQ_UQ);
        r = _mm256_blendv_ps(r, _mm256_set1_ps(-INFINITY),
                             _mm256_cmp_ps(x, zero, _CMP_EQ_OQ));
        r = _mm256_blendv_ps(r, x,
                             _mm256_cmp_ps(x, _mm256_set1_ps(3.4028235e38f), _CMP_GT_OQ));
        r = _mm256_blendv_ps(r, _mm256_set1_ps(NAN), bad);
    }
    return r;
}

__attribute__((target("avx2,fma"), always_inline))
inline __m256 v_log_f32(__m256 x) {
    return v_log_impl<LogBase::E, false>(x);
}

// Range-restricted variants for callers that have already proved every lane
// is a positive normal float.
__attribute__((target("avx2,fma"), always_inline))
inline __m256 v_log_f32_fast(__m256 x) {
    return v_log_impl<LogBase::E, true>(x);
}

__attribute__((target("avx2,fma"), always_inline))
inline __m256 v_log2_f32(__m256 x) {
    return v_log_impl<LogBase::Two, false>(x);
}

__attribute__((target("avx2,fma"), always_inline))
inline __m256 v_log2_f32_fast(__m256 x) {
    return v_log_impl<LogBase::Two, true>(x);
}

__attribute__((target("avx2,fma"), always_inline))
inline __m256 v_log10_f32(__m256 x) {
    return v_log_impl<LogBase::Ten, false>(x);
}

__attribute__((target("avx2,fma"), always_inline))
inline __m256 v_log10_f32_fast(__m256 x) {
    return v_log_impl<LogBase::Ten, true>(x);
}

// One pass over a chunk for any of the three bases: a block of 32 whose lanes
// are all positive normal floats takes the short chain, and anything else --
// zero, negatives, subnormals, inf, NaN -- runs the guarded version for that
// block only.
template <LogBase Base>
__attribute__((target("avx2,fma"), always_inline))
inline void log_range_loop(const float* s, float* d, int64_t n, int64_t& i) {
    const __m256 min_normal = _mm256_set1_ps(1.1754944e-38f);
    const __m256 inf = _mm256_set1_ps(INFINITY);
    for (; i + 32 <= n; i += 32) {
        __m256 x0 = _mm256_loadu_ps(s + i);
        __m256 x1 = _mm256_loadu_ps(s + i + 8);
        __m256 x2 = _mm256_loadu_ps(s + i + 16);
        __m256 x3 = _mm256_loadu_ps(s + i + 24);
        // Ordered predicates, so a NaN lane fails the test.
        __m256 good = _mm256_and_ps(
            _mm256_and_ps(_mm256_cmp_ps(x0, min_normal, _CMP_GE_OQ),
                          _mm256_cmp_ps(x0, inf, _CMP_LT_OQ)),
            _mm256_and_ps(_mm256_cmp_ps(x1, min_normal, _CMP_GE_OQ),
                          _mm256_cmp_ps(x1, inf, _CMP_LT_OQ)));
        good = _mm256_and_ps(good, _mm256_and_ps(
            _mm256_and_ps(_mm256_cmp_ps(x2, min_normal, _CMP_GE_OQ),
                          _mm256_cmp_ps(x2, inf, _CMP_LT_OQ)),
            _mm256_and_ps(_mm256_cmp_ps(x3, min_normal, _CMP_GE_OQ),
                          _mm256_cmp_ps(x3, inf, _CMP_LT_OQ))));
        if (_mm256_movemask_ps(good) == 0xff) {
            _mm256_storeu_ps(d + i, v_log_impl<Base, true>(x0));
            _mm256_storeu_ps(d + i + 8, v_log_impl<Base, true>(x1));
            _mm256_storeu_ps(d + i + 16, v_log_impl<Base, true>(x2));
            _mm256_storeu_ps(d + i + 24, v_log_impl<Base, true>(x3));
        } else {
            const __m256 zero = _mm256_setzero_ps();
            const __m256 nan0 = _mm256_cmp_ps(x0, zero, _CMP_NGE_UQ);
            const __m256 nan1 = _mm256_cmp_ps(x1, zero, _CMP_NGE_UQ);
            const __m256 nan2 = _mm256_cmp_ps(x2, zero, _CMP_NGE_UQ);
            const __m256 nan3 = _mm256_cmp_ps(x3, zero, _CMP_NGE_UQ);
            const __m256 qnan = _mm256_set1_ps(std::numeric_limits<float>::quiet_NaN());
            const __m256 all_nan = _mm256_and_ps(_mm256_and_ps(nan0, nan1),
                                                 _mm256_and_ps(nan2, nan3));
            if (_mm256_movemask_ps(all_nan) == 0xff) {
                _mm256_storeu_ps(d + i, qnan);
                _mm256_storeu_ps(d + i + 8, qnan);
                _mm256_storeu_ps(d + i + 16, qnan);
                _mm256_storeu_ps(d + i + 24, qnan);
            } else {
                const __m256 ok0 = _mm256_or_ps(nan0, _mm256_and_ps(
                    _mm256_cmp_ps(x0, min_normal, _CMP_GE_OQ), _mm256_cmp_ps(x0, inf, _CMP_LT_OQ)));
                const __m256 ok1 = _mm256_or_ps(nan1, _mm256_and_ps(
                    _mm256_cmp_ps(x1, min_normal, _CMP_GE_OQ), _mm256_cmp_ps(x1, inf, _CMP_LT_OQ)));
                const __m256 ok2 = _mm256_or_ps(nan2, _mm256_and_ps(
                    _mm256_cmp_ps(x2, min_normal, _CMP_GE_OQ), _mm256_cmp_ps(x2, inf, _CMP_LT_OQ)));
                const __m256 ok3 = _mm256_or_ps(nan3, _mm256_and_ps(
                    _mm256_cmp_ps(x3, min_normal, _CMP_GE_OQ), _mm256_cmp_ps(x3, inf, _CMP_LT_OQ)));
                if (_mm256_movemask_ps(_mm256_and_ps(_mm256_and_ps(ok0, ok1),
                                                     _mm256_and_ps(ok2, ok3))) == 0xff) {
                    const __m256 one = _mm256_set1_ps(1.0f);
                    _mm256_storeu_ps(d + i,      _mm256_blendv_ps(v_log_impl<Base, true>(_mm256_blendv_ps(x0, one, nan0)), qnan, nan0));
                    _mm256_storeu_ps(d + i + 8,  _mm256_blendv_ps(v_log_impl<Base, true>(_mm256_blendv_ps(x1, one, nan1)), qnan, nan1));
                    _mm256_storeu_ps(d + i + 16, _mm256_blendv_ps(v_log_impl<Base, true>(_mm256_blendv_ps(x2, one, nan2)), qnan, nan2));
                    _mm256_storeu_ps(d + i + 24, _mm256_blendv_ps(v_log_impl<Base, true>(_mm256_blendv_ps(x3, one, nan3)), qnan, nan3));
                } else {
                    _mm256_storeu_ps(d + i, v_log_impl<Base, false>(x0));
                    _mm256_storeu_ps(d + i + 8, v_log_impl<Base, false>(x1));
                    _mm256_storeu_ps(d + i + 16, v_log_impl<Base, false>(x2));
                    _mm256_storeu_ps(d + i + 24, v_log_impl<Base, false>(x3));
                }
            }
        }
    }
    for (; i + 8 <= n; i += 8) {
        _mm256_storeu_ps(d + i, v_log_impl<Base, false>(_mm256_loadu_ps(s + i)));
    }
}

// v_rcp_nr_ps, v_exp_f32_fast, v_exp_f32, v_erf_f32, and v_tanh_f32 live in
// cpu/VecUnaryPrimitives.h so unary and activation backward sweeps share them.

// Clamp huge positive inputs (e.g. 9.35e7) before calling v_exp_f32 so
// float32 range reduction cannot lose precision and produce a negative
// polynomial value (-> -inf). Second operand wins on NaN.
__attribute__((target("avx2,fma"), always_inline))
static inline __m256 v_exp_f32_clamped(__m256 x) {
    return v_exp_f32(_mm256_min_ps(_mm256_set1_ps(89.0f), x));
}

// erfc on float lanes.  The tail form erfc(x) = Q(t) * t * exp(-x*x) with
// t = 1/(1 + p|x|) is evaluated directly, so the answer never comes out of
// subtracting two numbers near one and keeps its relative accuracy all the
// way down to the underflow bound.  Q is a ten-term fit holding 7e-9
// relative over t in [0.2, 1]; its value at t = 0 is the leading
// coefficient, so inputs past the fitted range decay towards zero instead of
// blowing up, and the exp factor has underflowed by then anyway.
template <bool Fast>
__attribute__((target("avx2,fma"), always_inline))
inline __m256 v_erfc_f32_impl(__m256 x) {
    const __m256 sign_bit = _mm256_set1_ps(-0.0f);
    const __m256 one = _mm256_set1_ps(1.0f);
    const __m256 abs_x = _mm256_andnot_ps(sign_bit, x);
    const __m256 den = _mm256_fmadd_ps(_mm256_set1_ps(0.3275911f), abs_x, one);
    const __m256 t = Fast ? v_rcp_nr_ps(den) : _mm256_div_ps(one, den);
    __m256 q = _mm256_set1_ps(1.7310578515e-2f);
    q = _mm256_fmadd_ps(q, t, _mm256_set1_ps(-4.6872685983e-2f));
    q = _mm256_fmadd_ps(q, t, _mm256_set1_ps(-4.4495100226e-2f));
    q = _mm256_fmadd_ps(q, t, _mm256_set1_ps(2.1182032722e-1f));
    q = _mm256_fmadd_ps(q, t, _mm256_set1_ps(-1.5454427326e-1f));
    q = _mm256_fmadd_ps(q, t, _mm256_set1_ps(2.3693767973e-1f));
    q = _mm256_fmadd_ps(q, t, _mm256_set1_ps(6.6187245797e-2f));
    q = _mm256_fmadd_ps(q, t, _mm256_set1_ps(1.7168252403e-1f));
    q = _mm256_fmadd_ps(q, t, _mm256_set1_ps(1.7206103609e-1f));
    q = _mm256_fmadd_ps(q, t, _mm256_set1_ps(1.8510092770e-1f));
    q = _mm256_fmadd_ps(q, t, _mm256_set1_ps(1.8481174722e-1f));
    const __m256 sq = _mm256_mul_ps(x, x);
    // The square rounds, and that rounding is multiplied by the square
    // itself inside the exponent -- at |x| = 10 it is already 7e-6 relative.
    // Carrying the lost bit out and folding it back as a first-order factor
    // puts the argument back on the exact square.
    const __m256 sq_err = _mm256_fnmadd_ps(x, x, sq);
    const __m256 arg = _mm256_xor_ps(sign_bit, sq);
    __m256 decay;
    if constexpr (Fast) {
        decay = v_exp_f32_fast(arg);
    } else {
        decay = v_exp_f32_clamped(arg);
    }
    decay = _mm256_fmadd_ps(decay, sq_err, decay);
    const __m256 tail = _mm256_mul_ps(_mm256_mul_ps(q, t), decay);
    // erfc(-x) = 2 - erfc(x).  The subtraction is safe because the tail is at
    // most one, so two minus it never cancels.
    const __m256 neg = _mm256_cmp_ps(x, _mm256_setzero_ps(), _CMP_LT_OQ);
    return _mm256_blendv_ps(tail, _mm256_sub_ps(_mm256_set1_ps(2.0f), tail), neg);
}

__attribute__((target("avx2,fma"), always_inline))
inline __m256 v_erfc_f32(__m256 x) {
    return v_erfc_f32_impl<false>(x);
}

__attribute__((target("avx2,fma"), always_inline))
inline __m256 v_erfc_f32_fast(__m256 x) {
    return v_erfc_f32_impl<true>(x);
}

// asin and acos on float lanes.  One polynomial serves both the direct and
// the half-angle branch: with y = x^2 for |x| <= 0.5 and y = (1-|x|)/2
// beyond, asin(|x|) is either x + x*y*P(y) or pi/2 - 2*sqrt(y)*(1 + y*P(y)).
// The square root's NaN on a negative argument is also what reports the
// domain error for |x| > 1, so no separate range check is needed.
__attribute__((target("avx2,fma"), always_inline))
inline __m256 v_asin_f32(__m256 x) {
    const __m256 sign_bit = _mm256_set1_ps(-0.0f);
    const __m256 one = _mm256_set1_ps(1.0f);
    const __m256 ax = _mm256_andnot_ps(sign_bit, x);
    const __m256 small = _mm256_cmp_ps(ax, _mm256_set1_ps(0.5f), _CMP_LE_OQ);
    const __m256 y = _mm256_blendv_ps(
        _mm256_mul_ps(_mm256_sub_ps(one, ax), _mm256_set1_ps(0.5f)),
        _mm256_mul_ps(ax, ax), small);
    const __m256 y2 = _mm256_mul_ps(y, y);
    __m256 pe = _mm256_fmadd_ps(_mm256_set1_ps(7.0976971196e-4f), y2, _mm256_set1_ps(2.1733134550e-2f));
    pe = _mm256_fmadd_ps(pe, y2, _mm256_set1_ps(4.4639437168e-2f));
    pe = _mm256_fmadd_ps(pe, y2, _mm256_set1_ps(1.6666666565e-1f));
    __m256 po = _mm256_fmadd_ps(_mm256_set1_ps(3.4078566240e-2f), y2, _mm256_set1_ps(2.1211881877e-2f));
    po = _mm256_fmadd_ps(po, y2, _mm256_set1_ps(3.0443983482e-2f));
    po = _mm256_fmadd_ps(po, y2, _mm256_set1_ps(7.5000096023e-2f));
    const __m256 p = _mm256_fmadd_ps(po, y, pe);
    const __m256 direct = _mm256_fmadd_ps(_mm256_mul_ps(ax, y), p, ax);
    const __m256 t = _mm256_sqrt_ps(y);
    const __m256 wide = _mm256_fnmadd_ps(
        _mm256_add_ps(t, t),
        _mm256_fmadd_ps(y, p, one),
        _mm256_set1_ps(1.57079632679489661923f));
    return _mm256_or_ps(_mm256_and_ps(sign_bit, x),
                        _mm256_blendv_ps(wide, direct, small));
}

__attribute__((target("avx2,fma"), always_inline))
inline __m256 v_acos_f32(__m256 x) {
    const __m256 sign_bit = _mm256_set1_ps(-0.0f);
    const __m256 one = _mm256_set1_ps(1.0f);
    const __m256 half = _mm256_set1_ps(0.5f);
    const __m256 ax = _mm256_andnot_ps(sign_bit, x);
    // Inside |x| <= 0.5 the answer is the complement of the direct branch;
    // outside it is 2*asin(sqrt((1-|x|)/2)), reflected for negative inputs.
    const __m256 mid = _mm256_cmp_ps(ax, half, _CMP_LE_OQ);
    const __m256 y = _mm256_blendv_ps(
        _mm256_mul_ps(_mm256_sub_ps(one, ax), half),
        _mm256_mul_ps(ax, ax), mid);
    const __m256 y2 = _mm256_mul_ps(y, y);
    __m256 pe = _mm256_fmadd_ps(_mm256_set1_ps(7.0976971196e-4f), y2, _mm256_set1_ps(2.1733134550e-2f));
    pe = _mm256_fmadd_ps(pe, y2, _mm256_set1_ps(4.4639437168e-2f));
    pe = _mm256_fmadd_ps(pe, y2, _mm256_set1_ps(1.6666666565e-1f));
    __m256 po = _mm256_fmadd_ps(_mm256_set1_ps(3.4078566240e-2f), y2, _mm256_set1_ps(2.1211881877e-2f));
    po = _mm256_fmadd_ps(po, y2, _mm256_set1_ps(3.0443983482e-2f));
    po = _mm256_fmadd_ps(po, y2, _mm256_set1_ps(7.5000096023e-2f));
    const __m256 p = _mm256_fmadd_ps(po, y, pe);
    const __m256 direct = _mm256_fmadd_ps(_mm256_mul_ps(ax, y), p, ax);
    const __m256 t = _mm256_sqrt_ps(y);
    const __m256 tail =
        _mm256_mul_ps(_mm256_add_ps(t, t), _mm256_fmadd_ps(y, p, one));
    // The polynomial was evaluated on |x|, so the complement branch needs the
    // sign put back before it can be subtracted from pi/2.
    const __m256 signed_direct =
        _mm256_or_ps(_mm256_and_ps(sign_bit, x), direct);
    __m256 r = _mm256_sub_ps(_mm256_set1_ps(1.57079632679489661923f), signed_direct);
    r = _mm256_blendv_ps(r, tail, _mm256_cmp_ps(x, half, _CMP_GT_OQ));
    r = _mm256_blendv_ps(
        r, _mm256_sub_ps(_mm256_set1_ps(3.14159265358979323846f), tail),
        _mm256_cmp_ps(x, _mm256_set1_ps(-0.5f), _CMP_LT_OQ));
    return r;
}

// Single-reciprocal 3-region atan on 8 float lanes (<= 2 ulp over all finite/+-Inf/NaN):
//   |x| <= tan(pi/8):              w = |x|,               off = 0
//   tan(pi/8) < |x| <= tan(3pi/8): w = (|x|-1)/(|x|+1),   off = pi/4
//   |x| > tan(3pi/8):              w = -1/|x|,            off = pi/2
__attribute__((target("avx2,fma"), always_inline))
inline __m256 v_atan_f32(__m256 x) {
    const __m256 sign_bit = _mm256_set1_ps(-0.0f);
    const __m256 one = _mm256_set1_ps(1.0f);
    const __m256 t8 = _mm256_set1_ps(0.41421356237309504880f);
    const __m256 t38 = _mm256_set1_ps(2.41421356237309504880f);
    const __m256 huge = _mm256_set1_ps(1.0e37f);
    const __m256 ax = _mm256_andnot_ps(sign_bit, x);
    const __m256 mid = _mm256_cmp_ps(ax, t8, _CMP_GT_OQ);
    const __m256 hi = _mm256_cmp_ps(ax, t38, _CMP_GT_OQ);
    const __m256 num = _mm256_blendv_ps(_mm256_sub_ps(ax, one), _mm256_set1_ps(-1.0f), hi);
    const __m256 den = _mm256_blendv_ps(_mm256_add_ps(ax, one), ax, hi);
    const __m256 den_safe = _mm256_min_ps(huge, _mm256_max_ps(one, den));
    const __m256 inv_den = _mm256_and_ps(
        _mm256_cmp_ps(den, huge, _CMP_LT_OQ), v_rcp_nr_ps(den_safe));
    const __m256 w = _mm256_blendv_ps(ax, _mm256_mul_ps(num, inv_den), mid);
    const __m256 y = _mm256_mul_ps(w, w);
    const __m256 y2 = _mm256_mul_ps(y, y);
    __m256 pe = _mm256_fmadd_ps(_mm256_set1_ps(-4.041361064e-02f), y2, _mm256_set1_ps(-9.028662741e-02f));
    pe = _mm256_fmadd_ps(pe, y2, _mm256_set1_ps(-1.428561062e-01f));
    pe = _mm256_fmadd_ps(pe, y2, _mm256_set1_ps(-3.333333433e-01f));
    __m256 po = _mm256_fmadd_ps(_mm256_set1_ps(7.134078443e-02f), y2, _mm256_set1_ps(1.110745519e-01f));
    po = _mm256_fmadd_ps(po, y2, _mm256_set1_ps(1.999999881e-01f));
    const __m256 p = _mm256_fmadd_ps(po, y, pe);
    const __m256 a = _mm256_fmadd_ps(_mm256_mul_ps(w, y), p, w);
    const __m256 off = _mm256_blendv_ps(
        _mm256_and_ps(mid, _mm256_set1_ps(0.78539816339744830962f)),
        _mm256_set1_ps(1.57079632679489661923f), hi);
    return _mm256_or_ps(_mm256_and_ps(sign_bit, x), _mm256_add_ps(a, off));
}

// Fast 256-bit sin/cos for |x| <= 117 via 3-term Cody-Waite + degree-9/8 minimax.
template <bool IsCos>
__attribute__((target("avx2,fma"), always_inline))
inline __m256 v_sincos_f32_fast(__m256 x) {
    const __m256 sign_bit = _mm256_set1_ps(-0.0f);
    const __m256 inv_pio2 = _mm256_set1_ps(0.63661977236758134308f);
    const __m256 pio2_1 = _mm256_set1_ps(1.5707963705062866211f);
    const __m256 pio2_2 = _mm256_set1_ps(-4.37113900018624283e-8f);
    const __m256 pio2_3 = _mm256_set1_ps(-3.8981718325193755e-15f);
    __m256i q = _mm256_cvtps_epi32(_mm256_mul_ps(x, inv_pio2));
    const __m256 qf = _mm256_cvtepi32_ps(q);
    __m256 r = _mm256_fnmadd_ps(qf, pio2_1, x);
    r = _mm256_fnmadd_ps(qf, pio2_2, r);
    r = _mm256_fnmadd_ps(qf, pio2_3, r);
    const __m256 r2 = _mm256_mul_ps(r, r);
    __m256 s = _mm256_set1_ps(2.7525562e-6f);
    s = _mm256_fmadd_ps(s, r2, _mm256_set1_ps(-1.9840874e-4f));
    s = _mm256_fmadd_ps(s, r2, _mm256_set1_ps(8.3333310e-3f));
    s = _mm256_fmadd_ps(s, r2, _mm256_set1_ps(-1.6666667e-1f));
    s = _mm256_fmadd_ps(_mm256_mul_ps(s, r2), r, r);
    __m256 c = _mm256_set1_ps(2.4760495e-5f);
    c = _mm256_fmadd_ps(c, r2, _mm256_set1_ps(-1.3888397e-3f));
    c = _mm256_fmadd_ps(c, r2, _mm256_set1_ps(4.1666642e-2f));
    c = _mm256_fmadd_ps(c, r2, _mm256_set1_ps(-0.5f));
    c = _mm256_fmadd_ps(c, r2, _mm256_set1_ps(1.0f));
    if constexpr (IsCos) {
        q = _mm256_add_epi32(q, _mm256_set1_epi32(1));
    }
    const __m256 use_cos = _mm256_castsi256_ps(
        _mm256_cmpeq_epi32(_mm256_and_si256(q, _mm256_set1_epi32(1)),
                           _mm256_set1_epi32(1)));
    const __m256 flip_sign = _mm256_and_ps(
        _mm256_castsi256_ps(_mm256_slli_epi32(q, 30)), sign_bit);
    return _mm256_xor_ps(_mm256_blendv_ps(s, c, use_cos), flip_sign);
}

// Mike Giles's float32 erfinv piecewise polynomials (< 2.6e-7 max_rel over (-1, 1)),
// evaluated via 2-chain even-odd split to halve FMA dependency depth.
__attribute__((target("avx2,fma"), always_inline))
inline __m256 v_erfinv_poly_lt5(__m256 x, __m256 w) {
    const __m256 t = _mm256_sub_ps(w, _mm256_set1_ps(2.5f));
    const __m256 t2 = _mm256_mul_ps(t, t);
    __m256 pe = _mm256_fmadd_ps(_mm256_set1_ps(2.81022636e-08f), t2, _mm256_set1_ps(-3.52338770e-06f));
    pe = _mm256_fmadd_ps(pe, t2, _mm256_set1_ps(0.00021858087f));
    pe = _mm256_fmadd_ps(pe, t2, _mm256_set1_ps(-0.00417768164f));
    pe = _mm256_fmadd_ps(pe, t2, _mm256_set1_ps(1.50140941f));
    __m256 po = _mm256_fmadd_ps(_mm256_set1_ps(3.43273939e-07f), t2, _mm256_set1_ps(-4.39150654e-06f));
    po = _mm256_fmadd_ps(po, t2, _mm256_set1_ps(-0.00125372503f));
    po = _mm256_fmadd_ps(po, t2, _mm256_set1_ps(0.246640727f));
    return _mm256_mul_ps(_mm256_fmadd_ps(po, t, pe), x);
}

__attribute__((target("avx2,fma"), always_inline))
inline __m256 v_erfinv_poly_ge5(__m256 x, __m256 w) {
    const __m256 t = _mm256_sub_ps(_mm256_sqrt_ps(_mm256_max_ps(w, _mm256_setzero_ps())),
                                   _mm256_set1_ps(3.0f));
    const __m256 t2 = _mm256_mul_ps(t, t);
    __m256 pe = _mm256_fmadd_ps(_mm256_set1_ps(-0.000200214257f), t2, _mm256_set1_ps(0.00134934322f));
    pe = _mm256_fmadd_ps(pe, t2, _mm256_set1_ps(0.00573950773f));
    pe = _mm256_fmadd_ps(pe, t2, _mm256_set1_ps(0.00943887047f));
    pe = _mm256_fmadd_ps(pe, t2, _mm256_set1_ps(2.83297682f));
    __m256 po = _mm256_fmadd_ps(_mm256_set1_ps(0.000100950558f), t2, _mm256_set1_ps(-0.00367342844f));
    po = _mm256_fmadd_ps(po, t2, _mm256_set1_ps(-0.00762246130f));
    po = _mm256_fmadd_ps(po, t2, _mm256_set1_ps(1.00167406f));
    return _mm256_mul_ps(_mm256_fmadd_ps(po, t, pe), x);
}

// Tangent's minimax polynomial on an argument already reduced into [-pi/4, pi/4]
// (degree-6 odd fit, <= 1 ulp).
__attribute__((target("avx2,fma"), always_inline))
inline __m256 v_tan_poly_f32(__m256 r) {
    const __m256 y = _mm256_mul_ps(r, r);
    __m256 p = _mm256_set1_ps(3.863042453e-03f);
    p = _mm256_fmadd_ps(p, y, _mm256_set1_ps(1.148713054e-03f));
    p = _mm256_fmadd_ps(p, y, _mm256_set1_ps(9.987365454e-03f));
    p = _mm256_fmadd_ps(p, y, _mm256_set1_ps(2.161313407e-02f));
    p = _mm256_fmadd_ps(p, y, _mm256_set1_ps(5.399560556e-02f));
    p = _mm256_fmadd_ps(p, y, _mm256_set1_ps(1.333322525e-01f));
    p = _mm256_fmadd_ps(p, y, _mm256_set1_ps(3.333333433e-01f));
    return _mm256_fmadd_ps(_mm256_mul_ps(r, y), p, r);
}

// Pure float32 3-term FMA Cody-Waite tan for |x| <= 200 (<= 3 ulp even near poles).
__attribute__((target("avx2,fma"), always_inline))
inline __m256 v_tan_cw_f32(__m256 x) {
    const __m256 sign_bit = _mm256_set1_ps(-0.0f);
    const __m256 inv_pio2 = _mm256_set1_ps(0.63661977236758134308f);
    const __m256 p1 = _mm256_set1_ps(1.5707963705062866211f);
    const __m256 p2 = _mm256_set1_ps(-4.3711388286737928865e-8f);
    const __m256 p3 = _mm256_set1_ps(-1.7151245100180909641e-15f);
    const __m256i ki = _mm256_cvtps_epi32(_mm256_mul_ps(x, inv_pio2));
    const __m256 kf = _mm256_cvtepi32_ps(ki);
    __m256 r = _mm256_fnmadd_ps(kf, p1, x);
    r = _mm256_fnmadd_ps(kf, p2, r);
    r = _mm256_fnmadd_ps(kf, p3, r);
    const __m256 t = v_tan_poly_f32(r);
    const __m256i odd = _mm256_cmpeq_epi32(
        _mm256_and_si256(ki, _mm256_set1_epi32(1)), _mm256_set1_epi32(1));
    return _mm256_blendv_ps(
        t, _mm256_xor_ps(v_rcp_nr_ps(t), sign_bit), _mm256_castsi256_ps(odd));
}

// Branchless Eigen [13/6] rational tanh on float lanes (~19 insns, <= 4 ulp,
// preserves +-0.0, subnormals, +-inf -> +-1.0, and NaN).
__attribute__((target("avx2,fma"), always_inline))
inline __m256 v_tanh_f32_rat(__m256 x) {
    const __m256 sign_bit = _mm256_set1_ps(-0.0f);
    const __m256 one = _mm256_set1_ps(1.0f);
    const __m256 lim = _mm256_set1_ps(7.90531110763549805f);
    const __m256 ax = _mm256_andnot_ps(sign_bit, x);
    const __m256 xc = _mm256_min_ps(lim, ax);
    const __m256 y = _mm256_mul_ps(xc, xc);
    __m256 p = _mm256_set1_ps(-5.641676159e-14f);
    p = _mm256_fmadd_ps(p, y, _mm256_set1_ps(4.087417210e-11f));
    p = _mm256_fmadd_ps(p, y, _mm256_set1_ps(-1.758378865e-08f));
    p = _mm256_fmadd_ps(p, y, _mm256_set1_ps(1.046749912e-05f));
    p = _mm256_fmadd_ps(p, y, _mm256_set1_ps(3.036098322e-03f));
    p = _mm256_fmadd_ps(p, y, _mm256_set1_ps(1.302255392e-01f));
    p = _mm256_fmadd_ps(p, y, one);
    __m256 q = _mm256_set1_ps(2.448660962e-04f);
    q = _mm256_fmadd_ps(q, y, _mm256_set1_ps(2.422276326e-02f));
    q = _mm256_fmadd_ps(q, y, _mm256_set1_ps(4.635583758e-01f));
    q = _mm256_fmadd_ps(q, y, one);
    __m256 r = _mm256_min_ps(one, _mm256_mul_ps(_mm256_mul_ps(xc, p), v_rcp_nr_ps(q)));
    r = _mm256_blendv_ps(r, one, _mm256_cmp_ps(ax, lim, _CMP_GE_OQ));
    return _mm256_or_ps(r, _mm256_and_ps(x, sign_bit));
}

// Branchless all-positive [11/10] rational erf on float lanes (5 FMAs P || 5 FMAs Q,
// <= 3.3 ulp across entire real line, exact +-0.0, +-inf -> +-1.0, odd, NaN-safe).
__attribute__((target("avx2,fma"), always_inline))
inline __m256 v_erf_f32_rat(__m256 x) {
    const __m256 sign_bit = _mm256_set1_ps(-0.0f);
    const __m256 one = _mm256_set1_ps(1.0f);
    const __m256 lim = _mm256_set1_ps(3.92f);
    const __m256 ax = _mm256_andnot_ps(sign_bit, x);
    const __m256 xc = _mm256_min_ps(lim, ax);
    const __m256 y = _mm256_mul_ps(xc, xc);
    __m256 p = _mm256_set1_ps(2.094156798e-06f);
    p = _mm256_fmadd_ps(p, y, _mm256_set1_ps(2.872398763e-04f));
    p = _mm256_fmadd_ps(p, y, _mm256_set1_ps(3.737382591e-03f));
    p = _mm256_fmadd_ps(p, y, _mm256_set1_ps(5.266708136e-02f));
    p = _mm256_fmadd_ps(p, y, _mm256_set1_ps(1.892672181e-01f));
    p = _mm256_fmadd_ps(p, y, _mm256_set1_ps(1.128379226e+00f));
    __m256 q = _mm256_set1_ps(3.868323984e-05f);
    q = _mm256_fmadd_ps(q, y, _mm256_set1_ps(1.161486725e-03f));
    q = _mm256_fmadd_ps(q, y, _mm256_set1_ps(1.490894333e-02f));
    q = _mm256_fmadd_ps(q, y, _mm256_set1_ps(1.136996001e-01f));
    q = _mm256_fmadd_ps(q, y, _mm256_set1_ps(5.010669231e-01f));
    q = _mm256_fmadd_ps(q, y, one);
    __m256 r = _mm256_min_ps(one, _mm256_mul_ps(_mm256_mul_ps(xc, p), v_rcp_nr_ps(q)));
    r = _mm256_blendv_ps(r, one, _mm256_cmp_ps(ax, lim, _CMP_GE_OQ));
    return _mm256_or_ps(r, _mm256_and_ps(x, sign_bit));
}

// Range-restricted 256-bit exp2 for |x| <= 126 (degree-6 Horner, <= 1 ulp).
__attribute__((target("avx2,fma"), always_inline))
inline __m256 v_exp2_f32_fast(__m256 x) {
    const __m256 k = _mm256_round_ps(x, _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC);
    const __m256i ki = _mm256_cvtps_epi32(k);
    const __m256 r = _mm256_sub_ps(x, k);
    __m256 p = _mm256_set1_ps(1.546973217e-04f);
    p = _mm256_fmadd_ps(p, r, _mm256_set1_ps(1.340043265e-03f));
    p = _mm256_fmadd_ps(p, r, _mm256_set1_ps(9.618025273e-03f));
    p = _mm256_fmadd_ps(p, r, _mm256_set1_ps(5.550327152e-02f));
    p = _mm256_fmadd_ps(p, r, _mm256_set1_ps(2.402265072e-01f));
    p = _mm256_fmadd_ps(p, r, _mm256_set1_ps(6.931471825e-01f));
    p = _mm256_fmadd_ps(p, r, _mm256_set1_ps(1.0f));
    const __m256 s = _mm256_castsi256_ps(
        _mm256_slli_epi32(_mm256_add_epi32(ki, _mm256_set1_epi32(127)), 23));
    return _mm256_mul_ps(p, s);
}

// tan on float lanes.  The reduction runs in double, the polynomial in
// float.
//
// A float reduction cannot hold this: x * 2/pi rounds to 24 bits, which at
// |x| = 1e6 is already 0.03 -- enough to round to the wrong multiple of pi/2
// for about one lane in thirty -- and even with that repaired, the reduced
// argument carries an absolute error of k * (pi/2 - pio2_hi) * 2^-24, which
// the tangent's derivative turns into a relative error near a pole that is
// far above what the function should return.  Eight lanes become two double
// vectors, the reduction lands exact to well under a float ulp, and the
// result converts back before the polynomial.
__attribute__((target("avx2,fma"), always_inline))
inline __m256 v_tan_f32(__m256 x) {
    const __m256 sign_bit = _mm256_set1_ps(-0.0f);
    const __m256d two_over_pi = _mm256_set1_pd(0.63661977236758134308);
    const __m256d pio2_hi = _mm256_set1_pd(1.5707963267948966);
    const __m256d pio2_lo = _mm256_set1_pd(6.123233995736766e-17);
    const __m256d x0 = _mm256_cvtps_pd(_mm256_castps256_ps128(x));
    const __m256d x1 = _mm256_cvtps_pd(_mm256_extractf128_ps(x, 1));
    const __m256d k0 = _mm256_round_pd(
        _mm256_mul_pd(x0, two_over_pi), _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC);
    const __m256d k1 = _mm256_round_pd(
        _mm256_mul_pd(x1, two_over_pi), _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC);
    __m256d d0 = _mm256_fnmadd_pd(k0, pio2_hi, x0);
    __m256d d1 = _mm256_fnmadd_pd(k1, pio2_hi, x1);
    d0 = _mm256_fnmadd_pd(k0, pio2_lo, d0);
    d1 = _mm256_fnmadd_pd(k1, pio2_lo, d1);
    const __m256 r = _mm256_set_m128(_mm256_cvtpd_ps(d1), _mm256_cvtpd_ps(d0));
    const __m256i ki = _mm256_set_m128i(_mm256_cvtpd_epi32(k1), _mm256_cvtpd_epi32(k0));
    const __m256 t = v_tan_poly_f32(r);
    // An odd multiple of pi/2 in the reduction means the answer is -1/t.
    const __m256i odd = _mm256_cmpeq_epi32(
        _mm256_and_si256(ki, _mm256_set1_epi32(1)), _mm256_set1_epi32(1));
    return _mm256_blendv_ps(
        t, _mm256_xor_ps(v_rcp_nr_ps(t), sign_bit), _mm256_castsi256_ps(odd));
}
// elu takes its three coefficients as arguments instead of reading prm itself.
// The chunk loops below broadcast the parameters once per chunk; deriving them
// inside the vector loop means a double load, a narrowing convert and a
// broadcast per vector, and each of the three also needs a store plus a reload
// around the SLEEF call.  That bookkeeping costs more than the expm1
// polynomial it feeds.  apply_f32 keeps the one-vector form.
__attribute__((target("avx2,fma"), always_inline))
inline __m256 v_elu_f32(__m256 negcoef, __m256 poscoef, __m256 negipt, __m256 x) {
    const __m256 zero = _mm256_setzero_ps();
    __m256 scaled = _mm256_mul_ps(x, negipt);
    __m256 neg = _mm256_mul_ps(tensorplay::tpsleef::expm1(scaled), negcoef);
    __m256 pos = _mm256_mul_ps(x, poscoef);
    return _mm256_blendv_ps(neg, pos, _mm256_cmp_ps(x, zero, _CMP_GE_OQ));
}

// softplus takes beta and threshold pre-broadcast for the same reason as
// v_elu_f32.  The divide stays in the input's own width, which is also what
// scalar_apply does, so a chunk and its scalar tail agree bit for bit.
__attribute__((target("avx2,fma"), always_inline))
inline __m256 v_softplus_f32(__m256 beta, __m256 threshold, __m256 x) {
    __m256 bx = _mm256_mul_ps(x, beta);
    __m256 sp = _mm256_div_ps(tensorplay::tpsleef::log1p(v_exp_f32_clamped(bx)), beta);
    return _mm256_blendv_ps(sp, x, _mm256_cmp_ps(bx, threshold, _CMP_GT_OQ));
}

// Composites shared by the apply dispatcher and the per-op chunk loops, so
// both shapes emit identical code.
__attribute__((target("avx2,fma"), always_inline))
inline __m256 v_sigmoid_f32(__m256 x, __m256 one, __m256 signbit) {
    // One divide instead of a reciprocal plus two Newton steps: the divide
    // reproduces every corner on its own -- den==inf (x at or below -88.7,
    // exp overflowed) gives +0 like 1/inf, and a NaN denominator stays NaN --
    // so the repair masks drop out too.
    const __m256 den = _mm256_add_ps(one, v_exp_f32_clamped(_mm256_xor_ps(x, signbit)));
    return _mm256_div_ps(one, den);
}

// Sigmoid for blocks whose lanes are all inside [-87, 87].  Negating a lane
// keeps the exp argument inside the range where the result is a normal
// float, so the denominator is finite and at least one and neither of the
// two division-corner repairs in the general form has anything to repair.
__attribute__((target("avx2,fma"), always_inline))
inline __m256 v_sigmoid_f32_fast(__m256 x, __m256 one, __m256 signbit) {
    const __m256 den =
        _mm256_add_ps(one, v_exp_f32_fast(_mm256_xor_ps(x, signbit)));
    return v_rcp_nr_ps(den);
}

// Direct zero-divide degree-7 Chebyshev minimax approximation to GELU for |x| <= 2.15:
// gelu(x) = x * (0.5 + x * Q_7(x^2)), evaluated via 2-chain even-odd split
// (max_abs=3.87e-7, 7 FMAs vs 10 serial Taylor FMAs).
__attribute__((target("avx2,fma"), always_inline))
inline __m256 v_gelu_none_f32_fast(__m256 x) {
    const __m256 u = _mm256_mul_ps(x, x);
    const __m256 u2 = _mm256_mul_ps(u, u);
    __m256 pe = _mm256_fmadd_ps(_mm256_set1_ps(5.061699539e-07f), u2, _mm256_set1_ps(1.142769834e-04f));
    pe = _mm256_fmadd_ps(pe, u2, _mm256_set1_ps(9.972820058e-03f));
    pe = _mm256_fmadd_ps(pe, u2, _mm256_set1_ps(3.989422619e-01f));
    __m256 po = _mm256_fmadd_ps(_mm256_set1_ps(-1.547361705e-08f), u2, _mm256_set1_ps(-8.878028893e-06f));
    po = _mm256_fmadd_ps(po, u2, _mm256_set1_ps(-1.186017878e-03f));
    po = _mm256_fmadd_ps(po, u2, _mm256_set1_ps(-6.649021804e-02f));
    const __m256 p = _mm256_fmadd_ps(po, u, pe);
    return _mm256_mul_ps(x, _mm256_fmadd_ps(x, p, _mm256_set1_ps(0.5f)));
}

__attribute__((target("avx2,fma"), always_inline))
inline __m256 v_gelu_none_f32(__m256 x, __m256 one) {
    const __m256 kAlpha = _mm256_set1_ps(static_cast<float>(0.70710678118654752440));
    const __m256 cdf = _mm256_add_ps(one, v_erf_f32_rat(_mm256_mul_ps(kAlpha, x)));
    return _mm256_mul_ps(_mm256_mul_ps(_mm256_set1_ps(0.5f), x), cdf);
}

__attribute__((target("avx2,fma"), always_inline))
inline __m256 v_gelu_tanh_f32(__m256 x, __m256 one) {
    const __m256 kBeta = _mm256_set1_ps(static_cast<float>(1.41421356237309504880 * 1.12837916709551257390 * 0.5));
    const __m256 kKappa = _mm256_set1_ps(0.044715f);
    __m256 x_cube = _mm256_mul_ps(_mm256_mul_ps(x, x), x);
    __m256 inner = _mm256_mul_ps(kBeta, _mm256_fmadd_ps(kKappa, x_cube, x));
    __m256 cdf = _mm256_add_ps(one, v_tanh_f32_rat(inner));
    return _mm256_mul_ps(_mm256_mul_ps(_mm256_set1_ps(0.5f), x), cdf);
}

// acosh from the identity log(x + sqrt((x+1)(x-1))).  The product form has
// no cancellation for x >= 1 (both factors share the sign), so one square
// root and one lane logarithm answer the whole domain; below one the square
// turns negative and the logarithm of the NaN sum carries the domain error
// through.  For x > 1.8e19 the product overflows while the discarded -1
// sits far below the spacing of x, so log(x) + log(2) is the value to
// within a couple of ulp, and the repair is a single logarithm on the lanes
// that need it.
__attribute__((target("avx2,fma"), always_inline))
inline __m256 v_acosh_f32x8(__m256 x) {
    const __m256 one = _mm256_set1_ps(1.0f);
    const __m256 s = _mm256_mul_ps(_mm256_add_ps(x, one),
                                   _mm256_sub_ps(x, one));
    const __m256 r = v_log_f32(_mm256_add_ps(x, _mm256_sqrt_ps(s)));
    const __m256 big = _mm256_cmp_ps(x, _mm256_set1_ps(1.8446744e19f), _CMP_GE_OQ);
    if (_mm256_movemask_ps(big) == 0) return r;
    const __m256 fixed = _mm256_add_ps(v_log_f32(x),
                                       _mm256_set1_ps(0.69314718055994530942f));
    return _mm256_blendv_ps(r, fixed, big);
}

// entr: -x*log(x) above zero, zero at zero, -inf below it, and NaN for NaN.
// Selecting per lane keeps a block with mixed signs to one logarithm and three
// compares; a scalar walk over the same block pays a mispredict per sign
// change, which dominates as soon as the logarithm itself is vectorised.
__attribute__((target("avx2,fma"), always_inline))
inline __m256 v_entr_f32(__m256 x) {
    const __m256 zero = _mm256_setzero_ps();
    const __m256 r = _mm256_mul_ps(_mm256_xor_ps(x, _mm256_set1_ps(kSignBitF)),
                                   v_log_f32(x));
    __m256 out = _mm256_blendv_ps(_mm256_set1_ps(-INFINITY), zero,
                                  _mm256_cmp_ps(x, zero, _CMP_EQ_OQ));
    out = _mm256_blendv_ps(out, r, _mm256_cmp_ps(x, zero, _CMP_GT_OQ));
    return _mm256_blendv_ps(out, x, _mm256_cmp_ps(x, x, _CMP_UNORD_Q));
}

// Applies op to one AVX2 float vector.  Always-inline: only ever folded into
// target-attributed callers below.
__attribute__((target("avx2,fma"), always_inline))
inline __m256 apply_f32(VOp op, VParams prm, __m256 x) {
    const __m256 one = _mm256_set1_ps(1.0f);
    const __m256 zero = _mm256_setzero_ps();
    const __m256 signbit = _mm256_set1_ps(kSignBitF);
    switch (op) {
        case VOp::Abs: return _mm256_andnot_ps(signbit, x);
        case VOp::Neg: return _mm256_xor_ps(x, signbit);
        case VOp::Sign: {
            __m256 pos = _mm256_and_ps(_mm256_cmp_ps(x, zero, _CMP_GT_OQ), one);
            __m256 neg = _mm256_and_ps(_mm256_cmp_ps(x, zero, _CMP_LT_OQ), one);
            return _mm256_sub_ps(pos, neg);
        }
        case VOp::Square: return _mm256_mul_ps(x, x);
        case VOp::Reciprocal: return _mm256_div_ps(one, x);
        case VOp::Sqrt: return _mm256_sqrt_ps(x);
        case VOp::Rsqrt: return _mm256_div_ps(one, _mm256_sqrt_ps(x));
        case VOp::Floor: return _mm256_floor_ps(x);
        case VOp::Ceil: return _mm256_ceil_ps(x);
        case VOp::Trunc: return _mm256_round_ps(x, _MM_FROUND_TO_ZERO | _MM_FROUND_NO_EXC);
        case VOp::Round: return _mm256_round_ps(x, _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC);
        case VOp::Frac: return _mm256_sub_ps(x, _mm256_round_ps(x, _MM_FROUND_TO_ZERO | _MM_FROUND_NO_EXC));
        case VOp::Relu: return _mm256_max_ps(zero, x); // NaN propagates (second operand wins)
        case VOp::Exp: return v_exp_f32_clamped(x);
        case VOp::Exp2: return tensorplay::tpsleef::exp2(x);
        case VOp::Expm1: return tensorplay::tpsleef::expm1(x);
        case VOp::Log: return v_log_f32(x);
        case VOp::Entr: return v_entr_f32(x);
        case VOp::Log2: return tensorplay::tpsleef::log2(x);
        case VOp::Log10: return tensorplay::tpsleef::log10(x);
        case VOp::Log1p: return tensorplay::tpsleef::log1p(x);
        case VOp::Sin: return tensorplay::tpsleef::sin(x);
        case VOp::Cos: return tensorplay::tpsleef::cos(x);
        case VOp::Tan: return tensorplay::tpsleef::tan(x);
        case VOp::Asin: return v_asin_f32(x);
        case VOp::Acos: return v_acos_f32(x);
        case VOp::Atan: return v_atan_f32(x);
        case VOp::Sinh: return tensorplay::tpsleef::sinh(x);
        case VOp::Cosh: return tensorplay::tpsleef::cosh(x);
        case VOp::Tanh: return v_tanh_f32_rat(x);
        case VOp::Asinh: return tensorplay::tpsleef::asinh(x);
        case VOp::Acosh: return v_acosh_f32x8(x);
        case VOp::Atanh: return tensorplay::tpsleef::atanh(x);
        case VOp::Erf: return v_erf_f32_rat(x);
        case VOp::Erfc: return tensorplay::tpsleef::erfc(x);
        case VOp::Lgamma: return tensorplay::tpsleef::lgamma(x);
        case VOp::Sigmoid:
            return v_sigmoid_f32(x, one, signbit);
        case VOp::LogSigmoid: {
            const __m256 a = _mm256_andnot_ps(signbit, x);
            return _mm256_sub_ps(_mm256_min_ps(zero, x),
                                 tensorplay::tpsleef::log1p(v_exp_f32_clamped(_mm256_xor_ps(a, signbit))));
        }
        case VOp::GeluNone:
            return v_gelu_none_f32(x, one);
        case VOp::GeluTanh:
            return v_gelu_tanh_f32(x, one);
        case VOp::Silu: {
            // One divide: x/den already answers every corner, with no
            // reciprocal chain to repair (den==inf yields +0, NaN stays NaN).
            __m256 den = _mm256_add_ps(one, v_exp_f32_clamped(_mm256_xor_ps(x, signbit)));
            return _mm256_div_ps(x, den);
        }
        case VOp::Mish: {
            // Uses the scalar expression: log((1 + exp(x))) * tanh(...) — plain
            // log, not log1p, and overflow-to-inf semantics are preserved.
            __m256 sp = v_log_f32(_mm256_add_ps(one, v_exp_f32_clamped(x)));
            return _mm256_mul_ps(x, v_tanh_f32(sp));
        }
        case VOp::Selu: {
            const __m256 lambda = _mm256_set1_ps(static_cast<float>(1.0507009873554804934193349852946));
            const __m256 alphalambda = _mm256_set1_ps(static_cast<float>(1.6732632423543772848170429916717 * 1.0507009873554804934193349852946));
            __m256 pos = _mm256_mul_ps(x, lambda);
            __m256 neg = _mm256_mul_ps(alphalambda, tensorplay::tpsleef::expm1(x));
            return _mm256_blendv_ps(neg, pos, _mm256_cmp_ps(x, zero, _CMP_GT_OQ));
        }
        case VOp::Elu:
            return v_elu_f32(_mm256_set1_ps(static_cast<float>(prm.p0)),
                             _mm256_set1_ps(static_cast<float>(prm.p1)),
                             _mm256_set1_ps(static_cast<float>(prm.p2)), x);
        case VOp::Softplus:
            return v_softplus_f32(_mm256_set1_ps(static_cast<float>(prm.p0)),
                                  _mm256_set1_ps(static_cast<float>(prm.p1)), x);
        case VOp::Hardswish: {
            const __m256 three = _mm256_set1_ps(3.0f);
            const __m256 six = _mm256_set1_ps(6.0f);
            __m256 y = _mm256_add_ps(x, three);
            y = _mm256_min_ps(six, _mm256_max_ps(zero, y));
            return _mm256_div_ps(_mm256_mul_ps(x, y), six);
        }
        case VOp::Hardsigmoid: {
            const __m256 three = _mm256_set1_ps(3.0f);
            const __m256 six = _mm256_set1_ps(6.0f);
            __m256 y = _mm256_add_ps(x, three);
            y = _mm256_min_ps(six, _mm256_max_ps(zero, y));
            return _mm256_div_ps(y, six);
        }
        case VOp::LeakyRelu: {
            const __m256 slope = _mm256_set1_ps(static_cast<float>(prm.p0));
            __m256 neg = _mm256_mul_ps(slope, x);
            return _mm256_blendv_ps(x, neg, _mm256_cmp_ps(x, zero, _CMP_LT_OQ));
        }
        case VOp::Softshrink: {
            // A NaN lane fails both ordered compares, so it is steered to the
            // x - lam arm explicitly: the answer keeps being a NaN.
            const __m256 lam = _mm256_set1_ps(static_cast<float>(prm.p0));
            const __m256 hi = _mm256_blendv_ps(
                _mm256_mul_ps(x, zero), _mm256_sub_ps(x, lam),
                _mm256_or_ps(_mm256_cmp_ps(x, lam, _CMP_GT_OQ),
                             _mm256_cmp_ps(x, x, _CMP_UNORD_Q)));
            return _mm256_blendv_ps(
                hi, _mm256_add_ps(x, lam),
                _mm256_or_ps(_mm256_cmp_ps(x, _mm256_sub_ps(zero, lam), _CMP_LT_OQ),
                             _mm256_cmp_ps(x, x, _CMP_UNORD_Q)));
        }
        case VOp::Threshold: {
            const __m256 thr = _mm256_set1_ps(static_cast<float>(prm.p0));
            const __m256 val = _mm256_set1_ps(static_cast<float>(prm.p1));
            return _mm256_blendv_ps(x, val, _mm256_cmp_ps(x, thr, _CMP_LE_OQ));
        }
        case VOp::Hardshrink: {
            const __m256 lam = _mm256_set1_ps(static_cast<float>(prm.p0));
            return _mm256_blendv_ps(
                x, zero,
                _mm256_and_ps(_mm256_cmp_ps(x, _mm256_sub_ps(zero, lam), _CMP_GE_OQ),
                              _mm256_cmp_ps(x, lam, _CMP_LE_OQ)));
        }
        case VOp::Hardtanh: {
            const __m256 lo = _mm256_set1_ps(static_cast<float>(prm.p0));
            const __m256 hi = _mm256_set1_ps(static_cast<float>(prm.p1));
            return _mm256_min_ps(hi, _mm256_max_ps(lo, x));
        }
        case VOp::Relu6:
            return _mm256_min_ps(_mm256_set1_ps(6.0f), _mm256_max_ps(zero, x));
        default: return x;
    }
}

// On Intel Sapphire/Emerald Rapids (112-entry store buffer), a forward store to
// d[i] aliases an upcoming load s[i + delta4k/4] whenever (d - s) mod 4096 lies
// in (0, 2048).  Walking disjoint blocks backward flips the aliasing distance to
// 4096 - delta4k in (2048, 4096), guaranteeing >= 2048B (32 ZMM stores) between
// any store and an aliasing load for every possible (s, d) alignment.
static inline bool ranges_disjoint_f32(const float* s, const float* d, int64_t n) {
    if (n <= 0) return true;
    const uintptr_t s0 = reinterpret_cast<uintptr_t>(s);
    const uintptr_t d0 = reinterpret_cast<uintptr_t>(d);
    const uintptr_t diff = (d0 >= s0) ? (d0 - s0) : (s0 - d0);
    return diff >= static_cast<uintptr_t>(n) * sizeof(float);
}

static inline bool should_walk_backward_f32(const float* s, const float* d,
                                            bool disjoint) {
    if (!disjoint) return false;
    const uintptr_t delta4k =
        (reinterpret_cast<uintptr_t>(d) - reinterpret_cast<uintptr_t>(s)) & 4095u;
    return delta4k > 0u && delta4k < 2048u;
}

// One branch per chunk instead of one per vector.  The cheap ops are one or
// two instructions wide, so an op test inside the loop costs more than their
// arithmetic; transcendentals and composites keep the generic loop, where the
// polynomial work dominates the dispatch either way.
#define TP_F32_SIMPLE_LOOP_8(EXPR)                                       \
    {                                                                    \
        if constexpr (kMayWalkBackward) {                                \
            const int64_t n32 = n & ~int64_t(31);                        \
            const int64_t step = backward ? -32 : 32;                    \
            int64_t idx = backward ? (n32 - 32) : 0;                     \
            for (int64_t rem = n32; rem > 0; rem -= 32, idx += step) {   \
                const __m256 x0 = _mm256_loadu_ps(s + idx);              \
                const __m256 x1 = _mm256_loadu_ps(s + idx + 8);          \
                const __m256 x2 = _mm256_loadu_ps(s + idx + 16);         \
                const __m256 x3 = _mm256_loadu_ps(s + idx + 24);         \
                __m256 x = x0; const __m256 y0 = (EXPR);                 \
                x = x1;        const __m256 y1 = (EXPR);                 \
                x = x2;        const __m256 y2 = (EXPR);                 \
                x = x3;        const __m256 y3 = (EXPR);                 \
                _mm256_storeu_ps(d + idx,      y0);                      \
                _mm256_storeu_ps(d + idx + 8,  y1);                      \
                _mm256_storeu_ps(d + idx + 16, y2);                      \
                _mm256_storeu_ps(d + idx + 24, y3);                      \
            }                                                            \
            i = n32;                                                     \
        } else {                                                         \
            for (; i + 32 <= n; i += 32) {                               \
                const __m256 x0 = _mm256_loadu_ps(s + i);                \
                const __m256 x1 = _mm256_loadu_ps(s + i + 8);            \
                const __m256 x2 = _mm256_loadu_ps(s + i + 16);           \
                const __m256 x3 = _mm256_loadu_ps(s + i + 24);           \
                __m256 x = x0; const __m256 y0 = (EXPR);                 \
                x = x1;        const __m256 y1 = (EXPR);                 \
                x = x2;        const __m256 y2 = (EXPR);                 \
                x = x3;        const __m256 y3 = (EXPR);                 \
                _mm256_storeu_ps(d + i,      y0);                        \
                _mm256_storeu_ps(d + i + 8,  y1);                        \
                _mm256_storeu_ps(d + i + 16, y2);                        \
                _mm256_storeu_ps(d + i + 24, y3);                        \
            }                                                            \
        }                                                                \
        for (; i + 8 <= n; i += 8) {                                     \
            __m256 x = _mm256_loadu_ps(s + i);                           \
            _mm256_storeu_ps(d + i, (EXPR));                             \
        }                                                                \
    }

// sin(y)/y at y = pi*x, with the near-zero arm answering one.  The product
// lives in registers from load to store, so an aliased source and destination
// pair never meets a half-written pass the way a multi-pass composition would.
__attribute__((target("avx2,fma"), always_inline))
static inline __m256 v_sinc_f32x8(__m256 x) {
    const __m256 px = _mm256_mul_ps(_mm256_set1_ps(3.14159265358979323846f), x);
    const __m256 near_zero = _mm256_cmp_ps(_mm256_andnot_ps(_mm256_set1_ps(kSignBitF), px),
                                           _mm256_set1_ps(1e-30f), _CMP_LT_OQ);
    return _mm256_blendv_ps(_mm256_div_ps(tensorplay::tpsleef::sin(px), px),
                            _mm256_set1_ps(1.0f), near_zero);
}

__attribute__((target("avx2,fma"), always_inline))
static inline __m256d v_sinc_f64x4(__m256d x) {
    const __m256d px = _mm256_mul_pd(_mm256_set1_pd(3.14159265358979323846), x);
    const __m256d near_zero = _mm256_cmp_pd(_mm256_andnot_pd(_mm256_set1_pd(-0.0), px),
                                            _mm256_set1_pd(1e-30), _CMP_LT_OQ);
    return _mm256_blendv_pd(_mm256_div_pd(tensorplay::tpsleef::sin(px), px),
                            _mm256_set1_pd(1.0), near_zero);
}

__attribute__((target("avx2,fma"), always_inline))
static inline __m256 v_rsqrt_nr_f32(__m256 x, __m256 half, __m256 three) {
    const __m256 y = _mm256_rsqrt_ps(x);
    const __m256 xyy = _mm256_mul_ps(_mm256_mul_ps(x, y), y);
    return _mm256_mul_ps(_mm256_mul_ps(half, y), _mm256_sub_ps(three, xyy));
}

__attribute__((target("avx2,fma"), always_inline))
static inline __m256 v_expm1_f32(__m256 x) {
    const __m256 sign_bit = _mm256_set1_ps(-0.0f);
    const __m256 one = _mm256_set1_ps(1.0f);
    const __m256 ax = _mm256_andnot_ps(sign_bit, x);
    __m256 p = _mm256_set1_ps(1.98412698e-4f);
    p = _mm256_fmadd_ps(p, x, _mm256_set1_ps(1.38888889e-3f));
    p = _mm256_fmadd_ps(p, x, _mm256_set1_ps(8.33333333e-3f));
    p = _mm256_fmadd_ps(p, x, _mm256_set1_ps(4.16666667e-2f));
    p = _mm256_fmadd_ps(p, x, _mm256_set1_ps(1.66666667e-1f));
    p = _mm256_fmadd_ps(p, x, _mm256_set1_ps(0.5f));
    const __m256 small_v = _mm256_fmadd_ps(_mm256_mul_ps(x, x), p, x);
    const __m256 wide_v = _mm256_sub_ps(v_exp_f32_clamped(x), one);
    const __m256 small = _mm256_cmp_ps(ax, _mm256_set1_ps(0.35f), _CMP_LE_OQ);
    return _mm256_blendv_ps(wide_v, small_v, small);
}

// Single-polynomial fast log1p for normal inputs in (-0.9999, 1e37):
// extracts exponent ei and mantissa m of u = 1 + x into [0.75, 1.5); when
// ei == 0 (x in [-0.25, 0.5)) evaluates log(1+x) directly in t = x so tiny x
// and -0.0f suffer zero cancellation, otherwise uses t = m - 1 + e*ln2.
__attribute__((target("avx2,fma"), always_inline))
static inline __m256 v_log1p_f32_fast(__m256 x) {
    const __m256 one = _mm256_set1_ps(1.0f);
    const __m256 u = _mm256_add_ps(one, x);
    const __m256i ix = _mm256_castps_si256(u);
    const __m256i biased =
        _mm256_srli_epi32(_mm256_add_epi32(ix, _mm256_set1_epi32(0x00400000)), 23);
    const __m256i ei = _mm256_sub_epi32(biased, _mm256_set1_epi32(127));
    const __m256 m = _mm256_castsi256_ps(
        _mm256_sub_epi32(ix, _mm256_slli_epi32(ei, 23)));
    const __m256 small = _mm256_castsi256_ps(_mm256_cmpeq_epi32(ei, _mm256_setzero_si256()));
    const __m256 t = _mm256_blendv_ps(_mm256_sub_ps(m, one), x, small);
    __m256 p = _mm256_set1_ps(-4.413553457e-2f);
    p = _mm256_fmadd_ps(p, t, _mm256_set1_ps(1.032194468e-1f));
    p = _mm256_fmadd_ps(p, t, _mm256_set1_ps(-1.310681637e-1f));
    p = _mm256_fmadd_ps(p, t, _mm256_set1_ps(1.448485294e-1f));
    p = _mm256_fmadd_ps(p, t, _mm256_set1_ps(-1.665304757e-1f));
    p = _mm256_fmadd_ps(p, t, _mm256_set1_ps(1.999078531e-1f));
    p = _mm256_fmadd_ps(p, t, _mm256_set1_ps(-2.499990939e-1f));
    p = _mm256_fmadd_ps(p, t, _mm256_set1_ps(3.333346255e-1f));
    p = _mm256_fmadd_ps(p, t, _mm256_set1_ps(-5.000000213e-1f));
    p = _mm256_fmadd_ps(p, t, _mm256_set1_ps(9.999999972e-1f));
    const __m256 poly = _mm256_mul_ps(t, p);
    const __m256 e = _mm256_cvtepi32_ps(ei);
    const __m256 wide = _mm256_fmadd_ps(e, _mm256_set1_ps(0.693147182464599609375f), poly);
    return _mm256_blendv_ps(wide, poly, small);
}

#define TP_F32_SIMPLE_LOOP_8_PINNED(EXPR)                                \
    {                                                                    \
        if constexpr (kMayWalkBackward) {                                \
            const int64_t n32 = n & ~int64_t(31);                        \
            const int64_t step = backward ? -32 : 32;                    \
            int64_t idx = backward ? (n32 - 32) : 0;                     \
            for (int64_t rem = n32; rem > 0; rem -= 32, idx += step) {   \
                __m256 x0 = _mm256_loadu_ps(s + idx);                    \
                __m256 x1 = _mm256_loadu_ps(s + idx + 8);                \
                __m256 x2 = _mm256_loadu_ps(s + idx + 16);               \
                __m256 x3 = _mm256_loadu_ps(s + idx + 24);               \
                asm("" : "+x"(x0), "+x"(x1), "+x"(x2), "+x"(x3));        \
                __m256 x = x0; const __m256 y0 = (EXPR);                 \
                x = x1;        const __m256 y1 = (EXPR);                 \
                x = x2;        const __m256 y2 = (EXPR);                 \
                x = x3;        const __m256 y3 = (EXPR);                 \
                _mm256_storeu_ps(d + idx,      y0);                      \
                _mm256_storeu_ps(d + idx + 8,  y1);                      \
                _mm256_storeu_ps(d + idx + 16, y2);                      \
                _mm256_storeu_ps(d + idx + 24, y3);                      \
            }                                                            \
            i = n32;                                                     \
        } else {                                                         \
            for (; i + 32 <= n; i += 32) {                               \
                __m256 x0 = _mm256_loadu_ps(s + i);                      \
                __m256 x1 = _mm256_loadu_ps(s + i + 8);                  \
                __m256 x2 = _mm256_loadu_ps(s + i + 16);                 \
                __m256 x3 = _mm256_loadu_ps(s + i + 24);                 \
                asm("" : "+x"(x0), "+x"(x1), "+x"(x2), "+x"(x3));        \
                __m256 x = x0; const __m256 y0 = (EXPR);                 \
                x = x1;        const __m256 y1 = (EXPR);                 \
                x = x2;        const __m256 y2 = (EXPR);                 \
                x = x3;        const __m256 y3 = (EXPR);                 \
                _mm256_storeu_ps(d + i,      y0);                        \
                _mm256_storeu_ps(d + i + 8,  y1);                        \
                _mm256_storeu_ps(d + i + 16, y2);                        \
                _mm256_storeu_ps(d + i + 24, y3);                        \
            }                                                            \
        }                                                                \
        for (; i + 8 <= n; i += 8) {                                     \
            __m256 x = _mm256_loadu_ps(s + i);                           \
            asm("" : "+x"(x));                                           \
            _mm256_storeu_ps(d + i, (EXPR));                             \
        }                                                                \
    }

// Compact L1i-hot simple bandwidth-bound AVX2 loops (disjoint & aliased variants).
#define TP_F32_SIMPLE_SWITCH_AVX2                                                 \
    const __m256 one = _mm256_set1_ps(1.0f);                                      \
    const __m256 zero = _mm256_setzero_ps();                                      \
    const __m256 signbit = _mm256_set1_ps(kSignBitF);                             \
    int64_t i = 0;                                                                \
    switch (op) {                                                                 \
        case VOp::Abs:                                                            \
            TP_F32_SIMPLE_LOOP_8(_mm256_andnot_ps(signbit, x));                   \
            break;                                                                \
        case VOp::Neg:                                                            \
            TP_F32_SIMPLE_LOOP_8(_mm256_xor_ps(x, signbit));                      \
            break;                                                                \
        case VOp::Sign:                                                           \
            TP_F32_SIMPLE_LOOP_8_PINNED(_mm256_cvtepi32_ps(_mm256_sub_epi32(      \
                _mm256_castps_si256(_mm256_cmp_ps(x, zero, _CMP_LT_OQ)),          \
                _mm256_castps_si256(_mm256_cmp_ps(x, zero, _CMP_GT_OQ)))));       \
            break;                                                                \
        case VOp::Square:                                                         \
            TP_F32_SIMPLE_LOOP_8_PINNED(_mm256_mul_ps(x, x));                     \
            break;                                                                \
        case VOp::Floor:                                                          \
            TP_F32_SIMPLE_LOOP_8(_mm256_floor_ps(x));                             \
            break;                                                                \
        case VOp::Ceil:                                                           \
            TP_F32_SIMPLE_LOOP_8(_mm256_ceil_ps(x));                              \
            break;                                                                \
        case VOp::Trunc:                                                          \
            TP_F32_SIMPLE_LOOP_8(                                                 \
                _mm256_round_ps(x, _MM_FROUND_TO_ZERO | _MM_FROUND_NO_EXC));      \
            break;                                                                \
        case VOp::Round:                                                          \
            TP_F32_SIMPLE_LOOP_8(                                                 \
                _mm256_round_ps(x, _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC)); \
            break;                                                                \
        case VOp::Frac:                                                           \
            TP_F32_SIMPLE_LOOP_8_PINNED(_mm256_sub_ps(                            \
                x, _mm256_round_ps(x, _MM_FROUND_TO_ZERO | _MM_FROUND_NO_EXC)));  \
            break;                                                                \
        case VOp::Relu:                                                           \
            TP_F32_SIMPLE_LOOP_8(_mm256_max_ps(zero, x));                         \
            break;                                                                \
        case VOp::Relu6: {                                                        \
            const __m256 six = _mm256_set1_ps(6.0f);                              \
            TP_F32_SIMPLE_LOOP_8(_mm256_min_ps(six, _mm256_max_ps(zero, x)));     \
            break;                                                                \
        }                                                                         \
        case VOp::Hardtanh: {                                                     \
            const __m256 lo = _mm256_set1_ps(static_cast<float>(prm.p0));         \
            const __m256 hi = _mm256_set1_ps(static_cast<float>(prm.p1));         \
            TP_F32_SIMPLE_LOOP_8(_mm256_min_ps(hi, _mm256_max_ps(lo, x)));        \
            break;                                                                \
        }                                                                         \
        case VOp::LeakyRelu: {                                                    \
            const float sl = static_cast<float>(prm.p0);                          \
            const __m256 slope = _mm256_set1_ps(sl);                              \
            if (sl > 0.0f && sl <= 1.0f) {                                        \
                TP_F32_SIMPLE_LOOP_8_PINNED(_mm256_max_ps(_mm256_mul_ps(slope, x), x)); \
            } else if (sl > 1.0f && std::isfinite(sl)) {                          \
                TP_F32_SIMPLE_LOOP_8_PINNED(_mm256_min_ps(_mm256_mul_ps(slope, x), x)); \
            } else {                                                              \
                TP_F32_SIMPLE_LOOP_8_PINNED(_mm256_blendv_ps(                     \
                    x, _mm256_mul_ps(slope, x),                                   \
                    _mm256_cmp_ps(x, zero, _CMP_LT_OQ)));                         \
            }                                                                     \
            break;                                                                \
        }                                                                         \
        case VOp::Hardswish: {                                                    \
            const __m256 three = _mm256_set1_ps(3.0f);                            \
            const __m256 six = _mm256_set1_ps(6.0f);                              \
            const __m256 inv6 = _mm256_set1_ps(1.0f / 6.0f);                      \
            TP_F32_SIMPLE_LOOP_8_PINNED(_mm256_mul_ps(                            \
                _mm256_mul_ps(x, _mm256_min_ps(six, _mm256_max_ps(zero, _mm256_add_ps(x, three)))), \
                inv6));                                                           \
            break;                                                                \
        }                                                                         \
        case VOp::Hardsigmoid: {                                                  \
            const __m256 inv6 = _mm256_set1_ps(1.0f / 6.0f);                      \
            const __m256 half = _mm256_set1_ps(0.5f);                             \
            TP_F32_SIMPLE_LOOP_8(_mm256_min_ps(                                   \
                one, _mm256_max_ps(zero, _mm256_fmadd_ps(x, inv6, half))));       \
            break;                                                                \
        }                                                                         \
        case VOp::Threshold: {                                                    \
            const float tv = static_cast<float>(prm.p0);                          \
            const float rv = static_cast<float>(prm.p1);                          \
            const __m256 thr = _mm256_set1_ps(tv);                                \
            if (rv == 0.0f && !std::signbit(rv)) {                                \
                TP_F32_SIMPLE_LOOP_8_PINNED(_mm256_and_ps(                        \
                    _mm256_cmp_ps(x, thr, _CMP_NLE_UQ), x));                      \
            } else {                                                              \
                const __m256 val = _mm256_set1_ps(rv);                            \
                TP_F32_SIMPLE_LOOP_8_PINNED(_mm256_blendv_ps(                     \
                    x, val, _mm256_cmp_ps(x, thr, _CMP_LE_OQ)));                  \
            }                                                                     \
            break;                                                                \
        }                                                                         \
        case VOp::Hardshrink: {                                                   \
            const __m256 lam = _mm256_set1_ps(static_cast<float>(prm.p0));        \
            TP_F32_SIMPLE_LOOP_8_PINNED(_mm256_and_ps(                            \
                _mm256_cmp_ps(_mm256_andnot_ps(signbit, x), lam, _CMP_NLE_UQ),    \
                x));                                                              \
            break;                                                                \
        }                                                                         \
        case VOp::Softshrink: {                                                   \
            const __m256 lam = _mm256_set1_ps(static_cast<float>(prm.p0));        \
            const __m256 nlam = _mm256_sub_ps(zero, lam);                         \
            TP_F32_SIMPLE_LOOP_8_PINNED(_mm256_blendv_ps(                         \
                _mm256_blendv_ps(                                                 \
                    _mm256_mul_ps(x, zero),                                       \
                    _mm256_sub_ps(x, lam),                                        \
                    _mm256_or_ps(_mm256_cmp_ps(x, lam, _CMP_GT_OQ),               \
                                 _mm256_cmp_ps(x, x, _CMP_UNORD_Q))),             \
                _mm256_add_ps(x, lam),                                            \
                _mm256_cmp_ps(x, nlam, _CMP_LT_OQ)));                             \
            break;                                                                \
        }                                                                         \
        default: break;                                                           \
    }                                                                             \
    for (; i < n; ++i) d[i] = scalar_apply_simple_f32(op, prm, s[i]);

__attribute__((target("avx2,fma"), noinline))
static void f32_simple_chunk_avx2_restrict(VOp op, VParams prm,
                                           const float* __restrict s,
                                           float* __restrict d, int64_t n) {
    constexpr bool kMayWalkBackward = true;
    const bool backward = should_walk_backward_f32(s, d, true);
    TP_F32_SIMPLE_SWITCH_AVX2
}

__attribute__((target("avx2,fma"), noinline))
static void f32_simple_chunk_avx2_alias(VOp op, VParams prm,
                                        const float* s, float* d, int64_t n) {
    constexpr bool kMayWalkBackward = false;
    constexpr bool backward = false;
    (void)backward;
    TP_F32_SIMPLE_SWITCH_AVX2
}
#undef TP_F32_SIMPLE_SWITCH_AVX2
#undef TP_F32_SIMPLE_LOOP_8_PINNED

__attribute__((target("avx2,fma"), noinline))
static void f32_chunk_avx2(VOp op, VParams prm, const float* src, float* dst, int64_t b, int64_t e) {
    const float* s = src + b;
    float* d = dst + b;
    const int64_t n = e - b;
    constexpr bool kMayWalkBackward = true;
    const bool disjoint = ranges_disjoint_f32(s, d, n);
    const bool backward = should_walk_backward_f32(s, d, disjoint);
    const __m256 one = _mm256_set1_ps(1.0f);
    const __m256 zero = _mm256_setzero_ps();
    const __m256 signbit = _mm256_set1_ps(kSignBitF);
    int64_t i = 0;
    switch (op) {
        case VOp::Reciprocal:
            TP_F32_SIMPLE_LOOP_8(_mm256_div_ps(one, x));
            break;
        case VOp::Sqrt:
            TP_F32_SIMPLE_LOOP_8(_mm256_sqrt_ps(x));
            break;
        case VOp::Rsqrt: {
            // Fast _mm256_rsqrt_ps + 1 Newton-Raphson refinement (~23.5-bit
            // precision, <1 ULP) for positive normal floats; blocks containing
            // <=0, subnormal, huge, Inf, or NaN fall back to exact 1/sqrt(x).
            const __m256 lo = _mm256_set1_ps(1.1754944e-38f);
            const __m256 hi = _mm256_set1_ps(1.0e37f);
            const __m256 half = _mm256_set1_ps(0.5f);
            const __m256 three = _mm256_set1_ps(3.0f);
            for (; i + 32 <= n; i += 32) {
                __m256 x0 = _mm256_loadu_ps(s + i);
                __m256 x1 = _mm256_loadu_ps(s + i + 8);
                __m256 x2 = _mm256_loadu_ps(s + i + 16);
                __m256 x3 = _mm256_loadu_ps(s + i + 24);
                __m256 bad = _mm256_or_ps(
                    _mm256_or_ps(_mm256_cmp_ps(x0, lo, _CMP_NGE_UQ),
                                 _mm256_cmp_ps(x0, hi, _CMP_NLE_UQ)),
                    _mm256_or_ps(_mm256_cmp_ps(x1, lo, _CMP_NGE_UQ),
                                 _mm256_cmp_ps(x1, hi, _CMP_NLE_UQ)));
                bad = _mm256_or_ps(bad, _mm256_or_ps(
                    _mm256_or_ps(_mm256_cmp_ps(x2, lo, _CMP_NGE_UQ),
                                 _mm256_cmp_ps(x2, hi, _CMP_NLE_UQ)),
                    _mm256_or_ps(_mm256_cmp_ps(x3, lo, _CMP_NGE_UQ),
                                 _mm256_cmp_ps(x3, hi, _CMP_NLE_UQ))));
                if (_mm256_movemask_ps(bad) == 0) {
                    const __m256 y0 = v_rsqrt_nr_f32(x0, half, three);
                    const __m256 y1 = v_rsqrt_nr_f32(x1, half, three);
                    const __m256 y2 = v_rsqrt_nr_f32(x2, half, three);
                    const __m256 y3 = v_rsqrt_nr_f32(x3, half, three);
                    _mm256_storeu_ps(d + i,      y0);
                    _mm256_storeu_ps(d + i + 8,  y1);
                    _mm256_storeu_ps(d + i + 16, y2);
                    _mm256_storeu_ps(d + i + 24, y3);
                } else {
                    _mm256_storeu_ps(d + i,      _mm256_div_ps(one, _mm256_sqrt_ps(x0)));
                    _mm256_storeu_ps(d + i + 8,  _mm256_div_ps(one, _mm256_sqrt_ps(x1)));
                    _mm256_storeu_ps(d + i + 16, _mm256_div_ps(one, _mm256_sqrt_ps(x2)));
                    _mm256_storeu_ps(d + i + 24, _mm256_div_ps(one, _mm256_sqrt_ps(x3)));
                }
            }
            for (; i + 8 <= n; i += 8) {
                __m256 x = _mm256_loadu_ps(s + i);
                _mm256_storeu_ps(d + i, _mm256_div_ps(one, _mm256_sqrt_ps(x)));
            }
            break;
        }
        case VOp::Elu: {
            const float negi_f = static_cast<float>(prm.p2);
            const __m256 negcoef = _mm256_set1_ps(static_cast<float>(prm.p0)); // alpha*scale
            const __m256 poscoef = _mm256_set1_ps(static_cast<float>(prm.p1)); // scale
            const __m256 negipt = _mm256_set1_ps(negi_f);                      // input_scale
            if (negi_f > 0.0f && std::isfinite(negi_f)) {
                const __m256 lo = _mm256_set1_ps(-87.0f);
                TP_F32_SIMPLE_LOOP_8(_mm256_blendv_ps(
                    _mm256_mul_ps(v_expm1_f32(_mm256_max_ps(
                        lo, _mm256_mul_ps(_mm256_min_ps(zero, x), negipt))), negcoef),
                    _mm256_mul_ps(x, poscoef),
                    _mm256_cmp_ps(x, zero, _CMP_GE_OQ)));
            } else {
                TP_F32_SIMPLE_LOOP_8(v_elu_f32(negcoef, poscoef, negipt, x));
            }
            break;
        }
        case VOp::Softplus: {
            const __m256 beta = _mm256_set1_ps(static_cast<float>(prm.p0));
            const __m256 threshold = _mm256_set1_ps(static_cast<float>(prm.p1));
            for (; i + 8 <= n; i += 8) {
                __m256 x = _mm256_loadu_ps(s + i);
                _mm256_storeu_ps(d + i, v_softplus_f32(beta, threshold, x));
            }
            break;
        }
        case VOp::Exp: {
            const __m256 exp_lim = _mm256_set1_ps(87.0f);
            for (; i + 32 <= n; i += 32) {
                const __m256 x0 = _mm256_loadu_ps(s + i);
                const __m256 x1 = _mm256_loadu_ps(s + i + 8);
                const __m256 x2 = _mm256_loadu_ps(s + i + 16);
                const __m256 x3 = _mm256_loadu_ps(s + i + 24);
                const __m256 bad = _mm256_or_ps(
                    _mm256_or_ps(_mm256_cmp_ps(_mm256_andnot_ps(signbit, x0), exp_lim, _CMP_NLE_UQ),
                                 _mm256_cmp_ps(_mm256_andnot_ps(signbit, x1), exp_lim, _CMP_NLE_UQ)),
                    _mm256_or_ps(_mm256_cmp_ps(_mm256_andnot_ps(signbit, x2), exp_lim, _CMP_NLE_UQ),
                                 _mm256_cmp_ps(_mm256_andnot_ps(signbit, x3), exp_lim, _CMP_NLE_UQ)));
                if (_mm256_movemask_ps(bad) == 0) {
                    const __m256 y0 = v_exp_f32_fast(x0);
                    const __m256 y1 = v_exp_f32_fast(x1);
                    const __m256 y2 = v_exp_f32_fast(x2);
                    const __m256 y3 = v_exp_f32_fast(x3);
                    _mm256_storeu_ps(d + i,      y0);
                    _mm256_storeu_ps(d + i + 8,  y1);
                    _mm256_storeu_ps(d + i + 16, y2);
                    _mm256_storeu_ps(d + i + 24, y3);
                } else {
                    const __m256 ovf = _mm256_set1_ps(89.0f);
                    const __m256 all_ovf = _mm256_and_ps(
                        _mm256_and_ps(_mm256_cmp_ps(x0, ovf, _CMP_GT_OQ), _mm256_cmp_ps(x1, ovf, _CMP_GT_OQ)),
                        _mm256_and_ps(_mm256_cmp_ps(x2, ovf, _CMP_GT_OQ), _mm256_cmp_ps(x3, ovf, _CMP_GT_OQ)));
                    if (_mm256_movemask_ps(all_ovf) == 0xff) {
                        const __m256 vinf = _mm256_set1_ps(INFINITY);
                        _mm256_storeu_ps(d + i,      vinf);
                        _mm256_storeu_ps(d + i + 8,  vinf);
                        _mm256_storeu_ps(d + i + 16, vinf);
                        _mm256_storeu_ps(d + i + 24, vinf);
                    } else {
                        const __m256 udf = _mm256_set1_ps(-104.0f);
                        const __m256 all_udf = _mm256_and_ps(
                            _mm256_and_ps(_mm256_cmp_ps(x0, udf, _CMP_LT_OQ), _mm256_cmp_ps(x1, udf, _CMP_LT_OQ)),
                            _mm256_and_ps(_mm256_cmp_ps(x2, udf, _CMP_LT_OQ), _mm256_cmp_ps(x3, udf, _CMP_LT_OQ)));
                        if (_mm256_movemask_ps(all_udf) == 0xff) {
                            _mm256_storeu_ps(d + i,      zero);
                            _mm256_storeu_ps(d + i + 8,  zero);
                            _mm256_storeu_ps(d + i + 16, zero);
                            _mm256_storeu_ps(d + i + 24, zero);
                        } else {
                            const __m256 y0 = v_exp_f32_clamped(x0);
                            const __m256 y1 = v_exp_f32_clamped(x1);
                            const __m256 y2 = v_exp_f32_clamped(x2);
                            const __m256 y3 = v_exp_f32_clamped(x3);
                            _mm256_storeu_ps(d + i,      y0);
                            _mm256_storeu_ps(d + i + 8,  y1);
                            _mm256_storeu_ps(d + i + 16, y2);
                            _mm256_storeu_ps(d + i + 24, y3);
                        }
                    }
                }
            }
            for (; i + 8 <= n; i += 8) {
                _mm256_storeu_ps(d + i, v_exp_f32_clamped(_mm256_loadu_ps(s + i)));
            }
            break;
        }
        case VOp::Exp2: {
            const __m256 lim = _mm256_set1_ps(126.0f);
            for (; i + 32 <= n; i += 32) {
                const __m256 x0 = _mm256_loadu_ps(s + i);
                const __m256 x1 = _mm256_loadu_ps(s + i + 8);
                const __m256 x2 = _mm256_loadu_ps(s + i + 16);
                const __m256 x3 = _mm256_loadu_ps(s + i + 24);
                const __m256 bad = _mm256_or_ps(
                    _mm256_or_ps(_mm256_cmp_ps(_mm256_andnot_ps(signbit, x0), lim, _CMP_NLE_UQ),
                                 _mm256_cmp_ps(_mm256_andnot_ps(signbit, x1), lim, _CMP_NLE_UQ)),
                    _mm256_or_ps(_mm256_cmp_ps(_mm256_andnot_ps(signbit, x2), lim, _CMP_NLE_UQ),
                                 _mm256_cmp_ps(_mm256_andnot_ps(signbit, x3), lim, _CMP_NLE_UQ)));
                if (_mm256_movemask_ps(bad) == 0) {
                    const __m256 y0 = v_exp2_f32_fast(x0);
                    const __m256 y1 = v_exp2_f32_fast(x1);
                    const __m256 y2 = v_exp2_f32_fast(x2);
                    const __m256 y3 = v_exp2_f32_fast(x3);
                    _mm256_storeu_ps(d + i,      y0);
                    _mm256_storeu_ps(d + i + 8,  y1);
                    _mm256_storeu_ps(d + i + 16, y2);
                    _mm256_storeu_ps(d + i + 24, y3);
                } else {
                    _mm256_storeu_ps(d + i,      tensorplay::tpsleef::exp2(x0));
                    _mm256_storeu_ps(d + i + 8,  tensorplay::tpsleef::exp2(x1));
                    _mm256_storeu_ps(d + i + 16, tensorplay::tpsleef::exp2(x2));
                    _mm256_storeu_ps(d + i + 24, tensorplay::tpsleef::exp2(x3));
                }
            }
            for (; i + 8 <= n; i += 8) {
                _mm256_storeu_ps(d + i, tensorplay::tpsleef::exp2(_mm256_loadu_ps(s + i)));
            }
            break;
        }
        case VOp::Expm1:
            TP_F32_SIMPLE_LOOP_8(v_expm1_f32(x));
            break;
        case VOp::Entr:
            TP_F32_SIMPLE_LOOP_8(v_entr_f32(x));
            break;
        case VOp::Log:
            log_range_loop<LogBase::E>(s, d, n, i);
            break;
        case VOp::Log2:
            log_range_loop<LogBase::Two>(s, d, n, i);
            break;
        case VOp::Log10:
            log_range_loop<LogBase::Ten>(s, d, n, i);
            break;
        case VOp::Log1p: {
            const __m256 lo = _mm256_set1_ps(-0.9999f);
            const __m256 hi = _mm256_set1_ps(1.0e37f);
            for (; i + 32 <= n; i += 32) {
                const __m256 x0 = _mm256_loadu_ps(s + i);
                const __m256 x1 = _mm256_loadu_ps(s + i + 8);
                const __m256 x2 = _mm256_loadu_ps(s + i + 16);
                const __m256 x3 = _mm256_loadu_ps(s + i + 24);
                const __m256 bad = _mm256_or_ps(
                    _mm256_or_ps(
                        _mm256_or_ps(_mm256_cmp_ps(x0, lo, _CMP_NGE_UQ), _mm256_cmp_ps(x0, hi, _CMP_NLE_UQ)),
                        _mm256_or_ps(_mm256_cmp_ps(x1, lo, _CMP_NGE_UQ), _mm256_cmp_ps(x1, hi, _CMP_NLE_UQ))),
                    _mm256_or_ps(
                        _mm256_or_ps(_mm256_cmp_ps(x2, lo, _CMP_NGE_UQ), _mm256_cmp_ps(x2, hi, _CMP_NLE_UQ)),
                        _mm256_or_ps(_mm256_cmp_ps(x3, lo, _CMP_NGE_UQ), _mm256_cmp_ps(x3, hi, _CMP_NLE_UQ))));
                if (_mm256_movemask_ps(bad) == 0) {
                    _mm256_storeu_ps(d + i,      v_log1p_f32_fast(x0));
                    _mm256_storeu_ps(d + i + 8,  v_log1p_f32_fast(x1));
                    _mm256_storeu_ps(d + i + 16, v_log1p_f32_fast(x2));
                    _mm256_storeu_ps(d + i + 24, v_log1p_f32_fast(x3));
                } else {
                    const __m256 neg1 = _mm256_set1_ps(-1.0f);
                    const __m256 nan0 = _mm256_cmp_ps(x0, neg1, _CMP_NGE_UQ);
                    const __m256 nan1 = _mm256_cmp_ps(x1, neg1, _CMP_NGE_UQ);
                    const __m256 nan2 = _mm256_cmp_ps(x2, neg1, _CMP_NGE_UQ);
                    const __m256 nan3 = _mm256_cmp_ps(x3, neg1, _CMP_NGE_UQ);
                    const __m256 qnan = _mm256_set1_ps(std::numeric_limits<float>::quiet_NaN());
                    if (_mm256_movemask_ps(_mm256_and_ps(_mm256_and_ps(nan0, nan1),
                                                         _mm256_and_ps(nan2, nan3))) == 0xff) {
                        _mm256_storeu_ps(d + i,      qnan);
                        _mm256_storeu_ps(d + i + 8,  qnan);
                        _mm256_storeu_ps(d + i + 16, qnan);
                        _mm256_storeu_ps(d + i + 24, qnan);
                    } else {
                        const __m256 ok0 = _mm256_or_ps(nan0, _mm256_and_ps(
                            _mm256_cmp_ps(x0, lo, _CMP_GE_OQ), _mm256_cmp_ps(x0, hi, _CMP_LE_OQ)));
                        const __m256 ok1 = _mm256_or_ps(nan1, _mm256_and_ps(
                            _mm256_cmp_ps(x1, lo, _CMP_GE_OQ), _mm256_cmp_ps(x1, hi, _CMP_LE_OQ)));
                        const __m256 ok2 = _mm256_or_ps(nan2, _mm256_and_ps(
                            _mm256_cmp_ps(x2, lo, _CMP_GE_OQ), _mm256_cmp_ps(x2, hi, _CMP_LE_OQ)));
                        const __m256 ok3 = _mm256_or_ps(nan3, _mm256_and_ps(
                            _mm256_cmp_ps(x3, lo, _CMP_GE_OQ), _mm256_cmp_ps(x3, hi, _CMP_LE_OQ)));
                        if (_mm256_movemask_ps(_mm256_and_ps(_mm256_and_ps(ok0, ok1),
                                                             _mm256_and_ps(ok2, ok3))) == 0xff) {
                            _mm256_storeu_ps(d + i,      _mm256_blendv_ps(v_log1p_f32_fast(_mm256_andnot_ps(nan0, x0)), qnan, nan0));
                            _mm256_storeu_ps(d + i + 8,  _mm256_blendv_ps(v_log1p_f32_fast(_mm256_andnot_ps(nan1, x1)), qnan, nan1));
                            _mm256_storeu_ps(d + i + 16, _mm256_blendv_ps(v_log1p_f32_fast(_mm256_andnot_ps(nan2, x2)), qnan, nan2));
                            _mm256_storeu_ps(d + i + 24, _mm256_blendv_ps(v_log1p_f32_fast(_mm256_andnot_ps(nan3, x3)), qnan, nan3));
                        } else {
                            _mm256_storeu_ps(d + i,      tensorplay::tpsleef::log1p(x0));
                            _mm256_storeu_ps(d + i + 8,  tensorplay::tpsleef::log1p(x1));
                            _mm256_storeu_ps(d + i + 16, tensorplay::tpsleef::log1p(x2));
                            _mm256_storeu_ps(d + i + 24, tensorplay::tpsleef::log1p(x3));
                        }
                    }
                }
            }
            for (; i + 8 <= n; i += 8) {
                _mm256_storeu_ps(d + i, tensorplay::tpsleef::log1p(_mm256_loadu_ps(s + i)));
            }
            break;
        }
        case VOp::Tanh:
            TP_F32_SIMPLE_LOOP_8(v_tanh_f32_rat(x));
            break;
        case VOp::Sigmoid: {
            const __m256 sig_lim = _mm256_set1_ps(87.0f);
            for (; i + 32 <= n; i += 32) {
                const __m256 x0 = _mm256_loadu_ps(s + i);
                const __m256 x1 = _mm256_loadu_ps(s + i + 8);
                const __m256 x2 = _mm256_loadu_ps(s + i + 16);
                const __m256 x3 = _mm256_loadu_ps(s + i + 24);
                const __m256 bad = _mm256_or_ps(
                    _mm256_or_ps(_mm256_cmp_ps(_mm256_andnot_ps(signbit, x0), sig_lim, _CMP_NLE_UQ),
                                 _mm256_cmp_ps(_mm256_andnot_ps(signbit, x1), sig_lim, _CMP_NLE_UQ)),
                    _mm256_or_ps(_mm256_cmp_ps(_mm256_andnot_ps(signbit, x2), sig_lim, _CMP_NLE_UQ),
                                 _mm256_cmp_ps(_mm256_andnot_ps(signbit, x3), sig_lim, _CMP_NLE_UQ)));
                if (_mm256_movemask_ps(bad) == 0) {
                    const __m256 y0 = v_sigmoid_f32_fast(x0, one, signbit);
                    const __m256 y1 = v_sigmoid_f32_fast(x1, one, signbit);
                    const __m256 y2 = v_sigmoid_f32_fast(x2, one, signbit);
                    const __m256 y3 = v_sigmoid_f32_fast(x3, one, signbit);
                    _mm256_storeu_ps(d + i,      y0);
                    _mm256_storeu_ps(d + i + 8,  y1);
                    _mm256_storeu_ps(d + i + 16, y2);
                    _mm256_storeu_ps(d + i + 24, y3);
                } else {
                    const __m256 y0 = v_sigmoid_f32(x0, one, signbit);
                    const __m256 y1 = v_sigmoid_f32(x1, one, signbit);
                    const __m256 y2 = v_sigmoid_f32(x2, one, signbit);
                    const __m256 y3 = v_sigmoid_f32(x3, one, signbit);
                    _mm256_storeu_ps(d + i,      y0);
                    _mm256_storeu_ps(d + i + 8,  y1);
                    _mm256_storeu_ps(d + i + 16, y2);
                    _mm256_storeu_ps(d + i + 24, y3);
                }
            }
            for (; i + 8 <= n; i += 8) {
                __m256 x = _mm256_loadu_ps(s + i);
                _mm256_storeu_ps(d + i, v_sigmoid_f32(x, one, signbit));
            }
            break;
        }
        case VOp::LogSigmoid: {
            const __m256 ls_lim = _mm256_set1_ps(87.0f);
            for (; i + 32 <= n; i += 32) {
                const __m256 x0 = _mm256_loadu_ps(s + i);
                const __m256 x1 = _mm256_loadu_ps(s + i + 8);
                const __m256 x2 = _mm256_loadu_ps(s + i + 16);
                const __m256 x3 = _mm256_loadu_ps(s + i + 24);
                const __m256 a0 = _mm256_andnot_ps(signbit, x0);
                const __m256 a1 = _mm256_andnot_ps(signbit, x1);
                const __m256 a2 = _mm256_andnot_ps(signbit, x2);
                const __m256 a3 = _mm256_andnot_ps(signbit, x3);
                const __m256 bad = _mm256_or_ps(
                    _mm256_or_ps(_mm256_cmp_ps(a0, ls_lim, _CMP_NLE_UQ),
                                 _mm256_cmp_ps(a1, ls_lim, _CMP_NLE_UQ)),
                    _mm256_or_ps(_mm256_cmp_ps(a2, ls_lim, _CMP_NLE_UQ),
                                 _mm256_cmp_ps(a3, ls_lim, _CMP_NLE_UQ)));
                if (_mm256_movemask_ps(bad) == 0) {
                    const __m256 y0 = _mm256_sub_ps(_mm256_min_ps(zero, x0), v_log1p_f32_fast(v_exp_f32_fast(_mm256_xor_ps(a0, signbit))));
                    const __m256 y1 = _mm256_sub_ps(_mm256_min_ps(zero, x1), v_log1p_f32_fast(v_exp_f32_fast(_mm256_xor_ps(a1, signbit))));
                    const __m256 y2 = _mm256_sub_ps(_mm256_min_ps(zero, x2), v_log1p_f32_fast(v_exp_f32_fast(_mm256_xor_ps(a2, signbit))));
                    const __m256 y3 = _mm256_sub_ps(_mm256_min_ps(zero, x3), v_log1p_f32_fast(v_exp_f32_fast(_mm256_xor_ps(a3, signbit))));
                    _mm256_storeu_ps(d + i,      y0);
                    _mm256_storeu_ps(d + i + 8,  y1);
                    _mm256_storeu_ps(d + i + 16, y2);
                    _mm256_storeu_ps(d + i + 24, y3);
                } else {
                    _mm256_storeu_ps(d + i,      _mm256_sub_ps(_mm256_min_ps(zero, x0), tensorplay::tpsleef::log1p(v_exp_f32_clamped(_mm256_xor_ps(a0, signbit)))));
                    _mm256_storeu_ps(d + i + 8,  _mm256_sub_ps(_mm256_min_ps(zero, x1), tensorplay::tpsleef::log1p(v_exp_f32_clamped(_mm256_xor_ps(a1, signbit)))));
                    _mm256_storeu_ps(d + i + 16, _mm256_sub_ps(_mm256_min_ps(zero, x2), tensorplay::tpsleef::log1p(v_exp_f32_clamped(_mm256_xor_ps(a2, signbit)))));
                    _mm256_storeu_ps(d + i + 24, _mm256_sub_ps(_mm256_min_ps(zero, x3), tensorplay::tpsleef::log1p(v_exp_f32_clamped(_mm256_xor_ps(a3, signbit)))));
                }
            }
            for (; i + 8 <= n; i += 8) {
                const __m256 x = _mm256_loadu_ps(s + i);
                const __m256 a = _mm256_andnot_ps(signbit, x);
                _mm256_storeu_ps(d + i, _mm256_sub_ps(_mm256_min_ps(zero, x),
                                                      tensorplay::tpsleef::log1p(v_exp_f32_clamped(_mm256_xor_ps(a, signbit)))));
            }
            break;
        }
        case VOp::GeluNone: {
            const __m256 glim = _mm256_set1_ps(2.15f);
            const int64_t n32 = n & ~int64_t(31);
            const int64_t step = backward ? -32 : 32;
            int64_t idx = backward ? (n32 - 32) : 0;
            for (int64_t rem = n32; rem > 0; rem -= 32, idx += step) {
                const __m256 x0 = _mm256_loadu_ps(s + idx);
                const __m256 x1 = _mm256_loadu_ps(s + idx + 8);
                const __m256 x2 = _mm256_loadu_ps(s + idx + 16);
                const __m256 x3 = _mm256_loadu_ps(s + idx + 24);
                const __m256 bad = _mm256_or_ps(
                    _mm256_or_ps(_mm256_cmp_ps(_mm256_andnot_ps(signbit, x0), glim, _CMP_NLE_UQ),
                                 _mm256_cmp_ps(_mm256_andnot_ps(signbit, x1), glim, _CMP_NLE_UQ)),
                    _mm256_or_ps(_mm256_cmp_ps(_mm256_andnot_ps(signbit, x2), glim, _CMP_NLE_UQ),
                                 _mm256_cmp_ps(_mm256_andnot_ps(signbit, x3), glim, _CMP_NLE_UQ)));
                if (__builtin_expect(_mm256_movemask_ps(bad) == 0, 1)) {
                    const __m256 y0 = v_gelu_none_f32_fast(x0);
                    const __m256 y1 = v_gelu_none_f32_fast(x1);
                    const __m256 y2 = v_gelu_none_f32_fast(x2);
                    const __m256 y3 = v_gelu_none_f32_fast(x3);
                    _mm256_storeu_ps(d + idx,      y0);
                    _mm256_storeu_ps(d + idx + 8,  y1);
                    _mm256_storeu_ps(d + idx + 16, y2);
                    _mm256_storeu_ps(d + idx + 24, y3);
                } else {
                    const __m256 y0 = v_gelu_none_f32(x0, one);
                    const __m256 y1 = v_gelu_none_f32(x1, one);
                    const __m256 y2 = v_gelu_none_f32(x2, one);
                    const __m256 y3 = v_gelu_none_f32(x3, one);
                    _mm256_storeu_ps(d + idx,      y0);
                    _mm256_storeu_ps(d + idx + 8,  y1);
                    _mm256_storeu_ps(d + idx + 16, y2);
                    _mm256_storeu_ps(d + idx + 24, y3);
                }
            }
            i = n32;
            for (; i + 8 <= n; i += 8) {
                _mm256_storeu_ps(d + i, v_gelu_none_f32(_mm256_loadu_ps(s + i), one));
            }
            break;
        }
        case VOp::GeluTanh:
            TP_F32_SIMPLE_LOOP_8(v_gelu_tanh_f32(x, one));
            break;
        case VOp::Lgamma:
            TP_F32_SIMPLE_LOOP_8(tensorplay::tpsleef::lgamma(x));
            break;
        case VOp::Sin: {
            const __m256 lim = _mm256_set1_ps(117.0f);
            const int64_t n32 = n & ~int64_t(31);
            const int64_t step = backward ? -32 : 32;
            int64_t idx = backward ? (n32 - 32) : 0;
            for (int64_t rem = n32; rem > 0; rem -= 32, idx += step) {
                const __m256 x0 = _mm256_loadu_ps(s + idx);
                const __m256 x1 = _mm256_loadu_ps(s + idx + 8);
                const __m256 x2 = _mm256_loadu_ps(s + idx + 16);
                const __m256 x3 = _mm256_loadu_ps(s + idx + 24);
                const __m256 bad = _mm256_or_ps(
                    _mm256_or_ps(_mm256_cmp_ps(_mm256_andnot_ps(signbit, x0), lim, _CMP_NLE_UQ),
                                 _mm256_cmp_ps(_mm256_andnot_ps(signbit, x1), lim, _CMP_NLE_UQ)),
                    _mm256_or_ps(_mm256_cmp_ps(_mm256_andnot_ps(signbit, x2), lim, _CMP_NLE_UQ),
                                 _mm256_cmp_ps(_mm256_andnot_ps(signbit, x3), lim, _CMP_NLE_UQ)));
                if (__builtin_expect(_mm256_movemask_ps(bad) == 0, 1)) {
                    _mm256_storeu_ps(d + idx,      v_sincos_f32_fast<false>(x0));
                    _mm256_storeu_ps(d + idx + 8,  v_sincos_f32_fast<false>(x1));
                    _mm256_storeu_ps(d + idx + 16, v_sincos_f32_fast<false>(x2));
                    _mm256_storeu_ps(d + idx + 24, v_sincos_f32_fast<false>(x3));
                } else {
                    _mm256_storeu_ps(d + idx,      tensorplay::tpsleef::sin(x0));
                    _mm256_storeu_ps(d + idx + 8,  tensorplay::tpsleef::sin(x1));
                    _mm256_storeu_ps(d + idx + 16, tensorplay::tpsleef::sin(x2));
                    _mm256_storeu_ps(d + idx + 24, tensorplay::tpsleef::sin(x3));
                }
            }
            i = n32;
            for (; i + 8 <= n; i += 8) {
                _mm256_storeu_ps(d + i, tensorplay::tpsleef::sin(_mm256_loadu_ps(s + i)));
            }
            break;
        }
        case VOp::Sinc:
            TP_F32_SIMPLE_LOOP_8(v_sinc_f32x8(x));
            break;
        case VOp::Cos: {
            const __m256 lim = _mm256_set1_ps(117.0f);
            const int64_t n32 = n & ~int64_t(31);
            const int64_t step = backward ? -32 : 32;
            int64_t idx = backward ? (n32 - 32) : 0;
            for (int64_t rem = n32; rem > 0; rem -= 32, idx += step) {
                const __m256 x0 = _mm256_loadu_ps(s + idx);
                const __m256 x1 = _mm256_loadu_ps(s + idx + 8);
                const __m256 x2 = _mm256_loadu_ps(s + idx + 16);
                const __m256 x3 = _mm256_loadu_ps(s + idx + 24);
                const __m256 bad = _mm256_or_ps(
                    _mm256_or_ps(_mm256_cmp_ps(_mm256_andnot_ps(signbit, x0), lim, _CMP_NLE_UQ),
                                 _mm256_cmp_ps(_mm256_andnot_ps(signbit, x1), lim, _CMP_NLE_UQ)),
                    _mm256_or_ps(_mm256_cmp_ps(_mm256_andnot_ps(signbit, x2), lim, _CMP_NLE_UQ),
                                 _mm256_cmp_ps(_mm256_andnot_ps(signbit, x3), lim, _CMP_NLE_UQ)));
                if (__builtin_expect(_mm256_movemask_ps(bad) == 0, 1)) {
                    _mm256_storeu_ps(d + idx,      v_sincos_f32_fast<true>(x0));
                    _mm256_storeu_ps(d + idx + 8,  v_sincos_f32_fast<true>(x1));
                    _mm256_storeu_ps(d + idx + 16, v_sincos_f32_fast<true>(x2));
                    _mm256_storeu_ps(d + idx + 24, v_sincos_f32_fast<true>(x3));
                } else {
                    _mm256_storeu_ps(d + idx,      tensorplay::tpsleef::cos(x0));
                    _mm256_storeu_ps(d + idx + 8,  tensorplay::tpsleef::cos(x1));
                    _mm256_storeu_ps(d + idx + 16, tensorplay::tpsleef::cos(x2));
                    _mm256_storeu_ps(d + idx + 24, tensorplay::tpsleef::cos(x3));
                }
            }
            i = n32;
            for (; i + 8 <= n; i += 8) {
                _mm256_storeu_ps(d + i, tensorplay::tpsleef::cos(_mm256_loadu_ps(s + i)));
            }
            break;
        }
        case VOp::ErfInv: {
            const __m256 five = _mm256_set1_ps(5.0f);
            const __m256 qnan = _mm256_set1_ps(std::numeric_limits<float>::quiet_NaN());
            const __m256 vinf = _mm256_set1_ps(INFINITY);
            const int64_t n32 = n & ~int64_t(31);
            const int64_t step = backward ? -32 : 32;
            int64_t idx = backward ? (n32 - 32) : 0;
            for (int64_t rem = n32; rem > 0; rem -= 32, idx += step) {
                const __m256 x0 = _mm256_loadu_ps(s + idx);
                const __m256 x1 = _mm256_loadu_ps(s + idx + 8);
                const __m256 x2 = _mm256_loadu_ps(s + idx + 16);
                const __m256 x3 = _mm256_loadu_ps(s + idx + 24);
                const __m256 ax0 = _mm256_andnot_ps(signbit, x0);
                const __m256 ax1 = _mm256_andnot_ps(signbit, x1);
                const __m256 ax2 = _mm256_andnot_ps(signbit, x2);
                const __m256 ax3 = _mm256_andnot_ps(signbit, x3);
                const __m256 in0 = _mm256_cmp_ps(ax0, one, _CMP_LT_OQ);
                const __m256 in1 = _mm256_cmp_ps(ax1, one, _CMP_LT_OQ);
                const __m256 in2 = _mm256_cmp_ps(ax2, one, _CMP_LT_OQ);
                const __m256 in3 = _mm256_cmp_ps(ax3, one, _CMP_LT_OQ);
                const __m256 all_in = _mm256_and_ps(_mm256_and_ps(in0, in1), _mm256_and_ps(in2, in3));
                if (__builtin_expect(_mm256_movemask_ps(all_in) == 0xff, 1)) {
                    // All 32 lanes strictly inside (-1, 1): fma(-x, x, 1) is exact
                    // without cancellation and guarantees a normal float in (0, 1].
                    const __m256 w0 = _mm256_xor_ps(v_log_f32_fast(_mm256_fnmadd_ps(x0, x0, one)), signbit);
                    const __m256 w1 = _mm256_xor_ps(v_log_f32_fast(_mm256_fnmadd_ps(x1, x1, one)), signbit);
                    const __m256 ge01 = _mm256_or_ps(_mm256_cmp_ps(w0, five, _CMP_GE_OQ),
                                                     _mm256_cmp_ps(w1, five, _CMP_GE_OQ));
                    if (__builtin_expect(_mm256_movemask_ps(ge01) == 0, 1)) {
                        _mm256_storeu_ps(d + idx,     v_erfinv_poly_lt5(x0, w0));
                        _mm256_storeu_ps(d + idx + 8, v_erfinv_poly_lt5(x1, w1));
                    } else {
                        _mm256_storeu_ps(d + idx,     _mm256_blendv_ps(v_erfinv_poly_lt5(x0, w0), v_erfinv_poly_ge5(x0, w0), _mm256_cmp_ps(w0, five, _CMP_GE_OQ)));
                        _mm256_storeu_ps(d + idx + 8, _mm256_blendv_ps(v_erfinv_poly_lt5(x1, w1), v_erfinv_poly_ge5(x1, w1), _mm256_cmp_ps(w1, five, _CMP_GE_OQ)));
                    }
                    const __m256 w2 = _mm256_xor_ps(v_log_f32_fast(_mm256_fnmadd_ps(x2, x2, one)), signbit);
                    const __m256 w3 = _mm256_xor_ps(v_log_f32_fast(_mm256_fnmadd_ps(x3, x3, one)), signbit);
                    const __m256 ge23 = _mm256_or_ps(_mm256_cmp_ps(w2, five, _CMP_GE_OQ),
                                                     _mm256_cmp_ps(w3, five, _CMP_GE_OQ));
                    if (__builtin_expect(_mm256_movemask_ps(ge23) == 0, 1)) {
                        _mm256_storeu_ps(d + idx + 16, v_erfinv_poly_lt5(x2, w2));
                        _mm256_storeu_ps(d + idx + 24, v_erfinv_poly_lt5(x3, w3));
                    } else {
                        _mm256_storeu_ps(d + idx + 16, _mm256_blendv_ps(v_erfinv_poly_lt5(x2, w2), v_erfinv_poly_ge5(x2, w2), _mm256_cmp_ps(w2, five, _CMP_GE_OQ)));
                        _mm256_storeu_ps(d + idx + 24, _mm256_blendv_ps(v_erfinv_poly_lt5(x3, w3), v_erfinv_poly_ge5(x3, w3), _mm256_cmp_ps(w3, five, _CMP_GE_OQ)));
                    }
                } else {
                    const __m256 sx0 = _mm256_and_ps(in0, x0);
                    const __m256 sx1 = _mm256_and_ps(in1, x1);
                    const __m256 sx2 = _mm256_and_ps(in2, x2);
                    const __m256 sx3 = _mm256_and_ps(in3, x3);
                    const __m256 w0 = _mm256_xor_ps(v_log_f32_fast(_mm256_fnmadd_ps(sx0, sx0, one)), signbit);
                    const __m256 w1 = _mm256_xor_ps(v_log_f32_fast(_mm256_fnmadd_ps(sx1, sx1, one)), signbit);
                    const __m256 w2 = _mm256_xor_ps(v_log_f32_fast(_mm256_fnmadd_ps(sx2, sx2, one)), signbit);
                    const __m256 w3 = _mm256_xor_ps(v_log_f32_fast(_mm256_fnmadd_ps(sx3, sx3, one)), signbit);
                    __m256 y0 = _mm256_blendv_ps(v_erfinv_poly_lt5(sx0, w0), v_erfinv_poly_ge5(sx0, w0), _mm256_cmp_ps(w0, five, _CMP_GE_OQ));
                    __m256 y1 = _mm256_blendv_ps(v_erfinv_poly_lt5(sx1, w1), v_erfinv_poly_ge5(sx1, w1), _mm256_cmp_ps(w1, five, _CMP_GE_OQ));
                    __m256 y2 = _mm256_blendv_ps(v_erfinv_poly_lt5(sx2, w2), v_erfinv_poly_ge5(sx2, w2), _mm256_cmp_ps(w2, five, _CMP_GE_OQ));
                    __m256 y3 = _mm256_blendv_ps(v_erfinv_poly_lt5(sx3, w3), v_erfinv_poly_ge5(sx3, w3), _mm256_cmp_ps(w3, five, _CMP_GE_OQ));
                    y0 = _mm256_blendv_ps(_mm256_blendv_ps(qnan, _mm256_or_ps(_mm256_and_ps(x0, signbit), vinf), _mm256_cmp_ps(ax0, one, _CMP_EQ_OQ)), y0, in0);
                    y1 = _mm256_blendv_ps(_mm256_blendv_ps(qnan, _mm256_or_ps(_mm256_and_ps(x1, signbit), vinf), _mm256_cmp_ps(ax1, one, _CMP_EQ_OQ)), y1, in1);
                    y2 = _mm256_blendv_ps(_mm256_blendv_ps(qnan, _mm256_or_ps(_mm256_and_ps(x2, signbit), vinf), _mm256_cmp_ps(ax2, one, _CMP_EQ_OQ)), y2, in2);
                    y3 = _mm256_blendv_ps(_mm256_blendv_ps(qnan, _mm256_or_ps(_mm256_and_ps(x3, signbit), vinf), _mm256_cmp_ps(ax3, one, _CMP_EQ_OQ)), y3, in3);
                    _mm256_storeu_ps(d + idx,      y0);
                    _mm256_storeu_ps(d + idx + 8,  y1);
                    _mm256_storeu_ps(d + idx + 16, y2);
                    _mm256_storeu_ps(d + idx + 24, y3);
                }
            }
            i = n32;
            break;
        }
        case VOp::Tan: {
            const __m256 limit = _mm256_set1_ps(1.0e6f);
            const __m256 cw_lim = _mm256_set1_ps(200.0f);
            const __m256 quarter_pi = _mm256_set1_ps(0.78539816339744830962f);
            for (; i + 32 <= n; i += 32) {
                const __m256 x0 = _mm256_loadu_ps(s + i);
                const __m256 x1 = _mm256_loadu_ps(s + i + 8);
                const __m256 x2 = _mm256_loadu_ps(s + i + 16);
                const __m256 x3 = _mm256_loadu_ps(s + i + 24);
                const __m256 a0 = _mm256_andnot_ps(signbit, x0);
                const __m256 a1 = _mm256_andnot_ps(signbit, x1);
                const __m256 a2 = _mm256_andnot_ps(signbit, x2);
                const __m256 a3 = _mm256_andnot_ps(signbit, x3);
                const __m256 bad_qpi = _mm256_or_ps(
                    _mm256_or_ps(_mm256_cmp_ps(a0, quarter_pi, _CMP_NLE_UQ),
                                 _mm256_cmp_ps(a1, quarter_pi, _CMP_NLE_UQ)),
                    _mm256_or_ps(_mm256_cmp_ps(a2, quarter_pi, _CMP_NLE_UQ),
                                 _mm256_cmp_ps(a3, quarter_pi, _CMP_NLE_UQ)));
                if (_mm256_movemask_ps(bad_qpi) == 0) {
                    const __m256 y0 = v_tan_poly_f32(x0);
                    const __m256 y1 = v_tan_poly_f32(x1);
                    const __m256 y2 = v_tan_poly_f32(x2);
                    const __m256 y3 = v_tan_poly_f32(x3);
                    _mm256_storeu_ps(d + i,      y0);
                    _mm256_storeu_ps(d + i + 8,  y1);
                    _mm256_storeu_ps(d + i + 16, y2);
                    _mm256_storeu_ps(d + i + 24, y3);
                    continue;
                }
                const __m256 bad_cw = _mm256_or_ps(
                    _mm256_or_ps(_mm256_cmp_ps(a0, cw_lim, _CMP_NLE_UQ),
                                 _mm256_cmp_ps(a1, cw_lim, _CMP_NLE_UQ)),
                    _mm256_or_ps(_mm256_cmp_ps(a2, cw_lim, _CMP_NLE_UQ),
                                 _mm256_cmp_ps(a3, cw_lim, _CMP_NLE_UQ)));
                if (_mm256_movemask_ps(bad_cw) == 0) {
                    const __m256 y0 = v_tan_cw_f32(x0);
                    const __m256 y1 = v_tan_cw_f32(x1);
                    const __m256 y2 = v_tan_cw_f32(x2);
                    const __m256 y3 = v_tan_cw_f32(x3);
                    _mm256_storeu_ps(d + i,      y0);
                    _mm256_storeu_ps(d + i + 8,  y1);
                    _mm256_storeu_ps(d + i + 16, y2);
                    _mm256_storeu_ps(d + i + 24, y3);
                    continue;
                }
                const __m256 bad_lim = _mm256_or_ps(
                    _mm256_or_ps(_mm256_cmp_ps(a0, limit, _CMP_NLE_UQ),
                                 _mm256_cmp_ps(a1, limit, _CMP_NLE_UQ)),
                    _mm256_or_ps(_mm256_cmp_ps(a2, limit, _CMP_NLE_UQ),
                                 _mm256_cmp_ps(a3, limit, _CMP_NLE_UQ)));
                if (_mm256_movemask_ps(bad_lim) == 0) {
                    _mm256_storeu_ps(d + i,      v_tan_f32(x0));
                    _mm256_storeu_ps(d + i + 8,  v_tan_f32(x1));
                    _mm256_storeu_ps(d + i + 16, v_tan_f32(x2));
                    _mm256_storeu_ps(d + i + 24, v_tan_f32(x3));
                } else {
                    _mm256_storeu_ps(d + i,      tensorplay::tpsleef::tan(x0));
                    _mm256_storeu_ps(d + i + 8,  tensorplay::tpsleef::tan(x1));
                    _mm256_storeu_ps(d + i + 16, tensorplay::tpsleef::tan(x2));
                    _mm256_storeu_ps(d + i + 24, tensorplay::tpsleef::tan(x3));
                }
            }
            for (; i + 8 <= n; i += 8) {
                _mm256_storeu_ps(d + i, tensorplay::tpsleef::tan(_mm256_loadu_ps(s + i)));
            }
            break;
        }
        case VOp::Asin:
            TP_F32_SIMPLE_LOOP_8(v_asin_f32(x));
            break;
        case VOp::Acos:
            TP_F32_SIMPLE_LOOP_8(v_acos_f32(x));
            break;
        case VOp::Atan:
            TP_F32_SIMPLE_LOOP_8(v_atan_f32(x));
            break;
        case VOp::Atanh: {
            const __m256 lim = _mm256_set1_ps(0.9999f);
            const __m256 half = _mm256_set1_ps(0.5f);
            for (; i + 32 <= n; i += 32) {
                const __m256 x0 = _mm256_loadu_ps(s + i);
                const __m256 x1 = _mm256_loadu_ps(s + i + 8);
                const __m256 x2 = _mm256_loadu_ps(s + i + 16);
                const __m256 x3 = _mm256_loadu_ps(s + i + 24);
                const __m256 a0 = _mm256_andnot_ps(signbit, x0);
                const __m256 a1 = _mm256_andnot_ps(signbit, x1);
                const __m256 a2 = _mm256_andnot_ps(signbit, x2);
                const __m256 a3 = _mm256_andnot_ps(signbit, x3);
                const __m256 bad = _mm256_or_ps(
                    _mm256_or_ps(_mm256_cmp_ps(a0, lim, _CMP_NLT_UQ),
                                 _mm256_cmp_ps(a1, lim, _CMP_NLT_UQ)),
                    _mm256_or_ps(_mm256_cmp_ps(a2, lim, _CMP_NLT_UQ),
                                 _mm256_cmp_ps(a3, lim, _CMP_NLT_UQ)));
                if (_mm256_movemask_ps(bad) == 0) {
                    const __m256 t0 = _mm256_div_ps(_mm256_add_ps(a0, a0), _mm256_sub_ps(one, a0));
                    const __m256 t1 = _mm256_div_ps(_mm256_add_ps(a1, a1), _mm256_sub_ps(one, a1));
                    const __m256 t2 = _mm256_div_ps(_mm256_add_ps(a2, a2), _mm256_sub_ps(one, a2));
                    const __m256 t3 = _mm256_div_ps(_mm256_add_ps(a3, a3), _mm256_sub_ps(one, a3));
                    _mm256_storeu_ps(d + i,      _mm256_or_ps(_mm256_mul_ps(half, v_log1p_f32_fast(t0)), _mm256_and_ps(signbit, x0)));
                    _mm256_storeu_ps(d + i + 8,  _mm256_or_ps(_mm256_mul_ps(half, v_log1p_f32_fast(t1)), _mm256_and_ps(signbit, x1)));
                    _mm256_storeu_ps(d + i + 16, _mm256_or_ps(_mm256_mul_ps(half, v_log1p_f32_fast(t2)), _mm256_and_ps(signbit, x2)));
                    _mm256_storeu_ps(d + i + 24, _mm256_or_ps(_mm256_mul_ps(half, v_log1p_f32_fast(t3)), _mm256_and_ps(signbit, x3)));
                } else {
                    _mm256_storeu_ps(d + i,      tensorplay::tpsleef::atanh(x0));
                    _mm256_storeu_ps(d + i + 8,  tensorplay::tpsleef::atanh(x1));
                    _mm256_storeu_ps(d + i + 16, tensorplay::tpsleef::atanh(x2));
                    _mm256_storeu_ps(d + i + 24, tensorplay::tpsleef::atanh(x3));
                }
            }
            for (; i + 8 <= n; i += 8) {
                _mm256_storeu_ps(d + i, tensorplay::tpsleef::atanh(_mm256_loadu_ps(s + i)));
            }
            break;
        }
        case VOp::Erf:
            TP_F32_SIMPLE_LOOP_8(v_erf_f32_rat(x));
            break;
        case VOp::Erfc: {
            // |x| <= 9 keeps -x*x above the short exp chain's floor.
            const __m256 limit = _mm256_set1_ps(9.0f);
            for (; i + 32 <= n; i += 32) {
                __m256 x0 = _mm256_loadu_ps(s + i);
                __m256 x1 = _mm256_loadu_ps(s + i + 8);
                __m256 x2 = _mm256_loadu_ps(s + i + 16);
                __m256 x3 = _mm256_loadu_ps(s + i + 24);
                __m256 bad = _mm256_or_ps(
                    _mm256_or_ps(
                        _mm256_cmp_ps(_mm256_andnot_ps(signbit, x0), limit, _CMP_NLE_UQ),
                        _mm256_cmp_ps(_mm256_andnot_ps(signbit, x1), limit, _CMP_NLE_UQ)),
                    _mm256_or_ps(
                        _mm256_cmp_ps(_mm256_andnot_ps(signbit, x2), limit, _CMP_NLE_UQ),
                        _mm256_cmp_ps(_mm256_andnot_ps(signbit, x3), limit, _CMP_NLE_UQ)));
                if (_mm256_movemask_ps(bad) == 0) {
                    const __m256 y0 = v_erfc_f32_fast(x0);
                    const __m256 y1 = v_erfc_f32_fast(x1);
                    const __m256 y2 = v_erfc_f32_fast(x2);
                    const __m256 y3 = v_erfc_f32_fast(x3);
                    _mm256_storeu_ps(d + i, y0);
                    _mm256_storeu_ps(d + i + 8, y1);
                    _mm256_storeu_ps(d + i + 16, y2);
                    _mm256_storeu_ps(d + i + 24, y3);
                } else {
                    _mm256_storeu_ps(d + i, tensorplay::tpsleef::erfc(x0));
                    _mm256_storeu_ps(d + i + 8, tensorplay::tpsleef::erfc(x1));
                    _mm256_storeu_ps(d + i + 16, tensorplay::tpsleef::erfc(x2));
                    _mm256_storeu_ps(d + i + 24, tensorplay::tpsleef::erfc(x3));
                }
            }
            for (; i + 8 <= n; i += 8) {
                _mm256_storeu_ps(d + i, tensorplay::tpsleef::erfc(_mm256_loadu_ps(s + i)));
            }
            break;
        }
        case VOp::Silu: {
            const __m256 silu_lim = _mm256_set1_ps(87.0f);
            for (; i + 32 <= n; i += 32) {
                const __m256 x0 = _mm256_loadu_ps(s + i);
                const __m256 x1 = _mm256_loadu_ps(s + i + 8);
                const __m256 x2 = _mm256_loadu_ps(s + i + 16);
                const __m256 x3 = _mm256_loadu_ps(s + i + 24);
                const __m256 bad = _mm256_or_ps(
                    _mm256_or_ps(_mm256_cmp_ps(_mm256_andnot_ps(signbit, x0), silu_lim, _CMP_NLE_UQ),
                                 _mm256_cmp_ps(_mm256_andnot_ps(signbit, x1), silu_lim, _CMP_NLE_UQ)),
                    _mm256_or_ps(_mm256_cmp_ps(_mm256_andnot_ps(signbit, x2), silu_lim, _CMP_NLE_UQ),
                                 _mm256_cmp_ps(_mm256_andnot_ps(signbit, x3), silu_lim, _CMP_NLE_UQ)));
                if (_mm256_movemask_ps(bad) == 0) {
                    const __m256 y0 = _mm256_mul_ps(x0, v_sigmoid_f32_fast(x0, one, signbit));
                    const __m256 y1 = _mm256_mul_ps(x1, v_sigmoid_f32_fast(x1, one, signbit));
                    const __m256 y2 = _mm256_mul_ps(x2, v_sigmoid_f32_fast(x2, one, signbit));
                    const __m256 y3 = _mm256_mul_ps(x3, v_sigmoid_f32_fast(x3, one, signbit));
                    _mm256_storeu_ps(d + i,      y0);
                    _mm256_storeu_ps(d + i + 8,  y1);
                    _mm256_storeu_ps(d + i + 16, y2);
                    _mm256_storeu_ps(d + i + 24, y3);
                } else {
                    _mm256_storeu_ps(d + i,      _mm256_div_ps(x0, _mm256_add_ps(one, v_exp_f32_clamped(_mm256_xor_ps(x0, signbit)))));
                    _mm256_storeu_ps(d + i + 8,  _mm256_div_ps(x1, _mm256_add_ps(one, v_exp_f32_clamped(_mm256_xor_ps(x1, signbit)))));
                    _mm256_storeu_ps(d + i + 16, _mm256_div_ps(x2, _mm256_add_ps(one, v_exp_f32_clamped(_mm256_xor_ps(x2, signbit)))));
                    _mm256_storeu_ps(d + i + 24, _mm256_div_ps(x3, _mm256_add_ps(one, v_exp_f32_clamped(_mm256_xor_ps(x3, signbit)))));
                }
            }
            for (; i + 8 <= n; i += 8) {
                __m256 x = _mm256_loadu_ps(s + i);
                _mm256_storeu_ps(d + i, _mm256_div_ps(
                    x, _mm256_add_ps(one, v_exp_f32_clamped(_mm256_xor_ps(x, signbit)))));
            }
            break;
        }
        case VOp::Selu: {
            const __m256 lambda = _mm256_set1_ps(static_cast<float>(1.0507009873554804934193349852946));
            const __m256 alphalambda = _mm256_set1_ps(static_cast<float>(1.6732632423543772848170429916717 * 1.0507009873554804934193349852946));
            TP_F32_SIMPLE_LOOP_8(_mm256_blendv_ps(
                _mm256_mul_ps(alphalambda, v_expm1_f32(x)),
                _mm256_mul_ps(x, lambda), _mm256_cmp_ps(x, zero, _CMP_GT_OQ)));
            break;
        }
        case VOp::Mish: {
            const __m256 mish_lo = _mm256_set1_ps(-87.0f);
            const __m256 mish_hi = _mm256_set1_ps(20.0f);
            for (; i + 32 <= n; i += 32) {
                const __m256 x0 = _mm256_loadu_ps(s + i);
                const __m256 x1 = _mm256_loadu_ps(s + i + 8);
                const __m256 x2 = _mm256_loadu_ps(s + i + 16);
                const __m256 x3 = _mm256_loadu_ps(s + i + 24);
                const __m256 bad = _mm256_or_ps(
                    _mm256_or_ps(_mm256_cmp_ps(x0, mish_lo, _CMP_NGE_UQ),
                                 _mm256_cmp_ps(x0, mish_hi, _CMP_NLE_UQ)),
                    _mm256_or_ps(_mm256_cmp_ps(x1, mish_lo, _CMP_NGE_UQ),
                                 _mm256_cmp_ps(x1, mish_hi, _CMP_NLE_UQ)));
                const __m256 bad2 = _mm256_or_ps(bad, _mm256_or_ps(
                    _mm256_or_ps(_mm256_cmp_ps(x2, mish_lo, _CMP_NGE_UQ),
                                 _mm256_cmp_ps(x2, mish_hi, _CMP_NLE_UQ)),
                    _mm256_or_ps(_mm256_cmp_ps(x3, mish_lo, _CMP_NGE_UQ),
                                 _mm256_cmp_ps(x3, mish_hi, _CMP_NLE_UQ))));
                if (_mm256_movemask_ps(bad2) == 0) {
                    const __m256 y0 = _mm256_mul_ps(x0, v_tanh_f32_rat(v_log_f32_fast(_mm256_add_ps(one, v_exp_f32_fast(x0)))));
                    const __m256 y1 = _mm256_mul_ps(x1, v_tanh_f32_rat(v_log_f32_fast(_mm256_add_ps(one, v_exp_f32_fast(x1)))));
                    const __m256 y2 = _mm256_mul_ps(x2, v_tanh_f32_rat(v_log_f32_fast(_mm256_add_ps(one, v_exp_f32_fast(x2)))));
                    const __m256 y3 = _mm256_mul_ps(x3, v_tanh_f32_rat(v_log_f32_fast(_mm256_add_ps(one, v_exp_f32_fast(x3)))));
                    _mm256_storeu_ps(d + i,      y0);
                    _mm256_storeu_ps(d + i + 8,  y1);
                    _mm256_storeu_ps(d + i + 16, y2);
                    _mm256_storeu_ps(d + i + 24, y3);
                } else {
                    _mm256_storeu_ps(d + i,      _mm256_mul_ps(x0, v_tanh_f32_rat(v_log_f32(_mm256_add_ps(one, v_exp_f32_clamped(x0))))));
                    _mm256_storeu_ps(d + i + 8,  _mm256_mul_ps(x1, v_tanh_f32_rat(v_log_f32(_mm256_add_ps(one, v_exp_f32_clamped(x1))))));
                    _mm256_storeu_ps(d + i + 16, _mm256_mul_ps(x2, v_tanh_f32_rat(v_log_f32(_mm256_add_ps(one, v_exp_f32_clamped(x2))))));
                    _mm256_storeu_ps(d + i + 24, _mm256_mul_ps(x3, v_tanh_f32_rat(v_log_f32(_mm256_add_ps(one, v_exp_f32_clamped(x3))))));
                }
            }
            for (; i + 8 <= n; i += 8) {
                __m256 x = _mm256_loadu_ps(s + i);
                _mm256_storeu_ps(d + i, _mm256_mul_ps(
                    x, v_tanh_f32_rat(v_log_f32(_mm256_add_ps(one, v_exp_f32_clamped(x))))));
            }
            break;
        }
        default:
            for (; i + 8 <= n; i += 8) {
                __m256 x = _mm256_loadu_ps(s + i);
                _mm256_storeu_ps(d + i, apply_f32(op, prm, x));
            }
            break;
    }
#undef TP_F32_SIMPLE_LOOP_8
    for (; i < n; ++i) d[i] = scalar_apply(op, prm, s[i]);
}

__attribute__((target("avx2,fma"), always_inline))
inline __m256d v_elu_f64(__m256d negcoef, __m256d poscoef, __m256d negipt, __m256d x) {
    const __m256d zero = _mm256_setzero_pd();
    __m256d scaled = _mm256_mul_pd(x, negipt);
    __m256d neg = _mm256_mul_pd(tensorplay::tpsleef::expm1(scaled), negcoef);
    __m256d pos = _mm256_mul_pd(x, poscoef);
    return _mm256_blendv_pd(neg, pos, _mm256_cmp_pd(x, zero, _CMP_GE_OQ));
}


// exp on double lanes.  The argument loses k*ln2 in two parts, so the reduced
// argument keeps the bits a single subtraction would round away, and the
// series is a degree-12 fit over [-ln2/2, ln2/2] with a relative error of
// 6e-20.  The scale is applied as two half exponents: both halves stay normal
// for every k, so a result that lands in the subnormal range is rounded once,
// by the final multiply.

enum class LogBase64 { E, Two, Ten };

constexpr double log_base_scale64(LogBase64 base) {
    return base == LogBase64::Two ? 1.4426950408889634074
         : base == LogBase64::Ten ? 0.43429448190325182765
                                  : 1.0;
}

// log on double lanes.  The mantissa is folded into [sqrt(1/2), sqrt(2)) and
// its logarithm comes from the atanh series in s = (m-1)/(m+1): |s| <= 0.1716,
// so the series splits into the leading 2s plus a correction of at most 3.4e-3
// of it, and only the final add rounds at the result's own magnitude.  The
// exponent term is split in two so that e*ln2 stays exact.
template <LogBase64 Base>
__attribute__((target("avx2,fma"), always_inline))
inline __m256d v_log_f64(__m256d x) {
    const __m256d one = _mm256_set1_pd(1.0);
    const __m256d zero = _mm256_setzero_pd();
    const __m256d signbit = _mm256_set1_pd(-0.0);
    const __m256d ax = _mm256_andnot_pd(signbit, x);
    const __m256d den = _mm256_cmp_pd(ax, _mm256_set1_pd(0x1p-1022), _CMP_LT_OQ);
    const __m256d xs = _mm256_mul_pd(
        x, _mm256_blendv_pd(one, _mm256_set1_pd(0x1p54), den));
    const __m256i bits = _mm256_and_si256(_mm256_castpd_si256(xs),
                                          _mm256_set1_epi64x(0x7FFFFFFFFFFFFFFFLL));
    // The biased exponent is spliced into the low bits of 2^52, so one
    // subtraction removes both the bias and the exponent offset.
    __m256d e = _mm256_sub_pd(
        _mm256_castsi256_pd(_mm256_or_si256(
            _mm256_srli_epi64(bits, 52), _mm256_set1_epi64x(0x4330000000000000LL))),
        _mm256_set1_pd(0x1.00000000003ffp52));
    e = _mm256_sub_pd(e, _mm256_and_pd(den, _mm256_set1_pd(54.0)));
    __m256d m = _mm256_castsi256_pd(_mm256_or_si256(
        _mm256_and_si256(bits, _mm256_set1_epi64x(0x000FFFFFFFFFFFFFLL)),
        _mm256_set1_epi64x(0x3FF0000000000000LL)));
    const __m256d big = _mm256_cmp_pd(m, _mm256_set1_pd(1.4142135623730951),
                                      _CMP_GT_OQ);
    m = _mm256_blendv_pd(m, _mm256_mul_pd(m, _mm256_set1_pd(0.5)), big);
    e = _mm256_add_pd(e, _mm256_and_pd(big, one));
    const __m256d s = _mm256_div_pd(_mm256_sub_pd(m, one), _mm256_add_pd(m, one));
    const __m256d y = _mm256_mul_pd(s, s);
    __m256d q = _mm256_set1_pd(2.0 / 23.0);
    q = _mm256_fmadd_pd(q, y, _mm256_set1_pd(2.0 / 21.0));
    q = _mm256_fmadd_pd(q, y, _mm256_set1_pd(2.0 / 19.0));
    q = _mm256_fmadd_pd(q, y, _mm256_set1_pd(2.0 / 17.0));
    q = _mm256_fmadd_pd(q, y, _mm256_set1_pd(2.0 / 15.0));
    q = _mm256_fmadd_pd(q, y, _mm256_set1_pd(2.0 / 13.0));
    q = _mm256_fmadd_pd(q, y, _mm256_set1_pd(2.0 / 11.0));
    q = _mm256_fmadd_pd(q, y, _mm256_set1_pd(2.0 / 9.0));
    q = _mm256_fmadd_pd(q, y, _mm256_set1_pd(2.0 / 7.0));
    q = _mm256_fmadd_pd(q, y, _mm256_set1_pd(2.0 / 5.0));
    q = _mm256_fmadd_pd(q, y, _mm256_set1_pd(2.0 / 3.0));
    constexpr double kScale = log_base_scale64(Base);
    const __m256d lead = _mm256_mul_pd(s, _mm256_set1_pd(2.0 * kScale));
    const __m256d corr = _mm256_mul_pd(
        _mm256_mul_pd(s, y), _mm256_mul_pd(q, _mm256_set1_pd(kScale)));
    const __m256d logm = _mm256_add_pd(lead, corr);
    __m256d r;
    if constexpr (Base == LogBase64::Two) {
        r = _mm256_add_pd(e, logm);
    } else if constexpr (Base == LogBase64::Ten) {
        r = _mm256_fmadd_pd(e, _mm256_set1_pd(0x1.3441350900000p-2),
                            _mm256_fmadd_pd(e, _mm256_set1_pd(0x1.ef3fde623e256p-35), logm));
    } else {
        r = _mm256_fmadd_pd(e, _mm256_set1_pd(0x1.62e42fef00000p-1),
                            _mm256_fmadd_pd(e, _mm256_set1_pd(0x1.473de6af278edp-34), logm));
    }
    const __m256d inf = _mm256_castsi256_pd(_mm256_set1_epi64x(0x7FF0000000000000LL));
    const __m256d nan = _mm256_castsi256_pd(_mm256_set1_epi64x(0x7FF8000000000000LL));
    // A NaN carries mantissa bits that decode as an ordinary fraction, so the
    // unordered case is folded into the same test as the negative one.
    r = _mm256_blendv_pd(r, nan, _mm256_cmp_pd(x, zero, _CMP_NGT_UQ));
    r = _mm256_blendv_pd(r, _mm256_xor_pd(inf, signbit),
                         _mm256_cmp_pd(x, zero, _CMP_EQ_OQ));
    r = _mm256_blendv_pd(r, inf, _mm256_cmp_pd(x, inf, _CMP_EQ_OQ));
    return r;
}


// The complementary error function on double lanes.  Below |x| = 1 the
// complement comes straight from the odd series in x^2 -- a degree-12 fit over
// y in [0, 1] with a relative error of 1.4e-19 -- and above it the tail is
// exp(-x^2) times a smooth factor in u = 1/x.  One polynomial cannot hold that
// factor over the whole tail: it is fitted per octave of x, three degree-14
// pieces over u in [1/2, 1], [1/4, 1/2] and [1/27, 1/4], each evaluated in its
// own [-1, 1] variable and each accurate to 2e-16.  The square's rounding is
// carried into the exponential, without which the decay loses its low bits
// once x^2 is large enough for the rounding to move the exponent.
__attribute__((target("avx2,fma"), always_inline))
inline __m256d v_erfc_tail_f64(__m256d ax) {
    const __m256d one = _mm256_set1_pd(1.0);
    const __m256d signbit = _mm256_set1_pd(-0.0);
    const __m256d sq = _mm256_mul_pd(ax, ax);
    // inf - inf would be a NaN, so the correction is masked off far outside
    // the range where the rounding of x^2 can still move the result.
    const __m256d sq_err = _mm256_and_pd(
        _mm256_fnmadd_pd(ax, ax, sq),
        _mm256_cmp_pd(ax, _mm256_set1_pd(1.0e100), _CMP_LT_OQ));
    __m256d decay = v_exp_f64(_mm256_xor_pd(sq, signbit));
    decay = _mm256_fmadd_pd(decay, sq_err, decay);
    const __m256d u = _mm256_div_pd(one, ax);

    __m256d t = _mm256_fmadd_pd(u, _mm256_set1_pd(9.391304347826086),
                                _mm256_set1_pd(-1.3478260869565217));
    __m256d q3 = _mm256_set1_pd(1.270557215101025e-12);
    q3 = _mm256_fmadd_pd(q3, t, _mm256_set1_pd(-1.8649648578977482e-12));
    q3 = _mm256_fmadd_pd(q3, t, _mm256_set1_pd(-2.3103889145888251e-11));
    q3 = _mm256_fmadd_pd(q3, t, _mm256_set1_pd(1.244198439894267e-10));
    q3 = _mm256_fmadd_pd(q3, t, _mm256_set1_pd(1.7271541321439504e-11));
    q3 = _mm256_fmadd_pd(q3, t, _mm256_set1_pd(-3.2425988759683361e-09));
    q3 = _mm256_fmadd_pd(q3, t, _mm256_set1_pd(1.3829296143901666e-08));
    q3 = _mm256_fmadd_pd(q3, t, _mm256_set1_pd(4.0439111789263601e-08));
    q3 = _mm256_fmadd_pd(q3, t, _mm256_set1_pd(-6.8591402601231557e-07));
    q3 = _mm256_fmadd_pd(q3, t, _mm256_set1_pd(1.5388279071976929e-06));
    q3 = _mm256_fmadd_pd(q3, t, _mm256_set1_pd(2.7903843311676303e-05));
    q3 = _mm256_fmadd_pd(q3, t, _mm256_set1_pd(-0.00025153621852648002));
    q3 = _mm256_fmadd_pd(q3, t, _mm256_set1_pd(-0.0012489683856544268));
    q3 = _mm256_fmadd_pd(q3, t, _mm256_set1_pd(0.058308884888871725));
    q3 = _mm256_fmadd_pd(q3, t, _mm256_set1_pd(0.080162269439375572));

    t = _mm256_fmadd_pd(u, _mm256_set1_pd(8.0), _mm256_set1_pd(-3.0));
    __m256d q2 = _mm256_set1_pd(4.5993232822733419e-14);
    q2 = _mm256_fmadd_pd(q2, t, _mm256_set1_pd(-1.1795930729809297e-12));
    q2 = _mm256_fmadd_pd(q2, t, _mm256_set1_pd(8.4940707554143757e-12));
    q2 = _mm256_fmadd_pd(q2, t, _mm256_set1_pd(-3.0655432410488974e-11));
    q2 = _mm256_fmadd_pd(q2, t, _mm256_set1_pd(-3.5305885227141051e-11));
    q2 = _mm256_fmadd_pd(q2, t, _mm256_set1_pd(1.4900161035285428e-09));
    q2 = _mm256_fmadd_pd(q2, t, _mm256_set1_pd(-1.2197543406237606e-08));
    q2 = _mm256_fmadd_pd(q2, t, _mm256_set1_pd(4.7855642561464015e-08));
    q2 = _mm256_fmadd_pd(q2, t, _mm256_set1_pd(1.365005441045398e-07));
    q2 = _mm256_fmadd_pd(q2, t, _mm256_set1_pd(-3.9813218669108685e-06));
    q2 = _mm256_fmadd_pd(q2, t, _mm256_set1_pd(3.2632400276842944e-05));
    q2 = _mm256_fmadd_pd(q2, t, _mm256_set1_pd(-4.9930615067898893e-05));
    q2 = _mm256_fmadd_pd(q2, t, _mm256_set1_pd(-0.0029078207025937937));
    q2 = _mm256_fmadd_pd(q2, t, _mm256_set1_pd(0.059251971965833344));
    q2 = _mm256_fmadd_pd(q2, t, _mm256_set1_pd(0.19907263099386563));

    t = _mm256_fmadd_pd(u, _mm256_set1_pd(4.0), _mm256_set1_pd(-3.0));
    __m256d q1 = _mm256_set1_pd(-1.1457539506950107e-11);
    q1 = _mm256_fmadd_pd(q1, t, _mm256_set1_pd(8.9711182438166595e-11));
    q1 = _mm256_fmadd_pd(q1, t, _mm256_set1_pd(-4.4142424933497509e-10));
    q1 = _mm256_fmadd_pd(q1, t, _mm256_set1_pd(1.6867660545836935e-09));
    q1 = _mm256_fmadd_pd(q1, t, _mm256_set1_pd(-4.1926104260693363e-09));
    q1 = _mm256_fmadd_pd(q1, t, _mm256_set1_pd(-3.9729628449742441e-09));
    q1 = _mm256_fmadd_pd(q1, t, _mm256_set1_pd(1.3591667276429934e-07));
    q1 = _mm256_fmadd_pd(q1, t, _mm256_set1_pd(-1.0800984559415769e-06));
    q1 = _mm256_fmadd_pd(q1, t, _mm256_set1_pd(5.8840374634930062e-06));
    q1 = _mm256_fmadd_pd(q1, t, _mm256_set1_pd(-2.1678901569770582e-05));
    q1 = _mm256_fmadd_pd(q1, t, _mm256_set1_pd(9.5464777288133952e-06));
    q1 = _mm256_fmadd_pd(q1, t, _mm256_set1_pd(0.00077449644430332043));
    q1 = _mm256_fmadd_pd(q1, t, _mm256_set1_pd(-0.0096606295821218147));
    q1 = _mm256_fmadd_pd(q1, t, _mm256_set1_pd(0.085342214674858641));
    q1 = _mm256_fmadd_pd(q1, t, _mm256_set1_pd(0.35113469402890529));

    __m256d q = _mm256_blendv_pd(
        q3, q2, _mm256_cmp_pd(u, _mm256_set1_pd(0.25), _CMP_GE_OQ));
    q = _mm256_blendv_pd(
        q, q1, _mm256_cmp_pd(u, _mm256_set1_pd(0.5), _CMP_GE_OQ));
    return _mm256_mul_pd(decay, q);
}

__attribute__((target("avx2,fma"), always_inline))
inline __m256d v_erfc_f64(__m256d x) {
    const __m256d one = _mm256_set1_pd(1.0);
    const __m256d signbit = _mm256_set1_pd(-0.0);
    const __m256d ax = _mm256_andnot_pd(signbit, x);
    // The series is fitted in t = 2x^2 - 1 over [-1, 1].
    const __m256d t = _mm256_fmadd_pd(
        _mm256_mul_pd(x, x), _mm256_set1_pd(2.0), _mm256_set1_pd(-1.0));
    __m256d p = _mm256_set1_pd(1.4543887079465116e-14);
    p = _mm256_fmadd_pd(p, t, _mm256_set1_pd(-3.8078824063194953e-13));
    p = _mm256_fmadd_pd(p, t, _mm256_set1_pd(9.167619596865806e-12));
    p = _mm256_fmadd_pd(p, t, _mm256_set1_pd(-2.0352284058157691e-10));
    p = _mm256_fmadd_pd(p, t, _mm256_set1_pd(4.1158005832081488e-09));
    p = _mm256_fmadd_pd(p, t, _mm256_set1_pd(-7.5115692865917272e-08));
    p = _mm256_fmadd_pd(p, t, _mm256_set1_pd(1.223382738359897e-06));
    p = _mm256_fmadd_pd(p, t, _mm256_set1_pd(-1.7537169441124866e-05));
    p = _mm256_fmadd_pd(p, t, _mm256_set1_pd(0.00021751715604159932));
    p = _mm256_fmadd_pd(p, t, _mm256_set1_pd(-0.0022854855611441132));
    p = _mm256_fmadd_pd(p, t, _mm256_set1_pd(0.019852496688983708));
    p = _mm256_fmadd_pd(p, t, _mm256_set1_pd(-0.14053608902271711));
    p = _mm256_fmadd_pd(p, t, _mm256_set1_pd(0.96546873866986727));
    const __m256d near = _mm256_fnmadd_pd(x, p, one);
    const __m256d tail = v_erfc_tail_f64(ax);
    __m256d r = _mm256_blendv_pd(
        tail, near, _mm256_cmp_pd(ax, one, _CMP_LE_OQ));
    r = _mm256_blendv_pd(
        r, _mm256_sub_pd(_mm256_set1_pd(2.0), tail),
        _mm256_cmp_pd(x, _mm256_set1_pd(-1.0), _CMP_LT_OQ));
    // The tail is a product of a zero decay and a signed factor, so the value
    // at +inf would otherwise come back as a negative zero.
    return _mm256_add_pd(r, _mm256_setzero_pd());
}

// erf on double lanes.  Up to 2 the quotient erf(x)/x is a degree-17 fit in
// t = x^2/2 - 1, a form with no subtraction in it, so the relative accuracy of
// the series survives to the result.  Past 2 the same quotient is reached
// through the complement, taken as the reciprocal of a degree-19 fit of
// erfc(x)^(-1/16) raised to the sixteenth power: four squarings stand in for
// the exponential and its argument reduction, and the fitted factor only spans
// 1.4 to 11 over the range.  The input is clamped at 6, where the complement is
// already below half an ulp of one, so every lane past it answers exactly 1.
// A NaN passes the clamp untouched because it is the second operand, which is
// the one the minimum instruction returns when either side is unordered.
__attribute__((target("avx2,fma"), always_inline))
inline __m256d v_erf_f64(__m256d x) {
    const __m256d one = _mm256_set1_pd(1.0);
    const __m256d signbit = _mm256_set1_pd(-0.0);
    const __m256d ax = _mm256_andnot_pd(signbit, x);
    const __m256d t = _mm256_fmadd_pd(_mm256_mul_pd(ax, ax),
                                      _mm256_set1_pd(0.5), _mm256_set1_pd(-1.0));
    __m256d p = _mm256_set1_pd(-1.88741637439674822e-12);
    p = _mm256_fmadd_pd(p, t, _mm256_set1_pd(1.72188581554841830e-11));
    p = _mm256_fmadd_pd(p, t, _mm256_set1_pd(-1.40155406333159304e-10));
    p = _mm256_fmadd_pd(p, t, _mm256_set1_pd(1.13316117879612726e-09));
    p = _mm256_fmadd_pd(p, t, _mm256_set1_pd(-8.61766514420579149e-09));
    p = _mm256_fmadd_pd(p, t, _mm256_set1_pd(6.11973590542225037e-08));
    p = _mm256_fmadd_pd(p, t, _mm256_set1_pd(-4.04509494736763476e-07));
    p = _mm256_fmadd_pd(p, t, _mm256_set1_pd(2.47580105876321681e-06));
    p = _mm256_fmadd_pd(p, t, _mm256_set1_pd(-1.39462737275972513e-05));
    p = _mm256_fmadd_pd(p, t, _mm256_set1_pd(7.18010087814341700e-05));
    p = _mm256_fmadd_pd(p, t, _mm256_set1_pd(-3.35143533529314627e-04));
    p = _mm256_fmadd_pd(p, t, _mm256_set1_pd(1.40509142358536342e-03));
    p = _mm256_fmadd_pd(p, t, _mm256_set1_pd(-5.23487583615802731e-03));
    p = _mm256_fmadd_pd(p, t, _mm256_set1_pd(1.71283445718231446e-02));
    p = _mm256_fmadd_pd(p, t, _mm256_set1_pd(-4.86627774491550924e-02));
    p = _mm256_fmadd_pd(p, t, _mm256_set1_pd(1.19479138609851626e-01));
    p = _mm256_fmadd_pd(p, t, _mm256_set1_pd(-2.61111860931245388e-01));
    p = _mm256_fmadd_pd(p, t, _mm256_set1_pd(6.74933236039655049e-01));
    const __m256d near = _mm256_mul_pd(x, p);
    const __m256d ac = _mm256_min_pd(_mm256_set1_pd(6.0), ax);
    const __m256d tf = _mm256_mul_pd(_mm256_sub_pd(ac, _mm256_set1_pd(4.0)),
                                     _mm256_set1_pd(0.5));
    __m256d q = _mm256_set1_pd(1.03838257208176768e-09);
    q = _mm256_fmadd_pd(q, tf, _mm256_set1_pd(5.71343613323906640e-09));
    q = _mm256_fmadd_pd(q, tf, _mm256_set1_pd(2.39829938878930770e-08));
    q = _mm256_fmadd_pd(q, tf, _mm256_set1_pd(1.20093813619575749e-07));
    q = _mm256_fmadd_pd(q, tf, _mm256_set1_pd(5.85482141133101655e-07));
    q = _mm256_fmadd_pd(q, tf, _mm256_set1_pd(2.71759705131416074e-06));
    q = _mm256_fmadd_pd(q, tf, _mm256_set1_pd(1.20931192017991857e-05));
    q = _mm256_fmadd_pd(q, tf, _mm256_set1_pd(5.15683245066669922e-05));
    q = _mm256_fmadd_pd(q, tf, _mm256_set1_pd(2.10250621946793831e-04));
    q = _mm256_fmadd_pd(q, tf, _mm256_set1_pd(8.13158231721587362e-04));
    q = _mm256_fmadd_pd(q, tf, _mm256_set1_pd(2.98004904880838986e-03));
    q = _mm256_fmadd_pd(q, tf, _mm256_set1_pd(1.02438853513442570e-02));
    q = _mm256_fmadd_pd(q, tf, _mm256_set1_pd(3.28915725965540015e-02));
    q = _mm256_fmadd_pd(q, tf, _mm256_set1_pd(9.74006074349214185e-02));
    q = _mm256_fmadd_pd(q, tf, _mm256_set1_pd(2.62969278706932041e-01));
    q = _mm256_fmadd_pd(q, tf, _mm256_set1_pd(6.36422385744002450e-01));
    q = _mm256_fmadd_pd(q, tf, _mm256_set1_pd(1.33680714216341312e+00));
    q = _mm256_fmadd_pd(q, tf, _mm256_set1_pd(2.38025074259940705e+00));
    q = _mm256_fmadd_pd(q, tf, _mm256_set1_pd(3.16880692459380864e+00));
    q = _mm256_fmadd_pd(q, tf, _mm256_set1_pd(3.07786490674295621e+00));
    __m256d rr = _mm256_div_pd(one, q);
    rr = _mm256_mul_pd(rr, rr);
    rr = _mm256_mul_pd(rr, rr);
    rr = _mm256_mul_pd(rr, rr);
    rr = _mm256_mul_pd(rr, rr);
    const __m256d far = _mm256_sub_pd(one, rr);
    const __m256d r = _mm256_blendv_pd(
        far, near, _mm256_cmp_pd(ax, _mm256_set1_pd(2.0), _CMP_LE_OQ));
    return _mm256_or_pd(r, _mm256_and_pd(x, signbit));
}

// tanh on double lanes.  Below 0.5 the odd series in x^2 answers directly --
// a degree-11 fit over x^2 in [0, 0.25] with a relative error of 6e-20 -- and
// above it 1 - 2/(exp(2|x|)+1) has no cancellation left to lose.  Both are
// evaluated and blended, which costs one exp more than a branch and keeps the
// lanes independent.

// acosh on double lanes, repaired where the library kernel's formula leaves
// the double range.  It needs sqrt(x*x - 1), and the square overflows past
// 1e154; the product there is so far above the discarded -1 that
// log(x) + log(2) is the answer to within a rounding of the logarithm.
__attribute__((target("avx2,fma"), always_inline))
inline __m256d v_acosh_f64x4(__m256d x) {
    const __m256d r = tensorplay::tpsleef::acosh(x);
    const __m256d big = _mm256_cmp_pd(x, _mm256_set1_pd(1e154), _CMP_GE_OQ);
    if (_mm256_movemask_pd(big) == 0) return r;
    const __m256d fixed =
        _mm256_add_pd(tensorplay::tpsleef::log(x),
                      _mm256_set1_pd(0.693147180559945309417232121458176568));
    return _mm256_blendv_pd(r, fixed, big);
}

// entr on double lanes; see the float twin for the per-lane selection.
__attribute__((target("avx2,fma"), always_inline))
inline __m256d v_entr_f64(__m256d x) {
    const __m256d zero = _mm256_setzero_pd();
    const __m256d r = _mm256_mul_pd(_mm256_xor_pd(x, _mm256_set1_pd(-0.0)),
                                    v_log_f64<LogBase64::E>(x));
    __m256d out = _mm256_blendv_pd(_mm256_set1_pd(-INFINITY), zero,
                                   _mm256_cmp_pd(x, zero, _CMP_EQ_OQ));
    out = _mm256_blendv_pd(out, r, _mm256_cmp_pd(x, zero, _CMP_GT_OQ));
    return _mm256_blendv_pd(out, x, _mm256_cmp_pd(x, x, _CMP_UNORD_Q));
}

__attribute__((target("avx2,fma"), always_inline))
inline __m256d apply_f64(VOp op, VParams prm, __m256d x) {
    const __m256d one = _mm256_set1_pd(1.0);
    const __m256d zero = _mm256_setzero_pd();
    const __m256d signbit = _mm256_set1_pd(-0.0);
    switch (op) {
        case VOp::Abs: return _mm256_andnot_pd(signbit, x);
        case VOp::Neg: return _mm256_xor_pd(x, signbit);
        case VOp::Sign: {
            __m256d pos = _mm256_and_pd(_mm256_cmp_pd(x, zero, _CMP_GT_OQ), one);
            __m256d neg = _mm256_and_pd(_mm256_cmp_pd(x, zero, _CMP_LT_OQ), one);
            return _mm256_sub_pd(pos, neg);
        }
        case VOp::Square: return _mm256_mul_pd(x, x);
        case VOp::Reciprocal: return _mm256_div_pd(one, x);
        case VOp::Sqrt: return _mm256_sqrt_pd(x);
        case VOp::Rsqrt: return _mm256_div_pd(one, _mm256_sqrt_pd(x));
        case VOp::Floor: return _mm256_floor_pd(x);
        case VOp::Ceil: return _mm256_ceil_pd(x);
        case VOp::Trunc: return _mm256_round_pd(x, _MM_FROUND_TO_ZERO | _MM_FROUND_NO_EXC);
        case VOp::Round: return _mm256_round_pd(x, _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC);
        case VOp::Frac: return _mm256_sub_pd(x, _mm256_round_pd(x, _MM_FROUND_TO_ZERO | _MM_FROUND_NO_EXC));
        case VOp::Relu: return _mm256_max_pd(zero, x);
        case VOp::Exp: return v_exp_f64(x);
        case VOp::Exp2: return tensorplay::tpsleef::exp2(x);
        case VOp::Expm1: return tensorplay::tpsleef::expm1(x);
        case VOp::Log: return v_log_f64<LogBase64::E>(x);
        case VOp::Entr: return v_entr_f64(x);
        case VOp::Log2: return v_log_f64<LogBase64::Two>(x);
        case VOp::Log10: return v_log_f64<LogBase64::Ten>(x);
        case VOp::Log1p: return tensorplay::tpsleef::log1p(x);
        case VOp::Sin: return tensorplay::tpsleef::sin(x);
        case VOp::Cos: return tensorplay::tpsleef::cos(x);
        case VOp::Tan: return tensorplay::tpsleef::tan(x);
        case VOp::Asin: return tensorplay::tpsleef::asin(x);
        case VOp::Acos: return tensorplay::tpsleef::acos(x);
        case VOp::Atan: return tensorplay::tpsleef::atan(x);
        case VOp::Sinh: return tensorplay::tpsleef::sinh(x);
        case VOp::Cosh: return tensorplay::tpsleef::cosh(x);
        case VOp::Tanh: return v_tanh_f64(x);
        case VOp::Asinh: return tensorplay::tpsleef::asinh(x);
        case VOp::Acosh: return v_acosh_f64x4(x);
        case VOp::Atanh: return tensorplay::tpsleef::atanh(x);
        case VOp::Erf: return v_erf_f64(x);
        case VOp::Erfc: return v_erfc_f64(x);
        case VOp::Lgamma: return tensorplay::tpsleef::lgamma(x);
        case VOp::Sigmoid:
            return _mm256_div_pd(one, _mm256_add_pd(one, v_exp_f64(_mm256_xor_pd(x, signbit))));
        case VOp::GeluNone: {
            const __m256d kAlpha = _mm256_set1_pd(0.70710678118654752440);
            __m256d cdf = _mm256_add_pd(one, v_erf_f64(_mm256_mul_pd(kAlpha, x)));
            return _mm256_mul_pd(_mm256_mul_pd(_mm256_set1_pd(0.5), x), cdf);
        }
        case VOp::GeluTanh: {
            const __m256d kBeta = _mm256_set1_pd(1.41421356237309504880 * 1.12837916709551257390 * 0.5);
            const __m256d kKappa = _mm256_set1_pd(0.044715);
            __m256d x_cube = _mm256_mul_pd(_mm256_mul_pd(x, x), x);
            __m256d inner = _mm256_mul_pd(kBeta, _mm256_add_pd(x, _mm256_mul_pd(kKappa, x_cube)));
            __m256d cdf = _mm256_add_pd(one, v_tanh_f64(inner));
            return _mm256_mul_pd(_mm256_mul_pd(_mm256_set1_pd(0.5), x), cdf);
        }
        case VOp::Silu: {
            __m256d den = _mm256_add_pd(one, v_exp_f64(_mm256_xor_pd(x, signbit)));
            return _mm256_div_pd(x, den);
        }
        case VOp::Mish: {
            __m256d sp = v_log_f64<LogBase64::E>(_mm256_add_pd(one, v_exp_f64(x)));
            return _mm256_mul_pd(x, v_tanh_f64(sp));
        }
        case VOp::Selu: {
            const __m256d lambda = _mm256_set1_pd(1.0507009873554804934193349852946);
            const __m256d alphalambda = _mm256_set1_pd(1.6732632423543772848170429916717 * 1.0507009873554804934193349852946);
            __m256d pos = _mm256_mul_pd(x, lambda);
            __m256d neg = _mm256_mul_pd(alphalambda, tensorplay::tpsleef::expm1(x));
            return _mm256_blendv_pd(neg, pos, _mm256_cmp_pd(x, zero, _CMP_GT_OQ));
        }
        case VOp::Elu:
            return v_elu_f64(_mm256_set1_pd(prm.p0), _mm256_set1_pd(prm.p1),
                             _mm256_set1_pd(prm.p2), x);
        case VOp::Softplus:
            return v_softplus_f64(_mm256_set1_pd(prm.p0), _mm256_set1_pd(prm.p1), x);
        case VOp::Hardswish: {
            const __m256d three = _mm256_set1_pd(3.0);
            const __m256d six = _mm256_set1_pd(6.0);
            __m256d y = _mm256_add_pd(x, three);
            y = _mm256_min_pd(six, _mm256_max_pd(zero, y));
            return _mm256_div_pd(_mm256_mul_pd(x, y), six);
        }
        case VOp::Hardsigmoid: {
            const __m256d three = _mm256_set1_pd(3.0);
            const __m256d six = _mm256_set1_pd(6.0);
            __m256d y = _mm256_add_pd(x, three);
            y = _mm256_min_pd(six, _mm256_max_pd(zero, y));
            return _mm256_div_pd(y, six);
        }
        case VOp::LeakyRelu: {
            const __m256d slope = _mm256_set1_pd(prm.p0);
            __m256d neg = _mm256_mul_pd(slope, x);
            return _mm256_blendv_pd(x, neg, _mm256_cmp_pd(x, _mm256_setzero_pd(), _CMP_LT_OQ));
        }
        case VOp::Softshrink: {
            const __m256d zero = _mm256_setzero_pd();
            const __m256d lam = _mm256_set1_pd(prm.p0);
            const __m256d nan_lanes = _mm256_cmp_pd(x, x, _CMP_UNORD_Q);
            const __m256d hi = _mm256_blendv_pd(
                _mm256_mul_pd(x, zero), _mm256_sub_pd(x, lam),
                _mm256_or_pd(_mm256_cmp_pd(x, lam, _CMP_GT_OQ), nan_lanes));
            return _mm256_blendv_pd(
                hi, _mm256_add_pd(x, lam),
                _mm256_or_pd(_mm256_cmp_pd(x, _mm256_sub_pd(zero, lam), _CMP_LT_OQ),
                             nan_lanes));
        }
        case VOp::Threshold: {
            const __m256d thr = _mm256_set1_pd(prm.p0);
            const __m256d val = _mm256_set1_pd(prm.p1);
            return _mm256_blendv_pd(x, val, _mm256_cmp_pd(x, thr, _CMP_LE_OQ));
        }
        case VOp::Hardshrink: {
            const __m256d zero = _mm256_setzero_pd();
            const __m256d lam = _mm256_set1_pd(prm.p0);
            return _mm256_blendv_pd(
                x, zero,
                _mm256_and_pd(_mm256_cmp_pd(x, _mm256_sub_pd(zero, lam), _CMP_GE_OQ),
                              _mm256_cmp_pd(x, lam, _CMP_LE_OQ)));
        }
        case VOp::Hardtanh: {
            const __m256d lo = _mm256_set1_pd(prm.p0);
            const __m256d hi = _mm256_set1_pd(prm.p1);
            return _mm256_min_pd(hi, _mm256_max_pd(lo, x));
        }
        case VOp::Relu6:
            return _mm256_min_pd(_mm256_set1_pd(6.0), _mm256_max_pd(zero, x));
        default: return x;
    }
}

#define TP_F64_SIMPLE_LOOP_4(EXPR)                                        \
    {                                                                     \
        for (; i + 16 <= n; i += 16) {                                    \
            __m256d x = _mm256_loadu_pd(s + i);                           \
            _mm256_storeu_pd(d + i, (EXPR));                              \
            x = _mm256_loadu_pd(s + i + 4);                               \
            _mm256_storeu_pd(d + i + 4, (EXPR));                          \
            x = _mm256_loadu_pd(s + i + 8);                               \
            _mm256_storeu_pd(d + i + 8, (EXPR));                          \
            x = _mm256_loadu_pd(s + i + 12);                              \
            _mm256_storeu_pd(d + i + 12, (EXPR));                         \
        }                                                                 \
        for (; i + 4 <= n; i += 4) {                                      \
            __m256d x = _mm256_loadu_pd(s + i);                           \
            _mm256_storeu_pd(d + i, (EXPR));                              \
        }                                                                 \
    }

__attribute__((target("avx2,fma"), noinline))
static void f64_chunk_avx2(VOp op, VParams prm, const double* src, double* dst, int64_t b, int64_t e) {
    const double* s = src + b;
    double* d = dst + b;
    const int64_t n = e - b;
    const __m256d one = _mm256_set1_pd(1.0);
    const __m256d zero = _mm256_setzero_pd();
    const __m256d signbit = _mm256_set1_pd(-0.0);
    int64_t i = 0;
    switch (op) {
        case VOp::Abs:
            TP_F64_SIMPLE_LOOP_4(_mm256_andnot_pd(signbit, x));
            break;
        case VOp::Neg:
            TP_F64_SIMPLE_LOOP_4(_mm256_xor_pd(x, signbit));
            break;
        case VOp::Sign:
            TP_F64_SIMPLE_LOOP_4(
                _mm256_sub_pd(_mm256_and_pd(_mm256_cmp_pd(x, zero, _CMP_GT_OQ), one),
                              _mm256_and_pd(_mm256_cmp_pd(x, zero, _CMP_LT_OQ), one)));
            break;
        case VOp::Square:
            TP_F64_SIMPLE_LOOP_4(_mm256_mul_pd(x, x));
            break;
        case VOp::Reciprocal:
            TP_F64_SIMPLE_LOOP_4(_mm256_div_pd(one, x));
            break;
        case VOp::Sqrt:
            TP_F64_SIMPLE_LOOP_4(_mm256_sqrt_pd(x));
            break;
        case VOp::Rsqrt:
            TP_F64_SIMPLE_LOOP_4(_mm256_div_pd(one, _mm256_sqrt_pd(x)));
            break;
        case VOp::Floor:
            TP_F64_SIMPLE_LOOP_4(_mm256_floor_pd(x));
            break;
        case VOp::Ceil:
            TP_F64_SIMPLE_LOOP_4(_mm256_ceil_pd(x));
            break;
        case VOp::Trunc:
            TP_F64_SIMPLE_LOOP_4(_mm256_round_pd(x, _MM_FROUND_TO_ZERO | _MM_FROUND_NO_EXC));
            break;
        case VOp::Round:
            TP_F64_SIMPLE_LOOP_4(_mm256_round_pd(x, _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC));
            break;
        case VOp::Frac:
            TP_F64_SIMPLE_LOOP_4(
                _mm256_sub_pd(x, _mm256_round_pd(x, _MM_FROUND_TO_ZERO | _MM_FROUND_NO_EXC)));
            break;
        case VOp::Relu:
            TP_F64_SIMPLE_LOOP_4(_mm256_max_pd(zero, x));
            break;
        case VOp::Hardtanh: {
            const __m256d lo = _mm256_set1_pd(prm.p0);
            const __m256d hi = _mm256_set1_pd(prm.p1);
            TP_F64_SIMPLE_LOOP_4(_mm256_min_pd(hi, _mm256_max_pd(lo, x)));
            break;
        }
        case VOp::Elu: {
            const __m256d negcoef = _mm256_set1_pd(prm.p0); // alpha*scale
            const __m256d poscoef = _mm256_set1_pd(prm.p1); // scale
            const __m256d negipt = _mm256_set1_pd(prm.p2);  // input_scale
            for (; i + 4 <= n; i += 4) {
                __m256d x = _mm256_loadu_pd(s + i);
                _mm256_storeu_pd(d + i, v_elu_f64(negcoef, poscoef, negipt, x));
            }
            break;
        }
        case VOp::Softplus: {
            const __m256d beta = _mm256_set1_pd(prm.p0);
            const __m256d threshold = _mm256_set1_pd(prm.p1);
            for (; i + 4 <= n; i += 4) {
                __m256d x = _mm256_loadu_pd(s + i);
                _mm256_storeu_pd(d + i, v_softplus_f64(beta, threshold, x));
            }
            break;
        }
        case VOp::Exp:
            TP_F64_SIMPLE_LOOP_4(v_exp_f64(x));
            break;
        case VOp::Expm1:
            TP_F64_SIMPLE_LOOP_4(tensorplay::tpsleef::expm1(x));
            break;
        case VOp::Entr:
            TP_F64_SIMPLE_LOOP_4(v_entr_f64(x));
            break;
        case VOp::Log:
            TP_F64_SIMPLE_LOOP_4(v_log_f64<LogBase64::E>(x));
            break;
        case VOp::Log1p:
            TP_F64_SIMPLE_LOOP_4(tensorplay::tpsleef::log1p(x));
            break;
        case VOp::Log2:
            TP_F64_SIMPLE_LOOP_4(v_log_f64<LogBase64::Two>(x));
            break;
        case VOp::Log10:
            TP_F64_SIMPLE_LOOP_4(v_log_f64<LogBase64::Ten>(x));
            break;
        case VOp::Tanh:
            TP_F64_SIMPLE_LOOP_4(v_tanh_f64(x));
            break;
        case VOp::Sigmoid:
            TP_F64_SIMPLE_LOOP_4(_mm256_div_pd(
                one, _mm256_add_pd(one, v_exp_f64(_mm256_xor_pd(x, signbit)))));
            break;
        case VOp::Silu:
            TP_F64_SIMPLE_LOOP_4(_mm256_div_pd(
                x, _mm256_add_pd(one, v_exp_f64(_mm256_xor_pd(x, signbit)))));
            break;
        case VOp::Mish:
            TP_F64_SIMPLE_LOOP_4(_mm256_mul_pd(
                x, v_tanh_f64(v_log_f64<LogBase64::E>(
                       _mm256_add_pd(one, v_exp_f64(x))))));
            break;
        case VOp::GeluNone: {
            const __m256d kAlpha = _mm256_set1_pd(0.70710678118654752440);
            const __m256d half = _mm256_set1_pd(0.5);
            TP_F64_SIMPLE_LOOP_4(_mm256_mul_pd(
                _mm256_mul_pd(half, x),
                _mm256_add_pd(one, v_erf_f64(_mm256_mul_pd(kAlpha, x)))));
            break;
        }
        case VOp::GeluTanh: {
            const __m256d kBeta = _mm256_set1_pd(1.41421356237309504880 * 1.12837916709551257390 * 0.5);
            const __m256d kKappa = _mm256_set1_pd(0.044715);
            const __m256d half = _mm256_set1_pd(0.5);
            TP_F64_SIMPLE_LOOP_4(_mm256_mul_pd(
                _mm256_mul_pd(half, x),
                _mm256_add_pd(one, v_tanh_f64(_mm256_mul_pd(
                    kBeta, _mm256_add_pd(x, _mm256_mul_pd(kKappa, _mm256_mul_pd(_mm256_mul_pd(x, x), x))))))));
            break;
        }
        case VOp::Sin:
            TP_F64_SIMPLE_LOOP_4(tensorplay::tpsleef::sin(x));
            break;
        case VOp::Sinc:
            TP_F64_SIMPLE_LOOP_4(v_sinc_f64x4(x));
            break;
        case VOp::Cos:
            TP_F64_SIMPLE_LOOP_4(tensorplay::tpsleef::cos(x));
            break;
        case VOp::Tan:
            TP_F64_SIMPLE_LOOP_4(tensorplay::tpsleef::tan(x));
            break;
        case VOp::Asin:
            TP_F64_SIMPLE_LOOP_4(tensorplay::tpsleef::asin(x));
            break;
        case VOp::Acos:
            TP_F64_SIMPLE_LOOP_4(tensorplay::tpsleef::acos(x));
            break;
        case VOp::Atan:
            TP_F64_SIMPLE_LOOP_4(tensorplay::tpsleef::atan(x));
            break;
        case VOp::Erf:
            TP_F64_SIMPLE_LOOP_4(v_erf_f64(x));
            break;
        case VOp::Erfc:
            TP_F64_SIMPLE_LOOP_4(v_erfc_f64(x));
            break;
        case VOp::Relu6:
            TP_F64_SIMPLE_LOOP_4(_mm256_min_pd(_mm256_set1_pd(6.0), _mm256_max_pd(zero, x)));
            break;
        case VOp::LeakyRelu: {
            const __m256d slope = _mm256_set1_pd(prm.p0);
            TP_F64_SIMPLE_LOOP_4(_mm256_blendv_pd(x, _mm256_mul_pd(slope, x),
                                                  _mm256_cmp_pd(x, zero, _CMP_LT_OQ)));
            break;
        }
        case VOp::Hardswish: {
            const __m256d three = _mm256_set1_pd(3.0);
            const __m256d six = _mm256_set1_pd(6.0);
            TP_F64_SIMPLE_LOOP_4(_mm256_div_pd(
                _mm256_mul_pd(x, _mm256_min_pd(six, _mm256_max_pd(zero, _mm256_add_pd(x, three)))), six));
            break;
        }
        case VOp::Hardsigmoid: {
            const __m256d three = _mm256_set1_pd(3.0);
            const __m256d six = _mm256_set1_pd(6.0);
            TP_F64_SIMPLE_LOOP_4(_mm256_div_pd(
                _mm256_min_pd(six, _mm256_max_pd(zero, _mm256_add_pd(x, three))), six));
            break;
        }
        default:
            for (; i + 4 <= n; i += 4) {
                __m256d x = _mm256_loadu_pd(s + i);
                _mm256_storeu_pd(d + i, apply_f64(op, prm, x));
            }
            break;
    }
#undef TP_F64_SIMPLE_LOOP_4
    for (; i < n; ++i) d[i] = scalar_apply(op, prm, s[i]);
}

// Reduced-precision dtypes widen to f32, run the same kernels, narrow back.
// One chunk-wide branch for the parameterised ops, as for float32: a double
// load, a narrowing convert and a broadcast per vector sit on the same ports
// as the convert pair, and there they cost more than the arithmetic they feed.
//
// Four vectors are in flight per iteration.  The widening convert, the
// narrowing convert and most transcendental steps share one execution port,
// and each element walks the whole widen-compute-narrow chain before the next
// one starts, so a single stream leaves that port idle between steps.  Four
// independent streams keep it busy, which is worth more here than the extra
// registers.
#define TP_HALF_STEP(EXPR, OFF)                                            \
    {                                                                      \
        __m256 x = _mm256_cvtph_ps(_mm_loadu_si128(                        \
            reinterpret_cast<const __m128i*>(src + (OFF))));               \
        _mm_storeu_si128(reinterpret_cast<__m128i*>(dst + (OFF)),          \
                         _mm256_cvtps_ph((EXPR),                           \
                                         _MM_FROUND_TO_NEAREST_INT));      \
    }

#define TP_HALF_CHUNK_8(EXPR)                                              \
    {                                                                      \
        for (; i + 32 <= n; i += 32) {                                     \
            TP_HALF_STEP(EXPR, i)                                          \
            TP_HALF_STEP(EXPR, i + 8)                                      \
            TP_HALF_STEP(EXPR, i + 16)                                     \
            TP_HALF_STEP(EXPR, i + 24)                                     \
        }                                                                  \
        for (; i + 8 <= n; i += 8) {                                       \
            TP_HALF_STEP(EXPR, i)                                          \
        }                                                                  \
    }

// Sign-only maps work on the encoding itself: one 256-bit register holds
// sixteen lanes, so half the load/store traffic and none of the convert
// pair the widen-compute-narrow walk pays.
#define TP_HALF_RAW16(EXPR, OFF)                                           \
    {                                                                      \
        __m256i x = _mm256_loadu_si256(                                    \
            reinterpret_cast<const __m256i*>(src + (OFF)));                \
        _mm256_storeu_si256(reinterpret_cast<__m256i*>(dst + (OFF)),       \
                            (EXPR));                                       \
    }

#define TP_HALF_BITS16(EXPR)                                               \
    {                                                                      \
        for (; i + 64 <= n; i += 64) {                                     \
            TP_HALF_RAW16(EXPR, i)                                         \
            TP_HALF_RAW16(EXPR, i + 16)                                    \
            TP_HALF_RAW16(EXPR, i + 32)                                    \
            TP_HALF_RAW16(EXPR, i + 48)                                    \
        }                                                                  \
        for (; i + 16 <= n; i += 16) {                                     \
            TP_HALF_RAW16(EXPR, i)                                         \
        }                                                                  \
    }

// One formula per op lives in apply_f32; calling it with a constant op folds
// its dispatch away, so neither the whole switch nor the register pressure of
// its widest case reaches the element loop.  The transcendentals and the
// composites built on them take this route; the one-instruction maps are
// cheaper left in the shared loop, where a duplicated case costs more than
// the dispatch it would remove.
#define TP_HALF_CONST_OP(OP)                                               \
    case VOp::OP:                                                          \
        TP_HALF_CHUNK_8(apply_f32(VOp::OP, prm, x))                        \
        break;

// The maps without their own case keep one loop, in its own function: the
// shared dispatch then sits in a small body instead of inside the switch
// below, where the register pressure of every other case reaches it.
__attribute__((target("avx2,fma,f16c"), noinline))
static void half_generic_walk(VOp op, VParams prm, const uint16_t* src,
                              uint16_t* dst, int64_t n) {
    int64_t i = 0;
    TP_HALF_CHUNK_8(apply_f32(op, prm, x))
    for (; i < n; ++i) {
        float xf = _cvtsh_ss(src[i]);
        dst[i] = _cvtss_sh(scalar_apply(op, prm, xf), _MM_FROUND_TO_NEAREST_INT);
    }
}

__attribute__((target("avx2,fma,f16c"), noinline))
static void half_chunk_avx2(VOp op, VParams prm, const uint16_t* src, uint16_t* dst, int64_t b, int64_t e) {
    src += b;
    dst += b;
    int64_t n = e - b;
    int64_t i = 0;
    switch (op) {
        // Cheap maps carry their own case so the dispatch stays outside the
        // walk: a generic per-step call would put the whole op switch, with
        // its register-pressure spill, inside the loop body.
        case VOp::Abs:
            TP_HALF_BITS16(_mm256_and_si256(x, _mm256_set1_epi16(0x7fff)));
            break;
        case VOp::Neg:
            TP_HALF_BITS16(_mm256_xor_si256(
                x, _mm256_set1_epi16(static_cast<short>(0x8000))));
            break;
        case VOp::Reciprocal:
            TP_HALF_CHUNK_8(_mm256_div_ps(_mm256_set1_ps(1.0f), x))
            break;
        case VOp::Exp2:
            TP_HALF_CHUNK_8(tensorplay::tpsleef::exp2(x))
            break;
        case VOp::Sinc:
            TP_HALF_CHUNK_8(v_sinc_f32x8(x))
            break;
        case VOp::Hardtanh: {
            const __m256 lo = _mm256_set1_ps(static_cast<float>(prm.p0));
            const __m256 hi = _mm256_set1_ps(static_cast<float>(prm.p1));
            TP_HALF_CHUNK_8(_mm256_min_ps(hi, _mm256_max_ps(lo, x)))
            break;
        }
        case VOp::LeakyRelu: {
            const __m256 zero = _mm256_setzero_ps();
            const __m256 slope = _mm256_set1_ps(static_cast<float>(prm.p0));
            TP_HALF_CHUNK_8(_mm256_blendv_ps(
                x, _mm256_mul_ps(slope, x), _mm256_cmp_ps(x, zero, _CMP_LT_OQ)))
            break;
        }
        case VOp::Softshrink: {
            const __m256 zero = _mm256_setzero_ps();
            const __m256 lam = _mm256_set1_ps(static_cast<float>(prm.p0));
            // Every reference to the per-step vector lives inside the chunk
            // expression: the macro declares its own operand per step.
            TP_HALF_CHUNK_8(_mm256_blendv_ps(
                _mm256_blendv_ps(
                    _mm256_mul_ps(x, zero), _mm256_sub_ps(x, lam),
                    _mm256_or_ps(_mm256_cmp_ps(x, lam, _CMP_GT_OQ),
                                 _mm256_cmp_ps(x, x, _CMP_UNORD_Q))),
                _mm256_add_ps(x, lam),
                _mm256_or_ps(_mm256_cmp_ps(x, _mm256_sub_ps(zero, lam), _CMP_LT_OQ),
                             _mm256_cmp_ps(x, x, _CMP_UNORD_Q))))
            break;
        }
        case VOp::Threshold: {
            const __m256 thr = _mm256_set1_ps(static_cast<float>(prm.p0));
            const __m256 val = _mm256_set1_ps(static_cast<float>(prm.p1));
            TP_HALF_CHUNK_8(_mm256_blendv_ps(x, val, _mm256_cmp_ps(x, thr, _CMP_LE_OQ)))
            break;
        }
        case VOp::Hardshrink: {
            const __m256 zero = _mm256_setzero_ps();
            const __m256 lam = _mm256_set1_ps(static_cast<float>(prm.p0));
            TP_HALF_CHUNK_8(_mm256_blendv_ps(
                x, zero,
                _mm256_and_ps(_mm256_cmp_ps(x, _mm256_sub_ps(zero, lam), _CMP_GE_OQ),
                              _mm256_cmp_ps(x, lam, _CMP_LE_OQ))))
            break;
        }
        case VOp::Elu: {
            const __m256 negcoef = _mm256_set1_ps(static_cast<float>(prm.p0));
            const __m256 poscoef = _mm256_set1_ps(static_cast<float>(prm.p1));
            const __m256 negipt = _mm256_set1_ps(static_cast<float>(prm.p2));
            TP_HALF_CHUNK_8(v_elu_f32(negcoef, poscoef, negipt, x))
            break;
        }
        case VOp::Softplus: {
            const __m256 beta = _mm256_set1_ps(static_cast<float>(prm.p0));
            const __m256 threshold = _mm256_set1_ps(static_cast<float>(prm.p1));
            TP_HALF_CHUNK_8(v_softplus_f32(beta, threshold, x))
            break;
        }
        // Transcendentals and the composites built on them: these are the
        // loops whose polynomial chains lose the most to a spilled switch.
        TP_HALF_CONST_OP(Exp)
        TP_HALF_CONST_OP(Expm1)
        TP_HALF_CONST_OP(Log)
        TP_HALF_CONST_OP(Log2)
        TP_HALF_CONST_OP(Log10)
        TP_HALF_CONST_OP(Log1p)
        TP_HALF_CONST_OP(Sin)
        TP_HALF_CONST_OP(Cos)
        TP_HALF_CONST_OP(Tan)
        TP_HALF_CONST_OP(Asin)
        TP_HALF_CONST_OP(Acos)
        TP_HALF_CONST_OP(Atan)
        TP_HALF_CONST_OP(Sinh)
        TP_HALF_CONST_OP(Cosh)
        TP_HALF_CONST_OP(Tanh)
        TP_HALF_CONST_OP(Asinh)
        TP_HALF_CONST_OP(Acosh)
        TP_HALF_CONST_OP(Atanh)
        TP_HALF_CONST_OP(Erf)
        TP_HALF_CONST_OP(Erfc)
        TP_HALF_CONST_OP(Lgamma)
        TP_HALF_CONST_OP(Sigmoid)
        TP_HALF_CONST_OP(GeluNone)
        TP_HALF_CONST_OP(GeluTanh)
        TP_HALF_CONST_OP(Silu)
        TP_HALF_CONST_OP(Mish)
        TP_HALF_CONST_OP(Selu)
        default:
            half_generic_walk(op, prm, src, dst, n);
            i = n;
            break;
    }
#undef TP_HALF_STEP
#undef TP_HALF_CHUNK_8
#undef TP_HALF_RAW16
#undef TP_HALF_BITS16
#undef TP_HALF_CONST_OP
    for (; i < n; ++i) {
        float xf = _cvtsh_ss(src[i]);
        dst[i] = _cvtss_sh(scalar_apply(op, prm, xf), _MM_FROUND_TO_NEAREST_INT);
    }
}

// ---------------------------------------------------------------------------
// AVX-512 layer (Zen4 native width).  Same formulas as the AVX2 kernels
// above -- only the register width changes -- so results stay lane-identical
// ---------------------------------------------------------------------------
constexpr float kSignBitF512 = -0.0f;  // (shared constant, kept for clarity)

// rcp14 seeds at <=2^-14; one NR step reaches ~2^-28, i.e. float-exact for
// the sigmoid/silu/tanh denominators seen here.
__attribute__((target("avx512f"), always_inline))
inline __m512 v_rcp_nr_ps(__m512 d) {
    __m512 r = _mm512_rcp14_ps(d);
    return _mm512_mul_ps(r, _mm512_fnmadd_ps(d, r, _mm512_set1_ps(2.0f)));
}

// Range-restricted 512-bit exp for inputs proved to lie in [-87, 88].
__attribute__((target("avx512f,avx512dq"), always_inline))
inline __m512 v_exp_f32_512_fast(__m512 x) {
    const __m512 log2e = _mm512_set1_ps(1.44269504088896341f);
    const __m512 ln2 = _mm512_set1_ps(0.693147182464599609375f);
    const __m512 one = _mm512_set1_ps(1.0f);
    __m512i ki = _mm512_cvtps_epi32(_mm512_mul_ps(x, log2e));
    __m512 k = _mm512_cvtepi32_ps(ki);
    __m512 r = _mm512_fnmadd_ps(k, ln2, x);
    const __m512 r2 = _mm512_mul_ps(r, r);
    __m512 pe = _mm512_fmadd_ps(_mm512_set1_ps(4.1833804078e-2f), r2, _mm512_set1_ps(4.9999748990e-1f));
    pe = _mm512_fmadd_ps(pe, r2, one);
    __m512 po = _mm512_fmadd_ps(_mm512_set1_ps(8.3572001485e-3f), r2, _mm512_set1_ps(1.6666630825e-1f));
    po = _mm512_fmadd_ps(po, r2, one);
    const __m512 p = _mm512_fmadd_ps(po, r, pe);
    const __m512 s = _mm512_castsi512_ps(
        _mm512_slli_epi32(_mm512_add_epi32(ki, _mm512_set1_epi32(127)), 23));
    return _mm512_mul_ps(p, s);
}

// Full-domain 512-bit exp (exact 16-wide twin of v_exp_f32).
__attribute__((target("avx512f,avx512dq"), always_inline))
inline __m512 v_exp_f32_512(__m512 x) {
    x = _mm512_max_ps(_mm512_set1_ps(-103.97208404541015625f),
                      _mm512_min_ps(_mm512_set1_ps(89.0f), x));
    const __m512 log2e = _mm512_set1_ps(1.44269504088896341f);
    const __m512 ln2_hi = _mm512_set1_ps(0.693145751953125f);
    const __m512 ln2_lo = _mm512_set1_ps(1.428606765330187e-6f);
    __m512i ki = _mm512_cvtps_epi32(_mm512_mul_ps(x, log2e));
    __m512 k = _mm512_cvtepi32_ps(ki);
    __m512 r = _mm512_fnmadd_ps(k, ln2_hi, x);
    r = _mm512_fnmadd_ps(k, ln2_lo, r);
    __m512 p = _mm512_set1_ps(8.3572001485e-3f);
    p = _mm512_fmadd_ps(p, r, _mm512_set1_ps(4.1833804078e-2f));
    p = _mm512_fmadd_ps(p, r, _mm512_set1_ps(1.6666630825e-1f));
    p = _mm512_fmadd_ps(p, r, _mm512_set1_ps(4.9999748990e-1f));
    p = _mm512_fmadd_ps(p, r, _mm512_set1_ps(1.0f));
    p = _mm512_fmadd_ps(p, r, _mm512_set1_ps(1.0f));
    __m512i ks = _mm512_max_epi32(
        _mm512_min_epi32(ki, _mm512_set1_epi32(254)),
        _mm512_set1_epi32(-252));
    __m512i k1 = _mm512_srai_epi32(ks, 1);
    __m512i k2 = _mm512_sub_epi32(ks, k1);
    __m512 s1 = _mm512_castsi512_ps(_mm512_slli_epi32(
        _mm512_add_epi32(k1, _mm512_set1_epi32(127)), 23));
    __m512 s2 = _mm512_castsi512_ps(_mm512_slli_epi32(
        _mm512_add_epi32(k2, _mm512_set1_epi32(127)), 23));
    return _mm512_mul_ps(_mm512_mul_ps(p, s1), s2);
}

// Fast 512-bit expm1: degree-6 Horner for |x| <= 0.35, exp(x) - 1 elsewhere.
__attribute__((target("avx512f,avx512dq"), always_inline))
inline __m512 v_expm1_f32_512(__m512 x) {
    const __m512 sign_bit = _mm512_set1_ps(-0.0f);
    const __m512 one = _mm512_set1_ps(1.0f);
    const __m512 ax = _mm512_andnot_ps(sign_bit, x);
    __m512 p = _mm512_set1_ps(1.98412698e-4f);
    p = _mm512_fmadd_ps(p, x, _mm512_set1_ps(1.38888889e-3f));
    p = _mm512_fmadd_ps(p, x, _mm512_set1_ps(8.33333333e-3f));
    p = _mm512_fmadd_ps(p, x, _mm512_set1_ps(4.16666667e-2f));
    p = _mm512_fmadd_ps(p, x, _mm512_set1_ps(1.66666667e-1f));
    p = _mm512_fmadd_ps(p, x, _mm512_set1_ps(0.5f));
    const __m512 small_v = _mm512_fmadd_ps(_mm512_mul_ps(x, x), p, x);
    const __m512 wide_v = _mm512_sub_ps(v_exp_f32_512(x), one);
    const __mmask16 small = _mm512_cmp_ps_mask(ax, _mm512_set1_ps(0.35f), _CMP_LE_OQ);
    return _mm512_mask_blend_ps(small, wide_v, small_v);
}

// Branchless Eigen [13/6] rational tanh on 16 float lanes (~19 insns, <= 4 ulp,
// preserves +-0.0, subnormals, +-inf -> +-1.0, and NaN).
__attribute__((target("avx512f,avx512dq"), always_inline))
inline __m512 v_tanh_f32_512(__m512 x) {
    const __m512 signbit = _mm512_set1_ps(-0.0f);
    const __m512 one = _mm512_set1_ps(1.0f);
    const __m512 lim = _mm512_set1_ps(7.90531110763549805f);
    const __m512 ax = _mm512_andnot_ps(signbit, x);
    const __m512 xc = _mm512_min_ps(lim, ax);
    const __m512 y = _mm512_mul_ps(xc, xc);
    __m512 p = _mm512_set1_ps(-5.641676159e-14f);
    p = _mm512_fmadd_ps(p, y, _mm512_set1_ps(4.087417210e-11f));
    p = _mm512_fmadd_ps(p, y, _mm512_set1_ps(-1.758378865e-08f));
    p = _mm512_fmadd_ps(p, y, _mm512_set1_ps(1.046749912e-05f));
    p = _mm512_fmadd_ps(p, y, _mm512_set1_ps(3.036098322e-03f));
    p = _mm512_fmadd_ps(p, y, _mm512_set1_ps(1.302255392e-01f));
    p = _mm512_fmadd_ps(p, y, one);
    __m512 q = _mm512_set1_ps(2.448660962e-04f);
    q = _mm512_fmadd_ps(q, y, _mm512_set1_ps(2.422276326e-02f));
    q = _mm512_fmadd_ps(q, y, _mm512_set1_ps(4.635583758e-01f));
    q = _mm512_fmadd_ps(q, y, one);
    __m512 r = _mm512_min_ps(one, _mm512_mul_ps(_mm512_mul_ps(xc, p), v_rcp_nr_ps(q)));
    r = _mm512_mask_mov_ps(r, _mm512_cmp_ps_mask(ax, lim, _CMP_GE_OQ), one);
    return _mm512_or_ps(r, _mm512_and_ps(x, signbit));
}

// Range-restricted 512-bit exp2 for |x| <= 126 (degree-6 Horner, <= 1 ulp).
__attribute__((target("avx512f,avx512dq"), always_inline))
inline __m512 v_exp2_f32_512_fast(__m512 x) {
    const __m512 k = _mm512_roundscale_ps(x, _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC);
    const __m512i ki = _mm512_cvtps_epi32(k);
    const __m512 r = _mm512_sub_ps(x, k);
    __m512 p = _mm512_set1_ps(1.546973217e-04f);
    p = _mm512_fmadd_ps(p, r, _mm512_set1_ps(1.340043265e-03f));
    p = _mm512_fmadd_ps(p, r, _mm512_set1_ps(9.618025273e-03f));
    p = _mm512_fmadd_ps(p, r, _mm512_set1_ps(5.550327152e-02f));
    p = _mm512_fmadd_ps(p, r, _mm512_set1_ps(2.402265072e-01f));
    p = _mm512_fmadd_ps(p, r, _mm512_set1_ps(6.931471825e-01f));
    p = _mm512_fmadd_ps(p, r, _mm512_set1_ps(1.0f));
    const __m512 s = _mm512_castsi512_ps(
        _mm512_slli_epi32(_mm512_add_epi32(ki, _mm512_set1_epi32(127)), 23));
    return _mm512_mul_ps(p, s);
}

// Fast 512-bit sqrt for positive normal floats in [1.1754944e-38, 1e37]:
// Goldschmidt 1-NR from rsqrt14 (<= 1 ulp, ~4x throughput vs vsqrtps).
__attribute__((target("avx512f"), always_inline))
inline __m512 v_sqrt_nr_f32_512(__m512 x, __m512 half) {
    const __m512 r = _mm512_rsqrt14_ps(x);
    const __m512 s = _mm512_mul_ps(x, r);
    const __m512 h = _mm512_mul_ps(half, r);
    return _mm512_fmadd_ps(_mm512_fnmadd_ps(s, s, x), h, s);
}

// 512-bit log/log2/log10 (exact 16-wide twin of v_log_impl).
template <LogBase Base, bool Fast>
__attribute__((target("avx512f,avx512dq"), always_inline))
inline __m512 v_log_impl_512(__m512 x) {
    constexpr float kScale = log_poly_scale<Base>();
    __m512i ix;
    __mmask16 tiny = 0;
    if constexpr (Fast) {
        ix = _mm512_castps_si512(x);
    } else {
        tiny = _mm512_cmp_ps_mask(x, _mm512_set1_ps(1.1754944e-38f), _CMP_LT_OQ);
        ix = _mm512_castps_si512(
            _mm512_mask_blend_ps(tiny, x, _mm512_mul_ps(x, _mm512_set1_ps(1.8446744e19f))));
    }
    const __m512i biased =
        _mm512_srli_epi32(_mm512_add_epi32(ix, _mm512_set1_epi32(0x00400000)), 23);
    const __m512i ei = _mm512_sub_epi32(biased, _mm512_set1_epi32(127));
    const __m512 m = _mm512_castsi512_ps(
        _mm512_sub_epi32(ix, _mm512_slli_epi32(ei, 23)));
    __m512 e = _mm512_cvtepi32_ps(ei);
    if constexpr (!Fast) {
        e = _mm512_mask_sub_ps(e, tiny, e, _mm512_set1_ps(64.0f));
    }
    const __m512 u = _mm512_sub_ps(m, _mm512_set1_ps(1.0f));
    const __m512 u2 = _mm512_mul_ps(u, u);
    __m512 pe = _mm512_fmadd_ps(_mm512_set1_ps(1.032194468e-1f * kScale), u2, _mm512_set1_ps(1.448485294e-1f * kScale));
    pe = _mm512_fmadd_ps(pe, u2, _mm512_set1_ps(1.999078531e-1f * kScale));
    pe = _mm512_fmadd_ps(pe, u2, _mm512_set1_ps(3.333346255e-1f * kScale));
    pe = _mm512_fmadd_ps(pe, u2, _mm512_set1_ps(9.999999972e-1f * kScale));
    __m512 po = _mm512_fmadd_ps(_mm512_set1_ps(-4.413553457e-2f * kScale), u2, _mm512_set1_ps(-1.310681637e-1f * kScale));
    po = _mm512_fmadd_ps(po, u2, _mm512_set1_ps(-1.665304757e-1f * kScale));
    po = _mm512_fmadd_ps(po, u2, _mm512_set1_ps(-2.499990939e-1f * kScale));
    po = _mm512_fmadd_ps(po, u2, _mm512_set1_ps(-5.000000213e-1f * kScale));
    const __m512 p = _mm512_fmadd_ps(po, u, pe);

    __m512 r;
    if constexpr (Base == LogBase::Two) {
        r = _mm512_add_ps(e, _mm512_mul_ps(u, p));
    } else {
        constexpr float kHi = Base == LogBase::Ten ? 0.30102999566398119521f
                                                   : 0.693147182464599609375f;
        r = _mm512_fmadd_ps(e, _mm512_set1_ps(kHi), _mm512_mul_ps(u, p));
    }
    if constexpr (!Fast) {
        const __m512 zero = _mm512_setzero_ps();
        const __mmask16 bad = _mm512_cmp_ps_mask(_mm512_max_ps(x, zero), x, _CMP_NEQ_UQ);
        r = _mm512_mask_blend_ps(_mm512_cmp_ps_mask(x, zero, _CMP_EQ_OQ),
                                 r, _mm512_set1_ps(-INFINITY));
        r = _mm512_mask_blend_ps(
            _mm512_cmp_ps_mask(x, _mm512_set1_ps(3.4028235e38f), _CMP_GT_OQ), r, x);
        r = _mm512_mask_blend_ps(bad, r, _mm512_set1_ps(NAN));
    }
    return r;
}

template <LogBase Base>
__attribute__((target("avx512f,avx512dq"), always_inline))
inline void log_range_loop_512(const float* s, float* d,
                               int64_t n, int64_t& i, bool backward) {
    const __m512 min_normal = _mm512_set1_ps(1.1754944e-38f);
    const __m512 inf = _mm512_set1_ps(INFINITY);
    const int64_t n64 = n & ~int64_t(63);
    const int64_t step = backward ? -64 : 64;
    int64_t idx = backward ? (n64 - 64) : 0;
    for (int64_t rem = n64; rem > 0; rem -= 64, idx += step) {
        __m512 x0 = _mm512_loadu_ps(s + idx);
        __m512 x1 = _mm512_loadu_ps(s + idx + 16);
        __m512 x2 = _mm512_loadu_ps(s + idx + 32);
        __m512 x3 = _mm512_loadu_ps(s + idx + 48);
        __mmask16 good =
            (_mm512_cmp_ps_mask(x0, min_normal, _CMP_GE_OQ) & _mm512_cmp_ps_mask(x0, inf, _CMP_LT_OQ)) &
            (_mm512_cmp_ps_mask(x1, min_normal, _CMP_GE_OQ) & _mm512_cmp_ps_mask(x1, inf, _CMP_LT_OQ)) &
            (_mm512_cmp_ps_mask(x2, min_normal, _CMP_GE_OQ) & _mm512_cmp_ps_mask(x2, inf, _CMP_LT_OQ)) &
            (_mm512_cmp_ps_mask(x3, min_normal, _CMP_GE_OQ) & _mm512_cmp_ps_mask(x3, inf, _CMP_LT_OQ));
        if (good == static_cast<__mmask16>(0xffff)) {
            __m512 y0 = v_log_impl_512<Base, true>(x0);
            __m512 y1 = v_log_impl_512<Base, true>(x1);
            __m512 y2 = v_log_impl_512<Base, true>(x2);
            __m512 y3 = v_log_impl_512<Base, true>(x3);
            _mm512_storeu_ps(d + idx, y0);
            _mm512_storeu_ps(d + idx + 16, y1);
            _mm512_storeu_ps(d + idx + 32, y2);
            _mm512_storeu_ps(d + idx + 48, y3);
        } else {
            const __m512 zero = _mm512_setzero_ps();
            const __mmask16 nan0 = _mm512_cmp_ps_mask(x0, zero, _CMP_NGE_UQ);
            const __mmask16 nan1 = _mm512_cmp_ps_mask(x1, zero, _CMP_NGE_UQ);
            const __mmask16 nan2 = _mm512_cmp_ps_mask(x2, zero, _CMP_NGE_UQ);
            const __mmask16 nan3 = _mm512_cmp_ps_mask(x3, zero, _CMP_NGE_UQ);
            const __m512 qnan = _mm512_set1_ps(std::numeric_limits<float>::quiet_NaN());
            if ((nan0 & nan1 & nan2 & nan3) == static_cast<__mmask16>(0xffff)) {
                _mm512_storeu_ps(d + idx, qnan);
                _mm512_storeu_ps(d + idx + 16, qnan);
                _mm512_storeu_ps(d + idx + 32, qnan);
                _mm512_storeu_ps(d + idx + 48, qnan);
            } else {
                const __mmask16 ok0 = nan0 | (_mm512_cmp_ps_mask(x0, min_normal, _CMP_GE_OQ) & _mm512_cmp_ps_mask(x0, inf, _CMP_LT_OQ));
                const __mmask16 ok1 = nan1 | (_mm512_cmp_ps_mask(x1, min_normal, _CMP_GE_OQ) & _mm512_cmp_ps_mask(x1, inf, _CMP_LT_OQ));
                const __mmask16 ok2 = nan2 | (_mm512_cmp_ps_mask(x2, min_normal, _CMP_GE_OQ) & _mm512_cmp_ps_mask(x2, inf, _CMP_LT_OQ));
                const __mmask16 ok3 = nan3 | (_mm512_cmp_ps_mask(x3, min_normal, _CMP_GE_OQ) & _mm512_cmp_ps_mask(x3, inf, _CMP_LT_OQ));
                if ((ok0 & ok1 & ok2 & ok3) == static_cast<__mmask16>(0xffff)) {
                    const __m512 one = _mm512_set1_ps(1.0f);
                    _mm512_storeu_ps(d + idx,      _mm512_mask_blend_ps(nan0, v_log_impl_512<Base, true>(_mm512_mask_blend_ps(nan0, x0, one)), qnan));
                    _mm512_storeu_ps(d + idx + 16, _mm512_mask_blend_ps(nan1, v_log_impl_512<Base, true>(_mm512_mask_blend_ps(nan1, x1, one)), qnan));
                    _mm512_storeu_ps(d + idx + 32, _mm512_mask_blend_ps(nan2, v_log_impl_512<Base, true>(_mm512_mask_blend_ps(nan2, x2, one)), qnan));
                    _mm512_storeu_ps(d + idx + 48, _mm512_mask_blend_ps(nan3, v_log_impl_512<Base, true>(_mm512_mask_blend_ps(nan3, x3, one)), qnan));
                } else {
                    __m512 y0 = v_log_impl_512<Base, false>(x0);
                    __m512 y1 = v_log_impl_512<Base, false>(x1);
                    __m512 y2 = v_log_impl_512<Base, false>(x2);
                    __m512 y3 = v_log_impl_512<Base, false>(x3);
                    _mm512_storeu_ps(d + idx, y0);
                    _mm512_storeu_ps(d + idx + 16, y1);
                    _mm512_storeu_ps(d + idx + 32, y2);
                    _mm512_storeu_ps(d + idx + 48, y3);
                }
            }
        }
    }
    i = n64;
    for (; i + 16 <= n; i += 16) {
        _mm512_storeu_ps(d + i, v_log_impl_512<Base, false>(_mm512_loadu_ps(s + i)));
    }
}

// Single-polynomial 512-bit log1p for normal inputs in (-0.9999, 1e37).
__attribute__((target("avx512f,avx512dq"), always_inline))
inline __m512 v_log1p_f32_512_fast(__m512 x) {
    const __m512 one = _mm512_set1_ps(1.0f);
    const __m512 u = _mm512_add_ps(one, x);
    const __m512i ix = _mm512_castps_si512(u);
    const __m512i biased =
        _mm512_srli_epi32(_mm512_add_epi32(ix, _mm512_set1_epi32(0x00400000)), 23);
    const __m512i ei = _mm512_sub_epi32(biased, _mm512_set1_epi32(127));
    const __m512 m = _mm512_castsi512_ps(
        _mm512_sub_epi32(ix, _mm512_slli_epi32(ei, 23)));
    const __mmask16 small = _mm512_cmpeq_epi32_mask(ei, _mm512_setzero_si512());
    const __m512 t = _mm512_mask_blend_ps(small, _mm512_sub_ps(m, one), x);
    __m512 p = _mm512_set1_ps(-4.413553457e-2f);
    p = _mm512_fmadd_ps(p, t, _mm512_set1_ps(1.032194468e-1f));
    p = _mm512_fmadd_ps(p, t, _mm512_set1_ps(-1.310681637e-1f));
    p = _mm512_fmadd_ps(p, t, _mm512_set1_ps(1.448485294e-1f));
    p = _mm512_fmadd_ps(p, t, _mm512_set1_ps(-1.665304757e-1f));
    p = _mm512_fmadd_ps(p, t, _mm512_set1_ps(1.999078531e-1f));
    p = _mm512_fmadd_ps(p, t, _mm512_set1_ps(-2.499990939e-1f));
    p = _mm512_fmadd_ps(p, t, _mm512_set1_ps(3.333346255e-1f));
    p = _mm512_fmadd_ps(p, t, _mm512_set1_ps(-5.000000213e-1f));
    p = _mm512_fmadd_ps(p, t, _mm512_set1_ps(9.999999972e-1f));
    const __m512 poly = _mm512_mul_ps(t, p);
    const __m512 e = _mm512_cvtepi32_ps(ei);
    return _mm512_mask3_fmadd_ps(e, _mm512_set1_ps(0.693147182464599609375f),
                                 poly, static_cast<__mmask16>(~small));
}

// Branchless all-positive [11/10] rational erf on 16 float lanes (<= 2.8 ulp,
// zero branches, zero exp, zero vdivps, exact +-0.0, +-inf -> +-1.0, NaN-safe).
__attribute__((target("avx512f,avx512dq"), always_inline))
inline __m512 v_erf_f32_512(__m512 x) {
    const __m512 sign_bit = _mm512_set1_ps(-0.0f);
    const __m512 one = _mm512_set1_ps(1.0f);
    const __m512 lim = _mm512_set1_ps(3.92f);
    const __m512 ax = _mm512_andnot_ps(sign_bit, x);
    const __m512 xc = _mm512_min_ps(lim, ax);
    const __m512 y = _mm512_mul_ps(xc, xc);
    __m512 p = _mm512_set1_ps(2.094156798e-06f);
    p = _mm512_fmadd_ps(p, y, _mm512_set1_ps(2.872398763e-04f));
    p = _mm512_fmadd_ps(p, y, _mm512_set1_ps(3.737382591e-03f));
    p = _mm512_fmadd_ps(p, y, _mm512_set1_ps(5.266708136e-02f));
    p = _mm512_fmadd_ps(p, y, _mm512_set1_ps(1.892672181e-01f));
    p = _mm512_fmadd_ps(p, y, _mm512_set1_ps(1.128379226e+00f));
    __m512 q = _mm512_set1_ps(3.868323984e-05f);
    q = _mm512_fmadd_ps(q, y, _mm512_set1_ps(1.161486725e-03f));
    q = _mm512_fmadd_ps(q, y, _mm512_set1_ps(1.490894333e-02f));
    q = _mm512_fmadd_ps(q, y, _mm512_set1_ps(1.136996001e-01f));
    q = _mm512_fmadd_ps(q, y, _mm512_set1_ps(5.010669231e-01f));
    q = _mm512_fmadd_ps(q, y, one);
    __m512 r = _mm512_min_ps(one, _mm512_mul_ps(_mm512_mul_ps(xc, p), v_rcp_nr_ps(q)));
    r = _mm512_mask_mov_ps(r, _mm512_cmp_ps_mask(ax, lim, _CMP_GE_OQ), one);
    return _mm512_or_ps(r, _mm512_and_ps(x, sign_bit));
}

// 512-bit erfc (exact 16-wide twin of v_erfc_f32_impl).
template <bool Fast>
__attribute__((target("avx512f,avx512dq"), always_inline))
inline __m512 v_erfc_f32_512_impl(__m512 x) {
    const __m512 sign_bit = _mm512_set1_ps(-0.0f);
    const __m512 one = _mm512_set1_ps(1.0f);
    const __m512 abs_x = _mm512_andnot_ps(sign_bit, x);
    const __m512 den = _mm512_fmadd_ps(_mm512_set1_ps(0.3275911f), abs_x, one);
    const __m512 t = Fast ? v_rcp_nr_ps(den) : _mm512_div_ps(one, den);
    __m512 q = _mm512_set1_ps(1.7310578515e-2f);
    q = _mm512_fmadd_ps(q, t, _mm512_set1_ps(-4.6872685983e-2f));
    q = _mm512_fmadd_ps(q, t, _mm512_set1_ps(-4.4495100226e-2f));
    q = _mm512_fmadd_ps(q, t, _mm512_set1_ps(2.1182032722e-1f));
    q = _mm512_fmadd_ps(q, t, _mm512_set1_ps(-1.5454427326e-1f));
    q = _mm512_fmadd_ps(q, t, _mm512_set1_ps(2.3693767973e-1f));
    q = _mm512_fmadd_ps(q, t, _mm512_set1_ps(6.6187245797e-2f));
    q = _mm512_fmadd_ps(q, t, _mm512_set1_ps(1.7168252403e-1f));
    q = _mm512_fmadd_ps(q, t, _mm512_set1_ps(1.7206103609e-1f));
    q = _mm512_fmadd_ps(q, t, _mm512_set1_ps(1.8510092770e-1f));
    q = _mm512_fmadd_ps(q, t, _mm512_set1_ps(1.8481174722e-1f));
    const __m512 sq = _mm512_mul_ps(x, x);
    const __m512 sq_err = _mm512_fnmadd_ps(x, x, sq);
    const __m512 arg = _mm512_xor_ps(sign_bit, sq);
    __m512 decay;
    if constexpr (Fast) {
        decay = v_exp_f32_512_fast(arg);
    } else {
        decay = v_exp_f32_512(arg);
    }
    decay = _mm512_fmadd_ps(decay, sq_err, decay);
    const __m512 tail = _mm512_mul_ps(_mm512_mul_ps(q, t), decay);
    const __mmask16 neg = _mm512_cmp_ps_mask(x, _mm512_setzero_ps(), _CMP_LT_OQ);
    return _mm512_mask_blend_ps(neg, tail, _mm512_sub_ps(_mm512_set1_ps(2.0f), tail));
}

// 512-bit asin/acos/atan/erfinv (exact 16-wide twins of the AVX2 helpers).
__attribute__((target("avx512f,avx512dq"), always_inline))
inline __m512 v_asin_f32_512(__m512 x) {
    const __m512 sign_bit = _mm512_set1_ps(-0.0f);
    const __m512 one = _mm512_set1_ps(1.0f);
    const __m512 ax = _mm512_andnot_ps(sign_bit, x);
    const __mmask16 small = _mm512_cmp_ps_mask(ax, _mm512_set1_ps(0.5f), _CMP_LE_OQ);
    const __m512 y = _mm512_mask_blend_ps(
        small,
        _mm512_mul_ps(_mm512_sub_ps(one, ax), _mm512_set1_ps(0.5f)),
        _mm512_mul_ps(ax, ax));
    const __m512 y2 = _mm512_mul_ps(y, y);
    __m512 pe = _mm512_fmadd_ps(_mm512_set1_ps(7.0976971196e-4f), y2, _mm512_set1_ps(2.1733134550e-2f));
    pe = _mm512_fmadd_ps(pe, y2, _mm512_set1_ps(4.4639437168e-2f));
    pe = _mm512_fmadd_ps(pe, y2, _mm512_set1_ps(1.6666666565e-1f));
    __m512 po = _mm512_fmadd_ps(_mm512_set1_ps(3.4078566240e-2f), y2, _mm512_set1_ps(2.1211881877e-2f));
    po = _mm512_fmadd_ps(po, y2, _mm512_set1_ps(3.0443983482e-2f));
    po = _mm512_fmadd_ps(po, y2, _mm512_set1_ps(7.5000096023e-2f));
    const __m512 p = _mm512_fmadd_ps(po, y, pe);
    const __m512 direct = _mm512_fmadd_ps(_mm512_mul_ps(ax, y), p, ax);
    const __m512 t = _mm512_sqrt_ps(y);
    const __m512 wide = _mm512_fnmadd_ps(
        _mm512_add_ps(t, t),
        _mm512_fmadd_ps(y, p, one),
        _mm512_set1_ps(1.57079632679489661923f));
    return _mm512_or_ps(_mm512_and_ps(sign_bit, x),
                        _mm512_mask_blend_ps(small, wide, direct));
}

__attribute__((target("avx512f,avx512dq"), always_inline))
inline __m512 v_acos_f32_512(__m512 x) {
    const __m512 sign_bit = _mm512_set1_ps(-0.0f);
    const __m512 one = _mm512_set1_ps(1.0f);
    const __m512 half = _mm512_set1_ps(0.5f);
    const __m512 ax = _mm512_andnot_ps(sign_bit, x);
    const __mmask16 mid = _mm512_cmp_ps_mask(ax, half, _CMP_LE_OQ);
    const __m512 y = _mm512_mask_blend_ps(
        mid,
        _mm512_mul_ps(_mm512_sub_ps(one, ax), half),
        _mm512_mul_ps(ax, ax));
    const __m512 y2 = _mm512_mul_ps(y, y);
    __m512 pe = _mm512_fmadd_ps(_mm512_set1_ps(7.0976971196e-4f), y2, _mm512_set1_ps(2.1733134550e-2f));
    pe = _mm512_fmadd_ps(pe, y2, _mm512_set1_ps(4.4639437168e-2f));
    pe = _mm512_fmadd_ps(pe, y2, _mm512_set1_ps(1.6666666565e-1f));
    __m512 po = _mm512_fmadd_ps(_mm512_set1_ps(3.4078566240e-2f), y2, _mm512_set1_ps(2.1211881877e-2f));
    po = _mm512_fmadd_ps(po, y2, _mm512_set1_ps(3.0443983482e-2f));
    po = _mm512_fmadd_ps(po, y2, _mm512_set1_ps(7.5000096023e-2f));
    const __m512 p = _mm512_fmadd_ps(po, y, pe);
    const __m512 direct = _mm512_fmadd_ps(_mm512_mul_ps(ax, y), p, ax);
    const __m512 t = _mm512_sqrt_ps(y);
    const __m512 tail =
        _mm512_mul_ps(_mm512_add_ps(t, t), _mm512_fmadd_ps(y, p, one));
    const __m512 signed_direct =
        _mm512_or_ps(_mm512_and_ps(sign_bit, x), direct);
    __m512 r = _mm512_sub_ps(_mm512_set1_ps(1.57079632679489661923f), signed_direct);
    r = _mm512_mask_blend_ps(_mm512_cmp_ps_mask(x, half, _CMP_GT_OQ), r, tail);
    r = _mm512_mask_blend_ps(
        _mm512_cmp_ps_mask(x, _mm512_set1_ps(-0.5f), _CMP_LT_OQ),
        r, _mm512_sub_ps(_mm512_set1_ps(3.14159265358979323846f), tail));
    return r;
}

__attribute__((target("avx512f,avx512dq"), always_inline))
inline __m512 v_atan_f32_512(__m512 x) {
    const __m512 sign_bit = _mm512_set1_ps(-0.0f);
    const __m512 one = _mm512_set1_ps(1.0f);
    const __m512 t8 = _mm512_set1_ps(0.41421356237309504880f);
    const __m512 t38 = _mm512_set1_ps(2.41421356237309504880f);
    const __m512 huge = _mm512_set1_ps(1.0e37f);
    const __m512 ax = _mm512_andnot_ps(sign_bit, x);
    const __mmask16 mid = _mm512_cmp_ps_mask(ax, t8, _CMP_GT_OQ);
    const __mmask16 hi = _mm512_cmp_ps_mask(ax, t38, _CMP_GT_OQ);
    const __m512 num = _mm512_mask_blend_ps(hi, _mm512_sub_ps(ax, one), _mm512_set1_ps(-1.0f));
    const __m512 den = _mm512_mask_blend_ps(hi, _mm512_add_ps(ax, one), ax);
    const __m512 den_safe = _mm512_min_ps(huge, _mm512_max_ps(one, den));
    const __m512 inv_den = _mm512_maskz_mov_ps(
        _mm512_cmp_ps_mask(den, huge, _CMP_LT_OQ), v_rcp_nr_ps(den_safe));
    const __m512 w = _mm512_mask_blend_ps(mid, ax, _mm512_mul_ps(num, inv_den));
    const __m512 y = _mm512_mul_ps(w, w);
    const __m512 y2 = _mm512_mul_ps(y, y);
    __m512 pe = _mm512_fmadd_ps(_mm512_set1_ps(-4.041361064e-02f), y2, _mm512_set1_ps(-9.028662741e-02f));
    pe = _mm512_fmadd_ps(pe, y2, _mm512_set1_ps(-1.428561062e-01f));
    pe = _mm512_fmadd_ps(pe, y2, _mm512_set1_ps(-3.333333433e-01f));
    __m512 po = _mm512_fmadd_ps(_mm512_set1_ps(7.134078443e-02f), y2, _mm512_set1_ps(1.110745519e-01f));
    po = _mm512_fmadd_ps(po, y2, _mm512_set1_ps(1.999999881e-01f));
    const __m512 p = _mm512_fmadd_ps(po, y, pe);
    const __m512 a = _mm512_fmadd_ps(_mm512_mul_ps(w, y), p, w);
    const __m512 off = _mm512_mask_blend_ps(
        hi,
        _mm512_maskz_mov_ps(mid, _mm512_set1_ps(0.78539816339744830962f)),
        _mm512_set1_ps(1.57079632679489661923f));
    return _mm512_or_ps(_mm512_and_ps(sign_bit, x), _mm512_add_ps(a, off));
}

__attribute__((target("avx512f,avx512dq"), always_inline))
inline __m512 v_erfinv_poly_lt5_512(__m512 x, __m512 w) {
    const __m512 t = _mm512_sub_ps(w, _mm512_set1_ps(2.5f));
    const __m512 t2 = _mm512_mul_ps(t, t);
    __m512 pe = _mm512_fmadd_ps(_mm512_set1_ps(2.81022636e-08f), t2, _mm512_set1_ps(-3.52338770e-06f));
    pe = _mm512_fmadd_ps(pe, t2, _mm512_set1_ps(0.00021858087f));
    pe = _mm512_fmadd_ps(pe, t2, _mm512_set1_ps(-0.00417768164f));
    pe = _mm512_fmadd_ps(pe, t2, _mm512_set1_ps(1.50140941f));
    __m512 po = _mm512_fmadd_ps(_mm512_set1_ps(3.43273939e-07f), t2, _mm512_set1_ps(-4.39150654e-06f));
    po = _mm512_fmadd_ps(po, t2, _mm512_set1_ps(-0.00125372503f));
    po = _mm512_fmadd_ps(po, t2, _mm512_set1_ps(0.246640727f));
    return _mm512_mul_ps(_mm512_fmadd_ps(po, t, pe), x);
}

__attribute__((target("avx512f,avx512dq"), always_inline))
inline __m512 v_erfinv_poly_ge5_512(__m512 x, __m512 w) {
    const __m512 t = _mm512_sub_ps(_mm512_sqrt_ps(_mm512_max_ps(w, _mm512_setzero_ps())),
                                   _mm512_set1_ps(3.0f));
    const __m512 t2 = _mm512_mul_ps(t, t);
    __m512 pe = _mm512_fmadd_ps(_mm512_set1_ps(-0.000200214257f), t2, _mm512_set1_ps(0.00134934322f));
    pe = _mm512_fmadd_ps(pe, t2, _mm512_set1_ps(0.00573950773f));
    pe = _mm512_fmadd_ps(pe, t2, _mm512_set1_ps(0.00943887047f));
    pe = _mm512_fmadd_ps(pe, t2, _mm512_set1_ps(2.83297682f));
    __m512 po = _mm512_fmadd_ps(_mm512_set1_ps(0.000100950558f), t2, _mm512_set1_ps(-0.00367342844f));
    po = _mm512_fmadd_ps(po, t2, _mm512_set1_ps(-0.00762246130f));
    po = _mm512_fmadd_ps(po, t2, _mm512_set1_ps(1.00167406f));
    return _mm512_mul_ps(_mm512_fmadd_ps(po, t, pe), x);
}

__attribute__((target("avx512f,avx512dq"), always_inline))
inline __m512 v_tan_poly_f32_512(__m512 r) {
    const __m512 y = _mm512_mul_ps(r, r);
    __m512 p = _mm512_set1_ps(3.863042453e-03f);
    p = _mm512_fmadd_ps(p, y, _mm512_set1_ps(1.148713054e-03f));
    p = _mm512_fmadd_ps(p, y, _mm512_set1_ps(9.987365454e-03f));
    p = _mm512_fmadd_ps(p, y, _mm512_set1_ps(2.161313407e-02f));
    p = _mm512_fmadd_ps(p, y, _mm512_set1_ps(5.399560556e-02f));
    p = _mm512_fmadd_ps(p, y, _mm512_set1_ps(1.333322525e-01f));
    p = _mm512_fmadd_ps(p, y, _mm512_set1_ps(3.333333433e-01f));
    return _mm512_fmadd_ps(_mm512_mul_ps(r, y), p, r);
}

// Pure float32 3-term FMA Cody-Waite tan for |x| <= 200 (<= 3 ulp even near poles).
__attribute__((target("avx512f,avx512dq"), always_inline))
inline __m512 v_tan_cw_f32_512(__m512 x) {
    const __m512 sign_bit = _mm512_set1_ps(-0.0f);
    const __m512 inv_pio2 = _mm512_set1_ps(0.63661977236758134308f);
    const __m512 p1 = _mm512_set1_ps(1.5707963705062866211f);
    const __m512 p2 = _mm512_set1_ps(-4.3711388286737928865e-8f);
    const __m512 p3 = _mm512_set1_ps(-1.7151245100180909641e-15f);
    const __m512i ki = _mm512_cvtps_epi32(_mm512_mul_ps(x, inv_pio2));
    const __m512 kf = _mm512_cvtepi32_ps(ki);
    __m512 r = _mm512_fnmadd_ps(kf, p1, x);
    r = _mm512_fnmadd_ps(kf, p2, r);
    r = _mm512_fnmadd_ps(kf, p3, r);
    const __m512 t = v_tan_poly_f32_512(r);
    const __mmask16 odd = _mm512_cmpeq_epi32_mask(
        _mm512_and_si512(ki, _mm512_set1_epi32(1)), _mm512_set1_epi32(1));
    return _mm512_mask_blend_ps(odd, t, _mm512_xor_ps(v_rcp_nr_ps(t), sign_bit));
}

__attribute__((target("avx512f,avx512dq"), always_inline))
inline __m512 v_tan_f32_512(__m512 x) {
    const __m512 sign_bit = _mm512_set1_ps(-0.0f);
    const __m512d two_over_pi = _mm512_set1_pd(0.63661977236758134308);
    const __m512d pio2_hi = _mm512_set1_pd(1.5707963267948966);
    const __m512d pio2_lo = _mm512_set1_pd(6.123233995736766e-17);
    const __m512d x0 = _mm512_cvtps_pd(_mm512_castps512_ps256(x));
    const __m512d x1 = _mm512_cvtps_pd(_mm512_extractf32x8_ps(x, 1));
    const __m512d k0 = _mm512_roundscale_pd(
        _mm512_mul_pd(x0, two_over_pi), _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC);
    const __m512d k1 = _mm512_roundscale_pd(
        _mm512_mul_pd(x1, two_over_pi), _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC);
    __m512d d0 = _mm512_fnmadd_pd(k0, pio2_hi, x0);
    __m512d d1 = _mm512_fnmadd_pd(k1, pio2_hi, x1);
    d0 = _mm512_fnmadd_pd(k0, pio2_lo, d0);
    d1 = _mm512_fnmadd_pd(k1, pio2_lo, d1);
    const __m512 r = _mm512_insertf32x8(
        _mm512_castps256_ps512(_mm512_cvtpd_ps(d0)), _mm512_cvtpd_ps(d1), 1);
    const __m512i ki = _mm512_inserti32x8(
        _mm512_castsi256_si512(_mm512_cvtpd_epi32(k0)), _mm512_cvtpd_epi32(k1), 1);
    const __m512 t = v_tan_poly_f32_512(r);
    const __mmask16 odd = _mm512_cmpeq_epi32_mask(
        _mm512_and_si512(ki, _mm512_set1_epi32(1)), _mm512_set1_epi32(1));
    return _mm512_mask_blend_ps(odd, t, _mm512_xor_ps(v_rcp_nr_ps(t), sign_bit));
}

// Fast 512-bit sin/cos for |x| <= 117 via 3-term Cody-Waite + degree-9/8 minimax.
template <bool IsCos>
__attribute__((target("avx512f,avx512dq"), always_inline))
inline __m512 v_sincos_f32_512_fast(__m512 x) {
    const __m512 sign_bit = _mm512_set1_ps(-0.0f);
    const __m512 inv_pio2 = _mm512_set1_ps(0.63661977236758134308f);
    const __m512 pio2_1 = _mm512_set1_ps(1.5707963705062866211f);
    const __m512 pio2_2 = _mm512_set1_ps(-4.37113900018624283e-8f);
    const __m512 pio2_3 = _mm512_set1_ps(-3.8981718325193755e-15f);
    __m512i q = _mm512_cvtps_epi32(_mm512_mul_ps(x, inv_pio2));
    const __m512 qf = _mm512_cvtepi32_ps(q);
    __m512 r = _mm512_fnmadd_ps(qf, pio2_1, x);
    r = _mm512_fnmadd_ps(qf, pio2_2, r);
    r = _mm512_fnmadd_ps(qf, pio2_3, r);
    const __m512 r2 = _mm512_mul_ps(r, r);
    __m512 s = _mm512_set1_ps(2.7525562e-6f);
    s = _mm512_fmadd_ps(s, r2, _mm512_set1_ps(-1.9840874e-4f));
    s = _mm512_fmadd_ps(s, r2, _mm512_set1_ps(8.3333310e-3f));
    s = _mm512_fmadd_ps(s, r2, _mm512_set1_ps(-1.6666667e-1f));
    s = _mm512_fmadd_ps(_mm512_mul_ps(s, r2), r, r);
    __m512 c = _mm512_set1_ps(2.4760495e-5f);
    c = _mm512_fmadd_ps(c, r2, _mm512_set1_ps(-1.3888397e-3f));
    c = _mm512_fmadd_ps(c, r2, _mm512_set1_ps(4.1666642e-2f));
    c = _mm512_fmadd_ps(c, r2, _mm512_set1_ps(-0.5f));
    c = _mm512_fmadd_ps(c, r2, _mm512_set1_ps(1.0f));
    if constexpr (IsCos) {
        q = _mm512_add_epi32(q, _mm512_set1_epi32(1));
    }
    const __mmask16 use_cos = _mm512_cmpeq_epi32_mask(
        _mm512_and_si512(q, _mm512_set1_epi32(1)), _mm512_set1_epi32(1));
    const __mmask16 flip_sign = _mm512_cmpeq_epi32_mask(
        _mm512_and_si512(q, _mm512_set1_epi32(2)), _mm512_set1_epi32(2));
    const __m512 res = _mm512_mask_blend_ps(use_cos, s, c);
    return _mm512_mask_xor_ps(res, flip_sign, res, sign_bit);
}

__attribute__((target("avx512f,avx512dq"), always_inline))
inline __m512 v_sigmoid_f32_512_fast(__m512 x, __m512 one, __m512 signbit) {
    return v_rcp_nr_ps(_mm512_add_ps(one, v_exp_f32_512_fast(_mm512_xor_ps(x, signbit))));
}

__attribute__((target("avx512f,avx512dq"), always_inline))
inline __m512 v_sigmoid_f32_512(__m512 x, __m512 one, __m512 signbit) {
    return _mm512_div_ps(one, _mm512_add_ps(one, v_exp_f32_512(_mm512_xor_ps(x, signbit))));
}

__attribute__((target("avx512f,avx512dq"), always_inline))
inline __m512 v_gelu_none_f32_512_fast(__m512 x) {
    const __m512 u = _mm512_mul_ps(x, x);
    const __m512 u2 = _mm512_mul_ps(u, u);
    __m512 pe = _mm512_fmadd_ps(_mm512_set1_ps(5.061699539e-07f), u2, _mm512_set1_ps(1.142769834e-04f));
    pe = _mm512_fmadd_ps(pe, u2, _mm512_set1_ps(9.972820058e-03f));
    pe = _mm512_fmadd_ps(pe, u2, _mm512_set1_ps(3.989422619e-01f));
    __m512 po = _mm512_fmadd_ps(_mm512_set1_ps(-1.547361705e-08f), u2, _mm512_set1_ps(-8.878028893e-06f));
    po = _mm512_fmadd_ps(po, u2, _mm512_set1_ps(-1.186017878e-03f));
    po = _mm512_fmadd_ps(po, u2, _mm512_set1_ps(-6.649021804e-02f));
    const __m512 p = _mm512_fmadd_ps(po, u, pe);
    return _mm512_mul_ps(x, _mm512_fmadd_ps(x, p, _mm512_set1_ps(0.5f)));
}

__attribute__((target("avx512f,avx512dq"), always_inline))
inline __m512 v_gelu_none_f32_512(__m512 x, __m512 one) {
    const __m512 alpha = _mm512_set1_ps(0.7071067811865476f);
    const __m512 cdf = _mm512_add_ps(one, v_erf_f32_512(_mm512_mul_ps(alpha, x)));
    return _mm512_mul_ps(_mm512_mul_ps(_mm512_set1_ps(0.5f), x), cdf);
}

__attribute__((target("avx512f,avx512dq"), always_inline))
inline __m512 v_gelu_tanh_f32_512(__m512 x, __m512 one) {
    const __m512 kBeta = _mm512_set1_ps(static_cast<float>(1.41421356237309504880 * 1.12837916709551257390 * 0.5));
    const __m512 kKappa = _mm512_set1_ps(0.044715f);
    const __m512 inner = _mm512_mul_ps(kBeta, _mm512_fmadd_ps(kKappa, _mm512_mul_ps(_mm512_mul_ps(x, x), x), x));
    const __m512 cdf = _mm512_add_ps(one, v_tanh_f32_512(inner));
    return _mm512_mul_ps(_mm512_mul_ps(_mm512_set1_ps(0.5f), x), cdf);
}

// 512-bit twin of v_elu_f32 using fast inline expm1.
__attribute__((target("avx512f,avx512dq"), always_inline))
inline __m512 v_elu_f32_512(__m512 negcoef, __m512 poscoef, __m512 negipt, __m512 x) {
    const __m512 zero = _mm512_setzero_ps();
    __m512 scaled = _mm512_mul_ps(x, negipt);
    __m512 neg = _mm512_mul_ps(v_expm1_f32_512(scaled), negcoef);
    __m512 pos = _mm512_mul_ps(x, poscoef);
    return _mm512_mask_mov_ps(neg, _mm512_cmp_ps_mask(x, zero, _CMP_GE_OQ), pos);
}

// 512-bit twin of v_softplus_f32 using fast inline exp + log1p.
__attribute__((target("avx512f,avx512dq"), always_inline))
inline __m512 v_softplus_f32_512(__m512 beta, __m512 threshold, __m512 x) {
    const __m512 bx = _mm512_mul_ps(x, beta);
    // Above bx = 85, log1p(exp(bx)) == bx to float32 precision (< 1e-37 diff),
    // so clamping the effective threshold to <= 85 keeps exp(bx_safe) finite.
    const __m512 eff_thr = _mm512_min_ps(threshold, _mm512_set1_ps(85.0f));
    const __mmask16 above = _mm512_cmp_ps_mask(bx, eff_thr, _CMP_GT_OQ);
    const __mmask16 is_nan = _mm512_cmp_ps_mask(bx, bx, _CMP_UNORD_Q);
    const __m512 bx_safe = _mm512_mask_blend_ps(above | is_nan, bx, eff_thr);
    const __m512 e = v_exp_f32_512(bx_safe);
    const __m512 sp = _mm512_div_ps(v_log1p_f32_512_fast(e), beta);
    return _mm512_mask_mov_ps(_mm512_mask_mov_ps(sp, above, x), is_nan, bx);
}

// 512-bit twins of the sinc helpers above: same register-resident product, so
// the aliased destination case stays a single load-to-store span.
__attribute__((target("avx512f,avx512dq"), always_inline))
static inline __m512 v_sinc_f32_512(__m512 x) {
    const __m512 px = _mm512_mul_ps(_mm512_set1_ps(3.14159265358979323846f), x);
    const __mmask16 near_zero = _mm512_cmp_ps_mask(
        _mm512_andnot_ps(_mm512_set1_ps(kSignBitF512), px), _mm512_set1_ps(1e-30f), _CMP_LT_OQ);
    return _mm512_mask_mov_ps(_mm512_div_ps(tensorplay::tpsleef::sin(px), px),
                              near_zero, _mm512_set1_ps(1.0f));
}

__attribute__((target("avx512f,avx512dq"), always_inline))
static inline __m512d v_sinc_f64_512(__m512d x) {
    const __m512d px = _mm512_mul_pd(_mm512_set1_pd(3.14159265358979323846), x);
    const __mmask8 near_zero = _mm512_cmp_pd_mask(
        _mm512_andnot_pd(_mm512_set1_pd(-0.0), px), _mm512_set1_pd(1e-30), _CMP_LT_OQ);
    return _mm512_mask_mov_pd(_mm512_div_pd(tensorplay::tpsleef::sin(px), px),
                              near_zero, _mm512_set1_pd(1.0));
}

// 512-bit twin of v_entr_f32.
__attribute__((target("avx512f,avx512dq"), always_inline))
static inline __m512 v_entr_f32_512(__m512 x) {
    const __m512 zero = _mm512_setzero_ps();
    const __m512 r = _mm512_mul_ps(_mm512_xor_ps(x, _mm512_set1_ps(kSignBitF512)),
                                   tensorplay::tpsleef::log(x));
    __m512 out = _mm512_mask_blend_ps(_mm512_cmp_ps_mask(x, zero, _CMP_EQ_OQ),
                                      _mm512_set1_ps(-INFINITY), zero);
    out = _mm512_mask_blend_ps(_mm512_cmp_ps_mask(x, zero, _CMP_GT_OQ), out, r);
    return _mm512_mask_blend_ps(_mm512_cmp_ps_mask(x, x, _CMP_UNORD_Q), out, x);
}

__attribute__((target("avx512f,avx512dq"), always_inline))
inline __m512 apply16_f32(VOp op, VParams prm, __m512 x) {
    const __m512 one = _mm512_set1_ps(1.0f);
    const __m512 zero = _mm512_setzero_ps();
    const __m512 signbit = _mm512_set1_ps(kSignBitF512);
    switch (op) {
        case VOp::Abs: return _mm512_andnot_ps(signbit, x);
        case VOp::Neg: return _mm512_xor_ps(x, signbit);
        case VOp::Sign:
            return _mm512_maskz_or_ps(
                _mm512_cmp_ps_mask(x, zero, _CMP_NEQ_OQ),
                _mm512_and_ps(x, signbit), one);
        case VOp::Square: return _mm512_mul_ps(x, x);
        case VOp::Reciprocal: return _mm512_div_ps(one, x);
        case VOp::Sqrt: return _mm512_sqrt_ps(x);
        case VOp::Rsqrt: return _mm512_div_ps(one, _mm512_sqrt_ps(x));
        case VOp::Floor: return _mm512_floor_ps(x);
        case VOp::Ceil: return _mm512_ceil_ps(x);
        case VOp::Trunc: return _mm512_roundscale_ps(x, _MM_FROUND_TO_ZERO | _MM_FROUND_NO_EXC);
        case VOp::Round: return _mm512_roundscale_ps(x, _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC);
        case VOp::Frac: return _mm512_sub_ps(x, _mm512_roundscale_ps(x, _MM_FROUND_TO_ZERO | _MM_FROUND_NO_EXC));
        case VOp::Relu: return _mm512_max_ps(zero, x);
        case VOp::Exp: return tensorplay::tpsleef::exp(x);
        case VOp::Exp2: return tensorplay::tpsleef::exp2(x);
        case VOp::Expm1: return tensorplay::tpsleef::expm1(x);
        case VOp::Log: return tensorplay::tpsleef::log(x);
        case VOp::Entr: return v_entr_f32_512(x);
        case VOp::Log2: return tensorplay::tpsleef::log2(x);
        case VOp::Log10: return tensorplay::tpsleef::log10(x);
        case VOp::Log1p: return tensorplay::tpsleef::log1p(x);
        case VOp::Sin: return tensorplay::tpsleef::sin(x);
        case VOp::Sinc: return v_sinc_f32_512(x);
        case VOp::Cos: return tensorplay::tpsleef::cos(x);
        case VOp::Tan: return tensorplay::tpsleef::tan(x);
        case VOp::Asin: return tensorplay::tpsleef::asin(x);
        case VOp::Acos: return tensorplay::tpsleef::acos(x);
        case VOp::Atan: return tensorplay::tpsleef::atan(x);
        case VOp::Sinh: return tensorplay::tpsleef::sinh(x);
        case VOp::Cosh: return tensorplay::tpsleef::cosh(x);
        case VOp::Tanh: return v_tanh_f32_512(x);
        case VOp::Asinh: return tensorplay::tpsleef::asinh(x);
        case VOp::Acosh: {
            // Same repair as the 256-bit helper: the library's formula
            // squares x, which overflows for inputs past 1.8e19.
            const __m512 r = tensorplay::tpsleef::acosh(x);
            const __mmask16 big =
                _mm512_cmp_ps_mask(x, _mm512_set1_ps(1.8446744e19f), _CMP_GE_OQ);
            if (!big) return r;
            const __m512 fixed =
                _mm512_add_ps(tensorplay::tpsleef::log(x),
                              _mm512_set1_ps(0.69314718055994530942f));
            return _mm512_mask_blend_ps(big, r, fixed);
        }
        case VOp::Atanh: return tensorplay::tpsleef::atanh(x);
        case VOp::Erf: return v_erf_f32_512(x);
        case VOp::Erfc: return tensorplay::tpsleef::erfc(x);
        case VOp::Lgamma: return tensorplay::tpsleef::lgamma(x);
        case VOp::Sigmoid:
            // One divide answers the corners on its own; see the 256-bit note.
            return _mm512_div_ps(
                one, _mm512_add_ps(
                         one, tensorplay::tpsleef::exp(_mm512_xor_ps(x, signbit))));
        case VOp::LogSigmoid: {
            const __m512 a = _mm512_andnot_ps(signbit, x);
            return _mm512_sub_ps(_mm512_min_ps(zero, x),
                                 tensorplay::tpsleef::log1p(v_exp_f32_512(_mm512_xor_ps(a, signbit))));
        }
        case VOp::GeluNone: {
            const __m512 kAlpha = _mm512_set1_ps(0.7071067811865476f);
            const __m512 cdf =
                _mm512_add_ps(one, v_erf_f32_512(_mm512_mul_ps(kAlpha, x)));
            return _mm512_mul_ps(_mm512_mul_ps(_mm512_set1_ps(0.5f), x), cdf);
        }
        case VOp::GeluTanh:
            return v_gelu_tanh_f32_512(x, one);
        case VOp::Silu: {
            // x * rcp14_nr(den): corner-equivalent to x/den (see 256-bit note).
            __m512 den = _mm512_add_ps(one, tensorplay::tpsleef::exp(_mm512_xor_ps(x, signbit)));
            return _mm512_mul_ps(x, v_rcp_nr_ps(den));
        }
        case VOp::Mish: {
            __m512 sp = tensorplay::tpsleef::log(_mm512_add_ps(one, tensorplay::tpsleef::exp(x)));
            return _mm512_mul_ps(x, tensorplay::tpsleef::tanh(sp));
        }
        case VOp::Selu: {
            const __m512 lambda = _mm512_set1_ps(static_cast<float>(1.0507009873554804934193349852946));
            const __m512 alphalambda = _mm512_set1_ps(static_cast<float>(1.6732632423543772848170429916717 * 1.0507009873554804934193349852946));
            __m512 pos = _mm512_mul_ps(x, lambda);
            __m512 neg = _mm512_mul_ps(alphalambda, tensorplay::tpsleef::expm1(x));
            return _mm512_mask_mov_ps(neg, _mm512_cmp_ps_mask(x, zero, _CMP_GT_OQ), pos);
        }
        case VOp::Elu:
            return v_elu_f32_512(_mm512_set1_ps(static_cast<float>(prm.p0)),
                                 _mm512_set1_ps(static_cast<float>(prm.p1)),
                                 _mm512_set1_ps(static_cast<float>(prm.p2)), x);
        case VOp::Softplus:
            return v_softplus_f32_512(_mm512_set1_ps(static_cast<float>(prm.p0)),
                                      _mm512_set1_ps(static_cast<float>(prm.p1)), x);
        case VOp::Hardswish: {
            const __m512 three = _mm512_set1_ps(3.0f);
            const __m512 six = _mm512_set1_ps(6.0f);
            __m512 y = _mm512_add_ps(x, three);
            y = _mm512_min_ps(six, _mm512_max_ps(zero, y));
            return _mm512_div_ps(_mm512_mul_ps(x, y), six);
        }
        case VOp::Hardsigmoid: {
            const __m512 three = _mm512_set1_ps(3.0f);
            const __m512 six = _mm512_set1_ps(6.0f);
            __m512 y = _mm512_add_ps(x, three);
            y = _mm512_min_ps(six, _mm512_max_ps(zero, y));
            return _mm512_div_ps(y, six);
        }
        case VOp::LeakyRelu: {
            const __m512 slope = _mm512_set1_ps(static_cast<float>(prm.p0));
            __m512 neg = _mm512_mul_ps(slope, x);
            return _mm512_mask_mov_ps(x, _mm512_cmp_ps_mask(x, zero, _CMP_LT_OQ), neg);
        }
        case VOp::Softshrink: {
            const __m512 lam = _mm512_set1_ps(static_cast<float>(prm.p0));
            const __mmask16 nan_lanes = _mm512_cmp_ps_mask(x, x, _CMP_UNORD_Q);
            const __m512 hi = _mm512_mask_mov_ps(
                _mm512_mul_ps(x, zero),
                _mm512_cmp_ps_mask(x, lam, _CMP_GT_OQ) | nan_lanes,
                _mm512_sub_ps(x, lam));
            return _mm512_mask_mov_ps(
                hi,
                _mm512_cmp_ps_mask(x, _mm512_sub_ps(zero, lam), _CMP_LT_OQ) | nan_lanes,
                _mm512_add_ps(x, lam));
        }
        case VOp::Threshold: {
            const __m512 thr = _mm512_set1_ps(static_cast<float>(prm.p0));
            const __m512 val = _mm512_set1_ps(static_cast<float>(prm.p1));
            return _mm512_mask_mov_ps(x, _mm512_cmp_ps_mask(x, thr, _CMP_LE_OQ), val);
        }
        case VOp::Hardshrink: {
            const __m512 lam = _mm512_set1_ps(static_cast<float>(prm.p0));
            const __mmask16 in_band =
                _mm512_cmp_ps_mask(x, _mm512_sub_ps(zero, lam), _CMP_GE_OQ) &
                _mm512_cmp_ps_mask(x, lam, _CMP_LE_OQ);
            return _mm512_mask_mov_ps(x, in_band, zero);
        }
        case VOp::Hardtanh: {
            const __m512 lo = _mm512_set1_ps(static_cast<float>(prm.p0));
            const __m512 hi = _mm512_set1_ps(static_cast<float>(prm.p1));
            return _mm512_min_ps(hi, _mm512_max_ps(lo, x));
        }
        case VOp::Relu6:
            return _mm512_min_ps(_mm512_set1_ps(6.0f), _mm512_max_ps(zero, x));
        default: return x;
    }
}

#define TP_F32_SIMPLE_LOOP_16(EXPR)                                       \
    {                                                                     \
        if constexpr (kMayWalkBackward) {                                 \
            const int64_t n64 = n & ~int64_t(63);                         \
            const int64_t step = backward ? -64 : 64;                     \
            int64_t idx = backward ? (n64 - 64) : 0;                      \
            for (int64_t rem = n64; rem > 0; rem -= 64, idx += step) {    \
                const __m512 x0 = _mm512_loadu_ps(s + idx);               \
                const __m512 x1 = _mm512_loadu_ps(s + idx + 16);          \
                const __m512 x2 = _mm512_loadu_ps(s + idx + 32);          \
                const __m512 x3 = _mm512_loadu_ps(s + idx + 48);          \
                __m512 x = x0; const __m512 y0 = (EXPR);                  \
                x = x1;        const __m512 y1 = (EXPR);                  \
                x = x2;        const __m512 y2 = (EXPR);                  \
                x = x3;        const __m512 y3 = (EXPR);                  \
                _mm512_storeu_ps(d + idx,      y0);                       \
                _mm512_storeu_ps(d + idx + 16, y1);                       \
                _mm512_storeu_ps(d + idx + 32, y2);                       \
                _mm512_storeu_ps(d + idx + 48, y3);                       \
            }                                                             \
            i = n64;                                                      \
        } else {                                                          \
            for (; i + 64 <= n; i += 64) {                                \
                const __m512 x0 = _mm512_loadu_ps(s + i);                 \
                const __m512 x1 = _mm512_loadu_ps(s + i + 16);            \
                const __m512 x2 = _mm512_loadu_ps(s + i + 32);            \
                const __m512 x3 = _mm512_loadu_ps(s + i + 48);            \
                __m512 x = x0; const __m512 y0 = (EXPR);                  \
                x = x1;        const __m512 y1 = (EXPR);                  \
                x = x2;        const __m512 y2 = (EXPR);                  \
                x = x3;        const __m512 y3 = (EXPR);                  \
                _mm512_storeu_ps(d + i,      y0);                         \
                _mm512_storeu_ps(d + i + 16, y1);                         \
                _mm512_storeu_ps(d + i + 32, y2);                         \
                _mm512_storeu_ps(d + i + 48, y3);                         \
            }                                                             \
        }                                                                 \
        for (; i + 16 <= n; i += 16) {                                    \
            __m512 x = _mm512_loadu_ps(s + i);                            \
            _mm512_storeu_ps(d + i, (EXPR));                              \
        }                                                                 \
    }

#define TP_F32_SIMPLE_LOOP_16_PINNED(EXPR)                                \
    {                                                                     \
        if constexpr (kMayWalkBackward) {                                 \
            const int64_t n64 = n & ~int64_t(63);                         \
            const int64_t step = backward ? -64 : 64;                     \
            int64_t idx = backward ? (n64 - 64) : 0;                      \
            for (int64_t rem = n64; rem > 0; rem -= 64, idx += step) {    \
                __m512 x0 = _mm512_loadu_ps(s + idx);                     \
                __m512 x1 = _mm512_loadu_ps(s + idx + 16);                \
                __m512 x2 = _mm512_loadu_ps(s + idx + 32);                \
                __m512 x3 = _mm512_loadu_ps(s + idx + 48);                \
                asm("" : "+v"(x0), "+v"(x1), "+v"(x2), "+v"(x3));         \
                __m512 x = x0; const __m512 y0 = (EXPR);                  \
                x = x1;        const __m512 y1 = (EXPR);                  \
                x = x2;        const __m512 y2 = (EXPR);                  \
                x = x3;        const __m512 y3 = (EXPR);                  \
                _mm512_storeu_ps(d + idx,      y0);                       \
                _mm512_storeu_ps(d + idx + 16, y1);                       \
                _mm512_storeu_ps(d + idx + 32, y2);                       \
                _mm512_storeu_ps(d + idx + 48, y3);                       \
            }                                                             \
            i = n64;                                                      \
        } else {                                                          \
            for (; i + 64 <= n; i += 64) {                                \
                __m512 x0 = _mm512_loadu_ps(s + i);                       \
                __m512 x1 = _mm512_loadu_ps(s + i + 16);                  \
                __m512 x2 = _mm512_loadu_ps(s + i + 32);                  \
                __m512 x3 = _mm512_loadu_ps(s + i + 48);                  \
                asm("" : "+v"(x0), "+v"(x1), "+v"(x2), "+v"(x3));         \
                __m512 x = x0; const __m512 y0 = (EXPR);                  \
                x = x1;        const __m512 y1 = (EXPR);                  \
                x = x2;        const __m512 y2 = (EXPR);                  \
                x = x3;        const __m512 y3 = (EXPR);                  \
                _mm512_storeu_ps(d + i,      y0);                         \
                _mm512_storeu_ps(d + i + 16, y1);                         \
                _mm512_storeu_ps(d + i + 32, y2);                         \
                _mm512_storeu_ps(d + i + 48, y3);                         \
            }                                                             \
        }                                                                 \
        for (; i + 16 <= n; i += 16) {                                    \
            __m512 x = _mm512_loadu_ps(s + i);                            \
            asm("" : "+v"(x));                                            \
            _mm512_storeu_ps(d + i, (EXPR));                              \
        }                                                                 \
    }

// Compact L1i-hot simple bandwidth-bound AVX-512 loops (disjoint & aliased).
#define TP_F32_SIMPLE_SWITCH_AVX512                                               \
    const __m512 one = _mm512_set1_ps(1.0f);                                      \
    const __m512 zero = _mm512_setzero_ps();                                      \
    const __m512 signbit = _mm512_set1_ps(kSignBitF512);                          \
    int64_t i = 0;                                                                \
    switch (op) {                                                                 \
        case VOp::Abs:                                                            \
            TP_F32_SIMPLE_LOOP_16(_mm512_andnot_ps(signbit, x));                  \
            break;                                                                \
        case VOp::Neg:                                                            \
            TP_F32_SIMPLE_LOOP_16(_mm512_xor_ps(x, signbit));                     \
            break;                                                                \
        case VOp::Sign:                                                           \
            TP_F32_SIMPLE_LOOP_16_PINNED(_mm512_maskz_or_ps(                      \
                _mm512_cmp_ps_mask(x, zero, _CMP_NEQ_OQ),                         \
                _mm512_and_ps(x, signbit), one));                                 \
            break;                                                                \
        case VOp::Square:                                                         \
            TP_F32_SIMPLE_LOOP_16_PINNED(_mm512_mul_ps(x, x));                    \
            break;                                                                \
        case VOp::Floor:                                                          \
            TP_F32_SIMPLE_LOOP_16(_mm512_floor_ps(x));                            \
            break;                                                                \
        case VOp::Ceil:                                                           \
            TP_F32_SIMPLE_LOOP_16(_mm512_ceil_ps(x));                             \
            break;                                                                \
        case VOp::Trunc:                                                          \
            TP_F32_SIMPLE_LOOP_16(                                                \
                _mm512_roundscale_ps(x, _MM_FROUND_TO_ZERO | _MM_FROUND_NO_EXC)); \
            break;                                                                \
        case VOp::Round:                                                          \
            TP_F32_SIMPLE_LOOP_16(                                                \
                _mm512_roundscale_ps(x, _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC)); \
            break;                                                                \
        case VOp::Frac:                                                           \
            TP_F32_SIMPLE_LOOP_16_PINNED(_mm512_sub_ps(                           \
                x, _mm512_roundscale_ps(x, _MM_FROUND_TO_ZERO | _MM_FROUND_NO_EXC))); \
            break;                                                                \
        case VOp::Relu:                                                           \
            TP_F32_SIMPLE_LOOP_16(_mm512_max_ps(zero, x));                        \
            break;                                                                \
        case VOp::Relu6: {                                                        \
            const __m512 six = _mm512_set1_ps(6.0f);                              \
            TP_F32_SIMPLE_LOOP_16(_mm512_min_ps(six, _mm512_max_ps(zero, x)));    \
            break;                                                                \
        }                                                                         \
        case VOp::Hardtanh: {                                                     \
            const __m512 lo = _mm512_set1_ps(static_cast<float>(prm.p0));         \
            const __m512 hi = _mm512_set1_ps(static_cast<float>(prm.p1));         \
            TP_F32_SIMPLE_LOOP_16(_mm512_min_ps(hi, _mm512_max_ps(lo, x)));       \
            break;                                                                \
        }                                                                         \
        case VOp::LeakyRelu: {                                                    \
            const float sl = static_cast<float>(prm.p0);                          \
            const __m512 slope = _mm512_set1_ps(sl);                              \
            if (sl > 0.0f && sl <= 1.0f) {                                        \
                TP_F32_SIMPLE_LOOP_16_PINNED(_mm512_max_ps(_mm512_mul_ps(slope, x), x)); \
            } else if (sl > 1.0f && std::isfinite(sl)) {                          \
                TP_F32_SIMPLE_LOOP_16_PINNED(_mm512_min_ps(_mm512_mul_ps(slope, x), x)); \
            } else {                                                              \
                TP_F32_SIMPLE_LOOP_16_PINNED(_mm512_mask_mul_ps(                  \
                    x, _mm512_cmp_ps_mask(x, zero, _CMP_LT_OQ), x, slope));       \
            }                                                                     \
            break;                                                                \
        }                                                                         \
        case VOp::Hardswish: {                                                    \
            const __m512 three = _mm512_set1_ps(3.0f);                            \
            const __m512 six = _mm512_set1_ps(6.0f);                              \
            const __m512 inv_six = _mm512_set1_ps(1.0f / 6.0f);                   \
            TP_F32_SIMPLE_LOOP_16_PINNED(_mm512_mul_ps(                           \
                _mm512_mul_ps(x, _mm512_min_ps(six, _mm512_max_ps(zero, _mm512_add_ps(x, three)))), \
                inv_six));                                                        \
            break;                                                                \
        }                                                                         \
        case VOp::Hardsigmoid: {                                                  \
            const __m512 inv_six = _mm512_set1_ps(1.0f / 6.0f);                   \
            const __m512 half = _mm512_set1_ps(0.5f);                             \
            TP_F32_SIMPLE_LOOP_16(_mm512_min_ps(                                  \
                one, _mm512_max_ps(zero, _mm512_fmadd_ps(x, inv_six, half))));    \
            break;                                                                \
        }                                                                         \
        case VOp::Threshold: {                                                    \
            const float tv = static_cast<float>(prm.p0);                          \
            const float rv = static_cast<float>(prm.p1);                          \
            const __m512 thr = _mm512_set1_ps(tv);                                \
            if (rv == 0.0f && !std::signbit(rv)) {                                \
                TP_F32_SIMPLE_LOOP_16_PINNED(_mm512_maskz_mov_ps(                 \
                    _mm512_cmp_ps_mask(x, thr, _CMP_NLE_UQ), x));                 \
            } else {                                                              \
                const __m512 val = _mm512_set1_ps(rv);                            \
                TP_F32_SIMPLE_LOOP_16_PINNED(_mm512_mask_mov_ps(                  \
                    x, _mm512_cmp_ps_mask(x, thr, _CMP_LE_OQ), val));             \
            }                                                                     \
            break;                                                                \
        }                                                                         \
        case VOp::Hardshrink: {                                                   \
            const __m512 lam = _mm512_set1_ps(static_cast<float>(prm.p0));        \
            TP_F32_SIMPLE_LOOP_16_PINNED(_mm512_maskz_mov_ps(                     \
                _mm512_cmp_ps_mask(_mm512_andnot_ps(signbit, x), lam, _CMP_NLE_UQ), \
                x));                                                              \
            break;                                                                \
        }                                                                         \
        case VOp::Softshrink: {                                                   \
            const __m512 lam = _mm512_set1_ps(static_cast<float>(prm.p0));        \
            const __m512 nlam = _mm512_sub_ps(zero, lam);                         \
            TP_F32_SIMPLE_LOOP_16_PINNED(_mm512_mask_mov_ps(                      \
                _mm512_mask_mov_ps(                                               \
                    _mm512_mul_ps(x, zero),                                       \
                    _mm512_cmp_ps_mask(x, lam, _CMP_GT_OQ) |                      \
                        _mm512_cmp_ps_mask(x, x, _CMP_UNORD_Q),                   \
                    _mm512_sub_ps(x, lam)),                                       \
                _mm512_cmp_ps_mask(x, nlam, _CMP_LT_OQ),                          \
                _mm512_add_ps(x, lam)));                                          \
            break;                                                                \
        }                                                                         \
        default: break;                                                           \
    }                                                                             \
    for (; i < n; ++i) d[i] = scalar_apply_simple_f32(op, prm, s[i]);

__attribute__((target("avx512f,avx512dq"), noinline))
static void f32_simple_chunk_avx512_restrict(VOp op, VParams prm,
                                             const float* __restrict s,
                                             float* __restrict d, int64_t n) {
    constexpr bool kMayWalkBackward = true;
    const bool backward = should_walk_backward_f32(s, d, true);
    TP_F32_SIMPLE_SWITCH_AVX512
}

__attribute__((target("avx512f,avx512dq"), noinline))
static void f32_simple_chunk_avx512_alias(VOp op, VParams prm,
                                          const float* s, float* d, int64_t n) {
    constexpr bool kMayWalkBackward = false;
    constexpr bool backward = false;
    (void)backward;
    TP_F32_SIMPLE_SWITCH_AVX512
}
#undef TP_F32_SIMPLE_SWITCH_AVX512
#undef TP_F32_SIMPLE_LOOP_16_PINNED

__attribute__((target("avx512f,avx512dq"), noinline))
static void f32_chunk_avx512(VOp op, VParams prm, const float* src, float* dst, int64_t b, int64_t e) {
    const float* s = src + b;
    float* d = dst + b;
    const int64_t n = e - b;
    constexpr bool kMayWalkBackward = true;
    const bool disjoint = ranges_disjoint_f32(s, d, n);
    const bool backward = should_walk_backward_f32(s, d, disjoint);
    const __m512 one = _mm512_set1_ps(1.0f);
    const __m512 zero = _mm512_setzero_ps();
    const __m512 signbit = _mm512_set1_ps(kSignBitF512);
    int64_t i = 0;
    switch (op) {
        case VOp::Reciprocal: {
            const __m512 lo = _mm512_set1_ps(1.0e-37f);
            const __m512 hi = _mm512_set1_ps(1.0e37f);
            const int64_t n64 = n & ~int64_t(63);
            const int64_t step = backward ? -64 : 64;
            int64_t idx = backward ? (n64 - 64) : 0;
            for (int64_t rem = n64; rem > 0; rem -= 64, idx += step) {
                const __m512 x0 = _mm512_loadu_ps(s + idx);
                const __m512 x1 = _mm512_loadu_ps(s + idx + 16);
                const __m512 x2 = _mm512_loadu_ps(s + idx + 32);
                const __m512 x3 = _mm512_loadu_ps(s + idx + 48);
                const __m512 a0 = _mm512_andnot_ps(signbit, x0);
                const __m512 a1 = _mm512_andnot_ps(signbit, x1);
                const __m512 a2 = _mm512_andnot_ps(signbit, x2);
                const __m512 a3 = _mm512_andnot_ps(signbit, x3);
                const __mmask16 bad =
                    _mm512_cmp_ps_mask(a0, lo, _CMP_NGE_UQ) | _mm512_cmp_ps_mask(a0, hi, _CMP_NLE_UQ) |
                    _mm512_cmp_ps_mask(a1, lo, _CMP_NGE_UQ) | _mm512_cmp_ps_mask(a1, hi, _CMP_NLE_UQ) |
                    _mm512_cmp_ps_mask(a2, lo, _CMP_NGE_UQ) | _mm512_cmp_ps_mask(a2, hi, _CMP_NLE_UQ) |
                    _mm512_cmp_ps_mask(a3, lo, _CMP_NGE_UQ) | _mm512_cmp_ps_mask(a3, hi, _CMP_NLE_UQ);
                if (bad == 0) {
                    const __m512 y0 = v_rcp_nr_ps(x0);
                    const __m512 y1 = v_rcp_nr_ps(x1);
                    const __m512 y2 = v_rcp_nr_ps(x2);
                    const __m512 y3 = v_rcp_nr_ps(x3);
                    _mm512_storeu_ps(d + idx,      y0);
                    _mm512_storeu_ps(d + idx + 16, y1);
                    _mm512_storeu_ps(d + idx + 32, y2);
                    _mm512_storeu_ps(d + idx + 48, y3);
                } else {
                    _mm512_storeu_ps(d + idx,      _mm512_div_ps(one, x0));
                    _mm512_storeu_ps(d + idx + 16, _mm512_div_ps(one, x1));
                    _mm512_storeu_ps(d + idx + 32, _mm512_div_ps(one, x2));
                    _mm512_storeu_ps(d + idx + 48, _mm512_div_ps(one, x3));
                }
            }
            i = n64;
            for (; i + 16 <= n; i += 16) {
                _mm512_storeu_ps(d + i, _mm512_div_ps(one, _mm512_loadu_ps(s + i)));
            }
            break;
        }
        case VOp::Sqrt: {
            const __m512 lo = _mm512_set1_ps(1.1754944e-38f);
            const __m512 hi = _mm512_set1_ps(1.0e37f);
            const __m512 half = _mm512_set1_ps(0.5f);
            const int64_t n64 = n & ~int64_t(63);
            const int64_t step = backward ? -64 : 64;
            int64_t idx = backward ? (n64 - 64) : 0;
            for (int64_t rem = n64; rem > 0; rem -= 64, idx += step) {
                const __m512 x0 = _mm512_loadu_ps(s + idx);
                const __m512 x1 = _mm512_loadu_ps(s + idx + 16);
                const __m512 x2 = _mm512_loadu_ps(s + idx + 32);
                const __m512 x3 = _mm512_loadu_ps(s + idx + 48);
                const __mmask16 bad =
                    _mm512_cmp_ps_mask(x0, lo, _CMP_NGE_UQ) | _mm512_cmp_ps_mask(x0, hi, _CMP_NLE_UQ) |
                    _mm512_cmp_ps_mask(x1, lo, _CMP_NGE_UQ) | _mm512_cmp_ps_mask(x1, hi, _CMP_NLE_UQ) |
                    _mm512_cmp_ps_mask(x2, lo, _CMP_NGE_UQ) | _mm512_cmp_ps_mask(x2, hi, _CMP_NLE_UQ) |
                    _mm512_cmp_ps_mask(x3, lo, _CMP_NGE_UQ) | _mm512_cmp_ps_mask(x3, hi, _CMP_NLE_UQ);
                if (bad == 0) {
                    const __m512 y0 = v_sqrt_nr_f32_512(x0, half);
                    const __m512 y1 = v_sqrt_nr_f32_512(x1, half);
                    const __m512 y2 = v_sqrt_nr_f32_512(x2, half);
                    const __m512 y3 = v_sqrt_nr_f32_512(x3, half);
                    _mm512_storeu_ps(d + idx,      y0);
                    _mm512_storeu_ps(d + idx + 16, y1);
                    _mm512_storeu_ps(d + idx + 32, y2);
                    _mm512_storeu_ps(d + idx + 48, y3);
                } else {
                    _mm512_storeu_ps(d + idx,      _mm512_sqrt_ps(x0));
                    _mm512_storeu_ps(d + idx + 16, _mm512_sqrt_ps(x1));
                    _mm512_storeu_ps(d + idx + 32, _mm512_sqrt_ps(x2));
                    _mm512_storeu_ps(d + idx + 48, _mm512_sqrt_ps(x3));
                }
            }
            i = n64;
            for (; i + 16 <= n; i += 16) {
                _mm512_storeu_ps(d + i, _mm512_sqrt_ps(_mm512_loadu_ps(s + i)));
            }
            break;
        }
        case VOp::Rsqrt: {
            const __m512 lo = _mm512_set1_ps(1.1754944e-38f);
            const __m512 hi = _mm512_set1_ps(1.0e37f);
            const __m512 half = _mm512_set1_ps(0.5f);
            const __m512 three = _mm512_set1_ps(3.0f);
            for (; i + 64 <= n; i += 64) {
                __m512 x0 = _mm512_loadu_ps(s + i);
                __m512 x1 = _mm512_loadu_ps(s + i + 16);
                __m512 x2 = _mm512_loadu_ps(s + i + 32);
                __m512 x3 = _mm512_loadu_ps(s + i + 48);
                __mmask16 bad =
                    _mm512_cmp_ps_mask(x0, lo, _CMP_NGE_UQ) | _mm512_cmp_ps_mask(x0, hi, _CMP_NLE_UQ) |
                    _mm512_cmp_ps_mask(x1, lo, _CMP_NGE_UQ) | _mm512_cmp_ps_mask(x1, hi, _CMP_NLE_UQ) |
                    _mm512_cmp_ps_mask(x2, lo, _CMP_NGE_UQ) | _mm512_cmp_ps_mask(x2, hi, _CMP_NLE_UQ) |
                    _mm512_cmp_ps_mask(x3, lo, _CMP_NGE_UQ) | _mm512_cmp_ps_mask(x3, hi, _CMP_NLE_UQ);
                if (bad == 0) {
                    __m512 y0 = _mm512_rsqrt14_ps(x0);
                    __m512 y1 = _mm512_rsqrt14_ps(x1);
                    __m512 y2 = _mm512_rsqrt14_ps(x2);
                    __m512 y3 = _mm512_rsqrt14_ps(x3);
                    y0 = _mm512_mul_ps(_mm512_mul_ps(half, y0), _mm512_fnmadd_ps(_mm512_mul_ps(x0, y0), y0, three));
                    y1 = _mm512_mul_ps(_mm512_mul_ps(half, y1), _mm512_fnmadd_ps(_mm512_mul_ps(x1, y1), y1, three));
                    y2 = _mm512_mul_ps(_mm512_mul_ps(half, y2), _mm512_fnmadd_ps(_mm512_mul_ps(x2, y2), y2, three));
                    y3 = _mm512_mul_ps(_mm512_mul_ps(half, y3), _mm512_fnmadd_ps(_mm512_mul_ps(x3, y3), y3, three));
                    _mm512_storeu_ps(d + i,      y0);
                    _mm512_storeu_ps(d + i + 16, y1);
                    _mm512_storeu_ps(d + i + 32, y2);
                    _mm512_storeu_ps(d + i + 48, y3);
                } else {
                    _mm512_storeu_ps(d + i,      _mm512_div_ps(one, _mm512_sqrt_ps(x0)));
                    _mm512_storeu_ps(d + i + 16, _mm512_div_ps(one, _mm512_sqrt_ps(x1)));
                    _mm512_storeu_ps(d + i + 32, _mm512_div_ps(one, _mm512_sqrt_ps(x2)));
                    _mm512_storeu_ps(d + i + 48, _mm512_div_ps(one, _mm512_sqrt_ps(x3)));
                }
            }
            for (; i + 16 <= n; i += 16) {
                __m512 x = _mm512_loadu_ps(s + i);
                _mm512_storeu_ps(d + i, _mm512_div_ps(one, _mm512_sqrt_ps(x)));
            }
            break;
        }
        case VOp::Exp: {
            const __m512 exp_lim = _mm512_set1_ps(87.0f);
            const int64_t n64 = n & ~int64_t(63);
            const int64_t step = backward ? -64 : 64;
            int64_t idx = backward ? (n64 - 64) : 0;
            for (int64_t rem = n64; rem > 0; rem -= 64, idx += step) {
                const __m512 x0 = _mm512_loadu_ps(s + idx);
                const __m512 x1 = _mm512_loadu_ps(s + idx + 16);
                const __m512 x2 = _mm512_loadu_ps(s + idx + 32);
                const __m512 x3 = _mm512_loadu_ps(s + idx + 48);
                const __mmask16 bad =
                    _mm512_cmp_ps_mask(_mm512_andnot_ps(signbit, x0), exp_lim, _CMP_NLE_UQ) |
                    _mm512_cmp_ps_mask(_mm512_andnot_ps(signbit, x1), exp_lim, _CMP_NLE_UQ) |
                    _mm512_cmp_ps_mask(_mm512_andnot_ps(signbit, x2), exp_lim, _CMP_NLE_UQ) |
                    _mm512_cmp_ps_mask(_mm512_andnot_ps(signbit, x3), exp_lim, _CMP_NLE_UQ);
                if (bad == 0) {
                    const __m512 y0 = v_exp_f32_512_fast(x0);
                    const __m512 y1 = v_exp_f32_512_fast(x1);
                    const __m512 y2 = v_exp_f32_512_fast(x2);
                    const __m512 y3 = v_exp_f32_512_fast(x3);
                    _mm512_storeu_ps(d + idx,      y0);
                    _mm512_storeu_ps(d + idx + 16, y1);
                    _mm512_storeu_ps(d + idx + 32, y2);
                    _mm512_storeu_ps(d + idx + 48, y3);
                } else {
                    const __m512 ovf = _mm512_set1_ps(89.0f);
                    const __mmask16 all_ovf =
                        _mm512_cmp_ps_mask(x0, ovf, _CMP_GT_OQ) &
                        _mm512_cmp_ps_mask(x1, ovf, _CMP_GT_OQ) &
                        _mm512_cmp_ps_mask(x2, ovf, _CMP_GT_OQ) &
                        _mm512_cmp_ps_mask(x3, ovf, _CMP_GT_OQ);
                    if (all_ovf == static_cast<__mmask16>(0xffff)) {
                        const __m512 vinf = _mm512_set1_ps(INFINITY);
                        _mm512_storeu_ps(d + idx,      vinf);
                        _mm512_storeu_ps(d + idx + 16, vinf);
                        _mm512_storeu_ps(d + idx + 32, vinf);
                        _mm512_storeu_ps(d + idx + 48, vinf);
                    } else {
                        const __m512 udf = _mm512_set1_ps(-104.0f);
                        const __mmask16 all_udf =
                            _mm512_cmp_ps_mask(x0, udf, _CMP_LT_OQ) &
                            _mm512_cmp_ps_mask(x1, udf, _CMP_LT_OQ) &
                            _mm512_cmp_ps_mask(x2, udf, _CMP_LT_OQ) &
                            _mm512_cmp_ps_mask(x3, udf, _CMP_LT_OQ);
                        if (all_udf == static_cast<__mmask16>(0xffff)) {
                            _mm512_storeu_ps(d + idx,      zero);
                            _mm512_storeu_ps(d + idx + 16, zero);
                            _mm512_storeu_ps(d + idx + 32, zero);
                            _mm512_storeu_ps(d + idx + 48, zero);
                        } else {
                            const __m512 y0 = v_exp_f32_512(x0);
                            const __m512 y1 = v_exp_f32_512(x1);
                            const __m512 y2 = v_exp_f32_512(x2);
                            const __m512 y3 = v_exp_f32_512(x3);
                            _mm512_storeu_ps(d + idx,      y0);
                            _mm512_storeu_ps(d + idx + 16, y1);
                            _mm512_storeu_ps(d + idx + 32, y2);
                            _mm512_storeu_ps(d + idx + 48, y3);
                        }
                    }
                }
            }
            i = n64;
            for (; i + 16 <= n; i += 16) {
                _mm512_storeu_ps(d + i, v_exp_f32_512(_mm512_loadu_ps(s + i)));
            }
            break;
        }
        case VOp::Exp2: {
            const __m512 lim = _mm512_set1_ps(126.0f);
            for (; i + 64 <= n; i += 64) {
                const __m512 x0 = _mm512_loadu_ps(s + i);
                const __m512 x1 = _mm512_loadu_ps(s + i + 16);
                const __m512 x2 = _mm512_loadu_ps(s + i + 32);
                const __m512 x3 = _mm512_loadu_ps(s + i + 48);
                const __mmask16 bad =
                    _mm512_cmp_ps_mask(_mm512_andnot_ps(signbit, x0), lim, _CMP_NLE_UQ) |
                    _mm512_cmp_ps_mask(_mm512_andnot_ps(signbit, x1), lim, _CMP_NLE_UQ) |
                    _mm512_cmp_ps_mask(_mm512_andnot_ps(signbit, x2), lim, _CMP_NLE_UQ) |
                    _mm512_cmp_ps_mask(_mm512_andnot_ps(signbit, x3), lim, _CMP_NLE_UQ);
                if (bad == 0) {
                    const __m512 y0 = v_exp2_f32_512_fast(x0);
                    const __m512 y1 = v_exp2_f32_512_fast(x1);
                    const __m512 y2 = v_exp2_f32_512_fast(x2);
                    const __m512 y3 = v_exp2_f32_512_fast(x3);
                    _mm512_storeu_ps(d + i,      y0);
                    _mm512_storeu_ps(d + i + 16, y1);
                    _mm512_storeu_ps(d + i + 32, y2);
                    _mm512_storeu_ps(d + i + 48, y3);
                } else {
                    _mm512_storeu_ps(d + i,      tensorplay::tpsleef::exp2(x0));
                    _mm512_storeu_ps(d + i + 16, tensorplay::tpsleef::exp2(x1));
                    _mm512_storeu_ps(d + i + 32, tensorplay::tpsleef::exp2(x2));
                    _mm512_storeu_ps(d + i + 48, tensorplay::tpsleef::exp2(x3));
                }
            }
            for (; i + 16 <= n; i += 16) {
                _mm512_storeu_ps(d + i, tensorplay::tpsleef::exp2(_mm512_loadu_ps(s + i)));
            }
            break;
        }
        case VOp::Expm1:
            TP_F32_SIMPLE_LOOP_16(v_expm1_f32_512(x));
            break;
        case VOp::Tanh:
            TP_F32_SIMPLE_LOOP_16(v_tanh_f32_512(x));
            break;
        case VOp::Sigmoid: {
            const __m512 sig_lim = _mm512_set1_ps(87.0f);
            for (; i + 64 <= n; i += 64) {
                const __m512 x0 = _mm512_loadu_ps(s + i);
                const __m512 x1 = _mm512_loadu_ps(s + i + 16);
                const __m512 x2 = _mm512_loadu_ps(s + i + 32);
                const __m512 x3 = _mm512_loadu_ps(s + i + 48);
                const __mmask16 bad =
                    _mm512_cmp_ps_mask(_mm512_andnot_ps(signbit, x0), sig_lim, _CMP_NLE_UQ) |
                    _mm512_cmp_ps_mask(_mm512_andnot_ps(signbit, x1), sig_lim, _CMP_NLE_UQ) |
                    _mm512_cmp_ps_mask(_mm512_andnot_ps(signbit, x2), sig_lim, _CMP_NLE_UQ) |
                    _mm512_cmp_ps_mask(_mm512_andnot_ps(signbit, x3), sig_lim, _CMP_NLE_UQ);
                if (bad == 0) {
                    const __m512 y0 = v_sigmoid_f32_512_fast(x0, one, signbit);
                    const __m512 y1 = v_sigmoid_f32_512_fast(x1, one, signbit);
                    const __m512 y2 = v_sigmoid_f32_512_fast(x2, one, signbit);
                    const __m512 y3 = v_sigmoid_f32_512_fast(x3, one, signbit);
                    _mm512_storeu_ps(d + i,      y0);
                    _mm512_storeu_ps(d + i + 16, y1);
                    _mm512_storeu_ps(d + i + 32, y2);
                    _mm512_storeu_ps(d + i + 48, y3);
                } else {
                    const __m512 y0 = v_sigmoid_f32_512(x0, one, signbit);
                    const __m512 y1 = v_sigmoid_f32_512(x1, one, signbit);
                    const __m512 y2 = v_sigmoid_f32_512(x2, one, signbit);
                    const __m512 y3 = v_sigmoid_f32_512(x3, one, signbit);
                    _mm512_storeu_ps(d + i,      y0);
                    _mm512_storeu_ps(d + i + 16, y1);
                    _mm512_storeu_ps(d + i + 32, y2);
                    _mm512_storeu_ps(d + i + 48, y3);
                }
            }
            for (; i + 16 <= n; i += 16) {
                _mm512_storeu_ps(d + i, v_sigmoid_f32_512(_mm512_loadu_ps(s + i), one, signbit));
            }
            break;
        }
        case VOp::LogSigmoid: {
            const __m512 ls_lim = _mm512_set1_ps(87.0f);
            for (; i + 64 <= n; i += 64) {
                const __m512 x0 = _mm512_loadu_ps(s + i);
                const __m512 x1 = _mm512_loadu_ps(s + i + 16);
                const __m512 x2 = _mm512_loadu_ps(s + i + 32);
                const __m512 x3 = _mm512_loadu_ps(s + i + 48);
                const __m512 a0 = _mm512_andnot_ps(signbit, x0);
                const __m512 a1 = _mm512_andnot_ps(signbit, x1);
                const __m512 a2 = _mm512_andnot_ps(signbit, x2);
                const __m512 a3 = _mm512_andnot_ps(signbit, x3);
                const __mmask16 bad =
                    _mm512_cmp_ps_mask(a0, ls_lim, _CMP_NLE_UQ) |
                    _mm512_cmp_ps_mask(a1, ls_lim, _CMP_NLE_UQ) |
                    _mm512_cmp_ps_mask(a2, ls_lim, _CMP_NLE_UQ) |
                    _mm512_cmp_ps_mask(a3, ls_lim, _CMP_NLE_UQ);
                if (bad == 0) {
                    const __m512 y0 = _mm512_sub_ps(_mm512_min_ps(zero, x0), v_log1p_f32_512_fast(v_exp_f32_512_fast(_mm512_xor_ps(a0, signbit))));
                    const __m512 y1 = _mm512_sub_ps(_mm512_min_ps(zero, x1), v_log1p_f32_512_fast(v_exp_f32_512_fast(_mm512_xor_ps(a1, signbit))));
                    const __m512 y2 = _mm512_sub_ps(_mm512_min_ps(zero, x2), v_log1p_f32_512_fast(v_exp_f32_512_fast(_mm512_xor_ps(a2, signbit))));
                    const __m512 y3 = _mm512_sub_ps(_mm512_min_ps(zero, x3), v_log1p_f32_512_fast(v_exp_f32_512_fast(_mm512_xor_ps(a3, signbit))));
                    _mm512_storeu_ps(d + i,      y0);
                    _mm512_storeu_ps(d + i + 16, y1);
                    _mm512_storeu_ps(d + i + 32, y2);
                    _mm512_storeu_ps(d + i + 48, y3);
                } else {
                    _mm512_storeu_ps(d + i,      _mm512_sub_ps(_mm512_min_ps(zero, x0), tensorplay::tpsleef::log1p(v_exp_f32_512(_mm512_xor_ps(a0, signbit)))));
                    _mm512_storeu_ps(d + i + 16, _mm512_sub_ps(_mm512_min_ps(zero, x1), tensorplay::tpsleef::log1p(v_exp_f32_512(_mm512_xor_ps(a1, signbit)))));
                    _mm512_storeu_ps(d + i + 32, _mm512_sub_ps(_mm512_min_ps(zero, x2), tensorplay::tpsleef::log1p(v_exp_f32_512(_mm512_xor_ps(a2, signbit)))));
                    _mm512_storeu_ps(d + i + 48, _mm512_sub_ps(_mm512_min_ps(zero, x3), tensorplay::tpsleef::log1p(v_exp_f32_512(_mm512_xor_ps(a3, signbit)))));
                }
            }
            for (; i + 16 <= n; i += 16) {
                const __m512 x = _mm512_loadu_ps(s + i);
                const __m512 a = _mm512_andnot_ps(signbit, x);
                _mm512_storeu_ps(d + i, _mm512_sub_ps(_mm512_min_ps(zero, x),
                                                      tensorplay::tpsleef::log1p(v_exp_f32_512(_mm512_xor_ps(a, signbit)))));
            }
            break;
        }
        case VOp::Silu: {
            const __m512 silu_lim = _mm512_set1_ps(87.0f);
            for (; i + 64 <= n; i += 64) {
                const __m512 x0 = _mm512_loadu_ps(s + i);
                const __m512 x1 = _mm512_loadu_ps(s + i + 16);
                const __m512 x2 = _mm512_loadu_ps(s + i + 32);
                const __m512 x3 = _mm512_loadu_ps(s + i + 48);
                const __mmask16 bad =
                    _mm512_cmp_ps_mask(_mm512_andnot_ps(signbit, x0), silu_lim, _CMP_NLE_UQ) |
                    _mm512_cmp_ps_mask(_mm512_andnot_ps(signbit, x1), silu_lim, _CMP_NLE_UQ) |
                    _mm512_cmp_ps_mask(_mm512_andnot_ps(signbit, x2), silu_lim, _CMP_NLE_UQ) |
                    _mm512_cmp_ps_mask(_mm512_andnot_ps(signbit, x3), silu_lim, _CMP_NLE_UQ);
                if (bad == 0) {
                    const __m512 y0 = _mm512_mul_ps(x0, v_sigmoid_f32_512_fast(x0, one, signbit));
                    const __m512 y1 = _mm512_mul_ps(x1, v_sigmoid_f32_512_fast(x1, one, signbit));
                    const __m512 y2 = _mm512_mul_ps(x2, v_sigmoid_f32_512_fast(x2, one, signbit));
                    const __m512 y3 = _mm512_mul_ps(x3, v_sigmoid_f32_512_fast(x3, one, signbit));
                    _mm512_storeu_ps(d + i,      y0);
                    _mm512_storeu_ps(d + i + 16, y1);
                    _mm512_storeu_ps(d + i + 32, y2);
                    _mm512_storeu_ps(d + i + 48, y3);
                } else {
                    const __m512 y0 = _mm512_mul_ps(x0, v_sigmoid_f32_512(x0, one, signbit));
                    const __m512 y1 = _mm512_mul_ps(x1, v_sigmoid_f32_512(x1, one, signbit));
                    const __m512 y2 = _mm512_mul_ps(x2, v_sigmoid_f32_512(x2, one, signbit));
                    const __m512 y3 = _mm512_mul_ps(x3, v_sigmoid_f32_512(x3, one, signbit));
                    _mm512_storeu_ps(d + i,      y0);
                    _mm512_storeu_ps(d + i + 16, y1);
                    _mm512_storeu_ps(d + i + 32, y2);
                    _mm512_storeu_ps(d + i + 48, y3);
                }
            }
            for (; i + 16 <= n; i += 16) {
                const __m512 x = _mm512_loadu_ps(s + i);
                _mm512_storeu_ps(d + i, _mm512_mul_ps(x, v_sigmoid_f32_512(x, one, signbit)));
            }
            break;
        }
        case VOp::Erf:
            TP_F32_SIMPLE_LOOP_16(v_erf_f32_512(x));
            break;
        case VOp::Erfc: {
            const __m512 limit = _mm512_set1_ps(9.0f);
            for (; i + 64 <= n; i += 64) {
                const __m512 x0 = _mm512_loadu_ps(s + i);
                const __m512 x1 = _mm512_loadu_ps(s + i + 16);
                const __m512 x2 = _mm512_loadu_ps(s + i + 32);
                const __m512 x3 = _mm512_loadu_ps(s + i + 48);
                const __mmask16 bad =
                    _mm512_cmp_ps_mask(_mm512_andnot_ps(signbit, x0), limit, _CMP_NLE_UQ) |
                    _mm512_cmp_ps_mask(_mm512_andnot_ps(signbit, x1), limit, _CMP_NLE_UQ) |
                    _mm512_cmp_ps_mask(_mm512_andnot_ps(signbit, x2), limit, _CMP_NLE_UQ) |
                    _mm512_cmp_ps_mask(_mm512_andnot_ps(signbit, x3), limit, _CMP_NLE_UQ);
                if (bad == 0) {
                    const __m512 y0 = v_erfc_f32_512_impl<true>(x0);
                    const __m512 y1 = v_erfc_f32_512_impl<true>(x1);
                    const __m512 y2 = v_erfc_f32_512_impl<true>(x2);
                    const __m512 y3 = v_erfc_f32_512_impl<true>(x3);
                    _mm512_storeu_ps(d + i,      y0);
                    _mm512_storeu_ps(d + i + 16, y1);
                    _mm512_storeu_ps(d + i + 32, y2);
                    _mm512_storeu_ps(d + i + 48, y3);
                } else {
                    _mm512_storeu_ps(d + i,      tensorplay::tpsleef::erfc(x0));
                    _mm512_storeu_ps(d + i + 16, tensorplay::tpsleef::erfc(x1));
                    _mm512_storeu_ps(d + i + 32, tensorplay::tpsleef::erfc(x2));
                    _mm512_storeu_ps(d + i + 48, tensorplay::tpsleef::erfc(x3));
                }
            }
            for (; i + 16 <= n; i += 16) {
                _mm512_storeu_ps(d + i, tensorplay::tpsleef::erfc(_mm512_loadu_ps(s + i)));
            }
            break;
        }
        case VOp::GeluNone: {
            const __m512 glim = _mm512_set1_ps(2.15f);
            const int64_t n64 = n & ~int64_t(63);
            const int64_t step = backward ? -64 : 64;
            int64_t idx = backward ? (n64 - 64) : 0;
            for (int64_t rem = n64; rem > 0; rem -= 64, idx += step) {
                const __m512 x0 = _mm512_loadu_ps(s + idx);
                const __m512 x1 = _mm512_loadu_ps(s + idx + 16);
                const __m512 x2 = _mm512_loadu_ps(s + idx + 32);
                const __m512 x3 = _mm512_loadu_ps(s + idx + 48);
                const __mmask16 bad =
                    _mm512_cmp_ps_mask(_mm512_andnot_ps(signbit, x0), glim, _CMP_NLE_UQ) |
                    _mm512_cmp_ps_mask(_mm512_andnot_ps(signbit, x1), glim, _CMP_NLE_UQ) |
                    _mm512_cmp_ps_mask(_mm512_andnot_ps(signbit, x2), glim, _CMP_NLE_UQ) |
                    _mm512_cmp_ps_mask(_mm512_andnot_ps(signbit, x3), glim, _CMP_NLE_UQ);
                if (__builtin_expect(bad == 0, 1)) {
                    const __m512 y0 = v_gelu_none_f32_512_fast(x0);
                    const __m512 y1 = v_gelu_none_f32_512_fast(x1);
                    const __m512 y2 = v_gelu_none_f32_512_fast(x2);
                    const __m512 y3 = v_gelu_none_f32_512_fast(x3);
                    _mm512_storeu_ps(d + idx,      y0);
                    _mm512_storeu_ps(d + idx + 16, y1);
                    _mm512_storeu_ps(d + idx + 32, y2);
                    _mm512_storeu_ps(d + idx + 48, y3);
                } else {
                    const __m512 y0 = v_gelu_none_f32_512(x0, one);
                    const __m512 y1 = v_gelu_none_f32_512(x1, one);
                    const __m512 y2 = v_gelu_none_f32_512(x2, one);
                    const __m512 y3 = v_gelu_none_f32_512(x3, one);
                    _mm512_storeu_ps(d + idx,      y0);
                    _mm512_storeu_ps(d + idx + 16, y1);
                    _mm512_storeu_ps(d + idx + 32, y2);
                    _mm512_storeu_ps(d + idx + 48, y3);
                }
            }
            i = n64;
            for (; i + 16 <= n; i += 16) {
                _mm512_storeu_ps(d + i, v_gelu_none_f32_512(_mm512_loadu_ps(s + i), one));
            }
            break;
        }
        case VOp::Lgamma:
            TP_F32_SIMPLE_LOOP_16(tensorplay::tpsleef::lgamma(x));
            break;
        case VOp::GeluTanh:
            TP_F32_SIMPLE_LOOP_16(v_gelu_tanh_f32_512(x, one));
            break;
        case VOp::Sin: {
            const __m512 lim = _mm512_set1_ps(117.0f);
            const int64_t n64 = n & ~int64_t(63);
            const int64_t step = backward ? -64 : 64;
            int64_t idx = backward ? (n64 - 64) : 0;
            for (int64_t rem = n64; rem > 0; rem -= 64, idx += step) {
                const __m512 x0 = _mm512_loadu_ps(s + idx);
                const __m512 x1 = _mm512_loadu_ps(s + idx + 16);
                const __m512 x2 = _mm512_loadu_ps(s + idx + 32);
                const __m512 x3 = _mm512_loadu_ps(s + idx + 48);
                const __mmask16 bad =
                    _mm512_cmp_ps_mask(_mm512_andnot_ps(signbit, x0), lim, _CMP_NLE_UQ) |
                    _mm512_cmp_ps_mask(_mm512_andnot_ps(signbit, x1), lim, _CMP_NLE_UQ) |
                    _mm512_cmp_ps_mask(_mm512_andnot_ps(signbit, x2), lim, _CMP_NLE_UQ) |
                    _mm512_cmp_ps_mask(_mm512_andnot_ps(signbit, x3), lim, _CMP_NLE_UQ);
                if (__builtin_expect(bad == 0, 1)) {
                    _mm512_storeu_ps(d + idx,      v_sincos_f32_512_fast<false>(x0));
                    _mm512_storeu_ps(d + idx + 16, v_sincos_f32_512_fast<false>(x1));
                    _mm512_storeu_ps(d + idx + 32, v_sincos_f32_512_fast<false>(x2));
                    _mm512_storeu_ps(d + idx + 48, v_sincos_f32_512_fast<false>(x3));
                } else {
                    _mm512_storeu_ps(d + idx,      tensorplay::tpsleef::sin(x0));
                    _mm512_storeu_ps(d + idx + 16, tensorplay::tpsleef::sin(x1));
                    _mm512_storeu_ps(d + idx + 32, tensorplay::tpsleef::sin(x2));
                    _mm512_storeu_ps(d + idx + 48, tensorplay::tpsleef::sin(x3));
                }
            }
            i = n64;
            for (; i + 16 <= n; i += 16) {
                _mm512_storeu_ps(d + i, tensorplay::tpsleef::sin(_mm512_loadu_ps(s + i)));
            }
            break;
        }
        case VOp::Cos: {
            const __m512 lim = _mm512_set1_ps(117.0f);
            const int64_t n64 = n & ~int64_t(63);
            const int64_t step = backward ? -64 : 64;
            int64_t idx = backward ? (n64 - 64) : 0;
            for (int64_t rem = n64; rem > 0; rem -= 64, idx += step) {
                const __m512 x0 = _mm512_loadu_ps(s + idx);
                const __m512 x1 = _mm512_loadu_ps(s + idx + 16);
                const __m512 x2 = _mm512_loadu_ps(s + idx + 32);
                const __m512 x3 = _mm512_loadu_ps(s + idx + 48);
                const __mmask16 bad =
                    _mm512_cmp_ps_mask(_mm512_andnot_ps(signbit, x0), lim, _CMP_NLE_UQ) |
                    _mm512_cmp_ps_mask(_mm512_andnot_ps(signbit, x1), lim, _CMP_NLE_UQ) |
                    _mm512_cmp_ps_mask(_mm512_andnot_ps(signbit, x2), lim, _CMP_NLE_UQ) |
                    _mm512_cmp_ps_mask(_mm512_andnot_ps(signbit, x3), lim, _CMP_NLE_UQ);
                if (__builtin_expect(bad == 0, 1)) {
                    _mm512_storeu_ps(d + idx,      v_sincos_f32_512_fast<true>(x0));
                    _mm512_storeu_ps(d + idx + 16, v_sincos_f32_512_fast<true>(x1));
                    _mm512_storeu_ps(d + idx + 32, v_sincos_f32_512_fast<true>(x2));
                    _mm512_storeu_ps(d + idx + 48, v_sincos_f32_512_fast<true>(x3));
                } else {
                    _mm512_storeu_ps(d + idx,      tensorplay::tpsleef::cos(x0));
                    _mm512_storeu_ps(d + idx + 16, tensorplay::tpsleef::cos(x1));
                    _mm512_storeu_ps(d + idx + 32, tensorplay::tpsleef::cos(x2));
                    _mm512_storeu_ps(d + idx + 48, tensorplay::tpsleef::cos(x3));
                }
            }
            i = n64;
            for (; i + 16 <= n; i += 16) {
                _mm512_storeu_ps(d + i, tensorplay::tpsleef::cos(_mm512_loadu_ps(s + i)));
            }
            break;
        }
        case VOp::ErfInv: {
            const __m512 five = _mm512_set1_ps(5.0f);
            const __m512 qnan = _mm512_set1_ps(std::numeric_limits<float>::quiet_NaN());
            const __m512 vinf = _mm512_set1_ps(INFINITY);
            const int64_t n64 = n & ~int64_t(63);
            const int64_t step = backward ? -64 : 64;
            int64_t idx = backward ? (n64 - 64) : 0;
            for (int64_t rem = n64; rem > 0; rem -= 64, idx += step) {
                const __m512 x0 = _mm512_loadu_ps(s + idx);
                const __m512 x1 = _mm512_loadu_ps(s + idx + 16);
                const __m512 x2 = _mm512_loadu_ps(s + idx + 32);
                const __m512 x3 = _mm512_loadu_ps(s + idx + 48);
                const __m512 ax0 = _mm512_andnot_ps(signbit, x0);
                const __m512 ax1 = _mm512_andnot_ps(signbit, x1);
                const __m512 ax2 = _mm512_andnot_ps(signbit, x2);
                const __m512 ax3 = _mm512_andnot_ps(signbit, x3);
                const __mmask16 in0 = _mm512_cmp_ps_mask(ax0, one, _CMP_LT_OQ);
                const __mmask16 in1 = _mm512_cmp_ps_mask(ax1, one, _CMP_LT_OQ);
                const __mmask16 in2 = _mm512_cmp_ps_mask(ax2, one, _CMP_LT_OQ);
                const __mmask16 in3 = _mm512_cmp_ps_mask(ax3, one, _CMP_LT_OQ);
                if (__builtin_expect((in0 & in1 & in2 & in3) == static_cast<__mmask16>(0xffff), 1)) {
                    const __m512 w0 = _mm512_xor_ps(v_log_impl_512<LogBase::E, true>(_mm512_fnmadd_ps(x0, x0, one)), signbit);
                    const __m512 w1 = _mm512_xor_ps(v_log_impl_512<LogBase::E, true>(_mm512_fnmadd_ps(x1, x1, one)), signbit);
                    const __m512 w2 = _mm512_xor_ps(v_log_impl_512<LogBase::E, true>(_mm512_fnmadd_ps(x2, x2, one)), signbit);
                    const __m512 w3 = _mm512_xor_ps(v_log_impl_512<LogBase::E, true>(_mm512_fnmadd_ps(x3, x3, one)), signbit);
                    const __mmask16 ge0 = _mm512_cmp_ps_mask(w0, five, _CMP_GE_OQ);
                    const __mmask16 ge1 = _mm512_cmp_ps_mask(w1, five, _CMP_GE_OQ);
                    const __mmask16 ge2 = _mm512_cmp_ps_mask(w2, five, _CMP_GE_OQ);
                    const __mmask16 ge3 = _mm512_cmp_ps_mask(w3, five, _CMP_GE_OQ);
                    if (__builtin_expect((ge0 | ge1 | ge2 | ge3) == 0, 1)) {
                        _mm512_storeu_ps(d + idx,      v_erfinv_poly_lt5_512(x0, w0));
                        _mm512_storeu_ps(d + idx + 16, v_erfinv_poly_lt5_512(x1, w1));
                        _mm512_storeu_ps(d + idx + 32, v_erfinv_poly_lt5_512(x2, w2));
                        _mm512_storeu_ps(d + idx + 48, v_erfinv_poly_lt5_512(x3, w3));
                    } else {
                        _mm512_storeu_ps(d + idx,      _mm512_mask_blend_ps(ge0, v_erfinv_poly_lt5_512(x0, w0), v_erfinv_poly_ge5_512(x0, w0)));
                        _mm512_storeu_ps(d + idx + 16, _mm512_mask_blend_ps(ge1, v_erfinv_poly_lt5_512(x1, w1), v_erfinv_poly_ge5_512(x1, w1)));
                        _mm512_storeu_ps(d + idx + 32, _mm512_mask_blend_ps(ge2, v_erfinv_poly_lt5_512(x2, w2), v_erfinv_poly_ge5_512(x2, w2)));
                        _mm512_storeu_ps(d + idx + 48, _mm512_mask_blend_ps(ge3, v_erfinv_poly_lt5_512(x3, w3), v_erfinv_poly_ge5_512(x3, w3)));
                    }
                } else {
                    const __m512 sx0 = _mm512_maskz_mov_ps(in0, x0);
                    const __m512 sx1 = _mm512_maskz_mov_ps(in1, x1);
                    const __m512 sx2 = _mm512_maskz_mov_ps(in2, x2);
                    const __m512 sx3 = _mm512_maskz_mov_ps(in3, x3);
                    const __m512 w0 = _mm512_xor_ps(v_log_impl_512<LogBase::E, true>(_mm512_fnmadd_ps(sx0, sx0, one)), signbit);
                    const __m512 w1 = _mm512_xor_ps(v_log_impl_512<LogBase::E, true>(_mm512_fnmadd_ps(sx1, sx1, one)), signbit);
                    const __m512 w2 = _mm512_xor_ps(v_log_impl_512<LogBase::E, true>(_mm512_fnmadd_ps(sx2, sx2, one)), signbit);
                    const __m512 w3 = _mm512_xor_ps(v_log_impl_512<LogBase::E, true>(_mm512_fnmadd_ps(sx3, sx3, one)), signbit);
                    __m512 y0 = _mm512_mask_blend_ps(_mm512_cmp_ps_mask(w0, five, _CMP_GE_OQ), v_erfinv_poly_lt5_512(sx0, w0), v_erfinv_poly_ge5_512(sx0, w0));
                    __m512 y1 = _mm512_mask_blend_ps(_mm512_cmp_ps_mask(w1, five, _CMP_GE_OQ), v_erfinv_poly_lt5_512(sx1, w1), v_erfinv_poly_ge5_512(sx1, w1));
                    __m512 y2 = _mm512_mask_blend_ps(_mm512_cmp_ps_mask(w2, five, _CMP_GE_OQ), v_erfinv_poly_lt5_512(sx2, w2), v_erfinv_poly_ge5_512(sx2, w2));
                    __m512 y3 = _mm512_mask_blend_ps(_mm512_cmp_ps_mask(w3, five, _CMP_GE_OQ), v_erfinv_poly_lt5_512(sx3, w3), v_erfinv_poly_ge5_512(sx3, w3));
                    y0 = _mm512_mask_blend_ps(in0, _mm512_mask_blend_ps(_mm512_cmp_ps_mask(ax0, one, _CMP_EQ_OQ), qnan, _mm512_or_ps(_mm512_and_ps(x0, signbit), vinf)), y0);
                    y1 = _mm512_mask_blend_ps(in1, _mm512_mask_blend_ps(_mm512_cmp_ps_mask(ax1, one, _CMP_EQ_OQ), qnan, _mm512_or_ps(_mm512_and_ps(x1, signbit), vinf)), y1);
                    y2 = _mm512_mask_blend_ps(in2, _mm512_mask_blend_ps(_mm512_cmp_ps_mask(ax2, one, _CMP_EQ_OQ), qnan, _mm512_or_ps(_mm512_and_ps(x2, signbit), vinf)), y2);
                    y3 = _mm512_mask_blend_ps(in3, _mm512_mask_blend_ps(_mm512_cmp_ps_mask(ax3, one, _CMP_EQ_OQ), qnan, _mm512_or_ps(_mm512_and_ps(x3, signbit), vinf)), y3);
                    _mm512_storeu_ps(d + idx,      y0);
                    _mm512_storeu_ps(d + idx + 16, y1);
                    _mm512_storeu_ps(d + idx + 32, y2);
                    _mm512_storeu_ps(d + idx + 48, y3);
                }
            }
            i = n64;
            break;
        }
        case VOp::Tan: {
            const __m512 limit = _mm512_set1_ps(1.0e6f);
            const __m512 cw_lim = _mm512_set1_ps(200.0f);
            const __m512 quarter_pi = _mm512_set1_ps(0.78539816339744830962f);
            for (; i + 64 <= n; i += 64) {
                const __m512 x0 = _mm512_loadu_ps(s + i);
                const __m512 x1 = _mm512_loadu_ps(s + i + 16);
                const __m512 x2 = _mm512_loadu_ps(s + i + 32);
                const __m512 x3 = _mm512_loadu_ps(s + i + 48);
                const __m512 a0 = _mm512_andnot_ps(signbit, x0);
                const __m512 a1 = _mm512_andnot_ps(signbit, x1);
                const __m512 a2 = _mm512_andnot_ps(signbit, x2);
                const __m512 a3 = _mm512_andnot_ps(signbit, x3);
                const __mmask16 bad_qpi =
                    _mm512_cmp_ps_mask(a0, quarter_pi, _CMP_NLE_UQ) |
                    _mm512_cmp_ps_mask(a1, quarter_pi, _CMP_NLE_UQ) |
                    _mm512_cmp_ps_mask(a2, quarter_pi, _CMP_NLE_UQ) |
                    _mm512_cmp_ps_mask(a3, quarter_pi, _CMP_NLE_UQ);
                if (bad_qpi == 0) {
                    const __m512 y0 = v_tan_poly_f32_512(x0);
                    const __m512 y1 = v_tan_poly_f32_512(x1);
                    const __m512 y2 = v_tan_poly_f32_512(x2);
                    const __m512 y3 = v_tan_poly_f32_512(x3);
                    _mm512_storeu_ps(d + i,      y0);
                    _mm512_storeu_ps(d + i + 16, y1);
                    _mm512_storeu_ps(d + i + 32, y2);
                    _mm512_storeu_ps(d + i + 48, y3);
                } else {
                    const __mmask16 bad_cw =
                        _mm512_cmp_ps_mask(a0, cw_lim, _CMP_NLE_UQ) |
                        _mm512_cmp_ps_mask(a1, cw_lim, _CMP_NLE_UQ) |
                        _mm512_cmp_ps_mask(a2, cw_lim, _CMP_NLE_UQ) |
                        _mm512_cmp_ps_mask(a3, cw_lim, _CMP_NLE_UQ);
                    if (bad_cw == 0) {
                        const __m512 y0 = v_tan_cw_f32_512(x0);
                        const __m512 y1 = v_tan_cw_f32_512(x1);
                        const __m512 y2 = v_tan_cw_f32_512(x2);
                        const __m512 y3 = v_tan_cw_f32_512(x3);
                        _mm512_storeu_ps(d + i,      y0);
                        _mm512_storeu_ps(d + i + 16, y1);
                        _mm512_storeu_ps(d + i + 32, y2);
                        _mm512_storeu_ps(d + i + 48, y3);
                    } else {
                        const __mmask16 bad_lim =
                            _mm512_cmp_ps_mask(a0, limit, _CMP_NLE_UQ) |
                            _mm512_cmp_ps_mask(a1, limit, _CMP_NLE_UQ) |
                            _mm512_cmp_ps_mask(a2, limit, _CMP_NLE_UQ) |
                            _mm512_cmp_ps_mask(a3, limit, _CMP_NLE_UQ);
                        if (bad_lim == 0) {
                            _mm512_storeu_ps(d + i,      v_tan_f32_512(x0));
                            _mm512_storeu_ps(d + i + 16, v_tan_f32_512(x1));
                            _mm512_storeu_ps(d + i + 32, v_tan_f32_512(x2));
                            _mm512_storeu_ps(d + i + 48, v_tan_f32_512(x3));
                        } else {
                            _mm512_storeu_ps(d + i,      tensorplay::tpsleef::tan(x0));
                            _mm512_storeu_ps(d + i + 16, tensorplay::tpsleef::tan(x1));
                            _mm512_storeu_ps(d + i + 32, tensorplay::tpsleef::tan(x2));
                            _mm512_storeu_ps(d + i + 48, tensorplay::tpsleef::tan(x3));
                        }
                    }
                }
            }
            for (; i + 16 <= n; i += 16) {
                _mm512_storeu_ps(d + i, tensorplay::tpsleef::tan(_mm512_loadu_ps(s + i)));
            }
            break;
        }
        case VOp::Asin:
            TP_F32_SIMPLE_LOOP_16(v_asin_f32_512(x));
            break;
        case VOp::Acos:
            TP_F32_SIMPLE_LOOP_16(v_acos_f32_512(x));
            break;
        case VOp::Atan:
            TP_F32_SIMPLE_LOOP_16(v_atan_f32_512(x));
            break;
        case VOp::Atanh: {
            const __m512 lim = _mm512_set1_ps(0.9999f);
            const __m512 half = _mm512_set1_ps(0.5f);
            for (; i + 64 <= n; i += 64) {
                const __m512 x0 = _mm512_loadu_ps(s + i);
                const __m512 x1 = _mm512_loadu_ps(s + i + 16);
                const __m512 x2 = _mm512_loadu_ps(s + i + 32);
                const __m512 x3 = _mm512_loadu_ps(s + i + 48);
                const __m512 a0 = _mm512_andnot_ps(signbit, x0);
                const __m512 a1 = _mm512_andnot_ps(signbit, x1);
                const __m512 a2 = _mm512_andnot_ps(signbit, x2);
                const __m512 a3 = _mm512_andnot_ps(signbit, x3);
                const __mmask16 bad =
                    _mm512_cmp_ps_mask(a0, lim, _CMP_NLT_UQ) |
                    _mm512_cmp_ps_mask(a1, lim, _CMP_NLT_UQ) |
                    _mm512_cmp_ps_mask(a2, lim, _CMP_NLT_UQ) |
                    _mm512_cmp_ps_mask(a3, lim, _CMP_NLT_UQ);
                if (bad == 0) {
                    const __m512 t0 = _mm512_div_ps(_mm512_add_ps(a0, a0), _mm512_sub_ps(one, a0));
                    const __m512 t1 = _mm512_div_ps(_mm512_add_ps(a1, a1), _mm512_sub_ps(one, a1));
                    const __m512 t2 = _mm512_div_ps(_mm512_add_ps(a2, a2), _mm512_sub_ps(one, a2));
                    const __m512 t3 = _mm512_div_ps(_mm512_add_ps(a3, a3), _mm512_sub_ps(one, a3));
                    _mm512_storeu_ps(d + i,      _mm512_or_ps(_mm512_mul_ps(half, v_log1p_f32_512_fast(t0)), _mm512_and_ps(signbit, x0)));
                    _mm512_storeu_ps(d + i + 16, _mm512_or_ps(_mm512_mul_ps(half, v_log1p_f32_512_fast(t1)), _mm512_and_ps(signbit, x1)));
                    _mm512_storeu_ps(d + i + 32, _mm512_or_ps(_mm512_mul_ps(half, v_log1p_f32_512_fast(t2)), _mm512_and_ps(signbit, x2)));
                    _mm512_storeu_ps(d + i + 48, _mm512_or_ps(_mm512_mul_ps(half, v_log1p_f32_512_fast(t3)), _mm512_and_ps(signbit, x3)));
                } else {
                    _mm512_storeu_ps(d + i,      tensorplay::tpsleef::atanh(x0));
                    _mm512_storeu_ps(d + i + 16, tensorplay::tpsleef::atanh(x1));
                    _mm512_storeu_ps(d + i + 32, tensorplay::tpsleef::atanh(x2));
                    _mm512_storeu_ps(d + i + 48, tensorplay::tpsleef::atanh(x3));
                }
            }
            for (; i + 16 <= n; i += 16) {
                _mm512_storeu_ps(d + i, tensorplay::tpsleef::atanh(_mm512_loadu_ps(s + i)));
            }
            break;
        }
        case VOp::Log:
            log_range_loop_512<LogBase::E>(s, d, n, i, backward);
            break;
        case VOp::Log2:
            log_range_loop_512<LogBase::Two>(s, d, n, i, backward);
            break;
        case VOp::Log10:
            log_range_loop_512<LogBase::Ten>(s, d, n, i, backward);
            break;
        case VOp::Log1p: {
            const __m512 lo = _mm512_set1_ps(-0.9999f);
            const __m512 hi = _mm512_set1_ps(1.0e37f);
            for (; i + 64 <= n; i += 64) {
                const __m512 x0 = _mm512_loadu_ps(s + i);
                const __m512 x1 = _mm512_loadu_ps(s + i + 16);
                const __m512 x2 = _mm512_loadu_ps(s + i + 32);
                const __m512 x3 = _mm512_loadu_ps(s + i + 48);
                const __mmask16 bad =
                    _mm512_cmp_ps_mask(x0, lo, _CMP_NGE_UQ) | _mm512_cmp_ps_mask(x0, hi, _CMP_NLE_UQ) |
                    _mm512_cmp_ps_mask(x1, lo, _CMP_NGE_UQ) | _mm512_cmp_ps_mask(x1, hi, _CMP_NLE_UQ) |
                    _mm512_cmp_ps_mask(x2, lo, _CMP_NGE_UQ) | _mm512_cmp_ps_mask(x2, hi, _CMP_NLE_UQ) |
                    _mm512_cmp_ps_mask(x3, lo, _CMP_NGE_UQ) | _mm512_cmp_ps_mask(x3, hi, _CMP_NLE_UQ);
                if (bad == 0) {
                    _mm512_storeu_ps(d + i,      v_log1p_f32_512_fast(x0));
                    _mm512_storeu_ps(d + i + 16, v_log1p_f32_512_fast(x1));
                    _mm512_storeu_ps(d + i + 32, v_log1p_f32_512_fast(x2));
                    _mm512_storeu_ps(d + i + 48, v_log1p_f32_512_fast(x3));
                } else {
                    const __m512 neg1 = _mm512_set1_ps(-1.0f);
                    const __mmask16 nan0 = _mm512_cmp_ps_mask(x0, neg1, _CMP_NGE_UQ);
                    const __mmask16 nan1 = _mm512_cmp_ps_mask(x1, neg1, _CMP_NGE_UQ);
                    const __mmask16 nan2 = _mm512_cmp_ps_mask(x2, neg1, _CMP_NGE_UQ);
                    const __mmask16 nan3 = _mm512_cmp_ps_mask(x3, neg1, _CMP_NGE_UQ);
                    const __m512 qnan = _mm512_set1_ps(std::numeric_limits<float>::quiet_NaN());
                    if ((nan0 & nan1 & nan2 & nan3) == static_cast<__mmask16>(0xffff)) {
                        _mm512_storeu_ps(d + i,      qnan);
                        _mm512_storeu_ps(d + i + 16, qnan);
                        _mm512_storeu_ps(d + i + 32, qnan);
                        _mm512_storeu_ps(d + i + 48, qnan);
                    } else {
                        const __mmask16 ok0 = nan0 | (_mm512_cmp_ps_mask(x0, lo, _CMP_GE_OQ) & _mm512_cmp_ps_mask(x0, hi, _CMP_LE_OQ));
                        const __mmask16 ok1 = nan1 | (_mm512_cmp_ps_mask(x1, lo, _CMP_GE_OQ) & _mm512_cmp_ps_mask(x1, hi, _CMP_LE_OQ));
                        const __mmask16 ok2 = nan2 | (_mm512_cmp_ps_mask(x2, lo, _CMP_GE_OQ) & _mm512_cmp_ps_mask(x2, hi, _CMP_LE_OQ));
                        const __mmask16 ok3 = nan3 | (_mm512_cmp_ps_mask(x3, lo, _CMP_GE_OQ) & _mm512_cmp_ps_mask(x3, hi, _CMP_LE_OQ));
                        if ((ok0 & ok1 & ok2 & ok3) == static_cast<__mmask16>(0xffff)) {
                            _mm512_storeu_ps(d + i,      _mm512_mask_blend_ps(nan0, v_log1p_f32_512_fast(_mm512_maskz_mov_ps(static_cast<__mmask16>(~nan0), x0)), qnan));
                            _mm512_storeu_ps(d + i + 16, _mm512_mask_blend_ps(nan1, v_log1p_f32_512_fast(_mm512_maskz_mov_ps(static_cast<__mmask16>(~nan1), x1)), qnan));
                            _mm512_storeu_ps(d + i + 32, _mm512_mask_blend_ps(nan2, v_log1p_f32_512_fast(_mm512_maskz_mov_ps(static_cast<__mmask16>(~nan2), x2)), qnan));
                            _mm512_storeu_ps(d + i + 48, _mm512_mask_blend_ps(nan3, v_log1p_f32_512_fast(_mm512_maskz_mov_ps(static_cast<__mmask16>(~nan3), x3)), qnan));
                        } else {
                            _mm512_storeu_ps(d + i,      tensorplay::tpsleef::log1p(x0));
                            _mm512_storeu_ps(d + i + 16, tensorplay::tpsleef::log1p(x1));
                            _mm512_storeu_ps(d + i + 32, tensorplay::tpsleef::log1p(x2));
                            _mm512_storeu_ps(d + i + 48, tensorplay::tpsleef::log1p(x3));
                        }
                    }
                }
            }
            for (; i + 16 <= n; i += 16) {
                _mm512_storeu_ps(d + i, tensorplay::tpsleef::log1p(_mm512_loadu_ps(s + i)));
            }
            break;
        }
        case VOp::Selu: {
            const __m512 lambda = _mm512_set1_ps(static_cast<float>(1.0507009873554804934193349852946));
            const __m512 alphalambda = _mm512_set1_ps(static_cast<float>(1.6732632423543772848170429916717 * 1.0507009873554804934193349852946));
            TP_F32_SIMPLE_LOOP_16(_mm512_mask_mov_ps(
                _mm512_mul_ps(alphalambda, v_expm1_f32_512(x)),
                _mm512_cmp_ps_mask(x, zero, _CMP_GT_OQ),
                _mm512_mul_ps(x, lambda)));
            break;
        }
        case VOp::Mish: {
            const __m512 mish_lo = _mm512_set1_ps(-87.0f);
            const __m512 mish_hi = _mm512_set1_ps(20.0f);
            for (; i + 64 <= n; i += 64) {
                const __m512 x0 = _mm512_loadu_ps(s + i);
                const __m512 x1 = _mm512_loadu_ps(s + i + 16);
                const __m512 x2 = _mm512_loadu_ps(s + i + 32);
                const __m512 x3 = _mm512_loadu_ps(s + i + 48);
                const __mmask16 bad =
                    _mm512_cmp_ps_mask(x0, mish_lo, _CMP_NGE_UQ) | _mm512_cmp_ps_mask(x0, mish_hi, _CMP_NLE_UQ) |
                    _mm512_cmp_ps_mask(x1, mish_lo, _CMP_NGE_UQ) | _mm512_cmp_ps_mask(x1, mish_hi, _CMP_NLE_UQ) |
                    _mm512_cmp_ps_mask(x2, mish_lo, _CMP_NGE_UQ) | _mm512_cmp_ps_mask(x2, mish_hi, _CMP_NLE_UQ) |
                    _mm512_cmp_ps_mask(x3, mish_lo, _CMP_NGE_UQ) | _mm512_cmp_ps_mask(x3, mish_hi, _CMP_NLE_UQ);
                if (bad == 0) {
                    _mm512_storeu_ps(d + i,      _mm512_mul_ps(x0, v_tanh_f32_512(v_log_impl_512<LogBase::E, true>(_mm512_add_ps(one, v_exp_f32_512_fast(x0))))));
                    _mm512_storeu_ps(d + i + 16, _mm512_mul_ps(x1, v_tanh_f32_512(v_log_impl_512<LogBase::E, true>(_mm512_add_ps(one, v_exp_f32_512_fast(x1))))));
                    _mm512_storeu_ps(d + i + 32, _mm512_mul_ps(x2, v_tanh_f32_512(v_log_impl_512<LogBase::E, true>(_mm512_add_ps(one, v_exp_f32_512_fast(x2))))));
                    _mm512_storeu_ps(d + i + 48, _mm512_mul_ps(x3, v_tanh_f32_512(v_log_impl_512<LogBase::E, true>(_mm512_add_ps(one, v_exp_f32_512_fast(x3))))));
                } else {
                    _mm512_storeu_ps(d + i,      _mm512_mul_ps(x0, v_tanh_f32_512(v_log_impl_512<LogBase::E, false>(_mm512_add_ps(one, v_exp_f32_512(x0))))));
                    _mm512_storeu_ps(d + i + 16, _mm512_mul_ps(x1, v_tanh_f32_512(v_log_impl_512<LogBase::E, false>(_mm512_add_ps(one, v_exp_f32_512(x1))))));
                    _mm512_storeu_ps(d + i + 32, _mm512_mul_ps(x2, v_tanh_f32_512(v_log_impl_512<LogBase::E, false>(_mm512_add_ps(one, v_exp_f32_512(x2))))));
                    _mm512_storeu_ps(d + i + 48, _mm512_mul_ps(x3, v_tanh_f32_512(v_log_impl_512<LogBase::E, false>(_mm512_add_ps(one, v_exp_f32_512(x3))))));
                }
            }
            for (; i + 16 <= n; i += 16) {
                const __m512 x = _mm512_loadu_ps(s + i);
                _mm512_storeu_ps(d + i, _mm512_mul_ps(x, v_tanh_f32_512(v_log_impl_512<LogBase::E, false>(_mm512_add_ps(one, v_exp_f32_512(x))))));
            }
            break;
        }
        case VOp::Elu: {
            const __m512 negcoef = _mm512_set1_ps(static_cast<float>(prm.p0)); // alpha*scale
            const __m512 poscoef = _mm512_set1_ps(static_cast<float>(prm.p1)); // scale
            const __m512 negipt = _mm512_set1_ps(static_cast<float>(prm.p2));  // input_scale
            TP_F32_SIMPLE_LOOP_16(v_elu_f32_512(negcoef, poscoef, negipt, x));
            break;
        }
        case VOp::Softplus: {
            const __m512 beta = _mm512_set1_ps(static_cast<float>(prm.p0));
            const __m512 threshold = _mm512_set1_ps(static_cast<float>(prm.p1));
            TP_F32_SIMPLE_LOOP_16(v_softplus_f32_512(beta, threshold, x));
            break;
        }
        default:
            for (; i + 16 <= n; i += 16) {
                _mm512_storeu_ps(d + i, apply16_f32(op, prm, _mm512_loadu_ps(s + i)));
            }
            break;
    }
#undef TP_F32_SIMPLE_LOOP_16
    for (; i < n; ++i) d[i] = scalar_apply(op, prm, s[i]);
}

// 512-bit twin of v_entr_f64.
__attribute__((target("avx512f,avx512dq"), always_inline))
static inline __m512d v_entr_f64_512(__m512d x) {
    const __m512d zero = _mm512_setzero_pd();
    const __m512d r = _mm512_mul_pd(_mm512_xor_pd(x, _mm512_set1_pd(-0.0)),
                                    tensorplay::tpsleef::log(x));
    __m512d out = _mm512_mask_blend_pd(_mm512_cmp_pd_mask(x, zero, _CMP_EQ_OQ),
                                       _mm512_set1_pd(-INFINITY), zero);
    out = _mm512_mask_blend_pd(_mm512_cmp_pd_mask(x, zero, _CMP_GT_OQ), out, r);
    return _mm512_mask_blend_pd(_mm512_cmp_pd_mask(x, x, _CMP_UNORD_Q), out, x);
}

__attribute__((target("avx512f,avx512dq"), always_inline))
inline __m512d apply16_f64(VOp op, VParams prm, __m512d x) {
    const __m512d one = _mm512_set1_pd(1.0);
    const __m512d zero = _mm512_setzero_pd();
    const __m512d signbit = _mm512_set1_pd(-0.0);
    switch (op) {
        case VOp::Abs: return _mm512_andnot_pd(signbit, x);
        case VOp::Neg: return _mm512_xor_pd(x, signbit);
        case VOp::Sign: {
            const __m512d minus_one = _mm512_set1_pd(-1.0);
            __m512d r = _mm512_mask_mov_pd(zero,
                                           _mm512_cmp_pd_mask(x, zero, _CMP_LT_OQ),
                                           minus_one);
            return _mm512_mask_mov_pd(r,
                                      _mm512_cmp_pd_mask(x, zero, _CMP_GT_OQ),
                                      one);
        }
        case VOp::Square: return _mm512_mul_pd(x, x);
        case VOp::Reciprocal: return _mm512_div_pd(one, x);
        case VOp::Sqrt: return _mm512_sqrt_pd(x);
        case VOp::Rsqrt: return _mm512_div_pd(one, _mm512_sqrt_pd(x));
        case VOp::Floor: return _mm512_floor_pd(x);
        case VOp::Ceil: return _mm512_ceil_pd(x);
        case VOp::Trunc: return _mm512_roundscale_pd(x, _MM_FROUND_TO_ZERO | _MM_FROUND_NO_EXC);
        case VOp::Round: return _mm512_roundscale_pd(x, _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC);
        case VOp::Frac: return _mm512_sub_pd(x, _mm512_roundscale_pd(x, _MM_FROUND_TO_ZERO | _MM_FROUND_NO_EXC));
        case VOp::Relu: return _mm512_max_pd(zero, x);
        case VOp::Exp: return tensorplay::tpsleef::exp(x);
        case VOp::Exp2: return tensorplay::tpsleef::exp2(x);
        case VOp::Expm1: return tensorplay::tpsleef::expm1(x);
        case VOp::Log: return tensorplay::tpsleef::log(x);
        case VOp::Entr: return v_entr_f64_512(x);
        case VOp::Log2: return tensorplay::tpsleef::log2(x);
        case VOp::Log10: return tensorplay::tpsleef::log10(x);
        case VOp::Log1p: return tensorplay::tpsleef::log1p(x);
        case VOp::Sin: return tensorplay::tpsleef::sin(x);
        case VOp::Sinc: return v_sinc_f64_512(x);
        case VOp::Cos: return tensorplay::tpsleef::cos(x);
        case VOp::Tan: return tensorplay::tpsleef::tan(x);
        case VOp::Asin: return tensorplay::tpsleef::asin(x);
        case VOp::Acos: return tensorplay::tpsleef::acos(x);
        case VOp::Atan: return tensorplay::tpsleef::atan(x);
        case VOp::Sinh: return tensorplay::tpsleef::sinh(x);
        case VOp::Cosh: return tensorplay::tpsleef::cosh(x);
        case VOp::Tanh: return tensorplay::tpsleef::tanh(x);
        case VOp::Asinh: return tensorplay::tpsleef::asinh(x);
        case VOp::Acosh: {
            // Same repair as the 256-bit helper; the library formula squares
            // x, which overflows past 1e154.
            const __m512d r = tensorplay::tpsleef::acosh(x);
            const __mmask8 big =
                _mm512_cmp_pd_mask(x, _mm512_set1_pd(1e154), _CMP_GE_OQ);
            if (!big) return r;
            const __m512d fixed =
                _mm512_add_pd(tensorplay::tpsleef::log(x),
                              _mm512_set1_pd(0.693147180559945309417232121458176568));
            return _mm512_mask_blend_pd(big, r, fixed);
        }
        case VOp::Atanh: return tensorplay::tpsleef::atanh(x);
        case VOp::Erf: return tensorplay::tpsleef::erf(x);
        case VOp::Erfc: return tensorplay::tpsleef::erfc(x);
        case VOp::Lgamma: return tensorplay::tpsleef::lgamma(x);
        case VOp::Sigmoid:
            return _mm512_div_pd(one, _mm512_add_pd(one, tensorplay::tpsleef::exp(_mm512_xor_pd(x, signbit))));
        case VOp::GeluNone: {
            const __m512d kAlpha = _mm512_set1_pd(0.70710678118654752440);
            __m512d cdf = _mm512_add_pd(one, tensorplay::tpsleef::erf(_mm512_mul_pd(kAlpha, x)));
            return _mm512_mul_pd(_mm512_mul_pd(_mm512_set1_pd(0.5), x), cdf);
        }
        case VOp::GeluTanh: {
            const __m512d kBeta = _mm512_set1_pd(1.41421356237309504880 * 1.12837916709551257390 * 0.5);
            const __m512d kKappa = _mm512_set1_pd(0.044715);
            __m512d x_cube = _mm512_mul_pd(_mm512_mul_pd(x, x), x);
            __m512d inner = _mm512_mul_pd(kBeta, _mm512_add_pd(x, _mm512_mul_pd(kKappa, x_cube)));
            __m512d cdf = _mm512_add_pd(one, tensorplay::tpsleef::tanh(inner));
            return _mm512_mul_pd(_mm512_mul_pd(_mm512_set1_pd(0.5), x), cdf);
        }
        case VOp::Silu: {
            __m512d den = _mm512_add_pd(one, tensorplay::tpsleef::exp(_mm512_xor_pd(x, signbit)));
            return _mm512_div_pd(x, den);
        }
        case VOp::Mish: {
            __m512d sp = tensorplay::tpsleef::log(_mm512_add_pd(one, tensorplay::tpsleef::exp(x)));
            return _mm512_mul_pd(x, tensorplay::tpsleef::tanh(sp));
        }
        case VOp::Selu: {
            const __m512d lambda = _mm512_set1_pd(1.0507009873554804934193349852946);
            const __m512d alphalambda = _mm512_set1_pd(1.6732632423543772848170429916717 * 1.0507009873554804934193349852946);
            __m512d pos = _mm512_mul_pd(x, lambda);
            __m512d neg = _mm512_mul_pd(alphalambda, tensorplay::tpsleef::expm1(x));
            return _mm512_mask_mov_pd(neg, _mm512_cmp_pd_mask(x, zero, _CMP_GT_OQ), pos);
        }
        case VOp::Hardswish: {
            const __m512d three = _mm512_set1_pd(3.0);
            const __m512d six = _mm512_set1_pd(6.0);
            __m512d y = _mm512_add_pd(x, three);
            y = _mm512_min_pd(six, _mm512_max_pd(zero, y));
            return _mm512_div_pd(_mm512_mul_pd(x, y), six);
        }
        case VOp::Hardsigmoid: {
            const __m512d three = _mm512_set1_pd(3.0);
            const __m512d six = _mm512_set1_pd(6.0);
            __m512d y = _mm512_add_pd(x, three);
            y = _mm512_min_pd(six, _mm512_max_pd(zero, y));
            return _mm512_div_pd(y, six);
        }
        case VOp::Hardtanh: {
            const __m512d lo = _mm512_set1_pd(prm.p0);
            const __m512d hi = _mm512_set1_pd(prm.p1);
            return _mm512_min_pd(hi, _mm512_max_pd(lo, x));
        }
        case VOp::Relu6:
            return _mm512_min_pd(_mm512_set1_pd(6.0), _mm512_max_pd(zero, x));
        case VOp::Softshrink: {
            const __m512d lam = _mm512_set1_pd(prm.p0);
            const __mmask8 nan_lanes = _mm512_cmp_pd_mask(x, x, _CMP_UNORD_Q);
            const __m512d hi = _mm512_mask_mov_pd(
                _mm512_mul_pd(x, zero),
                _mm512_cmp_pd_mask(x, lam, _CMP_GT_OQ) | nan_lanes,
                _mm512_sub_pd(x, lam));
            return _mm512_mask_mov_pd(
                hi,
                _mm512_cmp_pd_mask(x, _mm512_sub_pd(zero, lam), _CMP_LT_OQ) | nan_lanes,
                _mm512_add_pd(x, lam));
        }
        case VOp::Threshold: {
            const __m512d thr = _mm512_set1_pd(prm.p0);
            const __m512d val = _mm512_set1_pd(prm.p1);
            return _mm512_mask_mov_pd(x, _mm512_cmp_pd_mask(x, thr, _CMP_LE_OQ), val);
        }
        case VOp::Hardshrink: {
            const __m512d lam = _mm512_set1_pd(prm.p0);
            const __mmask8 in_band =
                _mm512_cmp_pd_mask(x, _mm512_sub_pd(zero, lam), _CMP_GE_OQ) &
                _mm512_cmp_pd_mask(x, lam, _CMP_LE_OQ);
            return _mm512_mask_mov_pd(x, in_band, zero);
        }
        default: return x;
    }
}

#define TP_F64_SIMPLE_LOOP_8(EXPR)                                        \
    {                                                                     \
        for (; i + 32 <= n; i += 32) {                                    \
            __m512d x = _mm512_loadu_pd(s + i);                           \
            _mm512_storeu_pd(d + i, (EXPR));                              \
            x = _mm512_loadu_pd(s + i + 8);                               \
            _mm512_storeu_pd(d + i + 8, (EXPR));                          \
            x = _mm512_loadu_pd(s + i + 16);                              \
            _mm512_storeu_pd(d + i + 16, (EXPR));                         \
            x = _mm512_loadu_pd(s + i + 24);                              \
            _mm512_storeu_pd(d + i + 24, (EXPR));                         \
        }                                                                 \
        for (; i + 8 <= n; i += 8) {                                      \
            __m512d x = _mm512_loadu_pd(s + i);                           \
            _mm512_storeu_pd(d + i, (EXPR));                              \
        }                                                                 \
    }

__attribute__((target("avx512f,avx512dq"), noinline))
static void f64_chunk_avx512(VOp op, VParams prm, const double* src, double* dst, int64_t b, int64_t e) {
    const double* s = src + b;
    double* d = dst + b;
    const int64_t n = e - b;
    const __m512d one = _mm512_set1_pd(1.0);
    const __m512d zero = _mm512_setzero_pd();
    const __m512d signbit = _mm512_set1_pd(-0.0);
    const __m512d minus_one = _mm512_set1_pd(-1.0);
    int64_t i = 0;
    switch (op) {
        case VOp::Abs:
            TP_F64_SIMPLE_LOOP_8(_mm512_andnot_pd(signbit, x));
            break;
        case VOp::Neg:
            TP_F64_SIMPLE_LOOP_8(_mm512_xor_pd(x, signbit));
            break;
        case VOp::Sign:
            TP_F64_SIMPLE_LOOP_8(
                _mm512_mask_mov_pd(
                    _mm512_mask_mov_pd(zero, _mm512_cmp_pd_mask(x, zero, _CMP_LT_OQ), minus_one),
                    _mm512_cmp_pd_mask(x, zero, _CMP_GT_OQ), one));
            break;
        case VOp::Square:
            TP_F64_SIMPLE_LOOP_8(_mm512_mul_pd(x, x));
            break;
        case VOp::Reciprocal:
            TP_F64_SIMPLE_LOOP_8(_mm512_div_pd(one, x));
            break;
        case VOp::Sqrt:
            TP_F64_SIMPLE_LOOP_8(_mm512_sqrt_pd(x));
            break;
        case VOp::Rsqrt:
            TP_F64_SIMPLE_LOOP_8(_mm512_div_pd(one, _mm512_sqrt_pd(x)));
            break;
        case VOp::Floor:
            TP_F64_SIMPLE_LOOP_8(_mm512_floor_pd(x));
            break;
        case VOp::Ceil:
            TP_F64_SIMPLE_LOOP_8(_mm512_ceil_pd(x));
            break;
        case VOp::Trunc:
            TP_F64_SIMPLE_LOOP_8(_mm512_roundscale_pd(x, _MM_FROUND_TO_ZERO | _MM_FROUND_NO_EXC));
            break;
        case VOp::Round:
            TP_F64_SIMPLE_LOOP_8(_mm512_roundscale_pd(x, _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC));
            break;
        case VOp::Frac:
            TP_F64_SIMPLE_LOOP_8(
                _mm512_sub_pd(x, _mm512_roundscale_pd(x, _MM_FROUND_TO_ZERO | _MM_FROUND_NO_EXC)));
            break;
        case VOp::Relu:
            TP_F64_SIMPLE_LOOP_8(_mm512_max_pd(zero, x));
            break;
        case VOp::Hardtanh: {
            const __m512d lo = _mm512_set1_pd(prm.p0);
            const __m512d hi = _mm512_set1_pd(prm.p1);
            TP_F64_SIMPLE_LOOP_8(_mm512_min_pd(hi, _mm512_max_pd(lo, x)));
            break;
        }
        default:
            for (; i + 8 <= n; i += 8) {
                __m512d x = _mm512_loadu_pd(s + i);
                _mm512_storeu_pd(d + i, apply16_f64(op, prm, x));
            }
            break;
    }
#undef TP_F64_SIMPLE_LOOP_8
    for (; i < n; ++i) d[i] = scalar_apply(op, prm, s[i]);
}

// Same shape as the Half walk.  Two vectors are in flight per step instead of
// four: the rounding sequence that narrows bfloat16 uses more of the same
// ports than the Half narrowing does, so a third and fourth stream spill and
// cost more than they hide.  One 32-byte store then covers both vectors.
//
// The round-to-nearest-even narrowing of one eight-lane vector.  A NaN that
// reaches the rounding add can carry a mantissa that overflows into the
// exponent (0x7FFFFFFF + the bias lands on 0x8000), so unordered lanes are
// pinned to a canonical NaN instead.  Every other lane keeps the plain
// +(bias + lsb) >> 16 form, which is exactly the scalar narrowing rule.
__attribute__((target("avx2,fma")))
inline __m256i bf16_round_avx2(__m256 y) {
    __m256i u = _mm256_castps_si256(y);
    __m256i rounding = _mm256_add_epi32(
        _mm256_set1_epi32(0x7FFFu),
        _mm256_srli_epi32(_mm256_and_si256(u, _mm256_set1_epi32(0x10000u)), 16));
    __m256i r = _mm256_srli_epi32(_mm256_add_epi32(u, rounding), 16);
    return _mm256_blendv_epi8(r, _mm256_set1_epi32(0x7FC0),
                              _mm256_castps_si256(_mm256_cmp_ps(y, y, _CMP_UNORD_Q)));
}

// Two rounded vectors become one 32-byte store: PACKUS keeps the low half of
// every 32-bit lane, and the 64-bit-lane shuffle puts the two halves in lane
// order.  The rounding result always fits an unsigned 16-bit lane, so the
// signed saturation of PACKUS never engages.
__attribute__((target("avx2,fma")))
inline void bf16_store16_avx2(uint16_t* d, __m256i r0, __m256i r1) {
    __m256i packed = _mm256_packus_epi32(r0, r1);
    _mm256_storeu_si256(reinterpret_cast<__m256i*>(d),
                        _mm256_permute4x64_epi64(packed, 0xD8));
}

__attribute__((target("avx2,fma")))
inline void bf16_store8_avx2(uint16_t* d, __m256i r) {
    _mm_storeu_si128(reinterpret_cast<__m128i*>(d),
                     _mm_packus_epi32(_mm256_castsi256_si128(r),
                                      _mm256_extracti128_si256(r, 1)));
}

#define TP_BF16_STEP(EXPR, OFF, OUT)                                      \
    {                                                                     \
        __m256 x = _mm256_castsi256_ps(_mm256_slli_epi32(                 \
            _mm256_cvtepu16_epi32(_mm_loadu_si128(                        \
                reinterpret_cast<const __m128i*>(src + (OFF)))),          \
            16));                                                         \
        __m256 y = (EXPR);                                                \
        OUT = bf16_round_avx2(y);                                         \
    }

#define TP_BF16_CHUNK_8(EXPR)                                             \
    {                                                                     \
        for (; i + 16 <= n; i += 16) {                                    \
            __m256i r0, r1;                                               \
            TP_BF16_STEP(EXPR, i, r0)                                     \
            TP_BF16_STEP(EXPR, i + 8, r1)                                 \
            bf16_store16_avx2(dst + i, r0, r1);                           \
        }                                                                 \
        for (; i + 8 <= n; i += 8) {                                      \
            __m256i r0;                                                   \
            TP_BF16_STEP(EXPR, i, r0)                                     \
            bf16_store8_avx2(dst + i, r0);                                \
        }                                                                 \
    }

// Sign-only maps on the encoding, as in the Half walk: sixteen lanes per
// register and no convert pair.
#define TP_BF16_RAW16(EXPR, OFF)                                           \
    {                                                                      \
        __m256i x = _mm256_loadu_si256(                                    \
            reinterpret_cast<const __m256i*>(src + (OFF)));                \
        _mm256_storeu_si256(reinterpret_cast<__m256i*>(dst + (OFF)),       \
                            (EXPR));                                       \
    }

#define TP_BF16_BITS16(EXPR)                                               \
    {                                                                      \
        for (; i + 64 <= n; i += 64) {                                     \
            TP_BF16_RAW16(EXPR, i)                                         \
            TP_BF16_RAW16(EXPR, i + 16)                                    \
            TP_BF16_RAW16(EXPR, i + 32)                                    \
            TP_BF16_RAW16(EXPR, i + 48)                                    \
        }                                                                  \
        for (; i + 16 <= n; i += 16) {                                     \
            TP_BF16_RAW16(EXPR, i)                                         \
        }                                                                  \
    }

// Same shape as the Half walk: a constant op folds apply_f32's dispatch away.
// The transcendentals have a long chain per vector, so four of them are in
// flight: a wider step than the shared walk, whose cheap maps are limited by
// the store and rounding traffic instead.
#define TP_BF16_WIDE_16(EXPR)                                              \
    {                                                                      \
        for (; i + 32 <= n; i += 32) {                                     \
            __m256i r0, r1, r2, r3;                                        \
            TP_BF16_STEP(EXPR, i, r0)                                      \
            TP_BF16_STEP(EXPR, i + 8, r1)                                  \
            TP_BF16_STEP(EXPR, i + 16, r2)                                 \
            TP_BF16_STEP(EXPR, i + 24, r3)                                 \
            bf16_store16_avx2(dst + i, r0, r1);                            \
            bf16_store16_avx2(dst + i + 16, r2, r3);                       \
        }                                                                  \
        for (; i + 8 <= n; i += 8) {                                       \
            __m256i r0;                                                    \
            TP_BF16_STEP(EXPR, i, r0)                                      \
            bf16_store8_avx2(dst + i, r0);                                 \
        }                                                                  \
    }

#define TP_BF16_CONST_OP(OP)                                               \
    case VOp::OP:                                                          \
        TP_BF16_WIDE_16(apply_f32(VOp::OP, prm, x))                        \
        break;

// Same split as the Half walk: the shared dispatch gets its own loop.
__attribute__((target("avx2,fma"), noinline))
static void bf16_generic_walk(VOp op, VParams prm, const uint16_t* src,
                              uint16_t* dst, int64_t n) {
    int64_t i = 0;
    TP_BF16_CHUNK_8(apply_f32(op, prm, x))
    for (; i < n; ++i) {
        uint32_t bits = static_cast<uint32_t>(src[i]) << 16;
        float xf;
        std::memcpy(&xf, &bits, 4);
        float yf = scalar_apply(op, prm, xf);
        dst[i] = tensorplay::detail::float_to_bfloat16_bits(yf);
    }
}

__attribute__((target("avx2,fma"), noinline))
static void bf16_chunk_avx2(VOp op, VParams prm, const uint16_t* src, uint16_t* dst, int64_t b, int64_t e) {
    src += b;
    dst += b;
    int64_t n = e - b;
    int64_t i = 0;
    switch (op) {
        // Same reason as the Half walk: keep the op switch out of the body.
        case VOp::Abs:
            TP_BF16_BITS16(_mm256_and_si256(x, _mm256_set1_epi16(0x7fff)));
            break;
        case VOp::Neg:
            TP_BF16_BITS16(_mm256_xor_si256(
                x, _mm256_set1_epi16(static_cast<short>(0x8000))));
            break;
        case VOp::Reciprocal:
            TP_BF16_CHUNK_8(_mm256_div_ps(_mm256_set1_ps(1.0f), x))
            break;
        case VOp::Exp2:
            TP_BF16_CHUNK_8(tensorplay::tpsleef::exp2(x))
            break;
        case VOp::Sinc:
            TP_BF16_CHUNK_8(v_sinc_f32x8(x))
            break;
        case VOp::Hardtanh: {
            const __m256 lo = _mm256_set1_ps(static_cast<float>(prm.p0));
            const __m256 hi = _mm256_set1_ps(static_cast<float>(prm.p1));
            TP_BF16_CHUNK_8(_mm256_min_ps(hi, _mm256_max_ps(lo, x)))
            break;
        }
        case VOp::LeakyRelu: {
            const __m256 zero = _mm256_setzero_ps();
            const __m256 slope = _mm256_set1_ps(static_cast<float>(prm.p0));
            TP_BF16_CHUNK_8(_mm256_blendv_ps(
                x, _mm256_mul_ps(slope, x), _mm256_cmp_ps(x, zero, _CMP_LT_OQ)))
            break;
        }
        case VOp::Softshrink: {
            const __m256 zero = _mm256_setzero_ps();
            const __m256 lam = _mm256_set1_ps(static_cast<float>(prm.p0));
            // Every reference to the per-step vector lives inside the chunk
            // expression: the macro declares its own operand per step.
            TP_BF16_CHUNK_8(_mm256_blendv_ps(
                _mm256_blendv_ps(
                    _mm256_mul_ps(x, zero), _mm256_sub_ps(x, lam),
                    _mm256_or_ps(_mm256_cmp_ps(x, lam, _CMP_GT_OQ),
                                 _mm256_cmp_ps(x, x, _CMP_UNORD_Q))),
                _mm256_add_ps(x, lam),
                _mm256_or_ps(_mm256_cmp_ps(x, _mm256_sub_ps(zero, lam), _CMP_LT_OQ),
                             _mm256_cmp_ps(x, x, _CMP_UNORD_Q))))
            break;
        }
        case VOp::Threshold: {
            const __m256 thr = _mm256_set1_ps(static_cast<float>(prm.p0));
            const __m256 val = _mm256_set1_ps(static_cast<float>(prm.p1));
            TP_BF16_CHUNK_8(_mm256_blendv_ps(x, val, _mm256_cmp_ps(x, thr, _CMP_LE_OQ)))
            break;
        }
        case VOp::Hardshrink: {
            const __m256 zero = _mm256_setzero_ps();
            const __m256 lam = _mm256_set1_ps(static_cast<float>(prm.p0));
            TP_BF16_CHUNK_8(_mm256_blendv_ps(
                x, zero,
                _mm256_and_ps(_mm256_cmp_ps(x, _mm256_sub_ps(zero, lam), _CMP_GE_OQ),
                              _mm256_cmp_ps(x, lam, _CMP_LE_OQ))))
            break;
        }
        case VOp::Elu: {
            const __m256 negcoef = _mm256_set1_ps(static_cast<float>(prm.p0));
            const __m256 poscoef = _mm256_set1_ps(static_cast<float>(prm.p1));
            const __m256 negipt = _mm256_set1_ps(static_cast<float>(prm.p2));
            TP_BF16_CHUNK_8(v_elu_f32(negcoef, poscoef, negipt, x))
            break;
        }
        case VOp::Softplus: {
            const __m256 beta = _mm256_set1_ps(static_cast<float>(prm.p0));
            const __m256 threshold = _mm256_set1_ps(static_cast<float>(prm.p1));
            TP_BF16_CHUNK_8(v_softplus_f32(beta, threshold, x))
            break;
        }
        // Transcendentals and the composites built on them: these are the
        // loops whose polynomial chains lose the most to a spilled switch.
        TP_BF16_CONST_OP(Exp)
        TP_BF16_CONST_OP(Expm1)
        TP_BF16_CONST_OP(Log)
        TP_BF16_CONST_OP(Log2)
        TP_BF16_CONST_OP(Log10)
        TP_BF16_CONST_OP(Log1p)
        TP_BF16_CONST_OP(Sin)
        TP_BF16_CONST_OP(Cos)
        TP_BF16_CONST_OP(Tan)
        TP_BF16_CONST_OP(Asin)
        TP_BF16_CONST_OP(Acos)
        TP_BF16_CONST_OP(Atan)
        TP_BF16_CONST_OP(Sinh)
        TP_BF16_CONST_OP(Cosh)
        TP_BF16_CONST_OP(Tanh)
        TP_BF16_CONST_OP(Asinh)
        TP_BF16_CONST_OP(Acosh)
        TP_BF16_CONST_OP(Atanh)
        TP_BF16_CONST_OP(Erf)
        TP_BF16_CONST_OP(Erfc)
        TP_BF16_CONST_OP(Lgamma)
        TP_BF16_CONST_OP(Sigmoid)
        TP_BF16_CONST_OP(GeluNone)
        TP_BF16_CONST_OP(GeluTanh)
        TP_BF16_CONST_OP(Silu)
        TP_BF16_CONST_OP(Mish)
        TP_BF16_CONST_OP(Selu)
        default:
            bf16_generic_walk(op, prm, src, dst, n);
            i = n;
            break;
    }
#undef TP_BF16_STEP
#undef TP_BF16_CHUNK_8
#undef TP_BF16_RAW16
#undef TP_BF16_BITS16
#undef TP_BF16_WIDE_16
#undef TP_BF16_CONST_OP
    for (; i < n; ++i) {
        uint32_t bits = static_cast<uint32_t>(src[i]) << 16;
        float xf;
        std::memcpy(&xf, &bits, 4);
        float yf = scalar_apply(op, prm, xf);
        dst[i] = tensorplay::detail::float_to_bfloat16_bits(yf);
    }
}

#endif // TP_VECUNARY_SLEEF

#ifdef USE_MKL
// The vector math library exposes batch entry points that take a whole
// contiguous array per call.  The mode word is taken from mkl_vml_defines.h:
// VML_HA (0x2) selects the high-accuracy kernel, VML_ERRMODE_IGNORE (0x100)
// lets an out-of-domain lane produce NaN without entering the error callback,
// and VML_FTZDAZ_OFF (0x140000) keeps subnormals.
//
// A lane that is subnormal, infinite, NaN or outside the function's domain
// takes a per-element repair path inside the kernel: a logarithm over one
// negative lane runs four to five times slower, over one subnormal lane fifty
// times.  Screening each block for those lanes would cost a second pass over
// the input, and the kernel is compute-bound while the screen is bound by
// memory, so the two cannot overlap: the screen measured fifteen to twenty
// percent on the fast path.  Paying that on every call to shorten a path only
// unclean data takes is the wrong trade, so blocks are forwarded as they are.
//
// tanh is never forwarded: the piecewise form here is about fifteen percent
// faster than the library kernel.
//
// erfcx entered the library in the 2023 release; against an older one it
// takes the scalar path like the other library-only functions.
#if __has_include(<mkl_version.h>)
#include <mkl_version.h>
#endif
#if defined(INTEL_MKL_VERSION) && INTEL_MKL_VERSION >= 20230000
#define TP_MKL_HAS_ERFCX 1
#else
#define TP_MKL_HAS_ERFCX 0
#endif
// These have to agree with mkl_vml_functions.h and mkl_service.h, which a
// translation unit may include after this header: the library declares its
// vector math entry points noexcept except on Windows, where they carry no
// exception specification, and its service calls without one everywhere.
#if defined(_WIN32)
#define TP_VML_NOTHROW
#else
#define TP_VML_NOTHROW noexcept
#endif
extern "C" {
void vmsExp(const int, const float[], float[], const long long) TP_VML_NOTHROW;
void vmsExp2(const int, const float[], float[], const long long) TP_VML_NOTHROW;
void vmsExpm1(const int, const float[], float[], const long long) TP_VML_NOTHROW;
void vmsLog1p(const int, const float[], float[], const long long) TP_VML_NOTHROW;
void vmsSin(const int, const float[], float[], const long long) TP_VML_NOTHROW;
void vmsCos(const int, const float[], float[], const long long) TP_VML_NOTHROW;
void vmsAsin(const int, const float[], float[], const long long) TP_VML_NOTHROW;
void vmsAcos(const int, const float[], float[], const long long) TP_VML_NOTHROW;
void vmsSinh(const int, const float[], float[], const long long) TP_VML_NOTHROW;
void vmsCosh(const int, const float[], float[], const long long) TP_VML_NOTHROW;
void vmsAsinh(const int, const float[], float[], const long long) TP_VML_NOTHROW;
void vmsAtanh(const int, const float[], float[], const long long) TP_VML_NOTHROW;
void vmsErf(const int, const float[], float[], const long long) TP_VML_NOTHROW;
void vmsErfc(const int, const float[], float[], const long long) TP_VML_NOTHROW;
void vmsErfInv(const int, const float[], float[], const long long) TP_VML_NOTHROW;
void vmsCdfNorm(const int, const float[], float[], const long long) TP_VML_NOTHROW;
void vmsCdfNormInv(const int, const float[], float[], const long long) TP_VML_NOTHROW;
#if TP_MKL_HAS_ERFCX
void vmsErfcx(const int, const float[], float[], const long long) TP_VML_NOTHROW;
#endif
void vmdExp(const int, const double[], double[], const long long) TP_VML_NOTHROW;
void vmdExp2(const int, const double[], double[], const long long) TP_VML_NOTHROW;
void vmdLn(const int, const double[], double[], const long long) TP_VML_NOTHROW;
void vmdLog2(const int, const double[], double[], const long long) TP_VML_NOTHROW;
void vmdLog10(const int, const double[], double[], const long long) TP_VML_NOTHROW;
void vmdLog1p(const int, const double[], double[], const long long) TP_VML_NOTHROW;
void vmdExpm1(const int, const double[], double[], const long long) TP_VML_NOTHROW;
void vmdErf(const int, const double[], double[], const long long) TP_VML_NOTHROW;
void vmdErfc(const int, const double[], double[], const long long) TP_VML_NOTHROW;
void vmdErfInv(const int, const double[], double[], const long long) TP_VML_NOTHROW;
void vmdCdfNorm(const int, const double[], double[], const long long) TP_VML_NOTHROW;
void vmdCdfNormInv(const int, const double[], double[], const long long) TP_VML_NOTHROW;
#if TP_MKL_HAS_ERFCX
void vmdErfcx(const int, const double[], double[], const long long) TP_VML_NOTHROW;
#endif
void vmdSin(const int, const double[], double[], const long long) TP_VML_NOTHROW;
void vmdCos(const int, const double[], double[], const long long) TP_VML_NOTHROW;
void vmdTan(const int, const double[], double[], const long long) TP_VML_NOTHROW;
void vmdAsin(const int, const double[], double[], const long long) TP_VML_NOTHROW;
void vmdAcos(const int, const double[], double[], const long long) TP_VML_NOTHROW;
void vmdAtan(const int, const double[], double[], const long long) TP_VML_NOTHROW;
void vmdSinh(const int, const double[], double[], const long long) TP_VML_NOTHROW;
void vmdCosh(const int, const double[], double[], const long long) TP_VML_NOTHROW;
void vmdAsinh(const int, const double[], double[], const long long) TP_VML_NOTHROW;
void vmdAtanh(const int, const double[], double[], const long long) TP_VML_NOTHROW;
int MKL_Set_Num_Threads_Local(int);
}
#undef TP_VML_NOTHROW

constexpr long long kVmlMode =
    0x2LL /* VML_HA */ | 0x100LL /* VML_ERRMODE_IGNORE */ |
    0x140000LL /* VML_FTZDAZ_OFF */;

using Vml32Entry = void (*)(const int, const float[], float[], const long long);
using Vml64Entry = void (*)(const int, const double[], double[], const long long);

// Intel MKL VML throttles non-Intel x86_64 CPUs (e.g., AMD EPYC CI runners)
// on several single-precision transcendentals (vmsExpm1 runs ~10x slower than
// AVX2+SLEEF on AMD EPYC 9V45). Gate general VML dispatch to GenuineIntel CPUs;
// vml_only_op entries (ErfInv/Ndtr/NdtrI/Erfcx) stay enabled everywhere MKL is
// linked because they have no local SIMD implementation.
inline bool mkl_vml_fast_on_host() {
#if defined(__x86_64__) && (defined(__GNUC__) || defined(__clang__))
    static const bool is_intel = []() {
        unsigned int eax = 0, ebx = 0, ecx = 0, edx = 0;
        if (__get_cpuid(0, &eax, &ebx, &ecx, &edx) == 0) return false;
        // "GenuineIntel": ebx="Genu" (0x756e6547), edx="ineI" (0x49656e69), ecx="ntel" (0x6c65746e)
        return ebx == 0x756e6547u && edx == 0x49656e69u && ecx == 0x6c65746eu;
    }();
    return is_intel;
#else
    return true;
#endif
}

// Single-precision functions the library evaluates faster than the kernels
// here.  log, log2, log10, log1p, sqrt, tan, atan, tanh and atanh are absent:
// the library's high-accuracy log-family kernels measure slower than the
// local SLEEF entry, so those ops stay on the local form.
inline Vml32Entry vml32_entry(VOp op) {
    switch (op) {
        case VOp::Ndtr:   return vmsCdfNorm;
        case VOp::NdtrI:  return vmsCdfNormInv;
#if TP_MKL_HAS_ERFCX
        case VOp::Erfcx:  return vmsErfcx;
#endif
        default: break;
    }
    if (!mkl_vml_fast_on_host()) return nullptr;
    switch (op) {
        // Exp/Expm1/Sin/Cos/Asin/Acos/Erf/Erfc/ErfInv stay on our local
        // AVX-512/AVX2 polynomials (2-5x faster than MKL VML_HA on Intel Xeon
        // and free of MKL's aliased in-place scratch copy and overflow repair
        // paths).
        case VOp::Sinh:  return vmsSinh;
        case VOp::Cosh:  return vmsCosh;
        case VOp::Asinh: return vmsAsinh;
        default:         return nullptr;
    }
}

inline Vml64Entry vml64_entry(VOp op) {
    switch (op) {
        case VOp::ErfInv: return vmdErfInv;
        case VOp::Ndtr:   return vmdCdfNorm;
        case VOp::NdtrI:  return vmdCdfNormInv;
#if TP_MKL_HAS_ERFCX
        case VOp::Erfcx:  return vmdErfcx;
#endif
        default: break;
    }
    if (!mkl_vml_fast_on_host()) return nullptr;
    switch (op) {
        case VOp::Exp:   return vmdExp;
        case VOp::Exp2:  return vmdExp2;
        case VOp::Expm1: return vmdExpm1;
        case VOp::Log:   return vmdLn;
        case VOp::Log2:  return vmdLog2;
        case VOp::Log10: return vmdLog10;
        case VOp::Sin:   return vmdSin;
        case VOp::Cos:   return vmdCos;
        case VOp::Tan:   return vmdTan;
        case VOp::Asin:  return vmdAsin;
        case VOp::Acos:  return vmdAcos;
        case VOp::Atan:  return vmdAtan;
        case VOp::Sinh:  return vmdSinh;
        case VOp::Cosh:  return vmdCosh;
        case VOp::Asinh: return vmdAsinh;
        case VOp::Erf:   return vmdErf;
        case VOp::Erfc:  return vmdErfc;
        default:         return nullptr;
    }
}

#endif

// No vector form below: the library is the only vector path for these, so
// without it the block runs the scalar tail rather than reaching the chunk
// kernels, whose default arm hands the input back unchanged.
inline bool vml_only_op(VOp op) {
    return op == VOp::ErfInv || op == VOp::Ndtr || op == VOp::NdtrI ||
           op == VOp::Erfcx;
}

// ---------------------------------------------------------------------------
// Public entry points: process [b, e) of contiguous src -> dst.
// ---------------------------------------------------------------------------

// Forward declaration: the composed ops below re-enter the walk with the
// building-block op they are made of.

// logit needs the clamping applied before the transcendental, spherical_j0 the
// division applied after it.  Both halves stay in the vector walk: the fix-up
// is one elementwise pass, and the transcendental is the same entry the plain
// op uses, so the composed form costs one extra pass over the block.  The
// Bessel arm reads the source again after dst has been written, so an aliased
// pair takes the element-wise form; sinc carries a real lane in the chunk
// kernels and never lands here, as does entr, whose branches are per-lane
// selects in its own kernel.
inline bool composed_f32(VOp op, VParams prm, const float* src, float* dst, int64_t b,
                         int64_t e) {
    switch (op) {
        case VOp::Logit: {
#if defined(TP_VECUNARY_NEON)
            return false;
#else
            const float eps = static_cast<float>(prm.p0);
            const bool clamp = prm.p0 >= 0.0;
            for (int64_t i = b; i < e; ++i) {
                float p = src[i];
                if (clamp) p = std::min(std::max(p, eps), 1.0f - eps);
                dst[i] = p / (1.0f - p);
            }
            run_f32(VOp::Log, {}, dst, dst, b, e);
            return true;
#endif
        }
        case VOp::LogSigmoid: {
#if defined(TP_VECUNARY_SLEEF) || defined(TP_VECUNARY_NEON)
            return false;
#else
            const auto sp_b = reinterpret_cast<uintptr_t>(src + b);
            const auto sp_e = reinterpret_cast<uintptr_t>(src + e);
            const auto dp_b = reinterpret_cast<uintptr_t>(dst + b);
            const auto dp_e = reinterpret_cast<uintptr_t>(dst + e);
            if (dp_e > sp_b && sp_e > dp_b) {
                if (dp_b > sp_b) {
                    for (int64_t i = e; i > b; --i)
                        dst[i - 1] = scalar_apply(op, prm, src[i - 1]);
                } else {
                    for (int64_t i = b; i < e; ++i)
                        dst[i] = scalar_apply(op, prm, src[i]);
                }
                return true;
            }
            for (int64_t i = b; i < e; ++i) dst[i] = -std::abs(src[i]);
            run_f32(VOp::Exp, {}, dst, dst, b, e);
            run_f32(VOp::Log1p, {}, dst, dst, b, e);
            for (int64_t i = b; i < e; ++i) dst[i] = std::min(src[i], 0.0f) - dst[i];
            return true;
#endif
        }
        case VOp::SphBesselJ0:
            if (src == dst) {
                for (int64_t i = b; i < e; ++i) dst[i] = scalar_apply(op, prm, src[i]);
                return true;
            }
            run_f32(VOp::Sin, {}, src, dst, b, e);
            for (int64_t i = b; i < e; ++i)
                dst[i] = spherical_j0_from_sin(src[i], dst[i]);
            return true;
        default:
            return false;
    }
}

inline bool composed_f64(VOp op, VParams prm, const double* src, double* dst, int64_t b,
                         int64_t e) {
    switch (op) {
        case VOp::Logit: {
            const double eps = prm.p0;
            const bool clamp = prm.p0 >= 0.0;
            for (int64_t i = b; i < e; ++i) {
                double p = src[i];
                if (clamp) p = std::min(std::max(p, eps), 1.0 - eps);
                dst[i] = p / (1.0 - p);
            }
            run_f64(VOp::Log, {}, dst, dst, b, e);
            return true;
        }
        case VOp::LogSigmoid: {
            const auto sp_b = reinterpret_cast<uintptr_t>(src + b);
            const auto sp_e = reinterpret_cast<uintptr_t>(src + e);
            const auto dp_b = reinterpret_cast<uintptr_t>(dst + b);
            const auto dp_e = reinterpret_cast<uintptr_t>(dst + e);
            if (dp_e > sp_b && sp_e > dp_b) {
                constexpr int64_t kTile = 1024;
                alignas(64) double orig[kTile];
                if (dp_b > sp_b) {
                    for (int64_t off_e = e; off_e > b; ) {
                        const int64_t m = std::min<int64_t>(kTile, off_e - b);
                        const int64_t off = off_e - m;
                        for (int64_t j = 0; j < m; ++j) orig[j] = src[off + j];
                        for (int64_t j = 0; j < m; ++j) dst[off + j] = -std::abs(orig[j]);
                        run_f64(VOp::Exp, {}, dst, dst, off, off_e);
                        run_f64(VOp::Log1p, {}, dst, dst, off, off_e);
                        for (int64_t j = 0; j < m; ++j)
                            dst[off + j] = std::min(orig[j], 0.0) - dst[off + j];
                        off_e = off;
                    }
                } else {
                    for (int64_t off = b; off < e; off += kTile) {
                        const int64_t m = std::min<int64_t>(kTile, e - off);
                        for (int64_t j = 0; j < m; ++j) orig[j] = src[off + j];
                        for (int64_t j = 0; j < m; ++j) dst[off + j] = -std::abs(orig[j]);
                        run_f64(VOp::Exp, {}, dst, dst, off, off + m);
                        run_f64(VOp::Log1p, {}, dst, dst, off, off + m);
                        for (int64_t j = 0; j < m; ++j)
                            dst[off + j] = std::min(orig[j], 0.0) - dst[off + j];
                    }
                }
                return true;
            }
            for (int64_t i = b; i < e; ++i) dst[i] = -std::abs(src[i]);
            run_f64(VOp::Exp, {}, dst, dst, b, e);
            run_f64(VOp::Log1p, {}, dst, dst, b, e);
            for (int64_t i = b; i < e; ++i) dst[i] = std::min(src[i], 0.0) - dst[i];
            return true;
        }
        case VOp::SphBesselJ0:
            if (src == dst) {
                for (int64_t i = b; i < e; ++i) dst[i] = scalar_apply(op, prm, src[i]);
                return true;
            }
            run_f64(VOp::Sin, {}, src, dst, b, e);
            for (int64_t i = b; i < e; ++i)
                dst[i] = spherical_j0_from_sin(src[i], dst[i]);
            return true;
        default:
            return false;
    }
}

// ---------------------------------------------------------------------------
// Bessel family.
//
// These are Chebyshev series whose recurrence is serial in the coefficient
// index: one value can only advance one step at a time, so a single value is a
// pure latency chain.  The parallelism has to come from the values instead --
// eight of them (four for double) walk the coefficient list together, which
// turns latency into throughput.  Each member is a pair of series, one for
// |x| <= 8 and one above it, and the two differ only in how the result is
// scaled, so the four members share one walk.
// ---------------------------------------------------------------------------
#if defined(TP_VECUNARY_X86) && defined(__x86_64__) \
    && (defined(__GNUC__) || defined(__clang__))
#define TP_VECUNARY_SIMD_MATH 1
#endif

#ifdef TP_VECUNARY_SIMD_MATH
// The step is a fused multiply-add with the constant already subtracted, which
// keeps it to one operation on the dependency chain; the scalar routine rounds
// the same step twice, so a lane can sit a couple of ulp away from it.
__attribute__((target("avx2,fma")))
static inline __m256 chbevl_f32x8(__m256 x, const float* a, int len) {
    const __m256 zero = _mm256_setzero_ps();
    __m256 b0 = _mm256_set1_ps(a[0]), b1 = zero, b2 = zero;
    for (int i = 1; i < len; ++i) {
        b2 = b1;
        b1 = b0;
        b0 = _mm256_fmadd_ps(x, b1, _mm256_sub_ps(_mm256_set1_ps(a[i]), b2));
    }
    return _mm256_mul_ps(_mm256_set1_ps(0.5f), _mm256_sub_ps(b0, b2));
}

__attribute__((target("avx2,fma")))
static inline __m256d chbevl_f64x4(__m256d x, const double* a, int len) {
    const __m256d zero = _mm256_setzero_pd();
    __m256d b0 = _mm256_set1_pd(a[0]), b1 = zero, b2 = zero;
    for (int i = 1; i < len; ++i) {
        b2 = b1;
        b1 = b0;
        b0 = _mm256_fmadd_pd(x, b1, _mm256_sub_pd(_mm256_set1_pd(a[i]), b2));
    }
    return _mm256_mul_pd(_mm256_set1_pd(0.5), _mm256_sub_pd(b0, b2));
}

// The series changes at |x| = 8: below it the argument is x/2 - 2 and the
// result scales by x for the first-order pair, above it the argument is
// 32/x - 2 and the result scales by 1/sqrt(x).  A group that straddles the
// split evaluates both and blends, which is cheaper than dropping the whole
// group to the scalar routine.
//
// The four members differ only in two scalings, so they share one walk:
// kScaleX multiplies the small-branch result by x, kExp rescales by exp(x) on
// both branches.  The first-order pair is odd and the zeroth-order pair even,
// so kScaleX also picks whether a negative input flips the sign.
template <bool kScaleX>
__attribute__((target("avx2,fma")))
static inline __m256 bessel_small_f32x8(__m256 x, const float* a, int len) {
    const __m256 y = _mm256_sub_ps(_mm256_mul_ps(x, _mm256_set1_ps(0.5f)),
                                   _mm256_set1_ps(2.0f));
    __m256 r = chbevl_f32x8(y, a, len);
    if constexpr (kScaleX) r = _mm256_mul_ps(r, x);
    return r;
}

__attribute__((target("avx2,fma")))
static inline __m256 bessel_large_f32x8(__m256 x, const float* b, int len) {
    const __m256 y = _mm256_sub_ps(_mm256_div_ps(_mm256_set1_ps(32.0f), x),
                                   _mm256_set1_ps(2.0f));
    return _mm256_div_ps(chbevl_f32x8(y, b, len), _mm256_sqrt_ps(x));
}

template <bool kScaleX>
__attribute__((target("avx2,fma")))
static inline __m256 bessel_core_f32x8(__m256 x, __m256 below, const float* small,
                                       int small_len, const float* large, int large_len) {
    const int lanes = _mm256_movemask_ps(below);
    if (lanes == 0xFF) return bessel_small_f32x8<kScaleX>(x, small, small_len);
    if (lanes == 0) return bessel_large_f32x8(x, large, large_len);
    return _mm256_blendv_ps(bessel_large_f32x8(x, large, large_len),
                            bessel_small_f32x8<kScaleX>(x, small, small_len), below);
}

template <bool kScaleX, bool kExp>
__attribute__((target("avx2,fma")))
static void bessel_i_family_f32_avx2(VOp op, const float* src, float* dst, int64_t b,
                                     int64_t e, const float* small, int small_len,
                                     const float* large, int large_len) {
    const __m256 sgn = _mm256_set1_ps(-0.0f);
    const __m256 eight = _mm256_set1_ps(8.0f);
    const __m256 zero = _mm256_setzero_ps();
    int64_t i = b;
    for (; i + 8 <= e; i += 8) {
        const __m256 v = _mm256_loadu_ps(src + i);
        const __m256 x = _mm256_andnot_ps(sgn, v);
        __m256 r = bessel_core_f32x8<kScaleX>(x, _mm256_cmp_ps(x, eight, _CMP_LE_OQ),
                                              small, small_len, large, large_len);
        if constexpr (kExp) r = _mm256_mul_ps(r, tpsleef::exp(x));
        if constexpr (kScaleX)
            r = _mm256_blendv_ps(r, _mm256_sub_ps(zero, r),
                                 _mm256_cmp_ps(v, zero, _CMP_LT_OQ));
        _mm256_storeu_ps(dst + i, r);
    }
    for (; i < e; ++i) dst[i] = scalar_apply(op, {}, src[i]);
}

template <bool kScaleX>
__attribute__((target("avx2,fma")))
static inline __m256d bessel_small_f64x4(__m256d x, const double* a, int len) {
    const __m256d y = _mm256_sub_pd(_mm256_mul_pd(x, _mm256_set1_pd(0.5)),
                                    _mm256_set1_pd(2.0));
    __m256d r = chbevl_f64x4(y, a, len);
    if constexpr (kScaleX) r = _mm256_mul_pd(r, x);
    return r;
}

__attribute__((target("avx2,fma")))
static inline __m256d bessel_large_f64x4(__m256d x, const double* b, int len) {
    const __m256d y = _mm256_sub_pd(_mm256_div_pd(_mm256_set1_pd(32.0), x),
                                    _mm256_set1_pd(2.0));
    return _mm256_div_pd(chbevl_f64x4(y, b, len), _mm256_sqrt_pd(x));
}

template <bool kScaleX>
__attribute__((target("avx2,fma")))
static inline __m256d bessel_core_f64x4(__m256d x, __m256d below, const double* small,
                                        int small_len, const double* large, int large_len) {
    const int lanes = _mm256_movemask_pd(below);
    if (lanes == 0xF) return bessel_small_f64x4<kScaleX>(x, small, small_len);
    if (lanes == 0) return bessel_large_f64x4(x, large, large_len);
    return _mm256_blendv_pd(bessel_large_f64x4(x, large, large_len),
                            bessel_small_f64x4<kScaleX>(x, small, small_len), below);
}

template <bool kScaleX, bool kExp>
__attribute__((target("avx2,fma")))
static void bessel_i_family_f64_avx2(VOp op, const double* src, double* dst, int64_t b,
                                     int64_t e, const double* small, int small_len,
                                     const double* large, int large_len) {
    const __m256d sgn = _mm256_set1_pd(-0.0);
    const __m256d eight = _mm256_set1_pd(8.0);
    const __m256d zero = _mm256_setzero_pd();
    int64_t i = b;
    for (; i + 4 <= e; i += 4) {
        const __m256d v = _mm256_loadu_pd(src + i);
        const __m256d x = _mm256_andnot_pd(sgn, v);
        __m256d r = bessel_core_f64x4<kScaleX>(x, _mm256_cmp_pd(x, eight, _CMP_LE_OQ),
                                               small, small_len, large, large_len);
        if constexpr (kExp) r = _mm256_mul_pd(r, tpsleef::exp(x));
        if constexpr (kScaleX)
            r = _mm256_blendv_pd(r, _mm256_sub_pd(zero, r),
                                 _mm256_cmp_pd(v, zero, _CMP_LT_OQ));
        _mm256_storeu_pd(dst + i, r);
    }
    for (; i < e; ++i) dst[i] = scalar_apply(op, {}, src[i]);
}
#endif

// The dispatch reads the two scaling flags and the coefficient pair once per
// block, so the walk itself carries no per-element branch on which member it
// is running.
inline void bessel_i_block_f32(VOp op, const float* src, float* dst, int64_t b,
                               int64_t e) {
#ifdef TP_VECUNARY_SIMD_MATH
    if (avx2_available() && fma_available()) {
        const float* small = nullptr;
        const float* large = nullptr;
        size_t small_len = 0, large_len = 0;
        bool scale_x = false, exp = false;
        switch (op) {
            case VOp::I0e:
                std::tie(small, small_len) = special_math::chebyshev_coefficients_i0e_A<float>();
                std::tie(large, large_len) = special_math::chebyshev_coefficients_i0e_B<float>();
                break;
            case VOp::I0:
                std::tie(small, small_len) = special_math::chebyshev_coefficients_i0e_A<float>();
                std::tie(large, large_len) = special_math::chebyshev_coefficients_i0e_B<float>();
                exp = true;
                break;
            case VOp::I1e:
                std::tie(small, small_len) = special_math::chebyshev_coefficients_i1e_A<float>();
                std::tie(large, large_len) = special_math::chebyshev_coefficients_i1e_B<float>();
                scale_x = true;
                break;
            default:
                std::tie(small, small_len) = special_math::chebyshev_coefficients_i1e_A<float>();
                std::tie(large, large_len) = special_math::chebyshev_coefficients_i1e_B<float>();
                scale_x = true;
                exp = true;
                break;
        }
        const int sl = static_cast<int>(small_len), ll = static_cast<int>(large_len);
        if (scale_x && exp)
            bessel_i_family_f32_avx2<true, true>(op, src, dst, b, e, small, sl, large, ll);
        else if (scale_x)
            bessel_i_family_f32_avx2<true, false>(op, src, dst, b, e, small, sl, large, ll);
        else if (exp)
            bessel_i_family_f32_avx2<false, true>(op, src, dst, b, e, small, sl, large, ll);
        else
            bessel_i_family_f32_avx2<false, false>(op, src, dst, b, e, small, sl, large, ll);
        return;
    }
#endif
    for (int64_t i = b; i < e; ++i) dst[i] = scalar_apply(op, {}, src[i]);
}

inline void bessel_i_block_f64(VOp op, const double* src, double* dst, int64_t b,
                               int64_t e) {
#ifdef TP_VECUNARY_SIMD_MATH
    if (avx2_available() && fma_available()) {
        const double* small = nullptr;
        const double* large = nullptr;
        size_t small_len = 0, large_len = 0;
        bool scale_x = false, exp = false;
        switch (op) {
            case VOp::I0e:
                std::tie(small, small_len) = special_math::chebyshev_coefficients_i0e_A<double>();
                std::tie(large, large_len) = special_math::chebyshev_coefficients_i0e_B<double>();
                break;
            case VOp::I0:
                std::tie(small, small_len) = special_math::chebyshev_coefficients_i0e_A<double>();
                std::tie(large, large_len) = special_math::chebyshev_coefficients_i0e_B<double>();
                exp = true;
                break;
            case VOp::I1e:
                std::tie(small, small_len) = special_math::chebyshev_coefficients_i1e_A<double>();
                std::tie(large, large_len) = special_math::chebyshev_coefficients_i1e_B<double>();
                scale_x = true;
                break;
            default:
                std::tie(small, small_len) = special_math::chebyshev_coefficients_i1e_A<double>();
                std::tie(large, large_len) = special_math::chebyshev_coefficients_i1e_B<double>();
                scale_x = true;
                exp = true;
                break;
        }
        const int sl = static_cast<int>(small_len), ll = static_cast<int>(large_len);
        if (scale_x && exp)
            bessel_i_family_f64_avx2<true, true>(op, src, dst, b, e, small, sl, large, ll);
        else if (scale_x)
            bessel_i_family_f64_avx2<true, false>(op, src, dst, b, e, small, sl, large, ll);
        else if (exp)
            bessel_i_family_f64_avx2<false, true>(op, src, dst, b, e, small, sl, large, ll);
        else
            bessel_i_family_f64_avx2<false, false>(op, src, dst, b, e, small, sl, large, ll);
        return;
    }
#endif
    for (int64_t i = b; i < e; ++i) dst[i] = scalar_apply(op, {}, src[i]);
}

static inline bool is_simple_f32_op(VOp op) {
    switch (op) {
        case VOp::Abs:
        case VOp::Neg:
        case VOp::Sign:
        case VOp::Square:
        case VOp::Floor:
        case VOp::Ceil:
        case VOp::Trunc:
        case VOp::Round:
        case VOp::Frac:
        case VOp::Relu:
        case VOp::Relu6:
        case VOp::Hardtanh:
        case VOp::LeakyRelu:
        case VOp::Hardswish:
        case VOp::Hardsigmoid:
        case VOp::Threshold:
        case VOp::Hardshrink:
        case VOp::Softshrink:
#ifdef TP_VECUNARY_NEON
        case VOp::Sqrt:
        case VOp::Reciprocal:
#endif
            return true;
        default:
            return false;
    }
}

#ifdef TP_VECUNARY_NEON
namespace {

enum class NeonLogBase { E, Two, Ten };

template <NeonLogBase Base>
constexpr float neon_log_poly_scale() {
    if constexpr (Base == NeonLogBase::Two) {
        return 1.44269504088896341f;
    } else if constexpr (Base == NeonLogBase::Ten) {
        return 0.4342944819032518f;
    } else {
        return 1.0f;
    }
}

static inline float32x4_t neon_rcp_nr_f32(float32x4_t d) {
    float32x4_t r = vrecpeq_f32(d);
    r = vmulq_f32(r, vrecpsq_f32(d, r));
    r = vmulq_f32(r, vrecpsq_f32(d, r));
    return r;
}

static inline float32x4_t neon_rsqrt_nr_f32(float32x4_t x) {
    float32x4_t y = vrsqrteq_f32(x);
    y = vmulq_f32(y, vrsqrtsq_f32(vmulq_f32(x, y), y));
    y = vmulq_f32(y, vrsqrtsq_f32(vmulq_f32(x, y), y));
    return y;
}

static inline float32x4_t neon_sqrt_nr_f32(float32x4_t x) {
    return vmulq_f32(x, neon_rsqrt_nr_f32(x));
}

static inline float32x4_t neon_exp_f32_fast(float32x4_t x) {
    const float32x4_t log2e = vdupq_n_f32(1.44269504088896341f);
    const float32x4_t ln2_hi = vdupq_n_f32(0.693145751953125f);
    const float32x4_t ln2_lo = vdupq_n_f32(1.428606765330187e-6f);
    const float32x4_t one = vdupq_n_f32(1.0f);
    const float32x4_t k = vrndnq_f32(vmulq_f32(x, log2e));
    const int32x4_t ki = vcvtq_s32_f32(k);
    float32x4_t r = vfmsq_f32(x, k, ln2_hi);
    r = vfmsq_f32(r, k, ln2_lo);
    float32x4_t p = vdupq_n_f32(1.3888889e-3f);
    p = vfmaq_f32(vdupq_n_f32(8.3333338e-3f), p, r);
    p = vfmaq_f32(vdupq_n_f32(4.1666668e-2f), p, r);
    p = vfmaq_f32(vdupq_n_f32(1.6666667e-1f), p, r);
    p = vfmaq_f32(vdupq_n_f32(0.5f), p, r);
    p = vfmaq_f32(one, p, r);
    p = vfmaq_f32(one, p, r);
    const float32x4_t s = vreinterpretq_f32_s32(
        vshlq_n_s32(vaddq_s32(ki, vdupq_n_s32(127)), 23));
    return vmulq_f32(p, s);
}

static inline float32x4_t neon_exp_f32_full(float32x4_t x) {
    x = vmaxq_f32(vdupq_n_f32(-103.97208404541015625f),
                  vminq_f32(vdupq_n_f32(89.0f), x));
    const float32x4_t log2e = vdupq_n_f32(1.44269504088896341f);
    const float32x4_t ln2_hi = vdupq_n_f32(0.693145751953125f);
    const float32x4_t ln2_lo = vdupq_n_f32(1.428606765330187e-6f);
    const float32x4_t one = vdupq_n_f32(1.0f);
    const float32x4_t k = vrndnq_f32(vmulq_f32(x, log2e));
    const int32x4_t ki = vcvtq_s32_f32(k);
    float32x4_t r = vfmsq_f32(x, k, ln2_hi);
    r = vfmsq_f32(r, k, ln2_lo);
    float32x4_t p = vdupq_n_f32(1.3888889e-3f);
    p = vfmaq_f32(vdupq_n_f32(8.3333338e-3f), p, r);
    p = vfmaq_f32(vdupq_n_f32(4.1666668e-2f), p, r);
    p = vfmaq_f32(vdupq_n_f32(1.6666667e-1f), p, r);
    p = vfmaq_f32(vdupq_n_f32(0.5f), p, r);
    p = vfmaq_f32(one, p, r);
    p = vfmaq_f32(one, p, r);
    const int32x4_t ks = vmaxq_s32(vminq_s32(ki, vdupq_n_s32(254)), vdupq_n_s32(-252));
    const int32x4_t k1 = vshrq_n_s32(ks, 1);
    const int32x4_t k2 = vsubq_s32(ks, k1);
    const float32x4_t s1 = vreinterpretq_f32_s32(
        vshlq_n_s32(vaddq_s32(k1, vdupq_n_s32(127)), 23));
    const float32x4_t s2 = vreinterpretq_f32_s32(
        vshlq_n_s32(vaddq_s32(k2, vdupq_n_s32(127)), 23));
    return vmulq_f32(vmulq_f32(p, s1), s2);
}

static inline float32x4_t neon_exp2_f32_fast(float32x4_t x) {
    const float32x4_t k = vrndnq_f32(x);
    const int32x4_t ki = vcvtq_s32_f32(k);
    const float32x4_t r = vsubq_f32(x, k);
    float32x4_t p = vdupq_n_f32(1.546973217e-04f);
    p = vfmaq_f32(vdupq_n_f32(1.340043265e-03f), p, r);
    p = vfmaq_f32(vdupq_n_f32(9.618025273e-03f), p, r);
    p = vfmaq_f32(vdupq_n_f32(5.550327152e-02f), p, r);
    p = vfmaq_f32(vdupq_n_f32(2.402265072e-01f), p, r);
    p = vfmaq_f32(vdupq_n_f32(6.931471825e-01f), p, r);
    p = vfmaq_f32(vdupq_n_f32(1.0f), p, r);
    const float32x4_t s = vreinterpretq_f32_s32(
        vshlq_n_s32(vaddq_s32(ki, vdupq_n_s32(127)), 23));
    return vmulq_f32(p, s);
}

static inline float32x4_t neon_expm1_f32_fast(float32x4_t x) {
    const float32x4_t one = vdupq_n_f32(1.0f);
    float32x4_t p = vdupq_n_f32(1.98412698e-4f);
    p = vfmaq_f32(vdupq_n_f32(1.38888889e-3f), p, x);
    p = vfmaq_f32(vdupq_n_f32(8.33333333e-3f), p, x);
    p = vfmaq_f32(vdupq_n_f32(4.16666667e-2f), p, x);
    p = vfmaq_f32(vdupq_n_f32(1.66666667e-1f), p, x);
    p = vfmaq_f32(vdupq_n_f32(0.5f), p, x);
    const float32x4_t small_v = vfmaq_f32(x, vmulq_f32(x, x), p);
    const float32x4_t wide_v = vsubq_f32(neon_exp_f32_fast(x), one);
    return vbslq_f32(vcleq_f32(vabsq_f32(x), vdupq_n_f32(0.35f)), small_v, wide_v);
}

// Fast NEON log/log2/log10 for positive normal floats in [1.1754944e-38, +inf).
template <NeonLogBase Base>
static inline float32x4_t neon_log_f32_fast(float32x4_t x) {
    constexpr float kScale = neon_log_poly_scale<Base>();
    const uint32x4_t ux = vreinterpretq_u32_f32(x);
    const uint32x4_t biased = vshrq_n_u32(vaddq_u32(ux, vdupq_n_u32(0x00400000u)), 23);
    const int32x4_t ei = vsubq_s32(vreinterpretq_s32_u32(biased), vdupq_n_s32(127));
    const float32x4_t m = vreinterpretq_f32_u32(
        vsubq_u32(ux, vshlq_n_u32(vreinterpretq_u32_s32(ei), 23)));
    const float32x4_t e = vcvtq_f32_s32(ei);
    const float32x4_t u = vsubq_f32(m, vdupq_n_f32(1.0f));
    float32x4_t p = vdupq_n_f32(-4.413553457e-2f * kScale);
    p = vfmaq_f32(vdupq_n_f32(1.032194468e-1f * kScale), p, u);
    p = vfmaq_f32(vdupq_n_f32(-1.310681637e-1f * kScale), p, u);
    p = vfmaq_f32(vdupq_n_f32(1.448485294e-1f * kScale), p, u);
    p = vfmaq_f32(vdupq_n_f32(-1.665304757e-1f * kScale), p, u);
    p = vfmaq_f32(vdupq_n_f32(1.999078531e-1f * kScale), p, u);
    p = vfmaq_f32(vdupq_n_f32(-2.499990939e-1f * kScale), p, u);
    p = vfmaq_f32(vdupq_n_f32(3.333346255e-1f * kScale), p, u);
    p = vfmaq_f32(vdupq_n_f32(-5.000000213e-1f * kScale), p, u);
    p = vfmaq_f32(vdupq_n_f32(9.999999972e-1f * kScale), p, u);
    if constexpr (Base == NeonLogBase::Two) {
        return vaddq_f32(e, vmulq_f32(u, p));
    } else {
        constexpr float kHi = Base == NeonLogBase::Ten ? 0.30102999566398119521f
                                                       : 0.693147182464599609375f;
        return vfmaq_f32(vmulq_f32(u, p), e, vdupq_n_f32(kHi));
    }
}

// Single-polynomial NEON log1p for normal inputs in (-0.9999, 1e37).
static inline float32x4_t neon_log1p_f32_fast(float32x4_t x) {
    const float32x4_t one = vdupq_n_f32(1.0f);
    const float32x4_t u = vaddq_f32(one, x);
    const uint32x4_t ux = vreinterpretq_u32_f32(u);
    const uint32x4_t biased = vshrq_n_u32(vaddq_u32(ux, vdupq_n_u32(0x00400000u)), 23);
    const int32x4_t ei = vsubq_s32(vreinterpretq_s32_u32(biased), vdupq_n_s32(127));
    const float32x4_t m = vreinterpretq_f32_u32(
        vsubq_u32(ux, vshlq_n_u32(vreinterpretq_u32_s32(ei), 23)));
    const uint32x4_t small = vceqq_s32(ei, vdupq_n_s32(0));
    const float32x4_t t = vbslq_f32(small, x, vsubq_f32(m, one));
    float32x4_t p = vdupq_n_f32(-4.413553457e-2f);
    p = vfmaq_f32(vdupq_n_f32(1.032194468e-1f), p, t);
    p = vfmaq_f32(vdupq_n_f32(-1.310681637e-1f), p, t);
    p = vfmaq_f32(vdupq_n_f32(1.448485294e-1f), p, t);
    p = vfmaq_f32(vdupq_n_f32(-1.665304757e-1f), p, t);
    p = vfmaq_f32(vdupq_n_f32(1.999078531e-1f), p, t);
    p = vfmaq_f32(vdupq_n_f32(-2.499990939e-1f), p, t);
    p = vfmaq_f32(vdupq_n_f32(3.333346255e-1f), p, t);
    p = vfmaq_f32(vdupq_n_f32(-5.000000213e-1f), p, t);
    p = vfmaq_f32(vdupq_n_f32(9.999999972e-1f), p, t);
    const float32x4_t poly = vmulq_f32(t, p);
    const float32x4_t e = vcvtq_f32_s32(ei);
    const float32x4_t wide = vfmaq_f32(poly, e, vdupq_n_f32(0.693147182464599609375f));
    return vbslq_f32(small, poly, wide);
}

// Branchless Eigen [13/6] rational tanh on NEON (exact +-0.0, +-inf -> +-1.0, NaN).
static inline float32x4_t neon_tanh_f32_rat(float32x4_t x) {
    const float32x4_t one = vdupq_n_f32(1.0f);
    const float32x4_t lim = vdupq_n_f32(7.90531110763549805f);
    const uint32x4_t sign_mask = vdupq_n_u32(0x80000000u);
    const float32x4_t ax = vabsq_f32(x);
    const float32x4_t xc = vminq_f32(lim, ax);
    const float32x4_t y = vmulq_f32(xc, xc);
    float32x4_t p = vdupq_n_f32(-5.641676159e-14f);
    p = vfmaq_f32(vdupq_n_f32(4.087417210e-11f), p, y);
    p = vfmaq_f32(vdupq_n_f32(-1.758378865e-08f), p, y);
    p = vfmaq_f32(vdupq_n_f32(1.046749912e-05f), p, y);
    p = vfmaq_f32(vdupq_n_f32(3.036098322e-03f), p, y);
    p = vfmaq_f32(vdupq_n_f32(1.302255392e-01f), p, y);
    p = vfmaq_f32(one, p, y);
    float32x4_t q = vdupq_n_f32(2.448660962e-04f);
    q = vfmaq_f32(vdupq_n_f32(2.422276326e-02f), q, y);
    q = vfmaq_f32(vdupq_n_f32(4.635583758e-01f), q, y);
    q = vfmaq_f32(one, q, y);
    float32x4_t r = vminq_f32(one, vdivq_f32(vmulq_f32(xc, p), q));
    r = vbslq_f32(vcgeq_f32(ax, lim), one, r);
    return vreinterpretq_f32_u32(
        vorrq_u32(vreinterpretq_u32_f32(r),
                  vandq_u32(vreinterpretq_u32_f32(x), sign_mask)));
}

// Branchless all-positive [11/10] rational erf on NEON (<= 3.3 ulp, NaN/+-inf/+-0 safe).
static inline float32x4_t neon_erf_f32_rat(float32x4_t x) {
    const float32x4_t one = vdupq_n_f32(1.0f);
    const float32x4_t lim = vdupq_n_f32(3.92f);
    const uint32x4_t sign_mask = vdupq_n_u32(0x80000000u);
    const float32x4_t ax = vabsq_f32(x);
    const float32x4_t xc = vminq_f32(lim, ax);
    const float32x4_t y = vmulq_f32(xc, xc);
    float32x4_t p = vdupq_n_f32(2.094156798e-06f);
    p = vfmaq_f32(vdupq_n_f32(2.872398763e-04f), p, y);
    p = vfmaq_f32(vdupq_n_f32(3.737382591e-03f), p, y);
    p = vfmaq_f32(vdupq_n_f32(5.266708136e-02f), p, y);
    p = vfmaq_f32(vdupq_n_f32(1.892672181e-01f), p, y);
    p = vfmaq_f32(vdupq_n_f32(1.128379226e+00f), p, y);
    float32x4_t q = vdupq_n_f32(3.868323984e-05f);
    q = vfmaq_f32(vdupq_n_f32(1.161486725e-03f), q, y);
    q = vfmaq_f32(vdupq_n_f32(1.490894333e-02f), q, y);
    q = vfmaq_f32(vdupq_n_f32(1.136996001e-01f), q, y);
    q = vfmaq_f32(vdupq_n_f32(5.010669231e-01f), q, y);
    q = vfmaq_f32(one, q, y);
    float32x4_t r = vminq_f32(one, vdivq_f32(vmulq_f32(xc, p), q));
    r = vbslq_f32(vcgeq_f32(ax, lim), one, r);
    return vreinterpretq_f32_u32(
        vorrq_u32(vreinterpretq_u32_f32(r),
                  vandq_u32(vreinterpretq_u32_f32(x), sign_mask)));
}

// Fast NEON erfc for |x| <= 9.0.
static inline float32x4_t neon_erfc_f32_fast(float32x4_t x) {
    const float32x4_t one = vdupq_n_f32(1.0f);
    const float32x4_t ax = vabsq_f32(x);
    const float32x4_t t = neon_rcp_nr_f32(vfmaq_f32(one, vdupq_n_f32(0.3275911f), ax));
    float32x4_t q = vdupq_n_f32(1.7310578515e-2f);
    q = vfmaq_f32(vdupq_n_f32(-4.6872685983e-2f), q, t);
    q = vfmaq_f32(vdupq_n_f32(-4.4495100226e-2f), q, t);
    q = vfmaq_f32(vdupq_n_f32(2.1182032722e-1f), q, t);
    q = vfmaq_f32(vdupq_n_f32(-1.5454427326e-1f), q, t);
    q = vfmaq_f32(vdupq_n_f32(2.3693767973e-1f), q, t);
    q = vfmaq_f32(vdupq_n_f32(6.6187245797e-2f), q, t);
    q = vfmaq_f32(vdupq_n_f32(1.7168252403e-1f), q, t);
    q = vfmaq_f32(vdupq_n_f32(1.7206103609e-1f), q, t);
    q = vfmaq_f32(vdupq_n_f32(1.8510092770e-1f), q, t);
    q = vfmaq_f32(vdupq_n_f32(1.8481174722e-1f), q, t);
    const float32x4_t sq = vmulq_f32(x, x);
    const float32x4_t sq_err = vfmsq_f32(sq, x, x);
    float32x4_t decay = neon_exp_f32_fast(vnegq_f32(sq));
    decay = vfmaq_f32(decay, decay, sq_err);
    const float32x4_t tail = vmulq_f32(vmulq_f32(q, t), decay);
    return vbslq_f32(vcltq_f32(x, vdupq_n_f32(0.0f)),
                     vsubq_f32(vdupq_n_f32(2.0f), tail), tail);
}

static inline float32x4_t neon_tan_poly_f32(float32x4_t r) {
    const float32x4_t y = vmulq_f32(r, r);
    float32x4_t p = vdupq_n_f32(3.863042453e-03f);
    p = vfmaq_f32(vdupq_n_f32(1.148713054e-03f), p, y);
    p = vfmaq_f32(vdupq_n_f32(9.987365454e-03f), p, y);
    p = vfmaq_f32(vdupq_n_f32(2.161313407e-02f), p, y);
    p = vfmaq_f32(vdupq_n_f32(5.399560556e-02f), p, y);
    p = vfmaq_f32(vdupq_n_f32(1.333322525e-01f), p, y);
    p = vfmaq_f32(vdupq_n_f32(3.333333433e-01f), p, y);
    return vfmaq_f32(r, vmulq_f32(r, y), p);
}

// Pure float32 3-term FMA Cody-Waite tan for |x| <= 200.
static inline float32x4_t neon_tan_cw_f32(float32x4_t x) {
    const float32x4_t inv_pio2 = vdupq_n_f32(0.63661977236758134308f);
    const float32x4_t p1 = vdupq_n_f32(1.5707963705062866211f);
    const float32x4_t p2 = vdupq_n_f32(-4.3711388286737928865e-8f);
    const float32x4_t p3 = vdupq_n_f32(-1.7151245100180909641e-15f);
    const float32x4_t kf = vrndnq_f32(vmulq_f32(x, inv_pio2));
    const int32x4_t ki = vcvtq_s32_f32(kf);
    float32x4_t r = vfmsq_f32(x, kf, p1);
    r = vfmsq_f32(r, kf, p2);
    r = vfmsq_f32(r, kf, p3);
    const float32x4_t t = neon_tan_poly_f32(r);
    const uint32x4_t odd = vtstq_u32(vreinterpretq_u32_s32(ki), vdupq_n_u32(1u));
    return vbslq_f32(odd, vnegq_f32(neon_rcp_nr_f32(t)), t);
}

static inline float32x4_t neon_atan_f32(float32x4_t x) {
    const float32x4_t one = vdupq_n_f32(1.0f);
    const float32x4_t t8 = vdupq_n_f32(0.41421356237309504880f);
    const float32x4_t huge = vdupq_n_f32(1.0e37f);
    const uint32x4_t sign_mask = vdupq_n_u32(0x80000000u);
    const float32x4_t ax = vabsq_f32(x);
    const uint32x4_t big = vcgtq_f32(ax, one);
    const float32x4_t ax_safe = vminq_f32(huge, vmaxq_f32(one, ax));
    const float32x4_t inv_ax = vreinterpretq_f32_u32(
        vandq_u32(vcltq_f32(ax, huge), vreinterpretq_u32_f32(neon_rcp_nr_f32(ax_safe))));
    const float32x4_t u = vbslq_f32(big, inv_ax, ax);
    const uint32x4_t over = vcgtq_f32(u, t8);
    const float32x4_t v = vmulq_f32(vsubq_f32(u, t8), neon_rcp_nr_f32(vfmaq_f32(one, u, t8)));
    const float32x4_t w = vbslq_f32(over, v, u);
    const float32x4_t y = vmulq_f32(w, w);
    float32x4_t p = vdupq_n_f32(-2.5157289730e-2f);
    p = vfmaq_f32(vdupq_n_f32(5.0106401570e-2f), p, y);
    p = vfmaq_f32(vdupq_n_f32(-6.5007834513e-2f), p, y);
    p = vfmaq_f32(vdupq_n_f32(7.6725048792e-2f), p, y);
    p = vfmaq_f32(vdupq_n_f32(-9.0894109278e-2f), p, y);
    p = vfmaq_f32(vdupq_n_f32(1.1111040776e-1f), p, y);
    p = vfmaq_f32(vdupq_n_f32(-1.4285712355e-1f), p, y);
    p = vfmaq_f32(vdupq_n_f32(1.9999999973e-1f), p, y);
    p = vfmaq_f32(vdupq_n_f32(-3.3333333333e-1f), p, y);
    const float32x4_t a = vfmaq_f32(w, vmulq_f32(w, y), p);
    const float32x4_t lifted = vbslq_f32(
        over, vaddq_f32(a, vdupq_n_f32(0.39269908169872415481f)), a);
    const float32x4_t r = vbslq_f32(
        big, vsubq_f32(vdupq_n_f32(1.57079632679489661923f), lifted), lifted);
    return vreinterpretq_f32_u32(
        vorrq_u32(vreinterpretq_u32_f32(r),
                  vandq_u32(vreinterpretq_u32_f32(x), sign_mask)));
}

static inline float32x4_t neon_asin_f32(float32x4_t x) {
    const float32x4_t one = vdupq_n_f32(1.0f);
    const float32x4_t half = vdupq_n_f32(0.5f);
    const uint32x4_t sign_mask = vdupq_n_u32(0x80000000u);
    const float32x4_t ax = vabsq_f32(x);
    const uint32x4_t small = vcleq_f32(ax, half);
    const float32x4_t y = vbslq_f32(small, vmulq_f32(ax, ax), vmulq_f32(vsubq_f32(one, ax), half));
    float32x4_t p = vdupq_n_f32(3.4078566240e-2f);
    p = vfmaq_f32(vdupq_n_f32(7.0976971196e-4f), p, y);
    p = vfmaq_f32(vdupq_n_f32(2.1211881877e-2f), p, y);
    p = vfmaq_f32(vdupq_n_f32(2.1733134550e-2f), p, y);
    p = vfmaq_f32(vdupq_n_f32(3.0443983482e-2f), p, y);
    p = vfmaq_f32(vdupq_n_f32(4.4639437168e-2f), p, y);
    p = vfmaq_f32(vdupq_n_f32(7.5000096023e-2f), p, y);
    p = vfmaq_f32(vdupq_n_f32(1.6666666565e-1f), p, y);
    const float32x4_t direct = vfmaq_f32(ax, vmulq_f32(ax, y), p);
    const float32x4_t t = vsqrtq_f32(y);
    const float32x4_t wide = vfmsq_f32(
        vdupq_n_f32(1.57079632679489661923f), vaddq_f32(t, t), vfmaq_f32(one, y, p));
    const float32x4_t r = vbslq_f32(small, direct, wide);
    return vreinterpretq_f32_u32(
        vorrq_u32(vreinterpretq_u32_f32(r),
                  vandq_u32(vreinterpretq_u32_f32(x), sign_mask)));
}

static inline float32x4_t neon_acos_f32(float32x4_t x) {
    const float32x4_t one = vdupq_n_f32(1.0f);
    const float32x4_t half = vdupq_n_f32(0.5f);
    const uint32x4_t sign_mask = vdupq_n_u32(0x80000000u);
    const float32x4_t ax = vabsq_f32(x);
    const uint32x4_t mid = vcleq_f32(ax, half);
    const float32x4_t y = vbslq_f32(mid, vmulq_f32(ax, ax), vmulq_f32(vsubq_f32(one, ax), half));
    float32x4_t p = vdupq_n_f32(3.4078566240e-2f);
    p = vfmaq_f32(vdupq_n_f32(7.0976971196e-4f), p, y);
    p = vfmaq_f32(vdupq_n_f32(2.1211881877e-2f), p, y);
    p = vfmaq_f32(vdupq_n_f32(2.1733134550e-2f), p, y);
    p = vfmaq_f32(vdupq_n_f32(3.0443983482e-2f), p, y);
    p = vfmaq_f32(vdupq_n_f32(4.4639437168e-2f), p, y);
    p = vfmaq_f32(vdupq_n_f32(7.5000096023e-2f), p, y);
    p = vfmaq_f32(vdupq_n_f32(1.6666666565e-1f), p, y);
    const float32x4_t direct = vfmaq_f32(ax, vmulq_f32(ax, y), p);
    const float32x4_t t = vsqrtq_f32(y);
    const float32x4_t tail = vmulq_f32(vaddq_f32(t, t), vfmaq_f32(one, y, p));
    const float32x4_t signed_direct = vreinterpretq_f32_u32(
        vorrq_u32(vreinterpretq_u32_f32(direct),
                  vandq_u32(vreinterpretq_u32_f32(x), sign_mask)));
    float32x4_t r = vsubq_f32(vdupq_n_f32(1.57079632679489661923f), signed_direct);
    r = vbslq_f32(vcgtq_f32(x, half), tail, r);
    r = vbslq_f32(vcltq_f32(x, vdupq_n_f32(-0.5f)),
                  vsubq_f32(vdupq_n_f32(3.14159265358979323846f), tail), r);
    return r;
}

static inline float32x4_t neon_sinh_f32_fast(float32x4_t x) {
    const uint32x4_t sign_mask = vdupq_n_u32(0x80000000u);
    const float32x4_t ax = vabsq_f32(x);
    const float32x4_t y = vmulq_f32(ax, ax);
    float32x4_t p = vdupq_n_f32(2.75573192e-6f);
    p = vfmaq_f32(vdupq_n_f32(1.98412698e-4f), p, y);
    p = vfmaq_f32(vdupq_n_f32(8.33333377e-3f), p, y);
    p = vfmaq_f32(vdupq_n_f32(1.66666667e-1f), p, y);
    const float32x4_t small_v = vfmaq_f32(ax, vmulq_f32(ax, y), p);
    const float32x4_t ep = neon_exp_f32_fast(ax);
    const float32x4_t wide_v = vmulq_f32(vdupq_n_f32(0.5f), vsubq_f32(ep, neon_rcp_nr_f32(ep)));
    const float32x4_t mag = vbslq_f32(vcleq_f32(ax, vdupq_n_f32(0.5f)), small_v, wide_v);
    return vreinterpretq_f32_u32(
        vorrq_u32(vreinterpretq_u32_f32(mag),
                  vandq_u32(vreinterpretq_u32_f32(x), sign_mask)));
}

static inline float32x4_t neon_cosh_f32_fast(float32x4_t a) {
    const float32x4_t ep = neon_exp_f32_fast(a);
    return vmulq_f32(vdupq_n_f32(0.5f), vaddq_f32(ep, neon_rcp_nr_f32(ep)));
}

static inline float32x4_t neon_asinh_f32_fast(float32x4_t x) {
    const float32x4_t one = vdupq_n_f32(1.0f);
    const uint32x4_t sign_mask = vdupq_n_u32(0x80000000u);
    const float32x4_t ax = vabsq_f32(x);
    const float32x4_t x2 = vmulq_f32(ax, ax);
    const float32x4_t t = vaddq_f32(
        ax, vmulq_f32(x2, neon_rcp_nr_f32(vaddq_f32(one, neon_sqrt_nr_f32(vaddq_f32(one, x2))))));
    const float32x4_t mag = neon_log1p_f32_fast(t);
    return vreinterpretq_f32_u32(
        vorrq_u32(vreinterpretq_u32_f32(mag),
                  vandq_u32(vreinterpretq_u32_f32(x), sign_mask)));
}

static inline float32x4_t neon_acosh_f32_fast(float32x4_t x) {
    const float32x4_t one = vdupq_n_f32(1.0f);
    const float32x4_t xm1 = vsubq_f32(x, one);
    const float32x4_t s = vmulq_f32(vaddq_f32(x, one), xm1);
    return neon_log1p_f32_fast(vaddq_f32(xm1, vsqrtq_f32(s)));
}

static inline float32x4_t neon_atanh_f32_fast(float32x4_t x) {
    const float32x4_t one = vdupq_n_f32(1.0f);
    const float32x4_t half = vdupq_n_f32(0.5f);
    const uint32x4_t sign_mask = vdupq_n_u32(0x80000000u);
    const float32x4_t ax = vabsq_f32(x);
    const float32x4_t t = vmulq_f32(vaddq_f32(ax, ax), neon_rcp_nr_f32(vsubq_f32(one, ax)));
    const float32x4_t mag = vmulq_f32(half, neon_log1p_f32_fast(t));
    return vreinterpretq_f32_u32(
        vorrq_u32(vreinterpretq_u32_f32(mag),
                  vandq_u32(vreinterpretq_u32_f32(x), sign_mask)));
}

// Direct zero-divide degree-10 even minimax GELU on NEON for |x| <= 2.15:
// gelu(x) = x * (0.5 + x * Q_10(x^2)), max_abs=2.82e-7, max_rel=4.65e-6.
static inline float32x4_t neon_gelu_none_f32_fast(float32x4_t x) {
    const float32x4_t u = vmulq_f32(x, x);
    float32x4_t p = vdupq_n_f32(1.813220581e-12f);
    p = vfmaq_f32(vdupq_n_f32(-8.284795072e-11f), p, u);
    p = vfmaq_f32(vdupq_n_f32(2.101000929e-09f), p, u);
    p = vfmaq_f32(vdupq_n_f32(-4.058307468e-08f), p, u);
    p = vfmaq_f32(vdupq_n_f32(6.643762163e-07f), p, u);
    p = vfmaq_f32(vdupq_n_f32(-9.442050214e-06f), p, u);
    p = vfmaq_f32(vdupq_n_f32(1.154319398e-04f), p, u);
    p = vfmaq_f32(vdupq_n_f32(-1.187326503e-03f), p, u);
    p = vfmaq_f32(vdupq_n_f32(9.973556735e-03f), p, u);
    p = vfmaq_f32(vdupq_n_f32(-6.649038196e-02f), p, u);
    p = vfmaq_f32(vdupq_n_f32(3.989422917e-01f), p, u);
    return vmulq_f32(x, vfmaq_f32(vdupq_n_f32(0.5f), x, p));
}

static inline float32x4_t neon_gelu_none_f32(float32x4_t x) {
    const float32x4_t half = vdupq_n_f32(0.5f);
    const float32x4_t one = vdupq_n_f32(1.0f);
    const float32x4_t alpha = vdupq_n_f32(0.70710678118654752440f);
    return vmulq_f32(vmulq_f32(half, x), vaddq_f32(one, neon_erf_f32_rat(vmulq_f32(x, alpha))));
}

static inline float32x4_t neon_gelu_tanh_f32(float32x4_t x) {
    const float32x4_t half = vdupq_n_f32(0.5f);
    const float32x4_t one = vdupq_n_f32(1.0f);
    const float32x4_t beta = vdupq_n_f32(0.79788456080286535588f);
    const float32x4_t kappa = vdupq_n_f32(0.044715f);
    const float32x4_t x3 = vmulq_f32(vmulq_f32(x, x), x);
    const float32x4_t in = vmulq_f32(beta, vfmaq_f32(x, kappa, x3));
    return vmulq_f32(vmulq_f32(half, x), vaddq_f32(one, neon_tanh_f32_rat(in)));
}

static inline float32x4_t neon_selu_f32(float32x4_t x) {
    const float32x4_t zero = vdupq_n_f32(0.0f);
    const float32x4_t lam = vdupq_n_f32(1.05070098735548049342f);
    const float32x4_t al = vdupq_n_f32(1.75809934084737685994f);
    const float32x4_t x_neg = vmaxq_f32(vdupq_n_f32(-87.0f), vminq_f32(zero, x));
    return vbslq_f32(vcgtq_f32(x, zero),
                     vmulq_f32(x, lam),
                     vmulq_f32(al, neon_expm1_f32_fast(x_neg)));
}

static inline float32x4_t neon_elu_posnegipt_f32(float32x4_t x, float32x4_t negc,
                                                 float32x4_t posc, float32x4_t negi) {
    const float32x4_t zero = vdupq_n_f32(0.0f);
    const float32x4_t scaled = vmaxq_f32(vdupq_n_f32(-87.0f), vmulq_f32(vminq_f32(zero, x), negi));
    return vbslq_f32(vcgeq_f32(x, zero),
                     vmulq_f32(x, posc),
                     vmulq_f32(neon_expm1_f32_fast(scaled), negc));
}

template <bool IsCos>
static inline float32x4_t neon_sincos_f32_fast(float32x4_t x) {
    const float32x4_t inv_pio2 = vdupq_n_f32(0.63661977236758134308f);
    const float32x4_t pio2_hi = vdupq_n_f32(1.5707963705062866211f);
    const float32x4_t pio2_mid = vdupq_n_f32(-4.3711388286737928865e-8f);
    const float32x4_t pio2_lo = vdupq_n_f32(-1.7151245100180909641e-15f);
    const float32x4_t k = vrndnq_f32(vmulq_f32(x, inv_pio2));
    int32x4_t ki = vcvtq_s32_f32(k);
    float32x4_t r = vfmsq_f32(x, k, pio2_hi);
    r = vfmsq_f32(r, k, pio2_mid);
    r = vfmsq_f32(r, k, pio2_lo);
    const float32x4_t r2 = vmulq_f32(r, r);
    // Degree-9 odd sin(r) and degree-8 even cos(r) on [-pi/4, pi/4] (<0.5 ULP).
    float32x4_t sp = vdupq_n_f32(2.75573192e-6f);
    sp = vfmaq_f32(vdupq_n_f32(-1.98412698e-4f), sp, r2);
    sp = vfmaq_f32(vdupq_n_f32(8.33333377e-3f), sp, r2);
    sp = vfmaq_f32(vdupq_n_f32(-1.66666667e-1f), sp, r2);
    const float32x4_t sv = vfmaq_f32(r, vmulq_f32(r, r2), sp);

    float32x4_t cp = vdupq_n_f32(2.48015873e-5f);
    cp = vfmaq_f32(vdupq_n_f32(-1.38888892e-3f), cp, r2);
    cp = vfmaq_f32(vdupq_n_f32(4.16666679e-2f), cp, r2);
    cp = vfmaq_f32(vdupq_n_f32(-0.5f), cp, r2);
    const float32x4_t cv = vfmaq_f32(vdupq_n_f32(1.0f), r2, cp);

    if constexpr (IsCos) ki = vaddq_s32(ki, vdupq_n_s32(1));
    const uint32x4_t swap = vtstq_u32(vreinterpretq_u32_s32(ki), vdupq_n_u32(1u));
    const uint32x4_t neg = vshlq_n_u32(vandq_u32(vreinterpretq_u32_s32(ki), vdupq_n_u32(2u)), 30);
    const float32x4_t val = vbslq_f32(swap, cv, sv);
    return vreinterpretq_f32_u32(veorq_u32(vreinterpretq_u32_f32(val), neg));
}

inline float32x4_t neon_eval_f32(VOp op, VParams prm, float32x4_t x) {
    const float32x4_t zero = vdupq_n_f32(0.0f);
    const float32x4_t one = vdupq_n_f32(1.0f);
    switch (op) {
        case VOp::Abs: return vabsq_f32(x);
        case VOp::Neg: return vnegq_f32(x);
        case VOp::Sign: {
            const uint32x4_t nz = vcgtq_f32(vabsq_f32(x), zero);
            const uint32x4_t s = vbslq_u32(vdupq_n_u32(0x80000000u),
                                           vreinterpretq_u32_f32(x),
                                           vdupq_n_u32(0x3f800000u));
            return vreinterpretq_f32_u32(vandq_u32(nz, s));
        }
        case VOp::Square: return vmulq_f32(x, x);
        case VOp::Reciprocal: return vdivq_f32(one, x);
        case VOp::Sqrt: return vsqrtq_f32(x);
        case VOp::Rsqrt: return vdivq_f32(one, vsqrtq_f32(x));
        case VOp::Floor: return vrndmq_f32(x);
        case VOp::Ceil: return vrndpq_f32(x);
        case VOp::Trunc: return vrndq_f32(x);
        case VOp::Round: return vrndnq_f32(x);
        case VOp::Frac: return vsubq_f32(x, vrndq_f32(x));
        case VOp::Relu: return vmaxq_f32(zero, x);
        case VOp::Exp: return tensorplay::tpsleef::exp(x);
        case VOp::Exp2: return tensorplay::tpsleef::exp2(x);
        case VOp::Expm1: return tensorplay::tpsleef::expm1(x);
        case VOp::Log: return tensorplay::tpsleef::log(x);
        case VOp::Log2: return tensorplay::tpsleef::log2(x);
        case VOp::Log10: return tensorplay::tpsleef::log10(x);
        case VOp::Log1p: return tensorplay::tpsleef::log1p(x);
        case VOp::Sin: return tensorplay::tpsleef::sin(x);
        case VOp::Cos: return tensorplay::tpsleef::cos(x);
        case VOp::Tan: return tensorplay::tpsleef::tan(x);
        case VOp::Asin: return neon_asin_f32(x);
        case VOp::Acos: return neon_acos_f32(x);
        case VOp::Atan: return neon_atan_f32(x);
        case VOp::Sinh: return tensorplay::tpsleef::sinh(x);
        case VOp::Cosh: return tensorplay::tpsleef::cosh(x);
        case VOp::Tanh: return neon_tanh_f32_rat(x);
        case VOp::Asinh: return tensorplay::tpsleef::asinh(x);
        case VOp::Acosh: return tensorplay::tpsleef::acosh(x);
        case VOp::Atanh: return tensorplay::tpsleef::atanh(x);
        case VOp::Erf: return neon_erf_f32_rat(x);
        case VOp::Erfc: return tensorplay::tpsleef::erfc(x);
        case VOp::Sinc: {
            const float32x4_t pi_x = vmulq_f32(x, vdupq_n_f32(3.14159265358979323846f));
            const uint32x4_t near_zero = vcltq_f32(vabsq_f32(pi_x), vdupq_n_f32(1e-30f));
            const float32x4_t safe = vbslq_f32(near_zero, one, pi_x);
            return vbslq_f32(near_zero, one, vdivq_f32(tensorplay::tpsleef::sin(safe), safe));
        }
        case VOp::Entr: {
            const uint32x4_t gt0 = vcgtq_f32(x, zero);
            const uint32x4_t eq0 = vceqq_f32(x, zero);
            const float32x4_t safe = vbslq_f32(gt0, x, one);
            const float32x4_t val = vnegq_f32(vmulq_f32(x, tensorplay::tpsleef::log(safe)));
            const float32x4_t res = vbslq_f32(gt0, val, vbslq_f32(eq0, zero, vdupq_n_f32(-INFINITY)));
            return vbslq_f32(vceqq_f32(x, x), res, x);
        }
        case VOp::Sigmoid: {
            return vdivq_f32(one, vaddq_f32(one, tensorplay::tpsleef::exp(vnegq_f32(x))));
        }
        case VOp::LogSigmoid: {
            const float32x4_t e = neon_exp_f32_full(vnegq_f32(vabsq_f32(x)));
            return vsubq_f32(vminq_f32(zero, x), tensorplay::tpsleef::log1p(e));
        }
        case VOp::Silu: {
            return vdivq_f32(x, vaddq_f32(one, tensorplay::tpsleef::exp(vnegq_f32(x))));
        }
        case VOp::GeluNone: return neon_gelu_none_f32(x);
        case VOp::GeluTanh: return neon_gelu_tanh_f32(x);
        case VOp::Mish: {
            const uint32x4_t big = vcgtq_f32(x, vdupq_n_f32(20.0f));
            const float32x4_t safe = vbslq_f32(big, zero, x);
            const float32x4_t sp = tensorplay::tpsleef::log1p(tensorplay::tpsleef::exp(safe));
            return vbslq_f32(big, x, vmulq_f32(x, neon_tanh_f32_rat(sp)));
        }
        case VOp::Selu: return neon_selu_f32(x);
        case VOp::Elu: {
            const float32x4_t negc = vdupq_n_f32(static_cast<float>(prm.p0));
            const float32x4_t posc = vdupq_n_f32(static_cast<float>(prm.p1));
            const float32x4_t negi = vdupq_n_f32(static_cast<float>(prm.p2));
            const uint32x4_t is_neg = vcltq_f32(x, zero);
            const float32x4_t safe_neg = vbslq_f32(is_neg, vmulq_f32(x, negi), zero);
            return vbslq_f32(is_neg,
                             vmulq_f32(tensorplay::tpsleef::expm1(safe_neg), negc),
                             vmulq_f32(x, posc));
        }
        case VOp::Softplus: {
            const float32x4_t beta = vdupq_n_f32(static_cast<float>(prm.p0));
            const float32x4_t inv_beta = vdupq_n_f32(static_cast<float>(1.0 / prm.p0));
            const float32x4_t thr = vdupq_n_f32(static_cast<float>(prm.p1));
            const float32x4_t bx = vmulq_f32(x, beta);
            const uint32x4_t big = vcgtq_f32(bx, thr);
            const float32x4_t safe = vbslq_f32(big, zero, bx);
            return vbslq_f32(big, x,
                             vmulq_f32(tensorplay::tpsleef::log1p(tensorplay::tpsleef::exp(safe)), inv_beta));
        }
        case VOp::Hardswish: {
            const float32x4_t three = vdupq_n_f32(3.0f);
            const float32x4_t six = vdupq_n_f32(6.0f);
            const float32x4_t inv6 = vdupq_n_f32(1.0f / 6.0f);
            const float32x4_t cl = vminq_f32(six, vmaxq_f32(zero, vaddq_f32(x, three)));
            return vmulq_f32(vmulq_f32(x, cl), inv6);
        }
        case VOp::Hardsigmoid: {
            const float32x4_t three = vdupq_n_f32(3.0f);
            const float32x4_t six = vdupq_n_f32(6.0f);
            const float32x4_t inv6 = vdupq_n_f32(1.0f / 6.0f);
            return vmulq_f32(vminq_f32(six, vmaxq_f32(zero, vaddq_f32(x, three))), inv6);
        }
        case VOp::LeakyRelu: {
            const float32x4_t sl = vdupq_n_f32(static_cast<float>(prm.p0));
            return vbslq_f32(vcltq_f32(x, zero), vmulq_f32(x, sl), x);
        }
        case VOp::Softshrink: {
            const float32x4_t lam = vdupq_n_f32(static_cast<float>(prm.p0));
            const float32x4_t nlam = vdupq_n_f32(static_cast<float>(-prm.p0));
            return vbslq_f32(vcgtq_f32(x, lam), vsubq_f32(x, lam),
                             vbslq_f32(vcltq_f32(x, nlam), vaddq_f32(x, lam), vmulq_f32(x, zero)));
        }
        case VOp::Threshold: {
            const float32x4_t thr = vdupq_n_f32(static_cast<float>(prm.p0));
            const float32x4_t val = vdupq_n_f32(static_cast<float>(prm.p1));
            return vbslq_f32(vcleq_f32(x, thr), val, x);
        }
        case VOp::Hardshrink: {
            const float32x4_t hi = vdupq_n_f32(static_cast<float>(prm.p0));
            return vbslq_f32(vcleq_f32(vabsq_f32(x), hi), zero, x);
        }
        case VOp::Hardtanh: {
            const float32x4_t lo = vdupq_n_f32(static_cast<float>(prm.p0));
            const float32x4_t hi = vdupq_n_f32(static_cast<float>(prm.p1));
            return vminq_f32(hi, vmaxq_f32(lo, x));
        }
        case VOp::Relu6: {
            return vminq_f32(vdupq_n_f32(6.0f), vmaxq_f32(zero, x));
        }
        default: return x;
    }
}

// Mike Giles's float32 erfinv piecewise polynomials (< 2.6e-7 max_rel over (-1, 1)).
// Assumes w = -log((1 - |x|) * (1 + |x|)) for |x| < 1.
static inline float32x4_t neon_erfinv_poly_lt5(float32x4_t x, float32x4_t w) {
    const float32x4_t t = vsubq_f32(w, vdupq_n_f32(2.5f));
    float32x4_t p = vdupq_n_f32(2.81022636e-08f);
    p = vfmaq_f32(vdupq_n_f32(3.43273939e-07f), p, t);
    p = vfmaq_f32(vdupq_n_f32(-3.52338770e-06f), p, t);
    p = vfmaq_f32(vdupq_n_f32(-4.39150654e-06f), p, t);
    p = vfmaq_f32(vdupq_n_f32(0.00021858087f), p, t);
    p = vfmaq_f32(vdupq_n_f32(-0.00125372503f), p, t);
    p = vfmaq_f32(vdupq_n_f32(-0.00417768164f), p, t);
    p = vfmaq_f32(vdupq_n_f32(0.246640727f), p, t);
    p = vfmaq_f32(vdupq_n_f32(1.50140941f), p, t);
    return vmulq_f32(p, x);
}

static inline float32x4_t neon_erfinv_poly_ge5(float32x4_t x, float32x4_t w) {
    const float32x4_t t = vsubq_f32(vsqrtq_f32(vmaxq_f32(w, vdupq_n_f32(0.0f))), vdupq_n_f32(3.0f));
    float32x4_t p = vdupq_n_f32(-0.000200214257f);
    p = vfmaq_f32(vdupq_n_f32(0.000100950558f), p, t);
    p = vfmaq_f32(vdupq_n_f32(0.00134934322f), p, t);
    p = vfmaq_f32(vdupq_n_f32(-0.00367342844f), p, t);
    p = vfmaq_f32(vdupq_n_f32(0.00573950773f), p, t);
    p = vfmaq_f32(vdupq_n_f32(-0.00762246130f), p, t);
    p = vfmaq_f32(vdupq_n_f32(0.00943887047f), p, t);
    p = vfmaq_f32(vdupq_n_f32(1.00167406f), p, t);
    p = vfmaq_f32(vdupq_n_f32(2.83297682f), p, t);
    return vmulq_f32(p, x);
}

// 4-way interleaved range-checked Newton-Raphson chunks for ARM64 NEON
// sqrt / reciprocal / rsqrt: unsigned-exponent check [2^-118, 2^117) rejects
// <=0, subnormals, >=2^117, Inf, and NaN in 8 integer ops per 16 floats and
// falls back to exact hardware vsqrtq_f32 / vdivq_f32 for those blocks.
#define TP_NEON_SQRT_BODY(S_PTR, D_PTR, IS_RESTRICT)                           \
    const uint32x4_t lo_u = vdupq_n_u32(0x04800000u);                          \
    constexpr uint32_t kSpan = 0x75800000u;                                    \
    const float* sp = (S_PTR);                                                 \
    float* dp = (D_PTR);                                                       \
    const float* const end = (S_PTR) + (n & ~int64_t(15));                     \
    const bool do_pf = (IS_RESTRICT) && (n > 131072);                          \
    for (; sp < end; sp += 16, dp += 16) {                                     \
        if (do_pf) __builtin_prefetch(sp + 128, 0, 1);                         \
        const float32x4_t x0 = vld1q_f32(sp);                                  \
        const float32x4_t x1 = vld1q_f32(sp + 4);                              \
        const float32x4_t x2 = vld1q_f32(sp + 8);                              \
        const float32x4_t x3 = vld1q_f32(sp + 12);                             \
        const uint32x4_t d0 = vsubq_u32(vreinterpretq_u32_f32(x0), lo_u);      \
        const uint32x4_t d1 = vsubq_u32(vreinterpretq_u32_f32(x1), lo_u);      \
        const uint32x4_t d2 = vsubq_u32(vreinterpretq_u32_f32(x2), lo_u);      \
        const uint32x4_t d3 = vsubq_u32(vreinterpretq_u32_f32(x3), lo_u);      \
        const uint32x4_t m = vmaxq_u32(vmaxq_u32(d0, d1), vmaxq_u32(d2, d3));  \
        if (__builtin_expect(vmaxvq_u32(m) < kSpan, 1)) {                      \
            float32x4_t y0 = vrsqrteq_f32(x0);                                 \
            float32x4_t y1 = vrsqrteq_f32(x1);                                 \
            float32x4_t y2 = vrsqrteq_f32(x2);                                 \
            float32x4_t y3 = vrsqrteq_f32(x3);                                 \
            y0 = vmulq_f32(y0, vrsqrtsq_f32(vmulq_f32(x0, y0), y0));           \
            y1 = vmulq_f32(y1, vrsqrtsq_f32(vmulq_f32(x1, y1), y1));           \
            y2 = vmulq_f32(y2, vrsqrtsq_f32(vmulq_f32(x2, y2), y2));           \
            y3 = vmulq_f32(y3, vrsqrtsq_f32(vmulq_f32(x3, y3), y3));           \
            y0 = vmulq_f32(y0, vrsqrtsq_f32(vmulq_f32(x0, y0), y0));           \
            y1 = vmulq_f32(y1, vrsqrtsq_f32(vmulq_f32(x1, y1), y1));           \
            y2 = vmulq_f32(y2, vrsqrtsq_f32(vmulq_f32(x2, y2), y2));           \
            y3 = vmulq_f32(y3, vrsqrtsq_f32(vmulq_f32(x3, y3), y3));           \
            vst1q_f32(dp,      vmulq_f32(x0, y0));                             \
            vst1q_f32(dp + 4,  vmulq_f32(x1, y1));                             \
            vst1q_f32(dp + 8,  vmulq_f32(x2, y2));                             \
            vst1q_f32(dp + 12, vmulq_f32(x3, y3));                             \
        } else {                                                               \
            vst1q_f32(dp,      vsqrtq_f32(x0));                                \
            vst1q_f32(dp + 4,  vsqrtq_f32(x1));                                \
            vst1q_f32(dp + 8,  vsqrtq_f32(x2));                                \
            vst1q_f32(dp + 12, vsqrtq_f32(x3));                                \
        }                                                                      \
    }                                                                          \
    int64_t i = static_cast<int64_t>(end - (S_PTR));                           \
    for (; i + 4 <= n; i += 4) vst1q_f32((D_PTR) + i, vsqrtq_f32(vld1q_f32((S_PTR) + i))); \
    for (; i < n; ++i) (D_PTR)[i] = std::sqrt((S_PTR)[i]);

__attribute__((noinline))
static void neon_sqrt_f32_chunk_restrict(const float* __restrict s,
                                         float* __restrict d, int64_t n) {
    TP_NEON_SQRT_BODY(s, d, true)
}

__attribute__((noinline))
static void neon_sqrt_f32_chunk_alias(const float* s, float* d, int64_t n) {
    TP_NEON_SQRT_BODY(s, d, false)
}
#undef TP_NEON_SQRT_BODY

#define TP_NEON_RCP_BODY(S_PTR, D_PTR, IS_RESTRICT)                            \
    const uint32x4_t lo_u = vdupq_n_u32(0x04800000u);                          \
    const float32x4_t one = vdupq_n_f32(1.0f);                                 \
    constexpr uint32_t kSpan = 0x75800000u;                                    \
    const float* sp = (S_PTR);                                                 \
    float* dp = (D_PTR);                                                       \
    const float* const end = (S_PTR) + (n & ~int64_t(15));                     \
    const bool do_pf = (IS_RESTRICT) && (n > 131072);                          \
    for (; sp < end; sp += 16, dp += 16) {                                     \
        if (do_pf) __builtin_prefetch(sp + 128, 0, 1);                         \
        const float32x4_t x0 = vld1q_f32(sp);                                  \
        const float32x4_t x1 = vld1q_f32(sp + 4);                              \
        const float32x4_t x2 = vld1q_f32(sp + 8);                              \
        const float32x4_t x3 = vld1q_f32(sp + 12);                             \
        const uint32x4_t d0 = vsubq_u32(vreinterpretq_u32_f32(vabsq_f32(x0)), lo_u); \
        const uint32x4_t d1 = vsubq_u32(vreinterpretq_u32_f32(vabsq_f32(x1)), lo_u); \
        const uint32x4_t d2 = vsubq_u32(vreinterpretq_u32_f32(vabsq_f32(x2)), lo_u); \
        const uint32x4_t d3 = vsubq_u32(vreinterpretq_u32_f32(vabsq_f32(x3)), lo_u); \
        const uint32x4_t m = vmaxq_u32(vmaxq_u32(d0, d1), vmaxq_u32(d2, d3));  \
        if (__builtin_expect(vmaxvq_u32(m) < kSpan, 1)) {                      \
            float32x4_t r0 = vrecpeq_f32(x0);                                  \
            float32x4_t r1 = vrecpeq_f32(x1);                                  \
            float32x4_t r2 = vrecpeq_f32(x2);                                  \
            float32x4_t r3 = vrecpeq_f32(x3);                                  \
            r0 = vmulq_f32(r0, vrecpsq_f32(x0, r0));                           \
            r1 = vmulq_f32(r1, vrecpsq_f32(x1, r1));                           \
            r2 = vmulq_f32(r2, vrecpsq_f32(x2, r2));                           \
            r3 = vmulq_f32(r3, vrecpsq_f32(x3, r3));                           \
            r0 = vmulq_f32(r0, vrecpsq_f32(x0, r0));                           \
            r1 = vmulq_f32(r1, vrecpsq_f32(x1, r1));                           \
            r2 = vmulq_f32(r2, vrecpsq_f32(x2, r2));                           \
            r3 = vmulq_f32(r3, vrecpsq_f32(x3, r3));                           \
            vst1q_f32(dp,      r0);                                            \
            vst1q_f32(dp + 4,  r1);                                            \
            vst1q_f32(dp + 8,  r2);                                            \
            vst1q_f32(dp + 12, r3);                                            \
        } else {                                                               \
            vst1q_f32(dp,      vdivq_f32(one, x0));                            \
            vst1q_f32(dp + 4,  vdivq_f32(one, x1));                            \
            vst1q_f32(dp + 8,  vdivq_f32(one, x2));                            \
            vst1q_f32(dp + 12, vdivq_f32(one, x3));                            \
        }                                                                      \
    }                                                                          \
    int64_t i = static_cast<int64_t>(end - (S_PTR));                           \
    for (; i + 4 <= n; i += 4) vst1q_f32((D_PTR) + i, vdivq_f32(one, vld1q_f32((S_PTR) + i))); \
    for (; i < n; ++i) (D_PTR)[i] = 1.0f / (S_PTR)[i];

__attribute__((noinline))
static void neon_rcp_f32_chunk_restrict(const float* __restrict s,
                                        float* __restrict d, int64_t n) {
    TP_NEON_RCP_BODY(s, d, true)
}

__attribute__((noinline))
static void neon_rcp_f32_chunk_alias(const float* s, float* d, int64_t n) {
    TP_NEON_RCP_BODY(s, d, false)
}
#undef TP_NEON_RCP_BODY

__attribute__((noinline))
static void neon_rsqrt_f32_chunk(const float* s, float* d, int64_t n) {
    const uint32x4_t lo_u = vdupq_n_u32(0x04800000u);
    const float32x4_t one = vdupq_n_f32(1.0f);
    constexpr uint32_t kSpan = 0x75800000u;
    const float* sp = s;
    float* dp = d;
    const float* const end = s + (n & ~int64_t(15));
    const bool do_pf = (n > 131072) && ((d + n <= s) || (s + n <= d));
    for (; sp < end; sp += 16, dp += 16) {
        if (do_pf) __builtin_prefetch(sp + 128, 0, 1);
        const float32x4_t x0 = vld1q_f32(sp);
        const float32x4_t x1 = vld1q_f32(sp + 4);
        const float32x4_t x2 = vld1q_f32(sp + 8);
        const float32x4_t x3 = vld1q_f32(sp + 12);
        const uint32x4_t d0 = vsubq_u32(vreinterpretq_u32_f32(x0), lo_u);
        const uint32x4_t d1 = vsubq_u32(vreinterpretq_u32_f32(x1), lo_u);
        const uint32x4_t d2 = vsubq_u32(vreinterpretq_u32_f32(x2), lo_u);
        const uint32x4_t d3 = vsubq_u32(vreinterpretq_u32_f32(x3), lo_u);
        const uint32x4_t m = vmaxq_u32(vmaxq_u32(d0, d1), vmaxq_u32(d2, d3));
        if (__builtin_expect(vmaxvq_u32(m) < kSpan, 1)) {
            float32x4_t y0 = vrsqrteq_f32(x0);
            float32x4_t y1 = vrsqrteq_f32(x1);
            float32x4_t y2 = vrsqrteq_f32(x2);
            float32x4_t y3 = vrsqrteq_f32(x3);
            y0 = vmulq_f32(y0, vrsqrtsq_f32(vmulq_f32(x0, y0), y0));
            y1 = vmulq_f32(y1, vrsqrtsq_f32(vmulq_f32(x1, y1), y1));
            y2 = vmulq_f32(y2, vrsqrtsq_f32(vmulq_f32(x2, y2), y2));
            y3 = vmulq_f32(y3, vrsqrtsq_f32(vmulq_f32(x3, y3), y3));
            y0 = vmulq_f32(y0, vrsqrtsq_f32(vmulq_f32(x0, y0), y0));
            y1 = vmulq_f32(y1, vrsqrtsq_f32(vmulq_f32(x1, y1), y1));
            y2 = vmulq_f32(y2, vrsqrtsq_f32(vmulq_f32(x2, y2), y2));
            y3 = vmulq_f32(y3, vrsqrtsq_f32(vmulq_f32(x3, y3), y3));
            vst1q_f32(dp,      y0);
            vst1q_f32(dp + 4,  y1);
            vst1q_f32(dp + 8,  y2);
            vst1q_f32(dp + 12, y3);
        } else {
            vst1q_f32(dp,      vdivq_f32(one, vsqrtq_f32(x0)));
            vst1q_f32(dp + 4,  vdivq_f32(one, vsqrtq_f32(x1)));
            vst1q_f32(dp + 8,  vdivq_f32(one, vsqrtq_f32(x2)));
            vst1q_f32(dp + 12, vdivq_f32(one, vsqrtq_f32(x3)));
        }
    }
    int64_t i = static_cast<int64_t>(end - s);
    for (; i + 4 <= n; i += 4) vst1q_f32(d + i, vdivq_f32(one, vsqrtq_f32(vld1q_f32(s + i))));
    for (; i < n; ++i) d[i] = 1.0f / std::sqrt(s[i]);
}

#define TP_NEON_LOOP_8X(EXPR)                                              \
    {                                                                      \
        for (; i + 32 <= n; i += 32) {                                     \
            const float32x4_t x0 = vld1q_f32(s + i);                       \
            const float32x4_t x1 = vld1q_f32(s + i + 4);                   \
            const float32x4_t x2 = vld1q_f32(s + i + 8);                   \
            const float32x4_t x3 = vld1q_f32(s + i + 12);                  \
            const float32x4_t x4 = vld1q_f32(s + i + 16);                  \
            const float32x4_t x5 = vld1q_f32(s + i + 20);                  \
            const float32x4_t x6 = vld1q_f32(s + i + 24);                  \
            const float32x4_t x7 = vld1q_f32(s + i + 28);                  \
            float32x4_t x = x0; const float32x4_t y0 = (EXPR);             \
            x = x1;             const float32x4_t y1 = (EXPR);             \
            x = x2;             const float32x4_t y2 = (EXPR);             \
            x = x3;             const float32x4_t y3 = (EXPR);             \
            x = x4;             const float32x4_t y4 = (EXPR);             \
            x = x5;             const float32x4_t y5 = (EXPR);             \
            x = x6;             const float32x4_t y6 = (EXPR);             \
            x = x7;             const float32x4_t y7 = (EXPR);             \
            vst1q_f32(d + i,      y0);                                     \
            vst1q_f32(d + i + 4,  y1);                                     \
            vst1q_f32(d + i + 8,  y2);                                     \
            vst1q_f32(d + i + 12, y3);                                     \
            vst1q_f32(d + i + 16, y4);                                     \
            vst1q_f32(d + i + 20, y5);                                     \
            vst1q_f32(d + i + 24, y6);                                     \
            vst1q_f32(d + i + 28, y7);                                     \
        }                                                                  \
        for (; i + 4 <= n; i += 4) {                                       \
            float32x4_t x = vld1q_f32(s + i);                              \
            vst1q_f32(d + i, (EXPR));                                      \
        }                                                                  \
    }

// Pointer-walking 4x NEON loop for aliased (in-place) sweeps: zero prfm so
// L2-resident 256k in-place ops never waste load-pipe slots.
#define TP_NEON_LOOP_4X_ALIAS(EXPR)                                        \
    {                                                                      \
        const float* sp = s;                                               \
        float* dp = d;                                                     \
        const float* const end = s + (n & ~int64_t(15));                   \
        for (; sp < end; sp += 16, dp += 16) {                             \
            const float32x4_t x0 = vld1q_f32(sp);                          \
            const float32x4_t x1 = vld1q_f32(sp + 4);                      \
            const float32x4_t x2 = vld1q_f32(sp + 8);                      \
            const float32x4_t x3 = vld1q_f32(sp + 12);                     \
            float32x4_t x = x0; const float32x4_t y0 = (EXPR);             \
            x = x1;             const float32x4_t y1 = (EXPR);             \
            x = x2;             const float32x4_t y2 = (EXPR);             \
            x = x3;             const float32x4_t y3 = (EXPR);             \
            vst1q_f32(dp,      y0);                                        \
            vst1q_f32(dp + 4,  y1);                                        \
            vst1q_f32(dp + 8,  y2);                                        \
            vst1q_f32(dp + 12, y3);                                        \
        }                                                                  \
        i = static_cast<int64_t>(end - s);                                 \
        for (; i + 4 <= n; i += 4) {                                       \
            float32x4_t x = vld1q_f32(s + i);                              \
            vst1q_f32(d + i, (EXPR));                                      \
        }                                                                  \
    }

// Software-pipelined 4x NEON loop for disjoint (out-of-place) sweeps: loads
// the next 64B cache line before storing the previous 64B (matching glibc's
// aarch64 memcpy ldp/stp pipeline), omitting prfm on L2-resident <=131072
// chunks (256k/2T) and prefetching 512B ahead on DRAM-streaming >131072 chunks.
#define TP_NEON_LOOP_4X_RESTRICT(EXPR)                                     \
    {                                                                      \
        if (n >= 32) {                                                     \
            const float* sp = s;                                           \
            float* dp = d;                                                 \
            const float* const end = s + (n & ~int64_t(15));               \
            float32x4_t x0 = vld1q_f32(sp);                                \
            float32x4_t x1 = vld1q_f32(sp + 4);                            \
            float32x4_t x2 = vld1q_f32(sp + 8);                            \
            float32x4_t x3 = vld1q_f32(sp + 12);                           \
            sp += 16;                                                      \
            if (n > 131072) {                                              \
                for (; sp < end; sp += 16, dp += 16) {                     \
                    __builtin_prefetch(sp + 128, 0, 1);                    \
                    float32x4_t x = x0; const float32x4_t y0 = (EXPR);     \
                    x = x1;             const float32x4_t y1 = (EXPR);     \
                    x = x2;             const float32x4_t y2 = (EXPR);     \
                    x = x3;             const float32x4_t y3 = (EXPR);     \
                    x0 = vld1q_f32(sp);                                    \
                    x1 = vld1q_f32(sp + 4);                                \
                    x2 = vld1q_f32(sp + 8);                                \
                    x3 = vld1q_f32(sp + 12);                               \
                    vst1q_f32(dp,      y0);                                \
                    vst1q_f32(dp + 4,  y1);                                \
                    vst1q_f32(dp + 8,  y2);                                \
                    vst1q_f32(dp + 12, y3);                                \
                }                                                          \
            } else {                                                       \
                for (; sp < end; sp += 16, dp += 16) {                     \
                    float32x4_t x = x0; const float32x4_t y0 = (EXPR);     \
                    x = x1;             const float32x4_t y1 = (EXPR);     \
                    x = x2;             const float32x4_t y2 = (EXPR);     \
                    x = x3;             const float32x4_t y3 = (EXPR);     \
                    x0 = vld1q_f32(sp);                                    \
                    x1 = vld1q_f32(sp + 4);                                \
                    x2 = vld1q_f32(sp + 8);                                \
                    x3 = vld1q_f32(sp + 12);                               \
                    vst1q_f32(dp,      y0);                                \
                    vst1q_f32(dp + 4,  y1);                                \
                    vst1q_f32(dp + 8,  y2);                                \
                    vst1q_f32(dp + 12, y3);                                \
                }                                                          \
            }                                                              \
            float32x4_t x = x0; const float32x4_t y0 = (EXPR);             \
            x = x1;             const float32x4_t y1 = (EXPR);             \
            x = x2;             const float32x4_t y2 = (EXPR);             \
            x = x3;             const float32x4_t y3 = (EXPR);             \
            vst1q_f32(dp,      y0);                                        \
            vst1q_f32(dp + 4,  y1);                                        \
            vst1q_f32(dp + 8,  y2);                                        \
            vst1q_f32(dp + 12, y3);                                        \
            i = static_cast<int64_t>(end - s);                             \
        }                                                                  \
        for (; i + 4 <= n; i += 4) {                                       \
            float32x4_t x = vld1q_f32(s + i);                              \
            vst1q_f32(d + i, (EXPR));                                      \
        }                                                                  \
    }

#define TP_NEON_LOOP_4X(EXPR) TP_NEON_LOOP_4X_ALIAS(EXPR)

#define TP_NEON_SIMPLE_LOOP_4X(EXPR)                                       \
    if constexpr (kIsRestrict) { TP_NEON_LOOP_4X_RESTRICT(EXPR); }         \
    else { TP_NEON_LOOP_4X_ALIAS(EXPR); }

// Compact simple bandwidth-bound NEON loops with disjoint (__restrict) and
// aliased variants.
#define TP_F32_SIMPLE_SWITCH_NEON(IS_RESTRICT)                             \
    constexpr bool kIsRestrict = (IS_RESTRICT);                            \
    const float32x4_t z = vdupq_n_f32(0.0f);                               \
    int64_t i = 0;                                                         \
    switch (op) {                                                          \
        case VOp::Abs:                                                     \
            TP_NEON_SIMPLE_LOOP_4X(vabsq_f32(x));                          \
            break;                                                         \
        case VOp::Neg:                                                     \
            TP_NEON_SIMPLE_LOOP_4X(vnegq_f32(x));                          \
            break;                                                         \
        case VOp::Square:                                                  \
            TP_NEON_SIMPLE_LOOP_4X(vmulq_f32(x, x));                       \
            break;                                                         \
        case VOp::Relu:                                                    \
            TP_NEON_SIMPLE_LOOP_4X(vmaxq_f32(z, x));                       \
            break;                                                         \
        case VOp::Floor:                                                   \
            TP_NEON_SIMPLE_LOOP_4X(vrndmq_f32(x));                         \
            break;                                                         \
        case VOp::Ceil:                                                    \
            TP_NEON_SIMPLE_LOOP_4X(vrndpq_f32(x));                         \
            break;                                                         \
        case VOp::Trunc:                                                   \
            TP_NEON_SIMPLE_LOOP_4X(vrndq_f32(x));                          \
            break;                                                         \
        case VOp::Round:                                                   \
            TP_NEON_SIMPLE_LOOP_4X(vrndnq_f32(x));                         \
            break;                                                         \
        case VOp::Frac:                                                    \
            TP_NEON_SIMPLE_LOOP_4X(vsubq_f32(x, vrndq_f32(x)));            \
            break;                                                         \
        case VOp::Sign:                                                    \
            TP_NEON_SIMPLE_LOOP_4X(vcvtq_f32_s32(vsubq_s32(                \
                vreinterpretq_s32_u32(vcltzq_f32(x)),                      \
                vreinterpretq_s32_u32(vcgtzq_f32(x)))));                   \
            break;                                                         \
        case VOp::Relu6: {                                                 \
            const float32x4_t six = vdupq_n_f32(6.0f);                     \
            TP_NEON_SIMPLE_LOOP_4X(vminq_f32(six, vmaxq_f32(z, x)));       \
            break;                                                         \
        }                                                                  \
        case VOp::Hardtanh: {                                              \
            const float32x4_t lo = vdupq_n_f32(static_cast<float>(prm.p0));\
            const float32x4_t hi = vdupq_n_f32(static_cast<float>(prm.p1));\
            TP_NEON_SIMPLE_LOOP_4X(vminq_f32(hi, vmaxq_f32(lo, x)));       \
            break;                                                         \
        }                                                                  \
        case VOp::LeakyRelu: {                                             \
            const float sl_f = static_cast<float>(prm.p0);                 \
            const float32x4_t sl = vdupq_n_f32(sl_f);                      \
            if (sl_f > 0.0f && sl_f <= 1.0f) {                             \
                TP_NEON_SIMPLE_LOOP_4X(vmaxq_f32(vmulq_f32(x, sl), x));    \
            } else if (sl_f > 1.0f && std::isfinite(sl_f)) {               \
                TP_NEON_SIMPLE_LOOP_4X(vminq_f32(vmulq_f32(x, sl), x));    \
            } else {                                                       \
                TP_NEON_SIMPLE_LOOP_4X(vbslq_f32(vcltq_f32(x, z), vmulq_f32(x, sl), x)); \
            }                                                              \
            break;                                                         \
        }                                                                  \
        case VOp::Hardswish: {                                             \
            const float32x4_t three = vdupq_n_f32(3.0f);                   \
            const float32x4_t six = vdupq_n_f32(6.0f);                     \
            const float32x4_t inv6 = vdupq_n_f32(1.0f / 6.0f);             \
            TP_NEON_SIMPLE_LOOP_4X(vmulq_f32(                              \
                vmulq_f32(x, vminq_f32(six, vmaxq_f32(z, vaddq_f32(x, three)))), inv6)); \
            break;                                                         \
        }                                                                  \
        case VOp::Hardsigmoid: {                                           \
            const float32x4_t one = vdupq_n_f32(1.0f);                     \
            const float32x4_t inv6 = vdupq_n_f32(1.0f / 6.0f);             \
            const float32x4_t half = vdupq_n_f32(0.5f);                    \
            TP_NEON_SIMPLE_LOOP_4X(vminq_f32(                              \
                one, vmaxq_f32(z, vfmaq_f32(half, x, inv6))));             \
            break;                                                         \
        }                                                                  \
        case VOp::Sqrt:                                                    \
            if constexpr (IS_RESTRICT) neon_sqrt_f32_chunk_restrict(s, d, n); \
            else neon_sqrt_f32_chunk_alias(s, d, n);                       \
            return;                                                        \
        case VOp::Reciprocal:                                              \
            if constexpr (IS_RESTRICT) neon_rcp_f32_chunk_restrict(s, d, n); \
            else neon_rcp_f32_chunk_alias(s, d, n);                        \
            return;                                                        \
        case VOp::Threshold: {                                             \
            const float32x4_t thr = vdupq_n_f32(static_cast<float>(prm.p0)); \
            const float32x4_t val = vdupq_n_f32(static_cast<float>(prm.p1)); \
            TP_NEON_SIMPLE_LOOP_4X(vbslq_f32(vcleq_f32(x, thr), val, x));  \
            break;                                                         \
        }                                                                  \
        case VOp::Hardshrink: {                                            \
            const float32x4_t hi = vdupq_n_f32(static_cast<float>(prm.p0));\
            TP_NEON_SIMPLE_LOOP_4X(vbslq_f32(vcleq_f32(vabsq_f32(x), hi), z, x)); \
            break;                                                         \
        }                                                                  \
        case VOp::Softshrink: {                                            \
            const float32x4_t lam = vdupq_n_f32(static_cast<float>(prm.p0)); \
            const float32x4_t nlam = vdupq_n_f32(static_cast<float>(-prm.p0)); \
            TP_NEON_SIMPLE_LOOP_4X(vbslq_f32(                              \
                vcgtq_f32(x, lam), vsubq_f32(x, lam),                      \
                vbslq_f32(vcltq_f32(x, nlam), vaddq_f32(x, lam), vmulq_f32(x, z)))); \
            break;                                                         \
        }                                                                  \
        default: break;                                                    \
    }                                                                      \
    for (; i < n; ++i) d[i] = scalar_apply_simple_f32(op, prm, s[i]);

__attribute__((noinline))
static void f32_simple_chunk_neon_restrict(VOp op, VParams prm,
                                           const float* __restrict s,
                                           float* __restrict d, int64_t n) {
    TP_F32_SIMPLE_SWITCH_NEON(true)
}

__attribute__((noinline))
static void f32_simple_chunk_neon_alias(VOp op, VParams prm,
                                        const float* s, float* d, int64_t n) {
    TP_F32_SIMPLE_SWITCH_NEON(false)
}
#undef TP_F32_SIMPLE_SWITCH_NEON
#undef TP_NEON_SIMPLE_LOOP_4X

template <NeonLogBase Base>
static inline void neon_log_range_loop(const float* s, float* d, int64_t n, int64_t& i) {
    const float32x4_t lo = vdupq_n_f32(1.1754944e-38f);
    const float32x4_t hi = vdupq_n_f32(3.4028234e38f);
    for (; i + 16 <= n; i += 16) {
        const float32x4_t x0 = vld1q_f32(s + i);
        const float32x4_t x1 = vld1q_f32(s + i + 4);
        const float32x4_t x2 = vld1q_f32(s + i + 8);
        const float32x4_t x3 = vld1q_f32(s + i + 12);
        const uint32x4_t ok = vandq_u32(
            vandq_u32(vandq_u32(vcgeq_f32(x0, lo), vcleq_f32(x0, hi)),
                      vandq_u32(vcgeq_f32(x1, lo), vcleq_f32(x1, hi))),
            vandq_u32(vandq_u32(vcgeq_f32(x2, lo), vcleq_f32(x2, hi)),
                      vandq_u32(vcgeq_f32(x3, lo), vcleq_f32(x3, hi))));
        if (vminvq_u32(ok) != 0) {
            const float32x4_t y0 = neon_log_f32_fast<Base>(x0);
            const float32x4_t y1 = neon_log_f32_fast<Base>(x1);
            const float32x4_t y2 = neon_log_f32_fast<Base>(x2);
            const float32x4_t y3 = neon_log_f32_fast<Base>(x3);
            vst1q_f32(d + i,      y0);
            vst1q_f32(d + i + 4,  y1);
            vst1q_f32(d + i + 8,  y2);
            vst1q_f32(d + i + 12, y3);
        } else {
            const float32x4_t z = vdupq_n_f32(0.0f);
            const uint32x4_t ge0 = vcgeq_f32(x0, z);
            const uint32x4_t ge1 = vcgeq_f32(x1, z);
            const uint32x4_t ge2 = vcgeq_f32(x2, z);
            const uint32x4_t ge3 = vcgeq_f32(x3, z);
            const float32x4_t qnan = vdupq_n_f32(std::numeric_limits<float>::quiet_NaN());
            if (vmaxvq_u32(vorrq_u32(vorrq_u32(ge0, ge1), vorrq_u32(ge2, ge3))) == 0) {
                vst1q_f32(d + i,      qnan);
                vst1q_f32(d + i + 4,  qnan);
                vst1q_f32(d + i + 8,  qnan);
                vst1q_f32(d + i + 12, qnan);
            } else {
                const uint32x4_t nan0 = vmvnq_u32(ge0);
                const uint32x4_t nan1 = vmvnq_u32(ge1);
                const uint32x4_t nan2 = vmvnq_u32(ge2);
                const uint32x4_t nan3 = vmvnq_u32(ge3);
                const uint32x4_t m0 = vorrq_u32(nan0, vandq_u32(vcgeq_f32(x0, lo), vcleq_f32(x0, hi)));
                const uint32x4_t m1 = vorrq_u32(nan1, vandq_u32(vcgeq_f32(x1, lo), vcleq_f32(x1, hi)));
                const uint32x4_t m2 = vorrq_u32(nan2, vandq_u32(vcgeq_f32(x2, lo), vcleq_f32(x2, hi)));
                const uint32x4_t m3 = vorrq_u32(nan3, vandq_u32(vcgeq_f32(x3, lo), vcleq_f32(x3, hi)));
                if (vminvq_u32(vandq_u32(vandq_u32(m0, m1), vandq_u32(m2, m3))) != 0) {
                    const float32x4_t one = vdupq_n_f32(1.0f);
                    vst1q_f32(d + i,      vbslq_f32(nan0, qnan, neon_log_f32_fast<Base>(vbslq_f32(nan0, one, x0))));
                    vst1q_f32(d + i + 4,  vbslq_f32(nan1, qnan, neon_log_f32_fast<Base>(vbslq_f32(nan1, one, x1))));
                    vst1q_f32(d + i + 8,  vbslq_f32(nan2, qnan, neon_log_f32_fast<Base>(vbslq_f32(nan2, one, x2))));
                    vst1q_f32(d + i + 12, vbslq_f32(nan3, qnan, neon_log_f32_fast<Base>(vbslq_f32(nan3, one, x3))));
                } else if constexpr (Base == NeonLogBase::Two) {
                    vst1q_f32(d + i,      tensorplay::tpsleef::log2(x0));
                    vst1q_f32(d + i + 4,  tensorplay::tpsleef::log2(x1));
                    vst1q_f32(d + i + 8,  tensorplay::tpsleef::log2(x2));
                    vst1q_f32(d + i + 12, tensorplay::tpsleef::log2(x3));
                } else if constexpr (Base == NeonLogBase::Ten) {
                    vst1q_f32(d + i,      tensorplay::tpsleef::log10(x0));
                    vst1q_f32(d + i + 4,  tensorplay::tpsleef::log10(x1));
                    vst1q_f32(d + i + 8,  tensorplay::tpsleef::log10(x2));
                    vst1q_f32(d + i + 12, tensorplay::tpsleef::log10(x3));
                } else {
                    vst1q_f32(d + i,      tensorplay::tpsleef::log(x0));
                    vst1q_f32(d + i + 4,  tensorplay::tpsleef::log(x1));
                    vst1q_f32(d + i + 8,  tensorplay::tpsleef::log(x2));
                    vst1q_f32(d + i + 12, tensorplay::tpsleef::log(x3));
                }
            }
        }
    }
}

// Dedicated spill-free NEON GELU chunk: direct zero-divide Q_10(x^2) for
// |x| <= 2.15f (NaN-safe because ARMv8 fmax/fmaxv propagate NaN and
// NaN <= 2.15f is false), with hardware-divide [11/10] rational fallback.
__attribute__((noinline))
static void neon_gelu_none_chunk_restrict(const float* __restrict s,
                                          float* __restrict d, int64_t n) {
    int64_t i = 0;
    for (; i + 16 <= n; i += 16) {
        const float32x4_t x0 = vld1q_f32(s + i);
        const float32x4_t x1 = vld1q_f32(s + i + 4);
        const float32x4_t x2 = vld1q_f32(s + i + 8);
        const float32x4_t x3 = vld1q_f32(s + i + 12);
        const float32x4_t mx = vmaxq_f32(
            vmaxq_f32(vabsq_f32(x0), vabsq_f32(x1)),
            vmaxq_f32(vabsq_f32(x2), vabsq_f32(x3)));
        if (__builtin_expect(vmaxvq_f32(mx) <= 2.15f, 1)) {
            const float32x4_t y0 = neon_gelu_none_f32_fast(x0);
            const float32x4_t y1 = neon_gelu_none_f32_fast(x1);
            const float32x4_t y2 = neon_gelu_none_f32_fast(x2);
            const float32x4_t y3 = neon_gelu_none_f32_fast(x3);
            vst1q_f32(d + i,      y0);
            vst1q_f32(d + i + 4,  y1);
            vst1q_f32(d + i + 8,  y2);
            vst1q_f32(d + i + 12, y3);
        } else {
            const float32x4_t y0 = neon_gelu_none_f32(x0);
            const float32x4_t y1 = neon_gelu_none_f32(x1);
            const float32x4_t y2 = neon_gelu_none_f32(x2);
            const float32x4_t y3 = neon_gelu_none_f32(x3);
            vst1q_f32(d + i,      y0);
            vst1q_f32(d + i + 4,  y1);
            vst1q_f32(d + i + 8,  y2);
            vst1q_f32(d + i + 12, y3);
        }
    }
    for (; i + 4 <= n; i += 4) {
        vst1q_f32(d + i, neon_gelu_none_f32(vld1q_f32(s + i)));
    }
    for (; i < n; ++i) {
        d[i] = scalar_apply(VOp::GeluNone, {}, s[i]);
    }
}

__attribute__((noinline))
static void neon_gelu_none_chunk_alias(const float* s, float* d, int64_t n) {
    int64_t i = 0;
    for (; i + 16 <= n; i += 16) {
        const float32x4_t x0 = vld1q_f32(s + i);
        const float32x4_t x1 = vld1q_f32(s + i + 4);
        const float32x4_t x2 = vld1q_f32(s + i + 8);
        const float32x4_t x3 = vld1q_f32(s + i + 12);
        const float32x4_t mx = vmaxq_f32(
            vmaxq_f32(vabsq_f32(x0), vabsq_f32(x1)),
            vmaxq_f32(vabsq_f32(x2), vabsq_f32(x3)));
        if (__builtin_expect(vmaxvq_f32(mx) <= 2.15f, 1)) {
            const float32x4_t y0 = neon_gelu_none_f32_fast(x0);
            const float32x4_t y1 = neon_gelu_none_f32_fast(x1);
            const float32x4_t y2 = neon_gelu_none_f32_fast(x2);
            const float32x4_t y3 = neon_gelu_none_f32_fast(x3);
            vst1q_f32(d + i,      y0);
            vst1q_f32(d + i + 4,  y1);
            vst1q_f32(d + i + 8,  y2);
            vst1q_f32(d + i + 12, y3);
        } else {
            const float32x4_t y0 = neon_gelu_none_f32(x0);
            const float32x4_t y1 = neon_gelu_none_f32(x1);
            const float32x4_t y2 = neon_gelu_none_f32(x2);
            const float32x4_t y3 = neon_gelu_none_f32(x3);
            vst1q_f32(d + i,      y0);
            vst1q_f32(d + i + 4,  y1);
            vst1q_f32(d + i + 8,  y2);
            vst1q_f32(d + i + 12, y3);
        }
    }
    for (; i + 4 <= n; i += 4) {
        vst1q_f32(d + i, neon_gelu_none_f32(vld1q_f32(s + i)));
    }
    for (; i < n; ++i) {
        d[i] = scalar_apply(VOp::GeluNone, {}, s[i]);
    }
}

void f32_chunk_neon(VOp op, VParams prm, const float* src, float* dst, int64_t b, int64_t e) {
    if (op == VOp::Lgamma) {
        for (int64_t i = b; i < e; ++i) dst[i] = scalar_apply(op, prm, src[i]);
        return;
    }
    const float* s = src + b;
    float* d = dst + b;
    const int64_t n = e - b;
    int64_t i = 0;

    switch (op) {
        case VOp::Reciprocal:
            neon_rcp_f32_chunk_alias(s, d, n);
            return;
        case VOp::Sqrt:
            neon_sqrt_f32_chunk_alias(s, d, n);
            return;
        case VOp::Rsqrt:
            neon_rsqrt_f32_chunk(s, d, n);
            return;
        case VOp::ErfInv: {
            const float32x4_t zero = vdupq_n_f32(0.0f);
            const float32x4_t one = vdupq_n_f32(1.0f);
            const float32x4_t five = vdupq_n_f32(5.0f);
            const float32x4_t qnan = vdupq_n_f32(std::numeric_limits<float>::quiet_NaN());
            const uint32x4_t sign_mask = vdupq_n_u32(0x80000000u);
            const uint32x4_t inf_bits = vdupq_n_u32(0x7f800000u);
            for (; i + 16 <= n; i += 16) {
                const float32x4_t x0 = vld1q_f32(s + i);
                const float32x4_t x1 = vld1q_f32(s + i + 4);
                const float32x4_t x2 = vld1q_f32(s + i + 8);
                const float32x4_t x3 = vld1q_f32(s + i + 12);
                const float32x4_t ax0 = vabsq_f32(x0);
                const float32x4_t ax1 = vabsq_f32(x1);
                const float32x4_t ax2 = vabsq_f32(x2);
                const float32x4_t ax3 = vabsq_f32(x3);
                const uint32x4_t in0 = vcltq_f32(ax0, one);
                const uint32x4_t in1 = vcltq_f32(ax1, one);
                const uint32x4_t in2 = vcltq_f32(ax2, one);
                const uint32x4_t in3 = vcltq_f32(ax3, one);
                const float32x4_t sax0 = vbslq_f32(in0, ax0, zero);
                const float32x4_t sax1 = vbslq_f32(in1, ax1, zero);
                const float32x4_t sax2 = vbslq_f32(in2, ax2, zero);
                const float32x4_t sax3 = vbslq_f32(in3, ax3, zero);
                const float32x4_t sx0 = vbslq_f32(in0, x0, zero);
                const float32x4_t sx1 = vbslq_f32(in1, x1, zero);
                const float32x4_t sx2 = vbslq_f32(in2, x2, zero);
                const float32x4_t sx3 = vbslq_f32(in3, x3, zero);
                const float32x4_t w0 = vnegq_f32(neon_log_f32_fast<NeonLogBase::E>(
                    vmulq_f32(vsubq_f32(one, sax0), vaddq_f32(one, sax0))));
                const float32x4_t w1 = vnegq_f32(neon_log_f32_fast<NeonLogBase::E>(
                    vmulq_f32(vsubq_f32(one, sax1), vaddq_f32(one, sax1))));
                const float32x4_t w2 = vnegq_f32(neon_log_f32_fast<NeonLogBase::E>(
                    vmulq_f32(vsubq_f32(one, sax2), vaddq_f32(one, sax2))));
                const float32x4_t w3 = vnegq_f32(neon_log_f32_fast<NeonLogBase::E>(
                    vmulq_f32(vsubq_f32(one, sax3), vaddq_f32(one, sax3))));
                float32x4_t y0, y1, y2, y3;
                const float32x4_t max_w = vmaxq_f32(vmaxq_f32(w0, w1), vmaxq_f32(w2, w3));
                if (__builtin_expect(vmaxvq_f32(max_w) < 5.0f, 1)) {
                    y0 = neon_erfinv_poly_lt5(sx0, w0);
                    y1 = neon_erfinv_poly_lt5(sx1, w1);
                    y2 = neon_erfinv_poly_lt5(sx2, w2);
                    y3 = neon_erfinv_poly_lt5(sx3, w3);
                } else {
                    y0 = vbslq_f32(vcltq_f32(w0, five), neon_erfinv_poly_lt5(sx0, w0), neon_erfinv_poly_ge5(sx0, w0));
                    y1 = vbslq_f32(vcltq_f32(w1, five), neon_erfinv_poly_lt5(sx1, w1), neon_erfinv_poly_ge5(sx1, w1));
                    y2 = vbslq_f32(vcltq_f32(w2, five), neon_erfinv_poly_lt5(sx2, w2), neon_erfinv_poly_ge5(sx2, w2));
                    y3 = vbslq_f32(vcltq_f32(w3, five), neon_erfinv_poly_lt5(sx3, w3), neon_erfinv_poly_ge5(sx3, w3));
                }
                const uint32x4_t all_in = vandq_u32(vandq_u32(in0, in1), vandq_u32(in2, in3));
                if (__builtin_expect(vminvq_u32(all_in) == 0, 0)) {
                    const float32x4_t inf0 = vreinterpretq_f32_u32(vorrq_u32(vandq_u32(vreinterpretq_u32_f32(x0), sign_mask), inf_bits));
                    const float32x4_t inf1 = vreinterpretq_f32_u32(vorrq_u32(vandq_u32(vreinterpretq_u32_f32(x1), sign_mask), inf_bits));
                    const float32x4_t inf2 = vreinterpretq_f32_u32(vorrq_u32(vandq_u32(vreinterpretq_u32_f32(x2), sign_mask), inf_bits));
                    const float32x4_t inf3 = vreinterpretq_f32_u32(vorrq_u32(vandq_u32(vreinterpretq_u32_f32(x3), sign_mask), inf_bits));
                    y0 = vbslq_f32(in0, y0, vbslq_f32(vceqq_f32(ax0, one), inf0, qnan));
                    y1 = vbslq_f32(in1, y1, vbslq_f32(vceqq_f32(ax1, one), inf1, qnan));
                    y2 = vbslq_f32(in2, y2, vbslq_f32(vceqq_f32(ax2, one), inf2, qnan));
                    y3 = vbslq_f32(in3, y3, vbslq_f32(vceqq_f32(ax3, one), inf3, qnan));
                }
                vst1q_f32(d + i,      y0);
                vst1q_f32(d + i + 4,  y1);
                vst1q_f32(d + i + 8,  y2);
                vst1q_f32(d + i + 12, y3);
            }
            for (; i < n; ++i) d[i] = scalar_apply(op, prm, s[i]);
            return;
        }
        case VOp::Exp: {
            const float32x4_t lim = vdupq_n_f32(87.0f);
            for (; i + 16 <= n; i += 16) {
                const float32x4_t x0 = vld1q_f32(s + i),     x1 = vld1q_f32(s + i + 4);
                const float32x4_t x2 = vld1q_f32(s + i + 8), x3 = vld1q_f32(s + i + 12);
                const uint32x4_t ok = vandq_u32(
                    vandq_u32(vcleq_f32(vabsq_f32(x0), lim), vcleq_f32(vabsq_f32(x1), lim)),
                    vandq_u32(vcleq_f32(vabsq_f32(x2), lim), vcleq_f32(vabsq_f32(x3), lim)));
                if (vminvq_u32(ok) != 0) {
                    const float32x4_t y0 = neon_exp_f32_fast(x0);
                    const float32x4_t y1 = neon_exp_f32_fast(x1);
                    const float32x4_t y2 = neon_exp_f32_fast(x2);
                    const float32x4_t y3 = neon_exp_f32_fast(x3);
                    vst1q_f32(d + i,      y0);
                    vst1q_f32(d + i + 4,  y1);
                    vst1q_f32(d + i + 8,  y2);
                    vst1q_f32(d + i + 12, y3);
                } else {
                    const float32x4_t ovf = vdupq_n_f32(89.0f);
                    const uint32x4_t all_ovf = vandq_u32(
                        vandq_u32(vcgtq_f32(x0, ovf), vcgtq_f32(x1, ovf)),
                        vandq_u32(vcgtq_f32(x2, ovf), vcgtq_f32(x3, ovf)));
                    if (vminvq_u32(all_ovf) != 0) {
                        const float32x4_t vinf = vdupq_n_f32(INFINITY);
                        vst1q_f32(d + i,      vinf);
                        vst1q_f32(d + i + 4,  vinf);
                        vst1q_f32(d + i + 8,  vinf);
                        vst1q_f32(d + i + 12, vinf);
                    } else {
                        const float32x4_t udf = vdupq_n_f32(-104.0f);
                        const uint32x4_t all_udf = vandq_u32(
                            vandq_u32(vcltq_f32(x0, udf), vcltq_f32(x1, udf)),
                            vandq_u32(vcltq_f32(x2, udf), vcltq_f32(x3, udf)));
                        if (vminvq_u32(all_udf) != 0) {
                            const float32x4_t z = vdupq_n_f32(0.0f);
                            vst1q_f32(d + i,      z);
                            vst1q_f32(d + i + 4,  z);
                            vst1q_f32(d + i + 8,  z);
                            vst1q_f32(d + i + 12, z);
                        } else {
                            vst1q_f32(d + i,      tensorplay::tpsleef::exp(x0));
                            vst1q_f32(d + i + 4,  tensorplay::tpsleef::exp(x1));
                            vst1q_f32(d + i + 8,  tensorplay::tpsleef::exp(x2));
                            vst1q_f32(d + i + 12, tensorplay::tpsleef::exp(x3));
                        }
                    }
                }
            }
            break;
        }
        case VOp::Exp2: {
            const float32x4_t lim = vdupq_n_f32(126.0f);
            for (; i + 16 <= n; i += 16) {
                const float32x4_t x0 = vld1q_f32(s + i),     x1 = vld1q_f32(s + i + 4);
                const float32x4_t x2 = vld1q_f32(s + i + 8), x3 = vld1q_f32(s + i + 12);
                const uint32x4_t ok = vandq_u32(
                    vandq_u32(vcleq_f32(vabsq_f32(x0), lim), vcleq_f32(vabsq_f32(x1), lim)),
                    vandq_u32(vcleq_f32(vabsq_f32(x2), lim), vcleq_f32(vabsq_f32(x3), lim)));
                if (vminvq_u32(ok) != 0) {
                    const float32x4_t y0 = neon_exp2_f32_fast(x0);
                    const float32x4_t y1 = neon_exp2_f32_fast(x1);
                    const float32x4_t y2 = neon_exp2_f32_fast(x2);
                    const float32x4_t y3 = neon_exp2_f32_fast(x3);
                    vst1q_f32(d + i,      y0);
                    vst1q_f32(d + i + 4,  y1);
                    vst1q_f32(d + i + 8,  y2);
                    vst1q_f32(d + i + 12, y3);
                } else {
                    vst1q_f32(d + i,      tensorplay::tpsleef::exp2(x0));
                    vst1q_f32(d + i + 4,  tensorplay::tpsleef::exp2(x1));
                    vst1q_f32(d + i + 8,  tensorplay::tpsleef::exp2(x2));
                    vst1q_f32(d + i + 12, tensorplay::tpsleef::exp2(x3));
                }
            }
            break;
        }
        case VOp::Expm1: {
            const float32x4_t lim = vdupq_n_f32(87.0f);
            for (; i + 16 <= n; i += 16) {
                const float32x4_t x0 = vld1q_f32(s + i),     x1 = vld1q_f32(s + i + 4);
                const float32x4_t x2 = vld1q_f32(s + i + 8), x3 = vld1q_f32(s + i + 12);
                const uint32x4_t ok = vandq_u32(
                    vandq_u32(vcleq_f32(vabsq_f32(x0), lim), vcleq_f32(vabsq_f32(x1), lim)),
                    vandq_u32(vcleq_f32(vabsq_f32(x2), lim), vcleq_f32(vabsq_f32(x3), lim)));
                if (vminvq_u32(ok) != 0) {
                    const float32x4_t y0 = neon_expm1_f32_fast(x0);
                    const float32x4_t y1 = neon_expm1_f32_fast(x1);
                    const float32x4_t y2 = neon_expm1_f32_fast(x2);
                    const float32x4_t y3 = neon_expm1_f32_fast(x3);
                    vst1q_f32(d + i,      y0);
                    vst1q_f32(d + i + 4,  y1);
                    vst1q_f32(d + i + 8,  y2);
                    vst1q_f32(d + i + 12, y3);
                } else {
                    vst1q_f32(d + i,      tensorplay::tpsleef::expm1(x0));
                    vst1q_f32(d + i + 4,  tensorplay::tpsleef::expm1(x1));
                    vst1q_f32(d + i + 8,  tensorplay::tpsleef::expm1(x2));
                    vst1q_f32(d + i + 12, tensorplay::tpsleef::expm1(x3));
                }
            }
            break;
        }
        case VOp::Log:
            neon_log_range_loop<NeonLogBase::E>(s, d, n, i);
            break;
        case VOp::Log2:
            neon_log_range_loop<NeonLogBase::Two>(s, d, n, i);
            break;
        case VOp::Log10:
            neon_log_range_loop<NeonLogBase::Ten>(s, d, n, i);
            break;
        case VOp::Log1p: {
            const float32x4_t lo = vdupq_n_f32(-0.9999f);
            const float32x4_t hi = vdupq_n_f32(1.0e37f);
            for (; i + 16 <= n; i += 16) {
                const float32x4_t x0 = vld1q_f32(s + i),     x1 = vld1q_f32(s + i + 4);
                const float32x4_t x2 = vld1q_f32(s + i + 8), x3 = vld1q_f32(s + i + 12);
                const uint32x4_t ok = vandq_u32(
                    vandq_u32(vandq_u32(vcgeq_f32(x0, lo), vcleq_f32(x0, hi)),
                              vandq_u32(vcgeq_f32(x1, lo), vcleq_f32(x1, hi))),
                    vandq_u32(vandq_u32(vcgeq_f32(x2, lo), vcleq_f32(x2, hi)),
                              vandq_u32(vcgeq_f32(x3, lo), vcleq_f32(x3, hi))));
                if (vminvq_u32(ok) != 0) {
                    const float32x4_t y0 = neon_log1p_f32_fast(x0);
                    const float32x4_t y1 = neon_log1p_f32_fast(x1);
                    const float32x4_t y2 = neon_log1p_f32_fast(x2);
                    const float32x4_t y3 = neon_log1p_f32_fast(x3);
                    vst1q_f32(d + i,      y0);
                    vst1q_f32(d + i + 4,  y1);
                    vst1q_f32(d + i + 8,  y2);
                    vst1q_f32(d + i + 12, y3);
                } else {
                    const float32x4_t neg1 = vdupq_n_f32(-1.0f);
                    const uint32x4_t ge0 = vcgeq_f32(x0, neg1);
                    const uint32x4_t ge1 = vcgeq_f32(x1, neg1);
                    const uint32x4_t ge2 = vcgeq_f32(x2, neg1);
                    const uint32x4_t ge3 = vcgeq_f32(x3, neg1);
                    const float32x4_t qnan = vdupq_n_f32(std::numeric_limits<float>::quiet_NaN());
                    if (vmaxvq_u32(vorrq_u32(vorrq_u32(ge0, ge1), vorrq_u32(ge2, ge3))) == 0) {
                        vst1q_f32(d + i,      qnan);
                        vst1q_f32(d + i + 4,  qnan);
                        vst1q_f32(d + i + 8,  qnan);
                        vst1q_f32(d + i + 12, qnan);
                    } else {
                        const uint32x4_t nan0 = vmvnq_u32(ge0);
                        const uint32x4_t nan1 = vmvnq_u32(ge1);
                        const uint32x4_t nan2 = vmvnq_u32(ge2);
                        const uint32x4_t nan3 = vmvnq_u32(ge3);
                        const uint32x4_t m0 = vorrq_u32(nan0, vandq_u32(vcgeq_f32(x0, lo), vcleq_f32(x0, hi)));
                        const uint32x4_t m1 = vorrq_u32(nan1, vandq_u32(vcgeq_f32(x1, lo), vcleq_f32(x1, hi)));
                        const uint32x4_t m2 = vorrq_u32(nan2, vandq_u32(vcgeq_f32(x2, lo), vcleq_f32(x2, hi)));
                        const uint32x4_t m3 = vorrq_u32(nan3, vandq_u32(vcgeq_f32(x3, lo), vcleq_f32(x3, hi)));
                        if (vminvq_u32(vandq_u32(vandq_u32(m0, m1), vandq_u32(m2, m3))) != 0) {
                            const float32x4_t z = vdupq_n_f32(0.0f);
                            vst1q_f32(d + i,      vbslq_f32(nan0, qnan, neon_log1p_f32_fast(vbslq_f32(nan0, z, x0))));
                            vst1q_f32(d + i + 4,  vbslq_f32(nan1, qnan, neon_log1p_f32_fast(vbslq_f32(nan1, z, x1))));
                            vst1q_f32(d + i + 8,  vbslq_f32(nan2, qnan, neon_log1p_f32_fast(vbslq_f32(nan2, z, x2))));
                            vst1q_f32(d + i + 12, vbslq_f32(nan3, qnan, neon_log1p_f32_fast(vbslq_f32(nan3, z, x3))));
                        } else {
                            vst1q_f32(d + i,      tensorplay::tpsleef::log1p(x0));
                            vst1q_f32(d + i + 4,  tensorplay::tpsleef::log1p(x1));
                            vst1q_f32(d + i + 8,  tensorplay::tpsleef::log1p(x2));
                            vst1q_f32(d + i + 12, tensorplay::tpsleef::log1p(x3));
                        }
                    }
                }
            }
            break;
        }
        case VOp::Tanh:
            TP_NEON_LOOP_4X(neon_tanh_f32_rat(x));
            break;
        case VOp::Erf:
            TP_NEON_LOOP_4X(neon_erf_f32_rat(x));
            break;
        case VOp::Erfc: {
            const float32x4_t lim = vdupq_n_f32(9.0f);
            for (; i + 16 <= n; i += 16) {
                const float32x4_t x0 = vld1q_f32(s + i),     x1 = vld1q_f32(s + i + 4);
                const float32x4_t x2 = vld1q_f32(s + i + 8), x3 = vld1q_f32(s + i + 12);
                const uint32x4_t ok = vandq_u32(
                    vandq_u32(vcleq_f32(vabsq_f32(x0), lim), vcleq_f32(vabsq_f32(x1), lim)),
                    vandq_u32(vcleq_f32(vabsq_f32(x2), lim), vcleq_f32(vabsq_f32(x3), lim)));
                if (vminvq_u32(ok) != 0) {
                    const float32x4_t y0 = neon_erfc_f32_fast(x0);
                    const float32x4_t y1 = neon_erfc_f32_fast(x1);
                    const float32x4_t y2 = neon_erfc_f32_fast(x2);
                    const float32x4_t y3 = neon_erfc_f32_fast(x3);
                    vst1q_f32(d + i,      y0);
                    vst1q_f32(d + i + 4,  y1);
                    vst1q_f32(d + i + 8,  y2);
                    vst1q_f32(d + i + 12, y3);
                } else {
                    vst1q_f32(d + i,      tensorplay::tpsleef::erfc(x0));
                    vst1q_f32(d + i + 4,  tensorplay::tpsleef::erfc(x1));
                    vst1q_f32(d + i + 8,  tensorplay::tpsleef::erfc(x2));
                    vst1q_f32(d + i + 12, tensorplay::tpsleef::erfc(x3));
                }
            }
            break;
        }
        case VOp::Sin: {
            const float32x4_t lim = vdupq_n_f32(117.0f);
            for (; i + 16 <= n; i += 16) {
                const float32x4_t x0 = vld1q_f32(s + i),     x1 = vld1q_f32(s + i + 4);
                const float32x4_t x2 = vld1q_f32(s + i + 8), x3 = vld1q_f32(s + i + 12);
                const uint32x4_t ok = vandq_u32(
                    vandq_u32(vcleq_f32(vabsq_f32(x0), lim), vcleq_f32(vabsq_f32(x1), lim)),
                    vandq_u32(vcleq_f32(vabsq_f32(x2), lim), vcleq_f32(vabsq_f32(x3), lim)));
                if (vminvq_u32(ok) != 0) {
                    const float32x4_t y0 = neon_sincos_f32_fast<false>(x0);
                    const float32x4_t y1 = neon_sincos_f32_fast<false>(x1);
                    const float32x4_t y2 = neon_sincos_f32_fast<false>(x2);
                    const float32x4_t y3 = neon_sincos_f32_fast<false>(x3);
                    vst1q_f32(d + i,      y0);
                    vst1q_f32(d + i + 4,  y1);
                    vst1q_f32(d + i + 8,  y2);
                    vst1q_f32(d + i + 12, y3);
                } else {
                    vst1q_f32(d + i,      tensorplay::tpsleef::sin(x0));
                    vst1q_f32(d + i + 4,  tensorplay::tpsleef::sin(x1));
                    vst1q_f32(d + i + 8,  tensorplay::tpsleef::sin(x2));
                    vst1q_f32(d + i + 12, tensorplay::tpsleef::sin(x3));
                }
            }
            break;
        }
        case VOp::Cos: {
            const float32x4_t lim = vdupq_n_f32(117.0f);
            for (; i + 16 <= n; i += 16) {
                const float32x4_t x0 = vld1q_f32(s + i),     x1 = vld1q_f32(s + i + 4);
                const float32x4_t x2 = vld1q_f32(s + i + 8), x3 = vld1q_f32(s + i + 12);
                const uint32x4_t ok = vandq_u32(
                    vandq_u32(vcleq_f32(vabsq_f32(x0), lim), vcleq_f32(vabsq_f32(x1), lim)),
                    vandq_u32(vcleq_f32(vabsq_f32(x2), lim), vcleq_f32(vabsq_f32(x3), lim)));
                if (vminvq_u32(ok) != 0) {
                    const float32x4_t y0 = neon_sincos_f32_fast<true>(x0);
                    const float32x4_t y1 = neon_sincos_f32_fast<true>(x1);
                    const float32x4_t y2 = neon_sincos_f32_fast<true>(x2);
                    const float32x4_t y3 = neon_sincos_f32_fast<true>(x3);
                    vst1q_f32(d + i,      y0);
                    vst1q_f32(d + i + 4,  y1);
                    vst1q_f32(d + i + 8,  y2);
                    vst1q_f32(d + i + 12, y3);
                } else {
                    vst1q_f32(d + i,      tensorplay::tpsleef::cos(x0));
                    vst1q_f32(d + i + 4,  tensorplay::tpsleef::cos(x1));
                    vst1q_f32(d + i + 8,  tensorplay::tpsleef::cos(x2));
                    vst1q_f32(d + i + 12, tensorplay::tpsleef::cos(x3));
                }
            }
            break;
        }
        case VOp::Tan: {
            const float32x4_t qpi = vdupq_n_f32(0.78539816339744830962f);
            const float32x4_t cw_lim = vdupq_n_f32(200.0f);
            for (; i + 16 <= n; i += 16) {
                const float32x4_t x0 = vld1q_f32(s + i),     x1 = vld1q_f32(s + i + 4);
                const float32x4_t x2 = vld1q_f32(s + i + 8), x3 = vld1q_f32(s + i + 12);
                const float32x4_t a0 = vabsq_f32(x0), a1 = vabsq_f32(x1);
                const float32x4_t a2 = vabsq_f32(x2), a3 = vabsq_f32(x3);
                const uint32x4_t ok_qpi = vandq_u32(
                    vandq_u32(vcleq_f32(a0, qpi), vcleq_f32(a1, qpi)),
                    vandq_u32(vcleq_f32(a2, qpi), vcleq_f32(a3, qpi)));
                if (vminvq_u32(ok_qpi) != 0) {
                    const float32x4_t y0 = neon_tan_poly_f32(x0);
                    const float32x4_t y1 = neon_tan_poly_f32(x1);
                    const float32x4_t y2 = neon_tan_poly_f32(x2);
                    const float32x4_t y3 = neon_tan_poly_f32(x3);
                    vst1q_f32(d + i,      y0);
                    vst1q_f32(d + i + 4,  y1);
                    vst1q_f32(d + i + 8,  y2);
                    vst1q_f32(d + i + 12, y3);
                } else {
                    const uint32x4_t ok_cw = vandq_u32(
                        vandq_u32(vcleq_f32(a0, cw_lim), vcleq_f32(a1, cw_lim)),
                        vandq_u32(vcleq_f32(a2, cw_lim), vcleq_f32(a3, cw_lim)));
                    if (vminvq_u32(ok_cw) != 0) {
                        const float32x4_t y0 = neon_tan_cw_f32(x0);
                        const float32x4_t y1 = neon_tan_cw_f32(x1);
                        const float32x4_t y2 = neon_tan_cw_f32(x2);
                        const float32x4_t y3 = neon_tan_cw_f32(x3);
                        vst1q_f32(d + i,      y0);
                        vst1q_f32(d + i + 4,  y1);
                        vst1q_f32(d + i + 8,  y2);
                        vst1q_f32(d + i + 12, y3);
                    } else {
                        vst1q_f32(d + i,      tensorplay::tpsleef::tan(x0));
                        vst1q_f32(d + i + 4,  tensorplay::tpsleef::tan(x1));
                        vst1q_f32(d + i + 8,  tensorplay::tpsleef::tan(x2));
                        vst1q_f32(d + i + 12, tensorplay::tpsleef::tan(x3));
                    }
                }
            }
            break;
        }
        case VOp::Atan:
            TP_NEON_LOOP_4X(neon_atan_f32(x));
            break;
        case VOp::Asin:
            TP_NEON_LOOP_4X(neon_asin_f32(x));
            break;
        case VOp::Acos:
            TP_NEON_LOOP_4X(neon_acos_f32(x));
            break;
        case VOp::Sinc: {
            const float32x4_t pi = vdupq_n_f32(3.14159265358979323846f);
            const float32x4_t lo = vdupq_n_f32(1.0e-30f);
            const float32x4_t hi = vdupq_n_f32(117.0f);
            for (; i + 16 <= n; i += 16) {
                const float32x4_t x0 = vld1q_f32(s + i),     x1 = vld1q_f32(s + i + 4);
                const float32x4_t x2 = vld1q_f32(s + i + 8), x3 = vld1q_f32(s + i + 12);
                const float32x4_t p0 = vmulq_f32(pi, x0), p1 = vmulq_f32(pi, x1);
                const float32x4_t p2 = vmulq_f32(pi, x2), p3 = vmulq_f32(pi, x3);
                const float32x4_t a0 = vabsq_f32(p0), a1 = vabsq_f32(p1);
                const float32x4_t a2 = vabsq_f32(p2), a3 = vabsq_f32(p3);
                const uint32x4_t ok = vandq_u32(
                    vandq_u32(vandq_u32(vcgeq_f32(a0, lo), vcleq_f32(a0, hi)),
                              vandq_u32(vcgeq_f32(a1, lo), vcleq_f32(a1, hi))),
                    vandq_u32(vandq_u32(vcgeq_f32(a2, lo), vcleq_f32(a2, hi)),
                              vandq_u32(vcgeq_f32(a3, lo), vcleq_f32(a3, hi))));
                if (vminvq_u32(ok) != 0) {
                    const float32x4_t y0 = vmulq_f32(neon_sincos_f32_fast<false>(p0), neon_rcp_nr_f32(p0));
                    const float32x4_t y1 = vmulq_f32(neon_sincos_f32_fast<false>(p1), neon_rcp_nr_f32(p1));
                    const float32x4_t y2 = vmulq_f32(neon_sincos_f32_fast<false>(p2), neon_rcp_nr_f32(p2));
                    const float32x4_t y3 = vmulq_f32(neon_sincos_f32_fast<false>(p3), neon_rcp_nr_f32(p3));
                    vst1q_f32(d + i,      y0);
                    vst1q_f32(d + i + 4,  y1);
                    vst1q_f32(d + i + 8,  y2);
                    vst1q_f32(d + i + 12, y3);
                } else {
                    vst1q_f32(d + i,      neon_eval_f32(VOp::Sinc, prm, x0));
                    vst1q_f32(d + i + 4,  neon_eval_f32(VOp::Sinc, prm, x1));
                    vst1q_f32(d + i + 8,  neon_eval_f32(VOp::Sinc, prm, x2));
                    vst1q_f32(d + i + 12, neon_eval_f32(VOp::Sinc, prm, x3));
                }
            }
            break;
        }
        case VOp::Sinh: {
            const float32x4_t lim = vdupq_n_f32(87.0f);
            for (; i + 16 <= n; i += 16) {
                const float32x4_t x0 = vld1q_f32(s + i),     x1 = vld1q_f32(s + i + 4);
                const float32x4_t x2 = vld1q_f32(s + i + 8), x3 = vld1q_f32(s + i + 12);
                const uint32x4_t ok = vandq_u32(
                    vandq_u32(vcleq_f32(vabsq_f32(x0), lim), vcleq_f32(vabsq_f32(x1), lim)),
                    vandq_u32(vcleq_f32(vabsq_f32(x2), lim), vcleq_f32(vabsq_f32(x3), lim)));
                if (vminvq_u32(ok) != 0) {
                    const float32x4_t y0 = neon_sinh_f32_fast(x0);
                    const float32x4_t y1 = neon_sinh_f32_fast(x1);
                    const float32x4_t y2 = neon_sinh_f32_fast(x2);
                    const float32x4_t y3 = neon_sinh_f32_fast(x3);
                    vst1q_f32(d + i,      y0);
                    vst1q_f32(d + i + 4,  y1);
                    vst1q_f32(d + i + 8,  y2);
                    vst1q_f32(d + i + 12, y3);
                } else {
                    vst1q_f32(d + i,      tensorplay::tpsleef::sinh(x0));
                    vst1q_f32(d + i + 4,  tensorplay::tpsleef::sinh(x1));
                    vst1q_f32(d + i + 8,  tensorplay::tpsleef::sinh(x2));
                    vst1q_f32(d + i + 12, tensorplay::tpsleef::sinh(x3));
                }
            }
            break;
        }
        case VOp::Cosh: {
            const float32x4_t lim = vdupq_n_f32(87.0f);
            const float32x4_t ovf = vdupq_n_f32(89.415986f);
            const float32x4_t pinf = vdupq_n_f32(std::numeric_limits<float>::infinity());
            for (; i + 16 <= n; i += 16) {
                const float32x4_t x0 = vld1q_f32(s + i),     x1 = vld1q_f32(s + i + 4);
                const float32x4_t x2 = vld1q_f32(s + i + 8), x3 = vld1q_f32(s + i + 12);
                const float32x4_t a0 = vabsq_f32(x0), a1 = vabsq_f32(x1);
                const float32x4_t a2 = vabsq_f32(x2), a3 = vabsq_f32(x3);
                const uint32x4_t ok = vandq_u32(
                    vandq_u32(vcleq_f32(a0, lim), vcleq_f32(a1, lim)),
                    vandq_u32(vcleq_f32(a2, lim), vcleq_f32(a3, lim)));
                if (vminvq_u32(ok) != 0) {
                    const float32x4_t y0 = neon_cosh_f32_fast(a0);
                    const float32x4_t y1 = neon_cosh_f32_fast(a1);
                    const float32x4_t y2 = neon_cosh_f32_fast(a2);
                    const float32x4_t y3 = neon_cosh_f32_fast(a3);
                    vst1q_f32(d + i,      y0);
                    vst1q_f32(d + i + 4,  y1);
                    vst1q_f32(d + i + 8,  y2);
                    vst1q_f32(d + i + 12, y3);
                } else {
                    const uint32x4_t all_ovf = vandq_u32(
                        vandq_u32(vcgtq_f32(a0, ovf), vcgtq_f32(a1, ovf)),
                        vandq_u32(vcgtq_f32(a2, ovf), vcgtq_f32(a3, ovf)));
                    if (vminvq_u32(all_ovf) != 0) {
                        vst1q_f32(d + i,      pinf);
                        vst1q_f32(d + i + 4,  pinf);
                        vst1q_f32(d + i + 8,  pinf);
                        vst1q_f32(d + i + 12, pinf);
                    } else {
                        vst1q_f32(d + i,      tensorplay::tpsleef::cosh(x0));
                        vst1q_f32(d + i + 4,  tensorplay::tpsleef::cosh(x1));
                        vst1q_f32(d + i + 8,  tensorplay::tpsleef::cosh(x2));
                        vst1q_f32(d + i + 12, tensorplay::tpsleef::cosh(x3));
                    }
                }
            }
            break;
        }
        case VOp::Asinh: {
            const float32x4_t lim = vdupq_n_f32(1.0e18f);
            for (; i + 16 <= n; i += 16) {
                const float32x4_t x0 = vld1q_f32(s + i),     x1 = vld1q_f32(s + i + 4);
                const float32x4_t x2 = vld1q_f32(s + i + 8), x3 = vld1q_f32(s + i + 12);
                const uint32x4_t ok = vandq_u32(
                    vandq_u32(vcleq_f32(vabsq_f32(x0), lim), vcleq_f32(vabsq_f32(x1), lim)),
                    vandq_u32(vcleq_f32(vabsq_f32(x2), lim), vcleq_f32(vabsq_f32(x3), lim)));
                if (vminvq_u32(ok) != 0) {
                    const float32x4_t y0 = neon_asinh_f32_fast(x0);
                    const float32x4_t y1 = neon_asinh_f32_fast(x1);
                    const float32x4_t y2 = neon_asinh_f32_fast(x2);
                    const float32x4_t y3 = neon_asinh_f32_fast(x3);
                    vst1q_f32(d + i,      y0);
                    vst1q_f32(d + i + 4,  y1);
                    vst1q_f32(d + i + 8,  y2);
                    vst1q_f32(d + i + 12, y3);
                } else {
                    vst1q_f32(d + i,      tensorplay::tpsleef::asinh(x0));
                    vst1q_f32(d + i + 4,  tensorplay::tpsleef::asinh(x1));
                    vst1q_f32(d + i + 8,  tensorplay::tpsleef::asinh(x2));
                    vst1q_f32(d + i + 12, tensorplay::tpsleef::asinh(x3));
                }
            }
            break;
        }
        case VOp::Acosh: {
            const float32x4_t lo = vdupq_n_f32(1.0f);
            const float32x4_t hi = vdupq_n_f32(1.0e18f);
            for (; i + 16 <= n; i += 16) {
                const float32x4_t x0 = vld1q_f32(s + i),     x1 = vld1q_f32(s + i + 4);
                const float32x4_t x2 = vld1q_f32(s + i + 8), x3 = vld1q_f32(s + i + 12);
                const uint32x4_t ok = vandq_u32(
                    vandq_u32(vandq_u32(vcgeq_f32(x0, lo), vcleq_f32(x0, hi)),
                              vandq_u32(vcgeq_f32(x1, lo), vcleq_f32(x1, hi))),
                    vandq_u32(vandq_u32(vcgeq_f32(x2, lo), vcleq_f32(x2, hi)),
                              vandq_u32(vcgeq_f32(x3, lo), vcleq_f32(x3, hi))));
                if (vminvq_u32(ok) != 0) {
                    const float32x4_t y0 = neon_acosh_f32_fast(x0);
                    const float32x4_t y1 = neon_acosh_f32_fast(x1);
                    const float32x4_t y2 = neon_acosh_f32_fast(x2);
                    const float32x4_t y3 = neon_acosh_f32_fast(x3);
                    vst1q_f32(d + i,      y0);
                    vst1q_f32(d + i + 4,  y1);
                    vst1q_f32(d + i + 8,  y2);
                    vst1q_f32(d + i + 12, y3);
                } else {
                    vst1q_f32(d + i,      tensorplay::tpsleef::acosh(x0));
                    vst1q_f32(d + i + 4,  tensorplay::tpsleef::acosh(x1));
                    vst1q_f32(d + i + 8,  tensorplay::tpsleef::acosh(x2));
                    vst1q_f32(d + i + 12, tensorplay::tpsleef::acosh(x3));
                }
            }
            break;
        }
        case VOp::Atanh: {
            const float32x4_t lim = vdupq_n_f32(0.9999f);
            for (; i + 16 <= n; i += 16) {
                const float32x4_t x0 = vld1q_f32(s + i),     x1 = vld1q_f32(s + i + 4);
                const float32x4_t x2 = vld1q_f32(s + i + 8), x3 = vld1q_f32(s + i + 12);
                const uint32x4_t ok = vandq_u32(
                    vandq_u32(vcleq_f32(vabsq_f32(x0), lim), vcleq_f32(vabsq_f32(x1), lim)),
                    vandq_u32(vcleq_f32(vabsq_f32(x2), lim), vcleq_f32(vabsq_f32(x3), lim)));
                if (vminvq_u32(ok) != 0) {
                    const float32x4_t y0 = neon_atanh_f32_fast(x0);
                    const float32x4_t y1 = neon_atanh_f32_fast(x1);
                    const float32x4_t y2 = neon_atanh_f32_fast(x2);
                    const float32x4_t y3 = neon_atanh_f32_fast(x3);
                    vst1q_f32(d + i,      y0);
                    vst1q_f32(d + i + 4,  y1);
                    vst1q_f32(d + i + 8,  y2);
                    vst1q_f32(d + i + 12, y3);
                } else {
                    vst1q_f32(d + i,      tensorplay::tpsleef::atanh(x0));
                    vst1q_f32(d + i + 4,  tensorplay::tpsleef::atanh(x1));
                    vst1q_f32(d + i + 8,  tensorplay::tpsleef::atanh(x2));
                    vst1q_f32(d + i + 12, tensorplay::tpsleef::atanh(x3));
                }
            }
            break;
        }
        case VOp::Entr: {
            const float32x4_t lo = vdupq_n_f32(1.1754944e-38f);
            const float32x4_t hi = vdupq_n_f32(3.4028234e38f);
            for (; i + 16 <= n; i += 16) {
                const float32x4_t x0 = vld1q_f32(s + i),     x1 = vld1q_f32(s + i + 4);
                const float32x4_t x2 = vld1q_f32(s + i + 8), x3 = vld1q_f32(s + i + 12);
                const uint32x4_t ok = vandq_u32(
                    vandq_u32(vandq_u32(vcgeq_f32(x0, lo), vcleq_f32(x0, hi)),
                              vandq_u32(vcgeq_f32(x1, lo), vcleq_f32(x1, hi))),
                    vandq_u32(vandq_u32(vcgeq_f32(x2, lo), vcleq_f32(x2, hi)),
                              vandq_u32(vcgeq_f32(x3, lo), vcleq_f32(x3, hi))));
                if (vminvq_u32(ok) != 0) {
                    const float32x4_t y0 = vnegq_f32(vmulq_f32(x0, neon_log_f32_fast<NeonLogBase::E>(x0)));
                    const float32x4_t y1 = vnegq_f32(vmulq_f32(x1, neon_log_f32_fast<NeonLogBase::E>(x1)));
                    const float32x4_t y2 = vnegq_f32(vmulq_f32(x2, neon_log_f32_fast<NeonLogBase::E>(x2)));
                    const float32x4_t y3 = vnegq_f32(vmulq_f32(x3, neon_log_f32_fast<NeonLogBase::E>(x3)));
                    vst1q_f32(d + i,      y0);
                    vst1q_f32(d + i + 4,  y1);
                    vst1q_f32(d + i + 8,  y2);
                    vst1q_f32(d + i + 12, y3);
                } else {
                    vst1q_f32(d + i,      neon_eval_f32(VOp::Entr, prm, x0));
                    vst1q_f32(d + i + 4,  neon_eval_f32(VOp::Entr, prm, x1));
                    vst1q_f32(d + i + 8,  neon_eval_f32(VOp::Entr, prm, x2));
                    vst1q_f32(d + i + 12, neon_eval_f32(VOp::Entr, prm, x3));
                }
            }
            break;
        }
        case VOp::Logit: {
            const float32x4_t zero = vdupq_n_f32(0.0f);
            const float32x4_t half = vdupq_n_f32(0.5f);
            const float32x4_t one = vdupq_n_f32(1.0f);
            const float32x4_t lo = vdupq_n_f32(1.0e-37f);
            const float32x4_t hi = vdupq_n_f32(1.0f - 1.0e-6f);
            const float32x4_t qnan = vdupq_n_f32(std::numeric_limits<float>::quiet_NaN());
            const float eps = static_cast<float>(prm.p0);
            const bool clamp = prm.p0 >= 0.0;
            const float32x4_t veps = vdupq_n_f32(eps);
            const float32x4_t vhi = vdupq_n_f32(1.0f - eps);
            for (; i + 16 <= n; i += 16) {
                float32x4_t p0 = vld1q_f32(s + i),     p1 = vld1q_f32(s + i + 4);
                float32x4_t p2 = vld1q_f32(s + i + 8), p3 = vld1q_f32(s + i + 12);
                if (clamp) {
                    p0 = vminq_f32(vmaxq_f32(p0, veps), vhi);
                    p1 = vminq_f32(vmaxq_f32(p1, veps), vhi);
                    p2 = vminq_f32(vmaxq_f32(p2, veps), vhi);
                    p3 = vminq_f32(vmaxq_f32(p3, veps), vhi);
                }
                const uint32x4_t v0 = vandq_u32(vcgeq_f32(p0, lo), vcleq_f32(p0, hi));
                const uint32x4_t v1 = vandq_u32(vcgeq_f32(p1, lo), vcleq_f32(p1, hi));
                const uint32x4_t v2 = vandq_u32(vcgeq_f32(p2, lo), vcleq_f32(p2, hi));
                const uint32x4_t v3 = vandq_u32(vcgeq_f32(p3, lo), vcleq_f32(p3, hi));
                const uint32x4_t all_v = vandq_u32(vandq_u32(v0, v1), vandq_u32(v2, v3));
                if (vminvq_u32(all_v) != 0) {
                    const float32x4_t y0 = neon_log_f32_fast<NeonLogBase::E>(vmulq_f32(p0, neon_rcp_nr_f32(vsubq_f32(one, p0))));
                    const float32x4_t y1 = neon_log_f32_fast<NeonLogBase::E>(vmulq_f32(p1, neon_rcp_nr_f32(vsubq_f32(one, p1))));
                    const float32x4_t y2 = neon_log_f32_fast<NeonLogBase::E>(vmulq_f32(p2, neon_rcp_nr_f32(vsubq_f32(one, p2))));
                    const float32x4_t y3 = neon_log_f32_fast<NeonLogBase::E>(vmulq_f32(p3, neon_rcp_nr_f32(vsubq_f32(one, p3))));
                    vst1q_f32(d + i,      y0);
                    vst1q_f32(d + i + 4,  y1);
                    vst1q_f32(d + i + 8,  y2);
                    vst1q_f32(d + i + 12, y3);
                } else {
                    // Out-of-domain (p < 0 || p > 1 || NaN) always maps to NaN;
                    // only boundary lanes in [0, 1e-37) or (1 - 1e-6, 1] need SLEEF.
                    const uint32x4_t oob0 = vmvnq_u32(vandq_u32(vcgeq_f32(p0, zero), vcleq_f32(p0, one)));
                    const uint32x4_t oob1 = vmvnq_u32(vandq_u32(vcgeq_f32(p1, zero), vcleq_f32(p1, one)));
                    const uint32x4_t oob2 = vmvnq_u32(vandq_u32(vcgeq_f32(p2, zero), vcleq_f32(p2, one)));
                    const uint32x4_t oob3 = vmvnq_u32(vandq_u32(vcgeq_f32(p3, zero), vcleq_f32(p3, one)));
                    const uint32x4_t ok_mix = vandq_u32(
                        vandq_u32(vorrq_u32(v0, oob0), vorrq_u32(v1, oob1)),
                        vandq_u32(vorrq_u32(v2, oob2), vorrq_u32(v3, oob3)));
                    if (__builtin_expect(vminvq_u32(ok_mix) != 0, 1)) {
                        const uint32x4_t any_v = vorrq_u32(vorrq_u32(v0, v1), vorrq_u32(v2, v3));
                        if (vmaxvq_u32(any_v) == 0) {
                            vst1q_f32(d + i,      qnan);
                            vst1q_f32(d + i + 4,  qnan);
                            vst1q_f32(d + i + 8,  qnan);
                            vst1q_f32(d + i + 12, qnan);
                        } else {
                            const float32x4_t sp0 = vbslq_f32(v0, p0, half);
                            const float32x4_t sp1 = vbslq_f32(v1, p1, half);
                            const float32x4_t sp2 = vbslq_f32(v2, p2, half);
                            const float32x4_t sp3 = vbslq_f32(v3, p3, half);
                            const float32x4_t y0 = neon_log_f32_fast<NeonLogBase::E>(vmulq_f32(sp0, neon_rcp_nr_f32(vsubq_f32(one, sp0))));
                            const float32x4_t y1 = neon_log_f32_fast<NeonLogBase::E>(vmulq_f32(sp1, neon_rcp_nr_f32(vsubq_f32(one, sp1))));
                            const float32x4_t y2 = neon_log_f32_fast<NeonLogBase::E>(vmulq_f32(sp2, neon_rcp_nr_f32(vsubq_f32(one, sp2))));
                            const float32x4_t y3 = neon_log_f32_fast<NeonLogBase::E>(vmulq_f32(sp3, neon_rcp_nr_f32(vsubq_f32(one, sp3))));
                            vst1q_f32(d + i,      vbslq_f32(v0, y0, qnan));
                            vst1q_f32(d + i + 4,  vbslq_f32(v1, y1, qnan));
                            vst1q_f32(d + i + 8,  vbslq_f32(v2, y2, qnan));
                            vst1q_f32(d + i + 12, vbslq_f32(v3, y3, qnan));
                        }
                    } else {
                        vst1q_f32(d + i,      tensorplay::tpsleef::log(vdivq_f32(p0, vsubq_f32(one, p0))));
                        vst1q_f32(d + i + 4,  tensorplay::tpsleef::log(vdivq_f32(p1, vsubq_f32(one, p1))));
                        vst1q_f32(d + i + 8,  tensorplay::tpsleef::log(vdivq_f32(p2, vsubq_f32(one, p2))));
                        vst1q_f32(d + i + 12, tensorplay::tpsleef::log(vdivq_f32(p3, vsubq_f32(one, p3))));
                    }
                }
            }
            for (; i + 4 <= n; i += 4) {
                float32x4_t p0 = vld1q_f32(s + i);
                if (clamp) p0 = vminq_f32(vmaxq_f32(p0, veps), vhi);
                vst1q_f32(d + i, tensorplay::tpsleef::log(vdivq_f32(p0, vsubq_f32(one, p0))));
            }
            for (; i < n; ++i) d[i] = scalar_apply(op, prm, s[i]);
            return;
        }
        case VOp::Sigmoid: {
            const float32x4_t o = vdupq_n_f32(1.0f);
            const float32x4_t lim = vdupq_n_f32(87.0f);
            for (; i + 16 <= n; i += 16) {
                const float32x4_t x0 = vld1q_f32(s + i),     x1 = vld1q_f32(s + i + 4);
                const float32x4_t x2 = vld1q_f32(s + i + 8), x3 = vld1q_f32(s + i + 12);
                const uint32x4_t ok = vandq_u32(
                    vandq_u32(vcleq_f32(vabsq_f32(x0), lim), vcleq_f32(vabsq_f32(x1), lim)),
                    vandq_u32(vcleq_f32(vabsq_f32(x2), lim), vcleq_f32(vabsq_f32(x3), lim)));
                if (vminvq_u32(ok) != 0) {
                    const float32x4_t y0 = neon_rcp_nr_f32(vaddq_f32(o, neon_exp_f32_fast(vnegq_f32(x0))));
                    const float32x4_t y1 = neon_rcp_nr_f32(vaddq_f32(o, neon_exp_f32_fast(vnegq_f32(x1))));
                    const float32x4_t y2 = neon_rcp_nr_f32(vaddq_f32(o, neon_exp_f32_fast(vnegq_f32(x2))));
                    const float32x4_t y3 = neon_rcp_nr_f32(vaddq_f32(o, neon_exp_f32_fast(vnegq_f32(x3))));
                    vst1q_f32(d + i,      y0);
                    vst1q_f32(d + i + 4,  y1);
                    vst1q_f32(d + i + 8,  y2);
                    vst1q_f32(d + i + 12, y3);
                } else {
                    vst1q_f32(d + i,      vdivq_f32(o, vaddq_f32(o, tensorplay::tpsleef::exp(vnegq_f32(x0)))));
                    vst1q_f32(d + i + 4,  vdivq_f32(o, vaddq_f32(o, tensorplay::tpsleef::exp(vnegq_f32(x1)))));
                    vst1q_f32(d + i + 8,  vdivq_f32(o, vaddq_f32(o, tensorplay::tpsleef::exp(vnegq_f32(x2)))));
                    vst1q_f32(d + i + 12, vdivq_f32(o, vaddq_f32(o, tensorplay::tpsleef::exp(vnegq_f32(x3)))));
                }
            }
            break;
        }
        case VOp::LogSigmoid: {
            const float32x4_t zero = vdupq_n_f32(0.0f);
            const float32x4_t lim = vdupq_n_f32(87.0f);
            for (; i + 16 <= n; i += 16) {
                const float32x4_t x0 = vld1q_f32(s + i),     x1 = vld1q_f32(s + i + 4);
                const float32x4_t x2 = vld1q_f32(s + i + 8), x3 = vld1q_f32(s + i + 12);
                const float32x4_t a0 = vabsq_f32(x0), a1 = vabsq_f32(x1);
                const float32x4_t a2 = vabsq_f32(x2), a3 = vabsq_f32(x3);
                const uint32x4_t ok = vandq_u32(
                    vandq_u32(vcleq_f32(a0, lim), vcleq_f32(a1, lim)),
                    vandq_u32(vcleq_f32(a2, lim), vcleq_f32(a3, lim)));
                if (vminvq_u32(ok) != 0) {
                    const float32x4_t y0 = vsubq_f32(vminq_f32(zero, x0), neon_log1p_f32_fast(neon_exp_f32_fast(vnegq_f32(a0))));
                    const float32x4_t y1 = vsubq_f32(vminq_f32(zero, x1), neon_log1p_f32_fast(neon_exp_f32_fast(vnegq_f32(a1))));
                    const float32x4_t y2 = vsubq_f32(vminq_f32(zero, x2), neon_log1p_f32_fast(neon_exp_f32_fast(vnegq_f32(a2))));
                    const float32x4_t y3 = vsubq_f32(vminq_f32(zero, x3), neon_log1p_f32_fast(neon_exp_f32_fast(vnegq_f32(a3))));
                    vst1q_f32(d + i,      y0);
                    vst1q_f32(d + i + 4,  y1);
                    vst1q_f32(d + i + 8,  y2);
                    vst1q_f32(d + i + 12, y3);
                } else {
                    vst1q_f32(d + i,      vsubq_f32(vminq_f32(zero, x0), tensorplay::tpsleef::log1p(neon_exp_f32_full(vnegq_f32(a0)))));
                    vst1q_f32(d + i + 4,  vsubq_f32(vminq_f32(zero, x1), tensorplay::tpsleef::log1p(neon_exp_f32_full(vnegq_f32(a1)))));
                    vst1q_f32(d + i + 8,  vsubq_f32(vminq_f32(zero, x2), tensorplay::tpsleef::log1p(neon_exp_f32_full(vnegq_f32(a2)))));
                    vst1q_f32(d + i + 12, vsubq_f32(vminq_f32(zero, x3), tensorplay::tpsleef::log1p(neon_exp_f32_full(vnegq_f32(a3)))));
                }
            }
            break;
        }
        case VOp::Silu: {
            const float32x4_t o = vdupq_n_f32(1.0f);
            const float32x4_t lim = vdupq_n_f32(87.0f);
            for (; i + 16 <= n; i += 16) {
                const float32x4_t x0 = vld1q_f32(s + i),     x1 = vld1q_f32(s + i + 4);
                const float32x4_t x2 = vld1q_f32(s + i + 8), x3 = vld1q_f32(s + i + 12);
                const uint32x4_t ok = vandq_u32(
                    vandq_u32(vcleq_f32(vabsq_f32(x0), lim), vcleq_f32(vabsq_f32(x1), lim)),
                    vandq_u32(vcleq_f32(vabsq_f32(x2), lim), vcleq_f32(vabsq_f32(x3), lim)));
                if (vminvq_u32(ok) != 0) {
                    const float32x4_t y0 = vmulq_f32(x0, neon_rcp_nr_f32(vaddq_f32(o, neon_exp_f32_fast(vnegq_f32(x0)))));
                    const float32x4_t y1 = vmulq_f32(x1, neon_rcp_nr_f32(vaddq_f32(o, neon_exp_f32_fast(vnegq_f32(x1)))));
                    const float32x4_t y2 = vmulq_f32(x2, neon_rcp_nr_f32(vaddq_f32(o, neon_exp_f32_fast(vnegq_f32(x2)))));
                    const float32x4_t y3 = vmulq_f32(x3, neon_rcp_nr_f32(vaddq_f32(o, neon_exp_f32_fast(vnegq_f32(x3)))));
                    vst1q_f32(d + i,      y0);
                    vst1q_f32(d + i + 4,  y1);
                    vst1q_f32(d + i + 8,  y2);
                    vst1q_f32(d + i + 12, y3);
                } else {
                    vst1q_f32(d + i,      vdivq_f32(x0, vaddq_f32(o, tensorplay::tpsleef::exp(vnegq_f32(x0)))));
                    vst1q_f32(d + i + 4,  vdivq_f32(x1, vaddq_f32(o, tensorplay::tpsleef::exp(vnegq_f32(x1)))));
                    vst1q_f32(d + i + 8,  vdivq_f32(x2, vaddq_f32(o, tensorplay::tpsleef::exp(vnegq_f32(x2)))));
                    vst1q_f32(d + i + 12, vdivq_f32(x3, vaddq_f32(o, tensorplay::tpsleef::exp(vnegq_f32(x3)))));
                }
            }
            break;
        }
        case VOp::GeluNone: {
            const bool disjoint = (d + n <= s) || (s + n <= d);
            if (disjoint) neon_gelu_none_chunk_restrict(s, d, n);
            else neon_gelu_none_chunk_alias(s, d, n);
            return;
        }
        case VOp::GeluTanh:
            TP_NEON_LOOP_4X(neon_gelu_tanh_f32(x));
            break;
        case VOp::Selu:
            TP_NEON_LOOP_4X(neon_selu_f32(x));
            break;
        case VOp::Elu: {
            const float negi_f = static_cast<float>(prm.p2);
            const float32x4_t negc = vdupq_n_f32(static_cast<float>(prm.p0));
            const float32x4_t posc = vdupq_n_f32(static_cast<float>(prm.p1));
            const float32x4_t negi = vdupq_n_f32(negi_f);
            if (negi_f > 0.0f && std::isfinite(negi_f)) {
                TP_NEON_LOOP_4X(neon_elu_posnegipt_f32(x, negc, posc, negi));
            }
            break;
        }
        case VOp::Softplus: {
            const float beta_f = static_cast<float>(prm.p0);
            const float eff_thr_f = std::min(static_cast<float>(prm.p1), 85.0f);
            if (beta_f > 0.0f && std::isfinite(beta_f) && std::isfinite(eff_thr_f)) {
                const float32x4_t beta = vdupq_n_f32(beta_f);
                const float32x4_t inv_beta = vdupq_n_f32(static_cast<float>(1.0 / prm.p0));
                const float32x4_t eff_thr = vdupq_n_f32(eff_thr_f);
                const float32x4_t lo = vdupq_n_f32(-87.0f);
                for (; i + 16 <= n; i += 16) {
                    const float32x4_t x0 = vld1q_f32(s + i),     x1 = vld1q_f32(s + i + 4);
                    const float32x4_t x2 = vld1q_f32(s + i + 8), x3 = vld1q_f32(s + i + 12);
                    const float32x4_t bx0 = vmulq_f32(x0, beta), bx1 = vmulq_f32(x1, beta);
                    const float32x4_t bx2 = vmulq_f32(x2, beta), bx3 = vmulq_f32(x3, beta);
                    const uint32x4_t ok = vandq_u32(
                        vandq_u32(vcgeq_f32(bx0, lo), vcgeq_f32(bx1, lo)),
                        vandq_u32(vcgeq_f32(bx2, lo), vcgeq_f32(bx3, lo)));
                    if (vminvq_u32(ok) != 0) {
                        const uint32x4_t a0 = vcgtq_f32(bx0, eff_thr), a1 = vcgtq_f32(bx1, eff_thr);
                        const uint32x4_t a2 = vcgtq_f32(bx2, eff_thr), a3 = vcgtq_f32(bx3, eff_thr);
                        const float32x4_t s0 = vbslq_f32(a0, eff_thr, bx0);
                        const float32x4_t s1 = vbslq_f32(a1, eff_thr, bx1);
                        const float32x4_t s2 = vbslq_f32(a2, eff_thr, bx2);
                        const float32x4_t s3 = vbslq_f32(a3, eff_thr, bx3);
                        const float32x4_t y0 = vbslq_f32(a0, x0, vmulq_f32(neon_log1p_f32_fast(neon_exp_f32_fast(s0)), inv_beta));
                        const float32x4_t y1 = vbslq_f32(a1, x1, vmulq_f32(neon_log1p_f32_fast(neon_exp_f32_fast(s1)), inv_beta));
                        const float32x4_t y2 = vbslq_f32(a2, x2, vmulq_f32(neon_log1p_f32_fast(neon_exp_f32_fast(s2)), inv_beta));
                        const float32x4_t y3 = vbslq_f32(a3, x3, vmulq_f32(neon_log1p_f32_fast(neon_exp_f32_fast(s3)), inv_beta));
                        vst1q_f32(d + i,      y0);
                        vst1q_f32(d + i + 4,  y1);
                        vst1q_f32(d + i + 8,  y2);
                        vst1q_f32(d + i + 12, y3);
                    } else {
                        vst1q_f32(d + i,      neon_eval_f32(VOp::Softplus, prm, x0));
                        vst1q_f32(d + i + 4,  neon_eval_f32(VOp::Softplus, prm, x1));
                        vst1q_f32(d + i + 8,  neon_eval_f32(VOp::Softplus, prm, x2));
                        vst1q_f32(d + i + 12, neon_eval_f32(VOp::Softplus, prm, x3));
                    }
                }
            }
            break;
        }
        case VOp::Mish: {
            const float32x4_t lo = vdupq_n_f32(-87.0f);
            const float32x4_t hi = vdupq_n_f32(20.0f);
            for (; i + 16 <= n; i += 16) {
                const float32x4_t x0 = vld1q_f32(s + i),     x1 = vld1q_f32(s + i + 4);
                const float32x4_t x2 = vld1q_f32(s + i + 8), x3 = vld1q_f32(s + i + 12);
                const uint32x4_t ok = vandq_u32(
                    vandq_u32(vandq_u32(vcgeq_f32(x0, lo), vcleq_f32(x0, hi)),
                              vandq_u32(vcgeq_f32(x1, lo), vcleq_f32(x1, hi))),
                    vandq_u32(vandq_u32(vcgeq_f32(x2, lo), vcleq_f32(x2, hi)),
                              vandq_u32(vcgeq_f32(x3, lo), vcleq_f32(x3, hi))));
                if (vminvq_u32(ok) != 0) {
                    const float32x4_t y0 = vmulq_f32(x0, neon_tanh_f32_rat(neon_log1p_f32_fast(neon_exp_f32_fast(x0))));
                    const float32x4_t y1 = vmulq_f32(x1, neon_tanh_f32_rat(neon_log1p_f32_fast(neon_exp_f32_fast(x1))));
                    const float32x4_t y2 = vmulq_f32(x2, neon_tanh_f32_rat(neon_log1p_f32_fast(neon_exp_f32_fast(x2))));
                    const float32x4_t y3 = vmulq_f32(x3, neon_tanh_f32_rat(neon_log1p_f32_fast(neon_exp_f32_fast(x3))));
                    vst1q_f32(d + i,      y0);
                    vst1q_f32(d + i + 4,  y1);
                    vst1q_f32(d + i + 8,  y2);
                    vst1q_f32(d + i + 12, y3);
                } else {
                    vst1q_f32(d + i,      neon_eval_f32(VOp::Mish, prm, x0));
                    vst1q_f32(d + i + 4,  neon_eval_f32(VOp::Mish, prm, x1));
                    vst1q_f32(d + i + 8,  neon_eval_f32(VOp::Mish, prm, x2));
                    vst1q_f32(d + i + 12, neon_eval_f32(VOp::Mish, prm, x3));
                }
            }
            break;
        }
        default: break;
    }
#undef TP_NEON_LOOP_8X
#undef TP_NEON_LOOP_4X
#undef TP_NEON_LOOP_4X_ALIAS
#undef TP_NEON_LOOP_4X_RESTRICT

    for (; i + 4 <= n; i += 4) {
        vst1q_f32(d + i, neon_eval_f32(op, prm, vld1q_f32(s + i)));
    }
    for (; i < n; ++i) d[i] = scalar_apply(op, prm, s[i]);
}

inline float64x2_t neon_eval_f64(VOp op, VParams prm, float64x2_t x) {
    const float64x2_t zero = vdupq_n_f64(0.0);
    const float64x2_t one = vdupq_n_f64(1.0);
    switch (op) {
        case VOp::Abs: return vabsq_f64(x);
        case VOp::Neg: return vnegq_f64(x);
        case VOp::Sign: {
            const float64x2_t neg_one = vdupq_n_f64(-1.0);
            return vbslq_f64(vcgtq_f64(x, zero), one,
                             vbslq_f64(vcltq_f64(x, zero), neg_one, zero));
        }
        case VOp::Square: return vmulq_f64(x, x);
        case VOp::Reciprocal: return vdivq_f64(one, x);
        case VOp::Sqrt: return vsqrtq_f64(x);
        case VOp::Rsqrt: return vdivq_f64(one, vsqrtq_f64(x));
        case VOp::Floor: return vrndmq_f64(x);
        case VOp::Ceil: return vrndpq_f64(x);
        case VOp::Trunc: return vrndq_f64(x);
        case VOp::Round: return vrndnq_f64(x);
        case VOp::Frac: return vsubq_f64(x, vrndq_f64(x));
        case VOp::Relu: return vmaxq_f64(zero, x);
        case VOp::Exp: return tensorplay::tpsleef::exp(x);
        case VOp::Exp2: return tensorplay::tpsleef::exp2(x);
        case VOp::Expm1: return tensorplay::tpsleef::expm1(x);
        case VOp::Log: return tensorplay::tpsleef::log(x);
        case VOp::Log2: return tensorplay::tpsleef::log2(x);
        case VOp::Log10: return tensorplay::tpsleef::log10(x);
        case VOp::Log1p: return tensorplay::tpsleef::log1p(x);
        case VOp::Sin: return tensorplay::tpsleef::sin(x);
        case VOp::Cos: return tensorplay::tpsleef::cos(x);
        case VOp::Tan: return tensorplay::tpsleef::tan(x);
        case VOp::Asin: return tensorplay::tpsleef::asin(x);
        case VOp::Acos: return tensorplay::tpsleef::acos(x);
        case VOp::Atan: return tensorplay::tpsleef::atan(x);
        case VOp::Sinh: return tensorplay::tpsleef::sinh(x);
        case VOp::Cosh: return tensorplay::tpsleef::cosh(x);
        case VOp::Tanh: return tensorplay::tpsleef::tanh(x);
        case VOp::Asinh: return tensorplay::tpsleef::asinh(x);
        case VOp::Acosh: return tensorplay::tpsleef::acosh(x);
        case VOp::Atanh: return tensorplay::tpsleef::atanh(x);
        case VOp::Erf: return tensorplay::tpsleef::erf(x);
        case VOp::Erfc: return tensorplay::tpsleef::erfc(x);
        case VOp::Sigmoid: return vdivq_f64(one, vaddq_f64(one, tensorplay::tpsleef::exp(vnegq_f64(x))));
        case VOp::Silu: return vdivq_f64(x, vaddq_f64(one, tensorplay::tpsleef::exp(vnegq_f64(x))));
        case VOp::GeluNone: {
            const float64x2_t half = vdupq_n_f64(0.5);
            const float64x2_t alpha = vdupq_n_f64(0.70710678118654752440);
            return vmulq_f64(vmulq_f64(half, x),
                             vaddq_f64(one, tensorplay::tpsleef::erf(vmulq_f64(x, alpha))));
        }
        case VOp::GeluTanh: {
            const float64x2_t half = vdupq_n_f64(0.5);
            const float64x2_t beta = vdupq_n_f64(0.79788456080286535588);
            const float64x2_t kappa = vdupq_n_f64(0.044715);
            const float64x2_t x2 = vmulq_f64(x, x);
            const float64x2_t inner = vmulq_f64(beta, vfmaq_f64(x, vmulq_f64(kappa, x2), x));
            return vmulq_f64(vmulq_f64(half, x), vaddq_f64(one, tensorplay::tpsleef::tanh(inner)));
        }
        case VOp::LeakyRelu: {
            const float64x2_t sl = vdupq_n_f64(prm.p0);
            return vbslq_f64(vcltq_f64(x, zero), vmulq_f64(x, sl), x);
        }
        case VOp::Threshold: {
            const float64x2_t thr = vdupq_n_f64(prm.p0);
            const float64x2_t val = vdupq_n_f64(prm.p1);
            return vbslq_f64(vcleq_f64(x, thr), val, x);
        }
        case VOp::Hardshrink: {
            const float64x2_t lo = vdupq_n_f64(-prm.p0);
            const float64x2_t hi = vdupq_n_f64(prm.p0);
            return vbslq_f64(vandq_u64(vcgeq_f64(x, lo), vcleq_f64(x, hi)), zero, x);
        }
        case VOp::Softshrink: {
            const float64x2_t lam = vdupq_n_f64(prm.p0);
            const float64x2_t nlam = vdupq_n_f64(-prm.p0);
            return vbslq_f64(vcgtq_f64(x, lam), vsubq_f64(x, lam),
                             vbslq_f64(vcltq_f64(x, nlam), vaddq_f64(x, lam), vmulq_f64(x, zero)));
        }
        case VOp::Hardtanh: return vminq_f64(vdupq_n_f64(prm.p1), vmaxq_f64(vdupq_n_f64(prm.p0), x));
        case VOp::Relu6: return vminq_f64(vdupq_n_f64(6.0), vmaxq_f64(zero, x));
        case VOp::Hardswish: {
            const float64x2_t cl = vminq_f64(vdupq_n_f64(6.0), vmaxq_f64(zero, vaddq_f64(x, vdupq_n_f64(3.0))));
            return vdivq_f64(vmulq_f64(x, cl), vdupq_n_f64(6.0));
        }
        case VOp::Hardsigmoid: {
            return vdivq_f64(vminq_f64(vdupq_n_f64(6.0), vmaxq_f64(zero, vaddq_f64(x, vdupq_n_f64(3.0)))),
                             vdupq_n_f64(6.0));
        }
        default: return x;
    }
}

void f64_chunk_neon(VOp op, VParams prm, const double* src, double* dst, int64_t b, int64_t e) {
    if (op == VOp::Lgamma || op == VOp::Sinc || op == VOp::Entr ||
        op == VOp::Mish || op == VOp::Selu || op == VOp::Elu || op == VOp::Softplus) {
        for (int64_t i = b; i < e; ++i) dst[i] = scalar_apply(op, prm, src[i]);
        return;
    }
    const double* s = src + b;
    double* d = dst + b;
    const int64_t n = e - b;
    int64_t i = 0;
    for (; i + 2 <= n; i += 2) {
        vst1q_f64(d + i, neon_eval_f64(op, prm, vld1q_f64(s + i)));
    }
    for (; i < n; ++i) d[i] = scalar_apply(op, prm, s[i]);
}

void half_chunk_neon(VOp op, VParams prm, const uint16_t* src, uint16_t* dst, int64_t b, int64_t e) {
    constexpr int64_t kTile = 256;
    alignas(16) float buf_in[kTile];
    alignas(16) float buf_out[kTile];
    for (int64_t off = b; off < e; off += kTile) {
        const int64_t len = std::min<int64_t>(kTile, e - off);
        int64_t j = 0;
        for (; j + 8 <= len; j += 8) {
            const uint16x8_t raw = vld1q_u16(src + off + j);
            vst1q_f32(buf_in + j,     vcvt_f32_f16(vreinterpret_f16_u16(vget_low_u16(raw))));
            vst1q_f32(buf_in + j + 4, vcvt_f32_f16(vreinterpret_f16_u16(vget_high_u16(raw))));
        }
        for (; j < len; ++j) buf_in[j] = static_cast<float>(reinterpret_cast<const Half*>(src)[off + j]);
        if (is_simple_f32_op(op)) {
            f32_simple_chunk_neon_restrict(op, prm, buf_in, buf_out, len);
        } else {
            f32_chunk_neon(op, prm, buf_in, buf_out, 0, len);
        }
        j = 0;
        for (; j + 8 <= len; j += 8) {
            const uint16x4_t lo = vreinterpret_u16_f16(vcvt_f16_f32(vld1q_f32(buf_out + j)));
            const uint16x4_t hi = vreinterpret_u16_f16(vcvt_f16_f32(vld1q_f32(buf_out + j + 4)));
            vst1q_u16(dst + off + j, vcombine_u16(lo, hi));
        }
        for (; j < len; ++j) reinterpret_cast<Half*>(dst)[off + j] = static_cast<Half>(buf_out[j]);
    }
}

void bf16_chunk_neon(VOp op, VParams prm, const uint16_t* src, uint16_t* dst, int64_t b, int64_t e) {
    constexpr int64_t kTile = 256;
    alignas(16) float buf_in[kTile];
    alignas(16) float buf_out[kTile];
    const uint32x4_t bias = vdupq_n_u32(0x7FFFu);
    const uint32x4_t one = vdupq_n_u32(1u);
    for (int64_t off = b; off < e; off += kTile) {
        const int64_t len = std::min<int64_t>(kTile, e - off);
        int64_t j = 0;
        for (; j + 8 <= len; j += 8) {
            const uint16x8_t raw = vld1q_u16(src + off + j);
            vst1q_f32(buf_in + j,     vreinterpretq_f32_u32(vshlq_n_u32(vmovl_u16(vget_low_u16(raw)), 16)));
            vst1q_f32(buf_in + j + 4, vreinterpretq_f32_u32(vshlq_n_u32(vmovl_u16(vget_high_u16(raw)), 16)));
        }
        for (; j < len; ++j) buf_in[j] = static_cast<float>(reinterpret_cast<const BFloat16*>(src)[off + j]);
        if (is_simple_f32_op(op)) {
            f32_simple_chunk_neon_restrict(op, prm, buf_in, buf_out, len);
        } else {
            f32_chunk_neon(op, prm, buf_in, buf_out, 0, len);
        }
        j = 0;
        for (; j + 8 <= len; j += 8) {
            const uint32x4_t u0 = vreinterpretq_u32_f32(vld1q_f32(buf_out + j));
            const uint32x4_t u1 = vreinterpretq_u32_f32(vld1q_f32(buf_out + j + 4));
            const uint32x4_t r0 = vaddq_u32(u0, vaddq_u32(bias, vandq_u32(vshrq_n_u32(u0, 16), one)));
            const uint32x4_t r1 = vaddq_u32(u1, vaddq_u32(bias, vandq_u32(vshrq_n_u32(u1, 16), one)));
            vst1q_u16(dst + off + j, vcombine_u16(vshrn_n_u32(r0, 16), vshrn_n_u32(r1, 16)));
        }
        for (; j < len; ++j) reinterpret_cast<BFloat16*>(dst)[off + j] = static_cast<BFloat16>(buf_out[j]);
    }
}

} // namespace
#endif // TP_VECUNARY_NEON

#ifdef USE_MKL
// Keep the 4 KiB aliased-VML scratch buffer out of run_f32's stack frame so
// non-MKL ops pay zero stack probe / canary overhead.
#if defined(__GNUC__) || defined(__clang__)
__attribute__((noinline))
#endif
static void run_f32_mkl_vml(Vml32Entry fn, const float* src, float* dst, int64_t b, int64_t e) {
    const int prev_mkl_threads = MKL_Set_Num_Threads_Local(1);
    if (src == dst && fn == vmsCosh) {
        // Intel MKL vmsCosh takes a slower aliased path when src == dst;
        // staging through a tiny L1-resident scratch buffer keeps the fast
        // non-aliased kernel without penalizing non-aliased-safe VML ops.
        constexpr int64_t kTile = 1024;
        alignas(64) float tmp[kTile];
        for (int64_t i = b; i < e; i += kTile) {
            const int64_t m = (e - i) < kTile ? (e - i) : kTile;
            fn(static_cast<int>(m), src + i, tmp, kVmlMode);
            std::memcpy(dst + i, tmp, static_cast<size_t>(m) * sizeof(float));
        }
    } else {
        constexpr int64_t kSpan = int64_t(1) << 24;
        for (int64_t i = b; i < e; i += kSpan) {
            const int64_t m = (e - i) < kSpan ? (e - i) : kSpan;
            fn(static_cast<int>(m), src + i, dst + i, kVmlMode);
        }
    }
    MKL_Set_Num_Threads_Local(prev_mkl_threads);
}

#if defined(__GNUC__) || defined(__clang__)
__attribute__((noinline))
#endif
static void run_f64_mkl_vml(Vml64Entry fn, const double* src, double* dst, int64_t b, int64_t e) {
    const int prev_mkl_threads = MKL_Set_Num_Threads_Local(1);
    constexpr int64_t kSpan = int64_t(1) << 24;
    for (int64_t i = b; i < e; i += kSpan) {
        const int64_t m = (e - i) < kSpan ? (e - i) : kSpan;
        fn(static_cast<int>(m), src + i, dst + i, kVmlMode);
    }
    MKL_Set_Num_Threads_Local(prev_mkl_threads);
}
#endif

void run_f32(VOp op, VParams prm, const float* src, float* dst, int64_t b, int64_t e) {
    const int64_t n = e - b;
    if (n <= 0) return;
    if (is_simple_f32_op(op)) {
        const float* s = src + b;
        float* d = dst + b;
        const uintptr_t s0 = reinterpret_cast<uintptr_t>(s);
        const uintptr_t d0 = reinterpret_cast<uintptr_t>(d);
        const bool disjoint = ((d0 >= s0) ? (d0 - s0) : (s0 - d0)) >=
                              static_cast<uintptr_t>(n) * sizeof(float);
#ifdef TP_VECUNARY_SLEEF
#if defined(CPU_CAPABILITY_AVX512)
        if (disjoint) f32_simple_chunk_avx512_restrict(op, prm, s, d, n);
        else f32_simple_chunk_avx512_alias(op, prm, s, d, n);
        return;
#endif
        if (avx512_available()) {
            if (disjoint) f32_simple_chunk_avx512_restrict(op, prm, s, d, n);
            else f32_simple_chunk_avx512_alias(op, prm, s, d, n);
            return;
        }
        if (avx2_available()) {
            if (disjoint) f32_simple_chunk_avx2_restrict(op, prm, s, d, n);
            else f32_simple_chunk_avx2_alias(op, prm, s, d, n);
            return;
        }
#elif defined(TP_VECUNARY_NEON)
        if (disjoint) f32_simple_chunk_neon_restrict(op, prm, s, d, n);
        else f32_simple_chunk_neon_alias(op, prm, s, d, n);
        return;
#endif
        for (int64_t i = 0; i < n; ++i) d[i] = scalar_apply_simple_f32(op, prm, s[i]);
        return;
    }
    if (composed_f32(op, prm, src, dst, b, e)) return;
    if (op == VOp::I0e || op == VOp::I0 || op == VOp::I1e || op == VOp::I1) {
        bessel_i_block_f32(op, src, dst, b, e);
        return;
    }
#ifdef USE_MKL
    if (Vml32Entry fn = vml32_entry(op)) {
        run_f32_mkl_vml(fn, src, dst, b, e);
        return;
    }
#endif
    if (op != VOp::ErfInv && vml_only_op(op)) {
        for (int64_t i = b; i < e; ++i) dst[i] = scalar_apply(op, prm, src[i]);
        return;
    }
#ifdef TP_VECUNARY_SLEEF
#if defined(CPU_CAPABILITY_AVX512)
    // Tier-compiled copy: the ISA is guaranteed by the tier's -m flags, so
    // the runtime CPUID branch disappears entirely.
    f32_chunk_avx512(op, prm, src, dst, b, e);
    return;
#endif
    if (avx512_available()) {
        f32_chunk_avx512(op, prm, src, dst, b, e);
        return;
    }
    if (avx2_available()) {
        f32_chunk_avx2(op, prm, src, dst, b, e);
        return;
    }
#elif defined(TP_VECUNARY_NEON)
    f32_chunk_neon(op, prm, src, dst, b, e);
    return;
#endif
    for (int64_t i = b; i < e; ++i) dst[i] = scalar_apply(op, prm, src[i]);
}


void run_f64(VOp op, VParams prm, const double* src, double* dst, int64_t b, int64_t e) {
    if (composed_f64(op, prm, src, dst, b, e)) return;
    if (op == VOp::I0e || op == VOp::I0 || op == VOp::I1e || op == VOp::I1) {
        bessel_i_block_f64(op, src, dst, b, e);
        return;
    }
#ifdef USE_MKL
    if (Vml64Entry fn = vml64_entry(op)) {
        run_f64_mkl_vml(fn, src, dst, b, e);
        return;
    }
#endif
    if (vml_only_op(op)) {
        for (int64_t i = b; i < e; ++i) dst[i] = scalar_apply(op, prm, src[i]);
        return;
    }
#ifdef TP_VECUNARY_SLEEF
#if defined(CPU_CAPABILITY_AVX512)
    // Tier-compiled copy (see run_f32).  The f64_avx2_only ops have no
    // 512-bit double kernel and run on the AVX2 one.
    if (!f64_avx2_only(op)) {
        f64_chunk_avx512(op, prm, src, dst, b, e);
        return;
    }
    f64_chunk_avx2(op, prm, src, dst, b, e);
    return;
#endif
    // Elu/Softplus/LeakyRelu/Hardswish/Hardsigmoid have AVX2 double
    // kernels only; everything else goes 512-bit.
    if (avx512_available() && !f64_avx2_only(op)) {
        f64_chunk_avx512(op, prm, src, dst, b, e);
        return;
    }
    if (avx2_available()) {
        f64_chunk_avx2(op, prm, src, dst, b, e);
        return;
    }
#elif defined(TP_VECUNARY_NEON)
    f64_chunk_neon(op, prm, src, dst, b, e);
    return;
#endif
    for (int64_t i = b; i < e; ++i) dst[i] = scalar_apply(op, prm, src[i]);
}
// fp16 path: widen to f32 (FMA/F16C), run the f32 kernels, narrow back with
// round-to-nearest-even — same semantics as tensorplay::Half(float).
// Scalar fallback goes through the Half type itself.
void run_f16(VOp op, VParams prm, const uint16_t* src, uint16_t* dst, int64_t b, int64_t e) {
    if (vml_only_op(op)) {
        const Half* hs = reinterpret_cast<const Half*>(src);
        Half* hd = reinterpret_cast<Half*>(dst);
        for (int64_t i = b; i < e; ++i)
            hd[i] = static_cast<Half>(scalar_apply(op, prm, static_cast<float>(hs[i])));
        return;
    }
#ifdef TP_VECUNARY_SLEEF
    if (avx2_available() && f16c_available()) {
        half_chunk_avx2(op, prm, src, dst, b, e);
        return;
    }
#elif defined(TP_VECUNARY_NEON)
    half_chunk_neon(op, prm, src, dst, b, e);
    return;
#endif
    const Half* hs = reinterpret_cast<const Half*>(src);
    Half* hd = reinterpret_cast<Half*>(dst);
    for (int64_t i = b; i < e; ++i) {
        hd[i] = static_cast<Half>(scalar_apply(op, prm, static_cast<float>(hs[i])));
    }
}

// bf16 path: widen by bit shift, compute, narrow with round-to-nearest-even
// (matches tensorplay::BFloat16(float)). Scalar fallback via BFloat16 type.
void run_bf16(VOp op, VParams prm, const uint16_t* src, uint16_t* dst, int64_t b, int64_t e) {
    if (vml_only_op(op)) {
        const BFloat16* bs = reinterpret_cast<const BFloat16*>(src);
        BFloat16* bd = reinterpret_cast<BFloat16*>(dst);
        for (int64_t i = b; i < e; ++i)
            bd[i] = static_cast<BFloat16>(scalar_apply(op, prm, static_cast<float>(bs[i])));
        return;
    }
#ifdef TP_VECUNARY_SLEEF
    if (avx2_available()) {
        bf16_chunk_avx2(op, prm, src, dst, b, e);
        return;
    }
#elif defined(TP_VECUNARY_NEON)
    bf16_chunk_neon(op, prm, src, dst, b, e);
    return;
#endif
    const BFloat16* bs = reinterpret_cast<const BFloat16*>(src);
    BFloat16* bd = reinterpret_cast<BFloat16*>(dst);
    for (int64_t i = b; i < e; ++i) {
        bd[i] = static_cast<BFloat16>(scalar_apply(op, prm, static_cast<float>(bs[i])));
    }
}


} // namespace vecunary
} // namespace cpu
} // namespace tensorplay
