#pragma once

// Compact AVX2+FMA inline math primitives shared by VecUnaryImpl.cpp and
// pointwise activation backward sweeps.

#include "cpu/VecUnary.h"
#include "cpu/vec/SleefShims.h"

namespace tensorplay {
namespace cpu {
namespace vecunary {

#ifdef TP_VECUNARY_SLEEF

__attribute__((target("avx2,fma"), always_inline))
inline __m256 v_exp_f32(__m256 x) {
    // Inputs past the underflow bound have no representable result, and
    // letting them through would drive the polynomial to -inf where the
    // answer is +0.  The floor also catches -inf; the operand order keeps
    // NaN on the second position so it passes through unchanged.
    x = _mm256_max_ps(_mm256_set1_ps(-103.97208404541015625f), x);
    const __m256 log2e = _mm256_set1_ps(1.44269504088896341f);
    const __m256 ln2_hi = _mm256_set1_ps(0.693145751953125f);
    const __m256 ln2_lo = _mm256_set1_ps(1.428606765330187e-6f);
    __m256i ki = _mm256_cvtps_epi32(_mm256_mul_ps(x, log2e));
    __m256 k = _mm256_cvtepi32_ps(ki);
    __m256 r = _mm256_fnmadd_ps(k, ln2_hi, x);
    r = _mm256_fnmadd_ps(k, ln2_lo, r);
    // Coefficients fit to exp on [-ln2/2, ln2/2] with the constant and
    // linear terms pinned to 1, so exp(0) comes back exactly 1.  Worst
    // relative error over that interval is 4.1e-7, about 3.4 ulp.
    __m256 p = _mm256_set1_ps(8.3572001485e-3f);
    p = _mm256_fmadd_ps(p, r, _mm256_set1_ps(4.1833804078e-2f));
    p = _mm256_fmadd_ps(p, r, _mm256_set1_ps(1.6666630825e-1f));
    p = _mm256_fmadd_ps(p, r, _mm256_set1_ps(4.9999748990e-1f));
    p = _mm256_fmadd_ps(p, r, _mm256_set1_ps(1.0f));
    p = _mm256_fmadd_ps(p, r, _mm256_set1_ps(1.0f));
    // The exponent used for the scale is clamped to the range the two
    // half-fields can express.  Without it a very large input wraps the
    // field and turns an overflow into a small value; the polynomial
    // keeps the unclamped exponent, so the reduced argument stays right.
    __m256i ks = _mm256_max_epi32(
        _mm256_min_epi32(ki, _mm256_set1_epi32(254)),
        _mm256_set1_epi32(-252));
    __m256i k1 = _mm256_srai_epi32(ks, 1);
    __m256i k2 = _mm256_sub_epi32(ks, k1);
    __m256 s1 = _mm256_castsi256_ps(_mm256_slli_epi32(
        _mm256_add_epi32(k1, _mm256_set1_epi32(127)), 23));
    __m256 s2 = _mm256_castsi256_ps(_mm256_slli_epi32(
        _mm256_add_epi32(k2, _mm256_set1_epi32(127)), 23));
    // Two multiplies rather than one: the product of both halves can
    // reach 2^128, past the largest finite float, while the polynomial
    // times the first half and then the second stays finite for inputs
    // whose result is still representable.
    return _mm256_mul_ps(_mm256_mul_ps(p, s1), s2);
}

__attribute__((target("avx2,fma"), always_inline))
inline __m256d v_softplus_f64(__m256d beta, __m256d threshold, __m256d x) {
    __m256d bx = _mm256_mul_pd(x, beta);
    __m256d sp = _mm256_div_pd(tensorplay::tpsleef::log1p(tensorplay::tpsleef::exp(bx)), beta);
    return _mm256_blendv_pd(sp, x, _mm256_cmp_pd(bx, threshold, _CMP_GT_OQ));
}

__attribute__((target("avx2,fma"), always_inline))
inline __m256d v_exp_f64(__m256d x) {
    const __m256d kLog2e = _mm256_set1_pd(1.4426950408889634074);
    const __m256d ln2_hi = _mm256_set1_pd(0x1.62e42fef00000p-1);
    const __m256d ln2_lo = _mm256_set1_pd(0x1.473de6af278edp-34);
    // The argument is clamped, not the exponent: the reduction has to stay
    // consistent with the clamp, or a lane far outside the range would come
    // back with a reduced argument the series cannot represent.  The bounds
    // sit just past the overflow and underflow thresholds, so every result
    // outside them is already inf or zero.  A NaN survives both clamps,
    // because the second operand only wins when the first is not NaN.
    x = _mm256_min_pd(_mm256_set1_pd(709.9), x);
    x = _mm256_max_pd(_mm256_set1_pd(-745.2), x);
    __m256d k = _mm256_round_pd(_mm256_mul_pd(x, kLog2e),
                                _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC);
    __m256d r = _mm256_fnmadd_pd(k, ln2_hi, x);
    r = _mm256_fnmadd_pd(k, ln2_lo, r);
    __m256d p = _mm256_set1_pd(2.0921579964950299e-09);
    p = _mm256_fmadd_pd(p, r, _mm256_set1_pd(2.5114869528657765e-08));
    p = _mm256_fmadd_pd(p, r, _mm256_set1_pd(2.7557251904174915e-07));
    p = _mm256_fmadd_pd(p, r, _mm256_set1_pd(2.7557224958392624e-06));
    p = _mm256_fmadd_pd(p, r, _mm256_set1_pd(2.4801587350110797e-05));
    p = _mm256_fmadd_pd(p, r, _mm256_set1_pd(0.000198412699092171));
    p = _mm256_fmadd_pd(p, r, _mm256_set1_pd(0.0013888888888871889));
    p = _mm256_fmadd_pd(p, r, _mm256_set1_pd(0.0083333333333095276));
    p = _mm256_fmadd_pd(p, r, _mm256_set1_pd(0.041666666666666692));
    p = _mm256_fmadd_pd(p, r, _mm256_set1_pd(0.16666666666666702));
    p = _mm256_fmadd_pd(p, r, _mm256_set1_pd(0.5));
    p = _mm256_fmadd_pd(p, r, _mm256_set1_pd(1.0));
    p = _mm256_fmadd_pd(p, r, _mm256_set1_pd(1.0));
    // The two halves are split in integer form rather than by rounding k/2 in
    // floating point: ceil(k/2) and the remainder still add back to k, and the
    // vector only has to be converted out once.
    const __m128i k32 = _mm256_cvtpd_epi32(k);
    const __m128i hi = _mm_srai_epi32(_mm_add_epi32(k32, _mm_set1_epi32(1)), 1);
    const __m256i bias = _mm256_set1_epi64x(1023);
    const __m256d s1 = _mm256_castsi256_pd(_mm256_slli_epi64(
        _mm256_add_epi64(_mm256_cvtepi32_epi64(hi), bias), 52));
    const __m256d s2 = _mm256_castsi256_pd(_mm256_slli_epi64(
        _mm256_add_epi64(_mm256_cvtepi32_epi64(_mm_sub_epi32(k32, hi)), bias), 52));
    return _mm256_mul_pd(_mm256_mul_pd(p, s1), s2);
}

__attribute__((target("avx2,fma"), always_inline))
inline __m256d v_tanh_f64(__m256d x) {
    const __m256d signbit = _mm256_set1_pd(-0.0);
    const __m256d ax = _mm256_andnot_pd(signbit, x);
    const __m256d y = _mm256_mul_pd(x, x);
    __m256d p = _mm256_set1_pd(-2.1859258591298787e-05);
    p = _mm256_fmadd_pd(p, y, _mm256_set1_pd(8.672444658882306e-05));
    p = _mm256_fmadd_pd(p, y, _mm256_set1_pd(-0.00023550170267042957));
    p = _mm256_fmadd_pd(p, y, _mm256_set1_pd(0.0005891889958817433));
    p = _mm256_fmadd_pd(p, y, _mm256_set1_pd(-0.0014557048421519495));
    p = _mm256_fmadd_pd(p, y, _mm256_set1_pd(0.0035921145924042454));
    p = _mm256_fmadd_pd(p, y, _mm256_set1_pd(-0.008863234607457774));
    p = _mm256_fmadd_pd(p, y, _mm256_set1_pd(0.021869488495914118));
    p = _mm256_fmadd_pd(p, y, _mm256_set1_pd(-0.053968253967215975));
    p = _mm256_fmadd_pd(p, y, _mm256_set1_pd(0.13333333333331948));
    p = _mm256_fmadd_pd(p, y, _mm256_set1_pd(-0.33333333333333326));
    p = _mm256_fmadd_pd(p, y, _mm256_set1_pd(1.0));
    const __m256d small = _mm256_mul_pd(x, p);
    const __m256d e = v_exp_f64(_mm256_add_pd(ax, ax));
    __m256d wide = _mm256_sub_pd(_mm256_set1_pd(1.0),
                                 _mm256_div_pd(_mm256_set1_pd(2.0),
                                               _mm256_add_pd(e, _mm256_set1_pd(1.0))));
    wide = _mm256_or_pd(wide, _mm256_and_pd(x, signbit));
    return _mm256_blendv_pd(wide, small,
                            _mm256_cmp_pd(ax, _mm256_set1_pd(0.5), _CMP_LT_OQ));
}

#endif // TP_VECUNARY_SLEEF

} // namespace vecunary
} // namespace cpu
} // namespace tensorplay
