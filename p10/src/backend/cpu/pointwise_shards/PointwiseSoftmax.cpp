#include "backend/cpu/PointwiseKernelsCommon.h"
#include "Allocator.h"
#include "cpu/VecUnaryPrimitives.h"

#if defined(__aarch64__)
#include <arm_neon.h>
#endif

namespace tensorplay {
namespace cpu {

// ---------------------------------------------------------------------------
// Row-wise softmax helpers.  Per-row passes are hand-vectorized with
// per-function target attributes and selected at runtime (AVX-512 -> AVX2 ->
// scalar), keeping exp on the libmvec vector ABI instead of a scalar libm
// call per element.
// ---------------------------------------------------------------------------
namespace softmax_row {

#if defined(__x86_64__)

// Across-the-lanes answers.  A lane-count fold that halves the width each
// step keeps every add in a register, where unpacking the lanes into a
// buffer and walking them one at a time pays a store-to-load forward and a
// serial chain of adds per row -- which is what a narrow normalization unit
// spends most of its time on.
__attribute__((target("avx2,fma")))
inline float hsum_f32_256(__m256 v) {
    __m128 s = _mm_add_ps(_mm256_castps256_ps128(v),
                          _mm256_extractf128_ps(v, 1));
    s = _mm_add_ps(s, _mm_movehl_ps(s, s));
    s = _mm_add_ss(s, _mm_shuffle_ps(s, s, 0x55));
    return _mm_cvtss_f32(s);
}

__attribute__((target("avx2,fma")))
inline float hmax_f32_256(__m256 v) {
    __m128 s = _mm_max_ps(_mm256_castps256_ps128(v),
                          _mm256_extractf128_ps(v, 1));
    s = _mm_max_ps(s, _mm_movehl_ps(s, s));
    s = _mm_max_ss(s, _mm_shuffle_ps(s, s, 0x55));
    return _mm_cvtss_f32(s);
}

__attribute__((target("avx512f,avx2,fma")))
inline float hsum_f32_512(__m512 v) {
    return hsum_f32_256(_mm256_add_ps(
        _mm512_castps512_ps256(v),
        _mm256_castpd_ps(_mm512_extractf64x4_pd(_mm512_castps_pd(v), 1))));
}

__attribute__((target("avx512f,avx2,fma")))
inline float hmax_f32_512(__m512 v) {
    return hmax_f32_256(_mm256_max_ps(
        _mm512_castps512_ps256(v),
        _mm256_castpd_ps(_mm512_extractf64x4_pd(_mm512_castps_pd(v), 1))));
}

__attribute__((target("avx2,fma")))
inline double hsum_f64_256(__m256d v) {
    __m128d s = _mm_add_pd(_mm256_castpd256_pd128(v),
                           _mm256_extractf128_pd(v, 1));
    s = _mm_add_sd(s, _mm_unpackhi_pd(s, s));
    return _mm_cvtsd_f64(s);
}

__attribute__((target("avx2,fma")))
inline double hmax_f64_256(__m256d v) {
    __m128d s = _mm_max_pd(_mm256_castpd256_pd128(v),
                           _mm256_extractf128_pd(v, 1));
    s = _mm_max_sd(s, _mm_unpackhi_pd(s, s));
    return _mm_cvtsd_f64(s);
}

__attribute__((target("avx512f,avx2,fma")))
inline double hsum_f64_512(__m512d v) {
    return hsum_f64_256(_mm256_add_pd(
        _mm512_castpd512_pd256(v), _mm512_extractf64x4_pd(v, 1)));
}

__attribute__((target("avx512f,avx2,fma")))
inline double hmax_f64_512(__m512d v) {
    return hmax_f64_256(_mm256_max_pd(
        _mm512_castpd512_pd256(v), _mm512_extractf64x4_pd(v, 1)));
}

// Which lanes of the last block of a row hold an element.  A row whose width
// is not a multiple of the vector width finishes that block by reading the
// last full block again, which is always inside the row, and keeping only the
// lanes at or past the overlap with the blocks already walked -- so the
// leftover elements are answered in vectors instead of one scalar exponential
// each.  The lanes the mask drops are the ones the previous block already
// accounted for, so the block's own exponentials can be stored as they are:
// they are the same values that block wrote.
__attribute__((target("avx512f,avx2,fma")))
inline __m512 band_f32_512(__m512 a, __m512 b) {
    return _mm512_castsi512_ps(_mm512_and_si512(
        _mm512_castps_si512(a), _mm512_castps_si512(b)));
}

__attribute__((target("avx512f,avx2,fma")))
inline __m512d band_f64_512(__m512d a, __m512d b) {
    return _mm512_castsi512_pd(_mm512_and_si512(
        _mm512_castpd_si512(a), _mm512_castpd_si512(b)));
}

__attribute__((target("avx2,fma")))
inline __m256 tail_mask_f32_256(int64_t overlap) {
    const __m256i lanes = _mm256_setr_epi32(0, 1, 2, 3, 4, 5, 6, 7);
    return _mm256_castsi256_ps(_mm256_cmpgt_epi32(
        lanes, _mm256_set1_epi32(static_cast<int>(overlap) - 1)));
}

__attribute__((target("avx512f,avx2,fma")))
inline __m512 tail_mask_f32_512(int64_t overlap) {
    const __m512i lanes =
        _mm512_setr_epi32(0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15);
    const __mmask16 keep = _mm512_cmpgt_epi32_mask(
        lanes, _mm512_set1_epi32(static_cast<int>(overlap) - 1));
    return _mm512_castsi512_ps(
        _mm512_maskz_mov_epi32(keep, _mm512_set1_epi32(-1)));
}

__attribute__((target("avx2,fma")))
inline __m256d tail_mask_f64_256(int64_t overlap) {
    const __m256i lanes = _mm256_setr_epi64x(0, 1, 2, 3);
    return _mm256_castsi256_pd(_mm256_cmpgt_epi64(
        lanes, _mm256_set1_epi64x(overlap - 1)));
}

__attribute__((target("avx512f,avx2,fma")))
inline __m512d tail_mask_f64_512(int64_t overlap) {
    const __m512i lanes = _mm512_setr_epi64(0, 1, 2, 3, 4, 5, 6, 7);
    const __mmask8 keep = _mm512_cmpgt_epi64_mask(
        lanes, _mm512_set1_epi64(overlap - 1));
    return _mm512_castsi512_pd(
        _mm512_maskz_mov_epi64(keep, _mm512_set1_epi64(-1)));
}

#ifdef TP_VECUNARY_SLEEF
#define TP_SOFTMAX_EXP_F32_256 tensorplay::cpu::vecunary::v_exp_f32
#define TP_SOFTMAX_EXP_F64_256 tensorplay::cpu::vecunary::v_exp_f64
#else
#define TP_SOFTMAX_EXP_F32_256 tensorplay::tpsleef::exp
#define TP_SOFTMAX_EXP_F64_256 tensorplay::tpsleef::exp
#endif

#define TP_SOFTMAX_ROW_F32(fn_suffix, tgt, vec_t, width, exp_fn, nn_log, mm_add, mm_sub, mm_mul, mm_max, mm_and, mm_load, mm_store, mm_set1, mm_zero) \
__attribute__((target(tgt)))                                             \
inline float row_max_##fn_suffix(const float* x, int64_t n) {            \
    vec_t m = mm_set1(x[0]);                                             \
    int64_t i = 1;                                                       \
    for (; i + width <= n; i += width)                                   \
        m = mm_max(mm_load(x + i), m);                                   \
    float best = hmax_##fn_suffix(m);                                    \
    for (; i < n; ++i) best = std::max(best, x[i]);                      \
    return best;                                                         \
}                                                                        \
template <bool Store>                                                    \
__attribute__((target(tgt)))                                             \
inline float row_expsum_##fn_suffix(const float* x, float m, float* out, int64_t n) { \
    vec_t vm = mm_set1(m);                                               \
    vec_t a0 = mm_zero(), a1 = mm_zero(), a2 = mm_zero(), a3 = mm_zero();\
    /* The row ends in a partial block, which is answered by reading the    \
       last full block again.  When the answer lands on the row it reads,   \
       that block is already the exponentials by the time the walk reaches  \
       it, so it is read here, before the walk stores anything. */          \
    const int64_t tail_base = n - width;                                 \
    const bool has_tail = (n % width) != 0;                              \
    vec_t tail_e = mm_zero();                                            \
    if (has_tail) tail_e = exp_fn(mm_sub(mm_load(x + tail_base), vm));   \
    int64_t i = 0;                                                       \
    for (; i + 4 * width <= n; i += 4 * width) {                         \
        vec_t e0 = exp_fn(mm_sub(mm_load(x + i), vm));                   \
        vec_t e1 = exp_fn(mm_sub(mm_load(x + i + width), vm));           \
        vec_t e2 = exp_fn(mm_sub(mm_load(x + i + 2 * width), vm));       \
        vec_t e3 = exp_fn(mm_sub(mm_load(x + i + 3 * width), vm));       \
        if constexpr (Store) {                                           \
            mm_store(out + i, e0);                                       \
            mm_store(out + i + width, e1);                               \
            mm_store(out + i + 2 * width, e2);                           \
            mm_store(out + i + 3 * width, e3);                           \
        }                                                                \
        a0 = mm_add(a0, e0);                                             \
        a1 = mm_add(a1, e1);                                             \
        a2 = mm_add(a2, e2);                                             \
        a3 = mm_add(a3, e3);                                             \
    }                                                                    \
    vec_t acc = mm_add(mm_add(a0, a1), mm_add(a2, a3));                  \
    for (; i + width <= n; i += width) {                                 \
        vec_t e = exp_fn(mm_sub(mm_load(x + i), vm));                    \
        if constexpr (Store) mm_store(out + i, e);                       \
        acc = mm_add(acc, e);                                            \
    }                                                                    \
    float s = hsum_##fn_suffix(acc);                                     \
    if (has_tail) {                                                      \
        if constexpr (Store) mm_store(out + tail_base, tail_e);          \
        s += hsum_##fn_suffix(                                           \
            mm_and(tail_e, tail_mask_##fn_suffix(i - tail_base)));       \
    }                                                                    \
    return s;                                                            \
}                                                                        \
__attribute__((target(tgt)))                                             \
inline void row_scale_##fn_suffix(float* out, float inv, int64_t n) {    \
    vec_t vi = mm_set1(inv);                                             \
    int64_t i = 0;                                                       \
    for (; i + width <= n; i += width)                                   \
        mm_store(out + i, mm_mul(mm_load(out + i), vi));                 \
    for (; i < n; ++i) out[i] *= inv;                                    \
}                                                                        \
__attribute__((target(tgt)))                                             \
inline void row_logmode_##fn_suffix(const float* x, float* out, float m, float lse, int64_t n) { \
    vec_t vm = mm_set1(m), vl = mm_set1(lse);                            \
    int64_t i = 0;                                                       \
    for (; i + width <= n; i += width)                                   \
        mm_store(out + i, mm_sub(mm_sub(mm_load(x + i), vm), vl));       \
    for (; i < n; ++i) out[i] = (x[i] - m) - lse;                        \
}                                                                        \
__attribute__((target(tgt)))                                             \
inline void row_log_##fn_suffix(float* x, int64_t n) {                   \
    int64_t i = 0;                                                       \
    for (; i + width <= n; i += width)                                   \
        mm_store(x + i, nn_log(mm_load(x + i)));                         \
    for (; i < n; ++i) x[i] = std::log(x[i]);                            \
}

TP_SOFTMAX_ROW_F32(f32_512, "avx512f,avx2,fma", __m512, 16, tensorplay::tpsleef::exp,
                   tensorplay::tpsleef::log, _mm512_add_ps, _mm512_sub_ps, _mm512_mul_ps, _mm512_max_ps,
                   band_f32_512, _mm512_loadu_ps, _mm512_storeu_ps, _mm512_set1_ps, _mm512_setzero_ps)
TP_SOFTMAX_ROW_F32(f32_256, "avx2,fma", __m256, 8, TP_SOFTMAX_EXP_F32_256,
                   tensorplay::tpsleef::log, _mm256_add_ps, _mm256_sub_ps, _mm256_mul_ps, _mm256_max_ps,
                   _mm256_and_ps, _mm256_loadu_ps, _mm256_storeu_ps, _mm256_set1_ps, _mm256_setzero_ps)
#undef TP_SOFTMAX_ROW_F32

#define TP_SOFTMAX_ROW_F64(fn_suffix, tgt, vec_t, width, exp_fn, nn_log, mm_add, mm_sub, mm_mul, mm_max, mm_and, mm_load, mm_store, mm_set1, mm_zero) \
__attribute__((target(tgt)))                                             \
inline double row_max_##fn_suffix(const double* x, int64_t n) {          \
    vec_t m = mm_set1(x[0]);                                             \
    int64_t i = 1;                                                       \
    for (; i + width <= n; i += width)                                   \
        m = mm_max(mm_load(x + i), m);                                   \
    double best = hmax_##fn_suffix(m);                                   \
    for (; i < n; ++i) best = std::max(best, x[i]);                      \
    return best;                                                         \
}                                                                        \
template <bool Store>                                                    \
__attribute__((target(tgt)))                                             \
inline double row_expsum_##fn_suffix(const double* x, double m, double* out, int64_t n) { \
    vec_t vm = mm_set1(m);                                               \
    vec_t a0 = mm_zero(), a1 = mm_zero(), a2 = mm_zero(), a3 = mm_zero();\
    /* The row ends in a partial block, which is answered by reading the    \
       last full block again.  When the answer lands on the row it reads,   \
       that block is already the exponentials by the time the walk reaches  \
       it, so it is read here, before the walk stores anything. */          \
    const int64_t tail_base = n - width;                                 \
    const bool has_tail = (n % width) != 0;                              \
    vec_t tail_e = mm_zero();                                            \
    if (has_tail) tail_e = exp_fn(mm_sub(mm_load(x + tail_base), vm));   \
    int64_t i = 0;                                                       \
    for (; i + 4 * width <= n; i += 4 * width) {                         \
        vec_t e0 = exp_fn(mm_sub(mm_load(x + i), vm));                   \
        vec_t e1 = exp_fn(mm_sub(mm_load(x + i + width), vm));           \
        vec_t e2 = exp_fn(mm_sub(mm_load(x + i + 2 * width), vm));       \
        vec_t e3 = exp_fn(mm_sub(mm_load(x + i + 3 * width), vm));       \
        if constexpr (Store) {                                           \
            mm_store(out + i, e0);                                       \
            mm_store(out + i + width, e1);                               \
            mm_store(out + i + 2 * width, e2);                           \
            mm_store(out + i + 3 * width, e3);                           \
        }                                                                \
        a0 = mm_add(a0, e0);                                             \
        a1 = mm_add(a1, e1);                                             \
        a2 = mm_add(a2, e2);                                             \
        a3 = mm_add(a3, e3);                                             \
    }                                                                    \
    vec_t acc = mm_add(mm_add(a0, a1), mm_add(a2, a3));                  \
    for (; i + width <= n; i += width) {                                 \
        vec_t e = exp_fn(mm_sub(mm_load(x + i), vm));                    \
        if constexpr (Store) mm_store(out + i, e);                       \
        acc = mm_add(acc, e);                                            \
    }                                                                    \
    double s = hsum_##fn_suffix(acc);                                    \
    if (has_tail) {                                                      \
        if constexpr (Store) mm_store(out + tail_base, tail_e);          \
        s += hsum_##fn_suffix(                                           \
            mm_and(tail_e, tail_mask_##fn_suffix(i - tail_base)));       \
    }                                                                    \
    return s;                                                            \
}                                                                        \
__attribute__((target(tgt)))                                             \
inline void row_scale_##fn_suffix(double* out, double inv, int64_t n) {  \
    vec_t vi = mm_set1(inv);                                             \
    int64_t i = 0;                                                       \
    for (; i + width <= n; i += width)                                   \
        mm_store(out + i, mm_mul(mm_load(out + i), vi));                 \
    for (; i < n; ++i) out[i] *= inv;                                    \
}                                                                        \
__attribute__((target(tgt)))                                             \
inline void row_logmode_##fn_suffix(const double* x, double* out, double m, double lse, int64_t n) { \
    vec_t vm = mm_set1(m), vl = mm_set1(lse);                            \
    int64_t i = 0;                                                       \
    for (; i + width <= n; i += width)                                   \
        mm_store(out + i, mm_sub(mm_sub(mm_load(x + i), vm), vl));       \
    for (; i < n; ++i) out[i] = (x[i] - m) - lse;                        \
}                                                                        \
__attribute__((target(tgt)))                                             \
inline void row_log_##fn_suffix(double* x, int64_t n) {                  \
    int64_t i = 0;                                                       \
    for (; i + width <= n; i += width)                                   \
        mm_store(x + i, nn_log(mm_load(x + i)));                         \
    for (; i < n; ++i) x[i] = std::log(x[i]);                            \
}

TP_SOFTMAX_ROW_F64(f64_512, "avx512f,avx2,fma", __m512d, 8, tensorplay::tpsleef::exp,
                   tensorplay::tpsleef::log, _mm512_add_pd, _mm512_sub_pd, _mm512_mul_pd, _mm512_max_pd,
                   band_f64_512, _mm512_loadu_pd, _mm512_storeu_pd, _mm512_set1_pd, _mm512_setzero_pd)
TP_SOFTMAX_ROW_F64(f64_256, "avx2,fma", __m256d, 4, TP_SOFTMAX_EXP_F64_256,
                   tensorplay::tpsleef::log, _mm256_add_pd, _mm256_sub_pd, _mm256_mul_pd, _mm256_max_pd,
                   _mm256_and_pd, _mm256_loadu_pd, _mm256_storeu_pd, _mm256_set1_pd, _mm256_setzero_pd)
#undef TP_SOFTMAX_ROW_F64
#undef TP_SOFTMAX_EXP_F32_256
#undef TP_SOFTMAX_EXP_F64_256

// The logarithmic row of a reduced width: the row is widened a step at a
// time, so the max and the sum of the exponentials are read straight from
// the layout the elements came in and the shifted answer is narrowed on the
// way out.  Nothing intermediate is written, which is the whole of the row's
// traffic.
// Fast inline AVX2+FMA exp(z) for non-positive z <= 0 (used by softmax rows,
// where z = x - max <= 0). Clamps underflow to -88.722839f so exp(-inf) == 0.
__attribute__((target("avx2,fma"), always_inline))
inline __m256 fast_exp_nonpos_f32_256(__m256 z) {
    const __m256 lo = _mm256_set1_ps(-88.3762626647949f);
    const __m256 x = _mm256_max_ps(z, lo);
    const __m256 log2e = _mm256_set1_ps(1.44269504088896341f);
    const __m256 n = _mm256_round_ps(_mm256_mul_ps(x, log2e),
                                     _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC);
    const __m256 r = _mm256_fmadd_ps(n, _mm256_set1_ps(-0.693145751953125f), x);
    const __m256 r2 = _mm256_fmadd_ps(n, _mm256_set1_ps(-1.428606765330187e-6f), r);
    __m256 p = _mm256_set1_ps(1.9875691500e-4f);
    p = _mm256_fmadd_ps(p, r2, _mm256_set1_ps(1.3981999507e-3f));
    p = _mm256_fmadd_ps(p, r2, _mm256_set1_ps(8.3334519073e-3f));
    p = _mm256_fmadd_ps(p, r2, _mm256_set1_ps(4.1665795894e-2f));
    p = _mm256_fmadd_ps(p, r2, _mm256_set1_ps(1.6666665459e-1f));
    p = _mm256_fmadd_ps(p, r2, _mm256_set1_ps(5.0000001201e-1f));
    p = _mm256_fmadd_ps(p, _mm256_mul_ps(r2, r2), _mm256_add_ps(r2, _mm256_set1_ps(1.0f)));
    const __m256i ni = _mm256_cvtps_epi32(n);
    const __m256 pow2n = _mm256_castsi256_ps(
        _mm256_slli_epi32(_mm256_add_epi32(ni, _mm256_set1_epi32(127)), 23));
    const __m256 res = _mm256_mul_ps(p, pow2n);
    const __m256 underflow = _mm256_cmp_ps(z, _mm256_set1_ps(-88.722839f), _CMP_LT_OQ);
    return _mm256_andnot_ps(underflow, res);
}

#define TP_LOG_SOFTMAX_ROW_REDUCED(fn, tgt, load8, store8, widen1, narrow1)    \
__attribute__((target(tgt)))                                                   \
inline void row_log_reduced_##fn(const uint16_t* x, uint16_t* out,             \
                                 int64_t n) {                                  \
    __m256 vmax = load8(x);                                                    \
    int64_t i = 8;                                                             \
    for (; i + 8 <= n; i += 8)                                                 \
        vmax = _mm256_max_ps(vmax, load8(x + i));                              \
    alignas(32) float lanes[8];                                                \
    _mm256_store_ps(lanes, vmax);                                              \
    float m = lanes[0];                                                        \
    for (int k = 1; k < 8; ++k) m = std::max(m, lanes[k]);                     \
    for (; i < n; ++i) m = std::max(m, widen1(x[i]));                          \
    const __m256 vm = _mm256_set1_ps(m);                                       \
    __m256 a0 = _mm256_setzero_ps(), a1 = _mm256_setzero_ps();                 \
    __m256 a2 = _mm256_setzero_ps(), a3 = _mm256_setzero_ps();                 \
    int64_t j = 0;                                                             \
    for (; j + 32 <= n; j += 32) {                                             \
        const __m256 e0 = fast_exp_nonpos_f32_256(                             \
            _mm256_sub_ps(load8(x + j), vm));                                  \
        const __m256 e1 = fast_exp_nonpos_f32_256(                             \
            _mm256_sub_ps(load8(x + j + 8), vm));                              \
        const __m256 e2 = fast_exp_nonpos_f32_256(                             \
            _mm256_sub_ps(load8(x + j + 16), vm));                             \
        const __m256 e3 = fast_exp_nonpos_f32_256(                             \
            _mm256_sub_ps(load8(x + j + 24), vm));                             \
        a0 = _mm256_add_ps(a0, e0);                                            \
        a1 = _mm256_add_ps(a1, e1);                                            \
        a2 = _mm256_add_ps(a2, e2);                                            \
        a3 = _mm256_add_ps(a3, e3);                                            \
    }                                                                          \
    __m256 acc = _mm256_add_ps(_mm256_add_ps(a0, a1),                          \
                               _mm256_add_ps(a2, a3));                         \
    for (; j + 8 <= n; j += 8)                                                 \
        acc = _mm256_add_ps(acc, fast_exp_nonpos_f32_256(                      \
            _mm256_sub_ps(load8(x + j), vm)));                                 \
    _mm256_store_ps(lanes, acc);                                               \
    float s = ((lanes[0] + lanes[1]) + (lanes[2] + lanes[3])) +                \
              ((lanes[4] + lanes[5]) + (lanes[6] + lanes[7]));                 \
    for (; j < n; ++j) s += std::exp(widen1(x[j]) - m);                        \
    const float lse = std::log(s);                                             \
    const __m256 vl = _mm256_set1_ps(lse);                                     \
    int64_t k = 0;                                                             \
    for (; k + 8 <= n; k += 8)                                                 \
        store8(out + k, _mm256_sub_ps(_mm256_sub_ps(load8(x + k), vm), vl));   \
    for (; k < n; ++k)                                                        \
        out[k] = narrow1((widen1(x[k]) - m) - lse);                            \
}

TP_LOG_SOFTMAX_ROW_REDUCED(f16, "avx2,fma,f16c",
                           tensorplay::cpu::vecreduced::widen8,
                           tensorplay::cpu::vecreduced::lay_f16_8<false>,
                           tensorplay::cpu::vecreduced::widen_one,
                           tensorplay::cpu::vecreduced::narrow_one)
TP_LOG_SOFTMAX_ROW_REDUCED(bf16, "avx2,fma",
                           tensorplay::cpu::vecreduced::widen_bf16_8,
                           tensorplay::cpu::vecreduced::store_bf16_8,
                           tensorplay::cpu::vecreduced::widen_bf16_one,
                           tensorplay::cpu::vecreduced::narrow_bf16_one)
#undef TP_LOG_SOFTMAX_ROW_REDUCED

// The normalizing row of a reduced width: the exponentials are read from the
// layout the elements came in and kept in single precision in a row-sized
// scratch, so the answer is narrowed once after the whole row is weighed
// against its total.  The row itself is read once for the max, once for the
// exponentials, and written once.
#define TP_SOFTMAX_ROW_REDUCED(fn, tgt, load8, store8, widen1, narrow1)        \
__attribute__((target(tgt)))                                                    \
inline void row_softmax_reduced_##fn(const uint16_t* x, uint16_t* out,          \
                                     int64_t n) {                               \
    static thread_local std::vector<float> scratch;                             \
    scratch.resize(static_cast<size_t>(n));                                     \
    float* held = scratch.data();                                               \
    __m256 vmax = load8(x);                                                     \
    int64_t i = 8;                                                              \
    for (; i + 8 <= n; i += 8)                                                  \
        vmax = _mm256_max_ps(vmax, load8(x + i));                               \
    alignas(32) float lanes[8];                                                 \
    _mm256_store_ps(lanes, vmax);                                               \
    float m = lanes[0];                                                         \
    for (int k = 1; k < 8; ++k) m = std::max(m, lanes[k]);                      \
    for (; i < n; ++i) m = std::max(m, widen1(x[i]));                           \
    const __m256 vm = _mm256_set1_ps(m);                                        \
    __m256 a0 = _mm256_setzero_ps(), a1 = _mm256_setzero_ps();                  \
    __m256 a2 = _mm256_setzero_ps(), a3 = _mm256_setzero_ps();                  \
    int64_t j = 0;                                                              \
    for (; j + 32 <= n; j += 32) {                                              \
        const __m256 e0 = fast_exp_nonpos_f32_256(                              \
            _mm256_sub_ps(load8(x + j), vm));                                   \
        const __m256 e1 = fast_exp_nonpos_f32_256(                              \
            _mm256_sub_ps(load8(x + j + 8), vm));                               \
        const __m256 e2 = fast_exp_nonpos_f32_256(                              \
            _mm256_sub_ps(load8(x + j + 16), vm));                              \
        const __m256 e3 = fast_exp_nonpos_f32_256(                              \
            _mm256_sub_ps(load8(x + j + 24), vm));                              \
        _mm256_storeu_ps(held + j, e0);                                         \
        _mm256_storeu_ps(held + j + 8, e1);                                     \
        _mm256_storeu_ps(held + j + 16, e2);                                    \
        _mm256_storeu_ps(held + j + 24, e3);                                    \
        a0 = _mm256_add_ps(a0, e0);                                             \
        a1 = _mm256_add_ps(a1, e1);                                             \
        a2 = _mm256_add_ps(a2, e2);                                             \
        a3 = _mm256_add_ps(a3, e3);                                             \
    }                                                                           \
    __m256 acc = _mm256_add_ps(_mm256_add_ps(a0, a1),                           \
                               _mm256_add_ps(a2, a3));                          \
    for (; j + 8 <= n; j += 8) {                                                \
        const __m256 v = fast_exp_nonpos_f32_256(                               \
            _mm256_sub_ps(load8(x + j), vm));                                   \
        _mm256_storeu_ps(held + j, v);                                          \
        acc = _mm256_add_ps(acc, v);                                            \
    }                                                                           \
    _mm256_store_ps(lanes, acc);                                                \
    float s = ((lanes[0] + lanes[1]) + (lanes[2] + lanes[3])) +                 \
              ((lanes[4] + lanes[5]) + (lanes[6] + lanes[7]));                  \
    for (; j < n; ++j) {                                                        \
        const float v = std::exp(widen1(x[j]) - m);                             \
        held[j] = v;                                                            \
        s += v;                                                                 \
    }                                                                           \
    const __m256 vinv = _mm256_set1_ps(1.0f / s);                               \
    int64_t k = 0;                                                              \
    for (; k + 8 <= n; k += 8)                                                  \
        store8(out + k, _mm256_mul_ps(_mm256_loadu_ps(held + k), vinv));        \
    for (; k < n; ++k) out[k] = narrow1(held[k] * (1.0f / s));                  \
}

TP_SOFTMAX_ROW_REDUCED(f16, "avx2,fma,f16c",
                       tensorplay::cpu::vecreduced::widen8,
                       tensorplay::cpu::vecreduced::lay_f16_8<false>,
                       tensorplay::cpu::vecreduced::widen_one,
                       tensorplay::cpu::vecreduced::narrow_one)
TP_SOFTMAX_ROW_REDUCED(bf16, "avx2,fma",
                       tensorplay::cpu::vecreduced::widen_bf16_8,
                       tensorplay::cpu::vecreduced::store_bf16_8,
                       tensorplay::cpu::vecreduced::widen_bf16_one,
                       tensorplay::cpu::vecreduced::narrow_bf16_one)
#undef TP_SOFTMAX_ROW_REDUCED

// A block of packed columns of a reduced width: the values sharing a row are
// contiguous, so a step down the scanned axis widens one vector per eight
// columns and each lane keeps its own running total.  Four vectors are taken
// at a time where the trailing block is wide enough, so a step reads whole
// cache lines instead of a corner of each.  The exponentials of the
// normalizing form stay in single precision in a block-sized scratch, so the
// answer is narrowed once the whole column has been weighed.
#define TP_SOFTMAX_COLS_REDUCED(fn, tgt, load8, store8)                         \
template <bool LogMode, int V>                                                  \
__attribute__((target(tgt)))                                                    \
inline void col_softmax_reduced_##fn(const uint16_t* x, uint16_t* out,          \
                                     int64_t d_size, int64_t inner) {           \
    if constexpr (!LogMode) {                                                   \
        static thread_local std::vector<float> scratch;                         \
        scratch.resize(static_cast<size_t>(d_size) * (8 * V));                  \
        float* held = scratch.data();                                           \
        __m256 vmax[V];                                                         \
        for (int k = 0; k < V; ++k) vmax[k] = load8(x + 8 * k);                 \
        for (int64_t j = 1; j < d_size; ++j)                                    \
            for (int k = 0; k < V; ++k)                                         \
                vmax[k] = _mm256_max_ps(vmax[k],                                 \
                                        load8(x + j * inner + 8 * k));          \
        __m256 acc[V];                                                          \
        for (int k = 0; k < V; ++k) acc[k] = _mm256_setzero_ps();               \
        for (int64_t j = 0; j < d_size; ++j) {                                  \
            for (int k = 0; k < V; ++k) {                                       \
                const __m256 v = tensorplay::tpsleef::exp(                      \
                    _mm256_sub_ps(load8(x + j * inner + 8 * k), vmax[k]));      \
                _mm256_storeu_ps(held + (j * V + k) * 8, v);                    \
                acc[k] = _mm256_add_ps(acc[k], v);                              \
            }                                                                   \
        }                                                                       \
        for (int k = 0; k < V; ++k) {                                           \
            const __m256 vinv =                                                 \
                _mm256_div_ps(_mm256_set1_ps(1.0f), acc[k]);                    \
            for (int64_t j = 0; j < d_size; ++j)                                \
                store8(out + j * inner + 8 * k,                                 \
                       _mm256_mul_ps(                                           \
                           _mm256_loadu_ps(held + (j * V + k) * 8), vinv));     \
        }                                                                       \
        return;                                                                 \
    }                                                                           \
    __m256 vmax[V];                                                             \
    for (int k = 0; k < V; ++k) vmax[k] = load8(x + 8 * k);                     \
    for (int64_t j = 1; j < d_size; ++j)                                        \
        for (int k = 0; k < V; ++k)                                             \
            vmax[k] = _mm256_max_ps(vmax[k], load8(x + j * inner + 8 * k));     \
    __m256 acc[V];                                                              \
    for (int k = 0; k < V; ++k) acc[k] = _mm256_setzero_ps();                   \
    for (int64_t j = 0; j < d_size; ++j)                                        \
        for (int k = 0; k < V; ++k)                                             \
            acc[k] = _mm256_add_ps(acc[k], tensorplay::tpsleef::exp(            \
                _mm256_sub_ps(load8(x + j * inner + 8 * k), vmax[k])));         \
    __m256 vl[V];                                                               \
    for (int k = 0; k < V; ++k)                                                 \
        vl[k] = _mm256_add_ps(vmax[k], tensorplay::tpsleef::log(acc[k]));       \
    for (int64_t j = 0; j < d_size; ++j)                                        \
        for (int k = 0; k < V; ++k)                                             \
            store8(out + j * inner + 8 * k,                                     \
                   _mm256_sub_ps(load8(x + j * inner + 8 * k), vl[k]));         \
}

TP_SOFTMAX_COLS_REDUCED(f16, "avx2,fma,f16c",
                        tensorplay::cpu::vecreduced::widen8,
                        tensorplay::cpu::vecreduced::lay_f16_8<false>)
TP_SOFTMAX_COLS_REDUCED(bf16, "avx2,fma",
                        tensorplay::cpu::vecreduced::widen_bf16_8,
                        tensorplay::cpu::vecreduced::store_bf16_8)
#undef TP_SOFTMAX_COLS_REDUCED

#elif defined(__aarch64__)

static inline float32x4_t fast_exp_nonpos_f32_neon(float32x4_t x) {
    const float32x4_t c1 = vdupq_n_f32(0.999999701f);
    const float32x4_t c2 = vdupq_n_f32(0.499991506f);
    const float32x4_t c3 = vdupq_n_f32(0.166676521f);
    const float32x4_t c4 = vdupq_n_f32(0.0418978221f);
    const float32x4_t c5 = vdupq_n_f32(0.00828929059f);
    const float32x4_t log2e = vreinterpretq_f32_u32(vdupq_n_u32(0x3fb8aa3bu));
    const float32x4_t ln2 = vreinterpretq_f32_u32(vdupq_n_u32(0x3f317218u));
    const float32x4_t ln_min = vreinterpretq_f32_u32(vdupq_n_u32(0xc2aeac50u));
    const float32x4_t half = vdupq_n_f32(0.5f);
    const float32x4_t one = vdupq_n_f32(1.0f);
    const float32x4_t two = vdupq_n_f32(2.0f);
    const float32x4_t zero = vdupq_n_f32(0.0f);
    const int32x4_t bias = vdupq_n_s32(127);

    const uint32x4_t underflow = vcltq_f32(x, ln_min);
    const float32x4_t xc = vmaxq_f32(x, ln_min);
    const float32x4_t fx = vrndmq_f32(vfmaq_f32(half, xc, log2e));
    const float32x4_t r = vfmsq_f32(xc, fx, ln2);
    float32x4_t poly = vfmaq_f32(c4, r, c5);
    poly = vfmaq_f32(c3, r, poly);
    poly = vfmaq_f32(c2, r, poly);
    poly = vfmaq_f32(c1, r, poly);
    poly = vfmaq_f32(one, r, poly);
    const int32x4_t exp_i = vshlq_n_s32(
        vaddq_s32(vcvtq_s32_f32(vsubq_f32(fx, one)), bias), 23);
    const float32x4_t scale = vbslq_f32(underflow, zero, vreinterpretq_f32_s32(exp_i));
    const float32x4_t res = vmulq_f32(vmulq_f32(poly, scale), two);
    return vbslq_f32(vceqq_f32(x, x), res, x);
}

inline float row_max_f32_neon(const float* x, int64_t n) {
    float32x4_t m0 = vdupq_n_f32(x[0]);
    float32x4_t m1 = m0, m2 = m0, m3 = m0;
    int64_t i = 0;
    for (; i + 16 <= n; i += 16) {
        m0 = vmaxq_f32(m0, vld1q_f32(x + i));
        m1 = vmaxq_f32(m1, vld1q_f32(x + i + 4));
        m2 = vmaxq_f32(m2, vld1q_f32(x + i + 8));
        m3 = vmaxq_f32(m3, vld1q_f32(x + i + 12));
    }
    m0 = vmaxq_f32(vmaxq_f32(m0, m1), vmaxq_f32(m2, m3));
    for (; i + 4 <= n; i += 4) m0 = vmaxq_f32(m0, vld1q_f32(x + i));
    float best = vmaxvq_f32(m0);
    for (; i < n; ++i) best = (x[i] > best || std::isnan(x[i])) ? x[i] : best;
    return best;
}

template <bool Store>
inline float row_expsum_f32_neon(const float* x, float m, float* out, int64_t n) {
    const float32x4_t vm = vdupq_n_f32(m);
    float32x4_t a0 = vdupq_n_f32(0.0f), a1 = a0, a2 = a0, a3 = a0;
    int64_t i = 0;
    for (; i + 16 <= n; i += 16) {
        const float32x4_t e0 = fast_exp_nonpos_f32_neon(vsubq_f32(vld1q_f32(x + i), vm));
        const float32x4_t e1 = fast_exp_nonpos_f32_neon(vsubq_f32(vld1q_f32(x + i + 4), vm));
        const float32x4_t e2 = fast_exp_nonpos_f32_neon(vsubq_f32(vld1q_f32(x + i + 8), vm));
        const float32x4_t e3 = fast_exp_nonpos_f32_neon(vsubq_f32(vld1q_f32(x + i + 12), vm));
        if constexpr (Store) {
            vst1q_f32(out + i, e0);
            vst1q_f32(out + i + 4, e1);
            vst1q_f32(out + i + 8, e2);
            vst1q_f32(out + i + 12, e3);
        }
        a0 = vaddq_f32(a0, e0);
        a1 = vaddq_f32(a1, e1);
        a2 = vaddq_f32(a2, e2);
        a3 = vaddq_f32(a3, e3);
    }
    float32x4_t acc = vaddq_f32(vaddq_f32(a0, a1), vaddq_f32(a2, a3));
    for (; i + 4 <= n; i += 4) {
        const float32x4_t e = fast_exp_nonpos_f32_neon(vsubq_f32(vld1q_f32(x + i), vm));
        if constexpr (Store) vst1q_f32(out + i, e);
        acc = vaddq_f32(acc, e);
    }
    float s = vaddvq_f32(acc);
    for (; i < n; ++i) {
        const float e = std::exp(x[i] - m);
        if constexpr (Store) out[i] = e;
        s += e;
    }
    return s;
}

inline void row_scale_f32_neon(float* out, float inv, int64_t n) {
    const float32x4_t vi = vdupq_n_f32(inv);
    int64_t i = 0;
    for (; i + 16 <= n; i += 16) {
        vst1q_f32(out + i, vmulq_f32(vld1q_f32(out + i), vi));
        vst1q_f32(out + i + 4, vmulq_f32(vld1q_f32(out + i + 4), vi));
        vst1q_f32(out + i + 8, vmulq_f32(vld1q_f32(out + i + 8), vi));
        vst1q_f32(out + i + 12, vmulq_f32(vld1q_f32(out + i + 12), vi));
    }
    for (; i + 4 <= n; i += 4) vst1q_f32(out + i, vmulq_f32(vld1q_f32(out + i), vi));
    for (; i < n; ++i) out[i] *= inv;
}

inline void row_logmode_f32_neon(const float* x, float* out, float m, float lse, int64_t n) {
    const float32x4_t vm = vdupq_n_f32(m);
    const float32x4_t vl = vdupq_n_f32(lse);
    int64_t i = 0;
    for (; i + 16 <= n; i += 16) {
        vst1q_f32(out + i, vsubq_f32(vsubq_f32(vld1q_f32(x + i), vm), vl));
        vst1q_f32(out + i + 4, vsubq_f32(vsubq_f32(vld1q_f32(x + i + 4), vm), vl));
        vst1q_f32(out + i + 8, vsubq_f32(vsubq_f32(vld1q_f32(x + i + 8), vm), vl));
        vst1q_f32(out + i + 12, vsubq_f32(vsubq_f32(vld1q_f32(x + i + 12), vm), vl));
    }
    for (; i + 4 <= n; i += 4) {
        vst1q_f32(out + i, vsubq_f32(vsubq_f32(vld1q_f32(x + i), vm), vl));
    }
    for (; i < n; ++i) out[i] = (x[i] - m) - lse;
}

inline double row_max_f64_neon(const double* x, int64_t n) {
    float64x2_t m0 = vdupq_n_f64(x[0]), m1 = m0;
    int64_t i = 0;
    for (; i + 4 <= n; i += 4) {
        m0 = vmaxq_f64(m0, vld1q_f64(x + i));
        m1 = vmaxq_f64(m1, vld1q_f64(x + i + 2));
    }
    m0 = vmaxq_f64(m0, m1);
    for (; i + 2 <= n; i += 2) m0 = vmaxq_f64(m0, vld1q_f64(x + i));
    double best = vmaxvq_f64(m0);
    for (; i < n; ++i) best = (x[i] > best || std::isnan(x[i])) ? x[i] : best;
    return best;
}

template <bool Store>
inline double row_expsum_f64_neon(const double* x, double m, double* out, int64_t n) {
    const float64x2_t vm = vdupq_n_f64(m);
    float64x2_t a0 = vdupq_n_f64(0.0), a1 = a0;
    int64_t i = 0;
#if !defined(__ANDROID__) && \
    !(defined(CPU_CAPABILITY_SVE256) || defined(CPU_CAPABILITY_SVE128))
    for (; i + 4 <= n; i += 4) {
        const float64x2_t e0 = tensorplay::tpsleef::exp(vsubq_f64(vld1q_f64(x + i), vm));
        const float64x2_t e1 = tensorplay::tpsleef::exp(vsubq_f64(vld1q_f64(x + i + 2), vm));
        if constexpr (Store) {
            vst1q_f64(out + i, e0);
            vst1q_f64(out + i + 2, e1);
        }
        a0 = vaddq_f64(a0, e0);
        a1 = vaddq_f64(a1, e1);
    }
    for (; i + 2 <= n; i += 2) {
        const float64x2_t e = tensorplay::tpsleef::exp(vsubq_f64(vld1q_f64(x + i), vm));
        if constexpr (Store) vst1q_f64(out + i, e);
        a0 = vaddq_f64(a0, e);
    }
#endif
    double s = vaddvq_f64(vaddq_f64(a0, a1));
    for (; i < n; ++i) {
        const double e = std::exp(x[i] - m);
        if constexpr (Store) out[i] = e;
        s += e;
    }
    return s;
}

inline void row_scale_f64_neon(double* out, double inv, int64_t n) {
    const float64x2_t vi = vdupq_n_f64(inv);
    int64_t i = 0;
    for (; i + 4 <= n; i += 4) {
        vst1q_f64(out + i, vmulq_f64(vld1q_f64(out + i), vi));
        vst1q_f64(out + i + 2, vmulq_f64(vld1q_f64(out + i + 2), vi));
    }
    for (; i + 2 <= n; i += 2) vst1q_f64(out + i, vmulq_f64(vld1q_f64(out + i), vi));
    for (; i < n; ++i) out[i] *= inv;
}

inline void row_logmode_f64_neon(const double* x, double* out, double m, double lse, int64_t n) {
    const float64x2_t vm = vdupq_n_f64(m), vl = vdupq_n_f64(lse);
    int64_t i = 0;
    for (; i + 4 <= n; i += 4) {
        vst1q_f64(out + i, vsubq_f64(vsubq_f64(vld1q_f64(x + i), vm), vl));
        vst1q_f64(out + i + 2, vsubq_f64(vsubq_f64(vld1q_f64(x + i + 2), vm), vl));
    }
    for (; i + 2 <= n; i += 2) {
        vst1q_f64(out + i, vsubq_f64(vsubq_f64(vld1q_f64(x + i), vm), vl));
    }
    for (; i < n; ++i) out[i] = (x[i] - m) - lse;
}

#endif  // __x86_64__ / __aarch64__

}  // namespace softmax_row


static inline Tensor alloc_contiguous_cpu_softmax(const Tensor& like, DType dt) {
    const IntArrayRef sz = like.sizes();
    const size_t nbytes = static_cast<size_t>(like.numel()) * elementSize(dt);
    Storage storage(nbytes, getAllocator(DeviceType::CPU), Device(DeviceType::CPU));
    auto impl = make_intrusive<TensorImpl>(
        std::move(storage),
        std::vector<int64_t>(sz.begin(), sz.end()),
        dt);
    return Tensor(std::move(impl));
}

template <bool LogMode>
static Tensor softmax_fused_kernel_impl(const Tensor& self, int64_t dim, DType out_dtype,
                                        const Tensor* destination = nullptr) {
    // A 0-dim input holds one normalization unit: the softmax dim does not
    // exist on the scalar shape, so the value normalizes as a one-element
    // row (softmax answers 1, log-softmax 0) and the scalar shape returns.
    if (self.dim() == 0) {
        const int64_t d = dim < 0 ? dim + 1 : dim;
        if (d != 0) {
            TP_THROW(IndexError, format_dim_range(1, dim));
        }
        Tensor row = self.to(out_dtype).view({1});
        return softmax_fused_kernel_impl<LogMode>(row, 0, out_dtype).view({});
    }
    Tensor input_buf;
    const Tensor& input = (self.dtype() == out_dtype) ? self : (input_buf = self.to(out_dtype));
    int64_t d = dim < 0 ? dim + input.dim() : dim;
    if (d < 0 || d >= input.dim()) {
        TP_THROW(IndexError, format_dim_range(input.dim(), dim));
    }
    if (input.size(d) == 0) {
        // A normalization unit with no lane has no value to weigh, so there is
        // nothing to walk and no length to divide the row count by: the answer
        // is the empty payload the shape names.
        return destination != nullptr
            ? *destination
            : alloc_contiguous_cpu_softmax(input, out_dtype);
    }

    const bool is_contig = input.is_contiguous();
    bool innermost = is_contig && (d == input.dim() - 1);
    if (!innermost && is_contig) {
        // Strided softmax over contiguous rows of length `size` with stride
        // `stride` (the softmax dim is not last).  One streaming pass per row,
        // no transpose materialization.
        const int64_t size = input.size(d);
        const int64_t stride = input.stride(d);
        // The walk stores each row where it reads it, so a packed destination of
        // this shape is filled by the walk instead of receiving a copy of it.
        Tensor result = destination != nullptr
            ? *destination
            : alloc_contiguous_cpu_softmax(input, out_dtype);

        // Iterate rows as (a, b) with a in [0, before), b in [0, after);
        // row data lives at a*(size*stride) + b + k*stride.
        int64_t before = 1, after = 1;
        for (int64_t i = 0; i < d; ++i) before *= input.size(i);
        for (int64_t i = d + 1; i < input.dim(); ++i) after *= input.size(i);

        // The walk is compiled per CPU_CAPABILITY and the best tier is
        // picked at runtime: it reduces across the strided dimension while
        // the values of the inner dimension are handled several at a time.
        if (out_dtype == DType::Float32) {
            softmax_strided_f32_stub(DeviceType::CPU, input.data_ptr<float>(),
                                     result.data_ptr<float>(), size, stride,
                                     before, after, LogMode);
        } else {
            softmax_strided_f64_stub(DeviceType::CPU, input.data_ptr<double>(),
                                     result.data_ptr<double>(), size, stride,
                                     before, after, LogMode);
        }
        return result;
    }
    if (!innermost) {
        // Non-contiguous input: fall back to the transpose path.  A caller's
        // destination never reaches here -- it is offered only over a packed
        // input, and this branch is what a stepped input takes.
        Tensor t = input.transpose(d, -1);
        if (!t.is_contiguous()) t = t.contiguous();
        Tensor result = softmax_fused_kernel_impl<LogMode>(t, t.dim() - 1, out_dtype);
        return result.transpose(d, -1).contiguous();
    }

    Tensor result = destination != nullptr
        ? *destination
        : alloc_contiguous_cpu_softmax(input, out_dtype);
    int64_t rows = input.numel() / input.size(-1);
    int64_t size = input.size(-1);

    #define SOFTMAX_SCALAR_ROW(ctype) \
        const ctype* row = in + r * size; \
        ctype* orow = out + r * size; \
        ctype m = row[0]; \
        for (int64_t j = 1; j < size; ++j) m = std::max(m, row[j]); \
        ctype sum = ctype(0); \
        for (int64_t j = 0; j < size; ++j) { \
            ctype e = std::exp(row[j] - m); \
            if constexpr (!LogMode) orow[j] = e; \
            sum += e; \
        } \
        if constexpr (LogMode) { \
            ctype lse = std::log(sum); \
            for (int64_t j = 0; j < size; ++j) orow[j] = (row[j] - m) - lse; \
        } else { \
            ctype inv = ctype(1) / sum; \
            for (int64_t j = 0; j < size; ++j) orow[j] *= inv; \
        }

#if defined(__x86_64__)
    #define SOFTMAX_ROW_VEC(ns, suffix, ctype, row_, orow_) \
        { \
            ctype m = softmax_row::row_max_##suffix(row_, size); \
            ctype sum = softmax_row::row_expsum_##suffix<!LogMode>(row_, m, orow_, size); \
            if constexpr (LogMode) { \
                softmax_row::row_logmode_##suffix(row_, orow_, m, std::log(sum), size); \
            } else { \
                softmax_row::row_scale_##suffix(orow_, ctype(1) / sum, size); \
            } \
        }
#elif defined(__aarch64__)
    #define SOFTMAX_ROW_VEC_NEON(suffix, ctype, row_, orow_) \
        { \
            ctype m = softmax_row::row_max_##suffix(row_, size); \
            ctype sum = softmax_row::row_expsum_##suffix<!LogMode>(row_, m, orow_, size); \
            if constexpr (LogMode) { \
                softmax_row::row_logmode_##suffix(row_, orow_, m, std::log(sum), size); \
            } else { \
                softmax_row::row_scale_##suffix(orow_, ctype(1) / sum, size); \
            } \
        }
    #define SOFTMAX_ROW_VEC(ns, suffix, ctype, row_, orow_) \
        { (void)row_; (void)orow_; }
#else
    // No AVX vector rows on this architecture: the CASE macro's use512 /
    // use256 probes return false, so only the scalar row body is ever taken.
    // Bare block, not do/while: the call sites carry no trailing semicolon.
    #define SOFTMAX_ROW_VEC(ns, suffix, ctype, row_, orow_) \
        { (void)row_; (void)orow_; }
#endif

    // Process one row at a time so each row stays L1-resident across the
    // max, exp-sum, and final normalization/log-shift passes, and all
    // intra-op workers share the rows with no shared scratch buffers.
#if defined(__aarch64__)
    #define SOFTMAX_CASE(ctype, name, s512, s256, sneon, t512, t256) \
    case DType::name: { \
        const ctype* in = input.data_ptr<ctype>(); \
        ctype* out = result.data_ptr<ctype>(); \
        const int64_t row_grain = std::max<int64_t>(1, 1024 / std::max<int64_t>(size, 1)); \
        parallel_for(0, rows, row_grain, [&](int64_t begin, int64_t end) { \
            for (int64_t r = begin; r < end; ++r) { \
                const ctype* row = in + r * size; \
                ctype* orow = out + r * size; \
                if (size >= 4) { \
                    SOFTMAX_ROW_VEC_NEON(sneon, ctype, row, orow) \
                } else { \
                    SOFTMAX_SCALAR_ROW(ctype) \
                } \
            } \
        }); \
        break; \
    }
#else
    #define SOFTMAX_CASE(ctype, name, s512, s256, sneon, t512, t256) \
    case DType::name: { \
        const ctype* in = input.data_ptr<ctype>(); \
        ctype* out = result.data_ptr<ctype>(); \
        const bool use512 = vecunary::avx512_available(); \
        const bool use256 = vecunary::avx2_available(); \
        const int64_t row_grain = std::max<int64_t>(1, 1024 / std::max<int64_t>(size, 1)); \
        parallel_for(0, rows, row_grain, [&](int64_t begin, int64_t end) { \
            for (int64_t r = begin; r < end; ++r) { \
                const ctype* row = in + r * size; \
                ctype* orow = out + r * size; \
                if (use512 && size >= t512) { \
                    SOFTMAX_ROW_VEC(softmax_row, s512, ctype, row, orow) \
                } else if (use256 && size >= t256) { \
                    SOFTMAX_ROW_VEC(softmax_row, s256, ctype, row, orow) \
                } else { \
                    SOFTMAX_SCALAR_ROW(ctype) \
                } \
            } \
        }); \
        break; \
    }
#endif
    switch (out_dtype) {
#if defined(_M_X64)
        // The row walk is compiled per CPU_CAPABILITY in
        // SoftmaxRowKernelsImpl.cpp; the widths above are the GCC build's
        // per-function kernels and are compiled out here.
        case DType::Float32: {
            softmax_row_stub(DeviceType::CPU, input.data_ptr<float>(),
                             result.data_ptr<float>(), rows, size, LogMode,
                             static_cast<int>(DType::Float32));
            break;
        }
        case DType::Float64: {
            softmax_row_stub(DeviceType::CPU, input.data_ptr<double>(),
                             result.data_ptr<double>(), rows, size, LogMode,
                             static_cast<int>(DType::Float64));
            break;
        }
#else
        // A width that fills one vector already pays for the vector row: the
        // lane fold is a handful of register operations and the remainder is
        // still walked one element at a time, so the scalar body is only the
        // answer below a single vector.
        SOFTMAX_CASE(float, Float32, f32_512, f32_256, f32_neon, 16, 8)
        SOFTMAX_CASE(double, Float64, f64_512, f64_256, f64_neon, 8, 4)
#endif
        default: TP_THROW(TypeError, "softmax: unsupported dtype");
    }
    #undef SOFTMAX_CASE
    #ifdef SOFTMAX_ROW_VEC_NEON
    #undef SOFTMAX_ROW_VEC_NEON
    #endif
    #undef SOFTMAX_ROW_VEC
    #undef SOFTMAX_SCALAR_ROW
    return result;
}

// The width the answer comes in: the one that was asked for, or the input's own
// when it was not.  Whole numbers answer at single precision.
static DType softmax_answer_dtype(DType self_dtype, DType asked) {
    DType out_dtype = (asked != DType::Undefined) ? asked : self_dtype;
    if (isIntegralType(out_dtype)) out_dtype = DType::Float32;
    return out_dtype;
}

#if defined(__x86_64__)
// A packed input takes the reduced-width walk, which reads the elements in
// their own layout instead of passing over a single-precision copy first.  A
// normalization unit on the last axis walks rows; one that leaves eight
// packed columns per row walks a block of eight columns down the axis.  The
// logarithmic form keeps the shifted answer in single precision until it is
// written; the normalizing form keeps the exponentials there and writes the
// weighted answer.
template <bool LogMode>
static Tensor softmax_reduced_impl(const Tensor& self, int64_t dim,
                                   DType out_dtype) {
    const int64_t nd = self.dim();
    if (nd == 0 || !self.is_contiguous() || self.numel() == 0) return Tensor();
    const int64_t d = dim < 0 ? dim + nd : dim;
    if (d < 0 || d >= nd || self.size(d) < 8) return Tensor();
    const bool half_width = out_dtype == DType::Float16;
    if (half_width) {
        if (!vecunary::avx2_available() ||
            !tensorplay::cpu::vecreduced::f16c_available()) {
            return Tensor();
        }
    } else if (out_dtype != DType::BFloat16 || !vecunary::avx2_available()) {
        return Tensor();
    }
    int64_t inner = 1;
    for (int64_t i = d + 1; i < nd; ++i) inner *= self.size(i);
    if (d != nd - 1 && inner < 8) return Tensor();
    const int64_t size = self.size(d);
    const int64_t outer = self.numel() / (size * inner);
    Tensor result = Tensor::empty(
        static_cast<std::vector<int64_t>>(self.shape()), out_dtype,
        self.device());
    const uint16_t* in = half_width
        ? reinterpret_cast<const uint16_t*>(self.data_ptr<tensorplay::Half>())
        : reinterpret_cast<const uint16_t*>(
              self.data_ptr<tensorplay::BFloat16>());
    uint16_t* out = half_width
        ? reinterpret_cast<uint16_t*>(result.data_ptr<tensorplay::Half>())
        : reinterpret_cast<uint16_t*>(
              result.data_ptr<tensorplay::BFloat16>());
    if (d == nd - 1) {
        const int64_t row_grain = std::max<int64_t>(1, 16384 / std::max<int64_t>(size, 1));
        parallel_for(0, outer, row_grain, [&](int64_t b, int64_t e) {
            for (int64_t r = b; r < e; ++r) {
                if constexpr (LogMode) {
                    if (half_width) {
                        softmax_row::row_log_reduced_f16(in + r * size,
                                                         out + r * size, size);
                    } else {
                        softmax_row::row_log_reduced_bf16(in + r * size,
                                                          out + r * size, size);
                    }
                } else {
                    if (half_width) {
                        softmax_row::row_softmax_reduced_f16(in + r * size,
                                                             out + r * size, size);
                    } else {
                        softmax_row::row_softmax_reduced_bf16(in + r * size,
                                                              out + r * size, size);
                    }
                }
            }
        });
        return result;
    }
    // Blocks of packed columns, one block per unit of work.  A trailing block
    // wide enough for four vectors is walked four vectors at a time; a row
    // whose column count is not a multiple of the block leaves a remainder
    // that is still answered a vector at a time, by a later step covering the
    // last block, which writes the same answer the block before it wrote.
    const int v = inner >= 32 ? 4 : 1;
    const int64_t width = 8 * v;
    const int64_t full_blocks = inner / width;
    parallel_for(0, outer * full_blocks, 1, [&](int64_t b, int64_t e) {
        for (int64_t flat = b; flat < e; ++flat) {
            const int64_t o = flat / full_blocks;
            const int64_t c0 = (flat - o * full_blocks) * width;
            const int64_t base = o * size * inner + c0;
            if (half_width) {
                if (v == 4) {
                    softmax_row::col_softmax_reduced_f16<LogMode, 4>(
                        in + base, out + base, size, inner);
                } else {
                    softmax_row::col_softmax_reduced_f16<LogMode, 1>(
                        in + base, out + base, size, inner);
                }
            } else {
                if (v == 4) {
                    softmax_row::col_softmax_reduced_bf16<LogMode, 4>(
                        in + base, out + base, size, inner);
                } else {
                    softmax_row::col_softmax_reduced_bf16<LogMode, 1>(
                        in + base, out + base, size, inner);
                }
            }
        }
    });
    if (full_blocks * width < inner) {
        parallel_for(0, outer, 1, [&](int64_t b, int64_t e) {
            for (int64_t o = b; o < e; ++o) {
                const int64_t base = o * size * inner + (inner - width);
                if (half_width) {
                    if (v == 4) {
                        softmax_row::col_softmax_reduced_f16<LogMode, 4>(
                            in + base, out + base, size, inner);
                    } else {
                        softmax_row::col_softmax_reduced_f16<LogMode, 1>(
                            in + base, out + base, size, inner);
                    }
                } else {
                    if (v == 4) {
                        softmax_row::col_softmax_reduced_bf16<LogMode, 4>(
                            in + base, out + base, size, inner);
                    } else {
                        softmax_row::col_softmax_reduced_bf16<LogMode, 1>(
                            in + base, out + base, size, inner);
                    }
                }
            }
        });
    }
    return result;
}
#endif

Tensor softmax_kernel(const Tensor& self, int64_t dim, DType dtype) {
    const DType out_dtype = softmax_answer_dtype(self.dtype(), dtype);
    if (isReducedFloatingType(out_dtype)) {
#if defined(__x86_64__)
        Tensor fast = softmax_reduced_impl<false>(self, dim, out_dtype);
        if (fast.defined()) return fast;
#endif
        return softmax_fused_kernel_impl<false>(self, dim, DType::Float32).to(out_dtype);
    }
    return softmax_fused_kernel_impl<false>(self, dim, out_dtype);
}

Tensor log_softmax_kernel(const Tensor& self, int64_t dim, DType dtype) {
    const DType out_dtype = softmax_answer_dtype(self.dtype(), dtype);
    if (isReducedFloatingType(out_dtype)) {
#if defined(__x86_64__)
        Tensor fast = softmax_reduced_impl<true>(self, dim, out_dtype);
        if (fast.defined()) return fast;
#endif
        return softmax_fused_kernel_impl<true>(self, dim, DType::Float32).to(out_dtype);
    }
    return softmax_fused_kernel_impl<true>(self, dim, out_dtype);
}

// Whether two tensors are filled from separate blocks of storage.
static bool stored_apart(const Tensor& first, const Tensor& second) {
    const auto& first_impl = first.unsafeGetTensorImpl();
    const auto& second_impl = second.unsafeGetTensorImpl();
    if (!first_impl || !second_impl) return false;
    const auto& first_storage = first_impl->storage();
    const auto& second_storage = second_impl->storage();
    return first_storage.defined() && second_storage.defined() &&
           first_storage.data() != second_storage.data();
}

// Whether the row walk can answer into a tensor the caller holds.  The walk reads
// a packed input and stores at the offsets it read them from, so the destination
// has to be packed with the answer's own shape and width -- which the widths kept
// below single precision are not, since those are computed wide and narrowed
// afterwards.  Where the input is the destination's own block, the plain walk may
// take it (an element is read before it is stored) but the logarithmic one may
// not: it reads every element of a row again after the exponentials were stored
// over them.
static bool softmax_destination_takes(const Tensor& self, DType want,
                                     const Tensor& out, bool log_mode) {
    if (self.dim() == 0 || !self.is_contiguous() ||
        isReducedFloatingType(want)) {
        return false;
    }
    const auto shape = static_cast<std::vector<int64_t>>(self.shape());
    if (!destination_takes(out, self.device(), want, shape) ||
        !out.is_contiguous()) {
        return false;
    }
    if (want != self.dtype()) {
        // The walk reads a copy made for these operands, so nothing it reads is
        // ever a byte of the destination.
        return true;
    }
    return log_mode ? stored_apart(self, out)
                    : read_while_write_is_safe(self, out);
}

// The map with its width settled, taken by the walk wherever the destination the
// caller holds is one it can walk, and handed over afterwards wherever it is not.
template <bool LogMode>
Tensor& softmax_out_into(const Tensor& self, int64_t dim, DType asked, Tensor& out) {
    const DType want = softmax_answer_dtype(self.dtype(), asked);
    if (!isReducedFloatingType(want) &&
        softmax_destination_takes(self, want, out, LogMode)) {
        softmax_fused_kernel_impl<LogMode>(self, dim, want, &out);
        return out;
    }
    if (isReducedFloatingType(want) && out.dtype() == want) {
        // The walk runs wide and the answer comes narrow: let the destination take
        // that narrowing directly, rather than meeting a copy of a tensor the map
        // narrowed for it.
        return write_out(out,
                         softmax_fused_kernel_impl<LogMode>(self, dim, DType::Float32));
    }
    return write_out(out, LogMode ? log_softmax_kernel(self, dim, asked)
                                  : softmax_kernel(self, dim, asked));
}

Tensor& softmax_out_kernel(const Tensor& self, int64_t dim, bool half_to_float,
                          Tensor& out) {
    if (half_to_float) {
        TP_THROW(RuntimeError,
                 "softmax with half to float conversion is not supported on CPU");
    }
    return softmax_out_into<false>(self, dim, self.dtype(), out);
}

Tensor& log_softmax_out_kernel(const Tensor& self, int64_t dim, bool half_to_float,
                              Tensor& out) {
    if (half_to_float) {
        TP_THROW(RuntimeError,
                 "log_softmax with half to float conversion is not supported on CPU");
    }
    return softmax_out_into<true>(self, dim, self.dtype(), out);
}

Tensor& softmax_int_out_kernel(const Tensor& self, int64_t dim,
                              std::optional<DType> dtype, Tensor& out) {
    return softmax_out_into<false>(self, dim, dtype.value_or(DType::Undefined), out);
}

Tensor& log_softmax_int_out_kernel(const Tensor& self, int64_t dim,
                                  std::optional<DType> dtype, Tensor& out) {
    return softmax_out_into<true>(self, dim, dtype.value_or(DType::Undefined), out);
}

// Dtype for an elementwise op between a tensor and a 0-dim operand created
// from a Python scalar: the placeholder side does not widen the result, it
// adopts the tensor side's dtype. A floating scalar acting on an integer
// tensor still promotes to Float32, a complex scalar to ComplexFloat.

TENSORPLAY_LIBRARY_IMPL(CPU, PointwiseSoftmax) {
    m.impl("softmax", softmax_kernel);
    m.impl("log_softmax", log_softmax_kernel);
    m.impl("_softmax.out", softmax_out_kernel);
    m.impl("_log_softmax.out", log_softmax_out_kernel);
    m.impl("softmax.int_out", softmax_int_out_kernel);
    m.impl("log_softmax.int_out", log_softmax_int_out_kernel);
}

} // namespace cpu
} // namespace tensorplay
