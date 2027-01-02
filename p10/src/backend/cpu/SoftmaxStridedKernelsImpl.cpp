// The softmax over a dimension that is not the last one.
//
// The reduced dimension is walked one row at a time and the values of the
// inner dimension are handled several at a time, the same shape the
// reference runtime walks.  The walk is written against the vector layer, so
// every CPU_CAPABILITY tier brings its own width and its own exponentials;
// DispatchStub picks the best registered tier at runtime.
// See p10/CMakeLists.txt Note [CPU_CAPABILITY namespace] and DispatchStub.h.

#include "cpu/SoftmaxStridedKernels.h"
#include "Parallel.h"
#include "cpu/vec/vec.h"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <limits>
#if defined(CPU_CAPABILITY_AVX512) || defined(CPU_CAPABILITY_AVX2)
#include <immintrin.h>
#elif defined(__aarch64__) && \
      !(defined(CPU_CAPABILITY_SVE256) || defined(CPU_CAPABILITY_SVE128))
#include <arm_neon.h>
#endif

namespace tensorplay {
namespace cpu {
namespace {
using namespace vec;
// parallel_for / GRAIN_SIZE moved under tensorplay::parallel.
using namespace tensorplay::parallel;

#if defined(CPU_CAPABILITY_AVX512)
// Fast NaN-safe exp(z) for non-positive z = x - max <= 0 (max rel err < 5e-7,
// exact exp(0) == 1.0f, exact exp(-inf) == 0.0f, exact NaN propagation).
static inline __m512 fast_exp_nonpos_f32_512(__m512 z) {
    const __m512 lo = _mm512_set1_ps(-87.33654475f);
    // In x86 VMAXPS(lo, z), if z is NaN it returns z (src2), preserving NaN.
    const __m512 x = _mm512_max_ps(lo, z);
    const __m512 log2e = _mm512_set1_ps(1.44269504088896341f);
    const __m512 n = _mm512_roundscale_ps(
        _mm512_mul_ps(x, log2e), _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC);
    const __m512 r = _mm512_fmadd_ps(n, _mm512_set1_ps(-0.693145751953125f), x);
    const __m512 r2 = _mm512_fmadd_ps(n, _mm512_set1_ps(-1.428606765330187e-6f), r);
    __m512 p = _mm512_set1_ps(1.9875691500e-4f);
    p = _mm512_fmadd_ps(p, r2, _mm512_set1_ps(1.3981999507e-3f));
    p = _mm512_fmadd_ps(p, r2, _mm512_set1_ps(8.3334519073e-3f));
    p = _mm512_fmadd_ps(p, r2, _mm512_set1_ps(4.1665795894e-2f));
    p = _mm512_fmadd_ps(p, r2, _mm512_set1_ps(1.6666665459e-1f));
    p = _mm512_fmadd_ps(p, r2, _mm512_set1_ps(5.0000001201e-1f));
    p = _mm512_fmadd_ps(p, _mm512_mul_ps(r2, r2), _mm512_add_ps(r2, _mm512_set1_ps(1.0f)));
    const __m512i ni = _mm512_cvtps_epi32(n);
    const __m512 pow2n = _mm512_castsi512_ps(
        _mm512_slli_epi32(_mm512_add_epi32(ni, _mm512_set1_epi32(127)), 23));
    __m512 res = _mm512_mul_ps(p, pow2n);
    const __mmask16 underflow = _mm512_cmp_ps_mask(z, lo, _CMP_LT_OQ);
    const __mmask16 is_nan = _mm512_cmp_ps_mask(z, z, _CMP_UNORD_Q);
    res = _mm512_mask_mov_ps(res, underflow, _mm512_setzero_ps());
    return _mm512_mask_mov_ps(res, is_nan, z);
}

static inline __m512 max_nan_prop_f32_512(__m512 a, __m512 b) {
    // VMAXPS(b, a) returns a if a is NaN, else if b is NaN returns a -- so also
    // merge NaN from b via _CMP_UNORD_Q.
    const __m512 m = _mm512_max_ps(b, a);
    return _mm512_mask_mov_ps(m, _mm512_cmp_ps_mask(b, b, _CMP_UNORD_Q), b);
}

static inline void strided_f32_unit_avx512(
        const float* base, float* obase,
        int64_t size, int64_t stride, int64_t count, bool log_mode) {
    if (count == 32) {
        __m512 m0 = _mm512_loadu_ps(base);
        __m512 m1 = _mm512_loadu_ps(base + 16);
        for (int64_t k = 1; k < size; ++k) {
            const float* row = base + k * stride;
            m0 = max_nan_prop_f32_512(m0, _mm512_loadu_ps(row));
            m1 = max_nan_prop_f32_512(m1, _mm512_loadu_ps(row + 16));
        }
        __m512 s0 = _mm512_setzero_ps(), s1 = _mm512_setzero_ps();
        if (!log_mode && size <= 32) {
            alignas(64) float tmp[32 * 32];
            for (int64_t k = 0; k < size; ++k) {
                const float* row = base + k * stride;
                const __m512 e0 = fast_exp_nonpos_f32_512(_mm512_sub_ps(_mm512_loadu_ps(row), m0));
                const __m512 e1 = fast_exp_nonpos_f32_512(_mm512_sub_ps(_mm512_loadu_ps(row + 16), m1));
                s0 = _mm512_add_ps(s0, e0);
                s1 = _mm512_add_ps(s1, e1);
                _mm512_store_ps(tmp + k * 32, e0);
                _mm512_store_ps(tmp + k * 32 + 16, e1);
            }
            const __m512 i0 = _mm512_div_ps(_mm512_set1_ps(1.0f), s0);
            const __m512 i1 = _mm512_div_ps(_mm512_set1_ps(1.0f), s1);
            for (int64_t k = 0; k < size; ++k) {
                float* drow = obase + k * stride;
                _mm512_storeu_ps(drow,      _mm512_mul_ps(_mm512_load_ps(tmp + k * 32), i0));
                _mm512_storeu_ps(drow + 16, _mm512_mul_ps(_mm512_load_ps(tmp + k * 32 + 16), i1));
            }
            return;
        }
        for (int64_t k = 0; k < size; ++k) {
            const float* row = base + k * stride;
            const __m512 e0 = fast_exp_nonpos_f32_512(_mm512_sub_ps(_mm512_loadu_ps(row), m0));
            const __m512 e1 = fast_exp_nonpos_f32_512(_mm512_sub_ps(_mm512_loadu_ps(row + 16), m1));
            s0 = _mm512_add_ps(s0, e0);
            s1 = _mm512_add_ps(s1, e1);
            if (!log_mode) {
                _mm512_storeu_ps(obase + k * stride, e0);
                _mm512_storeu_ps(obase + k * stride + 16, e1);
            }
        }
        if (log_mode) {
            alignas(64) float b0[16], b1[16];
            _mm512_store_ps(b0, s0);
            _mm512_store_ps(b1, s1);
            for (int l = 0; l < 16; ++l) { b0[l] = std::log(b0[l]); b1[l] = std::log(b1[l]); }
            const __m512 l0 = _mm512_load_ps(b0), l1 = _mm512_load_ps(b1);
            for (int64_t k = 0; k < size; ++k) {
                const float* row = base + k * stride;
                _mm512_storeu_ps(obase + k * stride,      _mm512_sub_ps(_mm512_sub_ps(_mm512_loadu_ps(row), m0), l0));
                _mm512_storeu_ps(obase + k * stride + 16, _mm512_sub_ps(_mm512_sub_ps(_mm512_loadu_ps(row + 16), m1), l1));
            }
        } else {
            const __m512 i0 = _mm512_div_ps(_mm512_set1_ps(1.0f), s0);
            const __m512 i1 = _mm512_div_ps(_mm512_set1_ps(1.0f), s1);
            for (int64_t k = 0; k < size; ++k) {
                float* drow = obase + k * stride;
                _mm512_storeu_ps(drow,      _mm512_mul_ps(_mm512_loadu_ps(drow), i0));
                _mm512_storeu_ps(drow + 16, _mm512_mul_ps(_mm512_loadu_ps(drow + 16), i1));
            }
        }
        return;
    }
    // 1..31 elements: process up to 2 masked 16-lane AVX-512 vectors with ZERO scalar exp!
    for (int64_t off = 0; off < count; off += 16) {
        const int64_t rem = std::min<int64_t>(16, count - off);
        const __mmask16 km = (rem == 16) ? static_cast<__mmask16>(0xFFFFu)
                                         : static_cast<__mmask16>((1u << rem) - 1u);
        const float* pb = base + off;
        float* po = obase + off;
        __m512 m0 = _mm512_maskz_loadu_ps(km, pb);
        for (int64_t k = 1; k < size; ++k) {
            m0 = max_nan_prop_f32_512(m0, _mm512_maskz_loadu_ps(km, pb + k * stride));
        }
        __m512 s0 = _mm512_setzero_ps();
        if (!log_mode && size <= 32) {
            alignas(64) float tmp[32 * 16];
            for (int64_t k = 0; k < size; ++k) {
                const __m512 e0 = fast_exp_nonpos_f32_512(_mm512_sub_ps(_mm512_maskz_loadu_ps(km, pb + k * stride), m0));
                s0 = _mm512_add_ps(s0, e0);
                _mm512_store_ps(tmp + k * 16, e0);
            }
            const __m512 i0 = _mm512_div_ps(_mm512_set1_ps(1.0f), s0);
            for (int64_t k = 0; k < size; ++k) {
                _mm512_mask_storeu_ps(po + k * stride, km, _mm512_mul_ps(_mm512_load_ps(tmp + k * 16), i0));
            }
        } else {
            for (int64_t k = 0; k < size; ++k) {
                const __m512 e0 = fast_exp_nonpos_f32_512(_mm512_sub_ps(_mm512_maskz_loadu_ps(km, pb + k * stride), m0));
                s0 = _mm512_add_ps(s0, e0);
                if (!log_mode) _mm512_mask_storeu_ps(po + k * stride, km, e0);
            }
            if (log_mode) {
                alignas(64) float b0[16];
                _mm512_store_ps(b0, s0);
                for (int64_t l = 0; l < rem; ++l) b0[l] = std::log(b0[l]);
                const __m512 l0 = _mm512_load_ps(b0);
                for (int64_t k = 0; k < size; ++k) {
                    _mm512_mask_storeu_ps(po + k * stride, km,
                        _mm512_sub_ps(_mm512_sub_ps(_mm512_maskz_loadu_ps(km, pb + k * stride), m0), l0));
                }
            } else {
                const __m512 i0 = _mm512_div_ps(_mm512_set1_ps(1.0f), s0);
                for (int64_t k = 0; k < size; ++k) {
                    float* drow = po + k * stride;
                    _mm512_mask_storeu_ps(drow, km, _mm512_mul_ps(_mm512_maskz_loadu_ps(km, drow), i0));
                }
            }
        }
    }
}
#elif defined(CPU_CAPABILITY_AVX2)
static inline __m256 fast_exp_nonpos_f32_256(__m256 z) {
    const __m256 lo = _mm256_set1_ps(-87.33654475f);
    const __m256 x = _mm256_max_ps(lo, z);
    const __m256 log2e = _mm256_set1_ps(1.44269504088896341f);
    const __m256 n = _mm256_round_ps(
        _mm256_mul_ps(x, log2e), _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC);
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
    const __m256 raw = _mm256_mul_ps(p, pow2n);
    const __m256 underflow = _mm256_cmp_ps(z, lo, _CMP_LT_OQ);
    const __m256 res = _mm256_andnot_ps(underflow, raw);
    return _mm256_blendv_ps(res, z, _mm256_cmp_ps(z, z, _CMP_UNORD_Q));
}

static inline __m256 max_nan_prop_f32_256(__m256 a, __m256 b) {
    return _mm256_blendv_ps(_mm256_max_ps(b, a), b, _mm256_cmp_ps(b, b, _CMP_UNORD_Q));
}

static inline void strided_f32_unit_avx2(
        const float* base, float* obase,
        int64_t size, int64_t stride, int64_t count, bool log_mode) {
    if (count == 16) {
        __m256 m0 = _mm256_loadu_ps(base);
        __m256 m1 = _mm256_loadu_ps(base + 8);
        for (int64_t k = 1; k < size; ++k) {
            const float* row = base + k * stride;
            m0 = max_nan_prop_f32_256(m0, _mm256_loadu_ps(row));
            m1 = max_nan_prop_f32_256(m1, _mm256_loadu_ps(row + 8));
        }
        __m256 s0 = _mm256_setzero_ps(), s1 = _mm256_setzero_ps();
        if (!log_mode && size <= 32) {
            alignas(32) float tmp[32 * 16];
            for (int64_t k = 0; k < size; ++k) {
                const float* row = base + k * stride;
                const __m256 e0 = fast_exp_nonpos_f32_256(_mm256_sub_ps(_mm256_loadu_ps(row), m0));
                const __m256 e1 = fast_exp_nonpos_f32_256(_mm256_sub_ps(_mm256_loadu_ps(row + 8), m1));
                s0 = _mm256_add_ps(s0, e0);
                s1 = _mm256_add_ps(s1, e1);
                _mm256_store_ps(tmp + k * 16, e0);
                _mm256_store_ps(tmp + k * 16 + 8, e1);
            }
            const __m256 i0 = _mm256_div_ps(_mm256_set1_ps(1.0f), s0);
            const __m256 i1 = _mm256_div_ps(_mm256_set1_ps(1.0f), s1);
            for (int64_t k = 0; k < size; ++k) {
                float* drow = obase + k * stride;
                _mm256_storeu_ps(drow,     _mm256_mul_ps(_mm256_load_ps(tmp + k * 16), i0));
                _mm256_storeu_ps(drow + 8, _mm256_mul_ps(_mm256_load_ps(tmp + k * 16 + 8), i1));
            }
            return;
        }
        for (int64_t k = 0; k < size; ++k) {
            const float* row = base + k * stride;
            const __m256 e0 = fast_exp_nonpos_f32_256(_mm256_sub_ps(_mm256_loadu_ps(row), m0));
            const __m256 e1 = fast_exp_nonpos_f32_256(_mm256_sub_ps(_mm256_loadu_ps(row + 8), m1));
            s0 = _mm256_add_ps(s0, e0);
            s1 = _mm256_add_ps(s1, e1);
            if (!log_mode) {
                _mm256_storeu_ps(obase + k * stride, e0);
                _mm256_storeu_ps(obase + k * stride + 8, e1);
            }
        }
        if (log_mode) {
            alignas(32) float b0[8], b1[8];
            _mm256_store_ps(b0, s0);
            _mm256_store_ps(b1, s1);
            for (int l = 0; l < 8; ++l) { b0[l] = std::log(b0[l]); b1[l] = std::log(b1[l]); }
            const __m256 l0 = _mm256_load_ps(b0), l1 = _mm256_load_ps(b1);
            for (int64_t k = 0; k < size; ++k) {
                const float* row = base + k * stride;
                _mm256_storeu_ps(obase + k * stride,     _mm256_sub_ps(_mm256_sub_ps(_mm256_loadu_ps(row), m0), l0));
                _mm256_storeu_ps(obase + k * stride + 8, _mm256_sub_ps(_mm256_sub_ps(_mm256_loadu_ps(row + 8), m1), l1));
            }
        } else {
            const __m256 i0 = _mm256_div_ps(_mm256_set1_ps(1.0f), s0);
            const __m256 i1 = _mm256_div_ps(_mm256_set1_ps(1.0f), s1);
            for (int64_t k = 0; k < size; ++k) {
                float* drow = obase + k * stride;
                _mm256_storeu_ps(drow,     _mm256_mul_ps(_mm256_loadu_ps(drow), i0));
                _mm256_storeu_ps(drow + 8, _mm256_mul_ps(_mm256_loadu_ps(drow + 8), i1));
            }
        }
        return;
    }
    int64_t off = 0;
    if (count >= 8) {
        __m256 m0 = _mm256_loadu_ps(base);
        for (int64_t k = 1; k < size; ++k) m0 = max_nan_prop_f32_256(m0, _mm256_loadu_ps(base + k * stride));
        __m256 s0 = _mm256_setzero_ps();
        for (int64_t k = 0; k < size; ++k) {
            const __m256 e0 = fast_exp_nonpos_f32_256(_mm256_sub_ps(_mm256_loadu_ps(base + k * stride), m0));
            s0 = _mm256_add_ps(s0, e0);
            if (!log_mode) _mm256_storeu_ps(obase + k * stride, e0);
        }
        if (log_mode) {
            alignas(32) float b0[8];
            _mm256_store_ps(b0, s0);
            for (int l = 0; l < 8; ++l) b0[l] = std::log(b0[l]);
            const __m256 l0 = _mm256_load_ps(b0);
            for (int64_t k = 0; k < size; ++k)
                _mm256_storeu_ps(obase + k * stride, _mm256_sub_ps(_mm256_sub_ps(_mm256_loadu_ps(base + k * stride), m0), l0));
        } else {
            const __m256 i0 = _mm256_div_ps(_mm256_set1_ps(1.0f), s0);
            for (int64_t k = 0; k < size; ++k)
                _mm256_storeu_ps(obase + k * stride, _mm256_mul_ps(_mm256_loadu_ps(obase + k * stride), i0));
        }
        off = 8;
    }
    for (int64_t j = off; j < count; ++j) {
        const float* col = base + j;
        float* ocol = obase + j;
        float m = col[0];
        for (int64_t k = 1; k < size; ++k) {
            const float v = col[k * stride];
            m = (v > m || std::isnan(v)) ? v : m;
        }
        float sum = 0.0f;
        for (int64_t k = 0; k < size; ++k) {
            const float e = std::exp(col[k * stride] - m);
            if (!log_mode) ocol[k * stride] = e;
            sum += e;
        }
        if (log_mode) {
            const float lse = std::log(sum);
            for (int64_t k = 0; k < size; ++k) ocol[k * stride] = (col[k * stride] - m) - lse;
        } else {
            const float inv = 1.0f / sum;
            for (int64_t k = 0; k < size; ++k) ocol[k * stride] *= inv;
        }
    }
}
#elif defined(__aarch64__) && \
      !(defined(CPU_CAPABILITY_SVE256) || defined(CPU_CAPABILITY_SVE128))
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

static inline void strided_f32_unit_neon(
        const float* base, float* obase,
        int64_t size, int64_t stride, int64_t count, bool log_mode) {
    if (count == 8) {
        float32x4_t m0 = vld1q_f32(base);
        float32x4_t m1 = vld1q_f32(base + 4);
        for (int64_t k = 1; k < size; ++k) {
            const float* row = base + k * stride;
            m0 = vmaxq_f32(m0, vld1q_f32(row));
            m1 = vmaxq_f32(m1, vld1q_f32(row + 4));
        }
        float32x4_t s0 = vdupq_n_f32(0.0f), s1 = s0;
        if (!log_mode && size <= 32) {
            alignas(16) float tmp[32 * 8];
            for (int64_t k = 0; k < size; ++k) {
                const float* row = base + k * stride;
                const float32x4_t e0 = fast_exp_nonpos_f32_neon(vsubq_f32(vld1q_f32(row), m0));
                const float32x4_t e1 = fast_exp_nonpos_f32_neon(vsubq_f32(vld1q_f32(row + 4), m1));
                s0 = vaddq_f32(s0, e0);
                s1 = vaddq_f32(s1, e1);
                vst1q_f32(tmp + k * 8, e0);
                vst1q_f32(tmp + k * 8 + 4, e1);
            }
            const float32x4_t i0 = vdivq_f32(vdupq_n_f32(1.0f), s0);
            const float32x4_t i1 = vdivq_f32(vdupq_n_f32(1.0f), s1);
            for (int64_t k = 0; k < size; ++k) {
                float* drow = obase + k * stride;
                vst1q_f32(drow,     vmulq_f32(vld1q_f32(tmp + k * 8), i0));
                vst1q_f32(drow + 4, vmulq_f32(vld1q_f32(tmp + k * 8 + 4), i1));
            }
            return;
        }
        for (int64_t k = 0; k < size; ++k) {
            const float* row = base + k * stride;
            const float32x4_t e0 = fast_exp_nonpos_f32_neon(vsubq_f32(vld1q_f32(row), m0));
            const float32x4_t e1 = fast_exp_nonpos_f32_neon(vsubq_f32(vld1q_f32(row + 4), m1));
            s0 = vaddq_f32(s0, e0);
            s1 = vaddq_f32(s1, e1);
            if (!log_mode) {
                vst1q_f32(obase + k * stride, e0);
                vst1q_f32(obase + k * stride + 4, e1);
            }
        }
        if (log_mode) {
            alignas(16) float b0[4], b1[4];
            vst1q_f32(b0, s0);
            vst1q_f32(b1, s1);
            for (int l = 0; l < 4; ++l) { b0[l] = std::log(b0[l]); b1[l] = std::log(b1[l]); }
            const float32x4_t l0 = vld1q_f32(b0), l1 = vld1q_f32(b1);
            for (int64_t k = 0; k < size; ++k) {
                const float* row = base + k * stride;
                vst1q_f32(obase + k * stride,     vsubq_f32(vsubq_f32(vld1q_f32(row), m0), l0));
                vst1q_f32(obase + k * stride + 4, vsubq_f32(vsubq_f32(vld1q_f32(row + 4), m1), l1));
            }
        } else {
            const float32x4_t i0 = vdivq_f32(vdupq_n_f32(1.0f), s0);
            const float32x4_t i1 = vdivq_f32(vdupq_n_f32(1.0f), s1);
            for (int64_t k = 0; k < size; ++k) {
                float* drow = obase + k * stride;
                vst1q_f32(drow,     vmulq_f32(vld1q_f32(drow), i0));
                vst1q_f32(drow + 4, vmulq_f32(vld1q_f32(drow + 4), i1));
            }
        }
        return;
    }
    int64_t off = 0;
    if (count >= 4) {
        float32x4_t m0 = vld1q_f32(base);
        for (int64_t k = 1; k < size; ++k) m0 = vmaxq_f32(m0, vld1q_f32(base + k * stride));
        float32x4_t s0 = vdupq_n_f32(0.0f);
        for (int64_t k = 0; k < size; ++k) {
            const float32x4_t e0 = fast_exp_nonpos_f32_neon(vsubq_f32(vld1q_f32(base + k * stride), m0));
            s0 = vaddq_f32(s0, e0);
            if (!log_mode) vst1q_f32(obase + k * stride, e0);
        }
        if (log_mode) {
            alignas(16) float b0[4];
            vst1q_f32(b0, s0);
            for (int l = 0; l < 4; ++l) b0[l] = std::log(b0[l]);
            const float32x4_t l0 = vld1q_f32(b0);
            for (int64_t k = 0; k < size; ++k)
                vst1q_f32(obase + k * stride, vsubq_f32(vsubq_f32(vld1q_f32(base + k * stride), m0), l0));
        } else {
            const float32x4_t i0 = vdivq_f32(vdupq_n_f32(1.0f), s0);
            for (int64_t k = 0; k < size; ++k)
                vst1q_f32(obase + k * stride, vmulq_f32(vld1q_f32(obase + k * stride), i0));
        }
        off = 4;
    }
    for (int64_t j = off; j < count; ++j) {
        const float* col = base + j;
        float* ocol = obase + j;
        float m = col[0];
        for (int64_t k = 1; k < size; ++k) {
            const float v = col[k * stride];
            m = (v > m || std::isnan(v)) ? v : m;
        }
        float sum = 0.0f;
        for (int64_t k = 0; k < size; ++k) {
            const float e = std::exp(col[k * stride] - m);
            if (!log_mode) ocol[k * stride] = e;
            sum += e;
        }
        if (log_mode) {
            const float lse = std::log(sum);
            for (int64_t k = 0; k < size; ++k) ocol[k * stride] = (col[k * stride] - m) - lse;
        } else {
            const float inv = 1.0f / sum;
            for (int64_t k = 0; k < size; ++k) ocol[k * stride] *= inv;
        }
    }
}
#endif

// One unit of the walk: the values of two vectors of the inner dimension,
// reduced across the strided dimension.  A unit covers a cache line, so the
// rows of the reduced dimension are read once.
template <typename T, typename V>
void strided_unit(const T* base, T* obase, int64_t size, int64_t stride,
                  bool log_mode) {
    const int64_t lanes = V::size();
    V m0 = V::loadu(base);
    V m1 = V::loadu(base + lanes);
    for (int64_t k = 1; k < size; ++k) {
        const T* row = base + k * stride;
        m0 = vec::maximum(m0, V::loadu(row));
        m1 = vec::maximum(m1, V::loadu(row + lanes));
    }
    V s0(T(0));
    V s1(T(0));
    for (int64_t k = 0; k < size; ++k) {
        const T* row = base + k * stride;
        const V e0 = (V::loadu(row) - m0).exp();
        const V e1 = (V::loadu(row + lanes) - m1).exp();
        s0 = s0 + e0;
        s1 = s1 + e1;
        if (!log_mode) {
            e0.store(obase + k * stride);
            e1.store(obase + k * stride + lanes);
        }
    }
    if (log_mode) {
        // The logarithmic form answers from the row itself, so the
        // exponentials are not stored on the way.
        alignas(64) T b0[V::size()];
        alignas(64) T b1[V::size()];
        s0.store(b0);
        s1.store(b1);
        for (int64_t l = 0; l < V::size(); ++l) {
            b0[l] = std::log(b0[l]);
            b1[l] = std::log(b1[l]);
        }
        const V l0 = V::loadu(b0);
        const V l1 = V::loadu(b1);
        for (int64_t k = 0; k < size; ++k) {
            const T* row = base + k * stride;
            (V::loadu(row) - m0 - l0).store(obase + k * stride);
            (V::loadu(row + lanes) - m1 - l1).store(obase + k * stride + lanes);
        }
    } else {
        const V i0 = V(T(1)) / s0;
        const V i1 = V(T(1)) / s1;
        for (int64_t k = 0; k < size; ++k) {
            T* drow = obase + k * stride;
            (V::loadu(drow) * i0).store(drow);
            (V::loadu(drow + lanes) * i1).store(drow + lanes);
        }
    }
}

// The values that do not fill a unit are walked on their own.  Each of them
// is a column of the reduced dimension, reduced on its own.
template <typename T>
void strided_tail(const T* src, T* dst, int64_t size, int64_t stride,
                  int64_t before, int64_t offset, int64_t count,
                  bool log_mode) {
    parallel_for(0, before * count, 1, [&](int64_t ub, int64_t ue) {
        for (int64_t u = ub; u < ue; ++u) {
            const int64_t a = u / count;
            const int64_t j = u - a * count;
            const T* col = src + a * size * stride + offset + j;
            T* ocol = dst + a * size * stride + offset + j;
            T m = col[0];
            for (int64_t k = 1; k < size; ++k) {
                const T v = col[k * stride];
                m = (v > m || std::isnan(v)) ? v : m;
            }
            T sum = T(0);
            for (int64_t k = 0; k < size; ++k) {
                const T e = std::exp(col[k * stride] - m);
                if (!log_mode) ocol[k * stride] = e;
                sum += e;
            }
            if (log_mode) {
                const T lse = std::log(sum);
                for (int64_t k = 0; k < size; ++k) {
                    ocol[k * stride] = (col[k * stride] - m) - lse;
                }
            } else {
                const T inv = T(1) / sum;
                for (int64_t k = 0; k < size; ++k) ocol[k * stride] *= inv;
            }
        }
    });
}

template <typename T, typename V>
void softmax_strided_walk(const T* src, T* dst, int64_t size, int64_t stride,
                          int64_t before, int64_t after, bool log_mode) {
    const int64_t lanes = 2 * V::size();
    if (after < lanes) {
        strided_tail(src, dst, size, stride, before, 0, after, log_mode);
        return;
    }
    const int64_t nblk = after / lanes;
    parallel_for(0, before * nblk, 1, [&](int64_t ub, int64_t ue) {
        for (int64_t u = ub; u < ue; ++u) {
            const int64_t a = u / nblk;
            const int64_t iv0 = (u - a * nblk) * lanes;
            strided_unit<T, V>(src + a * size * stride + iv0,
                               dst + a * size * stride + iv0,
                               size, stride, log_mode);
        }
    });
    const int64_t rest = after - nblk * lanes;
    if (rest > 0) {
        strided_tail(src, dst, size, stride, before, nblk * lanes, rest,
                     log_mode);
    }
}

void softmax_strided_f32_impl(const float* src, float* dst, int64_t size,
                              int64_t stride, int64_t before, int64_t after,
                              bool log_mode) {
#if defined(CPU_CAPABILITY_AVX512)
    constexpr int64_t kTile = 32;
    const int64_t ntiles = (after + kTile - 1) / kTile;
    const int64_t total = before * ntiles;
    auto run = [&](int64_t ub, int64_t ue) {
        for (int64_t u = ub; u < ue; ++u) {
            const int64_t a = u / ntiles;
            const int64_t iv0 = (u - a * ntiles) * kTile;
            const int64_t cnt = std::min<int64_t>(kTile, after - iv0);
            strided_f32_unit_avx512(src + a * size * stride + iv0,
                                    dst + a * size * stride + iv0,
                                    size, stride, cnt, log_mode);
        }
    };
    if (before * size * after <= 4096) run(0, total);
    else parallel_for(0, total, 1, run);
#elif defined(CPU_CAPABILITY_AVX2)
    constexpr int64_t kTile = 16;
    const int64_t ntiles = (after + kTile - 1) / kTile;
    const int64_t total = before * ntiles;
    auto run = [&](int64_t ub, int64_t ue) {
        for (int64_t u = ub; u < ue; ++u) {
            const int64_t a = u / ntiles;
            const int64_t iv0 = (u - a * ntiles) * kTile;
            const int64_t cnt = std::min<int64_t>(kTile, after - iv0);
            strided_f32_unit_avx2(src + a * size * stride + iv0,
                                  dst + a * size * stride + iv0,
                                  size, stride, cnt, log_mode);
        }
    };
    if (before * size * after <= 4096) run(0, total);
    else parallel_for(0, total, 1, run);
#elif defined(__aarch64__) && \
      !(defined(CPU_CAPABILITY_SVE256) || defined(CPU_CAPABILITY_SVE128))
    constexpr int64_t kTile = 8;
    const int64_t ntiles = (after + kTile - 1) / kTile;
    const int64_t total = before * ntiles;
    auto run = [&](int64_t ub, int64_t ue) {
        for (int64_t u = ub; u < ue; ++u) {
            const int64_t a = u / ntiles;
            const int64_t iv0 = (u - a * ntiles) * kTile;
            const int64_t cnt = std::min<int64_t>(kTile, after - iv0);
            strided_f32_unit_neon(src + a * size * stride + iv0,
                                  dst + a * size * stride + iv0,
                                  size, stride, cnt, log_mode);
        }
    };
    if (before * size * after <= 4096) run(0, total);
    else parallel_for(0, total, 1, run);
#else
    softmax_strided_walk<float, vec::Vectorized<float>>(src, dst, size, stride,
                                                        before, after, log_mode);
#endif
}

void softmax_strided_f64_impl(const double* src, double* dst, int64_t size,
                              int64_t stride, int64_t before, int64_t after,
                              bool log_mode) {
    softmax_strided_walk<double, vec::Vectorized<double>>(src, dst, size, stride,
                                                          before, after, log_mode);
}

} // anonymous namespace

// One slot per tier TU (the specializations live outside the capability
// namespace, so cross-tier duplicates collide at link time): DEFAULT/AVX2
// copies register their own slot; the AVX512 copy uses ALSO_ instead of
// REGISTER_DISPATCH, which would otherwise null its slot.
#ifndef CPU_CAPABILITY_AVX512
REGISTER_DISPATCH(softmax_strided_f32_stub, &softmax_strided_f32_impl);
REGISTER_DISPATCH(softmax_strided_f64_stub, &softmax_strided_f64_impl);
#else
ALSO_REGISTER_AVX512_DISPATCH(softmax_strided_f32_stub, &softmax_strided_f32_impl);
ALSO_REGISTER_AVX512_DISPATCH(softmax_strided_f64_stub, &softmax_strided_f64_impl);
#endif

} // namespace cpu
} // namespace tensorplay
