#include "QuantNative.h"
#include "DTypeNames.h"
#include "QuantTensorOperators.h"
#include "Tensor.h"
#include "Dispatcher.h"
#include "Exception.h"
#include "GradMode.h"
#include "MemoryFormat.h"
#include "Parallel.h"
#include "cpu/PoolingKernels.h"
#include "tensorplay/ops/TPXOpsGenerated.h"
#include <vector>
#include <cstdint>
#include <cmath>
#include <cstring>
#include <algorithm>
#include <limits>
#include <optional>
#include <tuple>
#include <string>
#if defined(__x86_64__) && (defined(__GNUC__) || defined(__clang__))
#include <immintrin.h>
#elif defined(__aarch64__)
#include <arm_neon.h>
#endif

// Dispatcher-level *_with_indices entry points for the pooling composites
// (defined in TPXOpsGenerated.cpp; declared locally -- same pattern as
// LinearAlgebraKernels.cpp).  Declared at global scope before
// `namespace tensorplay` below so the names land in the real
// tensorplay::tpx::ops.
// Dispatcher-level entry points come from the generated TPXOpsGenerated.h
// (included at the top), so inline-merged wrappers stay bindable here.


using namespace tensorplay::parallel;

namespace tensorplay {
namespace cpu {

// Helper to handle optional arguments or defaults
static std::pair<int64_t, int64_t> get_pair(const std::vector<int64_t>& list, int64_t default_val = 0) {
    if (list.empty()) return {default_val, default_val};
    if (list.size() == 1) return {list[0], list[0]};
    return {list[0], list[1]};
}

#if defined(__x86_64__) && (defined(__GNUC__) || defined(__clang__))
static inline bool pool_has_avx512() {
    static const bool ok = __builtin_cpu_supports("avx512f") != 0;
    return ok;
}
static inline bool pool_has_avx2() {
    static const bool ok = __builtin_cpu_supports("avx2") != 0;
    return ok;
}

__attribute__((target("avx512f"), noinline))
static void avg_pool3d_f32_k2s2_avx512(
        const float* in, float* out,
        int64_t nc_begin, int64_t nc_end,
        int64_t D, int64_t H, int64_t W,
        int64_t oD, int64_t oH, int64_t oW, float inv_div) {
    const __m512 vinv512 = _mm512_set1_ps(inv_div);
    const __m256 vinv256 = _mm256_set1_ps(inv_div);
    const __m128 vinv128 = _mm_set1_ps(inv_div);
    const __m512i idx_even = _mm512_set_epi32(
        30, 28, 26, 24, 22, 20, 18, 16, 14, 12, 10, 8, 6, 4, 2, 0);
    const __m512i idx_odd = _mm512_set_epi32(
        31, 29, 27, 25, 23, 21, 19, 17, 15, 13, 11, 9, 7, 5, 3, 1);
    const int64_t in_slice = H * W;
    const int64_t in_vol = D * in_slice;
    const int64_t out_vol = oD * oH * oW;
    for (int64_t nc = nc_begin; nc < nc_end; ++nc) {
        const float* vin = in + nc * in_vol;
        float* vout = out + nc * out_vol;
        for (int64_t od = 0; od < oD; ++od) {
            const float* s0 = vin + (2 * od) * in_slice;
            const float* s1 = s0 + in_slice;
            for (int64_t oh = 0; oh < oH; ++oh) {
                const float* r00 = s0 + (2 * oh) * W;
                const float* r01 = r00 + W;
                const float* r10 = s1 + (2 * oh) * W;
                const float* r11 = r10 + W;
                float* dst = vout + (od * oH + oh) * oW;
                int64_t ow = 0;
                for (; ow + 16 <= oW; ow += 16) {
                    const __m512 a0 = _mm512_add_ps(
                        _mm512_add_ps(_mm512_loadu_ps(r00 + 2 * ow), _mm512_loadu_ps(r01 + 2 * ow)),
                        _mm512_add_ps(_mm512_loadu_ps(r10 + 2 * ow), _mm512_loadu_ps(r11 + 2 * ow)));
                    const __m512 a1 = _mm512_add_ps(
                        _mm512_add_ps(_mm512_loadu_ps(r00 + 2 * ow + 16), _mm512_loadu_ps(r01 + 2 * ow + 16)),
                        _mm512_add_ps(_mm512_loadu_ps(r10 + 2 * ow + 16), _mm512_loadu_ps(r11 + 2 * ow + 16)));
                    const __m512 ev = _mm512_permutex2var_ps(a0, idx_even, a1);
                    const __m512 od_v = _mm512_permutex2var_ps(a0, idx_odd, a1);
                    _mm512_storeu_ps(dst + ow, _mm512_mul_ps(_mm512_add_ps(ev, od_v), vinv512));
                }
                for (; ow + 8 <= oW; ow += 8) {
                    const __m512 a = _mm512_add_ps(
                        _mm512_add_ps(_mm512_loadu_ps(r00 + 2 * ow), _mm512_loadu_ps(r01 + 2 * ow)),
                        _mm512_add_ps(_mm512_loadu_ps(r10 + 2 * ow), _mm512_loadu_ps(r11 + 2 * ow)));
                    const __m256 lo = _mm512_castps512_ps256(a);
                    const __m256 hi = _mm256_castpd_ps(_mm512_extractf64x4_pd(_mm512_castps_pd(a), 1));
                    const __m256 h = _mm256_hadd_ps(lo, hi);
                    const __m256 ordered = _mm256_castsi256_ps(
                        _mm256_permute4x64_epi64(_mm256_castps_si256(h), 0xD8));
                    _mm256_storeu_ps(dst + ow, _mm256_mul_ps(ordered, vinv256));
                }
                for (; ow + 4 <= oW; ow += 4) {
                    const __m256 a = _mm256_add_ps(
                        _mm256_add_ps(_mm256_loadu_ps(r00 + 2 * ow), _mm256_loadu_ps(r01 + 2 * ow)),
                        _mm256_add_ps(_mm256_loadu_ps(r10 + 2 * ow), _mm256_loadu_ps(r11 + 2 * ow)));
                    const __m128 lo = _mm256_castps256_ps128(a);
                    const __m128 hi = _mm256_extractf128_ps(a, 1);
                    _mm_storeu_ps(dst + ow, _mm_mul_ps(_mm_hadd_ps(lo, hi), vinv128));
                }
                for (; ow < oW; ++ow) {
                    const float sum = r00[2 * ow] + r00[2 * ow + 1] + r01[2 * ow] + r01[2 * ow + 1]
                                    + r10[2 * ow] + r10[2 * ow + 1] + r11[2 * ow] + r11[2 * ow + 1];
                    dst[ow] = sum * inv_div;
                }
            }
        }
    }
}

__attribute__((target("avx2"), noinline))
static void avg_pool3d_f32_k2s2_avx2(
        const float* in, float* out,
        int64_t nc_begin, int64_t nc_end,
        int64_t D, int64_t H, int64_t W,
        int64_t oD, int64_t oH, int64_t oW, float inv_div) {
    const __m256 vinv256 = _mm256_set1_ps(inv_div);
    const __m128 vinv128 = _mm_set1_ps(inv_div);
    const int64_t in_slice = H * W;
    const int64_t in_vol = D * in_slice;
    const int64_t out_vol = oD * oH * oW;
    for (int64_t nc = nc_begin; nc < nc_end; ++nc) {
        const float* vin = in + nc * in_vol;
        float* vout = out + nc * out_vol;
        for (int64_t od = 0; od < oD; ++od) {
            const float* s0 = vin + (2 * od) * in_slice;
            const float* s1 = s0 + in_slice;
            for (int64_t oh = 0; oh < oH; ++oh) {
                const float* r00 = s0 + (2 * oh) * W;
                const float* r01 = r00 + W;
                const float* r10 = s1 + (2 * oh) * W;
                const float* r11 = r10 + W;
                float* dst = vout + (od * oH + oh) * oW;
                int64_t ow = 0;
                for (; ow + 8 <= oW; ow += 8) {
                    const __m256 lo = _mm256_add_ps(
                        _mm256_add_ps(_mm256_loadu_ps(r00 + 2 * ow), _mm256_loadu_ps(r01 + 2 * ow)),
                        _mm256_add_ps(_mm256_loadu_ps(r10 + 2 * ow), _mm256_loadu_ps(r11 + 2 * ow)));
                    const __m256 hi = _mm256_add_ps(
                        _mm256_add_ps(_mm256_loadu_ps(r00 + 2 * ow + 8), _mm256_loadu_ps(r01 + 2 * ow + 8)),
                        _mm256_add_ps(_mm256_loadu_ps(r10 + 2 * ow + 8), _mm256_loadu_ps(r11 + 2 * ow + 8)));
                    const __m256 h = _mm256_hadd_ps(lo, hi);
                    const __m256 ordered = _mm256_castsi256_ps(
                        _mm256_permute4x64_epi64(_mm256_castps_si256(h), 0xD8));
                    _mm256_storeu_ps(dst + ow, _mm256_mul_ps(ordered, vinv256));
                }
                for (; ow + 4 <= oW; ow += 4) {
                    const __m256 a = _mm256_add_ps(
                        _mm256_add_ps(_mm256_loadu_ps(r00 + 2 * ow), _mm256_loadu_ps(r01 + 2 * ow)),
                        _mm256_add_ps(_mm256_loadu_ps(r10 + 2 * ow), _mm256_loadu_ps(r11 + 2 * ow)));
                    const __m128 lo = _mm256_castps256_ps128(a);
                    const __m128 hi = _mm256_extractf128_ps(a, 1);
                    _mm_storeu_ps(dst + ow, _mm_mul_ps(_mm_hadd_ps(lo, hi), vinv128));
                }
                for (; ow < oW; ++ow) {
                    const float sum = r00[2 * ow] + r00[2 * ow + 1] + r01[2 * ow] + r01[2 * ow + 1]
                                    + r10[2 * ow] + r10[2 * ow + 1] + r11[2 * ow] + r11[2 * ow + 1];
                    dst[ow] = sum * inv_div;
                }
            }
        }
    }
}

__attribute__((target("avx512f"), noinline))
static void avg_pool2d_f32_k1x2s2_avx512(
        const float* in, float* out,
        int64_t row_begin, int64_t row_end,
        int64_t W_in, int64_t W_out, float inv_div) {
    const __m512 vinv512 = _mm512_set1_ps(inv_div);
    const __m256 vinv256 = _mm256_set1_ps(inv_div);
    const __m512i idx_even = _mm512_set_epi32(
        30, 28, 26, 24, 22, 20, 18, 16, 14, 12, 10, 8, 6, 4, 2, 0);
    const __m512i idx_odd = _mm512_set_epi32(
        31, 29, 27, 25, 23, 21, 19, 17, 15, 13, 11, 9, 7, 5, 3, 1);
    for (int64_t r = row_begin; r < row_end; ++r) {
        const float* src = in + r * W_in;
        float* dst = out + r * W_out;
        int64_t w = 0;
        for (; w + 16 <= W_out; w += 16) {
            const __m512 v0 = _mm512_loadu_ps(src + 2 * w);
            const __m512 v1 = _mm512_loadu_ps(src + 2 * w + 16);
            const __m512 ev = _mm512_permutex2var_ps(v0, idx_even, v1);
            const __m512 od = _mm512_permutex2var_ps(v0, idx_odd, v1);
            _mm512_storeu_ps(dst + w, _mm512_mul_ps(_mm512_add_ps(ev, od), vinv512));
        }
        for (; w + 8 <= W_out; w += 8) {
            const __m256 lo = _mm256_loadu_ps(src + 2 * w);
            const __m256 hi = _mm256_loadu_ps(src + 2 * w + 8);
            const __m256 h = _mm256_hadd_ps(lo, hi);
            const __m256 ordered = _mm256_castsi256_ps(
                _mm256_permute4x64_epi64(_mm256_castps_si256(h), 0xD8));
            _mm256_storeu_ps(dst + w, _mm256_mul_ps(ordered, vinv256));
        }
        for (; w < W_out; ++w) {
            dst[w] = (src[2 * w] + src[2 * w + 1]) * inv_div;
        }
    }
}

__attribute__((target("avx2"), noinline))
static void avg_pool2d_f32_k1x2s2_avx2(
        const float* in, float* out,
        int64_t row_begin, int64_t row_end,
        int64_t W_in, int64_t W_out, float inv_div) {
    const __m256 vinv256 = _mm256_set1_ps(inv_div);
    for (int64_t r = row_begin; r < row_end; ++r) {
        const float* src = in + r * W_in;
        float* dst = out + r * W_out;
        int64_t w = 0;
        for (; w + 8 <= W_out; w += 8) {
            const __m256 lo = _mm256_loadu_ps(src + 2 * w);
            const __m256 hi = _mm256_loadu_ps(src + 2 * w + 8);
            const __m256 h = _mm256_hadd_ps(lo, hi);
            const __m256 ordered = _mm256_castsi256_ps(
                _mm256_permute4x64_epi64(_mm256_castps_si256(h), 0xD8));
            _mm256_storeu_ps(dst + w, _mm256_mul_ps(ordered, vinv256));
        }
        for (; w < W_out; ++w) {
            dst[w] = (src[2 * w] + src[2 * w + 1]) * inv_div;
        }
    }
}

__attribute__((target("avx512f"), noinline))
static void avg_pool2d_f32_k2x2s2_avx512(
        const float* in, float* out,
        int64_t nc_begin, int64_t nc_end,
        int64_t H_in, int64_t W_in, int64_t H_out, int64_t W_out, float inv_div) {
    const __m512 vinv512 = _mm512_set1_ps(inv_div);
    const __m256 vinv256 = _mm256_set1_ps(inv_div);
    const __m128 vinv128 = _mm_set1_ps(inv_div);
    const __m512i idx_even = _mm512_set_epi32(
        30, 28, 26, 24, 22, 20, 18, 16, 14, 12, 10, 8, 6, 4, 2, 0);
    const __m512i idx_odd = _mm512_set_epi32(
        31, 29, 27, 25, 23, 21, 19, 17, 15, 13, 11, 9, 7, 5, 3, 1);
    const int64_t in_plane = H_in * W_in;
    const int64_t out_plane = H_out * W_out;
    for (int64_t nc = nc_begin; nc < nc_end; ++nc) {
        const float* pin = in + nc * in_plane;
        float* pout = out + nc * out_plane;
        for (int64_t h = 0; h < H_out; ++h) {
            const float* r0 = pin + (2 * h) * W_in;
            const float* r1 = r0 + W_in;
            float* dst = pout + h * W_out;
            int64_t w = 0;
            for (; w + 16 <= W_out; w += 16) {
                const __m512 s0 = _mm512_add_ps(_mm512_loadu_ps(r0 + 2 * w), _mm512_loadu_ps(r1 + 2 * w));
                const __m512 s1 = _mm512_add_ps(_mm512_loadu_ps(r0 + 2 * w + 16), _mm512_loadu_ps(r1 + 2 * w + 16));
                const __m512 ev = _mm512_permutex2var_ps(s0, idx_even, s1);
                const __m512 od = _mm512_permutex2var_ps(s0, idx_odd, s1);
                _mm512_storeu_ps(dst + w, _mm512_mul_ps(_mm512_add_ps(ev, od), vinv512));
            }
            for (; w + 8 <= W_out; w += 8) {
                const __m512 s = _mm512_add_ps(_mm512_loadu_ps(r0 + 2 * w), _mm512_loadu_ps(r1 + 2 * w));
                const __m256 s_hi = _mm256_castpd_ps(_mm512_extractf64x4_pd(_mm512_castps_pd(s), 1));
                const __m256 h256 = _mm256_hadd_ps(_mm512_castps512_ps256(s), s_hi);
                const __m256 ordered = _mm256_castsi256_ps(
                    _mm256_permute4x64_epi64(_mm256_castps_si256(h256), 0xD8));
                _mm256_storeu_ps(dst + w, _mm256_mul_ps(ordered, vinv256));
            }
            for (; w + 4 <= W_out; w += 4) {
                const __m256 s = _mm256_add_ps(_mm256_loadu_ps(r0 + 2 * w), _mm256_loadu_ps(r1 + 2 * w));
                _mm_storeu_ps(dst + w, _mm_mul_ps(_mm_hadd_ps(_mm256_castps256_ps128(s), _mm256_extractf128_ps(s, 1)), vinv128));
            }
            for (; w < W_out; ++w) {
                dst[w] = (r0[2 * w] + r0[2 * w + 1] + r1[2 * w] + r1[2 * w + 1]) * inv_div;
            }
        }
    }
}

__attribute__((target("avx2"), noinline))
static void avg_pool2d_f32_k2x2s2_avx2(
        const float* in, float* out,
        int64_t nc_begin, int64_t nc_end,
        int64_t H_in, int64_t W_in, int64_t H_out, int64_t W_out, float inv_div) {
    const __m256 vinv256 = _mm256_set1_ps(inv_div);
    const __m128 vinv128 = _mm_set1_ps(inv_div);
    const int64_t in_plane = H_in * W_in;
    const int64_t out_plane = H_out * W_out;
    for (int64_t nc = nc_begin; nc < nc_end; ++nc) {
        const float* pin = in + nc * in_plane;
        float* pout = out + nc * out_plane;
        for (int64_t h = 0; h < H_out; ++h) {
            const float* r0 = pin + (2 * h) * W_in;
            const float* r1 = r0 + W_in;
            float* dst = pout + h * W_out;
            int64_t w = 0;
            for (; w + 8 <= W_out; w += 8) {
                const __m256 s0 = _mm256_add_ps(_mm256_loadu_ps(r0 + 2 * w), _mm256_loadu_ps(r1 + 2 * w));
                const __m256 s1 = _mm256_add_ps(_mm256_loadu_ps(r0 + 2 * w + 8), _mm256_loadu_ps(r1 + 2 * w + 8));
                const __m256 h256 = _mm256_hadd_ps(s0, s1);
                const __m256 ordered = _mm256_castsi256_ps(
                    _mm256_permute4x64_epi64(_mm256_castps_si256(h256), 0xD8));
                _mm256_storeu_ps(dst + w, _mm256_mul_ps(ordered, vinv256));
            }
            for (; w + 4 <= W_out; w += 4) {
                const __m256 s = _mm256_add_ps(_mm256_loadu_ps(r0 + 2 * w), _mm256_loadu_ps(r1 + 2 * w));
                _mm_storeu_ps(dst + w, _mm_mul_ps(_mm_hadd_ps(_mm256_castps256_ps128(s), _mm256_extractf128_ps(s, 1)), vinv128));
            }
            for (; w < W_out; ++w) {
                dst[w] = (r0[2 * w] + r0[2 * w + 1] + r1[2 * w] + r1[2 * w + 1]) * inv_div;
            }
        }
    }
}

__attribute__((target("avx512f"), always_inline))
static inline __m512 max_nan_avx512(__m512 a, __m512 b) {
    const __mmask16 take_b =
        _mm512_cmp_ps_mask(b, a, _CMP_GT_OQ) |
        _mm512_cmp_ps_mask(b, b, _CMP_UNORD_Q);
    return _mm512_mask_blend_ps(take_b, a, b);
}

__attribute__((target("avx2"), always_inline))
static inline __m256 max_nan_avx2(__m256 a, __m256 b) {
    const __m256 take_b = _mm256_or_ps(
        _mm256_cmp_ps(b, a, _CMP_GT_OQ),
        _mm256_cmp_ps(b, b, _CMP_UNORD_Q));
    return _mm256_blendv_ps(a, b, take_b);
}

__attribute__((target("avx2"), always_inline))
static inline __m128 max_nan_sse(__m128 a, __m128 b) {
    const __m128 take_b = _mm_or_ps(
        _mm_cmpgt_ps(b, a),
        _mm_cmpunord_ps(b, b));
    return _mm_blendv_ps(a, b, take_b);
}

__attribute__((target("avx512f"), noinline))
static void max_pool2d_f32_k2s2_avx512(
        const float* in, float* out,
        int64_t nc_begin, int64_t nc_end,
        int64_t H_in, int64_t W_in, int64_t H_out, int64_t W_out) {
    const __m512i idx_even = _mm512_set_epi32(
        30, 28, 26, 24, 22, 20, 18, 16, 14, 12, 10, 8, 6, 4, 2, 0);
    const __m512i idx_odd = _mm512_set_epi32(
        31, 29, 27, 25, 23, 21, 19, 17, 15, 13, 11, 9, 7, 5, 3, 1);
    const int64_t in_plane = H_in * W_in;
    const int64_t out_plane = H_out * W_out;
    for (int64_t nc = nc_begin; nc < nc_end; ++nc) {
        const float* pin = in + nc * in_plane;
        float* pout = out + nc * out_plane;
        for (int64_t h = 0; h < H_out; ++h) {
            const float* r0 = pin + (2 * h) * W_in;
            const float* r1 = r0 + W_in;
            float* dst = pout + h * W_out;
            int64_t w = 0;
            for (; w + 16 <= W_out; w += 16) {
                const __m512 m0 = max_nan_avx512(_mm512_loadu_ps(r0 + 2 * w), _mm512_loadu_ps(r1 + 2 * w));
                const __m512 m1 = max_nan_avx512(_mm512_loadu_ps(r0 + 2 * w + 16), _mm512_loadu_ps(r1 + 2 * w + 16));
                const __m512 ev = _mm512_permutex2var_ps(m0, idx_even, m1);
                const __m512 od = _mm512_permutex2var_ps(m0, idx_odd, m1);
                _mm512_storeu_ps(dst + w, max_nan_avx512(ev, od));
            }
            for (; w + 8 <= W_out; w += 8) {
                const __m512 m = max_nan_avx512(_mm512_loadu_ps(r0 + 2 * w), _mm512_loadu_ps(r1 + 2 * w));
                const __m256 lo = _mm512_castps512_ps256(m);
                const __m256 hi = _mm256_castpd_ps(_mm512_extractf64x4_pd(_mm512_castps_pd(m), 1));
                const __m256 ev = _mm256_shuffle_ps(lo, hi, 0x88);
                const __m256 od = _mm256_shuffle_ps(lo, hi, 0xDD);
                const __m256 best = max_nan_avx2(ev, od);
                const __m256 ordered = _mm256_castsi256_ps(
                    _mm256_permute4x64_epi64(_mm256_castps_si256(best), 0xD8));
                _mm256_storeu_ps(dst + w, ordered);
            }
            for (; w + 4 <= W_out; w += 4) {
                const __m256 m = max_nan_avx2(_mm256_loadu_ps(r0 + 2 * w), _mm256_loadu_ps(r1 + 2 * w));
                const __m128 lo = _mm256_castps256_ps128(m);
                const __m128 hi = _mm256_extractf128_ps(m, 1);
                const __m128 ev = _mm_shuffle_ps(lo, hi, 0x88);
                const __m128 od = _mm_shuffle_ps(lo, hi, 0xDD);
                _mm_storeu_ps(dst + w, max_nan_sse(ev, od));
            }
            for (; w < W_out; ++w) {
                float best = r0[2 * w];
                const float vals[3] = {r0[2 * w + 1], r1[2 * w], r1[2 * w + 1]};
                for (int k = 0; k < 3; ++k) {
                    if ((vals[k] > best) || std::isnan(vals[k])) best = vals[k];
                }
                dst[w] = best;
            }
        }
    }
}

__attribute__((target("avx2"), noinline))
static void max_pool2d_f32_k2s2_avx2(
        const float* in, float* out,
        int64_t nc_begin, int64_t nc_end,
        int64_t H_in, int64_t W_in, int64_t H_out, int64_t W_out) {
    const int64_t in_plane = H_in * W_in;
    const int64_t out_plane = H_out * W_out;
    for (int64_t nc = nc_begin; nc < nc_end; ++nc) {
        const float* pin = in + nc * in_plane;
        float* pout = out + nc * out_plane;
        for (int64_t h = 0; h < H_out; ++h) {
            const float* r0 = pin + (2 * h) * W_in;
            const float* r1 = r0 + W_in;
            float* dst = pout + h * W_out;
            int64_t w = 0;
            for (; w + 8 <= W_out; w += 8) {
                const __m256 lo = max_nan_avx2(_mm256_loadu_ps(r0 + 2 * w), _mm256_loadu_ps(r1 + 2 * w));
                const __m256 hi = max_nan_avx2(_mm256_loadu_ps(r0 + 2 * w + 8), _mm256_loadu_ps(r1 + 2 * w + 8));
                const __m256 ev = _mm256_shuffle_ps(lo, hi, 0x88);
                const __m256 od = _mm256_shuffle_ps(lo, hi, 0xDD);
                const __m256 best = max_nan_avx2(ev, od);
                const __m256 ordered = _mm256_castsi256_ps(
                    _mm256_permute4x64_epi64(_mm256_castps_si256(best), 0xD8));
                _mm256_storeu_ps(dst + w, ordered);
            }
            for (; w + 4 <= W_out; w += 4) {
                const __m256 m = max_nan_avx2(_mm256_loadu_ps(r0 + 2 * w), _mm256_loadu_ps(r1 + 2 * w));
                const __m128 lo = _mm256_castps256_ps128(m);
                const __m128 hi = _mm256_extractf128_ps(m, 1);
                const __m128 ev = _mm_shuffle_ps(lo, hi, 0x88);
                const __m128 od = _mm_shuffle_ps(lo, hi, 0xDD);
                _mm_storeu_ps(dst + w, max_nan_sse(ev, od));
            }
            for (; w < W_out; ++w) {
                float best = r0[2 * w];
                const float vals[3] = {r0[2 * w + 1], r1[2 * w], r1[2 * w + 1]};
                for (int k = 0; k < 3; ++k) {
                    if ((vals[k] > best) || std::isnan(vals[k])) best = vals[k];
                }
                dst[w] = best;
            }
        }
    }
}

__attribute__((target("avx512f"), noinline))
static void max_pool3d_f32_k2s2_avx512(
        const float* in, float* out,
        int64_t nc_begin, int64_t nc_end,
        int64_t D_in, int64_t H_in, int64_t W_in,
        int64_t D_out, int64_t H_out, int64_t W_out) {
    const __m512i idx_even = _mm512_set_epi32(
        30, 28, 26, 24, 22, 20, 18, 16, 14, 12, 10, 8, 6, 4, 2, 0);
    const __m512i idx_odd = _mm512_set_epi32(
        31, 29, 27, 25, 23, 21, 19, 17, 15, 13, 11, 9, 7, 5, 3, 1);
    const int64_t in_slice = H_in * W_in;
    const int64_t in_vol = D_in * in_slice;
    const int64_t out_vol = D_out * H_out * W_out;
    for (int64_t nc = nc_begin; nc < nc_end; ++nc) {
        const float* vin = in + nc * in_vol;
        float* vout = out + nc * out_vol;
        for (int64_t d = 0; d < D_out; ++d) {
            const float* s0 = vin + (2 * d) * in_slice;
            const float* s1 = s0 + in_slice;
            for (int64_t h = 0; h < H_out; ++h) {
                const float* r00 = s0 + (2 * h) * W_in;
                const float* r01 = r00 + W_in;
                const float* r10 = s1 + (2 * h) * W_in;
                const float* r11 = r10 + W_in;
                float* dst = vout + (d * H_out + h) * W_out;
                int64_t w = 0;
                for (; w + 16 <= W_out; w += 16) {
                    const __m512 m0 = max_nan_avx512(
                        max_nan_avx512(_mm512_loadu_ps(r00 + 2 * w), _mm512_loadu_ps(r01 + 2 * w)),
                        max_nan_avx512(_mm512_loadu_ps(r10 + 2 * w), _mm512_loadu_ps(r11 + 2 * w)));
                    const __m512 m1 = max_nan_avx512(
                        max_nan_avx512(_mm512_loadu_ps(r00 + 2 * w + 16), _mm512_loadu_ps(r01 + 2 * w + 16)),
                        max_nan_avx512(_mm512_loadu_ps(r10 + 2 * w + 16), _mm512_loadu_ps(r11 + 2 * w + 16)));
                    const __m512 ev = _mm512_permutex2var_ps(m0, idx_even, m1);
                    const __m512 od = _mm512_permutex2var_ps(m0, idx_odd, m1);
                    _mm512_storeu_ps(dst + w, max_nan_avx512(ev, od));
                }
                for (; w + 8 <= W_out; w += 8) {
                    const __m512 m = max_nan_avx512(
                        max_nan_avx512(_mm512_loadu_ps(r00 + 2 * w), _mm512_loadu_ps(r01 + 2 * w)),
                        max_nan_avx512(_mm512_loadu_ps(r10 + 2 * w), _mm512_loadu_ps(r11 + 2 * w)));
                    const __m256 lo = _mm512_castps512_ps256(m);
                    const __m256 hi = _mm256_castpd_ps(_mm512_extractf64x4_pd(_mm512_castps_pd(m), 1));
                    const __m256 ev = _mm256_shuffle_ps(lo, hi, 0x88);
                    const __m256 od = _mm256_shuffle_ps(lo, hi, 0xDD);
                    const __m256 best = max_nan_avx2(ev, od);
                    const __m256 ordered = _mm256_castsi256_ps(
                        _mm256_permute4x64_epi64(_mm256_castps_si256(best), 0xD8));
                    _mm256_storeu_ps(dst + w, ordered);
                }
                for (; w + 4 <= W_out; w += 4) {
                    const __m256 m = max_nan_avx2(
                        max_nan_avx2(_mm256_loadu_ps(r00 + 2 * w), _mm256_loadu_ps(r01 + 2 * w)),
                        max_nan_avx2(_mm256_loadu_ps(r10 + 2 * w), _mm256_loadu_ps(r11 + 2 * w)));
                    const __m128 lo = _mm256_castps256_ps128(m);
                    const __m128 hi = _mm256_extractf128_ps(m, 1);
                    const __m128 ev = _mm_shuffle_ps(lo, hi, 0x88);
                    const __m128 od = _mm_shuffle_ps(lo, hi, 0xDD);
                    _mm_storeu_ps(dst + w, max_nan_sse(ev, od));
                }
                for (; w < W_out; ++w) {
                    float best = r00[2 * w];
                    const float vals[7] = {
                        r00[2 * w + 1], r01[2 * w], r01[2 * w + 1],
                        r10[2 * w], r10[2 * w + 1], r11[2 * w], r11[2 * w + 1]
                    };
                    for (int k = 0; k < 7; ++k) {
                        if ((vals[k] > best) || std::isnan(vals[k])) best = vals[k];
                    }
                    dst[w] = best;
                }
            }
        }
    }
}

__attribute__((target("avx2"), noinline))
static void max_pool3d_f32_k2s2_avx2(
        const float* in, float* out,
        int64_t nc_begin, int64_t nc_end,
        int64_t D_in, int64_t H_in, int64_t W_in,
        int64_t D_out, int64_t H_out, int64_t W_out) {
    const int64_t in_slice = H_in * W_in;
    const int64_t in_vol = D_in * in_slice;
    const int64_t out_vol = D_out * H_out * W_out;
    for (int64_t nc = nc_begin; nc < nc_end; ++nc) {
        const float* vin = in + nc * in_vol;
        float* vout = out + nc * out_vol;
        for (int64_t d = 0; d < D_out; ++d) {
            const float* s0 = vin + (2 * d) * in_slice;
            const float* s1 = s0 + in_slice;
            for (int64_t h = 0; h < H_out; ++h) {
                const float* r00 = s0 + (2 * h) * W_in;
                const float* r01 = r00 + W_in;
                const float* r10 = s1 + (2 * h) * W_in;
                const float* r11 = r10 + W_in;
                float* dst = vout + (d * H_out + h) * W_out;
                int64_t w = 0;
                for (; w + 8 <= W_out; w += 8) {
                    const __m256 lo = max_nan_avx2(
                        max_nan_avx2(_mm256_loadu_ps(r00 + 2 * w), _mm256_loadu_ps(r01 + 2 * w)),
                        max_nan_avx2(_mm256_loadu_ps(r10 + 2 * w), _mm256_loadu_ps(r11 + 2 * w)));
                    const __m256 hi = max_nan_avx2(
                        max_nan_avx2(_mm256_loadu_ps(r00 + 2 * w + 8), _mm256_loadu_ps(r01 + 2 * w + 8)),
                        max_nan_avx2(_mm256_loadu_ps(r10 + 2 * w + 8), _mm256_loadu_ps(r11 + 2 * w + 8)));
                    const __m256 ev = _mm256_shuffle_ps(lo, hi, 0x88);
                    const __m256 od = _mm256_shuffle_ps(lo, hi, 0xDD);
                    const __m256 best = max_nan_avx2(ev, od);
                    const __m256 ordered = _mm256_castsi256_ps(
                        _mm256_permute4x64_epi64(_mm256_castps_si256(best), 0xD8));
                    _mm256_storeu_ps(dst + w, ordered);
                }
                for (; w + 4 <= W_out; w += 4) {
                    const __m256 m = max_nan_avx2(
                        max_nan_avx2(_mm256_loadu_ps(r00 + 2 * w), _mm256_loadu_ps(r01 + 2 * w)),
                        max_nan_avx2(_mm256_loadu_ps(r10 + 2 * w), _mm256_loadu_ps(r11 + 2 * w)));
                    const __m128 lo = _mm256_castps256_ps128(m);
                    const __m128 hi = _mm256_extractf128_ps(m, 1);
                    const __m128 ev = _mm_shuffle_ps(lo, hi, 0x88);
                    const __m128 od = _mm_shuffle_ps(lo, hi, 0xDD);
                    _mm_storeu_ps(dst + w, max_nan_sse(ev, od));
                }
                for (; w < W_out; ++w) {
                    float best = r00[2 * w];
                    const float vals[7] = {
                        r00[2 * w + 1], r01[2 * w], r01[2 * w + 1],
                        r10[2 * w], r10[2 * w + 1], r11[2 * w], r11[2 * w + 1]
                    };
                    for (int k = 0; k < 7; ++k) {
                        if ((vals[k] > best) || std::isnan(vals[k])) best = vals[k];
                    }
                    dst[w] = best;
                }
            }
        }
    }
}

__attribute__((target("avx512f"), noinline))
static void adaptive_avg_pool2d_f32_planes_avx512(
        const float* in, float* out,
        int64_t nc_begin, int64_t nc_end,
        int64_t H_in, int64_t W_in, int64_t H_out, int64_t W_out,
        const int64_t* hs, const int64_t* he,
        const int64_t* ws, const int64_t* we) {
    const int64_t in_plane = H_in * W_in;
    const int64_t out_plane = H_out * W_out;
    for (int64_t nc = nc_begin; nc < nc_end; ++nc) {
        const float* base = in + nc * in_plane;
        float* obase = out + nc * out_plane;
        for (int64_t h = 0; h < H_out; ++h) {
            const int64_t h0 = hs[h], h1 = he[h];
            const int64_t kh = h1 - h0;
            float* orow = obase + h * W_out;
            for (int64_t w = 0; w < W_out; ) {
                const int64_t w0 = ws[w], w1 = we[w];
                const int64_t kw = w1 - w0;
                if (kw == 8 && w + 1 < W_out && ws[w + 1] == w1 && (we[w + 1] - w1) == 8) {
                    const float inv = 1.0f / static_cast<float>(kh * 8);
                    __m512 a0 = _mm512_setzero_ps();
                    __m512 a1 = _mm512_setzero_ps();
                    int64_t ih = h0;
                    for (; ih + 2 <= h1; ih += 2) {
                        a0 = _mm512_add_ps(a0, _mm512_loadu_ps(base + ih * W_in + w0));
                        a1 = _mm512_add_ps(a1, _mm512_loadu_ps(base + (ih + 1) * W_in + w0));
                    }
                    __m512 acc = _mm512_add_ps(a0, a1);
                    for (; ih < h1; ++ih) {
                        acc = _mm512_add_ps(acc, _mm512_loadu_ps(base + ih * W_in + w0));
                    }
                    const __m256 lo = _mm512_castps512_ps256(acc);
                    const __m256 hi = _mm256_castpd_ps(_mm512_extractf64x4_pd(_mm512_castps_pd(acc), 1));
                    __m128 s0 = _mm_add_ps(_mm256_castps256_ps128(lo), _mm256_extractf128_ps(lo, 1));
                    s0 = _mm_add_ps(s0, _mm_movehl_ps(s0, s0));
                    s0 = _mm_add_ss(s0, _mm_shuffle_ps(s0, s0, 1));
                    __m128 s1 = _mm_add_ps(_mm256_castps256_ps128(hi), _mm256_extractf128_ps(hi, 1));
                    s1 = _mm_add_ps(s1, _mm_movehl_ps(s1, s1));
                    s1 = _mm_add_ss(s1, _mm_shuffle_ps(s1, s1, 1));
                    orow[w] = _mm_cvtss_f32(s0) * inv;
                    orow[w + 1] = _mm_cvtss_f32(s1) * inv;
                    w += 2;
                    continue;
                }
                const float inv = 1.0f / static_cast<float>(kh * kw);
                float total = 0.0f;
                if (kw >= 16) {
                    __m512 acc = _mm512_setzero_ps();
                    const int64_t w_vec = w0 + (kw & ~int64_t(15));
                    for (int64_t ih = h0; ih < h1; ++ih) {
                        const float* row = base + ih * W_in;
                        for (int64_t iw = w0; iw < w_vec; iw += 16) {
                            acc = _mm512_add_ps(acc, _mm512_loadu_ps(row + iw));
                        }
                        for (int64_t iw = w_vec; iw < w1; ++iw) total += row[iw];
                    }
                    total += _mm512_reduce_add_ps(acc);
                } else if (kw == 8) {
                    __m256 a0 = _mm256_setzero_ps(), a1 = _mm256_setzero_ps();
                    int64_t ih = h0;
                    for (; ih + 2 <= h1; ih += 2) {
                        a0 = _mm256_add_ps(a0, _mm256_loadu_ps(base + ih * W_in + w0));
                        a1 = _mm256_add_ps(a1, _mm256_loadu_ps(base + (ih + 1) * W_in + w0));
                    }
                    __m256 acc = _mm256_add_ps(a0, a1);
                    for (; ih < h1; ++ih) acc = _mm256_add_ps(acc, _mm256_loadu_ps(base + ih * W_in + w0));
                    __m128 s = _mm_add_ps(_mm256_castps256_ps128(acc), _mm256_extractf128_ps(acc, 1));
                    s = _mm_add_ps(s, _mm_movehl_ps(s, s));
                    s = _mm_add_ss(s, _mm_shuffle_ps(s, s, 1));
                    total = _mm_cvtss_f32(s);
                } else if (kw >= 8) {
                    __m256 acc = _mm256_setzero_ps();
                    const int64_t w_vec = w0 + (kw & ~int64_t(7));
                    for (int64_t ih = h0; ih < h1; ++ih) {
                        const float* row = base + ih * W_in;
                        for (int64_t iw = w0; iw < w_vec; iw += 8) acc = _mm256_add_ps(acc, _mm256_loadu_ps(row + iw));
                        for (int64_t iw = w_vec; iw < w1; ++iw) total += row[iw];
                    }
                    __m128 s = _mm_add_ps(_mm256_castps256_ps128(acc), _mm256_extractf128_ps(acc, 1));
                    s = _mm_add_ps(s, _mm_movehl_ps(s, s));
                    s = _mm_add_ss(s, _mm_shuffle_ps(s, s, 1));
                    total += _mm_cvtss_f32(s);
                } else if (kw >= 4) {
                    __m128 acc = _mm_setzero_ps();
                    const int64_t w_vec = w0 + (kw & ~int64_t(3));
                    for (int64_t ih = h0; ih < h1; ++ih) {
                        const float* row = base + ih * W_in;
                        for (int64_t iw = w0; iw < w_vec; iw += 4) acc = _mm_add_ps(acc, _mm_loadu_ps(row + iw));
                        for (int64_t iw = w_vec; iw < w1; ++iw) total += row[iw];
                    }
                    __m128 s = _mm_add_ps(acc, _mm_movehl_ps(acc, acc));
                    s = _mm_add_ss(s, _mm_shuffle_ps(s, s, 1));
                    total += _mm_cvtss_f32(s);
                } else {
                    for (int64_t ih = h0; ih < h1; ++ih) {
                        const float* row = base + ih * W_in;
                        for (int64_t iw = w0; iw < w1; ++iw) total += row[iw];
                    }
                }
                orow[w] = total * inv;
                ++w;
            }
        }
    }
}

__attribute__((target("avx2"), noinline))
static void adaptive_avg_pool2d_f32_planes_avx2(
        const float* in, float* out,
        int64_t nc_begin, int64_t nc_end,
        int64_t H_in, int64_t W_in, int64_t H_out, int64_t W_out,
        const int64_t* hs, const int64_t* he,
        const int64_t* ws, const int64_t* we) {
    const int64_t in_plane = H_in * W_in;
    const int64_t out_plane = H_out * W_out;
    for (int64_t nc = nc_begin; nc < nc_end; ++nc) {
        const float* base = in + nc * in_plane;
        float* obase = out + nc * out_plane;
        for (int64_t h = 0; h < H_out; ++h) {
            const int64_t h0 = hs[h], h1 = he[h];
            const int64_t kh = h1 - h0;
            float* orow = obase + h * W_out;
            for (int64_t w = 0; w < W_out; ++w) {
                const int64_t w0 = ws[w], w1 = we[w];
                const int64_t kw = w1 - w0;
                const float inv = 1.0f / static_cast<float>(kh * kw);
                float total = 0.0f;
                if (kw == 8) {
                    __m256 acc = _mm256_setzero_ps();
                    for (int64_t ih = h0; ih < h1; ++ih) {
                        acc = _mm256_add_ps(acc, _mm256_loadu_ps(base + ih * W_in + w0));
                    }
                    __m128 s = _mm_add_ps(_mm256_castps256_ps128(acc), _mm256_extractf128_ps(acc, 1));
                    s = _mm_add_ps(s, _mm_movehl_ps(s, s));
                    s = _mm_add_ss(s, _mm_shuffle_ps(s, s, 1));
                    total = _mm_cvtss_f32(s);
                } else if (kw >= 8) {
                    __m256 acc = _mm256_setzero_ps();
                    const int64_t w_vec = w0 + ((kw) & ~int64_t(7));
                    for (int64_t ih = h0; ih < h1; ++ih) {
                        const float* row = base + ih * W_in;
                        for (int64_t iw = w0; iw < w_vec; iw += 8) {
                            acc = _mm256_add_ps(acc, _mm256_loadu_ps(row + iw));
                        }
                        for (int64_t iw = w_vec; iw < w1; ++iw) total += row[iw];
                    }
                    __m128 s = _mm_add_ps(_mm256_castps256_ps128(acc), _mm256_extractf128_ps(acc, 1));
                    s = _mm_add_ps(s, _mm_movehl_ps(s, s));
                    s = _mm_add_ss(s, _mm_shuffle_ps(s, s, 1));
                    total += _mm_cvtss_f32(s);
                } else if (kw >= 4) {
                    __m128 acc = _mm_setzero_ps();
                    const int64_t w_vec = w0 + ((kw) & ~int64_t(3));
                    for (int64_t ih = h0; ih < h1; ++ih) {
                        const float* row = base + ih * W_in;
                        for (int64_t iw = w0; iw < w_vec; iw += 4) {
                            acc = _mm_add_ps(acc, _mm_loadu_ps(row + iw));
                        }
                        for (int64_t iw = w_vec; iw < w1; ++iw) total += row[iw];
                    }
                    __m128 s = _mm_add_ps(acc, _mm_movehl_ps(acc, acc));
                    s = _mm_add_ss(s, _mm_shuffle_ps(s, s, 1));
                    total += _mm_cvtss_f32(s);
                } else {
                    for (int64_t ih = h0; ih < h1; ++ih) {
                        const float* row = base + ih * W_in;
                        for (int64_t iw = w0; iw < w1; ++iw) total += row[iw];
                    }
                }
                orow[w] = total * inv;
            }
        }
    }
}

static inline void adaptive_max_pool2d_idx_window_scalar(
        const float* base, int64_t W_in,
        int64_t h0, int64_t h1, int64_t w0, int64_t w1,
        float& out_v, int64_t& out_idx) {
    float max_val = base[h0 * W_in + w0];
    int64_t max_off = h0 * W_in + w0;
    for (int64_t ih = h0; ih < h1; ++ih) {
        const float* row = base + ih * W_in;
        for (int64_t iw = w0; iw < w1; ++iw) {
            const float val = row[iw];
            if ((val > max_val) || std::isnan(val)) {
                max_val = val;
                max_off = ih * W_in + iw;
            }
        }
    }
    out_v = max_val;
    out_idx = max_off;
}

static inline float adaptive_max_pool2d_val_window_scalar(
        const float* base, int64_t W_in,
        int64_t h0, int64_t h1, int64_t w0, int64_t w1) {
    float max_val = -std::numeric_limits<float>::infinity();
    for (int64_t ih = h0; ih < h1; ++ih) {
        const float* row = base + ih * W_in;
        for (int64_t iw = w0; iw < w1; ++iw) {
            const float val = row[iw];
            if ((val > max_val) || std::isnan(val)) max_val = val;
        }
    }
    return max_val;
}

#define TP_FINISH_8_BIN_IDX(BV256, BIH256, W0, W_IN, OUT_V, OUT_IDX)            \
    do {                                                                        \
        const __m128 lo4_ = _mm256_castps256_ps128(BV256);                      \
        const __m128 hi4_ = _mm256_extractf128_ps(BV256, 1);                    \
        const __m128 m4_ = _mm_max_ps(lo4_, hi4_);                              \
        const __m128 m2_ = _mm_max_ps(m4_, _mm_movehl_ps(m4_, m4_));            \
        const __m128 m1_ = _mm_max_ss(m2_, _mm_shuffle_ps(m2_, m2_, 1));        \
        const float mv_ = _mm_cvtss_f32(m1_);                                   \
        int mask_ = _mm256_movemask_ps(                                         \
            _mm256_cmp_ps(BV256, _mm256_set1_ps(mv_), _CMP_EQ_OQ));             \
        alignas(32) int32_t ih_arr_[8];                                         \
        _mm256_store_si256(reinterpret_cast<__m256i*>(ih_arr_), BIH256);        \
        if (__builtin_expect((mask_ & (mask_ - 1)) == 0 && mask_ != 0, 1)) {    \
            const int j_ = __builtin_ctz(mask_);                                \
            (OUT_V) = mv_;                                                      \
            (OUT_IDX) = static_cast<int64_t>(ih_arr_[j_]) * (W_IN) + ((W0) + j_); \
        } else {                                                                \
            int64_t boff_ = std::numeric_limits<int64_t>::max();                \
            while (mask_) {                                                     \
                const int j_ = __builtin_ctz(mask_);                            \
                mask_ &= mask_ - 1;                                             \
                const int64_t off_ =                                            \
                    static_cast<int64_t>(ih_arr_[j_]) * (W_IN) + ((W0) + j_);   \
                if (off_ < boff_) boff_ = off_;                                 \
            }                                                                   \
            (OUT_V) = mv_;                                                      \
            (OUT_IDX) = boff_;                                                  \
        }                                                                       \
    } while (0)

#define TP_FINISH_4_BIN_IDX(BV128, BIH128, W0, W_IN, OUT_V, OUT_IDX)            \
    do {                                                                        \
        const __m128 m2_ = _mm_max_ps(BV128, _mm_movehl_ps(BV128, BV128));      \
        const __m128 m1_ = _mm_max_ss(m2_, _mm_shuffle_ps(m2_, m2_, 1));        \
        const float mv_ = _mm_cvtss_f32(m1_);                                   \
        int mask_ = _mm_movemask_ps(                                            \
            _mm_cmpeq_ps(BV128, _mm_set1_ps(mv_)));                             \
        alignas(16) int32_t ih_arr_[4];                                         \
        _mm_store_si128(reinterpret_cast<__m128i*>(ih_arr_), BIH128);           \
        if (__builtin_expect((mask_ & (mask_ - 1)) == 0 && mask_ != 0, 1)) {    \
            const int j_ = __builtin_ctz(mask_);                                \
            (OUT_V) = mv_;                                                      \
            (OUT_IDX) = static_cast<int64_t>(ih_arr_[j_]) * (W_IN) + ((W0) + j_); \
        } else {                                                                \
            int64_t boff_ = std::numeric_limits<int64_t>::max();                \
            while (mask_) {                                                     \
                const int j_ = __builtin_ctz(mask_);                            \
                mask_ &= mask_ - 1;                                             \
                const int64_t off_ =                                            \
                    static_cast<int64_t>(ih_arr_[j_]) * (W_IN) + ((W0) + j_);   \
                if (off_ < boff_) boff_ = off_;                                 \
            }                                                                   \
            (OUT_V) = mv_;                                                      \
            (OUT_IDX) = boff_;                                                  \
        }                                                                       \
    } while (0)

__attribute__((target("avx512f"), noinline))
static void adaptive_max_pool2d_idx_f32_planes_avx512(
        const float* __restrict in, float* __restrict out, int64_t* __restrict indices,
        int64_t nc_begin, int64_t nc_end,
        int64_t H_in, int64_t W_in, int64_t H_out, int64_t W_out,
        const int64_t* hs, const int64_t* he,
        const int64_t* ws, const int64_t* we) {
    const int64_t in_plane = H_in * W_in;
    const int64_t out_plane = H_out * W_out;
    for (int64_t nc = nc_begin; nc < nc_end; ++nc) {
        const float* base = in + nc * in_plane;
        float* obase = out + nc * out_plane;
        int64_t* ibase = indices + nc * out_plane;
        for (int64_t h = 0; h < H_out; ++h) {
            const int64_t h0 = hs[h], h1 = he[h];
            float* orow = obase + h * W_out;
            int64_t* irow = ibase + h * W_out;
            int64_t w = 0;
            while (w < W_out) {
                const int64_t w0 = ws[w], w1 = we[w];
                const int64_t kw = w1 - w0;
                if (kw == 8 && w + 1 < W_out && ws[w + 1] == w0 + 8 && we[w + 1] == w0 + 16) {
                    __m512 bv = _mm512_loadu_ps(base + h0 * W_in + w0);
                    __m512i bih = _mm512_set1_epi32(static_cast<int32_t>(h0));
                    __m512 nan_acc = bv;
                    for (int64_t ih = h0 + 1; ih < h1; ++ih) {
                        const __m512 v = _mm512_loadu_ps(base + ih * W_in + w0);
                        nan_acc = _mm512_add_ps(nan_acc, v);
                        const __mmask16 gt = _mm512_cmp_ps_mask(v, bv, _CMP_GT_OQ);
                        bv = _mm512_mask_mov_ps(bv, gt, v);
                        bih = _mm512_mask_mov_epi32(bih, gt, _mm512_set1_epi32(static_cast<int32_t>(ih)));
                    }
                    const __mmask16 nmask = _mm512_cmp_ps_mask(nan_acc, nan_acc, _CMP_UNORD_Q);
                    if (__builtin_expect((nmask & 0x00FFu) == 0, 1)) {
                        const __m256 bv_lo = _mm512_castps512_ps256(bv);
                        const __m256i bih_lo = _mm512_castsi512_si256(bih);
                        TP_FINISH_8_BIN_IDX(bv_lo, bih_lo, w0, W_in, orow[w], irow[w]);
                    } else {
                        adaptive_max_pool2d_idx_window_scalar(base, W_in, h0, h1, w0, w0 + 8, orow[w], irow[w]);
                    }
                    if (__builtin_expect((nmask & 0xFF00u) == 0, 1)) {
                        const __m256 bv_hi = _mm256_castpd_ps(_mm512_extractf64x4_pd(_mm512_castps_pd(bv), 1));
                        const __m256i bih_hi = _mm512_extracti64x4_epi64(bih, 1);
                        TP_FINISH_8_BIN_IDX(bv_hi, bih_hi, w0 + 8, W_in, orow[w + 1], irow[w + 1]);
                    } else {
                        adaptive_max_pool2d_idx_window_scalar(base, W_in, h0, h1, w0 + 8, w0 + 16, orow[w + 1], irow[w + 1]);
                    }
                    w += 2;
                    continue;
                }
                if (kw == 8) {
                    __m256 bv = _mm256_loadu_ps(base + h0 * W_in + w0);
                    __m256i bih = _mm256_set1_epi32(static_cast<int32_t>(h0));
                    __m256 nan_acc = bv;
                    for (int64_t ih = h0 + 1; ih < h1; ++ih) {
                        const __m256 v = _mm256_loadu_ps(base + ih * W_in + w0);
                        nan_acc = _mm256_add_ps(nan_acc, v);
                        const __m256 gt = _mm256_cmp_ps(v, bv, _CMP_GT_OQ);
                        bv = _mm256_blendv_ps(bv, v, gt);
                        bih = _mm256_blendv_epi8(bih, _mm256_set1_epi32(static_cast<int32_t>(ih)), _mm256_castps_si256(gt));
                    }
                    if (__builtin_expect(_mm256_movemask_ps(_mm256_cmp_ps(nan_acc, nan_acc, _CMP_UNORD_Q)) == 0, 1)) {
                        TP_FINISH_8_BIN_IDX(bv, bih, w0, W_in, orow[w], irow[w]);
                    } else {
                        adaptive_max_pool2d_idx_window_scalar(base, W_in, h0, h1, w0, w1, orow[w], irow[w]);
                    }
                } else if (kw >= 8) {
                    float best_v = -std::numeric_limits<float>::infinity();
                    int64_t best_off = std::numeric_limits<int64_t>::max();
                    bool has_nan = false;
                    int64_t iw = w0;
                    for (; iw + 16 <= w1; iw += 16) {
                        __m512 bv = _mm512_loadu_ps(base + h0 * W_in + iw);
                        __m512i bih = _mm512_set1_epi32(static_cast<int32_t>(h0));
                        __m512 nan_acc = bv;
                        for (int64_t ih = h0 + 1; ih < h1; ++ih) {
                            const __m512 v = _mm512_loadu_ps(base + ih * W_in + iw);
                            nan_acc = _mm512_add_ps(nan_acc, v);
                            const __mmask16 gt = _mm512_cmp_ps_mask(v, bv, _CMP_GT_OQ);
                            bv = _mm512_mask_mov_ps(bv, gt, v);
                            bih = _mm512_mask_mov_epi32(bih, gt, _mm512_set1_epi32(static_cast<int32_t>(ih)));
                        }
                        if (__builtin_expect(_mm512_cmp_ps_mask(nan_acc, nan_acc, _CMP_UNORD_Q) != 0, 0)) {
                            has_nan = true;
                            break;
                        }
                        float cv;
                        int64_t coff;
                        const __m256 bv_lo = _mm512_castps512_ps256(bv);
                        const __m256i bih_lo = _mm512_castsi512_si256(bih);
                        TP_FINISH_8_BIN_IDX(bv_lo, bih_lo, iw, W_in, cv, coff);
                        if (cv > best_v || (cv == best_v && coff < best_off)) { best_v = cv; best_off = coff; }
                        const __m256 bv_hi = _mm256_castpd_ps(_mm512_extractf64x4_pd(_mm512_castps_pd(bv), 1));
                        const __m256i bih_hi = _mm512_extracti64x4_epi64(bih, 1);
                        TP_FINISH_8_BIN_IDX(bv_hi, bih_hi, iw + 8, W_in, cv, coff);
                        if (cv > best_v || (cv == best_v && coff < best_off)) { best_v = cv; best_off = coff; }
                    }
                    if (!has_nan) {
                        for (; iw + 8 <= w1; iw += 8) {
                            __m256 bv = _mm256_loadu_ps(base + h0 * W_in + iw);
                            __m256i bih = _mm256_set1_epi32(static_cast<int32_t>(h0));
                            __m256 nan_acc = bv;
                            for (int64_t ih = h0 + 1; ih < h1; ++ih) {
                                const __m256 v = _mm256_loadu_ps(base + ih * W_in + iw);
                                nan_acc = _mm256_add_ps(nan_acc, v);
                                const __m256 gt = _mm256_cmp_ps(v, bv, _CMP_GT_OQ);
                                bv = _mm256_blendv_ps(bv, v, gt);
                                bih = _mm256_blendv_epi8(bih, _mm256_set1_epi32(static_cast<int32_t>(ih)), _mm256_castps_si256(gt));
                            }
                            if (__builtin_expect(_mm256_movemask_ps(_mm256_cmp_ps(nan_acc, nan_acc, _CMP_UNORD_Q)) != 0, 0)) {
                                has_nan = true;
                                break;
                            }
                            float cv;
                            int64_t coff;
                            TP_FINISH_8_BIN_IDX(bv, bih, iw, W_in, cv, coff);
                            if (cv > best_v || (cv == best_v && coff < best_off)) { best_v = cv; best_off = coff; }
                        }
                    }
                    if (!has_nan && iw < w1) {
                        for (int64_t ih = h0; ih < h1 && !has_nan; ++ih) {
                            const float* row = base + ih * W_in;
                            for (int64_t j = iw; j < w1; ++j) {
                                const float val = row[j];
                                if (std::isnan(val)) { has_nan = true; break; }
                                const int64_t off = ih * W_in + j;
                                if (val > best_v || (val == best_v && off < best_off)) {
                                    best_v = val;
                                    best_off = off;
                                }
                            }
                        }
                    }
                    if (has_nan) {
                        adaptive_max_pool2d_idx_window_scalar(base, W_in, h0, h1, w0, w1, orow[w], irow[w]);
                    } else {
                        orow[w] = best_v;
                        irow[w] = best_off;
                    }
                } else if (kw >= 4) {
                    __m128 bv = _mm_loadu_ps(base + h0 * W_in + w0);
                    __m128i bih = _mm_set1_epi32(static_cast<int32_t>(h0));
                    __m128 nan_acc = bv;
                    for (int64_t ih = h0 + 1; ih < h1; ++ih) {
                        const __m128 v = _mm_loadu_ps(base + ih * W_in + w0);
                        nan_acc = _mm_add_ps(nan_acc, v);
                        const __m128 gt = _mm_cmpgt_ps(v, bv);
                        bv = _mm_blendv_ps(bv, v, gt);
                        bih = _mm_blendv_epi8(bih, _mm_set1_epi32(static_cast<int32_t>(ih)), _mm_castps_si128(gt));
                    }
                    bool has_nan = _mm_movemask_ps(_mm_cmpunord_ps(nan_acc, nan_acc)) != 0;
                    float best_v = -std::numeric_limits<float>::infinity();
                    int64_t best_off = std::numeric_limits<int64_t>::max();
                    if (!has_nan) {
                        TP_FINISH_4_BIN_IDX(bv, bih, w0, W_in, best_v, best_off);
                        for (int64_t ih = h0; ih < h1 && !has_nan; ++ih) {
                            const float* row = base + ih * W_in;
                            for (int64_t j = w0 + 4; j < w1; ++j) {
                                const float val = row[j];
                                if (std::isnan(val)) { has_nan = true; break; }
                                const int64_t off = ih * W_in + j;
                                if (val > best_v || (val == best_v && off < best_off)) {
                                    best_v = val;
                                    best_off = off;
                                }
                            }
                        }
                    }
                    if (has_nan) {
                        adaptive_max_pool2d_idx_window_scalar(base, W_in, h0, h1, w0, w1, orow[w], irow[w]);
                    } else {
                        orow[w] = best_v;
                        irow[w] = best_off;
                    }
                } else {
                    adaptive_max_pool2d_idx_window_scalar(base, W_in, h0, h1, w0, w1, orow[w], irow[w]);
                }
                ++w;
            }
        }
    }
}

__attribute__((target("avx2"), noinline))
static void adaptive_max_pool2d_idx_f32_planes_avx2(
        const float* __restrict in, float* __restrict out, int64_t* __restrict indices,
        int64_t nc_begin, int64_t nc_end,
        int64_t H_in, int64_t W_in, int64_t H_out, int64_t W_out,
        const int64_t* hs, const int64_t* he,
        const int64_t* ws, const int64_t* we) {
    const int64_t in_plane = H_in * W_in;
    const int64_t out_plane = H_out * W_out;
    for (int64_t nc = nc_begin; nc < nc_end; ++nc) {
        const float* base = in + nc * in_plane;
        float* obase = out + nc * out_plane;
        int64_t* ibase = indices + nc * out_plane;
        for (int64_t h = 0; h < H_out; ++h) {
            const int64_t h0 = hs[h], h1 = he[h];
            float* orow = obase + h * W_out;
            int64_t* irow = ibase + h * W_out;
            for (int64_t w = 0; w < W_out; ++w) {
                const int64_t w0 = ws[w], w1 = we[w];
                const int64_t kw = w1 - w0;
                if (kw == 8) {
                    __m256 bv = _mm256_loadu_ps(base + h0 * W_in + w0);
                    __m256i bih = _mm256_set1_epi32(static_cast<int32_t>(h0));
                    __m256 nan_acc = bv;
                    for (int64_t ih = h0 + 1; ih < h1; ++ih) {
                        const __m256 v = _mm256_loadu_ps(base + ih * W_in + w0);
                        nan_acc = _mm256_add_ps(nan_acc, v);
                        const __m256 gt = _mm256_cmp_ps(v, bv, _CMP_GT_OQ);
                        bv = _mm256_blendv_ps(bv, v, gt);
                        bih = _mm256_blendv_epi8(bih, _mm256_set1_epi32(static_cast<int32_t>(ih)), _mm256_castps_si256(gt));
                    }
                    if (__builtin_expect(_mm256_movemask_ps(_mm256_cmp_ps(nan_acc, nan_acc, _CMP_UNORD_Q)) == 0, 1)) {
                        TP_FINISH_8_BIN_IDX(bv, bih, w0, W_in, orow[w], irow[w]);
                    } else {
                        adaptive_max_pool2d_idx_window_scalar(base, W_in, h0, h1, w0, w1, orow[w], irow[w]);
                    }
                } else if (kw >= 8) {
                    float best_v = -std::numeric_limits<float>::infinity();
                    int64_t best_off = std::numeric_limits<int64_t>::max();
                    bool has_nan = false;
                    int64_t iw = w0;
                    for (; iw + 8 <= w1; iw += 8) {
                        __m256 bv = _mm256_loadu_ps(base + h0 * W_in + iw);
                        __m256i bih = _mm256_set1_epi32(static_cast<int32_t>(h0));
                        __m256 nan_acc = bv;
                        for (int64_t ih = h0 + 1; ih < h1; ++ih) {
                            const __m256 v = _mm256_loadu_ps(base + ih * W_in + iw);
                            nan_acc = _mm256_add_ps(nan_acc, v);
                            const __m256 gt = _mm256_cmp_ps(v, bv, _CMP_GT_OQ);
                            bv = _mm256_blendv_ps(bv, v, gt);
                            bih = _mm256_blendv_epi8(bih, _mm256_set1_epi32(static_cast<int32_t>(ih)), _mm256_castps_si256(gt));
                        }
                        if (__builtin_expect(_mm256_movemask_ps(_mm256_cmp_ps(nan_acc, nan_acc, _CMP_UNORD_Q)) != 0, 0)) {
                            has_nan = true;
                            break;
                        }
                        float cv;
                        int64_t coff;
                        TP_FINISH_8_BIN_IDX(bv, bih, iw, W_in, cv, coff);
                        if (cv > best_v || (cv == best_v && coff < best_off)) { best_v = cv; best_off = coff; }
                    }
                    if (!has_nan && iw < w1) {
                        for (int64_t ih = h0; ih < h1 && !has_nan; ++ih) {
                            const float* row = base + ih * W_in;
                            for (int64_t j = iw; j < w1; ++j) {
                                const float val = row[j];
                                if (std::isnan(val)) { has_nan = true; break; }
                                const int64_t off = ih * W_in + j;
                                if (val > best_v || (val == best_v && off < best_off)) {
                                    best_v = val;
                                    best_off = off;
                                }
                            }
                        }
                    }
                    if (has_nan) {
                        adaptive_max_pool2d_idx_window_scalar(base, W_in, h0, h1, w0, w1, orow[w], irow[w]);
                    } else {
                        orow[w] = best_v;
                        irow[w] = best_off;
                    }
                } else if (kw >= 4) {
                    __m128 bv = _mm_loadu_ps(base + h0 * W_in + w0);
                    __m128i bih = _mm_set1_epi32(static_cast<int32_t>(h0));
                    __m128 nan_acc = bv;
                    for (int64_t ih = h0 + 1; ih < h1; ++ih) {
                        const __m128 v = _mm_loadu_ps(base + ih * W_in + w0);
                        nan_acc = _mm_add_ps(nan_acc, v);
                        const __m128 gt = _mm_cmpgt_ps(v, bv);
                        bv = _mm_blendv_ps(bv, v, gt);
                        bih = _mm_blendv_epi8(bih, _mm_set1_epi32(static_cast<int32_t>(ih)), _mm_castps_si128(gt));
                    }
                    bool has_nan = _mm_movemask_ps(_mm_cmpunord_ps(nan_acc, nan_acc)) != 0;
                    float best_v = -std::numeric_limits<float>::infinity();
                    int64_t best_off = std::numeric_limits<int64_t>::max();
                    if (!has_nan) {
                        TP_FINISH_4_BIN_IDX(bv, bih, w0, W_in, best_v, best_off);
                        for (int64_t ih = h0; ih < h1 && !has_nan; ++ih) {
                            const float* row = base + ih * W_in;
                            for (int64_t j = w0 + 4; j < w1; ++j) {
                                const float val = row[j];
                                if (std::isnan(val)) { has_nan = true; break; }
                                const int64_t off = ih * W_in + j;
                                if (val > best_v || (val == best_v && off < best_off)) {
                                    best_v = val;
                                    best_off = off;
                                }
                            }
                        }
                    }
                    if (has_nan) {
                        adaptive_max_pool2d_idx_window_scalar(base, W_in, h0, h1, w0, w1, orow[w], irow[w]);
                    } else {
                        orow[w] = best_v;
                        irow[w] = best_off;
                    }
                } else {
                    adaptive_max_pool2d_idx_window_scalar(base, W_in, h0, h1, w0, w1, orow[w], irow[w]);
                }
            }
        }
    }
}

#undef TP_FINISH_8_BIN_IDX
#undef TP_FINISH_4_BIN_IDX

__attribute__((target("avx512f"), noinline))
static void adaptive_max_pool2d_f32_planes_avx512(
        const float* __restrict in, float* __restrict out,
        int64_t nc_begin, int64_t nc_end,
        int64_t H_in, int64_t W_in, int64_t H_out, int64_t W_out,
        const int64_t* hs, const int64_t* he,
        const int64_t* ws, const int64_t* we) {
    const int64_t in_plane = H_in * W_in;
    const int64_t out_plane = H_out * W_out;
    for (int64_t nc = nc_begin; nc < nc_end; ++nc) {
        const float* base = in + nc * in_plane;
        float* obase = out + nc * out_plane;
        for (int64_t h = 0; h < H_out; ++h) {
            const int64_t h0 = hs[h], h1 = he[h];
            float* orow = obase + h * W_out;
            int64_t w = 0;
            while (w < W_out) {
                const int64_t w0 = ws[w], w1 = we[w];
                const int64_t kw = w1 - w0;
                if (kw == 8 && w + 1 < W_out && ws[w + 1] == w0 + 8 && we[w + 1] == w0 + 16) {
                    __m512 bv = _mm512_loadu_ps(base + h0 * W_in + w0);
                    for (int64_t ih = h0 + 1; ih < h1; ++ih) {
                        bv = max_nan_avx512(bv, _mm512_loadu_ps(base + ih * W_in + w0));
                    }
                    const __m256 lo8 = _mm512_castps512_ps256(bv);
                    const __m256 hi8 = _mm256_castpd_ps(_mm512_extractf64x4_pd(_mm512_castps_pd(bv), 1));
                    const __m128 l4 = max_nan_sse(_mm256_castps256_ps128(lo8), _mm256_extractf128_ps(lo8, 1));
                    const __m128 l2 = max_nan_sse(l4, _mm_movehl_ps(l4, l4));
                    orow[w] = _mm_cvtss_f32(max_nan_sse(l2, _mm_shuffle_ps(l2, l2, 1)));
                    const __m128 h4 = max_nan_sse(_mm256_castps256_ps128(hi8), _mm256_extractf128_ps(hi8, 1));
                    const __m128 h2 = max_nan_sse(h4, _mm_movehl_ps(h4, h4));
                    orow[w + 1] = _mm_cvtss_f32(max_nan_sse(h2, _mm_shuffle_ps(h2, h2, 1)));
                    w += 2;
                    continue;
                }
                if (kw >= 8) {
                    __m256 bv = _mm256_loadu_ps(base + h0 * W_in + w0);
                    const int64_t w_vec = w0 + (kw & ~int64_t(7));
                    for (int64_t iw = w0 + 8; iw < w_vec; iw += 8) {
                        bv = max_nan_avx2(bv, _mm256_loadu_ps(base + h0 * W_in + iw));
                    }
                    for (int64_t ih = h0 + 1; ih < h1; ++ih) {
                        const float* row = base + ih * W_in;
                        for (int64_t iw = w0; iw < w_vec; iw += 8) {
                            bv = max_nan_avx2(bv, _mm256_loadu_ps(row + iw));
                        }
                    }
                    const __m128 m4 = max_nan_sse(_mm256_castps256_ps128(bv), _mm256_extractf128_ps(bv, 1));
                    const __m128 m2 = max_nan_sse(m4, _mm_movehl_ps(m4, m4));
                    float best = _mm_cvtss_f32(max_nan_sse(m2, _mm_shuffle_ps(m2, m2, 1)));
                    for (int64_t ih = h0; ih < h1; ++ih) {
                        const float* row = base + ih * W_in;
                        for (int64_t iw = w_vec; iw < w1; ++iw) {
                            const float val = row[iw];
                            if ((val > best) || std::isnan(val)) best = val;
                        }
                    }
                    orow[w] = best;
                } else {
                    orow[w] = adaptive_max_pool2d_val_window_scalar(base, W_in, h0, h1, w0, w1);
                }
                ++w;
            }
        }
    }
}

__attribute__((target("avx2"), noinline))
static void adaptive_max_pool2d_f32_planes_avx2(
        const float* __restrict in, float* __restrict out,
        int64_t nc_begin, int64_t nc_end,
        int64_t H_in, int64_t W_in, int64_t H_out, int64_t W_out,
        const int64_t* hs, const int64_t* he,
        const int64_t* ws, const int64_t* we) {
    const int64_t in_plane = H_in * W_in;
    const int64_t out_plane = H_out * W_out;
    for (int64_t nc = nc_begin; nc < nc_end; ++nc) {
        const float* base = in + nc * in_plane;
        float* obase = out + nc * out_plane;
        for (int64_t h = 0; h < H_out; ++h) {
            const int64_t h0 = hs[h], h1 = he[h];
            float* orow = obase + h * W_out;
            for (int64_t w = 0; w < W_out; ++w) {
                const int64_t w0 = ws[w], w1 = we[w];
                const int64_t kw = w1 - w0;
                if (kw >= 8) {
                    __m256 bv = _mm256_loadu_ps(base + h0 * W_in + w0);
                    const int64_t w_vec = w0 + (kw & ~int64_t(7));
                    for (int64_t iw = w0 + 8; iw < w_vec; iw += 8) {
                        bv = max_nan_avx2(bv, _mm256_loadu_ps(base + h0 * W_in + iw));
                    }
                    for (int64_t ih = h0 + 1; ih < h1; ++ih) {
                        const float* row = base + ih * W_in;
                        for (int64_t iw = w0; iw < w_vec; iw += 8) {
                            bv = max_nan_avx2(bv, _mm256_loadu_ps(row + iw));
                        }
                    }
                    const __m128 m4 = max_nan_sse(_mm256_castps256_ps128(bv), _mm256_extractf128_ps(bv, 1));
                    const __m128 m2 = max_nan_sse(m4, _mm_movehl_ps(m4, m4));
                    float best = _mm_cvtss_f32(max_nan_sse(m2, _mm_shuffle_ps(m2, m2, 1)));
                    for (int64_t ih = h0; ih < h1; ++ih) {
                        const float* row = base + ih * W_in;
                        for (int64_t iw = w_vec; iw < w1; ++iw) {
                            const float val = row[iw];
                            if ((val > best) || std::isnan(val)) best = val;
                        }
                    }
                    orow[w] = best;
                } else {
                    orow[w] = adaptive_max_pool2d_val_window_scalar(base, W_in, h0, h1, w0, w1);
                }
            }
        }
    }
}
#elif defined(__aarch64__)
static inline void avg_pool3d_f32_k2s2_neon(
        const float* in, float* out,
        int64_t nc_begin, int64_t nc_end,
        int64_t D, int64_t H, int64_t W,
        int64_t oD, int64_t oH, int64_t oW, float inv_div) {
    const float32x4_t vinv = vdupq_n_f32(inv_div);
    const int64_t in_slice = H * W;
    const int64_t in_vol = D * in_slice;
    const int64_t out_vol = oD * oH * oW;
    for (int64_t nc = nc_begin; nc < nc_end; ++nc) {
        const float* vin = in + nc * in_vol;
        float* vout = out + nc * out_vol;
        for (int64_t od = 0; od < oD; ++od) {
            const float* s0 = vin + (2 * od) * in_slice;
            const float* s1 = s0 + in_slice;
            for (int64_t oh = 0; oh < oH; ++oh) {
                const float* r00 = s0 + (2 * oh) * W;
                const float* r01 = r00 + W;
                const float* r10 = s1 + (2 * oh) * W;
                const float* r11 = r10 + W;
                float* dst = vout + (od * oH + oh) * oW;
                int64_t ow = 0;
                for (; ow + 4 <= oW; ow += 4) {
                    const float32x4_t a0 = vaddq_f32(
                        vaddq_f32(vld1q_f32(r00 + 2 * ow), vld1q_f32(r01 + 2 * ow)),
                        vaddq_f32(vld1q_f32(r10 + 2 * ow), vld1q_f32(r11 + 2 * ow)));
                    const float32x4_t a1 = vaddq_f32(
                        vaddq_f32(vld1q_f32(r00 + 2 * ow + 4), vld1q_f32(r01 + 2 * ow + 4)),
                        vaddq_f32(vld1q_f32(r10 + 2 * ow + 4), vld1q_f32(r11 + 2 * ow + 4)));
                    vst1q_f32(dst + ow, vmulq_f32(vpaddq_f32(a0, a1), vinv));
                }
                for (; ow < oW; ++ow) {
                    const float sum = r00[2 * ow] + r00[2 * ow + 1] + r01[2 * ow] + r01[2 * ow + 1]
                                    + r10[2 * ow] + r10[2 * ow + 1] + r11[2 * ow] + r11[2 * ow + 1];
                    dst[ow] = sum * inv_div;
                }
            }
        }
    }
}

static inline void avg_pool2d_f32_k1x2s2_neon(
        const float* in, float* out,
        int64_t row_begin, int64_t row_end,
        int64_t W_in, int64_t W_out, float inv_div) {
    const float32x4_t vinv = vdupq_n_f32(inv_div);
    for (int64_t r = row_begin; r < row_end; ++r) {
        const float* src = in + r * W_in;
        float* dst = out + r * W_out;
        int64_t w = 0;
        for (; w + 8 <= W_out; w += 8) {
            const float32x4_t v0 = vld1q_f32(src + 2 * w);
            const float32x4_t v1 = vld1q_f32(src + 2 * w + 4);
            const float32x4_t v2 = vld1q_f32(src + 2 * w + 8);
            const float32x4_t v3 = vld1q_f32(src + 2 * w + 12);
            vst1q_f32(dst + w, vmulq_f32(vpaddq_f32(v0, v1), vinv));
            vst1q_f32(dst + w + 4, vmulq_f32(vpaddq_f32(v2, v3), vinv));
        }
        for (; w + 4 <= W_out; w += 4) {
            const float32x4_t v0 = vld1q_f32(src + 2 * w);
            const float32x4_t v1 = vld1q_f32(src + 2 * w + 4);
            vst1q_f32(dst + w, vmulq_f32(vpaddq_f32(v0, v1), vinv));
        }
        for (; w < W_out; ++w) {
            dst[w] = (src[2 * w] + src[2 * w + 1]) * inv_div;
        }
    }
}

static inline void avg_pool2d_f32_k2x2s2_neon(
        const float* in, float* out,
        int64_t nc_begin, int64_t nc_end,
        int64_t H_in, int64_t W_in, int64_t H_out, int64_t W_out, float inv_div) {
    const float32x4_t vinv = vdupq_n_f32(inv_div);
    const int64_t in_plane = H_in * W_in;
    const int64_t out_plane = H_out * W_out;
    for (int64_t nc = nc_begin; nc < nc_end; ++nc) {
        const float* pin = in + nc * in_plane;
        float* pout = out + nc * out_plane;
        for (int64_t h = 0; h < H_out; ++h) {
            const float* r0 = pin + (2 * h) * W_in;
            const float* r1 = r0 + W_in;
            float* dst = pout + h * W_out;
            int64_t w = 0;
            for (; w + 4 <= W_out; w += 4) {
                const float32x4_t s0 = vaddq_f32(vld1q_f32(r0 + 2 * w), vld1q_f32(r1 + 2 * w));
                const float32x4_t s1 = vaddq_f32(vld1q_f32(r0 + 2 * w + 4), vld1q_f32(r1 + 2 * w + 4));
                vst1q_f32(dst + w, vmulq_f32(vpaddq_f32(s0, s1), vinv));
            }
            for (; w < W_out; ++w) {
                dst[w] = (r0[2 * w] + r0[2 * w + 1] + r1[2 * w] + r1[2 * w + 1]) * inv_div;
            }
        }
    }
}

static inline void max_pool2d_f32_k2s2_neon(
        const float* in, float* out,
        int64_t nc_begin, int64_t nc_end,
        int64_t H_in, int64_t W_in, int64_t H_out, int64_t W_out) {
    const int64_t in_plane = H_in * W_in;
    const int64_t out_plane = H_out * W_out;
    for (int64_t nc = nc_begin; nc < nc_end; ++nc) {
        const float* pin = in + nc * in_plane;
        float* pout = out + nc * out_plane;
        for (int64_t h = 0; h < H_out; ++h) {
            const float* r0 = pin + (2 * h) * W_in;
            const float* r1 = r0 + W_in;
            float* dst = pout + h * W_out;
            int64_t w = 0;
            for (; w + 4 <= W_out; w += 4) {
                const float32x4_t m0 = vmaxq_f32(vld1q_f32(r0 + 2 * w), vld1q_f32(r1 + 2 * w));
                const float32x4_t m1 = vmaxq_f32(vld1q_f32(r0 + 2 * w + 4), vld1q_f32(r1 + 2 * w + 4));
                vst1q_f32(dst + w, vmaxq_f32(vuzp1q_f32(m0, m1), vuzp2q_f32(m0, m1)));
            }
            for (; w < W_out; ++w) {
                float best = r0[2 * w];
                const float vals[3] = {r0[2 * w + 1], r1[2 * w], r1[2 * w + 1]};
                for (int k = 0; k < 3; ++k) {
                    if ((vals[k] > best) || std::isnan(vals[k])) best = vals[k];
                }
                dst[w] = best;
            }
        }
    }
}

static inline void max_pool3d_f32_k2s2_neon(
        const float* in, float* out,
        int64_t nc_begin, int64_t nc_end,
        int64_t D_in, int64_t H_in, int64_t W_in,
        int64_t D_out, int64_t H_out, int64_t W_out) {
    const int64_t in_slice = H_in * W_in;
    const int64_t in_vol = D_in * in_slice;
    const int64_t out_vol = D_out * H_out * W_out;
    for (int64_t nc = nc_begin; nc < nc_end; ++nc) {
        const float* vin = in + nc * in_vol;
        float* vout = out + nc * out_vol;
        for (int64_t d = 0; d < D_out; ++d) {
            const float* s0 = vin + (2 * d) * in_slice;
            const float* s1 = s0 + in_slice;
            for (int64_t h = 0; h < H_out; ++h) {
                const float* r00 = s0 + (2 * h) * W_in;
                const float* r01 = r00 + W_in;
                const float* r10 = s1 + (2 * h) * W_in;
                const float* r11 = r10 + W_in;
                float* dst = vout + (d * H_out + h) * W_out;
                int64_t w = 0;
                for (; w + 4 <= W_out; w += 4) {
                    const float32x4_t m0 = vmaxq_f32(
                        vmaxq_f32(vld1q_f32(r00 + 2 * w), vld1q_f32(r01 + 2 * w)),
                        vmaxq_f32(vld1q_f32(r10 + 2 * w), vld1q_f32(r11 + 2 * w)));
                    const float32x4_t m1 = vmaxq_f32(
                        vmaxq_f32(vld1q_f32(r00 + 2 * w + 4), vld1q_f32(r01 + 2 * w + 4)),
                        vmaxq_f32(vld1q_f32(r10 + 2 * w + 4), vld1q_f32(r11 + 2 * w + 4)));
                    vst1q_f32(dst + w, vmaxq_f32(vuzp1q_f32(m0, m1), vuzp2q_f32(m0, m1)));
                }
                for (; w < W_out; ++w) {
                    float best = r00[2 * w];
                    const float vals[7] = {
                        r00[2 * w + 1], r01[2 * w], r01[2 * w + 1],
                        r10[2 * w], r10[2 * w + 1], r11[2 * w], r11[2 * w + 1]
                    };
                    for (int k = 0; k < 7; ++k) {
                        if ((vals[k] > best) || std::isnan(vals[k])) best = vals[k];
                    }
                    dst[w] = best;
                }
            }
        }
    }
}

static inline void adaptive_avg_pool2d_f32_planes_neon(
        const float* in, float* out,
        int64_t nc_begin, int64_t nc_end,
        int64_t H_in, int64_t W_in, int64_t H_out, int64_t W_out,
        const int64_t* hs, const int64_t* he,
        const int64_t* ws, const int64_t* we) {
    const int64_t in_plane = H_in * W_in;
    const int64_t out_plane = H_out * W_out;
    for (int64_t nc = nc_begin; nc < nc_end; ++nc) {
        const float* base = in + nc * in_plane;
        float* obase = out + nc * out_plane;
        for (int64_t h = 0; h < H_out; ++h) {
            const int64_t h0 = hs[h], h1 = he[h];
            const int64_t kh = h1 - h0;
            float* orow = obase + h * W_out;
            for (int64_t w = 0; w < W_out; ++w) {
                const int64_t w0 = ws[w], w1 = we[w];
                const int64_t kw = w1 - w0;
                const float inv = 1.0f / static_cast<float>(kh * kw);
                float total = 0.0f;
                if (kw == 8) {
                    float32x4_t a0 = vdupq_n_f32(0.0f), a1 = vdupq_n_f32(0.0f);
                    float32x4_t a2 = vdupq_n_f32(0.0f), a3 = vdupq_n_f32(0.0f);
                    int64_t ih = h0;
                    for (; ih + 2 <= h1; ih += 2) {
                        const float* r0 = base + ih * W_in + w0;
                        const float* r1 = r0 + W_in;
                        a0 = vaddq_f32(a0, vld1q_f32(r0));
                        a1 = vaddq_f32(a1, vld1q_f32(r0 + 4));
                        a2 = vaddq_f32(a2, vld1q_f32(r1));
                        a3 = vaddq_f32(a3, vld1q_f32(r1 + 4));
                    }
                    a0 = vaddq_f32(a0, a2);
                    a1 = vaddq_f32(a1, a3);
                    for (; ih < h1; ++ih) {
                        const float* row = base + ih * W_in + w0;
                        a0 = vaddq_f32(a0, vld1q_f32(row));
                        a1 = vaddq_f32(a1, vld1q_f32(row + 4));
                    }
                    total = vaddvq_f32(vaddq_f32(a0, a1));
                } else if (kw >= 8) {
                    float32x4_t a0 = vdupq_n_f32(0.0f), a1 = vdupq_n_f32(0.0f);
                    const int64_t w_vec = w0 + (kw & ~int64_t(7));
                    for (int64_t ih = h0; ih < h1; ++ih) {
                        const float* row = base + ih * W_in;
                        for (int64_t iw = w0; iw < w_vec; iw += 8) {
                            a0 = vaddq_f32(a0, vld1q_f32(row + iw));
                            a1 = vaddq_f32(a1, vld1q_f32(row + iw + 4));
                        }
                        for (int64_t iw = w_vec; iw < w1; ++iw) total += row[iw];
                    }
                    total += vaddvq_f32(vaddq_f32(a0, a1));
                } else if (kw >= 4) {
                    float32x4_t a0 = vdupq_n_f32(0.0f);
                    const int64_t w_vec = w0 + (kw & ~int64_t(3));
                    for (int64_t ih = h0; ih < h1; ++ih) {
                        const float* row = base + ih * W_in;
                        for (int64_t iw = w0; iw < w_vec; iw += 4) {
                            a0 = vaddq_f32(a0, vld1q_f32(row + iw));
                        }
                        for (int64_t iw = w_vec; iw < w1; ++iw) total += row[iw];
                    }
                    total += vaddvq_f32(a0);
                } else {
                    for (int64_t ih = h0; ih < h1; ++ih) {
                        const float* row = base + ih * W_in;
                        for (int64_t iw = w0; iw < w1; ++iw) total += row[iw];
                    }
                }
                orow[w] = total * inv;
            }
        }
    }
}

static inline void adaptive_max_pool2d_idx_window_scalar(
        const float* base, int64_t W_in,
        int64_t h0, int64_t h1, int64_t w0, int64_t w1,
        float& out_v, int64_t& out_idx) {
    float max_val = base[h0 * W_in + w0];
    int64_t max_off = h0 * W_in + w0;
    for (int64_t ih = h0; ih < h1; ++ih) {
        const float* row = base + ih * W_in;
        for (int64_t iw = w0; iw < w1; ++iw) {
            const float val = row[iw];
            if ((val > max_val) || std::isnan(val)) {
                max_val = val;
                max_off = ih * W_in + iw;
            }
        }
    }
    out_v = max_val;
    out_idx = max_off;
}

static inline float adaptive_max_pool2d_val_window_scalar(
        const float* base, int64_t W_in,
        int64_t h0, int64_t h1, int64_t w0, int64_t w1) {
    float max_val = -std::numeric_limits<float>::infinity();
    for (int64_t ih = h0; ih < h1; ++ih) {
        const float* row = base + ih * W_in;
        for (int64_t iw = w0; iw < w1; ++iw) {
            const float val = row[iw];
            if ((val > max_val) || std::isnan(val)) max_val = val;
        }
    }
    return max_val;
}

static inline void adaptive_max_pool2d_idx_f32_planes_neon(
        const float* __restrict in, float* __restrict out, int64_t* __restrict indices,
        int64_t nc_begin, int64_t nc_end,
        int64_t H_in, int64_t W_in, int64_t H_out, int64_t W_out,
        const int64_t* hs, const int64_t* he,
        const int64_t* ws, const int64_t* we) {
    const int64_t in_plane = H_in * W_in;
    const int64_t out_plane = H_out * W_out;
    for (int64_t nc = nc_begin; nc < nc_end; ++nc) {
        const float* base = in + nc * in_plane;
        float* obase = out + nc * out_plane;
        int64_t* ibase = indices + nc * out_plane;
        for (int64_t h = 0; h < H_out; ++h) {
            const int64_t h0 = hs[h], h1 = he[h];
            float* orow = obase + h * W_out;
            int64_t* irow = ibase + h * W_out;
            for (int64_t w = 0; w < W_out; ++w) {
                const int64_t w0 = ws[w], w1 = we[w];
                const int64_t kw = w1 - w0;
                if (kw == 8) {
                    const float* r0 = base + h0 * W_in + w0;
                    float32x4_t bv0 = vld1q_f32(r0);
                    float32x4_t bv1 = vld1q_f32(r0 + 4);
                    int32x4_t bih0 = vdupq_n_s32(static_cast<int32_t>(h0));
                    int32x4_t bih1 = bih0;
                    float32x4_t nan0 = bv0, nan1 = bv1;
                    for (int64_t ih = h0 + 1; ih < h1; ++ih) {
                        const float* row = base + ih * W_in + w0;
                        const float32x4_t v0 = vld1q_f32(row);
                        const float32x4_t v1 = vld1q_f32(row + 4);
                        const int32x4_t vih = vdupq_n_s32(static_cast<int32_t>(ih));
                        nan0 = vaddq_f32(nan0, v0);
                        nan1 = vaddq_f32(nan1, v1);
                        const uint32x4_t gt0 = vcgtq_f32(v0, bv0);
                        const uint32x4_t gt1 = vcgtq_f32(v1, bv1);
                        bv0 = vbslq_f32(gt0, v0, bv0);
                        bv1 = vbslq_f32(gt1, v1, bv1);
                        bih0 = vbslq_s32(gt0, vih, bih0);
                        bih1 = vbslq_s32(gt1, vih, bih1);
                    }
                    const float32x4_t nan_tot = vaddq_f32(nan0, nan1);
                    if (__builtin_expect(vminvq_u32(vceqq_f32(nan_tot, nan_tot)) != 0, 1)) {
                        const float mv = std::max(vmaxvq_f32(bv0), vmaxvq_f32(bv1));
                        const float32x4_t vmv = vdupq_n_f32(mv);
                        alignas(16) uint32_t eq0[4], eq1[4];
                        alignas(16) int32_t ih0[4], ih1[4];
                        vst1q_u32(eq0, vceqq_f32(bv0, vmv));
                        vst1q_u32(eq1, vceqq_f32(bv1, vmv));
                        vst1q_s32(ih0, bih0);
                        vst1q_s32(ih1, bih1);
                        int64_t best_off = std::numeric_limits<int64_t>::max();
                        for (int j = 0; j < 4; ++j) {
                            if (eq0[j]) {
                                const int64_t off = static_cast<int64_t>(ih0[j]) * W_in + (w0 + j);
                                if (off < best_off) best_off = off;
                            }
                            if (eq1[j]) {
                                const int64_t off = static_cast<int64_t>(ih1[j]) * W_in + (w0 + 4 + j);
                                if (off < best_off) best_off = off;
                            }
                        }
                        orow[w] = mv;
                        irow[w] = best_off;
                    } else {
                        adaptive_max_pool2d_idx_window_scalar(base, W_in, h0, h1, w0, w1, orow[w], irow[w]);
                    }
                } else if (kw >= 4) {
                    float best_v = -std::numeric_limits<float>::infinity();
                    int64_t best_off = std::numeric_limits<int64_t>::max();
                    bool has_nan = false;
                    int64_t iw = w0;
                    for (; iw + 4 <= w1; iw += 4) {
                        float32x4_t bv = vld1q_f32(base + h0 * W_in + iw);
                        int32x4_t bih = vdupq_n_s32(static_cast<int32_t>(h0));
                        float32x4_t nan_acc = bv;
                        for (int64_t ih = h0 + 1; ih < h1; ++ih) {
                            const float32x4_t v = vld1q_f32(base + ih * W_in + iw);
                            nan_acc = vaddq_f32(nan_acc, v);
                            const uint32x4_t gt = vcgtq_f32(v, bv);
                            bv = vbslq_f32(gt, v, bv);
                            bih = vbslq_s32(gt, vdupq_n_s32(static_cast<int32_t>(ih)), bih);
                        }
                        if (__builtin_expect(vminvq_u32(vceqq_f32(nan_acc, nan_acc)) == 0, 0)) {
                            has_nan = true;
                            break;
                        }
                        const float mv = vmaxvq_f32(bv);
                        if (mv >= best_v) {
                            alignas(16) uint32_t eq[4];
                            alignas(16) int32_t iha[4];
                            vst1q_u32(eq, vceqq_f32(bv, vdupq_n_f32(mv)));
                            vst1q_s32(iha, bih);
                            int64_t coff = std::numeric_limits<int64_t>::max();
                            for (int j = 0; j < 4; ++j) {
                                if (eq[j]) {
                                    const int64_t off = static_cast<int64_t>(iha[j]) * W_in + (iw + j);
                                    if (off < coff) coff = off;
                                }
                            }
                            if (mv > best_v || coff < best_off) {
                                best_v = mv;
                                best_off = coff;
                            }
                        }
                    }
                    if (!has_nan && iw < w1) {
                        for (int64_t ih = h0; ih < h1 && !has_nan; ++ih) {
                            const float* row = base + ih * W_in;
                            for (int64_t j = iw; j < w1; ++j) {
                                const float val = row[j];
                                if (std::isnan(val)) { has_nan = true; break; }
                                const int64_t off = ih * W_in + j;
                                if (val > best_v || (val == best_v && off < best_off)) {
                                    best_v = val;
                                    best_off = off;
                                }
                            }
                        }
                    }
                    if (has_nan) {
                        adaptive_max_pool2d_idx_window_scalar(base, W_in, h0, h1, w0, w1, orow[w], irow[w]);
                    } else {
                        orow[w] = best_v;
                        irow[w] = best_off;
                    }
                } else {
                    adaptive_max_pool2d_idx_window_scalar(base, W_in, h0, h1, w0, w1, orow[w], irow[w]);
                }
            }
        }
    }
}

static inline void adaptive_max_pool2d_f32_planes_neon(
        const float* __restrict in, float* __restrict out,
        int64_t nc_begin, int64_t nc_end,
        int64_t H_in, int64_t W_in, int64_t H_out, int64_t W_out,
        const int64_t* hs, const int64_t* he,
        const int64_t* ws, const int64_t* we) {
    const int64_t in_plane = H_in * W_in;
    const int64_t out_plane = H_out * W_out;
    for (int64_t nc = nc_begin; nc < nc_end; ++nc) {
        const float* base = in + nc * in_plane;
        float* obase = out + nc * out_plane;
        for (int64_t h = 0; h < H_out; ++h) {
            const int64_t h0 = hs[h], h1 = he[h];
            float* orow = obase + h * W_out;
            for (int64_t w = 0; w < W_out; ++w) {
                const int64_t w0 = ws[w], w1 = we[w];
                const int64_t kw = w1 - w0;
                if (kw == 8) {
                    const float* r0 = base + h0 * W_in + w0;
                    float32x4_t m0 = vld1q_f32(r0);
                    float32x4_t m1 = vld1q_f32(r0 + 4);
                    for (int64_t ih = h0 + 1; ih < h1; ++ih) {
                        const float* row = base + ih * W_in + w0;
                        m0 = vmaxq_f32(m0, vld1q_f32(row));
                        m1 = vmaxq_f32(m1, vld1q_f32(row + 4));
                    }
                    orow[w] = vmaxvq_f32(vmaxq_f32(m0, m1));
                } else if (kw >= 4) {
                    float32x4_t m0 = vld1q_f32(base + h0 * W_in + w0);
                    const int64_t w_vec = w0 + (kw & ~int64_t(3));
                    for (int64_t iw = w0 + 4; iw < w_vec; iw += 4) {
                        m0 = vmaxq_f32(m0, vld1q_f32(base + h0 * W_in + iw));
                    }
                    for (int64_t ih = h0 + 1; ih < h1; ++ih) {
                        const float* row = base + ih * W_in;
                        for (int64_t iw = w0; iw < w_vec; iw += 4) {
                            m0 = vmaxq_f32(m0, vld1q_f32(row + iw));
                        }
                    }
                    float best = vmaxvq_f32(m0);
                    for (int64_t ih = h0; ih < h1; ++ih) {
                        const float* row = base + ih * W_in;
                        for (int64_t iw = w_vec; iw < w1; ++iw) {
                            const float val = row[iw];
                            if ((val > best) || std::isnan(val)) best = val;
                        }
                    }
                    orow[w] = best;
                } else {
                    orow[w] = adaptive_max_pool2d_val_window_scalar(base, W_in, h0, h1, w0, w1);
                }
            }
        }
    }
}
#endif

static Tensor& write_pooling_out(const char* op, const Tensor& value, Tensor& out) {
    if (!out.defined()) {
        out = value;
        return out;
    }
    if (out.dtype() != value.dtype()) {
        TP_THROW(TypeError, op, ": output dtype must match result dtype");
    }
    if (out.device() != value.device()) {
        TP_THROW(DeviceMismatchError,
                 op, ": output device must match input device");
    }
    const auto target = static_cast<std::vector<int64_t>>(value.shape());
    if (static_cast<std::vector<int64_t>>(out.shape()) != target) {
        out.resize_(target);
    }
    out.copy_(value);
    return out;
}

static std::pair<int64_t, int64_t> get_pair_from_kernel(const std::vector<int64_t>& list, const std::vector<int64_t>& kernel) {
    if (list.empty()) return get_pair(kernel);
    return get_pair(list);
}

// A fixed-arity pooling parameter: one value repeats across the axes, an
// empty list takes the default, and any other count is rejected.
static std::vector<int64_t> expand_pool_param(const std::vector<int64_t>& list,
                                              const char* name, int64_t n,
                                              int64_t default_val) {
    if (list.empty()) return std::vector<int64_t>(n, default_val);
    if (list.size() == 1) return std::vector<int64_t>(n, list[0]);
    if (static_cast<int64_t>(list.size()) != n) {
        TP_THROW(ValueError, std::string(name) + ": expected " +
                                 std::to_string(n) + " values");
    }
    return list;
}

// invoked lambda, scalar_t hint inside, Double before Float, and the exact
// '"kernel" not implemented for '<Type>'' wording on the default branch.
#define TP_DISPATCH_FLOATING_TYPES(TYPE, NAME, ...)                        \
    [&]() {                                                                \
        const auto& the_type = TYPE;                                       \
        (void)the_type;                                                    \
        switch (the_type) {                                                \
            case DType::Float64: {                                         \
                using scalar_t [[maybe_unused]] = double;                  \
                return __VA_ARGS__();                                      \
            }                                                              \
            case DType::Float32: {                                         \
                using scalar_t [[maybe_unused]] = float;                   \
                return __VA_ARGS__();                                      \
            }                                                              \
            default:                                                       \
                TP_THROW(NotImplementedError,                              \
                    std::string("\"") + NAME +                             \
                    "\" not implemented for '" +                           \
                    tensorplay::scalarTypeName(the_type) + "'");           \
        }                                                                  \
    }()

// Numeric dispatch covers byte, char, short, int, long, float, and double.
#define TP_DISPATCH_ALL_TYPES(TYPE, NAME, ...)                             \
    [&]() {                                                                \
        const auto& the_type = TYPE;                                       \
        (void)the_type;                                                    \
        switch (the_type) {                                                \
            case DType::Float64: {                                         \
                using scalar_t [[maybe_unused]] = double;                  \
                return __VA_ARGS__();                                      \
            }                                                              \
            case DType::Float32: {                                         \
                using scalar_t [[maybe_unused]] = float;                   \
                return __VA_ARGS__();                                      \
            }                                                              \
            case DType::Int64: {                                           \
                using scalar_t [[maybe_unused]] = int64_t;                 \
                return __VA_ARGS__();                                      \
            }                                                              \
            case DType::Int32: {                                           \
                using scalar_t [[maybe_unused]] = int32_t;                 \
                return __VA_ARGS__();                                      \
            }                                                              \
            case DType::Int16: {                                           \
                using scalar_t [[maybe_unused]] = int16_t;                 \
                return __VA_ARGS__();                                      \
            }                                                              \
            case DType::Int8: {                                            \
                using scalar_t [[maybe_unused]] = int8_t;                  \
                return __VA_ARGS__();                                      \
            }                                                              \
            case DType::UInt8: {                                           \
                using scalar_t [[maybe_unused]] = uint8_t;                 \
                return __VA_ARGS__();                                      \
            }                                                              \
            default:                                                       \
                TP_THROW(NotImplementedError,                              \
                    std::string("\"") + NAME +                             \
                    "\" not implemented for '" +                           \
                    tensorplay::scalarTypeName(the_type) + "'");           \
        }                                                                  \
    }()

// AT_DISPATCH_FLOATING_TYPES_AND3(kLong, kBFloat16, kHalf) minus the half
// types (p10 has no compute path for them yet): floats + Long.
#define TP_DISPATCH_FLOATING_TYPES_AND_LONG(TYPE, NAME, ...)               \
    [&]() {                                                                \
        const auto& the_type = TYPE;                                       \
        (void)the_type;                                                    \
        switch (the_type) {                                                \
            case DType::Float64: {                                         \
                using scalar_t [[maybe_unused]] = double;                  \
                return __VA_ARGS__();                                      \
            }                                                              \
            case DType::Float32: {                                         \
                using scalar_t [[maybe_unused]] = float;                   \
                return __VA_ARGS__();                                      \
            }                                                              \
            case DType::Int64: {                                           \
                using scalar_t [[maybe_unused]] = int64_t;                 \
                return __VA_ARGS__();                                      \
            }                                                              \
            default:                                                       \
                TP_THROW(NotImplementedError,                              \
                    std::string("\"") + NAME +                             \
                    "\" not implemented for '" +                           \
                    tensorplay::scalarTypeName(the_type) + "'");           \
        }                                                                  \
    }()

Tensor avg_pool3d_cpu(const Tensor& input, const std::vector<int64_t>& kernel_size,
                      const std::vector<int64_t>& stride, const std::vector<int64_t>& padding,
                      bool ceil_mode, bool count_include_pad,
                      std::optional<int64_t> divisor_override) {
    if (isQuantizedType(input.dtype())) return quant::pool_cpu(input, kernel_size.size() == 1 ? std::vector<int64_t>(3, kernel_size[0]) : kernel_size, stride, padding, {}, ceil_mode, count_include_pad, divisor_override, 0);

    if (divisor_override.has_value() && *divisor_override == 0)
        TP_THROW(RuntimeError, "divisor must be not zero");
    if (input.dim() == 4) {
        return avg_pool3d_cpu(input.unsqueeze(0), kernel_size, stride, padding,
                              ceil_mode, count_include_pad,
                              divisor_override).squeeze(0);
    }
    if (input.dim() != 5) TP_THROW(RuntimeError, "avg_pool3d: Expected 5D input");
    const int64_t N = input.size(0), C = input.size(1);
    const int64_t D = input.size(2), H = input.size(3), W = input.size(4);
    const auto ks = expand_pool_param(kernel_size, "avg_pool3d kernel_size", 3, 1);
    const auto st = expand_pool_param(stride.empty() ? ks : stride,
                                      "avg_pool3d stride", 3, ks[0]);
    const auto pd = expand_pool_param(padding, "avg_pool3d padding", 3, 0);
    const int64_t kd = ks[0], kh = ks[1], kw = ks[2];
    const int64_t sd = st[0], sh = st[1], sw = st[2];
    const int64_t pd_ = pd[0], ph = pd[1], pw = pd[2];
    if (sd == 0 || sh == 0 || sw == 0)
        TP_THROW(RuntimeError, "stride should not be zero");
    auto out_size = [&](int64_t in, int64_t k, int64_t s, int64_t p) {
        int64_t num = in + 2 * p - k + (ceil_mode ? s - 1 : 0);
        int64_t out = num / s;
        if (num % s != 0 && (num < 0) != (s < 0)) --out;
        out += 1;
        if (ceil_mode && (out - 1) * s >= in + p) --out;
        return out;
    };
    const int64_t oD = out_size(D, kd, sd, pd_);
    const int64_t oH = out_size(H, kh, sh, ph);
    const int64_t oW = out_size(W, kw, sw, pw);
    if (oD <= 0 || oH <= 0 || oW <= 0)
        TP_THROW(RuntimeError, "avg_pool3d: Calculated output size is too small");
    if (input.is_contiguous(MemoryFormat::ChannelsLast3d) &&
        (input.dtype() == DType::Float32 || input.dtype() == DType::Float64)) {
        const std::vector<int64_t> out_sizes = {N, C, oD, oH, oW};
        Tensor out = Tensor::empty(out_sizes, input.dtype(), input.device());
        out = out.as_strided(out_sizes, get_channels_last_strides(out_sizes), 0);
        avg_pool3d_cl_stub(
            DeviceType::CPU, input.data_ptr(), out.data_ptr(),
            N, C, D, H, W, oD, oH, oW, kd, kh, kw, sd, sh, sw,
            pd_, ph, pw, count_include_pad,
            divisor_override.has_value() ? *divisor_override : 0,
            static_cast<int>(input.dtype()));
        return out;
    }
    const Tensor input_c = input.is_contiguous() ? input : input.contiguous();
    Tensor out = Tensor::empty({N, C, oD, oH, oW}, input.dtype(), input.device());
    const int64_t planes = N * C;
    const bool interior_k2s2 =
        (input.dtype() == DType::Float32) &&
        kd == 2 && kh == 2 && kw == 2 &&
        sd == 2 && sh == 2 && sw == 2 &&
        pd_ == 0 && ph == 0 && pw == 0 &&
        2 * oD <= D && 2 * oH <= H && 2 * oW <= W;
    if (interior_k2s2) {
        const float* in_ptr = input_c.data_ptr<float>();
        float* out_ptr = out.data_ptr<float>();
        const int64_t div = divisor_override.has_value() ? *divisor_override : 8;
        const float inv_div = 1.0f / static_cast<float>(div);
        const int64_t in_vol = D * H * W;
        const int64_t plane_grain = std::max<int64_t>(1, 32768 / std::max<int64_t>(in_vol, 1));
        auto run_planes = [&](int64_t b, int64_t e) {
#if defined(__x86_64__) && (defined(__GNUC__) || defined(__clang__))
            if (pool_has_avx512()) {
                avg_pool3d_f32_k2s2_avx512(in_ptr, out_ptr, b, e, D, H, W, oD, oH, oW, inv_div);
                return;
            }
            if (pool_has_avx2()) {
                avg_pool3d_f32_k2s2_avx2(in_ptr, out_ptr, b, e, D, H, W, oD, oH, oW, inv_div);
                return;
            }
#elif defined(__aarch64__)
            avg_pool3d_f32_k2s2_neon(in_ptr, out_ptr, b, e, D, H, W, oD, oH, oW, inv_div);
            return;
#endif
            for (int64_t nc = b; nc < e; ++nc) {
                const float* vin = in_ptr + nc * in_vol;
                float* vout = out_ptr + nc * (oD * oH * oW);
                for (int64_t od = 0; od < oD; ++od) {
                    const float* s0 = vin + (2 * od) * H * W;
                    const float* s1 = s0 + H * W;
                    for (int64_t oh = 0; oh < oH; ++oh) {
                        const float* r00 = s0 + (2 * oh) * W;
                        const float* r01 = r00 + W;
                        const float* r10 = s1 + (2 * oh) * W;
                        const float* r11 = r10 + W;
                        float* dst = vout + (od * oH + oh) * oW;
                        for (int64_t ow = 0; ow < oW; ++ow) {
                            dst[ow] = (r00[2*ow] + r00[2*ow+1] + r01[2*ow] + r01[2*ow+1]
                                     + r10[2*ow] + r10[2*ow+1] + r11[2*ow] + r11[2*ow+1]) * inv_div;
                        }
                    }
                }
            }
        };
        if (planes * in_vol <= 32768) {
            run_planes(0, planes);
        } else {
            parallel_for(0, planes, plane_grain, run_planes);
        }
        return out;
    }
    TP_DISPATCH_FLOATING_TYPES_AND_LONG(input.dtype(), "avg_pool3d", [&]() {
        scalar_t* out_ptr = out.data_ptr<scalar_t>();
        const scalar_t* in_ptr = input_c.data_ptr<scalar_t>();
        const int64_t work_per_row = std::max<int64_t>(1, oW * kd * kh * kw);
        const int64_t total_rows = planes * oD * oH;
        const int64_t grain = std::max<int64_t>(1, 32768 / work_per_row);
        auto run_rows = [&](int64_t begin, int64_t end) {
            for (int64_t idx = begin; idx < end; ++idx) {
                const int64_t oh = idx % oH;
                const int64_t od = (idx / oH) % oD;
                const int64_t nc = idx / (oH * oD);
                const scalar_t* in_base = in_ptr + nc * D * H * W;
                scalar_t* out_row = out_ptr + idx * oW;

                const int64_t d0 = od * sd - pd_, h0 = oh * sh - ph;
                const int64_t dlo = std::max(d0, int64_t(0)), d1 = std::min(d0 + kd, D);
                const int64_t hlo = std::max(h0, int64_t(0)), h1 = std::min(h0 + kh, H);

                for (int64_t ow = 0; ow < oW; ++ow) {
                    const int64_t w0 = ow * sw - pw;
                    const int64_t wlo = std::max(w0, int64_t(0)), w1 = std::min(w0 + kw, W);
                    scalar_t sum = scalar_t(0);
                    for (int64_t d = dlo; d < d1; ++d)
                    for (int64_t h = hlo; h < h1; ++h) {
                        const scalar_t* row = in_base + (d * H + h) * W;
                        for (int64_t w = wlo; w < w1; ++w) sum += row[w];
                    }
                    const int64_t cnt = (d1 - dlo) * (h1 - hlo) * (w1 - wlo);
                    int64_t div = divisor_override.has_value()
                                      ? *divisor_override
                                      : (count_include_pad ? kd * kh * kw : cnt);
                    out_row[ow] = div > 0 ? sum / static_cast<scalar_t>(div) : scalar_t(0);
                }
            }
        };
        if (total_rows * work_per_row <= 32768) {
            run_rows(0, total_rows);
        } else {
            parallel_for(0, total_rows, grain, run_rows);
        }
    });
    return out;
}

std::tuple<Tensor, Tensor> max_pool2d_with_indices_cpu(
    const Tensor& input, const std::vector<int64_t>& kernel_size,
    const std::vector<int64_t>& stride, const std::vector<int64_t>& padding,
    const std::vector<int64_t>& dilation, bool ceil_mode);

static inline int64_t div_rtn(int64_t a, int64_t b);
static int64_t pooling_output_shape_aten(int64_t in, int64_t k, int64_t pad,
                                         int64_t stride, int64_t dilation,
                                         bool ceil_mode);

Tensor max_pool2d_cpu(const Tensor& input, const std::vector<int64_t>& kernel_size, const std::vector<int64_t>& stride, const std::vector<int64_t>& padding, const std::vector<int64_t>& dilation, bool ceil_mode) {
    if (input.dim() == 3) {
        return max_pool2d_cpu(input.unsqueeze(0), kernel_size, stride, padding,
                              dilation, ceil_mode).squeeze(0);
    }
    if (input.dim() != 4) TP_THROW(RuntimeError, "max_pool2d: Expected 4D input");
    // Preserve channels-last output layout via the channels-last vectorized path.
    if (input.is_contiguous(MemoryFormat::ChannelsLast) &&
        (input.dtype() == DType::Float32 || input.dtype() == DType::Float64)) {
        return std::get<0>(max_pool2d_with_indices_cpu(
            input, kernel_size, stride, padding, dilation, ceil_mode));
    }

    const int64_t N = input.size(0);
    const int64_t C = input.size(1);
    const int64_t H_in = input.size(2);
    const int64_t W_in = input.size(3);

    const auto ks = expand_pool_param(kernel_size, "max_pool2d kernel_size", 2, 1);
    const auto st = expand_pool_param(stride.empty() ? ks : stride, "max_pool2d stride", 2, ks[0]);
    const auto pd = expand_pool_param(padding, "max_pool2d padding", 2, 0);
    const auto dl = expand_pool_param(dilation, "max_pool2d dilation", 2, 1);
    const int64_t kH = ks[0], kW = ks[1], sH = st[0], sW = st[1];
    const int64_t pH = pd[0], pW = pd[1], dH = dl[0], dW = dl[1];

    const int64_t H_out = pooling_output_shape_aten(H_in, kH, pH, sH, dH, ceil_mode);
    const int64_t W_out = pooling_output_shape_aten(W_in, kW, pW, sW, dW, ceil_mode);

    if (H_out <= 0 || W_out <= 0) TP_THROW(RuntimeError, "max_pool2d: Calculated output size is too small");

    const Tensor input_c = input.is_contiguous() ? input : input.contiguous();
    Tensor out = Tensor::empty({N, C, H_out, W_out}, input.dtype(), input.device());
    const int64_t planes = N * C;

    if (input.dtype() == DType::Float32 &&
        kH == 2 && kW == 2 && sH == 2 && sW == 2 &&
        pH == 0 && pW == 0 && dH == 1 && dW == 1 &&
        2 * H_out <= H_in && 2 * W_out <= W_in) {
        const float* in_ptr = input_c.data_ptr<float>();
        float* out_ptr = out.data_ptr<float>();
        const int64_t in_plane = H_in * W_in;
        const int64_t plane_grain = std::max<int64_t>(1, 32768 / std::max<int64_t>(in_plane, 1));
        auto run_planes = [&](int64_t b, int64_t e) {
#if defined(__x86_64__) && (defined(__GNUC__) || defined(__clang__))
            if (pool_has_avx512()) {
                max_pool2d_f32_k2s2_avx512(in_ptr, out_ptr, b, e, H_in, W_in, H_out, W_out);
                return;
            }
            if (pool_has_avx2()) {
                max_pool2d_f32_k2s2_avx2(in_ptr, out_ptr, b, e, H_in, W_in, H_out, W_out);
                return;
            }
#elif defined(__aarch64__)
            max_pool2d_f32_k2s2_neon(in_ptr, out_ptr, b, e, H_in, W_in, H_out, W_out);
            return;
#endif
            for (int64_t nc = b; nc < e; ++nc) {
                const float* pin = in_ptr + nc * in_plane;
                float* pout = out_ptr + nc * (H_out * W_out);
                for (int64_t h = 0; h < H_out; ++h) {
                    const float* r0 = pin + (2 * h) * W_in;
                    const float* r1 = r0 + W_in;
                    float* dst = pout + h * W_out;
                    for (int64_t w = 0; w < W_out; ++w) {
                        float best = r0[2 * w];
                        const float v[3] = {r0[2 * w + 1], r1[2 * w], r1[2 * w + 1]};
                        for (int k = 0; k < 3; ++k) if ((v[k] > best) || std::isnan(v[k])) best = v[k];
                        dst[w] = best;
                    }
                }
            }
        };
        if (planes * in_plane <= 32768) {
            run_planes(0, planes);
        } else {
            parallel_for(0, planes, plane_grain, run_planes);
        }
        return out;
    }

    TP_DISPATCH_ALL_TYPES(input.dtype(), "max_pool2d", [&]() {
        scalar_t* out_ptr = out.data_ptr<scalar_t>();
        const scalar_t* in_ptr = input_c.data_ptr<scalar_t>();
        const int64_t work_per_row = std::max<int64_t>(1, W_out * kH * kW);
        const int64_t total_rows = planes * H_out;
        const int64_t row_grain = std::max<int64_t>(1, 32768 / work_per_row);

        auto run_rows = [&](int64_t begin, int64_t end) {
            for (int64_t idx = begin; idx < end; ++idx) {
                const int64_t h = idx % H_out;
                const int64_t nc = idx / H_out;
                const scalar_t* in_base = in_ptr + nc * H_in * W_in;
                scalar_t* out_row = out_ptr + idx * W_out;

                const int64_t h_start = h * sH - pH;
                int64_t kh0 = 0, kh1 = kH;
                if (dH == 1) {
                    if (h_start < 0) kh0 = -h_start;
                    if (h_start + kH > H_in) kh1 = H_in - h_start;
                } else {
                    while (kh0 < kH && h_start + kh0 * dH < 0) ++kh0;
                    while (kh1 > kh0 && h_start + (kh1 - 1) * dH >= H_in) --kh1;
                }

                for (int64_t w = 0; w < W_out; ++w) {
                    const int64_t w_start = w * sW - pW;
                    scalar_t max_val = std::numeric_limits<scalar_t>::is_iec559
                        ? -std::numeric_limits<scalar_t>::infinity()
                        : std::numeric_limits<scalar_t>::lowest();
                    if (dW == 1) {
                        const int64_t kw0 = w_start < 0 ? -w_start : 0;
                        const int64_t kw1 = w_start + kW > W_in ? W_in - w_start : kW;
                        for (int64_t kh = kh0; kh < kh1; ++kh) {
                            const scalar_t* row = in_base + (h_start + kh * dH) * W_in + w_start;
                            for (int64_t kw = kw0; kw < kw1; ++kw) {
                                const scalar_t val = row[kw];
                                if ((val > max_val) || std::isnan(val)) max_val = val;
                            }
                        }
                    } else {
                        for (int64_t kh = kh0; kh < kh1; ++kh) {
                            const scalar_t* row = in_base + (h_start + kh * dH) * W_in;
                            for (int64_t kw = 0; kw < kW; ++kw) {
                                const int64_t w_in = w_start + kw * dW;
                                if (w_in >= 0 && w_in < W_in) {
                                    const scalar_t val = row[w_in];
                                    if ((val > max_val) || std::isnan(val)) max_val = val;
                                }
                            }
                        }
                    }
                    out_row[w] = max_val;
                }
            }
        };
        if (total_rows * work_per_row <= 32768) {
            run_rows(0, total_rows);
        } else {
            parallel_for(0, total_rows, row_grain, run_rows);
        }
    });

    return out;
}

Tensor avg_pool2d_cpu(const Tensor& input, const std::vector<int64_t>& kernel_size, const std::vector<int64_t>& stride, const std::vector<int64_t>& padding, bool ceil_mode, bool count_include_pad, std::optional<int64_t> divisor_override) {
    if (isQuantizedType(input.dtype())) return quant::pool_cpu(input, kernel_size.size() == 1 ? std::vector<int64_t>(2, kernel_size[0]) : kernel_size, stride, padding, {}, ceil_mode, count_include_pad, divisor_override, 0);

    if (divisor_override.has_value() && *divisor_override == 0)
        TP_THROW(RuntimeError, "divisor must be not zero");
    if (input.dim() == 3) {
        return avg_pool2d_cpu(input.unsqueeze(0), kernel_size, stride, padding,
                              ceil_mode, count_include_pad, divisor_override).squeeze(0);
    }
    if (input.dim() != 4) TP_THROW(RuntimeError, "avg_pool2d: Expected 4D input");

    int64_t N = input.size(0);
    int64_t C = input.size(1);
    int64_t H_in = input.size(2);
    int64_t W_in = input.size(3);
    
    int64_t kH, kW;
    std::tie(kH, kW) = get_pair(kernel_size);
    int64_t sH, sW;
    std::tie(sH, sW) = get_pair_from_kernel(stride, kernel_size);
    int64_t pH, pW;
    std::tie(pH, pW) = get_pair(padding, 0);
    if (sH == 0 || sW == 0)
        TP_THROW(RuntimeError, "stride should not be zero");

    int64_t H_out, W_out;
    if (ceil_mode) {
        H_out = (int64_t)(std::ceil((float)(H_in + 2 * pH - kH) / sH)) + 1;
        W_out = (int64_t)(std::ceil((float)(W_in + 2 * pW - kW) / sW)) + 1;
        if (H_out > 1 && (H_out - 1) * sH >= H_in + pH) --H_out;
        if (W_out > 1 && (W_out - 1) * sW >= W_in + pW) --W_out;
    } else {
        H_out = (H_in + 2 * pH - kH) / sH + 1;
        W_out = (W_in + 2 * pW - kW) / sW + 1;
    }

    if (H_out <= 0 || W_out <= 0) TP_THROW(RuntimeError, "avg_pool2d: Calculated output size is too small");

    // Channels-last frames pool the NHWC buffer in place; the channel span
    // is the tier-compiled vectorized dimension (cpu/PoolingKernels.h).
    // Non-vectorized dtypes keep the NCHW path below.
    if (input.is_contiguous(MemoryFormat::ChannelsLast) &&
        (input.dtype() == DType::Float32 || input.dtype() == DType::Float64)) {
        Tensor out = Tensor::empty({N, C, H_out, W_out}, input.dtype(), input.device());
        out = out.as_strided({N, C, H_out, W_out},
                             get_channels_last_strides({N, C, H_out, W_out}), 0);
        avg_pool2d_cl_stub(DeviceType::CPU, input.data_ptr(), out.data_ptr(),
                           N, C, H_in, W_in, H_out, W_out, kH, kW, sH, sW,
                           pH, pW, count_include_pad,
                           divisor_override.has_value() ? *divisor_override : 0,
                           static_cast<int>(input.dtype()));
        return out;
    }

    // The NCHW scalar frame pools a contiguous buffer; the copy is paid
    // only on this fallback path, never by the channels-last frame above.
    const Tensor input_c = input.is_contiguous() ? input : input.contiguous();
    Tensor out = Tensor::empty({N, C, H_out, W_out}, input.dtype(), input.device());
    const int64_t planes = N * C;

    if (input.dtype() == DType::Float32 && pH == 0 && pW == 0) {
        if (W_in == 1 && W_out == 1 && kH == 2 && kW == 1 && sH == 2 && sW == 1 && 2 * H_out <= H_in) {
            // Contiguous NCHW (N, C, H_in, 1) -> (N, C, H_out, 1) (avg_pool1d via unsqueeze(3))
            // has identical memory layout to `planes` contiguous 1D rows of length H_in -> H_out.
            const float* in_ptr = input_c.data_ptr<float>();
            float* out_ptr = out.data_ptr<float>();
            const float inv_div = 1.0f / static_cast<float>(divisor_override.has_value() ? *divisor_override : 2);
            const int64_t row_grain = std::max<int64_t>(1, 32768 / std::max<int64_t>(H_in, 1));
            auto run_rows = [&](int64_t b, int64_t e) {
#if defined(__x86_64__) && (defined(__GNUC__) || defined(__clang__))
                if (pool_has_avx512()) {
                    avg_pool2d_f32_k1x2s2_avx512(in_ptr, out_ptr, b, e, H_in, H_out, inv_div);
                    return;
                }
                if (pool_has_avx2()) {
                    avg_pool2d_f32_k1x2s2_avx2(in_ptr, out_ptr, b, e, H_in, H_out, inv_div);
                    return;
                }
#elif defined(__aarch64__)
                avg_pool2d_f32_k1x2s2_neon(in_ptr, out_ptr, b, e, H_in, H_out, inv_div);
                return;
#endif
                for (int64_t r = b; r < e; ++r) {
                    const float* src = in_ptr + r * H_in;
                    float* dst = out_ptr + r * H_out;
                    for (int64_t h = 0; h < H_out; ++h) dst[h] = (src[2 * h] + src[2 * h + 1]) * inv_div;
                }
            };
            if (planes * H_in <= 65536) {
                run_rows(0, planes);
            } else {
                parallel_for(0, planes, row_grain, run_rows);
            }
            return out;
        }
        if (kH == 1 && kW == 2 && sH == 1 && sW == 2 && H_out == H_in && 2 * W_out <= W_in) {
            const float* in_ptr = input_c.data_ptr<float>();
            float* out_ptr = out.data_ptr<float>();
            const float inv_div = 1.0f / static_cast<float>(divisor_override.has_value() ? *divisor_override : 2);
            const int64_t total_rows = planes * H_out;
            const int64_t row_grain = std::max<int64_t>(1, 32768 / std::max<int64_t>(W_in, 1));
            auto run_rows = [&](int64_t b, int64_t e) {
#if defined(__x86_64__) && (defined(__GNUC__) || defined(__clang__))
                if (pool_has_avx512()) {
                    avg_pool2d_f32_k1x2s2_avx512(in_ptr, out_ptr, b, e, W_in, W_out, inv_div);
                    return;
                }
                if (pool_has_avx2()) {
                    avg_pool2d_f32_k1x2s2_avx2(in_ptr, out_ptr, b, e, W_in, W_out, inv_div);
                    return;
                }
#elif defined(__aarch64__)
                avg_pool2d_f32_k1x2s2_neon(in_ptr, out_ptr, b, e, W_in, W_out, inv_div);
                return;
#endif
                for (int64_t r = b; r < e; ++r) {
                    const float* src = in_ptr + r * W_in;
                    float* dst = out_ptr + r * W_out;
                    for (int64_t w = 0; w < W_out; ++w) dst[w] = (src[2 * w] + src[2 * w + 1]) * inv_div;
                }
            };
            if (total_rows * W_in <= 65536) {
                run_rows(0, total_rows);
            } else {
                parallel_for(0, total_rows, row_grain, run_rows);
            }
            return out;
        }
        if (kH == 2 && kW == 2 && sH == 2 && sW == 2 && 2 * H_out <= H_in && 2 * W_out <= W_in) {
            const float* in_ptr = input_c.data_ptr<float>();
            float* out_ptr = out.data_ptr<float>();
            const float inv_div = 1.0f / static_cast<float>(divisor_override.has_value() ? *divisor_override : 4);
            const int64_t in_plane = H_in * W_in;
            const int64_t plane_grain = std::max<int64_t>(1, 32768 / std::max<int64_t>(in_plane, 1));
            auto run_planes = [&](int64_t b, int64_t e) {
#if defined(__x86_64__) && (defined(__GNUC__) || defined(__clang__))
                if (pool_has_avx512()) {
                    avg_pool2d_f32_k2x2s2_avx512(in_ptr, out_ptr, b, e, H_in, W_in, H_out, W_out, inv_div);
                    return;
                }
                if (pool_has_avx2()) {
                    avg_pool2d_f32_k2x2s2_avx2(in_ptr, out_ptr, b, e, H_in, W_in, H_out, W_out, inv_div);
                    return;
                }
#elif defined(__aarch64__)
                avg_pool2d_f32_k2x2s2_neon(in_ptr, out_ptr, b, e, H_in, W_in, H_out, W_out, inv_div);
                return;
#endif
                for (int64_t nc = b; nc < e; ++nc) {
                    const float* pin = in_ptr + nc * in_plane;
                    float* pout = out_ptr + nc * (H_out * W_out);
                    for (int64_t h = 0; h < H_out; ++h) {
                        const float* r0 = pin + (2 * h) * W_in;
                        const float* r1 = r0 + W_in;
                        float* dst = pout + h * W_out;
                        for (int64_t w = 0; w < W_out; ++w)
                            dst[w] = (r0[2 * w] + r0[2 * w + 1] + r1[2 * w] + r1[2 * w + 1]) * inv_div;
                    }
                }
            };
            if (planes * in_plane <= 65536) {
                run_planes(0, planes);
            } else {
                parallel_for(0, planes, plane_grain, run_planes);
            }
            return out;
        }
    }

    TP_DISPATCH_FLOATING_TYPES_AND_LONG(input.dtype(), "avg_pool2d", [&]() {
        scalar_t* out_ptr = out.data_ptr<scalar_t>();
        const scalar_t* in_ptr = input_c.data_ptr<scalar_t>();
        const int64_t work_per_row = std::max<int64_t>(1, W_out * kH * kW);
        const int64_t total_rows = planes * H_out;
        const int64_t row_grain = std::max<int64_t>(1, 32768 / work_per_row);

        auto run_rows = [&](int64_t begin, int64_t end) {
            int64_t nc = begin / H_out;
            int64_t h = begin % H_out;
            for (int64_t idx = begin; idx < end; ++idx) {
                const scalar_t* in_base = in_ptr + nc * H_in * W_in;
                scalar_t* out_row = out_ptr + idx * W_out;

                const int64_t h_start = h * sH - pH;
                const int64_t ih0 = h_start < 0 ? 0 : h_start;
                const int64_t ih1 = h_start + kH > H_in ? H_in : h_start + kH;
                const int64_t clip_h = std::min(h_start + kH, H_in + pH) - h_start;

                for (int64_t w = 0; w < W_out; ++w) {
                    const int64_t w_start = w * sW - pW;
                    const int64_t iw0 = w_start < 0 ? 0 : w_start;
                    const int64_t iw1 = w_start + kW > W_in ? W_in : w_start + kW;
                    const int64_t clip_w = std::min(w_start + kW, W_in + pW) - w_start;

                    scalar_t sum = 0;
                    for (int64_t ih = ih0; ih < ih1; ++ih) {
                        const scalar_t* row = in_base + ih * W_in;
                        for (int64_t iw = iw0; iw < iw1; ++iw) sum += row[iw];
                    }

                    scalar_t divisor;
                    if (divisor_override.has_value()) {
                        divisor = (scalar_t)divisor_override.value();
                    } else if (count_include_pad) {
                        divisor = (scalar_t)(clip_h * clip_w);
                    } else {
                        divisor = (scalar_t)((ih1 - ih0) * (iw1 - iw0));
                    }
                    out_row[w] = sum / divisor;
                }
                if (++h == H_out) {
                    h = 0;
                    ++nc;
                }
            }
        };
        if (total_rows * work_per_row <= 65536) {
            run_rows(0, total_rows);
        } else {
            parallel_for(0, total_rows, row_grain, run_rows);
        }
    });
    
    return out;
}

#if defined(__x86_64__) && (defined(__GNUC__) || defined(__clang__))
__attribute__((target("avx2"), noinline))
static float gap_sum_f32_avx2(const float* p, int64_t n) {
    __m256 a0 = _mm256_setzero_ps(), a1 = _mm256_setzero_ps();
    __m256 a2 = _mm256_setzero_ps(), a3 = _mm256_setzero_ps();
    int64_t i = 0;
    for (; i + 32 <= n; i += 32) {
        a0 = _mm256_add_ps(a0, _mm256_loadu_ps(p + i));
        a1 = _mm256_add_ps(a1, _mm256_loadu_ps(p + i + 8));
        a2 = _mm256_add_ps(a2, _mm256_loadu_ps(p + i + 16));
        a3 = _mm256_add_ps(a3, _mm256_loadu_ps(p + i + 24));
    }
    __m256 acc = _mm256_add_ps(_mm256_add_ps(a0, a1), _mm256_add_ps(a2, a3));
    for (; i + 8 <= n; i += 8) acc = _mm256_add_ps(acc, _mm256_loadu_ps(p + i));
    __m128 hi = _mm256_extractf128_ps(acc, 1);
    __m128 s = _mm_add_ps(_mm256_castps256_ps128(acc), hi);
    s = _mm_add_ps(s, _mm_movehl_ps(s, s));
    s = _mm_add_ss(s, _mm_shuffle_ps(s, s, 1));
    float total = _mm_cvtss_f32(s);
    for (; i < n; ++i) total += p[i];
    return total;
}

__attribute__((target("avx2"), noinline))
static double gap_sum_f64_avx2(const double* p, int64_t n) {
    __m256d a0 = _mm256_setzero_pd(), a1 = _mm256_setzero_pd();
    __m256d a2 = _mm256_setzero_pd(), a3 = _mm256_setzero_pd();
    int64_t i = 0;
    for (; i + 16 <= n; i += 16) {
        a0 = _mm256_add_pd(a0, _mm256_loadu_pd(p + i));
        a1 = _mm256_add_pd(a1, _mm256_loadu_pd(p + i + 4));
        a2 = _mm256_add_pd(a2, _mm256_loadu_pd(p + i + 8));
        a3 = _mm256_add_pd(a3, _mm256_loadu_pd(p + i + 12));
    }
    __m256d acc = _mm256_add_pd(_mm256_add_pd(a0, a1), _mm256_add_pd(a2, a3));
    for (; i + 4 <= n; i += 4) acc = _mm256_add_pd(acc, _mm256_loadu_pd(p + i));
    __m128d s = _mm_add_pd(_mm256_castpd256_pd128(acc), _mm256_extractf128_pd(acc, 1));
    s = _mm_add_sd(s, _mm_unpackhi_pd(s, s));
    double total = _mm_cvtsd_f64(s);
    for (; i < n; ++i) total += p[i];
    return total;
}
#endif

Tensor adaptive_avg_pool2d_cpu(const Tensor& input, const std::vector<int64_t>& output_size) {
    if (isQuantizedType(input.dtype())) return quant::pool_cpu(input, output_size, {}, {}, {}, false, false, {}, 1);

    if (input.dim() == 3) {
        return adaptive_avg_pool2d_cpu(input.unsqueeze(0), output_size).squeeze(0);
    }
    if (input.dim() != 4) TP_THROW(RuntimeError, "adaptive_avg_pool2d: Expected 4D input");

    int64_t N = input.size(0);
    int64_t C = input.size(1);
    int64_t H_in = input.size(2);
    int64_t W_in = input.size(3);
    
    int64_t H_out, W_out;
    std::tie(H_out, W_out) = get_pair(output_size);
    if (H_out <= 0 || W_out <= 0) TP_THROW(RuntimeError, "adaptive_avg_pool2d: Invalid output size");

    // Channels-last frames pool the NHWC buffer in place; the channel span
    // is the tier-compiled vectorized dimension (cpu/PoolingKernels.h).
    if (input.is_contiguous(MemoryFormat::ChannelsLast) &&
        (input.dtype() == DType::Float32 || input.dtype() == DType::Float64)) {
        Tensor out = Tensor::empty({N, C, H_out, W_out}, input.dtype(), input.device());
        out = out.as_strided({N, C, H_out, W_out},
                             get_channels_last_strides({N, C, H_out, W_out}), 0);
        adaptive_avg_pool2d_cl_stub(DeviceType::CPU, input.data_ptr(),
                                    out.data_ptr(), N, C, H_in, W_in,
                                    H_out, W_out,
                                    static_cast<int>(input.dtype()));
        return out;
    }

    // The NCHW scalar frame pools a contiguous buffer; the copy is paid
    // only on this fallback path, never by the channels-last frame above.
    const Tensor input_c = input.contiguous();
    Tensor out = Tensor::empty({N, C, H_out, W_out}, input.dtype(), input.device());

    // Fast vectorized Global Average Pooling (H_out == 1, W_out == 1):
    // reduces each contiguous H_in * W_in plane with 4-way SIMD accumulators.
    if (H_out == 1 && W_out == 1 &&
        (input.dtype() == DType::Float32 || input.dtype() == DType::Float64)) {
        const int64_t spatial = H_in * W_in;
        const int64_t planes = N * C;
        const int64_t plane_grain =
            std::max<int64_t>(1, 32768 / std::max<int64_t>(spatial, 1));
#if defined(__x86_64__) && (defined(__GNUC__) || defined(__clang__))
        static const bool has_avx2 = __builtin_cpu_supports("avx2");
        if (has_avx2 && input.dtype() == DType::Float32) {
            const float* in_ptr = input_c.data_ptr<float>();
            float* out_ptr = out.data_ptr<float>();
            const float inv = 1.0f / static_cast<float>(spatial);
            parallel_for(0, planes, plane_grain, [&](int64_t b, int64_t e) {
                for (int64_t nc = b; nc < e; ++nc) {
                    out_ptr[nc] = gap_sum_f32_avx2(in_ptr + nc * spatial, spatial) * inv;
                }
            });
            return out;
        }
        if (has_avx2 && input.dtype() == DType::Float64) {
            const double* in_ptr = input_c.data_ptr<double>();
            double* out_ptr = out.data_ptr<double>();
            const double inv = 1.0 / static_cast<double>(spatial);
            parallel_for(0, planes, plane_grain, [&](int64_t b, int64_t e) {
                for (int64_t nc = b; nc < e; ++nc) {
                    out_ptr[nc] = gap_sum_f64_avx2(in_ptr + nc * spatial, spatial) * inv;
                }
            });
            return out;
        }
#elif defined(__aarch64__)
        if (input.dtype() == DType::Float32) {
            const float* in_ptr = input_c.data_ptr<float>();
            float* out_ptr = out.data_ptr<float>();
            const float inv = 1.0f / static_cast<float>(spatial);
            parallel_for(0, planes, plane_grain, [&](int64_t b, int64_t e) {
                for (int64_t nc = b; nc < e; ++nc) {
                    const float* p = in_ptr + nc * spatial;
                    float32x4_t a0 = vdupq_n_f32(0.0f), a1 = a0, a2 = a0, a3 = a0;
                    int64_t i = 0;
                    for (; i + 16 <= spatial; i += 16) {
                        a0 = vaddq_f32(a0, vld1q_f32(p + i));
                        a1 = vaddq_f32(a1, vld1q_f32(p + i + 4));
                        a2 = vaddq_f32(a2, vld1q_f32(p + i + 8));
                        a3 = vaddq_f32(a3, vld1q_f32(p + i + 12));
                    }
                    float32x4_t acc = vaddq_f32(vaddq_f32(a0, a1), vaddq_f32(a2, a3));
                    for (; i + 4 <= spatial; i += 4) acc = vaddq_f32(acc, vld1q_f32(p + i));
                    float total = vaddvq_f32(acc);
                    for (; i < spatial; ++i) total += p[i];
                    out_ptr[nc] = total * inv;
                }
            });
            return out;
        }
        if (input.dtype() == DType::Float64) {
            const double* in_ptr = input_c.data_ptr<double>();
            double* out_ptr = out.data_ptr<double>();
            const double inv = 1.0 / static_cast<double>(spatial);
            parallel_for(0, planes, plane_grain, [&](int64_t b, int64_t e) {
                for (int64_t nc = b; nc < e; ++nc) {
                    const double* p = in_ptr + nc * spatial;
                    float64x2_t a0 = vdupq_n_f64(0.0), a1 = a0, a2 = a0, a3 = a0;
                    int64_t i = 0;
                    for (; i + 8 <= spatial; i += 8) {
                        a0 = vaddq_f64(a0, vld1q_f64(p + i));
                        a1 = vaddq_f64(a1, vld1q_f64(p + i + 2));
                        a2 = vaddq_f64(a2, vld1q_f64(p + i + 4));
                        a3 = vaddq_f64(a3, vld1q_f64(p + i + 6));
                    }
                    float64x2_t acc = vaddq_f64(vaddq_f64(a0, a1), vaddq_f64(a2, a3));
                    for (; i + 2 <= spatial; i += 2) acc = vaddq_f64(acc, vld1q_f64(p + i));
                    double total = vaddvq_f64(acc);
                    for (; i < spatial; ++i) total += p[i];
                    out_ptr[nc] = total * inv;
                }
            });
            return out;
        }
#endif
    }

    if (input.dtype() == DType::Float32) {
        const float* in_ptr = input_c.data_ptr<float>();
        float* out_ptr = out.data_ptr<float>();
        const int64_t planes = N * C;
        const int64_t in_plane = H_in * W_in;
        std::vector<int64_t> hs(static_cast<size_t>(H_out)), he(static_cast<size_t>(H_out));
        std::vector<int64_t> ws(static_cast<size_t>(W_out)), we(static_cast<size_t>(W_out));
        for (int64_t h = 0; h < H_out; ++h) {
            hs[static_cast<size_t>(h)] = (h * H_in) / H_out;
            he[static_cast<size_t>(h)] = ((h + 1) * H_in + H_out - 1) / H_out;
        }
        for (int64_t w = 0; w < W_out; ++w) {
            ws[static_cast<size_t>(w)] = (w * W_in) / W_out;
            we[static_cast<size_t>(w)] = ((w + 1) * W_in + W_out - 1) / W_out;
        }
        const int64_t plane_grain = std::max<int64_t>(1, 32768 / std::max<int64_t>(in_plane, 1));
        auto run_planes = [&](int64_t b, int64_t e) {
#if defined(__x86_64__) && (defined(__GNUC__) || defined(__clang__))
            if (pool_has_avx512()) {
                adaptive_avg_pool2d_f32_planes_avx512(
                    in_ptr, out_ptr, b, e, H_in, W_in, H_out, W_out,
                    hs.data(), he.data(), ws.data(), we.data());
                return;
            }
            if (pool_has_avx2()) {
                adaptive_avg_pool2d_f32_planes_avx2(
                    in_ptr, out_ptr, b, e, H_in, W_in, H_out, W_out,
                    hs.data(), he.data(), ws.data(), we.data());
                return;
            }
#elif defined(__aarch64__)
            adaptive_avg_pool2d_f32_planes_neon(
                in_ptr, out_ptr, b, e, H_in, W_in, H_out, W_out,
                hs.data(), he.data(), ws.data(), we.data());
            return;
#endif
            for (int64_t nc = b; nc < e; ++nc) {
                const float* base = in_ptr + nc * in_plane;
                float* obase = out_ptr + nc * (H_out * W_out);
                for (int64_t h = 0; h < H_out; ++h) {
                    const int64_t h0 = hs[static_cast<size_t>(h)], h1 = he[static_cast<size_t>(h)];
                    float* orow = obase + h * W_out;
                    for (int64_t w = 0; w < W_out; ++w) {
                        const int64_t w0 = ws[static_cast<size_t>(w)], w1 = we[static_cast<size_t>(w)];
                        float sum = 0.0f;
                        for (int64_t ih = h0; ih < h1; ++ih) {
                            const float* row = base + ih * W_in;
                            for (int64_t iw = w0; iw < w1; ++iw) sum += row[iw];
                        }
                        orow[w] = sum / static_cast<float>((h1 - h0) * (w1 - w0));
                    }
                }
            }
        };
        if (planes * in_plane <= 32768) {
            run_planes(0, planes);
        } else {
            parallel_for(0, planes, plane_grain, run_planes);
        }
        return out;
    }

    TP_DISPATCH_FLOATING_TYPES_AND_LONG(input.dtype(), "adaptive_avg_pool2d", [&]() {
        scalar_t* out_ptr = out.data_ptr<scalar_t>();
        const scalar_t* in_ptr = input_c.data_ptr<scalar_t>();
        const int64_t work_per_row = std::max<int64_t>(1, W_in * ((H_in + H_out - 1) / H_out));
        const int64_t row_grain = std::max<int64_t>(1, 32768 / work_per_row);

        parallel_for(0, N * C * H_out, row_grain, [&](int64_t begin, int64_t end) {
            for (int64_t idx = begin; idx < end; ++idx) {
                const int64_t h = idx % H_out;
                const int64_t nc = idx / H_out;
                const scalar_t* in_base = in_ptr + nc * H_in * W_in;
                scalar_t* out_row = out_ptr + idx * W_out;

                const int64_t h_start = (h * H_in) / H_out;
                const int64_t h_end = ((h + 1) * H_in + H_out - 1) / H_out;

                for (int64_t w = 0; w < W_out; ++w) {
                    const int64_t w_start = (w * W_in) / W_out;
                    const int64_t w_end = ((w + 1) * W_in + W_out - 1) / W_out;

                    scalar_t sum = 0;
                    for (int64_t ih = h_start; ih < h_end; ++ih) {
                        const scalar_t* row = in_base + ih * W_in;
                        for (int64_t iw = w_start; iw < w_end; ++iw) sum += row[iw];
                    }
                    out_row[w] = sum / ((h_end - h_start) * (w_end - w_start));
                }
            }
        });
    });
    
    return out;
}

Tensor adaptive_max_pool2d_cpu(const Tensor& input, const std::vector<int64_t>& output_size) {
    if (input.dim() == 3) {
        return adaptive_max_pool2d_cpu(input.unsqueeze(0), output_size).squeeze(0);
    }
    if (input.dim() != 4) TP_THROW(RuntimeError, "adaptive_max_pool2d: Expected 4D input");
    
    const Tensor input_c = input.is_contiguous() ? input : input.contiguous();
    int64_t N = input_c.size(0);
    int64_t C = input_c.size(1);
    int64_t H_in = input_c.size(2);
    int64_t W_in = input_c.size(3);
    
    int64_t H_out, W_out;
    std::tie(H_out, W_out) = get_pair(output_size);
    if (H_out <= 0 || W_out <= 0) TP_THROW(RuntimeError, "adaptive_max_pool2d: Invalid output size");

    Tensor out = Tensor::empty({N, C, H_out, W_out}, input.dtype(), input.device());

    if (input.dtype() == DType::Float32) {
        int64_t bounds_stack[256];
        std::vector<int64_t> bounds_heap;
        int64_t* bounds = bounds_stack;
        if (2 * (H_out + W_out) > 256) {
            bounds_heap.resize(static_cast<size_t>(2 * (H_out + W_out)));
            bounds = bounds_heap.data();
        }
        int64_t* hs = bounds;
        int64_t* he = hs + H_out;
        int64_t* ws = he + H_out;
        int64_t* we = ws + W_out;
        for (int64_t h = 0; h < H_out; ++h) {
            hs[h] = (h * H_in) / H_out;
            he[h] = 1 + (((h + 1) * H_in) - 1) / H_out;
        }
        for (int64_t w = 0; w < W_out; ++w) {
            ws[w] = (w * W_in) / W_out;
            we[w] = 1 + (((w + 1) * W_in) - 1) / W_out;
        }
        const float* in_ptr = input_c.data_ptr<float>();
        float* out_ptr = out.data_ptr<float>();
        const int64_t planes = N * C;
        const int64_t in_plane = H_in * W_in;
        const int64_t plane_grain = std::max<int64_t>(1, 32768 / std::max<int64_t>(in_plane, 1));
        auto run_planes = [&](int64_t b, int64_t e) {
#if defined(__x86_64__) && (defined(__GNUC__) || defined(__clang__))
            if (pool_has_avx512()) {
                adaptive_max_pool2d_f32_planes_avx512(in_ptr, out_ptr, b, e, H_in, W_in, H_out, W_out, hs, he, ws, we);
                return;
            }
            if (pool_has_avx2()) {
                adaptive_max_pool2d_f32_planes_avx2(in_ptr, out_ptr, b, e, H_in, W_in, H_out, W_out, hs, he, ws, we);
                return;
            }
#elif defined(__aarch64__)
            adaptive_max_pool2d_f32_planes_neon(in_ptr, out_ptr, b, e, H_in, W_in, H_out, W_out, hs, he, ws, we);
            return;
#endif
            const int64_t out_plane = H_out * W_out;
            for (int64_t nc = b; nc < e; ++nc) {
                const float* base = in_ptr + nc * in_plane;
                float* obase = out_ptr + nc * out_plane;
                for (int64_t h = 0; h < H_out; ++h) {
                    const int64_t h0 = hs[h], h1 = he[h];
                    float* orow = obase + h * W_out;
                    for (int64_t w = 0; w < W_out; ++w) {
                        float max_val = -std::numeric_limits<float>::infinity();
                        for (int64_t ih = h0; ih < h1; ++ih) {
                            const float* row = base + ih * W_in;
                            for (int64_t iw = ws[w]; iw < we[w]; ++iw) {
                                const float val = row[iw];
                                if ((val > max_val) || std::isnan(val)) max_val = val;
                            }
                        }
                        orow[w] = max_val;
                    }
                }
            }
        };
        if (planes * in_plane <= 65536) {
            run_planes(0, planes);
        } else {
            parallel_for(0, planes, plane_grain, run_planes);
        }
        return out;
    }

    TP_DISPATCH_ALL_TYPES(input.dtype(), "adaptive_max_pool2d", [&]() {
        scalar_t* out_ptr = out.data_ptr<scalar_t>();
        const scalar_t* in_ptr = input_c.data_ptr<scalar_t>();

        parallel_for(0, N * C * H_out, 1, [&](int64_t begin, int64_t end) {
            for (int64_t idx = begin; idx < end; ++idx) {
                const int64_t h = idx % H_out;
                const int64_t nc = idx / H_out;
                const scalar_t* in_base = in_ptr + nc * H_in * W_in;
                scalar_t* out_row = out_ptr + idx * W_out;

                // AdaptivePooling.h start_index/end_index: floor start,
                // ceil end -- the same bins as adaptive avg pooling.
                const int64_t h_start = (h * H_in) / H_out;
                const int64_t h_end = 1 + (((h + 1) * H_in) - 1) / H_out;

                for (int64_t w = 0; w < W_out; ++w) {
                    const int64_t w_start = (w * W_in) / W_out;
                    const int64_t w_end = 1 + (((w + 1) * W_in) - 1) / W_out;

                    scalar_t max_val = std::numeric_limits<scalar_t>::is_iec559
                        ? -std::numeric_limits<scalar_t>::infinity()
                        : std::numeric_limits<scalar_t>::lowest();
                    for (int64_t ih = h_start; ih < h_end; ++ih) {
                        const scalar_t* row = in_base + ih * W_in;
                        for (int64_t iw = w_start; iw < w_end; ++iw) {
                            const scalar_t val = row[iw];
                            if ((val > max_val) || std::isnan(val)) max_val = val;
                        }
                    }
                    out_row[w] = max_val;
                }
            }
        });
    });

    return out;
}

Tensor max_pool2d_backward_cpu(const Tensor& grad_output, const Tensor& input, const std::vector<int64_t>& kernel_size, const std::vector<int64_t>& stride, const std::vector<int64_t>& padding, const std::vector<int64_t>& dilation, bool ceil_mode) {
    if (input.dim() == 3) {
        return max_pool2d_backward_cpu(
                   grad_output.unsqueeze(0), input.unsqueeze(0), kernel_size,
                   stride, padding, dilation, ceil_mode).squeeze(0);
    }
    if (grad_output.dim() != 4 || input.dim() != 4) TP_THROW(RuntimeError, "max_pool2d_backward: Expected 4D input and grad_output");
    const Tensor input_c = input.contiguous();
    const Tensor grad_output_c = grad_output.contiguous();

    int64_t N = input_c.size(0);
    int64_t C = input_c.size(1);
    int64_t H_in = input_c.size(2);
    int64_t W_in = input_c.size(3);
    
    int64_t H_out = grad_output.size(2);
    int64_t W_out = grad_output.size(3);

    int64_t kH, kW;
    std::tie(kH, kW) = get_pair(kernel_size);
    int64_t sH, sW;
    std::tie(sH, sW) = get_pair_from_kernel(stride, kernel_size);
    int64_t pH, pW;
    std::tie(pH, pW) = get_pair(padding, 0);
    int64_t dH, dW;
    std::tie(dH, dW) = get_pair(dilation, 1);

    Tensor grad_input = Tensor::zeros(static_cast<std::vector<int64_t>>(input.shape()), input.dtype(), input.device());
    
    TP_DISPATCH_ALL_TYPES(input.dtype(), "max_pool2d_backward", [&]() {
        scalar_t* grad_in_ptr = grad_input.data_ptr<scalar_t>();
        const scalar_t* grad_out_ptr = grad_output_c.data_ptr<scalar_t>();
        const scalar_t* in_ptr = input_c.data_ptr<scalar_t>();

        // Scatter into grad_input: parallel over (n, c) planes (each plane is
        parallel_for(0, N * C, 1, [&](int64_t begin, int64_t end) {
            for (int64_t nc = begin; nc < end; ++nc) {
                const scalar_t* in_base = in_ptr + nc * H_in * W_in;
                scalar_t* gi_base = grad_in_ptr + nc * H_in * W_in;
                const scalar_t* go_base = grad_out_ptr + nc * H_out * W_out;

                for (int64_t h = 0; h < H_out; ++h) {
                    const int64_t h_start = h * sH - pH;
                    int64_t kh0 = 0, kh1 = kH;
                    if (dH == 1) {
                        if (h_start < 0) kh0 = -h_start;
                        if (h_start + kH > H_in) kh1 = H_in - h_start;
                    } else {
                        while (kh0 < kH && h_start + kh0 * dH < 0) ++kh0;
                        while (kh1 > kh0 && h_start + (kh1 - 1) * dH >= H_in) --kh1;
                    }
                    const scalar_t* go_row = go_base + h * W_out;

                    for (int64_t w = 0; w < W_out; ++w) {
                        const int64_t w_start = w * sW - pW;
                        scalar_t max_val = std::numeric_limits<scalar_t>::is_iec559
                            ? -std::numeric_limits<scalar_t>::infinity()
                            : std::numeric_limits<scalar_t>::lowest();
                        int64_t max_off = -1;
                        if (dW == 1) {
                            const int64_t kw0 = w_start < 0 ? -w_start : 0;
                            const int64_t kw1 = w_start + kW > W_in ? W_in - w_start : kW;
                            for (int64_t kh = kh0; kh < kh1; ++kh) {
                                const int64_t row_off = (h_start + kh) * W_in + w_start;
                                const scalar_t* row = in_base + row_off;
                                for (int64_t kw = kw0; kw < kw1; ++kw) {
                                    if (row[kw] > max_val) {
                                        max_val = row[kw];
                                        max_off = row_off + kw;
                                    }
                                }
                            }
                        } else {
                            for (int64_t kh = kh0; kh < kh1; ++kh) {
                                const int64_t row_off = (h_start + kh * dH) * W_in;
                                const scalar_t* row = in_base + row_off;
                                for (int64_t kw = 0; kw < kW; ++kw) {
                                    const int64_t w_in = w_start + kw * dW;
                                    if (w_in >= 0 && w_in < W_in && row[w_in] > max_val) {
                                        max_val = row[w_in];
                                        max_off = row_off + w_in;
                                    }
                                }
                            }
                        }
                        if (max_off != -1) gi_base[max_off] += go_row[w];
                    }
                }
            }
        });
    });
    return grad_input;
}

Tensor avg_pool2d_backward_cpu(const Tensor& grad_output, const Tensor& input, const std::vector<int64_t>& kernel_size, const std::vector<int64_t>& stride, const std::vector<int64_t>& padding, bool ceil_mode, bool count_include_pad, std::optional<int64_t> divisor_override) {
    if (divisor_override.has_value() && *divisor_override == 0)
        TP_THROW(RuntimeError, "divisor must be not zero");
    if (grad_output.dim() != 4 || input.dim() != 4) TP_THROW(RuntimeError, "avg_pool2d_backward: Expected 4D input and grad_output");

    int64_t N = input.size(0);
    int64_t C = input.size(1);
    int64_t H_in = input.size(2);
    int64_t W_in = input.size(3);
    int64_t H_out = grad_output.size(2);
    int64_t W_out = grad_output.size(3);
    int64_t kH, kW;
    std::tie(kH, kW) = get_pair(kernel_size);
    int64_t sH, sW;
    std::tie(sH, sW) = get_pair_from_kernel(stride, kernel_size);
    int64_t pH, pW;
    std::tie(pH, pW) = get_pair(padding, 0);
    if (sH == 0 || sW == 0)
        TP_THROW(RuntimeError, "stride should not be zero");

    if (input.is_contiguous(MemoryFormat::ChannelsLast) &&
        grad_output.is_contiguous(MemoryFormat::ChannelsLast) &&
        input.dtype() == grad_output.dtype() &&
        (input.dtype() == DType::Float32 || input.dtype() == DType::Float64)) {
        const std::vector<int64_t> sizes = input.shape();
        Tensor grad_input = C >= 128 && N * H_in * W_in > 0
            ? Tensor::empty(sizes, input.dtype(), input.device())
            : Tensor::zeros(sizes, input.dtype(), input.device());
        grad_input = grad_input.as_strided(sizes, get_channels_last_strides(sizes), 0);
        avg_pool2d_backward_cl_stub(
            DeviceType::CPU, grad_output.data_ptr(), grad_input.data_ptr(),
            N, C, H_in, W_in, H_out, W_out, kH, kW, sH, sW, pH, pW,
            count_include_pad,
            divisor_override.has_value() ? *divisor_override : 0,
            static_cast<int>(input.dtype()));
        return grad_input;
    }

    const Tensor input_c = input.contiguous();
    const Tensor grad_output_c = grad_output.contiguous();

    Tensor grad_input = Tensor::zeros(static_cast<std::vector<int64_t>>(input.shape()), input.dtype(), input.device());

    TP_DISPATCH_FLOATING_TYPES_AND_LONG(input.dtype(), "avg_pool2d_backward", [&]() {
        scalar_t* grad_in_ptr = grad_input.data_ptr<scalar_t>();
        const scalar_t* grad_out_ptr = grad_output_c.data_ptr<scalar_t>();

        // Scatter into grad_input: parallel over (n, c) planes (independent,
        parallel_for(0, N * C, 1, [&](int64_t begin, int64_t end) {
            for (int64_t nc = begin; nc < end; ++nc) {
                scalar_t* gi_base = grad_in_ptr + nc * H_in * W_in;
                const scalar_t* go_base = grad_out_ptr + nc * H_out * W_out;

                for (int64_t h = 0; h < H_out; ++h) {
                    const int64_t h_start = h * sH - pH;
                    const int64_t ih0 = h_start < 0 ? 0 : h_start;
                    const int64_t ih1 = h_start + kH > H_in ? H_in : h_start + kH;
                    const int64_t clip_h = std::min(h_start + kH, H_in + pH) - h_start;

                    for (int64_t w = 0; w < W_out; ++w) {
                        const int64_t w_start = w * sW - pW;
                        const int64_t iw0 = w_start < 0 ? 0 : w_start;
                        const int64_t iw1 = w_start + kW > W_in ? W_in : w_start + kW;
                        const int64_t clip_w = std::min(w_start + kW, W_in + pW) - w_start;

                        scalar_t divisor;
                        if (divisor_override.has_value()) {
                            divisor = (scalar_t)divisor_override.value();
                        } else if (count_include_pad) {
                            divisor = (scalar_t)(clip_h * clip_w);
                        } else {
                            divisor = (scalar_t)((ih1 - ih0) * (iw1 - iw0));
                        }

                        const scalar_t grad_val = go_base[h * W_out + w] / divisor;
                        for (int64_t ih = ih0; ih < ih1; ++ih) {
                            scalar_t* row = gi_base + ih * W_in;
                            for (int64_t iw = iw0; iw < iw1; ++iw) row[iw] += grad_val;
                        }
                    }
                }
            }
        });
    });
    return grad_input;
}

Tensor adaptive_avg_pool2d_backward_cpu(const Tensor& grad_output, const Tensor& input) {
    if (grad_output.dim() != 4 || input.dim() != 4) TP_THROW(RuntimeError, "adaptive_avg_pool2d_backward: Expected 4D input and grad_output");
    
    int64_t N = input.size(0);
    int64_t C = input.size(1);
    int64_t H_in = input.size(2);
    int64_t W_in = input.size(3);
    
    int64_t H_out = grad_output.size(2);
    int64_t W_out = grad_output.size(3);

    if (input.is_contiguous(MemoryFormat::ChannelsLast) &&
        grad_output.is_contiguous(MemoryFormat::ChannelsLast) &&
        input.dtype() == grad_output.dtype() &&
        (input.dtype() == DType::Float32 || input.dtype() == DType::Float64)) {
        const std::vector<int64_t> sizes = input.shape();
        Tensor grad_input = Tensor::empty(sizes, input.dtype(), input.device());
        grad_input = grad_input.as_strided(sizes, get_channels_last_strides(sizes), 0);
        adaptive_avg_pool2d_backward_cl_stub(
            DeviceType::CPU, grad_output.data_ptr(), grad_input.data_ptr(),
            N, C, H_in, W_in, H_out, W_out, static_cast<int>(input.dtype()));
        return grad_input;
    }
    const Tensor grad_output_c = grad_output.contiguous();
    Tensor grad_input = Tensor::zeros(static_cast<std::vector<int64_t>>(input.shape()), input.dtype(), input.device());

    TP_DISPATCH_FLOATING_TYPES_AND_LONG(input.dtype(), "adaptive_avg_pool2d_backward", [&]() {
        scalar_t* grad_in_ptr = grad_input.data_ptr<scalar_t>();
        const scalar_t* grad_out_ptr = grad_output_c.data_ptr<scalar_t>();

        // Scatter: parallel over (n, c) planes (race free).
        parallel_for(0, N * C, 1, [&](int64_t begin, int64_t end) {
            for (int64_t nc = begin; nc < end; ++nc) {
                scalar_t* gi_base = grad_in_ptr + nc * H_in * W_in;
                const scalar_t* go_base = grad_out_ptr + nc * H_out * W_out;

                for (int64_t h = 0; h < H_out; ++h) {
                    const int64_t h_start = (h * H_in) / H_out;
                    const int64_t h_end = ((h + 1) * H_in + H_out - 1) / H_out;

                    for (int64_t w = 0; w < W_out; ++w) {
                        const int64_t w_start = (w * W_in) / W_out;
                        const int64_t w_end = ((w + 1) * W_in + W_out - 1) / W_out;

                        const scalar_t grad_val =
                            go_base[h * W_out + w] / ((h_end - h_start) * (w_end - w_start));
                        for (int64_t ih = h_start; ih < h_end; ++ih) {
                            scalar_t* row = gi_base + ih * W_in;
                            for (int64_t iw = w_start; iw < w_end; ++iw) row[iw] += grad_val;
                        }
                    }
                }
            }
        });
    });
    return grad_input;
}

Tensor adaptive_max_pool2d_backward_cpu(const Tensor& grad_output, const Tensor& input) {
    if (grad_output.dim() != 4 || input.dim() != 4) TP_THROW(RuntimeError, "adaptive_max_pool2d_backward: Expected 4D input and grad_output");
    // Operands are read through a raw pointer in row-major order below.
    const Tensor grad_output_c = grad_output.contiguous();
    const Tensor input_c = input.contiguous();
    
    int64_t N = input.size(0);
    int64_t C = input.size(1);
    int64_t H_in = input.size(2);
    int64_t W_in = input.size(3);
    
    int64_t H_out = grad_output.size(2);
    int64_t W_out = grad_output.size(3);

    Tensor grad_input = Tensor::zeros(static_cast<std::vector<int64_t>>(input.shape()), input.dtype(), input.device());

    TP_DISPATCH_ALL_TYPES(input.dtype(), "adaptive_max_pool2d_backward", [&]() {
        scalar_t* grad_in_ptr = grad_input.data_ptr<scalar_t>();
        const scalar_t* grad_out_ptr = grad_output_c.data_ptr<scalar_t>();
        const scalar_t* in_ptr = input_c.data_ptr<scalar_t>();

        // Scatter: parallel over (n, c) planes (race free).
        parallel_for(0, N * C, 1, [&](int64_t begin, int64_t end) {
            for (int64_t nc = begin; nc < end; ++nc) {
                const scalar_t* in_base = in_ptr + nc * H_in * W_in;
                scalar_t* gi_base = grad_in_ptr + nc * H_in * W_in;
                const scalar_t* go_base = grad_out_ptr + nc * H_out * W_out;

                for (int64_t h = 0; h < H_out; ++h) {
                    // AdaptivePooling.h start_index/end_index (floor/ceil).
                    const int64_t h_start = (h * H_in) / H_out;
                    const int64_t h_end = 1 + (((h + 1) * H_in) - 1) / H_out;

                    for (int64_t w = 0; w < W_out; ++w) {
                        const int64_t w_start = (w * W_in) / W_out;
                        const int64_t w_end = 1 + (((w + 1) * W_in) - 1) / W_out;

                        scalar_t max_val = std::numeric_limits<scalar_t>::is_iec559
                            ? -std::numeric_limits<scalar_t>::infinity()
                            : std::numeric_limits<scalar_t>::lowest();
                        int64_t max_off = -1;
                        for (int64_t ih = h_start; ih < h_end; ++ih) {
                            const scalar_t* row = in_base + ih * W_in;
                            for (int64_t iw = w_start; iw < w_end; ++iw) {
                                const scalar_t val = row[iw];
                                if ((val > max_val) || std::isnan(val)) {
                                    max_val = val;
                                    max_off = ih * W_in + iw;
                                }
                            }
                        }
                        if (max_off != -1) gi_base[max_off] += go_base[h * W_out + w];
                    }
                }
            }
        });
    });
    return grad_input;
}

// backward scatter instead of recomputing the argmax.  Indices are plane
std::tuple<Tensor, Tensor> adaptive_max_pool2d_with_indices_cpu(const Tensor& input, const std::vector<int64_t>& output_size) {
    if (input.dim() == 3) {
        auto r = adaptive_max_pool2d_with_indices_cpu(input.unsqueeze(0), output_size);
        return std::make_tuple(std::get<0>(r).squeeze(0), std::get<1>(r).squeeze(0));
    }
    if (input.dim() != 4) TP_THROW(RuntimeError, "adaptive_max_pool2d_with_indices: Expected 4D input");
    const int64_t N = input.size(0), C = input.size(1);
    const int64_t H_in = input.size(2), W_in = input.size(3);
    int64_t H_out, W_out;
    std::tie(H_out, W_out) = get_pair(output_size);
    if (H_out <= 0 || W_out <= 0) TP_THROW(RuntimeError, "adaptive_max_pool2d_with_indices: Invalid output size");

    // Channels-last frames pool the NHWC buffer in place; the channel span
    // is the tier-compiled vectorized dimension (cpu/PoolingKernels.h).
    // Values come back channels-last, and the indices carry the same winners
    // as the scalar frame but in channels-last order (dense per output
    // position), which is what keeps the scan's index traffic dense.  Other
    // dtypes take the NCHW path.
    if (input.is_contiguous(MemoryFormat::ChannelsLast) &&
        (input.dtype() == DType::Float32 || input.dtype() == DType::Float64)) {
        const std::vector<int64_t> out_sizes = {N, C, H_out, W_out};
        Tensor out = Tensor::empty(out_sizes, input.dtype(), input.device());
        out = out.as_strided(out_sizes, get_channels_last_strides(out_sizes), 0);
        Tensor indices = Tensor::empty(out_sizes, DType::Int64, input.device());
        indices = indices.as_strided(out_sizes, get_channels_last_strides(out_sizes), 0);
        adaptive_max_pool2d_cl_stub(DeviceType::CPU, input.data_ptr(),
                                    out.data_ptr(), indices.data_ptr<int64_t>(),
                                    N, C, H_in, W_in, H_out, W_out,
                                    static_cast<int>(input.dtype()));
        return std::make_tuple(out, indices);
    }

    const Tensor input_c = input.is_contiguous() ? input : input.contiguous();
    Tensor out = Tensor::empty({N, C, H_out, W_out}, input.dtype(), input.device());
    Tensor indices = Tensor::empty({N, C, H_out, W_out}, DType::Int64, input.device());

    if (input.dtype() == DType::Float32 && H_in <= 0x7fffffff) {
        int64_t bounds_stack[256];
        std::vector<int64_t> bounds_heap;
        int64_t* bounds = bounds_stack;
        if (2 * (H_out + W_out) > 256) {
            bounds_heap.resize(static_cast<size_t>(2 * (H_out + W_out)));
            bounds = bounds_heap.data();
        }
        int64_t* hs = bounds;
        int64_t* he = hs + H_out;
        int64_t* ws = he + H_out;
        int64_t* we = ws + W_out;
        for (int64_t h = 0; h < H_out; ++h) {
            hs[h] = (h * H_in) / H_out;
            he[h] = 1 + (((h + 1) * H_in) - 1) / H_out;
        }
        for (int64_t w = 0; w < W_out; ++w) {
            ws[w] = (w * W_in) / W_out;
            we[w] = 1 + (((w + 1) * W_in) - 1) / W_out;
        }
        const float* in_ptr = input_c.data_ptr<float>();
        float* out_ptr = out.data_ptr<float>();
        int64_t* idx_ptr = indices.data_ptr<int64_t>();
        const int64_t planes = N * C;
        const int64_t in_plane = H_in * W_in;
        const int64_t plane_grain = std::max<int64_t>(1, 32768 / std::max<int64_t>(in_plane, 1));
        auto run_planes = [&](int64_t b, int64_t e) {
#if defined(__x86_64__) && (defined(__GNUC__) || defined(__clang__))
            if (pool_has_avx512()) {
                adaptive_max_pool2d_idx_f32_planes_avx512(
                    in_ptr, out_ptr, idx_ptr, b, e, H_in, W_in, H_out, W_out, hs, he, ws, we);
                return;
            }
            if (pool_has_avx2()) {
                adaptive_max_pool2d_idx_f32_planes_avx2(
                    in_ptr, out_ptr, idx_ptr, b, e, H_in, W_in, H_out, W_out, hs, he, ws, we);
                return;
            }
#elif defined(__aarch64__)
            adaptive_max_pool2d_idx_f32_planes_neon(
                in_ptr, out_ptr, idx_ptr, b, e, H_in, W_in, H_out, W_out, hs, he, ws, we);
            return;
#endif
            const int64_t out_plane = H_out * W_out;
            for (int64_t nc = b; nc < e; ++nc) {
                const float* base = in_ptr + nc * in_plane;
                float* obase = out_ptr + nc * out_plane;
                int64_t* ibase = idx_ptr + nc * out_plane;
                for (int64_t h = 0; h < H_out; ++h) {
                    const int64_t h0 = hs[h], h1 = he[h];
                    float* orow = obase + h * W_out;
                    int64_t* irow = ibase + h * W_out;
                    for (int64_t w = 0; w < W_out; ++w) {
                        float max_val = -std::numeric_limits<float>::infinity();
                        int64_t max_off = -1;
                        for (int64_t ih = h0; ih < h1; ++ih) {
                            const float* row = base + ih * W_in;
                            for (int64_t iw = ws[w]; iw < we[w]; ++iw) {
                                const float val = row[iw];
                                if ((val > max_val) || std::isnan(val)) {
                                    max_val = val;
                                    max_off = ih * W_in + iw;
                                }
                            }
                        }
                        orow[w] = max_val;
                        irow[w] = max_off;
                    }
                }
            }
        };
        if (planes * in_plane <= 65536) {
            run_planes(0, planes);
        } else {
            parallel_for(0, planes, plane_grain, run_planes);
        }
        return std::make_tuple(out, indices);
    }

    TP_DISPATCH_ALL_TYPES(input.dtype(), "adaptive_max_pool2d_with_indices", [&]() {
        scalar_t* out_ptr = out.data_ptr<scalar_t>();
        int64_t* idx_ptr = indices.data_ptr<int64_t>();
        const scalar_t* in_ptr = input_c.data_ptr<scalar_t>();
        parallel_for(0, N * C * H_out, 1, [&](int64_t begin, int64_t end) {
            for (int64_t idx = begin; idx < end; ++idx) {
                const int64_t h = idx % H_out;
                const int64_t nc = idx / H_out;
                const scalar_t* in_base = in_ptr + nc * H_in * W_in;
                scalar_t* out_row = out_ptr + idx * W_out;
                int64_t* idx_row = idx_ptr + idx * W_out;
                const int64_t h_start = (h * H_in) / H_out;
                const int64_t h_end = 1 + (((h + 1) * H_in) - 1) / H_out;
                for (int64_t w = 0; w < W_out; ++w) {
                    const int64_t w_start = (w * W_in) / W_out;
                    const int64_t w_end = 1 + (((w + 1) * W_in) - 1) / W_out;
                    scalar_t max_val = std::numeric_limits<scalar_t>::is_iec559
                        ? -std::numeric_limits<scalar_t>::infinity()
                        : std::numeric_limits<scalar_t>::lowest();
                    int64_t max_off = -1;
                    for (int64_t ih = h_start; ih < h_end; ++ih) {
                        const scalar_t* row = in_base + ih * W_in;
                        for (int64_t iw = w_start; iw < w_end; ++iw) {
                            const scalar_t val = row[iw];
                            if ((val > max_val) || std::isnan(val)) { max_val = val; max_off = ih * W_in + iw; }
                        }
                    }
                    out_row[w] = max_val;
                    idx_row[w] = max_off;
                }
            }
        });
    });
    return std::make_tuple(out, indices);
}

std::tuple<Tensor, Tensor> adaptive_max_pool2d_out_cpu(
        const Tensor& input, const std::vector<int64_t>& output_size,
        Tensor& out, Tensor& indices) {
    auto values = adaptive_max_pool2d_with_indices_cpu(input, output_size);
    write_pooling_out("adaptive_max_pool2d", std::get<0>(values), out);
    write_pooling_out("adaptive_max_pool2d", std::get<1>(values), indices);
    return {out, indices};
}

Tensor adaptive_max_pool2d_with_indices_backward_cpu(const Tensor& grad_output, const Tensor& input,
                                                     const std::vector<int64_t>& output_size, const Tensor& indices) {
    (void)output_size;
    if (input.dim() == 3) {
        // Unbatched (C,H,W): pool as a batch of one, matching the forward.
        return adaptive_max_pool2d_with_indices_backward_cpu(
                   grad_output.unsqueeze(0), input.unsqueeze(0), output_size,
                   indices.unsqueeze(0))
            .squeeze(0);
    }
    if (grad_output.dim() != 4 || input.dim() != 4)
        TP_THROW(RuntimeError, "adaptive_max_pool2d_with_indices_backward: Expected 4D input and grad_output");
    // Channels-last frame: the scatter is driven by the saved indices alone,
    // so the channels-last max-pool scatter applies verbatim.  The saved
    // indices must come from the channels-last forward (channels-last order)
    // so their reads run densely; dense NCHW indices take the scalar path.
    // Accumulation order per input element matches the scalar frame, so
    // gradients are bit-identical.
    if (grad_output.is_contiguous(MemoryFormat::ChannelsLast) &&
        indices.is_contiguous(MemoryFormat::ChannelsLast) &&
        (input.dtype() == DType::Float32 || input.dtype() == DType::Float64) &&
        grad_output.dtype() == input.dtype()) {
        const std::vector<int64_t> sizes = input.shape();
        Tensor grad_input = Tensor::zeros(sizes, input.dtype(), input.device());
        grad_input = grad_input.as_strided(sizes, get_channels_last_strides(sizes), 0);
        adaptive_max_pool2d_backward_cl_stub(DeviceType::CPU,
                                             grad_output.data_ptr(),
                                             indices.data_ptr<int64_t>(),
                                             grad_input.data_ptr(),
                                             input.size(0), input.size(1),
                                             input.size(2), input.size(3),
                                             grad_output.size(2),
                                             grad_output.size(3),
                                             static_cast<int>(input.dtype()));
        return grad_input;
    }
    Tensor grad_input = Tensor::zeros(static_cast<std::vector<int64_t>>(input.shape()), input.dtype(), input.device());
    const Tensor go = grad_output.contiguous();
    const Tensor idx = indices.contiguous();
    TP_DISPATCH_ALL_TYPES(input.dtype(), "adaptive_max_pool2d_with_indices_backward", [&]() {
        scalar_t* gi = grad_input.data_ptr<scalar_t>();
        const scalar_t* gop = go.data_ptr<scalar_t>();
        const int64_t* idxp = idx.data_ptr<int64_t>();
        const int64_t plane = input.size(2) * input.size(3);
        const int64_t out_plane = go.size(2) * go.size(3);
        const int64_t NC = go.size(0) * go.size(1);
        // Scatter via indices: parallel over (n, c) planes (race free).
        parallel_for(0, NC, 1, [&](int64_t begin, int64_t end) {
            for (int64_t nc = begin; nc < end; ++nc) {
                scalar_t* gi_base = gi + nc * plane;
                const scalar_t* go_base = gop + nc * out_plane;
                const int64_t* idx_base = idxp + nc * out_plane;
                for (int64_t i = 0; i < out_plane; ++i) {
                    const int64_t max_idx = idx_base[i];
                    if (max_idx < 0) continue;
                    gi_base[max_idx] += go_base[i];
                }
            }
        });
    });
    return grad_input;
}

Tensor avg_pool3d_backward_cpu(const Tensor& grad_output, const Tensor& input,
                               const std::vector<int64_t>& kernel_size,
                               const std::vector<int64_t>& stride,
                               const std::vector<int64_t>& padding,
                               bool ceil_mode, bool count_include_pad,
                               std::optional<int64_t> divisor_override) {
    if (divisor_override.has_value() && *divisor_override == 0)
        TP_THROW(RuntimeError, "divisor must be not zero");
    if (grad_output.dim() == 4 && input.dim() == 4) {
        return avg_pool3d_backward_cpu(grad_output.unsqueeze(0), input.unsqueeze(0),
                                       kernel_size, stride, padding, ceil_mode,
                                       count_include_pad,
                                       divisor_override).squeeze(0);
    }
    if (grad_output.dim() != 5 || input.dim() != 5)
        TP_THROW(RuntimeError, "avg_pool3d_backward: Expected 5D input and grad_output");
    const int64_t N = input.size(0), C = input.size(1);
    const int64_t D = input.size(2), H = input.size(3), W = input.size(4);
    const int64_t oD = grad_output.size(2), oH = grad_output.size(3), oW = grad_output.size(4);
    const auto ks = expand_pool_param(kernel_size, "avg_pool3d_backward kernel_size", 3, 1);
    const auto st = expand_pool_param(stride.empty() ? ks : stride,
                                      "avg_pool3d_backward stride", 3, ks[0]);
    const auto pd = expand_pool_param(padding, "avg_pool3d_backward padding", 3, 0);
    const int64_t kd = ks[0], kh = ks[1], kw = ks[2];
    const int64_t sd = st[0], sh = st[1], sw = st[2];
    const int64_t pd_ = pd[0], ph = pd[1], pw = pd[2];
    if (sd == 0 || sh == 0 || sw == 0)
        TP_THROW(RuntimeError, "stride should not be zero");
    if (grad_output.is_contiguous(MemoryFormat::ChannelsLast3d) &&
        input.is_contiguous(MemoryFormat::ChannelsLast3d) &&
        (input.dtype() == DType::Float32 || input.dtype() == DType::Float64) &&
        grad_output.dtype() == input.dtype()) {
        const std::vector<int64_t> sizes = input.shape();
        Tensor grad_input = Tensor::zeros(sizes, input.dtype(), input.device());
        grad_input = grad_input.as_strided(
            sizes, get_channels_last_strides(sizes), 0);
        avg_pool3d_backward_cl_stub(
            DeviceType::CPU, grad_output.data_ptr(), grad_input.data_ptr(),
            N, C, D, H, W, oD, oH, oW, kd, kh, kw, sd, sh, sw,
            pd_, ph, pw, count_include_pad,
            divisor_override.has_value() ? *divisor_override : 0,
            static_cast<int>(input.dtype()));
        return grad_input;
    }
    Tensor grad_input = Tensor::zeros({N, C, D, H, W}, input.dtype(), input.device());
    const Tensor grad_output_c = grad_output.contiguous();
    TP_DISPATCH_FLOATING_TYPES_AND_LONG(input.dtype(), "avg_pool3d_backward", [&]() {
        scalar_t* gi = grad_input.data_ptr<scalar_t>();
        const scalar_t* go = grad_output_c.data_ptr<scalar_t>();
        // Scatter: parallel over (n, c) planes (race free).
        parallel_for(0, N * C, 1, [&](int64_t begin, int64_t end) {
            for (int64_t nc = begin; nc < end; ++nc) {
                scalar_t* gi_base = gi + nc * D * H * W;
                const scalar_t* go_base = go + nc * oD * oH * oW;
                for (int64_t od = 0; od < oD; ++od)
                for (int64_t oh = 0; oh < oH; ++oh)
                for (int64_t ow = 0; ow < oW; ++ow) {
                    // window bounds in padded coordinates first (pool_size includes
                    // padding when count_include_pad), then clip to the input.
                    int64_t d0 = od * sd - pd_, h0 = oh * sh - ph, w0 = ow * sw - pw;
                    int64_t d1 = std::min(d0 + kd, D + pd_), h1 = std::min(h0 + kh, H + ph), w1 = std::min(w0 + kw, W + pw);
                    int64_t pool_size = (d1 - d0) * (h1 - h0) * (w1 - w0);
                    int64_t cd0 = std::max(d0, int64_t(0)), ch0 = std::max(h0, int64_t(0)), cw0 = std::max(w0, int64_t(0));
                    int64_t cd1 = std::min(d1, D), ch1 = std::min(h1, H), cw1 = std::min(w1, W);
                    int64_t div = divisor_override.has_value() ? *divisor_override
                                  : count_include_pad ? pool_size
                                  : (cd1 - cd0) * (ch1 - ch0) * (cw1 - cw0);
                    if (div <= 0) continue;
                    const scalar_t g = go_base[(od * oH + oh) * oW + ow] / static_cast<scalar_t>(div);
                    for (int64_t d = cd0; d < cd1; ++d)
                    for (int64_t h = ch0; h < ch1; ++h) {
                        scalar_t* row = gi_base + (d * H + h) * W;
                        for (int64_t w = cw0; w < cw1; ++w) row[w] += g;
                    }
                }
            }
        });
    });
    return grad_input;
}

#if defined(__x86_64__) && (defined(__GNUC__) || defined(__clang__))
__attribute__((target("avx512f"), noinline))
static void adaptive_avg_pool3d_f32_vols_avx512(
        const float* __restrict in, float* __restrict out,
        int64_t nc_begin, int64_t nc_end,
        int64_t D, int64_t H, int64_t W,
        int64_t oD, int64_t oH, int64_t oW,
        const int64_t* ds, const int64_t* de,
        const int64_t* hs, const int64_t* he,
        const int64_t* ws, const int64_t* we) {
    const int64_t in_slice = H * W;
    const int64_t in_vol = D * in_slice;
    const int64_t out_vol = oD * oH * oW;
    if (oD == 1 && oH == 1 && oW == 1) {
        const float inv = 1.0f / static_cast<float>(in_vol);
        for (int64_t nc = nc_begin; nc < nc_end; ++nc) {
            const float* p = in + nc * in_vol;
            __m512 a0 = _mm512_setzero_ps(), a1 = _mm512_setzero_ps();
            __m512 a2 = _mm512_setzero_ps(), a3 = _mm512_setzero_ps();
            int64_t i = 0;
            for (; i + 64 <= in_vol; i += 64) {
                a0 = _mm512_add_ps(a0, _mm512_loadu_ps(p + i));
                a1 = _mm512_add_ps(a1, _mm512_loadu_ps(p + i + 16));
                a2 = _mm512_add_ps(a2, _mm512_loadu_ps(p + i + 32));
                a3 = _mm512_add_ps(a3, _mm512_loadu_ps(p + i + 48));
            }
            __m512 acc = _mm512_add_ps(_mm512_add_ps(a0, a1), _mm512_add_ps(a2, a3));
            for (; i + 16 <= in_vol; i += 16) acc = _mm512_add_ps(acc, _mm512_loadu_ps(p + i));
            const __m256 s256 = _mm256_add_ps(
                _mm512_castps512_ps256(acc),
                _mm256_castpd_ps(_mm512_extractf64x4_pd(_mm512_castps_pd(acc), 1)));
            __m128 s = _mm_add_ps(_mm256_castps256_ps128(s256), _mm256_extractf128_ps(s256, 1));
            s = _mm_add_ps(s, _mm_movehl_ps(s, s));
            float total = _mm_cvtss_f32(_mm_add_ss(s, _mm_shuffle_ps(s, s, 1)));
            for (; i < in_vol; ++i) total += p[i];
            out[nc] = total * inv;
        }
        return;
    }
    for (int64_t nc = nc_begin; nc < nc_end; ++nc) {
        const float* vin = in + nc * in_vol;
        float* vout = out + nc * out_vol;
        for (int64_t d = 0; d < oD; ++d) {
            const int64_t d0 = ds[d], d1 = de[d], kd = d1 - d0;
            for (int64_t h = 0; h < oH; ++h) {
                const int64_t h0 = hs[h], h1 = he[h], kh = h1 - h0;
                float* orow = vout + (d * oH + h) * oW;
                int64_t w = 0;
                while (w < oW) {
                    const int64_t w0 = ws[w], w1 = we[w], kw = w1 - w0;
                    if (kw == 4 && w + 3 < oW &&
                        ws[w + 1] == w0 + 4 && we[w + 1] == w0 + 8 &&
                        ws[w + 2] == w0 + 8 && we[w + 2] == w0 + 12 &&
                        ws[w + 3] == w0 + 12 && we[w + 3] == w0 + 16) {
                        __m512 acc = _mm512_setzero_ps();
                        for (int64_t z = d0; z < d1; ++z) {
                            const float* sl = vin + z * in_slice + w0;
                            for (int64_t y = h0; y < h1; ++y) {
                                acc = _mm512_add_ps(acc, _mm512_loadu_ps(sl + y * W));
                            }
                        }
                        const float inv = 1.0f / static_cast<float>(kd * kh * 4);
                        const __m256 lo8 = _mm512_castps512_ps256(acc);
                        const __m256 hi8 = _mm256_castpd_ps(_mm512_extractf64x4_pd(_mm512_castps_pd(acc), 1));
                        const __m128 b0 = _mm256_castps256_ps128(lo8);
                        const __m128 b1 = _mm256_extractf128_ps(lo8, 1);
                        const __m128 b2 = _mm256_castps256_ps128(hi8);
                        const __m128 b3 = _mm256_extractf128_ps(hi8, 1);
                        const __m128 s01 = _mm_hadd_ps(b0, b1);
                        const __m128 s23 = _mm_hadd_ps(b2, b3);
                        _mm_storeu_ps(orow + w, _mm_mul_ps(_mm_hadd_ps(s01, s23), _mm_set1_ps(inv)));
                        w += 4;
                        continue;
                    }
                    const float inv = 1.0f / static_cast<float>(kd * kh * kw);
                    float total = 0.0f;
                    if (kw >= 8) {
                        __m256 acc = _mm256_setzero_ps();
                        const int64_t w_vec = w0 + (kw & ~int64_t(7));
                        for (int64_t z = d0; z < d1; ++z) {
                            const float* sl = vin + z * in_slice;
                            for (int64_t y = h0; y < h1; ++y) {
                                const float* row = sl + y * W;
                                for (int64_t x = w0; x < w_vec; x += 8) acc = _mm256_add_ps(acc, _mm256_loadu_ps(row + x));
                                for (int64_t x = w_vec; x < w1; ++x) total += row[x];
                            }
                        }
                        __m128 s = _mm_add_ps(_mm256_castps256_ps128(acc), _mm256_extractf128_ps(acc, 1));
                        s = _mm_add_ps(s, _mm_movehl_ps(s, s));
                        total += _mm_cvtss_f32(_mm_add_ss(s, _mm_shuffle_ps(s, s, 1)));
                    } else if (kw >= 4) {
                        __m128 acc = _mm_setzero_ps();
                        for (int64_t z = d0; z < d1; ++z) {
                            const float* sl = vin + z * in_slice;
                            for (int64_t y = h0; y < h1; ++y) {
                                const float* row = sl + y * W;
                                acc = _mm_add_ps(acc, _mm_loadu_ps(row + w0));
                                for (int64_t x = w0 + 4; x < w1; ++x) total += row[x];
                            }
                        }
                        __m128 s = _mm_add_ps(acc, _mm_movehl_ps(acc, acc));
                        total += _mm_cvtss_f32(_mm_add_ss(s, _mm_shuffle_ps(s, s, 1)));
                    } else {
                        for (int64_t z = d0; z < d1; ++z) {
                            const float* sl = vin + z * in_slice;
                            for (int64_t y = h0; y < h1; ++y) {
                                const float* row = sl + y * W;
                                for (int64_t x = w0; x < w1; ++x) total += row[x];
                            }
                        }
                    }
                    orow[w] = total * inv;
                    ++w;
                }
            }
        }
    }
}

__attribute__((target("avx2"), noinline))
static void adaptive_avg_pool3d_f32_vols_avx2(
        const float* __restrict in, float* __restrict out,
        int64_t nc_begin, int64_t nc_end,
        int64_t D, int64_t H, int64_t W,
        int64_t oD, int64_t oH, int64_t oW,
        const int64_t* ds, const int64_t* de,
        const int64_t* hs, const int64_t* he,
        const int64_t* ws, const int64_t* we) {
    const int64_t in_slice = H * W;
    const int64_t in_vol = D * in_slice;
    const int64_t out_vol = oD * oH * oW;
    if (oD == 1 && oH == 1 && oW == 1) {
        const float inv = 1.0f / static_cast<float>(in_vol);
        for (int64_t nc = nc_begin; nc < nc_end; ++nc) {
            const float* p = in + nc * in_vol;
            __m256 a0 = _mm256_setzero_ps(), a1 = _mm256_setzero_ps();
            __m256 a2 = _mm256_setzero_ps(), a3 = _mm256_setzero_ps();
            int64_t i = 0;
            for (; i + 32 <= in_vol; i += 32) {
                a0 = _mm256_add_ps(a0, _mm256_loadu_ps(p + i));
                a1 = _mm256_add_ps(a1, _mm256_loadu_ps(p + i + 8));
                a2 = _mm256_add_ps(a2, _mm256_loadu_ps(p + i + 16));
                a3 = _mm256_add_ps(a3, _mm256_loadu_ps(p + i + 24));
            }
            __m256 acc = _mm256_add_ps(_mm256_add_ps(a0, a1), _mm256_add_ps(a2, a3));
            for (; i + 8 <= in_vol; i += 8) acc = _mm256_add_ps(acc, _mm256_loadu_ps(p + i));
            __m128 s = _mm_add_ps(_mm256_castps256_ps128(acc), _mm256_extractf128_ps(acc, 1));
            s = _mm_add_ps(s, _mm_movehl_ps(s, s));
            float total = _mm_cvtss_f32(_mm_add_ss(s, _mm_shuffle_ps(s, s, 1)));
            for (; i < in_vol; ++i) total += p[i];
            out[nc] = total * inv;
        }
        return;
    }
    for (int64_t nc = nc_begin; nc < nc_end; ++nc) {
        const float* vin = in + nc * in_vol;
        float* vout = out + nc * out_vol;
        for (int64_t d = 0; d < oD; ++d) {
            const int64_t d0 = ds[d], d1 = de[d], kd = d1 - d0;
            for (int64_t h = 0; h < oH; ++h) {
                const int64_t h0 = hs[h], h1 = he[h], kh = h1 - h0;
                float* orow = vout + (d * oH + h) * oW;
                int64_t w = 0;
                while (w < oW) {
                    const int64_t w0 = ws[w], w1 = we[w], kw = w1 - w0;
                    if (kw == 4 && w + 3 < oW &&
                        ws[w + 1] == w0 + 4 && we[w + 1] == w0 + 8 &&
                        ws[w + 2] == w0 + 8 && we[w + 2] == w0 + 12 &&
                        ws[w + 3] == w0 + 12 && we[w + 3] == w0 + 16) {
                        __m256 a0 = _mm256_setzero_ps(), a1 = _mm256_setzero_ps();
                        for (int64_t z = d0; z < d1; ++z) {
                            const float* sl = vin + z * in_slice + w0;
                            for (int64_t y = h0; y < h1; ++y) {
                                const float* r = sl + y * W;
                                a0 = _mm256_add_ps(a0, _mm256_loadu_ps(r));
                                a1 = _mm256_add_ps(a1, _mm256_loadu_ps(r + 8));
                            }
                        }
                        const float inv = 1.0f / static_cast<float>(kd * kh * 4);
                        const __m128 b0 = _mm256_castps256_ps128(a0);
                        const __m128 b1 = _mm256_extractf128_ps(a0, 1);
                        const __m128 b2 = _mm256_castps256_ps128(a1);
                        const __m128 b3 = _mm256_extractf128_ps(a1, 1);
                        const __m128 s01 = _mm_hadd_ps(b0, b1);
                        const __m128 s23 = _mm_hadd_ps(b2, b3);
                        _mm_storeu_ps(orow + w, _mm_mul_ps(_mm_hadd_ps(s01, s23), _mm_set1_ps(inv)));
                        w += 4;
                        continue;
                    }
                    if (kw == 4 && w + 1 < oW && ws[w + 1] == w0 + 4 && we[w + 1] == w0 + 8) {
                        __m256 acc = _mm256_setzero_ps();
                        for (int64_t z = d0; z < d1; ++z) {
                            const float* sl = vin + z * in_slice + w0;
                            for (int64_t y = h0; y < h1; ++y) {
                                acc = _mm256_add_ps(acc, _mm256_loadu_ps(sl + y * W));
                            }
                        }
                        const float inv = 1.0f / static_cast<float>(kd * kh * 4);
                        const __m128 b0 = _mm256_castps256_ps128(acc);
                        const __m128 b1 = _mm256_extractf128_ps(acc, 1);
                        const __m128 s0 = _mm_add_ps(b0, _mm_movehl_ps(b0, b0));
                        const __m128 s1 = _mm_add_ps(b1, _mm_movehl_ps(b1, b1));
                        orow[w]     = _mm_cvtss_f32(_mm_add_ss(s0, _mm_shuffle_ps(s0, s0, 1))) * inv;
                        orow[w + 1] = _mm_cvtss_f32(_mm_add_ss(s1, _mm_shuffle_ps(s1, s1, 1))) * inv;
                        w += 2;
                        continue;
                    }
                    const float inv = 1.0f / static_cast<float>(kd * kh * kw);
                    float total = 0.0f;
                    if (kw >= 8) {
                        __m256 acc = _mm256_setzero_ps();
                        const int64_t w_vec = w0 + (kw & ~int64_t(7));
                        for (int64_t z = d0; z < d1; ++z) {
                            const float* sl = vin + z * in_slice;
                            for (int64_t y = h0; y < h1; ++y) {
                                const float* row = sl + y * W;
                                for (int64_t x = w0; x < w_vec; x += 8) acc = _mm256_add_ps(acc, _mm256_loadu_ps(row + x));
                                for (int64_t x = w_vec; x < w1; ++x) total += row[x];
                            }
                        }
                        __m128 s = _mm_add_ps(_mm256_castps256_ps128(acc), _mm256_extractf128_ps(acc, 1));
                        s = _mm_add_ps(s, _mm_movehl_ps(s, s));
                        total += _mm_cvtss_f32(_mm_add_ss(s, _mm_shuffle_ps(s, s, 1)));
                    } else if (kw >= 4) {
                        __m128 acc = _mm_setzero_ps();
                        for (int64_t z = d0; z < d1; ++z) {
                            const float* sl = vin + z * in_slice;
                            for (int64_t y = h0; y < h1; ++y) {
                                const float* row = sl + y * W;
                                acc = _mm_add_ps(acc, _mm_loadu_ps(row + w0));
                                for (int64_t x = w0 + 4; x < w1; ++x) total += row[x];
                            }
                        }
                        __m128 s = _mm_add_ps(acc, _mm_movehl_ps(acc, acc));
                        total += _mm_cvtss_f32(_mm_add_ss(s, _mm_shuffle_ps(s, s, 1)));
                    } else {
                        for (int64_t z = d0; z < d1; ++z) {
                            const float* sl = vin + z * in_slice;
                            for (int64_t y = h0; y < h1; ++y) {
                                const float* row = sl + y * W;
                                for (int64_t x = w0; x < w1; ++x) total += row[x];
                            }
                        }
                    }
                    orow[w] = total * inv;
                    ++w;
                }
            }
        }
    }
}
#elif defined(__aarch64__)
static inline void adaptive_avg_pool3d_f32_vols_neon(
        const float* __restrict in, float* __restrict out,
        int64_t nc_begin, int64_t nc_end,
        int64_t D, int64_t H, int64_t W,
        int64_t oD, int64_t oH, int64_t oW,
        const int64_t* ds, const int64_t* de,
        const int64_t* hs, const int64_t* he,
        const int64_t* ws, const int64_t* we) {
    const int64_t in_slice = H * W;
    const int64_t in_vol = D * in_slice;
    const int64_t out_vol = oD * oH * oW;
    if (oD == 1 && oH == 1 && oW == 1) {
        const float inv = 1.0f / static_cast<float>(in_vol);
        for (int64_t nc = nc_begin; nc < nc_end; ++nc) {
            const float* p = in + nc * in_vol;
            float32x4_t a0 = vdupq_n_f32(0.0f), a1 = a0, a2 = a0, a3 = a0;
            int64_t i = 0;
            for (; i + 16 <= in_vol; i += 16) {
                a0 = vaddq_f32(a0, vld1q_f32(p + i));
                a1 = vaddq_f32(a1, vld1q_f32(p + i + 4));
                a2 = vaddq_f32(a2, vld1q_f32(p + i + 8));
                a3 = vaddq_f32(a3, vld1q_f32(p + i + 12));
            }
            float32x4_t acc = vaddq_f32(vaddq_f32(a0, a1), vaddq_f32(a2, a3));
            for (; i + 4 <= in_vol; i += 4) acc = vaddq_f32(acc, vld1q_f32(p + i));
            float total = vaddvq_f32(acc);
            for (; i < in_vol; ++i) total += p[i];
            out[nc] = total * inv;
        }
        return;
    }
    for (int64_t nc = nc_begin; nc < nc_end; ++nc) {
        const float* vin = in + nc * in_vol;
        float* vout = out + nc * out_vol;
        for (int64_t d = 0; d < oD; ++d) {
            const int64_t d0 = ds[d], d1 = de[d], kd = d1 - d0;
            for (int64_t h = 0; h < oH; ++h) {
                const int64_t h0 = hs[h], h1 = he[h], kh = h1 - h0;
                float* orow = vout + (d * oH + h) * oW;
                int64_t w = 0;
                while (w < oW) {
                    const int64_t w0 = ws[w], w1 = we[w], kw = w1 - w0;
                    if (kw == 4 && w + 3 < oW &&
                        ws[w + 1] == w0 + 4 && we[w + 1] == w0 + 8 &&
                        ws[w + 2] == w0 + 8 && we[w + 2] == w0 + 12 &&
                        ws[w + 3] == w0 + 12 && we[w + 3] == w0 + 16) {
                        float32x4_t a0 = vdupq_n_f32(0.0f), a1 = a0, a2 = a0, a3 = a0;
                        for (int64_t z = d0; z < d1; ++z) {
                            const float* sl = vin + z * in_slice + w0;
                            for (int64_t y = h0; y < h1; ++y) {
                                const float* r = sl + y * W;
                                a0 = vaddq_f32(a0, vld1q_f32(r));
                                a1 = vaddq_f32(a1, vld1q_f32(r + 4));
                                a2 = vaddq_f32(a2, vld1q_f32(r + 8));
                                a3 = vaddq_f32(a3, vld1q_f32(r + 12));
                            }
                        }
                        const float inv = 1.0f / static_cast<float>(kd * kh * 4);
                        const float32x4_t s01 = vpaddq_f32(a0, a1);
                        const float32x4_t s23 = vpaddq_f32(a2, a3);
                        vst1q_f32(orow + w, vmulq_f32(vpaddq_f32(s01, s23), vdupq_n_f32(inv)));
                        w += 4;
                        continue;
                    }
                    if (kw == 4 && w + 1 < oW && ws[w + 1] == w0 + 4 && we[w + 1] == w0 + 8) {
                        float32x4_t a0 = vdupq_n_f32(0.0f), a1 = vdupq_n_f32(0.0f);
                        for (int64_t z = d0; z < d1; ++z) {
                            const float* sl = vin + z * in_slice + w0;
                            for (int64_t y = h0; y < h1; ++y) {
                                const float* r = sl + y * W;
                                a0 = vaddq_f32(a0, vld1q_f32(r));
                                a1 = vaddq_f32(a1, vld1q_f32(r + 4));
                            }
                        }
                        const float inv = 1.0f / static_cast<float>(kd * kh * 4);
                        orow[w]     = vaddvq_f32(a0) * inv;
                        orow[w + 1] = vaddvq_f32(a1) * inv;
                        w += 2;
                        continue;
                    }
                    const float inv = 1.0f / static_cast<float>(kd * kh * kw);
                    float total = 0.0f;
                    if (kw >= 8) {
                        float32x4_t a0 = vdupq_n_f32(0.0f), a1 = vdupq_n_f32(0.0f);
                        const int64_t w_vec = w0 + (kw & ~int64_t(7));
                        for (int64_t z = d0; z < d1; ++z) {
                            const float* sl = vin + z * in_slice;
                            for (int64_t y = h0; y < h1; ++y) {
                                const float* row = sl + y * W;
                                for (int64_t x = w0; x < w_vec; x += 8) {
                                    a0 = vaddq_f32(a0, vld1q_f32(row + x));
                                    a1 = vaddq_f32(a1, vld1q_f32(row + x + 4));
                                }
                                for (int64_t x = w_vec; x < w1; ++x) total += row[x];
                            }
                        }
                        total += vaddvq_f32(vaddq_f32(a0, a1));
                    } else if (kw >= 4) {
                        float32x4_t a0 = vdupq_n_f32(0.0f);
                        for (int64_t z = d0; z < d1; ++z) {
                            const float* sl = vin + z * in_slice;
                            for (int64_t y = h0; y < h1; ++y) {
                                const float* row = sl + y * W;
                                a0 = vaddq_f32(a0, vld1q_f32(row + w0));
                                for (int64_t x = w0 + 4; x < w1; ++x) total += row[x];
                            }
                        }
                        total += vaddvq_f32(a0);
                    } else {
                        for (int64_t z = d0; z < d1; ++z) {
                            const float* sl = vin + z * in_slice;
                            for (int64_t y = h0; y < h1; ++y) {
                                const float* row = sl + y * W;
                                for (int64_t x = w0; x < w1; ++x) total += row[x];
                            }
                        }
                    }
                    orow[w] = total * inv;
                    ++w;
                }
            }
        }
    }
}
#endif

// start = floor(i * in / out), end = ceil((i+1) * in / out).
Tensor adaptive_avg_pool3d_cpu(const Tensor& input, const std::vector<int64_t>& output_size) {
    if (isQuantizedType(input.dtype())) return quant::pool_cpu(input, output_size, {}, {}, {}, false, false, {}, 1);

    if (input.dim() == 4)
        return adaptive_avg_pool3d_cpu(input.unsqueeze(0), output_size).squeeze(0);
    if (input.dim() != 5) TP_THROW(RuntimeError, "adaptive_avg_pool3d: Expected 5D input");
    if (output_size.size() != 3)
        TP_THROW(RuntimeError, "adaptive_avg_pool3d: output_size must be 3");
    const int64_t N = input.size(0), C = input.size(1);
    const int64_t D = input.size(2), H = input.size(3), W = input.size(4);
    const int64_t oD = output_size[0], oH = output_size[1], oW = output_size[2];
    if (oD < 0 || oH < 0 || oW < 0)
        TP_THROW(RuntimeError,
                 "adaptive_avg_pool3d: elements of output_size must be greater "
                 "than or equal to 0 but received {", oD, ", ", oH, ", ", oW, "}");
    if (input.is_contiguous(MemoryFormat::ChannelsLast3d) &&
        (input.dtype() == DType::Float32 || input.dtype() == DType::Float64)) {
        const std::vector<int64_t> out_sizes = {N, C, oD, oH, oW};
        Tensor out = Tensor::empty(out_sizes, input.dtype(), input.device());
        out = out.as_strided(out_sizes, get_channels_last_strides(out_sizes), 0);
        adaptive_avg_pool3d_cl_stub(DeviceType::CPU, input.data_ptr(), out.data_ptr(),
                                    N, C, D, H, W, oD, oH, oW,
                                    static_cast<int>(input.dtype()));
        return out;
    }
    Tensor out = Tensor::empty({N, C, oD, oH, oW}, input.dtype(), input.device());
    if (N == 0 || C == 0 || oD == 0 || oH == 0 || oW == 0) return out;
    const Tensor input_c = input.is_contiguous() ? input : input.contiguous();
    if (input.dtype() == DType::Float32 && D > 0 && H > 0 && W > 0) {
        int64_t bounds_stack[256];
        std::vector<int64_t> bounds_heap;
        int64_t* bounds = bounds_stack;
        if (2 * (oD + oH + oW) > 256) {
            bounds_heap.resize(static_cast<size_t>(2 * (oD + oH + oW)));
            bounds = bounds_heap.data();
        }
        int64_t* ds = bounds;
        int64_t* de = ds + oD;
        int64_t* hs = de + oD;
        int64_t* he = hs + oH;
        int64_t* ws = he + oH;
        int64_t* we = ws + oW;
        for (int64_t d = 0; d < oD; ++d) {
            ds[d] = (d * D) / oD;
            de[d] = 1 + (((d + 1) * D) - 1) / oD;
        }
        for (int64_t h = 0; h < oH; ++h) {
            hs[h] = (h * H) / oH;
            he[h] = 1 + (((h + 1) * H) - 1) / oH;
        }
        for (int64_t w = 0; w < oW; ++w) {
            ws[w] = (w * W) / oW;
            we[w] = 1 + (((w + 1) * W) - 1) / oW;
        }
        const float* ip = input_c.data_ptr<float>();
        float* op = out.data_ptr<float>();
        const int64_t vols = N * C;
        const int64_t in_vol = D * H * W;
        const int64_t vol_grain = std::max<int64_t>(1, 32768 / std::max<int64_t>(in_vol, 1));
        auto run_vols = [&](int64_t b, int64_t e) {
#if defined(__x86_64__) && (defined(__GNUC__) || defined(__clang__))
            if (pool_has_avx512()) {
                adaptive_avg_pool3d_f32_vols_avx512(ip, op, b, e, D, H, W, oD, oH, oW, ds, de, hs, he, ws, we);
                return;
            }
            if (pool_has_avx2()) {
                adaptive_avg_pool3d_f32_vols_avx2(ip, op, b, e, D, H, W, oD, oH, oW, ds, de, hs, he, ws, we);
                return;
            }
#elif defined(__aarch64__)
            adaptive_avg_pool3d_f32_vols_neon(ip, op, b, e, D, H, W, oD, oH, oW, ds, de, hs, he, ws, we);
            return;
#endif
            const int64_t in_slice = H * W;
            const int64_t out_vol = oD * oH * oW;
            for (int64_t nc = b; nc < e; ++nc) {
                const float* vin = ip + nc * in_vol;
                float* vout = op + nc * out_vol;
                for (int64_t d = 0; d < oD; ++d) {
                    const int64_t d0 = ds[d], d1 = de[d], kd = d1 - d0;
                    for (int64_t h = 0; h < oH; ++h) {
                        const int64_t h0 = hs[h], h1 = he[h], kh = h1 - h0;
                        float* orow = vout + (d * oH + h) * oW;
                        for (int64_t w = 0; w < oW; ++w) {
                            const int64_t w0 = ws[w], w1 = we[w];
                            float sum = 0.0f;
                            for (int64_t z = d0; z < d1; ++z)
                            for (int64_t y = h0; y < h1; ++y) {
                                const float* row = vin + z * in_slice + y * W;
                                for (int64_t x = w0; x < w1; ++x) sum += row[x];
                            }
                            orow[w] = sum / static_cast<float>(kd * kh * (w1 - w0));
                        }
                    }
                }
            }
        };
        if (vols * in_vol <= 32768) {
            run_vols(0, vols);
        } else {
            parallel_for(0, vols, vol_grain, run_vols);
        }
        return out;
    }
    TP_DISPATCH_FLOATING_TYPES_AND_LONG(input.dtype(), "adaptive_avg_pool3d", [&]() {
        scalar_t* op = out.data_ptr<scalar_t>();
        const scalar_t* ip = input_c.data_ptr<scalar_t>();
        parallel_for(0, N * C * oD * oH, 1, [&](int64_t begin, int64_t end) {
            for (int64_t idx = begin; idx < end; ++idx) {
                const int64_t h = idx % oH;
                const int64_t d = (idx / oH) % oD;
                const int64_t nc = idx / (oH * oD);
                const scalar_t* in_base = ip + nc * D * H * W;
                scalar_t* out_row = op + idx * oW;

                const int64_t ds = d * D / oD;
                const int64_t de = static_cast<int64_t>(std::ceil((d + 1) * D / static_cast<double>(oD)));
                const int64_t hs = h * H / oH;
                const int64_t he = static_cast<int64_t>(std::ceil((h + 1) * H / static_cast<double>(oH)));

                for (int64_t w = 0; w < oW; ++w) {
                    const int64_t ws = w * W / oW;
                    const int64_t we = static_cast<int64_t>(std::ceil((w + 1) * W / static_cast<double>(oW)));
                    scalar_t sum = scalar_t(0);
                    for (int64_t z = ds; z < de; ++z)
                    for (int64_t y = hs; y < he; ++y) {
                        const scalar_t* row = in_base + (z * H + y) * W;
                        for (int64_t x = ws; x < we; ++x) sum += row[x];
                    }
                    out_row[w] = sum / static_cast<scalar_t>((de - ds) * (he - hs) * (we - ws));
                }
            }
        });
    });
    return out;
}

Tensor adaptive_avg_pool3d_backward_cpu(const Tensor& grad_output, const Tensor& input) {
    if (grad_output.dim() == 4 && input.dim() == 4)
        return adaptive_avg_pool3d_backward_cpu(grad_output.unsqueeze(0),
                                                input.unsqueeze(0)).squeeze(0);
    if (grad_output.dim() != 5 || input.dim() != 5)
        TP_THROW(RuntimeError, "adaptive_avg_pool3d_backward: Expected 5D input and grad_output");
    const int64_t N = input.size(0), C = input.size(1);
    const int64_t D = input.size(2), H = input.size(3), W = input.size(4);
    const int64_t oD = grad_output.size(2), oH = grad_output.size(3), oW = grad_output.size(4);
    if (input.is_contiguous(MemoryFormat::ChannelsLast3d) &&
        grad_output.is_contiguous(MemoryFormat::ChannelsLast3d) &&
        input.dtype() == grad_output.dtype() &&
        (input.dtype() == DType::Float32 || input.dtype() == DType::Float64)) {
        const std::vector<int64_t> sizes = input.shape();
        Tensor grad_input = Tensor::zeros(sizes, input.dtype(), input.device());
        grad_input = grad_input.as_strided(sizes, get_channels_last_strides(sizes), 0);
        adaptive_avg_pool3d_backward_cl_stub(
            DeviceType::CPU, grad_output.data_ptr(), grad_input.data_ptr(),
            N, C, D, H, W, oD, oH, oW, static_cast<int>(input.dtype()));
        return grad_input;
    }
    Tensor grad_input = Tensor::zeros({N, C, D, H, W}, input.dtype(), input.device());
    const Tensor grad_output_c = grad_output.contiguous();
    TP_DISPATCH_FLOATING_TYPES_AND_LONG(input.dtype(), "adaptive_avg_pool3d_backward", [&]() {
        scalar_t* gi = grad_input.data_ptr<scalar_t>();
        const scalar_t* go = grad_output_c.data_ptr<scalar_t>();
        // Scatter: parallel over (n, c) planes (race free).
        parallel_for(0, N * C, 1, [&](int64_t begin, int64_t end) {
            for (int64_t nc = begin; nc < end; ++nc) {
                scalar_t* gi_base = gi + nc * D * H * W;
                const scalar_t* go_base = go + nc * oD * oH * oW;
                for (int64_t d = 0; d < oD; ++d) {
                    const int64_t ds = d * D / oD;
                    const int64_t de = static_cast<int64_t>(std::ceil((d + 1) * D / static_cast<double>(oD)));
                    for (int64_t h = 0; h < oH; ++h) {
                        const int64_t hs = h * H / oH;
                        const int64_t he = static_cast<int64_t>(std::ceil((h + 1) * H / static_cast<double>(oH)));
                        for (int64_t w = 0; w < oW; ++w) {
                            const int64_t ws = w * W / oW;
                            const int64_t we = static_cast<int64_t>(std::ceil((w + 1) * W / static_cast<double>(oW)));
                            const scalar_t g =
                                go_base[(d * oH + h) * oW + w] /
                                static_cast<scalar_t>((de - ds) * (he - hs) * (we - ws));
                            for (int64_t z = ds; z < de; ++z)
                            for (int64_t y = hs; y < he; ++y) {
                                scalar_t* row = gi_base + (z * H + y) * W;
                                for (int64_t x = ws; x < we; ++x) row[x] += g;
                            }
                        }
                    }
                }
            }
        });
    });
    return grad_input;
}

// ---------------------------------------------------------------------------
// Pool.h pooling_output_shape_pad_lr; indices are linear offsets into the
// per-(n, c) input plane (H*W for 2d, D*H*W for 3d); NaN wins the window and
// ---------------------------------------------------------------------------

static inline int64_t div_rtn(int64_t a, int64_t b) {
    int64_t q = a / b;
    if ((a % b != 0) && ((a < 0) != (b < 0))) --q;
    return q;
}

static int64_t pooling_output_shape_aten(int64_t in, int64_t k, int64_t pad,
                                         int64_t stride, int64_t dilation,
                                         bool ceil_mode) {
    if (stride == 0) TP_THROW(RuntimeError, "stride should not be zero");
    int64_t out = div_rtn(in + 2 * pad - dilation * (k - 1) - 1 +
                              (ceil_mode ? stride - 1 : 0), stride) + 1;
    if (ceil_mode && (out - 1) * stride >= in + pad) --out;
    return out;
}

std::tuple<Tensor, Tensor> max_pool2d_with_indices_cpu(
    const Tensor& input, const std::vector<int64_t>& kernel_size,
    const std::vector<int64_t>& stride, const std::vector<int64_t>& padding,
    const std::vector<int64_t>& dilation, bool ceil_mode) {
    if (input.dim() == 3) {
        auto r = max_pool2d_with_indices_cpu(input.unsqueeze(0), kernel_size,
                                             stride, padding, dilation, ceil_mode);
        return std::make_tuple(std::get<0>(r).squeeze(0), std::get<1>(r).squeeze(0));
    }
    if (input.dim() != 4) TP_THROW(RuntimeError, "max_pool2d_with_indices: Expected 4D input");
    const int64_t N = input.size(0), C = input.size(1);
    const int64_t H_in = input.size(2), W_in = input.size(3);

    const auto ks = expand_pool_param(kernel_size, "max_pool2d_with_indices kernel_size", 2, 1);
    const auto st = expand_pool_param(stride.empty() ? ks : stride, "max_pool2d_with_indices stride", 2, ks[0]);
    const auto pd = expand_pool_param(padding, "max_pool2d_with_indices padding", 2, 0);
    const auto dl = expand_pool_param(dilation, "max_pool2d_with_indices dilation", 2, 1);
    const int64_t kH = ks[0], kW = ks[1], sH = st[0], sW = st[1];
    const int64_t pH = pd[0], pW = pd[1], dH = dl[0], dW = dl[1];

    const int64_t H_out = pooling_output_shape_aten(H_in, kH, pH, sH, dH, ceil_mode);
    const int64_t W_out = pooling_output_shape_aten(W_in, kW, pW, sW, dW, ceil_mode);
    if (H_out <= 0 || W_out <= 0)
        TP_THROW(RuntimeError, "max_pool2d_with_indices: Calculated output size is too small");

    // Channels-last frames pool the NHWC buffer in place; the channel span
    // is the tier-compiled vectorized dimension (cpu/PoolingKernels.h).
    // Values come back channels-last, and the indices carry the same winners
    // as the scalar frame but in channels-last order (dense per output
    // position), which is what keeps the scan's index traffic dense.  Other
    // dtypes take the NCHW path.
    if (input.is_contiguous(MemoryFormat::ChannelsLast) &&
        (input.dtype() == DType::Float32 || input.dtype() == DType::Float64)) {
        const std::vector<int64_t> out_sizes = {N, C, H_out, W_out};
        Tensor out = Tensor::empty(out_sizes, input.dtype(), input.device());
        out = out.as_strided(out_sizes, get_channels_last_strides(out_sizes), 0);
        Tensor indices = Tensor::empty(out_sizes, DType::Int64, input.device());
        indices = indices.as_strided(out_sizes, get_channels_last_strides(out_sizes), 0);
        max_pool2d_cl_stub(DeviceType::CPU, input.data_ptr(), out.data_ptr(),
                           indices.data_ptr<int64_t>(),
                           N, C, H_in, W_in, H_out, W_out, kH, kW, sH, sW,
                           pH, pW, dH, dW, static_cast<int>(input.dtype()));
        return std::make_tuple(out, indices);
    }

    const Tensor input_c = input.is_contiguous() ? input : input.contiguous();
    Tensor out = Tensor::empty({N, C, H_out, W_out}, input.dtype(), input.device());
    Tensor indices = Tensor::empty({N, C, H_out, W_out}, DType::Int64, input.device());

    TP_DISPATCH_ALL_TYPES(input.dtype(), "max_pool2d_with_indices", [&]() {
        scalar_t* out_ptr = out.data_ptr<scalar_t>();
        int64_t* idx_ptr = indices.data_ptr<int64_t>();
        const scalar_t* in_ptr = input_c.data_ptr<scalar_t>();
        parallel_for(0, N * C, 1, [&](int64_t begin, int64_t end) {
            for (int64_t nc = begin; nc < end; ++nc) {
                const scalar_t* plane = in_ptr + nc * H_in * W_in;
                scalar_t* out_base = out_ptr + nc * H_out * W_out;
                int64_t* idx_base = idx_ptr + nc * H_out * W_out;
                for (int64_t h = 0; h < H_out; ++h) {
                    const int64_t h_start = h * sH - pH;
                    int64_t kh0 = 0, kh1 = kH;
                    if (dH == 1) {
                        if (h_start < 0) kh0 = -h_start;
                        if (h_start + kH > H_in) kh1 = H_in - h_start;
                    } else {
                        while (kh0 < kH && h_start + kh0 * dH < 0) ++kh0;
                        while (kh1 > kh0 && h_start + (kh1 - 1) * dH >= H_in) --kh1;
                    }
                    for (int64_t w = 0; w < W_out; ++w) {
                        const int64_t w_start = w * sW - pW;
                        scalar_t max_val = std::numeric_limits<scalar_t>::is_iec559
                            ? -std::numeric_limits<scalar_t>::infinity()
                            : std::numeric_limits<scalar_t>::lowest();
                        int64_t max_idx = -1;
                        if (dW == 1) {
                            const int64_t kw0 = w_start < 0 ? -w_start : 0;
                            const int64_t kw1 = w_start + kW > W_in ? W_in - w_start : kW;
                            for (int64_t kh = kh0; kh < kh1; ++kh) {
                                const int64_t row_off = (h_start + kh) * W_in + w_start;
                                const scalar_t* row = plane + row_off;
                                for (int64_t kw = kw0; kw < kw1; ++kw) {
                                    const scalar_t val = row[kw];
                                    if ((val > max_val) || std::isnan(val)) {
                                        max_val = val;
                                        max_idx = row_off + kw;
                                    }
                                }
                            }
                        } else {
                            for (int64_t kh = kh0; kh < kh1; ++kh) {
                                const int64_t row_off = (h_start + kh * dH) * W_in;
                                const scalar_t* row = plane + row_off;
                                for (int64_t kw = 0; kw < kW; ++kw) {
                                    const int64_t wi = w_start + kw * dW;
                                    if (wi >= 0 && wi < W_in) {
                                        const scalar_t val = row[wi];
                                        if ((val > max_val) || std::isnan(val)) {
                                            max_val = val;
                                            max_idx = row_off + wi;
                                        }
                                    }
                                }
                            }
                        }
                        const int64_t o = h * W_out + w;
                        out_base[o] = max_val;
                        idx_base[o] = max_idx;
                    }
                }
            }
        });
    });
    return std::make_tuple(out, indices);
}

Tensor max_pool2d_with_indices_backward_cpu(
    const Tensor& grad_output, const Tensor& input,
    const std::vector<int64_t>& kernel_size, const std::vector<int64_t>& stride,
    const std::vector<int64_t>& padding, const std::vector<int64_t>& dilation,
    bool ceil_mode, const std::optional<Tensor>& indices_opt) {
    (void)kernel_size; (void)stride; (void)padding; (void)dilation; (void)ceil_mode;
    if (!indices_opt.has_value() || !indices_opt->defined())
        TP_THROW(RuntimeError, "max_pool2d_with_indices_backward: indices is required");
    const Tensor& indices = *indices_opt;
    if (input.dim() == 3) {
        // Unbatched (C,H,W): pool as a batch of one, matching the forward.
        return max_pool2d_with_indices_backward_cpu(
                   grad_output.unsqueeze(0), input.unsqueeze(0), kernel_size,
                   stride, padding, dilation, ceil_mode, indices.unsqueeze(0))
            .squeeze(0);
    }
    if (grad_output.dim() != 4 || input.dim() != 4)
        TP_THROW(RuntimeError, "max_pool2d_with_indices_backward: Expected 4D input and grad_output");
    const Tensor& idx_shape_ref = *indices_opt;
    if (idx_shape_ref.dim() != 4 || idx_shape_ref.size(0) != grad_output.size(0) ||
        idx_shape_ref.size(1) != grad_output.size(1) ||
        idx_shape_ref.size(2) != grad_output.size(2) ||
        idx_shape_ref.size(3) != grad_output.size(3)) {
        TP_THROW(RuntimeError, "max_pool2d_with_indices_backward: expected grad_output with shape [",
                 grad_output.size(0), ", ", grad_output.size(1), ", ", grad_output.size(2), ", ",
                 grad_output.size(3), "] to match indices shape [",
                 idx_shape_ref.size(0), ", ", idx_shape_ref.size(1), ", ", idx_shape_ref.size(2),
                 ", ", idx_shape_ref.size(3), "]");
    }
    // Channels-last frame: scatter each grad_output position's channel block
    // straight onto the argmax positions of an NHWC-viewed zero buffer,
    // skipping the NCHW materialization of grad_output the scalar path below
    // pays for.  The saved indices must come from the channels-last forward
    // (channels-last order) so their reads run densely; dense NCHW indices
    // take the scalar path.  Accumulation order per input element matches the
    // scalar frame, so gradients are bit-identical.
    if (grad_output.is_contiguous(MemoryFormat::ChannelsLast) &&
        indices.is_contiguous(MemoryFormat::ChannelsLast) &&
        (input.dtype() == DType::Float32 || input.dtype() == DType::Float64) &&
        grad_output.dtype() == input.dtype()) {
        const std::vector<int64_t> sizes = input.shape();
        Tensor grad_input = Tensor::zeros(sizes, input.dtype(), input.device());
        grad_input = grad_input.as_strided(sizes, get_channels_last_strides(sizes), 0);
        max_pool2d_backward_cl_stub(DeviceType::CPU, grad_output.data_ptr(),
                                    indices.data_ptr<int64_t>(),
                                    grad_input.data_ptr(),
                                    input.size(0), input.size(1),
                                    input.size(2), input.size(3),
                                    grad_output.size(2), grad_output.size(3),
                                    static_cast<int>(input.dtype()));
        return grad_input;
    }
    Tensor grad_input = Tensor::zeros(static_cast<std::vector<int64_t>>(input.shape()), input.dtype(), input.device());
    const Tensor go = grad_output.contiguous();
    const Tensor idx = indices.contiguous();
    TP_DISPATCH_ALL_TYPES(input.dtype(), "max_pool2d_with_indices_backward", [&]() {
        scalar_t* gi = grad_input.data_ptr<scalar_t>();
        const scalar_t* gop = go.data_ptr<scalar_t>();
        const int64_t* idxp = idx.data_ptr<int64_t>();
        const int64_t plane = input.size(2) * input.size(3);
        const int64_t out_plane = go.size(2) * go.size(3);
        const int64_t NC = go.size(0) * go.size(1);
        // Scatter via indices: parallel over (n, c) planes (race free).
        parallel_for(0, NC, 1, [&](int64_t begin, int64_t end) {
            for (int64_t nc = begin; nc < end; ++nc) {
                scalar_t* gi_base = gi + nc * plane;
                const scalar_t* go_base = gop + nc * out_plane;
                const int64_t* idx_base = idxp + nc * out_plane;
                for (int64_t i = 0; i < out_plane; ++i) {
                    const int64_t max_idx = idx_base[i];
                    if (max_idx < 0) continue;
                    gi_base[max_idx] += go_base[i];
                }
            }
        });
    });
    return grad_input;
}

Tensor max_pool3d_cpu(const Tensor& input, const std::vector<int64_t>& kernel_size,
                      const std::vector<int64_t>& stride, const std::vector<int64_t>& padding,
                      const std::vector<int64_t>& dilation, bool ceil_mode);

std::tuple<Tensor, Tensor> max_pool3d_with_indices_cpu(
    const Tensor& input, const std::vector<int64_t>& kernel_size,
    const std::vector<int64_t>& stride, const std::vector<int64_t>& padding,
    const std::vector<int64_t>& dilation, bool ceil_mode);

Tensor max_pool3d_cpu(const Tensor& input, const std::vector<int64_t>& kernel_size,
                      const std::vector<int64_t>& stride, const std::vector<int64_t>& padding,
                      const std::vector<int64_t>& dilation, bool ceil_mode) {
    if (input.requires_grad() && tensorplay::GradMode::is_enabled()) {
        return std::get<0>(tpx::ops::max_pool3d_with_indices(
            input, kernel_size, stride, padding, dilation, ceil_mode));
    }
    if (input.dim() == 4) {
        return max_pool3d_cpu(input.unsqueeze(0), kernel_size, stride, padding,
                              dilation, ceil_mode).squeeze(0);
    }
    if (input.dim() != 5) TP_THROW(RuntimeError, "max_pool3d: Expected 5D input");
    if (input.is_contiguous(MemoryFormat::ChannelsLast3d) &&
        (input.dtype() == DType::Float32 || input.dtype() == DType::Float64)) {
        return std::get<0>(max_pool3d_with_indices_cpu(
            input, kernel_size, stride, padding, dilation, ceil_mode));
    }
    const int64_t N = input.size(0), C = input.size(1);
    const int64_t D_in = input.size(2), H_in = input.size(3), W_in = input.size(4);

    const auto ks = expand_pool_param(kernel_size, "max_pool3d kernel_size", 3, 1);
    const auto st = expand_pool_param(stride.empty() ? ks : stride, "max_pool3d stride", 3, ks[0]);
    const auto pd = expand_pool_param(padding, "max_pool3d padding", 3, 0);
    const auto dl = expand_pool_param(dilation, "max_pool3d dilation", 3, 1);
    const int64_t kD = ks[0], kH = ks[1], kW = ks[2];
    const int64_t sD = st[0], sH = st[1], sW = st[2];
    const int64_t pD = pd[0], pH = pd[1], pW = pd[2];
    const int64_t dD = dl[0], dH = dl[1], dW = dl[2];

    const int64_t D_out = pooling_output_shape_aten(D_in, kD, pD, sD, dD, ceil_mode);
    const int64_t H_out = pooling_output_shape_aten(H_in, kH, pH, sH, dH, ceil_mode);
    const int64_t W_out = pooling_output_shape_aten(W_in, kW, pW, sW, dW, ceil_mode);
    if (D_out <= 0 || H_out <= 0 || W_out <= 0)
        TP_THROW(RuntimeError, "max_pool3d: Calculated output size is too small");

    const Tensor input_c = input.is_contiguous() ? input : input.contiguous();
    Tensor out = Tensor::empty({N, C, D_out, H_out, W_out}, input.dtype(), input.device());
    const int64_t planes = N * C;
    const int64_t in_vol = D_in * H_in * W_in;

    if (input.dtype() == DType::Float32 &&
        kD == 2 && kH == 2 && kW == 2 &&
        sD == 2 && sH == 2 && sW == 2 &&
        pD == 0 && pH == 0 && pW == 0 &&
        dD == 1 && dH == 1 && dW == 1 &&
        2 * D_out <= D_in && 2 * H_out <= H_in && 2 * W_out <= W_in) {
        const float* in_ptr = input_c.data_ptr<float>();
        float* out_ptr = out.data_ptr<float>();
        const int64_t plane_grain = std::max<int64_t>(1, 32768 / std::max<int64_t>(in_vol, 1));
        auto run_planes = [&](int64_t b, int64_t e) {
#if defined(__x86_64__) && (defined(__GNUC__) || defined(__clang__))
            if (pool_has_avx512()) {
                max_pool3d_f32_k2s2_avx512(in_ptr, out_ptr, b, e, D_in, H_in, W_in, D_out, H_out, W_out);
                return;
            }
            if (pool_has_avx2()) {
                max_pool3d_f32_k2s2_avx2(in_ptr, out_ptr, b, e, D_in, H_in, W_in, D_out, H_out, W_out);
                return;
            }
#elif defined(__aarch64__)
            max_pool3d_f32_k2s2_neon(in_ptr, out_ptr, b, e, D_in, H_in, W_in, D_out, H_out, W_out);
            return;
#endif
            const int64_t in_slice = H_in * W_in;
            const int64_t out_vol = D_out * H_out * W_out;
            for (int64_t nc = b; nc < e; ++nc) {
                const float* vin = in_ptr + nc * in_vol;
                float* vout = out_ptr + nc * out_vol;
                for (int64_t d = 0; d < D_out; ++d) {
                    const float* s0 = vin + (2 * d) * in_slice;
                    const float* s1 = s0 + in_slice;
                    for (int64_t h = 0; h < H_out; ++h) {
                        const float* r00 = s0 + (2 * h) * W_in;
                        const float* r01 = r00 + W_in;
                        const float* r10 = s1 + (2 * h) * W_in;
                        const float* r11 = r10 + W_in;
                        float* dst = vout + (d * H_out + h) * W_out;
                        for (int64_t w = 0; w < W_out; ++w) {
                            float best = r00[2 * w];
                            const float vals[7] = {
                                r00[2 * w + 1], r01[2 * w], r01[2 * w + 1],
                                r10[2 * w], r10[2 * w + 1], r11[2 * w], r11[2 * w + 1]
                            };
                            for (int k = 0; k < 7; ++k) if ((vals[k] > best) || std::isnan(vals[k])) best = vals[k];
                            dst[w] = best;
                        }
                    }
                }
            }
        };
        if (planes * in_vol <= 32768) {
            run_planes(0, planes);
        } else {
            parallel_for(0, planes, plane_grain, run_planes);
        }
        return out;
    }

    TP_DISPATCH_ALL_TYPES(input.dtype(), "max_pool3d", [&]() {
        scalar_t* out_ptr = out.data_ptr<scalar_t>();
        const scalar_t* in_ptr = input_c.data_ptr<scalar_t>();
        const int64_t out_vol = D_out * H_out * W_out;
        const int64_t work_per_plane = std::max<int64_t>(1, out_vol * kD * kH * kW);
        const int64_t plane_grain = std::max<int64_t>(1, 32768 / work_per_plane);
        const scalar_t init_lo = std::numeric_limits<scalar_t>::is_iec559
            ? -std::numeric_limits<scalar_t>::infinity()
            : std::numeric_limits<scalar_t>::lowest();
        // Hoist interior W bounds where all kw taps are in [0, W_in).
        const int64_t ow_in0 = dW == 1 ? std::min<int64_t>(W_out, std::max<int64_t>(0, (pW + sW - 1) / sW)) : W_out;
        int64_t ow_in1 = ow_in0;
        if (dW == 1) {
            const int64_t max_w_start = W_in - kW + pW;
            if (max_w_start >= 0) ow_in1 = std::min<int64_t>(W_out, max_w_start / sW + 1);
            if (ow_in1 < ow_in0) ow_in1 = ow_in0;
        }
        auto run_planes = [&](int64_t b, int64_t e) {
            for (int64_t nc = b; nc < e; ++nc) {
                const scalar_t* vol = in_ptr + nc * in_vol;
                scalar_t* vout = out_ptr + nc * out_vol;
                for (int64_t d = 0; d < D_out; ++d) {
                    const int64_t d_start = d * sD - pD;
                    int64_t kd0 = 0, kd1 = kD;
                    if (dD == 1) {
                        if (d_start < 0) kd0 = -d_start;
                        if (d_start + kD > D_in) kd1 = D_in - d_start;
                    } else {
                        while (kd0 < kD && d_start + kd0 * dD < 0) ++kd0;
                        while (kd1 > kd0 && d_start + (kd1 - 1) * dD >= D_in) --kd1;
                    }
                    for (int64_t h = 0; h < H_out; ++h) {
                        const int64_t h_start = h * sH - pH;
                        int64_t kh0 = 0, kh1 = kH;
                        if (dH == 1) {
                            if (h_start < 0) kh0 = -h_start;
                            if (h_start + kH > H_in) kh1 = H_in - h_start;
                        } else {
                            while (kh0 < kH && h_start + kh0 * dH < 0) ++kh0;
                            while (kh1 > kh0 && h_start + (kh1 - 1) * dH >= H_in) --kh1;
                        }
                        scalar_t* dst = vout + (d * H_out + h) * W_out;
                        auto eval_w_border = [&](int64_t w) {
                            const int64_t w_start = w * sW - pW;
                            scalar_t max_val = init_lo;
                            for (int64_t kd = kd0; kd < kd1; ++kd) {
                                const scalar_t* slice = vol + (d_start + kd * dD) * H_in * W_in;
                                for (int64_t kh = kh0; kh < kh1; ++kh) {
                                    const scalar_t* row = slice + (h_start + kh * dH) * W_in;
                                    for (int64_t kw = 0; kw < kW; ++kw) {
                                        const int64_t wi = w_start + kw * dW;
                                        if (wi >= 0 && wi < W_in) {
                                            const scalar_t val = row[wi];
                                            if ((val > max_val) || std::isnan(val)) max_val = val;
                                        }
                                    }
                                }
                            }
                            dst[w] = max_val;
                        };
                        for (int64_t w = 0; w < ow_in0; ++w) eval_w_border(w);
                        for (int64_t w = ow_in0; w < ow_in1; ++w) {
                            const int64_t w_start = w * sW - pW;
                            scalar_t max_val = init_lo;
                            for (int64_t kd = kd0; kd < kd1; ++kd) {
                                const scalar_t* slice = vol + (d_start + kd * dD) * H_in * W_in;
                                for (int64_t kh = kh0; kh < kh1; ++kh) {
                                    const scalar_t* row = slice + (h_start + kh * dH) * W_in + w_start;
                                    for (int64_t kw = 0; kw < kW; ++kw) {
                                        const scalar_t val = row[kw];
                                        if ((val > max_val) || std::isnan(val)) max_val = val;
                                    }
                                }
                            }
                            dst[w] = max_val;
                        }
                        for (int64_t w = ow_in1; w < W_out; ++w) eval_w_border(w);
                    }
                }
            }
        };
        if (planes * work_per_plane <= 32768) {
            run_planes(0, planes);
        } else {
            parallel_for(0, planes, plane_grain, run_planes);
        }
    });
    return out;
}

std::tuple<Tensor, Tensor> max_pool3d_with_indices_cpu(
    const Tensor& input, const std::vector<int64_t>& kernel_size,
    const std::vector<int64_t>& stride, const std::vector<int64_t>& padding,
    const std::vector<int64_t>& dilation, bool ceil_mode) {
    if (input.dim() == 4) {
        auto r = max_pool3d_with_indices_cpu(input.unsqueeze(0), kernel_size,
                                             stride, padding, dilation, ceil_mode);
        return std::make_tuple(std::get<0>(r).squeeze(0), std::get<1>(r).squeeze(0));
    }
    if (input.dim() != 5) TP_THROW(RuntimeError, "max_pool3d_with_indices: Expected 5D input");
    const int64_t N = input.size(0), C = input.size(1);
    const int64_t D_in = input.size(2), H_in = input.size(3), W_in = input.size(4);

    const auto ks = expand_pool_param(kernel_size, "max_pool3d kernel_size", 3, 1);
    const auto st = expand_pool_param(stride.empty() ? ks : stride, "max_pool3d stride", 3, ks[0]);
    const auto pd = expand_pool_param(padding, "max_pool3d padding", 3, 0);
    const auto dl = expand_pool_param(dilation, "max_pool3d dilation", 3, 1);
    const int64_t kD = ks[0], kH = ks[1], kW = ks[2];
    const int64_t sD = st[0], sH = st[1], sW = st[2];
    const int64_t pD = pd[0], pH = pd[1], pW = pd[2];
    const int64_t dD = dl[0], dH = dl[1], dW = dl[2];

    const int64_t D_out = pooling_output_shape_aten(D_in, kD, pD, sD, dD, ceil_mode);
    const int64_t H_out = pooling_output_shape_aten(H_in, kH, pH, sH, dH, ceil_mode);
    const int64_t W_out = pooling_output_shape_aten(W_in, kW, pW, sW, dW, ceil_mode);
    if (D_out <= 0 || H_out <= 0 || W_out <= 0)
        TP_THROW(RuntimeError, "max_pool3d: Calculated output size is too small");

    // Channels-last-3d frame pools the NDHWC buffer in place; the channel
    // span is the tier-compiled vectorized dimension (cpu/PoolingKernels.h).
    // Values come back channels-last-3d; indices carry the same winners as
    // the scalar frame but in channels-last-3d order (dense per output
    // position), which is what keeps the scan's index traffic dense.  The
    // vectorized index lanes are same-width integers, so a float input whose
    // (D, H, W) volume overflows int32 stays on the scalar path.
    if (input.is_contiguous(MemoryFormat::ChannelsLast3d) &&
        (input.dtype() == DType::Float32 || input.dtype() == DType::Float64) &&
        (input.dtype() != DType::Float32 ||
         D_in * H_in * W_in <= int64_t(std::numeric_limits<int32_t>::max()))) {
        const std::vector<int64_t> out_sizes = {N, C, D_out, H_out, W_out};
        Tensor out = Tensor::empty(out_sizes, input.dtype(), input.device());
        out = out.as_strided(out_sizes, get_channels_last_strides(out_sizes), 0);
        Tensor indices = Tensor::empty(out_sizes, DType::Int64, input.device());
        indices = indices.as_strided(out_sizes, get_channels_last_strides(out_sizes), 0);
        max_pool3d_cl_stub(DeviceType::CPU, input.data_ptr(), out.data_ptr(),
                           indices.data_ptr<int64_t>(),
                           N, C, D_in, H_in, W_in, D_out, H_out, W_out,
                           kD, kH, kW, sD, sH, sW, pD, pH, pW, dD, dH, dW,
                           static_cast<int>(input.dtype()));
        return std::make_tuple(out, indices);
    }

    // The NCDHW scalar frame pools a contiguous buffer; the copy is paid
    // only on this fallback path, never by the channels-last-3d frame above.
    const Tensor input_c = input.contiguous();
    Tensor out = Tensor::empty({N, C, D_out, H_out, W_out}, input.dtype(), input.device());
    Tensor indices = Tensor::empty({N, C, D_out, H_out, W_out}, DType::Int64, input.device());

    TP_DISPATCH_ALL_TYPES(input.dtype(), "max_pool3d_with_indices", [&]() {
        scalar_t* out_ptr = out.data_ptr<scalar_t>();
        int64_t* idx_ptr = indices.data_ptr<int64_t>();
        const scalar_t* in_ptr = input_c.data_ptr<scalar_t>();
        const int64_t in_plane = D_in * H_in * W_in;
        const int64_t out_plane = D_out * H_out * W_out;
        parallel_for(0, N * C * D_out, 1, [&](int64_t begin, int64_t end) {
            for (int64_t idx0 = begin; idx0 < end; ++idx0) {
                const int64_t d = idx0 % D_out;
                const int64_t nc = idx0 / D_out;
                const scalar_t* vol = in_ptr + nc * in_plane;
                scalar_t* out_base = out_ptr + nc * out_plane;
                int64_t* idx_base = idx_ptr + nc * out_plane;
                {
                    const int64_t d_start = d * sD - pD;
                    int64_t kd0 = 0, kd1 = kD;
                    if (dD == 1) {
                        if (d_start < 0) kd0 = -d_start;
                        if (d_start + kD > D_in) kd1 = D_in - d_start;
                    } else {
                        while (kd0 < kD && d_start + kd0 * dD < 0) ++kd0;
                        while (kd1 > kd0 && d_start + (kd1 - 1) * dD >= D_in) --kd1;
                    }
                    for (int64_t h = 0; h < H_out; ++h) {
                        const int64_t h_start = h * sH - pH;
                        int64_t kh0 = 0, kh1 = kH;
                        if (dH == 1) {
                            if (h_start < 0) kh0 = -h_start;
                            if (h_start + kH > H_in) kh1 = H_in - h_start;
                        } else {
                            while (kh0 < kH && h_start + kh0 * dH < 0) ++kh0;
                            while (kh1 > kh0 && h_start + (kh1 - 1) * dH >= H_in) --kh1;
                        }
                        for (int64_t w = 0; w < W_out; ++w) {
                            const int64_t w_start = w * sW - pW;
                            scalar_t max_val = std::numeric_limits<scalar_t>::is_iec559
                                ? -std::numeric_limits<scalar_t>::infinity()
                                : std::numeric_limits<scalar_t>::lowest();
                            int64_t max_idx = -1;
                            const bool unit_w = (dW == 1);
                            const int64_t kw0 = unit_w && w_start < 0 ? -w_start : 0;
                            const int64_t kw1 = unit_w && w_start + kW > W_in ? W_in - w_start : kW;
                            for (int64_t kd = kd0; kd < kd1; ++kd) {
                                const int64_t di = d_start + kd * dD;
                                const int64_t slice_off = di * H_in * W_in;
                                const scalar_t* slice = vol + slice_off;
                                for (int64_t kh = kh0; kh < kh1; ++kh) {
                                    const int64_t row_off = (h_start + kh * dH) * W_in;
                                    const scalar_t* row = slice + row_off;
                                    if (unit_w) {
                                        for (int64_t kw = kw0; kw < kw1; ++kw) {
                                            const scalar_t val = row[w_start + kw];
                                            if ((val > max_val) || std::isnan(val)) {
                                                max_val = val;
                                                max_idx = slice_off + row_off + w_start + kw;
                                            }
                                        }
                                    } else {
                                        for (int64_t kw = 0; kw < kW; ++kw) {
                                            const int64_t wi = w_start + kw * dW;
                                            if (wi >= 0 && wi < W_in) {
                                                const scalar_t val = row[wi];
                                                if ((val > max_val) || std::isnan(val)) {
                                                    max_val = val;
                                                    max_idx = slice_off + row_off + wi;
                                                }
                                            }
                                        }
                                    }
                                }
                            }
                            const int64_t o = (d * H_out + h) * W_out + w;
                            out_base[o] = max_val;
                            idx_base[o] = max_idx;
                        }
                    }
                }
            }
        });
    });
    return std::make_tuple(out, indices);
}

Tensor max_pool3d_backward_cpu(const Tensor& grad_output, const Tensor& input,
                               const std::vector<int64_t>& kernel_size,
                               const std::vector<int64_t>& stride,
                               const std::vector<int64_t>& padding,
                               const std::vector<int64_t>& dilation, bool ceil_mode) {
    // scatter the gradient onto each window's argmax (first-max wins ties).
    if (grad_output.dim() == 4 && input.dim() == 4) {
        return max_pool3d_backward_cpu(grad_output.unsqueeze(0), input.unsqueeze(0),
                                       kernel_size, stride, padding, dilation,
                                       ceil_mode).squeeze(0);
    }
    if (grad_output.dim() != 5 || input.dim() != 5)
        TP_THROW(RuntimeError, "max_pool3d_backward: Expected 5D input and grad_output");
    const Tensor input_c = input.contiguous();
    const Tensor go = grad_output.contiguous();
    const int64_t N = input_c.size(0), C = input_c.size(1);
    const int64_t D_in = input_c.size(2), H_in = input_c.size(3), W_in = input_c.size(4);
    const int64_t D_out = go.size(2), H_out = go.size(3), W_out = go.size(4);

    const auto ks = expand_pool_param(kernel_size, "max_pool3d_backward kernel_size", 3, 1);
    const auto st = expand_pool_param(stride.empty() ? ks : stride, "max_pool3d_backward stride", 3, ks[0]);
    const auto pd = expand_pool_param(padding, "max_pool3d_backward padding", 3, 0);
    const auto dl = expand_pool_param(dilation, "max_pool3d_backward dilation", 3, 1);
    const int64_t kD = ks[0], kH = ks[1], kW = ks[2];
    const int64_t sD = st[0], sH = st[1], sW = st[2];
    const int64_t pD = pd[0], pH = pd[1], pW = pd[2];
    const int64_t dD = dl[0], dH = dl[1], dW = dl[2];

    Tensor grad_input = Tensor::zeros(static_cast<std::vector<int64_t>>(input.shape()), input.dtype(), input.device());
    TP_DISPATCH_ALL_TYPES(input.dtype(), "max_pool3d_backward", [&]() {
        scalar_t* gi = grad_input.data_ptr<scalar_t>();
        const scalar_t* gop = go.data_ptr<scalar_t>();
        const scalar_t* in_ptr = input_c.data_ptr<scalar_t>();
        const int64_t in_plane = D_in * H_in * W_in;
        const int64_t out_plane = D_out * H_out * W_out;
        // Scatter: parallel over (n, c) planes (race free).
        parallel_for(0, N * C, 1, [&](int64_t begin, int64_t end) {
            for (int64_t nc = begin; nc < end; ++nc) {
                const scalar_t* vol = in_ptr + nc * in_plane;
                scalar_t* gvol = gi + nc * in_plane;
                const scalar_t* go_base = gop + nc * out_plane;
                for (int64_t d = 0; d < D_out; ++d) {
                    const int64_t d_start = d * sD - pD;
                    int64_t kd0 = 0, kd1 = kD;
                    if (dD == 1) {
                        if (d_start < 0) kd0 = -d_start;
                        if (d_start + kD > D_in) kd1 = D_in - d_start;
                    } else {
                        while (kd0 < kD && d_start + kd0 * dD < 0) ++kd0;
                        while (kd1 > kd0 && d_start + (kd1 - 1) * dD >= D_in) --kd1;
                    }
                    for (int64_t h = 0; h < H_out; ++h) {
                        const int64_t h_start = h * sH - pH;
                        int64_t kh0 = 0, kh1 = kH;
                        if (dH == 1) {
                            if (h_start < 0) kh0 = -h_start;
                            if (h_start + kH > H_in) kh1 = H_in - h_start;
                        } else {
                            while (kh0 < kH && h_start + kh0 * dH < 0) ++kh0;
                            while (kh1 > kh0 && h_start + (kh1 - 1) * dH >= H_in) --kh1;
                        }
                        for (int64_t w = 0; w < W_out; ++w) {
                            const int64_t w_start = w * sW - pW;
                            scalar_t max_val = std::numeric_limits<scalar_t>::is_iec559
                                ? -std::numeric_limits<scalar_t>::infinity()
                                : std::numeric_limits<scalar_t>::lowest();
                            int64_t max_idx = -1;
                            const bool unit_w = (dW == 1);
                            const int64_t kw0 = unit_w && w_start < 0 ? -w_start : 0;
                            const int64_t kw1 = unit_w && w_start + kW > W_in ? W_in - w_start : kW;
                            for (int64_t kd = kd0; kd < kd1; ++kd) {
                                const int64_t di = d_start + kd * dD;
                                const int64_t slice_off = di * H_in * W_in;
                                const scalar_t* slice = vol + slice_off;
                                for (int64_t kh = kh0; kh < kh1; ++kh) {
                                    const int64_t row_off = (h_start + kh * dH) * W_in;
                                    const scalar_t* row = slice + row_off;
                                    if (unit_w) {
                                        for (int64_t kw = kw0; kw < kw1; ++kw) {
                                            const scalar_t val = row[w_start + kw];
                                            if ((val > max_val) || std::isnan(val)) {
                                                max_val = val;
                                                max_idx = slice_off + row_off + w_start + kw;
                                            }
                                        }
                                    } else {
                                        for (int64_t kw = 0; kw < kW; ++kw) {
                                            const int64_t wi = w_start + kw * dW;
                                            if (wi >= 0 && wi < W_in) {
                                                const scalar_t val = row[wi];
                                                if ((val > max_val) || std::isnan(val)) {
                                                    max_val = val;
                                                    max_idx = slice_off + row_off + wi;
                                                }
                                            }
                                        }
                                    }
                                }
                            }
                            if (max_idx != -1)
                                gvol[max_idx] += go_base[(d * H_out + h) * W_out + w];
                        }
                    }
                }
            }
        });
    });
    return grad_input;
}

Tensor max_pool3d_with_indices_backward_cpu(
    const Tensor& grad_output, const Tensor& input,
    const std::vector<int64_t>& kernel_size, const std::vector<int64_t>& stride,
    const std::vector<int64_t>& padding, const std::vector<int64_t>& dilation,
    bool ceil_mode, const std::optional<Tensor>& indices_opt) {
    (void)kernel_size; (void)stride; (void)padding; (void)dilation; (void)ceil_mode;
    if (!indices_opt.has_value() || !indices_opt->defined())
        TP_THROW(RuntimeError, "max_pool3d_with_indices_backward: indices is required");
    const Tensor& indices = *indices_opt;
    if (input.dim() == 4) {
        // Unbatched (C,D,H,W): pool as a batch of one, matching the forward.
        return max_pool3d_with_indices_backward_cpu(
                   grad_output.unsqueeze(0), input.unsqueeze(0), kernel_size,
                   stride, padding, dilation, ceil_mode, indices.unsqueeze(0))
            .squeeze(0);
    }
    if (grad_output.dim() != 5 || input.dim() != 5)
        TP_THROW(RuntimeError, "max_pool3d_with_indices_backward: Expected 5D input and grad_output");
    // Channels-last-3d frame: scatter each grad_output position's channel
    // block straight onto the argmax positions of an NDHWC-viewed zero
    // buffer, skipping the NCDW materialization of grad_output the scalar
    // path below pays for.  The saved indices must come from the
    // channels-last-3d forward (channels-last-3d order) so their reads run
    // densely; dense NCDHW indices take the scalar path.  Accumulation
    // order per input element matches the scalar frame, so gradients are
    // bit-identical.
    if (grad_output.is_contiguous(MemoryFormat::ChannelsLast3d) &&
        indices.is_contiguous(MemoryFormat::ChannelsLast3d) &&
        (input.dtype() == DType::Float32 || input.dtype() == DType::Float64) &&
        grad_output.dtype() == input.dtype()) {
        const std::vector<int64_t> sizes = input.shape();
        Tensor grad_input = Tensor::zeros(sizes, input.dtype(), input.device());
        grad_input = grad_input.as_strided(sizes, get_channels_last_strides(sizes), 0);
        max_pool3d_backward_cl_stub(DeviceType::CPU, grad_output.data_ptr(),
                                    indices.data_ptr<int64_t>(), grad_input.data_ptr(),
                                    input.size(0), input.size(1),
                                    input.size(2), input.size(3), input.size(4),
                                    grad_output.size(2), grad_output.size(3), grad_output.size(4),
                                    static_cast<int>(input.dtype()));
        return grad_input;
    }
    Tensor grad_input = Tensor::zeros(static_cast<std::vector<int64_t>>(input.shape()), input.dtype(), input.device());
    const Tensor go = grad_output.contiguous();
    const Tensor idx = indices.contiguous();
    TP_DISPATCH_ALL_TYPES(input.dtype(), "max_pool3d_with_indices_backward", [&]() {
        scalar_t* gi = grad_input.data_ptr<scalar_t>();
        const scalar_t* gop = go.data_ptr<scalar_t>();
        const int64_t* idxp = idx.data_ptr<int64_t>();
        const int64_t in_plane = input.size(2) * input.size(3) * input.size(4);
        const int64_t out_spatial = go.size(2) * go.size(3) * go.size(4);
        const int64_t NC = go.size(0) * go.size(1);
        // Scatter via indices: parallel over (n, c) planes (race free).
        parallel_for(0, NC, 1, [&](int64_t begin, int64_t end) {
            for (int64_t nc = begin; nc < end; ++nc) {
                scalar_t* gi_base = gi + nc * in_plane;
                const scalar_t* go_base = gop + nc * out_spatial;
                const int64_t* idx_base = idxp + nc * out_spatial;
                for (int64_t i = 0; i < out_spatial; ++i) {
                    const int64_t max_idx = idx_base[i];
                    if (max_idx < 0) continue;
                    gi_base[max_idx] += go_base[i];
                }
            }
        });
    });
    return grad_input;
}

// Indices are linear offsets into the (D, H, W) volume.
Tensor adaptive_max_pool3d_impl(const Tensor& input,
                                const std::vector<int64_t>& output_size,
                                Tensor* indices_out) {
    if (input.dim() == 4) {
        Tensor indices;
        Tensor out = adaptive_max_pool3d_impl(
            input.unsqueeze(0), output_size, indices_out ? &indices : nullptr);
        if (indices_out) *indices_out = indices.squeeze(0);
        return out.squeeze(0);
    }
    if (input.dim() != 5) TP_THROW(RuntimeError, "adaptive_max_pool3d: Expected 5D input");
    if (output_size.size() != 3)
        TP_THROW(RuntimeError,
                 "adaptive_max_pool3d(): internal error: output_size.size() "
                 "must be 3");
    const int64_t N = input.size(0), C = input.size(1);
    const int64_t D = input.size(2), H = input.size(3), W = input.size(4);
    const int64_t oD = output_size[0], oH = output_size[1], oW = output_size[2];
    if (oD <= 0 || oH <= 0 || oW <= 0)
        TP_THROW(RuntimeError, "adaptive_max_pool3d: Invalid output size");
    // Channels-last-3d frame pools the NDHWC buffer in place; the channel
    // span is the tier-compiled vectorized dimension (cpu/PoolingKernels.h).
    if (input.is_contiguous(MemoryFormat::ChannelsLast3d) &&
        (input.dtype() == DType::Float32 || input.dtype() == DType::Float64)) {
        const std::vector<int64_t> out_sizes = {N, C, oD, oH, oW};
        Tensor out = Tensor::empty(out_sizes, input.dtype(), input.device());
        out = out.as_strided(out_sizes, get_channels_last_strides(out_sizes), 0);
        Tensor indices;
        int64_t* idxp = nullptr;
        if (indices_out) {
            indices = Tensor::empty(out_sizes, DType::Int64, input.device());
            indices = indices.as_strided(out_sizes, get_channels_last_strides(out_sizes), 0);
            idxp = indices.data_ptr<int64_t>();
        }
        adaptive_max_pool3d_cl_stub(DeviceType::CPU, input.data_ptr(),
                                    out.data_ptr(), idxp,
                                    N, C, D, H, W, oD, oH, oW,
                                    static_cast<int>(input.dtype()));
        if (indices_out) *indices_out = indices;
        return out;
    }
    const Tensor input_c = input.contiguous();
    Tensor out = Tensor::empty({N, C, oD, oH, oW}, input.dtype(), input.device());
    Tensor indices;
    if (indices_out) {
        indices = Tensor::empty({N, C, oD, oH, oW}, DType::Int64, input.device());
        *indices_out = indices;
    }
    TP_DISPATCH_ALL_TYPES(input.dtype(), "adaptive_max_pool3d", [&]() {
        scalar_t* op = out.data_ptr<scalar_t>();
        int64_t* idxp = indices_out ? indices.data_ptr<int64_t>() : nullptr;
        const scalar_t* ip = input_c.data_ptr<scalar_t>();
        const int64_t in_plane = D * H * W;
        const int64_t out_plane = oD * oH * oW;
        parallel_for(0, N * C, 1, [&](int64_t begin, int64_t end) {
            for (int64_t nc = begin; nc < end; ++nc) {
                const scalar_t* vol = ip + nc * in_plane;
                scalar_t* out_base = op + nc * out_plane;
                for (int64_t d = 0; d < oD; ++d) {
                    const int64_t ds = d * D / oD;
                    const int64_t de = 1 + (((d + 1) * D) - 1) / oD;
                    for (int64_t h = 0; h < oH; ++h) {
                        const int64_t hs = h * H / oH;
                        const int64_t he = 1 + (((h + 1) * H) - 1) / oH;
                        for (int64_t w = 0; w < oW; ++w) {
                            const int64_t ws = w * W / oW;
                            const int64_t we = 1 + (((w + 1) * W) - 1) / oW;
                            scalar_t max_val = std::numeric_limits<scalar_t>::is_iec559
                                ? -std::numeric_limits<scalar_t>::infinity()
                                : std::numeric_limits<scalar_t>::lowest();
                            int64_t max_idx = -1;
                            for (int64_t z = ds; z < de; ++z)
                            for (int64_t y = hs; y < he; ++y) {
                                const int64_t row_off = (z * H + y) * W;
                                const scalar_t* row = vol + row_off;
                                for (int64_t x = ws; x < we; ++x) {
                                    const scalar_t val = row[x];
                                    if ((val > max_val) || std::isnan(val)) {
                                        max_val = val;
                                        if (indices_out) max_idx = row_off + x;
                                    }
                                }
                            }
                            const int64_t out_idx = (d * oH + h) * oW + w;
                            out_base[out_idx] = max_val;
                            if (indices_out) idxp[nc * out_plane + out_idx] = max_idx;
                        }
                    }
                }
            }
        });
    });
    return out;
}

std::tuple<Tensor, Tensor> adaptive_max_pool3d_with_indices_cpu(
        const Tensor& input, const std::vector<int64_t>& output_size) {
    Tensor indices;
    Tensor out = adaptive_max_pool3d_impl(input, output_size, &indices);
    return {out, indices};
}

std::tuple<Tensor, Tensor> adaptive_max_pool3d_cpu(const Tensor& input,
                                                   const std::vector<int64_t>& output_size) {
    return adaptive_max_pool3d_with_indices_cpu(input, output_size);
}

std::tuple<Tensor, Tensor> adaptive_max_pool3d_out_cpu(
        const Tensor& input, const std::vector<int64_t>& output_size,
        Tensor& out, Tensor& indices) {
    auto values = adaptive_max_pool3d_with_indices_cpu(input, output_size);
    write_pooling_out("adaptive_max_pool3d", std::get<0>(values), out);
    write_pooling_out("adaptive_max_pool3d", std::get<1>(values), indices);
    return {out, indices};
}

// The scatter is driven by the indices the forward saved: one linear offset
// into each (D, H, W) volume per output element.
Tensor adaptive_max_pool3d_backward_cpu(const Tensor& grad_output, const Tensor& input,
                                        const Tensor& indices) {
    if (grad_output.dim() == 4 && input.dim() == 4)
        return adaptive_max_pool3d_backward_cpu(grad_output.unsqueeze(0), input.unsqueeze(0),
                                                indices.unsqueeze(0)).squeeze(0);
    if (grad_output.dim() != 5 || input.dim() != 5)
        TP_THROW(RuntimeError, "adaptive_max_pool3d_backward: Expected 5D input and grad_output");
    Tensor grad_input = Tensor::zeros(static_cast<std::vector<int64_t>>(input.shape()),
                                      input.dtype(), input.device());
    if (grad_input.numel() == 0) return grad_input;
    const Tensor go = grad_output.contiguous();
    const Tensor idx = indices.contiguous();
    TP_DISPATCH_ALL_TYPES(input.dtype(), "adaptive_max_pool3d_backward", [&]() {
        scalar_t* gi = grad_input.data_ptr<scalar_t>();
        const scalar_t* gop = go.data_ptr<scalar_t>();
        const int64_t* idxp = idx.data_ptr<int64_t>();
        const int64_t plane = input.size(2) * input.size(3) * input.size(4);
        const int64_t out_plane = go.size(2) * go.size(3) * go.size(4);
        const int64_t NC = go.size(0) * go.size(1);
        // Parallel over (n, c) volumes: one thread owns every output element of
        // a volume, so no two threads accumulate into the same plane.
        parallel_for(0, NC, 1, [&](int64_t begin, int64_t end) {
            for (int64_t nc = begin; nc < end; ++nc) {
                scalar_t* gi_base = gi + nc * plane;
                const scalar_t* go_base = gop + nc * out_plane;
                const int64_t* idx_base = idxp + nc * out_plane;
                for (int64_t i = 0; i < out_plane; ++i) {
                    const int64_t max_idx = idx_base[i];
                    if (max_idx < 0) continue;
                    gi_base[max_idx] += go_base[i];
                }
            }
        });
    });
    return grad_input;
}

DEFINE_DISPATCH(avg_pool2d_cl_stub);
DEFINE_DISPATCH(avg_pool2d_backward_cl_stub);
DEFINE_DISPATCH(avg_pool3d_cl_stub);
DEFINE_DISPATCH(avg_pool3d_backward_cl_stub);
DEFINE_DISPATCH(max_pool2d_cl_stub);
DEFINE_DISPATCH(max_pool2d_backward_cl_stub);
DEFINE_DISPATCH(max_pool3d_cl_stub);
DEFINE_DISPATCH(max_pool3d_backward_cl_stub);
DEFINE_DISPATCH(adaptive_avg_pool2d_cl_stub);
DEFINE_DISPATCH(adaptive_avg_pool2d_backward_cl_stub);
DEFINE_DISPATCH(adaptive_avg_pool3d_cl_stub);
DEFINE_DISPATCH(adaptive_avg_pool3d_backward_cl_stub);
DEFINE_DISPATCH(adaptive_max_pool2d_cl_stub);
DEFINE_DISPATCH(adaptive_max_pool2d_backward_cl_stub);
DEFINE_DISPATCH(adaptive_max_pool3d_cl_stub);

TENSORPLAY_LIBRARY_IMPL(CPU, PoolingKernels) {
    m.impl("avg_pool2d", avg_pool2d_cpu);
    m.impl("adaptive_avg_pool2d", adaptive_avg_pool2d_cpu);
    m.impl("max_pool2d_backward", max_pool2d_backward_cpu);
    m.impl("avg_pool2d_backward", avg_pool2d_backward_cpu);
    m.impl("avg_pool3d", avg_pool3d_cpu);
    m.impl("avg_pool3d_backward", avg_pool3d_backward_cpu);
    m.impl("adaptive_avg_pool3d", adaptive_avg_pool3d_cpu);
    m.impl("adaptive_avg_pool3d_backward", adaptive_avg_pool3d_backward_cpu);
    m.impl("adaptive_avg_pool2d_backward", adaptive_avg_pool2d_backward_cpu);
    m.impl("_adaptive_avg_pool2d", adaptive_avg_pool2d_cpu);
    m.impl("_adaptive_avg_pool2d_backward", adaptive_avg_pool2d_backward_cpu);
    m.impl("_adaptive_avg_pool3d", adaptive_avg_pool3d_cpu);
    m.impl("_adaptive_avg_pool3d_backward", adaptive_avg_pool3d_backward_cpu);
    m.impl("adaptive_max_pool2d_backward", adaptive_max_pool2d_backward_cpu);
    m.impl("adaptive_max_pool2d_with_indices", adaptive_max_pool2d_with_indices_cpu);
    m.impl("adaptive_max_pool2d_with_indices_backward", adaptive_max_pool2d_with_indices_backward_cpu);
    m.impl("adaptive_max_pool2d.out", adaptive_max_pool2d_out_cpu);
    m.impl("max_pool2d_with_indices", max_pool2d_with_indices_cpu);
    m.impl("max_pool2d_with_indices_backward", max_pool2d_with_indices_backward_cpu);
    m.impl("max_pool3d_backward", max_pool3d_backward_cpu);
    m.impl("max_pool3d_with_indices", max_pool3d_with_indices_cpu);
    m.impl("max_pool3d_with_indices_backward", max_pool3d_with_indices_backward_cpu);
    m.impl("adaptive_max_pool3d", adaptive_max_pool3d_cpu);
    m.impl("adaptive_max_pool3d_backward", adaptive_max_pool3d_backward_cpu);
    m.impl("adaptive_max_pool3d.out", adaptive_max_pool3d_out_cpu);
}

} // namespace cpu
} // namespace tensorplay

// CompositeImplicitAutograd over their *_with_indices variants: routing the
// forward through with_indices lets autograd save the indices and scatter in
// max_poolNd backward is the indices scatter, not a re-scan).
namespace tensorplay {
namespace cpu {

Tensor max_pool2d_composite(const Tensor& input, const std::vector<int64_t>& kernel_size,
                            const std::vector<int64_t>& stride, const std::vector<int64_t>& padding,
                            const std::vector<int64_t>& dilation, bool ceil_mode) {
    if (input.defined() &&
        input.device().type() == DeviceType::CPU &&
        !input.impl()->has_autograd_meta() &&
        !(input.requires_grad() && GradMode::is_enabled()) &&
        !isQuantizedType(input.dtype()) &&
        !input.is_sparse() && !input.impl()->is_sparse() &&
        !input.impl()->is_nested() && !input.is_batched() &&
        !input.is_contiguous(MemoryFormat::ChannelsLast)) {
        return max_pool2d_cpu(input, kernel_size, stride, padding, dilation, ceil_mode);
    }
    return std::get<0>(tpx::ops::max_pool2d_with_indices(input, kernel_size, stride, padding, dilation, ceil_mode));
}

Tensor max_pool3d_composite(const Tensor& input, const std::vector<int64_t>& kernel_size,
                            const std::vector<int64_t>& stride, const std::vector<int64_t>& padding,
                            const std::vector<int64_t>& dilation, bool ceil_mode) {
    if (input.defined() &&
        input.device().type() == DeviceType::CPU &&
        !input.impl()->has_autograd_meta() &&
        !(input.requires_grad() && GradMode::is_enabled()) &&
        !isQuantizedType(input.dtype()) &&
        !input.is_sparse() && !input.impl()->is_sparse() &&
        !input.impl()->is_nested() && !input.is_batched() &&
        !input.is_contiguous(MemoryFormat::ChannelsLast3d)) {
        return max_pool3d_cpu(input, kernel_size, stride, padding, dilation, ceil_mode);
    }
    return std::get<0>(tpx::ops::max_pool3d_with_indices(input, kernel_size, stride, padding, dilation, ceil_mode));
}

Tensor adaptive_max_pool2d_composite(const Tensor& input, const std::vector<int64_t>& output_size) {
    if (input.defined() &&
        input.device().type() == DeviceType::CPU &&
        !input.impl()->has_autograd_meta() &&
        !(input.requires_grad() && GradMode::is_enabled()) &&
        !isQuantizedType(input.dtype()) &&
        !input.is_sparse() && !input.impl()->is_sparse() &&
        !input.impl()->is_nested() && !input.is_batched() &&
        !input.is_contiguous(MemoryFormat::ChannelsLast)) {
        return adaptive_max_pool2d_cpu(input, output_size);
    }
    return std::get<0>(tpx::ops::adaptive_max_pool2d_with_indices(input, output_size));
}

TENSORPLAY_LIBRARY_IMPL(Composite, PoolingComposite) {
    m.impl("max_pool2d", max_pool2d_composite);
    m.impl("max_pool3d", max_pool3d_composite);
    m.impl("adaptive_max_pool2d", adaptive_max_pool2d_composite);
}

} // namespace cpu
} // namespace tensorplay
