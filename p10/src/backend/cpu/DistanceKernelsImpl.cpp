// Vectorized p-norm distance kernels, compiled once per CPU capability tier
// (see TP_CPU_KERNEL_SRCS in p10/CMakeLists.txt).  Each copy lands in the
// CPU_CAPABILITY inline namespace and registers its own slots on the stubs
// declared in cpu/DistanceKernels.h; DispatchStub picks the best tier at
// runtime.  The pdist/cdist entry points, batch bookkeeping and the matmul
// shortcut stay in the base tier (DistanceKernels.cpp).

#include "cpu/DistanceKernels.h"
#include "DType.h"
#include "Exception.h"
#include "Parallel.h"

#include "cpu/vec/vec.h"
#if defined(__aarch64__)
#include <arm_neon.h>
#endif

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <limits>
#include <type_traits>

namespace tensorplay {
namespace cpu {

using namespace tensorplay::parallel;

namespace {

enum class Norm { Zero, One, Two, Infinity, General };

// Distance between one pair of rows.  The vector loop consumes full lanes of
// the difference; the scalar tail finishes the remaining columns.
template <Norm mode, typename T>
T row_distance(const T* lhs, const T* rhs, int64_t width, double p) {
    using Vec = tensorplay::vec::Vectorized<T>;
    Vec aggregate(static_cast<T>(0));
    const int64_t vector_width = Vec::size();
    int64_t column = 0;
    for (; column + vector_width <= width; column += vector_width) {
        const Vec raw_diff = Vec::loadu(lhs + column) - Vec::loadu(rhs + column);
        if constexpr (mode == Norm::Two) {
            aggregate = tensorplay::vec::fmadd(raw_diff, raw_diff, aggregate);
        } else {
            const Vec diff = raw_diff.abs();
            if constexpr (mode == Norm::One) {
                aggregate = aggregate + diff;
            } else if constexpr (mode == Norm::Infinity) {
                aggregate = tensorplay::vec::maximum(aggregate, diff);
            } else {
                aggregate = aggregate + diff.pow(Vec(static_cast<T>(p)));
            }
        }
    }

    T result = mode == Norm::Infinity
        ? aggregate.reduce_max()
        : aggregate.reduce_add();
    for (; column < width; ++column) {
        if constexpr (mode == Norm::Two) {
            const T diff = lhs[column] - rhs[column];
            result += diff * diff;
        } else {
            const T diff = static_cast<T>(
                std::abs(lhs[column] - rhs[column]));
            if constexpr (mode == Norm::One) {
                result += diff;
            } else if constexpr (mode == Norm::Infinity) {
                result = std::isnan(result) || std::isnan(diff)
                    ? std::numeric_limits<T>::quiet_NaN()
                    : std::max(result, diff);
            } else {
                result += static_cast<T>(std::pow(diff, p));
            }
        }
    }

    if constexpr (mode == Norm::Two) {
        return static_cast<T>(std::sqrt(result));
    } else if constexpr (mode == Norm::General) {
        return static_cast<T>(std::pow(result, 1.0 / p));
    } else {
        return result;
    }
}

// p == 0 counts differing lanes; no arithmetic beyond comparison.
template <typename T>
T row_hamming(const T* lhs, const T* rhs, int64_t width) {
    int64_t count = 0;
    for (int64_t column = 0; column < width; ++column) {
        count += lhs[column] != rhs[column];
    }
    return static_cast<T>(count);
}

template <Norm mode, typename T>
inline T row_pair_distance(const T* lhs, const T* rhs, int64_t width,
                           double p) {
    if constexpr (mode == Norm::Zero) {
        return row_hamming(lhs, rhs, width);
    } else {
        return row_distance<mode>(lhs, rhs, width, p);
    }
}

#if defined(CPU_CAPABILITY_AVX512)
inline __m128 hsum4_ps_avx512(__m512 s0, __m512 s1, __m512 s2, __m512 s3) {
    const __m256 h0 = _mm256_add_ps(
        _mm512_castps512_ps256(s0),
        _mm256_castpd_ps(_mm512_extractf64x4_pd(_mm512_castps_pd(s0), 1)));
    const __m256 h1 = _mm256_add_ps(
        _mm512_castps512_ps256(s1),
        _mm256_castpd_ps(_mm512_extractf64x4_pd(_mm512_castps_pd(s1), 1)));
    const __m256 h2 = _mm256_add_ps(
        _mm512_castps512_ps256(s2),
        _mm256_castpd_ps(_mm512_extractf64x4_pd(_mm512_castps_pd(s2), 1)));
    const __m256 h3 = _mm256_add_ps(
        _mm512_castps512_ps256(s3),
        _mm256_castpd_ps(_mm512_extractf64x4_pd(_mm512_castps_pd(s3), 1)));
    const __m128 q0 = _mm_add_ps(_mm256_castps256_ps128(h0), _mm256_extractf128_ps(h0, 1));
    const __m128 q1 = _mm_add_ps(_mm256_castps256_ps128(h1), _mm256_extractf128_ps(h1, 1));
    const __m128 q2 = _mm_add_ps(_mm256_castps256_ps128(h2), _mm256_extractf128_ps(h2, 1));
    const __m128 q3 = _mm_add_ps(_mm256_castps256_ps128(h3), _mm256_extractf128_ps(h3, 1));
    const __m128 t0 = _mm_unpacklo_ps(q0, q1);
    const __m128 t1 = _mm_unpackhi_ps(q0, q1);
    const __m128 t2 = _mm_unpacklo_ps(q2, q3);
    const __m128 t3 = _mm_unpackhi_ps(q2, q3);
    const __m128 s01 = _mm_add_ps(t0, t1);
    const __m128 s23 = _mm_add_ps(t2, t3);
    return _mm_add_ps(_mm_movelh_ps(s01, s23), _mm_movehl_ps(s23, s01));
}
#elif defined(CPU_CAPABILITY_AVX2)
inline __m128 hsum4_ps_avx2(__m256 h0, __m256 h1, __m256 h2, __m256 h3) {
    const __m128 q0 = _mm_add_ps(_mm256_castps256_ps128(h0), _mm256_extractf128_ps(h0, 1));
    const __m128 q1 = _mm_add_ps(_mm256_castps256_ps128(h1), _mm256_extractf128_ps(h1, 1));
    const __m128 q2 = _mm_add_ps(_mm256_castps256_ps128(h2), _mm256_extractf128_ps(h2, 1));
    const __m128 q3 = _mm_add_ps(_mm256_castps256_ps128(h3), _mm256_extractf128_ps(h3, 1));
    const __m128 t0 = _mm_unpacklo_ps(q0, q1);
    const __m128 t1 = _mm_unpackhi_ps(q0, q1);
    const __m128 t2 = _mm_unpacklo_ps(q2, q3);
    const __m128 t3 = _mm_unpackhi_ps(q2, q3);
    const __m128 s01 = _mm_add_ps(t0, t1);
    const __m128 s23 = _mm_add_ps(t2, t3);
    return _mm_add_ps(_mm_movelh_ps(s01, s23), _mm_movehl_ps(s23, s01));
}
#endif

// Compute distances from one `lhs` row to `count` consecutive `rhs_base` rows
// (each of length `width`).  Batching 4/8 target rows keeps `lhs` resident in
// registers, collapses 4 horizontal sums in parallel, and applies SIMD sqrt.
template <Norm mode, typename T>
void row_pairs_distance(const T* __restrict lhs, const T* __restrict rhs_base,
                        T* __restrict out, int64_t count, int64_t width,
                        double p) {
    if constexpr (std::is_same_v<T, float> &&
                  (mode == Norm::Two || mode == Norm::One)) {
        int64_t k = 0;
#if defined(CPU_CAPABILITY_AVX512)
        if (width == 16) {
            const __m512 lv = _mm512_loadu_ps(lhs);
            const __m512 abs_mask = _mm512_castsi512_ps(_mm512_set1_epi32(0x7fffffff));
            for (; k + 8 <= count; k += 8) {
                const float* r0 = rhs_base + k * 16;
                __m512 d0 = _mm512_sub_ps(lv, _mm512_loadu_ps(r0));
                __m512 d1 = _mm512_sub_ps(lv, _mm512_loadu_ps(r0 + 16));
                __m512 d2 = _mm512_sub_ps(lv, _mm512_loadu_ps(r0 + 32));
                __m512 d3 = _mm512_sub_ps(lv, _mm512_loadu_ps(r0 + 48));
                __m512 d4 = _mm512_sub_ps(lv, _mm512_loadu_ps(r0 + 64));
                __m512 d5 = _mm512_sub_ps(lv, _mm512_loadu_ps(r0 + 80));
                __m512 d6 = _mm512_sub_ps(lv, _mm512_loadu_ps(r0 + 96));
                __m512 d7 = _mm512_sub_ps(lv, _mm512_loadu_ps(r0 + 112));
                if constexpr (mode == Norm::Two) {
                    d0 = _mm512_mul_ps(d0, d0);
                    d1 = _mm512_mul_ps(d1, d1);
                    d2 = _mm512_mul_ps(d2, d2);
                    d3 = _mm512_mul_ps(d3, d3);
                    d4 = _mm512_mul_ps(d4, d4);
                    d5 = _mm512_mul_ps(d5, d5);
                    d6 = _mm512_mul_ps(d6, d6);
                    d7 = _mm512_mul_ps(d7, d7);
                } else {
                    d0 = _mm512_and_ps(d0, abs_mask);
                    d1 = _mm512_and_ps(d1, abs_mask);
                    d2 = _mm512_and_ps(d2, abs_mask);
                    d3 = _mm512_and_ps(d3, abs_mask);
                    d4 = _mm512_and_ps(d4, abs_mask);
                    d5 = _mm512_and_ps(d5, abs_mask);
                    d6 = _mm512_and_ps(d6, abs_mask);
                    d7 = _mm512_and_ps(d7, abs_mask);
                }
                const __m128 s_lo = hsum4_ps_avx512(d0, d1, d2, d3);
                const __m128 s_hi = hsum4_ps_avx512(d4, d5, d6, d7);
                __m256 s8 = _mm256_insertf128_ps(_mm256_castps128_ps256(s_lo), s_hi, 1);
                if constexpr (mode == Norm::Two) {
                    s8 = _mm256_sqrt_ps(s8);
                }
                _mm256_storeu_ps(out + k, s8);
            }
            for (; k + 4 <= count; k += 4) {
                const float* r0 = rhs_base + k * 16;
                __m512 d0 = _mm512_sub_ps(lv, _mm512_loadu_ps(r0));
                __m512 d1 = _mm512_sub_ps(lv, _mm512_loadu_ps(r0 + 16));
                __m512 d2 = _mm512_sub_ps(lv, _mm512_loadu_ps(r0 + 32));
                __m512 d3 = _mm512_sub_ps(lv, _mm512_loadu_ps(r0 + 48));
                if constexpr (mode == Norm::Two) {
                    d0 = _mm512_mul_ps(d0, d0);
                    d1 = _mm512_mul_ps(d1, d1);
                    d2 = _mm512_mul_ps(d2, d2);
                    d3 = _mm512_mul_ps(d3, d3);
                } else {
                    d0 = _mm512_and_ps(d0, abs_mask);
                    d1 = _mm512_and_ps(d1, abs_mask);
                    d2 = _mm512_and_ps(d2, abs_mask);
                    d3 = _mm512_and_ps(d3, abs_mask);
                }
                __m128 s4 = hsum4_ps_avx512(d0, d1, d2, d3);
                if constexpr (mode == Norm::Two) s4 = _mm_sqrt_ps(s4);
                _mm_storeu_ps(out + k, s4);
            }
            for (; k < count; ++k) {
                __m512 d0 = _mm512_sub_ps(lv, _mm512_loadu_ps(rhs_base + k * 16));
                d0 = mode == Norm::Two ? _mm512_mul_ps(d0, d0)
                                       : _mm512_and_ps(d0, abs_mask);
                const float s = _mm512_reduce_add_ps(d0);
                out[k] = mode == Norm::Two ? std::sqrt(s) : s;
            }
            return;
        }
        if (width >= 16) {
            const __m512 abs_mask = _mm512_castsi512_ps(_mm512_set1_epi32(0x7fffffff));
            const int64_t vec_end = width & ~int64_t(15);
            for (; k + 4 <= count; k += 4) {
                const float* r0 = rhs_base + (k + 0) * width;
                const float* r1 = rhs_base + (k + 1) * width;
                const float* r2 = rhs_base + (k + 2) * width;
                const float* r3 = rhs_base + (k + 3) * width;
                __m512 a0 = _mm512_setzero_ps();
                __m512 a1 = _mm512_setzero_ps();
                __m512 a2 = _mm512_setzero_ps();
                __m512 a3 = _mm512_setzero_ps();
                for (int64_t col = 0; col < vec_end; col += 16) {
                    const __m512 lv = _mm512_loadu_ps(lhs + col);
                    const __m512 d0 = _mm512_sub_ps(lv, _mm512_loadu_ps(r0 + col));
                    const __m512 d1 = _mm512_sub_ps(lv, _mm512_loadu_ps(r1 + col));
                    const __m512 d2 = _mm512_sub_ps(lv, _mm512_loadu_ps(r2 + col));
                    const __m512 d3 = _mm512_sub_ps(lv, _mm512_loadu_ps(r3 + col));
                    if constexpr (mode == Norm::Two) {
                        a0 = _mm512_fmadd_ps(d0, d0, a0);
                        a1 = _mm512_fmadd_ps(d1, d1, a1);
                        a2 = _mm512_fmadd_ps(d2, d2, a2);
                        a3 = _mm512_fmadd_ps(d3, d3, a3);
                    } else {
                        a0 = _mm512_add_ps(a0, _mm512_and_ps(d0, abs_mask));
                        a1 = _mm512_add_ps(a1, _mm512_and_ps(d1, abs_mask));
                        a2 = _mm512_add_ps(a2, _mm512_and_ps(d2, abs_mask));
                        a3 = _mm512_add_ps(a3, _mm512_and_ps(d3, abs_mask));
                    }
                }
                __m128 s4 = hsum4_ps_avx512(a0, a1, a2, a3);
                if (vec_end < width) {
                    alignas(16) float tail[4] = {0.f, 0.f, 0.f, 0.f};
                    for (int64_t col = vec_end; col < width; ++col) {
                        const float l = lhs[col];
                        const float d0 = l - r0[col];
                        const float d1 = l - r1[col];
                        const float d2 = l - r2[col];
                        const float d3 = l - r3[col];
                        if constexpr (mode == Norm::Two) {
                            tail[0] += d0 * d0;
                            tail[1] += d1 * d1;
                            tail[2] += d2 * d2;
                            tail[3] += d3 * d3;
                        } else {
                            tail[0] += std::abs(d0);
                            tail[1] += std::abs(d1);
                            tail[2] += std::abs(d2);
                            tail[3] += std::abs(d3);
                        }
                    }
                    s4 = _mm_add_ps(s4, _mm_load_ps(tail));
                }
                if constexpr (mode == Norm::Two) s4 = _mm_sqrt_ps(s4);
                _mm_storeu_ps(out + k, s4);
            }
        }
#elif defined(CPU_CAPABILITY_AVX2)
        if (width == 16) {
            const __m256 lv0 = _mm256_loadu_ps(lhs);
            const __m256 lv1 = _mm256_loadu_ps(lhs + 8);
            const __m256 abs_mask = _mm256_castsi256_ps(_mm256_set1_epi32(0x7fffffff));
            for (; k + 4 <= count; k += 4) {
                const float* r0 = rhs_base + k * 16;
                __m256 a0, a1, a2, a3;
                if constexpr (mode == Norm::Two) {
                    __m256 d00 = _mm256_sub_ps(lv0, _mm256_loadu_ps(r0));
                    __m256 d01 = _mm256_sub_ps(lv1, _mm256_loadu_ps(r0 + 8));
                    __m256 d10 = _mm256_sub_ps(lv0, _mm256_loadu_ps(r0 + 16));
                    __m256 d11 = _mm256_sub_ps(lv1, _mm256_loadu_ps(r0 + 24));
                    __m256 d20 = _mm256_sub_ps(lv0, _mm256_loadu_ps(r0 + 32));
                    __m256 d21 = _mm256_sub_ps(lv1, _mm256_loadu_ps(r0 + 40));
                    __m256 d30 = _mm256_sub_ps(lv0, _mm256_loadu_ps(r0 + 48));
                    __m256 d31 = _mm256_sub_ps(lv1, _mm256_loadu_ps(r0 + 56));
                    a0 = _mm256_fmadd_ps(d01, d01, _mm256_mul_ps(d00, d00));
                    a1 = _mm256_fmadd_ps(d11, d11, _mm256_mul_ps(d10, d10));
                    a2 = _mm256_fmadd_ps(d21, d21, _mm256_mul_ps(d20, d20));
                    a3 = _mm256_fmadd_ps(d31, d31, _mm256_mul_ps(d30, d30));
                } else {
                    a0 = _mm256_add_ps(
                        _mm256_and_ps(_mm256_sub_ps(lv0, _mm256_loadu_ps(r0)), abs_mask),
                        _mm256_and_ps(_mm256_sub_ps(lv1, _mm256_loadu_ps(r0 + 8)), abs_mask));
                    a1 = _mm256_add_ps(
                        _mm256_and_ps(_mm256_sub_ps(lv0, _mm256_loadu_ps(r0 + 16)), abs_mask),
                        _mm256_and_ps(_mm256_sub_ps(lv1, _mm256_loadu_ps(r0 + 24)), abs_mask));
                    a2 = _mm256_add_ps(
                        _mm256_and_ps(_mm256_sub_ps(lv0, _mm256_loadu_ps(r0 + 32)), abs_mask),
                        _mm256_and_ps(_mm256_sub_ps(lv1, _mm256_loadu_ps(r0 + 40)), abs_mask));
                    a3 = _mm256_add_ps(
                        _mm256_and_ps(_mm256_sub_ps(lv0, _mm256_loadu_ps(r0 + 48)), abs_mask),
                        _mm256_and_ps(_mm256_sub_ps(lv1, _mm256_loadu_ps(r0 + 56)), abs_mask));
                }
                __m128 s4 = hsum4_ps_avx2(a0, a1, a2, a3);
                if constexpr (mode == Norm::Two) s4 = _mm_sqrt_ps(s4);
                _mm_storeu_ps(out + k, s4);
            }
        } else if (width >= 8) {
            const __m256 abs_mask = _mm256_castsi256_ps(_mm256_set1_epi32(0x7fffffff));
            const int64_t vec_end = width & ~int64_t(7);
            for (; k + 4 <= count; k += 4) {
                const float* r0 = rhs_base + (k + 0) * width;
                const float* r1 = rhs_base + (k + 1) * width;
                const float* r2 = rhs_base + (k + 2) * width;
                const float* r3 = rhs_base + (k + 3) * width;
                __m256 a0 = _mm256_setzero_ps();
                __m256 a1 = _mm256_setzero_ps();
                __m256 a2 = _mm256_setzero_ps();
                __m256 a3 = _mm256_setzero_ps();
                for (int64_t col = 0; col < vec_end; col += 8) {
                    const __m256 lv = _mm256_loadu_ps(lhs + col);
                    const __m256 d0 = _mm256_sub_ps(lv, _mm256_loadu_ps(r0 + col));
                    const __m256 d1 = _mm256_sub_ps(lv, _mm256_loadu_ps(r1 + col));
                    const __m256 d2 = _mm256_sub_ps(lv, _mm256_loadu_ps(r2 + col));
                    const __m256 d3 = _mm256_sub_ps(lv, _mm256_loadu_ps(r3 + col));
                    if constexpr (mode == Norm::Two) {
                        a0 = _mm256_fmadd_ps(d0, d0, a0);
                        a1 = _mm256_fmadd_ps(d1, d1, a1);
                        a2 = _mm256_fmadd_ps(d2, d2, a2);
                        a3 = _mm256_fmadd_ps(d3, d3, a3);
                    } else {
                        a0 = _mm256_add_ps(a0, _mm256_and_ps(d0, abs_mask));
                        a1 = _mm256_add_ps(a1, _mm256_and_ps(d1, abs_mask));
                        a2 = _mm256_add_ps(a2, _mm256_and_ps(d2, abs_mask));
                        a3 = _mm256_add_ps(a3, _mm256_and_ps(d3, abs_mask));
                    }
                }
                __m128 s4 = hsum4_ps_avx2(a0, a1, a2, a3);
                if (vec_end < width) {
                    alignas(16) float tail[4] = {0.f, 0.f, 0.f, 0.f};
                    for (int64_t col = vec_end; col < width; ++col) {
                        const float l = lhs[col];
                        const float d0 = l - r0[col];
                        const float d1 = l - r1[col];
                        const float d2 = l - r2[col];
                        const float d3 = l - r3[col];
                        if constexpr (mode == Norm::Two) {
                            tail[0] += d0 * d0;
                            tail[1] += d1 * d1;
                            tail[2] += d2 * d2;
                            tail[3] += d3 * d3;
                        } else {
                            tail[0] += std::abs(d0);
                            tail[1] += std::abs(d1);
                            tail[2] += std::abs(d2);
                            tail[3] += std::abs(d3);
                        }
                    }
                    s4 = _mm_add_ps(s4, _mm_load_ps(tail));
                }
                if constexpr (mode == Norm::Two) s4 = _mm_sqrt_ps(s4);
                _mm_storeu_ps(out + k, s4);
            }
        }
#elif defined(__aarch64__)
        auto fast_sqrt_pos_neon = [](float32x4_t s) -> float32x4_t {
            const uint32x4_t lo = vcgtq_f32(s, vdupq_n_f32(1e-35f));
            const uint32x4_t hi = vcltq_f32(s, vdupq_n_f32(1e35f));
            if (__builtin_expect(vminvq_u32(vandq_u32(lo, hi)) != 0u, 1)) {
                float32x4_t r = vrsqrteq_f32(s);
                r = vmulq_f32(r, vrsqrtsq_f32(vmulq_f32(s, r), r));
                r = vmulq_f32(r, vrsqrtsq_f32(vmulq_f32(s, r), r));
                return vmulq_f32(s, r);
            }
            return vsqrtq_f32(s);
        };
        if (width == 16) {
            const float32x4_t lv0 = vld1q_f32(lhs);
            const float32x4_t lv1 = vld1q_f32(lhs + 4);
            const float32x4_t lv2 = vld1q_f32(lhs + 8);
            const float32x4_t lv3 = vld1q_f32(lhs + 12);
            auto accum16 = [&](const float* r) -> float32x4_t {
                const float32x4_t d0 = vsubq_f32(lv0, vld1q_f32(r));
                const float32x4_t d1 = vsubq_f32(lv1, vld1q_f32(r + 4));
                const float32x4_t d2 = vsubq_f32(lv2, vld1q_f32(r + 8));
                const float32x4_t d3 = vsubq_f32(lv3, vld1q_f32(r + 12));
                if constexpr (mode == Norm::Two) {
                    float32x4_t acc = vmulq_f32(d0, d0);
                    acc = vfmaq_f32(acc, d1, d1);
                    acc = vfmaq_f32(acc, d2, d2);
                    return vfmaq_f32(acc, d3, d3);
                } else {
                    return vaddq_f32(vaddq_f32(vabsq_f32(d0), vabsq_f32(d1)),
                                     vaddq_f32(vabsq_f32(d2), vabsq_f32(d3)));
                }
            };
            for (; k + 8 <= count; k += 8) {
                const float* rb = rhs_base + k * 16;
                const float32x4_t a0 = accum16(rb + 0 * 16);
                const float32x4_t a1 = accum16(rb + 1 * 16);
                const float32x4_t a2 = accum16(rb + 2 * 16);
                const float32x4_t a3 = accum16(rb + 3 * 16);
                const float32x4_t a4 = accum16(rb + 4 * 16);
                const float32x4_t a5 = accum16(rb + 5 * 16);
                const float32x4_t a6 = accum16(rb + 6 * 16);
                const float32x4_t a7 = accum16(rb + 7 * 16);
                float32x4_t s0 = vpaddq_f32(vpaddq_f32(a0, a1), vpaddq_f32(a2, a3));
                float32x4_t s1 = vpaddq_f32(vpaddq_f32(a4, a5), vpaddq_f32(a6, a7));
                if constexpr (mode == Norm::Two) {
                    s0 = fast_sqrt_pos_neon(s0);
                    s1 = fast_sqrt_pos_neon(s1);
                }
                vst1q_f32(out + k, s0);
                vst1q_f32(out + k + 4, s1);
            }
            for (; k + 4 <= count; k += 4) {
                const float* rb = rhs_base + k * 16;
                const float32x4_t a0 = accum16(rb + 0 * 16);
                const float32x4_t a1 = accum16(rb + 1 * 16);
                const float32x4_t a2 = accum16(rb + 2 * 16);
                const float32x4_t a3 = accum16(rb + 3 * 16);
                float32x4_t s4 = vpaddq_f32(vpaddq_f32(a0, a1), vpaddq_f32(a2, a3));
                if constexpr (mode == Norm::Two) s4 = fast_sqrt_pos_neon(s4);
                vst1q_f32(out + k, s4);
            }
        } else if (width >= 4) {
            const int64_t vec_end = width & ~int64_t(3);
            for (; k + 4 <= count; k += 4) {
                const float* r0 = rhs_base + (k + 0) * width;
                const float* r1 = rhs_base + (k + 1) * width;
                const float* r2 = rhs_base + (k + 2) * width;
                const float* r3 = rhs_base + (k + 3) * width;
                float32x4_t a0 = vdupq_n_f32(0.f);
                float32x4_t a1 = vdupq_n_f32(0.f);
                float32x4_t a2 = vdupq_n_f32(0.f);
                float32x4_t a3 = vdupq_n_f32(0.f);
                for (int64_t col = 0; col < vec_end; col += 4) {
                    const float32x4_t lv = vld1q_f32(lhs + col);
                    const float32x4_t d0 = vsubq_f32(lv, vld1q_f32(r0 + col));
                    const float32x4_t d1 = vsubq_f32(lv, vld1q_f32(r1 + col));
                    const float32x4_t d2 = vsubq_f32(lv, vld1q_f32(r2 + col));
                    const float32x4_t d3 = vsubq_f32(lv, vld1q_f32(r3 + col));
                    if constexpr (mode == Norm::Two) {
                        a0 = vfmaq_f32(a0, d0, d0);
                        a1 = vfmaq_f32(a1, d1, d1);
                        a2 = vfmaq_f32(a2, d2, d2);
                        a3 = vfmaq_f32(a3, d3, d3);
                    } else {
                        a0 = vaddq_f32(a0, vabsq_f32(d0));
                        a1 = vaddq_f32(a1, vabsq_f32(d1));
                        a2 = vaddq_f32(a2, vabsq_f32(d2));
                        a3 = vaddq_f32(a3, vabsq_f32(d3));
                    }
                }
                float32x4_t s4 = vpaddq_f32(vpaddq_f32(a0, a1), vpaddq_f32(a2, a3));
                if (vec_end < width) {
                    alignas(16) float tail[4] = {0.f, 0.f, 0.f, 0.f};
                    for (int64_t col = vec_end; col < width; ++col) {
                        const float l = lhs[col];
                        const float d0 = l - r0[col];
                        const float d1 = l - r1[col];
                        const float d2 = l - r2[col];
                        const float d3 = l - r3[col];
                        if constexpr (mode == Norm::Two) {
                            tail[0] += d0 * d0;
                            tail[1] += d1 * d1;
                            tail[2] += d2 * d2;
                            tail[3] += d3 * d3;
                        } else {
                            tail[0] += std::abs(d0);
                            tail[1] += std::abs(d1);
                            tail[2] += std::abs(d2);
                            tail[3] += std::abs(d3);
                        }
                    }
                    s4 = vaddq_f32(s4, vld1q_f32(tail));
                }
                if constexpr (mode == Norm::Two) s4 = fast_sqrt_pos_neon(s4);
                vst1q_f32(out + k, s4);
            }
        }
#endif
        for (; k < count; ++k) {
            out[k] = row_distance<mode>(lhs, rhs_base + k * width, width, p);
        }
        return;
    }

    for (int64_t k = 0; k < count; ++k) {
        out[k] = row_pair_distance<mode>(lhs, rhs_base + k * width, width, p);
    }
}

// Condensed upper-triangle pdist: small problems walk (i, j) directly without
// parallel_for or sqrt index decoding; larger problems parallelize over flat
// output ranges and process contiguous j-spans per i row.
template <Norm mode, typename T>
void pdist_loop(const T* data, T* output, int64_t n, int64_t width,
                double p) {
    const int64_t outn = n * (n - 1) / 2;
    if (outn <= 0) return;
    const int64_t total_work = outn * std::max<int64_t>(width, 1);
    if (total_work <= GRAIN_SIZE * 2 || outn <= 1 ||
        get_num_threads() <= 1 || in_parallel_region()) {
        int64_t out_offset = 0;
        for (int64_t i = 0; i < n - 1; ++i) {
            const int64_t count = n - 1 - i;
            row_pairs_distance<mode>(data + i * width, data + (i + 1) * width,
                                     output + out_offset, count, width, p);
            out_offset += count;
        }
        return;
    }
    const int64_t grain =
        std::max<int64_t>(64, GRAIN_SIZE / std::max<int64_t>(width, 1));
    parallel_for(0, outn, grain, [&](int64_t begin, int64_t end) {
        const double n2 = static_cast<double>(n) - 0.5;
        int64_t i = static_cast<int64_t>(
            n2 - std::sqrt(n2 * n2 - 2.0 * static_cast<double>(begin) - 1.0));
        int64_t j = begin - n * i + i * (i + 1) / 2 + i + 1;
        int64_t index = begin;
        while (index < end) {
            const int64_t count = std::min(n - j, end - index);
            row_pairs_distance<mode>(data + i * width, data + j * width,
                                     output + index, count, width, p);
            index += count;
            j += count;
            if (j == n) {
                ++i;
                j = i + 1;
            }
        }
    });
}

template <typename T>
void pdist_typed(const T* data, T* output, int64_t n, int64_t width,
                 double p, int mode) {
    switch (mode) {
        case static_cast<int>(Norm::Zero):
            pdist_loop<Norm::Zero>(data, output, n, width, p);
            break;
        case static_cast<int>(Norm::One):
            pdist_loop<Norm::One>(data, output, n, width, p);
            break;
        case static_cast<int>(Norm::Two):
            pdist_loop<Norm::Two>(data, output, n, width, p);
            break;
        case static_cast<int>(Norm::Infinity):
            pdist_loop<Norm::Infinity>(data, output, n, width, p);
            break;
        default:
            pdist_loop<Norm::General>(data, output, n, width, p);
            break;
    }
}

void pdist_impl(const void* data, void* out, int64_t n, int64_t width,
                double p, int mode, int dtype) {
    switch (static_cast<DType>(dtype)) {
        case DType::Float64:
            pdist_typed<double>(static_cast<const double*>(data),
                                static_cast<double*>(out), n, width, p, mode);
            break;
        case DType::Float32:
            pdist_typed<float>(static_cast<const float*>(data),
                               static_cast<float*>(out), n, width, p, mode);
            break;
        default:
            TP_THROW(TypeError, "pdist: unsupported dtype");
    }
}

template <Norm mode, typename T>
void cdist_loop(const T* lhs_data, const T* rhs_data, T* output_data,
                int64_t batches, int64_t rows1, int64_t rows2, int64_t width,
                double p) {
    const int64_t total_rows1 = batches * rows1;
    const int64_t pair_count = total_rows1 * rows2;
    if (pair_count <= 0) return;
    const int64_t total_work = pair_count * std::max<int64_t>(width, 1);
    auto run_rows = [&](int64_t rb, int64_t re) {
        for (int64_t br = rb; br < re; ++br) {
            const int64_t batch = br / rows1;
            const T* lhs_row = lhs_data + br * width;
            const T* rhs_batch = rhs_data + batch * rows2 * width;
            row_pairs_distance<mode>(lhs_row, rhs_batch,
                                     output_data + br * rows2, rows2, width, p);
        }
    };
    if (total_work <= GRAIN_SIZE * 2 || total_rows1 <= 1 ||
        get_num_threads() <= 1 || in_parallel_region()) {
        run_rows(0, total_rows1);
        return;
    }
    const int64_t row_grain = std::max<int64_t>(
        1, GRAIN_SIZE / std::max<int64_t>(rows2 * std::max<int64_t>(width, 1), 1));
    parallel_for(0, total_rows1, row_grain, run_rows);
}

template <typename T>
void cdist_typed(const T* lhs_data, const T* rhs_data, T* output_data,
                 int64_t batches, int64_t rows1, int64_t rows2, int64_t width,
                 double p, int mode) {
    switch (mode) {
        case static_cast<int>(Norm::Zero):
            cdist_loop<Norm::Zero>(lhs_data, rhs_data, output_data, batches,
                                   rows1, rows2, width, p);
            break;
        case static_cast<int>(Norm::One):
            cdist_loop<Norm::One>(lhs_data, rhs_data, output_data, batches,
                                  rows1, rows2, width, p);
            break;
        case static_cast<int>(Norm::Two):
            cdist_loop<Norm::Two>(lhs_data, rhs_data, output_data, batches,
                                  rows1, rows2, width, p);
            break;
        case static_cast<int>(Norm::Infinity):
            cdist_loop<Norm::Infinity>(lhs_data, rhs_data, output_data,
                                       batches, rows1, rows2, width, p);
            break;
        default:
            cdist_loop<Norm::General>(lhs_data, rhs_data, output_data, batches,
                                      rows1, rows2, width, p);
            break;
    }
}

void cdist_impl(const void* lhs, const void* rhs, void* out, int64_t batches,
                int64_t rows1, int64_t rows2, int64_t width, double p,
                int mode, int dtype) {
    switch (static_cast<DType>(dtype)) {
        case DType::Float64:
            cdist_typed<double>(static_cast<const double*>(lhs),
                                static_cast<const double*>(rhs),
                                static_cast<double*>(out), batches, rows1,
                                rows2, width, p, mode);
            break;
        case DType::Float32:
            cdist_typed<float>(static_cast<const float*>(lhs),
                               static_cast<const float*>(rhs),
                               static_cast<float*>(out), batches, rows1, rows2,
                               width, p, mode);
            break;
        default:
            TP_THROW(TypeError, "cdist: unsupported dtype");
    }
}

} // namespace

// One slot per tier TU (the specializations live outside the capability
// namespace, so cross-tier duplicates collide at link time): DEFAULT/AVX2
// copies register their own slot; the AVX512 copy uses ALSO_ instead of
// REGISTER_DISPATCH, which would otherwise null its slot (opt-in design).
#ifndef CPU_CAPABILITY_AVX512
REGISTER_DISPATCH(pdist_stub, &pdist_impl);
REGISTER_DISPATCH(cdist_stub, &cdist_impl);
#else
ALSO_REGISTER_AVX512_DISPATCH(pdist_stub, &pdist_impl);
ALSO_REGISTER_AVX512_DISPATCH(cdist_stub, &cdist_impl);
#endif

} // namespace cpu
} // namespace tensorplay
