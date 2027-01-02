#include "QuantNative.h"
// Upsampling kernels.
//
// Tensors must be contiguous NCW / NCHW / NCDHW.  The linear/bicubic backwards
// distribute output gradients to input pixels serially on CPU; this matches
// the atomicAdd semantics of the CUDA kernels.

#include "Tensor.h"
#include "Dispatcher.h"
#include "Utils.h"
#include "Parallel.h"
#include "MemoryFormat.h"
#include "tensorplay/ops/TPXOpsGenerated.h"
#include <cmath>
#include <cstring>
#include <algorithm>
#include <vector>
#if defined(__x86_64__) && (defined(__GNUC__) || defined(__clang__))
#include <immintrin.h>
#elif defined(__aarch64__)
#include <arm_neon.h>
#endif
#include "OutWrite.h"
#include "cpu/UpsampleKernels.h"

namespace tensorplay {
namespace cpu {
using namespace tensorplay::parallel;

namespace {

// ---------------------------------------------------------------------------
// Shared index/weight helpers (float scale path; double tensors compute in
// double).
// ---------------------------------------------------------------------------

template <typename scalar_t>
inline scalar_t compute_scales_value(const std::optional<double>& scale,
                                     int64_t input_size, int64_t output_size) {
    return (scale.has_value() && scale.value() > 0.)
        ? static_cast<scalar_t>(1.0 / scale.value())
        : static_cast<scalar_t>(static_cast<double>(input_size) / output_size);
}

template <typename scalar_t>
inline scalar_t area_pixel_compute_scale(int64_t input_size, int64_t output_size,
                                         bool align_corners,
                                         const std::optional<double>& scale) {
    if (align_corners) {
        if (output_size > 1) {
            return static_cast<scalar_t>(input_size - 1) / (output_size - 1);
        }
        return static_cast<scalar_t>(0);
    }
    return compute_scales_value<scalar_t>(scale, input_size, output_size);
}

template <typename scalar_t>
inline scalar_t area_pixel_compute_source_index(scalar_t scale, int64_t dst_index,
                                                bool align_corners, bool cubic) {
    if (align_corners) {
        return scale * dst_index;
    }
    scalar_t src_idx =
        scale * (static_cast<scalar_t>(dst_index) + static_cast<scalar_t>(0.5)) -
        static_cast<scalar_t>(0.5);
    return (!cubic && src_idx < static_cast<scalar_t>(0)) ? static_cast<scalar_t>(0) : src_idx;
}

inline float compute_scales_value_f(const std::optional<double>& scale,
                                    int64_t input_size, int64_t output_size) {
    return compute_scales_value<float>(scale, input_size, output_size);
}

// index math wants the output/input ratio, and an explicit scale_factor is
// used as-is (not inverted like in the forward).
inline float compute_scales_value_backwards_f(const std::optional<double>& scale,
                                              int64_t src_size, int64_t dst_size) {
    return (scale.has_value() && scale.value() > 0.)
        ? static_cast<float>(scale.value())
        : static_cast<float>(static_cast<double>(src_size) / dst_size);
}

inline float area_pixel_compute_scale_f(int64_t input_size, int64_t output_size,
                                        bool align_corners,
                                        const std::optional<double>& scale) {
    if (align_corners) {
        if (output_size > 1) {
            return static_cast<float>(static_cast<double>(input_size - 1) / (output_size - 1));
        }
        return 0.f;
    }
    return compute_scales_value_f(scale, input_size, output_size);
}

inline float area_pixel_compute_source_index_f(float scale, int64_t dst_index,
                                               bool align_corners, bool cubic) {
    if (align_corners) {
        return scale * dst_index;
    }
    float src_idx = scale * (dst_index + 0.5f) - 0.5f;
    // [Note] Follow Opencv resize logic; linear modes bound negatives to zero.
    return (!cubic && src_idx < 0.f) ? 0.f : src_idx;
}

// OpenCV INTER_NEAREST semantics, kept for BC.
inline int64_t nearest_neighbor_compute_source_index(float scale, int64_t dst_index,
                                                     int64_t input_size) {
    return std::min(static_cast<int64_t>(std::floor(static_cast<float>(dst_index) * scale)),
                    input_size - 1);
}

// Backward nearest index: ceil semantics.
inline int nearest_neighbor_bw_compute_source_index(float scale, int dst_index,
                                                    int output_size) {
    int src_index = std::min(static_cast<int>(std::ceil(static_cast<float>(dst_index) * scale)),
                             output_size);
    return src_index;
}

// nearest-exact source index: source = floor(scale * (dst + 0.5)) clamped to
// [0, input_size-1].  The +0.5 centers the window on the source pixel, so
// upscales shift by half a pixel compared to the OpenCV nearest mode.
inline int64_t nearest_exact_compute_source_index(float scale, int64_t dst_index,
                                                  int64_t input_size) {
    return std::min(static_cast<int64_t>(std::floor(scale * (static_cast<float>(dst_index) + 0.5f))),
                    input_size - 1);
}

// Cubic convolution machinery (A = -0.75).
template <typename scalar_t>
inline scalar_t cubic_convolution1(scalar_t x, scalar_t A) {
    return ((A + 2) * x - (A + 3)) * x * x + 1;
}
template <typename scalar_t>
inline scalar_t cubic_convolution2(scalar_t x, scalar_t A) {
    return ((A * x - 5 * A) * x + 8 * A) * x - 4 * A;
}
template <typename scalar_t>
inline void get_cubic_upsample_coefficients(scalar_t coeffs[4], scalar_t t) {
    constexpr scalar_t A = -0.75;
    scalar_t x1 = t;
    coeffs[0] = cubic_convolution2<scalar_t>(x1 + 1.0, A);
    coeffs[1] = cubic_convolution1<scalar_t>(x1, A);
    scalar_t x2 = 1.0 - t;
    coeffs[2] = cubic_convolution1<scalar_t>(x2, A);
    coeffs[3] = cubic_convolution2<scalar_t>(x2 + 1.0, A);
}
template <typename scalar_t>
inline scalar_t cubic_interp1d(scalar_t x0, scalar_t x1, scalar_t x2, scalar_t x3, scalar_t t) {
    scalar_t coeffs[4];
    get_cubic_upsample_coefficients<scalar_t>(coeffs, t);
    return x0 * coeffs[0] + x1 * coeffs[1] + x2 * coeffs[2] + x3 * coeffs[3];
}

inline std::vector<int64_t> out_shape(const Tensor& self, const std::vector<int64_t>& out_sizes) {
    std::vector<int64_t> s{self.size(0), self.size(1)};
    s.insert(s.end(), out_sizes.begin(), out_sizes.end());
    return s;
}

// Backward kernels take the full input shape (batch, channels, spatial...).
inline std::vector<int64_t> grad_input_shape(const Tensor& grad_output,
                                             const std::vector<int64_t>& input_size) {
    TP_CHECK(static_cast<int64_t>(input_size.size()) == grad_output.dim(),
             "It is expected input_size equals to ", grad_output.dim(),
             ", but got size ", input_size.size());
    return input_size;
}

#if defined(__x86_64__) && (defined(__GNUC__) || defined(__clang__))
inline bool upsample_has_avx512() {
    static const bool ok = __builtin_cpu_supports("avx512f") != 0;
    return ok;
}
inline bool upsample_has_avx2() {
    static const bool ok = __builtin_cpu_supports("avx2") != 0;
    return ok;
}

__attribute__((target("avx512f"), noinline))
void nearest_row_2x_f32_avx512(const float* src, float* dst, int64_t W1) {
    const __m512i idx_lo = _mm512_set_epi32(
        7, 7, 6, 6, 5, 5, 4, 4, 3, 3, 2, 2, 1, 1, 0, 0);
    const __m512i idx_hi = _mm512_set_epi32(
        15, 15, 14, 14, 13, 13, 12, 12, 11, 11, 10, 10, 9, 9, 8, 8);
    int64_t x = 0;
    for (; x + 16 <= W1; x += 16) {
        const __m512 v = _mm512_loadu_ps(src + x);
        _mm512_storeu_ps(dst + 2 * x, _mm512_permutexvar_ps(idx_lo, v));
        _mm512_storeu_ps(dst + 2 * x + 16, _mm512_permutexvar_ps(idx_hi, v));
    }
    for (; x + 8 <= W1; x += 8) {
        const __m256 v = _mm256_loadu_ps(src + x);
        const __m256 lo = _mm256_unpacklo_ps(v, v);
        const __m256 hi = _mm256_unpackhi_ps(v, v);
        _mm256_storeu_ps(dst + 2 * x, _mm256_permute2f128_ps(lo, hi, 0x20));
        _mm256_storeu_ps(dst + 2 * x + 8, _mm256_permute2f128_ps(lo, hi, 0x31));
    }
    for (; x < W1; ++x) {
        const float val = src[x];
        dst[2 * x] = val;
        dst[2 * x + 1] = val;
    }
}

__attribute__((target("avx512f"), noinline))
void nearest2d_2x2_f32_avx512(const float* in, float* out,
                              int64_t row_begin, int64_t row_end, int64_t W1) {
    const __m512i idx_lo = _mm512_set_epi32(
        7, 7, 6, 6, 5, 5, 4, 4, 3, 3, 2, 2, 1, 1, 0, 0);
    const __m512i idx_hi = _mm512_set_epi32(
        15, 15, 14, 14, 13, 13, 12, 12, 11, 11, 10, 10, 9, 9, 8, 8);
    const int64_t W2 = 2 * W1;
    for (int64_t r = row_begin; r < row_end; ++r) {
        const float* src = in + r * W1;
        float* dst0 = out + (2 * r) * W2;
        float* dst1 = dst0 + W2;
        int64_t x = 0;
        if (W1 <= 1024) {
            for (; x + 16 <= W1; x += 16) {
                const __m512 v = _mm512_loadu_ps(src + x);
                const __m512 lo = _mm512_permutexvar_ps(idx_lo, v);
                const __m512 hi = _mm512_permutexvar_ps(idx_hi, v);
                _mm512_storeu_ps(dst0 + 2 * x, lo);
                _mm512_storeu_ps(dst0 + 2 * x + 16, hi);
                _mm512_storeu_ps(dst1 + 2 * x, lo);
                _mm512_storeu_ps(dst1 + 2 * x + 16, hi);
            }
            for (; x + 8 <= W1; x += 8) {
                const __m256 v = _mm256_loadu_ps(src + x);
                const __m256 lo = _mm256_unpacklo_ps(v, v);
                const __m256 hi = _mm256_unpackhi_ps(v, v);
                const __m256 o0 = _mm256_permute2f128_ps(lo, hi, 0x20);
                const __m256 o1 = _mm256_permute2f128_ps(lo, hi, 0x31);
                _mm256_storeu_ps(dst0 + 2 * x, o0);
                _mm256_storeu_ps(dst0 + 2 * x + 8, o1);
                _mm256_storeu_ps(dst1 + 2 * x, o0);
                _mm256_storeu_ps(dst1 + 2 * x + 8, o1);
            }
            for (; x < W1; ++x) {
                const float val = src[x];
                dst0[2 * x] = val; dst0[2 * x + 1] = val;
                dst1[2 * x] = val; dst1[2 * x + 1] = val;
            }
        } else {
            for (; x + 16 <= W1; x += 16) {
                const __m512 v = _mm512_loadu_ps(src + x);
                _mm512_storeu_ps(dst0 + 2 * x, _mm512_permutexvar_ps(idx_lo, v));
                _mm512_storeu_ps(dst0 + 2 * x + 16, _mm512_permutexvar_ps(idx_hi, v));
            }
            for (; x < W1; ++x) {
                const float val = src[x];
                dst0[2 * x] = val; dst0[2 * x + 1] = val;
            }
            std::memcpy(dst1, dst0, static_cast<size_t>(W2) * sizeof(float));
        }
    }
}

__attribute__((target("avx2"), noinline))
void nearest_row_2x_f32_avx2(const float* src, float* dst, int64_t W1) {
    int64_t x = 0;
    for (; x + 8 <= W1; x += 8) {
        const __m256 v = _mm256_loadu_ps(src + x);
        const __m256 lo = _mm256_unpacklo_ps(v, v);
        const __m256 hi = _mm256_unpackhi_ps(v, v);
        _mm256_storeu_ps(dst + 2 * x, _mm256_permute2f128_ps(lo, hi, 0x20));
        _mm256_storeu_ps(dst + 2 * x + 8, _mm256_permute2f128_ps(lo, hi, 0x31));
    }
    for (; x < W1; ++x) {
        const float val = src[x];
        dst[2 * x] = val;
        dst[2 * x + 1] = val;
    }
}

__attribute__((target("avx2"), noinline))
void nearest2d_2x2_f32_avx2(const float* in, float* out,
                            int64_t row_begin, int64_t row_end, int64_t W1) {
    const int64_t W2 = 2 * W1;
    for (int64_t r = row_begin; r < row_end; ++r) {
        const float* src = in + r * W1;
        float* dst0 = out + (2 * r) * W2;
        float* dst1 = dst0 + W2;
        int64_t x = 0;
        if (W1 <= 1024) {
            for (; x + 8 <= W1; x += 8) {
                const __m256 v = _mm256_loadu_ps(src + x);
                const __m256 lo = _mm256_unpacklo_ps(v, v);
                const __m256 hi = _mm256_unpackhi_ps(v, v);
                const __m256 o0 = _mm256_permute2f128_ps(lo, hi, 0x20);
                const __m256 o1 = _mm256_permute2f128_ps(lo, hi, 0x31);
                _mm256_storeu_ps(dst0 + 2 * x, o0);
                _mm256_storeu_ps(dst0 + 2 * x + 8, o1);
                _mm256_storeu_ps(dst1 + 2 * x, o0);
                _mm256_storeu_ps(dst1 + 2 * x + 8, o1);
            }
            for (; x < W1; ++x) {
                const float val = src[x];
                dst0[2 * x] = val; dst0[2 * x + 1] = val;
                dst1[2 * x] = val; dst1[2 * x + 1] = val;
            }
        } else {
            for (; x + 8 <= W1; x += 8) {
                const __m256 v = _mm256_loadu_ps(src + x);
                const __m256 lo = _mm256_unpacklo_ps(v, v);
                const __m256 hi = _mm256_unpackhi_ps(v, v);
                _mm256_storeu_ps(dst0 + 2 * x, _mm256_permute2f128_ps(lo, hi, 0x20));
                _mm256_storeu_ps(dst0 + 2 * x + 8, _mm256_permute2f128_ps(lo, hi, 0x31));
            }
            for (; x < W1; ++x) {
                const float val = src[x];
                dst0[2 * x] = val; dst0[2 * x + 1] = val;
            }
            std::memcpy(dst1, dst0, static_cast<size_t>(W2) * sizeof(float));
        }
    }
}

__attribute__((target("avx512f"), noinline))
void nearest_row_stride2_f32_avx512(const float* src, float* dst, int64_t W2) {
    const __m512i idx_even = _mm512_set_epi32(
        30, 28, 26, 24, 22, 20, 18, 16, 14, 12, 10, 8, 6, 4, 2, 0);
    int64_t x = 0;
    for (; x + 16 <= W2; x += 16) {
        const __m512 v0 = _mm512_loadu_ps(src + 2 * x);
        const __m512 v1 = _mm512_loadu_ps(src + 2 * x + 16);
        _mm512_storeu_ps(dst + x, _mm512_permutex2var_ps(v0, idx_even, v1));
    }
    for (; x + 8 <= W2; x += 8) {
        const __m256 v0 = _mm256_loadu_ps(src + 2 * x);
        const __m256 v1 = _mm256_loadu_ps(src + 2 * x + 8);
        const __m256 ev = _mm256_shuffle_ps(v0, v1, 0x88);
        const __m256 ordered = _mm256_castsi256_ps(
            _mm256_permute4x64_epi64(_mm256_castps_si256(ev), 0xD8));
        _mm256_storeu_ps(dst + x, ordered);
    }
    for (; x < W2; ++x) dst[x] = src[2 * x];
}

__attribute__((target("avx2"), noinline))
void nearest_row_stride2_f32_avx2(const float* src, float* dst, int64_t W2) {
    int64_t x = 0;
    for (; x + 8 <= W2; x += 8) {
        const __m256 v0 = _mm256_loadu_ps(src + 2 * x);
        const __m256 v1 = _mm256_loadu_ps(src + 2 * x + 8);
        const __m256 ev = _mm256_shuffle_ps(v0, v1, 0x88);
        const __m256 ordered = _mm256_castsi256_ps(
            _mm256_permute4x64_epi64(_mm256_castps_si256(ev), 0xD8));
        _mm256_storeu_ps(dst + x, ordered);
    }
    for (; x < W2; ++x) dst[x] = src[2 * x];
}
#elif defined(__aarch64__)
inline void nearest_row_2x_f32_neon(const float* src, float* dst, int64_t W1) {
    int64_t x = 0;
    for (; x + 8 <= W1; x += 8) {
        const float32x4_t v0 = vld1q_f32(src + x);
        const float32x4_t v1 = vld1q_f32(src + x + 4);
        vst1q_f32(dst + 2 * x, vzip1q_f32(v0, v0));
        vst1q_f32(dst + 2 * x + 4, vzip2q_f32(v0, v0));
        vst1q_f32(dst + 2 * x + 8, vzip1q_f32(v1, v1));
        vst1q_f32(dst + 2 * x + 12, vzip2q_f32(v1, v1));
    }
    for (; x + 4 <= W1; x += 4) {
        const float32x4_t v0 = vld1q_f32(src + x);
        vst1q_f32(dst + 2 * x, vzip1q_f32(v0, v0));
        vst1q_f32(dst + 2 * x + 4, vzip2q_f32(v0, v0));
    }
    for (; x < W1; ++x) {
        const float val = src[x];
        dst[2 * x] = val;
        dst[2 * x + 1] = val;
    }
}

inline void nearest2d_2x2_f32_neon(const float* in, float* out,
                                   int64_t row_begin, int64_t row_end, int64_t W1) {
    const int64_t W2 = 2 * W1;
    for (int64_t r = row_begin; r < row_end; ++r) {
        const float* src = in + r * W1;
        float* dst0 = out + (2 * r) * W2;
        float* dst1 = dst0 + W2;
        int64_t x = 0;
        if (W1 <= 1024) {
            for (; x + 8 <= W1; x += 8) {
                const float32x4_t v0 = vld1q_f32(src + x);
                const float32x4_t v1 = vld1q_f32(src + x + 4);
                const float32x4_t o0 = vzip1q_f32(v0, v0);
                const float32x4_t o1 = vzip2q_f32(v0, v0);
                const float32x4_t o2 = vzip1q_f32(v1, v1);
                const float32x4_t o3 = vzip2q_f32(v1, v1);
                vst1q_f32(dst0 + 2 * x, o0);
                vst1q_f32(dst0 + 2 * x + 4, o1);
                vst1q_f32(dst0 + 2 * x + 8, o2);
                vst1q_f32(dst0 + 2 * x + 12, o3);
                vst1q_f32(dst1 + 2 * x, o0);
                vst1q_f32(dst1 + 2 * x + 4, o1);
                vst1q_f32(dst1 + 2 * x + 8, o2);
                vst1q_f32(dst1 + 2 * x + 12, o3);
            }
            for (; x + 4 <= W1; x += 4) {
                const float32x4_t v0 = vld1q_f32(src + x);
                const float32x4_t o0 = vzip1q_f32(v0, v0);
                const float32x4_t o1 = vzip2q_f32(v0, v0);
                vst1q_f32(dst0 + 2 * x, o0);
                vst1q_f32(dst0 + 2 * x + 4, o1);
                vst1q_f32(dst1 + 2 * x, o0);
                vst1q_f32(dst1 + 2 * x + 4, o1);
            }
            for (; x < W1; ++x) {
                const float val = src[x];
                dst0[2 * x] = val; dst0[2 * x + 1] = val;
                dst1[2 * x] = val; dst1[2 * x + 1] = val;
            }
        } else {
            nearest_row_2x_f32_neon(src, dst0, W1);
            std::memcpy(dst1, dst0, static_cast<size_t>(W2) * sizeof(float));
        }
    }
}

inline void nearest_row_stride2_f32_neon(const float* src, float* dst, int64_t W2) {
    int64_t x = 0;
    for (; x + 8 <= W2; x += 8) {
        const float32x4_t a0 = vld1q_f32(src + 2 * x);
        const float32x4_t a1 = vld1q_f32(src + 2 * x + 4);
        const float32x4_t a2 = vld1q_f32(src + 2 * x + 8);
        const float32x4_t a3 = vld1q_f32(src + 2 * x + 12);
        vst1q_f32(dst + x, vuzp1q_f32(a0, a1));
        vst1q_f32(dst + x + 4, vuzp1q_f32(a2, a3));
    }
    for (; x + 4 <= W2; x += 4) {
        const float32x4_t a0 = vld1q_f32(src + 2 * x);
        const float32x4_t a1 = vld1q_f32(src + 2 * x + 4);
        vst1q_f32(dst + x, vuzp1q_f32(a0, a1));
    }
    for (; x < W2; ++x) dst[x] = src[2 * x];
}
#endif

// One resampled axis: the source index of every output position, plus the
// shape that index sequence turned out to have.  Nearest never needs a weight,
// so a table of indices is the whole plan; a sequence that is a plain copy or a
// constant run of repeats is recorded as such instead of walked.
struct NearestAxis {
    std::vector<int64_t> map;   // empty when `run` describes the sequence
    int64_t src_size = 0;
    int64_t dst_size = 0;
    int64_t run = 1;            // 1: copy, >1: each source index covers `run`
                                // outputs in order, -2: stride-2 downsample, 0: read `map`
};

inline NearestAxis nearest_axis(float scale, int64_t src_size, int64_t dst_size) {
    NearestAxis ax;
    ax.src_size = src_size;
    ax.dst_size = dst_size;
    if (src_size == dst_size || src_size <= 0) {
        ax.run = 1;
        return ax;
    }
    ax.run = 0;
    ax.map.resize(static_cast<size_t>(dst_size));
    for (int64_t i = 0; i < dst_size; ++i)
        ax.map[i] = nearest_neighbor_compute_source_index(scale, i, src_size);
    if (dst_size > src_size && dst_size % src_size == 0) {
        const int64_t run = dst_size / src_size;
        bool ok = true;
        for (int64_t i = 0; i < src_size && ok; ++i) {
            for (int64_t k = 0; k < run; ++k) {
                if (ax.map[i * run + k] != i) { ok = false; break; }
            }
        }
        if (ok) { ax.run = run; return ax; }
    }
    if (src_size >= 2 * dst_size && dst_size > 0) {
        bool stride2 = true;
        for (int64_t i = 0; i < dst_size; ++i) {
            if (ax.map[i] != 2 * i) { stride2 = false; break; }
        }
        if (stride2) { ax.run = -2; return ax; }
    }
    return ax;
}

// The source index of one output position of an axis.
inline int64_t axis_index(const NearestAxis& ax, int64_t i) {
    if (ax.run == 1) return i;
    if (ax.run == -2) return 2 * i;
    return ax.map[static_cast<size_t>(i)];
}

// One output row from one source row when the axis is the last dimension: the
// row is covered either by a straight copy, by a source element repeated over
// its run of outputs, by stride-2 downsample, or by one indexed load per output element.
template <typename T>
inline void nearest_row(const T* src, T* dst, const NearestAxis& ax) {
    if (ax.run == 1) {
        const int64_t n = ax.src_size;
        if (n <= 64) {
            for (int64_t i = 0; i < n; ++i) dst[i] = src[i];
        } else {
            std::memcpy(dst, src, static_cast<size_t>(n) * sizeof(T));
        }
        return;
    }
    if (ax.run == 2) {
        if constexpr (std::is_same_v<T, float>) {
#if defined(__x86_64__) && (defined(__GNUC__) || defined(__clang__))
            if (upsample_has_avx512()) { nearest_row_2x_f32_avx512(src, dst, ax.src_size); return; }
            if (upsample_has_avx2()) { nearest_row_2x_f32_avx2(src, dst, ax.src_size); return; }
#elif defined(__aarch64__)
            nearest_row_2x_f32_neon(src, dst, ax.src_size); return;
#endif
        }
        for (int64_t i = 0; i < ax.src_size; ++i) {
            const T v = src[i];
            dst[2 * i] = v;
            dst[2 * i + 1] = v;
        }
        return;
    }
    if (ax.run == -2) {
        if constexpr (std::is_same_v<T, float>) {
#if defined(__x86_64__) && (defined(__GNUC__) || defined(__clang__))
            if (upsample_has_avx512()) { nearest_row_stride2_f32_avx512(src, dst, ax.dst_size); return; }
            if (upsample_has_avx2()) { nearest_row_stride2_f32_avx2(src, dst, ax.dst_size); return; }
#elif defined(__aarch64__)
            nearest_row_stride2_f32_neon(src, dst, ax.dst_size); return;
#endif
        }
        for (int64_t i = 0; i < ax.dst_size; ++i) dst[i] = src[2 * i];
        return;
    }
    if (ax.run > 1) {
        const int64_t run = ax.run;
        for (int64_t i = 0; i < ax.src_size; ++i) {
            const T v = src[i];
            T* out = dst + i * run;
            for (int64_t k = 0; k < run; ++k) out[k] = v;
        }
        return;
    }
    const int64_t* map = ax.map.data();
    for (int64_t i = 0; i < ax.dst_size; ++i) dst[i] = src[map[i]];
}

#define UP_DISPATCH(t, ...) \
    switch ((t).dtype()) { \
        case DType::Float32: { using scalar_t = float; using accscalar_t = float; __VA_ARGS__; break; } \
        case DType::Float64: { using scalar_t = double; using accscalar_t = double; __VA_ARGS__; break; } \
        default: TP_THROW(NotImplementedError, "upsample only supports Float32/Float64"); \
    }

} // anonymous namespace

// ---------------------------------------------------------------------------
// ---------------------------------------------------------------------------

Tensor upsample_nearest1d_cpu(const Tensor& self, const std::vector<int64_t>& output_size,
                              std::optional<double> scales) {
    Tensor in = self.is_contiguous() ? self : self.contiguous();
    Tensor result = Tensor::empty(out_shape(in, output_size), in.dtype(), in.device());
    const int64_t N = in.size(0), C = in.size(1);
    const int64_t W1 = in.size(2), W2 = output_size[0];
    if (in.numel() == 0 || W2 == 0) return result;

    const NearestAxis width_axis =
        nearest_axis(compute_scales_value_f(scales, W1, W2), W1, W2);

    UP_DISPATCH(in, {
        const scalar_t* idata = in.data_ptr<scalar_t>();
        scalar_t* odata = result.data_ptr<scalar_t>();
        // One (n, c) row per task: the row walk then costs no index arithmetic
        // beyond the axis plan itself.
        parallel_for(0, N * C, 1, [&](int64_t begin, int64_t end) {
            for (int64_t nc = begin; nc < end; ++nc) {
                nearest_row<scalar_t>(idata + nc * W1, odata + nc * W2,
                                      width_axis);
            }
        });
    });
    return result;
}

Tensor upsample_nearest2d_cpu(const Tensor& self, const std::vector<int64_t>& output_size,
                              std::optional<double> scales_h, std::optional<double> scales_w) {
    if (self.impl()->quantizer()) return quant::resize_cpu(self, output_size, {scales_h, scales_w}, false, false, false);
    // Channels-last frames copy whole channel spans per output pixel; the
    // span is the tier-compiled vectorized dimension (cpu/UpsampleKernels.h).
    // Non-vectorized dtypes keep the NCHW path below.
    if (self.numel() > 0 && output_size.size() >= 2 &&
        output_size[0] > 0 && output_size[1] > 0 &&
        self.is_contiguous(MemoryFormat::ChannelsLast) &&
        (self.dtype() == DType::Float32 || self.dtype() == DType::Float64)) {
        const int64_t N = self.size(0), C = self.size(1);
        const int64_t H1 = self.size(2), W1 = self.size(3);
        const int64_t H2 = output_size[0], W2 = output_size[1];
        Tensor result = Tensor::empty(out_shape(self, output_size), self.dtype(), self.device());
        result = result.as_strided(out_shape(self, output_size),
                                   get_channels_last_strides(out_shape(self, output_size)), 0);
        const double sh = compute_scales_value_f(scales_h, H1, H2);
        const double sw = compute_scales_value_f(scales_w, W1, W2);
        upsample_nearest2d_cl_stub(DeviceType::CPU, self.data_ptr(), result.data_ptr(),
                                   N, C, H1, W1, H2, W2, sh, sw,
                                   static_cast<int>(self.dtype()));
        return result;
    }

    Tensor in = self.is_contiguous() ? self : self.contiguous();
    Tensor result = Tensor::empty(out_shape(in, output_size), in.dtype(), in.device());
    const int64_t N = in.size(0), C = in.size(1);
    const int64_t H1 = in.size(2), W1 = in.size(3);
    const int64_t H2 = output_size[0], W2 = output_size[1];
    if (in.numel() == 0 || H2 == 0 || W2 == 0) return result;

    const NearestAxis width_axis =
        nearest_axis(compute_scales_value_f(scales_w, W1, W2), W1, W2);
    const NearestAxis height_axis =
        nearest_axis(compute_scales_value_f(scales_h, H1, H2), H1, H2);

    if (height_axis.run == 2 && width_axis.run == 2 && in.dtype() == DType::Float32) {
        const float* idata = in.data_ptr<float>();
        float* odata = result.data_ptr<float>();
        const int64_t total_in_rows = N * C * H1;
        const int64_t row_grain = std::max<int64_t>(1, 32768 / std::max<int64_t>(2 * W2, 1));
        auto run_2x2 = [&](int64_t begin, int64_t end) {
#if defined(__x86_64__) && (defined(__GNUC__) || defined(__clang__))
            if (upsample_has_avx512()) {
                nearest2d_2x2_f32_avx512(idata, odata, begin, end, W1);
                return;
            }
            if (upsample_has_avx2()) {
                nearest2d_2x2_f32_avx2(idata, odata, begin, end, W1);
                return;
            }
#elif defined(__aarch64__)
            nearest2d_2x2_f32_neon(idata, odata, begin, end, W1);
            return;
#endif
            for (int64_t r = begin; r < end; ++r) {
                const float* src = idata + r * W1;
                float* dst0 = odata + (2 * r) * W2;
                float* dst1 = dst0 + W2;
                for (int64_t x = 0; x < W1; ++x) {
                    const float v = src[x];
                    dst0[2 * x] = v; dst0[2 * x + 1] = v;
                }
                std::memcpy(dst1, dst0, static_cast<size_t>(W2) * sizeof(float));
            }
        };
        if (total_in_rows * 2 * W2 <= 32768) {
            run_2x2(0, total_in_rows);
        } else {
            parallel_for(0, total_in_rows, row_grain, run_2x2);
        }
        return result;
    }

    UP_DISPATCH(in, {
        const scalar_t* idata = in.data_ptr<scalar_t>();
        scalar_t* odata = result.data_ptr<scalar_t>();
        if (height_axis.run == 2 && width_axis.run == 2) {
            const int64_t total_in_rows = N * C * H1;
            const int64_t row_grain = std::max<int64_t>(1, 32768 / std::max<int64_t>(2 * W2, 1));
            auto run_2x2 = [&](int64_t begin, int64_t end) {
                for (int64_t r = begin; r < end; ++r) {
                    const scalar_t* src = idata + r * W1;
                    scalar_t* dst0 = odata + (2 * r) * W2;
                    scalar_t* dst1 = dst0 + W2;
                    for (int64_t x = 0; x < W1; ++x) {
                        const scalar_t v = src[x];
                        dst0[2 * x] = v; dst0[2 * x + 1] = v;
                    }
                    std::memcpy(dst1, dst0, static_cast<size_t>(W2) * sizeof(scalar_t));
                }
            };
            if (total_in_rows * 2 * W2 <= 32768) {
                run_2x2(0, total_in_rows);
            } else {
                parallel_for(0, total_in_rows, row_grain, run_2x2);
            }
        } else {
            const int64_t total_out_rows = N * C * H2;
            const int64_t row_grain = std::max<int64_t>(1, 32768 / std::max<int64_t>(W2, 1));
            auto run_rows = [&](int64_t begin, int64_t end) {
                int64_t h2 = begin % H2;
                int64_t nc = begin / H2;
                int64_t prev_nc = -1;
                int64_t prev_h1 = -1;
                const scalar_t* prev_out = nullptr;
                for (int64_t idx = begin; idx < end; ++idx) {
                    const int64_t h1 = axis_index(height_axis, h2);
                    scalar_t* out_row = odata + idx * W2;
                    if (nc == prev_nc && h1 == prev_h1 && prev_out != nullptr) {
                        std::memcpy(out_row, prev_out, static_cast<size_t>(W2) * sizeof(scalar_t));
                    } else {
                        nearest_row<scalar_t>(idata + (nc * H1 + h1) * W1, out_row, width_axis);
                        prev_nc = nc;
                        prev_h1 = h1;
                        prev_out = out_row;
                    }
                    if (++h2 == H2) {
                        h2 = 0;
                        ++nc;
                    }
                }
            };
            if (total_out_rows * W2 <= 32768) {
                run_rows(0, total_out_rows);
            } else {
                parallel_for(0, total_out_rows, row_grain, run_rows);
            }
        }
    });
    return result;
}

Tensor upsample_nearest3d_cpu(const Tensor& self, const std::vector<int64_t>& output_size,
                              std::optional<double> scales_d, std::optional<double> scales_h, std::optional<double> scales_w) {
    if (self.impl()->quantizer()) return quant::resize_cpu(self, output_size, {scales_d, scales_h, scales_w}, false, false, false);
    Tensor in = self.is_contiguous() ? self : self.contiguous();
    Tensor result = Tensor::empty(out_shape(in, output_size), in.dtype(), in.device());
    const int64_t N = in.size(0), C = in.size(1);
    const int64_t D1 = in.size(2), H1 = in.size(3), W1 = in.size(4);
    const int64_t D2 = output_size[0], H2 = output_size[1], W2 = output_size[2];
    if (in.numel() == 0) return result;

    const NearestAxis width_axis =
        nearest_axis(compute_scales_value_f(scales_w, W1, W2), W1, W2);
    const NearestAxis height_axis =
        nearest_axis(compute_scales_value_f(scales_h, H1, H2), H1, H2);
    const NearestAxis depth_axis =
        nearest_axis(compute_scales_value_f(scales_d, D1, D2), D1, D2);

    UP_DISPATCH(in, {
        const scalar_t* idata = in.data_ptr<scalar_t>();
        scalar_t* odata = result.data_ptr<scalar_t>();
        // Parallel over (n, c, d2, h2) output rows.  A task decodes the depth
        // and (n, c) of its first row once, then carries them forward, so the
        // run of rows costs one increment and one carry each.
        parallel_for(0, N * C * D2 * H2, 1, [&](int64_t begin, int64_t end) {
            int64_t h2 = begin % H2;
            int64_t outer = begin / H2;
            int64_t d2 = outer % D2;
            int64_t nc = outer / D2;
            for (int64_t idx = begin; idx < end; ++idx) {
                const int64_t d1 = axis_index(depth_axis, d2);
                const int64_t h1 = axis_index(height_axis, h2);
                nearest_row<scalar_t>(idata + ((nc * D1 + d1) * H1 + h1) * W1,
                                      odata + idx * W2, width_axis);
                if (++h2 == H2) {
                    h2 = 0;
                    if (++d2 == D2) {
                        d2 = 0;
                        ++nc;
                    }
                }
            }
        });
    });
    return result;
}

// ---------------------------------------------------------------------------
// UpSampleBilinear2d.cu / UpSampleTrilinear3d.cu *_out_frame
// ---------------------------------------------------------------------------

Tensor upsample_linear1d_cpu(const Tensor& self, const std::vector<int64_t>& output_size,
                             bool align_corners, std::optional<double> scales) {
    Tensor in = self.is_contiguous() ? self : self.contiguous();
    Tensor result = Tensor::empty(out_shape(in, output_size), in.dtype(), in.device());
    const int64_t N = in.size(0), C = in.size(1);
    const int64_t W1 = in.size(2), W2 = output_size[0];
    if (in.numel() == 0 || W2 == 0) return result;

    UP_DISPATCH(in, {
        const scalar_t* idata = in.data_ptr<scalar_t>();
        scalar_t* odata = result.data_ptr<scalar_t>();
        const accscalar_t rwidth = area_pixel_compute_scale_f(W1, W2, align_corners, scales);
        // source index/weights hoisted into shared tables.
        std::vector<int64_t> w1_tab(W2), w1p_tab(W2);
        std::vector<accscalar_t> w1l_tab(W2), w0l_tab(W2);
        for (int64_t w2 = 0; w2 < W2; ++w2) {
            const accscalar_t w1r = area_pixel_compute_source_index_f(rwidth, w2, align_corners, /*cubic=*/false);
            const int64_t w1 = static_cast<int64_t>(w1r);
            w1_tab[w2] = w1;
            w1p_tab[w2] = (w1 < W1 - 1) ? 1 : 0;
            w1l_tab[w2] = w1r - static_cast<accscalar_t>(w1);
            w0l_tab[w2] = static_cast<accscalar_t>(1) - w1l_tab[w2];
        }
        parallel_for(0, N * C, 1, [&](int64_t begin, int64_t end) {
            for (int64_t nc = begin; nc < end; ++nc) {
                const scalar_t* iptr = idata + nc * W1;
                scalar_t* optr = odata + nc * W2;
                for (int64_t w2 = 0; w2 < W2; ++w2) {
                    const int64_t w1 = w1_tab[w2];
                    const accscalar_t val =
                        w0l_tab[w2] * iptr[w1] + w1l_tab[w2] * iptr[w1 + w1p_tab[w2]];
                    optr[w2] = static_cast<scalar_t>(val);
                }
            }
        });
    });
    return result;
}

Tensor upsample_bilinear2d_cpu(const Tensor& self, const std::vector<int64_t>& output_size,
                               bool align_corners, std::optional<double> scales_h, std::optional<double> scales_w) {
    if (self.impl()->quantizer()) return quant::resize_cpu(self, output_size, {scales_h, scales_w}, false, true, align_corners);
    // Channels-last frames blend four channel spans per output pixel with
    // the tier-compiled vectorized dimension (cpu/UpsampleKernels.h); the
    // area-pixel scales come from the same helpers as the NCHW frame, so the
    // per-pixel weights round identically.  Non-vectorized dtypes keep the
    // NCHW path below.
    if (self.numel() > 0 && output_size.size() >= 2 &&
        output_size[0] > 0 && output_size[1] > 0 &&
        self.is_contiguous(MemoryFormat::ChannelsLast) &&
        (self.dtype() == DType::Float32 || self.dtype() == DType::Float64)) {
        const int64_t N = self.size(0), C = self.size(1);
        const int64_t H1 = self.size(2), W1 = self.size(3);
        const int64_t H2 = output_size[0], W2 = output_size[1];
        Tensor result = Tensor::empty(out_shape(self, output_size), self.dtype(), self.device());
        result = result.as_strided(out_shape(self, output_size),
                                   get_channels_last_strides(out_shape(self, output_size)), 0);
        const int dt = static_cast<int>(self.dtype());
        if (self.dtype() == DType::Float32) {
            const float rheight = area_pixel_compute_scale_f(H1, H2, align_corners, scales_h);
            const float rwidth = area_pixel_compute_scale_f(W1, W2, align_corners, scales_w);
            upsample_bilinear2d_cl_stub(DeviceType::CPU, self.data_ptr(), result.data_ptr(),
                                        N, C, H1, W1, H2, W2, align_corners ? 1 : 0,
                                        static_cast<double>(rheight), static_cast<double>(rwidth), dt);
        } else {
            const double rheight = area_pixel_compute_scale_f(H1, H2, align_corners, scales_h);
            const double rwidth = area_pixel_compute_scale_f(W1, W2, align_corners, scales_w);
            upsample_bilinear2d_cl_stub(DeviceType::CPU, self.data_ptr(), result.data_ptr(),
                                        N, C, H1, W1, H2, W2, align_corners ? 1 : 0,
                                        rheight, rwidth, dt);
        }
        return result;
    }

    Tensor in = self.is_contiguous() ? self : self.contiguous();
    Tensor result = Tensor::empty(out_shape(in, output_size), in.dtype(), in.device());
    const int64_t batchsize = in.size(0), channels = in.size(1);
    const int64_t height1 = in.size(2), width1 = in.size(3);
    const int64_t height2 = output_size[0], width2 = output_size[1];
    if (in.numel() == 0 || height2 == 0 || width2 == 0) return result;

    UP_DISPATCH(in, {
        const scalar_t* idata = in.data_ptr<scalar_t>();
        scalar_t* odata = result.data_ptr<scalar_t>();
        const accscalar_t rheight = area_pixel_compute_scale_f(height1, height2, align_corners, scales_h);
        const accscalar_t rwidth = area_pixel_compute_scale_f(width1, width2, align_corners, scales_w);

        // per-column source index/weights depend only on w2, so hoist them
        // into shared tables (read-only, computed once).
        std::vector<int64_t> w1_tab(width2), w1p_tab(width2);
        std::vector<accscalar_t> w1l_tab(width2), w0l_tab(width2);
        for (int64_t w2 = 0; w2 < width2; ++w2) {
            const accscalar_t w1r = area_pixel_compute_source_index_f(rwidth, w2, align_corners, /*cubic=*/false);
            const int64_t w1 = static_cast<int64_t>(w1r);
            w1_tab[w2] = w1;
            w1p_tab[w2] = (w1 < width1 - 1) ? 1 : 0;
            w1l_tab[w2] = w1r - static_cast<accscalar_t>(w1);
            w0l_tab[w2] = static_cast<accscalar_t>(1) - w1l_tab[w2];
        }

        parallel_for(0, batchsize * channels * height2, 1, [&](int64_t begin, int64_t end) {
            for (int64_t idx = begin; idx < end; ++idx) {
                const int64_t h2 = idx % height2;
                const int64_t nc = idx / height2;

                const accscalar_t h1r = area_pixel_compute_source_index_f(rheight, h2, align_corners, /*cubic=*/false);
                const int64_t h1 = static_cast<int64_t>(h1r);
                const int64_t h1p = (h1 < height1 - 1) ? 1 : 0;
                const accscalar_t h1lambda = h1r - static_cast<accscalar_t>(h1);
                const accscalar_t h0lambda = static_cast<accscalar_t>(1) - h1lambda;

                const scalar_t* row0 = idata + nc * height1 * width1 + h1 * width1;
                const scalar_t* row1 = row0 + h1p * width1;
                scalar_t* orow = odata + idx * width2;
                for (int64_t w2 = 0; w2 < width2; ++w2) {
                    const int64_t w1 = w1_tab[w2];
                    const int64_t w1p = w1p_tab[w2];
                    const accscalar_t w1lambda = w1l_tab[w2];
                    const accscalar_t w0lambda = w0l_tab[w2];
                    const accscalar_t val = h0lambda *
                            (w0lambda * row0[w1] + w1lambda * row0[w1 + w1p]) +
                        h1lambda *
                            (w0lambda * row1[w1] + w1lambda * row1[w1 + w1p]);
                    orow[w2] = static_cast<scalar_t>(val);
                }
            }
        });
    });
    return result;
}

Tensor upsample_trilinear3d_cpu(const Tensor& self, const std::vector<int64_t>& output_size,
                                bool align_corners, std::optional<double> scales_d,
                                std::optional<double> scales_h, std::optional<double> scales_w) {
    Tensor in = self.is_contiguous() ? self : self.contiguous();
    Tensor result = Tensor::empty(out_shape(in, output_size), in.dtype(), in.device());
    const int64_t batchsize = in.size(0), channels = in.size(1);
    const int64_t depth1 = in.size(2), height1 = in.size(3), width1 = in.size(4);
    const int64_t depth2 = output_size[0], height2 = output_size[1], width2 = output_size[2];
    if (in.numel() == 0) return result;

    UP_DISPATCH(in, {
        const scalar_t* idata = in.data_ptr<scalar_t>();
        scalar_t* odata = result.data_ptr<scalar_t>();
        const accscalar_t rdepth = area_pixel_compute_scale<accscalar_t>(depth1, depth2, align_corners, scales_d);
        const accscalar_t rheight = area_pixel_compute_scale<accscalar_t>(height1, height2, align_corners, scales_h);
        const accscalar_t rwidth = area_pixel_compute_scale<accscalar_t>(width1, width2, align_corners, scales_w);

        // per-column weights hoisted into a shared table.
        std::vector<int64_t> w1_tab(width2), w1p_tab(width2);
        std::vector<accscalar_t> w1l_tab(width2), w0l_tab(width2);
        for (int64_t w2 = 0; w2 < width2; ++w2) {
            const accscalar_t w1r = area_pixel_compute_source_index<accscalar_t>(rwidth, w2, align_corners, false);
            const int64_t w1 = static_cast<int64_t>(w1r);
            w1_tab[w2] = w1;
            w1p_tab[w2] = (w1 < width1 - 1) ? 1 : 0;
            w1l_tab[w2] = w1r - static_cast<accscalar_t>(w1);
            w0l_tab[w2] = static_cast<accscalar_t>(1) - w1l_tab[w2];
        }

        parallel_for(0, batchsize * channels * depth2 * height2, 1, [&](int64_t begin, int64_t end) {
            for (int64_t idx = begin; idx < end; ++idx) {
                const int64_t h2 = idx % height2;
                const int64_t t2 = (idx / height2) % depth2;
                const int64_t nc = idx / (height2 * depth2);

                const accscalar_t t1r = area_pixel_compute_source_index<accscalar_t>(rdepth, t2, align_corners, false);
                const int64_t t1 = static_cast<int64_t>(t1r);
                const int64_t t1p = (t1 < depth1 - 1) ? 1 : 0;
                const accscalar_t t1lambda = t1r - static_cast<accscalar_t>(t1);
                const accscalar_t t0lambda = static_cast<accscalar_t>(1) - t1lambda;

                const accscalar_t h1r = area_pixel_compute_source_index<accscalar_t>(rheight, h2, align_corners, false);
                const int64_t h1 = static_cast<int64_t>(h1r);
                const int64_t h1p = (h1 < height1 - 1) ? 1 : 0;
                const accscalar_t h1lambda = h1r - static_cast<accscalar_t>(h1);
                const accscalar_t h0lambda = static_cast<accscalar_t>(1) - h1lambda;

                const scalar_t* vol = idata + nc * depth1 * height1 * width1;
                const scalar_t* s00 = vol + (t1 * height1 + h1) * width1;
                const scalar_t* s01 = s00 + h1p * width1;
                const scalar_t* s10 = s00 + t1p * height1 * width1;
                const scalar_t* s11 = s10 + h1p * width1;
                scalar_t* orow = odata + idx * width2;
                for (int64_t w2 = 0; w2 < width2; ++w2) {
                    const int64_t w1 = w1_tab[w2];
                    const int64_t w1p = w1p_tab[w2];
                    const accscalar_t w1lambda = w1l_tab[w2];
                    const accscalar_t w0lambda = w0l_tab[w2];
                    const accscalar_t val = t0lambda *
                            (h0lambda * (w0lambda * s00[w1] + w1lambda * s00[w1 + w1p]) +
                             h1lambda * (w0lambda * s01[w1] + w1lambda * s01[w1 + w1p])) +
                        t1lambda *
                            (h0lambda * (w0lambda * s10[w1] + w1lambda * s10[w1 + w1p]) +
                             h1lambda * (w0lambda * s11[w1] + w1lambda * s11[w1 + w1p]));
                    orow[w2] = static_cast<scalar_t>(val);
                }
            }
        });
    });
    return result;
}

// ---------------------------------------------------------------------------
// Separable bicubic 2d helpers (vertical 4-row blend vectorized for f32).
// ---------------------------------------------------------------------------

#if defined(__x86_64__) && (defined(__GNUC__) || defined(__clang__))
inline bool bicubic_cpu_has_avx2_fma() {
    static const bool supported =
        __builtin_cpu_supports("avx2") != 0 &&
        __builtin_cpu_supports("fma") != 0;
    return supported;
}

__attribute__((target("avx2,fma"), noinline))
void bicubic_vert_f32_avx2(const float* r0, const float* r1,
                           const float* r2, const float* r3,
                           float w0, float w1, float w2, float w3,
                           float* dst, int64_t n) {
    const __m256 vw0 = _mm256_set1_ps(w0);
    const __m256 vw1 = _mm256_set1_ps(w1);
    const __m256 vw2 = _mm256_set1_ps(w2);
    const __m256 vw3 = _mm256_set1_ps(w3);
    int64_t x = 0;
    for (; x + 16 <= n; x += 16) {
        __m256 a0 = _mm256_mul_ps(_mm256_loadu_ps(r0 + x), vw0);
        __m256 a1 = _mm256_mul_ps(_mm256_loadu_ps(r0 + x + 8), vw0);
        a0 = _mm256_fmadd_ps(_mm256_loadu_ps(r1 + x), vw1, a0);
        a1 = _mm256_fmadd_ps(_mm256_loadu_ps(r1 + x + 8), vw1, a1);
        a0 = _mm256_fmadd_ps(_mm256_loadu_ps(r2 + x), vw2, a0);
        a1 = _mm256_fmadd_ps(_mm256_loadu_ps(r2 + x + 8), vw2, a1);
        a0 = _mm256_fmadd_ps(_mm256_loadu_ps(r3 + x), vw3, a0);
        a1 = _mm256_fmadd_ps(_mm256_loadu_ps(r3 + x + 8), vw3, a1);
        _mm256_storeu_ps(dst + x, a0);
        _mm256_storeu_ps(dst + x + 8, a1);
    }
    for (; x + 8 <= n; x += 8) {
        __m256 a0 = _mm256_mul_ps(_mm256_loadu_ps(r0 + x), vw0);
        a0 = _mm256_fmadd_ps(_mm256_loadu_ps(r1 + x), vw1, a0);
        a0 = _mm256_fmadd_ps(_mm256_loadu_ps(r2 + x), vw2, a0);
        a0 = _mm256_fmadd_ps(_mm256_loadu_ps(r3 + x), vw3, a0);
        _mm256_storeu_ps(dst + x, a0);
    }
    for (; x < n; ++x) {
        dst[x] = r0[x] * w0 + r1[x] * w1 + r2[x] * w2 + r3[x] * w3;
    }
}
#elif defined(__aarch64__)
inline void bicubic_vert_f32_neon(const float* r0, const float* r1,
                                  const float* r2, const float* r3,
                                  float w0, float w1, float w2, float w3,
                                  float* dst, int64_t n) {
    const float32x4_t vw0 = vdupq_n_f32(w0);
    const float32x4_t vw1 = vdupq_n_f32(w1);
    const float32x4_t vw2 = vdupq_n_f32(w2);
    const float32x4_t vw3 = vdupq_n_f32(w3);
    int64_t x = 0;
    for (; x + 8 <= n; x += 8) {
        float32x4_t a0 = vmulq_f32(vld1q_f32(r0 + x), vw0);
        float32x4_t a1 = vmulq_f32(vld1q_f32(r0 + x + 4), vw0);
        a0 = vfmaq_f32(a0, vld1q_f32(r1 + x), vw1);
        a1 = vfmaq_f32(a1, vld1q_f32(r1 + x + 4), vw1);
        a0 = vfmaq_f32(a0, vld1q_f32(r2 + x), vw2);
        a1 = vfmaq_f32(a1, vld1q_f32(r2 + x + 4), vw2);
        a0 = vfmaq_f32(a0, vld1q_f32(r3 + x), vw3);
        a1 = vfmaq_f32(a1, vld1q_f32(r3 + x + 4), vw3);
        vst1q_f32(dst + x, a0);
        vst1q_f32(dst + x + 4, a1);
    }
    for (; x + 4 <= n; x += 4) {
        float32x4_t a0 = vmulq_f32(vld1q_f32(r0 + x), vw0);
        a0 = vfmaq_f32(a0, vld1q_f32(r1 + x), vw1);
        a0 = vfmaq_f32(a0, vld1q_f32(r2 + x), vw2);
        a0 = vfmaq_f32(a0, vld1q_f32(r3 + x), vw3);
        vst1q_f32(dst + x, a0);
    }
    for (; x < n; ++x) {
        dst[x] = r0[x] * w0 + r1[x] * w1 + r2[x] * w2 + r3[x] * w3;
    }
}
#endif

template <typename scalar_t, typename accscalar_t>
inline void bicubic_vert_row(const accscalar_t* r0, const accscalar_t* r1,
                             const accscalar_t* r2, const accscalar_t* r3,
                             accscalar_t w0, accscalar_t w1,
                             accscalar_t w2, accscalar_t w3,
                             scalar_t* dst, int64_t n) {
    if constexpr (std::is_same_v<scalar_t, float> &&
                  std::is_same_v<accscalar_t, float>) {
#if defined(__x86_64__) && (defined(__GNUC__) || defined(__clang__))
        if (bicubic_cpu_has_avx2_fma()) {
            bicubic_vert_f32_avx2(r0, r1, r2, r3, w0, w1, w2, w3, dst, n);
            return;
        }
#elif defined(__aarch64__)
        bicubic_vert_f32_neon(r0, r1, r2, r3, w0, w1, w2, w3, dst, n);
        return;
#endif
    }
    for (int64_t x = 0; x < n; ++x) {
        dst[x] = static_cast<scalar_t>(
            r0[x] * w0 + r1[x] * w1 + r2[x] * w2 + r3[x] * w3);
    }
}

Tensor upsample_bicubic2d_cpu(const Tensor& self, const std::vector<int64_t>& output_size,
                              bool align_corners, std::optional<double> scales_h, std::optional<double> scales_w) {
    Tensor in = self.is_contiguous() ? self : self.contiguous();
    Tensor result = Tensor::empty(out_shape(in, output_size), in.dtype(), in.device());
    const int64_t batchsize = in.size(0), channels = in.size(1);
    const int64_t input_height = in.size(2), input_width = in.size(3);
    const int64_t output_height = output_size[0], output_width = output_size[1];
    if (in.numel() == 0 || result.numel() == 0) return result;

    if (input_height == output_height && input_width == output_width) {
        const size_t nbytes = static_cast<size_t>(in.numel()) * elementSize(in.dtype());
        const char* src = static_cast<const char*>(in.data_ptr());
        char* dst = static_cast<char*>(result.data_ptr());
        parallel_for(0, static_cast<int64_t>(nbytes), 131072, [&](int64_t b, int64_t e) {
            std::memcpy(dst + b, src + b, static_cast<size_t>(e - b));
        });
        return result;
    }

    UP_DISPATCH(in, {
        const scalar_t* idata = in.data_ptr<scalar_t>();
        scalar_t* odata = result.data_ptr<scalar_t>();
        const accscalar_t height_scale = area_pixel_compute_scale_f(input_height, output_height, align_corners, scales_h);
        const accscalar_t width_scale = area_pixel_compute_scale_f(input_width, output_width, align_corners, scales_w);

        // Precompute horizontal and vertical 4-tap indices & cubic weights once.
        std::vector<int64_t> x_idx(static_cast<size_t>(output_width) * 4);
        std::vector<accscalar_t> x_w(static_cast<size_t>(output_width) * 4);
        int64_t interior_x_begin = output_width;
        int64_t interior_x_end = 0;
        std::vector<int64_t> x_base(static_cast<size_t>(output_width));
        for (int64_t ox = 0; ox < output_width; ++ox) {
            const accscalar_t real_x = area_pixel_compute_source_index_f(width_scale, ox, align_corners, /*cubic=*/true);
            const int64_t in_x = static_cast<int64_t>(std::floor(real_x));
            const accscalar_t t_x = real_x - static_cast<accscalar_t>(in_x);
            accscalar_t c[4];
            get_cubic_upsample_coefficients<accscalar_t>(c, t_x);
            const size_t o4 = static_cast<size_t>(ox) * 4;
            x_idx[o4 + 0] = std::clamp<int64_t>(in_x - 1, 0, input_width - 1);
            x_idx[o4 + 1] = std::clamp<int64_t>(in_x + 0, 0, input_width - 1);
            x_idx[o4 + 2] = std::clamp<int64_t>(in_x + 1, 0, input_width - 1);
            x_idx[o4 + 3] = std::clamp<int64_t>(in_x + 2, 0, input_width - 1);
            x_w[o4 + 0] = c[0];
            x_w[o4 + 1] = c[1];
            x_w[o4 + 2] = c[2];
            x_w[o4 + 3] = c[3];
            x_base[static_cast<size_t>(ox)] = in_x - 1;
            if (in_x >= 1 && in_x + 2 < input_width) {
                if (ox < interior_x_begin) interior_x_begin = ox;
                if (ox + 1 > interior_x_end) interior_x_end = ox + 1;
            }
        }
        // Ensure interior range is contiguous without any out-of-bounds points.
        bool interior_contiguous = interior_x_begin < interior_x_end;
        if (interior_contiguous) {
            for (int64_t ox = interior_x_begin; ox < interior_x_end; ++ox) {
                const int64_t b = x_base[static_cast<size_t>(ox)];
                if (b < 0 || b + 3 >= input_width) {
                    interior_contiguous = false;
                    break;
                }
            }
        }
        if (!interior_contiguous) {
            interior_x_begin = output_width;
            interior_x_end = output_width;
        }

        std::vector<int64_t> y_idx(static_cast<size_t>(output_height) * 4);
        std::vector<accscalar_t> y_w(static_cast<size_t>(output_height) * 4);
        for (int64_t oy = 0; oy < output_height; ++oy) {
            const accscalar_t real_y = area_pixel_compute_source_index_f(height_scale, oy, align_corners, /*cubic=*/true);
            const int64_t in_y = static_cast<int64_t>(std::floor(real_y));
            const accscalar_t t_y = real_y - static_cast<accscalar_t>(in_y);
            accscalar_t c[4];
            get_cubic_upsample_coefficients<accscalar_t>(c, t_y);
            const size_t o4 = static_cast<size_t>(oy) * 4;
            y_idx[o4 + 0] = std::clamp<int64_t>(in_y - 1, 0, input_height - 1);
            y_idx[o4 + 1] = std::clamp<int64_t>(in_y + 0, 0, input_height - 1);
            y_idx[o4 + 2] = std::clamp<int64_t>(in_y + 1, 0, input_height - 1);
            y_idx[o4 + 3] = std::clamp<int64_t>(in_y + 2, 0, input_height - 1);
            y_w[o4 + 0] = c[0];
            y_w[o4 + 1] = c[1];
            y_w[o4 + 2] = c[2];
            y_w[o4 + 3] = c[3];
        }

        const int64_t* xi = x_idx.data();
        const accscalar_t* xw = x_w.data();
        const int64_t* xb = x_base.data();
        const int64_t* yi = y_idx.data();
        const accscalar_t* yw = y_w.data();

        auto horiz_row = [&](const scalar_t* irow, accscalar_t* dst) {
            for (int64_t ox = 0; ox < interior_x_begin; ++ox) {
                const size_t o4 = static_cast<size_t>(ox) * 4;
                dst[ox] =
                    static_cast<accscalar_t>(irow[xi[o4 + 0]]) * xw[o4 + 0] +
                    static_cast<accscalar_t>(irow[xi[o4 + 1]]) * xw[o4 + 1] +
                    static_cast<accscalar_t>(irow[xi[o4 + 2]]) * xw[o4 + 2] +
                    static_cast<accscalar_t>(irow[xi[o4 + 3]]) * xw[o4 + 3];
            }
            for (int64_t ox = interior_x_begin; ox < interior_x_end; ++ox) {
                const scalar_t* p = irow + xb[ox];
                const accscalar_t* w = xw + static_cast<size_t>(ox) * 4;
                dst[ox] =
                    static_cast<accscalar_t>(p[0]) * w[0] +
                    static_cast<accscalar_t>(p[1]) * w[1] +
                    static_cast<accscalar_t>(p[2]) * w[2] +
                    static_cast<accscalar_t>(p[3]) * w[3];
            }
            for (int64_t ox = interior_x_end; ox < output_width; ++ox) {
                const size_t o4 = static_cast<size_t>(ox) * 4;
                dst[ox] =
                    static_cast<accscalar_t>(irow[xi[o4 + 0]]) * xw[o4 + 0] +
                    static_cast<accscalar_t>(irow[xi[o4 + 1]]) * xw[o4 + 1] +
                    static_cast<accscalar_t>(irow[xi[o4 + 2]]) * xw[o4 + 2] +
                    static_cast<accscalar_t>(irow[xi[o4 + 3]]) * xw[o4 + 3];
            }
        };

        const int64_t total_planes = batchsize * channels;
        const int64_t plane_tmp_elems = input_height * output_width;
        const int64_t nthreads = std::max<int64_t>(1, get_num_threads());
        // Separable 2-pass per plane avoids 4x redundant horizontal work when
        // upsampling and keeps the intermediate buffer cache-resident.
        if (total_planes >= nthreads && plane_tmp_elems <= 262144 &&
            output_height * 2 >= input_height) {
            const int64_t in_plane_stride = input_height * input_width;
            const int64_t out_plane_stride = output_height * output_width;
            parallel_for(0, total_planes, 1, [&](int64_t begin, int64_t end) {
                std::vector<accscalar_t> tmp(static_cast<size_t>(plane_tmp_elems));
                accscalar_t* tdata = tmp.data();
                for (int64_t nc = begin; nc < end; ++nc) {
                    const scalar_t* plane = idata + nc * in_plane_stride;
                    scalar_t* oplane = odata + nc * out_plane_stride;
                    for (int64_t iy = 0; iy < input_height; ++iy) {
                        horiz_row(plane + iy * input_width, tdata + iy * output_width);
                    }
                    for (int64_t oy = 0; oy < output_height; ++oy) {
                        const size_t o4 = static_cast<size_t>(oy) * 4;
                        bicubic_vert_row<scalar_t, accscalar_t>(
                            tdata + yi[o4 + 0] * output_width,
                            tdata + yi[o4 + 1] * output_width,
                            tdata + yi[o4 + 2] * output_width,
                            tdata + yi[o4 + 3] * output_width,
                            yw[o4 + 0], yw[o4 + 1], yw[o4 + 2], yw[o4 + 3],
                            oplane + oy * output_width, output_width);
                    }
                }
            });
        } else {
            // Parallel over (n, c, output_y) rows with precomputed tables and
            // 4-row cache inside each chunk.
            const int64_t in_plane_stride = input_height * input_width;
            parallel_for(0, total_planes * output_height, 1, [&](int64_t begin, int64_t end) {
                std::vector<accscalar_t> rbuf(static_cast<size_t>(output_width) * 4);
                accscalar_t* r0 = rbuf.data();
                accscalar_t* r1 = r0 + output_width;
                accscalar_t* r2 = r1 + output_width;
                accscalar_t* r3 = r2 + output_width;
                for (int64_t idx = begin; idx < end; ++idx) {
                    const int64_t oy = idx % output_height;
                    const int64_t nc = idx / output_height;
                    const scalar_t* plane = idata + nc * in_plane_stride;
                    scalar_t* orow = odata + idx * output_width;
                    const size_t o4 = static_cast<size_t>(oy) * 4;
                    horiz_row(plane + yi[o4 + 0] * input_width, r0);
                    horiz_row(plane + yi[o4 + 1] * input_width, r1);
                    horiz_row(plane + yi[o4 + 2] * input_width, r2);
                    horiz_row(plane + yi[o4 + 3] * input_width, r3);
                    bicubic_vert_row<scalar_t, accscalar_t>(
                        r0, r1, r2, r3,
                        yw[o4 + 0], yw[o4 + 1], yw[o4 + 2], yw[o4 + 3],
                        orow, output_width);
                }
            });
        }
    });
    return result;
}

// ---------------------------------------------------------------------------
// *_backward_out_frame (gather formulation, race free)
// ---------------------------------------------------------------------------

Tensor upsample_nearest1d_backward_cpu(const Tensor& grad_output, const std::vector<int64_t>& output_size,
                                       const std::vector<int64_t>& input_size, std::optional<double> scales) {
    // "src" = output pixels, "dst" = input pixels; every input pixel gathers
    // the outputs that map onto it (race free, plain assignment).
    Tensor go = grad_output.is_contiguous() ? grad_output : grad_output.contiguous();
    Tensor grad_input = Tensor::zeros(grad_input_shape(go, input_size), go.dtype(), go.device());
    const int64_t dim_b = go.size(0), dim_c = go.size(1);
    const int64_t src_dim_w = output_size[output_size.size() - 1];  // W2
    // input_size may carry the full tensor rank; W is the last entry.
    const int64_t dst_dim_w = input_size[input_size.size() - 1];    // W1
    if (go.numel() == 0 || src_dim_w == 0 || dst_dim_w == 0) return grad_input;
    const int64_t src_c_stride = src_dim_w;

    UP_DISPATCH(go, {
        const scalar_t* grad_o = go.data_ptr<scalar_t>();
        scalar_t* grad_i = grad_input.data_ptr<scalar_t>();
        // the backward index math needs the output/input ratio (src = output
        // pixels, dst = input pixels here).
        const float width_scale = compute_scales_value_backwards_f(scales, src_dim_w, dst_dim_w);
        parallel_for(0, dim_c * dst_dim_w, 1, [&](int64_t begin, int64_t end) {
            for (int64_t dst_idx = begin; dst_idx < end; ++dst_idx) {
                const int64_t c = dst_idx / dst_dim_w;
                const int64_t dst_x = dst_idx % dst_dim_w;
                // note that we do not want to clamp src_x to src_dim_w,
                // since we might intentionally want to skip in case of
                // scale_factor < 1.0
                const int src_x = (src_dim_w == dst_dim_w)
                    ? static_cast<int>(dst_x)
                    : nearest_neighbor_bw_compute_source_index(width_scale, static_cast<int>(dst_x), static_cast<int>(src_dim_w));
                const int src_x_up = (src_dim_w == dst_dim_w)
                    ? static_cast<int>(dst_x + 1)
                    : nearest_neighbor_bw_compute_source_index(width_scale, static_cast<int>(dst_x + 1), static_cast<int>(src_dim_w));

                for (int64_t b = 0; b < dim_b; ++b) {
                    accscalar_t grad = 0;
                    for (int x = src_x; x < src_x_up; ++x) {
                        grad += grad_o[b * dim_c * src_c_stride + c * src_c_stride + x];
                    }
                    grad_i[dst_idx + b * dim_c * dst_dim_w] = static_cast<scalar_t>(grad);
                }
            }
        });
    });
    return grad_input;
}

Tensor upsample_nearest2d_backward_cpu(const Tensor& grad_output, const std::vector<int64_t>& output_size,
                                       const std::vector<int64_t>& input_size, std::optional<double> scales_h, std::optional<double> scales_w) {
    Tensor go = grad_output.is_contiguous() ? grad_output : grad_output.contiguous();
    Tensor grad_input = Tensor::zeros(grad_input_shape(go, input_size), go.dtype(), go.device());
    const int64_t dim_b = go.size(0), dim_c = go.size(1);
    const int64_t src_dim_h = output_size[output_size.size() - 2],
                  src_dim_w = output_size[output_size.size() - 1];  // H2, W2
    // input_size may carry the full tensor rank; H/W are the trailing entries.
    const int64_t dst_dim_h = input_size[input_size.size() - 2],
                  dst_dim_w = input_size[input_size.size() - 1];    // H1, W1
    if (go.numel() == 0 || src_dim_h * src_dim_w == 0 || dst_dim_h * dst_dim_w == 0) return grad_input;
    const int64_t dst_c_stride = dst_dim_h * dst_dim_w;
    const int64_t src_c_stride = src_dim_h * src_dim_w;

    UP_DISPATCH(go, {
        const scalar_t* grad_o = go.data_ptr<scalar_t>();
        scalar_t* grad_i = grad_input.data_ptr<scalar_t>();
        const float height_scale = compute_scales_value_backwards_f(scales_h, src_dim_h, dst_dim_h);
        const float width_scale = compute_scales_value_backwards_f(scales_w, src_dim_w, dst_dim_w);

        // Per-column gather ranges depend only on dst_x: shared tables.
        // (Not clamped to src_dim_w on purpose: scale_factor < 1.0 may skip.)
        std::vector<int> sx_tab(dst_dim_w), sx_up_tab(dst_dim_w);
        for (int64_t dst_x = 0; dst_x < dst_dim_w; ++dst_x) {
            if (src_dim_w == dst_dim_w) {
                sx_tab[dst_x] = static_cast<int>(dst_x);
                sx_up_tab[dst_x] = static_cast<int>(dst_x + 1);
            } else {
                sx_tab[dst_x] = nearest_neighbor_bw_compute_source_index(width_scale, static_cast<int>(dst_x), static_cast<int>(src_dim_w));
                sx_up_tab[dst_x] = nearest_neighbor_bw_compute_source_index(width_scale, static_cast<int>(dst_x + 1), static_cast<int>(src_dim_w));
            }
        }

        // Gather into grad_input: parallel over (b, c) planes (race free).
        parallel_for(0, dim_b * dim_c, 1, [&](int64_t begin, int64_t end) {
            for (int64_t bc = begin; bc < end; ++bc) {
                const scalar_t* go_base = grad_o + bc * src_c_stride;
                scalar_t* gi_base = grad_i + bc * dst_c_stride;
                for (int64_t dst_y = 0; dst_y < dst_dim_h; ++dst_y) {
                    // note that we do not want to clamp src_y to src_dim_y,
                    // since we might intentionally want to skip in case of
                    // scale_factor < 1.0
                    const int src_y = (src_dim_h == dst_dim_h)
                        ? static_cast<int>(dst_y)
                        : nearest_neighbor_bw_compute_source_index(height_scale, static_cast<int>(dst_y), static_cast<int>(src_dim_h));
                    const int src_y_up = (src_dim_h == dst_dim_h)
                        ? static_cast<int>(dst_y + 1)
                        : nearest_neighbor_bw_compute_source_index(height_scale, static_cast<int>(dst_y + 1), static_cast<int>(src_dim_h));
                    scalar_t* gi_row = gi_base + dst_y * dst_dim_w;
                    for (int64_t dst_x = 0; dst_x < dst_dim_w; ++dst_x) {
                        const int src_x = sx_tab[dst_x];
                        const int src_x_up = sx_up_tab[dst_x];
                        accscalar_t grad = 0;
                        for (int y = src_y; y < src_y_up; ++y) {
                            const scalar_t* go_row = go_base + y * src_dim_w;
                            for (int x = src_x; x < src_x_up; ++x) grad += go_row[x];
                        }
                        gi_row[dst_x] = static_cast<scalar_t>(grad);
                    }
                }
            }
        });
    });
    return grad_input;
}

Tensor upsample_nearest3d_backward_cpu(const Tensor& grad_output, const std::vector<int64_t>& output_size,
                                       const std::vector<int64_t>& input_size, std::optional<double> scales_d,
                                       std::optional<double> scales_h, std::optional<double> scales_w) {
    Tensor go = grad_output.is_contiguous() ? grad_output : grad_output.contiguous();
    Tensor grad_input = Tensor::zeros(grad_input_shape(go, input_size), go.dtype(), go.device());
    const int64_t dim_b = go.size(0), dim_c = go.size(1);
    const int64_t src_dim_d = output_size[output_size.size() - 3],
                  src_dim_h = output_size[output_size.size() - 2],
                  src_dim_w = output_size[output_size.size() - 1];
    // input_size may carry the full tensor rank; D/H/W are the trailing entries.
    const int64_t dst_dim_d = input_size[input_size.size() - 3],
                  dst_dim_h = input_size[input_size.size() - 2],
                  dst_dim_w = input_size[input_size.size() - 1];
    if (go.numel() == 0) return grad_input;
    if (src_dim_d * src_dim_h * src_dim_w == 0 || dst_dim_d * dst_dim_h * dst_dim_w == 0) return grad_input;
    const int64_t dst_c_stride = dst_dim_d * dst_dim_h * dst_dim_w;
    const int64_t src_c_stride = src_dim_d * src_dim_h * src_dim_w;

    UP_DISPATCH(go, {
        const scalar_t* grad_o = go.data_ptr<scalar_t>();
        scalar_t* grad_i = grad_input.data_ptr<scalar_t>();
        const float depth_scale = compute_scales_value_backwards_f(scales_d, src_dim_d, dst_dim_d);
        const float height_scale = compute_scales_value_backwards_f(scales_h, src_dim_h, dst_dim_h);
        const float width_scale = compute_scales_value_backwards_f(scales_w, src_dim_w, dst_dim_w);
        parallel_for(0, dim_c * dst_c_stride, 1, [&](int64_t begin, int64_t end) {
            for (int64_t dst_idx = begin; dst_idx < end; ++dst_idx) {
                const int64_t c = (dst_idx / dst_c_stride) % dim_c;
                const int64_t dst_t = (dst_idx / (dst_dim_h * dst_dim_w)) % dst_dim_d;
                const int64_t dst_y = (dst_idx / dst_dim_w) % dst_dim_h;
                const int64_t dst_x = dst_idx % dst_dim_w;
                const int src_t = (src_dim_d == dst_dim_d)
                    ? static_cast<int>(dst_t)
                    : nearest_neighbor_bw_compute_source_index(depth_scale, static_cast<int>(dst_t), static_cast<int>(src_dim_d));
                const int src_t_up = (src_dim_d == dst_dim_d)
                    ? static_cast<int>(dst_t + 1)
                    : nearest_neighbor_bw_compute_source_index(depth_scale, static_cast<int>(dst_t + 1), static_cast<int>(src_dim_d));
                const int src_y = (src_dim_h == dst_dim_h)
                    ? static_cast<int>(dst_y)
                    : nearest_neighbor_bw_compute_source_index(height_scale, static_cast<int>(dst_y), static_cast<int>(src_dim_h));
                const int src_y_up = (src_dim_h == dst_dim_h)
                    ? static_cast<int>(dst_y + 1)
                    : nearest_neighbor_bw_compute_source_index(height_scale, static_cast<int>(dst_y + 1), static_cast<int>(src_dim_h));
                const int src_x = (src_dim_w == dst_dim_w)
                    ? static_cast<int>(dst_x)
                    : nearest_neighbor_bw_compute_source_index(width_scale, static_cast<int>(dst_x), static_cast<int>(src_dim_w));
                const int src_x_up = (src_dim_w == dst_dim_w)
                    ? static_cast<int>(dst_x + 1)
                    : nearest_neighbor_bw_compute_source_index(width_scale, static_cast<int>(dst_x + 1), static_cast<int>(src_dim_w));

                for (int64_t b = 0; b < dim_b; ++b) {
                    accscalar_t grad = 0;
                    for (int t = src_t; t < src_t_up; ++t) {
                        for (int y = src_y; y < src_y_up; ++y) {
                            for (int x = src_x; x < src_x_up; ++x) {
                                grad += grad_o[((b * dim_c + c) * src_dim_d + t) * (src_dim_h * src_dim_w) + y * src_dim_w + x];
                            }
                        }
                    }
                    grad_i[dst_idx + b * dim_c * dst_c_stride] = static_cast<scalar_t>(grad);
                }
            }
        });
    });
    return grad_input;
}

// ---------------------------------------------------------------------------
// UpSampleTrilinear3d.cu *_backward_out_frame (scatter formulation with
// atomicAdd on CUDA; serial accumulation here preserves the same semantics).
// ---------------------------------------------------------------------------

Tensor upsample_linear1d_backward_cpu(const Tensor& grad_output, const std::vector<int64_t>& output_size,
                                      const std::vector<int64_t>& input_size, bool align_corners,
                                      std::optional<double> scales) {
    Tensor go = grad_output.is_contiguous() ? grad_output : grad_output.contiguous();
    Tensor grad_input = Tensor::zeros(grad_input_shape(go, input_size), go.dtype(), go.device());
    const int64_t N = go.size(0), C = go.size(1);
    const int64_t W2 = output_size[output_size.size() - 1],
                  W1 = input_size[input_size.size() - 1];
    if (go.numel() == 0 || W2 == 0 || W1 == 0) return grad_input;

    UP_DISPATCH(go, {
        const scalar_t* odata = go.data_ptr<scalar_t>();
        scalar_t* idata = grad_input.data_ptr<scalar_t>();
        const accscalar_t rwidth = area_pixel_compute_scale_f(W1, W2, align_corners, scales);
        std::vector<int64_t> w1_tab(W2), w1p_tab(W2);
        std::vector<accscalar_t> w1l_tab(W2), w0l_tab(W2);
        for (int64_t w2 = 0; w2 < W2; ++w2) {
            const accscalar_t w1r = area_pixel_compute_source_index_f(rwidth, w2, align_corners, /*cubic=*/false);
            const int64_t w1 = static_cast<int64_t>(w1r);
            w1_tab[w2] = w1;
            w1p_tab[w2] = (w1 < W1 - 1) ? 1 : 0;
            w1l_tab[w2] = w1r - static_cast<accscalar_t>(w1);
            w0l_tab[w2] = static_cast<accscalar_t>(1) - w1l_tab[w2];
        }
        // Scatter: parallel over (n, c) planes (race free).
        parallel_for(0, N * C, 1, [&](int64_t begin, int64_t end) {
            for (int64_t nc = begin; nc < end; ++nc) {
                const scalar_t* optr = odata + nc * W2;
                scalar_t* iptr = idata + nc * W1;
                for (int64_t w2 = 0; w2 < W2; ++w2) {
                    const int64_t w1 = w1_tab[w2];
                    const accscalar_t val = optr[w2];
                    iptr[w1] += static_cast<scalar_t>(w0l_tab[w2] * val);
                    iptr[w1 + w1p_tab[w2]] += static_cast<scalar_t>(w1l_tab[w2] * val);
                }
            }
        });
    });
    return grad_input;
}

Tensor upsample_bilinear2d_backward_cpu(const Tensor& grad_output, const std::vector<int64_t>& output_size,
                                        const std::vector<int64_t>& input_size, bool align_corners,
                                        std::optional<double> scales_h, std::optional<double> scales_w) {
    // (non-ROCm path): iterate output pixels, distribute to the four corners.
    Tensor go = grad_output.is_contiguous() ? grad_output : grad_output.contiguous();
    Tensor grad_input = Tensor::zeros(grad_input_shape(go, input_size), go.dtype(), go.device());
    const int64_t batchsize = go.size(0), channels = go.size(1);
    const int64_t height1 = input_size[input_size.size() - 2],
                  width1 = input_size[input_size.size() - 1];
    const int64_t height2 = output_size[0], width2 = output_size[1];
    if (go.numel() == 0 || height2 * width2 == 0 || height1 * width1 == 0) return grad_input;

    UP_DISPATCH(go, {
        const scalar_t* odata = go.data_ptr<scalar_t>();
        scalar_t* idata = grad_input.data_ptr<scalar_t>();
        const accscalar_t rheight = area_pixel_compute_scale_f(height1, height2, align_corners, scales_h);
        const accscalar_t rwidth = area_pixel_compute_scale_f(width1, width2, align_corners, scales_w);

        // Per-column source index/weights depend only on w2: shared tables.
        std::vector<int64_t> w1_tab(width2), w1p_tab(width2);
        std::vector<accscalar_t> w1l_tab(width2), w0l_tab(width2);
        for (int64_t w2 = 0; w2 < width2; ++w2) {
            const accscalar_t w1r = area_pixel_compute_source_index_f(rwidth, w2, align_corners, false);
            const int64_t w1 = static_cast<int64_t>(w1r);
            w1_tab[w2] = w1;
            w1p_tab[w2] = (w1 < width1 - 1) ? 1 : 0;
            w1l_tab[w2] = w1r - static_cast<accscalar_t>(w1);
            w0l_tab[w2] = static_cast<accscalar_t>(1) - w1l_tab[w2];
        }

        // Scatter into grad_input: parallel over (n, c) planes (race free).
        parallel_for(0, batchsize * channels, 1, [&](int64_t begin, int64_t end) {
            for (int64_t nc = begin; nc < end; ++nc) {
                const scalar_t* optr = odata + nc * height2 * width2;
                scalar_t* iptr = idata + nc * height1 * width1;
                for (int64_t h2 = 0; h2 < height2; ++h2) {
                    const accscalar_t h1r = area_pixel_compute_source_index_f(rheight, h2, align_corners, false);
                    const int64_t h1 = static_cast<int64_t>(h1r);
                    const int64_t h1p = (h1 < height1 - 1) ? 1 : 0;
                    const accscalar_t h1lambda = h1r - static_cast<accscalar_t>(h1);
                    const accscalar_t h0lambda = static_cast<accscalar_t>(1) - h1lambda;
                    scalar_t* row0 = iptr + h1 * width1;
                    scalar_t* row1 = row0 + h1p * width1;
                    const scalar_t* orow = optr + h2 * width2;
                    for (int64_t w2 = 0; w2 < width2; ++w2) {
                        const int64_t w1 = w1_tab[w2];
                        const int64_t w1p = w1p_tab[w2];
                        const accscalar_t w1lambda = w1l_tab[w2];
                        const accscalar_t w0lambda = w0l_tab[w2];
                        const accscalar_t val = orow[w2];
                        row0[w1] += static_cast<scalar_t>(h0lambda * w0lambda * val);
                        row0[w1 + w1p] += static_cast<scalar_t>(h0lambda * w1lambda * val);
                        row1[w1] += static_cast<scalar_t>(h1lambda * w0lambda * val);
                        row1[w1 + w1p] += static_cast<scalar_t>(h1lambda * w1lambda * val);
                    }
                }
            }
        });
    });
    return grad_input;
}

Tensor upsample_trilinear3d_backward_cpu(const Tensor& grad_output, const std::vector<int64_t>& output_size,
                                         const std::vector<int64_t>& input_size, bool align_corners,
                                         std::optional<double> scales_d, std::optional<double> scales_h,
                                         std::optional<double> scales_w) {
    Tensor go = grad_output.is_contiguous() ? grad_output : grad_output.contiguous();
    Tensor grad_input = Tensor::zeros(grad_input_shape(go, input_size), go.dtype(), go.device());
    const int64_t batchsize = go.size(0), channels = go.size(1);
    const int64_t depth1 = input_size[input_size.size() - 3],
                  height1 = input_size[input_size.size() - 2],
                  width1 = input_size[input_size.size() - 1];
    const int64_t depth2 = output_size[0], height2 = output_size[1], width2 = output_size[2];
    if (go.numel() == 0) return grad_input;

    UP_DISPATCH(go, {
        const scalar_t* odata = go.data_ptr<scalar_t>();
        scalar_t* idata = grad_input.data_ptr<scalar_t>();
        const accscalar_t rdepth = area_pixel_compute_scale<accscalar_t>(depth1, depth2, align_corners, scales_d);
        const accscalar_t rheight = area_pixel_compute_scale<accscalar_t>(height1, height2, align_corners, scales_h);
        const accscalar_t rwidth = area_pixel_compute_scale<accscalar_t>(width1, width2, align_corners, scales_w);
        std::vector<int64_t> w1_tab(width2), w1p_tab(width2);
        std::vector<accscalar_t> w1l_tab(width2), w0l_tab(width2);
        for (int64_t w2 = 0; w2 < width2; ++w2) {
            const accscalar_t w1r = area_pixel_compute_source_index<accscalar_t>(rwidth, w2, align_corners, false);
            const int64_t w1 = static_cast<int64_t>(w1r);
            w1_tab[w2] = w1;
            w1p_tab[w2] = (w1 < width1 - 1) ? 1 : 0;
            w1l_tab[w2] = w1r - static_cast<accscalar_t>(w1);
            w0l_tab[w2] = static_cast<accscalar_t>(1) - w1l_tab[w2];
        }
        // Scatter: parallel over (n, c) planes (race free).
        parallel_for(0, batchsize * channels, 1, [&](int64_t begin, int64_t end) {
            for (int64_t nc = begin; nc < end; ++nc) {
                const scalar_t* optr = odata + nc * depth2 * height2 * width2;
                scalar_t* iptr = idata + nc * depth1 * height1 * width1;
                for (int64_t t2 = 0; t2 < depth2; ++t2) {
                    const accscalar_t t1r = area_pixel_compute_source_index<accscalar_t>(rdepth, t2, align_corners, false);
                    const int64_t t1 = static_cast<int64_t>(t1r);
                    const int64_t t1p = (t1 < depth1 - 1) ? 1 : 0;
                    const accscalar_t t1lambda = t1r - static_cast<accscalar_t>(t1);
                    const accscalar_t t0lambda = static_cast<accscalar_t>(1) - t1lambda;
                    for (int64_t h2 = 0; h2 < height2; ++h2) {
                        const accscalar_t h1r = area_pixel_compute_source_index<accscalar_t>(rheight, h2, align_corners, false);
                        const int64_t h1 = static_cast<int64_t>(h1r);
                        const int64_t h1p = (h1 < height1 - 1) ? 1 : 0;
                        const accscalar_t h1lambda = h1r - static_cast<accscalar_t>(h1);
                        const accscalar_t h0lambda = static_cast<accscalar_t>(1) - h1lambda;
                        scalar_t* d00 = iptr + (t1 * height1 + h1) * width1;
                        scalar_t* d01 = d00 + h1p * width1;
                        scalar_t* d10 = d00 + t1p * height1 * width1;
                        scalar_t* d11 = d10 + h1p * width1;
                        const scalar_t* orow = optr + (t2 * height2 + h2) * width2;
                        for (int64_t w2 = 0; w2 < width2; ++w2) {
                            const int64_t w1 = w1_tab[w2];
                            const int64_t w1p = w1p_tab[w2];
                            const accscalar_t w1lambda = w1l_tab[w2];
                            const accscalar_t w0lambda = w0l_tab[w2];
                            const accscalar_t val = orow[w2];
                            d00[w1] += static_cast<scalar_t>(t0lambda * h0lambda * w0lambda * val);
                            d00[w1 + w1p] += static_cast<scalar_t>(t0lambda * h0lambda * w1lambda * val);
                            d01[w1] += static_cast<scalar_t>(t0lambda * h1lambda * w0lambda * val);
                            d01[w1 + w1p] += static_cast<scalar_t>(t0lambda * h1lambda * w1lambda * val);
                            d10[w1] += static_cast<scalar_t>(t1lambda * h0lambda * w0lambda * val);
                            d10[w1 + w1p] += static_cast<scalar_t>(t1lambda * h0lambda * w1lambda * val);
                            d11[w1] += static_cast<scalar_t>(t1lambda * h1lambda * w0lambda * val);
                            d11[w1 + w1p] += static_cast<scalar_t>(t1lambda * h1lambda * w1lambda * val);
                        }
                    }
                }
            }
        });
    });
    return grad_input;
}

Tensor upsample_bicubic2d_backward_cpu(const Tensor& grad_output, const std::vector<int64_t>& output_size,
                                       const std::vector<int64_t>& input_size, bool align_corners,
                                       std::optional<double> scales_h, std::optional<double> scales_w) {
    // scatter each output gradient into the bounded 4x4 input window.
    Tensor go = grad_output.is_contiguous() ? grad_output : grad_output.contiguous();
    Tensor grad_input = Tensor::zeros(grad_input_shape(go, input_size), go.dtype(), go.device());
    const int64_t batchsize = go.size(0), channels = go.size(1);
    const int64_t input_height = input_size[input_size.size() - 2],
                  input_width = input_size[input_size.size() - 1];
    const int64_t output_height = output_size[0], output_width = output_size[1];
    if (go.numel() == 0) return grad_input;

    UP_DISPATCH(go, {
        const scalar_t* odata = go.data_ptr<scalar_t>();
        scalar_t* idata = grad_input.data_ptr<scalar_t>();
        const accscalar_t height_scale = area_pixel_compute_scale_f(input_height, output_height, align_corners, scales_h);
        const accscalar_t width_scale = area_pixel_compute_scale_f(input_width, output_width, align_corners, scales_w);

        // Scatter: parallel over (n, c) planes (race free).
        parallel_for(0, batchsize * channels, 1, [&](int64_t begin, int64_t end) {
            for (int64_t nc = begin; nc < end; ++nc) {
                scalar_t* plane = idata + nc * input_height * input_width;
                const scalar_t* oplane = odata + nc * output_height * output_width;
                auto increment_value_bounded = [&](int64_t y, int64_t x, accscalar_t value) {
                    const int64_t access_y = std::clamp(y, static_cast<int64_t>(0), input_height - 1);
                    const int64_t access_x = std::clamp(x, static_cast<int64_t>(0), input_width - 1);
                    plane[access_y * input_width + access_x] += static_cast<scalar_t>(value);
                };

                for (int64_t output_y = 0; output_y < output_height; ++output_y) {
                    const accscalar_t real_y = area_pixel_compute_source_index_f(height_scale, output_y, align_corners, /*cubic=*/true);
                    const int64_t input_y = static_cast<int64_t>(std::floor(real_y));
                    const accscalar_t t_y = real_y - static_cast<accscalar_t>(input_y);
                    for (int64_t output_x = 0; output_x < output_width; ++output_x) {
                        const accscalar_t real_x = area_pixel_compute_source_index_f(width_scale, output_x, align_corners, /*cubic=*/true);
                        const int64_t input_x = static_cast<int64_t>(std::floor(real_x));
                        const accscalar_t t_x = real_x - static_cast<accscalar_t>(input_x);

                        accscalar_t x_coeffs[4];
                        accscalar_t y_coeffs[4];
                        get_cubic_upsample_coefficients(x_coeffs, t_x);
                        get_cubic_upsample_coefficients(y_coeffs, t_y);

                        const scalar_t out_value = oplane[output_y * output_width + output_x];
                        for (int i = 0; i < 4; ++i) {
                            for (int j = 0; j < 4; ++j) {
                                increment_value_bounded(input_y - 1 + i, input_x - 1 + j,
                                                        static_cast<accscalar_t>(out_value) * y_coeffs[i] * x_coeffs[j]);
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
// nearest-exact upsampling (Pillow / Scikit-Image convention).
//
// Forward gathers: every output pixel copies input[floor(scale*(i+0.5))].
// Backward is the exact adjoint: an input pixel j owns the contiguous output
// range where floor(scale*(i+0.5)) == j, found by lower_bound on the shared
// forward index table (race-free per-plane gather).
// ---------------------------------------------------------------------------

Tensor _upsample_nearest_exact1d_cpu(const Tensor& self, const std::vector<int64_t>& output_size,
                                     std::optional<double> scales) {
    Tensor in = self.is_contiguous() ? self : self.contiguous();
    Tensor result = Tensor::empty(out_shape(in, output_size), in.dtype(), in.device());
    const int64_t N = in.size(0), C = in.size(1);
    const int64_t W1 = in.size(2), W2 = output_size[0];
    if (in.numel() == 0 || W2 == 0) return result;

    UP_DISPATCH(in, {
        const scalar_t* idata = in.data_ptr<scalar_t>();
        scalar_t* odata = result.data_ptr<scalar_t>();
        const float width_scale = compute_scales_value_f(scales, W1, W2);
        parallel_for(0, N * C * W2, 1, [&](int64_t begin, int64_t end) {
            for (int64_t it = begin; it < end; ++it) {
                const int64_t w2 = it % W2;
                const int64_t nc = it / W2;
                const int64_t w1 = nearest_exact_compute_source_index(width_scale, w2, W1);
                odata[it] = idata[nc * W1 + w1];
            }
        });
    });
    return result;
}

Tensor _upsample_nearest_exact2d_cpu(const Tensor& self, const std::vector<int64_t>& output_size,
                                     std::optional<double> scales_h, std::optional<double> scales_w) {
    if (self.impl()->quantizer()) return quant::resize_cpu(self, output_size, {scales_h, scales_w}, true, false, false);
    Tensor in = self.is_contiguous() ? self : self.contiguous();
    Tensor result = Tensor::empty(out_shape(in, output_size), in.dtype(), in.device());
    const int64_t N = in.size(0), C = in.size(1);
    const int64_t H1 = in.size(2), W1 = in.size(3);
    const int64_t H2 = output_size[0], W2 = output_size[1];
    if (in.numel() == 0 || H2 == 0 || W2 == 0) return result;

    UP_DISPATCH(in, {
        const scalar_t* idata = in.data_ptr<scalar_t>();
        scalar_t* odata = result.data_ptr<scalar_t>();
        const float height_scale = compute_scales_value_f(scales_h, H1, H2);
        const float width_scale = compute_scales_value_f(scales_w, W1, W2);
        parallel_for(0, N * C * H2, 1, [&](int64_t begin, int64_t end) {
            for (int64_t idx = begin; idx < end; ++idx) {
                const int64_t h2 = idx % H2;
                const int64_t nc = idx / H2;
                const int64_t h1 = nearest_exact_compute_source_index(height_scale, h2, H1);
                const scalar_t* src_row = idata + (nc * H1 + h1) * W1;
                scalar_t* dst_row = odata + idx * W2;
                for (int64_t w2 = 0; w2 < W2; ++w2) {
                    const int64_t w1 = nearest_exact_compute_source_index(width_scale, w2, W1);
                    dst_row[w2] = src_row[w1];
                }
            }
        });
    });
    return result;
}

Tensor _upsample_nearest_exact3d_cpu(const Tensor& self, const std::vector<int64_t>& output_size,
                                     std::optional<double> scales_d, std::optional<double> scales_h,
                                     std::optional<double> scales_w) {
    if (self.impl()->quantizer()) return quant::resize_cpu(self, output_size, {scales_d, scales_h, scales_w}, true, false, false);
    Tensor in = self.is_contiguous() ? self : self.contiguous();
    Tensor result = Tensor::empty(out_shape(in, output_size), in.dtype(), in.device());
    const int64_t N = in.size(0), C = in.size(1);
    const int64_t D1 = in.size(2), H1 = in.size(3), W1 = in.size(4);
    const int64_t D2 = output_size[0], H2 = output_size[1], W2 = output_size[2];
    if (in.numel() == 0 || D2 == 0 || H2 == 0 || W2 == 0) return result;

    UP_DISPATCH(in, {
        const scalar_t* idata = in.data_ptr<scalar_t>();
        scalar_t* odata = result.data_ptr<scalar_t>();
        const float depth_scale = compute_scales_value_f(scales_d, D1, D2);
        const float height_scale = compute_scales_value_f(scales_h, H1, H2);
        const float width_scale = compute_scales_value_f(scales_w, W1, W2);
        parallel_for(0, N * C * D2 * H2, 1, [&](int64_t begin, int64_t end) {
            for (int64_t idx = begin; idx < end; ++idx) {
                const int64_t h2 = idx % H2;
                const int64_t d2 = (idx / H2) % D2;
                const int64_t nc = idx / (H2 * D2);
                const int64_t d1 = nearest_exact_compute_source_index(depth_scale, d2, D1);
                const int64_t h1 = nearest_exact_compute_source_index(height_scale, h2, H1);
                const scalar_t* src_plane = idata + (nc * D1 + d1) * H1 * W1 + h1 * W1;
                scalar_t* dst_plane = odata + idx * W2;
                for (int64_t w2 = 0; w2 < W2; ++w2) {
                    const int64_t w1 = nearest_exact_compute_source_index(width_scale, w2, W1);
                    dst_plane[w2] = src_plane[w1];
                }
            }
        });
    });
    return result;
}


// nearest-exact backward: exact adjoint of the forward index map.  Per input
// index j, the owning output range is the preimage of j under
// floor(scale*(i+0.5)); since the map is nondecreasing, the range is found by
// lower_bound on the shared forward index table (race-free per-plane gather).
Tensor _upsample_nearest_exact1d_backward_cpu(const Tensor& grad_output, const std::vector<int64_t>& output_size,
                                              const std::vector<int64_t>& input_size, std::optional<double> scales) {
    Tensor go = grad_output.is_contiguous() ? grad_output : grad_output.contiguous();
    Tensor grad_input = Tensor::zeros(grad_input_shape(go, input_size), go.dtype(), go.device());
    const int64_t dim_b = go.size(0), dim_c = go.size(1);
    const int64_t src_dim_w = output_size[output_size.size() - 1];  // W2
    // input_size may carry the full tensor rank; W is the last entry.
    const int64_t dst_dim_w = input_size[input_size.size() - 1];    // W1
    if (go.numel() == 0 || src_dim_w == 0 || dst_dim_w == 0) return grad_input;

    UP_DISPATCH(go, {
        const scalar_t* grad_o = go.data_ptr<scalar_t>();
        scalar_t* grad_i = grad_input.data_ptr<scalar_t>();
        const float width_scale = compute_scales_value_f(scales, dst_dim_w, src_dim_w);
        std::vector<int64_t> src_tab(static_cast<size_t>(src_dim_w));
        for (int64_t w2 = 0; w2 < src_dim_w; ++w2)
            src_tab[static_cast<size_t>(w2)] = nearest_exact_compute_source_index(width_scale, w2, dst_dim_w);
        std::vector<int64_t> lo_tab(static_cast<size_t>(dst_dim_w) + 1);
        for (int64_t w1 = 0; w1 <= dst_dim_w; ++w1)
            lo_tab[static_cast<size_t>(w1)] = static_cast<int64_t>(std::lower_bound(src_tab.begin(), src_tab.end(), w1) - src_tab.begin());
        parallel_for(0, dim_b * dim_c, 1, [&](int64_t begin, int64_t end) {
            for (int64_t bc = begin; bc < end; ++bc) {
                const scalar_t* go_base = grad_o + bc * src_dim_w;
                scalar_t* gi_base = grad_i + bc * dst_dim_w;
                for (int64_t w1 = 0; w1 < dst_dim_w; ++w1) {
                    accscalar_t acc = 0;
                    for (int64_t i = lo_tab[static_cast<size_t>(w1)]; i < lo_tab[static_cast<size_t>(w1) + 1]; ++i)
                        acc += go_base[i];
                    gi_base[w1] = static_cast<scalar_t>(acc);
                }
            }
        });
    });
    return grad_input;
}


Tensor _upsample_nearest_exact2d_backward_cpu(const Tensor& grad_output, const std::vector<int64_t>& output_size,
                                              const std::vector<int64_t>& input_size, std::optional<double> scales_h,
                                              std::optional<double> scales_w) {
    Tensor go = grad_output.is_contiguous() ? grad_output : grad_output.contiguous();
    Tensor grad_input = Tensor::zeros(grad_input_shape(go, input_size), go.dtype(), go.device());
    const int64_t dim_b = go.size(0), dim_c = go.size(1);
    const int64_t src_dim_h = output_size[output_size.size() - 2],
                  src_dim_w = output_size[output_size.size() - 1];
    // input_size may carry the full tensor rank; H/W are the trailing entries.
    const int64_t dst_dim_h = input_size[input_size.size() - 2],
                  dst_dim_w = input_size[input_size.size() - 1];
    if (go.numel() == 0 || src_dim_h * src_dim_w == 0 || dst_dim_h * dst_dim_w == 0) return grad_input;

    UP_DISPATCH(go, {
        const scalar_t* grad_o = go.data_ptr<scalar_t>();
        scalar_t* grad_i = grad_input.data_ptr<scalar_t>();
        const float height_scale = compute_scales_value_f(scales_h, dst_dim_h, src_dim_h);
        const float width_scale = compute_scales_value_f(scales_w, dst_dim_w, src_dim_w);
        auto preimage = [](float scale, int64_t src_dim, int64_t dst_dim) {
            std::vector<int64_t> src_tab(static_cast<size_t>(src_dim));
            for (int64_t i = 0; i < src_dim; ++i)
                src_tab[static_cast<size_t>(i)] = nearest_exact_compute_source_index(scale, i, dst_dim);
            std::vector<int64_t> lo(dst_dim + 1);
            for (int64_t j = 0; j <= dst_dim; ++j)
                lo[static_cast<size_t>(j)] = static_cast<int64_t>(std::lower_bound(src_tab.begin(), src_tab.end(), j) - src_tab.begin());
            return lo;
        };
        const std::vector<int64_t> xlo_tab = preimage(width_scale, src_dim_w, dst_dim_w);
        const std::vector<int64_t> ylo_tab = preimage(height_scale, src_dim_h, dst_dim_h);
        parallel_for(0, dim_b * dim_c, 1, [&](int64_t begin, int64_t end) {
            for (int64_t bc = begin; bc < end; ++bc) {
                const scalar_t* go_base = grad_o + bc * src_dim_h * src_dim_w;
                scalar_t* gi_base = grad_i + bc * dst_dim_h * dst_dim_w;
                for (int64_t y = 0; y < dst_dim_h; ++y) {
                    for (int64_t x = 0; x < dst_dim_w; ++x) {
                        accscalar_t acc = 0;
                        for (int64_t yy = ylo_tab[static_cast<size_t>(y)]; yy < ylo_tab[static_cast<size_t>(y) + 1]; ++yy) {
                            const scalar_t* go_row = go_base + yy * src_dim_w;
                            for (int64_t xx = xlo_tab[static_cast<size_t>(x)]; xx < xlo_tab[static_cast<size_t>(x) + 1]; ++xx)
                                acc += go_row[xx];
                        }
                        gi_base[y * dst_dim_w + x] = static_cast<scalar_t>(acc);
                    }
                }
            }
        });
    });
    return grad_input;
}

Tensor _upsample_nearest_exact3d_backward_cpu(const Tensor& grad_output, const std::vector<int64_t>& output_size,
                                              const std::vector<int64_t>& input_size, std::optional<double> scales_d,
                                              std::optional<double> scales_h, std::optional<double> scales_w) {
    Tensor go = grad_output.is_contiguous() ? grad_output : grad_output.contiguous();
    Tensor grad_input = Tensor::zeros(grad_input_shape(go, input_size), go.dtype(), go.device());
    const int64_t dim_b = go.size(0), dim_c = go.size(1);
    const int64_t src_d = output_size[output_size.size() - 3],
                  src_h = output_size[output_size.size() - 2],
                  src_w = output_size[output_size.size() - 1];
    // input_size may carry the full tensor rank; D/H/W are the trailing entries.
    const int64_t dst_d = input_size[input_size.size() - 3],
                  dst_h = input_size[input_size.size() - 2],
                  dst_w = input_size[input_size.size() - 1];
    if (go.numel() == 0 || src_d * src_h * src_w == 0 || dst_d * dst_h * dst_w == 0) return grad_input;

    UP_DISPATCH(go, {
        const scalar_t* grad_o = go.data_ptr<scalar_t>();
        scalar_t* grad_i = grad_input.data_ptr<scalar_t>();
        auto preimage = [](float scale, int64_t src_dim, int64_t dst_dim) {
            std::vector<int64_t> src_tab(static_cast<size_t>(src_dim));
            for (int64_t i = 0; i < src_dim; ++i)
                src_tab[static_cast<size_t>(i)] = nearest_exact_compute_source_index(scale, i, dst_dim);
            std::vector<int64_t> lo(dst_dim + 1);
            for (int64_t j = 0; j <= dst_dim; ++j)
                lo[static_cast<size_t>(j)] = static_cast<int64_t>(std::lower_bound(src_tab.begin(), src_tab.end(), j) - src_tab.begin());
            return lo;
        };
        const std::vector<int64_t> dlo = preimage(compute_scales_value_f(scales_d, dst_d, src_d), src_d, dst_d);
        const std::vector<int64_t> hlo = preimage(compute_scales_value_f(scales_h, dst_h, src_h), src_h, dst_h);
        const std::vector<int64_t> wlo = preimage(compute_scales_value_f(scales_w, dst_w, src_w), src_w, dst_w);
        parallel_for(0, dim_b * dim_c, 1, [&](int64_t begin, int64_t end) {
            for (int64_t bc = begin; bc < end; ++bc) {
                const scalar_t* go_base = grad_o + bc * src_d * src_h * src_w;
                scalar_t* gi_base = grad_i + bc * dst_d * dst_h * dst_w;
                for (int64_t z = 0; z < dst_d; ++z) {
                    for (int64_t y = 0; y < dst_h; ++y) {
                        for (int64_t x = 0; x < dst_w; ++x) {
                            accscalar_t acc = 0;
                            for (int64_t zz = dlo[static_cast<size_t>(z)]; zz < dlo[static_cast<size_t>(z) + 1]; ++zz)
                                for (int64_t yy = hlo[static_cast<size_t>(y)]; yy < hlo[static_cast<size_t>(y) + 1]; ++yy) {
                                    const scalar_t* go_row = go_base + (zz * src_h + yy) * src_w;
                                    for (int64_t xx = wlo[static_cast<size_t>(x)]; xx < wlo[static_cast<size_t>(x) + 1]; ++xx)
                                        acc += go_row[xx];
                                }
                            gi_base[(z * dst_h + y) * dst_w + x] = static_cast<scalar_t>(acc);
                        }
                    }
                }
            }
        });
    });
    return grad_input;
}

// ---------------------------------------------------------------------------
// Antialiased 2-D upsampling.
//
// When the output grid is coarser than the input grid, a fixed 2/4-tap
// reconstruction aliases high frequencies.  With antialiasing the filter
// support on the source grid is stretched by the downscale factor and each
// output pixel becomes a normalized filter sum over the whole source window
// it covers.  Per output index an axis contributes (window start, window
// size, normalized weights); the 2-D value is the outer product of the two
// axes' weight vectors, applied as two separable 1-D passes through an
// (input rows x output cols) scratch plane.  Separability reduces the
// per-pixel gather cost from O(xsize*ysize) to O(xsize+ysize).
//
// Axis table for output index i (edge-aligned source coordinates):
//   scale   = source/target size ratio (align_corners uses the endpoint
//             ratio; an explicit scale is used as its reciprocal);
//   center  = scale * (i + 0.5);
//   support = taps/2 * max(scale, 1);
//   window  = [round(center - support), round(center + support)) clipped to
//             the source extent and to 2*ceil(support)+1 taps;
//   w_j     = filter((j + begin - center + 0.5) / max(scale, 1)), normalized
//             to sum 1 over the window, so borders need no special casing.
// filter is the unit triangle (bilinear) or the cubic convolution kernel
// with A = -0.75 (bicubic).  Weights are computed in double regardless of
// dtype; the accumulation type follows the tensor (float/double).
// ---------------------------------------------------------------------------

namespace {

struct AaAxis {
    int64_t max_taps = 0;         // taps reserved per output index
    std::vector<int64_t> begin;   // first source index
    std::vector<int64_t> taps;    // taps actually used
    std::vector<double> weights;  // [i * max_taps + j], normalized
};

inline double aa_triangle(double x) {
    x = std::abs(x);
    return x < 1.0 ? 1.0 - x : 0.0;
}

// Keys cubic convolution (a = -0.5); the antialias path uses the Keys kernel
// for PIL compatibility, unlike the non-antialias bicubic path (a = -0.75).
inline double aa_cubic_convolution(double x) {
    constexpr double A = -0.5;
    x = std::abs(x);
    if (x < 1.0) return cubic_convolution1<double>(x, A);
    if (x < 2.0) return cubic_convolution2<double>(x, A);
    return 0.0;
}

inline double aa_axis_scale(int64_t in_size, int64_t out_size, bool align_corners,
                            const std::optional<double>& scale) {
    if (align_corners) {
        return out_size > 1
            ? static_cast<double>(in_size - 1) / static_cast<double>(out_size - 1)
            : 0.0;
    }
    return (scale.has_value() && scale.value() > 0.)
        ? 1.0 / scale.value()
        : static_cast<double>(in_size) / static_cast<double>(out_size);
}

using aa_filter_fn = double (*)(double);

AaAxis aa_axis_weights(int64_t in_size, int64_t out_size, double scale,
                       int taps_half, aa_filter_fn filter) {
    AaAxis ax;
    const double support = (scale >= 1.0) ? static_cast<double>(taps_half) * scale
                                          : static_cast<double>(taps_half);
    ax.max_taps = static_cast<int64_t>(std::ceil(support)) * 2 + 1;
    ax.begin.resize(static_cast<size_t>(out_size));
    ax.taps.resize(static_cast<size_t>(out_size));
    ax.weights.assign(static_cast<size_t>(out_size) * static_cast<size_t>(ax.max_taps), 0.0);
    const double invscale = (scale >= 1.0) ? 1.0 / scale : 1.0;
    for (int64_t i = 0; i < out_size; ++i) {
        const double center = scale * (static_cast<double>(i) + 0.5);
        int64_t lo = std::max<int64_t>(static_cast<int64_t>(center - support + 0.5), 0);
        int64_t n = std::min<int64_t>(static_cast<int64_t>(center + support + 0.5), in_size) - lo;
        n = std::clamp<int64_t>(n, 0, ax.max_taps);
        double total = 0.0;
        for (int64_t j = 0; j < n; ++j) {
            const double w = filter((static_cast<double>(j + lo) - center + 0.5) * invscale);
            ax.weights[static_cast<size_t>(i) * ax.max_taps + j] = w;
            total += w;
        }
        if (total != 0.0) {
            for (int64_t j = 0; j < n; ++j)
                ax.weights[static_cast<size_t>(i) * ax.max_taps + j] /= total;
        }
        ax.begin[static_cast<size_t>(i)] = lo;
        ax.taps[static_cast<size_t>(i)] = n;
    }
    return ax;
}

} // anonymous namespace

// Forward: horizontal pass into a scratch plane (H1 rows x W2 cols per
// (n, c)), then vertical reduction.  Both passes are row-parallel and the
// inner loops run over contiguous memory.
template <typename scalar_t, typename accscalar_t>
void aa_2d_forward_impl(const scalar_t* in, scalar_t* out, scalar_t* scratch,
                        int64_t N, int64_t C, int64_t H1, int64_t W1,
                        int64_t H2, int64_t W2,
                        const AaAxis& ah, const AaAxis& aw) {
    parallel_for(0, N * C * H1, 1, [&](int64_t b, int64_t e) {
        for (int64_t idx = b; idx < e; ++idx) {
            const int64_t h1 = idx % H1;
            const int64_t nc = idx / H1;
            const scalar_t* src = in + (nc * H1 + h1) * W1;
            scalar_t* dst = scratch + idx * W2;
            for (int64_t w2 = 0; w2 < W2; ++w2) {
                const int64_t lo = aw.begin[w2];
                const int64_t n = aw.taps[w2];
                const double* w = aw.weights.data() + static_cast<size_t>(w2) * aw.max_taps;
                accscalar_t acc = 0;
                for (int64_t j = 0; j < n; ++j)
                    acc += static_cast<accscalar_t>(w[j]) * src[lo + j];
                dst[w2] = static_cast<scalar_t>(acc);
            }
        }
    });
    parallel_for(0, N * C * H2, 1, [&](int64_t b, int64_t e) {
        for (int64_t idx = b; idx < e; ++idx) {
            const int64_t h2 = idx % H2;
            const int64_t nc = idx / H2;
            const int64_t lo = ah.begin[h2];
            const int64_t n = ah.taps[h2];
            const double* w = ah.weights.data() + static_cast<size_t>(h2) * ah.max_taps;
            scalar_t* dst = out + idx * W2;
            for (int64_t w2 = 0; w2 < W2; ++w2) {
                accscalar_t acc = 0;
                for (int64_t k = 0; k < n; ++k)
                    acc += static_cast<accscalar_t>(w[k]) *
                           scratch[(nc * H1 + lo + k) * W2 + w2];
                dst[w2] = static_cast<scalar_t>(acc);
            }
        }
    });
}

// Backward: adjoint of the forward.  Each output pixel scatters its gradient
// over the source window with the same separable weights.  Parallelism is
// over (n, c) planes only; within a plane every target element is owned by
// one thread, so plain accumulation needs no atomics.
template <typename scalar_t>
void aa_2d_backward_impl(const scalar_t* go, scalar_t* gi,
                         int64_t N, int64_t C, int64_t H1, int64_t W1,
                         int64_t H2, int64_t W2,
                         const AaAxis& ah, const AaAxis& aw) {
    parallel_for(0, N * C, 1, [&](int64_t b, int64_t e) {
        for (int64_t nc = b; nc < e; ++nc) {
            const scalar_t* gop = go + nc * H2 * W2;
            scalar_t* gip = gi + nc * H1 * W1;
            for (int64_t h2 = 0; h2 < H2; ++h2) {
                const int64_t ylo = ah.begin[h2];
                const int64_t yn = ah.taps[h2];
                for (int64_t w2 = 0; w2 < W2; ++w2) {
                    const scalar_t g = gop[h2 * W2 + w2];
                    if (g == static_cast<scalar_t>(0)) continue;
                    const int64_t xlo = aw.begin[w2];
                    const int64_t xn = aw.taps[w2];
                    const double* wx = aw.weights.data() + static_cast<size_t>(w2) * aw.max_taps;
                    for (int64_t k = 0; k < yn; ++k) {
                        const scalar_t gy = static_cast<scalar_t>(ah.weights[static_cast<size_t>(h2) * ah.max_taps + k]) * g;
                        scalar_t* row = gip + (ylo + k) * W1;
                        for (int64_t j = 0; j < xn; ++j)
                            row[xlo + j] += static_cast<scalar_t>(wx[j]) * gy;
                    }
                }
            }
        }
    });
}

Tensor aa_2d_forward(const Tensor& in, const std::vector<int64_t>& output_size,
                     bool align_corners, const std::optional<double>& scales_h,
                     const std::optional<double>& scales_w,
                     int taps_half, aa_filter_fn filter) {
    Tensor result = Tensor::empty(out_shape(in, output_size), in.dtype(), in.device());
    const int64_t N = in.size(0), C = in.size(1);
    const int64_t H1 = in.size(2), W1 = in.size(3);
    const int64_t H2 = output_size[0], W2 = output_size[1];
    if (in.numel() == 0 || H2 == 0 || W2 == 0) return result;

    const AaAxis ah = aa_axis_weights(H1, H2, aa_axis_scale(H1, H2, align_corners, scales_h), taps_half, filter);
    const AaAxis aw = aa_axis_weights(W1, W2, aa_axis_scale(W1, W2, align_corners, scales_w), taps_half, filter);
    Tensor scratch = Tensor::empty({N * C * H1 * W2}, in.dtype(), in.device());

    UP_DISPATCH(in, {
        aa_2d_forward_impl<scalar_t, accscalar_t>(
            in.data_ptr<scalar_t>(), result.data_ptr<scalar_t>(), scratch.data_ptr<scalar_t>(),
            N, C, H1, W1, H2, W2, ah, aw);
    });
    return result;
}

Tensor aa_2d_backward(const Tensor& grad_output, const std::vector<int64_t>& output_size,
                      const std::vector<int64_t>& input_size, bool align_corners,
                      const std::optional<double>& scales_h, const std::optional<double>& scales_w,
                      int taps_half, aa_filter_fn filter) {
    Tensor go = grad_output.is_contiguous() ? grad_output : grad_output.contiguous();
    Tensor grad_input = Tensor::zeros(grad_input_shape(go, input_size), go.dtype(), go.device());
    const int64_t N = go.size(0), C = go.size(1);
    const int64_t H1 = input_size[input_size.size() - 2],
                  W1 = input_size[input_size.size() - 1];
    const int64_t H2 = output_size[output_size.size() - 2],
                  W2 = output_size[output_size.size() - 1];
    if (go.numel() == 0 || H1 == 0 || W1 == 0 || H2 == 0 || W2 == 0) return grad_input;

    const AaAxis ah = aa_axis_weights(H1, H2, aa_axis_scale(H1, H2, align_corners, scales_h), taps_half, filter);
    const AaAxis aw = aa_axis_weights(W1, W2, aa_axis_scale(W1, W2, align_corners, scales_w), taps_half, filter);

    UP_DISPATCH(go, {
        aa_2d_backward_impl<scalar_t>(
            go.data_ptr<scalar_t>(), grad_input.data_ptr<scalar_t>(),
            N, C, H1, W1, H2, W2, ah, aw);
    });
    return grad_input;
}

Tensor upsample_bilinear2d_aa_cpu(const Tensor& self, const std::vector<int64_t>& output_size,
                                  bool align_corners, std::optional<double> scales_h,
                                  std::optional<double> scales_w) {
    Tensor in = self.is_contiguous() ? self : self.contiguous();
    return aa_2d_forward(in, output_size, align_corners, scales_h, scales_w, /*taps_half=*/1, aa_triangle);
}

Tensor upsample_bicubic2d_aa_cpu(const Tensor& self, const std::vector<int64_t>& output_size,
                                 bool align_corners, std::optional<double> scales_h,
                                 std::optional<double> scales_w) {
    Tensor in = self.is_contiguous() ? self : self.contiguous();
    return aa_2d_forward(in, output_size, align_corners, scales_h, scales_w, /*taps_half=*/2, aa_cubic_convolution);
}

Tensor upsample_bilinear2d_aa_backward_cpu(const Tensor& grad_output, const std::vector<int64_t>& output_size,
                                           const std::vector<int64_t>& input_size, bool align_corners,
                                           std::optional<double> scales_h, std::optional<double> scales_w) {
    return aa_2d_backward(grad_output, output_size, input_size, align_corners, scales_h, scales_w,
                          /*taps_half=*/1, aa_triangle);
}

Tensor upsample_bicubic2d_aa_backward_cpu(const Tensor& grad_output, const std::vector<int64_t>& output_size,
                                          const std::vector<int64_t>& input_size, bool align_corners,
                                          std::optional<double> scales_h, std::optional<double> scales_w) {
    return aa_2d_backward(grad_output, output_size, input_size, align_corners, scales_h, scales_w,
                          /*taps_half=*/2, aa_cubic_convolution);
}

Tensor& upsample_bilinear2d_aa_out_cpu(const Tensor& self, const std::vector<int64_t>& output_size,
                                       bool align_corners, std::optional<double> scales_h,
                                       std::optional<double> scales_w, Tensor& out) {
    write_out(out, upsample_bilinear2d_aa_cpu(self, std::move(output_size), align_corners, scales_h, scales_w));
    return out;
}

Tensor& upsample_bicubic2d_aa_out_cpu(const Tensor& self, const std::vector<int64_t>& output_size,
                                      bool align_corners, std::optional<double> scales_h,
                                      std::optional<double> scales_w, Tensor& out) {
    write_out(out, upsample_bicubic2d_aa_cpu(self, std::move(output_size), align_corners, scales_h, scales_w));
    return out;
}

Tensor& upsample_bilinear2d_aa_backward_grad_input_cpu(const Tensor& grad_output, const std::vector<int64_t>& output_size,
                                                       const std::vector<int64_t>& input_size, bool align_corners,
                                                       std::optional<double> scales_h,
                                                       std::optional<double> scales_w, Tensor& grad_input) {
    write_out(grad_input, upsample_bilinear2d_aa_backward_cpu(grad_output, std::move(output_size),
                                                     std::move(input_size), align_corners, scales_h, scales_w));
    return grad_input;
}

Tensor& upsample_bicubic2d_aa_backward_grad_input_cpu(const Tensor& grad_output, const std::vector<int64_t>& output_size,
                                                      const std::vector<int64_t>& input_size, bool align_corners,
                                                      std::optional<double> scales_h,
                                                      std::optional<double> scales_w, Tensor& grad_input) {
    write_out(grad_input, upsample_bicubic2d_aa_backward_cpu(grad_output, std::move(output_size),
                                                    std::move(input_size), align_corners, scales_h, scales_w));
    return grad_input;
}

namespace {

// Resolve the .vec call shape into a concrete output size; the base op is
// re-entered through the dispatcher so its contract lives in one place.
std::vector<int64_t> aa_vec_output_size(const Tensor& input,
                                        const std::optional<std::vector<int64_t>>& output_size,
                                        const std::optional<std::vector<double>>& scale_factors) {
    if (output_size.has_value()) {
        if (output_size.value().size() != 2)
            TP_THROW(RuntimeError, "_upsample_aa: vec output_size must have 2 entries");
        return output_size.value();
    }
    if (!scale_factors.has_value())
        TP_THROW(RuntimeError, "_upsample_aa: vec form needs output_size or scale_factors");
    const auto& sf = scale_factors.value();
    if (sf.size() != 2)
        TP_THROW(RuntimeError, "_upsample_aa: vec scale_factors must have 2 entries");
    return {static_cast<int64_t>(std::floor(static_cast<double>(input.size(2)) * sf[0])),
            static_cast<int64_t>(std::floor(static_cast<double>(input.size(3)) * sf[1]))};
}

} // anonymous namespace

Tensor _upsample_bilinear2d_aa_vec_cpu(const Tensor& input,
                                       const std::optional<std::vector<int64_t>>& output_size,
                                       bool align_corners,
                                       const std::optional<std::vector<double>>& scale_factors) {
    return tpx::ops::_upsample_bilinear2d_aa(
        input, aa_vec_output_size(input, output_size, scale_factors), align_corners);
}

Tensor _upsample_bicubic2d_aa_vec_cpu(const Tensor& input,
                                      const std::optional<std::vector<int64_t>>& output_size,
                                      bool align_corners,
                                      const std::optional<std::vector<double>>& scale_factors) {
    return tpx::ops::_upsample_bicubic2d_aa(
        input, aa_vec_output_size(input, output_size, scale_factors), align_corners);
}

Tensor& upsample_nearest_exact1d_out_cpu(const Tensor& self, const std::vector<int64_t>& output_size,
                                         std::optional<double> scales, Tensor& out) {
    write_out(out, _upsample_nearest_exact1d_cpu(self, std::move(output_size), scales));
    return out;
}

Tensor& upsample_nearest_exact2d_out_cpu(const Tensor& self, const std::vector<int64_t>& output_size,
                                         std::optional<double> scales_h, std::optional<double> scales_w,
                                         Tensor& out) {
    write_out(out, _upsample_nearest_exact2d_cpu(self, std::move(output_size), scales_h, scales_w));
    return out;
}

Tensor& upsample_nearest_exact3d_out_cpu(const Tensor& self, const std::vector<int64_t>& output_size,
                                         std::optional<double> scales_d, std::optional<double> scales_h,
                                         std::optional<double> scales_w, Tensor& out) {
    write_out(out, _upsample_nearest_exact3d_cpu(self, std::move(output_size), scales_d, scales_h, scales_w));
    return out;
}

Tensor& upsample_nearest_exact1d_backward_grad_input_cpu(const Tensor& grad_output, const std::vector<int64_t>& output_size,
                                                         const std::vector<int64_t>& input_size, std::optional<double> scales,
                                                         Tensor& grad_input) {
    write_out(grad_input, _upsample_nearest_exact1d_backward_cpu(grad_output, std::move(output_size),
                                                        std::move(input_size), scales));
    return grad_input;
}

Tensor& upsample_nearest_exact2d_backward_grad_input_cpu(const Tensor& grad_output, const std::vector<int64_t>& output_size,
                                                         const std::vector<int64_t>& input_size, std::optional<double> scales_h,
                                                         std::optional<double> scales_w, Tensor& grad_input) {
    write_out(grad_input, _upsample_nearest_exact2d_backward_cpu(grad_output, std::move(output_size),
                                                        std::move(input_size), scales_h, scales_w));
    return grad_input;
}

Tensor& upsample_nearest_exact3d_backward_grad_input_cpu(const Tensor& grad_output, const std::vector<int64_t>& output_size,
                                                         const std::vector<int64_t>& input_size, std::optional<double> scales_d,
                                                         std::optional<double> scales_h, std::optional<double> scales_w,
                                                         Tensor& grad_input) {
    write_out(grad_input, _upsample_nearest_exact3d_backward_cpu(grad_output, std::move(output_size),
                                                        std::move(input_size), scales_d, scales_h, scales_w));
    return grad_input;
}

DEFINE_DISPATCH(upsample_nearest2d_cl_stub);
DEFINE_DISPATCH(upsample_bilinear2d_cl_stub);

TENSORPLAY_LIBRARY_IMPL(CPU, UpsampleKernels) {
    m.impl("upsample_nearest1d", upsample_nearest1d_cpu);
    m.impl("upsample_nearest2d", upsample_nearest2d_cpu);
    m.impl("upsample_nearest3d", upsample_nearest3d_cpu);
    m.impl("upsample_linear1d", upsample_linear1d_cpu);
    m.impl("upsample_bilinear2d", upsample_bilinear2d_cpu);
    m.impl("upsample_bicubic2d", upsample_bicubic2d_cpu);
    m.impl("upsample_trilinear3d", upsample_trilinear3d_cpu);
    m.impl("upsample_nearest1d_backward", upsample_nearest1d_backward_cpu);
    m.impl("upsample_nearest2d_backward", upsample_nearest2d_backward_cpu);
    m.impl("upsample_nearest3d_backward", upsample_nearest3d_backward_cpu);
    m.impl("upsample_linear1d_backward", upsample_linear1d_backward_cpu);
    m.impl("upsample_bilinear2d_backward", upsample_bilinear2d_backward_cpu);
    m.impl("upsample_bicubic2d_backward", upsample_bicubic2d_backward_cpu);
    m.impl("upsample_trilinear3d_backward", upsample_trilinear3d_backward_cpu);
    m.impl("_upsample_bilinear2d_aa", upsample_bilinear2d_aa_cpu);
    m.impl("_upsample_bilinear2d_aa.out", upsample_bilinear2d_aa_out_cpu);
    m.impl("_upsample_bilinear2d_aa.vec", _upsample_bilinear2d_aa_vec_cpu);
    m.impl("_upsample_bilinear2d_aa_backward", upsample_bilinear2d_aa_backward_cpu);
    m.impl("_upsample_bilinear2d_aa_backward.grad_input", upsample_bilinear2d_aa_backward_grad_input_cpu);
    m.impl("_upsample_bicubic2d_aa", upsample_bicubic2d_aa_cpu);
    m.impl("_upsample_bicubic2d_aa.out", upsample_bicubic2d_aa_out_cpu);
    m.impl("_upsample_bicubic2d_aa.vec", _upsample_bicubic2d_aa_vec_cpu);
    m.impl("_upsample_bicubic2d_aa_backward", upsample_bicubic2d_aa_backward_cpu);
    m.impl("_upsample_bicubic2d_aa_backward.grad_input", upsample_bicubic2d_aa_backward_grad_input_cpu);
    m.impl("_upsample_nearest_exact1d", _upsample_nearest_exact1d_cpu);
    m.impl("_upsample_nearest_exact1d.out", upsample_nearest_exact1d_out_cpu);
    m.impl("_upsample_nearest_exact1d_backward", _upsample_nearest_exact1d_backward_cpu);
    m.impl("_upsample_nearest_exact1d_backward.grad_input", upsample_nearest_exact1d_backward_grad_input_cpu);
    m.impl("_upsample_nearest_exact2d", _upsample_nearest_exact2d_cpu);
    m.impl("_upsample_nearest_exact2d.out", upsample_nearest_exact2d_out_cpu);
    m.impl("_upsample_nearest_exact2d_backward", _upsample_nearest_exact2d_backward_cpu);
    m.impl("_upsample_nearest_exact2d_backward.grad_input", upsample_nearest_exact2d_backward_grad_input_cpu);
    m.impl("_upsample_nearest_exact3d", _upsample_nearest_exact3d_cpu);
    m.impl("_upsample_nearest_exact3d.out", upsample_nearest_exact3d_out_cpu);
    m.impl("_upsample_nearest_exact3d_backward", _upsample_nearest_exact3d_backward_cpu);
    m.impl("_upsample_nearest_exact3d_backward.grad_input", upsample_nearest_exact3d_backward_grad_input_cpu);
}

} // namespace cpu
} // namespace tensorplay
