// Shared SIMD row helpers for the normalization kernels (layer/group/instance
// norm and batch norm).  Every helper is hand-coded with a per-function target
// attribute so the translation unit can compile for the baseline ISA while the
// helper body uses 512- or 256-bit vectors; call sites gate on avx512_ok() and
// avx2_ok() at runtime and fall back to compiler-auto-vectorized scalar loops.
#pragma once

#include <cstdint>
#include <cmath>

#include "cpu/vec/intrinsics.h"

#if defined(__x86_64__) || defined(_M_X64) || defined(_M_X64)
#include <immintrin.h>
#elif defined(__aarch64__)
#include <arm_neon.h>
#endif

#if defined(_MSC_VER)
#define TP_NORM_TARGET_512 __declspec(noinline)
#define TP_NORM_TARGET_256 __declspec(noinline)
#else
#define TP_NORM_TARGET_512 __attribute__((target("avx512f")))
#define TP_NORM_TARGET_256 __attribute__((target("avx2,fma")))
#endif

namespace tensorplay {
namespace cpu {
namespace norm_row {

#if defined(__x86_64__) || defined(_M_X64) || defined(_M_X64)

inline bool avx512_ok() {
    static const bool ok = ::tp_cpu_supports_avx512();
    return ok;
}

inline bool avx2_ok() {
    static const bool ok = ::tp_cpu_supports_avx2() && ::tp_cpu_supports_fma();
    return ok;
}

inline bool is_streaming_ok(const float* out, int64_t n) {
    return (reinterpret_cast<uintptr_t>(out) & 63u) == 0 && (n & 15) == 0;
}

// ---------------------------------------------------------------------------
// Layer/group-norm primitives: per-row mean+rstd stats and the affine
// normalize pass, with optional per-element weight/bias.
// ---------------------------------------------------------------------------

template <bool HW, bool HB>
TP_NORM_TARGET_512
inline void apply_f32_512(const float* in, float* out, int64_t n,
                          float mean, float rstd, const float* w, const float* b) {
    const __m512 vm = _mm512_set1_ps(mean);
    const __m512 vr = _mm512_set1_ps(rstd);
    int64_t i = 0;
    for (; i + 16 <= n; i += 16) {
        __m512 v = _mm512_loadu_ps(in + i);
        v = _mm512_mul_ps(_mm512_sub_ps(v, vm), vr);
        if constexpr (HW) v = _mm512_mul_ps(v, _mm512_loadu_ps(w + i));
        if constexpr (HB) v = _mm512_add_ps(v, _mm512_loadu_ps(b + i));
        _mm512_storeu_ps(out + i, v);
    }
    for (; i < n; ++i) {
        float t = (in[i] - mean) * rstd;
        if constexpr (HW) t *= w[i];
        if constexpr (HB) t += b[i];
        out[i] = t;
    }
}

template <bool HW, bool HB, bool NT>
TP_NORM_TARGET_512
inline void apply_group_f32_512(const float* in, float* out,
                                int64_t channels, int64_t spatial,
                                float mean, float rstd,
                                const float* w, const float* b) {
    for (int64_t c = 0; c < channels; ++c) {
        const float wc = HW ? w[c] : 1.0f;
        const float bc = HB ? b[c] : 0.0f;
        const float scale = rstd * wc;
        const float shift = bc - scale * mean;
        const __m512 vscale = _mm512_set1_ps(scale);
        const __m512 vshift = _mm512_set1_ps(shift);
        const float* ip = in + c * spatial;
        float* op = out + c * spatial;
        int64_t s = 0;
        for (; s + 16 <= spatial; s += 16) {
            const __m512 v = _mm512_loadu_ps(ip + s);
            const __m512 y = _mm512_fmadd_ps(v, vscale, vshift);
            if constexpr (NT) _mm512_stream_ps(op + s, y);
            else _mm512_storeu_ps(op + s, y);
        }
        for (; s < spatial; ++s) op[s] = ip[s] * scale + shift;
    }
    if constexpr (NT) _mm_sfence();
}

TP_NORM_TARGET_512
inline void stats_f32_512(const float* x, int64_t n, float eps,
                          float* mean_out, float* rstd_out) {
    __m512 s0 = _mm512_setzero_ps(), s1 = _mm512_setzero_ps();
    __m512 s2 = _mm512_setzero_ps(), s3 = _mm512_setzero_ps();
    __m512 q0 = _mm512_setzero_ps(), q1 = _mm512_setzero_ps();
    __m512 q2 = _mm512_setzero_ps(), q3 = _mm512_setzero_ps();
    int64_t i = 0;
    for (; i + 64 <= n; i += 64) {
        const __m512 v0 = _mm512_loadu_ps(x + i);
        const __m512 v1 = _mm512_loadu_ps(x + i + 16);
        const __m512 v2 = _mm512_loadu_ps(x + i + 32);
        const __m512 v3 = _mm512_loadu_ps(x + i + 48);
        s0 = _mm512_add_ps(s0, v0);
        s1 = _mm512_add_ps(s1, v1);
        s2 = _mm512_add_ps(s2, v2);
        s3 = _mm512_add_ps(s3, v3);
        q0 = _mm512_fmadd_ps(v0, v0, q0);
        q1 = _mm512_fmadd_ps(v1, v1, q1);
        q2 = _mm512_fmadd_ps(v2, v2, q2);
        q3 = _mm512_fmadd_ps(v3, v3, q3);
    }
    for (; i + 16 <= n; i += 16) {
        const __m512 v0 = _mm512_loadu_ps(x + i);
        s0 = _mm512_add_ps(s0, v0);
        q0 = _mm512_fmadd_ps(v0, v0, q0);
    }
    __m512 s = _mm512_add_ps(_mm512_add_ps(s0, s1), _mm512_add_ps(s2, s3));
    __m512 q = _mm512_add_ps(_mm512_add_ps(q0, q1), _mm512_add_ps(q2, q3));
    alignas(64) float sb[16], qb[16];
    _mm512_storeu_ps(sb, s);
    _mm512_storeu_ps(qb, q);
    float sum = 0.f, sq = 0.f;
    for (int64_t k = 0; k < 16; ++k) { sum += sb[k]; sq += qb[k]; }
    for (; i < n; ++i) { float v = x[i]; sum += v; sq += v * v; }
    float mean = sum / static_cast<float>(n);
    float var = sq / static_cast<float>(n) - mean * mean;
    *mean_out = mean;
    *rstd_out = 1.0f / std::sqrt(var + eps);
}

template <bool HW, bool HB>
TP_NORM_TARGET_512
inline void apply_f64_512(const double* in, double* out, int64_t n,
                          double mean, double rstd, const double* w, const double* b) {
    const __m512d vm = _mm512_set1_pd(mean);
    const __m512d vr = _mm512_set1_pd(rstd);
    int64_t i = 0;
    for (; i + 8 <= n; i += 8) {
        __m512d v = _mm512_loadu_pd(in + i);
        v = _mm512_mul_pd(_mm512_sub_pd(v, vm), vr);
        if constexpr (HW) v = _mm512_mul_pd(v, _mm512_loadu_pd(w + i));
        if constexpr (HB) v = _mm512_add_pd(v, _mm512_loadu_pd(b + i));
        _mm512_storeu_pd(out + i, v);
    }
    for (; i < n; ++i) {
        double t = (in[i] - mean) * rstd;
        if constexpr (HW) t *= w[i];
        if constexpr (HB) t += b[i];
        out[i] = t;
    }
}

TP_NORM_TARGET_512
inline void stats_f64_512(const double* x, int64_t n, double eps,
                          double* mean_out, double* rstd_out) {
    __m512d s0 = _mm512_setzero_pd(), s1 = _mm512_setzero_pd();
    __m512d q0 = _mm512_setzero_pd(), q1 = _mm512_setzero_pd();
    int64_t i = 0;
    for (; i + 16 <= n; i += 16) {
        __m512d v0 = _mm512_loadu_pd(x + i);
        __m512d v1 = _mm512_loadu_pd(x + i + 8);
        s0 = _mm512_add_pd(s0, v0);
        s1 = _mm512_add_pd(s1, v1);
        q0 = _mm512_add_pd(q0, _mm512_mul_pd(v0, v0));
        q1 = _mm512_add_pd(q1, _mm512_mul_pd(v1, v1));
    }
    __m512d s = _mm512_add_pd(s0, s1);
    __m512d q = _mm512_add_pd(q0, q1);
    alignas(64) double sb[8], qb[8];
    _mm512_storeu_pd(sb, s);
    _mm512_storeu_pd(qb, q);
    double sum = 0.0, sq = 0.0;
    for (int64_t k = 0; k < 8; ++k) { sum += sb[k]; sq += qb[k]; }
    for (; i < n; ++i) { double v = x[i]; sum += v; sq += v * v; }
    double mean = sum / static_cast<double>(n);
    double var = sq / static_cast<double>(n) - mean * mean;
    *mean_out = mean;
    *rstd_out = 1.0 / std::sqrt(var + eps);
}

// ---------------------------------------------------------------------------
// 256-bit twins of the four row primitives above.  A part without the 512-bit
// ISA would otherwise run the scalar row loops, whose serial float reductions
// the compiler cannot vectorize.
// ---------------------------------------------------------------------------

template <bool HW, bool HB>
TP_NORM_TARGET_256
inline void apply_f32_256(const float* in, float* out, int64_t n,
                          float mean, float rstd, const float* w, const float* b) {
    const __m256 vm = _mm256_set1_ps(mean);
    const __m256 vr = _mm256_set1_ps(rstd);
    int64_t i = 0;
    for (; i + 8 <= n; i += 8) {
        __m256 v = _mm256_loadu_ps(in + i);
        v = _mm256_mul_ps(_mm256_sub_ps(v, vm), vr);
        if constexpr (HW) v = _mm256_mul_ps(v, _mm256_loadu_ps(w + i));
        if constexpr (HB) v = _mm256_add_ps(v, _mm256_loadu_ps(b + i));
        _mm256_storeu_ps(out + i, v);
    }
    for (; i < n; ++i) {
        float t = (in[i] - mean) * rstd;
        if constexpr (HW) t *= w[i];
        if constexpr (HB) t += b[i];
        out[i] = t;
    }
}

template <bool HW, bool HB>
TP_NORM_TARGET_256
inline void apply_group_f32_256(const float* in, float* out,
                                int64_t channels, int64_t spatial,
                                float mean, float rstd,
                                const float* w, const float* b) {
    for (int64_t c = 0; c < channels; ++c) {
        const float wc = HW ? w[c] : 1.0f;
        const float bc = HB ? b[c] : 0.0f;
        const float scale = rstd * wc;
        const float shift = bc - scale * mean;
        const __m256 vscale = _mm256_set1_ps(scale);
        const __m256 vshift = _mm256_set1_ps(shift);
        const float* ip = in + c * spatial;
        float* op = out + c * spatial;
        int64_t s = 0;
        for (; s + 8 <= spatial; s += 8) {
            const __m256 v = _mm256_loadu_ps(ip + s);
            _mm256_storeu_ps(op + s, _mm256_fmadd_ps(v, vscale, vshift));
        }
        for (; s < spatial; ++s) op[s] = ip[s] * scale + shift;
    }
}

TP_NORM_TARGET_256
inline void stats_f32_256(const float* x, int64_t n, float eps,
                          float* mean_out, float* rstd_out) {
    __m256 s0 = _mm256_setzero_ps(), s1 = _mm256_setzero_ps();
    __m256 s2 = _mm256_setzero_ps(), s3 = _mm256_setzero_ps();
    __m256 q0 = _mm256_setzero_ps(), q1 = _mm256_setzero_ps();
    __m256 q2 = _mm256_setzero_ps(), q3 = _mm256_setzero_ps();
    int64_t i = 0;
    for (; i + 32 <= n; i += 32) {
        const __m256 v0 = _mm256_loadu_ps(x + i);
        const __m256 v1 = _mm256_loadu_ps(x + i + 8);
        const __m256 v2 = _mm256_loadu_ps(x + i + 16);
        const __m256 v3 = _mm256_loadu_ps(x + i + 24);
        s0 = _mm256_add_ps(s0, v0);
        s1 = _mm256_add_ps(s1, v1);
        s2 = _mm256_add_ps(s2, v2);
        s3 = _mm256_add_ps(s3, v3);
        q0 = _mm256_fmadd_ps(v0, v0, q0);
        q1 = _mm256_fmadd_ps(v1, v1, q1);
        q2 = _mm256_fmadd_ps(v2, v2, q2);
        q3 = _mm256_fmadd_ps(v3, v3, q3);
    }
    for (; i + 8 <= n; i += 8) {
        const __m256 v0 = _mm256_loadu_ps(x + i);
        s0 = _mm256_add_ps(s0, v0);
        q0 = _mm256_fmadd_ps(v0, v0, q0);
    }
    __m256 s = _mm256_add_ps(_mm256_add_ps(s0, s1), _mm256_add_ps(s2, s3));
    __m256 q = _mm256_add_ps(_mm256_add_ps(q0, q1), _mm256_add_ps(q2, q3));
    alignas(32) float sb[8], qb[8];
    _mm256_storeu_ps(sb, s);
    _mm256_storeu_ps(qb, q);
    float sum = 0.f, sq = 0.f;
    for (int64_t k = 0; k < 8; ++k) { sum += sb[k]; sq += qb[k]; }
    for (; i < n; ++i) { float v = x[i]; sum += v; sq += v * v; }
    float mean = sum / static_cast<float>(n);
    float var = sq / static_cast<float>(n) - mean * mean;
    *mean_out = mean;
    *rstd_out = 1.0f / std::sqrt(var + eps);
}

template <bool HW, bool HB>
TP_NORM_TARGET_256
inline void apply_f64_256(const double* in, double* out, int64_t n,
                          double mean, double rstd, const double* w, const double* b) {
    const __m256d vm = _mm256_set1_pd(mean);
    const __m256d vr = _mm256_set1_pd(rstd);
    int64_t i = 0;
    for (; i + 4 <= n; i += 4) {
        __m256d v = _mm256_loadu_pd(in + i);
        v = _mm256_mul_pd(_mm256_sub_pd(v, vm), vr);
        if constexpr (HW) v = _mm256_mul_pd(v, _mm256_loadu_pd(w + i));
        if constexpr (HB) v = _mm256_add_pd(v, _mm256_loadu_pd(b + i));
        _mm256_storeu_pd(out + i, v);
    }
    for (; i < n; ++i) {
        double t = (in[i] - mean) * rstd;
        if constexpr (HW) t *= w[i];
        if constexpr (HB) t += b[i];
        out[i] = t;
    }
}

TP_NORM_TARGET_256
inline void stats_f64_256(const double* x, int64_t n, double eps,
                          double* mean_out, double* rstd_out) {
    __m256d s0 = _mm256_setzero_pd(), s1 = _mm256_setzero_pd();
    __m256d q0 = _mm256_setzero_pd(), q1 = _mm256_setzero_pd();
    int64_t i = 0;
    for (; i + 8 <= n; i += 8) {
        __m256d v0 = _mm256_loadu_pd(x + i);
        __m256d v1 = _mm256_loadu_pd(x + i + 4);
        s0 = _mm256_add_pd(s0, v0);
        s1 = _mm256_add_pd(s1, v1);
        q0 = _mm256_add_pd(q0, _mm256_mul_pd(v0, v0));
        q1 = _mm256_add_pd(q1, _mm256_mul_pd(v1, v1));
    }
    __m256d s = _mm256_add_pd(s0, s1);
    __m256d q = _mm256_add_pd(q0, q1);
    alignas(32) double sb[4], qb[4];
    _mm256_storeu_pd(sb, s);
    _mm256_storeu_pd(qb, q);
    double sum = 0.0, sq = 0.0;
    for (int64_t k = 0; k < 4; ++k) { sum += sb[k]; sq += qb[k]; }
    for (; i < n; ++i) { double v = x[i]; sum += v; sq += v * v; }
    double mean = sum / static_cast<double>(n);
    double var = sq / static_cast<double>(n) - mean * mean;
    *mean_out = mean;
    *rstd_out = 1.0 / std::sqrt(var + eps);
}

// ---------------------------------------------------------------------------
// Batch-norm primitives.  The per-plane output is an affine map of the input
// with plane-constant scale/bias: y = x * alpha + beta.
// ---------------------------------------------------------------------------

// Float32 in / Float32 out affine plane.
TP_NORM_TARGET_512
inline void plane_affine_f32_512(const float* in, float* out, int64_t n, float a, float b) {
    const __m512 va = _mm512_set1_ps(a);
    const __m512 vb = _mm512_set1_ps(b);
    int64_t i = 0;
    for (; i + 16 <= n; i += 16) {
        __m512 v = _mm512_loadu_ps(in + i);
        _mm512_storeu_ps(out + i, _mm512_fmadd_ps(v, va, vb));
    }
    for (; i < n; ++i) out[i] = in[i] * a + b;
}

// Float32 data with double-precision accumulators: sum and sum of squares.
TP_NORM_TARGET_512
inline void acc_stats_f64_512(const float* p, int64_t n, double& s, double& q) {
    __m512d s0 = _mm512_setzero_pd(), s1 = _mm512_setzero_pd();
    __m512d q0 = _mm512_setzero_pd(), q1 = _mm512_setzero_pd();
    int64_t i = 0;
    for (; i + 16 <= n; i += 16) {
        __m512d v0 = _mm512_cvtps_pd(_mm256_loadu_ps(p + i));
        __m512d v1 = _mm512_cvtps_pd(_mm256_loadu_ps(p + i + 8));
        s0 = _mm512_add_pd(s0, v0);
        q0 = _mm512_fmadd_pd(v0, v0, q0);
        s1 = _mm512_add_pd(s1, v1);
        q1 = _mm512_fmadd_pd(v1, v1, q1);
    }
    s0 = _mm512_add_pd(s0, s1);
    q0 = _mm512_add_pd(q0, q1);
    alignas(64) double sb[8], qb[8];
    _mm512_storeu_pd(sb, s0);
    _mm512_storeu_pd(qb, q0);
    for (int64_t k = 0; k < 8; ++k) { s += sb[k]; q += qb[k]; }
    for (; i < n; ++i) { double v = static_cast<double>(p[i]); s += v; q += v * v; }
}

// Float32 data with double accumulators: sum(dy) and sum(dy * x) in one pass.
TP_NORM_TARGET_512
inline void acc_dot2_f64_512(const float* dy, const float* x, int64_t n,
                             double& s, double& d) {
    __m512d s0 = _mm512_setzero_pd(), d0 = _mm512_setzero_pd();
    __m512d s1 = _mm512_setzero_pd(), d1 = _mm512_setzero_pd();
    int64_t i = 0;
    for (; i + 16 <= n; i += 16) {
        __m512d y0 = _mm512_cvtps_pd(_mm256_loadu_ps(dy + i));
        __m512d y1 = _mm512_cvtps_pd(_mm256_loadu_ps(dy + i + 8));
        __m512d x0 = _mm512_cvtps_pd(_mm256_loadu_ps(x + i));
        __m512d x1 = _mm512_cvtps_pd(_mm256_loadu_ps(x + i + 8));
        s0 = _mm512_add_pd(s0, y0);
        d0 = _mm512_fmadd_pd(y0, x0, d0);
        s1 = _mm512_add_pd(s1, y1);
        d1 = _mm512_fmadd_pd(y1, x1, d1);
    }
    s0 = _mm512_add_pd(s0, s1);
    d0 = _mm512_add_pd(d0, d1);
    alignas(64) double sb[8], db[8];
    _mm512_storeu_pd(sb, s0);
    _mm512_storeu_pd(db, d0);
    for (int64_t k = 0; k < 8; ++k) { s += sb[k]; d += db[k]; }
    for (; i < n; ++i) {
        double y = static_cast<double>(dy[i]);
        s += y;
        d += y * static_cast<double>(x[i]);
    }
}

// Training-mode grad_input for one plane:
//   dx = (dy - grad_mean - (x - mean) * k) * rstd * w
// where k = dotp * rstd^2 / M, grad_mean = sum(dy) / M (both plane-constant).
TP_NORM_TARGET_512
inline void plane_bn_dx_f32_512(const float* x, const float* dy, float* out, int64_t n,
                                float mean, float k, float grad_mean, float rstd, float w) {
    const __m512 vm = _mm512_set1_ps(mean);
    const __m512 vk = _mm512_set1_ps(k);
    const __m512 vg = _mm512_set1_ps(grad_mean);
    const __m512 vr = _mm512_set1_ps(rstd);
    const __m512 vw = _mm512_set1_ps(w);
    int64_t i = 0;
    for (; i + 16 <= n; i += 16) {
        __m512 vx = _mm512_loadu_ps(x + i);
        __m512 vdy = _mm512_loadu_ps(dy + i);
        __m512 t = _mm512_mul_ps(_mm512_sub_ps(vx, vm), vk);
        __m512 u = _mm512_sub_ps(_mm512_sub_ps(vdy, vg), t);
        __m512 r = _mm512_mul_ps(u, vr);
        _mm512_storeu_ps(out + i, _mm512_mul_ps(r, vw));
    }
    for (; i < n; ++i) {
        out[i] = (dy[i] - grad_mean - (x[i] - mean) * k) * rstd * w;
    }
}

// Eval-mode grad_input for one plane: dx = dy * scale.
TP_NORM_TARGET_512
inline void plane_scale_f32_512(const float* dy, float* out, int64_t n, float scale) {
    const __m512 vs = _mm512_set1_ps(scale);
    int64_t i = 0;
    for (; i + 16 <= n; i += 16) {
        _mm512_storeu_ps(out + i, _mm512_mul_ps(_mm512_loadu_ps(dy + i), vs));
    }
    for (; i < n; ++i) out[i] = dy[i] * scale;
}

// ---------------------------------------------------------------------------
// Layer-norm backward primitives (float).  Per row:
//   s_dy      = sum(dy * w)
//   s_dy_xhat = sum(dy * w * x_hat),  x_hat = (x - mean) * rstd
// and
//   grad = term1 * (M * dy * w - s_dy - x_hat * s_dy_xhat).
// ---------------------------------------------------------------------------

template <bool HW>
TP_NORM_TARGET_512
inline void ln_bwd_stats_f32_512(const float* dy, const float* x, const float* w,
                                 int64_t n, float mean, float rstd,
                                 float* s_dy, float* s_dy_xhat) {
    const __m512 vm = _mm512_set1_ps(mean);
    const __m512 vr = _mm512_set1_ps(rstd);
    __m512 a0 = _mm512_setzero_ps(), a1 = _mm512_setzero_ps();
    __m512 b0 = _mm512_setzero_ps(), b1 = _mm512_setzero_ps();
    int64_t i = 0;
    for (; i + 32 <= n; i += 32) {
        __m512 y0 = _mm512_loadu_ps(dy + i);
        __m512 y1 = _mm512_loadu_ps(dy + i + 16);
        if constexpr (HW) {
            y0 = _mm512_mul_ps(y0, _mm512_loadu_ps(w + i));
            y1 = _mm512_mul_ps(y1, _mm512_loadu_ps(w + i + 16));
        }
        __m512 x0 = _mm512_mul_ps(_mm512_sub_ps(_mm512_loadu_ps(x + i), vm), vr);
        __m512 x1 = _mm512_mul_ps(_mm512_sub_ps(_mm512_loadu_ps(x + i + 16), vm), vr);
        a0 = _mm512_add_ps(a0, y0);
        a1 = _mm512_add_ps(a1, y1);
        b0 = _mm512_fmadd_ps(y0, x0, b0);
        b1 = _mm512_fmadd_ps(y1, x1, b1);
    }
    __m512 a = _mm512_add_ps(a0, a1);
    __m512 b = _mm512_add_ps(b0, b1);
    alignas(64) float ab[16], bb[16];
    _mm512_storeu_ps(ab, a);
    _mm512_storeu_ps(bb, b);
    float sa = 0.f, sb = 0.f;
    for (int64_t k = 0; k < 16; ++k) { sa += ab[k]; sb += bb[k]; }
    for (; i < n; ++i) {
        float y = dy[i];
        if constexpr (HW) y *= w[i];
        float xh = (x[i] - mean) * rstd;
        sa += y;
        sb += y * xh;
    }
    *s_dy = sa;
    *s_dy_xhat = sb;
}

template <bool HW>
TP_NORM_TARGET_512
inline void ln_bwd_apply_f32_512(const float* dy, const float* x, const float* w,
                                 float* out, int64_t n, float mean, float rstd,
                                 float term1, float M, float s_dy, float s_dy_xhat) {
    const __m512 vm = _mm512_set1_ps(mean);
    const __m512 vr = _mm512_set1_ps(rstd);
    const __m512 vt1 = _mm512_set1_ps(term1);
    const __m512 vmM = _mm512_set1_ps(M);
    const __m512 vsd = _mm512_set1_ps(s_dy);
    const __m512 vsx = _mm512_set1_ps(s_dy_xhat);
    int64_t i = 0;
    for (; i + 16 <= n; i += 16) {
        __m512 vdy = _mm512_loadu_ps(dy + i);
        if constexpr (HW) vdy = _mm512_mul_ps(vdy, _mm512_loadu_ps(w + i));
        __m512 xh = _mm512_mul_ps(_mm512_sub_ps(_mm512_loadu_ps(x + i), vm), vr);
        __m512 t = _mm512_mul_ps(vdy, vmM);
        t = _mm512_sub_ps(t, vsd);
        t = _mm512_fnmadd_ps(xh, vsx, t);
        _mm512_storeu_ps(out + i, _mm512_mul_ps(t, vt1));
    }
    for (; i < n; ++i) {
        float y = dy[i];
        if constexpr (HW) y *= w[i];
        float xh = (x[i] - mean) * rstd;
        out[i] = term1 * (M * y - s_dy - xh * s_dy_xhat);
    }
}

// Group-norm backward: one channel plane of a group row.
//   grad = term1 * (M * dy * wc - s_dy - x_hat * s_dy_xhat)
template <bool UseW>
TP_NORM_TARGET_512
inline void gn_bwd_plane_f32_512(const float* x, const float* dy, float* out,
                                 int64_t spatial, float mean, float rstd, float wc,
                                 float term1, float M, float s_dy, float s_dy_xhat) {
    const __m512 vm = _mm512_set1_ps(mean);
    const __m512 vr = _mm512_set1_ps(rstd);
    const __m512 vw = _mm512_set1_ps(wc);
    const __m512 vt1 = _mm512_set1_ps(term1);
    const __m512 vmM = _mm512_set1_ps(M);
    const __m512 vsd = _mm512_set1_ps(s_dy);
    const __m512 vsx = _mm512_set1_ps(s_dy_xhat);
    int64_t s = 0;
    for (; s + 16 <= spatial; s += 16) {
        __m512 vdy = _mm512_loadu_ps(dy + s);
        if constexpr (UseW) vdy = _mm512_mul_ps(vdy, vw);
        __m512 xh = _mm512_mul_ps(_mm512_sub_ps(_mm512_loadu_ps(x + s), vm), vr);
        __m512 t = _mm512_mul_ps(vdy, vmM);
        t = _mm512_sub_ps(t, vsd);
        t = _mm512_fnmadd_ps(xh, vsx, t);
        _mm512_storeu_ps(out + s, _mm512_mul_ps(t, vt1));
    }
    for (; s < spatial; ++s) {
        float y = dy[s];
        if constexpr (UseW) y *= wc;
        float xh = (x[s] - mean) * rstd;
        out[s] = term1 * (M * y - s_dy - xh * s_dy_xhat);
    }
}

// ---------------------------------------------------------------------------
// 256-bit twins of the backward and batch-norm primitives.  A part without the
// 512-bit unit would otherwise run the plain loops below, which the compiler
// cannot turn into vector code because the accumulators are references and the
// reduction is not reassociable.
// ---------------------------------------------------------------------------

TP_NORM_TARGET_256
inline void plane_affine_f32_256(const float* in, float* out, int64_t n, float a, float b) {
    const __m256 va = _mm256_set1_ps(a);
    const __m256 vb = _mm256_set1_ps(b);
    int64_t i = 0;
    for (; i + 8 <= n; i += 8) {
        __m256 v = _mm256_loadu_ps(in + i);
        _mm256_storeu_ps(out + i, _mm256_fmadd_ps(v, va, vb));
    }
    for (; i < n; ++i) out[i] = in[i] * a + b;
}

TP_NORM_TARGET_256
inline void acc_stats_f64_256(const float* p, int64_t n, double& s, double& q) {
    __m256d s0 = _mm256_setzero_pd(), s1 = _mm256_setzero_pd();
    __m256d q0 = _mm256_setzero_pd(), q1 = _mm256_setzero_pd();
    int64_t i = 0;
    for (; i + 8 <= n; i += 8) {
        __m256d v0 = _mm256_cvtps_pd(_mm_loadu_ps(p + i));
        __m256d v1 = _mm256_cvtps_pd(_mm_loadu_ps(p + i + 4));
        s0 = _mm256_add_pd(s0, v0);
        q0 = _mm256_fmadd_pd(v0, v0, q0);
        s1 = _mm256_add_pd(s1, v1);
        q1 = _mm256_fmadd_pd(v1, v1, q1);
    }
    s0 = _mm256_add_pd(s0, s1);
    q0 = _mm256_add_pd(q0, q1);
    alignas(32) double sb[4], qb[4];
    _mm256_storeu_pd(sb, s0);
    _mm256_storeu_pd(qb, q0);
    for (int64_t k = 0; k < 4; ++k) { s += sb[k]; q += qb[k]; }
    for (; i < n; ++i) { double v = static_cast<double>(p[i]); s += v; q += v * v; }
}

TP_NORM_TARGET_256
inline void acc_dot2_f64_256(const float* dy, const float* x, int64_t n,
                             double& s, double& d) {
    __m256d s0 = _mm256_setzero_pd(), d0 = _mm256_setzero_pd();
    __m256d s1 = _mm256_setzero_pd(), d1 = _mm256_setzero_pd();
    int64_t i = 0;
    for (; i + 8 <= n; i += 8) {
        __m256d y0 = _mm256_cvtps_pd(_mm_loadu_ps(dy + i));
        __m256d y1 = _mm256_cvtps_pd(_mm_loadu_ps(dy + i + 4));
        __m256d x0 = _mm256_cvtps_pd(_mm_loadu_ps(x + i));
        __m256d x1 = _mm256_cvtps_pd(_mm_loadu_ps(x + i + 4));
        s0 = _mm256_add_pd(s0, y0);
        d0 = _mm256_fmadd_pd(y0, x0, d0);
        s1 = _mm256_add_pd(s1, y1);
        d1 = _mm256_fmadd_pd(y1, x1, d1);
    }
    s0 = _mm256_add_pd(s0, s1);
    d0 = _mm256_add_pd(d0, d1);
    alignas(32) double sb[4], db[4];
    _mm256_storeu_pd(sb, s0);
    _mm256_storeu_pd(db, d0);
    for (int64_t k = 0; k < 4; ++k) { s += sb[k]; d += db[k]; }
    for (; i < n; ++i) {
        double y = static_cast<double>(dy[i]);
        s += y;
        d += y * static_cast<double>(x[i]);
    }
}

TP_NORM_TARGET_256
inline void plane_bn_dx_f32_256(const float* x, const float* dy, float* out, int64_t n,
                                float mean, float k, float grad_mean, float rstd, float w) {
    const __m256 vm = _mm256_set1_ps(mean);
    const __m256 vk = _mm256_set1_ps(k);
    const __m256 vg = _mm256_set1_ps(grad_mean);
    const __m256 vr = _mm256_set1_ps(rstd);
    const __m256 vw = _mm256_set1_ps(w);
    int64_t i = 0;
    for (; i + 8 <= n; i += 8) {
        __m256 vx = _mm256_loadu_ps(x + i);
        __m256 vdy = _mm256_loadu_ps(dy + i);
        __m256 t = _mm256_mul_ps(_mm256_sub_ps(vx, vm), vk);
        __m256 u = _mm256_sub_ps(_mm256_sub_ps(vdy, vg), t);
        __m256 r = _mm256_mul_ps(u, vr);
        _mm256_storeu_ps(out + i, _mm256_mul_ps(r, vw));
    }
    for (; i < n; ++i) {
        out[i] = (dy[i] - grad_mean - (x[i] - mean) * k) * rstd * w;
    }
}

TP_NORM_TARGET_256
inline void plane_scale_f32_256(const float* dy, float* out, int64_t n, float scale) {
    const __m256 vs = _mm256_set1_ps(scale);
    int64_t i = 0;
    for (; i + 8 <= n; i += 8) {
        _mm256_storeu_ps(out + i, _mm256_mul_ps(_mm256_loadu_ps(dy + i), vs));
    }
    for (; i < n; ++i) out[i] = dy[i] * scale;
}

template <bool HW>
TP_NORM_TARGET_256
inline void ln_bwd_stats_f32_256(const float* dy, const float* x, const float* w,
                                 int64_t n, float mean, float rstd,
                                 float* s_dy, float* s_dy_xhat) {
    const __m256 vm = _mm256_set1_ps(mean);
    const __m256 vr = _mm256_set1_ps(rstd);
    __m256 a0 = _mm256_setzero_ps(), a1 = _mm256_setzero_ps();
    __m256 b0 = _mm256_setzero_ps(), b1 = _mm256_setzero_ps();
    int64_t i = 0;
    for (; i + 16 <= n; i += 16) {
        __m256 y0 = _mm256_loadu_ps(dy + i);
        __m256 y1 = _mm256_loadu_ps(dy + i + 8);
        if constexpr (HW) {
            y0 = _mm256_mul_ps(y0, _mm256_loadu_ps(w + i));
            y1 = _mm256_mul_ps(y1, _mm256_loadu_ps(w + i + 8));
        }
        __m256 x0 = _mm256_mul_ps(_mm256_sub_ps(_mm256_loadu_ps(x + i), vm), vr);
        __m256 x1 = _mm256_mul_ps(_mm256_sub_ps(_mm256_loadu_ps(x + i + 8), vm), vr);
        a0 = _mm256_add_ps(a0, y0);
        a1 = _mm256_add_ps(a1, y1);
        b0 = _mm256_fmadd_ps(y0, x0, b0);
        b1 = _mm256_fmadd_ps(y1, x1, b1);
    }
    __m256 a = _mm256_add_ps(a0, a1);
    __m256 b = _mm256_add_ps(b0, b1);
    alignas(32) float ab[8], bb[8];
    _mm256_storeu_ps(ab, a);
    _mm256_storeu_ps(bb, b);
    float sa = 0.f, sb = 0.f;
    for (int64_t k = 0; k < 8; ++k) { sa += ab[k]; sb += bb[k]; }
    for (; i < n; ++i) {
        float y = dy[i];
        if constexpr (HW) y *= w[i];
        float xh = (x[i] - mean) * rstd;
        sa += y;
        sb += y * xh;
    }
    *s_dy = sa;
    *s_dy_xhat = sb;
}

template <bool HW>
TP_NORM_TARGET_256
inline void ln_bwd_apply_f32_256(const float* dy, const float* x, const float* w,
                                 float* out, int64_t n, float mean, float rstd,
                                 float term1, float M, float s_dy, float s_dy_xhat) {
    const __m256 vm = _mm256_set1_ps(mean);
    const __m256 vr = _mm256_set1_ps(rstd);
    const __m256 vt1 = _mm256_set1_ps(term1);
    const __m256 vmM = _mm256_set1_ps(M);
    const __m256 vsd = _mm256_set1_ps(s_dy);
    const __m256 vsx = _mm256_set1_ps(s_dy_xhat);
    int64_t i = 0;
    for (; i + 8 <= n; i += 8) {
        __m256 vdy = _mm256_loadu_ps(dy + i);
        if constexpr (HW) vdy = _mm256_mul_ps(vdy, _mm256_loadu_ps(w + i));
        __m256 xh = _mm256_mul_ps(_mm256_sub_ps(_mm256_loadu_ps(x + i), vm), vr);
        __m256 t = _mm256_mul_ps(vdy, vmM);
        t = _mm256_sub_ps(t, vsd);
        t = _mm256_fnmadd_ps(xh, vsx, t);
        _mm256_storeu_ps(out + i, _mm256_mul_ps(t, vt1));
    }
    for (; i < n; ++i) {
        float y = dy[i];
        if constexpr (HW) y *= w[i];
        float xh = (x[i] - mean) * rstd;
        out[i] = term1 * (M * y - s_dy - xh * s_dy_xhat);
    }
}

template <bool UseW>
TP_NORM_TARGET_256
inline void gn_bwd_plane_f32_256(const float* x, const float* dy, float* out,
                                 int64_t spatial, float mean, float rstd, float wc,
                                 float term1, float M, float s_dy, float s_dy_xhat) {
    const __m256 vm = _mm256_set1_ps(mean);
    const __m256 vr = _mm256_set1_ps(rstd);
    const __m256 vw = _mm256_set1_ps(wc);
    const __m256 vt1 = _mm256_set1_ps(term1);
    const __m256 vmM = _mm256_set1_ps(M);
    const __m256 vsd = _mm256_set1_ps(s_dy);
    const __m256 vsx = _mm256_set1_ps(s_dy_xhat);
    int64_t s = 0;
    for (; s + 8 <= spatial; s += 8) {
        __m256 vdy = _mm256_loadu_ps(dy + s);
        if constexpr (UseW) vdy = _mm256_mul_ps(vdy, vw);
        __m256 xh = _mm256_mul_ps(_mm256_sub_ps(_mm256_loadu_ps(x + s), vm), vr);
        __m256 t = _mm256_mul_ps(vdy, vmM);
        t = _mm256_sub_ps(t, vsd);
        t = _mm256_fnmadd_ps(xh, vsx, t);
        _mm256_storeu_ps(out + s, _mm256_mul_ps(t, vt1));
    }
    for (; s < spatial; ++s) {
        float y = dy[s];
        if constexpr (UseW) y *= wc;
        float xh = (x[s] - mean) * rstd;
        out[s] = term1 * (M * y - s_dy - xh * s_dy_xhat);
    }
}

#elif defined(__aarch64__)

inline void stats_f32_neon(const float* x, int64_t n, float eps,
                           float* mean_out, float* rstd_out) {
    float32x4_t s0 = vdupq_n_f32(0.0f), s1 = s0, s2 = s0, s3 = s0;
    float32x4_t q0 = vdupq_n_f32(0.0f), q1 = q0, q2 = q0, q3 = q0;
    int64_t i = 0;
    for (; i + 16 <= n; i += 16) {
        const float32x4_t v0 = vld1q_f32(x + i);
        const float32x4_t v1 = vld1q_f32(x + i + 4);
        const float32x4_t v2 = vld1q_f32(x + i + 8);
        const float32x4_t v3 = vld1q_f32(x + i + 12);
        s0 = vaddq_f32(s0, v0);
        s1 = vaddq_f32(s1, v1);
        s2 = vaddq_f32(s2, v2);
        s3 = vaddq_f32(s3, v3);
        q0 = vfmaq_f32(q0, v0, v0);
        q1 = vfmaq_f32(q1, v1, v1);
        q2 = vfmaq_f32(q2, v2, v2);
        q3 = vfmaq_f32(q3, v3, v3);
    }
    s0 = vaddq_f32(vaddq_f32(s0, s1), vaddq_f32(s2, s3));
    q0 = vaddq_f32(vaddq_f32(q0, q1), vaddq_f32(q2, q3));
    for (; i + 4 <= n; i += 4) {
        const float32x4_t v = vld1q_f32(x + i);
        s0 = vaddq_f32(s0, v);
        q0 = vfmaq_f32(q0, v, v);
    }
    float sum = vaddvq_f32(s0);
    float sq = vaddvq_f32(q0);
    for (; i < n; ++i) { const float v = x[i]; sum += v; sq += v * v; }
    const float inv_n = 1.0f / static_cast<float>(n);
    const float mean = sum * inv_n;
    const float var = sq * inv_n - mean * mean;
    *mean_out = mean;
    *rstd_out = 1.0f / std::sqrt(var + eps);
}

template <bool HW, bool HB>
inline void apply_f32_neon(const float* in, float* out, int64_t n,
                           float mean, float rstd, const float* w, const float* b) {
    const float32x4_t vr = vdupq_n_f32(rstd);
    const float32x4_t vshift = vdupq_n_f32(-mean * rstd);
    int64_t i = 0;
    for (; i + 16 <= n; i += 16) {
        float32x4_t v0 = vfmaq_f32(vshift, vld1q_f32(in + i), vr);
        float32x4_t v1 = vfmaq_f32(vshift, vld1q_f32(in + i + 4), vr);
        float32x4_t v2 = vfmaq_f32(vshift, vld1q_f32(in + i + 8), vr);
        float32x4_t v3 = vfmaq_f32(vshift, vld1q_f32(in + i + 12), vr);
        if constexpr (HW && HB) {
            v0 = vfmaq_f32(vld1q_f32(b + i), v0, vld1q_f32(w + i));
            v1 = vfmaq_f32(vld1q_f32(b + i + 4), v1, vld1q_f32(w + i + 4));
            v2 = vfmaq_f32(vld1q_f32(b + i + 8), v2, vld1q_f32(w + i + 8));
            v3 = vfmaq_f32(vld1q_f32(b + i + 12), v3, vld1q_f32(w + i + 12));
        } else {
            if constexpr (HW) {
                v0 = vmulq_f32(v0, vld1q_f32(w + i));
                v1 = vmulq_f32(v1, vld1q_f32(w + i + 4));
                v2 = vmulq_f32(v2, vld1q_f32(w + i + 8));
                v3 = vmulq_f32(v3, vld1q_f32(w + i + 12));
            }
            if constexpr (HB) {
                v0 = vaddq_f32(v0, vld1q_f32(b + i));
                v1 = vaddq_f32(v1, vld1q_f32(b + i + 4));
                v2 = vaddq_f32(v2, vld1q_f32(b + i + 8));
                v3 = vaddq_f32(v3, vld1q_f32(b + i + 12));
            }
        }
        vst1q_f32(out + i, v0);
        vst1q_f32(out + i + 4, v1);
        vst1q_f32(out + i + 8, v2);
        vst1q_f32(out + i + 12, v3);
    }
    for (; i + 4 <= n; i += 4) {
        float32x4_t v = vfmaq_f32(vshift, vld1q_f32(in + i), vr);
        if constexpr (HW && HB) v = vfmaq_f32(vld1q_f32(b + i), v, vld1q_f32(w + i));
        else {
            if constexpr (HW) v = vmulq_f32(v, vld1q_f32(w + i));
            if constexpr (HB) v = vaddq_f32(v, vld1q_f32(b + i));
        }
        vst1q_f32(out + i, v);
    }
    for (; i < n; ++i) {
        float t = (in[i] - mean) * rstd;
        if constexpr (HW) t *= w[i];
        if constexpr (HB) t += b[i];
        out[i] = t;
    }
}

template <bool HW, bool HB>
inline void apply_group_f32_neon(const float* in, float* out,
                                 int64_t channels, int64_t spatial,
                                 float mean, float rstd,
                                 const float* w, const float* b) {
    for (int64_t c = 0; c < channels; ++c) {
        const float wc = HW ? w[c] : 1.0f;
        const float bc = HB ? b[c] : 0.0f;
        const float scale = rstd * wc;
        const float shift = bc - scale * mean;
        const float32x4_t vscale = vdupq_n_f32(scale);
        const float32x4_t vshift = vdupq_n_f32(shift);
        const float* ip = in + c * spatial;
        float* op = out + c * spatial;
        int64_t s = 0;
        for (; s + 16 <= spatial; s += 16) {
            vst1q_f32(op + s, vfmaq_f32(vshift, vld1q_f32(ip + s), vscale));
            vst1q_f32(op + s + 4, vfmaq_f32(vshift, vld1q_f32(ip + s + 4), vscale));
            vst1q_f32(op + s + 8, vfmaq_f32(vshift, vld1q_f32(ip + s + 8), vscale));
            vst1q_f32(op + s + 12, vfmaq_f32(vshift, vld1q_f32(ip + s + 12), vscale));
        }
        for (; s + 4 <= spatial; s += 4) {
            vst1q_f32(op + s, vfmaq_f32(vshift, vld1q_f32(ip + s), vscale));
        }
        for (; s < spatial; ++s) op[s] = ip[s] * scale + shift;
    }
}

inline void stats_f64_neon(const double* x, int64_t n, double eps,
                           double* mean_out, double* rstd_out) {
    float64x2_t s0 = vdupq_n_f64(0.0), s1 = s0;
    float64x2_t q0 = vdupq_n_f64(0.0), q1 = q0;
    int64_t i = 0;
    for (; i + 4 <= n; i += 4) {
        const float64x2_t v0 = vld1q_f64(x + i);
        const float64x2_t v1 = vld1q_f64(x + i + 2);
        s0 = vaddq_f64(s0, v0);
        s1 = vaddq_f64(s1, v1);
        q0 = vfmaq_f64(q0, v0, v0);
        q1 = vfmaq_f64(q1, v1, v1);
    }
    s0 = vaddq_f64(s0, s1);
    q0 = vaddq_f64(q0, q1);
    double sum = vaddvq_f64(s0), sq = vaddvq_f64(q0);
    for (; i < n; ++i) { const double v = x[i]; sum += v; sq += v * v; }
    const double mean = sum / static_cast<double>(n);
    const double var = sq / static_cast<double>(n) - mean * mean;
    *mean_out = mean;
    *rstd_out = 1.0 / std::sqrt(var + eps);
}

template <bool HW, bool HB>
inline void apply_f64_neon(const double* in, double* out, int64_t n,
                           double mean, double rstd, const double* w, const double* b) {
    const float64x2_t vm = vdupq_n_f64(mean);
    const float64x2_t vr = vdupq_n_f64(rstd);
    int64_t i = 0;
    for (; i + 2 <= n; i += 2) {
        float64x2_t v = vmulq_f64(vsubq_f64(vld1q_f64(in + i), vm), vr);
        if constexpr (HW) v = vmulq_f64(v, vld1q_f64(w + i));
        if constexpr (HB) v = vaddq_f64(v, vld1q_f64(b + i));
        vst1q_f64(out + i, v);
    }
    for (; i < n; ++i) {
        double t = (in[i] - mean) * rstd;
        if constexpr (HW) t *= w[i];
        if constexpr (HB) t += b[i];
        out[i] = t;
    }
}

inline void plane_affine_f32_neon(const float* in, float* out, int64_t n, float a, float b) {
    const float32x4_t va = vdupq_n_f32(a), vb = vdupq_n_f32(b);
    int64_t i = 0;
    for (; i + 16 <= n; i += 16) {
        vst1q_f32(out + i, vfmaq_f32(vb, vld1q_f32(in + i), va));
        vst1q_f32(out + i + 4, vfmaq_f32(vb, vld1q_f32(in + i + 4), va));
        vst1q_f32(out + i + 8, vfmaq_f32(vb, vld1q_f32(in + i + 8), va));
        vst1q_f32(out + i + 12, vfmaq_f32(vb, vld1q_f32(in + i + 12), va));
    }
    for (; i + 4 <= n; i += 4) vst1q_f32(out + i, vfmaq_f32(vb, vld1q_f32(in + i), va));
    for (; i < n; ++i) out[i] = in[i] * a + b;
}

inline void acc_stats_f64_neon(const float* p, int64_t n, double& s, double& q) {
    float64x2_t s0 = vdupq_n_f64(0.0), s1 = s0;
    float64x2_t q0 = vdupq_n_f64(0.0), q1 = q0;
    int64_t i = 0;
    for (; i + 4 <= n; i += 4) {
        const float32x4_t vf = vld1q_f32(p + i);
        const float64x2_t d0 = vcvt_f64_f32(vget_low_f32(vf));
        const float64x2_t d1 = vcvt_high_f64_f32(vf);
        s0 = vaddq_f64(s0, d0);
        s1 = vaddq_f64(s1, d1);
        q0 = vfmaq_f64(q0, d0, d0);
        q1 = vfmaq_f64(q1, d1, d1);
    }
    s += vaddvq_f64(vaddq_f64(s0, s1));
    q += vaddvq_f64(vaddq_f64(q0, q1));
    for (; i < n; ++i) { const double v = static_cast<double>(p[i]); s += v; q += v * v; }
}

inline void acc_dot2_f64_neon(const float* dy, const float* x, int64_t n,
                              double& s, double& d) {
    float64x2_t s0 = vdupq_n_f64(0.0), s1 = s0;
    float64x2_t d0 = vdupq_n_f64(0.0), d1 = d0;
    int64_t i = 0;
    for (; i + 4 <= n; i += 4) {
        const float32x4_t yf = vld1q_f32(dy + i);
        const float32x4_t xf = vld1q_f32(x + i);
        const float64x2_t y0 = vcvt_f64_f32(vget_low_f32(yf));
        const float64x2_t y1 = vcvt_high_f64_f32(yf);
        const float64x2_t x0 = vcvt_f64_f32(vget_low_f32(xf));
        const float64x2_t x1 = vcvt_high_f64_f32(xf);
        s0 = vaddq_f64(s0, y0);
        s1 = vaddq_f64(s1, y1);
        d0 = vfmaq_f64(d0, y0, x0);
        d1 = vfmaq_f64(d1, y1, x1);
    }
    s += vaddvq_f64(vaddq_f64(s0, s1));
    d += vaddvq_f64(vaddq_f64(d0, d1));
    for (; i < n; ++i) {
        const double y = static_cast<double>(dy[i]);
        s += y;
        d += y * static_cast<double>(x[i]);
    }
}

#endif  // __x86_64__ / __aarch64__

// ---------------------------------------------------------------------------
// Width-agnostic entries for the row primitives.  A call site uses these so it
// names no instruction set: the widest vector body the part supports runs, and
// below that the same arithmetic happens in a plain loop.
// ---------------------------------------------------------------------------

inline void stats_f32(const float* x, int64_t n, float eps,
                      float* mean_out, float* rstd_out) {
#if defined(__x86_64__) || defined(_M_X64)
    if (avx512_ok()) { stats_f32_512(x, n, eps, mean_out, rstd_out); return; }
    if (avx2_ok()) { stats_f32_256(x, n, eps, mean_out, rstd_out); return; }
#elif defined(__aarch64__)
    stats_f32_neon(x, n, eps, mean_out, rstd_out);
    return;
#endif
    float sum = 0.f, sq = 0.f;
    for (int64_t i = 0; i < n; ++i) {
        const float v = x[i];
        sum += v;
        sq += v * v;
    }
    const float mean = sum / static_cast<float>(n);
    const float var = sq / static_cast<float>(n) - mean * mean;
    *mean_out = mean;
    *rstd_out = 1.0f / std::sqrt(var + eps);
}

template <bool HW, bool HB>
inline void apply_f32(const float* in, float* out, int64_t n,
                      float mean, float rstd, const float* w, const float* b) {
#if defined(__x86_64__) || defined(_M_X64)
    if (avx512_ok()) { apply_f32_512<HW, HB>(in, out, n, mean, rstd, w, b); return; }
    if (avx2_ok()) { apply_f32_256<HW, HB>(in, out, n, mean, rstd, w, b); return; }
#elif defined(__aarch64__)
    apply_f32_neon<HW, HB>(in, out, n, mean, rstd, w, b);
    return;
#endif
    for (int64_t i = 0; i < n; ++i) {
        float t = (in[i] - mean) * rstd;
        if constexpr (HW) t *= w[i];
        if constexpr (HB) t += b[i];
        out[i] = t;
    }
}

template <bool HW, bool HB>
inline void apply_group_f32(const float* in, float* out,
                            int64_t channels, int64_t spatial,
                            float mean, float rstd,
                            const float* w, const float* b,
                            bool stream = false) {
#if defined(__x86_64__) || defined(_M_X64) || defined(_M_X64)
    if (avx512_ok()) {
        if (stream && is_streaming_ok(out, channels * spatial)) {
            apply_group_f32_512<HW, HB, true>(in, out, channels, spatial, mean,
                                              rstd, w, b);
            return;
        }
        apply_group_f32_512<HW, HB, false>(in, out, channels, spatial, mean,
                                           rstd, w, b);
        return;
    }
    if (avx2_ok()) {
        apply_group_f32_256<HW, HB>(in, out, channels, spatial, mean, rstd, w, b);
        return;
    }
#elif defined(__aarch64__)
    (void)stream;
    apply_group_f32_neon<HW, HB>(in, out, channels, spatial, mean, rstd, w, b);
    return;
#endif
    for (int64_t c = 0; c < channels; ++c) {
        const float wc = HW ? w[c] : 1.0f;
        const float bc = HB ? b[c] : 0.0f;
        const float* ip = in + c * spatial;
        float* op = out + c * spatial;
        for (int64_t s = 0; s < spatial; ++s) {
            float v = (ip[s] - mean) * rstd;
            if constexpr (HW) v *= wc;
            if constexpr (HB) v += bc;
            op[s] = v;
        }
    }
}

inline void stats_f64(const double* x, int64_t n, double eps,
                      double* mean_out, double* rstd_out) {
#if defined(__x86_64__) || defined(_M_X64)
    if (avx512_ok()) { stats_f64_512(x, n, eps, mean_out, rstd_out); return; }
    if (avx2_ok()) { stats_f64_256(x, n, eps, mean_out, rstd_out); return; }
#elif defined(__aarch64__)
    stats_f64_neon(x, n, eps, mean_out, rstd_out);
    return;
#endif
    double sum = 0.0, sq = 0.0;
    for (int64_t i = 0; i < n; ++i) {
        const double v = x[i];
        sum += v;
        sq += v * v;
    }
    const double mean = sum / static_cast<double>(n);
    const double var = sq / static_cast<double>(n) - mean * mean;
    *mean_out = mean;
    *rstd_out = 1.0 / std::sqrt(var + eps);
}

template <bool HW, bool HB>
inline void apply_f64(const double* in, double* out, int64_t n,
                      double mean, double rstd, const double* w, const double* b) {
#if defined(__x86_64__) || defined(_M_X64)
    if (avx512_ok()) { apply_f64_512<HW, HB>(in, out, n, mean, rstd, w, b); return; }
    if (avx2_ok()) { apply_f64_256<HW, HB>(in, out, n, mean, rstd, w, b); return; }
#elif defined(__aarch64__)
    apply_f64_neon<HW, HB>(in, out, n, mean, rstd, w, b);
    return;
#endif
    for (int64_t i = 0; i < n; ++i) {
        double t = (in[i] - mean) * rstd;
        if constexpr (HW) t *= w[i];
        if constexpr (HB) t += b[i];
        out[i] = t;
    }
}


inline void plane_affine_f32(const float* in, float* out, int64_t n, float a, float b) {
#if defined(__x86_64__) || defined(_M_X64)
    if (avx512_ok()) { plane_affine_f32_512(in, out, n, a, b); return; }
    if (avx2_ok()) { plane_affine_f32_256(in, out, n, a, b); return; }
#elif defined(__aarch64__)
    plane_affine_f32_neon(in, out, n, a, b);
    return;
#endif
    for (int64_t i = 0; i < n; ++i) out[i] = in[i] * a + b;
}

inline void acc_stats_f64(const float* p, int64_t n, double& s, double& q) {
#if defined(__x86_64__) || defined(_M_X64)
    if (avx512_ok()) { acc_stats_f64_512(p, n, s, q); return; }
    if (avx2_ok()) { acc_stats_f64_256(p, n, s, q); return; }
#elif defined(__aarch64__)
    acc_stats_f64_neon(p, n, s, q);
    return;
#endif
    for (int64_t i = 0; i < n; ++i) {
        const double v = static_cast<double>(p[i]);
        s += v;
        q += v * v;
    }
}

inline void acc_dot2_f64(const float* dy, const float* x, int64_t n,
                         double& s, double& d) {
#if defined(__x86_64__) || defined(_M_X64)
    if (avx512_ok()) { acc_dot2_f64_512(dy, x, n, s, d); return; }
    if (avx2_ok()) { acc_dot2_f64_256(dy, x, n, s, d); return; }
#elif defined(__aarch64__)
    acc_dot2_f64_neon(dy, x, n, s, d);
    return;
#endif
    for (int64_t i = 0; i < n; ++i) {
        const double y = static_cast<double>(dy[i]);
        s += y;
        d += y * static_cast<double>(x[i]);
    }
}

inline void plane_bn_dx_f32(const float* x, const float* dy, float* out, int64_t n,
                            float mean, float k, float grad_mean, float rstd, float w) {
#if defined(__x86_64__) || defined(_M_X64)
    if (avx512_ok()) {
        plane_bn_dx_f32_512(x, dy, out, n, mean, k, grad_mean, rstd, w);
        return;
    }
    if (avx2_ok()) {
        plane_bn_dx_f32_256(x, dy, out, n, mean, k, grad_mean, rstd, w);
        return;
    }
#endif
    for (int64_t i = 0; i < n; ++i) {
        out[i] = (dy[i] - grad_mean - (x[i] - mean) * k) * rstd * w;
    }
}

inline void plane_scale_f32(const float* dy, float* out, int64_t n, float scale) {
#if defined(__x86_64__) || defined(_M_X64)
    if (avx512_ok()) { plane_scale_f32_512(dy, out, n, scale); return; }
    if (avx2_ok()) { plane_scale_f32_256(dy, out, n, scale); return; }
#endif
    for (int64_t i = 0; i < n; ++i) out[i] = dy[i] * scale;
}

template <bool HW>
inline void ln_bwd_stats_f32(const float* dy, const float* x, const float* w,
                             int64_t n, float mean, float rstd,
                             float* s_dy, float* s_dy_xhat) {
#if defined(__x86_64__) || defined(_M_X64)
    if (avx512_ok()) {
        ln_bwd_stats_f32_512<HW>(dy, x, w, n, mean, rstd, s_dy, s_dy_xhat);
        return;
    }
    if (avx2_ok()) {
        ln_bwd_stats_f32_256<HW>(dy, x, w, n, mean, rstd, s_dy, s_dy_xhat);
        return;
    }
#endif
    float sa = 0.f, sb = 0.f;
    for (int64_t i = 0; i < n; ++i) {
        float y = dy[i];
        if constexpr (HW) y *= w[i];
        const float xh = (x[i] - mean) * rstd;
        sa += y;
        sb += y * xh;
    }
    *s_dy = sa;
    *s_dy_xhat = sb;
}

template <bool HW>
inline void ln_bwd_apply_f32(const float* dy, const float* x, const float* w,
                             float* out, int64_t n, float mean, float rstd,
                             float term1, float M, float s_dy, float s_dy_xhat) {
#if defined(__x86_64__) || defined(_M_X64)
    if (avx512_ok()) {
        ln_bwd_apply_f32_512<HW>(dy, x, w, out, n, mean, rstd, term1, M, s_dy,
                                 s_dy_xhat);
        return;
    }
    if (avx2_ok()) {
        ln_bwd_apply_f32_256<HW>(dy, x, w, out, n, mean, rstd, term1, M, s_dy,
                                 s_dy_xhat);
        return;
    }
#endif
    for (int64_t i = 0; i < n; ++i) {
        float y = dy[i];
        if constexpr (HW) y *= w[i];
        const float xh = (x[i] - mean) * rstd;
        out[i] = term1 * (M * y - s_dy - xh * s_dy_xhat);
    }
}

template <bool UseW>
inline void gn_bwd_plane_f32(const float* x, const float* dy, float* out,
                             int64_t spatial, float mean, float rstd, float wc,
                             float term1, float M, float s_dy, float s_dy_xhat) {
#if defined(__x86_64__) || defined(_M_X64)
    if (avx512_ok()) {
        gn_bwd_plane_f32_512<UseW>(x, dy, out, spatial, mean, rstd, wc, term1, M,
                                   s_dy, s_dy_xhat);
        return;
    }
    if (avx2_ok()) {
        gn_bwd_plane_f32_256<UseW>(x, dy, out, spatial, mean, rstd, wc, term1, M,
                                   s_dy, s_dy_xhat);
        return;
    }
#endif
    for (int64_t s = 0; s < spatial; ++s) {
        float y = dy[s];
        if constexpr (UseW) y *= wc;
        const float xh = (x[s] - mean) * rstd;
        out[s] = term1 * (M * y - s_dy - xh * s_dy_xhat);
    }
}

#undef TP_NORM_TARGET_512
#undef TP_NORM_TARGET_256

}  // namespace norm_row
}  // namespace cpu
}  // namespace tensorplay
