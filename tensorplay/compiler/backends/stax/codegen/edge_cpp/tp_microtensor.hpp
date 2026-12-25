// Static-shape C++20 micro-tensor header for TensorPlay Edge/CPU/DSP/MCU targets.
// Zero third-party dependencies; C11 ABI compatible with .play runtime entrypoints.
#pragma once

#include <cmath>
#include <cstddef>
#include <cstdint>

#if defined(__AVX512F__)
#include <immintrin.h>
#define TP_EDGE_ISA "x86_64-avx512"
#elif defined(__AVX2__)
#include <immintrin.h>
#define TP_EDGE_ISA "x86_64-avx2"
#elif defined(__ARM_NEON)
#include <arm_neon.h>
#define TP_EDGE_ISA "aarch64-neon"
#elif defined(__riscv_vector)
#include <riscv_vector.h>
#define TP_EDGE_ISA "riscv64-rvv"
#else
#define TP_EDGE_ISA "portable-cpp20"
#endif

namespace tensorplay::edge {

inline float dot_f32(const float* __restrict__ a, const float* __restrict__ b, int n) {
  float acc = 0.0f;
  int i = 0;
#if defined(__AVX2__) && defined(__FMA__)
  __m256 vsum = _mm256_setzero_ps();
  for (; i + 8 <= n; i += 8) {
    __m256 va = _mm256_loadu_ps(a + i);
    __m256 vb = _mm256_loadu_ps(b + i);
    vsum = _mm256_fmadd_ps(va, vb, vsum);
  }
  alignas(32) float tmp[8];
  _mm256_store_ps(tmp, vsum);
  acc = (tmp[0] + tmp[1]) + (tmp[2] + tmp[3]) + (tmp[4] + tmp[5]) + (tmp[6] + tmp[7]);
#elif defined(__ARM_NEON)
  float32x4_t vsum = vdupq_n_f32(0.0f);
  for (; i + 4 <= n; i += 4) {
    vsum = vfmaq_f32(vsum, vld1q_f32(a + i), vld1q_f32(b + i));
  }
  acc = vaddvq_f32(vsum);
#endif
  for (; i < n; ++i) {
    acc += a[i] * b[i];
  }
  return acc;
}

inline float silu_f32(float x) {
  return x / (1.0f + std::exp(-x));
}

template <int H>
inline void rmsnorm_f32(
    const float* __restrict__ x,
    const float* __restrict__ weight,
    float* __restrict__ out,
    float eps) {
  float sq = dot_f32(x, x, H);
  float inv = 1.0f / std::sqrt(sq / static_cast<float>(H) + eps);
  for (int i = 0; i < H; ++i) {
    out[i] = x[i] * inv * weight[i];
  }
}

template <int H, int I>
inline void swiglu_mlp_f32(
    const float* __restrict__ x,
    const float* __restrict__ rms_w,
    const float* __restrict__ w_gu,
    const float* __restrict__ w_down,
    float* __restrict__ scratch_xnorm,
    float* __restrict__ scratch_hidden,
    float* __restrict__ out,
    float eps,
    bool has_residual) {
  rmsnorm_f32<H>(x, rms_w, scratch_xnorm, eps);
  const float* w_gate = w_gu;
  const float* w_up = w_gu + static_cast<std::size_t>(I) * H;
  for (int row = 0; row < I; ++row) {
    float g = dot_f32(w_gate + static_cast<std::size_t>(row) * H, scratch_xnorm, H);
    float u = dot_f32(w_up + static_cast<std::size_t>(row) * H, scratch_xnorm, H);
    scratch_hidden[row] = silu_f32(g) * u;
  }
  for (int row = 0; row < H; ++row) {
    float v = dot_f32(w_down + static_cast<std::size_t>(row) * I, scratch_hidden, I);
    out[row] = has_residual ? (v + x[row]) : v;
  }
}

// Q4_0 block quantized dot product (32 weights per block: FP32 scale + 16 packed bytes).
inline float dot_q4_0_f32(
    const uint8_t* __restrict__ qweights,
    const float* __restrict__ scales,
    const float* __restrict__ x,
    int n) {
  float acc = 0.0f;
  const int blocks = n / 32;
  for (int b = 0; b < blocks; ++b) {
    const uint8_t* qb = qweights + b * 16;
    const float* xb = x + b * 32;
    float block_acc = 0.0f;
    for (int j = 0; j < 16; ++j) {
      uint8_t packed = qb[j];
      int q0 = static_cast<int>(packed & 0x0F) - 8;
      int q1 = static_cast<int>((packed >> 4) & 0x0F) - 8;
      block_acc += static_cast<float>(q0) * xb[j] + static_cast<float>(q1) * xb[j + 16];
    }
    acc += block_acc * scales[b];
  }
  return acc;
}

}  // namespace tensorplay::edge
