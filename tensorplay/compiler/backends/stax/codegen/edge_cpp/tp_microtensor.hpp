// Static-shape C++20 micro-tensor header for TensorPlay Edge/CPU/DSP/MCU targets.
// Zero third-party dependencies; OpenMP optional; C11 ABI compatible with .play runtime.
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
  __m256 vsum0 = _mm256_setzero_ps();
  __m256 vsum1 = _mm256_setzero_ps();
  for (; i + 16 <= n; i += 16) {
    vsum0 = _mm256_fmadd_ps(_mm256_loadu_ps(a + i), _mm256_loadu_ps(b + i), vsum0);
    vsum1 = _mm256_fmadd_ps(_mm256_loadu_ps(a + i + 8), _mm256_loadu_ps(b + i + 8), vsum1);
  }
  vsum0 = _mm256_add_ps(vsum0, vsum1);
  for (; i + 8 <= n; i += 8) {
    vsum0 = _mm256_fmadd_ps(_mm256_loadu_ps(a + i), _mm256_loadu_ps(b + i), vsum0);
  }
  alignas(32) float tmp[8];
  _mm256_store_ps(tmp, vsum0);
  acc = ((tmp[0] + tmp[1]) + (tmp[2] + tmp[3])) + ((tmp[4] + tmp[5]) + (tmp[6] + tmp[7]));
#elif defined(__ARM_NEON)
  float32x4_t vsum0 = vdupq_n_f32(0.0f);
  float32x4_t vsum1 = vdupq_n_f32(0.0f);
  for (; i + 8 <= n; i += 8) {
    vsum0 = vfmaq_f32(vsum0, vld1q_f32(a + i), vld1q_f32(b + i));
    vsum1 = vfmaq_f32(vsum1, vld1q_f32(a + i + 4), vld1q_f32(b + i + 4));
  }
  vsum0 = vaddq_f32(vsum0, vsum1);
  for (; i + 4 <= n; i += 4) {
    vsum0 = vfmaq_f32(vsum0, vld1q_f32(a + i), vld1q_f32(b + i));
  }
  acc = vaddvq_f32(vsum0);
#elif defined(__riscv_vector)
  size_t vlmax = __riscv_vsetvlmax_e32m4();
  vfloat32m4_t vsum = __riscv_vfmv_v_f_f32m4(0.0f, vlmax);
  for (int rem = n; rem > 0;) {
    size_t vl = __riscv_vsetvl_e32m4(static_cast<size_t>(rem));
    vfloat32m4_t va = __riscv_vle32_v_f32m4(a + i, vl);
    vfloat32m4_t vb = __riscv_vle32_v_f32m4(b + i, vl);
    vsum = __riscv_vfmacc_vv_f32m4_tu(vsum, va, vb, vl);
    i += static_cast<int>(vl);
    rem -= static_cast<int>(vl);
  }
  vfloat32m1_t vzero = __riscv_vfmv_s_f_f32m1(0.0f, 1);
  vfloat32m1_t vred = __riscv_vfredusum_vs_f32m4_f32m1(vsum, vzero, vlmax);
  acc = __riscv_vfmv_f_s_f32m1_f32(vred);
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
#if defined(_OPENMP)
#pragma omp parallel for schedule(static)
#endif
  for (int row = 0; row < I; ++row) {
    float g = dot_f32(w_gate + static_cast<std::size_t>(row) * H, scratch_xnorm, H);
    float u = dot_f32(w_up + static_cast<std::size_t>(row) * H, scratch_xnorm, H);
    scratch_hidden[row] = silu_f32(g) * u;
  }
#if defined(_OPENMP)
#pragma omp parallel for schedule(static)
#endif
  for (int row = 0; row < H; ++row) {
    float v = dot_f32(w_down + static_cast<std::size_t>(row) * I, scratch_hidden, I);
    out[row] = has_residual ? (v + x[row]) : v;
  }
}

// Q4_0 block quantized dot product (32 weights per block: FP32 scale + 16 packed bytes).
// Low nibble -> elements [0..15], high nibble -> elements [16..31].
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
#if defined(__AVX2__) && defined(__FMA__)
    const __m128i bytes = _mm_loadu_si128(reinterpret_cast<const __m128i*>(qb));
    const __m128i mask = _mm_set1_epi8(0x0F);
    const __m128i lo8 = _mm_and_si128(bytes, mask);
    const __m128i hi8 = _mm_and_si128(_mm_srli_epi16(bytes, 4), mask);
    const __m256i eight = _mm256_set1_epi32(8);

    __m256 lo0 = _mm256_cvtepi32_ps(_mm256_sub_epi32(_mm256_cvtepu8_epi32(lo8), eight));
    __m256 lo1 = _mm256_cvtepi32_ps(_mm256_sub_epi32(_mm256_cvtepu8_epi32(_mm_srli_si128(lo8, 8)), eight));
    __m256 hi0 = _mm256_cvtepi32_ps(_mm256_sub_epi32(_mm256_cvtepu8_epi32(hi8), eight));
    __m256 hi1 = _mm256_cvtepi32_ps(_mm256_sub_epi32(_mm256_cvtepu8_epi32(_mm_srli_si128(hi8, 8)), eight));

    __m256 vsum = _mm256_mul_ps(lo0, _mm256_loadu_ps(xb));
    vsum = _mm256_fmadd_ps(lo1, _mm256_loadu_ps(xb + 8), vsum);
    vsum = _mm256_fmadd_ps(hi0, _mm256_loadu_ps(xb + 16), vsum);
    vsum = _mm256_fmadd_ps(hi1, _mm256_loadu_ps(xb + 24), vsum);
    alignas(32) float tmp[8];
    _mm256_store_ps(tmp, vsum);
    block_acc = ((tmp[0] + tmp[1]) + (tmp[2] + tmp[3])) + ((tmp[4] + tmp[5]) + (tmp[6] + tmp[7]));
#elif defined(__ARM_NEON)
    const uint8x16_t bytes = vld1q_u8(qb);
    const uint8x16_t mask = vdupq_n_u8(0x0F);
    const uint8x16_t lo_u8 = vandq_u8(bytes, mask);
    const uint8x16_t hi_u8 = vshrq_n_u8(bytes, 4);
    const int16x8_t eight16 = vdupq_n_s16(8);

    const int16x8_t lo_l16 = vsubq_s16(vreinterpretq_s16_u16(vmovl_u8(vget_low_u8(lo_u8))), eight16);
    const int16x8_t lo_h16 = vsubq_s16(vreinterpretq_s16_u16(vmovl_u8(vget_high_u8(lo_u8))), eight16);
    const int16x8_t hi_l16 = vsubq_s16(vreinterpretq_s16_u16(vmovl_u8(vget_low_u8(hi_u8))), eight16);
    const int16x8_t hi_h16 = vsubq_s16(vreinterpretq_s16_u16(vmovl_u8(vget_high_u8(hi_u8))), eight16);

    float32x4_t vsum0 = vmulq_f32(vcvtq_f32_s32(vmovl_s16(vget_low_s16(lo_l16))), vld1q_f32(xb));
    float32x4_t vsum1 = vmulq_f32(vcvtq_f32_s32(vmovl_s16(vget_high_s16(lo_l16))), vld1q_f32(xb + 4));
    vsum0 = vfmaq_f32(vsum0, vcvtq_f32_s32(vmovl_s16(vget_low_s16(lo_h16))), vld1q_f32(xb + 8));
    vsum1 = vfmaq_f32(vsum1, vcvtq_f32_s32(vmovl_s16(vget_high_s16(lo_h16))), vld1q_f32(xb + 12));
    vsum0 = vfmaq_f32(vsum0, vcvtq_f32_s32(vmovl_s16(vget_low_s16(hi_l16))), vld1q_f32(xb + 16));
    vsum1 = vfmaq_f32(vsum1, vcvtq_f32_s32(vmovl_s16(vget_high_s16(hi_l16))), vld1q_f32(xb + 20));
    vsum0 = vfmaq_f32(vsum0, vcvtq_f32_s32(vmovl_s16(vget_low_s16(hi_h16))), vld1q_f32(xb + 24));
    vsum1 = vfmaq_f32(vsum1, vcvtq_f32_s32(vmovl_s16(vget_high_s16(hi_h16))), vld1q_f32(xb + 28));
    block_acc = vaddvq_f32(vaddq_f32(vsum0, vsum1));
#elif defined(__riscv_vector)
    size_t vlmax = __riscv_vsetvlmax_e32m4();
    vfloat32m4_t vsum = __riscv_vfmv_v_f_f32m4(0.0f, vlmax);
    int j = 0;
    for (int rem = 16; rem > 0;) {
      size_t vl = __riscv_vsetvl_e8m1(static_cast<size_t>(rem));
      vuint8m1_t vb = __riscv_vle8_v_u8m1(qb + j, vl);
      vuint8m1_t vlo = __riscv_vand_vx_u8m1(vb, 0x0F, vl);
      vuint8m1_t vhi = __riscv_vsrl_vx_u8m1(vb, 4, vl);
      vint32m4_t ilo = __riscv_vsub_vx_i32m4(
          __riscv_vreinterpret_v_u32m4_i32m4(__riscv_vzext_vf4_u32m4(vlo, vl)), 8, vl);
      vint32m4_t ihi = __riscv_vsub_vx_i32m4(
          __riscv_vreinterpret_v_u32m4_i32m4(__riscv_vzext_vf4_u32m4(vhi, vl)), 8, vl);
      vfloat32m4_t flo = __riscv_vfcvt_f_x_v_f32m4(ilo, vl);
      vfloat32m4_t fhi = __riscv_vfcvt_f_x_v_f32m4(ihi, vl);
      vsum = __riscv_vfmacc_vv_f32m4_tu(vsum, flo, __riscv_vle32_v_f32m4(xb + j, vl), vl);
      vsum = __riscv_vfmacc_vv_f32m4_tu(vsum, fhi, __riscv_vle32_v_f32m4(xb + 16 + j, vl), vl);
      j += static_cast<int>(vl);
      rem -= static_cast<int>(vl);
    }
    vfloat32m1_t vzero = __riscv_vfmv_s_f_f32m1(0.0f, 1);
    block_acc = __riscv_vfmv_f_s_f32m1_f32(__riscv_vfredusum_vs_f32m4_f32m1(vsum, vzero, vlmax));
#else
    for (int j = 0; j < 16; ++j) {
      uint8_t packed = qb[j];
      int q0 = static_cast<int>(packed & 0x0F) - 8;
      int q1 = static_cast<int>((packed >> 4) & 0x0F) - 8;
      block_acc += static_cast<float>(q0) * xb[j] + static_cast<float>(q1) * xb[j + 16];
    }
#endif
    acc += block_acc * scales[b];
  }
  return acc;
}

template <int H, int I>
inline void swiglu_mlp_q4_0_f32(
    const float* __restrict__ x,
    const float* __restrict__ rms_w,
    const uint8_t* __restrict__ w_gu_q,
    const float* __restrict__ w_gu_s,
    const uint8_t* __restrict__ w_dn_q,
    const float* __restrict__ w_dn_s,
    float* __restrict__ scratch_xnorm,
    float* __restrict__ scratch_hidden,
    float* __restrict__ out,
    float eps,
    bool has_residual) {
  rmsnorm_f32<H>(x, rms_w, scratch_xnorm, eps);
  constexpr std::size_t q_stride_h = static_cast<std::size_t>(H) / 2;
  constexpr std::size_t s_stride_h = static_cast<std::size_t>(H) / 32;
  constexpr std::size_t q_stride_i = static_cast<std::size_t>(I) / 2;
  constexpr std::size_t s_stride_i = static_cast<std::size_t>(I) / 32;

#if defined(_OPENMP)
#pragma omp parallel for schedule(static)
#endif
  for (int row = 0; row < I; ++row) {
    float g = dot_q4_0_f32(
        w_gu_q + static_cast<std::size_t>(row) * q_stride_h,
        w_gu_s + static_cast<std::size_t>(row) * s_stride_h,
        scratch_xnorm,
        H);
    float u = dot_q4_0_f32(
        w_gu_q + static_cast<std::size_t>(row + I) * q_stride_h,
        w_gu_s + static_cast<std::size_t>(row + I) * s_stride_h,
        scratch_xnorm,
        H);
    scratch_hidden[row] = silu_f32(g) * u;
  }

#if defined(_OPENMP)
#pragma omp parallel for schedule(static)
#endif
  for (int row = 0; row < H; ++row) {
    float v = dot_q4_0_f32(
        w_dn_q + static_cast<std::size_t>(row) * q_stride_i,
        w_dn_s + static_cast<std::size_t>(row) * s_stride_i,
        scratch_hidden,
        I);
    out[row] = has_residual ? (v + x[row]) : v;
  }
}

}  // namespace tensorplay::edge
