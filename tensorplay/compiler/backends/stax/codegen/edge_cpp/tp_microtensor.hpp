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
#if defined(__ARM_FEATURE_DOTPROD)
#define TP_EDGE_ISA "aarch64-neon-dotprod"
#else
#define TP_EDGE_ISA "aarch64-neon"
#endif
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

// ---------------------------------------------------------------------------
// Mobile ARMv8.2 dotprod Q8_0 activation quantization & Q4_0 x Q8_0 dot
// ---------------------------------------------------------------------------

inline void quantize_row_q8_0(
    const float* __restrict__ x,
    int8_t* __restrict__ xq,
    float* __restrict__ xs,
    int n) {
  const int blocks = n / 32;
  for (int b = 0; b < blocks; ++b) {
    const float* xb = x + b * 32;
    int8_t* qb = xq + b * 32;
    float amax = 0.0f;
    for (int j = 0; j < 32; ++j) {
      float av = std::fabs(xb[j]);
      if (av > amax) amax = av;
    }
    const float scale = amax > 1e-8f ? (amax / 127.0f) : 1e-8f;
    const float inv_scale = 1.0f / scale;
    xs[b] = scale;
    for (int j = 0; j < 32; ++j) {
      int q = static_cast<int>(std::lrintf(xb[j] * inv_scale));
      if (q > 127) q = 127;
      if (q < -127) q = -127;
      qb[j] = static_cast<int8_t>(q);
    }
  }
}

inline float dot_q4_0_q8_0_f32(
    const uint8_t* __restrict__ qweights,
    const float* __restrict__ w_scales,
    const int8_t* __restrict__ xq,
    const float* __restrict__ x_scales,
    int n) {
  float acc = 0.0f;
  const int blocks = n / 32;
  for (int b = 0; b < blocks; ++b) {
    const uint8_t* qb = qweights + b * 16;
    const int8_t* xb = xq + b * 32;
    int32_t block_sum = 0;
#if defined(__ARM_NEON) && defined(__ARM_FEATURE_DOTPROD)
    const uint8x16_t bytes = vld1q_u8(qb);
    const uint8x16_t mask = vdupq_n_u8(0x0F);
    const int8x16_t eight = vdupq_n_s8(8);
    const int8x16_t w_lo = vsubq_s8(vreinterpretq_s8_u8(vandq_u8(bytes, mask)), eight);
    const int8x16_t w_hi = vsubq_s8(vreinterpretq_s8_u8(vshrq_n_u8(bytes, 4)), eight);
    const int8x16_t x_lo = vld1q_s8(xb);
    const int8x16_t x_hi = vld1q_s8(xb + 16);
    int32x4_t acc_vec = vdotq_s32(vdupq_n_s32(0), w_lo, x_lo);
    acc_vec = vdotq_s32(acc_vec, w_hi, x_hi);
    block_sum = vaddvq_s32(acc_vec);
#else
    for (int j = 0; j < 16; ++j) {
      uint8_t packed = qb[j];
      int32_t q0 = static_cast<int32_t>(packed & 0x0F) - 8;
      int32_t q1 = static_cast<int32_t>((packed >> 4) & 0x0F) - 8;
      block_sum += q0 * static_cast<int32_t>(xb[j]) + q1 * static_cast<int32_t>(xb[j + 16]);
    }
#endif
    acc += static_cast<float>(block_sum) * (w_scales[b] * x_scales[b]);
  }
  return acc;
}

// ---------------------------------------------------------------------------
// Mobile LLM Decoder Primitives: NeoX RoPE, Static-KV GQA Decode & Full Block
// ---------------------------------------------------------------------------

inline void rope_inplace_f32(
    float* __restrict__ x,
    int num_heads,
    int head_dim,
    int pos,
    float theta) {
  const int half = head_dim / 2;
  const float fpos = static_cast<float>(pos);
  for (int i = 0; i < half; ++i) {
    const float inv_freq =
        std::pow(theta, -static_cast<float>(2 * i) / static_cast<float>(head_dim));
    const float angle = fpos * inv_freq;
    const float c = std::cos(angle);
    const float s = std::sin(angle);
    for (int h = 0; h < num_heads; ++h) {
      float* head = x + static_cast<std::size_t>(h) * head_dim;
      const float x0 = head[i];
      const float x1 = head[i + half];
      head[i] = x0 * c - x1 * s;
      head[i + half] = x1 * c + x0 * s;
    }
  }
}

// Single-token GQA decode with online softmax (O(1) scratch independent of max_seq).
// k_cache / v_cache layout: [num_kv_heads, max_seq, head_dim].
inline void gqa_decode_attention_f32(
    const float* __restrict__ q,
    const float* __restrict__ k_cur,
    const float* __restrict__ v_cur,
    float* __restrict__ k_cache,
    float* __restrict__ v_cache,
    float* __restrict__ out,
    int num_heads,
    int num_kv_heads,
    int head_dim,
    int max_seq,
    int pos) {
  const std::size_t kv_stride = static_cast<std::size_t>(max_seq) * head_dim;
  const std::size_t pos_off = static_cast<std::size_t>(pos) * head_dim;

  // Append current K/V token into the static KV cache at slot `pos`.
  for (int kv = 0; kv < num_kv_heads; ++kv) {
    float* kc = k_cache + static_cast<std::size_t>(kv) * kv_stride + pos_off;
    float* vc = v_cache + static_cast<std::size_t>(kv) * kv_stride + pos_off;
    const float* ks = k_cur + static_cast<std::size_t>(kv) * head_dim;
    const float* vs = v_cur + static_cast<std::size_t>(kv) * head_dim;
    for (int d = 0; d < head_dim; ++d) {
      kc[d] = ks[d];
      vc[d] = vs[d];
    }
  }

  const int group_size = num_heads / num_kv_heads;
  const float scale = 1.0f / std::sqrt(static_cast<float>(head_dim));
  const int seq_len = pos + 1;

#if defined(_OPENMP)
#pragma omp parallel for schedule(static)
#endif
  for (int h = 0; h < num_heads; ++h) {
    const int kv = h / group_size;
    const float* qh = q + static_cast<std::size_t>(h) * head_dim;
    const float* kh_base = k_cache + static_cast<std::size_t>(kv) * kv_stride;
    const float* vh_base = v_cache + static_cast<std::size_t>(kv) * kv_stride;
    float* oh = out + static_cast<std::size_t>(h) * head_dim;
    for (int d = 0; d < head_dim; ++d) {
      oh[d] = 0.0f;
    }

    float m = -1e30f;
    float l = 0.0f;
    for (int t = 0; t < seq_len; ++t) {
      const float* kt = kh_base + static_cast<std::size_t>(t) * head_dim;
      const float* vt = vh_base + static_cast<std::size_t>(t) * head_dim;
      const float score = dot_f32(qh, kt, head_dim) * scale;
      const float new_m = score > m ? score : m;
      const float alpha = std::exp(m - new_m);
      const float p = std::exp(score - new_m);
      l = l * alpha + p;
      for (int d = 0; d < head_dim; ++d) {
        oh[d] = oh[d] * alpha + p * vt[d];
      }
      m = new_m;
    }
    const float inv_l = l > 0.0f ? (1.0f / l) : 0.0f;
    for (int d = 0; d < head_dim; ++d) {
      oh[d] *= inv_l;
    }
  }
}

template <int H, int I, int NumHeads, int NumKVHeads, int HeadDim>
inline constexpr int decoder_scratch_floats() {
  constexpr int q_dim = NumHeads * HeadDim;
  constexpr int kv_dim = NumKVHeads * HeadDim;
  return H + 2 * q_dim + 2 * kv_dim + I;
}

template <int H, int I, int NumHeads, int NumKVHeads, int HeadDim>
inline void transformer_decoder_layer_f32(
    const float* __restrict__ x,
    const float* __restrict__ attn_norm_w,
    const float* __restrict__ w_q,
    const float* __restrict__ w_k,
    const float* __restrict__ w_v,
    const float* __restrict__ w_o,
    const float* __restrict__ ffn_norm_w,
    const float* __restrict__ w_gu,
    const float* __restrict__ w_down,
    float* __restrict__ k_cache,
    float* __restrict__ v_cache,
    float* __restrict__ scratch,
    float* __restrict__ out,
    int max_seq,
    int pos,
    float eps,
    float rope_theta) {
  constexpr int q_dim = NumHeads * HeadDim;
  constexpr int kv_dim = NumKVHeads * HeadDim;

  float* xnorm = scratch;
  float* q = xnorm + H;
  float* k = q + q_dim;
  float* v = k + kv_dim;
  float* attn_out = v + kv_dim;
  float* ffn_hidden = attn_out + q_dim;

  // 1. Pre-attention RMSNorm
  rmsnorm_f32<H>(x, attn_norm_w, xnorm, eps);

  // 2. Q / K / V projections
#if defined(_OPENMP)
#pragma omp parallel for schedule(static)
#endif
  for (int row = 0; row < q_dim; ++row) {
    q[row] = dot_f32(w_q + static_cast<std::size_t>(row) * H, xnorm, H);
  }
#if defined(_OPENMP)
#pragma omp parallel for schedule(static)
#endif
  for (int row = 0; row < kv_dim; ++row) {
    k[row] = dot_f32(w_k + static_cast<std::size_t>(row) * H, xnorm, H);
    v[row] = dot_f32(w_v + static_cast<std::size_t>(row) * H, xnorm, H);
  }

  // 3. NeoX RoPE on Q and K
  rope_inplace_f32(q, NumHeads, HeadDim, pos, rope_theta);
  rope_inplace_f32(k, NumKVHeads, HeadDim, pos, rope_theta);

  // 4. Static-KV GQA Decode Attention
  gqa_decode_attention_f32(
      q, k, v, k_cache, v_cache, attn_out,
      NumHeads, NumKVHeads, HeadDim, max_seq, pos);

  // 5. Output projection + residual into `out`
#if defined(_OPENMP)
#pragma omp parallel for schedule(static)
#endif
  for (int row = 0; row < H; ++row) {
    out[row] = x[row] + dot_f32(w_o + static_cast<std::size_t>(row) * q_dim, attn_out, q_dim);
  }

  // 6. Post-attention RMSNorm + SwiGLU MLP + residual (in-place via xnorm scratch)
  for (int i = 0; i < H; ++i) {
    xnorm[i] = out[i];
  }
  // Use `q` slice (size q_dim >= H in standard models; compute norm directly into ffn_hidden?
  // Safer: compute residual base directly from `out` into `out` after SwiGLU.)
  float rms_buf_sq = dot_f32(out, out, H);
  float rms_inv = 1.0f / std::sqrt(rms_buf_sq / static_cast<float>(H) + eps);
  for (int i = 0; i < H; ++i) {
    xnorm[i] = out[i] * rms_inv * ffn_norm_w[i];
  }
  const float* w_gate = w_gu;
  const float* w_up = w_gu + static_cast<std::size_t>(I) * H;
#if defined(_OPENMP)
#pragma omp parallel for schedule(static)
#endif
  for (int row = 0; row < I; ++row) {
    float g = dot_f32(w_gate + static_cast<std::size_t>(row) * H, xnorm, H);
    float u = dot_f32(w_up + static_cast<std::size_t>(row) * H, xnorm, H);
    ffn_hidden[row] = silu_f32(g) * u;
  }
#if defined(_OPENMP)
#pragma omp parallel for schedule(static)
#endif
  for (int row = 0; row < H; ++row) {
    out[row] += dot_f32(w_down + static_cast<std::size_t>(row) * I, ffn_hidden, I);
  }
}

template <int H, int I, int NumHeads, int NumKVHeads, int HeadDim>
inline void transformer_decoder_layer_q4_0_f32(
    const float* __restrict__ x,
    const float* __restrict__ attn_norm_w,
    const uint8_t* __restrict__ w_q_q, const float* __restrict__ w_q_s,
    const uint8_t* __restrict__ w_k_q, const float* __restrict__ w_k_s,
    const uint8_t* __restrict__ w_v_q, const float* __restrict__ w_v_s,
    const uint8_t* __restrict__ w_o_q, const float* __restrict__ w_o_s,
    const float* __restrict__ ffn_norm_w,
    const uint8_t* __restrict__ w_gu_q, const float* __restrict__ w_gu_s,
    const uint8_t* __restrict__ w_dn_q, const float* __restrict__ w_dn_s,
    float* __restrict__ k_cache,
    float* __restrict__ v_cache,
    float* __restrict__ scratch,
    float* __restrict__ out,
    int max_seq,
    int pos,
    float eps,
    float rope_theta) {
  constexpr int q_dim = NumHeads * HeadDim;
  constexpr int kv_dim = NumKVHeads * HeadDim;
  constexpr std::size_t q_stride_h = static_cast<std::size_t>(H) / 2;
  constexpr std::size_t s_stride_h = static_cast<std::size_t>(H) / 32;
  constexpr std::size_t q_stride_q = static_cast<std::size_t>(q_dim) / 2;
  constexpr std::size_t s_stride_q = static_cast<std::size_t>(q_dim) / 32;
  constexpr std::size_t q_stride_i = static_cast<std::size_t>(I) / 2;
  constexpr std::size_t s_stride_i = static_cast<std::size_t>(I) / 32;

  float* xnorm = scratch;
  float* q = xnorm + H;
  float* k = q + q_dim;
  float* v = k + kv_dim;
  float* attn_out = v + kv_dim;
  float* ffn_hidden = attn_out + q_dim;

  // 1. Pre-attention RMSNorm
  rmsnorm_f32<H>(x, attn_norm_w, xnorm, eps);

  // 2. Q / K / V Q4_0 projections
#if defined(_OPENMP)
#pragma omp parallel for schedule(static)
#endif
  for (int row = 0; row < q_dim; ++row) {
    q[row] = dot_q4_0_f32(
        w_q_q + static_cast<std::size_t>(row) * q_stride_h,
        w_q_s + static_cast<std::size_t>(row) * s_stride_h,
        xnorm, H);
  }
#if defined(_OPENMP)
#pragma omp parallel for schedule(static)
#endif
  for (int row = 0; row < kv_dim; ++row) {
    k[row] = dot_q4_0_f32(
        w_k_q + static_cast<std::size_t>(row) * q_stride_h,
        w_k_s + static_cast<std::size_t>(row) * s_stride_h,
        xnorm, H);
    v[row] = dot_q4_0_f32(
        w_v_q + static_cast<std::size_t>(row) * q_stride_h,
        w_v_s + static_cast<std::size_t>(row) * s_stride_h,
        xnorm, H);
  }

  // 3. NeoX RoPE on Q and K
  rope_inplace_f32(q, NumHeads, HeadDim, pos, rope_theta);
  rope_inplace_f32(k, NumKVHeads, HeadDim, pos, rope_theta);

  // 4. Static-KV GQA Decode Attention
  gqa_decode_attention_f32(
      q, k, v, k_cache, v_cache, attn_out,
      NumHeads, NumKVHeads, HeadDim, max_seq, pos);

  // 5. Output Q4_0 projection + residual
#if defined(_OPENMP)
#pragma omp parallel for schedule(static)
#endif
  for (int row = 0; row < H; ++row) {
    out[row] = x[row] + dot_q4_0_f32(
        w_o_q + static_cast<std::size_t>(row) * q_stride_q,
        w_o_s + static_cast<std::size_t>(row) * s_stride_q,
        attn_out, q_dim);
  }

  // 6. Post-attention RMSNorm + SwiGLU Q4_0 MLP + residual
  rmsnorm_f32<H>(out, ffn_norm_w, xnorm, eps);
#if defined(_OPENMP)
#pragma omp parallel for schedule(static)
#endif
  for (int row = 0; row < I; ++row) {
    float g = dot_q4_0_f32(
        w_gu_q + static_cast<std::size_t>(row) * q_stride_h,
        w_gu_s + static_cast<std::size_t>(row) * s_stride_h,
        xnorm, H);
    float u = dot_q4_0_f32(
        w_gu_q + static_cast<std::size_t>(row + I) * q_stride_h,
        w_gu_s + static_cast<std::size_t>(row + I) * s_stride_h,
        xnorm, H);
    ffn_hidden[row] = silu_f32(g) * u;
  }
#if defined(_OPENMP)
#pragma omp parallel for schedule(static)
#endif
  for (int row = 0; row < H; ++row) {
    out[row] += dot_q4_0_f32(
        w_dn_q + static_cast<std::size_t>(row) * q_stride_i,
        w_dn_s + static_cast<std::size_t>(row) * s_stride_i,
        ffn_hidden, I);
  }
}

}  // namespace tensorplay::edge
