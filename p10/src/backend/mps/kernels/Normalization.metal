// Native Metal compute shaders for Normalization (LayerNorm, BatchNorm,
// GroupNorm) forward & backward, NLL Loss (1D/2D/4D) forward & backward,
// and Fused Cross-Entropy forward & in-place backward.
//
// All reductions accumulate in FP32 so Float16 and BFloat16 inputs retain full
// statistical precision. Two-pass variance avoids catastrophic cancellation on
// inputs with large offsets.

#include <metal_simdgroup>
#include <metal_stdlib>

#include "Normalization.h"
#include "common.h"
#include "utils.h"

using namespace metal;
using p10::metal::simdgroup_size;

namespace {

constant constexpr float kNormLog2E = 1.44269504088896340736f;

// 128-bit coalesced load of 8 elements unpacked to two float4 registers.
// Requires 16-byte aligned pointer (guaranteed for offset-0 MPS tensors with
// inner dimension divisible by 8).
template <typename T>
inline void unpack8_f32(uint4 raw, thread float4& a, thread float4& b);

template <>
inline void unpack8_f32<half>(uint4 raw, thread float4& a, thread float4& b) {
  a = float4(as_type<half4>(raw.xy));
  b = float4(as_type<half4>(raw.zw));
}

template <>
inline void unpack8_f32<bfloat>(uint4 raw, thread float4& a, thread float4& b) {
  a = float4(as_type<bfloat4>(raw.xy));
  b = float4(as_type<bfloat4>(raw.zw));
}

template <typename T>
inline uint4 pack8_f32(float4 a, float4 b);

template <>
inline uint4 pack8_f32<half>(float4 a, float4 b) {
  return uint4(as_type<uint2>(half4(a)), as_type<uint2>(half4(b)));
}

template <>
inline uint4 pack8_f32<bfloat>(float4 a, float4 b) {
  return uint4(as_type<uint2>(bfloat4(a)), as_type<uint2>(bfloat4(b)));
}

template <typename T>
inline void load8_f32(device const T* ptr, thread float4& a, thread float4& b) {
  a = float4(static_cast<float>(ptr[0]), static_cast<float>(ptr[1]),
             static_cast<float>(ptr[2]), static_cast<float>(ptr[3]));
  b = float4(static_cast<float>(ptr[4]), static_cast<float>(ptr[5]),
             static_cast<float>(ptr[6]), static_cast<float>(ptr[7]));
}

template <>
inline void load8_f32<half>(device const half* ptr, thread float4& a,
                            thread float4& b) {
  unpack8_f32<half>(*reinterpret_cast<device const uint4*>(ptr), a, b);
}

template <>
inline void load8_f32<bfloat>(device const bfloat* ptr, thread float4& a,
                              thread float4& b) {
  unpack8_f32<bfloat>(*reinterpret_cast<device const uint4*>(ptr), a, b);
}

template <>
inline void load8_f32<float>(device const float* ptr, thread float4& a,
                             thread float4& b) {
  device const float4* vp = reinterpret_cast<device const float4*>(ptr);
  a = vp[0];
  b = vp[1];
}

// 128-bit coalesced store of 8 FP32 values packed into destination dtype.
template <typename T>
inline void store8_f32(device T* ptr, float4 a, float4 b) {
  ptr[0] = static_cast<T>(a.x);
  ptr[1] = static_cast<T>(a.y);
  ptr[2] = static_cast<T>(a.z);
  ptr[3] = static_cast<T>(a.w);
  ptr[4] = static_cast<T>(b.x);
  ptr[5] = static_cast<T>(b.y);
  ptr[6] = static_cast<T>(b.z);
  ptr[7] = static_cast<T>(b.w);
}

template <>
inline void store8_f32<half>(device half* ptr, float4 a, float4 b) {
  *reinterpret_cast<device uint4*>(ptr) =
      uint4(as_type<uint2>(half4(a)), as_type<uint2>(half4(b)));
}

template <>
inline void store8_f32<bfloat>(device bfloat* ptr, float4 a, float4 b) {
  *reinterpret_cast<device uint4*>(ptr) =
      uint4(as_type<uint2>(bfloat4(a)), as_type<uint2>(bfloat4(b)));
}

template <>
inline void store8_f32<float>(device float* ptr, float4 a, float4 b) {
  device float4* vp = reinterpret_cast<device float4*>(ptr);
  vp[0] = a;
  vp[1] = b;
}

// 4-element coalesced load/store (16B float4 for float, 8B uint2 for half/bfloat).
template <typename T>
inline float4 load4_f32(device const T* ptr) {
  return float4(static_cast<float>(ptr[0]), static_cast<float>(ptr[1]),
                static_cast<float>(ptr[2]), static_cast<float>(ptr[3]));
}

template <>
inline float4 load4_f32<float>(device const float* ptr) {
  return *reinterpret_cast<device const float4*>(ptr);
}

template <>
inline float4 load4_f32<half>(device const half* ptr) {
  return float4(as_type<half4>(*reinterpret_cast<device const uint2*>(ptr)));
}

template <>
inline float4 load4_f32<bfloat>(device const bfloat* ptr) {
  return float4(as_type<bfloat4>(*reinterpret_cast<device const uint2*>(ptr)));
}

template <typename T>
inline void store4_f32(device T* ptr, float4 v) {
  ptr[0] = static_cast<T>(v.x);
  ptr[1] = static_cast<T>(v.y);
  ptr[2] = static_cast<T>(v.z);
  ptr[3] = static_cast<T>(v.w);
}

template <>
inline void store4_f32<float>(device float* ptr, float4 v) {
  *reinterpret_cast<device float4*>(ptr) = v;
}

template <>
inline void store4_f32<half>(device half* ptr, float4 v) {
  *reinterpret_cast<device uint2*>(ptr) = as_type<uint2>(half4(v));
}

template <>
inline void store4_f32<bfloat>(device bfloat* ptr, float4 v) {
  *reinterpret_cast<device uint2*>(ptr) = as_type<uint2>(bfloat4(v));
}

// Single-barrier two-value threadgroup sum reduction for up to 32 simdgroups.
// Zero barriers when num_sg == 1. Every thread receives identical reduced values.
inline void tg_reduce_sum2_1b(thread float& v0, thread float& v1,
                              uint lane, uint sgroup, uint num_sg,
                              threadgroup float* s0, threadgroup float* s1) {
  v0 = simd_sum(v0);
  v1 = simd_sum(v1);
  if (num_sg == 1u) {
    return;
  }
  if (lane == 0u) {
    s0[sgroup] = v0;
    s1[sgroup] = v1;
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  v0 = simd_sum((lane < num_sg) ? s0[lane] : 0.0f);
  v1 = simd_sum((lane < num_sg) ? s1[lane] : 0.0f);
}

// Parallel Chan-Welford moment merge: combines (cnt_b, mean_b, m2_b) into A.
inline void welford_combine(thread float& cnt_a, thread float& mean_a,
                            thread float& m2_a, float cnt_b, float mean_b,
                            float m2_b) {
  if (cnt_b == 0.0f) {
    return;
  }
  if (cnt_a == 0.0f) {
    cnt_a = cnt_b;
    mean_a = mean_b;
    m2_a = m2_b;
    return;
  }
  const float new_cnt = cnt_a + cnt_b;
  const float delta = mean_b - mean_a;
  const float w_b = cnt_b / new_cnt;
  mean_a = fma(delta, w_b, mean_a);
  m2_a = fma(delta * delta, cnt_a * w_b, m2_a + m2_b);
  cnt_a = new_cnt;
}

// Parallel Chan-Welford merge for BatchNorm fused backward statistics:
// simultaneously merges (cnt, mean, m2) and exact (sum(dy), sum(dy*(x-mean))).
inline void welford_bwd_combine(
    thread float& cnt_a, thread float& mean_a, thread float& m2_a,
    thread float& sdy_a, thread float& sdyx_a,
    float cnt_b, float mean_b, float m2_b, float sdy_b, float sdyx_b) {
  if (cnt_b == 0.0f) {
    return;
  }
  if (cnt_a == 0.0f) {
    cnt_a = cnt_b;
    mean_a = mean_b;
    m2_a = m2_b;
    sdy_a = sdy_b;
    sdyx_a = sdyx_b;
    return;
  }
  const float new_cnt = cnt_a + cnt_b;
  const float delta = mean_b - mean_a;
  const float w_b = cnt_b / new_cnt;
  const float new_mean = fma(delta, w_b, mean_a);
  const float da = mean_a - new_mean;
  const float db = mean_b - new_mean;
  sdyx_a = fma(da, sdy_a, sdyx_a) + fma(db, sdy_b, sdyx_b);
  sdy_a += sdy_b;
  mean_a = new_mean;
  m2_a = fma(delta * delta, cnt_a * w_b, m2_a + m2_b);
  cnt_a = new_cnt;
}

// Single-barrier threadgroup Chan-Welford reduction over up to 1024 threads.
// Final result is valid on (sgroup == 0 && lane == 0).
inline void tg_welford_reduce(
    thread float& cnt, thread float& mean, thread float& m2,
    uint lane, uint sgroup, uint num_sg,
    threadgroup float* s_cnt, threadgroup float* s_mean,
    threadgroup float* s_m2) {
  for (uint off = simdgroup_size / 2u; off > 0u; off >>= 1u) {
    const float oc = simd_shuffle_down(cnt, off);
    const float om = simd_shuffle_down(mean, off);
    const float om2 = simd_shuffle_down(m2, off);
    welford_combine(cnt, mean, m2, oc, om, om2);
  }
  if (num_sg > 1u) {
    if (lane == 0u) {
      s_cnt[sgroup] = cnt;
      s_mean[sgroup] = mean;
      s_m2[sgroup] = m2;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sgroup == 0u) {
      cnt = (lane < num_sg) ? s_cnt[lane] : 0.0f;
      mean = (lane < num_sg) ? s_mean[lane] : 0.0f;
      m2 = (lane < num_sg) ? s_m2[lane] : 0.0f;
      for (uint off = simdgroup_size / 2u; off > 0u; off >>= 1u) {
        const float oc = simd_shuffle_down(cnt, off);
        const float om = simd_shuffle_down(mean, off);
        const float om2 = simd_shuffle_down(m2, off);
        welford_combine(cnt, mean, m2, oc, om, om2);
      }
    }
  }
}

// Single-barrier threadgroup fused Chan-Welford + gradient reduction.
// Final result is valid on (sgroup == 0 && lane == 0).
inline void tg_welford_bwd_reduce(
    thread float& cnt, thread float& mean, thread float& m2,
    thread float& sdy, thread float& sdyx,
    uint lane, uint sgroup, uint num_sg,
    threadgroup float* s_cnt, threadgroup float* s_mean,
    threadgroup float* s_m2, threadgroup float* s_sdy,
    threadgroup float* s_sdyx) {
  for (uint off = simdgroup_size / 2u; off > 0u; off >>= 1u) {
    const float oc = simd_shuffle_down(cnt, off);
    const float om = simd_shuffle_down(mean, off);
    const float om2 = simd_shuffle_down(m2, off);
    const float osdy = simd_shuffle_down(sdy, off);
    const float osdyx = simd_shuffle_down(sdyx, off);
    welford_bwd_combine(cnt, mean, m2, sdy, sdyx, oc, om, om2, osdy, osdyx);
  }
  if (num_sg > 1u) {
    if (lane == 0u) {
      s_cnt[sgroup] = cnt;
      s_mean[sgroup] = mean;
      s_m2[sgroup] = m2;
      s_sdy[sgroup] = sdy;
      s_sdyx[sgroup] = sdyx;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sgroup == 0u) {
      cnt = (lane < num_sg) ? s_cnt[lane] : 0.0f;
      mean = (lane < num_sg) ? s_mean[lane] : 0.0f;
      m2 = (lane < num_sg) ? s_m2[lane] : 0.0f;
      sdy = (lane < num_sg) ? s_sdy[lane] : 0.0f;
      sdyx = (lane < num_sg) ? s_sdyx[lane] : 0.0f;
      for (uint off = simdgroup_size / 2u; off > 0u; off >>= 1u) {
        const float oc = simd_shuffle_down(cnt, off);
        const float om = simd_shuffle_down(mean, off);
        const float om2 = simd_shuffle_down(m2, off);
        const float osdy = simd_shuffle_down(sdy, off);
        const float osdyx = simd_shuffle_down(sdyx, off);
        welford_bwd_combine(cnt, mean, m2, sdy, sdyx, oc, om, om2, osdy, osdyx);
      }
    }
  }
}

// Single-barrier two-value reduction valid on (sgroup == 0 && lane == 0).
inline void tg_reduce_sum2_root(
    thread float& v0, thread float& v1,
    uint lane, uint sgroup, uint num_sg,
    threadgroup float* s0, threadgroup float* s1) {
  v0 = simd_sum(v0);
  v1 = simd_sum(v1);
  if (num_sg > 1u) {
    if (lane == 0u) {
      s0[sgroup] = v0;
      s1[sgroup] = v1;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sgroup == 0u) {
      v0 = simd_sum((lane < num_sg) ? s0[lane] : 0.0f);
      v1 = simd_sum((lane < num_sg) ? s1[lane] : 0.0f);
    }
  }
}

// Single-barrier threadgroup sum reduction for up to 32 simdgroups (1024 threads).
// Every thread receives the identical reduced sum on return.
inline float tg_reduce_sum_1b(float val, uint lane, uint sgroup, uint num_sg,
                              threadgroup float* scratch) {
  val = simd_sum(val);
  if (num_sg == 1u) {
    return val;
  }
  if (lane == 0u) {
    scratch[sgroup] = val;
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  return simd_sum((lane < num_sg) ? scratch[lane] : 0.0f);
}

// Two-stage threadgroup sum reduction over up to 1024 threads (32 simdgroups).
// Every thread receives the identical reduced scalar on return.
inline float tg_reduce_sum(float val, uint lane, uint sgroup,
                           threadgroup float* scratch,
                           threadgroup float* out_scalar) {
  val = simd_sum(val);
  if (sgroup == 0) {
    scratch[lane] = 0.0f;
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (lane == 0) {
    scratch[sgroup] = val;
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (sgroup == 0) {
    val = simd_sum(scratch[lane]);
    if (lane == 0) {
      out_scalar[0] = val;
    }
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  return out_scalar[0];
}

// Simultaneous two-value threadgroup sum reduction with minimal barriers.
inline void tg_reduce_sum2(thread float& v0, thread float& v1, uint lane,
                           uint sgroup, threadgroup float* s0,
                           threadgroup float* s1, threadgroup float* out2) {
  v0 = simd_sum(v0);
  v1 = simd_sum(v1);
  if (sgroup == 0) {
    s0[lane] = 0.0f;
    s1[lane] = 0.0f;
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (lane == 0) {
    s0[sgroup] = v0;
    s1[sgroup] = v1;
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (sgroup == 0) {
    v0 = simd_sum(s0[lane]);
    v1 = simd_sum(s1[lane]);
    if (lane == 0) {
      out2[0] = v0;
      out2[1] = v1;
    }
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  v0 = out2[0];
  v1 = out2[1];
}

// Reports an out-of-range class target into the stream's error buffer.
// Layout matches MPSStream::checkError(): [reported, value, dim_size, 0].
inline void report_bad_target(long raw, long num_classes, device long* err) {
  err[1] = raw;
  err[2] = num_classes;
  err[0] = 1;
}

// Online softmax state update: incorporates one logit value x into (m, s)
// where s = sum(exp(x_i - m)). Uses x != x rather than metal::isnan to avoid
// compiler miscompilations at large threadgroup widths.
inline void online_softmax_update(thread float& m, thread float& s, float x) {
  if (x != x) {
    m = NAN;
    s = NAN;
    return;
  }
  if (m != m) {
    return;
  }
  if (x > m) {
    s = (s > 0.0f) ? (s * metal::precise::exp(m - x) + 1.0f) : 1.0f;
    m = x;
  } else if (x == m) {
    if (m != -INFINITY) {
      s += 1.0f;
    }
  } else {
    s += metal::precise::exp(x - m);
  }
}

// Merges two online softmax accumulators (m1, s1) and (m2, s2).
inline void online_softmax_combine(thread float& m1, thread float& s1,
                                   float m2, float s2) {
  if (s2 == 0.0f && m2 == -INFINITY) {
    return;
  }
  if (s1 == 0.0f && m1 == -INFINITY) {
    m1 = m2;
    s1 = s2;
    return;
  }
  if (m1 != m1 || m2 != m2) {
    m1 = NAN;
    s1 = NAN;
    return;
  }
  if (m2 > m1) {
    s1 = s1 * metal::exp2((m1 - m2) * kNormLog2E) + s2;
    m1 = m2;
  } else if (m1 > m2) {
    s1 = s1 + s2 * metal::exp2((m2 - m1) * kNormLog2E);
  } else {
    s1 = s1 + s2;
  }
}

inline void online_softmax_update_vec4(thread float& m, thread float& s,
                                       float4 v) {
  online_softmax_update(m, s, v.x);
  online_softmax_update(m, s, v.y);
  online_softmax_update(m, s, v.z);
  online_softmax_update(m, s, v.w);
}

}  // namespace

// ============================================================================
// LayerNorm Forward & Backward
// ============================================================================

// Primary template handles 16-bit float types (half, bfloat):
// - Single-simdgroup row mode (N <= 512, zero barriers; either 1 row/TG with
//   tptg == 32 or multi-row/TG with flags bit 3 set where each simdgroup owns
//   one row): 128-bit coalesced uint4 when N % 8 == 0 and aligned16 (flags bit
//   4), falling back to 64-bit load4/store4 when N % 4 == 0.
// - Multi-simdgroup row mode (512 < N <= 8192, N % 8 == 0): 128-bit coalesced
//   uint4 load8/store8 with single-barrier parallel simd_sum reductions.
// Float32 is specialized below via 128-bit float4.
template <typename T>
struct LayerNormVecOps {
  static inline void fwd_simd_row(
      device T* y_row, device float* mean_out, device float* rstd_out,
      device const T* x_row, device const T* weight, device const T* bias,
      constant LayerNormParams& p, uint row, uint lane) {
    const float inv_n = 1.0f / static_cast<float>(p.N);
    const bool has_w = (p.flags & 1u) != 0u;
    const bool has_b = (p.flags & 2u) != 0u;

    if ((p.N & 7u) == 0u && (p.flags & 16u) != 0u) {
      const uint num_vec8 = p.N >> 3u;
      device const uint4* x8 = reinterpret_cast<device const uint4*>(x_row);
      device const uint4* w8 = reinterpret_cast<device const uint4*>(weight);
      device const uint4* b8 = reinterpret_cast<device const uint4*>(bias);
      device uint4* y8 = reinterpret_cast<device uint4*>(y_row);

      if (num_vec8 <= 32u) {
        const bool ok0 = lane < num_vec8;
        float4 a0 = float4(0.0f), b0 = float4(0.0f);
        if (ok0) {
          unpack8_f32<T>(x8[lane], a0, b0);
        }
        const float4 s4 = a0 + b0;
        const float mean =
            simd_sum((s4.x + s4.y) + (s4.z + s4.w)) * inv_n;
        float4 m2_4 = float4(0.0f);
        if (ok0) {
          a0 -= mean;
          b0 -= mean;
          m2_4 = fma(a0, a0, b0 * b0);
        }
        const float var =
            simd_sum((m2_4.x + m2_4.y) + (m2_4.z + m2_4.w)) * inv_n;
        const float rstd = metal::rsqrt(var + p.eps);
        if ((p.flags & 4u) == 0u && lane == 0u) {
          mean_out[row] = mean;
          rstd_out[row] = rstd;
        }
        if (ok0) {
          float4 o0a = a0 * rstd;
          float4 o0b = b0 * rstd;
          if (has_w && has_b) {
            float4 wa, wb, ba, bb;
            unpack8_f32<T>(w8[lane], wa, wb);
            unpack8_f32<T>(b8[lane], ba, bb);
            o0a = fma(o0a, wa, ba);
            o0b = fma(o0b, wb, bb);
          } else {
            if (has_w) {
              float4 wa, wb;
              unpack8_f32<T>(w8[lane], wa, wb);
              o0a *= wa;
              o0b *= wb;
            }
            if (has_b) {
              float4 ba, bb;
              unpack8_f32<T>(b8[lane], ba, bb);
              o0a += ba;
              o0b += bb;
            }
          }
          y8[lane] = pack8_f32<T>(o0a, o0b);
        }
      } else {
        const uint v1 = lane + 32u;
        const bool ok1 = v1 < num_vec8;
        float4 a0, b0;
        unpack8_f32<T>(x8[lane], a0, b0);
        float4 a1 = float4(0.0f), b1 = float4(0.0f);
        if (ok1) {
          unpack8_f32<T>(x8[v1], a1, b1);
        }
        const float4 s4 = (a0 + b0) + (a1 + b1);
        const float mean =
            simd_sum((s4.x + s4.y) + (s4.z + s4.w)) * inv_n;
        a0 -= mean;
        b0 -= mean;
        float4 m2_4 = fma(a0, a0, b0 * b0);
        if (ok1) {
          a1 -= mean;
          b1 -= mean;
          m2_4 = fma(a1, a1, fma(b1, b1, m2_4));
        }
        const float var =
            simd_sum((m2_4.x + m2_4.y) + (m2_4.z + m2_4.w)) * inv_n;
        const float rstd = metal::rsqrt(var + p.eps);
        if ((p.flags & 4u) == 0u && lane == 0u) {
          mean_out[row] = mean;
          rstd_out[row] = rstd;
        }
        {
          float4 o0a = a0 * rstd;
          float4 o0b = b0 * rstd;
          if (has_w && has_b) {
            float4 wa, wb, ba, bb;
            unpack8_f32<T>(w8[lane], wa, wb);
            unpack8_f32<T>(b8[lane], ba, bb);
            o0a = fma(o0a, wa, ba);
            o0b = fma(o0b, wb, bb);
          } else {
            if (has_w) {
              float4 wa, wb;
              unpack8_f32<T>(w8[lane], wa, wb);
              o0a *= wa;
              o0b *= wb;
            }
            if (has_b) {
              float4 ba, bb;
              unpack8_f32<T>(b8[lane], ba, bb);
              o0a += ba;
              o0b += bb;
            }
          }
          y8[lane] = pack8_f32<T>(o0a, o0b);
        }
        if (ok1) {
          float4 o1a = a1 * rstd;
          float4 o1b = b1 * rstd;
          if (has_w && has_b) {
            float4 wa, wb, ba, bb;
            unpack8_f32<T>(w8[v1], wa, wb);
            unpack8_f32<T>(b8[v1], ba, bb);
            o1a = fma(o1a, wa, ba);
            o1b = fma(o1b, wb, bb);
          } else {
            if (has_w) {
              float4 wa, wb;
              unpack8_f32<T>(w8[v1], wa, wb);
              o1a *= wa;
              o1b *= wb;
            }
            if (has_b) {
              float4 ba, bb;
              unpack8_f32<T>(b8[v1], ba, bb);
              o1a += ba;
              o1b += bb;
            }
          }
          y8[v1] = pack8_f32<T>(o1a, o1b);
        }
      }
      return;
    }

    const uint num_vec4 = p.N >> 2u;
    float4 xv[4];
    float4 sum4 = float4(0.0f);
#pragma unroll
    for (uint k = 0u; k < 4u; ++k) {
      const uint v = lane + (k << 5u);
      if (v < num_vec4) {
        xv[k] = load4_f32<T>(x_row + (v << 2u));
        sum4 += xv[k];
      } else {
        xv[k] = float4(0.0f);
      }
    }
    const float mean =
        simd_sum((sum4.x + sum4.y) + (sum4.z + sum4.w)) * inv_n;
    float4 m2_4 = float4(0.0f);
#pragma unroll
    for (uint k = 0u; k < 4u; ++k) {
      const uint v = lane + (k << 5u);
      if (v < num_vec4) {
        xv[k] -= mean;
        m2_4 = fma(xv[k], xv[k], m2_4);
      }
    }
    const float var =
        simd_sum((m2_4.x + m2_4.y) + (m2_4.z + m2_4.w)) * inv_n;
    const float rstd = metal::rsqrt(var + p.eps);
    if ((p.flags & 4u) == 0u && lane == 0u) {
      mean_out[row] = mean;
      rstd_out[row] = rstd;
    }
#pragma unroll
    for (uint k = 0u; k < 4u; ++k) {
      const uint v = lane + (k << 5u);
      if (v < num_vec4) {
        float4 o = xv[k] * rstd;
        if (has_w) o *= load4_f32<T>(weight + (v << 2u));
        if (has_b) o += load4_f32<T>(bias + (v << 2u));
        store4_f32<T>(y_row + (v << 2u), o);
      }
    }
  }

  static inline void fwd(
      device T* y_row, device float* mean_out, device float* rstd_out,
      device const T* x_row, device const T* weight, device const T* bias,
      constant LayerNormParams& p, uint row, uint tid, uint tptg,
      uint lane, uint sgroup, threadgroup float* s_mean,
      threadgroup float* s_var) {
    const uint num_sg = tptg >> 5u;
    if (((p.flags & 8u) != 0u || num_sg == 1u) && p.N <= 512u) {
      fwd_simd_row(y_row, mean_out, rstd_out, x_row, weight, bias, p, row, lane);
      return;
    }

    const float inv_n = 1.0f / static_cast<float>(p.N);
    const bool has_w = (p.flags & 1u) != 0u;
    const bool has_b = (p.flags & 2u) != 0u;
    const uint num_vec8 = p.N >> 3u;
    if (num_vec8 <= tptg) {
      const bool ok0 = tid < num_vec8;
      float4 a0 = float4(0.0f), b0 = float4(0.0f);
      if (ok0) {
        load8_f32<T>(x_row + (tid << 3u), a0, b0);
      }
      const float4 s4 = a0 + b0;
      const float mean = tg_reduce_sum_1b(
          (s4.x + s4.y) + (s4.z + s4.w), lane, sgroup, num_sg, s_mean) * inv_n;
      const float4 d0a = a0 - mean;
      const float4 d0b = b0 - mean;
      const float4 m2_4 = ok0 ? fma(d0a, d0a, d0b * d0b) : float4(0.0f);
      const float var = tg_reduce_sum_1b(
          (m2_4.x + m2_4.y) + (m2_4.z + m2_4.w), lane, sgroup, num_sg, s_var) * inv_n;
      const float rstd = metal::rsqrt(var + p.eps);
      if ((p.flags & 4u) == 0u && sgroup == 0u && lane == 0u) {
        mean_out[row] = mean;
        rstd_out[row] = rstd;
      }
      if (ok0) {
        float4 o0a = d0a * rstd;
        float4 o0b = d0b * rstd;
        if (has_w) {
          float4 wa, wb;
          load8_f32<T>(weight + (tid << 3u), wa, wb);
          o0a *= wa;
          o0b *= wb;
        }
        if (has_b) {
          float4 ba, bb;
          load8_f32<T>(bias + (tid << 3u), ba, bb);
          o0a += ba;
          o0b += bb;
        }
        store8_f32<T>(y_row + (tid << 3u), o0a, o0b);
      }
    } else {
      const uint v0 = tid;
      const uint v1 = tid + tptg;
      const bool ok0 = v0 < num_vec8;
      const bool ok1 = v1 < num_vec8;
      float4 a0 = float4(0.0f), b0 = float4(0.0f);
      float4 a1 = float4(0.0f), b1 = float4(0.0f);
      float4 sum4 = float4(0.0f);
      if (ok0) {
        load8_f32<T>(x_row + (v0 << 3u), a0, b0);
        sum4 += a0 + b0;
      }
      if (ok1) {
        load8_f32<T>(x_row + (v1 << 3u), a1, b1);
        sum4 += a1 + b1;
      }
      const float mean = tg_reduce_sum_1b(
          (sum4.x + sum4.y) + (sum4.z + sum4.w), lane, sgroup, num_sg, s_mean) * inv_n;
      const float4 d0a = a0 - mean;
      const float4 d0b = b0 - mean;
      const float4 d1a = a1 - mean;
      const float4 d1b = b1 - mean;
      float4 m2_4 = float4(0.0f);
      if (ok0) m2_4 = fma(d0a, d0a, fma(d0b, d0b, m2_4));
      if (ok1) m2_4 = fma(d1a, d1a, fma(d1b, d1b, m2_4));
      const float var = tg_reduce_sum_1b(
          (m2_4.x + m2_4.y) + (m2_4.z + m2_4.w), lane, sgroup, num_sg, s_var) * inv_n;
      const float rstd = metal::rsqrt(var + p.eps);
      if ((p.flags & 4u) == 0u && sgroup == 0u && lane == 0u) {
        mean_out[row] = mean;
        rstd_out[row] = rstd;
      }
      if (ok0) {
        float4 o0a = d0a * rstd;
        float4 o0b = d0b * rstd;
        if (has_w) {
          float4 wa, wb;
          load8_f32<T>(weight + (v0 << 3u), wa, wb);
          o0a *= wa;
          o0b *= wb;
        }
        if (has_b) {
          float4 ba, bb;
          load8_f32<T>(bias + (v0 << 3u), ba, bb);
          o0a += ba;
          o0b += bb;
        }
        store8_f32<T>(y_row + (v0 << 3u), o0a, o0b);
      }
      if (ok1) {
        float4 o1a = d1a * rstd;
        float4 o1b = d1b * rstd;
        if (has_w) {
          float4 wa, wb;
          load8_f32<T>(weight + (v1 << 3u), wa, wb);
          o1a *= wa;
          o1b *= wb;
        }
        if (has_b) {
          float4 ba, bb;
          load8_f32<T>(bias + (v1 << 3u), ba, bb);
          o1a += ba;
          o1b += bb;
        }
        store8_f32<T>(y_row + (v1 << 3u), o1a, o1b);
      }
    }
  }

  static inline void bwd_input(
      device T* dx_row, device const T* dy_row, device const T* x_row,
      float m, float r, device const T* weight, constant LayerNormParams& p,
      uint tid, uint tptg, uint lane, uint sgroup, threadgroup float* s0,
      threadgroup float* s1) {
    const uint num_sg = tptg >> 5u;
    const bool has_w = (p.flags & 1u) != 0u;
    const float inv_n = 1.0f / static_cast<float>(p.N);

    if (((p.flags & 8u) != 0u || num_sg == 1u) && p.N <= 512u) {
      const uint num_vec4 = p.N >> 2u;
      float4 dyw[4], xh[4];
      float4 sum_dyw4 = float4(0.0f);
      float4 sum_dyw_xh4 = float4(0.0f);
#pragma unroll
      for (uint k = 0u; k < 4u; ++k) {
        const uint v = lane + (k << 5u);
        if (v < num_vec4) {
          dyw[k] = load4_f32<T>(dy_row + (v << 2u));
          if (has_w) dyw[k] *= load4_f32<T>(weight + (v << 2u));
          xh[k] = (load4_f32<T>(x_row + (v << 2u)) - m) * r;
          sum_dyw4 += dyw[k];
          sum_dyw_xh4 = fma(dyw[k], xh[k], sum_dyw_xh4);
        } else {
          dyw[k] = float4(0.0f);
          xh[k] = float4(0.0f);
        }
      }
      const float c1 =
          simd_sum((sum_dyw4.x + sum_dyw4.y) + (sum_dyw4.z + sum_dyw4.w)) * inv_n;
      const float c2 =
          simd_sum((sum_dyw_xh4.x + sum_dyw_xh4.y) + (sum_dyw_xh4.z + sum_dyw_xh4.w)) * inv_n;
#pragma unroll
      for (uint k = 0u; k < 4u; ++k) {
        const uint v = lane + (k << 5u);
        if (v < num_vec4) {
          store4_f32<T>(dx_row + (v << 2u), r * (dyw[k] - c1 - xh[k] * c2));
        }
      }
      return;
    }

    const uint num_vec8 = p.N >> 3u;
    const uint v0 = tid;
    const uint v1 = tid + tptg;
    const bool has0 = v0 < num_vec8;
    const bool has1 = v1 < num_vec8;
    float4 dyw0a = float4(0.0f), dyw0b = float4(0.0f);
    float4 xh0a = float4(0.0f), xh0b = float4(0.0f);
    float4 dyw1a = float4(0.0f), dyw1b = float4(0.0f);
    float4 xh1a = float4(0.0f), xh1b = float4(0.0f);
    float4 sum_dyw4 = float4(0.0f);
    float4 sum_dyw_xh4 = float4(0.0f);
    if (has0) {
      float4 xa, xb;
      load8_f32<T>(dy_row + (v0 << 3u), dyw0a, dyw0b);
      load8_f32<T>(x_row + (v0 << 3u), xa, xb);
      if (has_w) {
        float4 wa, wb;
        load8_f32<T>(weight + (v0 << 3u), wa, wb);
        dyw0a *= wa;
        dyw0b *= wb;
      }
      xh0a = (xa - m) * r;
      xh0b = (xb - m) * r;
      sum_dyw4 += dyw0a + dyw0b;
      sum_dyw_xh4 = fma(dyw0a, xh0a, fma(dyw0b, xh0b, sum_dyw_xh4));
    }
    if (has1) {
      float4 xa, xb;
      load8_f32<T>(dy_row + (v1 << 3u), dyw1a, dyw1b);
      load8_f32<T>(x_row + (v1 << 3u), xa, xb);
      if (has_w) {
        float4 wa, wb;
        load8_f32<T>(weight + (v1 << 3u), wa, wb);
        dyw1a *= wa;
        dyw1b *= wb;
      }
      xh1a = (xa - m) * r;
      xh1b = (xb - m) * r;
      sum_dyw4 += dyw1a + dyw1b;
      sum_dyw_xh4 = fma(dyw1a, xh1a, fma(dyw1b, xh1b, sum_dyw_xh4));
    }
    float s_dyw = (sum_dyw4.x + sum_dyw4.y) + (sum_dyw4.z + sum_dyw4.w);
    float s_dyw_xh =
        (sum_dyw_xh4.x + sum_dyw_xh4.y) + (sum_dyw_xh4.z + sum_dyw_xh4.w);
    tg_reduce_sum2_1b(s_dyw, s_dyw_xh, lane, sgroup, num_sg, s0, s1);
    const float c1 = s_dyw * inv_n;
    const float c2 = s_dyw_xh * inv_n;
    if (has0) {
      store8_f32<T>(dx_row + (v0 << 3u), r * (dyw0a - c1 - xh0a * c2),
                    r * (dyw0b - c1 - xh0b * c2));
    }
    if (has1) {
      store8_f32<T>(dx_row + (v1 << 3u), r * (dyw1a - c1 - xh1a * c2),
                    r * (dyw1b - c1 - xh1b * c2));
    }
  }
};

// Coalesced float4 LayerNorm forward & backward for FP32 (N % 4 == 0, N <= 8192).
// Uses zero-barrier 1-simdgroup-per-row execution (multi-row/TG via flags bit 3)
// for N <= 512 and single-barrier parallel simd_sum reductions for wider rows.
template <>
struct LayerNormVecOps<float> {
  static inline void fwd_simd_row(
      device float* y_row, device float* mean_out, device float* rstd_out,
      device const float* x_row, device const float* weight,
      device const float* bias, constant LayerNormParams& p,
      uint row, uint lane) {
    const uint num_vec4 = p.N >> 2u;
    device const float4* x4 = reinterpret_cast<device const float4*>(x_row);
    device const float4* w4 = reinterpret_cast<device const float4*>(weight);
    device const float4* b4 = reinterpret_cast<device const float4*>(bias);
    device float4* y4 = reinterpret_cast<device float4*>(y_row);
    const float inv_n = 1.0f / static_cast<float>(p.N);
    const bool has_w = (p.flags & 1u) != 0u;
    const bool has_b = (p.flags & 2u) != 0u;

    if (num_vec4 == 96u) {
      float4 x0 = x4[lane];
      float4 x1 = x4[lane + 32u];
      float4 x2 = x4[lane + 64u];
      const float4 s4 = (x0 + x1) + x2;
      const float mean =
          simd_sum((s4.x + s4.y) + (s4.z + s4.w)) * inv_n;
      x0 -= mean;
      x1 -= mean;
      x2 -= mean;
      const float4 m2_4 = fma(x2, x2, fma(x1, x1, x0 * x0));
      const float var =
          simd_sum((m2_4.x + m2_4.y) + (m2_4.z + m2_4.w)) * inv_n;
      const float rstd = metal::rsqrt(var + p.eps);
      if ((p.flags & 4u) == 0u && lane == 0u) {
        mean_out[row] = mean;
        rstd_out[row] = rstd;
      }
      if (has_w && has_b) {
        y4[lane] = fma(x0 * rstd, w4[lane], b4[lane]);
        y4[lane + 32u] = fma(x1 * rstd, w4[lane + 32u], b4[lane + 32u]);
        y4[lane + 64u] = fma(x2 * rstd, w4[lane + 64u], b4[lane + 64u]);
      } else {
        float4 o0 = x0 * rstd;
        float4 o1 = x1 * rstd;
        float4 o2 = x2 * rstd;
        if (has_w) {
          o0 *= w4[lane];
          o1 *= w4[lane + 32u];
          o2 *= w4[lane + 64u];
        }
        if (has_b) {
          o0 += b4[lane];
          o1 += b4[lane + 32u];
          o2 += b4[lane + 64u];
        }
        y4[lane] = o0;
        y4[lane + 32u] = o1;
        y4[lane + 64u] = o2;
      }
      return;
    }

    float4 xv[4];
    float4 sum4 = float4(0.0f);
#pragma unroll
    for (uint k = 0u; k < 4u; ++k) {
      const uint v = lane + (k << 5u);
      if (v < num_vec4) {
        xv[k] = x4[v];
        sum4 += xv[k];
      } else {
        xv[k] = float4(0.0f);
      }
    }
    const float mean =
        simd_sum((sum4.x + sum4.y) + (sum4.z + sum4.w)) * inv_n;
    float4 m2_4 = float4(0.0f);
#pragma unroll
    for (uint k = 0u; k < 4u; ++k) {
      const uint v = lane + (k << 5u);
      if (v < num_vec4) {
        xv[k] -= mean;
        m2_4 = fma(xv[k], xv[k], m2_4);
      }
    }
    const float var =
        simd_sum((m2_4.x + m2_4.y) + (m2_4.z + m2_4.w)) * inv_n;
    const float rstd = metal::rsqrt(var + p.eps);
    if ((p.flags & 4u) == 0u && lane == 0u) {
      mean_out[row] = mean;
      rstd_out[row] = rstd;
    }
#pragma unroll
    for (uint k = 0u; k < 4u; ++k) {
      const uint v = lane + (k << 5u);
      if (v < num_vec4) {
        float4 o = xv[k] * rstd;
        if (has_w) o *= w4[v];
        if (has_b) o += b4[v];
        y4[v] = o;
      }
    }
  }

  static inline void fwd(
      device float* y_row, device float* mean_out, device float* rstd_out,
      device const float* x_row, device const float* weight,
      device const float* bias, constant LayerNormParams& p,
      uint row, uint tid, uint tptg, uint lane, uint sgroup,
      threadgroup float* s_mean, threadgroup float* s_var) {
    const uint num_sg = tptg >> 5u;
    if (((p.flags & 8u) != 0u || num_sg == 1u) && p.N <= 512u) {
      fwd_simd_row(y_row, mean_out, rstd_out, x_row, weight, bias, p, row, lane);
      return;
    }

    const uint num_vec4 = p.N >> 2u;
    device const float4* x4 = reinterpret_cast<device const float4*>(x_row);
    device const float4* w4 = reinterpret_cast<device const float4*>(weight);
    device const float4* b4 = reinterpret_cast<device const float4*>(bias);
    device float4* y4 = reinterpret_cast<device float4*>(y_row);
    const float inv_n = 1.0f / static_cast<float>(p.N);
    const bool has_w = (p.flags & 1u) != 0u;
    const bool has_b = (p.flags & 2u) != 0u;

    if (num_vec4 <= tptg) {
      const bool ok0 = tid < num_vec4;
      const float4 x0 = ok0 ? x4[tid] : float4(0.0f);
      const float mean = tg_reduce_sum_1b(
          (x0.x + x0.y) + (x0.z + x0.w), lane, sgroup, num_sg, s_mean) * inv_n;
      const float4 d0 = x0 - mean;
      const float4 m2_4 = ok0 ? (d0 * d0) : float4(0.0f);
      const float var = tg_reduce_sum_1b(
          (m2_4.x + m2_4.y) + (m2_4.z + m2_4.w), lane, sgroup, num_sg, s_var) * inv_n;
      const float rstd = metal::rsqrt(var + p.eps);
      if ((p.flags & 4u) == 0u && sgroup == 0u && lane == 0u) {
        mean_out[row] = mean;
        rstd_out[row] = rstd;
      }
      if (ok0) {
        float4 o0 = d0 * rstd;
        if (has_w && has_b) {
          o0 = fma(o0, w4[tid], b4[tid]);
        } else {
          if (has_w) o0 *= w4[tid];
          if (has_b) o0 += b4[tid];
        }
        y4[tid] = o0;
      }
    } else if (num_vec4 <= tptg * 2u) {
      const uint v0 = tid;
      const uint v1 = tid + tptg;
      const bool ok0 = v0 < num_vec4;
      const bool ok1 = v1 < num_vec4;
      const float4 x0 = ok0 ? x4[v0] : float4(0.0f);
      const float4 x1 = ok1 ? x4[v1] : float4(0.0f);
      const float4 s4 = x0 + x1;
      const float mean = tg_reduce_sum_1b(
          (s4.x + s4.y) + (s4.z + s4.w), lane, sgroup, num_sg, s_mean) * inv_n;
      const float4 d0 = x0 - mean;
      const float4 d1 = x1 - mean;
      float4 m2_4 = ok0 ? (d0 * d0) : float4(0.0f);
      if (ok1) m2_4 = fma(d1, d1, m2_4);
      const float var = tg_reduce_sum_1b(
          (m2_4.x + m2_4.y) + (m2_4.z + m2_4.w), lane, sgroup, num_sg, s_var) * inv_n;
      const float rstd = metal::rsqrt(var + p.eps);
      if ((p.flags & 4u) == 0u && sgroup == 0u && lane == 0u) {
        mean_out[row] = mean;
        rstd_out[row] = rstd;
      }
      if (ok0) {
        float4 o0 = d0 * rstd;
        if (has_w) o0 *= w4[v0];
        if (has_b) o0 += b4[v0];
        y4[v0] = o0;
      }
      if (ok1) {
        float4 o1 = d1 * rstd;
        if (has_w) o1 *= w4[v1];
        if (has_b) o1 += b4[v1];
        y4[v1] = o1;
      }
    } else {
      float4 xv[4];
      float4 sum4 = float4(0.0f);
#pragma unroll
      for (uint k = 0u; k < 4u; ++k) {
        const uint v = tid + k * tptg;
        if (v < num_vec4) {
          xv[k] = x4[v];
          sum4 += xv[k];
        } else {
          xv[k] = float4(0.0f);
        }
      }
      const float mean = tg_reduce_sum_1b(
          (sum4.x + sum4.y) + (sum4.z + sum4.w), lane, sgroup, num_sg, s_mean) * inv_n;
      float4 m2_4 = float4(0.0f);
#pragma unroll
      for (uint k = 0u; k < 4u; ++k) {
        const uint v = tid + k * tptg;
        if (v < num_vec4) {
          xv[k] -= mean;
          m2_4 = fma(xv[k], xv[k], m2_4);
        }
      }
      const float var = tg_reduce_sum_1b(
          (m2_4.x + m2_4.y) + (m2_4.z + m2_4.w), lane, sgroup, num_sg, s_var) * inv_n;
      const float rstd = metal::rsqrt(var + p.eps);
      if ((p.flags & 4u) == 0u && sgroup == 0u && lane == 0u) {
        mean_out[row] = mean;
        rstd_out[row] = rstd;
      }
#pragma unroll
      for (uint k = 0u; k < 4u; ++k) {
        const uint v = tid + k * tptg;
        if (v < num_vec4) {
          float4 o = xv[k] * rstd;
          if (has_w) o *= w4[v];
          if (has_b) o += b4[v];
          y4[v] = o;
        }
      }
    }
  }

  static inline void bwd_input(
      device float* dx_row, device const float* dy_row,
      device const float* x_row, float m, float r, device const float* weight,
      constant LayerNormParams& p, uint tid, uint tptg, uint lane,
      uint sgroup, threadgroup float* s0, threadgroup float* s1) {
    const uint num_sg = tptg >> 5u;
    const uint num_vec4 = p.N >> 2u;
    device const float4* dy4 = reinterpret_cast<device const float4*>(dy_row);
    device const float4* x4 = reinterpret_cast<device const float4*>(x_row);
    device const float4* w4 = reinterpret_cast<device const float4*>(weight);
    device float4* dx4 = reinterpret_cast<device float4*>(dx_row);
    const bool has_w = (p.flags & 1u) != 0u;
    const float inv_n = 1.0f / static_cast<float>(p.N);

    if (((p.flags & 8u) != 0u || num_sg == 1u) && p.N <= 512u) {
      float4 dyw[4], xh[4];
      float4 sum_dyw4 = float4(0.0f);
      float4 sum_dyw_xh4 = float4(0.0f);
#pragma unroll
      for (uint k = 0u; k < 4u; ++k) {
        const uint v = lane + (k << 5u);
        if (v < num_vec4) {
          dyw[k] = has_w ? (dy4[v] * w4[v]) : dy4[v];
          xh[k] = (x4[v] - m) * r;
          sum_dyw4 += dyw[k];
          sum_dyw_xh4 = fma(dyw[k], xh[k], sum_dyw_xh4);
        } else {
          dyw[k] = float4(0.0f);
          xh[k] = float4(0.0f);
        }
      }
      const float c1 =
          simd_sum((sum_dyw4.x + sum_dyw4.y) + (sum_dyw4.z + sum_dyw4.w)) * inv_n;
      const float c2 =
          simd_sum((sum_dyw_xh4.x + sum_dyw_xh4.y) + (sum_dyw_xh4.z + sum_dyw_xh4.w)) * inv_n;
#pragma unroll
      for (uint k = 0u; k < 4u; ++k) {
        const uint v = lane + (k << 5u);
        if (v < num_vec4) {
          dx4[v] = r * (dyw[k] - c1 - xh[k] * c2);
        }
      }
      return;
    }

    if (num_vec4 <= tptg) {
      const bool ok0 = tid < num_vec4;
      float4 dyw0 = float4(0.0f), xh0 = float4(0.0f);
      if (ok0) {
        dyw0 = has_w ? (dy4[tid] * w4[tid]) : dy4[tid];
        xh0 = (x4[tid] - m) * r;
      }
      float s_dyw = (dyw0.x + dyw0.y) + (dyw0.z + dyw0.w);
      const float4 p0 = dyw0 * xh0;
      float s_dyw_xh = (p0.x + p0.y) + (p0.z + p0.w);
      tg_reduce_sum2_1b(s_dyw, s_dyw_xh, lane, sgroup, num_sg, s0, s1);
      const float c1 = s_dyw * inv_n;
      const float c2 = s_dyw_xh * inv_n;
      if (ok0) {
        dx4[tid] = r * (dyw0 - c1 - xh0 * c2);
      }
    } else {
      float4 dyw[4], xh[4];
      float4 sum_dyw4 = float4(0.0f);
      float4 sum_dyw_xh4 = float4(0.0f);
#pragma unroll
      for (uint k = 0u; k < 4u; ++k) {
        const uint v = tid + k * tptg;
        if (v < num_vec4) {
          dyw[k] = has_w ? (dy4[v] * w4[v]) : dy4[v];
          xh[k] = (x4[v] - m) * r;
          sum_dyw4 += dyw[k];
          sum_dyw_xh4 = fma(dyw[k], xh[k], sum_dyw_xh4);
        } else {
          dyw[k] = float4(0.0f);
          xh[k] = float4(0.0f);
        }
      }
      float s_dyw = (sum_dyw4.x + sum_dyw4.y) + (sum_dyw4.z + sum_dyw4.w);
      float s_dyw_xh =
          (sum_dyw_xh4.x + sum_dyw_xh4.y) + (sum_dyw_xh4.z + sum_dyw_xh4.w);
      tg_reduce_sum2_1b(s_dyw, s_dyw_xh, lane, sgroup, num_sg, s0, s1);
      const float c1 = s_dyw * inv_n;
      const float c2 = s_dyw_xh * inv_n;
#pragma unroll
      for (uint k = 0u; k < 4u; ++k) {
        const uint v = tid + k * tptg;
        if (v < num_vec4) {
          dx4[v] = r * (dyw[k] - c1 - xh[k] * c2);
        }
      }
    }
  }
};

// Dedicated zero-barrier, zero-threadgroup-memory multi-row LayerNorm forward
// for aligned rows with N <= 512 (each simdgroup owns one row independently).
template <typename T>
kernel void layer_norm_fwd_simd(
    device T* out [[buffer(0)]],
    device float* mean_out [[buffer(1)]],
    device float* rstd_out [[buffer(2)]],
    device const T* x [[buffer(3)]],
    device const T* weight [[buffer(4)]],
    device const T* bias [[buffer(5)]],
    constant LayerNormParams& p [[buffer(6)]],
    uint tgid [[threadgroup_position_in_grid]],
    uint tptg [[threads_per_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint sgroup [[simdgroup_index_in_threadgroup]]) {
  const uint row = tgid * (tptg >> 5u) + sgroup;
  if (row >= p.M) {
    return;
  }
  const ulong row_off = ulong(row) * ulong(p.N);
  LayerNormVecOps<T>::fwd_simd_row(out + row_off, mean_out, rstd_out,
                                   x + row_off, weight, bias, p, row, lane);
}

// Vectorized single-read fast forward for aligned rows (N <= 8192).
// When flags bit 3 (8u) is set, each simdgroup processes one row independently
// with zero barriers (grid = ceil_div(M, num_sg)).
template <typename T>
kernel void layer_norm_fwd_vec16(
    device T* out [[buffer(0)]],
    device float* mean_out [[buffer(1)]],
    device float* rstd_out [[buffer(2)]],
    device const T* x [[buffer(3)]],
    device const T* weight [[buffer(4)]],
    device const T* bias [[buffer(5)]],
    constant LayerNormParams& p [[buffer(6)]],
    uint tgid [[threadgroup_position_in_grid]],
    uint tid [[thread_position_in_threadgroup]],
    uint tptg [[threads_per_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint sgroup [[simdgroup_index_in_threadgroup]]) {
  threadgroup float s_mean[simdgroup_size];
  threadgroup float s_var[simdgroup_size];
  const bool multi_row = (p.flags & 8u) != 0u;
  const uint row = multi_row ? (tgid * (tptg >> 5u) + sgroup) : tgid;
  if (multi_row && row >= p.M) {
    return;
  }
  const ulong row_off = ulong(row) * ulong(p.N);
  LayerNormVecOps<T>::fwd(out + row_off, mean_out, rstd_out, x + row_off,
                          weight, bias, p, row, tid, tptg, lane, sgroup,
                          s_mean, s_var);
}

// Single-read fast forward for rows fitting in registers (N <= tptg * 4).
// Each thread loads up to 4 elements once, computes two-pass mean and variance
// in registers, writes mean/rstd, and writes the normalized output.
template <typename T>
kernel void layer_norm_fwd_fast(
    device T* out [[buffer(0)]],
    device float* mean_out [[buffer(1)]],
    device float* rstd_out [[buffer(2)]],
    device const T* x [[buffer(3)]],
    device const T* weight [[buffer(4)]],
    device const T* bias [[buffer(5)]],
    constant LayerNormParams& p [[buffer(6)]],
    uint tgid [[threadgroup_position_in_grid]],
    uint tid [[thread_position_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint sgroup [[simdgroup_index_in_threadgroup]]) {
  constexpr uint kReads = 4;
  threadgroup float scratch[simdgroup_size];
  threadgroup float scalar_out[1];

  const ulong row_off = ulong(tgid) * ulong(p.N);
  device const T* x_row = x + row_off;
  device T* y_row = out + row_off;

  float xv[kReads];
  float sum = 0.0f;
  const uint base = tid * kReads;
  for (uint i = 0; i < kReads; ++i) {
    const uint idx = base + i;
    if (idx < p.N) {
      const float v = static_cast<float>(x_row[idx]);
      xv[i] = v;
      sum += v;
    } else {
      xv[i] = 0.0f;
    }
  }

  const float inv_n = 1.0f / static_cast<float>(p.N);
  const float mean =
      tg_reduce_sum(sum, lane, sgroup, scratch, scalar_out) * inv_n;

  float m2 = 0.0f;
  for (uint i = 0; i < kReads; ++i) {
    if (base + i < p.N) {
      const float d = xv[i] - mean;
      m2 = fma(d, d, m2);
    }
  }
  const float var =
      tg_reduce_sum(m2, lane, sgroup, scratch, scalar_out) * inv_n;
  const float rstd = metal::precise::rsqrt(var + p.eps);

  if ((p.flags & 4u) == 0u && sgroup == 0 && lane == 0) {
    mean_out[tgid] = mean;
    rstd_out[tgid] = rstd;
  }

  const bool has_w = (p.flags & 1u) != 0;
  const bool has_b = (p.flags & 2u) != 0;
  for (uint i = 0; i < kReads; ++i) {
    const uint idx = base + i;
    if (idx < p.N) {
      float v = (xv[i] - mean) * rstd;
      if (has_w) {
        v *= static_cast<float>(weight[idx]);
      }
      if (has_b) {
        v += static_cast<float>(bias[idx]);
      }
      y_row[idx] = static_cast<T>(v);
    }
  }
}

// General looped forward for arbitrarily wide rows (N > tptg * 4).
// Uses two-pass variance to avoid catastrophic cancellation.
template <typename T>
kernel void layer_norm_fwd_looped(
    device T* out [[buffer(0)]],
    device float* mean_out [[buffer(1)]],
    device float* rstd_out [[buffer(2)]],
    device const T* x [[buffer(3)]],
    device const T* weight [[buffer(4)]],
    device const T* bias [[buffer(5)]],
    constant LayerNormParams& p [[buffer(6)]],
    uint tgid [[threadgroup_position_in_grid]],
    uint tid [[thread_position_in_threadgroup]],
    uint tptg [[threads_per_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint sgroup [[simdgroup_index_in_threadgroup]]) {
  constexpr uint kReads = 4;
  threadgroup float scratch[simdgroup_size];
  threadgroup float scalar_out[1];

  const ulong row_off = ulong(tgid) * ulong(p.N);
  device const T* x_row = x + row_off;
  device T* y_row = out + row_off;

  float sum = 0.0f;
  for (uint r = 0; r < p.N; r += tptg * kReads) {
    const uint at = r + tid * kReads;
    for (uint i = 0; i < kReads; ++i) {
      if (at + i < p.N) {
        sum += static_cast<float>(x_row[at + i]);
      }
    }
  }
  const float inv_n = 1.0f / static_cast<float>(p.N);
  const float mean =
      tg_reduce_sum(sum, lane, sgroup, scratch, scalar_out) * inv_n;

  float m2 = 0.0f;
  for (uint r = 0; r < p.N; r += tptg * kReads) {
    const uint at = r + tid * kReads;
    for (uint i = 0; i < kReads; ++i) {
      if (at + i < p.N) {
        const float d = static_cast<float>(x_row[at + i]) - mean;
        m2 = fma(d, d, m2);
      }
    }
  }
  const float var =
      tg_reduce_sum(m2, lane, sgroup, scratch, scalar_out) * inv_n;
  const float rstd = metal::precise::rsqrt(var + p.eps);

  if ((p.flags & 4u) == 0u && sgroup == 0 && lane == 0) {
    mean_out[tgid] = mean;
    rstd_out[tgid] = rstd;
  }

  const bool has_w = (p.flags & 1u) != 0;
  const bool has_b = (p.flags & 2u) != 0;
  for (uint r = 0; r < p.N; r += tptg * kReads) {
    const uint at = r + tid * kReads;
    for (uint i = 0; i < kReads; ++i) {
      const uint idx = at + i;
      if (idx < p.N) {
        float v = (static_cast<float>(x_row[idx]) - mean) * rstd;
        if (has_w) {
          v *= static_cast<float>(weight[idx]);
        }
        if (has_b) {
          v += static_cast<float>(bias[idx]);
        }
        y_row[idx] = static_cast<T>(v);
      }
    }
  }
}

// Per-row moments only (used by layer_norm_backward when mean/rstd are not
// supplied by the caller).
template <typename T>
kernel void layer_norm_moments(
    device float* mean_out [[buffer(0)]],
    device float* rstd_out [[buffer(1)]],
    device const T* x [[buffer(2)]],
    constant LayerNormParams& p [[buffer(3)]],
    uint tgid [[threadgroup_position_in_grid]],
    uint tid [[thread_position_in_threadgroup]],
    uint tptg [[threads_per_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint sgroup [[simdgroup_index_in_threadgroup]]) {
  constexpr uint kReads = 4;
  threadgroup float scratch[simdgroup_size];
  threadgroup float scalar_out[1];

  const ulong row_off = ulong(tgid) * ulong(p.N);
  device const T* x_row = x + row_off;

  float sum = 0.0f;
  for (uint r = 0; r < p.N; r += tptg * kReads) {
    const uint at = r + tid * kReads;
    for (uint i = 0; i < kReads; ++i) {
      if (at + i < p.N) {
        sum += static_cast<float>(x_row[at + i]);
      }
    }
  }
  const float inv_n = 1.0f / static_cast<float>(p.N);
  const float mean =
      tg_reduce_sum(sum, lane, sgroup, scratch, scalar_out) * inv_n;

  float m2 = 0.0f;
  for (uint r = 0; r < p.N; r += tptg * kReads) {
    const uint at = r + tid * kReads;
    for (uint i = 0; i < kReads; ++i) {
      if (at + i < p.N) {
        const float d = static_cast<float>(x_row[at + i]) - mean;
        m2 = fma(d, d, m2);
      }
    }
  }
  const float var =
      tg_reduce_sum(m2, lane, sgroup, scratch, scalar_out) * inv_n;
  if (sgroup == 0 && lane == 0) {
    mean_out[tgid] = mean;
    rstd_out[tgid] = metal::precise::rsqrt(var + p.eps);
  }
}

// Vectorized single-read LayerNorm backward grad_input for aligned rows
// (N % 8 == 0, N <= 8192). Keeps dy*w and x_hat resident in registers so x,
// dy, and weight are read once per row with 128-bit coalesced transactions and
// 0 barriers when N <= 512 (1 simdgroup).
template <typename T>
kernel void layer_norm_bwd_input_vec16(
    device T* dx [[buffer(0)]],
    device const T* dy [[buffer(1)]],
    device const T* x [[buffer(2)]],
    device const float* mean [[buffer(3)]],
    device const float* rstd [[buffer(4)]],
    device const T* weight [[buffer(5)]],
    constant LayerNormParams& p [[buffer(6)]],
    uint tgid [[threadgroup_position_in_grid]],
    uint tid [[thread_position_in_threadgroup]],
    uint tptg [[threads_per_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint sgroup [[simdgroup_index_in_threadgroup]]) {
  threadgroup float s0[simdgroup_size];
  threadgroup float s1[simdgroup_size];
  const bool multi_row = (p.flags & 8u) != 0u;
  const uint row = multi_row ? (tgid * (tptg >> 5u) + sgroup) : tgid;
  if (multi_row && row >= p.M) {
    return;
  }
  const ulong row_off = ulong(row) * ulong(p.N);
  LayerNormVecOps<T>::bwd_input(dx + row_off, dy + row_off, x + row_off,
                                mean[row], rstd[row], weight, p, tid, tptg,
                                lane, sgroup, s0, s1);
}

// LayerNorm backward grad_input: one threadgroup per row.
//   dx = rstd * (dy * w - (sum(dy * w) + x_hat * sum(dy * w * x_hat)) / N)
template <typename T>
kernel void layer_norm_bwd_input(
    device T* dx [[buffer(0)]],
    device const T* dy [[buffer(1)]],
    device const T* x [[buffer(2)]],
    device const float* mean [[buffer(3)]],
    device const float* rstd [[buffer(4)]],
    device const T* weight [[buffer(5)]],
    constant LayerNormParams& p [[buffer(6)]],
    uint tgid [[threadgroup_position_in_grid]],
    uint tid [[thread_position_in_threadgroup]],
    uint tptg [[threads_per_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint sgroup [[simdgroup_index_in_threadgroup]]) {
  constexpr uint kReads = 4;
  threadgroup float s0[simdgroup_size];
  threadgroup float s1[simdgroup_size];
  threadgroup float out2[2];

  const ulong row_off = ulong(tgid) * ulong(p.N);
  device const T* dy_row = dy + row_off;
  device const T* x_row = x + row_off;
  device T* dx_row = dx + row_off;

  const float m = mean[tgid];
  const float r = rstd[tgid];
  const bool has_w = (p.flags & 1u) != 0;

  float sum_dyw = 0.0f;
  float sum_dyw_xh = 0.0f;
  for (uint base = 0; base < p.N; base += tptg * kReads) {
    const uint at = base + tid * kReads;
    for (uint i = 0; i < kReads; ++i) {
      const uint idx = at + i;
      if (idx < p.N) {
        const float wv = has_w ? static_cast<float>(weight[idx]) : 1.0f;
        const float dyw = static_cast<float>(dy_row[idx]) * wv;
        const float xh = (static_cast<float>(x_row[idx]) - m) * r;
        sum_dyw += dyw;
        sum_dyw_xh = fma(dyw, xh, sum_dyw_xh);
      }
    }
  }
  tg_reduce_sum2(sum_dyw, sum_dyw_xh, lane, sgroup, s0, s1, out2);

  const float inv_n = 1.0f / static_cast<float>(p.N);
  const float c1 = sum_dyw * inv_n;
  const float c2 = sum_dyw_xh * inv_n;
  for (uint base = 0; base < p.N; base += tptg * kReads) {
    const uint at = base + tid * kReads;
    for (uint i = 0; i < kReads; ++i) {
      const uint idx = at + i;
      if (idx < p.N) {
        const float wv = has_w ? static_cast<float>(weight[idx]) : 1.0f;
        const float dyw = static_cast<float>(dy_row[idx]) * wv;
        const float xh = (static_cast<float>(x_row[idx]) - m) * r;
        dx_row[idx] = static_cast<T>(r * (dyw - c1 - xh * c2));
      }
    }
  }
}

// LayerNorm backward grad_weight and grad_bias.
// 2D threadgroup (32 cols x 8 rows) for coalesced column loads.
// Grid: (ceil_div(N, 32), gy). When write_partials == 0 (gy == 1), writes
// directly to dweight/dbias; when write_partials == 1 (gy > 1), writes FP32
// partial rows [gy, N] folded by layer_norm_bwd_wb_finalize.
template <typename T>
kernel void layer_norm_bwd_wb(
    device T* dweight [[buffer(0)]],
    device T* dbias [[buffer(1)]],
    device float* part_dw [[buffer(2)]],
    device float* part_db [[buffer(3)]],
    device const T* dy [[buffer(4)]],
    device const T* x [[buffer(5)]],
    device const float* mean [[buffer(6)]],
    device const float* rstd [[buffer(7)]],
    constant LayerNormBwdColParams& p [[buffer(8)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint2 tid [[thread_position_in_threadgroup]]) {
  constexpr uint kRowsY = 8;
  threadgroup float s_dw[kRowsY][33];
  threadgroup float s_db[kRowsY][33];

  const uint col = tgid.x * 32u + tid.x;
  const bool col_ok = col < p.N;
  const bool need_dw = (p.flags & 1u) != 0;
  const bool need_db = (p.flags & 2u) != 0;
  const bool write_partials = (p.flags & 4u) != 0;

  const uint rows_per_chunk = (p.M + p.gy - 1u) / p.gy;
  const uint m_start = tgid.y * rows_per_chunk;
  const uint m_end = min(m_start + rows_per_chunk, p.M);

  float acc_dw = 0.0f;
  float acc_db = 0.0f;
  if (col_ok) {
    for (uint m = m_start + tid.y; m < m_end; m += kRowsY) {
      const ulong off = ulong(m) * ulong(p.N) + ulong(col);
      const float dyv = static_cast<float>(dy[off]);
      if (need_db) {
        acc_db += dyv;
      }
      if (need_dw) {
        const float xh = (static_cast<float>(x[off]) - mean[m]) * rstd[m];
        acc_dw = fma(dyv, xh, acc_dw);
      }
    }
  }

  s_dw[tid.y][tid.x] = acc_dw;
  s_db[tid.y][tid.x] = acc_db;
  threadgroup_barrier(mem_flags::mem_threadgroup);

  if (tid.y == 0 && col_ok) {
    float dw = 0.0f;
    float db = 0.0f;
    for (uint i = 0; i < kRowsY; ++i) {
      dw += s_dw[i][tid.x];
      db += s_db[i][tid.x];
    }
    if (write_partials) {
      const ulong poff = ulong(tgid.y) * ulong(p.N) + ulong(col);
      if (need_dw) {
        part_dw[poff] = dw;
      }
      if (need_db) {
        part_db[poff] = db;
      }
    } else {
      if (need_dw) {
        dweight[col] = static_cast<T>(dw);
      }
      if (need_db) {
        dbias[col] = static_cast<T>(db);
      }
    }
  }
}

// Folds FP32 partial column sums produced by layer_norm_bwd_wb when gy > 1.
template <typename T>
kernel void layer_norm_bwd_wb_finalize(
    device T* dweight [[buffer(0)]],
    device T* dbias [[buffer(1)]],
    device const float* part_dw [[buffer(2)]],
    device const float* part_db [[buffer(3)]],
    constant LayerNormBwdColParams& p [[buffer(4)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint2 tid [[thread_position_in_threadgroup]]) {
  constexpr uint kRowsY = 8;
  threadgroup float s_dw[kRowsY][33];
  threadgroup float s_db[kRowsY][33];

  const uint col = tgid.x * 32u + tid.x;
  const bool col_ok = col < p.N;
  const bool need_dw = (p.flags & 1u) != 0;
  const bool need_db = (p.flags & 2u) != 0;

  float acc_dw = 0.0f;
  float acc_db = 0.0f;
  if (col_ok) {
    for (uint g = tid.y; g < p.gy; g += kRowsY) {
      const ulong poff = ulong(g) * ulong(p.N) + ulong(col);
      if (need_dw) {
        acc_dw += part_dw[poff];
      }
      if (need_db) {
        acc_db += part_db[poff];
      }
    }
  }
  s_dw[tid.y][tid.x] = acc_dw;
  s_db[tid.y][tid.x] = acc_db;
  threadgroup_barrier(mem_flags::mem_threadgroup);

  if (tid.y == 0 && col_ok) {
    float dw = 0.0f;
    float db = 0.0f;
    for (uint i = 0; i < kRowsY; ++i) {
      dw += s_dw[i][tid.x];
      db += s_db[i][tid.x];
    }
    if (need_dw) {
      dweight[col] = static_cast<T>(dw);
    }
    if (need_db) {
      dbias[col] = static_cast<T>(db);
    }
  }
}

// ============================================================================
// BatchNorm Forward & Backward (Zero Host Sync)
// ============================================================================

// Evaluation-mode BatchNorm fused directly against running_mean, running_var,
// and optional weight/bias (all read in FP32).
template <typename T>
kernel void batch_norm_eval_fused(
    device T* out [[buffer(0)]],
    device const T* x [[buffer(1)]],
    device const float* running_mean [[buffer(2)]],
    device const float* running_var [[buffer(3)]],
    device const float* weight [[buffer(4)]],
    device const float* bias [[buffer(5)]],
    constant BatchNormParams& p [[buffer(6)]],
    uint3 gid [[thread_position_in_grid]]) {
  if (gid.x >= p.spatial || gid.y >= p.channels || gid.z >= p.batch) {
    return;
  }
  const uint c = gid.y;
  const ulong offset =
      (ulong(gid.z) * ulong(p.channels) + ulong(c)) * ulong(p.spatial) +
      ulong(gid.x);
  const float invstd = metal::precise::rsqrt(running_var[c] + p.eps);
  const float w = (p.flags & 1u) ? weight[c] : 1.0f;
  const float b = (p.flags & 2u) ? bias[c] : 0.0f;
  const float v = (static_cast<float>(x[offset]) - running_mean[c]) * invstd;
  out[offset] = static_cast<T>(fma(v, w, b));
}

// Vectorized evaluation-mode BatchNorm (spatial % 4 == 0, aligned rows).
template <typename T>
kernel void batch_norm_eval_fused_vec4(
    device T* out [[buffer(0)]],
    device const T* x [[buffer(1)]],
    device const float* running_mean [[buffer(2)]],
    device const float* running_var [[buffer(3)]],
    device const float* weight [[buffer(4)]],
    device const float* bias [[buffer(5)]],
    constant BatchNormParams& p [[buffer(6)]],
    uint3 gid [[thread_position_in_grid]]) {
  const uint s4 = p.spatial >> 2u;
  if (gid.x >= s4 || gid.y >= p.channels || gid.z >= p.batch) {
    return;
  }
  const uint c = gid.y;
  const ulong offset =
      (ulong(gid.z) * ulong(p.channels) + ulong(c)) * ulong(p.spatial) +
      ulong(gid.x << 2u);
  const float invstd = metal::precise::rsqrt(running_var[c] + p.eps);
  const float w = (p.flags & 1u) ? weight[c] : 1.0f;
  const float b = (p.flags & 2u) ? bias[c] : 0.0f;
  const float scale = invstd * w;
  const float shift = fma(-running_mean[c], scale, b);
  const float4 xv = load4_f32<T>(x + offset);
  store4_f32<T>(out + offset, fma(xv, scale, shift));
}

// Single-pass Chan-Welford BatchNorm training stats with split-N parallelism
// (grid = (C, num_splits), num_splits encoded in p.flags bits 8..15).
// Eliminates 64-bit divisions and uses 128-bit float4 loads when spatial % 4 == 0.
template <typename T>
kernel void batch_norm_stats_part(
    device float* save_mean [[buffer(0)]],
    device float* save_invstd [[buffer(1)]],
    device float* running_mean [[buffer(2)]],
    device float* running_var [[buffer(3)]],
    device float* save_var [[buffer(4)]],
    device float* part_buf [[buffer(5)]],
    device const T* x [[buffer(6)]],
    constant BatchNormParams& p [[buffer(7)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint2 tid2 [[thread_position_in_threadgroup]],
    uint2 tptg2 [[threads_per_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint sgroup [[simdgroup_index_in_threadgroup]]) {
  threadgroup float s_cnt[simdgroup_size];
  threadgroup float s_mean[simdgroup_size];
  threadgroup float s_m2[simdgroup_size];

  const uint c = tgid.x;
  const uint split_idx = tgid.y;
  const uint tid = tid2.x;
  const uint tptg = tptg2.x;
  const uint num_sg = tptg >> 5u;
  const uint num_splits = max(1u, (p.flags >> 8u) & 0xFFu);

  const uint b_per = (p.batch + num_splits - 1u) / num_splits;
  const uint n_start = min(split_idx * b_per, p.batch);
  const uint n_end = min(n_start + b_per, p.batch);

  const ulong stride_n = ulong(p.channels) * ulong(p.spatial);
  const ulong c_off = ulong(c) * ulong(p.spatial);

  float cnt = 0.0f;
  float mean = 0.0f;
  float m2 = 0.0f;

  if (p.spatial == 1u) {
    for (uint n = n_start + tid; n < n_end; n += tptg) {
      const float xv = static_cast<float>(x[ulong(n) * stride_n + c_off]);
      cnt += 1.0f;
      const float d = xv - mean;
      const float nm = mean + d / cnt;
      m2 = fma(d, xv - nm, m2);
      mean = nm;
    }
  } else if ((p.spatial & 3u) == 0u) {
    const uint s4 = p.spatial >> 2u;
    for (uint n = n_start; n < n_end; ++n) {
      device const T* row = x + ulong(n) * stride_n + c_off;
      for (uint s = tid; s < s4; s += tptg) {
        const float4 xv = load4_f32<T>(row + (s << 2u));
        const float bm = ((xv.x + xv.y) + (xv.z + xv.w)) * 0.25f;
        const float4 bd = xv - bm;
        const float bm2 = fma(bd.x, bd.x, fma(bd.y, bd.y, fma(bd.z, bd.z, bd.w * bd.w)));
        welford_combine(cnt, mean, m2, 4.0f, bm, bm2);
      }
    }
  } else {
    for (uint n = n_start; n < n_end; ++n) {
      device const T* row = x + ulong(n) * stride_n + c_off;
      for (uint s = tid; s < p.spatial; s += tptg) {
        const float xv = static_cast<float>(row[s]);
        cnt += 1.0f;
        const float d = xv - mean;
        const float nm = mean + d / cnt;
        m2 = fma(d, xv - nm, m2);
        mean = nm;
      }
    }
  }

  tg_welford_reduce(cnt, mean, m2, lane, sgroup, num_sg, s_cnt, s_mean, s_m2);

  if (sgroup == 0u && lane == 0u) {
    if (num_splits > 1u) {
      const ulong pidx = (ulong(c) * ulong(num_splits) + ulong(split_idx)) * 3ul;
      part_buf[pidx + 0ul] = cnt;
      part_buf[pidx + 1ul] = mean;
      part_buf[pidx + 2ul] = m2;
    } else {
      const ulong count = ulong(p.batch) * ulong(p.spatial);
      const float var = (cnt > 0.0f) ? max(0.0f, m2 / cnt) : 0.0f;
      save_mean[c] = mean;
      save_invstd[c] = metal::precise::rsqrt(var + p.eps);
      if ((p.flags & 16u) != 0u) {
        save_var[c] = var;
      }
      if ((p.flags & 8u) != 0u) {
        const float unbiased =
            (count > 1ul)
                ? (static_cast<float>(count) / static_cast<float>(count - 1ul))
                : 1.0f;
        const float mom = p.momentum;
        const float keep = 1.0f - mom;
        running_mean[c] = fma(mom, mean, keep * running_mean[c]);
        running_var[c] = fma(mom, var * unbiased, keep * running_var[c]);
      }
    }
  }
}

// Stage 2 finalize for split-N BatchNorm stats: 1 simdgroup (32 threads) per C.
kernel void batch_norm_stats_finalize(
    device float* save_mean [[buffer(0)]],
    device float* save_invstd [[buffer(1)]],
    device float* running_mean [[buffer(2)]],
    device float* running_var [[buffer(3)]],
    device float* save_var [[buffer(4)]],
    device const float* part_buf [[buffer(5)]],
    constant BatchNormParams& p [[buffer(6)]],
    uint c [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]]) {
  const uint num_splits = max(1u, (p.flags >> 8u) & 0xFFu);
  float cnt = 0.0f;
  float mean = 0.0f;
  float m2 = 0.0f;
  if (lane < num_splits) {
    const ulong pidx = (ulong(c) * ulong(num_splits) + ulong(lane)) * 3ul;
    cnt = part_buf[pidx + 0ul];
    mean = part_buf[pidx + 1ul];
    m2 = part_buf[pidx + 2ul];
  }
  for (uint off = simdgroup_size / 2u; off > 0u; off >>= 1u) {
    const float oc = simd_shuffle_down(cnt, off);
    const float om = simd_shuffle_down(mean, off);
    const float om2 = simd_shuffle_down(m2, off);
    welford_combine(cnt, mean, m2, oc, om, om2);
  }
  if (lane == 0u) {
    const ulong count = ulong(p.batch) * ulong(p.spatial);
    const float var = (cnt > 0.0f) ? max(0.0f, m2 / cnt) : 0.0f;
    save_mean[c] = mean;
    save_invstd[c] = metal::precise::rsqrt(var + p.eps);
    if ((p.flags & 16u) != 0u) {
      save_var[c] = var;
    }
    if ((p.flags & 8u) != 0u) {
      const float unbiased =
          (count > 1ul)
              ? (static_cast<float>(count) / static_cast<float>(count - 1ul))
              : 1.0f;
      const float mom = p.momentum;
      const float keep = 1.0f - mom;
      running_mean[c] = fma(mom, mean, keep * running_mean[c]);
      running_var[c] = fma(mom, var * unbiased, keep * running_var[c]);
    }
  }
}

// Vectorized BatchNorm apply (spatial % 4 == 0, aligned rows).
template <typename T>
kernel void batch_norm_apply_vec4(
    device T* out [[buffer(0)]],
    device const T* x [[buffer(1)]],
    device const float* mean [[buffer(2)]],
    device const float* invstd [[buffer(3)]],
    device const float* weight [[buffer(4)]],
    device const float* bias [[buffer(5)]],
    constant BatchNormParams& p [[buffer(6)]],
    uint3 gid [[thread_position_in_grid]]) {
  const uint s4 = p.spatial >> 2u;
  if (gid.x >= s4 || gid.y >= p.channels || gid.z >= p.batch) {
    return;
  }
  const uint c = gid.y;
  const ulong offset =
      (ulong(gid.z) * ulong(p.channels) + ulong(c)) * ulong(p.spatial) +
      ulong(gid.x << 2u);
  const float w = (p.flags & 1u) ? weight[c] : 1.0f;
  const float b = (p.flags & 2u) ? bias[c] : 0.0f;
  const float scale = invstd[c] * w;
  const float shift = fma(-mean[c], scale, b);
  const float4 xv = load4_f32<T>(x + offset);
  store4_f32<T>(out + offset, fma(xv, scale, shift));
}

// Single-pass fused BatchNorm backward stats + gradient reduction when saved
// mean/invstd are not provided. Reads x and dy ONCE with float4 coalescing,
// zero 64-bit divisions, and split-N parallelism across (C, num_splits).
template <typename T>
kernel void batch_norm_bwd_fused_part(
    device float* mean_out [[buffer(0)]],
    device float* invstd_out [[buffer(1)]],
    device float* sum_dy_out [[buffer(2)]],
    device float* sum_dy_xmu_out [[buffer(3)]],
    device float* grad_weight_out [[buffer(4)]],
    device float* grad_bias_out [[buffer(5)]],
    device float* part_buf [[buffer(6)]],
    device const T* dy [[buffer(7)]],
    device const T* x [[buffer(8)]],
    constant BatchNormParams& p [[buffer(9)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint2 tid2 [[thread_position_in_threadgroup]],
    uint2 tptg2 [[threads_per_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint sgroup [[simdgroup_index_in_threadgroup]]) {
  threadgroup float s_cnt[simdgroup_size];
  threadgroup float s_mean[simdgroup_size];
  threadgroup float s_m2[simdgroup_size];
  threadgroup float s_sdy[simdgroup_size];
  threadgroup float s_sdyx[simdgroup_size];

  const uint c = tgid.x;
  const uint split_idx = tgid.y;
  const uint tid = tid2.x;
  const uint tptg = tptg2.x;
  const uint num_sg = tptg >> 5u;
  const uint num_splits = max(1u, (p.flags >> 8u) & 0xFFu);

  const uint b_per = (p.batch + num_splits - 1u) / num_splits;
  const uint n_start = min(split_idx * b_per, p.batch);
  const uint n_end = min(n_start + b_per, p.batch);

  const ulong stride_n = ulong(p.channels) * ulong(p.spatial);
  const ulong c_off = ulong(c) * ulong(p.spatial);

  float cnt = 0.0f;
  float mean = 0.0f;
  float m2 = 0.0f;
  float sdy = 0.0f;
  float sdyx = 0.0f;

  if (p.spatial == 1u) {
    for (uint n = n_start + tid; n < n_end; n += tptg) {
      const ulong off = ulong(n) * stride_n + c_off;
      const float xv = static_cast<float>(x[off]);
      const float dyv = static_cast<float>(dy[off]);
      cnt += 1.0f;
      const float d = xv - mean;
      const float nm = mean + d / cnt;
      const float d2 = xv - nm;
      m2 = fma(d, d2, m2);
      sdyx = fma(mean - nm, sdy, fma(dyv, d2, sdyx));
      sdy += dyv;
      mean = nm;
    }
  } else if ((p.spatial & 3u) == 0u) {
    const uint s4 = p.spatial >> 2u;
    for (uint n = n_start; n < n_end; ++n) {
      const ulong base = ulong(n) * stride_n + c_off;
      device const T* x_row = x + base;
      device const T* dy_row = dy + base;
      for (uint s = tid; s < s4; s += tptg) {
        const uint so = s << 2u;
        const float4 xv = load4_f32<T>(x_row + so);
        const float4 dyv = load4_f32<T>(dy_row + so);
        const float bm = ((xv.x + xv.y) + (xv.z + xv.w)) * 0.25f;
        const float4 bd = xv - bm;
        const float bm2 = fma(bd.x, bd.x, fma(bd.y, bd.y, fma(bd.z, bd.z, bd.w * bd.w)));
        const float bsdy = (dyv.x + dyv.y) + (dyv.z + dyv.w);
        const float bsdyx = fma(dyv.x, bd.x, fma(dyv.y, bd.y, fma(dyv.z, bd.z, dyv.w * bd.w)));
        welford_bwd_combine(cnt, mean, m2, sdy, sdyx, 4.0f, bm, bm2, bsdy, bsdyx);
      }
    }
  } else {
    for (uint n = n_start; n < n_end; ++n) {
      const ulong base = ulong(n) * stride_n + c_off;
      device const T* x_row = x + base;
      device const T* dy_row = dy + base;
      for (uint s = tid; s < p.spatial; s += tptg) {
        const float xv = static_cast<float>(x_row[s]);
        const float dyv = static_cast<float>(dy_row[s]);
        cnt += 1.0f;
        const float d = xv - mean;
        const float nm = mean + d / cnt;
        const float d2 = xv - nm;
        m2 = fma(d, d2, m2);
        sdyx = fma(mean - nm, sdy, fma(dyv, d2, sdyx));
        sdy += dyv;
        mean = nm;
      }
    }
  }

  tg_welford_bwd_reduce(cnt, mean, m2, sdy, sdyx, lane, sgroup, num_sg,
                        s_cnt, s_mean, s_m2, s_sdy, s_sdyx);

  if (sgroup == 0u && lane == 0u) {
    if (num_splits > 1u) {
      const ulong pidx = (ulong(c) * ulong(num_splits) + ulong(split_idx)) * 5ul;
      part_buf[pidx + 0ul] = cnt;
      part_buf[pidx + 1ul] = mean;
      part_buf[pidx + 2ul] = m2;
      part_buf[pidx + 3ul] = sdy;
      part_buf[pidx + 4ul] = sdyx;
    } else {
      const float var = (cnt > 0.0f) ? max(0.0f, m2 / cnt) : 0.0f;
      const float invstd = metal::precise::rsqrt(var + p.eps);
      mean_out[c] = mean;
      invstd_out[c] = invstd;
      sum_dy_out[c] = sdy;
      sum_dy_xmu_out[c] = sdyx;
      grad_weight_out[c] = sdyx * invstd;
      grad_bias_out[c] = sdy;
    }
  }
}

// Stage 2 finalize for fused BatchNorm backward stats + reduce.
kernel void batch_norm_bwd_fused_finalize(
    device float* mean_out [[buffer(0)]],
    device float* invstd_out [[buffer(1)]],
    device float* sum_dy_out [[buffer(2)]],
    device float* sum_dy_xmu_out [[buffer(3)]],
    device float* grad_weight_out [[buffer(4)]],
    device float* grad_bias_out [[buffer(5)]],
    device const float* part_buf [[buffer(6)]],
    constant BatchNormParams& p [[buffer(7)]],
    uint c [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]]) {
  const uint num_splits = max(1u, (p.flags >> 8u) & 0xFFu);
  float cnt = 0.0f;
  float mean = 0.0f;
  float m2 = 0.0f;
  float sdy = 0.0f;
  float sdyx = 0.0f;
  if (lane < num_splits) {
    const ulong pidx = (ulong(c) * ulong(num_splits) + ulong(lane)) * 5ul;
    cnt = part_buf[pidx + 0ul];
    mean = part_buf[pidx + 1ul];
    m2 = part_buf[pidx + 2ul];
    sdy = part_buf[pidx + 3ul];
    sdyx = part_buf[pidx + 4ul];
  }
  for (uint off = simdgroup_size / 2u; off > 0u; off >>= 1u) {
    const float oc = simd_shuffle_down(cnt, off);
    const float om = simd_shuffle_down(mean, off);
    const float om2 = simd_shuffle_down(m2, off);
    const float osdy = simd_shuffle_down(sdy, off);
    const float osdyx = simd_shuffle_down(sdyx, off);
    welford_bwd_combine(cnt, mean, m2, sdy, sdyx, oc, om, om2, osdy, osdyx);
  }
  if (lane == 0u) {
    const float var = (cnt > 0.0f) ? max(0.0f, m2 / cnt) : 0.0f;
    const float invstd = metal::precise::rsqrt(var + p.eps);
    mean_out[c] = mean;
    invstd_out[c] = invstd;
    sum_dy_out[c] = sdy;
    sum_dy_xmu_out[c] = sdyx;
    grad_weight_out[c] = sdyx * invstd;
    grad_bias_out[c] = sdy;
  }
}

// Split-N vectorized BatchNorm backward reduction given known mean & invstd.
template <typename T>
kernel void batch_norm_bwd_reduce_part(
    device float* sum_dy_out [[buffer(0)]],
    device float* sum_dy_xmu_out [[buffer(1)]],
    device float* grad_weight_out [[buffer(2)]],
    device float* grad_bias_out [[buffer(3)]],
    device float* part_buf [[buffer(4)]],
    device const T* dy [[buffer(5)]],
    device const T* x [[buffer(6)]],
    device const float* mean [[buffer(7)]],
    device const float* invstd [[buffer(8)]],
    constant BatchNormParams& p [[buffer(9)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint2 tid2 [[thread_position_in_threadgroup]],
    uint2 tptg2 [[threads_per_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint sgroup [[simdgroup_index_in_threadgroup]]) {
  threadgroup float s0[simdgroup_size];
  threadgroup float s1[simdgroup_size];

  const uint c = tgid.x;
  const uint split_idx = tgid.y;
  const uint tid = tid2.x;
  const uint tptg = tptg2.x;
  const uint num_sg = tptg >> 5u;
  const uint num_splits = max(1u, (p.flags >> 8u) & 0xFFu);

  const uint b_per = (p.batch + num_splits - 1u) / num_splits;
  const uint n_start = min(split_idx * b_per, p.batch);
  const uint n_end = min(n_start + b_per, p.batch);

  const ulong stride_n = ulong(p.channels) * ulong(p.spatial);
  const ulong c_off = ulong(c) * ulong(p.spatial);
  const float mu = mean[c];

  float s_dy = 0.0f;
  float s_dy_xmu = 0.0f;

  if (p.spatial == 1u) {
    for (uint n = n_start + tid; n < n_end; n += tptg) {
      const ulong off = ulong(n) * stride_n + c_off;
      const float dyv = static_cast<float>(dy[off]);
      const float xv = static_cast<float>(x[off]);
      s_dy += dyv;
      s_dy_xmu = fma(dyv, xv - mu, s_dy_xmu);
    }
  } else if ((p.spatial & 3u) == 0u) {
    const uint s4 = p.spatial >> 2u;
    float4 sdy4 = float4(0.0f);
    float4 sdyx4 = float4(0.0f);
    for (uint n = n_start; n < n_end; ++n) {
      const ulong base = ulong(n) * stride_n + c_off;
      device const T* dy_row = dy + base;
      device const T* x_row = x + base;
      for (uint s = tid; s < s4; s += tptg) {
        const uint so = s << 2u;
        const float4 dyv = load4_f32<T>(dy_row + so);
        const float4 xv = load4_f32<T>(x_row + so);
        sdy4 += dyv;
        sdyx4 = fma(dyv, xv - mu, sdyx4);
      }
    }
    s_dy = (sdy4.x + sdy4.y) + (sdy4.z + sdy4.w);
    s_dy_xmu = (sdyx4.x + sdyx4.y) + (sdyx4.z + sdyx4.w);
  } else {
    for (uint n = n_start; n < n_end; ++n) {
      const ulong base = ulong(n) * stride_n + c_off;
      device const T* dy_row = dy + base;
      device const T* x_row = x + base;
      for (uint s = tid; s < p.spatial; s += tptg) {
        const float dyv = static_cast<float>(dy_row[s]);
        const float xv = static_cast<float>(x_row[s]);
        s_dy += dyv;
        s_dy_xmu = fma(dyv, xv - mu, s_dy_xmu);
      }
    }
  }

  tg_reduce_sum2_root(s_dy, s_dy_xmu, lane, sgroup, num_sg, s0, s1);

  if (sgroup == 0u && lane == 0u) {
    if (num_splits > 1u) {
      const ulong pidx = (ulong(c) * ulong(num_splits) + ulong(split_idx)) * 2ul;
      part_buf[pidx + 0ul] = s_dy;
      part_buf[pidx + 1ul] = s_dy_xmu;
    } else {
      sum_dy_out[c] = s_dy;
      sum_dy_xmu_out[c] = s_dy_xmu;
      grad_weight_out[c] = s_dy_xmu * invstd[c];
      grad_bias_out[c] = s_dy;
    }
  }
}

// Stage 2 finalize for split-N BatchNorm backward reduction.
kernel void batch_norm_bwd_reduce_finalize(
    device float* sum_dy_out [[buffer(0)]],
    device float* sum_dy_xmu_out [[buffer(1)]],
    device float* grad_weight_out [[buffer(2)]],
    device float* grad_bias_out [[buffer(3)]],
    device const float* part_buf [[buffer(4)]],
    device const float* invstd [[buffer(5)]],
    constant BatchNormParams& p [[buffer(6)]],
    uint c [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]]) {
  const uint num_splits = max(1u, (p.flags >> 8u) & 0xFFu);
  float s_dy = 0.0f;
  float s_dy_xmu = 0.0f;
  if (lane < num_splits) {
    const ulong pidx = (ulong(c) * ulong(num_splits) + ulong(lane)) * 2ul;
    s_dy = part_buf[pidx + 0ul];
    s_dy_xmu = part_buf[pidx + 1ul];
  }
  s_dy = simd_sum(s_dy);
  s_dy_xmu = simd_sum(s_dy_xmu);
  if (lane == 0u) {
    sum_dy_out[c] = s_dy;
    sum_dy_xmu_out[c] = s_dy_xmu;
    grad_weight_out[c] = s_dy_xmu * invstd[c];
    grad_bias_out[c] = s_dy;
  }
}

// Vectorized BatchNorm backward grad_input (spatial % 4 == 0, aligned rows).
template <typename T>
kernel void batch_norm_bwd_input_vec4(
    device T* dx [[buffer(0)]],
    device const T* dy [[buffer(1)]],
    device const T* x [[buffer(2)]],
    device const float* mean [[buffer(3)]],
    device const float* invstd [[buffer(4)]],
    device const float* weight [[buffer(5)]],
    device const float* sum_dy [[buffer(6)]],
    device const float* sum_dy_xmu [[buffer(7)]],
    constant BatchNormParams& p [[buffer(8)]],
    uint3 gid [[thread_position_in_grid]]) {
  const uint s4 = p.spatial >> 2u;
  if (gid.x >= s4 || gid.y >= p.channels || gid.z >= p.batch) {
    return;
  }
  const uint c = gid.y;
  const ulong offset =
      (ulong(gid.z) * ulong(p.channels) + ulong(c)) * ulong(p.spatial) +
      ulong(gid.x << 2u);
  const float r = invstd[c];
  const float w = (p.flags & 1u) ? weight[c] : 1.0f;
  const float rw = r * w;
  const float4 dyv = load4_f32<T>(dy + offset);
  if ((p.flags & 4u) != 0u) {
    const float inv_m =
        1.0f / static_cast<float>(ulong(p.batch) * ulong(p.spatial));
    const float gm = sum_dy[c] * inv_m;
    const float k = sum_dy_xmu[c] * r * r * inv_m;
    const float mu = mean[c];
    const float4 xv = load4_f32<T>(x + offset);
    const float4 dxv = (dyv - gm - (xv - mu) * k) * rw;
    store4_f32<T>(dx + offset, dxv);
  } else {
    store4_f32<T>(dx + offset, dyv * rw);
  }
}

// Training-mode per-channel statistics kernel: one threadgroup per channel.
// Computes two-pass mean and variance in FP32, writes save_mean and
// save_invstd, and updates FP32 running_mean/running_var in-place with
// Bessel's correction when requested.
template <typename T>
kernel void batch_norm_stats(
    device float* save_mean [[buffer(0)]],
    device float* save_invstd [[buffer(1)]],
    device float* running_mean [[buffer(2)]],
    device float* running_var [[buffer(3)]],
    device float* save_var [[buffer(4)]],
    device const T* x [[buffer(5)]],
    constant BatchNormParams& p [[buffer(6)]],
    uint c [[threadgroup_position_in_grid]],
    uint tid [[thread_position_in_threadgroup]],
    uint tptg [[threads_per_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint sgroup [[simdgroup_index_in_threadgroup]]) {
  threadgroup float scratch[simdgroup_size];
  threadgroup float scalar_out[1];

  const ulong count = ulong(p.batch) * ulong(p.spatial);
  const ulong stride_n = ulong(p.channels) * ulong(p.spatial);
  const ulong c_off = ulong(c) * ulong(p.spatial);

  float sum = 0.0f;
  for (ulong k = ulong(tid); k < count; k += ulong(tptg)) {
    const ulong n = (p.spatial == 1u) ? k : (k / ulong(p.spatial));
    const ulong s = (p.spatial == 1u) ? 0ul : (k - n * ulong(p.spatial));
    sum += static_cast<float>(x[n * stride_n + c_off + s]);
  }
  const float inv_count = 1.0f / static_cast<float>(count);
  const float mean =
      tg_reduce_sum(sum, lane, sgroup, scratch, scalar_out) * inv_count;

  float m2 = 0.0f;
  for (ulong k = ulong(tid); k < count; k += ulong(tptg)) {
    const ulong n = (p.spatial == 1u) ? k : (k / ulong(p.spatial));
    const ulong s = (p.spatial == 1u) ? 0ul : (k - n * ulong(p.spatial));
    const float d = static_cast<float>(x[n * stride_n + c_off + s]) - mean;
    m2 = fma(d, d, m2);
  }
  const float var =
      tg_reduce_sum(m2, lane, sgroup, scratch, scalar_out) * inv_count;

  if (sgroup == 0 && lane == 0) {
    save_mean[c] = mean;
    save_invstd[c] = metal::precise::rsqrt(var + p.eps);
    if ((p.flags & 16u) != 0) {
      save_var[c] = var;
    }
    if ((p.flags & 8u) != 0) {
      const float unbiased =
          (count > 1ul)
              ? (static_cast<float>(count) / static_cast<float>(count - 1ul))
              : 1.0f;
      const float mom = p.momentum;
      const float keep = 1.0f - mom;
      running_mean[c] = fma(mom, mean, keep * running_mean[c]);
      running_var[c] = fma(mom, var * unbiased, keep * running_var[c]);
    }
  }
}

// Updates non-FP32 (Float16/BFloat16) running_mean and running_var in-place on
// GPU from the FP32 batch statistics.
template <typename T>
kernel void batch_norm_update_running(
    device T* running_mean [[buffer(0)]],
    device T* running_var [[buffer(1)]],
    device const float* batch_mean [[buffer(2)]],
    device const float* batch_var [[buffer(3)]],
    constant BatchNormParams& p [[buffer(4)]],
    uint c [[thread_position_in_grid]]) {
  if (c >= p.channels) {
    return;
  }
  const ulong count = ulong(p.batch) * ulong(p.spatial);
  const float unbiased =
      (count > 1ul)
          ? (static_cast<float>(count) / static_cast<float>(count - 1ul))
          : 1.0f;
  const float mom = p.momentum;
  const float keep = 1.0f - mom;
  const float rm = static_cast<float>(running_mean[c]);
  const float rv = static_cast<float>(running_var[c]);
  running_mean[c] = static_cast<T>(fma(mom, batch_mean[c], keep * rm));
  running_var[c] =
      static_cast<T>(fma(mom, batch_var[c] * unbiased, keep * rv));
}

// Applies per-channel BatchNorm normalization with FP32 mean/invstd/weight/bias.
template <typename T>
kernel void batch_norm_apply(
    device T* out [[buffer(0)]],
    device const T* x [[buffer(1)]],
    device const float* mean [[buffer(2)]],
    device const float* invstd [[buffer(3)]],
    device const float* weight [[buffer(4)]],
    device const float* bias [[buffer(5)]],
    constant BatchNormParams& p [[buffer(6)]],
    uint3 gid [[thread_position_in_grid]]) {
  if (gid.x >= p.spatial || gid.y >= p.channels || gid.z >= p.batch) {
    return;
  }
  const uint c = gid.y;
  const ulong offset =
      (ulong(gid.z) * ulong(p.channels) + ulong(c)) * ulong(p.spatial) +
      ulong(gid.x);
  const float w = (p.flags & 1u) ? weight[c] : 1.0f;
  const float b = (p.flags & 2u) ? bias[c] : 0.0f;
  const float v = (static_cast<float>(x[offset]) - mean[c]) * invstd[c];
  out[offset] = static_cast<T>(fma(v, w, b));
}

// Computes invstd[c] = rsqrt(var[c] + eps) on GPU for eval-mode backward.
kernel void batch_norm_var_to_invstd(
    device float* invstd [[buffer(0)]],
    device const float* var [[buffer(1)]],
    constant BatchNormParams& p [[buffer(2)]],
    uint c [[thread_position_in_grid]]) {
  if (c >= p.channels) {
    return;
  }
  invstd[c] = metal::precise::rsqrt(var[c] + p.eps);
}

// BatchNorm backward per-channel reduction: one threadgroup per channel.
// Produces sum_dy, sum_dy_xmu, grad_weight (FP32), and grad_bias (FP32).
template <typename T>
kernel void batch_norm_bwd_reduce(
    device float* sum_dy_out [[buffer(0)]],
    device float* sum_dy_xmu_out [[buffer(1)]],
    device float* grad_weight_out [[buffer(2)]],
    device float* grad_bias_out [[buffer(3)]],
    device const T* dy [[buffer(4)]],
    device const T* x [[buffer(5)]],
    device const float* mean [[buffer(6)]],
    device const float* invstd [[buffer(7)]],
    constant BatchNormParams& p [[buffer(8)]],
    uint c [[threadgroup_position_in_grid]],
    uint tid [[thread_position_in_threadgroup]],
    uint tptg [[threads_per_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint sgroup [[simdgroup_index_in_threadgroup]]) {
  threadgroup float s0[simdgroup_size];
  threadgroup float s1[simdgroup_size];
  threadgroup float out2[2];

  const ulong count = ulong(p.batch) * ulong(p.spatial);
  const ulong stride_n = ulong(p.channels) * ulong(p.spatial);
  const ulong c_off = ulong(c) * ulong(p.spatial);
  const float mu = mean[c];

  float s_dy = 0.0f;
  float s_dy_xmu = 0.0f;
  for (ulong k = ulong(tid); k < count; k += ulong(tptg)) {
    const ulong n = (p.spatial == 1u) ? k : (k / ulong(p.spatial));
    const ulong s = (p.spatial == 1u) ? 0ul : (k - n * ulong(p.spatial));
    const ulong off = n * stride_n + c_off + s;
    const float dyv = static_cast<float>(dy[off]);
    const float xv = static_cast<float>(x[off]);
    s_dy += dyv;
    s_dy_xmu = fma(dyv, xv - mu, s_dy_xmu);
  }
  tg_reduce_sum2(s_dy, s_dy_xmu, lane, sgroup, s0, s1, out2);

  if (sgroup == 0 && lane == 0) {
    sum_dy_out[c] = s_dy;
    sum_dy_xmu_out[c] = s_dy_xmu;
    grad_weight_out[c] = s_dy_xmu * invstd[c];
    grad_bias_out[c] = s_dy;
  }
}

// BatchNorm backward grad_input elementwise pass over (spatial, channels, batch).
template <typename T>
kernel void batch_norm_bwd_input(
    device T* dx [[buffer(0)]],
    device const T* dy [[buffer(1)]],
    device const T* x [[buffer(2)]],
    device const float* mean [[buffer(3)]],
    device const float* invstd [[buffer(4)]],
    device const float* weight [[buffer(5)]],
    device const float* sum_dy [[buffer(6)]],
    device const float* sum_dy_xmu [[buffer(7)]],
    constant BatchNormParams& p [[buffer(8)]],
    uint3 gid [[thread_position_in_grid]]) {
  if (gid.x >= p.spatial || gid.y >= p.channels || gid.z >= p.batch) {
    return;
  }
  const uint c = gid.y;
  const ulong offset =
      (ulong(gid.z) * ulong(p.channels) + ulong(c)) * ulong(p.spatial) +
      ulong(gid.x);
  const float r = invstd[c];
  const float w = (p.flags & 1u) ? weight[c] : 1.0f;
  const float dyv = static_cast<float>(dy[offset]);
  if ((p.flags & 4u) != 0) {
    const float inv_m =
        1.0f / static_cast<float>(ulong(p.batch) * ulong(p.spatial));
    const float gm = sum_dy[c] * inv_m;
    const float k = sum_dy_xmu[c] * r * r * inv_m;
    const float xv = static_cast<float>(x[offset]);
    dx[offset] = static_cast<T>((dyv - gm - (xv - mean[c]) * k) * r * w);
  } else {
    dx[offset] = static_cast<T>(dyv * r * w);
  }
}

// ============================================================================
// GroupNorm Forward & Backward
// ============================================================================

// GroupNorm forward: one threadgroup per (batch, group).
// Handles any combination of optional weight/bias and optional mean/rstd output
// in FP32 with two-pass variance.
template <typename T>
kernel void group_norm_fwd(
    device T* out [[buffer(0)]],
    device float* mean_out [[buffer(1)]],
    device float* rstd_out [[buffer(2)]],
    device const T* x [[buffer(3)]],
    device const float* gamma [[buffer(4)]],
    device const float* beta [[buffer(5)]],
    constant GroupNormParams& p [[buffer(6)]],
    uint tgid [[threadgroup_position_in_grid]],
    uint tid [[thread_position_in_threadgroup]],
    uint tptg [[threads_per_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint sgroup [[simdgroup_index_in_threadgroup]]) {
  constexpr uint kReads = 4;
  threadgroup float scratch[simdgroup_size];
  threadgroup float scalar_out[1];

  const ulong base = ulong(tgid) * ulong(p.elements_per_group);
  device const T* x_grp = x + base;
  device T* y_grp = out + base;

  float sum = 0.0f;
  for (uint r = 0; r < p.elements_per_group; r += tptg * kReads) {
    const uint at = r + tid * kReads;
    for (uint i = 0; i < kReads; ++i) {
      if (at + i < p.elements_per_group) {
        sum += static_cast<float>(x_grp[at + i]);
      }
    }
  }
  const float inv_m = 1.0f / static_cast<float>(p.elements_per_group);
  const float mean =
      tg_reduce_sum(sum, lane, sgroup, scratch, scalar_out) * inv_m;

  float m2 = 0.0f;
  for (uint r = 0; r < p.elements_per_group; r += tptg * kReads) {
    const uint at = r + tid * kReads;
    for (uint i = 0; i < kReads; ++i) {
      if (at + i < p.elements_per_group) {
        const float d = static_cast<float>(x_grp[at + i]) - mean;
        m2 = fma(d, d, m2);
      }
    }
  }
  const float var =
      tg_reduce_sum(m2, lane, sgroup, scratch, scalar_out) * inv_m;
  const float rstd = metal::precise::rsqrt(var + p.eps);

  if (sgroup == 0 && lane == 0 && (p.flags & 4u) != 0) {
    mean_out[tgid] = mean;
    rstd_out[tgid] = rstd;
  }

  const bool has_w = (p.flags & 1u) != 0;
  const bool has_b = (p.flags & 2u) != 0;
  const uint channel_base = (tgid % p.num_groups) * p.channels_per_group;
  for (uint r = 0; r < p.elements_per_group; r += tptg * kReads) {
    const uint at = r + tid * kReads;
    for (uint i = 0; i < kReads; ++i) {
      const uint e = at + i;
      if (e < p.elements_per_group) {
        float v = (static_cast<float>(x_grp[e]) - mean) * rstd;
        if (has_w || has_b) {
          const uint c = channel_base + e / p.hxw;
          if (has_w) {
            v *= gamma[c];
          }
          if (has_b) {
            v += beta[c];
          }
        }
        y_grp[e] = static_cast<T>(v);
      }
    }
  }
}

// Per-group moments only (used by group_norm_backward when mean/rstd are not
// supplied).
template <typename T>
kernel void group_norm_moments(
    device float* mean_out [[buffer(0)]],
    device float* rstd_out [[buffer(1)]],
    device const T* x [[buffer(2)]],
    constant GroupNormParams& p [[buffer(3)]],
    uint tgid [[threadgroup_position_in_grid]],
    uint tid [[thread_position_in_threadgroup]],
    uint tptg [[threads_per_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint sgroup [[simdgroup_index_in_threadgroup]]) {
  constexpr uint kReads = 4;
  threadgroup float scratch[simdgroup_size];
  threadgroup float scalar_out[1];

  const ulong base = ulong(tgid) * ulong(p.elements_per_group);
  device const T* x_grp = x + base;

  float sum = 0.0f;
  for (uint r = 0; r < p.elements_per_group; r += tptg * kReads) {
    const uint at = r + tid * kReads;
    for (uint i = 0; i < kReads; ++i) {
      if (at + i < p.elements_per_group) {
        sum += static_cast<float>(x_grp[at + i]);
      }
    }
  }
  const float inv_m = 1.0f / static_cast<float>(p.elements_per_group);
  const float mean =
      tg_reduce_sum(sum, lane, sgroup, scratch, scalar_out) * inv_m;

  float m2 = 0.0f;
  for (uint r = 0; r < p.elements_per_group; r += tptg * kReads) {
    const uint at = r + tid * kReads;
    for (uint i = 0; i < kReads; ++i) {
      if (at + i < p.elements_per_group) {
        const float d = static_cast<float>(x_grp[at + i]) - mean;
        m2 = fma(d, d, m2);
      }
    }
  }
  const float var =
      tg_reduce_sum(m2, lane, sgroup, scratch, scalar_out) * inv_m;
  if (sgroup == 0 && lane == 0) {
    mean_out[tgid] = mean;
    rstd_out[tgid] = metal::precise::rsqrt(var + p.eps);
  }
}

// Per-(n, c) internal sums: ds = sum(dy * x), db = sum(dy) over spatial hxw.
template <typename T>
kernel void group_norm_bwd_channel_sums(
    device float* ds_out [[buffer(0)]],
    device float* db_out [[buffer(1)]],
    device const T* dy [[buffer(2)]],
    device const T* x [[buffer(3)]],
    constant GroupNormParams& p [[buffer(4)]],
    uint nc [[threadgroup_position_in_grid]],
    uint tid [[thread_position_in_threadgroup]],
    uint tptg [[threads_per_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint sgroup [[simdgroup_index_in_threadgroup]]) {
  constexpr uint kReads = 4;
  threadgroup float s0[simdgroup_size];
  threadgroup float s1[simdgroup_size];
  threadgroup float out2[2];

  const ulong base = ulong(nc) * ulong(p.hxw);
  device const T* dy_c = dy + base;
  device const T* x_c = x + base;

  float ds = 0.0f;
  float db = 0.0f;
  for (uint r = 0; r < p.hxw; r += tptg * kReads) {
    const uint at = r + tid * kReads;
    for (uint i = 0; i < kReads; ++i) {
      const uint s = at + i;
      if (s < p.hxw) {
        const float d = static_cast<float>(dy_c[s]);
        ds = fma(d, static_cast<float>(x_c[s]), ds);
        db += d;
      }
    }
  }
  tg_reduce_sum2(ds, db, lane, sgroup, s0, s1, out2);
  if (sgroup == 0 && lane == 0) {
    ds_out[nc] = ds;
    db_out[nc] = db;
  }
}

// GroupNorm backward grad_input: one threadgroup per (n, g) group.
// Reduces ds*gamma and db*gamma across channels_per_group to form fused
// per-group coefficients (c2, c3), then writes dx = c1 * dy + c2 * x + c3.
template <typename T>
kernel void group_norm_bwd_input(
    device T* dx [[buffer(0)]],
    device const T* dy [[buffer(1)]],
    device const T* x [[buffer(2)]],
    device const float* mean [[buffer(3)]],
    device const float* rstd [[buffer(4)]],
    device const float* gamma [[buffer(5)]],
    device const float* ds [[buffer(6)]],
    device const float* db [[buffer(7)]],
    constant GroupNormParams& p [[buffer(8)]],
    uint row [[threadgroup_position_in_grid]],
    uint tid [[thread_position_in_threadgroup]],
    uint tptg [[threads_per_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint sgroup [[simdgroup_index_in_threadgroup]]) {
  constexpr uint kReads = 4;
  threadgroup float s0[simdgroup_size];
  threadgroup float s1[simdgroup_size];
  threadgroup float out2[2];

  const bool has_w = (p.flags & 1u) != 0;
  const uint g = row % p.num_groups;
  const uint c_base = g * p.channels_per_group;
  const ulong ds_base = ulong(row) * ulong(p.channels_per_group);

  float sum1 = 0.0f;
  float sum2 = 0.0f;
  for (uint i = tid; i < p.channels_per_group; i += tptg) {
    const float w = has_w ? gamma[c_base + i] : 1.0f;
    sum1 = fma(ds[ds_base + i], w, sum1);
    sum2 = fma(db[ds_base + i], w, sum2);
  }
  tg_reduce_sum2(sum1, sum2, lane, sgroup, s0, s1, out2);

  const float m = mean[row];
  const float r = rstd[row];
  const float inv_inner = 1.0f / static_cast<float>(p.elements_per_group);
  const float c2 = (sum2 * m - sum1) * r * r * r * inv_inner;
  const float c3 = -c2 * m - sum2 * r * inv_inner;

  const ulong base = ulong(row) * ulong(p.elements_per_group);
  device const T* dy_grp = dy + base;
  device const T* x_grp = x + base;
  device T* dx_grp = dx + base;

  for (uint blk = 0; blk < p.elements_per_group; blk += tptg * kReads) {
    const uint at = blk + tid * kReads;
    for (uint i = 0; i < kReads; ++i) {
      const uint e = at + i;
      if (e < p.elements_per_group) {
        const uint c = c_base + e / p.hxw;
        const float c1 = r * (has_w ? gamma[c] : 1.0f);
        const float v =
            fma(c1, static_cast<float>(dy_grp[e]),
                fma(c2, static_cast<float>(x_grp[e]), c3));
        dx_grp[e] = static_cast<T>(v);
      }
    }
  }
}

// GroupNorm backward grad_weight and grad_bias from per-(n, c) sums.
// One threadgroup per channel, reducing over batch N in FP32.
kernel void group_norm_bwd_wb(
    device float* dgamma [[buffer(0)]],
    device float* dbeta [[buffer(1)]],
    device const float* mean [[buffer(2)]],
    device const float* rstd [[buffer(3)]],
    device const float* ds [[buffer(4)]],
    device const float* db [[buffer(5)]],
    constant GroupNormParams& p [[buffer(6)]],
    uint c [[threadgroup_position_in_grid]],
    uint tid [[thread_position_in_threadgroup]],
    uint tptg [[threads_per_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint sgroup [[simdgroup_index_in_threadgroup]]) {
  threadgroup float s0[simdgroup_size];
  threadgroup float s1[simdgroup_size];
  threadgroup float out2[2];

  const uint g = c / p.channels_per_group;
  float sg = 0.0f;
  float sb = 0.0f;
  for (uint n = tid; n < p.batch; n += tptg) {
    const ulong nc = ulong(n) * ulong(p.channels) + ulong(c);
    const ulong row = ulong(n) * ulong(p.num_groups) + ulong(g);
    const float dsv = ds[nc];
    const float dbv = db[nc];
    sg = fma(dsv - dbv * mean[row], rstd[row], sg);
    sb += dbv;
  }
  tg_reduce_sum2(sg, sb, lane, sgroup, s0, s1, out2);

  if (sgroup == 0 && lane == 0) {
    if ((p.flags & 4u) != 0) {
      dgamma[c] = sg;
    }
    if ((p.flags & 8u) != 0) {
      dbeta[c] = sb;
    }
  }
}

// ============================================================================
// Zero-Sync NLL Loss Forward & Backward (1D/2D & 4D spatial)
// ============================================================================

inline ulong nll_input_offset(uint row, long target_class, uint num_classes,
                              uint spatial) {
  if (spatial == 1u) {
    return ulong(row) * ulong(num_classes) + ulong(target_class);
  }
  const ulong n = ulong(row) / ulong(spatial);
  const ulong pos = ulong(row) - n * ulong(spatial);
  return (n * ulong(num_classes) + ulong(target_class)) * ulong(spatial) + pos;
}

// reduction == 0 (none): writes per-sample loss and total_weight in one launch.
template <typename T>
kernel void nll_loss_fwd_none(
    device T* out [[buffer(0)]],
    device T* total_weight [[buffer(1)]],
    device const T* input [[buffer(2)]],
    device const long* target [[buffer(3)]],
    device const float* weight [[buffer(4)]],
    constant NLLLossParams& p [[buffer(5)]],
    device long* err [[buffer(6)]],
    uint i [[thread_position_in_grid]]) {
  if (i >= p.rows) {
    return;
  }
  const long t = target[i];
  float loss_val = 0.0f;
  float w_val = 0.0f;
  if (t != p.ignore_index) {
    if (t < 0 || t >= static_cast<long>(p.num_classes)) {
      report_bad_target(t, static_cast<long>(p.num_classes), err);
    } else {
      w_val = (p.flags & 1u) ? weight[t] : 1.0f;
      const ulong off = nll_input_offset(i, t, p.num_classes, p.spatial);
      loss_val = -static_cast<float>(input[off]) * w_val;
    }
  }
  out[i] = static_cast<T>(loss_val);
  if (i == 0) {
    total_weight[0] = static_cast<T>((p.flags & 2u) ? w_val : 0.0f);
  }
}

// reduction == 1 (mean) or 2 (sum), single-threadgroup reduction.
template <typename T>
kernel void nll_loss_fwd_reduce_single(
    device T* loss_out [[buffer(0)]],
    device T* total_weight_out [[buffer(1)]],
    device const T* input [[buffer(2)]],
    device const long* target [[buffer(3)]],
    device const float* weight [[buffer(4)]],
    constant NLLLossParams& p [[buffer(5)]],
    device long* err [[buffer(6)]],
    uint tid [[thread_position_in_threadgroup]],
    uint tptg [[threads_per_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint sgroup [[simdgroup_index_in_threadgroup]]) {
  threadgroup float s0[simdgroup_size];
  threadgroup float s1[simdgroup_size];
  threadgroup float out2[2];

  const bool has_w = (p.flags & 1u) != 0;
  float sum_loss = 0.0f;
  float sum_weight = 0.0f;
  for (uint i = tid; i < p.rows; i += tptg) {
    const long t = target[i];
    if (t == p.ignore_index) {
      continue;
    }
    if (t < 0 || t >= static_cast<long>(p.num_classes)) {
      report_bad_target(t, static_cast<long>(p.num_classes), err);
      continue;
    }
    const float w = has_w ? weight[t] : 1.0f;
    const ulong off = nll_input_offset(i, t, p.num_classes, p.spatial);
    sum_loss = fma(-static_cast<float>(input[off]), w, sum_loss);
    sum_weight += w;
  }
  tg_reduce_sum2(sum_loss, sum_weight, lane, sgroup, s0, s1, out2);

  if (sgroup == 0 && lane == 0) {
    total_weight_out[0] = static_cast<T>(sum_weight);
    const float result =
        (p.reduction == 1u) ? (sum_loss / sum_weight) : sum_loss;
    loss_out[0] = static_cast<T>(result);
  }
}

// Two-stage reduction part 1 for large batch / spatial counts.
template <typename T>
kernel void nll_loss_fwd_reduce_part(
    device float* part_loss [[buffer(0)]],
    device float* part_weight [[buffer(1)]],
    device const T* input [[buffer(2)]],
    device const long* target [[buffer(3)]],
    device const float* weight [[buffer(4)]],
    constant NLLLossParams& p [[buffer(5)]],
    device long* err [[buffer(6)]],
    uint tgid [[threadgroup_position_in_grid]],
    uint tid [[thread_position_in_threadgroup]],
    uint tptg [[threads_per_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint sgroup [[simdgroup_index_in_threadgroup]]) {
  threadgroup float s0[simdgroup_size];
  threadgroup float s1[simdgroup_size];
  threadgroup float out2[2];

  const bool has_w = (p.flags & 1u) != 0;
  const uint stride = p.num_groups * tptg;
  float sum_loss = 0.0f;
  float sum_weight = 0.0f;
  for (uint i = tgid * tptg + tid; i < p.rows; i += stride) {
    const long t = target[i];
    if (t == p.ignore_index) {
      continue;
    }
    if (t < 0 || t >= static_cast<long>(p.num_classes)) {
      report_bad_target(t, static_cast<long>(p.num_classes), err);
      continue;
    }
    const float w = has_w ? weight[t] : 1.0f;
    const ulong off = nll_input_offset(i, t, p.num_classes, p.spatial);
    sum_loss = fma(-static_cast<float>(input[off]), w, sum_loss);
    sum_weight += w;
  }
  tg_reduce_sum2(sum_loss, sum_weight, lane, sgroup, s0, s1, out2);

  if (sgroup == 0 && lane == 0) {
    part_loss[tgid] = sum_loss;
    part_weight[tgid] = sum_weight;
  }
}

// Two-stage reduction part 2: folds partial sums into scalar loss & total_weight.
template <typename T>
kernel void nll_loss_fwd_reduce_final(
    device T* loss_out [[buffer(0)]],
    device T* total_weight_out [[buffer(1)]],
    device const float* part_loss [[buffer(2)]],
    device const float* part_weight [[buffer(3)]],
    constant NLLLossParams& p [[buffer(4)]],
    uint tid [[thread_position_in_threadgroup]],
    uint tptg [[threads_per_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint sgroup [[simdgroup_index_in_threadgroup]]) {
  threadgroup float s0[simdgroup_size];
  threadgroup float s1[simdgroup_size];
  threadgroup float out2[2];

  float sum_loss = 0.0f;
  float sum_weight = 0.0f;
  for (uint i = tid; i < p.num_groups; i += tptg) {
    sum_loss += part_loss[i];
    sum_weight += part_weight[i];
  }
  tg_reduce_sum2(sum_loss, sum_weight, lane, sgroup, s0, s1, out2);

  if (sgroup == 0 && lane == 0) {
    total_weight_out[0] = static_cast<T>(sum_weight);
    const float result =
        (p.reduction == 1u) ? (sum_loss / sum_weight) : sum_loss;
    loss_out[0] = static_cast<T>(result);
  }
}

// Computes FP32 total_weight on GPU when nll_loss_backward is invoked with an
// undefined total_weight tensor in mean-reduction mode.
kernel void nll_loss_compute_total_weight(
    device float* total_weight_out [[buffer(0)]],
    device const long* target [[buffer(1)]],
    device const float* weight [[buffer(2)]],
    constant NLLLossParams& p [[buffer(3)]],
    device long* err [[buffer(4)]],
    uint tid [[thread_position_in_threadgroup]],
    uint tptg [[threads_per_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint sgroup [[simdgroup_index_in_threadgroup]]) {
  threadgroup float scratch[simdgroup_size];
  threadgroup float scalar_out[1];

  const bool has_w = (p.flags & 1u) != 0;
  float sum_w = 0.0f;
  for (uint i = tid; i < p.rows; i += tptg) {
    const long t = target[i];
    if (t == p.ignore_index) {
      continue;
    }
    if (t < 0 || t >= static_cast<long>(p.num_classes)) {
      report_bad_target(t, static_cast<long>(p.num_classes), err);
      continue;
    }
    sum_w += has_w ? weight[t] : 1.0f;
  }
  const float total = tg_reduce_sum(sum_w, lane, sgroup, scratch, scalar_out);
  if (sgroup == 0 && lane == 0) {
    total_weight_out[0] = total;
  }
}

// NLL Loss backward (1D/2D and 4D spatial): zero host sync, reads total_weight
// directly from device FP32 buffer.
template <typename T>
kernel void nll_loss_bwd(
    device T* grad_input [[buffer(0)]],
    device const T* grad_output [[buffer(1)]],
    device const long* target [[buffer(2)]],
    device const float* weight [[buffer(3)]],
    device const float* total_weight [[buffer(4)]],
    constant NLLLossParams& p [[buffer(5)]],
    device long* err [[buffer(6)]],
    uint i [[thread_position_in_grid]]) {
  if (i >= p.rows) {
    return;
  }
  const long t = target[i];
  if (t == p.ignore_index) {
    return;
  }
  if (t < 0 || t >= static_cast<long>(p.num_classes)) {
    report_bad_target(t, static_cast<long>(p.num_classes), err);
    return;
  }
  const float w = (p.flags & 1u) ? weight[t] : 1.0f;
  float g = (p.reduction == 0u) ? static_cast<float>(grad_output[i])
                                : static_cast<float>(grad_output[0]);
  if (p.reduction == 1u) {
    const float tw = total_weight[0];
    if (tw > 0.0f) {
      g /= tw;
    }
  }
  const ulong off = nll_input_offset(i, t, p.num_classes, p.spatial);
  grad_input[off] = static_cast<T>(-w * g);
}

// ============================================================================
// Fused Online-Softmax Cross-Entropy Forward & Backward
// ============================================================================

// Single-barrier simd_max + fast::exp2 + simd_sum online softmax reduction.
// Final reduced (local_max, local_sum) is valid on (sgroup == 0 && lane == 0).
inline void fused_ce_tg_reduce(
    thread float& local_max, thread float& local_sum,
    uint lane, uint sgroup, uint num_sg,
    threadgroup float* s_max, threadgroup float* s_sum) {
  if (local_sum != local_sum) {
    local_max = NAN;
  }
  {
    const float prev_m = local_max;
    const float sg_m = simd_max(local_max);
    if (local_max != local_max) {
      local_sum = NAN;
    } else if (sg_m != prev_m) {
      local_sum *= fast::exp2((prev_m - sg_m) * kNormLog2E);
    }
    local_sum = simd_sum(local_sum);
    local_max = (local_sum != local_sum) ? NAN : sg_m;
  }
  if (num_sg > 1u) {
    if (lane == 0u) {
      s_max[sgroup] = local_max;
      s_sum[sgroup] = local_sum;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sgroup == 0u) {
      float m = (lane < num_sg) ? s_max[lane] : -INFINITY;
      float s = (lane < num_sg) ? s_sum[lane] : 0.0f;
      const float g_m = simd_max(m);
      if (m != m) {
        s = NAN;
      } else if (g_m != m) {
        s *= fast::exp2((m - g_m) * kNormLog2E);
      }
      local_sum = simd_sum(s);
      local_max = (local_sum != local_sum) ? NAN : g_m;
    }
  }
}

// Primary template handles 16-bit float types (half, bfloat) via 128-bit uint4.
// Float32 is specialized below via 128-bit float4.
template <typename T>
struct FusedCEVecOps {
  static inline void fwd_slice(
      device const T* row_logits, uint elem_start, uint elem_end,
      uint tid, uint tptg, thread float& local_max, thread float& local_sum) {
    device const uint4* row8 =
        reinterpret_cast<device const uint4*>(row_logits);
    const uint v_start = elem_start >> 3u;
    const uint v_end = elem_end >> 3u;

    local_max = -INFINITY;
    float4 sum4 = float4(0.0f);
    float neg_m_l2e = 0.0f;

    uint base = v_start;
    const uint step2 = tptg * 2u;
    for (; base + step2 <= v_end; base += step2) {
      const uint v0 = base + tid;
      const uint4 r0 = row8[v0];
      const uint4 r1 = row8[v0 + tptg];
      float4 a0, b0, a1, b1;
      unpack8_f32<T>(r0, a0, b0);
      unpack8_f32<T>(r1, a1, b1);
      const float4 m01 = max(max(a0, b0), max(a1, b1));
      const float cmax = max(max(m01.x, m01.y), max(m01.z, m01.w));
      if (cmax > local_max) {
        const float new_neg = -cmax * kNormLog2E;
        const float rescale =
            (local_max == -INFINITY)
                ? 0.0f
                : fast::exp2(fma(local_max, kNormLog2E, new_neg));
        sum4 *= rescale;
        local_max = cmax;
        neg_m_l2e = new_neg;
      }
      sum4 += fast::exp2(fma(a0, kNormLog2E, neg_m_l2e)) +
              fast::exp2(fma(b0, kNormLog2E, neg_m_l2e)) +
              fast::exp2(fma(a1, kNormLog2E, neg_m_l2e)) +
              fast::exp2(fma(b1, kNormLog2E, neg_m_l2e));
    }
    for (; base + tid < v_end; base += tptg) {
      float4 a0, b0;
      unpack8_f32<T>(row8[base + tid], a0, b0);
      const float4 m0 = max(a0, b0);
      const float cmax = max(max(m0.x, m0.y), max(m0.z, m0.w));
      if (cmax > local_max) {
        const float new_neg = -cmax * kNormLog2E;
        const float rescale =
            (local_max == -INFINITY)
                ? 0.0f
                : fast::exp2(fma(local_max, kNormLog2E, new_neg));
        sum4 *= rescale;
        local_max = cmax;
        neg_m_l2e = new_neg;
      }
      sum4 += fast::exp2(fma(a0, kNormLog2E, neg_m_l2e)) +
              fast::exp2(fma(b0, kNormLog2E, neg_m_l2e));
    }
    local_sum = (sum4.x + sum4.y) + (sum4.z + sum4.w);
  }

  static inline void bwd_out(
      device T* row_dst, device const T* row_src, uint vocab,
      long tgt, long ignore_index, float neg_peak_l2e, float scale,
      float inv_sum_scale, float shift, bool folded, uint tid, uint tptg) {
    device uint4* dst8 = reinterpret_cast<device uint4*>(row_dst);
    const uint num_vec8 = vocab >> 3u;

    if (tgt == ignore_index) {
      for (uint v = tid; v < num_vec8; v += tptg) {
        dst8[v] = uint4(0u);
      }
      return;
    }

    device const uint4* src8 = reinterpret_cast<device const uint4*>(row_src);

    uint base = 0u;
    const uint step2 = tptg * 2u;
    if (folded) {
      for (; base + step2 <= num_vec8; base += step2) {
        const uint v0 = base + tid;
        const uint4 r0 = src8[v0];
        const uint4 r1 = src8[v0 + tptg];
        float4 a0, b0;
        unpack8_f32<T>(r0, a0, b0);
        dst8[v0] = pack8_f32<T>(
            fast::exp2(fma(a0, kNormLog2E, shift)),
            fast::exp2(fma(b0, kNormLog2E, shift)));
        float4 a1, b1;
        unpack8_f32<T>(r1, a1, b1);
        dst8[v0 + tptg] = pack8_f32<T>(
            fast::exp2(fma(a1, kNormLog2E, shift)),
            fast::exp2(fma(b1, kNormLog2E, shift)));
      }
      for (; base + tid < num_vec8; base += tptg) {
        const uint v0 = base + tid;
        float4 a0, b0;
        unpack8_f32<T>(src8[v0], a0, b0);
        dst8[v0] = pack8_f32<T>(
            fast::exp2(fma(a0, kNormLog2E, shift)),
            fast::exp2(fma(b0, kNormLog2E, shift)));
      }
    } else {
      for (uint v = tid; v < num_vec8; v += tptg) {
        float4 a0, b0;
        unpack8_f32<T>(src8[v], a0, b0);
        dst8[v] = pack8_f32<T>(
            fast::exp2(fma(a0, kNormLog2E, neg_peak_l2e)) * inv_sum_scale,
            fast::exp2(fma(b0, kNormLog2E, neg_peak_l2e)) * inv_sum_scale);
      }
    }

    if (tgt >= 0L && tgt < static_cast<long>(vocab)) {
      const uint tgt_u = static_cast<uint>(tgt);
      const uint tgt_vec = tgt_u >> 3u;
      if (tid == (tgt_vec % tptg)) {
        const float x_t = static_cast<float>(row_src[tgt_u]);
        const float p_s =
            folded ? fast::exp2(fma(x_t, kNormLog2E, shift))
                   : (fast::exp2(fma(x_t, kNormLog2E, neg_peak_l2e)) *
                      inv_sum_scale);
        row_dst[tgt_u] = static_cast<T>(p_s - scale);
      }
    }
  }
};

// Coalesced 128-bit float4 online softmax & branchless backward for FP32.
template <>
struct FusedCEVecOps<float> {
  static inline void fwd_slice(
      device const float* row_logits, uint elem_start, uint elem_end,
      uint tid, uint tptg, thread float& local_max, thread float& local_sum) {
    device const float4* row4 =
        reinterpret_cast<device const float4*>(row_logits);
    const uint v_start = elem_start >> 2u;
    const uint v_end = elem_end >> 2u;

    local_max = -INFINITY;
    float acc_sum = 0.0f;

    uint base = v_start;
    const uint step2 = tptg * 2u;
    for (; base + step2 <= v_end; base += step2) {
      const uint v0 = base + tid;
      const float4 a0 = row4[v0];
      const float4 a1 = row4[v0 + tptg];
      const float4 m01 = max(a0, a1);
      const float cmax = max(max(m01.x, m01.y), max(m01.z, m01.w));
      const float new_max = max(local_max, cmax);
      const float rescale =
          (local_max == -INFINITY)
              ? 0.0f
              : fast::exp2((local_max - new_max) * kNormLog2E);
      acc_sum *= rescale;
      local_max = new_max;
      const float neg_m_l2e =
          (new_max > -INFINITY) ? (-new_max * kNormLog2E) : 0.0f;
      const float4 e0 = fast::exp2(fma(a0, kNormLog2E, neg_m_l2e));
      acc_sum += (e0.x + e0.y) + (e0.z + e0.w);
      const float4 e1 = fast::exp2(fma(a1, kNormLog2E, neg_m_l2e));
      acc_sum += (e1.x + e1.y) + (e1.z + e1.w);
    }
    for (; base + tid < v_end; base += tptg) {
      const float4 a0 = row4[base + tid];
      const float cmax = max(max(a0.x, a0.y), max(a0.z, a0.w));
      const float new_max = max(local_max, cmax);
      const float rescale =
          (local_max == -INFINITY)
              ? 0.0f
              : fast::exp2((local_max - new_max) * kNormLog2E);
      acc_sum *= rescale;
      local_max = new_max;
      const float neg_m_l2e =
          (new_max > -INFINITY) ? (-new_max * kNormLog2E) : 0.0f;
      const float4 e0 = fast::exp2(fma(a0, kNormLog2E, neg_m_l2e));
      acc_sum += (e0.x + e0.y) + (e0.z + e0.w);
    }
    local_sum = acc_sum;
  }

  static inline void bwd_out(
      device float* row_dst, device const float* row_src, uint vocab,
      long tgt, long ignore_index, float neg_peak_l2e, float scale,
      float inv_sum_scale, float shift, bool folded, uint tid, uint tptg) {
    device float4* dst4 = reinterpret_cast<device float4*>(row_dst);
    const uint num_vec4 = vocab >> 2u;

    if (tgt == ignore_index) {
      for (uint v = tid; v < num_vec4; v += tptg) {
        dst4[v] = float4(0.0f);
      }
      return;
    }

    device const float4* src4 = reinterpret_cast<device const float4*>(row_src);

    uint base = 0u;
    const uint step4 = tptg * 4u;
    if (folded) {
      for (; base + step4 <= num_vec4; base += step4) {
        const uint v0 = base + tid;
        const float4 a0 = src4[v0];
        const float4 a1 = src4[v0 + tptg];
        const float4 a2 = src4[v0 + tptg * 2u];
        const float4 a3 = src4[v0 + tptg * 3u];
        dst4[v0] = fast::exp2(fma(a0, kNormLog2E, shift));
        dst4[v0 + tptg] = fast::exp2(fma(a1, kNormLog2E, shift));
        dst4[v0 + tptg * 2u] = fast::exp2(fma(a2, kNormLog2E, shift));
        dst4[v0 + tptg * 3u] = fast::exp2(fma(a3, kNormLog2E, shift));
      }
      for (; base + tid < num_vec4; base += tptg) {
        const uint v0 = base + tid;
        dst4[v0] = fast::exp2(fma(src4[v0], kNormLog2E, shift));
      }
    } else {
      for (uint v = tid; v < num_vec4; v += tptg) {
        dst4[v] =
            fast::exp2(fma(src4[v], kNormLog2E, neg_peak_l2e)) * inv_sum_scale;
      }
    }

    if (tgt >= 0L && tgt < static_cast<long>(vocab)) {
      const uint tgt_u = static_cast<uint>(tgt);
      const uint tgt_vec = tgt_u >> 2u;
      if (tid == (tgt_vec % tptg)) {
        const float x_t = row_src[tgt_u];
        const float p_s =
            folded ? fast::exp2(fma(x_t, kNormLog2E, shift))
                   : (fast::exp2(fma(x_t, kNormLog2E, neg_peak_l2e)) *
                      inv_sum_scale);
        row_dst[tgt_u] = p_s - scale;
      }
    }
  }
};

// Fast vectorized 128-bit coalesced single-pass online softmax per row.
// Requires vocab % 8 == 0 and 16-byte aligned logits.
template <typename T>
kernel void fused_ce_fwd_vec8(
    device float* tok_loss [[buffer(0)]],
    device float* maxes [[buffer(1)]],
    device float* sums [[buffer(2)]],
    device const T* logits [[buffer(3)]],
    device const long* target [[buffer(4)]],
    constant FusedCEParams& p [[buffer(5)]],
    uint r [[threadgroup_position_in_grid]],
    uint tid [[thread_position_in_threadgroup]],
    uint tptg [[threads_per_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint sgroup [[simdgroup_index_in_threadgroup]]) {
  threadgroup float s_max[simdgroup_size];
  threadgroup float s_sum[simdgroup_size];

  const long tgt = target[r];
  if (tgt == p.ignore_index) {
    if (sgroup == 0u && lane == 0u) {
      if ((p.scalar_grad & 2u) != 0u) {
        maxes[r] = 0.0f;
      } else if ((p.scalar_grad & 1u) == 0u) {
        maxes[r] = 0.0f;
        sums[r] = 1.0f;
      }
      tok_loss[r] = 0.0f;
    }
    return;
  }

  device const T* row_logits = logits + ulong(r) * ulong(p.vocab);
  float local_max, local_sum;
  FusedCEVecOps<T>::fwd_slice(row_logits, 0u, p.vocab, tid, tptg,
                              local_max, local_sum);
  fused_ce_tg_reduce(local_max, local_sum, lane, sgroup, tptg >> 5u,
                     s_max, s_sum);

  if (sgroup == 0u && lane == 0u) {
    const long safe_t = max(0L, min(static_cast<long>(p.vocab) - 1L, tgt));
    const float t_val = static_cast<float>(row_logits[safe_t]);
    const float log_sum = metal::precise::log(local_sum);
    if ((p.scalar_grad & 2u) != 0u) {
      maxes[r] = -(local_max + log_sum) * kNormLog2E;
    } else if ((p.scalar_grad & 1u) == 0u) {
      maxes[r] = local_max;
      sums[r] = local_sum;
    }
    tok_loss[r] = log_sum + (local_max - t_val);
  }
}

// Split-vocab stage 1 for small-batch large-vocab rows (R < 64, V >= 16384):
// Grid: (num_splits, R, 1). Each threadgroup reduces one vocab slice using
// 128-bit coalesced loads and writes partial (max, sum) in FP32.
template <typename T>
kernel void fused_ce_fwd_split_vec8(
    device float* part_max [[buffer(0)]],
    device float* part_sum [[buffer(1)]],
    device const T* logits [[buffer(2)]],
    device const long* target [[buffer(3)]],
    constant FusedCEParams& p [[buffer(4)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint2 tid2 [[thread_position_in_threadgroup]],
    uint2 tptg2 [[threads_per_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint sgroup [[simdgroup_index_in_threadgroup]]) {
  threadgroup float s_max[simdgroup_size];
  threadgroup float s_sum[simdgroup_size];

  const uint tid = tid2.x;
  const uint tptg = tptg2.x;
  const uint s_idx = tgid.x;
  const uint r = tgid.y;
  const ulong out_idx = ulong(r) * ulong(p.num_splits) + ulong(s_idx);

  if (target[r] == p.ignore_index) {
    if (sgroup == 0u && lane == 0u) {
      part_max[out_idx] = -INFINITY;
      part_sum[out_idx] = 0.0f;
    }
    return;
  }

  device const T* row_logits = logits + ulong(r) * ulong(p.vocab);
  const uint total_vec8 = p.vocab >> 3u;
  const uint vecs_per_split = (total_vec8 + p.num_splits - 1u) / p.num_splits;
  const uint elem_start = (s_idx * vecs_per_split) << 3u;
  const uint elem_end = min(elem_start + (vecs_per_split << 3u), p.vocab);

  float local_max, local_sum;
  FusedCEVecOps<T>::fwd_slice(row_logits, elem_start, elem_end, tid, tptg,
                              local_max, local_sum);
  fused_ce_tg_reduce(local_max, local_sum, lane, sgroup, tptg >> 5u,
                     s_max, s_sum);

  if (sgroup == 0u && lane == 0u) {
    part_max[out_idx] = local_max;
    part_sum[out_idx] = local_sum;
  }
}

// Split-vocab stage 2: one simdgroup (32 threads) per row folds num_splits
// partial (max, sum) pairs and writes tok_loss, maxes, sums.
template <typename T>
kernel void fused_ce_fwd_split_combine(
    device float* tok_loss [[buffer(0)]],
    device float* maxes [[buffer(1)]],
    device float* sums [[buffer(2)]],
    device const float* part_max [[buffer(3)]],
    device const float* part_sum [[buffer(4)]],
    device const T* logits [[buffer(5)]],
    device const long* target [[buffer(6)]],
    constant FusedCEParams& p [[buffer(7)]],
    uint r [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]]) {
  const long tgt = target[r];
  if (tgt == p.ignore_index) {
    if (lane == 0u) {
      if ((p.scalar_grad & 2u) != 0u) {
        maxes[r] = 0.0f;
      } else if ((p.scalar_grad & 1u) == 0u) {
        maxes[r] = 0.0f;
        sums[r] = 1.0f;
      }
      tok_loss[r] = 0.0f;
    }
    return;
  }

  const ulong base = ulong(r) * ulong(p.num_splits);
  float m = -INFINITY;
  float s = 0.0f;
  for (uint i = lane; i < p.num_splits; i += simdgroup_size) {
    online_softmax_combine(m, s, part_max[base + i], part_sum[base + i]);
  }
  for (uint offset = simdgroup_size / 2u; offset > 0u; offset >>= 1u) {
    const float om = simd_shuffle_down(m, offset);
    const float os = simd_shuffle_down(s, offset);
    online_softmax_combine(m, s, om, os);
  }
  if (lane == 0u) {
    const long safe_t = max(0L, min(static_cast<long>(p.vocab) - 1L, tgt));
    const float t_val =
        static_cast<float>(logits[ulong(r) * ulong(p.vocab) + ulong(safe_t)]);
    const float log_s = metal::precise::log(s);
    if ((p.scalar_grad & 2u) != 0u) {
      maxes[r] = -(m + log_s) * kNormLog2E;
    } else if ((p.scalar_grad & 1u) == 0u) {
      maxes[r] = m;
      sums[r] = s;
    }
    tok_loss[r] = log_s + (m - t_val);
  }
}

// General single-pass online softmax per row for unaligned/arbitrary vocab:
// computes (tok_loss, maxes, sums) in FP32 without materializing [R, V] probs.
template <typename T>
kernel void fused_ce_fwd(
    device float* tok_loss [[buffer(0)]],
    device float* maxes [[buffer(1)]],
    device float* sums [[buffer(2)]],
    device const T* logits [[buffer(3)]],
    device const long* target [[buffer(4)]],
    constant FusedCEParams& p [[buffer(5)]],
    uint r [[threadgroup_position_in_grid]],
    uint tid [[thread_position_in_threadgroup]],
    uint tptg [[threads_per_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint sgroup [[simdgroup_index_in_threadgroup]]) {
  threadgroup float s_max[simdgroup_size];
  threadgroup float s_sum[simdgroup_size];

  const long tgt = target[r];
  if (tgt == p.ignore_index) {
    if (sgroup == 0u && lane == 0u) {
      if ((p.scalar_grad & 2u) != 0u) {
        maxes[r] = 0.0f;
      } else if ((p.scalar_grad & 1u) == 0u) {
        maxes[r] = 0.0f;
        sums[r] = 1.0f;
      }
      tok_loss[r] = 0.0f;
    }
    return;
  }

  device const T* row_logits = logits + ulong(r) * ulong(p.vocab);

  float local_max = -INFINITY;
  float local_sum = 0.0f;
  for (uint idx = tid; idx < p.vocab; idx += tptg) {
    const float x = static_cast<float>(row_logits[idx]);
    const float new_m = max(local_max, x);
    if (metal::isfinite(new_m)) {
      if (new_m > local_max) {
        if (local_sum != 0.0f) {
          local_sum *= metal::exp2((local_max - new_m) * kNormLog2E);
        }
        local_max = new_m;
      }
      local_sum += metal::exp2((x - local_max) * kNormLog2E);
    } else {
      online_softmax_update(local_max, local_sum, x);
    }
  }
  if (local_sum != local_sum) {
    local_max = NAN;
  }

  for (uint offset = simdgroup_size / 2u; offset > 0u; offset >>= 1u) {
    const float om = simd_shuffle_down(local_max, offset);
    const float os = simd_shuffle_down(local_sum, offset);
    online_softmax_combine(local_max, local_sum, om, os);
  }

  const uint num_sg = tptg >> 5u;
  if (num_sg > 1u) {
    if (lane == 0u) {
      s_max[sgroup] = local_max;
      s_sum[sgroup] = local_sum;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sgroup == 0u) {
      local_max = (lane < num_sg) ? s_max[lane] : -INFINITY;
      local_sum = (lane < num_sg) ? s_sum[lane] : 0.0f;
      for (uint offset = simdgroup_size / 2u; offset > 0u; offset >>= 1u) {
        const float om = simd_shuffle_down(local_max, offset);
        const float os = simd_shuffle_down(local_sum, offset);
        online_softmax_combine(local_max, local_sum, om, os);
      }
    }
  }

  if (sgroup == 0u && lane == 0u) {
    const long safe_t =
        max(0L, min(static_cast<long>(p.vocab) - 1L, tgt));
    const float t_val = static_cast<float>(row_logits[safe_t]);
    const float log_sum = metal::precise::log(local_sum);
    if ((p.scalar_grad & 2u) != 0u) {
      maxes[r] = -(local_max + log_sum) * kNormLog2E;
    } else if ((p.scalar_grad & 1u) == 0u) {
      maxes[r] = local_max;
      sums[r] = local_sum;
    }
    tok_loss[r] = log_sum + (local_max - t_val);
  }
}

// Vectorized 128-bit in-place backward when vocab % 8 == 0 and 16-byte aligned.
template <typename T>
kernel void fused_ce_bwd_inplace_vec8(
    device T* logits [[buffer(0)]],
    device const long* target [[buffer(1)]],
    device const float* maxes [[buffer(2)]],
    device const float* sums [[buffer(3)]],
    device const float* grad_out [[buffer(4)]],
    constant FusedCEParams& p [[buffer(5)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint2 tid [[thread_position_in_threadgroup]],
    uint2 tptg [[threads_per_threadgroup]]) {
  const uint r = tgid.y;
  const uint num_vec8 = p.vocab >> 3u;
  const uint vec_idx = tgid.x * tptg.x + tid.x;
  if (r >= p.rows || vec_idx >= num_vec8) {
    return;
  }
  const long tgt = target[r];
  const uint col_base = vec_idx << 3u;
  device T* ptr = logits + ulong(r) * ulong(p.vocab) + ulong(col_base);

  if (tgt == p.ignore_index) {
    store8_f32<T>(ptr, float4(0.0f), float4(0.0f));
    return;
  }

  const float neg_peak_l2e = -maxes[r] * kNormLog2E;
  const float scale = p.scalar_grad ? grad_out[0] : grad_out[r];
  const float inv_sum_scale = scale / sums[r];
  float4 a, b;
  load8_f32<T>(ptr, a, b);
  float4 da = fast::exp2(fma(a, kNormLog2E, neg_peak_l2e)) * inv_sum_scale;
  float4 db = fast::exp2(fma(b, kNormLog2E, neg_peak_l2e)) * inv_sum_scale;

  if (tgt >= static_cast<long>(col_base) &&
      tgt < static_cast<long>(col_base + 8u)) {
    const uint off = static_cast<uint>(tgt - static_cast<long>(col_base));
    if (off < 4u) {
      da[off] -= scale;
    } else {
      db[off - 4u] -= scale;
    }
  }
  store8_f32<T>(ptr, da, db);
}

// Single-threadgroup loss & valid-token-count reducer for fused CE mean/sum.
struct FusedCEReduceParams {
  uint32_t rows;
  uint32_t is_mean;
  int64_t ignore_index;
};

[[kernel, max_total_threads_per_threadgroup(256)]]
void fused_ce_reduce_loss(
    device float* loss_out [[buffer(0)]],
    device float* inv_valid_out [[buffer(1)]],
    device const float* tok_loss [[buffer(2)]],
    device const long* target [[buffer(3)]],
    constant FusedCEReduceParams& p [[buffer(4)]],
    uint tid [[thread_position_in_threadgroup]],
    uint tptg [[threads_per_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint sgroup [[simdgroup_index_in_threadgroup]]) {
  float local_loss = 0.0f;
  uint local_cnt = 0u;
  if ((p.rows & 3u) == 0u) {
    const uint num_vec4 = p.rows >> 2u;
    device const float4* loss4 = reinterpret_cast<device const float4*>(tok_loss);
    device const long2* tgt2 = reinterpret_cast<device const long2*>(target);
    float4 s4 = float4(0.0f);
    for (uint v = tid; v < num_vec4; v += tptg) {
      s4 += loss4[v];
      const long2 t0 = tgt2[v << 1u];
      const long2 t1 = tgt2[(v << 1u) + 1u];
      local_cnt += uint(t0.x != p.ignore_index) + uint(t0.y != p.ignore_index) +
                   uint(t1.x != p.ignore_index) + uint(t1.y != p.ignore_index);
    }
    local_loss = (s4.x + s4.y) + (s4.z + s4.w);
  } else {
    for (uint i = tid; i < p.rows; i += tptg) {
      local_loss += tok_loss[i];
      local_cnt += uint(target[i] != p.ignore_index);
    }
  }
  local_loss = simd_sum(local_loss);
  local_cnt = simd_sum(local_cnt);

  threadgroup float s_loss[8];
  threadgroup uint s_cnt[8];
  const uint num_sg = tptg >> 5u;
  if (lane == 0u) {
    s_loss[sgroup] = local_loss;
    s_cnt[sgroup] = local_cnt;
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);

  if (sgroup == 0u) {
    const float v_l = (lane < num_sg) ? s_loss[lane] : 0.0f;
    const uint v_c = (lane < num_sg) ? s_cnt[lane] : 0u;
    const float total_loss = simd_sum(v_l);
    const uint total_cnt = simd_sum(v_c);
    if (lane == 0u) {
      const float inv_v = ((p.is_mean & 1u) != 0u)
                              ? (1.0f / static_cast<float>(max(1u, total_cnt)))
                              : 1.0f;
      loss_out[0] = total_loss * inv_v;
      if ((p.is_mean & 2u) == 0u) {
        inv_valid_out[0] = inv_v;
        if ((p.is_mean & 4u) != 0u) {
          inv_valid_out[1] = metal::precise::log2(inv_v);
        }
      }
    }
  }
}

// Vectorized 128-bit out-of-place backward (1 threadgroup per row):
// pure branchless streaming loop with coalesced float4 (FP32) / uint4 (FP16/BF16)
// transactions and single-thread post-loop exact target update.
template <typename T>
kernel void fused_ce_bwd_out_vec8(
    device T* dlogits [[buffer(0)]],
    device const T* logits [[buffer(1)]],
    device const long* target [[buffer(2)]],
    device const float* maxes [[buffer(3)]],
    device const float* sums [[buffer(4)]],
    device const float* grad_out [[buffer(5)]],
    device const float* inv_valid [[buffer(6)]],
    constant FusedCEParams& p [[buffer(7)]],
    uint r [[threadgroup_position_in_grid]],
    uint tid [[thread_position_in_threadgroup]],
    uint tptg [[threads_per_threadgroup]]) {
  if (r >= p.rows) {
    return;
  }
  const ulong row_off = ulong(r) * ulong(p.vocab);
  const long tgt = target[r];
  const float scale =
      ((p.scalar_grad & 2u) != 0u)
          ? inv_valid[0]
          : (((p.scalar_grad & 1u) != 0u) ? (grad_out[0] * inv_valid[0])
                                          : grad_out[r]);
  const bool lse_mode = (p.scalar_grad & 4u) != 0u;
  const float neg_peak_l2e =
      lse_mode ? maxes[r] : (-maxes[r] * kNormLog2E);
  const float inv_sum_scale = lse_mode ? scale : (scale / sums[r]);
  float shift;
  bool folded;
  if ((p.scalar_grad & 6u) == 6u) {
    shift = neg_peak_l2e + inv_valid[1];
    folded = metal::isfinite(shift);
  } else {
    shift = (inv_sum_scale > 0.0f)
                ? (neg_peak_l2e + metal::log2(inv_sum_scale))
                : -INFINITY;
    folded = (inv_sum_scale > 0.0f) && metal::isfinite(shift);
  }
  FusedCEVecOps<T>::bwd_out(dlogits + row_off, logits + row_off, p.vocab, tgt,
                            p.ignore_index, neg_peak_l2e, scale, inv_sum_scale,
                            shift, folded, tid, tptg);
}

// General out-of-place backward for arbitrary/unaligned vocab sizes
// (1 threadgroup per row, fused scalar inv_valid scaling).
template <typename T>
kernel void fused_ce_bwd_out(
    device T* dlogits [[buffer(0)]],
    device const T* logits [[buffer(1)]],
    device const long* target [[buffer(2)]],
    device const float* maxes [[buffer(3)]],
    device const float* sums [[buffer(4)]],
    device const float* grad_out [[buffer(5)]],
    device const float* inv_valid [[buffer(6)]],
    constant FusedCEParams& p [[buffer(7)]],
    uint r [[threadgroup_position_in_grid]],
    uint tid [[thread_position_in_threadgroup]],
    uint tptg [[threads_per_threadgroup]]) {
  if (r >= p.rows) {
    return;
  }
  const long tgt = target[r];
  const ulong row_off = ulong(r) * ulong(p.vocab);
  device T* row_dst = dlogits + row_off;

  if (tgt == p.ignore_index) {
    for (uint v = tid; v < p.vocab; v += tptg) {
      row_dst[v] = static_cast<T>(0.0f);
    }
    return;
  }

  device const T* row_src = logits + row_off;
  const float scale =
      ((p.scalar_grad & 2u) != 0u)
          ? inv_valid[0]
          : (((p.scalar_grad & 1u) != 0u) ? (grad_out[0] * inv_valid[0])
                                          : grad_out[r]);
  const bool lse_mode = (p.scalar_grad & 4u) != 0u;
  const float neg_peak_l2e =
      lse_mode ? maxes[r] : (-maxes[r] * kNormLog2E);
  const float inv_sum_scale = lse_mode ? scale : (scale / sums[r]);
  for (uint v = tid; v < p.vocab; v += tptg) {
    const float x = static_cast<float>(row_src[v]);
    float d = fast::exp2(fma(x, kNormLog2E, neg_peak_l2e)) * inv_sum_scale;
    if (static_cast<long>(v) == tgt) {
      d -= scale;
    }
    row_dst[v] = static_cast<T>(d);
  }
}

// In-place backward: overwrites logits[r, v] with
//   (exp(logits[r, v] - maxes[r]) / sums[r] - 1_{v == target[r]}) * grad_out[r]
// or 0 when target[r] == ignore_index.
template <typename T>
kernel void fused_ce_bwd_inplace(
    device T* logits [[buffer(0)]],
    device const long* target [[buffer(1)]],
    device const float* maxes [[buffer(2)]],
    device const float* sums [[buffer(3)]],
    device const float* grad_out [[buffer(4)]],
    constant FusedCEParams& p [[buffer(5)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint2 tid [[thread_position_in_threadgroup]],
    uint2 tptg [[threads_per_threadgroup]]) {
  constexpr uint kReads = 4;
  const uint r = tgid.y;
  if (r >= p.rows) {
    return;
  }
  const long tgt = target[r];
  const uint col_base = (tgid.x * tptg.x + tid.x) * kReads;
  device T* row_logits = logits + ulong(r) * ulong(p.vocab);

  if (tgt == p.ignore_index) {
    for (uint i = 0; i < kReads; ++i) {
      const uint v = col_base + i;
      if (v < p.vocab) {
        row_logits[v] = static_cast<T>(0.0f);
      }
    }
    return;
  }

  const float peak = maxes[r];
  const float scale = p.scalar_grad ? grad_out[0] : grad_out[r];
  const float inv_sum_scale = scale / sums[r];
  for (uint i = 0; i < kReads; ++i) {
    const uint v = col_base + i;
    if (v < p.vocab) {
      const float x = static_cast<float>(row_logits[v]);
      float d = metal::exp2((x - peak) * kNormLog2E) * inv_sum_scale;
      if (static_cast<long>(v) == tgt) {
        d -= scale;
      }
      row_logits[v] = static_cast<T>(d);
    }
  }
}

// ============================================================================
// Explicit Template Instantiations (float, half, bfloat)
// ============================================================================

#define REGISTER_NORM_AND_LOSS_DTYPE(DTYPE)                                    \
  template [[host_name("layer_norm_fwd_simd_" #DTYPE)]] kernel void            \
  layer_norm_fwd_simd<DTYPE>(                                                  \
      device DTYPE* out [[buffer(0)]],                                         \
      device float* mean_out [[buffer(1)]],                                    \
      device float* rstd_out [[buffer(2)]],                                    \
      device const DTYPE* x [[buffer(3)]],                                     \
      device const DTYPE* weight [[buffer(4)]],                                \
      device const DTYPE* bias [[buffer(5)]],                                  \
      constant LayerNormParams& p [[buffer(6)]],                               \
      uint tgid [[threadgroup_position_in_grid]],                              \
      uint tptg [[threads_per_threadgroup]],                                   \
      uint lane [[thread_index_in_simdgroup]],                                 \
      uint sgroup [[simdgroup_index_in_threadgroup]]);                         \
  template [[host_name("layer_norm_fwd_vec16_" #DTYPE)]] kernel void           \
  layer_norm_fwd_vec16<DTYPE>(                                                 \
      device DTYPE* out [[buffer(0)]],                                         \
      device float* mean_out [[buffer(1)]],                                    \
      device float* rstd_out [[buffer(2)]],                                    \
      device const DTYPE* x [[buffer(3)]],                                     \
      device const DTYPE* weight [[buffer(4)]],                                \
      device const DTYPE* bias [[buffer(5)]],                                  \
      constant LayerNormParams& p [[buffer(6)]],                               \
      uint tgid [[threadgroup_position_in_grid]],                              \
      uint tid [[thread_position_in_threadgroup]],                             \
      uint tptg [[threads_per_threadgroup]],                                   \
      uint lane [[thread_index_in_simdgroup]],                                 \
      uint sgroup [[simdgroup_index_in_threadgroup]]);                         \
  template [[host_name("layer_norm_fwd_fast_" #DTYPE)]] kernel void            \
  layer_norm_fwd_fast<DTYPE>(                                                  \
      device DTYPE* out [[buffer(0)]],                                         \
      device float* mean_out [[buffer(1)]],                                    \
      device float* rstd_out [[buffer(2)]],                                    \
      device const DTYPE* x [[buffer(3)]],                                     \
      device const DTYPE* weight [[buffer(4)]],                                \
      device const DTYPE* bias [[buffer(5)]],                                  \
      constant LayerNormParams& p [[buffer(6)]],                               \
      uint tgid [[threadgroup_position_in_grid]],                              \
      uint tid [[thread_position_in_threadgroup]],                             \
      uint lane [[thread_index_in_simdgroup]],                                 \
      uint sgroup [[simdgroup_index_in_threadgroup]]);                         \
  template [[host_name("layer_norm_fwd_looped_" #DTYPE)]] kernel void          \
  layer_norm_fwd_looped<DTYPE>(                                                \
      device DTYPE* out [[buffer(0)]],                                         \
      device float* mean_out [[buffer(1)]],                                    \
      device float* rstd_out [[buffer(2)]],                                    \
      device const DTYPE* x [[buffer(3)]],                                     \
      device const DTYPE* weight [[buffer(4)]],                                \
      device const DTYPE* bias [[buffer(5)]],                                  \
      constant LayerNormParams& p [[buffer(6)]],                               \
      uint tgid [[threadgroup_position_in_grid]],                              \
      uint tid [[thread_position_in_threadgroup]],                             \
      uint tptg [[threads_per_threadgroup]],                                   \
      uint lane [[thread_index_in_simdgroup]],                                 \
      uint sgroup [[simdgroup_index_in_threadgroup]]);                         \
  template [[host_name("layer_norm_moments_" #DTYPE)]] kernel void             \
  layer_norm_moments<DTYPE>(                                                   \
      device float* mean_out [[buffer(0)]],                                    \
      device float* rstd_out [[buffer(1)]],                                    \
      device const DTYPE* x [[buffer(2)]],                                     \
      constant LayerNormParams& p [[buffer(3)]],                               \
      uint tgid [[threadgroup_position_in_grid]],                              \
      uint tid [[thread_position_in_threadgroup]],                             \
      uint tptg [[threads_per_threadgroup]],                                   \
      uint lane [[thread_index_in_simdgroup]],                                 \
      uint sgroup [[simdgroup_index_in_threadgroup]]);                         \
  template [[host_name("layer_norm_bwd_input_vec16_" #DTYPE)]] kernel void     \
  layer_norm_bwd_input_vec16<DTYPE>(                                           \
      device DTYPE* dx [[buffer(0)]],                                          \
      device const DTYPE* dy [[buffer(1)]],                                    \
      device const DTYPE* x [[buffer(2)]],                                     \
      device const float* mean [[buffer(3)]],                                  \
      device const float* rstd [[buffer(4)]],                                  \
      device const DTYPE* weight [[buffer(5)]],                                \
      constant LayerNormParams& p [[buffer(6)]],                               \
      uint tgid [[threadgroup_position_in_grid]],                              \
      uint tid [[thread_position_in_threadgroup]],                             \
      uint tptg [[threads_per_threadgroup]],                                   \
      uint lane [[thread_index_in_simdgroup]],                                 \
      uint sgroup [[simdgroup_index_in_threadgroup]]);                         \
  template [[host_name("layer_norm_bwd_input_" #DTYPE)]] kernel void           \
  layer_norm_bwd_input<DTYPE>(                                                 \
      device DTYPE* dx [[buffer(0)]],                                          \
      device const DTYPE* dy [[buffer(1)]],                                    \
      device const DTYPE* x [[buffer(2)]],                                     \
      device const float* mean [[buffer(3)]],                                  \
      device const float* rstd [[buffer(4)]],                                  \
      device const DTYPE* weight [[buffer(5)]],                                \
      constant LayerNormParams& p [[buffer(6)]],                               \
      uint tgid [[threadgroup_position_in_grid]],                              \
      uint tid [[thread_position_in_threadgroup]],                             \
      uint tptg [[threads_per_threadgroup]],                                   \
      uint lane [[thread_index_in_simdgroup]],                                 \
      uint sgroup [[simdgroup_index_in_threadgroup]]);                         \
  template [[host_name("layer_norm_bwd_wb_" #DTYPE)]] kernel void              \
  layer_norm_bwd_wb<DTYPE>(                                                    \
      device DTYPE* dweight [[buffer(0)]],                                     \
      device DTYPE* dbias [[buffer(1)]],                                       \
      device float* part_dw [[buffer(2)]],                                     \
      device float* part_db [[buffer(3)]],                                     \
      device const DTYPE* dy [[buffer(4)]],                                    \
      device const DTYPE* x [[buffer(5)]],                                     \
      device const float* mean [[buffer(6)]],                                  \
      device const float* rstd [[buffer(7)]],                                  \
      constant LayerNormBwdColParams& p [[buffer(8)]],                         \
      uint2 tgid [[threadgroup_position_in_grid]],                             \
      uint2 tid [[thread_position_in_threadgroup]]);                           \
  template [[host_name("layer_norm_bwd_wb_finalize_" #DTYPE)]] kernel void     \
  layer_norm_bwd_wb_finalize<DTYPE>(                                           \
      device DTYPE* dweight [[buffer(0)]],                                     \
      device DTYPE* dbias [[buffer(1)]],                                       \
      device const float* part_dw [[buffer(2)]],                               \
      device const float* part_db [[buffer(3)]],                               \
      constant LayerNormBwdColParams& p [[buffer(4)]],                         \
      uint2 tgid [[threadgroup_position_in_grid]],                             \
      uint2 tid [[thread_position_in_threadgroup]]);                           \
  template [[host_name("batch_norm_eval_fused_vec4_" #DTYPE)]] kernel void     \
  batch_norm_eval_fused_vec4<DTYPE>(                                           \
      device DTYPE* out [[buffer(0)]],                                         \
      device const DTYPE* x [[buffer(1)]],                                     \
      device const float* running_mean [[buffer(2)]],                          \
      device const float* running_var [[buffer(3)]],                           \
      device const float* weight [[buffer(4)]],                                \
      device const float* bias [[buffer(5)]],                                  \
      constant BatchNormParams& p [[buffer(6)]],                               \
      uint3 gid [[thread_position_in_grid]]);                                  \
  template [[host_name("batch_norm_stats_part_" #DTYPE)]] kernel void          \
  batch_norm_stats_part<DTYPE>(                                                \
      device float* save_mean [[buffer(0)]],                                   \
      device float* save_invstd [[buffer(1)]],                                 \
      device float* running_mean [[buffer(2)]],                                \
      device float* running_var [[buffer(3)]],                                 \
      device float* save_var [[buffer(4)]],                                    \
      device float* part_buf [[buffer(5)]],                                    \
      device const DTYPE* x [[buffer(6)]],                                     \
      constant BatchNormParams& p [[buffer(7)]],                               \
      uint2 tgid [[threadgroup_position_in_grid]],                             \
      uint2 tid2 [[thread_position_in_threadgroup]],                           \
      uint2 tptg2 [[threads_per_threadgroup]],                                 \
      uint lane [[thread_index_in_simdgroup]],                                 \
      uint sgroup [[simdgroup_index_in_threadgroup]]);                         \
  template [[host_name("batch_norm_apply_vec4_" #DTYPE)]] kernel void          \
  batch_norm_apply_vec4<DTYPE>(                                                \
      device DTYPE* out [[buffer(0)]],                                         \
      device const DTYPE* x [[buffer(1)]],                                     \
      device const float* mean [[buffer(2)]],                                  \
      device const float* invstd [[buffer(3)]],                                \
      device const float* weight [[buffer(4)]],                                \
      device const float* bias [[buffer(5)]],                                  \
      constant BatchNormParams& p [[buffer(6)]],                               \
      uint3 gid [[thread_position_in_grid]]);                                  \
  template [[host_name("batch_norm_bwd_fused_part_" #DTYPE)]] kernel void      \
  batch_norm_bwd_fused_part<DTYPE>(                                            \
      device float* mean_out [[buffer(0)]],                                    \
      device float* invstd_out [[buffer(1)]],                                  \
      device float* sum_dy_out [[buffer(2)]],                                  \
      device float* sum_dy_xmu_out [[buffer(3)]],                              \
      device float* grad_weight_out [[buffer(4)]],                             \
      device float* grad_bias_out [[buffer(5)]],                               \
      device float* part_buf [[buffer(6)]],                                    \
      device const DTYPE* dy [[buffer(7)]],                                    \
      device const DTYPE* x [[buffer(8)]],                                     \
      constant BatchNormParams& p [[buffer(9)]],                               \
      uint2 tgid [[threadgroup_position_in_grid]],                             \
      uint2 tid2 [[thread_position_in_threadgroup]],                           \
      uint2 tptg2 [[threads_per_threadgroup]],                                 \
      uint lane [[thread_index_in_simdgroup]],                                 \
      uint sgroup [[simdgroup_index_in_threadgroup]]);                         \
  template [[host_name("batch_norm_bwd_reduce_part_" #DTYPE)]] kernel void     \
  batch_norm_bwd_reduce_part<DTYPE>(                                           \
      device float* sum_dy_out [[buffer(0)]],                                  \
      device float* sum_dy_xmu_out [[buffer(1)]],                              \
      device float* grad_weight_out [[buffer(2)]],                             \
      device float* grad_bias_out [[buffer(3)]],                               \
      device float* part_buf [[buffer(4)]],                                    \
      device const DTYPE* dy [[buffer(5)]],                                    \
      device const DTYPE* x [[buffer(6)]],                                     \
      device const float* mean [[buffer(7)]],                                  \
      device const float* invstd [[buffer(8)]],                                \
      constant BatchNormParams& p [[buffer(9)]],                               \
      uint2 tgid [[threadgroup_position_in_grid]],                             \
      uint2 tid2 [[thread_position_in_threadgroup]],                           \
      uint2 tptg2 [[threads_per_threadgroup]],                                 \
      uint lane [[thread_index_in_simdgroup]],                                 \
      uint sgroup [[simdgroup_index_in_threadgroup]]);                         \
  template [[host_name("batch_norm_bwd_input_vec4_" #DTYPE)]] kernel void      \
  batch_norm_bwd_input_vec4<DTYPE>(                                            \
      device DTYPE* dx [[buffer(0)]],                                          \
      device const DTYPE* dy [[buffer(1)]],                                    \
      device const DTYPE* x [[buffer(2)]],                                     \
      device const float* mean [[buffer(3)]],                                  \
      device const float* invstd [[buffer(4)]],                                \
      device const float* weight [[buffer(5)]],                                \
      device const float* sum_dy [[buffer(6)]],                                \
      device const float* sum_dy_xmu [[buffer(7)]],                            \
      constant BatchNormParams& p [[buffer(8)]],                               \
      uint3 gid [[thread_position_in_grid]]);                                  \
  template [[host_name("batch_norm_eval_fused_" #DTYPE)]] kernel void          \
  batch_norm_eval_fused<DTYPE>(                                                \
      device DTYPE* out [[buffer(0)]],                                         \
      device const DTYPE* x [[buffer(1)]],                                     \
      device const float* running_mean [[buffer(2)]],                          \
      device const float* running_var [[buffer(3)]],                           \
      device const float* weight [[buffer(4)]],                                \
      device const float* bias [[buffer(5)]],                                  \
      constant BatchNormParams& p [[buffer(6)]],                               \
      uint3 gid [[thread_position_in_grid]]);                                  \
  template [[host_name("batch_norm_stats_" #DTYPE)]] kernel void               \
  batch_norm_stats<DTYPE>(                                                     \
      device float* save_mean [[buffer(0)]],                                   \
      device float* save_invstd [[buffer(1)]],                                 \
      device float* running_mean [[buffer(2)]],                                \
      device float* running_var [[buffer(3)]],                                 \
      device float* save_var [[buffer(4)]],                                    \
      device const DTYPE* x [[buffer(5)]],                                     \
      constant BatchNormParams& p [[buffer(6)]],                               \
      uint c [[threadgroup_position_in_grid]],                                 \
      uint tid [[thread_position_in_threadgroup]],                             \
      uint tptg [[threads_per_threadgroup]],                                   \
      uint lane [[thread_index_in_simdgroup]],                                 \
      uint sgroup [[simdgroup_index_in_threadgroup]]);                         \
  template [[host_name("batch_norm_update_running_" #DTYPE)]] kernel void      \
  batch_norm_update_running<DTYPE>(                                            \
      device DTYPE* running_mean [[buffer(0)]],                                \
      device DTYPE* running_var [[buffer(1)]],                                 \
      device const float* batch_mean [[buffer(2)]],                            \
      device const float* batch_var [[buffer(3)]],                             \
      constant BatchNormParams& p [[buffer(4)]],                               \
      uint c [[thread_position_in_grid]]);                                     \
  template [[host_name("batch_norm_apply_" #DTYPE)]] kernel void               \
  batch_norm_apply<DTYPE>(                                                     \
      device DTYPE* out [[buffer(0)]],                                         \
      device const DTYPE* x [[buffer(1)]],                                     \
      device const float* mean [[buffer(2)]],                                  \
      device const float* invstd [[buffer(3)]],                                \
      device const float* weight [[buffer(4)]],                                \
      device const float* bias [[buffer(5)]],                                  \
      constant BatchNormParams& p [[buffer(6)]],                               \
      uint3 gid [[thread_position_in_grid]]);                                  \
  template [[host_name("batch_norm_bwd_reduce_" #DTYPE)]] kernel void          \
  batch_norm_bwd_reduce<DTYPE>(                                                \
      device float* sum_dy_out [[buffer(0)]],                                  \
      device float* sum_dy_xmu_out [[buffer(1)]],                              \
      device float* grad_weight_out [[buffer(2)]],                             \
      device float* grad_bias_out [[buffer(3)]],                               \
      device const DTYPE* dy [[buffer(4)]],                                    \
      device const DTYPE* x [[buffer(5)]],                                     \
      device const float* mean [[buffer(6)]],                                  \
      device const float* invstd [[buffer(7)]],                                \
      constant BatchNormParams& p [[buffer(8)]],                               \
      uint c [[threadgroup_position_in_grid]],                                 \
      uint tid [[thread_position_in_threadgroup]],                             \
      uint tptg [[threads_per_threadgroup]],                                   \
      uint lane [[thread_index_in_simdgroup]],                                 \
      uint sgroup [[simdgroup_index_in_threadgroup]]);                         \
  template [[host_name("batch_norm_bwd_input_" #DTYPE)]] kernel void           \
  batch_norm_bwd_input<DTYPE>(                                                 \
      device DTYPE* dx [[buffer(0)]],                                          \
      device const DTYPE* dy [[buffer(1)]],                                    \
      device const DTYPE* x [[buffer(2)]],                                     \
      device const float* mean [[buffer(3)]],                                  \
      device const float* invstd [[buffer(4)]],                                \
      device const float* weight [[buffer(5)]],                                \
      device const float* sum_dy [[buffer(6)]],                                \
      device const float* sum_dy_xmu [[buffer(7)]],                            \
      constant BatchNormParams& p [[buffer(8)]],                               \
      uint3 gid [[thread_position_in_grid]]);                                  \
  template [[host_name("group_norm_fwd_" #DTYPE)]] kernel void                 \
  group_norm_fwd<DTYPE>(                                                       \
      device DTYPE* out [[buffer(0)]],                                         \
      device float* mean_out [[buffer(1)]],                                    \
      device float* rstd_out [[buffer(2)]],                                    \
      device const DTYPE* x [[buffer(3)]],                                     \
      device const float* gamma [[buffer(4)]],                                 \
      device const float* beta [[buffer(5)]],                                  \
      constant GroupNormParams& p [[buffer(6)]],                               \
      uint tgid [[threadgroup_position_in_grid]],                              \
      uint tid [[thread_position_in_threadgroup]],                             \
      uint tptg [[threads_per_threadgroup]],                                   \
      uint lane [[thread_index_in_simdgroup]],                                 \
      uint sgroup [[simdgroup_index_in_threadgroup]]);                         \
  template [[host_name("group_norm_moments_" #DTYPE)]] kernel void             \
  group_norm_moments<DTYPE>(                                                   \
      device float* mean_out [[buffer(0)]],                                    \
      device float* rstd_out [[buffer(1)]],                                    \
      device const DTYPE* x [[buffer(2)]],                                     \
      constant GroupNormParams& p [[buffer(3)]],                               \
      uint tgid [[threadgroup_position_in_grid]],                              \
      uint tid [[thread_position_in_threadgroup]],                             \
      uint tptg [[threads_per_threadgroup]],                                   \
      uint lane [[thread_index_in_simdgroup]],                                 \
      uint sgroup [[simdgroup_index_in_threadgroup]]);                         \
  template [[host_name("group_norm_bwd_channel_sums_" #DTYPE)]] kernel void    \
  group_norm_bwd_channel_sums<DTYPE>(                                          \
      device float* ds_out [[buffer(0)]],                                      \
      device float* db_out [[buffer(1)]],                                      \
      device const DTYPE* dy [[buffer(2)]],                                    \
      device const DTYPE* x [[buffer(3)]],                                     \
      constant GroupNormParams& p [[buffer(4)]],                               \
      uint nc [[threadgroup_position_in_grid]],                                \
      uint tid [[thread_position_in_threadgroup]],                             \
      uint tptg [[threads_per_threadgroup]],                                   \
      uint lane [[thread_index_in_simdgroup]],                                 \
      uint sgroup [[simdgroup_index_in_threadgroup]]);                         \
  template [[host_name("group_norm_bwd_input_" #DTYPE)]] kernel void           \
  group_norm_bwd_input<DTYPE>(                                                 \
      device DTYPE* dx [[buffer(0)]],                                          \
      device const DTYPE* dy [[buffer(1)]],                                    \
      device const DTYPE* x [[buffer(2)]],                                     \
      device const float* mean [[buffer(3)]],                                  \
      device const float* rstd [[buffer(4)]],                                  \
      device const float* gamma [[buffer(5)]],                                 \
      device const float* ds [[buffer(6)]],                                    \
      device const float* db [[buffer(7)]],                                    \
      constant GroupNormParams& p [[buffer(8)]],                               \
      uint row [[threadgroup_position_in_grid]],                               \
      uint tid [[thread_position_in_threadgroup]],                             \
      uint tptg [[threads_per_threadgroup]],                                   \
      uint lane [[thread_index_in_simdgroup]],                                 \
      uint sgroup [[simdgroup_index_in_threadgroup]]);                         \
  template [[host_name("nll_loss_fwd_none_" #DTYPE)]] kernel void              \
  nll_loss_fwd_none<DTYPE>(                                                    \
      device DTYPE* out [[buffer(0)]],                                         \
      device DTYPE* total_weight [[buffer(1)]],                                \
      device const DTYPE* input [[buffer(2)]],                                 \
      device const long* target [[buffer(3)]],                                 \
      device const float* weight [[buffer(4)]],                                \
      constant NLLLossParams& p [[buffer(5)]],                                 \
      device long* err [[buffer(6)]],                                          \
      uint i [[thread_position_in_grid]]);                                     \
  template [[host_name("nll_loss_fwd_reduce_single_" #DTYPE)]] kernel void     \
  nll_loss_fwd_reduce_single<DTYPE>(                                           \
      device DTYPE* loss_out [[buffer(0)]],                                    \
      device DTYPE* total_weight_out [[buffer(1)]],                            \
      device const DTYPE* input [[buffer(2)]],                                 \
      device const long* target [[buffer(3)]],                                 \
      device const float* weight [[buffer(4)]],                                \
      constant NLLLossParams& p [[buffer(5)]],                                 \
      device long* err [[buffer(6)]],                                          \
      uint tid [[thread_position_in_threadgroup]],                             \
      uint tptg [[threads_per_threadgroup]],                                   \
      uint lane [[thread_index_in_simdgroup]],                                 \
      uint sgroup [[simdgroup_index_in_threadgroup]]);                         \
  template [[host_name("nll_loss_fwd_reduce_part_" #DTYPE)]] kernel void       \
  nll_loss_fwd_reduce_part<DTYPE>(                                             \
      device float* part_loss [[buffer(0)]],                                   \
      device float* part_weight [[buffer(1)]],                                 \
      device const DTYPE* input [[buffer(2)]],                                 \
      device const long* target [[buffer(3)]],                                 \
      device const float* weight [[buffer(4)]],                                \
      constant NLLLossParams& p [[buffer(5)]],                                 \
      device long* err [[buffer(6)]],                                          \
      uint tgid [[threadgroup_position_in_grid]],                              \
      uint tid [[thread_position_in_threadgroup]],                             \
      uint tptg [[threads_per_threadgroup]],                                   \
      uint lane [[thread_index_in_simdgroup]],                                 \
      uint sgroup [[simdgroup_index_in_threadgroup]]);                         \
  template [[host_name("nll_loss_fwd_reduce_final_" #DTYPE)]] kernel void      \
  nll_loss_fwd_reduce_final<DTYPE>(                                            \
      device DTYPE* loss_out [[buffer(0)]],                                    \
      device DTYPE* total_weight_out [[buffer(1)]],                            \
      device const float* part_loss [[buffer(2)]],                             \
      device const float* part_weight [[buffer(3)]],                           \
      constant NLLLossParams& p [[buffer(4)]],                                 \
      uint tid [[thread_position_in_threadgroup]],                             \
      uint tptg [[threads_per_threadgroup]],                                   \
      uint lane [[thread_index_in_simdgroup]],                                 \
      uint sgroup [[simdgroup_index_in_threadgroup]]);                         \
  template [[host_name("nll_loss_bwd_" #DTYPE)]] kernel void                   \
  nll_loss_bwd<DTYPE>(                                                         \
      device DTYPE* grad_input [[buffer(0)]],                                  \
      device const DTYPE* grad_output [[buffer(1)]],                           \
      device const long* target [[buffer(2)]],                                 \
      device const float* weight [[buffer(3)]],                                \
      device const float* total_weight [[buffer(4)]],                          \
      constant NLLLossParams& p [[buffer(5)]],                                 \
      device long* err [[buffer(6)]],                                          \
      uint i [[thread_position_in_grid]]);                                     \
  template [[host_name("fused_ce_fwd_vec8_" #DTYPE)]] kernel void              \
  fused_ce_fwd_vec8<DTYPE>(                                                    \
      device float* tok_loss [[buffer(0)]],                                    \
      device float* maxes [[buffer(1)]],                                       \
      device float* sums [[buffer(2)]],                                        \
      device const DTYPE* logits [[buffer(3)]],                                \
      device const long* target [[buffer(4)]],                                 \
      constant FusedCEParams& p [[buffer(5)]],                                 \
      uint r [[threadgroup_position_in_grid]],                                 \
      uint tid [[thread_position_in_threadgroup]],                             \
      uint tptg [[threads_per_threadgroup]],                                   \
      uint lane [[thread_index_in_simdgroup]],                                 \
      uint sgroup [[simdgroup_index_in_threadgroup]]);                         \
  template [[host_name("fused_ce_fwd_split_vec8_" #DTYPE)]] kernel void        \
  fused_ce_fwd_split_vec8<DTYPE>(                                              \
      device float* part_max [[buffer(0)]],                                    \
      device float* part_sum [[buffer(1)]],                                    \
      device const DTYPE* logits [[buffer(2)]],                                \
      device const long* target [[buffer(3)]],                                 \
      constant FusedCEParams& p [[buffer(4)]],                                 \
      uint2 tgid [[threadgroup_position_in_grid]],                             \
      uint2 tid2 [[thread_position_in_threadgroup]],                           \
      uint2 tptg2 [[threads_per_threadgroup]],                                 \
      uint lane [[thread_index_in_simdgroup]],                                 \
      uint sgroup [[simdgroup_index_in_threadgroup]]);                         \
  template [[host_name("fused_ce_fwd_split_combine_" #DTYPE)]] kernel void     \
  fused_ce_fwd_split_combine<DTYPE>(                                           \
      device float* tok_loss [[buffer(0)]],                                    \
      device float* maxes [[buffer(1)]],                                       \
      device float* sums [[buffer(2)]],                                        \
      device const float* part_max [[buffer(3)]],                              \
      device const float* part_sum [[buffer(4)]],                              \
      device const DTYPE* logits [[buffer(5)]],                                \
      device const long* target [[buffer(6)]],                                 \
      constant FusedCEParams& p [[buffer(7)]],                                 \
      uint r [[threadgroup_position_in_grid]],                                 \
      uint lane [[thread_index_in_simdgroup]]);                                \
  template [[host_name("fused_ce_fwd_" #DTYPE)]] kernel void                   \
  fused_ce_fwd<DTYPE>(                                                         \
      device float* tok_loss [[buffer(0)]],                                    \
      device float* maxes [[buffer(1)]],                                       \
      device float* sums [[buffer(2)]],                                        \
      device const DTYPE* logits [[buffer(3)]],                                \
      device const long* target [[buffer(4)]],                                 \
      constant FusedCEParams& p [[buffer(5)]],                                 \
      uint r [[threadgroup_position_in_grid]],                                 \
      uint tid [[thread_position_in_threadgroup]],                             \
      uint tptg [[threads_per_threadgroup]],                                   \
      uint lane [[thread_index_in_simdgroup]],                                 \
      uint sgroup [[simdgroup_index_in_threadgroup]]);                         \
  template [[host_name("fused_ce_bwd_inplace_vec8_" #DTYPE)]] kernel void      \
  fused_ce_bwd_inplace_vec8<DTYPE>(                                            \
      device DTYPE* logits [[buffer(0)]],                                      \
      device const long* target [[buffer(1)]],                                 \
      device const float* maxes [[buffer(2)]],                                 \
      device const float* sums [[buffer(3)]],                                  \
      device const float* grad_out [[buffer(4)]],                              \
      constant FusedCEParams& p [[buffer(5)]],                                 \
      uint2 tgid [[threadgroup_position_in_grid]],                             \
      uint2 tid [[thread_position_in_threadgroup]],                            \
      uint2 tptg [[threads_per_threadgroup]]);                                 \
  template [[host_name("fused_ce_bwd_inplace_" #DTYPE)]] kernel void           \
  fused_ce_bwd_inplace<DTYPE>(                                                 \
      device DTYPE* logits [[buffer(0)]],                                      \
      device const long* target [[buffer(1)]],                                 \
      device const float* maxes [[buffer(2)]],                                 \
      device const float* sums [[buffer(3)]],                                  \
      device const float* grad_out [[buffer(4)]],                              \
      constant FusedCEParams& p [[buffer(5)]],                                 \
      uint2 tgid [[threadgroup_position_in_grid]],                             \
      uint2 tid [[thread_position_in_threadgroup]],                            \
      uint2 tptg [[threads_per_threadgroup]]);                                 \
  template [[host_name("fused_ce_bwd_out_vec8_" #DTYPE)]] kernel void          \
  fused_ce_bwd_out_vec8<DTYPE>(                                                \
      device DTYPE* dlogits [[buffer(0)]],                                     \
      device const DTYPE* logits [[buffer(1)]],                                \
      device const long* target [[buffer(2)]],                                 \
      device const float* maxes [[buffer(3)]],                                 \
      device const float* sums [[buffer(4)]],                                  \
      device const float* grad_out [[buffer(5)]],                              \
      device const float* inv_valid [[buffer(6)]],                             \
      constant FusedCEParams& p [[buffer(7)]],                                 \
      uint r [[threadgroup_position_in_grid]],                                 \
      uint tid [[thread_position_in_threadgroup]],                             \
      uint tptg [[threads_per_threadgroup]]);                                  \
  template [[host_name("fused_ce_bwd_out_" #DTYPE)]] kernel void               \
  fused_ce_bwd_out<DTYPE>(                                                     \
      device DTYPE* dlogits [[buffer(0)]],                                     \
      device const DTYPE* logits [[buffer(1)]],                                \
      device const long* target [[buffer(2)]],                                 \
      device const float* maxes [[buffer(3)]],                                 \
      device const float* sums [[buffer(4)]],                                  \
      device const float* grad_out [[buffer(5)]],                              \
      device const float* inv_valid [[buffer(6)]],                             \
      constant FusedCEParams& p [[buffer(7)]],                                 \
      uint r [[threadgroup_position_in_grid]],                                 \
      uint tid [[thread_position_in_threadgroup]],                             \
      uint tptg [[threads_per_threadgroup]]);

// Local parameter structs for InstanceNorm running stats and SyncBatchNorm.
struct InstanceNormRunningParams {
  uint32_t batch;
  uint32_t channels;
  uint32_t spatial;
  float momentum;
};

struct BatchNormGatherStatsParams {
  uint32_t world_size;
  uint32_t channels;
  uint32_t flags;  // bit 0: update running_mean/var directly (FP32), bit 1: write save_var
  float eps;
  float momentum;
};

struct BatchNormBwdElemtCountParams {
  uint32_t batch;
  uint32_t channels;
  uint32_t spatial;
  uint32_t world_size;
  uint32_t flags;  // bit 0: weight present
};

// Two-pass centered FP32 mean and biased variance per (n, c) instance plane.
// Dispatched with N * C threadgroups.
template <typename T>
kernel void instance_norm_moments(
    device float* mean_out [[buffer(0)]],
    device float* var_out [[buffer(1)]],
    device const T* input [[buffer(2)]],
    constant InstanceNormRunningParams& p [[buffer(3)]],
    uint row [[threadgroup_position_in_grid]],
    uint tid [[thread_position_in_threadgroup]],
    uint tptg [[threads_per_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint sgroup [[simdgroup_index_in_threadgroup]]) {
  threadgroup float scratch[simdgroup_size];
  threadgroup float scalar_out[1];
  const ulong spatial = ulong(p.spatial);
  device const T* x = input + ulong(row) * spatial;

  float sum = 0.0f;
  for (ulong i = ulong(tid); i < spatial; i += ulong(tptg)) {
    sum += static_cast<float>(x[i]);
  }
  const float inv_s = 1.0f / static_cast<float>(spatial);
  const float mu =
      tg_reduce_sum(sum, lane, sgroup, scratch, scalar_out) * inv_s;

  float sq = 0.0f;
  for (ulong i = ulong(tid); i < spatial; i += ulong(tptg)) {
    const float d = static_cast<float>(x[i]) - mu;
    sq = fma(d, d, sq);
  }
  const float var =
      tg_reduce_sum(sq, lane, sgroup, scratch, scalar_out) * inv_s;

  if (sgroup == 0u && lane == 0u) {
    mean_out[row] = mu;
    var_out[row] = var;
  }
}

// Updates per-channel running_mean / running_var for InstanceNorm in-place
// by averaging per-instance moments across the batch and applying Bessel's
// correction along the spatial axis.
template <typename StatT>
kernel void instance_norm_update_running(
    device StatT* running_mean [[buffer(0)]],
    device StatT* running_var [[buffer(1)]],
    device const float* inst_mean [[buffer(2)]],
    device const float* inst_var [[buffer(3)]],
    constant InstanceNormRunningParams& p [[buffer(4)]],
    uint c [[thread_position_in_grid]]) {
  if (c >= p.channels) {
    return;
  }
  float b_mean = 0.0f;
  float b_var = 0.0f;
  for (uint n = 0u; n < p.batch; ++n) {
    const ulong off = ulong(n) * ulong(p.channels) + ulong(c);
    b_mean += inst_mean[off];
    b_var += inst_var[off];
  }
  const float inv_n = 1.0f / static_cast<float>(p.batch);
  b_mean *= inv_n;
  b_var *= inv_n;
  if (p.spatial > 1u) {
    b_var = b_var * static_cast<float>(p.spatial) /
            static_cast<float>(p.spatial - 1u);
  }
  const float mom = p.momentum;
  const float keep = 1.0f - mom;
  running_mean[c] =
      static_cast<StatT>(fma(mom, b_mean, keep * static_cast<float>(running_mean[c])));
  running_var[c] =
      static_cast<StatT>(fma(mom, b_var, keep * static_cast<float>(running_var[c])));
}

// Parallel Chan statistics merge across world_size ranks for SyncBatchNorm.
// mean_in and invstd_in are [world_size, C] FP32; counts_in is [world_size] FP32.
kernel void batch_norm_gather_stats_f32(
    device float* save_mean [[buffer(0)]],
    device float* save_invstd [[buffer(1)]],
    device float* running_mean [[buffer(2)]],
    device float* running_var [[buffer(3)]],
    device float* save_unbiased_var [[buffer(4)]],
    device const float* mean_in [[buffer(5)]],
    device const float* invstd_in [[buffer(6)]],
    device const float* counts_in [[buffer(7)]],
    constant BatchNormGatherStatsParams& p [[buffer(8)]],
    uint c [[thread_position_in_grid]]) {
  if (c >= p.channels) {
    return;
  }
  float avg = 0.0f;
  float var_n = 0.0f;
  float n_acc = 0.0f;
  for (uint j = 0u; j < p.world_size; ++j) {
    const float count = counts_in[j];
    const float m = mean_in[ulong(j) * ulong(p.channels) + ulong(c)];
    const float inv_s = invstd_in[ulong(j) * ulong(p.channels) + ulong(c)];
    const float inv_r = 1.0f / inv_s;
    const float v = (inv_r * inv_r - p.eps) * count;
    const float denom = n_acc + count;
    const float factor = (denom > 0.0f) ? (1.0f / denom) : 0.0f;
    const float delta = avg - m;
    var_n += v + delta * delta * n_acc * count * factor;
    avg = n_acc * factor * avg + count * factor * m;
    n_acc = denom;
  }
  save_mean[c] = avg;
  const float var = (n_acc > 0.0f) ? (var_n / n_acc) : 0.0f;
  save_invstd[c] = metal::precise::rsqrt(var + p.eps);
  const float unbiased_var =
      (n_acc > 1.0f) ? (var_n / (n_acc - 1.0f)) : 0.0f;
  if ((p.flags & 2u) != 0u) {
    save_unbiased_var[c] = unbiased_var;
  }
  if ((p.flags & 1u) != 0u) {
    const float mom = p.momentum;
    const float keep = 1.0f - mom;
    running_mean[c] = fma(mom, avg, keep * running_mean[c]);
    running_var[c] = fma(mom, unbiased_var, keep * running_var[c]);
  }
}

// Updates non-FP32 running_mean / running_var using already-unbiased variance.
template <typename StatT>
kernel void batch_norm_update_running_unbiased(
    device StatT* running_mean [[buffer(0)]],
    device StatT* running_var [[buffer(1)]],
    device const float* batch_mean [[buffer(2)]],
    device const float* unbiased_var [[buffer(3)]],
    constant BatchNormGatherStatsParams& p [[buffer(4)]],
    uint c [[thread_position_in_grid]]) {
  if (c >= p.channels) {
    return;
  }
  const float mom = p.momentum;
  const float keep = 1.0f - mom;
  running_mean[c] = static_cast<StatT>(
      fma(mom, batch_mean[c], keep * static_cast<float>(running_mean[c])));
  running_var[c] = static_cast<StatT>(
      fma(mom, unbiased_var[c], keep * static_cast<float>(running_var[c])));
}

// BatchNorm backward elementwise pass normalized by the device-side sum of
// per-rank element counts (used by SyncBatchNorm without CPU sync).
template <typename T>
kernel void batch_norm_bwd_elemt_count(
    device T* dx [[buffer(0)]],
    device const T* dy [[buffer(1)]],
    device const T* x [[buffer(2)]],
    device const float* mean [[buffer(3)]],
    device const float* invstd [[buffer(4)]],
    device const float* weight [[buffer(5)]],
    device const float* sum_dy [[buffer(6)]],
    device const float* sum_dy_xmu [[buffer(7)]],
    device const float* counts_f32 [[buffer(8)]],
    constant BatchNormBwdElemtCountParams& p [[buffer(9)]],
    uint3 gid [[thread_position_in_grid]]) {
  if (gid.x >= p.spatial || gid.y >= p.channels || gid.z >= p.batch) {
    return;
  }
  float total_count = 0.0f;
  for (uint i = 0u; i < p.world_size; ++i) {
    total_count += counts_f32[i];
  }
  const float inv_m = (total_count > 0.0f) ? (1.0f / total_count) : 0.0f;
  const uint c = gid.y;
  const ulong offset =
      (ulong(gid.z) * ulong(p.channels) + ulong(c)) * ulong(p.spatial) +
      ulong(gid.x);
  const float r = invstd[c];
  const float w = ((p.flags & 1u) != 0u) ? weight[c] : 1.0f;
  const float gm = sum_dy[c] * inv_m;
  const float k = sum_dy_xmu[c] * r * r * inv_m;
  const float dyv = static_cast<float>(dy[offset]);
  const float xv = static_cast<float>(x[offset]);
  dx[offset] = static_cast<T>((dyv - gm - (xv - mean[c]) * k) * r * w);
}

#define REGISTER_NORM_EXT_DTYPE(DTYPE)                                         \
  template [[host_name("instance_norm_moments_" #DTYPE)]] kernel void          \
  instance_norm_moments<DTYPE>(                                                \
      device float* mean_out [[buffer(0)]],                                    \
      device float* var_out [[buffer(1)]],                                     \
      device const DTYPE* input [[buffer(2)]],                                 \
      constant InstanceNormRunningParams& p [[buffer(3)]],                     \
      uint row [[threadgroup_position_in_grid]],                               \
      uint tid [[thread_position_in_threadgroup]],                             \
      uint tptg [[threads_per_threadgroup]],                                   \
      uint lane [[thread_index_in_simdgroup]],                                 \
      uint sgroup [[simdgroup_index_in_threadgroup]]);                         \
  template [[host_name("instance_norm_update_running_" #DTYPE)]] kernel void   \
  instance_norm_update_running<DTYPE>(                                         \
      device DTYPE* running_mean [[buffer(0)]],                                \
      device DTYPE* running_var [[buffer(1)]],                                 \
      device const float* inst_mean [[buffer(2)]],                             \
      device const float* inst_var [[buffer(3)]],                              \
      constant InstanceNormRunningParams& p [[buffer(4)]],                     \
      uint c [[thread_position_in_grid]]);                                     \
  template [[host_name("batch_norm_update_running_unbiased_" #DTYPE)]]         \
  kernel void batch_norm_update_running_unbiased<DTYPE>(                       \
      device DTYPE* running_mean [[buffer(0)]],                                \
      device DTYPE* running_var [[buffer(1)]],                                 \
      device const float* batch_mean [[buffer(2)]],                            \
      device const float* unbiased_var [[buffer(3)]],                          \
      constant BatchNormGatherStatsParams& p [[buffer(4)]],                    \
      uint c [[thread_position_in_grid]]);                                     \
  template [[host_name("batch_norm_bwd_elemt_count_" #DTYPE)]] kernel void     \
  batch_norm_bwd_elemt_count<DTYPE>(                                           \
      device DTYPE* dx [[buffer(0)]],                                          \
      device const DTYPE* dy [[buffer(1)]],                                    \
      device const DTYPE* x [[buffer(2)]],                                     \
      device const float* mean [[buffer(3)]],                                  \
      device const float* invstd [[buffer(4)]],                                \
      device const float* weight [[buffer(5)]],                                \
      device const float* sum_dy [[buffer(6)]],                                \
      device const float* sum_dy_xmu [[buffer(7)]],                            \
      device const float* counts_f32 [[buffer(8)]],                            \
      constant BatchNormBwdElemtCountParams& p [[buffer(9)]],                  \
      uint3 gid [[thread_position_in_grid]]);

REGISTER_NORM_AND_LOSS_DTYPE(float)
REGISTER_NORM_AND_LOSS_DTYPE(half)
REGISTER_NORM_AND_LOSS_DTYPE(bfloat)

REGISTER_NORM_EXT_DTYPE(float)
REGISTER_NORM_EXT_DTYPE(half)
REGISTER_NORM_EXT_DTYPE(bfloat)
