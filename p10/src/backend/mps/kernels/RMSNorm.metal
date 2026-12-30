// RMSNorm forward and backward Metal shaders.
//
// Forward: each threadgroup handles one row of the input, reduces the mean
// square across the normalized axis in FP32, computes rstd = rsqrt(ms + eps),
// and writes out = x * rstd * w (with optional weight) plus rstd.
//
// Backward:
//   - grad_input: single-pass register-cached shader for N <= 4096 and looped
//     variant for wider rows, computing
//       d_input = (d_y * w - x_hat * mean(d_y * w * x_hat)) * rstd
//     in FP32.
//   - grad_weight: coalesced 2D column-chunked reduction in FP32 computing
//       d_weight[j] = sum_m d_y[m, j] * x[m, j] * rstd[m]
//     with optional two-stage finalize for large row counts.

#include "common.h"
#include "utils.h"
#include <metal_common>
#include <metal_simdgroup>
#include <metal_stdlib>

using namespace metal;
using p10::metal::opmath_t;
using p10::metal::simdgroup_size;

struct RMSNormVecParams {
  float eps;
  float inv_n;
  uint axis_size;
  uint flags;  // bit 0: has_weight, bit 1: skip_rstd, bit 2: weight_offset_one (+1)
};

template <typename T>
inline void rms_unpack8_f32(uint4 raw, thread float4& a, thread float4& b);

template <>
inline void rms_unpack8_f32<half>(uint4 raw, thread float4& a, thread float4& b) {
  a = float4(as_type<half4>(raw.xy));
  b = float4(as_type<half4>(raw.zw));
}

template <>
inline void rms_unpack8_f32<bfloat>(uint4 raw, thread float4& a, thread float4& b) {
  a = float4(as_type<bfloat4>(raw.xy));
  b = float4(as_type<bfloat4>(raw.zw));
}

template <typename T>
inline uint4 rms_pack8_f32(float4 a, float4 b);

template <>
inline uint4 rms_pack8_f32<half>(float4 a, float4 b) {
  return uint4(as_type<uint2>(half4(a)), as_type<uint2>(half4(b)));
}

template <>
inline uint4 rms_pack8_f32<bfloat>(float4 a, float4 b) {
  return uint4(as_type<uint2>(bfloat4(a)), as_type<uint2>(bfloat4(b)));
}

template <typename T>
inline void rms_load8_f32(device const T* ptr, thread float4& a,
                          thread float4& b) {
  a = float4(static_cast<float>(ptr[0]), static_cast<float>(ptr[1]),
             static_cast<float>(ptr[2]), static_cast<float>(ptr[3]));
  b = float4(static_cast<float>(ptr[4]), static_cast<float>(ptr[5]),
             static_cast<float>(ptr[6]), static_cast<float>(ptr[7]));
}

template <>
inline void rms_load8_f32<half>(device const half* ptr, thread float4& a,
                                thread float4& b) {
  rms_unpack8_f32<half>(*reinterpret_cast<device const uint4*>(ptr), a, b);
}

template <>
inline void rms_load8_f32<bfloat>(device const bfloat* ptr, thread float4& a,
                                  thread float4& b) {
  rms_unpack8_f32<bfloat>(*reinterpret_cast<device const uint4*>(ptr), a, b);
}

template <>
inline void rms_load8_f32<float>(device const float* ptr, thread float4& a,
                                 thread float4& b) {
  device const float4* vp = reinterpret_cast<device const float4*>(ptr);
  a = vp[0];
  b = vp[1];
}

template <typename T>
inline void rms_store8_f32(device T* ptr, float4 a, float4 b) {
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
inline void rms_store8_f32<half>(device half* ptr, float4 a, float4 b) {
  *reinterpret_cast<device uint4*>(ptr) = rms_pack8_f32<half>(a, b);
}

template <>
inline void rms_store8_f32<bfloat>(device bfloat* ptr, float4 a, float4 b) {
  *reinterpret_cast<device uint4*>(ptr) = rms_pack8_f32<bfloat>(a, b);
}

template <>
inline void rms_store8_f32<float>(device float* ptr, float4 a, float4 b) {
  device float4* vp = reinterpret_cast<device float4*>(ptr);
  vp[0] = a;
  vp[1] = b;
}

// Single-barrier parallel simdgroup reduction (0 barriers when num_sg == 1).
inline float rms_tg_reduce_sum(float acc, uint lane, uint sgroup, uint num_sg,
                               threadgroup float* local_sums) {
  acc = simd_sum(acc);
  if (num_sg == 1u) {
    return acc;
  }
  if (lane == 0u) {
    local_sums[sgroup] = acc;
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  return simd_sum((lane < num_sg) ? local_sums[lane] : 0.0f);
}

// ---------------------------------------------------------------------------
// Specialized 128-bit coalesced RMSNorm forward / fused-add / backward bodies
// ---------------------------------------------------------------------------

// Primary template handles 16-bit float types (half, bfloat) via 128-bit uint4.
// Float32 is specialized below via 128-bit float4.
template <typename T>
struct RmsVecOps {
  static inline void fwd_1pass(
      device const T* x_row, device const T* w, device T* out_row,
      device float* rstd_out, constant RMSNormVecParams& p,
      uint gid, uint lid, uint lsize, uint lane, uint sgroup,
      threadgroup float* local_sums) {
    const uint num_sg = lsize >> 5u;
    const uint num_vec8 = p.axis_size >> 3u;
    device const uint4* x8 = reinterpret_cast<device const uint4*>(x_row);
    device const uint4* w8 = reinterpret_cast<device const uint4*>(w);
    device uint4* out8 = reinterpret_cast<device uint4*>(out_row);
    const bool use_w = (p.flags & 1u) != 0u;
    const bool has_w_off = (p.flags & 4u) != 0u;

    const bool ok0 = lid < num_vec8;
    float4 a0 = float4(0.0f), b0 = float4(0.0f);
    uint4 wraw0 = uint4(0u);
    float4 ss = float4(0.0f);
    if (ok0) {
      rms_unpack8_f32<T>(x8[lid], a0, b0);
      if (use_w) {
        wraw0 = w8[lid];
      }
      ss = fma(a0, a0, b0 * b0);
    }
    const float acc = rms_tg_reduce_sum(
        (ss.x + ss.y) + (ss.z + ss.w), lane, sgroup, num_sg, local_sums);
    const float inv = metal::rsqrt(acc * p.inv_n + p.eps);
    if (ok0) {
      a0 *= inv;
      b0 *= inv;
      if (use_w) {
        float4 wa, wb;
        rms_unpack8_f32<T>(wraw0, wa, wb);
        if (has_w_off) {
          wa += 1.0f;
          wb += 1.0f;
        }
        a0 *= wa;
        b0 *= wb;
      }
      out8[lid] = rms_pack8_f32<T>(a0, b0);
    }
    if ((p.flags & 2u) == 0u && sgroup == 0u && lane == 0u) {
      rstd_out[gid] = inv;
    }
  }

  static inline void fwd(
      device const T* x_row, device const T* w, device T* out_row,
      device float* rstd_out, constant RMSNormVecParams& p,
      uint gid, uint lid, uint lsize, uint lane, uint sgroup,
      threadgroup float* local_sums) {
    const uint num_sg = lsize >> 5u;
    const uint num_vec8 = p.axis_size >> 3u;
    device const uint4* x8 = reinterpret_cast<device const uint4*>(x_row);
    device const uint4* w8 = reinterpret_cast<device const uint4*>(w);
    device uint4* out8 = reinterpret_cast<device uint4*>(out_row);
    const bool use_w = (p.flags & 1u) != 0u;
    const bool has_w_off = (p.flags & 4u) != 0u;

    if (num_vec8 <= lsize) {
      const bool ok0 = lid < num_vec8;
      float4 a0 = float4(0.0f), b0 = float4(0.0f);
      uint4 wraw0 = uint4(0u);
      float4 ss = float4(0.0f);
      if (ok0) {
        rms_unpack8_f32<T>(x8[lid], a0, b0);
        if (use_w) {
          wraw0 = w8[lid];
        }
        ss = fma(a0, a0, b0 * b0);
      }
      const float acc = rms_tg_reduce_sum(
          (ss.x + ss.y) + (ss.z + ss.w), lane, sgroup, num_sg, local_sums);
      const float inv = metal::rsqrt(acc * p.inv_n + p.eps);
      if (ok0) {
        a0 *= inv;
        b0 *= inv;
        if (use_w) {
          float4 wa, wb;
          rms_unpack8_f32<T>(wraw0, wa, wb);
          if (has_w_off) {
            wa += 1.0f;
            wb += 1.0f;
          }
          a0 *= wa;
          b0 *= wb;
        }
        out8[lid] = rms_pack8_f32<T>(a0, b0);
      }
      if ((p.flags & 2u) == 0u && sgroup == 0u && lane == 0u) {
        rstd_out[gid] = inv;
      }
    } else {
      const uint v0 = lid;
      const uint v1 = lid + lsize;
      const bool ok0 = v0 < num_vec8;
      const bool ok1 = v1 < num_vec8;
      uint4 raw0 = uint4(0u), raw1 = uint4(0u);
      float4 ss = float4(0.0f);
      if (ok0) {
        raw0 = x8[v0];
        float4 a0, b0;
        rms_unpack8_f32<T>(raw0, a0, b0);
        ss = fma(a0, a0, fma(b0, b0, ss));
      }
      if (ok1) {
        raw1 = x8[v1];
        float4 a1, b1;
        rms_unpack8_f32<T>(raw1, a1, b1);
        ss = fma(a1, a1, fma(b1, b1, ss));
      }
      const float acc = rms_tg_reduce_sum(
          (ss.x + ss.y) + (ss.z + ss.w), lane, sgroup, num_sg, local_sums);
      const float inv = metal::rsqrt(acc * p.inv_n + p.eps);
      if (ok0) {
        float4 a0, b0;
        rms_unpack8_f32<T>(raw0, a0, b0);
        a0 *= inv;
        b0 *= inv;
        if (use_w) {
          float4 wa, wb;
          rms_unpack8_f32<T>(w8[v0], wa, wb);
          if (has_w_off) {
            wa += 1.0f;
            wb += 1.0f;
          }
          a0 *= wa;
          b0 *= wb;
        }
        out8[v0] = rms_pack8_f32<T>(a0, b0);
      }
      if (ok1) {
        float4 a1, b1;
        rms_unpack8_f32<T>(raw1, a1, b1);
        a1 *= inv;
        b1 *= inv;
        if (use_w) {
          float4 wa, wb;
          rms_unpack8_f32<T>(w8[v1], wa, wb);
          if (has_w_off) {
            wa += 1.0f;
            wb += 1.0f;
          }
          a1 *= wa;
          b1 *= wb;
        }
        out8[v1] = rms_pack8_f32<T>(a1, b1);
      }
      if ((p.flags & 2u) == 0u && sgroup == 0u && lane == 0u) {
        rstd_out[gid] = inv;
      }
    }
  }

  static inline void fused_add(
      device const T* x_row, device const T* r_row, device const T* w,
      device T* out_row, device T* upd_row, constant RMSNormVecParams& p,
      uint lid, uint lsize, uint lane, uint sgroup,
      threadgroup float* local_sums) {
    const uint num_sg = lsize >> 5u;
    const uint num_vec8 = p.axis_size >> 3u;
    device const uint4* x8 = reinterpret_cast<device const uint4*>(x_row);
    device const uint4* r8 = reinterpret_cast<device const uint4*>(r_row);
    device const uint4* w8 = reinterpret_cast<device const uint4*>(w);
    device uint4* out8 = reinterpret_cast<device uint4*>(out_row);
    device uint4* upd8 = reinterpret_cast<device uint4*>(upd_row);
    const bool use_w = (p.flags & 1u) != 0u;
    const float w_off = ((p.flags & 4u) != 0u) ? 1.0f : 0.0f;

    if (num_vec8 <= lsize) {
      const bool ok0 = lid < num_vec8;
      uint4 raw0 = uint4(0u);
      float4 ss = float4(0.0f);
      if (ok0) {
        float4 xa, xb, ra, rb;
        rms_unpack8_f32<T>(x8[lid], xa, xb);
        rms_unpack8_f32<T>(r8[lid], ra, rb);
        raw0 = rms_pack8_f32<T>(xa + ra, xb + rb);
        upd8[lid] = raw0;
        float4 sa, sb;
        rms_unpack8_f32<T>(raw0, sa, sb);
        ss = fma(sa, sa, sb * sb);
      }
      const float acc = rms_tg_reduce_sum(
          (ss.x + ss.y) + (ss.z + ss.w), lane, sgroup, num_sg, local_sums);
      const float inv = metal::rsqrt(acc * p.inv_n + p.eps);
      if (ok0) {
        float4 sa, sb;
        rms_unpack8_f32<T>(raw0, sa, sb);
        sa *= inv;
        sb *= inv;
        if (use_w) {
          float4 wa, wb;
          rms_unpack8_f32<T>(w8[lid], wa, wb);
          sa *= (wa + w_off);
          sb *= (wb + w_off);
        }
        out8[lid] = rms_pack8_f32<T>(sa, sb);
      }
    } else {
      const uint v0 = lid;
      const uint v1 = lid + lsize;
      const bool ok0 = v0 < num_vec8;
      const bool ok1 = v1 < num_vec8;
      uint4 raw0 = uint4(0u), raw1 = uint4(0u);
      float4 ss = float4(0.0f);
      if (ok0) {
        float4 xa, xb, ra, rb;
        rms_unpack8_f32<T>(x8[v0], xa, xb);
        rms_unpack8_f32<T>(r8[v0], ra, rb);
        raw0 = rms_pack8_f32<T>(xa + ra, xb + rb);
        upd8[v0] = raw0;
        float4 sa, sb;
        rms_unpack8_f32<T>(raw0, sa, sb);
        ss = fma(sa, sa, fma(sb, sb, ss));
      }
      if (ok1) {
        float4 xa, xb, ra, rb;
        rms_unpack8_f32<T>(x8[v1], xa, xb);
        rms_unpack8_f32<T>(r8[v1], ra, rb);
        raw1 = rms_pack8_f32<T>(xa + ra, xb + rb);
        upd8[v1] = raw1;
        float4 sa, sb;
        rms_unpack8_f32<T>(raw1, sa, sb);
        ss = fma(sa, sa, fma(sb, sb, ss));
      }
      const float acc = rms_tg_reduce_sum(
          (ss.x + ss.y) + (ss.z + ss.w), lane, sgroup, num_sg, local_sums);
      const float inv = metal::rsqrt(acc * p.inv_n + p.eps);
      if (ok0) {
        float4 sa, sb;
        rms_unpack8_f32<T>(raw0, sa, sb);
        sa *= inv;
        sb *= inv;
        if (use_w) {
          float4 wa, wb;
          rms_unpack8_f32<T>(w8[v0], wa, wb);
          sa *= (wa + w_off);
          sb *= (wb + w_off);
        }
        out8[v0] = rms_pack8_f32<T>(sa, sb);
      }
      if (ok1) {
        float4 sa, sb;
        rms_unpack8_f32<T>(raw1, sa, sb);
        sa *= inv;
        sb *= inv;
        if (use_w) {
          float4 wa, wb;
          rms_unpack8_f32<T>(w8[v1], wa, wb);
          sa *= (wa + w_off);
          sb *= (wb + w_off);
        }
        out8[v1] = rms_pack8_f32<T>(sa, sb);
      }
    }
  }

  static inline void bwd_input(
      device T* dx_row, device const T* dy_row, device const T* x_row,
      device const T* w, float inv, uint axis_size, bool use_w, uint lid,
      uint lsize, uint lane, uint sgroup, threadgroup float* local_sums) {
    const uint num_sg = lsize >> 5u;
    const uint num_vec8 = axis_size >> 3u;
    device const uint4* x8 = reinterpret_cast<device const uint4*>(x_row);
    device const uint4* dy8 = reinterpret_cast<device const uint4*>(dy_row);
    device const uint4* w8 = reinterpret_cast<device const uint4*>(w);
    device uint4* dx8 = reinterpret_cast<device uint4*>(dx_row);
    const float inv_n = 1.0f / static_cast<float>(axis_size);

    if (num_vec8 <= lsize) {
      const bool ok0 = lid < num_vec8;
      float4 xha = float4(0.0f), xhb = float4(0.0f);
      float4 dywa = float4(0.0f), dywb = float4(0.0f);
      float4 dot4 = float4(0.0f);
      if (ok0) {
        rms_unpack8_f32<T>(x8[lid], xha, xhb);
        xha *= inv;
        xhb *= inv;
        rms_unpack8_f32<T>(dy8[lid], dywa, dywb);
        if (use_w) {
          float4 wa, wb;
          rms_unpack8_f32<T>(w8[lid], wa, wb);
          dywa *= wa;
          dywb *= wb;
        }
        dot4 = fma(dywa, xha, dywb * xhb);
      }
      const float mean_dot = rms_tg_reduce_sum(
          (dot4.x + dot4.y) + (dot4.z + dot4.w), lane, sgroup, num_sg,
          local_sums) * inv_n;
      if (ok0) {
        dx8[lid] = rms_pack8_f32<T>((dywa - xha * mean_dot) * inv,
                                    (dywb - xhb * mean_dot) * inv);
      }
    } else {
      const uint v0 = lid;
      const uint v1 = lid + lsize;
      const bool ok0 = v0 < num_vec8;
      const bool ok1 = v1 < num_vec8;
      float4 xh0a = float4(0.0f), xh0b = float4(0.0f);
      float4 dyw0a = float4(0.0f), dyw0b = float4(0.0f);
      float4 xh1a = float4(0.0f), xh1b = float4(0.0f);
      float4 dyw1a = float4(0.0f), dyw1b = float4(0.0f);
      float4 dot4 = float4(0.0f);
      if (ok0) {
        rms_unpack8_f32<T>(x8[v0], xh0a, xh0b);
        xh0a *= inv;
        xh0b *= inv;
        rms_unpack8_f32<T>(dy8[v0], dyw0a, dyw0b);
        if (use_w) {
          float4 wa, wb;
          rms_unpack8_f32<T>(w8[v0], wa, wb);
          dyw0a *= wa;
          dyw0b *= wb;
        }
        dot4 = fma(dyw0a, xh0a, fma(dyw0b, xh0b, dot4));
      }
      if (ok1) {
        rms_unpack8_f32<T>(x8[v1], xh1a, xh1b);
        xh1a *= inv;
        xh1b *= inv;
        rms_unpack8_f32<T>(dy8[v1], dyw1a, dyw1b);
        if (use_w) {
          float4 wa, wb;
          rms_unpack8_f32<T>(w8[v1], wa, wb);
          dyw1a *= wa;
          dyw1b *= wb;
        }
        dot4 = fma(dyw1a, xh1a, fma(dyw1b, xh1b, dot4));
      }
      const float mean_dot = rms_tg_reduce_sum(
          (dot4.x + dot4.y) + (dot4.z + dot4.w), lane, sgroup, num_sg,
          local_sums) * inv_n;
      if (ok0) {
        dx8[v0] = rms_pack8_f32<T>((dyw0a - xh0a * mean_dot) * inv,
                                   (dyw0b - xh0b * mean_dot) * inv);
      }
      if (ok1) {
        dx8[v1] = rms_pack8_f32<T>((dyw1a - xh1a * mean_dot) * inv,
                                   (dyw1b - xh1b * mean_dot) * inv);
      }
    }
  }
};

template <>
struct RmsVecOps<float> {
  static inline void fwd_1pass(
      device const float* x_row, device const float* w, device float* out_row,
      device float* rstd_out, constant RMSNormVecParams& p,
      uint gid, uint lid, uint lsize, uint lane, uint sgroup,
      threadgroup float* local_sums) {
    const uint num_sg = lsize >> 5u;
    const uint num_vec4 = p.axis_size >> 2u;
    device const float4* x4 = reinterpret_cast<device const float4*>(x_row);
    device const float4* w4 = reinterpret_cast<device const float4*>(w);
    device float4* out4 = reinterpret_cast<device float4*>(out_row);
    const bool use_w = (p.flags & 1u) != 0u;
    const bool has_w_off = (p.flags & 4u) != 0u;

    const bool ok0 = lid < num_vec4;
    const float4 x0 = ok0 ? x4[lid] : float4(0.0f);
    const float4 w0 = (ok0 && use_w) ? w4[lid] : float4(1.0f);
    const float4 ss = x0 * x0;
    const float acc = rms_tg_reduce_sum(
        (ss.x + ss.y) + (ss.z + ss.w), lane, sgroup, num_sg, local_sums);
    const float inv = metal::rsqrt(acc * p.inv_n + p.eps);
    if (ok0) {
      float4 o0 = x0 * inv;
      if (use_w) {
        o0 *= has_w_off ? (w0 + 1.0f) : w0;
      }
      out4[lid] = o0;
    }
    if ((p.flags & 2u) == 0u && sgroup == 0u && lane == 0u) {
      rstd_out[gid] = inv;
    }
  }

  static inline void fwd(
      device const float* x_row, device const float* w, device float* out_row,
      device float* rstd_out, constant RMSNormVecParams& p,
      uint gid, uint lid, uint lsize, uint lane, uint sgroup,
      threadgroup float* local_sums) {
    const uint num_sg = lsize >> 5u;
    const uint num_vec4 = p.axis_size >> 2u;
    device const float4* x4 = reinterpret_cast<device const float4*>(x_row);
    device const float4* w4 = reinterpret_cast<device const float4*>(w);
    device float4* out4 = reinterpret_cast<device float4*>(out_row);
    const bool use_w = (p.flags & 1u) != 0u;
    const bool has_w_off = (p.flags & 4u) != 0u;

    if (num_vec4 <= lsize) {
      const bool ok0 = lid < num_vec4;
      const float4 x0 = ok0 ? x4[lid] : float4(0.0f);
      const float4 w0 = (ok0 && use_w) ? w4[lid] : float4(1.0f);
      const float4 ss = x0 * x0;
      const float acc = rms_tg_reduce_sum(
          (ss.x + ss.y) + (ss.z + ss.w), lane, sgroup, num_sg, local_sums);
      const float inv = metal::rsqrt(acc * p.inv_n + p.eps);
      if (ok0) {
        float4 o0 = x0 * inv;
        if (use_w) {
          o0 *= has_w_off ? (w0 + 1.0f) : w0;
        }
        out4[lid] = o0;
      }
      if ((p.flags & 2u) == 0u && sgroup == 0u && lane == 0u) {
        rstd_out[gid] = inv;
      }
    } else if (num_vec4 <= lsize * 2u) {
      const uint v0 = lid;
      const uint v1 = lid + lsize;
      const bool ok0 = v0 < num_vec4;
      const bool ok1 = v1 < num_vec4;
      const float4 x0 = ok0 ? x4[v0] : float4(0.0f);
      const float4 x1 = ok1 ? x4[v1] : float4(0.0f);
      const float4 ss = fma(x1, x1, x0 * x0);
      const float acc = rms_tg_reduce_sum(
          (ss.x + ss.y) + (ss.z + ss.w), lane, sgroup, num_sg, local_sums);
      const float inv = metal::rsqrt(acc * p.inv_n + p.eps);
      if (ok0) {
        float4 o0 = x0 * inv;
        if (use_w) {
          const float4 w0 = w4[v0];
          o0 *= has_w_off ? (w0 + 1.0f) : w0;
        }
        out4[v0] = o0;
      }
      if (ok1) {
        float4 o1 = x1 * inv;
        if (use_w) {
          const float4 w1 = w4[v1];
          o1 *= has_w_off ? (w1 + 1.0f) : w1;
        }
        out4[v1] = o1;
      }
      if ((p.flags & 2u) == 0u && sgroup == 0u && lane == 0u) {
        rstd_out[gid] = inv;
      }
    } else {
      float4 xv[4];
      float4 ss = float4(0.0f);
#pragma unroll
      for (uint k = 0u; k < 4u; ++k) {
        const uint v = lid + k * lsize;
        if (v < num_vec4) {
          xv[k] = x4[v];
          ss = fma(xv[k], xv[k], ss);
        } else {
          xv[k] = float4(0.0f);
        }
      }
      const float acc = rms_tg_reduce_sum(
          (ss.x + ss.y) + (ss.z + ss.w), lane, sgroup, num_sg, local_sums);
      const float inv = metal::rsqrt(acc * p.inv_n + p.eps);
#pragma unroll
      for (uint k = 0u; k < 4u; ++k) {
        const uint v = lid + k * lsize;
        if (v < num_vec4) {
          float4 o = xv[k] * inv;
          if (use_w) {
            const float4 wk = w4[v];
            o *= has_w_off ? (wk + 1.0f) : wk;
          }
          out4[v] = o;
        }
      }
      if ((p.flags & 2u) == 0u && sgroup == 0u && lane == 0u) {
        rstd_out[gid] = inv;
      }
    }
  }

  static inline void fused_add(
      device const float* x_row, device const float* r_row,
      device const float* w, device float* out_row, device float* upd_row,
      constant RMSNormVecParams& p, uint lid, uint lsize, uint lane,
      uint sgroup, threadgroup float* local_sums) {
    const uint num_sg = lsize >> 5u;
    const uint num_vec4 = p.axis_size >> 2u;
    device const float4* x4 = reinterpret_cast<device const float4*>(x_row);
    device const float4* r4 = reinterpret_cast<device const float4*>(r_row);
    device const float4* w4 = reinterpret_cast<device const float4*>(w);
    device float4* out4 = reinterpret_cast<device float4*>(out_row);
    device float4* upd4 = reinterpret_cast<device float4*>(upd_row);
    const bool use_w = (p.flags & 1u) != 0u;
    const float w_off = ((p.flags & 4u) != 0u) ? 1.0f : 0.0f;

    if (num_vec4 <= lsize) {
      const bool ok0 = lid < num_vec4;
      float4 s0 = float4(0.0f);
      if (ok0) {
        s0 = x4[lid] + r4[lid];
        upd4[lid] = s0;
      }
      const float4 ss = s0 * s0;
      const float acc = rms_tg_reduce_sum(
          (ss.x + ss.y) + (ss.z + ss.w), lane, sgroup, num_sg, local_sums);
      const float inv = metal::rsqrt(acc * p.inv_n + p.eps);
      if (ok0) {
        float4 o0 = s0 * inv;
        if (use_w) {
          o0 *= (w4[lid] + w_off);
        }
        out4[lid] = o0;
      }
    } else {
      float4 sv[4];
      float4 ss = float4(0.0f);
#pragma unroll
      for (uint k = 0u; k < 4u; ++k) {
        const uint v = lid + k * lsize;
        if (v < num_vec4) {
          sv[k] = x4[v] + r4[v];
          upd4[v] = sv[k];
          ss = fma(sv[k], sv[k], ss);
        } else {
          sv[k] = float4(0.0f);
        }
      }
      const float acc = rms_tg_reduce_sum(
          (ss.x + ss.y) + (ss.z + ss.w), lane, sgroup, num_sg, local_sums);
      const float inv = metal::rsqrt(acc * p.inv_n + p.eps);
#pragma unroll
      for (uint k = 0u; k < 4u; ++k) {
        const uint v = lid + k * lsize;
        if (v < num_vec4) {
          float4 o = sv[k] * inv;
          if (use_w) {
            o *= (w4[v] + w_off);
          }
          out4[v] = o;
        }
      }
    }
  }

  static inline void bwd_input(
      device float* dx_row, device const float* dy_row,
      device const float* x_row, device const float* w,
      float inv, uint axis_size, bool use_w, uint lid, uint lsize,
      uint lane, uint sgroup, threadgroup float* local_sums) {
    const uint num_sg = lsize >> 5u;
    const uint num_vec4 = axis_size >> 2u;
    device const float4* x4 = reinterpret_cast<device const float4*>(x_row);
    device const float4* dy4 = reinterpret_cast<device const float4*>(dy_row);
    device const float4* w4 = reinterpret_cast<device const float4*>(w);
    device float4* dx4 = reinterpret_cast<device float4*>(dx_row);
    const float inv_n = 1.0f / static_cast<float>(axis_size);

    if (num_vec4 <= lsize) {
      const bool ok0 = lid < num_vec4;
      float4 xh0 = float4(0.0f), dyw0 = float4(0.0f);
      if (ok0) {
        xh0 = x4[lid] * inv;
        dyw0 = use_w ? (dy4[lid] * w4[lid]) : dy4[lid];
      }
      const float4 dot4 = dyw0 * xh0;
      const float mean_dot = rms_tg_reduce_sum(
          (dot4.x + dot4.y) + (dot4.z + dot4.w), lane, sgroup, num_sg,
          local_sums) * inv_n;
      if (ok0) {
        dx4[lid] = (dyw0 - xh0 * mean_dot) * inv;
      }
    } else {
      float4 xh[4], dyw[4];
      float4 dot4 = float4(0.0f);
#pragma unroll
      for (uint k = 0u; k < 4u; ++k) {
        const uint v = lid + k * lsize;
        if (v < num_vec4) {
          xh[k] = x4[v] * inv;
          dyw[k] = use_w ? (dy4[v] * w4[v]) : dy4[v];
          dot4 = fma(dyw[k], xh[k], dot4);
        } else {
          xh[k] = float4(0.0f);
          dyw[k] = float4(0.0f);
        }
      }
      const float mean_dot = rms_tg_reduce_sum(
          (dot4.x + dot4.y) + (dot4.z + dot4.w), lane, sgroup, num_sg,
          local_sums) * inv_n;
#pragma unroll
      for (uint k = 0u; k < 4u; ++k) {
        const uint v = lid + k * lsize;
        if (v < num_vec4) {
          dx4[v] = (dyw[k] - xh[k] * mean_dot) * inv;
        }
      }
    }
  }
};

template <typename T>
inline T rms_norm_apply(T x, opmath_t<T> inv, T w, bool has_weight,
                        float w_offset = 0.0f) {
  using op_T = opmath_t<T>;
  op_T val = static_cast<op_T>(x) * inv;
  if (has_weight) {
    val *= (static_cast<op_T>(w) + static_cast<op_T>(w_offset));
  }
  return static_cast<T>(val);
}

// ---------------------------------------------------------------------------
// Forward (vectorized 128-bit single-read, scalar single-pass, and looped)
// ---------------------------------------------------------------------------

// Dedicated minimal-register 128-bit single-pass RMSNorm for rows fitting
// within one vector per thread (N <= 2048 FP32, N <= 4096 FP16/BF16).
// Keeps only one 16-byte register vector live across the single reduction
// barrier to maximize threadgroup occupancy.
template <typename T>
[[kernel]] void rms_single_row_1pass(
    device const T* x [[buffer(0)]],
    device const T* w [[buffer(1)]],
    device T* out [[buffer(2)]],
    device float* rstd_out [[buffer(3)]],
    constant RMSNormVecParams& p [[buffer(4)]],
    uint gid [[threadgroup_position_in_grid]],
    uint lid [[thread_position_in_threadgroup]],
    uint lsize [[threads_per_threadgroup]],
    uint simd_lane_id [[thread_index_in_simdgroup]],
    uint simd_group_id [[simdgroup_index_in_threadgroup]]) {
  threadgroup float local_sums[simdgroup_size];
  const ulong row_off = ulong(gid) * ulong(p.axis_size);
  RmsVecOps<T>::fwd_1pass(x + row_off, w, out + row_off, rstd_out, p, gid, lid,
                          lsize, simd_lane_id, simd_group_id, local_sums);
}

// Vectorized 128-bit single-read RMSNorm for aligned rows (N <= 8192).
// Uses contiguous float4 (FP32) or uint4 (FP16/BF16) loads with raw packed
// register caching and single-barrier parallel simd_sum reduction.
template <typename T>
[[kernel]] void rms_single_row_vec16(
    device const T* x [[buffer(0)]],
    device const T* w [[buffer(1)]],
    device T* out [[buffer(2)]],
    device float* rstd_out [[buffer(3)]],
    constant RMSNormVecParams& p [[buffer(4)]],
    uint gid [[threadgroup_position_in_grid]],
    uint lid [[thread_position_in_threadgroup]],
    uint lsize [[threads_per_threadgroup]],
    uint simd_lane_id [[thread_index_in_simdgroup]],
    uint simd_group_id [[simdgroup_index_in_threadgroup]]) {
  threadgroup float local_sums[simdgroup_size];
  const ulong row_off = ulong(gid) * ulong(p.axis_size);
  RmsVecOps<T>::fwd(x + row_off, w, out + row_off, rstd_out, p, gid, lid, lsize,
                    simd_lane_id, simd_group_id, local_sums);
}

template <typename T>
[[kernel]] void rms_single_row(
    device const T* x [[buffer(0)]],
    device const T* w [[buffer(1)]],
    device T* out [[buffer(2)]],
    device float* rstd_out [[buffer(3)]],
    constant float& eps [[buffer(4)]],
    constant uint& axis_size [[buffer(5)]],
    constant uint& has_weight [[buffer(6)]],
    uint gid [[threadgroup_position_in_grid]],
    uint lid [[thread_position_in_threadgroup]],
    uint simd_lane_id [[thread_index_in_simdgroup]],
    uint simd_group_id [[simdgroup_index_in_threadgroup]]) {
  constexpr uint N_READS = 4;

  threadgroup float local_inv_mean[1];
  threadgroup float local_sums[simdgroup_size];

  const ulong row_off = ulong(gid) * ulong(axis_size);
  const uint base = lid * N_READS;
  device const T* x_ptr = x + row_off + base;
  device const T* w_ptr = w + base;

  float x_reg[N_READS];
  float acc = 0.0f;
  if (base + N_READS <= axis_size) {
    for (uint i = 0; i < N_READS; ++i) {
      const float xi = static_cast<float>(x_ptr[i]);
      x_reg[i] = xi;
      acc = fma(xi, xi, acc);
    }
  } else {
    for (uint i = 0; i < N_READS; ++i) {
      if (base + i < axis_size) {
        const float xi = static_cast<float>(x_ptr[i]);
        x_reg[i] = xi;
        acc = fma(xi, xi, acc);
      } else {
        x_reg[i] = 0.0f;
      }
    }
  }

  acc = simd_sum(acc);
  if (simd_group_id == 0) {
    local_sums[simd_lane_id] = 0.0f;
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);

  if (simd_lane_id == 0) {
    local_sums[simd_group_id] = acc;
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);

  if (simd_group_id == 0) {
    acc = simd_sum(local_sums[simd_lane_id]);
    if (simd_lane_id == 0) {
      local_inv_mean[0] =
          metal::precise::rsqrt(acc / static_cast<float>(axis_size) + eps);
    }
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);

  const float inv = local_inv_mean[0];
  const bool use_w = (has_weight & 1u) != 0u;
  const float w_off = ((has_weight & 4u) != 0u) ? 1.0f : 0.0f;
  device T* out_ptr = out + row_off + base;
  if (base + N_READS <= axis_size) {
    for (uint i = 0; i < N_READS; ++i) {
      float v = x_reg[i] * inv;
      if (use_w) {
        v *= (static_cast<float>(w_ptr[i]) + w_off);
      }
      out_ptr[i] = static_cast<T>(v);
    }
  } else {
    for (uint i = 0; i < N_READS; ++i) {
      if (base + i < axis_size) {
        float v = x_reg[i] * inv;
        if (use_w) {
          v *= (static_cast<float>(w_ptr[i]) + w_off);
        }
        out_ptr[i] = static_cast<T>(v);
      }
    }
  }

  if ((has_weight & 2u) == 0u && simd_group_id == 0 && simd_lane_id == 0) {
    rstd_out[gid] = inv;
  }
}

template <typename T>
[[kernel]] void rms_looped(
    device const T* x [[buffer(0)]],
    device const T* w [[buffer(1)]],
    device T* out [[buffer(2)]],
    device float* rstd_out [[buffer(3)]],
    constant float& eps [[buffer(4)]],
    constant uint& axis_size [[buffer(5)]],
    constant uint& has_weight [[buffer(6)]],
    uint gid [[threadgroup_position_in_grid]],
    uint lid [[thread_position_in_threadgroup]],
    uint lsize [[threads_per_threadgroup]],
    uint simd_lane_id [[thread_index_in_simdgroup]],
    uint simd_group_id [[simdgroup_index_in_threadgroup]]) {
  constexpr uint N_READS = 4;
  threadgroup float local_inv_mean[1];
  threadgroup float local_sums[simdgroup_size];

  const ulong row_off = ulong(gid) * ulong(axis_size);
  device const T* x_row = x + row_off;

  float acc = 0.0f;
  for (uint r = 0; r < axis_size; r += lsize * N_READS) {
    const uint base = r + lid * N_READS;
    if (base + N_READS <= axis_size) {
      for (uint i = 0; i < N_READS; ++i) {
        const float xi = static_cast<float>(x_row[base + i]);
        acc = fma(xi, xi, acc);
      }
    } else {
      for (uint i = 0; i < N_READS; ++i) {
        if (base + i < axis_size) {
          const float xi = static_cast<float>(x_row[base + i]);
          acc = fma(xi, xi, acc);
        }
      }
    }
  }

  acc = simd_sum(acc);
  if (simd_group_id == 0) {
    local_sums[simd_lane_id] = 0.0f;
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);

  if (simd_lane_id == 0) {
    local_sums[simd_group_id] = acc;
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);

  if (simd_group_id == 0) {
    acc = simd_sum(local_sums[simd_lane_id]);
    if (simd_lane_id == 0) {
      local_inv_mean[0] =
          metal::precise::rsqrt(acc / static_cast<float>(axis_size) + eps);
    }
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);

  const float inv = local_inv_mean[0];
  const bool use_w = (has_weight & 1u) != 0u;
  const float w_off = ((has_weight & 4u) != 0u) ? 1.0f : 0.0f;
  device T* out_row = out + row_off;
  for (uint r = 0; r < axis_size; r += lsize * N_READS) {
    const uint base = r + lid * N_READS;
    if (base + N_READS <= axis_size) {
      for (uint i = 0; i < N_READS; ++i) {
        out_row[base + i] = rms_norm_apply(
            x_row[base + i], inv, use_w ? w[base + i] : T(1), use_w, w_off);
      }
    } else {
      for (uint i = 0; i < N_READS; ++i) {
        if (base + i < axis_size) {
          out_row[base + i] = rms_norm_apply(
              x_row[base + i], inv, use_w ? w[base + i] : T(1), use_w, w_off);
        }
      }
    }
  }

  if ((has_weight & 2u) == 0u && simd_group_id == 0 && simd_lane_id == 0) {
    rstd_out[gid] = inv;
  }
}

// ---------------------------------------------------------------------------
// Single-pass Fused Residual-Add + RMSNorm (standard & Gemma +1 offset weight)
//
// Computes updated_residual = T(x + residual) and out = rms_norm(updated_residual)
// in one kernel launch with a single read of x and residual.
// ---------------------------------------------------------------------------

template <typename T>
[[kernel]] void fused_add_rms_single_row_vec16(
    device const T* x [[buffer(0)]],
    device const T* residual [[buffer(1)]],
    device const T* w [[buffer(2)]],
    device T* out [[buffer(3)]],
    device T* updated_residual [[buffer(4)]],
    constant RMSNormVecParams& p [[buffer(5)]],
    uint gid [[threadgroup_position_in_grid]],
    uint lid [[thread_position_in_threadgroup]],
    uint lsize [[threads_per_threadgroup]],
    uint simd_lane_id [[thread_index_in_simdgroup]],
    uint simd_group_id [[simdgroup_index_in_threadgroup]]) {
  threadgroup float local_sums[simdgroup_size];
  const ulong row_off = ulong(gid) * ulong(p.axis_size);
  RmsVecOps<T>::fused_add(x + row_off, residual + row_off, w, out + row_off,
                          updated_residual + row_off, p, lid, lsize,
                          simd_lane_id, simd_group_id, local_sums);
}

template <typename T>
[[kernel]] void fused_add_rms_single_row(
    device const T* x [[buffer(0)]],
    device const T* residual [[buffer(1)]],
    device const T* w [[buffer(2)]],
    device T* out [[buffer(3)]],
    device T* updated_residual [[buffer(4)]],
    constant RMSNormVecParams& p [[buffer(5)]],
    uint gid [[threadgroup_position_in_grid]],
    uint lid [[thread_position_in_threadgroup]],
    uint simd_lane_id [[thread_index_in_simdgroup]],
    uint simd_group_id [[simdgroup_index_in_threadgroup]]) {
  constexpr uint N_READS = 4;

  threadgroup float local_inv_mean[1];
  threadgroup float local_sums[simdgroup_size];

  const uint axis_size = p.axis_size;
  const ulong row_off = ulong(gid) * ulong(axis_size);
  const uint base = lid * N_READS;
  device const T* x_ptr = x + row_off + base;
  device const T* r_ptr = residual + row_off + base;
  device const T* w_ptr = w + base;
  device T* upd_ptr = updated_residual + row_off + base;

  float s_reg[N_READS];
  float acc = 0.0f;
  if (base + N_READS <= axis_size) {
    for (uint i = 0; i < N_READS; ++i) {
      const T si_t = static_cast<T>(static_cast<float>(x_ptr[i]) +
                                    static_cast<float>(r_ptr[i]));
      upd_ptr[i] = si_t;
      const float si = static_cast<float>(si_t);
      s_reg[i] = si;
      acc = fma(si, si, acc);
    }
  } else {
    for (uint i = 0; i < N_READS; ++i) {
      if (base + i < axis_size) {
        const T si_t = static_cast<T>(static_cast<float>(x_ptr[i]) +
                                      static_cast<float>(r_ptr[i]));
        upd_ptr[i] = si_t;
        const float si = static_cast<float>(si_t);
        s_reg[i] = si;
        acc = fma(si, si, acc);
      } else {
        s_reg[i] = 0.0f;
      }
    }
  }

  acc = simd_sum(acc);
  if (simd_group_id == 0) {
    local_sums[simd_lane_id] = 0.0f;
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);

  if (simd_lane_id == 0) {
    local_sums[simd_group_id] = acc;
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);

  if (simd_group_id == 0) {
    acc = simd_sum(local_sums[simd_lane_id]);
    if (simd_lane_id == 0) {
      local_inv_mean[0] = metal::precise::rsqrt(acc * p.inv_n + p.eps);
    }
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);

  const float inv = local_inv_mean[0];
  const bool use_w = (p.flags & 1u) != 0u;
  const float w_off = ((p.flags & 4u) != 0u) ? 1.0f : 0.0f;
  device T* out_ptr = out + row_off + base;
  if (base + N_READS <= axis_size) {
    for (uint i = 0; i < N_READS; ++i) {
      float v = s_reg[i] * inv;
      if (use_w) {
        v *= (static_cast<float>(w_ptr[i]) + w_off);
      }
      out_ptr[i] = static_cast<T>(v);
    }
  } else {
    for (uint i = 0; i < N_READS; ++i) {
      if (base + i < axis_size) {
        float v = s_reg[i] * inv;
        if (use_w) {
          v *= (static_cast<float>(w_ptr[i]) + w_off);
        }
        out_ptr[i] = static_cast<T>(v);
      }
    }
  }
}

template <typename T>
[[kernel]] void fused_add_rms_looped(
    device const T* x [[buffer(0)]],
    device const T* residual [[buffer(1)]],
    device const T* w [[buffer(2)]],
    device T* out [[buffer(3)]],
    device T* updated_residual [[buffer(4)]],
    constant RMSNormVecParams& p [[buffer(5)]],
    uint gid [[threadgroup_position_in_grid]],
    uint lid [[thread_position_in_threadgroup]],
    uint lsize [[threads_per_threadgroup]],
    uint simd_lane_id [[thread_index_in_simdgroup]],
    uint simd_group_id [[simdgroup_index_in_threadgroup]]) {
  constexpr uint N_READS = 4;
  threadgroup float local_inv_mean[1];
  threadgroup float local_sums[simdgroup_size];

  const uint axis_size = p.axis_size;
  const ulong row_off = ulong(gid) * ulong(axis_size);
  device const T* x_row = x + row_off;
  device const T* r_row = residual + row_off;
  device T* upd_row = updated_residual + row_off;

  float acc = 0.0f;
  for (uint r = 0; r < axis_size; r += lsize * N_READS) {
    const uint base = r + lid * N_READS;
    if (base + N_READS <= axis_size) {
      for (uint i = 0; i < N_READS; ++i) {
        const T si_t = static_cast<T>(static_cast<float>(x_row[base + i]) +
                                      static_cast<float>(r_row[base + i]));
        upd_row[base + i] = si_t;
        const float si = static_cast<float>(si_t);
        acc = fma(si, si, acc);
      }
    } else {
      for (uint i = 0; i < N_READS; ++i) {
        if (base + i < axis_size) {
          const T si_t = static_cast<T>(static_cast<float>(x_row[base + i]) +
                                        static_cast<float>(r_row[base + i]));
          upd_row[base + i] = si_t;
          const float si = static_cast<float>(si_t);
          acc = fma(si, si, acc);
        }
      }
    }
  }

  acc = simd_sum(acc);
  if (simd_group_id == 0) {
    local_sums[simd_lane_id] = 0.0f;
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);

  if (simd_lane_id == 0) {
    local_sums[simd_group_id] = acc;
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);

  if (simd_group_id == 0) {
    acc = simd_sum(local_sums[simd_lane_id]);
    if (simd_lane_id == 0) {
      local_inv_mean[0] = metal::precise::rsqrt(acc * p.inv_n + p.eps);
    }
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);

  const float inv = local_inv_mean[0];
  const bool use_w = (p.flags & 1u) != 0u;
  const float w_off = ((p.flags & 4u) != 0u) ? 1.0f : 0.0f;
  device T* out_row = out + row_off;
  for (uint r = 0; r < axis_size; r += lsize * N_READS) {
    const uint base = r + lid * N_READS;
    if (base + N_READS <= axis_size) {
      for (uint i = 0; i < N_READS; ++i) {
        out_row[base + i] = rms_norm_apply(
            upd_row[base + i], inv, use_w ? w[base + i] : T(1), use_w, w_off);
      }
    } else {
      for (uint i = 0; i < N_READS; ++i) {
        if (base + i < axis_size) {
          out_row[base + i] = rms_norm_apply(
              upd_row[base + i], inv, use_w ? w[base + i] : T(1), use_w, w_off);
        }
      }
    }
  }
}

// ---------------------------------------------------------------------------
// Backward grad_input (single-pass and looped)
//   x_hat = x * rstd
//   d_input = (d_y * w - x_hat * mean(d_y * w * x_hat)) * rstd
// ---------------------------------------------------------------------------

// Vectorized 128-bit single-read backward grad_input for aligned rows
// (N <= 8192) with single-barrier parallel simd_sum reduction.
template <typename T>
[[kernel]] void rms_bwd_input_single_row_vec16(
    device T* d_in [[buffer(0)]],
    device const T* d_out [[buffer(1)]],
    device const T* x [[buffer(2)]],
    device const T* w [[buffer(3)]],
    device const float* rstd [[buffer(4)]],
    constant uint& axis_size [[buffer(5)]],
    constant uint& has_weight [[buffer(6)]],
    uint gid [[threadgroup_position_in_grid]],
    uint lid [[thread_position_in_threadgroup]],
    uint lsize [[threads_per_threadgroup]],
    uint simd_lane_id [[thread_index_in_simdgroup]],
    uint simd_group_id [[simdgroup_index_in_threadgroup]]) {
  threadgroup float local_sums[simdgroup_size];
  const ulong row_off = ulong(gid) * ulong(axis_size);
  RmsVecOps<T>::bwd_input(d_in + row_off, d_out + row_off, x + row_off, w,
                          rstd[gid], axis_size, has_weight != 0u, lid, lsize,
                          simd_lane_id, simd_group_id, local_sums);
}

template <typename T>
[[kernel]] void rms_bwd_input_single_row(
    device T* d_in [[buffer(0)]],
    device const T* d_out [[buffer(1)]],
    device const T* x [[buffer(2)]],
    device const T* w [[buffer(3)]],
    device const float* rstd [[buffer(4)]],
    constant uint& axis_size [[buffer(5)]],
    constant uint& has_weight [[buffer(6)]],
    uint gid [[threadgroup_position_in_grid]],
    uint lid [[thread_position_in_threadgroup]],
    uint simd_lane_id [[thread_index_in_simdgroup]],
    uint simd_group_id [[simdgroup_index_in_threadgroup]]) {
  constexpr uint N_READS = 4;
  threadgroup float local_mean_dot[1];
  threadgroup float local_sums[simdgroup_size];

  const ulong row_off = ulong(gid) * ulong(axis_size);
  const uint base = lid * N_READS;
  const float inv = rstd[gid];
  const bool use_w = has_weight != 0u;

  device const T* x_ptr = x + row_off + base;
  device const T* dy_ptr = d_out + row_off + base;
  device const T* w_ptr = w + base;

  float xh_reg[N_READS];
  float dyw_reg[N_READS];
  float acc = 0.0f;
  if (base + N_READS <= axis_size) {
    for (uint i = 0; i < N_READS; ++i) {
      const float xh = static_cast<float>(x_ptr[i]) * inv;
      const float wi = use_w ? static_cast<float>(w_ptr[i]) : 1.0f;
      const float dyw = static_cast<float>(dy_ptr[i]) * wi;
      xh_reg[i] = xh;
      dyw_reg[i] = dyw;
      acc = fma(dyw, xh, acc);
    }
  } else {
    for (uint i = 0; i < N_READS; ++i) {
      if (base + i < axis_size) {
        const float xh = static_cast<float>(x_ptr[i]) * inv;
        const float wi = use_w ? static_cast<float>(w_ptr[i]) : 1.0f;
        const float dyw = static_cast<float>(dy_ptr[i]) * wi;
        xh_reg[i] = xh;
        dyw_reg[i] = dyw;
        acc = fma(dyw, xh, acc);
      } else {
        xh_reg[i] = 0.0f;
        dyw_reg[i] = 0.0f;
      }
    }
  }

  acc = simd_sum(acc);
  if (simd_group_id == 0) {
    local_sums[simd_lane_id] = 0.0f;
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (simd_lane_id == 0) {
    local_sums[simd_group_id] = acc;
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (simd_group_id == 0) {
    acc = simd_sum(local_sums[simd_lane_id]);
    if (simd_lane_id == 0) {
      local_mean_dot[0] = acc / static_cast<float>(axis_size);
    }
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);

  const float mean_dot = local_mean_dot[0];
  device T* dx_ptr = d_in + row_off + base;
  if (base + N_READS <= axis_size) {
    for (uint i = 0; i < N_READS; ++i) {
      dx_ptr[i] = static_cast<T>((dyw_reg[i] - xh_reg[i] * mean_dot) * inv);
    }
  } else {
    for (uint i = 0; i < N_READS; ++i) {
      if (base + i < axis_size) {
        dx_ptr[i] = static_cast<T>((dyw_reg[i] - xh_reg[i] * mean_dot) * inv);
      }
    }
  }
}

template <typename T>
[[kernel]] void rms_bwd_input_looped(
    device T* d_in [[buffer(0)]],
    device const T* d_out [[buffer(1)]],
    device const T* x [[buffer(2)]],
    device const T* w [[buffer(3)]],
    device const float* rstd [[buffer(4)]],
    constant uint& axis_size [[buffer(5)]],
    constant uint& has_weight [[buffer(6)]],
    uint gid [[threadgroup_position_in_grid]],
    uint lid [[thread_position_in_threadgroup]],
    uint lsize [[threads_per_threadgroup]],
    uint simd_lane_id [[thread_index_in_simdgroup]],
    uint simd_group_id [[simdgroup_index_in_threadgroup]]) {
  constexpr uint N_READS = 4;
  threadgroup float local_mean_dot[1];
  threadgroup float local_sums[simdgroup_size];

  const ulong row_off = ulong(gid) * ulong(axis_size);
  const float inv = rstd[gid];
  const bool use_w = has_weight != 0u;
  device const T* x_row = x + row_off;
  device const T* dy_row = d_out + row_off;

  float acc = 0.0f;
  for (uint r = 0; r < axis_size; r += lsize * N_READS) {
    const uint base = r + lid * N_READS;
    for (uint i = 0; i < N_READS; ++i) {
      const uint idx = base + i;
      if (idx < axis_size) {
        const float xh = static_cast<float>(x_row[idx]) * inv;
        const float wi = use_w ? static_cast<float>(w[idx]) : 1.0f;
        const float dyw = static_cast<float>(dy_row[idx]) * wi;
        acc = fma(dyw, xh, acc);
      }
    }
  }

  acc = simd_sum(acc);
  if (simd_group_id == 0) {
    local_sums[simd_lane_id] = 0.0f;
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (simd_lane_id == 0) {
    local_sums[simd_group_id] = acc;
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (simd_group_id == 0) {
    acc = simd_sum(local_sums[simd_lane_id]);
    if (simd_lane_id == 0) {
      local_mean_dot[0] = acc / static_cast<float>(axis_size);
    }
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);

  const float mean_dot = local_mean_dot[0];
  device T* dx_row = d_in + row_off;
  for (uint r = 0; r < axis_size; r += lsize * N_READS) {
    const uint base = r + lid * N_READS;
    for (uint i = 0; i < N_READS; ++i) {
      const uint idx = base + i;
      if (idx < axis_size) {
        const float xh = static_cast<float>(x_row[idx]) * inv;
        const float wi = use_w ? static_cast<float>(w[idx]) : 1.0f;
        const float dyw = static_cast<float>(dy_row[idx]) * wi;
        dx_row[idx] = static_cast<T>((dyw - xh * mean_dot) * inv);
      }
    }
  }
}

// ---------------------------------------------------------------------------
// Backward grad_weight: coalesced 2D column-chunked reduction in FP32.
//   d_weight[j] = sum_{m=0}^{M-1} d_out[m, j] * x[m, j] * rstd[m]
// ---------------------------------------------------------------------------

// Direct single-stage output into d_weight of type T (when gy == 1 and
// weight dtype matches input dtype).
template <typename T>
[[kernel]] void rms_bwd_weight_direct(
    device T* d_weight [[buffer(0)]],
    device const T* d_out [[buffer(1)]],
    device const T* x [[buffer(2)]],
    device const float* rstd [[buffer(3)]],
    constant uint& M [[buffer(4)]],
    constant uint& N [[buffer(5)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint2 tid [[thread_position_in_threadgroup]]) {
  constexpr uint kRowsY = 8;
  threadgroup float s_dw[kRowsY][33];

  const uint col = tgid.x * 32u + tid.x;
  const bool col_ok = col < N;

  float acc = 0.0f;
  if (col_ok) {
    for (uint m = tid.y; m < M; m += kRowsY) {
      const ulong off = ulong(m) * ulong(N) + ulong(col);
      acc = fma(static_cast<float>(d_out[off]) * static_cast<float>(x[off]),
                rstd[m], acc);
    }
  }
  s_dw[tid.y][tid.x] = acc;
  threadgroup_barrier(mem_flags::mem_threadgroup);

  if (tid.y == 0 && col_ok) {
    float sum = 0.0f;
    for (uint i = 0; i < kRowsY; ++i) {
      sum += s_dw[i][tid.x];
    }
    d_weight[col] = static_cast<T>(sum);
  }
}

// Chunked FP32 partial reduction: grid (ceil_div(N, 32), gy).
// Writes partials[tgid.y * N + col] in FP32.
template <typename T>
[[kernel]] void rms_bwd_weight_part(
    device float* part_dw [[buffer(0)]],
    device const T* d_out [[buffer(1)]],
    device const T* x [[buffer(2)]],
    device const float* rstd [[buffer(3)]],
    constant uint& M [[buffer(4)]],
    constant uint& N [[buffer(5)]],
    constant uint& gy [[buffer(6)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint2 tid [[thread_position_in_threadgroup]]) {
  constexpr uint kRowsY = 8;
  threadgroup float s_dw[kRowsY][33];

  const uint col = tgid.x * 32u + tid.x;
  const bool col_ok = col < N;
  const uint rows_per_chunk = (M + gy - 1u) / gy;
  const uint m_start = tgid.y * rows_per_chunk;
  const uint m_end = min(m_start + rows_per_chunk, M);

  float acc = 0.0f;
  if (col_ok) {
    for (uint m = m_start + tid.y; m < m_end; m += kRowsY) {
      const ulong off = ulong(m) * ulong(N) + ulong(col);
      acc = fma(static_cast<float>(d_out[off]) * static_cast<float>(x[off]),
                rstd[m], acc);
    }
  }
  s_dw[tid.y][tid.x] = acc;
  threadgroup_barrier(mem_flags::mem_threadgroup);

  if (tid.y == 0 && col_ok) {
    float sum = 0.0f;
    for (uint i = 0; i < kRowsY; ++i) {
      sum += s_dw[i][tid.x];
    }
    part_dw[ulong(tgid.y) * ulong(N) + ulong(col)] = sum;
  }
}

// Finalizes FP32 partials [gy, N] into d_weight of target dtype WT.
template <typename WT>
[[kernel]] void rms_bwd_weight_finalize(
    device WT* d_weight [[buffer(0)]],
    device const float* part_dw [[buffer(1)]],
    constant uint& N [[buffer(2)]],
    constant uint& gy [[buffer(3)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint2 tid [[thread_position_in_threadgroup]]) {
  constexpr uint kRowsY = 8;
  threadgroup float s_dw[kRowsY][33];

  const uint col = tgid.x * 32u + tid.x;
  const bool col_ok = col < N;

  float acc = 0.0f;
  if (col_ok) {
    for (uint g = tid.y; g < gy; g += kRowsY) {
      acc += part_dw[ulong(g) * ulong(N) + ulong(col)];
    }
  }
  s_dw[tid.y][tid.x] = acc;
  threadgroup_barrier(mem_flags::mem_threadgroup);

  if (tid.y == 0 && col_ok) {
    float sum = 0.0f;
    for (uint i = 0; i < kRowsY; ++i) {
      sum += s_dw[i][tid.x];
    }
    d_weight[col] = static_cast<WT>(sum);
  }
}

// clang-format off
#define instantiate_rms(itype)                                            \
  template [[host_name("rms_norm_1pass_" #itype)]] [[kernel]] void        \
  rms_single_row_1pass<itype>(                                            \
      device const itype* x [[buffer(0)]],                                \
      device const itype* w [[buffer(1)]],                                \
      device itype* out [[buffer(2)]],                                    \
      device float* rstd_out [[buffer(3)]],                               \
      constant RMSNormVecParams& p [[buffer(4)]],                         \
      uint gid [[threadgroup_position_in_grid]],                          \
      uint lid [[thread_position_in_threadgroup]],                        \
      uint lsize [[threads_per_threadgroup]],                             \
      uint simd_lane_id [[thread_index_in_simdgroup]],                    \
      uint simd_group_id [[simdgroup_index_in_threadgroup]]);             \
  template [[host_name("rms_norm_vec16_" #itype)]] [[kernel]] void        \
  rms_single_row_vec16<itype>(                                            \
      device const itype* x [[buffer(0)]],                                \
      device const itype* w [[buffer(1)]],                                \
      device itype* out [[buffer(2)]],                                    \
      device float* rstd_out [[buffer(3)]],                               \
      constant RMSNormVecParams& p [[buffer(4)]],                         \
      uint gid [[threadgroup_position_in_grid]],                          \
      uint lid [[thread_position_in_threadgroup]],                        \
      uint lsize [[threads_per_threadgroup]],                             \
      uint simd_lane_id [[thread_index_in_simdgroup]],                    \
      uint simd_group_id [[simdgroup_index_in_threadgroup]]);             \
  template [[host_name("rms_norm_" #itype)]] [[kernel]] void              \
  rms_single_row<itype>(                                                  \
      device const itype* x [[buffer(0)]],                                \
      device const itype* w [[buffer(1)]],                                \
      device itype* out [[buffer(2)]],                                    \
      device float* rstd_out [[buffer(3)]],                               \
      constant float& eps [[buffer(4)]],                                  \
      constant uint& axis_size [[buffer(5)]],                             \
      constant uint& has_weight [[buffer(6)]],                            \
      uint gid [[threadgroup_position_in_grid]],                          \
      uint lid [[thread_position_in_threadgroup]],                        \
      uint simd_lane_id [[thread_index_in_simdgroup]],                    \
      uint simd_group_id [[simdgroup_index_in_threadgroup]]);             \
  template [[host_name("rms_norm_looped_" #itype)]] [[kernel]] void       \
  rms_looped<itype>(                                                      \
      device const itype* x [[buffer(0)]],                                \
      device const itype* w [[buffer(1)]],                                \
      device itype* out [[buffer(2)]],                                    \
      device float* rstd_out [[buffer(3)]],                               \
      constant float& eps [[buffer(4)]],                                  \
      constant uint& axis_size [[buffer(5)]],                             \
      constant uint& has_weight [[buffer(6)]],                            \
      uint gid [[threadgroup_position_in_grid]],                          \
      uint lid [[thread_position_in_threadgroup]],                        \
      uint lsize [[threads_per_threadgroup]],                             \
      uint simd_lane_id [[thread_index_in_simdgroup]],                    \
      uint simd_group_id [[simdgroup_index_in_threadgroup]]);             \
  template [[host_name("fused_add_rms_norm_vec16_" #itype)]] [[kernel]] void \
  fused_add_rms_single_row_vec16<itype>(                                  \
      device const itype* x [[buffer(0)]],                                \
      device const itype* residual [[buffer(1)]],                         \
      device const itype* w [[buffer(2)]],                                \
      device itype* out [[buffer(3)]],                                    \
      device itype* updated_residual [[buffer(4)]],                       \
      constant RMSNormVecParams& p [[buffer(5)]],                         \
      uint gid [[threadgroup_position_in_grid]],                          \
      uint lid [[thread_position_in_threadgroup]],                        \
      uint lsize [[threads_per_threadgroup]],                             \
      uint simd_lane_id [[thread_index_in_simdgroup]],                    \
      uint simd_group_id [[simdgroup_index_in_threadgroup]]);             \
  template [[host_name("fused_add_rms_norm_" #itype)]] [[kernel]] void    \
  fused_add_rms_single_row<itype>(                                        \
      device const itype* x [[buffer(0)]],                                \
      device const itype* residual [[buffer(1)]],                         \
      device const itype* w [[buffer(2)]],                                \
      device itype* out [[buffer(3)]],                                    \
      device itype* updated_residual [[buffer(4)]],                       \
      constant RMSNormVecParams& p [[buffer(5)]],                         \
      uint gid [[threadgroup_position_in_grid]],                          \
      uint lid [[thread_position_in_threadgroup]],                        \
      uint simd_lane_id [[thread_index_in_simdgroup]],                    \
      uint simd_group_id [[simdgroup_index_in_threadgroup]]);             \
  template [[host_name("fused_add_rms_norm_looped_" #itype)]] [[kernel]] void \
  fused_add_rms_looped<itype>(                                            \
      device const itype* x [[buffer(0)]],                                \
      device const itype* residual [[buffer(1)]],                         \
      device const itype* w [[buffer(2)]],                                \
      device itype* out [[buffer(3)]],                                    \
      device itype* updated_residual [[buffer(4)]],                       \
      constant RMSNormVecParams& p [[buffer(5)]],                         \
      uint gid [[threadgroup_position_in_grid]],                          \
      uint lid [[thread_position_in_threadgroup]],                        \
      uint lsize [[threads_per_threadgroup]],                             \
      uint simd_lane_id [[thread_index_in_simdgroup]],                    \
      uint simd_group_id [[simdgroup_index_in_threadgroup]]);             \
  template [[host_name("rms_norm_bwd_input_vec16_" #itype)]] [[kernel]] void \
  rms_bwd_input_single_row_vec16<itype>(                                  \
      device itype* d_in [[buffer(0)]],                                   \
      device const itype* d_out [[buffer(1)]],                            \
      device const itype* x [[buffer(2)]],                                \
      device const itype* w [[buffer(3)]],                                \
      device const float* rstd [[buffer(4)]],                             \
      constant uint& axis_size [[buffer(5)]],                             \
      constant uint& has_weight [[buffer(6)]],                            \
      uint gid [[threadgroup_position_in_grid]],                          \
      uint lid [[thread_position_in_threadgroup]],                        \
      uint lsize [[threads_per_threadgroup]],                             \
      uint simd_lane_id [[thread_index_in_simdgroup]],                    \
      uint simd_group_id [[simdgroup_index_in_threadgroup]]);             \
  template [[host_name("rms_norm_bwd_input_" #itype)]] [[kernel]] void    \
  rms_bwd_input_single_row<itype>(                                        \
      device itype* d_in [[buffer(0)]],                                   \
      device const itype* d_out [[buffer(1)]],                            \
      device const itype* x [[buffer(2)]],                                \
      device const itype* w [[buffer(3)]],                                \
      device const float* rstd [[buffer(4)]],                             \
      constant uint& axis_size [[buffer(5)]],                             \
      constant uint& has_weight [[buffer(6)]],                            \
      uint gid [[threadgroup_position_in_grid]],                          \
      uint lid [[thread_position_in_threadgroup]],                        \
      uint simd_lane_id [[thread_index_in_simdgroup]],                    \
      uint simd_group_id [[simdgroup_index_in_threadgroup]]);             \
  template [[host_name("rms_norm_bwd_input_looped_" #itype)]] [[kernel]] void \
  rms_bwd_input_looped<itype>(                                            \
      device itype* d_in [[buffer(0)]],                                   \
      device const itype* d_out [[buffer(1)]],                            \
      device const itype* x [[buffer(2)]],                                \
      device const itype* w [[buffer(3)]],                                \
      device const float* rstd [[buffer(4)]],                             \
      constant uint& axis_size [[buffer(5)]],                             \
      constant uint& has_weight [[buffer(6)]],                            \
      uint gid [[threadgroup_position_in_grid]],                          \
      uint lid [[thread_position_in_threadgroup]],                        \
      uint lsize [[threads_per_threadgroup]],                             \
      uint simd_lane_id [[thread_index_in_simdgroup]],                    \
      uint simd_group_id [[simdgroup_index_in_threadgroup]]);             \
  template [[host_name("rms_norm_bwd_weight_direct_" #itype)]] [[kernel]] void \
  rms_bwd_weight_direct<itype>(                                           \
      device itype* d_weight [[buffer(0)]],                               \
      device const itype* d_out [[buffer(1)]],                            \
      device const itype* x [[buffer(2)]],                                \
      device const float* rstd [[buffer(3)]],                             \
      constant uint& M [[buffer(4)]],                                     \
      constant uint& N [[buffer(5)]],                                     \
      uint2 tgid [[threadgroup_position_in_grid]],                        \
      uint2 tid [[thread_position_in_threadgroup]]);                      \
  template [[host_name("rms_norm_bwd_weight_part_" #itype)]] [[kernel]] void \
  rms_bwd_weight_part<itype>(                                             \
      device float* part_dw [[buffer(0)]],                                \
      device const itype* d_out [[buffer(1)]],                            \
      device const itype* x [[buffer(2)]],                                \
      device const float* rstd [[buffer(3)]],                             \
      constant uint& M [[buffer(4)]],                                     \
      constant uint& N [[buffer(5)]],                                     \
      constant uint& gy [[buffer(6)]],                                    \
      uint2 tgid [[threadgroup_position_in_grid]],                        \
      uint2 tid [[thread_position_in_threadgroup]]);                      \
  template [[host_name("rms_norm_bwd_weight_finalize_" #itype)]] [[kernel]] void \
  rms_bwd_weight_finalize<itype>(                                         \
      device itype* d_weight [[buffer(0)]],                               \
      device const float* part_dw [[buffer(1)]],                          \
      constant uint& N [[buffer(2)]],                                     \
      constant uint& gy [[buffer(3)]],                                    \
      uint2 tgid [[threadgroup_position_in_grid]],                        \
      uint2 tid [[thread_position_in_threadgroup]]);

instantiate_rms(float)
instantiate_rms(half)
instantiate_rms(bfloat)
