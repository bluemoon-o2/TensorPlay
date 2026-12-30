#include "utils.h"

#include <metal_stdlib>
#include <metal_simdgroup>
#include <metal_atomic>
using namespace metal;

#if __METAL_VERSION__ >= 400 && \
    __has_include(<MetalPerformancePrimitives/MetalPerformancePrimitives.h>)
#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>
#include <metal_cooperative_tensor>
using namespace mpp::tensor_ops;
#define TP_QUANT_HAS_MPP 1
#else
#define TP_QUANT_HAS_MPP 0
#endif

// ---------------------------------------------------------------------------
// Int4 weight packing kernels
// ---------------------------------------------------------------------------

kernel void weight_to_int4pack(constant int *W [[buffer(0)]],
                               device uchar *outputData [[buffer(1)]],
                               constant uint2 &sizes [[buffer(2)]],
                               uint2 thread_index [[thread_position_in_grid]]) {
  const uint K_int32 = sizes.y;
  const uint n = thread_index.x; // 0..N-1
  const uint k = thread_index.y; // 0..K_int32-1
  if (n >= sizes.x || k >= K_int32) return;
  int32_t src_val = W[n * K_int32 + k];
  uint8_t src_val0 = (uint8_t)((src_val & 0xFF000000) >> 24);
  uint8_t src_val1 = (uint8_t)((src_val & 0x00FF0000) >> 16);
  uint8_t src_val2 = (uint8_t)((src_val & 0x0000FF00) >> 8);
  uint8_t src_val3 = (uint8_t)(src_val & 0x000000FF);
  outputData[n * K_int32 * 4 + k * 4] = ((src_val3 & 0xF) << 4) | (src_val3 >> 4);
  outputData[n * K_int32 * 4 + k * 4 + 1] = ((src_val2 & 0xF) << 4) | (src_val2 >> 4);
  outputData[n * K_int32 * 4 + k * 4 + 2] = ((src_val1 & 0xF) << 4) | (src_val1 >> 4);
  outputData[n * K_int32 * 4 + k * 4 + 3] = ((src_val0 & 0xF) << 4) | (src_val0 >> 4);
}

// Packs 2-D int32 codes [N, K] (values 0..15) into [N, K/2] packed bytes
// (even k in low nibble, odd k in high nibble).
kernel void int32_codes_to_int4pack(constant int *codes [[buffer(0)]],
                                    device uchar *outputData [[buffer(1)]],
                                    constant ulong &num_bytes [[buffer(2)]],
                                    uint tid [[thread_position_in_grid]]) {
  ulong base = ulong(tid) * 4ul;
  if (base >= num_bytes) return;
  ulong end = min(base + 4ul, num_bytes);
  for (ulong i = base; i < end; ++i) {
    uint lo = uint(codes[i * 2ul]) & 0x0Fu;
    uint hi = uint(codes[i * 2ul + 1ul]) & 0x0Fu;
    outputData[i] = uchar(lo | (hi << 4));
  }
}

// Merges separate [num_groups, N] scales and zeros into canonical
// [num_groups, N, 2] interleaved (scale, zero_offset) layout.
template <typename T>
kernel void int4_merge_scales_zeros(constant T *scales [[buffer(0)]],
                                    constant float *zeros [[buffer(1)]],
                                    device T *out_qsz [[buffer(2)]],
                                    constant uint2 &params [[buffer(3)]], // {numel, is_int_zp}
                                    uint tid [[thread_position_in_grid]]) {
  uint base = tid * 4u;
  uint n = params.x;
  if (base >= n) return;
  uint end = min(base + 4u, n);
  bool is_int_zp = (params.y != 0u);
  for (uint i = base; i < end; ++i) {
    T sc = scales[i];
    float zp = zeros[i];
    out_qsz[i * 2u] = sc;
    out_qsz[i * 2u + 1u] = is_int_zp ? T((8.0f - zp) * float(sc)) : T(zp);
  }
}

#define INSTANTIATE_INT4_MERGE_SZ(DTYPE)                                       \
  template [[host_name("int4_merge_scales_zeros_" #DTYPE)]] kernel void        \
  int4_merge_scales_zeros<DTYPE>(                                              \
      constant DTYPE * scales [[buffer(0)]],                                   \
      constant float * zeros [[buffer(1)]],                                    \
      device DTYPE * out_qsz [[buffer(2)]],                                    \
      constant uint2 & params [[buffer(3)]],                                   \
      uint tid [[thread_position_in_grid]])

INSTANTIATE_INT4_MERGE_SZ(float);
INSTANTIATE_INT4_MERGE_SZ(half);
INSTANTIATE_INT4_MERGE_SZ(bfloat);

// ---------------------------------------------------------------------------
// Zero-sync per-tensor and per-channel affine quantize / dequantize kernels
// ---------------------------------------------------------------------------

struct QuantPerTensorParams {
  ulong numel;
  long zero_point;
  long qmin;
  long qmax;
  float inv_scale;
  uint pad0;
};

struct QuantPerChannelParams {
  ulong numel;
  ulong stride_on_axis;
  ulong channels;
  long qmin;
  long qmax;
};

struct DequantPerTensorParams {
  ulong numel;
  long zero_point;
  float scale;
  uint pad0;
};

struct DequantPerChannelParams {
  ulong numel;
  ulong stride_on_axis;
  ulong channels;
};

inline long clamp_long(long v, long lo, long hi) {
  return v < lo ? lo : (v > hi ? hi : v);
}

inline long quantize_affine_izp(float x, float inv_scale, long zp,
                                long qmin, long qmax) {
  float r = rint(x * inv_scale);
  if (r != r) {
    return clamp_long(zp, qmin, qmax);
  }
  if (r >= 4294967296.0f) return qmax;
  if (r <= -4294967296.0f) return qmin;
  return clamp_long(zp + long(r), qmin, qmax);
}

inline long quantize_affine_fzp(float x, float inv_scale, float zp_f,
                                long qmin, long qmax) {
  float r = rint(x * inv_scale + zp_f);
  if (r != r) return 0;
  if (r >= 4294967296.0f) return qmax;
  if (r <= -4294967296.0f) return qmin;
  return clamp_long(long(r), qmin, qmax);
}

inline ulong channel_index_safe(ulong idx, ulong stride_on_axis, ulong channels) {
  if (stride_on_axis == 0ul || channels <= 1ul) return 0ul;
  ulong q = idx / stride_on_axis;
  return q - (q / channels) * channels;
}

template <typename InT, typename OutT>
kernel void quantize_per_tensor_kernel(
    constant InT *input [[buffer(0)]],
    device OutT *output [[buffer(1)]],
    constant QuantPerTensorParams &p [[buffer(2)]],
    uint tid [[thread_position_in_grid]]) {
  ulong base = ulong(tid) * 4ul;
  if (base >= p.numel) return;
  ulong end = min(base + 4ul, p.numel);
  for (ulong i = base; i < end; ++i) {
    long q = quantize_affine_izp(float(input[i]), p.inv_scale, p.zero_point,
                                 p.qmin, p.qmax);
    output[i] = OutT(q);
  }
}

template <typename InT, typename OutT>
kernel void quantize_per_channel_izp_kernel(
    constant InT *input [[buffer(0)]],
    constant float *scales [[buffer(1)]],
    constant long *zero_points [[buffer(2)]],
    device OutT *output [[buffer(3)]],
    constant QuantPerChannelParams &p [[buffer(4)]],
    uint tid [[thread_position_in_grid]]) {
  ulong base = ulong(tid) * 4ul;
  if (base >= p.numel) return;
  ulong end = min(base + 4ul, p.numel);
  for (ulong i = base; i < end; ++i) {
    ulong c = channel_index_safe(i, p.stride_on_axis, p.channels);
    float inv_scale = 1.0f / scales[c];
    long q = quantize_affine_izp(float(input[i]), inv_scale, zero_points[c],
                                 p.qmin, p.qmax);
    output[i] = OutT(q);
  }
}

template <typename InT, typename OutT>
kernel void quantize_per_channel_fzp_kernel(
    constant InT *input [[buffer(0)]],
    constant float *scales [[buffer(1)]],
    constant float *zero_points [[buffer(2)]],
    device OutT *output [[buffer(3)]],
    constant QuantPerChannelParams &p [[buffer(4)]],
    uint tid [[thread_position_in_grid]]) {
  ulong base = ulong(tid) * 4ul;
  if (base >= p.numel) return;
  ulong end = min(base + 4ul, p.numel);
  for (ulong i = base; i < end; ++i) {
    ulong c = channel_index_safe(i, p.stride_on_axis, p.channels);
    float inv_scale = 1.0f / scales[c];
    long q = quantize_affine_fzp(float(input[i]), inv_scale, zero_points[c],
                                 p.qmin, p.qmax);
    output[i] = OutT(q);
  }
}

template <typename InT, typename OutT>
kernel void dequantize_per_tensor_kernel(
    constant InT *input [[buffer(0)]],
    device OutT *output [[buffer(1)]],
    constant DequantPerTensorParams &p [[buffer(2)]],
    uint tid [[thread_position_in_grid]]) {
  ulong base = ulong(tid) * 4ul;
  if (base >= p.numel) return;
  ulong end = min(base + 4ul, p.numel);
  for (ulong i = base; i < end; ++i) {
    float val = float(long(input[i]) - p.zero_point) * p.scale;
    output[i] = OutT(val);
  }
}

template <typename InT, typename OutT>
kernel void dequantize_per_channel_izp_kernel(
    constant InT *input [[buffer(0)]],
    constant float *scales [[buffer(1)]],
    constant long *zero_points [[buffer(2)]],
    device OutT *output [[buffer(3)]],
    constant DequantPerChannelParams &p [[buffer(4)]],
    uint tid [[thread_position_in_grid]]) {
  ulong base = ulong(tid) * 4ul;
  if (base >= p.numel) return;
  ulong end = min(base + 4ul, p.numel);
  for (ulong i = base; i < end; ++i) {
    ulong c = channel_index_safe(i, p.stride_on_axis, p.channels);
    float val = float(long(input[i]) - zero_points[c]) * scales[c];
    output[i] = OutT(val);
  }
}

template <typename InT, typename OutT>
kernel void dequantize_per_channel_fzp_kernel(
    constant InT *input [[buffer(0)]],
    constant float *scales [[buffer(1)]],
    constant float *zero_points [[buffer(2)]],
    device OutT *output [[buffer(3)]],
    constant DequantPerChannelParams &p [[buffer(4)]],
    uint tid [[thread_position_in_grid]]) {
  ulong base = ulong(tid) * 4ul;
  if (base >= p.numel) return;
  ulong end = min(base + 4ul, p.numel);
  for (ulong i = base; i < end; ++i) {
    ulong c = channel_index_safe(i, p.stride_on_axis, p.channels);
    float val = (float(input[i]) - zero_points[c]) * scales[c];
    output[i] = OutT(val);
  }
}

#define INSTANTIATE_QUANT_PT(INT, OUTT)                                        \
  template [[host_name("quantize_per_tensor_" #INT "_" #OUTT)]] kernel void    \
  quantize_per_tensor_kernel<INT, OUTT>(                                       \
      constant INT * input [[buffer(0)]],                                      \
      device OUTT * output [[buffer(1)]],                                      \
      constant QuantPerTensorParams & p [[buffer(2)]],                         \
      uint tid [[thread_position_in_grid]])

#define INSTANTIATE_QUANT_PC(INT, OUTT)                                        \
  template [[host_name("quantize_per_channel_izp_" #INT "_" #OUTT)]]           \
  kernel void quantize_per_channel_izp_kernel<INT, OUTT>(                      \
      constant INT * input [[buffer(0)]],                                      \
      constant float * scales [[buffer(1)]],                                   \
      constant long * zero_points [[buffer(2)]],                               \
      device OUTT * output [[buffer(3)]],                                      \
      constant QuantPerChannelParams & p [[buffer(4)]],                        \
      uint tid [[thread_position_in_grid]]);                                   \
  template [[host_name("quantize_per_channel_fzp_" #INT "_" #OUTT)]]           \
  kernel void quantize_per_channel_fzp_kernel<INT, OUTT>(                      \
      constant INT * input [[buffer(0)]],                                      \
      constant float * scales [[buffer(1)]],                                   \
      constant float * zero_points [[buffer(2)]],                              \
      device OUTT * output [[buffer(3)]],                                      \
      constant QuantPerChannelParams & p [[buffer(4)]],                        \
      uint tid [[thread_position_in_grid]])

#define INSTANTIATE_DEQUANT_PT(INT, OUTT)                                      \
  template [[host_name("dequantize_per_tensor_" #INT "_" #OUTT)]] kernel void  \
  dequantize_per_tensor_kernel<INT, OUTT>(                                     \
      constant INT * input [[buffer(0)]],                                      \
      device OUTT * output [[buffer(1)]],                                      \
      constant DequantPerTensorParams & p [[buffer(2)]],                       \
      uint tid [[thread_position_in_grid]])

#define INSTANTIATE_DEQUANT_PC(INT, OUTT)                                      \
  template [[host_name("dequantize_per_channel_izp_" #INT "_" #OUTT)]]         \
  kernel void dequantize_per_channel_izp_kernel<INT, OUTT>(                    \
      constant INT * input [[buffer(0)]],                                      \
      constant float * scales [[buffer(1)]],                                   \
      constant long * zero_points [[buffer(2)]],                               \
      device OUTT * output [[buffer(3)]],                                      \
      constant DequantPerChannelParams & p [[buffer(4)]],                      \
      uint tid [[thread_position_in_grid]]);                                   \
  template [[host_name("dequantize_per_channel_fzp_" #INT "_" #OUTT)]]         \
  kernel void dequantize_per_channel_fzp_kernel<INT, OUTT>(                    \
      constant INT * input [[buffer(0)]],                                      \
      constant float * scales [[buffer(1)]],                                   \
      constant float * zero_points [[buffer(2)]],                              \
      device OUTT * output [[buffer(3)]],                                      \
      constant DequantPerChannelParams & p [[buffer(4)]],                      \
      uint tid [[thread_position_in_grid]])

#define INSTANTIATE_QUANT_FOR_FLOAT(FT)                                        \
  INSTANTIATE_QUANT_PT(FT, char);                                              \
  INSTANTIATE_QUANT_PT(FT, uchar);                                             \
  INSTANTIATE_QUANT_PT(FT, int);                                               \
  INSTANTIATE_QUANT_PC(FT, char);                                              \
  INSTANTIATE_QUANT_PC(FT, uchar);                                             \
  INSTANTIATE_QUANT_PC(FT, int);                                               \
  INSTANTIATE_DEQUANT_PT(char, FT);                                            \
  INSTANTIATE_DEQUANT_PT(uchar, FT);                                           \
  INSTANTIATE_DEQUANT_PT(int, FT);                                             \
  INSTANTIATE_DEQUANT_PC(char, FT);                                            \
  INSTANTIATE_DEQUANT_PC(uchar, FT);                                           \
  INSTANTIATE_DEQUANT_PC(int, FT)

INSTANTIATE_QUANT_FOR_FLOAT(float);
INSTANTIATE_QUANT_FOR_FLOAT(half);
INSTANTIATE_QUANT_FOR_FLOAT(bfloat);

// ---------------------------------------------------------------------------
// Shared simdgroup_matrix type traits
// ---------------------------------------------------------------------------

template <typename T> struct BlockType {};

template <> struct BlockType<float> {
  using simdgroup_type8x8 = simdgroup_float8x8;
  using type4 = float4;
};

template <> struct BlockType<half> {
  using simdgroup_type8x8 = simdgroup_half8x8;
  using type4 = half4;
};

template <> struct BlockType<bfloat> {
  using simdgroup_type8x8 = simdgroup_bfloat8x8;
  using type4 = bfloat4;
};

// ---------------------------------------------------------------------------
// High-throughput W4A16 GEMV (M <= 8 decode) and Tiled / MPP GEMM (M > 8)
//
// Packed weight B is flat row-major [N, K/2] bytes: even k in low nibble,
// odd k in high nibble. Dequantized value: (code - 8) * scale + zero
//   = code * scale + (zero - 8 * scale).
// Supports both interleaved [ceil(K/gs), N, 2] (split_sz == 0) and separate
// [ceil(K/gs), N] scales & zeros (split_sz == 1) with zero merge pass.
// ---------------------------------------------------------------------------

struct W4A16Params {
  uint M;
  uint K;
  uint N;
  uint group_shift; // log2(group_size) in {5, 6, 7, 8}
  uint split_sz;    // 0 = interleaved [G, N, 2] in S; 1 = split S, Z
  uint flags;       // bit0: B 8B-aligned/row; bit1: B 16B-aligned/row; bit2: A 16B-aligned/row
                    // bit3: scales_ng ([N, G] layout); bit4: no_zeros (symmetric zp=8.0)
                    // bit5: canonical_zp ((q - z) * sc); bit6: has_out_bias (add out_bias[n])
  uint num_groups;  // ceil(K / group_size)
  uint pad1;
};

template <typename T>
inline void w4a16_load_sc_bias(device const T *S,
                               device const T *Z,
                               uint g,
                               uint n,
                               uint N,
                               uint num_groups,
                               bool split_sz,
                               uint flags,
                               thread float &sc,
                               thread float &bias) {
  const bool scales_ng = ((flags & 8u) != 0u);
  const ulong idx = scales_ng
      ? (ulong(n) * ulong(num_groups) + ulong(g))
      : (ulong(g) * ulong(N) + ulong(n));
  if (split_sz) {
    sc = float(S[idx]);
    if ((flags & 16u) != 0u) {
      bias = -8.0f * sc;
    } else if ((flags & 32u) != 0u) {
      bias = -float(Z[idx]) * sc;
    } else {
      bias = float(Z[idx]) - 8.0f * sc;
    }
  } else {
    ulong qoff = idx * 2ul;
    sc = float(S[qoff]);
    bias = float(S[qoff + 1ul]) - 8.0f * sc;
  }
}

template <typename T>
inline void w4a16_load_act4(device const T *ptr, bool aligned16, thread float4 &out) {
  if (aligned16) {
    using V4 = typename BlockType<T>::type4;
    V4 v = *reinterpret_cast<device const V4 *>(ptr);
    out = float4(float(v.x), float(v.y), float(v.z), float(v.w));
  } else {
    out = float4(float(ptr[0]), float(ptr[1]), float(ptr[2]), float(ptr[3]));
  }
}

template <typename T>
inline void w4a16_load_act16(device const T *ptr,
                             bool aligned16,
                             thread float4 &a0,
                             thread float4 &a1,
                             thread float4 &a2,
                             thread float4 &a3) {
  w4a16_load_act4(ptr + 0u, aligned16, a0);
  w4a16_load_act4(ptr + 4u, aligned16, a1);
  w4a16_load_act4(ptr + 8u, aligned16, a2);
  w4a16_load_act4(ptr + 12u, aligned16, a3);
}

template <>
inline void w4a16_load_act16<half>(device const half *ptr,
                                   bool aligned16,
                                   thread float4 &a0,
                                   thread float4 &a1,
                                   thread float4 &a2,
                                   thread float4 &a3) {
  if (aligned16) {
    device const uint4 *vp = reinterpret_cast<device const uint4 *>(ptr);
    const uint4 u0 = vp[0];
    const uint4 u1 = vp[1];
    a0 = float4(as_type<half4>(u0.xy));
    a1 = float4(as_type<half4>(u0.zw));
    a2 = float4(as_type<half4>(u1.xy));
    a3 = float4(as_type<half4>(u1.zw));
    return;
  }
  w4a16_load_act4(ptr + 0u, false, a0);
  w4a16_load_act4(ptr + 4u, false, a1);
  w4a16_load_act4(ptr + 8u, false, a2);
  w4a16_load_act4(ptr + 12u, false, a3);
}

template <>
inline void w4a16_load_act16<bfloat>(device const bfloat *ptr,
                                     bool aligned16,
                                     thread float4 &a0,
                                     thread float4 &a1,
                                     thread float4 &a2,
                                     thread float4 &a3) {
  if (aligned16) {
    device const uint4 *vp = reinterpret_cast<device const uint4 *>(ptr);
    const uint4 u0 = vp[0];
    a0 = float4(as_type<bfloat4>(u0.xy));
    a1 = float4(as_type<bfloat4>(u0.zw));
    const uint4 u1 = vp[1];
    a2 = float4(as_type<bfloat4>(u1.xy));
    a3 = float4(as_type<bfloat4>(u1.zw));
    return;
  }
  w4a16_load_act4(ptr + 0u, false, a0);
  w4a16_load_act4(ptr + 4u, false, a1);
  w4a16_load_act4(ptr + 8u, false, a2);
  w4a16_load_act4(ptr + 12u, false, a3);
}

template <typename T>
inline float4 w4a16_load_vec4(device const T *ptr, bool aligned) {
  if (aligned) {
    using V4 = typename BlockType<T>::type4;
    V4 v = *reinterpret_cast<device const V4 *>(ptr);
    return float4(float(v.x), float(v.y), float(v.z), float(v.w));
  }
  return float4(float(ptr[0]), float(ptr[1]), float(ptr[2]), float(ptr[3]));
}

inline ushort4 w4a16_load_u16x4(device const uchar *ptr, bool aligned8) {
  if (aligned8) {
    return *reinterpret_cast<device const ushort4 *>(ptr);
  }
  return ushort4(
      ushort(ptr[0]) | (ushort(ptr[1]) << 8),
      ushort(ptr[2]) | (ushort(ptr[3]) << 8),
      ushort(ptr[4]) | (ushort(ptr[5]) << 8),
      ushort(ptr[6]) | (ushort(ptr[7]) << 8));
}

// Zero-shift prescaled-x 16-nibble dot product for 4 packed uint16 words.
// x is prescaled by (1, 1/16, 1/256, 1/4096) so nibbles need mask-only unpack.
// Uses a 2-deep parallel FMA tree per word to expose full ALU ILP.
inline float w4a16_qdot16(ushort4 w4, float4 a0, float4 a1, float4 a2, float4 a3) {
  float q0 = fma(a0.x, float(w4.x & 0x000Fu), a0.y * float(w4.x & 0x00F0u)) +
             fma(a0.z, float(w4.x & 0x0F00u), a0.w * float(w4.x & 0xF000u));
  float q1 = fma(a1.x, float(w4.y & 0x000Fu), a1.y * float(w4.y & 0x00F0u)) +
             fma(a1.z, float(w4.y & 0x0F00u), a1.w * float(w4.y & 0xF000u));
  float q2 = fma(a2.x, float(w4.z & 0x000Fu), a2.y * float(w4.z & 0x00F0u)) +
             fma(a2.z, float(w4.z & 0x0F00u), a2.w * float(w4.z & 0xF000u));
  float q3 = fma(a3.x, float(w4.w & 0x000Fu), a3.y * float(w4.w & 0x00F0u)) +
             fma(a3.z, float(w4.w & 0x0F00u), a3.w * float(w4.w & 0xF000u));
  return (q0 + q1) + (q2 + q3);
}

// Bandwidth-saturated multi-row SIMD-group W4A16 GEMV (zero-shift prescaled-x).
// 2 simdgroups (64 threads) per threadgroup; each simdgroup computes 4 output
// columns (8 columns/TG) across up to M_TILE activation rows, loading 16 codes
// (8 bytes = ushort4) per lane per step and hoisting scale/bias outside qdot16.
template <typename T, uint M_TILE>
[[kernel, max_total_threads_per_threadgroup(64)]]
void w4a16_gemv_kernel(
    device const T *A [[buffer(0)]],
    device const uchar *B [[buffer(1)]],
    device const T *S [[buffer(2)]],
    device const T *Z [[buffer(3)]],
    device const T *out_bias [[buffer(4)]],
    device T *output [[buffer(5)]],
    constant W4A16Params &p [[buffer(6)]],
    uint2 tgpig [[threadgroup_position_in_grid]],
    uint tiisg [[thread_index_in_simdgroup]],
    uint sgitg [[simdgroup_index_in_threadgroup]]) {
  const uint M = p.M;
  const uint K = p.K;
  const uint N = p.N;
  const uint gshift = p.group_shift;
  const uint num_groups = p.num_groups;
  const uint flags = p.flags;
  const bool split_sz = (p.split_sz != 0u);
  const bool b_al8 = ((flags & 1u) != 0u);
  const bool a_al16 = ((flags & 4u) != 0u);
  const bool has_out_bias = ((flags & 64u) != 0u);

  const uint n_base = (tgpig.x * 2u + sgitg) * 4u;
  if (n_base >= N) return;
  const uint m_base = tgpig.y * M_TILE;
  if (m_base >= M) return;
  const uint m_count = min(M_TILE, M - m_base);

  const uint half_K = K >> 1;
  uint nr[4];
  device const uchar *b_row[4];
  #pragma unroll
  for (uint r = 0; r < 4u; ++r) {
    nr[r] = (n_base + r < N) ? (n_base + r) : n_base;
    b_row[r] = B + ulong(nr[r]) * ulong(half_K);
  }

  float acc[4][M_TILE];
  #pragma unroll
  for (uint r = 0; r < 4u; ++r) {
    #pragma unroll
    for (uint im = 0; im < M_TILE; ++im) {
      acc[r][im] = 0.0f;
    }
  }

  constexpr float4 kActDiv =
      float4(1.0f, 1.0f / 16.0f, 1.0f / 256.0f, 1.0f / 4096.0f);

  // Fast 16-code (8-byte) prescaled-x zero-shift path when K is a multiple of 16.
  // Because group_size >= 32, all 16 codes in a lane share one group index g.
  if ((K & 15u) == 0u) {
    const uint k_aligned = (K / 512u) * 512u;

    if IF_CONSTEXPR (M_TILE == 1u) {
      device const T *a_base = A + ulong(m_base) * ulong(K);
      const bool scales_ng = ((flags & 8u) != 0u);
      const bool no_zeros = ((flags & 16u) != 0u);
      const bool canon_zp = ((flags & 32u) != 0u);
      const bool sz_al4 = ((flags & 128u) != 0u);

      if (b_al8 && split_sz && !scales_ng && (n_base + 3u < N)) {
        // Low-register aligned [G, N] decode path: single base weight pointer
        // + row stride, activation load/prescale before weight fetches, and
        // 2-deep weight prefetch to maximize occupancy & DRAM saturation.
        device const T *a_ptr = a_base + tiisg * 16u;
        device const ushort4 *b_ptr =
            reinterpret_cast<device const ushort4 *>(b_row[0] + tiisg * 8u);
        const ulong b_row_u4 = ulong(half_K >> 3);
        const uint g0 = (tiisg * 16u) >> gshift;
        const uint g_step = 512u >> gshift;
        const ulong s_step = ulong(g_step) * ulong(N);
        device const T *s_ptr = S + ulong(g0) * ulong(N) + ulong(n_base);
        device const T *z_ptr = Z + ulong(g0) * ulong(N) + ulong(n_base);

        if (a_al16 && sz_al4 && !no_zeros && !canon_zp) {
          // Zero-branch straight-line inner loop: enables full compiler
          // instruction scheduling across A, S, Z, and B[0..3] loads.
          using V4 = typename BlockType<T>::type4;
          for (uint k = tiisg * 16u; k < K; k += 512u) {
            float4 a0, a1, a2, a3;
            w4a16_load_act16(a_ptr, true, a0, a1, a2, a3);
            const float sum_x = ((a0.x + a0.y) + (a0.z + a0.w)) +
                                ((a1.x + a1.y) + (a1.z + a1.w)) +
                                ((a2.x + a2.y) + (a2.z + a2.w)) +
                                ((a3.x + a3.y) + (a3.z + a3.w));
            a0 *= kActDiv;
            a1 *= kActDiv;
            a2 *= kActDiv;
            a3 *= kActDiv;

            const V4 sv = *reinterpret_cast<device const V4 *>(s_ptr);
            const V4 zv = *reinterpret_cast<device const V4 *>(z_ptr);
            const float4 sc4 = float4(float(sv.x), float(sv.y), float(sv.z), float(sv.w));
            const float4 bi4 = fma(-8.0f, sc4,
                                   float4(float(zv.x), float(zv.y), float(zv.z), float(zv.w)));

            const ushort4 w0 = b_ptr[0];
            const ushort4 w1 = b_ptr[b_row_u4];
            const ushort4 w2 = b_ptr[b_row_u4 * 2ul];
            const ushort4 w3 = b_ptr[b_row_u4 * 3ul];
            acc[0][0] = fma(sc4.x, w4a16_qdot16(w0, a0, a1, a2, a3), fma(bi4.x, sum_x, acc[0][0]));
            acc[1][0] = fma(sc4.y, w4a16_qdot16(w1, a0, a1, a2, a3), fma(bi4.y, sum_x, acc[1][0]));
            acc[2][0] = fma(sc4.z, w4a16_qdot16(w2, a0, a1, a2, a3), fma(bi4.z, sum_x, acc[2][0]));
            acc[3][0] = fma(sc4.w, w4a16_qdot16(w3, a0, a1, a2, a3), fma(bi4.w, sum_x, acc[3][0]));

            a_ptr += 512u;
            b_ptr += 32u;
            s_ptr += s_step;
            z_ptr += s_step;
          }
        } else {
          for (uint k = tiisg * 16u; k < K; k += 512u) {
            float4 a0, a1, a2, a3;
            w4a16_load_act16(a_ptr, a_al16, a0, a1, a2, a3);
            const float sum_x = ((a0.x + a0.y) + (a0.z + a0.w)) +
                                ((a1.x + a1.y) + (a1.z + a1.w)) +
                                ((a2.x + a2.y) + (a2.z + a2.w)) +
                                ((a3.x + a3.y) + (a3.z + a3.w));
            a0 *= kActDiv;
            a1 *= kActDiv;
            a2 *= kActDiv;
            a3 *= kActDiv;

            const float4 sc4 = w4a16_load_vec4(s_ptr, sz_al4);
            float4 bi4;
            if (no_zeros) {
              bi4 = -8.0f * sc4;
            } else {
              const float4 z4 = w4a16_load_vec4(z_ptr, sz_al4);
              bi4 = canon_zp ? (-z4 * sc4) : fma(-8.0f, sc4, z4);
            }

            const ushort4 w0 = b_ptr[0];
            const ushort4 w1 = b_ptr[b_row_u4];
            const ushort4 w2 = b_ptr[b_row_u4 * 2ul];
            const ushort4 w3 = b_ptr[b_row_u4 * 3ul];
            acc[0][0] = fma(sc4.x, w4a16_qdot16(w0, a0, a1, a2, a3), fma(bi4.x, sum_x, acc[0][0]));
            acc[1][0] = fma(sc4.y, w4a16_qdot16(w1, a0, a1, a2, a3), fma(bi4.y, sum_x, acc[1][0]));
            acc[2][0] = fma(sc4.z, w4a16_qdot16(w2, a0, a1, a2, a3), fma(bi4.z, sum_x, acc[2][0]));
            acc[3][0] = fma(sc4.w, w4a16_qdot16(w3, a0, a1, a2, a3), fma(bi4.w, sum_x, acc[3][0]));

            a_ptr += 512u;
            b_ptr += 32u;
            s_ptr += s_step;
            z_ptr += s_step;
          }
        }
      } else if (b_al8 && split_sz && scales_ng && (n_base + 3u < N)) {
        // Low-register aligned [N, G] decode path: single base weight/scale/
        // zero pointers + row strides and 2-deep weight prefetch.
        device const T *a_ptr = a_base + tiisg * 16u;
        device const ushort4 *b_ptr =
            reinterpret_cast<device const ushort4 *>(b_row[0] + tiisg * 8u);
        const ulong b_row_u4 = ulong(half_K >> 3);
        const uint g0 = (tiisg * 16u) >> gshift;
        const uint g_step = 512u >> gshift;
        const ulong s_stride = ulong(num_groups);
        device const T *s_ptr = S + ulong(n_base) * s_stride + g0;
        device const T *z_ptr = Z + ulong(n_base) * s_stride + g0;

        for (uint k = tiisg * 16u; k < K; k += 512u) {
          float4 a0, a1, a2, a3;
          w4a16_load_act16(a_ptr, a_al16, a0, a1, a2, a3);
          const float sum_x = ((a0.x + a0.y) + (a0.z + a0.w)) +
                              ((a1.x + a1.y) + (a1.z + a1.w)) +
                              ((a2.x + a2.y) + (a2.z + a2.w)) +
                              ((a3.x + a3.y) + (a3.z + a3.w));
          a0 *= kActDiv;
          a1 *= kActDiv;
          a2 *= kActDiv;
          a3 *= kActDiv;

          const float4 sc4 = float4(float(s_ptr[0]), float(s_ptr[s_stride]),
                                    float(s_ptr[s_stride * 2ul]),
                                    float(s_ptr[s_stride * 3ul]));
          float4 bi4;
          if (no_zeros) {
            bi4 = -8.0f * sc4;
          } else {
            const float4 z4 = float4(float(z_ptr[0]), float(z_ptr[s_stride]),
                                     float(z_ptr[s_stride * 2ul]),
                                     float(z_ptr[s_stride * 3ul]));
            bi4 = canon_zp ? (-z4 * sc4) : fma(-8.0f, sc4, z4);
          }

          ushort4 w0 = b_ptr[0];
          ushort4 w1 = b_ptr[b_row_u4];
          acc[0][0] = fma(sc4.x, w4a16_qdot16(w0, a0, a1, a2, a3), fma(bi4.x, sum_x, acc[0][0]));
          w0 = b_ptr[b_row_u4 * 2ul];
          acc[1][0] = fma(sc4.y, w4a16_qdot16(w1, a0, a1, a2, a3), fma(bi4.y, sum_x, acc[1][0]));
          w1 = b_ptr[b_row_u4 * 3ul];
          acc[2][0] = fma(sc4.z, w4a16_qdot16(w0, a0, a1, a2, a3), fma(bi4.z, sum_x, acc[2][0]));
          acc[3][0] = fma(sc4.w, w4a16_qdot16(w1, a0, a1, a2, a3), fma(bi4.w, sum_x, acc[3][0]));

          a_ptr += 512u;
          b_ptr += 32u;
          s_ptr += g_step;
          z_ptr += g_step;
        }
      } else {
        for (uint k = tiisg * 16u; k < k_aligned; k += 512u) {
          float4 a0, a1, a2, a3;
          w4a16_load_act16(a_base + k, a_al16, a0, a1, a2, a3);
          const float sum_x = ((a0.x + a0.y) + (a0.z + a0.w)) +
                              ((a1.x + a1.y) + (a1.z + a1.w)) +
                              ((a2.x + a2.y) + (a2.z + a2.w)) +
                              ((a3.x + a3.y) + (a3.z + a3.w));
          a0 *= kActDiv;
          a1 *= kActDiv;
          a2 *= kActDiv;
          a3 *= kActDiv;

          const uint g = k >> gshift;
          const uint k_byte = k >> 1;

          #pragma unroll
          for (uint r = 0; r < 4u; ++r) {
            float sc, bias;
            w4a16_load_sc_bias(S, Z, g, nr[r], N, num_groups, split_sz, flags, sc, bias);
            ushort4 w4 = w4a16_load_u16x4(b_row[r] + k_byte, b_al8);
            float raw = w4a16_qdot16(w4, a0, a1, a2, a3);
            acc[r][0] = fma(sc, raw, fma(bias, sum_x, acc[r][0]));
          }
        }

        const uint kt = k_aligned + tiisg * 16u;
        if (kt < K) {
          float4 a0, a1, a2, a3;
          w4a16_load_act16(a_base + kt, a_al16, a0, a1, a2, a3);
          const float sum_x = ((a0.x + a0.y) + (a0.z + a0.w)) +
                              ((a1.x + a1.y) + (a1.z + a1.w)) +
                              ((a2.x + a2.y) + (a2.z + a2.w)) +
                              ((a3.x + a3.y) + (a3.z + a3.w));
          a0 *= kActDiv;
          a1 *= kActDiv;
          a2 *= kActDiv;
          a3 *= kActDiv;

          const uint g = kt >> gshift;
          const uint k_byte = kt >> 1;

          #pragma unroll
          for (uint r = 0; r < 4u; ++r) {
            float sc, bias;
            w4a16_load_sc_bias(S, Z, g, nr[r], N, num_groups, split_sz, flags, sc, bias);
            ushort4 w4 = w4a16_load_u16x4(b_row[r] + k_byte, b_al8);
            float raw = w4a16_qdot16(w4, a0, a1, a2, a3);
            acc[r][0] = fma(sc, raw, fma(bias, sum_x, acc[r][0]));
          }
        }
      }
    } else {
      // Multi-row decode (M_TILE = 4 or 8): keep compact ushort4 weights in
      // registers and reuse across all M_TILE activation rows.
      for (uint k = tiisg * 16u; k < k_aligned; k += 512u) {
        const uint g = k >> gshift;
        const uint k_byte = k >> 1;
        ushort4 w4[4];
        float sc[4], bias[4];
        #pragma unroll
        for (uint r = 0; r < 4u; ++r) {
          w4a16_load_sc_bias(S, Z, g, nr[r], N, num_groups, split_sz, flags, sc[r], bias[r]);
          w4[r] = w4a16_load_u16x4(b_row[r] + k_byte, b_al8);
        }

        #pragma unroll
        for (uint im = 0; im < M_TILE; ++im) {
          if (im < m_count) {
            device const T *a_ptr = A + ulong(m_base + im) * ulong(K) + k;
            float4 a0, a1, a2, a3;
            w4a16_load_act16(a_ptr, a_al16, a0, a1, a2, a3);
            const float sum_x = ((a0.x + a0.y) + (a0.z + a0.w)) +
                                ((a1.x + a1.y) + (a1.z + a1.w)) +
                                ((a2.x + a2.y) + (a2.z + a2.w)) +
                                ((a3.x + a3.y) + (a3.z + a3.w));
            a0 *= kActDiv;
            a1 *= kActDiv;
            a2 *= kActDiv;
            a3 *= kActDiv;
            #pragma unroll
            for (uint r = 0; r < 4u; ++r) {
              float raw = w4a16_qdot16(w4[r], a0, a1, a2, a3);
              acc[r][im] = fma(sc[r], raw, fma(bias[r], sum_x, acc[r][im]));
            }
          }
        }
      }

      const uint kt = k_aligned + tiisg * 16u;
      if (kt < K) {
        const uint g = kt >> gshift;
        const uint k_byte = kt >> 1;
        ushort4 w4[4];
        float sc[4], bias[4];
        #pragma unroll
        for (uint r = 0; r < 4u; ++r) {
          w4a16_load_sc_bias(S, Z, g, nr[r], N, num_groups, split_sz, flags, sc[r], bias[r]);
          w4[r] = w4a16_load_u16x4(b_row[r] + k_byte, b_al8);
        }

        #pragma unroll
        for (uint im = 0; im < M_TILE; ++im) {
          if (im < m_count) {
            device const T *a_ptr = A + ulong(m_base + im) * ulong(K) + kt;
            float4 a0, a1, a2, a3;
            w4a16_load_act16(a_ptr, a_al16, a0, a1, a2, a3);
            const float sum_x = ((a0.x + a0.y) + (a0.z + a0.w)) +
                                ((a1.x + a1.y) + (a1.z + a1.w)) +
                                ((a2.x + a2.y) + (a2.z + a2.w)) +
                                ((a3.x + a3.y) + (a3.z + a3.w));
            a0 *= kActDiv;
            a1 *= kActDiv;
            a2 *= kActDiv;
            a3 *= kActDiv;
            #pragma unroll
            for (uint r = 0; r < 4u; ++r) {
              float raw = w4a16_qdot16(w4[r], a0, a1, a2, a3);
              acc[r][im] = fma(sc[r], raw, fma(bias[r], sum_x, acc[r][im]));
            }
          }
        }
      }
    }
  } else {
    // General even-K path (2 codes per byte).
    for (uint k = tiisg * 2u; k < K; k += 64u) {
      const uint g = k >> gshift;
      const uint k_byte = k >> 1;
      float w0[4], w1[4];
      #pragma unroll
      for (uint r = 0; r < 4u; ++r) {
        float sc, bias;
        w4a16_load_sc_bias(S, Z, g, nr[r], N, num_groups, split_sz, flags, sc, bias);
        uchar bv = b_row[r][k_byte];
        w0[r] = fma(float(bv & 0x0Fu), sc, bias);
        w1[r] = fma(float(bv & 0xF0u), sc * (1.0f / 16.0f), bias);
      }
      #pragma unroll
      for (uint im = 0; im < M_TILE; ++im) {
        if (im < m_count) {
          device const T *a_ptr = A + ulong(m_base + im) * ulong(K) + k;
          float av0 = float(a_ptr[0]);
          float av1 = float(a_ptr[1]);
          #pragma unroll
          for (uint r = 0; r < 4u; ++r) {
            acc[r][im] = fma(av0, w0[r], fma(av1, w1[r], acc[r][im]));
          }
        }
      }
    }
  }

  #pragma unroll
  for (uint r = 0; r < 4u; ++r) {
    uint gn = n_base + r;
    if (gn >= N) break;
    const float ob = has_out_bias ? float(out_bias[gn]) : 0.0f;
    #pragma unroll
    for (uint im = 0; im < M_TILE; ++im) {
      float tot = simd_sum(acc[r][im]);
      if (tiisg == 0u && im < m_count) {
        output[ulong(m_base + im) * ulong(N) + ulong(gn)] = T(tot + ob);
      }
    }
  }
}

#define INSTANTIATE_W4A16_GEMV(DTYPE, MT)                                      \
  template [[host_name("w4a16_gemv_" #MT "_" #DTYPE)]] kernel void             \
  w4a16_gemv_kernel<DTYPE, MT>(                                                \
      device const DTYPE * A [[buffer(0)]],                                    \
      device const uchar * B [[buffer(1)]],                                    \
      device const DTYPE * S [[buffer(2)]],                                    \
      device const DTYPE * Z [[buffer(3)]],                                    \
      device const DTYPE * out_bias [[buffer(4)]],                             \
      device DTYPE * output [[buffer(5)]],                                     \
      constant W4A16Params & p [[buffer(6)]],                                  \
      uint2 tgpig [[threadgroup_position_in_grid]],                            \
      uint tiisg [[thread_index_in_simdgroup]],                                \
      uint sgitg [[simdgroup_index_in_threadgroup]])

INSTANTIATE_W4A16_GEMV(float, 1);
INSTANTIATE_W4A16_GEMV(float, 4);
INSTANTIATE_W4A16_GEMV(float, 8);
INSTANTIATE_W4A16_GEMV(half, 1);
INSTANTIATE_W4A16_GEMV(half, 4);
INSTANTIATE_W4A16_GEMV(half, 8);
INSTANTIATE_W4A16_GEMV(bfloat, 1);
INSTANTIATE_W4A16_GEMV(bfloat, 4);
INSTANTIATE_W4A16_GEMV(bfloat, 8);

template <typename T>
inline void w4a16_load_u128_f32x8(device const T *ptr,
                                  thread float4 &lo,
                                  thread float4 &hi);

template <>
inline void w4a16_load_u128_f32x8<half>(device const half *ptr,
                                        thread float4 &lo,
                                        thread float4 &hi) {
  const uint4 u = *reinterpret_cast<device const uint4 *>(ptr);
  lo = float4(as_type<half4>(u.xy));
  hi = float4(as_type<half4>(u.zw));
}

template <>
inline void w4a16_load_u128_f32x8<bfloat>(device const bfloat *ptr,
                                          thread float4 &lo,
                                          thread float4 &hi) {
  const uint4 u = *reinterpret_cast<device const uint4 *>(ptr);
  lo = float4(as_type<float>(u.x << 16u), as_type<float>(u.x & 0xFFFF0000u),
              as_type<float>(u.y << 16u), as_type<float>(u.y & 0xFFFF0000u));
  hi = float4(as_type<float>(u.z << 16u), as_type<float>(u.z & 0xFFFF0000u),
              as_type<float>(u.w << 16u), as_type<float>(u.w & 0xFFFF0000u));
}

template <typename T>
inline void w4a16_store_u128_f32x8(device T *ptr, float4 lo, float4 hi);

template <>
inline void w4a16_store_u128_f32x8<half>(device half *ptr,
                                         float4 lo,
                                         float4 hi) {
  *reinterpret_cast<device uint4 *>(ptr) =
      uint4(as_type<uint2>(half4(lo)), as_type<uint2>(half4(hi)));
}

template <>
inline void w4a16_store_u128_f32x8<bfloat>(device bfloat *ptr,
                                           float4 lo,
                                           float4 hi) {
  *reinterpret_cast<device uint4 *>(ptr) =
      uint4(as_type<uint2>(bfloat4(lo)), as_type<uint2>(bfloat4(hi)));
}

template <typename T>
inline float4 w4a16_load_v4_f32_fast(device const T *ptr);

template <>
inline float4 w4a16_load_v4_f32_fast<half>(device const half *ptr) {
  return float4(*reinterpret_cast<device const half4 *>(ptr));
}

template <>
inline float4 w4a16_load_v4_f32_fast<bfloat>(device const bfloat *ptr) {
  return float4(*reinterpret_cast<device const bfloat4 *>(ptr));
}

// Lean 4-row-per-simdgroup (8 cols/TG, 64 threads) M=1 W4A16 GEMV for 16-bit
// half/bfloat. Uses 4 direct ushort4 row pointers, 1-cycle bit-shift 64-bit
// loads for [G, N] scales & zeros, weight loads issued ahead of prescale ALU,
// and a single 64-bit output store per simdgroup.
template <typename T>
[[kernel, max_total_threads_per_threadgroup(64)]]
void w4a16_gemv_1_fast_kernel(
    device const T *A [[buffer(0)]],
    device const uchar *B [[buffer(1)]],
    device const T *S [[buffer(2)]],
    device const T *Z [[buffer(3)]],
    device const T *out_bias [[buffer(4)]],
    device T *output [[buffer(5)]],
    constant W4A16Params &p [[buffer(6)]],
    uint2 tgpig [[threadgroup_position_in_grid]],
    uint tiisg [[thread_index_in_simdgroup]],
    uint sgitg [[simdgroup_index_in_threadgroup]]) {
  using V4 = typename BlockType<T>::type4;
  const uint K = p.K;
  const uint N = p.N;
  const uint n_base = (tgpig.x * 2u + sgitg) * 4u;
  if (n_base >= N) return;

  const uint gshift = p.group_shift;
  const uint flags = p.flags;
  const bool scales_ng = ((flags & 8u) != 0u);
  const bool has_out_bias = ((flags & 64u) != 0u);

  const uint half_K = K >> 1;
  const ulong b_row_u4 = ulong(half_K >> 3);
  device const T *a_ptr = A + tiisg * 16u;
  device const ushort4 *b0 = reinterpret_cast<device const ushort4 *>(
      B + ulong(n_base) * ulong(half_K) + tiisg * 8u);
  device const ushort4 *b1 = b0 + b_row_u4;
  device const ushort4 *b2 = b1 + b_row_u4;
  device const ushort4 *b3 = b2 + b_row_u4;

  const uint g0 = (tiisg * 16u) >> gshift;
  const uint g_step = 512u >> gshift;

  float acc0 = 0.0f, acc1 = 0.0f, acc2 = 0.0f, acc3 = 0.0f;

  constexpr float4 kActDiv =
      float4(1.0f, 1.0f / 16.0f, 1.0f / 256.0f, 1.0f / 4096.0f);

  if (!scales_ng) {
    const ulong s_step = ulong(g_step) * ulong(N);
    device const T *s_ptr = S + ulong(g0) * ulong(N) + ulong(n_base);
    device const T *z_ptr = Z + ulong(g0) * ulong(N) + ulong(n_base);

    for (uint k = tiisg * 16u; k < K; k += 512u) {
      const ushort4 w0 = *b0;
      const ushort4 w1 = *b1;
      const ushort4 w2 = *b2;
      const ushort4 w3 = *b3;
      const float4 sc = w4a16_load_v4_f32_fast(s_ptr);
      const float4 zp = w4a16_load_v4_f32_fast(z_ptr);
      float4 a0, a1, a2, a3;
      w4a16_load_act16(a_ptr, true, a0, a1, a2, a3);
      const float sum_x = ((a0.x + a0.y) + (a0.z + a0.w)) +
                          ((a1.x + a1.y) + (a1.z + a1.w)) +
                          ((a2.x + a2.y) + (a2.z + a2.w)) +
                          ((a3.x + a3.y) + (a3.z + a3.w));
      a0 *= kActDiv;
      a1 *= kActDiv;
      a2 *= kActDiv;
      a3 *= kActDiv;
      const float4 bi = fma(-8.0f, sc, zp);

      acc0 = fma(sc.x, w4a16_qdot16(w0, a0, a1, a2, a3), fma(bi.x, sum_x, acc0));
      acc1 = fma(sc.y, w4a16_qdot16(w1, a0, a1, a2, a3), fma(bi.y, sum_x, acc1));
      acc2 = fma(sc.z, w4a16_qdot16(w2, a0, a1, a2, a3), fma(bi.z, sum_x, acc2));
      acc3 = fma(sc.w, w4a16_qdot16(w3, a0, a1, a2, a3), fma(bi.w, sum_x, acc3));

      a_ptr += 512u;
      b0 += 32u;
      b1 += 32u;
      b2 += 32u;
      b3 += 32u;
      s_ptr += s_step;
      z_ptr += s_step;
    }
  } else {
    const ulong s_stride = ulong(p.num_groups);
    device const T *s0 = S + ulong(n_base) * s_stride + g0;
    device const T *s1 = s0 + s_stride;
    device const T *s2 = s1 + s_stride;
    device const T *s3 = s2 + s_stride;
    device const T *z0 = Z + ulong(n_base) * s_stride + g0;
    device const T *z1 = z0 + s_stride;
    device const T *z2 = z1 + s_stride;
    device const T *z3 = z2 + s_stride;

    for (uint k = tiisg * 16u; k < K; k += 512u) {
      const ushort4 w0 = *b0;
      const ushort4 w1 = *b1;
      const ushort4 w2 = *b2;
      const ushort4 w3 = *b3;
      const float4 sc = float4(float(*s0), float(*s1), float(*s2), float(*s3));
      const float4 zp = float4(float(*z0), float(*z1), float(*z2), float(*z3));
      float4 a0, a1, a2, a3;
      w4a16_load_act16(a_ptr, true, a0, a1, a2, a3);
      const float sum_x = ((a0.x + a0.y) + (a0.z + a0.w)) +
                          ((a1.x + a1.y) + (a1.z + a1.w)) +
                          ((a2.x + a2.y) + (a2.z + a2.w)) +
                          ((a3.x + a3.y) + (a3.z + a3.w));
      a0 *= kActDiv;
      a1 *= kActDiv;
      a2 *= kActDiv;
      a3 *= kActDiv;
      const float4 bi = fma(-8.0f, sc, zp);

      acc0 = fma(sc.x, w4a16_qdot16(w0, a0, a1, a2, a3), fma(bi.x, sum_x, acc0));
      acc1 = fma(sc.y, w4a16_qdot16(w1, a0, a1, a2, a3), fma(bi.y, sum_x, acc1));
      acc2 = fma(sc.z, w4a16_qdot16(w2, a0, a1, a2, a3), fma(bi.z, sum_x, acc2));
      acc3 = fma(sc.w, w4a16_qdot16(w3, a0, a1, a2, a3), fma(bi.w, sum_x, acc3));

      a_ptr += 512u;
      b0 += 32u;
      b1 += 32u;
      b2 += 32u;
      b3 += 32u;
      s0 += g_step; s1 += g_step; s2 += g_step; s3 += g_step;
      z0 += g_step; z1 += g_step; z2 += g_step; z3 += g_step;
    }
  }

  float4 out_v(simd_sum(acc0), simd_sum(acc1), simd_sum(acc2), simd_sum(acc3));
  if (tiisg == 0u) {
    if (has_out_bias) {
      out_v += w4a16_load_v4_f32_fast(out_bias + n_base);
    }
    *reinterpret_cast<device V4 *>(output + n_base) = V4(out_v);
  }
}

#define INSTANTIATE_W4A16_GEMV_FAST(DTYPE)                                     \
  template [[host_name("w4a16_gemv_1_fast_" #DTYPE)]] kernel void              \
  w4a16_gemv_1_fast_kernel<DTYPE>(                                             \
      device const DTYPE * A [[buffer(0)]],                                    \
      device const uchar * B [[buffer(1)]],                                    \
      device const DTYPE * S [[buffer(2)]],                                    \
      device const DTYPE * Z [[buffer(3)]],                                    \
      device const DTYPE * out_bias [[buffer(4)]],                             \
      device DTYPE * output [[buffer(5)]],                                     \
      constant W4A16Params & p [[buffer(6)]],                                  \
      uint2 tgpig [[threadgroup_position_in_grid]],                            \
      uint tiisg [[thread_index_in_simdgroup]],                                \
      uint sgitg [[simdgroup_index_in_threadgroup]])

INSTANTIATE_W4A16_GEMV_FAST(half);
INSTANTIATE_W4A16_GEMV_FAST(bfloat);

template <typename T>
inline float4 w4a16_unpack_u2_f32(uint2 u);

template <>
inline float4 w4a16_unpack_u2_f32<half>(uint2 u) {
  return float4(as_type<half4>(u));
}

template <>
inline float4 w4a16_unpack_u2_f32<bfloat>(uint2 u) {
  return float4(as_type<bfloat4>(u));
}

// High-bandwidth 32-nibble/lane (128-bit uint4 coalesced weight load) M=1 W4A16
// GEMV specialized on [G, N] vs [N, G] scale layout for K % 1024 == 0 and
// group_size >= 32 (e.g. 1x4096x4096_g64). Issues B, S, Z DRAM fetches up
// front in compact raw registers (4 regs for S+Z) to overlap full DRAM latency
// behind A load/prescale without register spill.
template <typename T, bool SCALES_NG>
[[kernel, max_total_threads_per_threadgroup(128)]]
void w4a16_gemv_1_fast32_kernel(
    device const T *A [[buffer(0)]],
    device const uchar *B [[buffer(1)]],
    device const T *S [[buffer(2)]],
    device const T *Z [[buffer(3)]],
    device const T *out_bias [[buffer(4)]],
    device T *output [[buffer(5)]],
    constant W4A16Params &p [[buffer(6)]],
    uint2 tgpig [[threadgroup_position_in_grid]],
    uint tiisg [[thread_index_in_simdgroup]],
    uint sgitg [[simdgroup_index_in_threadgroup]]) {
  using V4 = typename BlockType<T>::type4;
  const uint K = p.K;
  const uint N = p.N;
  const uint n_base = (tgpig.x * 4u + sgitg) * 4u;
  if (n_base >= N) return;

  const uint gshift = p.group_shift;
  const bool has_out_bias = ((p.flags & 64u) != 0u);

  const uint half_K = K >> 1;
  const ulong b_row_u4 = ulong(half_K >> 4);
  device const T *a_ptr = A + tiisg * 32u;
  device const uint4 *b_ptr = reinterpret_cast<device const uint4 *>(
      B + ulong(n_base) * ulong(half_K) + tiisg * 16u);

  const uint g0 = (tiisg * 32u) >> gshift;
  const uint g_step = 1024u >> gshift;

  float acc0 = 0.0f, acc1 = 0.0f, acc2 = 0.0f, acc3 = 0.0f;

  constexpr float4 kActDiv =
      float4(1.0f, 1.0f / 16.0f, 1.0f / 256.0f, 1.0f / 4096.0f);

  if (!SCALES_NG) {
    const ulong s_step = ulong(g_step) * ulong(N);
    device const T *s_ptr = S + ulong(g0) * ulong(N) + ulong(n_base);
    device const T *z_ptr = Z + ulong(g0) * ulong(N) + ulong(n_base);

    for (uint k = tiisg * 32u; k < K; k += 1024u) {
      const uint4 w0 = b_ptr[0];
      const uint4 w1 = b_ptr[b_row_u4];
      const uint4 w2 = b_ptr[b_row_u4 * 2ul];
      const uint4 w3 = b_ptr[b_row_u4 * 3ul];
      const uint2 sc_raw = *reinterpret_cast<device const uint2 *>(s_ptr);
      const uint2 zp_raw = *reinterpret_cast<device const uint2 *>(z_ptr);

      float4 a0, a1, a2, a3;
      w4a16_load_act16(a_ptr, true, a0, a1, a2, a3);
      float sum_x = ((a0.x + a0.y) + (a0.z + a0.w)) +
                    ((a1.x + a1.y) + (a1.z + a1.w)) +
                    ((a2.x + a2.y) + (a2.z + a2.w)) +
                    ((a3.x + a3.y) + (a3.z + a3.w));
      a0 *= kActDiv;
      a1 *= kActDiv;
      a2 *= kActDiv;
      a3 *= kActDiv;
      float q0 = w4a16_qdot16(as_type<ushort4>(w0.xy), a0, a1, a2, a3);
      float q1 = w4a16_qdot16(as_type<ushort4>(w1.xy), a0, a1, a2, a3);
      float q2 = w4a16_qdot16(as_type<ushort4>(w2.xy), a0, a1, a2, a3);
      float q3 = w4a16_qdot16(as_type<ushort4>(w3.xy), a0, a1, a2, a3);

      w4a16_load_act16(a_ptr + 16u, true, a0, a1, a2, a3);
      sum_x += ((a0.x + a0.y) + (a0.z + a0.w)) +
               ((a1.x + a1.y) + (a1.z + a1.w)) +
               ((a2.x + a2.y) + (a2.z + a2.w)) +
               ((a3.x + a3.y) + (a3.z + a3.w));
      a0 *= kActDiv;
      a1 *= kActDiv;
      a2 *= kActDiv;
      a3 *= kActDiv;
      q0 += w4a16_qdot16(as_type<ushort4>(w0.zw), a0, a1, a2, a3);
      q1 += w4a16_qdot16(as_type<ushort4>(w1.zw), a0, a1, a2, a3);
      q2 += w4a16_qdot16(as_type<ushort4>(w2.zw), a0, a1, a2, a3);
      q3 += w4a16_qdot16(as_type<ushort4>(w3.zw), a0, a1, a2, a3);

      const float4 sc = w4a16_unpack_u2_f32<T>(sc_raw);
      const float4 zp = w4a16_unpack_u2_f32<T>(zp_raw);
      const float4 bi = fma(-8.0f, sc, zp);
      acc0 = fma(sc.x, q0, fma(bi.x, sum_x, acc0));
      acc1 = fma(sc.y, q1, fma(bi.y, sum_x, acc1));
      acc2 = fma(sc.z, q2, fma(bi.z, sum_x, acc2));
      acc3 = fma(sc.w, q3, fma(bi.w, sum_x, acc3));

      a_ptr += 1024u;
      b_ptr += 32u;
      s_ptr += s_step;
      z_ptr += s_step;
    }
  } else {
    const ulong s_stride = ulong(p.num_groups);
    device const T *s0 = S + ulong(n_base) * s_stride + g0;
    device const T *z0 = Z + ulong(n_base) * s_stride + g0;

    for (uint k = tiisg * 32u; k < K; k += 1024u) {
      const uint4 w0 = b_ptr[0];
      const uint4 w1 = b_ptr[b_row_u4];
      const uint4 w2 = b_ptr[b_row_u4 * 2ul];
      const uint4 w3 = b_ptr[b_row_u4 * 3ul];

      float4 a0, a1, a2, a3;
      w4a16_load_act16(a_ptr, true, a0, a1, a2, a3);
      float sum_x = ((a0.x + a0.y) + (a0.z + a0.w)) +
                    ((a1.x + a1.y) + (a1.z + a1.w)) +
                    ((a2.x + a2.y) + (a2.z + a2.w)) +
                    ((a3.x + a3.y) + (a3.z + a3.w));
      a0 *= kActDiv;
      a1 *= kActDiv;
      a2 *= kActDiv;
      a3 *= kActDiv;
      float q0 = w4a16_qdot16(as_type<ushort4>(w0.xy), a0, a1, a2, a3);
      float q1 = w4a16_qdot16(as_type<ushort4>(w1.xy), a0, a1, a2, a3);
      float q2 = w4a16_qdot16(as_type<ushort4>(w2.xy), a0, a1, a2, a3);
      float q3 = w4a16_qdot16(as_type<ushort4>(w3.xy), a0, a1, a2, a3);

      w4a16_load_act16(a_ptr + 16u, true, a0, a1, a2, a3);
      sum_x += ((a0.x + a0.y) + (a0.z + a0.w)) +
               ((a1.x + a1.y) + (a1.z + a1.w)) +
               ((a2.x + a2.y) + (a2.z + a2.w)) +
               ((a3.x + a3.y) + (a3.z + a3.w));
      a0 *= kActDiv;
      a1 *= kActDiv;
      a2 *= kActDiv;
      a3 *= kActDiv;
      q0 += w4a16_qdot16(as_type<ushort4>(w0.zw), a0, a1, a2, a3);
      q1 += w4a16_qdot16(as_type<ushort4>(w1.zw), a0, a1, a2, a3);
      q2 += w4a16_qdot16(as_type<ushort4>(w2.zw), a0, a1, a2, a3);
      q3 += w4a16_qdot16(as_type<ushort4>(w3.zw), a0, a1, a2, a3);

      const float4 sc = float4(float(s0[0]), float(s0[s_stride]),
                               float(s0[s_stride * 2ul]),
                               float(s0[s_stride * 3ul]));
      const float4 zp = float4(float(z0[0]), float(z0[s_stride]),
                               float(z0[s_stride * 2ul]),
                               float(z0[s_stride * 3ul]));
      const float4 bi = fma(-8.0f, sc, zp);
      acc0 = fma(sc.x, q0, fma(bi.x, sum_x, acc0));
      acc1 = fma(sc.y, q1, fma(bi.y, sum_x, acc1));
      acc2 = fma(sc.z, q2, fma(bi.z, sum_x, acc2));
      acc3 = fma(sc.w, q3, fma(bi.w, sum_x, acc3));

      a_ptr += 1024u;
      b_ptr += 32u;
      s0 += g_step;
      z0 += g_step;
    }
  }

  float4 out_v(simd_sum(acc0), simd_sum(acc1), simd_sum(acc2), simd_sum(acc3));
  if (tiisg == 0u) {
    if (has_out_bias) {
      out_v += w4a16_load_v4_f32_fast(out_bias + n_base);
    }
    *reinterpret_cast<device V4 *>(output + n_base) = V4(out_v);
  }
}

#define INSTANTIATE_W4A16_GEMV_FAST32(DTYPE, TAG, SNG)                         \
  template [[host_name("w4a16_gemv_1_fast32_" #TAG "_" #DTYPE)]] kernel void   \
  w4a16_gemv_1_fast32_kernel<DTYPE, SNG>(                                      \
      device const DTYPE * A [[buffer(0)]],                                    \
      device const uchar * B [[buffer(1)]],                                    \
      device const DTYPE * S [[buffer(2)]],                                    \
      device const DTYPE * Z [[buffer(3)]],                                    \
      device const DTYPE * out_bias [[buffer(4)]],                             \
      device DTYPE * output [[buffer(5)]],                                     \
      constant W4A16Params & p [[buffer(6)]],                                  \
      uint2 tgpig [[threadgroup_position_in_grid]],                            \
      uint tiisg [[thread_index_in_simdgroup]],                                \
      uint sgitg [[simdgroup_index_in_threadgroup]])

INSTANTIATE_W4A16_GEMV_FAST32(half, gn, false);
INSTANTIATE_W4A16_GEMV_FAST32(bfloat, gn, false);
INSTANTIATE_W4A16_GEMV_FAST32(half, ng, true);
INSTANTIATE_W4A16_GEMV_FAST32(bfloat, ng, true);

// Zero-shift dequantize of 8 packed int4 nibbles (1 uint32 word) into 8
// contiguous threadgroup T elements using two vectorized 4-element stores.
template <typename T>
inline void w4a16_dequant_u32_to_smem(uint w,
                                      float sc0,
                                      float sc1,
                                      float bias,
                                      threadgroup T *dst) {
  using Vec4T = typename BlockType<T>::type4;
  const uint b0 = w & 0xFFu;
  const uint b1 = (w >> 8) & 0xFFu;
  const uint b2 = (w >> 16) & 0xFFu;
  const uint b3 = (w >> 24);
  *reinterpret_cast<threadgroup Vec4T *>(dst + 0u) = Vec4T(
      T(fma(float(b0 & 0x0Fu), sc0, bias)),
      T(fma(float(b0 & 0xF0u), sc1, bias)),
      T(fma(float(b1 & 0x0Fu), sc0, bias)),
      T(fma(float(b1 & 0xF0u), sc1, bias)));
  *reinterpret_cast<threadgroup Vec4T *>(dst + 4u) = Vec4T(
      T(fma(float(b2 & 0x0Fu), sc0, bias)),
      T(fma(float(b2 & 0xF0u), sc1, bias)),
      T(fma(float(b3 & 0x0Fu), sc0, bias)),
      T(fma(float(b3 & 0xF0u), sc1, bias)));
}

// Adaptive L2/SLC-friendly 2D tile swizzle: walks M-inner on wide prefill
// shapes (tiles_m <= 8 && tiles_n > tiles_m) so every M-tile sharing the same
// quantized B panel hits L2 back-to-back, and groups 4-wide N-panels otherwise.
template <uint BM, uint BN>
inline uint2 quant_swizzle_tile_2d(uint2 tgid_xy, uint M, uint N) {
  const uint tiles_n = (N + BN - 1u) / BN;
  const uint tiles_m = (M + BM - 1u) / BM;
  const uint linear_id = tgid_xy.y * tiles_n + tgid_xy.x;
  if (tiles_m <= 8u && tiles_n > tiles_m) {
    return uint2(linear_id / tiles_m, linear_id % tiles_m);
  }
  constexpr uint group_n = 4u;
  const uint tiles_per_group = tiles_m * group_n;
  const uint group_id = linear_id / tiles_per_group;
  const uint first_n = group_id * group_n;
  const uint group_width = min(group_n, tiles_n - first_n);
  const uint id_in_group = linear_id - group_id * tiles_per_group;
  const uint tile_m = id_in_group / group_width;
  const uint tile_n = first_n + (id_in_group % group_width);
  return uint2(tile_n, tile_m);
}

// Upgraded Metal 3.2 tiled simdgroup_matrix W4A16 GEMM for M > 8 prefill.
// Tile: BM = 64, BN = 64, BK = 32, 4 simdgroups (2x2 layout, 32x32/sg).
// Dequantizes ONLY B into bank-padded smem [BN x 40] (zero-shift) while
// loading A directly from device/L1 via simdgroup_load on interior tiles!
template <typename T>
kernel void w4a16_gemm_kernel(
    device const T *A [[buffer(0)]],
    device const uchar *B [[buffer(1)]],
    device const T *S [[buffer(2)]],
    device const T *Z [[buffer(3)]],
    device const T *out_bias [[buffer(4)]],
    device T *output [[buffer(5)]],
    constant W4A16Params &p [[buffer(6)]],
    uint2 tgpig [[threadgroup_position_in_grid]],
    uint tiitg [[thread_index_in_threadgroup]],
    uint sgitg [[simdgroup_index_in_threadgroup]]) {
  constexpr uint BM = 64u;
  constexpr uint BN = 64u;
  constexpr uint BK = 32u;
  constexpr uint BK_STRIDE = 40u; // 64 * 40 * sizeof(T): 5120B (16b) / 10240B (32b)
  constexpr uint SMEM_UINT4S = (is_same_v<T, float> ? 20480u : 16384u) / 16u;
  threadgroup uint4 smem_raw[SMEM_UINT4S];
  threadgroup uchar *smem = reinterpret_cast<threadgroup uchar *>(smem_raw);

  using Tsimd8x8 = typename BlockType<T>::simdgroup_type8x8;

  const uint M = p.M;
  const uint K = p.K;
  const uint N = p.N;
  const uint gshift = p.group_shift;
  const uint num_groups = p.num_groups;
  const uint flags = p.flags;
  const bool split_sz = (p.split_sz != 0u);
  const bool b_al8 = ((flags & 1u) != 0u);
  const bool has_out_bias = ((flags & 64u) != 0u);
  const uint half_K = K >> 1;

  const uint2 sw = quant_swizzle_tile_2d<BM, BN>(tgpig, M, N);
  const uint n0 = sw.x * BN;
  const uint m0 = sw.y * BM;
  if (m0 >= M || n0 >= N) return;

  threadgroup T *Bs = reinterpret_cast<threadgroup T *>(smem);
  threadgroup T *As = reinterpret_cast<threadgroup T *>(smem + BN * BK_STRIDE * sizeof(T));

  const uint sg_m = sgitg >> 1; // 0..1 -> 32 rows (4x8)
  const uint sg_n = sgitg & 1u; // 0..1 -> 32 cols (4x8)

  simdgroup_float8x8 acc[4][4];
  #pragma unroll
  for (uint im = 0; im < 4u; ++im) {
    #pragma unroll
    for (uint in = 0; in < 4u; ++in) {
      acc[im][in] = make_filled_simdgroup_matrix<float, 8>(0.0f);
    }
  }

  // 128 threads cooperatively dequantize B [64 x 32]: 2 threads/row, 16 elems/thread.
  const uint b_nloc = tiitg >> 1;        // 0..63
  const uint b_kloc = (tiitg & 1u) << 4; // 0 or 16
  const uint gn = n0 + b_nloc;
  const bool m_interior = (m0 + BM <= M);

  for (uint k0 = 0u; k0 < K; k0 += BK) {
    const bool direct_a = m_interior && (k0 + BK <= K);

    // Stage A into smem ONLY on boundary/tail tiles; interior tiles load A
    // directly from device/L1 via simdgroup_load (zero A smem double-trip).
    if (!direct_a) {
      const uint a_row = tiitg >> 1;        // 0..63
      const uint a_kloc = (tiitg & 1u) << 4; // 0 or 16
      const uint gr = m0 + a_row;
      threadgroup T *a_dst = As + a_row * BK_STRIDE + a_kloc;
      if (gr < M) {
        device const T *a_src = A + ulong(gr) * ulong(K) + k0 + a_kloc;
        #pragma unroll
        for (uint i = 0; i < 16u; ++i) {
          a_dst[i] = (k0 + a_kloc + i < K) ? a_src[i] : T(0);
        }
      } else {
        #pragma unroll
        for (uint i = 0; i < 16u; ++i) {
          a_dst[i] = T(0);
        }
      }
    }

    // Cooperative load + zero-shift int4 dequantize of Bs [64 x 32] (row-major along K).
    {
      threadgroup T *b_dst = Bs + b_nloc * BK_STRIDE + b_kloc;
      const uint gk_base = k0 + b_kloc;
      if (gn < N && gk_base + 16u <= K) {
        const uint g = gk_base >> gshift;
        float sc, bias;
        w4a16_load_sc_bias(S, Z, g, gn, N, num_groups, split_sz, flags, sc, bias);
        const float sc0 = sc;
        const float sc1 = sc * (1.0f / 16.0f);
        device const uchar *b_src = B + ulong(gn) * ulong(half_K) + (gk_base >> 1);
        uint2 w2;
        if (b_al8) {
          w2 = *reinterpret_cast<device const uint2 *>(b_src);
        } else {
          w2.x = uint(b_src[0]) | (uint(b_src[1]) << 8) |
                 (uint(b_src[2]) << 16) | (uint(b_src[3]) << 24);
          w2.y = uint(b_src[4]) | (uint(b_src[5]) << 8) |
                 (uint(b_src[6]) << 16) | (uint(b_src[7]) << 24);
        }
        w4a16_dequant_u32_to_smem(w2.x, sc0, sc1, bias, b_dst + 0u);
        w4a16_dequant_u32_to_smem(w2.y, sc0, sc1, bias, b_dst + 8u);
      } else if (gn < N && gk_base < K) {
        const uint g = gk_base >> gshift;
        float sc, bias;
        w4a16_load_sc_bias(S, Z, g, gn, N, num_groups, split_sz, flags, sc, bias);
        const float sc0 = sc;
        const float sc1 = sc * (1.0f / 16.0f);
        const uint valid_bytes = (K - gk_base) >> 1;
        device const uchar *b_src = B + ulong(gn) * ulong(half_K) + (gk_base >> 1);
        #pragma unroll
        for (uint b = 0; b < 8u; ++b) {
          if (b < valid_bytes) {
            uchar bv = b_src[b];
            b_dst[b * 2u + 0u] = T(fma(float(bv & 0x0Fu), sc0, bias));
            b_dst[b * 2u + 1u] = T(fma(float(bv & 0xF0u), sc1, bias));
          } else {
            b_dst[b * 2u + 0u] = T(0);
            b_dst[b * 2u + 1u] = T(0);
          }
        }
      } else {
        #pragma unroll
        for (uint i = 0; i < 16u; ++i) {
          b_dst[i] = T(0);
        }
      }
    }

    threadgroup_barrier(mem_flags::mem_threadgroup);

    // 4 steps of 8x8 simdgroup outer-product MMA across BK = 32.
    #pragma unroll
    for (uint kk = 0u; kk < BK; kk += 8u) {
      Tsimd8x8 ma[4];
      Tsimd8x8 mb[4];
      if (direct_a) {
        device const T *a_sg = A + ulong(m0 + sg_m * 32u) * ulong(K) + ulong(k0 + kk);
        simdgroup_load(ma[0], a_sg + 0ul * ulong(K), ulong(K));
        simdgroup_load(ma[1], a_sg + 8ul * ulong(K), ulong(K));
        simdgroup_load(ma[2], a_sg + 16ul * ulong(K), ulong(K));
        simdgroup_load(ma[3], a_sg + 24ul * ulong(K), ulong(K));
      } else {
        threadgroup const T *a_sg = As + (sg_m * 32u) * BK_STRIDE + kk;
        simdgroup_load(ma[0], a_sg + 0u * BK_STRIDE, ulong(BK_STRIDE));
        simdgroup_load(ma[1], a_sg + 8u * BK_STRIDE, ulong(BK_STRIDE));
        simdgroup_load(ma[2], a_sg + 16u * BK_STRIDE, ulong(BK_STRIDE));
        simdgroup_load(ma[3], a_sg + 24u * BK_STRIDE, ulong(BK_STRIDE));
      }
      threadgroup const T *b_sg = Bs + (sg_n * 32u) * BK_STRIDE + kk;
      simdgroup_load(mb[0], b_sg + 0u * BK_STRIDE, ulong(BK_STRIDE), ulong2(0, 0), true);
      simdgroup_load(mb[1], b_sg + 8u * BK_STRIDE, ulong(BK_STRIDE), ulong2(0, 0), true);
      simdgroup_load(mb[2], b_sg + 16u * BK_STRIDE, ulong(BK_STRIDE), ulong2(0, 0), true);
      simdgroup_load(mb[3], b_sg + 24u * BK_STRIDE, ulong(BK_STRIDE), ulong2(0, 0), true);

      #pragma unroll
      for (uint im = 0; im < 4u; ++im) {
        #pragma unroll
        for (uint in = 0; in < 4u; ++in) {
          simdgroup_multiply_accumulate(acc[im][in], ma[im], mb[in], acc[im][in]);
        }
      }
    }

    threadgroup_barrier(mem_flags::mem_threadgroup);
  }

  // Epilogue: stage 64x64 float tile in threadgroup memory (16384B), coalesced write.
  threadgroup float *Cs = reinterpret_cast<threadgroup float *>(smem);
  #pragma unroll
  for (uint im = 0; im < 4u; ++im) {
    #pragma unroll
    for (uint in = 0; in < 4u; ++in) {
      simdgroup_store(acc[im][in],
                      Cs + (sg_m * 32u + im * 8u) * BN + (sg_n * 32u + in * 8u),
                      ulong(BN));
    }
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);

  for (uint idx = tiitg; idx < BM * BN; idx += 128u) {
    uint r = idx >> 6;
    uint c = idx & 63u;
    uint gr = m0 + r;
    uint gc = n0 + c;
    if (gr < M && gc < N) {
      float val = Cs[idx];
      if (has_out_bias) val += float(out_bias[gc]);
      output[ulong(gr) * ulong(N) + ulong(gc)] = T(val);
    }
  }
}

#define INSTANTIATE_W4A16_GEMM(DTYPE)                                          \
  template [[host_name("w4a16_gemm_" #DTYPE)]] kernel void                     \
  w4a16_gemm_kernel<DTYPE>(                                                    \
      device const DTYPE * A [[buffer(0)]],                                    \
      device const uchar * B [[buffer(1)]],                                    \
      device const DTYPE * S [[buffer(2)]],                                    \
      device const DTYPE * Z [[buffer(3)]],                                    \
      device const DTYPE * out_bias [[buffer(4)]],                             \
      device DTYPE * output [[buffer(5)]],                                     \
      constant W4A16Params & p [[buffer(6)]],                                  \
      uint2 tgpig [[threadgroup_position_in_grid]],                            \
      uint tiitg [[thread_index_in_threadgroup]],                              \
      uint sgitg [[simdgroup_index_in_threadgroup]])

INSTANTIATE_W4A16_GEMM(float);
INSTANTIATE_W4A16_GEMM(half);
INSTANTIATE_W4A16_GEMM(bfloat);

#if TP_QUANT_HAS_MPP
// ---------------------------------------------------------------------------
// Metal 4 MPP Neural-Accelerator W4A16 Prefill GEMM (M > 8)
//
// Tile: BM = 32 or 64, BN = 64, BK = 64, NSG = 4 (128 threads/TG).
// Streams A directly from device memory via 64-bit pointer offset (zero A smem
// copy, zero 2 GiB slice overflow) and dequantizes ONLY B into bank-padded
// threadgroup memory (double-buffered for 16-bit T with 1 barrier per BK=64
// step and register-prefetched uint4 packed weights overlapped with MMA).
// ---------------------------------------------------------------------------

template <typename T, typename AViewT, typename BViewT, typename OpT,
          typename AccCoopT, typename OutViewT>
inline void quant_store_coop_tile(thread OpT &op,
                                  thread AccCoopT &res,
                                  OutViewT c_view) {
  if IF_CONSTEXPR (is_same_v<T, float>) {
    res.store(c_view);
  } else {
    auto out_ct = op.template get_destination_cooperative_tensor<
        AViewT, BViewT, T>();
    for (uint16_t i = 0; i < res.get_capacity(); ++i) {
      if (res.is_valid_element(i)) {
        out_ct[i] = T(res[i]);
      }
    }
    out_ct.store(c_view);
  }
}

template <typename T>
inline void w4a16_mpp_fetch_32(device const uchar *B,
                               device const T *S,
                               device const T *Z,
                               uint gn,
                               uint gk_base,
                               uint K,
                               uint N,
                               uint num_groups,
                               uint half_K,
                               uint gshift,
                               bool split_sz,
                               uint flags,
                               bool b_al16,
                               thread uint4 &raw_out,
                               thread float &sc_out,
                               thread float &bias_out) {
  if (gn < N && gk_base + 32u <= K) {
    const uint g = gk_base >> gshift;
    w4a16_load_sc_bias(S, Z, g, gn, N, num_groups, split_sz, flags, sc_out, bias_out);
    device const uchar *b_src = B + ulong(gn) * ulong(half_K) + (gk_base >> 1);
    if (b_al16) {
      raw_out = *reinterpret_cast<device const uint4 *>(b_src);
    } else {
      raw_out = uint4(
          uint(b_src[0]) | (uint(b_src[1]) << 8) |
              (uint(b_src[2]) << 16) | (uint(b_src[3]) << 24),
          uint(b_src[4]) | (uint(b_src[5]) << 8) |
              (uint(b_src[6]) << 16) | (uint(b_src[7]) << 24),
          uint(b_src[8]) | (uint(b_src[9]) << 8) |
              (uint(b_src[10]) << 16) | (uint(b_src[11]) << 24),
          uint(b_src[12]) | (uint(b_src[13]) << 8) |
              (uint(b_src[14]) << 16) | (uint(b_src[15]) << 24));
    }
  } else if (gn < N && gk_base < K) {
    const uint g = gk_base >> gshift;
    w4a16_load_sc_bias(S, Z, g, gn, N, num_groups, split_sz, flags, sc_out, bias_out);
    const uint valid_bytes = (K - gk_base) >> 1;
    device const uchar *b_src = B + ulong(gn) * ulong(half_K) + (gk_base >> 1);
    uchar tmp[16];
    #pragma unroll
    for (uint i = 0; i < 16u; ++i) {
      tmp[i] = (i < valid_bytes) ? b_src[i] : uchar(0);
    }
    raw_out = uint4(
        uint(tmp[0]) | (uint(tmp[1]) << 8) | (uint(tmp[2]) << 16) | (uint(tmp[3]) << 24),
        uint(tmp[4]) | (uint(tmp[5]) << 8) | (uint(tmp[6]) << 16) | (uint(tmp[7]) << 24),
        uint(tmp[8]) | (uint(tmp[9]) << 8) | (uint(tmp[10]) << 16) | (uint(tmp[11]) << 24),
        uint(tmp[12]) | (uint(tmp[13]) << 8) | (uint(tmp[14]) << 16) | (uint(tmp[15]) << 24));
  } else {
    raw_out = uint4(0u);
    sc_out = 0.0f;
    bias_out = 0.0f;
  }
}

template <typename T>
inline void w4a16_mpp_store_32(uint4 raw,
                               float sc,
                               float bias,
                               threadgroup T *dst) {
  const float sc0 = sc;
  const float sc1 = sc * (1.0f / 16.0f);
  w4a16_dequant_u32_to_smem(raw.x, sc0, sc1, bias, dst + 0u);
  w4a16_dequant_u32_to_smem(raw.y, sc0, sc1, bias, dst + 8u);
  w4a16_dequant_u32_to_smem(raw.z, sc0, sc1, bias, dst + 16u);
  w4a16_dequant_u32_to_smem(raw.w, sc0, sc1, bias, dst + 24u);
}

template <typename T>
inline void w4a16_mpp_fetch_16(device const uchar *B,
                               device const T *S,
                               device const T *Z,
                               uint gn,
                               uint gk_base,
                               uint K,
                               uint N,
                               uint num_groups,
                               uint half_K,
                               uint gshift,
                               bool split_sz,
                               uint flags,
                               bool b_al8,
                               thread uint2 &raw_out,
                               thread float &sc_out,
                               thread float &bias_out) {
  if (gn < N && gk_base + 16u <= K) {
    const uint g = gk_base >> gshift;
    w4a16_load_sc_bias(S, Z, g, gn, N, num_groups, split_sz, flags, sc_out, bias_out);
    device const uchar *b_src = B + ulong(gn) * ulong(half_K) + (gk_base >> 1);
    if (b_al8) {
      raw_out = *reinterpret_cast<device const uint2 *>(b_src);
    } else {
      raw_out = uint2(
          uint(b_src[0]) | (uint(b_src[1]) << 8) |
              (uint(b_src[2]) << 16) | (uint(b_src[3]) << 24),
          uint(b_src[4]) | (uint(b_src[5]) << 8) |
              (uint(b_src[6]) << 16) | (uint(b_src[7]) << 24));
    }
  } else if (gn < N && gk_base < K) {
    const uint g = gk_base >> gshift;
    w4a16_load_sc_bias(S, Z, g, gn, N, num_groups, split_sz, flags, sc_out, bias_out);
    const uint valid_bytes = (K - gk_base) >> 1;
    device const uchar *b_src = B + ulong(gn) * ulong(half_K) + (gk_base >> 1);
    uchar tmp[8];
    #pragma unroll
    for (uint i = 0; i < 8u; ++i) {
      tmp[i] = (i < valid_bytes) ? b_src[i] : uchar(0);
    }
    raw_out = uint2(
        uint(tmp[0]) | (uint(tmp[1]) << 8) | (uint(tmp[2]) << 16) | (uint(tmp[3]) << 24),
        uint(tmp[4]) | (uint(tmp[5]) << 8) | (uint(tmp[6]) << 16) | (uint(tmp[7]) << 24));
  } else {
    raw_out = uint2(0u);
    sc_out = 0.0f;
    bias_out = 0.0f;
  }
}

template <typename T>
inline void w4a16_mpp_store_16(uint2 raw,
                               float sc,
                               float bias,
                               threadgroup T *dst) {
  const float sc0 = sc;
  const float sc1 = sc * (1.0f / 16.0f);
  w4a16_dequant_u32_to_smem(raw.x, sc0, sc1, bias, dst + 0u);
  w4a16_dequant_u32_to_smem(raw.y, sc0, sc1, bias, dst + 8u);
}

template <typename T, int BM, int BN, int BK, int NSG>
[[kernel, max_total_threads_per_threadgroup(NSG * 32)]]
void w4a16_gemm_mpp_kernel(
    device T *A [[buffer(0)]],
    device const uchar *B [[buffer(1)]],
    device const T *S [[buffer(2)]],
    device const T *Z [[buffer(3)]],
    device const T *out_bias [[buffer(4)]],
    device T *output [[buffer(5)]],
    constant W4A16Params &p [[buffer(6)]],
    uint2 tgpig [[threadgroup_position_in_grid]],
    uint tiitg [[thread_index_in_threadgroup]]) {
  constexpr uint BS_STRIDE = uint(BK) + (16u / sizeof(T)); // 72 (16-bit) / 68 (32-bit)
  constexpr uint TILE_ELEMS = uint(BN) * BS_STRIDE;
  constexpr bool kDoubleBuf = (sizeof(T) == 2);
  constexpr uint SMEM_UINT4S = (is_same_v<T, float> ? 17408u : 18432u) / 16u;
  threadgroup uint4 smem_raw[SMEM_UINT4S];
  threadgroup uchar *smem = reinterpret_cast<threadgroup uchar *>(smem_raw);

  const uint M = p.M;
  const uint K = p.K;
  const uint N = p.N;
  const uint gshift = p.group_shift;
  const uint num_groups = p.num_groups;
  const uint flags = p.flags;
  const bool split_sz = (p.split_sz != 0u);
  const bool b_al8 = ((flags & 1u) != 0u);
  const bool b_al16 = ((flags & 2u) != 0u);
  const bool has_out_bias = ((flags & 64u) != 0u);
  const uint half_K = K >> 1;

  const uint2 sw = quant_swizzle_tile_2d<uint(BM), uint(BN)>(tgpig, M, N);
  const uint n0 = sw.x * uint(BN);
  const uint m0 = sw.y * uint(BM);
  if (m0 >= M || n0 >= N) return;

  threadgroup T *Bs0 = reinterpret_cast<threadgroup T *>(smem);
  // NSG=4 (128 threads): 2 threads/row x 32 codes; NSG=8 (256 threads): 4 threads/row x 16 codes.
  const uint b_nloc = (NSG == 8) ? (tiitg >> 2) : (tiitg >> 1);
  const uint b_kloc = (NSG == 8) ? ((tiitg & 3u) << 4) : ((tiitg & 1u) << 5);
  const uint gn = n0 + b_nloc;

  constexpr bool kRelaxed = !is_same_v<T, float>;
  using A_TensorT = tensor<device T, dextents<int32_t, 2>, tensor_inline>;
  using B_TensorT = tensor<threadgroup T, dextents<int32_t, 2>, tensor_inline>;
  using C_TensorT = tensor<device T, dextents<int32_t, 2>, tensor_inline>;

  const int tileM = int(min(uint(BM), M - m0));
  const int tileN = int(min(uint(BN), N - n0));
  device T *a_tile_base = A + uint64_t(m0) * uint64_t(K);

  // Fast interior path with compile-time static BK/BM/BN extents: eliminates
  // runtime K-loop bounds checks inside hardware matmul2d.
  if IF_CONSTEXPR (kDoubleBuf) {
    if (!has_out_bias && tileM == BM && tileN == BN &&
        ((K & (uint(BK) - 1u)) == 0u)) {
      constexpr auto desc_fixed = mpp::tensor_ops::matmul2d_descriptor(
          BM,
          BN,
          BK,
          false,
          true,
          kRelaxed,
          mpp::tensor_ops::matmul2d_descriptor::mode::multiply_accumulate);
      mpp::tensor_ops::matmul2d<desc_fixed, execution_simdgroups<NSG>> op_f;

      A_TensorT tA0(a_tile_base, dextents<int32_t, 2>(BK, BM),
                    array<int32_t, 2>{1, int(K)});
      B_TensorT tB0(Bs0, dextents<int32_t, 2>(BK, BN),
                    array<int32_t, 2>{1, int(BS_STRIDE)});
      auto a0_s = tA0.template slice<BK, BM>(0, 0);
      auto b0_s = tB0.template slice<BK, BN>(0, 0);
      auto res_f = op_f.template get_destination_cooperative_tensor<
          decltype(a0_s), decltype(b0_s), float>();
      #pragma unroll
      for (uint16_t i = 0; i < res_f.get_capacity(); ++i) {
        res_f[i] = 0.0f;
      }

      if IF_CONSTEXPR (NSG == 8) {
        uint2 raw_cur;
        float sc_cur, bias_cur;
        w4a16_mpp_fetch_16(B, S, Z, gn, b_kloc, K, N, num_groups, half_K, gshift,
                           split_sz, flags, b_al8, raw_cur, sc_cur, bias_cur);
        w4a16_mpp_store_16(raw_cur, sc_cur, bias_cur, Bs0 + b_nloc * BS_STRIDE + b_kloc);
        threadgroup_barrier(mem_flags::mem_threadgroup);

        for (uint k0 = 0u, it = 0u; k0 < K; k0 += uint(BK), ++it) {
          const bool has_next = (k0 + uint(BK) < K);
          uint2 raw_next;
          float sc_next = 0.0f, bias_next = 0.0f;
          if (has_next) {
            w4a16_mpp_fetch_16(B, S, Z, gn, k0 + uint(BK) + b_kloc, K, N, num_groups,
                               half_K, gshift, split_sz, flags, b_al8, raw_next,
                               sc_next, bias_next);
          }

          threadgroup T *bs_cur = Bs0 + (it & 1u) * TILE_ELEMS;
          A_TensorT tA(a_tile_base + uint64_t(k0), dextents<int32_t, 2>(BK, BM),
                       array<int32_t, 2>{1, int(K)});
          B_TensorT tB(bs_cur, dextents<int32_t, 2>(BK, BN),
                       array<int32_t, 2>{1, int(BS_STRIDE)});
          auto sA = tA.template slice<BK, BM>(0, 0);
          auto sB = tB.template slice<BK, BN>(0, 0);
          op_f.run(sA, sB, res_f);

          if (has_next) {
            threadgroup T *bs_next = Bs0 + ((it + 1u) & 1u) * TILE_ELEMS;
            w4a16_mpp_store_16(raw_next, sc_next, bias_next,
                               bs_next + b_nloc * BS_STRIDE + b_kloc);
            threadgroup_barrier(mem_flags::mem_threadgroup);
          }
        }
      } else {
        uint4 raw_cur;
        float sc_cur, bias_cur;
        w4a16_mpp_fetch_32(B, S, Z, gn, b_kloc, K, N, num_groups, half_K, gshift,
                           split_sz, flags, b_al16, raw_cur, sc_cur, bias_cur);
        w4a16_mpp_store_32(raw_cur, sc_cur, bias_cur, Bs0 + b_nloc * BS_STRIDE + b_kloc);
        threadgroup_barrier(mem_flags::mem_threadgroup);

        for (uint k0 = 0u, it = 0u; k0 < K; k0 += uint(BK), ++it) {
          const bool has_next = (k0 + uint(BK) < K);
          uint4 raw_next;
          float sc_next = 0.0f, bias_next = 0.0f;
          if (has_next) {
            w4a16_mpp_fetch_32(B, S, Z, gn, k0 + uint(BK) + b_kloc, K, N, num_groups,
                               half_K, gshift, split_sz, flags, b_al16, raw_next,
                               sc_next, bias_next);
          }

          threadgroup T *bs_cur = Bs0 + (it & 1u) * TILE_ELEMS;
          A_TensorT tA(a_tile_base + uint64_t(k0), dextents<int32_t, 2>(BK, BM),
                       array<int32_t, 2>{1, int(K)});
          B_TensorT tB(bs_cur, dextents<int32_t, 2>(BK, BN),
                       array<int32_t, 2>{1, int(BS_STRIDE)});
          auto sA = tA.template slice<BK, BM>(0, 0);
          auto sB = tB.template slice<BK, BN>(0, 0);
          op_f.run(sA, sB, res_f);

          if (has_next) {
            threadgroup T *bs_next = Bs0 + ((it + 1u) & 1u) * TILE_ELEMS;
            w4a16_mpp_store_32(raw_next, sc_next, bias_next,
                               bs_next + b_nloc * BS_STRIDE + b_kloc);
            threadgroup_barrier(mem_flags::mem_threadgroup);
          }
        }
      }

      C_TensorT tC(output + uint64_t(m0) * uint64_t(N) + uint64_t(n0),
                   dextents<int32_t, 2>(BN, BM),
                   array<int32_t, 2>{1, int(N)});
      auto c_s = tC.template slice<BN, BM>(0, 0);
      quant_store_coop_tile<T, decltype(a0_s), decltype(b0_s)>(op_f, res_f, c_s);
      return;
    }
  }

  constexpr auto desc = mpp::tensor_ops::matmul2d_descriptor(
      BM,
      BN,
      dynamic_length_v<int>,
      false,
      true,
      kRelaxed,
      mpp::tensor_ops::matmul2d_descriptor::mode::multiply_accumulate);
  mpp::tensor_ops::matmul2d<desc, execution_simdgroups<NSG>> op;

  auto res = op.template get_destination_cooperative_tensor<A_TensorT, B_TensorT, float>();
  #pragma unroll
  for (uint16_t i = 0; i < res.get_capacity(); ++i) {
    if (res.is_valid_element(i)) {
      res[i] = 0.0f;
    }
  }

  if IF_CONSTEXPR (kDoubleBuf) {
    if IF_CONSTEXPR (NSG == 8) {
      uint2 raw_cur;
      float sc_cur, bias_cur;
      w4a16_mpp_fetch_16(B, S, Z, gn, b_kloc, K, N, num_groups, half_K, gshift,
                         split_sz, flags, b_al8, raw_cur, sc_cur, bias_cur);
      w4a16_mpp_store_16(raw_cur, sc_cur, bias_cur, Bs0 + b_nloc * BS_STRIDE + b_kloc);
      threadgroup_barrier(mem_flags::mem_threadgroup);

      for (uint k0 = 0u, it = 0u; k0 < K; k0 += uint(BK), ++it) {
        const bool has_next = (k0 + uint(BK) < K);
        uint2 raw_next;
        float sc_next = 0.0f, bias_next = 0.0f;
        if (has_next) {
          w4a16_mpp_fetch_16(B, S, Z, gn, k0 + uint(BK) + b_kloc, K, N, num_groups,
                             half_K, gshift, split_sz, flags, b_al8, raw_next,
                             sc_next, bias_next);
        }

        const int kExt = int(min(uint(BK), K - k0));
        threadgroup T *bs_cur = Bs0 + (it & 1u) * TILE_ELEMS;
        A_TensorT tA(a_tile_base + uint64_t(k0),
                     dextents<int32_t, 2>(kExt, tileM),
                     array<int32_t, 2>{1, int(K)});
        B_TensorT tB(bs_cur,
                     dextents<int32_t, 2>(kExt, BN),
                     array<int32_t, 2>{1, int(BS_STRIDE)});
        op.run(tA, tB, res);

        if (has_next) {
          threadgroup T *bs_next = Bs0 + ((it + 1u) & 1u) * TILE_ELEMS;
          w4a16_mpp_store_16(raw_next, sc_next, bias_next,
                             bs_next + b_nloc * BS_STRIDE + b_kloc);
          threadgroup_barrier(mem_flags::mem_threadgroup);
        }
      }
    } else {
      uint4 raw_cur;
      float sc_cur, bias_cur;
      w4a16_mpp_fetch_32(B, S, Z, gn, b_kloc, K, N, num_groups, half_K, gshift,
                         split_sz, flags, b_al16, raw_cur, sc_cur, bias_cur);
      w4a16_mpp_store_32(raw_cur, sc_cur, bias_cur, Bs0 + b_nloc * BS_STRIDE + b_kloc);
      threadgroup_barrier(mem_flags::mem_threadgroup);

      for (uint k0 = 0u, it = 0u; k0 < K; k0 += uint(BK), ++it) {
        const bool has_next = (k0 + uint(BK) < K);
        uint4 raw_next;
        float sc_next = 0.0f, bias_next = 0.0f;
        if (has_next) {
          w4a16_mpp_fetch_32(B, S, Z, gn, k0 + uint(BK) + b_kloc, K, N, num_groups,
                             half_K, gshift, split_sz, flags, b_al16, raw_next,
                             sc_next, bias_next);
        }

        const int kExt = int(min(uint(BK), K - k0));
        threadgroup T *bs_cur = Bs0 + (it & 1u) * TILE_ELEMS;
        A_TensorT tA(a_tile_base + uint64_t(k0),
                     dextents<int32_t, 2>(kExt, tileM),
                     array<int32_t, 2>{1, int(K)});
        B_TensorT tB(bs_cur,
                     dextents<int32_t, 2>(kExt, BN),
                     array<int32_t, 2>{1, int(BS_STRIDE)});
        op.run(tA, tB, res);

        if (has_next) {
          threadgroup T *bs_next = Bs0 + ((it + 1u) & 1u) * TILE_ELEMS;
          w4a16_mpp_store_32(raw_next, sc_next, bias_next,
                             bs_next + b_nloc * BS_STRIDE + b_kloc);
          threadgroup_barrier(mem_flags::mem_threadgroup);
        }
      }
    }
  } else {
    // Single-buffered Bs for FP32 (17408B <= 32 KiB).
    for (uint k0 = 0u; k0 < K; k0 += uint(BK)) {
      uint4 raw_cur;
      float sc_cur, bias_cur;
      w4a16_mpp_fetch_32(B, S, Z, gn, k0 + b_kloc, K, N, num_groups, half_K,
                         gshift, split_sz, flags, b_al16, raw_cur, sc_cur,
                         bias_cur);
      w4a16_mpp_store_32(raw_cur, sc_cur, bias_cur, Bs0 + b_nloc * BS_STRIDE + b_kloc);
      threadgroup_barrier(mem_flags::mem_threadgroup);

      const int kExt = int(min(uint(BK), K - k0));
      A_TensorT tA(a_tile_base + uint64_t(k0),
                   dextents<int32_t, 2>(kExt, tileM),
                   array<int32_t, 2>{1, int(K)});
      B_TensorT tB(Bs0,
                   dextents<int32_t, 2>(kExt, BN),
                   array<int32_t, 2>{1, int(BS_STRIDE)});
      op.run(tA, tB, res);

      threadgroup_barrier(mem_flags::mem_threadgroup);
    }
  }

  if (has_out_bias && BM <= 64) {
    threadgroup_barrier(mem_flags::mem_threadgroup);
    threadgroup float *Cs = reinterpret_cast<threadgroup float *>(smem);
    using FloatSmemTensor = tensor<threadgroup float, dextents<int32_t, 2>, tensor_inline>;
    FloatSmemTensor tCs(Cs, dextents<int32_t, 2>(int(BN), int(BM)),
                        array<int32_t, 2>{1, int(BN)});
    res.store(tCs);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint idx = tiitg; idx < uint(BM) * uint(BN); idx += uint(NSG * 32)) {
      uint r = idx / uint(BN);
      uint c = idx % uint(BN);
      uint gr = m0 + r;
      uint gc = n0 + c;
      if (gr < M && gc < N) {
        output[ulong(gr) * ulong(N) + ulong(gc)] =
            T(Cs[idx] + float(out_bias[gc]));
      }
    }
  } else {
    C_TensorT tC(output + uint64_t(m0) * uint64_t(N) + uint64_t(n0),
                 dextents<int32_t, 2>(tileN, tileM),
                 array<int32_t, 2>{1, int(N)});
    quant_store_coop_tile<T, A_TensorT, B_TensorT>(op, res, tC);
  }
}

#define INSTANTIATE_W4A16_GEMM_MPP(DTYPE, BM, BN, NSG)                         \
  template [[host_name("w4a16_gemm_mpp_" #BM "_" #BN "_" #DTYPE)]]             \
  kernel void w4a16_gemm_mpp_kernel<DTYPE, BM, BN, 64, NSG>(                   \
      device DTYPE * A [[buffer(0)]],                                          \
      device const uchar * B [[buffer(1)]],                                    \
      device const DTYPE * S [[buffer(2)]],                                    \
      device const DTYPE * Z [[buffer(3)]],                                    \
      device const DTYPE * out_bias [[buffer(4)]],                             \
      device DTYPE * output [[buffer(5)]],                                     \
      constant W4A16Params & p [[buffer(6)]],                                  \
      uint2 tgpig [[threadgroup_position_in_grid]],                            \
      uint tiitg [[thread_index_in_threadgroup]])

INSTANTIATE_W4A16_GEMM_MPP(float, 32, 64, 4);
INSTANTIATE_W4A16_GEMM_MPP(float, 64, 64, 4);
INSTANTIATE_W4A16_GEMM_MPP(half, 32, 64, 4);
INSTANTIATE_W4A16_GEMM_MPP(half, 64, 64, 4);
INSTANTIATE_W4A16_GEMM_MPP(half, 128, 64, 8);
INSTANTIATE_W4A16_GEMM_MPP(bfloat, 32, 64, 4);
INSTANTIATE_W4A16_GEMM_MPP(bfloat, 64, 64, 4);
INSTANTIATE_W4A16_GEMM_MPP(bfloat, 128, 64, 8);

// ---------------------------------------------------------------------------
// Metal 4 Register-Pipelined Double-Buffered NAX W4A16 Prefill GEMM
//
// Each simdgroup owns SM = 16 rows x BN = 64 cols (two 16x32x16 hardware MMA
// accumulators per simdgroup) and double-buffers activation tiles directly in
// registers (a_cur / a_next) while overlapping both packed weight prefetches
// and next-K activation prefetches behind 8 hardware 16x32x16 MMA operations.
// Quantized B tiles are double-buffered in bank-padded threadgroup memory
// (18,432 B) with 128-bit 8-element dequant stores and 1 barrier per BK = 64.
// ---------------------------------------------------------------------------

#define W4_PRAGMA_UNROLL _Pragma("clang loop unroll(full)")

inline short2 w4a16_nax_coord(uint lane) {
  const short qid = short(lane >> 2u);
  const short fm = ((qid & 4) | ((short(lane) >> 1) & 3));
  const short fn = ((qid & 2) | (short(lane) & 1)) * 4;
  return short2(fn, fm);
}

template <typename T>
inline void w4a16_nax_mma_16x32x16(
    thread vec<float, 8> &Cn0,
    thread vec<float, 8> &Cn1,
    const thread vec<T, 8> &A,
    const thread vec<T, 8> &Bn0,
    const thread vec<T, 8> &Bn1) {
  constexpr auto desc = mpp::tensor_ops::matmul2d_descriptor(
      16,
      32,
      16,
      false,
      true,
      true,
      mpp::tensor_ops::matmul2d_descriptor::mode::multiply_accumulate);
  mpp::tensor_ops::matmul2d<desc, execution_simdgroup> op;
  auto ct_a = op.template get_left_input_cooperative_tensor<T, T, float>();
  auto ct_b = op.template get_right_input_cooperative_tensor<T, T, float>();
  auto ct_c = op.template get_destination_cooperative_tensor<
      remove_addrspace_t<decltype(ct_a)>,
      remove_addrspace_t<decltype(ct_b)>,
      float>();

  W4_PRAGMA_UNROLL
  for (short i = 0; i < 8; ++i) {
    ct_a[i] = A[i];
    ct_b[i] = Bn0[i];
    ct_b[8 + i] = Bn1[i];
    ct_c[i] = Cn0[i];
    ct_c[8 + i] = Cn1[i];
  }

  op.run(ct_a, ct_b, ct_c);

  W4_PRAGMA_UNROLL
  for (short i = 0; i < 8; ++i) {
    Cn0[i] = ct_c[i];
    Cn1[i] = ct_c[8 + i];
  }
}

template <typename T>
inline void w4a16_dequant_u32_to_smem_v8(uint w,
                                         float sc0,
                                         float sc1,
                                         float sc2,
                                         float sc3,
                                         float bias,
                                         threadgroup T *dst) {
  const ushort lo = ushort(w);
  const ushort hi = ushort(w >> 16u);
  vec<T, 8> v;
  v[0] = T(fma(float(lo & 0x000Fu), sc0, bias));
  v[1] = T(fma(float(lo & 0x00F0u), sc1, bias));
  v[2] = T(fma(float(lo & 0x0F00u), sc2, bias));
  v[3] = T(fma(float(lo & 0xF000u), sc3, bias));
  v[4] = T(fma(float(hi & 0x000Fu), sc0, bias));
  v[5] = T(fma(float(hi & 0x00F0u), sc1, bias));
  v[6] = T(fma(float(hi & 0x0F00u), sc2, bias));
  v[7] = T(fma(float(hi & 0xF000u), sc3, bias));
  *reinterpret_cast<threadgroup vec<T, 8> *>(dst) = v;
}

inline float4 w4a16_make_sc_vec(float sc) {
  return float4(sc, sc * (1.0f / 16.0f), sc * (1.0f / 256.0f),
                sc * (1.0f / 4096.0f));
}

template <typename T>
inline void w4a16_staged_store_32_swz(uint4 raw,
                                      float4 sc_vec,
                                      float bias,
                                      threadgroup T *ws_buf,
                                      const thread uint st_off[4]) {
  w4a16_dequant_u32_to_smem_v8(
      raw.x, sc_vec.x, sc_vec.y, sc_vec.z, sc_vec.w, bias, ws_buf + st_off[0]);
  w4a16_dequant_u32_to_smem_v8(
      raw.y, sc_vec.x, sc_vec.y, sc_vec.z, sc_vec.w, bias, ws_buf + st_off[1]);
  w4a16_dequant_u32_to_smem_v8(
      raw.z, sc_vec.x, sc_vec.y, sc_vec.z, sc_vec.w, bias, ws_buf + st_off[2]);
  w4a16_dequant_u32_to_smem_v8(
      raw.w, sc_vec.x, sc_vec.y, sc_vec.z, sc_vec.w, bias, ws_buf + st_off[3]);
}

template <typename T>
inline void w4a16_staged_store_16_swz(uint2 raw,
                                      float4 sc_vec,
                                      float bias,
                                      threadgroup T *ws_buf,
                                      const thread uint st_off[2]) {
  w4a16_dequant_u32_to_smem_v8(
      raw.x, sc_vec.x, sc_vec.y, sc_vec.z, sc_vec.w, bias, ws_buf + st_off[0]);
  w4a16_dequant_u32_to_smem_v8(
      raw.y, sc_vec.x, sc_vec.y, sc_vec.z, sc_vec.w, bias, ws_buf + st_off[1]);
}

template <typename T>
inline void w4a16_staged_load_a(device const T *x0,
                                device const T *x1,
                                thread typename BlockType<T>::type4 dst[4][2]) {
  using V4 = typename BlockType<T>::type4;
  W4_PRAGMA_UNROLL
  for (short s = 0; s < 4; ++s) {
    dst[s][0] = *reinterpret_cast<device const V4 *>(x0 + uint(s) * 16u);
    dst[s][1] = *reinterpret_cast<device const V4 *>(x1 + uint(s) * 16u);
  }
}

// Runs 8 hardware 16x32x16 NAX MMAs reading B from a 16 KiB XOR-swizzled
// [64 x 64] threadgroup buffer using precomputed loop-invariant swizzle offsets.
template <typename T>
inline void w4a16_staged_run_nax_swz(
    thread vec<float, 8> acc[4],
    const thread typename BlockType<T>::type4 a_cur[4][2],
    threadgroup const T *ws_buf,
    const thread uint ws_off[4]) {
  using V4 = typename BlockType<T>::type4;
  W4_PRAGMA_UNROLL
  for (short s = 0; s < 4; ++s) {
    vec<T, 8> a_frag;
    a_frag[0] = a_cur[s][0].x;
    a_frag[1] = a_cur[s][0].y;
    a_frag[2] = a_cur[s][0].z;
    a_frag[3] = a_cur[s][0].w;
    a_frag[4] = a_cur[s][1].x;
    a_frag[5] = a_cur[s][1].y;
    a_frag[6] = a_cur[s][1].z;
    a_frag[7] = a_cur[s][1].w;

    threadgroup const T *ws_col = ws_buf + ws_off[s];

    W4_PRAGMA_UNROLL
    for (short j = 0; j < 4; j += 2) {
      threadgroup const T *p0 = ws_col + uint(j * 16) * 64u;
      threadgroup const T *p1 = p0 + 16u * 64u;
      const V4 u00 = *reinterpret_cast<threadgroup const V4 *>(p0);
      const V4 u01 = *reinterpret_cast<threadgroup const V4 *>(p0 + 8u * 64u);
      const V4 u10 = *reinterpret_cast<threadgroup const V4 *>(p1);
      const V4 u11 = *reinterpret_cast<threadgroup const V4 *>(p1 + 8u * 64u);
      vec<T, 8> b0;
      vec<T, 8> b1;
      b0[0] = u00.x; b0[1] = u00.y; b0[2] = u00.z; b0[3] = u00.w;
      b0[4] = u01.x; b0[5] = u01.y; b0[6] = u01.z; b0[7] = u01.w;
      b1[0] = u10.x; b1[1] = u10.y; b1[2] = u10.z; b1[3] = u10.w;
      b1[4] = u11.x; b1[5] = u11.y; b1[6] = u11.z; b1[7] = u11.w;
      w4a16_nax_mma_16x32x16<T>(acc[j], acc[j + 1], a_frag, b0, b1);
    }
  }
}

template <typename T>
inline void w4a16_staged_fetch_32(device const uchar *b_src_base,
                                  device const T *S,
                                  device const T *Z,
                                  bool gn_valid,
                                  uint gn,
                                  uint k_off,
                                  uint b_kloc,
                                  uint N,
                                  uint num_groups,
                                  uint gshift,
                                  bool split_sz,
                                  uint flags,
                                  thread uint4 &raw_out,
                                  thread float &sc_out,
                                  thread float &bias_out) {
  if (gn_valid) {
    const uint g = (k_off + b_kloc) >> gshift;
    w4a16_load_sc_bias(S, Z, g, gn, N, num_groups, split_sz, flags, sc_out, bias_out);
    raw_out = *reinterpret_cast<device const uint4 *>(b_src_base + (k_off >> 1));
  } else {
    raw_out = uint4(0u);
    sc_out = 0.0f;
    bias_out = 0.0f;
  }
}

template <typename T>
inline void w4a16_staged_fetch_16(device const uchar *b_src_base,
                                  device const T *S,
                                  device const T *Z,
                                  bool gn_valid,
                                  uint gn,
                                  uint k_off,
                                  uint b_kloc,
                                  uint N,
                                  uint num_groups,
                                  uint gshift,
                                  bool split_sz,
                                  uint flags,
                                  thread uint2 &raw_out,
                                  thread float &sc_out,
                                  thread float &bias_out) {
  if (gn_valid) {
    const uint g = (k_off + b_kloc) >> gshift;
    w4a16_load_sc_bias(S, Z, g, gn, N, num_groups, split_sz, flags, sc_out, bias_out);
    raw_out = *reinterpret_cast<device const uint2 *>(b_src_base + (k_off >> 1));
  } else {
    raw_out = uint2(0u);
    sc_out = 0.0f;
    bias_out = 0.0f;
  }
}

// Register-pipelined double-buffered NAX W4A16 GEMM (SM = 16 rows/sg).
// Uses an exact 16 KiB XOR-swizzled double-buffered Ws[2][64][64] (zero bank
// conflicts, 2 concurrent 128-thread TGs/core on M6), group-size scale reuse
// (g128/g256 skip redundant scale/zero loads on unchanged K steps), single
// barrier per BK = 64, and vectorized V4 epilogue stores.
template <typename T, int BM, int BN, int BK, int NSG>
[[kernel, max_total_threads_per_threadgroup(NSG * 32)]]
void w4a16_gemm_nax_staged_kernel(
    device const T *A [[buffer(0)]],
    device const uchar *B [[buffer(1)]],
    device const T *S [[buffer(2)]],
    device const T *Z [[buffer(3)]],
    device const T *out_bias [[buffer(4)]],
    device T *output [[buffer(5)]],
    constant W4A16Params &p [[buffer(6)]],
    uint2 tgpig [[threadgroup_position_in_grid]],
    uint tiitg [[thread_index_in_threadgroup]],
    uint sgitg [[simdgroup_index_in_threadgroup]],
    uint tiisg [[thread_index_in_simdgroup]]) {
  (void)out_bias;
  constexpr uint TILE_ELEMS = uint(BN) * uint(BK); // 4096 elems = 8192 B
  threadgroup uint4 smem_raw[(2u * TILE_ELEMS * sizeof(T)) / 16u]; // 16,384 B
  threadgroup T *Ws = reinterpret_cast<threadgroup T *>(smem_raw);

  const uint M = p.M;
  const uint K = p.K;
  const uint N = p.N;
  const uint gshift = p.group_shift;
  const uint num_groups = p.num_groups;
  const uint flags = p.flags;
  const bool split_sz = (p.split_sz != 0u);
  const bool scales_ng = ((flags & 8u) != 0u);
  const bool no_zeros = ((flags & 16u) != 0u);
  const bool canon_zp = ((flags & 32u) != 0u);
  const uint half_K = K >> 1;

  const uint2 sw = quant_swizzle_tile_2d<uint(BM), uint(BN)>(tgpig, M, N);
  const uint n0 = sw.x * uint(BN);
  const uint m0 = sw.y * uint(BM);
  if (m0 >= M || n0 >= N) return;

  // Cooperative B [64 x 64] load coordinates:
  //   NSG == 4 (128 threads): 2 threads/row x 32 codes (uint4 = 16 B)
  //   NSG == 8 (256 threads): 4 threads/row x 16 codes (uint2 =  8 B)
  const uint b_nloc = (NSG == 4) ? (tiitg >> 1) : (tiitg >> 2);
  const uint b_kloc = (NSG == 4) ? ((tiitg & 1u) << 5) : ((tiitg & 3u) << 4);
  const uint c_base = b_kloc >> 3;
  const uint row_swz = b_nloc & 7u;
  const uint gn = n0 + b_nloc;
  const bool gn_valid = (gn < N);
  device const uchar *b_src_base =
      gn_valid ? (B + ulong(gn) * ulong(half_K) + (b_kloc >> 1)) : B;
  const uint ws_row_off = b_nloc * 64u;

  // Per-simdgroup activation & output coordinate setup (SM = 16 rows/sg).
  const int tile_rows = int(min(uint(BM), M - m0));
  const int sm = int(sgitg) * 16;
  const int rows = min(16, tile_rows - sm);
  const short2 sc = w4a16_nax_coord(tiisg);
  const int max_r = max(tile_rows - 1, 0);
  const int r0 = min(sm + int(sc.y), max_r);
  const int r1 = min(sm + int(sc.y) + 8, max_r);
  device const T *x0 = A + uint64_t(m0 + uint(r0)) * uint64_t(K) + uint64_t(sc.x);
  device const T *x1 = A + uint64_t(m0 + uint(r1)) * uint64_t(K) + uint64_t(sc.x);
  using V4 = typename BlockType<T>::type4;

  const bool fast_sz =
      (n0 + uint(BN) <= N) && split_sz && !no_zeros && !canon_zp;
  const uint g0 = b_kloc >> gshift;
  const uint g_mask = (gshift >= 6u) ? ((1u << (gshift - 6u)) - 1u) : 0u;
  const ulong g_inc = (gshift == 5u) ? 2ul : 1ul;
  const ulong sz_step = scales_ng ? g_inc : (g_inc * ulong(N));
  device const T *s_ptr = fast_sz
      ? (scales_ng ? (S + ulong(gn) * ulong(num_groups) + ulong(g0))
                   : (S + ulong(g0) * ulong(N) + ulong(gn)))
      : S;
  device const T *z_ptr = fast_sz
      ? (scales_ng ? (Z + ulong(gn) * ulong(num_groups) + ulong(g0))
                   : (Z + ulong(g0) * ulong(N) + ulong(gn)))
      : Z;

  // Precompute loop-invariant XOR-swizzle read/store offsets once per TG.
  const uint sc_y = uint(sc.y);
  const uint sc_x_chunk = uint(sc.x) >> 3;
  const uint sc_x_sub = uint(sc.x) & 4u;
  uint ws_off[4];
  W4_PRAGMA_UNROLL
  for (short s = 0; s < 4; ++s) {
    const uint c_log = (uint(s) << 1) | sc_x_chunk;
    ws_off[s] = sc_y * 64u + (((c_log ^ sc_y) << 3) | sc_x_sub);
  }

  vec<float, 8> acc[4];
  W4_PRAGMA_UNROLL
  for (short j = 0; j < 4; ++j) {
    acc[j] = vec<float, 8>(0.0f);
  }
  V4 a_cur[4][2];
  V4 a_next[4][2];

  if IF_CONSTEXPR (NSG == 4) {
    const uint st_off[4] = {
        ws_row_off + (((c_base | 0u) ^ row_swz) << 3),
        ws_row_off + (((c_base | 1u) ^ row_swz) << 3),
        ws_row_off + (((c_base | 2u) ^ row_swz) << 3),
        ws_row_off + (((c_base | 3u) ^ row_swz) << 3),
    };
    uint4 raw_cur;
    float sc_cur, bias_cur;
    if (fast_sz) {
      raw_cur = *reinterpret_cast<device const uint4 *>(b_src_base);
      sc_cur = float(*s_ptr);
      bias_cur = fma(-8.0f, sc_cur, float(*z_ptr));
    } else {
      w4a16_staged_fetch_32(b_src_base, S, Z, gn_valid, gn, 0u, b_kloc, N,
                            num_groups, gshift, split_sz, flags,
                            raw_cur, sc_cur, bias_cur);
    }
    float4 sc_vec = w4a16_make_sc_vec(sc_cur);
    w4a16_staged_store_32_swz(raw_cur, sc_vec, bias_cur, Ws, st_off);
    if (rows > 0) {
      w4a16_staged_load_a(x0, x1, a_cur);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    uint it = 0u;
    for (uint k0 = 0u; k0 + uint(BK) < K; k0 += uint(BK), ++it) {
      const uint kn = k0 + uint(BK);
      uint4 raw_next;
      float bias_next = bias_cur;
      float4 sc_vec_next = sc_vec;
      if (fast_sz) {
        raw_next = *reinterpret_cast<device const uint4 *>(
            b_src_base + (kn >> 1));
        if (((it + 1u) & g_mask) == 0u) {
          s_ptr += sz_step;
          z_ptr += sz_step;
          const float sc_next = float(*s_ptr);
          sc_vec_next = w4a16_make_sc_vec(sc_next);
          bias_next = fma(-8.0f, sc_next, float(*z_ptr));
        }
      } else {
        float sc_next;
        w4a16_staged_fetch_32(b_src_base, S, Z, gn_valid, gn, kn,
                              b_kloc, N, num_groups, gshift, split_sz, flags,
                              raw_next, sc_next, bias_next);
        sc_vec_next = w4a16_make_sc_vec(sc_next);
      }
      if (rows > 0) {
        w4a16_staged_load_a(x0 + kn, x1 + kn, a_next);
        w4a16_staged_run_nax_swz<T>(
            acc, a_cur, Ws + (it & 1u) * TILE_ELEMS, ws_off);
        W4_PRAGMA_UNROLL
        for (short s = 0; s < 4; ++s) {
          a_cur[s][0] = a_next[s][0];
          a_cur[s][1] = a_next[s][1];
        }
      }
      w4a16_staged_store_32_swz(
          raw_next, sc_vec_next, bias_next,
          Ws + ((it + 1u) & 1u) * TILE_ELEMS, st_off);
      sc_vec = sc_vec_next;
      bias_cur = bias_next;
      threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    if (rows > 0) {
      w4a16_staged_run_nax_swz<T>(
          acc, a_cur, Ws + (it & 1u) * TILE_ELEMS, ws_off);
    }
  } else {
    const uint st_off[2] = {
        ws_row_off + (((c_base | 0u) ^ row_swz) << 3),
        ws_row_off + (((c_base | 1u) ^ row_swz) << 3),
    };
    uint2 raw_cur;
    float sc_cur, bias_cur;
    if (fast_sz) {
      raw_cur = *reinterpret_cast<device const uint2 *>(b_src_base);
      sc_cur = float(*s_ptr);
      bias_cur = fma(-8.0f, sc_cur, float(*z_ptr));
    } else {
      w4a16_staged_fetch_16(b_src_base, S, Z, gn_valid, gn, 0u, b_kloc, N,
                            num_groups, gshift, split_sz, flags,
                            raw_cur, sc_cur, bias_cur);
    }
    float4 sc_vec = w4a16_make_sc_vec(sc_cur);
    w4a16_staged_store_16_swz(raw_cur, sc_vec, bias_cur, Ws, st_off);
    if (rows > 0) {
      w4a16_staged_load_a(x0, x1, a_cur);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    uint it = 0u;
    for (uint k0 = 0u; k0 + uint(BK) < K; k0 += uint(BK), ++it) {
      const uint kn = k0 + uint(BK);
      uint2 raw_next;
      float bias_next = bias_cur;
      float4 sc_vec_next = sc_vec;
      if (fast_sz) {
        raw_next = *reinterpret_cast<device const uint2 *>(
            b_src_base + (kn >> 1));
        if (((it + 1u) & g_mask) == 0u) {
          s_ptr += sz_step;
          z_ptr += sz_step;
          const float sc_next = float(*s_ptr);
          sc_vec_next = w4a16_make_sc_vec(sc_next);
          bias_next = fma(-8.0f, sc_next, float(*z_ptr));
        }
      } else {
        float sc_next;
        w4a16_staged_fetch_16(b_src_base, S, Z, gn_valid, gn, kn,
                              b_kloc, N, num_groups, gshift, split_sz, flags,
                              raw_next, sc_next, bias_next);
        sc_vec_next = w4a16_make_sc_vec(sc_next);
      }
      if (rows > 0) {
        w4a16_staged_load_a(x0 + kn, x1 + kn, a_next);
        w4a16_staged_run_nax_swz<T>(
            acc, a_cur, Ws + (it & 1u) * TILE_ELEMS, ws_off);
        W4_PRAGMA_UNROLL
        for (short s = 0; s < 4; ++s) {
          a_cur[s][0] = a_next[s][0];
          a_cur[s][1] = a_next[s][1];
        }
      }
      w4a16_staged_store_16_swz(
          raw_next, sc_vec_next, bias_next,
          Ws + ((it + 1u) & 1u) * TILE_ELEMS, st_off);
      sc_vec = sc_vec_next;
      bias_cur = bias_next;
      threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    if (rows > 0) {
      w4a16_staged_run_nax_swz<T>(
          acc, a_cur, Ws + (it & 1u) * TILE_ELEMS, ws_off);
    }
  }

  if (rows <= 0) {
    return;
  }

  const uint out_r0 = m0 + uint(sm) + uint(sc.y);
  const uint out_r1 = out_r0 + 8u;
  if (rows == 16 && n0 + uint(BN) <= N && ((N & 3u) == 0u)) {
    device T *y0 = output + uint64_t(out_r0) * uint64_t(N) + uint64_t(n0 + uint(sc.x));
    device T *y1 = output + uint64_t(out_r1) * uint64_t(N) + uint64_t(n0 + uint(sc.x));
    W4_PRAGMA_UNROLL
    for (short j = 0; j < 4; ++j) {
      *reinterpret_cast<device V4 *>(y0 + uint(j) * 16u) = V4(
          T(acc[j][0]), T(acc[j][1]), T(acc[j][2]), T(acc[j][3]));
      *reinterpret_cast<device V4 *>(y1 + uint(j) * 16u) = V4(
          T(acc[j][4]), T(acc[j][5]), T(acc[j][6]), T(acc[j][7]));
    }
  } else {
    W4_PRAGMA_UNROLL
    for (short j = 0; j < 4; ++j) {
      const uint c0 = n0 + uint(j) * 16u + uint(sc.x);
      if (out_r0 < M) {
        device T *p0 = output + uint64_t(out_r0) * uint64_t(N) + uint64_t(c0);
        W4_PRAGMA_UNROLL
        for (uint c = 0u; c < 4u; ++c) {
          if (c0 + c < N) p0[c] = T(acc[j][c]);
        }
      }
      if (out_r1 < M) {
        device T *p1 = output + uint64_t(out_r1) * uint64_t(N) + uint64_t(c0);
        W4_PRAGMA_UNROLL
        for (uint c = 0u; c < 4u; ++c) {
          if (c0 + c < N) p1[c] = T(acc[j][4u + c]);
        }
      }
    }
  }
}

#define INSTANTIATE_W4A16_GEMM_NAX_STAGED(DTYPE, BM, BN, NSG)                  \
  template [[host_name("w4a16_gemm_nax_staged_" #BM "_" #BN "_" #DTYPE)]]      \
  kernel void w4a16_gemm_nax_staged_kernel<DTYPE, BM, BN, 64, NSG>(            \
      device const DTYPE * A [[buffer(0)]],                                    \
      device const uchar * B [[buffer(1)]],                                    \
      device const DTYPE * S [[buffer(2)]],                                    \
      device const DTYPE * Z [[buffer(3)]],                                    \
      device const DTYPE * out_bias [[buffer(4)]],                             \
      device DTYPE * output [[buffer(5)]],                                     \
      constant W4A16Params & p [[buffer(6)]],                                  \
      uint2 tgpig [[threadgroup_position_in_grid]],                            \
      uint tiitg [[thread_index_in_threadgroup]],                              \
      uint sgitg [[simdgroup_index_in_threadgroup]],                           \
      uint tiisg [[thread_index_in_simdgroup]])

INSTANTIATE_W4A16_GEMM_NAX_STAGED(half, 64, 64, 4);
INSTANTIATE_W4A16_GEMM_NAX_STAGED(half, 128, 64, 8);
INSTANTIATE_W4A16_GEMM_NAX_STAGED(bfloat, 64, 64, 4);
INSTANTIATE_W4A16_GEMM_NAX_STAGED(bfloat, 128, 64, 8);
#endif // TP_QUANT_HAS_MPP

// ---------------------------------------------------------------------------
// Native Metal FP8 _scaled_mm (Float8_e4m3fn / Float8_e5m2 / fnuz)
//
// Supports tensorwise, rowwise, and blockwise (1x128 / 128x128 / general blk)
// scales, optional bias, optional scale_result, arbitrary 2-D strides (e.g.
// column-major mat2 = weight.t()), and float/half/bfloat/fp8 output dtypes.
// ---------------------------------------------------------------------------

inline float decode_fp8_e4m3fn(uchar bits) {
  uint s = (uint(bits) >> 7) & 1u;
  uint e = (uint(bits) >> 3) & 0xFu;
  uint m = uint(bits) & 0x7u;
  if (e == 15u && m == 7u) {
    return as_type<float>(0x7FC00000u | (s << 31));
  }
  float val;
  if (e == 0u) {
    val = float(m) * (1.0f / 512.0f);
  } else {
    val = as_type<float>(((e + 120u) << 23) | (m << 20));
  }
  return s ? -val : val;
}

inline float decode_fp8_e5m2(uchar bits) {
  // E5M2 shares FP16's 5-bit exponent (bias 15); left-shift by 8 is exact.
  return float(as_type<half>(ushort(uint(bits) << 8)));
}

inline float decode_fp8_e4m3fnuz(uchar bits) {
  if (bits == 0x80u) return as_type<float>(0x7FC00000u);
  if (bits == 0x00u) return 0.0f;
  uint s = (uint(bits) >> 7) & 1u;
  uint e = (uint(bits) >> 3) & 0xFu;
  uint m = uint(bits) & 0x7u;
  float val = (e == 0u) ? (float(m) * (1.0f / 1024.0f))
                        : as_type<float>(((e + 119u) << 23) | (m << 20));
  return s ? -val : val;
}

inline float decode_fp8_e5m2fnuz(uchar bits) {
  if (bits == 0x80u) return as_type<float>(0x7FC00000u);
  if (bits == 0x00u) return 0.0f;
  uint s = (uint(bits) >> 7) & 1u;
  uint e = (uint(bits) >> 2) & 0x1Fu;
  uint m = uint(bits) & 0x3u;
  float val = (e == 0u) ? (float(m) * (1.0f / 131072.0f))
                        : as_type<float>(((e + 111u) << 23) | (m << 21));
  return s ? -val : val;
}

inline float decode_fp8(uchar bits, uint fmt) {
  if (fmt == 0u) return decode_fp8_e4m3fn(bits);
  if (fmt == 1u) return decode_fp8_e5m2(bits);
  if (fmt == 2u) return decode_fp8_e4m3fnuz(bits);
  return decode_fp8_e5m2fnuz(bits);
}

inline uchar encode_fp8_e4m3fn(float x) {
  uint fbits = as_type<uint>(x);
  uint sign = (fbits >> 31) & 1u;
  uint abs_bits = fbits & 0x7FFFFFFFu;
  if (abs_bits > 0x7F800000u) {
    return uchar((sign << 7) | 0x7Fu); // NaN
  }
  float ax = fabs(x);
  if (ax >= 448.0f) {
    return uchar((sign << 7) | 0x7Eu); // saturate to max finite 448.0
  }
  if (ax < (1.0f / 1024.0f)) {
    return uchar(sign << 7); // underflow to signed zero
  }
  if (ax < (1.0f / 64.0f)) {
    // Subnormal range: units of 2^-9
    uint m = uint(rint(ax * 512.0f));
    if (m >= 8u) return uchar((sign << 7) | (1u << 3));
    return uchar((sign << 7) | m);
  }
  int exp_unbiased = int((abs_bits >> 23) & 0xFFu) - 127;
  uint mant23 = abs_bits & 0x7FFFFFu;
  // Round-to-nearest-even to 3 mantissa bits (drop lower 20 bits).
  uint round_bias = 0x7FFFFu + ((mant23 >> 20) & 1u);
  uint rounded = mant23 + round_bias;
  uint m3 = rounded >> 20;
  int e4 = exp_unbiased + 7;
  if (m3 >= 8u) {
    m3 = 0u;
    e4 += 1;
  }
  if (e4 >= 15 && m3 >= 7u) {
    e4 = 15;
    m3 = 6u;
  }
  return uchar((sign << 7) | (uint(e4) << 3) | m3);
}

inline uchar encode_fp8_e5m2(float x) {
  uint fbits = as_type<uint>(x);
  uint sign = (fbits >> 31) & 1u;
  uint abs_bits = fbits & 0x7FFFFFFFu;
  if (abs_bits > 0x7F800000u) return uchar((sign << 7) | 0x7Fu); // NaN
  if (abs_bits == 0x7F800000u) return uchar((sign << 7) | 0x7Cu); // Inf
  float ax = fabs(x);
  if (ax >= 57344.0f) return uchar((sign << 7) | 0x7Bu); // saturate to 57344
  // Convert to FP16 first, then round lower 8 bits to nearest even.
  ushort hbits = as_type<ushort>(half(ax));
  uint round_bias = 0x7Fu + ((uint(hbits) >> 8) & 1u);
  uint rounded = uint(hbits) + round_bias;
  uint mag = min(rounded >> 8, 0x7Bu);
  return uchar((sign << 7) | mag);
}

template <typename OutT, uint OutFp8Fmt>
inline OutT convert_fp8_mm_out(float v) {
  if (OutFp8Fmt == 1u) return OutT(encode_fp8_e4m3fn(v));
  if (OutFp8Fmt == 2u) return OutT(encode_fp8_e5m2(v));
  return OutT(v);
}

struct Fp8ScaledMmParams {
  ulong stride_a0;
  ulong stride_a1;
  ulong stride_b0;
  ulong stride_b1;
  ulong stride_sa0;
  ulong stride_sa1;
  ulong stride_sb0;
  ulong stride_sb1;
  ulong stride_out0;
  ulong stride_out1;
  uint M;
  uint K;
  uint N;
  uint fmt_a;         // 0=e4m3fn, 1=e5m2, 2=e4m3fnuz, 3=e5m2fnuz
  uint fmt_b;
  uint mode_a;        // 0=TensorWise, 1=RowWise, 2=Block1xB, 3=BlockBxB
  uint mode_b;
  uint block_k;
  uint block_mn;
  uint has_bias;
  uint has_scale_res;
  uint flags;         // bit0:A_al4 bit1:A_al16 bit2:B_al4 bit3:B_al8 bit4:B_al16
};

inline half decode_fp8_to_half(uchar bits, uint fmt) {
  if (fmt == 1u) {
    return as_type<half>(ushort(uint(bits) << 8));
  }
  return half(decode_fp8(bits, fmt));
}

// Populates a 512-byte (256-entry) half LUT for fmt_a (and a second 512-byte
// LUT at +256 only when fmt_b != fmt_a; otherwise callers alias lut_b = lut_a).
template <uint TGP_THREADS>
inline void fp8_fill_luts(threadgroup half *lut_base,
                          uint fmt_a,
                          uint fmt_b,
                          uint tiitg) {
  for (uint i = tiitg; i < 256u; i += TGP_THREADS) {
    lut_base[i] = decode_fp8_to_half(uchar(i), fmt_a);
    if (fmt_a != fmt_b) {
      lut_base[256u + i] = decode_fp8_to_half(uchar(i), fmt_b);
    }
  }
}

inline half4 fp8_lut_u32(uint w, threadgroup const half *lut) {
  return half4(lut[w & 0xFFu],
               lut[(w >> 8) & 0xFFu],
               lut[(w >> 16) & 0xFFu],
               lut[w >> 24]);
}

inline float fp8_load_scale_a(device const float *sa,
                              constant Fp8ScaledMmParams &p,
                              uint row, uint k) {
  if (p.mode_a == 0u) return sa[0];
  if (p.mode_a == 1u) return sa[ulong(row) * p.stride_sa0];
  if (p.mode_a == 2u) {
    return sa[ulong(row) * p.stride_sa0 + ulong(k / p.block_k) * p.stride_sa1];
  }
  return sa[ulong(row / p.block_mn) * p.stride_sa0 +
            ulong(k / p.block_k) * p.stride_sa1];
}

inline float fp8_load_scale_b(device const float *sb,
                              constant Fp8ScaledMmParams &p,
                              uint k, uint col) {
  if (p.mode_b == 0u) return sb[0];
  if (p.mode_b == 1u) return sb[ulong(col) * p.stride_sb1];
  if (p.mode_b == 2u) {
    return sb[ulong(k / p.block_k) * p.stride_sb0 + ulong(col) * p.stride_sb1];
  }
  return sb[ulong(k / p.block_k) * p.stride_sb0 +
            ulong(col / p.block_mn) * p.stride_sb1];
}

// Upgraded Metal 3.2 FP8 TensorWise/RowWise tiled simdgroup_matrix GEMM.
// Tile: BM = 64, BN = 64, BK = 32, 4 simdgroups (128 threads, 32x32/sg).
// Uses a 512-byte threadgroup half LUT[256] (1-cycle decode) and feeds 2x
// throughput simdgroup_half8x8 -> simdgroup_float8x8 accumulation.
template <typename OutT, uint OutFp8Fmt>
kernel void fp8_scaled_mm_tr_kernel(
    device const uchar *A [[buffer(0)]],
    device const uchar *B [[buffer(1)]],
    device const float *scale_a [[buffer(2)]],
    device const float *scale_b [[buffer(3)]],
    device const float *bias [[buffer(4)]],
    device const float *scale_res [[buffer(5)]],
    device OutT *output [[buffer(6)]],
    constant Fp8ScaledMmParams &p [[buffer(7)]],
    threadgroup uchar *smem [[threadgroup(0)]],
    uint2 tgpig [[threadgroup_position_in_grid]],
    uint tiitg [[thread_index_in_threadgroup]],
    uint sgitg [[simdgroup_index_in_threadgroup]]) {
  constexpr uint BM = 64u;
  constexpr uint BN = 64u;
  constexpr uint BK = 32u;
  constexpr uint AS_STRIDE = 40u; // 64 * 40 * 2 = 5120B
  constexpr uint BS_STRIDE = 72u; // 32 * 72 * 2 = 4608B (+ 1024B LUT = 10752B <= 16384B)

  const uint M = p.M;
  const uint K = p.K;
  const uint N = p.N;
  const uint2 sw = quant_swizzle_tile_2d<BM, BN>(tgpig, M, N);
  const uint n0 = sw.x * BN;
  const uint m0 = sw.y * BM;
  if (m0 >= M || n0 >= N) return;

  threadgroup half *As = reinterpret_cast<threadgroup half *>(smem);
  threadgroup half *Bs = reinterpret_cast<threadgroup half *>(
      smem + BM * AS_STRIDE * sizeof(half));
  threadgroup half *lut_base = reinterpret_cast<threadgroup half *>(
      smem + (BM * AS_STRIDE + BK * BS_STRIDE) * sizeof(half));

  fp8_fill_luts<128u>(lut_base, p.fmt_a, p.fmt_b, tiitg);
  threadgroup_barrier(mem_flags::mem_threadgroup);
  threadgroup const half *lut_a = lut_base;
  threadgroup const half *lut_b = (p.fmt_a == p.fmt_b) ? lut_base : (lut_base + 256u);

  const uint sg_m = sgitg >> 1;
  const uint sg_n = sgitg & 1u;

  simdgroup_float8x8 acc[4][4];
  #pragma unroll
  for (uint im = 0; im < 4u; ++im) {
    #pragma unroll
    for (uint in = 0; in < 4u; ++in) {
      acc[im][in] = make_filled_simdgroup_matrix<float, 8>(0.0f);
    }
  }

  const bool a_rm_al4 = (p.stride_a1 == 1ul) && ((p.flags & 1u) != 0u);
  const bool b_rm = (p.stride_b1 == 1ul);
  const bool b_rm_al4 = b_rm && ((p.flags & 4u) != 0u);

  const uint a_row = tiitg >> 1;         // 0..63
  const uint a_kloc = (tiitg & 1u) << 4; // 0 or 16
  // When B is row-major [K, N], coalesce along N (4 threads per K-row, 16 cols each).
  const uint b_k_rm = tiitg >> 2;        // 0..31
  const uint b_n_rm = (tiitg & 3u) << 4; // 0, 16, 32, 48
  // When B is col-major/general, 2 threads per N-col, 16 K-elems each.
  const uint b_n_cm = tiitg >> 1;        // 0..63
  const uint b_k_cm = (tiitg & 1u) << 4; // 0 or 16

  for (uint k0 = 0u; k0 < K; k0 += BK) {
    // Load & LUT-decode A tile [64 x 32]
    {
      const uint gr = m0 + a_row;
      threadgroup half *a_dst = As + a_row * AS_STRIDE + a_kloc;
      if (gr < M && a_rm_al4 && k0 + a_kloc + 16u <= K) {
        device const uint *ap = reinterpret_cast<device const uint *>(
            A + ulong(gr) * p.stride_a0 + ulong(k0 + a_kloc));
        #pragma unroll
        for (uint j = 0; j < 4u; ++j) {
          *reinterpret_cast<threadgroup half4 *>(a_dst + j * 4u) =
              fp8_lut_u32(ap[j], lut_a);
        }
      } else if (gr < M) {
        const ulong row_base = ulong(gr) * p.stride_a0;
        #pragma unroll
        for (uint i = 0; i < 16u; ++i) {
          uint gk = k0 + a_kloc + i;
          a_dst[i] = (gk < K) ? lut_a[A[row_base + ulong(gk) * p.stride_a1]] : half(0.0h);
        }
      } else {
        #pragma unroll
        for (uint i = 0; i < 16u; ++i) a_dst[i] = half(0.0h);
      }
    }

    // Load & LUT-decode B tile [32 x 64]
    if (b_rm) {
      const uint gk = k0 + b_k_rm;
      threadgroup half *b_dst = Bs + b_k_rm * BS_STRIDE + b_n_rm;
      if (gk < K && b_rm_al4 && n0 + b_n_rm + 16u <= N) {
        device const uint *bp = reinterpret_cast<device const uint *>(
            B + ulong(gk) * p.stride_b0 + ulong(n0 + b_n_rm));
        #pragma unroll
        for (uint j = 0; j < 4u; ++j) {
          *reinterpret_cast<threadgroup half4 *>(b_dst + j * 4u) =
              fp8_lut_u32(bp[j], lut_b);
        }
      } else if (gk < K) {
        const ulong row_base = ulong(gk) * p.stride_b0;
        #pragma unroll
        for (uint i = 0; i < 16u; ++i) {
          uint gc = n0 + b_n_rm + i;
          b_dst[i] = (gc < N) ? lut_b[B[row_base + ulong(gc)]] : half(0.0h);
        }
      } else {
        #pragma unroll
        for (uint i = 0; i < 16u; ++i) b_dst[i] = half(0.0h);
      }
    } else {
      const uint gc = n0 + b_n_cm;
      if (gc < N) {
        const ulong col_base = ulong(gc) * p.stride_b1;
        #pragma unroll
        for (uint i = 0; i < 16u; ++i) {
          uint gk = k0 + b_k_cm + i;
          Bs[(b_k_cm + i) * BS_STRIDE + b_n_cm] =
              (gk < K) ? lut_b[B[ulong(gk) * p.stride_b0 + col_base]] : half(0.0h);
        }
      } else {
        #pragma unroll
        for (uint i = 0; i < 16u; ++i) {
          Bs[(b_k_cm + i) * BS_STRIDE + b_n_cm] = half(0.0h);
        }
      }
    }

    threadgroup_barrier(mem_flags::mem_threadgroup);

    #pragma unroll
    for (uint kk = 0u; kk < BK; kk += 8u) {
      simdgroup_half8x8 ma[4];
      simdgroup_half8x8 mb[4];
      threadgroup const half *a_sg = As + (sg_m * 32u) * AS_STRIDE + kk;
      simdgroup_load(ma[0], a_sg + 0u * AS_STRIDE, ulong(AS_STRIDE));
      simdgroup_load(ma[1], a_sg + 8u * AS_STRIDE, ulong(AS_STRIDE));
      simdgroup_load(ma[2], a_sg + 16u * AS_STRIDE, ulong(AS_STRIDE));
      simdgroup_load(ma[3], a_sg + 24u * AS_STRIDE, ulong(AS_STRIDE));
      threadgroup const half *b_sg = Bs + kk * BS_STRIDE + (sg_n * 32u);
      simdgroup_load(mb[0], b_sg + 0u, ulong(BS_STRIDE));
      simdgroup_load(mb[1], b_sg + 8u, ulong(BS_STRIDE));
      simdgroup_load(mb[2], b_sg + 16u, ulong(BS_STRIDE));
      simdgroup_load(mb[3], b_sg + 24u, ulong(BS_STRIDE));
      #pragma unroll
      for (uint im = 0; im < 4u; ++im) {
        #pragma unroll
        for (uint in = 0; in < 4u; ++in) {
          simdgroup_multiply_accumulate(acc[im][in], ma[im], mb[in], acc[im][in]);
        }
      }
    }

    threadgroup_barrier(mem_flags::mem_threadgroup);
  }

  // Epilogue reuses 16384B smem for 64x64 float Cs.
  threadgroup float *Cs = reinterpret_cast<threadgroup float *>(smem);
  #pragma unroll
  for (uint im = 0; im < 4u; ++im) {
    #pragma unroll
    for (uint in = 0; in < 4u; ++in) {
      simdgroup_store(acc[im][in],
                      Cs + (sg_m * 32u + im * 8u) * BN + (sg_n * 32u + in * 8u),
                      ulong(BN));
    }
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);

  const float s_res = (p.has_scale_res != 0u) ? scale_res[0] : 1.0f;
  for (uint idx = tiitg; idx < BM * BN; idx += 128u) {
    uint r = idx >> 6;
    uint c = idx & 63u;
    uint gr = m0 + r;
    uint gc = n0 + c;
    if (gr < M && gc < N) {
      float sa = fp8_load_scale_a(scale_a, p, gr, 0u);
      float sb = fp8_load_scale_b(scale_b, p, 0u, gc);
      float val = Cs[idx] * (sa * sb);
      if (p.has_bias != 0u) val += bias[gc];
      if (p.has_scale_res != 0u) val *= s_res;
      output[ulong(gr) * p.stride_out0 + ulong(gc) * p.stride_out1] =
          convert_fp8_mm_out<OutT, OutFp8Fmt>(val);
    }
  }
}

#if TP_QUANT_HAS_MPP
// ---------------------------------------------------------------------------
// Metal 4 MPP Neural-Accelerator FP8 TensorWise/RowWise GEMM (M > 4)
//
// Tile: BM = 64, BN = 64, BK = 64, NSG = 4 (128 threads/TG).
// Populates a 512-byte threadgroup half LUT[256] once at kernel start, loads
// FP8 A and B with 128-bit coalesced vector reads (layout-specialized for both
// row-major B and transposed B), decodes in 1 cycle via LUT into half smem,
// and executes Metal 4 MPP matmul2d (half x half -> float).
// ---------------------------------------------------------------------------
template <typename OutT, uint OutFp8Fmt, bool TRANS_B>
kernel void fp8_scaled_mm_tr_mpp_kernel(
    device const uchar *A [[buffer(0)]],
    device const uchar *B [[buffer(1)]],
    device const float *scale_a [[buffer(2)]],
    device const float *scale_b [[buffer(3)]],
    device const float *bias [[buffer(4)]],
    device const float *scale_res [[buffer(5)]],
    device OutT *output [[buffer(6)]],
    constant Fp8ScaledMmParams &p [[buffer(7)]],
    threadgroup uchar *smem [[threadgroup(0)]],
    uint2 tgpig [[threadgroup_position_in_grid]],
    uint tiitg [[thread_index_in_threadgroup]]) {
  constexpr uint BM = 64u;
  constexpr uint BN = 64u;
  constexpr uint BK = 64u;
  constexpr uint AS_STRIDE = 72u; // 64 * 72 * 2 = 9216B
  constexpr uint BS_STRIDE = 72u; // 64 * 72 * 2 = 9216B (+ 1024B LUT = 19456B <= 20480B)

  const uint M = p.M;
  const uint K = p.K;
  const uint N = p.N;
  const uint2 sw = quant_swizzle_tile_2d<BM, BN>(tgpig, M, N);
  const uint n0 = sw.x * BN;
  const uint m0 = sw.y * BM;
  if (m0 >= M || n0 >= N) return;

  threadgroup half *As = reinterpret_cast<threadgroup half *>(smem);
  threadgroup half *Bs = reinterpret_cast<threadgroup half *>(
      smem + BM * AS_STRIDE * sizeof(half));
  threadgroup half *lut_base = reinterpret_cast<threadgroup half *>(
      smem + (BM * AS_STRIDE + (TRANS_B ? BN : BK) * BS_STRIDE) * sizeof(half));

  fp8_fill_luts<128u>(lut_base, p.fmt_a, p.fmt_b, tiitg);
  threadgroup_barrier(mem_flags::mem_threadgroup);
  threadgroup const half *lut_a = lut_base;
  threadgroup const half *lut_b = (p.fmt_a == p.fmt_b) ? lut_base : (lut_base + 256u);

  constexpr auto desc = mpp::tensor_ops::matmul2d_descriptor(
      int(BM),
      int(BN),
      dynamic_length_v<int>,
      false,
      TRANS_B,
      true,
      mpp::tensor_ops::matmul2d_descriptor::mode::multiply_accumulate);
  mpp::tensor_ops::matmul2d<desc, execution_simdgroups<4>> op;

  using HalfSmemTensor = tensor<threadgroup half, dextents<int32_t, 2>, tensor_inline>;
  using FloatSmemTensor = tensor<threadgroup float, dextents<int32_t, 2>, tensor_inline>;

  auto res = op.template get_destination_cooperative_tensor<
      HalfSmemTensor, HalfSmemTensor, float>();
  #pragma unroll
  for (uint16_t i = 0; i < res.get_capacity(); ++i) {
    if (res.is_valid_element(i)) {
      res[i] = 0.0f;
    }
  }

  const bool a_rm_al16 = (p.stride_a1 == 1ul) && ((p.flags & 2u) != 0u);
  const bool b_al16 = ((p.flags & 16u) != 0u);
  const uint row_idx = tiitg >> 1;         // 0..63
  const uint col_off = (tiitg & 1u) << 5;  // 0 or 32

  for (uint k0 = 0u; k0 < K; k0 += BK) {
    // Load & LUT-decode A tile [64 x 64]: 2 threads/row, 32 bytes/thread.
    {
      const uint gr = m0 + row_idx;
      threadgroup half *a_dst = As + row_idx * AS_STRIDE + col_off;
      if (gr < M && a_rm_al16 && k0 + col_off + 32u <= K) {
        device const uint4 *ap = reinterpret_cast<device const uint4 *>(
            A + ulong(gr) * p.stride_a0 + ulong(k0 + col_off));
        uint4 v0 = ap[0];
        uint4 v1 = ap[1];
        *reinterpret_cast<threadgroup half4 *>(a_dst + 0u) = fp8_lut_u32(v0.x, lut_a);
        *reinterpret_cast<threadgroup half4 *>(a_dst + 4u) = fp8_lut_u32(v0.y, lut_a);
        *reinterpret_cast<threadgroup half4 *>(a_dst + 8u) = fp8_lut_u32(v0.z, lut_a);
        *reinterpret_cast<threadgroup half4 *>(a_dst + 12u) = fp8_lut_u32(v0.w, lut_a);
        *reinterpret_cast<threadgroup half4 *>(a_dst + 16u) = fp8_lut_u32(v1.x, lut_a);
        *reinterpret_cast<threadgroup half4 *>(a_dst + 20u) = fp8_lut_u32(v1.y, lut_a);
        *reinterpret_cast<threadgroup half4 *>(a_dst + 24u) = fp8_lut_u32(v1.z, lut_a);
        *reinterpret_cast<threadgroup half4 *>(a_dst + 28u) = fp8_lut_u32(v1.w, lut_a);
      } else if (gr < M) {
        const ulong row_base = ulong(gr) * p.stride_a0;
        #pragma unroll
        for (uint i = 0; i < 32u; ++i) {
          uint gk = k0 + col_off + i;
          a_dst[i] = (gk < K) ? lut_a[A[row_base + ulong(gk) * p.stride_a1]] : half(0.0h);
        }
      } else {
        #pragma unroll
        for (uint i = 0; i < 32u; ++i) a_dst[i] = half(0.0h);
      }
    }

    // Load & LUT-decode B tile [64 x 64] (coalesced along N if !TRANS_B, along K if TRANS_B).
    if IF_CONSTEXPR (!TRANS_B) {
      const uint gk = k0 + row_idx;
      threadgroup half *b_dst = Bs + row_idx * BS_STRIDE + col_off;
      if (gk < K && p.stride_b1 == 1ul && b_al16 && n0 + col_off + 32u <= N) {
        device const uint4 *bp = reinterpret_cast<device const uint4 *>(
            B + ulong(gk) * p.stride_b0 + ulong(n0 + col_off));
        uint4 v0 = bp[0];
        uint4 v1 = bp[1];
        *reinterpret_cast<threadgroup half4 *>(b_dst + 0u) = fp8_lut_u32(v0.x, lut_b);
        *reinterpret_cast<threadgroup half4 *>(b_dst + 4u) = fp8_lut_u32(v0.y, lut_b);
        *reinterpret_cast<threadgroup half4 *>(b_dst + 8u) = fp8_lut_u32(v0.z, lut_b);
        *reinterpret_cast<threadgroup half4 *>(b_dst + 12u) = fp8_lut_u32(v0.w, lut_b);
        *reinterpret_cast<threadgroup half4 *>(b_dst + 16u) = fp8_lut_u32(v1.x, lut_b);
        *reinterpret_cast<threadgroup half4 *>(b_dst + 20u) = fp8_lut_u32(v1.y, lut_b);
        *reinterpret_cast<threadgroup half4 *>(b_dst + 24u) = fp8_lut_u32(v1.z, lut_b);
        *reinterpret_cast<threadgroup half4 *>(b_dst + 28u) = fp8_lut_u32(v1.w, lut_b);
      } else if (gk < K) {
        const ulong row_base = ulong(gk) * p.stride_b0;
        #pragma unroll
        for (uint i = 0; i < 32u; ++i) {
          uint gc = n0 + col_off + i;
          b_dst[i] = (gc < N) ? lut_b[B[row_base + ulong(gc) * p.stride_b1]] : half(0.0h);
        }
      } else {
        #pragma unroll
        for (uint i = 0; i < 32u; ++i) b_dst[i] = half(0.0h);
      }
    } else {
      const uint gc = n0 + row_idx;
      threadgroup half *b_dst = Bs + row_idx * BS_STRIDE + col_off;
      if (gc < N && p.stride_b0 == 1ul && b_al16 && k0 + col_off + 32u <= K) {
        device const uint4 *bp = reinterpret_cast<device const uint4 *>(
            B + ulong(gc) * p.stride_b1 + ulong(k0 + col_off));
        uint4 v0 = bp[0];
        uint4 v1 = bp[1];
        *reinterpret_cast<threadgroup half4 *>(b_dst + 0u) = fp8_lut_u32(v0.x, lut_b);
        *reinterpret_cast<threadgroup half4 *>(b_dst + 4u) = fp8_lut_u32(v0.y, lut_b);
        *reinterpret_cast<threadgroup half4 *>(b_dst + 8u) = fp8_lut_u32(v0.z, lut_b);
        *reinterpret_cast<threadgroup half4 *>(b_dst + 12u) = fp8_lut_u32(v0.w, lut_b);
        *reinterpret_cast<threadgroup half4 *>(b_dst + 16u) = fp8_lut_u32(v1.x, lut_b);
        *reinterpret_cast<threadgroup half4 *>(b_dst + 20u) = fp8_lut_u32(v1.y, lut_b);
        *reinterpret_cast<threadgroup half4 *>(b_dst + 24u) = fp8_lut_u32(v1.z, lut_b);
        *reinterpret_cast<threadgroup half4 *>(b_dst + 28u) = fp8_lut_u32(v1.w, lut_b);
      } else if (gc < N) {
        const ulong col_base = ulong(gc) * p.stride_b1;
        #pragma unroll
        for (uint i = 0; i < 32u; ++i) {
          uint gk = k0 + col_off + i;
          b_dst[i] = (gk < K) ? lut_b[B[ulong(gk) * p.stride_b0 + col_base]] : half(0.0h);
        }
      } else {
        #pragma unroll
        for (uint i = 0; i < 32u; ++i) b_dst[i] = half(0.0h);
      }
    }

    threadgroup_barrier(mem_flags::mem_threadgroup);

    const int kExt = int(min(BK, K - k0));
    HalfSmemTensor tA(As, dextents<int32_t, 2>(kExt, int(BM)),
                      array<int32_t, 2>{1, int(AS_STRIDE)});
    HalfSmemTensor tB(Bs,
                      TRANS_B ? dextents<int32_t, 2>(kExt, int(BN))
                              : dextents<int32_t, 2>(int(BN), kExt),
                      array<int32_t, 2>{1, int(BS_STRIDE)});
    op.run(tA, tB, res);

    threadgroup_barrier(mem_flags::mem_threadgroup);
  }

  // Epilogue: store FP32 cooperative accumulator to smem [64 x 64] (16384B),
  // apply tensor/row scales, optional bias, optional scale_res, convert & store.
  threadgroup float *Cs = reinterpret_cast<threadgroup float *>(smem);
  FloatSmemTensor tC(Cs, dextents<int32_t, 2>(int(BN), int(BM)),
                     array<int32_t, 2>{1, int(BN)});
  res.store(tC);
  threadgroup_barrier(mem_flags::mem_threadgroup);

  const float s_res = (p.has_scale_res != 0u) ? scale_res[0] : 1.0f;
  for (uint idx = tiitg; idx < BM * BN; idx += 128u) {
    uint r = idx >> 6;
    uint c = idx & 63u;
    uint gr = m0 + r;
    uint gc = n0 + c;
    if (gr < M && gc < N) {
      float sa = fp8_load_scale_a(scale_a, p, gr, 0u);
      float sb = fp8_load_scale_b(scale_b, p, 0u, gc);
      float val = Cs[idx] * (sa * sb);
      if (p.has_bias != 0u) val += bias[gc];
      if (p.has_scale_res != 0u) val *= s_res;
      output[ulong(gr) * p.stride_out0 + ulong(gc) * p.stride_out1] =
          convert_fp8_mm_out<OutT, OutFp8Fmt>(val);
    }
  }
}
#endif // TP_QUANT_HAS_MPP

// FP8 BlockWise (1x128 / 128x128 / general block_k) tiled simdgroup_matrix GEMM.
// Uses a 512-byte threadgroup half LUT[256] (1-cycle decode) and applies
// per-block scales in FP32 on tile load to preserve full dynamic range.
template <typename OutT, uint OutFp8Fmt>
kernel void fp8_scaled_mm_blk_kernel(
    device const uchar *A [[buffer(0)]],
    device const uchar *B [[buffer(1)]],
    device const float *scale_a [[buffer(2)]],
    device const float *scale_b [[buffer(3)]],
    device const float *bias [[buffer(4)]],
    device const float *scale_res [[buffer(5)]],
    device OutT *output [[buffer(6)]],
    constant Fp8ScaledMmParams &p [[buffer(7)]],
    threadgroup uchar *smem [[threadgroup(0)]],
    uint2 tgpig [[threadgroup_position_in_grid]],
    uint tiitg [[thread_index_in_threadgroup]],
    uint sgitg [[simdgroup_index_in_threadgroup]]) {
  constexpr uint BM = 32u;
  constexpr uint BN = 64u;
  constexpr uint BK = 32u;
  constexpr uint AS_STRIDE = 40u; // 32 * 40 * 4 = 5120B
  constexpr uint BS_STRIDE = 72u; // 32 * 72 * 4 = 9216B (+ 1024B LUT = 15360B <= 16384B)

  const uint M = p.M;
  const uint K = p.K;
  const uint N = p.N;
  const uint n0 = tgpig.x * BN;
  const uint m0 = tgpig.y * BM;
  if (m0 >= M || n0 >= N) return;

  threadgroup float *As = reinterpret_cast<threadgroup float *>(smem);
  threadgroup float *Bs = reinterpret_cast<threadgroup float *>(
      smem + BM * AS_STRIDE * sizeof(float));
  threadgroup half *lut_base = reinterpret_cast<threadgroup half *>(
      smem + (BM * AS_STRIDE + BK * BS_STRIDE) * sizeof(float));

  fp8_fill_luts<128u>(lut_base, p.fmt_a, p.fmt_b, tiitg);
  threadgroup_barrier(mem_flags::mem_threadgroup);
  threadgroup const half *lut_a = lut_base;
  threadgroup const half *lut_b = (p.fmt_a == p.fmt_b) ? lut_base : (lut_base + 256u);

  const uint sg_m = sgitg >> 1;
  const uint sg_n = sgitg & 1u;

  simdgroup_float8x8 acc[2][4];
  #pragma unroll
  for (uint im = 0; im < 2u; ++im) {
    #pragma unroll
    for (uint in = 0; in < 4u; ++in) {
      acc[im][in] = make_filled_simdgroup_matrix<float, 8>(0.0f);
    }
  }

  const uint a_row = tiitg >> 2;
  const uint a_kloc = (tiitg & 3u) << 3;
  const uint b_nloc = tiitg >> 1;
  const uint b_kloc = (tiitg & 1u) << 4;

  for (uint k0 = 0u; k0 < K; k0 += BK) {
    {
      const uint gr = m0 + a_row;
      threadgroup float *a_dst = As + a_row * AS_STRIDE + a_kloc;
      if (gr < M) {
        const ulong row_base = ulong(gr) * p.stride_a0;
        if (p.block_k >= 32u) {
          const float sa = fp8_load_scale_a(scale_a, p, gr, k0);
          #pragma unroll
          for (uint i = 0; i < 8u; ++i) {
            uint gk = k0 + a_kloc + i;
            a_dst[i] = (gk < K)
                ? (float(lut_a[A[row_base + ulong(gk) * p.stride_a1]]) * sa)
                : 0.0f;
          }
        } else {
          #pragma unroll
          for (uint i = 0; i < 8u; ++i) {
            uint gk = k0 + a_kloc + i;
            a_dst[i] = (gk < K)
                ? (float(lut_a[A[row_base + ulong(gk) * p.stride_a1]]) *
                   fp8_load_scale_a(scale_a, p, gr, gk))
                : 0.0f;
          }
        }
      } else {
        #pragma unroll
        for (uint i = 0; i < 8u; ++i) a_dst[i] = 0.0f;
      }
    }

    {
      const uint gc = n0 + b_nloc;
      if (gc < N) {
        const ulong col_base = ulong(gc) * p.stride_b1;
        if (p.block_k >= 32u) {
          const float sb = fp8_load_scale_b(scale_b, p, k0, gc);
          #pragma unroll
          for (uint i = 0; i < 16u; ++i) {
            uint gk = k0 + b_kloc + i;
            Bs[(b_kloc + i) * BS_STRIDE + b_nloc] = (gk < K)
                ? (float(lut_b[B[ulong(gk) * p.stride_b0 + col_base]]) * sb)
                : 0.0f;
          }
        } else {
          #pragma unroll
          for (uint i = 0; i < 16u; ++i) {
            uint gk = k0 + b_kloc + i;
            Bs[(b_kloc + i) * BS_STRIDE + b_nloc] = (gk < K)
                ? (float(lut_b[B[ulong(gk) * p.stride_b0 + col_base]]) *
                   fp8_load_scale_b(scale_b, p, gk, gc))
                : 0.0f;
          }
        }
      } else {
        #pragma unroll
        for (uint i = 0; i < 16u; ++i) {
          Bs[(b_kloc + i) * BS_STRIDE + b_nloc] = 0.0f;
        }
      }
    }

    threadgroup_barrier(mem_flags::mem_threadgroup);

    #pragma unroll
    for (uint kk = 0u; kk < BK; kk += 8u) {
      simdgroup_float8x8 ma[2];
      simdgroup_float8x8 mb[4];
      simdgroup_load(ma[0], As + (sg_m * 16u + 0u) * AS_STRIDE + kk, ulong(AS_STRIDE));
      simdgroup_load(ma[1], As + (sg_m * 16u + 8u) * AS_STRIDE + kk, ulong(AS_STRIDE));
      simdgroup_load(mb[0], Bs + kk * BS_STRIDE + (sg_n * 32u + 0u), ulong(BS_STRIDE));
      simdgroup_load(mb[1], Bs + kk * BS_STRIDE + (sg_n * 32u + 8u), ulong(BS_STRIDE));
      simdgroup_load(mb[2], Bs + kk * BS_STRIDE + (sg_n * 32u + 16u), ulong(BS_STRIDE));
      simdgroup_load(mb[3], Bs + kk * BS_STRIDE + (sg_n * 32u + 24u), ulong(BS_STRIDE));
      #pragma unroll
      for (uint im = 0; im < 2u; ++im) {
        #pragma unroll
        for (uint in = 0; in < 4u; ++in) {
          simdgroup_multiply_accumulate(acc[im][in], ma[im], mb[in], acc[im][in]);
        }
      }
    }

    threadgroup_barrier(mem_flags::mem_threadgroup);
  }

  threadgroup float *Cs = reinterpret_cast<threadgroup float *>(smem);
  #pragma unroll
  for (uint im = 0; im < 2u; ++im) {
    #pragma unroll
    for (uint in = 0; in < 4u; ++in) {
      simdgroup_store(acc[im][in],
                      Cs + (sg_m * 16u + im * 8u) * BN + (sg_n * 32u + in * 8u),
                      ulong(BN));
    }
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);

  const float s_res = (p.has_scale_res != 0u) ? scale_res[0] : 1.0f;
  for (uint idx = tiitg; idx < BM * BN; idx += 128u) {
    uint r = idx / BN;
    uint c = idx - r * BN;
    uint gr = m0 + r;
    uint gc = n0 + c;
    if (gr < M && gc < N) {
      float val = Cs[idx];
      if (p.has_bias != 0u) val += bias[gc];
      if (p.has_scale_res != 0u) val *= s_res;
      output[ulong(gr) * p.stride_out0 + ulong(gc) * p.stride_out1] =
          convert_fp8_mm_out<OutT, OutFp8Fmt>(val);
    }
  }
}

// High-throughput coalesced NN FP8 GEMV (B row-major, stride_b1 == 1, M <= 4).
// 256 threads (8 simdgroups) populate the 512-byte LUT in 1 write/thread.
// 2D simdgroup layout: 8 column lanes x 4 K-sublanes, 8 contiguous FP8 weights
// (uint2 = 64-bit coalesced read) per lane -> 64B coalesced row reads, 4x K unroll.
template <typename OutT, uint OutFp8Fmt, uint M_TILE>
kernel void fp8_scaled_gemv_nn_kernel(
    device const uchar *A [[buffer(0)]],
    device const uchar *B [[buffer(1)]],
    device const float *scale_a [[buffer(2)]],
    device const float *scale_b [[buffer(3)]],
    device const float *bias [[buffer(4)]],
    device const float *scale_res [[buffer(5)]],
    device OutT *output [[buffer(6)]],
    constant Fp8ScaledMmParams &p [[buffer(7)]],
    uint2 tgpig [[threadgroup_position_in_grid]],
    uint tiitg [[thread_index_in_threadgroup]],
    uint tiisg [[thread_index_in_simdgroup]],
    uint sgitg [[simdgroup_index_in_threadgroup]]) {
  constexpr uint NSIMD = 8u;
  constexpr uint C_LANES = 8u;
  constexpr uint KQ = 4u;
  constexpr uint VEC = 8u;
  constexpr uint BLOCK_N = C_LANES * VEC; // 64
  constexpr uint K_CHUNK = KQ * 4u;       // 16
  constexpr uint K_STRIDE = NSIMD * K_CHUNK; // 128

  threadgroup half lut_mem[512];
  threadgroup float red[NSIMD][BLOCK_N];

  const uint M = p.M;
  const uint K = p.K;
  const uint N = p.N;
  const uint col0 = tgpig.x * BLOCK_N;
  const uint m_base = tgpig.y * M_TILE;
  if (col0 >= N || m_base >= M) return;
  const uint m_count = min(M_TILE, M - m_base);

  fp8_fill_luts<256u>(lut_mem, p.fmt_a, p.fmt_b, tiitg);
  threadgroup_barrier(mem_flags::mem_threadgroup);
  threadgroup const half *lut_a = lut_mem;
  threadgroup const half *lut_b = (p.fmt_a == p.fmt_b) ? lut_mem : (lut_mem + 256u);

  const uint kq = tiisg >> 3;         // 0..3
  const uint cl = tiisg & 7u;         // 0..7
  const uint n0 = col0 + cl * VEC;
  const bool b_al8 = ((p.flags & 8u) != 0u);
  const bool is_blockwise = (p.mode_a >= 2u || p.mode_b >= 2u);
  const ulong ldb = p.stride_b0;

  float4 acc0[M_TILE];
  float4 acc1[M_TILE];
  #pragma unroll
  for (uint im = 0; im < M_TILE; ++im) {
    acc0[im] = float4(0.0f);
    acc1[im] = float4(0.0f);
  }

  const uint k_full = (K / K_STRIDE) * K_STRIDE;

  if (!is_blockwise) {
    if (n0 + VEC <= N) {
      // Hot path: 64-bit coalesced weight loads, 1-cycle LUT decode, 4x K unroll.
      for (uint kb = sgitg * K_CHUNK; kb < k_full; kb += K_STRIDE) {
        const uint k0 = kb + kq;
        const uint k1 = k0 + KQ;
        const uint k2 = k0 + 2u * KQ;
        const uint k3 = k0 + 3u * KQ;

        uint2 w0, w1, w2, w3;
        if (b_al8) {
          w0 = *reinterpret_cast<device const uint2 *>(B + ulong(k0) * ldb + ulong(n0));
          w1 = *reinterpret_cast<device const uint2 *>(B + ulong(k1) * ldb + ulong(n0));
          w2 = *reinterpret_cast<device const uint2 *>(B + ulong(k2) * ldb + ulong(n0));
          w3 = *reinterpret_cast<device const uint2 *>(B + ulong(k3) * ldb + ulong(n0));
        } else {
          device const uchar *p0 = B + ulong(k0) * ldb + ulong(n0);
          device const uchar *p1 = B + ulong(k1) * ldb + ulong(n0);
          device const uchar *p2 = B + ulong(k2) * ldb + ulong(n0);
          device const uchar *p3 = B + ulong(k3) * ldb + ulong(n0);
          w0 = uint2(uint(p0[0]) | (uint(p0[1]) << 8) | (uint(p0[2]) << 16) | (uint(p0[3]) << 24),
                     uint(p0[4]) | (uint(p0[5]) << 8) | (uint(p0[6]) << 16) | (uint(p0[7]) << 24));
          w1 = uint2(uint(p1[0]) | (uint(p1[1]) << 8) | (uint(p1[2]) << 16) | (uint(p1[3]) << 24),
                     uint(p1[4]) | (uint(p1[5]) << 8) | (uint(p1[6]) << 16) | (uint(p1[7]) << 24));
          w2 = uint2(uint(p2[0]) | (uint(p2[1]) << 8) | (uint(p2[2]) << 16) | (uint(p2[3]) << 24),
                     uint(p2[4]) | (uint(p2[5]) << 8) | (uint(p2[6]) << 16) | (uint(p2[7]) << 24));
          w3 = uint2(uint(p3[0]) | (uint(p3[1]) << 8) | (uint(p3[2]) << 16) | (uint(p3[3]) << 24),
                     uint(p3[4]) | (uint(p3[5]) << 8) | (uint(p3[6]) << 16) | (uint(p3[7]) << 24));
        }

        const float4 b0_0 = float4(fp8_lut_u32(w0.x, lut_b));
        const float4 b0_1 = float4(fp8_lut_u32(w0.y, lut_b));
        const float4 b1_0 = float4(fp8_lut_u32(w1.x, lut_b));
        const float4 b1_1 = float4(fp8_lut_u32(w1.y, lut_b));
        const float4 b2_0 = float4(fp8_lut_u32(w2.x, lut_b));
        const float4 b2_1 = float4(fp8_lut_u32(w2.y, lut_b));
        const float4 b3_0 = float4(fp8_lut_u32(w3.x, lut_b));
        const float4 b3_1 = float4(fp8_lut_u32(w3.y, lut_b));

        #pragma unroll
        for (uint im = 0; im < M_TILE; ++im) {
          if (im < m_count) {
            const ulong a_rb = ulong(m_base + im) * p.stride_a0;
            const float a0 = float(lut_a[A[a_rb + ulong(k0) * p.stride_a1]]);
            const float a1 = float(lut_a[A[a_rb + ulong(k1) * p.stride_a1]]);
            const float a2 = float(lut_a[A[a_rb + ulong(k2) * p.stride_a1]]);
            const float a3 = float(lut_a[A[a_rb + ulong(k3) * p.stride_a1]]);
            acc0[im] = fma(b0_0, float4(a0),
                       fma(b1_0, float4(a1),
                       fma(b2_0, float4(a2),
                       fma(b3_0, float4(a3), acc0[im]))));
            acc1[im] = fma(b0_1, float4(a0),
                       fma(b1_1, float4(a1),
                       fma(b2_1, float4(a2),
                       fma(b3_1, float4(a3), acc1[im]))));
          }
        }
      }

      // Tail K rows (0..127 remaining).
      for (uint k = k_full + sgitg * KQ + kq; k < K; k += NSIMD * KQ) {
        uint2 w0;
        if (b_al8) {
          w0 = *reinterpret_cast<device const uint2 *>(B + ulong(k) * ldb + ulong(n0));
        } else {
          device const uchar *p0 = B + ulong(k) * ldb + ulong(n0);
          w0 = uint2(uint(p0[0]) | (uint(p0[1]) << 8) | (uint(p0[2]) << 16) | (uint(p0[3]) << 24),
                     uint(p0[4]) | (uint(p0[5]) << 8) | (uint(p0[6]) << 16) | (uint(p0[7]) << 24));
        }
        const float4 b0_0 = float4(fp8_lut_u32(w0.x, lut_b));
        const float4 b0_1 = float4(fp8_lut_u32(w0.y, lut_b));
        #pragma unroll
        for (uint im = 0; im < M_TILE; ++im) {
          if (im < m_count) {
            const float av = float(lut_a[A[ulong(m_base + im) * p.stride_a0 + ulong(k) * p.stride_a1]]);
            acc0[im] = fma(b0_0, float4(av), acc0[im]);
            acc1[im] = fma(b0_1, float4(av), acc1[im]);
          }
        }
      }
    } else if (n0 < N) {
      // Partial-N edge columns (< 8 valid columns).
      const uint valid_n = N - n0;
      for (uint k = sgitg * KQ + kq; k < K; k += NSIMD * KQ) {
        device const uchar *bp = B + ulong(k) * ldb + ulong(n0);
        float bv[8];
        #pragma unroll
        for (uint j = 0; j < 8u; ++j) {
          bv[j] = (j < valid_n) ? float(lut_b[bp[j]]) : 0.0f;
        }
        float4 b0_0(bv[0], bv[1], bv[2], bv[3]);
        float4 b0_1(bv[4], bv[5], bv[6], bv[7]);
        #pragma unroll
        for (uint im = 0; im < M_TILE; ++im) {
          if (im < m_count) {
            const float av = float(lut_a[A[ulong(m_base + im) * p.stride_a0 + ulong(k) * p.stride_a1]]);
            acc0[im] = fma(b0_0, float4(av), acc0[im]);
            acc1[im] = fma(b0_1, float4(av), acc1[im]);
          }
        }
      }
    }
  } else if (n0 < N) {
    // BlockWise scaling path (exact per-block scale_a / scale_b).
    const uint valid_n = min(VEC, N - n0);
    for (uint k = sgitg * KQ + kq; k < K; k += NSIMD * KQ) {
      device const uchar *bp = B + ulong(k) * ldb + ulong(n0);
      float bv[8];
      #pragma unroll
      for (uint j = 0; j < 8u; ++j) {
        bv[j] = (j < valid_n)
            ? (float(lut_b[bp[j]]) * fp8_load_scale_b(scale_b, p, k, n0 + j))
            : 0.0f;
      }
      float4 b0_0(bv[0], bv[1], bv[2], bv[3]);
      float4 b0_1(bv[4], bv[5], bv[6], bv[7]);
      #pragma unroll
      for (uint im = 0; im < M_TILE; ++im) {
        if (im < m_count) {
          const uint gr = m_base + im;
          const float av = float(lut_a[A[ulong(gr) * p.stride_a0 + ulong(k) * p.stride_a1]]) *
                           fp8_load_scale_a(scale_a, p, gr, k);
          acc0[im] = fma(b0_0, float4(av), acc0[im]);
          acc1[im] = fma(b0_1, float4(av), acc1[im]);
        }
      }
    }
  }

  // Fold KQ = 4 k-sublanes in registers via simd_shuffle_down, then reduce
  // across NSIMD = 8 simdgroups through 2 KiB threadgroup memory.
  const float s_res = (p.has_scale_res != 0u) ? scale_res[0] : 1.0f;
  #pragma unroll
  for (uint im = 0; im < M_TILE; ++im) {
    if (im >= m_count) break;
    float4 s0 = acc0[im];
    float4 s1 = acc1[im];
    s0 += simd_shuffle_down(s0, ushort(16));
    s1 += simd_shuffle_down(s1, ushort(16));
    s0 += simd_shuffle_down(s0, ushort(8));
    s1 += simd_shuffle_down(s1, ushort(8));
    if (kq == 0u) {
      red[sgitg][cl * 8u + 0u] = s0.x;
      red[sgitg][cl * 8u + 1u] = s0.y;
      red[sgitg][cl * 8u + 2u] = s0.z;
      red[sgitg][cl * 8u + 3u] = s0.w;
      red[sgitg][cl * 8u + 4u] = s1.x;
      red[sgitg][cl * 8u + 5u] = s1.y;
      red[sgitg][cl * 8u + 6u] = s1.z;
      red[sgitg][cl * 8u + 7u] = s1.w;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (tiitg < BLOCK_N) {
      const uint gc = col0 + tiitg;
      if (gc < N) {
        float tot = (red[0][tiitg] + red[1][tiitg]) +
                    (red[2][tiitg] + red[3][tiitg]) +
                    (red[4][tiitg] + red[5][tiitg]) +
                    (red[6][tiitg] + red[7][tiitg]);
        const uint gr = m_base + im;
        if (!is_blockwise) {
          tot *= fp8_load_scale_a(scale_a, p, gr, 0u) *
                 fp8_load_scale_b(scale_b, p, 0u, gc);
        }
        if (p.has_bias != 0u) tot += bias[gc];
        if (p.has_scale_res != 0u) tot *= s_res;
        output[ulong(gr) * p.stride_out0 + ulong(gc) * p.stride_out1] =
            convert_fp8_mm_out<OutT, OutFp8Fmt>(tot);
      }
    }
    if IF_CONSTEXPR (M_TILE > 1u) {
      if (im + 1u < m_count) {
        threadgroup_barrier(mem_flags::mem_threadgroup);
      }
    }
  }
}

// Decode-oriented FP8 SIMD-group GEMV for transposed B (stride_b0 == 1) and
// general strides (M <= 4), accelerated by a 512-byte threadgroup half LUT[256].
template <typename OutT, uint OutFp8Fmt>
kernel void fp8_scaled_gemv_nt_kernel(
    device const uchar *A [[buffer(0)]],
    device const uchar *B [[buffer(1)]],
    device const float *scale_a [[buffer(2)]],
    device const float *scale_b [[buffer(3)]],
    device const float *bias [[buffer(4)]],
    device const float *scale_res [[buffer(5)]],
    device OutT *output [[buffer(6)]],
    constant Fp8ScaledMmParams &p [[buffer(7)]],
    uint2 tgpig [[threadgroup_position_in_grid]],
    uint tiitg [[thread_index_in_threadgroup]],
    uint tiisg [[thread_index_in_simdgroup]],
    uint sgitg [[simdgroup_index_in_threadgroup]]) {
  constexpr uint M_MAX = 4u;
  threadgroup half lut_mem[512];

  const uint M = p.M;
  const uint K = p.K;
  const uint N = p.N;

  const uint m_base = tgpig.y * M_MAX;
  if (tgpig.x * 16u >= N || m_base >= M) return;
  const uint m_count = min(M_MAX, M - m_base);

  fp8_fill_luts<128u>(lut_mem, p.fmt_a, p.fmt_b, tiitg);
  threadgroup_barrier(mem_flags::mem_threadgroup);
  threadgroup const half *lut_a = lut_mem;
  threadgroup const half *lut_b = (p.fmt_a == p.fmt_b) ? lut_mem : (lut_mem + 256u);

  const uint n_base = (tgpig.x * 4u + sgitg) * 4u;
  if (n_base >= N) return;

  const bool is_blockwise = (p.mode_a >= 2u || p.mode_b >= 2u);
  const bool b_cm_al8 = (p.stride_b0 == 1ul) && ((p.flags & 8u) != 0u);
  const bool a_rm_al4 = (p.stride_a1 == 1ul) && ((p.flags & 1u) != 0u);

  uint nc[4];
  #pragma unroll
  for (uint r = 0; r < 4u; ++r) {
    nc[r] = (n_base + r < N) ? (n_base + r) : n_base;
  }

  float acc[4][M_MAX];
  #pragma unroll
  for (uint r = 0; r < 4u; ++r) {
    #pragma unroll
    for (uint im = 0; im < M_MAX; ++im) {
      acc[r][im] = 0.0f;
    }
  }

  // Fast 8-byte coalesced NT path (stride_b0 == 1, non-blockwise).
  if (!is_blockwise && b_cm_al8 && (K & 7u) == 0u) {
    for (uint k = tiisg * 8u; k < K; k += 256u) {
      float4 b0[4], b1[4];
      #pragma unroll
      for (uint r = 0; r < 4u; ++r) {
        uint2 w = *reinterpret_cast<device const uint2 *>(
            B + ulong(nc[r]) * p.stride_b1 + ulong(k));
        b0[r] = float4(fp8_lut_u32(w.x, lut_b));
        b1[r] = float4(fp8_lut_u32(w.y, lut_b));
      }
      #pragma unroll
      for (uint im = 0; im < M_MAX; ++im) {
        if (im < m_count) {
          float4 a0, a1;
          const ulong row_base = ulong(m_base + im) * p.stride_a0;
          if (a_rm_al4) {
            device const uint *ap = reinterpret_cast<device const uint *>(A + row_base + ulong(k));
            a0 = float4(fp8_lut_u32(ap[0], lut_a));
            a1 = float4(fp8_lut_u32(ap[1], lut_a));
          } else {
            a0 = float4(float(lut_a[A[row_base + ulong(k + 0u) * p.stride_a1]]),
                        float(lut_a[A[row_base + ulong(k + 1u) * p.stride_a1]]),
                        float(lut_a[A[row_base + ulong(k + 2u) * p.stride_a1]]),
                        float(lut_a[A[row_base + ulong(k + 3u) * p.stride_a1]]));
            a1 = float4(float(lut_a[A[row_base + ulong(k + 4u) * p.stride_a1]]),
                        float(lut_a[A[row_base + ulong(k + 5u) * p.stride_a1]]),
                        float(lut_a[A[row_base + ulong(k + 6u) * p.stride_a1]]),
                        float(lut_a[A[row_base + ulong(k + 7u) * p.stride_a1]]));
          }
          #pragma unroll
          for (uint r = 0; r < 4u; ++r) {
            acc[r][im] += dot(a0, b0[r]) + dot(a1, b1[r]);
          }
        }
      }
    }
  } else {
    for (uint k = tiisg * 4u; k < K; k += 128u) {
      const uint kend = min(k + 4u, K);
      float b_vals[4][4];
      #pragma unroll
      for (uint r = 0; r < 4u; ++r) {
        const ulong col_base = ulong(nc[r]) * p.stride_b1;
        const float sb = is_blockwise ? fp8_load_scale_b(scale_b, p, k, nc[r]) : 1.0f;
        for (uint j = 0; j < 4u; ++j) {
          uint gk = k + j;
          if (gk < kend) {
            float bv = float(lut_b[B[ulong(gk) * p.stride_b0 + col_base]]);
            if (is_blockwise) {
              bv *= (p.block_k >= 4u) ? sb : fp8_load_scale_b(scale_b, p, gk, nc[r]);
            }
            b_vals[r][j] = bv;
          } else {
            b_vals[r][j] = 0.0f;
          }
        }
      }

      #pragma unroll
      for (uint im = 0; im < M_MAX; ++im) {
        if (im < m_count) {
          const uint gr = m_base + im;
          const ulong row_base = ulong(gr) * p.stride_a0;
          const float sa = is_blockwise ? fp8_load_scale_a(scale_a, p, gr, k) : 1.0f;
          float a_vals[4];
          for (uint j = 0; j < 4u; ++j) {
            uint gk = k + j;
            if (gk < kend) {
              float av = float(lut_a[A[row_base + ulong(gk) * p.stride_a1]]);
              if (is_blockwise) {
                av *= (p.block_k >= 4u) ? sa : fp8_load_scale_a(scale_a, p, gr, gk);
              }
              a_vals[j] = av;
            } else {
              a_vals[j] = 0.0f;
            }
          }
          #pragma unroll
          for (uint r = 0; r < 4u; ++r) {
            acc[r][im] = fma(a_vals[0], b_vals[r][0],
                         fma(a_vals[1], b_vals[r][1],
                         fma(a_vals[2], b_vals[r][2],
                         fma(a_vals[3], b_vals[r][3], acc[r][im]))));
          }
        }
      }
    }
  }

  const float s_res = (p.has_scale_res != 0u) ? scale_res[0] : 1.0f;
  #pragma unroll
  for (uint r = 0; r < 4u; ++r) {
    uint gc = n_base + r;
    if (gc >= N) break;
    const float sb = is_blockwise ? 1.0f : fp8_load_scale_b(scale_b, p, 0u, gc);
    const float b_val = (p.has_bias != 0u) ? bias[gc] : 0.0f;
    #pragma unroll
    for (uint im = 0; im < M_MAX; ++im) {
      float tot = simd_sum(acc[r][im]);
      if (tiisg == 0u && im < m_count) {
        uint gr = m_base + im;
        float val = tot;
        if (!is_blockwise) {
          val *= fp8_load_scale_a(scale_a, p, gr, 0u) * sb;
        }
        if (p.has_bias != 0u) val += b_val;
        if (p.has_scale_res != 0u) val *= s_res;
        output[ulong(gr) * p.stride_out0 + ulong(gc) * p.stride_out1] =
            convert_fp8_mm_out<OutT, OutFp8Fmt>(val);
      }
    }
  }
}

#define INSTANTIATE_FP8_MM(SUFFIX, OUTT, FP8FMT)                               \
  template [[host_name("fp8_scaled_mm_tr_" #SUFFIX)]] kernel void              \
  fp8_scaled_mm_tr_kernel<OUTT, FP8FMT>(                                       \
      device const uchar * A [[buffer(0)]],                                    \
      device const uchar * B [[buffer(1)]],                                    \
      device const float * scale_a [[buffer(2)]],                              \
      device const float * scale_b [[buffer(3)]],                              \
      device const float * bias [[buffer(4)]],                                 \
      device const float * scale_res [[buffer(5)]],                            \
      device OUTT * output [[buffer(6)]],                                      \
      constant Fp8ScaledMmParams & p [[buffer(7)]],                            \
      threadgroup uchar * smem [[threadgroup(0)]],                             \
      uint2 tgpig [[threadgroup_position_in_grid]],                            \
      uint tiitg [[thread_index_in_threadgroup]],                              \
      uint sgitg [[simdgroup_index_in_threadgroup]]);                          \
  template [[host_name("fp8_scaled_mm_blk_" #SUFFIX)]] kernel void             \
  fp8_scaled_mm_blk_kernel<OUTT, FP8FMT>(                                      \
      device const uchar * A [[buffer(0)]],                                    \
      device const uchar * B [[buffer(1)]],                                    \
      device const float * scale_a [[buffer(2)]],                              \
      device const float * scale_b [[buffer(3)]],                              \
      device const float * bias [[buffer(4)]],                                 \
      device const float * scale_res [[buffer(5)]],                            \
      device OUTT * output [[buffer(6)]],                                      \
      constant Fp8ScaledMmParams & p [[buffer(7)]],                            \
      threadgroup uchar * smem [[threadgroup(0)]],                             \
      uint2 tgpig [[threadgroup_position_in_grid]],                            \
      uint tiitg [[thread_index_in_threadgroup]],                              \
      uint sgitg [[simdgroup_index_in_threadgroup]]);                          \
  template [[host_name("fp8_scaled_gemv_nn_1_" #SUFFIX)]] kernel void          \
  fp8_scaled_gemv_nn_kernel<OUTT, FP8FMT, 1u>(                                 \
      device const uchar * A [[buffer(0)]],                                    \
      device const uchar * B [[buffer(1)]],                                    \
      device const float * scale_a [[buffer(2)]],                              \
      device const float * scale_b [[buffer(3)]],                              \
      device const float * bias [[buffer(4)]],                                 \
      device const float * scale_res [[buffer(5)]],                            \
      device OUTT * output [[buffer(6)]],                                      \
      constant Fp8ScaledMmParams & p [[buffer(7)]],                            \
      uint2 tgpig [[threadgroup_position_in_grid]],                            \
      uint tiitg [[thread_index_in_threadgroup]],                              \
      uint tiisg [[thread_index_in_simdgroup]],                                \
      uint sgitg [[simdgroup_index_in_threadgroup]]);                          \
  template [[host_name("fp8_scaled_gemv_nn_4_" #SUFFIX)]] kernel void          \
  fp8_scaled_gemv_nn_kernel<OUTT, FP8FMT, 4u>(                                 \
      device const uchar * A [[buffer(0)]],                                    \
      device const uchar * B [[buffer(1)]],                                    \
      device const float * scale_a [[buffer(2)]],                              \
      device const float * scale_b [[buffer(3)]],                              \
      device const float * bias [[buffer(4)]],                                 \
      device const float * scale_res [[buffer(5)]],                            \
      device OUTT * output [[buffer(6)]],                                      \
      constant Fp8ScaledMmParams & p [[buffer(7)]],                            \
      uint2 tgpig [[threadgroup_position_in_grid]],                            \
      uint tiitg [[thread_index_in_threadgroup]],                              \
      uint tiisg [[thread_index_in_simdgroup]],                                \
      uint sgitg [[simdgroup_index_in_threadgroup]]);                          \
  template [[host_name("fp8_scaled_gemv_nt_" #SUFFIX)]] kernel void            \
  fp8_scaled_gemv_nt_kernel<OUTT, FP8FMT>(                                     \
      device const uchar * A [[buffer(0)]],                                    \
      device const uchar * B [[buffer(1)]],                                    \
      device const float * scale_a [[buffer(2)]],                              \
      device const float * scale_b [[buffer(3)]],                              \
      device const float * bias [[buffer(4)]],                                 \
      device const float * scale_res [[buffer(5)]],                            \
      device OUTT * output [[buffer(6)]],                                      \
      constant Fp8ScaledMmParams & p [[buffer(7)]],                            \
      uint2 tgpig [[threadgroup_position_in_grid]],                            \
      uint tiitg [[thread_index_in_threadgroup]],                              \
      uint tiisg [[thread_index_in_simdgroup]],                                \
      uint sgitg [[simdgroup_index_in_threadgroup]])

#if TP_QUANT_HAS_MPP
#define INSTANTIATE_FP8_MM_MPP(SUFFIX, OUTT, FP8FMT)                           \
  template [[host_name("fp8_scaled_mm_tr_mpp_nn_" #SUFFIX)]] kernel void       \
  fp8_scaled_mm_tr_mpp_kernel<OUTT, FP8FMT, false>(                            \
      device const uchar * A [[buffer(0)]],                                    \
      device const uchar * B [[buffer(1)]],                                    \
      device const float * scale_a [[buffer(2)]],                              \
      device const float * scale_b [[buffer(3)]],                              \
      device const float * bias [[buffer(4)]],                                 \
      device const float * scale_res [[buffer(5)]],                            \
      device OUTT * output [[buffer(6)]],                                      \
      constant Fp8ScaledMmParams & p [[buffer(7)]],                            \
      threadgroup uchar * smem [[threadgroup(0)]],                             \
      uint2 tgpig [[threadgroup_position_in_grid]],                            \
      uint tiitg [[thread_index_in_threadgroup]]);                             \
  template [[host_name("fp8_scaled_mm_tr_mpp_nt_" #SUFFIX)]] kernel void       \
  fp8_scaled_mm_tr_mpp_kernel<OUTT, FP8FMT, true>(                             \
      device const uchar * A [[buffer(0)]],                                    \
      device const uchar * B [[buffer(1)]],                                    \
      device const float * scale_a [[buffer(2)]],                              \
      device const float * scale_b [[buffer(3)]],                              \
      device const float * bias [[buffer(4)]],                                 \
      device const float * scale_res [[buffer(5)]],                            \
      device OUTT * output [[buffer(6)]],                                      \
      constant Fp8ScaledMmParams & p [[buffer(7)]],                            \
      threadgroup uchar * smem [[threadgroup(0)]],                             \
      uint2 tgpig [[threadgroup_position_in_grid]],                            \
      uint tiitg [[thread_index_in_threadgroup]])

INSTANTIATE_FP8_MM_MPP(float, float, 0);
INSTANTIATE_FP8_MM_MPP(half, half, 0);
INSTANTIATE_FP8_MM_MPP(bfloat, bfloat, 0);
INSTANTIATE_FP8_MM_MPP(e4m3fn, uchar, 1);
INSTANTIATE_FP8_MM_MPP(e5m2, uchar, 2);
#endif // TP_QUANT_HAS_MPP

INSTANTIATE_FP8_MM(float, float, 0);
INSTANTIATE_FP8_MM(half, half, 0);
INSTANTIATE_FP8_MM(bfloat, bfloat, 0);
INSTANTIATE_FP8_MM(e4m3fn, uchar, 1);
INSTANTIATE_FP8_MM(e5m2, uchar, 2);

// ---------------------------------------------------------------------------
// Native Metal MXFP4 (E2M1 + E8M0) and NF4 (QLoRA 16-level codebook)
// ---------------------------------------------------------------------------

constant float kE2M1Lut[16] = {
    0.0f,  0.5f,  1.0f,  1.5f,  2.0f,  3.0f,  4.0f,  6.0f,
   -0.0f, -0.5f, -1.0f, -1.5f, -2.0f, -3.0f, -4.0f, -6.0f,
};

constant float kNf4Levels[16] = {
    -1.0f,
    -0.6961928009986877f,
    -0.5250730514526367f,
    -0.39491748809814453f,
    -0.28444138169288635f,
    -0.18477343022823334f,
    -0.09105003625154495f,
    0.0f,
    0.07958029955625534f,
    0.16093020141124725f,
    0.24611230194568634f,
    0.33791524171829224f,
    0.44070982933044434f,
    0.5626170039176941f,
    0.7229568362236023f,
    1.0f,
};

constant float kNf4Midpoints[15] = {
    -0.8480964004993439f,
    -0.6106329262256622f,
    -0.4599952697753906f,
    -0.33967943489551544f,
    -0.23460740596055984f,
    -0.13791173323988914f,
    -0.045525018125772476f,
    0.03979014977812767f,
    0.1202552504837513f,
    0.2035212516784668f,
    0.2920137718319893f,
    0.3893125355243683f,
    0.5016634166240692f,
    0.6427869200706482f,
    0.8614784181118011f,
};

inline uchar encode_e2m1_scalar(float value) {
  uchar sign = (value < 0.0f) ? 8u : 0u;
  float mag = fabs(value);
  uchar code;
  if (mag <= 0.25f) code = 0u;
  else if (mag <= 0.75f) code = 1u;
  else if (mag <= 1.25f) code = 2u;
  else if (mag <= 1.75f) code = 3u;
  else if (mag <= 2.5f) code = 4u;
  else if (mag <= 3.5f) code = 5u;
  else if (mag <= 5.0f) code = 6u;
  else code = 7u;
  return uchar(code | sign);
}

inline uchar encode_e8m0(float amax, float max_normal) {
  float ratio = max(amax / max_normal, 1.17549435e-38f);
  int biased = int(ceil(log2(ratio))) + 127;
  int clamped = biased < 1 ? 1 : (biased > 254 ? 254 : biased);
  return uchar(clamped);
}

inline float decode_e8m0(uchar e8m0) {
  return as_type<float>(uint(e8m0) << 23);
}

inline uchar encode_nf4_scalar(float norm_val) {
  int lo = 0;
  int hi = 15;
  #pragma unroll
  for (int step = 0; step < 4; ++step) {
    int mid = (lo + hi) >> 1;
    if (norm_val > kNf4Midpoints[mid]) {
      lo = mid + 1;
    } else {
      hi = mid;
    }
  }
  return uchar(lo);
}

struct Fp4PackParams {
  ulong num_blocks;
  uint block_size;
  uint pad0;
};

struct Fp4DequantParams {
  ulong num_bytes;
  ulong bytes_per_row;
  ulong blocks_per_row;
  uint half_bs;
  uint pad0;
};

struct Fp4GemvParams {
  uint M;
  uint K;
  uint N;
  uint block_size;
};

// --- MXFP4 pack / dequant / gemv ---

template <typename SrcT>
kernel void mxfp4_pack_kernel(
    constant SrcT *w [[buffer(0)]],
    device uchar *packed [[buffer(1)]],
    device uchar *e8m0_out [[buffer(2)]],
    constant Fp4PackParams &p [[buffer(3)]],
    uint tid [[thread_position_in_grid]]) {
  ulong b = ulong(tid);
  if (b >= p.num_blocks) return;
  const uint bs = p.block_size;
  constant SrcT *src = w + b * ulong(bs);
  float amax = 0.0f;
  for (uint i = 0; i < bs; ++i) {
    amax = max(amax, fabs(float(src[i])));
  }
  uchar e8 = encode_e8m0(amax, 6.0f);
  e8m0_out[b] = e8;
  float inv_scale = 1.0f / decode_e8m0(e8);
  device uchar *dst = packed + b * ulong(bs >> 1);
  for (uint i = 0; i < bs; i += 2u) {
    uchar lo = encode_e2m1_scalar(float(src[i]) * inv_scale);
    uchar hi = encode_e2m1_scalar(float(src[i + 1u]) * inv_scale);
    dst[i >> 1] = uchar((lo & 0x0Fu) | ((hi & 0x0Fu) << 4));
  }
}

template <typename OutT>
kernel void mxfp4_dequant_kernel(
    constant uchar *packed [[buffer(0)]],
    constant uchar *e8m0 [[buffer(1)]],
    device OutT *out [[buffer(2)]],
    constant Fp4DequantParams &p [[buffer(3)]],
    uint tid [[thread_position_in_grid]]) {
  ulong base = ulong(tid) * 4ul;
  if (base >= p.num_bytes) return;
  ulong end = min(base + 4ul, p.num_bytes);
  for (ulong idx = base; idx < end; ++idx) {
    float scale = decode_e8m0(e8m0[idx / ulong(p.half_bs)]);
    uchar bv = packed[idx];
    out[idx * 2ul + 0ul] = OutT(kE2M1Lut[bv & 0x0Fu] * scale);
    out[idx * 2ul + 1ul] = OutT(kE2M1Lut[bv >> 4] * scale);
  }
}

template <typename T, uint M_TILE>
kernel void mxfp4_gemv_kernel(
    constant T *x [[buffer(0)]],
    constant uchar *packed [[buffer(1)]],
    constant uchar *e8m0 [[buffer(2)]],
    device T *out [[buffer(3)]],
    constant Fp4GemvParams &p [[buffer(4)]],
    uint2 tgpig [[threadgroup_position_in_grid]],
    uint tiisg [[thread_index_in_simdgroup]],
    uint sgitg [[simdgroup_index_in_threadgroup]]) {
  const uint M = p.M;
  const uint K = p.K;
  const uint N = p.N;
  const uint bs = p.block_size;
  const uint half_K = K >> 1;
  const uint blocks_per_row = K / bs;

  const uint n_base = (tgpig.x * 4u + sgitg) * 4u;
  if (n_base >= N) return;
  const uint m_base = tgpig.y * M_TILE;
  if (m_base >= M) return;
  const uint m_count = min(M_TILE, M - m_base);

  uint nr[4];
  constant uchar *p_row[4];
  constant uchar *s_row[4];
  #pragma unroll
  for (uint r = 0; r < 4; ++r) {
    nr[r] = (n_base + r < N) ? (n_base + r) : n_base;
    p_row[r] = packed + ulong(nr[r]) * half_K;
    s_row[r] = e8m0 + ulong(nr[r]) * blocks_per_row;
  }

  float acc[4][M_TILE];
  #pragma unroll
  for (uint r = 0; r < 4; ++r) {
    #pragma unroll
    for (uint im = 0; im < M_TILE; ++im) {
      acc[r][im] = 0.0f;
    }
  }

  // Vectorized 8-code (4-byte) path: 32 lanes * 8 = 256 K-elements per step.
  if ((K & 7u) == 0u && bs >= 8u && (bs & 7u) == 0u) {
    const bool aligned4 = ((half_K & 3u) == 0u);
    for (uint k = tiisg * 8u; k < K; k += 256u) {
      const uint blk = k / bs;
      const uint k_byte = k >> 1;
      float w_lo[4][4];
      float w_hi[4][4];
      #pragma unroll
      for (uint r = 0; r < 4; ++r) {
        const float sc = decode_e8m0(s_row[r][blk]);
        uint word;
        if (aligned4) {
          word = *reinterpret_cast<constant uint *>(p_row[r] + k_byte);
        } else {
          constant uchar *bp = p_row[r] + k_byte;
          word = uint(bp[0]) | (uint(bp[1]) << 8) |
                 (uint(bp[2]) << 16) | (uint(bp[3]) << 24);
        }
        uchar b0 = uchar(word & 0xFFu);
        uchar b1 = uchar((word >> 8) & 0xFFu);
        uchar b2 = uchar((word >> 16) & 0xFFu);
        uchar b3 = uchar((word >> 24) & 0xFFu);
        w_lo[r][0] = kE2M1Lut[b0 & 0x0Fu] * sc;
        w_lo[r][1] = kE2M1Lut[b0 >> 4] * sc;
        w_lo[r][2] = kE2M1Lut[b1 & 0x0Fu] * sc;
        w_lo[r][3] = kE2M1Lut[b1 >> 4] * sc;
        w_hi[r][0] = kE2M1Lut[b2 & 0x0Fu] * sc;
        w_hi[r][1] = kE2M1Lut[b2 >> 4] * sc;
        w_hi[r][2] = kE2M1Lut[b3 & 0x0Fu] * sc;
        w_hi[r][3] = kE2M1Lut[b3 >> 4] * sc;
      }

      #pragma unroll
      for (uint im = 0; im < M_TILE; ++im) {
        if (im < m_count) {
          constant T *a_ptr = x + ulong(m_base + im) * K + k;
          float a0 = float(a_ptr[0]), a1 = float(a_ptr[1]);
          float a2 = float(a_ptr[2]), a3 = float(a_ptr[3]);
          float a4 = float(a_ptr[4]), a5 = float(a_ptr[5]);
          float a6 = float(a_ptr[6]), a7 = float(a_ptr[7]);
          #pragma unroll
          for (uint r = 0; r < 4; ++r) {
            float s = acc[r][im];
            s = fma(a0, w_lo[r][0], s);
            s = fma(a1, w_lo[r][1], s);
            s = fma(a2, w_lo[r][2], s);
            s = fma(a3, w_lo[r][3], s);
            s = fma(a4, w_hi[r][0], s);
            s = fma(a5, w_hi[r][1], s);
            s = fma(a6, w_hi[r][2], s);
            s = fma(a7, w_hi[r][3], s);
            acc[r][im] = s;
          }
        }
      }
    }
  } else {
    for (uint k = tiisg * 2u; k < K; k += 64u) {
      const uint blk = k / bs;
      const uint k_byte = k >> 1;
      float w0[4], w1[4];
      #pragma unroll
      for (uint r = 0; r < 4; ++r) {
        float sc = decode_e8m0(s_row[r][blk]);
        uchar bv = p_row[r][k_byte];
        w0[r] = kE2M1Lut[bv & 0x0Fu] * sc;
        w1[r] = kE2M1Lut[bv >> 4] * sc;
      }
      #pragma unroll
      for (uint im = 0; im < M_TILE; ++im) {
        if (im < m_count) {
          constant T *a_ptr = x + ulong(m_base + im) * K + k;
          float av0 = float(a_ptr[0]);
          float av1 = float(a_ptr[1]);
          #pragma unroll
          for (uint r = 0; r < 4; ++r) {
            acc[r][im] = fma(av0, w0[r], fma(av1, w1[r], acc[r][im]));
          }
        }
      }
    }
  }

  #pragma unroll
  for (uint r = 0; r < 4; ++r) {
    uint gn = n_base + r;
    if (gn >= N) break;
    #pragma unroll
    for (uint im = 0; im < M_TILE; ++im) {
      float tot = simd_sum(acc[r][im]);
      if (tiisg == 0 && im < m_count) {
        out[ulong(m_base + im) * N + gn] = T(tot);
      }
    }
  }
}

#define INSTANTIATE_MXFP4_PACK(DTYPE)                                          \
  template [[host_name("mxfp4_pack_" #DTYPE)]] kernel void                     \
  mxfp4_pack_kernel<DTYPE>(                                                    \
      constant DTYPE * w [[buffer(0)]],                                        \
      device uchar * packed [[buffer(1)]],                                     \
      device uchar * e8m0_out [[buffer(2)]],                                   \
      constant Fp4PackParams & p [[buffer(3)]],                                \
      uint tid [[thread_position_in_grid]])

#define INSTANTIATE_MXFP4_DEQUANT(DTYPE)                                       \
  template [[host_name("mxfp4_dequant_" #DTYPE)]] kernel void                  \
  mxfp4_dequant_kernel<DTYPE>(                                                 \
      constant uchar * packed [[buffer(0)]],                                   \
      constant uchar * e8m0 [[buffer(1)]],                                     \
      device DTYPE * out [[buffer(2)]],                                        \
      constant Fp4DequantParams & p [[buffer(3)]],                             \
      uint tid [[thread_position_in_grid]])

#define INSTANTIATE_MXFP4_GEMV(DTYPE, MT)                                      \
  template [[host_name("mxfp4_gemv_" #MT "_" #DTYPE)]] kernel void             \
  mxfp4_gemv_kernel<DTYPE, MT>(                                                \
      constant DTYPE * x [[buffer(0)]],                                        \
      constant uchar * packed [[buffer(1)]],                                   \
      constant uchar * e8m0 [[buffer(2)]],                                     \
      device DTYPE * out [[buffer(3)]],                                        \
      constant Fp4GemvParams & p [[buffer(4)]],                                \
      uint2 tgpig [[threadgroup_position_in_grid]],                            \
      uint tiisg [[thread_index_in_simdgroup]],                                \
      uint sgitg [[simdgroup_index_in_threadgroup]])

INSTANTIATE_MXFP4_PACK(float);
INSTANTIATE_MXFP4_PACK(half);
INSTANTIATE_MXFP4_PACK(bfloat);
INSTANTIATE_MXFP4_DEQUANT(float);
INSTANTIATE_MXFP4_DEQUANT(half);
INSTANTIATE_MXFP4_DEQUANT(bfloat);
INSTANTIATE_MXFP4_GEMV(float, 1);
INSTANTIATE_MXFP4_GEMV(float, 4);
INSTANTIATE_MXFP4_GEMV(float, 8);
INSTANTIATE_MXFP4_GEMV(half, 1);
INSTANTIATE_MXFP4_GEMV(half, 4);
INSTANTIATE_MXFP4_GEMV(half, 8);
INSTANTIATE_MXFP4_GEMV(bfloat, 1);
INSTANTIATE_MXFP4_GEMV(bfloat, 4);
INSTANTIATE_MXFP4_GEMV(bfloat, 8);

// --- NF4 pack / double-quant / dequant / gemv ---

template <typename SrcT>
kernel void nf4_pack_pass1_kernel(
    constant SrcT *w [[buffer(0)]],
    device uchar *packed [[buffer(1)]],
    device float *absmax_out [[buffer(2)]],
    constant Fp4PackParams &p [[buffer(3)]],
    uint tid [[thread_position_in_grid]]) {
  ulong b = ulong(tid);
  if (b >= p.num_blocks) return;
  const uint bs = p.block_size;
  constant SrcT *src = w + b * ulong(bs);
  float amax = 0.0f;
  for (uint i = 0; i < bs; ++i) {
    amax = max(amax, fabs(float(src[i])));
  }
  float sc = max(amax, 1e-12f);
  absmax_out[b] = sc;
  float inv_sc = 1.0f / sc;
  device uchar *dst = packed + b * ulong(bs >> 1);
  for (uint i = 0; i < bs; i += 2u) {
    float v0 = clamp(float(src[i]) * inv_sc, -1.0f, 1.0f);
    float v1 = clamp(float(src[i + 1u]) * inv_sc, -1.0f, 1.0f);
    uchar lo = encode_nf4_scalar(v0);
    uchar hi = encode_nf4_scalar(v1);
    dst[i >> 1] = uchar((lo & 0x0Fu) | ((hi & 0x0Fu) << 4));
  }
}

// 1 threadgroup (128 threads = 4 simdgroups) per output row.
kernel void nf4_double_quant_row_kernel(
    constant float *absmax [[buffer(0)]],
    device uchar *s1_u8 [[buffer(1)]],
    device float *s2_out [[buffer(2)]],
    constant uint2 &dims [[buffer(3)]], // {N, blocks_per_row}
    uint tgid [[threadgroup_position_in_grid]],
    uint tiitg [[thread_index_in_threadgroup]],
    uint tiisg [[thread_index_in_simdgroup]],
    uint sgitg [[simdgroup_index_in_threadgroup]]) {
  const uint row = tgid;
  const uint N = dims.x;
  const uint bpr = dims.y;
  if (row >= N) return;

  constant float *rptr = absmax + ulong(row) * bpr;
  float local_max = 0.0f;
  for (uint c = tiitg; c < bpr; c += 128u) {
    local_max = max(local_max, rptr[c]);
  }
  local_max = simd_max(local_max);

  threadgroup float sg_max[4];
  if (tiisg == 0u) sg_max[sgitg] = local_max;
  threadgroup_barrier(mem_flags::mem_threadgroup);

  if (tiitg == 0u) {
    float m = max(max(sg_max[0], sg_max[1]), max(sg_max[2], sg_max[3]));
    sg_max[0] = max(m / 255.0f, 1e-12f);
    s2_out[row] = sg_max[0];
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);

  const float inv_s2 = 1.0f / sg_max[0];
  device uchar *dptr = s1_u8 + ulong(row) * bpr;
  for (uint c = tiitg; c < bpr; c += 128u) {
    float q = rint(clamp(rptr[c] * inv_s2, 1.0f, 255.0f));
    dptr[c] = uchar(int(q));
  }
}

template <typename OutT, bool kDoubleQuant>
kernel void nf4_dequant_kernel(
    constant uchar *packed [[buffer(0)]],
    constant uchar *scale_raw [[buffer(1)]],
    constant float *s2_ptr [[buffer(2)]],
    device OutT *out [[buffer(3)]],
    constant Fp4DequantParams &p [[buffer(4)]],
    uint tid [[thread_position_in_grid]]) {
  ulong base = ulong(tid) * 4ul;
  if (base >= p.num_bytes) return;
  ulong end = min(base + 4ul, p.num_bytes);
  for (ulong idx = base; idx < end; ++idx) {
    ulong row = idx / p.bytes_per_row;
    ulong col_byte = idx - row * p.bytes_per_row;
    ulong blk = col_byte / ulong(p.half_bs);
    ulong sidx = row * p.blocks_per_row + blk;
    float sc;
    if (kDoubleQuant) {
      sc = float(scale_raw[sidx]) * s2_ptr[row];
    } else {
      sc = reinterpret_cast<constant float *>(scale_raw)[sidx];
    }
    uchar bv = packed[idx];
    out[idx * 2ul + 0ul] = OutT(kNf4Levels[bv & 0x0Fu] * sc);
    out[idx * 2ul + 1ul] = OutT(kNf4Levels[bv >> 4] * sc);
  }
}

template <typename T, bool kDoubleQuant, uint M_TILE>
kernel void nf4_gemv_kernel(
    constant T *x [[buffer(0)]],
    constant uchar *packed [[buffer(1)]],
    constant uchar *scale_raw [[buffer(2)]],
    constant float *s2_ptr [[buffer(3)]],
    device T *out [[buffer(4)]],
    constant Fp4GemvParams &p [[buffer(5)]],
    uint2 tgpig [[threadgroup_position_in_grid]],
    uint tiisg [[thread_index_in_simdgroup]],
    uint sgitg [[simdgroup_index_in_threadgroup]]) {
  const uint M = p.M;
  const uint K = p.K;
  const uint N = p.N;
  const uint bs = p.block_size;
  const uint half_K = K >> 1;
  const uint blocks_per_row = K / bs;

  const uint n_base = (tgpig.x * 4u + sgitg) * 4u;
  if (n_base >= N) return;
  const uint m_base = tgpig.y * M_TILE;
  if (m_base >= M) return;
  const uint m_count = min(M_TILE, M - m_base);

  uint nr[4];
  constant uchar *p_row[4];
  float s2_vals[4];
  #pragma unroll
  for (uint r = 0; r < 4; ++r) {
    nr[r] = (n_base + r < N) ? (n_base + r) : n_base;
    p_row[r] = packed + ulong(nr[r]) * half_K;
    s2_vals[r] = kDoubleQuant ? s2_ptr[nr[r]] : 1.0f;
  }

  float acc[4][M_TILE];
  #pragma unroll
  for (uint r = 0; r < 4; ++r) {
    #pragma unroll
    for (uint im = 0; im < M_TILE; ++im) {
      acc[r][im] = 0.0f;
    }
  }

  if ((K & 7u) == 0u && bs >= 8u && (bs & 7u) == 0u) {
    const bool aligned4 = ((half_K & 3u) == 0u);
    for (uint k = tiisg * 8u; k < K; k += 256u) {
      const uint blk = k / bs;
      const uint k_byte = k >> 1;
      float w_lo[4][4];
      float w_hi[4][4];
      #pragma unroll
      for (uint r = 0; r < 4; ++r) {
        const ulong sidx = ulong(nr[r]) * blocks_per_row + blk;
        const float sc = kDoubleQuant
            ? (float(scale_raw[sidx]) * s2_vals[r])
            : reinterpret_cast<constant float *>(scale_raw)[sidx];
        uint word;
        if (aligned4) {
          word = *reinterpret_cast<constant uint *>(p_row[r] + k_byte);
        } else {
          constant uchar *bp = p_row[r] + k_byte;
          word = uint(bp[0]) | (uint(bp[1]) << 8) |
                 (uint(bp[2]) << 16) | (uint(bp[3]) << 24);
        }
        uchar b0 = uchar(word & 0xFFu);
        uchar b1 = uchar((word >> 8) & 0xFFu);
        uchar b2 = uchar((word >> 16) & 0xFFu);
        uchar b3 = uchar((word >> 24) & 0xFFu);
        w_lo[r][0] = kNf4Levels[b0 & 0x0Fu] * sc;
        w_lo[r][1] = kNf4Levels[b0 >> 4] * sc;
        w_lo[r][2] = kNf4Levels[b1 & 0x0Fu] * sc;
        w_lo[r][3] = kNf4Levels[b1 >> 4] * sc;
        w_hi[r][0] = kNf4Levels[b2 & 0x0Fu] * sc;
        w_hi[r][1] = kNf4Levels[b2 >> 4] * sc;
        w_hi[r][2] = kNf4Levels[b3 & 0x0Fu] * sc;
        w_hi[r][3] = kNf4Levels[b3 >> 4] * sc;
      }

      #pragma unroll
      for (uint im = 0; im < M_TILE; ++im) {
        if (im < m_count) {
          constant T *a_ptr = x + ulong(m_base + im) * K + k;
          float a0 = float(a_ptr[0]), a1 = float(a_ptr[1]);
          float a2 = float(a_ptr[2]), a3 = float(a_ptr[3]);
          float a4 = float(a_ptr[4]), a5 = float(a_ptr[5]);
          float a6 = float(a_ptr[6]), a7 = float(a_ptr[7]);
          #pragma unroll
          for (uint r = 0; r < 4; ++r) {
            float s = acc[r][im];
            s = fma(a0, w_lo[r][0], s);
            s = fma(a1, w_lo[r][1], s);
            s = fma(a2, w_lo[r][2], s);
            s = fma(a3, w_lo[r][3], s);
            s = fma(a4, w_hi[r][0], s);
            s = fma(a5, w_hi[r][1], s);
            s = fma(a6, w_hi[r][2], s);
            s = fma(a7, w_hi[r][3], s);
            acc[r][im] = s;
          }
        }
      }
    }
  } else {
    for (uint k = tiisg * 2u; k < K; k += 64u) {
      const uint blk = k / bs;
      const uint k_byte = k >> 1;
      float w0[4], w1[4];
      #pragma unroll
      for (uint r = 0; r < 4; ++r) {
        const ulong sidx = ulong(nr[r]) * blocks_per_row + blk;
        const float sc = kDoubleQuant
            ? (float(scale_raw[sidx]) * s2_vals[r])
            : reinterpret_cast<constant float *>(scale_raw)[sidx];
        uchar bv = p_row[r][k_byte];
        w0[r] = kNf4Levels[bv & 0x0Fu] * sc;
        w1[r] = kNf4Levels[bv >> 4] * sc;
      }
      #pragma unroll
      for (uint im = 0; im < M_TILE; ++im) {
        if (im < m_count) {
          constant T *a_ptr = x + ulong(m_base + im) * K + k;
          float av0 = float(a_ptr[0]);
          float av1 = float(a_ptr[1]);
          #pragma unroll
          for (uint r = 0; r < 4; ++r) {
            acc[r][im] = fma(av0, w0[r], fma(av1, w1[r], acc[r][im]));
          }
        }
      }
    }
  }

  #pragma unroll
  for (uint r = 0; r < 4; ++r) {
    uint gn = n_base + r;
    if (gn >= N) break;
    #pragma unroll
    for (uint im = 0; im < M_TILE; ++im) {
      float tot = simd_sum(acc[r][im]);
      if (tiisg == 0 && im < m_count) {
        out[ulong(m_base + im) * N + gn] = T(tot);
      }
    }
  }
}

#define INSTANTIATE_NF4_PACK(DTYPE)                                            \
  template [[host_name("nf4_pack_pass1_" #DTYPE)]] kernel void                 \
  nf4_pack_pass1_kernel<DTYPE>(                                                \
      constant DTYPE * w [[buffer(0)]],                                        \
      device uchar * packed [[buffer(1)]],                                     \
      device float * absmax_out [[buffer(2)]],                                 \
      constant Fp4PackParams & p [[buffer(3)]],                                \
      uint tid [[thread_position_in_grid]])

#define INSTANTIATE_NF4_DEQUANT(DQNAME, DQBOOL, DTYPE)                         \
  template [[host_name("nf4_dequant_" #DQNAME "_" #DTYPE)]] kernel void        \
  nf4_dequant_kernel<DTYPE, DQBOOL>(                                           \
      constant uchar * packed [[buffer(0)]],                                   \
      constant uchar * scale_raw [[buffer(1)]],                                \
      constant float * s2_ptr [[buffer(2)]],                                   \
      device DTYPE * out [[buffer(3)]],                                        \
      constant Fp4DequantParams & p [[buffer(4)]],                             \
      uint tid [[thread_position_in_grid]])

#define INSTANTIATE_NF4_GEMV(DQNAME, DQBOOL, DTYPE, MT)                        \
  template [[host_name("nf4_gemv_" #DQNAME "_" #MT "_" #DTYPE)]] kernel void   \
  nf4_gemv_kernel<DTYPE, DQBOOL, MT>(                                          \
      constant DTYPE * x [[buffer(0)]],                                        \
      constant uchar * packed [[buffer(1)]],                                   \
      constant uchar * scale_raw [[buffer(2)]],                                \
      constant float * s2_ptr [[buffer(3)]],                                   \
      device DTYPE * out [[buffer(4)]],                                        \
      constant Fp4GemvParams & p [[buffer(5)]],                                \
      uint2 tgpig [[threadgroup_position_in_grid]],                            \
      uint tiisg [[thread_index_in_simdgroup]],                                \
      uint sgitg [[simdgroup_index_in_threadgroup]])

INSTANTIATE_NF4_PACK(float);
INSTANTIATE_NF4_PACK(half);
INSTANTIATE_NF4_PACK(bfloat);

struct Nf4MegaDequantParams {
  ulong num_bytes;
  ulong bytes_per_row;
  ulong blocks_per_row;
  ulong scaler_blocks_per_row;
  uint half_bs;
  uint scaler_block_size;
  uint flags; // bit0: double_quant, bit1: scale_is_float32, bit2: high_nibble_first, bit3: custom_codebook
  uint pad0;
};

// Single-pass NF4 dequantization supporting double-quantized int8 scalers
// (quantized_scalers / quantization_factor + scaler_mean, clamped >= 1e-8),
// single-quant scalers, configurable nibble ordering, and optional codebook.
template <typename OutT>
kernel void nf4_dequant_mega_kernel(
    device const uchar *packed [[buffer(0)]],
    device const uchar *scale_raw [[buffer(1)]],
    device const float *qfactor [[buffer(2)]],
    device const float *scaler_mean [[buffer(3)]],
    device const float *custom_cb [[buffer(4)]],
    device OutT *out [[buffer(5)]],
    constant Nf4MegaDequantParams &p [[buffer(6)]],
    uint tid [[thread_position_in_grid]]) {
  ulong base = ulong(tid) * 4ul;
  if (base >= p.num_bytes) return;
  ulong end = min(base + 4ul, p.num_bytes);
  const bool is_dq = ((p.flags & 1u) != 0u);
  const bool sc_f32 = ((p.flags & 2u) != 0u);
  const bool hi_first = ((p.flags & 4u) != 0u);
  const bool use_cb = ((p.flags & 8u) != 0u);
  const float mean_val = is_dq ? scaler_mean[0] : 0.0f;
  for (ulong idx = base; idx < end; ++idx) {
    ulong row = idx / p.bytes_per_row;
    ulong col_byte = idx - row * p.bytes_per_row;
    ulong blk = col_byte / ulong(p.half_bs);
    ulong sidx = row * p.blocks_per_row + blk;
    float sc;
    if (is_dq) {
      ulong sb = blk / ulong(p.scaler_block_size);
      ulong fidx = row * p.scaler_blocks_per_row + sb;
      float q_sc = float(reinterpret_cast<device const char *>(scale_raw)[sidx]);
      sc = max(q_sc / qfactor[fidx] + mean_val, 1.0e-8f);
    } else {
      float raw_s = sc_f32
          ? reinterpret_cast<device const float *>(scale_raw)[sidx]
          : float(reinterpret_cast<device const char *>(scale_raw)[sidx]);
      sc = max(raw_s, 1.0e-8f);
    }
    uchar bv = packed[idx];
    uchar c0 = hi_first ? (bv >> 4) : (bv & 0x0Fu);
    uchar c1 = hi_first ? (bv & 0x0Fu) : (bv >> 4);
    float v0 = use_cb ? custom_cb[c0] : kNf4Levels[c0];
    float v1 = use_cb ? custom_cb[c1] : kNf4Levels[c1];
    out[idx * 2ul + 0ul] = OutT(v0 * sc);
    out[idx * 2ul + 1ul] = OutT(v1 * sc);
  }
}

#define INSTANTIATE_NF4_DEQUANT_MEGA(DTYPE)                                    \
  template [[host_name("nf4_dequant_mega_" #DTYPE)]] kernel void               \
  nf4_dequant_mega_kernel<DTYPE>(                                              \
      device const uchar * packed [[buffer(0)]],                               \
      device const uchar * scale_raw [[buffer(1)]],                            \
      device const float * qfactor [[buffer(2)]],                              \
      device const float * scaler_mean [[buffer(3)]],                          \
      device const float * custom_cb [[buffer(4)]],                            \
      device DTYPE * out [[buffer(5)]],                                        \
      constant Nf4MegaDequantParams & p [[buffer(6)]],                         \
      uint tid [[thread_position_in_grid]])

INSTANTIATE_NF4_DEQUANT_MEGA(float);
INSTANTIATE_NF4_DEQUANT_MEGA(half);
INSTANTIATE_NF4_DEQUANT_MEGA(bfloat);

INSTANTIATE_NF4_DEQUANT(sq, false, float);
INSTANTIATE_NF4_DEQUANT(sq, false, half);
INSTANTIATE_NF4_DEQUANT(sq, false, bfloat);
INSTANTIATE_NF4_DEQUANT(dq, true, float);
INSTANTIATE_NF4_DEQUANT(dq, true, half);
INSTANTIATE_NF4_DEQUANT(dq, true, bfloat);

INSTANTIATE_NF4_GEMV(sq, false, float, 1);
INSTANTIATE_NF4_GEMV(sq, false, float, 4);
INSTANTIATE_NF4_GEMV(sq, false, float, 8);
INSTANTIATE_NF4_GEMV(sq, false, half, 1);
INSTANTIATE_NF4_GEMV(sq, false, half, 4);
INSTANTIATE_NF4_GEMV(sq, false, half, 8);
INSTANTIATE_NF4_GEMV(sq, false, bfloat, 1);
INSTANTIATE_NF4_GEMV(sq, false, bfloat, 4);
INSTANTIATE_NF4_GEMV(sq, false, bfloat, 8);
INSTANTIATE_NF4_GEMV(dq, true, float, 1);
INSTANTIATE_NF4_GEMV(dq, true, float, 4);
INSTANTIATE_NF4_GEMV(dq, true, float, 8);
INSTANTIATE_NF4_GEMV(dq, true, half, 1);
INSTANTIATE_NF4_GEMV(dq, true, half, 4);
INSTANTIATE_NF4_GEMV(dq, true, half, 8);
INSTANTIATE_NF4_GEMV(dq, true, bfloat, 1);
INSTANTIATE_NF4_GEMV(dq, true, bfloat, 4);
INSTANTIATE_NF4_GEMV(dq, true, bfloat, 8);

// ------------------------------ int8 MM For M >= 12 ------------------------------------
template<typename T>
float2 get_scale_zero_q8(constant T * scalesAndZeros, uint2 index) {
    T scale = scalesAndZeros[index[0]];
    return float2(scale, 0.0);
}

#define BLOCK_SIZE_M 32
#define BLOCK_SIZE_N 64
#define BLOCK_SIZE_K 32
#define THREAD_MAT_M 2
#define THREAD_MAT_N 4
#define THREAD_PER_ROW_A 4
#define THREAD_PER_ROW_B 2
#define SG_MAT_SIZE 64
#define SG_MAT_ROW 8

template<typename T, typename W, float2 (*get_scale_zero_func)(constant T *, uint2)>
kernel void kernel_mul_mm(
    constant T                 * A              [[buffer(0)]],
    constant char              * B              [[buffer(1)]],
    constant T                 * scalesAndZeros [[buffer(2)]],
    device T                   * outputData     [[buffer(3)]],
    constant uint3             & sizes          [[buffer(4)]],
    threadgroup char           * shared_memory  [[threadgroup(0)]],
    uint3                        tgpig          [[threadgroup_position_in_grid]],
    uint                         tiitg          [[thread_index_in_threadgroup]],
    uint                         sgitg          [[simdgroup_index_in_threadgroup]]) {

    using T4 = typename BlockType<T>::type4;
    using Tsimd8x8 = typename BlockType<T>::simdgroup_type8x8;
    uint32_t M = sizes.x;
    uint32_t K = sizes.y;
    uint32_t N = sizes.z;
    uint32_t nbytes_B = sizeof(W);
    uint32_t nbytes_B_row = nbytes_B * K;
    uint32_t nbytes_A = sizeof(T);
    uint32_t nbytes_A_row = nbytes_A * K;

    threadgroup T    * shared_memory_A = (threadgroup T    *)(shared_memory);
    threadgroup half * shared_memory_B = (threadgroup half *)(shared_memory + 8192);

    const uint threadgroup_M = tgpig.x;
    const uint threadgroup_N = tgpig.y;

    short n_rows_A = min(uint32_t(M - threadgroup_M * BLOCK_SIZE_M), uint32_t(BLOCK_SIZE_M));
    short n_rows_B = min(uint32_t(N - threadgroup_N * BLOCK_SIZE_N), uint32_t(BLOCK_SIZE_N));

    short thread_row_A = min(((short)tiitg/THREAD_PER_ROW_A), n_rows_A - 1);
    short thread_row_B = min(((short)tiitg/THREAD_PER_ROW_B), n_rows_B - 1);

    Tsimd8x8 simdgroup_A[2];
    simdgroup_half8x8 simdgroup_B[4];
    simdgroup_float8x8 simdgroup_C[8];
    for (short i = 0; i < 8; i++){
        simdgroup_C[i] = make_filled_simdgroup_matrix<float, 8>(0.f);
    }

    constant T * a_ptr = (constant T *)((constant char *)A
        + nbytes_A_row * (threadgroup_M * BLOCK_SIZE_M + thread_row_A)
        + nbytes_A * (BLOCK_SIZE_K / THREAD_PER_ROW_A * (tiitg % THREAD_PER_ROW_A)));

    constant W * b_ptr = (constant W *)(B
        + nbytes_B_row * (threadgroup_N * BLOCK_SIZE_N + thread_row_B)
        + nbytes_B * (BLOCK_SIZE_K / THREAD_PER_ROW_B * (tiitg % THREAD_PER_ROW_B)));

    for (uint32_t loop_k = 0; loop_k < K; loop_k += BLOCK_SIZE_K) {
        threadgroup_barrier(mem_flags::mem_threadgroup);

        #pragma unroll(16)
        for (short i = 0; i < 16; i++) {
            half weight = *(b_ptr + i);
            short sg_mat_grid_row_index = (tiitg % THREAD_PER_ROW_B) * THREAD_PER_ROW_B + i / 8;
            short sg_mat_grid_col_index = tiitg / THREAD_PER_ROW_B / 8;
            short row_offset = i % 8;
            short col_offset = (tiitg / THREAD_PER_ROW_B) % 8;
            short sb_offset = (sg_mat_grid_row_index * 8 + sg_mat_grid_col_index) * 64 + (row_offset * 8 + col_offset);
            *(shared_memory_B + sb_offset) = weight;
        }

        #pragma unroll(2)
        for (short i = 0; i < 2; i++) {
            *((threadgroup T4 *)(shared_memory_A + (tiitg % THREAD_PER_ROW_A) * 8 * 32 + 8 * (tiitg / THREAD_PER_ROW_A)) + i) = *((constant T4 *)a_ptr + i);
        }

        a_ptr += BLOCK_SIZE_K;
        b_ptr += BLOCK_SIZE_K;

        threadgroup_barrier(mem_flags::mem_threadgroup);

        threadgroup T    * simdgroup_A_ptr = (shared_memory_A + THREAD_MAT_M * SG_MAT_SIZE * (sgitg / 2));
        threadgroup half * simdgroup_B_ptr = (shared_memory_B + THREAD_MAT_N * SG_MAT_SIZE * (sgitg % 2));

        #pragma unroll(4)
        for (short ik = 0; ik < BLOCK_SIZE_K / 8; ik++) {
            #pragma unroll(4)
            for (short i = 0; i < 4; i++) {
                simdgroup_load(simdgroup_B[i], simdgroup_B_ptr + SG_MAT_SIZE * i);
            }
            simdgroup_barrier(mem_flags::mem_none);
            #pragma unroll(2)
            for (short i = 0; i < 2; i++) {
                simdgroup_load(simdgroup_A[i], simdgroup_A_ptr + SG_MAT_SIZE * i);
            }

            simdgroup_A_ptr += BLOCK_SIZE_M / SG_MAT_ROW * SG_MAT_SIZE;
            simdgroup_B_ptr += BLOCK_SIZE_N / SG_MAT_ROW * SG_MAT_SIZE;

            #pragma unroll(8)
            for (short i = 0; i < 8; i++){
                simdgroup_multiply_accumulate(simdgroup_C[i], simdgroup_A[i/4], simdgroup_B[i%4], simdgroup_C[i]);
            }
        }
    }

    threadgroup float * temp_str = ((threadgroup float *)shared_memory) \
                                  + 32 * (sgitg&1) + (16 * (sgitg>>1)) * BLOCK_SIZE_N;
    for (int i = 0; i < 8; i++) {
        int block_start = 4 * 8 * (sgitg & 1) + (i % 4) * 8;
        threadgroup float * temp_scale = (threadgroup float *)shared_memory_B + block_start;
        threadgroup float * scale_iter = temp_scale;
        for (int j = 0; j < 8; j++) {
            *((threadgroup float2x4 *)scale_iter) = float2x4(0.f);
            int scale_index = threadgroup_N * BLOCK_SIZE_N + block_start + j;
            float2 scale_zero = get_scale_zero_func(scalesAndZeros, uint2(scale_index, 0));
            *(scale_iter + j) = scale_zero[0];
            scale_iter += BLOCK_SIZE_N;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        simdgroup_float8x8 simd_scale;
        simdgroup_load(simd_scale, temp_scale, BLOCK_SIZE_N);
        simdgroup_multiply(simdgroup_C[i], simdgroup_C[i], simd_scale);
        simdgroup_store(simdgroup_C[i], temp_str + 8 * (i%4) + 8 * BLOCK_SIZE_N * (i/4), BLOCK_SIZE_N);
    }

    device T * C = outputData + (BLOCK_SIZE_N * threadgroup_N) + (BLOCK_SIZE_M * threadgroup_M) * N;
    if (sgitg == 0) {
        for (int i = 0; i < n_rows_B; i++) {
            for (int j = tiitg; j < n_rows_A; j += BLOCK_SIZE_M) {
                float temp = *(temp_str + i + j * BLOCK_SIZE_N);
                *(C + i + j * N) = (device T)(temp);
            }
        }
    }
}

#define INSTANTIATE_MM(DTYPE, WDTYPE, DEQUANT_FUNC)                      \
template                                                                 \
[[host_name("large_m_int8pack_mm_" #DTYPE)]]                             \
kernel void kernel_mul_mm<DTYPE, WDTYPE, DEQUANT_FUNC>(                  \
    constant DTYPE             * A              [[buffer(0)]],           \
    constant char              * B              [[buffer(1)]],           \
    constant DTYPE             * scalesAndZeros [[buffer(2)]],           \
    device   DTYPE             * outputData     [[buffer(3)]],           \
    constant uint3             & sizes          [[buffer(4)]],           \
    threadgroup char           * shared_memory  [[threadgroup(0)]],      \
    uint3                        tgpig          [[threadgroup_position_in_grid]], \
    uint                         tiitg          [[thread_index_in_threadgroup]],  \
    uint                         sgitg          [[simdgroup_index_in_threadgroup]])


INSTANTIATE_MM(float, char, get_scale_zero_q8);
INSTANTIATE_MM(half, char, get_scale_zero_q8);
INSTANTIATE_MM(bfloat, char, get_scale_zero_q8);

// ------------------------------ int8 MM For M < 12 ------------------------------------
#define NB_Q8_0 8
#define N_DST 4
#define N_SIMDGROUP 2
#define N_SIMDWIDTH 32

template<typename T>
kernel void kernel_mul_mv(
    constant T                 * A              [[buffer(0)]],
    constant char              * B              [[buffer(1)]],
    constant T                 * scalesAndZeros [[buffer(2)]],
    device T                   * outputData     [[buffer(3)]],
    constant uint3             & sizes          [[buffer(4)]],
    threadgroup char           * shared_memory  [[threadgroup(0)]],
    uint3                        tgpig          [[threadgroup_position_in_grid]],
    uint                         tiisg          [[thread_index_in_simdgroup]],
    uint                         sgitg          [[simdgroup_index_in_threadgroup]]) {

    const int nr  = N_DST;
    const int nsg = N_SIMDGROUP;
    const int nw  = N_SIMDWIDTH;

    uint32_t K = sizes.y;
    uint32_t N = sizes.z;

    const int nb = K/N_SIMDWIDTH;
    const int threadgroup_N = tgpig.x;
    const int threadgroup_M = tgpig.y;
    const int first_row = (threadgroup_N * nsg + sgitg) * nr;

    const uint offset0 = first_row * K;

    constant char * x = (constant char *) B + offset0;
    constant T    * y = (constant T    *) A + threadgroup_M*K;

    threadgroup T * shared_scale = (threadgroup T *)(shared_memory);
    if (tiisg < 4) {
        *(shared_scale + (sgitg % 2) * 4 + tiisg) = *(scalesAndZeros + (threadgroup_N * NB_Q8_0) + (sgitg % 2) * 4 + tiisg);
    }

    float2x4 yl;
    float4x4 xl[2];
    float4 sumf = 0;

    const int ix = tiisg/4;
    const int il = tiisg%4;

    constant T * yb = y + ix * N_SIMDWIDTH + NB_Q8_0*il;

    for (short ib = ix; ib < nb; ib += nw/4) {
        for (short i = 0; i < 2; i++) {
            short offset = i * 4;
            yl[i] = {*(yb + offset), *(yb + offset + 1), *(yb + offset + 2), *(yb + offset + 3)};
        }

        for (short row = 0; row < nr; row++) {
            constant int8_t * qs = (constant int8_t *)(x + row * K + ib * N_SIMDWIDTH + il * NB_Q8_0);
            for (short batch = 0; batch < 2; batch++) {
                short offset = batch * 4;
                xl[batch][row] = {(float)qs[offset], (float)qs[offset+1], (float)qs[offset+2], (float)qs[offset+3]};
            }
        }
        sumf += yl[0] * xl[0];
        sumf += yl[1] * xl[1];
        yb += NB_Q8_0 * nw;
    }

    for (unsigned row = 0; row < nr; ++row) {
        const float tot = simd_sum(sumf[row]);
        float scale = *(shared_scale + (sgitg % 2) * 4 + row);
        if (tiisg == 0 && first_row + row < N) {
            outputData[threadgroup_M*N + first_row + row] = (device T)(tot * scale);
        }
    }
}

#define INSTANTIATE_MV(DTYPE)                                                   \
template                                                                        \
[[host_name("int8pack_mv_" #DTYPE)]]                                            \
kernel void kernel_mul_mv<DTYPE>(                                               \
    constant DTYPE             * A              [[buffer(0)]],                  \
    constant char              * B              [[buffer(1)]],                  \
    constant DTYPE             * scalesAndZeros [[buffer(2)]],                  \
    device   DTYPE             * outputData     [[buffer(3)]],                  \
    constant uint3             & sizes          [[buffer(4)]],                  \
    threadgroup char           * shared_memory  [[threadgroup(0)]],             \
    uint3                        tgpig          [[threadgroup_position_in_grid]],   \
    uint                         tiisg          [[thread_index_in_simdgroup]],      \
    uint                         sgitg          [[simdgroup_index_in_threadgroup]])

INSTANTIATE_MV(float);
INSTANTIATE_MV(half);
INSTANTIATE_MV(bfloat);

// ===========================================================================
// Extended Quantization & Low-Bit Kernels (Metal 3.2+ & 4.0)
// ===========================================================================

inline uchar encode_fp8_e4m3fnuz(float x) {
  uint fbits = as_type<uint>(x);
  uint sign = (fbits >> 31) & 1u;
  uint abs_bits = fbits & 0x7FFFFFFFu;
  if (abs_bits > 0x7F800000u) {
    return uchar(0x80u); // NaN
  }
  float ax = fabs(x);
  if (ax >= 240.0f) {
    return uchar((sign << 7) | 0x7Fu); // saturate to max finite 240.0
  }
  if (ax < (1.0f / 2048.0f)) {
    return uchar(0x00u); // no negative zero
  }
  if (ax < (1.0f / 128.0f)) {
    uint m = uint(rint(ax * 1024.0f));
    if (m == 0u) return uchar(0x00u);
    if (m >= 8u) return uchar((sign << 7) | (1u << 3));
    return uchar((sign << 7) | m);
  }
  int exp_unbiased = int((abs_bits >> 23) & 0xFFu) - 127;
  uint mant23 = abs_bits & 0x7FFFFFu;
  uint round_bias = 0x7FFFFu + ((mant23 >> 20) & 1u);
  uint rounded = mant23 + round_bias;
  uint m3 = rounded >> 20;
  int e4 = exp_unbiased + 8;
  if (m3 >= 8u) {
    m3 = 0u;
    e4 += 1;
  }
  if (e4 > 15) {
    e4 = 15;
    m3 = 7u;
  }
  return uchar((sign << 7) | (uint(e4) << 3) | m3);
}

inline uchar encode_fp8_e5m2fnuz(float x) {
  uint fbits = as_type<uint>(x);
  uint sign = (fbits >> 31) & 1u;
  uint abs_bits = fbits & 0x7FFFFFFFu;
  if (abs_bits >= 0x7F800000u) {
    if (abs_bits > 0x7F800000u) return uchar(0x80u); // NaN
    return uchar((sign << 7) | 0x7Fu);               // saturate Inf
  }
  float ax = fabs(x);
  if (ax >= 57344.0f) {
    return uchar((sign << 7) | 0x7Fu);
  }
  if (ax < (1.0f / 262144.0f)) {
    return uchar(0x00u); // no negative zero
  }
  if (ax < (1.0f / 32768.0f)) {
    uint m = uint(rint(ax * 131072.0f));
    if (m == 0u) return uchar(0x00u);
    if (m >= 4u) return uchar((sign << 7) | (1u << 2));
    return uchar((sign << 7) | m);
  }
  int exp_unbiased = int((abs_bits >> 23) & 0xFFu) - 127;
  uint mant23 = abs_bits & 0x7FFFFFu;
  uint round_bias = 0xFFFFFu + ((mant23 >> 21) & 1u);
  uint rounded = mant23 + round_bias;
  uint m2 = rounded >> 21;
  int e5 = exp_unbiased + 16;
  if (m2 >= 4u) {
    m2 = 0u;
    e5 += 1;
  }
  if (e5 > 31) {
    e5 = 31;
    m2 = 3u;
  }
  return uchar((sign << 7) | (uint(e5) << 2) | m2);
}

inline uchar encode_fp8_fmt(float x, uint fmt) {
  if (fmt == 0u) return encode_fp8_e4m3fn(x);
  if (fmt == 1u) return encode_fp8_e5m2(x);
  if (fmt == 2u) return encode_fp8_e4m3fnuz(x);
  return encode_fp8_e5m2fnuz(x);
}

inline float q_expm1f(float x) {
  if (fabs(x) < 1e-4f) {
    return x + 0.5f * x * x;
  }
  return exp(x) - 1.0f;
}

inline float q_erff(float x) {
  const float sign = (x < 0.0f) ? -1.0f : 1.0f;
  const float ax = fabs(x);
  const float t = 1.0f / (1.0f + 0.3275911f * ax);
  const float poly =
      ((((1.061405429f * t - 1.453152027f) * t + 1.421413741f) * t -
        0.284496736f) * t +
       0.254829592f) *
      t;
  return sign * (1.0f - poly * exp(-ax * ax));
}

template <typename T>
inline T q_saturate_long(long v);

template <>
inline char q_saturate_long<char>(long v) {
  if (v < -128L) return char(-128);
  if (v > 127L) return char(127);
  return char(v);
}

template <>
inline uchar q_saturate_long<uchar>(long v) {
  if (v < 0L) return uchar(0);
  if (v > 255L) return uchar(255);
  return uchar(v);
}

template <>
inline int q_saturate_long<int>(long v) {
  if (v < -2147483648L) return int(-2147483648L);
  if (v > 2147483647L) return int(2147483647L);
  return int(v);
}

template <typename T>
inline T q_min_code();
template <> inline char q_min_code<char>() { return char(-128); }
template <> inline uchar q_min_code<uchar>() { return uchar(0); }
template <> inline int q_min_code<int>() { return int(-2147483648L); }

inline bool q_is_nan_f32(float x) {
  return (as_type<uint>(x) & 0x7FFFFFFFu) > 0x7F800000u;
}

inline bool q_is_inf_f32(float x) {
  return (as_type<uint>(x) & 0x7FFFFFFFu) == 0x7F800000u;
}

template <typename T>
inline T q_encode(float val, float inv_scale, long zp) {
  const float scaled = val * inv_scale;
  if (q_is_nan_f32(scaled)) return q_min_code<T>();
  const float r = rint(scaled);
  if (r <= -9.0e18f) return q_min_code<T>();
  if (r >= 9.0e18f) return q_saturate_long<T>(2147483647L);
  return q_saturate_long<T>(long(r) + zp);
}

inline float q_eval_activation(float x, int op, float slope, float alpha,
                               float coeff, float in_coeff) {
  if (op == 0) return (x > 0.0f) ? x : (x * slope);
  if (op == 1) return (x >= 0.0f) ? (x * coeff) : (q_expm1f(x * in_coeff) * alpha * coeff);
  if (op == 2) return x * fmin(fmax(x + 3.0f, 0.0f), 6.0f) / 6.0f;
  if (op == 3) return fmin(fmax(x + 3.0f, 0.0f), 6.0f) / 6.0f;
  if (op == 4) return 1.0f / (1.0f + exp(-x));
  if (op == 5) return tanh(x);
  if (op == 6) return (x > slope) ? x : alpha;
  if (op == 7) return fmin(fmax(x, slope), alpha);
  if (op == 8) return x * 0.5f * (1.0f + q_erff(x * 0.7071067811865475f));
  if (op == 9) return x * 0.5f * (1.0f + tanh(0.7978845608028654f * (x + 0.044715f * x * x * x)));
  return x;
}

// ---------------------------------------------------------------------------
// 1. Fake Quantization & Moving Average Observer Kernels
// ---------------------------------------------------------------------------

struct FakeQuantPerTensorParams {
  ulong numel;
  long zero_point;
  long quant_min;
  long quant_max;
  float scale;
  float inv_scale;
};

template <typename T>
kernel void fake_quant_per_tensor_kernel(
    device const T* input [[buffer(0)]],
    device T* output [[buffer(1)]],
    device uchar* mask [[buffer(2)]],
    constant FakeQuantPerTensorParams& p [[buffer(3)]],
    uint tid [[thread_position_in_grid]]) {
  const ulong i = ulong(tid);
  if (i >= p.numel) return;
  const float raw = rint(float(input[i]) * p.inv_scale) + float(p.zero_point);
  const float qmin = float(p.quant_min);
  const float qmax = float(p.quant_max);
  const float q = fmin(qmax, fmax(qmin, raw));
  output[i] = static_cast<T>((q - float(p.zero_point)) * p.scale);
  mask[i] = (raw >= qmin && raw <= qmax) ? uchar(1) : uchar(0);
}

struct FakeQuantTensorParams {
  ulong numel;
  long quant_min;
  long quant_max;
  uint zp_is_float;
  uint pad0;
};

template <typename T>
kernel void fake_quant_tensor_qparams_kernel(
    device const T* input [[buffer(0)]],
    device const float* scale [[buffer(1)]],
    device const int* zp_i32 [[buffer(2)]],
    device const float* zp_f32 [[buffer(3)]],
    device const long* fq_enabled [[buffer(4)]],
    device T* output [[buffer(5)]],
    device uchar* mask [[buffer(6)]],
    constant FakeQuantTensorParams& p [[buffer(7)]],
    uint tid [[thread_position_in_grid]]) {
  const ulong i = ulong(tid);
  if (i >= p.numel) return;
  if (fq_enabled[0] == 0L) {
    output[i] = input[i];
    mask[i] = uchar(1);
    return;
  }
  const float s = scale[0];
  const float inv_s = 1.0f / s;
  const float qmin = float(p.quant_min);
  const float qmax = float(p.quant_max);
  float raw;
  float zp;
  if (p.zp_is_float != 0u) {
    zp = zp_f32[0];
    raw = rint(float(input[i]) * inv_s + zp);
  } else {
    zp = float(zp_i32[0]);
    raw = rint(float(input[i]) * inv_s) + zp;
  }
  const float q = fmin(qmax, fmax(qmin, raw));
  output[i] = static_cast<T>((q - zp) * s);
  mask[i] = (raw >= qmin && raw <= qmax) ? uchar(1) : uchar(0);
}

struct FakeQuantPerChannelParams {
  ulong numel;
  ulong stride_on_axis;
  ulong channels;
  long quant_min;
  long quant_max;
  uint zp_is_float;
  uint pad0;
};

template <typename T>
kernel void fake_quant_per_channel_kernel(
    device const T* input [[buffer(0)]],
    device const float* scales [[buffer(1)]],
    device const long* zp_i64 [[buffer(2)]],
    device const float* zp_f32 [[buffer(3)]],
    device T* output [[buffer(4)]],
    device uchar* mask [[buffer(5)]],
    constant FakeQuantPerChannelParams& p [[buffer(6)]],
    uint tid [[thread_position_in_grid]]) {
  const ulong i = ulong(tid);
  if (i >= p.numel) return;
  const ulong c = (i / p.stride_on_axis) % p.channels;
  const float s = scales[c];
  const float inv_s = 1.0f / s;
  const float qmin = float(p.quant_min);
  const float qmax = float(p.quant_max);
  float raw;
  float zp;
  if (p.zp_is_float != 0u) {
    zp = zp_f32[c];
    raw = rint(float(input[i]) * inv_s + zp);
  } else {
    zp = float(zp_i64[c]);
    raw = rint(float(input[i]) * inv_s) + zp;
  }
  const float q = fmin(qmax, fmax(qmin, raw));
  output[i] = static_cast<T>((q - zp) * s);
  mask[i] = (raw >= qmin && raw <= qmax) ? uchar(1) : uchar(0);
}

template <typename T>
kernel void fake_quant_masked_grad_kernel(
    device const T* grad [[buffer(0)]],
    device const uchar* mask [[buffer(1)]],
    device T* out [[buffer(2)]],
    constant ulong& numel [[buffer(3)]],
    uint tid [[thread_position_in_grid]]) {
  const ulong i = ulong(tid);
  if (i >= numel) return;
  out[i] = (mask[i] != uchar(0)) ? grad[i] : static_cast<T>(0.0f);
}

struct FakeQuantLearnableBwdParams {
  ulong numel;
  ulong stride_on_axis;
  ulong channels; // 0 = per-tensor
  long quant_min;
  long quant_max;
  float scale;
  float zero_point;
  float grad_factor;
  uint pad0;
};

kernel void fake_quant_learnable_bwd_f32(
    device const float* x [[buffer(0)]],
    device const float* dy [[buffer(1)]],
    device const float* scales [[buffer(2)]],
    device const float* zps [[buffer(3)]],
    device float* dx [[buffer(4)]],
    device float* dscale [[buffer(5)]],
    device float* dzp [[buffer(6)]],
    constant FakeQuantLearnableBwdParams& p [[buffer(7)]],
    uint tid [[thread_position_in_grid]]) {
  const ulong i = ulong(tid);
  if (i >= p.numel) return;
  float sc = p.scale;
  float zpf = p.zero_point;
  if (p.channels > 0ul) {
    const ulong c = (i / p.stride_on_axis) % p.channels;
    sc = scales[c];
    zpf = zps[c];
  }
  const float inv_scale = 1.0f / sc;
  const long zp_i = long(zpf);
  const float dscale_small = float(p.quant_min) - zpf;
  const float dscale_big = float(p.quant_max) - zpf;
  const float xf = x[i];
  const float dyf = dy[i];
  const long xq = long(rint(xf * inv_scale)) + zp_i;
  const bool in_range = (xq >= p.quant_min && xq <= p.quant_max);
  dx[i] = in_range ? dyf : 0.0f;
  const long xq_clamped = (xq < p.quant_min) ? p.quant_min
                                             : ((xq > p.quant_max) ? p.quant_max : xq);
  const float xfq = float(xq_clamped - zp_i) * sc;
  if (!in_range) {
    dscale[i] = (dyf * ((xq < p.quant_min) ? dscale_small : dscale_big)) * p.grad_factor;
    dzp[i] = dyf * (-1.0f) * sc * p.grad_factor;
  } else {
    dscale[i] = dyf * (xfq - xf) * inv_scale * p.grad_factor;
    dzp[i] = 0.0f;
  }
}

struct MovingAvgParams {
  ulong size;
  float avg_const;
  uint pad0;
};

kernel void moving_avg_minmax_f32(
    device const float* x_min [[buffer(0)]],
    device const float* x_max [[buffer(1)]],
    device float* running_min [[buffer(2)]],
    device float* running_max [[buffer(3)]],
    constant MovingAvgParams& p [[buffer(4)]],
    uint tid [[thread_position_in_grid]]) {
  const ulong i = ulong(tid);
  if (i >= p.size) return;
  const float rmin = running_min[i];
  const float rmax = running_max[i];
  running_min[i] = q_is_inf_f32(rmin) ? x_min[i] : (rmin + p.avg_const * (x_min[i] - rmin));
  running_max[i] = q_is_inf_f32(rmax) ? x_max[i] : (rmax + p.avg_const * (x_max[i] - rmax));
}

struct ChooseQParamsParams {
  ulong size;
  long qmin;
  long qmax;
  uint preserve_sparsity;
  uint pad0;
};

kernel void choose_qparams_f32(
    device const long* fake_on [[buffer(0)]],
    device const float* x_min [[buffer(1)]],
    device const float* x_max [[buffer(2)]],
    device float* scale_out [[buffer(3)]],
    device long* zp_out [[buffer(4)]],
    constant ChooseQParamsParams& p [[buffer(5)]],
    uint tid [[thread_position_in_grid]]) {
  const ulong i = ulong(tid);
  if (i >= p.size || fake_on[0] == 0L) return;
  float min_val = x_min[i];
  float max_val = x_max[i];
  const float qmin_f = float(p.qmin);
  const float qmax_f = float(p.qmax);
  if (min_val < 0.0f && max_val > 0.0f && p.preserve_sparsity != 0u) {
    const long sym_qmin = -((p.qmax - p.qmin) / 2L + 1L);
    const long sym_qmax = (p.qmax - p.qmin) / 2L;
    const float max_scale = fmax(fabs(min_val / float(sym_qmin)),
                                 fabs(max_val / float(sym_qmax)));
    min_val = max_scale * float(sym_qmin);
    max_val = max_scale * float(sym_qmax);
  }
  min_val = fmin(min_val, 0.0f);
  max_val = fmax(max_val, 0.0f);
  float sc = (max_val - min_val) / float(p.qmax - p.qmin);
  if (sc == 0.0f || q_is_inf_f32(1.0f / sc)) sc = 0.1f;
  const float kSmall = 6.1e-5f;
  if (sc < kSmall) {
    const float org = sc;
    sc = kSmall;
    if (min_val == 0.0f) {
      max_val = sc * float(p.qmax - p.qmin);
    } else if (max_val == 0.0f) {
      min_val = -sc * float(p.qmax - p.qmin);
    } else {
      const float amp = sc / org;
      min_val *= amp;
      max_val *= amp;
    }
  }
  const float zp_from_min = qmin_f - min_val / sc;
  const float zp_from_max = qmax_f - max_val / sc;
  const float err_min = fabs(qmin_f) - fabs(min_val / sc);
  const float err_max = fabs(qmax_f) - fabs(max_val / sc);
  float initial_zp = (err_min < err_max) ? zp_from_min : zp_from_max;
  if (min_val < 0.0f && max_val > 0.0f && p.preserve_sparsity != 0u) {
    initial_zp = float(p.qmin + p.qmax) * 0.5f;
  }
  long nudged = 0L;
  if (initial_zp < qmin_f) nudged = p.qmin;
  else if (initial_zp > qmax_f) nudged = p.qmax;
  else nudged = long(rint(initial_zp));
  scale_out[i] = sc;
  zp_out[i] = nudged;
}

#define INSTANTIATE_FAKE_QUANT(DTYPE)                                          \
  template [[host_name("fake_quant_per_tensor_" #DTYPE)]] kernel void          \
  fake_quant_per_tensor_kernel<DTYPE>(                                         \
      device const DTYPE* input [[buffer(0)]],                                 \
      device DTYPE* output [[buffer(1)]],                                      \
      device uchar* mask [[buffer(2)]],                                        \
      constant FakeQuantPerTensorParams& p [[buffer(3)]],                      \
      uint tid [[thread_position_in_grid]]);                                   \
  template [[host_name("fake_quant_tensor_qparams_" #DTYPE)]] kernel void      \
  fake_quant_tensor_qparams_kernel<DTYPE>(                                     \
      device const DTYPE* input [[buffer(0)]],                                 \
      device const float* scale [[buffer(1)]],                                 \
      device const int* zp_i32 [[buffer(2)]],                                  \
      device const float* zp_f32 [[buffer(3)]],                                \
      device const long* fq_enabled [[buffer(4)]],                             \
      device DTYPE* output [[buffer(5)]],                                      \
      device uchar* mask [[buffer(6)]],                                        \
      constant FakeQuantTensorParams& p [[buffer(7)]],                         \
      uint tid [[thread_position_in_grid]]);                                   \
  template [[host_name("fake_quant_per_channel_" #DTYPE)]] kernel void         \
  fake_quant_per_channel_kernel<DTYPE>(                                        \
      device const DTYPE* input [[buffer(0)]],                                 \
      device const float* scales [[buffer(1)]],                                \
      device const long* zp_i64 [[buffer(2)]],                                 \
      device const float* zp_f32 [[buffer(3)]],                                \
      device DTYPE* output [[buffer(4)]],                                      \
      device uchar* mask [[buffer(5)]],                                        \
      constant FakeQuantPerChannelParams& p [[buffer(6)]],                     \
      uint tid [[thread_position_in_grid]]);                                   \
  template [[host_name("fake_quant_masked_grad_" #DTYPE)]] kernel void         \
  fake_quant_masked_grad_kernel<DTYPE>(                                        \
      device const DTYPE* grad [[buffer(0)]],                                  \
      device const uchar* mask [[buffer(1)]],                                  \
      device DTYPE* out [[buffer(2)]],                                         \
      constant ulong& numel [[buffer(3)]],                                     \
      uint tid [[thread_position_in_grid]]);

INSTANTIATE_FAKE_QUANT(float)
INSTANTIATE_FAKE_QUANT(half)
INSTANTIATE_FAKE_QUANT(bfloat)

// ---------------------------------------------------------------------------
// 2. Block-Wise Affine Quantization & Float8 Affine Kernels
// ---------------------------------------------------------------------------

struct AffineGridParams {
  uint dim;
  uint has_zero;
  uint scale_stride;
  uint zero_stride;
  uint bits_or_fmt;
  float max_value;
  float lb;
  float ub;
  ulong numel;
  ulong num_blocks;
  long quant_min;
  long quant_max;
  long sizes[16];
  long blocks[16];
  long block_stride[16];
  long size_stride[16];
};

inline long affine_block_of(long linear, constant AffineGridParams& p) {
  long b = 0L;
  for (uint d = 0u; d < p.dim; ++d) {
    const long coord = (linear / p.size_stride[d]) % p.sizes[d];
    b += (coord / p.blocks[d]) * p.block_stride[d];
  }
  return b;
}

inline long affine_block_base(long b, constant AffineGridParams& p) {
  long base = 0L;
  for (uint d = 0u; d < p.dim; ++d) {
    const long per = (p.sizes[d] + p.blocks[d] - 1L) / p.blocks[d];
    const long bc = (b / p.block_stride[d]) % per;
    base += (bc * p.blocks[d]) * p.size_stride[d];
  }
  return base;
}

template <typename Storage>
kernel void quantize_affine_group_kernel(
    device const float* input [[buffer(0)]],
    device Storage* output [[buffer(1)]],
    device const float* scales [[buffer(2)]],
    device const float* zeros [[buffer(3)]],
    constant AffineGridParams& p [[buffer(4)]],
    uint tid [[thread_position_in_grid]]) {
  const ulong i = ulong(tid);
  if (i >= p.numel) return;
  const long b = affine_block_of(long(i), p);
  const float sc = scales[b * long(p.scale_stride)];
  const float inv = (sc == 0.0f) ? 1.0f : (1.0f / sc);
  const float pos = rint(input[i] * inv) +
                    ((p.has_zero != 0u) ? zeros[b * long(p.zero_stride)] : 0.0f);
  long wide = (pos >= -9.0e18f && pos < 9.0e18f) ? long(pos) : (-2147483648L);
  if (wide < p.quant_min) wide = p.quant_min;
  if (wide > p.quant_max) wide = p.quant_max;
  output[i] = static_cast<Storage>(wide);
}

template <typename Storage>
kernel void dequantize_affine_group_kernel(
    device const Storage* input [[buffer(0)]],
    device float* output [[buffer(1)]],
    device const float* scales [[buffer(2)]],
    device const float* zeros [[buffer(3)]],
    constant AffineGridParams& p [[buffer(4)]],
    uint tid [[thread_position_in_grid]]) {
  const ulong i = ulong(tid);
  if (i >= p.numel) return;
  const long b = affine_block_of(long(i), p);
  const float z = (p.has_zero != 0u) ? zeros[b * long(p.zero_stride)] : 0.0f;
  output[i] = (float(input[i]) - z) * scales[b * long(p.scale_stride)];
}

kernel void quantize_affine_subbyte_group(
    device const float* input [[buffer(0)]],
    device uchar* output [[buffer(1)]],
    device const float* scales [[buffer(2)]],
    device const float* zeros [[buffer(3)]],
    constant AffineGridParams& p [[buffer(4)]],
    uint tid [[thread_position_in_grid]]) {
  const uint bits = p.bits_or_fmt;
  const uint pack = 8u / bits;
  const ulong bytes = (p.numel + ulong(pack) - 1ul) / ulong(pack);
  const ulong byte_idx = ulong(tid);
  if (byte_idx >= bytes) return;
  uchar value = 0u;
  for (uint lane = 0u; lane < pack; ++lane) {
    const ulong i = byte_idx * ulong(pack) + ulong(lane);
    if (i >= p.numel) break;
    const long b = affine_block_of(long(i), p);
    const float sc = scales[b * long(p.scale_stride)];
    const float inv = (sc == 0.0f) ? 1.0f : (1.0f / sc);
    const float pos = rint(input[i] * inv) +
                      ((p.has_zero != 0u) ? zeros[b * long(p.zero_stride)] : 0.0f);
    long q = (pos >= -9.0e18f && pos < 9.0e18f) ? long(pos) : 0L;
    if (q < p.quant_min) q = p.quant_min;
    if (q > p.quant_max) q = p.quant_max;
    value |= uchar(uint(q) << (lane * bits));
  }
  output[byte_idx] = value;
}

kernel void dequantize_affine_subbyte_group(
    device const uchar* input [[buffer(0)]],
    device float* output [[buffer(1)]],
    device const float* scales [[buffer(2)]],
    device const float* zeros [[buffer(3)]],
    constant AffineGridParams& p [[buffer(4)]],
    uint tid [[thread_position_in_grid]]) {
  const uint bits = p.bits_or_fmt;
  const uint pack = 8u / bits;
  const uint mask = (1u << bits) - 1u;
  const ulong bytes = (p.numel + ulong(pack) - 1ul) / ulong(pack);
  const ulong byte_idx = ulong(tid);
  if (byte_idx >= bytes) return;
  const uchar packed = input[byte_idx];
  for (uint lane = 0u; lane < pack; ++lane) {
    const ulong i = byte_idx * ulong(pack) + ulong(lane);
    if (i >= p.numel) break;
    const long b = affine_block_of(long(i), p);
    const float z = (p.has_zero != 0u) ? zeros[b * long(p.zero_stride)] : 0.0f;
    const uint code = (uint(packed) >> (lane * bits)) & mask;
    output[i] = (float(code) - z) * scales[b * long(p.scale_stride)];
  }
}

kernel void quantize_affine_float8_group(
    device const float* input [[buffer(0)]],
    device uchar* output [[buffer(1)]],
    device const float* scales [[buffer(2)]],
    constant AffineGridParams& p [[buffer(3)]],
    uint tid [[thread_position_in_grid]]) {
  const ulong i = ulong(tid);
  if (i >= p.numel) return;
  const long b = affine_block_of(long(i), p);
  const float scaled = input[i] / scales[b * long(p.scale_stride)];
  const float clamped = fmax(-p.max_value, fmin(p.max_value, scaled));
  output[i] = encode_fp8_fmt(clamped, p.bits_or_fmt);
}

kernel void dequantize_affine_float8_group(
    device const uchar* input [[buffer(0)]],
    device float* output [[buffer(1)]],
    device const float* scales [[buffer(2)]],
    constant AffineGridParams& p [[buffer(3)]],
    uint tid [[thread_position_in_grid]]) {
  const ulong i = ulong(tid);
  if (i >= p.numel) return;
  const long b = affine_block_of(long(i), p);
  output[i] = decode_fp8(input[i], p.bits_or_fmt) * scales[b * long(p.scale_stride)];
}

kernel void choose_scale_float8_group(
    device const float* input [[buffer(0)]],
    device float* output [[buffer(1)]],
    constant AffineGridParams& p [[buffer(2)]],
    uint tid [[thread_position_in_grid]]) {
  const ulong b = ulong(tid);
  if (b >= p.num_blocks) return;
  float max_abs = 0.0f;
  const long base = affine_block_base(long(b), p);
  long block_numel = 1L;
  for (uint d = 0u; d < p.dim; ++d) block_numel *= p.blocks[d];
  for (long t = 0L; t < block_numel; ++t) {
    long local = t;
    long idx = base;
    for (int d = int(p.dim) - 1; d >= 0; --d) {
      const long blk = p.blocks[d];
      const long td = local % blk;
      local /= blk;
      idx += td * p.size_stride[d];
    }
    max_abs = fmax(max_abs, fabs(input[idx]));
  }
  max_abs = fmax(max_abs, p.lb);
  max_abs = fmin(max_abs, p.ub);
  output[b] = max_abs / p.max_value;
}

#define INSTANTIATE_AFFINE_GROUP(STYPE)                                        \
  template [[host_name("quantize_affine_group_" #STYPE)]] kernel void          \
  quantize_affine_group_kernel<STYPE>(                                         \
      device const float* input [[buffer(0)]],                                 \
      device STYPE* output [[buffer(1)]],                                      \
      device const float* scales [[buffer(2)]],                                \
      device const float* zeros [[buffer(3)]],                                 \
      constant AffineGridParams& p [[buffer(4)]],                              \
      uint tid [[thread_position_in_grid]]);                                   \
  template [[host_name("dequantize_affine_group_" #STYPE)]] kernel void        \
  dequantize_affine_group_kernel<STYPE>(                                       \
      device const STYPE* input [[buffer(0)]],                                 \
      device float* output [[buffer(1)]],                                      \
      device const float* scales [[buffer(2)]],                                \
      device const float* zeros [[buffer(3)]],                                 \
      constant AffineGridParams& p [[buffer(4)]],                              \
      uint tid [[thread_position_in_grid]]);

INSTANTIATE_AFFINE_GROUP(char)
INSTANTIATE_AFFINE_GROUP(uchar)
INSTANTIATE_AFFINE_GROUP(int)

// ---------------------------------------------------------------------------
// 3. Rowwise Low-Bit / FP8, Int8 Rescale, NVFP4, MXFP8, Weight-FP8, 4-bit Dyn
// ---------------------------------------------------------------------------

struct RowwiseQuantParams {
  uint M;
  uint K;
  int quant_min;
  int quant_max;
  float eps;
  float scale_divisor;
  uint mode; // int: 0=round, 1=sign; fp8: 0=e4m3fn, 1=e5m2
  uint pad0;
};

template <typename T>
kernel void rowwise_quantize_int_kernel(
    device const T* x [[buffer(0)]],
    device char* codes [[buffer(1)]],
    device float* scales [[buffer(2)]],
    constant RowwiseQuantParams& p [[buffer(3)]],
    uint tgid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint simd_gid [[simdgroup_index_in_threadgroup]],
    uint simd_lid [[thread_index_in_simdgroup]]) {
  const uint row = tgid;
  if (row >= p.M) return;
  const ulong row_off = ulong(row) * ulong(p.K);
  float local_max = 0.0f;
  for (uint i = tid; i < p.K; i += 256u) {
    local_max = fmax(local_max, fabs(float(x[row_off + i])));
  }
  local_max = simd_max(local_max);
  threadgroup float smax[8];
  if (simd_lid == 0u) smax[simd_gid] = local_max;
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (simd_gid == 0u) {
    float v = (simd_lid < 8u) ? smax[simd_lid] : 0.0f;
    v = simd_max(v);
    if (simd_lid == 0u) smax[0] = v;
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  const float sc = fmax(smax[0], p.eps) / p.scale_divisor;
  if (tid == 0u) scales[row] = sc;
  const float inv_sc = 1.0f / sc;
  for (uint i = tid; i < p.K; i += 256u) {
    const float val = float(x[row_off + i]);
    int c;
    if (p.mode != 0u) {
      c = (val >= 0.0f) ? p.quant_max : p.quant_min;
    } else {
      c = int(rint(val * inv_sc));
      if (c < p.quant_min) c = p.quant_min;
      if (c > p.quant_max) c = p.quant_max;
    }
    codes[row_off + i] = char(c);
  }
}

template <typename T>
kernel void rowwise_quantize_fp8_kernel(
    device const T* x [[buffer(0)]],
    device uchar* codes [[buffer(1)]],
    device float* scales [[buffer(2)]],
    constant RowwiseQuantParams& p [[buffer(3)]],
    uint tgid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint simd_gid [[simdgroup_index_in_threadgroup]],
    uint simd_lid [[thread_index_in_simdgroup]]) {
  const uint row = tgid;
  if (row >= p.M) return;
  const ulong row_off = ulong(row) * ulong(p.K);
  float local_max = 0.0f;
  for (uint i = tid; i < p.K; i += 256u) {
    local_max = fmax(local_max, fabs(float(x[row_off + i])));
  }
  local_max = simd_max(local_max);
  threadgroup float smax[8];
  if (simd_lid == 0u) smax[simd_gid] = local_max;
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (simd_gid == 0u) {
    float v = (simd_lid < 8u) ? smax[simd_lid] : 0.0f;
    v = simd_max(v);
    if (simd_lid == 0u) smax[0] = v;
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  const float sc = fmax(smax[0] / p.scale_divisor, p.eps);
  if (tid == 0u) scales[row] = sc;
  const float inv_sc = 1.0f / sc;
  for (uint i = tid; i < p.K; i += 256u) {
    const float scaled = float(x[row_off + i]) * inv_sc;
    codes[row_off + i] = encode_fp8_fmt(scaled, p.mode);
  }
}

struct Int8RescaleParams {
  uint M;
  uint N;
  uint has_bias;
  uint pad0;
};

template <typename OutT>
kernel void int8_mm_rescale_epilogue_kernel(
    device const int* in_i32 [[buffer(0)]],
    device const float* row_scale [[buffer(1)]],
    device const float* col_scale [[buffer(2)]],
    device const float* bias [[buffer(3)]],
    device OutT* out [[buffer(4)]],
    constant Int8RescaleParams& p [[buffer(5)]],
    uint tid [[thread_position_in_grid]]) {
  const ulong idx = ulong(tid);
  const ulong total = ulong(p.M) * ulong(p.N);
  if (idx >= total) return;
  const uint row = uint(idx / ulong(p.N));
  const uint col = uint(idx % ulong(p.N));
  float val = float(in_i32[idx]) * row_scale[row] * col_scale[col];
  if (p.has_bias != 0u) {
    val += bias[col];
  }
  out[idx] = static_cast<OutT>(val);
}

// NVFP4 (block=16, E2M1 codes + E4M3FN block scales + FP32 global scale)
template <typename SrcT>
kernel void nvfp4_pack_pass1_kernel(
    device const SrcT* w [[buffer(0)]],
    device float* raw_scales [[buffer(1)]],
    device atomic_uint* global_max_bits [[buffer(2)]],
    constant ulong& num_blocks [[buffer(3)]],
    uint tid [[thread_position_in_grid]],
    uint simd_lid [[thread_index_in_simdgroup]]) {
  const ulong b = ulong(tid);
  float local_scale = 0.0f;
  if (b < num_blocks) {
    const ulong base = b * 16ul;
    float amax = 0.0f;
    for (uint i = 0u; i < 16u; ++i) {
      amax = fmax(amax, fabs(float(w[base + i])));
    }
    local_scale = fmax(amax / 6.0f, 1.17549435e-38f);
    raw_scales[b] = local_scale;
  }
  local_scale = simd_max(local_scale);
  if (simd_lid == 0u && local_scale > 0.0f) {
    atomic_fetch_max_explicit(global_max_bits, as_type<uint>(local_scale),
                              memory_order_relaxed);
  }
}

template <typename SrcT>
kernel void nvfp4_pack_pass2_kernel(
    device const SrcT* w [[buffer(0)]],
    device const float* raw_scales [[buffer(1)]],
    device const float* global_scale [[buffer(2)]],
    device uchar* packed [[buffer(3)]],
    device uchar* e4m3_scales [[buffer(4)]],
    constant ulong& num_blocks [[buffer(5)]],
    uint tid [[thread_position_in_grid]]) {
  const ulong b = ulong(tid);
  if (b >= num_blocks) return;
  const float gscale = fmax(global_scale[0], 1.17549435e-38f);
  const float norm_scale = raw_scales[b] / gscale;
  const uchar s_bits = encode_fp8_e4m3fn(norm_scale);
  e4m3_scales[b] = s_bits;
  const float eff = fmax(decode_fp8_e4m3fn(s_bits) * gscale, 1.17549435e-38f);
  const float inv_eff = 1.0f / eff;
  const ulong src_base = b * 16ul;
  const ulong dst_base = b * 8ul;
  for (uint i = 0u; i < 16u; i += 2u) {
    const uchar lo = encode_e2m1_scalar(float(w[src_base + i]) * inv_eff);
    const uchar hi = encode_e2m1_scalar(float(w[src_base + i + 1u]) * inv_eff);
    packed[dst_base + (i >> 1)] = uchar((lo & 0x0Fu) | ((hi & 0x0Fu) << 4));
  }
}

inline float nvfp4_decode_e2m1(uchar nibble) {
  const uint mag_code = uint(nibble) & 7u;
  const uint exp_bits = mag_code >> 1;
  const uint mant_bit = mag_code & 1u;
  float val = (exp_bits == 0u)
                  ? (0.5f * float(mant_bit))
                  : ((1.0f + 0.5f * float(mant_bit)) * float(1u << (exp_bits - 1u)));
  return (uint(nibble) & 8u) ? -val : val;
}

template <typename OutT>
kernel void nvfp4_dequant_kernel(
    device const uchar* packed [[buffer(0)]],
    device const uchar* e4m3_scales [[buffer(1)]],
    device const float* global_scale [[buffer(2)]],
    device OutT* out [[buffer(3)]],
    constant ulong& num_blocks [[buffer(4)]],
    uint tid [[thread_position_in_grid]]) {
  const ulong b = ulong(tid);
  if (b >= num_blocks) return;
  const float eff = decode_fp8_e4m3fn(e4m3_scales[b]) * global_scale[0];
  const ulong p_base = b * 8ul;
  const ulong o_base = b * 16ul;
  for (uint i = 0u; i < 8u; ++i) {
    const uchar byte = packed[p_base + i];
    out[o_base + i * 2u + 0u] = static_cast<OutT>(nvfp4_decode_e2m1(byte & 0x0Fu) * eff);
    out[o_base + i * 2u + 1u] = static_cast<OutT>(nvfp4_decode_e2m1(byte >> 4) * eff);
  }
}

template <typename T>
kernel void nvfp4_gemv_kernel(
    device const T* x [[buffer(0)]],
    device const uchar* packed [[buffer(1)]],
    device const uchar* e4m3_scales [[buffer(2)]],
    device const float* global_scale [[buffer(3)]],
    device T* out [[buffer(4)]],
    constant Fp4GemvParams& p [[buffer(5)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint simd_gid [[simdgroup_index_in_threadgroup]],
    uint simd_lid [[thread_index_in_simdgroup]]) {
  const uint n = tgid.x * 4u + simd_gid;
  const uint m = tgid.y;
  if (n >= p.N || m >= p.M) return;
  const float gscale = global_scale[0];
  const ulong x_base = ulong(m) * ulong(p.K);
  const ulong p_base = ulong(n) * ulong(p.K >> 1);
  const ulong s_base = ulong(n) * ulong(p.K >> 4);
  const uint num_blocks = p.K >> 4;
  float acc = 0.0f;
  for (uint b = simd_lid; b < num_blocks; b += 32u) {
    const float eff = decode_fp8_e4m3fn(e4m3_scales[s_base + b]) * gscale;
    const ulong pb = p_base + ulong(b) * 8ul;
    const ulong xb = x_base + ulong(b) * 16ul;
    float bacc = 0.0f;
    for (uint i = 0u; i < 8u; ++i) {
      const uchar byte = packed[pb + i];
      bacc = fma(float(x[xb + i * 2u + 0u]), nvfp4_decode_e2m1(byte & 0x0Fu), bacc);
      bacc = fma(float(x[xb + i * 2u + 1u]), nvfp4_decode_e2m1(byte >> 4), bacc);
    }
    acc = fma(bacc, eff, acc);
  }
  acc = simd_sum(acc);
  if (simd_lid == 0u) {
    out[ulong(m) * ulong(p.N) + ulong(n)] = static_cast<T>(acc);
  }
}

// MXFP8 (E4M3FN data + E8M0 block scales)
template <typename SrcT>
kernel void mxfp8_pack_kernel(
    device const SrcT* w [[buffer(0)]],
    device uchar* qdata [[buffer(1)]],
    device uchar* e8m0_out [[buffer(2)]],
    constant Fp4PackParams& p [[buffer(3)]],
    uint tid [[thread_position_in_grid]]) {
  const ulong b = ulong(tid);
  if (b >= p.num_blocks) return;
  const ulong base = b * ulong(p.block_size);
  float amax = 0.0f;
  for (uint i = 0u; i < p.block_size; ++i) {
    amax = fmax(amax, fabs(float(w[base + i])));
  }
  const uchar e8 = encode_e8m0(amax, 448.0f);
  e8m0_out[b] = e8;
  const float inv_sc = 1.0f / decode_e8m0(e8);
  for (uint i = 0u; i < p.block_size; ++i) {
    const float scaled = fmin(fmax(float(w[base + i]) * inv_sc, -448.0f), 448.0f);
    qdata[base + i] = encode_fp8_e4m3fn(scaled);
  }
}

struct Mxfp8DequantParams {
  ulong num_elems;
  uint block_size;
  uint pad0;
};

template <typename OutT>
kernel void mxfp8_dequant_kernel(
    device const uchar* qdata [[buffer(0)]],
    device const uchar* e8m0 [[buffer(1)]],
    device OutT* out [[buffer(2)]],
    constant Mxfp8DequantParams& p [[buffer(3)]],
    uint tid [[thread_position_in_grid]]) {
  const ulong idx = ulong(tid);
  if (idx >= p.num_elems) return;
  const float sc = decode_e8m0(e8m0[idx / ulong(p.block_size)]);
  out[idx] = static_cast<OutT>(decode_fp8_e4m3fn(qdata[idx]) * sc);
}

template <typename T>
kernel void mxfp8_gemv_kernel(
    device const T* x [[buffer(0)]],
    device const uchar* qdata [[buffer(1)]],
    device const uchar* e8m0 [[buffer(2)]],
    device T* out [[buffer(3)]],
    constant Fp4GemvParams& p [[buffer(4)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint simd_gid [[simdgroup_index_in_threadgroup]],
    uint simd_lid [[thread_index_in_simdgroup]]) {
  const uint n = tgid.x * 4u + simd_gid;
  const uint m = tgid.y;
  if (n >= p.N || m >= p.M) return;
  const ulong x_base = ulong(m) * ulong(p.K);
  const ulong q_base = ulong(n) * ulong(p.K);
  const uint blocks_per_row = p.K / p.block_size;
  const ulong s_base = ulong(n) * ulong(blocks_per_row);
  float acc = 0.0f;
  for (uint b = simd_lid; b < blocks_per_row; b += 32u) {
    const float sc = decode_e8m0(e8m0[s_base + b]);
    const ulong off = ulong(b) * ulong(p.block_size);
    float bacc = 0.0f;
    for (uint i = 0u; i < p.block_size; ++i) {
      bacc = fma(float(x[x_base + off + i]), decode_fp8_e4m3fn(qdata[q_base + off + i]), bacc);
    }
    acc = fma(bacc, sc, acc);
  }
  acc = simd_sum(acc);
  if (simd_lid == 0u) {
    out[ulong(m) * ulong(p.N) + ulong(n)] = static_cast<T>(acc);
  }
}

struct WeightFp8DequantParams {
  uint N;
  uint K;
  uint per_row;
  uint fmt;
};

template <typename OutT>
kernel void weight_fp8_dequant_rows_kernel(
    device const uchar* w_fp8 [[buffer(0)]],
    device const float* scale [[buffer(1)]],
    device OutT* out [[buffer(2)]],
    constant WeightFp8DequantParams& p [[buffer(3)]],
    uint tid [[thread_position_in_grid]]) {
  const ulong idx = ulong(tid);
  const ulong total = ulong(p.N) * ulong(p.K);
  if (idx >= total) return;
  const uint row = uint(idx / ulong(p.K));
  const float sc = (p.per_row != 0u) ? scale[row] : scale[0];
  out[idx] = static_cast<OutT>(decode_fp8(w_fp8[idx], p.fmt) * sc);
}

struct DynQuant4BitParams {
  uint M;
  uint K;
  uint N;
  uint block_size;
  uint has_bias;
  uint pad0;
};

kernel void dyn_quant_matmul_4bit_f32(
    device const float* inp [[buffer(0)]],
    device const uchar* codes [[buffer(1)]],
    device const float* scales [[buffer(2)]],
    device const float* bias [[buffer(3)]],
    device float* out [[buffer(4)]],
    constant DynQuant4BitParams& p [[buffer(5)]],
    uint tid [[thread_position_in_grid]]) {
  const ulong idx = ulong(tid);
  const ulong total = ulong(p.M) * ulong(p.N);
  if (idx >= total) return;
  const uint row = uint(idx / ulong(p.N));
  const uint col = uint(idx % ulong(p.N));
  const uint blocks = p.K / p.block_size;
  const ulong lhs_base = ulong(row) * ulong(p.K);
  const ulong w_base = ulong(col) * ulong(p.K >> 1);
  const ulong s_base = ulong(col) * ulong(blocks);
  float acc = 0.0f;
  for (uint blk = 0u; blk < blocks; ++blk) {
    const float sc = scales[s_base + blk];
    const uint k_base = blk * p.block_size;
    float bacc = 0.0f;
    for (uint k = 0u; k < p.block_size; k += 2u) {
      const uint ki = k_base + k;
      const uchar byte = codes[w_base + ulong(ki >> 1)];
      const int c0 = int(byte & 0x0Fu) - 8;
      const int c1 = int(byte >> 4) - 8;
      bacc = fma(inp[lhs_base + ki], float(c0), bacc);
      bacc = fma(inp[lhs_base + ki + 1u], float(c1), bacc);
    }
    acc = fma(bacc, sc, acc);
  }
  if (p.has_bias != 0u) acc += bias[col];
  out[idx] = acc;
}

#define INSTANTIATE_ROWWISE_LOWBIT(DTYPE)                                      \
  template [[host_name("rowwise_quantize_int_" #DTYPE)]] kernel void           \
  rowwise_quantize_int_kernel<DTYPE>(                                          \
      device const DTYPE* x [[buffer(0)]],                                     \
      device char* codes [[buffer(1)]],                                        \
      device float* scales [[buffer(2)]],                                      \
      constant RowwiseQuantParams& p [[buffer(3)]],                            \
      uint tgid [[threadgroup_position_in_grid]],                              \
      uint tid [[thread_index_in_threadgroup]],                                \
      uint simd_gid [[simdgroup_index_in_threadgroup]],                        \
      uint simd_lid [[thread_index_in_simdgroup]]);                            \
  template [[host_name("rowwise_quantize_fp8_" #DTYPE)]] kernel void           \
  rowwise_quantize_fp8_kernel<DTYPE>(                                          \
      device const DTYPE* x [[buffer(0)]],                                     \
      device uchar* codes [[buffer(1)]],                                       \
      device float* scales [[buffer(2)]],                                      \
      constant RowwiseQuantParams& p [[buffer(3)]],                            \
      uint tgid [[threadgroup_position_in_grid]],                              \
      uint tid [[thread_index_in_threadgroup]],                                \
      uint simd_gid [[simdgroup_index_in_threadgroup]],                        \
      uint simd_lid [[thread_index_in_simdgroup]]);                            \
  template [[host_name("int8_mm_rescale_epilogue_" #DTYPE)]] kernel void       \
  int8_mm_rescale_epilogue_kernel<DTYPE>(                                      \
      device const int* in_i32 [[buffer(0)]],                                  \
      device const float* row_scale [[buffer(1)]],                             \
      device const float* col_scale [[buffer(2)]],                             \
      device const float* bias [[buffer(3)]],                                  \
      device DTYPE* out [[buffer(4)]],                                         \
      constant Int8RescaleParams& p [[buffer(5)]],                             \
      uint tid [[thread_position_in_grid]]);                                   \
  template [[host_name("nvfp4_pack_pass1_" #DTYPE)]] kernel void               \
  nvfp4_pack_pass1_kernel<DTYPE>(                                              \
      device const DTYPE* w [[buffer(0)]],                                     \
      device float* raw_scales [[buffer(1)]],                                  \
      device atomic_uint* global_max_bits [[buffer(2)]],                       \
      constant ulong& num_blocks [[buffer(3)]],                                \
      uint tid [[thread_position_in_grid]],                                    \
      uint simd_lid [[thread_index_in_simdgroup]]);                            \
  template [[host_name("nvfp4_pack_pass2_" #DTYPE)]] kernel void               \
  nvfp4_pack_pass2_kernel<DTYPE>(                                              \
      device const DTYPE* w [[buffer(0)]],                                     \
      device const float* raw_scales [[buffer(1)]],                            \
      device const float* global_scale [[buffer(2)]],                          \
      device uchar* packed [[buffer(3)]],                                      \
      device uchar* e4m3_scales [[buffer(4)]],                                 \
      constant ulong& num_blocks [[buffer(5)]],                                \
      uint tid [[thread_position_in_grid]]);                                   \
  template [[host_name("nvfp4_dequant_" #DTYPE)]] kernel void                  \
  nvfp4_dequant_kernel<DTYPE>(                                                 \
      device const uchar* packed [[buffer(0)]],                                \
      device const uchar* e4m3_scales [[buffer(1)]],                           \
      device const float* global_scale [[buffer(2)]],                          \
      device DTYPE* out [[buffer(3)]],                                         \
      constant ulong& num_blocks [[buffer(4)]],                                \
      uint tid [[thread_position_in_grid]]);                                   \
  template [[host_name("nvfp4_gemv_" #DTYPE)]] kernel void                     \
  nvfp4_gemv_kernel<DTYPE>(                                                    \
      device const DTYPE* x [[buffer(0)]],                                     \
      device const uchar* packed [[buffer(1)]],                                \
      device const uchar* e4m3_scales [[buffer(2)]],                           \
      device const float* global_scale [[buffer(3)]],                          \
      device DTYPE* out [[buffer(4)]],                                         \
      constant Fp4GemvParams& p [[buffer(5)]],                                 \
      uint2 tgid [[threadgroup_position_in_grid]],                             \
      uint simd_gid [[simdgroup_index_in_threadgroup]],                        \
      uint simd_lid [[thread_index_in_simdgroup]]);                            \
  template [[host_name("mxfp8_pack_" #DTYPE)]] kernel void                     \
  mxfp8_pack_kernel<DTYPE>(                                                    \
      device const DTYPE* w [[buffer(0)]],                                     \
      device uchar* qdata [[buffer(1)]],                                       \
      device uchar* e8m0_out [[buffer(2)]],                                    \
      constant Fp4PackParams& p [[buffer(3)]],                                 \
      uint tid [[thread_position_in_grid]]);                                   \
  template [[host_name("mxfp8_dequant_" #DTYPE)]] kernel void                  \
  mxfp8_dequant_kernel<DTYPE>(                                                 \
      device const uchar* qdata [[buffer(0)]],                                 \
      device const uchar* e8m0 [[buffer(1)]],                                  \
      device DTYPE* out [[buffer(2)]],                                         \
      constant Mxfp8DequantParams& p [[buffer(3)]],                            \
      uint tid [[thread_position_in_grid]]);                                   \
  template [[host_name("mxfp8_gemv_" #DTYPE)]] kernel void                     \
  mxfp8_gemv_kernel<DTYPE>(                                                    \
      device const DTYPE* x [[buffer(0)]],                                     \
      device const uchar* qdata [[buffer(1)]],                                 \
      device const uchar* e8m0 [[buffer(2)]],                                  \
      device DTYPE* out [[buffer(3)]],                                         \
      constant Fp4GemvParams& p [[buffer(4)]],                                 \
      uint2 tgid [[threadgroup_position_in_grid]],                             \
      uint simd_gid [[simdgroup_index_in_threadgroup]],                        \
      uint simd_lid [[thread_index_in_simdgroup]]);                            \
  template [[host_name("weight_fp8_dequant_rows_" #DTYPE)]] kernel void        \
  weight_fp8_dequant_rows_kernel<DTYPE>(                                       \
      device const uchar* w_fp8 [[buffer(0)]],                                 \
      device const float* scale [[buffer(1)]],                                 \
      device DTYPE* out [[buffer(2)]],                                         \
      constant WeightFp8DequantParams& p [[buffer(3)]],                        \
      uint tid [[thread_position_in_grid]]);

INSTANTIATE_ROWWISE_LOWBIT(float)
INSTANTIATE_ROWWISE_LOWBIT(half)
INSTANTIATE_ROWWISE_LOWBIT(bfloat)

// ---------------------------------------------------------------------------
// 4. Quantized Integer Compute, Activations, Pool, Norm, Conv, Cat, Packed
// ---------------------------------------------------------------------------

struct QuantBinaryParams {
  ulong numel;
  uint rank;
  uint op; // 0=add, 1=sub, 2=mul, 3=div
  uint relu;
  float a_scale;
  float b_scale;
  float inv_out_scale;
  long a_zp;
  long b_zp;
  long out_zp;
  long dims[16];
  long a_strides[16];
  long b_strides[16];
};

template <typename T>
kernel void quant_binary_kernel(
    device const T* a [[buffer(0)]],
    device const T* b [[buffer(1)]],
    device T* out [[buffer(2)]],
    constant QuantBinaryParams& p [[buffer(3)]],
    uint tid [[thread_position_in_grid]]) {
  const ulong i = ulong(tid);
  if (i >= p.numel) return;
  long rem = long(i);
  long ia = 0L;
  long ib = 0L;
  for (int d = int(p.rank) - 1; d >= 0; --d) {
    const long coord = rem % p.dims[d];
    rem /= p.dims[d];
    ia += coord * p.a_strides[d];
    ib += coord * p.b_strides[d];
  }
  const float av = float(long(a[ia]) - p.a_zp) * p.a_scale;
  const float bv = float(long(b[ib]) - p.b_zp) * p.b_scale;
  float y;
  if (p.op == 0u) y = av + bv;
  else if (p.op == 1u) y = av - bv;
  else if (p.op == 2u) y = av * bv;
  else y = av / bv;
  if (p.relu != 0u) y = fmax(y, 0.0f);
  out[i] = q_encode<T>(y, p.inv_out_scale, p.out_zp);
}

struct QuantActivationParams {
  ulong numel;
  long in_zp;
  long out_zp;
  long code_lo;
  long code_hi;
  float in_scale;
  float inv_out_scale;
  int op; // 0..9 standard Activation, 10=relu_code, 11=clip_code
  float slope;
  float alpha;
  float coeff;
  float in_coeff;
};

template <typename T>
kernel void quant_activation_kernel(
    device const T* input [[buffer(0)]],
    device T* out [[buffer(1)]],
    constant QuantActivationParams& p [[buffer(2)]],
    uint tid [[thread_position_in_grid]]) {
  const ulong i = ulong(tid);
  if (i >= p.numel) return;
  if (p.op == 10) {
    const long c = long(input[i]);
    out[i] = static_cast<T>(c < p.in_zp ? p.in_zp : c);
    return;
  }
  if (p.op == 11) {
    long c = long(input[i]);
    if (c < p.code_lo) c = p.code_lo;
    if (c > p.code_hi) c = p.code_hi;
    out[i] = static_cast<T>(c);
    return;
  }
  const float x = float(long(input[i]) - p.in_zp) * p.in_scale;
  const float y = q_eval_activation(x, p.op, p.slope, p.alpha, p.coeff, p.in_coeff);
  out[i] = q_encode<T>(y, p.inv_out_scale, p.out_zp);
}

struct QuantScalarParams {
  ulong numel;
  long delta;
  long xz;
  long yz;
  long sum_bounds;
  float multiplier;
  int mode;
  uint relu;
  uint pad0;
};

template <typename T>
kernel void quant_scalar_kernel(
    device const T* x [[buffer(0)]],
    device T* y [[buffer(1)]],
    constant QuantScalarParams& p [[buffer(2)]],
    uint tid [[thread_position_in_grid]]) {
  const ulong i = ulong(tid);
  if (i >= p.numel) return;
  long q = 0L;
  if (p.mode == 0) {
    q = long(x[i]);
  } else if (p.mode == 1) {
    q = 0L;
  } else if (p.mode == 2) {
    q = p.sum_bounds - long(x[i]);
  } else {
    T res = q_encode<T>(float(long(x[i]) - p.xz + p.delta), p.multiplier, p.yz);
    if (p.relu != 0u && long(res) < p.yz) res = static_cast<T>(p.yz);
    y[i] = res;
    return;
  }
  if (p.relu != 0u && q < p.yz) q = p.yz;
  y[i] = static_cast<T>(q);
}

struct QuantCatParams {
  ulong total;
  ulong seg_inner;
  ulong concat_inner;
  ulong offset_inner;
  long in_zp;
  long out_zp;
  float in_scale;
  float inv_out_scale;
  uint same_qparams;
  uint relu;
};

template <typename T>
kernel void quant_cat_kernel(
    device const T* src [[buffer(0)]],
    device T* dst [[buffer(1)]],
    constant QuantCatParams& p [[buffer(2)]],
    uint tid [[thread_position_in_grid]]) {
  const ulong i = ulong(tid);
  if (i >= p.total) return;
  const ulong o = i / p.seg_inner;
  const ulong k = i - o * p.seg_inner;
  const ulong d_idx = o * p.concat_inner + p.offset_inner + k;
  if (p.same_qparams != 0u) {
    long c = long(src[i]);
    if (p.relu != 0u && c < p.out_zp) c = p.out_zp;
    dst[d_idx] = static_cast<T>(c);
  } else {
    float v = float(long(src[i]) - p.in_zp) * p.in_scale;
    if (p.relu != 0u) v = fmax(v, 0.0f);
    dst[d_idx] = q_encode<T>(v, p.inv_out_scale, p.out_zp);
  }
}

struct QuantLinearParams {
  ulong total;
  ulong K;
  ulong N;
  long input_zp;
  long out_zp;
  float input_scale;
  float inv_out_scale;
};

kernel void quant_linear_qint8(
    device const char* x [[buffer(0)]],
    device const char* w [[buffer(1)]],
    device const float* w_scales [[buffer(2)]],
    device const long* w_zps [[buffer(3)]],
    device const float* bias [[buffer(4)]],
    device char* out [[buffer(5)]],
    constant QuantLinearParams& p [[buffer(6)]],
    uint tid [[thread_position_in_grid]]) {
  const ulong e = ulong(tid);
  if (e >= p.total) return;
  const ulong m = e / p.N;
  const ulong n = e - m * p.N;
  const ulong x_off = m * p.K;
  const ulong w_off = n * p.K;
  const long wzp = w_zps[n];
  long acc = 0L;
  for (ulong k = 0ul; k < p.K; ++k) {
    acc += (long(x[x_off + k]) - p.input_zp) * (long(w[w_off + k]) - wzp);
  }
  const float y = float(acc) * (p.input_scale * w_scales[n]) + bias[n];
  out[e] = q_encode<char>(y, p.inv_out_scale, p.out_zp);
}

struct QuantDynRowParams {
  ulong M;
  ulong K;
};

kernel void quant_dynamic_row_qint8(
    device const float* x [[buffer(0)]],
    device float* x_scales [[buffer(1)]],
    device long* x_zps [[buffer(2)]],
    device char* x_q [[buffer(3)]],
    constant QuantDynRowParams& p [[buffer(4)]],
    uint tid [[thread_position_in_grid]]) {
  const ulong m = ulong(tid);
  if (m >= p.M) return;
  const ulong base = m * p.K;
  float rmin = x[base];
  float rmax = rmin;
  for (ulong k = 1ul; k < p.K; ++k) {
    const float v = x[base + k];
    rmin = fmin(rmin, v);
    rmax = fmax(rmax, v);
  }
  rmin = fmin(rmin, 0.0f);
  rmax = fmax(rmax, 0.0f);
  float sc = (rmax - rmin) / 255.0f;
  if (sc <= 0.0f) sc = 0.1f;
  const long zp = long(rint(-rmin / sc)) - 128L;
  x_scales[m] = sc;
  x_zps[m] = zp;
  const float inv_sc = 1.0f / sc;
  for (ulong k = 0ul; k < p.K; ++k) {
    x_q[base + k] = q_encode<char>(x[base + k], inv_sc, zp);
  }
}

kernel void quant_linear_dynamic_qint8(
    device const char* x_q [[buffer(0)]],
    device const long* x_zps [[buffer(1)]],
    device const float* x_scales [[buffer(2)]],
    device const char* w [[buffer(3)]],
    device const float* w_scales [[buffer(4)]],
    device const long* w_zps [[buffer(5)]],
    device const float* bias [[buffer(6)]],
    device float* out [[buffer(7)]],
    constant QuantLinearParams& p [[buffer(8)]],
    uint tid [[thread_position_in_grid]]) {
  const ulong e = ulong(tid);
  if (e >= p.total) return;
  const ulong m = e / p.N;
  const ulong n = e - m * p.N;
  const ulong x_off = m * p.K;
  const ulong w_off = n * p.K;
  const long xzp = x_zps[m];
  const long wzp = w_zps[n];
  long acc = 0L;
  for (ulong k = 0ul; k < p.K; ++k) {
    acc += (long(x_q[x_off + k]) - xzp) * (long(w[w_off + k]) - wzp);
  }
  out[e] = float(acc) * (x_scales[m] * w_scales[n]) + bias[n];
}

struct QuantConvParams {
  ulong total;
  uint C;
  uint D;
  uint H;
  uint W;
  uint M;
  uint Cg;
  uint kD;
  uint kH;
  uint kW;
  uint OD;
  uint OH;
  uint OW;
  uint groups;
  int sD;
  int sH;
  int sW;
  int pD;
  int pH;
  int pW;
  int dD;
  int dH;
  int dW;
  uint has_bias;
  long in_zp;
  long w_zp;
  long out_zp;
  float prod_scale;
  float inv_out_scale;
};

kernel void quant_conv3d_qint8(
    device const char* in [[buffer(0)]],
    device const char* w [[buffer(1)]],
    device const float* bias [[buffer(2)]],
    device char* out [[buffer(3)]],
    constant QuantConvParams& p [[buffer(4)]],
    uint tid [[thread_position_in_grid]]) {
  const ulong idx = ulong(tid);
  if (idx >= p.total) return;
  const uint ow = uint(idx % ulong(p.OW));
  const uint oh = uint((idx / ulong(p.OW)) % ulong(p.OH));
  const uint od = uint((idx / ulong(p.OW * p.OH)) % ulong(p.OD));
  const uint m = uint((idx / ulong(p.OW * p.OH * p.OD)) % ulong(p.M));
  const uint n = uint(idx / ulong(p.OW * p.OH * p.OD * p.M));
  const uint per_group_out = p.M / p.groups;
  const uint g = m / per_group_out;
  long acc = 0L;
  for (uint kd = 0u; kd < p.kD; ++kd) {
    const int id = int(od) * p.sD - p.pD + int(kd) * p.dD;
    if (id < 0 || id >= int(p.D)) continue;
    for (uint kh = 0u; kh < p.kH; ++kh) {
      const int ih = int(oh) * p.sH - p.pH + int(kh) * p.dH;
      if (ih < 0 || ih >= int(p.H)) continue;
      for (uint kw = 0u; kw < p.kW; ++kw) {
        const int iw = int(ow) * p.sW - p.pW + int(kw) * p.dW;
        if (iw < 0 || iw >= int(p.W)) continue;
        for (uint c = 0u; c < p.Cg; ++c) {
          const uint in_c = g * p.Cg + c;
          const ulong i_off =
              (((ulong(n) * ulong(p.C) + ulong(in_c)) * ulong(p.D) + ulong(id)) *
                   ulong(p.H) +
               ulong(ih)) *
                  ulong(p.W) +
              ulong(iw);
          const ulong w_off =
              (((ulong(m) * ulong(p.Cg) + ulong(c)) * ulong(p.kD) + ulong(kd)) *
                   ulong(p.kH) +
               ulong(kh)) *
                  ulong(p.kW) +
              ulong(kw);
          acc += (long(in[i_off]) - p.in_zp) * (long(w[w_off]) - p.w_zp);
        }
      }
    }
  }
  float y = float(acc) * p.prod_scale;
  if (p.has_bias != 0u) y += bias[m];
  out[idx] = q_encode<char>(y, p.inv_out_scale, p.out_zp);
}

struct QuantPoolNDParams {
  ulong total;
  uint NC;
  uint D_in;
  uint H_in;
  uint W_in;
  uint D_out;
  uint H_out;
  uint W_out;
  uint kD;
  uint kH;
  uint kW;
  uint sD;
  uint sH;
  uint sW;
  uint pD;
  uint pH;
  uint pW;
  uint dD;
  uint dH;
  uint dW;
  uint mode; // 0=avg, 1=adaptive_avg, 2=max
  uint include_pad;
  int divisor_override;
  long zp;
};

template <typename T>
kernel void quant_pool_nd_kernel(
    device const T* in [[buffer(0)]],
    device T* out [[buffer(1)]],
    constant QuantPoolNDParams& p [[buffer(2)]],
    uint tid [[thread_position_in_grid]]) {
  const ulong idx = ulong(tid);
  if (idx >= p.total) return;
  const uint ow = uint(idx % ulong(p.W_out));
  const uint oh = uint((idx / ulong(p.W_out)) % ulong(p.H_out));
  const uint od = uint((idx / ulong(p.W_out * p.H_out)) % ulong(p.D_out));
  const uint nc = uint(idx / ulong(p.W_out * p.H_out * p.D_out));
  const ulong base = ulong(nc) * ulong(p.D_in) * ulong(p.H_in) * ulong(p.W_in);

  if (p.mode == 2u) {
    long best = long(q_min_code<T>());
    bool found = false;
    for (uint kd = 0u; kd < p.kD; ++kd) {
      const int id = int(od * p.sD) - int(p.pD) + int(kd * p.dD);
      if (id < 0 || id >= int(p.D_in)) continue;
      for (uint kh = 0u; kh < p.kH; ++kh) {
        const int ih = int(oh * p.sH) - int(p.pH) + int(kh * p.dH);
        if (ih < 0 || ih >= int(p.H_in)) continue;
        for (uint kw = 0u; kw < p.kW; ++kw) {
          const int iw = int(ow * p.sW) - int(p.pW) + int(kw * p.dW);
          if (iw < 0 || iw >= int(p.W_in)) continue;
          const long v = long(in[base + (ulong(id) * ulong(p.H_in) + ulong(ih)) * ulong(p.W_in) + ulong(iw)]);
          if (!found || v > best) {
            best = v;
            found = true;
          }
        }
      }
    }
    out[idx] = static_cast<T>(best);
    return;
  }

  int d0, d1, h0, h1, w0, w1;
  long pad_count = 1L;
  if (p.mode == 1u) {
    d0 = int((ulong(od) * ulong(p.D_in)) / ulong(p.D_out));
    d1 = int(((ulong(od) + 1ul) * ulong(p.D_in) + ulong(p.D_out) - 1ul) / ulong(p.D_out));
    h0 = int((ulong(oh) * ulong(p.H_in)) / ulong(p.H_out));
    h1 = int(((ulong(oh) + 1ul) * ulong(p.H_in) + ulong(p.H_out) - 1ul) / ulong(p.H_out));
    w0 = int((ulong(ow) * ulong(p.W_in)) / ulong(p.W_out));
    w1 = int(((ulong(ow) + 1ul) * ulong(p.W_in) + ulong(p.W_out) - 1ul) / ulong(p.W_out));
  } else {
    int sd0 = int(od * p.sD) - int(p.pD);
    int sh0 = int(oh * p.sH) - int(p.pH);
    int sw0 = int(ow * p.sW) - int(p.pW);
    int sd1 = min(sd0 + int(p.kD), int(p.D_in + p.pD));
    int sh1 = min(sh0 + int(p.kH), int(p.H_in + p.pH));
    int sw1 = min(sw0 + int(p.kW), int(p.W_in + p.pW));
    pad_count = long(sd1 - sd0) * long(sh1 - sh0) * long(sw1 - sw0);
    d0 = max(sd0, 0); d1 = min(sd0 + int(p.kD), int(p.D_in));
    h0 = max(sh0, 0); h1 = min(sh0 + int(p.kH), int(p.H_in));
    w0 = max(sw0, 0); w1 = min(sw0 + int(p.kW), int(p.W_in));
  }
  long sum = 0L;
  long valid = 0L;
  for (int id = d0; id < d1; ++id) {
    for (int ih = h0; ih < h1; ++ih) {
      for (int iw = w0; iw < w1; ++iw) {
        sum += long(in[base + (ulong(id) * ulong(p.H_in) + ulong(ih)) * ulong(p.W_in) + ulong(iw)]) - p.zp;
        valid += 1L;
      }
    }
  }
  const long denom = (p.divisor_override != 0)
                         ? long(p.divisor_override)
                         : ((p.mode == 1u || p.include_pad == 0u) ? valid : pad_count);
  const float avg = (denom > 0L) ? (float(sum) / float(denom)) : 0.0f;
  out[idx] = q_encode<T>(avg, 1.0f, p.zp);
}

struct QuantBatchNormParams {
  ulong total;
  ulong channels;
  ulong spatial;
  long in_zp;
  long out_zp;
  float in_scale;
  float out_scale;
  float eps;
  uint relu;
  uint pad0;
};

template <typename T>
kernel void quant_batch_norm_kernel(
    device const T* x [[buffer(0)]],
    device const float* weight [[buffer(1)]],
    device const float* bias [[buffer(2)]],
    device const float* mean [[buffer(3)]],
    device const float* var [[buffer(4)]],
    device T* out [[buffer(5)]],
    constant QuantBatchNormParams& p [[buffer(6)]],
    uint tid [[thread_position_in_grid]]) {
  const ulong i = ulong(tid);
  if (i >= p.total) return;
  const ulong c = (i / p.spatial) % p.channels;
  const float inv = 1.0f / sqrt(var[c] + p.eps);
  const float gamma = weight[c];
  const float beta = bias[c];
  const float alpha = inv * gamma * (p.in_scale / p.out_scale);
  const float shift = (beta - mean[c] * inv * gamma) / p.out_scale;
  float val = fma(alpha, float(long(x[i]) - p.in_zp), shift);
  if (p.relu != 0u) val = fmax(val, 0.0f);
  out[i] = q_encode<T>(val, 1.0f, p.out_zp);
}

struct QuantNormGroupParams {
  ulong groups;
  ulong elements;
  ulong channels;
  ulong channel_groups;
  uint affine_per_channel;
  uint has_weight;
  uint has_bias;
  float eps;
  float x_scale;
  float inv_y_scale;
  long x_zp;
  long y_zp;
};

template <typename T>
kernel void quant_norm_groups_kernel(
    device const T* x [[buffer(0)]],
    device const float* gamma [[buffer(1)]],
    device const float* beta [[buffer(2)]],
    device T* y [[buffer(3)]],
    constant QuantNormGroupParams& p [[buffer(4)]],
    uint tgid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint simd_gid [[simdgroup_index_in_threadgroup]],
    uint simd_lid [[thread_index_in_simdgroup]]) {
  const ulong g = ulong(tgid);
  if (g >= p.groups) return;
  const ulong base = g * p.elements;
  float lsum = 0.0f;
  float lsq = 0.0f;
  for (ulong k = ulong(tid); k < p.elements; k += 256ul) {
    const float v = float(long(x[base + k]) - p.x_zp);
    lsum += v;
    lsq = fma(v, v, lsq);
  }
  lsum = simd_sum(lsum);
  lsq = simd_sum(lsq);
  threadgroup float s_sum[8];
  threadgroup float s_sq[8];
  if (simd_lid == 0u) {
    s_sum[simd_gid] = lsum;
    s_sq[simd_gid] = lsq;
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (simd_gid == 0u) {
    float vs = (simd_lid < 8u) ? s_sum[simd_lid] : 0.0f;
    float vq = (simd_lid < 8u) ? s_sq[simd_lid] : 0.0f;
    vs = simd_sum(vs);
    vq = simd_sum(vq);
    if (simd_lid == 0u) {
      s_sum[0] = vs;
      s_sq[0] = vq;
    }
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  const float inv_n = 1.0f / float(p.elements);
  const float mean_c = s_sum[0] * inv_n;
  const float var_c = fmax(s_sq[0] * inv_n - mean_c * mean_c, 0.0f);
  const float scale_div_std = p.x_scale / sqrt(var_c * p.x_scale * p.x_scale + p.eps);
  const ulong c_per_g = p.channels / p.channel_groups;
  const ulong spatial = p.elements / c_per_g;
  for (ulong k = ulong(tid); k < p.elements; k += 256ul) {
    const ulong aidx = (p.affine_per_channel != 0u)
                           ? ((g % p.channel_groups) * c_per_g + (k / spatial))
                           : k;
    const float gv = (p.has_weight != 0u) ? gamma[aidx] : 1.0f;
    const float bv = (p.has_bias != 0u) ? beta[aidx] : 0.0f;
    const float code = float(long(x[base + k]) - p.x_zp);
    const float val = ((code - mean_c) * scale_div_std) * gv + bv;
    y[base + k] = q_encode<T>(val, p.inv_y_scale, p.y_zp);
  }
}

struct QuantSoftmaxParams {
  ulong num_rows;
  ulong width;
  ulong inner;
  long out_zp;
  float in_scale;
  float inv_out_scale;
};

template <typename T>
kernel void quant_softmax_kernel(
    device const T* x [[buffer(0)]],
    device T* y [[buffer(1)]],
    constant QuantSoftmaxParams& p [[buffer(2)]],
    uint tid [[thread_position_in_grid]]) {
  const ulong row = ulong(tid);
  if (row >= p.num_rows) return;
  const ulong base = (row / p.inner) * p.width * p.inner + (row % p.inner);
  long max_c = long(x[base]);
  for (ulong c = 1ul; c < p.width; ++c) {
    const long v = long(x[base + c * p.inner]);
    if (v > max_c) max_c = v;
  }
  float sum = 0.0f;
  for (ulong c = 0ul; c < p.width; ++c) {
    sum += exp(float(long(x[base + c * p.inner]) - max_c) * p.in_scale);
  }
  const float inv_sum = 1.0f / sum;
  for (ulong c = 0ul; c < p.width; ++c) {
    const float v = exp(float(long(x[base + c * p.inner]) - max_c) * p.in_scale) * inv_sum;
    y[base + c * p.inner] = q_encode<T>(v, p.inv_out_scale, p.out_zp);
  }
}

struct QuantMatmulParams {
  ulong total;
  ulong M;
  ulong N;
  ulong K;
  long az;
  long bz;
  long yz;
  float factor;
  uint batch_rank;
  long batch_dims[16];
  long a_bstrides[16];
  long b_bstrides[16];
};

template <typename T>
kernel void quant_matmul_kernel(
    device const T* a [[buffer(0)]],
    device const T* b [[buffer(1)]],
    device T* y [[buffer(2)]],
    constant QuantMatmulParams& p [[buffer(3)]],
    uint tid [[thread_position_in_grid]]) {
  const ulong i = ulong(tid);
  if (i >= p.total) return;
  const ulong col = i % p.N;
  const ulong row = (i / p.N) % p.M;
  long rem = long(i / (p.M * p.N));
  long ai = 0L;
  long bi = 0L;
  for (int d = int(p.batch_rank) - 1; d >= 0; --d) {
    const long c = rem % p.batch_dims[d];
    rem /= p.batch_dims[d];
    ai += c * p.a_bstrides[d];
    bi += c * p.b_bstrides[d];
  }
  const ulong a_off = ulong(ai) * p.M * p.K + row * p.K;
  const ulong b_off = ulong(bi) * p.K * p.N + col;
  float sum = 0.0f;
  for (ulong j = 0ul; j < p.K; ++j) {
    sum = fma(float(long(a[a_off + j]) - p.az),
              float(long(b[b_off + j * p.N]) - p.bz), sum);
  }
  y[i] = q_encode<T>(sum * p.factor, 1.0f, p.yz);
}

// _quantized_weight_prepack & _quantized_packed_run
struct QuantPackWeightParams {
  ulong N;
  ulong K;
  ulong padded_K;
};

kernel void quant_pack_weight_codes(
    device const char* weight [[buffer(0)]],
    device char* packed [[buffer(1)]],
    device long* offsets [[buffer(2)]],
    constant QuantPackWeightParams& p [[buffer(3)]],
    uint tgid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]]) {
  const ulong n = ulong(tgid);
  if (n >= p.N) return;
  long sum = 0L;
  for (ulong k = ulong(tid); k < p.padded_K; k += 256ul) {
    const char code = (k < p.K) ? weight[n * p.K + k] : char(0);
    packed[n * p.padded_K + k] = code;
    sum += long(code);
  }
  threadgroup long partial[256];
  partial[tid] = sum;
  threadgroup_barrier(mem_flags::mem_threadgroup);
  for (uint step = 128u; step > 0u; step >>= 1) {
    if (tid < step) partial[tid] += partial[tid + step];
    threadgroup_barrier(mem_flags::mem_threadgroup);
  }
  if (tid == 0u) offsets[n] = partial[0];
}

struct QuantPackedRunParams {
  ulong groups;
  ulong channels;
  ulong outputs;
  ulong rows;
  ulong spatial;
  ulong input_spatial;
  ulong kernel_elements;
  ulong K;
  ulong padded_K;
  uint rank;
  uint linear;
  int in_sz[3];
  int out_sz[3];
  int k_sz[3];
  int stride[3];
  int padding[3];
  int dilation[3];
  long xz;
  long yz;
  float xs;
  float inv_ys;
  uint has_bias;
  uint relu;
  uint activation; // 0=none, 1=leaky_relu, 2=tanh
  float neg_slope;
  uint has_residual;
  uint residual_unsigned;
  long residual_zp;
  float residual_scale;
  int shift; // 128 for QUInt8, 0 for QInt8
  uint output_float;
};

template <typename X>
kernel void quant_packed_make_columns_kernel(
    device const X* input [[buffer(0)]],
    device char* columns [[buffer(1)]],
    constant QuantPackedRunParams& p [[buffer(2)]],
    uint tid [[thread_position_in_grid]]) {
  const ulong total = p.groups * p.rows * p.padded_K;
  const ulong i = ulong(tid);
  if (i >= total) return;
  const ulong k = i % p.padded_K;
  const ulong row = (i / p.padded_K) % p.rows;
  if (k >= p.K) {
    columns[i] = char(0);
    return;
  }
  const ulong group = i / (p.padded_K * p.rows);
  ulong kp = k % p.kernel_elements;
  ulong pos = row % p.spatial;
  long index = 0L;
  long mult = 1L;
  bool inside = true;
  for (int d = int(p.rank) - 1; d >= 0; --d) {
    const long coord = long(pos % ulong(p.out_sz[d])) * long(p.stride[d]) -
                       long(p.padding[d]) +
                       long(kp % ulong(p.k_sz[d])) * long(p.dilation[d]);
    pos /= ulong(p.out_sz[d]);
    kp /= ulong(p.k_sz[d]);
    inside = inside && (coord >= 0L && coord < long(p.in_sz[d]));
    index += coord * mult;
    mult *= long(p.in_sz[d]);
  }
  const ulong ch = group * (p.channels / p.groups) + k / p.kernel_elements;
  const int code = inside
                       ? int(input[((row / p.spatial) * p.channels + ch) *
                                       p.input_spatial +
                                   ulong(index)])
                       : int(p.xz + long(p.shift));
  columns[i] = char(code - p.shift);
}

template <typename X, typename Y>
kernel void quant_packed_run_kernel(
    device const X* x_in [[buffer(0)]],
    device const char* w_packed [[buffer(1)]],
    device const long* offsets [[buffer(2)]],
    device const float* scales [[buffer(3)]],
    device const long* zps [[buffer(4)]],
    device const float* bias [[buffer(5)]],
    device const uchar* residual [[buffer(6)]],
    device Y* out [[buffer(7)]],
    constant QuantPackedRunParams& p [[buffer(8)]],
    uint tid [[thread_position_in_grid]]) {
  const ulong total = p.rows * p.outputs;
  const ulong idx = ulong(tid);
  if (idx >= total) return;
  const ulong n = idx % p.outputs;
  const ulong row = idx / p.outputs;
  const ulong n_per_g = p.outputs / p.groups;
  const ulong group = n / n_per_g;
  const ulong x_base = (p.linear != 0u)
                           ? (row * p.K)
                           : ((group * p.rows + row) * p.padded_K);
  const ulong w_base = n * p.padded_K;
  long acc = 0L;
  long row_sum = 0L;
  const int x_shift = (p.linear != 0u) ? p.shift : 0;
  for (ulong k = 0ul; k < p.K; ++k) {
    const long xv = long(x_in[x_base + k]) - long(x_shift);
    const long wv = long(w_packed[w_base + k]);
    acc += xv * wv;
    row_sum += xv;
  }
  acc = acc - p.xz * offsets[n] - zps[n] * row_sum + long(p.K) * p.xz * zps[n];
  float val = fma(float(acc), p.xs * scales[n], (p.has_bias != 0u) ? bias[n] : 0.0f);
  const ulong out_idx = (p.linear != 0u)
                            ? (row * p.outputs + n)
                            : (((row / p.spatial) * p.outputs + n) * p.spatial +
                               (row % p.spatial));
  if (p.has_residual != 0u) {
    const long rc = (p.residual_unsigned != 0u)
                        ? long(residual[out_idx])
                        : long(char(residual[out_idx]));
    val += float(rc - p.residual_zp) * p.residual_scale;
  }
  if (p.activation == 1u) {
    val = (val >= 0.0f) ? val : (val * p.neg_slope);
  } else if (p.activation == 2u) {
    val = tanh(val);
  }
  if (p.relu != 0u) val = fmax(val, 0.0f);
  if (p.output_float != 0u) {
    out[out_idx] = static_cast<Y>(val);
  } else {
    const float r = rint(val * p.inv_ys) + float(p.yz);
    const float lo = (p.shift != 0) ? 0.0f : -128.0f;
    const float clamped = fmin(lo + 255.0f, fmax(lo, r));
    out[out_idx] = static_cast<Y>(long(clamped));
  }
}

#define INSTANTIATE_QUANT_CODES(STYPE)                                         \
  template [[host_name("quant_binary_" #STYPE)]] kernel void                   \
  quant_binary_kernel<STYPE>(                                                  \
      device const STYPE* a [[buffer(0)]],                                     \
      device const STYPE* b [[buffer(1)]],                                     \
      device STYPE* out [[buffer(2)]],                                         \
      constant QuantBinaryParams& p [[buffer(3)]],                             \
      uint tid [[thread_position_in_grid]]);                                   \
  template [[host_name("quant_activation_" #STYPE)]] kernel void               \
  quant_activation_kernel<STYPE>(                                              \
      device const STYPE* input [[buffer(0)]],                                 \
      device STYPE* out [[buffer(1)]],                                         \
      constant QuantActivationParams& p [[buffer(2)]],                         \
      uint tid [[thread_position_in_grid]]);                                   \
  template [[host_name("quant_scalar_" #STYPE)]] kernel void                   \
  quant_scalar_kernel<STYPE>(                                                  \
      device const STYPE* x [[buffer(0)]],                                     \
      device STYPE* y [[buffer(1)]],                                           \
      constant QuantScalarParams& p [[buffer(2)]],                             \
      uint tid [[thread_position_in_grid]]);                                   \
  template [[host_name("quant_cat_" #STYPE)]] kernel void                      \
  quant_cat_kernel<STYPE>(                                                     \
      device const STYPE* src [[buffer(0)]],                                   \
      device STYPE* dst [[buffer(1)]],                                         \
      constant QuantCatParams& p [[buffer(2)]],                                \
      uint tid [[thread_position_in_grid]]);                                   \
  template [[host_name("quant_pool_nd_" #STYPE)]] kernel void                  \
  quant_pool_nd_kernel<STYPE>(                                                 \
      device const STYPE* in [[buffer(0)]],                                    \
      device STYPE* out [[buffer(1)]],                                         \
      constant QuantPoolNDParams& p [[buffer(2)]],                             \
      uint tid [[thread_position_in_grid]]);                                   \
  template [[host_name("quant_batch_norm_" #STYPE)]] kernel void               \
  quant_batch_norm_kernel<STYPE>(                                              \
      device const STYPE* x [[buffer(0)]],                                     \
      device const float* weight [[buffer(1)]],                                \
      device const float* bias [[buffer(2)]],                                  \
      device const float* mean [[buffer(3)]],                                  \
      device const float* var [[buffer(4)]],                                   \
      device STYPE* out [[buffer(5)]],                                         \
      constant QuantBatchNormParams& p [[buffer(6)]],                          \
      uint tid [[thread_position_in_grid]]);                                   \
  template [[host_name("quant_norm_groups_" #STYPE)]] kernel void              \
  quant_norm_groups_kernel<STYPE>(                                             \
      device const STYPE* x [[buffer(0)]],                                     \
      device const float* gamma [[buffer(1)]],                                 \
      device const float* beta [[buffer(2)]],                                  \
      device STYPE* y [[buffer(3)]],                                           \
      constant QuantNormGroupParams& p [[buffer(4)]],                          \
      uint tgid [[threadgroup_position_in_grid]],                              \
      uint tid [[thread_index_in_threadgroup]],                                \
      uint simd_gid [[simdgroup_index_in_threadgroup]],                        \
      uint simd_lid [[thread_index_in_simdgroup]]);                            \
  template [[host_name("quant_softmax_" #STYPE)]] kernel void                  \
  quant_softmax_kernel<STYPE>(                                                 \
      device const STYPE* x [[buffer(0)]],                                     \
      device STYPE* y [[buffer(1)]],                                           \
      constant QuantSoftmaxParams& p [[buffer(2)]],                            \
      uint tid [[thread_position_in_grid]]);                                   \
  template [[host_name("quant_matmul_" #STYPE)]] kernel void                   \
  quant_matmul_kernel<STYPE>(                                                  \
      device const STYPE* a [[buffer(0)]],                                     \
      device const STYPE* b [[buffer(1)]],                                     \
      device STYPE* y [[buffer(2)]],                                           \
      constant QuantMatmulParams& p [[buffer(3)]],                             \
      uint tid [[thread_position_in_grid]]);

INSTANTIATE_QUANT_CODES(char)
INSTANTIATE_QUANT_CODES(uchar)
INSTANTIATE_QUANT_CODES(int)

#define INSTANTIATE_PACKED_COLS(XTYPE)                                         \
  template [[host_name("quant_packed_make_columns_" #XTYPE)]] kernel void      \
  quant_packed_make_columns_kernel<XTYPE>(                                     \
      device const XTYPE* input [[buffer(0)]],                                 \
      device char* columns [[buffer(1)]],                                      \
      constant QuantPackedRunParams& p [[buffer(2)]],                          \
      uint tid [[thread_position_in_grid]]);

INSTANTIATE_PACKED_COLS(char)
INSTANTIATE_PACKED_COLS(uchar)

#define INSTANTIATE_PACKED_RUN(XTYPE, YTYPE)                                   \
  template [[host_name("quant_packed_run_" #XTYPE "_" #YTYPE)]] kernel void    \
  quant_packed_run_kernel<XTYPE, YTYPE>(                                       \
      device const XTYPE* x_in [[buffer(0)]],                                  \
      device const char* w_packed [[buffer(1)]],                               \
      device const long* offsets [[buffer(2)]],                                \
      device const float* scales [[buffer(3)]],                                \
      device const long* zps [[buffer(4)]],                                    \
      device const float* bias [[buffer(5)]],                                  \
      device const uchar* residual [[buffer(6)]],                              \
      device YTYPE* out [[buffer(7)]],                                         \
      constant QuantPackedRunParams& p [[buffer(8)]],                          \
      uint tid [[thread_position_in_grid]]);

INSTANTIATE_PACKED_RUN(char, char)
INSTANTIATE_PACKED_RUN(char, uchar)
INSTANTIATE_PACKED_RUN(char, float)
INSTANTIATE_PACKED_RUN(uchar, uchar)
INSTANTIATE_PACKED_RUN(uchar, float)
