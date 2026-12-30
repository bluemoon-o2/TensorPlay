// High-throughput SDPA decode kernels (short Q sequence) for Apple Silicon MPS.
//
// Features:
//   - GQA-fused multi-head tiling (G_TILE in {1, 2, 4}): reads each KV head
//     once and scores up to 4 query heads in registers simultaneously (4x less
//     KV bandwidth on Llama/Qwen/Mistral GQA models).
//   - Zero-smem, zero-barrier Split-KV Pass 1 (1 simdgroup = 32 threads per
//     split) + zero-barrier 1-simdgroup Pass 2 combine = ZERO threadgroup
//     barriers across the entire 2-pass decode!
//   - 4x packed K/V prefetching (TK=4) in compact native-width registers to
//     saturate DRAM memory-level parallelism without register spilling.
//   - Lazy O-rescaling (score <= max_score + 16.0) eliminates ~99% of running
//     accumulator rescales and second exp2 calls inside the KV loop.
//   - Vectorized coalesced loads/stores (uint2/uint4/float4) and fast::exp2
//     with folded scale*log2(e).
//   - Full support for causal masking, bool/additive masks, and softcapping.
//
// Included from Attention.metal.
#pragma once

struct SdpaDecodeParams {
  uint B;
  uint H;
  uint H_kv;
  uint L;
  uint N;
  uint gqa_factor;
  uint num_groups; // H / G_TILE
  uint num_splits;
  float scale;
  float softcap;
  uint kv_aligned;
  uint pad0;
  ulong q_strides[3];    // (B, H, L)
  ulong k_strides[3];    // (B, H_kv, S)
  ulong v_strides[3];    // (B, H_kv, S)
  ulong mask_strides[4]; // (B, H, L, S)
};

namespace sdpa_decode_detail {

constant constexpr float kDecodeLog2E = 1.44269504088896340736f;

inline bool mask_is_true(bool v) {
  return v;
}
template <typename U>
inline bool mask_is_true(U v) {
  return static_cast<float>(v) != 0.0f;
}

inline float mask_to_float(bool v) {
  return v ? 1.0f : 0.0f;
}
template <typename U>
inline float mask_to_float(U v) {
  return static_cast<float>(v);
}

template <typename T>
inline float4 load4_f32(const device T* ptr, bool aligned) {
  (void)aligned;
  return float4(float(ptr[0]), float(ptr[1]), float(ptr[2]), float(ptr[3]));
}

template <>
inline float4 load4_f32<float>(const device float* ptr, bool aligned) {
  if (aligned) {
    return *reinterpret_cast<const device float4*>(ptr);
  }
  return float4(ptr[0], ptr[1], ptr[2], ptr[3]);
}

template <>
inline float4 load4_f32<half>(const device half* ptr, bool aligned) {
  if (aligned) {
    const uint2 raw = *reinterpret_cast<const device uint2*>(ptr);
    const half2 h0 = as_type<half2>(raw.x);
    const half2 h1 = as_type<half2>(raw.y);
    return float4(float(h0.x), float(h0.y), float(h1.x), float(h1.y));
  }
  return float4(float(ptr[0]), float(ptr[1]), float(ptr[2]), float(ptr[3]));
}

template <>
inline float4 load4_f32<bfloat>(const device bfloat* ptr, bool aligned) {
  if (aligned) {
    const uint2 raw = *reinterpret_cast<const device uint2*>(ptr);
    return float4(as_type<float>(raw.x << 16u),
                  as_type<float>(raw.x & 0xFFFF0000u),
                  as_type<float>(raw.y << 16u),
                  as_type<float>(raw.y & 0xFFFF0000u));
  }
  return float4(float(ptr[0]), float(ptr[1]), float(ptr[2]), float(ptr[3]));
}

template <typename T>
inline float2 load2_f32(const device T* ptr, bool aligned) {
  (void)aligned;
  return float2(float(ptr[0]), float(ptr[1]));
}

template <>
inline float2 load2_f32<float>(const device float* ptr, bool aligned) {
  if (aligned) {
    return *reinterpret_cast<const device float2*>(ptr);
  }
  return float2(ptr[0], ptr[1]);
}

template <>
inline float2 load2_f32<half>(const device half* ptr, bool aligned) {
  if (aligned) {
    const uint raw = *reinterpret_cast<const device uint*>(ptr);
    const half2 h0 = as_type<half2>(raw);
    return float2(float(h0.x), float(h0.y));
  }
  return float2(float(ptr[0]), float(ptr[1]));
}

template <>
inline float2 load2_f32<bfloat>(const device bfloat* ptr, bool aligned) {
  if (aligned) {
    const uint raw = *reinterpret_cast<const device uint*>(ptr);
    return float2(as_type<float>(raw << 16u),
                  as_type<float>(raw & 0xFFFF0000u));
  }
  return float2(float(ptr[0]), float(ptr[1]));
}

// Compact packed prefetch chunk (keeps 4x prefetched K/V in native-width
// registers: 8B/token for D=128 bf16/fp16 instead of 16B FP32).
template <typename T, int ELEMS>
struct PackedChunk {
  T v[ELEMS];
};

template <typename T, int ELEMS>
struct PackedIO {
  static inline PackedChunk<T, ELEMS> load(const device T* ptr, bool aligned) {
    (void)aligned;
    PackedChunk<T, ELEMS> out;
    #pragma unroll
    for (int i = 0; i < ELEMS; ++i) {
      out.v[i] = ptr[i];
    }
    return out;
  }
  static inline void unpack(const thread PackedChunk<T, ELEMS>& src,
                            thread float (&dst)[ELEMS]) {
    #pragma unroll
    for (int i = 0; i < ELEMS; ++i) {
      dst[i] = float(src.v[i]);
    }
  }
};

template <typename T>
struct PackedIO<T, 2> {
  static inline PackedChunk<T, 2> load(const device T* ptr, bool aligned) {
    PackedChunk<T, 2> out;
    if (aligned) {
      using V2 = p10::metal::vec2type_t<T>;
      const V2 vec = *reinterpret_cast<const device V2*>(ptr);
      out.v[0] = vec[0];
      out.v[1] = vec[1];
    } else {
      out.v[0] = ptr[0];
      out.v[1] = ptr[1];
    }
    return out;
  }
  static inline void unpack(const thread PackedChunk<T, 2>& src,
                            thread float (&dst)[2]) {
    dst[0] = float(src.v[0]);
    dst[1] = float(src.v[1]);
  }
};

template <typename T>
struct PackedIO<T, 4> {
  static inline PackedChunk<T, 4> load(const device T* ptr, bool aligned) {
    PackedChunk<T, 4> out;
    if (aligned) {
      using V4 = p10::metal::vec4type_t<T>;
      const V4 vec = *reinterpret_cast<const device V4*>(ptr);
      out.v[0] = vec[0];
      out.v[1] = vec[1];
      out.v[2] = vec[2];
      out.v[3] = vec[3];
    } else {
      out.v[0] = ptr[0];
      out.v[1] = ptr[1];
      out.v[2] = ptr[2];
      out.v[3] = ptr[3];
    }
    return out;
  }
  static inline void unpack(const thread PackedChunk<T, 4>& src,
                            thread float (&dst)[4]) {
    dst[0] = float(src.v[0]);
    dst[1] = float(src.v[1]);
    dst[2] = float(src.v[2]);
    dst[3] = float(src.v[3]);
  }
};

template <typename T>
struct PackedIO<T, 8> {
  static inline PackedChunk<T, 8> load(const device T* ptr, bool aligned) {
    PackedChunk<T, 8> out;
    if (aligned) {
      using V4 = p10::metal::vec4type_t<T>;
      const V4 a = *reinterpret_cast<const device V4*>(ptr);
      const V4 b = *reinterpret_cast<const device V4*>(ptr + 4);
      out.v[0] = a[0];
      out.v[1] = a[1];
      out.v[2] = a[2];
      out.v[3] = a[3];
      out.v[4] = b[0];
      out.v[5] = b[1];
      out.v[6] = b[2];
      out.v[7] = b[3];
    } else {
      #pragma unroll
      for (int i = 0; i < 8; ++i) {
        out.v[i] = ptr[i];
      }
    }
    return out;
  }
  static inline void unpack(const thread PackedChunk<T, 8>& src,
                            thread float (&dst)[8]) {
    #pragma unroll
    for (int i = 0; i < 8; ++i) {
      dst[i] = float(src.v[i]);
    }
  }
};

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
  const uint u0 = as_type<uint>(half2(static_cast<half>(v.x), static_cast<half>(v.y)));
  const uint u1 = as_type<uint>(half2(static_cast<half>(v.z), static_cast<half>(v.w)));
  *reinterpret_cast<device uint2*>(ptr) = uint2(u0, u1);
}

template <>
inline void store4_f32<bfloat>(device bfloat* ptr, float4 v) {
  const uint u0 = uint(as_type<ushort>(static_cast<bfloat>(v.x))) |
                  (uint(as_type<ushort>(static_cast<bfloat>(v.y))) << 16u);
  const uint u1 = uint(as_type<ushort>(static_cast<bfloat>(v.z))) |
                  (uint(as_type<ushort>(static_cast<bfloat>(v.w))) << 16u);
  *reinterpret_cast<device uint2*>(ptr) = uint2(u0, u1);
}

template <typename T>
inline void store2_f32(device T* ptr, float2 v) {
  ptr[0] = static_cast<T>(v.x);
  ptr[1] = static_cast<T>(v.y);
}

template <>
inline void store2_f32<float>(device float* ptr, float2 v) {
  *reinterpret_cast<device float2*>(ptr) = v;
}

template <>
inline void store2_f32<half>(device half* ptr, float2 v) {
  *reinterpret_cast<device uint*>(ptr) =
      as_type<uint>(half2(static_cast<half>(v.x), static_cast<half>(v.y)));
}

template <>
inline void store2_f32<bfloat>(device bfloat* ptr, float2 v) {
  *reinterpret_cast<device uint*>(ptr) =
      uint(as_type<ushort>(static_cast<bfloat>(v.x))) |
      (uint(as_type<ushort>(static_cast<bfloat>(v.y))) << 16u);
}

template <typename T, int ELEMS>
struct ChunkIO {
  static inline void load(const device T* ptr, thread float (&dst)[ELEMS], bool aligned) {
    (void)aligned;
    #pragma unroll
    for (int i = 0; i < ELEMS; ++i) {
      dst[i] = float(ptr[i]);
    }
  }
  static inline void store(device T* ptr, const thread float (&src)[ELEMS]) {
    #pragma unroll
    for (int i = 0; i < ELEMS; ++i) {
      ptr[i] = static_cast<T>(src[i]);
    }
  }
};

template <typename T>
struct ChunkIO<T, 2> {
  static inline void load(const device T* ptr, thread float (&dst)[2], bool aligned) {
    const float2 v = load2_f32<T>(ptr, aligned);
    dst[0] = v.x;
    dst[1] = v.y;
  }
  static inline void store(device T* ptr, const thread float (&src)[2]) {
    store2_f32<T>(ptr, float2(src[0], src[1]));
  }
};

template <typename T>
struct ChunkIO<T, 4> {
  static inline void load(const device T* ptr, thread float (&dst)[4], bool aligned) {
    const float4 v = load4_f32<T>(ptr, aligned);
    dst[0] = v.x;
    dst[1] = v.y;
    dst[2] = v.z;
    dst[3] = v.w;
  }
  static inline void store(device T* ptr, const thread float (&src)[4]) {
    store4_f32<T>(ptr, float4(src[0], src[1], src[2], src[3]));
  }
};

template <typename T>
struct ChunkIO<T, 8> {
  static inline void load(const device T* ptr, thread float (&dst)[8], bool aligned) {
    const float4 v0 = load4_f32<T>(ptr, aligned);
    const float4 v1 = load4_f32<T>(ptr + 4, aligned);
    dst[0] = v0.x;
    dst[1] = v0.y;
    dst[2] = v0.z;
    dst[3] = v0.w;
    dst[4] = v1.x;
    dst[5] = v1.y;
    dst[6] = v1.z;
    dst[7] = v1.w;
  }
  static inline void store(device T* ptr, const thread float (&src)[8]) {
    store4_f32<T>(ptr, float4(src[0], src[1], src[2], src[3]));
    store4_f32<T>(ptr + 4, float4(src[4], src[5], src[6], src[7]));
  }
};

template <typename T, int ELEMS>
inline void load_chunk(const device T* ptr, thread float (&dst)[ELEMS], bool aligned) {
  ChunkIO<T, ELEMS>::load(ptr, dst, aligned);
}

template <typename T, int ELEMS>
inline void store_chunk(device T* ptr, const thread float (&src)[ELEMS]) {
  ChunkIO<T, ELEMS>::store(ptr, src);
}

template <int ELEMS>
inline float dot_chunk(const thread float (&a)[ELEMS], const thread float (&b)[ELEMS]) {
  float acc = 0.0f;
  #pragma unroll
  for (int i = 0; i < ELEMS; ++i) {
    acc = fma(a[i], b[i], acc);
  }
  return acc;
}

// Lazy O-rescaling update in log2 domain: skips rescaling O and sum_exp
// whenever score <= max_score + 16.0 (2^16 = 65536 stays exact in FP32).
template <int ELEMS>
inline void update_online_lazy(
    thread float& max_score,
    thread float& sum_exp,
    thread float (&o)[ELEMS],
    float score,
    const thread float (&v)[ELEMS]) {
  if (score <= max_score + 16.0f) {
    if (max_score != -INFINITY) {
      const float weight = fast::exp2(score - max_score);
      sum_exp += weight;
      #pragma unroll
      for (int i = 0; i < ELEMS; ++i) {
        o[i] = fma(weight, v[i], o[i]);
      }
    }
  } else if (score == score && max_score == max_score) {
    const float factor = (max_score == -INFINITY) ? 0.0f : fast::exp2(max_score - score);
    max_score = score;
    sum_exp = fma(sum_exp, factor, 1.0f);
    #pragma unroll
    for (int i = 0; i < ELEMS; ++i) {
      o[i] = fma(o[i], factor, v[i]);
    }
  } else {
    max_score = NAN;
    sum_exp = NAN;
    #pragma unroll
    for (int i = 0; i < ELEMS; ++i) {
      o[i] = NAN;
    }
  }
}

} // namespace sdpa_decode_detail

// ---------------------------------------------------------------------------
// 1-pass GQA-fused Decode Attention (BN = 8 simdgroups = 256 threads, 1 barrier)
// Used for short KV (S < 128) or high batch*groups*L.
// ---------------------------------------------------------------------------
template <
    typename T,
    int D,
    int G_TILE,
    bool IS_CAUSAL = false,
    bool HAS_MASK = false,
    typename MaskType = float>
[[kernel, max_total_threads_per_threadgroup(256)]] void sdpa_decode_1pass(
    const device T* Q [[buffer(0)]],
    const device T* K [[buffer(1)]],
    const device T* V [[buffer(2)]],
    device T* out [[buffer(3)]],
    const device MaskType* mask [[buffer(4)]],
    constant SdpaDecodeParams& p [[buffer(5)]],
    uint3 tid [[threadgroup_position_in_grid]],
    uint simd_gid [[simdgroup_index_in_threadgroup]],
    uint simd_lid [[thread_index_in_simdgroup]]) {
  constexpr uint BN = 8u;
  constexpr int ELEMS = D / 32;
  constexpr bool is_bool_mask = HAS_MASK && is_same_v<MaskType, bool>;
  constexpr bool is_additive_mask = HAS_MASK && !is_bool_mask;

  const uint bg = tid.x;
  const uint q_seq_idx = tid.y;
  const uint batch_idx = bg / p.num_groups;
  const uint group_idx = bg - batch_idx * p.num_groups;
  if (batch_idx >= p.B || q_seq_idx >= p.L) {
    return;
  }

  const uint head_base = group_idx * uint(G_TILE);
  const uint kv_head_idx = head_base / p.gqa_factor;
  const uint lane_off = simd_lid * uint(ELEMS);
  const bool aligned = (p.kv_aligned != 0u);
  const bool use_softcap = (p.softcap > 0.0f);
  const float q_scale = use_softcap
      ? (p.scale / p.softcap)
      : (p.scale * sdpa_decode_detail::kDecodeLog2E);
  const float cap_log2 = p.softcap * sdpa_decode_detail::kDecodeLog2E;

  thread float q_reg[G_TILE][ELEMS];
  thread float o_reg[G_TILE][ELEMS];
  thread float max_score[G_TILE];
  thread float sum_exp[G_TILE];

  const ulong q_batch_seq =
      ulong(batch_idx) * p.q_strides[0] + ulong(q_seq_idx) * p.q_strides[2] + lane_off;
  #pragma unroll
  for (int g = 0; g < G_TILE; ++g) {
    const device T* q_ptr = Q + q_batch_seq + ulong(head_base + uint(g)) * p.q_strides[1];
    sdpa_decode_detail::load_chunk<T, ELEMS>(q_ptr, q_reg[g], aligned);
    #pragma unroll
    for (int e = 0; e < ELEMS; ++e) {
      q_reg[g][e] *= q_scale;
      o_reg[g][e] = 0.0f;
    }
    max_score[g] = -INFINITY;
    sum_exp[g] = 0.0f;
  }

  const uint eff_N = IS_CAUSAL ? min(p.N, q_seq_idx + 1u) : p.N;
  const ulong k_base =
      ulong(batch_idx) * p.k_strides[0] + ulong(kv_head_idx) * p.k_strides[1] + lane_off;
  const ulong v_base =
      ulong(batch_idx) * p.v_strides[0] + ulong(kv_head_idx) * p.v_strides[1] + lane_off;
  const ulong k_s = p.k_strides[2];
  const ulong v_s = p.v_strides[2];

  if IF_CONSTEXPR (!HAS_MASK) {
    uint k_idx = simd_gid;
    for (; k_idx + BN < eff_N; k_idx += 2u * BN) {
      const uint k_idx1 = k_idx + BN;
      thread float k0[ELEMS], k1[ELEMS];
      sdpa_decode_detail::load_chunk<T, ELEMS>(K + k_base + ulong(k_idx) * k_s, k0, aligned);
      sdpa_decode_detail::load_chunk<T, ELEMS>(K + k_base + ulong(k_idx1) * k_s, k1, aligned);

      thread float s0[G_TILE], s1[G_TILE];
      #pragma unroll
      for (int g = 0; g < G_TILE; ++g) {
        float sc0 = simd_sum(sdpa_decode_detail::dot_chunk<ELEMS>(q_reg[g], k0));
        float sc1 = simd_sum(sdpa_decode_detail::dot_chunk<ELEMS>(q_reg[g], k1));
        if (use_softcap) {
          sc0 = metal::tanh(metal::clamp(sc0, -10.0f, 10.0f)) * cap_log2;
          sc1 = metal::tanh(metal::clamp(sc1, -10.0f, 10.0f)) * cap_log2;
        }
        s0[g] = sc0;
        s1[g] = sc1;
      }

      thread float v0[ELEMS], v1[ELEMS];
      sdpa_decode_detail::load_chunk<T, ELEMS>(V + v_base + ulong(k_idx) * v_s, v0, aligned);
      sdpa_decode_detail::load_chunk<T, ELEMS>(V + v_base + ulong(k_idx1) * v_s, v1, aligned);

      #pragma unroll
      for (int g = 0; g < G_TILE; ++g) {
        sdpa_decode_detail::update_online_lazy<ELEMS>(max_score[g], sum_exp[g], o_reg[g], s0[g], v0);
        sdpa_decode_detail::update_online_lazy<ELEMS>(max_score[g], sum_exp[g], o_reg[g], s1[g], v1);
      }
    }
    if (k_idx < eff_N) {
      thread float k0[ELEMS];
      sdpa_decode_detail::load_chunk<T, ELEMS>(K + k_base + ulong(k_idx) * k_s, k0, aligned);
      thread float s0[G_TILE];
      #pragma unroll
      for (int g = 0; g < G_TILE; ++g) {
        float sc0 = simd_sum(sdpa_decode_detail::dot_chunk<ELEMS>(q_reg[g], k0));
        if (use_softcap) {
          sc0 = metal::tanh(metal::clamp(sc0, -10.0f, 10.0f)) * cap_log2;
        }
        s0[g] = sc0;
      }
      thread float v0[ELEMS];
      sdpa_decode_detail::load_chunk<T, ELEMS>(V + v_base + ulong(k_idx) * v_s, v0, aligned);
      #pragma unroll
      for (int g = 0; g < G_TILE; ++g) {
        sdpa_decode_detail::update_online_lazy<ELEMS>(max_score[g], sum_exp[g], o_reg[g], s0[g], v0);
      }
    }
  } else {
    const ulong m_base =
        ulong(batch_idx) * p.mask_strides[0] +
        ulong(head_base) * p.mask_strides[1] +
        ulong(q_seq_idx) * p.mask_strides[2];
    const ulong m_s = p.mask_strides[3];
    for (uint k_idx = simd_gid; k_idx < eff_N; k_idx += BN) {
      const MaskType mval = mask[m_base + ulong(k_idx) * m_s];
      if IF_CONSTEXPR (is_bool_mask) {
        if (!sdpa_decode_detail::mask_is_true(mval)) {
          continue;
        }
      }
      thread float k0[ELEMS];
      sdpa_decode_detail::load_chunk<T, ELEMS>(K + k_base + ulong(k_idx) * k_s, k0, aligned);
      float sc0 = simd_sum(sdpa_decode_detail::dot_chunk<ELEMS>(q_reg[0], k0));
      if (use_softcap) {
        sc0 = metal::tanh(metal::clamp(sc0, -10.0f, 10.0f)) * cap_log2;
      }
      if IF_CONSTEXPR (is_additive_mask) {
        sc0 += sdpa_decode_detail::mask_to_float(mval) * sdpa_decode_detail::kDecodeLog2E;
      }
      thread float v0[ELEMS];
      sdpa_decode_detail::load_chunk<T, ELEMS>(V + v_base + ulong(k_idx) * v_s, v0, aligned);
      sdpa_decode_detail::update_online_lazy<ELEMS>(max_score[0], sum_exp[0], o_reg[0], sc0, v0);
    }
  }

  threadgroup float smem_m[G_TILE][BN];
  threadgroup float smem_l[G_TILE][BN];
  threadgroup float smem_o[G_TILE][BN][D];

  #pragma unroll
  for (int g = 0; g < G_TILE; ++g) {
    if (simd_lid == 0u) {
      smem_m[g][simd_gid] = max_score[g];
      smem_l[g][simd_gid] = sum_exp[g];
    }
    #pragma unroll
    for (int e = 0; e < ELEMS; ++e) {
      smem_o[g][simd_gid][lane_off + uint(e)] = o_reg[g][e];
    }
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);

  if (simd_gid < uint(G_TILE)) {
    const uint g = simd_gid;
    float g_max = -INFINITY;
    #pragma unroll
    for (uint s = 0u; s < BN; ++s) {
      g_max = p10::metal::max(g_max, smem_m[g][s]);
    }
    float w[BN];
    float g_sum = 0.0f;
    #pragma unroll
    for (uint s = 0u; s < BN; ++s) {
      const float ms = smem_m[g][s];
      w[s] = (g_max == -INFINITY || ms == -INFINITY) ? 0.0f : fast::exp2(ms - g_max);
      g_sum = fma(smem_l[g][s], w[s], g_sum);
    }
    const float inv_sum = (g_sum > 0.0f) ? (1.0f / g_sum) : 0.0f;
    thread float res[ELEMS];
    #pragma unroll
    for (int e = 0; e < ELEMS; ++e) {
      float acc = 0.0f;
      #pragma unroll
      for (uint s = 0u; s < BN; ++s) {
        acc = fma(smem_o[g][s][lane_off + uint(e)], w[s], acc);
      }
      res[e] = acc * inv_sum;
    }
    const ulong bh_l = ulong(batch_idx * p.H + head_base + g) * p.L + q_seq_idx;
    sdpa_decode_detail::store_chunk<T, ELEMS>(out + bh_l * ulong(D) + lane_off, res);
  }
}

// ---------------------------------------------------------------------------
// 2-pass Split-KV Decode Pass 1: ZERO threadgroup memory, ZERO barriers!
// 1 simdgroup (32 threads) per (batch, head_group, q_seq, split) with TK=4
// packed K/V prefetching and lazy O-rescaling.
// ---------------------------------------------------------------------------
template <
    typename T,
    int D,
    int G_TILE,
    bool IS_CAUSAL = false,
    bool HAS_MASK = false,
    typename MaskType = float>
[[kernel, max_total_threads_per_threadgroup(32)]] void sdpa_decode_split1(
    const device T* Q [[buffer(0)]],
    const device T* K [[buffer(1)]],
    const device T* V [[buffer(2)]],
    device float* O_part [[buffer(3)]],
    device float* L_part [[buffer(4)]],
    device float* M_part [[buffer(5)]],
    const device MaskType* mask [[buffer(6)]],
    constant SdpaDecodeParams& p [[buffer(7)]],
    uint3 tid [[threadgroup_position_in_grid]],
    uint simd_lid [[thread_index_in_simdgroup]]) {
  constexpr int ELEMS = D / 32;
  constexpr int TK = (D <= 128 && G_TILE <= 4) ? 4 : 2;
  constexpr bool is_bool_mask = HAS_MASK && is_same_v<MaskType, bool>;
  constexpr bool is_additive_mask = HAS_MASK && !is_bool_mask;

  const uint bg = tid.x;
  const uint q_seq_idx = tid.y;
  const uint split_idx = tid.z;
  const uint batch_idx = bg / p.num_groups;
  const uint group_idx = bg - batch_idx * p.num_groups;
  if (batch_idx >= p.B || q_seq_idx >= p.L || split_idx >= p.num_splits) {
    return;
  }

  const uint head_base = group_idx * uint(G_TILE);
  const uint kv_head_idx = head_base / p.gqa_factor;
  const uint lane_off = simd_lid * uint(ELEMS);

  const uint eff_N = IS_CAUSAL ? min(p.N, q_seq_idx + 1u) : p.N;
  const uint chunk = (eff_N + p.num_splits - 1u) / p.num_splits;
  const uint s_lo = split_idx * chunk;
  const uint s_hi = min(eff_N, s_lo + chunk);

  if (s_lo >= s_hi) {
    thread float zeros[ELEMS];
    #pragma unroll
    for (int e = 0; e < ELEMS; ++e) {
      zeros[e] = 0.0f;
    }
    #pragma unroll
    for (int g = 0; g < G_TILE; ++g) {
      const ulong bh_l = ulong(batch_idx * p.H + head_base + uint(g)) * p.L + q_seq_idx;
      const ulong slot = bh_l * ulong(p.num_splits) + split_idx;
      sdpa_decode_detail::store_chunk<float, ELEMS>(
          O_part + slot * ulong(D) + lane_off, zeros);
      if (simd_lid == 0u) {
        L_part[slot] = 0.0f;
        M_part[slot] = -INFINITY;
      }
    }
    return;
  }

  const bool aligned = (p.kv_aligned != 0u);
  const bool use_softcap = (p.softcap > 0.0f);
  const float q_scale = use_softcap
      ? (p.scale / p.softcap)
      : (p.scale * sdpa_decode_detail::kDecodeLog2E);
  const float cap_log2 = p.softcap * sdpa_decode_detail::kDecodeLog2E;

  thread float q_reg[G_TILE][ELEMS];
  thread float o_reg[G_TILE][ELEMS];
  thread float max_score[G_TILE];
  thread float sum_exp[G_TILE];

  const ulong q_batch_seq =
      ulong(batch_idx) * p.q_strides[0] + ulong(q_seq_idx) * p.q_strides[2] + lane_off;
  #pragma unroll
  for (int g = 0; g < G_TILE; ++g) {
    const device T* q_ptr = Q + q_batch_seq + ulong(head_base + uint(g)) * p.q_strides[1];
    sdpa_decode_detail::load_chunk<T, ELEMS>(q_ptr, q_reg[g], aligned);
    #pragma unroll
    for (int e = 0; e < ELEMS; ++e) {
      q_reg[g][e] *= q_scale;
      o_reg[g][e] = 0.0f;
    }
    max_score[g] = -INFINITY;
    sum_exp[g] = 0.0f;
  }

  const ulong k_base =
      ulong(batch_idx) * p.k_strides[0] + ulong(kv_head_idx) * p.k_strides[1] + lane_off;
  const ulong v_base =
      ulong(batch_idx) * p.v_strides[0] + ulong(kv_head_idx) * p.v_strides[1] + lane_off;
  const ulong k_s = p.k_strides[2];
  const ulong v_s = p.v_strides[2];

  if IF_CONSTEXPR (!HAS_MASK) {
    uint k_idx = s_lo;
    // Prefetch TK packed K and V vectors upfront to overlap DRAM latency.
    for (; k_idx + uint(TK) <= s_hi; k_idx += uint(TK)) {
      sdpa_decode_detail::PackedChunk<T, ELEMS> kp[TK];
      sdpa_decode_detail::PackedChunk<T, ELEMS> vp[TK];
      #pragma unroll
      for (int t = 0; t < TK; ++t) {
        kp[t] = sdpa_decode_detail::PackedIO<T, ELEMS>::load(
            K + k_base + ulong(k_idx + uint(t)) * k_s, aligned);
      }
      #pragma unroll
      for (int t = 0; t < TK; ++t) {
        vp[t] = sdpa_decode_detail::PackedIO<T, ELEMS>::load(
            V + v_base + ulong(k_idx + uint(t)) * v_s, aligned);
      }
      #pragma unroll
      for (int t = 0; t < TK; ++t) {
        thread float kf[ELEMS];
        thread float vf[ELEMS];
        sdpa_decode_detail::PackedIO<T, ELEMS>::unpack(kp[t], kf);
        sdpa_decode_detail::PackedIO<T, ELEMS>::unpack(vp[t], vf);
        #pragma unroll
        for (int g = 0; g < G_TILE; ++g) {
          float sc = simd_sum(sdpa_decode_detail::dot_chunk<ELEMS>(q_reg[g], kf));
          if (use_softcap) {
            sc = metal::tanh(metal::clamp(sc, -10.0f, 10.0f)) * cap_log2;
          }
          sdpa_decode_detail::update_online_lazy<ELEMS>(
              max_score[g], sum_exp[g], o_reg[g], sc, vf);
        }
      }
    }
    for (; k_idx < s_hi; ++k_idx) {
      thread float kf[ELEMS];
      thread float vf[ELEMS];
      sdpa_decode_detail::load_chunk<T, ELEMS>(K + k_base + ulong(k_idx) * k_s, kf, aligned);
      sdpa_decode_detail::load_chunk<T, ELEMS>(V + v_base + ulong(k_idx) * v_s, vf, aligned);
      #pragma unroll
      for (int g = 0; g < G_TILE; ++g) {
        float sc = simd_sum(sdpa_decode_detail::dot_chunk<ELEMS>(q_reg[g], kf));
        if (use_softcap) {
          sc = metal::tanh(metal::clamp(sc, -10.0f, 10.0f)) * cap_log2;
        }
        sdpa_decode_detail::update_online_lazy<ELEMS>(
            max_score[g], sum_exp[g], o_reg[g], sc, vf);
      }
    }
  } else {
    const ulong m_base =
        ulong(batch_idx) * p.mask_strides[0] +
        ulong(head_base) * p.mask_strides[1] +
        ulong(q_seq_idx) * p.mask_strides[2];
    const ulong m_s = p.mask_strides[3];
    for (uint k_idx = s_lo; k_idx < s_hi; ++k_idx) {
      const MaskType mval = mask[m_base + ulong(k_idx) * m_s];
      if IF_CONSTEXPR (is_bool_mask) {
        if (!sdpa_decode_detail::mask_is_true(mval)) {
          continue;
        }
      }
      thread float kf[ELEMS];
      sdpa_decode_detail::load_chunk<T, ELEMS>(K + k_base + ulong(k_idx) * k_s, kf, aligned);
      float sc = simd_sum(sdpa_decode_detail::dot_chunk<ELEMS>(q_reg[0], kf));
      if (use_softcap) {
        sc = metal::tanh(metal::clamp(sc, -10.0f, 10.0f)) * cap_log2;
      }
      if IF_CONSTEXPR (is_additive_mask) {
        sc += sdpa_decode_detail::mask_to_float(mval) * sdpa_decode_detail::kDecodeLog2E;
      }
      thread float vf[ELEMS];
      sdpa_decode_detail::load_chunk<T, ELEMS>(V + v_base + ulong(k_idx) * v_s, vf, aligned);
      sdpa_decode_detail::update_online_lazy<ELEMS>(
          max_score[0], sum_exp[0], o_reg[0], sc, vf);
    }
  }

  // Zero-barrier direct register store to partial buffers.
  #pragma unroll
  for (int g = 0; g < G_TILE; ++g) {
    const ulong bh_l = ulong(batch_idx * p.H + head_base + uint(g)) * p.L + q_seq_idx;
    const ulong slot = bh_l * ulong(p.num_splits) + split_idx;
    sdpa_decode_detail::store_chunk<float, ELEMS>(
        O_part + slot * ulong(D) + lane_off, o_reg[g]);
    if (simd_lid == 0u) {
      L_part[slot] = sum_exp[g];
      M_part[slot] = max_score[g];
    }
  }
}

// ---------------------------------------------------------------------------
// 2-pass Split-KV Decode Pass 2: 1 simdgroup (32 threads) per (b, h, q_seq),
// zero threadgroup barriers, zero threadgroup memory, vectorized L2 combine.
// ---------------------------------------------------------------------------
template <typename T, int D>
[[kernel, max_total_threads_per_threadgroup(32)]] void sdpa_decode_split2(
    const device float* O_part [[buffer(0)]],
    const device float* L_part [[buffer(1)]],
    const device float* M_part [[buffer(2)]],
    device T* out [[buffer(3)]],
    constant SdpaDecodeParams& p [[buffer(4)]],
    uint3 tid [[threadgroup_position_in_grid]],
    uint simd_lid [[thread_index_in_simdgroup]]) {
  constexpr int ELEMS = D / 32;

  const uint bh = tid.x;
  const uint q_seq_idx = tid.y;
  if (bh >= p.B * p.H || q_seq_idx >= p.L) {
    return;
  }

  const uint S = p.num_splits;
  const ulong bh_l = ulong(bh) * p.L + q_seq_idx;
  const ulong base_slot = bh_l * ulong(S);
  const uint lane_off = simd_lid * uint(ELEMS);

  const float ms = (simd_lid < S) ? M_part[base_slot + simd_lid] : -INFINITY;
  const float ls = (simd_lid < S) ? L_part[base_slot + simd_lid] : 0.0f;
  float g_max = simd_max(ms);
  if (simd_any(ms != ms)) {
    g_max = NAN;
  }
  const float w_lane = (simd_lid < S && g_max != -INFINITY && ms != -INFINITY)
      ? fast::exp2(ms - g_max)
      : 0.0f;
  const float g_sum = simd_sum(ls * w_lane);
  const float inv_sum = (g_sum > 0.0f) ? (1.0f / g_sum) : 0.0f;

  thread float acc[ELEMS];
  #pragma unroll
  for (int e = 0; e < ELEMS; ++e) {
    acc[e] = 0.0f;
  }

  for (uint s = 0u; s < S; ++s) {
    const float ws = simd_shuffle(w_lane, ushort(s));
    if (ws > 0.0f || ws != ws) {
      thread float part[ELEMS];
      sdpa_decode_detail::load_chunk<float, ELEMS>(
          O_part + (base_slot + s) * ulong(D) + lane_off, part, true);
      #pragma unroll
      for (int e = 0; e < ELEMS; ++e) {
        acc[e] = fma(part[e], ws, acc[e]);
      }
    }
  }

  #pragma unroll
  for (int e = 0; e < ELEMS; ++e) {
    acc[e] *= inv_sum;
  }
  sdpa_decode_detail::store_chunk<T, ELEMS>(out + bh_l * ulong(D) + lane_off, acc);
}

// ---------------------------------------------------------------------------
// Explicit template instantiations (zero duplicates)
// ---------------------------------------------------------------------------

#define INSTANTIATE_DECODE_1PASS_ONE(DTYPE, DIM, GTILE, CAUSAL, HAS_MASK, MASK_TYPE, SUFFIX) \
  template [[host_name("sdpa_decode_1pass_" #DTYPE "_d" #DIM "_g" #GTILE SUFFIX)]]           \
  kernel void sdpa_decode_1pass<DTYPE, DIM, GTILE, CAUSAL, HAS_MASK, MASK_TYPE>(             \
      const device DTYPE* Q [[buffer(0)]],                                                   \
      const device DTYPE* K [[buffer(1)]],                                                   \
      const device DTYPE* V [[buffer(2)]],                                                   \
      device DTYPE* out [[buffer(3)]],                                                       \
      const device MASK_TYPE* mask [[buffer(4)]],                                            \
      constant SdpaDecodeParams& p [[buffer(5)]],                                            \
      uint3 tid [[threadgroup_position_in_grid]],                                            \
      uint simd_gid [[simdgroup_index_in_threadgroup]],                                      \
      uint simd_lid [[thread_index_in_simdgroup]]);

#define INSTANTIATE_DECODE_SPLIT1_ONE(DTYPE, DIM, GTILE, CAUSAL, HAS_MASK, MASK_TYPE, SUFFIX) \
  template [[host_name("sdpa_decode_split1_" #DTYPE "_d" #DIM "_g" #GTILE SUFFIX)]]           \
  kernel void sdpa_decode_split1<DTYPE, DIM, GTILE, CAUSAL, HAS_MASK, MASK_TYPE>(             \
      const device DTYPE* Q [[buffer(0)]],                                                    \
      const device DTYPE* K [[buffer(1)]],                                                    \
      const device DTYPE* V [[buffer(2)]],                                                    \
      device float* O_part [[buffer(3)]],                                                     \
      device float* L_part [[buffer(4)]],                                                     \
      device float* M_part [[buffer(5)]],                                                     \
      const device MASK_TYPE* mask [[buffer(6)]],                                             \
      constant SdpaDecodeParams& p [[buffer(7)]],                                             \
      uint3 tid [[threadgroup_position_in_grid]],                                             \
      uint simd_lid [[thread_index_in_simdgroup]]);

#define INSTANTIATE_DECODE_SPLIT2_ONE(DTYPE, DIM)                               \
  template [[host_name("sdpa_decode_split2_" #DTYPE "_d" #DIM)]] kernel void    \
  sdpa_decode_split2<DTYPE, DIM>(                                               \
      const device float* O_part [[buffer(0)]],                                 \
      const device float* L_part [[buffer(1)]],                                 \
      const device float* M_part [[buffer(2)]],                                 \
      device DTYPE* out [[buffer(3)]],                                          \
      constant SdpaDecodeParams& p [[buffer(4)]],                               \
      uint3 tid [[threadgroup_position_in_grid]],                               \
      uint simd_lid [[thread_index_in_simdgroup]]);

#define INSTANTIATE_DECODE_G1_ALL_MASKS(DTYPE, DIM)                                     \
  INSTANTIATE_DECODE_1PASS_ONE(DTYPE, DIM, 1, false, false, float, "_masknone")         \
  INSTANTIATE_DECODE_1PASS_ONE(DTYPE, DIM, 1, true, false, float, "_masknone_causal")   \
  INSTANTIATE_DECODE_1PASS_ONE(DTYPE, DIM, 1, false, true, bool, "_maskbool")           \
  INSTANTIATE_DECODE_1PASS_ONE(DTYPE, DIM, 1, false, true, DTYPE, "_mask" #DTYPE)       \
  INSTANTIATE_DECODE_SPLIT1_ONE(DTYPE, DIM, 1, false, false, float, "_masknone")        \
  INSTANTIATE_DECODE_SPLIT1_ONE(DTYPE, DIM, 1, true, false, float, "_masknone_causal")  \
  INSTANTIATE_DECODE_SPLIT1_ONE(DTYPE, DIM, 1, false, true, bool, "_maskbool")          \
  INSTANTIATE_DECODE_SPLIT1_ONE(DTYPE, DIM, 1, false, true, DTYPE, "_mask" #DTYPE)

#define INSTANTIATE_DECODE_GQA_UNMASKED(DTYPE, DIM, GTILE)                                  \
  INSTANTIATE_DECODE_1PASS_ONE(DTYPE, DIM, GTILE, false, false, float, "_masknone")         \
  INSTANTIATE_DECODE_1PASS_ONE(DTYPE, DIM, GTILE, true, false, float, "_masknone_causal")   \
  INSTANTIATE_DECODE_SPLIT1_ONE(DTYPE, DIM, GTILE, false, false, float, "_masknone")        \
  INSTANTIATE_DECODE_SPLIT1_ONE(DTYPE, DIM, GTILE, true, false, float, "_masknone_causal")

#define INSTANTIATE_DECODE_FOR_DTYPE(DTYPE)           \
  INSTANTIATE_DECODE_G1_ALL_MASKS(DTYPE, 64)          \
  INSTANTIATE_DECODE_G1_ALL_MASKS(DTYPE, 96)          \
  INSTANTIATE_DECODE_G1_ALL_MASKS(DTYPE, 128)         \
  INSTANTIATE_DECODE_G1_ALL_MASKS(DTYPE, 256)         \
  INSTANTIATE_DECODE_GQA_UNMASKED(DTYPE, 64, 2)       \
  INSTANTIATE_DECODE_GQA_UNMASKED(DTYPE, 96, 2)       \
  INSTANTIATE_DECODE_GQA_UNMASKED(DTYPE, 128, 2)      \
  INSTANTIATE_DECODE_GQA_UNMASKED(DTYPE, 256, 2)      \
  INSTANTIATE_DECODE_GQA_UNMASKED(DTYPE, 64, 4)       \
  INSTANTIATE_DECODE_GQA_UNMASKED(DTYPE, 96, 4)       \
  INSTANTIATE_DECODE_GQA_UNMASKED(DTYPE, 128, 4)      \
  INSTANTIATE_DECODE_SPLIT2_ONE(DTYPE, 64)            \
  INSTANTIATE_DECODE_SPLIT2_ONE(DTYPE, 96)            \
  INSTANTIATE_DECODE_SPLIT2_ONE(DTYPE, 128)           \
  INSTANTIATE_DECODE_SPLIT2_ONE(DTYPE, 256)

INSTANTIATE_DECODE_FOR_DTYPE(float)
INSTANTIATE_DECODE_FOR_DTYPE(half)
INSTANTIATE_DECODE_FOR_DTYPE(bfloat)
