// Metal compute shaders for scaled dot-product attention:
//   - DecodeAttention.h: 1-pass & 2-pass decode SDPA with softcap
//   - PagedAttention: 1-pass & 2-pass Split-KV decode reading block_table directly
//   - Varlen FlashAttention: packed cu_seqlens forward
//   - General Dense FlashAttention-LSE forward (arbitrary strides, D <= 256)
//   - FlashAttention-2 Backward (preprocess, dQ, dK/dV — zero atomics, GQA,
//     causal/window, softcap, optional mask, dense + packed varlen)

#include "utils.h"
#include <metal_simdgroup>
#include <metal_stdlib>

using namespace metal;
#include "DecodeAttention.h"

namespace {

inline float apply_softcap_fwd(float s, float softcap) {
  if (softcap > 0.0f) {
    return metal::tanh(metal::clamp(s / softcap, -10.0f, 10.0f)) * softcap;
  }
  return s;
}

inline uint find_seq_idx(const device int* cu_seq, uint B, uint tok) {
  uint lo = 0u;
  uint hi = B;
  while (lo + 1u < hi) {
    uint mid = (lo + hi) >> 1;
    if (uint(cu_seq[mid]) <= tok) {
      lo = mid;
    } else {
      hi = mid;
    }
  }
  return lo;
}

} // namespace

// ---------------------------------------------------------------------------
// Parameter structs shared with AttentionKernels.mm (natural alignment)
// ---------------------------------------------------------------------------

struct PagedAttnParams {
  uint B;
  uint H;
  uint H_kv;
  uint D;
  uint Dv;
  uint block_size;
  uint max_blocks;
  uint total_q;
  int win_left;
  int win_right;
  float scale;
  float softcap;
  uint num_splits;
  uint uniform_q_len;
};

struct VarlenAttnParams {
  uint B;
  uint H;
  uint H_kv;
  uint D;
  uint Dv;
  uint total_q;
  uint total_k;
  uint has_seqused_k;
  int win_left;
  int win_right;
  float scale;
  float softcap;
  uint causal_top_left;
  uint pad0;
};

struct FlashDenseAttnParams {
  uint B;
  uint H;
  uint H_kv;
  uint Lq;
  uint Lk;
  uint D;
  int win_left;
  int win_right;
  float scale;
  float softcap;
  uint mask_mode;       // 0 = none, 1 = bool, 2 = float32
  uint causal_top_left; // 1 = top-left (SDPA), 0 = bottom-right (Flash)
  uint is_packed;       // 0 = dense 4D, 1 = packed varlen 3D
  uint pad0;
  ulong q_strides[3];   // (batch, head, seq)
  ulong k_strides[3];   // (batch, kv_head, seq)
  ulong v_strides[3];   // (batch, kv_head, seq)
  ulong o_strides[3];   // (batch, head, seq)
  ulong lse_strides[3]; // (batch, head, seq)
  ulong mask_strides[4]; // (B, H, Lq, Lk)
};

// ---------------------------------------------------------------------------
// 1. PagedAttention (1-pass & 2-pass Split-KV)
//    Q: [total_q, H, D]
//    K_cache: [num_blocks, block_size, H_kv, D]
//    V_cache: [num_blocks, block_size, H_kv, Dv]
//    block_table: [B, max_blocks] (int32)
//    seqused_k: [B] (int32)
//    cu_seqlens_q: [B + 1] (int32)
//    O: [total_q, H, Dv], LSE: [H, total_q] (float32)
// ---------------------------------------------------------------------------

template <typename T>
[[kernel, max_total_threads_per_threadgroup(256)]] void
paged_attention_1pass(
    const device T* Q [[buffer(0)]],
    const device T* K_cache [[buffer(1)]],
    const device T* V_cache [[buffer(2)]],
    const device int* block_table [[buffer(3)]],
    const device int* seqused_k [[buffer(4)]],
    const device int* cu_seqlens_q [[buffer(5)]],
    device T* O [[buffer(6)]],
    device float* LSE [[buffer(7)]],
    constant PagedAttnParams& p [[buffer(8)]],
    uint3 tid [[threadgroup_position_in_grid]],
    uint simd_gid [[simdgroup_index_in_threadgroup]],
    uint simd_lid [[thread_index_in_simdgroup]]) {
  constexpr uint kNumSimd = 8u;
  constexpr uint kMaxElems = 8u; // covers D, Dv <= 256

  const uint tok = tid.x;
  const uint h = tid.y;
  if (tok >= p.total_q || h >= p.H) {
    return;
  }

  uint b = 0u;
  uint q_len = p.uniform_q_len;
  uint q_local = 0u;
  if (q_len > 0u) {
    b = tok / q_len;
    q_local = tok - b * q_len;
  } else {
    b = find_seq_idx(cu_seqlens_q, p.B, tok);
    const uint q_start = uint(cu_seqlens_q[b]);
    q_len = uint(cu_seqlens_q[b + 1]) - q_start;
    q_local = tok - q_start;
  }
  const int kv_len = seqused_k[b];
  const uint gqa = p.H / p.H_kv;
  const uint kv_h = h / gqa;

  const uint D = p.D;
  const uint Dv = p.Dv;
  const uint q_elems = (D + 31u) / 32u;
  const uint v_elems = (Dv + 31u) / 32u;

  const ulong q_base = (ulong(tok) * p.H + h) * D;
  thread float q_reg[kMaxElems];
  thread float o_reg[kMaxElems];
  for (uint e = 0u; e < q_elems; ++e) {
    const uint d = simd_lid + e * 32u;
    q_reg[e] = (d < D) ? (static_cast<float>(Q[q_base + d]) * p.scale) : 0.0f;
  }
  for (uint e = 0u; e < v_elems; ++e) {
    o_reg[e] = 0.0f;
  }

  const int q_abs = kv_len - int(q_len) + int(q_local);
  const int k_lo = (p.win_left >= 0) ? max(0, q_abs - p.win_left) : 0;
  const int k_hi =
      (p.win_right >= 0) ? min(kv_len, q_abs + p.win_right + 1) : kv_len;

  float m_i = -INFINITY;
  float l_i = 0.0f;

  const ulong k_blk_stride = ulong(p.block_size) * p.H_kv * D;
  const ulong k_tok_stride = ulong(p.H_kv) * D;
  const ulong v_blk_stride = ulong(p.block_size) * p.H_kv * Dv;
  const ulong v_tok_stride = ulong(p.H_kv) * Dv;

  for (int k = k_lo + int(simd_gid); k < k_hi; k += int(kNumSimd)) {
    const uint blk_idx = uint(k) / p.block_size;
    const uint blk_off = uint(k) - blk_idx * p.block_size;
    const uint phys_blk = uint(block_table[ulong(b) * p.max_blocks + blk_idx]);

    const ulong k_off =
        ulong(phys_blk) * k_blk_stride + ulong(blk_off) * k_tok_stride + ulong(kv_h) * D;
    float score = 0.0f;
    for (uint e = 0u; e < q_elems; ++e) {
      const uint d = simd_lid + e * 32u;
      if (d < D) {
        score += q_reg[e] * static_cast<float>(K_cache[k_off + d]);
      }
    }
    score = simd_sum(score);
    score = apply_softcap_fwd(score, p.softcap);

    const float new_m = p10::metal::max(m_i, score);
    const float alpha = (new_m == -INFINITY) ? 1.0f : metal::fast::exp(m_i - new_m);
    const float beta = (new_m == -INFINITY) ? 0.0f : metal::fast::exp(score - new_m);
    m_i = new_m;
    l_i = l_i * alpha + beta;

    const ulong v_off =
        ulong(phys_blk) * v_blk_stride + ulong(blk_off) * v_tok_stride + ulong(kv_h) * Dv;
    for (uint e = 0u; e < v_elems; ++e) {
      const uint d = simd_lid + e * 32u;
      if (d < Dv) {
        o_reg[e] = o_reg[e] * alpha + beta * static_cast<float>(V_cache[v_off + d]);
      }
    }
  }

  threadgroup float smem_m[kNumSimd];
  threadgroup float smem_l[kNumSimd];
  threadgroup float smem_o[kNumSimd * 256];

  if (simd_lid == 0u) {
    smem_m[simd_gid] = m_i;
    smem_l[simd_gid] = l_i;
  }
  for (uint e = 0u; e < v_elems; ++e) {
    const uint d = simd_lid + e * 32u;
    if (d < Dv) {
      smem_o[simd_gid * 256u + d] = o_reg[e];
    }
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);

  if (simd_gid == 0u) {
    float g_m = -INFINITY;
    for (uint s = 0u; s < kNumSimd; ++s) {
      g_m = p10::metal::max(g_m, smem_m[s]);
    }
    float g_l = 0.0f;
    float w[kNumSimd];
    for (uint s = 0u; s < kNumSimd; ++s) {
      w[s] = (g_m == -INFINITY || smem_m[s] == -INFINITY)
          ? 0.0f
          : metal::fast::exp(smem_m[s] - g_m);
      g_l += smem_l[s] * w[s];
    }
    const float inv_l = (g_l > 0.0f) ? (1.0f / g_l) : 0.0f;
    const ulong o_base = (ulong(tok) * p.H + h) * Dv;
    for (uint e = 0u; e < v_elems; ++e) {
      const uint d = simd_lid + e * 32u;
      if (d < Dv) {
        float acc = 0.0f;
        for (uint s = 0u; s < kNumSimd; ++s) {
          acc += smem_o[s * 256u + d] * w[s];
        }
        O[o_base + d] = static_cast<T>(acc * inv_l);
      }
    }
    if (simd_lid == 0u) {
      LSE[ulong(h) * p.total_q + tok] =
          (g_l > 0.0f) ? (g_m + metal::log(g_l)) : -INFINITY;
    }
  }
}

template <typename T>
[[kernel, max_total_threads_per_threadgroup(256)]] void
paged_attention_split_1(
    const device T* Q [[buffer(0)]],
    const device T* K_cache [[buffer(1)]],
    const device T* V_cache [[buffer(2)]],
    const device int* block_table [[buffer(3)]],
    const device int* seqused_k [[buffer(4)]],
    const device int* cu_seqlens_q [[buffer(5)]],
    device float* O_part [[buffer(6)]],
    device float* M_part [[buffer(7)]],
    device float* L_part [[buffer(8)]],
    constant PagedAttnParams& p [[buffer(9)]],
    uint3 tid [[threadgroup_position_in_grid]],
    uint simd_gid [[simdgroup_index_in_threadgroup]],
    uint simd_lid [[thread_index_in_simdgroup]]) {
  constexpr uint kNumSimd = 8u;
  constexpr uint kMaxElems = 8u;

  const uint tok = tid.x;
  const uint h = tid.y;
  const uint split_idx = tid.z;
  if (tok >= p.total_q || h >= p.H || split_idx >= p.num_splits) {
    return;
  }

  uint b = 0u;
  uint q_len = p.uniform_q_len;
  uint q_local = 0u;
  if (q_len > 0u) {
    b = tok / q_len;
    q_local = tok - b * q_len;
  } else {
    b = find_seq_idx(cu_seqlens_q, p.B, tok);
    const uint q_start = uint(cu_seqlens_q[b]);
    q_len = uint(cu_seqlens_q[b + 1]) - q_start;
    q_local = tok - q_start;
  }
  const int kv_len = seqused_k[b];
  const uint gqa = p.H / p.H_kv;
  const uint kv_h = h / gqa;

  const uint D = p.D;
  const uint Dv = p.Dv;
  const uint q_elems = (D + 31u) / 32u;
  const uint v_elems = (Dv + 31u) / 32u;

  const int q_abs = kv_len - int(q_len) + int(q_local);
  const int k_lo = (p.win_left >= 0) ? max(0, q_abs - p.win_left) : 0;
  const int k_hi =
      (p.win_right >= 0) ? min(kv_len, q_abs + p.win_right + 1) : kv_len;

  const int total_k_valid = max(0, k_hi - k_lo);
  const int chunk = (total_k_valid + int(p.num_splits) - 1) / int(p.num_splits);
  const int s_lo = k_lo + int(split_idx) * chunk;
  const int s_hi = min(k_hi, s_lo + chunk);

  const ulong slot = (ulong(tok) * p.H + h) * p.num_splits + split_idx;
  if (s_lo >= s_hi) {
    if (simd_gid == 0u) {
      for (uint e = 0u; e < v_elems; ++e) {
        const uint d = simd_lid + e * 32u;
        if (d < Dv) {
          O_part[slot * Dv + d] = 0.0f;
        }
      }
      if (simd_lid == 0u) {
        M_part[slot] = -INFINITY;
        L_part[slot] = 0.0f;
      }
    }
    return;
  }

  const ulong q_base = (ulong(tok) * p.H + h) * D;
  thread float q_reg[kMaxElems];
  thread float o_reg[kMaxElems];
  for (uint e = 0u; e < q_elems; ++e) {
    const uint d = simd_lid + e * 32u;
    q_reg[e] = (d < D) ? (static_cast<float>(Q[q_base + d]) * p.scale) : 0.0f;
  }
  for (uint e = 0u; e < v_elems; ++e) {
    o_reg[e] = 0.0f;
  }

  float m_i = -INFINITY;
  float l_i = 0.0f;

  const ulong k_blk_stride = ulong(p.block_size) * p.H_kv * D;
  const ulong k_tok_stride = ulong(p.H_kv) * D;
  const ulong v_blk_stride = ulong(p.block_size) * p.H_kv * Dv;
  const ulong v_tok_stride = ulong(p.H_kv) * Dv;

  for (int k = s_lo + int(simd_gid); k < s_hi; k += int(kNumSimd)) {
    const uint blk_idx = uint(k) / p.block_size;
    const uint blk_off = uint(k) - blk_idx * p.block_size;
    const uint phys_blk = uint(block_table[ulong(b) * p.max_blocks + blk_idx]);

    const ulong k_off =
        ulong(phys_blk) * k_blk_stride + ulong(blk_off) * k_tok_stride + ulong(kv_h) * D;
    float score = 0.0f;
    for (uint e = 0u; e < q_elems; ++e) {
      const uint d = simd_lid + e * 32u;
      if (d < D) {
        score += q_reg[e] * static_cast<float>(K_cache[k_off + d]);
      }
    }
    score = simd_sum(score);
    score = apply_softcap_fwd(score, p.softcap);

    const float new_m = p10::metal::max(m_i, score);
    const float alpha = (new_m == -INFINITY) ? 1.0f : metal::fast::exp(m_i - new_m);
    const float beta = (new_m == -INFINITY) ? 0.0f : metal::fast::exp(score - new_m);
    m_i = new_m;
    l_i = l_i * alpha + beta;

    const ulong v_off =
        ulong(phys_blk) * v_blk_stride + ulong(blk_off) * v_tok_stride + ulong(kv_h) * Dv;
    for (uint e = 0u; e < v_elems; ++e) {
      const uint d = simd_lid + e * 32u;
      if (d < Dv) {
        o_reg[e] = o_reg[e] * alpha + beta * static_cast<float>(V_cache[v_off + d]);
      }
    }
  }

  threadgroup float smem_m[kNumSimd];
  threadgroup float smem_l[kNumSimd];
  threadgroup float smem_o[kNumSimd * 256];

  if (simd_lid == 0u) {
    smem_m[simd_gid] = m_i;
    smem_l[simd_gid] = l_i;
  }
  for (uint e = 0u; e < v_elems; ++e) {
    const uint d = simd_lid + e * 32u;
    if (d < Dv) {
      smem_o[simd_gid * 256u + d] = o_reg[e];
    }
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);

  if (simd_gid == 0u) {
    float g_m = -INFINITY;
    for (uint s = 0u; s < kNumSimd; ++s) {
      g_m = p10::metal::max(g_m, smem_m[s]);
    }
    float g_l = 0.0f;
    float w[kNumSimd];
    for (uint s = 0u; s < kNumSimd; ++s) {
      w[s] = (g_m == -INFINITY || smem_m[s] == -INFINITY)
          ? 0.0f
          : metal::fast::exp(smem_m[s] - g_m);
      g_l += smem_l[s] * w[s];
    }
    for (uint e = 0u; e < v_elems; ++e) {
      const uint d = simd_lid + e * 32u;
      if (d < Dv) {
        float acc = 0.0f;
        for (uint s = 0u; s < kNumSimd; ++s) {
          acc += smem_o[s * 256u + d] * w[s];
        }
        O_part[slot * Dv + d] = acc;
      }
    }
    if (simd_lid == 0u) {
      M_part[slot] = g_m;
      L_part[slot] = g_l;
    }
  }
}

template <typename T>
[[kernel, max_total_threads_per_threadgroup(32)]] void
paged_attention_split_2(
    const device float* O_part [[buffer(0)]],
    const device float* M_part [[buffer(1)]],
    const device float* L_part [[buffer(2)]],
    device T* O [[buffer(3)]],
    device float* LSE [[buffer(4)]],
    constant PagedAttnParams& p [[buffer(5)]],
    uint3 tid [[threadgroup_position_in_grid]],
    uint simd_lid [[thread_index_in_simdgroup]]) {
  const uint tok = tid.x;
  const uint h = tid.y;
  if (tok >= p.total_q || h >= p.H) {
    return;
  }
  const uint Dv = p.Dv;
  const uint v_elems = (Dv + 31u) / 32u;
  const ulong base_slot = (ulong(tok) * p.H + h) * p.num_splits;

  float g_m = -INFINITY;
  for (uint s = 0u; s < p.num_splits; ++s) {
    g_m = p10::metal::max(g_m, M_part[base_slot + s]);
  }
  float g_l = 0.0f;
  for (uint s = 0u; s < p.num_splits; ++s) {
    const float ms = M_part[base_slot + s];
    if (g_m != -INFINITY && ms != -INFINITY) {
      g_l += L_part[base_slot + s] * metal::fast::exp(ms - g_m);
    }
  }
  const float inv_l = (g_l > 0.0f) ? (1.0f / g_l) : 0.0f;
  const ulong o_base = (ulong(tok) * p.H + h) * Dv;
  for (uint e = 0u; e < v_elems; ++e) {
    const uint d = simd_lid + e * 32u;
    if (d < Dv) {
      float acc = 0.0f;
      for (uint s = 0u; s < p.num_splits; ++s) {
        const float ms = M_part[base_slot + s];
        if (g_m != -INFINITY && ms != -INFINITY) {
          acc += O_part[(base_slot + s) * Dv + d] * metal::fast::exp(ms - g_m);
        }
      }
      O[o_base + d] = static_cast<T>(acc * inv_l);
    }
  }
  if (simd_lid == 0u) {
    LSE[ulong(h) * p.total_q + tok] =
        (g_l > 0.0f) ? (g_m + metal::log(g_l)) : -INFINITY;
  }
}

// ---------------------------------------------------------------------------
// 2. Varlen FlashAttention Forward (packed [total_q, H, D] / [total_k, H_kv, D])
// ---------------------------------------------------------------------------

template <typename T>
[[kernel, max_total_threads_per_threadgroup(256)]] void
varlen_flash_attn_fwd(
    const device T* Q [[buffer(0)]],
    const device T* K [[buffer(1)]],
    const device T* V [[buffer(2)]],
    const device int* cu_seqlens_q [[buffer(3)]],
    const device int* cu_seqlens_k [[buffer(4)]],
    const device int* seqused_k [[buffer(5)]],
    device T* O [[buffer(6)]],
    device float* LSE [[buffer(7)]],
    constant VarlenAttnParams& p [[buffer(8)]],
    uint3 tid [[threadgroup_position_in_grid]],
    uint simd_gid [[simdgroup_index_in_threadgroup]],
    uint simd_lid [[thread_index_in_simdgroup]]) {
  constexpr uint kNumSimd = 8u;
  constexpr uint kMaxElems = 8u;

  const uint tok = tid.x;
  const uint h = tid.y;
  if (tok >= p.total_q || h >= p.H) {
    return;
  }

  const uint b = find_seq_idx(cu_seqlens_q, p.B, tok);
  const uint q_start = uint(cu_seqlens_q[b]);
  const uint q_len = uint(cu_seqlens_q[b + 1]) - q_start;
  const uint q_local = tok - q_start;

  const uint k_start = uint(cu_seqlens_k[b]);
  const int k_len = p.has_seqused_k
      ? seqused_k[b]
      : int(uint(cu_seqlens_k[b + 1]) - k_start);

  const uint gqa = p.H / p.H_kv;
  const uint kv_h = h / gqa;
  const uint D = p.D;
  const uint Dv = p.Dv;
  const uint q_elems = (D + 31u) / 32u;
  const uint v_elems = (Dv + 31u) / 32u;

  const ulong q_base = (ulong(tok) * p.H + h) * D;
  thread float q_reg[kMaxElems];
  thread float o_reg[kMaxElems];
  for (uint e = 0u; e < q_elems; ++e) {
    const uint d = simd_lid + e * 32u;
    q_reg[e] = (d < D) ? (static_cast<float>(Q[q_base + d]) * p.scale) : 0.0f;
  }
  for (uint e = 0u; e < v_elems; ++e) {
    o_reg[e] = 0.0f;
  }

  const int q_pos = p.causal_top_left
      ? int(q_local)
      : (k_len - int(q_len) + int(q_local));
  const int k_lo = (p.win_left >= 0) ? max(0, q_pos - p.win_left) : 0;
  const int k_hi =
      (p.win_right >= 0) ? min(k_len, q_pos + p.win_right + 1) : k_len;

  float m_i = -INFINITY;
  float l_i = 0.0f;

  for (int k = k_lo + int(simd_gid); k < k_hi; k += int(kNumSimd)) {
    const ulong k_off = (ulong(k_start + uint(k)) * p.H_kv + kv_h) * D;
    float score = 0.0f;
    for (uint e = 0u; e < q_elems; ++e) {
      const uint d = simd_lid + e * 32u;
      if (d < D) {
        score += q_reg[e] * static_cast<float>(K[k_off + d]);
      }
    }
    score = simd_sum(score);
    score = apply_softcap_fwd(score, p.softcap);

    const float new_m = p10::metal::max(m_i, score);
    const float alpha = (new_m == -INFINITY) ? 1.0f : metal::fast::exp(m_i - new_m);
    const float beta = (new_m == -INFINITY) ? 0.0f : metal::fast::exp(score - new_m);
    m_i = new_m;
    l_i = l_i * alpha + beta;

    const ulong v_off = (ulong(k_start + uint(k)) * p.H_kv + kv_h) * Dv;
    for (uint e = 0u; e < v_elems; ++e) {
      const uint d = simd_lid + e * 32u;
      if (d < Dv) {
        o_reg[e] = o_reg[e] * alpha + beta * static_cast<float>(V[v_off + d]);
      }
    }
  }

  threadgroup float smem_m[kNumSimd];
  threadgroup float smem_l[kNumSimd];
  threadgroup float smem_o[kNumSimd * 256];

  if (simd_lid == 0u) {
    smem_m[simd_gid] = m_i;
    smem_l[simd_gid] = l_i;
  }
  for (uint e = 0u; e < v_elems; ++e) {
    const uint d = simd_lid + e * 32u;
    if (d < Dv) {
      smem_o[simd_gid * 256u + d] = o_reg[e];
    }
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);

  if (simd_gid == 0u) {
    float g_m = -INFINITY;
    for (uint s = 0u; s < kNumSimd; ++s) {
      g_m = p10::metal::max(g_m, smem_m[s]);
    }
    float g_l = 0.0f;
    float w[kNumSimd];
    for (uint s = 0u; s < kNumSimd; ++s) {
      w[s] = (g_m == -INFINITY || smem_m[s] == -INFINITY)
          ? 0.0f
          : metal::fast::exp(smem_m[s] - g_m);
      g_l += smem_l[s] * w[s];
    }
    const float inv_l = (g_l > 0.0f) ? (1.0f / g_l) : 0.0f;
    const ulong o_base = (ulong(tok) * p.H + h) * Dv;
    for (uint e = 0u; e < v_elems; ++e) {
      const uint d = simd_lid + e * 32u;
      if (d < Dv) {
        float acc = 0.0f;
        for (uint s = 0u; s < kNumSimd; ++s) {
          acc += smem_o[s * 256u + d] * w[s];
        }
        O[o_base + d] = static_cast<T>(acc * inv_l);
      }
    }
    if (simd_lid == 0u) {
      LSE[ulong(h) * p.total_q + tok] =
          (g_l > 0.0f) ? (g_m + metal::log(g_l)) : -INFINITY;
    }
  }
}

// ---------------------------------------------------------------------------
// 3. General Dense FlashAttention-LSE Forward (supports [B,H,L,D] & [B,L,H,D],
//    any D <= 256, GQA, causal/window, softcap, optional bool/float32 mask)
// ---------------------------------------------------------------------------

template <typename T>
[[kernel, max_total_threads_per_threadgroup(256)]] void
flash_sdpa_fwd_lse(
    const device T* Q [[buffer(0)]],
    const device T* K [[buffer(1)]],
    const device T* V [[buffer(2)]],
    const device uchar* mask_buf [[buffer(3)]],
    device T* O [[buffer(4)]],
    device float* LSE [[buffer(5)]],
    constant FlashDenseAttnParams& p [[buffer(6)]],
    uint3 tid [[threadgroup_position_in_grid]],
    uint simd_gid [[simdgroup_index_in_threadgroup]],
    uint simd_lid [[thread_index_in_simdgroup]]) {
  constexpr uint kNumSimd = 8u;
  constexpr uint kMaxElems = 8u;

  const uint q_idx = tid.x;
  const uint h = tid.y;
  const uint b = tid.z;
  if (q_idx >= p.Lq || h >= p.H || b >= p.B) {
    return;
  }

  const uint gqa = p.H / p.H_kv;
  const uint kv_h = h / gqa;
  const uint D = p.D;
  const uint elems = (D + 31u) / 32u;

  const ulong q_base =
      ulong(b) * p.q_strides[0] + ulong(h) * p.q_strides[1] + ulong(q_idx) * p.q_strides[2];
  thread float q_reg[kMaxElems];
  thread float o_reg[kMaxElems];
  for (uint e = 0u; e < elems; ++e) {
    const uint d = simd_lid + e * 32u;
    q_reg[e] = (d < D) ? (static_cast<float>(Q[q_base + d]) * p.scale) : 0.0f;
    o_reg[e] = 0.0f;
  }

  const int q_pos = p.causal_top_left
      ? int(q_idx)
      : (int(p.Lk) - int(p.Lq) + int(q_idx));
  const int k_lo = (p.win_left >= 0) ? max(0, q_pos - p.win_left) : 0;
  const int k_hi =
      (p.win_right >= 0) ? min(int(p.Lk), q_pos + p.win_right + 1) : int(p.Lk);

  const ulong k_head_base = ulong(b) * p.k_strides[0] + ulong(kv_h) * p.k_strides[1];
  const ulong v_head_base = ulong(b) * p.v_strides[0] + ulong(kv_h) * p.v_strides[1];
  const ulong m_row_base =
      ulong(b) * p.mask_strides[0] + ulong(h) * p.mask_strides[1] + ulong(q_idx) * p.mask_strides[2];

  float m_i = -INFINITY;
  float l_i = 0.0f;

  for (int k = k_lo + int(simd_gid); k < k_hi; k += int(kNumSimd)) {
    float mask_add = 0.0f;
    if (p.mask_mode == 1u) {
      if (mask_buf[m_row_base + ulong(k) * p.mask_strides[3]] == 0u) {
        continue;
      }
    } else if (p.mask_mode == 2u) {
      mask_add = reinterpret_cast<const device float*>(
          mask_buf)[m_row_base + ulong(k) * p.mask_strides[3]];
      if (mask_add == -INFINITY) {
        continue;
      }
    }

    const ulong k_off = k_head_base + ulong(k) * p.k_strides[2];
    float score = 0.0f;
    for (uint e = 0u; e < elems; ++e) {
      const uint d = simd_lid + e * 32u;
      if (d < D) {
        score += q_reg[e] * static_cast<float>(K[k_off + d]);
      }
    }
    score = simd_sum(score);
    score = apply_softcap_fwd(score, p.softcap);
    score += mask_add;

    const float new_m = p10::metal::max(m_i, score);
    const float alpha = (new_m == -INFINITY) ? 1.0f : metal::fast::exp(m_i - new_m);
    const float beta = (new_m == -INFINITY) ? 0.0f : metal::fast::exp(score - new_m);
    m_i = new_m;
    l_i = l_i * alpha + beta;

    const ulong v_off = v_head_base + ulong(k) * p.v_strides[2];
    for (uint e = 0u; e < elems; ++e) {
      const uint d = simd_lid + e * 32u;
      if (d < D) {
        o_reg[e] = o_reg[e] * alpha + beta * static_cast<float>(V[v_off + d]);
      }
    }
  }

  threadgroup float smem_m[kNumSimd];
  threadgroup float smem_l[kNumSimd];
  threadgroup float smem_o[kNumSimd * 256];

  if (simd_lid == 0u) {
    smem_m[simd_gid] = m_i;
    smem_l[simd_gid] = l_i;
  }
  for (uint e = 0u; e < elems; ++e) {
    const uint d = simd_lid + e * 32u;
    if (d < D) {
      smem_o[simd_gid * 256u + d] = o_reg[e];
    }
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);

  if (simd_gid == 0u) {
    float g_m = -INFINITY;
    for (uint s = 0u; s < kNumSimd; ++s) {
      g_m = p10::metal::max(g_m, smem_m[s]);
    }
    float g_l = 0.0f;
    float w[kNumSimd];
    for (uint s = 0u; s < kNumSimd; ++s) {
      w[s] = (g_m == -INFINITY || smem_m[s] == -INFINITY)
          ? 0.0f
          : metal::fast::exp(smem_m[s] - g_m);
      g_l += smem_l[s] * w[s];
    }
    const float inv_l = (g_l > 0.0f) ? (1.0f / g_l) : 0.0f;
    const ulong o_base =
        ulong(b) * p.o_strides[0] + ulong(h) * p.o_strides[1] + ulong(q_idx) * p.o_strides[2];
    for (uint e = 0u; e < elems; ++e) {
      const uint d = simd_lid + e * 32u;
      if (d < D) {
        float acc = 0.0f;
        for (uint s = 0u; s < kNumSimd; ++s) {
          acc += smem_o[s * 256u + d] * w[s];
        }
        O[o_base + d] = static_cast<T>(acc * inv_l);
      }
    }
    if (simd_lid == 0u) {
      const ulong lse_off =
          ulong(b) * p.lse_strides[0] + ulong(h) * p.lse_strides[1] + ulong(q_idx) * p.lse_strides[2];
      LSE[lse_off] = (g_l > 0.0f) ? (g_m + metal::log(g_l)) : -INFINITY;
    }
  }
}

// ---------------------------------------------------------------------------
// 4. FlashAttention-2 Backward (Preprocess D_vec, dQ, dK/dV — ZERO atomics)
//    Supports dense [B,H,L,D] / [B,L,H,D] AND packed varlen [total, H, D],
//    GQA, causal (top-left or bottom-right), sliding window, softcap, mask.
// ---------------------------------------------------------------------------

template <typename T>
[[kernel, max_total_threads_per_threadgroup(32)]] void
flash_bwd_preprocess(
    const device T* O [[buffer(0)]],
    const device T* dO [[buffer(1)]],
    device float* D_vec [[buffer(2)]],
    constant FlashDenseAttnParams& p [[buffer(3)]],
    uint3 tid [[threadgroup_position_in_grid]],
    uint simd_lid [[thread_index_in_simdgroup]]) {
  const uint q_idx = tid.x;
  const uint h = tid.y;
  const uint b = tid.z;
  const uint q_limit = p.Lq; // total_q when is_packed == 1
  if (q_idx >= q_limit || h >= p.H || (!p.is_packed && b >= p.B)) {
    return;
  }
  const ulong base = p.is_packed
      ? (ulong(q_idx) * p.o_strides[2] + ulong(h) * p.o_strides[1])
      : (ulong(b) * p.o_strides[0] + ulong(h) * p.o_strides[1] + ulong(q_idx) * p.o_strides[2]);
  float sum = 0.0f;
  const uint D = p.D;
  if ((D & 3u) == 0u && (base & 3ul) == 0ul) {
    const uint d4 = simd_lid * 4u;
    for (uint d = d4; d < D; d += 128u) {
      float4 ov = sdpa_decode_detail::load4_f32<T>(O + base + d, true);
      float4 dov = sdpa_decode_detail::load4_f32<T>(dO + base + d, true);
      sum += dot(dov, ov);
    }
  } else {
    for (uint d = simd_lid; d < D; d += 32u) {
      sum += static_cast<float>(dO[base + d]) * static_cast<float>(O[base + d]);
    }
  }
  sum = simd_sum(sum);
  if (simd_lid == 0u) {
    const ulong out_off = p.is_packed
        ? (ulong(h) * p.lse_strides[1] + ulong(q_idx) * p.lse_strides[2])
        : (ulong(b) * p.lse_strides[0] + ulong(h) * p.lse_strides[1] + ulong(q_idx) * p.lse_strides[2]);
    D_vec[out_off] = sum;
  }
}

template <typename T>
[[kernel, max_total_threads_per_threadgroup(256)]] void
flash_bwd_dq(
    const device T* Q [[buffer(0)]],
    const device T* K [[buffer(1)]],
    const device T* V [[buffer(2)]],
    const device T* dO [[buffer(3)]],
    const device float* LSE [[buffer(4)]],
    const device float* D_vec [[buffer(5)]],
    const device uchar* mask_buf [[buffer(6)]],
    const device int* cu_seq_q [[buffer(7)]],
    const device int* cu_seq_k [[buffer(8)]],
    device T* dQ [[buffer(9)]],
    constant FlashDenseAttnParams& p [[buffer(10)]],
    uint3 tid [[threadgroup_position_in_grid]],
    uint simd_gid [[simdgroup_index_in_threadgroup]],
    uint simd_lid [[thread_index_in_simdgroup]]) {
  constexpr uint kNumSimd = 8u;
  constexpr uint kMaxElems = 8u;

  const uint q_idx = tid.x;
  const uint h = tid.y;
  uint b = tid.z;
  if (q_idx >= p.Lq || h >= p.H || (!p.is_packed && b >= p.B)) {
    return;
  }

  uint q_local = q_idx;
  uint q_len = p.Lq;
  uint k_start = 0u;
  uint k_len = p.Lk;
  if (p.is_packed) {
    b = find_seq_idx(cu_seq_q, p.B, q_idx);
    const uint q_start = uint(cu_seq_q[b]);
    q_len = uint(cu_seq_q[b + 1]) - q_start;
    q_local = q_idx - q_start;
    k_start = uint(cu_seq_k[b]);
    k_len = uint(cu_seq_k[b + 1]) - k_start;
  }

  const uint gqa = p.H / p.H_kv;
  const uint kv_h = h / gqa;
  const uint D = p.D;
  const uint elems = (D + 31u) / 32u;

  const ulong q_base = p.is_packed
      ? (ulong(q_idx) * p.q_strides[2] + ulong(h) * p.q_strides[1])
      : (ulong(b) * p.q_strides[0] + ulong(h) * p.q_strides[1] + ulong(q_idx) * p.q_strides[2]);
  const ulong do_base = p.is_packed
      ? (ulong(q_idx) * p.o_strides[2] + ulong(h) * p.o_strides[1])
      : (ulong(b) * p.o_strides[0] + ulong(h) * p.o_strides[1] + ulong(q_idx) * p.o_strides[2]);
  const ulong lse_off = p.is_packed
      ? (ulong(h) * p.lse_strides[1] + ulong(q_idx) * p.lse_strides[2])
      : (ulong(b) * p.lse_strides[0] + ulong(h) * p.lse_strides[1] + ulong(q_idx) * p.lse_strides[2]);

  const float lse_i = LSE[lse_off];
  const float Di = D_vec[lse_off];

  thread float q_reg[kMaxElems];
  thread float do_reg[kMaxElems];
  thread float dq_reg[kMaxElems];
  for (uint e = 0u; e < elems; ++e) {
    const uint d = simd_lid + e * 32u;
    q_reg[e] = (d < D) ? static_cast<float>(Q[q_base + d]) : 0.0f;
    do_reg[e] = (d < D) ? static_cast<float>(dO[do_base + d]) : 0.0f;
    dq_reg[e] = 0.0f;
  }

  if (lse_i != -INFINITY) {
    const int q_pos = p.causal_top_left
        ? int(q_local)
        : (int(k_len) - int(q_len) + int(q_local));
    const int k_lo = (p.win_left >= 0) ? max(0, q_pos - p.win_left) : 0;
    const int k_hi =
        (p.win_right >= 0) ? min(int(k_len), q_pos + p.win_right + 1) : int(k_len);

    const ulong k_head_base = p.is_packed
        ? (ulong(kv_h) * p.k_strides[1])
        : (ulong(b) * p.k_strides[0] + ulong(kv_h) * p.k_strides[1]);
    const ulong v_head_base = p.is_packed
        ? (ulong(kv_h) * p.v_strides[1])
        : (ulong(b) * p.v_strides[0] + ulong(kv_h) * p.v_strides[1]);
    const ulong m_row_base = ulong(b) * p.mask_strides[0] +
        ulong(h) * p.mask_strides[1] + ulong(q_idx) * p.mask_strides[2];

    for (int k = k_lo + int(simd_gid); k < k_hi; k += int(kNumSimd)) {
      float mask_add = 0.0f;
      if (!p.is_packed && p.mask_mode == 1u) {
        if (mask_buf[m_row_base + ulong(k) * p.mask_strides[3]] == 0u) {
          continue;
        }
      } else if (!p.is_packed && p.mask_mode == 2u) {
        mask_add = reinterpret_cast<const device float*>(
            mask_buf)[m_row_base + ulong(k) * p.mask_strides[3]];
        if (mask_add == -INFINITY) {
          continue;
        }
      }

      const ulong k_tok = p.is_packed ? ulong(k_start + uint(k)) : ulong(k);
      const ulong k_off = k_head_base + k_tok * p.k_strides[2];
      const ulong v_off = v_head_base + k_tok * p.v_strides[2];

      float qk = 0.0f;
      float dp = 0.0f;
      for (uint e = 0u; e < elems; ++e) {
        const uint d = simd_lid + e * 32u;
        if (d < D) {
          qk += q_reg[e] * static_cast<float>(K[k_off + d]);
          dp += do_reg[e] * static_cast<float>(V[v_off + d]);
        }
      }
      qk = simd_sum(qk) * p.scale;
      dp = simd_sum(dp);

      float s = qk;
      float ds_draw = 1.0f;
      if (p.softcap > 0.0f) {
        const float t =
            metal::tanh(metal::clamp(qk / p.softcap, -10.0f, 10.0f));
        s = t * p.softcap;
        ds_draw = 1.0f - t * t;
      }
      s += mask_add;

      const float prob = metal::fast::exp(s - lse_i);
      const float ds = prob * (dp - Di) * ds_draw * p.scale;

      for (uint e = 0u; e < elems; ++e) {
        const uint d = simd_lid + e * 32u;
        if (d < D) {
          dq_reg[e] += ds * static_cast<float>(K[k_off + d]);
        }
      }
    }
  }

  threadgroup float smem[kNumSimd * 256];
  for (uint e = 0u; e < elems; ++e) {
    const uint d = simd_lid + e * 32u;
    if (d < D) {
      smem[simd_gid * 256u + d] = dq_reg[e];
    }
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);

  if (simd_gid == 0u) {
    for (uint e = 0u; e < elems; ++e) {
      const uint d = simd_lid + e * 32u;
      if (d < D) {
        float acc = 0.0f;
        for (uint s = 0u; s < kNumSimd; ++s) {
          acc += smem[s * 256u + d];
        }
        dQ[q_base + d] = static_cast<T>(acc);
      }
    }
  }
}

template <typename T>
[[kernel, max_total_threads_per_threadgroup(256)]] void
flash_bwd_dkv(
    const device T* Q [[buffer(0)]],
    const device T* K [[buffer(1)]],
    const device T* V [[buffer(2)]],
    const device T* dO [[buffer(3)]],
    const device float* LSE [[buffer(4)]],
    const device float* D_vec [[buffer(5)]],
    const device uchar* mask_buf [[buffer(6)]],
    const device int* cu_seq_q [[buffer(7)]],
    const device int* cu_seq_k [[buffer(8)]],
    device T* dK [[buffer(9)]],
    device T* dV [[buffer(10)]],
    constant FlashDenseAttnParams& p [[buffer(11)]],
    uint3 tid [[threadgroup_position_in_grid]],
    uint simd_gid [[simdgroup_index_in_threadgroup]],
    uint simd_lid [[thread_index_in_simdgroup]]) {
  constexpr uint kNumSimd = 8u;
  constexpr uint kMaxElems = 8u;

  const uint k_idx = tid.x;
  const uint kv_h = tid.y;
  uint b = tid.z;
  if (k_idx >= p.Lk || kv_h >= p.H_kv || (!p.is_packed && b >= p.B)) {
    return;
  }

  uint k_local = k_idx;
  uint k_len = p.Lk;
  uint q_start = 0u;
  uint q_len = p.Lq;
  if (p.is_packed) {
    b = find_seq_idx(cu_seq_k, p.B, k_idx);
    const uint k_start = uint(cu_seq_k[b]);
    k_len = uint(cu_seq_k[b + 1]) - k_start;
    k_local = k_idx - k_start;
    q_start = uint(cu_seq_q[b]);
    q_len = uint(cu_seq_q[b + 1]) - q_start;
  }

  const uint gqa = p.H / p.H_kv;
  const uint D = p.D;
  const uint elems = (D + 31u) / 32u;

  const ulong k_base = p.is_packed
      ? (ulong(k_idx) * p.k_strides[2] + ulong(kv_h) * p.k_strides[1])
      : (ulong(b) * p.k_strides[0] + ulong(kv_h) * p.k_strides[1] + ulong(k_idx) * p.k_strides[2]);
  const ulong v_base = p.is_packed
      ? (ulong(k_idx) * p.v_strides[2] + ulong(kv_h) * p.v_strides[1])
      : (ulong(b) * p.v_strides[0] + ulong(kv_h) * p.v_strides[1] + ulong(k_idx) * p.v_strides[2]);

  thread float k_reg[kMaxElems];
  thread float v_reg[kMaxElems];
  thread float dk_reg[kMaxElems];
  thread float dv_reg[kMaxElems];
  for (uint e = 0u; e < elems; ++e) {
    const uint d = simd_lid + e * 32u;
    k_reg[e] = (d < D) ? static_cast<float>(K[k_base + d]) : 0.0f;
    v_reg[e] = (d < D) ? static_cast<float>(V[v_base + d]) : 0.0f;
    dk_reg[e] = 0.0f;
    dv_reg[e] = 0.0f;
  }

  // Determine valid query range [q_lo, q_hi) that attends to k_local:
  //   k_local >= q_pos - win_left   => q_pos <= k_local + win_left
  //   k_local <= q_pos + win_right  => q_pos >= k_local - win_right
  // where q_pos = q_local + offset (offset = 0 if top-left, else k_len - q_len).
  const int pos_offset = p.causal_top_left ? 0 : (int(k_len) - int(q_len));
  const int q_lo =
      (p.win_right >= 0) ? max(0, int(k_local) - p.win_right - pos_offset) : 0;
  const int q_hi = (p.win_left >= 0)
      ? min(int(q_len), int(k_local) + p.win_left - pos_offset + 1)
      : int(q_len);

  for (uint g = 0u; g < gqa; ++g) {
    const uint h = kv_h * gqa + g;
    const ulong q_head_base = p.is_packed
        ? (ulong(h) * p.q_strides[1])
        : (ulong(b) * p.q_strides[0] + ulong(h) * p.q_strides[1]);
    const ulong do_head_base = p.is_packed
        ? (ulong(h) * p.o_strides[1])
        : (ulong(b) * p.o_strides[0] + ulong(h) * p.o_strides[1]);
    const ulong lse_head_base = p.is_packed
        ? (ulong(h) * p.lse_strides[1])
        : (ulong(b) * p.lse_strides[0] + ulong(h) * p.lse_strides[1]);
    const ulong m_head_base =
        ulong(b) * p.mask_strides[0] + ulong(h) * p.mask_strides[1];

    for (int qi = q_lo + int(simd_gid); qi < q_hi; qi += int(kNumSimd)) {
      const ulong q_tok = p.is_packed ? ulong(q_start + uint(qi)) : ulong(qi);
      const ulong lse_off = lse_head_base + q_tok * p.lse_strides[2];
      const float lse_i = LSE[lse_off];
      if (lse_i == -INFINITY) {
        continue;
      }

      float mask_add = 0.0f;
      if (!p.is_packed && p.mask_mode == 1u) {
        if (mask_buf[m_head_base + ulong(qi) * p.mask_strides[2] +
                     ulong(k_idx) * p.mask_strides[3]] == 0u) {
          continue;
        }
      } else if (!p.is_packed && p.mask_mode == 2u) {
        mask_add = reinterpret_cast<const device float*>(
            mask_buf)[m_head_base + ulong(qi) * p.mask_strides[2] +
                      ulong(k_idx) * p.mask_strides[3]];
        if (mask_add == -INFINITY) {
          continue;
        }
      }

      const ulong q_off = q_head_base + q_tok * p.q_strides[2];
      const ulong do_off = do_head_base + q_tok * p.o_strides[2];

      float qk = 0.0f;
      float dp = 0.0f;
      for (uint e = 0u; e < elems; ++e) {
        const uint d = simd_lid + e * 32u;
        if (d < D) {
          qk += static_cast<float>(Q[q_off + d]) * k_reg[e];
          dp += static_cast<float>(dO[do_off + d]) * v_reg[e];
        }
      }
      qk = simd_sum(qk) * p.scale;
      dp = simd_sum(dp);

      float s = qk;
      float ds_draw = 1.0f;
      if (p.softcap > 0.0f) {
        const float t =
            metal::tanh(metal::clamp(qk / p.softcap, -10.0f, 10.0f));
        s = t * p.softcap;
        ds_draw = 1.0f - t * t;
      }
      s += mask_add;

      const float prob = metal::fast::exp(s - lse_i);
      const float Di = D_vec[lse_off];
      const float ds = prob * (dp - Di) * ds_draw * p.scale;

      for (uint e = 0u; e < elems; ++e) {
        const uint d = simd_lid + e * 32u;
        if (d < D) {
          dk_reg[e] += ds * static_cast<float>(Q[q_off + d]);
          dv_reg[e] += prob * static_cast<float>(dO[do_off + d]);
        }
      }
    }
  }

  // Reuse one 8 KiB shared buffer sequentially for dK then dV reductions.
  threadgroup float smem[kNumSimd * 256];
  for (uint e = 0u; e < elems; ++e) {
    const uint d = simd_lid + e * 32u;
    if (d < D) {
      smem[simd_gid * 256u + d] = dk_reg[e];
    }
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);

  if (simd_gid == 0u) {
    for (uint e = 0u; e < elems; ++e) {
      const uint d = simd_lid + e * 32u;
      if (d < D) {
        float acc = 0.0f;
        for (uint s = 0u; s < kNumSimd; ++s) {
          acc += smem[s * 256u + d];
        }
        dK[k_base + d] = static_cast<T>(acc);
      }
    }
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);

  for (uint e = 0u; e < elems; ++e) {
    const uint d = simd_lid + e * 32u;
    if (d < D) {
      smem[simd_gid * 256u + d] = dv_reg[e];
    }
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);

  if (simd_gid == 0u) {
    for (uint e = 0u; e < elems; ++e) {
      const uint d = simd_lid + e * 32u;
      if (d < D) {
        float acc = 0.0f;
        for (uint s = 0u; s < kNumSimd; ++s) {
          acc += smem[s * 256u + d];
        }
        dV[v_base + d] = static_cast<T>(acc);
      }
    }
  }
}

// ---------------------------------------------------------------------------
// 5. Tiled Mixed-Precision simdgroup_matrix FlashAttention-2 Backward
//    (dQ: BQ=32, BK=32, WM=4; dK/dV: BK=32, BQ=16, WM=4; zero atomics, GQA,
//     causal top-left/bottom-right, sliding window, softcap, BD in {64, 128})
// ---------------------------------------------------------------------------

namespace bwd_tiled_detail {

inline constexpr short2 mma8_coord(ushort simd_lane_id) {
  const short qid = short(simd_lane_id >> 2);
  const short fm = (qid & 4) + short((simd_lane_id >> 1) & 3);
  const short fn = ((qid & 2) << 1) + short((simd_lane_id & 1) << 1);
  return short2(fn, fm);
}

// Cooperative 128-bit vectorized row loader (VEC = 8 for 16-bit, 4 for float).
template <typename T, short BROWS, short BD, short LD_DST, short TGP_SIZE>
inline void load_tile_16b(
    const device T* src,
    ulong src_ld,
    threadgroup T* dst,
    int valid_rows,
    bool aligned16,
    short thread_idx) {
  constexpr short VEC = 16 / short(sizeof(T));
  constexpr short VEC_COLS = BD / VEC;
  constexpr short TOTAL_VECS = BROWS * VEC_COLS;
  if (aligned16) {
    #pragma unroll
    for (short idx = thread_idx; idx < TOTAL_VECS; idx += TGP_SIZE) {
      const short r = idx / VEC_COLS;
      const short c = (idx % VEC_COLS) * VEC;
      threadgroup uint4* dptr =
          reinterpret_cast<threadgroup uint4*>(dst + int(r) * LD_DST + int(c));
      if (int(r) < valid_rows) {
        *dptr = *reinterpret_cast<const device uint4*>(
            src + ulong(r) * src_ld + ulong(c));
      } else {
        *dptr = uint4(0u);
      }
    }
  } else {
    #pragma unroll
    for (short idx = thread_idx; idx < TOTAL_VECS; idx += TGP_SIZE) {
      const short r = idx / VEC_COLS;
      const short c = (idx % VEC_COLS) * VEC;
      threadgroup T* dptr = dst + int(r) * LD_DST + int(c);
      if (int(r) < valid_rows) {
        const device T* sptr = src + ulong(r) * src_ld + ulong(c);
        #pragma unroll
        for (short j = 0; j < VEC; ++j) {
          dptr[j] = sptr[j];
        }
      } else {
        #pragma unroll
        for (short j = 0; j < VEC; ++j) {
          dptr[j] = T(0);
        }
      }
    }
  }
}

} // namespace bwd_tiled_detail

// Tiled simdgroup_matrix FlashAttention-2 forward returning (O, LSE) for
// float, half, and bfloat (BD in {32, 64, 128}; GQA, causal/window, softcap).
template <typename T, int BD>
[[kernel, max_total_threads_per_threadgroup(128)]] void
flash_fwd_lse_tiled(
    const device T* Q [[buffer(0)]],
    const device T* K [[buffer(1)]],
    const device T* V [[buffer(2)]],
    device T* O [[buffer(3)]],
    device float* LSE [[buffer(4)]],
    constant FlashDenseAttnParams& p [[buffer(5)]],
    uint3 tid [[threadgroup_position_in_grid]],
    uint simd_gid [[simdgroup_index_in_threadgroup]],
    uint simd_lid [[thread_index_in_simdgroup]]) {
  constexpr short BQ = 32;
  constexpr short BK = (sizeof(T) == 4 && BD > 64) ? 16 : 32;
  constexpr short TGP_SIZE = 128;
  constexpr short TK = BK / 8;
  constexpr short TD = BD / 8;
  constexpr short PAD = (sizeof(T) == 4) ? 4 : 8;
  constexpr short LD = BD + PAD;
  constexpr ulong AL_MASK = ulong(16 / sizeof(T) - 1);
  constexpr int KV_ELEMS = 2 * int(BK) * int(LD);
  constexpr int Q_ELEMS = int(BQ) * int(LD);
  constexpr int SMEM_UINT4S =
      (((KV_ELEMS > Q_ELEMS) ? KV_ELEMS : Q_ELEMS) * int(sizeof(T)) + 15) / 16;

  using MatT = metal::simdgroup_matrix<T, 8, 8>;
  using MatF = metal::simdgroup_matrix<float, 8, 8>;

  const int qb = int(tid.x);
  const uint h = tid.y;
  const uint b = tid.z;
  const int q_block_start = qb * int(BQ);
  if (q_block_start >= int(p.Lq) || h >= p.H || b >= p.B) {
    return;
  }

  const int q_block_end = min(q_block_start + int(BQ), int(p.Lq));
  const int q_valid = q_block_end - q_block_start;
  const uint gqa = p.H / p.H_kv;
  const uint kv_h = h / gqa;

  const ulong q_base = ulong(b) * p.q_strides[0] + ulong(h) * p.q_strides[1] +
      ulong(q_block_start) * p.q_strides[2];
  const ulong k_head_base =
      ulong(b) * p.k_strides[0] + ulong(kv_h) * p.k_strides[1];
  const ulong v_head_base =
      ulong(b) * p.v_strides[0] + ulong(kv_h) * p.v_strides[1];
  const ulong lse_head_base =
      ulong(b) * p.lse_strides[0] + ulong(h) * p.lse_strides[1];

  const bool q_al =
      ((q_base & AL_MASK) == 0ul) && ((p.q_strides[2] & AL_MASK) == 0ul);
  const bool k_al =
      ((k_head_base & AL_MASK) == 0ul) && ((p.k_strides[2] & AL_MASK) == 0ul);
  const bool v_al =
      ((v_head_base & AL_MASK) == 0ul) && ((p.v_strides[2] & AL_MASK) == 0ul);

  threadgroup uint4 smem_raw[SMEM_UINT4S];
  threadgroup T* smem = reinterpret_cast<threadgroup T*>(smem_raw);
  threadgroup T* kv_buf0 = smem;
  threadgroup T* kv_buf1 = smem + int(BK) * int(LD);

  const short thread_idx = short(simd_gid * 32u + simd_lid);
  const short tm = short(simd_gid) * 8;
  const short2 sc = bwd_tiled_detail::mma8_coord(ushort(simd_lid));
  const short sn = sc.x;
  const short sm = sc.y;
  const int sg_row_start = q_block_start + int(tm);
  const int row_pos = sg_row_start + int(sm);

  bwd_tiled_detail::load_tile_16b<T, BQ, BD, LD, TGP_SIZE>(
      Q + q_base, p.q_strides[2], smem, q_valid, q_al, thread_idx);
  threadgroup_barrier(mem_flags::mem_threadgroup);

  MatT Q_reg[TD];
  MatF O_mat[TD];
  #pragma unroll
  for (short d = 0; d < TD; ++d) {
    simdgroup_load(Q_reg[d], smem + int(tm) * LD + int(d) * 8, ulong(LD));
    O_mat[d] = make_filled_simdgroup_matrix<float, 8>(0.0f);
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);

  const int pos_offset = p.causal_top_left ? 0 : (int(p.Lk) - int(p.Lq));
  const int q_pos_min = q_block_start + pos_offset;
  const int q_pos_max = (q_block_end - 1) + pos_offset;
  const int k_min = (p.win_left >= 0) ? max(0, q_pos_min - p.win_left) : 0;
  const int k_max =
      (p.win_right >= 0) ? min(int(p.Lk), q_pos_max + p.win_right + 1) : int(p.Lk);
  const int kb_start = k_min / int(BK);
  const int kb_end =
      (k_max > k_min) ? ((k_max + int(BK) - 1) / int(BK)) : kb_start;

  constexpr float kLog2E = 1.44269504088896340736f;
  const bool use_softcap = (p.softcap > 0.0f);
  const int q_pos = row_pos + pos_offset;

  float m_i = -INFINITY;
  float l_i = 0.0f;

  for (int kb = kb_start; kb < kb_end; ++kb) {
    const int k_start = kb * int(BK);
    const int k_valid = min(int(p.Lk) - k_start, int(BK));

    bwd_tiled_detail::load_tile_16b<T, BK, BD, LD, TGP_SIZE>(
        K + k_head_base + ulong(k_start) * p.k_strides[2],
        p.k_strides[2], kv_buf0, k_valid, k_al, thread_idx);
    bwd_tiled_detail::load_tile_16b<T, BK, BD, LD, TGP_SIZE>(
        V + v_head_base + ulong(k_start) * p.v_strides[2],
        p.v_strides[2], kv_buf1, k_valid, v_al, thread_idx);
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (sg_row_start < int(p.Lq)) {
      MatF S_mat[TK];
      #pragma unroll
      for (short k = 0; k < TK; ++k) {
        S_mat[k] = make_filled_simdgroup_matrix<float, 8>(0.0f);
      }

      #pragma unroll
      for (short d = 0; d < TD; ++d) {
        MatT k_frag[TK];
        #pragma unroll
        for (short k = 0; k < TK; ++k) {
          simdgroup_load(k_frag[k], kv_buf0 + int(k * 8) * LD + int(d) * 8,
                         ulong(LD), ulong2(0, 0), true);
        }
        #pragma unroll
        for (short k = 0; k < TK; ++k) {
          simdgroup_multiply_accumulate(S_mat[k], Q_reg[d], k_frag[k], S_mat[k]);
        }
      }

      float s_vals[TK][2];
      float tile_max = -INFINITY;
      #pragma unroll
      for (short k = 0; k < TK; ++k) {
        #pragma unroll
        for (short jj = 0; jj < 2; ++jj) {
          const int col = k_start + int(k) * 8 + int(sn) + int(jj);
          const bool valid =
              (row_pos < int(p.Lq)) && (col < int(p.Lk)) &&
              (p.win_left < 0 || col >= q_pos - p.win_left) &&
              (p.win_right < 0 || col <= q_pos + p.win_right);
          float s = -INFINITY;
          if (valid) {
            float qk = S_mat[k].thread_elements()[jj] * p.scale;
            if (use_softcap) {
              qk = metal::tanh(metal::clamp(qk / p.softcap, -10.0f, 10.0f)) *
                   p.softcap;
            }
            s = qk;
            tile_max = max(tile_max, s);
          }
          s_vals[k][jj] = s;
        }
      }

      tile_max = max(tile_max, simd_shuffle_xor(tile_max, 1));
      tile_max = max(tile_max, simd_shuffle_xor(tile_max, 8));

      const float m_new = max(m_i, tile_max);
      const float factor = (m_i == -INFINITY)
          ? 0.0f
          : ((m_new > m_i) ? metal::fast::exp2((m_i - m_new) * kLog2E) : 1.0f);
      if (m_i != -INFINITY && m_new > m_i) {
        #pragma unroll
        for (short d = 0; d < TD; ++d) {
          O_mat[d].thread_elements()[0] *= factor;
          O_mat[d].thread_elements()[1] *= factor;
        }
      }

      MatT P_mat[TK];
      float tile_sum = 0.0f;
      #pragma unroll
      for (short k = 0; k < TK; ++k) {
        #pragma unroll
        for (short jj = 0; jj < 2; ++jj) {
          const float s = s_vals[k][jj];
          const float prob = (s > -INFINITY && m_new > -INFINITY)
              ? metal::fast::exp2((s - m_new) * kLog2E)
              : 0.0f;
          P_mat[k].thread_elements()[jj] = static_cast<T>(prob);
          tile_sum += prob;
        }
      }
      tile_sum += simd_shuffle_xor(tile_sum, 1);
      tile_sum += simd_shuffle_xor(tile_sum, 8);
      l_i = l_i * factor + tile_sum;
      m_i = m_new;

      #pragma unroll
      for (short k = 0; k < TK; ++k) {
        #pragma unroll
        for (short d0 = 0; d0 < TD; d0 += 4) {
          MatT v_f[4];
          #pragma unroll
          for (short dc = 0; dc < 4; ++dc) {
            simdgroup_load(v_f[dc], kv_buf1 + int(k * 8) * LD + int((d0 + dc) * 8),
                           ulong(LD));
          }
          #pragma unroll
          for (short dc = 0; dc < 4; ++dc) {
            simdgroup_multiply_accumulate(
                O_mat[d0 + dc], P_mat[k], v_f[dc], O_mat[d0 + dc]);
          }
        }
      }
    }

    if (kb + 1 < kb_end) {
      threadgroup_barrier(mem_flags::mem_threadgroup);
    }
  }

  if (row_pos < int(p.Lq)) {
    const float inv_l = (l_i > 0.0f) ? (1.0f / l_i) : 0.0f;
    device T* o_row =
        O + ulong(b) * p.o_strides[0] + ulong(h) * p.o_strides[1] +
        ulong(row_pos) * p.o_strides[2] + ulong(sn);
    #pragma unroll
    for (short d = 0; d < TD; ++d) {
      o_row[int(d) * 8 + 0] =
          static_cast<T>(O_mat[d].thread_elements()[0] * inv_l);
      o_row[int(d) * 8 + 1] =
          static_cast<T>(O_mat[d].thread_elements()[1] * inv_l);
    }
    if (sn == 0) {
      const ulong loff = lse_head_base + ulong(row_pos) * p.lse_strides[2];
      LSE[loff] = (l_i > 0.0f) ? (m_i + metal::log(l_i)) : -INFINITY;
    }
  }
}

template <typename T, int BD>
[[kernel, max_total_threads_per_threadgroup(128)]] void
flash_bwd_dq_tiled(
    const device T* Q [[buffer(0)]],
    const device T* K [[buffer(1)]],
    const device T* V [[buffer(2)]],
    const device T* dO [[buffer(3)]],
    const device float* LSE [[buffer(4)]],
    const device float* D_vec [[buffer(5)]],
    device T* dQ [[buffer(6)]],
    constant FlashDenseAttnParams& p [[buffer(7)]],
    uint3 tid [[threadgroup_position_in_grid]],
    uint simd_gid [[simdgroup_index_in_threadgroup]],
    uint simd_lid [[thread_index_in_simdgroup]]) {
  constexpr short BQ = 32;
  constexpr short BK = (sizeof(T) == 4 && BD > 64) ? 16 : 32;
  constexpr short TGP_SIZE = 128;
  constexpr short TK = BK / 8; // 4 or 2
  constexpr short TD = BD / 8; // 4, 8, or 16
  constexpr short PAD = (sizeof(T) == 4) ? 4 : 8;
  constexpr short LD = BD + PAD;
  constexpr ulong AL_MASK = ulong(16 / sizeof(T) - 1);
  constexpr int KV_ELEMS = 2 * int(BK) * int(LD);
  constexpr int Q_ELEMS = (BK >= BQ) ? (2 * int(BQ) * int(LD)) : (int(BQ) * int(LD));
  constexpr int SMEM_UINT4S =
      (((KV_ELEMS > Q_ELEMS) ? KV_ELEMS : Q_ELEMS) * int(sizeof(T)) + 15) / 16;

  using MatT = metal::simdgroup_matrix<T, 8, 8>;
  using MatF = metal::simdgroup_matrix<float, 8, 8>;

  const int qb = int(tid.x);
  const uint h = tid.y;
  const uint b = tid.z;
  const int q_block_start = qb * int(BQ);
  if (q_block_start >= int(p.Lq) || h >= p.H || b >= p.B) {
    return;
  }

  const int q_block_end = min(q_block_start + int(BQ), int(p.Lq));
  const int q_valid = q_block_end - q_block_start;
  const uint gqa = p.H / p.H_kv;
  const uint kv_h = h / gqa;

  const ulong q_base = ulong(b) * p.q_strides[0] + ulong(h) * p.q_strides[1] +
      ulong(q_block_start) * p.q_strides[2];
  const ulong do_base = ulong(b) * p.o_strides[0] + ulong(h) * p.o_strides[1] +
      ulong(q_block_start) * p.o_strides[2];
  const ulong k_head_base =
      ulong(b) * p.k_strides[0] + ulong(kv_h) * p.k_strides[1];
  const ulong v_head_base =
      ulong(b) * p.v_strides[0] + ulong(kv_h) * p.v_strides[1];
  const ulong lse_head_base =
      ulong(b) * p.lse_strides[0] + ulong(h) * p.lse_strides[1];

  const bool q_al =
      ((q_base & AL_MASK) == 0ul) && ((p.q_strides[2] & AL_MASK) == 0ul);
  const bool do_al =
      ((do_base & AL_MASK) == 0ul) && ((p.o_strides[2] & AL_MASK) == 0ul);
  const bool k_al =
      ((k_head_base & AL_MASK) == 0ul) && ((p.k_strides[2] & AL_MASK) == 0ul);
  const bool v_al =
      ((v_head_base & AL_MASK) == 0ul) && ((p.v_strides[2] & AL_MASK) == 0ul);

  threadgroup uint4 smem_raw[SMEM_UINT4S];
  threadgroup T* smem = reinterpret_cast<threadgroup T*>(smem_raw);
  threadgroup T* buf0 = smem;
  threadgroup T* buf1 = smem + int(BK) * int(LD);

  const short thread_idx = short(simd_gid * 32u + simd_lid);
  const short tm = short(simd_gid) * 8;
  const short2 sc = bwd_tiled_detail::mma8_coord(ushort(simd_lid));
  const short sn = sc.x;
  const short sm = sc.y;
  const int sg_row_start = q_block_start + int(tm);
  const int row_pos = sg_row_start + int(sm);

  // Stage Q and dO into smem once, load into registers, then reuse smem for K/V.
  MatT Q_reg[TD];
  MatT dO_reg[TD];
  MatF dQ_mat[TD];
  if IF_CONSTEXPR (BK >= BQ) {
    bwd_tiled_detail::load_tile_16b<T, BQ, BD, LD, TGP_SIZE>(
        Q + q_base, p.q_strides[2], buf0, q_valid, q_al, thread_idx);
    bwd_tiled_detail::load_tile_16b<T, BQ, BD, LD, TGP_SIZE>(
        dO + do_base, p.o_strides[2], buf1, q_valid, do_al, thread_idx);
    threadgroup_barrier(mem_flags::mem_threadgroup);

    #pragma unroll
    for (short d = 0; d < TD; ++d) {
      simdgroup_load(Q_reg[d], buf0 + int(tm) * LD + int(d) * 8, ulong(LD));
      simdgroup_load(dO_reg[d], buf1 + int(tm) * LD + int(d) * 8, ulong(LD));
      dQ_mat[d] = make_filled_simdgroup_matrix<float, 8>(0.0f);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
  } else {
    bwd_tiled_detail::load_tile_16b<T, BQ, BD, LD, TGP_SIZE>(
        Q + q_base, p.q_strides[2], smem, q_valid, q_al, thread_idx);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    #pragma unroll
    for (short d = 0; d < TD; ++d) {
      simdgroup_load(Q_reg[d], smem + int(tm) * LD + int(d) * 8, ulong(LD));
      dQ_mat[d] = make_filled_simdgroup_matrix<float, 8>(0.0f);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    bwd_tiled_detail::load_tile_16b<T, BQ, BD, LD, TGP_SIZE>(
        dO + do_base, p.o_strides[2], smem, q_valid, do_al, thread_idx);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    #pragma unroll
    for (short d = 0; d < TD; ++d) {
      simdgroup_load(dO_reg[d], smem + int(tm) * LD + int(d) * 8, ulong(LD));
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
  }

  float lse_row = -INFINITY;
  float D_row = 0.0f;
  if (row_pos < int(p.Lq)) {
    const ulong loff = lse_head_base + ulong(row_pos) * p.lse_strides[2];
    lse_row = LSE[loff];
    D_row = D_vec[loff];
  }

  const int pos_offset = p.causal_top_left ? 0 : (int(p.Lk) - int(p.Lq));
  const int q_pos_min = q_block_start + pos_offset;
  const int q_pos_max = (q_block_end - 1) + pos_offset;
  const int k_min = (p.win_left >= 0) ? max(0, q_pos_min - p.win_left) : 0;
  const int k_max =
      (p.win_right >= 0) ? min(int(p.Lk), q_pos_max + p.win_right + 1) : int(p.Lk);
  const int kb_start = k_min / int(BK);
  const int kb_end =
      (k_max > k_min) ? ((k_max + int(BK) - 1) / int(BK)) : kb_start;

  constexpr float kLog2E = 1.44269504088896340736f;
  const bool use_softcap = (p.softcap > 0.0f);
  const int q_pos = row_pos + pos_offset;

  for (int kb = kb_start; kb < kb_end; ++kb) {
    const int k_start = kb * int(BK);
    const int k_valid = min(int(p.Lk) - k_start, int(BK));

    bwd_tiled_detail::load_tile_16b<T, BK, BD, LD, TGP_SIZE>(
        K + k_head_base + ulong(k_start) * p.k_strides[2],
        p.k_strides[2], buf0, k_valid, k_al, thread_idx);
    bwd_tiled_detail::load_tile_16b<T, BK, BD, LD, TGP_SIZE>(
        V + v_head_base + ulong(k_start) * p.v_strides[2],
        p.v_strides[2], buf1, k_valid, v_al, thread_idx);
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (sg_row_start < int(p.Lq)) {
      MatF S_mat[TK];
      MatF dP_mat[TK];
      #pragma unroll
      for (short k = 0; k < TK; ++k) {
        S_mat[k] = make_filled_simdgroup_matrix<float, 8>(0.0f);
        dP_mat[k] = make_filled_simdgroup_matrix<float, 8>(0.0f);
      }

      #pragma unroll
      for (short d = 0; d < TD; ++d) {
        MatT k_frag[TK];
        MatT v_frag[TK];
        #pragma unroll
        for (short k = 0; k < TK; ++k) {
          simdgroup_load(k_frag[k], buf0 + int(k * 8) * LD + int(d) * 8,
                         ulong(LD), ulong2(0, 0), true);
          simdgroup_load(v_frag[k], buf1 + int(k * 8) * LD + int(d) * 8,
                         ulong(LD), ulong2(0, 0), true);
        }
        #pragma unroll
        for (short k = 0; k < TK; ++k) {
          simdgroup_multiply_accumulate(S_mat[k], Q_reg[d], k_frag[k], S_mat[k]);
          simdgroup_multiply_accumulate(dP_mat[k], dO_reg[d], v_frag[k], dP_mat[k]);
        }
      }

      MatT dS_mat[TK];
      #pragma unroll
      for (short k = 0; k < TK; ++k) {
        #pragma unroll
        for (short jj = 0; jj < 2; ++jj) {
          const int col = k_start + int(k) * 8 + int(sn) + int(jj);
          const bool valid =
              (row_pos < int(p.Lq)) && (col < int(p.Lk)) && (lse_row != -INFINITY) &&
              (p.win_left < 0 || col >= q_pos - p.win_left) &&
              (p.win_right < 0 || col <= q_pos + p.win_right);
          float ds_val = 0.0f;
          if (valid) {
            const float qk = S_mat[k].thread_elements()[jj] * p.scale;
            float s = qk;
            float ds_draw = 1.0f;
            if (use_softcap) {
              const float t =
                  metal::tanh(metal::clamp(qk / p.softcap, -10.0f, 10.0f));
              s = t * p.softcap;
              ds_draw = 1.0f - t * t;
            }
            const float prob = metal::fast::exp2((s - lse_row) * kLog2E);
            ds_val = prob * (dP_mat[k].thread_elements()[jj] - D_row) * ds_draw;
          }
          dS_mat[k].thread_elements()[jj] = static_cast<T>(ds_val);
        }
      }

      // dQ += dS_unscaled @ K (scale applied once in epilogue for FP16 range).
      #pragma unroll
      for (short k = 0; k < TK; ++k) {
        #pragma unroll
        for (short d0 = 0; d0 < TD; d0 += 4) {
          MatT k_f[4];
          #pragma unroll
          for (short dc = 0; dc < 4; ++dc) {
            simdgroup_load(k_f[dc], buf0 + int(k * 8) * LD + int((d0 + dc) * 8),
                           ulong(LD));
          }
          #pragma unroll
          for (short dc = 0; dc < 4; ++dc) {
            simdgroup_multiply_accumulate(
                dQ_mat[d0 + dc], dS_mat[k], k_f[dc], dQ_mat[d0 + dc]);
          }
        }
      }
    }

    if (kb + 1 < kb_end) {
      threadgroup_barrier(mem_flags::mem_threadgroup);
    }
  }

  if (row_pos < int(p.Lq)) {
    device T* dq_row =
        dQ + ulong(b) * p.q_strides[0] + ulong(h) * p.q_strides[1] +
        ulong(row_pos) * p.q_strides[2] + ulong(sn);
    #pragma unroll
    for (short d = 0; d < TD; ++d) {
      dq_row[int(d) * 8 + 0] =
          static_cast<T>(dQ_mat[d].thread_elements()[0] * p.scale);
      dq_row[int(d) * 8 + 1] =
          static_cast<T>(dQ_mat[d].thread_elements()[1] * p.scale);
    }
  }
}

template <typename T, int BD>
[[kernel, max_total_threads_per_threadgroup(128)]] void
flash_bwd_dkv_tiled(
    const device T* Q [[buffer(0)]],
    const device T* K [[buffer(1)]],
    const device T* V [[buffer(2)]],
    const device T* dO [[buffer(3)]],
    const device float* LSE [[buffer(4)]],
    const device float* D_vec [[buffer(5)]],
    device T* dK [[buffer(6)]],
    device T* dV [[buffer(7)]],
    constant FlashDenseAttnParams& p [[buffer(8)]],
    uint3 tid [[threadgroup_position_in_grid]],
    uint simd_gid [[simdgroup_index_in_threadgroup]],
    uint simd_lid [[thread_index_in_simdgroup]]) {
  constexpr bool kSmallTile = (sizeof(T) == 4 && BD > 64);
  constexpr short BK = kSmallTile ? 16 : 32;
  constexpr short BQ = kSmallTile ? 8 : 16;
  constexpr short TGP_SIZE = kSmallTile ? 64 : 128;
  constexpr short TQ = BQ / 8; // 1 or 2
  constexpr short TD = BD / 8; // 4, 8, or 16
  constexpr short PAD = (sizeof(T) == 4) ? 4 : 8;
  constexpr short LD = BD + PAD;
  constexpr ulong AL_MASK = ulong(16 / sizeof(T) - 1);
  constexpr int SMEM_UINT4S =
      (((2 * int(BK) + 2 * int(BQ)) * int(LD)) * int(sizeof(T)) + 15) / 16;

  using MatT = metal::simdgroup_matrix<T, 8, 8>;
  using MatF = metal::simdgroup_matrix<float, 8, 8>;

  const int kb = int(tid.x);
  const uint kv_h = tid.y;
  const uint b = tid.z;
  const int k_block_start = kb * int(BK);
  if (k_block_start >= int(p.Lk) || kv_h >= p.H_kv || b >= p.B) {
    return;
  }

  const int k_block_end = min(k_block_start + int(BK), int(p.Lk));
  const int k_valid = k_block_end - k_block_start;
  const uint gqa = p.H / p.H_kv;

  const ulong k_base = ulong(b) * p.k_strides[0] + ulong(kv_h) * p.k_strides[1] +
      ulong(k_block_start) * p.k_strides[2];
  const ulong v_base = ulong(b) * p.v_strides[0] + ulong(kv_h) * p.v_strides[1] +
      ulong(k_block_start) * p.v_strides[2];
  const bool k_al =
      ((k_base & AL_MASK) == 0ul) && ((p.k_strides[2] & AL_MASK) == 0ul);
  const bool v_al =
      ((v_base & AL_MASK) == 0ul) && ((p.v_strides[2] & AL_MASK) == 0ul);

  threadgroup uint4 smem_raw[SMEM_UINT4S];
  threadgroup T* smem = reinterpret_cast<threadgroup T*>(smem_raw);
  threadgroup T* Ks = smem;
  threadgroup T* Vs = smem + int(BK) * int(LD);
  threadgroup T* Qs = smem + int(2 * BK) * int(LD);
  threadgroup T* dOs = smem + int(2 * BK + BQ) * int(LD);
  threadgroup float smem_lse[BQ];
  threadgroup float smem_d[BQ];

  const short thread_idx = short(simd_gid * 32u + simd_lid);
  const short tm = short(simd_gid) * 8;
  const short2 sc = bwd_tiled_detail::mma8_coord(ushort(simd_lid));
  const short sn = sc.x;
  const short sm = sc.y;
  const int sg_k_start = k_block_start + int(tm);
  const int k_row = sg_k_start + int(sm);

  // Load K and V block once into smem (persists across all Q blocks and GQA heads).
  bwd_tiled_detail::load_tile_16b<T, BK, BD, LD, TGP_SIZE>(
      K + k_base, p.k_strides[2], Ks, k_valid, k_al, thread_idx);
  bwd_tiled_detail::load_tile_16b<T, BK, BD, LD, TGP_SIZE>(
      V + v_base, p.v_strides[2], Vs, k_valid, v_al, thread_idx);

  MatF dK_mat[TD];
  MatF dV_mat[TD];
  #pragma unroll
  for (short d = 0; d < TD; ++d) {
    dK_mat[d] = make_filled_simdgroup_matrix<float, 8>(0.0f);
    dV_mat[d] = make_filled_simdgroup_matrix<float, 8>(0.0f);
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);

  const int pos_offset = p.causal_top_left ? 0 : (int(p.Lk) - int(p.Lq));
  const int q_min =
      (p.win_right >= 0) ? max(0, k_block_start - p.win_right - pos_offset) : 0;
  const int q_max = (p.win_left >= 0)
      ? min(int(p.Lq), (k_block_end - 1) + p.win_left - pos_offset + 1)
      : int(p.Lq);
  const int qb_start = q_min / int(BQ);
  const int qb_end =
      (q_max > q_min) ? ((q_max + int(BQ) - 1) / int(BQ)) : qb_start;

  constexpr float kLog2E = 1.44269504088896340736f;
  const bool use_softcap = (p.softcap > 0.0f);

  for (uint g = 0u; g < gqa; ++g) {
    const uint h = kv_h * gqa + g;
    const ulong q_head_base =
        ulong(b) * p.q_strides[0] + ulong(h) * p.q_strides[1];
    const ulong do_head_base =
        ulong(b) * p.o_strides[0] + ulong(h) * p.o_strides[1];
    const ulong lse_head_base =
        ulong(b) * p.lse_strides[0] + ulong(h) * p.lse_strides[1];
    const bool q_al =
        ((q_head_base & AL_MASK) == 0ul) && ((p.q_strides[2] & AL_MASK) == 0ul);
    const bool do_al =
        ((do_head_base & AL_MASK) == 0ul) && ((p.o_strides[2] & AL_MASK) == 0ul);

    for (int qb = qb_start; qb < qb_end; ++qb) {
      const int q_start = qb * int(BQ);
      const int q_valid = min(int(p.Lq) - q_start, int(BQ));

      bwd_tiled_detail::load_tile_16b<T, BQ, BD, LD, TGP_SIZE>(
          Q + q_head_base + ulong(q_start) * p.q_strides[2],
          p.q_strides[2], Qs, q_valid, q_al, thread_idx);
      bwd_tiled_detail::load_tile_16b<T, BQ, BD, LD, TGP_SIZE>(
          dO + do_head_base + ulong(q_start) * p.o_strides[2],
          p.o_strides[2], dOs, q_valid, do_al, thread_idx);
      if (thread_idx < BQ) {
        if (int(thread_idx) < q_valid) {
          const ulong loff =
              lse_head_base + ulong(q_start + int(thread_idx)) * p.lse_strides[2];
          smem_lse[thread_idx] = LSE[loff];
          smem_d[thread_idx] = D_vec[loff];
        } else {
          smem_lse[thread_idx] = -INFINITY;
          smem_d[thread_idx] = 0.0f;
        }
      }
      threadgroup_barrier(mem_flags::mem_threadgroup);

      if (sg_k_start < int(p.Lk)) {
        MatF ST_mat[TQ];
        MatF dPT_mat[TQ];
        #pragma unroll
        for (short q = 0; q < TQ; ++q) {
          ST_mat[q] = make_filled_simdgroup_matrix<float, 8>(0.0f);
          dPT_mat[q] = make_filled_simdgroup_matrix<float, 8>(0.0f);
        }

        // S^T = K @ Q^T, dP^T = V @ dO^T
        #pragma unroll
        for (short d = 0; d < TD; ++d) {
          MatT k_frag, v_frag;
          simdgroup_load(k_frag, Ks + int(tm) * LD + int(d) * 8, ulong(LD));
          simdgroup_load(v_frag, Vs + int(tm) * LD + int(d) * 8, ulong(LD));
          MatT q_frag[TQ];
          MatT do_frag[TQ];
          #pragma unroll
          for (short q = 0; q < TQ; ++q) {
            simdgroup_load(q_frag[q], Qs + int(q * 8) * LD + int(d) * 8,
                           ulong(LD), ulong2(0, 0), true);
            simdgroup_load(do_frag[q], dOs + int(q * 8) * LD + int(d) * 8,
                           ulong(LD), ulong2(0, 0), true);
          }
          #pragma unroll
          for (short q = 0; q < TQ; ++q) {
            simdgroup_multiply_accumulate(ST_mat[q], k_frag, q_frag[q], ST_mat[q]);
            simdgroup_multiply_accumulate(
                dPT_mat[q], v_frag, do_frag[q], dPT_mat[q]);
          }
        }

        MatT PT_mat[TQ];
        MatT dST_mat[TQ];
        #pragma unroll
        for (short q = 0; q < TQ; ++q) {
          #pragma unroll
          for (short jj = 0; jj < 2; ++jj) {
            const int q_local = int(q) * 8 + int(sn) + int(jj);
            const int q_idx = q_start + q_local;
            const int q_pos = q_idx + pos_offset;
            const float lse_q = smem_lse[q_local];
            const bool valid =
                (k_row < int(p.Lk)) && (q_idx < int(p.Lq)) && (lse_q != -INFINITY) &&
                (p.win_left < 0 || k_row >= q_pos - p.win_left) &&
                (p.win_right < 0 || k_row <= q_pos + p.win_right);
            float prob_val = 0.0f;
            float ds_val = 0.0f;
            if (valid) {
              const float qk = ST_mat[q].thread_elements()[jj] * p.scale;
              float s = qk;
              float ds_draw = 1.0f;
              if (use_softcap) {
                const float t =
                    metal::tanh(metal::clamp(qk / p.softcap, -10.0f, 10.0f));
                s = t * p.softcap;
                ds_draw = 1.0f - t * t;
              }
              prob_val = metal::fast::exp2((s - lse_q) * kLog2E);
              ds_val =
                  prob_val * (dPT_mat[q].thread_elements()[jj] - smem_d[q_local]) *
                  ds_draw;
            }
            PT_mat[q].thread_elements()[jj] = static_cast<T>(prob_val);
            dST_mat[q].thread_elements()[jj] = static_cast<T>(ds_val);
          }
        }

        // dV += P^T @ dO, dK += dS_unscaled^T @ Q (scale applied in epilogue).
        #pragma unroll
        for (short q = 0; q < TQ; ++q) {
          #pragma unroll
          for (short d0 = 0; d0 < TD; d0 += 4) {
            MatT do_f[4];
            MatT q_f[4];
            #pragma unroll
            for (short dc = 0; dc < 4; ++dc) {
              simdgroup_load(do_f[dc],
                             dOs + int(q * 8) * LD + int((d0 + dc) * 8),
                             ulong(LD));
              simdgroup_load(q_f[dc],
                             Qs + int(q * 8) * LD + int((d0 + dc) * 8),
                             ulong(LD));
            }
            #pragma unroll
            for (short dc = 0; dc < 4; ++dc) {
              simdgroup_multiply_accumulate(
                  dV_mat[d0 + dc], PT_mat[q], do_f[dc], dV_mat[d0 + dc]);
              simdgroup_multiply_accumulate(
                  dK_mat[d0 + dc], dST_mat[q], q_f[dc], dK_mat[d0 + dc]);
            }
          }
        }
      }

      if (qb + 1 < qb_end || g + 1u < gqa) {
        threadgroup_barrier(mem_flags::mem_threadgroup);
      }
    }
  }

  if (k_row < int(p.Lk)) {
    device T* dk_row =
        dK + ulong(b) * p.k_strides[0] + ulong(kv_h) * p.k_strides[1] +
        ulong(k_row) * p.k_strides[2] + ulong(sn);
    device T* dv_row =
        dV + ulong(b) * p.v_strides[0] + ulong(kv_h) * p.v_strides[1] +
        ulong(k_row) * p.v_strides[2] + ulong(sn);
    #pragma unroll
    for (short d = 0; d < TD; ++d) {
      dk_row[int(d) * 8 + 0] =
          static_cast<T>(dK_mat[d].thread_elements()[0] * p.scale);
      dk_row[int(d) * 8 + 1] =
          static_cast<T>(dK_mat[d].thread_elements()[1] * p.scale);
      dv_row[int(d) * 8 + 0] = static_cast<T>(dV_mat[d].thread_elements()[0]);
      dv_row[int(d) * 8 + 1] = static_cast<T>(dV_mat[d].thread_elements()[1]);
    }
  }
}

#define INSTANTIATE_BWD_TILED(DTYPE, DIM)                                     \
  template [[host_name("flash_fwd_lse_tiled_" #DTYPE "_d" #DIM)]] kernel void \
  flash_fwd_lse_tiled<DTYPE, DIM>(                                            \
      const device DTYPE* Q [[buffer(0)]],                                    \
      const device DTYPE* K [[buffer(1)]],                                    \
      const device DTYPE* V [[buffer(2)]],                                    \
      device DTYPE* O [[buffer(3)]],                                          \
      device float* LSE [[buffer(4)]],                                        \
      constant FlashDenseAttnParams& p [[buffer(5)]],                         \
      uint3 tid [[threadgroup_position_in_grid]],                             \
      uint simd_gid [[simdgroup_index_in_threadgroup]],                       \
      uint simd_lid [[thread_index_in_simdgroup]]);                           \
  template [[host_name("flash_bwd_dq_tiled_" #DTYPE "_d" #DIM)]] kernel void  \
  flash_bwd_dq_tiled<DTYPE, DIM>(                                             \
      const device DTYPE* Q [[buffer(0)]],                                    \
      const device DTYPE* K [[buffer(1)]],                                    \
      const device DTYPE* V [[buffer(2)]],                                    \
      const device DTYPE* dO [[buffer(3)]],                                   \
      const device float* LSE [[buffer(4)]],                                  \
      const device float* D_vec [[buffer(5)]],                                \
      device DTYPE* dQ [[buffer(6)]],                                         \
      constant FlashDenseAttnParams& p [[buffer(7)]],                         \
      uint3 tid [[threadgroup_position_in_grid]],                             \
      uint simd_gid [[simdgroup_index_in_threadgroup]],                       \
      uint simd_lid [[thread_index_in_simdgroup]]);                           \
  template [[host_name("flash_bwd_dkv_tiled_" #DTYPE "_d" #DIM)]] kernel void \
  flash_bwd_dkv_tiled<DTYPE, DIM>(                                            \
      const device DTYPE* Q [[buffer(0)]],                                    \
      const device DTYPE* K [[buffer(1)]],                                    \
      const device DTYPE* V [[buffer(2)]],                                    \
      const device DTYPE* dO [[buffer(3)]],                                   \
      const device float* LSE [[buffer(4)]],                                  \
      const device float* D_vec [[buffer(5)]],                                \
      device DTYPE* dK [[buffer(6)]],                                         \
      device DTYPE* dV [[buffer(7)]],                                         \
      constant FlashDenseAttnParams& p [[buffer(8)]],                         \
      uint3 tid [[threadgroup_position_in_grid]],                             \
      uint simd_gid [[simdgroup_index_in_threadgroup]],                       \
      uint simd_lid [[thread_index_in_simdgroup]]);

INSTANTIATE_BWD_TILED(float, 32)
INSTANTIATE_BWD_TILED(float, 64)
INSTANTIATE_BWD_TILED(float, 128)
INSTANTIATE_BWD_TILED(half, 32)
INSTANTIATE_BWD_TILED(half, 64)
INSTANTIATE_BWD_TILED(half, 128)
INSTANTIATE_BWD_TILED(bfloat, 32)
INSTANTIATE_BWD_TILED(bfloat, 64)
INSTANTIATE_BWD_TILED(bfloat, 128)

// ---------------------------------------------------------------------------
// 6. Zero-Barrier Vectorized Dense FP32 Softmax Forward & Backward (Lk <= 512)
//    1 simdgroup (32 lanes) per row, 4 rows per 128-thread TG, 128-bit float4
//    loads/stores, zero threadgroup memory, zero threadgroup barriers.
// ---------------------------------------------------------------------------

struct DenseSoftmaxParams {
  uint Lq;
  uint Lk;
  uint ld_s;
  float scale;
  int win_left;
  int win_right;
  uint causal_top_left;
  uint total_rows;
};

inline bool attn_f32_is_nan(float x) {
  const uint b = as_type<uint>(x);
  return ((b & 0x7f800000u) == 0x7f800000u) && ((b & 0x007fffffu) != 0u);
}

inline bool attn_f32_is_neg_inf(float x) {
  return as_type<uint>(x) == 0xff800000u;
}

template <uint MAX_V4>
[[kernel, max_total_threads_per_threadgroup(128)]] void
sdpa_dense_softmax_inplace_f32(
    device float* S [[buffer(0)]],
    constant DenseSoftmaxParams& p [[buffer(1)]],
    uint gid [[threadgroup_position_in_grid]],
    uint simd_gid [[simdgroup_index_in_threadgroup]],
    uint simd_lid [[thread_index_in_simdgroup]]) {
  const uint row_id = gid * 4u + simd_gid;
  if (row_id >= p.total_rows) {
    return;
  }
  constexpr float kLog2E = 1.44269504088896340736f;
  const float scale_log2 = p.scale * kLog2E;
  const uint Lk = p.Lk;
  device float* row = S + ulong(row_id) * ulong(p.ld_s);

  const bool has_window = (p.win_left >= 0) || (p.win_right >= 0);
  int k_lo = 0;
  int k_hi = int(Lk);
  if (has_window) {
    const uint q_row = row_id % p.Lq;
    const int q_pos = p.causal_top_left
        ? int(q_row)
        : (int(Lk) - int(p.Lq) + int(q_row));
    k_lo = (p.win_left >= 0) ? max(0, q_pos - p.win_left) : 0;
    k_hi = (p.win_right >= 0) ? min(int(Lk), q_pos + p.win_right + 1) : int(Lk);
  }

  float4 vals[MAX_V4];
  float local_max = -INFINITY;

  if (!has_window) {
    #pragma unroll
    for (uint i = 0u; i < MAX_V4; ++i) {
      const uint col4 = (simd_lid + i * 32u) * 4u;
      float4 v(-INFINITY);
      if (col4 + 4u <= Lk) {
        v = *reinterpret_cast<const device float4*>(row + col4) * scale_log2;
        local_max = p10::metal::max(
            local_max,
            p10::metal::max(p10::metal::max(v.x, v.y), p10::metal::max(v.z, v.w)));
      } else if (col4 < Lk) {
        if (col4 + 0u < Lk) { v.x = row[col4 + 0u] * scale_log2; local_max = p10::metal::max(local_max, v.x); }
        if (col4 + 1u < Lk) { v.y = row[col4 + 1u] * scale_log2; local_max = p10::metal::max(local_max, v.y); }
        if (col4 + 2u < Lk) { v.z = row[col4 + 2u] * scale_log2; local_max = p10::metal::max(local_max, v.z); }
      }
      vals[i] = v;
    }
  } else {
    #pragma unroll
    for (uint i = 0u; i < MAX_V4; ++i) {
      const uint col4 = (simd_lid + i * 32u) * 4u;
      float4 v(-INFINITY);
      if (col4 + 4u <= Lk && int(col4) >= k_lo && int(col4 + 4u) <= k_hi) {
        v = *reinterpret_cast<const device float4*>(row + col4) * scale_log2;
        local_max = p10::metal::max(
            local_max,
            p10::metal::max(p10::metal::max(v.x, v.y), p10::metal::max(v.z, v.w)));
      } else if (col4 < Lk) {
        for (uint j = 0u; j < 4u; ++j) {
          const uint c = col4 + j;
          if (c < Lk && int(c) >= k_lo && int(c) < k_hi) {
            const float x = row[c] * scale_log2;
            v[j] = x;
            local_max = p10::metal::max(local_max, x);
          }
        }
      }
      vals[i] = v;
    }
  }

  float row_max = simd_max(local_max);
  if (simd_any(attn_f32_is_nan(local_max))) {
    row_max = NAN;
  }
  const bool valid_row = !attn_f32_is_neg_inf(row_max);
  float local_sum = 0.0f;

  #pragma unroll
  for (uint i = 0u; i < MAX_V4; ++i) {
    float4 prob(0.0f);
    if (valid_row) {
      const float4 v = vals[i];
      const bool4 mask_valid = (as_type<uint4>(v) != uint4(0xff800000u));
      prob = select(float4(0.0f), metal::fast::exp2(v - row_max), mask_valid);
      local_sum += (prob.x + prob.y) + (prob.z + prob.w);
    }
    vals[i] = prob;
  }

  const float row_sum = simd_sum(local_sum);
  const float inv_sum = (row_sum > 0.0f) ? (1.0f / row_sum) : 0.0f;

  #pragma unroll
  for (uint i = 0u; i < MAX_V4; ++i) {
    const uint col4 = (simd_lid + i * 32u) * 4u;
    const float4 out_v = vals[i] * inv_sum;
    if (col4 + 4u <= Lk) {
      *reinterpret_cast<device float4*>(row + col4) = out_v;
    } else if (col4 < Lk) {
      if (col4 + 0u < Lk) row[col4 + 0u] = out_v.x;
      if (col4 + 1u < Lk) row[col4 + 1u] = out_v.y;
      if (col4 + 2u < Lk) row[col4 + 2u] = out_v.z;
    }
  }
}

template <uint MAX_V4>
[[kernel, max_total_threads_per_threadgroup(128)]] void
sdpa_dense_softmax_bwd_inplace_f32(
    const device float* P [[buffer(0)]],
    device float* dP [[buffer(1)]],
    constant DenseSoftmaxParams& p [[buffer(2)]],
    uint gid [[threadgroup_position_in_grid]],
    uint simd_gid [[simdgroup_index_in_threadgroup]],
    uint simd_lid [[thread_index_in_simdgroup]]) {
  const uint row_id = gid * 4u + simd_gid;
  if (row_id >= p.total_rows) {
    return;
  }
  const uint Lk = p.Lk;
  const ulong off = ulong(row_id) * ulong(p.ld_s);
  const device float* p_row = P + off;
  device float* dp_row = dP + off;

  float4 pv[MAX_V4];
  float4 dpv[MAX_V4];
  float local_dot = 0.0f;

  #pragma unroll
  for (uint i = 0u; i < MAX_V4; ++i) {
    const uint col4 = (simd_lid + i * 32u) * 4u;
    float4 pr(0.0f);
    float4 dpr(0.0f);
    if (col4 + 4u <= Lk) {
      pr = *reinterpret_cast<const device float4*>(p_row + col4);
      dpr = *reinterpret_cast<const device float4*>(dp_row + col4);
      local_dot += dot(pr, dpr);
    } else if (col4 < Lk) {
      if (col4 + 0u < Lk) { pr.x = p_row[col4 + 0u]; dpr.x = dp_row[col4 + 0u]; local_dot = fma(pr.x, dpr.x, local_dot); }
      if (col4 + 1u < Lk) { pr.y = p_row[col4 + 1u]; dpr.y = dp_row[col4 + 1u]; local_dot = fma(pr.y, dpr.y, local_dot); }
      if (col4 + 2u < Lk) { pr.z = p_row[col4 + 2u]; dpr.z = dp_row[col4 + 2u]; local_dot = fma(pr.z, dpr.z, local_dot); }
    }
    pv[i] = pr;
    dpv[i] = dpr;
  }

  const float row_dot = simd_sum(local_dot);
  const float scale = p.scale;

  #pragma unroll
  for (uint i = 0u; i < MAX_V4; ++i) {
    const uint col4 = (simd_lid + i * 32u) * 4u;
    const float4 ds = (scale * pv[i]) * (dpv[i] - row_dot);
    if (col4 + 4u <= Lk) {
      *reinterpret_cast<device float4*>(dp_row + col4) = ds;
    } else if (col4 < Lk) {
      if (col4 + 0u < Lk) dp_row[col4 + 0u] = ds.x;
      if (col4 + 1u < Lk) dp_row[col4 + 1u] = ds.y;
      if (col4 + 2u < Lk) dp_row[col4 + 2u] = ds.z;
    }
  }
}

template [[host_name("sdpa_dense_softmax_inplace_float_v2")]] kernel void
sdpa_dense_softmax_inplace_f32<2u>(
    device float* S [[buffer(0)]],
    constant DenseSoftmaxParams& p [[buffer(1)]],
    uint gid [[threadgroup_position_in_grid]],
    uint simd_gid [[simdgroup_index_in_threadgroup]],
    uint simd_lid [[thread_index_in_simdgroup]]);

template [[host_name("sdpa_dense_softmax_inplace_float")]] kernel void
sdpa_dense_softmax_inplace_f32<4u>(
    device float* S [[buffer(0)]],
    constant DenseSoftmaxParams& p [[buffer(1)]],
    uint gid [[threadgroup_position_in_grid]],
    uint simd_gid [[simdgroup_index_in_threadgroup]],
    uint simd_lid [[thread_index_in_simdgroup]]);

template [[host_name("sdpa_dense_softmax_inplace_float_v8")]] kernel void
sdpa_dense_softmax_inplace_f32<8u>(
    device float* S [[buffer(0)]],
    constant DenseSoftmaxParams& p [[buffer(1)]],
    uint gid [[threadgroup_position_in_grid]],
    uint simd_gid [[simdgroup_index_in_threadgroup]],
    uint simd_lid [[thread_index_in_simdgroup]]);

template [[host_name("sdpa_dense_softmax_bwd_inplace_float_v2")]] kernel void
sdpa_dense_softmax_bwd_inplace_f32<2u>(
    const device float* P [[buffer(0)]],
    device float* dP [[buffer(1)]],
    constant DenseSoftmaxParams& p [[buffer(2)]],
    uint gid [[threadgroup_position_in_grid]],
    uint simd_gid [[simdgroup_index_in_threadgroup]],
    uint simd_lid [[thread_index_in_simdgroup]]);

template [[host_name("sdpa_dense_softmax_bwd_inplace_float")]] kernel void
sdpa_dense_softmax_bwd_inplace_f32<4u>(
    const device float* P [[buffer(0)]],
    device float* dP [[buffer(1)]],
    constant DenseSoftmaxParams& p [[buffer(2)]],
    uint gid [[threadgroup_position_in_grid]],
    uint simd_gid [[simdgroup_index_in_threadgroup]],
    uint simd_lid [[thread_index_in_simdgroup]]);

template [[host_name("sdpa_dense_softmax_bwd_inplace_float_v8")]] kernel void
sdpa_dense_softmax_bwd_inplace_f32<8u>(
    const device float* P [[buffer(0)]],
    device float* dP [[buffer(1)]],
    constant DenseSoftmaxParams& p [[buffer(2)]],
    uint gid [[threadgroup_position_in_grid]],
    uint simd_gid [[simdgroup_index_in_threadgroup]],
    uint simd_lid [[thread_index_in_simdgroup]]);

// ---------------------------------------------------------------------------
// 7. Zero-Bank-Conflict High-Occupancy Metal 3.2 FP32 FlashAttention Prefill
//    - Register-resident Q_reg[TD] loaded once from device memory (zero Qs smem)
//    - Transposed Ks [BD, BK+4] + row-major Vs [BK, BD+8] (non-aliased: 9.0 /
//      9.5 / 18.5 KiB for BD=32/64/128; 3 TGs/core on BD=32/64) with 2-barrier
//      double-ping-pong schedule (overlaps V load with online softmax, zero
//      extra WAR barriers)
//    - Direct float2 threadgroup loads + inline 8x8 simdgroup MMA (zero
//      simdgroup_load / hardware transpose overhead), k-outer P@V ILP for
//      BD<128, anti-spill scheduling fences for BD=128, 128-bit bit-shift
//      loaders, hoisted interior loop, reverse-causal wave scheduling.
// ---------------------------------------------------------------------------

namespace f32_prefill_detail {

inline void mma8_f32(thread float2& d, float2 a, float2 b, float2 c) {
  metal::simdgroup_matrix<float, 8, 8> A_mat;
  metal::simdgroup_matrix<float, 8, 8> B_mat;
  metal::simdgroup_matrix<float, 8, 8> C_mat;
  A_mat.thread_elements()[0] = a.x;
  A_mat.thread_elements()[1] = a.y;
  B_mat.thread_elements()[0] = b.x;
  B_mat.thread_elements()[1] = b.y;
  C_mat.thread_elements()[0] = c.x;
  C_mat.thread_elements()[1] = c.y;
  metal::simdgroup_multiply_accumulate(C_mat, A_mat, B_mat, C_mat);
  d = float2(C_mat.thread_elements()[0], C_mat.thread_elements()[1]);
}

// Cooperative 128-bit coalesced load of K [BK, BD] -> transposed Ks [BD, LDK]
// (+4-padded optimal banks, constant-immediate float2 MMA reads, 0 XOR ALU).
template <short BK, short BD, short LDK, bool SAFE>
inline void load_k_transposed(
    const device float* src,
    ulong src_ld,
    threadgroup float* Ks,
    int valid_rows,
    short thread_idx) {
  constexpr short ROW_SHIFT = (BK == 32) ? 2 : 3;
  constexpr short COL_MASK = (BK == 32) ? 3 : 7;
  constexpr short COL_STEP = (BK == 32) ? 16 : 32;
  const short r = thread_idx >> ROW_SHIFT;
  const short c_lane = (thread_idx & COL_MASK) * 4;
  const bool row_ok = !SAFE || (int(r) < valid_rows);
  const device float* srow = src + ulong(r) * src_ld;
  #pragma unroll
  for (short cg = 0; cg < BD; cg += COL_STEP) {
    const short c = cg + c_lane;
    const float4 v = row_ok
        ? *reinterpret_cast<const device float4*>(srow + ulong(c))
        : float4(0.0f);
    Ks[int(c + 0) * int(LDK) + int(r)] = v.x;
    Ks[int(c + 1) * int(LDK) + int(r)] = v.y;
    Ks[int(c + 2) * int(LDK) + int(r)] = v.z;
    Ks[int(c + 3) * int(LDK) + int(r)] = v.w;
  }
}

// 128-thread coalesced 16-float/thread (4x float4) loaders for BQ=32, BK=32,
// BD=64 non-aliased Ks/Vs (LDK=36, LDV=72 -> 18.0 KiB, 0 64-bit read bank
// conflicts on both Ks and Vs, minimum 2-way write conflicts on Ks).
template <short LDK>
inline void load_k_transposed_128_d64(
    const device float* src,
    ulong src_ld,
    threadgroup float* Ks,
    short thread_idx) {
  const short r = thread_idx >> 2;             // 0..31
  const short c_lane = (thread_idx & 3) * 4;   // 0, 4, 8, 12 (64B coalesced)
  const device float* srow = src + ulong(r) * src_ld;
  #pragma unroll
  for (short cg = 0; cg < 64; cg += 16) {
    const short c = cg + c_lane;
    const float4 v = *reinterpret_cast<const device float4*>(srow + ulong(c));
    Ks[int(c + 0) * int(LDK) + int(r)] = v.x;
    Ks[int(c + 1) * int(LDK) + int(r)] = v.y;
    Ks[int(c + 2) * int(LDK) + int(r)] = v.z;
    Ks[int(c + 3) * int(LDK) + int(r)] = v.w;
  }
}

template <short LDV>
inline void load_v_rowmajor_128_d64(
    const device float* src,
    ulong src_ld,
    threadgroup float* Vs,
    short thread_idx) {
  const short r = thread_idx >> 2;             // 0..31
  const short c_lane = (thread_idx & 3) * 4;   // 0, 4, 8, 12 (64B coalesced)
  const device float* srow = src + ulong(r) * src_ld;
  threadgroup float* drow = Vs + int(r) * int(LDV);
  #pragma unroll
  for (short cg = 0; cg < 64; cg += 16) {
    const short c = cg + c_lane;
    *reinterpret_cast<threadgroup float4*>(drow + int(c)) =
        *reinterpret_cast<const device float4*>(srow + ulong(c));
  }
}

// Cooperative 128-bit coalesced load of V [BK, BD] -> row-major Vs [BK, LDV].
template <short BK, short BD, short LDV, bool SAFE>
inline void load_v_rowmajor(
    const device float* src,
    ulong src_ld,
    threadgroup float* Vs,
    int valid_rows,
    short thread_idx) {
  constexpr short ROW_SHIFT = (BK == 32) ? 2 : 3;
  constexpr short COL_MASK = (BK == 32) ? 3 : 7;
  constexpr short COL_STEP = (BK == 32) ? 16 : 32;
  const short r = thread_idx >> ROW_SHIFT;
  const short c_lane = (thread_idx & COL_MASK) * 4;
  const bool row_ok = !SAFE || (int(r) < valid_rows);
  const device float* srow = src + ulong(r) * src_ld;
  threadgroup float* drow = Vs + int(r) * int(LDV);
  #pragma unroll
  for (short cg = 0; cg < BD; cg += COL_STEP) {
    const short c = cg + c_lane;
    *reinterpret_cast<threadgroup float4*>(drow + int(c)) = row_ok
        ? *reinterpret_cast<const device float4*>(srow + ulong(c))
        : float4(0.0f);
  }
}

} // namespace f32_prefill_detail

struct PrefillF32FastParams {
  uint B;
  uint H;
  uint H_kv;
  uint Lq;
  uint Lk;
  uint D;
  float scale;
  float softcap;
  ulong q_strides[3];
  ulong k_strides[3];
  ulong v_strides[3];
  ulong o_strides[3];
};

template <int BD, bool DO_CAUSAL, bool ALIGNED>
[[kernel, max_total_threads_per_threadgroup(128)]] void
prefill_attention_f32_fast(
    const device float* Q [[buffer(0)]],
    const device float* K [[buffer(1)]],
    const device float* V [[buffer(2)]],
    device float* O [[buffer(3)]],
    constant PrefillF32FastParams& p [[buffer(4)]],
    uint3 tid [[threadgroup_position_in_grid]],
    uint3 tpg [[threadgroups_per_grid]],
    uint simd_gid [[simdgroup_index_in_threadgroup]],
    uint simd_lid [[thread_index_in_simdgroup]]) {
  constexpr short BQ = 32;
  constexpr short BK = (BD >= 64) ? 16 : 32;
  constexpr short TK = BK / 8;
  constexpr short TD = BD / 8;
  constexpr short LDK = BK + 4; // 36 (BK=32) or 20 (BK=16): 16B-aligned
  constexpr short LDV = (BD >= 64) ? (BD + 8) : (BD + 4); // 36, 72, 136: 16B-aligned, 0 Vs 64-bit conflicts
  constexpr bool ALIAS_KV = false;
  constexpr int KS_ELEMS = int(BD) * int(LDK);
  constexpr int VS_ELEMS = int(BK) * int(LDV);
  constexpr int SMEM_ELEMS = ALIAS_KV
      ? ((KS_ELEMS > VS_ELEMS) ? KS_ELEMS : VS_ELEMS)
      : (KS_ELEMS + VS_ELEMS);
  constexpr int SMEM_UINT4S = SMEM_ELEMS / 4;
  constexpr float kFiniteMin = -3.402823466e+38f;
  constexpr float kLog2E = 1.44269504088896340736f;

  const int block_idx = DO_CAUSAL ? (int(tpg.x) - 1 - int(tid.x)) : int(tid.x);
  const uint h = tid.y;
  const uint b = tid.z;
  const int q_block_start = block_idx * int(BQ);
  if (!ALIGNED && (q_block_start >= int(p.Lq) || h >= p.H || b >= p.B)) {
    return;
  }

  const int q_block_end = ALIGNED
      ? (q_block_start + int(BQ))
      : min(q_block_start + int(BQ), int(p.Lq));
  const uint gqa = p.H / p.H_kv;
  const uint kv_h = h / gqa;

  const ulong q_base = ulong(b) * p.q_strides[0] + ulong(h) * p.q_strides[1] +
      ulong(q_block_start) * p.q_strides[2];
  const ulong k_head_base =
      ulong(b) * p.k_strides[0] + ulong(kv_h) * p.k_strides[1];
  const ulong v_head_base =
      ulong(b) * p.v_strides[0] + ulong(kv_h) * p.v_strides[1];
  const ulong o_base = ulong(b) * p.o_strides[0] + ulong(h) * p.o_strides[1] +
      ulong(q_block_start) * p.o_strides[2];

  // BD=32: 9.0 KiB non-aliased (3 TGs/core, 2 barriers/iter).
  // BD=64: 9.5 KiB non-aliased (BK=16 -> 3 TGs/core, 2 barriers/iter, 0 Vs conflicts).
  // BD=128: 18.5 KiB non-aliased (2 barriers/iter, 0 Vs conflicts).
  threadgroup uint4 smem_raw[SMEM_UINT4S];
  threadgroup float* Ks = reinterpret_cast<threadgroup float*>(smem_raw);
  threadgroup float* Vs = ALIAS_KV ? Ks : (Ks + KS_ELEMS);

  const short thread_idx = short(simd_gid * 32u + simd_lid);
  const short tm = short(simd_gid) * 8;
  const short2 sc = bwd_tiled_detail::mma8_coord(ushort(simd_lid));
  const short sn = sc.x;
  const short sm = sc.y;
  const int sg_row_start = q_block_start + int(tm);
  const int row_pos = sg_row_start + int(sm);

  const short Ks_off = sm * LDK + sn;
  const short Vs_off = sm * LDV + sn;

  // Load Q tile directly into per-lane registers once (zero Qs smem / barrier).
  float2 Q_reg[TD];
  if (ALIGNED || row_pos < int(p.Lq)) {
    const device float* q_row =
        Q + q_base + ulong(int(tm) + int(sm)) * p.q_strides[2] + ulong(sn);
    #pragma unroll
    for (short d = 0; d < TD; ++d) {
      Q_reg[d] = *reinterpret_cast<const device float2*>(q_row + int(d) * 8);
    }
  } else {
    #pragma unroll
    for (short d = 0; d < TD; ++d) {
      Q_reg[d] = float2(0.0f);
    }
  }

  float2 O_reg[TD];
  #pragma unroll
  for (short d = 0; d < TD; ++d) {
    O_reg[d] = float2(0.0f);
  }

  const float score_scale = p.scale * kLog2E;
  float max_score = kFiniteMin;
  float sum_score = 0.0f;

  int kb_lim = ALIGNED
      ? (int(p.Lk) / int(BK))
      : ((int(p.Lk) + int(BK) - 1) / int(BK));
  if IF_CONSTEXPR (DO_CAUSAL) {
    kb_lim = min(kb_lim, (q_block_end + int(BK) - 1) / int(BK));
  }
  const int kb_full_k = ALIGNED ? kb_lim : min(kb_lim, int(p.Lk) / int(BK));
  // Threadgroup-uniform interior bound so all 4 simdgroups share barriers.
  const int kb_interior = DO_CAUSAL
      ? min(kb_full_k, q_block_start / int(BK))
      : kb_full_k;

  const device float* K_ptr = K + k_head_base;
  const device float* V_ptr = V + v_head_base;
  const ulong k_step = ulong(BK) * p.k_strides[2];
  const ulong v_step = ulong(BK) * p.v_strides[2];

  // Fast interior loop: full K-blocks, unmasked, +4-padded constant-immediate
  // smem reads (V load overlaps online softmax).
  for (int kb = 0; kb < kb_interior; ++kb) {
    if IF_CONSTEXPR (ALIAS_KV) {
      if (kb > 0) {
        threadgroup_barrier(mem_flags::mem_threadgroup);
      }
    }
    f32_prefill_detail::load_k_transposed<BK, BD, LDK, false>(
        K_ptr, p.k_strides[2], Ks, int(BK), thread_idx);
    threadgroup_barrier(mem_flags::mem_threadgroup);

    float2 S[TK];
    #pragma unroll
    for (short k = 0; k < TK; ++k) {
      S[k] = float2(0.0f);
    }

    #pragma unroll
    for (short d = 0; d < TD; ++d) {
      simdgroup_barrier(mem_flags::mem_none);
      float2 k_f[TK];
      #pragma unroll
      for (short k = 0; k < TK; ++k) {
        k_f[k] = *reinterpret_cast<const threadgroup float2*>(
            Ks + Ks_off + int(d) * (8 * int(LDK)) + int(k) * 8);
      }
      simdgroup_barrier(mem_flags::mem_none);
      #pragma unroll
      for (short k = 0; k < TK; ++k) {
        f32_prefill_detail::mma8_f32(S[k], Q_reg[d], k_f[k], S[k]);
      }
    }

    if IF_CONSTEXPR (ALIAS_KV) {
      threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    f32_prefill_detail::load_v_rowmajor<BK, BD, LDV, false>(
        V_ptr, p.v_strides[2], Vs, int(BK), thread_idx);

    float new_max = max_score;
    #pragma unroll
    for (short k = 0; k < TK; ++k) {
      S[k] *= score_scale;
      new_max = metal::max(new_max, metal::max(S[k].x, S[k].y));
    }
    new_max = metal::max(new_max, simd_shuffle_xor(new_max, ushort(1)));
    new_max = metal::max(new_max, simd_shuffle_xor(new_max, ushort(8)));

    const float factor = metal::fast::exp2(max_score - new_max);
    max_score = new_max;
    float row_sum = 0.0f;
    #pragma unroll
    for (short k = 0; k < TK; ++k) {
      S[k].x = metal::fast::exp2(S[k].x - new_max);
      S[k].y = metal::fast::exp2(S[k].y - new_max);
      row_sum += S[k].x + S[k].y;
    }
    row_sum += simd_shuffle_xor(row_sum, ushort(1));
    row_sum += simd_shuffle_xor(row_sum, ushort(8));
    sum_score = fma(sum_score, factor, row_sum);
    #pragma unroll
    for (short d = 0; d < TD; ++d) {
      O_reg[d] *= factor;
    }

    threadgroup_barrier(mem_flags::mem_threadgroup);

    if IF_CONSTEXPR (BD < 128) {
      #pragma unroll
      for (short k = 0; k < TK; ++k) {
        #pragma unroll
        for (short d = 0; d < TD; ++d) {
          const float2 v_f = *reinterpret_cast<const threadgroup float2*>(
              Vs + Vs_off + int(k) * (8 * int(LDV)) + int(d) * 8);
          f32_prefill_detail::mma8_f32(O_reg[d], S[k], v_f, O_reg[d]);
        }
      }
    } else {
      #pragma unroll
      for (short d = 0; d < TD; ++d) {
        #pragma unroll
        for (short k = 0; k < TK; ++k) {
          simdgroup_barrier(mem_flags::mem_none);
          const float2 v_f = *reinterpret_cast<const threadgroup float2*>(
              Vs + Vs_off + int(k) * (8 * int(LDV)) + int(d) * 8);
          simdgroup_barrier(mem_flags::mem_none);
          f32_prefill_detail::mma8_f32(O_reg[d], S[k], v_f, O_reg[d]);
        }
      }
    }

    K_ptr += k_step;
    V_ptr += v_step;
  }

  // Tail / causal-diagonal blocks (compiled out entirely when ALIGNED && !DO_CAUSAL).
  if IF_CONSTEXPR (!ALIGNED || DO_CAUSAL) {
    for (int kb = kb_interior; kb < kb_lim; ++kb) {
      if IF_CONSTEXPR (ALIAS_KV) {
        if (kb > 0) {
          threadgroup_barrier(mem_flags::mem_threadgroup);
        }
      }
      const int k_start = kb * int(BK);
      const int k_valid = ALIGNED
          ? int(BK)
          : min(int(p.Lk) - k_start, int(BK));
      const bool k_partial = !ALIGNED && (k_valid < int(BK));

      if (k_partial) {
        f32_prefill_detail::load_k_transposed<BK, BD, LDK, true>(
            K_ptr, p.k_strides[2], Ks, k_valid, thread_idx);
      } else {
        f32_prefill_detail::load_k_transposed<BK, BD, LDK, false>(
            K_ptr, p.k_strides[2], Ks, int(BK), thread_idx);
      }
      threadgroup_barrier(mem_flags::mem_threadgroup);

      const bool sg_active =
          (ALIGNED || (sg_row_start < int(p.Lq))) &&
          (!DO_CAUSAL || (sg_row_start + 7 >= k_start));

      float2 S[TK];
      if (sg_active) {
        #pragma unroll
        for (short k = 0; k < TK; ++k) {
          S[k] = float2(0.0f);
        }
        #pragma unroll
        for (short d = 0; d < TD; ++d) {
          simdgroup_barrier(mem_flags::mem_none);
          float2 k_f[TK];
          #pragma unroll
          for (short k = 0; k < TK; ++k) {
            k_f[k] = *reinterpret_cast<const threadgroup float2*>(
                Ks + Ks_off + int(d) * (8 * int(LDK)) + int(k) * 8);
          }
          simdgroup_barrier(mem_flags::mem_none);
          #pragma unroll
          for (short k = 0; k < TK; ++k) {
            f32_prefill_detail::mma8_f32(S[k], Q_reg[d], k_f[k], S[k]);
          }
        }
      }

      if IF_CONSTEXPR (ALIAS_KV) {
        threadgroup_barrier(mem_flags::mem_threadgroup);
      }
      if (k_partial) {
        f32_prefill_detail::load_v_rowmajor<BK, BD, LDV, true>(
            V_ptr, p.v_strides[2], Vs, k_valid, thread_idx);
      } else {
        f32_prefill_detail::load_v_rowmajor<BK, BD, LDV, false>(
            V_ptr, p.v_strides[2], Vs, int(BK), thread_idx);
      }

      if (sg_active) {
        float new_max = max_score;
        #pragma unroll
        for (short k = 0; k < TK; ++k) {
          S[k] *= score_scale;
          if (k_partial) {
            const int c0 = int(k) * 8 + int(sn);
            if (c0 >= k_valid) S[k].x = kFiniteMin;
            if (c0 + 1 >= k_valid) S[k].y = kFiniteMin;
          }
          if IF_CONSTEXPR (DO_CAUSAL) {
            const int col_pos = k_start + int(k) * 8 + int(sn);
            if (row_pos < col_pos) S[k].x = kFiniteMin;
            if (row_pos < col_pos + 1) S[k].y = kFiniteMin;
          }
          new_max = metal::max(new_max, metal::max(S[k].x, S[k].y));
        }
        new_max = metal::max(new_max, simd_shuffle_xor(new_max, ushort(1)));
        new_max = metal::max(new_max, simd_shuffle_xor(new_max, ushort(8)));

        const float factor = metal::fast::exp2(max_score - new_max);
        max_score = new_max;
        float row_sum = 0.0f;
        #pragma unroll
        for (short k = 0; k < TK; ++k) {
          S[k].x = metal::fast::exp2(S[k].x - new_max);
          S[k].y = metal::fast::exp2(S[k].y - new_max);
          row_sum += S[k].x + S[k].y;
        }
        row_sum += simd_shuffle_xor(row_sum, ushort(1));
        row_sum += simd_shuffle_xor(row_sum, ushort(8));
        sum_score = fma(sum_score, factor, row_sum);
        #pragma unroll
        for (short d = 0; d < TD; ++d) {
          O_reg[d] *= factor;
        }
      }

      threadgroup_barrier(mem_flags::mem_threadgroup);

      if (sg_active) {
        if IF_CONSTEXPR (BD < 128) {
          #pragma unroll
          for (short k = 0; k < TK; ++k) {
            #pragma unroll
            for (short d = 0; d < TD; ++d) {
              const float2 v_f = *reinterpret_cast<const threadgroup float2*>(
                  Vs + Vs_off + int(k) * (8 * int(LDV)) + int(d) * 8);
              f32_prefill_detail::mma8_f32(O_reg[d], S[k], v_f, O_reg[d]);
            }
          }
        } else {
          #pragma unroll
          for (short d = 0; d < TD; ++d) {
            #pragma unroll
            for (short k = 0; k < TK; ++k) {
              simdgroup_barrier(mem_flags::mem_none);
              const float2 v_f = *reinterpret_cast<const threadgroup float2*>(
                  Vs + Vs_off + int(k) * (8 * int(LDV)) + int(d) * 8);
              simdgroup_barrier(mem_flags::mem_none);
              f32_prefill_detail::mma8_f32(O_reg[d], S[k], v_f, O_reg[d]);
            }
          }
        }
      }

      K_ptr += k_step;
      V_ptr += v_step;
    }
  }

  if (ALIGNED || row_pos < int(p.Lq)) {
    const float inv_sum = (sum_score == 0.0f) ? 0.0f : (1.0f / sum_score);
    device float* o_row =
        O + o_base + ulong(int(tm) + int(sm)) * p.o_strides[2] + ulong(sn);
    #pragma unroll
    for (short d = 0; d < TD; ++d) {
      *reinterpret_cast<device float2*>(o_row + int(d) * 8) = O_reg[d] * inv_sum;
    }
  }
}

#define INSTANTIATE_PREFILL_F32_FAST(DIM)                                      \
  template [[host_name("prefill_attention_f32_fast_d" #DIM "_dc0")]]           \
  kernel void prefill_attention_f32_fast<DIM, false, false>(                   \
      const device float* Q [[buffer(0)]],                                     \
      const device float* K [[buffer(1)]],                                     \
      const device float* V [[buffer(2)]],                                     \
      device float* O [[buffer(3)]],                                           \
      constant PrefillF32FastParams& p [[buffer(4)]],                          \
      uint3 tid [[threadgroup_position_in_grid]],                              \
      uint3 tpg [[threadgroups_per_grid]],                                     \
      uint simd_gid [[simdgroup_index_in_threadgroup]],                        \
      uint simd_lid [[thread_index_in_simdgroup]]);                            \
  template [[host_name("prefill_attention_f32_fast_d" #DIM "_dc1")]]           \
  kernel void prefill_attention_f32_fast<DIM, true, false>(                    \
      const device float* Q [[buffer(0)]],                                     \
      const device float* K [[buffer(1)]],                                     \
      const device float* V [[buffer(2)]],                                     \
      device float* O [[buffer(3)]],                                           \
      constant PrefillF32FastParams& p [[buffer(4)]],                          \
      uint3 tid [[threadgroup_position_in_grid]],                              \
      uint3 tpg [[threadgroups_per_grid]],                                     \
      uint simd_gid [[simdgroup_index_in_threadgroup]],                        \
      uint simd_lid [[thread_index_in_simdgroup]]);                            \
  template [[host_name("prefill_attention_f32_fast_d" #DIM "_dc0_al1")]]       \
  kernel void prefill_attention_f32_fast<DIM, false, true>(                    \
      const device float* Q [[buffer(0)]],                                     \
      const device float* K [[buffer(1)]],                                     \
      const device float* V [[buffer(2)]],                                     \
      device float* O [[buffer(3)]],                                           \
      constant PrefillF32FastParams& p [[buffer(4)]],                          \
      uint3 tid [[threadgroup_position_in_grid]],                              \
      uint3 tpg [[threadgroups_per_grid]],                                     \
      uint simd_gid [[simdgroup_index_in_threadgroup]],                        \
      uint simd_lid [[thread_index_in_simdgroup]]);                            \
  template [[host_name("prefill_attention_f32_fast_d" #DIM "_dc1_al1")]]       \
  kernel void prefill_attention_f32_fast<DIM, true, true>(                     \
      const device float* Q [[buffer(0)]],                                     \
      const device float* K [[buffer(1)]],                                     \
      const device float* V [[buffer(2)]],                                     \
      device float* O [[buffer(3)]],                                           \
      constant PrefillF32FastParams& p [[buffer(4)]],                          \
      uint3 tid [[threadgroup_position_in_grid]],                              \
      uint3 tpg [[threadgroups_per_grid]],                                     \
      uint simd_gid [[simdgroup_index_in_threadgroup]],                        \
      uint simd_lid [[thread_index_in_simdgroup]]);

INSTANTIATE_PREFILL_F32_FAST(32)
INSTANTIATE_PREFILL_F32_FAST(64)
INSTANTIATE_PREFILL_F32_FAST(128)

// High-throughput strict IEEE-754 FP32 aligned non-causal prefill for BD=64
// (BQ=32, BK=32, 128 threads/TG):
//   - Pre-scaled Q_reg[8] in registers (0 Qs smem reads, 0 per-iter score mul)
//   - Non-aliased Ks (LDK=36, 9.0 KiB, 1-way read / 2-way write) + Vs (LDV=72,
//     9.0 KiB, 1-way read) = 18.0 KiB total, ONLY 2 threadgroup_barriers/iter
//     (overlaps V load directly with online softmax)
//   - Overlapped Q@K (3 cadence-2 fences instead of 16), lazy FP32 O-rescaling
//     (+8.0f threshold skips ~99% of O_reg rescales & factor exp2s), and
//     k-outer P@V with per-k register-cap fences.
[[host_name("prefill_attention_f32_fast_d64_bk32_dc0_al1")]]
[[kernel, max_total_threads_per_threadgroup(128)]] void
prefill_attention_f32_fast_d64_bk32_dc0_al1(
    const device float* Q [[buffer(0)]],
    const device float* K [[buffer(1)]],
    const device float* V [[buffer(2)]],
    device float* O [[buffer(3)]],
    constant PrefillF32FastParams& p [[buffer(4)]],
    uint3 tid [[threadgroup_position_in_grid]],
    uint simd_gid [[simdgroup_index_in_threadgroup]],
    uint simd_lid [[thread_index_in_simdgroup]]) {
  constexpr short BQ = 32;
  constexpr short BK = 32;
  constexpr short BD = 64;
  constexpr short TK = 4;
  constexpr short TD = 8;
  constexpr short LDK = 36; // 1-way 64-bit MMA read, 2-way K write
  constexpr short LDV = 72; // 1-way 64-bit MMA read
  constexpr int KS_ELEMS = int(BD) * int(LDK); // 2304 (9.0 KiB)
  constexpr int VS_ELEMS = int(BK) * int(LDV); // 2304 (9.0 KiB)
  constexpr int SMEM_UINT4S = (KS_ELEMS + VS_ELEMS) / 4; // 1152 (18.0 KiB)
  constexpr float kFiniteMin = -3.402823466e+38f;
  constexpr float kLog2E = 1.44269504088896340736f;

  const int q_block_start = int(tid.x) * int(BQ);
  const uint h = tid.y;
  const uint b = tid.z;
  const uint kv_h = h / (p.H / p.H_kv);

  const ulong q_base = ulong(b) * p.q_strides[0] + ulong(h) * p.q_strides[1] +
      ulong(q_block_start) * p.q_strides[2];
  const ulong k_head_base =
      ulong(b) * p.k_strides[0] + ulong(kv_h) * p.k_strides[1];
  const ulong v_head_base =
      ulong(b) * p.v_strides[0] + ulong(kv_h) * p.v_strides[1];

  threadgroup uint4 smem_raw[SMEM_UINT4S];
  threadgroup float* Ks = reinterpret_cast<threadgroup float*>(smem_raw);
  threadgroup float* Vs = Ks + KS_ELEMS;

  const short thread_idx = short(simd_gid * 32u + simd_lid);
  const short tm = short(simd_gid) * 8;
  const short2 sc = bwd_tiled_detail::mma8_coord(ushort(simd_lid));
  const short sn = sc.x;
  const short sm = sc.y;
  const short Ks_off = sm * LDK + sn;
  const short Vs_off = sm * LDV + sn;

  // Pre-scaled Q in registers once (zero Qs smem reads, zero per-iter scale).
  const float score_scale = p.scale * kLog2E;
  float2 Q_reg[TD];
  const device float* q_row =
      Q + q_base + ulong(int(tm) + int(sm)) * p.q_strides[2] + ulong(sn);
  #pragma unroll
  for (short d = 0; d < TD; ++d) {
    Q_reg[d] =
        (*reinterpret_cast<const device float2*>(q_row + int(d) * 8)) * score_scale;
  }

  float2 O_reg[TD];
  #pragma unroll
  for (short d = 0; d < TD; ++d) {
    O_reg[d] = float2(0.0f);
  }

  float max_score = kFiniteMin;
  float sum_score = 0.0f;

  const int kb_lim = int(p.Lk) / int(BK);
  const device float* K_ptr = K + k_head_base;
  const device float* V_ptr = V + v_head_base;
  const ulong k_step = ulong(BK) * p.k_strides[2];
  const ulong v_step = ulong(BK) * p.v_strides[2];

  for (int kb = 0; kb < kb_lim; ++kb) {
    f32_prefill_detail::load_k_transposed_128_d64<LDK>(
        K_ptr, p.k_strides[2], Ks, thread_idx);
    threadgroup_barrier(mem_flags::mem_threadgroup);

    float2 S[TK];
    #pragma unroll
    for (short k = 0; k < TK; ++k) {
      S[k] = float2(0.0f);
    }

    #pragma unroll
    for (short d = 0; d < TD; ++d) {
      if ((d & 1) == 0 && d > 0) {
        simdgroup_barrier(mem_flags::mem_none);
      }
      float2 k_f[TK];
      #pragma unroll
      for (short k = 0; k < TK; ++k) {
        k_f[k] = *reinterpret_cast<const threadgroup float2*>(
            Ks + Ks_off + int(d) * (8 * int(LDK)) + int(k) * 8);
      }
      #pragma unroll
      for (short k = 0; k < TK; ++k) {
        f32_prefill_detail::mma8_f32(S[k], Q_reg[d], k_f[k], S[k]);
      }
    }

    // Non-aliased Vs load overlaps directly with online softmax (2 barriers/iter).
    f32_prefill_detail::load_v_rowmajor_128_d64<LDV>(
        V_ptr, p.v_strides[2], Vs, thread_idx);

    float bmax = metal::max(
        metal::max(metal::max(S[0].x, S[0].y), metal::max(S[1].x, S[1].y)),
        metal::max(metal::max(S[2].x, S[2].y), metal::max(S[3].x, S[3].y)));
    bmax = metal::max(bmax, simd_shuffle_xor(bmax, ushort(1)));
    bmax = metal::max(bmax, simd_shuffle_xor(bmax, ushort(8)));

    if (kb == 0) {
      max_score = bmax;
    } else if (bmax > max_score + 8.0f) {
      const float factor = metal::fast::exp2(max_score - bmax);
      max_score = bmax;
      sum_score *= factor;
      #pragma unroll
      for (short d = 0; d < TD; ++d) {
        O_reg[d] *= factor;
      }
    }

    const float mref = max_score;
    float row_sum = 0.0f;
    #pragma unroll
    for (short k = 0; k < TK; ++k) {
      S[k].x = metal::fast::exp2(S[k].x - mref);
      S[k].y = metal::fast::exp2(S[k].y - mref);
      row_sum += S[k].x + S[k].y;
    }
    row_sum += simd_shuffle_xor(row_sum, ushort(1));
    row_sum += simd_shuffle_xor(row_sum, ushort(8));
    sum_score += row_sum;

    threadgroup_barrier(mem_flags::mem_threadgroup);

    #pragma unroll
    for (short k = 0; k < TK; ++k) {
      if (k > 0) {
        simdgroup_barrier(mem_flags::mem_none);
      }
      #pragma unroll
      for (short d = 0; d < TD; ++d) {
        const float2 v_f = *reinterpret_cast<const threadgroup float2*>(
            Vs + Vs_off + int(k) * (8 * int(LDV)) + int(d) * 8);
        f32_prefill_detail::mma8_f32(O_reg[d], S[k], v_f, O_reg[d]);
      }
    }

    K_ptr += k_step;
    V_ptr += v_step;
  }

  const float inv_sum = (sum_score == 0.0f) ? 0.0f : (1.0f / sum_score);
  const ulong o_base = ulong(b) * p.o_strides[0] + ulong(h) * p.o_strides[1] +
      ulong(q_block_start) * p.o_strides[2];
  device float* o_row =
      O + o_base + ulong(int(tm) + int(sm)) * p.o_strides[2] + ulong(sn);
  #pragma unroll
  for (short d = 0; d < TD; ++d) {
    *reinterpret_cast<device float2*>(o_row + int(d) * 8) = O_reg[d] * inv_sum;
  }
}

// ---------------------------------------------------------------------------
// 8. Vectorized 4D BHSD Float4 Pack & Strided Preprocess Helpers
// ---------------------------------------------------------------------------

struct PackBHSDParams {
  uint B;
  uint H;
  uint H_kv;
  uint L;
  uint D;
  uint pad0;
  ulong s0;
  ulong s1;
  ulong s2;
};

[[kernel]] void sdpa_pack_bhsd_f32(
    const device float* src [[buffer(0)]],
    device float* dst [[buffer(1)]],
    constant PackBHSDParams& p [[buffer(2)]],
    uint3 gid [[thread_position_in_grid]]) {
  const uint d4 = gid.x * 4u;
  const uint l = gid.y;
  const uint bh = gid.z;
  if (d4 >= p.D || l >= p.L || bh >= p.B * p.H) {
    return;
  }
  const uint b = bh / p.H;
  const uint h = bh - b * p.H;
  const uint kv_h = (p.H_kv == p.H) ? h : (h / (p.H / p.H_kv));
  const ulong src_off = ulong(b) * p.s0 + ulong(kv_h) * p.s1 + ulong(l) * p.s2 + ulong(d4);
  const ulong dst_off = (ulong(bh) * ulong(p.L) + ulong(l)) * ulong(p.D) + ulong(d4);
  *reinterpret_cast<device float4*>(dst + dst_off) =
      *reinterpret_cast<const device float4*>(src + src_off);
}

struct GqaReduceDkvParams {
  uint B;
  uint H_kv;
  uint gqa;
  uint Lk;
  uint D;
  uint pad0;
};

[[kernel]] void sdpa_gqa_reduce_dkv_f32(
    const device float* dk_full [[buffer(0)]],
    const device float* dv_full [[buffer(1)]],
    device float* dk_out [[buffer(2)]],
    device float* dv_out [[buffer(3)]],
    constant GqaReduceDkvParams& p [[buffer(4)]],
    uint3 gid [[thread_position_in_grid]]) {
  const uint d4 = gid.x * 4u;
  const uint l = gid.y;
  const uint b_kvh = gid.z;
  if (d4 >= p.D || l >= p.Lk || b_kvh >= p.B * p.H_kv) {
    return;
  }
  const ulong head_stride = ulong(p.Lk) * ulong(p.D);
  const ulong dst_off = ulong(b_kvh) * head_stride + ulong(l) * ulong(p.D) + ulong(d4);
  const ulong src_base =
      ulong(b_kvh) * ulong(p.gqa) * head_stride + ulong(l) * ulong(p.D) + ulong(d4);
  float4 sk(0.0f);
  float4 sv(0.0f);
  for (uint g = 0u; g < p.gqa; ++g) {
    const ulong soff = src_base + ulong(g) * head_stride;
    sk += *reinterpret_cast<const device float4*>(dk_full + soff);
    sv += *reinterpret_cast<const device float4*>(dv_full + soff);
  }
  *reinterpret_cast<device float4*>(dk_out + dst_off) = sk;
  *reinterpret_cast<device float4*>(dv_out + dst_off) = sv;
}

struct StridedPreprocessParams {
  uint B;
  uint H;
  uint Lq;
  uint D;
  ulong o_strides[3];
  ulong do_strides[3];
  ulong lse_strides[3];
};

template <typename T>
[[kernel, max_total_threads_per_threadgroup(128)]] void
flash_bwd_preprocess_strided(
    const device T* O [[buffer(0)]],
    const device T* dO [[buffer(1)]],
    device float* D_vec [[buffer(2)]],
    constant StridedPreprocessParams& p [[buffer(3)]],
    uint3 tid [[threadgroup_position_in_grid]],
    uint simd_gid [[simdgroup_index_in_threadgroup]],
    uint simd_lid [[thread_index_in_simdgroup]]) {
  const uint q_idx = tid.x * 4u + simd_gid;
  const uint h = tid.y;
  const uint b = tid.z;
  if (q_idx >= p.Lq || h >= p.H || b >= p.B) {
    return;
  }
  const ulong o_base =
      ulong(b) * p.o_strides[0] + ulong(h) * p.o_strides[1] + ulong(q_idx) * p.o_strides[2];
  const ulong do_base =
      ulong(b) * p.do_strides[0] + ulong(h) * p.do_strides[1] + ulong(q_idx) * p.do_strides[2];
  float sum = 0.0f;
  const uint D = p.D;
  if ((D & 3u) == 0u && (o_base & 3ul) == 0ul && (do_base & 3ul) == 0ul) {
    for (uint d = simd_lid * 4u; d < D; d += 128u) {
      float4 ov = sdpa_decode_detail::load4_f32<T>(O + o_base + d, true);
      float4 dov = sdpa_decode_detail::load4_f32<T>(dO + do_base + d, true);
      sum += dot(dov, ov);
    }
  } else {
    for (uint d = simd_lid; d < D; d += 32u) {
      sum += static_cast<float>(dO[do_base + d]) * static_cast<float>(O[o_base + d]);
    }
  }
  sum = simd_sum(sum);
  if (simd_lid == 0u) {
    const ulong out_off = ulong(b) * p.lse_strides[0] + ulong(h) * p.lse_strides[1] +
        ulong(q_idx) * p.lse_strides[2];
    D_vec[out_off] = sum;
  }
}

#define INSTANTIATE_PREPROCESS_STRIDED(DTYPE)                                  \
  template [[host_name("flash_bwd_preprocess_strided_" #DTYPE)]] kernel void   \
  flash_bwd_preprocess_strided<DTYPE>(                                         \
      const device DTYPE* O [[buffer(0)]],                                     \
      const device DTYPE* dO [[buffer(1)]],                                    \
      device float* D_vec [[buffer(2)]],                                       \
      constant StridedPreprocessParams& p [[buffer(3)]],                       \
      uint3 tid [[threadgroup_position_in_grid]],                              \
      uint simd_gid [[simdgroup_index_in_threadgroup]],                        \
      uint simd_lid [[thread_index_in_simdgroup]]);

INSTANTIATE_PREPROCESS_STRIDED(float)
INSTANTIATE_PREPROCESS_STRIDED(half)
INSTANTIATE_PREPROCESS_STRIDED(bfloat)

// ---------------------------------------------------------------------------
// 9. Single-Pass Wide Decode Attention (BN in {16, 32} -> 512/1024 threads/TG)
//    Zero scratch buffer, 1 kernel launch, 1 threadgroup barrier, TK=4 packed
//    KV prefetch, lazy online softmax, bank-conflict-free transposed reduce.
// ---------------------------------------------------------------------------

template <int ELEMS>
inline void decode_wide_update_lazy(
    thread float& max_score,
    thread float& sum_exp,
    thread float (&o)[ELEMS],
    float score,
    const thread float (&v)[ELEMS]) {
  if (attn_f32_is_nan(score) || attn_f32_is_nan(max_score)) {
    max_score = NAN;
    sum_exp = NAN;
    #pragma unroll
    for (int i = 0; i < ELEMS; ++i) {
      o[i] = NAN;
    }
  } else if (attn_f32_is_neg_inf(max_score)) {
    if (!attn_f32_is_neg_inf(score)) {
      max_score = score;
      sum_exp = 1.0f;
      #pragma unroll
      for (int i = 0; i < ELEMS; ++i) {
        o[i] = v[i];
      }
    }
  } else if (score <= max_score + 16.0f) {
    const float weight = metal::fast::exp2(score - max_score);
    sum_exp += weight;
    #pragma unroll
    for (int i = 0; i < ELEMS; ++i) {
      o[i] = fma(weight, v[i], o[i]);
    }
  } else {
    const float factor = metal::fast::exp2(max_score - score);
    max_score = score;
    sum_exp = fma(sum_exp, factor, 1.0f);
    #pragma unroll
    for (int i = 0; i < ELEMS; ++i) {
      o[i] = fma(o[i], factor, v[i]);
    }
  }
}

template <typename T, uint BN>
inline void decode_wide_loop_16b_e4(
    const device T* k_ptr,
    const device T* v_ptr,
    int k_step,
    int v_step,
    uint k_idx,
    uint N,
    const thread float (&q_reg)[4],
    thread float (&o_reg)[4],
    thread float& max_score,
    thread float& sum_exp) {
  using V4 = p10::metal::vec4type_t<T>;
  const float4 q4 = float4(q_reg[0], q_reg[1], q_reg[2], q_reg[3]);
  float4 o4 = float4(0.0f);
  for (; k_idx + BN < N; k_idx += 2u * BN) {
    const V4 kp0 = *reinterpret_cast<const device V4*>(k_ptr);
    const V4 kp1 = *reinterpret_cast<const device V4*>(k_ptr + k_step);
    const float s0 = simd_sum(dot(q4, float4(kp0)));
    const float s1 = simd_sum(dot(q4, float4(kp1)));

    const V4 vp0 = *reinterpret_cast<const device V4*>(v_ptr);
    const V4 vp1 = *reinterpret_cast<const device V4*>(v_ptr + v_step);

    const float m_blk = metal::max(s0, s1);
    if (m_blk > max_score + 16.0f) {
      const float factor = metal::fast::exp2(max_score - m_blk);
      max_score = m_blk;
      sum_exp *= factor;
      o4 *= factor;
    }
    const float w0 = metal::fast::exp2(s0 - max_score);
    const float w1 = metal::fast::exp2(s1 - max_score);
    sum_exp += w0 + w1;
    o4 = fma(w1, float4(vp1), fma(w0, float4(vp0), o4));
    k_ptr += 2 * k_step;
    v_ptr += 2 * v_step;
  }

  if (k_idx < N) {
    const V4 kp0 = *reinterpret_cast<const device V4*>(k_ptr);
    const V4 vp0 = *reinterpret_cast<const device V4*>(v_ptr);
    const float sc = simd_sum(dot(q4, float4(kp0)));
    if (sc > max_score + 16.0f) {
      const float factor = metal::fast::exp2(max_score - sc);
      max_score = sc;
      sum_exp *= factor;
      o4 *= factor;
    }
    const float w = metal::fast::exp2(sc - max_score);
    sum_exp += w;
    o4 = fma(w, float4(vp0), o4);
  }
  o_reg[0] = o4.x;
  o_reg[1] = o4.y;
  o_reg[2] = o4.z;
  o_reg[3] = o4.w;
}

template <typename T, int ELEMS, uint BN>
struct DecodeWideLoop {
  static inline void run(
      const device T* k_ptr,
      const device T* v_ptr,
      int k_step,
      int v_step,
      uint k_idx,
      uint N,
      const thread float (&q_reg)[ELEMS],
      thread float (&o_reg)[ELEMS],
      thread float& max_score,
      thread float& sum_exp) {
    for (; k_idx + BN < N; k_idx += 2u * BN) {
      const auto kp0 = sdpa_decode_detail::PackedIO<T, ELEMS>::load(k_ptr, true);
      const auto kp1 =
          sdpa_decode_detail::PackedIO<T, ELEMS>::load(k_ptr + k_step, true);
      thread float kf0[ELEMS], kf1[ELEMS];
      sdpa_decode_detail::PackedIO<T, ELEMS>::unpack(kp0, kf0);
      sdpa_decode_detail::PackedIO<T, ELEMS>::unpack(kp1, kf1);
      const float s0 = simd_sum(sdpa_decode_detail::dot_chunk<ELEMS>(q_reg, kf0));
      const float s1 = simd_sum(sdpa_decode_detail::dot_chunk<ELEMS>(q_reg, kf1));

      const auto vp0 = sdpa_decode_detail::PackedIO<T, ELEMS>::load(v_ptr, true);
      const auto vp1 =
          sdpa_decode_detail::PackedIO<T, ELEMS>::load(v_ptr + v_step, true);

      const float m_blk = metal::max(s0, s1);
      if (m_blk > max_score + 16.0f) {
        const float factor = metal::fast::exp2(max_score - m_blk);
        max_score = m_blk;
        sum_exp *= factor;
        #pragma unroll
        for (int e = 0; e < ELEMS; ++e) {
          o_reg[e] *= factor;
        }
      }
      const float w0 = metal::fast::exp2(s0 - max_score);
      const float w1 = metal::fast::exp2(s1 - max_score);
      sum_exp += w0 + w1;

      sdpa_decode_detail::PackedIO<T, ELEMS>::unpack(vp0, kf0);
      sdpa_decode_detail::PackedIO<T, ELEMS>::unpack(vp1, kf1);
      #pragma unroll
      for (int e = 0; e < ELEMS; ++e) {
        o_reg[e] = fma(w1, kf1[e], fma(w0, kf0[e], o_reg[e]));
      }
      k_ptr += 2 * k_step;
      v_ptr += 2 * v_step;
    }

    if (k_idx < N) {
      thread float kf[ELEMS], vf[ELEMS];
      sdpa_decode_detail::load_chunk<T, ELEMS>(k_ptr, kf, true);
      sdpa_decode_detail::load_chunk<T, ELEMS>(v_ptr, vf, true);
      const float sc = simd_sum(sdpa_decode_detail::dot_chunk<ELEMS>(q_reg, kf));
      if (sc > max_score + 16.0f) {
        const float factor = metal::fast::exp2(max_score - sc);
        max_score = sc;
        sum_exp *= factor;
        #pragma unroll
        for (int e = 0; e < ELEMS; ++e) {
          o_reg[e] *= factor;
        }
      }
      const float w = metal::fast::exp2(sc - max_score);
      sum_exp += w;
      #pragma unroll
      for (int e = 0; e < ELEMS; ++e) {
        o_reg[e] = fma(w, vf[e], o_reg[e]);
      }
    }
  }
};

template <int ELEMS, uint BN>
struct DecodeWideLoop<float, ELEMS, BN> {
  static inline void run(
      const device float* k_ptr,
      const device float* v_ptr,
      int k_step,
      int v_step,
      uint k_idx,
      uint N,
      const thread float (&q_reg)[ELEMS],
      thread float (&o_reg)[ELEMS],
      thread float& max_score,
      thread float& sum_exp) {
    for (; k_idx + BN < N; k_idx += 2u * BN) {
      thread float kv0[ELEMS], kv1[ELEMS];
      sdpa_decode_detail::load_chunk<float, ELEMS>(k_ptr, kv0, true);
      sdpa_decode_detail::load_chunk<float, ELEMS>(k_ptr + k_step, kv1, true);
      const float d0 = sdpa_decode_detail::dot_chunk<ELEMS>(q_reg, kv0);
      const float d1 = sdpa_decode_detail::dot_chunk<ELEMS>(q_reg, kv1);

      sdpa_decode_detail::load_chunk<float, ELEMS>(v_ptr, kv0, true);
      sdpa_decode_detail::load_chunk<float, ELEMS>(v_ptr + v_step, kv1, true);

      const float s0 = simd_sum(d0);
      const float s1 = simd_sum(d1);
      const float m_blk = metal::max(s0, s1);
      if (m_blk > max_score + 16.0f) {
        const float factor = metal::fast::exp2(max_score - m_blk);
        max_score = m_blk;
        sum_exp *= factor;
        #pragma unroll
        for (int e = 0; e < ELEMS; ++e) {
          o_reg[e] *= factor;
        }
      }
      const float w0 = metal::fast::exp2(s0 - max_score);
      const float w1 = metal::fast::exp2(s1 - max_score);
      sum_exp += w0 + w1;
      #pragma unroll
      for (int e = 0; e < ELEMS; ++e) {
        o_reg[e] = fma(w1, kv1[e], fma(w0, kv0[e], o_reg[e]));
      }
      k_ptr += 2 * k_step;
      v_ptr += 2 * v_step;
    }

    if (k_idx < N) {
      thread float kv[ELEMS];
      sdpa_decode_detail::load_chunk<float, ELEMS>(k_ptr, kv, true);
      const float d0 = sdpa_decode_detail::dot_chunk<ELEMS>(q_reg, kv);
      sdpa_decode_detail::load_chunk<float, ELEMS>(v_ptr, kv, true);
      const float sc = simd_sum(d0);
      if (sc > max_score + 16.0f) {
        const float factor = metal::fast::exp2(max_score - sc);
        max_score = sc;
        sum_exp *= factor;
        #pragma unroll
        for (int e = 0; e < ELEMS; ++e) {
          o_reg[e] *= factor;
        }
      }
      const float w = metal::fast::exp2(sc - max_score);
      sum_exp += w;
      #pragma unroll
      for (int e = 0; e < ELEMS; ++e) {
        o_reg[e] = fma(w, kv[e], o_reg[e]);
      }
    }
  }
};

template <uint BN>
struct DecodeWideLoop<float, 4, BN> {
  static inline void run(
      const device float* k_ptr,
      const device float* v_ptr,
      int k_step,
      int v_step,
      uint k_idx,
      uint N,
      const thread float (&q_reg)[4],
      thread float (&o_reg)[4],
      thread float& max_score,
      thread float& sum_exp) {
    const float4 q4 = float4(q_reg[0], q_reg[1], q_reg[2], q_reg[3]);
    float4 o4 = float4(0.0f);
    for (; k_idx + BN < N; k_idx += 2u * BN) {
      const float4 k0 = *reinterpret_cast<const device float4*>(k_ptr);
      const float4 k1 = *reinterpret_cast<const device float4*>(k_ptr + k_step);
      const float4 v0 = *reinterpret_cast<const device float4*>(v_ptr);
      const float4 v1 = *reinterpret_cast<const device float4*>(v_ptr + v_step);
      const float s0 = simd_sum(dot(q4, k0));
      const float s1 = simd_sum(dot(q4, k1));
      const float m_blk = metal::max(s0, s1);
      if (m_blk > max_score + 16.0f) {
        const float factor = metal::fast::exp2(max_score - m_blk);
        max_score = m_blk;
        sum_exp *= factor;
        o4 *= factor;
      }
      const float w0 = metal::fast::exp2(s0 - max_score);
      const float w1 = metal::fast::exp2(s1 - max_score);
      sum_exp += w0 + w1;
      o4 = fma(w1, v1, fma(w0, v0, o4));
      k_ptr += 2 * k_step;
      v_ptr += 2 * v_step;
    }

    if (k_idx < N) {
      const float4 k0 = *reinterpret_cast<const device float4*>(k_ptr);
      const float4 v0 = *reinterpret_cast<const device float4*>(v_ptr);
      const float sc = simd_sum(dot(q4, k0));
      if (sc > max_score + 16.0f) {
        const float factor = metal::fast::exp2(max_score - sc);
        max_score = sc;
        sum_exp *= factor;
        o4 *= factor;
      }
      const float w = metal::fast::exp2(sc - max_score);
      sum_exp += w;
      o4 = fma(w, v0, o4);
    }
    o_reg[0] = o4.x;
    o_reg[1] = o4.y;
    o_reg[2] = o4.z;
    o_reg[3] = o4.w;
  }
};

template <uint BN>
struct DecodeWideLoop<half, 4, BN> {
  static inline void run(
      const device half* k_ptr,
      const device half* v_ptr,
      int k_step,
      int v_step,
      uint k_idx,
      uint N,
      const thread float (&q_reg)[4],
      thread float (&o_reg)[4],
      thread float& max_score,
      thread float& sum_exp) {
    decode_wide_loop_16b_e4<half, BN>(
        k_ptr, v_ptr, k_step, v_step, k_idx, N, q_reg, o_reg, max_score, sum_exp);
  }
};

template <uint BN>
struct DecodeWideLoop<bfloat, 4, BN> {
  static inline void run(
      const device bfloat* k_ptr,
      const device bfloat* v_ptr,
      int k_step,
      int v_step,
      uint k_idx,
      uint N,
      const thread float (&q_reg)[4],
      thread float (&o_reg)[4],
      thread float& max_score,
      thread float& sum_exp) {
    decode_wide_loop_16b_e4<bfloat, BN>(
        k_ptr, v_ptr, k_step, v_step, k_idx, N, q_reg, o_reg, max_score, sum_exp);
  }
};

template <typename T, int D, uint BN>
[[kernel, max_total_threads_per_threadgroup(BN * 32u)]] void
sdpa_decode_1pass_wide(
    const device T* Q [[buffer(0)]],
    const device T* K [[buffer(1)]],
    const device T* V [[buffer(2)]],
    device T* out [[buffer(3)]],
    constant SdpaDecodeParams& p [[buffer(4)]],
    uint3 tid [[threadgroup_position_in_grid]],
    uint simd_gid [[simdgroup_index_in_threadgroup]],
    uint simd_lid [[thread_index_in_simdgroup]]) {
  constexpr int ELEMS = D / 32;
  constexpr uint SMEM_STRIDE = BN + 1u;
  constexpr float kFiniteMin = -3.402823466e+38f;

  const uint bh = tid.x;
  const uint q_seq_idx = tid.y;
  if (bh >= p.B * p.H || q_seq_idx >= p.L) {
    return;
  }

  const uint batch_idx = bh / p.H;
  const uint head_idx = bh - batch_idx * p.H;
  const uint kv_head_idx = head_idx / p.gqa_factor;
  const uint lane_off = simd_lid * uint(ELEMS);
  const float q_scale = p.scale * sdpa_decode_detail::kDecodeLog2E;

  thread float q_reg[ELEMS];
  thread float o_reg[ELEMS];
  const ulong q_off = ulong(batch_idx) * p.q_strides[0] +
      ulong(head_idx) * p.q_strides[1] + ulong(q_seq_idx) * p.q_strides[2] +
      lane_off;
  sdpa_decode_detail::load_chunk<T, ELEMS>(Q + q_off, q_reg, true);
  #pragma unroll
  for (int e = 0; e < ELEMS; ++e) {
    q_reg[e] *= q_scale;
    o_reg[e] = 0.0f;
  }

  float max_score = kFiniteMin;
  float sum_exp = 0.0f;

  const ulong k_base = ulong(batch_idx) * p.k_strides[0] +
      ulong(kv_head_idx) * p.k_strides[1] + lane_off;
  const ulong v_base = ulong(batch_idx) * p.v_strides[0] +
      ulong(kv_head_idx) * p.v_strides[1] + lane_off;
  const int k_s = int(p.k_strides[2]);
  const int v_s = int(p.v_strides[2]);
  const int k_step = int(BN) * k_s;
  const int v_step = int(BN) * v_s;

  const device T* k_ptr = K + k_base + int(simd_gid) * k_s;
  const device T* v_ptr = V + v_base + int(simd_gid) * v_s;

  // Staged L1/SLC-friendly KV loop via template specialization (Metal 3.2 safe):
  //   - FP32/TF32: TK=2 K0,K1 -> dot -> V0,V1 prefetch overlapped with simd_sum
  //     & fast::exp2 (direct float4 dot/fma for ELEMS==4).
  //   - BF16/FP16: TK=2 native V4->float4 K0,K1 -> simd_sum -> V0,V1 load
  //     (keeps K and V from contending in L1 across 1024 threads, 0 bit-shift ALU).
  DecodeWideLoop<T, ELEMS, BN>::run(
      k_ptr, v_ptr, k_step, v_step, simd_gid, p.N, q_reg, o_reg, max_score, sum_exp);

  // Single-pass bank-conflict-free transposed reduction (1 barrier total).
  threadgroup float smem_m[BN];
  threadgroup float smem_l[BN];
  threadgroup float smem_o[ELEMS][32][SMEM_STRIDE];

  if (simd_lid == 0u) {
    smem_m[simd_gid] = max_score;
    smem_l[simd_gid] = sum_exp;
  }
  #pragma unroll
  for (int e = 0; e < ELEMS; ++e) {
    smem_o[e][simd_lid][simd_gid] = o_reg[e];
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);

  const ulong bh_l = ulong(bh) * ulong(p.L) + ulong(q_seq_idx);
  if IF_CONSTEXPR (BN == 32u) {
    const float ms = smem_m[simd_lid];
    const float ls = smem_l[simd_lid];
    const float g_max = simd_max(ms);
    const float w_lane = metal::fast::exp2(ms - g_max);
    const float g_sum = simd_sum(ls * w_lane);
    const float inv_sum = (g_sum == 0.0f) ? 0.0f : (1.0f / g_sum);
    thread float res[ELEMS];
    #pragma unroll
    for (int e = 0; e < ELEMS; ++e) {
      res[e] = simd_sum(smem_o[e][simd_gid][simd_lid] * w_lane) * inv_sum;
    }
    if (simd_lid == 0u) {
      sdpa_decode_detail::store_chunk<T, ELEMS>(
          out + bh_l * ulong(D) + simd_gid * uint(ELEMS), res);
    }
  } else {
    const float ms = (simd_lid < BN) ? smem_m[simd_lid] : kFiniteMin;
    const float ls = (simd_lid < BN) ? smem_l[simd_lid] : 0.0f;
    const float g_max = simd_max(ms);
    const float w_lane = (simd_lid < BN) ? metal::fast::exp2(ms - g_max) : 0.0f;
    const float g_sum = simd_sum(ls * w_lane);
    const float inv_sum = (g_sum == 0.0f) ? 0.0f : (1.0f / g_sum);
    #pragma unroll
    for (uint lane_orig = simd_gid; lane_orig < 32u; lane_orig += BN) {
      thread float res[ELEMS];
      #pragma unroll
      for (int e = 0; e < ELEMS; ++e) {
        const float val = (simd_lid < BN) ? smem_o[e][lane_orig][simd_lid] : 0.0f;
        res[e] = simd_sum(val * w_lane) * inv_sum;
      }
      if (simd_lid == 0u) {
        sdpa_decode_detail::store_chunk<T, ELEMS>(
            out + bh_l * ulong(D) + lane_orig * uint(ELEMS), res);
      }
    }
  }
}

#define INSTANTIATE_DECODE_WIDE_ONE(DTYPE, DIM, BNVAL)                         \
  template [[host_name("sdpa_decode_1pass_wide_" #DTYPE "_d" #DIM "_bn" #BNVAL)]] \
  kernel void sdpa_decode_1pass_wide<DTYPE, DIM, BNVAL##u>(                    \
      const device DTYPE* Q [[buffer(0)]],                                     \
      const device DTYPE* K [[buffer(1)]],                                     \
      const device DTYPE* V [[buffer(2)]],                                     \
      device DTYPE* out [[buffer(3)]],                                         \
      constant SdpaDecodeParams& p [[buffer(4)]],                              \
      uint3 tid [[threadgroup_position_in_grid]],                              \
      uint simd_gid [[simdgroup_index_in_threadgroup]],                        \
      uint simd_lid [[thread_index_in_simdgroup]]);

#define INSTANTIATE_DECODE_WIDE_DTYPE(DTYPE) \
  INSTANTIATE_DECODE_WIDE_ONE(DTYPE, 64, 16) \
  INSTANTIATE_DECODE_WIDE_ONE(DTYPE, 64, 32) \
  INSTANTIATE_DECODE_WIDE_ONE(DTYPE, 96, 16) \
  INSTANTIATE_DECODE_WIDE_ONE(DTYPE, 96, 32) \
  INSTANTIATE_DECODE_WIDE_ONE(DTYPE, 128, 16) \
  INSTANTIATE_DECODE_WIDE_ONE(DTYPE, 128, 32)

INSTANTIATE_DECODE_WIDE_DTYPE(float)
INSTANTIATE_DECODE_WIDE_DTYPE(half)
INSTANTIATE_DECODE_WIDE_DTYPE(bfloat)

// ---------------------------------------------------------------------------
// 9b. Single-Pass Wide PagedAttention Decode (BN in {16, 32}, D in {32,64,96,128})
//     Zero scratch buffer, 1 launch, 1 barrier, TK-pipelined vectorized KV
//     loads, shift-mask page indexing for power-of-2 block_size, block-max
//     lazy online softmax, and direct LSE emission.
// ---------------------------------------------------------------------------

template <typename T, int D, uint BN>
[[kernel, max_total_threads_per_threadgroup(BN * 32u)]] void
paged_attention_1pass_wide(
    const device T* Q [[buffer(0)]],
    const device T* K_cache [[buffer(1)]],
    const device T* V_cache [[buffer(2)]],
    const device int* block_table [[buffer(3)]],
    const device int* seqused_k [[buffer(4)]],
    const device int* cu_seqlens_q [[buffer(5)]],
    device T* O [[buffer(6)]],
    device float* LSE [[buffer(7)]],
    constant PagedAttnParams& p [[buffer(8)]],
    uint3 tid [[threadgroup_position_in_grid]],
    uint simd_gid [[simdgroup_index_in_threadgroup]],
    uint simd_lid [[thread_index_in_simdgroup]]) {
  constexpr int ELEMS = D / 32;
  constexpr int TK = (sizeof(T) == 4 && ELEMS >= 4) ? 2 : 4;
  constexpr uint SMEM_STRIDE = BN + 1u;

  const uint tok = tid.x;
  const uint h = tid.y;
  if (tok >= p.total_q || h >= p.H) {
    return;
  }

  uint b = 0u;
  uint q_len = p.uniform_q_len;
  uint q_local = 0u;
  if (q_len > 0u) {
    b = tok / q_len;
    q_local = tok - b * q_len;
  } else {
    b = find_seq_idx(cu_seqlens_q, p.B, tok);
    const uint q_start = uint(cu_seqlens_q[b]);
    q_len = uint(cu_seqlens_q[b + 1]) - q_start;
    q_local = tok - q_start;
  }
  const int kv_len = seqused_k[b];
  const uint gqa = p.H / p.H_kv;
  const uint kv_h = h / gqa;
  const uint lane_off = simd_lid * uint(ELEMS);

  const bool use_softcap = (p.softcap > 0.0f);
  const float q_scale = use_softcap
      ? (p.scale / p.softcap)
      : (p.scale * sdpa_decode_detail::kDecodeLog2E);
  const float cap_log2 = p.softcap * sdpa_decode_detail::kDecodeLog2E;

  thread float q_reg[ELEMS];
  thread float o_reg[ELEMS];
  const ulong q_off = (ulong(tok) * p.H + h) * ulong(D) + ulong(lane_off);
  sdpa_decode_detail::load_chunk<T, ELEMS>(Q + q_off, q_reg, true);
  #pragma unroll
  for (int e = 0; e < ELEMS; ++e) {
    q_reg[e] *= q_scale;
    o_reg[e] = 0.0f;
  }

  const int q_abs = kv_len - int(q_len) + int(q_local);
  const int k_lo = (p.win_left >= 0) ? max(0, q_abs - p.win_left) : 0;
  const int k_hi =
      (p.win_right >= 0) ? min(kv_len, q_abs + p.win_right + 1) : kv_len;

  float max_score = -INFINITY;
  float sum_exp = 0.0f;

  const ulong k_blk_stride = ulong(p.block_size) * p.H_kv * ulong(D);
  const ulong k_tok_stride = ulong(p.H_kv) * ulong(D);
  const ulong kv_head_off = ulong(kv_h) * ulong(D) + ulong(lane_off);
  const device int* bt_row = block_table + ulong(b) * p.max_blocks;
  const bool pow2_blk = (p.block_size & (p.block_size - 1u)) == 0u;
  const uint blk_shift = pow2_blk ? metal::ctz(p.block_size) : 0u;
  const uint blk_mask = p.block_size - 1u;

  int k_idx = k_lo + int(simd_gid);
  if (pow2_blk && !use_softcap) {
    for (; k_idx + (TK - 1) * int(BN) < k_hi; k_idx += TK * int(BN)) {
      ulong tok_off[TK];
      #pragma unroll
      for (int t = 0; t < TK; ++t) {
        const uint kt = uint(k_idx + t * int(BN));
        const uint phys = uint(bt_row[kt >> blk_shift]);
        tok_off[t] = ulong(phys) * k_blk_stride +
            ulong(kt & blk_mask) * k_tok_stride + kv_head_off;
      }
      sdpa_decode_detail::PackedChunk<T, ELEMS> kp[TK];
      sdpa_decode_detail::PackedChunk<T, ELEMS> vp[TK];
      #pragma unroll
      for (int t = 0; t < TK; ++t) {
        kp[t] = sdpa_decode_detail::PackedIO<T, ELEMS>::load(
            K_cache + tok_off[t], true);
      }
      #pragma unroll
      for (int t = 0; t < TK; ++t) {
        vp[t] = sdpa_decode_detail::PackedIO<T, ELEMS>::load(
            V_cache + tok_off[t], true);
      }
      float sc[TK];
      float m_blk = -INFINITY;
      #pragma unroll
      for (int t = 0; t < TK; ++t) {
        thread float kf[ELEMS];
        sdpa_decode_detail::PackedIO<T, ELEMS>::unpack(kp[t], kf);
        sc[t] = simd_sum(sdpa_decode_detail::dot_chunk<ELEMS>(q_reg, kf));
        m_blk = p10::metal::max(m_blk, sc[t]);
      }
      if (attn_f32_is_nan(m_blk) || attn_f32_is_nan(max_score)) {
        max_score = NAN;
        sum_exp = NAN;
        #pragma unroll
        for (int e = 0; e < ELEMS; ++e) {
          o_reg[e] = NAN;
        }
      } else {
        if (attn_f32_is_neg_inf(max_score)) {
          if (!attn_f32_is_neg_inf(m_blk)) {
            max_score = m_blk;
          }
        } else if (m_blk > max_score + 16.0f) {
          const float factor = metal::fast::exp2(max_score - m_blk);
          max_score = m_blk;
          sum_exp *= factor;
          #pragma unroll
          for (int e = 0; e < ELEMS; ++e) {
            o_reg[e] *= factor;
          }
        }
        if (!attn_f32_is_neg_inf(max_score)) {
          float wv[TK];
          float w_sum = 0.0f;
          #pragma unroll
          for (int t = 0; t < TK; ++t) {
            wv[t] = metal::fast::exp2(sc[t] - max_score);
            w_sum += wv[t];
          }
          sum_exp += w_sum;
          #pragma unroll
          for (int t = 0; t < TK; ++t) {
            thread float vf[ELEMS];
            sdpa_decode_detail::PackedIO<T, ELEMS>::unpack(vp[t], vf);
            #pragma unroll
            for (int e = 0; e < ELEMS; ++e) {
              o_reg[e] = fma(wv[t], vf[e], o_reg[e]);
            }
          }
        }
      }
    }
  } else {
    for (; k_idx + (TK - 1) * int(BN) < k_hi; k_idx += TK * int(BN)) {
      ulong tok_off[TK];
      #pragma unroll
      for (int t = 0; t < TK; ++t) {
        const uint kt = uint(k_idx + t * int(BN));
        const uint blk_idx = pow2_blk ? (kt >> blk_shift) : (kt / p.block_size);
        const uint blk_off =
            pow2_blk ? (kt & blk_mask) : (kt - blk_idx * p.block_size);
        const uint phys = uint(bt_row[blk_idx]);
        tok_off[t] = ulong(phys) * k_blk_stride +
            ulong(blk_off) * k_tok_stride + kv_head_off;
      }
      sdpa_decode_detail::PackedChunk<T, ELEMS> kp[TK];
      sdpa_decode_detail::PackedChunk<T, ELEMS> vp[TK];
      #pragma unroll
      for (int t = 0; t < TK; ++t) {
        kp[t] = sdpa_decode_detail::PackedIO<T, ELEMS>::load(
            K_cache + tok_off[t], true);
      }
      #pragma unroll
      for (int t = 0; t < TK; ++t) {
        vp[t] = sdpa_decode_detail::PackedIO<T, ELEMS>::load(
            V_cache + tok_off[t], true);
      }
      #pragma unroll
      for (int t = 0; t < TK; ++t) {
        thread float kf[ELEMS];
        thread float vf[ELEMS];
        sdpa_decode_detail::PackedIO<T, ELEMS>::unpack(kp[t], kf);
        sdpa_decode_detail::PackedIO<T, ELEMS>::unpack(vp[t], vf);
        float sc = simd_sum(sdpa_decode_detail::dot_chunk<ELEMS>(q_reg, kf));
        if (use_softcap) {
          sc = metal::tanh(metal::clamp(sc, -10.0f, 10.0f)) * cap_log2;
        }
        decode_wide_update_lazy<ELEMS>(max_score, sum_exp, o_reg, sc, vf);
      }
    }
  }

  for (; k_idx < k_hi; k_idx += int(BN)) {
    const uint kt = uint(k_idx);
    const uint blk_idx = pow2_blk ? (kt >> blk_shift) : (kt / p.block_size);
    const uint blk_off =
        pow2_blk ? (kt & blk_mask) : (kt - blk_idx * p.block_size);
    const uint phys = uint(bt_row[blk_idx]);
    const ulong tok_off = ulong(phys) * k_blk_stride +
        ulong(blk_off) * k_tok_stride + kv_head_off;
    thread float kf[ELEMS];
    thread float vf[ELEMS];
    sdpa_decode_detail::load_chunk<T, ELEMS>(K_cache + tok_off, kf, true);
    sdpa_decode_detail::load_chunk<T, ELEMS>(V_cache + tok_off, vf, true);
    float sc = simd_sum(sdpa_decode_detail::dot_chunk<ELEMS>(q_reg, kf));
    if (use_softcap) {
      sc = metal::tanh(metal::clamp(sc, -10.0f, 10.0f)) * cap_log2;
    }
    decode_wide_update_lazy<ELEMS>(max_score, sum_exp, o_reg, sc, vf);
  }

  threadgroup float smem_m[BN];
  threadgroup float smem_l[BN];
  threadgroup float smem_o[ELEMS][32][SMEM_STRIDE];

  if (simd_lid == 0u) {
    smem_m[simd_gid] = max_score;
    smem_l[simd_gid] = sum_exp;
  }
  #pragma unroll
  for (int e = 0; e < ELEMS; ++e) {
    smem_o[e][simd_lid][simd_gid] = o_reg[e];
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);

  const float ms = (simd_lid < BN) ? smem_m[simd_lid] : -INFINITY;
  const float ls = (simd_lid < BN) ? smem_l[simd_lid] : 0.0f;
  float g_max = simd_max(ms);
  if (simd_any(attn_f32_is_nan(ms))) {
    g_max = NAN;
  }
  const bool valid_lane = (simd_lid < BN) && !attn_f32_is_neg_inf(g_max) &&
      !attn_f32_is_neg_inf(ms);
  const float w_lane = valid_lane ? metal::fast::exp2(ms - g_max) : 0.0f;
  const float g_sum = simd_sum(ls * w_lane);
  const float inv_sum = (g_sum > 0.0f) ? (1.0f / g_sum) : 0.0f;

  const ulong o_base = (ulong(tok) * p.H + h) * ulong(D);
  #pragma unroll
  for (uint lane_orig = simd_gid; lane_orig < 32u; lane_orig += BN) {
    thread float res[ELEMS];
    #pragma unroll
    for (int e = 0; e < ELEMS; ++e) {
      const float val = (simd_lid < BN) ? smem_o[e][lane_orig][simd_lid] : 0.0f;
      res[e] = simd_sum(val * w_lane) * inv_sum;
    }
    if (simd_lid == 0u) {
      sdpa_decode_detail::store_chunk<T, ELEMS>(
          O + o_base + lane_orig * uint(ELEMS), res);
    }
  }
  if (simd_gid == 0u && simd_lid == 0u) {
    constexpr float kLn2 = 0.69314718055994530942f;
    LSE[ulong(h) * p.total_q + tok] = attn_f32_is_nan(g_max)
        ? NAN
        : ((!attn_f32_is_neg_inf(g_max) && g_sum > 0.0f)
               ? (g_max * kLn2 + metal::log(g_sum))
               : -INFINITY);
  }
}

#define INSTANTIATE_PAGED_WIDE_ONE(DTYPE, DIM, BNVAL)                         \
  template [[host_name("paged_attention_1pass_wide_" #DTYPE "_d" #DIM "_bn" #BNVAL)]] \
  kernel void paged_attention_1pass_wide<DTYPE, DIM, BNVAL##u>(               \
      const device DTYPE* Q [[buffer(0)]],                                    \
      const device DTYPE* K_cache [[buffer(1)]],                              \
      const device DTYPE* V_cache [[buffer(2)]],                              \
      const device int* block_table [[buffer(3)]],                            \
      const device int* seqused_k [[buffer(4)]],                              \
      const device int* cu_seqlens_q [[buffer(5)]],                           \
      device DTYPE* O [[buffer(6)]],                                          \
      device float* LSE [[buffer(7)]],                                        \
      constant PagedAttnParams& p [[buffer(8)]],                              \
      uint3 tid [[threadgroup_position_in_grid]],                             \
      uint simd_gid [[simdgroup_index_in_threadgroup]],                       \
      uint simd_lid [[thread_index_in_simdgroup]]);

#define INSTANTIATE_PAGED_WIDE_DTYPE(DTYPE) \
  INSTANTIATE_PAGED_WIDE_ONE(DTYPE, 32, 16) \
  INSTANTIATE_PAGED_WIDE_ONE(DTYPE, 32, 32) \
  INSTANTIATE_PAGED_WIDE_ONE(DTYPE, 64, 16) \
  INSTANTIATE_PAGED_WIDE_ONE(DTYPE, 64, 32) \
  INSTANTIATE_PAGED_WIDE_ONE(DTYPE, 96, 16) \
  INSTANTIATE_PAGED_WIDE_ONE(DTYPE, 96, 32) \
  INSTANTIATE_PAGED_WIDE_ONE(DTYPE, 128, 16) \
  INSTANTIATE_PAGED_WIDE_ONE(DTYPE, 128, 32)

INSTANTIATE_PAGED_WIDE_DTYPE(float)
INSTANTIATE_PAGED_WIDE_DTYPE(half)
INSTANTIATE_PAGED_WIDE_DTYPE(bfloat)

#define INSTANTIATE_NEXTGEN_ATTN(DTYPE)                                       \
  template [[host_name("paged_attention_1pass_" #DTYPE)]] kernel void         \
  paged_attention_1pass<DTYPE>(                                               \
      const device DTYPE* Q [[buffer(0)]],                                    \
      const device DTYPE* K_cache [[buffer(1)]],                              \
      const device DTYPE* V_cache [[buffer(2)]],                              \
      const device int* block_table [[buffer(3)]],                            \
      const device int* seqused_k [[buffer(4)]],                              \
      const device int* cu_seqlens_q [[buffer(5)]],                           \
      device DTYPE* O [[buffer(6)]],                                          \
      device float* LSE [[buffer(7)]],                                        \
      constant PagedAttnParams& p [[buffer(8)]],                              \
      uint3 tid [[threadgroup_position_in_grid]],                             \
      uint simd_gid [[simdgroup_index_in_threadgroup]],                       \
      uint simd_lid [[thread_index_in_simdgroup]]);                           \
  template [[host_name("paged_attention_split_1_" #DTYPE)]] kernel void       \
  paged_attention_split_1<DTYPE>(                                             \
      const device DTYPE* Q [[buffer(0)]],                                    \
      const device DTYPE* K_cache [[buffer(1)]],                              \
      const device DTYPE* V_cache [[buffer(2)]],                              \
      const device int* block_table [[buffer(3)]],                            \
      const device int* seqused_k [[buffer(4)]],                              \
      const device int* cu_seqlens_q [[buffer(5)]],                           \
      device float* O_part [[buffer(6)]],                                     \
      device float* M_part [[buffer(7)]],                                     \
      device float* L_part [[buffer(8)]],                                     \
      constant PagedAttnParams& p [[buffer(9)]],                              \
      uint3 tid [[threadgroup_position_in_grid]],                             \
      uint simd_gid [[simdgroup_index_in_threadgroup]],                       \
      uint simd_lid [[thread_index_in_simdgroup]]);                           \
  template [[host_name("paged_attention_split_2_" #DTYPE)]] kernel void       \
  paged_attention_split_2<DTYPE>(                                             \
      const device float* O_part [[buffer(0)]],                               \
      const device float* M_part [[buffer(1)]],                               \
      const device float* L_part [[buffer(2)]],                               \
      device DTYPE* O [[buffer(3)]],                                          \
      device float* LSE [[buffer(4)]],                                        \
      constant PagedAttnParams& p [[buffer(5)]],                              \
      uint3 tid [[threadgroup_position_in_grid]],                             \
      uint simd_lid [[thread_index_in_simdgroup]]);                           \
  template [[host_name("varlen_flash_attn_fwd_" #DTYPE)]] kernel void         \
  varlen_flash_attn_fwd<DTYPE>(                                               \
      const device DTYPE* Q [[buffer(0)]],                                    \
      const device DTYPE* K [[buffer(1)]],                                    \
      const device DTYPE* V [[buffer(2)]],                                    \
      const device int* cu_seqlens_q [[buffer(3)]],                           \
      const device int* cu_seqlens_k [[buffer(4)]],                           \
      const device int* seqused_k [[buffer(5)]],                              \
      device DTYPE* O [[buffer(6)]],                                          \
      device float* LSE [[buffer(7)]],                                        \
      constant VarlenAttnParams& p [[buffer(8)]],                             \
      uint3 tid [[threadgroup_position_in_grid]],                             \
      uint simd_gid [[simdgroup_index_in_threadgroup]],                       \
      uint simd_lid [[thread_index_in_simdgroup]]);                           \
  template [[host_name("flash_sdpa_fwd_lse_" #DTYPE)]] kernel void            \
  flash_sdpa_fwd_lse<DTYPE>(                                                  \
      const device DTYPE* Q [[buffer(0)]],                                    \
      const device DTYPE* K [[buffer(1)]],                                    \
      const device DTYPE* V [[buffer(2)]],                                    \
      const device uchar* mask_buf [[buffer(3)]],                             \
      device DTYPE* O [[buffer(4)]],                                          \
      device float* LSE [[buffer(5)]],                                        \
      constant FlashDenseAttnParams& p [[buffer(6)]],                         \
      uint3 tid [[threadgroup_position_in_grid]],                             \
      uint simd_gid [[simdgroup_index_in_threadgroup]],                       \
      uint simd_lid [[thread_index_in_simdgroup]]);                           \
  template [[host_name("flash_bwd_preprocess_" #DTYPE)]] kernel void          \
  flash_bwd_preprocess<DTYPE>(                                                \
      const device DTYPE* O [[buffer(0)]],                                    \
      const device DTYPE* dO [[buffer(1)]],                                   \
      device float* D_vec [[buffer(2)]],                                      \
      constant FlashDenseAttnParams& p [[buffer(3)]],                         \
      uint3 tid [[threadgroup_position_in_grid]],                             \
      uint simd_lid [[thread_index_in_simdgroup]]);                           \
  template [[host_name("flash_bwd_dq_" #DTYPE)]] kernel void                  \
  flash_bwd_dq<DTYPE>(                                                        \
      const device DTYPE* Q [[buffer(0)]],                                    \
      const device DTYPE* K [[buffer(1)]],                                    \
      const device DTYPE* V [[buffer(2)]],                                    \
      const device DTYPE* dO [[buffer(3)]],                                   \
      const device float* LSE [[buffer(4)]],                                  \
      const device float* D_vec [[buffer(5)]],                                \
      const device uchar* mask_buf [[buffer(6)]],                             \
      const device int* cu_seq_q [[buffer(7)]],                               \
      const device int* cu_seq_k [[buffer(8)]],                               \
      device DTYPE* dQ [[buffer(9)]],                                         \
      constant FlashDenseAttnParams& p [[buffer(10)]],                        \
      uint3 tid [[threadgroup_position_in_grid]],                             \
      uint simd_gid [[simdgroup_index_in_threadgroup]],                       \
      uint simd_lid [[thread_index_in_simdgroup]]);                           \
  template [[host_name("flash_bwd_dkv_" #DTYPE)]] kernel void                 \
  flash_bwd_dkv<DTYPE>(                                                       \
      const device DTYPE* Q [[buffer(0)]],                                    \
      const device DTYPE* K [[buffer(1)]],                                    \
      const device DTYPE* V [[buffer(2)]],                                    \
      const device DTYPE* dO [[buffer(3)]],                                   \
      const device float* LSE [[buffer(4)]],                                  \
      const device float* D_vec [[buffer(5)]],                                \
      const device uchar* mask_buf [[buffer(6)]],                             \
      const device int* cu_seq_q [[buffer(7)]],                               \
      const device int* cu_seq_k [[buffer(8)]],                               \
      device DTYPE* dK [[buffer(9)]],                                         \
      device DTYPE* dV [[buffer(10)]],                                        \
      constant FlashDenseAttnParams& p [[buffer(11)]],                        \
      uint3 tid [[threadgroup_position_in_grid]],                             \
      uint simd_gid [[simdgroup_index_in_threadgroup]],                       \
      uint simd_lid [[thread_index_in_simdgroup]]);

INSTANTIATE_NEXTGEN_ATTN(float)
INSTANTIATE_NEXTGEN_ATTN(half)
INSTANTIATE_NEXTGEN_ATTN(bfloat)

// ---------------------------------------------------------------------------
// Interleaved rotary position embedding (forward & backward) and fused
// multi-head QKV bias + query rescale kernel.
// ---------------------------------------------------------------------------

struct InterleavedRopeParams {
  uint64_t pairs;
  uint64_t tokens;
  uint64_t half_dim;
  uint64_t table_rows;
  uint64_t position_offset;
  uint32_t negate_sin;
  uint32_t pad;
};

template <typename T>
kernel void rotary_embedding_interleaved(
    device const T* input [[buffer(0)]],
    device T* output [[buffer(1)]],
    device const float* cos_tbl [[buffer(2)]],
    device const float* sin_tbl [[buffer(3)]],
    constant InterleavedRopeParams& p [[buffer(4)]],
    uint tid [[thread_position_in_grid]]) {
  const ulong pair = ulong(tid);
  if (pair >= p.pairs) {
    return;
  }
  const ulong row = pair / p.half_dim;
  const ulong pair_in_row = pair - row * p.half_dim;
  const ulong token = row % p.tokens;
  const ulong table_row = (p.table_rows == 1ul) ? 0ul : (p.position_offset + token);
  const ulong in_off = row * (2ul * p.half_dim) + 2ul * pair_in_row;
  const ulong tbl_off = table_row * p.half_dim + pair_in_row;
  const float x0 = static_cast<float>(input[in_off]);
  const float x1 = static_cast<float>(input[in_off + 1ul]);
  const float c = cos_tbl[tbl_off];
  const float s = (p.negate_sin != 0u) ? -sin_tbl[tbl_off] : sin_tbl[tbl_off];
  output[in_off] = static_cast<T>(x0 * c - x1 * s);
  output[in_off + 1ul] = static_cast<T>(x0 * s + x1 * c);
}

struct TransformBiasRescaleQKVParams {
  uint32_t B;
  uint32_t T;
  uint32_t D;
  uint32_t num_head;
  uint32_t dim_per_head;
  float q_scale;
  uint64_t total_elems;
};

// Splits contiguous qkv [B, T, 3*D] + qkv_bias [3*D] into contiguous
// q_k_v [3, B, num_head, T, dim_per_head], scaling Q by 1/sqrt(dim_per_head).
template <typename T>
kernel void transform_bias_rescale_qkv_kernel(
    device const T* qkv [[buffer(0)]],
    device const T* qkv_bias [[buffer(1)]],
    device T* q_out [[buffer(2)]],
    device T* k_out [[buffer(3)]],
    device T* v_out [[buffer(4)]],
    constant TransformBiasRescaleQKVParams& p [[buffer(5)]],
    uint tid [[thread_position_in_grid]]) {
  const ulong idx = ulong(tid);
  if (idx >= p.total_elems) {
    return;
  }
  const ulong dph = ulong(p.dim_per_head);
  const ulong j = idx % dph;
  const ulong row = idx / dph;
  const ulong t = row % ulong(p.T);
  const ulong nh = (row / ulong(p.T)) % ulong(p.num_head);
  const ulong b = row / (ulong(p.T) * ulong(p.num_head));

  const ulong D = ulong(p.D);
  const ulong in_base = (b * ulong(p.T) + t) * (3ul * D) + nh * dph + j;
  const ulong bias_base = nh * dph + j;

  const float qv = (static_cast<float>(qkv[in_base]) +
                    static_cast<float>(qkv_bias[bias_base])) * p.q_scale;
  const float kv = static_cast<float>(qkv[in_base + D]) +
                   static_cast<float>(qkv_bias[bias_base + D]);
  const float vv = static_cast<float>(qkv[in_base + 2ul * D]) +
                   static_cast<float>(qkv_bias[bias_base + 2ul * D]);
  q_out[idx] = static_cast<T>(qv);
  k_out[idx] = static_cast<T>(kv);
  v_out[idx] = static_cast<T>(vv);
}

struct Fp8KvAttentionParams {
  uint32_t B;
  uint32_t H;
  uint32_t H_kv;
  uint32_t Q;
  uint32_t S;
  uint32_t D;
  uint32_t fmt; // 0=e4m3fn, 1=e5m2
  float softmax_scale;
};

inline float fp8_kv_decode(uchar bits, uint fmt) {
  if (fmt == 1u) {
    return float(as_type<half>(ushort(uint(bits) << 8)));
  }
  uint s = (uint(bits) >> 7) & 1u;
  uint e = (uint(bits) >> 3) & 0xFu;
  uint m = uint(bits) & 0x7u;
  if (e == 15u && m == 7u) {
    return as_type<float>(0x7FC00000u | (s << 31));
  }
  float val = (e == 0u) ? (float(m) * (1.0f / 512.0f))
                        : as_type<float>(((e + 120u) << 23) | (m << 20));
  return s ? -val : val;
}

template <typename T>
kernel void fp8_kv_attention_fwd_kernel(
    device const T* query [[buffer(0)]],
    device const uchar* key [[buffer(1)]],
    device const uchar* value [[buffer(2)]],
    device const float* k_scale [[buffer(3)]],
    device const float* v_scale [[buffer(4)]],
    device T* out [[buffer(5)]],
    constant Fp8KvAttentionParams& p [[buffer(6)]],
    uint3 tgid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint simd_gid [[simdgroup_index_in_threadgroup]],
    uint simd_lid [[thread_index_in_simdgroup]]) {
  const uint q_idx = tgid.x;
  const uint h = tgid.y;
  const uint b = tgid.z;
  if (q_idx >= p.Q || h >= p.H || b >= p.B) {
    return;
  }

  threadgroup float fp8_lut[256];
  threadgroup float q_smem[256];
  threadgroup float partial_m[8];
  threadgroup float partial_l[8];
  threadgroup float partial_o[8 * 256];

  fp8_lut[tid] = fp8_kv_decode(uchar(tid), p.fmt);
  const ulong q_base =
      ((ulong(b) * ulong(p.H) + ulong(h)) * ulong(p.Q) + ulong(q_idx)) *
      ulong(p.D);
  if (tid < p.D) {
    q_smem[tid] = float(query[q_base + tid]);
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);

  const uint group_size = p.H / p.H_kv;
  const uint h_kv = h / group_size;
  const ulong g_idx = ulong(b) * ulong(p.H_kv) + ulong(h_kv);
  const float score_scale = p.softmax_scale * k_scale[g_idx];
  const float sv = v_scale[g_idx];
  const ulong kv_base = g_idx * ulong(p.S) * ulong(p.D);

  float sg_m = -INFINITY;
  float sg_l = 0.0f;
  float acc[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
  const uint num_chunks = (p.D + 31u) >> 5;

  for (uint t = simd_gid; t < p.S; t += 8u) {
    const ulong row_off = kv_base + ulong(t) * ulong(p.D);
    float dot = 0.0f;
    for (uint r = 0u; r < num_chunks; ++r) {
      const uint d = simd_lid + (r << 5);
      if (d < p.D) {
        dot = fma(q_smem[d], fp8_lut[key[row_off + d]], dot);
      }
    }
    dot = simd_sum(dot);
    const float score = dot * score_scale;
    const float new_m = fmax(sg_m, score);
    const float alpha = (sg_l > 0.0f) ? exp(sg_m - new_m) : 0.0f;
    const float beta = exp(score - new_m);
    sg_l = sg_l * alpha + beta;
    sg_m = new_m;
    for (uint r = 0u; r < num_chunks; ++r) {
      const uint d = simd_lid + (r << 5);
      if (d < p.D) {
        acc[r] = fma(beta, fp8_lut[value[row_off + d]], acc[r] * alpha);
      }
    }
  }

  if (simd_lid == 0u) {
    partial_m[simd_gid] = sg_m;
    partial_l[simd_gid] = sg_l;
  }
  for (uint r = 0u; r < num_chunks; ++r) {
    const uint d = simd_lid + (r << 5);
    if (d < p.D) {
      partial_o[simd_gid * 256u + d] = acc[r];
    }
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);

  if (tid < p.D) {
    float m_all = -INFINITY;
    for (uint w = 0u; w < 8u; ++w) {
      if (partial_l[w] > 0.0f) {
        m_all = fmax(m_all, partial_m[w]);
      }
    }
    float num = 0.0f;
    float den = 0.0f;
    for (uint w = 0u; w < 8u; ++w) {
      if (partial_l[w] > 0.0f) {
        const float wt = exp(partial_m[w] - m_all);
        num = fma(wt, partial_o[w * 256u + tid], num);
        den = fma(wt, partial_l[w], den);
      }
    }
    const float res = (den > 0.0f) ? ((num / den) * sv) : 0.0f;
    out[q_base + tid] = static_cast<T>(res);
  }
}

#define INSTANTIATE_ATTN_UTILS(DTYPE)                                          \
  template [[host_name("rotary_embedding_interleaved_" #DTYPE)]] kernel void   \
  rotary_embedding_interleaved<DTYPE>(                                         \
      device const DTYPE* input [[buffer(0)]],                                 \
      device DTYPE* output [[buffer(1)]],                                      \
      device const float* cos_tbl [[buffer(2)]],                               \
      device const float* sin_tbl [[buffer(3)]],                               \
      constant InterleavedRopeParams& p [[buffer(4)]],                         \
      uint tid [[thread_position_in_grid]]);                                   \
  template [[host_name("transform_bias_rescale_qkv_" #DTYPE)]] kernel void     \
  transform_bias_rescale_qkv_kernel<DTYPE>(                                    \
      device const DTYPE* qkv [[buffer(0)]],                                   \
      device const DTYPE* qkv_bias [[buffer(1)]],                              \
      device DTYPE* q_out [[buffer(2)]],                                       \
      device DTYPE* k_out [[buffer(3)]],                                       \
      device DTYPE* v_out [[buffer(4)]],                                       \
      constant TransformBiasRescaleQKVParams& p [[buffer(5)]],                 \
      uint tid [[thread_position_in_grid]]);                                   \
  template [[host_name("fp8_kv_attention_fwd_" #DTYPE)]] kernel void           \
  fp8_kv_attention_fwd_kernel<DTYPE>(                                          \
      device const DTYPE* query [[buffer(0)]],                                 \
      device const uchar* key [[buffer(1)]],                                   \
      device const uchar* value [[buffer(2)]],                                 \
      device const float* k_scale [[buffer(3)]],                               \
      device const float* v_scale [[buffer(4)]],                               \
      device DTYPE* out [[buffer(5)]],                                         \
      constant Fp8KvAttentionParams& p [[buffer(6)]],                          \
      uint3 tgid [[threadgroup_position_in_grid]],                             \
      uint tid [[thread_index_in_threadgroup]],                                \
      uint simd_gid [[simdgroup_index_in_threadgroup]],                        \
      uint simd_lid [[thread_index_in_simdgroup]]);

INSTANTIATE_ATTN_UTILS(float)
INSTANTIATE_ATTN_UTILS(half)
INSTANTIATE_ATTN_UTILS(bfloat)
