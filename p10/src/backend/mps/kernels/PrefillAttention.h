// High-throughput FlashAttention prefill kernels for Apple Silicon MPS.
//
// Two compilation tiers:
//   1. Metal 3.2+ (`prefill_attention_*`): mixed-precision simdgroup_matrix<T,8,8>
//      MMA with register-resident Q tiles, non-aliased K/V smem staging, lazy
//      O-rescaling, reverse-causal wave scheduling, and 128-bit vectorized loads.
//   2. Metal 4.0 MPP (`prefill_attention_nax_*`, guarded by __METAL_VERSION__>=400
//      and runtime-gated on has_mpp()): zero-threadgroup-memory, zero-barrier
//      16x32x16 execution_simdgroup cooperative MMA on dedicated Neural
//      Accelerators, unroll_count(4) K-dim interleaving, lazy O-rescaling
//      (m > M + 8.0), vectorized 64/128-bit fragment loads, and per-simdgroup
//      independent causal exit.
//
// Supports causal masking, optional additive/bool masks, GQA/MQA, softcapping,
// and arbitrary [B, H, L, D] unit-inner-stride layouts.
//
// Included from PrefillAttention.metal — no top-level includes / `using` here.
#pragma once

#include "common.h"

#if __METAL_VERSION__ >= 400 && \
    __has_include(<MetalPerformancePrimitives/MetalPerformancePrimitives.h>)
#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>
#include <metal_cooperative_tensor>
#define TP_PREFILL_HAS_MPP 1
#else
#define TP_PREFILL_HAS_MPP 0
#endif

#define PREFILL_PRAGMA_UNROLL _Pragma("clang loop unroll(full)")

namespace prefill_detail {

METAL_FUNC bool mask_is_true(bool v) {
  return v;
}
template <typename U>
METAL_FUNC bool mask_is_true(U v) {
  return static_cast<float>(v) != 0.0f;
}

METAL_FUNC float mask_to_float(bool v) {
  return v ? 1.0f : 0.0f;
}
template <typename U>
METAL_FUNC float mask_to_float(U v) {
  return static_cast<float>(v);
}

// Returns the (col, row) coordinates of the first of the 2 elements owned by
// `simd_lane_id` inside an Apple Silicon 8x8 simdgroup_matrix fragment.
// Both elements owned by a lane lie on the same row `fm`, at columns `fn` and
// `fn + 1`.
METAL_FUNC constexpr short2 mma_frag_coord(ushort simd_lane_id) {
  const short qid = short(simd_lane_id >> 2);
  const short fm = (qid & 4) + short((simd_lane_id >> 1) & 3);
  const short fn = ((qid & 2) << 1) + short((simd_lane_id & 1) << 1);
  return short2(fn, fm);
}

// Cooperative 128-bit vectorized row-major block loader from device memory to
// 16-byte-aligned threadgroup memory (`LD_DST` must be divisible by `VEC`).
template <typename T, short BROWS, short BCOLS, short LD_DST, short TGP_SIZE>
struct FastRowBlockLoader {
  static constant constexpr short VEC = 16 / sizeof(T); // 8 for bf16/fp16, 4 for fp32
  static constant constexpr short VEC_COLS = BCOLS / VEC;
  static constant constexpr short TOTAL_VECS = BROWS * VEC_COLS;

  const device T* src;
  threadgroup T* dst;
  const int src_ld;
  const short thread_idx;
  const bool aligned;

  METAL_FUNC FastRowBlockLoader(
      const device T* src_,
      int src_ld_,
      threadgroup T* dst_,
      bool aligned_,
      ushort thread_idx_)
      : src(src_),
        dst(dst_),
        src_ld(src_ld_),
        thread_idx(short(thread_idx_)),
        aligned(aligned_) {}

  METAL_FUNC void load_unsafe() const {
    if (aligned) {
      PREFILL_PRAGMA_UNROLL
      for (short idx = thread_idx; idx < TOTAL_VECS; idx += TGP_SIZE) {
        const short r = idx / VEC_COLS;
        const short c = (idx % VEC_COLS) * VEC;
        *reinterpret_cast<threadgroup uint4*>(dst + r * LD_DST + c) =
            *reinterpret_cast<const device uint4*>(src + r * src_ld + c);
      }
    } else {
      PREFILL_PRAGMA_UNROLL
      for (short idx = thread_idx; idx < TOTAL_VECS; idx += TGP_SIZE) {
        const short r = idx / VEC_COLS;
        const short c = (idx % VEC_COLS) * VEC;
        threadgroup T* dptr = dst + r * LD_DST + c;
        const device T* sptr = src + r * src_ld + c;
        PREFILL_PRAGMA_UNROLL
        for (short j = 0; j < VEC; ++j) {
          dptr[j] = sptr[j];
        }
      }
    }
  }

  METAL_FUNC void load_safe(int valid_rows) const {
    if (aligned) {
      PREFILL_PRAGMA_UNROLL
      for (short idx = thread_idx; idx < TOTAL_VECS; idx += TGP_SIZE) {
        const short r = idx / VEC_COLS;
        const short c = (idx % VEC_COLS) * VEC;
        threadgroup uint4* dptr =
            reinterpret_cast<threadgroup uint4*>(dst + r * LD_DST + c);
        if (int(r) < valid_rows) {
          *dptr = *reinterpret_cast<const device uint4*>(src + r * src_ld + c);
        } else {
          *dptr = uint4(0u);
        }
      }
    } else {
      PREFILL_PRAGMA_UNROLL
      for (short idx = thread_idx; idx < TOTAL_VECS; idx += TGP_SIZE) {
        const short r = idx / VEC_COLS;
        const short c = (idx % VEC_COLS) * VEC;
        threadgroup T* dptr = dst + r * LD_DST + c;
        if (int(r) < valid_rows) {
          const device T* sptr = src + r * src_ld + c;
          PREFILL_PRAGMA_UNROLL
          for (short j = 0; j < VEC; ++j) {
            dptr[j] = sptr[j];
          }
        } else {
          PREFILL_PRAGMA_UNROLL
          for (short j = 0; j < VEC; ++j) {
            dptr[j] = T(0);
          }
        }
      }
    }
  }

  METAL_FUNC void advance_rows() {
    src += int64_t(BROWS) * int64_t(src_ld);
  }
};

#if TP_PREFILL_HAS_MPP
// 16x16 register fragment helpers for Metal 4 execution_simdgroup cooperative MMA.
// Each of the 32 lanes owns 8 elements arranged as 2 rows (fm, fm+8) x 4
// contiguous columns (fn..fn+3). Lanes sharing the same rows differ by XOR 1
// and XOR 8.
METAL_FUNC constexpr short2 mpp_frag16_coord(ushort simd_lane_id) {
  const short qid = short(simd_lane_id >> 2);
  const short fm = (qid & 4) | short((simd_lane_id >> 1) & 3);
  const short fn = ((qid & 2) | short(simd_lane_id & 1)) * 4;
  return short2(fn, fm);
}

template <typename T>
METAL_FUNC void load_frag16(
    thread metal::vec<T, 8>& dst,
    const device T* src,
    int row_stride,
    short2 sc,
    bool aligned4) {
  const device T* r0 = src + int64_t(sc.y) * int64_t(row_stride) + int(sc.x);
  const device T* r1 = r0 + int64_t(8) * int64_t(row_stride);
  if (aligned4) {
    using V4 = p10::metal::vec4type_t<T>;
    const V4 v0 = *reinterpret_cast<const device V4*>(r0);
    const V4 v1 = *reinterpret_cast<const device V4*>(r1);
    dst[0] = v0[0];
    dst[1] = v0[1];
    dst[2] = v0[2];
    dst[3] = v0[3];
    dst[4] = v1[0];
    dst[5] = v1[1];
    dst[6] = v1[2];
    dst[7] = v1[3];
  } else {
    PREFILL_PRAGMA_UNROLL
    for (short j = 0; j < 4; ++j) {
      dst[j] = r0[j];
      dst[4 + j] = r1[j];
    }
  }
}

template <typename T>
METAL_FUNC void load_frag16_rows(
    thread metal::vec<T, 8>& dst,
    const device T* src,
    int row_stride,
    short2 sc,
    int valid_rows,
    bool aligned4) {
  const int r0_idx = int(sc.y);
  const int r1_idx = r0_idx + 8;
  if (r0_idx < valid_rows) {
    const device T* r0 = src + int64_t(r0_idx) * int64_t(row_stride) + int(sc.x);
    if (aligned4) {
      using V4 = p10::metal::vec4type_t<T>;
      const V4 v0 = *reinterpret_cast<const device V4*>(r0);
      dst[0] = v0[0];
      dst[1] = v0[1];
      dst[2] = v0[2];
      dst[3] = v0[3];
    } else {
      PREFILL_PRAGMA_UNROLL
      for (short j = 0; j < 4; ++j) {
        dst[j] = r0[j];
      }
    }
  } else {
    dst[0] = T(0);
    dst[1] = T(0);
    dst[2] = T(0);
    dst[3] = T(0);
  }
  if (r1_idx < valid_rows) {
    const device T* r1 = src + int64_t(r1_idx) * int64_t(row_stride) + int(sc.x);
    if (aligned4) {
      using V4 = p10::metal::vec4type_t<T>;
      const V4 v1 = *reinterpret_cast<const device V4*>(r1);
      dst[4] = v1[0];
      dst[5] = v1[1];
      dst[6] = v1[2];
      dst[7] = v1[3];
    } else {
      PREFILL_PRAGMA_UNROLL
      for (short j = 0; j < 4; ++j) {
        dst[4 + j] = r1[j];
      }
    }
  } else {
    dst[4] = T(0);
    dst[5] = T(0);
    dst[6] = T(0);
    dst[7] = T(0);
  }
}

template <typename T>
METAL_FUNC void store_frag16_f32(
    const thread metal::vec<float, 8>& src,
    device T* dst,
    int row_stride,
    short2 sc,
    float s0,
    float s1,
    int valid_rows,
    bool full_tile,
    bool aligned4) {
  const int r0_idx = int(sc.y);
  const int r1_idx = r0_idx + 8;
  if (full_tile || r0_idx < valid_rows) {
    device T* r0 = dst + int64_t(r0_idx) * int64_t(row_stride) + int(sc.x);
    if (aligned4) {
      using V4 = p10::metal::vec4type_t<T>;
      *reinterpret_cast<device V4*>(r0) = V4(
          static_cast<T>(src[0] * s0),
          static_cast<T>(src[1] * s0),
          static_cast<T>(src[2] * s0),
          static_cast<T>(src[3] * s0));
    } else {
      r0[0] = static_cast<T>(src[0] * s0);
      r0[1] = static_cast<T>(src[1] * s0);
      r0[2] = static_cast<T>(src[2] * s0);
      r0[3] = static_cast<T>(src[3] * s0);
    }
  }
  if (full_tile || r1_idx < valid_rows) {
    device T* r1 = dst + int64_t(r1_idx) * int64_t(row_stride) + int(sc.x);
    if (aligned4) {
      using V4 = p10::metal::vec4type_t<T>;
      *reinterpret_cast<device V4*>(r1) = V4(
          static_cast<T>(src[4] * s1),
          static_cast<T>(src[5] * s1),
          static_cast<T>(src[6] * s1),
          static_cast<T>(src[7] * s1));
    } else {
      r1[0] = static_cast<T>(src[4] * s1);
      r1[1] = static_cast<T>(src[5] * s1);
      r1[2] = static_cast<T>(src[6] * s1);
      r1[3] = static_cast<T>(src[7] * s1);
    }
  }
}

// 16x32x16 Neural Accelerator cooperative MMA (D += A @ B or D += A @ B^T).
// Accumulates two 16x16 FP32 fragments (Cn0, Cn1) from one 16x16 A fragment
// and two 16x16 B fragments (Bn0, Bn1) purely in registers.
template <typename T, bool TRANS_B>
METAL_FUNC void mpp_mma_16x32x16(
    thread metal::vec<float, 8>& Cn0,
    thread metal::vec<float, 8>& Cn1,
    const thread metal::vec<T, 8>& A,
    const thread metal::vec<T, 8>& Bn0,
    const thread metal::vec<T, 8>& Bn1) {
  constexpr auto desc = mpp::tensor_ops::matmul2d_descriptor(
      16,
      32,
      16,
      false,
      TRANS_B,
      true,
      mpp::tensor_ops::matmul2d_descriptor::mode::multiply_accumulate);
  mpp::tensor_ops::matmul2d<desc, metal::execution_simdgroup> op;

  auto ct_a = op.template get_left_input_cooperative_tensor<T, T, float>();
  auto ct_b = op.template get_right_input_cooperative_tensor<T, T, float>();
  auto ct_c = op.template get_destination_cooperative_tensor<
      metal::remove_addrspace_t<decltype(ct_a)>,
      metal::remove_addrspace_t<decltype(ct_b)>,
      float>();

  PREFILL_PRAGMA_UNROLL
  for (short i = 0; i < 8; ++i) {
    ct_a[i] = A[i];
    ct_b[i] = Bn0[i];
    ct_b[8 + i] = Bn1[i];
    ct_c[i] = Cn0[i];
    ct_c[8 + i] = Cn1[i];
  }

  op.run(ct_a, ct_b, ct_c);

  PREFILL_PRAGMA_UNROLL
  for (short i = 0; i < 8; ++i) {
    Cn0[i] = ct_c[i];
    Cn1[i] = ct_c[8 + i];
  }
}
#endif // TP_PREFILL_HAS_MPP

} // namespace prefill_detail

struct PrefillAttnParams {
  int B;          // batch size
  int H;          // number of query heads
  int D;          // head dim
  int qL;         // query sequence length
  int kL;         // key sequence length
  int gqa_factor; // num_q_heads / num_kv_heads
  float scale;
  float softcapping;
  // Strides (B, H, L) - element stride in last dim is assumed to be 1.
  int64_t Q_strides[3];
  int64_t K_strides[3];
  int64_t V_strides[3];
  int64_t O_strides[3];
};

struct PrefillAttnMaskParams {
  int64_t M_strides[4]; // (B, H, qL, kL)
};

// ---------------------------------------------------------------------------
// Tier 1: Metal 3.2+ simdgroup_matrix<T,8,8> FlashAttention Prefill
// (with lazy O-rescaling when row_max <= max_score + 8.0)
// ---------------------------------------------------------------------------
template <
    typename T,
    int BQ,
    int BK,
    int BD,
    int WM,
    int WN,
    bool HAS_MASK,
    bool DO_CAUSAL,
    typename MaskType = float>
[[kernel, max_total_threads_per_threadgroup(WM * WN * 32)]] void
prefill_attention(
    const device T* Q [[buffer(0)]],
    const device T* K [[buffer(1)]],
    const device T* V [[buffer(2)]],
    device T* O [[buffer(3)]],
    const constant PrefillAttnParams* params [[buffer(4)]],
    const constant PrefillAttnMaskParams* mask_params [[buffer(5)]],
    const device MaskType* mask [[buffer(6)]],
    uint simd_lane_id [[thread_index_in_simdgroup]],
    uint simd_group_id [[simdgroup_index_in_threadgroup]],
    uint3 tid [[threadgroup_position_in_grid]],
    uint3 tpg [[threadgroups_per_grid]]) {
  using AccumType = p10::metal::accum_t<T>;
  using MatT = metal::simdgroup_matrix<T, 8, 8>;
  using MatAcc = metal::simdgroup_matrix<AccumType, 8, 8>;

  constexpr bool has_mask = HAS_MASK;
  constexpr bool do_causal = DO_CAUSAL;
  constexpr bool is_bool_mask = HAS_MASK && is_same_v<MaskType, bool>;

  constexpr short kFragSize = 8;
  constexpr short kNWarps = WM * WN;
  constexpr short kTgpSize = kNWarps * 32;
  constexpr short TK = BK / kFragSize;
  constexpr short TD = BD / kFragSize;
  constexpr short D_CHUNK = (TD % 4 == 0) ? 4 : ((TD % 2 == 0) ? 2 : 1);

  constexpr bool Q_IN_REGS = (sizeof(T) == 2) && (BD <= 128);

  static_assert(
      BQ == kNWarps * kFragSize,
      "Each simdgroup owns exactly one 8-row Q strip.");

  const int batch_idx = int(tid.z);
  const int head_idx = int(tid.y);
  const int block_idx =
      do_causal ? (int(tpg.x) - 1 - int(tid.x)) : int(tid.x);

  const int q_seq_len = params->qL;
  const int k_seq_len = params->kL;
  const int q_block_start = block_idx * BQ;
  if (q_block_start >= q_seq_len) {
    return;
  }

  const int kv_head_idx = head_idx / params->gqa_factor;

  const int64_t q_off = int64_t(batch_idx) * params->Q_strides[0] +
      int64_t(head_idx) * params->Q_strides[1] +
      int64_t(q_block_start) * params->Q_strides[2];
  const int64_t k_off = int64_t(batch_idx) * params->K_strides[0] +
      int64_t(kv_head_idx) * params->K_strides[1];
  const int64_t v_off = int64_t(batch_idx) * params->V_strides[0] +
      int64_t(kv_head_idx) * params->V_strides[1];
  const int64_t o_off = int64_t(batch_idx) * params->O_strides[0] +
      int64_t(head_idx) * params->O_strides[1] +
      int64_t(q_block_start) * params->O_strides[2];

  Q += q_off;
  K += k_off;
  V += v_off;
  O += o_off;

  if IF_CONSTEXPR (has_mask) {
    mask += int64_t(batch_idx) * mask_params->M_strides[0] +
        int64_t(head_idx) * mask_params->M_strides[1];
  }

  constexpr short VEC = 16 / sizeof(T);
  constexpr short PAD = VEC;
  constexpr short LD = BD + PAD;
  constexpr short SMEM_ROWS =
      Q_IN_REGS ? ((BQ > 2 * BK) ? BQ : (2 * BK)) : (BQ + BK);
  constexpr int SMEM_UINT4S = (SMEM_ROWS * LD) / VEC;

  threadgroup uint4 smem_raw[SMEM_UINT4S];
  threadgroup T* smem = reinterpret_cast<threadgroup T*>(smem_raw);
  threadgroup T* Qs = smem;
  threadgroup T* Ks = Q_IN_REGS ? smem : (smem + BQ * LD);
  threadgroup T* Vs = Q_IN_REGS ? (smem + BK * LD) : (smem + BQ * LD);

  const int q_seq_stride = int(params->Q_strides[2]);
  const int k_seq_stride = int(params->K_strides[2]);
  const int v_seq_stride = int(params->V_strides[2]);
  const int o_seq_stride = int(params->O_strides[2]);

  const int64_t align_mask = int64_t(VEC - 1);
  const bool q_aligned =
      ((q_off & align_mask) == 0) && ((q_seq_stride & int(align_mask)) == 0);
  const bool k_aligned =
      ((k_off & align_mask) == 0) && ((k_seq_stride & int(align_mask)) == 0);
  const bool v_aligned =
      ((v_off & align_mask) == 0) && ((v_seq_stride & int(align_mask)) == 0);

  const ushort thread_idx = ushort(simd_group_id * 32u + simd_lane_id);

  using QLoader = prefill_detail::FastRowBlockLoader<T, BQ, BD, LD, kTgpSize>;
  using KVLoader = prefill_detail::FastRowBlockLoader<T, BK, BD, LD, kTgpSize>;

  QLoader loader_q(Q, q_seq_stride, Qs, q_aligned, thread_idx);
  KVLoader loader_k(K, k_seq_stride, Ks, k_aligned, thread_idx);
  KVLoader loader_v(V, v_seq_stride, Vs, v_aligned, thread_idx);

  const bool use_softcap = (params->softcapping > 0.0f);
  const AccumType kLog2E = AccumType(1.44269504088896340736f);
  const AccumType score_scale = use_softcap
      ? AccumType(params->scale / params->softcapping)
      : AccumType(params->scale * 1.44269504088896340736f);
  const AccumType cap_log2 = AccumType(params->softcapping) * kLog2E;

  const short2 coord = prefill_detail::mma_frag_coord(ushort(simd_lane_id));
  const short sn = coord.x;
  const short sm = coord.y;
  const short tm = short(simd_group_id) * kFragSize;
  const int sg_row_start = q_block_start + int(tm);

  const int q_block_end = min(q_block_start + BQ, q_seq_len);
  const int q_block_size = q_block_end - q_block_start;

  if (q_block_size < BQ) {
    loader_q.load_safe(q_block_size);
  } else {
    loader_q.load_unsafe();
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);

  MatT Q_reg[Q_IN_REGS ? TD : 1];
  if IF_CONSTEXPR (Q_IN_REGS) {
    PREFILL_PRAGMA_UNROLL
    for (short d = 0; d < TD; ++d) {
      simdgroup_load(Q_reg[Q_IN_REGS ? d : 0], Qs + int(tm) * LD + int(d) * 8,
                     ulong(LD));
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
  }

  MatAcc O_mat[TD];
  PREFILL_PRAGMA_UNROLL
  for (short d = 0; d < TD; ++d) {
    O_mat[d] = make_filled_simdgroup_matrix<AccumType, 8>(AccumType(0));
  }

  AccumType max_score = -INFINITY;
  AccumType sum_score = AccumType(0);

  int kb_lim = p10::metal::ceil_div(k_seq_len, BK);
  if IF_CONSTEXPR (do_causal) {
    kb_lim = min(kb_lim, p10::metal::ceil_div(q_block_end, BK));
  }

  for (int kb = 0; kb < kb_lim; ++kb) {
    const int k_start = kb * BK;
    const int k_block_size = min(k_seq_len - k_start, BK);
    const bool k_partial = (k_block_size < BK);

    if (k_partial) {
      loader_k.load_safe(k_block_size);
      if IF_CONSTEXPR (Q_IN_REGS) {
        loader_v.load_safe(k_block_size);
      }
    } else {
      loader_k.load_unsafe();
      if IF_CONSTEXPR (Q_IN_REGS) {
        loader_v.load_unsafe();
      }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const bool sg_active =
        (sg_row_start < q_seq_len) &&
        (!do_causal || (sg_row_start + (kFragSize - 1) >= k_start));

    MatT P_mat[TK];

    if (sg_active) {
      MatAcc S_mat[TK];
      PREFILL_PRAGMA_UNROLL
      for (short k = 0; k < TK; ++k) {
        S_mat[k] = make_filled_simdgroup_matrix<AccumType, 8>(AccumType(0));
      }

      PREFILL_PRAGMA_UNROLL
      for (short d = 0; d < TD; ++d) {
        MatT q_frag;
        if IF_CONSTEXPR (Q_IN_REGS) {
          q_frag = Q_reg[Q_IN_REGS ? d : 0];
        } else {
          simdgroup_load(q_frag, Qs + int(tm) * LD + int(d) * 8, ulong(LD));
        }
        MatT k_frag[TK];
        PREFILL_PRAGMA_UNROLL
        for (short k = 0; k < TK; ++k) {
          simdgroup_load(k_frag[k], Ks + int(k * 8) * LD + int(d) * 8,
                         ulong(LD), ulong2(0, 0), true);
        }
        PREFILL_PRAGMA_UNROLL
        for (short k = 0; k < TK; ++k) {
          simdgroup_multiply_accumulate(S_mat[k], q_frag, k_frag[k], S_mat[k]);
        }
      }

      thread vec<AccumType, 2> s_vals[TK];
      PREFILL_PRAGMA_UNROLL
      for (short k = 0; k < TK; ++k) {
        vec<AccumType, 2> sv(S_mat[k].thread_elements()[0],
                             S_mat[k].thread_elements()[1]);
        sv *= score_scale;
        if (use_softcap) {
          sv[0] = metal::tanh(metal::clamp(
                      sv[0], AccumType(-10.0f), AccumType(10.0f))) *
              cap_log2;
          sv[1] = metal::tanh(metal::clamp(
                      sv[1], AccumType(-10.0f), AccumType(10.0f))) *
              cap_log2;
        }
        s_vals[k] = sv;
      }

      if (k_partial) {
        PREFILL_PRAGMA_UNROLL
        for (short k = 0; k < TK; ++k) {
          const int c0 = int(k) * 8 + int(sn);
          if (c0 >= k_block_size) {
            s_vals[k][0] = -INFINITY;
          }
          if (c0 + 1 >= k_block_size) {
            s_vals[k][1] = -INFINITY;
          }
        }
      }

      if IF_CONSTEXPR (do_causal) {
        if (k_start + BK - 1 > sg_row_start) {
          const int row_pos = sg_row_start + int(sm);
          PREFILL_PRAGMA_UNROLL
          for (short k = 0; k < TK; ++k) {
            const int col_pos = k_start + int(k) * 8 + int(sn);
            if (row_pos < col_pos) {
              s_vals[k][0] = -INFINITY;
            }
            if (row_pos < col_pos + 1) {
              s_vals[k][1] = -INFINITY;
            }
          }
        }
      }

      if IF_CONSTEXPR (has_mask) {
        const int row_pos = sg_row_start + int(sm);
        if (row_pos < q_seq_len) {
          const int64_t row_off = int64_t(row_pos) * mask_params->M_strides[2];
          const int64_t col_stride = mask_params->M_strides[3];
          PREFILL_PRAGMA_UNROLL
          for (short k = 0; k < TK; ++k) {
            const int c0 = k_start + int(k) * 8 + int(sn);
            const int c1 = c0 + 1;
            if (c0 < k_seq_len) {
              const int64_t m_idx0 = row_off + int64_t(c0) * col_stride;
              if IF_CONSTEXPR (is_bool_mask) {
                if (!prefill_detail::mask_is_true(mask[m_idx0])) {
                  s_vals[k][0] = -INFINITY;
                }
              } else {
                s_vals[k][0] +=
                    AccumType(prefill_detail::mask_to_float(mask[m_idx0])) *
                    kLog2E;
              }
            }
            if (c1 < k_seq_len) {
              const int64_t m_idx1 = row_off + int64_t(c1) * col_stride;
              if IF_CONSTEXPR (is_bool_mask) {
                if (!prefill_detail::mask_is_true(mask[m_idx1])) {
                  s_vals[k][1] = -INFINITY;
                }
              } else {
                s_vals[k][1] +=
                    AccumType(prefill_detail::mask_to_float(mask[m_idx1])) *
                    kLog2E;
              }
            }
          }
        }
      }

      // Lazy online softmax: rescale O only when row_max jumps by > 8.0
      // (2^8 = 256 stays safely in half/bfloat range; skips ~90% of O rescales).
      AccumType blk_max = -INFINITY;
      PREFILL_PRAGMA_UNROLL
      for (short k = 0; k < TK; ++k) {
        blk_max = p10::metal::max(
            blk_max, p10::metal::max(s_vals[k][0], s_vals[k][1]));
      }
      blk_max = p10::metal::max(blk_max, simd_shuffle_xor(blk_max, ushort(1)));
      blk_max = p10::metal::max(blk_max, simd_shuffle_xor(blk_max, ushort(8)));

      const AccumType new_max = p10::metal::max(max_score, blk_max);
      if (new_max != new_max) {
        max_score = NAN;
        sum_score = NAN;
      } else if (new_max > max_score + AccumType(8.0f)) {
        const AccumType factor = (max_score == -INFINITY)
            ? AccumType(0)
            : fast::exp2(max_score - new_max);
        max_score = new_max;
        sum_score *= factor;
        PREFILL_PRAGMA_UNROLL
        for (short d = 0; d < TD; ++d) {
          O_mat[d].thread_elements()[0] *= factor;
          O_mat[d].thread_elements()[1] *= factor;
        }
      }

      AccumType row_sum = AccumType(0);
      PREFILL_PRAGMA_UNROLL
      for (short k = 0; k < TK; ++k) {
        const AccumType p0 = (max_score == -INFINITY)
            ? AccumType(0)
            : fast::exp2(s_vals[k][0] - max_score);
        const AccumType p1 = (max_score == -INFINITY)
            ? AccumType(0)
            : fast::exp2(s_vals[k][1] - max_score);
        row_sum += p0 + p1;
        P_mat[k].thread_elements()[0] = static_cast<T>(p0);
        P_mat[k].thread_elements()[1] = static_cast<T>(p1);
      }
      row_sum += simd_shuffle_xor(row_sum, ushort(1));
      row_sum += simd_shuffle_xor(row_sum, ushort(8));
      sum_score += row_sum;
    }

    if IF_CONSTEXPR (!Q_IN_REGS) {
      threadgroup_barrier(mem_flags::mem_threadgroup);
      if (k_partial) {
        loader_v.load_safe(k_block_size);
      } else {
        loader_v.load_unsafe();
      }
      threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    if (sg_active) {
      PREFILL_PRAGMA_UNROLL
      for (short k = 0; k < TK; ++k) {
        PREFILL_PRAGMA_UNROLL
        for (short d0 = 0; d0 < TD; d0 += D_CHUNK) {
          MatT v_frag[D_CHUNK];
          PREFILL_PRAGMA_UNROLL
          for (short dc = 0; dc < D_CHUNK; ++dc) {
            simdgroup_load(v_frag[dc],
                           Vs + int(k * 8) * LD + int((d0 + dc) * 8),
                           ulong(LD));
          }
          PREFILL_PRAGMA_UNROLL
          for (short dc = 0; dc < D_CHUNK; ++dc) {
            simdgroup_multiply_accumulate(
                O_mat[d0 + dc], P_mat[k], v_frag[dc], O_mat[d0 + dc]);
          }
        }
      }
    }

    loader_k.advance_rows();
    loader_v.advance_rows();

    if (kb + 1 < kb_lim) {
      threadgroup_barrier(mem_flags::mem_threadgroup);
    }
  }

  if (sg_row_start < q_seq_len) {
    const int row_out = int(tm) + int(sm);
    if (q_block_size == BQ || row_out < q_block_size) {
      const AccumType inv_sum =
          (max_score == -INFINITY || sum_score == AccumType(0))
          ? AccumType(0)
          : (AccumType(1) / sum_score);
      device T* O_row = O + int64_t(row_out) * int64_t(o_seq_stride) + int(sn);
      PREFILL_PRAGMA_UNROLL
      for (short d = 0; d < TD; ++d) {
        O_row[int(d) * 8 + 0] =
            static_cast<T>(O_mat[d].thread_elements()[0] * inv_sum);
        O_row[int(d) * 8 + 1] =
            static_cast<T>(O_mat[d].thread_elements()[1] * inv_sum);
      }
    }
  }
}

// ---------------------------------------------------------------------------
// Tier 2: Metal 4.0 Zero-Smem Zero-Barrier Neural Accelerator Prefill
//   BQ=64, BK=32, WM=4 (128 threads = 4 simdgroups, 16 Q rows/simdgroup)
//   Uses execution_simdgroup 16x32x16 cooperative MMA for BOTH Q@K^T and P@V,
//   unroll_count(4) D-loop interleaving, lazy O-rescaling (m > M + 8.0),
//   per-simdgroup independent causal loop bound, and vectorized 64-bit loads.
// ---------------------------------------------------------------------------
#if TP_PREFILL_HAS_MPP
template <
    typename T,
    int BQ,
    int BK,
    int BD,
    int WM,
    bool HAS_MASK,
    bool DO_CAUSAL,
    typename MaskType = float>
[[kernel, max_total_threads_per_threadgroup(WM * 32)]] void
prefill_attention_nax(
    const device T* Q [[buffer(0)]],
    const device T* K [[buffer(1)]],
    const device T* V [[buffer(2)]],
    device T* O [[buffer(3)]],
    const constant PrefillAttnParams* params [[buffer(4)]],
    const constant PrefillAttnMaskParams* mask_params [[buffer(5)]],
    const device MaskType* mask [[buffer(6)]],
    uint simd_lane_id [[thread_index_in_simdgroup]],
    uint simd_group_id [[simdgroup_index_in_threadgroup]],
    uint3 tid [[threadgroup_position_in_grid]],
    uint3 tpg [[threadgroups_per_grid]]) {
  constexpr short kU = 16;
  constexpr short TD = BD / kU;
  constexpr short TK = BK / kU; // 2 for BK=32
  constexpr bool is_bool_mask = HAS_MASK && is_same_v<MaskType, bool>;

  static_assert(BQ == WM * kU, "Each simdgroup owns 16 Q rows.");
  static_assert(TK == 2, "BK must be 32 (2x16) for paired 16x32x16 NAX MMA.");
  static_assert(TD % 2 == 0, "BD must be a multiple of 32.");

  const int batch_idx = int(tid.z);
  const int head_idx = int(tid.y);
  const int block_idx =
      DO_CAUSAL ? (int(tpg.x) - 1 - int(tid.x)) : int(tid.x);

  const int q_seq_len = params->qL;
  const int k_seq_len = params->kL;
  const int sg_row_start = block_idx * BQ + int(simd_group_id) * int(kU);
  if (sg_row_start >= q_seq_len) {
    return;
  }

  const int sg_valid_q = min(int(kU), q_seq_len - sg_row_start);
  const bool q_full = (sg_valid_q == int(kU));
  const int kv_head_idx = head_idx / params->gqa_factor;

  const int64_t q_off = int64_t(batch_idx) * params->Q_strides[0] +
      int64_t(head_idx) * params->Q_strides[1] +
      int64_t(sg_row_start) * params->Q_strides[2];
  const int64_t k_off = int64_t(batch_idx) * params->K_strides[0] +
      int64_t(kv_head_idx) * params->K_strides[1];
  const int64_t v_off = int64_t(batch_idx) * params->V_strides[0] +
      int64_t(kv_head_idx) * params->V_strides[1];
  const int64_t o_off = int64_t(batch_idx) * params->O_strides[0] +
      int64_t(head_idx) * params->O_strides[1] +
      int64_t(sg_row_start) * params->O_strides[2];

  Q += q_off;
  K += k_off;
  V += v_off;
  O += o_off;

  if constexpr (HAS_MASK) {
    mask += int64_t(batch_idx) * mask_params->M_strides[0] +
        int64_t(head_idx) * mask_params->M_strides[1];
  }

  const int q_ld = int(params->Q_strides[2]);
  const int k_ld = int(params->K_strides[2]);
  const int v_ld = int(params->V_strides[2]);
  const int o_ld = int(params->O_strides[2]);

  const bool q_aligned4 = ((q_off & 3) == 0) && ((q_ld & 3) == 0);
  const bool k_aligned4 = ((k_off & 3) == 0) && ((k_ld & 3) == 0);
  const bool v_aligned4 = ((v_off & 3) == 0) && ((v_ld & 3) == 0);
  const bool o_aligned4 = ((o_off & 3) == 0) && ((o_ld & 3) == 0);

  const short2 sc = prefill_detail::mpp_frag16_coord(ushort(simd_lane_id));
  const short sn = sc.x; // 0, 4, 8, 12
  const short sm = sc.y; // 0..7 (lane owns rows sm and sm+8)

  const bool use_softcap = (params->softcapping > 0.0f);
  constexpr float kLog2E = 1.44269504088896340736f;
  const float score_scale = use_softcap
      ? (params->scale / params->softcapping)
      : (params->scale * kLog2E);
  const float cap_log2 = params->softcapping * kLog2E;

  // Register-resident FP32 O accumulator (TD 16x16 fragments).
  thread metal::vec<float, 8> O_frags[TD];
  PREFILL_PRAGMA_UNROLL
  for (short d = 0; d < TD; ++d) {
    O_frags[d] = metal::vec<float, 8>(0.0f);
  }

  float max_score[2] = {-INFINITY, -INFINITY};
  float sum_score[2] = {0.0f, 0.0f};

  // Independent per-simdgroup causal K-block upper bound (zero TG barriers!).
  int kb_lim = p10::metal::ceil_div(k_seq_len, BK);
  if constexpr (DO_CAUSAL) {
    const int sg_row_end = sg_row_start + sg_valid_q;
    kb_lim = min(kb_lim, p10::metal::ceil_div(sg_row_end, BK));
  }

  for (int kb = 0; kb < kb_lim; ++kb) {
    const int k_start = kb * BK;
    const int k_valid = min(k_seq_len - k_start, BK);
    const bool k_full = (k_valid == BK);

    // 1. S = Q @ K^T (16x32 in two FP32 16x16 fragments)
    thread metal::vec<float, 8> S0(0.0f);
    thread metal::vec<float, 8> S1(0.0f);

    #pragma clang loop unroll_count(4)
    for (short id = 0; id < TD; ++id) {
      thread metal::vec<T, 8> q_f;
      thread metal::vec<T, 8> k0_f;
      thread metal::vec<T, 8> k1_f;
      const int d_off = int(id) * int(kU);
      if (q_full) {
        prefill_detail::load_frag16<T>(q_f, Q + d_off, q_ld, sc, q_aligned4);
      } else {
        prefill_detail::load_frag16_rows<T>(
            q_f, Q + d_off, q_ld, sc, sg_valid_q, q_aligned4);
      }
      if (k_full) {
        prefill_detail::load_frag16<T>(k0_f, K + d_off, k_ld, sc, k_aligned4);
        prefill_detail::load_frag16<T>(
            k1_f, K + int64_t(kU) * int64_t(k_ld) + d_off, k_ld, sc, k_aligned4);
      } else {
        prefill_detail::load_frag16_rows<T>(
            k0_f, K + d_off, k_ld, sc, k_valid, k_aligned4);
        prefill_detail::load_frag16_rows<T>(
            k1_f, K + int64_t(kU) * int64_t(k_ld) + d_off, k_ld, sc,
            k_valid - int(kU), k_aligned4);
      }
      prefill_detail::mpp_mma_16x32x16<T, true>(S0, S1, q_f, k0_f, k1_f);
    }

    // 2. Scale + optional softcap
    S0 *= score_scale;
    S1 *= score_scale;
    if (use_softcap) {
      PREFILL_PRAGMA_UNROLL
      for (short i = 0; i < 8; ++i) {
        S0[i] = metal::tanh(metal::clamp(S0[i], -10.0f, 10.0f)) * cap_log2;
        S1[i] = metal::tanh(metal::clamp(S1[i], -10.0f, 10.0f)) * cap_log2;
      }
    }

    // 3. Partial K-block mask
    if (!k_full) {
      PREFILL_PRAGMA_UNROLL
      for (short r = 0; r < 2; ++r) {
        PREFILL_PRAGMA_UNROLL
        for (short j = 0; j < 4; ++j) {
          if (int(sn) + int(j) >= k_valid) {
            S0[r * 4 + j] = -INFINITY;
          }
          if (int(kU) + int(sn) + int(j) >= k_valid) {
            S1[r * 4 + j] = -INFINITY;
          }
        }
      }
    }

    // 4. Causal mask (skipped completely on all interior K blocks)
    if constexpr (DO_CAUSAL) {
      if (k_start + BK - 1 > sg_row_start) {
        PREFILL_PRAGMA_UNROLL
        for (short r = 0; r < 2; ++r) {
          const int row_pos = sg_row_start + int(sm) + int(r) * 8;
          PREFILL_PRAGMA_UNROLL
          for (short j = 0; j < 4; ++j) {
            const int c0 = k_start + int(sn) + int(j);
            if (row_pos < c0) {
              S0[r * 4 + j] = -INFINITY;
            }
            if (row_pos < c0 + int(kU)) {
              S1[r * 4 + j] = -INFINITY;
            }
          }
        }
      }
    }

    // 5. Optional explicit bool/additive mask
    if constexpr (HAS_MASK) {
      const int64_t col_stride = mask_params->M_strides[3];
      PREFILL_PRAGMA_UNROLL
      for (short r = 0; r < 2; ++r) {
        const int row_pos = sg_row_start + int(sm) + int(r) * 8;
        if (row_pos < q_seq_len) {
          const int64_t row_off = int64_t(row_pos) * mask_params->M_strides[2];
          PREFILL_PRAGMA_UNROLL
          for (short j = 0; j < 4; ++j) {
            const int c0 = k_start + int(sn) + int(j);
            const int c1 = c0 + int(kU);
            if (c0 < k_seq_len) {
              const int64_t m_idx0 = row_off + int64_t(c0) * col_stride;
              if constexpr (is_bool_mask) {
                if (!prefill_detail::mask_is_true(mask[m_idx0])) {
                  S0[r * 4 + j] = -INFINITY;
                }
              } else {
                S0[r * 4 + j] += prefill_detail::mask_to_float(mask[m_idx0]) * kLog2E;
              }
            }
            if (c1 < k_seq_len) {
              const int64_t m_idx1 = row_off + int64_t(c1) * col_stride;
              if constexpr (is_bool_mask) {
                if (!prefill_detail::mask_is_true(mask[m_idx1])) {
                  S1[r * 4 + j] = -INFINITY;
                }
              } else {
                S1[r * 4 + j] += prefill_detail::mask_to_float(mask[m_idx1]) * kLog2E;
              }
            }
          }
        }
      }
    }

    // 6. Online softmax with lazy O-rescaling (m > M + 8.0)
    thread metal::vec<T, 8> P0;
    thread metal::vec<T, 8> P1;

    PREFILL_PRAGMA_UNROLL
    for (short r = 0; r < 2; ++r) {
      const short base = r * 4;
      float m0 = p10::metal::max(
          p10::metal::max(S0[base + 0], S0[base + 1]),
          p10::metal::max(S0[base + 2], S0[base + 3]));
      float m1 = p10::metal::max(
          p10::metal::max(S1[base + 0], S1[base + 1]),
          p10::metal::max(S1[base + 2], S1[base + 3]));
      float blk_max = p10::metal::max(m0, m1);
      blk_max = p10::metal::max(blk_max, simd_shuffle_xor(blk_max, ushort(1)));
      blk_max = p10::metal::max(blk_max, simd_shuffle_xor(blk_max, ushort(8)));

      const float new_max = p10::metal::max(max_score[r], blk_max);
      if (new_max != new_max) {
        max_score[r] = NAN;
        sum_score[r] = NAN;
      } else if (new_max > max_score[r] + 8.0f) {
        const float factor = (max_score[r] == -INFINITY)
            ? 0.0f
            : fast::exp2(max_score[r] - new_max);
        max_score[r] = new_max;
        sum_score[r] *= factor;
        PREFILL_PRAGMA_UNROLL
        for (short id = 0; id < TD; ++id) {
          O_frags[id][base + 0] *= factor;
          O_frags[id][base + 1] *= factor;
          O_frags[id][base + 2] *= factor;
          O_frags[id][base + 3] *= factor;
        }
      }

      const float m_ref = max_score[r];
      float row_sum = 0.0f;
      if (m_ref != -INFINITY) {
        PREFILL_PRAGMA_UNROLL
        for (short j = 0; j < 4; ++j) {
          const float p0v = fast::exp2(S0[base + j] - m_ref);
          const float p1v = fast::exp2(S1[base + j] - m_ref);
          row_sum += p0v + p1v;
          P0[base + j] = static_cast<T>(p0v);
          P1[base + j] = static_cast<T>(p1v);
        }
      } else {
        PREFILL_PRAGMA_UNROLL
        for (short j = 0; j < 4; ++j) {
          P0[base + j] = T(0);
          P1[base + j] = T(0);
        }
      }
      row_sum += simd_shuffle_xor(row_sum, ushort(1));
      row_sum += simd_shuffle_xor(row_sum, ushort(8));
      sum_score[r] += row_sum;
    }

    // 7. O += P @ V (paired 16x32x16 native 16-bit Neural Accelerator MMA)
    PREFILL_PRAGMA_UNROLL
    for (short id = 0; id < TD; id += 2) {
      const int d_off0 = int(id) * int(kU);
      const int d_off1 = d_off0 + int(kU);
      thread metal::vec<T, 8> v00, v01, v10, v11;
      if (k_full) {
        prefill_detail::load_frag16<T>(v00, V + d_off0, v_ld, sc, v_aligned4);
        prefill_detail::load_frag16<T>(v01, V + d_off1, v_ld, sc, v_aligned4);
        prefill_detail::load_frag16<T>(
            v10, V + int64_t(kU) * int64_t(v_ld) + d_off0, v_ld, sc, v_aligned4);
        prefill_detail::load_frag16<T>(
            v11, V + int64_t(kU) * int64_t(v_ld) + d_off1, v_ld, sc, v_aligned4);
      } else {
        prefill_detail::load_frag16_rows<T>(
            v00, V + d_off0, v_ld, sc, k_valid, v_aligned4);
        prefill_detail::load_frag16_rows<T>(
            v01, V + d_off1, v_ld, sc, k_valid, v_aligned4);
        prefill_detail::load_frag16_rows<T>(
            v10, V + int64_t(kU) * int64_t(v_ld) + d_off0, v_ld, sc,
            k_valid - int(kU), v_aligned4);
        prefill_detail::load_frag16_rows<T>(
            v11, V + int64_t(kU) * int64_t(v_ld) + d_off1, v_ld, sc,
            k_valid - int(kU), v_aligned4);
      }
      prefill_detail::mpp_mma_16x32x16<T, false>(
          O_frags[id], O_frags[id + 1], P0, v00, v01);
      prefill_detail::mpp_mma_16x32x16<T, false>(
          O_frags[id], O_frags[id + 1], P1, v10, v11);
    }

    K += int64_t(BK) * int64_t(k_ld);
    V += int64_t(BK) * int64_t(v_ld);
  }

  // 8. Normalize and store output with vectorized 64-bit stores.
  const float inv0 = (max_score[0] == -INFINITY || sum_score[0] == 0.0f)
      ? 0.0f
      : (1.0f / sum_score[0]);
  const float inv1 = (max_score[1] == -INFINITY || sum_score[1] == 0.0f)
      ? 0.0f
      : (1.0f / sum_score[1]);

  PREFILL_PRAGMA_UNROLL
  for (short id = 0; id < TD; ++id) {
    prefill_detail::store_frag16_f32<T>(
        O_frags[id],
        O + int(id) * int(kU),
        o_ld,
        sc,
        inv0,
        inv1,
        sg_valid_q,
        q_full,
        o_aligned4);
  }
}
#endif // TP_PREFILL_HAS_MPP

// ---------------------------------------------------------------------------
// Explicit template instantiations (zero duplicates)
// ---------------------------------------------------------------------------

#define instantiate_kernel(name, func, ...) \
  template [[host_name(                     \
      name)]] [[kernel]] decltype(func<__VA_ARGS__>) func<__VA_ARGS__>;

#define instantiate_attn(                                                 \
    tname, dtype, bq, bk, bd, wm, wn, hm, dc, mname, mtype)               \
  instantiate_kernel(                                                     \
      "prefill_attention_" #tname "_bq" #bq "_bk" #bk "_bd" #bd "_wm" #wm \
      "_wn" #wn "_hm" #hm "_dc" #dc "_mask" #mname,                       \
      prefill_attention,                                                  \
      dtype,                                                              \
      bq,                                                                 \
      bk,                                                                 \
      bd,                                                                 \
      wm,                                                                 \
      wn,                                                                 \
      hm,                                                                 \
      dc,                                                                 \
      mtype)

#define instantiate_attn_shapes_f16(iname, itype, hm, dc, mname, mtype) \
  instantiate_attn(iname, itype, 16, 8, 256, 2, 1, hm, dc, mname, mtype) \
  instantiate_attn(iname, itype, 64, 32, 128, 8, 1, hm, dc, mname, mtype) \
  instantiate_attn(iname, itype, 32, 32, 96, 4, 1, hm, dc, mname, mtype) \
  instantiate_attn(iname, itype, 32, 32, 80, 4, 1, hm, dc, mname, mtype) \
  instantiate_attn(iname, itype, 32, 32, 72, 4, 1, hm, dc, mname, mtype) \
  instantiate_attn(iname, itype, 64, 32, 64, 8, 1, hm, dc, mname, mtype) \
  instantiate_attn(iname, itype, 32, 32, 32, 4, 1, hm, dc, mname, mtype)

#define instantiate_attn_shapes_f32(iname, itype, hm, dc, mname, mtype) \
  instantiate_attn(iname, itype, 16, 8, 256, 2, 1, hm, dc, mname, mtype) \
  instantiate_attn(iname, itype, 32, 16, 128, 4, 1, hm, dc, mname, mtype) \
  instantiate_attn(iname, itype, 32, 32, 96, 4, 1, hm, dc, mname, mtype) \
  instantiate_attn(iname, itype, 32, 32, 80, 4, 1, hm, dc, mname, mtype) \
  instantiate_attn(iname, itype, 32, 32, 72, 4, 1, hm, dc, mname, mtype) \
  instantiate_attn(iname, itype, 32, 32, 64, 4, 1, hm, dc, mname, mtype) \
  instantiate_attn(iname, itype, 32, 32, 32, 4, 1, hm, dc, mname, mtype)

#define instantiate_attn_f16_mask_helper(iname, itype)                        \
  instantiate_attn_shapes_f16(iname, itype, 0, 0, iname, itype)               \
  instantiate_attn_shapes_f16(iname, itype, 0, 1, iname, itype)               \
  instantiate_attn_shapes_f16(iname, itype, 1, 0, iname, itype)               \
  instantiate_attn_shapes_f16(iname, itype, 1, 1, iname, itype)               \
  instantiate_attn_shapes_f16(iname, itype, 1, 0, bool_, bool)                \
  instantiate_attn_shapes_f16(iname, itype, 1, 1, bool_, bool)

#define instantiate_attn_f32_mask_helper(iname, itype)                        \
  instantiate_attn_shapes_f32(iname, itype, 0, 0, iname, itype)               \
  instantiate_attn_shapes_f32(iname, itype, 0, 1, iname, itype)               \
  instantiate_attn_shapes_f32(iname, itype, 1, 0, iname, itype)               \
  instantiate_attn_shapes_f32(iname, itype, 1, 1, iname, itype)               \
  instantiate_attn_shapes_f32(iname, itype, 1, 0, bool_, bool)                \
  instantiate_attn_shapes_f32(iname, itype, 1, 1, bool_, bool)

instantiate_attn_f16_mask_helper(float16, half)
instantiate_attn_f16_mask_helper(bfloat16, bfloat)
instantiate_attn_f32_mask_helper(float32, float)

#if TP_PREFILL_HAS_MPP
#define instantiate_attn_nax(tname, dtype, bd, hm, dc, mname, mtype)      \
  instantiate_kernel(                                                     \
      "prefill_attention_nax_" #tname "_bd" #bd "_hm" #hm "_dc" #dc       \
      "_mask" #mname,                                                     \
      prefill_attention_nax,                                              \
      dtype,                                                              \
      64,                                                                 \
      32,                                                                 \
      bd,                                                                 \
      4,                                                                  \
      hm,                                                                 \
      dc,                                                                 \
      mtype)

#define instantiate_attn_nax_dims(iname, itype, hm, dc, mname, mtype) \
  instantiate_attn_nax(iname, itype, 128, hm, dc, mname, mtype)       \
  instantiate_attn_nax(iname, itype, 96, hm, dc, mname, mtype)        \
  instantiate_attn_nax(iname, itype, 64, hm, dc, mname, mtype)        \
  instantiate_attn_nax(iname, itype, 32, hm, dc, mname, mtype)

#define instantiate_attn_nax_dtype(iname, itype)                    \
  instantiate_attn_nax_dims(iname, itype, 0, 0, iname, itype)       \
  instantiate_attn_nax_dims(iname, itype, 0, 1, iname, itype)       \
  instantiate_attn_nax_dims(iname, itype, 1, 0, iname, itype)       \
  instantiate_attn_nax_dims(iname, itype, 1, 1, iname, itype)       \
  instantiate_attn_nax_dims(iname, itype, 1, 0, bool_, bool)        \
  instantiate_attn_nax_dims(iname, itype, 1, 1, bool_, bool)

instantiate_attn_nax_dtype(float16, half)
instantiate_attn_nax_dtype(bfloat16, bfloat)
#endif // TP_PREFILL_HAS_MPP
