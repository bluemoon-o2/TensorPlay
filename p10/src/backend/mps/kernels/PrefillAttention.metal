// Flash-attention prefill & Metal 4.0 Neural Accelerator SDPA forward/backward
// shaders. Uses simdgroup-matrix MMA on Metal 3.2+ and zero-smem zero-barrier
// cooperative-tensor MMA on Metal 4.0+ (FP32, FP16, and BF16).

#include "utils.h"
#include <metal_simdgroup>
#include <metal_stdlib>

using namespace metal;
using namespace p10::metal;
#include "PrefillAttention.h"

#if TP_PREFILL_HAS_MPP

// ---------------------------------------------------------------------------
// Metal 4.0 Zero-Smem Zero-Barrier Neural Accelerator SDPA Kernels
// (FP32 / FP16 / BF16, head_dim in {32, 64, 96, 128}):
//   1. prefill_nax_v2: hoisted full-K/unmasked interior loop + branchless
//      lazy online softmax + register-resident Q for small head dims.
//   2. flash_fwd_lse_nax: forward returning (O, LSE) or fused (LSE, D_vec)
//      with zero O allocation/traffic for backward.
//   3. flash_bwd_dq_nax: zero-smem zero-barrier dQ with fused softcap/window.
//   4. flash_bwd_dkv_nax: zero-smem zero-barrier zero-atomic GQA-fused dK/dV.
// ---------------------------------------------------------------------------

struct FlashNaxParams {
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
  uint causal_top_left;
  uint pad0;
  ulong q_strides[3];
  ulong k_strides[3];
  ulong v_strides[3];
  ulong o_strides[3];
  ulong do_strides[3];
  ulong dq_strides[3];
  ulong dk_strides[3];
  ulong dv_strides[3];
  ulong lse_strides[3];
};

namespace nax_sdpa_detail {

// IEEE-754 bit-exact checks immune to Metal fast-math optimizations.
METAL_FUNC bool f32_is_nan(float x) {
  const uint b = as_type<uint>(x);
  return ((b & 0x7f800000u) == 0x7f800000u) && ((b & 0x007fffffu) != 0u);
}

METAL_FUNC bool f32_is_neg_inf(float x) {
  return as_type<uint>(x) == 0xff800000u;
}

// 16x32x16 execution_simdgroup cooperative MMA on Metal 4 Neural Accelerators
// supporting mixed left/right operand types (e.g. float P x bfloat V -> float O)
// and TF32 float32 when explicitly enabled via matmul precision.
template <typename AType, typename BType, bool TRANS_B>
METAL_FUNC void mma_16x32x16_mixed(
    thread metal::vec<float, 8>& Cn0,
    thread metal::vec<float, 8>& Cn1,
    const thread metal::vec<AType, 8>& A,
    const thread metal::vec<BType, 8>& Bn0,
    const thread metal::vec<BType, 8>& Bn1) {
  constexpr auto desc = mpp::tensor_ops::matmul2d_descriptor(
      16,
      32,
      16,
      false,
      TRANS_B,
      true,
      mpp::tensor_ops::matmul2d_descriptor::mode::multiply_accumulate);
  mpp::tensor_ops::matmul2d<desc, metal::execution_simdgroup> op;

  auto ct_a = op.template get_left_input_cooperative_tensor<AType, BType, float>();
  auto ct_b = op.template get_right_input_cooperative_tensor<AType, BType, float>();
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

template <typename T, bool TRANS_B>
METAL_FUNC void mma_16x32x16(
    thread metal::vec<float, 8>& Cn0,
    thread metal::vec<float, 8>& Cn1,
    const thread metal::vec<T, 8>& A,
    const thread metal::vec<T, 8>& Bn0,
    const thread metal::vec<T, 8>& Bn1) {
  mma_16x32x16_mixed<T, T, TRANS_B>(Cn0, Cn1, A, Bn0, Bn1);
}

// Pre-offset 32-bit-stride 64/128-bit fragment loader (zero alignment branch,
// zero 64-bit address multiply in inner loops).
template <typename T>
METAL_FUNC void load_frag16_fast(
    thread metal::vec<T, 8>& dst,
    const device T* src_lane,
    int ld8) {
  using V4 = p10::metal::vec4type_t<T>;
  const V4 v0 = *reinterpret_cast<const device V4*>(src_lane);
  const V4 v1 = *reinterpret_cast<const device V4*>(src_lane + ld8);
  dst[0] = v0[0];
  dst[1] = v0[1];
  dst[2] = v0[2];
  dst[3] = v0[3];
  dst[4] = v1[0];
  dst[5] = v1[1];
  dst[6] = v1[2];
  dst[7] = v1[3];
}

template <typename T>
METAL_FUNC void load_frag16_fast_rows(
    thread metal::vec<T, 8>& dst,
    const device T* src_lane,
    int ld8,
    int rem_rows) {
  using V4 = p10::metal::vec4type_t<T>;
  if (0 < rem_rows) {
    const V4 v0 = *reinterpret_cast<const device V4*>(src_lane);
    dst[0] = v0[0];
    dst[1] = v0[1];
    dst[2] = v0[2];
    dst[3] = v0[3];
  } else {
    dst[0] = T(0);
    dst[1] = T(0);
    dst[2] = T(0);
    dst[3] = T(0);
  }
  if (8 < rem_rows) {
    const V4 v1 = *reinterpret_cast<const device V4*>(src_lane + ld8);
    dst[4] = v1[0];
    dst[5] = v1[1];
    dst[6] = v1[2];
    dst[7] = v1[3];
  } else {
    dst[4] = T(0);
    dst[5] = T(0);
    dst[6] = T(0);
    dst[7] = T(0);
  }
}

template <typename T>
METAL_FUNC void store_frag16_fast_f32(
    const thread metal::vec<float, 8>& src,
    device T* dst_lane,
    int ld8,
    float s0,
    float s1,
    int rem_rows,
    bool full_tile) {
  using V4 = p10::metal::vec4type_t<T>;
  if (full_tile || 0 < rem_rows) {
    *reinterpret_cast<device V4*>(dst_lane) = V4(
        static_cast<T>(src[0] * s0),
        static_cast<T>(src[1] * s0),
        static_cast<T>(src[2] * s0),
        static_cast<T>(src[3] * s0));
  }
  if (full_tile || 8 < rem_rows) {
    *reinterpret_cast<device V4*>(dst_lane + ld8) = V4(
        static_cast<T>(src[4] * s1),
        static_cast<T>(src[5] * s1),
        static_cast<T>(src[6] * s1),
        static_cast<T>(src[7] * s1));
  }
}

template <typename T, short TD, bool Q_IN_REGS, bool Q_ALIGNED, bool K_FULL>
METAL_FUNC void compute_qk_step_fast(
    thread metal::vec<float, 8>& S0,
    thread metal::vec<float, 8>& S1,
    const thread metal::vec<T, 8>* Q_reg,
    const device T* Q_lane,
    int q_ld8,
    int q_rem,
    bool is_last_q,
    const device T* K_lane,
    int k_ld8,
    int k_ld16,
    int k_rem) {
  constexpr short kU = 16;
  if constexpr (sizeof(T) == 4 && TD >= 4) {
    #pragma clang loop unroll_count(2)
    for (short id = 0; id < TD; ++id) {
      if constexpr (TD >= 6) {
        if ((id & 1) == 0 && id > 0) {
          simdgroup_barrier(mem_flags::mem_none);
        }
      }
      const int d_off = int(id) * int(kU);
      thread metal::vec<T, 8> q_f;
      if constexpr (Q_IN_REGS) {
        q_f = Q_reg[id];
      } else if constexpr (Q_ALIGNED) {
        load_frag16_fast<T>(q_f, Q_lane + d_off, q_ld8);
      } else if (!is_last_q) {
        load_frag16_fast<T>(q_f, Q_lane + d_off, q_ld8);
      } else {
        load_frag16_fast_rows<T>(q_f, Q_lane + d_off, q_ld8, q_rem);
      }
      thread metal::vec<T, 8> k0_f;
      thread metal::vec<T, 8> k1_f;
      if constexpr (K_FULL) {
        load_frag16_fast<T>(k0_f, K_lane + d_off, k_ld8);
        load_frag16_fast<T>(k1_f, K_lane + k_ld16 + d_off, k_ld8);
      } else {
        load_frag16_fast_rows<T>(k0_f, K_lane + d_off, k_ld8, k_rem);
        load_frag16_fast_rows<T>(
            k1_f, K_lane + k_ld16 + d_off, k_ld8, k_rem - int(kU));
      }
      mma_16x32x16<T, true>(S0, S1, q_f, k0_f, k1_f);
    }
  } else {
    #pragma clang loop unroll_count(4)
    for (short id = 0; id < TD; ++id) {
      const int d_off = int(id) * int(kU);
      thread metal::vec<T, 8> q_f;
      if constexpr (Q_IN_REGS) {
        q_f = Q_reg[id];
      } else if constexpr (Q_ALIGNED) {
        load_frag16_fast<T>(q_f, Q_lane + d_off, q_ld8);
      } else if (!is_last_q) {
        load_frag16_fast<T>(q_f, Q_lane + d_off, q_ld8);
      } else {
        load_frag16_fast_rows<T>(q_f, Q_lane + d_off, q_ld8, q_rem);
      }
      thread metal::vec<T, 8> k0_f;
      thread metal::vec<T, 8> k1_f;
      if constexpr (K_FULL) {
        load_frag16_fast<T>(k0_f, K_lane + d_off, k_ld8);
        load_frag16_fast<T>(k1_f, K_lane + k_ld16 + d_off, k_ld8);
      } else {
        load_frag16_fast_rows<T>(k0_f, K_lane + d_off, k_ld8, k_rem);
        load_frag16_fast_rows<T>(
            k1_f, K_lane + k_ld16 + d_off, k_ld8, k_rem - int(kU));
      }
      mma_16x32x16<T, true>(S0, S1, q_f, k0_f, k1_f);
    }
  }
}

template <typename T, short TD, bool K_FULL, bool TG_SYNC>
METAL_FUNC void compute_pv_step_fast_f32p(
    thread metal::vec<float, 8>* O_frags,
    const thread metal::vec<float, 8>& P0,
    const thread metal::vec<float, 8>& P1,
    const device T* V_lane,
    int v_ld8,
    int v_ld16,
    int k_rem) {
  constexpr short kU = 16;
  PREFILL_PRAGMA_UNROLL
  for (short id = 0; id < TD; id += 2) {
    if constexpr (TD == 8) {
      if (id == 4) {
        if constexpr (TG_SYNC) {
          threadgroup_barrier(mem_flags::mem_none);
        } else {
          simdgroup_barrier(mem_flags::mem_none);
        }
      } else if constexpr (sizeof(T) == 4) {
        if (id > 0) {
          simdgroup_barrier(mem_flags::mem_none);
        }
      }
    } else if constexpr (sizeof(T) == 4 && TD >= 6) {
      if (id == 2) {
        if constexpr (TG_SYNC) {
          threadgroup_barrier(mem_flags::mem_none);
        } else {
          simdgroup_barrier(mem_flags::mem_none);
        }
      } else if (id > 2) {
        simdgroup_barrier(mem_flags::mem_none);
      }
    } else if constexpr (sizeof(T) == 4 && TD == 4) {
      if (id == 2) {
        simdgroup_barrier(mem_flags::mem_none);
      }
    }
    const int d_off0 = int(id) * int(kU);
    const int d_off1 = d_off0 + int(kU);
    {
      thread metal::vec<T, 8> v00, v01;
      if constexpr (K_FULL) {
        load_frag16_fast<T>(v00, V_lane + d_off0, v_ld8);
        load_frag16_fast<T>(v01, V_lane + d_off1, v_ld8);
      } else {
        load_frag16_fast_rows<T>(v00, V_lane + d_off0, v_ld8, k_rem);
        load_frag16_fast_rows<T>(v01, V_lane + d_off1, v_ld8, k_rem);
      }
      mma_16x32x16_mixed<float, T, false>(
          O_frags[id], O_frags[id + 1], P0, v00, v01);
    }
    if constexpr (sizeof(T) == 4 && TD >= 4) {
      simdgroup_barrier(mem_flags::mem_none);
    }
    {
      thread metal::vec<T, 8> v10, v11;
      if constexpr (K_FULL) {
        load_frag16_fast<T>(v10, V_lane + v_ld16 + d_off0, v_ld8);
        load_frag16_fast<T>(v11, V_lane + v_ld16 + d_off1, v_ld8);
      } else {
        load_frag16_fast_rows<T>(
            v10, V_lane + v_ld16 + d_off0, v_ld8, k_rem - int(kU));
        load_frag16_fast_rows<T>(
            v11, V_lane + v_ld16 + d_off1, v_ld8, k_rem - int(kU));
      }
      mma_16x32x16_mixed<float, T, false>(
          O_frags[id], O_frags[id + 1], P1, v10, v11);
    }
  }
}

// High-ILP 0-barrier Q@K and ik-outer P@V helpers for BD=64 WM=8 (FP32/BF16/FP16).
template <typename T, bool Q_ALIGNED, bool K_FULL>
METAL_FUNC void compute_qk_d64_fast(
    thread metal::vec<float, 8>& S0,
    thread metal::vec<float, 8>& S1,
    const device T* Q_lane,
    int q_ld8,
    int q_rem,
    bool sg_full_q,
    const device T* K_lane,
    int k_ld8,
    int k_ld16,
    int k_rem) {
  constexpr short kU = 16;
  #pragma clang loop unroll_count(4)
  for (short id = 0; id < 4; ++id) {
    const int d_off = int(id) * int(kU);
    thread metal::vec<T, 8> q_f;
    if constexpr (Q_ALIGNED) {
      load_frag16_fast<T>(q_f, Q_lane + d_off, q_ld8);
    } else if (sg_full_q) {
      load_frag16_fast<T>(q_f, Q_lane + d_off, q_ld8);
    } else {
      load_frag16_fast_rows<T>(q_f, Q_lane + d_off, q_ld8, q_rem);
    }
    thread metal::vec<T, 8> k0_f, k1_f;
    if constexpr (K_FULL) {
      load_frag16_fast<T>(k0_f, K_lane + d_off, k_ld8);
      load_frag16_fast<T>(k1_f, K_lane + k_ld16 + d_off, k_ld8);
    } else {
      load_frag16_fast_rows<T>(k0_f, K_lane + d_off, k_ld8, k_rem);
      load_frag16_fast_rows<T>(
          k1_f, K_lane + k_ld16 + d_off, k_ld8, k_rem - int(kU));
    }
    mma_16x32x16<T, true>(S0, S1, q_f, k0_f, k1_f);
  }
}

template <typename T, bool K_FULL>
METAL_FUNC void compute_pv_d64_ik_outer(
    thread metal::vec<float, 8>* O_frags,
    const thread metal::vec<float, 8>& P0,
    const thread metal::vec<float, 8>& P1,
    const device T* V_lane,
    int v_ld8,
    int v_ld16,
    int k_rem) {
  constexpr short kU = 16;
  PREFILL_PRAGMA_UNROLL
  for (short id = 0; id < 4; id += 2) {
    const int d_off0 = int(id) * int(kU);
    const int d_off1 = d_off0 + int(kU);
    thread metal::vec<T, 8> v00, v01;
    if constexpr (K_FULL) {
      load_frag16_fast<T>(v00, V_lane + d_off0, v_ld8);
      load_frag16_fast<T>(v01, V_lane + d_off1, v_ld8);
    } else {
      load_frag16_fast_rows<T>(v00, V_lane + d_off0, v_ld8, k_rem);
      load_frag16_fast_rows<T>(v01, V_lane + d_off1, v_ld8, k_rem);
    }
    mma_16x32x16_mixed<float, T, false>(
        O_frags[id], O_frags[id + 1], P0, v00, v01);
  }
  const device T* V1_lane = V_lane + v_ld16;
  const int k_rem1 = k_rem - int(kU);
  PREFILL_PRAGMA_UNROLL
  for (short id = 0; id < 4; id += 2) {
    const int d_off0 = int(id) * int(kU);
    const int d_off1 = d_off0 + int(kU);
    thread metal::vec<T, 8> v10, v11;
    if constexpr (K_FULL) {
      load_frag16_fast<T>(v10, V1_lane + d_off0, v_ld8);
      load_frag16_fast<T>(v11, V1_lane + d_off1, v_ld8);
    } else {
      load_frag16_fast_rows<T>(v10, V1_lane + d_off0, v_ld8, k_rem1);
      load_frag16_fast_rows<T>(v11, V1_lane + d_off1, v_ld8, k_rem1);
    }
    mma_16x32x16_mixed<float, T, false>(
        O_frags[id], O_frags[id + 1], P1, v10, v11);
  }
}

template <typename T, short TD, bool Q_IN_REGS, bool K_FULL>
METAL_FUNC void compute_qk_step(
    thread metal::vec<float, 8>& S0,
    thread metal::vec<float, 8>& S1,
    const thread metal::vec<T, 8>* Q_reg,
    const device T* Q,
    int q_ld,
    bool q_full,
    int sg_valid_q,
    bool q_al4,
    const device T* K,
    int k_ld,
    int k_valid,
    bool k_al4,
    short2 sc) {
  constexpr short kU = 16;
  const bool fast_ok =
      q_al4 && k_al4 && (q_ld <= (1 << 20)) && (k_ld <= (1 << 20));
  if (fast_ok) {
    const device T* Q_lane = Q + int64_t(sc.y) * int64_t(q_ld) + int(sc.x);
    const device T* K_lane = K + int64_t(sc.y) * int64_t(k_ld) + int(sc.x);
    const int q_ld8 = q_ld * 8;
    const int k_ld8 = k_ld * 8;
    const int k_ld16 = k_ld * 16;
    const int q_rem = sg_valid_q - int(sc.y);
    const int k_rem = k_valid - int(sc.y);
    if constexpr (sizeof(T) == 4 && TD >= 4) {
      #pragma clang loop unroll_count(1)
      for (short id = 0; id < TD; ++id) {
        simdgroup_barrier(mem_flags::mem_none);
        const int d_off = int(id) * int(kU);
        thread metal::vec<T, 8> q_f;
        if constexpr (Q_IN_REGS) {
          q_f = Q_reg[id];
        } else if (q_full) {
          load_frag16_fast<T>(q_f, Q_lane + d_off, q_ld8);
        } else {
          load_frag16_fast_rows<T>(q_f, Q_lane + d_off, q_ld8, q_rem);
        }
        thread metal::vec<T, 8> k0_f, k1_f;
        if constexpr (K_FULL) {
          load_frag16_fast<T>(k0_f, K_lane + d_off, k_ld8);
          load_frag16_fast<T>(k1_f, K_lane + k_ld16 + d_off, k_ld8);
        } else {
          load_frag16_fast_rows<T>(k0_f, K_lane + d_off, k_ld8, k_rem);
          load_frag16_fast_rows<T>(
              k1_f, K_lane + k_ld16 + d_off, k_ld8, k_rem - int(kU));
        }
        nax_sdpa_detail::mma_16x32x16<T, true>(S0, S1, q_f, k0_f, k1_f);
      }
    } else {
      #pragma clang loop unroll_count(4)
      for (short id = 0; id < TD; ++id) {
        const int d_off = int(id) * int(kU);
        thread metal::vec<T, 8> q_f;
        if constexpr (Q_IN_REGS) {
          q_f = Q_reg[id];
        } else if (q_full) {
          load_frag16_fast<T>(q_f, Q_lane + d_off, q_ld8);
        } else {
          load_frag16_fast_rows<T>(q_f, Q_lane + d_off, q_ld8, q_rem);
        }
        thread metal::vec<T, 8> k0_f, k1_f;
        if constexpr (K_FULL) {
          load_frag16_fast<T>(k0_f, K_lane + d_off, k_ld8);
          load_frag16_fast<T>(k1_f, K_lane + k_ld16 + d_off, k_ld8);
        } else {
          load_frag16_fast_rows<T>(k0_f, K_lane + d_off, k_ld8, k_rem);
          load_frag16_fast_rows<T>(
              k1_f, K_lane + k_ld16 + d_off, k_ld8, k_rem - int(kU));
        }
        nax_sdpa_detail::mma_16x32x16<T, true>(S0, S1, q_f, k0_f, k1_f);
      }
    }
    return;
  }

  const int64_t k_r1 = int64_t(kU) * int64_t(k_ld);
  #pragma clang loop unroll_count(2)
  for (short id = 0; id < TD; ++id) {
    if constexpr (sizeof(T) == 4 && TD >= 4) {
      simdgroup_barrier(mem_flags::mem_none);
    }
    const int d_off = int(id) * int(kU);
    thread metal::vec<T, 8> q_f;
    if constexpr (Q_IN_REGS) {
      q_f = Q_reg[id];
    } else if (q_full) {
      prefill_detail::load_frag16<T>(q_f, Q + d_off, q_ld, sc, q_al4);
    } else {
      prefill_detail::load_frag16_rows<T>(
          q_f, Q + d_off, q_ld, sc, sg_valid_q, q_al4);
    }
    thread metal::vec<T, 8> k0_f;
    thread metal::vec<T, 8> k1_f;
    if constexpr (K_FULL) {
      prefill_detail::load_frag16<T>(k0_f, K + d_off, k_ld, sc, k_al4);
      prefill_detail::load_frag16<T>(k1_f, K + k_r1 + d_off, k_ld, sc, k_al4);
    } else {
      prefill_detail::load_frag16_rows<T>(
          k0_f, K + d_off, k_ld, sc, k_valid, k_al4);
      prefill_detail::load_frag16_rows<T>(
          k1_f, K + k_r1 + d_off, k_ld, sc, k_valid - int(kU), k_al4);
    }
    nax_sdpa_detail::mma_16x32x16<T, true>(S0, S1, q_f, k0_f, k1_f);
  }
}

template <typename PType, typename T, short TD, bool K_FULL>
METAL_FUNC void compute_pv_step_p(
    thread metal::vec<float, 8>* O_frags,
    const thread metal::vec<PType, 8>& P0,
    const thread metal::vec<PType, 8>& P1,
    const device T* V,
    int v_ld,
    int k_valid,
    bool v_al4,
    short2 sc) {
  constexpr short kU = 16;
  const bool fast_ok = v_al4 && (v_ld <= (1 << 20));
  if (fast_ok) {
    const device T* V_lane = V + int64_t(sc.y) * int64_t(v_ld) + int(sc.x);
    const int v_ld8 = v_ld * 8;
    const int v_ld16 = v_ld * 16;
    const int k_rem = k_valid - int(sc.y);
    PREFILL_PRAGMA_UNROLL
    for (short id = 0; id < TD; id += 2) {
      if constexpr (sizeof(T) == 4 && TD >= 4) {
        if (id > 0) {
          simdgroup_barrier(mem_flags::mem_none);
        }
      } else if constexpr (TD == 8) {
        if (id == 4) {
          simdgroup_barrier(mem_flags::mem_none);
        }
      }
      const int d_off0 = int(id) * int(kU);
      const int d_off1 = d_off0 + int(kU);
      {
        thread metal::vec<T, 8> v00, v01;
        if constexpr (K_FULL) {
          load_frag16_fast<T>(v00, V_lane + d_off0, v_ld8);
          load_frag16_fast<T>(v01, V_lane + d_off1, v_ld8);
        } else {
          load_frag16_fast_rows<T>(v00, V_lane + d_off0, v_ld8, k_rem);
          load_frag16_fast_rows<T>(v01, V_lane + d_off1, v_ld8, k_rem);
        }
        nax_sdpa_detail::mma_16x32x16_mixed<PType, T, false>(
            O_frags[id], O_frags[id + 1], P0, v00, v01);
      }
      if constexpr (sizeof(T) == 4 && TD >= 4) {
        simdgroup_barrier(mem_flags::mem_none);
      }
      {
        thread metal::vec<T, 8> v10, v11;
        if constexpr (K_FULL) {
          load_frag16_fast<T>(v10, V_lane + v_ld16 + d_off0, v_ld8);
          load_frag16_fast<T>(v11, V_lane + v_ld16 + d_off1, v_ld8);
        } else {
          load_frag16_fast_rows<T>(
              v10, V_lane + v_ld16 + d_off0, v_ld8, k_rem - int(kU));
          load_frag16_fast_rows<T>(
              v11, V_lane + v_ld16 + d_off1, v_ld8, k_rem - int(kU));
        }
        nax_sdpa_detail::mma_16x32x16_mixed<PType, T, false>(
            O_frags[id], O_frags[id + 1], P1, v10, v11);
      }
    }
    return;
  }

  const int64_t v_r1 = int64_t(kU) * int64_t(v_ld);
  PREFILL_PRAGMA_UNROLL
  for (short id = 0; id < TD; id += 2) {
    if constexpr ((sizeof(T) == 4 && TD >= 4) || TD == 8) {
      if (id > 0) {
        simdgroup_barrier(mem_flags::mem_none);
      }
    }
    const int d_off0 = int(id) * int(kU);
    const int d_off1 = d_off0 + int(kU);
    {
      thread metal::vec<T, 8> v00, v01;
      if constexpr (K_FULL) {
        prefill_detail::load_frag16<T>(v00, V + d_off0, v_ld, sc, v_al4);
        prefill_detail::load_frag16<T>(v01, V + d_off1, v_ld, sc, v_al4);
      } else {
        prefill_detail::load_frag16_rows<T>(
            v00, V + d_off0, v_ld, sc, k_valid, v_al4);
        prefill_detail::load_frag16_rows<T>(
            v01, V + d_off1, v_ld, sc, k_valid, v_al4);
      }
      nax_sdpa_detail::mma_16x32x16_mixed<PType, T, false>(
          O_frags[id], O_frags[id + 1], P0, v00, v01);
    }
    if constexpr (sizeof(T) == 4 && TD >= 4) {
      simdgroup_barrier(mem_flags::mem_none);
    }
    {
      thread metal::vec<T, 8> v10, v11;
      if constexpr (K_FULL) {
        prefill_detail::load_frag16<T>(v10, V + v_r1 + d_off0, v_ld, sc, v_al4);
        prefill_detail::load_frag16<T>(v11, V + v_r1 + d_off1, v_ld, sc, v_al4);
      } else {
        prefill_detail::load_frag16_rows<T>(
            v10, V + v_r1 + d_off0, v_ld, sc, k_valid - int(kU), v_al4);
        prefill_detail::load_frag16_rows<T>(
            v11, V + v_r1 + d_off1, v_ld, sc, k_valid - int(kU), v_al4);
      }
      nax_sdpa_detail::mma_16x32x16_mixed<PType, T, false>(
          O_frags[id], O_frags[id + 1], P1, v10, v11);
    }
  }
}

template <typename T, short TD, bool K_FULL>
METAL_FUNC void compute_pv_step(
    thread metal::vec<float, 8>* O_frags,
    const thread metal::vec<T, 8>& P0,
    const thread metal::vec<T, 8>& P1,
    const device T* V,
    int v_ld,
    int k_valid,
    bool v_al4,
    short2 sc) {
  compute_pv_step_p<T, T, TD, K_FULL>(
      O_frags, P0, P1, V, v_ld, k_valid, v_al4, sc);
}

// Low-VGPR sequential 2-row in-place online softmax: overwrites S0/S1 directly
// with float P0/P1 without holding both rows' temporaries live simultaneously.
template <short TD>
METAL_FUNC void online_softmax_inplace(
    thread metal::vec<float, 8>& S0,
    thread metal::vec<float, 8>& S1,
    thread metal::vec<float, 8>* O_frags,
    thread float (&max_score)[2],
    thread float (&sum_score)[2]) {
  PREFILL_PRAGMA_UNROLL
  for (short r = 0; r < 2; ++r) {
    const short base = r * 4;
    float bmax = metal::max(
        metal::max(metal::max(S0[base + 0], S0[base + 1]),
                   metal::max(S0[base + 2], S0[base + 3])),
        metal::max(metal::max(S1[base + 0], S1[base + 1]),
                   metal::max(S1[base + 2], S1[base + 3])));
    bmax = metal::max(bmax, simd_shuffle_xor(bmax, ushort(1)));
    bmax = metal::max(bmax, simd_shuffle_xor(bmax, ushort(8)));

    const float nmax = metal::max(max_score[r], bmax);
    const float fac = metal::fast::exp2(max_score[r] - nmax);
    max_score[r] = nmax;

    float rsum = 0.0f;
    PREFILL_PRAGMA_UNROLL
    for (short j = 0; j < 4; ++j) {
      const float p0 = metal::fast::exp2(S0[base + j] - nmax);
      const float p1 = metal::fast::exp2(S1[base + j] - nmax);
      S0[base + j] = p0;
      S1[base + j] = p1;
      rsum += p0 + p1;
    }
    rsum += simd_shuffle_xor(rsum, ushort(1));
    rsum += simd_shuffle_xor(rsum, ushort(8));
    sum_score[r] = fma(sum_score[r], fac, rsum);

    PREFILL_PRAGMA_UNROLL
    for (short id = 0; id < TD; ++id) {
      O_frags[id][base + 0] *= fac;
      O_frags[id][base + 1] *= fac;
      O_frags[id][base + 2] *= fac;
      O_frags[id][base + 3] *= fac;
    }
  }
}

// FP32-exact lazy-rescale sequential 2-row in-place online softmax: skips
// O_frags rescaling & factor exp2 whenever bmax <= max_score + 16.0f.
template <short TD>
METAL_FUNC void online_softmax_inplace_lazy_f32(
    thread metal::vec<float, 8>& S0,
    thread metal::vec<float, 8>& S1,
    thread metal::vec<float, 8>* O_frags,
    thread float (&max_score)[2],
    thread float (&sum_score)[2],
    bool is_first_kb) {
  PREFILL_PRAGMA_UNROLL
  for (short r = 0; r < 2; ++r) {
    const short base = r * 4;
    float bmax = metal::max(
        metal::max(metal::max(S0[base + 0], S0[base + 1]),
                   metal::max(S0[base + 2], S0[base + 3])),
        metal::max(metal::max(S1[base + 0], S1[base + 1]),
                   metal::max(S1[base + 2], S1[base + 3])));
    bmax = metal::max(bmax, simd_shuffle_xor(bmax, ushort(1)));
    bmax = metal::max(bmax, simd_shuffle_xor(bmax, ushort(8)));

    if (is_first_kb) {
      max_score[r] = bmax;
    } else if (bmax > max_score[r] + 8.0f) {
      const float fac = metal::fast::exp2(max_score[r] - bmax);
      max_score[r] = bmax;
      sum_score[r] *= fac;
      PREFILL_PRAGMA_UNROLL
      for (short id = 0; id < TD; ++id) {
        O_frags[id][base + 0] *= fac;
        O_frags[id][base + 1] *= fac;
        O_frags[id][base + 2] *= fac;
        O_frags[id][base + 3] *= fac;
      }
    }

    const float mref = max_score[r];
    float rsum = 0.0f;
    PREFILL_PRAGMA_UNROLL
    for (short j = 0; j < 4; ++j) {
      const float p0 = metal::fast::exp2(S0[base + j] - mref);
      const float p1 = metal::fast::exp2(S1[base + j] - mref);
      S0[base + j] = p0;
      S1[base + j] = p1;
      rsum += p0 + p1;
    }
    rsum += simd_shuffle_xor(rsum, ushort(1));
    rsum += simd_shuffle_xor(rsum, ushort(8));
    sum_score[r] += rsum;
  }
}

template <typename T, short TD, bool INTERIOR>
METAL_FUNC void online_softmax_lazy(
    thread metal::vec<float, 8>& S0,
    thread metal::vec<float, 8>& S1,
    thread metal::vec<T, 8>& P0,
    thread metal::vec<T, 8>& P1,
    thread metal::vec<float, 8>* O_frags,
    thread float (&max_score)[2],
    thread float (&sum_score)[2]) {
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

    const float prev_max = max_score[r];
    if (f32_is_nan(blk_max) || f32_is_nan(prev_max)) {
      max_score[r] = NAN;
      sum_score[r] = NAN;
    } else if (f32_is_neg_inf(prev_max)) {
      if (!f32_is_neg_inf(blk_max)) {
        max_score[r] = blk_max;
      }
    } else if (blk_max > prev_max + 8.0f) {
      const float factor = metal::fast::exp2(prev_max - blk_max);
      max_score[r] = blk_max;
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
    if constexpr (INTERIOR) {
      PREFILL_PRAGMA_UNROLL
      for (short j = 0; j < 4; ++j) {
        const float p0v = metal::fast::exp2(S0[base + j] - m_ref);
        const float p1v = metal::fast::exp2(S1[base + j] - m_ref);
        row_sum += p0v + p1v;
        P0[base + j] = static_cast<T>(p0v);
        P1[base + j] = static_cast<T>(p1v);
      }
    } else if (!f32_is_neg_inf(m_ref)) {
      PREFILL_PRAGMA_UNROLL
      for (short j = 0; j < 4; ++j) {
        const float s0v = S0[base + j];
        const float s1v = S1[base + j];
        const float p0v = f32_is_neg_inf(s0v) ? 0.0f : metal::fast::exp2(s0v - m_ref);
        const float p1v = f32_is_neg_inf(s1v) ? 0.0f : metal::fast::exp2(s1v - m_ref);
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
}

template <typename T, short TD, bool Q_IN_REGS, bool K_FULL>
METAL_FUNC void compute_bwd_dq_qk_do_step(
    thread metal::vec<float, 8>& S0,
    thread metal::vec<float, 8>& S1,
    thread metal::vec<float, 8>& dP0,
    thread metal::vec<float, 8>& dP1,
    const thread metal::vec<T, 8>* Q_reg,
    const thread metal::vec<T, 8>* dO_reg,
    const device T* Q,
    int q_ld,
    const device T* dO,
    int do_ld,
    bool q_full,
    int sg_valid_q,
    bool q_al4,
    bool do_al4,
    const device T* Kb,
    int k_ld,
    const device T* Vb,
    int v_ld,
    int k_valid,
    bool k_al4,
    bool v_al4,
    short2 sc) {
  constexpr short kU = 16;
  const bool fast_ok = q_al4 && do_al4 && k_al4 && v_al4 &&
      (q_ld <= (1 << 20)) && (do_ld <= (1 << 20)) &&
      (k_ld <= (1 << 20)) && (v_ld <= (1 << 20));
  if (fast_ok) {
    const device T* Q_lane = Q + int64_t(sc.y) * int64_t(q_ld) + int(sc.x);
    const device T* dO_lane = dO + int64_t(sc.y) * int64_t(do_ld) + int(sc.x);
    const device T* K_lane = Kb + int64_t(sc.y) * int64_t(k_ld) + int(sc.x);
    const device T* V_lane = Vb + int64_t(sc.y) * int64_t(v_ld) + int(sc.x);
    const int q_ld8 = q_ld * 8;
    const int do_ld8 = do_ld * 8;
    const int k_ld8 = k_ld * 8;
    const int k_ld16 = k_ld * 16;
    const int v_ld8 = v_ld * 8;
    const int v_ld16 = v_ld * 16;
    const int q_rem = sg_valid_q - int(sc.y);
    const int k_rem = k_valid - int(sc.y);
    if constexpr (sizeof(T) == 4 && TD >= 4) {
      #pragma clang loop unroll_count(1)
      for (short id = 0; id < TD; ++id) {
        simdgroup_barrier(mem_flags::mem_none);
        const int d_off = int(id) * int(kU);
        thread metal::vec<T, 8> q_f, k0_f, k1_f;
        if constexpr (Q_IN_REGS) {
          q_f = Q_reg[id];
        } else if (q_full) {
          load_frag16_fast<T>(q_f, Q_lane + d_off, q_ld8);
        } else {
          load_frag16_fast_rows<T>(q_f, Q_lane + d_off, q_ld8, q_rem);
        }
        if constexpr (K_FULL) {
          load_frag16_fast<T>(k0_f, K_lane + d_off, k_ld8);
          load_frag16_fast<T>(k1_f, K_lane + k_ld16 + d_off, k_ld8);
        } else {
          load_frag16_fast_rows<T>(k0_f, K_lane + d_off, k_ld8, k_rem);
          load_frag16_fast_rows<T>(
              k1_f, K_lane + k_ld16 + d_off, k_ld8, k_rem - int(kU));
        }
        nax_sdpa_detail::mma_16x32x16<T, true>(S0, S1, q_f, k0_f, k1_f);
        simdgroup_barrier(mem_flags::mem_none);
        thread metal::vec<T, 8> do_f, v0_f, v1_f;
        if constexpr (Q_IN_REGS) {
          do_f = dO_reg[id];
        } else if (q_full) {
          load_frag16_fast<T>(do_f, dO_lane + d_off, do_ld8);
        } else {
          load_frag16_fast_rows<T>(do_f, dO_lane + d_off, do_ld8, q_rem);
        }
        if constexpr (K_FULL) {
          load_frag16_fast<T>(v0_f, V_lane + d_off, v_ld8);
          load_frag16_fast<T>(v1_f, V_lane + v_ld16 + d_off, v_ld8);
        } else {
          load_frag16_fast_rows<T>(v0_f, V_lane + d_off, v_ld8, k_rem);
          load_frag16_fast_rows<T>(
              v1_f, V_lane + v_ld16 + d_off, v_ld8, k_rem - int(kU));
        }
        nax_sdpa_detail::mma_16x32x16<T, true>(dP0, dP1, do_f, v0_f, v1_f);
      }
    } else {
      #pragma clang loop unroll_count(2)
      for (short id = 0; id < TD; ++id) {
        const int d_off = int(id) * int(kU);
        thread metal::vec<T, 8> q_f, do_f, k0_f, k1_f, v0_f, v1_f;
        if constexpr (Q_IN_REGS) {
          q_f = Q_reg[id];
          do_f = dO_reg[id];
        } else if (q_full) {
          load_frag16_fast<T>(q_f, Q_lane + d_off, q_ld8);
          load_frag16_fast<T>(do_f, dO_lane + d_off, do_ld8);
        } else {
          load_frag16_fast_rows<T>(q_f, Q_lane + d_off, q_ld8, q_rem);
          load_frag16_fast_rows<T>(do_f, dO_lane + d_off, do_ld8, q_rem);
        }
        if constexpr (K_FULL) {
          load_frag16_fast<T>(k0_f, K_lane + d_off, k_ld8);
          load_frag16_fast<T>(k1_f, K_lane + k_ld16 + d_off, k_ld8);
          load_frag16_fast<T>(v0_f, V_lane + d_off, v_ld8);
          load_frag16_fast<T>(v1_f, V_lane + v_ld16 + d_off, v_ld8);
        } else {
          load_frag16_fast_rows<T>(k0_f, K_lane + d_off, k_ld8, k_rem);
          load_frag16_fast_rows<T>(
              k1_f, K_lane + k_ld16 + d_off, k_ld8, k_rem - int(kU));
          load_frag16_fast_rows<T>(v0_f, V_lane + d_off, v_ld8, k_rem);
          load_frag16_fast_rows<T>(
              v1_f, V_lane + v_ld16 + d_off, v_ld8, k_rem - int(kU));
        }
        nax_sdpa_detail::mma_16x32x16<T, true>(S0, S1, q_f, k0_f, k1_f);
        nax_sdpa_detail::mma_16x32x16<T, true>(dP0, dP1, do_f, v0_f, v1_f);
      }
    }
    return;
  }

  const int64_t k_r1 = int64_t(kU) * int64_t(k_ld);
  const int64_t v_r1 = int64_t(kU) * int64_t(v_ld);
  #pragma clang loop unroll_count(2)
  for (short id = 0; id < TD; ++id) {
    if constexpr (sizeof(T) == 4 && TD >= 4) {
      simdgroup_barrier(mem_flags::mem_none);
    }
    const int d_off = int(id) * int(kU);
    thread metal::vec<T, 8> q_f, do_f, k0_f, k1_f, v0_f, v1_f;
    if constexpr (Q_IN_REGS) {
      q_f = Q_reg[id];
      do_f = dO_reg[id];
    } else if (q_full) {
      prefill_detail::load_frag16<T>(q_f, Q + d_off, q_ld, sc, q_al4);
      prefill_detail::load_frag16<T>(do_f, dO + d_off, do_ld, sc, do_al4);
    } else {
      prefill_detail::load_frag16_rows<T>(
          q_f, Q + d_off, q_ld, sc, sg_valid_q, q_al4);
      prefill_detail::load_frag16_rows<T>(
          do_f, dO + d_off, do_ld, sc, sg_valid_q, do_al4);
    }
    if constexpr (K_FULL) {
      prefill_detail::load_frag16<T>(k0_f, Kb + d_off, k_ld, sc, k_al4);
      prefill_detail::load_frag16<T>(k1_f, Kb + k_r1 + d_off, k_ld, sc, k_al4);
      prefill_detail::load_frag16<T>(v0_f, Vb + d_off, v_ld, sc, v_al4);
      prefill_detail::load_frag16<T>(v1_f, Vb + v_r1 + d_off, v_ld, sc, v_al4);
    } else {
      prefill_detail::load_frag16_rows<T>(
          k0_f, Kb + d_off, k_ld, sc, k_valid, k_al4);
      prefill_detail::load_frag16_rows<T>(
          k1_f, Kb + k_r1 + d_off, k_ld, sc, k_valid - int(kU), k_al4);
      prefill_detail::load_frag16_rows<T>(
          v0_f, Vb + d_off, v_ld, sc, k_valid, v_al4);
      prefill_detail::load_frag16_rows<T>(
          v1_f, Vb + v_r1 + d_off, v_ld, sc, k_valid - int(kU), v_al4);
    }
    nax_sdpa_detail::mma_16x32x16<T, true>(S0, S1, q_f, k0_f, k1_f);
    nax_sdpa_detail::mma_16x32x16<T, true>(dP0, dP1, do_f, v0_f, v1_f);
  }
}

template <typename T, short TD, bool KV_IN_REGS, bool Q_FULL>
METAL_FUNC void compute_bwd_dkv_st_dpt_step(
    thread metal::vec<float, 8>& ST0,
    thread metal::vec<float, 8>& ST1,
    thread metal::vec<float, 8>& dPT0,
    thread metal::vec<float, 8>& dPT1,
    const thread metal::vec<T, 8>* K_reg,
    const thread metal::vec<T, 8>* V_reg,
    const device T* K,
    int k_ld,
    const device T* V,
    int v_ld,
    bool k_full,
    int sg_valid_k,
    bool k_al4,
    bool v_al4,
    const device T* Qb,
    int q_ld,
    const device T* dOb,
    int do_ld,
    int q_valid,
    bool q_al4,
    bool do_al4,
    short2 sc) {
  constexpr short kU = 16;
  const bool fast_ok = k_al4 && v_al4 && q_al4 && do_al4 &&
      (k_ld <= (1 << 20)) && (v_ld <= (1 << 20)) &&
      (q_ld <= (1 << 20)) && (do_ld <= (1 << 20));
  if (fast_ok) {
    const device T* K_lane = K + int64_t(sc.y) * int64_t(k_ld) + int(sc.x);
    const device T* V_lane = V + int64_t(sc.y) * int64_t(v_ld) + int(sc.x);
    const device T* Q_lane = Qb + int64_t(sc.y) * int64_t(q_ld) + int(sc.x);
    const device T* dO_lane = dOb + int64_t(sc.y) * int64_t(do_ld) + int(sc.x);
    const int k_ld8 = k_ld * 8;
    const int v_ld8 = v_ld * 8;
    const int q_ld8 = q_ld * 8;
    const int q_ld16 = q_ld * 16;
    const int do_ld8 = do_ld * 8;
    const int do_ld16 = do_ld * 16;
    const int k_rem = sg_valid_k - int(sc.y);
    const int q_rem = q_valid - int(sc.y);
    if constexpr (sizeof(T) == 4 && TD >= 4) {
      #pragma clang loop unroll_count(1)
      for (short id = 0; id < TD; ++id) {
        simdgroup_barrier(mem_flags::mem_none);
        const int d_off = int(id) * int(kU);
        thread metal::vec<T, 8> k_f, q0_f, q1_f;
        if constexpr (KV_IN_REGS) {
          k_f = K_reg[id];
        } else if (k_full) {
          load_frag16_fast<T>(k_f, K_lane + d_off, k_ld8);
        } else {
          load_frag16_fast_rows<T>(k_f, K_lane + d_off, k_ld8, k_rem);
        }
        if constexpr (Q_FULL) {
          load_frag16_fast<T>(q0_f, Q_lane + d_off, q_ld8);
          load_frag16_fast<T>(q1_f, Q_lane + q_ld16 + d_off, q_ld8);
        } else {
          load_frag16_fast_rows<T>(q0_f, Q_lane + d_off, q_ld8, q_rem);
          load_frag16_fast_rows<T>(
              q1_f, Q_lane + q_ld16 + d_off, q_ld8, q_rem - int(kU));
        }
        nax_sdpa_detail::mma_16x32x16<T, true>(ST0, ST1, k_f, q0_f, q1_f);
        simdgroup_barrier(mem_flags::mem_none);
        thread metal::vec<T, 8> v_f, do0_f, do1_f;
        if constexpr (KV_IN_REGS) {
          v_f = V_reg[id];
        } else if (k_full) {
          load_frag16_fast<T>(v_f, V_lane + d_off, v_ld8);
        } else {
          load_frag16_fast_rows<T>(v_f, V_lane + d_off, v_ld8, k_rem);
        }
        if constexpr (Q_FULL) {
          load_frag16_fast<T>(do0_f, dO_lane + d_off, do_ld8);
          load_frag16_fast<T>(do1_f, dO_lane + do_ld16 + d_off, do_ld8);
        } else {
          load_frag16_fast_rows<T>(do0_f, dO_lane + d_off, do_ld8, q_rem);
          load_frag16_fast_rows<T>(
              do1_f, dO_lane + do_ld16 + d_off, do_ld8, q_rem - int(kU));
        }
        nax_sdpa_detail::mma_16x32x16<T, true>(dPT0, dPT1, v_f, do0_f, do1_f);
      }
    } else {
      #pragma clang loop unroll_count(2)
      for (short id = 0; id < TD; ++id) {
        const int d_off = int(id) * int(kU);
        thread metal::vec<T, 8> k_f, v_f, q0_f, q1_f, do0_f, do1_f;
        if constexpr (KV_IN_REGS) {
          k_f = K_reg[id];
          v_f = V_reg[id];
        } else if (k_full) {
          load_frag16_fast<T>(k_f, K_lane + d_off, k_ld8);
          load_frag16_fast<T>(v_f, V_lane + d_off, v_ld8);
        } else {
          load_frag16_fast_rows<T>(k_f, K_lane + d_off, k_ld8, k_rem);
          load_frag16_fast_rows<T>(v_f, V_lane + d_off, v_ld8, k_rem);
        }
        if constexpr (Q_FULL) {
          load_frag16_fast<T>(q0_f, Q_lane + d_off, q_ld8);
          load_frag16_fast<T>(q1_f, Q_lane + q_ld16 + d_off, q_ld8);
          load_frag16_fast<T>(do0_f, dO_lane + d_off, do_ld8);
          load_frag16_fast<T>(do1_f, dO_lane + do_ld16 + d_off, do_ld8);
        } else {
          load_frag16_fast_rows<T>(q0_f, Q_lane + d_off, q_ld8, q_rem);
          load_frag16_fast_rows<T>(
              q1_f, Q_lane + q_ld16 + d_off, q_ld8, q_rem - int(kU));
          load_frag16_fast_rows<T>(do0_f, dO_lane + d_off, do_ld8, q_rem);
          load_frag16_fast_rows<T>(
              do1_f, dO_lane + do_ld16 + d_off, do_ld8, q_rem - int(kU));
        }
        nax_sdpa_detail::mma_16x32x16<T, true>(ST0, ST1, k_f, q0_f, q1_f);
        nax_sdpa_detail::mma_16x32x16<T, true>(dPT0, dPT1, v_f, do0_f, do1_f);
      }
    }
    return;
  }

  const int64_t q_r1 = int64_t(kU) * int64_t(q_ld);
  const int64_t do_r1 = int64_t(kU) * int64_t(do_ld);
  #pragma clang loop unroll_count(2)
  for (short id = 0; id < TD; ++id) {
    if constexpr (sizeof(T) == 4 && TD >= 4) {
      simdgroup_barrier(mem_flags::mem_none);
    }
    const int d_off = int(id) * int(kU);
    thread metal::vec<T, 8> k_f, v_f, q0_f, q1_f, do0_f, do1_f;
    if constexpr (KV_IN_REGS) {
      k_f = K_reg[id];
      v_f = V_reg[id];
    } else if (k_full) {
      prefill_detail::load_frag16<T>(k_f, K + d_off, k_ld, sc, k_al4);
      prefill_detail::load_frag16<T>(v_f, V + d_off, v_ld, sc, v_al4);
    } else {
      prefill_detail::load_frag16_rows<T>(
          k_f, K + d_off, k_ld, sc, sg_valid_k, k_al4);
      prefill_detail::load_frag16_rows<T>(
          v_f, V + d_off, v_ld, sc, sg_valid_k, v_al4);
    }
    if constexpr (Q_FULL) {
      prefill_detail::load_frag16<T>(q0_f, Qb + d_off, q_ld, sc, q_al4);
      prefill_detail::load_frag16<T>(q1_f, Qb + q_r1 + d_off, q_ld, sc, q_al4);
      prefill_detail::load_frag16<T>(do0_f, dOb + d_off, do_ld, sc, do_al4);
      prefill_detail::load_frag16<T>(do1_f, dOb + do_r1 + d_off, do_ld, sc, do_al4);
    } else {
      prefill_detail::load_frag16_rows<T>(
          q0_f, Qb + d_off, q_ld, sc, q_valid, q_al4);
      prefill_detail::load_frag16_rows<T>(
          q1_f, Qb + q_r1 + d_off, q_ld, sc, q_valid - int(kU), q_al4);
      prefill_detail::load_frag16_rows<T>(
          do0_f, dOb + d_off, do_ld, sc, q_valid, do_al4);
      prefill_detail::load_frag16_rows<T>(
          do1_f, dOb + do_r1 + d_off, do_ld, sc, q_valid - int(kU), do_al4);
    }
    nax_sdpa_detail::mma_16x32x16<T, true>(ST0, ST1, k_f, q0_f, q1_f);
    nax_sdpa_detail::mma_16x32x16<T, true>(dPT0, dPT1, v_f, do0_f, do1_f);
  }
}

} // namespace nax_sdpa_detail

// ---------------------------------------------------------------------------
// 1. Optimized Unmasked Zero-Softcap Aligned NAX Prefill Forward:
//    Single-body ALIGNED specialization (zero 4x loop duplication), pre-offset
//    32-bit stride V4 loads, in-place float S->P mixed MMA, TG-uniform L1
//    lockstep sync for wide/FP32 heads, reverse-causal scheduling.
// ---------------------------------------------------------------------------
template <typename T, int BD, bool DO_CAUSAL, bool ALIGNED>
[[kernel, max_total_threads_per_threadgroup(128)]] void
prefill_nax_v2(
    const device T* Q [[buffer(0)]],
    const device T* K [[buffer(1)]],
    const device T* V [[buffer(2)]],
    device T* O [[buffer(3)]],
    const constant PrefillAttnParams* params [[buffer(4)]],
    uint simd_lane_id [[thread_index_in_simdgroup]],
    uint simd_group_id [[simdgroup_index_in_threadgroup]],
    uint3 tid [[threadgroup_position_in_grid]],
    uint3 tpg [[threadgroups_per_grid]]) {
  constexpr short kU = 16;
  constexpr short BQ = 64;
  constexpr short BK = 32;
  constexpr short TD = BD / kU;
  constexpr bool Q_IN_REGS = (BD <= 32);
  // Lock 4 SGs onto the same K/V block when 4*(K+V) exceeds L1 (TF32 D>=96).
  constexpr bool SYNC_L1 = (int(sizeof(T)) * BD >= 384);
  constexpr float kFiniteMin = -3.402823466e+38f;
  constexpr float kLog2E = 1.44269504088896340736f;

  const int batch_idx = int(tid.z);
  const int head_idx = int(tid.y);
  const int block_idx = DO_CAUSAL ? (int(tpg.x) - 1 - int(tid.x)) : int(tid.x);

  const int q_seq_len = params->qL;
  const int k_seq_len = params->kL;
  const int block_q_start = block_idx * int(BQ);
  if (!ALIGNED && block_q_start >= q_seq_len) {
    return;
  }

  const int sg_row_start = block_q_start + int(simd_group_id) * int(kU);
  if constexpr (!SYNC_L1 && !ALIGNED) {
    if (sg_row_start >= q_seq_len) {
      return;
    }
  }
  const int sg_valid_q = ALIGNED
      ? int(kU)
      : metal::max(0, metal::min(int(kU), q_seq_len - sg_row_start));
  const bool is_last_q = !ALIGNED && (block_q_start + int(BQ) > q_seq_len);
  const int safe_sg_row_start = ALIGNED
      ? sg_row_start
      : ((sg_valid_q > 0) ? sg_row_start : block_q_start);
  const int kv_head_idx = head_idx / params->gqa_factor;

  const short2 sc = prefill_detail::mpp_frag16_coord(ushort(simd_lane_id));
  const short sn = sc.x;
  const short sm = sc.y;

  // Pre-offset lane pointers (zero per-load row*ld+col math inside KV loop)
  // while deferring O_lane until after the KV loop.
  const int q_ld = int(params->Q_strides[2]);
  const int k_ld = int(params->K_strides[2]);
  const int v_ld = int(params->V_strides[2]);
  const int q_ld8 = q_ld * 8;
  const int k_ld8 = k_ld * 8;
  const int k_ld16 = k_ld * 16;
  const int k_ld32 = k_ld * 32;
  const int v_ld8 = v_ld * 8;
  const int v_ld16 = v_ld * 16;
  const int v_ld32 = v_ld * 32;
  const int q_rem = sg_valid_q - int(sm);

  const device T* Q_lane = Q +
      int64_t(batch_idx) * params->Q_strides[0] +
      int64_t(head_idx) * params->Q_strides[1] +
      int64_t(safe_sg_row_start + int(sm)) * params->Q_strides[2] + int(sn);
  const device T* K_lane = K +
      int64_t(batch_idx) * params->K_strides[0] +
      int64_t(kv_head_idx) * params->K_strides[1] +
      int64_t(sm) * params->K_strides[2] + int(sn);
  const device T* V_lane = V +
      int64_t(batch_idx) * params->V_strides[0] +
      int64_t(kv_head_idx) * params->V_strides[1] +
      int64_t(sm) * params->V_strides[2] + int(sn);

  const metal::uniform<float> score_scale =
      metal::make_uniform(params->scale) * metal::make_uniform(kLog2E);

  thread metal::vec<T, 8> Q_reg[Q_IN_REGS ? TD : 1];
  if constexpr (Q_IN_REGS) {
    PREFILL_PRAGMA_UNROLL
    for (short id = 0; id < TD; ++id) {
      if constexpr (ALIGNED) {
        nax_sdpa_detail::load_frag16_fast<T>(
            Q_reg[id], Q_lane + int(id) * int(kU), q_ld8);
      } else if (!is_last_q) {
        nax_sdpa_detail::load_frag16_fast<T>(
            Q_reg[id], Q_lane + int(id) * int(kU), q_ld8);
      } else {
        nax_sdpa_detail::load_frag16_fast_rows<T>(
            Q_reg[id], Q_lane + int(id) * int(kU), q_ld8, q_rem);
      }
    }
  }

  thread metal::vec<float, 8> O_frags[TD];
  PREFILL_PRAGMA_UNROLL
  for (short d = 0; d < TD; ++d) {
    O_frags[d] = metal::vec<float, 8>(0.0f);
  }

  float max_score[2] = {kFiniteMin, kFiniteMin};
  float sum_score[2] = {0.0f, 0.0f};

  // Threadgroup-uniform interior K-block count so all 4 simdgroups execute
  // SYNC_L1 barriers in lockstep (100% barrier-uniform, zero L1 thrashing).
  const int tg_kb_lim = DO_CAUSAL
      ? metal::min(
            ALIGNED ? (k_seq_len / int(BK)) : p10::metal::ceil_div(k_seq_len, int(BK)),
            p10::metal::ceil_div(
                ALIGNED ? (block_q_start + int(BQ))
                        : metal::min(block_q_start + int(BQ), q_seq_len),
                int(BK)))
      : (ALIGNED ? (k_seq_len / int(BK)) : p10::metal::ceil_div(k_seq_len, int(BK)));
  const int tg_kb_full_k =
      ALIGNED ? tg_kb_lim : metal::min(tg_kb_lim, k_seq_len / int(BK));
  const int tg_kb_interior = DO_CAUSAL
      ? metal::min(tg_kb_full_k, block_q_start / int(BK))
      : tg_kb_full_k;

  for (int kb = 0; kb < tg_kb_interior; ++kb) {
    thread metal::vec<float, 8> S0(0.0f);
    thread metal::vec<float, 8> S1(0.0f);
    nax_sdpa_detail::compute_qk_step_fast<T, TD, Q_IN_REGS, ALIGNED, true>(
        S0, S1, Q_reg, Q_lane, q_ld8, q_rem, is_last_q,
        K_lane, k_ld8, k_ld16, int(BK));

    S0 *= float(score_scale);
    S1 *= float(score_scale);

    nax_sdpa_detail::online_softmax_inplace_lazy_f32<TD>(
        S0, S1, O_frags, max_score, sum_score, kb == 0);
    simdgroup_barrier(mem_flags::mem_none);
    nax_sdpa_detail::compute_pv_step_fast_f32p<T, TD, true, SYNC_L1>(
        O_frags, S0, S1, V_lane, v_ld8, v_ld16, int(BK));

    K_lane += k_ld32;
    V_lane += v_ld32;
  }

  // Tail / causal-diagonal blocks (zero threadgroup_barrier inside; compiled
  // out completely when ALIGNED && !DO_CAUSAL).
  if constexpr (!ALIGNED || DO_CAUSAL) {
    if (ALIGNED || sg_valid_q > 0) {
      int sg_kb_lim = tg_kb_lim;
      if constexpr (DO_CAUSAL) {
        const int sg_row_end = sg_row_start + sg_valid_q;
        sg_kb_lim = metal::min(
            sg_kb_lim, p10::metal::ceil_div(sg_row_end, int(BK)));
      }
      for (int kb = tg_kb_interior; kb < sg_kb_lim; ++kb) {
        const int k_start = kb * int(BK);
        const int k_valid = ALIGNED
            ? int(BK)
            : metal::min(k_seq_len - k_start, int(BK));
        const bool k_full = ALIGNED || (k_valid == int(BK));
        const int k_rem = k_valid - int(sm);

        thread metal::vec<float, 8> S0(0.0f);
        thread metal::vec<float, 8> S1(0.0f);
        if (k_full) {
          nax_sdpa_detail::compute_qk_step_fast<T, TD, Q_IN_REGS, ALIGNED, true>(
              S0, S1, Q_reg, Q_lane, q_ld8, q_rem, is_last_q,
              K_lane, k_ld8, k_ld16, int(BK));
        } else {
          nax_sdpa_detail::compute_qk_step_fast<T, TD, Q_IN_REGS, ALIGNED, false>(
              S0, S1, Q_reg, Q_lane, q_ld8, q_rem, is_last_q,
              K_lane, k_ld8, k_ld16, k_rem);
        }

        S0 *= float(score_scale);
        S1 *= float(score_scale);

        if (!k_full) {
          PREFILL_PRAGMA_UNROLL
          for (short r = 0; r < 2; ++r) {
            PREFILL_PRAGMA_UNROLL
            for (short j = 0; j < 4; ++j) {
              if (int(sn) + int(j) >= k_valid) S0[r * 4 + j] = kFiniteMin;
              if (int(kU) + int(sn) + int(j) >= k_valid) {
                S1[r * 4 + j] = kFiniteMin;
              }
            }
          }
        }

        if constexpr (DO_CAUSAL) {
          PREFILL_PRAGMA_UNROLL
          for (short r = 0; r < 2; ++r) {
            const int row_pos = sg_row_start + int(sm) + int(r) * 8;
            PREFILL_PRAGMA_UNROLL
            for (short j = 0; j < 4; ++j) {
              const int c0 = k_start + int(sn) + int(j);
              if (row_pos < c0) S0[r * 4 + j] = kFiniteMin;
              if (row_pos < c0 + int(kU)) S1[r * 4 + j] = kFiniteMin;
            }
          }
        }

        nax_sdpa_detail::online_softmax_inplace_lazy_f32<TD>(
            S0, S1, O_frags, max_score, sum_score, kb == 0);
        simdgroup_barrier(mem_flags::mem_none);
        if (k_full) {
          nax_sdpa_detail::compute_pv_step_fast_f32p<T, TD, true, false>(
              O_frags, S0, S1, V_lane, v_ld8, v_ld16, int(BK));
        } else {
          nax_sdpa_detail::compute_pv_step_fast_f32p<T, TD, false, false>(
              O_frags, S0, S1, V_lane, v_ld8, v_ld16, k_rem);
        }

        K_lane += k_ld32;
        V_lane += v_ld32;
      }
    }
  }

  simdgroup_barrier(mem_flags::mem_none);
  if (ALIGNED || sg_valid_q > 0) {
    const int o_ld8 = int(params->O_strides[2]) * 8;
    device T* O_lane = O +
        int64_t(batch_idx) * params->O_strides[0] +
        int64_t(head_idx) * params->O_strides[1] +
        int64_t(safe_sg_row_start + int(sm)) * params->O_strides[2] + int(sn);
    const float inv0 = (sum_score[0] == 0.0f) ? 0.0f : (1.0f / sum_score[0]);
    const float inv1 = (sum_score[1] == 0.0f) ? 0.0f : (1.0f / sum_score[1]);
    PREFILL_PRAGMA_UNROLL
    for (short id = 0; id < TD; ++id) {
      nax_sdpa_detail::store_frag16_fast_f32<T>(
          O_frags[id], O_lane + int(id) * int(kU), o_ld8, inv0, inv1,
          q_rem, ALIGNED || !is_last_q);
    }
  }
}

// ---------------------------------------------------------------------------
// 1b. 8-Simdgroup (BQ=128, BK=32, BD=64, WM=8 -> 256 threads/TG) Non-Causal
//     NAX Prefill (TF32 / BF16 / FP16): halves K/V L2/DRAM traffic across 8
//     simdgroups sharing K/V in L1D, cadence-2 barrier-uniform sync for TF32
//     (0 TG barriers for BF16/FP16), 0-barrier unroll(4) Q@K, ik-outer P@V,
//     lazy FP32 O-rescaling, and non-blocking epilogue O stores.
// ---------------------------------------------------------------------------
template <typename T, bool ALIGNED>
[[kernel, max_total_threads_per_threadgroup(256)]] void
prefill_nax_v2_wm8_bd64(
    const device T* Q [[buffer(0)]],
    const device T* K [[buffer(1)]],
    const device T* V [[buffer(2)]],
    device T* O [[buffer(3)]],
    const constant PrefillAttnParams* params [[buffer(4)]],
    uint simd_lane_id [[thread_index_in_simdgroup]],
    uint simd_group_id [[simdgroup_index_in_threadgroup]],
    uint3 tid [[threadgroup_position_in_grid]]) {
  constexpr short kU = 16;
  constexpr short BQ = 128;
  constexpr short BK = 32;
  constexpr short TD = 4;
  constexpr bool SYNC_L1 = (sizeof(T) == 4);
  constexpr float kFiniteMin = -3.402823466e+38f;
  constexpr float kLog2E = 1.44269504088896340736f;

  const int batch_idx = int(tid.z);
  const int head_idx = int(tid.y);
  const int q_seq_len = params->qL;
  const int k_seq_len = params->kL;
  const int block_q_start = int(tid.x) * int(BQ);
  if (!ALIGNED && block_q_start >= q_seq_len) {
    return;
  }

  const int sg_row_start = block_q_start + int(simd_group_id) * int(kU);
  if constexpr (!SYNC_L1 && !ALIGNED) {
    if (sg_row_start >= q_seq_len) {
      return;
    }
  }
  const int sg_valid_q = ALIGNED
      ? int(kU)
      : metal::max(0, metal::min(int(kU), q_seq_len - sg_row_start));
  const bool sg_full_q = ALIGNED || (sg_valid_q == int(kU));
  const int safe_sg_row_start = ALIGNED
      ? sg_row_start
      : ((sg_valid_q > 0) ? sg_row_start : block_q_start);
  const int kv_head_idx = head_idx / params->gqa_factor;

  const short2 sc = prefill_detail::mpp_frag16_coord(ushort(simd_lane_id));
  const short sn = sc.x;
  const short sm = sc.y;

  const int q_ld = int(params->Q_strides[2]);
  const int k_ld = int(params->K_strides[2]);
  const int v_ld = int(params->V_strides[2]);
  const int q_ld8 = q_ld * 8;
  const int k_ld8 = k_ld * 8;
  const int k_ld16 = k_ld * 16;
  const int k_ld32 = k_ld * 32;
  const int v_ld8 = v_ld * 8;
  const int v_ld16 = v_ld * 16;
  const int v_ld32 = v_ld * 32;
  const int q_rem = sg_valid_q - int(sm);

  const device T* Q_lane = Q +
      int64_t(batch_idx) * params->Q_strides[0] +
      int64_t(head_idx) * params->Q_strides[1] +
      int64_t(safe_sg_row_start + int(sm)) * params->Q_strides[2] + int(sn);
  const device T* K_lane = K +
      int64_t(batch_idx) * params->K_strides[0] +
      int64_t(kv_head_idx) * params->K_strides[1] +
      int64_t(sm) * params->K_strides[2] + int(sn);
  const device T* V_lane = V +
      int64_t(batch_idx) * params->V_strides[0] +
      int64_t(kv_head_idx) * params->V_strides[1] +
      int64_t(sm) * params->V_strides[2] + int(sn);

  const metal::uniform<float> score_scale =
      metal::make_uniform(params->scale) * metal::make_uniform(kLog2E);

  thread metal::vec<float, 8> O_frags[TD];
  PREFILL_PRAGMA_UNROLL
  for (short d = 0; d < TD; ++d) {
    O_frags[d] = metal::vec<float, 8>(0.0f);
  }

  float max_score[2] = {kFiniteMin, kFiniteMin};
  float sum_score[2] = {0.0f, 0.0f};

  const int tg_kb_lim = ALIGNED
      ? (k_seq_len / int(BK))
      : p10::metal::ceil_div(k_seq_len, int(BK));
  const int tg_kb_interior =
      ALIGNED ? tg_kb_lim : metal::min(tg_kb_lim, k_seq_len / int(BK));

  for (int kb = 0; kb < tg_kb_interior; ++kb) {
    if constexpr (SYNC_L1) {
      if (kb > 0 && (kb & 1) == 0) {
        threadgroup_barrier(mem_flags::mem_none);
      }
    }
    if (ALIGNED || sg_valid_q > 0) {
      thread metal::vec<float, 8> S0(0.0f);
      thread metal::vec<float, 8> S1(0.0f);
      nax_sdpa_detail::compute_qk_d64_fast<T, ALIGNED, true>(
          S0, S1, Q_lane, q_ld8, q_rem, sg_full_q,
          K_lane, k_ld8, k_ld16, int(BK));

      S0 *= float(score_scale);
      S1 *= float(score_scale);

      nax_sdpa_detail::online_softmax_inplace_lazy_f32<TD>(
          S0, S1, O_frags, max_score, sum_score, kb == 0);
      simdgroup_barrier(mem_flags::mem_none);
      nax_sdpa_detail::compute_pv_d64_ik_outer<T, true>(
          O_frags, S0, S1, V_lane, v_ld8, v_ld16, int(BK));
    }
    K_lane += k_ld32;
    V_lane += v_ld32;
  }

  if constexpr (!ALIGNED) {
    if (sg_valid_q > 0) {
      for (int kb = tg_kb_interior; kb < tg_kb_lim; ++kb) {
        const int k_start = kb * int(BK);
        const int k_valid = metal::min(k_seq_len - k_start, int(BK));
        const int k_rem = k_valid - int(sm);

        thread metal::vec<float, 8> S0(0.0f);
        thread metal::vec<float, 8> S1(0.0f);
        nax_sdpa_detail::compute_qk_d64_fast<T, false, false>(
            S0, S1, Q_lane, q_ld8, q_rem, sg_full_q,
            K_lane, k_ld8, k_ld16, k_rem);

        S0 *= float(score_scale);
        S1 *= float(score_scale);

        PREFILL_PRAGMA_UNROLL
        for (short r = 0; r < 2; ++r) {
          PREFILL_PRAGMA_UNROLL
          for (short j = 0; j < 4; ++j) {
            if (int(sn) + int(j) >= k_valid) S0[r * 4 + j] = kFiniteMin;
            if (int(kU) + int(sn) + int(j) >= k_valid) {
              S1[r * 4 + j] = kFiniteMin;
            }
          }
        }

        nax_sdpa_detail::online_softmax_inplace_lazy_f32<TD>(
            S0, S1, O_frags, max_score, sum_score, kb == 0);
        simdgroup_barrier(mem_flags::mem_none);
        nax_sdpa_detail::compute_pv_d64_ik_outer<T, false>(
            O_frags, S0, S1, V_lane, v_ld8, v_ld16, k_rem);

        K_lane += k_ld32;
        V_lane += v_ld32;
      }
    }
  }

  simdgroup_barrier(mem_flags::mem_none);
  if (ALIGNED || sg_valid_q > 0) {
    const int o_ld8 = int(params->O_strides[2]) * 8;
    device T* O_lane = O +
        int64_t(batch_idx) * params->O_strides[0] +
        int64_t(head_idx) * params->O_strides[1] +
        int64_t(safe_sg_row_start + int(sm)) * params->O_strides[2] + int(sn);
    const float inv0 = (sum_score[0] == 0.0f) ? 0.0f : (1.0f / sum_score[0]);
    const float inv1 = (sum_score[1] == 0.0f) ? 0.0f : (1.0f / sum_score[1]);
    PREFILL_PRAGMA_UNROLL
    for (short id = 0; id < TD; ++id) {
      nax_sdpa_detail::store_frag16_fast_f32<T>(
          O_frags[id], O_lane + int(id) * int(kU), o_ld8, inv0, inv1,
          q_rem, sg_full_q);
    }
  }
}

// ---------------------------------------------------------------------------
// 2. NAX FlashAttention Forward with LSE (COMPUTE_D=false -> writes O & LSE;
//    COMPUTE_D=true -> fuses D_vec = dot(O_reg, dO) directly in registers with
//    zero O buffer allocation/traffic for SDPA backward!)
// ---------------------------------------------------------------------------
template <typename T, int BD, bool COMPUTE_D>
[[kernel, max_total_threads_per_threadgroup(128)]] void
flash_fwd_lse_nax(
    const device T* Q [[buffer(0)]],
    const device T* K [[buffer(1)]],
    const device T* V [[buffer(2)]],
    device T* O_or_dO [[buffer(3)]],
    device float* LSE [[buffer(4)]],
    device float* D_vec [[buffer(5)]],
    constant FlashNaxParams& p [[buffer(6)]],
    uint simd_lane_id [[thread_index_in_simdgroup]],
    uint simd_group_id [[simdgroup_index_in_threadgroup]],
    uint3 tid [[threadgroup_position_in_grid]],
    uint3 tpg [[threadgroups_per_grid]]) {
  constexpr short kU = 16;
  constexpr short BQ = 64;
  constexpr short BK = 32;
  constexpr short TD = BD / kU;
  constexpr bool Q_IN_REGS = (BD <= 32);
  constexpr bool SYNC_L1 = (int(sizeof(T)) * BD >= 256);

  const uint b = tid.z;
  const uint h = tid.y;
  const int block_idx =
      (p.win_right >= 0) ? (int(tpg.x) - 1 - int(tid.x)) : int(tid.x);
  const int block_q_start = block_idx * int(BQ);
  if (block_q_start >= int(p.Lq) || h >= p.H || b >= p.B) {
    return;
  }

  const int sg_row_start = block_q_start + int(simd_group_id) * int(kU);
  const int sg_valid_q =
      metal::max(0, metal::min(int(kU), int(p.Lq) - sg_row_start));
  const bool q_full = (sg_valid_q == int(kU));
  const int safe_sg_row_start = (sg_valid_q > 0) ? sg_row_start : block_q_start;
  const uint gqa = p.H / p.H_kv;
  const uint kv_h = h / gqa;

  const ulong q_off = ulong(b) * p.q_strides[0] + ulong(h) * p.q_strides[1] +
      ulong(safe_sg_row_start) * p.q_strides[2];
  const ulong k_head_off = ulong(b) * p.k_strides[0] + ulong(kv_h) * p.k_strides[1];
  const ulong v_head_off = ulong(b) * p.v_strides[0] + ulong(kv_h) * p.v_strides[1];
  const ulong lse_head_off = ulong(b) * p.lse_strides[0] + ulong(h) * p.lse_strides[1];

  Q += q_off;
  const int q_ld = int(p.q_strides[2]);
  const int k_ld = int(p.k_strides[2]);
  const int v_ld = int(p.v_strides[2]);
  const bool q_al4 = ((q_off & 3ul) == 0ul) && ((p.q_strides[2] & 3ul) == 0ul);
  const bool k_al4 = ((k_head_off & 3ul) == 0ul) && ((p.k_strides[2] & 3ul) == 0ul);
  const bool v_al4 = ((v_head_off & 3ul) == 0ul) && ((p.v_strides[2] & 3ul) == 0ul);

  const short2 sc = prefill_detail::mpp_frag16_coord(ushort(simd_lane_id));
  const short sn = sc.x;
  const short sm = sc.y;

  thread metal::vec<T, 8> Q_reg[Q_IN_REGS ? TD : 1];
  if constexpr (Q_IN_REGS) {
    PREFILL_PRAGMA_UNROLL
    for (short id = 0; id < TD; ++id) {
      if (q_full) {
        prefill_detail::load_frag16<T>(Q_reg[id], Q + int(id) * int(kU), q_ld, sc, q_al4);
      } else {
        prefill_detail::load_frag16_rows<T>(
            Q_reg[id], Q + int(id) * int(kU), q_ld, sc, sg_valid_q, q_al4);
      }
    }
  }

  thread metal::vec<float, 8> O_frags[TD];
  PREFILL_PRAGMA_UNROLL
  for (short d = 0; d < TD; ++d) {
    O_frags[d] = metal::vec<float, 8>(0.0f);
  }

  constexpr float kLog2E = 1.44269504088896340736f;
  constexpr float kLn2 = 0.69314718055994530942f;
  const bool use_softcap = (p.softcap > 0.0f);
  const float score_scale = use_softcap
      ? (p.scale / p.softcap)
      : (p.scale * kLog2E);
  const float cap_log2 = p.softcap * kLog2E;

  const int pos_offset = p.causal_top_left ? 0 : (int(p.Lk) - int(p.Lq));
  const int q_pos_min = sg_row_start + pos_offset;
  const int q_pos_max = (sg_row_start + metal::max(0, sg_valid_q - 1)) + pos_offset;
  const int k_min = (p.win_left >= 0) ? metal::max(0, q_pos_min - p.win_left) : 0;
  const int k_max = (p.win_right >= 0)
      ? metal::min(int(p.Lk), q_pos_max + p.win_right + 1)
      : int(p.Lk);
  const int sg_kb_start = k_min / int(BK);
  const int sg_kb_end =
      (k_max > k_min) ? ((k_max + int(BK) - 1) / int(BK)) : sg_kb_start;

  const int tg_q_pos_min = block_q_start + pos_offset;
  const int tg_q_pos_max =
      (metal::min(int(p.Lq), block_q_start + int(BQ)) - 1) + pos_offset;
  const int tg_k_min =
      (p.win_left >= 0) ? metal::max(0, tg_q_pos_min - p.win_left) : 0;
  const int tg_k_max = (p.win_right >= 0)
      ? metal::min(int(p.Lk), tg_q_pos_max + p.win_right + 1)
      : int(p.Lk);
  const int kb_start = SYNC_L1 ? (tg_k_min / int(BK)) : sg_kb_start;
  const int kb_end = SYNC_L1
      ? ((tg_k_max > tg_k_min) ? ((tg_k_max + int(BK) - 1) / int(BK)) : kb_start)
      : sg_kb_end;

  float max_score[2] = {-INFINITY, -INFINITY};
  float sum_score[2] = {0.0f, 0.0f};

  for (int kb = kb_start; kb < kb_end; ++kb) {
    if constexpr (SYNC_L1) {
      threadgroup_barrier(mem_flags::mem_none);
    }
    if (sg_valid_q <= 0 || kb < sg_kb_start || kb >= sg_kb_end) {
      continue;
    }
    const int k_start = kb * int(BK);
    const int k_valid = metal::min(int(p.Lk) - k_start, int(BK));
    const bool k_full = (k_valid == int(BK));
    const bool block_unmasked = k_full &&
        (p.win_left < 0 || k_start >= q_pos_max - p.win_left) &&
        (p.win_right < 0 || k_start + int(BK) - 1 <= q_pos_min + p.win_right);

    const device T* Kb = K + k_head_off + ulong(k_start) * p.k_strides[2];
    const device T* Vb = V + v_head_off + ulong(k_start) * p.v_strides[2];

    thread metal::vec<float, 8> S0(0.0f);
    thread metal::vec<float, 8> S1(0.0f);
    if (block_unmasked) {
      nax_sdpa_detail::compute_qk_step<T, TD, Q_IN_REGS, true>(
          S0, S1, Q_reg, Q, q_ld, q_full, sg_valid_q, q_al4,
          Kb, k_ld, int(BK), k_al4, sc);
      S0 *= score_scale;
      S1 *= score_scale;
      if (use_softcap) {
        PREFILL_PRAGMA_UNROLL
        for (short i = 0; i < 8; ++i) {
          S0[i] = metal::tanh(metal::clamp(S0[i], -10.0f, 10.0f)) * cap_log2;
          S1[i] = metal::tanh(metal::clamp(S1[i], -10.0f, 10.0f)) * cap_log2;
        }
      }
      nax_sdpa_detail::online_softmax_lazy<float, TD, true>(
          S0, S1, S0, S1, O_frags, max_score, sum_score);
      simdgroup_barrier(mem_flags::mem_none);
      nax_sdpa_detail::compute_pv_step_p<float, T, TD, true>(
          O_frags, S0, S1, Vb, v_ld, int(BK), v_al4, sc);
    } else {
      if (k_full) {
        nax_sdpa_detail::compute_qk_step<T, TD, Q_IN_REGS, true>(
            S0, S1, Q_reg, Q, q_ld, q_full, sg_valid_q, q_al4,
            Kb, k_ld, int(BK), k_al4, sc);
      } else {
        nax_sdpa_detail::compute_qk_step<T, TD, Q_IN_REGS, false>(
            S0, S1, Q_reg, Q, q_ld, q_full, sg_valid_q, q_al4,
            Kb, k_ld, k_valid, k_al4, sc);
      }
      S0 *= score_scale;
      S1 *= score_scale;
      if (use_softcap) {
        PREFILL_PRAGMA_UNROLL
        for (short i = 0; i < 8; ++i) {
          S0[i] = metal::tanh(metal::clamp(S0[i], -10.0f, 10.0f)) * cap_log2;
          S1[i] = metal::tanh(metal::clamp(S1[i], -10.0f, 10.0f)) * cap_log2;
        }
      }
      PREFILL_PRAGMA_UNROLL
      for (short r = 0; r < 2; ++r) {
        const int row_pos = sg_row_start + int(sm) + int(r) * 8;
        const int q_pos = row_pos + pos_offset;
        PREFILL_PRAGMA_UNROLL
        for (short j = 0; j < 4; ++j) {
          const int c0 = k_start + int(sn) + int(j);
          const int c1 = c0 + int(kU);
          if (c0 >= int(p.Lk) ||
              (p.win_left >= 0 && c0 < q_pos - p.win_left) ||
              (p.win_right >= 0 && c0 > q_pos + p.win_right)) {
            S0[r * 4 + j] = -INFINITY;
          }
          if (c1 >= int(p.Lk) ||
              (p.win_left >= 0 && c1 < q_pos - p.win_left) ||
              (p.win_right >= 0 && c1 > q_pos + p.win_right)) {
            S1[r * 4 + j] = -INFINITY;
          }
        }
      }
      nax_sdpa_detail::online_softmax_lazy<float, TD, false>(
          S0, S1, S0, S1, O_frags, max_score, sum_score);
      simdgroup_barrier(mem_flags::mem_none);
      if (k_full) {
        nax_sdpa_detail::compute_pv_step_p<float, T, TD, true>(
            O_frags, S0, S1, Vb, v_ld, int(BK), v_al4, sc);
      } else {
        nax_sdpa_detail::compute_pv_step_p<float, T, TD, false>(
            O_frags, S0, S1, Vb, v_ld, k_valid, v_al4, sc);
      }
    }
  }

  simdgroup_barrier(mem_flags::mem_none);
  if (sg_valid_q <= 0) {
    return;
  }

  const float inv0 =
      (nax_sdpa_detail::f32_is_neg_inf(max_score[0]) || sum_score[0] == 0.0f)
      ? 0.0f
      : (1.0f / sum_score[0]);
  const float inv1 =
      (nax_sdpa_detail::f32_is_neg_inf(max_score[1]) || sum_score[1] == 0.0f)
      ? 0.0f
      : (1.0f / sum_score[1]);

  const int row0 = sg_row_start + int(sm);
  const int row1 = row0 + 8;

  if constexpr (COMPUTE_D) {
    // Fuse D_vec = dot(O_reg, dO) directly in registers without writing O.
    const ulong do_off = ulong(b) * p.do_strides[0] + ulong(h) * p.do_strides[1] +
        ulong(sg_row_start) * p.do_strides[2];
    const device T* dO = O_or_dO + do_off;
    const int do_ld = int(p.do_strides[2]);
    const bool do_al4 =
        ((do_off & 3ul) == 0ul) && ((p.do_strides[2] & 3ul) == 0ul);

    float d_acc0 = 0.0f;
    float d_acc1 = 0.0f;
    PREFILL_PRAGMA_UNROLL
    for (short id = 0; id < TD; ++id) {
      thread metal::vec<T, 8> do_f;
      if (q_full) {
        prefill_detail::load_frag16<T>(do_f, dO + int(id) * int(kU), do_ld, sc, do_al4);
      } else {
        prefill_detail::load_frag16_rows<T>(
            do_f, dO + int(id) * int(kU), do_ld, sc, sg_valid_q, do_al4);
      }
      PREFILL_PRAGMA_UNROLL
      for (short j = 0; j < 4; ++j) {
        d_acc0 = fma(O_frags[id][j] * inv0, float(do_f[j]), d_acc0);
        d_acc1 = fma(O_frags[id][4 + j] * inv1, float(do_f[4 + j]), d_acc1);
      }
    }
    d_acc0 += simd_shuffle_xor(d_acc0, ushort(1));
    d_acc0 += simd_shuffle_xor(d_acc0, ushort(8));
    d_acc1 += simd_shuffle_xor(d_acc1, ushort(1));
    d_acc1 += simd_shuffle_xor(d_acc1, ushort(8));

    if (sn == 0) {
      if (row0 < int(p.Lq)) {
        const ulong loff0 = lse_head_off + ulong(row0) * p.lse_strides[2];
        LSE[loff0] = nax_sdpa_detail::f32_is_nan(max_score[0])
            ? NAN
            : ((!nax_sdpa_detail::f32_is_neg_inf(max_score[0]) && sum_score[0] > 0.0f)
                   ? (max_score[0] * kLn2 + metal::log(sum_score[0]))
                   : -INFINITY);
        D_vec[loff0] = d_acc0;
      }
      if (row1 < int(p.Lq)) {
        const ulong loff1 = lse_head_off + ulong(row1) * p.lse_strides[2];
        LSE[loff1] = nax_sdpa_detail::f32_is_nan(max_score[1])
            ? NAN
            : ((!nax_sdpa_detail::f32_is_neg_inf(max_score[1]) && sum_score[1] > 0.0f)
                   ? (max_score[1] * kLn2 + metal::log(sum_score[1]))
                   : -INFINITY);
        D_vec[loff1] = d_acc1;
      }
    }
  } else {
    const ulong o_off = ulong(b) * p.o_strides[0] + ulong(h) * p.o_strides[1] +
        ulong(sg_row_start) * p.o_strides[2];
    device T* O = O_or_dO + o_off;
    const int o_ld = int(p.o_strides[2]);
    const bool o_al4 =
        ((o_off & 3ul) == 0ul) && ((p.o_strides[2] & 3ul) == 0ul);
    PREFILL_PRAGMA_UNROLL
    for (short id = 0; id < TD; ++id) {
      prefill_detail::store_frag16_f32<T>(
          O_frags[id], O + int(id) * int(kU), o_ld, sc, inv0, inv1,
          sg_valid_q, q_full, o_al4);
    }
    if (sn == 0) {
      if (row0 < int(p.Lq)) {
        const ulong loff0 = lse_head_off + ulong(row0) * p.lse_strides[2];
        LSE[loff0] = nax_sdpa_detail::f32_is_nan(max_score[0])
            ? NAN
            : ((!nax_sdpa_detail::f32_is_neg_inf(max_score[0]) && sum_score[0] > 0.0f)
                   ? (max_score[0] * kLn2 + metal::log(sum_score[0]))
                   : -INFINITY);
      }
      if (row1 < int(p.Lq)) {
        const ulong loff1 = lse_head_off + ulong(row1) * p.lse_strides[2];
        LSE[loff1] = nax_sdpa_detail::f32_is_nan(max_score[1])
            ? NAN
            : ((!nax_sdpa_detail::f32_is_neg_inf(max_score[1]) && sum_score[1] > 0.0f)
                   ? (max_score[1] * kLn2 + metal::log(sum_score[1]))
                   : -INFINITY);
      }
    }
  }
}

// ---------------------------------------------------------------------------
// 3. Zero-Smem Zero-Barrier Metal 4.0 NAX FlashAttention-2 Backward: dQ
//    BQ=64, BK=32, WM=4 (128 threads, 4 independent simdgroups).
// ---------------------------------------------------------------------------
template <typename T, int BD>
[[kernel, max_total_threads_per_threadgroup(128)]] void
flash_bwd_dq_nax(
    const device T* Q [[buffer(0)]],
    const device T* K [[buffer(1)]],
    const device T* V [[buffer(2)]],
    const device T* dO [[buffer(3)]],
    const device float* LSE [[buffer(4)]],
    const device float* D_vec [[buffer(5)]],
    device T* dQ [[buffer(6)]],
    constant FlashNaxParams& p [[buffer(7)]],
    uint simd_lane_id [[thread_index_in_simdgroup]],
    uint simd_group_id [[simdgroup_index_in_threadgroup]],
    uint3 tid [[threadgroup_position_in_grid]],
    uint3 tpg [[threadgroups_per_grid]]) {
  constexpr short kU = 16;
  constexpr short BQ = 64;
  constexpr short BK = 32;
  constexpr short TD = BD / kU;
  constexpr bool Q_IN_REGS = (BD <= 32);
  constexpr bool SYNC_L1 = (int(sizeof(T)) * BD >= 256);

  const uint b = tid.z;
  const uint h = tid.y;
  const int block_idx =
      (p.win_right >= 0) ? (int(tpg.x) - 1 - int(tid.x)) : int(tid.x);
  const int block_q_start = block_idx * int(BQ);
  if (block_q_start >= int(p.Lq) || h >= p.H || b >= p.B) {
    return;
  }

  const int sg_row_start = block_q_start + int(simd_group_id) * int(kU);
  const int sg_valid_q =
      metal::max(0, metal::min(int(kU), int(p.Lq) - sg_row_start));
  const bool q_full = (sg_valid_q == int(kU));
  const int safe_sg_row_start = (sg_valid_q > 0) ? sg_row_start : block_q_start;
  const uint gqa = p.H / p.H_kv;
  const uint kv_h = h / gqa;

  const ulong q_off = ulong(b) * p.q_strides[0] + ulong(h) * p.q_strides[1] +
      ulong(safe_sg_row_start) * p.q_strides[2];
  const ulong do_off = ulong(b) * p.do_strides[0] + ulong(h) * p.do_strides[1] +
      ulong(safe_sg_row_start) * p.do_strides[2];
  const ulong dq_off = ulong(b) * p.dq_strides[0] + ulong(h) * p.dq_strides[1] +
      ulong(safe_sg_row_start) * p.dq_strides[2];
  const ulong k_head_off = ulong(b) * p.k_strides[0] + ulong(kv_h) * p.k_strides[1];
  const ulong v_head_off = ulong(b) * p.v_strides[0] + ulong(kv_h) * p.v_strides[1];
  const ulong lse_head_off = ulong(b) * p.lse_strides[0] + ulong(h) * p.lse_strides[1];

  Q += q_off;
  dO += do_off;
  dQ += dq_off;

  const int q_ld = int(p.q_strides[2]);
  const int do_ld = int(p.do_strides[2]);
  const int dq_ld = int(p.dq_strides[2]);
  const int k_ld = int(p.k_strides[2]);
  const int v_ld = int(p.v_strides[2]);

  const bool q_al4 = ((q_off & 3ul) == 0ul) && ((p.q_strides[2] & 3ul) == 0ul);
  const bool do_al4 = ((do_off & 3ul) == 0ul) && ((p.do_strides[2] & 3ul) == 0ul);
  const bool dq_al4 = ((dq_off & 3ul) == 0ul) && ((p.dq_strides[2] & 3ul) == 0ul);
  const bool k_al4 = ((k_head_off & 3ul) == 0ul) && ((p.k_strides[2] & 3ul) == 0ul);
  const bool v_al4 = ((v_head_off & 3ul) == 0ul) && ((p.v_strides[2] & 3ul) == 0ul);

  const short2 sc = prefill_detail::mpp_frag16_coord(ushort(simd_lane_id));
  const short sn = sc.x;
  const short sm = sc.y;

  thread metal::vec<T, 8> Q_reg[Q_IN_REGS ? TD : 1];
  thread metal::vec<T, 8> dO_reg[Q_IN_REGS ? TD : 1];
  if constexpr (Q_IN_REGS) {
    PREFILL_PRAGMA_UNROLL
    for (short id = 0; id < TD; ++id) {
      const int d_off = int(id) * int(kU);
      if (q_full) {
        prefill_detail::load_frag16<T>(Q_reg[id], Q + d_off, q_ld, sc, q_al4);
        prefill_detail::load_frag16<T>(dO_reg[id], dO + d_off, do_ld, sc, do_al4);
      } else {
        prefill_detail::load_frag16_rows<T>(
            Q_reg[id], Q + d_off, q_ld, sc, sg_valid_q, q_al4);
        prefill_detail::load_frag16_rows<T>(
            dO_reg[id], dO + d_off, do_ld, sc, sg_valid_q, do_al4);
      }
    }
  }

  thread metal::vec<float, 8> dQ_frags[TD];
  PREFILL_PRAGMA_UNROLL
  for (short d = 0; d < TD; ++d) {
    dQ_frags[d] = metal::vec<float, 8>(0.0f);
  }

  constexpr float kLog2E = 1.44269504088896340736f;
  const bool use_softcap = (p.softcap > 0.0f);
  const float scale_log2 = p.scale * kLog2E;

  float lse_row[2] = {-INFINITY, -INFINITY};
  float lse_log2[2] = {-INFINITY, -INFINITY};
  float D_row[2] = {0.0f, 0.0f};
  const int row0 = sg_row_start + int(sm);
  const int row1 = row0 + 8;
  if (row0 < int(p.Lq)) {
    const ulong loff0 = lse_head_off + ulong(row0) * p.lse_strides[2];
    lse_row[0] = LSE[loff0];
    lse_log2[0] = lse_row[0] * kLog2E;
    D_row[0] = D_vec[loff0];
  }
  if (row1 < int(p.Lq)) {
    const ulong loff1 = lse_head_off + ulong(row1) * p.lse_strides[2];
    lse_row[1] = LSE[loff1];
    lse_log2[1] = lse_row[1] * kLog2E;
    D_row[1] = D_vec[loff1];
  }

  const int pos_offset = p.causal_top_left ? 0 : (int(p.Lk) - int(p.Lq));
  const int q_pos_min = sg_row_start + pos_offset;
  const int q_pos_max = (sg_row_start + metal::max(0, sg_valid_q - 1)) + pos_offset;
  const int k_min = (p.win_left >= 0) ? metal::max(0, q_pos_min - p.win_left) : 0;
  const int k_max = (p.win_right >= 0)
      ? metal::min(int(p.Lk), q_pos_max + p.win_right + 1)
      : int(p.Lk);
  const int sg_kb_start = k_min / int(BK);
  const int sg_kb_end =
      (k_max > k_min) ? ((k_max + int(BK) - 1) / int(BK)) : sg_kb_start;

  const int tg_q_pos_min = block_q_start + pos_offset;
  const int tg_q_pos_max =
      (metal::min(int(p.Lq), block_q_start + int(BQ)) - 1) + pos_offset;
  const int tg_k_min =
      (p.win_left >= 0) ? metal::max(0, tg_q_pos_min - p.win_left) : 0;
  const int tg_k_max = (p.win_right >= 0)
      ? metal::min(int(p.Lk), tg_q_pos_max + p.win_right + 1)
      : int(p.Lk);
  const int kb_start = SYNC_L1 ? (tg_k_min / int(BK)) : sg_kb_start;
  const int kb_end = SYNC_L1
      ? ((tg_k_max > tg_k_min) ? ((tg_k_max + int(BK) - 1) / int(BK)) : kb_start)
      : sg_kb_end;

  for (int kb = kb_start; kb < kb_end; ++kb) {
    if constexpr (SYNC_L1) {
      threadgroup_barrier(mem_flags::mem_none);
    }
    if (sg_valid_q <= 0 || kb < sg_kb_start || kb >= sg_kb_end) {
      continue;
    }
    const int k_start = kb * int(BK);
    const int k_valid = metal::min(int(p.Lk) - k_start, int(BK));
    const bool k_full = (k_valid == int(BK));
    const bool block_unmasked = k_full &&
        (p.win_left < 0 || k_start >= q_pos_max - p.win_left) &&
        (p.win_right < 0 || k_start + int(BK) - 1 <= q_pos_min + p.win_right);

    const device T* Kb = K + k_head_off + ulong(k_start) * p.k_strides[2];
    const device T* Vb = V + v_head_off + ulong(k_start) * p.v_strides[2];

    thread metal::vec<float, 8> dS0(0.0f);
    thread metal::vec<float, 8> dS1(0.0f);
    if constexpr (BD >= 96) {
      // Staged in-place S -> P_eff (in dS0/dS1) -> dP -> dS lowers peak live
      // registers by ~56 regs for wide heads (D in {96, 128}).
      {
        thread metal::vec<float, 8> S0(0.0f);
        thread metal::vec<float, 8> S1(0.0f);
        if (k_full) {
          nax_sdpa_detail::compute_qk_step<T, TD, Q_IN_REGS, true>(
              S0, S1, Q_reg, Q, q_ld, q_full, sg_valid_q, q_al4,
              Kb, k_ld, int(BK), k_al4, sc);
        } else {
          nax_sdpa_detail::compute_qk_step<T, TD, Q_IN_REGS, false>(
              S0, S1, Q_reg, Q, q_ld, q_full, sg_valid_q, q_al4,
              Kb, k_ld, k_valid, k_al4, sc);
        }
        if (block_unmasked && !use_softcap) {
          PREFILL_PRAGMA_UNROLL
          for (short r = 0; r < 2; ++r) {
            const short base = r * 4;
            const float lr = lse_row[r];
            const float ll2 = lse_log2[r];
            if (!nax_sdpa_detail::f32_is_neg_inf(lr)) {
              PREFILL_PRAGMA_UNROLL
              for (short j = 0; j < 4; ++j) {
                dS0[base + j] =
                    metal::fast::exp2(fma(S0[base + j], scale_log2, -ll2));
                dS1[base + j] =
                    metal::fast::exp2(fma(S1[base + j], scale_log2, -ll2));
              }
            }
          }
        } else {
          PREFILL_PRAGMA_UNROLL
          for (short r = 0; r < 2; ++r) {
            const short base = r * 4;
            const int row_pos = sg_row_start + int(sm) + int(r) * 8;
            const int q_pos = row_pos + pos_offset;
            const float lr = lse_row[r];
            const bool row_ok =
                (row_pos < int(p.Lq)) && !nax_sdpa_detail::f32_is_neg_inf(lr);
            PREFILL_PRAGMA_UNROLL
            for (short j = 0; j < 4; ++j) {
              const int c0 = k_start + int(sn) + int(j);
              const int c1 = c0 + int(kU);
              if (row_ok && c0 < int(p.Lk) &&
                  (p.win_left < 0 || c0 >= q_pos - p.win_left) &&
                  (p.win_right < 0 || c0 <= q_pos + p.win_right)) {
                const float qk = S0[base + j] * p.scale;
                float s = qk;
                float ds_draw = 1.0f;
                if (use_softcap) {
                  const float t =
                      metal::tanh(metal::clamp(qk / p.softcap, -10.0f, 10.0f));
                  s = t * p.softcap;
                  ds_draw = 1.0f - t * t;
                }
                dS0[base + j] =
                    metal::fast::exp2((s - lr) * kLog2E) * ds_draw;
              }
              if (row_ok && c1 < int(p.Lk) &&
                  (p.win_left < 0 || c1 >= q_pos - p.win_left) &&
                  (p.win_right < 0 || c1 <= q_pos + p.win_right)) {
                const float qk = S1[base + j] * p.scale;
                float s = qk;
                float ds_draw = 1.0f;
                if (use_softcap) {
                  const float t =
                      metal::tanh(metal::clamp(qk / p.softcap, -10.0f, 10.0f));
                  s = t * p.softcap;
                  ds_draw = 1.0f - t * t;
                }
                dS1[base + j] =
                    metal::fast::exp2((s - lr) * kLog2E) * ds_draw;
              }
            }
          }
        }
      }
      simdgroup_barrier(mem_flags::mem_none);
      {
        thread metal::vec<float, 8> dP0(0.0f);
        thread metal::vec<float, 8> dP1(0.0f);
        if (k_full) {
          nax_sdpa_detail::compute_qk_step<T, TD, Q_IN_REGS, true>(
              dP0, dP1, dO_reg, dO, do_ld, q_full, sg_valid_q, do_al4,
              Vb, v_ld, int(BK), v_al4, sc);
        } else {
          nax_sdpa_detail::compute_qk_step<T, TD, Q_IN_REGS, false>(
              dP0, dP1, dO_reg, dO, do_ld, q_full, sg_valid_q, do_al4,
              Vb, v_ld, k_valid, v_al4, sc);
        }
        PREFILL_PRAGMA_UNROLL
        for (short r = 0; r < 2; ++r) {
          const short base = r * 4;
          const float dr = D_row[r];
          PREFILL_PRAGMA_UNROLL
          for (short j = 0; j < 4; ++j) {
            const float p0 = dS0[base + j];
            const float p1 = dS1[base + j];
            dS0[base + j] = (p0 != 0.0f) ? (p0 * (dP0[base + j] - dr)) : 0.0f;
            dS1[base + j] = (p1 != 0.0f) ? (p1 * (dP1[base + j] - dr)) : 0.0f;
          }
        }
      }
    } else {
      thread metal::vec<float, 8> S0(0.0f);
      thread metal::vec<float, 8> S1(0.0f);
      thread metal::vec<float, 8> dP0(0.0f);
      thread metal::vec<float, 8> dP1(0.0f);

      if (k_full) {
        nax_sdpa_detail::compute_bwd_dq_qk_do_step<T, TD, Q_IN_REGS, true>(
            S0, S1, dP0, dP1, Q_reg, dO_reg, Q, q_ld, dO, do_ld,
            q_full, sg_valid_q, q_al4, do_al4, Kb, k_ld, Vb, v_ld,
            int(BK), k_al4, v_al4, sc);
      } else {
        nax_sdpa_detail::compute_bwd_dq_qk_do_step<T, TD, Q_IN_REGS, false>(
            S0, S1, dP0, dP1, Q_reg, dO_reg, Q, q_ld, dO, do_ld,
            q_full, sg_valid_q, q_al4, do_al4, Kb, k_ld, Vb, v_ld,
            k_valid, k_al4, v_al4, sc);
      }

      if (block_unmasked && !use_softcap) {
        PREFILL_PRAGMA_UNROLL
        for (short r = 0; r < 2; ++r) {
          const short base = r * 4;
          const float lr = lse_row[r];
          const float ll2 = lse_log2[r];
          const float dr = D_row[r];
          if (!nax_sdpa_detail::f32_is_neg_inf(lr)) {
            PREFILL_PRAGMA_UNROLL
            for (short j = 0; j < 4; ++j) {
              const float p0 = metal::fast::exp2(fma(S0[base + j], scale_log2, -ll2));
              const float p1 = metal::fast::exp2(fma(S1[base + j], scale_log2, -ll2));
              dS0[base + j] = p0 * (dP0[base + j] - dr);
              dS1[base + j] = p1 * (dP1[base + j] - dr);
            }
          }
        }
      } else {
        PREFILL_PRAGMA_UNROLL
        for (short r = 0; r < 2; ++r) {
          const short base = r * 4;
          const int row_pos = sg_row_start + int(sm) + int(r) * 8;
          const int q_pos = row_pos + pos_offset;
          const float lr = lse_row[r];
          const float dr = D_row[r];
          const bool row_ok =
              (row_pos < int(p.Lq)) && !nax_sdpa_detail::f32_is_neg_inf(lr);
          PREFILL_PRAGMA_UNROLL
          for (short j = 0; j < 4; ++j) {
            const int c0 = k_start + int(sn) + int(j);
            const int c1 = c0 + int(kU);
            float ds0_v = 0.0f;
            if (row_ok && c0 < int(p.Lk) &&
                (p.win_left < 0 || c0 >= q_pos - p.win_left) &&
                (p.win_right < 0 || c0 <= q_pos + p.win_right)) {
              const float qk = S0[base + j] * p.scale;
              float s = qk;
              float ds_draw = 1.0f;
              if (use_softcap) {
                const float t = metal::tanh(metal::clamp(qk / p.softcap, -10.0f, 10.0f));
                s = t * p.softcap;
                ds_draw = 1.0f - t * t;
              }
              const float prob = metal::fast::exp2((s - lr) * kLog2E);
              ds0_v = prob * (dP0[base + j] - dr) * ds_draw;
            }
            dS0[base + j] = ds0_v;

            float ds1_v = 0.0f;
            if (row_ok && c1 < int(p.Lk) &&
                (p.win_left < 0 || c1 >= q_pos - p.win_left) &&
                (p.win_right < 0 || c1 <= q_pos + p.win_right)) {
              const float qk = S1[base + j] * p.scale;
              float s = qk;
              float ds_draw = 1.0f;
              if (use_softcap) {
                const float t = metal::tanh(metal::clamp(qk / p.softcap, -10.0f, 10.0f));
                s = t * p.softcap;
                ds_draw = 1.0f - t * t;
              }
              const float prob = metal::fast::exp2((s - lr) * kLog2E);
              ds1_v = prob * (dP1[base + j] - dr) * ds_draw;
            }
            dS1[base + j] = ds1_v;
          }
        }
      }
    }

    simdgroup_barrier(mem_flags::mem_none);
    // dQ += dS_unscaled @ K (scale applied once in FP32 epilogue for FP16 range).
    if (k_full) {
      nax_sdpa_detail::compute_pv_step_p<float, T, TD, true>(
          dQ_frags, dS0, dS1, Kb, k_ld, int(BK), k_al4, sc);
    } else {
      nax_sdpa_detail::compute_pv_step_p<float, T, TD, false>(
          dQ_frags, dS0, dS1, Kb, k_ld, k_valid, k_al4, sc);
    }
  }

  simdgroup_barrier(mem_flags::mem_none);
  if (sg_valid_q <= 0) {
    return;
  }
  PREFILL_PRAGMA_UNROLL
  for (short id = 0; id < TD; ++id) {
    prefill_detail::store_frag16_f32<T>(
        dQ_frags[id], dQ + int(id) * int(kU), dq_ld, sc, p.scale, p.scale,
        sg_valid_q, q_full, dq_al4);
  }
}

// ---------------------------------------------------------------------------
// 4. Zero-Smem Zero-Barrier Metal 4.0 NAX FlashAttention-2 Backward: dK, dV
//    BK=64, BQ=32, WM=4 (128 threads, zero atomics, GQA-fused).
// ---------------------------------------------------------------------------
template <typename T, int BD>
[[kernel, max_total_threads_per_threadgroup(128)]] void
flash_bwd_dkv_nax(
    const device T* Q [[buffer(0)]],
    const device T* K [[buffer(1)]],
    const device T* V [[buffer(2)]],
    const device T* dO [[buffer(3)]],
    const device float* LSE [[buffer(4)]],
    const device float* D_vec [[buffer(5)]],
    device T* dK [[buffer(6)]],
    device T* dV [[buffer(7)]],
    constant FlashNaxParams& p [[buffer(8)]],
    uint simd_lane_id [[thread_index_in_simdgroup]],
    uint simd_group_id [[simdgroup_index_in_threadgroup]],
    uint3 tid [[threadgroup_position_in_grid]]) {
  constexpr short kU = 16;
  constexpr short BK = 64;
  constexpr short BQ = 32;
  constexpr short TD = BD / kU;
  constexpr bool KV_IN_REGS = (BD <= 32);

  const uint b = tid.z;
  const uint kv_h = tid.y;
  const int sg_k_start = int(tid.x) * int(BK) + int(simd_group_id) * int(kU);
  if (sg_k_start >= int(p.Lk) || kv_h >= p.H_kv || b >= p.B) {
    return;
  }

  const int sg_valid_k = metal::min(int(kU), int(p.Lk) - sg_k_start);
  const bool k_full = (sg_valid_k == int(kU));
  const uint gqa = p.H / p.H_kv;

  const ulong k_off = ulong(b) * p.k_strides[0] + ulong(kv_h) * p.k_strides[1] +
      ulong(sg_k_start) * p.k_strides[2];
  const ulong v_off = ulong(b) * p.v_strides[0] + ulong(kv_h) * p.v_strides[1] +
      ulong(sg_k_start) * p.v_strides[2];
  const ulong dk_off = ulong(b) * p.dk_strides[0] + ulong(kv_h) * p.dk_strides[1] +
      ulong(sg_k_start) * p.dk_strides[2];
  const ulong dv_off = ulong(b) * p.dv_strides[0] + ulong(kv_h) * p.dv_strides[1] +
      ulong(sg_k_start) * p.dv_strides[2];

  K += k_off;
  V += v_off;
  dK += dk_off;
  dV += dv_off;

  const int k_ld = int(p.k_strides[2]);
  const int v_ld = int(p.v_strides[2]);
  const int dk_ld = int(p.dk_strides[2]);
  const int dv_ld = int(p.dv_strides[2]);
  const int q_ld = int(p.q_strides[2]);
  const int do_ld = int(p.do_strides[2]);

  const bool k_al4 = ((k_off & 3ul) == 0ul) && ((p.k_strides[2] & 3ul) == 0ul);
  const bool v_al4 = ((v_off & 3ul) == 0ul) && ((p.v_strides[2] & 3ul) == 0ul);
  const bool dk_al4 = ((dk_off & 3ul) == 0ul) && ((p.dk_strides[2] & 3ul) == 0ul);
  const bool dv_al4 = ((dv_off & 3ul) == 0ul) && ((p.dv_strides[2] & 3ul) == 0ul);

  const short2 sc = prefill_detail::mpp_frag16_coord(ushort(simd_lane_id));
  const short sn = sc.x;
  const short sm = sc.y;

  thread metal::vec<T, 8> K_reg[KV_IN_REGS ? TD : 1];
  thread metal::vec<T, 8> V_reg[KV_IN_REGS ? TD : 1];
  if constexpr (KV_IN_REGS) {
    PREFILL_PRAGMA_UNROLL
    for (short id = 0; id < TD; ++id) {
      const int d_off = int(id) * int(kU);
      if (k_full) {
        prefill_detail::load_frag16<T>(K_reg[id], K + d_off, k_ld, sc, k_al4);
        prefill_detail::load_frag16<T>(V_reg[id], V + d_off, v_ld, sc, v_al4);
      } else {
        prefill_detail::load_frag16_rows<T>(
            K_reg[id], K + d_off, k_ld, sc, sg_valid_k, k_al4);
        prefill_detail::load_frag16_rows<T>(
            V_reg[id], V + d_off, v_ld, sc, sg_valid_k, v_al4);
      }
    }
  }

  thread metal::vec<float, 8> dK_frags[TD];
  thread metal::vec<float, 8> dV_frags[TD];
  PREFILL_PRAGMA_UNROLL
  for (short d = 0; d < TD; ++d) {
    dK_frags[d] = metal::vec<float, 8>(0.0f);
    dV_frags[d] = metal::vec<float, 8>(0.0f);
  }

  constexpr float kLog2E = 1.44269504088896340736f;
  const bool use_softcap = (p.softcap > 0.0f);
  const float scale_log2 = p.scale * kLog2E;

  const int pos_offset = p.causal_top_left ? 0 : (int(p.Lk) - int(p.Lq));
  const int sg_k_max = sg_k_start + sg_valid_k - 1;
  const int q_min =
      (p.win_right >= 0) ? metal::max(0, sg_k_start - p.win_right - pos_offset) : 0;
  const int q_max = (p.win_left >= 0)
      ? metal::min(int(p.Lq), sg_k_max + p.win_left - pos_offset + 1)
      : int(p.Lq);
  const int qb_start = q_min / int(BQ);
  const int qb_end =
      (q_max > q_min) ? ((q_max + int(BQ) - 1) / int(BQ)) : qb_start;

  const int k_row0 = sg_k_start + int(sm);
  const int k_row1 = k_row0 + 8;

  for (uint g = 0u; g < gqa; ++g) {
    const uint h = kv_h * gqa + g;
    const ulong q_head_off = ulong(b) * p.q_strides[0] + ulong(h) * p.q_strides[1];
    const ulong do_head_off = ulong(b) * p.do_strides[0] + ulong(h) * p.do_strides[1];
    const ulong lse_head_off = ulong(b) * p.lse_strides[0] + ulong(h) * p.lse_strides[1];
    const bool q_al4 =
        ((q_head_off & 3ul) == 0ul) && ((p.q_strides[2] & 3ul) == 0ul);
    const bool do_al4 =
        ((do_head_off & 3ul) == 0ul) && ((p.do_strides[2] & 3ul) == 0ul);
    const bool lse_al4 = (p.lse_strides[2] == 1ul) && ((lse_head_off & 3ul) == 0ul);

    for (int qb = qb_start; qb < qb_end; ++qb) {
      const int q_start = qb * int(BQ);
      const int q_valid = metal::min(int(p.Lq) - q_start, int(BQ));
      const bool q_full = (q_valid == int(BQ));
      const bool block_unmasked = q_full &&
          (p.win_left < 0 || sg_k_start >= (q_start + int(BQ) - 1 + pos_offset) - p.win_left) &&
          (p.win_right < 0 || sg_k_max <= (q_start + pos_offset) + p.win_right);

      const device T* Qb = Q + q_head_off + ulong(q_start) * p.q_strides[2];
      const device T* dOb = dO + do_head_off + ulong(q_start) * p.do_strides[2];

      thread metal::vec<float, 8> ST0(0.0f);
      thread metal::vec<float, 8> ST1(0.0f);
      thread metal::vec<float, 8> dPT0(0.0f);
      thread metal::vec<float, 8> dPT1(0.0f);

      if (q_full) {
        nax_sdpa_detail::compute_bwd_dkv_st_dpt_step<T, TD, KV_IN_REGS, true>(
            ST0, ST1, dPT0, dPT1, K_reg, V_reg, K, k_ld, V, v_ld,
            k_full, sg_valid_k, k_al4, v_al4, Qb, q_ld, dOb, do_ld,
            int(BQ), q_al4, do_al4, sc);
      } else {
        nax_sdpa_detail::compute_bwd_dkv_st_dpt_step<T, TD, KV_IN_REGS, false>(
            ST0, ST1, dPT0, dPT1, K_reg, V_reg, K, k_ld, V, v_ld,
            k_full, sg_valid_k, k_al4, v_al4, Qb, q_ld, dOb, do_ld,
            q_valid, q_al4, do_al4, sc);
      }

      // Load LSE & D_vec for this lane's 8 Q columns directly from L1 cache.
      float4 lv0(-INFINITY), lv1(-INFINITY), dv0(0.0f), dv1(0.0f);
      const ulong lse_q0_off = lse_head_off + ulong(q_start + int(sn)) * p.lse_strides[2];
      if (q_full && lse_al4) {
        lv0 = *reinterpret_cast<const device float4*>(LSE + lse_q0_off);
        lv1 = *reinterpret_cast<const device float4*>(LSE + lse_q0_off + 16ul);
        dv0 = *reinterpret_cast<const device float4*>(D_vec + lse_q0_off);
        dv1 = *reinterpret_cast<const device float4*>(D_vec + lse_q0_off + 16ul);
      } else {
        PREFILL_PRAGMA_UNROLL
        for (short j = 0; j < 4; ++j) {
          const int q0 = q_start + int(sn) + int(j);
          const int q1 = q0 + int(kU);
          if (q0 < int(p.Lq)) {
            const ulong off0 = lse_head_off + ulong(q0) * p.lse_strides[2];
            lv0[j] = LSE[off0];
            dv0[j] = D_vec[off0];
          }
          if (q1 < int(p.Lq)) {
            const ulong off1 = lse_head_off + ulong(q1) * p.lse_strides[2];
            lv1[j] = LSE[off1];
            dv1[j] = D_vec[off1];
          }
        }
      }

      thread metal::vec<T, 8> PT0, PT1, dST0, dST1;
      if (block_unmasked && !use_softcap) {
        const float4 lv0_l2 = lv0 * kLog2E;
        const float4 lv1_l2 = lv1 * kLog2E;
        PREFILL_PRAGMA_UNROLL
        for (short r = 0; r < 2; ++r) {
          const short base = r * 4;
          const bool k_ok = (r == 0) ? (k_row0 < int(p.Lk)) : (k_row1 < int(p.Lk));
          PREFILL_PRAGMA_UNROLL
          for (short j = 0; j < 4; ++j) {
            const float p0 = (k_ok && !nax_sdpa_detail::f32_is_neg_inf(lv0[j]))
                ? metal::fast::exp2(fma(ST0[base + j], scale_log2, -lv0_l2[j]))
                : 0.0f;
            const float p1 = (k_ok && !nax_sdpa_detail::f32_is_neg_inf(lv1[j]))
                ? metal::fast::exp2(fma(ST1[base + j], scale_log2, -lv1_l2[j]))
                : 0.0f;
            PT0[base + j] = static_cast<T>(p0);
            PT1[base + j] = static_cast<T>(p1);
            dST0[base + j] = static_cast<T>(p0 * (dPT0[base + j] - dv0[j]));
            dST1[base + j] = static_cast<T>(p1 * (dPT1[base + j] - dv1[j]));
          }
        }
      } else {
        PREFILL_PRAGMA_UNROLL
        for (short r = 0; r < 2; ++r) {
          const short base = r * 4;
          const int k_row = (r == 0) ? k_row0 : k_row1;
          const bool k_ok = (k_row < int(p.Lk));
          PREFILL_PRAGMA_UNROLL
          for (short j = 0; j < 4; ++j) {
            const int q0 = q_start + int(sn) + int(j);
            const int q1 = q0 + int(kU);
            const int q0_pos = q0 + pos_offset;
            const int q1_pos = q1 + pos_offset;

            float p0_v = 0.0f, ds0_v = 0.0f;
            if (k_ok && q0 < int(p.Lq) && !nax_sdpa_detail::f32_is_neg_inf(lv0[j]) &&
                (p.win_left < 0 || k_row >= q0_pos - p.win_left) &&
                (p.win_right < 0 || k_row <= q0_pos + p.win_right)) {
              const float qk = ST0[base + j] * p.scale;
              float s = qk;
              float ds_draw = 1.0f;
              if (use_softcap) {
                const float t = metal::tanh(metal::clamp(qk / p.softcap, -10.0f, 10.0f));
                s = t * p.softcap;
                ds_draw = 1.0f - t * t;
              }
              p0_v = metal::fast::exp2((s - lv0[j]) * kLog2E);
              ds0_v = p0_v * (dPT0[base + j] - dv0[j]) * ds_draw;
            }
            PT0[base + j] = static_cast<T>(p0_v);
            dST0[base + j] = static_cast<T>(ds0_v);

            float p1_v = 0.0f, ds1_v = 0.0f;
            if (k_ok && q1 < int(p.Lq) && !nax_sdpa_detail::f32_is_neg_inf(lv1[j]) &&
                (p.win_left < 0 || k_row >= q1_pos - p.win_left) &&
                (p.win_right < 0 || k_row <= q1_pos + p.win_right)) {
              const float qk = ST1[base + j] * p.scale;
              float s = qk;
              float ds_draw = 1.0f;
              if (use_softcap) {
                const float t = metal::tanh(metal::clamp(qk / p.softcap, -10.0f, 10.0f));
                s = t * p.softcap;
                ds_draw = 1.0f - t * t;
              }
              p1_v = metal::fast::exp2((s - lv1[j]) * kLog2E);
              ds1_v = p1_v * (dPT1[base + j] - dv1[j]) * ds_draw;
            }
            PT1[base + j] = static_cast<T>(p1_v);
            dST1[base + j] = static_cast<T>(ds1_v);
          }
        }
      }

      simdgroup_barrier(mem_flags::mem_none);
      // dV += P^T @ dO, dK += dS_unscaled^T @ Q (scale applied in epilogue).
      if (q_full) {
        nax_sdpa_detail::compute_pv_step<T, TD, true>(
            dV_frags, PT0, PT1, dOb, do_ld, int(BQ), do_al4, sc);
        nax_sdpa_detail::compute_pv_step<T, TD, true>(
            dK_frags, dST0, dST1, Qb, q_ld, int(BQ), q_al4, sc);
      } else {
        nax_sdpa_detail::compute_pv_step<T, TD, false>(
            dV_frags, PT0, PT1, dOb, do_ld, q_valid, do_al4, sc);
        nax_sdpa_detail::compute_pv_step<T, TD, false>(
            dK_frags, dST0, dST1, Qb, q_ld, q_valid, q_al4, sc);
      }
    }
  }

  simdgroup_barrier(mem_flags::mem_none);
  PREFILL_PRAGMA_UNROLL
  for (short id = 0; id < TD; ++id) {
    prefill_detail::store_frag16_f32<T>(
        dK_frags[id], dK + int(id) * int(kU), dk_ld, sc, p.scale, p.scale,
        sg_valid_k, k_full, dk_al4);
    prefill_detail::store_frag16_f32<T>(
        dV_frags[id], dV + int(id) * int(kU), dv_ld, sc, 1.0f, 1.0f,
        sg_valid_k, k_full, dv_al4);
  }
}

// ---------------------------------------------------------------------------
// 5. Head-Dim Split (WN=2, WM=2) Zero-Spill Metal 4.0 NAX Backward: dK, dV
//    For BD=128: cuts accumulator working set in half (64 vs 128 FP32 regs/thr)
//    via 8 KiB bank-conflict-free smem score/dP exchange + staged ST->dV->dPT->dK
//    execution. Zero extra FLOPs, zero atomics, GQA-fused, uniform barriers.
// ---------------------------------------------------------------------------
template <typename T, int BD>
[[kernel, max_total_threads_per_threadgroup(128)]] void
flash_bwd_dkv_nax_dsplit(
    const device T* Q [[buffer(0)]],
    const device T* K [[buffer(1)]],
    const device T* V [[buffer(2)]],
    const device T* dO [[buffer(3)]],
    const device float* LSE [[buffer(4)]],
    const device float* D_vec [[buffer(5)]],
    device T* dK [[buffer(6)]],
    device T* dV [[buffer(7)]],
    constant FlashNaxParams& p [[buffer(8)]],
    uint simd_lane_id [[thread_index_in_simdgroup]],
    uint simd_group_id [[simdgroup_index_in_threadgroup]],
    uint3 tid [[threadgroup_position_in_grid]]) {
  constexpr short kU = 16;
  constexpr short BK = 32;
  constexpr short BQ = 32;
  constexpr short TDh = (BD / kU) / 2;
  constexpr int BDh = BD / 2;

  const uint b = tid.z;
  const uint kv_h = tid.y;
  const int block_k_start = int(tid.x) * int(BK);
  if (block_k_start >= int(p.Lk) || kv_h >= p.H_kv || b >= p.B) {
    return;
  }

  const uint row_group = simd_group_id >> 1u;
  const uint d_half = simd_group_id & 1u;
  const uint peer_half = d_half ^ 1u;
  const int d_base = int(d_half) * BDh;

  const int sg_k_start = block_k_start + int(row_group) * int(kU);
  const int sg_valid_k = metal::max(0, metal::min(int(kU), int(p.Lk) - sg_k_start));
  const bool k_full = (sg_valid_k == int(kU));
  const int safe_k_start = (sg_valid_k > 0) ? sg_k_start : block_k_start;
  const uint gqa = p.H / p.H_kv;

  const ulong k_off = ulong(b) * p.k_strides[0] + ulong(kv_h) * p.k_strides[1] +
      ulong(safe_k_start) * p.k_strides[2] + ulong(d_base);
  const ulong v_off = ulong(b) * p.v_strides[0] + ulong(kv_h) * p.v_strides[1] +
      ulong(safe_k_start) * p.v_strides[2] + ulong(d_base);
  const ulong dk_off = ulong(b) * p.dk_strides[0] + ulong(kv_h) * p.dk_strides[1] +
      ulong(safe_k_start) * p.dk_strides[2] + ulong(d_base);
  const ulong dv_off = ulong(b) * p.dv_strides[0] + ulong(kv_h) * p.dv_strides[1] +
      ulong(safe_k_start) * p.dv_strides[2] + ulong(d_base);

  const device T* K_sg = K + k_off;
  const device T* V_sg = V + v_off;
  device T* dK_sg = dK + dk_off;
  device T* dV_sg = dV + dv_off;

  const int k_ld = int(p.k_strides[2]);
  const int v_ld = int(p.v_strides[2]);
  const int dk_ld = int(p.dk_strides[2]);
  const int dv_ld = int(p.dv_strides[2]);
  const int q_ld = int(p.q_strides[2]);
  const int do_ld = int(p.do_strides[2]);

  const bool k_al4 = ((k_off & 3ul) == 0ul) && ((p.k_strides[2] & 3ul) == 0ul);
  const bool v_al4 = ((v_off & 3ul) == 0ul) && ((p.v_strides[2] & 3ul) == 0ul);
  const bool dk_al4 = ((dk_off & 3ul) == 0ul) && ((p.dk_strides[2] & 3ul) == 0ul);
  const bool dv_al4 = ((dv_off & 3ul) == 0ul) && ((p.dv_strides[2] & 3ul) == 0ul);

  const short2 sc = prefill_detail::mpp_frag16_coord(ushort(simd_lane_id));
  const short sn = sc.x;
  const short sm = sc.y;

  // Double-buffered 16 KiB bank-conflict-free partial score/dP exchange across
  // the 2 D-halves: cuts TG barriers in half (2 per Q-block instead of 4).
  threadgroup float xchg_s[2][2][16][32];
  threadgroup float xchg_dp[2][2][16][32];

  thread metal::vec<float, 8> dK_frags[TDh];
  thread metal::vec<float, 8> dV_frags[TDh];
  PREFILL_PRAGMA_UNROLL
  for (short d = 0; d < TDh; ++d) {
    dK_frags[d] = metal::vec<float, 8>(0.0f);
    dV_frags[d] = metal::vec<float, 8>(0.0f);
  }

  constexpr float kLog2E = 1.44269504088896340736f;
  const float scale_log2 = p.scale * kLog2E;

  // Threadgroup-uniform Q-block range so every simdgroup hits barriers together.
  const int pos_offset = p.causal_top_left ? 0 : (int(p.Lk) - int(p.Lq));
  const int block_k_max = metal::min(int(p.Lk), block_k_start + int(BK)) - 1;
  const int q_min =
      (p.win_right >= 0) ? metal::max(0, block_k_start - p.win_right - pos_offset) : 0;
  const int q_max = (p.win_left >= 0)
      ? metal::min(int(p.Lq), block_k_max + p.win_left - pos_offset + 1)
      : int(p.Lq);
  const int qb_start = q_min / int(BQ);
  const int qb_end =
      (q_max > q_min) ? ((q_max + int(BQ) - 1) / int(BQ)) : qb_start;

  const int k_row0 = sg_k_start + int(sm);
  const int k_row1 = k_row0 + 8;
  const int sg_k_max = sg_k_start + metal::max(0, sg_valid_k - 1);

  thread metal::vec<T, 8> dummy_reg[1];

  for (uint g = 0u; g < gqa; ++g) {
    const uint h = kv_h * gqa + g;
    const ulong q_head_off = ulong(b) * p.q_strides[0] + ulong(h) * p.q_strides[1] + ulong(d_base);
    const ulong do_head_off = ulong(b) * p.do_strides[0] + ulong(h) * p.do_strides[1] + ulong(d_base);
    const ulong lse_head_off = ulong(b) * p.lse_strides[0] + ulong(h) * p.lse_strides[1];
    const bool q_al4 =
        ((q_head_off & 3ul) == 0ul) && ((p.q_strides[2] & 3ul) == 0ul);
    const bool do_al4 =
        ((do_head_off & 3ul) == 0ul) && ((p.do_strides[2] & 3ul) == 0ul);
    const bool lse_al4 = (p.lse_strides[2] == 1ul) && ((lse_head_off & 3ul) == 0ul);

    for (int qb = qb_start; qb < qb_end; ++qb) {
      const int q_start = qb * int(BQ);
      const int q_valid = metal::min(int(p.Lq) - q_start, int(BQ));
      const bool q_full = (q_valid == int(BQ));
      const bool block_unmasked = q_full && k_full &&
          (p.win_left < 0 || sg_k_start >= (q_start + int(BQ) - 1 + pos_offset) - p.win_left) &&
          (p.win_right < 0 || sg_k_max <= (q_start + pos_offset) + p.win_right);

      const device T* Qb = Q + q_head_off + ulong(q_start) * p.q_strides[2];
      const device T* dOb = dO + do_head_off + ulong(q_start) * p.do_strides[2];

      // Stage 1: Partial S^T = K_half @ Q_half^T -> reduce across WN=2 -> PT
      thread metal::vec<T, 8> PT0, PT1;
      {
        thread metal::vec<float, 8> ST0(0.0f);
        thread metal::vec<float, 8> ST1(0.0f);
        if (q_full) {
          nax_sdpa_detail::compute_qk_step<T, TDh, false, true>(
              ST0, ST1, dummy_reg, K_sg, k_ld, k_full, sg_valid_k, k_al4,
              Qb, q_ld, int(BQ), q_al4, sc);
        } else {
          nax_sdpa_detail::compute_qk_step<T, TDh, false, false>(
              ST0, ST1, dummy_reg, K_sg, k_ld, k_full, sg_valid_k, k_al4,
              Qb, q_ld, q_valid, q_al4, sc);
        }
        PREFILL_PRAGMA_UNROLL
        for (short i = 0; i < 8; ++i) {
          xchg_s[row_group][d_half][i][simd_lane_id] = ST0[i];
          xchg_s[row_group][d_half][8 + i][simd_lane_id] = ST1[i];
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        PREFILL_PRAGMA_UNROLL
        for (short i = 0; i < 8; ++i) {
          ST0[i] += xchg_s[row_group][peer_half][i][simd_lane_id];
          ST1[i] += xchg_s[row_group][peer_half][8 + i][simd_lane_id];
        }

        float4 lv0(-INFINITY), lv1(-INFINITY);
        const ulong lse_q0_off =
            lse_head_off + ulong(q_start + int(sn)) * p.lse_strides[2];
        if (q_full && lse_al4) {
          lv0 = *reinterpret_cast<const device float4*>(LSE + lse_q0_off);
          lv1 = *reinterpret_cast<const device float4*>(LSE + lse_q0_off + 16ul);
        } else {
          PREFILL_PRAGMA_UNROLL
          for (short j = 0; j < 4; ++j) {
            const int q0 = q_start + int(sn) + int(j);
            const int q1 = q0 + int(kU);
            if (q0 < int(p.Lq)) {
              lv0[j] = LSE[lse_head_off + ulong(q0) * p.lse_strides[2]];
            }
            if (q1 < int(p.Lq)) {
              lv1[j] = LSE[lse_head_off + ulong(q1) * p.lse_strides[2]];
            }
          }
        }

        if (block_unmasked) {
          const float4 lv0_l2 = lv0 * kLog2E;
          const float4 lv1_l2 = lv1 * kLog2E;
          PREFILL_PRAGMA_UNROLL
          for (short r = 0; r < 2; ++r) {
            const short base = r * 4;
            PREFILL_PRAGMA_UNROLL
            for (short j = 0; j < 4; ++j) {
              const float p0 = !nax_sdpa_detail::f32_is_neg_inf(lv0[j])
                  ? metal::fast::exp2(fma(ST0[base + j], scale_log2, -lv0_l2[j]))
                  : 0.0f;
              const float p1 = !nax_sdpa_detail::f32_is_neg_inf(lv1[j])
                  ? metal::fast::exp2(fma(ST1[base + j], scale_log2, -lv1_l2[j]))
                  : 0.0f;
              PT0[base + j] = static_cast<T>(p0);
              PT1[base + j] = static_cast<T>(p1);
            }
          }
        } else {
          PREFILL_PRAGMA_UNROLL
          for (short r = 0; r < 2; ++r) {
            const short base = r * 4;
            const int k_row = (r == 0) ? k_row0 : k_row1;
            const bool k_ok = (k_row < int(p.Lk));
            PREFILL_PRAGMA_UNROLL
            for (short j = 0; j < 4; ++j) {
              const int q0 = q_start + int(sn) + int(j);
              const int q1 = q0 + int(kU);
              const int q0_pos = q0 + pos_offset;
              const int q1_pos = q1 + pos_offset;
              float p0_v = 0.0f;
              if (k_ok && q0 < int(p.Lq) && !nax_sdpa_detail::f32_is_neg_inf(lv0[j]) &&
                  (p.win_left < 0 || k_row >= q0_pos - p.win_left) &&
                  (p.win_right < 0 || k_row <= q0_pos + p.win_right)) {
                p0_v = metal::fast::exp2(fma(ST0[base + j], scale_log2, -lv0[j] * kLog2E));
              }
              PT0[base + j] = static_cast<T>(p0_v);

              float p1_v = 0.0f;
              if (k_ok && q1 < int(p.Lq) && !nax_sdpa_detail::f32_is_neg_inf(lv1[j]) &&
                  (p.win_left < 0 || k_row >= q1_pos - p.win_left) &&
                  (p.win_right < 0 || k_row <= q1_pos + p.win_right)) {
                p1_v = metal::fast::exp2(fma(ST1[base + j], scale_log2, -lv1[j] * kLog2E));
              }
              PT1[base + j] = static_cast<T>(p1_v);
            }
          }
        }
      }

      // Stage 2: dV_half += P^T @ dO_half
      simdgroup_barrier(mem_flags::mem_none);
      if (q_full) {
        nax_sdpa_detail::compute_pv_step<T, TDh, true>(
            dV_frags, PT0, PT1, dOb, do_ld, int(BQ), do_al4, sc);
      } else {
        nax_sdpa_detail::compute_pv_step<T, TDh, false>(
            dV_frags, PT0, PT1, dOb, do_ld, q_valid, do_al4, sc);
      }

      // Stage 3: Partial dP^T = V_half @ dO_half^T -> reduce across WN=2 -> dST
      // (xchg_dp is disjoint from xchg_s and was last read before Stage 1's
      // barrier, so zero pre-Stage-3 barrier is needed).
      thread metal::vec<float, 8> dST0, dST1;
      {
        thread metal::vec<float, 8> dPT0(0.0f);
        thread metal::vec<float, 8> dPT1(0.0f);
        if (q_full) {
          nax_sdpa_detail::compute_qk_step<T, TDh, false, true>(
              dPT0, dPT1, dummy_reg, V_sg, v_ld, k_full, sg_valid_k, v_al4,
              dOb, do_ld, int(BQ), do_al4, sc);
        } else {
          nax_sdpa_detail::compute_qk_step<T, TDh, false, false>(
              dPT0, dPT1, dummy_reg, V_sg, v_ld, k_full, sg_valid_k, v_al4,
              dOb, do_ld, q_valid, do_al4, sc);
        }
        PREFILL_PRAGMA_UNROLL
        for (short i = 0; i < 8; ++i) {
          xchg_dp[row_group][d_half][i][simd_lane_id] = dPT0[i];
          xchg_dp[row_group][d_half][8 + i][simd_lane_id] = dPT1[i];
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        PREFILL_PRAGMA_UNROLL
        for (short i = 0; i < 8; ++i) {
          dPT0[i] += xchg_dp[row_group][peer_half][i][simd_lane_id];
          dPT1[i] += xchg_dp[row_group][peer_half][8 + i][simd_lane_id];
        }

        float4 dv0(0.0f), dv1(0.0f);
        const ulong lse_q0_off =
            lse_head_off + ulong(q_start + int(sn)) * p.lse_strides[2];
        if (q_full && lse_al4) {
          dv0 = *reinterpret_cast<const device float4*>(D_vec + lse_q0_off);
          dv1 = *reinterpret_cast<const device float4*>(D_vec + lse_q0_off + 16ul);
        } else {
          PREFILL_PRAGMA_UNROLL
          for (short j = 0; j < 4; ++j) {
            const int q0 = q_start + int(sn) + int(j);
            const int q1 = q0 + int(kU);
            if (q0 < int(p.Lq)) {
              dv0[j] = D_vec[lse_head_off + ulong(q0) * p.lse_strides[2]];
            }
            if (q1 < int(p.Lq)) {
              dv1[j] = D_vec[lse_head_off + ulong(q1) * p.lse_strides[2]];
            }
          }
        }

        PREFILL_PRAGMA_UNROLL
        for (short r = 0; r < 2; ++r) {
          const short base = r * 4;
          PREFILL_PRAGMA_UNROLL
          for (short j = 0; j < 4; ++j) {
            const float p0 = float(PT0[base + j]);
            const float p1 = float(PT1[base + j]);
            dST0[base + j] = (p0 != 0.0f) ? (p0 * (dPT0[base + j] - dv0[j])) : 0.0f;
            dST1[base + j] = (p1 != 0.0f) ? (p1 * (dPT1[base + j] - dv1[j])) : 0.0f;
          }
        }
      }

      // Stage 4: dK_half += dS_unscaled^T @ Q_half (zero post-loop barrier
      // needed because xchg_s was last read before Stage 3's barrier).
      simdgroup_barrier(mem_flags::mem_none);
      if (q_full) {
        nax_sdpa_detail::compute_pv_step_p<float, T, TDh, true>(
            dK_frags, dST0, dST1, Qb, q_ld, int(BQ), q_al4, sc);
      } else {
        nax_sdpa_detail::compute_pv_step_p<float, T, TDh, false>(
            dK_frags, dST0, dST1, Qb, q_ld, q_valid, q_al4, sc);
      }
    }
  }

  simdgroup_barrier(mem_flags::mem_none);
  if (sg_valid_k > 0) {
    PREFILL_PRAGMA_UNROLL
    for (short id = 0; id < TDh; ++id) {
      prefill_detail::store_frag16_f32<T>(
          dK_frags[id], dK_sg + int(id) * int(kU), dk_ld, sc, p.scale, p.scale,
          sg_valid_k, k_full, dk_al4);
      prefill_detail::store_frag16_f32<T>(
          dV_frags[id], dV_sg + int(id) * int(kU), dv_ld, sc, 1.0f, 1.0f,
          sg_valid_k, k_full, dv_al4);
    }
  }
}

#define INSTANTIATE_PREFILL_NAX_V2(TNAME, DTYPE, DIM)                          \
  template [[host_name("prefill_nax_v2_" #TNAME "_bd" #DIM "_dc0")]]           \
  kernel void prefill_nax_v2<DTYPE, DIM, false, false>(                        \
      const device DTYPE* Q [[buffer(0)]],                                     \
      const device DTYPE* K [[buffer(1)]],                                     \
      const device DTYPE* V [[buffer(2)]],                                     \
      device DTYPE* O [[buffer(3)]],                                           \
      const constant PrefillAttnParams* params [[buffer(4)]],                  \
      uint simd_lane_id [[thread_index_in_simdgroup]],                         \
      uint simd_group_id [[simdgroup_index_in_threadgroup]],                   \
      uint3 tid [[threadgroup_position_in_grid]],                              \
      uint3 tpg [[threadgroups_per_grid]]);                                    \
  template [[host_name("prefill_nax_v2_" #TNAME "_bd" #DIM "_dc1")]]           \
  kernel void prefill_nax_v2<DTYPE, DIM, true, false>(                         \
      const device DTYPE* Q [[buffer(0)]],                                     \
      const device DTYPE* K [[buffer(1)]],                                     \
      const device DTYPE* V [[buffer(2)]],                                     \
      device DTYPE* O [[buffer(3)]],                                           \
      const constant PrefillAttnParams* params [[buffer(4)]],                  \
      uint simd_lane_id [[thread_index_in_simdgroup]],                         \
      uint simd_group_id [[simdgroup_index_in_threadgroup]],                   \
      uint3 tid [[threadgroup_position_in_grid]],                              \
      uint3 tpg [[threadgroups_per_grid]]);                                    \
  template [[host_name("prefill_nax_v2_" #TNAME "_bd" #DIM "_dc0_al1")]]       \
  kernel void prefill_nax_v2<DTYPE, DIM, false, true>(                         \
      const device DTYPE* Q [[buffer(0)]],                                     \
      const device DTYPE* K [[buffer(1)]],                                     \
      const device DTYPE* V [[buffer(2)]],                                     \
      device DTYPE* O [[buffer(3)]],                                           \
      const constant PrefillAttnParams* params [[buffer(4)]],                  \
      uint simd_lane_id [[thread_index_in_simdgroup]],                         \
      uint simd_group_id [[simdgroup_index_in_threadgroup]],                   \
      uint3 tid [[threadgroup_position_in_grid]],                              \
      uint3 tpg [[threadgroups_per_grid]]);                                    \
  template [[host_name("prefill_nax_v2_" #TNAME "_bd" #DIM "_dc1_al1")]]       \
  kernel void prefill_nax_v2<DTYPE, DIM, true, true>(                          \
      const device DTYPE* Q [[buffer(0)]],                                     \
      const device DTYPE* K [[buffer(1)]],                                     \
      const device DTYPE* V [[buffer(2)]],                                     \
      device DTYPE* O [[buffer(3)]],                                           \
      const constant PrefillAttnParams* params [[buffer(4)]],                  \
      uint simd_lane_id [[thread_index_in_simdgroup]],                         \
      uint simd_group_id [[simdgroup_index_in_threadgroup]],                   \
      uint3 tid [[threadgroup_position_in_grid]],                              \
      uint3 tpg [[threadgroups_per_grid]]);

#define INSTANTIATE_FLASH_NAX_BWD(DTYPE, DIM)                                  \
  template [[host_name("flash_fwd_lse_nax_" #DTYPE "_d" #DIM)]] kernel void    \
  flash_fwd_lse_nax<DTYPE, DIM, false>(                                        \
      const device DTYPE* Q [[buffer(0)]],                                     \
      const device DTYPE* K [[buffer(1)]],                                     \
      const device DTYPE* V [[buffer(2)]],                                     \
      device DTYPE* O_or_dO [[buffer(3)]],                                     \
      device float* LSE [[buffer(4)]],                                         \
      device float* D_vec [[buffer(5)]],                                       \
      constant FlashNaxParams& p [[buffer(6)]],                                \
      uint simd_lane_id [[thread_index_in_simdgroup]],                         \
      uint simd_group_id [[simdgroup_index_in_threadgroup]],                   \
      uint3 tid [[threadgroup_position_in_grid]],                              \
      uint3 tpg [[threadgroups_per_grid]]);                                    \
  template [[host_name("flash_fwd_lse_d_nax_" #DTYPE "_d" #DIM)]] kernel void  \
  flash_fwd_lse_nax<DTYPE, DIM, true>(                                         \
      const device DTYPE* Q [[buffer(0)]],                                     \
      const device DTYPE* K [[buffer(1)]],                                     \
      const device DTYPE* V [[buffer(2)]],                                     \
      device DTYPE* O_or_dO [[buffer(3)]],                                     \
      device float* LSE [[buffer(4)]],                                         \
      device float* D_vec [[buffer(5)]],                                       \
      constant FlashNaxParams& p [[buffer(6)]],                                \
      uint simd_lane_id [[thread_index_in_simdgroup]],                         \
      uint simd_group_id [[simdgroup_index_in_threadgroup]],                   \
      uint3 tid [[threadgroup_position_in_grid]],                              \
      uint3 tpg [[threadgroups_per_grid]]);                                    \
  template [[host_name("flash_bwd_dq_nax_" #DTYPE "_d" #DIM)]] kernel void     \
  flash_bwd_dq_nax<DTYPE, DIM>(                                                \
      const device DTYPE* Q [[buffer(0)]],                                     \
      const device DTYPE* K [[buffer(1)]],                                     \
      const device DTYPE* V [[buffer(2)]],                                     \
      const device DTYPE* dO [[buffer(3)]],                                    \
      const device float* LSE [[buffer(4)]],                                   \
      const device float* D_vec [[buffer(5)]],                                 \
      device DTYPE* dQ [[buffer(6)]],                                          \
      constant FlashNaxParams& p [[buffer(7)]],                                \
      uint simd_lane_id [[thread_index_in_simdgroup]],                         \
      uint simd_group_id [[simdgroup_index_in_threadgroup]],                   \
      uint3 tid [[threadgroup_position_in_grid]],                              \
      uint3 tpg [[threadgroups_per_grid]]);                                    \
  template [[host_name("flash_bwd_dkv_nax_" #DTYPE "_d" #DIM)]] kernel void    \
  flash_bwd_dkv_nax<DTYPE, DIM>(                                               \
      const device DTYPE* Q [[buffer(0)]],                                     \
      const device DTYPE* K [[buffer(1)]],                                     \
      const device DTYPE* V [[buffer(2)]],                                     \
      const device DTYPE* dO [[buffer(3)]],                                    \
      const device float* LSE [[buffer(4)]],                                   \
      const device float* D_vec [[buffer(5)]],                                 \
      device DTYPE* dK [[buffer(6)]],                                          \
      device DTYPE* dV [[buffer(7)]],                                          \
      constant FlashNaxParams& p [[buffer(8)]],                                \
      uint simd_lane_id [[thread_index_in_simdgroup]],                         \
      uint simd_group_id [[simdgroup_index_in_threadgroup]],                   \
      uint3 tid [[threadgroup_position_in_grid]]);

#define INSTANTIATE_FLASH_NAX_DKV_DSPLIT(DTYPE)                                \
  template [[host_name("flash_bwd_dkv_nax_dsplit_" #DTYPE "_d128")]]           \
  kernel void flash_bwd_dkv_nax_dsplit<DTYPE, 128>(                            \
      const device DTYPE* Q [[buffer(0)]],                                     \
      const device DTYPE* K [[buffer(1)]],                                     \
      const device DTYPE* V [[buffer(2)]],                                     \
      const device DTYPE* dO [[buffer(3)]],                                    \
      const device float* LSE [[buffer(4)]],                                   \
      const device float* D_vec [[buffer(5)]],                                 \
      device DTYPE* dK [[buffer(6)]],                                          \
      device DTYPE* dV [[buffer(7)]],                                          \
      constant FlashNaxParams& p [[buffer(8)]],                                \
      uint simd_lane_id [[thread_index_in_simdgroup]],                         \
      uint simd_group_id [[simdgroup_index_in_threadgroup]],                   \
      uint3 tid [[threadgroup_position_in_grid]]);

#define INSTANTIATE_NAX_ALL_DIMS(TNAME, DTYPE) \
  INSTANTIATE_PREFILL_NAX_V2(TNAME, DTYPE, 32) \
  INSTANTIATE_PREFILL_NAX_V2(TNAME, DTYPE, 64) \
  INSTANTIATE_PREFILL_NAX_V2(TNAME, DTYPE, 96) \
  INSTANTIATE_PREFILL_NAX_V2(TNAME, DTYPE, 128) \
  INSTANTIATE_FLASH_NAX_BWD(DTYPE, 32) \
  INSTANTIATE_FLASH_NAX_BWD(DTYPE, 64) \
  INSTANTIATE_FLASH_NAX_BWD(DTYPE, 96) \
  INSTANTIATE_FLASH_NAX_BWD(DTYPE, 128) \
  INSTANTIATE_FLASH_NAX_DKV_DSPLIT(DTYPE)

INSTANTIATE_NAX_ALL_DIMS(float32, float)
INSTANTIATE_NAX_ALL_DIMS(float16, half)
INSTANTIATE_NAX_ALL_DIMS(bfloat16, bfloat)

template [[host_name("prefill_nax_v2_wm8_float32_bd64_dc0")]]
kernel void prefill_nax_v2_wm8_bd64<float, false>(
    const device float* Q [[buffer(0)]],
    const device float* K [[buffer(1)]],
    const device float* V [[buffer(2)]],
    device float* O [[buffer(3)]],
    const constant PrefillAttnParams* params [[buffer(4)]],
    uint simd_lane_id [[thread_index_in_simdgroup]],
    uint simd_group_id [[simdgroup_index_in_threadgroup]],
    uint3 tid [[threadgroup_position_in_grid]]);

template [[host_name("prefill_nax_v2_wm8_float32_bd64_dc0_al1")]]
kernel void prefill_nax_v2_wm8_bd64<float, true>(
    const device float* Q [[buffer(0)]],
    const device float* K [[buffer(1)]],
    const device float* V [[buffer(2)]],
    device float* O [[buffer(3)]],
    const constant PrefillAttnParams* params [[buffer(4)]],
    uint simd_lane_id [[thread_index_in_simdgroup]],
    uint simd_group_id [[simdgroup_index_in_threadgroup]],
    uint3 tid [[threadgroup_position_in_grid]]);

#endif // TP_PREFILL_HAS_MPP
