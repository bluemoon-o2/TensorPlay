"""Production Paged-KV + W4A16 Quantized Full Transformer Layer & Multi-Layer Megakernels.

Extends Stax Gen-3's full Transformer megakernel to production serving layouts:
1. ``PersistentDecodeTransformerLayer_PagedW4A16``: Single-launch 14-operator
   GQA Transformer Decoder Layer with **Paged KV Cache**
   (``k_cache[num_pages, page_size, Hkv, D]`` indexed via ``block_table``) and
   **W4A16 INT4 group-128** quantized QKV, O, Gate/Up, and Down projections.
2. ``PersistentMultiLayerTransformer``: Chains ``NUM_LAYERS`` full BF16
   Transformer Decoder Layers (each with RMSNorm1, QKV+RoPE, in-place KV cache
   scatter, Split-KV GQA Attention, O-proj+Res1, RMSNorm2, SwiGLU+Down+Res2)
   inside **ONE SINGLE GPU LAUNCH** using L2-hot ping-pong residual buffers.
"""

from __future__ import annotations

import math
from typing import Any

import tensorplay as tp

from ..memory_plan import SharedScratchArena, align_up, get_shared_scratch_arena
from ..runtime import triton_compat
from ..target_registry import TargetSpec, detect_active_target
from .megakernel_codegen import (
    _admit_and_launch_persistent_kernel,
    _default_num_warps,
    _grid_barrier,
    _select_safe_resident_ctas,
)
from .transformer_megakernel import TransformerLayerConfig


if triton_compat.triton is not None:
    import triton
    import triton.language as tl

    @triton.jit
    def _persistent_decode_transformer_paged_w4a16_kernel(
        x_ptr,
        norm1_w_ptr,
        w_qkv_q_ptr,
        w_qkv_s_ptr,
        cos_ptr,
        sin_ptr,
        k_cache_ptr,
        v_cache_ptr,
        block_table_ptr,
        w_o_q_ptr,
        w_o_s_ptr,
        norm2_w_ptr,
        w_gu_q_ptr,
        w_gu_s_ptr,
        w_dn_q_ptr,
        w_dn_s_ptr,
        q_buf_ptr,
        attn_out_ptr,
        x_mid_ptr,
        mlp_hidden_ptr,
        split_m_ptr,
        split_l_ptr,
        split_o_ptr,
        out_ptr,
        arrived_ptr,
        phase_ptr,
        pos,
        eps,
        sm_scale,
        stride_kc_p,
        stride_kc_t,
        stride_kc_h,
        stride_vc_p,
        stride_vc_t,
        stride_vc_h,
        H: tl.constexpr,
        HQ: tl.constexpr,
        HKV: tl.constexpr,
        HEAD_DIM: tl.constexpr,
        I: tl.constexpr,
        GROUP_SIZE: tl.constexpr,
        PAGE_SIZE: tl.constexpr,
        NUM_CTAS: tl.constexpr,
        KV_SPLITS: tl.constexpr,
        BLOCK_P_QKV: tl.constexpr,
        BLOCK_N_O: tl.constexpr,
        BLOCK_N_GU: tl.constexpr,
        BLOCK_N_DN: tl.constexpr,
        NUM_GROUPS_PER_STEP: tl.constexpr,
        BLOCK_T: tl.constexpr,
    ):
        """Single-launch W4A16 + Paged-KV full 14-op GQA Transformer Decoder Layer."""
        pid = tl.program_id(0)
        HALF_D: tl.constexpr = HEAD_DIM // 2
        Q_DIM: tl.constexpr = HQ * HEAD_DIM
        GQA_GROUP: tl.constexpr = HQ // HKV

        HALF_H: tl.constexpr = H // 2
        HALF_Q: tl.constexpr = Q_DIM // 2
        HALF_I: tl.constexpr = I // 2
        G_H: tl.constexpr = H // GROUP_SIZE
        G_Q: tl.constexpr = Q_DIM // GROUP_SIZE
        G_I: tl.constexpr = I // GROUP_SIZE
        HALF_G: tl.constexpr = GROUP_SIZE // 2
        STEP_G: tl.constexpr = NUM_GROUPS_PER_STEP
        STEP_HALF: tl.constexpr = STEP_G * HALF_G
        STEP_FULL: tl.constexpr = STEP_G * GROUP_SIZE

        local_idx = tl.arange(0, STEP_HALF)
        local_g = local_idx // HALF_G
        local_j = local_idx % HALF_G
        lo_delta = local_g * GROUP_SIZE + local_j
        hi_delta = lo_delta + HALF_G

        # =====================================================================
        # Phase 1: In-register RMSNorm1 + W4A16 Paired-RoPE QKV + Paged KV write
        # =====================================================================
        sq_acc1 = tl.zeros((STEP_FULL,), dtype=tl.float32)
        for k0 in range(0, H, STEP_FULL):
            offs_k = tl.max_contiguous(
                tl.multiple_of(k0 + tl.arange(0, STEP_FULL), STEP_FULL), STEP_FULL
            )
            mk = offs_k < H
            xv = tl.load(x_ptr + offs_k, mask=mk, other=0.0).to(tl.float32)
            sq_acc1 += xv * xv
        inv_rms1 = tl.rsqrt(tl.sum(sq_acc1, axis=0) / H + eps)

        total_pairs: tl.constexpr = (HQ + 2 * HKV) * HALF_D
        q_pairs: tl.constexpr = HQ * HALF_D
        qk_pairs: tl.constexpr = (HQ + HKV) * HALF_D
        num_qkv_tiles = tl.cdiv(total_pairs, BLOCK_P_QKV)

        cur_page_idx = pos // PAGE_SIZE
        cur_page_off = pos % PAGE_SIZE
        cur_phys_page = tl.load(block_table_ptr + cur_page_idx)

        tile_id = pid
        while tile_id < num_qkv_tiles:
            p_offs = tile_id * BLOCK_P_QKV + tl.arange(0, BLOCK_P_QKV)
            mask_p = p_offs < total_pairs
            head_idx = p_offs // HALF_D
            d_idx = p_offs % HALF_D
            row0 = head_idx * HEAD_DIM + d_idx
            row1 = row0 + HALF_D

            acc0_2d = tl.zeros((BLOCK_P_QKV, STEP_HALF), dtype=tl.float32)
            acc1_2d = tl.zeros((BLOCK_P_QKV, STEP_HALF), dtype=tl.float32)

            for g0 in range(0, G_H, STEP_G):
                kp_offs = tl.max_contiguous(
                    tl.multiple_of(g0 * HALF_G + local_idx, STEP_HALF), STEP_HALF
                )
                mkp = kp_offs < HALF_H
                g_offs = g0 + local_g
                k_lo = g0 * GROUP_SIZE + lo_delta
                k_hi = g0 * GROUP_SIZE + hi_delta

                x_lo = tl.load(x_ptr + k_lo, mask=mkp, other=0.0).to(tl.float32)
                x_hi = tl.load(x_ptr + k_hi, mask=mkp, other=0.0).to(tl.float32)
                rw_lo = tl.load(norm1_w_ptr + k_lo, mask=mkp, other=0.0).to(tl.float32)
                rw_hi = tl.load(norm1_w_ptr + k_hi, mask=mkp, other=0.0).to(tl.float32)
                xn_lo = x_lo * inv_rms1 * rw_lo
                xn_hi = x_hi * inv_rms1 * rw_hi

                m2 = mask_p[:, None] & mkp[None, :]
                p0 = tl.load(
                    w_qkv_q_ptr + row0[:, None] * HALF_H + kp_offs[None, :],
                    mask=m2,
                    other=0,
                    eviction_policy="evict_first",
                ).to(tl.int32)
                p1 = tl.load(
                    w_qkv_q_ptr + row1[:, None] * HALF_H + kp_offs[None, :],
                    mask=m2,
                    other=0,
                    eviction_policy="evict_first",
                ).to(tl.int32)
                s0 = tl.load(
                    w_qkv_s_ptr + row0[:, None] * G_H + g_offs[None, :],
                    mask=m2,
                    other=0.0,
                    eviction_policy="evict_first",
                ).to(tl.float32)
                s1 = tl.load(
                    w_qkv_s_ptr + row1[:, None] * G_H + g_offs[None, :],
                    mask=m2,
                    other=0.0,
                    eviction_policy="evict_first",
                ).to(tl.float32)

                acc0_2d += (
                    ((p0 & 0x0F) - 8).to(tl.float32) * xn_lo[None, :]
                    + (((p0 >> 4) & 0x0F) - 8).to(tl.float32) * xn_hi[None, :]
                ) * s0
                acc1_2d += (
                    ((p1 & 0x0F) - 8).to(tl.float32) * xn_lo[None, :]
                    + (((p1 >> 4) & 0x0F) - 8).to(tl.float32) * xn_hi[None, :]
                ) * s1

            v0 = tl.sum(acc0_2d, axis=1)
            v1 = tl.sum(acc1_2d, axis=1)

            c_val = tl.load(cos_ptr + d_idx, mask=mask_p, other=1.0).to(tl.float32)
            s_val = tl.load(sin_ptr + d_idx, mask=mask_p, other=0.0).to(tl.float32)
            is_qk = p_offs < qk_pairs
            o0 = tl.where(is_qk, v0 * c_val - v1 * s_val, v0)
            o1 = tl.where(is_qk, v1 * c_val + v0 * s_val, v1)

            is_q = mask_p & (p_offs < q_pairs)
            is_k = mask_p & (p_offs >= q_pairs) & (p_offs < qk_pairs)
            is_v = mask_p & (p_offs >= qk_pairs)

            tl.store(q_buf_ptr + row0, o0.to(tl.bfloat16), mask=is_q)
            tl.store(q_buf_ptr + row1, o1.to(tl.bfloat16), mask=is_q)

            k_head = head_idx - HQ
            k_base = cur_phys_page * stride_kc_p + cur_page_off * stride_kc_t + k_head * stride_kc_h
            tl.store(k_cache_ptr + k_base + d_idx, o0.to(tl.bfloat16), mask=is_k)
            tl.store(k_cache_ptr + k_base + HALF_D + d_idx, o1.to(tl.bfloat16), mask=is_k)

            v_head = head_idx - (HQ + HKV)
            v_base = cur_phys_page * stride_vc_p + cur_page_off * stride_vc_t + v_head * stride_vc_h
            tl.store(v_cache_ptr + v_base + d_idx, o0.to(tl.bfloat16), mask=is_v)
            tl.store(v_cache_ptr + v_base + HALF_D + d_idx, o1.to(tl.bfloat16), mask=is_v)

            tile_id += NUM_CTAS

        _grid_barrier(arrived_ptr, phase_ptr, NUM_CTAS)

        # =====================================================================
        # Phase 2: Cooperative Split-KV Paged Flash-Decoding GQA Attention
        # =====================================================================
        seq_len = pos + 1
        d_offs = tl.arange(0, HEAD_DIM)
        total_attn_tasks: tl.constexpr = HQ * KV_SPLITS

        task_id = pid
        while task_id < total_attn_tasks:
            qh = task_id // KV_SPLITS
            sp = task_id % KV_SPLITS
            kvh = qh // GQA_GROUP

            t_per_split = tl.cdiv(seq_len, KV_SPLITS)
            t_start = sp * t_per_split
            t_end = tl.minimum(t_start + t_per_split, seq_len)

            q_vec = tl.load(
                q_buf_ptr + qh * HEAD_DIM + d_offs, cache_modifier=".cg"
            ).to(tl.float32)

            m_i = -1e30
            l_i = 0.0
            acc_o = tl.zeros((HEAD_DIM,), dtype=tl.float32)

            t0 = t_start
            while t0 < t_end:
                t_offs = t0 + tl.arange(0, BLOCK_T)
                mask_t = t_offs < t_end
                logical_pages = t_offs // PAGE_SIZE
                page_offs = t_offs % PAGE_SIZE
                phys_pages = tl.load(block_table_ptr + logical_pages, mask=mask_t, other=0)

                k_ptrs = (
                    k_cache_ptr
                    + phys_pages[:, None] * stride_kc_p
                    + page_offs[:, None] * stride_kc_t
                    + kvh * stride_kc_h
                    + d_offs[None, :]
                )
                v_ptrs = (
                    v_cache_ptr
                    + phys_pages[:, None] * stride_vc_p
                    + page_offs[:, None] * stride_vc_t
                    + kvh * stride_vc_h
                    + d_offs[None, :]
                )
                k_tile = tl.load(
                    k_ptrs, mask=mask_t[:, None], other=0.0, cache_modifier=".cg"
                ).to(tl.float32)
                scores = tl.sum(k_tile * q_vec[None, :], axis=1) * sm_scale
                scores = tl.where(mask_t, scores, -1e30)

                m_ij = tl.max(scores, axis=0)
                m_new = tl.maximum(m_i, m_ij)
                alpha = tl.exp(m_i - m_new)
                p = tl.where(mask_t, tl.exp(scores - m_new), 0.0)
                l_i = l_i * alpha + tl.sum(p, axis=0)

                v_tile = tl.load(
                    v_ptrs, mask=mask_t[:, None], other=0.0, cache_modifier=".cg"
                ).to(tl.float32)
                acc_o = acc_o * alpha + tl.sum(p[:, None] * v_tile, axis=0)
                m_i = m_new
                t0 += BLOCK_T

            if KV_SPLITS == 1:
                out_h = tl.where(l_i > 0.0, acc_o / l_i, 0.0)
                tl.store(attn_out_ptr + qh * HEAD_DIM + d_offs, out_h.to(tl.bfloat16))
            else:
                slot = qh * KV_SPLITS + sp
                tl.store(split_m_ptr + slot, m_i)
                tl.store(split_l_ptr + slot, l_i)
                tl.store(split_o_ptr + slot * HEAD_DIM + d_offs, acc_o)

            task_id += NUM_CTAS

        _grid_barrier(arrived_ptr, phase_ptr, NUM_CTAS)

        if KV_SPLITS > 1:
            if pid < HQ:
                qh = pid
                m_all = -1e30
                for sp in range(KV_SPLITS):
                    m_s = tl.load(split_m_ptr + qh * KV_SPLITS + sp, cache_modifier=".cg")
                    m_all = tl.maximum(m_all, m_s)
                l_all = 0.0
                o_all = tl.zeros((HEAD_DIM,), dtype=tl.float32)
                for sp in range(KV_SPLITS):
                    slot = qh * KV_SPLITS + sp
                    m_s = tl.load(split_m_ptr + slot, cache_modifier=".cg")
                    l_s = tl.load(split_l_ptr + slot, cache_modifier=".cg")
                    w_s = tl.where(l_s > 0.0, tl.exp(m_s - m_all), 0.0)
                    o_s = tl.load(split_o_ptr + slot * HEAD_DIM + d_offs, cache_modifier=".cg")
                    l_all += l_s * w_s
                    o_all += o_s * w_s
                final_h = tl.where(l_all > 0.0, o_all / l_all, 0.0)
                tl.store(attn_out_ptr + qh * HEAD_DIM + d_offs, final_h.to(tl.bfloat16))
            _grid_barrier(arrived_ptr, phase_ptr, NUM_CTAS)

        # =====================================================================
        # Phase 3: W4A16 O-Projection GEMV + Residual 1 -> x_mid_ptr
        # =====================================================================
        num_o_tiles = tl.cdiv(H, BLOCK_N_O)
        tile_id = pid
        while tile_id < num_o_tiles:
            offs_n = tile_id * BLOCK_N_O + tl.arange(0, BLOCK_N_O)
            mask_n = offs_n < H
            acc_o_2d = tl.zeros((BLOCK_N_O, STEP_HALF), dtype=tl.float32)

            for g0 in range(0, G_Q, STEP_G):
                kp_offs = tl.max_contiguous(
                    tl.multiple_of(g0 * HALF_G + local_idx, STEP_HALF), STEP_HALF
                )
                mkp = kp_offs < HALF_Q
                g_offs = g0 + local_g
                k_lo = g0 * GROUP_SIZE + lo_delta
                k_hi = g0 * GROUP_SIZE + hi_delta

                a_lo = tl.load(
                    attn_out_ptr + k_lo, mask=mkp, other=0.0, cache_modifier=".cg"
                ).to(tl.float32)
                a_hi = tl.load(
                    attn_out_ptr + k_hi, mask=mkp, other=0.0, cache_modifier=".cg"
                ).to(tl.float32)

                m2 = mask_n[:, None] & mkp[None, :]
                po = tl.load(
                    w_o_q_ptr + offs_n[:, None] * HALF_Q + kp_offs[None, :],
                    mask=m2,
                    other=0,
                    eviction_policy="evict_first",
                ).to(tl.int32)
                so = tl.load(
                    w_o_s_ptr + offs_n[:, None] * G_Q + g_offs[None, :],
                    mask=m2,
                    other=0.0,
                    eviction_policy="evict_first",
                ).to(tl.float32)
                acc_o_2d += (
                    ((po & 0x0F) - 8).to(tl.float32) * a_lo[None, :]
                    + (((po >> 4) & 0x0F) - 8).to(tl.float32) * a_hi[None, :]
                ) * so

            res1 = tl.load(x_ptr + offs_n, mask=mask_n, other=0.0).to(tl.float32)
            x_mid_val = tl.sum(acc_o_2d, axis=1) + res1
            tl.store(x_mid_ptr + offs_n, x_mid_val.to(tl.bfloat16), mask=mask_n)
            tile_id += NUM_CTAS

        _grid_barrier(arrived_ptr, phase_ptr, NUM_CTAS)

        # =====================================================================
        # Phase 4: In-register RMSNorm2 + W4A16 Paired Gate/Up + SiLU*Up
        # =====================================================================
        sq_acc2 = tl.zeros((STEP_FULL,), dtype=tl.float32)
        for k0 in range(0, H, STEP_FULL):
            offs_k = tl.max_contiguous(
                tl.multiple_of(k0 + tl.arange(0, STEP_FULL), STEP_FULL), STEP_FULL
            )
            mk = offs_k < H
            xv = tl.load(
                x_mid_ptr + offs_k, mask=mk, other=0.0, cache_modifier=".cg"
            ).to(tl.float32)
            sq_acc2 += xv * xv
        inv_rms2 = tl.rsqrt(tl.sum(sq_acc2, axis=0) / H + eps)

        num_gu_tiles = tl.cdiv(I, BLOCK_N_GU)
        tile_id = pid
        while tile_id < num_gu_tiles:
            offs_n = tile_id * BLOCK_N_GU + tl.arange(0, BLOCK_N_GU)
            mask_n = offs_n < I
            acc_g_2d = tl.zeros((BLOCK_N_GU, STEP_HALF), dtype=tl.float32)
            acc_u_2d = tl.zeros((BLOCK_N_GU, STEP_HALF), dtype=tl.float32)

            for g0 in range(0, G_H, STEP_G):
                kp_offs = tl.max_contiguous(
                    tl.multiple_of(g0 * HALF_G + local_idx, STEP_HALF), STEP_HALF
                )
                mkp = kp_offs < HALF_H
                g_offs = g0 + local_g
                k_lo = g0 * GROUP_SIZE + lo_delta
                k_hi = g0 * GROUP_SIZE + hi_delta

                x_lo = tl.load(
                    x_mid_ptr + k_lo, mask=mkp, other=0.0, cache_modifier=".cg"
                ).to(tl.float32)
                x_hi = tl.load(
                    x_mid_ptr + k_hi, mask=mkp, other=0.0, cache_modifier=".cg"
                ).to(tl.float32)
                rw_lo = tl.load(norm2_w_ptr + k_lo, mask=mkp, other=0.0).to(tl.float32)
                rw_hi = tl.load(norm2_w_ptr + k_hi, mask=mkp, other=0.0).to(tl.float32)
                xn_lo = x_lo * inv_rms2 * rw_lo
                xn_hi = x_hi * inv_rms2 * rw_hi

                m2 = mask_n[:, None] & mkp[None, :]
                pg = tl.load(
                    w_gu_q_ptr + offs_n[:, None] * HALF_H + kp_offs[None, :],
                    mask=m2,
                    other=0,
                    eviction_policy="evict_first",
                ).to(tl.int32)
                pu = tl.load(
                    w_gu_q_ptr + (offs_n[:, None] + I) * HALF_H + kp_offs[None, :],
                    mask=m2,
                    other=0,
                    eviction_policy="evict_first",
                ).to(tl.int32)
                sg = tl.load(
                    w_gu_s_ptr + offs_n[:, None] * G_H + g_offs[None, :],
                    mask=m2,
                    other=0.0,
                    eviction_policy="evict_first",
                ).to(tl.float32)
                su = tl.load(
                    w_gu_s_ptr + (offs_n[:, None] + I) * G_H + g_offs[None, :],
                    mask=m2,
                    other=0.0,
                    eviction_policy="evict_first",
                ).to(tl.float32)

                acc_g_2d += (
                    ((pg & 0x0F) - 8).to(tl.float32) * xn_lo[None, :]
                    + (((pg >> 4) & 0x0F) - 8).to(tl.float32) * xn_hi[None, :]
                ) * sg
                acc_u_2d += (
                    ((pu & 0x0F) - 8).to(tl.float32) * xn_lo[None, :]
                    + (((pu >> 4) & 0x0F) - 8).to(tl.float32) * xn_hi[None, :]
                ) * su

            acc_g = tl.sum(acc_g_2d, axis=1)
            acc_u = tl.sum(acc_u_2d, axis=1)
            h_val = (acc_g * tl.sigmoid(acc_g)) * acc_u
            tl.store(mlp_hidden_ptr + offs_n, h_val.to(tl.bfloat16), mask=mask_n)
            tile_id += NUM_CTAS

        _grid_barrier(arrived_ptr, phase_ptr, NUM_CTAS)

        # =====================================================================
        # Phase 5: W4A16 Down GEMV + Residual 2 -> out_ptr
        # =====================================================================
        num_dn_tiles = tl.cdiv(H, BLOCK_N_DN)
        tile_id = pid
        while tile_id < num_dn_tiles:
            offs_n = tile_id * BLOCK_N_DN + tl.arange(0, BLOCK_N_DN)
            mask_n = offs_n < H
            acc_d_2d = tl.zeros((BLOCK_N_DN, STEP_HALF), dtype=tl.float32)

            for g0 in range(0, G_I, STEP_G):
                kp_offs = tl.max_contiguous(
                    tl.multiple_of(g0 * HALF_G + local_idx, STEP_HALF), STEP_HALF
                )
                mkp = kp_offs < HALF_I
                g_offs = g0 + local_g
                k_lo = g0 * GROUP_SIZE + lo_delta
                k_hi = g0 * GROUP_SIZE + hi_delta

                h_lo = tl.load(
                    mlp_hidden_ptr + k_lo, mask=mkp, other=0.0, cache_modifier=".cg"
                ).to(tl.float32)
                h_hi = tl.load(
                    mlp_hidden_ptr + k_hi, mask=mkp, other=0.0, cache_modifier=".cg"
                ).to(tl.float32)

                m2 = mask_n[:, None] & mkp[None, :]
                pd = tl.load(
                    w_dn_q_ptr + offs_n[:, None] * HALF_I + kp_offs[None, :],
                    mask=m2,
                    other=0,
                    eviction_policy="evict_first",
                ).to(tl.int32)
                sd = tl.load(
                    w_dn_s_ptr + offs_n[:, None] * G_I + g_offs[None, :],
                    mask=m2,
                    other=0.0,
                    eviction_policy="evict_first",
                ).to(tl.float32)

                acc_d_2d += (
                    ((pd & 0x0F) - 8).to(tl.float32) * h_lo[None, :]
                    + (((pd >> 4) & 0x0F) - 8).to(tl.float32) * h_hi[None, :]
                ) * sd

            res2 = tl.load(
                x_mid_ptr + offs_n, mask=mask_n, other=0.0, cache_modifier=".cg"
            ).to(tl.float32)
            out_val = tl.sum(acc_d_2d, axis=1) + res2
            tl.store(out_ptr + offs_n, out_val.to(tl.bfloat16), mask=mask_n)
            tile_id += NUM_CTAS


class PersistentDecodeTransformerLayer_PagedW4A16:
    """Single-launch W4A16 + Paged-KV full 14-op GQA Transformer decode layer."""

    def __init__(
        self,
        cfg: TransformerLayerConfig,
        *,
        group_size: int = 128,
        page_size: int = 16,
        kv_splits: int = 8,
        target: TargetSpec | None = None,
        arena: SharedScratchArena | None = None,
        pool_key: str = "stax_transformer_paged_w4a16",
        block_p_qkv: int = 2,
        block_n_o: int = 4,
        block_n_gu: int = 4,
        block_n_dn: int = 4,
        num_groups_per_step: int = 2,
        block_t: int = 32,
        num_warps: int | None = None,
        waves_per_sm: int = 4,
    ) -> None:
        if triton_compat.triton is None:
            raise RuntimeError("Triton is required for PersistentDecodeTransformerLayer_PagedW4A16")
        if cfg.head_dim <= 0 or (cfg.head_dim & (cfg.head_dim - 1)) != 0:
            raise ValueError(f"head_dim must be a power of 2, got {cfg.head_dim}")
        self.cfg = cfg
        self.group_size = int(group_size)
        self.page_size = int(page_size)
        self.kv_splits = max(1, int(kv_splits))
        self.target = target or detect_active_target()
        self.block_p_qkv = int(block_p_qkv)
        self.block_n_o = int(block_n_o)
        self.block_n_gu = int(block_n_gu)
        self.block_n_dn = int(block_n_dn)
        self.num_groups_per_step = int(num_groups_per_step)
        self.block_t = int(block_t)
        self.num_warps = (
            _default_num_warps(self.target, 128)
            if num_warps is None
            else int(num_warps)
        )
        self.sm_scale = 1.0 / math.sqrt(float(cfg.head_dim))

        self.num_ctas, self.waves_per_sm, self.residency = _select_safe_resident_ctas(
            self.target,
            num_warps=self.num_warps,
            estimated_regs=80,
            shared_memory_bytes=4096,
            desired_waves_per_sm=int(waves_per_sm),
        )

        q_dim = cfg.num_q_heads * cfg.head_dim
        off = 0
        self._arrived_off = off; off += 256
        self._phase_off = off; off += 256
        self._q_off = off; off = align_up(off + q_dim * 2, 256)
        self._attn_off = off; off = align_up(off + q_dim * 2, 256)
        self._xmid_off = off; off = align_up(off + cfg.hidden_size * 2, 256)
        self._mlph_off = off; off = align_up(off + cfg.intermediate_size * 2, 256)
        slots = cfg.num_q_heads * self.kv_splits
        self._sm_off = off; off = align_up(off + slots * 4, 256)
        self._sl_off = off; off = align_up(off + slots * 4, 256)
        self._so_off = off; off = align_up(off + slots * cfg.head_dim * 4, 256)
        self._total_scratch = off

        self.arena = arena or get_shared_scratch_arena(
            self._total_scratch, device="cuda", pool_key=pool_key
        )
        self.arena.ensure_capacity(self._total_scratch)
        self._arrived = self.arena.view(self._arrived_off, (1,), tp.int32)
        self._phase = self.arena.view(self._phase_off, (1,), tp.int32)
        self._q_buf = self.arena.view(self._q_off, (q_dim,), tp.bfloat16)
        self._attn_out = self.arena.view(self._attn_off, (q_dim,), tp.bfloat16)
        self._x_mid = self.arena.view(self._xmid_off, (cfg.hidden_size,), tp.bfloat16)
        self._mlp_hidden = self.arena.view(self._mlph_off, (cfg.intermediate_size,), tp.bfloat16)
        self._split_m = self.arena.view(self._sm_off, (slots,), tp.float32)
        self._split_l = self.arena.view(self._sl_off, (slots,), tp.float32)
        self._split_o = self.arena.view(self._so_off, (slots * cfg.head_dim,), tp.float32)
        self._arrived.zero_()
        self._phase.zero_()
        self.last_compiled_kernel: Any = None

    def __call__(
        self,
        x: tp.Tensor,
        norm1_w: tp.Tensor,
        w_qkv_q: tp.Tensor,
        w_qkv_s: tp.Tensor,
        cos: tp.Tensor,
        sin: tp.Tensor,
        k_cache_paged: tp.Tensor,
        v_cache_paged: tp.Tensor,
        block_table: tp.Tensor,
        w_o_q: tp.Tensor,
        w_o_s: tp.Tensor,
        norm2_w: tp.Tensor,
        w_gu_q: tp.Tensor,
        w_gu_s: tp.Tensor,
        w_dn_q: tp.Tensor,
        w_dn_s: tp.Tensor,
        pos: int,
        out: tp.Tensor | None = None,
    ) -> tp.Tensor:
        c = self.cfg
        x_1d = x.view(c.hidden_size)
        dst = out if out is not None else tp.empty_like(x)
        _admit_and_launch_persistent_kernel(
            self,
            _persistent_decode_transformer_paged_w4a16_kernel,
            (
                x_1d,
                norm1_w,
                w_qkv_q,
                w_qkv_s,
                cos,
                sin,
                k_cache_paged,
                v_cache_paged,
                block_table,
                w_o_q,
                w_o_s,
                norm2_w,
                w_gu_q,
                w_gu_s,
                w_dn_q,
                w_dn_s,
                self._q_buf,
                self._attn_out,
                self._x_mid,
                self._mlp_hidden,
                self._split_m,
                self._split_l,
                self._split_o,
                dst.view(c.hidden_size),
                self._arrived,
                self._phase,
                int(pos),
                c.eps,
                self.sm_scale,
                k_cache_paged.stride(0),
                k_cache_paged.stride(1),
                k_cache_paged.stride(2),
                v_cache_paged.stride(0),
                v_cache_paged.stride(1),
                v_cache_paged.stride(2),
            ),
            dict(
                H=c.hidden_size,
                HQ=c.num_q_heads,
                HKV=c.num_kv_heads,
                HEAD_DIM=c.head_dim,
                I=c.intermediate_size,
                GROUP_SIZE=self.group_size,
                PAGE_SIZE=self.page_size,
                KV_SPLITS=self.kv_splits,
                BLOCK_P_QKV=self.block_p_qkv,
                BLOCK_N_O=self.block_n_o,
                BLOCK_N_GU=self.block_n_gu,
                BLOCK_N_DN=self.block_n_dn,
                NUM_GROUPS_PER_STEP=self.num_groups_per_step,
                BLOCK_T=self.block_t,
                num_warps=self.num_warps,
            ),
        )
        return dst


if triton_compat.triton is not None:

    @triton.jit
    def _persistent_multilayer_transformer_kernel(
        x_ptr,
        norm1_stack_ptr,
        w_qkv_stack_ptr,
        cos_ptr,
        sin_ptr,
        k_cache_stack_ptr,
        v_cache_stack_ptr,
        w_o_stack_ptr,
        norm2_stack_ptr,
        w_gu_stack_ptr,
        w_dn_stack_ptr,
        ping_ptr,
        pong_ptr,
        q_buf_ptr,
        attn_out_ptr,
        x_mid_ptr,
        mlp_hidden_ptr,
        split_m_ptr,
        split_l_ptr,
        split_o_ptr,
        out_ptr,
        arrived_ptr,
        phase_ptr,
        pos,
        eps,
        sm_scale,
        stride_kc_l,
        stride_kc_t,
        stride_kc_h,
        stride_vc_l,
        stride_vc_t,
        stride_vc_h,
        NUM_LAYERS: tl.constexpr,
        H: tl.constexpr,
        HQ: tl.constexpr,
        HKV: tl.constexpr,
        HEAD_DIM: tl.constexpr,
        I: tl.constexpr,
        NUM_CTAS: tl.constexpr,
        KV_SPLITS: tl.constexpr,
        BLOCK_P_QKV: tl.constexpr,
        BLOCK_N_O: tl.constexpr,
        BLOCK_N_GU: tl.constexpr,
        BLOCK_N_DN: tl.constexpr,
        BLOCK_K: tl.constexpr,
        BLOCK_T: tl.constexpr,
    ):
        """Chain ``NUM_LAYERS`` full 14-op GQA Transformer Decoder layers in ONE GPU launch."""
        pid = tl.program_id(0)
        HALF_D: tl.constexpr = HEAD_DIM // 2
        Q_DIM: tl.constexpr = HQ * HEAD_DIM
        QKV_DIM: tl.constexpr = (HQ + 2 * HKV) * HEAD_DIM
        GQA_GROUP: tl.constexpr = HQ // HKV
        total_pairs: tl.constexpr = (HQ + 2 * HKV) * HALF_D
        q_pairs: tl.constexpr = HQ * HALF_D
        qk_pairs: tl.constexpr = (HQ + HKV) * HALF_D
        seq_len = pos + 1
        d_offs = tl.arange(0, HEAD_DIM)
        total_attn_tasks: tl.constexpr = HQ * KV_SPLITS

        # Seed ping buffer with input hidden state (distributed across CTAs).
        seed_tiles = tl.cdiv(H, BLOCK_K)
        t_seed = pid
        while t_seed < seed_tiles:
            offs_k = tl.max_contiguous(
                tl.multiple_of(t_seed * BLOCK_K + tl.arange(0, BLOCK_K), BLOCK_K), BLOCK_K
            )
            mk = offs_k < H
            xv = tl.load(x_ptr + offs_k, mask=mk, other=0.0)
            tl.store(ping_ptr + offs_k, xv, mask=mk)
            t_seed += NUM_CTAS

        _grid_barrier(arrived_ptr, phase_ptr, NUM_CTAS)

        for layer in range(NUM_LAYERS):
            use_ping_as_in = (layer % 2) == 0
            in_buf = ping_ptr if use_ping_as_in else pong_ptr
            next_buf = pong_ptr if use_ping_as_in else ping_ptr
            dst_buf = out_ptr if layer == (NUM_LAYERS - 1) else next_buf

            n1_base = norm1_stack_ptr + layer * H
            qkv_base = w_qkv_stack_ptr + tl.cast(layer, tl.int64) * (QKV_DIM * H)
            wo_base = w_o_stack_ptr + tl.cast(layer, tl.int64) * (H * Q_DIM)
            n2_base = norm2_stack_ptr + layer * H
            gu_base = w_gu_stack_ptr + tl.cast(layer, tl.int64) * (2 * I * H)
            dn_base = w_dn_stack_ptr + tl.cast(layer, tl.int64) * (H * I)
            kc_layer = k_cache_stack_ptr + tl.cast(layer, tl.int64) * stride_kc_l
            vc_layer = v_cache_stack_ptr + tl.cast(layer, tl.int64) * stride_vc_l

            # Phase 1: In-register RMSNorm1 + Paired-RoPE QKV + KV write
            sq_acc1 = tl.zeros((BLOCK_K,), dtype=tl.float32)
            for k0 in range(0, H, BLOCK_K):
                offs_k = tl.max_contiguous(
                    tl.multiple_of(k0 + tl.arange(0, BLOCK_K), BLOCK_K), BLOCK_K
                )
                mk = offs_k < H
                xv = tl.load(in_buf + offs_k, mask=mk, other=0.0, cache_modifier=".cg").to(
                    tl.float32
                )
                sq_acc1 += xv * xv
            inv_rms1 = tl.rsqrt(tl.sum(sq_acc1, axis=0) / H + eps)

            num_qkv_tiles = tl.cdiv(total_pairs, BLOCK_P_QKV)
            tile_id = pid
            while tile_id < num_qkv_tiles:
                p_offs = tile_id * BLOCK_P_QKV + tl.arange(0, BLOCK_P_QKV)
                mask_p = p_offs < total_pairs
                head_idx = p_offs // HALF_D
                d_idx = p_offs % HALF_D
                row0 = head_idx * HEAD_DIM + d_idx
                row1 = row0 + HALF_D

                acc0_2d = tl.zeros((BLOCK_P_QKV, BLOCK_K), dtype=tl.float32)
                acc1_2d = tl.zeros((BLOCK_P_QKV, BLOCK_K), dtype=tl.float32)
                for k0 in range(0, H, BLOCK_K):
                    offs_k = tl.max_contiguous(
                        tl.multiple_of(k0 + tl.arange(0, BLOCK_K), BLOCK_K), BLOCK_K
                    )
                    mk = offs_k < H
                    xv = tl.load(in_buf + offs_k, mask=mk, other=0.0, cache_modifier=".cg").to(
                        tl.float32
                    )
                    rw = tl.load(n1_base + offs_k, mask=mk, other=0.0).to(tl.float32)
                    xn = xv * inv_rms1 * rw
                    m2 = mask_p[:, None] & mk[None, :]
                    w0 = tl.load(
                        qkv_base + row0[:, None] * H + offs_k[None, :],
                        mask=m2,
                        other=0.0,
                        eviction_policy="evict_first",
                    ).to(tl.float32)
                    w1 = tl.load(
                        qkv_base + row1[:, None] * H + offs_k[None, :],
                        mask=m2,
                        other=0.0,
                        eviction_policy="evict_first",
                    ).to(tl.float32)
                    acc0_2d += w0 * xn[None, :]
                    acc1_2d += w1 * xn[None, :]

                v0 = tl.sum(acc0_2d, axis=1)
                v1 = tl.sum(acc1_2d, axis=1)
                c_val = tl.load(cos_ptr + d_idx, mask=mask_p, other=1.0).to(tl.float32)
                s_val = tl.load(sin_ptr + d_idx, mask=mask_p, other=0.0).to(tl.float32)
                is_qk = p_offs < qk_pairs
                o0 = tl.where(is_qk, v0 * c_val - v1 * s_val, v0)
                o1 = tl.where(is_qk, v1 * c_val + v0 * s_val, v1)

                is_q = mask_p & (p_offs < q_pairs)
                is_k = mask_p & (p_offs >= q_pairs) & (p_offs < qk_pairs)
                is_v = mask_p & (p_offs >= qk_pairs)
                tl.store(q_buf_ptr + row0, o0.to(tl.bfloat16), mask=is_q)
                tl.store(q_buf_ptr + row1, o1.to(tl.bfloat16), mask=is_q)
                k_head = head_idx - HQ
                k_base = pos * stride_kc_t + k_head * stride_kc_h
                tl.store(kc_layer + k_base + d_idx, o0.to(tl.bfloat16), mask=is_k)
                tl.store(kc_layer + k_base + HALF_D + d_idx, o1.to(tl.bfloat16), mask=is_k)
                v_head = head_idx - (HQ + HKV)
                v_base = pos * stride_vc_t + v_head * stride_vc_h
                tl.store(vc_layer + v_base + d_idx, o0.to(tl.bfloat16), mask=is_v)
                tl.store(vc_layer + v_base + HALF_D + d_idx, o1.to(tl.bfloat16), mask=is_v)
                tile_id += NUM_CTAS

            _grid_barrier(arrived_ptr, phase_ptr, NUM_CTAS)

            # Phase 2: Cooperative Split-KV Flash-Decoding GQA Attention
            task_id = pid
            while task_id < total_attn_tasks:
                qh = task_id // KV_SPLITS
                sp = task_id % KV_SPLITS
                kvh = qh // GQA_GROUP
                t_per_split = tl.cdiv(seq_len, KV_SPLITS)
                t_start = sp * t_per_split
                t_end = tl.minimum(t_start + t_per_split, seq_len)

                q_vec = tl.load(
                    q_buf_ptr + qh * HEAD_DIM + d_offs, cache_modifier=".cg"
                ).to(tl.float32)
                m_i = -1e30
                l_i = 0.0
                acc_o = tl.zeros((HEAD_DIM,), dtype=tl.float32)

                t0 = t_start
                while t0 < t_end:
                    t_offs = t0 + tl.arange(0, BLOCK_T)
                    mask_t = t_offs < t_end
                    k_ptrs = (
                        kc_layer + t_offs[:, None] * stride_kc_t + kvh * stride_kc_h + d_offs[None, :]
                    )
                    v_ptrs = (
                        vc_layer + t_offs[:, None] * stride_vc_t + kvh * stride_vc_h + d_offs[None, :]
                    )
                    k_tile = tl.load(
                        k_ptrs, mask=mask_t[:, None], other=0.0, cache_modifier=".cg"
                    ).to(tl.float32)
                    scores = tl.sum(k_tile * q_vec[None, :], axis=1) * sm_scale
                    scores = tl.where(mask_t, scores, -1e30)
                    m_ij = tl.max(scores, axis=0)
                    m_new = tl.maximum(m_i, m_ij)
                    alpha = tl.exp(m_i - m_new)
                    p = tl.where(mask_t, tl.exp(scores - m_new), 0.0)
                    l_i = l_i * alpha + tl.sum(p, axis=0)
                    v_tile = tl.load(
                        v_ptrs, mask=mask_t[:, None], other=0.0, cache_modifier=".cg"
                    ).to(tl.float32)
                    acc_o = acc_o * alpha + tl.sum(p[:, None] * v_tile, axis=0)
                    m_i = m_new
                    t0 += BLOCK_T

                if KV_SPLITS == 1:
                    out_h = tl.where(l_i > 0.0, acc_o / l_i, 0.0)
                    tl.store(attn_out_ptr + qh * HEAD_DIM + d_offs, out_h.to(tl.bfloat16))
                else:
                    slot = qh * KV_SPLITS + sp
                    tl.store(split_m_ptr + slot, m_i)
                    tl.store(split_l_ptr + slot, l_i)
                    tl.store(split_o_ptr + slot * HEAD_DIM + d_offs, acc_o)
                task_id += NUM_CTAS

            _grid_barrier(arrived_ptr, phase_ptr, NUM_CTAS)

            if KV_SPLITS > 1:
                if pid < HQ:
                    qh = pid
                    m_all = -1e30
                    for sp in range(KV_SPLITS):
                        m_s = tl.load(split_m_ptr + qh * KV_SPLITS + sp, cache_modifier=".cg")
                        m_all = tl.maximum(m_all, m_s)
                    l_all = 0.0
                    o_all = tl.zeros((HEAD_DIM,), dtype=tl.float32)
                    for sp in range(KV_SPLITS):
                        slot = qh * KV_SPLITS + sp
                        m_s = tl.load(split_m_ptr + slot, cache_modifier=".cg")
                        l_s = tl.load(split_l_ptr + slot, cache_modifier=".cg")
                        w_s = tl.where(l_s > 0.0, tl.exp(m_s - m_all), 0.0)
                        o_s = tl.load(split_o_ptr + slot * HEAD_DIM + d_offs, cache_modifier=".cg")
                        l_all += l_s * w_s
                        o_all += o_s * w_s
                    final_h = tl.where(l_all > 0.0, o_all / l_all, 0.0)
                    tl.store(attn_out_ptr + qh * HEAD_DIM + d_offs, final_h.to(tl.bfloat16))
                _grid_barrier(arrived_ptr, phase_ptr, NUM_CTAS)

            # Phase 3: O-Projection + Residual 1 -> x_mid
            num_o_tiles = tl.cdiv(H, BLOCK_N_O)
            tile_id = pid
            while tile_id < num_o_tiles:
                offs_n = tile_id * BLOCK_N_O + tl.arange(0, BLOCK_N_O)
                mask_n = offs_n < H
                acc_o_2d = tl.zeros((BLOCK_N_O, BLOCK_K), dtype=tl.float32)
                for k0 in range(0, Q_DIM, BLOCK_K):
                    offs_k = tl.max_contiguous(
                        tl.multiple_of(k0 + tl.arange(0, BLOCK_K), BLOCK_K), BLOCK_K
                    )
                    mk = offs_k < Q_DIM
                    av = tl.load(attn_out_ptr + offs_k, mask=mk, other=0.0, cache_modifier=".cg").to(
                        tl.float32
                    )
                    m2 = mask_n[:, None] & mk[None, :]
                    wo = tl.load(
                        wo_base + offs_n[:, None] * Q_DIM + offs_k[None, :],
                        mask=m2,
                        other=0.0,
                        eviction_policy="evict_first",
                    ).to(tl.float32)
                    acc_o_2d += wo * av[None, :]
                res1 = tl.load(in_buf + offs_n, mask=mask_n, other=0.0, cache_modifier=".cg").to(
                    tl.float32
                )
                tl.store(
                    x_mid_ptr + offs_n, (tl.sum(acc_o_2d, axis=1) + res1).to(tl.bfloat16), mask=mask_n
                )
                tile_id += NUM_CTAS

            _grid_barrier(arrived_ptr, phase_ptr, NUM_CTAS)

            # Phase 4: RMSNorm2 + Paired Gate/Up + SiLU*Up
            sq_acc2 = tl.zeros((BLOCK_K,), dtype=tl.float32)
            for k0 in range(0, H, BLOCK_K):
                offs_k = tl.max_contiguous(
                    tl.multiple_of(k0 + tl.arange(0, BLOCK_K), BLOCK_K), BLOCK_K
                )
                mk = offs_k < H
                xv = tl.load(x_mid_ptr + offs_k, mask=mk, other=0.0, cache_modifier=".cg").to(
                    tl.float32
                )
                sq_acc2 += xv * xv
            inv_rms2 = tl.rsqrt(tl.sum(sq_acc2, axis=0) / H + eps)

            num_gu_tiles = tl.cdiv(I, BLOCK_N_GU)
            tile_id = pid
            while tile_id < num_gu_tiles:
                offs_n = tile_id * BLOCK_N_GU + tl.arange(0, BLOCK_N_GU)
                mask_n = offs_n < I
                acc_g_2d = tl.zeros((BLOCK_N_GU, BLOCK_K), dtype=tl.float32)
                acc_u_2d = tl.zeros((BLOCK_N_GU, BLOCK_K), dtype=tl.float32)
                for k0 in range(0, H, BLOCK_K):
                    offs_k = tl.max_contiguous(
                        tl.multiple_of(k0 + tl.arange(0, BLOCK_K), BLOCK_K), BLOCK_K
                    )
                    mk = offs_k < H
                    xv = tl.load(x_mid_ptr + offs_k, mask=mk, other=0.0, cache_modifier=".cg").to(
                        tl.float32
                    )
                    rw = tl.load(n2_base + offs_k, mask=mk, other=0.0).to(tl.float32)
                    xn = xv * inv_rms2 * rw
                    m2 = mask_n[:, None] & mk[None, :]
                    wg = tl.load(
                        gu_base + offs_n[:, None] * H + offs_k[None, :],
                        mask=m2,
                        other=0.0,
                        eviction_policy="evict_first",
                    ).to(tl.float32)
                    wu = tl.load(
                        gu_base + (offs_n[:, None] + I) * H + offs_k[None, :],
                        mask=m2,
                        other=0.0,
                        eviction_policy="evict_first",
                    ).to(tl.float32)
                    acc_g_2d += wg * xn[None, :]
                    acc_u_2d += wu * xn[None, :]
                acc_g = tl.sum(acc_g_2d, axis=1)
                acc_u = tl.sum(acc_u_2d, axis=1)
                h_val = (acc_g * tl.sigmoid(acc_g)) * acc_u
                tl.store(mlp_hidden_ptr + offs_n, h_val.to(tl.bfloat16), mask=mask_n)
                tile_id += NUM_CTAS

            _grid_barrier(arrived_ptr, phase_ptr, NUM_CTAS)

            # Phase 5: Down Projection + Residual 2 -> dst_buf (L2-hot ping-pong or final out)
            num_dn_tiles = tl.cdiv(H, BLOCK_N_DN)
            tile_id = pid
            while tile_id < num_dn_tiles:
                offs_n = tile_id * BLOCK_N_DN + tl.arange(0, BLOCK_N_DN)
                mask_n = offs_n < H
                acc_d_2d = tl.zeros((BLOCK_N_DN, BLOCK_K), dtype=tl.float32)
                for k0 in range(0, I, BLOCK_K):
                    offs_k = tl.max_contiguous(
                        tl.multiple_of(k0 + tl.arange(0, BLOCK_K), BLOCK_K), BLOCK_K
                    )
                    mk = offs_k < I
                    hv = tl.load(
                        mlp_hidden_ptr + offs_k, mask=mk, other=0.0, cache_modifier=".cg"
                    ).to(tl.float32)
                    m2 = mask_n[:, None] & mk[None, :]
                    wd = tl.load(
                        dn_base + offs_n[:, None] * I + offs_k[None, :],
                        mask=m2,
                        other=0.0,
                        eviction_policy="evict_first",
                    ).to(tl.float32)
                    acc_d_2d += wd * hv[None, :]
                res2 = tl.load(x_mid_ptr + offs_n, mask=mask_n, other=0.0, cache_modifier=".cg").to(
                    tl.float32
                )
                tl.store(
                    dst_buf + offs_n, (tl.sum(acc_d_2d, axis=1) + res2).to(tl.bfloat16), mask=mask_n
                )
                tile_id += NUM_CTAS

            if layer < (NUM_LAYERS - 1):
                _grid_barrier(arrived_ptr, phase_ptr, NUM_CTAS)


class PersistentMultiLayerTransformer:
    """Single-launch ``NUM_LAYERS`` full GQA Transformer decoder chain (``14 * L`` ops in 1 launch)."""

    def __init__(
        self,
        num_layers: int,
        cfg: TransformerLayerConfig,
        *,
        kv_splits: int = 8,
        target: TargetSpec | None = None,
        arena: SharedScratchArena | None = None,
        pool_key: str = "stax_multilayer_transformer",
        block_p_qkv: int = 2,
        block_n_o: int | None = None,
        block_n_gu: int | None = None,
        block_n_dn: int | None = None,
        block_k: int = 128,
        block_t: int = 32,
        num_warps: int | None = None,
        waves_per_sm: int = 3,
    ) -> None:
        if triton_compat.triton is None:
            raise RuntimeError("Triton is required for PersistentMultiLayerTransformer")
        if num_layers <= 0:
            raise ValueError(f"num_layers must be > 0, got {num_layers}")
        self.num_layers = int(num_layers)
        self.cfg = cfg
        self.kv_splits = max(1, int(kv_splits))
        self.target = target or detect_active_target()
        wide_warp = self.target.topology.warp_size >= 64
        default_bn = 2 if wide_warp else 4
        self.block_p_qkv = int(block_p_qkv)
        self.block_n_o = int(default_bn if block_n_o is None else block_n_o)
        self.block_n_gu = int(default_bn if block_n_gu is None else block_n_gu)
        self.block_n_dn = int(default_bn if block_n_dn is None else block_n_dn)
        self.block_k = int(block_k)
        self.block_t = int(block_t)
        self.num_warps = (
            _default_num_warps(self.target, 128)
            if num_warps is None
            else int(num_warps)
        )
        self.sm_scale = 1.0 / math.sqrt(float(cfg.head_dim))

        # Conservative 112-reg estimate guarantees deadlock-free multi-layer residency.
        self.num_ctas, self.waves_per_sm, self.residency = _select_safe_resident_ctas(
            self.target,
            num_warps=self.num_warps,
            estimated_regs=112,
            shared_memory_bytes=4096,
            desired_waves_per_sm=int(waves_per_sm),
        )

        q_dim = cfg.num_q_heads * cfg.head_dim
        off = 0
        self._arrived_off = off; off += 256
        self._phase_off = off; off += 256
        self._ping_off = off; off = align_up(off + cfg.hidden_size * 2, 256)
        self._pong_off = off; off = align_up(off + cfg.hidden_size * 2, 256)
        self._q_off = off; off = align_up(off + q_dim * 2, 256)
        self._attn_off = off; off = align_up(off + q_dim * 2, 256)
        self._xmid_off = off; off = align_up(off + cfg.hidden_size * 2, 256)
        self._mlph_off = off; off = align_up(off + cfg.intermediate_size * 2, 256)
        slots = cfg.num_q_heads * self.kv_splits
        self._sm_off = off; off = align_up(off + slots * 4, 256)
        self._sl_off = off; off = align_up(off + slots * 4, 256)
        self._so_off = off; off = align_up(off + slots * cfg.head_dim * 4, 256)
        self._total_scratch = off

        self.arena = arena or get_shared_scratch_arena(
            self._total_scratch, device="cuda", pool_key=pool_key
        )
        self.arena.ensure_capacity(self._total_scratch)
        self._arrived = self.arena.view(self._arrived_off, (1,), tp.int32)
        self._phase = self.arena.view(self._phase_off, (1,), tp.int32)
        self._ping = self.arena.view(self._ping_off, (cfg.hidden_size,), tp.bfloat16)
        self._pong = self.arena.view(self._pong_off, (cfg.hidden_size,), tp.bfloat16)
        self._q_buf = self.arena.view(self._q_off, (q_dim,), tp.bfloat16)
        self._attn_out = self.arena.view(self._attn_off, (q_dim,), tp.bfloat16)
        self._x_mid = self.arena.view(self._xmid_off, (cfg.hidden_size,), tp.bfloat16)
        self._mlp_hidden = self.arena.view(self._mlph_off, (cfg.intermediate_size,), tp.bfloat16)
        self._split_m = self.arena.view(self._sm_off, (slots,), tp.float32)
        self._split_l = self.arena.view(self._sl_off, (slots,), tp.float32)
        self._split_o = self.arena.view(self._so_off, (slots * cfg.head_dim,), tp.float32)
        self._arrived.zero_()
        self._phase.zero_()
        self.last_compiled_kernel: Any = None

    def __call__(
        self,
        x: tp.Tensor,
        norm1_stack: tp.Tensor,
        w_qkv_stack: tp.Tensor,
        cos: tp.Tensor,
        sin: tp.Tensor,
        k_cache_stack: tp.Tensor,
        v_cache_stack: tp.Tensor,
        w_o_stack: tp.Tensor,
        norm2_stack: tp.Tensor,
        w_gu_stack: tp.Tensor,
        w_dn_stack: tp.Tensor,
        pos: int,
        out: tp.Tensor | None = None,
    ) -> tp.Tensor:
        c = self.cfg
        x_1d = x.view(c.hidden_size)
        dst = out if out is not None else tp.empty_like(x)
        _admit_and_launch_persistent_kernel(
            self,
            _persistent_multilayer_transformer_kernel,
            (
                x_1d,
                norm1_stack,
                w_qkv_stack,
                cos,
                sin,
                k_cache_stack,
                v_cache_stack,
                w_o_stack,
                norm2_stack,
                w_gu_stack,
                w_dn_stack,
                self._ping,
                self._pong,
                self._q_buf,
                self._attn_out,
                self._x_mid,
                self._mlp_hidden,
                self._split_m,
                self._split_l,
                self._split_o,
                dst.view(c.hidden_size),
                self._arrived,
                self._phase,
                int(pos),
                c.eps,
                self.sm_scale,
                k_cache_stack.stride(0),
                k_cache_stack.stride(1),
                k_cache_stack.stride(2),
                v_cache_stack.stride(0),
                v_cache_stack.stride(1),
                v_cache_stack.stride(2),
            ),
            dict(
                NUM_LAYERS=self.num_layers,
                H=c.hidden_size,
                HQ=c.num_q_heads,
                HKV=c.num_kv_heads,
                HEAD_DIM=c.head_dim,
                I=c.intermediate_size,
                KV_SPLITS=self.kv_splits,
                BLOCK_P_QKV=self.block_p_qkv,
                BLOCK_N_O=self.block_n_o,
                BLOCK_N_GU=self.block_n_gu,
                BLOCK_N_DN=self.block_n_dn,
                BLOCK_K=self.block_k,
                BLOCK_T=self.block_t,
                num_warps=self.num_warps,
            ),
        )
        return dst


__all__ = [
    "PersistentDecodeTransformerLayer_PagedW4A16",
    "PersistentMultiLayerTransformer",
]
