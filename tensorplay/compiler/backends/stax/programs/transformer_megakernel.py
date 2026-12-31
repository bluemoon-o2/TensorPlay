"""Full Transformer Decoder Layer Single-Launch Persistent Cooperative Megakernel.

Fuses an entire GQA Transformer decode layer (14 operators: Pre-Attn RMSNorm,
Q/K/V projections, in-register RoPE on Q & K, in-place KV cache scatter,
cooperative Flash-Decoding Split-KV GQA Attention, O-projection, Residual 1,
Pre-MLP RMSNorm, paired Gate/Up projection + SiLU*Up, Down projection, and
Residual 2) into ONE persistent GPU launch backed by ``SharedScratchArena``
and verified deadlock-free via ``ProgramDAG`` residency admission.
"""

from __future__ import annotations

from dataclasses import dataclass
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


if triton_compat.triton is not None:
    import triton
    import triton.language as tl

    @triton.jit
    def _persistent_decode_transformer_layer_kernel(
        x_ptr,
        norm1_w_ptr,
        w_qkv_ptr,
        cos_ptr,
        sin_ptr,
        k_cache_ptr,
        v_cache_ptr,
        w_o_ptr,
        norm2_w_ptr,
        w_gu_ptr,
        w_dn_ptr,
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
        stride_kc_t,
        stride_kc_h,
        stride_vc_t,
        stride_vc_h,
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
        """14-operator full Transformer Decoder Layer in ONE cooperative GPU launch."""
        pid = tl.program_id(0)
        HALF_D: tl.constexpr = HEAD_DIM // 2
        Q_DIM: tl.constexpr = HQ * HEAD_DIM
        KV_DIM: tl.constexpr = HKV * HEAD_DIM
        GQA_GROUP: tl.constexpr = HQ // HKV

        # =====================================================================
        # Phase 1: In-register RMSNorm1 + Paired-RoPE QKV GEMV + KV-Cache write
        # =====================================================================
        sq_acc1 = tl.zeros((BLOCK_K,), dtype=tl.float32)
        for k0 in range(0, H, BLOCK_K):
            offs_k = tl.max_contiguous(
                tl.multiple_of(k0 + tl.arange(0, BLOCK_K), BLOCK_K), BLOCK_K
            )
            mk = offs_k < H
            xv = tl.load(x_ptr + offs_k, mask=mk, other=0.0).to(tl.float32)
            sq_acc1 += xv * xv
        inv_rms1 = tl.rsqrt(tl.sum(sq_acc1, axis=0) / H + eps)

        total_pairs: tl.constexpr = (HQ + 2 * HKV) * HALF_D
        q_pairs: tl.constexpr = HQ * HALF_D
        qk_pairs: tl.constexpr = (HQ + HKV) * HALF_D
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
                xv = tl.load(x_ptr + offs_k, mask=mk, other=0.0).to(tl.float32)
                rw = tl.load(norm1_w_ptr + offs_k, mask=mk, other=0.0).to(tl.float32)
                xn = xv * inv_rms1 * rw

                m2 = mask_p[:, None] & mk[None, :]
                w0 = tl.load(
                    w_qkv_ptr + row0[:, None] * H + offs_k[None, :],
                    mask=m2,
                    other=0.0,
                    eviction_policy="evict_first",
                ).to(tl.float32)
                w1 = tl.load(
                    w_qkv_ptr + row1[:, None] * H + offs_k[None, :],
                    mask=m2,
                    other=0.0,
                    eviction_policy="evict_first",
                ).to(tl.float32)
                acc0_2d += w0 * xn[None, :]
                acc1_2d += w1 * xn[None, :]

            v0 = tl.sum(acc0_2d, axis=1)
            v1 = tl.sum(acc1_2d, axis=1)

            # In-register split-half RoPE for Q and K; passthrough for V.
            c_val = tl.load(cos_ptr + d_idx, mask=mask_p, other=1.0).to(tl.float32)
            s_val = tl.load(sin_ptr + d_idx, mask=mask_p, other=0.0).to(tl.float32)
            is_qk = p_offs < qk_pairs
            o0 = tl.where(is_qk, v0 * c_val - v1 * s_val, v0)
            o1 = tl.where(is_qk, v1 * c_val + v0 * s_val, v1)

            # Scatter Q -> q_buf, K -> k_cache[pos], V -> v_cache[pos].
            is_q = mask_p & (p_offs < q_pairs)
            is_k = mask_p & (p_offs >= q_pairs) & (p_offs < qk_pairs)
            is_v = mask_p & (p_offs >= qk_pairs)

            tl.store(q_buf_ptr + row0, o0.to(tl.bfloat16), mask=is_q)
            tl.store(q_buf_ptr + row1, o1.to(tl.bfloat16), mask=is_q)

            k_head = head_idx - HQ
            k_base = pos * stride_kc_t + k_head * stride_kc_h
            tl.store(k_cache_ptr + k_base + d_idx, o0.to(tl.bfloat16), mask=is_k)
            tl.store(k_cache_ptr + k_base + HALF_D + d_idx, o1.to(tl.bfloat16), mask=is_k)

            v_head = head_idx - (HQ + HKV)
            v_base = pos * stride_vc_t + v_head * stride_vc_h
            tl.store(v_cache_ptr + v_base + d_idx, o0.to(tl.bfloat16), mask=is_v)
            tl.store(v_cache_ptr + v_base + HALF_D + d_idx, o1.to(tl.bfloat16), mask=is_v)

            tile_id += NUM_CTAS

        _grid_barrier(arrived_ptr, phase_ptr, NUM_CTAS)

        # =====================================================================
        # Phase 2: Cooperative Flash-Decoding Split-KV GQA Attention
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
                k_ptrs = k_cache_ptr + t_offs[:, None] * stride_kc_t + kvh * stride_kc_h + d_offs[None, :]
                v_ptrs = v_cache_ptr + t_offs[:, None] * stride_vc_t + kvh * stride_vc_h + d_offs[None, :]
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
            # Phase 2b: Log-sum-exp combine across KV_SPLITS (1 CTA per query head).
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
                    o_s = tl.load(
                        split_o_ptr + slot * HEAD_DIM + d_offs, cache_modifier=".cg"
                    )
                    l_all += l_s * w_s
                    o_all += o_s * w_s
                final_h = tl.where(l_all > 0.0, o_all / l_all, 0.0)
                tl.store(attn_out_ptr + qh * HEAD_DIM + d_offs, final_h.to(tl.bfloat16))
            _grid_barrier(arrived_ptr, phase_ptr, NUM_CTAS)

        # =====================================================================
        # Phase 3: Persistent O-Projection GEMV + Residual 1 -> x_mid_ptr
        # =====================================================================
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
                av = tl.load(
                    attn_out_ptr + offs_k, mask=mk, other=0.0, cache_modifier=".cg"
                ).to(tl.float32)
                m2 = mask_n[:, None] & mk[None, :]
                wo = tl.load(
                    w_o_ptr + offs_n[:, None] * Q_DIM + offs_k[None, :],
                    mask=m2,
                    other=0.0,
                    eviction_policy="evict_first",
                ).to(tl.float32)
                acc_o_2d += wo * av[None, :]

            res1 = tl.load(x_ptr + offs_n, mask=mask_n, other=0.0).to(tl.float32)
            x_mid_val = tl.sum(acc_o_2d, axis=1) + res1
            tl.store(x_mid_ptr + offs_n, x_mid_val.to(tl.bfloat16), mask=mask_n)
            tile_id += NUM_CTAS

        _grid_barrier(arrived_ptr, phase_ptr, NUM_CTAS)

        # =====================================================================
        # Phase 4: In-register RMSNorm2 + Paired Gate/Up GEMV + Fused SiLU*Up
        # =====================================================================
        sq_acc2 = tl.zeros((BLOCK_K,), dtype=tl.float32)
        for k0 in range(0, H, BLOCK_K):
            offs_k = tl.max_contiguous(
                tl.multiple_of(k0 + tl.arange(0, BLOCK_K), BLOCK_K), BLOCK_K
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
            acc_g_2d = tl.zeros((BLOCK_N_GU, BLOCK_K), dtype=tl.float32)
            acc_u_2d = tl.zeros((BLOCK_N_GU, BLOCK_K), dtype=tl.float32)

            for k0 in range(0, H, BLOCK_K):
                offs_k = tl.max_contiguous(
                    tl.multiple_of(k0 + tl.arange(0, BLOCK_K), BLOCK_K), BLOCK_K
                )
                mk = offs_k < H
                xv = tl.load(
                    x_mid_ptr + offs_k, mask=mk, other=0.0, cache_modifier=".cg"
                ).to(tl.float32)
                rw = tl.load(norm2_w_ptr + offs_k, mask=mk, other=0.0).to(tl.float32)
                xn = xv * inv_rms2 * rw

                m2 = mask_n[:, None] & mk[None, :]
                wg = tl.load(
                    w_gu_ptr + offs_n[:, None] * H + offs_k[None, :],
                    mask=m2,
                    other=0.0,
                    eviction_policy="evict_first",
                ).to(tl.float32)
                wu = tl.load(
                    w_gu_ptr + (offs_n[:, None] + I) * H + offs_k[None, :],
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

        # =====================================================================
        # Phase 5: Persistent Down GEMV + Residual 2 -> out_ptr
        # =====================================================================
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
                    w_dn_ptr + offs_n[:, None] * I + offs_k[None, :],
                    mask=m2,
                    other=0.0,
                    eviction_policy="evict_first",
                ).to(tl.float32)
                acc_d_2d += wd * hv[None, :]

            res2 = tl.load(
                x_mid_ptr + offs_n, mask=mask_n, other=0.0, cache_modifier=".cg"
            ).to(tl.float32)
            out_val = tl.sum(acc_d_2d, axis=1) + res2
            tl.store(out_ptr + offs_n, out_val.to(tl.bfloat16), mask=mask_n)
            tile_id += NUM_CTAS


@dataclass
class TransformerLayerConfig:
    hidden_size: int
    num_q_heads: int
    num_kv_heads: int
    head_dim: int
    intermediate_size: int
    eps: float = 1e-6


class PersistentDecodeTransformerLayer:
    """Single-launch 14-operator full GQA Transformer decode layer megakernel."""

    def __init__(
        self,
        cfg: TransformerLayerConfig,
        *,
        target: TargetSpec | None = None,
        arena: SharedScratchArena | None = None,
        pool_key: str = "stax_transformer_layer_mega",
        kv_splits: int = 8,
        block_p_qkv: int = 2,
        block_n_o: int = 4,
        block_n_gu: int = 4,
        block_n_dn: int = 4,
        block_k: int = 256,
        block_t: int = 32,
        num_warps: int | None = None,
        waves_per_sm: int = 4,
    ) -> None:
        if triton_compat.triton is None:
            raise RuntimeError("Triton is required for PersistentDecodeTransformerLayer")
        if cfg.head_dim <= 0 or (cfg.head_dim & (cfg.head_dim - 1)) != 0:
            raise ValueError(f"head_dim must be a power of 2, got {cfg.head_dim}")
        if cfg.num_q_heads % cfg.num_kv_heads != 0:
            raise ValueError("num_q_heads must be divisible by num_kv_heads")
        self.cfg = cfg
        self.target = target or detect_active_target()
        self.kv_splits = max(1, int(kv_splits))
        self.block_p_qkv = int(block_p_qkv)
        self.block_n_o = int(block_n_o)
        self.block_n_gu = int(block_n_gu)
        self.block_n_dn = int(block_n_dn)
        self.block_k = int(block_k)
        self.block_t = int(block_t)
        self.num_warps = (
            _default_num_warps(self.target, 128)
            if num_warps is None
            else int(num_warps)
        )
        self.sm_scale = 1.0 / math.sqrt(float(cfg.head_dim))

        # Verify deadlock-free residency (conservative 80 regs/thread budget).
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
        w_qkv: tp.Tensor,
        cos: tp.Tensor,
        sin: tp.Tensor,
        k_cache: tp.Tensor,
        v_cache: tp.Tensor,
        w_o: tp.Tensor,
        norm2_w: tp.Tensor,
        w_gu: tp.Tensor,
        w_dn: tp.Tensor,
        pos: int,
        out: tp.Tensor | None = None,
    ) -> tp.Tensor:
        c = self.cfg
        x_1d = x.view(c.hidden_size)
        dst = out if out is not None else tp.empty_like(x)
        _admit_and_launch_persistent_kernel(
            self,
            _persistent_decode_transformer_layer_kernel,
            (
                x_1d,
                norm1_w,
                w_qkv,
                cos,
                sin,
                k_cache,
                v_cache,
                w_o,
                norm2_w,
                w_gu,
                w_dn,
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
                k_cache.stride(0),
                k_cache.stride(1),
                v_cache.stride(0),
                v_cache.stride(1),
            ),
            dict(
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


class ShardedDecodeTransformerLayer:
    """Zero-barrier 5-kernel native CUDA GQA Transformer decode layer with sharded-norm handoff.

    Replaces the 4-barrier cooperative megakernel with five wave-aligned Layer 0
    CUDA kernels backed by ``SharedScratchArena`` (zero Triton JIT cold-start,
    zero per-step allocations, 100% CUDA Graph safe with GPU-resident ``pos_tensor``):
      1. ``_cuda_rms_qkv_rope_kv_scatter_gemv`` (consumes optional ``sharded_sq_in``)
      2. ``_cuda_gqa_decode_attention`` (split-free warp-striped online softmax)
      3. ``_cuda_gemv_residual_norm_stats`` (O-proj + Residual 1 -> ``sharded_sq_mid``)
      4. ``_cuda_rms_gate_up_swiglu_gemv`` (consumes ``sharded_sq_mid``)
      5. ``_cuda_gemv_residual_norm_stats`` (Down-proj + Residual 2 -> optional ``sharded_sq_out``)
    """

    def __init__(
        self,
        cfg: TransformerLayerConfig,
        *,
        max_batch: int = 4,
        dtype: tp.dtype = tp.bfloat16,
        arena: SharedScratchArena | None = None,
        pool_key: str = "stax_sharded_transformer_layer",
    ) -> None:
        if cfg.head_dim not in (64, 128, 256):
            raise ValueError(f"head_dim must be 64, 128, or 256, got {cfg.head_dim}")
        if cfg.num_q_heads % cfg.num_kv_heads != 0:
            raise ValueError("num_q_heads must be divisible by num_kv_heads")
        self.cfg = cfg
        self.max_batch = max(1, int(max_batch))
        self.dtype = dtype
        self.sm_scale = 1.0 / math.sqrt(float(cfg.head_dim))
        self._num_shards = (cfg.hidden_size + 3) // 4

        q_dim = cfg.num_q_heads * cfg.head_dim
        off = 0
        self._q_off = off; off = align_up(off + self.max_batch * q_dim * 2, 256)
        self._attn_off = off; off = align_up(off + self.max_batch * q_dim * 2, 256)
        self._xmid_off = off; off = align_up(off + self.max_batch * cfg.hidden_size * 2, 256)
        self._mlph_off = off; off = align_up(off + self.max_batch * cfg.intermediate_size * 2, 256)
        self._sq_mid_off = off; off = align_up(off + self.max_batch * self._num_shards * 4, 256)
        self._sq_out_off = off; off = align_up(off + self.max_batch * self._num_shards * 4, 256)
        self._total_scratch = off

        self.arena = arena or get_shared_scratch_arena(
            self._total_scratch, device="cuda", pool_key=pool_key
        )
        self.arena.ensure_capacity(self._total_scratch)

    def __call__(
        self,
        x: tp.Tensor,
        norm1_w: tp.Tensor,
        w_qkv: tp.Tensor,
        cos: tp.Tensor,
        sin: tp.Tensor,
        k_cache: tp.Tensor,
        v_cache: tp.Tensor,
        w_o: tp.Tensor,
        norm2_w: tp.Tensor,
        w_gu: tp.Tensor,
        w_dn: tp.Tensor,
        pos: int | tp.Tensor,
        out: tp.Tensor | None = None,
        *,
        sharded_sq_in: tp.Tensor | None = None,
        emit_sharded_sq: bool = False,
    ) -> tp.Tensor | tuple[tp.Tensor, tp.Tensor]:
        c = self.cfg
        is_1d = x.ndim == 1
        bsz = 1 if is_1d else int(x.shape[0])
        q_dim = c.num_q_heads * c.head_dim

        q_shape = (q_dim,) if is_1d else (bsz, q_dim)
        h_shape = (c.hidden_size,) if is_1d else (bsz, c.hidden_size)
        i_shape = (c.intermediate_size,) if is_1d else (bsz, c.intermediate_size)
        sq_shape = (self._num_shards,) if is_1d else (bsz, self._num_shards)

        q_buf = self.arena.view(self._q_off, q_shape, x.dtype)
        attn_buf = self.arena.view(self._attn_off, q_shape, x.dtype)
        x_mid = self.arena.view(self._xmid_off, h_shape, x.dtype)
        mlp_h = self.arena.view(self._mlph_off, i_shape, x.dtype)
        sq_mid = self.arena.view(self._sq_mid_off, sq_shape, tp.float32)
        sq_out = self.arena.view(self._sq_out_off, sq_shape, tp.float32) if emit_sharded_sq else None

        pos_tensor = pos if isinstance(pos, tp.Tensor) else None
        pos_scalar = 0 if pos_tensor is not None else int(pos)

        tp._C._cuda_rms_qkv_rope_kv_scatter_gemv(
            x, norm1_w, w_qkv, cos, sin, k_cache, v_cache,
            sharded_sq_in, pos_tensor, q_buf,
            c.num_q_heads, c.num_kv_heads, c.head_dim,
            pos_scalar, c.eps, True,
        )
        tp._C._cuda_gqa_decode_attention(
            q_buf, k_cache, v_cache, pos_tensor, attn_buf,
            c.num_q_heads, c.num_kv_heads, c.head_dim,
            pos_scalar, self.sm_scale,
        )
        tp._C._cuda_gemv_residual_norm_stats(
            attn_buf, w_o, x, x_mid, sq_mid, True
        )
        tp._C._cuda_rms_gate_up_swiglu_gemv(
            x_mid, norm2_w, w_gu, sq_mid, mlp_h, c.eps, True
        )
        y, sq = tp._C._cuda_gemv_residual_norm_stats(
            mlp_h, w_dn, x_mid, out, sq_out, emit_sharded_sq
        )
        return (y, sq) if emit_sharded_sq else y


__all__ = [
    "PersistentDecodeTransformerLayer",
    "ShardedDecodeTransformerLayer",
    "TransformerLayerConfig",
]
