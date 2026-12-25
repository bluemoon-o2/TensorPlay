"""Sparse MoE Single-Launch Persistent Cooperative Megakernel (Top-K + Routed + Shared Experts).

Fuses an entire Sparse Mixture-of-Experts decode layer (10+ operators:
``RMSNorm + Router Gate GEMV + In-Kernel Exact Top-K Softmax + K Routed Experts
Paired Gate/Up + SiLU*Up + Weighted Multi-Expert Down Combine + Optional Shared
Expert + Residual Add``) into **ONE SINGLE GPU LAUNCH** with ZERO host sync,
ZERO separate ``topk``/``softmax``/``align`` launches, and ZERO per-expert
intermediate output materialization.

Supports both BF16 and W4A16 INT4 group-quantized expert banks (Qwen3-MoE,
Qwen3.5-MoE, Mixtral, DeepSeek-style architectures).
"""

from __future__ import annotations

from dataclasses import dataclass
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
from .quant_megakernel import quantize_pack_w4a16


def quantize_pack_w4a16_3d(
    weights_3d: tp.Tensor,
    *,
    group_size: int = 128,
) -> tuple[tp.Tensor, tp.Tensor]:
    """Quantize 3D expert weight bank ``[E, N, K]`` into W4A16 ``[E, N, K//2]`` + ``[E, N, K//G]``."""
    if weights_3d.ndim != 3:
        raise ValueError(f"expected 3D expert weights [E, N, K], got {tuple(weights_3d.shape)}")
    e, n, k = int(weights_3d.shape[0]), int(weights_3d.shape[1]), int(weights_3d.shape[2])
    packed, scales = quantize_pack_w4a16(weights_3d.reshape(e * n, k), group_size=group_size)
    return (
        packed.reshape(e, n, k // 2).contiguous(),
        scales.reshape(e, n, k // group_size).contiguous(),
    )


@dataclass(frozen=True)
class MoELayerConfig:
    hidden_size: int
    moe_intermediate_size: int
    num_experts: int
    top_k: int
    shared_intermediate_size: int = 0
    eps: float = 1e-6
    renormalize_topk: bool = True


if triton_compat.triton is not None:
    import triton
    import triton.language as tl

    @triton.jit
    def _persistent_decode_moe_bf16_kernel(
        x_ptr,
        rms_w_ptr,
        w_router_ptr,
        w_gu_experts_ptr,
        w_dn_experts_ptr,
        w_gu_shared_ptr,
        w_dn_shared_ptr,
        router_logits_ptr,
        topk_ids_ptr,
        topk_weights_ptr,
        expert_hidden_ptr,
        shared_hidden_ptr,
        out_ptr,
        arrived_ptr,
        phase_ptr,
        eps,
        H: tl.constexpr,
        I_MOE: tl.constexpr,
        I_SHARED: tl.constexpr,
        NUM_EXPERTS: tl.constexpr,
        NUM_EXPERTS_PAD: tl.constexpr,
        TOP_K: tl.constexpr,
        RENORM_TOPK: tl.constexpr,
        HAS_SHARED: tl.constexpr,
        HAS_RMSNORM: tl.constexpr,
        HAS_RESIDUAL: tl.constexpr,
        NUM_CTAS: tl.constexpr,
        BLOCK_N_GU: tl.constexpr,
        BLOCK_N_DN: tl.constexpr,
        BLOCK_K: tl.constexpr,
    ):
        """10+ op Sparse MoE decode layer in ONE persistent cooperative GPU launch."""
        pid = tl.program_id(0)

        # =====================================================================
        # Phase 0: Local in-register RMSNorm + Cooperative Router GEMV
        # =====================================================================
        inv_rms = 1.0
        if HAS_RMSNORM:
            sq_acc = tl.zeros((BLOCK_K,), dtype=tl.float32)
            for k0 in range(0, H, BLOCK_K):
                offs_k = tl.max_contiguous(
                    tl.multiple_of(k0 + tl.arange(0, BLOCK_K), BLOCK_K), BLOCK_K
                )
                mk = offs_k < H
                xv = tl.load(x_ptr + offs_k, mask=mk, other=0.0).to(tl.float32)
                sq_acc += xv * xv
            inv_rms = tl.rsqrt(tl.sum(sq_acc, axis=0) / H + eps)

        # Router GEMV: 1 CTA per expert (for NUM_EXPERTS <= NUM_CTAS, 100% parallel!).
        e_id = pid
        while e_id < NUM_EXPERTS:
            acc_r = tl.zeros((BLOCK_K,), dtype=tl.float32)
            for k0 in range(0, H, BLOCK_K):
                offs_k = tl.max_contiguous(
                    tl.multiple_of(k0 + tl.arange(0, BLOCK_K), BLOCK_K), BLOCK_K
                )
                mk = offs_k < H
                xv = tl.load(x_ptr + offs_k, mask=mk, other=0.0).to(tl.float32)
                if HAS_RMSNORM:
                    rw = tl.load(rms_w_ptr + offs_k, mask=mk, other=0.0).to(tl.float32)
                    xv = xv * inv_rms * rw
                wr = tl.load(w_router_ptr + e_id * H + offs_k, mask=mk, other=0.0).to(tl.float32)
                acc_r += wr * xv
            tl.store(router_logits_ptr + e_id, tl.sum(acc_r, axis=0))
            e_id += NUM_CTAS

        _grid_barrier(arrived_ptr, phase_ptr, NUM_CTAS)

        # =====================================================================
        # Phase 1: In-Kernel Exact Top-K Softmax Selection (CTA 0, <0.5us)
        # =====================================================================
        if pid == 0:
            e_offs = tl.arange(0, NUM_EXPERTS_PAD)
            e_mask = e_offs < NUM_EXPERTS
            logits = tl.load(
                router_logits_ptr + e_offs,
                mask=e_mask,
                other=-1e30,
                cache_modifier=".cg",
            )
            max_l = tl.max(logits, axis=0)
            exp_l = tl.where(e_mask, tl.exp(logits - max_l), 0.0)
            probs = exp_l / tl.sum(exp_l, axis=0)

            work = tl.where(e_mask, probs, -1.0)
            weight_sum = 0.0
            for k_slot in range(TOP_K):
                best_val = tl.max(work, axis=0)
                # Deterministic lowest-index tie-break via min index where work == best_val.
                is_best = (work == best_val) & e_mask
                best_idx = tl.min(tl.where(is_best, e_offs, NUM_EXPERTS_PAD), axis=0)
                tl.store(topk_ids_ptr + k_slot, best_idx.to(tl.int32))
                tl.store(topk_weights_ptr + k_slot, best_val)
                weight_sum += best_val
                work = tl.where(e_offs == best_idx, -1.0, work)

            if RENORM_TOPK:
                inv_sum = 1.0 / tl.maximum(weight_sum, 1e-12)
                for k_slot in range(TOP_K):
                    w_old = tl.load(topk_weights_ptr + k_slot)
                    tl.store(topk_weights_ptr + k_slot, w_old * inv_sum)

        _grid_barrier(arrived_ptr, phase_ptr, NUM_CTAS)

        # =====================================================================
        # Phase 2: Persistent Multi-Expert (and Optional Shared) Gate/Up + SiLU*Up
        # =====================================================================
        gu_expert_stride = 2 * I_MOE * H
        tiles_per_expert = tl.cdiv(I_MOE, BLOCK_N_GU)
        total_routed_tiles = TOP_K * tiles_per_expert
        shared_tiles = tl.cdiv(I_SHARED, BLOCK_N_GU) if HAS_SHARED else 0
        total_p2_tiles = total_routed_tiles + shared_tiles

        tile_id = pid
        while tile_id < total_p2_tiles:
            if tile_id < total_routed_tiles:
                k_slot = tile_id // tiles_per_expert
                local_tile = tile_id % tiles_per_expert
                expert_id = tl.load(topk_ids_ptr + k_slot, cache_modifier=".cg")
                offs_n = local_tile * BLOCK_N_GU + tl.arange(0, BLOCK_N_GU)
                mask_n = offs_n < I_MOE
                base_gu = w_gu_experts_ptr + expert_id.to(tl.int64) * gu_expert_stride
                acc_g_2d = tl.zeros((BLOCK_N_GU, BLOCK_K), dtype=tl.float32)
                acc_u_2d = tl.zeros((BLOCK_N_GU, BLOCK_K), dtype=tl.float32)

                for k0 in range(0, H, BLOCK_K):
                    offs_k = tl.max_contiguous(
                        tl.multiple_of(k0 + tl.arange(0, BLOCK_K), BLOCK_K), BLOCK_K
                    )
                    mk = offs_k < H
                    xv = tl.load(x_ptr + offs_k, mask=mk, other=0.0).to(tl.float32)
                    if HAS_RMSNORM:
                        rw = tl.load(rms_w_ptr + offs_k, mask=mk, other=0.0).to(tl.float32)
                        xv = xv * inv_rms * rw
                    m2 = mask_n[:, None] & mk[None, :]
                    wg = tl.load(
                        base_gu + offs_n[:, None] * H + offs_k[None, :],
                        mask=m2,
                        other=0.0,
                        eviction_policy="evict_first",
                    ).to(tl.float32)
                    wu = tl.load(
                        base_gu + (offs_n[:, None] + I_MOE) * H + offs_k[None, :],
                        mask=m2,
                        other=0.0,
                        eviction_policy="evict_first",
                    ).to(tl.float32)
                    acc_g_2d += wg * xv[None, :]
                    acc_u_2d += wu * xv[None, :]

                acc_g = tl.sum(acc_g_2d, axis=1)
                acc_u = tl.sum(acc_u_2d, axis=1)
                h_val = (acc_g * tl.sigmoid(acc_g)) * acc_u
                tl.store(
                    expert_hidden_ptr + k_slot * I_MOE + offs_n,
                    h_val.to(tl.bfloat16),
                    mask=mask_n,
                )
            else:
                # Optional shared expert fused directly into the SAME wave!
                s_tile = tile_id - total_routed_tiles
                offs_n = s_tile * BLOCK_N_GU + tl.arange(0, BLOCK_N_GU)
                mask_n = offs_n < I_SHARED
                acc_g_2d = tl.zeros((BLOCK_N_GU, BLOCK_K), dtype=tl.float32)
                acc_u_2d = tl.zeros((BLOCK_N_GU, BLOCK_K), dtype=tl.float32)
                for k0 in range(0, H, BLOCK_K):
                    offs_k = tl.max_contiguous(
                        tl.multiple_of(k0 + tl.arange(0, BLOCK_K), BLOCK_K), BLOCK_K
                    )
                    mk = offs_k < H
                    xv = tl.load(x_ptr + offs_k, mask=mk, other=0.0).to(tl.float32)
                    if HAS_RMSNORM:
                        rw = tl.load(rms_w_ptr + offs_k, mask=mk, other=0.0).to(tl.float32)
                        xv = xv * inv_rms * rw
                    m2 = mask_n[:, None] & mk[None, :]
                    wg = tl.load(
                        w_gu_shared_ptr + offs_n[:, None] * H + offs_k[None, :],
                        mask=m2,
                        other=0.0,
                        eviction_policy="evict_first",
                    ).to(tl.float32)
                    wu = tl.load(
                        w_gu_shared_ptr + (offs_n[:, None] + I_SHARED) * H + offs_k[None, :],
                        mask=m2,
                        other=0.0,
                        eviction_policy="evict_first",
                    ).to(tl.float32)
                    acc_g_2d += wg * xv[None, :]
                    acc_u_2d += wu * xv[None, :]
                acc_g = tl.sum(acc_g_2d, axis=1)
                acc_u = tl.sum(acc_u_2d, axis=1)
                h_val = (acc_g * tl.sigmoid(acc_g)) * acc_u
                tl.store(shared_hidden_ptr + offs_n, h_val.to(tl.bfloat16), mask=mask_n)

            tile_id += NUM_CTAS

        _grid_barrier(arrived_ptr, phase_ptr, NUM_CTAS)

        # =====================================================================
        # Phase 3: Single-Pass Weighted Multi-Expert Down + Shared + Residual
        # =====================================================================
        dn_expert_stride = H * I_MOE
        num_dn_tiles = tl.cdiv(H, BLOCK_N_DN)
        tile_id = pid
        while tile_id < num_dn_tiles:
            offs_n = tile_id * BLOCK_N_DN + tl.arange(0, BLOCK_N_DN)
            mask_n = offs_n < H
            acc_total = tl.zeros((BLOCK_N_DN,), dtype=tl.float32)

            for k_slot in range(TOP_K):
                expert_id = tl.load(topk_ids_ptr + k_slot, cache_modifier=".cg")
                router_w = tl.load(topk_weights_ptr + k_slot, cache_modifier=".cg")
                base_dn = w_dn_experts_ptr + expert_id.to(tl.int64) * dn_expert_stride
                h_base = expert_hidden_ptr + k_slot * I_MOE

                acc_e_2d = tl.zeros((BLOCK_N_DN, BLOCK_K), dtype=tl.float32)
                for k0 in range(0, I_MOE, BLOCK_K):
                    offs_k = tl.max_contiguous(
                        tl.multiple_of(k0 + tl.arange(0, BLOCK_K), BLOCK_K), BLOCK_K
                    )
                    mk = offs_k < I_MOE
                    hv = tl.load(
                        h_base + offs_k, mask=mk, other=0.0, cache_modifier=".cg"
                    ).to(tl.float32)
                    m2 = mask_n[:, None] & mk[None, :]
                    wd = tl.load(
                        base_dn + offs_n[:, None] * I_MOE + offs_k[None, :],
                        mask=m2,
                        other=0.0,
                        eviction_policy="evict_first",
                    ).to(tl.float32)
                    acc_e_2d += wd * hv[None, :]
                acc_total += router_w * tl.sum(acc_e_2d, axis=1)

            if HAS_SHARED:
                acc_s_2d = tl.zeros((BLOCK_N_DN, BLOCK_K), dtype=tl.float32)
                for k0 in range(0, I_SHARED, BLOCK_K):
                    offs_k = tl.max_contiguous(
                        tl.multiple_of(k0 + tl.arange(0, BLOCK_K), BLOCK_K), BLOCK_K
                    )
                    mk = offs_k < I_SHARED
                    hv = tl.load(
                        shared_hidden_ptr + offs_k, mask=mk, other=0.0, cache_modifier=".cg"
                    ).to(tl.float32)
                    m2 = mask_n[:, None] & mk[None, :]
                    wd = tl.load(
                        w_dn_shared_ptr + offs_n[:, None] * I_SHARED + offs_k[None, :],
                        mask=m2,
                        other=0.0,
                        eviction_policy="evict_first",
                    ).to(tl.float32)
                    acc_s_2d += wd * hv[None, :]
                acc_total += tl.sum(acc_s_2d, axis=1)

            if HAS_RESIDUAL:
                res = tl.load(x_ptr + offs_n, mask=mask_n, other=0.0).to(tl.float32)
                acc_total += res
            tl.store(out_ptr + offs_n, acc_total.to(tl.bfloat16), mask=mask_n)
            tile_id += NUM_CTAS


def _next_pow2(n: int) -> int:
    p = 1
    while p < n:
        p <<= 1
    return p


class PersistentDecodeMoELayer:
    """Single-launch persistent cooperative Sparse MoE decode layer runner."""

    def __init__(
        self,
        cfg: MoELayerConfig,
        *,
        has_rmsnorm: bool = True,
        has_residual: bool = True,
        target: TargetSpec | None = None,
        arena: SharedScratchArena | None = None,
        pool_key: str = "stax_moe_mega",
        block_n_gu: int = 4,
        block_n_dn: int = 2,
        block_k: int = 256,
        num_warps: int | None = None,
        waves_per_sm: int = 4,
    ) -> None:
        if triton_compat.triton is None:
            raise RuntimeError("Triton is required for PersistentDecodeMoELayer")
        if cfg.top_k <= 0 or cfg.top_k > cfg.num_experts:
            raise ValueError(f"invalid top_k={cfg.top_k} for num_experts={cfg.num_experts}")
        self.cfg = cfg
        self.has_rmsnorm = bool(has_rmsnorm)
        self.has_residual = bool(has_residual)
        self.has_shared = cfg.shared_intermediate_size > 0
        self.num_experts_pad = max(16, _next_pow2(cfg.num_experts))
        self.target = target or detect_active_target()
        self.block_n_gu = int(block_n_gu)
        self.block_n_dn = int(block_n_dn)
        self.block_k = int(block_k)
        self.num_warps = (
            _default_num_warps(self.target, 128)
            if num_warps is None
            else int(num_warps)
        )

        self.num_ctas, self.waves_per_sm, self.residency = _select_safe_resident_ctas(
            self.target,
            num_warps=self.num_warps,
            estimated_regs=72,
            shared_memory_bytes=2048,
            desired_waves_per_sm=int(waves_per_sm),
        )

        off = 0
        self._arrived_off = off; off += 256
        self._phase_off = off; off += 256
        self._logits_off = off; off = align_up(off + self.num_experts_pad * 4, 256)
        self._ids_off = off; off = align_up(off + cfg.top_k * 4, 256)
        self._weights_off = off; off = align_up(off + cfg.top_k * 4, 256)
        self._ehidden_off = off; off = align_up(off + cfg.top_k * cfg.moe_intermediate_size * 2, 256)
        shared_sz = max(1, cfg.shared_intermediate_size)
        self._shidden_off = off; off = align_up(off + shared_sz * 2, 256)
        self._total_scratch = off

        self.arena = arena or get_shared_scratch_arena(
            self._total_scratch, device="cuda", pool_key=pool_key
        )
        self.arena.ensure_capacity(self._total_scratch)
        self._arrived = self.arena.view(self._arrived_off, (1,), tp.int32)
        self._phase = self.arena.view(self._phase_off, (1,), tp.int32)
        self._logits = self.arena.view(self._logits_off, (self.num_experts_pad,), tp.float32)
        self._topk_ids = self.arena.view(self._ids_off, (cfg.top_k,), tp.int32)
        self._topk_weights = self.arena.view(self._weights_off, (cfg.top_k,), tp.float32)
        self._expert_hidden = self.arena.view(
            self._ehidden_off, (cfg.top_k, cfg.moe_intermediate_size), tp.bfloat16
        )
        self._shared_hidden = self.arena.view(self._shidden_off, (shared_sz,), tp.bfloat16)
        self._arrived.zero_()
        self._phase.zero_()
        self.last_compiled_kernel: Any = None

    def __call__(
        self,
        x: tp.Tensor,
        w_router: tp.Tensor,
        w_gu_experts: tp.Tensor,
        w_dn_experts: tp.Tensor,
        *,
        rms_w: tp.Tensor | None = None,
        w_gu_shared: tp.Tensor | None = None,
        w_dn_shared: tp.Tensor | None = None,
        out: tp.Tensor | None = None,
    ) -> tp.Tensor:
        c = self.cfg
        x_1d = x.view(c.hidden_size)
        dst = out if out is not None else tp.empty_like(x)
        rms_arg = rms_w if rms_w is not None else x_1d
        s_gu_arg = w_gu_shared if w_gu_shared is not None else x_1d
        s_dn_arg = w_dn_shared if w_dn_shared is not None else x_1d
        _admit_and_launch_persistent_kernel(
            self,
            _persistent_decode_moe_bf16_kernel,
            (
                x_1d,
                rms_arg,
                w_router,
                w_gu_experts,
                w_dn_experts,
                s_gu_arg,
                s_dn_arg,
                self._logits,
                self._topk_ids,
                self._topk_weights,
                self._expert_hidden,
                self._shared_hidden,
                dst.view(c.hidden_size),
                self._arrived,
                self._phase,
                c.eps,
            ),
            dict(
                H=c.hidden_size,
                I_MOE=c.moe_intermediate_size,
                I_SHARED=max(1, c.shared_intermediate_size),
                NUM_EXPERTS=c.num_experts,
                NUM_EXPERTS_PAD=self.num_experts_pad,
                TOP_K=c.top_k,
                RENORM_TOPK=c.renormalize_topk,
                HAS_SHARED=self.has_shared,
                HAS_RMSNORM=self.has_rmsnorm,
                HAS_RESIDUAL=self.has_residual,
                BLOCK_N_GU=self.block_n_gu,
                BLOCK_N_DN=self.block_n_dn,
                BLOCK_K=self.block_k,
                num_warps=self.num_warps,
            ),
        )
        return dst


if triton_compat.triton is not None:

    @triton.jit
    def _persistent_decode_moe_w4a16_kernel(
        x_ptr,
        rms_w_ptr,
        w_router_ptr,
        w_gu_q_experts_ptr,
        w_gu_s_experts_ptr,
        w_dn_q_experts_ptr,
        w_dn_s_experts_ptr,
        w_gu_q_shared_ptr,
        w_gu_s_shared_ptr,
        w_dn_q_shared_ptr,
        w_dn_s_shared_ptr,
        router_logits_ptr,
        topk_ids_ptr,
        topk_weights_ptr,
        expert_hidden_ptr,
        shared_hidden_ptr,
        out_ptr,
        arrived_ptr,
        phase_ptr,
        eps,
        H: tl.constexpr,
        I_MOE: tl.constexpr,
        I_SHARED: tl.constexpr,
        GROUP_SIZE: tl.constexpr,
        NUM_EXPERTS: tl.constexpr,
        NUM_EXPERTS_PAD: tl.constexpr,
        TOP_K: tl.constexpr,
        RENORM_TOPK: tl.constexpr,
        HAS_SHARED: tl.constexpr,
        HAS_RMSNORM: tl.constexpr,
        HAS_RESIDUAL: tl.constexpr,
        NUM_CTAS: tl.constexpr,
        BLOCK_N_GU: tl.constexpr,
        BLOCK_N_DN: tl.constexpr,
        NUM_GROUPS_PER_STEP: tl.constexpr,
    ):
        """Single-launch W4A16 INT4 Sparse MoE decode megakernel (routed + shared experts)."""
        pid = tl.program_id(0)
        HALF_H: tl.constexpr = H // 2
        HALF_IM: tl.constexpr = I_MOE // 2
        HALF_IS: tl.constexpr = I_SHARED // 2
        G_H: tl.constexpr = H // GROUP_SIZE
        G_IM: tl.constexpr = I_MOE // GROUP_SIZE
        G_IS: tl.constexpr = I_SHARED // GROUP_SIZE
        HALF_G: tl.constexpr = GROUP_SIZE // 2
        STEP_G: tl.constexpr = NUM_GROUPS_PER_STEP
        STEP_HALF: tl.constexpr = STEP_G * HALF_G
        STEP_FULL: tl.constexpr = STEP_G * GROUP_SIZE

        local_idx = tl.arange(0, STEP_HALF)
        local_g = local_idx // HALF_G
        local_j = local_idx % HALF_G
        lo_delta = local_g * GROUP_SIZE + local_j
        hi_delta = lo_delta + HALF_G

        # Phase 0: Local RMSNorm + Cooperative BF16 Router GEMV
        inv_rms = 1.0
        if HAS_RMSNORM:
            sq_acc = tl.zeros((STEP_FULL,), dtype=tl.float32)
            for k0 in range(0, H, STEP_FULL):
                offs_k = tl.max_contiguous(
                    tl.multiple_of(k0 + tl.arange(0, STEP_FULL), STEP_FULL), STEP_FULL
                )
                mk = offs_k < H
                xv = tl.load(x_ptr + offs_k, mask=mk, other=0.0).to(tl.float32)
                sq_acc += xv * xv
            inv_rms = tl.rsqrt(tl.sum(sq_acc, axis=0) / H + eps)

        e_id = pid
        while e_id < NUM_EXPERTS:
            acc_r = tl.zeros((STEP_FULL,), dtype=tl.float32)
            for k0 in range(0, H, STEP_FULL):
                offs_k = tl.max_contiguous(
                    tl.multiple_of(k0 + tl.arange(0, STEP_FULL), STEP_FULL), STEP_FULL
                )
                mk = offs_k < H
                xv = tl.load(x_ptr + offs_k, mask=mk, other=0.0).to(tl.float32)
                if HAS_RMSNORM:
                    rw = tl.load(rms_w_ptr + offs_k, mask=mk, other=0.0).to(tl.float32)
                    xv = xv * inv_rms * rw
                wr = tl.load(w_router_ptr + e_id * H + offs_k, mask=mk, other=0.0).to(tl.float32)
                acc_r += wr * xv
            tl.store(router_logits_ptr + e_id, tl.sum(acc_r, axis=0))
            e_id += NUM_CTAS

        _grid_barrier(arrived_ptr, phase_ptr, NUM_CTAS)

        # Phase 1: In-Kernel Exact Top-K Softmax Selection
        if pid == 0:
            e_offs = tl.arange(0, NUM_EXPERTS_PAD)
            e_mask = e_offs < NUM_EXPERTS
            logits = tl.load(
                router_logits_ptr + e_offs,
                mask=e_mask,
                other=-1e30,
                cache_modifier=".cg",
            )
            max_l = tl.max(logits, axis=0)
            exp_l = tl.where(e_mask, tl.exp(logits - max_l), 0.0)
            probs = exp_l / tl.sum(exp_l, axis=0)

            work = tl.where(e_mask, probs, -1.0)
            weight_sum = 0.0
            for k_slot in range(TOP_K):
                best_val = tl.max(work, axis=0)
                is_best = (work == best_val) & e_mask
                best_idx = tl.min(tl.where(is_best, e_offs, NUM_EXPERTS_PAD), axis=0)
                tl.store(topk_ids_ptr + k_slot, best_idx.to(tl.int32))
                tl.store(topk_weights_ptr + k_slot, best_val)
                weight_sum += best_val
                work = tl.where(e_offs == best_idx, -1.0, work)

            if RENORM_TOPK:
                inv_sum = 1.0 / tl.maximum(weight_sum, 1e-12)
                for k_slot in range(TOP_K):
                    w_old = tl.load(topk_weights_ptr + k_slot)
                    tl.store(topk_weights_ptr + k_slot, w_old * inv_sum)

        _grid_barrier(arrived_ptr, phase_ptr, NUM_CTAS)

        # Phase 2: Persistent Multi-Expert (+ Optional Shared) W4A16 Gate/Up + SiLU*Up
        gu_q_stride = 2 * I_MOE * HALF_H
        gu_s_stride = 2 * I_MOE * G_H
        tiles_per_expert = tl.cdiv(I_MOE, BLOCK_N_GU)
        total_routed_tiles = TOP_K * tiles_per_expert
        shared_tiles = tl.cdiv(I_SHARED, BLOCK_N_GU) if HAS_SHARED else 0
        total_p2_tiles = total_routed_tiles + shared_tiles

        tile_id = pid
        while tile_id < total_p2_tiles:
            if tile_id < total_routed_tiles:
                k_slot = tile_id // tiles_per_expert
                local_tile = tile_id % tiles_per_expert
                expert_id = tl.load(topk_ids_ptr + k_slot, cache_modifier=".cg").to(tl.int64)
                offs_n = local_tile * BLOCK_N_GU + tl.arange(0, BLOCK_N_GU)
                mask_n = offs_n < I_MOE
                base_q = w_gu_q_experts_ptr + expert_id * gu_q_stride
                base_s = w_gu_s_experts_ptr + expert_id * gu_s_stride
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
                    x_lo = tl.load(x_ptr + k_lo, mask=mkp, other=0.0).to(tl.float32)
                    x_hi = tl.load(x_ptr + k_hi, mask=mkp, other=0.0).to(tl.float32)
                    if HAS_RMSNORM:
                        rw_lo = tl.load(rms_w_ptr + k_lo, mask=mkp, other=0.0).to(tl.float32)
                        rw_hi = tl.load(rms_w_ptr + k_hi, mask=mkp, other=0.0).to(tl.float32)
                        x_lo = x_lo * inv_rms * rw_lo
                        x_hi = x_hi * inv_rms * rw_hi
                    m2 = mask_n[:, None] & mkp[None, :]
                    pg = tl.load(
                        base_q + offs_n[:, None] * HALF_H + kp_offs[None, :],
                        mask=m2,
                        other=0,
                        eviction_policy="evict_first",
                    ).to(tl.int32)
                    pu = tl.load(
                        base_q + (offs_n[:, None] + I_MOE) * HALF_H + kp_offs[None, :],
                        mask=m2,
                        other=0,
                        eviction_policy="evict_first",
                    ).to(tl.int32)
                    sg = tl.load(
                        base_s + offs_n[:, None] * G_H + g_offs[None, :],
                        mask=m2,
                        other=0.0,
                        eviction_policy="evict_first",
                    ).to(tl.float32)
                    su = tl.load(
                        base_s + (offs_n[:, None] + I_MOE) * G_H + g_offs[None, :],
                        mask=m2,
                        other=0.0,
                        eviction_policy="evict_first",
                    ).to(tl.float32)
                    acc_g_2d += (
                        ((pg & 0x0F) - 8).to(tl.float32) * x_lo[None, :]
                        + (((pg >> 4) & 0x0F) - 8).to(tl.float32) * x_hi[None, :]
                    ) * sg
                    acc_u_2d += (
                        ((pu & 0x0F) - 8).to(tl.float32) * x_lo[None, :]
                        + (((pu >> 4) & 0x0F) - 8).to(tl.float32) * x_hi[None, :]
                    ) * su

                acc_g = tl.sum(acc_g_2d, axis=1)
                acc_u = tl.sum(acc_u_2d, axis=1)
                h_val = (acc_g * tl.sigmoid(acc_g)) * acc_u
                tl.store(
                    expert_hidden_ptr + k_slot * I_MOE + offs_n,
                    h_val.to(tl.bfloat16),
                    mask=mask_n,
                )
            else:
                s_tile = tile_id - total_routed_tiles
                offs_n = s_tile * BLOCK_N_GU + tl.arange(0, BLOCK_N_GU)
                mask_n = offs_n < I_SHARED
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
                    x_lo = tl.load(x_ptr + k_lo, mask=mkp, other=0.0).to(tl.float32)
                    x_hi = tl.load(x_ptr + k_hi, mask=mkp, other=0.0).to(tl.float32)
                    if HAS_RMSNORM:
                        rw_lo = tl.load(rms_w_ptr + k_lo, mask=mkp, other=0.0).to(tl.float32)
                        rw_hi = tl.load(rms_w_ptr + k_hi, mask=mkp, other=0.0).to(tl.float32)
                        x_lo = x_lo * inv_rms * rw_lo
                        x_hi = x_hi * inv_rms * rw_hi
                    m2 = mask_n[:, None] & mkp[None, :]
                    pg = tl.load(
                        w_gu_q_shared_ptr + offs_n[:, None] * HALF_H + kp_offs[None, :],
                        mask=m2,
                        other=0,
                        eviction_policy="evict_first",
                    ).to(tl.int32)
                    pu = tl.load(
                        w_gu_q_shared_ptr + (offs_n[:, None] + I_SHARED) * HALF_H + kp_offs[None, :],
                        mask=m2,
                        other=0,
                        eviction_policy="evict_first",
                    ).to(tl.int32)
                    sg = tl.load(
                        w_gu_s_shared_ptr + offs_n[:, None] * G_H + g_offs[None, :],
                        mask=m2,
                        other=0.0,
                        eviction_policy="evict_first",
                    ).to(tl.float32)
                    su = tl.load(
                        w_gu_s_shared_ptr + (offs_n[:, None] + I_SHARED) * G_H + g_offs[None, :],
                        mask=m2,
                        other=0.0,
                        eviction_policy="evict_first",
                    ).to(tl.float32)
                    acc_g_2d += (
                        ((pg & 0x0F) - 8).to(tl.float32) * x_lo[None, :]
                        + (((pg >> 4) & 0x0F) - 8).to(tl.float32) * x_hi[None, :]
                    ) * sg
                    acc_u_2d += (
                        ((pu & 0x0F) - 8).to(tl.float32) * x_lo[None, :]
                        + (((pu >> 4) & 0x0F) - 8).to(tl.float32) * x_hi[None, :]
                    ) * su
                acc_g = tl.sum(acc_g_2d, axis=1)
                acc_u = tl.sum(acc_u_2d, axis=1)
                h_val = (acc_g * tl.sigmoid(acc_g)) * acc_u
                tl.store(shared_hidden_ptr + offs_n, h_val.to(tl.bfloat16), mask=mask_n)
            tile_id += NUM_CTAS

        _grid_barrier(arrived_ptr, phase_ptr, NUM_CTAS)

        # Phase 3: Single-Pass Weighted W4A16 Multi-Expert Down + Shared + Residual
        dn_q_stride = H * HALF_IM
        dn_s_stride = H * G_IM
        num_dn_tiles = tl.cdiv(H, BLOCK_N_DN)
        tile_id = pid
        while tile_id < num_dn_tiles:
            offs_n = tile_id * BLOCK_N_DN + tl.arange(0, BLOCK_N_DN)
            mask_n = offs_n < H
            acc_total = tl.zeros((BLOCK_N_DN,), dtype=tl.float32)

            for k_slot in range(TOP_K):
                expert_id = tl.load(topk_ids_ptr + k_slot, cache_modifier=".cg").to(tl.int64)
                router_w = tl.load(topk_weights_ptr + k_slot, cache_modifier=".cg")
                base_q = w_dn_q_experts_ptr + expert_id * dn_q_stride
                base_s = w_dn_s_experts_ptr + expert_id * dn_s_stride
                h_base = expert_hidden_ptr + k_slot * I_MOE

                acc_e_2d = tl.zeros((BLOCK_N_DN, STEP_HALF), dtype=tl.float32)
                for g0 in range(0, G_IM, STEP_G):
                    kp_offs = tl.max_contiguous(
                        tl.multiple_of(g0 * HALF_G + local_idx, STEP_HALF), STEP_HALF
                    )
                    mkp = kp_offs < HALF_IM
                    g_offs = g0 + local_g
                    k_lo = g0 * GROUP_SIZE + lo_delta
                    k_hi = g0 * GROUP_SIZE + hi_delta
                    h_lo = tl.load(h_base + k_lo, mask=mkp, other=0.0, cache_modifier=".cg").to(
                        tl.float32
                    )
                    h_hi = tl.load(h_base + k_hi, mask=mkp, other=0.0, cache_modifier=".cg").to(
                        tl.float32
                    )
                    m2 = mask_n[:, None] & mkp[None, :]
                    pd = tl.load(
                        base_q + offs_n[:, None] * HALF_IM + kp_offs[None, :],
                        mask=m2,
                        other=0,
                        eviction_policy="evict_first",
                    ).to(tl.int32)
                    sd = tl.load(
                        base_s + offs_n[:, None] * G_IM + g_offs[None, :],
                        mask=m2,
                        other=0.0,
                        eviction_policy="evict_first",
                    ).to(tl.float32)
                    acc_e_2d += (
                        ((pd & 0x0F) - 8).to(tl.float32) * h_lo[None, :]
                        + (((pd >> 4) & 0x0F) - 8).to(tl.float32) * h_hi[None, :]
                    ) * sd
                acc_total += router_w * tl.sum(acc_e_2d, axis=1)

            if HAS_SHARED:
                acc_s_2d = tl.zeros((BLOCK_N_DN, STEP_HALF), dtype=tl.float32)
                for g0 in range(0, G_IS, STEP_G):
                    kp_offs = tl.max_contiguous(
                        tl.multiple_of(g0 * HALF_G + local_idx, STEP_HALF), STEP_HALF
                    )
                    mkp = kp_offs < HALF_IS
                    g_offs = g0 + local_g
                    k_lo = g0 * GROUP_SIZE + lo_delta
                    k_hi = g0 * GROUP_SIZE + hi_delta
                    h_lo = tl.load(
                        shared_hidden_ptr + k_lo, mask=mkp, other=0.0, cache_modifier=".cg"
                    ).to(tl.float32)
                    h_hi = tl.load(
                        shared_hidden_ptr + k_hi, mask=mkp, other=0.0, cache_modifier=".cg"
                    ).to(tl.float32)
                    m2 = mask_n[:, None] & mkp[None, :]
                    pd = tl.load(
                        w_dn_q_shared_ptr + offs_n[:, None] * HALF_IS + kp_offs[None, :],
                        mask=m2,
                        other=0,
                        eviction_policy="evict_first",
                    ).to(tl.int32)
                    sd = tl.load(
                        w_dn_s_shared_ptr + offs_n[:, None] * G_IS + g_offs[None, :],
                        mask=m2,
                        other=0.0,
                        eviction_policy="evict_first",
                    ).to(tl.float32)
                    acc_s_2d += (
                        ((pd & 0x0F) - 8).to(tl.float32) * h_lo[None, :]
                        + (((pd >> 4) & 0x0F) - 8).to(tl.float32) * h_hi[None, :]
                    ) * sd
                acc_total += tl.sum(acc_s_2d, axis=1)

            if HAS_RESIDUAL:
                res = tl.load(x_ptr + offs_n, mask=mask_n, other=0.0).to(tl.float32)
                acc_total += res
            tl.store(out_ptr + offs_n, acc_total.to(tl.bfloat16), mask=mask_n)
            tile_id += NUM_CTAS


class PersistentDecodeMoELayer_W4A16:
    """Single-launch W4A16 INT4 persistent cooperative Sparse MoE decode layer runner."""

    def __init__(
        self,
        cfg: MoELayerConfig,
        *,
        group_size: int = 128,
        has_rmsnorm: bool = True,
        has_residual: bool = True,
        target: TargetSpec | None = None,
        arena: SharedScratchArena | None = None,
        pool_key: str = "stax_moe_w4a16",
        block_n_gu: int = 4,
        block_n_dn: int = 4,
        num_groups_per_step: int | None = None,
        num_warps: int | None = None,
        waves_per_sm: int = 4,
    ) -> None:
        if triton_compat.triton is None:
            raise RuntimeError("Triton is required for PersistentDecodeMoELayer_W4A16")
        if cfg.top_k <= 0 or cfg.top_k > cfg.num_experts:
            raise ValueError(f"invalid top_k={cfg.top_k} for num_experts={cfg.num_experts}")
        self.cfg = cfg
        self.group_size = int(group_size)
        self.has_rmsnorm = bool(has_rmsnorm)
        self.has_residual = bool(has_residual)
        self.has_shared = cfg.shared_intermediate_size > 0
        self.num_experts_pad = max(16, _next_pow2(cfg.num_experts))
        self.target = target or detect_active_target()
        self.block_n_gu = int(block_n_gu)
        self.block_n_dn = int(block_n_dn)
        if num_groups_per_step is None:
            # Choose largest power-of-2 <= 4 that evenly divides all group counts
            # so every K-step executes unmasked 128-bit vectorized loads.
            g_counts = [cfg.hidden_size // self.group_size, cfg.moe_intermediate_size // self.group_size]
            if self.has_shared:
                g_counts.append(cfg.shared_intermediate_size // self.group_size)
            chosen = 1
            for cand in (4, 2, 1):
                if all(g > 0 and (g % cand) == 0 for g in g_counts):
                    chosen = cand
                    break
            self.num_groups_per_step = chosen
        else:
            self.num_groups_per_step = int(num_groups_per_step)
        self.num_warps = (
            _default_num_warps(self.target, 128)
            if num_warps is None
            else int(num_warps)
        )

        self.num_ctas, self.waves_per_sm, self.residency = _select_safe_resident_ctas(
            self.target,
            num_warps=self.num_warps,
            estimated_regs=80,
            shared_memory_bytes=2048,
            desired_waves_per_sm=int(waves_per_sm),
        )

        off = 0
        self._arrived_off = off; off += 256
        self._phase_off = off; off += 256
        self._logits_off = off; off = align_up(off + self.num_experts_pad * 4, 256)
        self._ids_off = off; off = align_up(off + cfg.top_k * 4, 256)
        self._weights_off = off; off = align_up(off + cfg.top_k * 4, 256)
        self._ehidden_off = off; off = align_up(off + cfg.top_k * cfg.moe_intermediate_size * 2, 256)
        shared_sz = max(self.group_size, cfg.shared_intermediate_size)
        self._shidden_off = off; off = align_up(off + shared_sz * 2, 256)
        self._total_scratch = off

        self.arena = arena or get_shared_scratch_arena(
            self._total_scratch, device="cuda", pool_key=pool_key
        )
        self.arena.ensure_capacity(self._total_scratch)
        self._arrived = self.arena.view(self._arrived_off, (1,), tp.int32)
        self._phase = self.arena.view(self._phase_off, (1,), tp.int32)
        self._logits = self.arena.view(self._logits_off, (self.num_experts_pad,), tp.float32)
        self._topk_ids = self.arena.view(self._ids_off, (cfg.top_k,), tp.int32)
        self._topk_weights = self.arena.view(self._weights_off, (cfg.top_k,), tp.float32)
        self._expert_hidden = self.arena.view(
            self._ehidden_off, (cfg.top_k, cfg.moe_intermediate_size), tp.bfloat16
        )
        self._shared_hidden = self.arena.view(self._shidden_off, (shared_sz,), tp.bfloat16)
        self._arrived.zero_()
        self._phase.zero_()
        self.last_compiled_kernel: Any = None

    def __call__(
        self,
        x: tp.Tensor,
        w_router: tp.Tensor,
        w_gu_q_experts: tp.Tensor,
        w_gu_s_experts: tp.Tensor,
        w_dn_q_experts: tp.Tensor,
        w_dn_s_experts: tp.Tensor,
        *,
        rms_w: tp.Tensor | None = None,
        w_gu_q_shared: tp.Tensor | None = None,
        w_gu_s_shared: tp.Tensor | None = None,
        w_dn_q_shared: tp.Tensor | None = None,
        w_dn_s_shared: tp.Tensor | None = None,
        out: tp.Tensor | None = None,
    ) -> tp.Tensor:
        c = self.cfg
        x_1d = x.view(c.hidden_size)
        dst = out if out is not None else tp.empty_like(x)
        rms_arg = rms_w if rms_w is not None else x_1d
        s_gu_q = w_gu_q_shared if w_gu_q_shared is not None else w_gu_q_experts
        s_gu_s = w_gu_s_shared if w_gu_s_shared is not None else w_gu_s_experts
        s_dn_q = w_dn_q_shared if w_dn_q_shared is not None else w_dn_q_experts
        s_dn_s = w_dn_s_shared if w_dn_s_shared is not None else w_dn_s_experts
        _admit_and_launch_persistent_kernel(
            self,
            _persistent_decode_moe_w4a16_kernel,
            (
                x_1d,
                rms_arg,
                w_router,
                w_gu_q_experts,
                w_gu_s_experts,
                w_dn_q_experts,
                w_dn_s_experts,
                s_gu_q,
                s_gu_s,
                s_dn_q,
                s_dn_s,
                self._logits,
                self._topk_ids,
                self._topk_weights,
                self._expert_hidden,
                self._shared_hidden,
                dst.view(c.hidden_size),
                self._arrived,
                self._phase,
                c.eps,
            ),
            dict(
                H=c.hidden_size,
                I_MOE=c.moe_intermediate_size,
                I_SHARED=max(self.group_size, c.shared_intermediate_size),
                GROUP_SIZE=self.group_size,
                NUM_EXPERTS=c.num_experts,
                NUM_EXPERTS_PAD=self.num_experts_pad,
                TOP_K=c.top_k,
                RENORM_TOPK=c.renormalize_topk,
                HAS_SHARED=self.has_shared,
                HAS_RMSNORM=self.has_rmsnorm,
                HAS_RESIDUAL=self.has_residual,
                BLOCK_N_GU=self.block_n_gu,
                BLOCK_N_DN=self.block_n_dn,
                NUM_GROUPS_PER_STEP=self.num_groups_per_step,
                num_warps=self.num_warps,
            ),
        )
        return dst


__all__ = [
    "MoELayerConfig",
    "PersistentDecodeMoELayer",
    "PersistentDecodeMoELayer_W4A16",
    "quantize_pack_w4a16_3d",
]
