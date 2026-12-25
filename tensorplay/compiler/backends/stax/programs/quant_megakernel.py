"""Quantized (W4A16 INT4 & FP8 E4M3) and Batched (B=1..16) Persistent Megakernels.

Extends Stax Gen-3's single-launch persistent cooperative megakernels with:
1. ``PersistentDecodeMLP_W4A16``: Contiguous split-half group-128 INT4 packed
   weights (2 nibbles/byte with contiguous low/high halves for 128-bit vector
   loads) dequantized in registers inside ONE persistent cooperative launch.
2. ``PersistentDecodeMLP_FP8``: Universal row-scaled ``float8_e4m3fn`` weights
   (native fp8e4nv on SM89+, branchless IEEE bit-unpack from ``uint8`` on SM80/86
   and other GPUs) dequantized in registers inside ONE persistent launch.
3. ``PersistentBatchedDecodeMLP``: Multi-token Tensor Core decode (``B = 1..16``)
   reusing streamed weight tiles across all active tokens in ONE launch.
"""

from __future__ import annotations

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


def quantize_pack_w4a16(
    weight: tp.Tensor,
    *,
    group_size: int = 128,
) -> tuple[tp.Tensor, tp.Tensor]:
    """Quantize ``[N, K]`` into contiguous split-half INT4 ``uint8[N, K//2]`` + ``bf16[N, K//G]``.

    Within each group of ``G`` elements (``HALF_G = G // 2`` bytes):
    - low nibble  ``packed[g, j] & 0x0F`` -> ``weight[g * G + j]`` (contiguous!)
    - high nibble ``packed[g, j] >> 4``   -> ``weight[g * G + HALF_G + j]`` (contiguous!)
    Contiguous split-half layout guarantees pure 128-bit vectorized loads for
    both weights and activations.
    """
    if weight.ndim != 2:
        raise ValueError(f"expected 2D weight [N, K], got {tuple(weight.shape)}")
    n, k = int(weight.shape[0]), int(weight.shape[1])
    if k % group_size != 0 or group_size % 2 != 0:
        raise ValueError(f"K={k} must be divisible by even group_size={group_size}")

    num_groups = k // group_size
    half_g = group_size // 2
    wf = weight.float().reshape(n, num_groups, group_size)
    max_abs = wf.abs().amax(dim=-1, keepdim=True).clamp(min=1e-8)
    scales = (max_abs / 7.0).squeeze(-1)  # [N, num_groups]
    q = (wf / scales.unsqueeze(-1)).round().clamp(-8, 7).to(tp.int32) + 8
    q_lo = q[..., :half_g]
    q_hi = q[..., half_g:]
    packed = ((q_lo & 0x0F) | ((q_hi & 0x0F) << 4)).to(tp.uint8).reshape(n, k // 2).contiguous()
    return packed, scales.to(tp.bfloat16).contiguous()


def dequantize_w4a16(
    packed: tp.Tensor,
    scales: tp.Tensor,
    *,
    group_size: int = 128,
) -> tp.Tensor:
    """Reference dequantization of ``quantize_pack_w4a16`` into BF16 ``[N, K]``."""
    n, half_k = int(packed.shape[0]), int(packed.shape[1])
    k = half_k * 2
    num_groups = k // group_size
    half_g = group_size // 2
    p = packed.reshape(n, num_groups, half_g).to(tp.int32)
    lo = (p & 0x0F) - 8
    hi = ((p >> 4) & 0x0F) - 8
    full = tp.cat([lo, hi], dim=-1).float()
    return (full * scales.float().unsqueeze(-1)).reshape(n, k).to(tp.bfloat16)


def quantize_fp8_rowwise(weight: tp.Tensor) -> tuple[tp.Tensor, tp.Tensor]:
    """Quantize ``[N, K]`` into ``float8_e4m3fn[N, K]`` + ``float32[N]`` scales."""
    wf = weight.float()
    max_abs = wf.abs().amax(dim=-1).clamp(min=1e-8)
    scales = (max_abs / 448.0).contiguous()
    q = (wf / scales.unsqueeze(-1)).clamp(-448.0, 448.0).to(tp.float8_e4m3fn).contiguous()
    return q, scales


if triton_compat.triton is not None:
    import triton
    import triton.language as tl

    @triton.jit
    def _decode_e4m3fn_u8_to_f32(u8_val):
        """Branchless IEEE FP8 E4M3FN (1s, 4e, 3m, bias=7) unpack from uint8 to FP32.

        Works on every GPU architecture (including SM80/SM86 without native
        fp8e4nv hardware instructions) with exact finite-value fidelity.
        """
        u = u8_val.to(tl.uint32)
        sign = (u & 0x80) << 24
        exp = (u >> 3) & 0x0F
        mant = u & 0x07
        # Normal numbers: exp in [1..15] -> fp32 exp = exp + (127 - 7) = exp + 120
        norm_bits = sign | ((exp + 120) << 23) | (mant << 20)
        norm_f = norm_bits.to(tl.float32, bitcast=True)
        # Subnormal numbers: exp == 0 -> (-1)^sign * mant * 2^-9
        sub_mag = mant.to(tl.float32) * (1.0 / 512.0)
        sub_f = tl.where((u & 0x80) != 0, -sub_mag, sub_mag)
        return tl.where(exp == 0, sub_f, norm_f)

    @triton.jit
    def _persistent_decode_mlp_w4a16_kernel(
        x_ptr,
        rms_w_ptr,
        w_gu_q_ptr,
        w_gu_s_ptr,
        w_dn_q_ptr,
        w_dn_s_ptr,
        hidden_scratch_ptr,
        out_ptr,
        arrived_ptr,
        phase_ptr,
        eps,
        H: tl.constexpr,
        I: tl.constexpr,
        GROUP_SIZE: tl.constexpr,
        NUM_CTAS: tl.constexpr,
        BLOCK_N_GU: tl.constexpr,
        BLOCK_N_DN: tl.constexpr,
        NUM_GROUPS_PER_STEP: tl.constexpr,
        HAS_RMSNORM: tl.constexpr,
        HAS_RESIDUAL: tl.constexpr,
    ):
        """Single-launch persistent W4A16 INT4 decode MLP megakernel.

        Processes ``NUM_GROUPS_PER_STEP`` quantization groups per K-step using
        contiguous split-half loads (pure 128-bit vectorized loads for both
        activations and packed nibbles).
        """
        pid = tl.program_id(0)
        HALF_H: tl.constexpr = H // 2
        HALF_I: tl.constexpr = I // 2
        G_H: tl.constexpr = H // GROUP_SIZE
        G_I: tl.constexpr = I // GROUP_SIZE
        HALF_G: tl.constexpr = GROUP_SIZE // 2
        STEP_G: tl.constexpr = NUM_GROUPS_PER_STEP
        STEP_HALF: tl.constexpr = STEP_G * HALF_G
        STEP_FULL: tl.constexpr = STEP_G * GROUP_SIZE

        # Phase 0: In-register RMSNorm inverse scale.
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

        # Precompute group-aligned offsets for [STEP_G, HALF_G] -> flat [STEP_HALF]
        local_idx = tl.arange(0, STEP_HALF)
        local_g = local_idx // HALF_G
        local_j = local_idx % HALF_G
        lo_delta = local_g * GROUP_SIZE + local_j
        hi_delta = lo_delta + HALF_G

        # Phase 1: Paired W4A16 Gate/Up GEMV + fused SiLU*Up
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

                x_lo = tl.load(x_ptr + k_lo, mask=mkp, other=0.0).to(tl.float32)
                x_hi = tl.load(x_ptr + k_hi, mask=mkp, other=0.0).to(tl.float32)
                if HAS_RMSNORM:
                    rw_lo = tl.load(rms_w_ptr + k_lo, mask=mkp, other=0.0).to(tl.float32)
                    rw_hi = tl.load(rms_w_ptr + k_hi, mask=mkp, other=0.0).to(tl.float32)
                    x_lo = x_lo * inv_rms * rw_lo
                    x_hi = x_hi * inv_rms * rw_hi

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

                acc_g_2d += (((pg & 0x0F) - 8).to(tl.float32) * x_lo[None, :] + (((pg >> 4) & 0x0F) - 8).to(tl.float32) * x_hi[None, :]) * sg
                acc_u_2d += (((pu & 0x0F) - 8).to(tl.float32) * x_lo[None, :] + (((pu >> 4) & 0x0F) - 8).to(tl.float32) * x_hi[None, :]) * su

            acc_g = tl.sum(acc_g_2d, axis=1)
            acc_u = tl.sum(acc_u_2d, axis=1)
            h_val = (acc_g * tl.sigmoid(acc_g)) * acc_u
            tl.store(hidden_scratch_ptr + offs_n, h_val.to(tl.bfloat16), mask=mask_n)
            tile_id += NUM_CTAS

        _grid_barrier(arrived_ptr, phase_ptr, NUM_CTAS)

        # Phase 2: W4A16 Down GEMV + Residual
        num_dn_tiles = tl.cdiv(H, BLOCK_N_DN)
        tile_id = pid
        while tile_id < num_dn_tiles:
            offs_n = tile_id * BLOCK_N_DN + tl.arange(0, BLOCK_N_DN)
            mask_n = offs_n < H
            acc_o_2d = tl.zeros((BLOCK_N_DN, STEP_HALF), dtype=tl.float32)

            for g0 in range(0, G_I, STEP_G):
                kp_offs = tl.max_contiguous(
                    tl.multiple_of(g0 * HALF_G + local_idx, STEP_HALF), STEP_HALF
                )
                mkp = kp_offs < HALF_I
                g_offs = g0 + local_g
                k_lo = g0 * GROUP_SIZE + lo_delta
                k_hi = g0 * GROUP_SIZE + hi_delta

                h_lo = tl.load(hidden_scratch_ptr + k_lo, mask=mkp, other=0.0).to(tl.float32)
                h_hi = tl.load(hidden_scratch_ptr + k_hi, mask=mkp, other=0.0).to(tl.float32)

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

                acc_o_2d += (((pd & 0x0F) - 8).to(tl.float32) * h_lo[None, :] + (((pd >> 4) & 0x0F) - 8).to(tl.float32) * h_hi[None, :]) * sd

            acc_o = tl.sum(acc_o_2d, axis=1)
            if HAS_RESIDUAL:
                res = tl.load(x_ptr + offs_n, mask=mask_n, other=0.0).to(tl.float32)
                acc_o += res
            tl.store(out_ptr + offs_n, acc_o.to(tl.bfloat16), mask=mask_n)
            tile_id += NUM_CTAS

    @triton.jit
    def _persistent_decode_mlp_fp8_kernel(
        x_ptr,
        rms_w_ptr,
        w_gu_u8_ptr,
        w_gu_s_ptr,
        w_dn_u8_ptr,
        w_dn_s_ptr,
        hidden_scratch_ptr,
        out_ptr,
        arrived_ptr,
        phase_ptr,
        eps,
        H: tl.constexpr,
        I: tl.constexpr,
        NUM_CTAS: tl.constexpr,
        BLOCK_N_GU: tl.constexpr,
        BLOCK_N_DN: tl.constexpr,
        BLOCK_K: tl.constexpr,
        HAS_RMSNORM: tl.constexpr,
        HAS_RESIDUAL: tl.constexpr,
    ):
        """Universal single-launch persistent FP8 E4M3FN row-scaled decode MLP megakernel."""
        pid = tl.program_id(0)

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
                xv = tl.load(x_ptr + offs_k, mask=mk, other=0.0).to(tl.float32)
                if HAS_RMSNORM:
                    rw = tl.load(rms_w_ptr + offs_k, mask=mk, other=0.0).to(tl.float32)
                    xv = xv * inv_rms * rw

                m2 = mask_n[:, None] & mk[None, :]
                wg_u8 = tl.load(
                    w_gu_u8_ptr + offs_n[:, None] * H + offs_k[None, :],
                    mask=m2,
                    other=0,
                    eviction_policy="evict_first",
                )
                wu_u8 = tl.load(
                    w_gu_u8_ptr + (offs_n[:, None] + I) * H + offs_k[None, :],
                    mask=m2,
                    other=0,
                    eviction_policy="evict_first",
                )
                wg = _decode_e4m3fn_u8_to_f32(wg_u8)
                wu = _decode_e4m3fn_u8_to_f32(wu_u8)
                acc_g_2d += wg * xv[None, :]
                acc_u_2d += wu * xv[None, :]

            sg = tl.load(w_gu_s_ptr + offs_n, mask=mask_n, other=1.0).to(tl.float32)
            su = tl.load(w_gu_s_ptr + offs_n + I, mask=mask_n, other=1.0).to(tl.float32)
            acc_g = tl.sum(acc_g_2d, axis=1) * sg
            acc_u = tl.sum(acc_u_2d, axis=1) * su
            h_val = (acc_g * tl.sigmoid(acc_g)) * acc_u
            tl.store(hidden_scratch_ptr + offs_n, h_val.to(tl.bfloat16), mask=mask_n)
            tile_id += NUM_CTAS

        _grid_barrier(arrived_ptr, phase_ptr, NUM_CTAS)

        num_dn_tiles = tl.cdiv(H, BLOCK_N_DN)
        tile_id = pid
        while tile_id < num_dn_tiles:
            offs_n = tile_id * BLOCK_N_DN + tl.arange(0, BLOCK_N_DN)
            mask_n = offs_n < H
            acc_o_2d = tl.zeros((BLOCK_N_DN, BLOCK_K), dtype=tl.float32)

            for k0 in range(0, I, BLOCK_K):
                offs_k = tl.max_contiguous(
                    tl.multiple_of(k0 + tl.arange(0, BLOCK_K), BLOCK_K), BLOCK_K
                )
                mk = offs_k < I
                hv = tl.load(hidden_scratch_ptr + offs_k, mask=mk, other=0.0).to(tl.float32)
                m2 = mask_n[:, None] & mk[None, :]
                wd_u8 = tl.load(
                    w_dn_u8_ptr + offs_n[:, None] * I + offs_k[None, :],
                    mask=m2,
                    other=0,
                    eviction_policy="evict_first",
                )
                wd = _decode_e4m3fn_u8_to_f32(wd_u8)
                acc_o_2d += wd * hv[None, :]

            sd = tl.load(w_dn_s_ptr + offs_n, mask=mask_n, other=1.0).to(tl.float32)
            acc_o = tl.sum(acc_o_2d, axis=1) * sd
            if HAS_RESIDUAL:
                res = tl.load(x_ptr + offs_n, mask=mask_n, other=0.0).to(tl.float32)
                acc_o += res
            tl.store(out_ptr + offs_n, acc_o.to(tl.bfloat16), mask=mask_n)
            tile_id += NUM_CTAS

    @triton.jit
    def _persistent_batched_decode_mlp_kernel(
        x_ptr,
        rms_w_ptr,
        w_gu_ptr,
        w_dn_ptr,
        hidden_scratch_ptr,
        out_ptr,
        arrived_ptr,
        phase_ptr,
        B_ACTUAL,
        eps,
        H: tl.constexpr,
        I: tl.constexpr,
        B_PAD: tl.constexpr,
        NUM_CTAS: tl.constexpr,
        BLOCK_N_GU: tl.constexpr,
        BLOCK_N_DN: tl.constexpr,
        BLOCK_K: tl.constexpr,
        HAS_RMSNORM: tl.constexpr,
        HAS_RESIDUAL: tl.constexpr,
    ):
        """Batched (B=1..16) persistent decode MLP megakernel reusing weights across all B tokens."""
        pid = tl.program_id(0)
        offs_b = tl.arange(0, B_PAD)
        mask_b = offs_b < B_ACTUAL

        inv_rms = tl.full((B_PAD,), 1.0, dtype=tl.float32)
        if HAS_RMSNORM:
            sq = tl.zeros((B_PAD, BLOCK_K), dtype=tl.float32)
            for k0 in range(0, H, BLOCK_K):
                offs_k = tl.max_contiguous(
                    tl.multiple_of(k0 + tl.arange(0, BLOCK_K), BLOCK_K), BLOCK_K
                )
                mk = offs_k < H
                xv = tl.load(
                    x_ptr + offs_b[:, None] * H + offs_k[None, :],
                    mask=mask_b[:, None] & mk[None, :],
                    other=0.0,
                ).to(tl.float32)
                sq += xv * xv
            inv_rms = tl.rsqrt(tl.sum(sq, axis=1) / H + eps)

        num_gu_tiles = tl.cdiv(I, BLOCK_N_GU)
        tile_id = pid
        while tile_id < num_gu_tiles:
            offs_n = tile_id * BLOCK_N_GU + tl.arange(0, BLOCK_N_GU)
            mask_n = offs_n < I
            acc_g = tl.zeros((B_PAD, BLOCK_N_GU), dtype=tl.float32)
            acc_u = tl.zeros((B_PAD, BLOCK_N_GU), dtype=tl.float32)

            for k0 in range(0, H, BLOCK_K):
                offs_k = tl.max_contiguous(
                    tl.multiple_of(k0 + tl.arange(0, BLOCK_K), BLOCK_K), BLOCK_K
                )
                mk = offs_k < H
                x_tile = tl.load(
                    x_ptr + offs_b[:, None] * H + offs_k[None, :],
                    mask=mask_b[:, None] & mk[None, :],
                    other=0.0,
                ).to(tl.float32)
                if HAS_RMSNORM:
                    rw = tl.load(rms_w_ptr + offs_k, mask=mk, other=0.0).to(tl.float32)
                    x_tile = x_tile * inv_rms[:, None] * rw[None, :]
                x_bf16 = x_tile.to(tl.bfloat16)

                m2 = mk[:, None] & mask_n[None, :]
                wg = tl.load(
                    w_gu_ptr + offs_n[None, :] * H + offs_k[:, None],
                    mask=m2,
                    other=0.0,
                    eviction_policy="evict_first",
                )
                wu = tl.load(
                    w_gu_ptr + (offs_n[None, :] + I) * H + offs_k[:, None],
                    mask=m2,
                    other=0.0,
                    eviction_policy="evict_first",
                )
                acc_g = tl.dot(x_bf16, wg, acc_g)
                acc_u = tl.dot(x_bf16, wu, acc_u)

            h_val = (acc_g * tl.sigmoid(acc_g)) * acc_u
            tl.store(
                hidden_scratch_ptr + offs_b[:, None] * I + offs_n[None, :],
                h_val.to(tl.bfloat16),
                mask=mask_b[:, None] & mask_n[None, :],
            )
            tile_id += NUM_CTAS

        _grid_barrier(arrived_ptr, phase_ptr, NUM_CTAS)

        num_dn_tiles = tl.cdiv(H, BLOCK_N_DN)
        tile_id = pid
        while tile_id < num_dn_tiles:
            offs_n = tile_id * BLOCK_N_DN + tl.arange(0, BLOCK_N_DN)
            mask_n = offs_n < H
            acc_o = tl.zeros((B_PAD, BLOCK_N_DN), dtype=tl.float32)

            for k0 in range(0, I, BLOCK_K):
                offs_k = tl.max_contiguous(
                    tl.multiple_of(k0 + tl.arange(0, BLOCK_K), BLOCK_K), BLOCK_K
                )
                mk = offs_k < I
                h_tile = tl.load(
                    hidden_scratch_ptr + offs_b[:, None] * I + offs_k[None, :],
                    mask=mask_b[:, None] & mk[None, :],
                    other=0.0,
                )
                m2 = mk[:, None] & mask_n[None, :]
                wd = tl.load(
                    w_dn_ptr + offs_n[None, :] * I + offs_k[:, None],
                    mask=m2,
                    other=0.0,
                    eviction_policy="evict_first",
                )
                acc_o = tl.dot(h_tile, wd, acc_o)

            if HAS_RESIDUAL:
                res = tl.load(
                    x_ptr + offs_b[:, None] * H + offs_n[None, :],
                    mask=mask_b[:, None] & mask_n[None, :],
                    other=0.0,
                ).to(tl.float32)
                acc_o += res
            tl.store(
                out_ptr + offs_b[:, None] * H + offs_n[None, :],
                acc_o.to(tl.bfloat16),
                mask=mask_b[:, None] & mask_n[None, :],
            )
            tile_id += NUM_CTAS


class PersistentDecodeMLP_W4A16:
    """Single-launch W4A16 group-quantized INT4 persistent decode MLP megakernel."""

    def __init__(
        self,
        hidden_size: int,
        intermediate_size: int,
        *,
        group_size: int = 128,
        eps: float = 1e-6,
        has_rmsnorm: bool = True,
        has_residual: bool = True,
        target: TargetSpec | None = None,
        arena: SharedScratchArena | None = None,
        pool_key: str = "stax_mega_w4a16",
        block_n_gu: int = 8,
        block_n_dn: int = 8,
        num_groups_per_step: int = 4,
        num_warps: int | None = None,
        waves_per_sm: int = 4,
    ) -> None:
        if triton_compat.triton is None:
            raise RuntimeError("Triton is required for PersistentDecodeMLP_W4A16")
        self.hidden_size = int(hidden_size)
        self.intermediate_size = int(intermediate_size)
        self.group_size = int(group_size)
        self.eps = float(eps)
        self.has_rmsnorm = bool(has_rmsnorm)
        self.has_residual = bool(has_residual)
        self.target = target or detect_active_target()
        self.block_n_gu = int(block_n_gu)
        self.block_n_dn = int(block_n_dn)
        self.num_groups_per_step = int(num_groups_per_step)
        self.num_warps = (
            _default_num_warps(self.target, 128)
            if num_warps is None
            else int(num_warps)
        )

        self.num_ctas, self.waves_per_sm, self.residency = _select_safe_resident_ctas(
            self.target,
            num_warps=self.num_warps,
            estimated_regs=64,
            shared_memory_bytes=2048,
            desired_waves_per_sm=int(waves_per_sm),
        )
        self._total_scratch = align_up(512 + self.intermediate_size * 2, 256)
        self.arena = arena or get_shared_scratch_arena(
            self._total_scratch, device="cuda", pool_key=pool_key
        )
        self.arena.ensure_capacity(self._total_scratch)
        self._arrived = self.arena.view(0, (1,), tp.int32)
        self._phase = self.arena.view(256, (1,), tp.int32)
        self._hidden = self.arena.view(512, (self.intermediate_size,), tp.bfloat16)
        self._arrived.zero_()
        self._phase.zero_()
        self.last_compiled_kernel: Any = None

    def __call__(
        self,
        x: tp.Tensor,
        w_gu_q: tp.Tensor,
        w_gu_s: tp.Tensor,
        w_dn_q: tp.Tensor,
        w_dn_s: tp.Tensor,
        rms_w: tp.Tensor | None = None,
        out: tp.Tensor | None = None,
    ) -> tp.Tensor:
        x_1d = x.view(self.hidden_size)
        dst = out if out is not None else tp.empty_like(x)
        rms_arg = rms_w if rms_w is not None else x_1d
        _admit_and_launch_persistent_kernel(
            self,
            _persistent_decode_mlp_w4a16_kernel,
            (
                x_1d,
                rms_arg,
                w_gu_q,
                w_gu_s,
                w_dn_q,
                w_dn_s,
                self._hidden,
                dst.view(self.hidden_size),
                self._arrived,
                self._phase,
                self.eps,
            ),
            dict(
                H=self.hidden_size,
                I=self.intermediate_size,
                GROUP_SIZE=self.group_size,
                BLOCK_N_GU=self.block_n_gu,
                BLOCK_N_DN=self.block_n_dn,
                NUM_GROUPS_PER_STEP=self.num_groups_per_step,
                HAS_RMSNORM=self.has_rmsnorm,
                HAS_RESIDUAL=self.has_residual,
                num_warps=self.num_warps,
            ),
        )
        return dst


class PersistentDecodeMLP_FP8:
    """Single-launch universal FP8 E4M3FN row-scaled persistent decode MLP megakernel."""

    def __init__(
        self,
        hidden_size: int,
        intermediate_size: int,
        *,
        eps: float = 1e-6,
        has_rmsnorm: bool = True,
        has_residual: bool = True,
        target: TargetSpec | None = None,
        arena: SharedScratchArena | None = None,
        pool_key: str = "stax_mega_fp8",
        block_n_gu: int = 8,
        block_n_dn: int = 8,
        block_k: int = 256,
        num_warps: int | None = None,
        waves_per_sm: int = 4,
    ) -> None:
        if triton_compat.triton is None:
            raise RuntimeError("Triton is required for PersistentDecodeMLP_FP8")
        self.hidden_size = int(hidden_size)
        self.intermediate_size = int(intermediate_size)
        self.eps = float(eps)
        self.has_rmsnorm = bool(has_rmsnorm)
        self.has_residual = bool(has_residual)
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
            estimated_regs=64,
            shared_memory_bytes=2048,
            desired_waves_per_sm=int(waves_per_sm),
        )
        self._total_scratch = align_up(512 + self.intermediate_size * 2, 256)
        self.arena = arena or get_shared_scratch_arena(
            self._total_scratch, device="cuda", pool_key=pool_key
        )
        self.arena.ensure_capacity(self._total_scratch)
        self._arrived = self.arena.view(0, (1,), tp.int32)
        self._phase = self.arena.view(256, (1,), tp.int32)
        self._hidden = self.arena.view(512, (self.intermediate_size,), tp.bfloat16)
        self._arrived.zero_()
        self._phase.zero_()
        self.last_compiled_kernel: Any = None

    def __call__(
        self,
        x: tp.Tensor,
        w_gu_q: tp.Tensor,
        w_gu_s: tp.Tensor,
        w_dn_q: tp.Tensor,
        w_dn_s: tp.Tensor,
        rms_w: tp.Tensor | None = None,
        out: tp.Tensor | None = None,
    ) -> tp.Tensor:
        x_1d = x.view(self.hidden_size)
        dst = out if out is not None else tp.empty_like(x)
        rms_arg = rms_w if rms_w is not None else x_1d
        _admit_and_launch_persistent_kernel(
            self,
            _persistent_decode_mlp_fp8_kernel,
            (
                x_1d,
                rms_arg,
                w_gu_q.view(tp.uint8),
                w_gu_s,
                w_dn_q.view(tp.uint8),
                w_dn_s,
                self._hidden,
                dst.view(self.hidden_size),
                self._arrived,
                self._phase,
                self.eps,
            ),
            dict(
                H=self.hidden_size,
                I=self.intermediate_size,
                BLOCK_N_GU=self.block_n_gu,
                BLOCK_N_DN=self.block_n_dn,
                BLOCK_K=self.block_k,
                HAS_RMSNORM=self.has_rmsnorm,
                HAS_RESIDUAL=self.has_residual,
                num_warps=self.num_warps,
            ),
        )
        return dst


class PersistentBatchedDecodeMLP:
    """Single-launch batched (B=1..16) persistent decode MLP megakernel using Tensor Cores."""

    def __init__(
        self,
        hidden_size: int,
        intermediate_size: int,
        *,
        max_batch: int = 16,
        eps: float = 1e-6,
        has_rmsnorm: bool = True,
        has_residual: bool = True,
        target: TargetSpec | None = None,
        arena: SharedScratchArena | None = None,
        pool_key: str = "stax_mega_batched",
        block_n_gu: int = 32,
        block_n_dn: int = 32,
        block_k: int = 64,
        num_warps: int | None = None,
        waves_per_sm: int = 2,
    ) -> None:
        if triton_compat.triton is None:
            raise RuntimeError("Triton is required for PersistentBatchedDecodeMLP")
        self.hidden_size = int(hidden_size)
        self.intermediate_size = int(intermediate_size)
        self.b_pad = 16 if max_batch <= 16 else 32
        self.eps = float(eps)
        self.has_rmsnorm = bool(has_rmsnorm)
        self.has_residual = bool(has_residual)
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
            estimated_regs=96,
            shared_memory_bytes=24576,
            desired_waves_per_sm=int(waves_per_sm),
        )
        self._total_scratch = align_up(512 + self.b_pad * self.intermediate_size * 2, 256)
        self.arena = arena or get_shared_scratch_arena(
            self._total_scratch, device="cuda", pool_key=pool_key
        )
        self.arena.ensure_capacity(self._total_scratch)
        self._arrived = self.arena.view(0, (1,), tp.int32)
        self._phase = self.arena.view(256, (1,), tp.int32)
        self._hidden = self.arena.view(512, (self.b_pad, self.intermediate_size), tp.bfloat16)
        self._arrived.zero_()
        self._phase.zero_()
        self.last_compiled_kernel: Any = None

    def __call__(
        self,
        x: tp.Tensor,
        w_gu: tp.Tensor,
        w_down: tp.Tensor,
        rms_w: tp.Tensor | None = None,
        out: tp.Tensor | None = None,
    ) -> tp.Tensor:
        if x.ndim != 2 or int(x.shape[1]) != self.hidden_size:
            raise ValueError(f"expected [B, {self.hidden_size}], got {tuple(x.shape)}")
        b_actual = int(x.shape[0])
        if b_actual > self.b_pad:
            raise ValueError(f"batch {b_actual} exceeds max_batch {self.b_pad}")
        dst = out if out is not None else tp.empty_like(x)
        rms_arg = rms_w if rms_w is not None else x[0]
        _admit_and_launch_persistent_kernel(
            self,
            _persistent_batched_decode_mlp_kernel,
            (
                x,
                rms_arg,
                w_gu,
                w_down,
                self._hidden,
                dst,
                self._arrived,
                self._phase,
                b_actual,
                self.eps,
            ),
            dict(
                H=self.hidden_size,
                I=self.intermediate_size,
                B_PAD=self.b_pad,
                BLOCK_N_GU=self.block_n_gu,
                BLOCK_N_DN=self.block_n_dn,
                BLOCK_K=self.block_k,
                HAS_RMSNORM=self.has_rmsnorm,
                HAS_RESIDUAL=self.has_residual,
                num_warps=self.num_warps,
            ),
        )
        return dst


__all__ = [
    "PersistentBatchedDecodeMLP",
    "PersistentDecodeMLP_FP8",
    "PersistentDecodeMLP_W4A16",
    "dequantize_w4a16",
    "quantize_fp8_rowwise",
    "quantize_pack_w4a16",
]
