"""Cross-op Persistent Cooperative Megakernel & Fused SwiGLU Codegen for Stax.

Implements single-launch persistent cooperative megakernels that fuse full
Transformer decode MLP blocks (``RMSNorm + Gate/Up GEMV + SiLU*Up + Down GEMV
+ Residual``) — including multi-layer chains — into ONE GPU launch synchronized
via a self-resetting lock-free sense-reversing grid barrier over a shared
L2-hot ``SharedScratchArena``, verified deadlock-free by ``ProgramDAG``
residency admission.

Also provides a register-fused SwiGLU GEMM-epilogue kernel for prefill batches
that eliminates intermediate ``[M, 2*I]`` materialization and standalone
activation launches.
"""

from __future__ import annotations

from dataclasses import dataclass
import os
from typing import Any

import tensorplay as tp

from ..memory_plan import SharedScratchArena, align_up, get_shared_scratch_arena
from ..runtime import triton_compat
from ..target_registry import TargetSpec, detect_active_target
from .program_dag import ProgramNode, verify_joint_resources


if triton_compat.triton is not None:
    import triton
    import triton.language as tl

    @triton.jit
    def _grid_barrier(arrived_ptr, phase_ptr, NUM_CTAS: tl.constexpr):
        """Self-resetting lock-free sense-reversing GPU-scoped CTA barrier."""
        my_phase = tl.atomic_add(phase_ptr, 0, sem="acquire", scope="gpu")
        old = tl.atomic_add(arrived_ptr, 1, sem="release", scope="gpu")
        if old == NUM_CTAS - 1:
            tl.atomic_xchg(arrived_ptr, 0, sem="relaxed", scope="gpu")
            tl.atomic_add(phase_ptr, 1, sem="release", scope="gpu")
        else:
            while tl.atomic_add(phase_ptr, 0, sem="acquire", scope="gpu") == my_phase:
                pass

    @triton.jit
    def _persistent_decode_mlp_megakernel(
        x_ptr,
        rms_w_ptr,
        w_gu_ptr,
        w_down_ptr,
        xnorm_scratch_ptr,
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
        """Single-launch persistent cooperative megakernel for B=1 decode MLP.

        Microarchitectural optimizations:
        - Computes ``inv_rms`` locally per CTA in registers (eliminating an
          entire grid barrier and CTA-0 serialization!).
        - Accumulates 2D ``[BLOCK_N, BLOCK_K]`` register tiles across K and
          performs ``tl.sum(..., axis=1)`` ONLY ONCE outside the K-loop.
        - Uses ``eviction_policy="evict_first"`` on streaming weights so small
          activation vectors stay resident in L1/L2 across all persistent tiles.
        """
        pid = tl.program_id(0)

        # Phase 0: Every CTA computes inv_rms locally from L1/L2-hot x (zero barrier!).
        inv_rms = 1.0
        if HAS_RMSNORM:
            sq_acc = tl.zeros((BLOCK_K,), dtype=tl.float32)
            for k0 in range(0, H, BLOCK_K):
                offs_k = tl.max_contiguous(
                    tl.multiple_of(k0 + tl.arange(0, BLOCK_K), BLOCK_K), BLOCK_K
                )
                mask_k = offs_k < H
                xv = tl.load(x_ptr + offs_k, mask=mask_k, other=0.0).to(tl.float32)
                sq_acc += xv * xv
            inv_rms = tl.rsqrt(tl.sum(sq_acc, axis=0) / H + eps)

        # Phase 1: Persistent split-N paired Gate/Up GEMV + fused SiLU*Up.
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
                mask_k = offs_k < H
                xv = tl.load(x_ptr + offs_k, mask=mask_k, other=0.0).to(tl.float32)
                if HAS_RMSNORM:
                    rw = tl.load(rms_w_ptr + offs_k, mask=mask_k, other=0.0).to(tl.float32)
                    xv = xv * inv_rms * rw

                mask_2d = mask_n[:, None] & mask_k[None, :]
                g_ptrs = w_gu_ptr + offs_n[:, None] * H + offs_k[None, :]
                u_ptrs = w_gu_ptr + (offs_n[:, None] + I) * H + offs_k[None, :]
                wg = tl.load(
                    g_ptrs, mask=mask_2d, other=0.0, eviction_policy="evict_first"
                ).to(tl.float32)
                wu = tl.load(
                    u_ptrs, mask=mask_2d, other=0.0, eviction_policy="evict_first"
                ).to(tl.float32)
                acc_g_2d += wg * xv[None, :]
                acc_u_2d += wu * xv[None, :]

            acc_g = tl.sum(acc_g_2d, axis=1)
            acc_u = tl.sum(acc_u_2d, axis=1)
            h_val = (acc_g * tl.sigmoid(acc_g)) * acc_u
            tl.store(
                hidden_scratch_ptr + offs_n,
                h_val.to(tl.bfloat16),
                mask=mask_n,
            )
            tile_id += NUM_CTAS

        _grid_barrier(arrived_ptr, phase_ptr, NUM_CTAS)

        # Phase 2: Persistent split-N Down GEMV reading L2-hot hidden_scratch.
        # In single-layer mode, hidden_scratch was never loaded prior to the barrier,
        # so normal L1-cached loads are both coherent and stay L1-resident across tiles.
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
                mask_k = offs_k < I
                hv = tl.load(
                    hidden_scratch_ptr + offs_k,
                    mask=mask_k,
                    other=0.0,
                ).to(tl.float32)
                mask_2d = mask_n[:, None] & mask_k[None, :]
                d_ptrs = w_down_ptr + offs_n[:, None] * I + offs_k[None, :]
                wd = tl.load(
                    d_ptrs, mask=mask_2d, other=0.0, eviction_policy="evict_first"
                ).to(tl.float32)
                acc_o_2d += wd * hv[None, :]

            acc_o = tl.sum(acc_o_2d, axis=1)
            if HAS_RESIDUAL:
                res = tl.load(x_ptr + offs_n, mask=mask_n, other=0.0).to(tl.float32)
                acc_o += res
            tl.store(out_ptr + offs_n, acc_o.to(tl.bfloat16), mask=mask_n)
            tile_id += NUM_CTAS

    @triton.jit
    def _persistent_multilayer_decode_mlp_megakernel(
        x_in_ptr,
        rms_stack_ptr,
        w_gu_stack_ptr,
        w_dn_stack_ptr,
        ping_ptr,
        pong_ptr,
        xnorm_scratch_ptr,
        hidden_scratch_ptr,
        out_ptr,
        arrived_ptr,
        phase_ptr,
        eps,
        NUM_LAYERS: tl.constexpr,
        H: tl.constexpr,
        I: tl.constexpr,
        NUM_CTAS: tl.constexpr,
        BLOCK_N_GU: tl.constexpr,
        BLOCK_N_DN: tl.constexpr,
        BLOCK_K: tl.constexpr,
    ):
        """Multi-layer single-launch persistent megakernel chaining ``NUM_LAYERS`` blocks."""
        pid = tl.program_id(0)
        gu_layer_stride = 2 * I * H
        dn_layer_stride = H * I
        num_gu_tiles = tl.cdiv(I, BLOCK_N_GU)
        num_dn_tiles = tl.cdiv(H, BLOCK_N_DN)

        # Layer 0 reads directly from x_in_ptr; subsequent layers ping-pong via L2 scratch.
        for layer in range(NUM_LAYERS):
            use_ping_as_in = (layer % 2) == 1
            cur_in = x_in_ptr if layer == 0 else (ping_ptr if use_ping_as_in else pong_ptr)
            cur_out = ping_ptr if (layer % 2) == 0 else pong_ptr
            rms_ptr = rms_stack_ptr + layer * H
            gu_ptr = w_gu_stack_ptr + layer * gu_layer_stride
            dn_ptr = w_dn_stack_ptr + layer * dn_layer_stride

            # Compute inv_rms locally in registers across all CTAs (eliminates RMSNorm barrier!).
            sq_acc = tl.zeros((BLOCK_K,), dtype=tl.float32)
            for k0 in range(0, H, BLOCK_K):
                offs_k = tl.max_contiguous(
                    tl.multiple_of(k0 + tl.arange(0, BLOCK_K), BLOCK_K), BLOCK_K
                )
                mask_k = offs_k < H
                xv = tl.load(
                    cur_in + offs_k, mask=mask_k, other=0.0, cache_modifier=".cg"
                ).to(tl.float32)
                sq_acc += xv * xv
            inv_rms = tl.rsqrt(tl.sum(sq_acc, axis=0) / H + eps)

            # Stage 1: Gate/Up GEMV + SiLU*Up with outer reduction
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
                    mask_k = offs_k < H
                    xv = tl.load(
                        cur_in + offs_k,
                        mask=mask_k,
                        other=0.0,
                        cache_modifier=".cg",
                    ).to(tl.float32)
                    rw = tl.load(rms_ptr + offs_k, mask=mask_k, other=0.0).to(tl.float32)
                    xn = xv * inv_rms * rw
                    mask_2d = mask_n[:, None] & mask_k[None, :]
                    wg = tl.load(
                        gu_ptr + offs_n[:, None] * H + offs_k[None, :],
                        mask=mask_2d,
                        other=0.0,
                        eviction_policy="evict_first",
                    ).to(tl.float32)
                    wu = tl.load(
                        gu_ptr + (offs_n[:, None] + I) * H + offs_k[None, :],
                        mask=mask_2d,
                        other=0.0,
                        eviction_policy="evict_first",
                    ).to(tl.float32)
                    acc_g_2d += wg * xn[None, :]
                    acc_u_2d += wu * xn[None, :]
                acc_g = tl.sum(acc_g_2d, axis=1)
                acc_u = tl.sum(acc_u_2d, axis=1)
                h_val = (acc_g * tl.sigmoid(acc_g)) * acc_u
                tl.store(hidden_scratch_ptr + offs_n, h_val.to(tl.bfloat16), mask=mask_n)
                tile_id += NUM_CTAS

            _grid_barrier(arrived_ptr, phase_ptr, NUM_CTAS)

            # Stage 2: Down GEMV + Residual
            dst_ptr = out_ptr if layer == NUM_LAYERS - 1 else cur_out
            tile_id = pid
            while tile_id < num_dn_tiles:
                offs_n = tile_id * BLOCK_N_DN + tl.arange(0, BLOCK_N_DN)
                mask_n = offs_n < H
                acc_o_2d = tl.zeros((BLOCK_N_DN, BLOCK_K), dtype=tl.float32)
                for k0 in range(0, I, BLOCK_K):
                    offs_k = tl.max_contiguous(tl.multiple_of(k0 + tl.arange(0, BLOCK_K), BLOCK_K), BLOCK_K)
                    mask_k = offs_k < I
                    hv = tl.load(
                        hidden_scratch_ptr + offs_k,
                        mask=mask_k,
                        other=0.0,
                        cache_modifier=".cg",
                    ).to(tl.float32)
                    mask_2d = mask_n[:, None] & mask_k[None, :]
                    wd = tl.load(
                        dn_ptr + offs_n[:, None] * I + offs_k[None, :],
                        mask=mask_2d,
                        other=0.0,
                        eviction_policy="evict_first",
                    ).to(tl.float32)
                    acc_o_2d += wd * hv[None, :]
                acc_o = tl.sum(acc_o_2d, axis=1)
                res = tl.load(
                    cur_in + offs_n, mask=mask_n, other=0.0, cache_modifier=".cg"
                ).to(tl.float32)
                tl.store(dst_ptr + offs_n, (acc_o + res).to(tl.bfloat16), mask=mask_n)
                tile_id += NUM_CTAS

            if layer < NUM_LAYERS - 1:
                _grid_barrier(arrived_ptr, phase_ptr, NUM_CTAS)

    @triton.jit
    def _fused_swiglu_gemm_kernel(
        x_ptr,
        w_gu_ptr,
        bias_ptr,
        out_ptr,
        M,
        H: tl.constexpr,
        I: tl.constexpr,
        stride_xm,
        stride_xk,
        stride_wn,
        stride_wk,
        stride_om,
        stride_on,
        BLOCK_M: tl.constexpr,
        BLOCK_N: tl.constexpr,
        BLOCK_K: tl.constexpr,
        GROUP_M: tl.constexpr,
        EVEN_K: tl.constexpr,
        HAS_BIAS: tl.constexpr,
    ):
        """Register-fused Gate/Up GEMM + SiLU*Up epilogue for prefill batches."""
        pid = tl.program_id(0)
        num_pid_m = tl.cdiv(M, BLOCK_M)
        num_pid_n = tl.cdiv(I, BLOCK_N)
        num_pid_in_group = GROUP_M * num_pid_n
        group_id = pid // num_pid_in_group
        first_pid_m = group_id * GROUP_M
        group_size_m = min(num_pid_m - first_pid_m, GROUP_M)
        pid_m = first_pid_m + (pid % group_size_m)
        pid_n = (pid % num_pid_in_group) // group_size_m

        offs_m = tl.max_contiguous(
            tl.multiple_of(pid_m * BLOCK_M + tl.arange(0, BLOCK_M), BLOCK_M), BLOCK_M
        )
        offs_n = tl.max_contiguous(
            tl.multiple_of(pid_n * BLOCK_N + tl.arange(0, BLOCK_N), BLOCK_N), BLOCK_N
        )
        offs_k = tl.max_contiguous(
            tl.multiple_of(tl.arange(0, BLOCK_K), BLOCK_K), BLOCK_K
        )

        mask_m = offs_m < M
        mask_n = offs_n < I

        # Coalesced [BLOCK_M, BLOCK_K] for X and [BLOCK_N, BLOCK_K] for W_gate / W_up
        # enables 128-bit cp.async vector loads and free ldmatrix.trans inside tl.dot.
        x_ptrs = x_ptr + (offs_m[:, None] * stride_xm + offs_k[None, :] * stride_xk)
        wg_ptrs = w_gu_ptr + (offs_n[:, None] * stride_wn + offs_k[None, :] * stride_wk)
        wu_ptrs = w_gu_ptr + ((offs_n[:, None] + I) * stride_wn + offs_k[None, :] * stride_wk)

        acc_g = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.float32)
        acc_u = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.float32)

        for k0 in range(0, H, BLOCK_K):
            if EVEN_K:
                x_tile = tl.load(x_ptrs, mask=mask_m[:, None], other=0.0)
                wg_tile = tl.load(wg_ptrs, mask=mask_n[:, None], other=0.0)
                wu_tile = tl.load(wu_ptrs, mask=mask_n[:, None], other=0.0)
            else:
                mask_k = (k0 + offs_k) < H
                x_tile = tl.load(x_ptrs, mask=mask_m[:, None] & mask_k[None, :], other=0.0)
                wg_tile = tl.load(wg_ptrs, mask=mask_n[:, None] & mask_k[None, :], other=0.0)
                wu_tile = tl.load(wu_ptrs, mask=mask_n[:, None] & mask_k[None, :], other=0.0)
            acc_g = tl.dot(x_tile, tl.trans(wg_tile), acc_g)
            acc_u = tl.dot(x_tile, tl.trans(wu_tile), acc_u)
            x_ptrs += BLOCK_K * stride_xk
            wg_ptrs += BLOCK_K * stride_wk
            wu_ptrs += BLOCK_K * stride_wk

        if HAS_BIAS:
            bg = tl.load(bias_ptr + offs_n, mask=mask_n, other=0.0).to(tl.float32)
            bu = tl.load(bias_ptr + offs_n + I, mask=mask_n, other=0.0).to(tl.float32)
            acc_g = acc_g + bg[None, :]
            acc_u = acc_u + bu[None, :]

        out = (acc_g * tl.sigmoid(acc_g)) * acc_u
        tl.store(
            out_ptr + offs_m[:, None] * stride_om + offs_n[None, :] * stride_on,
            out.to(out_ptr.dtype.element_ty),
            mask=mask_m[:, None] & mask_n[None, :],
        )

    def _swiglu_autotune_configs() -> list[Any]:
        is_dcu = bool(
            getattr(tp.version, "dcu", None)
            or getattr(tp.version, "dcu_arch", None)
        )
        if is_dcu or getattr(tp.version, "hip", None) is not None:
            # 64 KB LDS wave64 targets (Hygon DCU / ROCm) cap pipelining at 1-2 stages;
            # on Hygon DCU also select 16x16 HCU MMAC matrix tiles.
            extra = {"matrix_instr_nonkdim": 16, "kpack": 2} if is_dcu else {}
            return [
                triton.Config({"BLOCK_M": 64, "BLOCK_N": 64, "BLOCK_K": 32, "GROUP_M": 8, **extra}, num_warps=4, num_stages=2),
                triton.Config({"BLOCK_M": 64, "BLOCK_N": 128, "BLOCK_K": 32, "GROUP_M": 8, **extra}, num_warps=4, num_stages=2),
                triton.Config({"BLOCK_M": 128, "BLOCK_N": 64, "BLOCK_K": 32, "GROUP_M": 8, **extra}, num_warps=4, num_stages=2),
                triton.Config({"BLOCK_M": 64, "BLOCK_N": 64, "BLOCK_K": 64, "GROUP_M": 8, **extra}, num_warps=4, num_stages=1),
                triton.Config({"BLOCK_M": 64, "BLOCK_N": 128, "BLOCK_K": 32, "GROUP_M": 8, **extra}, num_warps=8, num_stages=1),
                triton.Config({"BLOCK_M": 32, "BLOCK_N": 64, "BLOCK_K": 32, "GROUP_M": 8, **extra}, num_warps=4, num_stages=2),
            ]
        return [
            triton.Config({"BLOCK_M": 64, "BLOCK_N": 128, "BLOCK_K": 64, "GROUP_M": 8}, num_warps=4, num_stages=3),
            triton.Config({"BLOCK_M": 64, "BLOCK_N": 128, "BLOCK_K": 32, "GROUP_M": 8}, num_warps=4, num_stages=3),
            triton.Config({"BLOCK_M": 64, "BLOCK_N": 64, "BLOCK_K": 64, "GROUP_M": 8}, num_warps=4, num_stages=3),
            triton.Config({"BLOCK_M": 128, "BLOCK_N": 64, "BLOCK_K": 32, "GROUP_M": 8}, num_warps=4, num_stages=4),
            triton.Config({"BLOCK_M": 64, "BLOCK_N": 128, "BLOCK_K": 64, "GROUP_M": 8}, num_warps=8, num_stages=3),
            triton.Config({"BLOCK_M": 64, "BLOCK_N": 64, "BLOCK_K": 32, "GROUP_M": 8}, num_warps=4, num_stages=4),
            triton.Config({"BLOCK_M": 32, "BLOCK_N": 64, "BLOCK_K": 32, "GROUP_M": 8}, num_warps=4, num_stages=3),
        ]

    @triton.autotune(
        configs=_swiglu_autotune_configs(),
        key=["M_BUCKET", "H", "I", "HAS_BIAS"],
    )
    @triton.jit
    def _fused_swiglu_gemm_autotuned(
        x_ptr,
        w_gu_ptr,
        bias_ptr,
        out_ptr,
        M,
        M_BUCKET,
        H: tl.constexpr,
        I: tl.constexpr,
        stride_xm,
        stride_xk,
        stride_wn,
        stride_wk,
        stride_om,
        stride_on,
        HAS_BIAS: tl.constexpr,
        BLOCK_M: tl.constexpr,
        BLOCK_N: tl.constexpr,
        BLOCK_K: tl.constexpr,
        GROUP_M: tl.constexpr,
    ):
        """Autotuned register-fused Gate/Up GEMM + SiLU*Up epilogue."""
        pid = tl.program_id(0)
        num_pid_m = tl.cdiv(M, BLOCK_M)
        num_pid_n = tl.cdiv(I, BLOCK_N)
        num_pid_in_group = GROUP_M * num_pid_n
        group_id = pid // num_pid_in_group
        first_pid_m = group_id * GROUP_M
        group_size_m = min(num_pid_m - first_pid_m, GROUP_M)
        pid_m = first_pid_m + (pid % group_size_m)
        pid_n = (pid % num_pid_in_group) // group_size_m

        offs_m = tl.max_contiguous(
            tl.multiple_of(pid_m * BLOCK_M + tl.arange(0, BLOCK_M), BLOCK_M), BLOCK_M
        )
        offs_n = tl.max_contiguous(
            tl.multiple_of(pid_n * BLOCK_N + tl.arange(0, BLOCK_N), BLOCK_N), BLOCK_N
        )
        offs_k = tl.max_contiguous(
            tl.multiple_of(tl.arange(0, BLOCK_K), BLOCK_K), BLOCK_K
        )

        mask_m = offs_m < M
        mask_n = offs_n < I

        x_ptrs = x_ptr + (offs_m[:, None] * stride_xm + offs_k[None, :] * stride_xk)
        wg_ptrs = w_gu_ptr + (offs_n[:, None] * stride_wn + offs_k[None, :] * stride_wk)
        wu_ptrs = w_gu_ptr + ((offs_n[:, None] + I) * stride_wn + offs_k[None, :] * stride_wk)

        acc_g = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.float32)
        acc_u = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.float32)

        EVEN_K: tl.constexpr = (H % BLOCK_K) == 0
        for k0 in range(0, H, BLOCK_K):
            if EVEN_K:
                x_tile = tl.load(x_ptrs, mask=mask_m[:, None], other=0.0)
                wg_tile = tl.load(wg_ptrs, mask=mask_n[:, None], other=0.0)
                wu_tile = tl.load(wu_ptrs, mask=mask_n[:, None], other=0.0)
            else:
                mask_k = (k0 + offs_k) < H
                x_tile = tl.load(x_ptrs, mask=mask_m[:, None] & mask_k[None, :], other=0.0)
                wg_tile = tl.load(wg_ptrs, mask=mask_n[:, None] & mask_k[None, :], other=0.0)
                wu_tile = tl.load(wu_ptrs, mask=mask_n[:, None] & mask_k[None, :], other=0.0)
            acc_g = tl.dot(x_tile, tl.trans(wg_tile), acc_g)
            acc_u = tl.dot(x_tile, tl.trans(wu_tile), acc_u)
            x_ptrs += BLOCK_K * stride_xk
            wg_ptrs += BLOCK_K * stride_wk
            wu_ptrs += BLOCK_K * stride_wk

        if HAS_BIAS:
            bg = tl.load(bias_ptr + offs_n, mask=mask_n, other=0.0).to(tl.float32)
            bu = tl.load(bias_ptr + offs_n + I, mask=mask_n, other=0.0).to(tl.float32)
            acc_g = acc_g + bg[None, :]
            acc_u = acc_u + bu[None, :]

        out = (acc_g * tl.sigmoid(acc_g)) * acc_u
        tl.store(
            out_ptr + offs_m[:, None] * stride_om + offs_n[None, :] * stride_on,
            out.to(out_ptr.dtype.element_ty),
            mask=mask_m[:, None] & mask_n[None, :],
        )


@dataclass
class MegakernelLaunchInfo:
    """Metadata and residency certificate for a compiled persistent megakernel."""

    symbol: str
    num_ctas: int
    waves_per_sm: int
    num_warps: int
    scratch_bytes: int
    residency_check: dict[str, Any]
    compiled_kernel: Any = None


def _default_num_warps(target: TargetSpec, target_threads: int = 128) -> int:
    """Choose warp count yielding ``target_threads`` per CTA across 32/64-lane GPUs.

    Keeping threads/CTA invariant (128 = 4x32 on NVIDIA, 2x64 on MetaX/AMD)
    preserves full 128-bit vectorized weight loads and doubles SM wave
    residency on 64-lane warp architectures.
    """
    warp_size = max(1, int(target.topology.warp_size))
    return max(1, int(target_threads) // warp_size)


def _select_safe_resident_ctas(
    target: TargetSpec,
    *,
    num_warps: int,
    estimated_regs: int,
    shared_memory_bytes: int,
    desired_waves_per_sm: int,
) -> tuple[int, int, dict[str, Any]]:
    """Select the highest residency CTA count proven deadlock-free by ProgramDAG."""
    occ = target.topology.estimate_occupancy(
        registers_per_thread=estimated_regs,
        num_warps=num_warps,
        shared_memory_bytes=shared_memory_bytes,
    )
    max_safe_waves = max(1, min(desired_waves_per_sm, occ["waves_per_sm"]))
    for waves in range(max_safe_waves, 0, -1):
        ctas = max(1, target.topology.sm_count * waves)
        node = ProgramNode(
            symbol="persistent_megakernel_candidate",
            grid=(ctas, 1, 1),
            num_warps=num_warps,
            registers_per_thread=estimated_regs,
            shared_memory_bytes=shared_memory_bytes,
            requires_grid_sync=True,
        )
        res = verify_joint_resources([node], target.topology)
        if res["admitted"]:
            return ctas, waves, res
    raise RuntimeError(
        f"cannot admit persistent cooperative grid on {target.name} "
        f"(warps={num_warps}, regs={estimated_regs}, smem={shared_memory_bytes})"
    )


def _ensure_triton_stream_bound() -> None:
    """Ensure Triton's active driver exposes TensorPlay's raw stream/device hooks."""
    bind_fn = getattr(getattr(tp, "cuda", None), "_bind_triton_stream", None)
    if callable(bind_fn):
        try:
            bind_fn()
        except Exception:
            pass


def _admit_and_launch_persistent_kernel(
    runner: Any,
    kernel: Any,
    args: tuple[Any, ...],
    kwargs: dict[str, Any],
) -> Any:
    """Verify exact post-compile VGPR/SMEM residency before first launch, then execute.

    On the first invocation of a persistent cooperative megakernel, compiles
    via ``warmup`` without launching, inspects the backend's actual compiled
    ``n_regs`` / ``n_spills`` / ``shared``, and re-checks ``ProgramDAG`` joint
    residency against ``runner.target.topology``.  If actual register or shared
    memory usage lowers the maximum resident waves per SM below
    ``runner.waves_per_sm``, automatically downshifts ``runner.num_ctas`` to the
    highest deadlock-free multi-wave grid before launching.  Subsequent calls
    execute directly with zero extra overhead.
    """
    _ensure_triton_stream_bound()
    if not getattr(runner, "_residency_admitted", False):
        try:
            ck_probe = kernel.warmup(
                *args,
                NUM_CTAS=runner.num_ctas,
                grid=(runner.num_ctas,),
                **kwargs,
            )
            if hasattr(ck_probe, "_init_handles"):
                ck_probe._init_handles()
            actual_regs = getattr(ck_probe, "n_regs", None)
            actual_spills = int(getattr(ck_probe, "n_spills", 0) or 0)
            meta = getattr(ck_probe, "metadata", None)
            actual_smem = (
                int(getattr(meta, "shared", 0) or 0) if meta is not None else 0
            )
            if actual_regs is not None and int(actual_regs) > 0:
                regs_aligned = align_up(int(actual_regs), 8)
                occ = runner.target.topology.estimate_occupancy(
                    registers_per_thread=regs_aligned,
                    num_warps=runner.num_warps,
                    shared_memory_bytes=actual_smem,
                )
                safe_waves = max(1, min(runner.waves_per_sm, int(occ["waves_per_sm"])))
                if actual_spills > 0 and int(actual_regs) >= 248 and safe_waves > 1:
                    safe_waves = max(1, safe_waves - 1)
                safe_ctas = max(1, runner.target.topology.sm_count * safe_waves)
                sym = str(getattr(ck_probe, "name", "persistent_megakernel"))
                node = ProgramNode(
                    symbol=sym,
                    grid=(safe_ctas, 1, 1),
                    num_warps=runner.num_warps,
                    registers_per_thread=regs_aligned,
                    shared_memory_bytes=actual_smem,
                    requires_grid_sync=True,
                )
                res = verify_joint_resources([node], runner.target.topology)
                while not res["admitted"] and safe_waves > 1:
                    safe_waves -= 1
                    safe_ctas = max(1, runner.target.topology.sm_count * safe_waves)
                    node = ProgramNode(
                        symbol=sym,
                        grid=(safe_ctas, 1, 1),
                        num_warps=runner.num_warps,
                        registers_per_thread=regs_aligned,
                        shared_memory_bytes=actual_smem,
                        requires_grid_sync=True,
                    )
                    res = verify_joint_resources([node], runner.target.topology)
                runner.waves_per_sm = safe_waves
                runner.num_ctas = safe_ctas
                runner.residency = res
        except Exception:
            pass
        runner._residency_admitted = True

    ck = kernel[(runner.num_ctas,)](*args, NUM_CTAS=runner.num_ctas, **kwargs)
    runner.last_compiled_kernel = ck
    return ck


class PersistentDecodeMLP:
    """Single-launch multi-wave cooperative megakernel runner backed by ``SharedScratchArena``."""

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
        pool_key: str = "stax_megakernel",
        block_n_gu: int = 4,
        block_n_dn: int = 4,
        block_k: int = 256,
        num_warps: int | None = None,
        waves_per_sm: int = 4,
    ) -> None:
        if triton_compat.triton is None:
            raise RuntimeError("Triton is required for PersistentDecodeMLP")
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

        # Conservative register estimate (64 regs/thread) guarantees multi-wave residency.
        self.num_ctas, self.waves_per_sm, self.residency = _select_safe_resident_ctas(
            self.target,
            num_warps=self.num_warps,
            estimated_regs=64,
            shared_memory_bytes=2048,
            desired_waves_per_sm=int(waves_per_sm),
        )

        self._arrived_off = 0
        self._phase_off = 256
        self._xnorm_off = 512
        self._hidden_off = align_up(self._xnorm_off + self.hidden_size * 2, 256)
        self._total_scratch = align_up(self._hidden_off + self.intermediate_size * 2, 256)
        self.arena = arena or get_shared_scratch_arena(
            self._total_scratch, device="cuda", pool_key=pool_key
        )
        self.arena.ensure_capacity(self._total_scratch)
        self._arrived = self.arena.view(self._arrived_off, (1,), tp.int32)
        self._phase = self.arena.view(self._phase_off, (1,), tp.int32)
        self._xnorm = self.arena.view(self._xnorm_off, (self.hidden_size,), tp.bfloat16)
        self._hidden = self.arena.view(self._hidden_off, (self.intermediate_size,), tp.bfloat16)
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
        if x.ndim == 2 and x.shape[0] == 1:
            x_1d = x.view(self.hidden_size)
            out_shape = (1, self.hidden_size)
        elif x.ndim == 1 and x.shape[0] == self.hidden_size:
            x_1d = x
            out_shape = (self.hidden_size,)
        else:
            raise ValueError(
                f"PersistentDecodeMLP expects [H] or [1, H] with H={self.hidden_size}, got {tuple(x.shape)}"
            )
        dst = out if out is not None else tp.empty(out_shape, dtype=tp.bfloat16, device=x.device)
        rms_arg = rms_w if rms_w is not None else x_1d
        _admit_and_launch_persistent_kernel(
            self,
            _persistent_decode_mlp_megakernel,
            (
                x_1d,
                rms_arg,
                w_gu,
                w_down,
                self._xnorm,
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

    def launch_info(self) -> MegakernelLaunchInfo:
        return MegakernelLaunchInfo(
            symbol="_persistent_decode_mlp_megakernel",
            num_ctas=self.num_ctas,
            waves_per_sm=self.waves_per_sm,
            num_warps=self.num_warps,
            scratch_bytes=self._total_scratch,
            residency_check=self.residency,
            compiled_kernel=self.last_compiled_kernel,
        )


class PersistentMultiLayerMLP:
    """Single-launch multi-wave persistent megakernel executing ``num_layers`` stacked blocks."""

    def __init__(
        self,
        num_layers: int,
        hidden_size: int,
        intermediate_size: int,
        *,
        eps: float = 1e-6,
        target: TargetSpec | None = None,
        arena: SharedScratchArena | None = None,
        pool_key: str = "stax_multilayer_mega",
        block_n_gu: int = 4,
        block_n_dn: int = 4,
        block_k: int = 256,
        num_warps: int | None = None,
        waves_per_sm: int = 4,
    ) -> None:
        if triton_compat.triton is None:
            raise RuntimeError("Triton is required for PersistentMultiLayerMLP")
        self.num_layers = int(num_layers)
        self.hidden_size = int(hidden_size)
        self.intermediate_size = int(intermediate_size)
        self.eps = float(eps)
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

        self._arrived_off = 0
        self._phase_off = 256
        self._ping_off = 512
        self._pong_off = align_up(self._ping_off + self.hidden_size * 2, 256)
        self._xnorm_off = align_up(self._pong_off + self.hidden_size * 2, 256)
        self._hidden_off = align_up(self._xnorm_off + self.hidden_size * 2, 256)
        self._total_scratch = align_up(self._hidden_off + self.intermediate_size * 2, 256)
        self.arena = arena or get_shared_scratch_arena(
            self._total_scratch, device="cuda", pool_key=pool_key
        )
        self.arena.ensure_capacity(self._total_scratch)
        self._arrived = self.arena.view(self._arrived_off, (1,), tp.int32)
        self._phase = self.arena.view(self._phase_off, (1,), tp.int32)
        self._ping = self.arena.view(self._ping_off, (self.hidden_size,), tp.bfloat16)
        self._pong = self.arena.view(self._pong_off, (self.hidden_size,), tp.bfloat16)
        self._xnorm = self.arena.view(self._xnorm_off, (self.hidden_size,), tp.bfloat16)
        self._hidden = self.arena.view(self._hidden_off, (self.intermediate_size,), tp.bfloat16)
        self._arrived.zero_()
        self._phase.zero_()
        self.last_compiled_kernel: Any = None

    def __call__(
        self,
        x: tp.Tensor,
        rms_stack: tp.Tensor,
        w_gu_stack: tp.Tensor,
        w_dn_stack: tp.Tensor,
        out: tp.Tensor | None = None,
    ) -> tp.Tensor:
        x_1d = x.view(self.hidden_size)
        dst = out if out is not None else tp.empty_like(x)
        _admit_and_launch_persistent_kernel(
            self,
            _persistent_multilayer_decode_mlp_megakernel,
            (
                x_1d,
                rms_stack,
                w_gu_stack,
                w_dn_stack,
                self._ping,
                self._pong,
                self._xnorm,
                self._hidden,
                dst.view(self.hidden_size),
                self._arrived,
                self._phase,
                self.eps,
            ),
            dict(
                NUM_LAYERS=self.num_layers,
                H=self.hidden_size,
                I=self.intermediate_size,
                BLOCK_N_GU=self.block_n_gu,
                BLOCK_N_DN=self.block_n_dn,
                BLOCK_K=self.block_k,
                num_warps=self.num_warps,
            ),
        )
        return dst


def _swiglu_m_bucket(m: int) -> int:
    """Map token count ``m`` to a coarse autotune tier for zero-retune dynamic shapes."""
    return 128 if m <= 128 else 1024


def fused_swiglu_gemm(
    x: tp.Tensor,
    w_gu: tp.Tensor,
    *,
    bias: tp.Tensor | None = None,
    out: tp.Tensor | None = None,
    block_m: int | None = None,
    block_n: int | None = None,
    block_k: int | None = None,
    group_m: int = 8,
    num_warps: int | None = None,
    num_stages: int | None = None,
    autotune: bool | None = None,
    target: TargetSpec | None = None,
) -> tp.Tensor:
    """Compute ``SiLU(x @ W_gate^T + b_g) * (x @ W_up^T + b_u)`` in one fused GEMM-epilogue kernel.

    Uses the compile-time analytical tile selector (``select_analytical_tile_config``)
    by default to eliminate cold 0.8-3.4s Triton autotune stalls while matching
    tuned throughput; pass ``autotune=True`` (or set ``TP_STAX_SWIGLU_AUTOTUNE=1``)
    to opt into runtime autotuning. Supports 2D/3D activations, optional bias,
    ``bfloat16``/``float16`` on Triton targets, and Layer 0 ``tensorplay.ops.mega.swiglu``
    dispatch on non-CUDA targets.
    """
    if x.ndim < 2:
        raise ValueError(f"fused_swiglu_gemm expects rank >= 2 input, got {tuple(x.shape)}")
    leading = tuple(int(d) for d in x.shape[:-1])
    h = int(x.shape[-1])
    two_i, h_w = int(w_gu.shape[0]), int(w_gu.shape[1])
    if h != h_w or two_i % 2 != 0:
        raise ValueError(f"shape mismatch: x={tuple(x.shape)} w_gu={tuple(w_gu.shape)}")
    inter = two_i // 2
    if bias is not None and (bias.ndim != 1 or int(bias.shape[0]) != two_i):
        raise ValueError(f"bias mismatch: expected ({two_i},), got {tuple(bias.shape)}")

    if (
        triton_compat.triton is None
        or x.device.type != "cuda"
        or x.dtype not in (tp.bfloat16, tp.float16)
        or w_gu.dtype != x.dtype
    ):
        import tensorplay.nn.functional as F

        gu = F.linear(x, w_gu, bias)
        mega_ops = getattr(getattr(tp, "ops", None), "mega", None)
        if mega_ops is not None and hasattr(mega_ops, "swiglu"):
            res = mega_ops.swiglu(gu)
        else:
            gate = gu[..., :inter]
            up = gu[..., inter:]
            res = (gate * gate.sigmoid()) * up
        if out is not None:
            out.copy_(res)
            return out
        return res

    _ensure_triton_stream_bound()
    x_2d = x if x.ndim == 2 else x.reshape(-1, h)
    if x_2d.stride(1) != 1 and x_2d.stride(0) != 1:
        x_2d = x_2d.contiguous()
    m = int(x_2d.shape[0])
    out_shape = (*leading, inter)
    if out is not None:
        dst = out
        dst_2d = out if out.ndim == 2 else out.reshape(m, inter)
    else:
        dst = tp.empty(out_shape, dtype=x.dtype, device=x.device)
        dst_2d = dst if dst.ndim == 2 else dst.reshape(m, inter)

    has_bias = bias is not None
    bias_arg = bias.contiguous() if has_bias else x_2d
    use_autotune = (
        (os.environ.get("TP_STAX_SWIGLU_AUTOTUNE") == "1")
        if autotune is None
        else bool(autotune)
    )
    if use_autotune and block_m is None and block_n is None and block_k is None:
        grid = lambda meta: (triton.cdiv(m, meta["BLOCK_M"]) * triton.cdiv(inter, meta["BLOCK_N"]),)
        _fused_swiglu_gemm_autotuned[grid](
            x_2d,
            w_gu,
            bias_arg,
            dst_2d,
            m,
            _swiglu_m_bucket(m),
            H=h,
            I=inter,
            stride_xm=x_2d.stride(0),
            stride_xk=x_2d.stride(1),
            stride_wn=w_gu.stride(0),
            stride_wk=w_gu.stride(1),
            stride_om=dst_2d.stride(0),
            stride_on=dst_2d.stride(1),
            HAS_BIAS=has_bias,
        )
    else:
        from ..kernel_providers.dsl_kernels import (
            TileKernelSpec,
            select_analytical_tile_config,
        )

        cfg = select_analytical_tile_config(
            TileKernelSpec(
                op_name="swiglu_gemm",
                m=m,
                n=inter,
                k=h,
                dtype=str(x.dtype),
                has_bias=has_bias,
                target=target,
                device_type=x.device.type,
            )
        )
        bm = cfg.block_m if block_m is None else int(block_m)
        bn = cfg.block_n if block_n is None else int(block_n)
        bk = cfg.block_k if block_k is None else int(block_k)
        nw = cfg.num_warps if num_warps is None else int(num_warps)
        ns = cfg.num_stages if num_stages is None else int(num_stages)
        gm = cfg.group_m if group_m == 8 else int(group_m)
        grid = (triton.cdiv(m, bm) * triton.cdiv(inter, bn),)
        _fused_swiglu_gemm_kernel[grid](
            x_2d,
            w_gu,
            bias_arg,
            dst_2d,
            m,
            H=h,
            I=inter,
            stride_xm=x_2d.stride(0),
            stride_xk=x_2d.stride(1),
            stride_wn=w_gu.stride(0),
            stride_wk=w_gu.stride(1),
            stride_om=dst_2d.stride(0),
            stride_on=dst_2d.stride(1),
            BLOCK_M=bm,
            BLOCK_N=bn,
            BLOCK_K=bk,
            GROUP_M=gm,
            EVEN_K=(h % bk) == 0,
            HAS_BIAS=has_bias,
            num_warps=nw,
            num_stages=ns,
        )
    return dst


class ShardedDecodeMLP:
    """Zero-barrier wave-aligned multi-CTA CUDA decode MLP with epilogue sharded norm stats.

    Uses Layer 0 native CUDA kernels (``_cuda_rms_gate_up_swiglu_gemv`` +
    ``_cuda_gemv_residual_norm_stats``) backed by ``SharedScratchArena``:
    - Zero Triton JIT compile time and zero cooperative grid barriers.
    - 128-bit streaming weight loads (``ld.global.cs``) keeping activations/KV hot in L2.
    - Optional ``sharded_sq_in`` consumption and ``sharded_sq`` emission for
      cross-layer RMSNorm elimination (zero ``atomicAdd``).
    - Supports BF16 and FP16 for ``B = 1..16``.
    """

    def __init__(
        self,
        hidden_size: int,
        intermediate_size: int,
        *,
        max_batch: int = 4,
        eps: float = 1e-6,
        has_rmsnorm: bool = True,
        has_residual: bool = True,
        dtype: tp.dtype = tp.bfloat16,
        arena: SharedScratchArena | None = None,
        pool_key: str = "stax_sharded_decode_mlp",
    ) -> None:
        self.hidden_size = int(hidden_size)
        self.intermediate_size = int(intermediate_size)
        self.max_batch = max(1, int(max_batch))
        self.eps = float(eps)
        self.has_rmsnorm = bool(has_rmsnorm)
        self.has_residual = bool(has_residual)
        self.dtype = dtype
        self._num_shards = (self.hidden_size + 3) // 4
        elem_bytes = 2
        self._hidden_off = 0
        self._sq_off = align_up(self.max_batch * self.intermediate_size * elem_bytes, 256)
        self._total_scratch = align_up(
            self._sq_off + self.max_batch * self._num_shards * 4, 256
        )
        self.arena = arena or get_shared_scratch_arena(
            self._total_scratch, device="cuda", pool_key=pool_key
        )
        self.arena.ensure_capacity(self._total_scratch)

    def __call__(
        self,
        x: tp.Tensor,
        w_gu: tp.Tensor,
        w_down: tp.Tensor,
        rms_w: tp.Tensor | None = None,
        *,
        sharded_sq_in: tp.Tensor | None = None,
        out: tp.Tensor | None = None,
        emit_sharded_sq: bool = False,
    ) -> tp.Tensor | tuple[tp.Tensor, tp.Tensor]:
        if x.ndim == 1:
            bsz = 1
            x_in = x
        elif x.ndim == 2:
            bsz = int(x.shape[0])
            x_in = x
        else:
            raise ValueError(f"ShardedDecodeMLP expects 1-D or 2-D x, got {tuple(x.shape)}")
        if bsz > self.max_batch:
            self.max_batch = bsz
            self._sq_off = align_up(self.max_batch * self.intermediate_size * 2, 256)
            self._total_scratch = align_up(
                self._sq_off + self.max_batch * self._num_shards * 4, 256
            )
            self.arena.ensure_capacity(self._total_scratch)

        h_shape = (self.intermediate_size,) if x.ndim == 1 else (bsz, self.intermediate_size)
        h_buf = self.arena.view(self._hidden_off, h_shape, x.dtype)
        tp._C._cuda_rms_gate_up_swiglu_gemv(
            x_in,
            rms_w if self.has_rmsnorm else None,
            w_gu,
            sharded_sq_in,
            h_buf,
            self.eps,
            self.has_rmsnorm,
        )
        sq_buf = (
            self.arena.view(
                self._sq_off,
                (self._num_shards,) if x.ndim == 1 else (bsz, self._num_shards),
                tp.float32,
            )
            if emit_sharded_sq
            else None
        )
        res_arg = x_in if self.has_residual else None
        y, sq = tp._C._cuda_gemv_residual_norm_stats(
            h_buf, w_down, res_arg, out, sq_buf, emit_sharded_sq
        )
        return (y, sq) if emit_sharded_sq else y


class ShardedMultiLayerMLP:
    """Multi-layer zero-barrier CUDA decode MLP chain using epilogue sharded-norm handoff."""

    def __init__(
        self,
        num_layers: int,
        hidden_size: int,
        intermediate_size: int,
        *,
        eps: float = 1e-6,
        dtype: tp.dtype = tp.bfloat16,
        arena: SharedScratchArena | None = None,
        pool_key: str = "stax_sharded_multilayer_mlp",
    ) -> None:
        self.num_layers = int(num_layers)
        self.hidden_size = int(hidden_size)
        self.intermediate_size = int(intermediate_size)
        self.eps = float(eps)
        self.dtype = dtype
        self._num_shards = (self.hidden_size + 3) // 4
        self._ping_off = 0
        self._pong_off = align_up(self.hidden_size * 2, 256)
        self._hidden_off = align_up(self._pong_off + self.hidden_size * 2, 256)
        self._sq_off = align_up(self._hidden_off + self.intermediate_size * 2, 256)
        self._total_scratch = align_up(self._sq_off + self._num_shards * 4, 256)
        self.arena = arena or get_shared_scratch_arena(
            self._total_scratch, device="cuda", pool_key=pool_key
        )
        self.arena.ensure_capacity(self._total_scratch)

    def __call__(
        self,
        x: tp.Tensor,
        rms_stack: tp.Tensor,
        w_gu_stack: tp.Tensor,
        w_dn_stack: tp.Tensor,
        out: tp.Tensor | None = None,
    ) -> tp.Tensor:
        out_shape = tuple(int(d) for d in x.shape)
        cur = x.view(1, self.hidden_size)
        ping = self.arena.view(self._ping_off, (1, self.hidden_size), x.dtype)
        pong = self.arena.view(self._pong_off, (1, self.hidden_size), x.dtype)
        h_buf = self.arena.view(self._hidden_off, (1, self.intermediate_size), x.dtype)
        sq_buf = self.arena.view(self._sq_off, (1, self._num_shards), tp.float32)
        sq_in: tp.Tensor | None = None
        last_dst = (
            out.view(1, self.hidden_size)
            if out is not None
            else tp.empty((1, self.hidden_size), dtype=x.dtype, device=x.device)
        )
        for layer in range(self.num_layers):
            is_last = layer + 1 == self.num_layers
            dst = last_dst if is_last else (ping if (layer % 2) == 0 else pong)
            tp._C._cuda_rms_gate_up_swiglu_gemv(
                cur, rms_stack[layer], w_gu_stack[layer], sq_in, h_buf, self.eps, True
            )
            tp._C._cuda_gemv_residual_norm_stats(
                h_buf, w_dn_stack[layer], cur, dst, sq_buf if not is_last else None, not is_last
            )
            cur = dst
            sq_in = sq_buf
        return cur.view(out_shape)


__all__ = [
    "MegakernelLaunchInfo",
    "PersistentDecodeMLP",
    "PersistentMultiLayerMLP",
    "ShardedDecodeMLP",
    "ShardedMultiLayerMLP",
    "fused_swiglu_gemm",
]
