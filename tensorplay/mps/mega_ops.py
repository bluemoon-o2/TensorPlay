# Copyright 2026 TensorPlay Authors
# SPDX-License-Identifier: Apache-2.0
"""Native Apple Silicon MPS implementations for Layer 0 ``tensorplay.ops.mega``.

Registers all 14 canonical Mega primitives under the ``"mps"`` backend,
routing directly to TensorPlay's native Metal / Metal 4 compute kernels
(RMSNorm, RoPE, SwiGLU, FlashAttention / PagedAttention / Varlen Attention,
GatedDeltaNet, Fused Cross-Entropy, Grouped GEMM, W4A16, FP8, NF4, Fused
AdamW, DeformConv2d, and native pinned unified-memory host allocation).
"""

from __future__ import annotations

import math
import struct
import threading
from typing import Any

import tensorplay as tp
import tensorplay.nn.functional as F
from tensorplay import Tensor

__all__ = [
    "MPS_MEGA_OPS",
    "register_mps_mega_ops",
    "is_mps_mega_registered",
    "mps_grouped_linear",
    "mps_moe_count_and_scatter",
    "mps_moe_permute",
    "mps_moe_unpermute",
    "mps_moe_router_topk",
    "mps_routed_moe",
]

MPS_MEGA_OPS: tuple[str, ...] = (
    "paged_attention",
    "varlen_flash_attn",
    "rms_norm",
    "fused_rope",
    "swiglu",
    "grouped_mm",
    "w4a16_mm",
    "fp8_mm",
    "fused_ce",
    "fused_adamw",
    "deform_conv2d",
    "pinned_host_alloc",
    "dequantize_nf4",
    "gated_delta_rule",
)

_REGISTER_LOCK = threading.RLock()
_REGISTERED = False
_NATIVE_FLOAT_DTYPES = (tp.float32, tp.float16, tp.bfloat16)
_DTYPE_TO_METAL: dict[Any, str] = {
    tp.float32: "float",
    tp.float16: "half",
    tp.bfloat16: "bfloat",
}
_W4A16_GROUP_SHIFTS: dict[int, int] = {32: 5, 64: 6, 128: 7, 256: 8}


def is_mps_mega_registered() -> bool:
    """Return ``True`` once MPS Layer 0 Mega primitives have been registered."""
    return _REGISTERED


def _c_op(name: str):
    c_mod = getattr(tp, "_C", None)
    if c_mod is not None:
        fn = getattr(c_mod, name, None)
        if callable(fn):
            return fn
    ops_tp = getattr(getattr(tp, "ops", None), "tp", None)
    if ops_tp is not None:
        fn = getattr(ops_tp, name, None)
        if callable(fn):
            return fn
    return None


_SHADER_FNS_CACHE: tuple[Any, Any, Any] | None = None
_NEOX_QK_OP: Any = None
_NEOX_QK_RESOLVED: bool = False
_MOE_KERNELS_READY: bool | None = None
_MOE_FUSED_ROUTER_READY: bool | None = None


def _mps_shader_fns():
    global _SHADER_FNS_CACHE
    if _SHADER_FNS_CACHE is not None:
        return _SHADER_FNS_CACHE
    mps_c = getattr(getattr(tp, "_C", None), "_mps", None)
    if mps_c is None:
        return None, None, None
    has_fn = getattr(mps_c, "has_shader_function", None)
    launch_fn = getattr(mps_c, "launch_compiled_shader", None)
    has_m4 = getattr(mps_c, "has_metal4", None)
    res = (
        has_fn if callable(has_fn) else None,
        launch_fn if callable(launch_fn) else None,
        has_m4 if callable(has_m4) else None,
    )
    if res[0] is not None and res[1] is not None:
        _SHADER_FNS_CACHE = res
    return res


def _mps_paged_attention(
    query: Tensor,
    key_cache: Tensor,
    value_cache: Tensor,
    block_table: Tensor,
    seqused_k: Tensor,
    *,
    scale: float | None = None,
    causal: bool = True,
    window_size: tuple[int, int] = (-1, -1),
    softcap: float = 0.0,
) -> Tensor:
    """Native Metal paged attention via ``_flash_attention_forward``."""
    squeeze_q = query.dim() == 3
    if squeeze_q:
        # [B, H, D] -> [B, 1, H, D] view (already contiguous, zero transpose).
        q4_bqh = query.unsqueeze(1)
        if not q4_bqh.is_contiguous():
            q4_bqh = q4_bqh.contiguous()
        q_len = 1
        head_dim = int(query.shape[2])
    else:
        q_len = int(query.shape[2])
        head_dim = int(query.shape[3])
        q4_bqh = query.transpose(1, 2).contiguous()

    block_size = int(key_cache.shape[1])
    attn_scale = (1.0 / math.sqrt(head_dim)) if scale is None else float(scale)
    win_l, win_r = int(window_size[0]), int(window_size[1])
    eff_win_r = 0 if causal else win_r
    max_k = int(block_table.shape[1]) * block_size

    kc = key_cache if key_cache.is_contiguous() else key_cache.contiguous()
    vc = value_cache if value_cache.is_contiguous() else value_cache.contiguous()
    bt = (
        block_table
        if (block_table.dtype == tp.int32 and block_table.is_contiguous())
        else block_table.to(tp.int32).contiguous()
    )
    sk = (
        seqused_k
        if (seqused_k.dtype == tp.int32 and seqused_k.is_contiguous())
        else seqused_k.to(tp.int32).contiguous()
    )

    out4, *_ = tp._C._flash_attention_forward(
        q4_bqh,
        kc,
        vc,
        None,
        None,
        q_len,
        max_k,
        0.0,
        bool(causal),
        False,
        scale=attn_scale,
        window_size_left=win_l,
        window_size_right=eff_win_r,
        seqused_k=sk,
        block_table=bt,
        softcap=float(softcap),
    )
    return out4.squeeze(1) if squeeze_q else out4.transpose(1, 2)


def _mps_varlen_flash_attn(
    query: Tensor,
    key: Tensor,
    value: Tensor,
    cu_seqlens_q: Tensor,
    cu_seqlens_k: Tensor | None,
    max_seqlen_q: int,
    max_seqlen_k: int,
    *,
    scale: float | None = None,
    causal: bool = True,
    window_size: tuple[int, int] = (-1, -1),
    enable_gqa: bool = False,
    seqused_k: Tensor | None = None,
    block_table: Tensor | None = None,
    return_aux: Any = None,
) -> Any:
    """Native Metal variable-length packed FlashAttention via ``_flash_attention_forward``."""
    del enable_gqa
    head_dim = int(query.shape[-1])
    attn_scale = (1.0 / math.sqrt(head_dim)) if scale is None else float(scale)
    win_l, win_r = int(window_size[0]), int(window_size[1])
    eff_win_r = 0 if causal else win_r

    q_c = query if query.is_contiguous() else query.contiguous()
    k_c = key if key.is_contiguous() else key.contiguous()
    v_c = value if value.is_contiguous() else value.contiguous()
    cu_q = (
        cu_seqlens_q
        if (cu_seqlens_q.dtype == tp.int32 and cu_seqlens_q.is_contiguous())
        else cu_seqlens_q.to(tp.int32).contiguous()
    )
    cu_k = (
        None
        if cu_seqlens_k is None
        else (
            cu_seqlens_k
            if (cu_seqlens_k.dtype == tp.int32 and cu_seqlens_k.is_contiguous())
            else cu_seqlens_k.to(tp.int32).contiguous()
        )
    )
    sk = (
        None
        if seqused_k is None
        else (
            seqused_k
            if (seqused_k.dtype == tp.int32 and seqused_k.is_contiguous())
            else seqused_k.to(tp.int32).contiguous()
        )
    )
    bt = (
        None
        if block_table is None
        else (
            block_table
            if (block_table.dtype == tp.int32 and block_table.is_contiguous())
            else block_table.to(tp.int32).contiguous()
        )
    )
    out, lse, *_ = tp._C._flash_attention_forward(
        q_c,
        k_c,
        v_c,
        cu_q,
        cu_k,
        int(max_seqlen_q),
        int(max_seqlen_k),
        0.0,
        bool(causal),
        False,
        scale=attn_scale,
        window_size_left=win_l,
        window_size_right=eff_win_r,
        seqused_k=sk,
        block_table=bt,
    )
    if return_aux is not None:
        return out, lse
    return out


_MPS_RMS_NORM_INFER_OP: Any = None
_MPS_RMS_NORM_INFER_RESOLVED: bool = False


def _mps_rms_norm_infer_op():
    global _MPS_RMS_NORM_INFER_OP, _MPS_RMS_NORM_INFER_RESOLVED
    if _MPS_RMS_NORM_INFER_RESOLVED:
        return _MPS_RMS_NORM_INFER_OP
    c_mod = getattr(tp, "_C", None)
    if c_mod is None:
        return None
    fn = getattr(c_mod, "_mps_rms_norm_infer", None)
    _MPS_RMS_NORM_INFER_OP = fn if callable(fn) else None
    _MPS_RMS_NORM_INFER_RESOLVED = True
    return _MPS_RMS_NORM_INFER_OP


def _mps_rms_norm(
    x: Tensor,
    weight: Tensor | None = None,
    eps: float = 1e-6,
    *,
    normalized_shape: tuple[int, ...] | None = None,
) -> Tensor:
    """Native Metal SIMD-group RMSNorm with single-pass fused backward."""
    if (
        normalized_shape is None
        and x.dim() >= 1
        and x.dtype in _NATIVE_FLOAT_DTYPES
        and not (
            (x.requires_grad or (weight is not None and weight.requires_grad))
            and tp.is_grad_enabled()
        )
    ):
        infer_op = _mps_rms_norm_infer_op()
        if infer_op is not None:
            return infer_op(x, weight, float(eps))
    shape = normalized_shape if normalized_shape is not None else (int(x.shape[-1]),)
    return tp.rms_norm(x, shape, weight=weight, eps=eps)


def _prepare_mps_neox_cos_sin(
    query: Tensor,
    cos: Tensor,
    sin: Tensor,
    position_offset: int,
) -> tuple[Tensor, Tensor] | None:
    """Prepare ``[B, S, D // 2]`` rotary tables for native Metal NeoX RoPE."""
    q_dt = query.dtype
    if query.dim() != 4 or q_dt not in _NATIVE_FLOAT_DTYPES:
        return None
    batch, _heads, seq_len, head_dim = query.shape
    if head_dim == 0 or (head_dim & 1) != 0:
        return None
    half = head_dim // 2
    q_dev = query.device
    if cos.device != q_dev or sin.device != q_dev:
        return None
    c_dt = cos.dtype
    if c_dt != sin.dtype or c_dt not in _NATIVE_FLOAT_DTYPES:
        return None
    if c_dt != q_dt and not (
        q_dt in (tp.float16, tp.bfloat16) and c_dt == tp.float32
    ):
        return None

    c, s = cos, sin
    c_dim = c.dim()
    if c_dim == 4 and c.shape[1] == 1:
        c = c.squeeze(1)
        s = s.squeeze(1)
        c_dim = 3
    if c_dim == 2:
        c_rows, c_cols = c.shape
        if c_rows < position_offset + seq_len:
            return None
        if position_offset != 0 or c_rows != seq_len:
            c = c[position_offset : position_offset + seq_len]
            s = s[position_offset : position_offset + seq_len]
        if c_cols == head_dim:
            c = c[:, :half]
            s = s[:, :half]
        elif c_cols != half:
            return None
        c3 = c.unsqueeze(0)
        s3 = s.unsqueeze(0)
        if batch != 1:
            c3 = c3.expand(batch, seq_len, half)
            s3 = s3.expand(batch, seq_len, half)
        return c3, s3
    if c_dim == 3:
        c_b, c_rows, c_cols = c.shape
        if c_rows < position_offset + seq_len:
            return None
        if position_offset != 0 or c_rows != seq_len:
            c = c[:, position_offset : position_offset + seq_len]
            s = s[:, position_offset : position_offset + seq_len]
        if c_cols == head_dim:
            c = c[..., :half]
            s = s[..., :half]
        elif c_cols != half:
            return None
        if c_b == 1 and batch > 1:
            return c.expand(batch, seq_len, half), s.expand(batch, seq_len, half)
        if c_b != batch:
            return None
        return c, s
    return None


def _mps_fused_rope(
    query: Tensor,
    key: Tensor,
    cos: Tensor,
    sin: Tensor,
    *,
    position_offset: int = 0,
    interleaved: bool = False,
) -> tuple[Tensor, Tensor]:
    """Native Metal rotary position embedding (interleaved & single-launch Q+K NeoX)."""
    if interleaved:
        return tp.fused_rope(query, key, cos, sin, position_offset)

    global _NEOX_QK_OP, _NEOX_QK_RESOLVED
    if not _NEOX_QK_RESOLVED:
        _NEOX_QK_OP = _c_op("_fused_rope_neox_qk")
        _NEOX_QK_RESOLVED = True

    neox_qk = _NEOX_QK_OP
    if neox_qk is not None and position_offset == 0:
        c_dim = cos.dim()
        if (
            c_dim in (2, 3, 4)
            and sin.dim() == c_dim
            and query.dim() == 4
            and key.dim() == 4
        ):
            try:
                return neox_qk(query, key, cos, sin, False)
            except RuntimeError:
                pass

    if (
        query.dim() == 4
        and key.dim() == 4
        and query.dtype == key.dtype
        and query.device == key.device
    ):
        q_shape = query.shape
        k_shape = key.shape
        if (
            q_shape[0] == k_shape[0]
            and q_shape[2] == k_shape[2]
            and q_shape[3] == k_shape[3]
        ):
            prepared = _prepare_mps_neox_cos_sin(query, cos, sin, position_offset)
            if prepared is not None:
                c3, s3 = prepared
                if neox_qk is not None:
                    return neox_qk(query, key, c3, s3, False)

                has_fn, launch_fn, _ = _mps_shader_fns()
                dt_str = _DTYPE_TO_METAL.get(query.dtype)
                cdt_str = _DTYPE_TO_METAL.get(c3.dtype)
                kname = (
                    f"fused_rope_neox_qk_{dt_str}_{cdt_str}"
                    if (dt_str and cdt_str)
                    else ""
                )
                if (
                    has_fn is not None
                    and launch_fn is not None
                    and kname
                    and has_fn(kname)
                ):
                    b, qh, tokens, head_dim = (int(v) for v in q_shape)
                    kh = int(k_shape[1])
                    half_dim = head_dim // 2
                    q_c = query if query.is_contiguous() else query.contiguous()
                    k_c = key if key.is_contiguous() else key.contiguous()
                    c3_c = c3 if c3.is_contiguous() else c3.contiguous()
                    s3_c = s3 if s3.is_contiguous() else s3.contiguous()
                    q_out = tp.empty((b, qh, tokens, head_dim), dtype=query.dtype, device=query.device)
                    k_out = tp.empty((b, kh, tokens, head_dim), dtype=key.dtype, device=key.device)
                    q_pairs = b * qh * tokens * half_dim
                    k_pairs = b * kh * tokens * half_dim
                    total_pairs = q_pairs + k_pairs
                    if total_pairs > 0:
                        params = struct.pack(
                            "<8I14Q",
                            q_pairs,
                            k_pairs,
                            half_dim,
                            tokens,
                            qh,
                            kh,
                            0,
                            0,
                            int(q_c.stride(0)),
                            int(q_c.stride(1)),
                            int(q_c.stride(2)),
                            int(q_out.stride(0)),
                            int(q_out.stride(1)),
                            int(q_out.stride(2)),
                            int(k_c.stride(0)),
                            int(k_c.stride(1)),
                            int(k_c.stride(2)),
                            int(k_out.stride(0)),
                            int(k_out.stride(1)),
                            int(k_out.stride(2)),
                            int(c3_c.stride(0)),
                            int(c3_c.stride(1)),
                        )
                        launch_fn(
                            kname,
                            [q_c, q_out, k_c, k_out, c3_c, s3_c],
                            [params],
                            (total_pairs, 1, 1),
                            (0, 0, 0),
                            False,
                            -1,
                        )
                    return q_out, k_out

                return tp._C._fused_rope_neox(query, c3, s3), tp._C._fused_rope_neox(
                    key, c3, s3
                )

    from tensorplay.ops.mega import _apply_rotary_portable

    if position_offset != 0 and cos.dim() >= 2:
        seq_len = int(query.shape[2]) if query.dim() == 4 else int(query.shape[1])
        if cos.dim() == 2:
            cos = cos[position_offset : position_offset + seq_len]
            sin = sin[position_offset : position_offset + seq_len]
        elif cos.dim() == 3:
            cos = cos[:, position_offset : position_offset + seq_len]
            sin = sin[:, position_offset : position_offset + seq_len]
    return (
        _apply_rotary_portable(query, cos, sin, interleaved=False),
        _apply_rotary_portable(key, cos, sin, interleaved=False),
    )


def _mps_swiglu(x_or_gate: Tensor, up: Tensor | None = None) -> Tensor:
    """Native single-pass Metal SwiGLU / SiLU-and-mul."""
    if up is None:
        return tp.silu_and_mul(x_or_gate)
    return tp.fused_swiglu(x_or_gate, up)


def _resolve_mps_grouped_compute_dtype(a: Tensor, b: Tensor):
    """Select compute dtype for MPS grouped GEMM, honoring active MPS autocast."""
    if tp.is_autocast_enabled("mps"):
        ac_dt = tp.get_autocast_dtype("mps")
        if ac_dt in _NATIVE_FLOAT_DTYPES:
            return ac_dt
    if a.dtype == b.dtype:
        return a.dtype
    if tp.bfloat16 in (a.dtype, b.dtype):
        return tp.bfloat16
    if tp.float16 in (a.dtype, b.dtype):
        return tp.float16
    return tp.float32


class _MPSGroupedMM(tp.autograd.Function):
    """Zero-host-sync autograd wrapper for MPS native grouped_mm (2D @ 3D)."""

    @staticmethod
    def forward(ctx, x: Tensor, mat2: Tensor, offs: Tensor) -> Tensor:
        comp_dt = _resolve_mps_grouped_compute_dtype(x, mat2)
        x_c = x if x.dtype == comp_dt else x.to(comp_dt)
        m2_c = mat2 if mat2.dtype == comp_dt else mat2.to(comp_dt)
        offs_i32 = (
            offs
            if (offs.dtype == tp.int32 and offs.is_contiguous())
            else offs.to(tp.int32).contiguous()
        )
        out = tp._C.grouped_mm(x_c, m2_c, offs_i32)
        ctx.x_dtype = x.dtype
        ctx.m2_dtype = mat2.dtype
        ctx.comp_dtype = comp_dt
        ctx.save_for_backward(x_c, m2_c, offs_i32)
        return out

    @staticmethod
    def backward(ctx, grad_out: Tensor):
        x_c, m2_c, offs_i32 = ctx.saved_tensors
        g_c = grad_out if grad_out.dtype == ctx.comp_dtype else grad_out.to(ctx.comp_dtype)
        grad_x = None
        grad_m2 = None
        if ctx.needs_input_grad[0]:
            gx = tp._C.grouped_mm(g_c, m2_c.transpose(1, 2), offs_i32)
            grad_x = gx if gx.dtype == ctx.x_dtype else gx.to(ctx.x_dtype)
        if ctx.needs_input_grad[1]:
            gm2 = tp._C._grouped_mm(x_c.transpose(0, 1), g_c, offs_i32)
            grad_m2 = gm2 if gm2.dtype == ctx.m2_dtype else gm2.to(ctx.m2_dtype)
        return grad_x, grad_m2, None


class _MPSGroupedLinear(tp.autograd.Function):
    """Zero-host-sync autograd grouped linear for packed [E, out, in] weights."""

    @staticmethod
    def forward(ctx, x: Tensor, weight: Tensor, offs: Tensor) -> Tensor:
        comp_dt = _resolve_mps_grouped_compute_dtype(x, weight)
        x_c = x if x.dtype == comp_dt else x.to(comp_dt)
        w_c = weight if weight.dtype == comp_dt else weight.to(comp_dt)
        offs_i32 = (
            offs
            if (offs.dtype == tp.int32 and offs.is_contiguous())
            else offs.to(tp.int32).contiguous()
        )
        out = tp._C.grouped_mm(x_c, w_c.transpose(1, 2), offs_i32)
        ctx.x_dtype = x.dtype
        ctx.w_dtype = weight.dtype
        ctx.comp_dtype = comp_dt
        ctx.save_for_backward(x_c, w_c, offs_i32)
        return out

    @staticmethod
    def backward(ctx, grad_out: Tensor):
        x_c, w_c, offs_i32 = ctx.saved_tensors
        g_c = grad_out if grad_out.dtype == ctx.comp_dtype else grad_out.to(ctx.comp_dtype)
        grad_x = None
        grad_w = None
        if ctx.needs_input_grad[0]:
            gx = tp._C.grouped_mm(g_c, w_c, offs_i32)
            grad_x = gx if gx.dtype == ctx.x_dtype else gx.to(ctx.x_dtype)
        if ctx.needs_input_grad[1]:
            gw = tp._C._grouped_mm(g_c.transpose(0, 1), x_c, offs_i32)
            grad_w = gw if gw.dtype == ctx.w_dtype else gw.to(ctx.w_dtype)
        return grad_x, grad_w, None


def mps_grouped_linear(x: Tensor, weight: Tensor, offs: Tensor) -> Tensor:
    """Apply packed [E, out, in] expert weights to [M, in] rows on MPS with zero-sync autograd."""
    if tp.is_grad_enabled() and (x.requires_grad or weight.requires_grad):
        return _MPSGroupedLinear.apply(x, weight, offs)
    comp_dt = _resolve_mps_grouped_compute_dtype(x, weight)
    x_c = x if x.dtype == comp_dt else x.to(comp_dt)
    w_c = weight if weight.dtype == comp_dt else weight.to(comp_dt)
    offs_i32 = (
        offs
        if (offs.dtype == tp.int32 and offs.is_contiguous())
        else offs.to(tp.int32).contiguous()
    )
    return tp._C.grouped_mm(x_c, w_c.transpose(1, 2), offs_i32)


def _mps_grouped_mm(
    input: Tensor,
    mat2: Tensor,
    offs: Tensor | None = None,
) -> Tensor:
    """Native Metal MoE ragged grouped GEMM with zero-sync autograd."""
    if offs is None:
        return tp.matmul(input, mat2)
    if (
        (input.requires_grad or mat2.requires_grad)
        and input.dim() == 2
        and mat2.dim() == 3
        and tp.is_grad_enabled()
    ):
        return _MPSGroupedMM.apply(input, mat2, offs)
    comp_dt = _resolve_mps_grouped_compute_dtype(input, mat2)
    x_c = input if input.dtype == comp_dt else input.to(comp_dt)
    m2_c = mat2 if mat2.dtype == comp_dt else mat2.to(comp_dt)
    return tp._C.grouped_mm(x_c, m2_c, offs)


# ---------------------------------------------------------------------------
# Native Metal Fused MoE Routing, Counting/Scatter, Permute & Unpermute
# ---------------------------------------------------------------------------

_MOE_RING_CAP = 8
_MOE_PLAN_RING: list[
    tuple[Tensor, int, int, int, Any, tuple[Tensor, Tensor, Tensor, Tensor | None]]
] = []
_MOE_SLOT_RING: list[tuple[Tensor, int, int, int, Any, Tensor]] = []


def _moe_cache_plan(
    indices_key: Tensor,
    plan: tuple[Tensor, Tensor, Tensor, Tensor | None],
) -> None:
    if not indices_key.is_contiguous():
        return
    if len(_MOE_PLAN_RING) >= _MOE_RING_CAP:
        _MOE_PLAN_RING.pop(0)
    _MOE_PLAN_RING.append(
        (
            indices_key,
            int(indices_key.data_ptr()),
            int(indices_key.numel()),
            int(indices_key._version),
            indices_key.dtype,
            plan,
        )
    )


def _moe_lookup_plan(
    indices_key: Tensor,
) -> tuple[Tensor, Tensor, Tensor, Tensor | None] | None:
    if not indices_key.is_contiguous():
        return None
    key_ptr = int(indices_key.data_ptr())
    key_n = int(indices_key.numel())
    key_ver = int(indices_key._version)
    key_dt = indices_key.dtype
    key_dev = indices_key.device
    for ref, ptr, numel, ver, dt, plan in reversed(_MOE_PLAN_RING):
        if (
            ver == key_ver
            and dt == key_dt
            and (
                ref is indices_key
                or (ptr == key_ptr and numel == key_n and ref.device == key_dev)
            )
        ):
            return plan
    return None


def _moe_cache_slots(row_id_map: Tensor, dst_slots: Tensor) -> None:
    if not row_id_map.is_contiguous():
        return
    if len(_MOE_SLOT_RING) >= _MOE_RING_CAP:
        _MOE_SLOT_RING.pop(0)
    _MOE_SLOT_RING.append(
        (
            row_id_map,
            int(row_id_map.data_ptr()),
            int(row_id_map.numel()),
            int(row_id_map._version),
            row_id_map.dtype,
            dst_slots,
        )
    )


def _moe_lookup_slots(row_id_map: Tensor) -> Tensor | None:
    if not row_id_map.is_contiguous():
        return None
    key_ptr = int(row_id_map.data_ptr())
    key_n = int(row_id_map.numel())
    key_ver = int(row_id_map._version)
    key_dt = row_id_map.dtype
    key_dev = row_id_map.device
    for ref, ptr, numel, ver, dt, slots in reversed(_MOE_SLOT_RING):
        if (
            ver == key_ver
            and dt == key_dt
            and (
                ref is row_id_map
                or (ptr == key_ptr and numel == key_n and ref.device == key_dev)
            )
        ):
            return slots
    return None


def _pow2_shift(v: int) -> int:
    if v > 0 and (v & (v - 1)) == 0:
        return v.bit_length() - 1
    return 0xFFFFFFFF


def _mps_moe_kernels_ready() -> bool:
    global _MOE_KERNELS_READY
    if _MOE_KERNELS_READY is not None:
        return _MOE_KERNELS_READY
    has_fn, launch_fn, _ = _mps_shader_fns()
    ready = (
        has_fn is not None
        and launch_fn is not None
        and _has_cached_mps_kernel(has_fn, "moe_count_and_scatter_idx_long")
    )
    if has_fn is not None:
        _MOE_KERNELS_READY = ready
    return ready


def _mps_moe_fused_router_ready() -> bool:
    global _MOE_FUSED_ROUTER_READY
    if _MOE_FUSED_ROUTER_READY is not None:
        return _MOE_FUSED_ROUTER_READY
    has_fn, launch_fn, _ = _mps_shader_fns()
    ready = (
        has_fn is not None
        and launch_fn is not None
        and _has_cached_mps_kernel(has_fn, "moe_router_count_scatter_fwd_float")
    )
    if has_fn is not None:
        _MOE_FUSED_ROUTER_READY = ready
    return ready


def _launch_moe_router_count_scatter(
    lg_c: Tensor,
    top_k: int,
    num_experts: int,
    norm_mode: int,
    eps: float,
    aux_loss_coef: float,
    z_loss_coef: float,
    alloc_w_dt: Any,
    out_w_fp32: int,
    *,
    save_train_aux: bool,
    compute_losses: bool,
    write_counts: bool,
) -> tuple[
    Tensor,
    Tensor,
    Tensor,
    Tensor,
    Tensor,
    Tensor | None,
    Tensor | None,
    Tensor | None,
    Tensor | None,
    Tensor | None,
]:
    """Single-launch 1-TG router softmax + top-k + counting sort + optional losses."""
    _, launch_fn, _ = _mps_shader_fns()
    assert launch_fn is not None
    n_tok = int(lg_c.shape[0])
    m_tot = n_tok * int(top_k)
    dev = lg_c.device
    dt_str = _DTYPE_TO_METAL[lg_c.dtype]

    topk_w = tp.empty((n_tok, top_k), dtype=alloc_w_dt, device=dev)
    topk_idx = tp.empty((n_tok, top_k), dtype=tp.int64, device=dev)
    offs = tp.empty((num_experts,), dtype=tp.int32, device=dev)
    dst_slots = tp.empty((m_tot,), dtype=tp.int32, device=dev)
    row_id_map = tp.empty((m_tot,), dtype=tp.int64, device=dev)

    need_probs = save_train_aux or compute_losses
    counts = tp.empty((num_experts,), dtype=tp.int32, device=dev) if write_counts else None
    probs_f32 = tp.empty((n_tok, num_experts), dtype=tp.float32, device=dev) if need_probs else None
    lse_f32 = tp.empty((n_tok,), dtype=tp.float32, device=dev) if save_train_aux else None
    aux_loss = tp.empty((), dtype=tp.float32, device=dev) if compute_losses else None
    z_loss = tp.empty((), dtype=tp.float32, device=dev) if compute_losses else None

    params = struct.pack(
        "<8I3fI",
        n_tok,
        int(num_experts),
        int(top_k),
        int(norm_mode),
        1 if save_train_aux else 0,
        1 if compute_losses else 0,
        1 if write_counts else 0,
        int(out_w_fp32),
        float(eps),
        float(aux_loss_coef),
        float(z_loss_coef),
        0,
    )
    launch_fn(
        f"moe_router_count_scatter_fwd_{dt_str}",
        [
            lg_c,
            topk_w,
            topk_idx,
            offs,
            dst_slots,
            row_id_map,
            counts if counts is not None else offs,
            probs_f32 if probs_f32 is not None else topk_w,
            lse_f32 if lse_f32 is not None else topk_w,
            aux_loss if aux_loss is not None else topk_w,
            z_loss if z_loss is not None else topk_w,
        ],
        [params],
        (1, 1, 1),
        (256, 1, 1),
        True,
        -1,
    )
    return (
        topk_w,
        topk_idx,
        offs,
        dst_slots,
        row_id_map,
        counts,
        probs_f32,
        lse_f32,
        aux_loss,
        z_loss,
    )


def mps_moe_count_and_scatter(
    expert_ids: Tensor,
    num_experts: int,
    *,
    need_counts: bool = False,
) -> tuple[Tensor, Tensor, Tensor, Tensor | None]:
    """Single-TG native Metal stable counting sort + expert prefix offsets.

    Returns ``(offs[E] int32, dst_slots[M] int32, row_id_map[M] int64, counts[E] int32 | None)``
    with zero host sync and zero global atomics.
    """
    _, launch_fn, _ = _mps_shader_fns()
    assert launch_fn is not None
    flat = expert_ids.reshape(-1)
    if flat.dtype == tp.int32:
        kname = "moe_count_and_scatter_idx_int"
        flat_c = flat if flat.is_contiguous() else flat.contiguous()
    else:
        kname = "moe_count_and_scatter_idx_long"
        flat_c = (
            flat
            if (flat.dtype == tp.int64 and flat.is_contiguous())
            else flat.to(tp.int64).contiguous()
        )
    m_tot = int(flat_c.numel())
    dev = flat_c.device
    offs = tp.empty((num_experts,), dtype=tp.int32, device=dev)
    dst_slots = tp.empty((m_tot,), dtype=tp.int32, device=dev)
    row_id_map = tp.empty((m_tot,), dtype=tp.int64, device=dev)
    counts = tp.empty((num_experts,), dtype=tp.int32, device=dev) if need_counts else None
    counts_buf = counts if counts is not None else offs
    params = struct.pack("<4I", m_tot, int(num_experts), 1 if need_counts else 0, 0)
    launch_fn(
        kname,
        [flat_c, offs, dst_slots, row_id_map, counts_buf],
        [params],
        (1, 1, 1),
        (256, 1, 1),
        True,
        -1,
    )
    _moe_cache_slots(row_id_map, dst_slots)
    return offs, dst_slots, row_id_map, counts


def _mps_moe_invert_perm(row_id_map: Tensor) -> Tensor:
    _, launch_fn, _ = _mps_shader_fns()
    assert launch_fn is not None
    rm_c = (
        row_id_map
        if (row_id_map.dtype == tp.int64 and row_id_map.is_contiguous())
        else row_id_map.to(tp.int64).contiguous()
    )
    m_tot = int(rm_c.numel())
    dst_slots = tp.empty((m_tot,), dtype=tp.int32, device=rm_c.device)
    if m_tot > 0:
        params = struct.pack("<I", m_tot)
        launch_fn(
            "moe_invert_perm",
            [rm_c, dst_slots],
            [params],
            (m_tot, 1, 1),
            (0, 0, 0),
            False,
            -1,
        )
    _moe_cache_slots(row_id_map, dst_slots)
    return dst_slots


def _launch_moe_gather_permute(
    tokens_2d: Tensor,
    row_id_map: Tensor,
    top_k: int,
) -> Tensor:
    _, launch_fn, _ = _mps_shader_fns()
    assert launch_fn is not None
    x_c = tokens_2d if tokens_2d.is_contiguous() else tokens_2d.contiguous()
    rm_c = (
        row_id_map
        if (row_id_map.dtype == tp.int64 and row_id_map.is_contiguous())
        else row_id_map.to(tp.int64).contiguous()
    )
    m_tot = int(rm_c.numel())
    hidden = int(x_c.shape[1])
    out = tp.empty((m_tot, hidden), dtype=x_c.dtype, device=x_c.device)
    if m_tot == 0 or hidden == 0:
        return out
    elem_bytes = int(x_c.element_size())
    row_bytes = hidden * elem_bytes
    in_off = int(x_c.storage_offset()) * elem_bytes
    out_off = int(out.storage_offset()) * elem_bytes
    tk_shift = _pow2_shift(top_k)

    if (row_bytes & 15) == 0 and ((in_off | out_off) & 15) == 0:
        kname = "moe_gather_permute_vec16"
        inner_units = row_bytes >> 4
    elif (row_bytes & 7) == 0 and ((in_off | out_off) & 7) == 0:
        kname = "moe_gather_permute_vec8"
        inner_units = row_bytes >> 3
    elif (row_bytes & 3) == 0 and ((in_off | out_off) & 3) == 0:
        kname = "moe_gather_permute_vec4"
        inner_units = row_bytes >> 2
    else:
        dt_str = _DTYPE_TO_METAL[x_c.dtype]
        kname = f"moe_gather_permute_{dt_str}"
        inner_units = hidden

    params = struct.pack("<4I", m_tot, inner_units, int(top_k), tk_shift)
    launch_fn(
        kname,
        [x_c, rm_c, out],
        [params],
        (inner_units, m_tot, 1),
        (0, 0, 0),
        False,
        -1,
    )
    return out


def _launch_moe_unpermute_fwd(
    permuted: Tensor,
    dst_slots: Tensor,
    weights: Tensor | None,
    num_tokens: int,
    top_k: int,
) -> Tensor:
    _, launch_fn, _ = _mps_shader_fns()
    assert launch_fn is not None
    p_c = permuted if permuted.is_contiguous() else permuted.contiguous()
    s_c = (
        dst_slots
        if (dst_slots.dtype == tp.int32 and dst_slots.is_contiguous())
        else dst_slots.to(tp.int32).contiguous()
    )
    hidden = int(p_c.shape[1])
    out = tp.empty((num_tokens, hidden), dtype=p_c.dtype, device=p_c.device)
    if num_tokens == 0 or hidden == 0:
        return out

    if weights is None:
        weight_mode = 2
        w_buf = p_c
    else:
        w_flat = weights.reshape(-1)
        if w_flat.dtype == p_c.dtype:
            weight_mode = 0
            w_buf = w_flat if w_flat.is_contiguous() else w_flat.contiguous()
        elif w_flat.dtype == tp.float32:
            weight_mode = 1
            w_buf = w_flat if w_flat.is_contiguous() else w_flat.contiguous()
        else:
            weight_mode = 1
            w_buf = w_flat.to(tp.float32).contiguous()

    dt_str = _DTYPE_TO_METAL[p_c.dtype]
    elem_bytes = int(p_c.element_size())
    vec = 16 // elem_bytes
    p_off = int(p_c.storage_offset()) * elem_bytes
    o_off = int(out.storage_offset()) * elem_bytes
    if (hidden % vec) == 0 and ((p_off | o_off) & 15) == 0:
        kname = f"moe_unpermute_weighted_fwd_vec_{dt_str}"
        grid_x = hidden // vec
    else:
        kname = f"moe_unpermute_weighted_fwd_{dt_str}"
        grid_x = hidden

    params = struct.pack("<4I", int(num_tokens), hidden, int(top_k), weight_mode)
    launch_fn(
        kname,
        [p_c, s_c, w_buf, out],
        [params],
        (grid_x, int(num_tokens), 1),
        (0, 0, 0),
        False,
        -1,
    )
    return out


class _MPSMoEPermute(tp.autograd.Function):
    """Differentiable zero-atomic native Metal MoE token gather-permute."""

    @staticmethod
    def forward(
        ctx,
        tokens_2d: Tensor,
        row_id_map: Tensor,
        dst_slots: Tensor,
        top_k: int,
    ) -> Tensor:
        out = _launch_moe_gather_permute(tokens_2d, row_id_map, top_k)
        ctx.num_tokens = int(tokens_2d.shape[0])
        ctx.top_k = int(top_k)
        ctx.save_for_backward(dst_slots)
        return out

    @staticmethod
    def backward(ctx, grad_out: Tensor):
        (dst_slots,) = ctx.saved_tensors
        grad_tokens = _launch_moe_unpermute_fwd(
            grad_out, dst_slots, None, ctx.num_tokens, ctx.top_k
        )
        return grad_tokens, None, None, None


class _MPSMoEUnpermute(tp.autograd.Function):
    """Differentiable zero-atomic native Metal MoE weighted/unweighted unpermute."""

    @staticmethod
    def forward(
        ctx,
        permuted: Tensor,
        dst_slots: Tensor,
        router_weights: Tensor | None,
        num_tokens: int,
        top_k: int,
    ) -> Tensor:
        out = _launch_moe_unpermute_fwd(
            permuted, dst_slots, router_weights, num_tokens, top_k
        )
        ctx.num_tokens = int(num_tokens)
        ctx.top_k = int(top_k)
        ctx.has_weights = router_weights is not None
        if router_weights is not None:
            ctx.w_shape = tuple(router_weights.shape)
            ctx.w_orig_dtype = router_weights.dtype
            w_flat = router_weights.reshape(-1)
            if w_flat.dtype == permuted.dtype:
                w_saved = w_flat if w_flat.is_contiguous() else w_flat.contiguous()
                ctx.weight_mode = 0
            else:
                w_saved = (
                    w_flat
                    if (w_flat.dtype == tp.float32 and w_flat.is_contiguous())
                    else w_flat.to(tp.float32).contiguous()
                )
                ctx.weight_mode = 1
        else:
            w_saved = permuted
            ctx.w_shape = ()
            ctx.w_orig_dtype = permuted.dtype
            ctx.weight_mode = 2
        ctx.save_for_backward(permuted, dst_slots, w_saved)
        return out

    @staticmethod
    def backward(ctx, grad_out: Tensor):
        permuted, dst_slots, w_saved = ctx.saved_tensors
        need_gp = ctx.needs_input_grad[0]
        need_gw = ctx.has_weights and ctx.needs_input_grad[2]
        if not need_gp and not need_gw:
            return None, None, None, None, None

        _, launch_fn, _ = _mps_shader_fns()
        assert launch_fn is not None
        go_c = (
            grad_out
            if (grad_out.dtype == permuted.dtype and grad_out.is_contiguous())
            else grad_out.to(permuted.dtype).contiguous()
        )
        p_c = permuted if permuted.is_contiguous() else permuted.contiguous()
        s_c = (
            dst_slots
            if (dst_slots.dtype == tp.int32 and dst_slots.is_contiguous())
            else dst_slots.to(tp.int32).contiguous()
        )

        m_tot = int(p_c.shape[0])
        hidden = int(p_c.shape[1])
        num_tokens = ctx.num_tokens
        top_k = ctx.top_k

        grad_perm = (
            tp.empty((m_tot, hidden), dtype=p_c.dtype, device=p_c.device)
            if need_gp
            else None
        )
        gw_dt = tp.float32 if ctx.weight_mode == 1 else p_c.dtype
        grad_w_flat = (
            tp.empty((num_tokens * top_k,), dtype=gw_dt, device=p_c.device)
            if need_gw
            else None
        )

        gp_buf = grad_perm if grad_perm is not None else go_c
        gw_buf = grad_w_flat if grad_w_flat is not None else go_c

        elem_bytes = int(p_c.element_size())
        vec = 16 // elem_bytes
        go_off = int(go_c.storage_offset()) * elem_bytes
        p_off = int(p_c.storage_offset()) * elem_bytes
        gp_off = int(gp_buf.storage_offset()) * elem_bytes
        aligned_vec = 1 if ((hidden % vec) == 0 and ((go_off | p_off | gp_off) & 15) == 0) else 0

        total_assign = num_tokens * top_k
        if total_assign > 0 and hidden > 0:
            dt_str = _DTYPE_TO_METAL[p_c.dtype]
            params = struct.pack(
                "<8I",
                num_tokens,
                hidden,
                top_k,
                _pow2_shift(top_k),
                ctx.weight_mode,
                1 if need_gp else 0,
                1 if need_gw else 0,
                aligned_vec,
            )
            launch_fn(
                f"moe_unpermute_weighted_bwd_{dt_str}",
                [go_c, p_c, s_c, w_saved, gp_buf, gw_buf],
                [params],
                ((total_assign + 3) // 4, 1, 1),
                (128, 1, 1),
                True,
                -1,
            )
        elif need_gw and grad_w_flat is not None:
            grad_w_flat.zero_()

        grad_w = None
        if need_gw and grad_w_flat is not None:
            grad_w = (
                grad_w_flat
                if grad_w_flat.dtype == ctx.w_orig_dtype
                else grad_w_flat.to(ctx.w_orig_dtype)
            ).reshape(ctx.w_shape)

        return grad_perm, None, grad_w, None, None


def mps_moe_permute(
    tokens: Tensor,
    expert_indices: Tensor,
    num_experts: int,
) -> tuple[Tensor, Tensor, Tensor] | None:
    """Native Metal fused permute_tokens for MPS (E <= 256, zero host sync)."""
    if (
        tokens.device.type != "mps"
        or expert_indices.device.type != "mps"
        or tokens.dtype not in _NATIVE_FLOAT_DTYPES
        or num_experts > 256
        or not _mps_moe_kernels_ready()
    ):
        return None
    hidden_size = int(tokens.shape[-1])
    top_k = int(expert_indices.shape[-1])
    tokens_2d = tokens.reshape(-1, hidden_size)
    indices_2d = expert_indices.reshape(-1, top_k)

    cached = _moe_lookup_plan(expert_indices)
    if cached is not None and int(cached[0].numel()) == int(num_experts):
        offs, dst_slots, row_id_map, _ = cached
    else:
        offs, dst_slots, row_id_map, _ = mps_moe_count_and_scatter(
            indices_2d, num_experts, need_counts=False
        )

    if tp.is_grad_enabled() and tokens_2d.requires_grad:
        permuted = _MPSMoEPermute.apply(tokens_2d, row_id_map, dst_slots, top_k)
    else:
        permuted = _launch_moe_gather_permute(tokens_2d, row_id_map, top_k)
    return permuted, row_id_map, offs


def mps_moe_unpermute(
    permuted_tokens: Tensor,
    row_id_map: Tensor,
    router_weights: Tensor | None = None,
    *,
    num_tokens: int | None = None,
) -> Tensor | None:
    """Native Metal fused unpermute_tokens for MPS (zero atomics, zero host sync)."""
    if (
        permuted_tokens.device.type != "mps"
        or row_id_map.device.type != "mps"
        or permuted_tokens.dtype not in _NATIVE_FLOAT_DTYPES
        or not _mps_moe_kernels_ready()
    ):
        return None
    if router_weights is not None and router_weights.device.type != "mps":
        return None

    hidden_size = int(permuted_tokens.shape[1])
    total_rows = int(permuted_tokens.shape[0])
    if router_weights is not None:
        top_k = int(router_weights.shape[-1])
        leading_shape = tuple(router_weights.shape[:-1])
        n_tokens = int(router_weights.numel()) // top_k if top_k > 0 else 0
        if n_tokens == 0 or total_rows == 0:
            return permuted_tokens.new_zeros((*leading_shape, hidden_size))
    else:
        if total_rows == 0:
            out_rows = 0 if num_tokens is None else int(num_tokens)
            return permuted_tokens.new_zeros((out_rows, hidden_size))
        if num_tokens is None or int(num_tokens) == total_rows:
            n_tokens = total_rows
            top_k = 1
        else:
            n_tokens = int(num_tokens)
            if total_rows % n_tokens != 0:
                return None
            top_k = total_rows // n_tokens
        leading_shape = (n_tokens,)

    dst_slots = _moe_lookup_slots(row_id_map)
    if dst_slots is None or int(dst_slots.numel()) != total_rows:
        dst_slots = _mps_moe_invert_perm(row_id_map)

    need_grad = tp.is_grad_enabled() and (
        permuted_tokens.requires_grad
        or (router_weights is not None and router_weights.requires_grad)
    )
    if need_grad:
        out_2d = _MPSMoEUnpermute.apply(
            permuted_tokens, dst_slots, router_weights, n_tokens, top_k
        )
    else:
        out_2d = _launch_moe_unpermute_fwd(
            permuted_tokens, dst_slots, router_weights, n_tokens, top_k
        )
    return out_2d.reshape(*leading_shape, hidden_size)


class _MPSMoERouterTopK(tp.autograd.Function):
    """Fused native Metal TopK router softmax + norm + aux/z loss + backward."""

    @staticmethod
    def forward(
        ctx,
        logits: Tensor,
        top_k: int,
        num_experts: int,
        norm_mode: int,
        eps: float,
        aux_loss_coef: float,
        z_loss_coef: float,
        out_dtype: Any,
    ):
        _, launch_fn, _ = _mps_shader_fns()
        assert launch_fn is not None
        lg_c = logits if logits.is_contiguous() else logits.contiguous()
        n_tok = int(lg_c.shape[0])
        dev = lg_c.device
        dt_str = _DTYPE_TO_METAL[lg_c.dtype]
        w_dt = out_dtype if out_dtype is not None else lg_c.dtype
        out_w_fp32 = 1 if (w_dt == tp.float32 and lg_c.dtype != tp.float32) else 0
        if w_dt != lg_c.dtype and w_dt != tp.float32:
            out_w_fp32 = 1
            alloc_w_dt = tp.float32
        else:
            alloc_w_dt = w_dt

        if n_tok <= 4096 and _mps_moe_fused_router_ready():
            (
                topk_w,
                topk_idx,
                offs,
                dst_slots,
                row_id_map,
                counts,
                probs_f32,
                lse_f32,
                aux_loss,
                z_loss,
            ) = _launch_moe_router_count_scatter(
                lg_c,
                top_k,
                num_experts,
                norm_mode,
                eps,
                aux_loss_coef,
                z_loss_coef,
                alloc_w_dt,
                out_w_fp32,
                save_train_aux=True,
                compute_losses=True,
                write_counts=True,
            )
            assert counts is not None and probs_f32 is not None and lse_f32 is not None
            assert aux_loss is not None and z_loss is not None
            _moe_cache_slots(row_id_map, dst_slots)
        else:
            topk_w = tp.empty((n_tok, top_k), dtype=alloc_w_dt, device=dev)
            topk_idx = tp.empty((n_tok, top_k), dtype=tp.int64, device=dev)
            probs_f32 = tp.empty((n_tok, num_experts), dtype=tp.float32, device=dev)
            lse_f32 = tp.empty((n_tok,), dtype=tp.float32, device=dev)

            fwd_params = struct.pack(
                "<6IfI",
                n_tok,
                int(num_experts),
                int(top_k),
                int(norm_mode),
                1,
                out_w_fp32,
                float(eps),
                0,
            )
            launch_fn(
                f"moe_router_topk_softmax_fwd_{dt_str}",
                [lg_c, topk_w, topk_idx, probs_f32, lse_f32],
                [fwd_params],
                (n_tok, 1, 1),
                (0, 0, 0),
                False,
                -1,
            )

            # Compute counts + offsets + scatter plan in one 256-thread TG so the
            # downstream permute_tokens reuses the exact plan with zero duplicate work.
            offs, dst_slots, row_id_map, counts = mps_moe_count_and_scatter(
                topk_idx, num_experts, need_counts=True
            )
            assert counts is not None

            aux_loss = tp.empty((), dtype=tp.float32, device=dev)
            z_loss = tp.empty((), dtype=tp.float32, device=dev)
            red_params = struct.pack(
                "<4I2f",
                n_tok,
                int(num_experts),
                int(top_k),
                0,
                float(aux_loss_coef),
                float(z_loss_coef),
            )
            launch_fn(
                "moe_router_loss_reduce",
                [probs_f32, lse_f32, counts, aux_loss, z_loss],
                [red_params],
                (1, 1, 1),
                (256, 1, 1),
                True,
                -1,
            )

        if alloc_w_dt != w_dt:
            topk_w = topk_w.to(w_dt)

        ctx.num_tokens = n_tok
        ctx.num_experts = int(num_experts)
        ctx.top_k = int(top_k)
        ctx.norm_mode = int(norm_mode)
        ctx.eps = float(eps)
        ctx.aux_coef = float(aux_loss_coef)
        ctx.z_coef = float(z_loss_coef)
        ctx.logits_dtype = lg_c.dtype
        ctx.save_for_backward(probs_f32, lse_f32, topk_idx, counts)
        ctx.mark_non_differentiable(topk_idx)
        _moe_cache_plan(topk_idx, (offs, dst_slots, row_id_map, counts))
        return topk_w, topk_idx, aux_loss, z_loss

    @staticmethod
    def backward(ctx, grad_w, grad_idx, grad_aux, grad_z):
        del grad_idx
        if not ctx.needs_input_grad[0]:
            return None, None, None, None, None, None, None, None
        probs_f32, lse_f32, topk_idx, counts = ctx.saved_tensors
        has_gw = grad_w is not None
        has_ga = grad_aux is not None
        has_gz = grad_z is not None
        if not (has_gw or has_ga or has_gz):
            return None, None, None, None, None, None, None, None

        _, launch_fn, _ = _mps_shader_fns()
        assert launch_fn is not None
        n_tok = ctx.num_tokens
        num_experts = ctx.num_experts
        lg_dt = ctx.logits_dtype
        dt_str = _DTYPE_TO_METAL[lg_dt]

        if has_gw:
            gw_flat = grad_w.reshape(-1)
            if gw_flat.dtype == lg_dt:
                gw_buf = gw_flat if gw_flat.is_contiguous() else gw_flat.contiguous()
                gw_fp32 = 0
            else:
                gw_buf = (
                    gw_flat
                    if (gw_flat.dtype == tp.float32 and gw_flat.is_contiguous())
                    else gw_flat.to(tp.float32).contiguous()
                )
                gw_fp32 = 1
        else:
            gw_buf = lse_f32
            gw_fp32 = 1

        ga_buf = (
            (
                grad_aux
                if (grad_aux.dtype == tp.float32 and grad_aux.is_contiguous())
                else grad_aux.to(tp.float32).contiguous()
            )
            if has_ga
            else lse_f32
        )
        gz_buf = (
            (
                grad_z
                if (grad_z.dtype == tp.float32 and grad_z.is_contiguous())
                else grad_z.to(tp.float32).contiguous()
            )
            if has_gz
            else lse_f32
        )

        grad_logits = tp.empty((n_tok, num_experts), dtype=lg_dt, device=probs_f32.device)
        bwd_params = struct.pack(
            "<8I3fI",
            n_tok,
            num_experts,
            ctx.top_k,
            ctx.norm_mode,
            1 if has_gw else 0,
            1 if has_ga else 0,
            1 if has_gz else 0,
            gw_fp32,
            ctx.eps,
            ctx.aux_coef,
            ctx.z_coef,
            0,
        )
        launch_fn(
            f"moe_router_topk_softmax_bwd_{dt_str}",
            [gw_buf, ga_buf, gz_buf, probs_f32, lse_f32, topk_idx, counts, grad_logits],
            [bwd_params],
            (n_tok, 1, 1),
            (0, 0, 0),
            False,
            -1,
        )
        return grad_logits, None, None, None, None, None, None, None


def mps_moe_router_topk(
    logits: Tensor,
    top_k: int,
    num_experts: int,
    *,
    norm_topk_prob: bool = True,
    eps: float = 1e-6,
    norm_mode: int = 1,
    aux_loss_coef: float = 0.0,
    z_loss_coef: float = 0.0,
    out_dtype: Any = None,
    leading_shape: tuple[int, ...] | None = None,
    need_aux: bool = True,
) -> tuple[Tensor, Tensor, Tensor, Tensor] | None:
    """Native Metal fused router softmax + top-k + normalization + aux/z loss."""
    if (
        logits.device.type != "mps"
        or logits.dtype not in _NATIVE_FLOAT_DTYPES
        or num_experts > 256
        or top_k < 1
        or top_k > 16
        or int(logits.shape[0]) == 0
        or not _mps_moe_kernels_ready()
    ):
        return None

    eff_norm_mode = int(norm_mode) if norm_topk_prob else 0
    if tp.is_grad_enabled() and logits.requires_grad:
        w2d, idx2d, aux_loss, z_loss = _MPSMoERouterTopK.apply(
            logits,
            int(top_k),
            int(num_experts),
            eff_norm_mode,
            float(eps),
            float(aux_loss_coef),
            float(z_loss_coef),
            out_dtype,
        )
        plan = _moe_lookup_plan(idx2d)
    else:
        _, launch_fn, _ = _mps_shader_fns()
        assert launch_fn is not None
        lg_c = logits if logits.is_contiguous() else logits.contiguous()
        n_tok = int(lg_c.shape[0])
        dev = lg_c.device
        dt_str = _DTYPE_TO_METAL[lg_c.dtype]
        w_dt = out_dtype if out_dtype is not None else lg_c.dtype
        out_w_fp32 = 1 if (w_dt == tp.float32 and lg_c.dtype != tp.float32) else 0
        alloc_w_dt = tp.float32 if (w_dt != lg_c.dtype and w_dt != tp.float32) else w_dt
        if n_tok <= 4096 and _mps_moe_fused_router_ready():
            (
                w2d,
                idx2d,
                offs,
                dst_slots,
                row_id_map,
                counts,
                _,
                _,
                aux_opt,
                z_opt,
            ) = _launch_moe_router_count_scatter(
                lg_c,
                top_k,
                num_experts,
                eff_norm_mode,
                eps,
                aux_loss_coef,
                z_loss_coef,
                alloc_w_dt,
                out_w_fp32,
                save_train_aux=False,
                compute_losses=need_aux,
                write_counts=need_aux,
            )
            _moe_cache_slots(row_id_map, dst_slots)
            plan = (offs, dst_slots, row_id_map, counts)
            if need_aux:
                assert aux_opt is not None and z_opt is not None
                aux_loss = aux_opt
                z_loss = z_opt
            else:
                aux_loss = tp.zeros((), dtype=tp.float32, device=dev)
                z_loss = tp.zeros((), dtype=tp.float32, device=dev)
        else:
            w2d = tp.empty((n_tok, top_k), dtype=alloc_w_dt, device=dev)
            idx2d = tp.empty((n_tok, top_k), dtype=tp.int64, device=dev)
            probs_f32 = (
                tp.empty((n_tok, num_experts), dtype=tp.float32, device=dev)
                if need_aux
                else w2d
            )
            lse_f32 = tp.empty((n_tok,), dtype=tp.float32, device=dev) if need_aux else w2d

            fwd_params = struct.pack(
                "<6IfI",
                n_tok,
                int(num_experts),
                int(top_k),
                eff_norm_mode,
                1 if need_aux else 0,
                out_w_fp32,
                float(eps),
                0,
            )
            launch_fn(
                f"moe_router_topk_softmax_fwd_{dt_str}",
                [lg_c, w2d, idx2d, probs_f32, lse_f32],
                [fwd_params],
                (n_tok, 1, 1),
                (0, 0, 0),
                False,
                -1,
            )
            offs, dst_slots, row_id_map, counts = mps_moe_count_and_scatter(
                idx2d, num_experts, need_counts=need_aux
            )
            plan = (offs, dst_slots, row_id_map, counts)
            if need_aux:
                assert counts is not None
                aux_loss = tp.empty((), dtype=tp.float32, device=dev)
                z_loss = tp.empty((), dtype=tp.float32, device=dev)
                red_params = struct.pack(
                    "<4I2f",
                    n_tok,
                    int(num_experts),
                    int(top_k),
                    0,
                    float(aux_loss_coef),
                    float(z_loss_coef),
                )
                launch_fn(
                    "moe_router_loss_reduce",
                    [probs_f32, lse_f32, counts, aux_loss, z_loss],
                    [red_params],
                    (1, 1, 1),
                    (256, 1, 1),
                    True,
                    -1,
                )
            else:
                aux_loss = tp.zeros((), dtype=tp.float32, device=dev)
                z_loss = tp.zeros((), dtype=tp.float32, device=dev)
        if alloc_w_dt != w_dt:
            w2d = w2d.to(w_dt)

    if leading_shape is not None:
        weights = w2d.reshape(*leading_shape, top_k)
        indices = idx2d.reshape(*leading_shape, top_k)
    else:
        weights = w2d
        indices = idx2d
    if plan is not None:
        _moe_cache_plan(indices, plan)
    return weights, indices, aux_loss, z_loss


def mps_routed_moe(
    x: Tensor,
    w_router: Tensor,
    w_gate: Tensor,
    w_up: Tensor,
    w_down: Tensor,
    *,
    top_k: int = 2,
    eps: float = 1e-9,
    norm_mode: int = 2,
    weights_transposed: bool = False,
) -> Tensor:
    """End-to-end native Metal fused SwiGLU routed MoE (zero host sync, zero atomics).

    When ``weights_transposed`` is ``False``, ``w_gate`` / ``w_up`` have shape
    ``[E, D, H]`` and ``w_down`` has shape ``[E, H, D]``. When ``True``, they
    follow ``nn.Linear`` convention ``[E, out, in]``.
    """
    n_exp = int(w_router.shape[0])
    logits = F.linear(x, w_router)

    # Zero-overhead inference fast path: 1-launch fused router+count+scatter
    # (no unused aux/z zero-tensor launches, no ring-cache lookups).
    if (
        not (
            tp.is_grad_enabled()
            and (x.requires_grad or logits.requires_grad or w_router.requires_grad)
        )
        and x.dim() == 2
        and logits.dim() == 2
        and x.device.type == "mps"
        and x.dtype in _NATIVE_FLOAT_DTYPES
        and logits.dtype == x.dtype
        and 0 < int(logits.shape[0]) <= 4096
        and n_exp <= 256
        and 1 <= top_k <= 16
        and _mps_moe_fused_router_ready()
    ):
        lg_c = logits if logits.is_contiguous() else logits.contiguous()
        tk_w, _, offs, dst_slots, row_id_map, _, _, _, _, _ = (
            _launch_moe_router_count_scatter(
                lg_c,
                top_k,
                n_exp,
                norm_mode,
                eps,
                0.0,
                0.0,
                x.dtype,
                0,
                save_train_aux=False,
                compute_losses=False,
                write_counts=False,
            )
        )
        n_tok = int(lg_c.shape[0])
        x_2d = x if x.dim() == 2 else x.reshape(n_tok, -1)
        x_perm = _launch_moe_gather_permute(x_2d, row_id_map, top_k)
        if weights_transposed:
            g = mps_grouped_linear(x_perm, w_gate, offs)
            u = mps_grouped_linear(x_perm, w_up, offs)
            h = tp.fused_swiglu(g, u)
            y_perm = mps_grouped_linear(h, w_down, offs)
        else:
            g = _mps_grouped_mm(x_perm, w_gate, offs)
            u = _mps_grouped_mm(x_perm, w_up, offs)
            h = tp.fused_swiglu(g, u)
            y_perm = _mps_grouped_mm(h, w_down, offs)
        return _launch_moe_unpermute_fwd(y_perm, dst_slots, tk_w, n_tok, top_k)

    routed = mps_moe_router_topk(
        logits,
        top_k,
        n_exp,
        norm_topk_prob=True,
        eps=eps,
        norm_mode=norm_mode,
        out_dtype=x.dtype,
        need_aux=False,
    )
    if routed is None:
        probs = F.softmax(logits.float(), dim=-1)
        tk_w, tk_idx = tp.topk(probs, k=top_k, dim=-1)
        tk_w = (tk_w / (tk_w.sum(dim=-1, keepdim=True) + eps)).to(x.dtype)
        flat_e = tk_idx.reshape(-1)
        perm = tp.argsort(flat_e, stable=True)
        tok_ids = perm // top_k
        x_perm = x.index_select(0, tok_ids)
        offs = tp.bincount(flat_e, minlength=n_exp).cumsum(0).to(tp.int32)
        wg = w_gate.transpose(1, 2) if weights_transposed else w_gate
        wu = w_up.transpose(1, 2) if weights_transposed else w_up
        wd = w_down.transpose(1, 2) if weights_transposed else w_down
        h = tp.fused_swiglu(_mps_grouped_mm(x_perm, wg, offs), _mps_grouped_mm(x_perm, wu, offs))
        y_perm = _mps_grouped_mm(h, wd, offs)
        out = tp.zeros_like(x)
        sorted_w = tk_w.reshape(-1).index_select(0, perm)
        out.index_add_(0, tok_ids, y_perm * sorted_w.unsqueeze(-1))
        return out

    tk_w, tk_idx, _, _ = routed
    perm_res = mps_moe_permute(x, tk_idx, n_exp)
    assert perm_res is not None
    x_perm, row_id_map, offs = perm_res
    if weights_transposed:
        g = mps_grouped_linear(x_perm, w_gate, offs)
        u = mps_grouped_linear(x_perm, w_up, offs)
        h = tp.fused_swiglu(g, u)
        y_perm = mps_grouped_linear(h, w_down, offs)
    else:
        g = _mps_grouped_mm(x_perm, w_gate, offs)
        u = _mps_grouped_mm(x_perm, w_up, offs)
        h = tp.fused_swiglu(g, u)
        y_perm = _mps_grouped_mm(h, w_down, offs)
    out = mps_moe_unpermute(y_perm, row_id_map, tk_w)
    assert out is not None
    return out


def _mps_w4a16_mm(
    x: Tensor,
    qweight: Tensor,
    scales: Tensor,
    zeros: Tensor | None = None,
    *,
    group_size: int = 128,
    bias: Tensor | None = None,
    out_dtype: Any = None,
) -> Tensor:
    """Native single-launch Metal W4A16 GEMV/GEMM with [N, G] scales & fused bias."""
    target_dtype = out_dtype if out_dtype is not None else x.dtype
    orig_shape = x.shape
    k_dim = int(x.shape[-1])
    x_2d = x.reshape(-1, k_dim)
    if not x_2d.is_contiguous():
        x_2d = x_2d.contiguous()
    m_dim = int(x_2d.shape[0])
    gs = int(group_size)
    gshift = _W4A16_GROUP_SHIFTS.get(gs)

    # 4-D pre-packed int32 tensor-core layout routes directly to _weight_int4pack_mm.
    if qweight.dim() == 4 and qweight.dtype == tp.int32 and gshift is not None:
        z = zeros if zeros is not None else tp.zeros_like(scales)
        sz = tp.stack((scales.to(x_2d.dtype), z.to(x_2d.dtype)), dim=-1).contiguous()
        out_2d = tp._C._weight_int4pack_mm(x_2d, qweight.contiguous(), gs, sz)
        if bias is not None:
            out_2d = out_2d + bias.to(out_2d.dtype)
        if out_2d.dtype != target_dtype:
            out_2d = out_2d.to(target_dtype)
        return out_2d.reshape(*orig_shape[:-1], int(out_2d.shape[-1]))

    dt_str = _DTYPE_TO_METAL.get(x_2d.dtype)
    has_fn, launch_fn, has_m4 = _mps_shader_fns()
    if (
        gshift is not None
        and dt_str is not None
        and qweight.dim() == 2
        and qweight.dtype in (tp.uint8, tp.int32)
        and has_fn is not None
        and launch_fn is not None
    ):
        n_dim = int(qweight.shape[0])
        num_groups = (k_dim + gs - 1) // gs
        out_2d = tp.empty((m_dim, n_dim), dtype=x_2d.dtype, device=x_2d.device)
        if m_dim == 0 or n_dim == 0 or k_dim == 0:
            if k_dim == 0 and out_2d.numel() > 0:
                out_2d.zero_()
        else:
            b_c = qweight if qweight.is_contiguous() else qweight.contiguous()
            s_c = scales if scales.dtype == x_2d.dtype else scales.to(x_2d.dtype)
            if not s_c.is_contiguous():
                s_c = s_c.contiguous()
            if zeros is None:
                z_c = s_c
                no_zeros = True
            else:
                z_c = zeros if zeros.dtype == x_2d.dtype else zeros.to(x_2d.dtype)
                if not z_c.is_contiguous():
                    z_c = z_c.contiguous()
                no_zeros = False
            if bias is None:
                bias_c = s_c
                has_bias = False
            else:
                bias_c = bias if bias.dtype == x_2d.dtype else bias.to(x_2d.dtype)
                if not bias_c.is_contiguous():
                    bias_c = bias_c.contiguous()
                has_bias = True

            a_byte_off = int(x_2d.storage_offset()) * int(x_2d.element_size())
            b_byte_off = int(b_c.storage_offset()) * int(b_c.element_size())
            a_row_bytes = k_dim * int(x_2d.element_size())
            b_row_bytes = k_dim // 2

            # bit3: scales_ng ([N, G]); bit4: no_zeros; bit5: canonical (q-z)*sc; bit6: has_out_bias
            flags = 8 | (16 if no_zeros else 32) | (64 if has_bias else 0)
            if (b_byte_off & 7) == 0 and (b_row_bytes & 7) == 0:
                flags |= 1
            if (b_byte_off & 15) == 0 and (b_row_bytes & 15) == 0:
                flags |= 2
            if (a_byte_off & 15) == 0 and (a_row_bytes & 15) == 0:
                flags |= 4

            params = struct.pack(
                "<8I", m_dim, k_dim, n_dim, gshift, 1, flags, num_groups, 0
            )
            bufs = [x_2d, b_c, s_c, z_c, bias_c, out_2d]
            if m_dim <= 8:
                m_tile = 1 if m_dim <= 1 else (4 if m_dim <= 4 else 8)
                kname = f"w4a16_gemv_{m_tile}_{dt_str}"
                grid = ((n_dim + 7) // 8, (m_dim + m_tile - 1) // m_tile, 1)
                tg = (64, 1, 1)
            else:
                bm_mpp = 32 if m_dim <= 32 else 64
                mpp_name = f"w4a16_gemm_mpp_{bm_mpp}_64_{dt_str}"
                if has_m4 is not None and has_m4() and has_fn(mpp_name):
                    kname = mpp_name
                    grid = ((n_dim + 63) // 64, (m_dim + bm_mpp - 1) // bm_mpp, 1)
                else:
                    kname = f"w4a16_gemm_{dt_str}"
                    grid = ((n_dim + 63) // 64, (m_dim + 63) // 64, 1)
                tg = (128, 1, 1)
            launch_fn(kname, bufs, [params], grid, tg, True, -1)

        if out_2d.dtype != target_dtype:
            out_2d = out_2d.to(target_dtype)
        return out_2d.reshape(*orig_shape[:-1], n_dim)

    from tensorplay.ops.mega import _default_w4a16_mm

    return _default_w4a16_mm(
        x,
        qweight,
        scales,
        zeros=zeros,
        group_size=group_size,
        bias=bias,
        out_dtype=out_dtype,
    )


def _mps_fp8_mm(
    x: Tensor,
    weight: Tensor,
    scale_a: Tensor,
    scale_b: Tensor,
    *,
    bias: Tensor | None = None,
    out_dtype: Any = None,
    use_fast_accum: bool = False,
) -> Tensor:
    """Native Metal FP8 scaled matmul (2-D, 3-D, N-D; tensorwise/rowwise/blockwise)."""
    target_dtype = out_dtype if out_dtype is not None else tp.bfloat16
    return tp._scaled_mm(
        x,
        weight,
        scale_a,
        scale_b,
        bias=bias,
        out_dtype=target_dtype,
        use_fast_accum=use_fast_accum,
    )


def _choose_ce_chunk_size(n_rows: int, vocab_size: int, elem_bytes: int) -> int:
    """Bound transient chunk logits buffer to ~16 MiB so [N, V] is never materialized."""
    row_bytes = max(1, vocab_size * max(1, elem_bytes))
    target_rows = (16 * 1024 * 1024) // row_bytes
    chunk = max(64, min(1024, target_rows))
    return min(n_rows, chunk)


_FUSED_CE_HAS_KERNEL: dict[str, bool] = {}


def _has_cached_mps_kernel(has_fn, name: str) -> bool:
    cached = _FUSED_CE_HAS_KERNEL.get(name)
    if cached is not None:
        return cached
    ok = bool(has_fn(name))
    _FUSED_CE_HAS_KERNEL[name] = ok
    return ok


def _mps_reduce_ce_loss(
    tok_loss: Tensor, target_i64: Tensor, ignore_index: int, is_mean: bool
) -> tuple[Tensor, Tensor] | None:
    has_fn, launch_fn, _ = _mps_shader_fns()
    if (
        has_fn is None
        or launch_fn is None
        or not _has_cached_mps_kernel(has_fn, "fused_ce_reduce_loss")
    ):
        return None
    r_dim = int(tok_loss.shape[0])
    loss_out = tp.empty((), dtype=tp.float32, device=tok_loss.device)
    inv_valid_out = tp.empty((), dtype=tp.float32, device=tok_loss.device)
    params = struct.pack("<IIq", r_dim, 1 if is_mean else 0, int(ignore_index))
    launch_fn(
        "fused_ce_reduce_loss",
        [loss_out, inv_valid_out, tok_loss, target_i64],
        [params],
        (1, 1, 1),
        (256, 1, 1),
        True,
        -1,
    )
    return loss_out, inv_valid_out


_CE_REDUCTION_ID: dict[str, int] = {"none": 0, "mean": 1, "sum": 2}
_MPS_FCE_OPS: tuple[Any, Any, Any, Any] | None = None
_MPS_FCE_RESOLVED: bool = False


def _mps_fused_ce_c_ops() -> tuple[Any, Any, Any, Any]:
    global _MPS_FCE_OPS, _MPS_FCE_RESOLVED
    if _MPS_FCE_RESOLVED and _MPS_FCE_OPS is not None:
        return _MPS_FCE_OPS
    c_mod = getattr(tp, "_C", None)
    if c_mod is None:
        return None, None, None, None
    ops = (
        getattr(c_mod, "_mps_fused_ce_fwd_infer", None),
        getattr(c_mod, "_mps_fused_ce_fwd_train", None),
        getattr(c_mod, "_mps_fused_ce_bwd_out", None),
        getattr(c_mod, "_mps_fused_ce", None),
    )
    _MPS_FCE_OPS = ops
    _MPS_FCE_RESOLVED = True
    return ops


class _MPSFusedCrossEntropy(tp.autograd.Function):
    """Non-destructive native Metal fused CE with integrated reduction."""

    @staticmethod
    def forward(
        ctx, logits: Tensor, target: Tensor, ignore_index: int, reduction: str
    ):
        ig = int(ignore_index)
        ctx.ignore_index = ig
        ctx.reduction = reduction
        _, fwd_train, _, _ = _mps_fused_ce_c_ops()
        if fwd_train is not None:
            loss_out, maxes, sums, inv_valid = fwd_train(
                logits, target, ig, _CE_REDUCTION_ID[reduction]
            )
            ctx.save_for_backward(logits, target, maxes, sums, inv_valid)
            return loss_out

        logits_c = logits if logits.is_contiguous() else logits.contiguous()
        target_i64 = (
            target
            if (
                target.dtype == tp.int64
                and target.is_contiguous()
                and target.storage_offset() == 0
            )
            else target.to(tp.int64).contiguous()
        )
        tok_loss, maxes, sums = tp._C._fused_ce_fwd(logits_c, target_i64, ig)
        if reduction == "none":
            ctx.save_for_backward(logits_c, target_i64, maxes, sums, maxes)
            return tok_loss
        reduced = _mps_reduce_ce_loss(
            tok_loss, target_i64, ig, reduction == "mean"
        )
        if reduced is not None:
            loss_out, inv_valid = reduced
            ctx.save_for_backward(logits_c, target_i64, maxes, sums, inv_valid)
            return loss_out
        if reduction == "sum":
            inv_valid = tp.ones((), dtype=tp.float32, device=logits_c.device)
            ctx.save_for_backward(logits_c, target_i64, maxes, sums, inv_valid)
            return tok_loss.sum()
        valid = (target_i64 != ig).to(tok_loss.dtype).sum().clamp(min=1.0)
        inv_valid = (1.0 / valid).to(tp.float32)
        ctx.save_for_backward(logits_c, target_i64, maxes, sums, inv_valid)
        return tok_loss.sum() * inv_valid

    @staticmethod
    def backward(ctx, grad_out: Tensor):
        logits_c, target_i64, maxes, sums, inv_valid = ctx.saved_tensors
        _, _, bwd_out, _ = _mps_fused_ce_c_ops()
        if bwd_out is not None:
            dlogits = bwd_out(
                logits_c,
                target_i64,
                maxes,
                sums,
                grad_out,
                inv_valid,
                int(ctx.ignore_index),
                ctx.reduction != "none",
            )
            return dlogits, None, None, None

        r_dim = int(logits_c.shape[0])
        v_dim = int(logits_c.shape[1])
        dt_str = _DTYPE_TO_METAL.get(logits_c.dtype)
        has_fn, launch_fn, _ = _mps_shader_fns()
        if (
            dt_str is not None
            and has_fn is not None
            and launch_fn is not None
            and logits_c.storage_offset() == 0
        ):
            dlogits = tp.empty_like(logits_c)
            if r_dim == 0 or v_dim == 0:
                return dlogits, None, None, None
            use_vec8 = (v_dim % 8) == 0
            kname = (
                f"fused_ce_bwd_out_vec8_{dt_str}"
                if use_vec8
                else f"fused_ce_bwd_out_{dt_str}"
            )
            if _has_cached_mps_kernel(has_fn, kname):
                g_f32 = (
                    grad_out
                    if (
                        grad_out.dtype == tp.float32
                        and grad_out.is_contiguous()
                        and grad_out.storage_offset() == 0
                    )
                    else grad_out.to(tp.float32).contiguous()
                )
                scalar_grad = 1 if ctx.reduction != "none" else 0
                if use_vec8:
                    num_vec8 = v_dim >> 3
                    if num_vec8 <= 256:
                        tptg = max(32, ((num_vec8 + 31) // 32) * 32)
                    elif num_vec8 <= 4096:
                        tptg = 256
                    else:
                        tptg = 512
                else:
                    tptg = min(512, max(32, ((v_dim + 127) // 128) * 32))
                params = struct.pack(
                    "<IIqII", r_dim, v_dim, int(ctx.ignore_index), scalar_grad, 1
                )
                launch_fn(
                    kname,
                    [dlogits, logits_c, target_i64, maxes, sums, g_f32, inv_valid],
                    [params],
                    (r_dim, 1, 1),
                    (tptg, 1, 1),
                    True,
                    -1,
                )
                return dlogits, None, None, None
        # Fallback when out-of-place shader is unavailable or logits is offset-viewed.
        dlogits = logits_c.clone()
        eff_grad = (
            (grad_out.to(tp.float32) * inv_valid)
            if ctx.reduction != "none"
            else grad_out.contiguous()
        )
        tp._C._fused_ce_bwd_inplace(
            dlogits, target_i64, maxes, sums, eff_grad, ctx.ignore_index
        )
        return dlogits, None, None, None


class _MPSChunkedLinearCrossEntropy(tp.autograd.Function):
    """Chunked linear + native Metal fused CE without materializing full [N, V] logits."""

    @staticmethod
    def forward(
        ctx,
        hidden: Tensor,
        weight: Tensor,
        bias: Tensor | None,
        target: Tensor,
        ignore_index: int,
        reduction: str,
    ):
        n_rows = int(hidden.shape[0])
        vocab_size = int(weight.shape[0])
        chunk = _choose_ce_chunk_size(n_rows, vocab_size, int(hidden.element_size()))
        target_c = target if target.is_contiguous() else target.contiguous()

        tok_losses: list[Tensor] = []
        maxes_list: list[Tensor] = []
        sums_list: list[Tensor] = []
        for start in range(0, n_rows, chunk):
            end = min(start + chunk, n_rows)
            logits_c = F.linear(hidden[start:end], weight, bias).contiguous()
            tl, mx, sm = tp._C._fused_ce_fwd(
                logits_c, target_c[start:end], int(ignore_index)
            )
            tok_losses.append(tl)
            maxes_list.append(mx)
            sums_list.append(sm)

        tok_loss = tok_losses[0] if len(tok_losses) == 1 else tp.cat(tok_losses, dim=0)
        maxes = maxes_list[0] if len(maxes_list) == 1 else tp.cat(maxes_list, dim=0)
        sums = sums_list[0] if len(sums_list) == 1 else tp.cat(sums_list, dim=0)

        ctx.has_bias = bias is not None
        ctx.ignore_index = int(ignore_index)
        ctx.reduction = reduction
        ctx.chunk_size = chunk
        saved_bias = bias if bias is not None else tp.empty((0,), dtype=weight.dtype, device=weight.device)
        ctx.save_for_backward(hidden, weight, saved_bias, target_c, maxes, sums)

        if reduction == "none":
            return tok_loss
        if reduction == "sum":
            return tok_loss.sum()
        valid = (target_c != int(ignore_index)).to(tok_loss.dtype).sum().clamp(min=1.0)
        return tok_loss.sum() / valid

    @staticmethod
    def backward(ctx, grad_out: Tensor):
        hidden, weight, saved_bias, target_c, maxes, sums = ctx.saved_tensors
        bias = saved_bias if ctx.has_bias else None
        n_rows = int(hidden.shape[0])
        chunk = ctx.chunk_size
        ig = ctx.ignore_index

        if ctx.reduction == "none":
            g_tok = grad_out.to(tp.float32).contiguous()
        elif ctx.reduction == "sum":
            g_tok = grad_out.to(tp.float32).reshape(()).expand(n_rows).contiguous()
        else:
            valid = (target_c != ig).to(tp.float32).sum().clamp(min=1.0)
            g_tok = (grad_out.to(tp.float32).reshape(()) / valid).expand(n_rows).contiguous()

        need_dx = ctx.needs_input_grad[0]
        need_dw = ctx.needs_input_grad[1]
        need_db = ctx.has_bias and ctx.needs_input_grad[2]

        dx = tp.empty_like(hidden) if need_dx else None
        dw = tp.zeros_like(weight) if need_dw else None
        db = tp.zeros_like(bias) if (need_db and bias is not None) else None

        for start in range(0, n_rows, chunk):
            end = min(start + chunk, n_rows)
            h_c = hidden[start:end]
            logits_c = F.linear(h_c, weight, bias).contiguous()
            dlogits_c = tp._C._fused_ce_bwd_inplace(
                logits_c,
                target_c[start:end],
                maxes[start:end],
                sums[start:end],
                g_tok[start:end],
                ig,
            )
            if need_dx and dx is not None:
                dx[start:end] = tp.matmul(dlogits_c, weight)
            if need_dw and dw is not None:
                dw.add_(tp.matmul(dlogits_c.transpose(0, 1), h_c))
            if need_db and db is not None:
                db.add_(dlogits_c.sum(dim=0))

        return dx, dw, db, None, None, None


def _mps_fused_ce(
    input_or_logits: Tensor,
    target: Tensor,
    *,
    linear_weight: Tensor | None = None,
    linear_bias: Tensor | None = None,
    weight: Tensor | None = None,
    reduction: str = "mean",
    ignore_index: int = -100,
    label_smoothing: float = 0.0,
) -> Tensor:
    """Native Metal chunked online-softmax fused cross-entropy."""
    if linear_weight is not None:
        if (
            weight is None
            and label_smoothing == 0.0
            and reduction in ("mean", "sum", "none")
            and input_or_logits.dim() == 2
            and linear_weight.dim() == 2
            and target.dim() == 1
            and input_or_logits.shape[0] == target.shape[0]
            and input_or_logits.shape[1] == linear_weight.shape[1]
            and input_or_logits.shape[0] > 0
            and linear_weight.shape[0] > 0
            and input_or_logits.dtype in _NATIVE_FLOAT_DTYPES
            and target.dtype in (tp.int64, tp.int32)
        ):
            needs_grad = (
                input_or_logits.requires_grad
                or linear_weight.requires_grad
                or (linear_bias is not None and linear_bias.requires_grad)
            )
            if needs_grad:
                return _MPSChunkedLinearCrossEntropy.apply(
                    input_or_logits,
                    linear_weight,
                    linear_bias,
                    target,
                    int(ignore_index),
                    reduction,
                )
            n_rows = int(input_or_logits.shape[0])
            vocab_size = int(linear_weight.shape[0])
            chunk = _choose_ce_chunk_size(
                n_rows, vocab_size, int(input_or_logits.element_size())
            )
            target_c = target if target.is_contiguous() else target.contiguous()
            if reduction == "none":
                parts: list[Tensor] = []
                for start in range(0, n_rows, chunk):
                    end = min(start + chunk, n_rows)
                    logits_c = F.linear(
                        input_or_logits[start:end], linear_weight, linear_bias
                    ).contiguous()
                    tl, _, _ = tp._C._fused_ce_fwd(
                        logits_c, target_c[start:end], int(ignore_index)
                    )
                    parts.append(tl)
                return parts[0] if len(parts) == 1 else tp.cat(parts, dim=0)
            loss_sum = tp.zeros((), dtype=tp.float32, device=input_or_logits.device)
            for start in range(0, n_rows, chunk):
                end = min(start + chunk, n_rows)
                logits_c = F.linear(
                    input_or_logits[start:end], linear_weight, linear_bias
                ).contiguous()
                tl, _, _ = tp._C._fused_ce_fwd(
                    logits_c, target_c[start:end], int(ignore_index)
                )
                loss_sum = loss_sum + tl.sum()
            if reduction == "sum":
                return loss_sum
            valid = (target_c != int(ignore_index)).to(tp.float32).sum().clamp(min=1.0)
            return loss_sum / valid

        logits = F.linear(input_or_logits, linear_weight, linear_bias)
        return F.cross_entropy(
            logits,
            target,
            weight=weight,
            ignore_index=ignore_index,
            reduction=reduction,
            label_smoothing=label_smoothing,
        )

    red_id = _CE_REDUCTION_ID.get(reduction)
    if (
        weight is None
        and label_smoothing == 0.0
        and red_id is not None
        and input_or_logits.dim() == 2
        and target.dim() == 1
        and input_or_logits.dtype in _NATIVE_FLOAT_DTYPES
        and target.dtype in (tp.int64, tp.int32)
    ):
        in_shape = input_or_logits.shape
        if in_shape[0] == target.shape[0] and in_shape[0] > 0 and in_shape[1] > 0:
            fwd_infer, _, _, fused_ce_ag = _mps_fused_ce_c_ops()
            if input_or_logits.requires_grad:
                if fused_ce_ag is not None:
                    return fused_ce_ag(
                        input_or_logits, target, int(ignore_index), red_id
                    )
                return _MPSFusedCrossEntropy.apply(
                    input_or_logits, target, int(ignore_index), reduction
                )
            if fwd_infer is not None:
                return fwd_infer(input_or_logits, target, int(ignore_index), red_id)
            logits_c = (
                input_or_logits
                if input_or_logits.is_contiguous()
                else input_or_logits.contiguous()
            )
            target_i64 = (
                target
                if (
                    target.dtype == tp.int64
                    and target.is_contiguous()
                    and target.storage_offset() == 0
                )
                else target.to(tp.int64).contiguous()
            )
            tok_loss, _, _ = tp._C._fused_ce_fwd(
                logits_c, target_i64, int(ignore_index)
            )
            if reduction == "none":
                return tok_loss
            reduced = _mps_reduce_ce_loss(
                tok_loss, target_i64, int(ignore_index), reduction == "mean"
            )
            if reduced is not None:
                return reduced[0]
            if reduction == "sum":
                return tok_loss.sum()
            valid = (
                (target_i64 != int(ignore_index))
                .to(tok_loss.dtype)
                .sum()
                .clamp(min=1.0)
            )
            return tok_loss.sum() / valid

    return F.cross_entropy(
        input_or_logits,
        target,
        weight=weight,
        ignore_index=ignore_index,
        reduction=reduction,
        label_smoothing=label_smoothing,
    )


def _mps_fused_adamw(
    params: list[Tensor],
    grads: list[Tensor],
    exp_avgs: list[Tensor],
    exp_avg_sqs: list[Tensor],
    state_steps: list[Tensor],
    *,
    lr: float = 1e-3,
    beta1: float = 0.9,
    beta2: float = 0.999,
    weight_decay: float = 0.01,
    eps: float = 1e-8,
    amsgrad: bool = False,
    max_exp_avg_sqs: list[Tensor] | None = None,
    maximize: bool = False,
    grad_scale: Tensor | None = None,
    found_inf: Tensor | None = None,
) -> None:
    """Native Metal multi-tensor fused AdamW (zero host sync, gpuAddress)."""
    if not params:
        return
    max_list = max_exp_avg_sqs if max_exp_avg_sqs is not None else []
    # Match CUDA/MPS step-increment contract: CPU steps are incremented in-place
    # inside native _fused_adamw_; MPS device steps are caller-incremented (with
    # found_inf rollback so step 0 never divides by 1 - beta1**0 == 0).
    host_steps = bool(state_steps) and state_steps[0].device.type == "cpu"
    if not host_steps:
        for step_t in state_steps:
            step_t.add_(1)
    tp._fused_adamw_(
        params,
        grads,
        exp_avgs,
        exp_avg_sqs,
        max_list,
        state_steps,
        float(lr),
        float(beta1),
        float(beta2),
        float(weight_decay),
        float(eps),
        bool(amsgrad),
        bool(maximize),
        grad_scale,
        found_inf,
    )
    if not host_steps and found_inf is not None:
        for step_t in state_steps:
            fi = (
                found_inf
                if step_t.device == found_inf.device
                else found_inf.to(step_t.device)
            )
            step_t.sub_(fi)


def _pair_int(val: tuple[int, int] | int) -> tuple[int, int]:
    if isinstance(val, int):
        return (val, val)
    return (int(val[0]), int(val[1]))


def _mps_deform_conv2d(
    input: Tensor,
    offset: Tensor,
    weight: Tensor,
    bias: Tensor | None = None,
    stride: tuple[int, int] | int = (1, 1),
    padding: tuple[int, int] | int = (0, 0),
    dilation: tuple[int, int] | int = (1, 1),
    mask: Tensor | None = None,
) -> Tensor:
    """Native Metal deformable 2D convolution via ``tp.functional.deform_conv2d``."""
    kh, kw = int(weight.shape[-2]), int(weight.shape[-1])
    groups = int(input.shape[1]) // int(weight.shape[1])
    offset_groups = int(offset.shape[1]) // (2 * kh * kw)
    use_mask = mask is not None
    mask_t = (
        mask
        if use_mask
        else tp.empty((0,), dtype=input.dtype, device=input.device)
    )
    return tp.functional.deform_conv2d(
        input,
        weight,
        offset,
        mask_t,
        bias,
        _pair_int(stride),
        _pair_int(padding),
        _pair_int(dilation),
        groups,
        offset_groups,
        use_mask,
    )


def _mps_pinned_host_alloc(
    shape_or_numel: int | tuple[int, ...] | list[int],
    dtype: Any = None,
    *,
    require_pinned: bool = False,
) -> Tensor:
    """Native page-aligned pinned unified-memory host allocation for MPS."""
    shape = (
        (int(shape_or_numel),)
        if isinstance(shape_or_numel, int)
        else tuple(int(s) for s in shape_or_numel)
    )
    dt = dtype if dtype is not None else tp.uint8
    buf = tp.empty(shape, dtype=dt, device="cpu", pin_memory=True)
    if require_pinned and not bool(buf.is_pinned()):
        raise RuntimeError(
            "MPS pinned host allocation requested (require_pinned=True) "
            "but returned unpinned host memory"
        )
    return buf


def _mps_dequantize_nf4(
    state: dict[str, Any],
    *,
    dtype: Any | None = None,
    codebook: Tensor | None = None,
) -> Tensor:
    """Single-launch native Metal NF4 dequantization (including double-quant)."""
    rows = int(state["out_features"])
    columns = int(state["in_features"])
    block = int(state["block_size"])
    n_blocks = columns // block
    out_dt = dtype if dtype is not None else tp.float32
    packed = state["packed"]
    dt_str = _DTYPE_TO_METAL.get(out_dt)
    has_fn, launch_fn, _ = _mps_shader_fns()
    kname = f"nf4_dequant_mega_{dt_str}" if dt_str is not None else ""

    if (
        has_fn is not None
        and launch_fn is not None
        and kname
        and has_fn(kname)
        and packed.device.type == "mps"
    ):
        out = tp.empty((rows, columns), dtype=out_dt, device=packed.device)
        num_bytes = rows * (columns // 2)
        if num_bytes == 0:
            return out

        packed_c = packed if packed.is_contiguous() else packed.contiguous()
        qscalers = state["quantized_scalers"]
        is_dq = bool(state.get("double_quant", True))
        flags = 4  # high_nibble_first (matches mega.quantize_nf4 packing)

        if is_dq:
            flags |= 1
            sc_c = (
                qscalers
                if (qscalers.dtype == tp.int8 and qscalers.is_contiguous())
                else qscalers.to(tp.int8).contiguous()
            )
            qf = state["quantization_factor"]
            qf_c = (
                qf
                if (qf.dtype == tp.float32 and qf.is_contiguous())
                else qf.to(tp.float32).contiguous()
            )
            sm = state["scaler_mean"]
            sm_c = (
                sm
                if (sm.dtype == tp.float32 and sm.is_contiguous())
                else sm.to(tp.float32).contiguous()
            )
            sb = int(state["scaler_block_size"])
            scaler_blocks_per_row = n_blocks // sb
        else:
            if qscalers.dtype == tp.float32:
                flags |= 2
                sc_c = qscalers if qscalers.is_contiguous() else qscalers.contiguous()
            else:
                sc_c = (
                    qscalers
                    if (qscalers.dtype == tp.int8 and qscalers.is_contiguous())
                    else qscalers.to(tp.int8).contiguous()
                )
            qf_c = packed_c
            sm_c = packed_c
            sb = 1
            scaler_blocks_per_row = n_blocks

        if codebook is not None:
            flags |= 8
            cb_c = (
                codebook
                if (codebook.dtype == tp.float32 and codebook.is_contiguous())
                else codebook.to(tp.float32).contiguous()
            )
        else:
            cb_c = packed_c

        params = struct.pack(
            "<QQQQIIII",
            num_bytes,
            columns // 2,
            n_blocks,
            scaler_blocks_per_row,
            block // 2,
            sb,
            flags,
            0,
        )
        launch_fn(
            kname,
            [packed_c, sc_c, qf_c, sm_c, cb_c, out],
            [params],
            ((num_bytes + 3) // 4, 1, 1),
            (0, 0, 0),
            False,
            -1,
        )
        return out

    from tensorplay.ops.mega import _default_dequantize_nf4

    return _default_dequantize_nf4(state, dtype=dtype, codebook=codebook)


def _mps_gated_delta_rule(
    query: Tensor,
    key: Tensor,
    value: Tensor,
    g: Tensor,
    beta: Tensor,
    *,
    chunk_size: int = 64,
    initial_state: Tensor | None = None,
    output_final_state: bool = False,
    use_qk_l2norm_in_kernel: bool = False,
) -> tuple[Tensor, Tensor | None]:
    """Native Metal chunked GatedDeltaNet via ``F.chunk_gated_delta_rule``."""
    return F.chunk_gated_delta_rule(
        query,
        key,
        value,
        g,
        beta,
        chunk_size=chunk_size,
        initial_state=initial_state,
        output_final_state=output_final_state,
        use_qk_l2norm_in_kernel=use_qk_l2norm_in_kernel,
    )


def register_mps_mega_ops(*, force: bool = False) -> tuple[str, ...]:
    """Register all 14 MPS native Layer 0 primitives into ``tensorplay.ops.mega``."""
    global _REGISTERED
    with _REGISTER_LOCK:
        if _REGISTERED and not force:
            return MPS_MEGA_OPS

        from tensorplay.ops.mega import register_mega_op

        entries = (
            ("paged_attention", _mps_paged_attention),
            ("varlen_flash_attn", _mps_varlen_flash_attn),
            ("rms_norm", _mps_rms_norm),
            ("fused_rope", _mps_fused_rope),
            ("swiglu", _mps_swiglu),
            ("grouped_mm", _mps_grouped_mm),
            ("w4a16_mm", _mps_w4a16_mm),
            ("fp8_mm", _mps_fp8_mm),
            ("fused_ce", _mps_fused_ce),
            ("fused_adamw", _mps_fused_adamw),
            ("deform_conv2d", _mps_deform_conv2d),
            ("pinned_host_alloc", _mps_pinned_host_alloc),
            ("dequantize_nf4", _mps_dequantize_nf4),
            ("gated_delta_rule", _mps_gated_delta_rule),
        )
        for op_name, impl in entries:
            register_mega_op(op_name, "mps", impl, priority=10, overwrite=True)

        _REGISTERED = True
        return MPS_MEGA_OPS
