# Copyright 2026 TensorPlay Authors
# SPDX-License-Identifier: Apache-2.0
"""Canonical Layer 0 accelerator primitive registry for the Mega ecosystem.

Every hardware backend (CUDA, ROCm, MetaX, CoreX, DCU, Vulkan, MPS, CPU,
plus out-of-tree Ascend NPU, MUSA, MLU, and GCU plugins — 12 backends total)
registers its native fused implementations once here via
:func:`register_mega_op`. Upper-layer runtimes (inference, training, RL, and
compiled graph serving) invoke these canonical entry points rather than
hardcoding vendor kernels or Triton imports.
"""

from __future__ import annotations

import math
import threading
from typing import Any, Callable

import tensorplay as tp
import tensorplay.nn.functional as F
from tensorplay import Tensor

CANONICAL_BACKENDS: tuple[str, ...] = (
    "cpu",
    "cuda",
    "rocm",
    "metax",
    "corex",
    "dcu",
    "vulkan",
    "mps",
    "mlu",
    "npu",
    "musa",
    "gcu",
)

_BACKEND_ALIASES: dict[str, str] = {
    "iluvatar": "corex",
    "ix": "corex",
    "bi": "corex",
    "maca": "metax",
    "mx": "metax",
    "ascend": "npu",
    "cann": "npu",
    "cambricon": "mlu",
    "enflame": "gcu",
    "tops": "gcu",
    "hip": "rocm",
    "hygon": "dcu",
}

CANONICAL_MEGA_OPS: tuple[str, ...] = (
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
)

# NormalFloat4 codebook spanning [-1, 1] for block absmax scaling.
NF4_CODEBOOK: tuple[float, ...] = (
    -1.0000,
    -0.6962,
    -0.5251,
    -0.3949,
    -0.2844,
    -0.1848,
    -0.0911,
    0.0000,
    0.0796,
    0.1609,
    0.2461,
    0.3379,
    0.4407,
    0.5626,
    0.7230,
    1.0000,
)

__all__ = [
    "CANONICAL_BACKENDS",
    "CANONICAL_MEGA_OPS",
    "NF4_CODEBOOK",
    "register_mega_op",
    "unregister_mega_op",
    "resolve_mega_op",
    "has_mega_op",
    "list_mega_ops",
    "registered_backends",
    "detect_backend",
    "is_pinned_host_supported",
    "paged_attention",
    "varlen_flash_attn",
    "rms_norm",
    "fused_add_rms_norm",
    "fused_rope",
    "swiglu",
    "grouped_mm",
    "w4a16_mm",
    "fp8_mm",
    "fused_ce",
    "fused_adamw",
    "deform_conv2d",
    "pinned_host_alloc",
    "quantize_nf4",
    "dequantize_nf4",
    "gated_delta_rule",
    "grouped_sparse_attention",
    "mhc_residual",
    "rope_and_cache_write",
    "pack_linear_weight",
    "packed_linear",
    "offset_rms_norm",
    "clipped_swiglu",
    "moe_gating_topk_softmax",
    "moe_init_routing",
    "moe_finalize_routing",
    "matmul_all_reduce",
    "fused_qkv_norm_rope_cache_write",
    "kv_rms_norm_rope_cache",
    "fused_add_rms_norm_dynamic_quant",
    "GroupedMMTilingCache",
    "grouped_mm_tiling_cache",
]

# Maps op_name -> {backend_name: (priority, fn)}
_REGISTRY: dict[str, dict[str, tuple[int, Callable[..., Any]]]] = {}
_REGISTRY_LOCK = threading.RLock()
# Fast lookup cache: (op_name, normalized_backend) -> resolved callable.
# Cleared whenever register_mega_op or unregister_mega_op mutates _REGISTRY.
_DISPATCH_CACHE: dict[tuple[str, str], Callable[..., Any]] = {}
_CUDA_VENDOR_PROBE: tuple[bool, bool] | None = None
_NF4_CODEBOOK_CACHE: dict[tuple[str, Any], Tensor] = {}


def _normalize_backend(backend: Any) -> str:
    if backend is None:
        return ""
    if isinstance(backend, tp.device):
        name = backend.type
    else:
        name = str(backend).strip().lower()
        if ":" in name:
            name = name.split(":", 1)[0]
    if name == "privateuseone":
        custom = _privateuse1_name()
        if custom:
            name = custom
    return _BACKEND_ALIASES.get(name, name)


def _privateuse1_name() -> str:
    mod = getattr(tp, "_C", None)
    getter = getattr(mod, "_get_privateuse1_backend_name", None) if mod is not None else None
    if callable(getter):
        try:
            name = getter()
            if isinstance(name, str) and name:
                return name.strip().lower()
        except Exception:
            pass
    return ""


def _probe_cuda_vendor() -> tuple[bool, bool]:
    global _CUDA_VENDOR_PROBE
    cached = _CUDA_VENDOR_PROBE
    if cached is not None:
        return cached
    if not tp.cuda.is_available():
        _CUDA_VENDOR_PROBE = (False, False)
        return _CUDA_VENDOR_PROBE
    try:
        name = str(tp.cuda.get_device_name(0)).lower()
        is_metax = any(tok in name for tok in ("metax", "mx", "c500", "c550", "mars"))
        is_corex = any(tok in name for tok in ("iluvatar", "corex", "bi-v", "mr-v", "tianshu"))
        _CUDA_VENDOR_PROBE = (is_metax, is_corex)
    except Exception:
        _CUDA_VENDOR_PROBE = (False, False)
    return _CUDA_VENDOR_PROBE


def _is_metax_cuda_active() -> bool:
    return _probe_cuda_vendor()[0]


def _is_corex_cuda_active() -> bool:
    return _probe_cuda_vendor()[1]


def detect_backend(device: Any = None, *, tensor: Any = None) -> str:
    """Resolve the active normalized backend name for dispatch.

    Resolution order:
    1. Explicit ``device`` argument (string or :class:`tensorplay.device`).
    2. Device of ``tensor`` when provided.
    3. Active runtime accelerator (:func:`tensorplay.accelerator.current_accelerator`).
    4. ``"cpu"`` fallback.
    """
    if device is not None:
        return _normalize_backend(device)
    if tensor is not None and hasattr(tensor, "device"):
        return _normalize_backend(tensor.device)
    try:
        acc = tp.accelerator.current_accelerator(check_available=True)
        if acc is not None:
            return _normalize_backend(acc)
    except Exception:
        pass
    if tp.cuda.is_available():
        return "cuda"
    return "cpu"


def _candidate_backends_for(resolved: str) -> tuple[str, ...]:
    candidates: list[str] = []
    if resolved:
        candidates.append(resolved)
    if resolved == "cuda":
        if _is_metax_cuda_active():
            # Allow MetaX-specific overrides registered under "metax" to win on
            # MetaX CUDA-ABI hardware before falling back to generic "cuda".
            candidates.insert(0, "metax")
        elif _is_corex_cuda_active():
            # Allow CoreX-specific overrides registered under "corex" to win on
            # Iluvatar CoreX CUDA-ABI hardware before falling back to generic "cuda".
            candidates.insert(0, "corex")
    elif resolved in ("metax", "corex"):
        candidates.append("cuda")
    custom = _privateuse1_name()
    if resolved and custom and resolved == custom:
        candidates.append("privateuseone")
    candidates.append("default")
    # Preserve order while deduplicating.
    seen: set[str] = set()
    ordered: list[str] = []
    for item in candidates:
        if item and item not in seen:
            seen.add(item)
            ordered.append(item)
    return tuple(ordered)


def register_mega_op(
    op_name: str,
    backend: str,
    fn: Callable[..., Any] | None = None,
    *,
    priority: int = 0,
    overwrite: bool = True,
) -> Callable[..., Any]:
    """Register a backend implementation for a canonical Mega primitive.

    Can be called directly ``register_mega_op("rms_norm", "npu", impl)`` or
    used as a decorator ``@register_mega_op("rms_norm", "npu")``.
    """
    if not isinstance(op_name, str) or not op_name.strip():
        raise ValueError("op_name must be a non-empty string")
    op_key = op_name.strip()
    backend_key = _normalize_backend(backend)
    if not backend_key:
        raise ValueError("backend must be a non-empty backend name")

    def _decorator(impl: Callable[..., Any]) -> Callable[..., Any]:
        if not callable(impl):
            raise TypeError(f"mega op implementation must be callable, got {type(impl).__name__}")
        with _REGISTRY_LOCK:
            bucket = _REGISTRY.setdefault(op_key, {})
            existing = bucket.get(backend_key)
            if existing is not None:
                if not overwrite:
                    raise ValueError(
                        f"mega op {op_key!r} already registered for backend {backend_key!r}"
                    )
                if priority < existing[0]:
                    return impl
            bucket[backend_key] = (int(priority), impl)
            _DISPATCH_CACHE.clear()
        return impl

    if fn is None:
        return _decorator
    return _decorator(fn)


def unregister_mega_op(op_name: str, backend: str) -> bool:
    """Remove a previously registered backend implementation.

    Returns ``True`` if an entry existed and was removed, ``False`` otherwise.
    """
    op_key = op_name.strip()
    backend_key = _normalize_backend(backend)
    with _REGISTRY_LOCK:
        bucket = _REGISTRY.get(op_key)
        if bucket is None or backend_key not in bucket:
            return False
        del bucket[backend_key]
        _DISPATCH_CACHE.clear()
        return True


def resolve_mega_op(
    op_name: str,
    backend: Any = None,
    *,
    tensor: Any = None,
) -> Callable[..., Any]:
    """Resolve the active callable for ``op_name`` on ``backend`` or ``tensor``."""
    # Lock-free hot path for tensor-driven dispatch on canonical backends.
    if backend is None and tensor is not None:
        dev = getattr(tensor, "device", None)
        if dev is not None:
            dev_type = dev.type
            if dev_type != "privateuseone":
                cached = _DISPATCH_CACHE.get((op_name, dev_type))
                if cached is not None:
                    return cached

    op_key = op_name.strip()
    resolved_backend = detect_backend(backend, tensor=tensor)
    cache_key = (op_key, resolved_backend)
    cached = _DISPATCH_CACHE.get(cache_key)
    if cached is not None:
        return cached
    candidates = _candidate_backends_for(resolved_backend)
    with _REGISTRY_LOCK:
        bucket = _REGISTRY.get(op_key)
        if bucket is None:
            raise KeyError(f"Unknown mega op {op_key!r}")
        for cand in candidates:
            entry = bucket.get(cand)
            if entry is not None:
                _DISPATCH_CACHE[cache_key] = entry[1]
                return entry[1]
    raise LookupError(
        f"No implementation registered for mega op {op_key!r} "
        f"(tried backends: {candidates})"
    )


def has_mega_op(op_name: str, backend: Any = None) -> bool:
    """Return ``True`` if ``op_name`` has a registration (optionally on ``backend``)."""
    op_key = op_name.strip()
    with _REGISTRY_LOCK:
        bucket = _REGISTRY.get(op_key)
        if not bucket:
            return False
        if backend is None:
            return True
        return _normalize_backend(backend) in bucket


def registered_backends(op_name: str) -> tuple[str, ...]:
    """Return sorted backend names registered for ``op_name``."""
    op_key = op_name.strip()
    with _REGISTRY_LOCK:
        bucket = _REGISTRY.get(op_key)
        if not bucket:
            return ()
        return tuple(sorted(bucket.keys()))


def list_mega_ops(backend: Any = None) -> dict[str, tuple[str, ...]]:
    """List registered mega ops and their backends.

    When ``backend`` is supplied, only ops with an explicit registration for
    that backend are included.
    """
    filter_key = _normalize_backend(backend) if backend is not None else None
    with _REGISTRY_LOCK:
        out: dict[str, tuple[str, ...]] = {}
        for op_key in sorted(_REGISTRY.keys()):
            backends = tuple(sorted(_REGISTRY[op_key].keys()))
            if filter_key is not None and filter_key not in backends:
                continue
            out[op_key] = backends
        return out


# ---------------------------------------------------------------------------
# Portable Layer 0 default implementations
# ---------------------------------------------------------------------------


def _default_paged_attention(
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
    """Portable paged attention over ``[num_blocks, block_size, H_kv, D]`` pools.

    Supports 3-D decode queries ``[B, H, D]`` and 4-D queries ``[B, H, Q, D]``.
    """
    squeeze_q = query.dim() == 3
    q4 = query.unsqueeze(2) if squeeze_q else query
    batch, num_heads, q_len, head_dim = q4.shape
    block_size = int(key_cache.shape[1])
    num_kv_heads = int(key_cache.shape[2])
    v_dim = int(value_cache.shape[3])
    attn_scale = (1.0 / math.sqrt(head_dim)) if scale is None else float(scale)

    # Fast native varlen/paged CUDA route when shapes & options fit.
    win_l, win_r = int(window_size[0]), int(window_size[1])
    eff_window = (win_l, 0) if causal else (win_l, win_r)
    if (
        q4.device.type == "cuda"
        and softcap == 0.0
        and head_dim == v_dim
        and block_size % 128 == 0
    ):
        try:
            from tensorplay.nn.attention.varlen import varlen_attn

            cu_q = tp.arange(0, (batch + 1) * q_len, q_len, dtype=tp.int32, device=q4.device)
            q_flat = q4.transpose(1, 2).reshape(batch * q_len, num_heads, head_dim).contiguous()
            out_flat = varlen_attn(
                q_flat,
                key_cache,
                value_cache,
                cu_q,
                None,
                q_len,
                int(block_table.shape[1]) * block_size,
                scale=attn_scale,
                window_size=eff_window,
                enable_gqa=(num_heads != num_kv_heads),
                seqused_k=seqused_k.to(tp.int32),
                block_table=block_table.to(tp.int32),
            )
            out4 = out_flat.reshape(batch, q_len, num_heads, v_dim).transpose(1, 2)
            return out4.squeeze(2) if squeeze_q else out4
        except Exception:
            pass

    # Portable block-gather reference path (CPU, MPS, Vulkan, PrivateUse1).
    flat_k = key_cache.reshape(-1, num_kv_heads, head_dim)
    flat_v = value_cache.reshape(-1, num_kv_heads, v_dim)
    seq_lens = [int(v) for v in seqused_k.tolist()]
    outputs: list[Tensor] = []
    use_gqa = num_heads != num_kv_heads and (num_heads % num_kv_heads == 0)
    offsets = tp.arange(block_size, device=q4.device, dtype=tp.int64)
    fast_sdpa = softcap == 0.0 and window_size == (-1, -1) and (not causal or q_len == 1)

    for b in range(batch):
        kv_len = seq_lens[b]
        if kv_len <= 0:
            outputs.append(tp.zeros((1, num_heads, q_len, v_dim), dtype=q4.dtype, device=q4.device))
            continue
        n_blocks = (kv_len + block_size - 1) // block_size
        blocks = block_table[b, :n_blocks].long()
        slots = (blocks.unsqueeze(1) * block_size + offsets.unsqueeze(0)).reshape(-1)[:kv_len]
        kb = flat_k[slots].transpose(0, 1).unsqueeze(0)  # [1, H_kv, kv_len, D]
        vb = flat_v[slots].transpose(0, 1).unsqueeze(0)  # [1, H_kv, kv_len, V]
        qb = q4[b : b + 1]  # [1, H, Q, D]

        if fast_sdpa:
            ob = F.scaled_dot_product_attention(
                qb, kb, vb, scale=attn_scale, is_causal=False, enable_gqa=use_gqa
            )
        else:
            if use_gqa:
                rep = num_heads // num_kv_heads
                kb = kb.repeat_interleave(rep, dim=1)
                vb = vb.repeat_interleave(rep, dim=1)
            scores = tp.matmul(qb.float(), kb.float().transpose(-2, -1)) * attn_scale
            if softcap > 0.0:
                scores = tp.tanh(scores / softcap) * softcap
            q_pos = tp.arange(kv_len - q_len, kv_len, device=q4.device).unsqueeze(1)
            k_pos = tp.arange(kv_len, device=q4.device).unsqueeze(0)
            mask = tp.zeros((q_len, kv_len), dtype=tp.bool, device=q4.device)
            if causal:
                mask = mask | (k_pos > q_pos)
            if win_l >= 0:
                mask = mask | ((q_pos - k_pos) > win_l)
            if win_r >= 0:
                mask = mask | ((k_pos - q_pos) > win_r)
            if bool(mask.any().item()):
                scores = scores.masked_fill(mask.unsqueeze(0).unsqueeze(0), float("-inf"))
            probs = F.softmax(scores, dim=-1).to(vb.dtype)
            ob = tp.matmul(probs, vb)
        outputs.append(ob if ob.dtype == q4.dtype else ob.to(q4.dtype))

    result = tp.cat(outputs, dim=0)
    return result.squeeze(2) if squeeze_q else result


def _default_varlen_flash_attn(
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
    """Variable-length packed attention with native CUDA and portable fallback."""
    win_l, win_r = int(window_size[0]), int(window_size[1])
    # In varlen_attn, causal masking is encoded by right window == 0.
    eff_window = (win_l, 0) if causal else (win_l, win_r)
    if query.device.type == "cuda":
        try:
            from tensorplay.nn.attention.varlen import varlen_attn

            return varlen_attn(
                query,
                key,
                value,
                cu_seqlens_q,
                cu_seqlens_k,
                max_seqlen_q,
                max_seqlen_k,
                return_aux=return_aux,
                scale=scale,
                window_size=eff_window,
                enable_gqa=enable_gqa,
                seqused_k=seqused_k,
                block_table=block_table,
            )
        except Exception:
            pass

    # Portable per-sequence SDPA path for packed [total_tokens, H, D] inputs.
    cu_q_list = [int(v) for v in cu_seqlens_q.tolist()]
    batch = len(cu_q_list) - 1
    if cu_seqlens_k is not None:
        cu_k_list = [int(v) for v in cu_seqlens_k.tolist()]
    else:
        cu_k_list = cu_q_list
    seq_k_list = [int(v) for v in seqused_k.tolist()] if seqused_k is not None else None
    num_heads = int(query.shape[1])
    num_kv_heads = int(key.shape[1])
    use_gqa = num_heads != num_kv_heads and (num_heads % num_kv_heads == 0)
    head_dim = int(query.shape[2])
    attn_scale = (1.0 / math.sqrt(head_dim)) if scale is None else float(scale)
    has_window = win_l >= 0 or (not causal and win_r >= 0)

    parts: list[Tensor] = []
    for b in range(batch):
        qs, qe = cu_q_list[b], cu_q_list[b + 1]
        ks, ke = cu_k_list[b], cu_k_list[b + 1]
        if seq_k_list is not None:
            ke = ks + seq_k_list[b]
        q_len = qe - qs
        k_len = ke - ks
        if q_len <= 0:
            continue
        qb = query[qs:qe].transpose(0, 1).unsqueeze(0)
        kb = key[ks:ke].transpose(0, 1).unsqueeze(0)
        vb = value[ks:ke].transpose(0, 1).unsqueeze(0)
        if not has_window and (not causal or q_len == k_len):
            ob = F.scaled_dot_product_attention(
                qb, kb, vb, scale=attn_scale, is_causal=causal, enable_gqa=use_gqa
            )
        else:
            if use_gqa:
                rep = num_heads // num_kv_heads
                kb = kb.repeat_interleave(rep, dim=1)
                vb = vb.repeat_interleave(rep, dim=1)
            scores = tp.matmul(qb.float(), kb.float().transpose(-2, -1)) * attn_scale
            q_pos = tp.arange(k_len - q_len, k_len, device=query.device).unsqueeze(1)
            k_pos = tp.arange(k_len, device=query.device).unsqueeze(0)
            mask = tp.zeros((q_len, k_len), dtype=tp.bool, device=query.device)
            if causal:
                mask = mask | (k_pos > q_pos)
            if win_l >= 0:
                mask = mask | ((q_pos - k_pos) > win_l)
            if win_r >= 0:
                mask = mask | ((k_pos - q_pos) > win_r)
            if bool(mask.any().item()):
                scores = scores.masked_fill(mask.unsqueeze(0).unsqueeze(0), float("-inf"))
            probs = F.softmax(scores, dim=-1).to(vb.dtype)
            ob = tp.matmul(probs, vb).to(query.dtype)
        parts.append(ob.squeeze(0).transpose(0, 1))
    if not parts:
        return tp.zeros_like(query)
    return tp.cat(parts, dim=0)


def _default_rms_norm(
    x: Tensor,
    weight: Tensor | None = None,
    eps: float = 1e-6,
    *,
    normalized_shape: tuple[int, ...] | None = None,
) -> Tensor:
    shape = normalized_shape if normalized_shape is not None else (int(x.shape[-1]),)
    return tp.rms_norm(x, shape, weight=weight, eps=eps)


def _default_fused_add_rms_norm(
    x: Tensor,
    residual: Tensor,
    weight: Tensor | None = None,
    eps: float = 1e-6,
) -> tuple[Tensor, Tensor]:
    updated = x + residual
    return rms_norm(updated, weight=weight, eps=eps), updated


def _apply_rotary_portable(
    x: Tensor, cos: Tensor, sin: Tensor, *, interleaved: bool = False
) -> Tensor:
    head_dim = int(x.shape[-1])
    half = head_dim // 2
    # Broadcast cos/sin against [..., seq, head_dim] or [..., seq, head_dim//2]
    c = cos
    s = sin
    if c.shape[-1] == head_dim:
        c_half = c[..., :half]
        s_half = s[..., :half]
    else:
        c_half = c
        s_half = s
    while c_half.dim() < x.dim():
        c_half = c_half.unsqueeze(0)
        s_half = s_half.unsqueeze(0)
    if c_half.dim() == x.dim() and x.dim() == 4 and c_half.shape[1] != x.shape[1] and c_half.shape[2] == x.shape[2]:
        pass
    elif x.dim() == 4 and cos.dim() == 2:
        # [seq, D/2] -> [1, 1, seq, D/2] when x is [B, H, S, D], or [1, S, 1, D/2]
        if x.shape[2] == cos.shape[0]:
            c_half = c_half.reshape(1, 1, cos.shape[0], half)
            s_half = s_half.reshape(1, 1, sin.shape[0], half)
        elif x.shape[1] == cos.shape[0]:
            c_half = c_half.reshape(1, cos.shape[0], 1, half)
            s_half = s_half.reshape(1, sin.shape[0], 1, half)
    c_half = c_half.to(x.dtype)
    s_half = s_half.to(x.dtype)
    if interleaved:
        x_even = x[..., 0::2]
        x_odd = x[..., 1::2]
        out_even = x_even * c_half - x_odd * s_half
        out_odd = x_even * s_half + x_odd * c_half
        return tp.stack((out_even, out_odd), dim=-1).reshape_as(x)
    x1 = x[..., :half]
    x2 = x[..., half:]
    return tp.cat((x1 * c_half - x2 * s_half, x2 * c_half + x1 * s_half), dim=-1)


_NATIVE_ROPE_DTYPES = (tp.float32, tp.float64, tp.float16, tp.bfloat16)


def _prepare_neox_cos_sin(
    query: Tensor,
    cos: Tensor,
    sin: Tensor,
    position_offset: int,
) -> tuple[Tensor, Tensor] | None:
    """Prepare ``[B, S, D//2]`` tables for native ``_fused_rope_neox``."""
    if query.dim() != 4 or query.dtype not in _NATIVE_ROPE_DTYPES:
        return None
    if query.device.type not in ("cuda", "cpu", "npu", "privateuseone"):
        return None
    batch, _heads, seq_len, head_dim = query.shape
    if head_dim == 0 or (head_dim & 1) != 0:
        return None
    half = head_dim // 2
    if cos.device != query.device or sin.device != query.device:
        return None
    if cos.dtype != sin.dtype or cos.dtype not in _NATIVE_ROPE_DTYPES:
        return None
    if cos.dtype != query.dtype and not (
        query.dtype in (tp.float16, tp.bfloat16) and cos.dtype == tp.float32
    ):
        return None

    c, s = cos, sin
    if c.dim() == 4 and c.shape[1] == 1:
        c = c.squeeze(1)
        s = s.squeeze(1)
    if c.dim() == 2:
        if c.shape[0] < position_offset + seq_len:
            return None
        c = c[position_offset : position_offset + seq_len]
        s = s[position_offset : position_offset + seq_len]
        if c.shape[-1] == head_dim:
            c = c[:, :half]
            s = s[:, :half]
        elif c.shape[-1] != half:
            return None
        c = c.unsqueeze(0).expand(batch, seq_len, half)
        s = s.unsqueeze(0).expand(batch, seq_len, half)
        return c, s
    if c.dim() == 3:
        if c.shape[1] < position_offset + seq_len:
            return None
        c = c[:, position_offset : position_offset + seq_len]
        s = s[:, position_offset : position_offset + seq_len]
        if c.shape[-1] == head_dim:
            c = c[..., :half]
            s = s[..., :half]
        elif c.shape[-1] != half:
            return None
        if c.shape[0] == 1 and batch > 1:
            c = c.expand(batch, seq_len, half)
            s = s.expand(batch, seq_len, half)
        elif c.shape[0] != batch:
            return None
        return c, s
    return None


def _default_fused_rope(
    query: Tensor,
    key: Tensor,
    cos: Tensor,
    sin: Tensor,
    *,
    position_offset: int = 0,
    interleaved: bool = False,
) -> tuple[Tensor, Tensor]:
    if interleaved:
        # Native tp.fused_rope rotates interleaved (even, odd) coordinate pairs.
        try:
            return tp.fused_rope(query, key, cos, sin, position_offset)
        except Exception:
            pass
    else:
        # Native _fused_rope_neox rotates split-half (first half, second half)
        # coordinates on CUDA and CPU.
        if (
            query.dim() == 4
            and key.dim() == 4
            and query.shape[0] == key.shape[0]
            and query.shape[2] == key.shape[2]
            and query.shape[3] == key.shape[3]
            and query.dtype == key.dtype
            and query.device == key.device
        ):
            prepared = _prepare_neox_cos_sin(query, cos, sin, position_offset)
            if prepared is not None:
                c3, s3 = prepared
                try:
                    return (
                        tp._C._fused_rope_neox(query, c3, s3),
                        tp._C._fused_rope_neox(key, c3, s3),
                    )
                except Exception:
                    pass
    if position_offset != 0 and cos.dim() >= 2:
        seq_len = int(query.shape[2]) if query.dim() == 4 else int(query.shape[1])
        if cos.dim() == 2:
            cos = cos[position_offset : position_offset + seq_len]
            sin = sin[position_offset : position_offset + seq_len]
        elif cos.dim() == 3:
            cos = cos[:, position_offset : position_offset + seq_len]
            sin = sin[:, position_offset : position_offset + seq_len]
    return (
        _apply_rotary_portable(query, cos, sin, interleaved=interleaved),
        _apply_rotary_portable(key, cos, sin, interleaved=interleaved),
    )


def _default_swiglu(x_or_gate: Tensor, up: Tensor | None = None) -> Tensor:
    if up is None:
        gate, up_part = x_or_gate.chunk(2, dim=-1)
        return F.silu(gate) * up_part
    return F.silu(x_or_gate) * up


class GroupedMMTilingCache:
    """SwiftGMM-style shape-aware GEMV/GEMM dispatch and tiling cache.

    Caches optimal execution mode (``"gemv"`` vs ``"gemm"``) and tile hints
    keyed by ``(backend, num_experts, total_tokens, k_dim, n_dim, dtype)``.
    Decode-regime MoE shapes with tiny average tokens per expert route to
    compact per-active-expert GEMV/mm dispatch to maximize memory bandwidth
    utilization, while dense prefill/training shapes route to native grouped
    GEMM.
    """

    def __init__(self, *, gemv_avg_tokens_threshold: float = 4.0, max_entries: int = 4096) -> None:
        self._lock = threading.RLock()
        self._entries: dict[tuple[Any, ...], dict[str, Any]] = {}
        self.gemv_avg_tokens_threshold = float(gemv_avg_tokens_threshold)
        self.max_entries = int(max_entries)
        self.hits = 0
        self.misses = 0

    def _make_key(
        self,
        backend: str,
        num_experts: int,
        total_tokens: int,
        k_dim: int,
        n_dim: int,
        dtype: Any,
    ) -> tuple[Any, ...]:
        # Bucket total_tokens into small exact values (<=32) and power-of-2
        # buckets above 32 so dynamic sequence lengths reuse cached plans.
        tok_bucket = total_tokens if total_tokens <= 32 else (1 << (total_tokens - 1).bit_length())
        return (str(backend), int(num_experts), int(tok_bucket), int(k_dim), int(n_dim), str(dtype))

    def select_plan(
        self,
        backend: str,
        num_experts: int,
        total_tokens: int,
        k_dim: int,
        n_dim: int,
        dtype: Any,
    ) -> dict[str, Any]:
        key = self._make_key(backend, num_experts, total_tokens, k_dim, n_dim, dtype)
        with self._lock:
            cached = self._entries.get(key)
            if cached is not None:
                self.hits += 1
                return cached
            self.misses += 1
            avg_tokens = float(total_tokens) / float(max(num_experts, 1))
            if total_tokens == 0:
                mode = "empty"
                tile_m = 0
            elif avg_tokens <= self.gemv_avg_tokens_threshold:
                mode = "gemv"
                tile_m = max(1, min(16, int(math.ceil(avg_tokens))))
            else:
                mode = "gemm"
                tile_m = 64 if avg_tokens < 64 else 128
            plan = {
                "mode": mode,
                "avg_tokens": avg_tokens,
                "tile_m": tile_m,
                "tile_n": 128 if n_dim >= 128 else max(16, n_dim),
                "tile_k": 64 if k_dim >= 64 else max(16, k_dim),
            }
            if len(self._entries) >= self.max_entries:
                self._entries.clear()
            self._entries[key] = plan
            return plan

    def record_plan(
        self,
        backend: str,
        num_experts: int,
        total_tokens: int,
        k_dim: int,
        n_dim: int,
        dtype: Any,
        plan: dict[str, Any],
    ) -> None:
        key = self._make_key(backend, num_experts, total_tokens, k_dim, n_dim, dtype)
        with self._lock:
            if len(self._entries) >= self.max_entries:
                self._entries.clear()
            self._entries[key] = dict(plan)

    def clear(self) -> None:
        with self._lock:
            self._entries.clear()
            self.hits = 0
            self.misses = 0

    def stats(self) -> dict[str, int]:
        with self._lock:
            return {
                "entries": len(self._entries),
                "hits": self.hits,
                "misses": self.misses,
            }


_GROUPED_MM_TILING_CACHE = GroupedMMTilingCache()


def grouped_mm_tiling_cache() -> GroupedMMTilingCache:
    """Return the global Layer 0 SwiftGMM-style tiling & dispatch cache."""
    return _GROUPED_MM_TILING_CACHE


def _compact_grouped_gemv_mm(
    input: Tensor,
    mat2: Tensor,
    offs: Tensor,
) -> Tensor:
    """Compact per-active-expert dispatch skipping zero-token experts."""
    offs_list = [int(offs[i].item()) for i in range(int(offs.shape[0]))]
    n_dim = int(mat2.shape[-1])
    total_m = int(input.shape[0])
    if total_m == 0:
        return tp.empty((0, n_dim), dtype=input.dtype, device=input.device)
    out_chunks: list[Tensor] = []
    start = 0
    for g, end in enumerate(offs_list):
        if end > start:
            out_chunks.append(tp.matmul(input[start:end], mat2[g]))
        start = end
    if not out_chunks:
        return tp.empty((0, n_dim), dtype=input.dtype, device=input.device)
    if len(out_chunks) == 1:
        return out_chunks[0]
    return tp.cat(out_chunks, dim=0)


def _default_grouped_mm(
    input: Tensor,
    mat2: Tensor,
    offs: Tensor | None = None,
) -> Tensor:
    if offs is None:
        return tp.matmul(input, mat2)
    num_experts = int(mat2.shape[0]) if mat2.dim() >= 3 else int(offs.shape[0])
    total_tokens = int(input.shape[0]) if input.dim() >= 2 else 0
    k_dim = int(input.shape[-1]) if input.dim() >= 1 else 0
    n_dim = int(mat2.shape[-1]) if mat2.dim() >= 1 else 0
    backend_name = detect_backend(tensor=input)
    plan = _GROUPED_MM_TILING_CACHE.select_plan(
        backend_name, num_experts, total_tokens, k_dim, n_dim, input.dtype
    )
    if plan["mode"] == "empty":
        return tp.empty((0, n_dim), dtype=input.dtype, device=input.device)
    if plan["mode"] == "gemm":
        try:
            return tp.grouped_mm(input, mat2, offs)
        except Exception:
            pass
    else:
        # In decode/GEMV regime, try compact active-expert path on CPU or
        # fallback cleanly when native grouped_mm is unavailable.
        if backend_name != "cpu":
            try:
                return tp.grouped_mm(input, mat2, offs)
            except Exception:
                pass
    return _compact_grouped_gemv_mm(input, mat2, offs)


def _default_w4a16_mm(
    x: Tensor,
    qweight: Tensor,
    scales: Tensor,
    zeros: Tensor | None = None,
    *,
    group_size: int = 128,
    bias: Tensor | None = None,
    out_dtype: Any = None,
) -> Tensor:
    """Portable W4A16 matmul over packed unsigned 4-bit weights.

    Accepts ``qweight`` packed either as ``uint8`` (2 nibbles/byte, low nibble
    first) with shape ``[N, K // 2]`` or ``int32`` (8 nibbles/word, low nibble
    first) with shape ``[N, K // 8]``. ``scales`` has shape
    ``[N, K // group_size]``; optional ``zeros`` shares that shape (defaults to
    symmetric zero-point ``8.0``).
    """
    compute_dtype = out_dtype if out_dtype is not None else x.dtype
    n_out = int(qweight.shape[0])
    if qweight.dtype == tp.uint8:
        lo = (qweight & 0x0F).to(tp.float32)
        hi = ((qweight >> 4) & 0x0F).to(tp.float32)
        unpacked = tp.stack((lo, hi), dim=-1).reshape(n_out, -1)
    elif qweight.dtype == tp.int32:
        nibbles = [((qweight >> (4 * i)) & 0x0F).to(tp.float32) for i in range(8)]
        unpacked = tp.stack(nibbles, dim=-1).reshape(n_out, -1)
    else:
        unpacked = qweight.to(tp.float32)

    k_in = int(unpacked.shape[1])
    n_groups = k_in // group_size
    grouped = unpacked.reshape(n_out, n_groups, group_size)
    s = scales.to(tp.float32).reshape(n_out, n_groups, 1)
    z = zeros.to(tp.float32).reshape(n_out, n_groups, 1) if zeros is not None else 8.0
    w = ((grouped - z) * s).reshape(n_out, k_in).to(compute_dtype)
    out = F.linear(x.to(compute_dtype), w, bias.to(compute_dtype) if bias is not None else None)
    return out


def _expand_fp8_scale_portable(mat: Tensor, scale: Tensor) -> Tensor:
    s = scale if scale.dtype == tp.float32 else scale.to(tp.float32)
    if s.numel() == 1:
        return s
    if s.dim() == 2 and mat.dim() == 2:
        d0, d1 = int(mat.shape[0]), int(mat.shape[1])
        s0, s1 = int(s.shape[0]), int(s.shape[1])
        if s0 not in (1, d0):
            blk0 = (d0 + s0 - 1) // s0
            s = s.repeat_interleave(blk0, dim=0)[:d0]
        if s1 not in (1, d1):
            blk1 = (d1 + s1 - 1) // s1
            s = s.repeat_interleave(blk1, dim=1)[:, :d1]
    return s


def _default_fp8_mm(
    x: Tensor,
    weight: Tensor,
    scale_a: Tensor,
    scale_b: Tensor,
    *,
    bias: Tensor | None = None,
    out_dtype: Any = None,
    use_fast_accum: bool = False,
) -> Tensor:
    target_dtype = out_dtype if out_dtype is not None else tp.bfloat16
    if x.device.type == "cuda":
        try:
            return tp._scaled_mm(
                x,
                weight,
                scale_a,
                scale_b,
                bias=bias,
                out_dtype=target_dtype,
                use_fast_accum=use_fast_accum,
            )
        except Exception:
            pass
    sa = _expand_fp8_scale_portable(x, scale_a)
    sb = _expand_fp8_scale_portable(weight, scale_b)
    a = x.to(tp.float32) * sa
    b = weight.to(tp.float32) * sb
    out = tp.matmul(a, b)
    if bias is not None:
        out = out + bias.to(tp.float32)
    return out if out.dtype == target_dtype else out.to(target_dtype)


class _ChunkedLinearCrossEntropyFn(tp.autograd.Function):
    """Vocab-chunked online-LogSumExp linear cross-entropy with exact backward.

    Avoids materializing the full ``[N, V]`` logits tensor in HBM by streaming
    ``[N, chunk_v]`` slices across the vocabulary dimension, cutting peak
    memory and Cube/Vector cross-engine traffic on large vocabularies (e.g.
    248K tokens).
    """

    @staticmethod
    def forward(
        ctx,
        hidden: Tensor,
        linear_weight: Tensor,
        linear_bias: Tensor | None,
        target: Tensor,
        reduction: str,
        ignore_index: int,
        label_smoothing: float,
        vocab_chunk: int,
    ) -> Tensor:
        n_rows, d_in = int(hidden.shape[0]), int(hidden.shape[1])
        vocab_size = int(linear_weight.shape[0])
        device = hidden.device
        tgt = target.to(tp.int64)
        valid_mask = tgt != ignore_index
        valid_count = valid_mask.to(tp.float32).sum()

        # Pass 1: online max + sumexp + target logit + smoothed sum across vocab chunks.
        running_max = tp.full((n_rows,), float("-inf"), dtype=tp.float32, device=device)
        running_sumexp = tp.zeros((n_rows,), dtype=tp.float32, device=device)
        target_logits = tp.zeros((n_rows,), dtype=tp.float32, device=device)
        sum_logits = tp.zeros((n_rows,), dtype=tp.float32, device=device) if label_smoothing > 0.0 else None

        for v0 in range(0, vocab_size, vocab_chunk):
            v1 = min(vocab_size, v0 + vocab_chunk)
            w_chunk = linear_weight[v0:v1]
            b_chunk = linear_bias[v0:v1] if linear_bias is not None else None
            logits_c = F.linear(hidden, w_chunk, b_chunk).to(tp.float32)
            chunk_max = logits_c.max(dim=-1).values
            new_max = tp.maximum(running_max, chunk_max)
            scale_old = tp.where(
                running_max == float("-inf"),
                tp.zeros_like(new_max),
                tp.exp(running_max - new_max),
            )
            running_sumexp = running_sumexp * scale_old + tp.exp(logits_c - new_max.unsqueeze(-1)).sum(dim=-1)
            running_max = new_max

            in_chunk = valid_mask & (tgt >= v0) & (tgt < v1)
            if in_chunk.any():
                local_tgt = (tgt - v0).clamp(0, v1 - v0 - 1)
                gathered = logits_c.gather(1, local_tgt.unsqueeze(-1)).squeeze(-1)
                target_logits = tp.where(in_chunk, gathered, target_logits)

            if sum_logits is not None:
                sum_logits = sum_logits + logits_c.sum(dim=-1)

        lse = running_max + tp.log(running_sumexp.clamp(min=1e-30))
        nll = lse - target_logits
        if sum_logits is not None:
            smooth_loss = lse - sum_logits / float(vocab_size)
            per_row = (1.0 - label_smoothing) * nll + label_smoothing * smooth_loss
        else:
            per_row = nll
        per_row = tp.where(valid_mask, per_row, tp.zeros_like(per_row))

        if reduction == "none":
            out = per_row
        elif reduction == "sum":
            out = per_row.sum()
        else:
            denom = valid_count.clamp(min=1.0)
            out = per_row.sum() / denom

        ctx.save_for_backward(hidden, linear_weight, tgt, lse, valid_mask, valid_count)
        ctx.has_bias = linear_bias is not None
        ctx.linear_bias = linear_bias
        ctx.reduction = reduction
        ctx.label_smoothing = float(label_smoothing)
        ctx.vocab_chunk = int(vocab_chunk)
        return out

    @staticmethod
    def backward(ctx, grad_out: Tensor):
        hidden, linear_weight, tgt, lse, valid_mask, valid_count = ctx.saved_tensors
        linear_bias = ctx.linear_bias
        reduction = ctx.reduction
        label_smoothing = ctx.label_smoothing
        vocab_chunk = ctx.vocab_chunk
        n_rows = int(hidden.shape[0])
        vocab_size = int(linear_weight.shape[0])

        if reduction == "none":
            row_scale = grad_out.to(tp.float32) * valid_mask.to(tp.float32)
        elif reduction == "sum":
            row_scale = grad_out.to(tp.float32).reshape(()) * valid_mask.to(tp.float32)
        else:
            denom = valid_count.clamp(min=1.0)
            row_scale = (grad_out.to(tp.float32).reshape(()) / denom) * valid_mask.to(tp.float32)

        grad_hidden = tp.zeros(hidden.shape, dtype=tp.float32, device=hidden.device)
        grad_weight = (
            tp.zeros(linear_weight.shape, dtype=linear_weight.dtype, device=linear_weight.device)
            if linear_weight.requires_grad
            else None
        )
        grad_bias = (
            tp.zeros(linear_bias.shape, dtype=linear_bias.dtype, device=linear_bias.device)
            if (linear_bias is not None and linear_bias.requires_grad)
            else None
        )

        smooth_term = label_smoothing / float(vocab_size) if label_smoothing > 0.0 else 0.0
        target_coeff = 1.0 - label_smoothing

        for v0 in range(0, vocab_size, vocab_chunk):
            v1 = min(vocab_size, v0 + vocab_chunk)
            w_chunk = linear_weight[v0:v1]
            b_chunk = linear_bias[v0:v1] if linear_bias is not None else None
            logits_c = F.linear(hidden, w_chunk, b_chunk).to(tp.float32)
            probs_c = tp.exp(logits_c - lse.unsqueeze(-1))
            if smooth_term > 0.0:
                probs_c = probs_c - smooth_term

            in_chunk = valid_mask & (tgt >= v0) & (tgt < v1)
            if in_chunk.any():
                local_tgt = (tgt - v0).clamp(0, v1 - v0 - 1)
                one_hot = F.one_hot(local_tgt, v1 - v0).to(tp.float32)
                probs_c = probs_c - (one_hot * (in_chunk.to(tp.float32).unsqueeze(-1) * target_coeff))

            dlogits_c = probs_c * row_scale.unsqueeze(-1)
            dlogits_cast = dlogits_c.to(hidden.dtype)
            if hidden.requires_grad:
                grad_hidden = grad_hidden + tp.matmul(dlogits_cast, w_chunk).to(tp.float32)
            if grad_weight is not None:
                grad_weight[v0:v1] = tp.matmul(dlogits_cast.t(), hidden).to(linear_weight.dtype)
            if grad_bias is not None:
                grad_bias[v0:v1] = dlogits_c.sum(dim=0).to(linear_bias.dtype)

        return (
            grad_hidden.to(hidden.dtype) if hidden.requires_grad else None,
            grad_weight,
            grad_bias,
            None,
            None,
            None,
            None,
            None,
        )


def _chunked_linear_cross_entropy(
    hidden: Tensor,
    linear_weight: Tensor,
    target: Tensor,
    *,
    linear_bias: Tensor | None = None,
    reduction: str = "mean",
    ignore_index: int = -100,
    label_smoothing: float = 0.0,
    vocab_chunk: int = 16384,
) -> Tensor:
    """Memory-bounded chunked linear cross-entropy for huge vocabularies."""
    orig_shape = target.shape
    flat_hidden = hidden.reshape(-1, int(hidden.shape[-1]))
    flat_target = target.reshape(-1)
    out = _ChunkedLinearCrossEntropyFn.apply(
        flat_hidden,
        linear_weight,
        linear_bias,
        flat_target,
        reduction,
        int(ignore_index),
        float(label_smoothing),
        max(1, int(vocab_chunk)),
    )
    if reduction == "none":
        return out.reshape(orig_shape)
    return out


def _default_fused_ce(
    input_or_logits: Tensor,
    target: Tensor,
    *,
    linear_weight: Tensor | None = None,
    linear_bias: Tensor | None = None,
    weight: Tensor | None = None,
    reduction: str = "mean",
    ignore_index: int = -100,
    label_smoothing: float = 0.0,
    vocab_chunk: int | None = None,
) -> Tensor:
    if linear_weight is not None:
        if vocab_chunk is not None and weight is None:
            return _chunked_linear_cross_entropy(
                input_or_logits,
                linear_weight,
                target,
                linear_bias=linear_bias,
                reduction=reduction,
                ignore_index=ignore_index,
                label_smoothing=label_smoothing,
                vocab_chunk=vocab_chunk,
            )
        if input_or_logits.device.type != "cpu":
            try:
                return F.linear_cross_entropy(
                    input_or_logits,
                    linear_weight,
                    target,
                    linear_bias=linear_bias,
                    weight=weight,
                    reduction=reduction,
                    ignore_index=ignore_index,
                    label_smoothing=label_smoothing,
                )
            except Exception:
                pass
        if weight is None and int(linear_weight.shape[0]) >= 32768:
            return _chunked_linear_cross_entropy(
                input_or_logits,
                linear_weight,
                target,
                linear_bias=linear_bias,
                reduction=reduction,
                ignore_index=ignore_index,
                label_smoothing=label_smoothing,
                vocab_chunk=16384,
            )
        logits = F.linear(input_or_logits, linear_weight, linear_bias)
        return F.cross_entropy(
            logits,
            target,
            weight=weight,
            ignore_index=ignore_index,
            reduction=reduction,
            label_smoothing=label_smoothing,
        )
    return F.cross_entropy(
        input_or_logits,
        target,
        weight=weight,
        ignore_index=ignore_index,
        reduction=reduction,
        label_smoothing=label_smoothing,
    )


def _default_fused_adamw(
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
    if not params:
        return
    max_list = max_exp_avg_sqs if max_exp_avg_sqs is not None else []
    if params[0].device.type == "cuda":
        # Device-resident state_steps are incremented by the caller before
        # invoking _fused_adamw_; host-resident steps are incremented inside
        # the CUDA host-step kernel itself.
        host_cuda_steps = bool(state_steps) and state_steps[0].device.type == "cpu"
        incremented = False
        try:
            if not host_cuda_steps:
                tp._foreach_add_(state_steps, 1)
                incremented = True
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
            if incremented and found_inf is not None:
                tp._foreach_sub_(state_steps, [found_inf] * len(state_steps))
            return
        except Exception:
            if incremented:
                tp._foreach_sub_(state_steps, 1)

    if found_inf is not None and bool(found_inf.item() != 0):
        return
    inv_scale = (1.0 / float(grad_scale.item())) if grad_scale is not None else 1.0
    with tp.no_grad():
        for idx, (param, grad, m, v, step_t) in enumerate(
            zip(params, grads, exp_avgs, exp_avg_sqs, state_steps)
        ):
            step_t.add_(1)
            step = float(step_t.item())
            g = -grad if maximize else grad
            if inv_scale != 1.0:
                g = g * inv_scale
            if weight_decay != 0.0:
                param.mul_(1.0 - lr * weight_decay)
            m.mul_(beta1).add_(g, alpha=1.0 - beta1)
            v.mul_(beta2).addcmul_(g, g, value=1.0 - beta2)
            bias_c1 = 1.0 - beta1**step
            bias_c2 = 1.0 - beta2**step
            if amsgrad and idx < len(max_list):
                tp.maximum(max_list[idx], v, out=max_list[idx])
                denom = (max_list[idx].sqrt() / math.sqrt(bias_c2)).add_(eps)
            else:
                denom = (v.sqrt() / math.sqrt(bias_c2)).add_(eps)
            step_size = lr / bias_c1
            param.addcdiv_(m, denom, value=-step_size)


def _default_deform_conv2d(
    input: Tensor,
    offset: Tensor,
    weight: Tensor,
    bias: Tensor | None = None,
    stride: tuple[int, int] | int = (1, 1),
    padding: tuple[int, int] | int = (0, 0),
    dilation: tuple[int, int] | int = (1, 1),
    mask: Tensor | None = None,
) -> Tensor:
    from tensorplay.vision.ops import deform_conv2d as _vision_deform_conv2d

    return _vision_deform_conv2d(
        input,
        offset,
        weight,
        bias=bias,
        stride=stride,
        padding=padding,
        dilation=dilation,
        mask=mask,
    )


def is_pinned_host_supported(backend: Any = None) -> bool:
    """Return ``True`` when native page-locked host allocation is available."""
    resolved = detect_backend(backend)
    if resolved == "cpu":
        return False
    try:
        probe = tp.empty((1,), dtype=tp.uint8, device="cpu", pin_memory=True)
        return bool(probe.is_pinned())
    except Exception:
        return False


def _default_pinned_host_alloc(
    shape_or_numel: int | tuple[int, ...] | list[int],
    dtype: Any = None,
    *,
    require_pinned: bool = False,
) -> Tensor:
    """Allocate a CPU tensor backed by page-locked host memory when available.

    Uses TensorPlay's native host allocator without any third-party dependency.
    """
    shape = (int(shape_or_numel),) if isinstance(shape_or_numel, int) else tuple(int(s) for s in shape_or_numel)
    dt = dtype if dtype is not None else tp.uint8
    try:
        buf = tp.empty(shape, dtype=dt, device="cpu", pin_memory=True)
        if require_pinned and not bool(buf.is_pinned()):
            raise RuntimeError("Pinned host allocation requested but returned pageable memory")
        return buf
    except RuntimeError:
        if require_pinned:
            raise
        return tp.empty(shape, dtype=dt, device="cpu")


def quantize_nf4(
    weight: Tensor,
    *,
    block_size: int = 64,
    scaler_block_size: int = 16,
    double_quant: bool = True,
) -> dict[str, Any]:
    """Quantize a 2-D weight tensor into packed NF4 state."""
    if weight.dim() != 2:
        raise ValueError("NF4 quantization expects a 2-D weight")
    rows, columns = int(weight.shape[0]), int(weight.shape[1])
    if block_size <= 0 or block_size % 2 != 0:
        raise ValueError("block_size must be a positive even integer")
    if columns % block_size != 0:
        raise ValueError(f"in_features {columns} is not divisible by block_size {block_size}")
    n_blocks = columns // block_size
    w = weight.detach().to(tp.float32)
    blocks = w.reshape(rows, n_blocks, block_size)
    absmax = blocks.abs().amax(dim=2)
    device = w.device

    if double_quant:
        sb = min(scaler_block_size, n_blocks)
        if n_blocks % sb != 0:
            raise ValueError(
                f"scale blocks {n_blocks} is not divisible by scaler_block_size {sb}"
            )
        scaler_mean = absmax.mean()
        centered = absmax - scaler_mean
        n_scaler_blocks = n_blocks // sb
        scaler_blocks = centered.reshape(rows, n_scaler_blocks, sb)
        scaler_absmax = scaler_blocks.abs().amax(dim=2).clamp(min=1.0e-8)
        quantization_factor = 256.0 / (2.0 * scaler_absmax)
        quantized_scalers = (
            (scaler_blocks * quantization_factor.unsqueeze(-1))
            .round()
            .clamp(-128, 127)
            .to(tp.int8)
            .reshape(rows, n_blocks)
        )
        scaler_block_size = sb
    else:
        scaler_mean = tp.zeros((), dtype=tp.float32, device=device)
        quantization_factor = tp.ones((rows, n_blocks), dtype=tp.float32, device=device)
        quantized_scalers = absmax.to(tp.int8)

    codebook = tp.tensor(NF4_CODEBOOK, dtype=tp.float32, device=device)
    scaled = blocks / absmax.unsqueeze(-1).clamp(min=1.0e-12)
    distances = (scaled.unsqueeze(-1) - codebook.reshape(1, 1, 1, 16)).abs()
    codes = distances.argmin(dim=-1).to(tp.uint8)
    packed = ((codes[:, :, 0::2] << 4) | codes[:, :, 1::2]).reshape(rows, columns // 2)
    return {
        "packed": packed.contiguous(),
        "quantized_scalers": quantized_scalers.contiguous(),
        "quantization_factor": quantization_factor.contiguous(),
        "scaler_mean": scaler_mean,
        "in_features": columns,
        "out_features": rows,
        "block_size": block_size,
        "scaler_block_size": scaler_block_size,
        "double_quant": double_quant,
    }


def _default_dequantize_nf4(
    state: dict[str, Any],
    *,
    dtype: Any | None = None,
    codebook: Tensor | None = None,
) -> Tensor:
    """Reconstruct a dense 2-D weight from a packed NF4 state dictionary."""
    rows = int(state["out_features"])
    columns = int(state["in_features"])
    block = int(state["block_size"])
    n_blocks = columns // block
    work_dtype = tp.float32
    device = state["packed"].device

    if state.get("double_quant", True):
        sb = int(state["scaler_block_size"])
        n_scaler_blocks = n_blocks // sb
        scales = state["quantized_scalers"].to(work_dtype).reshape(rows, n_scaler_blocks, sb)
        scales = scales / state["quantization_factor"].unsqueeze(-1)
        absmax = (scales.reshape(rows, n_blocks) + state["scaler_mean"]).clamp(min=1.0e-8)
    else:
        absmax = state["quantized_scalers"].to(work_dtype).clamp(min=1.0e-8)

    packed = state["packed"].reshape(rows, n_blocks, block // 2)
    codes = tp.stack(((packed >> 4), (packed & 15)), dim=-1).reshape(rows, n_blocks, block).long()
    if codebook is not None:
        cb = codebook
    else:
        cb_key = (str(device), work_dtype)
        cb = _NF4_CODEBOOK_CACHE.get(cb_key)
        if cb is None:
            cb = tp.tensor(NF4_CODEBOOK, dtype=work_dtype, device=device)
            _NF4_CODEBOOK_CACHE[cb_key] = cb
    values = F.embedding(codes, cb.unsqueeze(-1)).squeeze(-1)
    dense = (values * absmax.unsqueeze(-1)).reshape(rows, columns)
    return dense if dtype is None or dense.dtype == dtype else dense.to(dtype)


def _default_gated_delta_rule(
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


def _default_grouped_sparse_attention(
    query: Tensor,
    key_cache: Tensor,
    value_cache: Tensor,
    selected_pages: Tensor,
    page_mask: Tensor | None = None,
    *,
    scale: float | None = None,
    group_size: int = 8,
) -> Tensor:
    """Grouped Sparse Flash Attention (Grouped SFA) portable Layer 0 kernel.

    Deduplicates selected KV physical page IDs across each group of adjacent
    queries so shared/prefix KV pages are gathered from HBM once per group
    rather than once per query, turning redundant per-query gathers into a
    single coalesced gather + shared-KV batched GEMM.
    """
    squeeze_q = False
    if query.dim() == 4:
        if int(query.shape[1]) != 1:
            raise ValueError(
                f"grouped_sparse_attention expects 3-D [B, H, D] or 4-D [B, 1, H, D], got {tuple(query.shape)}"
            )
        q3 = query.squeeze(1)
        squeeze_q = True
    elif query.dim() == 3:
        q3 = query
    else:
        raise ValueError(f"grouped_sparse_attention expects 3-D or 4-D query, got {query.dim()}-D")

    batch, num_heads, head_dim = (int(d) for d in q3.shape)
    if batch == 0 or int(selected_pages.shape[1]) == 0:
        out = tp.zeros_like(q3)
        return out.unsqueeze(1) if squeeze_q else out

    num_pages_total, page_size, num_kv_heads, kv_dim = (int(d) for d in key_cache.shape)
    if kv_dim != head_dim:
        raise ValueError(f"head_dim mismatch: query={head_dim}, key_cache={kv_dim}")
    if num_heads % num_kv_heads != 0:
        raise ValueError(f"num_heads ({num_heads}) must be divisible by num_kv_heads ({num_kv_heads})")
    repeat_factor = num_heads // num_kv_heads
    attn_scale = float(scale) if scale is not None else (float(head_dim) ** -0.5)
    grp = max(1, int(group_size))

    sel_long = selected_pages.to(tp.int64)
    if page_mask is None:
        pm_bool = (sel_long >= 0).unsqueeze(-1).expand(batch, int(sel_long.shape[1]), page_size)
    elif page_mask.dim() == 2:
        pm_bool = page_mask.to(tp.bool).unsqueeze(-1).expand(batch, int(sel_long.shape[1]), page_size)
    elif page_mask.dim() == 3:
        pm_bool = page_mask.to(tp.bool)
    else:
        raise ValueError(f"page_mask must be 2-D or 3-D, got {page_mask.dim()}-D")

    out = tp.empty_like(q3)
    k_cache_typed = key_cache if key_cache.dtype == q3.dtype else key_cache.to(q3.dtype)
    v_cache_typed = value_cache if value_cache.dtype == q3.dtype else value_cache.to(q3.dtype)

    for g0 in range(0, batch, grp):
        g1 = min(batch, g0 + grp)
        sel_g = sel_long[g0:g1]         # [G_b, K]
        pm_g = pm_bool[g0:g1]           # [G_b, K, P]
        valid_page_g = pm_g.any(dim=-1) & (sel_g >= 0) & (sel_g < num_pages_total)
        valid_ids = sel_g[valid_page_g]
        if int(valid_ids.numel()) == 0:
            out[g0:g1].zero_()
            continue

        # Deduplicate physical page IDs across the entire query group.
        unique_pages = tp.unique(valid_ids, sorted=True)
        u_count = int(unique_pages.shape[0])

        # Coalesced single gather for the whole group: [U, P, Hkv, D].
        k_slab = k_cache_typed.index_select(0, unique_pages)
        v_slab = v_cache_typed.index_select(0, unique_pages)
        if repeat_factor > 1:
            k_slab = k_slab.repeat_interleave(repeat_factor, dim=2)
            v_slab = v_slab.repeat_interleave(repeat_factor, dim=2)
        # Reshape to [H, U*P, D] for shared-KV batched GEMM (zero expansion over G_b).
        k_h = k_slab.reshape(u_count * page_size, num_heads, head_dim).permute(1, 2, 0).contiguous()
        v_h = v_slab.reshape(u_count * page_size, num_heads, head_dim).permute(1, 0, 2).contiguous()

        # Project per-query page masks onto deduplicated [G_b, U, P] -> [G_b, U*P].
        # Also deduplicates repeated page IDs within a single query row.
        safe_sel = tp.where(valid_page_g, sel_g, tp.full_like(sel_g, -1))
        page_match = safe_sel.unsqueeze(2) == unique_pages.reshape(1, 1, u_count)  # [G_b, K, U]
        tok_mask = (page_match.unsqueeze(-1) & pm_g.unsqueeze(2)).any(dim=1)      # [G_b, U, P]
        flat_mask = tok_mask.reshape(g1 - g0, u_count * page_size)                # [G_b, U*P]

        # Shared-KV GEMM: [H, G_b, D] @ [H, D, U*P] -> [H, G_b, U*P]
        q_h = q3[g0:g1].permute(1, 0, 2).contiguous()
        scores = tp.bmm(q_h, k_h).to(tp.float32) * attn_scale
        scores = scores.masked_fill(~flat_mask.unsqueeze(0), float("-inf"))
        probs = F.softmax(scores, dim=-1)
        has_any = flat_mask.any(dim=-1)
        if not bool(has_any.all().item()):
            probs = tp.where(has_any.reshape(1, g1 - g0, 1), probs, tp.zeros_like(probs))
        attn_h = tp.bmm(probs.to(v_h.dtype), v_h)  # [H, G_b, D]
        out[g0:g1] = attn_h.permute(1, 0, 2)

    return out.unsqueeze(1) if squeeze_q else out


def _sinkhorn_knopp(h_res: Tensor, iters: int, eps: float = 1e-6) -> Tensor:
    """Project an arbitrary square matrix onto the Birkhoff doubly-stochastic polytope."""
    shifted = h_res.to(tp.float32)
    shifted = shifted - shifted.amax(dim=-1, keepdim=True)
    mat = tp.exp(shifted).clamp(min=eps)
    for _ in range(iters):
        mat = mat / mat.sum(dim=-1, keepdim=True).clamp(min=eps)
        mat = mat / mat.sum(dim=-2, keepdim=True).clamp(min=eps)
    return mat


def _default_mhc_residual(
    streams: Tensor,
    branch_out: Tensor,
    h_res: Tensor,
    h_post: Tensor,
    *,
    sinkhorn_iters: int = 0,
    eps: float = 1e-6,
) -> Tensor:
    """Manifold-Constrained Hyper-Connection (mHC) multi-branch residual update.

    Computes ``streams_next = H_res @ streams + h_post[:, None] * branch_out``
    in FP32 accumulation (optionally projecting ``H_res`` onto the doubly
    stochastic manifold via Sinkhorn-Knopp) and casts back to ``streams.dtype``.
    """
    if streams.dim() < 2:
        raise ValueError(f"mhc_residual expects streams [..., N, D], got {tuple(streams.shape)}")
    orig_dtype = streams.dtype
    s_fp32 = streams.to(tp.float32)
    b_fp32 = branch_out.to(tp.float32)
    h_r = _sinkhorn_knopp(h_res, sinkhorn_iters, eps=eps) if sinkhorn_iters > 0 else h_res.to(tp.float32)
    h_p = h_post.to(tp.float32)

    mixed = tp.matmul(h_r, s_fp32)
    added = h_p.unsqueeze(-1) * b_fp32.unsqueeze(-2)
    out = mixed + added
    return out if out.dtype == orig_dtype else out.to(orig_dtype)


def _default_rope_and_cache_write(
    query: Tensor,
    key: Tensor,
    value: Tensor,
    positions: Tensor,
    slot_mapping: Tensor,
    cos_cache: Tensor,
    sin_cache: Tensor,
    key_cache: Tensor,
    value_cache: Tensor,
    active: Tensor | None = None,
) -> Tensor:
    """Portable Layer 0 fallback for NeoX RoPE + paged KV cache write."""
    half = int(query.shape[-1]) // 2
    pos_idx = positions if positions.dtype == tp.int64 else positions.long()
    cos = cos_cache.index_select(0, pos_idx).to(query.dtype).unsqueeze(1)
    sin = sin_cache.index_select(0, pos_idx).to(query.dtype).unsqueeze(1)
    q1, q2 = query[..., :half], query[..., half:]
    k1, k2 = key[..., :half], key[..., half:]
    q_rot = tp.cat((q1 * cos - q2 * sin, q2 * cos + q1 * sin), dim=-1)
    k_rot = tp.cat((k1 * cos - k2 * sin, k2 * cos + k1 * sin), dim=-1)
    slots = slot_mapping if slot_mapping.dtype == tp.int64 else slot_mapping.long()
    flat_k = key_cache.view(-1, key_cache.shape[-2], key_cache.shape[-1])
    flat_v = value_cache.view(-1, value_cache.shape[-2], value_cache.shape[-1])
    if active is None:
        flat_k.index_copy_(0, slots, k_rot.to(flat_k.dtype))
        flat_v.index_copy_(0, slots, value.to(flat_v.dtype))
        return q_rot
    mask = active[:, None, None]
    old_k = flat_k.index_select(0, slots)
    old_v = flat_v.index_select(0, slots)
    flat_k.index_copy_(0, slots, tp.where(mask, k_rot.to(flat_k.dtype), old_k))
    flat_v.index_copy_(0, slots, tp.where(mask, value.to(flat_v.dtype), old_v))
    return tp.where(mask, q_rot, tp.zeros_like(q_rot))


def _default_pack_linear_weight(weight: Tensor) -> Any:
    return weight


def _default_packed_linear(
    input: Tensor,
    packed_weight: Any,
    bias: Tensor | None = None,
) -> Tensor:
    return F.linear(input, packed_weight, bias)


def _default_offset_rms_norm(
    x: Tensor,
    weight: Tensor,
    eps: float = 1e-6,
) -> Tensor:
    return tp.rms_norm(x, (int(x.shape[-1]),), weight=weight + 1.0, eps=eps)


def _default_clipped_swiglu(
    x: Tensor,
    *,
    alpha: float = 1.702,
    limit: float = 7.0,
    bias: float = 1.0,
    interleaved: bool = False,
) -> Tensor:
    if interleaved:
        gate = x[..., 0::2]
        up = x[..., 1::2]
    else:
        gate, up = x.chunk(2, dim=-1)
    if limit > 0.0:
        gate = tp.clamp(gate, max=limit)
        up = tp.clamp(up, min=-limit, max=limit)
    return (gate * tp.sigmoid(gate * alpha)) * (up + bias)


def _default_moe_gating_topk_softmax(
    router_logits: Tensor,
    top_k: int,
    *,
    renorm: bool = True,
) -> tuple[Tensor, Tensor]:
    probs = tp.softmax(router_logits.float(), dim=-1)
    topk_w, topk_ids = tp.topk(probs, int(top_k), dim=-1)
    if renorm:
        topk_w = topk_w / (topk_w.sum(dim=-1, keepdim=True) + 1e-20)
    return topk_w.to(router_logits.dtype), topk_ids.to(tp.int32)


def _default_moe_init_routing(
    hidden: Tensor,
    topk_ids: Tensor,
    num_experts: int,
) -> tuple[Tensor, Tensor, Tensor]:
    token_count = int(hidden.shape[0])
    top_k = int(topk_ids.shape[1])
    route_count = token_count * top_k
    device = hidden.device
    flat_ids = topk_ids.reshape(route_count)
    sorted_ids, perm = tp.sort(flat_ids, dim=0)
    token_idx = perm if top_k == 1 else (perm // top_k)
    counts = tp.zeros((int(num_experts),), dtype=tp.int32, device=device)
    ones = tp.ones((route_count,), dtype=tp.int32, device=device)
    counts.index_add_(0, sorted_ids.long(), ones)
    group_list = counts.cumsum(0).to(tp.int32)
    expanded_x = hidden.index_select(0, token_idx)
    # expanded_row_idx maps each original route position -> sorted row index (inverse perm)
    inv_perm = tp.empty((route_count,), dtype=tp.int32, device=device)
    inv_perm.index_copy_(0, perm, tp.arange(route_count, dtype=tp.int32, device=device))
    return expanded_x, inv_perm, group_list


def _default_moe_finalize_routing(
    expanded_x: Tensor,
    expanded_row_idx: Tensor,
    topk_weights: Tensor,
    topk_ids: Tensor,
    *,
    skip1: Tensor | None = None,
) -> Tensor:
    token_count, top_k = int(topk_weights.shape[0]), int(topk_weights.shape[1])
    hidden_size = int(expanded_x.shape[-1])
    unpermuted = expanded_x.index_select(0, expanded_row_idx.long()).view(
        token_count, top_k, hidden_size
    )
    out = (unpermuted * topk_weights.unsqueeze(-1).to(unpermuted.dtype)).sum(dim=1)
    if skip1 is not None:
        out = out + skip1
    return out


def _default_matmul_all_reduce(
    x: Tensor,
    weight: Tensor,
    *,
    bias: Tensor | None = None,
    group_name: str = "",
    reduce_fn: Callable[[Tensor], Any] | None = None,
) -> Tensor:
    out = F.linear(x, weight)
    if callable(reduce_fn):
        reduce_fn(out)
    return out if bias is None else out + bias


def _default_fused_qkv_norm_rope_cache_write(
    qkv: Tensor,
    q_norm_weight: Tensor,
    k_norm_weight: Tensor,
    eps: float,
    positions: Tensor,
    slot_mapping: Tensor,
    cos_cache: Tensor,
    sin_cache: Tensor,
    key_cache: Tensor,
    value_cache: Tensor,
    active: Tensor | None = None,
    *,
    num_query_heads: int,
    num_kv_heads: int,
) -> Tensor:
    head_dim = int(q_norm_weight.numel())
    qw = num_query_heads * head_dim
    kvw = num_kv_heads * head_dim
    q, k, v = qkv.split((qw, kvw, kvw), dim=-1)
    q = tp.rms_norm(q.view(-1, num_query_heads, head_dim), (head_dim,), weight=q_norm_weight, eps=eps)
    k = tp.rms_norm(k.view(-1, num_kv_heads, head_dim), (head_dim,), weight=k_norm_weight, eps=eps)
    return rope_and_cache_write(
        q,
        k,
        v.view(-1, num_kv_heads, head_dim),
        positions,
        slot_mapping,
        cos_cache,
        sin_cache,
        key_cache,
        value_cache,
        active,
    )


def _default_kv_rms_norm_rope_cache(
    kv: Tensor,
    gamma: Tensor,
    cos: Tensor,
    sin: Tensor,
    slot_mapping: Tensor,
    k_rope_cache: Tensor,
    ckv_cache: Tensor,
    eps: float = 1e-6,
) -> tuple[Tensor, Tensor]:
    kv_lora = int(gamma.numel())
    rope_dim = int(kv.shape[-1]) - kv_lora
    c_kv, k_pe = kv.split((kv_lora, rope_dim), dim=-1)
    c_kv_norm = tp.rms_norm(c_kv, (kv_lora,), weight=gamma, eps=eps)
    half = rope_dim // 2
    k1, k2 = k_pe[..., :half], k_pe[..., half:]
    c = cos[..., :half].to(k_pe.dtype)
    s = sin[..., :half].to(k_pe.dtype)
    k_rot = tp.cat((k1 * c - k2 * s, k2 * c + k1 * s), dim=-1)
    slots = slot_mapping.reshape(-1).long()
    k_rope_cache.view(-1, rope_dim).index_copy_(0, slots, k_rot.reshape(-1, rope_dim))
    ckv_cache.view(-1, kv_lora).index_copy_(0, slots, c_kv_norm.reshape(-1, kv_lora))
    return k_rot, c_kv_norm


def _default_fused_add_rms_norm_dynamic_quant(
    x: Tensor,
    residual: Tensor,
    weight: Tensor,
    eps: float = 1e-6,
    *,
    smooth_scale: Tensor | None = None,
) -> tuple[Tensor, Tensor, Tensor]:
    updated = x + residual
    normed = tp.rms_norm(updated, (int(updated.shape[-1]),), weight=weight, eps=eps)
    if smooth_scale is not None:
        normed = normed * smooth_scale
    amax = normed.float().abs().amax(dim=-1, keepdim=True).clamp(min=1e-12)
    scale = (amax / 127.0).squeeze(-1)
    quant = tp.round(normed.float() / (amax / 127.0)).clamp(-127.0, 127.0).to(tp.int8)
    return quant, scale, updated


# Register Layer 0 portable defaults.
for _op_name, _impl in (
    ("paged_attention", _default_paged_attention),
    ("varlen_flash_attn", _default_varlen_flash_attn),
    ("rms_norm", _default_rms_norm),
    ("fused_add_rms_norm", _default_fused_add_rms_norm),
    ("fused_rope", _default_fused_rope),
    ("swiglu", _default_swiglu),
    ("grouped_mm", _default_grouped_mm),
    ("w4a16_mm", _default_w4a16_mm),
    ("fp8_mm", _default_fp8_mm),
    ("fused_ce", _default_fused_ce),
    ("fused_adamw", _default_fused_adamw),
    ("deform_conv2d", _default_deform_conv2d),
    ("pinned_host_alloc", _default_pinned_host_alloc),
    ("dequantize_nf4", _default_dequantize_nf4),
    ("gated_delta_rule", _default_gated_delta_rule),
    ("grouped_sparse_attention", _default_grouped_sparse_attention),
    ("mhc_residual", _default_mhc_residual),
    ("rope_and_cache_write", _default_rope_and_cache_write),
    ("pack_linear_weight", _default_pack_linear_weight),
    ("packed_linear", _default_packed_linear),
    ("offset_rms_norm", _default_offset_rms_norm),
    ("clipped_swiglu", _default_clipped_swiglu),
    ("moe_gating_topk_softmax", _default_moe_gating_topk_softmax),
    ("moe_init_routing", _default_moe_init_routing),
    ("moe_finalize_routing", _default_moe_finalize_routing),
    ("matmul_all_reduce", _default_matmul_all_reduce),
    ("fused_qkv_norm_rope_cache_write", _default_fused_qkv_norm_rope_cache_write),
    ("kv_rms_norm_rope_cache", _default_kv_rms_norm_rope_cache),
    ("fused_add_rms_norm_dynamic_quant", _default_fused_add_rms_norm_dynamic_quant),
):
    register_mega_op(_op_name, "default", _impl, priority=-100)


_CPU_W4A16_PACK_CACHE: dict[tuple[Any, ...], tuple[Tensor, Tensor]] = {}
_CPU_W4A16_PACK_CACHE_LOCK = threading.Lock()


def _cpu_w4a16_mm(
    x: Tensor,
    qweight: Tensor,
    scales: Tensor,
    zeros: Tensor | None = None,
    *,
    group_size: int = 128,
    bias: Tensor | None = None,
    out_dtype: Any = None,
) -> Tensor:
    """Native Layer 0 CPU W4A16 matmul backed by p10 ``_weight_int4pack_mm_for_cpu``."""
    compute_dtype = out_dtype if out_dtype is not None else x.dtype
    n_out = int(qweight.shape[0])
    if (
        group_size not in (32, 64, 128, 256)
        or n_out % 16 != 0
        or compute_dtype not in (tp.float32, tp.bfloat16, tp.float16)
        or qweight.dtype not in (tp.uint8, tp.int32)
    ):
        return _default_w4a16_mm(
            x,
            qweight,
            scales,
            zeros,
            group_size=group_size,
            bias=bias,
            out_dtype=out_dtype,
        )

    k_in = int(qweight.shape[1]) * (2 if qweight.dtype == tp.uint8 else 8)
    if k_in % group_size != 0:
        return _default_w4a16_mm(
            x,
            qweight,
            scales,
            zeros,
            group_size=group_size,
            bias=bias,
            out_dtype=out_dtype,
        )

    key = (
        int(qweight.data_ptr()),
        int(scales.data_ptr()),
        int(zeros.data_ptr()) if zeros is not None else 0,
        qweight.shape,
        qweight.dtype,
        compute_dtype,
        group_size,
    )
    with _CPU_W4A16_PACK_CACHE_LOCK:
        cached = _CPU_W4A16_PACK_CACHE.get(key)
    if cached is None:
        if qweight.dtype == tp.uint8:
            lo = (qweight & 0x0F).to(tp.int32)
            hi = ((qweight >> 4) & 0x0F).to(tp.int32)
            codes = tp.stack((lo, hi), dim=-1).reshape(n_out, k_in).contiguous()
        else:
            nibbles = [((qweight >> (4 * i)) & 0x0F).to(tp.int32) for i in range(8)]
            codes = tp.stack(nibbles, dim=-1).reshape(n_out, k_in).contiguous()
        packed = tp._C._convert_weight_to_int4pack_for_cpu(codes, 2)
        s_t = scales.to(compute_dtype).t().contiguous()
        if zeros is None:
            z_off = tp.zeros_like(s_t)
        else:
            z_off = ((8.0 - zeros.to(tp.float32)) * scales.to(tp.float32)).to(compute_dtype).t().contiguous()
        scale_zero = tp.stack((s_t, z_off), dim=-1).contiguous()
        with _CPU_W4A16_PACK_CACHE_LOCK:
            if len(_CPU_W4A16_PACK_CACHE) >= 256:
                _CPU_W4A16_PACK_CACHE.clear()
            _CPU_W4A16_PACK_CACHE[key] = (packed, scale_zero)
    else:
        packed, scale_zero = cached

    orig_shape = x.shape
    x_2d = x.reshape(-1, k_in).to(compute_dtype).contiguous()
    out = tp._C._weight_int4pack_mm_for_cpu(x_2d, packed, group_size, scale_zero)
    if bias is not None:
        out = out + bias.to(compute_dtype)
    return out.reshape(*orig_shape[:-1], n_out)


register_mega_op("w4a16_mm", "cpu", _cpu_w4a16_mm, priority=10)


_CPU_MEGA_FLOAT_DTYPES = (tp.float32, tp.bfloat16, tp.float16)


def _cpu_swiglu(x_or_gate: Tensor, up: Tensor | None = None) -> Tensor:
    if up is None and x_or_gate.dtype in _CPU_MEGA_FLOAT_DTYPES and int(x_or_gate.shape[-1]) % 2 == 0:
        return tp._C._cpu_swiglu(x_or_gate)
    return _default_swiglu(x_or_gate, up)


def _cpu_rope_and_cache_write(
    query: Tensor,
    key: Tensor,
    value: Tensor,
    positions: Tensor,
    slot_mapping: Tensor,
    cos_cache: Tensor,
    sin_cache: Tensor,
    key_cache: Tensor,
    value_cache: Tensor,
    active: Tensor | None = None,
) -> Tensor:
    if (
        query.dim() == 3
        and key.dim() == 3
        and value.dim() == 3
        and query.dtype in _CPU_MEGA_FLOAT_DTYPES
        and key_cache.dtype in _CPU_MEGA_FLOAT_DTYPES
        and value_cache.dtype in _CPU_MEGA_FLOAT_DTYPES
        and cos_cache.dtype in _CPU_MEGA_FLOAT_DTYPES
        and int(query.shape[-1]) % 2 == 0
    ):
        return tp._C._cpu_rope_and_cache_write(
            query,
            key,
            value,
            positions,
            slot_mapping,
            cos_cache,
            sin_cache,
            key_cache,
            value_cache,
            active,
        )
    return _default_rope_and_cache_write(
        query,
        key,
        value,
        positions,
        slot_mapping,
        cos_cache,
        sin_cache,
        key_cache,
        value_cache,
        active,
    )


def _cpu_paged_attention(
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
    seqused_k_host: tuple[int, ...] | None = None,
) -> Tensor:
    del seqused_k_host
    if (
        query.dim() == 3
        and softcap == 0.0
        and window_size == (-1, -1)
        and query.dtype in _CPU_MEGA_FLOAT_DTYPES
        and key_cache.dtype in _CPU_MEGA_FLOAT_DTYPES
        and value_cache.dtype in _CPU_MEGA_FLOAT_DTYPES
    ):
        attn_scale = (1.0 / math.sqrt(int(query.shape[-1]))) if scale is None else float(scale)
        return tp._C._cpu_paged_attention(
            query,
            key_cache,
            value_cache,
            block_table,
            seqused_k,
            attn_scale,
        )
    return _default_paged_attention(
        query,
        key_cache,
        value_cache,
        block_table,
        seqused_k,
        scale=scale,
        causal=causal,
        window_size=window_size,
        softcap=softcap,
    )


def _cpu_varlen_flash_attn(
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
    if (
        block_table is not None
        and seqused_k is not None
        and return_aux is None
        and window_size == (-1, -1)
        and query.dim() == 3
        and key.dim() == 4
        and value.dim() == 4
        and query.dtype in _CPU_MEGA_FLOAT_DTYPES
        and key.dtype in _CPU_MEGA_FLOAT_DTYPES
        and value.dtype in _CPU_MEGA_FLOAT_DTYPES
    ):
        attn_scale = (1.0 / math.sqrt(int(query.shape[-1]))) if scale is None else float(scale)
        return tp._C._cpu_varlen_paged_attention(
            query,
            key,
            value,
            block_table,
            cu_seqlens_q,
            seqused_k,
            attn_scale,
            bool(causal),
        )
    return _default_varlen_flash_attn(
        query,
        key,
        value,
        cu_seqlens_q,
        cu_seqlens_k,
        max_seqlen_q,
        max_seqlen_k,
        scale=scale,
        causal=causal,
        window_size=window_size,
        enable_gqa=enable_gqa,
        seqused_k=seqused_k,
        block_table=block_table,
        return_aux=return_aux,
    )


def _cpu_fused_add_rms_norm(
    x: Tensor,
    residual: Tensor,
    weight: Tensor | None = None,
    eps: float = 1e-6,
) -> tuple[Tensor, Tensor]:
    if hasattr(tp._C, "_cpu_fused_add_rms_norm"):
        return tp._C._cpu_fused_add_rms_norm(x, residual, weight, float(eps))
    return _default_fused_add_rms_norm(x, residual, weight=weight, eps=eps)


def _cuda_swiglu(x_or_gate: Tensor, up: Tensor | None = None) -> Tensor:
    if up is None:
        return tp.silu_and_mul(x_or_gate)
    return tp.fused_swiglu(x_or_gate, up)


register_mega_op("fused_add_rms_norm", "cpu", _cpu_fused_add_rms_norm, priority=10)
register_mega_op("swiglu", "cpu", _cpu_swiglu, priority=10)
register_mega_op("swiglu", "cuda", _cuda_swiglu, priority=10)
register_mega_op("rope_and_cache_write", "cpu", _cpu_rope_and_cache_write, priority=10)
register_mega_op("paged_attention", "cpu", _cpu_paged_attention, priority=10)
register_mega_op("varlen_flash_attn", "cpu", _cpu_varlen_flash_attn, priority=10)


def _auto_register_mps_mega_ops() -> None:
    try:
        from tensorplay.mps.mega_ops import register_mps_mega_ops

        register_mps_mega_ops()
    except Exception:
        pass


_auto_register_mps_mega_ops()


# ---------------------------------------------------------------------------
# Public dispatch entry points
# ---------------------------------------------------------------------------


_PAGED_ATTN_HOST_SEQ_CACHE: dict[int, bool] = {}


def _supports_seqused_k_host(fn: Callable[..., Any]) -> bool:
    fid = id(fn)
    cached = _PAGED_ATTN_HOST_SEQ_CACHE.get(fid)
    if cached is not None:
        return cached
    import inspect

    try:
        sig = inspect.signature(fn)
        ok = "seqused_k_host" in sig.parameters or any(
            p.kind == inspect.Parameter.VAR_KEYWORD for p in sig.parameters.values()
        )
    except Exception:
        ok = False
    _PAGED_ATTN_HOST_SEQ_CACHE[fid] = ok
    return ok


def paged_attention(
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
    seqused_k_host: Any = None,
    backend: Any = None,
) -> Tensor:
    fn = resolve_mega_op("paged_attention", backend=backend, tensor=query)
    if seqused_k_host is not None and _supports_seqused_k_host(fn):
        return fn(
            query,
            key_cache,
            value_cache,
            block_table,
            seqused_k,
            scale=scale,
            causal=causal,
            window_size=window_size,
            softcap=softcap,
            seqused_k_host=seqused_k_host,
        )
    return fn(
        query,
        key_cache,
        value_cache,
        block_table,
        seqused_k,
        scale=scale,
        causal=causal,
        window_size=window_size,
        softcap=softcap,
    )


def varlen_flash_attn(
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
    backend: Any = None,
) -> Any:
    fn = resolve_mega_op("varlen_flash_attn", backend=backend, tensor=query)
    return fn(
        query,
        key,
        value,
        cu_seqlens_q,
        cu_seqlens_k,
        max_seqlen_q,
        max_seqlen_k,
        scale=scale,
        causal=causal,
        window_size=window_size,
        enable_gqa=enable_gqa,
        seqused_k=seqused_k,
        block_table=block_table,
        return_aux=return_aux,
    )


def rms_norm(
    x: Tensor,
    weight: Tensor | None = None,
    eps: float = 1e-6,
    *,
    normalized_shape: tuple[int, ...] | None = None,
    backend: Any = None,
) -> Tensor:
    fn = resolve_mega_op("rms_norm", backend=backend, tensor=x)
    return fn(x, weight=weight, eps=eps, normalized_shape=normalized_shape)


def fused_add_rms_norm(
    x: Tensor,
    residual: Tensor,
    weight: Tensor | None = None,
    eps: float = 1e-6,
    *,
    backend: Any = None,
) -> tuple[Tensor, Tensor]:
    fn = resolve_mega_op("fused_add_rms_norm", backend=backend, tensor=x)
    return fn(x, residual, weight=weight, eps=eps)


def fused_rope(
    query: Tensor,
    key: Tensor,
    cos: Tensor,
    sin: Tensor,
    *,
    position_offset: int = 0,
    interleaved: bool = False,
    backend: Any = None,
) -> tuple[Tensor, Tensor]:
    fn = resolve_mega_op("fused_rope", backend=backend, tensor=query)
    return fn(
        query,
        key,
        cos,
        sin,
        position_offset=position_offset,
        interleaved=interleaved,
    )


def swiglu(
    x_or_gate: Tensor,
    up: Tensor | None = None,
    *,
    backend: Any = None,
) -> Tensor:
    fn = resolve_mega_op("swiglu", backend=backend, tensor=x_or_gate)
    return fn(x_or_gate, up)


def grouped_mm(
    input: Tensor,
    mat2: Tensor,
    offs: Tensor | None = None,
    *,
    backend: Any = None,
) -> Tensor:
    fn = resolve_mega_op("grouped_mm", backend=backend, tensor=input)
    return fn(input, mat2, offs)


def w4a16_mm(
    x: Tensor,
    qweight: Tensor,
    scales: Tensor,
    zeros: Tensor | None = None,
    *,
    group_size: int = 128,
    bias: Tensor | None = None,
    out_dtype: Any = None,
    backend: Any = None,
) -> Tensor:
    fn = resolve_mega_op("w4a16_mm", backend=backend, tensor=x)
    return fn(
        x,
        qweight,
        scales,
        zeros=zeros,
        group_size=group_size,
        bias=bias,
        out_dtype=out_dtype,
    )


def fp8_mm(
    x: Tensor,
    weight: Tensor,
    scale_a: Tensor,
    scale_b: Tensor,
    *,
    bias: Tensor | None = None,
    out_dtype: Any = None,
    use_fast_accum: bool = False,
    backend: Any = None,
) -> Tensor:
    fn = resolve_mega_op("fp8_mm", backend=backend, tensor=x)
    return fn(
        x,
        weight,
        scale_a,
        scale_b,
        bias=bias,
        out_dtype=out_dtype,
        use_fast_accum=use_fast_accum,
    )


def fused_ce(
    input_or_logits: Tensor,
    target: Tensor,
    *,
    linear_weight: Tensor | None = None,
    linear_bias: Tensor | None = None,
    weight: Tensor | None = None,
    reduction: str = "mean",
    ignore_index: int = -100,
    label_smoothing: float = 0.0,
    vocab_chunk: int | None = None,
    backend: Any = None,
) -> Tensor:
    fn = resolve_mega_op("fused_ce", backend=backend, tensor=input_or_logits)
    kwargs: dict[str, Any] = {
        "linear_weight": linear_weight,
        "linear_bias": linear_bias,
        "weight": weight,
        "reduction": reduction,
        "ignore_index": ignore_index,
        "label_smoothing": label_smoothing,
    }
    if vocab_chunk is not None:
        kwargs["vocab_chunk"] = vocab_chunk
    return fn(input_or_logits, target, **kwargs)


def fused_adamw(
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
    backend: Any = None,
) -> None:
    anchor = params[0] if params else None
    fn = resolve_mega_op("fused_adamw", backend=backend, tensor=anchor)
    fn(
        params,
        grads,
        exp_avgs,
        exp_avg_sqs,
        state_steps,
        lr=lr,
        beta1=beta1,
        beta2=beta2,
        weight_decay=weight_decay,
        eps=eps,
        amsgrad=amsgrad,
        max_exp_avg_sqs=max_exp_avg_sqs,
        maximize=maximize,
        grad_scale=grad_scale,
        found_inf=found_inf,
    )


def deform_conv2d(
    input: Tensor,
    offset: Tensor,
    weight: Tensor,
    bias: Tensor | None = None,
    stride: tuple[int, int] | int = (1, 1),
    padding: tuple[int, int] | int = (0, 0),
    dilation: tuple[int, int] | int = (1, 1),
    mask: Tensor | None = None,
    *,
    backend: Any = None,
) -> Tensor:
    fn = resolve_mega_op("deform_conv2d", backend=backend, tensor=input)
    return fn(
        input,
        offset,
        weight,
        bias=bias,
        stride=stride,
        padding=padding,
        dilation=dilation,
        mask=mask,
    )


def pinned_host_alloc(
    shape_or_numel: int | tuple[int, ...] | list[int],
    dtype: Any = None,
    *,
    require_pinned: bool = False,
    backend: Any = None,
) -> Tensor:
    fn = resolve_mega_op("pinned_host_alloc", backend=backend)
    return fn(shape_or_numel, dtype=dtype, require_pinned=require_pinned)


def dequantize_nf4(
    state: dict[str, Any],
    *,
    dtype: Any | None = None,
    codebook: Tensor | None = None,
    backend: Any = None,
) -> Tensor:
    anchor = state.get("packed") if isinstance(state, dict) else None
    fn = resolve_mega_op("dequantize_nf4", backend=backend, tensor=anchor)
    return fn(state, dtype=dtype, codebook=codebook)


def gated_delta_rule(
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
    backend: Any = None,
) -> tuple[Tensor, Tensor | None]:
    fn = resolve_mega_op("gated_delta_rule", backend=backend, tensor=query)
    return fn(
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


def grouped_sparse_attention(
    query: Tensor,
    key_cache: Tensor,
    value_cache: Tensor,
    selected_pages: Tensor,
    page_mask: Tensor | None = None,
    *,
    scale: float | None = None,
    group_size: int = 8,
    backend: Any = None,
) -> Tensor:
    """Grouped Sparse Flash Attention (Grouped SFA) Layer 0 dispatch."""
    fn = resolve_mega_op("grouped_sparse_attention", backend=backend, tensor=query)
    return fn(
        query,
        key_cache,
        value_cache,
        selected_pages,
        page_mask,
        scale=scale,
        group_size=group_size,
    )


def mhc_residual(
    streams: Tensor,
    branch_out: Tensor,
    h_res: Tensor,
    h_post: Tensor,
    *,
    sinkhorn_iters: int = 0,
    eps: float = 1e-6,
    backend: Any = None,
) -> Tensor:
    """Manifold-Constrained Hyper-Connection (mHC) multi-branch residual Layer 0 dispatch."""
    fn = resolve_mega_op("mhc_residual", backend=backend, tensor=streams)
    return fn(
        streams,
        branch_out,
        h_res,
        h_post,
        sinkhorn_iters=sinkhorn_iters,
        eps=eps,
    )


def rope_and_cache_write(
    query: Tensor,
    key: Tensor,
    value: Tensor,
    positions: Tensor,
    slot_mapping: Tensor,
    cos_cache: Tensor,
    sin_cache: Tensor,
    key_cache: Tensor,
    value_cache: Tensor,
    active: Tensor | None = None,
    *,
    backend: Any = None,
) -> Tensor:
    """Fused NeoX RoPE + paged KV cache write Layer 0 dispatch."""
    fn = resolve_mega_op("rope_and_cache_write", backend=backend, tensor=query)
    return fn(
        query,
        key,
        value,
        positions,
        slot_mapping,
        cos_cache,
        sin_cache,
        key_cache,
        value_cache,
        active,
    )


def pack_linear_weight(weight: Tensor, *, backend: Any = None) -> Any:
    """Pre-pack a 2-D linear weight [N, K] into hardware-native matrix layout."""
    fn = resolve_mega_op("pack_linear_weight", backend=backend, tensor=weight)
    return fn(weight)


def packed_linear(
    input: Tensor,
    packed_weight: Any,
    bias: Tensor | None = None,
    *,
    backend: Any = None,
) -> Tensor:
    """Execute linear projection against a weight returned by :func:`pack_linear_weight`."""
    fn = resolve_mega_op("packed_linear", backend=backend, tensor=input)
    return fn(input, packed_weight, bias)


def offset_rms_norm(
    x: Tensor,
    weight: Tensor,
    eps: float = 1e-6,
    *,
    backend: Any = None,
) -> Tensor:
    """Offset RMSNorm ``rms_norm(x) * (1 + weight)`` Layer 0 dispatch (Gemma/Qwen3.5)."""
    fn = resolve_mega_op("offset_rms_norm", backend=backend, tensor=x)
    return fn(x, weight, eps)


def clipped_swiglu(
    x: Tensor,
    *,
    alpha: float = 1.702,
    limit: float = 7.0,
    bias: float = 1.0,
    interleaved: bool = False,
    backend: Any = None,
) -> Tensor:
    """Clipped SwiGLU Layer 0 dispatch."""
    fn = resolve_mega_op("clipped_swiglu", backend=backend, tensor=x)
    return fn(x, alpha=alpha, limit=limit, bias=bias, interleaved=interleaved)


def moe_gating_topk_softmax(
    router_logits: Tensor,
    top_k: int,
    *,
    renorm: bool = True,
    backend: Any = None,
) -> tuple[Tensor, Tensor]:
    """Fused MoE Softmax + TopK + Renorm routing Layer 0 dispatch."""
    fn = resolve_mega_op("moe_gating_topk_softmax", backend=backend, tensor=router_logits)
    return fn(router_logits, top_k, renorm=renorm)


def moe_init_routing(
    hidden: Tensor,
    topk_ids: Tensor,
    num_experts: int,
    *,
    backend: Any = None,
) -> tuple[Tensor, Tensor, Tensor]:
    """Fused MoE token permutation + expert group_list Layer 0 dispatch."""
    fn = resolve_mega_op("moe_init_routing", backend=backend, tensor=hidden)
    return fn(hidden, topk_ids, num_experts)


def moe_finalize_routing(
    expanded_x: Tensor,
    expanded_row_idx: Tensor,
    topk_weights: Tensor,
    topk_ids: Tensor,
    *,
    skip1: Tensor | None = None,
    backend: Any = None,
) -> Tensor:
    """Fused MoE unpermute + weighted scatter-add + optional skip Layer 0 dispatch."""
    fn = resolve_mega_op("moe_finalize_routing", backend=backend, tensor=expanded_x)
    return fn(expanded_x, expanded_row_idx, topk_weights, topk_ids, skip1=skip1)


def matmul_all_reduce(
    x: Tensor,
    weight: Tensor,
    *,
    bias: Tensor | None = None,
    group_name: str = "",
    reduce_fn: Callable[[Tensor], Any] | None = None,
    backend: Any = None,
) -> Tensor:
    """MC2 hardware-overlapped MatMul + AllReduce Layer 0 dispatch."""
    fn = resolve_mega_op("matmul_all_reduce", backend=backend, tensor=x)
    return fn(x, weight, bias=bias, group_name=group_name, reduce_fn=reduce_fn)


def fused_qkv_norm_rope_cache_write(
    qkv: Tensor,
    q_norm_weight: Tensor,
    k_norm_weight: Tensor,
    eps: float,
    positions: Tensor,
    slot_mapping: Tensor,
    cos_cache: Tensor,
    sin_cache: Tensor,
    key_cache: Tensor,
    value_cache: Tensor,
    active: Tensor | None = None,
    *,
    num_query_heads: int,
    num_kv_heads: int,
    backend: Any = None,
) -> Tensor:
    """Fused QKV QK-RMSNorm + RoPE + paged KV cache write Layer 0 dispatch."""
    fn = resolve_mega_op("fused_qkv_norm_rope_cache_write", backend=backend, tensor=qkv)
    return fn(
        qkv,
        q_norm_weight,
        k_norm_weight,
        eps,
        positions,
        slot_mapping,
        cos_cache,
        sin_cache,
        key_cache,
        value_cache,
        active,
        num_query_heads=num_query_heads,
        num_kv_heads=num_kv_heads,
    )


def kv_rms_norm_rope_cache(
    kv: Tensor,
    gamma: Tensor,
    cos: Tensor,
    sin: Tensor,
    slot_mapping: Tensor,
    k_rope_cache: Tensor,
    ckv_cache: Tensor,
    eps: float = 1e-6,
    *,
    backend: Any = None,
) -> tuple[Tensor, Tensor]:
    """Fused MLA KV RMSNorm + RoPE + paged cache write Layer 0 dispatch."""
    fn = resolve_mega_op("kv_rms_norm_rope_cache", backend=backend, tensor=kv)
    return fn(kv, gamma, cos, sin, slot_mapping, k_rope_cache, ckv_cache, eps)


def fused_add_rms_norm_dynamic_quant(
    x: Tensor,
    residual: Tensor,
    weight: Tensor,
    eps: float = 1e-6,
    *,
    smooth_scale: Tensor | None = None,
    backend: Any = None,
) -> tuple[Tensor, Tensor, Tensor]:
    """Fused residual add + RMSNorm + per-token dynamic INT8 quant Layer 0 dispatch."""
    fn = resolve_mega_op("fused_add_rms_norm_dynamic_quant", backend=backend, tensor=x)
    return fn(x, residual, weight, eps, smooth_scale=smooth_scale)
