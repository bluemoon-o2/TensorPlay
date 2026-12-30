# mypy: allow-untyped-defs
"""Low-level gated delta rule linear attention primitives (Layer 0).

Implements the head-scalar gated delta rule and per-channel fine-grained
delta rule functional operators:

* :func:`recurrent_gated_delta_rule` walks the sequence token by token; it is
  the exact reference used for single-step decoding.
* :func:`chunk_gated_delta_rule` and :func:`chunk_gated_delta_rule_fast` split
  the sequence into fixed-size chunks and fold each chunk's updates into a
  unit lower-triangular system inverted once per chunk, dispatching directly
  to native ``p10``/``tpx`` Dispatcher operators (``_gdn_chunk_decay``,
  ``_gdn_unit_lower_tri_inv``, ``_gdn_chunk_scan``) on CUDA/DCU/MPS with exact
  portable tensor math on CPU and other devices.
* :func:`chunk_kimi_delta_rule` and :func:`recurrent_kimi_delta_rule` implement
  the per-channel decay variant.
"""

from __future__ import annotations

import struct
from typing import Optional

import tensorplay
import tensorplay.nn.functional as F
from tensorplay import Tensor

__all__ = [
    "chunk_gated_delta_rule",
    "chunk_gated_delta_rule_fast",
    "recurrent_gated_delta_rule",
    "chunk_kimi_delta_rule",
    "recurrent_kimi_delta_rule",
]


def l2norm(x: Tensor, dim: int = -1, eps: float = 1e-6) -> Tensor:
    """Unit-normalize ``x`` along ``dim``; zero vectors stay near zero."""
    return x * tensorplay.rsqrt((x * x).sum(dim=dim, keepdim=True) + eps)


def _has_native_gdn_ops() -> bool:
    c_mod = getattr(tensorplay, "_C", None)
    return (
        c_mod is not None
        and hasattr(c_mod, "_gdn_chunk_decay")
        and hasattr(c_mod, "_gdn_unit_lower_tri_inv")
        and hasattr(c_mod, "_gdn_chunk_scan")
    )


_has_cuda_gdn_ops = _has_native_gdn_ops

_MPS_GDN_DTYPES: dict[object, str] = {
    tensorplay.float32: "float",
    tensorplay.float16: "half",
    tensorplay.bfloat16: "bfloat",
}
_MPS_GDN_FLOAT_KIND: dict[object, int] = {
    tensorplay.float32: 0,
    tensorplay.float16: 1,
    tensorplay.bfloat16: 2,
}
_MPS_GDN_MASK_KIND: dict[object, int] = {
    tensorplay.bool: 1,
    tensorplay.int32: 2,
    tensorplay.int64: 3,
    tensorplay.float32: 4,
    tensorplay.float16: 5,
    tensorplay.bfloat16: 6,
}


def _invert_unit_lower_triangular_py(strict_lower: Tensor) -> Tensor:
    """Invert ``(I - tril(strict_lower, -1))`` via O(log2(C)) 2x2 Schur complement."""
    c = strict_lower.shape[-1]
    lead = strict_lower.shape[:-2]
    if c <= 1:
        return tensorplay.ones(
            (*lead, c, c), dtype=strict_lower.dtype, device=strict_lower.device
        )
    p2 = 1 << (c - 1).bit_length()
    if p2 != c:
        pad = p2 - c
        padded = F.pad(strict_lower, (0, pad, 0, pad))
        return _invert_unit_lower_triangular_py(padded)[..., :c, :c]

    inv = tensorplay.ones(
        (*lead, p2, 1, 1), dtype=strict_lower.dtype, device=strict_lower.device
    )
    b = 1
    while b < p2:
        n_pairs = p2 // (2 * b)
        inv_pairs = inv.reshape(*lead, n_pairs, 2, b, b)
        inv_11 = inv_pairs[..., 0, :, :]
        inv_22 = inv_pairs[..., 1, :, :]
        blk = strict_lower.reshape(*lead, n_pairs, 2, b, n_pairs, 2, b)
        a_21 = blk.diagonal(dim1=-6, dim2=-3)[..., 1, :, 0, :, :].movedim(-1, -3)
        inv_21 = a_21 if b == 1 else (inv_22 @ a_21) @ inv_11
        zeros = tensorplay.zeros_like(inv_11)
        top = tensorplay.cat((inv_11, zeros), dim=-1)
        bot = tensorplay.cat((inv_21, inv_22), dim=-1)
        inv = tensorplay.cat((top, bot), dim=-2)
        b *= 2
    return inv.squeeze(-3)


def _lower_recurrence(lower: Tensor) -> Tensor:
    """Invert ``(I + tril(lower, -1))`` (i.e. ``(I - tril(-lower, -1))``)."""
    neg_lower = -lower.tril(-1)
    if (
        neg_lower.device.type in ("cuda", "mps")
        and neg_lower.dtype == tensorplay.float32
        and neg_lower.shape[-1] <= 64
        and _has_native_gdn_ops()
    ):
        return tensorplay.ops.tp._gdn_unit_lower_tri_inv(neg_lower)
    return _invert_unit_lower_triangular_py(neg_lower)


def chunk_gated_delta_rule_fast(
    q: Tensor,
    k: Tensor,
    v: Tensor,
    g: Tensor,
    beta: Tensor,
    *,
    scale: Optional[float] = None,
    chunk_size: int = 64,
    initial_state: Optional[Tensor] = None,
    return_final_state: bool = False,
) -> Tensor | tuple[Tensor, Tensor]:
    """Heads-first ``[B, H, L, D]`` fused chunked gated delta rule.

    Uses native CUDA/DCU Dispatcher ops (``_gdn_chunk_decay``,
    ``_gdn_unit_lower_tri_inv``, ``_gdn_chunk_scan``) when tensors reside on
    CUDA/DCU, with exact portable tensor math on CPU and other devices.
    """
    orig_dtype = q.dtype
    batch, heads, tokens, key_dim = k.shape
    value_dim = v.shape[-1]
    scale = key_dim**-0.5 if scale is None else scale
    if tokens == 0:
        empty = tensorplay.empty(
            (batch, heads, 0, value_dim), dtype=orig_dtype, device=q.device
        )
        if return_final_state:
            st0 = (
                initial_state.to(dtype=tensorplay.float32, device=q.device)
                if initial_state is not None
                else tensorplay.zeros(
                    (batch, heads, key_dim, value_dim),
                    dtype=tensorplay.float32,
                    device=q.device,
                )
            )
            return empty, st0
        return empty
    if tokens < chunk_size:
        chunk_size = min(chunk_size, 1 << (tokens - 1).bit_length())
    pad = (-tokens) % chunk_size
    if pad:
        q = F.pad(q, (0, 0, 0, pad))
        k = F.pad(k, (0, 0, 0, pad))
        v = F.pad(v, (0, 0, 0, pad))
        g = F.pad(g, (0, pad))
        beta = F.pad(beta, (0, pad))
    total = tokens + pad
    chunks = total // chunk_size

    use_native = (
        q.device.type in ("cuda", "mps")
        and chunk_size <= 64
        and _has_native_gdn_ops()
    )
    mat_dtype = (
        orig_dtype
        if (use_native and orig_dtype in (tensorplay.bfloat16, tensorplay.float16))
        else tensorplay.float32
    )

    q_m = (q if q.dtype == mat_dtype else q.to(mat_dtype)) * scale
    k_m = k if k.dtype == mat_dtype else k.to(mat_dtype)
    v_m = v if v.dtype == mat_dtype else v.to(mat_dtype)
    beta_m = (beta if beta.dtype == mat_dtype else beta.to(mat_dtype)).unsqueeze(-1)
    v_beta = v_m * beta_m
    k_beta = k_m * beta_m

    shape = (batch, heads, chunks, chunk_size, -1)
    q_m, k_m, v_m, k_beta, v_beta = [
        x.reshape(shape) for x in (q_m, k_m, v_m, k_beta, v_beta)
    ]
    g_cum = g.float().reshape(batch, heads, chunks, chunk_size).cumsum(dim=-1)

    if use_native:
        decay = tensorplay.ops.tp._gdn_chunk_decay(g_cum)
        kk_f32 = (k_beta @ k_m.transpose(-1, -2)).float()
        inner = -(kk_f32 * decay).tril(diagonal=-1)
        inverse = tensorplay.ops.tp._gdn_unit_lower_tri_inv(inner)
    else:
        decay = (
            (g_cum.unsqueeze(-1) - g_cum.unsqueeze(-2))
            .tril()
            .clamp(max=0.0)
            .exp()
            .tril()
        )
        inner = -(k_beta @ k_m.transpose(-1, -2) * decay).tril(diagonal=-1)
        inverse = _invert_unit_lower_triangular_py(inner)

    g_exp = g_cum.clamp(max=0.0).exp()
    last_exp = g_exp[..., -1]
    inv_m = inverse if mat_dtype == tensorplay.float32 else inverse.to(mat_dtype)
    g_exp_m = (
        g_exp if mat_dtype == tensorplay.float32 else g_exp.to(mat_dtype)
    ).unsqueeze(-1)
    k_dec_m = (g_cum[..., -1:] - g_cum).clamp(max=0.0).exp()
    if mat_dtype != tensorplay.float32:
        k_dec_m = k_dec_m.to(mat_dtype)

    value = inv_m @ v_beta
    k_cumdecay = inv_m @ (k_beta * g_exp_m)
    attn_all_f32 = (q_m @ k_m.transpose(-1, -2)).float() * decay
    attn_all = (
        attn_all_f32
        if mat_dtype == tensorplay.float32
        else attn_all_f32.to(mat_dtype)
    )
    q_scaled = q_m * g_exp_m
    k_decay_t = (k_m * k_dec_m.unsqueeze(-1)).transpose(-1, -2)

    state = (
        initial_state.to(dtype=tensorplay.float32, device=q.device)
        if initial_state is not None
        else tensorplay.zeros(
            (batch, heads, key_dim, value_dim),
            dtype=tensorplay.float32,
            device=q.device,
        )
    )

    if use_native:
        bh = batch * heads
        out_4d, final_state_3d, _, _ = tensorplay.ops.tp._gdn_chunk_scan(
            value.reshape(bh, chunks, chunk_size, value_dim),
            k_cumdecay.reshape(bh, chunks, chunk_size, key_dim),
            q_scaled.reshape(bh, chunks, chunk_size, key_dim),
            attn_all.reshape(bh, chunks, chunk_size, chunk_size),
            last_exp.reshape(bh, chunks),
            k_decay_t.reshape(bh, chunks, key_dim, chunk_size),
            state.reshape(bh, key_dim, value_dim),
        )
        out = out_4d.reshape(batch, heads, total, value_dim)[:, :, :tokens]
        state = final_state_3d.reshape(batch, heads, key_dim, value_dim)
    else:
        le_5d = last_exp.unsqueeze(-1).unsqueeze(-1)
        v_news = []
        inter_outs = []
        for v_c, kc_c, qs_c, le_c, kd_c in zip(
            value.unbind(dim=2),
            k_cumdecay.unbind(dim=2),
            q_scaled.unbind(dim=2),
            le_5d.unbind(dim=2),
            k_decay_t.unbind(dim=2),
        ):
            v_new = v_c - kc_c @ state
            v_news.append(v_new)
            inter_outs.append(qs_c @ state)
            state = state * le_c + kd_c @ v_new
        v_new_all = tensorplay.stack(v_news, dim=2)
        out = (tensorplay.stack(inter_outs, dim=2) + attn_all @ v_new_all).reshape(
            batch, heads, total, value_dim
        )[:, :, :tokens]

    if return_final_state:
        return out, state
    return out


def chunk_gated_delta_rule(
    query: Tensor,
    key: Tensor,
    value: Tensor,
    g: Tensor,
    beta: Tensor,
    chunk_size: int = 64,
    initial_state: Optional[Tensor] = None,
    output_final_state: bool = False,
    use_qk_l2norm_in_kernel: bool = False,
) -> tuple[Tensor, Optional[Tensor]]:
    """Chunked gated delta rule.

    Args:
        query: ``[batch, seq, heads, key_dim]``.
        key: ``[batch, seq, heads, key_dim]``.
        value: ``[batch, seq, heads, value_dim]``.
        g: log-space decay ``[batch, seq, heads]``; entries ``<= 0``.
        beta: write strength ``[batch, seq, heads]``.
        chunk_size: sequence chunk width.
        initial_state: recurrent state ``[batch, heads, key_dim, value_dim]``.
        output_final_state: return the new recurrent state alongside the output.
        use_qk_l2norm_in_kernel: L2-normalize query/key in float32 first.

    Returns:
        Output ``[batch, seq, heads, value_dim]`` and (optionally) the new
        recurrent state in float32.
    """
    initial_dtype = query.dtype
    key_dim = key.shape[-1]

    q_h = query.transpose(1, 2)
    k_h = key.transpose(1, 2)
    v_h = value.transpose(1, 2)
    beta_h = beta.transpose(1, 2)
    decay_h = g.transpose(1, 2)
    if use_qk_l2norm_in_kernel:
        q_h = l2norm(q_h.float(), dim=-1, eps=1e-6).to(initial_dtype)
        k_h = l2norm(k_h.float(), dim=-1, eps=1e-6).to(initial_dtype)

    res = chunk_gated_delta_rule_fast(
        q_h,
        k_h,
        v_h,
        decay_h,
        beta_h,
        scale=key_dim**-0.5,
        chunk_size=chunk_size,
        initial_state=initial_state,
        return_final_state=output_final_state,
    )
    if output_final_state:
        out_h, state = res
        return out_h.transpose(1, 2).to(initial_dtype), state
    return res.transpose(1, 2).to(initial_dtype), None


def recurrent_gated_delta_rule(
    query: Tensor,
    key: Tensor,
    value: Tensor,
    g: Tensor,
    beta: Tensor,
    initial_state: Optional[Tensor] = None,
    output_final_state: bool = False,
    use_qk_l2norm_in_kernel: bool = False,
) -> tuple[Tensor, Optional[Tensor]]:
    """Token-by-token gated delta rule; same contract as the chunked path."""
    initial_dtype = query.dtype
    batch_size, seq_len, _, key_dim = key.shape
    num_heads, value_dim = value.shape[-2:]

    query, key, value, beta, decay = [
        x.transpose(1, 2).to(tensorplay.float32)
        for x in (query, key, value, beta, g)
    ]
    if use_qk_l2norm_in_kernel:
        query = l2norm(query, dim=-1, eps=1e-6)
        key = l2norm(key, dim=-1, eps=1e-6)
    query = query * key.shape[-1] ** -0.5

    if initial_state is None:
        state = tensorplay.zeros(
            (batch_size, num_heads, key_dim, value_dim),
            dtype=value.dtype,
            device=value.device,
        )
    else:
        state = initial_state.to(value.dtype)

    outputs = []
    for i in range(seq_len):
        q_t, k_t, v_t = query[:, :, i], key[:, :, i], value[:, :, i]
        state = state * decay[:, :, i].exp()[..., None, None]
        kv_mem = (state * k_t.unsqueeze(-1)).sum(dim=-2)
        delta = (v_t - kv_mem) * beta[:, :, i].unsqueeze(-1)
        state = state + k_t.unsqueeze(-1) * delta.unsqueeze(-2)
        outputs.append((state * q_t.unsqueeze(-1)).sum(dim=-2).unsqueeze(2))

    output = tensorplay.cat(outputs, dim=2).transpose(1, 2).to(initial_dtype)
    return output, state if output_final_state else None


def recurrent_kimi_delta_rule(
    query: Tensor,
    key: Tensor,
    value: Tensor,
    g: Tensor,
    beta: Tensor,
    initial_state: Optional[Tensor] = None,
    output_final_state: bool = False,
    use_qk_l2norm_in_kernel: bool = False,
) -> tuple[Tensor, Optional[Tensor]]:
    """Token-by-token fine-grained (per-channel decay) gated delta rule.

    Args:
        query: ``[batch, seq, heads, key_dim]``.
        key: ``[batch, seq, heads, key_dim]``.
        value: ``[batch, seq, heads, value_dim]``.
        g: log-space decay ``[batch, seq, heads, key_dim]`` (per channel).
        beta: write strength ``[batch, seq, heads]``.
        initial_state: ``[batch, heads, key_dim, value_dim]``.
        output_final_state: return the new recurrent state.
        use_qk_l2norm_in_kernel: L2-normalize query/key in float32 first.

    Returns:
        Output ``[batch, seq, heads, value_dim]`` and (optionally) the new
        recurrent state in float32.
    """
    initial_dtype = query.dtype
    batch_size, seq_len, num_heads, key_dim = key.shape
    value_dim = value.shape[-1]
    query, key, value, g, beta = [
        x.to(tensorplay.float32) for x in (query, key, value, g, beta)
    ]
    if use_qk_l2norm_in_kernel:
        query = l2norm(query, dim=-1, eps=1e-6)
        key = l2norm(key, dim=-1, eps=1e-6)
    query = query * key.shape[-1] ** -0.5

    if initial_state is None:
        state = tensorplay.zeros(
            (batch_size, num_heads, key_dim, value_dim),
            dtype=value.dtype,
            device=value.device,
        )
    else:
        state = initial_state.to(value.dtype)

    outputs = []
    for i in range(seq_len):
        state = state * g[:, i].exp()[..., None]
        kv_mem = (state * key[:, i][..., None]).sum(dim=-2)
        delta = (value[:, i] - kv_mem) * beta[:, i][..., None]
        state = state + key[:, i].unsqueeze(-1) * delta.unsqueeze(-2)
        outputs.append((state * query[:, i].unsqueeze(-1)).sum(dim=-2).unsqueeze(1))

    output = tensorplay.cat(outputs, dim=1).to(initial_dtype)
    return output, state if output_final_state else None


def chunk_kimi_delta_rule(
    query: Tensor,
    key: Tensor,
    value: Tensor,
    g: Tensor,
    beta: Tensor,
    chunk_size: int = 64,
    initial_state: Optional[Tensor] = None,
    output_final_state: bool = False,
    use_qk_l2norm_in_kernel: bool = False,
) -> tuple[Tensor, Optional[Tensor]]:
    """Chunked fine-grained gated delta rule; same contract as the recurrent
    path with an additional ``chunk_size`` argument."""
    initial_dtype = query.dtype
    batch_size, seq_len, num_heads, key_dim = key.shape
    value_dim = value.shape[-1]

    query, key, value, beta, decay = [
        x.transpose(1, 2).to(tensorplay.float32)
        for x in (query, key, value, beta, g)
    ]
    if use_qk_l2norm_in_kernel:
        query = l2norm(query, dim=-1, eps=1e-6)
        key = l2norm(key, dim=-1, eps=1e-6)
    query = query * key.shape[-1] ** -0.5

    pad = (chunk_size - seq_len % chunk_size) % chunk_size
    total_len = seq_len + pad
    num_chunks = total_len // chunk_size
    query = F.pad(query, (0, 0, 0, pad)) * 1.0
    key = F.pad(key, (0, 0, 0, pad))
    value = F.pad(value, (0, 0, 0, pad))
    decay = F.pad(decay, (0, 0, 0, pad))
    beta = F.pad(beta, (0, pad))

    v_beta = value * beta.unsqueeze(-1)
    k_beta = key * beta.unsqueeze(-1)

    query, key, value, decay, k_beta, v_beta = [
        x.reshape(x.shape[0], x.shape[1], num_chunks, chunk_size, x.shape[-1])
        for x in (query, key, value, decay, k_beta, v_beta)
    ]

    diag_mask = tensorplay.ones(
        chunk_size, chunk_size, dtype=tensorplay.bool, device=query.device
    ).triu(0)
    strict_upper = tensorplay.ones(
        chunk_size, chunk_size, dtype=tensorplay.bool, device=query.device
    ).triu(1)

    # Cumulative per-channel decay inside each chunk; differences give the
    # decay accumulated between two positions on each key coordinate.
    decay = decay.cumsum(dim=-2)
    decay_mask = (
        (decay.unsqueeze(-2) - decay.unsqueeze(-3))
        .masked_fill(strict_upper[..., None], float("-inf"))
        .exp()
    )

    attn = (
        -(k_beta.unsqueeze(-2) * key.unsqueeze(-3) * decay_mask)
        .sum(dim=-1)
        .masked_fill(diag_mask, 0)
    )
    attn = _lower_recurrence(-attn)
    value = attn @ v_beta
    k_cumdecay = attn @ (k_beta * decay.exp())

    if initial_state is None:
        state = tensorplay.zeros(
            (batch_size, num_heads, key_dim, value_dim),
            dtype=value.dtype,
            device=value.device,
        )
    else:
        state = initial_state.to(value.dtype)

    chunk_outputs = []
    for i in range(num_chunks):
        q_i, k_i, v_i, g_i = (
            query[:, :, i],
            key[:, :, i],
            value[:, :, i],
            decay[:, :, i],
        )
        inter_chunk = (q_i * g_i.exp()) @ state
        intra_chunk = (
            q_i.unsqueeze(-2) * k_i.unsqueeze(-3) * decay_mask[:, :, i]
        ).sum(dim=-1)
        intra_chunk = intra_chunk.masked_fill(strict_upper, 0)
        v_new = v_i - k_cumdecay[:, :, i] @ state
        chunk_outputs.append(inter_chunk + intra_chunk @ v_new)
        state = (
            state * g_i[:, :, -1].exp().unsqueeze(-1)
            + (k_i * (g_i[:, :, -1:] - g_i).exp()).transpose(-1, -2) @ v_new
        )

    output = tensorplay.cat(chunk_outputs, dim=2).reshape(
        batch_size, num_heads, total_len, value_dim
    )
    output = output[:, :, :seq_len].transpose(1, 2).to(initial_dtype)
    return output, state if output_final_state else None


def gdn_conv1d_silu_step(
    conv_state: Tensor,
    x: Tensor,
    weight: Tensor,
    bias: Optional[Tensor] = None,
    active_mask: Optional[Tensor] = None,
) -> Tensor:
    """Fused in-place single-token causal depthwise Conv1d + SiLU decode step.

    Updates ``conv_state`` (``[B, C, K-1]``) in place for active batch rows and
    returns ``conv_out`` (``[B, 1, C]``) in ``x.dtype``. On CUDA/DCU/MPS,
    dispatches to a single graph-capture-safe fused kernel with zero temporary
    allocations.
    """
    if (
        conv_state.device.type in ("cuda", "mps")
        and conv_state.is_contiguous()
        and conv_state.dim() == 3
        and 1 <= conv_state.size(2) + 1 <= 8
        and conv_state.dtype in (tensorplay.bfloat16, tensorplay.float16, tensorplay.float32)
    ):
        if hasattr(tensorplay._C, "_gdn_conv1d_silu_step"):
            return tensorplay._C._gdn_conv1d_silu_step(
                conv_state, x, weight, bias, active_mask
            )
        if conv_state.device.type == "mps":
            mps_c = getattr(tensorplay._C, "_mps", None)
            has_fn = getattr(mps_c, "has_shader_function", None) if mps_c is not None else None
            launch_fn = getattr(mps_c, "launch_compiled_shader", None) if mps_c is not None else None
            dt_str = _MPS_GDN_DTYPES.get(conv_state.dtype)
            kname = f"gdn_conv1d_silu_step_{dt_str}" if dt_str else ""
            if callable(has_fn) and callable(launch_fn) and kname and has_fn(kname):
                b, c, km1 = (int(v) for v in conv_state.shape)
                k_sz = km1 + 1
                out = tensorplay.empty((b, 1, c), dtype=conv_state.dtype, device=conv_state.device)
                total = b * c
                if total > 0:
                    xc = x if x.is_contiguous() else x.contiguous()
                    wc = weight if weight.is_contiguous() else weight.contiguous()
                    w_kind = _MPS_GDN_FLOAT_KIND[wc.dtype]
                    if bias is not None:
                        bc = bias if bias.is_contiguous() else bias.contiguous()
                        has_bias = 1
                        b_kind = _MPS_GDN_FLOAT_KIND[bc.dtype]
                    else:
                        bc = xc
                        has_bias = 0
                        b_kind = 0
                    if active_mask is not None:
                        mc = active_mask if active_mask.is_contiguous() else active_mask.contiguous()
                        mask_kind = _MPS_GDN_MASK_KIND[mc.dtype]
                    else:
                        mc = xc
                        mask_kind = 0
                    params = struct.pack("<8I", b, c, k_sz, w_kind, has_bias, b_kind, mask_kind, 0)
                    launch_fn(
                        kname,
                        [conv_state, xc, wc, bc, mc, out],
                        [params],
                        (total, 1, 1),
                        (0, 0, 0),
                        False,
                        -1,
                    )
                return out

    # Exact reference fallback (CPU / non-contiguous / K > 8)
    b, c, km1 = conv_state.shape
    x_2d = x.reshape(b, c)
    if active_mask is not None:
        act = active_mask.reshape(b, 1).to(tensorplay.bool)
        x_eff = tensorplay.where(act, x_2d, tensorplay.zeros_like(x_2d))
    else:
        act = None
        x_eff = x_2d
    combined = tensorplay.cat((conv_state, x_eff.unsqueeze(-1)), dim=-1)
    w = weight.reshape(c, km1 + 1).float().unsqueeze(0)
    dot = (combined.float() * w).sum(dim=-1)
    if bias is not None:
        dot = dot + bias.float().unsqueeze(0)
    out = F.silu(dot).to(x.dtype).unsqueeze(1)
    if km1 > 0:
        shifted = combined[:, :, 1:]
        if act is not None:
            conv_state.copy_(tensorplay.where(act.unsqueeze(-1), shifted, conv_state))
        else:
            conv_state.copy_(shifted)
    return out


def gdn_decode_step(
    q: Tensor,
    k: Tensor,
    v: Tensor,
    a: Tensor,
    b: Tensor,
    A_log: Tensor,
    dt_bias: Tensor,
    state: Tensor,
    norm_weight: Tensor,
    z: Tensor,
    active_mask: Optional[Tensor] = None,
    *,
    scale: Optional[float] = None,
    eps: float = 1e-6,
    output_gate_sigmoid: bool = False,
) -> Tensor:
    """Fused single-token GatedDeltaNet decode step + in-place FP32 state update + GatedRMSNorm.

    Replaces ~28 Python/CUDA launches and 6 full-state HBM passes with 1 single
    wave64/CUDAGraph-safe kernel (1 read + 1 write of ``state``).
    """
    dk = int(q.shape[-1])
    dv = int(v.shape[-1])
    eff_scale = float(dk**-0.5 if scale is None else scale)
    if (
        state.device.type in ("cuda", "mps")
        and state.is_contiguous()
        and state.dtype == tensorplay.float32
        and dk <= 128
        and dv <= 128
        and z.dtype in (tensorplay.bfloat16, tensorplay.float16, tensorplay.float32)
        and q.dtype == z.dtype
        and k.dtype == z.dtype
        and v.dtype == z.dtype
    ):
        if hasattr(tensorplay._C, "_gdn_decode_step"):
            return tensorplay._C._gdn_decode_step(
                q,
                k,
                v,
                a,
                b,
                A_log,
                dt_bias,
                state,
                norm_weight,
                z,
                active_mask,
                eff_scale,
                float(eps),
                bool(output_gate_sigmoid),
            )
        if state.device.type == "mps":
            mps_c = getattr(tensorplay._C, "_mps", None)
            has_fn = getattr(mps_c, "has_shader_function", None) if mps_c is not None else None
            launch_fn = getattr(mps_c, "launch_compiled_shader", None) if mps_c is not None else None
            dt_str = _MPS_GDN_DTYPES.get(z.dtype)
            kname = f"gdn_decode_step_{dt_str}" if dt_str else ""
            if callable(has_fn) and callable(launch_fn) and kname and has_fn(kname):
                bsz = int(state.shape[0])
                h_v = int(state.shape[1])
                h_k = int(q.shape[1])
                out = tensorplay.empty((bsz, h_v, dv), dtype=z.dtype, device=state.device)
                total_bh = bsz * h_v
                if total_bh > 0:
                    qc = q if q.is_contiguous() else q.contiguous()
                    kc = k if k.is_contiguous() else k.contiguous()
                    vc = v if v.is_contiguous() else v.contiguous()
                    ac = a if a.is_contiguous() else a.contiguous()
                    bc = b if b.is_contiguous() else b.contiguous()
                    a_log_c = A_log if A_log.is_contiguous() else A_log.contiguous()
                    dtb_c = dt_bias if dt_bias.is_contiguous() else dt_bias.contiguous()
                    nw_c = norm_weight if norm_weight.is_contiguous() else norm_weight.contiguous()
                    zc = z if z.is_contiguous() else z.contiguous()
                    if active_mask is not None:
                        mc = active_mask if active_mask.is_contiguous() else active_mask.contiguous()
                        mask_kind = _MPS_GDN_MASK_KIND[mc.dtype]
                    else:
                        mc = qc
                        mask_kind = 0
                    params = struct.pack(
                        "<12I2f",
                        h_k,
                        h_v,
                        h_v // h_k,
                        dk,
                        dv,
                        _MPS_GDN_FLOAT_KIND[ac.dtype],
                        _MPS_GDN_FLOAT_KIND[bc.dtype],
                        _MPS_GDN_FLOAT_KIND[a_log_c.dtype],
                        _MPS_GDN_FLOAT_KIND[dtb_c.dtype],
                        _MPS_GDN_FLOAT_KIND[nw_c.dtype],
                        mask_kind,
                        1 if output_gate_sigmoid else 0,
                        eff_scale,
                        float(eps),
                    )
                    launch_fn(
                        kname,
                        [qc, kc, vc, ac, bc, a_log_c, dtb_c, state, nw_c, zc, mc, out],
                        [params],
                        (total_bh, 1, 1),
                        (512, 1, 1),
                        True,
                        -1,
                    )
                return out

    # Exact reference fallback
    batch, h_k, _ = q.shape
    h_v = int(v.shape[1])
    qf = q.float()
    kf = k.float()
    vf = v.float()
    qf = qf * tensorplay.rsqrt(qf.square().sum(dim=-1, keepdim=True) + 1e-6)
    kf = kf * tensorplay.rsqrt(kf.square().sum(dim=-1, keepdim=True) + 1e-6)
    if active_mask is not None:
        act_f = active_mask.reshape(batch, 1, 1).to(tensorplay.bool).float()
        kf = kf * act_f
        vf = vf * act_f
    log_decay = -tensorplay.exp(A_log.float()).reshape(1, -1) * F.softplus(
        a.float() + dt_bias.float().reshape(1, -1)
    )
    beta = tensorplay.sigmoid(b.float())
    if active_mask is not None:
        act_2 = active_mask.reshape(batch, 1).to(tensorplay.bool).float()
        log_decay = log_decay * act_2
        beta = beta * act_2
    rep = h_v // h_k
    if rep > 1:
        qf = qf.repeat_interleave(rep, dim=1)
        kf = kf.repeat_interleave(rep, dim=1)
    decay = tensorplay.exp(log_decay)
    st = state * decay[:, :, None, None]
    mem = tensorplay.matmul(kf.unsqueeze(-2), st).squeeze(-2)
    delta = (vf - mem) * beta.unsqueeze(-1)
    st = st + kf.unsqueeze(-1) * delta.unsqueeze(-2)
    state.copy_(st)
    out = tensorplay.matmul((qf * eff_scale).unsqueeze(-2), st).squeeze(-2)
    nf = F.rms_norm(out.unsqueeze(1), (dv,), norm_weight.float(), eps)
    zf = z.unsqueeze(1).float()
    z_act = tensorplay.sigmoid(zf) if output_gate_sigmoid else F.silu(zf)
    return (nf * z_act).to(z.dtype)
