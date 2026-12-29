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
  ``_gdn_unit_lower_tri_inv``, ``_gdn_chunk_scan``) on CUDA/DCU with exact
  portable tensor math on CPU and other devices.
* :func:`chunk_kimi_delta_rule` and :func:`recurrent_kimi_delta_rule` implement
  the per-channel decay variant.
"""

from __future__ import annotations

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


def _has_cuda_gdn_ops() -> bool:
    c_mod = getattr(tensorplay, "_C", None)
    return (
        c_mod is not None
        and hasattr(c_mod, "_gdn_chunk_decay")
        and hasattr(c_mod, "_gdn_unit_lower_tri_inv")
        and hasattr(c_mod, "_gdn_chunk_scan")
    )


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
        neg_lower.device.type == "cuda"
        and neg_lower.dtype == tensorplay.float32
        and neg_lower.shape[-1] <= 64
        and _has_cuda_gdn_ops()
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
        q.device.type == "cuda"
        and chunk_size <= 64
        and _has_cuda_gdn_ops()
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
