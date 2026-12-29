# mypy: allow-untyped-defs
"""Gated delta rule linear attention.

A linear-attention mixer whose recurrent state is one ``[key_dim, value_dim]``
matrix per head. Each token first decays the state multiplicatively, then
applies a *delta rule* update: the state's prediction of the current value is
subtracted from the value before the outer-product write, so the state keeps a
constantly refreshed key/value association instead of only accumulating.

Two execution paths share one semantics:

* :func:`recurrent_gated_delta_rule` walks the sequence token by token; it is
  the exact reference used for single-step decoding.
* :func:`chunk_gated_delta_rule` splits the sequence into fixed-size chunks
  and folds each chunk's updates into a unit lower triangular system that is
  inverted once per chunk, replacing the token loop with batched matmuls.

The decay ``g`` lives in log space (entries ``<= 0``) and is produced by the
mixer from a slow-rate projection; here it is applied per value head. A
fine-grained per-channel variant lives in
:mod:`tensorplay.nn.modules.kimi_delta`.
"""

from __future__ import annotations

import math
from typing import Optional

import tensorplay
import tensorplay.nn.functional as F
from tensorplay import Tensor

from .module import Module
from .linear import Linear
from ..parameter import Parameter

__all__ = [
    "GatedDeltaNet",
    "GatedRMSNorm",
    "chunk_gated_delta_rule",
    "chunk_gated_delta_rule_fast",
    "recurrent_gated_delta_rule",
]


def l2norm(x: Tensor, dim: int = -1, eps: float = 1e-6) -> Tensor:
    """Unit-normalize ``x`` along ``dim``; zero vectors stay near zero."""
    return x * tensorplay.rsqrt((x * x).sum(dim=dim, keepdim=True) + eps)


def _has_cuda_gdn_ops() -> bool:
    c_mod = getattr(tensorplay, "_C", None)
    return (
        c_mod is not None
        and hasattr(c_mod, "_gdn_chunk_decay_fwd")
        and hasattr(c_mod, "_gdn_unit_lower_tri_inv_fwd")
        and hasattr(c_mod, "_gdn_chunk_scan_fwd")
    )


_GDN_CUDA_OPS: Optional[tuple] = None


def _get_cuda_gdn_ops():
    """Lazily register and return native CUDA GDN custom ops.

    Deferred past module import so ``tensorplay.library`` is fully initialized
    before registering custom operators.
    """
    global _GDN_CUDA_OPS
    if _GDN_CUDA_OPS is not None:
        return _GDN_CUDA_OPS

    library = tensorplay.library

    @library.custom_op("gdn::_chunk_decay_bwd", mutates_args=())
    def _gdn_chunk_decay_bwd_op(grad_decay: Tensor, decay: Tensor, g: Tensor) -> Tensor:
        return tensorplay._C._gdn_chunk_decay_bwd(grad_decay, decay, g)

    @_gdn_chunk_decay_bwd_op.register_fake
    def _(grad_decay: Tensor, decay: Tensor, g: Tensor) -> Tensor:
        return tensorplay.empty_like(g)

    @library.custom_op("gdn::_chunk_decay_fwd", mutates_args=())
    def _gdn_chunk_decay_fwd_op(g: Tensor) -> Tensor:
        return tensorplay._C._gdn_chunk_decay_fwd(g)

    @_gdn_chunk_decay_fwd_op.register_fake
    def _(g: Tensor) -> Tensor:
        return tensorplay.empty((*g.shape, g.shape[-1]), dtype=g.dtype, device=g.device)

    def _decay_setup(ctx, inputs, output):
        (g,) = inputs
        ctx.save_for_backward(output, g)

    def _decay_bwd(ctx, grad_decay):
        if grad_decay is None:
            return (None,)
        decay, g = ctx.saved_tensors
        return (_gdn_chunk_decay_bwd_op(grad_decay, decay, g),)

    _gdn_chunk_decay_fwd_op.register_autograd(_decay_bwd, setup_context=_decay_setup)

    @library.custom_op("gdn::_unit_lower_tri_inv_bwd", mutates_args=())
    def _gdn_unit_lower_tri_inv_bwd_op(grad_inv: Tensor, inv: Tensor) -> Tensor:
        return tensorplay._C._gdn_unit_lower_tri_inv_bwd(grad_inv, inv)

    @_gdn_unit_lower_tri_inv_bwd_op.register_fake
    def _(grad_inv: Tensor, inv: Tensor) -> Tensor:
        return tensorplay.empty_like(inv)

    @library.custom_op("gdn::_unit_lower_tri_inv_fwd", mutates_args=())
    def _gdn_unit_lower_tri_inv_fwd_op(strict_lower: Tensor) -> Tensor:
        return tensorplay._C._gdn_unit_lower_tri_inv_fwd(strict_lower)

    @_gdn_unit_lower_tri_inv_fwd_op.register_fake
    def _(strict_lower: Tensor) -> Tensor:
        return tensorplay.empty_like(strict_lower)

    def _inv_setup(ctx, inputs, output):
        ctx.save_for_backward(output)

    def _inv_bwd(ctx, grad_inv):
        if grad_inv is None:
            return (None,)
        (inv,) = ctx.saved_tensors
        return (_gdn_unit_lower_tri_inv_bwd_op(grad_inv, inv),)

    _gdn_unit_lower_tri_inv_fwd_op.register_autograd(_inv_bwd, setup_context=_inv_setup)

    @library.custom_op("gdn::_chunk_scan_bwd", mutates_args=())
    def _gdn_chunk_scan_bwd_op(
        grad_out: Tensor,
        grad_final_state: Optional[Tensor],
        k_cumdecay: Tensor,
        q_scaled: Tensor,
        attn_all: Tensor,
        last_exp: Tensor,
        k_decay_t: Tensor,
        states_hist: Tensor,
        v_new_all: Tensor,
    ) -> tuple[Tensor, Tensor, Tensor, Tensor, Tensor, Tensor, Tensor]:
        return tensorplay._C._gdn_chunk_scan_bwd(
            grad_out,
            grad_final_state,
            k_cumdecay,
            q_scaled,
            attn_all,
            last_exp,
            k_decay_t,
            states_hist,
            v_new_all,
        )

    @_gdn_chunk_scan_bwd_op.register_fake
    def _(
        grad_out: Tensor,
        grad_final_state: Optional[Tensor],
        k_cumdecay: Tensor,
        q_scaled: Tensor,
        attn_all: Tensor,
        last_exp: Tensor,
        k_decay_t: Tensor,
        states_hist: Tensor,
        v_new_all: Tensor,
    ) -> tuple[Tensor, Tensor, Tensor, Tensor, Tensor, Tensor, Tensor]:
        bh, _chunks, _c, dv = grad_out.shape
        dk = k_cumdecay.shape[-1]
        return (
            tensorplay.empty_like(grad_out),
            tensorplay.empty_like(k_cumdecay),
            tensorplay.empty_like(q_scaled),
            tensorplay.empty_like(attn_all),
            tensorplay.empty_like(last_exp),
            tensorplay.empty_like(k_decay_t),
            tensorplay.empty((bh, dk, dv), dtype=tensorplay.float32, device=grad_out.device),
        )

    @library.custom_op("gdn::_chunk_scan_fwd", mutates_args=())
    def _gdn_chunk_scan_fwd_op(
        value: Tensor,
        k_cumdecay: Tensor,
        q_scaled: Tensor,
        attn_all: Tensor,
        last_exp: Tensor,
        k_decay_t: Tensor,
        initial_state: Tensor,
    ) -> tuple[Tensor, Tensor, Tensor, Tensor]:
        return tensorplay._C._gdn_chunk_scan_fwd(
            value, k_cumdecay, q_scaled, attn_all, last_exp, k_decay_t, initial_state
        )

    @_gdn_chunk_scan_fwd_op.register_fake
    def _(
        value: Tensor,
        k_cumdecay: Tensor,
        q_scaled: Tensor,
        attn_all: Tensor,
        last_exp: Tensor,
        k_decay_t: Tensor,
        initial_state: Tensor,
    ) -> tuple[Tensor, Tensor, Tensor, Tensor]:
        bh, chunks, c, dv = value.shape
        dk = k_cumdecay.shape[-1]
        return (
            tensorplay.empty((bh, chunks, c, dv), dtype=value.dtype, device=value.device),
            tensorplay.empty((bh, dk, dv), dtype=tensorplay.float32, device=value.device),
            tensorplay.empty((chunks + 1, bh, dk, dv), dtype=tensorplay.float32, device=value.device),
            tensorplay.empty((bh, chunks, c, dv), dtype=value.dtype, device=value.device),
        )

    def _scan_setup(ctx, inputs, output):
        _, k_cumdecay, q_scaled, attn_all, last_exp, k_decay_t, _ = inputs
        _, _, states_hist, v_new_all = output
        ctx.save_for_backward(
            k_cumdecay, q_scaled, attn_all, last_exp, k_decay_t, states_hist, v_new_all
        )

    def _scan_bwd(ctx, grad_out, grad_final_state, _grad_states_hist, _grad_v_new_all):
        k_cumdecay, q_scaled, attn_all, last_exp, k_decay_t, states_hist, v_new_all = (
            ctx.saved_tensors
        )
        if grad_out is None:
            grad_out = tensorplay.zeros_like(v_new_all)
        return _gdn_chunk_scan_bwd_op(
            grad_out,
            grad_final_state,
            k_cumdecay,
            q_scaled,
            attn_all,
            last_exp,
            k_decay_t,
            states_hist,
            v_new_all,
        )

    _gdn_chunk_scan_fwd_op.register_autograd(_scan_bwd, setup_context=_scan_setup)

    _GDN_CUDA_OPS = (
        _gdn_chunk_decay_fwd_op,
        _gdn_unit_lower_tri_inv_fwd_op,
        _gdn_chunk_scan_fwd_op,
    )
    return _GDN_CUDA_OPS


def _gdn_chunk_decay(g: Tensor) -> Tensor:
    decay_op, _, _ = _get_cuda_gdn_ops()
    return decay_op(g)


def _gdn_unit_lower_tri_inv(strict_lower: Tensor) -> Tensor:
    _, inv_op, _ = _get_cuda_gdn_ops()
    return inv_op(strict_lower)


def _gdn_chunk_scan(
    value: Tensor,
    k_cumdecay: Tensor,
    q_scaled: Tensor,
    attn_all: Tensor,
    last_exp: Tensor,
    k_decay_t: Tensor,
    initial_state: Tensor,
) -> tuple[Tensor, Tensor]:
    _, _, scan_op = _get_cuda_gdn_ops()
    out, final_state, _, _ = scan_op(
        value, k_cumdecay, q_scaled, attn_all, last_exp, k_decay_t, initial_state
    )
    return out, final_state


def _invert_unit_lower_triangular_py(strict_lower: Tensor) -> Tensor:
    """Invert ``(I - tril(strict_lower, -1))`` via O(log2(C)) 2x2 Schur complement."""
    c = strict_lower.shape[-1]
    lead = strict_lower.shape[:-2]
    if c <= 1:
        return tensorplay.ones((*lead, c, c), dtype=strict_lower.dtype, device=strict_lower.device)
    p2 = 1 << (c - 1).bit_length()
    if p2 != c:
        pad = p2 - c
        padded = F.pad(strict_lower, (0, pad, 0, pad))
        return _invert_unit_lower_triangular_py(padded)[..., :c, :c]

    inv = tensorplay.ones((*lead, p2, 1, 1), dtype=strict_lower.dtype, device=strict_lower.device)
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
        return _gdn_unit_lower_tri_inv(neg_lower)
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

    Uses native CUDA/DCU fused decay, shared-memory triangular inverse, and
    C++ inter-chunk scan when tensors reside on CUDA/DCU (with exact Python
    Schur-complement fallback on CPU).
    """
    orig_dtype = q.dtype
    batch, heads, tokens, key_dim = k.shape
    value_dim = v.shape[-1]
    scale = key_dim**-0.5 if scale is None else scale
    if tokens == 0:
        empty = tensorplay.empty((batch, heads, 0, value_dim), dtype=orig_dtype, device=q.device)
        if return_final_state:
            st0 = (
                initial_state.to(dtype=tensorplay.float32, device=q.device)
                if initial_state is not None
                else tensorplay.zeros((batch, heads, key_dim, value_dim), dtype=tensorplay.float32, device=q.device)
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
    q_m, k_m, v_m, k_beta, v_beta = [x.reshape(shape) for x in (q_m, k_m, v_m, k_beta, v_beta)]
    g_cum = g.float().reshape(batch, heads, chunks, chunk_size).cumsum(dim=-1)

    if use_native:
        decay = _gdn_chunk_decay(g_cum)
        kk_f32 = (k_beta @ k_m.transpose(-1, -2)).float()
        inner = -(kk_f32 * decay).tril(diagonal=-1)
        inverse = _gdn_unit_lower_tri_inv(inner)
    else:
        decay = (g_cum.unsqueeze(-1) - g_cum.unsqueeze(-2)).tril().clamp(max=0.0).exp().tril()
        inner = -(k_beta @ k_m.transpose(-1, -2) * decay).tril(diagonal=-1)
        inverse = _invert_unit_lower_triangular_py(inner)

    g_exp = g_cum.clamp(max=0.0).exp()
    last_exp = g_exp[..., -1]
    inv_m = inverse if mat_dtype == tensorplay.float32 else inverse.to(mat_dtype)
    g_exp_m = (g_exp if mat_dtype == tensorplay.float32 else g_exp.to(mat_dtype)).unsqueeze(-1)
    k_dec_m = (g_cum[..., -1:] - g_cum).clamp(max=0.0).exp()
    if mat_dtype != tensorplay.float32:
        k_dec_m = k_dec_m.to(mat_dtype)

    value = inv_m @ v_beta
    k_cumdecay = inv_m @ (k_beta * g_exp_m)
    attn_all_f32 = (q_m @ k_m.transpose(-1, -2)).float() * decay
    attn_all = attn_all_f32 if mat_dtype == tensorplay.float32 else attn_all_f32.to(mat_dtype)
    q_scaled = q_m * g_exp_m
    k_decay_t = (k_m * k_dec_m.unsqueeze(-1)).transpose(-1, -2)

    state = (
        initial_state.to(dtype=tensorplay.float32, device=q.device)
        if initial_state is not None
        else tensorplay.zeros((batch, heads, key_dim, value_dim), dtype=tensorplay.float32, device=q.device)
    )

    if use_native:
        bh = batch * heads
        out_4d, final_state_3d = _gdn_chunk_scan(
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
        x.transpose(1, 2).to(tensorplay.float32) for x in (query, key, value, beta, g)
    ]
    if use_qk_l2norm_in_kernel:
        query = l2norm(query, dim=-1, eps=1e-6)
        key = l2norm(key, dim=-1, eps=1e-6)
    query = query * key.shape[-1] ** -0.5

    if initial_state is None:
        state = tensorplay.zeros(
            (batch_size, num_heads, key_dim, value_dim), dtype=value.dtype, device=value.device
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


class GatedRMSNorm(Module):
    """RMS normalization over the last dimension followed by a gate.

    The gate is transformed by ``activation`` (``'silu'`` or ``'sigmoid'``)
    and multiplies the normalized vector elementwise. Computation runs in
    float32 and is cast back at the end.
    """

    def __init__(
        self, dim: int, eps: float = 1e-6, activation: str = "silu", device=None, dtype=None
    ) -> None:
        super().__init__()
        if activation not in ("silu", "sigmoid"):
            raise ValueError(f"unsupported gate activation {activation!r}")
        self.weight = Parameter(tensorplay.ones(dim, device=device, dtype=dtype))
        self.eps = eps
        self.activation = activation

    def forward(self, x: Tensor, gate: Tensor) -> Tensor:
        normed = F.rms_norm(x, (x.shape[-1],), self.weight, self.eps)
        gate_act = F.silu(gate) if self.activation == "silu" else tensorplay.sigmoid(gate)
        return normed * gate_act

    def extra_repr(self) -> str:
        return f"eps={self.eps}, activation={self.activation!r}"


def _causal_conv1d(
    x: Tensor, weight: Tensor, bias: Optional[Tensor], activation: Optional[str] = None
) -> Tensor:
    """Depthwise causal convolution over the trailing (time) dimension.

    ``x`` is ``[batch, channels, seq]`` and ``weight`` is
    ``[channels, kernel_size]`` (one filter per channel). The input is
    zero-padded on the left by ``kernel_size - 1`` so every output position
    only reads present and past inputs.
    """
    kernel_size = weight.shape[-1]
    channels, seq_len = x.shape[-2], x.shape[-1]
    padded = F.pad(x, (kernel_size - 1, 0))
    out = tensorplay.zeros_like(x)
    for tap in range(kernel_size):
        out = out + weight[:, tap].reshape(-1, 1) * padded[..., tap : tap + seq_len]
    if bias is not None:
        out = out + bias.reshape(-1, 1)
    if activation is not None:
        out = F.silu(out) if activation == "silu" else F.gelu(out)
    return out.to(x.dtype)


class GatedDeltaNet(Module):
    """Gated delta rule token mixer.

    The input is projected to per-head query/key/value plus an output gate
    (``in_proj_qkvz``) and to the beta / slow-rate gate inputs
    (``in_proj_ba``). Query, key and value pass through a short depthwise
    causal convolution; the decay is ``g = -exp(A_log) * softplus(a + dt_bias)``
    per value head, and the delta-rule scan runs in float32. The scan output
    is normalized and gated, then projected back to the model width.

    Args:
        hidden_size: model width of the input and output.
        num_v_heads: number of value heads (the recurrent state's heads).
        num_k_heads: number of key/query heads; must divide ``num_v_heads``,
            shared across value heads by replication.
        head_k_dim: key/query head width.
        head_v_dim: value head width; defaults to ``head_k_dim``.
        conv_kernel_size: width of the depthwise causal convolution.
        rms_norm_eps: epsilon of the output gating norm.
        chunk_size: chunk width of the chunked scan path.
        layer_idx: cache slot this layer reads and writes.
    """

    def __init__(
        self,
        hidden_size: int,
        num_v_heads: int,
        num_k_heads: int,
        head_k_dim: int,
        head_v_dim: Optional[int] = None,
        conv_kernel_size: int = 4,
        rms_norm_eps: float = 1e-6,
        chunk_size: int = 64,
        layer_idx: int = 0,
        device=None,
        dtype=None,
    ) -> None:
        factory_kwargs = {"device": device, "dtype": dtype}
        super().__init__()
        if num_v_heads % num_k_heads:
            raise ValueError(
                f"num_v_heads ({num_v_heads}) must be divisible by num_k_heads ({num_k_heads})"
            )
        if head_v_dim is None:
            head_v_dim = head_k_dim
        self.hidden_size = hidden_size
        self.num_v_heads = num_v_heads
        self.num_k_heads = num_k_heads
        self.head_k_dim = head_k_dim
        self.head_v_dim = head_v_dim
        self.key_dim = head_k_dim * num_k_heads
        self.value_dim = head_v_dim * num_v_heads
        self.conv_kernel_size = conv_kernel_size
        self.chunk_size = chunk_size
        self.layer_idx = layer_idx
        self.activation = "silu"

        self.conv_dim = self.key_dim * 2 + self.value_dim
        self.in_proj_qkvz = Linear(hidden_size, self.key_dim * 2 + self.value_dim * 2, bias=False, **factory_kwargs)
        self.in_proj_ba = Linear(hidden_size, num_v_heads * 2, bias=False, **factory_kwargs)

        self.conv1d_weight = Parameter(
            tensorplay.zeros(self.conv_dim, conv_kernel_size, **factory_kwargs)
        )
        self.conv1d_bias = None

        self.dt_bias = Parameter(tensorplay.ones(num_v_heads, **factory_kwargs))
        # Lower bound kept away from 0 so log(A) never becomes -inf.
        decay_scale = tensorplay.rand(num_v_heads, device=device) * 15.99 + 0.01
        self.A_log = Parameter(tensorplay.log(decay_scale).to(dtype=dtype))

        self.norm = GatedRMSNorm(head_v_dim, eps=rms_norm_eps, activation="silu", **factory_kwargs)
        self.out_proj = Linear(self.value_dim, hidden_size, bias=False, **factory_kwargs)

    def _fix_qkvz_ordering(self, mixed_qkvz: Tensor, mixed_ba: Tensor):
        """Split the fused projections into per-head q/k/v/z and b/a.

        The fused layout interleaves ``[q, k, value, z]`` per key-head group so
        that value/z blocks stay contiguous per group; this undoes that.
        """
        bsz, seq_len = mixed_qkvz.shape[:2]
        ratio = self.num_v_heads // self.num_k_heads
        mixed_qkvz = mixed_qkvz.view(
            bsz, seq_len, self.num_k_heads, 2 * self.head_k_dim + 2 * ratio * self.head_v_dim
        )
        mixed_ba = mixed_ba.view(bsz, seq_len, self.num_k_heads, 2 * ratio)
        query, key, value, z = tensorplay.split(
            mixed_qkvz,
            [self.head_k_dim, self.head_k_dim, ratio * self.head_v_dim, ratio * self.head_v_dim],
            dim=3,
        )
        b, a = tensorplay.split(mixed_ba, [ratio, ratio], dim=3)
        value = value.reshape(bsz, seq_len, self.num_v_heads, self.head_v_dim)
        z = z.reshape(bsz, seq_len, self.num_v_heads, self.head_v_dim)
        b = b.reshape(bsz, seq_len, self.num_v_heads)
        a = a.reshape(bsz, seq_len, self.num_v_heads)
        return query, key, value, z, b, a

    def forward(
        self,
        hidden_states: Tensor,
        past_key_values=None,
        position_ids: Optional[Tensor] = None,
    ) -> Tensor:
        """Mix the sequence with the gated delta rule.

        Args:
            hidden_states: ``[batch, seq, hidden_size]``.
            past_key_values: optional :class:`~tensorplay.nn.cache.LinearStateCache`
                holding this layer's conv window and recurrent matrix.

        Returns:
            ``[batch, seq, hidden_size]``.
        """
        bsz, seq_len, _ = hidden_states.shape
        query, key, value, z, b, a = self._fix_qkvz_ordering(
            self.in_proj_qkvz(hidden_states), self.in_proj_ba(hidden_states)
        )

        mixed = tensorplay.cat(
            [
                query.reshape(bsz, seq_len, -1),
                key.reshape(bsz, seq_len, -1),
                value.reshape(bsz, seq_len, -1),
            ],
            dim=-1,
        ).transpose(1, 2)

        has_state = past_key_values is not None and past_key_values.has_previous_state(self.layer_idx)
        if past_key_values is not None:
            mixed = past_key_values.update_conv_state(self.layer_idx, mixed, self.conv_kernel_size)
        mixed = _causal_conv1d(mixed, self.conv1d_weight, self.conv1d_bias, self.activation)
        mixed = mixed[..., -seq_len:] if past_key_values is not None else mixed[..., :seq_len]

        mixed = mixed.transpose(1, 2)
        query, key, value = tensorplay.split(mixed, [self.key_dim, self.key_dim, self.value_dim], dim=-1)
        query = query.view(bsz, seq_len, self.num_k_heads, self.head_k_dim)
        key = key.view(bsz, seq_len, self.num_k_heads, self.head_k_dim)
        value = value.view(bsz, seq_len, self.num_v_heads, self.head_v_dim)

        beta = b.sigmoid()
        g = -self.A_log.to(tensorplay.float32).exp() * F.softplus(a.to(tensorplay.float32) + self.dt_bias)
        ratio = self.num_v_heads // self.num_k_heads
        if ratio > 1:
            query = query.repeat_interleave(ratio, dim=2)
            key = key.repeat_interleave(ratio, dim=2)

        initial_state = past_key_values.recurrent_states.get(self.layer_idx) if has_state else None
        if has_state and seq_len == 1:
            core_attn_out, new_state = recurrent_gated_delta_rule(
                query, key, value, g=g, beta=beta,
                initial_state=initial_state, output_final_state=True,
                use_qk_l2norm_in_kernel=True,
            )
        else:
            core_attn_out, new_state = chunk_gated_delta_rule(
                query, key, value, g=g, beta=beta,
                chunk_size=self.chunk_size, initial_state=initial_state,
                output_final_state=True, use_qk_l2norm_in_kernel=True,
            )
        if past_key_values is not None:
            past_key_values.update_recurrent_state(self.layer_idx, new_state)

        core_attn_out = self.norm(core_attn_out, z)
        return self.out_proj(core_attn_out.reshape(bsz, seq_len, -1))

    def extra_repr(self) -> str:
        return (
            f"hidden_size={self.hidden_size}, num_v_heads={self.num_v_heads}, "
            f"num_k_heads={self.num_k_heads}, head_k_dim={self.head_k_dim}, "
            f"head_v_dim={self.head_v_dim}, layer_idx={self.layer_idx}"
        )
