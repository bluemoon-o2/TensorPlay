# Copyright 2026 TensorPlay Authors
# SPDX-License-Identifier: Apache-2.0
"""Subsystem tests for canonical Layer 0 accelerator primitives in tensorplay.ops.mega."""

from __future__ import annotations

import math

import pytest

import tensorplay as tp
import tensorplay.nn.functional as F
from tensorplay.ops import mega as ops_mega


_DEVICES = ["cpu", "cuda"] if tp.cuda.is_available() else ["cpu"]


def _reference_rotary(
    x: tp.Tensor,
    cos: tp.Tensor,
    sin: tp.Tensor,
    *,
    position_offset: int = 0,
    interleaved: bool = False,
) -> tp.Tensor:
    half = x.shape[-1] // 2
    seq_len = x.shape[2]
    c = cos[position_offset : position_offset + seq_len, :half]
    s = sin[position_offset : position_offset + seq_len, :half]
    c = c.reshape(1, 1, seq_len, half).to(tp.float32)
    s = s.reshape(1, 1, seq_len, half).to(tp.float32)
    xf = x.float()
    if interleaved:
        x_even = xf[..., 0::2]
        x_odd = xf[..., 1::2]
        out_even = x_even * c - x_odd * s
        out_odd = x_even * s + x_odd * c
        return tp.stack((out_even, out_odd), dim=-1).reshape_as(xf).to(x.dtype)
    x1 = xf[..., :half]
    x2 = xf[..., half:]
    return tp.cat((x1 * c - x2 * s, x2 * c + x1 * s), dim=-1).to(x.dtype)


def _reference_adamw_step(
    param: tp.Tensor,
    grad: tp.Tensor,
    m: tp.Tensor,
    v: tp.Tensor,
    step: int,
    *,
    lr: float,
    beta1: float,
    beta2: float,
    weight_decay: float,
    eps: float,
    maximize: bool = False,
) -> tuple[tp.Tensor, tp.Tensor, tp.Tensor]:
    g = -grad if maximize else grad
    p_next = param * (1.0 - lr * weight_decay)
    m_next = m * beta1 + g * (1.0 - beta1)
    v_next = v * beta2 + g * g * (1.0 - beta2)
    bias_c1 = 1.0 - beta1**step
    bias_c2 = 1.0 - beta2**step
    denom = v_next.sqrt() / math.sqrt(bias_c2) + eps
    p_next = p_next - (lr / bias_c1) * (m_next / denom)
    return p_next, m_next, v_next


def _reference_deform_conv2d(
    inp: tp.Tensor,
    offset: tp.Tensor,
    weight: tp.Tensor,
    bias: tp.Tensor | None,
    *,
    stride: tuple[int, int] = (1, 1),
    padding: tuple[int, int] = (0, 0),
    dilation: tuple[int, int] = (1, 1),
    mask: tp.Tensor | None = None,
) -> tp.Tensor:
    b, c_in, h, w = inp.shape
    c_out, c_per_g, kh, kw = weight.shape
    groups = c_in // c_per_g
    out_per_g = c_out // groups
    offset_groups = offset.shape[1] // (2 * kh * kw)
    c_per_off = c_in // offset_groups
    sh, sw = stride
    ph, pw = padding
    dh, dw = dilation
    out_h = (h + 2 * ph - (dh * (kh - 1) + 1)) // sh + 1
    out_w = (w + 2 * pw - (dw * (kw - 1) + 1)) // sw + 1

    gy = tp.arange(out_h, device=inp.device, dtype=tp.float32)[:, None] * sh - ph
    gx = tp.arange(out_w, device=inp.device, dtype=tp.float32)[None, :] * sw - pw
    in_f = inp.float()
    off_f = offset.float()
    w_f = weight.float()
    m_f = mask.float() if mask is not None else None

    out = tp.zeros((b, c_out, out_h, out_w), device=inp.device, dtype=tp.float32)
    for g in range(groups):
        cols = []
        for ic in range(c_per_g):
            in_c = g * c_per_g + ic
            g_o = in_c // c_per_off
            plane = in_f[:, in_c : in_c + 1]
            for ky in range(kh):
                for kx in range(kw):
                    k_idx = ky * kw + kx
                    py = gy[None, :, :] + ky * dh + off_f[:, 2 * (g_o * kh * kw + k_idx)]
                    px = gx[None, :, :] + kx * dw + off_f[:, 2 * (g_o * kh * kw + k_idx) + 1]
                    in_range = (py > -1.0) & (py < float(h)) & (px > -1.0) & (px < float(w))
                    y0 = tp.floor(py).long()
                    x0 = tp.floor(px).long()
                    y1 = y0 + 1
                    x1 = x0 + 1
                    ly = py - y0.float()
                    lx = px - x0.float()
                    hy = 1.0 - ly
                    hx = 1.0 - lx

                    def _sample(yy: tp.Tensor, xx: tp.Tensor) -> tp.Tensor:
                        valid = in_range & (yy >= 0) & (yy < h) & (xx >= 0) & (xx < w)
                        yy_c = yy.clamp(0, h - 1)
                        xx_c = xx.clamp(0, w - 1)
                        flat = (yy_c * w + xx_c).reshape(b, 1, -1)
                        vals = plane.reshape(b, 1, -1).gather(2, flat).reshape(b, out_h, out_w)
                        return vals * valid.float()

                    sample = (
                        _sample(y0, x0) * (hy * hx)
                        + _sample(y0, x1) * (hy * lx)
                        + _sample(y1, x0) * (ly * hx)
                        + _sample(y1, x1) * (ly * lx)
                    )
                    if m_f is not None:
                        sample = sample * m_f[:, g_o * kh * kw + k_idx]
                    cols.append(sample)
        col_g = tp.stack(cols, dim=1)
        wg = w_f[g * out_per_g : (g + 1) * out_per_g].reshape(out_per_g, -1)
        out_g = tp.matmul(wg, col_g.reshape(b, c_per_g * kh * kw, -1)).reshape(b, out_per_g, out_h, out_w)
        out[:, g * out_per_g : (g + 1) * out_per_g] = out_g
    if bias is not None:
        out = out + bias.float().reshape(1, c_out, 1, 1)
    return out.to(inp.dtype)


@pytest.mark.parametrize("device", _DEVICES)
@pytest.mark.parametrize("interleaved", [False, True])
@pytest.mark.parametrize("position_offset", [0, 5])
def test_fused_rope_layouts_and_offsets(device: str, interleaved: bool, position_offset: int):
    tp.manual_seed(17)
    bsz, q_heads, kv_heads, seq_len, head_dim = 2, 6, 2, 12, 32
    max_seq = seq_len + position_offset + 4
    dtype = tp.bfloat16 if device == "cuda" else tp.float32
    tol = 2e-2 if dtype == tp.bfloat16 else 1e-5

    q = tp.randn(bsz, q_heads, seq_len, head_dim, device=device, dtype=dtype)
    k = tp.randn(bsz, kv_heads, seq_len, head_dim, device=device, dtype=dtype)
    angles = tp.linspace(0.0, 3.0, max_seq, device=device, dtype=tp.float32).unsqueeze(1) * tp.linspace(
        0.1, 1.0, head_dim // 2, device=device, dtype=tp.float32
    ).unsqueeze(0)
    cos = tp.cos(angles).to(dtype)
    sin = tp.sin(angles).to(dtype)

    out_q, out_k = ops_mega.fused_rope(
        q, k, cos, sin, position_offset=position_offset, interleaved=interleaved
    )
    ref_q = _reference_rotary(q, cos, sin, position_offset=position_offset, interleaved=interleaved)
    ref_k = _reference_rotary(k, cos, sin, position_offset=position_offset, interleaved=interleaved)

    assert out_q.shape == q.shape
    assert out_k.shape == k.shape
    assert tp.allclose(out_q.float(), ref_q.float(), atol=tol, rtol=tol)
    assert tp.allclose(out_k.float(), ref_k.float(), atol=tol, rtol=tol)


@pytest.mark.parametrize("device", _DEVICES)
def test_fused_rope_neox_autograd(device: str):
    tp.manual_seed(23)
    bsz, heads, seq_len, head_dim = 2, 4, 8, 16
    q = tp.randn(bsz, heads, seq_len, head_dim, device=device, dtype=tp.float32, requires_grad=True)
    k = tp.randn(bsz, heads, seq_len, head_dim, device=device, dtype=tp.float32, requires_grad=True)
    q_ref = q.detach().clone().requires_grad_(True)
    k_ref = k.detach().clone().requires_grad_(True)

    angles = tp.randn(seq_len, head_dim // 2, device=device, dtype=tp.float32)
    cos = tp.cos(angles)
    sin = tp.sin(angles)

    oq, ok = ops_mega.fused_rope(q, k, cos, sin, interleaved=False)
    (oq.sum() + ok.sum()).backward()

    rq = _reference_rotary(q_ref, cos, sin, interleaved=False)
    rk = _reference_rotary(k_ref, cos, sin, interleaved=False)
    (rq.sum() + rk.sum()).backward()

    assert tp.allclose(q.grad, q_ref.grad, atol=1e-5, rtol=1e-5)
    assert tp.allclose(k.grad, k_ref.grad, atol=1e-5, rtol=1e-5)


@pytest.mark.parametrize("device", _DEVICES)
@pytest.mark.parametrize("causal", [True, False])
def test_varlen_flash_attn_causal_and_full(device: str, causal: bool):
    tp.manual_seed(31)
    seq_lens = [7, 13, 5]
    total = sum(seq_lens)
    q_heads, kv_heads, head_dim = 8, 2, 32
    dtype = tp.bfloat16 if device == "cuda" else tp.float32
    tol = 3e-2 if dtype == tp.bfloat16 else 1e-4

    q = tp.randn(total, q_heads, head_dim, device=device, dtype=dtype)
    k = tp.randn(total, kv_heads, head_dim, device=device, dtype=dtype)
    v = tp.randn(total, kv_heads, head_dim, device=device, dtype=dtype)
    cu = tp.tensor([0, 7, 20, 25], device=device, dtype=tp.int32)

    out = ops_mega.varlen_flash_attn(
        q,
        k,
        v,
        cu,
        cu,
        max(seq_lens),
        max(seq_lens),
        causal=causal,
        enable_gqa=True,
    )

    ref_parts = []
    rep = q_heads // kv_heads
    offsets = [0, 7, 20, 25]
    for idx in range(len(seq_lens)):
        s0, s1 = offsets[idx], offsets[idx + 1]
        qb = q[s0:s1].transpose(0, 1).unsqueeze(0).float()
        kb = k[s0:s1].transpose(0, 1).unsqueeze(0).repeat_interleave(rep, dim=1).float()
        vb = v[s0:s1].transpose(0, 1).unsqueeze(0).repeat_interleave(rep, dim=1).float()
        ob = F.scaled_dot_product_attention(qb, kb, vb, is_causal=causal)
        ref_parts.append(ob.squeeze(0).transpose(0, 1))
    ref = tp.cat(ref_parts, dim=0)

    assert out.shape == q.shape
    assert tp.allclose(out.float(), ref.float(), atol=tol, rtol=tol)


@pytest.mark.parametrize("device", _DEVICES)
def test_varlen_flash_attn_sliding_window(device: str):
    tp.manual_seed(37)
    seq_lens = [10, 6]
    total = sum(seq_lens)
    heads, head_dim = 4, 32
    dtype = tp.bfloat16 if device == "cuda" else tp.float32
    tol = 3e-2 if dtype == tp.bfloat16 else 1e-4

    q = tp.randn(total, heads, head_dim, device=device, dtype=dtype)
    k = tp.randn(total, heads, head_dim, device=device, dtype=dtype)
    v = tp.randn(total, heads, head_dim, device=device, dtype=dtype)
    cu = tp.tensor([0, 10, 16], device=device, dtype=tp.int32)

    out = ops_mega.varlen_flash_attn(
        q, k, v, cu, cu, 10, 10, causal=True, window_size=(3, -1)
    )

    scale = 1.0 / math.sqrt(head_dim)
    ref_parts = []
    for s0, s1 in ((0, 10), (10, 16)):
        length = s1 - s0
        qb = q[s0:s1].transpose(0, 1).float()
        kb = k[s0:s1].transpose(0, 1).float()
        vb = v[s0:s1].transpose(0, 1).float()
        scores = tp.matmul(qb, kb.transpose(-2, -1)) * scale
        q_pos = tp.arange(length, device=device).unsqueeze(1)
        k_pos = tp.arange(length, device=device).unsqueeze(0)
        mask = (k_pos > q_pos) | ((q_pos - k_pos) > 3)
        scores = scores.masked_fill(mask.unsqueeze(0), float("-inf"))
        probs = F.softmax(scores, dim=-1)
        ref_parts.append(tp.matmul(probs, vb).transpose(0, 1))
    ref = tp.cat(ref_parts, dim=0)

    assert tp.allclose(out.float(), ref.float(), atol=tol, rtol=tol)


@pytest.mark.parametrize("device", _DEVICES)
def test_fused_adamw_steps_and_numerics(device: str):
    tp.manual_seed(41)
    param_a = tp.randn(16, 32, device=device, dtype=tp.float32)
    param_b = tp.randn(24, device=device, dtype=tp.float32)
    grad_a = tp.randn(16, 32, device=device, dtype=tp.float32)
    grad_b = tp.randn(24, device=device, dtype=tp.float32)

    param_a_ref, param_b_ref = param_a.clone(), param_b.clone()
    mom_a_ref, mom_b_ref = tp.zeros_like(param_a), tp.zeros_like(param_b)
    var_a_ref, var_b_ref = tp.zeros_like(param_a), tp.zeros_like(param_b)

    mom_a, mom_b = tp.zeros_like(param_a), tp.zeros_like(param_b)
    var_a, var_b = tp.zeros_like(param_a), tp.zeros_like(param_b)
    step_a = tp.zeros((), device=device, dtype=tp.float32)
    step_b = tp.zeros((), device=device, dtype=tp.float32)

    kw = dict(lr=1e-2, beta1=0.9, beta2=0.999, weight_decay=0.01, eps=1e-8)
    for step_idx in (1, 2, 3):
        ops_mega.fused_adamw(
            [param_a, param_b],
            [grad_a, grad_b],
            [mom_a, mom_b],
            [var_a, var_b],
            [step_a, step_b],
            **kw,
        )
        param_a_ref, mom_a_ref, var_a_ref = _reference_adamw_step(
            param_a_ref, grad_a, mom_a_ref, var_a_ref, step_idx, **kw
        )
        param_b_ref, mom_b_ref, var_b_ref = _reference_adamw_step(
            param_b_ref, grad_b, mom_b_ref, var_b_ref, step_idx, **kw
        )

        assert float(step_a.item()) == float(step_idx)
        assert float(step_b.item()) == float(step_idx)
        assert bool(tp.isfinite(param_a).all().item())
        assert bool(tp.isfinite(param_b).all().item())
        assert tp.allclose(param_a, param_a_ref, atol=1e-5, rtol=1e-5)
        assert tp.allclose(param_b, param_b_ref, atol=1e-5, rtol=1e-5)


@pytest.mark.skipif(not tp.cuda.is_available(), reason="CUDA required")
def test_fused_adamw_cuda_host_steps_and_found_inf():
    tp.manual_seed(43)
    p = tp.randn(8, 16, device="cuda", dtype=tp.float32)
    g = tp.randn(8, 16, device="cuda", dtype=tp.float32)
    m = tp.zeros_like(p)
    v = tp.zeros_like(p)
    # Host-resident state step tensor with CUDA parameters
    s_host = tp.zeros((), device="cpu", dtype=tp.float32)
    p_ref, m_ref, v_ref = p.clone(), tp.zeros_like(p), tp.zeros_like(p)

    kw = dict(lr=1e-2, beta1=0.9, beta2=0.999, weight_decay=0.01, eps=1e-8)
    ops_mega.fused_adamw([p], [g], [m], [v], [s_host], **kw)
    p_ref, m_ref, v_ref = _reference_adamw_step(p_ref, g, m_ref, v_ref, 1, **kw)
    assert float(s_host.item()) == 1.0
    assert tp.allclose(p, p_ref, atol=1e-5, rtol=1e-5)

    # Device-resident state step with found_inf=1 must skip update and keep step unchanged
    p_before = p.clone()
    s_dev = tp.tensor(1.0, device="cuda", dtype=tp.float32)
    found_inf = tp.tensor(1.0, device="cuda", dtype=tp.float32)
    grad_scale = tp.tensor(1.0, device="cuda", dtype=tp.float32)
    ops_mega.fused_adamw(
        [p], [g], [m], [v], [s_dev], grad_scale=grad_scale, found_inf=found_inf, **kw
    )
    assert float(s_dev.item()) == 1.0
    assert tp.allclose(p, p_before, atol=0.0, rtol=0.0)


@pytest.mark.parametrize("device", _DEVICES)
@pytest.mark.parametrize("block_size", [64, 128])
@pytest.mark.parametrize("transpose_b", [False, True])
def test_fp8_mm_blockwise(device: str, block_size: int, transpose_b: bool):
    tp.manual_seed(53)
    m, k, n = 64, 256, 128
    kb = k // block_size
    nb = n // block_size
    out_dtype = tp.bfloat16 if device == "cuda" else tp.float32

    a_f = tp.randn(m, k, device=device, dtype=tp.float32) * 0.5
    b_nk = tp.randn(n, k, device=device, dtype=tp.float32) * 0.5

    a_blk = a_f.reshape(m, kb, block_size)
    sa = a_blk.abs().amax(dim=-1).clamp(min=1e-12) / 448.0
    a_q = (a_blk / sa.unsqueeze(-1)).clamp(-448.0, 448.0).reshape(m, k).to(tp.float8_e4m3fn)

    b_blk = b_nk.reshape(nb, block_size, kb, block_size).permute(0, 2, 1, 3)
    sb_nk = b_blk.abs().amax(dim=(-2, -1)).clamp(min=1e-12) / 448.0
    b_q_nk = (
        (b_blk / sb_nk.unsqueeze(-1).unsqueeze(-1))
        .clamp(-448.0, 448.0)
        .permute(0, 2, 1, 3)
        .reshape(n, k)
        .to(tp.float8_e4m3fn)
    )

    b_arg = b_q_nk.t() if transpose_b else b_q_nk.t().contiguous()
    sb_kn = sb_nk.t().contiguous()
    out = ops_mega.fp8_mm(a_q, b_arg, sa, sb_kn, out_dtype=out_dtype)

    a_deq = (a_q.float().reshape(m, kb, block_size) * sa.unsqueeze(-1)).reshape(m, k)
    b_deq = (
        b_q_nk.float().reshape(nb, block_size, kb, block_size)
        * sb_nk.unsqueeze(1).unsqueeze(3)
    ).reshape(n, k)
    ref = tp.matmul(a_deq, b_deq.t()).to(out_dtype)

    tol = 5e-2 if out_dtype == tp.bfloat16 else 1e-4
    assert out.shape == (m, n)
    assert out.dtype == out_dtype
    assert tp.allclose(out.float(), ref.float(), atol=tol, rtol=tol)


@pytest.mark.parametrize("device", _DEVICES)
@pytest.mark.parametrize("groups,offset_groups", [(1, 1), (2, 1), (2, 2)])
@pytest.mark.parametrize("use_mask", [False, True])
def test_deform_conv2d_exact(device: str, groups: int, offset_groups: int, use_mask: bool):
    tp.manual_seed(61)
    b, c_in, h, w = 2, 8, 9, 10
    c_out, kh, kw = 12, 3, 3
    stride, padding, dilation = (1, 2), (1, 1), (1, 1)
    out_h = (h + 2 * padding[0] - (dilation[0] * (kh - 1) + 1)) // stride[0] + 1
    out_w = (w + 2 * padding[1] - (dilation[1] * (kw - 1) + 1)) // stride[1] + 1

    inp = tp.randn(b, c_in, h, w, device=device, dtype=tp.float32)
    weight = tp.randn(c_out, c_in // groups, kh, kw, device=device, dtype=tp.float32)
    bias = tp.randn(c_out, device=device, dtype=tp.float32)
    offset = tp.randn(b, 2 * offset_groups * kh * kw, out_h, out_w, device=device, dtype=tp.float32) * 1.5
    mask = (
        tp.rand(b, offset_groups * kh * kw, out_h, out_w, device=device, dtype=tp.float32)
        if use_mask
        else None
    )

    out = ops_mega.deform_conv2d(
        inp, offset, weight, bias=bias, stride=stride, padding=padding, dilation=dilation, mask=mask
    )
    ref = _reference_deform_conv2d(
        inp, offset, weight, bias, stride=stride, padding=padding, dilation=dilation, mask=mask
    )
    assert out.shape == ref.shape
    assert tp.allclose(out, ref, atol=1e-4, rtol=1e-4)


def test_dispatch_cache_invalidation():
    x = tp.ones(2, 4, device="cpu")
    orig = ops_mega.resolve_mega_op("rms_norm", tensor=x)
    called: list[int] = []

    def custom_cpu_rms(inp, weight=None, eps=1e-6, *, normalized_shape=None):
        del weight, eps, normalized_shape
        called.append(1)
        return inp * 3.0

    ops_mega.register_mega_op("rms_norm", "cpu", custom_cpu_rms, priority=50)
    try:
        assert ops_mega.resolve_mega_op("rms_norm", tensor=x) is custom_cpu_rms
        out = ops_mega.rms_norm(x)
        assert called == [1]
        assert tp.allclose(out, tp.full((2, 4), 3.0))
    finally:
        assert ops_mega.unregister_mega_op("rms_norm", "cpu") is True
    assert ops_mega.resolve_mega_op("rms_norm", tensor=x) is orig
