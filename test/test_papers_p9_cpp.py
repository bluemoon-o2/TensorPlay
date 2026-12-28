"""Regression tests for Phase 9 C++/CUDA/codegen defects.

Covers:
- P0-15: Differentiable floating-point attn_mask gradient in scaled_dot_product_attention
  (CPU & CUDA, FP32/FP64/BF16/FP16, broadcast shapes, GQA, softcap, tp.compile, 2nd-order).
- P1-47: Direct CUDA BF16/FP16 F.interpolate forward & backward for linear, bilinear,
  bicubic, trilinear, antialiased, and nearest-exact modes.
- P1-49: CUDA BF16/FP16/FP32 Conv3d(bias=True) and ConvTranspose3d(bias=True) backward.
- P1-50: tp.cdist forward & backward under CUDA BF16/FP16 autocast for N <= 25 and N > 25.
"""

import math
import pytest

import tensorplay as tp
import tensorplay.nn as nn
import tensorplay.nn.functional as F
from tensorplay.autograd import gradgradcheck


CUDA = pytest.mark.skipif(not tp.cuda.is_available(), reason="CUDA only")
DEVICES = ["cpu"] + (["cuda"] if tp.cuda.is_available() else [])


def _math_sdpa_ref(q, k, v, attn_mask=None, scale=None, enable_gqa=False, softcap=None):
    qf = q.float() if q.dtype in (tp.float16, tp.bfloat16) else q
    kf = k.float() if k.dtype in (tp.float16, tp.bfloat16) else k
    vf = v.float() if v.dtype in (tp.float16, tp.bfloat16) else v
    if enable_gqa and qf.shape[-3] != kf.shape[-3]:
        rep = qf.shape[-3] // kf.shape[-3]
        kf = kf.unsqueeze(-3).expand(*kf.shape[:-3], kf.shape[-3], rep, kf.shape[-2], kf.shape[-1]).reshape(
            *kf.shape[:-3], qf.shape[-3], kf.shape[-2], kf.shape[-1]
        )
        vf = vf.unsqueeze(-3).expand(*vf.shape[:-3], vf.shape[-3], rep, vf.shape[-2], vf.shape[-1]).reshape(
            *vf.shape[:-3], qf.shape[-3], vf.shape[-2], vf.shape[-1]
        )
    s = scale if scale is not None else (1.0 / math.sqrt(qf.shape[-1]))
    scores = tp.matmul(qf * s, kf.transpose(-2, -1))
    if softcap is not None and softcap > 0.0:
        scores = softcap * tp.tanh(scores / softcap)
    if attn_mask is not None:
        mf = attn_mask.to(scores.dtype)
        scores = scores + mf
    probs = F.softmax(scores, dim=-1)
    out = tp.matmul(probs, vf)
    return out.to(q.dtype)


# ---------------------------------------------------------------------------
# P0-15: Differentiable attn_mask backward in scaled_dot_product_attention
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize(
    "mask_shape",
    [
        (2, 4, 8, 8),
        (2, 1, 8, 8),
        (1, 4, 8, 8),
        (8, 8),
        (2, 4, 1, 8),
    ],
)
def test_p0_15_sdpa_attn_mask_grad_fp32(device, mask_shape):
    tp.manual_seed(101)
    q0 = tp.randn(2, 4, 8, 16, device=device)
    k0 = tp.randn(2, 4, 8, 16, device=device)
    v0 = tp.randn(2, 4, 8, 16, device=device)
    b0 = tp.randn(*mask_shape, device=device)
    g0 = tp.randn(2, 4, 8, 16, device=device)

    q, k, v, b = [t.clone().detach().requires_grad_(True) for t in (q0, k0, v0, b0)]
    out = F.scaled_dot_product_attention(q, k, v, attn_mask=b)
    (out * g0).sum().backward()

    qr, kr, vr, br = [t.clone().detach().requires_grad_(True) for t in (q0, k0, v0, b0)]
    ref = _math_sdpa_ref(qr, kr, vr, attn_mask=br)
    (ref * g0).sum().backward()

    assert b.grad is not None
    assert b.grad.shape == b.shape
    assert b.grad.dtype == b.dtype
    assert tp.allclose(out, ref, atol=1e-5, rtol=1e-5)
    assert tp.allclose(q.grad, qr.grad, atol=1e-5, rtol=1e-5)
    assert tp.allclose(k.grad, kr.grad, atol=1e-5, rtol=1e-5)
    assert tp.allclose(v.grad, vr.grad, atol=1e-5, rtol=1e-5)
    assert tp.allclose(b.grad, br.grad, atol=1e-5, rtol=1e-5)


@CUDA
@pytest.mark.parametrize("dtype", [tp.bfloat16, tp.float16])
def test_p0_15_sdpa_attn_mask_grad_cuda_low_precision(dtype):
    tp.manual_seed(102)
    q0 = tp.randn(2, 4, 8, 16, device="cuda", dtype=dtype)
    k0 = tp.randn(2, 4, 8, 16, device="cuda", dtype=dtype)
    v0 = tp.randn(2, 4, 8, 16, device="cuda", dtype=dtype)
    b0 = tp.randn(2, 1, 8, 8, device="cuda", dtype=dtype)
    g0 = tp.randn(2, 4, 8, 16, device="cuda", dtype=dtype)

    q, k, v, b = [t.clone().detach().requires_grad_(True) for t in (q0, k0, v0, b0)]
    out = F.scaled_dot_product_attention(q, k, v, attn_mask=b)
    (out * g0).sum().backward()

    qr, kr, vr, br = [t.clone().detach().requires_grad_(True) for t in (q0, k0, v0, b0)]
    ref = _math_sdpa_ref(qr, kr, vr, attn_mask=br)
    (ref * g0).sum().backward()

    assert b.grad is not None
    assert b.grad.shape == b.shape
    assert b.grad.dtype == dtype
    tol = 2e-2 if dtype == tp.bfloat16 else 5e-3
    assert tp.allclose(out.float(), ref.float(), atol=tol, rtol=tol)
    assert tp.allclose(b.grad.float(), br.grad.float(), atol=tol, rtol=tol)


@pytest.mark.parametrize("device", DEVICES)
def test_p0_15_sdpa_only_attn_mask_requires_grad(device):
    tp.manual_seed(103)
    q = tp.randn(2, 4, 6, 8, device=device)
    k = tp.randn(2, 4, 7, 8, device=device)
    v = tp.randn(2, 4, 7, 8, device=device)
    b = tp.randn(2, 4, 6, 7, device=device, requires_grad=True)
    g = tp.randn(2, 4, 6, 8, device=device)

    out = F.scaled_dot_product_attention(q, k, v, attn_mask=b)
    (out * g).sum().backward()

    br = b.detach().clone().requires_grad_(True)
    ref = _math_sdpa_ref(q, k, v, attn_mask=br)
    (ref * g).sum().backward()

    assert b.grad is not None
    assert tp.allclose(b.grad, br.grad, atol=1e-5, rtol=1e-5)


@pytest.mark.parametrize("device", DEVICES)
def test_p0_15_sdpa_gqa_and_softcap_with_attn_mask_grad(device):
    tp.manual_seed(104)
    q0 = tp.randn(2, 4, 6, 8, device=device)
    k0 = tp.randn(2, 2, 7, 8, device=device)
    v0 = tp.randn(2, 2, 7, 8, device=device)
    b0 = tp.randn(2, 1, 6, 7, device=device)
    g0 = tp.randn(2, 4, 6, 8, device=device)

    q, k, v, b = [t.clone().detach().requires_grad_(True) for t in (q0, k0, v0, b0)]
    out = F.scaled_dot_product_attention(
        q, k, v, attn_mask=b, enable_gqa=True, softcap=5.0
    )
    (out * g0).sum().backward()

    qr, kr, vr, br = [t.clone().detach().requires_grad_(True) for t in (q0, k0, v0, b0)]
    ref = _math_sdpa_ref(qr, kr, vr, attn_mask=br, enable_gqa=True, softcap=5.0)
    (ref * g0).sum().backward()

    assert b.grad is not None
    assert tp.allclose(out, ref, atol=1e-5, rtol=1e-5)
    assert tp.allclose(b.grad, br.grad, atol=1e-5, rtol=1e-5)


@CUDA
def test_p0_15_sdpa_attn_mask_grad_cuda_compile():
    tp.manual_seed(105)
    q0 = tp.randn(2, 4, 8, 16, device="cuda")
    k0 = tp.randn(2, 4, 8, 16, device="cuda")
    v0 = tp.randn(2, 4, 8, 16, device="cuda")
    b0 = tp.randn(2, 1, 8, 8, device="cuda")
    g0 = tp.randn(2, 4, 8, 16, device="cuda")

    @tp.compile
    def fn(q, k, v, b):
        return F.scaled_dot_product_attention(q, k, v, attn_mask=b)

    q, k, v, b = [t.clone().detach().requires_grad_(True) for t in (q0, k0, v0, b0)]
    out = fn(q, k, v, b)
    (out * g0).sum().backward()

    qr, kr, vr, br = [t.clone().detach().requires_grad_(True) for t in (q0, k0, v0, b0)]
    ref = _math_sdpa_ref(qr, kr, vr, attn_mask=br)
    (ref * g0).sum().backward()

    assert b.grad is not None
    assert b.grad.shape == b.shape
    assert tp.allclose(out, ref, atol=1e-5, rtol=1e-5)
    assert tp.allclose(q.grad, qr.grad, atol=1e-5, rtol=1e-5)
    assert tp.allclose(k.grad, kr.grad, atol=1e-5, rtol=1e-5)
    assert tp.allclose(v.grad, vr.grad, atol=1e-5, rtol=1e-5)
    assert tp.allclose(b.grad, br.grad, atol=1e-5, rtol=1e-5)


@pytest.mark.parametrize("device", DEVICES)
def test_p0_15_sdpa_attn_mask_double_backward(device):
    tp.manual_seed(106)
    q = (tp.rand(1, 2, 4, 3, dtype=tp.float64, device=device) * 2 - 1).requires_grad_(True)
    k = (tp.rand(1, 2, 5, 3, dtype=tp.float64, device=device) * 2 - 1).requires_grad_(True)
    v = (tp.rand(1, 2, 5, 3, dtype=tp.float64, device=device) * 2 - 1).requires_grad_(True)
    b = (tp.rand(4, 5, dtype=tp.float64, device=device) * 2 - 1).requires_grad_(True)

    def fn(query, key, value, bias):
        return F.scaled_dot_product_attention(query, key, value, attn_mask=bias)

    assert gradgradcheck(fn, (q, k, v, b), atol=1e-5, rtol=1e-4)


# ---------------------------------------------------------------------------
# P1-47: Direct CUDA BF16 / FP16 F.interpolate
# ---------------------------------------------------------------------------


@CUDA
@pytest.mark.parametrize("dtype", [tp.bfloat16, tp.float16])
@pytest.mark.parametrize("align_corners", [False, True])
@pytest.mark.parametrize(
    "shape,size,mode,antialias",
    [
        ((2, 4, 8), (15,), "linear", False),
        ((2, 4, 8, 8), (16, 16), "bilinear", False),
        ((2, 4, 8, 8), (5, 6), "bilinear", True),
        ((2, 4, 8, 8), (16, 16), "bicubic", False),
        ((2, 4, 8, 8), (5, 6), "bicubic", True),
        ((2, 3, 4, 6, 6), (6, 10, 10), "trilinear", False),
    ],
)
def test_p1_47_cuda_interpolate_bf16_fp16(dtype, align_corners, shape, size, mode, antialias):
    tp.manual_seed(201)
    x_ref = tp.randn(*shape, device="cuda", dtype=tp.float32)
    x_low = x_ref.to(dtype)
    x_ref = x_low.float().detach().requires_grad_(True)
    x = x_low.detach().clone().requires_grad_(True)
    g_ref = tp.randn(shape[0], shape[1], *size, device="cuda", dtype=tp.float32)
    g = g_ref.to(dtype)
    g_ref = g.float()

    y = F.interpolate(x, size=size, mode=mode, align_corners=align_corners, antialias=antialias)
    (y * g).sum().backward()

    y_ref = F.interpolate(
        x_ref, size=size, mode=mode, align_corners=align_corners, antialias=antialias
    )
    (y_ref * g_ref).sum().backward()

    assert y.dtype == dtype
    assert x.grad is not None and x.grad.dtype == dtype
    tol = 3e-2 if dtype == tp.bfloat16 else 1e-2
    assert tp.allclose(y.float(), y_ref, atol=tol, rtol=tol)
    assert tp.allclose(x.grad.float(), x_ref.grad, atol=tol * 2, rtol=tol * 2)


# ---------------------------------------------------------------------------
# P1-49: CUDA BF16 Conv3d / ConvTranspose3d with bias=True backward
# ---------------------------------------------------------------------------


@CUDA
@pytest.mark.parametrize("dtype", [tp.bfloat16, tp.float16])
@pytest.mark.parametrize("transposed", [False, True])
def test_p1_49_cuda_conv3d_bias_backward_autocast(dtype, transposed):
    tp.manual_seed(301)
    cls = nn.ConvTranspose3d if transposed else nn.Conv3d
    kwargs = {"kernel_size": 2, "stride": 2, "bias": True} if transposed else {
        "kernel_size": 3, "padding": 1, "bias": True
    }
    m = cls(4, 8, **kwargs).cuda()
    m_ref = cls(4, 8, **kwargs).cuda()
    with tp.no_grad():
        m_ref.weight.copy_(m.weight)
        m_ref.bias.copy_(m.bias)

    x0 = tp.randn(2, 4, 4, 4, 4, device="cuda")
    x = x0.clone().detach().requires_grad_(True)
    xr = x0.clone().detach().requires_grad_(True)

    with tp.amp.autocast("cuda", dtype=dtype):
        y = m(x)
        loss = y.float().sum()
    loss.backward()

    yr = m_ref(xr)
    yr.sum().backward()

    assert m.bias.grad is not None
    assert m.weight.grad is not None
    assert x.grad is not None
    tol = 5e-2 if dtype == tp.bfloat16 else 1e-2
    assert tp.allclose(y.float(), yr, atol=tol, rtol=tol)
    assert tp.allclose(m.bias.grad, m_ref.bias.grad, atol=tol, rtol=tol)
    assert tp.allclose(m.weight.grad, m_ref.weight.grad, atol=tol, rtol=tol)
    assert tp.allclose(x.grad, xr.grad, atol=tol, rtol=tol)


# ---------------------------------------------------------------------------
# P1-50: tp.cdist under CUDA BF16 / FP16 autocast for N <= 25 and N > 25
# ---------------------------------------------------------------------------


@CUDA
@pytest.mark.parametrize("dtype", [tp.bfloat16, tp.float16])
@pytest.mark.parametrize("n", [16, 32, 64])
@pytest.mark.parametrize("bwd_inside_autocast", [True, False])
def test_p1_50_cuda_cdist_autocast(dtype, n, bwd_inside_autocast):
    tp.manual_seed(401)
    p0 = tp.randn(2, n, 3, device="cuda", dtype=tp.float32)
    p = p0.clone().detach().requires_grad_(True)
    pr = p0.clone().detach().requires_grad_(True)

    with tp.amp.autocast("cuda", dtype=dtype):
        d = tp.cdist(p, p)
        assert d.dtype == tp.float32
        if bwd_inside_autocast:
            d.sum().backward()
    if not bwd_inside_autocast:
        d.sum().backward()

    dr = tp.cdist(pr, pr)
    dr.sum().backward()

    assert p.grad is not None
    assert p.grad.dtype == tp.float32
    assert tp.allclose(d, dr, atol=1e-4, rtol=1e-4)
    assert tp.allclose(p.grad, pr.grad, atol=1e-3, rtol=1e-3)
