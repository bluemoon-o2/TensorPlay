"""Tests for convolution autocast/capture with optional bias and CUDA low-precision interpolation."""

from __future__ import annotations

import pytest
import tensorplay as tp
import tensorplay.nn as nn
import tensorplay.nn.functional as F


CUDA = pytest.mark.skipif(not tp.cuda.is_available(), reason="CUDA required")
DEVICES = ["cpu"] + (["cuda"] if tp.cuda.is_available() else [])


# ---------------------------------------------------------------------------
# Conv optional bias=None under autocast and Conv3d/ConvTranspose3d bias backward
# ---------------------------------------------------------------------------


@CUDA
def test_ops_conv_optional_bias_none_under_autocast():
    x1 = tp.randn(2, 16, 17, device="cuda")
    w1 = tp.randn(16, 1, 3, device="cuda")
    x2 = tp.randn(2, 4, 8, 8, device="cuda")
    w2 = tp.randn(4, 4, 3, 3, device="cuda")
    with tp.amp.autocast("cuda", dtype=tp.bfloat16):
        y1 = tp.ops.tp.conv1d.default(x1, w1, None, [1], [1], [1], 16)
        y1_ref = F.conv1d(x1, w1, None, stride=1, padding=1, dilation=1, groups=16)
        y2 = tp.ops.tp.conv2d.default(x2, w2, None, [1, 1], [1, 1], [1, 1], 1)
        y2_ref = F.conv2d(x2, w2, None, stride=1, padding=1, dilation=1, groups=1)
    assert y1.dtype == tp.bfloat16
    assert y2.dtype == tp.bfloat16
    assert float((y1.float() - y1_ref.float()).abs().max().item()) == 0.0
    assert float((y2.float() - y2_ref.float()).abs().max().item()) == 0.0


@CUDA
@pytest.mark.parametrize("dtype", [tp.bfloat16, tp.float16])
@pytest.mark.parametrize("transposed", [False, True])
def test_cuda_conv3d_bias_backward_autocast(dtype, transposed):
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
# conv_transpose3d / conv_transpose1d / conv_tbc capture with bias=None
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("device", DEVICES)
def test_conv_transpose3d_nobias_compile_and_export(device):
    tp.manual_seed(0)
    m = nn.ConvTranspose3d(4, 4, kernel_size=2, stride=2, bias=False).to(device).eval()
    x = tp.randn(1, 4, 4, 4, 4, device=device)

    ref = m(x)

    cm = tp.compile(m)
    out_compile = cm(x)
    assert float((out_compile - ref).abs().max().item()) <= 1e-5

    ep = tp.export.export(m, (x,))
    out_export = ep.module()(x)
    assert float((out_export - ref).abs().max().item()) == 0.0


@pytest.mark.parametrize("device", DEVICES)
def test_conv_transpose3d_nobias_compile_train(device):
    tp.manual_seed(1)
    m_ref = nn.ConvTranspose3d(4, 4, kernel_size=2, stride=2, bias=False).to(device)
    m_cmp = nn.ConvTranspose3d(4, 4, kernel_size=2, stride=2, bias=False).to(device)
    m_cmp.load_state_dict(m_ref.state_dict())

    x_ref = tp.randn(2, 4, 4, 4, 4, device=device, requires_grad=True)
    x_cmp = x_ref.detach().clone().requires_grad_(True)

    y_ref = m_ref(x_ref)
    y_ref.sum().backward()

    y_cmp = tp.compile(m_cmp)(x_cmp)
    y_cmp.sum().backward()

    assert float((y_cmp - y_ref).abs().max().item()) <= 1e-5
    assert float((x_cmp.grad - x_ref.grad).abs().max().item()) <= 1e-5
    assert float((m_cmp.weight.grad - m_ref.weight.grad).abs().max().item()) <= 1e-4


@pytest.mark.parametrize("device", DEVICES)
def test_conv_transpose1d_nobias_compile_and_export(device):
    tp.manual_seed(2)
    m = nn.ConvTranspose1d(4, 6, kernel_size=3, stride=2, padding=1, bias=False).to(device).eval()
    x = tp.randn(2, 4, 8, device=device)

    ref = m(x)
    out_compile = tp.compile(m)(x)
    assert float((out_compile - ref).abs().max().item()) <= 1e-5

    ep = tp.export.export(m, (x,))
    out_export = ep.module()(x)
    assert float((out_export - ref).abs().max().item()) == 0.0


@pytest.mark.parametrize("device", DEVICES)
def test_conv_tbc_nobias_compile_and_export(device):
    tp.manual_seed(3)

    class ConvTBCMod(nn.Module):
        def __init__(self):
            super().__init__()
            self.weight = nn.Parameter(tp.randn(3, 4, 5))

        def forward(self, x):
            return F.conv_tbc(x, self.weight, None, 1)

    m = ConvTBCMod().to(device).eval()
    x = tp.randn(6, 2, 4, device=device)

    ref = m(x)
    out_compile = tp.compile(m)(x)
    assert float((out_compile - ref).abs().max().item()) <= 1e-5

    ep = tp.export.export(m, (x,))
    out_export = ep.module()(x)
    assert float((out_export - ref).abs().max().item()) == 0.0


# ---------------------------------------------------------------------------
# Direct CUDA BF16 / FP16 F.interpolate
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
def test_cuda_interpolate_bf16_fp16(dtype, align_corners, shape, size, mode, antialias):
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
