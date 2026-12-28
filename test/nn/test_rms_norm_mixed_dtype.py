"""Tests for RMSNorm autocast promotion and mixed-dtype weights on CUDA and CPU."""

import pytest
import tensorplay as tp
import tensorplay.nn as nn


def _rms_norm_ref(x, weight, eps):
    xf = x.float()
    rstd = tp.rsqrt(xf.pow(2).mean(-1, keepdim=True) + eps)
    y = xf * rstd
    if weight is not None:
        y = y * weight.float()
    return y


@pytest.mark.skipif(not tp.cuda.is_available(), reason="CUDA required")
@pytest.mark.parametrize("amp_dtype", [tp.bfloat16, tp.float16])
@pytest.mark.parametrize("shape", [(4, 64, 6, 32), (8, 30), (16, 128)])
def test_cuda_rms_norm_autocast_fp32_fwd_bwd(amp_dtype, shape):
    tp.manual_seed(0)
    dim = shape[-1]
    x_base = tp.randn(*shape, device="cuda", dtype=amp_dtype)
    rn = nn.RMSNorm(dim, eps=1e-6).cuda()
    with tp.no_grad():
        rn.weight.copy_(tp.randn(dim, device="cuda", dtype=tp.float32))
    go = tp.randn(*shape, device="cuda", dtype=tp.float32)

    # Training (requires_grad -> _fused_rms_norm) under CUDA autocast -> fp32 output.
    x = x_base.clone().requires_grad_(True)
    with tp.amp.autocast("cuda", dtype=amp_dtype):
        y = rn(x)
    assert y.dtype == tp.float32
    y.backward(go)
    assert x.grad.dtype == amp_dtype
    assert rn.weight.grad.dtype == tp.float32

    x_ref = x_base.clone().requires_grad_(True)
    w_ref = rn.weight.detach().clone().requires_grad_(True)
    y_ref = _rms_norm_ref(x_ref, w_ref, 1e-6)
    y_ref.backward(go)

    assert (y.detach() - y_ref.detach()).abs().max().item() < 1e-4
    assert (x.grad.float() - x_ref.grad.float()).abs().max().item() < 5e-2
    assert (rn.weight.grad - w_ref.grad).abs().max().item() < 1e-2

    # Inference (no_grad -> rms_norm) under CUDA autocast -> fp32 output.
    with tp.no_grad(), tp.amp.autocast("cuda", dtype=amp_dtype):
        y_eval = rn(x_base)
    assert y_eval.dtype == tp.float32
    assert (y_eval - y_ref.detach()).abs().max().item() < 1e-4


@pytest.mark.skipif(not tp.cuda.is_available(), reason="CUDA required")
@pytest.mark.parametrize("in_dtype", [tp.bfloat16, tp.float16])
@pytest.mark.parametrize("width", [30, 32, 64])
def test_cuda_rms_norm_mixed_weight_dtype_without_autocast(in_dtype, width):
    tp.manual_seed(7)
    x_base = tp.randn(8, 12, width, device="cuda", dtype=in_dtype)
    rn = nn.RMSNorm(width, eps=1e-6).cuda()
    with tp.no_grad():
        rn.weight.copy_(tp.randn(width, device="cuda", dtype=tp.float32))
    go = tp.randn(8, 12, width, device="cuda", dtype=in_dtype)

    x = x_base.clone().requires_grad_(True)
    y = rn(x)
    assert y.dtype == in_dtype
    y.backward(go)
    assert x.grad.dtype == in_dtype
    assert rn.weight.grad.dtype == tp.float32

    x_ref = x_base.clone().requires_grad_(True)
    w_ref = rn.weight.detach().clone().requires_grad_(True)
    y_ref = _rms_norm_ref(x_ref, w_ref, 1e-6).to(in_dtype)
    y_ref.backward(go)

    tol = 2e-2 if in_dtype == tp.bfloat16 else 5e-3
    assert (y.detach().float() - y_ref.detach().float()).abs().max().item() < tol
    assert (x.grad.float() - x_ref.grad.float()).abs().max().item() < tol * 4
    assert (rn.weight.grad - w_ref.grad).abs().max().item() < tol * 8


@pytest.mark.parametrize("in_dtype", [tp.bfloat16, tp.float16])
def test_cpu_rms_norm_mixed_weight_dtype(in_dtype):
    tp.manual_seed(3)
    x_base = tp.randn(4, 16, device="cpu", dtype=in_dtype)
    rn = nn.RMSNorm(16, eps=1e-6)
    with tp.no_grad():
        rn.weight.copy_(tp.randn(16, device="cpu", dtype=tp.float32))
    go = tp.randn(4, 16, device="cpu", dtype=in_dtype)

    x = x_base.clone().requires_grad_(True)
    y = rn(x)
    assert y.dtype == in_dtype
    y.backward(go)
    assert x.grad.dtype == in_dtype
    assert rn.weight.grad.dtype == tp.float32

    x_ref = x_base.clone().requires_grad_(True)
    w_ref = rn.weight.detach().clone().requires_grad_(True)
    y_ref = _rms_norm_ref(x_ref, w_ref, 1e-6).to(in_dtype)
    y_ref.backward(go)

    tol = 2e-2 if in_dtype == tp.bfloat16 else 5e-3
    assert (y.detach().float() - y_ref.detach().float()).abs().max().item() < tol
    assert (x.grad.float() - x_ref.grad.float()).abs().max().item() < tol * 4
    assert (rn.weight.grad - w_ref.grad).abs().max().item() < tol * 8
