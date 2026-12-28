"""Unit tests for fused weight_norm, conv_transpose1d CUDA AMP, and CUDA BiLSTM."""

import pytest

import tensorplay as tp
import tensorplay.nn as nn


def _reference_weight_norm(v: tp.Tensor, g: tp.Tensor, dim: int) -> tp.Tensor:
    if dim == -1:
        norm = v.float().norm(2).to(v.dtype)
        return v * (g / norm)
    axes = [d for d in range(v.dim()) if d != dim]
    norm = v.float().norm(2, dim=axes, keepdim=True).to(v.dtype)
    return v * (g / norm)


@pytest.mark.parametrize("device", ["cpu", "cuda"])
@pytest.mark.parametrize("dim", [0, 2, -1])
@pytest.mark.parametrize("dtype", [tp.float32, tp.float64, tp.bfloat16])
def test_weight_norm_forward_backward_accuracy(device, dim, dtype):
    if device == "cuda" and not tp.cuda.is_available():
        pytest.skip("CUDA required")
    tp.manual_seed(17)
    v0 = tp.randn(19, 11, 7, device=device, dtype=dtype)
    if dim == -1:
        g_shape = ()
    else:
        g_shape = tuple(v0.size(d) if d == dim else 1 for d in range(v0.dim()))
    g0 = tp.rand(g_shape, device=device, dtype=dtype) + 0.5
    grad_w = tp.randn_like(v0)

    v = v0.clone().detach().requires_grad_(True)
    g = g0.clone().detach().requires_grad_(True)
    w = tp._C._weight_norm(v, g, dim)
    w.backward(grad_w)

    v_ref = v0.clone().detach().requires_grad_(True)
    g_ref = g0.clone().detach().requires_grad_(True)
    w_ref = _reference_weight_norm(v_ref, g_ref, dim)
    w_ref.backward(grad_w)

    tol = 1e-5 if dtype in (tp.float32, tp.float64) else 5e-2
    assert float((w.float() - w_ref.float()).abs().max().item()) <= tol
    assert float((v.grad.float() - v_ref.grad.float()).abs().max().item()) <= tol
    assert float((g.grad.float() - g_ref.grad.float()).abs().max().item()) <= tol


@pytest.mark.parametrize("device", ["cpu", "cuda"])
@pytest.mark.parametrize("dim", [0, 2])
def test_weight_norm_second_order_autograd(device, dim):
    if device == "cuda" and not tp.cuda.is_available():
        pytest.skip("CUDA required")
    tp.manual_seed(23)
    v = tp.randn(8, 5, 6, device=device, dtype=tp.float64, requires_grad=True)
    g_shape = (8, 1, 1) if dim == 0 else (1, 1, 6)
    g = (tp.rand(g_shape, device=device, dtype=tp.float64) + 0.5).detach().requires_grad_(True)

    w = tp._C._weight_norm(v, g, dim)
    gv, gg = tp.autograd.grad((w * w).sum(), (v, g), create_graph=True)
    g2v, g2g = tp.autograd.grad(gv.sum() + gg.sum(), (v, g))

    v_ref = v.detach().clone().requires_grad_(True)
    g_ref = g.detach().clone().requires_grad_(True)
    w_ref = _reference_weight_norm(v_ref, g_ref, dim)
    gv_r, gg_r = tp.autograd.grad((w_ref * w_ref).sum(), (v_ref, g_ref), create_graph=True)
    g2v_r, g2g_r = tp.autograd.grad(gv_r.sum() + gg_r.sum(), (v_ref, g_ref))

    assert float((g2v - g2v_r).abs().max().item()) < 1e-6
    assert float((g2g - g2g_r).abs().max().item()) < 1e-6


@pytest.mark.parametrize("device", ["cpu", "cuda"])
def test_legacy_and_parametrized_weight_norm_match(device):
    if device == "cuda" and not tp.cuda.is_available():
        pytest.skip("CUDA required")
    tp.manual_seed(31)
    x = tp.randn(4, 16, 20, device=device)
    base = nn.Conv1d(16, 24, 3, padding=1).to(device)
    m_legacy = nn.Conv1d(16, 24, 3, padding=1).to(device)
    m_param = nn.Conv1d(16, 24, 3, padding=1).to(device)
    m_legacy.load_state_dict(base.state_dict())
    m_param.load_state_dict(base.state_dict())

    nn.utils.weight_norm(m_legacy)
    nn.utils.parametrizations.weight_norm(m_param)

    y_l = m_legacy(x)
    y_p = m_param(x)
    assert float((y_l - y_p).abs().max().item()) < 1e-5
    y_l.sum().backward()
    y_p.sum().backward()
    assert float((m_legacy.weight_v.grad - m_param.parametrizations.weight.original1.grad).abs().max().item()) < 1e-4
    assert float((m_legacy.weight_g.grad - m_param.parametrizations.weight.original0.grad).abs().max().item()) < 1e-4

    nn.utils.remove_weight_norm(m_legacy)
    assert not hasattr(m_legacy, "weight_v")
    assert hasattr(m_legacy, "weight")


@pytest.mark.skipif(not tp.cuda.is_available(), reason="CUDA required")
@pytest.mark.parametrize("amp_dtype", [tp.bfloat16, tp.float16])
def test_conv_transpose1d_cuda_autocast_fwd_bwd(amp_dtype):
    tp.manual_seed(41)
    c1 = nn.Conv1d(64, 64, 3, padding=1).cuda()
    ct = nn.ConvTranspose1d(64, 48, 4, stride=2, padding=1).cuda()
    x = tp.randn(4, 64, 32, device="cuda", requires_grad=True)

    with tp.amp.autocast("cuda", dtype=amp_dtype):
        h = c1(x)
        y = ct(h)
    assert y.dtype == amp_dtype
    y.float().sum().backward()
    assert x.grad is not None and bool(tp.isfinite(x.grad).all().item())
    assert ct.weight.grad is not None and bool(tp.isfinite(ct.weight.grad).all().item())
    assert ct.bias.grad is not None and bool(tp.isfinite(ct.bias.grad).all().item())


@pytest.mark.skipif(not tp.cuda.is_available(), reason="CUDA required")
@pytest.mark.parametrize("amp_dtype", [tp.bfloat16, tp.float16])
def test_cuda_bilstm_amp_fwd_bwd_finite_and_accurate(amp_dtype):
    tp.manual_seed(53)
    m_fp32 = nn.LSTM(64, 48, num_layers=2, batch_first=True, bidirectional=True).cuda()
    m_amp = nn.LSTM(64, 48, num_layers=2, batch_first=True, bidirectional=True).cuda()
    m_amp.load_state_dict(m_fp32.state_dict())

    x0 = tp.randn(4, 24, 64, device="cuda")
    x_ref = x0.clone().detach().requires_grad_(True)
    x_amp = x0.clone().detach().requires_grad_(True)

    y_ref, _ = m_fp32(x_ref)
    y_ref.sum().backward()

    with tp.amp.autocast("cuda", dtype=amp_dtype):
        y_amp, _ = m_amp(x_amp)
    assert y_amp.dtype == amp_dtype
    y_amp.float().sum().backward()

    assert float((y_amp.float() - y_ref).abs().max().item()) < 5e-2
    assert float((x_amp.grad.float() - x_ref.grad).abs().max().item()) < 5e-2
    for (n1, p1), (_, p2) in zip(m_fp32.named_parameters(), m_amp.named_parameters()):
        assert p2.grad is not None, f"missing grad for {n1}"
        assert bool(tp.isfinite(p2.grad).all().item())
