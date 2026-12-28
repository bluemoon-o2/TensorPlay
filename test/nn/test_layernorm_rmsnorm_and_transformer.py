"""Tests for LayerNorm mixed-dtype/autocast, RMSNorm compilation, and masked TransformerEncoder tracing."""

from __future__ import annotations

import pytest
import tensorplay as tp
import tensorplay.nn as nn
import tensorplay.nn.functional as F


HAS_CUDA = tp.cuda.is_available()
requires_cuda = pytest.mark.skipif(not HAS_CUDA, reason="CUDA not available")
DEVICES = ["cpu"] + (["cuda"] if HAS_CUDA else [])


def _cosine_similarity(a: tp.Tensor, b: tp.Tensor) -> float:
    af = a.detach().float().reshape(-1)
    bf = b.detach().float().reshape(-1)
    denom = float(af.norm().item()) * float(bf.norm().item())
    if denom == 0.0:
        return 1.0 if float((af - bf).abs().max().item()) == 0.0 else 0.0
    return float((af * bf).sum().item()) / denom


# ---------------------------------------------------------------------------
# RMSNorm frozen-weight compile & complex .real proxy fallback
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("device", DEVICES)
def test_frozen_rmsnorm_lora_compile_preserves_autograd(device):
    """tp.compile on a frozen-RMSNorm LoRA module preserves autograd and exact grads."""

    class LoRANorm(nn.Module):
        def __init__(self):
            super().__init__()
            self.emb = nn.Embedding(32, 32)
            self.emb.weight.requires_grad_(False)
            self.a = nn.Parameter(tp.randn(4, 32) * 0.1)
            self.b = nn.Parameter(tp.randn(32, 4) * 0.1)
            self.norm_f = nn.RMSNorm(32)
            self.norm_f.weight.requires_grad_(False)

        def forward(self, ids):
            h = self.emb(ids)
            h = h + F.linear(F.linear(h, self.a), self.b)
            return self.norm_f(h)

    tp.manual_seed(0)
    mod = LoRANorm().to(device)
    ids = tp.randint(0, 32, (2, 8), device=device)

    y_eager = mod(ids)
    assert y_eager.requires_grad
    y_eager.pow(2).mean().backward()
    ga_ref = mod.a.grad.detach().clone()
    gb_ref = mod.b.grad.detach().clone()
    assert mod.emb.weight.grad is None
    assert mod.norm_f.weight.grad is None

    mod.zero_grad()
    compiled = tp.compile(mod)
    y_compiled = compiled(ids)
    assert y_compiled.requires_grad
    assert y_compiled.grad_fn is not None
    y_compiled.pow(2).mean().backward()

    assert tp.allclose(y_compiled.detach(), y_eager.detach(), atol=1e-5)
    assert mod.a.grad is not None and tp.allclose(mod.a.grad, ga_ref, atol=1e-5)
    assert mod.b.grad is not None and tp.allclose(mod.b.grad, gb_ref, atol=1e-5)
    assert mod.emb.weight.grad is None
    assert mod.norm_f.weight.grad is None

    with tp.no_grad():
        y_ng = tp.compile(mod)(ids)
        assert not y_ng.requires_grad
        assert tp.allclose(y_ng, y_eager.detach(), atol=1e-5)


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("affine", [True, False])
def test_rmsnorm_device_fallback_on_complex_real_proxy(device, affine):
    """RMSNorm compiles cleanly on .real views with and without affine weights."""

    class ComplexRealNorm(nn.Module):
        def __init__(self):
            super().__init__()
            self.norm = nn.RMSNorm(16, elementwise_affine=affine)

        def forward(self, x):
            return self.norm(tp.complex(x, x).real)

    mod = ComplexRealNorm().to(device)
    x = tp.randn(2, 8, 16, device=device, requires_grad=True)
    y_ref = mod(x.detach())

    compiled = tp.compile(mod)
    y = compiled(x)
    assert tp.allclose(y.detach(), y_ref, atol=1e-5)
    y.sum().backward()
    assert x.grad is not None
    if affine:
        assert mod.norm.weight.grad is not None


# ---------------------------------------------------------------------------
# CUDA LayerNorm under amp.autocast and direct mixed-dtype calls
# ---------------------------------------------------------------------------


@requires_cuda
@pytest.mark.parametrize("amp_dtype", [tp.bfloat16, tp.float16])
def test_cuda_layernorm_autocast(amp_dtype):
    tp.manual_seed(123)
    x_f32 = tp.randn(2, 4, 128, device="cuda", dtype=tp.float32)
    x_lp = x_f32.to(amp_dtype).detach().requires_grad_(True)
    ln = nn.LayerNorm(128).to("cuda")
    ln_ref = nn.LayerNorm(128).to("cuda")
    ln_ref.weight.data.copy_(ln.weight.data)
    ln_ref.bias.data.copy_(ln.bias.data)

    with tp.amp.autocast("cuda", dtype=amp_dtype):
        y = ln(x_lp)
    assert y.dtype == tp.float32
    grad_y = tp.randn_like(y)
    y.backward(grad_y)

    x_ref = x_lp.detach().float().requires_grad_(True)
    y_ref = ln_ref(x_ref)
    y_ref.backward(grad_y)

    assert not bool(tp.isnan(y).any().item())
    assert not bool(tp.isnan(x_lp.grad).any().item())
    assert not bool(tp.isnan(ln.weight.grad).any().item())
    assert not bool(tp.isnan(ln.bias.grad).any().item())

    assert float((y - y_ref).abs().max().item()) < 1e-4
    assert _cosine_similarity(y, y_ref) > 0.99999
    assert _cosine_similarity(x_lp.grad, x_ref.grad) > 0.999
    assert _cosine_similarity(ln.weight.grad, ln_ref.weight.grad) > 0.9999
    assert _cosine_similarity(ln.bias.grad, ln_ref.bias.grad) > 0.9999


@requires_cuda
@pytest.mark.parametrize("in_dtype", [tp.bfloat16, tp.float16])
def test_cuda_layernorm_direct_mixed_dtype(in_dtype):
    tp.manual_seed(99)
    x = tp.randn(3, 5, 64, device="cuda", dtype=in_dtype).detach().requires_grad_(True)
    w = tp.ones(64, device="cuda", dtype=tp.float32, requires_grad=True)
    b = tp.zeros(64, device="cuda", dtype=tp.float32, requires_grad=True)

    y = F.layer_norm(x, (64,), w, b)
    assert y.dtype == in_dtype
    g = tp.randn_like(y)
    y.backward(g)

    x_ref = x.detach().float().requires_grad_(True)
    w_ref = w.detach().clone().requires_grad_(True)
    b_ref = b.detach().clone().requires_grad_(True)
    y_ref = F.layer_norm(x_ref, (64,), w_ref, b_ref)
    y_ref.backward(g.float())

    assert x.grad.dtype == in_dtype
    assert w.grad.dtype == tp.float32
    assert b.grad.dtype == tp.float32
    assert not bool(tp.isnan(y).any().item())
    assert not bool(tp.isnan(w.grad).any().item())
    assert not bool(tp.isnan(b.grad).any().item())
    assert _cosine_similarity(y, y_ref) > 0.999
    assert _cosine_similarity(x.grad, x_ref.grad) > 0.999
    assert _cosine_similarity(w.grad, w_ref.grad) > 0.999
    assert _cosine_similarity(b.grad, b_ref.grad) > 0.999


# ---------------------------------------------------------------------------
# _none_or_dtype and compiled masked TransformerEncoder
# ---------------------------------------------------------------------------


def test_none_or_dtype_accepts_tensor_and_rejects_invalid():
    assert F._none_or_dtype(None) is None
    t = tp.zeros(4, 4, dtype=tp.float32)
    assert F._none_or_dtype(t) == tp.float32
    with pytest.raises(RuntimeError, match="_none_or_dtype"):
        F._none_or_dtype(123)
    with pytest.raises(RuntimeError, match="_none_or_dtype"):
        F._none_or_dtype("invalid")


@pytest.mark.parametrize("device", DEVICES)
def test_compile_masked_transformer_encoder(device):
    tp.manual_seed(7)
    enc = nn.TransformerEncoder(
        nn.TransformerEncoderLayer(32, 4, 64, dropout=0.0, batch_first=True),
        num_layers=1,
    ).to(device)
    mask = tp.triu(tp.full((8, 8), float("-inf"), device=device), diagonal=1)
    x_eager = tp.randn(2, 8, 32, device=device, requires_grad=True)
    x_comp = x_eager.detach().clone().requires_grad_(True)

    y_eager = enc(x_eager, mask=mask)
    y_eager.sum().backward()

    compiled = tp.compile(lambda a: enc(a, mask=mask))
    y_comp = compiled(x_comp)
    y_comp.sum().backward()

    assert float((y_eager - y_comp).abs().max().item()) < 1e-4
    assert x_comp.grad is not None
    assert float((x_eager.grad - x_comp.grad).abs().max().item()) < 1e-3
