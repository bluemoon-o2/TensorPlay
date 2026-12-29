"""Tests for dynamic shape propagation, autocast cache isolation, and backward buffer writes."""

from __future__ import annotations

import warnings

import pytest

import tensorplay as tp
import tensorplay.nn as nn


class _RmsNormRopeBlock(nn.Module):
    def __init__(self, vocab: int = 64, dim: int = 64, heads: int = 2) -> None:
        super().__init__()
        self.emb = nn.Embedding(vocab, dim)
        self.norm = nn.RMSNorm(dim)
        self.lin = nn.Linear(dim, dim, bias=False)
        self.heads = heads
        self.head_dim = dim // heads

    def forward(self, ids: tp.Tensor) -> tp.Tensor:
        x = self.emb(ids)
        b, t, _ = x.shape
        q = self.lin(self.norm(x)).reshape(b, t, self.heads, self.head_dim).transpose(1, 2)
        half = q.shape[-1] // 2
        return q[..., :half] + q[..., half:]


class _DataDependentFallbackModule(nn.Module):
    def __init__(self, dim: int = 32) -> None:
        super().__init__()
        self.lin = nn.Linear(dim, dim, bias=False)

    def forward(self, x: tp.Tensor, mask: tp.Tensor) -> tp.Tensor:
        selected = x[mask]
        y = self.lin(selected)
        count = y.shape[0]
        return y[:count]


class _BufferMutatingFn(tp.autograd.Function):
    @staticmethod
    def forward(ctx, x: tp.Tensor, w: tp.Tensor, buf_x: tp.Tensor, buf_dy: tp.Tensor) -> tp.Tensor:
        x2 = x.reshape(-1, x.shape[-1])
        buf_x.copy_(x2.detach().float().abs().amax().reshape(1))
        ctx.save_for_backward(x2, w, buf_dy)
        ctx.orig_shape = tuple(x.shape)
        return (x2 @ w.t()).reshape(*ctx.orig_shape[:-1], w.shape[0])

    @staticmethod
    def backward(ctx, dy: tp.Tensor):
        x2, w, buf_dy = ctx.saved_tensors
        dy2 = dy.reshape(-1, dy.shape[-1])
        buf_dy.copy_(dy2.detach().float().abs().amax().reshape(1))
        dx = (dy2 @ w).reshape(ctx.orig_shape)
        dw = dy2.t() @ x2
        return dx, dw, None, None


class _BufferMutatingModule(nn.Module):
    def __init__(self, dim: int = 32) -> None:
        super().__init__()
        self.w = nn.Parameter(tp.randn(dim, dim) * 0.05)
        self.register_buffer("buf_x", tp.ones(1))
        self.register_buffer("buf_dy", tp.ones(1))

    def forward(self, x: tp.Tensor) -> tp.Tensor:
        return _BufferMutatingFn.apply(x, self.w, self.buf_x, self.buf_dy)


@pytest.mark.skipif(not tp.cuda.is_available(), reason="CUDA required")
def test_dynamic_compile_rmsnorm_preserves_static_head_dim():
    model = _RmsNormRopeBlock().cuda()
    compiled = tp.compile(model, dynamic=True, mode="default")
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        for b, t in [(4, 16), (2, 24), (3, 12)]:
            model.zero_grad(set_to_none=True)
            ids = tp.randint(0, 64, (b, t), device="cuda", dtype=tp.int64)
            with tp.amp.autocast("cuda", dtype=tp.bfloat16, cache_enabled=True):
                out = compiled(ids)
            out.float().sum().backward()
            assert model.lin.weight.grad is not None
            assert float(model.lin.weight.grad.abs().max().item()) > 0.0
    data_warnings = [w for w in caught if "data-decided" in str(w.message)]
    assert data_warnings == []
    assert len(compiled._tensorplay_cache) == 1


@pytest.mark.skipif(not tp.cuda.is_available(), reason="CUDA required")
def test_compile_autocast_cache_isolation_on_fallback():
    model_cached = _DataDependentFallbackModule().cuda()
    model_uncached = _DataDependentFallbackModule().cuda()
    model_uncached.load_state_dict(model_cached.state_dict())

    compiled_cached = tp.compile(model_cached, dynamic=True, mode="default")
    compiled_uncached = tp.compile(model_uncached, dynamic=True, mode="default")

    x = tp.randn(8, 32, device="cuda")
    mask = tp.tensor([True, False, True, True, False, True, False, True], device="cuda")

    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        xc = x.clone().requires_grad_(True)
        with tp.amp.autocast("cuda", dtype=tp.bfloat16, cache_enabled=True):
            yc = compiled_cached(xc, mask)
        yc.float().sum().backward()

        xu = x.clone().requires_grad_(True)
        with tp.amp.autocast("cuda", dtype=tp.bfloat16, cache_enabled=False):
            yu = compiled_uncached(xu, mask)
        yu.float().sum().backward()

    assert model_cached.lin.weight.grad is not None
    assert model_uncached.lin.weight.grad is not None
    assert (model_cached.lin.weight.grad - model_uncached.lin.weight.grad).abs().max().item() < 1e-4


@pytest.mark.parametrize("device", ["cpu", "cuda"])
def test_aot_backward_buffer_mutation(device: str):
    if device == "cuda" and not tp.cuda.is_available():
        pytest.skip("CUDA required")
    modes = ("default", "reduce-overhead") if device == "cuda" else ("default",)
    for mode in modes:
        eager = _BufferMutatingModule().to(device)
        comp_mod = _BufferMutatingModule().to(device)
        comp_mod.load_state_dict(eager.state_dict())
        compiled = tp.compile(comp_mod, mode=mode)
        for step in range(3):
            x = tp.randn(2, 8, 32, device=device) * (step + 1.5)
            xe = x.clone().requires_grad_(True)
            xc = x.clone().requires_grad_(True)
            eager.zero_grad(set_to_none=True)
            comp_mod.zero_grad(set_to_none=True)

            ye = eager(xe)
            (ye * (step + 1.0)).sum().backward()

            yc = compiled(xc)
            (yc * (step + 1.0)).sum().backward()

            assert (ye - yc).abs().max().item() < 1e-4
            assert (xe.grad - xc.grad).abs().max().item() < 1e-4
            assert (eager.w.grad - comp_mod.w.grad).abs().max().item() < 1e-4
            assert (eager.buf_x - comp_mod.buf_x).abs().max().item() < 1e-5
            assert (eager.buf_dy - comp_mod.buf_dy).abs().max().item() < 1e-5
