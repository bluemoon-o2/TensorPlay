"""Phase 9 Stax compiler regression tests (P1-48, P1-51, P1-55)."""

from __future__ import annotations

import warnings

import pytest
import sympy

import tensorplay as tp
import tensorplay.nn as nn
import tensorplay.nn.functional as F


CUDA_AVAILABLE = tp.cuda.is_available()
requires_cuda = pytest.mark.skipif(not CUDA_AVAILABLE, reason="CUDA is required")


def _stax_fallback_warnings(caught: list[warnings.WarningMessage]) -> list[str]:
    return [
        str(w.message)
        for w in caught
        if "Stax lowering failed" in str(w.message)
        or "falling back to the graph executor" in str(w.message)
    ]


# ---------------------------------------------------------------------------
# P1-48: Reduction._device_splits / _fixed_indexer on 0-D / scalar reads
# ---------------------------------------------------------------------------


def test_p1_48_fixed_indexer_returns_sympy_expr():
    """_fixed_indexer must return a sympy.Expr even for 0-D or size-1 layouts."""
    from tensorplay.compiler.backends.stax.ir import _fixed_indexer

    idx_0d = _fixed_indexer((), (), 0)
    res_0d = idx_0d([])
    assert isinstance(res_0d, sympy.Basic)
    assert res_0d == sympy.S.Zero

    idx_1d = _fixed_indexer((1,), (1,), 0)
    res_1d = idx_1d([sympy.Symbol("d0")])
    assert isinstance(res_1d, sympy.Basic)
    assert res_1d == sympy.S.Zero


@requires_cuda
def test_p1_48_spectral_norm_conv2d_compile_cuda():
    """spectral_norm(Conv2d) must compile natively in Stax with 0 fallback warnings."""
    tp.manual_seed(0)
    conv_e = nn.utils.parametrizations.spectral_norm(
        nn.Conv2d(3, 16, 4, stride=2, padding=1)
    ).cuda()
    conv_c = nn.utils.parametrizations.spectral_norm(
        nn.Conv2d(3, 16, 4, stride=2, padding=1)
    ).cuda()
    conv_c.load_state_dict(conv_e.state_dict())

    x_e = tp.randn(2, 3, 16, 16, device="cuda", requires_grad=True)
    x_c = x_e.detach().clone().requires_grad_(True)

    y_e = conv_e(x_e)
    y_e.sum().backward()

    with warnings.catch_warnings(record=True) as ws:
        warnings.simplefilter("always")
        compiled = tp.compile(conv_c)
        y_c = compiled(x_c)
        y_c.sum().backward()

    assert _stax_fallback_warnings(ws) == []
    assert float((y_e - y_c).abs().max().item()) < 1e-5
    assert float((x_e.grad - x_c.grad).abs().max().item()) < 1e-5


@requires_cuda
def test_p1_48_spectral_norm_linear_compile_cuda():
    """spectral_norm(Linear) must compile natively in Stax with 0 fallback warnings."""
    tp.manual_seed(1)
    lin_e = nn.utils.parametrizations.spectral_norm(nn.Linear(32, 16)).cuda()
    lin_c = nn.utils.parametrizations.spectral_norm(nn.Linear(32, 16)).cuda()
    lin_c.load_state_dict(lin_e.state_dict())

    x_e = tp.randn(4, 32, device="cuda", requires_grad=True)
    x_c = x_e.detach().clone().requires_grad_(True)

    y_e = lin_e(x_e)
    y_e.sum().backward()

    with warnings.catch_warnings(record=True) as ws:
        warnings.simplefilter("always")
        compiled = tp.compile(lin_c)
        y_c = compiled(x_c)
        y_c.sum().backward()

    assert _stax_fallback_warnings(ws) == []
    assert float((y_e - y_c).abs().max().item()) < 1e-5
    assert float((x_e.grad - x_c.grad).abs().max().item()) < 1e-5


# ---------------------------------------------------------------------------
# P1-51: Narrowing low-precision float casts & amax/amin backward equality
# ---------------------------------------------------------------------------


@requires_cuda
@pytest.mark.parametrize("reduce_op", ["amax", "amin"])
@pytest.mark.parametrize("lowp_dtype", [tp.bfloat16, tp.float16])
def test_p1_51_cast_amax_amin_lowp_backward_no_nan(reduce_op, lowp_dtype):
    """Compiled amax/amin after narrowing cast to bf16/fp16 must produce 0 NaNs."""
    op_fn = getattr(tp, reduce_op)

    def fn(z: tp.Tensor) -> tp.Tensor:
        return op_fn(z.to(lowp_dtype), dim=-1)

    tp.manual_seed(42)
    x_e = tp.randn(4, 32, 16, 8, device="cuda", dtype=tp.float32, requires_grad=True)
    x_c = x_e.detach().clone().requires_grad_(True)

    y_e = fn(x_e)
    y_e.float().sum().backward()

    compiled = tp.compile(fn)
    y_c = compiled(x_c)
    y_c.float().sum().backward()

    assert int(tp.isnan(x_c.grad).sum().item()) == 0
    assert int(tp.isinf(x_c.grad).sum().item()) == 0
    assert float((y_e.float() - y_c.float()).abs().max().item()) == 0.0
    assert float((x_e.grad - x_c.grad).abs().max().item()) == 0.0


@requires_cuda
@pytest.mark.parametrize("reduce_op", ["amax", "amin"])
@pytest.mark.parametrize("lowp_dtype", [tp.bfloat16, tp.float16])
def test_p1_51_fused_pointwise_amax_amin_lowp_backward_no_nan(reduce_op, lowp_dtype):
    """Compiled amax/amin over fused lowp pointwise ops (e.g. leaky_relu) must produce 0 NaNs."""
    op_fn = getattr(tp, reduce_op)

    def fn(z: tp.Tensor) -> tp.Tensor:
        return op_fn(F.leaky_relu(z, 0.2), dim=-1)

    tp.manual_seed(7)
    # Include all-negative rows to force the negative slope branch into amax.
    x_e = (tp.randn(4, 32, 16, 8, device="cuda", dtype=lowp_dtype) - 2.0).detach().requires_grad_(True)
    x_c = x_e.detach().clone().requires_grad_(True)

    y_e = fn(x_e)
    y_e.float().sum().backward()

    compiled = tp.compile(fn)
    y_c = compiled(x_c)
    y_c.float().sum().backward()

    assert int(tp.isnan(x_c.grad).sum().item()) == 0
    assert int(tp.isinf(x_c.grad).sum().item()) == 0
    assert float((y_e.float() - y_c.float()).abs().max().item()) < 1e-2
    assert float((x_e.grad.float() - x_c.grad.float()).abs().max().item()) < 1e-2


# ---------------------------------------------------------------------------
# P1-55: unbacked.probe_layouts sympy.Integer substitution for fallback ops
# ---------------------------------------------------------------------------


@requires_cuda
@pytest.mark.parametrize("dtype", [tp.float32, tp.bfloat16])
def test_p1_55_unbacked_masked_scatter_compile_cuda(dtype):
    """Fallback ops reading unbacked extents (masked_scatter) must lower natively in Stax."""

    def fn(emb: tp.Tensor, mask: tp.Tensor, vis: tp.Tensor, active: tp.Tensor) -> tp.Tensor:
        return emb.masked_scatter(mask, vis[active])

    tp.manual_seed(11)
    emb = tp.randn(4, 12, 16, device="cuda", dtype=dtype)
    mask = tp.zeros(4, 12, 16, dtype=tp.bool, device="cuda")
    mask[:, 1:5, :] = True
    vis = tp.randn(4, 8, 16, device="cuda", dtype=dtype)
    active = tp.zeros(4, 8, dtype=tp.bool, device="cuda")
    active[:, :4] = True

    y_e = fn(emb, mask, vis, active)

    with warnings.catch_warnings(record=True) as ws:
        warnings.simplefilter("always")
        compiled = tp.compile(fn)
        y_c = compiled(emb, mask, vis, active)

    assert _stax_fallback_warnings(ws) == []
    assert float((y_e.float() - y_c.float()).abs().max().item()) == 0.0
