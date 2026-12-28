"""Tests for special.multigammaln, CUDA autocast cdist, and Tensor.std/var unbiased keyword arguments."""

from __future__ import annotations

import math
import pytest
import tensorplay as tp


HAS_CUDA = tp.cuda.is_available()
CUDA = pytest.mark.skipif(not HAS_CUDA, reason="CUDA only")
DEVICES = ["cpu"] + (["cuda"] if HAS_CUDA else [])


# ---------------------------------------------------------------------------
# tp.special.multigammaln mathematical formula & autograd
# ---------------------------------------------------------------------------


def _ref_multigammaln(values: list[float], p: int) -> list[float]:
    const = p * (p - 1) / 4.0 * math.log(math.pi)
    out = []
    for a in values:
        total = const
        for j in range(p):
            total += math.lgamma(a - j / 2.0)
        out.append(total)
    return out


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("p", [1, 2, 3, 5])
def test_multigammaln_exact_forward_and_backward(device, p):
    vals = [3.0, 4.5, 6.0, 10.0]
    x = tp.tensor(vals, dtype=tp.float64, device=device, requires_grad=True)
    y = tp.special.multigammaln(x, p)
    expected = tp.tensor(_ref_multigammaln(vals, p), dtype=tp.float64, device=device)
    assert float((y - expected).abs().max().item()) < 1e-12

    y.sum().backward()
    # Analytical derivative: d/da log Gamma_p(a) = sum_{j=0..p-1} digamma(a - j/2)
    expected_grad = tp.zeros_like(x)
    for j in range(p):
        expected_grad = expected_grad + tp.digamma(x.detach() - j / 2.0)
    assert x.grad is not None
    assert float((x.grad - expected_grad).abs().max().item()) < 1e-12


# ---------------------------------------------------------------------------
# tp.cdist under CUDA BF16 / FP16 autocast for N <= 25 and N > 25
# ---------------------------------------------------------------------------


@CUDA
@pytest.mark.parametrize("dtype", [tp.bfloat16, tp.float16])
@pytest.mark.parametrize("n", [16, 32, 64])
@pytest.mark.parametrize("bwd_inside_autocast", [True, False])
def test_cuda_cdist_autocast(dtype, n, bwd_inside_autocast):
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


# ---------------------------------------------------------------------------
# Tensor.std and Tensor.var accept `unbiased` kwarg
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("device", DEVICES)
def test_tensor_std_var_unbiased_kwarg(device: str) -> None:
    tp.manual_seed(6)
    x = tp.randn(3, 5, device=device, requires_grad=True)

    for method_name, fn in [("std", tp.std), ("var", tp.var)]:
        m = getattr(x, method_name)
        assert tp.allclose(m(unbiased=False), fn(x, unbiased=False))
        assert tp.allclose(m(unbiased=True), fn(x, unbiased=True))
        assert tp.allclose(
            m(dim=1, unbiased=False, keepdim=True),
            fn(x, dim=1, unbiased=False, keepdim=True),
        )
        assert tp.allclose(
            m(dim=1, unbiased=True, keepdim=True),
            fn(x, dim=1, unbiased=True, keepdim=True),
        )
        assert tp.allclose(
            m(1, unbiased=False, keepdim=True),
            fn(x, dim=1, unbiased=False, keepdim=True),
        )
        assert tp.allclose(
            m(dim=(0, 1), unbiased=False),
            fn(x, dim=(0, 1), unbiased=False),
        )
        assert tp.allclose(
            m(dim=None, unbiased=False, keepdim=True),
            fn(x, dim=None, unbiased=False, keepdim=True),
        )
        assert tp.allclose(
            m(dim=1, correction=0, keepdim=True),
            m(dim=1, unbiased=False, keepdim=True),
        )
        assert tp.allclose(
            m(dim=1, unbiased=None, keepdim=True),
            m(dim=1, correction=1, keepdim=True),
        )
        # Autograd flows through the unbiased path.
        out = m(dim=1, unbiased=False, keepdim=True)
        (g,) = tp.autograd.grad(out.sum(), x)
        assert g is not None and tuple(g.shape) == tuple(x.shape)

        # Specifying both unbiased and correction must raise TypeError.
        with pytest.raises(TypeError):
            m(dim=1, unbiased=False, correction=0)
        with pytest.raises(TypeError):
            m(unbiased=True, correction=1)
        # Non-bool unbiased must raise TypeError.
        with pytest.raises(TypeError):
            m(dim=1, unbiased=1)
