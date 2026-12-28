"""Tests for view autograd (expand_as, select, slice, diagonal) and compiled linalg.norm gradients."""

from __future__ import annotations

import pytest
import tensorplay as tp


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
# expand_as non-differentiable `other` and requires_grad propagation
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("device", ["cpu", "cuda"])
def test_expand_as_int_and_bool_with_grad_other(device):
    if device == "cuda" and not tp.cuda.is_available():
        pytest.skip("CUDA unavailable")

    msg = tp.randn(3, 4, device=device, requires_grad=True)

    idx = tp.tensor([0, 1, 2], dtype=tp.int64, device=device).unsqueeze(1)
    out_int = idx.expand_as(msg)
    assert out_int.shape == (3, 4)
    assert out_int.dtype == tp.int64
    assert not out_int.requires_grad

    mask = tp.tensor([True, False, True], dtype=tp.bool, device=device).unsqueeze(1)
    out_bool = mask.expand_as(msg)
    assert out_bool.shape == (3, 4)
    assert out_bool.dtype == tp.bool
    assert not out_bool.requires_grad

    # Float `self` without requires_grad must also remain non-requiring when
    # only `other` requires grad.
    const_f = tp.randn(3, 1, device=device)
    out_const = const_f.expand_as(msg)
    assert not out_const.requires_grad

    # Float `self` with requires_grad must still propagate gradient to `self`
    # and never to `other`.
    src_f = tp.randn(3, 1, device=device, requires_grad=True)
    out_diff = src_f.expand_as(msg)
    assert out_diff.requires_grad
    out_diff.sum().backward()
    assert src_f.grad is not None
    assert tp.allclose(src_f.grad, tp.full((3, 1), 4.0, device=device))
    assert msg.grad is None


# ---------------------------------------------------------------------------
# select / slice / diagonal backward (first-order & double-backward)
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("device", DEVICES)
def test_select_slice_diagonal_backward_values_and_double_backward(device: str) -> None:
    tp.manual_seed(5)
    # 1. select first-order & second-order
    x = tp.randn(4, 6, 8, device=device, requires_grad=True)
    y = (x.select(1, 3) ** 3).sum()
    (gx,) = tp.autograd.grad(y, x, create_graph=True)
    expected_gx = tp.zeros_like(x)
    expected_gx[:, 3, :] = 3.0 * (x[:, 3, :].detach() ** 2)
    assert tp.allclose(gx, expected_gx, atol=1e-5, rtol=1e-5)
    (ggx,) = tp.autograd.grad(gx.sum(), x)
    expected_ggx = tp.zeros_like(x)
    expected_ggx[:, 3, :] = 6.0 * x[:, 3, :].detach()
    assert tp.allclose(ggx, expected_ggx, atol=1e-5, rtol=1e-5)

    # 2. slice first-order & second-order (negative dim, step > 1)
    xs = tp.randn(3, 10, device=device, requires_grad=True)
    ys = (xs[:, 1:9:2] ** 2).sum()
    (gxs,) = tp.autograd.grad(ys, xs, create_graph=True)
    expected_gxs = tp.zeros_like(xs)
    expected_gxs[:, 1:9:2] = 2.0 * xs[:, 1:9:2].detach()
    assert tp.allclose(gxs, expected_gxs, atol=1e-5, rtol=1e-5)
    (ggxs,) = tp.autograd.grad(gxs.sum(), xs)
    expected_ggxs = tp.zeros_like(xs)
    expected_ggxs[:, 1:9:2] = 2.0
    assert tp.allclose(ggxs, expected_ggxs, atol=1e-5, rtol=1e-5)

    # 2b. Full-dim identity slice + select (e.g. x[:, t] pattern in scan loops)
    xm = tp.randn(4, 6, 8, device=device, requires_grad=True)
    ym = (xm[:, 2] * 3.0).sum()
    ym.backward()
    expected_gxm = tp.zeros_like(xm)
    expected_gxm[:, 2] = 3.0
    assert tp.allclose(xm.grad, expected_gxm, atol=1e-5, rtol=1e-5)

    # 3. diagonal first-order & second-order
    xd = tp.randn(5, 6, device=device, requires_grad=True)
    yd = (xd.diagonal(offset=1, dim1=0, dim2=1) ** 2).sum()
    (gxd,) = tp.autograd.grad(yd, xd, create_graph=True)
    expected_gxd = tp.zeros_like(xd)
    for i in range(5):
        expected_gxd[i, i + 1] = 2.0 * xd[i, i + 1].detach()
    assert tp.allclose(gxd, expected_gxd, atol=1e-5, rtol=1e-5)
    (ggxd,) = tp.autograd.grad(gxd.sum(), xd)
    expected_ggxd = tp.zeros_like(xd)
    for i in range(5):
        expected_ggxd[i, i + 1] = 2.0
    assert tp.allclose(ggxd, expected_ggxd, atol=1e-5, rtol=1e-5)


# ---------------------------------------------------------------------------
# linalg_vector_norm / tp.linalg.norm autograd under tp.compile
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("device", ["cpu", pytest.param("cuda", marks=requires_cuda)])
@pytest.mark.parametrize("ord_val,dim,keepdim", [
    (2, -1, True),
    (2, -1, False),
    (None, None, False),
    (1, -1, True),
    (float("inf"), -1, True),
])
def test_linalg_norm_compile_grads(device, ord_val, dim, keepdim):
    tp.manual_seed(7)
    q_base = tp.tensor(
        [[1.0, -2.0, 3.0, -4.0], [0.5, 1.5, -0.25, 2.0]],
        device=device,
        dtype=tp.float32,
    )

    def f(q):
        n = tp.linalg.norm(q, ord=ord_val, dim=dim, keepdim=keepdim)
        return q / (n + 1e-8) if keepdim or dim is None else n

    q_e = q_base.clone().requires_grad_(True)
    y_e = f(q_e)
    w = tp.linspace(0.1, 1.0, y_e.numel(), device=device, dtype=tp.float32).reshape(y_e.shape)
    (y_e * w).sum().backward()

    q_c = q_base.clone().requires_grad_(True)
    y_c = tp.compile(f)(q_c)
    (y_c * w).sum().backward()

    assert q_c.grad is not None
    assert float((y_e - y_c).abs().max().item()) < 1e-5
    assert float((q_e.grad - q_c.grad).abs().max().item()) < 1e-5
    assert _cosine_similarity(q_e.grad, q_c.grad) > 0.999999


@pytest.mark.parametrize("device", ["cpu", pytest.param("cuda", marks=requires_cuda)])
def test_linalg_vector_norm_dim_none_compile(device):
    q_base = tp.tensor(
        [[1.0, -2.0, 3.0, -4.0], [0.5, 1.5, -0.25, 2.0]],
        device=device,
        dtype=tp.float32,
    )
    q_e = q_base.clone().requires_grad_(True)
    tp.linalg.vector_norm(q_e, ord=2, dim=None).backward()
    q_c = q_base.clone().requires_grad_(True)
    tp.compile(lambda x: tp.linalg.vector_norm(x, ord=2, dim=None))(q_c).backward()
    assert q_c.grad is not None
    assert float((q_e.grad - q_c.grad).abs().max().item()) < 1e-6


@requires_cuda
def test_standalone_linalg_norm_compile_cuda():
    q = tp.tensor([[1.0, -2.0, 3.0, -4.0]], device="cuda", requires_grad=True)
    cf = tp.compile(lambda x: tp.linalg.norm(x, dim=-1, keepdim=True))
    y = cf(q)
    assert y.requires_grad
    y.sum().backward()
    expected = q.detach() / q.detach().norm(dim=-1, keepdim=True)
    assert float((q.grad - expected).abs().max().item()) < 1e-5
