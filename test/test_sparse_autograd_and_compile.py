"""Tests for sparse COO/CSR coalesce autograd, sparse mm/matmul/t dispatch, and compilation."""

from __future__ import annotations

import pytest
import tensorplay as tp


DEVICES = ["cpu"] + (["cuda"] if tp.cuda.is_available() else [])


@pytest.mark.parametrize("device", DEVICES)
def test_sparse_coo_and_coalesce_autograd(device):
    idx = tp.tensor([[0, 0, 1], [0, 1, 1]], dtype=tp.int64, device=device)
    val = tp.tensor([1.0, 2.0, 0.5], dtype=tp.float32, device=device, requires_grad=True)

    s1 = tp.sparse_coo_tensor(idx, val, (2, 2))
    assert s1.requires_grad is True
    assert s1.grad_fn is not None

    s2 = tp.sparse_coo_tensor(idx, val, (2, 2), requires_grad=True).coalesce()
    assert s2.requires_grad is True
    assert s2.is_coalesced() is True

    # Duplicate coordinates: both entries at (0, 0) must receive the gradient.
    idx_dup = tp.tensor([[0, 0, 1], [0, 0, 1]], dtype=tp.int64, device=device)
    val_dup = tp.tensor([1.0, 2.0, 0.5], dtype=tp.float32, device=device, requires_grad=True)
    sd = tp.sparse_coo_tensor(idx_dup, val_dup, (2, 2)).coalesce()
    assert sd.requires_grad is True
    w = tp.tensor([[10.0, 20.0], [30.0, 40.0]], dtype=tp.float32, device=device)
    out = sd @ w
    out.sum().backward()
    assert val_dup.grad is not None
    expected = tp.tensor([30.0, 30.0, 70.0], dtype=tp.float32, device=device)
    assert (val_dup.grad - expected).abs().max().item() < 1e-5

    # Leaf sparse tensor with explicit requires_grad=True keeps grad across coalesce().
    val_plain = tp.tensor([1.0, 2.0, 0.5], dtype=tp.float32, device=device)
    s_leaf = tp.sparse_coo_tensor(idx_dup, val_plain, (2, 2), requires_grad=True)
    assert s_leaf.requires_grad is True
    s_leaf_c = s_leaf.coalesce()
    assert s_leaf_c.requires_grad is True
    s_leaf_c.to_dense().sum().backward()
    assert s_leaf.grad is not None


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("layout", ["coo", "csr"])
def test_sparse_mm_matmul_t_forward_backward(device, layout):
    idx = tp.tensor([[0, 0, 1, 2], [0, 2, 1, 0]], dtype=tp.int64, device=device)
    val = tp.tensor([1.5, -2.0, 3.0, 0.5], dtype=tp.float32, device=device)
    sp = tp.sparse_coo_tensor(idx, val, (3, 3), device=device).coalesce()
    if layout == "csr":
        sp = sp.to_sparse_csr()
    dense_ref = sp.to_dense()

    # Check .t() forward value
    sp_t = sp.t()
    assert (sp_t.to_dense() - dense_ref.t()).abs().max().item() < 1e-6

    for op in (lambda a, b: a @ b, tp.mm):
        x = tp.randn(3, 5, dtype=tp.float32, device=device, requires_grad=True)
        x_ref = x.detach().clone().requires_grad_(True)
        w_out = tp.randn(3, 5, dtype=tp.float32, device=device)

        y = op(sp, x)
        y_ref = op(dense_ref, x_ref)
        assert not y.is_sparse
        assert (y - y_ref).abs().max().item() < 1e-5

        (y * w_out).sum().backward()
        (y_ref * w_out).sum().backward()
        assert x.grad is not None
        assert (x.grad - x_ref.grad).abs().max().item() < 1e-5


@pytest.mark.parametrize("device", DEVICES)
def test_sparse_coo_mm_returns_dense_and_compiles(device):
    """tp.sparse.mm(coo, dense) returns a dense tensor and tp.compile handles sparse.mm via break."""
    dense_adj = tp.tensor([[0.0, 1.0], [1.0, 0.0]], device=device)
    sp_coo = dense_adj.to_sparse().coalesce()
    rhs = tp.randn(2, 4, device=device, requires_grad=True)
    out = tp.sparse.mm(sp_coo, rhs)
    assert not out.is_sparse
    assert tp.allclose(out, dense_adj @ rhs, atol=1e-5)
    (out + tp.ones(4, device=device)).sum().backward()
    assert rhs.grad is not None

    sp_csr = tp.eye(6, device=device).to_sparse_csr()
    x = tp.randn(6, 4, device=device, requires_grad=True)
    w = tp.randn(4, 3, device=device, requires_grad=True)
    cfn = tp.compile(lambda feat, weight: tp.sparse.mm(sp_csr, feat @ weight).relu().sum())
    loss = cfn(x, w)
    loss.backward()
    assert x.grad is not None and w.grad is not None
