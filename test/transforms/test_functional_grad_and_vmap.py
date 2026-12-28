"""Tests for functional transforms: vmap linear/matmul batching rules and outer-graph grad/jacrev/vjp."""

from __future__ import annotations

import pytest
import tensorplay as tp
import tensorplay.nn.functional as F


# ---------------------------------------------------------------------------
# vmap batching rules for F.linear and tp.matmul
# ---------------------------------------------------------------------------


def test_vmap_linear_1d_repro_and_variants():
    B, H_in, H_out = 5, 4, 3
    w = tp.randn(H_out, H_in)
    b = tp.randn(H_out)
    pts = tp.randn(B, H_in)

    # 1D logical input with unbatched weight & bias
    out = tp.func.vmap(lambda z: F.linear(z, w, b))(pts)
    expected = tp.stack([F.linear(pts[i], w, b) for i in range(B)])
    assert tuple(out.shape) == (B, H_out)
    assert tp.allclose(out, expected, atol=1e-5)

    # 1D logical input with unbatched weight & no bias
    out_nob = tp.func.vmap(lambda z: F.linear(z, w, None))(pts)
    expected_nob = tp.stack([F.linear(pts[i], w, None) for i in range(B)])
    assert tuple(out_nob.shape) == (B, H_out)
    assert tp.allclose(out_nob, expected_nob, atol=1e-5)

    # Batched 1D input + batched weight + batched bias
    wb = tp.randn(B, H_out, H_in)
    bb = tp.randn(B, H_out)
    out_all = tp.func.vmap(F.linear)(pts, wb, bb)
    expected_all = tp.stack([F.linear(pts[i], wb[i], bb[i]) for i in range(B)])
    assert tuple(out_all.shape) == (B, H_out)
    assert tp.allclose(out_all, expected_all, atol=1e-5)

    # Unbatched 1D input + batched weight + unbatched bias
    x1 = tp.randn(H_in)
    out_wb = tp.func.vmap(lambda wi: F.linear(x1, wi, b))(wb)
    expected_wb = tp.stack([F.linear(x1, wb[i], b) for i in range(B)])
    assert tuple(out_wb.shape) == (B, H_out)
    assert tp.allclose(out_wb, expected_wb, atol=1e-5)

    # Unbatched 1D input + unbatched weight + batched bias only
    out_bb = tp.func.vmap(lambda bi: F.linear(x1, w, bi))(bb)
    expected_bb = tp.stack([F.linear(x1, w, bb[i]) for i in range(B)])
    assert tuple(out_bb.shape) == (B, H_out)
    assert tp.allclose(out_bb, expected_bb, atol=1e-5)

    # Non-zero in_dims on 1D logical input
    pts_t = pts.transpose(0, 1)  # (H_in, B)
    out_dim1 = tp.func.vmap(lambda z: F.linear(z, w, b), in_dims=1)(pts_t)
    assert tuple(out_dim1.shape) == (B, H_out)
    assert tp.allclose(out_dim1, expected, atol=1e-5)


@pytest.mark.parametrize("logical_shape", [(4,), (3, 4), (2, 3, 4)])
def test_vmap_linear_nd_all_batch_combos(logical_shape):
    B, H_in, H_out = 5, 4, 6
    x_unb = tp.randn(*logical_shape)
    x_bat = tp.randn(B, *logical_shape)
    w_unb = tp.randn(H_out, H_in)
    w_bat = tp.randn(B, H_out, H_in)
    b_unb = tp.randn(H_out)
    b_bat = tp.randn(B, H_out)

    combos = [
        ((0, None, None), (x_bat, w_unb, b_unb)),
        ((0, 0, None), (x_bat, w_bat, b_unb)),
        ((0, 0, 0), (x_bat, w_bat, b_bat)),
        ((None, 0, None), (x_unb, w_bat, b_unb)),
        ((None, 0, 0), (x_unb, w_bat, b_bat)),
        ((None, None, 0), (x_unb, w_unb, b_bat)),
        ((0, 0, None), (x_bat, w_bat, None)),
    ]
    for in_dims, (x, w, b) in combos:
        if b is None:
            got = tp.func.vmap(lambda a, m: F.linear(a, m, None), in_dims=in_dims[:2])(x, w)
        else:
            got = tp.func.vmap(F.linear, in_dims=in_dims)(x, w, b)
        ref = tp.stack([
            F.linear(
                x[i] if in_dims[0] is not None else x,
                w[i] if in_dims[1] is not None else w,
                None if b is None else (b[i] if in_dims[2] is not None else b),
            )
            for i in range(B)
        ])
        assert tuple(got.shape) == tuple(ref.shape), f"shape mismatch for {logical_shape} {in_dims}"
        assert tp.allclose(got, ref, atol=1e-5), f"value mismatch for {logical_shape} {in_dims}"


def test_vmap_linear_nested_and_grad():
    B1, B2, H_in, H_out = 3, 5, 4, 2
    x = tp.randn(B1, H_in)
    w = tp.randn(B2, H_out, H_in)
    b = tp.randn(H_out)

    # Nested vmap: x outer (B1), w inner (B2)
    out1 = tp.func.vmap(
        tp.func.vmap(lambda xi, wi: F.linear(xi, wi, b), in_dims=(None, 0)),
        in_dims=(0, None),
    )(x, w)
    ref1 = tp.stack([tp.stack([F.linear(x[i], w[j], b) for j in range(B2)]) for i in range(B1)])
    assert tuple(out1.shape) == (B1, B2, H_out)
    assert tp.allclose(out1, ref1, atol=1e-5)

    # Reverse nested vmap: w outer (B2), x inner (B1)
    out2 = tp.func.vmap(
        tp.func.vmap(lambda xi, wi: F.linear(xi, wi, b), in_dims=(0, None)),
        in_dims=(None, 0),
    )(x, w)
    ref2 = tp.stack([tp.stack([F.linear(x[i], w[j], b) for i in range(B1)]) for j in range(B2)])
    assert tuple(out2.shape) == (B2, B1, H_out)
    assert tp.allclose(out2, ref2, atol=1e-5)

    # PINN-style vmap(grad(mlp))(pts) with 1D logical points
    w1 = tp.randn(8, 2) * 0.5
    b1 = tp.randn(8) * 0.1
    w2 = tp.randn(1, 8) * 0.5
    b2 = tp.randn(1) * 0.1
    pts = tp.randn(6, 2)

    def mlp_scalar(z):
        h = tp.tanh(F.linear(z, w1, b1))
        return F.linear(h, w2, b2).squeeze(-1)

    grads = tp.func.vmap(tp.func.grad(mlp_scalar))(pts)
    assert tuple(grads.shape) == (6, 2)
    ref_grads = tp.stack([tp.func.grad(mlp_scalar)(pts[i]) for i in range(6)])
    assert tp.allclose(grads, ref_grads, atol=1e-5)


# ---------------------------------------------------------------------------
# Outer-graph preservation in tp.func.grad / jacrev / vjp
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("device", ["cpu"] + (["cuda"] if tp.cuda.is_available() else []))
def test_func_grad_nested_preserves_outer_param_graph(device):
    """Nested tp.func.grad wrt non-argnums parameter must preserve outer autograd graph."""
    p = tp.tensor([2.0, 3.0], device=device, requires_grad=True)
    z = tp.tensor([0.5, -0.5], device=device)
    f = lambda q, w: tp.tanh(q * w).sum()

    outer_grad = tp.func.grad(lambda w: (tp.func.grad(f, argnums=0)(z, w) ** 2).sum())(p)
    assert outer_grad.requires_grad

    p_ref = p.detach().clone().requires_grad_(True)
    z_ref = z.detach().clone().requires_grad_(True)
    inner = tp.autograd.grad(f(z_ref, p_ref), z_ref, create_graph=True)[0]
    expected = tp.autograd.grad((inner ** 2).sum(), p_ref)[0]
    assert float((outer_grad - expected).abs().max().item()) < 1e-6


@pytest.mark.parametrize("device", ["cpu"] + (["cuda"] if tp.cuda.is_available() else []))
def test_func_grad_and_jacrev_closed_over_params_backward(device):
    """Closed-over differentiable parameters must receive exact gradients through vmap(grad/jacrev)."""
    pts = tp.tensor([[0.25, -0.5], [-0.4, 0.3], [0.7, 0.1]], device=device)
    w = tp.tensor([[1.2, -0.8], [0.5, 0.9]], device=device, requires_grad=True)
    b = tp.tensor([0.1, -0.2], device=device, requires_grad=True)

    def scalar_fn(z):
        return tp.tanh(z @ w.transpose(-2, -1) + b).sum()

    g1 = tp.func.vmap(tp.func.grad(scalar_fn))(pts)
    hess = tp.func.vmap(tp.func.jacrev(tp.func.grad(scalar_fn)))(pts)
    assert g1.requires_grad
    assert hess.requires_grad
    loss = (g1[:, 0] ** 2 + hess[:, 0, 0] ** 2).mean()
    loss.backward()

    w_ref = w.detach().clone().requires_grad_(True)
    b_ref = b.detach().clone().requires_grad_(True)
    x_ref = pts[:, 0:1].detach().requires_grad_(True)
    y_ref = pts[:, 1:2].detach()
    coords = tp.cat([x_ref, y_ref], dim=1)
    u_ref = tp.tanh(coords @ w_ref.transpose(-2, -1) + b_ref).sum(dim=-1)
    ux_ref = tp.autograd.grad(u_ref.sum(), x_ref, create_graph=True)[0]
    uxx_ref = tp.autograd.grad(ux_ref.sum(), x_ref, create_graph=True)[0]
    ((ux_ref.squeeze(-1) ** 2 + uxx_ref.squeeze(-1) ** 2).mean()).backward()

    assert w.grad is not None and b.grad is not None
    assert float((w.grad - w_ref.grad).abs().max().item()) < 1e-5
    assert float((b.grad - b_ref.grad).abs().max().item()) < 1e-5


def test_func_grad_detaches_when_no_outer_graph_or_under_no_grad():
    """Plain inputs with no outer differentiable dependencies and no_grad calls return detached tensors."""
    x = tp.tensor([1.0, 2.0])
    p = tp.tensor([2.0, 3.0], requires_grad=True)
    p_plain = tp.tensor([2.0, 3.0])

    assert not tp.func.grad(lambda t: (t ** 3).sum())(x).requires_grad
    assert not tp.func.jacrev(lambda t: tp.tanh(t * p_plain))(x).requires_grad
    out_plain, vjp_plain = tp.func.vjp(lambda t: t ** 3, x)
    (vg_plain,) = vjp_plain(tp.ones_like(x))
    assert not out_plain.requires_grad and not vg_plain.requires_grad

    with tp.no_grad():
        assert not tp.func.grad(lambda t: tp.tanh(t * p).sum())(x).requires_grad
        assert not tp.func.jacrev(lambda t: tp.tanh(t * p))(x).requires_grad
        out_ng, vjp_ng = tp.func.vjp(lambda t: tp.tanh(t * p), x)
        (vg_ng,) = vjp_ng(tp.ones_like(x))
        assert not out_ng.requires_grad and not vg_ng.requires_grad
        nested = tp.func.grad(
            lambda w: (tp.func.grad(lambda q, ww: tp.tanh(q * ww).sum(), argnums=0)(x, w) ** 2).sum()
        )(p_plain)
        assert not nested.requires_grad
        assert float(nested.abs().max().item()) > 1e-3
