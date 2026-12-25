"""Tests for core native vmap batching rules and generic boxed vmap fallback."""

import numpy as np
import pytest

import tensorplay as tp
import tensorplay.func as func
from tensorplay import nn
from tensorplay.nn import functional as F


DEVICES = ["cpu"] + (["cuda"] if tp.cuda.is_available() else [])


def _manual_vmap(fn, *args, in_dims=0):
    if isinstance(in_dims, int):
        in_dims = (in_dims,) * len(args)
    batch_size = None
    for a, d in zip(args, in_dims):
        if d is not None:
            batch_size = a.shape[d]
            break
    assert batch_size is not None
    outs = []
    for b in range(batch_size):
        step_args = [
            a.select(d, b) if d is not None else a for a, d in zip(args, in_dims)
        ]
        outs.append(fn(*step_args))
    if isinstance(outs[0], tuple):
        return tuple(tp.stack([o[i] for o in outs], dim=0) for i in range(len(outs[0])))
    return tp.stack(outs, dim=0)


def _assert_close(got, expected, atol=1e-4, rtol=1e-4):
    if isinstance(got, tuple):
        assert isinstance(expected, tuple) and len(got) == len(expected)
        for g, e in zip(got, expected):
            _assert_close(g, e, atol=atol, rtol=rtol)
        return
    assert tuple(got.shape) == tuple(expected.shape)
    assert tp.allclose(got.detach().cpu(), expected.detach().cpu(), atol=atol, rtol=rtol)


@pytest.mark.parametrize("device", DEVICES)
def test_vmap_convolutions_and_transposed_convs(device):
    tp.manual_seed(0)
    B = 3
    # 1D, 2D, 3D conv with batched input
    x1 = tp.randn(B, 2, 4, 12, device=device)
    w1 = tp.randn(6, 4, 3, device=device)
    b1 = tp.randn(6, device=device)
    _assert_close(
        func.vmap(lambda x: F.conv1d(x, w1, b1, stride=2, padding=1))(x1),
        _manual_vmap(lambda x: F.conv1d(x, w1, b1, stride=2, padding=1), x1),
    )

    x2 = tp.randn(B, 2, 4, 8, 8, device=device)
    w2 = tp.randn(6, 4, 3, 3, device=device)
    b2 = tp.randn(6, device=device)
    _assert_close(
        func.vmap(lambda x: F.conv2d(x, w2, b2, stride=1, padding=1))(x2),
        _manual_vmap(lambda x: F.conv2d(x, w2, b2, stride=1, padding=1), x2),
    )

    # Batched weight only (groups=1 and groups=2) and both batched
    x2_single = tp.randn(2, 4, 7, 7, device=device)
    w2_b = tp.randn(B, 6, 4, 3, 3, device=device)
    b2_b = tp.randn(B, 6, device=device)
    _assert_close(
        func.vmap(lambda w, b: F.conv2d(x2_single, w, b, padding=1))(w2_b, b2_b),
        _manual_vmap(lambda w, b: F.conv2d(x2_single, w, b, padding=1), w2_b, b2_b),
    )
    w2_g2 = tp.randn(B, 6, 2, 3, 3, device=device)
    _assert_close(
        func.vmap(lambda w, b: F.conv2d(x2_single, w, b, padding=1, groups=2))(w2_g2, b2_b),
        _manual_vmap(lambda w, b: F.conv2d(x2_single, w, b, padding=1, groups=2), w2_g2, b2_b),
    )
    _assert_close(
        func.vmap(lambda x, w, b: F.conv2d(x, w, b, padding=1, groups=2))(x2, w2_g2, b2_b),
        _manual_vmap(lambda x, w, b: F.conv2d(x, w, b, padding=1, groups=2), x2, w2_g2, b2_b),
    )

    # Conv3d
    x3 = tp.randn(B, 2, 3, 5, 5, 5, device=device)
    w3 = tp.randn(4, 3, 3, 3, 3, device=device)
    _assert_close(
        func.vmap(lambda x: F.conv3d(x, w3, padding=1))(x3),
        _manual_vmap(lambda x: F.conv3d(x, w3, padding=1), x3),
    )

    # ConvTranspose2d (batched input, batched weight, both batched)
    xt = tp.randn(B, 2, 4, 5, 5, device=device)
    wt = tp.randn(4, 3, 3, 3, device=device)
    bt = tp.randn(3, device=device)
    _assert_close(
        func.vmap(lambda x: F.conv_transpose2d(x, wt, bt, stride=2, padding=1, output_padding=1))(xt),
        _manual_vmap(lambda x: F.conv_transpose2d(x, wt, bt, stride=2, padding=1, output_padding=1), xt),
    )
    wt_b = tp.randn(B, 4, 3, 3, 3, device=device)
    _assert_close(
        func.vmap(lambda x, w: F.conv_transpose2d(x, w, None, stride=2, padding=1))(xt, wt_b),
        _manual_vmap(lambda x, w: F.conv_transpose2d(x, w, None, stride=2, padding=1), xt, wt_b),
    )


@pytest.mark.parametrize("device", DEVICES)
def test_vmap_scaled_dot_product_attention(device):
    tp.manual_seed(1)
    B = 3
    # 3D logical [H, L, D] -> physical [B, H, L, D]
    q3 = tp.randn(B, 4, 8, 16, device=device)
    k3 = tp.randn(B, 4, 8, 16, device=device)
    v3 = tp.randn(B, 4, 8, 16, device=device)
    _assert_close(
        func.vmap(lambda q, k, v: F.scaled_dot_product_attention(q, k, v, is_causal=True))(q3, k3, v3),
        _manual_vmap(lambda q, k, v: F.scaled_dot_product_attention(q, k, v, is_causal=True), q3, k3, v3),
    )
    # 4D logical [N, H, L, D] with additive mask
    q4 = tp.randn(B, 2, 4, 6, 16, device=device)
    k4 = tp.randn(B, 2, 4, 6, 16, device=device)
    v4 = tp.randn(B, 2, 4, 6, 16, device=device)
    mask = tp.randn(B, 2, 1, 6, 6, device=device) * 0.1
    _assert_close(
        func.vmap(lambda q, k, v, m: F.scaled_dot_product_attention(q, k, v, attn_mask=m))(q4, k4, v4, mask),
        _manual_vmap(lambda q, k, v, m: F.scaled_dot_product_attention(q, k, v, attn_mask=m), q4, k4, v4, mask),
    )


@pytest.mark.parametrize("device", DEVICES)
def test_vmap_normalization_and_pooling(device):
    tp.manual_seed(2)
    B = 3
    # LayerNorm & RMSNorm (unbatched & batched weight/bias)
    x = tp.randn(B, 4, 16, device=device)
    w = tp.randn(16, device=device)
    b = tp.randn(16, device=device)
    wb = tp.randn(B, 16, device=device)
    bb = tp.randn(B, 16, device=device)
    _assert_close(
        func.vmap(lambda t: F.layer_norm(t, (16,), w, b))(x),
        _manual_vmap(lambda t: F.layer_norm(t, (16,), w, b), x),
    )
    _assert_close(
        func.vmap(lambda t, ww, bb_: F.layer_norm(t, (16,), ww, bb_))(x, wb, bb),
        _manual_vmap(lambda t, ww, bb_: F.layer_norm(t, (16,), ww, bb_), x, wb, bb),
    )
    _assert_close(
        func.vmap(lambda t: F.rms_norm(t, (16,), w))(x),
        _manual_vmap(lambda t: F.rms_norm(t, (16,), w), x),
    )
    _assert_close(
        func.vmap(lambda t, ww: F.rms_norm(t, (16,), ww))(x, wb),
        _manual_vmap(lambda t, ww: F.rms_norm(t, (16,), ww), x, wb),
    )

    # GroupNorm
    xg = tp.randn(B, 2, 8, 4, 4, device=device)
    wg = tp.randn(8, device=device)
    bg = tp.randn(8, device=device)
    _assert_close(
        func.vmap(lambda t: F.group_norm(t, 4, wg, bg))(xg),
        _manual_vmap(lambda t: F.group_norm(t, 4, wg, bg), xg),
    )

    # BatchNorm (eval with unbatched running stats, training with batched running stats)
    rm = tp.randn(8, device=device)
    rv = tp.rand(8, device=device) + 0.5
    _assert_close(
        func.vmap(lambda t: F.batch_norm(t, rm, rv, wg, bg, training=False))(xg),
        _manual_vmap(lambda t: F.batch_norm(t, rm, rv, wg, bg, training=False), xg),
    )
    rm_b = tp.zeros(B, 8, device=device)
    rv_b = tp.ones(B, 8, device=device)
    rm_ref = rm_b.clone()
    rv_ref = rv_b.clone()
    out_bn = func.vmap(lambda t, m, v: F.batch_norm(t, m, v, wg, bg, training=True))(xg, rm_b, rv_b)
    ref_bn = _manual_vmap(lambda t, m, v: F.batch_norm(t, m, v, wg, bg, training=True), xg, rm_ref, rv_ref)
    _assert_close(out_bn, ref_bn)
    _assert_close(rm_b, rm_ref)
    _assert_close(rv_b, rv_ref)
    with pytest.raises(RuntimeError, match="running_mean"):
        func.vmap(lambda t: F.batch_norm(t, rm, rv, wg, bg, training=True))(xg)

    # Pooling (max_pool2d, avg_pool2d, adaptive_avg_pool2d)
    xp = tp.randn(B, 2, 4, 8, 8, device=device)
    _assert_close(
        func.vmap(lambda t: F.max_pool2d(t, 2, 2))(xp),
        _manual_vmap(lambda t: F.max_pool2d(t, 2, 2), xp),
    )
    _assert_close(
        func.vmap(lambda t: F.avg_pool2d(t, 2, 2))(xp),
        _manual_vmap(lambda t: F.avg_pool2d(t, 2, 2), xp),
    )
    _assert_close(
        func.vmap(lambda t: F.adaptive_avg_pool2d(t, (2, 3)))(xp),
        _manual_vmap(lambda t: F.adaptive_avg_pool2d(t, (2, 3)), xp),
    )


@pytest.mark.parametrize("device", DEVICES)
def test_vmap_embedding_losses_reductions_and_linalg(device):
    tp.manual_seed(3)
    B = 3
    # Embedding: indices batched, weight batched, both batched
    ew = tp.randn(10, 6, device=device)
    idx = tp.randint(0, 10, (B, 4), device=device)
    _assert_close(
        func.vmap(lambda i: F.embedding(i, ew))(idx),
        _manual_vmap(lambda i: F.embedding(i, ew), idx),
    )
    ew_b = tp.randn(B, 10, 6, device=device)
    idx_s = tp.randint(0, 10, (4,), device=device)
    _assert_close(
        func.vmap(lambda w: F.embedding(idx_s, w))(ew_b),
        _manual_vmap(lambda w: F.embedding(idx_s, w), ew_b),
    )
    _assert_close(
        func.vmap(lambda w, i: F.embedding(i, w))(ew_b, idx),
        _manual_vmap(lambda w, i: F.embedding(i, w), ew_b, idx),
    )

    # Softmax + Reductions
    xr = tp.randn(B, 4, 5, device=device)
    _assert_close(func.vmap(lambda t: F.softmax(t, dim=-1))(xr), _manual_vmap(lambda t: F.softmax(t, dim=-1), xr))
    _assert_close(func.vmap(lambda t: F.log_softmax(t, dim=-1))(xr), _manual_vmap(lambda t: F.log_softmax(t, dim=-1), xr))
    _assert_close(func.vmap(lambda t: t.mean())(xr), _manual_vmap(lambda t: t.mean(), xr))
    _assert_close(func.vmap(lambda t: t.mean(dim=1, keepdim=True))(xr), _manual_vmap(lambda t: t.mean(dim=1, keepdim=True), xr))
    _assert_close(func.vmap(lambda t: t.var(dim=-1))(xr), _manual_vmap(lambda t: t.var(dim=-1), xr))
    _assert_close(func.vmap(lambda t: t.std())(xr), _manual_vmap(lambda t: t.std(), xr))
    _assert_close(func.vmap(lambda t: t.amax(dim=-1))(xr), _manual_vmap(lambda t: t.amax(dim=-1), xr))
    _assert_close(func.vmap(lambda t: t.argmax(dim=-1))(xr), _manual_vmap(lambda t: t.argmax(dim=-1), xr))

    # Losses
    pred = tp.randn(B, 4, 5, device=device)
    tgt = tp.randn(B, 4, 5, device=device)
    for red in ("none", "mean", "sum"):
        _assert_close(
            func.vmap(lambda p, t: F.mse_loss(p, t, reduction=red))(pred, tgt),
            _manual_vmap(lambda p, t: F.mse_loss(p, t, reduction=red), pred, tgt),
        )
        _assert_close(
            func.vmap(lambda p, t: F.l1_loss(p, t, reduction=red))(pred, tgt),
            _manual_vmap(lambda p, t: F.l1_loss(p, t, reduction=red), pred, tgt),
        )
        _assert_close(
            func.vmap(lambda p, t: F.smooth_l1_loss(p, t, reduction=red))(pred, tgt),
            _manual_vmap(lambda p, t: F.smooth_l1_loss(p, t, reduction=red), pred, tgt),
        )
        probs = tp.sigmoid(pred)
        btgt = (tgt > 0).to(pred.dtype)
        _assert_close(
            func.vmap(lambda p, t: F.binary_cross_entropy(p, t, reduction=red))(probs, btgt),
            _manual_vmap(lambda p, t: F.binary_cross_entropy(p, t, reduction=red), probs, btgt),
        )
        _assert_close(
            func.vmap(lambda p, t: F.binary_cross_entropy_with_logits(p, t, reduction=red))(pred, btgt),
            _manual_vmap(lambda p, t: F.binary_cross_entropy_with_logits(p, t, reduction=red), pred, btgt),
        )
    cls_tgt = tp.randint(0, 5, (B, 4), device=device)
    for red in ("none", "mean", "sum"):
        _assert_close(
            func.vmap(lambda p, t: F.cross_entropy(p, t, reduction=red))(pred, cls_tgt),
            _manual_vmap(lambda p, t: F.cross_entropy(p, t, reduction=red), pred, cls_tgt),
        )
        _assert_close(
            func.vmap(lambda p, t: F.nll_loss(F.log_softmax(p, dim=-1), t, reduction=red))(pred, cls_tgt),
            _manual_vmap(lambda p, t: F.nll_loss(F.log_softmax(p, dim=-1), t, reduction=red), pred, cls_tgt),
        )

    # Linear algebra
    M = tp.randn(B, 4, 4, device=device)
    spd = M @ M.transpose(-1, -2) + tp.eye(4, device=device) * 2.0
    rhs = tp.randn(B, 4, 2, device=device)
    _assert_close(func.vmap(tp.linalg.cholesky)(spd), _manual_vmap(tp.linalg.cholesky, spd))
    _assert_close(func.vmap(tp.linalg.inv)(spd), _manual_vmap(tp.linalg.inv, spd), atol=1e-3, rtol=1e-3)
    _assert_close(func.vmap(tp.linalg.det)(spd), _manual_vmap(tp.linalg.det, spd), atol=1e-3, rtol=1e-3)
    _assert_close(func.vmap(tp.linalg.slogdet)(spd), _manual_vmap(tp.linalg.slogdet, spd), atol=1e-3, rtol=1e-3)
    _assert_close(func.vmap(tp.linalg.solve)(spd, rhs), _manual_vmap(tp.linalg.solve, spd, rhs), atol=1e-3, rtol=1e-3)
    _assert_close(func.vmap(tp.linalg.eigvalsh)(spd), _manual_vmap(tp.linalg.eigvalsh, spd), atol=1e-3, rtol=1e-3)
    _assert_close(func.vmap(tp.linalg.vector_norm)(M), _manual_vmap(tp.linalg.vector_norm, M))
    _assert_close(func.vmap(tp.linalg.matrix_norm)(M), _manual_vmap(tp.linalg.matrix_norm, M))


@pytest.mark.parametrize("device", DEVICES)
def test_vmap_generic_boxed_fallback_and_nested_autograd(device):
    tp.manual_seed(4)
    B = 3
    # Ops without custom batch rules (e.g. triu, trace, diag, kron) hit the boxed fallback.
    mat = tp.randn(B, 4, 4, device=device, requires_grad=True)
    got_triu = func.vmap(lambda m: tp.triu(m, diagonal=1))(mat)
    ref_triu = _manual_vmap(lambda m: tp.triu(m, diagonal=1), mat.detach())
    _assert_close(got_triu, ref_triu)

    # Differentiating through the boxed fallback (grad of vmap)
    got_triu.sum().backward()
    expected_grad = tp.triu(tp.ones_like(mat), diagonal=1)
    _assert_close(mat.grad, expected_grad)

    # Nested vmap over fallback op
    mat2 = tp.randn(2, 3, 4, 4, device=device)
    got_nested = func.vmap(func.vmap(lambda m: tp.triu(m, diagonal=0)))(mat2)
    ref_nested = tp.stack(
        [_manual_vmap(lambda m: tp.triu(m, diagonal=0), mat2[i]) for i in range(2)],
        dim=0,
    )
    _assert_close(got_nested, ref_nested)

    # Multi-dim fallback op (trace)
    got_trace = func.vmap(tp.trace)(mat.detach())
    ref_trace = _manual_vmap(tp.trace, mat.detach())
    _assert_close(got_trace, ref_trace)


@pytest.mark.parametrize("device", DEVICES)
def test_vmap_of_grad_per_sample_gradients_conv_norm_sdpa(device):
    tp.manual_seed(5)
    B = 4
    w_conv = tp.randn(4, 3, 3, 3, device=device)
    b_conv = tp.randn(4, device=device)
    w_ln = tp.randn(4, device=device)
    b_ln = tp.randn(4, device=device)
    w_lin = tp.randn(5, 4, device=device)
    b_lin = tp.randn(5, device=device)

    x_batch = tp.randn(B, 1, 3, 6, 6, device=device)
    y_batch = tp.randint(0, 5, (B, 1), device=device)

    def loss_fn(wc, bc, wl, bl, wlin, blin, x, y):
        h = F.conv2d(x, wc, bc, padding=1)
        h = F.relu(h)
        h = F.avg_pool2d(h, 2, 2)  # [1, 4, 3, 3]
        h = h.mean(dim=(2, 3))     # [1, 4]
        h = F.layer_norm(h, (4,), wl, bl)
        logits = F.linear(h, wlin, blin)
        return F.cross_entropy(logits, y)

    per_sample_grads = func.vmap(
        func.grad(loss_fn, argnums=(0, 1, 2, 3, 4, 5)),
        in_dims=(None, None, None, None, None, None, 0, 0),
    )(w_conv, b_conv, w_ln, b_ln, w_lin, b_lin, x_batch, y_batch)

    ref_grads = _manual_vmap(
        func.grad(loss_fn, argnums=(0, 1, 2, 3, 4, 5)),
        w_conv, b_conv, w_ln, b_ln, w_lin, b_lin, x_batch, y_batch,
        in_dims=(None, None, None, None, None, None, 0, 0),
    )
    _assert_close(per_sample_grads, ref_grads, atol=1e-4, rtol=1e-4)
