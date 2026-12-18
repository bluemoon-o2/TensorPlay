"""Attention logit softcap across forward, backward and second derivatives.

The cap transforms the scaled pre-mask logits once:
    A = C * tanh(z / C),  dA/dz = 1 - tanh(z / C)^2
and the mask is added to A.  The tests compare the public CPU/CUDA entries,
the private fused cpu entry and the decompositions against a float64 NumPy
evaluation; dropout with an active cap is rejected with the reference message.
"""
import math

import numpy as np
import pytest

import tensorplay as tp
import tensorplay.nn.functional as F
from tensorplay import _C
from tensorplay._decomp import decomposition_table, get_decompositions
from tensorplay._ops import NATIVE_NAMESPACE
from tensorplay.autograd import gradgradcheck
from tensorplay.functional import scaled_dot_product_attention_backward

OPS = getattr(tp.ops, NATIVE_NAMESPACE)
DEVICES = ["cpu"] + (["cuda"] if tp.cuda.is_available() else [])
CUDA = pytest.mark.skipif(not tp.cuda.is_available(), reason="CUDA only")


def _reference(q, k, v, grad_out, causal, mask, scale, softcap):
    q, k, v, grad_out = (np.asarray(a, dtype=np.float64) for a in (q, k, v, grad_out))
    heads, kv_heads = q.shape[1], k.shape[1]
    if heads != kv_heads:
        repeat = heads // kv_heads
        k = np.repeat(k, repeat, axis=1)
        v = np.repeat(v, repeat, axis=1)
    tq, skv, dim = q.shape[2], k.shape[2], q.shape[3]
    factor = 1.0 / math.sqrt(dim) if scale is None else scale
    z = (q @ k.transpose(0, 1, 3, 2)) * factor
    if softcap is not None and softcap > 0.0:
        t = np.tanh(z / softcap)
        logits = softcap * t
        deriv = 1.0 - t * t
    else:
        logits = z
        deriv = np.ones_like(z)
    if causal:
        closed = np.triu(np.ones((tq, skv), dtype=bool), k=1)
        logits = np.where(closed, -np.inf, logits)
    if mask is not None:
        mask64 = np.asarray(mask, dtype=np.float64)
        logits = logits + (np.where(mask64 != 0, 0.0, -np.inf) if mask.dtype == np.bool_ else mask64)
    top = logits.max(axis=-1, keepdims=True)
    dead = np.isneginf(top)
    weights = np.exp(logits - np.where(dead, 0.0, top))
    total = weights.sum(axis=-1, keepdims=True)
    probs = np.where(dead, 0.0, weights / np.where(dead, 1.0, total))
    out = probs @ v
    d_probs = grad_out @ v.transpose(0, 1, 3, 2)
    delta = (grad_out * out).sum(axis=-1, keepdims=True)
    d_scores = probs * (d_probs - delta)
    d_z = d_scores * deriv
    d_q = (d_z @ k) * factor
    d_k = (d_z.transpose(0, 1, 3, 2) @ q) * factor
    d_v = probs.transpose(0, 1, 3, 2) @ grad_out
    if heads != kv_heads:
        rep = heads // kv_heads
        shape = (k.shape[0], kv_heads, rep, skv, dim)
        d_k = d_k.reshape(shape).sum(axis=2)
        d_v = d_v.reshape(shape).sum(axis=2)
    return out, d_q, d_k, d_v


def _inputs(seed, batch=2, heads=2, kv_heads=2, tq=7, skv=9, dim=16):
    rng = np.random.RandomState(seed)
    q = (rng.randn(batch, heads, tq, dim) * 0.4).astype(np.float32)
    k = (rng.randn(batch, kv_heads, skv, dim) * 0.4).astype(np.float32)
    v = (rng.randn(batch, kv_heads, skv, dim) * 0.4).astype(np.float32)
    g = (rng.randn(batch, heads, tq, dim) * 0.4).astype(np.float32)
    return rng, q, k, v, g


def _check(got, want, tol):
    out, d_q, d_k, d_v = got
    exp_out, exp_dq, exp_dk, exp_dv = want
    for name, a, b in (("out", out, exp_out), ("dq", d_q, exp_dq),
                       ("dk", d_k, exp_dk), ("dv", d_v, exp_dv)):
        err = np.abs(a - b).max() / max(1.0, np.abs(b).max())
        assert err < tol, (name, err)


@pytest.mark.parametrize("softcap", [0.5, 2.0, 10.0])
@pytest.mark.parametrize("causal", [False, True])
@pytest.mark.parametrize("scale", [None, 0.37])
@pytest.mark.parametrize("mask_kind", ["none", "additive", "bool"])
@pytest.mark.parametrize("device", DEVICES)
def test_public_sdpa_softcap_forward_backward(device, softcap, causal, scale, mask_kind):
    rng, q, k, v, g = _inputs(10 + int(softcap * 10) + int(causal))
    mask = None
    if mask_kind != "none" and not causal:
        if mask_kind == "additive":
            mask = (rng.randn(q.shape[0], 1, q.shape[2], k.shape[2]) * 0.2).astype(np.float32)
        else:
            mask = rng.rand(1, 1, q.shape[2], k.shape[2]) > 0.3
    want = _reference(q, k, v, g, causal, mask, scale, softcap)
    tq = tp.tensor(q).to(device).requires_grad_(True)
    tk = tp.tensor(k).to(device).requires_grad_(True)
    tv = tp.tensor(v).to(device).requires_grad_(True)
    tm = None
    if mask is not None:
        tm = tp.tensor(mask).to(device)
    out = F.scaled_dot_product_attention(
        tq, tk, tv, attn_mask=tm, is_causal=causal, scale=scale, softcap=softcap)
    d_q, d_k, d_v = tp.autograd.grad(
        out, (tq, tk, tv), tp.tensor(g).to(device))
    got = [x.detach().double().cpu().numpy() for x in (out, d_q, d_k, d_v)]
    _check(got, want, 5e-5)


@pytest.mark.parametrize("softcap", [None, 0.0, -1.5])
@pytest.mark.parametrize("device", DEVICES)
def test_public_sdpa_disabled_softcap_matches_plain(device, softcap):
    _, q, k, v, g = _inputs(30 + int(device == "cuda"))
    tq = tp.tensor(q).to(device).requires_grad_(True)
    tk = tp.tensor(k).to(device).requires_grad_(True)
    tv = tp.tensor(v).to(device).requires_grad_(True)
    out = F.scaled_dot_product_attention(tq, tk, tv, is_causal=True, softcap=softcap)
    grads = tp.autograd.grad(out, (tq, tk, tv), tp.tensor(g).to(device))
    tq2 = tp.tensor(q).to(device).requires_grad_(True)
    tk2 = tp.tensor(k).to(device).requires_grad_(True)
    tv2 = tp.tensor(v).to(device).requires_grad_(True)
    base = F.scaled_dot_product_attention(tq2, tk2, tv2, is_causal=True)
    bgrads = tp.autograd.grad(base, (tq2, tk2, tv2), tp.tensor(g).to(device))
    assert tp.allclose(out, base, atol=1e-6, rtol=1e-6)
    for a, b in zip(grads, bgrads):
        assert tp.allclose(a, b, atol=1e-5, rtol=1e-5)


@pytest.mark.parametrize("device", DEVICES)
def test_softcap_rejects_dropout(device):
    q, k, v = (tp.randn(1, 2, 4, 8, device=device) for _ in range(3))
    with pytest.raises(RuntimeError, match="Softcapping does not support dropout for now"):
        F.scaled_dot_product_attention(q, k, v, dropout_p=0.1, softcap=2.0)


def test_meta_softcap_rejects_dropout():
    q = tp.empty(1, 2, 4, 8, device="meta")
    with pytest.raises(RuntimeError, match="Softcapping does not support dropout for now"):
        _C.scaled_dot_product_attention(q, q, q, None, 0.1, False, softcap=2.0)


@pytest.mark.parametrize("device", DEVICES)
def test_public_sdpa_softcap_out_variant(device):
    _, q, k, v, _ = _inputs(31)
    tq = tp.tensor(q).to(device)
    tk = tp.tensor(k).to(device)
    tv = tp.tensor(v).to(device)
    want = F.scaled_dot_product_attention(tq, tk, tv, is_causal=True, softcap=1.8)
    out = tp.empty_like(want)
    got = tp.ops.tp.scaled_dot_product_attention.out(
        tq, tk, tv, is_causal=True, softcap=1.8, out=out)
    assert got.data_ptr() == out.data_ptr()
    assert tp.allclose(want, got, atol=1e-6, rtol=1e-6)


@pytest.mark.parametrize("softcap", [1.0, 3.0])
@pytest.mark.parametrize("causal", [False, True])
def test_cpu_fused_flash_softcap(softcap, causal):
    _, q, k, v, g = _inputs(50)
    want = _reference(q, k, v, g, causal, None, None, softcap)
    tq = tp.tensor(q).requires_grad_(True)
    tk = tp.tensor(k).requires_grad_(True)
    tv = tp.tensor(v).requires_grad_(True)
    out, lse = _C._scaled_dot_product_flash_attention_for_cpu(
        tq, tk, tv, 0.0, causal, attn_mask=None, scale=None, softcap=softcap)
    d_q, d_k, d_v = tp.autograd.grad(out, (tq, tk, tv), tp.tensor(g))
    got = [x.detach().double().numpy() for x in (out, d_q, d_k, d_v)]
    _check(got, want, 5e-5)
    assert lse.shape == q.shape[:3]


@pytest.mark.parametrize("device", DEVICES)
def test_decompositions_apply_softcap(device):
    get_decompositions([])
    _, q, k, v, g = _inputs(60)
    mask = (np.arange(q.shape[2] * k.shape[2]).reshape(q.shape[2], k.shape[2]) % 5 != 0)
    want = _reference(q, k, v, g, False, mask, None, 1.7)
    tq = tp.tensor(q).to(device).requires_grad_(True)
    tk = tp.tensor(k).to(device).requires_grad_(True)
    tv = tp.tensor(v).to(device).requires_grad_(True)
    tm = tp.tensor(mask).to(device)
    fn = decomposition_table[OPS.scaled_dot_product_attention.default]
    out = fn(tq, tk, tv, attn_mask=tm, softcap=1.7)
    d_q, d_k, d_v = tp.autograd.grad(out, (tq, tk, tv), tp.tensor(g).to(device))
    got = [x.detach().double().cpu().numpy() for x in (out, d_q, d_k, d_v)]
    _check(got, want, 5e-5)


def test_math_backward_softcap_differentiates_twice():
    tp.manual_seed(71)
    q = (tp.rand(1, 2, 4, 3, dtype=tp.float64) * 2 - 1).requires_grad_(True)
    k = (tp.rand(1, 2, 4, 3, dtype=tp.float64) * 2 - 1).requires_grad_(True)
    v = (tp.rand(1, 2, 4, 3, dtype=tp.float64) * 2 - 1).requires_grad_(True)
    g = (tp.rand(1, 2, 4, 3, dtype=tp.float64) * 2 - 1).requires_grad_(True)

    def fn(grad_out, query, key, value):
        return scaled_dot_product_attention_backward(
            grad_out, query, key, value, is_causal=True, softcap=1.3)

    assert gradgradcheck(fn, (g, q, k, v), atol=1e-5, rtol=1e-4)


@pytest.mark.parametrize("device", DEVICES)
def test_end_to_end_softcap_differentiates_twice(device):
    tp.manual_seed(72)
    q = (tp.rand(1, 2, 4, 3, dtype=tp.float64) * 2 - 1).to(device).requires_grad_(True)
    k = (tp.rand(1, 2, 5, 3, dtype=tp.float64) * 2 - 1).to(device).requires_grad_(True)
    v = (tp.rand(1, 2, 5, 3, dtype=tp.float64) * 2 - 1).to(device).requires_grad_(True)

    def fn(query, key, value):
        return F.scaled_dot_product_attention(
            query, key, value, is_causal=True, softcap=1.3, backend="math")

    assert gradgradcheck(fn, (q, k, v), atol=1e-5, rtol=1e-4)


@CUDA
@pytest.mark.parametrize("dtype", [tp.float16, tp.bfloat16])
@pytest.mark.parametrize("dim", [64, 128])
@pytest.mark.parametrize("causal", [False, True])
def test_cuda_native_fused_softcap_forward_backward(dtype, dim, causal):
    _, q, k, v, g = _inputs(80, batch=2, heads=2, kv_heads=2, tq=19, skv=23, dim=dim)
    want = _reference(q, k, v, g, causal, None, None, 3.0)
    tq = tp.tensor(q).to("cuda").to(dtype).requires_grad_(True)
    tk = tp.tensor(k).to("cuda").to(dtype).requires_grad_(True)
    tv = tp.tensor(v).to("cuda").to(dtype).requires_grad_(True)
    out = F.scaled_dot_product_attention(tq, tk, tv, is_causal=causal, softcap=3.0)
    d_q, d_k, d_v = tp.autograd.grad(out, (tq, tk, tv), tp.tensor(g).to("cuda").to(dtype))
    tol = 3e-2 if dtype == tp.float16 else 8e-2
    got = [x.detach().double().cpu().numpy() for x in (out, d_q, d_k, d_v)]
    _check(got, want, tol)


@CUDA
def test_cuda_public_softcap_fallback_shape():
    # Head width 40 is outside the native CUTE schedule; the public entry still
    # answers through the composed math implementation.
    _, q, k, v, g = _inputs(90, dim=40)
    want = _reference(q, k, v, g, True, None, None, 2.0)
    tq = tp.tensor(q, device="cuda", requires_grad=True)
    tk = tp.tensor(k, device="cuda", requires_grad=True)
    tv = tp.tensor(v, device="cuda", requires_grad=True)
    out = F.scaled_dot_product_attention(tq, tk, tv, is_causal=True, softcap=2.0)
    d_q, d_k, d_v = tp.autograd.grad(out, (tq, tk, tv), tp.tensor(g, device="cuda"))
    got = [x.detach().double().cpu().numpy() for x in (out, d_q, d_k, d_v)]
    _check(got, want, 5e-5)


@CUDA
@pytest.mark.parametrize("dialect", ["half", "bfloat"])
def test_cuda_private_flash_attention_softcap_roundtrip(dialect):
    dtype = tp.float16 if dialect == "half" else tp.bfloat16
    # The private flash contract aligns causal to the lower-right corner, so
    # equal query and key lengths let the top-left reference agree with it.
    _, q, k, v, g = _inputs(91, batch=2, heads=2, kv_heads=2, tq=13, skv=13, dim=64)
    want = _reference(q, k, v, g, True, None, 0.3, 2.5)
    # The private flash entry is (batch, sequence, heads, dim).
    qf, kf, vf, gf = (
        x.transpose(0, 2, 1, 3) for x in (q, k, v, g)
    )
    tq = tp.tensor(qf).to("cuda").to(dtype).requires_grad_(True)
    tk = tp.tensor(kf).to("cuda").to(dtype).requires_grad_(True)
    tv = tp.tensor(vf).to("cuda").to(dtype).requires_grad_(True)
    out = tp.ops.tp._flash_attention_forward(
        tq, tk, tv, None, None, qf.shape[1], kf.shape[1], 0.0, True, False,
        scale=0.3, softcap=2.5)[0]
    d_q, d_k, d_v = tp.autograd.grad(
        out, (tq, tk, tv), tp.tensor(gf).to("cuda").to(dtype))
    tol = 3e-2 if dtype == tp.float16 else 8e-2
    got = [
        x.detach().double().cpu().numpy()
        for x in (
            out.transpose(1, 2),
            d_q.transpose(1, 2),
            d_k.transpose(1, 2),
            d_v.transpose(1, 2),
        )
    ]
    _check(got, want, tol)


@CUDA
@pytest.mark.parametrize("dialect", ["half", "bfloat"])
@pytest.mark.parametrize("packed", [False, True])
@pytest.mark.parametrize("causal", [False, True])
def test_cuda_private_flash_softcap_grouped_backward(dialect, packed, causal):
    dtype = tp.float16 if dialect == "half" else tp.bfloat16
    _, q, k, v, g = _inputs(
        92, batch=2, heads=4, kv_heads=2, tq=7, skv=7, dim=64)
    want = _reference(q, k, v, g, causal, None, 0.3, 2.5)
    tol = 3e-2 if dtype == tp.float16 else 8e-2

    if not packed:
        qf, kf, vf, gf = (x.transpose(0, 2, 1, 3) for x in (q, k, v, g))
        tq = tp.tensor(qf).to("cuda").to(dtype).requires_grad_(True)
        tk = tp.tensor(kf).to("cuda").to(dtype).requires_grad_(True)
        tv = tp.tensor(vf).to("cuda").to(dtype).requires_grad_(True)
        out = tp.ops.tp._flash_attention_forward(
            tq, tk, tv, None, None, 7, 7, 0.0, causal, False,
            scale=0.3, softcap=2.5)[0]
        d_q, d_k, d_v = tp.autograd.grad(
            out, (tq, tk, tv), tp.tensor(gf).to("cuda").to(dtype))
        got = [
            x.transpose(1, 2).detach().double().cpu().numpy()
            for x in (out, d_q, d_k, d_v)
        ]
        _check(got, want, tol)
        return

    total = q.shape[0] * q.shape[2]
    qp = q.transpose(0, 2, 1, 3).reshape(total, 4, 64)
    kp = k.transpose(0, 2, 1, 3).reshape(total, 2, 64)
    vp = v.transpose(0, 2, 1, 3).reshape(total, 2, 64)
    gp = g.transpose(0, 2, 1, 3).reshape(total, 4, 64)
    bounds = tp.tensor([0, 7, total], dtype=tp.int32, device="cuda")
    tq = tp.tensor(qp).to("cuda").to(dtype).requires_grad_(True)
    tk = tp.tensor(kp).to("cuda").to(dtype).requires_grad_(True)
    tv = tp.tensor(vp).to("cuda").to(dtype).requires_grad_(True)
    out = tp.ops.tp._flash_attention_forward(
        tq, tk, tv, bounds, bounds, 7, 7, 0.0, causal, False,
        scale=0.3, softcap=2.5)[0]
    d_q, d_k, d_v = tp.autograd.grad(
        out, (tq, tk, tv), tp.tensor(gp).to("cuda").to(dtype))
    got = [x.detach().double().cpu().numpy() for x in (out, d_q, d_k, d_v)]
    flat_want = [
        want[0].transpose(0, 2, 1, 3).reshape(total, 4, 64),
        want[1].transpose(0, 2, 1, 3).reshape(total, 4, 64),
        want[2].transpose(0, 2, 1, 3).reshape(total, 2, 64),
        want[3].transpose(0, 2, 1, 3).reshape(total, 2, 64),
    ]
    for i in range(2):
        start, stop = i * 7, (i + 1) * 7
        for name, actual, expected in zip(
            ("out", "dq", "dk", "dv"), got, flat_want
        ):
            error = (
                np.abs(actual[start:stop] - expected[start:stop]).max()
                / max(1.0, np.abs(expected[start:stop]).max())
            )
            assert error < tol, (name, i, error)
