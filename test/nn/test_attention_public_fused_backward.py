"""Public SDPA backward through the fused schedule.

The public forward hands fp16/bf16 calls with grouped heads, a rectangular
context, an explicit normalizer or a logit softcap to the fused CUDA schedule.
Backward recomputes the saved output and row constant and runs the shared
fused kernel, with the public contract's upper-left causal diagonal.  These
check that route against a float64 reference, including a key run past the
query length whose trailing key blocks are dead under the upper-left mask.
"""

import numpy as np
import pytest

import tensorplay as tp


CUDA = pytest.mark.skipif(not tp.cuda.is_available(), reason="CUDA only")
TOL = {tp.float16: (3e-2, 2e-2), tp.bfloat16: (8e-2, 4e-2)}


def _reference(q, k, v, grad_out, *, causal, scale, softcap=None):
    q = np.asarray(q, dtype=np.float64)
    k = np.asarray(k, dtype=np.float64)
    v = np.asarray(v, dtype=np.float64)
    go = np.asarray(grad_out, dtype=np.float64)
    group = q.shape[1] // k.shape[1]
    hk, lk, dim = k.shape[1], k.shape[2], k.shape[3]
    if group > 1:
        k = np.repeat(k, group, axis=1)
        v = np.repeat(v, group, axis=1)
    factor = 1.0 / np.sqrt(q.shape[-1]) if scale is None else scale
    scores = (q @ k.transpose(0, 1, 3, 2)) * factor
    deriv = np.ones_like(scores)
    if softcap is not None and softcap > 0.0:
        t = np.tanh(scores / softcap)
        scores = softcap * t
        deriv = 1.0 - t * t
    if causal:
        rows = np.arange(q.shape[2])[:, None]
        cols = np.arange(k.shape[2])[None, :]
        scores = np.where(cols <= rows, scores, -np.inf)
    top = scores.max(axis=-1, keepdims=True)
    dead = np.isneginf(top)
    weights = np.exp(scores - np.where(dead, 0.0, top))
    total = weights.sum(axis=-1, keepdims=True)
    probs = np.where(dead, 0.0, weights / np.where(dead, 1.0, total))
    out = probs @ v
    d_probs = go @ v.transpose(0, 1, 3, 2)
    delta = (go * out).sum(axis=-1, keepdims=True)
    d_scores = probs * (d_probs - delta)
    d_z = d_scores * deriv
    d_q = (d_z @ k) * factor
    d_k = (d_z.transpose(0, 1, 3, 2) @ q) * factor
    d_v = probs.transpose(0, 1, 3, 2) @ go
    if group > 1:
        shape = (q.shape[0], hk, group, lk, dim)
        d_k = d_k.reshape(shape).sum(axis=2)
        d_v = d_v.reshape(shape).sum(axis=2)
    return out, d_q, d_k, d_v


def _check(name, got, want, tol):
    got = np.asarray(got, dtype=np.float64)
    want = np.asarray(want, dtype=np.float64)
    got_inf = np.isinf(got)
    want_inf = np.isinf(want)
    assert np.array_equal(got_inf, want_inf), f"{name}: infinite entries differ"
    finite = ~want_inf
    if not finite.any():
        return
    error = np.abs(got[finite] - want[finite]).max() / max(
        1.0, np.abs(want[finite]).max()
    )
    assert error < tol, f"{name}: {error}"


def _run_public(q, k, v, grad, *, dtype, causal, scale, softcap, gqa):
    q_t = tp.tensor(q, device="cuda").to(dtype).requires_grad_(True)
    k_t = tp.tensor(k, device="cuda").to(dtype).requires_grad_(True)
    v_t = tp.tensor(v, device="cuda").to(dtype).requires_grad_(True)
    go_t = tp.tensor(grad, device="cuda").to(dtype)
    out = tp.scaled_dot_product_attention(
        q_t, k_t, v_t, is_causal=causal, scale=scale, enable_gqa=gqa,
        softcap=softcap,
    )
    grads = tp.autograd.grad(out, (q_t, k_t, v_t), go_t)
    return [out.detach(), *(g.detach() for g in grads)]


@CUDA
@pytest.mark.parametrize("dtype", [tp.float16, tp.bfloat16])
@pytest.mark.parametrize(
    "batch,hq,hkv,tq,tk,dim,causal,scale,gqa",
    [
        (2, 4, 4, 5, 9, 64, True, 0.2, False),
        (2, 4, 4, 8, 8, 64, False, None, False),
        (2, 4, 4, 9, 5, 64, False, 0.2, False),
        (2, 4, 2, 7, 11, 96, True, None, True),
        (1, 4, 2, 1, 512, 128, False, None, True),
        (2, 4, 2, 9, 5, 128, True, 0.3, True),
        (1, 2, 2, 8, 8, 192, False, None, False),
        (1, 2, 2, 8, 8, 256, True, None, False),
    ],
)
def test_public_fused_backward_shapes_scale_and_gqa(
    dtype, batch, hq, hkv, tq, tk, dim, causal, scale, gqa
):
    rng = np.random.RandomState(201 + tq + 3 * tk + dim)
    q = (rng.randn(batch, hq, tq, dim) * 0.3).astype(np.float32)
    k = (rng.randn(batch, hkv, tk, dim) * 0.3).astype(np.float32)
    v = (rng.randn(batch, hkv, tk, dim) * 0.3).astype(np.float32)
    grad = (rng.randn(batch, hq, tq, dim) * 0.3).astype(np.float32)
    want = _reference(q, k, v, grad, causal=causal, scale=scale)
    got = _run_public(
        q, k, v, grad, dtype=dtype, causal=causal, scale=scale, softcap=None,
        gqa=gqa,
    )
    tol, _ = TOL[dtype]
    for name, a, b in zip(("out", "dq", "dk", "dv"), got, want):
        expected_tol = (3e-2 if dtype == tp.float16 else 8e-2) if name == "out" else tol
        _check(name, a.double().cpu().numpy(), b, expected_tol)


@CUDA
@pytest.mark.parametrize("dtype", [tp.float16, tp.bfloat16])
@pytest.mark.parametrize("causal", [False, True])
def test_public_fused_backward_softcap_rectangular_grouped(dtype, causal):
    rng = np.random.RandomState(231 + int(causal))
    batch, hq, hkv, tq, tk, dim = 2, 4, 2, 11, 17, 64
    scale, softcap = 0.3, 2.5
    q = (rng.randn(batch, hq, tq, dim) * 0.3).astype(np.float32)
    k = (rng.randn(batch, hkv, tk, dim) * 0.3).astype(np.float32)
    v = (rng.randn(batch, hkv, tk, dim) * 0.3).astype(np.float32)
    grad = (rng.randn(batch, hq, tq, dim) * 0.3).astype(np.float32)
    want = _reference(
        q, k, v, grad, causal=causal, scale=scale, softcap=softcap
    )
    got = _run_public(
        q, k, v, grad, dtype=dtype, causal=causal, scale=scale,
        softcap=softcap, gqa=True,
    )
    tol, _ = TOL[dtype]
    for name, a, b in zip(("out", "dq", "dk", "dv"), got, want):
        expected_tol = (3e-2 if dtype == tp.float16 else 8e-2) if name == "out" else tol
        _check(name, a.double().cpu().numpy(), b, expected_tol)


@CUDA
@pytest.mark.parametrize("dtype", [tp.float16, tp.bfloat16])
def test_public_fused_backward_top_left_dead_key_blocks(dtype):
    """Keys past the query length see no row and must receive zero gradients."""
    rng = np.random.RandomState(241)
    batch, hq, hkv, tq, tk, dim = 2, 4, 2, 128, 256, 64
    q = (rng.randn(batch, hq, tq, dim) * 0.3).astype(np.float32)
    k = (rng.randn(batch, hkv, tk, dim) * 0.3).astype(np.float32)
    v = (rng.randn(batch, hkv, tk, dim) * 0.3).astype(np.float32)
    grad = (rng.randn(batch, hq, tq, dim) * 0.3).astype(np.float32)
    want = _reference(q, k, v, grad, causal=True, scale=0.2)
    got = _run_public(
        q, k, v, grad, dtype=dtype, causal=True, scale=0.2, softcap=None,
        gqa=True,
    )
    tol, _ = TOL[dtype]
    for name, a, b in zip(("out", "dq", "dk", "dv"), got, want):
        expected_tol = (3e-2 if dtype == tp.float16 else 8e-2) if name == "out" else tol
        _check(name, a.double().cpu().numpy(), b, expected_tol)
    dk = got[2].double().cpu().numpy()
    dv = got[3].double().cpu().numpy()
    assert np.abs(dk[:, :, tq:]).max() == 0.0
    assert np.abs(dv[:, :, tq:]).max() == 0.0


@CUDA
@pytest.mark.parametrize("dtype", [tp.float16, tp.bfloat16])
def test_public_fused_backward_accepts_interleaved_layout(dtype):
    rng = np.random.RandomState(251)
    batch, hq, tq, tk, dim = 2, 4, 7, 9, 64
    packed_q = (rng.randn(batch, tq, 3, hq, dim) * 0.3).astype(np.float32)
    packed_kv = (rng.randn(batch, tk, 3, hq, dim) * 0.3).astype(np.float32)
    q = packed_q[:, :, 0].transpose(0, 2, 1, 3)
    k = packed_kv[:, :, 1].transpose(0, 2, 1, 3)
    v = packed_kv[:, :, 2].transpose(0, 2, 1, 3)
    grad = (rng.randn(batch, hq, tq, dim) * 0.3).astype(np.float32)
    want = _reference(q, k, v, grad, causal=True, scale=0.2)
    q_pack = tp.tensor(packed_q, device="cuda").to(dtype)
    kv_pack = tp.tensor(packed_kv, device="cuda").to(dtype)
    go_t = tp.tensor(grad, device="cuda").to(dtype)
    q_t = q_pack[:, :, 0].transpose(1, 2).detach().requires_grad_(True)
    k_t = kv_pack[:, :, 1].transpose(1, 2).detach().requires_grad_(True)
    v_t = kv_pack[:, :, 2].transpose(1, 2).detach().requires_grad_(True)
    out = tp.scaled_dot_product_attention(
        q_t, k_t, v_t, is_causal=True, scale=0.2
    )
    dq, dk, dv = tp.autograd.grad(out, (q_t, k_t, v_t), go_t)
    tol, _ = TOL[dtype]
    _check("out", out.detach().double().cpu().numpy(), want[0],
           3e-2 if dtype == tp.float16 else 8e-2)
    _check("dq", dq.double().cpu().numpy(), want[1], tol)
    _check("dk", dk.double().cpu().numpy(), want[2], tol)
    _check("dv", dv.double().cpu().numpy(), want[3], tol)


@CUDA
@pytest.mark.parametrize("case", ["scale", "grouped", "rectangular", "softcap"])
def test_public_fused_backward_does_not_dispatch_composed_math(case):
    import os
    import sys

    sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
    from test_python_dispatch import RecordingMode

    rng = np.random.RandomState(261)
    batch, hq, hkv, tq, tk, dim = 1, 4, 4, 5, 7, 64
    if case == "grouped":
        hkv = 2
    if case == "rectangular":
        tq, tk = 5, 9
    kwargs = {}
    if case in ("scale", "rectangular"):
        kwargs["scale"] = 0.2
    if case == "grouped":
        kwargs["enable_gqa"] = True
    if case == "softcap":
        kwargs["softcap"] = 2.0
    q = tp.tensor(
        (rng.randn(batch, hq, tq, dim) * 0.3).astype(np.float32),
        device="cuda",
    ).half().requires_grad_(True)
    k = tp.tensor(
        (rng.randn(batch, hkv, tk, dim) * 0.3).astype(np.float32),
        device="cuda",
    ).half().requires_grad_(True)
    v = tp.tensor(
        (rng.randn(batch, hkv, tk, dim) * 0.3).astype(np.float32),
        device="cuda",
    ).half().requires_grad_(True)
    go = tp.randn(batch, hq, tq, dim, device="cuda").half()
    with RecordingMode() as mode:
        out = tp.scaled_dot_product_attention(q, k, v, is_causal=True, **kwargs)
        tp.autograd.grad(out, (q, k, v), go)
    names = mode.names()
    assert "scaled_dot_product_attention.default" in names
    assert "scaled_dot_product_attention_backward.default" in names
    composed = {"matmul.default", "bmm.default", "softmax.default", "exp.default"}
    assert not (composed & set(names)), names
