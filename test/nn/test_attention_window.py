"""Fused sliding-window forward and backward attention.

The flash schedule measures its window from the lower-right diagonal and the
memory-efficient contract keeps the last ``window_size`` keys at or before its
own diagonal.  Both are checked through the fused fp16/bf16 entries against a
float64 reference, including rectangular query/key runs and an unbounded side.
"""

import numpy as np
import pytest

import tensorplay as tp


CUDA = pytest.mark.skipif(not tp.cuda.is_available(), reason="CUDA only")
TOL = {tp.float16: (3e-2, 2e-2), tp.bfloat16: (8e-2, 4e-2)}


def _keep_mask(lq, lk, *, left=None, right=None, diagonal=0):
    rows = np.arange(lq, dtype=np.int64)[:, None]
    cols = np.arange(lk, dtype=np.int64)[None, :]
    keep = np.ones((lq, lk), dtype=bool)
    if left is not None and left >= 0:
        keep &= cols >= rows + diagonal - left
    if right is not None and right >= 0:
        keep &= cols <= rows + diagonal + right
    return keep


def _efficient_keep_mask(lq, lk, mask_type, window_size):
    offset = lk - lq if mask_type == 2 else 0
    keep = np.ones((lq, lk), dtype=bool)
    if mask_type != 0:
        rows = np.arange(lq, dtype=np.int64)[:, None]
        cols = np.arange(lk, dtype=np.int64)[None, :]
        keep &= cols <= rows + offset
    if window_size is not None and window_size > 0:
        rows = np.arange(lq, dtype=np.int64)[:, None]
        cols = np.arange(lk, dtype=np.int64)[None, :]
        keep &= cols > rows + offset - window_size
    return keep


def _reference(q, k, v, keep, scale, grad_out=None):
    """Batched sequence-major attention over a per-batch-shared keep mask."""
    q = np.asarray(q, dtype=np.float64)
    k = np.asarray(k, dtype=np.float64)
    v = np.asarray(v, dtype=np.float64)
    batch, lq, hq, dim = q.shape
    lk, hk = k.shape[1], k.shape[2]
    group = hq // hk
    lse = np.zeros((batch, hq, lq), dtype=np.float64)
    out = np.zeros((batch, lq, hq, dim), dtype=np.float64)
    if grad_out is not None:
        go_all = np.asarray(grad_out, dtype=np.float64)
        dq = np.zeros_like(q)
        dk = np.zeros_like(k)
        dv = np.zeros_like(v)
        grads = (dq, dk, dv)
    else:
        grads = None
    allowed = np.asarray(keep, dtype=bool)[None, :, :]
    for row in range(batch):
        q_i = q[row].transpose(1, 0, 2)
        k_i = np.repeat(k[row].transpose(1, 0, 2), group, axis=0)
        v_i = np.repeat(v[row].transpose(1, 0, 2), group, axis=0)
        logits = q_i @ k_i.transpose(0, 2, 1) * scale
        logits = np.where(allowed, logits, -np.inf)
        top = logits.max(axis=-1, keepdims=True)
        dead = np.isneginf(top)
        weights = np.exp(logits - np.where(dead, 0.0, top))
        total = weights.sum(axis=-1, keepdims=True)
        probs = np.where(dead, 0.0, weights / np.where(dead, 1.0, total))
        out[row] = (probs @ v_i).transpose(1, 0, 2)
        lse[row] = np.where(
            dead[..., 0],
            np.inf,
            top[..., 0] + np.log(np.where(dead[..., 0], 1.0, total[..., 0])),
        )
        if grad_out is not None:
            go_i = go_all[row].transpose(1, 0, 2)
            grad_v_i = probs.transpose(0, 2, 1) @ go_i
            grad_p = go_i @ v_i.transpose(0, 2, 1)
            delta = np.sum(go_i * out[row].transpose(1, 0, 2), axis=-1, keepdims=True)
            grad_scores = probs * (grad_p - delta)
            grad_q_i = (grad_scores @ k_i) * scale
            grad_k_i = (grad_scores.transpose(0, 2, 1) @ q_i) * scale
            dq[row] = grad_q_i.transpose(1, 0, 2)
            grad_k_i = grad_k_i.reshape(hk, group, lk, dim).sum(axis=1)
            dk[row] = grad_k_i.transpose(1, 0, 2)
            grad_v_i = grad_v_i.reshape(hk, group, lk, dim).sum(axis=1)
            dv[row] = grad_v_i.transpose(1, 0, 2)
    return out, lse, grads


def _check_tensor(name, got, want, tol):
    got = np.asarray(got, dtype=np.float64)
    want = np.asarray(want, dtype=np.float64)
    got_inf = np.isinf(got)
    want_inf = np.isinf(want)
    assert np.array_equal(got_inf, want_inf), f"{name}: infinite entries differ"
    if got_inf.any():
        assert np.array_equal(np.sign(got[got_inf]), np.sign(want[want_inf])), (
            f"{name}: infinite signs differ"
        )
    finite = ~want_inf
    if not finite.any():
        return
    error = np.abs(got[finite] - want[finite]).max() / max(
        1.0, np.abs(want[finite]).max()
    )
    assert error < tol, f"{name}: {error}"


def _as_tensor(array, dtype):
    return tp.tensor(array, device="cuda").to(dtype)


@CUDA
@pytest.mark.parametrize("dtype", [tp.float16, tp.bfloat16])
@pytest.mark.parametrize(
    "lq,lk,window",
    [
        (9, 5, (2, 3)),
        (5, 9, (-1, 4)),
        (9, 5, (2, -1)),
        (12, 20, (2, 0)),
        (9, 5, (2, 0)),
        (8, 8, (3, 1)),
    ],
)
def test_flash_fused_window_forward_and_backward(dtype, lq, lk, window):
    """The flash contract keeps a window's visible keys and gradients fused.

    Both diagonal offsets and both unbounded sides are exercised, including a
    query run longer than the key run so the lower-right diagonal is negative.
    """
    rng = np.random.RandomState(101 + lq * 7 + lk)
    batch, heads_q, heads_k, dim = 2, 4, 2, 64
    q = (rng.randn(batch, lq, heads_q, dim) * 0.3).astype(np.float32)
    k = (rng.randn(batch, lk, heads_k, dim) * 0.3).astype(np.float32)
    v = (rng.randn(batch, lk, heads_k, dim) * 0.3).astype(np.float32)
    grad_out = (rng.randn(batch, lq, heads_q, dim) * 0.3).astype(np.float32)
    left, right = window
    keep = _keep_mask(
        lq, lk, left=left, right=right, diagonal=lk - lq
    )
    want_out, want_lse, want_grads = _reference(
        q, k, v, keep, scale=0.2, grad_out=grad_out
    )
    q_t = _as_tensor(q, dtype)
    k_t = _as_tensor(k, dtype)
    v_t = _as_tensor(v, dtype)
    go_t = _as_tensor(grad_out, dtype)
    out, lse, rng_state, unused, _ = tp.ops.tp._flash_attention_forward(
        q_t, k_t, v_t, None, None, lq, lk, 0.0, False, False, scale=0.2,
        window_size_left=left, window_size_right=right,
    )
    tol, lse_tol = TOL[dtype]
    _check_tensor("output", out.double().cpu().numpy(), want_out, tol)
    _check_tensor("lse", lse.double().cpu().numpy(), want_lse, lse_tol)
    dq, dk, dv = tp.ops.tp._flash_attention_backward(
        go_t, q_t, k_t, v_t, out, lse, tp.Tensor(), tp.Tensor(),
        lq, lk, 0.0, False, rng_state, unused, scale=0.2,
        window_size_left=left, window_size_right=right,
    )
    _check_tensor("dq", dq.double().cpu().numpy(), want_grads[0], tol)
    _check_tensor("dk", dk.double().cpu().numpy(), want_grads[1], tol)
    _check_tensor("dv", dv.double().cpu().numpy(), want_grads[2], tol)


@CUDA
@pytest.mark.parametrize("dtype", [tp.float16, tp.bfloat16])
@pytest.mark.parametrize("window", [(2, 3), (2, 0), (-1, 2)])
def test_flash_packed_window_forward_and_backward(dtype, window):
    """Packed flash sequences derive their own lower-right diagonal per window."""
    rng = np.random.RandomState(121 + window[0] + 3 * window[1])
    q_lengths, k_lengths = [3, 5], [5, 9]
    heads_q, heads_k, dim = 4, 2, 64
    total_q, total_k = sum(q_lengths), sum(k_lengths)
    q = (rng.randn(total_q, heads_q, dim) * 0.3).astype(np.float32)
    k = (rng.randn(total_k, heads_k, dim) * 0.3).astype(np.float32)
    v = (rng.randn(total_k, heads_k, dim) * 0.3).astype(np.float32)
    grad_out = (rng.randn(total_q, heads_q, dim) * 0.3).astype(np.float32)
    cum_q = np.concatenate([[0], np.cumsum(q_lengths)]).astype(np.int32)
    cum_k = np.concatenate([[0], np.cumsum(k_lengths)]).astype(np.int32)
    left, right = window
    want_out = np.zeros_like(q, dtype=np.float64)
    want_lse = np.zeros((heads_q, total_q), dtype=np.float64)
    want_grads = [
        np.zeros_like(q, dtype=np.float64),
        np.zeros_like(k, dtype=np.float64),
        np.zeros_like(v, dtype=np.float64),
    ]
    for seq, (lq, lk) in enumerate(zip(q_lengths, k_lengths)):
        sq, sk = int(cum_q[seq]), int(cum_k[seq])
        keep = _keep_mask(lq, lk, left=left, right=right, diagonal=lk - lq)
        out_i, lse_i, grads_i = _reference(
            q[sq : sq + lq][None], k[sk : sk + lk][None],
            v[sk : sk + lk][None], keep, scale=0.2,
            grad_out=grad_out[sq : sq + lq][None],
        )
        want_out[sq : sq + lq] = out_i[0]
        want_lse[:, sq : sq + lq] = lse_i[0]
        want_grads[0][sq : sq + lq] = grads_i[0][0]
        want_grads[1][sk : sk + lk] = grads_i[1][0]
        want_grads[2][sk : sk + lk] = grads_i[2][0]
    q_t = _as_tensor(q, dtype)
    k_t = _as_tensor(k, dtype)
    v_t = _as_tensor(v, dtype)
    go_t = _as_tensor(grad_out, dtype)
    cq = tp.tensor(cum_q, device="cuda")
    ck = tp.tensor(cum_k, device="cuda")
    out, lse, rng_state, unused, _ = tp.ops.tp._flash_attention_forward(
        q_t, k_t, v_t, cq, ck, max(q_lengths), max(k_lengths), 0.0, False,
        False, scale=0.2, window_size_left=left, window_size_right=right,
    )
    tol, lse_tol = TOL[dtype]
    _check_tensor("output", out.double().cpu().numpy(), want_out, tol)
    _check_tensor("lse", lse.double().cpu().numpy(), want_lse, lse_tol)
    dq, dk, dv = tp.ops.tp._flash_attention_backward(
        go_t, q_t, k_t, v_t, out, lse, cq, ck, max(q_lengths), max(k_lengths),
        0.0, False, rng_state, unused, scale=0.2,
        window_size_left=left, window_size_right=right,
    )
    _check_tensor("dq", dq.double().cpu().numpy(), want_grads[0], tol)
    _check_tensor("dk", dk.double().cpu().numpy(), want_grads[1], tol)
    _check_tensor("dv", dv.double().cpu().numpy(), want_grads[2], tol)


@CUDA
@pytest.mark.parametrize("dtype", [tp.float16, tp.bfloat16])
@pytest.mark.parametrize("lq,lk", [(5, 9), (9, 5), (8, 8)])
@pytest.mark.parametrize("mask_type", [0, 1, 2])
@pytest.mark.parametrize("window_size", [1, 4])
def test_efficient_fused_window_forward_and_backward(
    dtype, lq, lk, mask_type, window_size
):
    """The memory-efficient band is the last window_size keys before its diagonal."""
    rng = np.random.RandomState(131 + lq * 5 + lk + mask_type)
    batch, heads_q, heads_k, dim = 2, 4, 2, 64
    q = (rng.randn(batch, lq, heads_q, dim) * 0.3).astype(np.float32)
    k = (rng.randn(batch, lk, heads_k, dim) * 0.3).astype(np.float32)
    v = (rng.randn(batch, lk, heads_k, dim) * 0.3).astype(np.float32)
    grad_out = (rng.randn(batch, lq, heads_q, dim) * 0.3).astype(np.float32)
    keep = _efficient_keep_mask(lq, lk, mask_type, window_size)
    want_out, want_lse, want_grads = _reference(
        q, k, v, keep, scale=0.2, grad_out=grad_out
    )
    q_t = _as_tensor(q, dtype)
    k_t = _as_tensor(k, dtype)
    v_t = _as_tensor(v, dtype)
    go_t = _as_tensor(grad_out, dtype)
    out, lse, seed, offset, max_q, max_k = tp.ops.tp._efficient_attention_forward(
        q_t, k_t, v_t, None, None, None, None, None, 0.0, mask_type, True,
        scale=0.2, window_size=window_size,
    )
    assert (max_q, max_k) == (lq, lk)
    tol, lse_tol = TOL[dtype]
    _check_tensor("output", out.double().cpu().numpy(), want_out, tol)
    got_lse = lse.double().cpu().numpy()
    _check_tensor("lse", got_lse[..., :lq], want_lse, lse_tol)
    if lse.shape[-1] > lq:
        assert bool((lse[..., lq:] == float("inf")).all())
    dq, dk, dv, dbias = tp.ops.tp._efficient_attention_backward(
        go_t, q_t, k_t, v_t, None, out, None, None, lq, lk, lse, 0.0,
        seed, offset, mask_type, False, scale=0.2, window_size=window_size,
    )
    assert not dbias.defined()
    _check_tensor("dq", dq.double().cpu().numpy(), want_grads[0], tol)
    _check_tensor("dk", dk.double().cpu().numpy(), want_grads[1], tol)
    _check_tensor("dv", dv.double().cpu().numpy(), want_grads[2], tol)


@CUDA
@pytest.mark.parametrize("dtype", [tp.float16, tp.bfloat16])
@pytest.mark.parametrize("mask_type", [1, 2])
def test_efficient_packed_window_forward_and_backward(dtype, mask_type):
    """Packed sequences keep their own boundaries and window per sequence."""
    rng = np.random.RandomState(151 + mask_type)
    q_lengths, k_lengths = [3, 5], [5, 9]
    heads_q, heads_k, dim = 4, 2, 64
    total_q, total_k = sum(q_lengths), sum(k_lengths)
    q = (rng.randn(total_q, heads_q, dim) * 0.3).astype(np.float32)
    k = (rng.randn(total_k, heads_k, dim) * 0.3).astype(np.float32)
    v = (rng.randn(total_k, heads_k, dim) * 0.3).astype(np.float32)
    grad_out = (rng.randn(total_q, heads_q, dim) * 0.3).astype(np.float32)
    cum_q = np.concatenate([[0], np.cumsum(q_lengths)]).astype(np.int32)
    cum_k = np.concatenate([[0], np.cumsum(k_lengths)]).astype(np.int32)
    want_out = np.zeros_like(q, dtype=np.float64)
    want_grads = [
        np.zeros_like(q, dtype=np.float64),
        np.zeros_like(k, dtype=np.float64),
        np.zeros_like(v, dtype=np.float64),
    ]
    for seq, (lq, lk) in enumerate(zip(q_lengths, k_lengths)):
        sq, sk = int(cum_q[seq]), int(cum_k[seq])
        keep = _efficient_keep_mask(lq, lk, mask_type, 2)
        out_i, _, grads_i = _reference(
            q[sq : sq + lq][None], k[sk : sk + lk][None],
            v[sk : sk + lk][None], keep, scale=0.2,
            grad_out=grad_out[sq : sq + lq][None],
        )
        want_out[sq : sq + lq] = out_i[0]
        want_grads[0][sq : sq + lq] = grads_i[0][0]
        want_grads[1][sk : sk + lk] = grads_i[1][0]
        want_grads[2][sk : sk + lk] = grads_i[2][0]
    q_t = _as_tensor(q, dtype)
    k_t = _as_tensor(k, dtype)
    v_t = _as_tensor(v, dtype)
    go_t = _as_tensor(grad_out, dtype)
    cq = tp.tensor(cum_q, device="cuda")
    ck = tp.tensor(cum_k, device="cuda")
    max_lq, max_lk = max(q_lengths), max(k_lengths)
    out, lse, seed, offset, *_ = tp.ops.tp._efficient_attention_forward(
        q_t, k_t, v_t, None, cq, ck, max_lq, max_lk, 0.0, mask_type, True,
        scale=0.2, window_size=2,
    )
    tol, _ = TOL[dtype]
    _check_tensor("output", out.double().cpu().numpy(), want_out, tol)
    dq, dk, dv, dbias = tp.ops.tp._efficient_attention_backward(
        go_t, q_t, k_t, v_t, None, out, cq, ck, max_lq, max_lk, lse, 0.0,
        seed, offset, mask_type, False, scale=0.2, window_size=2,
    )
    assert not dbias.defined()
    _check_tensor("dq", dq.double().cpu().numpy(), want_grads[0], tol)
    _check_tensor("dk", dk.double().cpu().numpy(), want_grads[1], tol)
    _check_tensor("dv", dv.double().cpu().numpy(), want_grads[2], tol)
