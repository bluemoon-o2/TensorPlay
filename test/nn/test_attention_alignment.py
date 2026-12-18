"""Fused top-left causal alignment and memory-efficient attention backward.

The flash contract measures its causal diagonal from the lower-right corner,
while the memory-efficient and cuDNN contracts measure it from the upper-left.
Packed and paged calls cannot borrow the query length for a rectangular key
run, so these check the stray corners, dead rows and gradients against a
float64 reference on CPU and the fused CUDA schedules.
"""

import numpy as np
import pytest

import tensorplay as tp


CUDA = pytest.mark.skipif(not tp.cuda.is_available(), reason="CUDA only")


def _as_tensor(array, device, dtype=None):
    tensor = tp.tensor(array, device=device)
    return tensor.to(dtype) if dtype is not None else tensor


def _reference(q, k, v, *, mask_type, scale, grad_out=None, top_left=None):
    """Per-batch attention and its gradients in float64.

    ``mask_type`` uses the memory-efficient codes: 0 no mask, 1 upper-left
    causal, 2 lower-right causal.  A cuDNN call can instead pass ``top_left``
    for its boolean causal flag.  Inputs are sequence-major ``(L, H, D)``
    entries in a batch list.
    """
    if top_left is not None:
        mask_type = 1 if top_left else 0
    q = np.asarray(q, dtype=np.float64)
    k = np.asarray(k, dtype=np.float64)
    v = np.asarray(v, dtype=np.float64)
    batch, lq, hq, d = q.shape
    lk, hk = k.shape[1], k.shape[2]
    group = hq // hk
    out = np.zeros((batch, lq, hq, d), dtype=np.float64)
    lse = np.zeros((batch, hq, lq), dtype=np.float64)
    grads = None
    if grad_out is not None:
        go_all = np.asarray(grad_out, dtype=np.float64)
        dq = np.zeros_like(q)
        dk = np.zeros_like(k)
        dv = np.zeros_like(v)
        grads = (dq, dk, dv)
    for row in range(batch):
        q_i = q[row].transpose(1, 0, 2)
        k_i = np.repeat(k[row].transpose(1, 0, 2), group, axis=0)
        v_i = np.repeat(v[row].transpose(1, 0, 2), group, axis=0)
        logits = q_i @ k_i.transpose(0, 2, 1) * scale
        if mask_type == 1:
            rows = np.arange(lq)[:, None]
            cols = np.arange(lk)[None, :]
            logits = np.where(cols <= rows, logits, -np.inf)
        elif mask_type == 2:
            rows = np.arange(lq)[:, None]
            cols = np.arange(lk)[None, :]
            logits = np.where(cols <= rows + (lk - lq), logits, -np.inf)
        top = logits.max(axis=-1, keepdims=True)
        dead = np.isneginf(top)
        weights = np.exp(logits - np.where(dead, 0.0, top))
        total = weights.sum(axis=-1, keepdims=True)
        probs = np.where(dead, 0.0, weights / np.where(dead, 1.0, total))
        out[row] = (probs @ v_i).transpose(1, 0, 2)
        lse[row] = np.where(
            dead[..., 0], np.inf, top[..., 0] + np.log(np.where(dead[..., 0], 1.0, total[..., 0]))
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
            grad_k_i = grad_k_i.reshape(hk, group, lk, d).sum(axis=1)
            dk[row] = grad_k_i.transpose(1, 0, 2)
            grad_v_i = grad_v_i.reshape(hk, group, lk, d).sum(axis=1)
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
    error = np.abs(got[finite] - want[finite]).max() / max(1.0, np.abs(want[finite]).max())
    assert error < tol, f"{name}: {error}"


TOL = {tp.float16: (3e-2, 2e-2), tp.bfloat16: (8e-2, 4e-2)}


@CUDA
@pytest.mark.parametrize("dtype", [tp.float16, tp.bfloat16])
@pytest.mark.parametrize("lq,lk", [(5, 9), (9, 5), (8, 8)])
@pytest.mark.parametrize("mask_type", [0, 1, 2])
def test_efficient_forward_and_backward_follow_mask_alignment(dtype, lq, lk, mask_type):
    rng = np.random.RandomState(40)
    batch, heads_q, heads_k, dim = 2, 4, 2, 64
    q = (rng.randn(batch, lq, heads_q, dim) * 0.3).astype(np.float32)
    k = (rng.randn(batch, lk, heads_k, dim) * 0.3).astype(np.float32)
    v = (rng.randn(batch, lk, heads_k, dim) * 0.3).astype(np.float32)
    grad_out = (rng.randn(batch, lq, heads_q, dim) * 0.3).astype(np.float32)
    want_out, want_lse, want_grads = _reference(
        q, k, v, mask_type=mask_type, scale=0.2, grad_out=grad_out
    )
    q_t = _as_tensor(q, "cuda", dtype)
    k_t = _as_tensor(k, "cuda", dtype)
    v_t = _as_tensor(v, "cuda", dtype)
    go_t = _as_tensor(grad_out, "cuda", dtype)
    out, lse, seed, offset, max_q, max_k = tp.ops.tp._efficient_attention_forward(
        q_t, k_t, v_t, None, None, None, None, None, 0.0, mask_type, True, scale=0.2
    )
    assert (max_q, max_k) == (lq, lk)
    tol, lse_tol = TOL[dtype]
    _check_tensor("output", out.double().cpu().numpy(), want_out, tol)
    got_lse = lse.double().cpu().numpy()
    _check_tensor("lse", got_lse[..., :lq], want_lse, lse_tol)
    if lse.shape[-1] > lq:
        assert bool((lse[..., lq:] == float("inf")).all())
    dq, dk, dv, dbias = tp.ops.tp._efficient_attention_backward(
        go_t, q_t, k_t, v_t, None, out, None, None, lq, lk, lse, 0.0, seed,
        offset, mask_type, False, scale=0.2,
    )
    assert not dbias.defined()
    _check_tensor("dq", dq.double().cpu().numpy(), want_grads[0], tol)
    _check_tensor("dk", dk.double().cpu().numpy(), want_grads[1], tol)
    _check_tensor("dv", dv.double().cpu().numpy(), want_grads[2], tol)


@CUDA
@pytest.mark.parametrize("dtype", [tp.float16, tp.bfloat16])
def test_efficient_top_left_causal_zeroes_dead_key_blocks_in_backward(dtype):
    """A key tile past the query length sees no query under top-left causal.

    Its backward block loops over no query row at all, so it has to write zero
    gradients instead of racing to the epilogue with cleared accumulators.
    """
    # Both lengths are whole tile multiples, so the even-length schedule does
    # not enter the zero branch by accident: the whole dead key tile must be
    # handled on the top-left diagonal alone.
    rng = np.random.RandomState(44)
    batch, heads, lq, lk, dim = 1, 2, 128, 256, 64
    q = (rng.randn(batch, lq, heads, dim) * 0.3).astype(np.float32)
    k = (rng.randn(batch, lk, heads, dim) * 0.3).astype(np.float32)
    v = (rng.randn(batch, lk, heads, dim) * 0.3).astype(np.float32)
    grad_out = (rng.randn(batch, lq, heads, dim) * 0.3).astype(np.float32)
    want_out, want_lse, want_grads = _reference(
        q, k, v, mask_type=1, scale=0.2, grad_out=grad_out
    )
    q_t = _as_tensor(q, "cuda", dtype)
    k_t = _as_tensor(k, "cuda", dtype)
    v_t = _as_tensor(v, "cuda", dtype)
    go_t = _as_tensor(grad_out, "cuda", dtype)
    out, lse, seed, offset, *_ = tp.ops.tp._efficient_attention_forward(
        q_t, k_t, v_t, None, None, None, None, None, 0.0, 1, True, scale=0.2
    )
    tol, lse_tol = TOL[dtype]
    _check_tensor("output", out.double().cpu().numpy(), want_out, tol)
    _check_tensor("lse", lse.double().cpu().numpy()[..., :lq], want_lse, lse_tol)
    dq, dk, dv, dbias = tp.ops.tp._efficient_attention_backward(
        go_t, q_t, k_t, v_t, None, out, None, None, lq, lk, lse, 0.0, seed,
        offset, 1, False, scale=0.2,
    )
    assert not dbias.defined()
    _check_tensor("dq", dq.double().cpu().numpy(), want_grads[0], tol)
    _check_tensor("dk", dk.double().cpu().numpy(), want_grads[1], tol)
    _check_tensor("dv", dv.double().cpu().numpy(), want_grads[2], tol)
    assert dk.double().cpu().numpy()[:, lq:].max() == 0.0
    assert dv.double().cpu().numpy()[:, lq:].max() == 0.0
    assert dk.double().cpu().numpy()[:, lq:].min() == 0.0
    assert dv.double().cpu().numpy()[:, lq:].min() == 0.0


@CUDA
@pytest.mark.parametrize("dtype", [tp.float16, tp.bfloat16])
@pytest.mark.parametrize("causal", [False, True])
def test_cudnn_dense_forward_and_backward_top_left_causal(dtype, causal):
    rng = np.random.RandomState(45)
    batch, heads_q, heads_k, lq, lk, dim = 2, 4, 2, 5, 9, 64
    q = (rng.randn(batch, heads_q, lq, dim) * 0.3).astype(np.float32)
    k = (rng.randn(batch, heads_k, lk, dim) * 0.3).astype(np.float32)
    v = (rng.randn(batch, heads_k, lk, dim) * 0.3).astype(np.float32)
    grad_out = (rng.randn(batch, heads_q, lq, dim) * 0.3).astype(np.float32)
    want_out, want_lse, want_grads = _reference(
        q.transpose(0, 2, 1, 3), k.transpose(0, 2, 1, 3),
        v.transpose(0, 2, 1, 3), mask_type=0, top_left=causal, scale=0.2,
        grad_out=grad_out.transpose(0, 2, 1, 3),
    )
    want_out = want_out.transpose(0, 2, 1, 3)
    want_grads = tuple(g.transpose(0, 2, 1, 3) for g in want_grads)
    q_t = _as_tensor(q, "cuda", dtype)
    k_t = _as_tensor(k, "cuda", dtype)
    v_t = _as_tensor(v, "cuda", dtype)
    go_t = _as_tensor(grad_out, "cuda", dtype)
    fields = tp.ops.tp._cudnn_attention_forward(
        q_t, k_t, v_t, None, None, None, lq, lk, True, 0.0, causal, False,
        scale=0.2,
    )
    out, lse = fields[0], fields[1]
    tol, lse_tol = TOL[dtype]
    _check_tensor("output", out.double().cpu().numpy(), want_out, tol)
    _check_tensor("lse", lse.double().cpu().numpy()[..., 0], want_lse, lse_tol)
    dq, dk, dv = tp.ops.tp._cudnn_attention_backward(
        go_t, q_t, k_t, v_t, out, lse, fields[6], fields[7], tp.Tensor(),
        tp.Tensor(), tp.Tensor(), lq, lk, 0.0, causal, scale=0.2,
    )
    _check_tensor("dq", dq.double().cpu().numpy(), want_grads[0], tol)
    _check_tensor("dk", dk.double().cpu().numpy(), want_grads[1], tol)
    _check_tensor("dv", dv.double().cpu().numpy(), want_grads[2], tol)


@CUDA
@pytest.mark.parametrize("dtype", [tp.float16, tp.bfloat16])
@pytest.mark.parametrize("mask_type", [1, 2])
def test_efficient_packed_forward_and_backward(dtype, mask_type):
    rng = np.random.RandomState(41)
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
    want_grads = [np.zeros_like(q, dtype=np.float64), np.zeros_like(k, dtype=np.float64),
                  np.zeros_like(v, dtype=np.float64)]
    for seq, (lq, lk) in enumerate(zip(q_lengths, k_lengths)):
        sq, sk = int(cum_q[seq]), int(cum_k[seq])
        out_i, _, grads_i = _reference(
            q[sq : sq + lq][None], k[sk : sk + lk][None], v[sk : sk + lk][None],
            mask_type=mask_type, scale=0.2, grad_out=grad_out[sq : sq + lq][None],
        )
        want_out[sq : sq + lq] = out_i[0]
        want_grads[0][sq : sq + lq] = grads_i[0][0]
        want_grads[1][sk : sk + lk] = grads_i[1][0]
        want_grads[2][sk : sk + lk] = grads_i[2][0]
    q_t = _as_tensor(q, "cuda", dtype)
    k_t = _as_tensor(k, "cuda", dtype)
    v_t = _as_tensor(v, "cuda", dtype)
    go_t = _as_tensor(grad_out, "cuda", dtype)
    cq = _as_tensor(cum_q, "cuda")
    ck = _as_tensor(cum_k, "cuda")
    max_lq, max_lk = max(q_lengths), max(k_lengths)
    out_fast = tp.ops.tp._efficient_attention_forward(
        q_t, k_t, v_t, None, cq, ck, max_lq, max_lk, 0.0, mask_type, False,
        scale=0.2,
    )[0]
    out, lse, seed, offset, *_ = tp.ops.tp._efficient_attention_forward(
        q_t, k_t, v_t, None, cq, ck, max_lq, max_lk, 0.0, mask_type, True,
        scale=0.2,
    )
    tol, _ = TOL[dtype]
    _check_tensor("fast output", out_fast.double().cpu().numpy(), want_out, tol)
    _check_tensor("output", out.double().cpu().numpy(), want_out, tol)
    dq, dk, dv, dbias = tp.ops.tp._efficient_attention_backward(
        go_t, q_t, k_t, v_t, None, out, cq, ck, max_lq, max_lk, lse, 0.0,
        seed, offset, mask_type, False, scale=0.2,
    )
    assert not dbias.defined()
    _check_tensor("dq", dq.double().cpu().numpy(), want_grads[0], tol)
    _check_tensor("dk", dk.double().cpu().numpy(), want_grads[1], tol)
    _check_tensor("dv", dv.double().cpu().numpy(), want_grads[2], tol)


@CUDA
@pytest.mark.parametrize("dtype", [tp.float16, tp.bfloat16])
@pytest.mark.parametrize("lq,lk", [(5, 9), (9, 5)])
def test_cudnn_fallback_uses_top_left_causal(dtype, lq, lk):
    rng = np.random.RandomState(42)
    batch, heads, dim = 2, 4, 64
    q = (rng.randn(batch, heads, lq, dim) * 0.3).astype(np.float32)
    k = (rng.randn(batch, heads, lk, dim) * 0.3).astype(np.float32)
    v = (rng.randn(batch, heads, lk, dim) * 0.3).astype(np.float32)
    want_out, want_lse, _ = _reference(
        q.transpose(0, 2, 1, 3), k.transpose(0, 2, 1, 3), v.transpose(0, 2, 1, 3),
        mask_type=0, top_left=True, scale=0.2,
    )
    want_out = want_out.transpose(0, 2, 1, 3)
    q_t = _as_tensor(q, "cuda", dtype)
    k_t = _as_tensor(k, "cuda", dtype)
    v_t = _as_tensor(v, "cuda", dtype)
    # return_debug_mask bypasses the dense cuDNN graph and reaches the fused
    # flash schedule, where the top-left diagonal must be explicit.
    fields = tp.ops.tp._cudnn_attention_forward(
        q_t, k_t, v_t, None, None, None, lq, lk, True, 0.0, True, True,
        scale=0.2,
    )
    out, lse = fields[0], fields[1]
    tol, lse_tol = TOL[dtype]
    _check_tensor("output", out.double().cpu().numpy(), want_out, tol)
    _check_tensor("lse", lse.double().cpu().numpy()[..., 0], want_lse, lse_tol)


@CUDA
@pytest.mark.parametrize("dtype", [tp.float16, tp.bfloat16])
@pytest.mark.parametrize("causal", [False, True])
def test_cudnn_packed_forward_and_backward_fuse(dtype, causal):
    rng = np.random.RandomState(43)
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
    want_lse = np.zeros((heads_q, total_q), dtype=np.float64)
    want_grads = [np.zeros_like(q, dtype=np.float64), np.zeros_like(k, dtype=np.float64),
                  np.zeros_like(v, dtype=np.float64)]
    for seq, (lq, lk) in enumerate(zip(q_lengths, k_lengths)):
        sq, sk = int(cum_q[seq]), int(cum_k[seq])
        out_i, lse_i, grads_i = _reference(
            q[sq : sq + lq][None], k[sk : sk + lk][None], v[sk : sk + lk][None],
            mask_type=0, top_left=causal, scale=0.2, grad_out=grad_out[sq : sq + lq][None],
        )
        want_out[sq : sq + lq] = out_i[0]
        want_lse[:, sq : sq + lq] = lse_i[0]
        want_grads[0][sq : sq + lq] = grads_i[0][0]
        want_grads[1][sk : sk + lk] = grads_i[1][0]
        want_grads[2][sk : sk + lk] = grads_i[2][0]
    q_t = _as_tensor(q, "cuda", dtype)
    k_t = _as_tensor(k, "cuda", dtype)
    v_t = _as_tensor(v, "cuda", dtype)
    go_t = _as_tensor(grad_out, "cuda", dtype)
    cq = _as_tensor(cum_q, "cuda")
    ck = _as_tensor(cum_k, "cuda")
    max_lq, max_lk = max(q_lengths), max(k_lengths)
    fields = tp.ops.tp._cudnn_attention_forward(
        q_t, k_t, v_t, None, cq, ck, max_lq, max_lk, True, 0.0, causal,
        False, scale=0.2,
    )
    out, lse = fields[0], fields[1]
    tol, lse_tol = TOL[dtype]
    _check_tensor("output", out.double().cpu().numpy(), want_out, tol)
    _check_tensor("lse", lse.double().cpu().numpy(), want_lse, lse_tol)
    dq, dk, dv = tp.ops.tp._cudnn_attention_backward(
        go_t, q_t, k_t, v_t, out, lse, fields[6], fields[7], tp.Tensor(),
        cq, ck, max_lq, max_lk, 0.0, causal, scale=0.2,
    )
    _check_tensor("dq", dq.double().cpu().numpy(), want_grads[0], tol)
    _check_tensor("dk", dk.double().cpu().numpy(), want_grads[1], tol)
    _check_tensor("dv", dv.double().cpu().numpy(), want_grads[2], tol)
