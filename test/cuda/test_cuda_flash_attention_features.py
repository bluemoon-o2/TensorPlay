"""CUDA fused-attention dropout and linear-bias coverage."""

import math

import pytest

import tensorplay as tp


pytestmark = pytest.mark.skipif(not tp.cuda.is_available(), reason="needs CUDA")


def _reference(query, key, value, *, causal=False, slopes=None, keep=None, dropout_p=0.0, scale=None):
    q = query.transpose(1, 2).double()
    k = key.transpose(1, 2).double()
    v = value.transpose(1, 2).double()
    factor = 1.0 / math.sqrt(query.size(-1)) if scale is None else scale
    scores = q @ k.transpose(-1, -2) * factor
    length_q, length_k = query.size(1), key.size(1)
    rows = tp.arange(length_q, device=query.device).view(length_q, 1)
    cols = tp.arange(length_k, device=query.device).view(1, length_k)
    diagonal = length_k - length_q
    if slopes is not None:
        distance = (rows + diagonal - cols).abs().double()
        slopes = slopes.double()
        shape = (1, query.size(2), 1, 1) if slopes.dim() == 1 else (*slopes.shape, 1, 1)
        scores = scores - slopes.view(shape) * distance
    if causal:
        scores = scores.masked_fill(cols > rows + diagonal, float("-inf"))
    probabilities = scores.softmax(-1)
    if keep is not None:
        probabilities = probabilities * keep.double() / (1.0 - dropout_p)
    return probabilities @ v


def _forward(query, key, value, *, dropout_p=0.0, causal=False, debug=False, slopes=None, scale=None):
    return tp.ops.tp._flash_attention_forward(
        query,
        key,
        value,
        None,
        None,
        query.size(1),
        key.size(1),
        dropout_p,
        causal,
        debug,
        scale=scale,
        alibi_slopes=slopes,
    )


@pytest.mark.parametrize("dtype", [tp.float16, tp.bfloat16])
@pytest.mark.parametrize("causal", [False, True])
@pytest.mark.parametrize("per_batch", [False, True])
def test_native_flash_alibi_and_dropout_transformer_forward(dtype, causal, per_batch):
    tp.manual_seed(20)
    batch, length_q, length_k, heads, width = 2, 19, 23, 4, 64

    def operand(length):
        return (tp.randn(batch, length, heads, width, device="cuda") * 0.25).to(dtype)

    q, k, v = operand(length_q), operand(length_k), operand(length_k)
    shape = (batch, heads) if per_batch else (heads,)
    slopes = (tp.rand(shape, device="cuda") + 0.05) * 0.15
    out, _, _, _, debug = _forward(
        q, k, v, dropout_p=0.25, causal=causal, debug=True, slopes=slopes,
        scale=0.13,
    )
    assert debug.shape == (batch, heads, 128, 128)
    keep = debug[:, :, :length_q, :length_k] >= 0
    want = _reference(
        q, k, v, causal=causal, slopes=slopes, keep=keep, dropout_p=0.25,
        scale=0.13,
    ).transpose(1, 2)
    error = (out.double() - want).abs().max().item()
    assert error < (0.025 if dtype == tp.float16 else 0.06), error
    assert (debug[:, :, :length_q, :length_k] < 0).any().item()


def test_native_flash_alibi_training_is_rejected():
    q, k, v = (
        (tp.randn(1, 11, 2, 64, device="cuda") * 0.2)
        .half()
        .requires_grad_(True)
        for _ in range(3)
    )
    slopes = tp.ones(2, device="cuda") * 0.1
    with pytest.raises(NotImplementedError, match="ALiBi"):
        _forward(q, k, v, causal=True, slopes=slopes)
    with tp.no_grad():
        out, _, _, _, _ = _forward(q, k, v, causal=True, slopes=slopes)
    assert out.shape == q.shape


def test_native_flash_dropout_cuda_graph_replays_fresh_mask():
    q, k, v = (
        (tp.randn(1, 17, 2, 64, device="cuda") * 0.2).half()
        for _ in range(3)
    )
    graph = tp.cuda.CUDAGraph()
    with tp.cuda.graph(graph):
        captured = _forward(q, k, v, dropout_p=0.25, causal=True, debug=True)
    graph.replay()
    tp.cuda.synchronize()
    first = captured[4].clone()
    graph.replay()
    tp.cuda.synchronize()
    assert not tp.equal(first, captured[4])


def test_native_flash_dropout_replays_positions_and_backward():
    batch, length, heads, width = 2, 33, 3, 64
    dropout_p = 0.2
    tp.manual_seed(23)
    q, k, v = (
        (tp.randn(batch, length, heads, width, device="cuda") * 0.2)
        .half()
        .requires_grad_(True)
        for _ in range(3)
    )

    def forward():
        return _forward(q, k, v, dropout_p=dropout_p, causal=True, debug=True)

    tp.manual_seed(29)
    state_before = tp.cuda.get_rng_state().tolist()
    first, first_lse, first_rng, _, first_debug = forward()
    state_after = tp.cuda.get_rng_state().tolist()
    assert first_rng.cpu().tolist() == [
        int.from_bytes(bytes(state_before[:8]), "little"),
        int.from_bytes(bytes(state_before[8:]), "little"),
    ]
    assert int.from_bytes(bytes(state_after[8:]), "little") == (
        int.from_bytes(bytes(state_before[8:]), "little") + batch * heads * 32
    )
    tp.manual_seed(29)
    again, _, again_rng, _, again_debug = forward()
    assert tp.equal(first, again)
    assert tp.equal(
        first_debug[:, :, :length, :length],
        again_debug[:, :, :length, :length],
    )
    assert tp.equal(first_rng, again_rng)

    tp.manual_seed(30)
    other, _, _, _, other_debug = forward()
    assert not tp.equal(
        first_debug[:, :, :length, :length],
        other_debug[:, :, :length, :length],
    )
    assert not tp.equal(first, other)

    keep = first_debug[:, :, :length, :length] >= 0
    qr = q.transpose(1, 2).double().requires_grad_(True)
    kr = k.transpose(1, 2).double().requires_grad_(True)
    vr = v.transpose(1, 2).double().requires_grad_(True)
    want = _reference(
        qr.transpose(1, 2),
        kr.transpose(1, 2),
        vr.transpose(1, 2),
        causal=True,
        keep=keep,
        dropout_p=dropout_p,
    )
    grad = tp.randn_like(first).detach()
    state_before_backward = tp.cuda.get_rng_state().tolist()
    got = tp.autograd.grad(first, (q, k, v), grad)
    assert tp.cuda.get_rng_state().tolist() == state_before_backward
    ref_grads = tp.autograd.grad(want, (qr, kr, vr), grad.transpose(1, 2).double())
    for name, actual, expected in zip("qkv", got, ref_grads):
        error = (actual.transpose(1, 2).double() - expected).abs().max().item()
        assert error < 0.035, (name, error)
