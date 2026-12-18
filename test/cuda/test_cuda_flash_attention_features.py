"""CUDA fused-attention dropout and linear-bias coverage."""

import math

import pytest

import tensorplay as tp


pytestmark = pytest.mark.skipif(not tp.cuda.is_available(), reason="needs CUDA")


def _reference(
    query,
    key,
    value,
    *,
    causal=False,
    slopes=None,
    keep=None,
    dropout_p=0.0,
    scale=None,
    window_left=None,
    window_right=None,
):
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
    if window_left is not None or window_right is not None:
        allowed = tp.ones(
            (length_q, length_k), dtype=tp.bool, device=query.device,
        )
        if window_left is not None:
            allowed = allowed & (cols >= rows + diagonal - window_left)
        if window_right is not None:
            allowed = allowed & (cols <= rows + diagonal + window_right)
        scores = scores.masked_fill(~allowed, float("-inf"))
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


@pytest.mark.parametrize("dtype", [tp.float16, tp.bfloat16])
@pytest.mark.parametrize("causal", [False, True])
@pytest.mark.parametrize("per_batch", [False, True])
def test_native_flash_alibi_forward_and_backward(dtype, causal, per_batch):
    tp.manual_seed(53)
    batch, length_q, length_k, heads, width = 2, 19, 23, 4, 64
    q, k, v = (
        (tp.randn(batch, length, heads, width, device="cuda") * 0.2)
        .to(dtype)
        .requires_grad_(True)
        for length in (length_q, length_k, length_k)
    )
    shape = (batch, heads) if per_batch else (heads,)
    slopes = (tp.rand(shape, device="cuda") + 0.05) * 0.1
    out = _forward(q, k, v, causal=causal, slopes=slopes, scale=0.13)[0]
    qr = q.detach().transpose(1, 2).double().requires_grad_(True)
    kr = k.detach().transpose(1, 2).double().requires_grad_(True)
    vr = v.detach().transpose(1, 2).double().requires_grad_(True)
    want = _reference(
        qr.transpose(1, 2), kr.transpose(1, 2), vr.transpose(1, 2),
        causal=causal, slopes=slopes, scale=0.13,
    )
    forward_tol = 0.03 if dtype == tp.float16 else 0.06
    error = (out.double() - want.transpose(1, 2)).abs().max().item()
    assert error < forward_tol, error
    grad = tp.randn_like(out).detach()
    got = tp.autograd.grad(out, (q, k, v), grad)
    ref = tp.autograd.grad(want, (qr, kr, vr), grad.transpose(1, 2).double())
    backward_tol = 0.05 if dtype == tp.float16 else 0.12
    for name, actual, expected in zip("qkv", got, ref):
        error = (actual.transpose(1, 2).double() - expected).abs().max().item()
        assert error < backward_tol, (name, error)


@pytest.mark.parametrize("dtype", [tp.float16, tp.bfloat16])
@pytest.mark.parametrize("causal", [False, True])
def test_native_flash_alibi_dropout_forward_and_backward(dtype, causal):
    tp.manual_seed(57)
    batch, length_q, length_k, heads, width = 2, 19, 23, 4, 64
    dropout_p = 0.2
    q, k, v = (
        (tp.randn(batch, length, heads, width, device="cuda") * 0.2)
        .to(dtype)
        .requires_grad_(True)
        for length in (length_q, length_k, length_k)
    )
    slopes = (tp.rand(batch, heads, device="cuda") + 0.05) * 0.1
    out, _, _, _, debug = _forward(
        q, k, v, dropout_p=dropout_p, causal=causal, debug=True, slopes=slopes,
        scale=0.13,
    )
    keep = debug[:, :, :length_q, :length_k] >= 0
    qr = q.detach().transpose(1, 2).double().requires_grad_(True)
    kr = k.detach().transpose(1, 2).double().requires_grad_(True)
    vr = v.detach().transpose(1, 2).double().requires_grad_(True)
    want = _reference(
        qr.transpose(1, 2), kr.transpose(1, 2), vr.transpose(1, 2),
        causal=causal, slopes=slopes, keep=keep, dropout_p=dropout_p,
        scale=0.13,
    )
    forward_tol = 0.025 if dtype == tp.float16 else 0.06
    error = (out.double() - want.transpose(1, 2)).abs().max().item()
    assert error < forward_tol, error
    grad = tp.randn_like(out).detach()
    state_before = tp.cuda.get_rng_state().tolist()
    got = tp.autograd.grad(out, (q, k, v), grad)
    assert tp.cuda.get_rng_state().tolist() == state_before
    ref = tp.autograd.grad(want, (qr, kr, vr), grad.transpose(1, 2).double())
    backward_tol = 0.05 if dtype == tp.float16 else 0.12
    for name, actual, expected in zip("qkv", got, ref):
        error = (actual.transpose(1, 2).double() - expected).abs().max().item()
        assert error < backward_tol, (name, error)


@pytest.mark.parametrize("width", [192, 256])
@pytest.mark.parametrize("dtype", [tp.float16, tp.bfloat16])
@pytest.mark.parametrize("causal", [False, True])
def test_native_flash_wide_heads_alibi_backward(dtype, causal, width):
    tp.manual_seed(59)
    batch, length_q, length_k, heads = 2, 17, 23, 2
    q, k, v = (
        (tp.randn(batch, length, heads, width, device="cuda") * 0.2)
        .to(dtype)
        .requires_grad_(True)
        for length in (length_q, length_k, length_k)
    )
    slopes = (tp.rand(batch, heads, device="cuda") + 0.05) * 0.1
    out = _forward(q, k, v, causal=causal, slopes=slopes, scale=0.11)[0]
    qr = q.detach().transpose(1, 2).double().requires_grad_(True)
    kr = k.detach().transpose(1, 2).double().requires_grad_(True)
    vr = v.detach().transpose(1, 2).double().requires_grad_(True)
    want = _reference(
        qr.transpose(1, 2), kr.transpose(1, 2), vr.transpose(1, 2),
        causal=causal, slopes=slopes, scale=0.11,
    )
    forward_tol = 0.03 if dtype == tp.float16 else 0.06
    error = (out.double() - want.transpose(1, 2)).abs().max().item()
    assert error < forward_tol, error
    grad = tp.randn_like(out).detach()
    got = tp.autograd.grad(out, (q, k, v), grad)
    ref = tp.autograd.grad(want, (qr, kr, vr), grad.transpose(1, 2).double())
    backward_tol = 0.05 if dtype == tp.float16 else 0.12
    for name, actual, expected in zip("qkv", got, ref):
        error = (actual.transpose(1, 2).double() - expected).abs().max().item()
        assert error < backward_tol, (name, error)


@pytest.mark.parametrize("dtype", [tp.float16, tp.bfloat16])
def test_native_flash_alibi_grouped_and_packed_backward(dtype):
    tp.manual_seed(61)
    batch, length_q, length_k, heads_q, heads_k, width = 2, 17, 23, 4, 2, 64
    q, k, v = (
        (tp.randn(batch, length, heads, width, device="cuda") * 0.2)
        .to(dtype)
        .requires_grad_(True)
        for length, heads in (
            (length_q, heads_q), (length_k, heads_k), (length_k, heads_k),
        )
    )
    groups = heads_q // heads_k
    slopes = (tp.rand(batch, heads_q, device="cuda") + 0.05) * 0.1
    out = _forward(q, k, v, causal=True, slopes=slopes, scale=0.13)[0]
    grad = tp.randn_like(out).detach()
    got = tp.autograd.grad(out, (q, k, v), grad)

    qr = q.detach().transpose(1, 2).double().requires_grad_(True)
    kr = (
        tp.repeat_interleave(k.detach().transpose(1, 2).double(), groups, dim=1)
        .detach()
        .requires_grad_(True)
    )
    vr = (
        tp.repeat_interleave(v.detach().transpose(1, 2).double(), groups, dim=1)
        .detach()
        .requires_grad_(True)
    )
    want = _reference(
        qr.transpose(1, 2), kr.transpose(1, 2), vr.transpose(1, 2),
        causal=True, slopes=slopes, scale=0.13,
    )
    forward_tol = 0.03 if dtype == tp.float16 else 0.06
    error = (out.double() - want.transpose(1, 2)).abs().max().item()
    assert error < forward_tol, error
    ref_q, ref_k, ref_v = tp.autograd.grad(
        want, (qr, kr, vr), grad.transpose(1, 2).double(),
    )
    fold = [batch, heads_k, groups, length_k, width]
    ref_k = ref_k.reshape(fold).sum(2)
    ref_v = ref_v.reshape(fold).sum(2)
    backward_tol = 0.05 if dtype == tp.float16 else 0.12
    for name, actual, expected in (
        ("q", got[0].transpose(1, 2).double(), ref_q),
        ("k", got[1].transpose(1, 2).double(), ref_k),
        ("v", got[2].transpose(1, 2).double(), ref_v),
    ):
        error = (actual - expected).abs().max().item()
        assert error < backward_tol, ("grouped", name, error)

    lengths = [5, 9, 4]
    total = sum(lengths)
    heads = 2
    q = (
        (tp.randn(total, heads, width, device="cuda") * 0.2)
        .to(dtype)
        .requires_grad_(True)
    )
    k = (
        (tp.randn(total, heads, width, device="cuda") * 0.2)
        .to(dtype)
        .requires_grad_(True)
    )
    v = (
        (tp.randn(total, heads, width, device="cuda") * 0.2)
        .to(dtype)
        .requires_grad_(True)
    )
    bounds = tp.tensor([0, 5, 14, 18], dtype=tp.int32)
    packed_slopes = (tp.rand(len(lengths), heads, device="cuda") + 0.05) * 0.1
    out = tp.ops.tp._flash_attention_forward(
        q, k, v, bounds, bounds, max(lengths), max(lengths), 0.0, True, False,
        scale=0.13, alibi_slopes=packed_slopes,
    )[0]
    grad = tp.randn_like(out).detach()
    got = tp.autograd.grad(out, (q, k, v), grad)
    start = 0
    for index, length in enumerate(lengths):
        stop = start + length
        qr = q.detach()[start:stop].unsqueeze(0).double().requires_grad_(True)
        kr = k.detach()[start:stop].unsqueeze(0).double().requires_grad_(True)
        vr = v.detach()[start:stop].unsqueeze(0).double().requires_grad_(True)
        want = _reference(
            qr, kr, vr, causal=True, slopes=packed_slopes[index], scale=0.13,
        )
        error = (
            out[start:stop].double() - want.squeeze(0).transpose(0, 1)
        ).abs().max().item()
        assert error < forward_tol, ("packed forward", index, error)
        ref = tp.autograd.grad(
            want, (qr, kr, vr),
            grad[start:stop].unsqueeze(0).transpose(1, 2).double(),
        )
        for name, actual, expected in zip("qkv", got, ref):
            error = (
                actual[start:stop].double() - expected.squeeze(0)
            ).abs().max().item()
            assert error < backward_tol, ("packed", index, name, error)
        start = stop


@pytest.mark.parametrize("dtype", [tp.float16, tp.bfloat16])
def test_native_flash_alibi_packed_grouped_backward(dtype):
    tp.manual_seed(63)
    lengths = [5, 9, 4]
    total = sum(lengths)
    heads_q, heads_k, width = 4, 2, 64
    group = heads_q // heads_k
    q, k, v = (
        (tp.randn(total, heads, width, device="cuda") * 0.2)
        .to(dtype)
        .requires_grad_(True)
        for heads in (heads_q, heads_k, heads_k)
    )
    bounds = tp.tensor([0, 5, 14, 18], dtype=tp.int32)
    slopes = (tp.rand(len(lengths), heads_q, device="cuda") + 0.05) * 0.1
    out = tp.ops.tp._flash_attention_forward(
        q, k, v, bounds, bounds, max(lengths), max(lengths), 0.0, True, False,
        scale=0.13, alibi_slopes=slopes,
    )[0]
    grad = tp.randn_like(out).detach()
    got = tp.autograd.grad(out, (q, k, v), grad)
    forward_tol = 0.03 if dtype == tp.float16 else 0.06
    backward_tol = 0.05 if dtype == tp.float16 else 0.12
    start = 0
    for index, length in enumerate(lengths):
        stop = start + length
        qr = q.detach()[start:stop].unsqueeze(0).double().requires_grad_(True)
        k_exp = (
            tp.repeat_interleave(k.detach()[start:stop].unsqueeze(0).double(), group, dim=2)
            .detach()
            .requires_grad_(True)
        )
        v_exp = (
            tp.repeat_interleave(v.detach()[start:stop].unsqueeze(0).double(), group, dim=2)
            .detach()
            .requires_grad_(True)
        )
        want = _reference(
            qr, k_exp, v_exp, causal=True, slopes=slopes[index], scale=0.13,
        )
        error = (
            out[start:stop].double() - want.squeeze(0).transpose(0, 1)
        ).abs().max().item()
        assert error < forward_tol, ("packed grouped forward", index, error)
        ref_q, ref_k, ref_v = tp.autograd.grad(
            want, (qr, k_exp, v_exp),
            grad[start:stop].unsqueeze(0).transpose(1, 2).double(),
        )
        fold = [1, length, heads_k, group, width]
        ref_k = ref_k.reshape(fold).sum(3)
        ref_v = ref_v.reshape(fold).sum(3)
        for name, actual, expected in (
            ("q", got[0][start:stop].double(), ref_q.squeeze(0)),
            ("k", got[1][start:stop].double(), ref_k.squeeze(0)),
            ("v", got[2][start:stop].double(), ref_v.squeeze(0)),
        ):
            error = (actual - expected).abs().max().item()
            assert error < backward_tol, ("packed grouped", index, name, error)
        start = stop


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


@pytest.mark.parametrize("width", [192, 256])
@pytest.mark.parametrize("dtype", [tp.float16, tp.bfloat16])
@pytest.mark.parametrize("causal", [False, True])
def test_native_flash_wide_heads_forward_with_alibi(dtype, causal, width):
    tp.manual_seed(31)
    batch, length_q, length_k, heads = 2, 17, 23, 2
    q, k, v = (
        (tp.randn(batch, length, heads, width, device="cuda") * 0.2).to(dtype)
        for length in (length_q, length_k, length_k)
    )
    slopes = (tp.rand(heads, device="cuda") + 0.05) * 0.1
    out, _, _, _, _ = _forward(
        q, k, v, causal=causal, slopes=slopes, scale=0.11,
    )
    want = _reference(
        q, k, v, causal=causal, slopes=slopes, scale=0.11,
    ).transpose(1, 2)
    error = (out.double() - want).abs().max().item()
    assert error < 0.01, error


@pytest.mark.parametrize("width", [192, 256])
@pytest.mark.parametrize("dtype", [tp.float16, tp.bfloat16])
@pytest.mark.parametrize("causal", [False, True])
def test_native_flash_wide_heads_backward(dtype, causal, width):
    tp.manual_seed(37)
    batch, length, heads = 2, 24, 2
    q, k, v = (
        (tp.randn(batch, length, heads, width, device="cuda") * 0.2)
        .to(dtype)
        .requires_grad_(True)
        for _ in range(3)
    )
    out, _, _, _, _ = _forward(q, k, v, causal=causal)
    grad = tp.randn_like(out).detach()
    got = tp.autograd.grad(out, (q, k, v), grad)
    qr = q.detach().transpose(1, 2).double().requires_grad_(True)
    kr = k.detach().transpose(1, 2).double().requires_grad_(True)
    vr = v.detach().transpose(1, 2).double().requires_grad_(True)
    want = _reference(
        qr.transpose(1, 2), kr.transpose(1, 2), vr.transpose(1, 2), causal=causal,
    )
    ref = tp.autograd.grad(want, (qr, kr, vr), grad.transpose(1, 2).double())
    for name, actual, expected in zip("qkv", got, ref):
        error = (actual.transpose(1, 2).double() - expected).abs().max().item()
        assert error < 0.05, (name, error)


@pytest.mark.parametrize("dtype", [tp.float16, tp.bfloat16])
@pytest.mark.parametrize("causal", [False, True])
def test_native_flash_wide_192_dropout_forward_and_backward(dtype, causal):
    tp.manual_seed(41)
    batch, length, heads, width = 2, 24, 2, 192
    dropout_p = 0.2
    q, k, v = (
        (tp.randn(batch, length, heads, width, device="cuda") * 0.2)
        .to(dtype)
        .requires_grad_(True)
        for _ in range(3)
    )
    out, _, _, _, debug = _forward(
        q, k, v, dropout_p=dropout_p, causal=causal, debug=True, scale=0.13,
    )
    keep = debug[:, :, :length, :length] >= 0
    qr = q.detach().transpose(1, 2).double().requires_grad_(True)
    kr = k.detach().transpose(1, 2).double().requires_grad_(True)
    vr = v.detach().transpose(1, 2).double().requires_grad_(True)
    want = _reference(
        qr.transpose(1, 2), kr.transpose(1, 2), vr.transpose(1, 2),
        causal=causal, keep=keep, dropout_p=dropout_p, scale=0.13,
    )
    error = (out.double() - want.transpose(1, 2)).abs().max().item()
    assert error < (0.03 if dtype == tp.float16 else 0.06), error
    grad = tp.randn_like(out).detach()
    got = tp.autograd.grad(out, (q, k, v), grad)
    ref = tp.autograd.grad(want, (qr, kr, vr), grad.transpose(1, 2).double())
    backward_tol = 0.05 if dtype == tp.float16 else 0.12
    for name, actual, expected in zip("qkv", got, ref):
        error = (actual.transpose(1, 2).double() - expected).abs().max().item()
        assert error < backward_tol, (name, error)


@pytest.mark.parametrize("width", [192, 256])
def test_native_flash_wide_heads_grouped_packed_and_window(width):
    tp.manual_seed(47)
    batch, length_q, length_k, heads_q, heads_k = 2, 17, 23, 4, 2
    q = (tp.randn(batch, length_q, heads_q, width, device="cuda") * 0.2).half()
    k = (tp.randn(batch, length_k, heads_k, width, device="cuda") * 0.2).half()
    v = (tp.randn(batch, length_k, heads_k, width, device="cuda") * 0.2).half()
    grouped = _forward(q, k, v, causal=True)[0]
    expanded_k = tp.repeat_interleave(k, 2, dim=2)
    expanded_v = tp.repeat_interleave(v, 2, dim=2)
    want = _reference(q, expanded_k, expanded_v, causal=True).transpose(1, 2)
    error = (grouped.double() - want).abs().max().item()
    assert error < 0.01, error

    windowed = tp.ops.tp._flash_attention_forward(
        q, k, v, None, None, length_q, length_k, 0.0, False, False,
        window_size_left=2, window_size_right=1,
    )[0]
    want = _reference(
        q, expanded_k, expanded_v, window_left=2, window_right=1,
    ).transpose(1, 2)
    error = (windowed.double() - want).abs().max().item()
    assert error < 0.01, error

    lengths = [5, 9, 3]
    total = sum(lengths)
    heads = 2
    q, k, v = (
        (tp.randn(total, heads, width, device="cuda") * 0.2).half()
        for _ in range(3)
    )
    bounds = tp.tensor([0, 5, 14, 17], dtype=tp.int32)
    packed = tp.ops.tp._flash_attention_forward(
        q, k, v, bounds, bounds, max(lengths), max(lengths), 0.0, True, False,
    )[0]
    pieces = []
    start = 0
    for length in lengths:
        stop = start + length
        pieces.append(
            _reference(
                q[start:stop].unsqueeze(0), k[start:stop].unsqueeze(0),
                v[start:stop].unsqueeze(0), causal=True,
            ).squeeze(0).transpose(0, 1)
        )
        start = stop
    want = tp.cat(pieces, dim=0)
    error = (packed.double() - want).abs().max().item()
    assert error < 0.01, error


@pytest.mark.parametrize("dtype", [tp.float16, tp.bfloat16])
@pytest.mark.parametrize("causal", [False, True])
def test_native_flash_wide_256_dropout_keeps_composed_rng(dtype, causal):
    tp.manual_seed(43)
    batch, length_q, length_k, heads, width = 2, 19, 23, 2, 256
    dropout_p = 0.2
    q, k, v = (
        (tp.randn(batch, length, heads, width, device="cuda") * 0.2)
        .to(dtype)
        .requires_grad_(True)
        for length in (length_q, length_k, length_k)
    )
    out, _, rng_state, _, debug = _forward(
        q, k, v, dropout_p=dropout_p, causal=causal, debug=True, scale=0.13,
    )
    assert debug.numel() == 0
    seed, offset = rng_state.cpu().tolist()
    assert seed != 0 and offset == 0
    generator = tp.Generator()
    generator.manual_seed(seed)
    draws = tp.rand(
        (batch, heads, length_q, length_k), generator=generator, device="cuda",
    )
    keep = draws >= dropout_p
    qr = q.detach().transpose(1, 2).double().requires_grad_(True)
    kr = k.detach().transpose(1, 2).double().requires_grad_(True)
    vr = v.detach().transpose(1, 2).double().requires_grad_(True)
    want = _reference(
        qr.transpose(1, 2), kr.transpose(1, 2), vr.transpose(1, 2),
        causal=causal, keep=keep, dropout_p=dropout_p, scale=0.13,
    )
    error = (out.double() - want.transpose(1, 2)).abs().max().item()
    assert error < (0.03 if dtype == tp.float16 else 0.06), error
    grad = tp.randn_like(out).detach()
    got = tp.autograd.grad(out, (q, k, v), grad)
    ref = tp.autograd.grad(want, (qr, kr, vr), grad.transpose(1, 2).double())
    backward_tol = 0.05 if dtype == tp.float16 else 0.12
    for name, actual, expected in zip("qkv", got, ref):
        error = (actual.transpose(1, 2).double() - expected).abs().max().item()
        assert error < backward_tol, (name, error)
