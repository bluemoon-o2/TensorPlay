"""Lengths the data decides, compiled as unbacked symbols.

``nonzero``, indexing by a mask and ``masked_select`` return as many
elements as the data selects.  Stax used to refuse every region that
computed further with such a result (falling back to the graph executor),
and a training region with one compiled its backward for the sample's count
and failed on the next batch.  These tests pin the new contract: the region
is lowered natively (``strict_native``), every later kernel is sized by a
symbol read at run time, and the result matches eager for every count --
including selecting nothing and selecting everything -- in inference and in
training.
"""

from __future__ import annotations

import warnings

import pytest

import tensorplay as tp
from tensorplay.compiler._core.data_extents import (
    UnresolvedDataExtents,
    recover_data_extents,
)

DEVICES = ["cpu"] + (["cuda"] if tp.cuda.is_available() else [])


def _compile(fn, **kwargs):
    return tp.compile(fn, backend="stax", strict_native=True, **kwargs)


def _assert_close(actual, expected, tol=1e-4):
    assert actual.shape == expected.shape
    if expected.numel():
        scale = max(1.0, expected.abs().max().item())
        assert (actual - expected).abs().max().item() <= tol * scale


def _mask_scale(x):
    return x[x > 0] * 2 + 1


def _mask_mean(x):
    y = x[x > 0]
    return y.sum() / y.numel()


def _masked_select_exp(x, mask):
    return tp.masked_select(x, mask).exp()


def _row_mask_reduce(x):
    return (x[x.sum(1) > 0] * 3).sum(0)


def _moe(x, router, w):
    out = tp.zeros_like(x)
    for e in range(w.shape[0]):
        idx = (router == e).nonzero().squeeze(-1)
        out = out.index_add(0, idx, (x.index_select(0, idx) @ w[e]).relu())
    return out


def _bincount_shift(x):
    return tp.bincount(x) + 1


def _bincount_weighted(x, weights):
    return tp.bincount(x, weights) * 2


def _unique_scaled(x):
    return tp.unique(x) * 2


def _unique_with_counts(x):
    return tp.unique(x, return_inverse=True, return_counts=True)


def _unique_consecutive_with_counts(x):
    return tp.unique_consecutive(x, return_inverse=True, return_counts=True)


def _unique_dim_counts(x):
    return tp.unique_dim(x, 1, True, True, True)


def _unique_consecutive_dim(x):
    return tp.unique_consecutive(x, return_inverse=True, return_counts=True, dim=0)


def _repeat_selected(x, repeats):
    return tp.repeat_interleave(x, repeats, dim=0) * 2


def _repeat_values(repeats):
    return tp.repeat_interleave(repeats) * 2


def _repeat_int(x):
    return tp.repeat_interleave(x, 3, dim=0) * 2


def _repeat_loss(x, repeats, w):
    return (tp.repeat_interleave(x, repeats, dim=0) @ w).sum()


def _unique_reshape(x):
    return tp.unique(x).reshape(3, 1)


def _bincount_reshape(x):
    return tp.bincount(x).reshape(3, 1)


def _repeat_reshape(x, repeats):
    return tp.repeat_interleave(x, repeats, dim=0).reshape(6, 3)


def _unique_dim_reshape(x):
    return tp.unique_dim(x, 0, True, True, True)[0].reshape(3, 2)


def _assert_equal_tensors(actual, expected):
    if isinstance(expected, tuple):
        assert isinstance(actual, tuple) and len(actual) == len(expected)
        for got, want in zip(actual, expected):
            _assert_equal_tensors(got, want)
        return
    assert tuple(actual.shape) == tuple(expected.shape)
    assert actual.tolist() == expected.tolist()


@pytest.fixture(autouse=True)
def _fallbacks_are_failures():
    with warnings.catch_warnings():
        warnings.filterwarnings("error", message=".*falling back.*")
        warnings.filterwarnings("error", message=".*running the region eagerly.*")
        yield


@pytest.mark.parametrize("device", DEVICES)
def test_mask_selection_follows_each_calls_count(device):
    compiled = _compile(_mask_scale)
    samples = [
        tp.randn(64, device=device),
        tp.randn(64, device=device),
        -tp.rand(64, device=device) - 1,  # selects nothing
        tp.rand(64, device=device) + 1,  # selects everything
    ]
    counts = set()
    for x in samples:
        expected = _mask_scale(x)
        counts.add(expected.shape[0])
        _assert_close(compiled(x), expected)
    assert 0 in counts and 64 in counts


@pytest.mark.parametrize("device", DEVICES)
def test_count_read_as_a_number(device):
    compiled = _compile(_mask_mean)
    for _ in range(3):
        x = tp.randn(64, device=device)
        _assert_close(compiled(x), _mask_mean(x))


@pytest.mark.parametrize("device", DEVICES)
def test_two_dimensional_mask_reads_the_right_elements(device):
    # A device nonzero may write its (count, ndim) table column by column;
    # reading it as row-major would gather the wrong elements.
    compiled = _compile(_masked_select_exp)
    for trial in range(3):
        x = tp.randn(8, 16, device=device)
        mask = tp.randn(8, 16, device=device) > 0.5
        if trial == 2:
            mask = tp.zeros_like(mask)
        _assert_close(compiled(x, mask), _masked_select_exp(x, mask))


@pytest.mark.parametrize("device", DEVICES)
def test_reduction_over_a_selected_axis(device):
    compiled = _compile(_row_mask_reduce)
    for _ in range(3):
        x = tp.randn(32, 8, device=device)
        _assert_close(compiled(x), _row_mask_reduce(x))


@pytest.mark.parametrize("device", DEVICES)
def test_routed_experts_inference(device):
    compiled = _compile(_moe)
    w = tp.randn(4, 16, 16, device=device)
    for tokens in (64, 64, 37, 3):
        x = tp.randn(tokens, 16, device=device)
        router = tp.randint(0, 4, (tokens,), device=device)
        _assert_close(compiled(x, router, w), _moe(x, router, w))
    # Every token routed to one expert: the other experts see zero tokens.
    x = tp.randn(64, 16, device=device)
    router = tp.full((64,), 1, dtype=tp.int64, device=device)
    _assert_close(compiled(x, router, w), _moe(x, router, w))


@pytest.mark.parametrize("device", DEVICES)
def test_routed_experts_with_dynamic_shapes(device):
    compiled = _compile(_moe, dynamic=True)
    w = tp.randn(4, 16, 16, device=device)
    for tokens in (64, 100, 37, 64):
        x = tp.randn(tokens, 16, device=device)
        router = tp.randint(0, 4, (tokens,), device=device)
        _assert_close(compiled(x, router, w), _moe(x, router, w))


@pytest.mark.parametrize("device", DEVICES)
def test_bincount_follows_each_calls_maximum(device):
    compiled = _compile(_bincount_shift)
    for values in ([0, 1, 1, 2, 2, 2], [0], [], [0, 5], [3, 3, 3]):
        x = tp.tensor(values, dtype=tp.int64, device=device)
        _assert_equal_tensors(compiled(x), _bincount_shift(x))


@pytest.mark.parametrize("device", DEVICES)
def test_bincount_with_weights_stays_exact(device):
    compiled = _compile(_bincount_weighted)
    x = tp.tensor([0, 1, 1, 2, 2, 2], dtype=tp.int64, device=device)
    weights = tp.tensor([1.0, 2.0, -1.0, 0.5, 0.25, 3.0], device=device)
    _assert_close(compiled(x, weights), _bincount_weighted(x, weights))
    x = tp.tensor([0, 5], dtype=tp.int64, device=device)
    weights = tp.tensor([2.0, -3.0], device=device)
    _assert_close(compiled(x, weights), _bincount_weighted(x, weights))


@pytest.mark.parametrize("device", DEVICES)
def test_bincount_with_dynamic_input_extents(device):
    compiled = _compile(_bincount_shift, dynamic=True)
    for values in ([0, 1, 1], [0], [], [0, 5]):
        x = tp.tensor(values, dtype=tp.int64, device=device)
        _assert_equal_tensors(compiled(x), _bincount_shift(x))


@pytest.mark.parametrize("device", DEVICES)
def test_unique_follows_each_calls_distinct_count(device):
    compiled = _compile(_unique_scaled)
    for values in ([3, 1, 2, 1, 3, 3], [7, 7, 7], [], [4, 4]):
        x = tp.tensor(values, dtype=tp.int64, device=device)
        _assert_equal_tensors(compiled(x), _unique_scaled(x))


@pytest.mark.parametrize("device", DEVICES)
def test_unique_family_returns_symbolic_auxiliary_outputs(device):
    unique = _compile(_unique_with_counts)
    consecutive = _compile(_unique_consecutive_with_counts)
    for values in ([3, 1, 2, 1, 3, 3], [7, 7], []):
        x = tp.tensor(values, dtype=tp.int64, device=device)
        _assert_equal_tensors(
            unique(x), _unique_with_counts(x)
        )
        _assert_equal_tensors(
            consecutive(x), _unique_consecutive_with_counts(x)
        )


@pytest.mark.parametrize("device", DEVICES)
def test_unique_along_dimension_follows_each_calls_count(device):
    unique_dim = _compile(_unique_dim_counts)
    consecutive = _compile(_unique_consecutive_dim)
    for rows in (
        [[3, 1], [2, 1], [3, 3]],
        [[1, 2], [1, 2], [1, 2]],
        [[1, 2], [3, 4], [5, 6]],
    ):
        x = tp.tensor(rows, dtype=tp.int64, device=device)
        _assert_equal_tensors(unique_dim(x), _unique_dim_counts(x))
        _assert_equal_tensors(consecutive(x), _unique_consecutive_dim(x))


@pytest.mark.parametrize("device", DEVICES)
def test_repeat_interleave_follows_each_calls_repeats(device):
    compiled = _compile(_repeat_selected)
    x = tp.randn(4, 3, device=device)
    for repeats in ([1, 2, 0, 3], [0, 0, 0, 0], [2, 2, 2, 2]):
        rep = tp.tensor(repeats, dtype=tp.int64, device=device)
        _assert_close(compiled(x, rep), _repeat_selected(x, rep))


@pytest.mark.parametrize("device", DEVICES)
def test_repeat_interleave_repeats_only_and_static_forms(device):
    values = _compile(_repeat_values)
    static = _compile(_repeat_int)
    for repeats in ([1, 2, 0, 3], [], [2], [0, 0]):
        rep = tp.tensor(repeats, dtype=tp.int64, device=device)
        _assert_equal_tensors(values(rep), _repeat_values(rep))
    x = tp.randn(2, 3, device=device)
    _assert_close(static(x), _repeat_int(x))


@pytest.mark.parametrize("device", DEVICES)
def test_repeat_interleave_training_follows_each_calls_repeats(device):
    compiled = _compile(_repeat_loss)
    for repeats in ([1, 2, 0, 3], [2, 0, 1, 1], [0, 0, 0, 0], [2, 2, 2, 2]):
        x = tp.randn(4, 3, device=device, requires_grad=True)
        w = tp.randn(3, 2, device=device, requires_grad=True)
        rep = tp.tensor(repeats, dtype=tp.int64, device=device)
        ref_x = x.detach().clone().requires_grad_(True)
        ref_w = w.detach().clone().requires_grad_(True)
        actual = compiled(x, rep, w)
        expected = _repeat_loss(ref_x, rep, ref_w)
        _assert_close(actual, expected, tol=1e-3)
        actual.sum().backward()
        expected.sum().backward()
        _assert_close(x.grad, ref_x.grad, tol=1e-3)
        _assert_close(w.grad, ref_w.grad, tol=1e-3)


@pytest.mark.parametrize("device", DEVICES)
def test_literal_sizes_after_producers_follow_the_data(device):
    unique = _compile(_unique_reshape)
    for values, rows in (([3, 1, 2, 1], 3), ([7, 7, 7, 7], 1), ([5, 5, 4, 5], 2)):
        x = tp.tensor(values, dtype=tp.int64, device=device)
        _assert_equal_tensors(unique(x), tp.unique(x).reshape(rows, 1))
    bincount = _compile(_bincount_reshape)
    for values, rows in (([0, 1, 1, 2], 3), ([0, 0, 5, 0], 6)):
        x = tp.tensor(values, dtype=tp.int64, device=device)
        _assert_equal_tensors(
            bincount(x), tp.bincount(x).reshape(tp.bincount(x).shape[0], 1)
        )
    repeat = _compile(_repeat_reshape)
    x = tp.randn(4, 3, device=device)
    for repeats in ([1, 2, 0, 3], [1, 0, 1, 0], [2, 2, 2, 2]):
        rep = tp.tensor(repeats, dtype=tp.int64, device=device)
        expected = tp.repeat_interleave(x, rep, dim=0)
        _assert_close(
            repeat(x, rep),
            expected.reshape(expected.shape[0], 3),
        )


@pytest.mark.skipif(not tp.cuda.is_available(), reason="needs CUDA graphs")
def test_reduce_overhead_skips_graphs_for_data_decided_regions():
    compiled = _compile(_mask_scale, mode="reduce-overhead")
    for _ in range(4):
        x = tp.randn(64, device="cuda")
        _assert_close(compiled(x), _mask_scale(x))


@pytest.mark.parametrize("device", DEVICES)
def test_mismatched_selections_are_caught_at_run_time(device):
    def add_selected(x, y):
        return x[x > 0] + y[y > 0]

    compiled = _compile(add_selected)
    x = tp.tensor([1.0, -1.0, 2.0, 3.0], device=device)
    y = tp.tensor([-1.0, 5.0, 6.0, 7.0], device=device)
    _assert_close(compiled(x, y), add_selected(x, y))
    y_short = tp.tensor([-1.0, -5.0, 6.0, 7.0], device=device)
    with pytest.raises(RuntimeError, match="data-decided extent"):
        compiled(x, y_short)


def _masked_square_loss(x, w):
    y = x @ w
    return (y[y > 0] ** 2).sum()


def _reshaped_selection(x, w):
    rows = x[x.sum(1) > 0]
    return (rows @ w).reshape(-1, 4).relu().sum(0)


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize(
    "fn,make",
    [
        (
            _masked_square_loss,
            lambda d: (tp.randn(32, 8, device=d), tp.randn(8, 8, device=d, requires_grad=True)),
        ),
        (
            _reshaped_selection,
            lambda d: (tp.randn(32, 8, device=d), tp.randn(8, 8, device=d, requires_grad=True)),
        ),
        (
            _moe,
            lambda d: (
                tp.randn(32, 16, device=d, requires_grad=True),
                tp.randint(0, 4, (32,), device=d),
                tp.randn(4, 16, 16, device=d, requires_grad=True),
            ),
        ),
    ],
    ids=["masked_loss", "reshaped_selection", "moe"],
)
def test_training_backward_follows_each_calls_count(device, fn, make):
    compiled = _compile(fn)
    for _ in range(3):
        args = make(device)
        ref_args = [
            a.detach().clone().requires_grad_(a.requires_grad) if a.is_floating_point() else a
            for a in args
        ]
        actual = compiled(*args)
        expected = fn(*ref_args)
        _assert_close(actual, expected, tol=1e-3)
        actual.sum().backward()
        expected.sum().backward()
        for a, r in zip(args, ref_args):
            if getattr(a, "grad", None) is not None:
                _assert_close(a.grad, r.grad, tol=1e-3)


# -- the joint-graph pass --------------------------------------------------


def _traced(fn, *args):
    from tensorplay.compiler._core.aot_autograd import _functionalize, _trace_forward

    with tp.no_grad():
        gm, _, _ = _trace_forward(fn, list(args), None)
        return _functionalize(gm, list(args))


def test_literal_of_the_sample_count_is_rewritten():
    x = tp.randn(32, 8)
    gm = _traced(lambda v: (v[v.sum(1) > 0] @ tp.ones(8, 8)).reshape(-1, 4), x)
    assert recover_data_extents(gm)
    reshapes = [n for n in gm.graph.nodes if "reshape" in str(n.target) or "view" in str(n.target)]
    assert reshapes
    for node in reshapes:
        sizes = node.args[1]
        # The leading extent is now read from a value, not written in.
        assert not isinstance(sizes[0], int) or sizes[0] == -1


def test_region_without_producers_is_left_alone():
    x = tp.randn(4, 4)
    gm = _traced(lambda v: (v + 1).sum(0), x)
    assert recover_data_extents(gm) is False
    assert "data_extents" not in gm.meta


@pytest.mark.parametrize(
    "fn,make",
    [
        (_unique_reshape, lambda: (tp.tensor([3, 1, 2, 1], dtype=tp.int64),)),
        (
            _unique_dim_reshape,
            lambda: (tp.tensor([[3, 1], [2, 1], [3, 3]], dtype=tp.int64),),
        ),
        (_bincount_reshape, lambda: (tp.tensor([0, 1, 1, 2], dtype=tp.int64),)),
        (
            _repeat_reshape,
            lambda: (
                tp.randn(4, 3),
                tp.tensor([1, 2, 0, 3], dtype=tp.int64),
            ),
        ),
    ],
    ids=["unique", "unique_dim", "bincount", "repeat_interleave"],
)
def test_producer_lengths_are_rewritten_to_reads(fn, make):
    gm = _traced(fn, *make())
    assert recover_data_extents(gm)
    reshapes = [
        n for n in gm.graph.nodes
        if "reshape" in str(n.target) or "view" in str(n.target)
    ]
    assert reshapes
    for node in reshapes:
        assert not isinstance(node.args[1][0], int) or node.args[1][0] == -1


@pytest.mark.parametrize(
    "fn,arg",
    [
        (lambda v: tp.nonzero_static(v > 0, size=4), tp.ones(6)),
        (lambda v: tp.histc(v, bins=4), tp.randn(6)),
    ],
    ids=["nonzero_static", "histc"],
)
def test_static_extent_producers_are_not_data_decided(fn, arg):
    gm = _traced(fn, arg)
    assert recover_data_extents(gm) is False
    assert "data_extents" not in gm.meta


def test_ambiguous_literal_is_refused():
    # The selected count equals a fixed extent the program writes as a
    # literal; neither reading can be ruled out, so the pass refuses.
    x = tp.tensor([1.0, 2.0, 3.0, -1.0] * 2)  # selects 6 elements

    def program(v):
        selected = v[v > 0]
        return selected, selected.new_zeros([6])

    gm = _traced(program, x)
    with pytest.raises(UnresolvedDataExtents):
        recover_data_extents(gm)
