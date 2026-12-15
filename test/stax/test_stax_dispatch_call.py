"""Static inference bindings, input guards and regions that need scheduling."""

import pytest

import tensorplay as tp
import tensorplay.nn.functional as F


DEVICES = ["cpu"] + (["cuda"] if tp.cuda.is_available() else [])


def _route(compiled):
    artifact, = compiled._tensorplay_cache.values()
    return artifact._tensorplay_codegen


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("fn,shapes", [
    (lambda x: x.sum(dim=1, keepdim=True), [(9, 17)]),
    (lambda x: x.sum(dim=0), [(11, 19)]),
    (lambda x: tp.softmax(x, dim=-1), [(13, 65)]),
    (lambda x: tp.softmax(x, dim=0), [(9, 17)]),
    (lambda x: F.layer_norm(x, (17,), eps=0.01), [(5, 17)]),
    (lambda x, w: x @ w, [(5, 7), (7, 11)]),
    (lambda x, w, b: (x @ w + b).relu(), [(5, 7), (7, 11), (11,)]),
    (lambda x, w: F.conv2d(x, w, stride=2, padding=1).relu(),
     [(2, 4, 8, 8), (6, 4, 3, 3)]),
])
def test_static_call_reads_each_batch(device, fn, shapes):
    compiled = tp.compile(fn, strict_native=True, fullgraph=True)
    for _ in range(2):
        args = [tp.randn(*s, device=device) for s in shapes]
        for _ in range(2):
            got, expected = compiled(*args), fn(*args)
            assert got.shape == expected.shape
            assert got.dtype == expected.dtype
            assert tp.allclose(got, expected, rtol=2e-4, atol=2e-5)
        assert _route(compiled) == "stax-dispatch"


@pytest.mark.parametrize("device", DEVICES)
def test_specialization_changes_and_history(device):
    fn = lambda x: tp.softmax(x, dim=-1)
    compiled = tp.compile(fn, dynamic=False, strict_native=True, fullgraph=True)
    x = tp.randn(7, 9, device=device)
    assert tp.allclose(compiled(x), fn(x))
    x.add_(2)
    assert tp.allclose(compiled(x), fn(x))
    assert _route(compiled) == "stax-dispatch"
    y = tp.randn(4, 11, device=device)
    assert tp.allclose(compiled(y), fn(y))
    mine, ref = x.clone().requires_grad_(), x.clone().requires_grad_()
    compiled(mine).square().sum().backward()
    fn(ref).square().sum().backward()
    assert tp.allclose(mine.grad, ref.grad, rtol=1e-4, atol=1e-5)


@pytest.mark.parametrize("fn", [
    lambda x: (tp.softmax(x, dim=-1),),
    lambda x: x.sum(dim=0, dtype=tp.float64),
    lambda x: tp.softmax(x.sin(), dim=-1),
])
def test_structured_outputs_dtype_and_producers_are_preserved(fn):
    x = tp.randn(4, 17)
    compiled = tp.compile(fn, strict_native=True, fullgraph=True)
    for value in (x, x + 1):
        got, expected = compiled(value), fn(value)
        assert type(got) is type(expected)
        if isinstance(expected, tuple):
            got, expected = got[0], expected[0]
        assert got.dtype == expected.dtype
        assert tp.allclose(got, expected, rtol=1e-4, atol=1e-5)
    assert _route(compiled) != "stax-dispatch"
