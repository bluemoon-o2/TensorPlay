"""Tests for jagged/strided NestedTensor operations, ShapeProp/FakeTensorMode, unbind, chunk, and split."""

from __future__ import annotations

import pytest
import tensorplay as tp
import tensorplay.nn as nn


DEVICES = ["cpu"] + (["cuda"] if tp.cuda.is_available() else [])


def test_fake_tensor_and_shape_prop_jagged_nested():
    from tensorplay._subclasses.fake_tensor import FakeTensorMode
    from tensorplay.graph import symbolic_trace
    from tensorplay.graph.passes.shape_prop import ShapeProp

    dev = "cuda" if tp.cuda.is_available() else "cpu"
    lin = nn.Linear(32, 48).to(dev)
    vals = tp.randn(27, 32, device=dev, requires_grad=True)
    offsets = tp.tensor([0, 5, 16, 19, 27], device=dev)
    nt = tp.nested.nested_tensor_from_jagged(vals, offsets=offsets, max_seqlen=11)

    fake_mode = FakeTensorMode(nt.device)
    fake_nt = fake_mode.from_tensor(nt)
    assert fake_nt.is_nested
    assert tuple(fake_nt.shape) == tuple(nt.shape)

    gm = symbolic_trace(lin)
    ShapeProp([nt], fake_mode)(gm)
    placeholders = list(gm.graph.placeholders)
    assert placeholders[0].meta["tensor_meta"].is_quantized is False

    ref = lin(nt)
    out = tp.compile(lin)(nt)
    assert tp.allclose(ref.values(), out.values(), atol=1e-5)
    out.values().sum().backward()
    assert vals.grad is not None and lin.weight.grad is not None


@pytest.mark.parametrize("device", DEVICES)
def test_strided_nested_unbind(device: str) -> None:
    parts = [
        tp.randn(3, 8, device=device),
        tp.randn(5, 8, device=device),
        tp.randn(0, 8, device=device),
        tp.randn(2, 8, device=device),
    ]
    ns = tp.nested.nested_tensor(parts, layout=tp.strided)
    unbound = ns.unbind(0)
    assert len(unbound) == len(parts)
    for got, want in zip(unbound, parts):
        assert tuple(got.shape) == tuple(want.shape)
        assert got.device == want.device
        assert tp.allclose(got, want)

    # Negative dim wrapping to 0 is supported; non-zero dim raises RuntimeError.
    unbound_neg = ns.unbind(-3)
    assert len(unbound_neg) == len(parts)
    with pytest.raises(RuntimeError, match="dimension 0"):
        ns.unbind(1)
    with pytest.raises(IndexError):
        ns.unbind(3)

    # Inference mode hits NestedTensorCPU / NestedTensorCUDA dispatch directly.
    with tp.inference_mode():
        ns_inf = tp.nested.nested_tensor(
            [tp.ones(2, 4, device=device), tp.full((4, 4), 2.0, device=device)],
            layout=tp.strided,
        )
        u_inf = ns_inf.unbind(0)
        assert len(u_inf) == 2
        assert tuple(u_inf[0].shape) == (2, 4) and tp.allclose(u_inf[0], tp.ones(2, 4, device=device))
        assert tuple(u_inf[1].shape) == (4, 4) and tp.allclose(u_inf[1], tp.full((4, 4), 2.0, device=device))


@pytest.mark.parametrize("device", DEVICES)
def test_nested_is_quantized(device):
    """Jagged NestedTensor exposes is_quantized returning False for attribute, method, and functional calls."""
    values = tp.randn(10, 8, device=device)
    offsets = tp.tensor([0, 3, 10], dtype=tp.int64, device=device)
    nt = tp.nested.nested_tensor_from_jagged(values, offsets=offsets)

    assert nt.is_quantized() is False
    assert not nt.is_quantized
    assert nt.is_quantized == False  # noqa: E712
    assert nt.is_quantized != True  # noqa: E712
    assert hash(nt.is_quantized) == hash(False)
    assert tp.is_quantized(nt) is False


@pytest.mark.parametrize("device", DEVICES)
def test_nested_chunk_and_split_forward_backward(device):
    """Jagged NestedTensor chunk/split/split_with_sizes work along non-ragged dims with autograd."""
    vals = tp.randn(27, 32, device=device, requires_grad=True)
    offs = tp.tensor([0, 5, 16, 19, 27], dtype=tp.int64, device=device)
    nt = tp.nested.nested_tensor_from_jagged(vals, offsets=offs, max_seqlen=11)

    c1, c2 = nt.chunk(2, dim=-1)
    assert c1.shape == (4, 11, 16) and c2.shape == (4, 11, 16)
    padded_c = tp.nested.to_padded_tensor(c1 * 2.0 + c2 * 3.0, 0.0)
    dense_ref = tp.nested.to_padded_tensor(nt, 0.0)
    rc1, rc2 = dense_ref.chunk(2, dim=-1)
    assert tp.allclose(padded_c, rc1 * 2.0 + rc2 * 3.0, atol=1e-5)

    padded_c.sum().backward()
    expected_grad = tp.cat(
        [tp.full((27, 16), 2.0, device=device), tp.full((27, 16), 3.0, device=device)],
        dim=-1,
    )
    assert vals.grad is not None and tp.allclose(vals.grad, expected_grad)

    # Uneven chunk via functional call
    u_chunks = tp.chunk(nt, 3, dim=-1)
    assert [u.shape[-1] for u in u_chunks] == [11, 11, 10]

    # split with integer section size and list of sizes
    s_int = nt.split(12, dim=-1)
    assert [s.shape[-1] for s in s_int] == [12, 12, 8]

    vals.grad = None
    s1, s2, s3 = tp.split(nt, [10, 12, 10], dim=-1)
    assert [s1.shape[-1], s2.shape[-1], s3.shape[-1]] == [10, 12, 10]
    (s1.sum() + s2.sum() * 4.0 + s3.sum() * 7.0).backward()
    expected_grad2 = tp.cat(
        [
            tp.ones((27, 10), device=device),
            tp.full((27, 12), 4.0, device=device),
            tp.full((27, 10), 7.0, device=device),
        ],
        dim=-1,
    )
    assert tp.allclose(vals.grad, expected_grad2)

    # split_with_sizes method and functional call
    sw1, sw2 = nt.split_with_sizes((12, 20), dim=-1)
    assert sw1.shape == (4, 11, 12) and sw2.shape == (4, 11, 20)
    sw1_f, sw2_f = tp.split_with_sizes(nt, [12, 20], dim=2)
    assert tp.allclose(sw1._values, sw1_f._values) and tp.allclose(sw2._values, sw2_f._values)

    # Non-default ragged_idx (4-D transposed: (B, H=4, j, D=8), ragged_idx=2)
    v4 = tp.randn(15, 4, 8, device=device, requires_grad=True)
    o4 = tp.tensor([0, 4, 9, 15], dtype=tp.int64, device=device)
    nt4 = tp.nested.nested_tensor_from_jagged(v4, offsets=o4).transpose(1, 2)
    assert nt4._ragged_idx == 2
    h1, h2 = nt4.chunk(2, dim=1)
    assert h1._ragged_idx == 2 and h1.shape == (3, 2, 6, 8) and h2.shape == (3, 2, 6, 8)
    (h1.sum() * 2.0 + h2.sum()).backward()
    assert v4.grad is not None
    assert tp.allclose(v4.grad[:, :2, :], tp.full((15, 2, 8), 2.0, device=device))
    assert tp.allclose(v4.grad[:, 2:, :], tp.ones((15, 2, 8), device=device))

    # Rejects batch dim (0) and ragged dim
    with pytest.raises(RuntimeError, match="dim=0"):
        nt.chunk(2, dim=0)
    with pytest.raises(RuntimeError, match="ragged"):
        nt.chunk(2, dim=1)
    with pytest.raises(RuntimeError, match="dim=0"):
        nt.split(2, dim=0)
    with pytest.raises(RuntimeError, match="ragged"):
        nt.split(2, dim=1)
    with pytest.raises(RuntimeError, match="ragged"):
        nt4.split(2, dim=2)


@pytest.mark.parametrize("device", DEVICES)
def test_nested_chunk_preserves_lengths_holes(device):
    """Chunking a jagged NestedTensor carrying explicit lengths preserves row windows."""
    dense = tp.randn(3, 6, 8, device=device, requires_grad=True)
    starts = tp.tensor([1, 0, 2], dtype=tp.int64, device=device)
    lengths = tp.tensor([3, 5, 2], dtype=tp.int64, device=device)
    nt = tp.nested.narrow(dense, dim=1, start=starts, length=lengths, layout=tp.jagged)
    a, b = nt.chunk(2, dim=-1)
    assert a.lengths() is not None and b.lengths() is not None
    pad_a = tp.nested.to_padded_tensor(a, 0.0)
    pad_b = tp.nested.to_padded_tensor(b, 0.0)
    ref = tp.nested.to_padded_tensor(nt, 0.0)
    ref_a, ref_b = ref.chunk(2, dim=-1)
    assert tp.allclose(pad_a, ref_a) and tp.allclose(pad_b, ref_b)
    (pad_a.sum() + pad_b.sum()).backward()
    assert dense.grad is not None
