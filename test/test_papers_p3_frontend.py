"""Regression tests for Phase 3 frontend fixes: RMSNorm, SymInt arange, NestedTensor & utils."""

from __future__ import annotations

import os
import subprocess
import sys

import pytest

import tensorplay as tp
import tensorplay.nn as nn
import tensorplay.nn.functional as F

DEVICES = ["cpu"] + (["cuda"] if tp.cuda.is_available() else [])


@pytest.mark.parametrize("device", DEVICES)
def test_p0_07_frozen_rmsnorm_lora_compile_preserves_autograd(device):
    """tp.compile on a frozen-RMSNorm LoRA module preserves autograd and exact grads."""

    class LoRANorm(nn.Module):
        def __init__(self):
            super().__init__()
            self.emb = nn.Embedding(32, 32)
            self.emb.weight.requires_grad_(False)
            self.a = nn.Parameter(tp.randn(4, 32) * 0.1)
            self.b = nn.Parameter(tp.randn(32, 4) * 0.1)
            self.norm_f = nn.RMSNorm(32)
            self.norm_f.weight.requires_grad_(False)

        def forward(self, ids):
            h = self.emb(ids)
            h = h + F.linear(F.linear(h, self.a), self.b)
            return self.norm_f(h)

    tp.manual_seed(0)
    mod = LoRANorm().to(device)
    ids = tp.randint(0, 32, (2, 8), device=device)

    y_eager = mod(ids)
    assert y_eager.requires_grad
    y_eager.pow(2).mean().backward()
    ga_ref = mod.a.grad.detach().clone()
    gb_ref = mod.b.grad.detach().clone()
    assert mod.emb.weight.grad is None
    assert mod.norm_f.weight.grad is None

    mod.zero_grad()
    compiled = tp.compile(mod)
    y_compiled = compiled(ids)
    assert y_compiled.requires_grad
    assert y_compiled.grad_fn is not None
    y_compiled.pow(2).mean().backward()

    assert tp.allclose(y_compiled.detach(), y_eager.detach(), atol=1e-5)
    assert mod.a.grad is not None and tp.allclose(mod.a.grad, ga_ref, atol=1e-5)
    assert mod.b.grad is not None and tp.allclose(mod.b.grad, gb_ref, atol=1e-5)
    assert mod.emb.weight.grad is None
    assert mod.norm_f.weight.grad is None

    with tp.no_grad():
        y_ng = tp.compile(mod)(ids)
        assert not y_ng.requires_grad
        assert tp.allclose(y_ng, y_eager.detach(), atol=1e-5)


@pytest.mark.parametrize("device", DEVICES)
def test_p0_07_export_rmsnorm_non_regression(device):
    """tp.export.export continues to trace RMSNorm cleanly in static and dynamic modes."""
    mod = nn.RMSNorm(16).to(device)
    x = tp.randn(2, 6, 16, device=device)
    ep = tp.export.export(mod, (x,))
    assert tp.allclose(ep(x), mod(x), atol=1e-5)

    bdim = tp.export.Dim("batch", min=1, max=16)
    ep_dyn = tp.export.export(mod, (x,), dynamic_shapes={"x": {0: bdim}})
    x2 = tp.randn(5, 6, 16, device=device)
    assert tp.allclose(ep_dyn(x2), mod(x2), atol=1e-5)


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("affine", [True, False])
def test_p1_25_rmsnorm_device_fallback_on_complex_real_proxy(device, affine):
    """RMSNorm compiles cleanly on .real views with and without affine weights."""

    class ComplexRealNorm(nn.Module):
        def __init__(self):
            super().__init__()
            self.norm = nn.RMSNorm(16, elementwise_affine=affine)

        def forward(self, x):
            return self.norm(tp.complex(x, x).real)

    mod = ComplexRealNorm().to(device)
    x = tp.randn(2, 8, 16, device=device, requires_grad=True)
    y_ref = mod(x.detach())

    compiled = tp.compile(mod)
    y = compiled(x)
    assert tp.allclose(y.detach(), y_ref, atol=1e-5)
    y.sum().backward()
    assert x.grad is not None
    if affine:
        assert mod.norm.weight.grad is not None


@pytest.mark.parametrize("device", DEVICES)
def test_p1_20_symint_arange_compile_dynamic(device):
    """tp.arange accepts SymInt bounds across 1/2/3-arg dynamic compilations."""
    f1 = tp.compile(
        lambda x: x + tp.arange(x.shape[0], device=x.device).unsqueeze(1),
        dynamic=True,
        strict_native=True,
    )
    f2 = tp.compile(
        lambda x: x + tp.arange(1, x.shape[0] + 1, device=x.device).unsqueeze(1),
        dynamic=True,
        strict_native=True,
    )
    f3 = tp.compile(
        lambda x: x
        + tp.arange(0, x.shape[0] * 2, 2, dtype=tp.float32, device=x.device).unsqueeze(1),
        dynamic=True,
        strict_native=True,
    )

    for n in (16, 24, 7):
        x1 = tp.randn(n, 8, device=device, requires_grad=True)
        y1 = f1(x1)
        assert tp.allclose(
            y1.detach(),
            x1.detach() + tp.arange(n, device=device).unsqueeze(1),
            atol=1e-5,
        )
        y1.sum().backward()
        assert x1.grad is not None and tp.allclose(x1.grad, tp.ones_like(x1))

        x2 = tp.randn(n, 8, device=device, requires_grad=True)
        y2 = f2(x2)
        assert tp.allclose(
            y2.detach(),
            x2.detach() + tp.arange(1, n + 1, device=device).unsqueeze(1),
            atol=1e-5,
        )
        y2.sum().backward()
        assert x2.grad is not None and tp.allclose(x2.grad, tp.ones_like(x2))

        x3 = tp.randn(n, 8, device=device, requires_grad=True)
        y3 = f3(x3)
        assert tp.allclose(
            y3.detach(),
            x3.detach() + tp.arange(0, n * 2, 2, dtype=tp.float32, device=device).unsqueeze(1),
            atol=1e-5,
        )
        y3.sum().backward()
        assert x3.grad is not None and tp.allclose(x3.grad, tp.ones_like(x3))


def test_p1_20_symint_arange_eager_and_out():
    """Eager tp.arange handles concrete SymInt arguments with and without out=."""
    s = tp.SymInt.symbolic("s0", 6)
    assert tp.equal(tp.arange(s), tp.arange(6))
    assert tp.equal(tp.arange(1, s), tp.arange(1, 6))
    assert tp.equal(tp.arange(0, s, 2), tp.arange(0, 6, 2))

    buf = tp.empty(6, dtype=tp.int64)
    out = tp.arange(s, out=buf)
    assert out is buf
    assert tp.equal(buf, tp.arange(6))


@pytest.mark.parametrize("device", DEVICES)
def test_p1_22_nested_is_quantized(device):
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
def test_p2_09_nested_chunk_and_split_forward_backward(device):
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
def test_p2_09_nested_chunk_preserves_lengths_holes(device):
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


def test_p2_10_utils_checkpoint_lazy_export():
    """tensorplay.utils exposes checkpoint lazily without explicit submodule import or CUDA init."""
    code = (
        "import tensorplay as tp; "
        "assert hasattr(tp.utils, 'checkpoint'); "
        "assert callable(tp.utils.checkpoint.checkpoint); "
        "assert not tp.cuda._is_cpp_initialized()"
    )
    env = dict(os.environ)
    res = subprocess.run(
        [sys.executable, "-c", code],
        env=env,
        capture_output=True,
        text=True,
        check=True,
    )
    assert res.returncode == 0
