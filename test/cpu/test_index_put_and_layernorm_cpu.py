"""Tests for CPU 1D dim-0 advanced indexing and LayerNorm backward kernels."""

import pytest
import tensorplay as tp
import tensorplay.nn as nn


@pytest.mark.parametrize("inner", [1, 3, 7, 16, 64, 192])
@pytest.mark.parametrize("idx_dtype", [tp.int64, tp.int32])
def test_cpu_index_put_accumulate_dim0_1d_and_strided_grad(inner, idx_dtype):
    tp.manual_seed(42)
    N, E = 144, 1264
    x = tp.randn(N, inner, dtype=tp.float32, requires_grad=True)
    idx = tp.randint(-N, N, (E,), dtype=idx_dtype)
    go_wide = tp.randn(E, inner * 3, dtype=tp.float32)
    # Non-contiguous row-strided slice matching concatenation backward layout.
    go_slice = go_wide[:, inner : 2 * inner]

    y = x[idx]
    y.backward(go_slice)

    # Reference via explicit index_add on contiguous slice.
    idx_pos = tp.where(idx < 0, idx + N, idx).to(tp.int64)
    ref_x = x.detach().index_select(0, idx_pos)
    assert (y.detach() - ref_x).abs().max().item() == 0.0

    ref_grad = tp.zeros_like(x.detach())
    ref_grad.index_add_(0, idx_pos, go_slice.contiguous())
    assert (x.grad - ref_grad).abs().max().item() < 1e-4


def test_cpu_index_put_dim0_1d_bounds_check():
    x = tp.zeros(8, 16, dtype=tp.float32)
    bad_idx = tp.tensor([0, 8, 1], dtype=tp.int64)
    vals = tp.ones(3, 16, dtype=tp.float32)
    with pytest.raises(IndexError):
        x.index_put_((bad_idx,), vals, accumulate=True)
    # Destination remains unmodified when bounds check fails.
    assert x.abs().max().item() == 0.0


@pytest.mark.parametrize("rows,cols", [(16, 12), (144, 64), (1264, 64), (64, 192)])
def test_cpu_layernorm_backward_numerical_accuracy(rows, cols):
    tp.manual_seed(11)
    x_base = tp.randn(rows, cols, dtype=tp.float32)
    w_base = tp.randn(cols, dtype=tp.float32)
    b_base = tp.randn(cols, dtype=tp.float32)
    go = tp.randn(rows, cols, dtype=tp.float32)

    ln = nn.LayerNorm(cols, eps=1e-5)
    with tp.no_grad():
        ln.weight.copy_(w_base)
        ln.bias.copy_(b_base)

    x1 = x_base.clone().requires_grad_(True)
    y1 = ln(x1)
    y1.backward(go)

    # Explicit fp64 reference.
    x64 = x_base.double().requires_grad_(True)
    w64 = w_base.double().requires_grad_(True)
    b64 = b_base.double().requires_grad_(True)
    mean = x64.mean(dim=-1, keepdim=True)
    var = ((x64 - mean) ** 2).mean(dim=-1, keepdim=True)
    y64 = (x64 - mean) * tp.rsqrt(var + 1e-5) * w64 + b64
    y64.backward(go.double())

    assert (y1.detach().double() - y64.detach()).abs().max().item() < 2e-5
    assert (x1.grad.double() - x64.grad).abs().max().item() < 2e-5
    assert (ln.weight.grad.double() - w64.grad).abs().max().item() < 5e-4
    assert (ln.bias.grad.double() - b64.grad).abs().max().item() < 5e-4
