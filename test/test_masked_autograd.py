"""Tests for tp.masked reductions with dim=None and MaskedTensor autograd."""

from __future__ import annotations

import math
import warnings

import pytest
import tensorplay as tp
import tensorplay.masked as tpm


HAS_CUDA = tp.cuda.is_available()
DEVICES = ["cpu", "cuda"] if HAS_CUDA else ["cpu"]


def _make_mt(data, mask, requires_grad=False):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", UserWarning)
        return tpm.masked_tensor(data, mask, requires_grad=requires_grad)


@pytest.mark.parametrize("device", DEVICES)
def test_masked_mean_var_std_dim_none(device):
    x = tp.tensor([[1.0, 2.0, 3.0, 4.0], [5.0, 6.0, 7.0, 8.0]], device=device)
    m = tp.tensor([[1, 1, 0, 0], [1, 1, 1, 0]], dtype=tp.bool, device=device)

    # Valid elements: [1, 2, 5, 6, 7], mean = 4.2, sample var = 6.7, pop var = 5.36
    mean_val = tpm.mean(x, mask=m)
    assert tuple(mean_val.shape) == ()
    assert mean_val.item() == pytest.approx(4.2, rel=1e-5)

    mean_keep = tpm.mean(x, mask=m, keepdim=True)
    assert tuple(mean_keep.shape) == (1, 1)
    assert mean_keep.item() == pytest.approx(4.2, rel=1e-5)

    var_val = tpm.var(x, mask=m)
    assert tuple(var_val.shape) == ()
    assert var_val.item() == pytest.approx(6.7, rel=1e-5)

    var_pop = tpm.var(x, mask=m, unbiased=False)
    assert var_pop.item() == pytest.approx(5.36, rel=1e-5)

    std_val = tpm.std(x, mask=m)
    assert tuple(std_val.shape) == ()
    assert std_val.item() == pytest.approx(math.sqrt(6.7), rel=1e-5)

    # Scalar (0-D) masked mean / var / std with dim=None
    x0 = tp.tensor(3.5, device=device)
    m0 = tp.tensor(True, device=device)
    assert tpm.mean(x0, mask=m0).item() == pytest.approx(3.5, rel=1e-5)
    assert tpm.var(x0, mask=m0, unbiased=False).item() == pytest.approx(0.0, abs=1e-6)


@pytest.mark.parametrize("device", DEVICES)
def test_masked_tensor_requires_grad_and_backward(device):
    x = tp.tensor([[1.0, 2.0, 3.0, 4.0], [5.0, 6.0, 7.0, 8.0]], device=device)
    m = tp.tensor([[1, 1, 0, 0], [1, 1, 1, 0]], dtype=tp.bool, device=device)

    mt = _make_mt(x, m, requires_grad=True)
    assert mt.requires_grad is True
    assert mt.grad is None

    s = mt.sum()
    assert s.requires_grad is True
    assert s.get_data().item() == pytest.approx(21.0, rel=1e-5)
    s.backward()

    assert mt.grad is not None
    assert tpm.is_masked_tensor(mt.grad)
    assert mt.grad.get_mask().tolist() == m.tolist()
    assert mt.grad.get_data()[m].tolist() == pytest.approx([1.0] * 5, rel=1e-5)
    tp.testing.assert_close(
        mt.grad.to_tensor(0.0),
        tp.tensor([[1.0, 1.0, 0.0, 0.0], [1.0, 1.0, 1.0, 0.0]], device=device),
    )

    # Clearing grad via setter
    mt.grad = None
    assert mt.grad is None

    # Mean backward
    mt_mean = _make_mt(x, m, requires_grad=True)
    mn = mt_mean.mean()
    assert mn.requires_grad is True
    assert mn.get_data().item() == pytest.approx(4.2, rel=1e-5)
    mn.backward()

    assert mt_mean.grad is not None
    assert tpm.is_masked_tensor(mt_mean.grad)
    assert mt_mean.grad.get_data()[m].tolist() == pytest.approx([0.2] * 5, rel=1e-5)

    # Arithmetic + dim reduction + backward
    mt_arith = _make_mt(x, m, requires_grad=True)
    y = (mt_arith * 3.0).sum(dim=1).sum()
    y.backward()
    assert mt_arith.grad is not None
    assert mt_arith.grad.get_data()[m].tolist() == pytest.approx([3.0] * 5, rel=1e-5)

    # Variance backward
    mt_var = _make_mt(x, m, requires_grad=True)
    mt_var.var().backward()
    assert mt_var.grad is not None
    # d(var)/dx_i = 2 * (x_i - 4.2) / (5 - 1) = (x_i - 4.2) / 2
    expected_var_grad = [(v - 4.2) / 2.0 for v in (1.0, 2.0, 5.0, 6.0, 7.0)]
    assert mt_var.grad.get_data()[m].tolist() == pytest.approx(expected_var_grad, rel=1e-4)
