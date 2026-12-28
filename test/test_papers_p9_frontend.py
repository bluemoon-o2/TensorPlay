"""Regression tests for Phase 9 Python frontend, masked, and higher-order-ops fixes.

Covers:
- P0-16: Guarded capture in F.conv_transpose3d, F.conv_transpose1d, and F.conv_tbc
  with bias=None under tp.compile (0 SIGSEGV) and tp.export.export (0.0 diff).
- P1-52: Canonical dim=None handling in tp.masked.mean, tp.masked.var, and
  tp.masked.std on CPU and CUDA.
- P1-53: MaskedTensor requires_grad propagation, autograd through reductions and
  arithmetic, .backward(), and .grad delegation on CPU and CUDA.
- P1-54: tp.export.export and symbolic proxy unstack/stack support for
  tp._higher_order_ops.map on CPU and CUDA.
"""

from __future__ import annotations

import math
import warnings

import pytest

import tensorplay as tp
import tensorplay._higher_order_ops as hop
import tensorplay.masked as tpm
import tensorplay.nn as nn
import tensorplay.nn.functional as F
from tensorplay._higher_order_ops.utils import _stack_pytree, _unstack_pytree


HAS_CUDA = tp.cuda.is_available()
DEVICES = ["cpu", "cuda"] if HAS_CUDA else ["cpu"]


def _make_mt(data, mask, requires_grad=False):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", UserWarning)
        return tpm.masked_tensor(data, mask, requires_grad=requires_grad)


# ---------------------------------------------------------------------------
# P0-16: conv_transpose3d / conv_transpose1d / conv_tbc capture with bias=None
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("device", DEVICES)
def test_p0_16_conv_transpose3d_nobias_compile_and_export(device):
    tp.manual_seed(0)
    m = nn.ConvTranspose3d(4, 4, kernel_size=2, stride=2, bias=False).to(device).eval()
    x = tp.randn(1, 4, 4, 4, 4, device=device)

    ref = m(x)

    cm = tp.compile(m)
    out_compile = cm(x)
    assert float((out_compile - ref).abs().max().item()) <= 1e-5

    ep = tp.export.export(m, (x,))
    out_export = ep.module()(x)
    assert float((out_export - ref).abs().max().item()) == 0.0


@pytest.mark.parametrize("device", DEVICES)
def test_p0_16_conv_transpose3d_nobias_compile_train(device):
    tp.manual_seed(1)
    m_ref = nn.ConvTranspose3d(4, 4, kernel_size=2, stride=2, bias=False).to(device)
    m_cmp = nn.ConvTranspose3d(4, 4, kernel_size=2, stride=2, bias=False).to(device)
    m_cmp.load_state_dict(m_ref.state_dict())

    x_ref = tp.randn(2, 4, 4, 4, 4, device=device, requires_grad=True)
    x_cmp = x_ref.detach().clone().requires_grad_(True)

    y_ref = m_ref(x_ref)
    y_ref.sum().backward()

    y_cmp = tp.compile(m_cmp)(x_cmp)
    y_cmp.sum().backward()

    assert float((y_cmp - y_ref).abs().max().item()) <= 1e-5
    assert float((x_cmp.grad - x_ref.grad).abs().max().item()) <= 1e-5
    assert float((m_cmp.weight.grad - m_ref.weight.grad).abs().max().item()) <= 1e-4


@pytest.mark.parametrize("device", DEVICES)
def test_p0_16_conv_transpose1d_nobias_compile_and_export(device):
    tp.manual_seed(2)
    m = nn.ConvTranspose1d(4, 6, kernel_size=3, stride=2, padding=1, bias=False).to(device).eval()
    x = tp.randn(2, 4, 8, device=device)

    ref = m(x)
    out_compile = tp.compile(m)(x)
    assert float((out_compile - ref).abs().max().item()) <= 1e-5

    ep = tp.export.export(m, (x,))
    out_export = ep.module()(x)
    assert float((out_export - ref).abs().max().item()) == 0.0


@pytest.mark.parametrize("device", DEVICES)
def test_p0_16_conv_tbc_nobias_compile_and_export(device):
    tp.manual_seed(3)

    class ConvTBCMod(nn.Module):
        def __init__(self):
            super().__init__()
            self.weight = nn.Parameter(tp.randn(3, 4, 5))

        def forward(self, x):
            return F.conv_tbc(x, self.weight, None, 1)

    m = ConvTBCMod().to(device).eval()
    x = tp.randn(6, 2, 4, device=device)

    ref = m(x)
    out_compile = tp.compile(m)(x)
    assert float((out_compile - ref).abs().max().item()) <= 1e-5

    ep = tp.export.export(m, (x,))
    out_export = ep.module()(x)
    assert float((out_export - ref).abs().max().item()) == 0.0


# ---------------------------------------------------------------------------
# P1-52: tp.masked.mean / var / std with dim=None
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("device", DEVICES)
def test_p1_52_masked_mean_var_std_dim_none(device):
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


# ---------------------------------------------------------------------------
# P1-53: MaskedTensor requires_grad, backward, and grad
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("device", DEVICES)
def test_p1_53_masked_tensor_requires_grad_and_backward(device):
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


# ---------------------------------------------------------------------------
# P1-54: tp.export.export on tp._higher_order_ops.map
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("device", DEVICES)
def test_p1_54_map_export_and_compile(device):
    tp.manual_seed(4)

    class MapMod(nn.Module):
        def forward(self, xs, w):
            return hop.map(lambda xi, b: xi * b + 0.25, xs, w)

    m = MapMod().to(device).eval()
    xs = tp.randn(5, 2, 6, device=device)
    w = tp.randn(6, device=device)

    ref = m(xs, w)
    ep = tp.export.export(m, (xs, w))
    out_exp = ep.module()(xs, w)
    assert float((out_exp - ref).abs().max().item()) == 0.0

    # Exported map_impl also executes cleanly for another leading dimension
    xs_other = tp.randn(7, 2, 6, device=device)
    ref_other = m(xs_other, w)
    out_other = ep.module()(xs_other, w)
    assert float((out_other - ref_other).abs().max().item()) == 0.0

    # Compiled forward + backward still works cleanly
    xs_c = xs.detach().clone().requires_grad_(True)
    w_c = w.detach().clone().requires_grad_(True)
    xs_e = xs.detach().clone().requires_grad_(True)
    w_e = w.detach().clone().requires_grad_(True)
    y_c = tp.compile(m)(xs_c, w_c)
    y_e = m(xs_e, w_e)
    y_c.sum().backward()
    y_e.sum().backward()
    assert float((y_c - y_e).abs().max().item()) <= 1e-5
    assert float((xs_c.grad - xs_e.grad).abs().max().item()) <= 1e-5
    assert float((w_c.grad - w_e.grad).abs().max().item()) <= 1e-5


@pytest.mark.parametrize("device", DEVICES)
def test_p1_54_map_export_closed_over_param_and_tuple_output(device):
    tp.manual_seed(5)

    class MapClosureTupleMod(nn.Module):
        def __init__(self):
            super().__init__()
            self.scale = nn.Parameter(tp.randn(6))

        def forward(self, xs):
            return hop.map(lambda xi: (xi * self.scale, xi + 1.0), xs)

    m = MapClosureTupleMod().to(device).eval()
    xs = tp.randn(4, 2, 6, device=device)
    ref0, ref1 = m(xs)

    ep = tp.export.export(m, (xs,))
    out0, out1 = ep.module()(xs)
    assert float((out0 - ref0).abs().max().item()) == 0.0
    assert float((out1 - ref1).abs().max().item()) == 0.0


def test_p1_54_unstack_stack_pytree_accepts_proxy():
    class UnstackStackMod(nn.Module):
        def forward(self, xs):
            steps = _unstack_pytree((xs,))
            outs = [step[0] * 2.0 for step in steps]
            return _stack_pytree(outs)

    xs = tp.randn(3, 4)
    ep = tp.export.export(UnstackStackMod().eval(), (xs,))
    out = ep.module()(xs)
    assert float((out - xs * 2.0).abs().max().item()) == 0.0
