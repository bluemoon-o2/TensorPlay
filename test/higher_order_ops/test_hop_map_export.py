"""Tests for tp.export.export and symbolic proxy unstack/stack on tp._higher_order_ops.map."""

from __future__ import annotations

import pytest
import tensorplay as tp
import tensorplay._higher_order_ops as hop
import tensorplay.nn as nn
from tensorplay._higher_order_ops.utils import _stack_pytree, _unstack_pytree


HAS_CUDA = tp.cuda.is_available()
DEVICES = ["cpu", "cuda"] if HAS_CUDA else ["cpu"]


@pytest.mark.parametrize("device", DEVICES)
def test_map_export_and_compile(device):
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
def test_map_export_closed_over_param_and_tuple_output(device):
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


def test_unstack_stack_pytree_accepts_proxy():
    class UnstackStackMod(nn.Module):
        def forward(self, xs):
            steps = _unstack_pytree((xs,))
            outs = [step[0] * 2.0 for step in steps]
            return _stack_pytree(outs)

    xs = tp.randn(3, 4)
    ep = tp.export.export(UnstackStackMod().eval(), (xs,))
    out = ep.module()(xs)
    assert float((out - xs * 2.0).abs().max().item()) == 0.0
