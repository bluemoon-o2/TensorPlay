# Copyright 2026 TensorPlay Authors
# SPDX-License-Identifier: Apache-2.0
"""Tests for pre-redispatch saved-tensor packing and early-stop checkpoint replay."""

import pytest
import tensorplay as tp
import tensorplay.nn as nn
import tensorplay.nn.functional as F
from tensorplay.utils.checkpoint import checkpoint


def _devices():
    devs = ["cpu"]
    if tp.cuda.is_available():
        devs.append("cuda")
    return devs


@pytest.mark.parametrize("device", _devices())
def test_non_reentrant_checkpoint_early_stops_before_final_linear_output(device):
    """During recomputation, early_stop=True halts inside the final linear's
    pre-redispatch node construction before computing or using its output."""
    tp.manual_seed(7)
    lin1 = nn.Linear(16, 32, bias=False).to(device)
    lin2 = nn.Linear(32, 16, bias=False).to(device)
    x0 = tp.randn(4, 16, device=device, requires_grad=True)
    x1 = x0.detach().clone().requires_grad_(True)
    grad_out = tp.randn(4, 16, device=device)

    post_linear_calls = 0

    def block(inp):
        nonlocal post_linear_calls
        h = F.silu(lin1(inp))
        out = lin2(h)
        post_linear_calls += 1
        return inp + out

    # Reference without checkpointing
    ref_out = block(x0)
    ref_out.backward(grad_out)
    ref_grads = (
        x0.grad.detach().clone(),
        lin1.weight.grad.detach().clone(),
        lin2.weight.grad.detach().clone(),
    )

    lin1.weight.grad = None
    lin2.weight.grad = None
    post_linear_calls = 0

    # Non-reentrant checkpoint with early_stop=True
    ckpt_out = checkpoint(block, x1, use_reentrant=False, early_stop=True)
    assert post_linear_calls == 1
    ckpt_out.backward(grad_out)

    # Recompute must halt before lin2 returns, so code after lin2 never re-runs.
    assert post_linear_calls == 1
    assert tp.allclose(ckpt_out, ref_out, atol=1e-5, rtol=1e-5)
    assert tp.allclose(x1.grad, ref_grads[0], atol=1e-5, rtol=1e-5)
    assert tp.allclose(lin1.weight.grad, ref_grads[1], atol=1e-5, rtol=1e-5)
    assert tp.allclose(lin2.weight.grad, ref_grads[2], atol=1e-5, rtol=1e-5)


@pytest.mark.parametrize("device", _devices())
def test_non_reentrant_checkpoint_early_stops_before_final_conv2d_output(device):
    """Pre-redispatch node creation also stops before the final conv2d output."""
    tp.manual_seed(11)
    conv1 = nn.Conv2d(4, 8, kernel_size=3, padding=1, bias=False).to(device)
    conv2 = nn.Conv2d(8, 4, kernel_size=3, padding=1, bias=False).to(device)
    x0 = tp.randn(2, 4, 8, 8, device=device, requires_grad=True)
    x1 = x0.detach().clone().requires_grad_(True)
    grad_out = tp.randn(2, 4, 8, 8, device=device)

    post_conv_calls = 0

    def block(inp):
        nonlocal post_conv_calls
        h = F.silu(conv1(inp))
        out = conv2(h)
        post_conv_calls += 1
        return inp + out

    ref_out = block(x0)
    ref_out.backward(grad_out)
    ref_grads = (
        x0.grad.detach().clone(),
        conv1.weight.grad.detach().clone(),
        conv2.weight.grad.detach().clone(),
    )

    conv1.weight.grad = None
    conv2.weight.grad = None
    post_conv_calls = 0

    ckpt_out = checkpoint(block, x1, use_reentrant=False, early_stop=True)
    assert post_conv_calls == 1
    ckpt_out.backward(grad_out)

    assert post_conv_calls == 1
    assert tp.allclose(ckpt_out, ref_out, atol=1e-5, rtol=1e-5)
    assert tp.allclose(x1.grad, ref_grads[0], atol=1e-5, rtol=1e-5)
    assert tp.allclose(conv1.weight.grad, ref_grads[1], atol=1e-5, rtol=1e-5)
    assert tp.allclose(conv2.weight.grad, ref_grads[2], atol=1e-5, rtol=1e-5)


def test_pre_redispatch_linear_shape_mismatch_raises_cleanly():
    """Pre-redispatch grad_fn construction must not leak or crash on bad shapes."""
    x = tp.randn(2, 8, requires_grad=True)
    w = tp.randn(4, 5, requires_grad=True)
    with pytest.raises(RuntimeError):
        _ = F.linear(x, w)
