"""Unit tests for CPU depthwise Conv2d SIMD kernels and oneDNN LSTM workspace cache."""

import numpy as np
import pytest

import tensorplay as tp
import tensorplay.nn as nn
import tensorplay.nn.functional as F


@pytest.mark.parametrize("k,s,p,d", [
    (7, 1, 3, 1),
    (5, 2, 2, 1),
    (3, 1, 2, 2),
])
def test_cpu_depthwise_conv2d_matches_float64_reference(k, s, p, d):
    rng = np.random.default_rng(303 + k)
    x_np = rng.standard_normal((3, 16, 17, 19)).astype(np.float32)
    w_np = rng.standard_normal((16, 1, k, k)).astype(np.float32)
    b_np = rng.standard_normal((16,)).astype(np.float32)

    x32 = tp.from_numpy(x_np.copy()).requires_grad_(True)
    w32 = tp.from_numpy(w_np.copy()).requires_grad_(True)
    b32 = tp.from_numpy(b_np.copy()).requires_grad_(True)
    y32 = F.conv2d(x32, w32, b32, stride=s, padding=p, dilation=d, groups=16)

    gy_np = rng.standard_normal(tuple(y32.shape)).astype(np.float32)
    y32.backward(tp.from_numpy(gy_np.copy()))

    x64 = tp.from_numpy(x_np.astype(np.float64)).requires_grad_(True)
    w64 = tp.from_numpy(w_np.astype(np.float64)).requires_grad_(True)
    b64 = tp.from_numpy(b_np.astype(np.float64)).requires_grad_(True)
    y64 = F.conv2d(x64, w64, b64, stride=s, padding=p, dilation=d, groups=16)
    y64.backward(tp.from_numpy(gy_np.astype(np.float64)))

    assert float((y32.double() - y64).abs().max().item()) < 1e-4
    assert float((x32.grad.double() - x64.grad).abs().max().item()) < 1e-4
    assert float((w32.grad.double() - w64.grad).abs().max().item()) < 1e-3
    assert float((b32.grad.double() - b64.grad).abs().max().item()) < 1e-4


def test_cpu_conv2d_grad_bias_channels_last_matches_nchw():
    tp.manual_seed(404)
    x = tp.randn(4, 64, 16, 16, requires_grad=True)
    conv = nn.Conv2d(64, 64, 7, padding=3, groups=64, bias=True)
    # Permute -> NHWC grad_output path used by ConvNeXt blocks.
    y = conv(x).permute(0, 2, 3, 1)
    gy_nhwc = tp.randn_like(y)
    y.backward(gy_nhwc)
    expected_gb = gy_nhwc.sum(dim=(0, 1, 2))
    assert float((conv.bias.grad - expected_gb).abs().max().item()) < 1e-3


def test_cpu_bilstm_cached_workspace_and_retain_graph():
    tp.manual_seed(505)
    lstm = nn.LSTM(64, 48, num_layers=2, batch_first=True, bidirectional=True)
    x = tp.randn(4, 24, 64, requires_grad=True)

    # First backward hits the cached oneDNN forward workspace.
    y, _ = lstm(x)
    loss = (y * y).sum()
    loss.backward(retain_graph=True)
    gx1 = x.grad.clone()
    gp1 = [p.grad.clone() for p in lstm.parameters()]

    # Second backward on the same graph exercises cache-miss replay fallback.
    x.grad.zero_()
    for p in lstm.parameters():
        p.grad.zero_()
    loss.backward()
    assert float((x.grad - gx1).abs().max().item()) < 1e-5
    for g1, p in zip(gp1, lstm.parameters()):
        assert float((p.grad - g1).abs().max().item()) < 1e-5
