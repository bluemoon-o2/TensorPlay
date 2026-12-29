"""Tests for Stax channels-last conv2d lowering over shared structural views."""

from __future__ import annotations

import warnings

import pytest

import tensorplay as tp
import tensorplay.nn as nn
import tensorplay.nn.functional as F


class _ReshapeConvBlock(nn.Module):
    """Attention-style transpose+reshape followed by upsample and conv2d."""

    def __init__(self, channels: int = 32) -> None:
        super().__init__()
        self.proj = nn.Linear(channels, channels)
        self.conv1 = nn.Conv2d(channels, channels, kernel_size=3, padding=1)
        self.conv2 = nn.Conv2d(channels, channels, kernel_size=3, padding=1)

    def forward(self, x: tp.Tensor) -> tp.Tensor:
        b, c, h, w = x.shape
        seq = x.reshape(b, c, h * w).transpose(1, 2)
        seq = self.proj(seq)
        # Shared non-contiguous structural view reshaped to 4D before conv2d.
        feat = seq.transpose(1, 2).reshape(b, c, h, w)
        y1 = self.conv1(feat)
        up = F.interpolate(feat + y1, scale_factor=2.0, mode="nearest")
        return self.conv2(up)


@pytest.mark.skipif(not tp.cuda.is_available(), reason="CUDA required")
@pytest.mark.parametrize("use_autocast", [False, True])
def test_conv2d_channels_last_after_structural_view_no_fallback(use_autocast):
    """Conv2d requesting channels-last strides over a reshaped view must not fall back."""
    tp.manual_seed(11)
    mod = _ReshapeConvBlock(32).cuda().eval()
    x = tp.randn(2, 32, 8, 8, device="cuda", dtype=tp.float32)

    with tp.no_grad(), tp.amp.autocast("cuda", dtype=tp.bfloat16, enabled=use_autocast):
        expected = mod(x)

    compiled = tp.compile(mod)
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        with tp.no_grad(), tp.amp.autocast("cuda", dtype=tp.bfloat16, enabled=use_autocast):
            actual = compiled(x)

    fallback_warnings = [
        str(w.message)
        for w in caught
        if "Stax lowering failed" in str(w.message) or "FixedLayout" in str(w.message)
    ]
    assert not fallback_warnings, f"Unexpected Stax fallback: {fallback_warnings}"

    tol = 2e-2 if use_autocast else 1e-4
    assert (actual.float() - expected.float()).abs().max().item() < tol


@pytest.mark.skipif(not tp.cuda.is_available(), reason="CUDA required")
def test_multiple_conv2d_consumers_share_reshaped_transpose_view():
    """Two conv2d consumers with distinct reshape targets over one transposed view."""

    class _DualConv(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.conv_a = nn.Conv2d(16, 16, kernel_size=3, padding=1)
            self.conv_b = nn.Conv2d(16, 16, kernel_size=1)

        def forward(self, x: tp.Tensor) -> tp.Tensor:
            t = x.transpose(1, 2)  # [B, 16, 64]
            a = self.conv_a(t.reshape(2, 16, 8, 8))
            b = self.conv_b(t.reshape(2, 16, 4, 16))
            return a.reshape(2, 16, 64) + b.reshape(2, 16, 64)

    tp.manual_seed(17)
    mod = _DualConv().cuda().eval()
    x = tp.randn(2, 64, 16, device="cuda")

    with tp.no_grad(), tp.amp.autocast("cuda", dtype=tp.bfloat16):
        expected = mod(x)

    compiled = tp.compile(mod)
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        with tp.no_grad(), tp.amp.autocast("cuda", dtype=tp.bfloat16):
            actual = compiled(x)

    assert not any("FixedLayout" in str(w.message) for w in caught)
    assert (actual.float() - expected.float()).abs().max().item() < 2e-2
