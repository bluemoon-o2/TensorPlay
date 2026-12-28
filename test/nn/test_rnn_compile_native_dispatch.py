"""Tests for fused native RNN/LSTM/GRU tracing under tp.compile."""

from __future__ import annotations

import copy

import pytest
import tensorplay as tp
import tensorplay.nn as nn
import tensorplay.nn.functional as F


DEVICES = ["cpu"] + (["cuda"] if tp.cuda.is_available() else [])


class _ConvBiLSTMNet(nn.Module):
    def __init__(self, in_ch: int = 16, conv_ch: int = 32, hidden: int = 24) -> None:
        super().__init__()
        self.conv = nn.Conv1d(in_ch, conv_ch, kernel_size=3, stride=2, padding=1)
        self.norm1 = nn.LayerNorm(conv_ch)
        self.lstm = nn.LSTM(
            input_size=conv_ch,
            hidden_size=hidden,
            num_layers=2,
            batch_first=True,
            bidirectional=True,
        )
        self.norm2 = nn.LayerNorm(hidden * 2)
        self.head = nn.Linear(hidden * 2, 10)

    def forward(self, x: tp.Tensor) -> tp.Tensor:
        h = self.conv(x).transpose(1, 2)
        h = F.gelu(self.norm1(h)).contiguous()
        out, _ = self.lstm(h)
        return self.head(self.norm2(out))


@pytest.mark.parametrize("device", DEVICES)
def test_compile_conv_bilstm_matches_eager_fwd_and_bwd(device: str) -> None:
    """Compiling Conv1d + 2-layer BiLSTM + Linear must match eager forward and gradients."""
    tp.manual_seed(17)
    eager = _ConvBiLSTMNet().to(device)
    compiled_mod = copy.deepcopy(eager)
    compiled = tp.compile(compiled_mod)

    for step in range(3):
        x_e = tp.randn(4, 16, 48, device=device, requires_grad=True)
        x_c = x_e.detach().clone().requires_grad_(True)
        eager.zero_grad()
        compiled_mod.zero_grad()

        y_e = eager(x_e)
        y_c = compiled(x_c)
        assert tp.allclose(y_c, y_e, atol=1e-4, rtol=1e-4), f"step {step} forward mismatch"

        y_e.mean().backward()
        y_c.mean().backward()
        assert tp.allclose(x_c.grad, x_e.grad, atol=1e-4, rtol=1e-4), f"step {step} input grad mismatch"
        for (name, pe), (_, pc) in zip(eager.named_parameters(), compiled_mod.named_parameters()):
            assert pc.grad is not None, f"missing grad for {name}"
            assert tp.allclose(pc.grad, pe.grad, atol=1e-4, rtol=1e-4), f"step {step} {name} grad mismatch"


@pytest.mark.skipif(not tp.cuda.is_available(), reason="requires CUDA")
@pytest.mark.parametrize("rnn_cls", [nn.LSTM, nn.GRU, nn.RNN])
def test_compile_native_cuda_rnn_variants(rnn_cls) -> None:
    """CUDA LSTM, GRU, and RNN modules must trace via native fused kernels with exact gradients."""
    tp.manual_seed(23)
    eager = rnn_cls(24, 32, num_layers=2, batch_first=True, bidirectional=True).cuda()
    compiled_mod = copy.deepcopy(eager)
    compiled = tp.compile(compiled_mod)

    x_e = tp.randn(4, 20, 24, device="cuda", requires_grad=True)
    x_c = x_e.detach().clone().requires_grad_(True)

    out_e, _ = eager(x_e)
    out_c, _ = compiled(x_c)
    assert tp.allclose(out_c, out_e, atol=1e-4, rtol=1e-4)

    out_e.sum().backward()
    out_c.sum().backward()
    assert tp.allclose(x_c.grad, x_e.grad, atol=1e-4, rtol=1e-4)
    for (name, pe), (_, pc) in zip(eager.named_parameters(), compiled_mod.named_parameters()):
        assert pc.grad is not None, f"missing grad for {name}"
        assert tp.allclose(pc.grad, pe.grad, atol=1e-4, rtol=1e-4), f"{name} grad mismatch"


@pytest.mark.skipif(not tp.cuda.is_available(), reason="requires CUDA")
def test_compile_lstm_fullgraph_still_supported() -> None:
    """fullgraph=True must remain functional for small LSTM modules."""
    tp.manual_seed(29)
    eager = nn.LSTM(8, 12, num_layers=1, batch_first=True).cuda()
    compiled_mod = copy.deepcopy(eager)
    compiled = tp.compile(compiled_mod, fullgraph=True)

    x_e = tp.randn(2, 4, 8, device="cuda", requires_grad=True)
    x_c = x_e.detach().clone().requires_grad_(True)
    out_e, _ = eager(x_e)
    out_c, _ = compiled(x_c)
    assert tp.allclose(out_c, out_e, atol=1e-4, rtol=1e-4)
    out_e.sum().backward()
    out_c.sum().backward()
    assert tp.allclose(x_c.grad, x_e.grad, atol=1e-4, rtol=1e-4)
