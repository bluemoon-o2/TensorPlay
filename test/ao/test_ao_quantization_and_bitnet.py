"""Tests for tp.ao weight-only quantization, AWQ/SmoothQuant checkpointing, and BitNetLinear."""

from __future__ import annotations

import tempfile
import warnings
from pathlib import Path

import pytest
import tensorplay as tp
import tensorplay.ao.quantization as aoq
import tensorplay.nn as nn
from tensorplay.ao.quantization import (
    float8_weight_only,
    int4_weight_only,
    quantize_,
)
from tensorplay.ao.quantization.bitnet import (
    BitNetLinear,
    bitnet_linear_packed,
    pack_ternary,
    quantize_bitnet_weight,
)


HAS_CUDA = tp.cuda.is_available()
requires_cuda = pytest.mark.skipif(not HAS_CUDA, reason="CUDA not available")
DEVICES = ["cpu", "cuda"] if HAS_CUDA else ["cpu"]


# ---------------------------------------------------------------------------
# Int4 & Float8 weight-only quantization
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("device", DEVICES)
def test_int4_weight_only_handles_1d_3d_4d_activations(device):
    """int4_weight_only flattens arbitrary leading dims and restores output shape."""
    lin = nn.Linear(64, 32, bias=True).to(device)
    x3 = tp.randn(2, 8, 64, device=device)
    ref3 = lin(x3)
    quantize_(lin, int4_weight_only(groupsize=32))

    y3 = lin(x3)
    assert tuple(y3.shape) == (2, 8, 32)
    cos = float((y3.flatten() * ref3.flatten()).sum() / (y3.norm() * ref3.norm()))
    assert cos > 0.98
    assert tuple(lin(tp.randn(64, device=device)).shape) == (32,)
    assert tuple(lin(tp.randn(2, 3, 4, 64, device=device)).shape) == (2, 3, 4, 32)


@pytest.mark.parametrize("device", DEVICES)
def test_float8_weight_only_no_warning_under_no_grad(device):
    """float8_weight_only emits no autograd UserWarning when called under tp.no_grad()."""
    mod = nn.Linear(32, 32).to(device)
    quantize_(mod, float8_weight_only())
    x = tp.randn(2, 4, 32, device=device)
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        with tp.no_grad():
            y = mod(x)
    assert tuple(y.shape) == (2, 4, 32)
    assert not y.requires_grad
    assert len(caught) == 0, [str(w.message) for w in caught]


# ---------------------------------------------------------------------------
# AWQ & SmoothQuant act_pre_scale save/load round-trip
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("use_subclass", [False, True])
def test_awq_checkpoint_roundtrip(device, use_subclass):
    tp.manual_seed(29)
    dtype = tp.float16 if device == "cuda" else tp.float32
    base = aoq.Int4WeightOnlyConfig(groupsize=64, tensor_subclass=use_subclass)

    def _make_mlp():
        return nn.Sequential(
            nn.Linear(128, 128), nn.SiLU(), nn.Linear(128, 64)
        ).to(device=device, dtype=dtype).eval()

    m = _make_mlp()
    x_cal = tp.randn(8, 128, device=device, dtype=dtype)
    x_eval = tp.randn(4, 128, device=device, dtype=dtype)

    tp.ao.quantize_(m, aoq.AWQConfig(base, step="prepare", scale_search_space_size=10))
    with tp.no_grad():
        _ = m(x_cal)
    tp.ao.quantize_(m, aoq.AWQConfig(base, step="convert"))
    with tp.no_grad():
        y_q = m(x_eval)

    with tempfile.TemporaryDirectory() as td:
        ckpt = Path(td) / "awq.pt"
        sd_saved = m.state_dict()
        if not use_subclass:
            assert any("act_pre_scale" in k for k in sd_saved.keys())
        tp.save(sd_saved, str(ckpt))
        sd_loaded = tp.load(str(ckpt), weights_only=True)

        m2 = _make_mlp()
        tp.ao.quantize_(m2, aoq.AWQConfig(base, step="prepare_for_loading"))
        tp.ao.quantize_(m2, aoq.AWQConfig(base, step="convert"))
        m2.load_state_dict(sd_loaded)
        with tp.no_grad():
            y_rt = m2(x_eval)

    assert float((y_q - y_rt).abs().max().item()) == 0.0
    if use_subclass:
        assert float((m[0].weight._act_pre_scale - m2[0].weight._act_pre_scale).abs().max().item()) == 0.0
        assert float((m[2].weight._act_pre_scale - m2[2].weight._act_pre_scale).abs().max().item()) == 0.0
    else:
        assert float((m[0].act_pre_scale - m2[0].act_pre_scale).abs().max().item()) == 0.0
        assert float((m[2].act_pre_scale - m2[2].act_pre_scale).abs().max().item()) == 0.0


@pytest.mark.parametrize("use_subclass", [False, True])
def test_smoothquant_checkpoint_roundtrip(use_subclass):
    tp.manual_seed(31)
    base = aoq.Int4WeightOnlyConfig(groupsize=64, tensor_subclass=use_subclass)

    def _make_mlp():
        return nn.Sequential(nn.Linear(128, 64)).eval()

    m = _make_mlp()
    x_cal = tp.randn(8, 128)
    x_eval = tp.randn(4, 128)

    tp.ao.quantize_(m, aoq.SmoothQuantConfig(base, step="prepare"))
    with tp.no_grad():
        _ = m(x_cal)
    tp.ao.quantize_(m, aoq.SmoothQuantConfig(base, step="convert"))
    with tp.no_grad():
        y_q = m(x_eval)

    with tempfile.TemporaryDirectory() as td:
        ckpt = Path(td) / "sq.pt"
        sd = m.state_dict()
        if not use_subclass:
            assert any("act_pre_scale" in k for k in sd.keys())
        tp.save(sd, str(ckpt))
        sd_loaded = tp.load(str(ckpt), weights_only=True)

        m2 = _make_mlp()
        tp.ao.quantize_(m2, aoq.SmoothQuantConfig(base, step="prepare"))
        with tp.no_grad():
            _ = m2(tp.randn(2, 128))
        tp.ao.quantize_(m2, aoq.SmoothQuantConfig(base, step="convert"))
        m2.load_state_dict(sd_loaded)
        with tp.no_grad():
            y_rt = m2(x_eval)

    assert float((y_q - y_rt).abs().max().item()) == 0.0


# ---------------------------------------------------------------------------
# BitNetLinear compile and AMP dtype preservation
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("device", DEVICES)
def test_bitnet_linear_compile(device):
    tp.manual_seed(37)
    m = BitNetLinear(64, 32).to(device)
    m_ref = BitNetLinear(64, 32).to(device)
    m_ref.load_state_dict(m.state_dict())

    x = tp.randn(4, 64, device=device, requires_grad=True)
    x_ref = x.detach().clone().requires_grad_(True)

    cm = tp.compile(m)
    y = cm(x)
    y.sum().backward()

    y_ref = m_ref(x_ref)
    y_ref.sum().backward()

    assert float((y - y_ref).abs().max().item()) <= 1e-4
    assert x.grad is not None and m.weight.grad is not None
    assert float((x.grad - x_ref.grad).abs().max().item()) <= 1e-4
    assert float((m.weight.grad - m_ref.weight.grad).abs().max().item()) <= 1e-3


@requires_cuda
@pytest.mark.parametrize("dtype", [tp.bfloat16, tp.float16, tp.float32])
def test_bitnet_linear_preserves_input_dtype_cuda(dtype):
    tp.manual_seed(41)
    m = BitNetLinear(64, 32).cuda()
    x = tp.randn(4, 64, device="cuda", dtype=dtype, requires_grad=True)
    y = m(x)
    assert y.dtype == dtype
    y.sum().backward()
    assert x.grad is not None and x.grad.dtype == dtype
    assert m.weight.grad is not None and m.weight.grad.dtype == m.weight.dtype
    assert m.bias.grad is not None and m.bias.grad.dtype == m.bias.dtype


def test_bitnet_linear_packed_preserves_dtype_cpu():
    tp.manual_seed(43)
    m = BitNetLinear(64, 32).eval()
    codes, scale = quantize_bitnet_weight(m.weight)
    packed = pack_ternary(codes)
    x = tp.randn(4, 64, dtype=tp.bfloat16)
    y = bitnet_linear_packed(x, packed, scale, 64, bias=m.bias)
    assert y.dtype == tp.bfloat16
