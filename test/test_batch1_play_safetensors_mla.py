"""Tests for Batch 1 Step 4: zero-pickle .play IR, Safetensors non-monotonic/U16, and MLA CUDA/dropout/absorption."""

from __future__ import annotations

import json
import pickle
import struct

import pytest

import tensorplay as tp
import tensorplay.nn as nn
from tensorplay.export import serde
from tensorplay.nn.modules.latent_attention import MultiheadLatentAttention
from tensorplay.serialization.archive import read_safetensors_file


class _TinyNet(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.fc1 = nn.Linear(8, 12)
        self.fc2 = nn.Linear(12, 4)

    def forward(self, x: tp.Tensor) -> tp.Tensor:
        return self.fc2(tp.relu(self.fc1(x)))


def test_zero_pickle_play_and_serde_roundtrip(tmp_path, monkeypatch) -> None:
    def _forbid_pickle(*args, **kwargs):
        raise AssertionError("pickle must never be invoked during zero-pickle export/load")

    monkeypatch.setattr(pickle, "dumps", _forbid_pickle)
    monkeypatch.setattr(pickle, "loads", _forbid_pickle)

    model = _TinyNet()
    x = tp.randn(2, 8)
    expected = model(x)

    ep = tp.export.export(model, (x,))

    # 1. Direct serde serialize/deserialize without pickle
    artifact = serde.serialize(ep)
    assert isinstance(artifact.exported_program, bytes)
    assert isinstance(artifact.example_inputs, bytes)
    # Must be valid UTF-8 JSON with no pickle markers
    ir_text = artifact.exported_program.decode("utf-8")
    assert "__pickle__" not in ir_text
    assert '"kind": "pickle"' not in ir_text
    restored = serde.deserialize(artifact, state_dict=ep.state_dict)
    assert tp.allclose(restored.module()(x), expected, atol=1e-5, rtol=1e-5)

    # 2. Full .play archive save/load without pickle
    play_path = tmp_path / "tiny.play"
    tp.export.save(ep, str(play_path))
    loaded = tp.export.load(str(play_path))
    assert tp.allclose(loaded.module()(x), expected, atol=1e-5, rtol=1e-5)

    # 3. Forged pickled payload in JSON IR must be rejected
    with pytest.raises(ValueError, match="forbidden"):
        serde._decode_value({"__pickle__": "gASV"}, {})
    with pytest.raises(ValueError, match="forbidden"):
        serde._decode_reference({"kind": "pickle", "data": "gASV"})

    # 4. Non-importable arbitrary local object must raise ValueError, never pickle
    class _UnserializableLocal:
        pass

    with pytest.raises(ValueError, match="cannot serialize"):
        serde._encode_value(_UnserializableLocal(), set())


def _write_raw_safetensors(path, header_obj: dict, payload: bytes) -> None:
    header_bytes = json.dumps(header_obj).encode("utf-8")
    with open(path, "wb") as f:
        f.write(struct.pack("<Q", len(header_bytes)))
        f.write(header_bytes)
        f.write(payload)


def test_safetensors_non_monotonic_offsets_u16_and_overlap(tmp_path) -> None:
    a_vals = [1.0, 2.0, 3.0, 4.0]  # 16 bytes at [0, 16)
    b_vals = [10, 20, 30, 40]      # 8 bytes U16 at [16, 24)
    c_vals = [5.0, 6.0]            # 8 bytes F32 at [24, 32)
    payload = (
        struct.pack("<4f", *a_vals)
        + struct.pack("<4H", *b_vals)
        + struct.pack("<2f", *c_vals)
    )

    # Non-monotonic key ordering in header JSON: c ([24,32)), a ([0,16)), b ([16,24))
    header = {
        "__metadata__": {"format": "test"},
        "c": {"dtype": "F32", "shape": [2], "data_offsets": [24, 32]},
        "a": {"dtype": "F32", "shape": [4], "data_offsets": [0, 16]},
        "b": {"dtype": "U16", "shape": [4], "data_offsets": [16, 24]},
    }
    st_path = tmp_path / "non_monotonic.safetensors"
    _write_raw_safetensors(st_path, header, payload)

    for use_mmap in (False, True):
        with open(st_path, "rb") as f:
            loaded = read_safetensors_file(f, mmap=use_mmap)
        assert list(loaded.keys()) == ["c", "a", "b"]
        assert loaded["a"].tolist() == a_vals
        assert loaded["b"].dtype == tp.uint16
        assert loaded["b"].tolist() == b_vals
        assert loaded["c"].tolist() == c_vals

    # Overlapping spans must be rejected
    bad_header = {
        "first": {"dtype": "F32", "shape": [4], "data_offsets": [0, 16]},
        "overlap": {"dtype": "F32", "shape": [4], "data_offsets": [8, 24]},
    }
    bad_path = tmp_path / "overlap.safetensors"
    _write_raw_safetensors(bad_path, bad_header, payload)
    with open(bad_path, "rb") as f:
        with pytest.raises(ValueError, match="overlaps"):
            read_safetensors_file(f)


class _SimpleKVCache:
    def __init__(self) -> None:
        self._store: dict[int, tuple[tp.Tensor, tp.Tensor]] = {}

    def get_seq_length(self, layer_idx: int) -> int:
        if layer_idx not in self._store:
            return 0
        return int(self._store[layer_idx][0].shape[2])

    def update(self, k: tp.Tensor, v: tp.Tensor, layer_idx: int):
        if layer_idx not in self._store:
            self._store[layer_idx] = (k, v)
        else:
            prev_k, prev_v = self._store[layer_idx]
            self._store[layer_idx] = (
                tp.cat([prev_k, k], dim=2),
                tp.cat([prev_v, v], dim=2),
            )
        return self._store[layer_idx]


@pytest.mark.parametrize("device", ["cpu"] + (["cuda"] if tp.cuda.is_available() else []))
def test_mla_unequal_head_dims_dropout_and_weight_absorption(device: str) -> None:
    tp.manual_seed(99)
    # DeepSeek-style asymmetric head dims: qk_head_dim = 8 + 4 = 12 != v_head_dim = 8
    mla_std = MultiheadLatentAttention(
        embed_dim=32,
        num_heads=4,
        kv_lora_rank=12,
        qk_nope_head_dim=8,
        qk_rope_head_dim=4,
        v_head_dim=8,
        q_lora_rank=16,
        dropout=0.5,
        absorb_weights=False,
        device=device,
    )
    mla_abs = MultiheadLatentAttention(
        embed_dim=32,
        num_heads=4,
        kv_lora_rank=12,
        qk_nope_head_dim=8,
        qk_rope_head_dim=4,
        v_head_dim=8,
        q_lora_rank=16,
        dropout=0.0,
        absorb_weights=True,
        device=device,
    )
    mla_abs.load_state_dict(mla_std.state_dict())

    # 1. Training forward + backward on CPU & CUDA + dropout actually active
    x = tp.randn(2, 6, 32, device=device, requires_grad=True)
    mla_std.train()
    y1 = mla_std(x)
    y2 = mla_std(x)
    assert y1.device.type == device
    assert not tp.allclose(y1, y2), "MLA dropout must be active in training mode"
    y1.sum().backward()
    assert x.grad is not None and tp.isfinite(x.grad).all().item()

    # 2. Eval mode: weight absorption matches standard expansion on prefill + incremental decode
    mla_std.eval()
    mla_abs.eval()
    x_eval = tp.randn(2, 6, 32, device=device)
    with tp.no_grad():
        out_std = mla_std(x_eval)
        out_abs = mla_abs(x_eval)
    assert tp.allclose(out_std, out_abs, atol=1e-5, rtol=1e-5), (
        f"Absorbed prefill mismatch on {device}: {(out_std - out_abs).abs().max().item()}"
    )

    # Incremental cached decode: 4 prefix tokens + 2 decode tokens
    cache_std = _SimpleKVCache()
    cache_abs = _SimpleKVCache()
    with tp.no_grad():
        p_std = mla_std(x_eval[:, :4, :], past_key_values=cache_std)
        p_abs = mla_abs(x_eval[:, :4, :], past_key_values=cache_abs)
        d_std = mla_std(x_eval[:, 4:, :], past_key_values=cache_std)
        d_abs = mla_abs(x_eval[:, 4:, :], past_key_values=cache_abs)
    assert tp.allclose(p_std, p_abs, atol=1e-5, rtol=1e-5)
    assert tp.allclose(d_std, d_abs, atol=1e-5, rtol=1e-5)
    assert tp.allclose(tp.cat([p_abs, d_abs], dim=1), out_std, atol=1e-5, rtol=1e-5)
