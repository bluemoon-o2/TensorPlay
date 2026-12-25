"""End-to-end tests for the TensorPlay Executable Model Format (.play)."""

from __future__ import annotations

import io
import json
import os
import subprocess
import sys

import pytest

import tensorplay as tp
import tensorplay.compiler as tp_compiler
import tensorplay.export as tp_export
from tensorplay.export.play import (
    PLAY_HEADER_SIZE,
    PLAY_MAGIC,
    PlayFormatError,
    PlayReader,
    PlayWriter,
    compile_play,
    inspect_play,
    is_play_file,
    load_play,
    save_play,
)
from tensorplay.export.play.constants import (
    FLAG_FAT_BINARY,
    FLAG_HAS_EXTERNAL_SHARDS,
    FLAG_SHA256_INDEXED,
    FLAG_ZERO_PICKLE,
)

requires_cuda = pytest.mark.skipif(
    not tp.cuda.is_available(), reason="CUDA runtime is not available"
)


class _PlayMLP(tp.nn.Module):
    def __init__(self, in_dim: int = 32, hidden: int = 64, out_dim: int = 16) -> None:
        super().__init__()
        self.fc1 = tp.nn.Linear(in_dim, hidden)
        self.ln = tp.nn.LayerNorm(hidden)
        self.fc2 = tp.nn.Linear(hidden, out_dim)

    def forward(self, x: tp.Tensor) -> tp.Tensor:
        return self.fc2(tp.nn.functional.relu(self.ln(self.fc1(x))))


def test_play_container_alignment_dedup_and_integrity(tmp_path):
    path = tmp_path / "container.play"
    payload_a = b"A" * 5000
    payload_b = b"B" * 123

    with PlayWriter(path) as w:
        d1 = w.add_blob(payload_a, media_type="tensor/raw", alignment=4096)
        d2 = w.add_blob(payload_a, media_type="tensor/raw", alignment=4096)
        d3 = w.add_blob(payload_b, media_type="application/json", alignment=64)
        assert d1 == d2
        assert w.dedup_saved_bytes == len(payload_a)
        hdr = w.finalize({"models": {}, "external_shards": {}, "extra": {}})

    assert is_play_file(path)
    assert hdr.magic == PLAY_MAGIC
    assert hdr.header_size == PLAY_HEADER_SIZE
    assert hdr.flags & FLAG_SHA256_INDEXED
    assert hdr.flags & FLAG_ZERO_PICKLE
    assert hdr.manifest_offset % 4096 == 0

    with PlayReader(path) as r:
        assert r.blob_info(d1)["offset"] % 4096 == 0
        assert r.blob_info(d3)["offset"] % 64 == 0
        assert bytes(r.blob_view(d1, verify=True)) == payload_a
        assert bytes(r.blob_view(d3, verify=True)) == payload_b
        assert r.verify_all_blobs() == 2

    # Tamper 1 byte inside payload_a -> SHA-256 check catches it
    tampered = tmp_path / "tampered.play"
    raw = bytearray(path.read_bytes())
    raw[4096] ^= 0xFF
    tampered.write_bytes(bytes(raw))
    with pytest.raises(PlayFormatError, match="SHA-256 mismatch"):
        inspect_play(tampered, verify=True)

    # Truncate file -> header size guard catches it
    truncated = tmp_path / "truncated.play"
    truncated.write_bytes(path.read_bytes()[:-10])
    with pytest.raises(PlayFormatError, match="size mismatch"):
        inspect_play(truncated)


def test_play_cpu_zero_copy_mmap_and_export_save_load(tmp_path):
    model = _PlayMLP(16, 32, 8).eval()
    x = tp.randn(4, 16)
    ep = tp_export.export(model, x)

    # Dual-track tp.export.save / load auto-dispatches .play (zero-pickle)
    ir_path = tmp_path / "ir_only.play"
    tp_export.save(ep, str(ir_path), extra_files={"tag": "v1"})
    assert is_play_file(ir_path)
    info = inspect_play(ir_path, verify=True)
    assert info.verified is True
    assert info.has_ir("model") is True
    assert info.flags & FLAG_ZERO_PICKLE

    extra: dict = {}
    ep_loaded = tp_export.load(str(ir_path), extra_files=extra)
    assert extra["tag"] == "v1"
    with tp.no_grad():
        assert tp.allclose(ep_loaded(x), model(x), atol=1e-5)

    # Native CPU .play compilation -> zero-copy mmap directly into model.so
    native_path = tmp_path / "cpu_native.play"
    compile_play(model, [x], str(native_path), targets=("cpu",), include_ir=True)
    runner = load_play(str(native_path), device="cpu", verify=True)
    meta = runner.get_metadata()
    assert meta["execution_mode"] == "native"
    assert meta["zero_copy_mmap"] == "true"
    assert not os.path.exists(os.path.join(runner._workdir, "weights.bin"))

    with tp.no_grad():
        assert tp.allclose(runner(x), model(x), atol=1e-5)

    # Hot-swap weights
    scaled = {k: v * 0.5 for k, v in model.state_dict().items()}
    runner.load_constants(scaled, check_full_update=True)
    m2 = _PlayMLP(16, 32, 8).eval()
    m2.load_state_dict(scaled)
    with tp.no_grad():
        assert tp.allclose(runner(x), m2(x), atol=1e-5)
    runner.close()


@requires_cuda
def test_play_universal_fat_binary_cuda_cpu_and_ir_fallback(tmp_path):
    model = _PlayMLP(32, 64, 16).cuda().eval()
    x_cuda = tp.randn(6, 32, device="cuda")
    x_cpu = x_cuda.cpu()

    fat_path = tmp_path / "universal_mlp.play"
    compile_play(
        model,
        [x_cuda],
        str(fat_path),
        targets=("cuda", "cpu"),
        include_ir=True,
        extra_files={"release": "nextgen-v1"},
    )
    assert is_play_file(fat_path)

    manifest = inspect_play(fat_path, verify=True)
    assert manifest.verified is True
    assert manifest.flags & FLAG_FAT_BINARY
    assert manifest.dedup_saved_bytes > 0  # shared weights.bin deduplicated across targets!
    target_devs = {t["device_type"] for t in manifest.targets("model")}
    assert target_devs == {"cuda", "cpu"}

    with tp.no_grad():
        ref_cuda = model(x_cuda)
        ref_cpu = ref_cuda.cpu()

    # 1. Auto-dispatch selects native CUDA target on GPU host
    r_auto = load_play(str(fat_path), device="auto", verify=True)
    assert r_auto.execution_mode == "native"
    assert r_auto.target_id.startswith("cuda:sm")
    assert r_auto.device.type == "cuda"
    assert r_auto.extra_files["release"] == "nextgen-v1"
    with tp.no_grad():
        assert tp.allclose(r_auto(x_cuda), ref_cuda, atol=1e-4, rtol=1e-4)
    r_auto.close()

    # 2. Same .play file executes natively on CPU with zero-copy mmap
    r_cpu = load_play(str(fat_path), device="cpu", verify=True)
    assert r_cpu.execution_mode == "native"
    assert r_cpu.target_id.startswith("cpu:")
    assert r_cpu.get_metadata()["zero_copy_mmap"] == "true"
    with tp.no_grad():
        assert tp.allclose(r_cpu(x_cpu), ref_cpu, atol=1e-4, rtol=1e-4)
    r_cpu.close()

    # 3. Same .play file falls back cleanly to portable Graph IR
    r_ir = load_play(str(fat_path), device="ir", verify=True)
    assert r_ir.execution_mode == "ir_fallback"
    assert r_ir.target_id == "ir:portable"
    with tp.no_grad():
        assert tp.allclose(r_ir(x_cuda), ref_cuda, atol=1e-4, rtol=1e-4)
    r_ir.close()


@requires_cuda
def test_play_external_mega_weight_shard_and_fresh_process(tmp_path):
    model = _PlayMLP(32, 64, 16).cuda().eval()
    x = tp.randn(4, 32, device="cuda")

    play_path = tmp_path / "sharded_mlp.play"
    compile_play(
        model,
        [x],
        str(play_path),
        targets=("cuda",),
        include_ir=True,
        external_weights=True,
    )
    mega_path = tmp_path / "sharded_mlp.weights.mega"
    assert mega_path.is_file()

    manifest = inspect_play(play_path, verify=True)
    assert manifest.flags & FLAG_HAS_EXTERNAL_SHARDS
    assert "weights_0" in manifest.external_shards
    assert manifest.targets("model")[0]["weights_blob"] is None

    # Execute via aoti_load_package (auto-detects .play) in a fresh Python process
    with tp.no_grad():
        ref = model(x).cpu().tolist()
    x_list = x.cpu().tolist()

    script = (
        "import json, tensorplay as tp; "
        f"runner = tp.compiler.aoti_load_package({str(play_path)!r}); "
        f"x = tp.tensor({x_list!r}, dtype=tp.float32, device='cuda'); "
        "out = runner(x); "
        "tp.cuda.synchronize(); "
        "assert out.device.type == 'cuda'; "
        "print(json.dumps(out.cpu().tolist()))"
    )
    res = subprocess.run(
        [sys.executable, "-c", script],
        capture_output=True,
        text=True,
        timeout=60,
    )
    assert res.returncode == 0, res.stderr + res.stdout
    got = tp.tensor(json.loads(res.stdout.strip()))
    assert tp.allclose(got, tp.tensor(ref), atol=1e-4, rtol=1e-4)
