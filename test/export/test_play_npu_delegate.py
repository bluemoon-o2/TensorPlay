"""End-to-end tests for the .play v2 C11 Hardware NPU Delegate ABI & Intel NPU."""

from __future__ import annotations

import ctypes
import io
import json
import shutil
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

import tensorplay as tp
from tensorplay.compiler.backends.stax.target_registry import (
    get_target_spec,
    list_target_specs,
)
from tensorplay.export.play import (
    PlayWriter,
    compile_play,
    inspect_play,
    is_play_file,
    load_play,
    probe_intel_npu,
    probe_play_delegate,
    verify_play_archive,
)
from tensorplay.export.play.constants import (
    DEFAULT_BLOB_ALIGNMENT,
    DEFAULT_PAGE_ALIGNMENT,
    FLAG_FAT_BINARY,
)


def _find_play_c_runtime_paths():
    pkg_dir = Path(tp.__file__).resolve().parent
    repo_root = pkg_dir.parent
    include_dir = None
    for candidate in (repo_root / "p10" / "include", pkg_dir / "include" / "p10"):
        if (candidate / "tensorplay" / "play" / "c_api.h").is_file():
            include_dir = candidate
            break
    libp10 = pkg_dir / "lib" / "libp10.so"
    if include_dir is None or not libp10.is_file():
        return None
    try:
        lib = ctypes.CDLL(str(libp10))
        if not hasattr(lib, "tp_play_register_delegate"):
            return None
    except OSError:
        return None
    return include_dir, libp10


def _has_openvino() -> bool:
    try:
        import openvino  # noqa: F401

        return True
    except ImportError:
        return False


_INTEL_NPU_PROBE = probe_intel_npu()
requires_intel_npu = pytest.mark.skipif(
    not (_INTEL_NPU_PROBE["available"] and _has_openvino()),
    reason="Intel NPU Level Zero hardware or OpenVINO AOT compiler unavailable",
)


class _EdgeMLP(tp.nn.Module):
    def __init__(self, in_dim: int = 32, hidden: int = 64, out_dim: int = 16) -> None:
        super().__init__()
        self.fc1 = tp.nn.Linear(in_dim, hidden)
        self.fc2 = tp.nn.Linear(hidden, out_dim)

    def forward(self, x: tp.Tensor) -> tp.Tensor:
        return self.fc2(tp.relu(self.fc1(x)))


class _EdgeVisionCNN(tp.nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.conv1 = tp.nn.Conv2d(3, 8, kernel_size=3, padding=1)
        self.conv2 = tp.nn.Conv2d(8, 16, kernel_size=3, stride=2, padding=1)
        self.pool = tp.nn.AdaptiveAvgPool2d((1, 1))
        self.head = tp.nn.Linear(16, 10)

    def forward(self, x: tp.Tensor) -> tp.Tensor:
        h = tp.relu(self.conv1(x))
        h = tp.relu(self.conv2(h))
        h = self.pool(h).reshape(x.shape[0], 16)
        return self.head(h)


class _MultiIOModule(tp.nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.fc_a = tp.nn.Linear(16, 12)
        self.fc_b = tp.nn.Linear(16, 12)

    def forward(self, a: tp.Tensor, b: tp.Tensor) -> tuple[tp.Tensor, tp.Tensor]:
        ha = tp.relu(self.fc_a(a))
        hb = tp.relu(self.fc_b(b))
        return ha + hb, ha - hb


def test_stax_target_registry_includes_intel_npu_family():
    names = set(list_target_specs())
    for tname, arch, tiles in (
        ("intel-npu-3720", "npu3720", 2),
        ("intel-npu-4000", "npu4000", 6),
        ("intel-npu-5000", "npu5000", 6),
    ):
        assert tname in names
        spec = get_target_spec(tname)
        assert spec.topology.vendor == "intel"
        assert spec.topology.backend_kind == "npu_delegate"
        assert spec.topology.arch == arch
        assert spec.topology.sm_count == tiles
        assert "libze_loader.so.1" in spec.driver_libs


def test_play_c11_generic_pluggable_delegate_abi(tmp_path):
    """Verify v1.3 C11 TP_PlayDelegateVTable ABI with an out-of-tree mock delegate."""
    paths = _find_play_c_runtime_paths()
    if paths is None:
        pytest.skip("libp10.so without tp_play_register_delegate")
    cxx = shutil.which("g++") or shutil.which("clang++")
    if cxx is None:
        pytest.skip("C++ compiler not available")

    include_dir, libp10 = paths

    # Pack a synthetic .play archive whose delegate blob holds a 2-float scale & bias.
    play_path = tmp_path / "mock_delegate.play"
    blob = np.array([2.5, -1.25], dtype=np.float32).tobytes()
    meta = {
        "format": "tensorplay-play-delegate-v1",
        "version": 1,
        "delegate": "mock_npu",
        "device_type": "npu",
        "arch": "mock_v1",
        "single_output": True,
        "slots": [
            {
                "index": 0,
                "name": "input_0",
                "role": "input",
                "role_code": 0,
                "shape": [2, 4],
                "stride": [4, 1],
                "dtype": "tensorplay.float32",
                "dtype_code": int(tp.float32),
                "itemsize": 4,
                "device": "npu",
                "offset": 0,
                "nbytes": 32,
            },
            {
                "index": 1,
                "name": "output_0",
                "role": "output",
                "role_code": 1,
                "shape": [2, 4],
                "stride": [4, 1],
                "dtype": "tensorplay.float32",
                "dtype_code": int(tp.float32),
                "itemsize": 4,
                "device": "npu",
                "offset": 0,
                "nbytes": 32,
            },
        ],
        "sizevars": [],
    }
    with PlayWriter(play_path) as writer:
        b_sha = writer.add_blob(
            blob,
            media_type="application/x-tensorplay-delegate-bin",
            alignment=DEFAULT_PAGE_ALIGNMENT,
        )
        m_sha = writer.add_blob(
            json.dumps(meta).encode("utf-8"),
            media_type="application/json",
            alignment=DEFAULT_BLOB_ALIGNMENT,
        )
        writer.finalize(
            {
                "producer": "test",
                "models": {
                    "model": {
                        "targets": [
                            {
                                "id": "npu:mock_npu:mock_v1",
                                "device_type": "npu",
                                "delegate": "mock_npu",
                                "arch": "mock_v1",
                                "abi": "any",
                                "format": "tensorplay-play-delegate-v1",
                                "delegate_blob": b_sha,
                                "metadata_blob": m_sha,
                                "priority": 80,
                            }
                        ]
                    }
                },
            }
        )

    assert verify_play_archive(play_path)["ok"] is True

    cpp_src = tmp_path / "test_mock_delegate.cpp"
    cpp_src.write_text(
        r'''
#include "tensorplay/play/c_api.h"
#include <cmath>
#include <cstdio>
#include <cstring>

struct MockInst {
    float scale;
    float bias;
    int64_t nbytes;
};

static int mock_probe(int32_t dev_idx, char* out_arch, size_t cap) {
    if (dev_idx != 0) return 0;
    if (out_arch && cap > 0) std::snprintf(out_arch, cap, "mock_v1");
    return 1;
}

static TP_PlayStatus mock_create(const TP_PlayDelegateSpec* spec,
                                 void** out_inst,
                                 char* err,
                                 size_t err_cap) {
    if (!spec || spec->blob_size != 8 || spec->num_inputs != 1 || spec->num_outputs != 1) {
        std::snprintf(err, err_cap, "unexpected mock blob/io");
        return TP_PLAY_ERR_FORMAT;
    }
    auto* m = new MockInst();
    std::memcpy(&m->scale, spec->blob_data, 4);
    std::memcpy(&m->bias, static_cast<const char*>(spec->blob_data) + 4, 4);
    m->nbytes = spec->inputs[0].nbytes;
    *out_inst = m;
    return TP_PLAY_OK;
}

static TP_PlayStatus mock_run(void* inst_v,
                              const void* const* inputs,
                              int32_t num_inputs,
                              void* const* outputs,
                              int32_t num_outputs,
                              void* /*stream*/,
                              char* /*err*/,
                              size_t /*err_cap*/) {
    auto* m = static_cast<MockInst*>(inst_v);
    if (num_inputs != 1 || num_outputs != 1) return TP_PLAY_ERR_INVALID_ARG;
    const auto* x = static_cast<const float*>(inputs[0]);
    auto* y = static_cast<float*>(outputs[0]);
    const size_t n = static_cast<size_t>(m->nbytes) / sizeof(float);
    for (size_t i = 0; i < n; ++i) {
        y[i] = x[i] * m->scale + m->bias;
    }
    return TP_PLAY_OK;
}

static void mock_destroy(void* inst_v) {
    delete static_cast<MockInst*>(inst_v);
}

int main(int argc, char** argv) {
    if (argc < 2) return 2;
    uint32_t maj = 0, min = 0;
    if (tp_play_abi_version(&maj, &min) != TP_PLAY_OK || maj != 1u || min < 3u) {
        std::fprintf(stderr, "abi version mismatch: %u.%u\n", maj, min);
        return 3;
    }

    TP_PlayDelegateVTable vt{};
    vt.struct_size = sizeof(vt);
    vt.name = "mock_npu";
    vt.probe = &mock_probe;
    vt.create = &mock_create;
    vt.run = &mock_run;
    vt.destroy = &mock_destroy;
    if (tp_play_register_delegate(&vt) != TP_PLAY_OK) {
        std::fprintf(stderr, "register_delegate failed: %s\n", tp_play_last_error());
        return 4;
    }

    int32_t avail = 0;
    char arch[64] = {};
    if (tp_play_probe_delegate("mock_npu", 0, &avail, arch, sizeof(arch)) != TP_PLAY_OK ||
        avail != 1 || std::strcmp(arch, "mock_v1") != 0) {
        std::fprintf(stderr, "probe_delegate failed: avail=%d arch=%s\n", avail, arch);
        return 5;
    }

    TP_PlayOpenOptions opts{};
    opts.struct_size = sizeof(opts);
    opts.device_preference = TP_PLAY_DEVICE_NPU;
    opts.device_index = 0;
    opts.verify_crc32 = 1;

    TP_PlayHandle h = nullptr;
    if (tp_play_open(argv[1], &opts, &h) != TP_PLAY_OK) {
        std::fprintf(stderr, "tp_play_open failed: %s\n", tp_play_last_error());
        return 6;
    }
    TP_PlayInfo info{};
    tp_play_get_info(h, &info);
    if (info.device_type != 2 || info.zero_copy_mmap != 1 || info.num_inputs != 1 || info.num_outputs != 1) {
        std::fprintf(stderr, "unexpected info: dev=%d mmap=%d\n", info.device_type, info.zero_copy_mmap);
        tp_play_close(h);
        return 7;
    }

    float x[8] = {1, 2, 3, 4, -1, -2, 0, 5};
    float y[8] = {};
    const void* ins[1] = {x};
    void* outs[1] = {y};
    if (tp_play_run(h, ins, outs, nullptr, nullptr) != TP_PLAY_OK) {
        std::fprintf(stderr, "tp_play_run failed: %s\n", tp_play_last_error());
        tp_play_close(h);
        return 8;
    }
    for (int i = 0; i < 8; ++i) {
        float exp = x[i] * 2.5f - 1.25f;
        if (std::fabs(y[i] - exp) > 1e-6f) {
            std::fprintf(stderr, "mismatch at %d: got=%f exp=%f\n", i, y[i], exp);
            tp_play_close(h);
            return 9;
        }
    }
    tp_play_close(h);
    return 0;
}
''',
        encoding="utf-8",
    )
    exe = tmp_path / "test_mock_delegate"
    comp = subprocess.run(
        [
            cxx,
            "-std=c++17",
            "-O2",
            str(cpp_src),
            f"-I{include_dir}",
            str(libp10),
            f"-Wl,-rpath,{libp10.parent}",
            "-ldl",
            "-o",
            str(exe),
        ],
        capture_output=True,
        text=True,
        timeout=60,
    )
    assert comp.returncode == 0, comp.stderr + comp.stdout
    run = subprocess.run([str(exe), str(play_path)], capture_output=True, text=True, timeout=30)
    assert run.returncode == 0, run.stderr + run.stdout


@requires_intel_npu
def test_play_intel_npu_fat_binary_mlp_and_cpu_fallback(tmp_path):
    tp.manual_seed(42)
    model = _EdgeMLP(32, 64, 16).eval()
    x = tp.randn(8, 32)
    with tp.no_grad():
        ref = model(x)

    play_path = tmp_path / "edge_mlp_fat.play"
    compile_play(
        model,
        [x],
        str(play_path),
        targets=("intel_npu", "cpu"),
        include_ir=True,
        extra_files={"target_class": "ai-pc-npu"},
    )
    assert is_play_file(play_path)
    ver = verify_play_archive(play_path)
    assert ver["ok"] is True

    manifest = inspect_play(play_path, verify=True)
    assert manifest.flags & FLAG_FAT_BINARY
    dev_types = {t["device_type"] for t in manifest.targets("model")}
    assert dev_types == {"npu", "cpu"}

    # 1. Explicit Intel NPU execution via C11 Level Zero delegate
    r_npu = load_play(str(play_path), device="npu", verify=True)
    meta = r_npu.get_metadata()
    assert meta["execution_mode"] == "delegate"
    assert meta["device_type"] == "npu"
    assert meta["delegate"] == "intel_npu"
    assert meta["zero_copy_mmap"] == "true"
    assert r_npu.extra_files["target_class"] == "ai-pc-npu"
    out_npu = r_npu(x)
    assert out_npu.shape == ref.shape
    assert tp.allclose(out_npu, ref, atol=1e-2, rtol=1e-2)
    r_npu.close()

    # 2. Auto dispatch on (intel_npu, cpu) fat binary selects Intel NPU automatically
    r_auto = load_play(str(play_path), device="auto", verify=True)
    assert r_auto.execution_mode == "delegate"
    assert r_auto.target_id.startswith("npu:intel_npu:")
    assert tp.allclose(r_auto(x), ref, atol=1e-2, rtol=1e-2)
    r_auto.close()

    # 3. Exact same .play archive executes natively on CPU zero-copy mmap
    r_cpu = load_play(str(play_path), device="cpu", verify=True)
    assert r_cpu.execution_mode == "native"
    assert r_cpu.get_metadata()["zero_copy_mmap"] == "true"
    assert tp.allclose(r_cpu(x), ref, atol=1e-4, rtol=1e-4)
    r_cpu.close()


@requires_intel_npu
def test_play_intel_npu_vision_cnn_and_multi_io_and_memory_buffer(tmp_path):
    tp.manual_seed(7)
    cnn = _EdgeVisionCNN().eval()
    img = tp.randn(2, 3, 32, 32)
    with tp.no_grad():
        ref_cnn = cnn(img)

    cnn_path = tmp_path / "vision_cnn_npu.play"
    compile_play(cnn, [img], str(cnn_path), targets=("intel_npu",), include_ir=False)
    r_cnn = load_play(str(cnn_path), device="intel_npu", verify=True)
    out_cnn = r_cnn(img)
    assert out_cnn.shape == ref_cnn.shape
    assert tp.allclose(out_cnn, ref_cnn, atol=2e-2, rtol=2e-2)
    r_cnn.close()

    # Multi-input / multi-output via in-memory BytesIO buffer (tp_play_open_from_memory)
    mio = _MultiIOModule().eval()
    a = tp.randn(4, 16)
    b = tp.randn(4, 16)
    with tp.no_grad():
        ref_sum, ref_diff = mio(a, b)

    buf = io.BytesIO()
    compile_play(mio, [a, b], buf, targets=("npu",), include_ir=False)
    buf.seek(0)
    r_mio = load_play(buf, device="npu")
    got_sum, got_diff = r_mio(a, b)
    assert tp.allclose(got_sum, ref_sum, atol=1e-2, rtol=1e-2)
    assert tp.allclose(got_diff, ref_diff, atol=1e-2, rtol=1e-2)
    r_mio.close()


@requires_intel_npu
def test_play_c11_zero_python_zero_openvino_real_intel_npu(tmp_path):
    """Pure C++ binary linking ONLY libp10.so runs real Intel NPU via Level Zero."""
    paths = _find_play_c_runtime_paths()
    if paths is None:
        pytest.skip("libp10.so without tp_play_* C11 runtime symbols")
    cxx = shutil.which("g++") or shutil.which("clang++")
    if cxx is None:
        pytest.skip("C++ compiler not available")
    include_dir, libp10 = paths

    tp.manual_seed(123)
    model = _EdgeMLP(64, 128, 32).eval()
    x = tp.randn(8, 64)
    with tp.no_grad():
        ref = model(x)

    play_path = tmp_path / "c11_intel_npu.play"
    compile_play(model, [x], str(play_path), targets=("intel_npu", "cpu"), include_ir=False)

    in_bin = tmp_path / "in.bin"
    out_bin = tmp_path / "out_npu.bin"
    in_bin.write_bytes(x.contiguous().numpy().tobytes())

    cpp_src = tmp_path / "play_npu_zero_python.cpp"
    cpp_src.write_text(
        r'''
#include "tensorplay/play/c_api.h"
#include <chrono>
#include <cstdio>
#include <fstream>
#include <vector>

int main(int argc, char** argv) {
    if (argc < 4) return 2;
    int32_t avail = 0;
    char arch[64] = {};
    if (tp_play_probe_delegate("intel_npu", 0, &avail, arch, sizeof(arch)) != TP_PLAY_OK || !avail) {
        std::fprintf(stderr, "intel_npu not available\n");
        return 3;
    }

    TP_PlayOpenOptions opts{};
    opts.struct_size = sizeof(opts);
    opts.device_preference = TP_PLAY_DEVICE_NPU;
    opts.device_index = 0;
    opts.verify_crc32 = 1;

    TP_PlayHandle h = nullptr;
    if (tp_play_open(argv[1], &opts, &h) != TP_PLAY_OK) {
        std::fprintf(stderr, "tp_play_open failed: %s\n", tp_play_last_error());
        return 4;
    }
    TP_PlayInfo info{};
    tp_play_get_info(h, &info);
    if (info.device_type != 2 || info.zero_copy_mmap != 1) {
        std::fprintf(stderr, "expected NPU zero-copy mmap, got dev=%d mmap=%d\n",
                     info.device_type, info.zero_copy_mmap);
        tp_play_close(h);
        return 5;
    }

    TP_PlaySlotInfo in_slot{}, out_slot{};
    tp_play_get_input_slot(h, 0, &in_slot);
    tp_play_get_output_slot(h, 0, &out_slot);

    std::vector<char> in_buf(static_cast<size_t>(in_slot.nbytes));
    std::ifstream fin(argv[2], std::ios::binary);
    fin.read(in_buf.data(), static_cast<std::streamsize>(in_buf.size()));

    std::vector<char> out_buf(static_cast<size_t>(out_slot.nbytes), 0);
    const void* ins[1] = {in_buf.data()};
    void* outs[1] = {out_buf.data()};

    // Warmup + timed runs
    if (tp_play_run(h, ins, outs, nullptr, nullptr) != TP_PLAY_OK) {
        std::fprintf(stderr, "tp_play_run failed: %s\n", tp_play_last_error());
        tp_play_close(h);
        return 6;
    }
    auto t0 = std::chrono::steady_clock::now();
    constexpr int kIters = 50;
    for (int i = 0; i < kIters; ++i) {
        if (tp_play_run(h, ins, outs, nullptr, nullptr) != TP_PLAY_OK) {
            std::fprintf(stderr, "tp_play_run iter failed: %s\n", tp_play_last_error());
            tp_play_close(h);
            return 7;
        }
    }
    auto t1 = std::chrono::steady_clock::now();
    double avg_us = std::chrono::duration<double, std::micro>(t1 - t0).count() / kIters;
    std::printf("C11 ZERO-PYTHON INTEL NPU (%s, target=%s): avg=%.1f us\n",
                arch, info.target_id, avg_us);

    std::ofstream fout(argv[3], std::ios::binary | std::ios::trunc);
    fout.write(out_buf.data(), static_cast<std::streamsize>(out_buf.size()));
    tp_play_close(h);
    return 0;
}
''',
        encoding="utf-8",
    )

    exe = tmp_path / "play_npu_zero_python"
    comp = subprocess.run(
        [
            cxx,
            "-std=c++17",
            "-O2",
            str(cpp_src),
            f"-I{include_dir}",
            str(libp10),
            f"-Wl,-rpath,{libp10.parent}",
            "-ldl",
            "-o",
            str(exe),
        ],
        capture_output=True,
        text=True,
        timeout=60,
    )
    assert comp.returncode == 0, comp.stderr + comp.stdout
    run = subprocess.run(
        [str(exe), str(play_path), str(in_bin), str(out_bin)],
        capture_output=True,
        text=True,
        timeout=60,
    )
    assert run.returncode == 0, run.stderr + run.stdout
    assert "C11 ZERO-PYTHON INTEL NPU" in run.stdout

    got = tp.tensor(
        np.frombuffer(out_bin.read_bytes(), dtype=np.float32).reshape(ref.shape).copy()
    )
    assert tp.allclose(got, ref, atol=1e-2, rtol=1e-2)
