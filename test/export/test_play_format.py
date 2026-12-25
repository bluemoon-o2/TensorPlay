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

    # Execute via tp.compiler.load_play in a fresh Python process
    with tp.no_grad():
        ref = model(x).cpu().tolist()
    x_list = x.cpu().tolist()

    script = (
        "import json, tensorplay as tp; "
        f"runner = tp.compiler.load_play({str(play_path)!r}); "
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


def _find_play_c_runtime_paths():
    """Locate tensorplay/play/c_api.h and libp10.so for standalone C11 tests."""
    import ctypes
    from pathlib import Path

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
        if not hasattr(lib, "tp_play_open"):
            return None
    except OSError:
        return None
    return include_dir, libp10


def test_play_c11_zero_python_runtime_cpu_and_cuda(tmp_path):
    """Compile and run a pure C++ binary linking ONLY libp10.so (zero Python)."""
    import shutil

    paths = _find_play_c_runtime_paths()
    if paths is None:
        pytest.skip("libp10.so without tp_play_* C11 runtime symbols")
    cxx = shutil.which("g++") or shutil.which("clang++")
    if cxx is None:
        pytest.skip("C++ compiler not available")

    include_dir, libp10 = paths
    has_cuda = tp.cuda.is_available()

    model = _PlayMLP(16, 32, 8).eval()
    x_cpu = tp.randn(4, 16)
    with tp.no_grad():
        ref_cpu = model(x_cpu)

    play_path = tmp_path / "c11_universal.play"
    if has_cuda:
        model_cuda = _PlayMLP(16, 32, 8).cuda().eval()
        model_cuda.load_state_dict(model.state_dict())
        x_cuda = x_cpu.cuda()
        compile_play(
            model_cuda,
            [x_cuda],
            str(play_path),
            targets=("cuda", "cpu"),
            include_ir=False,
        )
    else:
        compile_play(
            model,
            [x_cpu],
            str(play_path),
            targets=("cpu",),
            include_ir=False,
        )

    # Write input & expected output float32 raw binary files for the pure C++ binary
    in_bin = tmp_path / "input.bin"
    out_cpu_bin = tmp_path / "out_cpu.bin"
    out_cuda_bin = tmp_path / "out_cuda.bin"
    in_bin.write_bytes(x_cpu.contiguous().numpy().tobytes())

    cpp_src = tmp_path / "play_runner_zero_python.cpp"
    cpp_src.write_text(
        r'''
#include "tensorplay/play/c_api.h"
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <dlfcn.h>
#include <fstream>
#include <vector>

static bool read_file(const char* path, std::vector<float>& buf) {
    std::ifstream in(path, std::ios::binary | std::ios::ate);
    if (!in) return false;
    auto sz = in.tellg();
    in.seekg(0);
    buf.resize(static_cast<size_t>(sz) / sizeof(float));
    return static_cast<bool>(in.read(reinterpret_cast<char*>(buf.data()), sz));
}

static bool write_file(const char* path, const std::vector<float>& buf) {
    std::ofstream out(path, std::ios::binary | std::ios::trunc);
    if (!out) return false;
    out.write(reinterpret_cast<const char*>(buf.data()),
              static_cast<std::streamsize>(buf.size() * sizeof(float)));
    return out.good();
}

int main(int argc, char** argv) {
    if (argc < 5) {
        std::fprintf(stderr, "usage: runner <play> <in.bin> <out.bin> <cpu|cuda>\n");
        return 2;
    }
    const char* play_path = argv[1];
    const char* in_path = argv[2];
    const char* out_path = argv[3];
    const bool want_cuda = std::strcmp(argv[4], "cuda") == 0;

    uint32_t major = 0, minor = 0;
    if (tp_play_abi_version(&major, &minor) != TP_PLAY_OK || major != 1) {
        std::fprintf(stderr, "abi_version failed: %s\n", tp_play_last_error());
        return 3;
    }

    TP_PlayOpenOptions opts{};
    opts.struct_size = sizeof(opts);
    opts.model_name = nullptr;
    opts.device_preference = want_cuda ? TP_PLAY_DEVICE_CUDA : TP_PLAY_DEVICE_CPU;
    opts.device_index = 0;
    opts.verify_crc32 = 1;

    TP_PlayHandle handle = nullptr;
    if (tp_play_open(play_path, &opts, &handle) != TP_PLAY_OK) {
        std::fprintf(stderr, "tp_play_open failed: %s\n", tp_play_last_error());
        return 4;
    }

    TP_PlayInfo info{};
    if (tp_play_get_info(handle, &info) != TP_PLAY_OK) {
        std::fprintf(stderr, "tp_play_get_info failed: %s\n", tp_play_last_error());
        tp_play_close(handle);
        return 5;
    }
    if (info.num_inputs != 1 || info.num_outputs != 1) {
        std::fprintf(stderr, "unexpected io counts: %d/%d\n", info.num_inputs, info.num_outputs);
        tp_play_close(handle);
        return 6;
    }
    if (!want_cuda && info.zero_copy_mmap != 1) {
        std::fprintf(stderr, "expected zero_copy_mmap=1 on CPU, got %d\n", info.zero_copy_mmap);
        tp_play_close(handle);
        return 7;
    }

    TP_PlaySlotInfo in_slot{}, out_slot{};
    if (tp_play_get_input_slot(handle, 0, &in_slot) != TP_PLAY_OK ||
        tp_play_get_output_slot(handle, 0, &out_slot) != TP_PLAY_OK) {
        std::fprintf(stderr, "slot query failed: %s\n", tp_play_last_error());
        tp_play_close(handle);
        return 8;
    }

    std::vector<float> x_host;
    if (!read_file(in_path, x_host) ||
        static_cast<int64_t>(x_host.size() * sizeof(float)) != in_slot.nbytes) {
        std::fprintf(stderr, "input read/size mismatch\n");
        tp_play_close(handle);
        return 9;
    }
    std::vector<float> y_host(static_cast<size_t>(out_slot.nbytes) / sizeof(float), 0.0f);

    if (!want_cuda) {
        const void* ins[1] = { x_host.data() };
        void* outs[1] = { y_host.data() };
        if (tp_play_run(handle, ins, outs, nullptr, nullptr) != TP_PLAY_OK) {
            std::fprintf(stderr, "tp_play_run CPU failed: %s\n", tp_play_last_error());
            tp_play_close(handle);
            return 10;
        }
    } else {
        using CudaMallocFn = int (*)(void**, size_t);
        using CudaFreeFn = int (*)(void*);
        using CudaMemcpyFn = int (*)(void*, const void*, size_t, int);
        using CudaSyncFn = int (*)();
        auto pMalloc = reinterpret_cast<CudaMallocFn>(dlsym(RTLD_DEFAULT, "cudaMalloc"));
        auto pFree = reinterpret_cast<CudaFreeFn>(dlsym(RTLD_DEFAULT, "cudaFree"));
        auto pMemcpy = reinterpret_cast<CudaMemcpyFn>(dlsym(RTLD_DEFAULT, "cudaMemcpy"));
        auto pSync = reinterpret_cast<CudaSyncFn>(dlsym(RTLD_DEFAULT, "cudaDeviceSynchronize"));
        if (!pMalloc || !pFree || !pMemcpy || !pSync) {
            std::fprintf(stderr, "CUDA runtime symbols missing\n");
            tp_play_close(handle);
            return 11;
        }
        void* d_in = nullptr;
        void* d_out = nullptr;
        if (pMalloc(&d_in, static_cast<size_t>(in_slot.nbytes)) != 0 ||
            pMalloc(&d_out, static_cast<size_t>(out_slot.nbytes)) != 0) {
            std::fprintf(stderr, "cudaMalloc failed\n");
            tp_play_close(handle);
            return 12;
        }
        pMemcpy(d_in, x_host.data(), static_cast<size_t>(in_slot.nbytes), 1);
        const void* ins[1] = { d_in };
        void* outs[1] = { d_out };
        if (tp_play_run(handle, ins, outs, nullptr, nullptr) != TP_PLAY_OK) {
            std::fprintf(stderr, "tp_play_run CUDA failed: %s\n", tp_play_last_error());
            pFree(d_in);
            pFree(d_out);
            tp_play_close(handle);
            return 13;
        }
        pSync();
        pMemcpy(y_host.data(), d_out, static_cast<size_t>(out_slot.nbytes), 2);
        pFree(d_in);
        pFree(d_out);
    }

    tp_play_close(handle);
    if (!write_file(out_path, y_host)) {
        std::fprintf(stderr, "failed to write output\n");
        return 14;
    }
    return 0;
}
''',
        encoding="utf-8",
    )

    exe = tmp_path / "play_runner_zero_python"
    compile_cmd = [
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
    ]
    comp = subprocess.run(compile_cmd, capture_output=True, text=True, timeout=60)
    assert comp.returncode == 0, comp.stderr + comp.stdout

    # Run pure C++ binary on CPU (zero-copy mmap, zero Python!)
    run_cpu = subprocess.run(
        [str(exe), str(play_path), str(in_bin), str(out_cpu_bin), "cpu"],
        capture_output=True,
        text=True,
        timeout=60,
    )
    assert run_cpu.returncode == 0, run_cpu.stderr + run_cpu.stdout
    import numpy as np

    got_cpu = tp.tensor(
        np.frombuffer(out_cpu_bin.read_bytes(), dtype=np.float32).reshape(ref_cpu.shape).copy()
    )
    assert tp.allclose(got_cpu, ref_cpu, atol=1e-4, rtol=1e-4)

    # Run the exact same pure C++ binary on CUDA (RTX GPU, embedded Triton cubins!)
    if has_cuda:
        run_cuda = subprocess.run(
            [str(exe), str(play_path), str(in_bin), str(out_cuda_bin), "cuda"],
            capture_output=True,
            text=True,
            timeout=60,
        )
        assert run_cuda.returncode == 0, run_cuda.stderr + run_cuda.stdout
        got_cuda = tp.tensor(
            np.frombuffer(out_cuda_bin.read_bytes(), dtype=np.float32).reshape(ref_cpu.shape).copy()
        )
        assert tp.allclose(got_cuda, ref_cpu, atol=1e-4, rtol=1e-4)


def test_play_cpu_bytes_buffer_roundtrip_and_weight_swap():
    import io

    fn = lambda a: tp.relu(a * 2.0 + 1.0)
    x = tp.randn(8, 16)
    buf = io.BytesIO()
    compile_play(fn, [x], buf, include_ir=False, extra_files={"note.txt": "mem"})
    buf.seek(0)
    assert is_play_file(buf)
    runner = load_play(buf)
    assert runner.extra_files["note.txt"] == "mem"
    assert tp.allclose(runner(x), fn(x), atol=1e-5)
    runner.close()

    # CPU weight hot-swap
    model = _PlayMLP(16, 32, 8).eval()
    xm = tp.randn(4, 16)
    buf2 = io.BytesIO()
    compile_play(model, [xm], buf2, targets=("cpu",), include_ir=True)
    buf2.seek(0)
    r2 = load_play(buf2, device="cpu")
    new_state = {k: v * 0.5 for k, v in model.state_dict().items()}
    r2.load_constants(new_state, check_full_update=True, user_managed=False)
    model2 = _PlayMLP(16, 32, 8).eval()
    model2.load_state_dict(new_state)
    with tp.no_grad():
        assert tp.allclose(r2(xm), model2(xm), atol=1e-5, rtol=1e-5)
    r2.close()


@requires_cuda
def test_play_cuda_stream_weight_swap_and_triton_cubin(tmp_path):
    model = _PlayMLP(64, 128, 32).cuda().eval()
    x = tp.randn(8, 64, device="cuda")
    ep = tp_export.export(model, x)

    play_path = tmp_path / "cuda_mlp.play"
    compile_play(ep, dest=str(play_path), model_name="cuda_mlp", include_ir=True)
    assert is_play_file(play_path)

    runner = load_play(play_path, model_name="cuda_mlp", device="cuda:0")
    meta = runner.get_metadata()
    assert meta["execution_mode"] == "native"
    assert meta["device_type"] == "cuda"
    assert int(meta["num_triton_kernels"]) >= 1
    assert set(runner.get_constant_fqns()) >= {"fc1.weight", "fc2.bias", "ln.weight"}

    with tp.no_grad():
        ref = model(x)
        got = runner(x)
    assert got.device.type == "cuda"
    assert tp.allclose(got, ref, atol=1e-4, rtol=1e-4)

    # Portable IR restore on CUDA from the same .play image
    ep_loaded = tp_export.load(str(play_path), model_name="cuda_mlp")
    with tp.no_grad():
        assert tp.allclose(ep_loaded(x), ref, atol=1e-4, rtol=1e-4)

    # Non-default CUDA stream execution
    stream = tp.cuda.Stream()
    x2 = tp.randn(8, 64, device="cuda")
    stream.wait_stream(tp.cuda.current_stream())
    with tp.cuda.stream(stream), tp.no_grad():
        got_s = runner(x2)
        ref_s = model(x2)
    stream.synchronize()
    assert tp.allclose(got_s, ref_s, atol=1e-4, rtol=1e-4)

    # Hot-swap CUDA weights from CPU state_dict via allow_h2d_copy=True
    cpu_new_state = {
        k: (v.detach().cpu() * -0.25) for k, v in model.state_dict().items()
    }
    runner.load_constants(
        cpu_new_state,
        check_full_update=True,
        user_managed=False,
        allow_h2d_copy=True,
    )
    model_swapped = _PlayMLP(64, 128, 32).cuda().eval()
    model_swapped.load_state_dict({k: v.cuda() for k, v in cpu_new_state.items()})
    with tp.no_grad():
        assert tp.allclose(runner(x2), model_swapped(x2), atol=1e-4, rtol=1e-4)
    runner.close()

    # Standalone GPU Triton cubin-only function
    x_ln = tp.randn(256, 512, device="cuda")
    ln_path = tmp_path / "ln_relu.play"
    compile_play(
        lambda a: tp.nn.functional.layer_norm(tp.relu(a), (512,)),
        [x_ln],
        str(ln_path),
        model_name="ln_relu",
        targets=("cuda",),
        include_ir=False,
    )
    ln_runner = load_play(ln_path, model_name="ln_relu", device="cuda")
    out_ln = ln_runner(x_ln)
    assert out_ln.device.type == "cuda"
    assert tp.allclose(
        out_ln, tp.nn.functional.layer_norm(tp.relu(x_ln), (512,)), atol=1e-4, rtol=1e-4
    )
    ln_runner.close()


