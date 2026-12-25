"""Tests for the expanded OpInfo database, cross-platform C++ extension builder,
and package metadata."""

from __future__ import annotations

import ctypes
import os
import shutil
import sys
import tomllib
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

import tensorplay as tp
from tensorplay.testing._internal.common_methods_invocations import (
    extended_op_db,
    op_db,
)
from tensorplay.utils import cpp_extension

REPO_ROOT = Path(__file__).resolve().parent.parent
DEVICES = ["cpu", "cuda"] if tp.cuda.is_available() else ["cpu"]


def _to_np(obj):
    if isinstance(obj, tp.Tensor):
        t = obj.detach().cpu()
        if t.dtype == tp.bfloat16:
            t = t.contiguous()
        return t.numpy()
    if isinstance(obj, tuple):
        return tuple(_to_np(x) for x in obj)
    return obj


def _dtype_name(dtype) -> str:
    return str(dtype).split(".")[-1]


def _tol(dtype) -> dict[str, float]:
    name = _dtype_name(dtype)
    if name in ("float64", "complex128"):
        return {"rtol": 1e-6, "atol": 1e-6}
    if name == "float16":
        return {"rtol": 1e-2, "atol": 1e-2}
    if name == "bfloat16":
        return {"rtol": 3e-2, "atol": 3e-2}
    return {"rtol": 1e-4, "atol": 1e-4}


def _collect_grad_tensors(sample) -> list[tp.Tensor]:
    found: list[tp.Tensor] = []

    def visit(obj):
        if isinstance(obj, tp.Tensor):
            if obj.requires_grad:
                if not obj.is_leaf:
                    obj.retain_grad()
                found.append(obj)
        elif isinstance(obj, (list, tuple)):
            for item in obj:
                visit(item)
        elif isinstance(obj, dict):
            for item in obj.values():
                visit(item)

    visit(sample.input)
    visit(sample.args)
    visit(sample.kwargs)
    return found


def _run_backward(out) -> None:
    items = out if isinstance(out, tuple) else (out,)
    outputs = []
    grads = []
    for item in items:
        if isinstance(item, tp.Tensor) and item.requires_grad and (
            tp.is_floating_point(item) or item.is_complex()
        ):
            target = item.real if item.is_complex() else item
            outputs.append(target)
            grads.append(tp.ones_like(target))
    assert outputs, "expected at least one differentiable output tensor"
    tp.autograd.backward(outputs, grads)


# ---------------------------------------------------------------------------
# 1. OpInfo database structure & coverage
# ---------------------------------------------------------------------------


def test_op_db_expanded_and_unique():
    names = [op.name for op in op_db]
    assert len(names) == len(set(names)), "duplicate OpInfo names in op_db"
    assert len(extended_op_db) >= 40
    assert len(op_db) >= 116

    required = {
        "linalg.norm",
        "linalg.inv",
        "linalg.svd",
        "linalg.qr",
        "linalg.cholesky",
        "linalg.solve",
        "linalg.det",
        "nn.functional.gelu",
        "nn.functional.silu",
        "nn.functional.mish",
        "nn.functional.rms_norm",
        "nn.functional.layer_norm",
        "nn.functional.softmax",
        "nn.functional.log_softmax",
        "nn.functional.scaled_dot_product_attention",
        "nn.functional.conv1d",
        "nn.functional.conv2d",
        "nn.functional.linear",
        "nn.functional.embedding",
        "fft.fft",
        "fft.rfft",
        "fft.irfft",
        "special.erf",
        "special.erfc",
        "special.digamma",
        "special.gammaln",
        "transpose",
        "permute",
        "reshape",
        "gather",
        "scatter",
        "index_select",
        "topk",
        "sort",
        "cumsum",
        "cumprod",
        "einsum",
        "where",
        "masked_fill",
    }
    missing = required - set(names)
    assert not missing, f"missing required OpInfo entries: {sorted(missing)}"

    # Modern low-precision coverage check.
    bf16_ops = [op.name for op in extended_op_db if tp.bfloat16 in op.dtypes]
    fp16_ops = [op.name for op in extended_op_db if tp.float16 in op.dtypes]
    assert len(bf16_ops) >= 35
    assert len(fp16_ops) >= 35


# ---------------------------------------------------------------------------
# 2. Forward + Reference + Decomposition + Autograd tests for all new OpInfos
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("op", extended_op_db, ids=[o.name for o in extended_op_db])
def test_extended_opinfo_forward_and_reference(device, op):
    for dtype in op.supported_dtypes(device):
        samples = list(op.sample_inputs(device, dtype, requires_grad=False))
        assert samples, f"{op.name} produced no samples for {device}/{dtype}"
        for sample in samples:
            got = sample.call(op.get_op())
            if op.check_output_dtype:
                assert isinstance(got, tp.Tensor)
                assert _dtype_name(got.dtype) == _dtype_name(dtype), (
                    f"{op.name} ({sample.name}) on {device}: "
                    f"expected {dtype}, got {got.dtype}"
                )
            if op.ref is not None:
                ref_in = _to_np(sample.input)
                ref_args = tuple(_to_np(a) for a in sample.args)
                ref_kwargs = {k: _to_np(v) for k, v in sample.kwargs.items()}
                expected = op.ref(ref_in, *ref_args, **ref_kwargs)
                got_np = _to_np(got)
                msg = f"{op.name} ({sample.name}) on {device}/{_dtype_name(dtype)}"
                if isinstance(got_np, tuple):
                    assert isinstance(expected, tuple), msg
                    assert len(got_np) == len(expected), msg
                    for g_item, e_item in zip(got_np, expected):
                        e_arr = np.asarray(e_item)
                        if e_arr.dtype == np.bool_ or np.issubdtype(e_arr.dtype, np.integer):
                            np.testing.assert_array_equal(g_item, e_arr, err_msg=msg)
                        else:
                            np.testing.assert_allclose(
                                g_item, e_arr, **_tol(dtype), err_msg=msg
                            )
                else:
                    e_arr = np.asarray(expected)
                    if e_arr.dtype == np.bool_:
                        np.testing.assert_array_equal(got_np, e_arr, err_msg=msg)
                    else:
                        np.testing.assert_allclose(
                            got_np, e_arr, **_tol(dtype), err_msg=msg
                        )
            elif op.name == "linalg.svd":
                u, s, vh = got
                a_np = _to_np(sample.input)
                u_np, s_np, vh_np = _to_np(u), _to_np(s), _to_np(vh)
                s_ref = np.linalg.svd(a_np.astype(np.float64), compute_uv=False)
                np.testing.assert_allclose(s_np, s_ref, **_tol(dtype))
                k = s_np.shape[-1]
                recon = np.matmul(
                    u_np[..., :, :k] * s_np[..., None, :], vh_np[..., :k, :]
                )
                np.testing.assert_allclose(recon, a_np, **_tol(dtype))
            elif op.name == "linalg.qr":
                q, r = got
                a_np = _to_np(sample.input)
                q_np, r_np = _to_np(q), _to_np(r)
                np.testing.assert_allclose(
                    np.matmul(q_np, r_np), a_np, **_tol(dtype)
                )
                qtq = np.matmul(np.swapaxes(q_np, -2, -1), q_np)
                eye = np.broadcast_to(np.eye(qtq.shape[-1]), qtq.shape)
                np.testing.assert_allclose(qtq, eye, **_tol(dtype))
            elif op.name == "linalg.eigh":
                vals, vecs = got
                a_np = _to_np(sample.input)
                w_np, v_np = _to_np(vals), _to_np(vecs)
                w_ref = np.linalg.eigvalsh(a_np.astype(np.float64))
                np.testing.assert_allclose(w_np, w_ref, **_tol(dtype))
                recon = np.matmul(
                    v_np * w_np[..., None, :], np.swapaxes(v_np, -2, -1)
                )
                np.testing.assert_allclose(recon, a_np, **_tol(dtype))


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize(
    "op",
    [o for o in extended_op_db if o.supports_autograd],
    ids=[o.name for o in extended_op_db if o.supports_autograd],
)
def test_extended_opinfo_backward(device, op):
    for dtype in op.supported_dtypes(device):
        samples = list(op.sample_inputs(device, dtype, requires_grad=True))
        assert samples
        for sample in samples:
            tracked = _collect_grad_tensors(sample)
            assert tracked, f"{op.name} ({sample.name}) has no differentiable tensor"
            out = sample.call(op.get_op())
            _run_backward(out)
            grads = [t.grad for t in tracked if t.grad is not None]
            assert grads, f"{op.name} ({sample.name}) on {device}/{dtype} produced no grad"
            for t in tracked:
                if t.grad is not None:
                    assert tuple(t.grad.shape) == tuple(t.shape)
                    assert t.grad.device.type == device
                    grad_np = _to_np(t.grad)
                    assert np.all(np.isfinite(grad_np)), (
                        f"non-finite grad for {op.name} ({sample.name}) on {device}/{dtype}"
                    )


# ---------------------------------------------------------------------------
# 3. Cross-platform cpp_extension.py command generation & end-to-end test
# ---------------------------------------------------------------------------


def _clear_gpu_env(monkeypatch):
    for var in (
        "CUDA_HOME",
        "CUDA_PATH",
        "CUDA_ROOT",
        "ROCM_HOME",
        "ROCM_PATH",
        "ROCM_ROOT",
        "COREX_PATH",
        "COREX_HOME",
        "COREX_ROOT",
        "TP_CUDA_ARCH_LIST",
        "TP_ROCM_ARCH",
        "ROCM_ARCH",
        "GPU_TARGETS",
        "CXX",
    ):
        monkeypatch.delenv(var, raising=False)
    monkeypatch.setattr(tp.version, "hip", None, raising=False)
    monkeypatch.setattr(tp.version, "corex", None, raising=False)
    monkeypatch.setattr(tp.version, "corex_arch", None, raising=False)


def test_cpp_extension_linux_commands(monkeypatch):
    _clear_gpu_env(monkeypatch)
    monkeypatch.setattr(sys, "platform", "linux")
    monkeypatch.setattr(cpp_extension, "library_paths", lambda: ["/opt/tp/lib"])

    assert cpp_extension._shared_lib_ext() == ".so"
    assert cpp_extension._shared_lib_prefix() == "lib"
    assert cpp_extension._object_ext() == ".o"
    assert cpp_extension._runtime_lib_filename() == "libp10.so"

    compile_cmd = cpp_extension._compile_command(
        "g++", "ext.cpp", "ext.o", ["-Wall"], ["/opt/tp/include"]
    )
    assert compile_cmd[0] == "g++"
    assert "-std=c++20" in compile_cmd
    assert "-fPIC" in compile_cmd
    assert "-I/opt/tp/include" in compile_cmd
    assert "-Wall" in compile_cmd
    assert compile_cmd[-4:] == ["-c", "ext.cpp", "-o", "ext.o"]

    link_cmd = cpp_extension._link_command(
        "g++", ["ext.o"], "libext.so", ["-Wl,--no-as-needed"]
    )
    assert link_cmd[0] == "g++"
    assert "-shared" in link_cmd
    assert "-L/opt/tp/lib" in link_cmd
    assert "-lp10" in link_cmd
    assert "-Wl,-rpath,/opt/tp/lib" in link_cmd
    assert "-Wl,--no-as-needed" in link_cmd


def test_cpp_extension_darwin_commands(monkeypatch):
    _clear_gpu_env(monkeypatch)
    monkeypatch.setattr(sys, "platform", "darwin")
    monkeypatch.setattr(cpp_extension, "library_paths", lambda: ["/opt/tp/lib"])

    assert cpp_extension._shared_lib_ext() == ".dylib"
    assert cpp_extension._shared_lib_prefix() == "lib"
    assert cpp_extension._object_ext() == ".o"
    assert cpp_extension._runtime_lib_filename() == "libp10.dylib"

    compile_cmd = cpp_extension._compile_command(
        "clang++", "ext.cpp", "ext.o", [], ["/opt/tp/include"]
    )
    assert compile_cmd[0] == "clang++"
    assert "-fPIC" in compile_cmd
    assert "-std=c++20" in compile_cmd

    link_cmd = cpp_extension._link_command(
        "clang++", ["ext.o"], "libext.dylib", []
    )
    assert link_cmd[0] == "clang++"
    assert "-dynamiclib" in link_cmd
    assert "-shared" not in link_cmd
    assert "-L/opt/tp/lib" in link_cmd
    assert "-lp10" in link_cmd
    assert "-Wl,-rpath,/opt/tp/lib" in link_cmd
    assert "-Wl,-undefined,dynamic_lookup" in link_cmd


def test_cpp_extension_win32_msvc_commands(monkeypatch):
    _clear_gpu_env(monkeypatch)
    monkeypatch.setattr(sys, "platform", "win32")
    monkeypatch.setattr(cpp_extension, "library_paths", lambda: ["C:\\tp\\lib"])

    assert cpp_extension._shared_lib_ext() == ".pyd"
    assert cpp_extension._shared_lib_prefix() == ""
    assert cpp_extension._object_ext() == ".obj"
    assert cpp_extension._runtime_lib_filename() == "p10.lib"
    assert cpp_extension._is_msvc("cl.exe")
    assert cpp_extension._is_msvc("C:\\VS\\bin\\cl.exe")
    assert not cpp_extension._is_msvc("clang++")

    compile_cmd = cpp_extension._compile_command(
        "cl.exe", "ext.cpp", "ext.obj", ["/W3"], ["C:\\tp\\include"]
    )
    assert compile_cmd[0] == "cl.exe"
    assert "/std:c++20" in compile_cmd
    assert "/MD" in compile_cmd
    assert "/EHsc" in compile_cmd
    assert "/IC:\\tp\\include" in compile_cmd
    assert "/W3" in compile_cmd
    assert "/c" in compile_cmd
    assert "/Foext.obj" in compile_cmd
    assert "-fPIC" not in compile_cmd

    link_cmd = cpp_extension._link_command(
        "cl.exe", ["ext.obj"], "ext.pyd", ["/DEBUG"]
    )
    assert link_cmd[0] == "cl.exe"
    assert "/LD" in link_cmd
    assert "/Feext.pyd" in link_cmd
    assert "/link" in link_cmd
    assert "/LIBPATH:C:\\tp\\lib" in link_cmd
    assert "p10.lib" in link_cmd
    assert "/DEBUG" in link_cmd
    assert "-shared" not in link_cmd


def test_cpp_extension_nvcc_commands_linux_and_win32(monkeypatch):
    _clear_gpu_env(monkeypatch)
    monkeypatch.setattr(sys, "platform", "linux")
    monkeypatch.setenv("CUDA_HOME", "/fake/cuda")
    monkeypatch.setattr(cpp_extension, "library_paths", lambda: ["/opt/tp/lib"])
    monkeypatch.setattr(tp.cuda, "is_available", lambda: True)
    monkeypatch.setattr(tp.cuda, "get_device_capability", lambda *a: (8, 6))

    cu_cmd = cpp_extension._compile_command(
        "g++", "kernel.cu", "kernel.o", ["-Wall"], ["/opt/tp/include"]
    )
    assert cu_cmd[0] == "/fake/cuda/bin/nvcc"
    assert "-std=c++20" in cu_cmd
    assert "-Xcompiler" in cu_cmd
    assert "-fPIC" in cu_cmd
    assert "-DUSE_CUDA" in cu_cmd
    assert "arch=compute_86,code=sm_86" in cu_cmd
    assert "-I/fake/cuda/include" in cu_cmd
    # Host cflags (e.g. -Wall) must never leak raw into nvcc.
    assert "-Wall" not in cu_cmd

    # Explicit TP_CUDA_ARCH_LIST including +PTX and 9.0a suffix, plus cuda_cflags.
    monkeypatch.setenv("TP_CUDA_ARCH_LIST", "8.0;9.0a+PTX")
    cu_arch_cmd = cpp_extension._compile_command(
        "g++",
        "kernel.cu",
        "kernel.o",
        ["-Wall"],
        ["/opt/tp/include"],
        cuda_cflags=["-std=c++17", "--use_fast_math"],
    )
    assert cu_arch_cmd.count("-std=c++20") == 0
    assert "-std=c++17" in cu_arch_cmd
    assert "--use_fast_math" in cu_arch_cmd
    assert "-Wall" not in cu_arch_cmd
    assert "arch=compute_80,code=sm_80" in cu_arch_cmd
    assert "arch=compute_90a,code=sm_90a" in cu_arch_cmd
    assert "arch=compute_90a,code=compute_90a" in cu_arch_cmd

    # User-supplied -arch flag in cuda_cflags is respected without duplicate -gencode.
    cu_user_arch = cpp_extension._compile_command(
        "g++",
        "kernel.cu",
        "kernel.o",
        [],
        ["/opt/tp/include"],
        cuda_cflags=["-arch=sm_89"],
    )
    assert "-gencode" not in cu_user_arch
    assert "-arch=sm_89" in cu_user_arch

    link_cuda = cpp_extension._link_command(
        "g++", ["kernel.o"], "libk.so", [], with_cuda=True
    )
    assert "-lcudart" in link_cuda
    assert any(flag.startswith("-L/fake/cuda/") for flag in link_cuda)

    # Windows nvcc + MSVC link.
    monkeypatch.delenv("TP_CUDA_ARCH_LIST")
    monkeypatch.setattr(sys, "platform", "win32")
    monkeypatch.setenv("CUDA_HOME", "C:\\CUDA")
    cu_win = cpp_extension._compile_command(
        "cl.exe", "kernel.cu", "kernel.obj", [], ["C:\\tp\\include"]
    )
    assert cu_win[0].endswith("nvcc.exe")
    assert "--use-local-env" in cu_win
    assert "/MD" in cu_win
    assert "/EHsc" in cu_win
    assert "arch=compute_86,code=sm_86" in cu_win

    link_win_cuda = cpp_extension._link_command(
        "cl.exe", ["kernel.obj"], "k.pyd", [], with_cuda=True
    )
    assert "p10.lib" in link_win_cuda
    assert "cudart.lib" in link_win_cuda
    assert any(flag.startswith("/LIBPATH:C:\\CUDA") for flag in link_win_cuda)


def test_cpp_extension_rocm_hipcc_detection(monkeypatch):
    _clear_gpu_env(monkeypatch)
    monkeypatch.setattr(sys, "platform", "linux")
    monkeypatch.setattr(cpp_extension, "library_paths", lambda: ["/opt/tp/lib"])

    # Trigger #1: ROCM_HOME set in environment.
    monkeypatch.setenv("ROCM_HOME", "/opt/rocm-test")
    monkeypatch.setenv("TP_ROCM_ARCH", "gfx942;gfx1100")
    assert cpp_extension._is_rocm_build()

    hip_cmd = cpp_extension._compile_command(
        "g++", "kernel.cu", "kernel.o", [], ["/opt/tp/include"]
    )
    assert hip_cmd[0] == "/opt/rocm-test/bin/hipcc"
    assert "-fPIC" in hip_cmd
    assert "-D__HIP_PLATFORM_AMD__=1" in hip_cmd
    assert "-DUSE_ROCM=1" in hip_cmd
    assert "--offload-arch=gfx942" in hip_cmd
    assert "--offload-arch=gfx1100" in hip_cmd
    assert "-I/opt/rocm-test/include" in hip_cmd

    # Host C++ file also receives ROCm defines and include dir.
    host_cmd = cpp_extension._compile_command(
        "g++", "host.cpp", "host.o", [], ["/opt/tp/include"]
    )
    assert host_cmd[0] == "g++"
    assert "-D__HIP_PLATFORM_AMD__=1" in host_cmd
    assert "-DUSE_ROCM=1" in host_cmd
    assert "-I/opt/rocm-test/include" in host_cmd

    link_hip = cpp_extension._link_command(
        "g++", ["host.o", "kernel.o"], "libh.so", [], with_cuda=True
    )
    assert "-lamdhip64" in link_hip
    assert "-lcudart" not in link_hip
    assert "-L/opt/rocm-test/lib" in link_hip

    # Trigger #2: tp.version.hip set (with gcnArchName device property fallback).
    monkeypatch.delenv("TP_ROCM_ARCH")
    monkeypatch.setattr(tp.version, "hip", "6.2.41133", raising=False)
    monkeypatch.setattr(tp.cuda, "is_available", lambda: True)
    monkeypatch.setattr(
        tp.cuda,
        "get_device_properties",
        lambda idx=0: SimpleNamespace(gcnArchName="gfx90a:sramecc+:xnack-"),
    )
    hip_cmd2 = cpp_extension._compile_command(
        "g++", "kernel.hip", "kernel.o", [], ["/opt/tp/include"]
    )
    assert hip_cmd2[0] == "/opt/rocm-test/bin/hipcc"
    assert "--offload-arch=gfx90a" in hip_cmd2


def test_cpp_extension_corex_preserved(monkeypatch, tmp_path):
    _clear_gpu_env(monkeypatch)
    monkeypatch.setattr(sys, "platform", "linux")
    corex_dir = tmp_path / "corex"
    (corex_dir / "lib64").mkdir(parents=True)
    monkeypatch.setenv("COREX_PATH", str(corex_dir))
    monkeypatch.setattr(tp.version, "corex", "4.2", raising=False)
    monkeypatch.setattr(tp.version, "corex_arch", "ivcore11", raising=False)
    monkeypatch.setattr(cpp_extension, "library_paths", lambda: ["/opt/tp/lib"])

    assert cpp_extension._is_corex_build()
    assert not cpp_extension._is_rocm_build()

    cmd = cpp_extension._compile_command(
        "g++", "kernel.cu", "kernel.o", [], ["/opt/tp/include"]
    )
    assert cmd[0] == os.path.join(str(corex_dir), "bin", "clang++")
    assert "-x" in cmd and "ivcore" in cmd
    assert "-DUSE_COREX" in cmd

    link_cmd = cpp_extension._link_command(
        "g++", ["kernel.o"], "libc.so", [], with_cuda=True
    )
    assert "-lcudart" in link_cmd


@pytest.mark.parametrize(
    "platform,cxx,expected_prefix,expected_ext,expected_obj_ext,expected_link_flag",
    [
        ("linux", "g++", "lib", ".so", ".o", "-shared"),
        ("darwin", "clang++", "lib", ".dylib", ".o", "-dynamiclib"),
        ("win32", "cl.exe", "", ".pyd", ".obj", "/LD"),
    ],
)
def test_cpp_extension_load_dispatches_platform_artifacts(
    monkeypatch,
    tmp_path,
    platform,
    cxx,
    expected_prefix,
    expected_ext,
    expected_obj_ext,
    expected_link_flag,
):
    _clear_gpu_env(monkeypatch)
    monkeypatch.setattr(sys, "platform", platform)
    monkeypatch.setenv("CXX", cxx)
    monkeypatch.setattr(cpp_extension, "include_paths", lambda: [str(tmp_path)])
    monkeypatch.setattr(cpp_extension, "library_paths", lambda: [str(tmp_path)])

    src = tmp_path / "sample.cpp"
    src.write_text("extern \"C\" int answer() { return 42; }\n")

    recorded: list[list[str]] = []

    def fake_run(cmd, name, verbose):
        recorded.append(list(cmd))
        # Touch output file so os.replace succeeds.
        for tok in cmd:
            if tok.startswith(("/Fo", "/Fe")):
                Path(tok[3:]).write_bytes(b"mock")
        if "-o" in cmd:
            Path(cmd[cmd.index("-o") + 1]).write_bytes(b"mock")

    loaded_paths: list[str] = []

    def fake_load(path):
        loaded_paths.append(path)
        return SimpleNamespace(path=path)

    monkeypatch.setattr(cpp_extension, "_run", fake_run)
    monkeypatch.setattr(cpp_extension, "_load_shared_library", fake_load)

    build_dir = tmp_path / f"build_{platform}"
    ext_name = f"mock_ext_{platform}"
    lib = cpp_extension.load(ext_name, [str(src)], build_directory=str(build_dir))

    assert len(recorded) == 2
    assert expected_link_flag in recorded[1]
    assert len(loaded_paths) == 1
    out_name = os.path.basename(loaded_paths[0])
    assert out_name.startswith(f"{expected_prefix}{ext_name}_")
    assert out_name.endswith(expected_ext)
    objs = [p.name for p in build_dir.iterdir() if p.name.endswith(expected_obj_ext)]
    assert len(objs) == 1
    assert lib.path == loaded_paths[0]
    cpp_extension._LOADED.pop(loaded_paths[0], None)


@pytest.mark.skipif(
    not sys.platform.startswith("linux")
    or not (shutil.which(os.environ.get("CXX", "g++")) or shutil.which("c++")),
    reason="requires Linux with a C++ compiler",
)
def test_cpp_extension_linux_e2e_compile_and_load(tmp_path):
    source = """
    #include <cstdint>
    #include "Tensor.h"

    extern "C" int64_t tp_ext_smoke_add(int64_t a, int64_t b) {
        tensorplay::Device dev(tensorplay::DeviceType::CPU);
        return (dev.is_cpu() ? 1 : 0) * (a + b);
    }
    """
    build_dir = tmp_path / "e2e_build"
    lib = cpp_extension.load_inline(
        "cpp_ext_smoke",
        source,
        build_directory=str(build_dir),
    )
    fn = lib.tp_ext_smoke_add
    fn.argtypes = [ctypes.c_int64, ctypes.c_int64]
    fn.restype = ctypes.c_int64
    assert fn(19, 23) == 42

    # Second load with identical source hits cache and returns same CDLL.
    lib2 = cpp_extension.load_inline(
        "cpp_ext_smoke",
        source,
        build_directory=str(build_dir),
    )
    assert lib2 is lib


def test_cpp_extension_cache_key_differentiates_with_cuda_and_arch(monkeypatch, tmp_path):
    _clear_gpu_env(monkeypatch)
    monkeypatch.setattr(sys, "platform", "linux")
    monkeypatch.setenv("CXX", "g++")
    monkeypatch.setenv("CUDA_HOME", "/fake/cuda")
    monkeypatch.setattr(cpp_extension, "include_paths", lambda: [str(tmp_path)])
    monkeypatch.setattr(cpp_extension, "library_paths", lambda: [str(tmp_path)])

    cpp_src = tmp_path / "host.cpp"
    cpp_src.write_text('extern "C" int host_fn() { return 1; }\n')
    cu_src = tmp_path / "dev.cu"
    cu_src.write_text('extern "C" int dev_fn() { return 2; }\n')

    recorded_cmds: list[list[str]] = []
    loaded_paths: list[str] = []

    def fake_run(cmd, name, verbose):
        recorded_cmds.append(list(cmd))
        if "-o" in cmd:
            Path(cmd[cmd.index("-o") + 1]).write_bytes(b"mock")

    def fake_load(path):
        loaded_paths.append(path)
        return SimpleNamespace(path=path)

    monkeypatch.setattr(cpp_extension, "_run", fake_run)
    monkeypatch.setattr(cpp_extension, "_load_shared_library", fake_load)

    # 1. Toggling with_cuda=False vs with_cuda=True on pure C++ sources must
    # produce distinct cached shared libraries and link -lcudart on the second.
    bdir1 = tmp_path / "cache_with_cuda"
    lib_no_cuda = cpp_extension.load(
        "cache_cuda_flag", [str(cpp_src)], build_directory=str(bdir1), with_cuda=False
    )
    lib_with_cuda = cpp_extension.load(
        "cache_cuda_flag", [str(cpp_src)], build_directory=str(bdir1), with_cuda=True
    )
    assert lib_no_cuda.path != lib_with_cuda.path
    link_cmds = [c for c in recorded_cmds if "-shared" in c]
    assert len(link_cmds) == 2
    assert "-lcudart" not in link_cmds[0]
    assert "-lcudart" in link_cmds[1]

    # 2. Changing TP_CUDA_ARCH_LIST must invalidate both object and library keys.
    recorded_cmds.clear()
    bdir2 = tmp_path / "cache_arch"
    monkeypatch.setenv("TP_CUDA_ARCH_LIST", "8.0")
    lib_sm80 = cpp_extension.load(
        "cache_arch_ext", [str(cu_src)], build_directory=str(bdir2)
    )
    monkeypatch.setenv("TP_CUDA_ARCH_LIST", "8.6")
    lib_sm86 = cpp_extension.load(
        "cache_arch_ext", [str(cu_src)], build_directory=str(bdir2)
    )
    assert lib_sm80.path != lib_sm86.path
    nvcc_cmds = [c for c in recorded_cmds if c[0].endswith("nvcc")]
    assert len(nvcc_cmds) == 2
    assert "arch=compute_80,code=sm_80" in nvcc_cmds[0]
    assert "arch=compute_86,code=sm_86" in nvcc_cmds[1]

    for p in loaded_paths:
        cpp_extension._LOADED.pop(p, None)


@pytest.mark.skipif(
    not sys.platform.startswith("linux")
    or not tp.cuda.is_available()
    or not shutil.which("nvcc")
    or not (shutil.which(os.environ.get("CXX", "g++")) or shutil.which("c++")),
    reason="requires Linux with CUDA GPU, nvcc, and a C++ compiler",
)
def test_cpp_extension_linux_e2e_nvcc_mixed_compile_and_load(tmp_path):
    cpp_source = """
    extern "C" int tp_nvcc_smoke_host() {
        return 42;
    }
    """
    cuda_source = """
    #include <cuda_runtime.h>

    __global__ void write_value_kernel(int* out, int val) {
        if (threadIdx.x == 0 && blockIdx.x == 0) {
            *out = val;
        }
    }

    extern "C" int tp_nvcc_smoke_device(int val) {
        int* d_out = nullptr;
        int h_out = 0;
        if (cudaMalloc(&d_out, sizeof(int)) != cudaSuccess) {
            return -1;
        }
        write_value_kernel<<<1, 1>>>(d_out, val);
        if (cudaDeviceSynchronize() != cudaSuccess) {
            cudaFree(d_out);
            return -2;
        }
        if (cudaMemcpy(&h_out, d_out, sizeof(int), cudaMemcpyDeviceToHost) != cudaSuccess) {
            cudaFree(d_out);
            return -3;
        }
        cudaFree(d_out);
        return h_out;
    }
    """
    build_dir = tmp_path / "e2e_nvcc_build"
    # Passing host-only -Wall in extra_cflags with extra_cuda_cflags unset must
    # NOT fail nvcc compilation.
    lib = cpp_extension.load_inline(
        "nvcc_ext_smoke",
        cpp_sources=cpp_source,
        cuda_sources=cuda_source,
        extra_cflags=["-Wall"],
        build_directory=str(build_dir),
    )
    host_fn = lib.tp_nvcc_smoke_host
    host_fn.restype = ctypes.c_int
    assert host_fn() == 42

    dev_fn = lib.tp_nvcc_smoke_device
    dev_fn.argtypes = [ctypes.c_int]
    dev_fn.restype = ctypes.c_int
    assert dev_fn(77) == 77


# ---------------------------------------------------------------------------
# 4. pyproject.toml metadata check
# ---------------------------------------------------------------------------


def test_pyproject_metadata_description():
    candidates = [
        REPO_ROOT / "pyproject.toml",
        Path.cwd() / "pyproject.toml",
        Path(tp.__file__).resolve().parent.parent / "pyproject.toml",
    ]
    pyproject_path = next((p for p in candidates if p.is_file()), None)
    if pyproject_path is None:
        pytest.skip("pyproject.toml not present in wheel-only install")
    with pyproject_path.open("rb") as fh:
        data = tomllib.load(fh)
    project = data["project"]
    assert project["name"] == "tensorplay"
    desc = project["description"]
    assert isinstance(desc, str) and len(desc) >= 20
    lower = desc.lower()
    assert "educational" not in lower
    assert "small-scale" not in lower
    assert "tensor" in lower
    assert "deep learning" in lower
