"""Exercise a pure-Stable-ABI out-of-tree backend plugin in a child process."""

from __future__ import annotations

import ctypes
import json
import os
import subprocess
import sys
import traceback
from pathlib import Path

import tensorplay as tp
from tensorplay.utils.cpp_extension import include_paths, library_paths

HERE = Path(__file__).resolve().parent


def _compile_plugin(mode: str, build_dir: Path) -> Path:
    build_dir.mkdir(parents=True, exist_ok=True)
    # Deliberately expose ONLY the p10/include directory containing
    # tensorplay/stable/{c_api.h,cpp_api.h}, NOT generated headers or tpx.
    stable_include = None
    for p in include_paths():
        if (Path(p) / "tensorplay" / "stable" / "c_api.h").is_file():
            stable_include = p
            break
    assert stable_include is not None, f"stable headers not found in {include_paths()}"
    lib_dir = library_paths()[0]

    if mode == "c11":
        src = HERE / "stable_c_plugin.c"
        out = build_dir / "libstable_c_plugin.so"
        cc = os.environ.get("CC", "cc")
        cmd = [
            cc, "-std=c11", "-O2", "-shared", "-fPIC",
            "-Wall", "-Wextra", "-Werror",
            f"-I{stable_include}",
            str(src),
            f"-L{lib_dir}", f"-Wl,-rpath,{lib_dir}", "-lp10",
            "-o", str(out),
        ]
    elif mode == "cpp17":
        src = HERE / "stable_cpp17_plugin.cpp"
        out = build_dir / "libstable_cpp17_plugin.so"
        cxx = os.environ.get("CXX", "c++")
        cmd = [
            cxx, "-std=c++17", "-O2", "-shared", "-fPIC",
            "-Wall", "-Wextra", "-Werror",
            f"-I{stable_include}",
            str(src),
            f"-L{lib_dir}", f"-Wl,-rpath,{lib_dir}", "-lp10",
            "-o", str(out),
        ]
    else:
        raise ValueError(f"unknown mode: {mode}")

    proc = subprocess.run(cmd, capture_output=True, text=True)
    if proc.returncode != 0:
        raise RuntimeError(
            f"failed to compile {mode} plugin:\ncmd: {' '.join(cmd)}\n"
            f"stdout:\n{proc.stdout}\nstderr:\n{proc.stderr}"
        )
    return out


def _assert_zero_cpp_p10_imports(so_path: Path) -> None:
    proc = subprocess.run(
        ["nm", "-D", "-u", str(so_path)], capture_output=True, text=True, check=True
    )
    undef_symbols = [
        line.split()[-1] for line in proc.stdout.splitlines() if line.strip()
    ]
    tp_stable_syms = [s for s in undef_symbols if s.startswith("tp_stable_")]
    assert len(tp_stable_syms) >= 10, f"expected tp_stable_* imports, got {tp_stable_syms}"
    leaked_cpp = [
        s for s in undef_symbols
        if "tensorplay" in s or "TensorImpl" in s or "Dispatcher" in s
    ]
    assert not leaked_cpp, f"plugin leaked internal C++ symbols: {leaked_cpp}"


def _assert_close(a: tp.Tensor, b: tp.Tensor, atol: float = 1e-5) -> None:
    ac = a.to("cpu") if a.device.type != "cpu" else a
    bc = b.to("cpu") if b.device.type != "cpu" else b
    assert ac.shape == bc.shape, f"shape mismatch: {ac.shape} vs {bc.shape}"
    assert ac.dtype == bc.dtype, f"dtype mismatch: {ac.dtype} vs {bc.dtype}"
    diff = (ac.to(tp.float64) - bc.to(tp.float64)).abs().max().item()
    assert diff <= atol, f"max diff {diff} > {atol}"


def run_suite(mode: str) -> dict[str, str]:
    results: dict[str, str] = {}
    build_dir = Path(os.environ["STABLE_ABI_BUILD_DIR"])
    backend_name = "stablec" if mode == "c11" else "stablecpp"

    try:
        so_path = _compile_plugin(mode, build_dir)
        _assert_zero_cpp_p10_imports(so_path)
        results["symbol_isolation"] = "ok"
    except Exception:
        results["load_backend"] = traceback.format_exc()
        return results

    try:
        lib = ctypes.CDLL(str(so_path), mode=ctypes.RTLD_GLOBAL)
        tp.utils.rename_privateuse1_backend(backend_name)
    except Exception:
        results["load_backend"] = traceback.format_exc()
        return results

    def run_case(name: str, fn) -> None:
        try:
            fn()
            results[name] = "ok"
        except Exception:
            results[name] = traceback.format_exc()

    def case_device_and_factories() -> None:
        dev0 = tp.device(f"{backend_name}:0")
        dev1 = tp.device(f"{backend_name}:1")
        x = tp.arange(12, dtype=tp.float32).reshape(3, 4)
        y0 = x.to(dev0)
        y1 = y0.to(dev1)
        assert y0.device == dev0 and y1.device == dev1
        _assert_close(y0, x)
        _assert_close(y1, x)
        # Non-contiguous slice copy (H2D and D2H)
        xt = x.transpose(0, 1)
        yt = xt.to(dev1)
        _assert_close(yt, xt)
        assert yt.reshape(-1)[5].item() == xt.reshape(-1)[5].item()

    def case_native_kernel_and_views() -> None:
        dev = tp.device(f"{backend_name}:0")
        a = tp.arange(8, dtype=tp.float32).reshape(2, 4)
        b = (a + 1.0) * 2.0
        da = a.to(dev)
        db = b.to(dev)
        with tp.utils.count_host_fallbacks() as calls:
            if mode == "c11":
                dc = tp.add(da, db, alpha=3.0)
                _assert_close(dc, tp.add(a, b, alpha=3.0))
                assert "add.Tensor" not in calls, calls
                fn = lib.stablec_native_add_calls
                fn.restype = ctypes.c_int64
                assert fn() >= 1
            else:
                dc = da * 2.5
                _assert_close(dc, a * 2.5)
                assert "mul.Scalar" not in calls, calls
                fn = lib.stablecpp_native_mul_calls
                fn.restype = ctypes.c_int64
                assert fn() >= 1
            # Views work with zero backend kernels.
            v = dc.transpose(0, 1).reshape(4, 2)
            assert v.device == dev
            _assert_close(v, (tp.add(a, b, alpha=3.0) if mode == "c11" else a * 2.5).transpose(0, 1).reshape(4, 2))

    def case_host_fallbacks() -> None:
        dev = tp.device(f"{backend_name}:1")
        x = tp.arange(24, dtype=tp.float32).reshape(4, 6)
        y = x.to(dev)
        out = tp.empty(4, 6, device=dev)
        with tp.utils.count_host_fallbacks() as calls:
            vals, idxs = tp.topk(y, 3, dim=1)
            mm = tp.matmul(y, y.transpose(0, 1))
            joined = tp.cat([y, y], dim=1)
            r_out = tp.add(y, y, out=out)
            r_in = tp.sin_(y)
        assert vals.device == dev and idxs.device == dev
        assert mm.device == dev and joined.device == dev
        assert r_out is out and r_in is y
        assert "topk" in calls and "matmul" in calls and "cat" in calls and "sin_" in calls
        ev, ei = tp.topk(x, 3, dim=1)
        _assert_close(vals, ev)
        _assert_close(idxs, ei)
        _assert_close(mm, tp.matmul(x, x.transpose(0, 1)))
        _assert_close(joined, tp.cat([x, x], dim=1))
        _assert_close(out, x + x)
        _assert_close(y, tp.sin(x))

    def case_autograd() -> None:
        dev = tp.device(f"{backend_name}:0")
        x_cpu = tp.arange(1, 13, dtype=tp.float32).reshape(3, 4).requires_grad_()
        x_dev = x_cpu.detach().to(dev).requires_grad_()
        for t in (x_cpu, x_dev):
            loss = (tp.sin(t * 2.0 + t)).sum()
            loss.backward()
        assert x_dev.grad is not None and x_dev.grad.device == dev
        _assert_close(x_dev.grad, x_cpu.grad)

    def case_profiler_timer() -> None:
        dev = tp.device(f"{backend_name}:0")
        a = tp.ones((16, 16), dtype=tp.float32, device=dev)
        with tp.profiler.profile() as prof:
            _ = a + a
        events = prof.events()
        assert any(getattr(e, "device_time_total", 0) >= 0 for e in events) or len(events) > 0

    run_case("device_and_factories", case_device_and_factories)
    run_case("native_kernel_and_views", case_native_kernel_and_views)
    run_case("host_fallbacks", case_host_fallbacks)
    run_case("autograd", case_autograd)
    run_case("profiler_timer", case_profiler_timer)
    return results


if __name__ == "__main__":
    mode = sys.argv[1]
    print(json.dumps(run_suite(mode)))
