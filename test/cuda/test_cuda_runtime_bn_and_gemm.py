"""Tests for CUDA lazy initialization, seed draining, BatchNorm stats memory, and dynamic GEMM."""

from __future__ import annotations

import gc
import os
import subprocess
import sys
import time

import pytest
import tensorplay as tp
import tensorplay.nn.functional as F


# ---------------------------------------------------------------------------
# Lazy CUDA initialization & manual_seed_all draining
# ---------------------------------------------------------------------------


def test_cpu_backward_does_not_init_cuda():
    code = (
        "import tensorplay as tp\n"
        "before = tp.cuda._is_cpp_initialized()\n"
        "x = tp.randn(2, 3, 16, 16, requires_grad=True)\n"
        "y = tp.nn.Conv2d(3, 8, 3)(x)\n"
        "y.sum().backward()\n"
        "after = tp.cuda._is_cpp_initialized()\n"
        "assert before is False, f'expected before=False, got {before}'\n"
        "assert after is False, f'expected after=False, got {after}'\n"
        "assert x.grad is not None and x.grad.shape == x.shape\n"
        "print('CPU_BACKWARD_LAZY_CUDA_OK')\n"
    )
    env = os.environ.copy()
    repo_root = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
    existing_pp = env.get("PYTHONPATH", "")
    env["PYTHONPATH"] = f"{repo_root}:{existing_pp}" if existing_pp else repo_root
    res = subprocess.run(
        [sys.executable, "-c", code],
        env=env,
        capture_output=True,
        text=True,
        check=False,
    )
    assert res.returncode == 0, f"stdout={res.stdout}\nstderr={res.stderr}"
    assert "CPU_BACKWARD_LAZY_CUDA_OK" in res.stdout


@pytest.mark.skipif(not tp.cuda.is_available(), reason="CUDA required")
def test_cuda_manual_seed_all_no_deadlock_after_cpp_init():
    """Calling manual_seed_all after CPU backward or C++ CUDA init must not deadlock."""
    # Case 1: Pure-CPU backward leaves CUDA uninitialized; lazy manual_seed_all
    # completes cleanly and takes effect once CUDA initializes.
    code_cpu = (
        "import tensorplay as tp; "
        "tp.nn.Conv2d(3, 8, 3)(tp.randn(2, 3, 16, 16)).sum().backward(); "
        "assert not tp.cuda._is_cpp_initialized(); "
        "tp.cuda.manual_seed_all(42); "
        "assert not tp.cuda.is_initialized(); "
        "assert tp.cuda.initial_seed() == 42; "
        "assert tp.cuda.is_initialized()"
    )
    proc_cpu = subprocess.run(
        [sys.executable, "-c", code_cpu],
        env=os.environ.copy(),
        capture_output=True,
        text=True,
        timeout=15,
    )
    assert proc_cpu.returncode == 0, f"stderr: {proc_cpu.stderr}"

    # Case 2: C++ CUDA runtime initializes before Python _lazy_init; calling
    # manual_seed_all must drain without deadlocking on _initialization_lock.
    code_cpp = (
        "import tensorplay as tp; "
        "_ = tp.empty(1, device='cuda'); "
        "assert tp.cuda._is_cpp_initialized(); "
        "assert not tp.cuda._initialized; "
        "tp.cuda.manual_seed_all(42); "
        "assert tp.cuda.is_initialized(); "
        "assert tp.cuda._initialized; "
        "assert tp.cuda.initial_seed() == 42"
    )
    proc_cpp = subprocess.run(
        [sys.executable, "-c", code_cpp],
        env=os.environ.copy(),
        capture_output=True,
        text=True,
        timeout=15,
    )
    assert proc_cpp.returncode == 0, f"stderr: {proc_cpp.stderr}"


@pytest.mark.skipif(not tp.cuda.is_available(), reason="CUDA required")
def test_cuda_queued_seed_drains_when_cpp_initialized():
    """Queued lazy seeds must still drain cleanly if C++ CUDA initializes first."""
    code = (
        "import tensorplay as tp; "
        "tp.cuda.manual_seed(7); "
        "assert not tp.cuda.is_initialized(); "
        "_ = tp.randn(4, device='cuda'); "
        "assert not tp.cuda.is_initialized(); "
        "tp.cuda.manual_seed_all(123); "
        "assert tp.cuda.is_initialized(); "
        "assert tp.cuda.initial_seed() == 123"
    )
    proc = subprocess.run(
        [sys.executable, "-c", code],
        env=os.environ.copy(),
        capture_output=True,
        text=True,
        timeout=15,
    )
    assert proc.returncode == 0, f"stderr: {proc.stderr}"


# ---------------------------------------------------------------------------
# Deferred cuBLASLt micro-autotuner for dynamic-M GEMM
# ---------------------------------------------------------------------------


@pytest.mark.skipif(not tp.cuda.is_available(), reason="requires CUDA")
def test_dynamic_m_gemm_no_cold_autotune_spike() -> None:
    # Ensure CUDA context & cuBLASLt handle are warm before timing cold M shapes.
    w = tp.randn(256, 512, device="cuda")
    _ = tp.randn(64, 256, device="cuda") @ w
    tp.cuda.synchronize()

    # Run 32 distinct unseen dynamic-M GEMMs (simulating MoE expert routing).
    xs = [tp.randn(180 + i * 3, 256, device="cuda") for i in range(32)]
    tp.cuda.synchronize()
    t0 = time.perf_counter()
    outs = [x @ w for x in xs]
    tp.cuda.synchronize()
    elapsed_ms = (time.perf_counter() - t0) * 1000.0

    for x, y in zip(xs, outs):
        assert tuple(y.shape) == (x.shape[0], 512)
        assert tp.isfinite(y).all().item()
    assert elapsed_ms < 50.0, f"32 unseen dynamic-M GEMMs took {elapsed_ms:.1f} ms"


# ---------------------------------------------------------------------------
# CUDA BatchNorm statistics cache memory hygiene & retain_graph backward
# ---------------------------------------------------------------------------


@pytest.mark.skipif(not tp.cuda.is_available(), reason="CUDA unavailable")
@pytest.mark.parametrize("dtype", [tp.float32, tp.bfloat16])
def test_batch_norm_no_grad_and_discarded_forward_no_vram_leak(dtype):
    # Warm up allocator and cuDNN handles.
    bn = tp.nn.BatchNorm2d(64).cuda().to(dtype)
    bn.train()
    warm = tp.randn(8, 64, 32, 32, device="cuda", dtype=dtype)
    with tp.no_grad():
        _ = bn(warm)
    del warm
    gc.collect()
    tp.cuda.synchronize()
    baseline = tp.cuda.memory_allocated()

    # 1) Repeated training=True forwards under no_grad() must pin 0 bytes.
    for _ in range(40):
        x = tp.randn(16, 64, 56, 56, device="cuda", dtype=dtype)
        with tp.no_grad():
            y = bn(x)
        del x, y
    gc.collect()
    tp.cuda.synchronize()
    after_nograd = tp.cuda.memory_allocated()
    assert after_nograd - baseline < 4 * 1024 * 1024, (
        f"no_grad BN leaked {(after_nograd - baseline) / (1024**2):.2f} MiB"
    )

    # 2) Forward with requires_grad=True discarded without backward (e.g.,
    #    compiler tracing) must immediately release activation storage via
    #    weak reference rather than pinning 32 slots of ~12-25 MiB each.
    for _ in range(40):
        x = tp.randn(16, 64, 56, 56, device="cuda", dtype=dtype, requires_grad=True)
        y = bn(x)
        del x, y
    gc.collect()
    tp.cuda.synchronize()
    after_discard = tp.cuda.memory_allocated()
    assert after_discard - baseline < 4 * 1024 * 1024, (
        f"discarded grad BN leaked {(after_discard - baseline) / (1024**2):.2f} MiB"
    )


@pytest.mark.skipif(not tp.cuda.is_available(), reason="CUDA unavailable")
@pytest.mark.parametrize(
    "dtype,rtol,atol",
    [(tp.float32, 1e-4, 1e-4), (tp.bfloat16, 2e-2, 0.25)],
)
def test_batch_norm_backward_correctness_and_retain_graph(dtype, rtol, atol):
    tp.manual_seed(0)
    tp.cuda.manual_seed_all(0)
    x = tp.randn(8, 16, 14, 14, device="cuda", dtype=dtype, requires_grad=True)
    w = tp.randn(16, device="cuda", dtype=dtype, requires_grad=True)
    b = tp.randn(16, device="cuda", dtype=dtype, requires_grad=True)
    rm = tp.zeros(16, device="cuda", dtype=dtype)
    rv = tp.ones(16, device="cuda", dtype=dtype)
    go = tp.randn(8, 16, 14, 14, device="cuda", dtype=dtype)

    # Analytical reference in float32.
    xf = x.detach().float().requires_grad_(True)
    wf = w.detach().float().requires_grad_(True)
    bf = b.detach().float().requires_grad_(True)
    mean_ref = xf.mean(dim=(0, 2, 3), keepdim=True)
    var_ref = ((xf - mean_ref) ** 2).mean(dim=(0, 2, 3), keepdim=True)
    yf = (xf - mean_ref) / tp.sqrt(var_ref + 1e-5) * wf.view(1, -1, 1, 1) + bf.view(1, -1, 1, 1)
    (yf * go.float()).sum().backward()

    # First backward (cache hit) + second backward with retain_graph=True (fallback).
    y = F.batch_norm(x, rm, rv, w, b, training=True, momentum=0.1, eps=1e-5)
    loss = (y * go).sum()
    loss.backward(retain_graph=True)
    gx1, gw1, gb1 = x.grad.clone(), w.grad.clone(), b.grad.clone()
    assert tp.allclose(gx1.float(), xf.grad, rtol=rtol, atol=atol)
    assert tp.allclose(gw1.float(), wf.grad, rtol=rtol, atol=atol)
    assert tp.allclose(gb1.float(), bf.grad, rtol=rtol, atol=atol)

    x.grad = None
    w.grad = None
    b.grad = None
    loss.backward()
    assert tp.allclose(x.grad.float(), gx1.float(), rtol=1e-3, atol=1e-3)
    assert tp.allclose(w.grad.float(), gw1.float(), rtol=1e-3, atol=1e-3)
    assert tp.allclose(b.grad.float(), gb1.float(), rtol=1e-3, atol=1e-3)
