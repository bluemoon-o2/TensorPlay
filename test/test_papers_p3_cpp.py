"""Regression tests for Phase 3 C++ / CUDA runtime, autograd, allocator, GEMM,
strided nested unbind, and Tensor.std/var compatibility fixes.
"""

from __future__ import annotations

import gc
import os
import subprocess
import sys
import time

import pytest

import tensorplay as tp
import tensorplay.nn as nn
import tensorplay.utils.checkpoint as ckpt


DEVICES = ["cpu"] + (["cuda"] if tp.cuda.is_available() else [])


# ---------------------------------------------------------------------------
# P0-08: Reentrant checkpoint preserves closed-over nn.Parameter gradients
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("device", DEVICES)
def test_p0_08_reentrant_checkpoint_closure_param_grads(device: str) -> None:
    tp.manual_seed(0)
    m1 = nn.Linear(16, 16).to(device)
    m2 = nn.Linear(16, 16).to(device)
    m1_ref = nn.Linear(16, 16).to(device)
    m2_ref = nn.Linear(16, 16).to(device)
    m1_ref.load_state_dict(m1.state_dict())
    m2_ref.load_state_dict(m2.state_dict())

    x_ref = tp.randn(2, 8, 16, device=device, requires_grad=True)
    y_ref = m2_ref(tp.relu(m1_ref(x_ref)))
    y_ref.pow(2).mean().backward()

    x = x_ref.detach().clone().requires_grad_(True)
    y = ckpt.checkpoint(lambda z: m2(tp.relu(m1(z))), x, use_reentrant=True)
    y.pow(2).mean().backward()

    assert x.grad is not None
    assert m1.weight.grad is not None and m1.bias.grad is not None
    assert m2.weight.grad is not None and m2.bias.grad is not None
    assert tp.allclose(x.grad, x_ref.grad, atol=1e-5, rtol=1e-5)
    assert tp.allclose(m1.weight.grad, m1_ref.weight.grad, atol=1e-5, rtol=1e-5)
    assert tp.allclose(m1.bias.grad, m1_ref.bias.grad, atol=1e-5, rtol=1e-5)
    assert tp.allclose(m2.weight.grad, m2_ref.weight.grad, atol=1e-5, rtol=1e-5)
    assert tp.allclose(m2.bias.grad, m2_ref.bias.grad, atol=1e-5, rtol=1e-5)


@pytest.mark.parametrize("device", DEVICES)
def test_p0_08_reentrant_checkpoint_module_no_double_grad(device: str) -> None:
    """Passing an nn.Module directly must accumulate param grads once, not twice."""
    tp.manual_seed(1)
    m = nn.Linear(12, 12).to(device)
    m_ref = nn.Linear(12, 12).to(device)
    m_ref.load_state_dict(m.state_dict())

    x_ref = tp.randn(3, 12, device=device, requires_grad=True)
    m_ref(x_ref).pow(2).mean().backward()

    x = x_ref.detach().clone().requires_grad_(True)
    ckpt.checkpoint(m, x, use_reentrant=True).pow(2).mean().backward()

    assert tp.allclose(x.grad, x_ref.grad, atol=1e-5, rtol=1e-5)
    assert tp.allclose(m.weight.grad, m_ref.weight.grad, atol=1e-5, rtol=1e-5)
    assert tp.allclose(m.bias.grad, m_ref.bias.grad, atol=1e-5, rtol=1e-5)


@pytest.mark.parametrize("device", DEVICES)
def test_p0_08_reentrant_checkpoint_shared_param_inside_and_outside(device: str) -> None:
    """Closed-over parameter used both inside and outside checkpoint accumulates both."""
    tp.manual_seed(2)
    m = nn.Linear(8, 8).to(device)
    m_ref = nn.Linear(8, 8).to(device)
    m_ref.load_state_dict(m.state_dict())

    x_ref = tp.randn(2, 8, device=device, requires_grad=True)
    (m_ref(x_ref) + m_ref(x_ref * 0.5)).pow(2).mean().backward()

    x = x_ref.detach().clone().requires_grad_(True)
    y = ckpt.checkpoint(lambda z: m(z), x, use_reentrant=True) + m(x * 0.5)
    y.pow(2).mean().backward()

    assert tp.allclose(x.grad, x_ref.grad, atol=1e-5, rtol=1e-5)
    assert tp.allclose(m.weight.grad, m_ref.weight.grad, atol=1e-5, rtol=1e-5)
    assert tp.allclose(m.bias.grad, m_ref.bias.grad, atol=1e-5, rtol=1e-5)


@pytest.mark.parametrize("device", DEVICES)
def test_p0_08_reentrant_checkpoint_retain_graph_twice(device: str) -> None:
    tp.manual_seed(3)
    m = nn.Linear(8, 8).to(device)
    x = tp.randn(2, 8, device=device, requires_grad=True)
    y = ckpt.checkpoint(lambda z: m(z), x, use_reentrant=True)
    loss = y.pow(2).mean()
    loss.backward(retain_graph=True)
    gx1 = x.grad.detach().clone()
    gw1 = m.weight.grad.detach().clone()
    loss.backward()
    assert tp.allclose(x.grad, gx1 * 2.0, atol=1e-5, rtol=1e-5)
    assert tp.allclose(m.weight.grad, gw1 * 2.0, atol=1e-5, rtol=1e-5)


# ---------------------------------------------------------------------------
# P1-26: Non-reentrant checkpoint releases CUDA activations immediately
# ---------------------------------------------------------------------------


@pytest.mark.skipif(not tp.cuda.is_available(), reason="requires CUDA")
def test_p1_26_non_reentrant_checkpoint_saves_cuda_vram() -> None:
    def _measure(mode: str) -> float:
        gc.collect()
        tp.cuda.synchronize()
        tp.cuda.empty_cache()
        tp.cuda.reset_peak_memory_stats()
        bs = nn.ModuleList(
            [
                nn.Sequential(nn.Linear(256, 1024), nn.SiLU(), nn.Linear(1024, 256))
                for _ in range(8)
            ]
        ).to("cuda")
        h = tp.randn(16, 128, 256, device="cuda", requires_grad=True)
        for b in bs:
            if mode == "none":
                h = h + b(h)
            else:
                h = h + ckpt.checkpoint(b, h, use_reentrant=(mode == "reentrant"))
        h.pow(2).mean().backward()
        tp.cuda.synchronize()
        peak_mb = tp.cuda.max_memory_allocated() / (1024.0 ** 2)
        del bs, h
        gc.collect()
        tp.cuda.empty_cache()
        return peak_mb

    peak_none = _measure("none")
    peak_non_reentrant = _measure("non_reentrant")
    peak_reentrant = _measure("reentrant")

    # Non-reentrant must save substantial VRAM vs uncheckpointed (at least 30%)
    # and stay in the same ballpark as reentrant checkpointing.
    assert peak_non_reentrant < peak_none * 0.70, (
        f"non-reentrant peak {peak_non_reentrant:.1f} MB did not save enough VRAM "
        f"vs uncheckpointed {peak_none:.1f} MB (reentrant={peak_reentrant:.1f} MB)"
    )


@pytest.mark.parametrize("device", DEVICES)
def test_p1_26_non_reentrant_checkpoint_retain_graph_twice(device: str) -> None:
    tp.manual_seed(4)
    m = nn.Sequential(nn.Linear(16, 32), nn.SiLU(), nn.Linear(32, 16)).to(device)
    x = tp.randn(4, 16, device=device, requires_grad=True)
    y = ckpt.checkpoint(m, x, use_reentrant=False)
    loss = y.pow(2).mean()
    loss.backward(retain_graph=True)
    gx1 = x.grad.detach().clone()
    gw1 = m[0].weight.grad.detach().clone()
    loss.backward()
    assert tp.allclose(x.grad, gx1 * 2.0, atol=1e-5, rtol=1e-5)
    assert tp.allclose(m[0].weight.grad, gw1 * 2.0, atol=1e-5, rtol=1e-5)


# ---------------------------------------------------------------------------
# P1-27: Pure-CPU checkpoint does not initialize CUDA context
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("use_reentrant", [False, True])
def test_p1_27_cpu_checkpoint_does_not_init_cuda(use_reentrant: bool) -> None:
    code = (
        "import tensorplay as tp, tensorplay.utils.checkpoint as ckpt\n"
        "before = tp.cuda._is_cpp_initialized()\n"
        "m = tp.nn.Linear(8, 8)\n"
        "x = tp.randn(2, 8, requires_grad=True)\n"
        f"y = ckpt.checkpoint(m, x, use_reentrant={use_reentrant}, preserve_rng_state=True)\n"
        "y.sum().backward()\n"
        "after = tp.cuda._is_cpp_initialized()\n"
        "assert before is False and after is False, (before, after)\n"
        "assert x.grad is not None and m.weight.grad is not None\n"
    )
    proc = subprocess.run(
        [sys.executable, "-c", code],
        capture_output=True,
        text=True,
        timeout=60,
    )
    assert proc.returncode == 0, proc.stderr


# ---------------------------------------------------------------------------
# P1-28: select / slice / diagonal backward (first-order & double-backward)
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("device", DEVICES)
def test_p1_28_select_slice_diagonal_backward_values_and_double_backward(device: str) -> None:
    tp.manual_seed(5)
    # 1. select first-order & second-order
    x = tp.randn(4, 6, 8, device=device, requires_grad=True)
    y = (x.select(1, 3) ** 3).sum()
    (gx,) = tp.autograd.grad(y, x, create_graph=True)
    expected_gx = tp.zeros_like(x)
    expected_gx[:, 3, :] = 3.0 * (x[:, 3, :].detach() ** 2)
    assert tp.allclose(gx, expected_gx, atol=1e-5, rtol=1e-5)
    (ggx,) = tp.autograd.grad(gx.sum(), x)
    expected_ggx = tp.zeros_like(x)
    expected_ggx[:, 3, :] = 6.0 * x[:, 3, :].detach()
    assert tp.allclose(ggx, expected_ggx, atol=1e-5, rtol=1e-5)

    # 2. slice first-order & second-order (negative dim, step > 1)
    xs = tp.randn(3, 10, device=device, requires_grad=True)
    ys = (xs[:, 1:9:2] ** 2).sum()
    (gxs,) = tp.autograd.grad(ys, xs, create_graph=True)
    expected_gxs = tp.zeros_like(xs)
    expected_gxs[:, 1:9:2] = 2.0 * xs[:, 1:9:2].detach()
    assert tp.allclose(gxs, expected_gxs, atol=1e-5, rtol=1e-5)
    (ggxs,) = tp.autograd.grad(gxs.sum(), xs)
    expected_ggxs = tp.zeros_like(xs)
    expected_ggxs[:, 1:9:2] = 2.0
    assert tp.allclose(ggxs, expected_ggxs, atol=1e-5, rtol=1e-5)

    # 2b. Full-dim identity slice + select (e.g. x[:, t] pattern in scan loops)
    xm = tp.randn(4, 6, 8, device=device, requires_grad=True)
    ym = (xm[:, 2] * 3.0).sum()
    ym.backward()
    expected_gxm = tp.zeros_like(xm)
    expected_gxm[:, 2] = 3.0
    assert tp.allclose(xm.grad, expected_gxm, atol=1e-5, rtol=1e-5)

    # 3. diagonal first-order & second-order
    xd = tp.randn(5, 6, device=device, requires_grad=True)
    yd = (xd.diagonal(offset=1, dim1=0, dim2=1) ** 2).sum()
    (gxd,) = tp.autograd.grad(yd, xd, create_graph=True)
    expected_gxd = tp.zeros_like(xd)
    for i in range(5):
        expected_gxd[i, i + 1] = 2.0 * xd[i, i + 1].detach()
    assert tp.allclose(gxd, expected_gxd, atol=1e-5, rtol=1e-5)
    (ggxd,) = tp.autograd.grad(gxd.sum(), xd)
    expected_ggxd = tp.zeros_like(xd)
    for i in range(5):
        expected_ggxd[i, i + 1] = 2.0
    assert tp.allclose(ggxd, expected_ggxd, atol=1e-5, rtol=1e-5)


# ---------------------------------------------------------------------------
# P1-29: DefaultCPUAllocator glibc threshold tuning keeps RSS bounded & fast
# ---------------------------------------------------------------------------


@pytest.mark.skipif(
    not sys.platform.startswith("linux") or not os.path.exists("/proc/self/status"),
    reason="Linux-only allocator check",
)
def test_p1_29_cpu_allocator_fast_medium_allocs_and_bounded_rss() -> None:
    def _rss_mib() -> float:
        with open("/proc/self/status", "r", encoding="utf-8") as fp:
            for line in fp:
                if line.startswith("VmRSS:"):
                    return int(line.split()[1]) / 1024.0
        return 0.0

    # Warmup and verify 1 MiB repeated allocations do not hit mmap/munmap storms.
    for _ in range(10):
        _ = tp.zeros((512, 512), dtype=tp.float32)
    t0 = time.perf_counter()
    for _ in range(200):
        _ = tp.zeros((512, 512), dtype=tp.float32)
    elapsed_ms = (time.perf_counter() - t0) * 1000.0
    assert elapsed_ms < 25.0, f"200x 1 MiB zeros took {elapsed_ms:.1f} ms"

    # Dynamic sizes still keep RSS bounded.
    gc.collect()
    before = _rss_mib()
    for i in range(400):
        buf = tp.ones((262144 + i * 256,), dtype=tp.float32)
        del buf
    gc.collect()
    after = _rss_mib()
    assert after - before < 80.0, f"RSS grew by {after - before:.1f} MiB"


# ---------------------------------------------------------------------------
# P2-07: Deferred cuBLASLt micro-autotuner eliminates dynamic-M cold spikes
# ---------------------------------------------------------------------------


@pytest.mark.skipif(not tp.cuda.is_available(), reason="requires CUDA")
def test_p2_07_dynamic_m_gemm_no_cold_autotune_spike() -> None:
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
    # Previously ~32 * 3ms = ~100ms+ with first-call event-timed autotuning.
    assert elapsed_ms < 50.0, f"32 unseen dynamic-M GEMMs took {elapsed_ms:.1f} ms"


# ---------------------------------------------------------------------------
# P1-23: Strided NestedTensor.unbind(0) on CPU & CUDA
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("device", DEVICES)
def test_p1_23_strided_nested_unbind(device: str) -> None:
    parts = [
        tp.randn(3, 8, device=device),
        tp.randn(5, 8, device=device),
        tp.randn(0, 8, device=device),
        tp.randn(2, 8, device=device),
    ]
    ns = tp.nested.nested_tensor(parts, layout=tp.strided)
    unbound = ns.unbind(0)
    assert len(unbound) == len(parts)
    for got, want in zip(unbound, parts):
        assert tuple(got.shape) == tuple(want.shape)
        assert got.device == want.device
        assert tp.allclose(got, want)

    # Negative dim wrapping to 0 is supported; non-zero dim raises RuntimeError.
    unbound_neg = ns.unbind(-3)
    assert len(unbound_neg) == len(parts)
    with pytest.raises(RuntimeError, match="dimension 0"):
        ns.unbind(1)
    with pytest.raises(IndexError):
        ns.unbind(3)

    # Inference mode hits NestedTensorCPU / NestedTensorCUDA dispatch directly.
    with tp.inference_mode():
        ns_inf = tp.nested.nested_tensor(
            [tp.ones(2, 4, device=device), tp.full((4, 4), 2.0, device=device)],
            layout=tp.strided,
        )
        u_inf = ns_inf.unbind(0)
        assert len(u_inf) == 2
        assert tuple(u_inf[0].shape) == (2, 4) and tp.allclose(u_inf[0], tp.ones(2, 4, device=device))
        assert tuple(u_inf[1].shape) == (4, 4) and tp.allclose(u_inf[1], tp.full((4, 4), 2.0, device=device))


# ---------------------------------------------------------------------------
# P2-11: Tensor.std and Tensor.var accept `unbiased` kwarg
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("device", DEVICES)
def test_p2_11_tensor_std_var_unbiased_kwarg(device: str) -> None:
    tp.manual_seed(6)
    x = tp.randn(3, 5, device=device, requires_grad=True)

    for method_name, fn in [("std", tp.std), ("var", tp.var)]:
        m = getattr(x, method_name)
        assert tp.allclose(m(unbiased=False), fn(x, unbiased=False))
        assert tp.allclose(m(unbiased=True), fn(x, unbiased=True))
        assert tp.allclose(
            m(dim=1, unbiased=False, keepdim=True),
            fn(x, dim=1, unbiased=False, keepdim=True),
        )
        assert tp.allclose(
            m(dim=1, unbiased=True, keepdim=True),
            fn(x, dim=1, unbiased=True, keepdim=True),
        )
        assert tp.allclose(
            m(1, unbiased=False, keepdim=True),
            fn(x, dim=1, unbiased=False, keepdim=True),
        )
        assert tp.allclose(
            m(dim=(0, 1), unbiased=False),
            fn(x, dim=(0, 1), unbiased=False),
        )
        assert tp.allclose(
            m(dim=None, unbiased=False, keepdim=True),
            fn(x, dim=None, unbiased=False, keepdim=True),
        )
        assert tp.allclose(
            m(dim=1, correction=0, keepdim=True),
            m(dim=1, unbiased=False, keepdim=True),
        )
        assert tp.allclose(
            m(dim=1, unbiased=None, keepdim=True),
            m(dim=1, correction=1, keepdim=True),
        )
        # Autograd flows through the unbiased path.
        out = m(dim=1, unbiased=False, keepdim=True)
        (g,) = tp.autograd.grad(out.sum(), x)
        assert g is not None and tuple(g.shape) == tuple(x.shape)

        # Specifying both unbiased and correction must raise TypeError.
        with pytest.raises(TypeError):
            m(dim=1, unbiased=False, correction=0)
        with pytest.raises(TypeError):
            m(unbiased=True, correction=1)
        # Non-bool unbiased must raise TypeError.
        with pytest.raises(TypeError):
            m(dim=1, unbiased=1)
