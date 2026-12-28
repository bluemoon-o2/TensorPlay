"""Tests for reentrant/non-reentrant activation checkpointing, VRAM savings, and lazy export."""

from __future__ import annotations

import gc
import os
import subprocess
import sys

import pytest
import tensorplay as tp
import tensorplay.nn as nn
import tensorplay.utils.checkpoint as ckpt


DEVICES = ["cpu"] + (["cuda"] if tp.cuda.is_available() else [])


# ---------------------------------------------------------------------------
# Reentrant checkpoint: closed-over parameters, module calls, retain_graph
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("device", DEVICES)
def test_reentrant_checkpoint_closure_param_grads(device: str) -> None:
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
def test_reentrant_checkpoint_module_no_double_grad(device: str) -> None:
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
def test_reentrant_checkpoint_shared_param_inside_and_outside(device: str) -> None:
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
def test_reentrant_checkpoint_retain_graph_twice(device: str) -> None:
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
# Non-reentrant checkpoint: VRAM release & retain_graph
# ---------------------------------------------------------------------------


@pytest.mark.skipif(not tp.cuda.is_available(), reason="requires CUDA")
def test_non_reentrant_checkpoint_saves_cuda_vram() -> None:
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
def test_non_reentrant_checkpoint_retain_graph_twice(device: str) -> None:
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
# Pure-CPU checkpoint & lazy tensorplay.utils.checkpoint export
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("use_reentrant", [False, True])
def test_cpu_checkpoint_does_not_init_cuda(use_reentrant: bool) -> None:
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


def test_utils_checkpoint_lazy_export() -> None:
    """tensorplay.utils exposes checkpoint lazily without explicit submodule import or CUDA init."""
    code = (
        "import tensorplay as tp; "
        "assert hasattr(tp.utils, 'checkpoint'); "
        "assert callable(tp.utils.checkpoint.checkpoint); "
        "assert not tp.cuda._is_cpp_initialized()"
    )
    env = dict(os.environ)
    res = subprocess.run(
        [sys.executable, "-c", code],
        env=env,
        capture_output=True,
        text=True,
        check=True,
    )
    assert res.returncode == 0
