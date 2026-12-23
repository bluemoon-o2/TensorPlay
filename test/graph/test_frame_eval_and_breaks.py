"""Tests for PEP 523 native frame eval, PyDict_Watch guards, and multi-subgraph graph breaks."""

from __future__ import annotations

import gc
import sys

import numpy as np
import pytest

import tensorplay as tp
from tensorplay._C import _frame_eval as _fe
from tensorplay.graph import GraphCaptureError


_GLOBAL_SCALE = 2.0
_CHRONO_LOG: list[str] = []


def _global_scale_fn(x: tp.Tensor) -> tp.Tensor:
    return x * _GLOBAL_SCALE + 1.0


def _scalar_arg_fn(x: tp.Tensor, alpha: float) -> tp.Tensor:
    return x * alpha + 0.5


def _two_stage_break(x: tp.Tensor) -> tp.Tensor:
    y = (x * 2.0 + 1.0).relu()
    tp.compiler.graph_break("midpoint")
    return (y * 3.0 - 0.5).sin()


def _train_two_stage_break(
    x: tp.Tensor, w1: tp.Tensor, w2: tp.Tensor
) -> tp.Tensor:
    h = (x @ w1).relu()
    tp.compiler.graph_break("mid_layer")
    return (h @ w2).sin().sum()


def _opaque_observe_log(t: tp.Tensor) -> tp.Tensor:
    if not isinstance(t, tp.Tensor):
        raise TypeError("concrete tensor required")
    _CHRONO_LOG.append(f"opaque:{len(_CHRONO_LOG)}")
    return t * 10.0


def _interleaved_effects_and_break(x: tp.Tensor) -> tp.Tensor:
    _CHRONO_LOG.append("pre")
    y = x + 1.0
    _CHRONO_LOG.append("before_break")
    tp.compiler.graph_break()
    z = _opaque_observe_log(y)
    _CHRONO_LOG.append("post")
    return z + 2.0


def _numpy_roundtrip_break(x: tp.Tensor) -> tp.Tensor:
    y = (x * 2.0 + 1.0).relu()
    arr = np.sin(y.detach().cpu().numpy())
    z = tp.from_numpy(arr)
    return z * 3.0 + 2.0


class _TrainingSwitchModule(tp.nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.weight = tp.nn.Parameter(tp.ones(4, 4))

    def forward(self, x: tp.Tensor) -> tp.Tensor:
        if self.training:
            return x @ self.weight + 1.0
        return x @ self.weight - 1.0


# ---------------------------------------------------------------------------
# 1. PEP 523 Frame Evaluation Engine
# ---------------------------------------------------------------------------


def test_eval_frame_decorator_unwrapped_hits_and_zero_refleak():
    tp.compiler.reset()
    _fe.reset_stats()

    def fn(x: tp.Tensor) -> tp.Tensor:
        return x * 2.0 + 3.0

    decorated = tp.compiler.eval_frame(backend="stax")(fn)
    assert decorated is fn  # Original Python function object returned unwrapped

    x = tp.randn(8, 8)
    expected = x * 2.0 + 3.0
    out0 = fn(x)
    assert tp.allclose(out0, expected)

    gc.collect()
    rc_x = sys.getrefcount(x)
    rc_fn = sys.getrefcount(fn)

    hits_before = _fe.stats()["hits"]
    for _ in range(5000):
        out = fn(x)
    hits_after = _fe.stats()["hits"]
    assert tp.allclose(out, expected)
    del out
    gc.collect()

    assert hits_after - hits_before >= 5000
    assert sys.getrefcount(x) == rc_x
    assert sys.getrefcount(fn) == rc_fn
    tp.compiler.reset()


def test_eval_frame_context_manager_intercepts_nested_and_skips_non_tensor():
    tp.compiler.reset()
    _fe.reset_stats()

    def pure_py(a: int, b: int) -> int:
        return a + b

    def step_a(x: tp.Tensor) -> tp.Tensor:
        return x * 2.0 + 1.0

    def step_b(x: tp.Tensor) -> tp.Tensor:
        return x.sin() + 0.5

    x = tp.randn(4, 4)
    expected = step_b(step_a(x))

    with tp.compiler.eval_frame(backend="stax"):
        assert pure_py(3, 4) == 7
        y0 = step_b(step_a(x))
        assert tp.allclose(y0, expected)
        hits_before = _fe.stats()["hits"]
        for _ in range(20):
            y = step_b(step_a(x))
        hits_after = _fe.stats()["hits"]
        assert tp.allclose(y, expected)
        assert hits_after - hits_before >= 40

    tp.compiler.reset()


def test_eval_frame_sourceless_exec_function():
    tp.compiler.reset()
    _fe.reset_stats()

    ns: dict = {"tp": tp, "FACTOR": 4.0}
    exec("def dyn_kernel(x):\n    return (x * FACTOR + 1.0).relu()\n", ns)
    dyn_kernel = ns["dyn_kernel"]

    tp.compiler.eval_frame(backend="stax")(dyn_kernel)
    x = tp.randn(8, 8)
    assert tp.allclose(dyn_kernel(x), (x * 4.0 + 1.0).relu())

    hits_before = _fe.stats()["hits"]
    for _ in range(50):
        out = dyn_kernel(x)
    assert _fe.stats()["hits"] - hits_before >= 50
    assert tp.allclose(out, (x * 4.0 + 1.0).relu())

    # PyDict_Watch invalidates immediately when FACTOR mutates in exec namespace
    ns["FACTOR"] = 9.0
    assert tp.allclose(dyn_kernel(x), (x * 9.0 + 1.0).relu())
    tp.compiler.reset()


def test_disable_capture_bypasses_dispatcher_and_eval_frame():
    tp.compiler.reset()
    calls = 0

    def fn(x: tp.Tensor) -> tp.Tensor:
        nonlocal calls
        calls += 1
        return x + 1.0

    compiled = tp.compile(fn, backend="eager")
    x = tp.ones(4)
    assert tp.allclose(compiled(x), x + 1.0)
    calls_after_compile = calls
    assert tp.allclose(compiled(x), x + 1.0)
    assert calls == calls_after_compile  # steady-state hit

    with tp.compiler.disable_capture():
        assert tp.allclose(compiled(x), x + 1.0)
    assert calls == calls_after_compile + 1  # bypassed into eager fn
    tp.compiler.reset()


# ---------------------------------------------------------------------------
# 2. Fine-Grained C++ Guards (PyDict_Watch, Closure, Scalar, Module.training)
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("backend", ["eager", "stax"])
def test_global_dict_watch_invalidates_and_recompiles(backend):
    global _GLOBAL_SCALE
    tp.compiler.reset()
    _GLOBAL_SCALE = 2.0

    compiled = tp.compile(_global_scale_fn, backend=backend)
    x = tp.tensor([1.0, 2.0, 3.0])
    assert tp.allclose(compiled(x), x * 2.0 + 1.0)
    assert tp.allclose(compiled(x), x * 2.0 + 1.0)

    _GLOBAL_SCALE = 5.0
    assert tp.allclose(compiled(x), x * 5.0 + 1.0)
    assert tp.allclose(compiled(x), x * 5.0 + 1.0)
    _GLOBAL_SCALE = 2.0
    tp.compiler.reset()


@pytest.mark.parametrize("backend", ["eager", "stax"])
def test_closure_scalar_guard_invalidates_and_recompiles(backend):
    tp.compiler.reset()
    mult = 3.0

    def fn(x: tp.Tensor) -> tp.Tensor:
        return x * mult + 2.0

    compiled = tp.compile(fn, backend=backend)
    x = tp.tensor([1.0, 2.0, 3.0])
    assert tp.allclose(compiled(x), x * 3.0 + 2.0)

    mult = 7.0
    assert tp.allclose(compiled(x), x * 7.0 + 2.0)
    tp.compiler.reset()


@pytest.mark.parametrize("backend", ["eager", "stax"])
def test_scalar_arg_and_module_training_guards(backend):
    tp.compiler.reset()
    compiled = tp.compile(_scalar_arg_fn, backend=backend)
    x = tp.tensor([1.0, 2.0, 3.0])
    assert tp.allclose(compiled(x, 2.0), x * 2.0 + 0.5)
    assert tp.allclose(compiled(x, 5.0), x * 5.0 + 0.5)
    assert tp.allclose(compiled(x, 2.0), x * 2.0 + 0.5)

    mod = _TrainingSwitchModule()
    mod.train()
    cmod = tp.compile(mod, backend=backend)
    inp = tp.ones(2, 4)
    assert tp.allclose(cmod(inp), inp @ mod.weight + 1.0)
    mod.eval()
    assert tp.allclose(cmod(inp), inp @ mod.weight - 1.0)
    mod.train()
    assert tp.allclose(cmod(inp), inp @ mod.weight + 1.0)
    tp.compiler.reset()


# ---------------------------------------------------------------------------
# 3. Multi-Subgraph Graph Breaks, Interleaved Effects, Fullgraph, Autograd
# ---------------------------------------------------------------------------


def test_graph_break_eager_noop_and_fullgraph_rejection():
    # Eager no-op
    assert tp.compiler.graph_break("eager_noop") is None

    x = tp.randn(4, 4)
    compiled_fg = tp.compile(_two_stage_break, backend="stax", fullgraph=True)
    with pytest.raises(GraphCaptureError, match="fullgraph=True"):
        compiled_fg(x)

    compiled_np_fg = tp.compile(_numpy_roundtrip_break, backend="stax", fullgraph=True)
    with pytest.raises(GraphCaptureError, match="fullgraph=True"):
        compiled_np_fg(x)


@pytest.mark.parametrize("backend", ["eager", "stax"])
def test_multi_subgraph_graph_break_partitions_and_fuses(backend):
    tp.compiler.reset()
    compiled = tp.compile(_two_stage_break, backend=backend, fullgraph=False)

    for _ in range(3):
        x = tp.randn(8, 8)
        actual = compiled(x)
        expected = _two_stage_break(x)
        assert tp.allclose(actual, expected, atol=1e-5, rtol=1e-5)

    # Verify the runner actually split into 2 independent compiled subgraphs
    inner = getattr(compiled, "_tensorplay_dispatcher", compiled)
    artifact = next(iter(inner._tensorplay_cache.values()))
    assert getattr(artifact, "_tensorplay_segmented", False) is True
    assert len(artifact.subgraphs) == 2
    assert artifact.break_count == 1
    tp.compiler.reset()


@pytest.mark.parametrize("backend", ["eager", "stax"])
def test_exact_chronological_interleaved_side_effects_across_break(backend):
    tp.compiler.reset()
    compiled = tp.compile(_interleaved_effects_and_break, backend=backend)

    for vals in ([1.0, 2.0, 3.0], [4.0, 5.0, 6.0], [-1.0, 0.0, 2.0]):
        _CHRONO_LOG.clear()
        x = tp.tensor(vals)
        out = compiled(x)
        expected = (x + 1.0) * 10.0 + 2.0
        assert tp.allclose(out, expected)
        # Opaque call MUST see exactly 2 entries ("pre", "before_break") before "post"!
        assert _CHRONO_LOG == ["pre", "before_break", "opaque:2", "post"]
    tp.compiler.reset()


@pytest.mark.parametrize("backend", ["eager", "stax"])
def test_numpy_roundtrip_multi_subgraph_break(backend):
    tp.compiler.reset()
    compiled = tp.compile(_numpy_roundtrip_break, backend=backend)
    for _ in range(3):
        x = tp.randn(4, 4)
        actual = compiled(x)
        expected = _numpy_roundtrip_break(x)
        assert tp.allclose(actual, expected, atol=1e-5, rtol=1e-5)

    inner = getattr(compiled, "_tensorplay_dispatcher", compiled)
    artifact = next(iter(inner._tensorplay_cache.values()))
    assert getattr(artifact, "_tensorplay_segmented", False) is True
    assert len(artifact.subgraphs) == 2
    tp.compiler.reset()


@pytest.mark.parametrize("backend", ["eager", "stax"])
def test_autograd_training_across_graph_break_cpu(backend):
    tp.compiler.reset()
    compiled = tp.compile(_train_two_stage_break, backend=backend)

    for step in range(3):
        x_ref = tp.randn(6, 8, requires_grad=True)
        w1_ref = tp.randn(8, 10, requires_grad=True)
        w2_ref = tp.randn(10, 4, requires_grad=True)

        x_cmp = x_ref.detach().clone().requires_grad_(True)
        w1_cmp = w1_ref.detach().clone().requires_grad_(True)
        w2_cmp = w2_ref.detach().clone().requires_grad_(True)

        loss_ref = _train_two_stage_break(x_ref, w1_ref, w2_ref)
        loss_ref.backward()

        loss_cmp = compiled(x_cmp, w1_cmp, w2_cmp)
        loss_cmp.backward()

        assert tp.allclose(loss_cmp, loss_ref, atol=1e-4, rtol=1e-4), f"step {step} loss mismatch"
        assert tp.allclose(x_cmp.grad, x_ref.grad, atol=1e-4, rtol=1e-4), f"step {step} x.grad mismatch"
        assert tp.allclose(w1_cmp.grad, w1_ref.grad, atol=1e-4, rtol=1e-4), f"step {step} w1.grad mismatch"
        assert tp.allclose(w2_cmp.grad, w2_ref.grad, atol=1e-4, rtol=1e-4), f"step {step} w2.grad mismatch"
    tp.compiler.reset()


@pytest.mark.skipif(not tp.cuda.is_available(), reason="CUDA required")
def test_autograd_training_across_graph_break_cuda():
    tp.compiler.reset()
    compiled = tp.compile(_train_two_stage_break, backend="stax")

    for step in range(3):
        x_ref = tp.randn(16, 32, device="cuda", requires_grad=True)
        w1_ref = tp.randn(32, 64, device="cuda", requires_grad=True)
        w2_ref = tp.randn(64, 16, device="cuda", requires_grad=True)

        x_cmp = x_ref.detach().clone().requires_grad_(True)
        w1_cmp = w1_ref.detach().clone().requires_grad_(True)
        w2_cmp = w2_ref.detach().clone().requires_grad_(True)

        loss_ref = _train_two_stage_break(x_ref, w1_ref, w2_ref)
        loss_ref.backward()

        loss_cmp = compiled(x_cmp, w1_cmp, w2_cmp)
        loss_cmp.backward()

        assert tp.allclose(loss_cmp, loss_ref, atol=1e-3, rtol=1e-3), f"step {step} loss mismatch"
        assert tp.allclose(x_cmp.grad, x_ref.grad, atol=1e-3, rtol=1e-3), f"step {step} x.grad mismatch"
        assert tp.allclose(w1_cmp.grad, w1_ref.grad, atol=1e-3, rtol=1e-3), f"step {step} w1.grad mismatch"
        assert tp.allclose(w2_cmp.grad, w2_ref.grad, atol=1e-3, rtol=1e-3), f"step {step} w2.grad mismatch"
    tp.compiler.reset()


def test_sourceless_exec_with_graph_break():
    tp.compiler.reset()
    ns: dict = {"tp": tp}
    exec(
        "def exec_break(x):\n"
        "    y = x * 2.0 + 1.0\n"
        "    tp.compiler.graph_break()\n"
        "    return y * 3.0 - 2.0\n",
        ns,
    )
    compiled = tp.compile(ns["exec_break"], backend="stax")
    x = tp.randn(8, 8)
    assert tp.allclose(compiled(x), (x * 2.0 + 1.0) * 3.0 - 2.0, atol=1e-5, rtol=1e-5)
    inner = getattr(compiled, "_tensorplay_dispatcher", compiled)
    artifact = next(iter(inner._tensorplay_cache.values()))
    assert getattr(artifact, "_tensorplay_segmented", False) is True
    assert len(artifact.subgraphs) == 2
    tp.compiler.reset()
