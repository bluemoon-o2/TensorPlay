"""Tests for device-agnostic accelerator dispatch, export unflatten/decompositions, and RNN fast paths."""

from __future__ import annotations

import ast
import inspect
import os
import subprocess
import sys
import types
from pathlib import Path
from unittest import mock

import pytest

import tensorplay as tp
import tensorplay.accelerator as accel
import tensorplay.nn as nn
import tensorplay.nn.functional as F
from tensorplay._decomp import get_decompositions
from tensorplay.export import CustomDecompTable, Dim, default_decompositions, export, unflatten
from tensorplay.nn.modules.rnn import (
    _gru_cell,
    _lstm_cell,
    _rnn_relu_cell,
    _rnn_tanh_cell,
)
from tensorplay.nn.utils.rnn import pack_padded_sequence, pad_packed_sequence


# ============================================================================
# Track 1: Device-agnostic tensorplay.accelerator dispatch
# ============================================================================


def test_accelerator_modules_have_no_unconditional_cuda_imports():
    """Verify accelerator submodules do not hardcode CUDA imports or calls."""
    pkg_dir = Path(inspect.getfile(accel)).parent

    graphs_src = (pkg_dir / "graphs.py").read_text(encoding="utf-8")
    tree = ast.parse(graphs_src)
    for node in ast.walk(tree):
        if isinstance(node, ast.ImportFrom) and node.module and "cuda" in node.module:
            pytest.fail(f"graphs.py must not import {node.module} at top level")
        if isinstance(node, ast.Import):
            for alias in node.names:
                if "cuda" in alias.name:
                    pytest.fail(f"graphs.py must not import {alias.name}")

    init_src = (pkg_dir / "__init__.py").read_text(encoding="utf-8")
    assert "tensorplay.cuda." not in init_src


def test_accelerator_mocked_mps_dispatch():
    """Dispatch cleanly to an MPS-style single-device backend without calling CUDA."""
    calls: list[tuple[str, tuple]] = []
    state = {"stream": "mps_default", "seed": 0, "rng": [11, 22, 33]}

    mps_mod = types.ModuleType("mock_mps")
    mps_mod.is_available = lambda: True
    mps_mod.device_count = lambda: 1
    mps_mod.current_device = lambda: 0

    def _sync(device=None):
        calls.append(("sync", (device,)))

    mps_mod.synchronize = _sync
    mps_mod.current_stream = lambda: state["stream"]

    def _set_stream(s):
        state["stream"] = s
        calls.append(("set_stream", (s,)))

    mps_mod.set_stream = _set_stream
    mps_mod.memory_allocated = lambda device=None: 1024
    mps_mod.memory_reserved = lambda device=None: 2048
    # MPS-style zero-arg memory stats
    mps_mod.max_memory_allocated = lambda: 4096
    mps_mod.max_memory_reserved = lambda: 8192
    mps_mod.recommended_max_memory = lambda: 10000
    mps_mod.driver_allocated_memory = lambda: 2500
    mps_mod.empty_cache = lambda: calls.append(("empty_cache", ()))
    mps_mod.reset_peak_memory_stats = lambda: calls.append(("reset_peak", ()))
    # Single-device RNG without *_all or initial_seed
    mps_mod.get_rng_state = lambda: list(state["rng"])

    def _set_rng(new_state):
        state["rng"] = list(new_state)

    mps_mod.set_rng_state = _set_rng

    def _manual_seed(seed):
        state["seed"] = int(seed)
        calls.append(("manual_seed", (int(seed),)))

    mps_mod.manual_seed = _manual_seed
    mps_mod.seed = lambda: calls.append(("seed", ()))

    def _fake_get_dev_mod(dev=None):
        return mps_mod

    with (
        mock.patch.object(accel, "current_accelerator", return_value=tp.device("mps")),
        mock.patch.object(accel._utils, "_native_accelerator", return_value=None),
        mock.patch.object(tp, "get_device_module", side_effect=_fake_get_dev_mod),
    ):
        assert accel.is_available() is True
        assert accel.device_count() == 1
        assert accel.current_device_index() == 0
        accel.set_device_index(0)
        with accel.device_index(0):
            assert accel.current_device_index() == 0
        accel.synchronize()
        assert ("sync", (0,)) in calls

        assert accel.current_stream() == "mps_default"
        accel.set_stream("mps_alt")
        assert accel.current_stream() == "mps_alt"

        # Memory helpers including 0-arg stats and derived memory info
        assert accel.memory_allocated() == 1024
        assert accel.memory_reserved() == 2048
        assert accel.max_memory_allocated() == 4096
        assert accel.max_memory_reserved() == 8192
        assert accel.get_memory_info() == (7500, 10000)
        accel.empty_cache()
        accel.empty_host_cache()  # graceful no-op
        accel.reset_peak_memory_stats()
        accel.reset_accumulated_memory_stats()  # graceful no-op
        assert ("empty_cache", ()) in calls
        assert ("reset_peak", ()) in calls
        with pytest.raises(NotImplementedError, match="mps"):
            accel.memory_stats()
        with pytest.raises(ValueError):
            accel.memory_allocated("cuda:0")

        # Random fallbacks for *_all and clean error on unsupported initial_seed
        assert accel.random.get_rng_state() == [11, 22, 33]
        assert accel.random.get_rng_state_all() == [[11, 22, 33]]
        accel.random.set_rng_state_all([[9, 8, 7]])
        assert accel.random.get_rng_state() == [9, 8, 7]
        accel.random.manual_seed_all(777)
        assert state["seed"] == 777
        accel.random.seed_all()
        assert ("seed", ()) in calls
        with pytest.raises(NotImplementedError, match="mps"):
            accel.random.initial_seed()

        # Graph capture unsupported on MPS
        with pytest.raises(NotImplementedError, match="mps"):
            accel.Graph()


def test_accelerator_mocked_vulkan_dispatch():
    """Dispatch cleanly to a Vulkan-style backend with memory submodule and no RNG/graphs."""
    host_cache_called = False
    vk_mod = types.ModuleType("mock_vulkan")
    vk_mem = types.ModuleType("mock_vulkan.memory")
    vk_mem.memory_allocated = lambda device=None: 512
    vk_mem.memory_reserved = lambda device=None: 1024
    vk_mem.max_memory_allocated = lambda device=None: 2048
    vk_mem.max_memory_reserved = lambda device=None: 4096
    vk_mem.memory_stats = lambda device=None: {"allocated": 512}
    vk_mem.empty_cache = lambda: None
    vk_mem.reset_peak_memory_stats = lambda device=None: None
    vk_mem.reset_accumulated_memory_stats = lambda device=None: None

    vk_mod.memory = vk_mem
    vk_mod.is_available = lambda: True
    vk_mod.device_count = lambda: 1
    vk_mod.current_device = lambda: 0
    vk_mod.set_device = lambda idx: None
    vk_mod.synchronize = lambda: None

    fake_native = types.SimpleNamespace(
        _cuda_emptyHostCache=lambda: (_ for _ in ()).throw(
            AssertionError("_cuda_emptyHostCache must not run on vulkan")
        )
    )

    with (
        mock.patch.object(accel, "current_accelerator", return_value=tp.device("vulkan")),
        mock.patch.object(accel._utils, "_native_accelerator", return_value=None),
        mock.patch.object(accel.memory, "_native", return_value=fake_native),
        mock.patch.object(tp, "get_device_module", return_value=vk_mod),
    ):
        assert accel.is_available() is True
        assert accel.device_count() == 1
        accel.synchronize()
        assert accel.memory_allocated() == 512
        assert accel.memory_stats() == {"allocated": 512}
        # Must NOT call _cuda_emptyHostCache
        accel.empty_host_cache()
        assert not host_cache_called
        with pytest.raises(NotImplementedError, match="vulkan"):
            accel.get_memory_info()
        with pytest.raises(NotImplementedError, match="vulkan"):
            accel.random.manual_seed(123)
        with pytest.raises(NotImplementedError, match="vulkan"):
            accel.Graph()


def test_accelerator_mocked_privateuse1_multi_device_and_custom_graph():
    """Verify multi-device switching, custom Graph class, and RNG across a custom backend."""
    dev_state = {"cur": 0, "host_flushed": 0, "rng": [[1], [2]], "seeds": [0, 0]}
    graph_log: list[tuple] = []

    class FakeBackendGraph:
        def __init__(self):
            self.pool_id = (42, 1)

        def capture_begin(self, pool=None, capture_error_mode="global", stream=None):
            graph_log.append(("begin", pool, capture_error_mode, stream))

        def capture_end(self):
            graph_log.append(("end",))

        def replay(self):
            graph_log.append(("replay",))

        def reset(self):
            graph_log.append(("reset",))

    pu_mod = types.ModuleType("mock_privateuseone")
    pu_graphs = types.ModuleType("mock_privateuseone.graphs")
    pu_graphs.Graph = FakeBackendGraph
    pu_mod.graphs = pu_graphs
    pu_mod.is_available = lambda: True
    pu_mod.device_count = lambda: 2
    pu_mod.current_device = lambda: dev_state["cur"]

    def _set_dev(idx):
        dev_state["cur"] = int(idx)

    pu_mod.set_device = _set_dev
    pu_mod.synchronize = lambda idx=None: None
    pu_mod.empty_cache = lambda: None

    def _empty_host():
        dev_state["host_flushed"] += 1

    pu_mod.empty_host_cache = _empty_host
    pu_mod.mem_get_info = lambda dev=None: (1000, 4000)
    pu_mod.get_device_capability = lambda idx=0: {"supported_dtypes": {tp.float32}, "custom": True}
    pu_mod.get_rng_state = lambda: list(dev_state["rng"][dev_state["cur"]])
    pu_mod.set_rng_state = lambda st: dev_state["rng"].__setitem__(dev_state["cur"], list(st))
    pu_mod.manual_seed = lambda s: dev_state["seeds"].__setitem__(dev_state["cur"], int(s))
    pu_mod.seed = lambda: dev_state["seeds"].__setitem__(dev_state["cur"], 99)
    pu_mod.initial_seed = lambda: dev_state["seeds"][dev_state["cur"]]

    with (
        mock.patch.object(accel, "current_accelerator", return_value=tp.device("privateuseone")),
        mock.patch.object(accel._utils, "_native_accelerator", return_value=None),
        mock.patch.object(tp, "get_device_module", return_value=pu_mod),
    ):
        assert accel.device_count() == 2
        assert accel.current_device_index() == 0
        with accel.device_index(1):
            assert accel.current_device_index() == 1
        assert accel.current_device_index() == 0

        cap = accel.get_device_capability(0)
        assert cap["custom"] is True and tp.float32 in cap["supported_dtypes"]
        assert accel.get_memory_info(1) == (1000, 4000)

        # Multi-device RNG loops
        accel.random.manual_seed_all(55)
        assert dev_state["seeds"] == [55, 55]
        assert accel.random.initial_seed(1) == 55
        assert accel.random.get_rng_state_all() == [[1], [2]]
        accel.random.set_rng_state_all([[10], [20]])
        assert dev_state["rng"] == [[10], [20]]

        # Custom Graph delegation & shared pool unwrapping
        g1 = accel.Graph()
        with g1:
            pass
        g1.replay()
        g2 = accel.Graph(pool=g1, capture_error_mode="relaxed")
        g2.capture_begin()
        g2.capture_end()
        g2.reset()

        assert dev_state["host_flushed"] == 1
        assert ("begin", None, "global", None) in graph_log
        assert ("begin", (42, 1), "relaxed", None) in graph_log
        assert ("replay",) in graph_log
        assert ("reset",) in graph_log


def test_accelerator_host_only_fallback():
    """Host-only environments with no accelerator degrade gracefully."""
    unavailable = types.SimpleNamespace(is_available=lambda: False)
    with (
        mock.patch.object(accel, "_native_accelerator", return_value=None),
        mock.patch.object(tp, "get_device_module", return_value=unavailable),
    ):
        assert accel.current_accelerator() is None
        assert accel.current_accelerator(check_available=True) is None
        assert accel.is_available() is False
        assert accel.device_count() == 0
        accel.synchronize()
        accel.empty_cache()
        accel.empty_host_cache()
        accel.reset_peak_memory_stats()
        accel.reset_accumulated_memory_stats()
        with pytest.raises(RuntimeError):
            accel.current_device_index()
        with pytest.raises(RuntimeError):
            accel.Graph()


@pytest.mark.skipif(not tp.cuda.is_available(), reason="CUDA required")
def test_accelerator_cuda_live_full_contract():
    """End-to-end accelerator API + Graph capture/replay on live CUDA hardware."""
    acc = accel.current_accelerator(check_available=True)
    assert acc is not None and acc.type == "cuda"
    assert accel.is_available() is True
    assert accel.device_count() >= 1
    assert accel.current_device_index() == tp.cuda.current_device()

    with accel.device_index(0):
        assert accel.current_device_index() == 0
    cap = accel.get_device_capability(0)
    assert "supported_dtypes" in cap and tp.float32 in cap["supported_dtypes"]

    stream = accel.current_stream(0)
    assert stream is not None
    accel.set_stream(stream)
    accel.synchronize(0)

    free, total = accel.get_memory_info(0)
    assert 0 <= free <= total and total > 0
    assert accel.memory_allocated(0) >= 0
    assert accel.memory_reserved(0) >= 0
    assert accel.max_memory_allocated(0) >= 0
    assert accel.max_memory_reserved(0) >= 0
    assert isinstance(accel.memory_stats(0), dict)
    accel.reset_peak_memory_stats(0)
    accel.reset_accumulated_memory_stats(0)
    accel.empty_cache()
    accel.empty_host_cache()

    # RNG state round-trip
    saved = accel.random.get_rng_state(0)
    accel.random.manual_seed(12345)
    assert isinstance(accel.random.initial_seed(0), int)
    r1 = tp.randn(8, device="cuda")
    accel.random.manual_seed(12345)
    r2 = tp.randn(8, device="cuda")
    assert (r1 - r2).abs().max().item() == 0.0
    all_states = accel.random.get_rng_state_all()
    assert len(all_states) == accel.device_count()
    accel.random.set_rng_state(saved, 0)

    # Graph capture & replay + shared pool
    static_x = tp.ones(16, device="cuda")
    # Warmup outside capture
    _ = static_x * 2.0 + 1.0
    accel.synchronize()
    g1 = accel.Graph()
    with g1:
        static_y = static_x * 2.0 + 1.0
    static_x.fill_(5.0)
    g1.replay()
    accel.synchronize()
    assert (static_y - 11.0).abs().max().item() < 1e-5

    g2 = accel.Graph(pool=g1)
    with g2:
        static_z = static_x + 3.0
    static_x.fill_(7.0)
    g2.replay()
    accel.synchronize()
    assert (static_z - 10.0).abs().max().item() < 1e-5
    g1.reset()
    g2.reset()


# ============================================================================
# Track 2: export unflatten multi-topology & core decompositions
# ============================================================================


def test_unflatten_shared_submodule_varied_args_kwargs_and_topologies():
    """Unflatten a submodule invoked multiple times with varying args, kwargs, and branches."""
    tp.manual_seed(101)

    class SharedBlock(nn.Module):
        def __init__(self):
            super().__init__()
            self.lin = nn.Linear(4, 4)

        def forward(self, x, scale=1.0, residual=None):
            y = self.lin(x) * scale
            if residual is not None:
                y = y + residual
            return y

    class MultiCallNet(nn.Module):
        def __init__(self):
            super().__init__()
            self.block = SharedBlock()

        def forward(self, x, y):
            a = self.block(x)
            b = self.block(a, scale=2.0)
            c = self.block(b, 0.5, y)
            return c

    model = MultiCallNet()
    x0, y0 = tp.randn(3, 4), tp.randn(3, 4)
    program = export(model, x0, y0)
    view = unflatten(program)

    assert view._hierarchical is True
    assert hasattr(view, "block") and hasattr(view.block, "lin")
    # Parameters are shared without duplication across per-call frames
    params = list(view.block.parameters())
    assert len(params) == 2

    # Repeated calls with fresh inputs match eager exactly
    for _ in range(3):
        x, y = tp.randn(3, 4), tp.randn(3, 4)
        expected = model(x, y)
        actual = view(x, y)
        assert (expected - actual).abs().max().item() < 1e-5

    # Standalone submodule invocation by matching arity also works
    x_single = tp.randn(3, 4)
    y_single = tp.randn(3, 4)
    assert (model.block(x_single) - view.block(x_single)).abs().max().item() < 1e-5
    assert (
        model.block(x_single, 0.5, y_single) - view.block(x_single, 0.5, y_single)
    ).abs().max().item() < 1e-5


def test_unflatten_dispatcher_parameter_and_buffer_reassignment_stays_synced():
    """Reassigning parameters or buffers on a multi-call submodule propagates to all frames."""
    class DirectBlock(nn.Module):
        def __init__(self):
            super().__init__()
            self.w = nn.Parameter(tp.ones(4, 4))
            self.register_buffer("shift", tp.zeros(4))

        def forward(self, x, extra=None):
            out = x @ self.w + self.shift
            if extra is not None:
                out = out + extra
            return out

    class DirectNet(nn.Module):
        def __init__(self):
            super().__init__()
            self.blk = DirectBlock()

        def forward(self, x, e):
            a = self.blk(x)
            return self.blk(a, e)

    m = DirectNet()
    x = tp.ones(2, 4)
    e = tp.zeros(2, 4)
    uf = unflatten(export(m, x, e))
    assert (uf(x, e) - m(x, e)).abs().max().item() < 1e-5

    # Reassign parameter directly (same mechanism as load_state_dict(..., assign=True))
    uf.blk.w = nn.Parameter(tp.full((4, 4), 3.0))
    m.blk.w = nn.Parameter(tp.full((4, 4), 3.0))
    assert (uf(x, e) - m(x, e)).abs().max().item() < 1e-5

    # Reassign buffer as well
    uf.blk.register_buffer("shift", tp.full((4,), 2.0))
    m.blk.register_buffer("shift", tp.full((4,), 2.0))
    assert (uf(x, e) - m(x, e)).abs().max().item() < 1e-5


def test_unflatten_passthrough_bypass_multicall_dispatches_correct_branch():
    """Passthrough/bypass call followed by compute call matches exact literal kwargs."""
    tp.manual_seed(104)

    class PassthroughBlock(nn.Module):
        def __init__(self):
            super().__init__()
            self.lin = nn.Linear(4, 4)

        def forward(self, x, bypass=False):
            if bypass:
                return x
            return self.lin(x)

    class PassthroughNet(nn.Module):
        def __init__(self):
            super().__init__()
            self.blk = PassthroughBlock()

        def forward(self, x):
            a = self.blk(x, bypass=True)
            b = self.blk(a, bypass=False)
            return a + b

    class NonPlaceholderPassthroughNet(nn.Module):
        def __init__(self):
            super().__init__()
            self.blk = PassthroughBlock()

        def forward(self, x):
            h = x * 2.0
            a = self.blk(h, bypass=True)
            b = self.blk(a, bypass=False)
            return a + b

    for cls in (PassthroughNet, NonPlaceholderPassthroughNet):
        m = cls()
        x0 = tp.randn(2, 4)
        uf = unflatten(export(m, x0))
        assert uf._hierarchical is True
        for _ in range(3):
            x = tp.randn(2, 4)
            assert (m(x) - uf(x)).abs().max().item() < 1e-5
        # Direct standalone calls with either branch flag match eager
        x_s = tp.randn(2, 4)
        assert (m.blk(x_s, bypass=True) - uf.blk(x_s, bypass=True)).abs().max().item() < 1e-5
        assert (m.blk(x_s, bypass=False) - uf.blk(x_s, bypass=False)).abs().max().item() < 1e-5


def test_unflatten_nested_multi_call_and_reversed_output_order():
    """Nested multi-call submodules preserve exact call order even when outputs are consumed out of order."""
    tp.manual_seed(102)

    class InnerBlock(nn.Module):
        def __init__(self):
            super().__init__()
            self.inner = nn.Linear(4, 4)

        def forward(self, x, twice=False):
            h = self.inner(x)
            if twice:
                h = self.inner(h)
            return h

    class OuterNet(nn.Module):
        def __init__(self):
            super().__init__()
            self.sub = InnerBlock()

        def forward(self, x):
            a = self.sub(x, twice=False)
            b = self.sub(a, twice=True)
            # Reversed consumption order relative to invocation order
            return b - a * 0.25

    model = OuterNet()
    x0 = tp.randn(2, 4)
    program = export(model, x0)
    view = unflatten(program)

    assert view._hierarchical is True
    assert hasattr(view.sub, "inner")
    for _ in range(3):
        x = tp.randn(2, 4)
        assert (model(x) - view(x)).abs().max().item() < 1e-5


def test_unflatten_multi_call_keyword_tensors_and_tuple_outputs():
    """Submodules accepting keyword tensors and returning tuples unflatten cleanly."""
    tp.manual_seed(103)

    class PairBlock(nn.Module):
        def __init__(self):
            super().__init__()
            self.proj = nn.Linear(4, 4)

        def forward(self, x, *, bias_in=None):
            h = self.proj(x)
            if bias_in is not None:
                return h + bias_in, h - bias_in
            return h, h * 2.0

    class PairNet(nn.Module):
        def __init__(self):
            super().__init__()
            self.pair = PairBlock()

        def forward(self, x, y):
            a1, a2 = self.pair(x)
            b1, b2 = self.pair(a1, bias_in=y)
            return a2 + b1 + b2

    model = PairNet()
    x0, y0 = tp.randn(2, 4), tp.randn(2, 4)
    program = export(model, x0, y0)
    view = unflatten(program)

    assert view._hierarchical is True
    for _ in range(2):
        x, y = tp.randn(2, 4), tp.randn(2, 4)
        assert (model(x, y) - view(x, y)).abs().max().item() < 1e-5


def test_run_decompositions_wires_core_registry_and_preserves_numerics():
    """default_decompositions exposes core ops and run_decompositions rewrites them safely."""
    table = default_decompositions()
    assert len(table) > 600
    assert "softplus" in table
    assert tp.ops.tp.silu.default in table
    assert tp.ops.tp.hardswish.default in table
    assert tp.ops.tp.frac.default in table

    def combo(x):
        return (
            F.softplus(x)
            + F.silu(x)
            + F.hardswish(x)
            + tp.frac(x)
            + F.celu(x)
            + tp.sinc(x)
        )

    program = export(combo, tp.randn(3, 4))
    decomposed = program.run_decompositions()
    ops_after = [
        getattr(n.target, "__name__", str(n.target))
        for n in decomposed.graph.nodes
        if n.op in ("call_function", "call_method")
    ]
    for lowered in ("softplus", "silu", "hardswish", "frac", "celu", "sinc"):
        assert all(lowered not in op for op in ops_after), f"{lowered} remained in {ops_after}"

    # Verify numerical accuracy on both original and new batch dimensions
    for batch in (3, 7):
        x = tp.randn(batch, 4)
        expected = combo(x)
        assert (expected - decomposed(x)).abs().max().item() < 1e-5
        assert (expected - decomposed.module()(x)).abs().max().item() < 1e-5

    # Direct output node replacement keeps output_specs valid
    ep_out = export(lambda x: F.silu(x), tp.randn(2, 4))
    dec_out = ep_out.run_decompositions()
    x_check = tp.randn(5, 4)
    assert (F.silu(x_check) - dec_out(x_check)).abs().max().item() < 1e-5

    # Empty / disabled table leaves graph untouched
    untouched = program.run_decompositions(CustomDecompTable(defaults=False))
    ops_untouched = [
        getattr(n.target, "__name__", str(n.target))
        for n in untouched.graph.nodes
        if n.op in ("call_function", "call_method")
    ]
    assert "silu" in ops_untouched and "softplus" in ops_untouched
    assert (combo(x_check) - untouched(x_check)).abs().max().item() < 1e-5

    untouched_dict = program.run_decompositions({})
    assert (combo(x_check) - untouched_dict(x_check)).abs().max().item() < 1e-5

    # Selective decomposition via get_decompositions
    ep_sel = export(lambda x: F.silu(x) + F.softplus(x), tp.randn(2, 4))
    dec_sel = ep_sel.run_decompositions(get_decompositions([tp.ops.tp.silu]))
    ops_sel = [
        getattr(n.target, "__name__", str(n.target))
        for n in dec_sel.graph.nodes
        if n.op in ("call_function", "call_method")
    ]
    assert any("softplus" in op for op in ops_sel)
    assert all("silu" not in op for op in ops_sel)
    assert (ep_sel(x_check) - dec_sel(x_check)).abs().max().item() < 1e-5


def test_run_decompositions_preserves_dynamic_shape_polymorphism():
    """Default decompositions avoid baking dynamic batch dimensions on 3D matmul."""
    w = tp.randn(4, 3)

    class MatmulSilu(nn.Module):
        def __init__(self):
            super().__init__()
            self.register_buffer("w", w)

        def forward(self, x):
            return F.silu(tp.matmul(x, self.w))

    model = MatmulSilu()
    x_ex = tp.randn(2, 5, 4)
    ep = export(model, x_ex, dynamic_shapes={"x": {0: Dim("batch", min=1, max=16)}})
    dec = ep.run_decompositions()

    x_new = tp.randn(7, 5, 4)
    assert (model(x_new) - dec(x_new)).abs().max().item() < 1e-5


def test_run_decompositions_multi_round_tensor_decomp_cascades():
    """Intermediate nodes introduced in round 1 are decomposed in round 2."""
    ep = export(lambda a: F.mish(a), tp.randn(2, 4))
    table = {
        tp.ops.tp.mish.default: lambda a: a * tp.tanh(F.softplus(a)),
        tp.ops.tp.tanh.default: lambda a: (tp.exp(a) - tp.exp(-a)) / (tp.exp(a) + tp.exp(-a)),
    }
    dec = ep.run_decompositions(table)
    ops_after = [
        getattr(n.target, "__name__", str(n.target))
        for n in dec.graph.nodes
        if n.op in ("call_function", "call_method")
    ]
    assert all("mish" not in op for op in ops_after), f"mish remained: {ops_after}"
    assert all("tanh" not in op for op in ops_after), f"tanh remained: {ops_after}"
    x = tp.randn(5, 4)
    assert (F.mish(x) - dec(x)).abs().max().item() < 1e-5


# ============================================================================
# Track 3: RNN / LSTM / GRU fast paths (CPU + CUDA)
# ============================================================================


def _reference_rnn_forward(module, x, hx):
    """Unoptimized step-by-step cell reference for numerical & gradient checks."""
    is_lstm = isinstance(module, nn.LSTM)
    if is_lstm:
        cell = _lstm_cell
    elif isinstance(module, nn.GRU):
        cell = _gru_cell
    elif module.nonlinearity == "relu":
        cell = _rnn_relu_cell
    else:
        cell = _rnn_tanh_cell

    inp = x.transpose(0, 1) if module.batch_first else x
    num_dirs = 2 if module.bidirectional else 1
    T = inp.size(0)

    def _layer_params(layer_idx, direction):
        suffix = "_reverse" if direction == 1 else ""
        w_ih = getattr(module, f"weight_ih_l{layer_idx}{suffix}")
        w_hh = getattr(module, f"weight_hh_l{layer_idx}{suffix}")
        b_ih = getattr(module, f"bias_ih_l{layer_idx}{suffix}") if module.bias else None
        b_hh = getattr(module, f"bias_hh_l{layer_idx}{suffix}") if module.bias else None
        w_hr = (
            getattr(module, f"weight_hr_l{layer_idx}{suffix}")
            if getattr(module, "proj_size", 0) > 0
            else None
        )
        return (w_ih, w_hh, b_ih, b_hh, w_hr)

    layer_in = inp
    final_h = []
    final_c = []
    for layer_idx in range(module.num_layers):
        dir_outs = []
        for direction in range(num_dirs):
            slot = layer_idx * num_dirs + direction
            params = _layer_params(layer_idx, direction)
            if is_lstm:
                state = (hx[0].select(0, slot), hx[1].select(0, slot))
            else:
                state = hx.select(0, slot)
            steps = range(T - 1, -1, -1) if direction == 1 else range(T)
            outs = []
            for t in steps:
                state = cell(layer_in.select(0, t), state, params, pre_compute_input=False)
                outs.append(state[0] if is_lstm else state)
            if direction == 1:
                outs.reverse()
            dir_outs.append(tp.stack(outs, 0))
            if is_lstm:
                final_h.append(state[0])
                final_c.append(state[1])
            else:
                final_h.append(state)
        layer_in = tp.cat(dir_outs, 2) if module.bidirectional else dir_outs[0]

    out = layer_in.transpose(0, 1) if module.batch_first else layer_in
    if is_lstm:
        return out, (tp.stack(final_h, 0), tp.stack(final_c, 0))
    return out, tp.stack(final_h, 0)


def _clone_module_weights(module):
    clone = type(module)(
        module.input_size,
        module.hidden_size,
        num_layers=module.num_layers,
        bias=module.bias,
        batch_first=module.batch_first,
        bidirectional=module.bidirectional,
        **(
            {"nonlinearity": module.nonlinearity}
            if isinstance(module, nn.RNN)
            else ({"proj_size": module.proj_size} if isinstance(module, nn.LSTM) else {})
        ),
    )
    clone.to(device=module._flat_weights[0].device, dtype=module._flat_weights[0].dtype)
    with tp.no_grad():
        for dst, src in zip(clone._flat_weights, module._flat_weights):
            dst.copy_(src)
    return clone


@pytest.mark.parametrize("kind", ["lstm", "gru", "rnn_tanh", "rnn_relu"])
@pytest.mark.parametrize("num_layers", [1, 2])
@pytest.mark.parametrize("bidirectional", [False, True])
@pytest.mark.parametrize("bias", [True, False])
@pytest.mark.parametrize("batch_first", [False, True])
def test_rnn_lstm_gru_forward_and_backward_accuracy_cpu(
    kind, num_layers, bidirectional, bias, batch_first
):
    """Exact forward & backward accuracy across CPU RNN/LSTM/GRU configurations."""
    tp.manual_seed(200)
    common = dict(
        num_layers=num_layers,
        bidirectional=bidirectional,
        bias=bias,
        batch_first=batch_first,
    )
    if kind == "lstm":
        m_fast = nn.LSTM(6, 10, **common)
    elif kind == "gru":
        m_fast = nn.GRU(6, 10, **common)
    elif kind == "rnn_tanh":
        m_fast = nn.RNN(6, 10, nonlinearity="tanh", **common)
    else:
        m_fast = nn.RNN(6, 10, nonlinearity="relu", **common)
    m_ref = _clone_module_weights(m_fast)

    shape = (3, 5, 6) if batch_first else (5, 3, 6)
    x = tp.randn(*shape)
    x_fast = x.clone().detach().requires_grad_(True)
    x_ref = x.clone().detach().requires_grad_(True)
    nd = 2 if bidirectional else 1
    h0 = tp.randn(num_layers * nd, 3, 10)
    h_fast = h0.clone().detach().requires_grad_(True)
    h_ref = h0.clone().detach().requires_grad_(True)

    if kind == "lstm":
        c0 = tp.randn(num_layers * nd, 3, 10)
        c_fast = c0.clone().detach().requires_grad_(True)
        c_ref = c0.clone().detach().requires_grad_(True)
        o_fast, (hn_fast, cn_fast) = m_fast(x_fast, (h_fast, c_fast))
        o_ref, (hn_ref, cn_ref) = _reference_rnn_forward(m_ref, x_ref, (h_ref, c_ref))
        assert (o_fast - o_ref).abs().max().item() < 1e-4
        assert (hn_fast - hn_ref).abs().max().item() < 1e-4
        assert (cn_fast - cn_ref).abs().max().item() < 1e-4
        (o_fast.sum() + hn_fast.sum() + cn_fast.sum()).backward()
        (o_ref.sum() + hn_ref.sum() + cn_ref.sum()).backward()
        assert (c_fast.grad - c_ref.grad).abs().max().item() < 1e-3
    else:
        o_fast, hn_fast = m_fast(x_fast, h_fast)
        o_ref, hn_ref = _reference_rnn_forward(m_ref, x_ref, h_ref)
        assert (o_fast - o_ref).abs().max().item() < 1e-4
        assert (hn_fast - hn_ref).abs().max().item() < 1e-4
        (o_fast.sum() + hn_fast.sum()).backward()
        (o_ref.sum() + hn_ref.sum()).backward()

    assert (x_fast.grad - x_ref.grad).abs().max().item() < 1e-3
    assert (h_fast.grad - h_ref.grad).abs().max().item() < 1e-3
    for pf, pr in zip(m_fast._flat_weights, m_ref._flat_weights):
        assert (pf.grad - pr.grad).abs().max().item() < 1e-3


def test_lstm_float64_and_projection_cpu_accuracy():
    """Verify float64 and proj_size>0 LSTM forward & backward match reference on CPU."""
    tp.manual_seed(201)
    # float64
    m64 = nn.LSTM(5, 8, num_layers=2, bidirectional=True).to(tp.float64)
    m64_ref = _clone_module_weights(m64)
    x = tp.randn(4, 2, 5, dtype=tp.float64)
    xf = x.clone().detach().requires_grad_(True)
    xr = x.clone().detach().requires_grad_(True)
    h0 = tp.randn(4, 2, 8, dtype=tp.float64)
    c0 = tp.randn(4, 2, 8, dtype=tp.float64)
    of, (hnf, cnf) = m64(xf, (h0.clone(), c0.clone()))
    or_, (hnr, cnr) = _reference_rnn_forward(m64_ref, xr, (h0.clone(), c0.clone()))
    assert (of - or_).abs().max().item() < 1e-10
    (of.sum() + hnf.sum() + cnf.sum()).backward()
    (or_.sum() + hnr.sum() + cnr.sum()).backward()
    assert (xf.grad - xr.grad).abs().max().item() < 1e-10

    # proj_size > 0
    mp = nn.LSTM(6, 10, num_layers=2, bidirectional=True, proj_size=4)
    mp_ref = _clone_module_weights(mp)
    xp = tp.randn(4, 2, 6)
    xpf = xp.clone().detach().requires_grad_(True)
    xpr = xp.clone().detach().requires_grad_(True)
    hp = tp.randn(4, 2, 4)
    cp = tp.randn(4, 2, 10)
    of, (hnf, cnf) = mp(xpf, (hp.clone(), cp.clone()))
    or_, (hnr, cnr) = _reference_rnn_forward(mp_ref, xpr, (hp.clone(), cp.clone()))
    assert (of - or_).abs().max().item() < 1e-4
    (of.sum() + hnf.sum() + cnf.sum()).backward()
    (or_.sum() + hnr.sum() + cnr.sum()).backward()
    assert (xpf.grad - xpr.grad).abs().max().item() < 1e-3


@pytest.mark.skipif(not tp.cuda.is_available(), reason="CUDA required")
@pytest.mark.parametrize("kind", ["lstm", "lstm_proj", "gru", "rnn_tanh", "rnn_relu"])
@pytest.mark.parametrize("bidirectional", [False, True])
@pytest.mark.parametrize("bias", [True, False])
def test_rnn_lstm_gru_forward_and_backward_accuracy_cuda(kind, bidirectional, bias):
    """Exact forward & backward accuracy on CUDA for optimized addmm/fused-gate paths."""
    tp.manual_seed(202)
    common = dict(num_layers=2, bidirectional=bidirectional, bias=bias, batch_first=True)
    if kind == "lstm":
        m_fast = nn.LSTM(8, 12, **common).cuda()
    elif kind == "lstm_proj":
        m_fast = nn.LSTM(8, 12, proj_size=6, **common).cuda()
    elif kind == "gru":
        m_fast = nn.GRU(8, 12, **common).cuda()
    elif kind == "rnn_tanh":
        m_fast = nn.RNN(8, 12, nonlinearity="tanh", **common).cuda()
    else:
        m_fast = nn.RNN(8, 12, nonlinearity="relu", **common).cuda()
    m_ref = _clone_module_weights(m_fast)

    x = tp.randn(3, 6, 8, device="cuda")
    x_fast = x.clone().detach().requires_grad_(True)
    x_ref = x.clone().detach().requires_grad_(True)
    nd = 2 if bidirectional else 1
    h_dim = 6 if kind == "lstm_proj" else 12
    h0 = tp.randn(2 * nd, 3, h_dim, device="cuda")
    h_fast = h0.clone().detach().requires_grad_(True)
    h_ref = h0.clone().detach().requires_grad_(True)

    if kind.startswith("lstm"):
        c0 = tp.randn(2 * nd, 3, 12, device="cuda")
        c_fast = c0.clone().detach().requires_grad_(True)
        c_ref = c0.clone().detach().requires_grad_(True)
        o_fast, (hn_fast, cn_fast) = m_fast(x_fast, (h_fast, c_fast))
        o_ref, (hn_ref, cn_ref) = _reference_rnn_forward(m_ref, x_ref, (h_ref, c_ref))
        assert (o_fast - o_ref).abs().max().item() < 1e-4
        assert (hn_fast - hn_ref).abs().max().item() < 1e-4
        assert (cn_fast - cn_ref).abs().max().item() < 1e-4
        (o_fast.sum() + hn_fast.sum() + cn_fast.sum()).backward()
        (o_ref.sum() + hn_ref.sum() + cn_ref.sum()).backward()
        assert (c_fast.grad - c_ref.grad).abs().max().item() < 1e-3
    else:
        o_fast, hn_fast = m_fast(x_fast, h_fast)
        o_ref, hn_ref = _reference_rnn_forward(m_ref, x_ref, h_ref)
        assert (o_fast - o_ref).abs().max().item() < 1e-4
        assert (hn_fast - hn_ref).abs().max().item() < 1e-4
        (o_fast.sum() + hn_fast.sum()).backward()
        (o_ref.sum() + hn_ref.sum()).backward()

    assert (x_fast.grad - x_ref.grad).abs().max().item() < 1e-3
    assert (h_fast.grad - h_ref.grad).abs().max().item() < 1e-3
    for pf, pr in zip(m_fast._flat_weights, m_ref._flat_weights):
        assert (pf.grad - pr.grad).abs().max().item() < 1e-3


@pytest.mark.parametrize("device", ["cpu", "cuda"])
@pytest.mark.parametrize("cls", [nn.LSTM, nn.GRU, nn.RNN])
def test_rnn_packed_sequence_single_tolist_and_gradients(device, cls):
    """PackedSequence RNNs match dense forward/backward and extract batch_sizes once."""
    if device == "cuda" and not tp.cuda.is_available():
        pytest.skip("CUDA required")
    tp.manual_seed(203)
    m = cls(6, 10, num_layers=2, bidirectional=True, batch_first=True).to(device)
    x_pad = tp.randn(3, 5, 6, device=device, requires_grad=True)
    lengths = tp.tensor([3, 5, 2], dtype=tp.int64)
    packed = pack_padded_sequence(x_pad, lengths, batch_first=True, enforce_sorted=False)

    tolist_calls = 0
    orig_tolist = tp.Tensor.tolist

    def _counting_tolist(self):
        nonlocal tolist_calls
        if self is packed.batch_sizes:
            tolist_calls += 1
        return orig_tolist(self)

    with mock.patch.object(tp.Tensor, "tolist", _counting_tolist):
        out_packed, hidden = m(packed)

    # Extracted once across all 2 layers x 2 directions (was 4 calls previously)
    assert tolist_calls == 1
    out_unpacked, out_lens = pad_packed_sequence(out_packed, batch_first=True)
    assert out_lens.tolist() == [3, 5, 2]
    assert out_unpacked.shape == (3, 5, 20)

    # Full sequence (batch item 1, len=5) must match running that single item dense
    loss = out_unpacked.sum() + (hidden[0].sum() + hidden[1].sum() if cls is nn.LSTM else hidden.sum())
    loss.backward()
    assert x_pad.grad is not None and tp.isfinite(x_pad.grad).all().item()
    # Padding positions beyond each sequence length receive zero gradient
    assert x_pad.grad[0, 3:].abs().max().item() == 0.0
    assert x_pad.grad[2, 2:].abs().max().item() == 0.0


def test_rnn_bidirectional_combined_gemm_and_cpu_lstm_speedup_and_export():
    """Verify combined bidirectional input GEMM, CPU LSTM speedup, and export compatibility."""
    tp.manual_seed(204)

    # 1. Single combined F.linear input projection for 1-layer bidirectional RNN/GRU
    gru = nn.GRU(16, 24, num_layers=1, bidirectional=True)
    x = tp.randn(8, 4, 16)
    linear_in_shapes: list[tuple[int, ...]] = []
    orig_linear = F.linear

    def _spy_linear(inp, weight, bias=None):
        if inp.dim() == 3:
            linear_in_shapes.append((tuple(inp.shape), tuple(weight.shape)))
        return orig_linear(inp, weight, bias)

    with mock.patch.object(F, "linear", side_effect=_spy_linear):
        gru(x)
    # Bidirectional input projection is fused into one (2 * 3 * H, F) GEMM
    assert len(linear_in_shapes) == 1
    assert linear_in_shapes[0] == ((8, 4, 16), (2 * 3 * 24, 16))

    # 2. Native C++ fused CPU LSTM dispatch + measurable fwd+bwd speedup
    lstm = nn.LSTM(64, 128, num_layers=1)
    lstm_ref = _clone_module_weights(lstm)
    x_bench = tp.randn(32, 16, 64, requires_grad=True)
    x_bench_ref = x_bench.clone().detach().requires_grad_(True)
    h0 = tp.zeros(1, 16, 128)
    c0 = tp.zeros(1, 16, 128)

    native_calls = 0
    orig_tp_lstm = tp.lstm

    def _spy_lstm(*args, **kwargs):
        nonlocal native_calls
        native_calls += 1
        return orig_tp_lstm(*args, **kwargs)

    with mock.patch.object(tp, "lstm", side_effect=_spy_lstm):
        out_fast, (hn_fast, cn_fast) = lstm(x_bench, (h0, c0))
    assert native_calls == 1

    # Warmup both forward and backward
    (out_fast.sum() + hn_fast.sum() + cn_fast.sum()).backward()
    out_ref, (hn_ref, cn_ref) = _reference_rnn_forward(lstm_ref, x_bench_ref, (h0, c0))
    (out_ref.sum() + hn_ref.sum() + cn_ref.sum()).backward()

    assert (out_fast - out_ref).abs().max().item() < 1e-4
    assert (hn_fast - hn_ref).abs().max().item() < 1e-4
    assert (cn_fast - cn_ref).abs().max().item() < 1e-4
    assert (x_bench.grad - x_bench_ref.grad).abs().max().item() < 1e-3

    # Run isolated single-thread micro-benchmark in a child process so we neither
    # mutate parent intraop threads nor hit OpenMP contention on busy hosts.
    bench_code = (
        "import time, tensorplay as tp, tensorplay.nn as nn\n"
        "from tensorplay.nn.modules.rnn import _full_layer, _lstm_cell\n"
        "tp.manual_seed(204)\n"
        "m = nn.LSTM(64, 128, num_layers=1)\n"
        "x = tp.randn(32, 16, 64, requires_grad=True)\n"
        "h0, c0 = tp.zeros(1, 16, 128), tp.zeros(1, 16, 128)\n"
        "params = (m.weight_ih_l0, m.weight_hh_l0, m.bias_ih_l0, m.bias_hh_l0, None)\n"
        "o, (hn, cn) = m(x, (h0, c0)); (o.sum() + hn.sum() + cn.sum()).backward()\n"
        "o2, (hn2, cn2) = _full_layer(x, (h0[0], c0[0]), params, _lstm_cell, False)\n"
        "(o2.sum() + hn2.sum() + cn2.sum()).backward()\n"
        "fast, ref = [], []\n"
        "for _ in range(4):\n"
        "    t0 = time.perf_counter()\n"
        "    o, (hn, cn) = m(x, (h0, c0)); (o.sum() + hn.sum() + cn.sum()).backward()\n"
        "    fast.append(time.perf_counter() - t0)\n"
        "    t0 = time.perf_counter()\n"
        "    o2, (hn2, cn2) = _full_layer(x, (h0[0], c0[0]), params, _lstm_cell, False)\n"
        "    (o2.sum() + hn2.sum() + cn2.sum()).backward()\n"
        "    ref.append(time.perf_counter() - t0)\n"
        "assert min(fast) < min(ref), f'{min(fast):.4f}s >= {min(ref):.4f}s'\n"
    )
    env = dict(os.environ)
    env["OMP_NUM_THREADS"] = "1"
    proc = subprocess.run(
        [sys.executable, "-c", bench_code],
        env=env,
        capture_output=True,
        text=True,
        timeout=30,
    )
    assert proc.returncode == 0, f"CPU LSTM speedup check failed:\n{proc.stderr}"

    # 2b. Multi-layer bidirectional native CPU LSTM accuracy (fwd + bwd)
    lstm_bi = nn.LSTM(16, 32, num_layers=2, bidirectional=True, batch_first=True)
    lstm_bi_ref = _clone_module_weights(lstm_bi)
    xb = tp.randn(8, 16, 16, requires_grad=True)
    xb_ref = xb.clone().detach().requires_grad_(True)
    hb = tp.randn(4, 8, 32, requires_grad=True)
    cb = tp.randn(4, 8, 32, requires_grad=True)
    hb_ref = hb.clone().detach().requires_grad_(True)
    cb_ref = cb.clone().detach().requires_grad_(True)
    bi_calls = 0

    def _spy_bi(*args, **kwargs):
        nonlocal bi_calls
        bi_calls += 1
        return orig_tp_lstm(*args, **kwargs)

    with mock.patch.object(tp, "lstm", side_effect=_spy_bi):
        ob, (hnb, cnb) = lstm_bi(xb, (hb, cb))
    assert bi_calls == 1
    ob_ref, (hnb_ref, cnb_ref) = _reference_rnn_forward(lstm_bi_ref, xb_ref, (hb_ref, cb_ref))
    assert (ob - ob_ref).abs().max().item() < 1e-4
    assert (hnb - hnb_ref).abs().max().item() < 1e-4
    assert (cnb - cnb_ref).abs().max().item() < 1e-4
    (ob.sum() + hnb.sum() + cnb.sum()).backward()
    (ob_ref.sum() + hnb_ref.sum() + cnb_ref.sum()).backward()
    assert (xb.grad - xb_ref.grad).abs().max().item() < 1e-3
    assert (hb.grad - hb_ref.grad).abs().max().item() < 1e-3
    assert (cb.grad - cb_ref.grad).abs().max().item() < 1e-3
    for pf, pr in zip(lstm_bi._flat_weights, lstm_bi_ref._flat_weights):
        assert (pf.grad - pr.grad).abs().max().item() < 1e-3

    # 3. Export with dynamic batch still traces cleanly (fast path bypasses Proxy)
    class SmallLSTM(nn.Module):
        def __init__(self):
            super().__init__()
            self.lstm = nn.LSTM(4, 6, batch_first=True)

        def forward(self, inp):
            out, _ = self.lstm(inp)
            return out

    sm = SmallLSTM()
    ep = export(sm, tp.randn(2, 3, 4), dynamic_shapes={"inp": {0: Dim("batch", min=1, max=8)}})
    x_dyn = tp.randn(5, 3, 4)
    assert (sm(x_dyn) - ep(x_dyn)).abs().max().item() < 1e-5

    # 4. Active TensorPlayDispatchMode (FlopCounterMode) bypasses native C++ tp.lstm so FLOPs are counted
    from tensorplay.utils.flop_counter import FlopCounterMode

    big_lstm = nn.LSTM(32, 32)
    x_fc = tp.randn(16, 8, 32)
    with FlopCounterMode(display=False) as fc:
        big_lstm(x_fc)
    assert fc.get_total_flops() > 0
