"""Phase 3 compiler Wave 1 regression tests (P1-17, P1-18, P1-21, P1-22, P1-25)."""

from __future__ import annotations

import warnings

import pytest

import tensorplay as tp
import tensorplay.nn as nn


requires_cuda = pytest.mark.skipif(
    not tp.cuda.is_available(), reason="CUDA runtime is not available"
)


# ---------------------------------------------------------------------------
# P1-17: CUDAGraphTreeManager shared pool/stream, warmup cleanup & replace teardown
# ---------------------------------------------------------------------------


def test_p1_17_replace_resets_existing_before_recapture():
    from tensorplay.compiler.backends.cudagraph_trees import CUDAGraphTreeManager

    events: list[str] = []

    class FakeDevice:
        def is_cuda(self):
            return True

    class FakeTensor:
        def __init__(self, data):
            self.data = data
            self.device = FakeDevice()

        @property
        def shape(self):
            return tuple(self.data.shape)

        @property
        def dtype(self):
            return self.data.dtype

        def stride(self):
            return tuple(self.data.stride())

        def clone(self):
            return FakeTensor(self.data.clone())

        def copy_(self, other):
            self.data.copy_(other.data)
            return self

        def new_empty_strided(self, size, stride):
            return FakeTensor(tp.empty_strided(size, stride, dtype=self.data.dtype))

        def data_ptr(self):
            return self.data.data_ptr()

        def numel(self):
            return self.data.numel()

        def element_size(self):
            return self.data.element_size()

    class OrderingGraph:
        def __init__(self, idx):
            self.idx = idx
            self.captured = False

        def capture_begin(self, pool=0, mode="global", stream=None):
            events.append(f"begin:{self.idx}")

        def capture_end(self):
            self.captured = True
            events.append(f"end:{self.idx}")

        def replay(self):
            pass

        def reset(self):
            events.append(f"reset:{self.idx}")

    class OrderingNative:
        def __init__(self):
            self.count = 0

        def CUDAGraph(self):
            g = OrderingGraph(self.count)
            self.count += 1
            return g

        @staticmethod
        def graph_pool_handle():
            return 77

    native = OrderingNative()
    manager = CUDAGraphTreeManager(native=native, bind_stable=False)
    x = FakeTensor(tp.randn(4))
    manager.capture("k", lambda t: FakeTensor(t.data * 2), x)
    manager.capture("k", lambda t: FakeTensor(t.data * 2), x, replace=True)
    # The previous graph must be reset BEFORE the replacement begins capture.
    assert events.index("reset:0") < events.index("begin:1"), events


@requires_cuda
def test_p1_17_shared_tree_manager_and_bounded_vram():
    from tensorplay.compiler.backends.cudagraph_trees import get_shared_tree_manager

    class TinyBlock(nn.Module):
        def __init__(self):
            super().__init__()
            self.l1 = nn.Linear(256, 512)
            self.l2 = nn.Linear(512, 256)
            self.register_buffer("bias_buf", tp.zeros(1, 32, 256))

        def forward(self, x):
            return self.l2(tp.nn.functional.gelu(self.l1(x + self.bias_buf)))

    tp.compiler.reset()
    tp.cuda.empty_cache()
    tp.cuda.reset_peak_memory_stats()

    m_ref = TinyBlock().cuda()
    m_ro = TinyBlock().cuda()
    m_ro.load_state_dict(m_ref.state_dict())

    c_ro = tp.compile(m_ro, mode="reduce-overhead")
    opt_ref = tp.optim.AdamW(m_ref.parameters(), lr=1e-3)
    opt_ro = tp.optim.AdamW(m_ro.parameters(), lr=1e-3)

    losses_ref = []
    losses_ro = []
    peaks = []
    for _ in range(4):
        x = tp.randn(8, 32, 256, device="cuda")
        opt_ref.zero_grad(set_to_none=True)
        l_ref = m_ref(x).pow(2).mean()
        l_ref.backward()
        opt_ref.step()
        losses_ref.append(float(l_ref.item()))

        opt_ro.zero_grad(set_to_none=True)
        l_ro = c_ro(x).pow(2).mean()
        l_ro.backward()
        opt_ro.step()
        tp.cuda.synchronize()
        losses_ro.append(float(l_ro.item()))
        peaks.append(tp.cuda.memory_reserved() / (1024**2))

    assert max(abs(a - b) for a, b in zip(losses_ref, losses_ro)) < 1e-4
    # Shared manager holds both fwd and bwd recordings in one pool.
    mgr = get_shared_tree_manager(0)
    assert len(mgr._nodes) >= 2
    # Reserved memory must stay flat across steps (no step-1 blowup).
    assert peaks[-1] <= peaks[0] * 1.25 + 32.0, peaks


# ---------------------------------------------------------------------------
# P1-18: Graph.get_attr(..., name=...) + region_splitter on graph-broken modules
# ---------------------------------------------------------------------------


def test_p1_18_graph_get_attr_accepts_name_kwarg():
    from tensorplay.graph import Graph

    g = Graph()
    n = g.get_attr("lin.weight", name="custom_weight_node")
    assert n.op == "get_attr"
    assert n.target == "lin.weight"
    assert n.name == "custom_weight_node"


def test_p1_18_graph_broken_module_with_params_compiles_static():
    class BrokenMoE(nn.Module):
        def __init__(self):
            super().__init__()
            self.lin = nn.Linear(16, 16)

        def forward(self, x, idx):
            counts = tp.bincount(idx, minlength=2).tolist()
            return self.lin(x[: counts[0]])

    dev = "cuda" if tp.cuda.is_available() else "cpu"
    m = BrokenMoE().to(dev)
    x = tp.randn(8, 16, device=dev, requires_grad=True)
    idx = tp.tensor([0, 0, 1, 1], device=dev)
    ref = m(x, idx)
    compiled = tp.compile(m, dynamic=False)
    out = compiled(x, idx)
    assert tp.allclose(ref, out, atol=1e-5)
    out.sum().backward()
    assert x.grad is not None and m.lin.weight.grad is not None


# ---------------------------------------------------------------------------
# P1-21: Stax Triton lowering for argsort / sort with zero fallback warnings
# ---------------------------------------------------------------------------


@requires_cuda
def test_p1_21_stax_triton_argsort_and_sort_native():
    x = tp.randn(64, 8, device="cuda")
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        got_arg = tp.compile(lambda z: tp.argsort(z, dim=-1))(x)
        got_vals, got_idx = tp.compile(lambda z: tp.sort(z, dim=-1))(x)
    messages = [str(w.message) for w in caught]
    assert not any(
        "Stax lowering failed" in msg or "_tl_constexpr" in msg for msg in messages
    ), messages
    assert tp.equal(got_arg, tp.argsort(x, dim=-1))
    exp_vals, exp_idx = tp.sort(x, dim=-1)
    assert tp.allclose(got_vals, exp_vals)
    assert tp.equal(got_idx, exp_idx)


# ---------------------------------------------------------------------------
# P1-22: FakeTensorMode + ShapeProp on jagged NestedTensor
# ---------------------------------------------------------------------------


def test_p1_22_fake_tensor_and_shape_prop_jagged_nested():
    from tensorplay._subclasses.fake_tensor import FakeTensorMode
    from tensorplay.graph.passes.shape_prop import ShapeProp
    from tensorplay.graph import symbolic_trace

    dev = "cuda" if tp.cuda.is_available() else "cpu"
    lin = nn.Linear(32, 48).to(dev)
    vals = tp.randn(27, 32, device=dev, requires_grad=True)
    offsets = tp.tensor([0, 5, 16, 19, 27], device=dev)
    nt = tp.nested.nested_tensor_from_jagged(vals, offsets=offsets, max_seqlen=11)

    fake_mode = FakeTensorMode(nt.device)
    fake_nt = fake_mode.from_tensor(nt)
    assert fake_nt.is_nested
    assert tuple(fake_nt.shape) == tuple(nt.shape)

    gm = symbolic_trace(lin)
    ShapeProp([nt], fake_mode)(gm)
    placeholders = list(gm.graph.placeholders)
    assert placeholders[0].meta["tensor_meta"].is_quantized is False

    ref = lin(nt)
    out = tp.compile(lin)(nt)
    assert tp.allclose(ref.values(), out.values(), atol=1e-5)
    out.values().sum().backward()
    assert vals.grad is not None and lin.weight.grad is not None


# ---------------------------------------------------------------------------
# P1-25: Proxy.real / Proxy.imag sample & metadata propagation
# ---------------------------------------------------------------------------


def test_p1_25_proxy_real_imag_propagates_metadata_into_rmsnorm():
    class ComplexNorm(nn.Module):
        def __init__(self):
            super().__init__()
            self.norm = nn.RMSNorm(16)

        def forward(self, x):
            z = tp.complex(x, x * 2.0)
            return self.norm(z.real + z.imag)

    dev = "cuda" if tp.cuda.is_available() else "cpu"
    m = ComplexNorm().to(dev)
    x = tp.randn(2, 8, 16, device=dev, requires_grad=True)
    ref = m(x)
    out = tp.compile(m)(x)
    assert tp.allclose(ref, out, atol=1e-5)
    out.sum().backward()
    assert x.grad is not None and m.norm.weight.grad is not None
