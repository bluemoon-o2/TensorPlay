"""Tests for CUDA graph trees, graph-broken dynamic compilation, SymInt arange, and symbolic value ranges."""

from __future__ import annotations

import warnings

import pytest
import sympy
import tensorplay as tp
import tensorplay.nn as nn


CUDA_AVAILABLE = tp.cuda.is_available()
requires_cuda = pytest.mark.skipif(not CUDA_AVAILABLE, reason="CUDA runtime is not available")
DEVICES = ["cpu"] + (["cuda"] if CUDA_AVAILABLE else [])


# ---------------------------------------------------------------------------
# CUDAGraphTreeManager shared pool/stream, warmup cleanup & replace teardown
# ---------------------------------------------------------------------------


def test_replace_resets_existing_before_recapture():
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
def test_shared_tree_manager_and_bounded_vram():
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
# Graph.get_attr(..., name=...) and graph-broken modules (static & dynamic)
# ---------------------------------------------------------------------------


def test_graph_get_attr_accepts_name_kwarg():
    from tensorplay.graph import Graph

    g = Graph()
    n = g.get_attr("lin.weight", name="custom_weight_node")
    assert n.op == "get_attr"
    assert n.target == "lin.weight"
    assert n.name == "custom_weight_node"


def test_graph_broken_module_with_params_compiles_static():
    class BrokenMoE(nn.Module):
        def __init__(self):
            super().__init__()
            self.lin = nn.Linear(16, 16)

        def forward(self, x, idx):
            counts = tp.bincount(idx, minlength=2).tolist()
            return self.lin(x[: counts[0]])

    dev = "cuda" if CUDA_AVAILABLE else "cpu"
    m = BrokenMoE().to(dev)
    x = tp.randn(8, 16, device=dev, requires_grad=True)
    idx = tp.tensor([0, 0, 1, 1], device=dev)
    ref = m(x, idx)
    compiled = tp.compile(m, dynamic=False)
    out = compiled(x, idx)
    assert tp.allclose(ref, out, atol=1e-5)
    out.sum().backward()
    assert x.grad is not None and m.lin.weight.grad is not None


class _BrokenMoE(nn.Module):
    def __init__(self, d_model: int = 16, n_experts: int = 2) -> None:
        super().__init__()
        self.experts = nn.ModuleList(
            [nn.Linear(d_model, d_model, bias=False) for _ in range(n_experts)]
        )

    def forward(self, x: tp.Tensor, counts: tp.Tensor) -> tp.Tensor:
        out_parts = []
        offset = 0
        for idx, count in enumerate(counts.tolist()):
            if count > 0:
                chunk = x[offset : offset + count]
                out_parts.append(self.experts[idx](chunk))
                offset += count
        return tp.cat(out_parts, dim=0)


@pytest.mark.parametrize("dynamic", [True, False])
def test_broken_moe_varying_counts_and_shapes_cpu(dynamic):
    tp.compiler.reset()
    tp.manual_seed(0)
    mod_ref = _BrokenMoE(d_model=8, n_experts=2)
    mod_cmp = _BrokenMoE(d_model=8, n_experts=2)
    mod_cmp.load_state_dict(mod_ref.state_dict())

    compiled = tp.compile(mod_cmp, dynamic=dynamic)

    cases = [
        (5, [2, 3]),
        (7, [4, 3]),
        (4, [1, 3]),
        (9, [6, 3]),
    ]
    for total_n, cnt_list in cases:
        x_ref = tp.randn(total_n, 8, requires_grad=True)
        x_cmp = x_ref.detach().clone().requires_grad_(True)
        counts = tp.tensor(cnt_list, dtype=tp.int64)

        for p in mod_ref.parameters():
            p.grad = None
        for p in mod_cmp.parameters():
            p.grad = None

        y_ref = mod_ref(x_ref, counts)
        y_ref.sum().backward()

        y_cmp = compiled(x_cmp, counts)
        y_cmp.sum().backward()

        assert tp.allclose(y_cmp, y_ref, atol=1e-4, rtol=1e-4)
        assert tp.allclose(x_cmp.grad, x_ref.grad, atol=1e-4, rtol=1e-4)
        for p_ref, p_cmp in zip(mod_ref.parameters(), mod_cmp.parameters()):
            assert tp.allclose(p_cmp.grad, p_ref.grad, atol=1e-4, rtol=1e-4)
    tp.compiler.reset()


@requires_cuda
def test_broken_moe_dynamic_cuda():
    tp.compiler.reset()
    tp.manual_seed(1)
    mod_ref = _BrokenMoE(d_model=16, n_experts=2).to("cuda")
    mod_cmp = _BrokenMoE(d_model=16, n_experts=2).to("cuda")
    mod_cmp.load_state_dict(mod_ref.state_dict())

    compiled = tp.compile(mod_cmp, dynamic=True)
    for total_n, cnt_list in ((6, [2, 4]), (10, [7, 3]), (8, [3, 5])):
        x_ref = tp.randn(total_n, 16, device="cuda", requires_grad=True)
        x_cmp = x_ref.detach().clone().requires_grad_(True)
        counts = tp.tensor(cnt_list, device="cuda", dtype=tp.int64)

        for p in mod_ref.parameters():
            p.grad = None
        for p in mod_cmp.parameters():
            p.grad = None

        y_ref = mod_ref(x_ref, counts)
        y_ref.sum().backward()

        y_cmp = compiled(x_cmp, counts)
        y_cmp.sum().backward()

        assert tp.allclose(y_cmp, y_ref, atol=1e-3, rtol=1e-3)
        assert tp.allclose(x_cmp.grad, x_ref.grad, atol=1e-3, rtol=1e-3)
        for p_ref, p_cmp in zip(mod_ref.parameters(), mod_cmp.parameters()):
            assert tp.allclose(p_cmp.grad, p_ref.grad, atol=1e-3, rtol=1e-3)
    tp.compiler.reset()


def test_dynamic_cat_and_embedding_backward():
    tp.compiler.reset()

    class _EmbCat(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.emb = nn.Embedding(32, 8)
            self.proj0 = nn.Linear(8, 8, bias=False)
            self.proj1 = nn.Linear(8, 8, bias=False)

        def forward(self, ids: tp.Tensor, split_idx: tp.Tensor) -> tp.Tensor:
            h = self.emb(ids)
            k = int(split_idx.tolist()[0])
            return tp.cat([self.proj0(h[:k]), self.proj1(h[k:])], dim=0)

    tp.manual_seed(2)
    m_ref = _EmbCat()
    m_cmp = _EmbCat()
    m_cmp.load_state_dict(m_ref.state_dict())
    compiled = tp.compile(m_cmp, dynamic=True)

    for length, k in ((6, 2), (10, 4), (8, 5), (7, 3)):
        ids = tp.randint(0, 32, (length,), dtype=tp.int64)
        s = tp.tensor([k], dtype=tp.int64)
        for p in m_ref.parameters():
            p.grad = None
        for p in m_cmp.parameters():
            p.grad = None

        y_ref = m_ref(ids, s)
        y_ref.pow(2).sum().backward()

        y_cmp = compiled(ids, s)
        y_cmp.pow(2).sum().backward()

        assert tp.allclose(y_cmp, y_ref, atol=1e-4, rtol=1e-4)
        for p_ref, p_cmp in zip(m_ref.parameters(), m_cmp.parameters()):
            assert tp.allclose(p_cmp.grad, p_ref.grad, atol=1e-4, rtol=1e-4)
    tp.compiler.reset()


# ---------------------------------------------------------------------------
# SymInt arange & symbolic linear/value-range lowering
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("device", DEVICES)
def test_symint_arange_compile_dynamic(device):
    """tp.arange accepts SymInt bounds across 1/2/3-arg dynamic compilations."""
    f1 = tp.compile(
        lambda x: x + tp.arange(x.shape[0], device=x.device).unsqueeze(1),
        dynamic=True,
        strict_native=True,
    )
    f2 = tp.compile(
        lambda x: x + tp.arange(1, x.shape[0] + 1, device=x.device).unsqueeze(1),
        dynamic=True,
        strict_native=True,
    )
    f3 = tp.compile(
        lambda x: x
        + tp.arange(0, x.shape[0] * 2, 2, dtype=tp.float32, device=x.device).unsqueeze(1),
        dynamic=True,
        strict_native=True,
    )

    for n in (16, 24, 7):
        x1 = tp.randn(n, 8, device=device, requires_grad=True)
        y1 = f1(x1)
        assert tp.allclose(
            y1.detach(),
            x1.detach() + tp.arange(n, device=device).unsqueeze(1),
            atol=1e-5,
        )
        y1.sum().backward()
        assert x1.grad is not None and tp.allclose(x1.grad, tp.ones_like(x1))

        x2 = tp.randn(n, 8, device=device, requires_grad=True)
        y2 = f2(x2)
        assert tp.allclose(
            y2.detach(),
            x2.detach() + tp.arange(1, n + 1, device=device).unsqueeze(1),
            atol=1e-5,
        )
        y2.sum().backward()
        assert x2.grad is not None and tp.allclose(x2.grad, tp.ones_like(x2))

        x3 = tp.randn(n, 8, device=device, requires_grad=True)
        y3 = f3(x3)
        assert tp.allclose(
            y3.detach(),
            x3.detach() + tp.arange(0, n * 2, 2, dtype=tp.float32, device=device).unsqueeze(1),
            atol=1e-5,
        )
        y3.sum().backward()
        assert x3.grad is not None and tp.allclose(x3.grad, tp.ones_like(x3))


def test_symint_arange_eager_and_out():
    """Eager tp.arange handles concrete SymInt arguments with and without out=."""
    s = tp.SymInt.symbolic("s0", 6)
    assert tp.equal(tp.arange(s), tp.arange(6))
    assert tp.equal(tp.arange(1, s), tp.arange(1, 6))
    assert tp.equal(tp.arange(0, s, 2), tp.arange(0, 6, 2))

    buf = tp.empty(6, dtype=tp.int64)
    out = tp.arange(s, out=buf)
    assert out is buf
    assert tp.equal(buf, tp.arange(6))


def test_unbounded_int_infinity_mod_and_sign_arithmetic():
    """Value-range mod on [-int_oo, int_oo] and negative integer infinity sign ops must not fail."""
    from tensorplay.compiler.backends.stax.bounds import ValueRangeAnalysis
    from tensorplay.graph.experimental.sympy_functions import (
        SymPyValueRangeAnalysis,
        ValueRanges,
        bound_sympy,
        int_oo,
    )

    assert (-int_oo) * 32 == -int_oo
    assert (-int_oo) * (-32) == int_oo
    assert (-int_oo) / 32 == -int_oo
    assert (-int_oo) / (-32) == sympy.S.Infinity
    assert (-int_oo <= -sympy.S.Infinity) is sympy.false
    assert (-int_oo <= 0) is sympy.true
    assert (int_oo % 32) is sympy.S.NaN
    assert ((-int_oo) % 32) is sympy.S.NaN

    r_sym = SymPyValueRangeAnalysis.mod(ValueRanges(-int_oo, int_oo), ValueRanges(32, 32))
    r_stax = ValueRangeAnalysis.mod(ValueRanges(-int_oo, int_oo), ValueRanges(32, 32))
    s = sympy.Symbol("s", integer=True)
    r_bound = bound_sympy(sympy.Mod(s, 32), {s: ValueRanges(-int_oo, int_oo)})
    for r in (r_sym, r_stax, r_bound):
        assert (int(r.lower), int(r.upper)) == (-31, 31)


@requires_cuda
@pytest.mark.parametrize("use_bias", [False, True])
def test_symbolic_linear_cuda_no_fallback(use_bias):
    """Dynamic-shape 3D/4D CUDA linear must lower cleanly without symbolic-int fallback."""
    tp.manual_seed(5)

    class DynLinear(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.fc = nn.Linear(32, 48, bias=use_bias)

        def forward(self, x: tp.Tensor) -> tp.Tensor:
            return tp.relu(self.fc(x))

    m_e = DynLinear().cuda()
    m_c = DynLinear().cuda()
    m_c.load_state_dict(m_e.state_dict())
    compiled = tp.compile(m_c, dynamic=True)

    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        for t_steps, batch in ((4, 3), (6, 5)):
            x_e = tp.randn(t_steps, batch, 8, 32, device="cuda", requires_grad=True)
            x_c = x_e.detach().clone().requires_grad_(True)
            y_e = m_e(x_e)
            y_c = compiled(x_c)
            assert float((y_e - y_c).abs().max().item()) < 1e-5
            y_e.sum().backward()
            y_c.sum().backward()
            assert float((x_e.grad - x_c.grad).abs().max().item()) < 1e-4

    fallbacks = [str(w.message) for w in caught if "Stax lowering failed" in str(w.message)]
    assert not fallbacks, f"Unexpected Stax fallback warnings: {fallbacks}"
