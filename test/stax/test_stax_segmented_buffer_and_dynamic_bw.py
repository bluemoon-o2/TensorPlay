"""Tests for segmented buffer mutation isolation, rollback-safe inline gates,
symbolic shape algebraic equality, undefined tensor cache round-trips, and
dynamic-shape AOT backward recompilation.
"""

from __future__ import annotations

import copy
import tempfile
import warnings

import pytest
import sympy
import tensorplay as tp
import tensorplay.nn as nn
import tensorplay.nn.functional as F
from tensorplay.compiler.backends.stax import config as stax_config
from tensorplay.compiler.backends.stax import graph_artifact_cache as gac
from tensorplay.compiler.backends.stax.utils import ValueWithLineMap
from tensorplay.graph.experimental.symbolic_shapes import ShapeEnv


DEVICES = ["cpu"] + (["cuda"] if tp.cuda.is_available() else [])


class _RoutedBiasBlock(nn.Module):
    def __init__(self, dim: int, num_experts: int) -> None:
        super().__init__()
        self.num_experts = num_experts
        self.router = nn.Linear(dim, num_experts, bias=False)
        self.register_buffer("expert_bias", tp.zeros(num_experts, dtype=tp.float32))
        self.experts = nn.ModuleList(
            [nn.Linear(dim, dim, bias=False) for _ in range(num_experts)]
        )

    def forward(self, x: tp.Tensor) -> tp.Tensor:
        scores = tp.sigmoid(self.router(x).float())
        choice = scores + self.expert_bias.unsqueeze(0)
        idx = choice.argmax(dim=-1)
        counts = tp.bincount(idx, minlength=self.num_experts)
        if self.training:
            with tp.no_grad():
                cf = counts.float()
                self.expert_bias.add_(0.05 * tp.sign(cf.mean() - cf))
        perm = tp.argsort(idx, stable=True)
        sorted_x = x.index_select(0, perm)
        counts_list = counts.tolist()
        outs = []
        offset = 0
        for e, cnt in enumerate(counts_list):
            if cnt > 0:
                outs.append(self.experts[e](sorted_x[offset : offset + cnt]))
                offset += cnt
        combined = tp.cat(outs, dim=0)
        out = tp.zeros_like(x)
        out.index_add_(0, perm, combined)
        return x + out


class _TwoLayerRoutedNet(nn.Module):
    def __init__(self, dim: int = 16, num_experts: int = 4) -> None:
        super().__init__()
        self.b0 = _RoutedBiasBlock(dim, num_experts)
        self.b1 = _RoutedBiasBlock(dim, num_experts)

    def forward(self, x: tp.Tensor) -> tp.Tensor:
        return self.b1(self.b0(x))


@pytest.mark.parametrize("device", DEVICES)
def test_segmented_buffer_mutation_executes_once(device: str) -> None:
    """In-place no_grad buffer mutations across graph-break subgraphs must run once."""
    tp.manual_seed(7)
    eager = _TwoLayerRoutedNet(dim=16, num_experts=4).to(device)
    compiled_mod = copy.deepcopy(eager)
    compiled = tp.compile(compiled_mod)

    for step in range(4):
        x_e = tp.randn(24, 16, device=device, requires_grad=True)
        x_c = x_e.detach().clone().requires_grad_(True)
        eager.zero_grad()
        compiled_mod.zero_grad()

        y_e = eager(x_e)
        y_c = compiled(x_c)
        assert tp.allclose(y_c, y_e, atol=1e-4, rtol=1e-4), f"step {step} output mismatch"
        assert tp.allclose(compiled_mod.b0.expert_bias, eager.b0.expert_bias, atol=1e-6)
        assert tp.allclose(compiled_mod.b1.expert_bias, eager.b1.expert_bias, atol=1e-6)

        y_e.sum().backward()
        y_c.sum().backward()
        assert tp.allclose(x_c.grad, x_e.grad, atol=1e-4, rtol=1e-4)
        for pe, pc in zip(eager.parameters(), compiled_mod.parameters()):
            if pe.grad is not None:
                assert pc.grad is not None
                assert tp.allclose(pc.grad, pe.grad, atol=1e-4, rtol=1e-4)


def test_segmented_inline_gate_buffer_rollback() -> None:
    """Inline gate mismatch mid-graph must roll back mutated module buffers."""
    tp.manual_seed(11)
    eager = _TwoLayerRoutedNet(dim=8, num_experts=4)
    compiled_mod = copy.deepcopy(eager)
    compiled = tp.compile(compiled_mod)

    # Step 0-1: balanced inputs where all experts receive tokens.
    for _ in range(2):
        x_e = tp.randn(32, 8, requires_grad=True)
        x_c = x_e.detach().clone().requires_grad_(True)
        y_e = eager(x_e)
        y_c = compiled(x_c)
        assert tp.allclose(y_c, y_e, atol=1e-4, rtol=1e-4)
        assert tp.allclose(compiled_mod.b0.expert_bias, eager.b0.expert_bias, atol=1e-6)
        assert tp.allclose(compiled_mod.b1.expert_bias, eager.b1.expert_bias, atol=1e-6)

    # Step 2: identical rows force all tokens into 1 expert, triggering a gate mismatch.
    row = tp.randn(1, 8)
    x_e2 = row.repeat(32, 1).requires_grad_(True)
    x_c2 = x_e2.detach().clone().requires_grad_(True)
    y_e2 = eager(x_e2)
    y_c2 = compiled(x_c2)
    assert tp.allclose(y_c2, y_e2, atol=1e-4, rtol=1e-4)
    assert tp.allclose(compiled_mod.b0.expert_bias, eager.b0.expert_bias, atol=1e-6)
    assert tp.allclose(compiled_mod.b1.expert_bias, eager.b1.expert_bias, atol=1e-6)


def test_symbolic_factored_equality_in_shape_env() -> None:
    """ShapeEnv._maybe_evaluate_static must recognise algebraically equal factored forms."""
    env = ShapeEnv()
    s0 = sympy.Symbol("s0", integer=True, positive=True)
    s1 = sympy.Symbol("s1", integer=True, positive=True)
    assert env._maybe_evaluate_static(sympy.Eq(s0 * (s1 - 1), s0 * s1 - s0)) is True
    assert env._maybe_evaluate_static(sympy.Ne(s0 * (s1 - 1), s0 * s1 - s0)) is False
    assert env._maybe_evaluate_static(sympy.Le(s0 * (s1 - 1), s0 * s1 - s0)) is True
    assert env._maybe_evaluate_static(sympy.Lt(s0 * (s1 - 1), s0 * s1 - s0)) is False


@pytest.mark.skipif(not tp.cuda.is_available(), reason="requires CUDA")
def test_sliced_rmsnorm_dynamic_lowers_natively_without_fallback() -> None:
    """Dynamic-shape sliced RMSNorm must not fail tiling pointwise*red equality."""
    tp.manual_seed(3)
    w = nn.Parameter(tp.ones(64, device="cuda"))

    def fn(x: tp.Tensor) -> tp.Tensor:
        xs = x[:, :-1, :].float()
        inv_rms = tp.rsqrt(xs.pow(2).mean(dim=-1, keepdim=True) + 1e-6)
        return (xs * inv_rms) * w

    compiled = tp.compile(fn, dynamic=True)
    x = tp.randn(4, 16, 64, device="cuda", requires_grad=True)
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        out = compiled(x)
        out.sum().backward()
    fallback_warns = [str(item.message) for item in caught if "falling back" in str(item.message)]
    assert not fallback_warns, f"Unexpected lowering fallback: {fallback_warns}"


def test_graph_artifact_cache_preserves_undefined_tensor_constants(monkeypatch) -> None:
    """Undefined tensor constants must remain undefined after cache round-trip."""
    with tempfile.TemporaryDirectory() as tmpdir, stax_config.patch(
        {"cache_graph_artifacts": True}
    ):
        monkeypatch.setattr(gac, "cache_dir", lambda: tmpdir)
        key = "unit_test_undefined_tensor_const_key"
        undef = tp.Tensor()
        assert not undef.defined()
        wrapper = ValueWithLineMap(value="def call(args): return ()", line_map=[])
        gac.publish(
            key,
            wrapper,
            constants={"c_undef": undef, "c_def": tp.tensor([1.0, 2.0])},
            opaque_value_type_classes={},
            single_output=True,
        )
        loaded = gac.lookup(key)
        assert loaded is not None
        assert "c_undef" in loaded.constants
        assert not loaded.constants["c_undef"].defined()
        assert loaded.constants["c_def"].defined()
        assert tp.allclose(loaded.constants["c_def"], tp.tensor([1.0, 2.0]))


@pytest.mark.skipif(not tp.cuda.is_available(), reason="requires CUDA")
def test_bf16_sliding_window_sdpa_warm_cache_reload(monkeypatch) -> None:
    """BF16 masked SDPA forward+backward must succeed identically on cold and warm cache."""
    tp.manual_seed(5)
    with tempfile.TemporaryDirectory() as tmpdir, stax_config.patch(
        {"cache_graph_artifacts": True}
    ):
        monkeypatch.setenv("TP_CACHE_DIR", tmpdir)

        def run_once() -> tuple[tp.Tensor, tp.Tensor]:
            q = tp.randn(2, 4, 32, 32, device="cuda", dtype=tp.bfloat16, requires_grad=True)
            k = tp.randn(2, 4, 32, 32, device="cuda", dtype=tp.bfloat16, requires_grad=True)
            v = tp.randn(2, 4, 32, 32, device="cuda", dtype=tp.bfloat16, requires_grad=True)

            def fn(qt: tp.Tensor, kt: tp.Tensor, vt: tp.Tensor) -> tp.Tensor:
                t = qt.shape[2]
                qp = tp.arange(t, device=qt.device).unsqueeze(1)
                kp = tp.arange(t, device=qt.device).unsqueeze(0)
                allowed = (kp <= qp) & ((qp - kp) < 16)
                zero = tp.zeros((1, 1, t, t), dtype=qt.dtype, device=qt.device)
                neg_inf = tp.full((1, 1, t, t), float("-inf"), dtype=qt.dtype, device=qt.device)
                mask = tp.where(allowed.unsqueeze(0).unsqueeze(0), zero, neg_inf)
                return F.scaled_dot_product_attention(qt, kt, vt, attn_mask=mask, is_causal=False)

            compiled = tp.compile(fn)
            out = compiled(q, k, v)
            out.float().sum().backward()
            return out.detach().float(), q.grad.detach().float()

        tp.manual_seed(123)
        o_cold, g_cold = run_once()
        tp.compiler.reset()
        tp.manual_seed(123)
        o_warm, g_warm = run_once()
        assert tp.allclose(o_warm, o_cold, atol=1e-4, rtol=1e-4)
        assert tp.allclose(g_warm, g_cold, atol=1e-4, rtol=1e-4)


@pytest.mark.parametrize("device", DEVICES)
def test_aot_dynamic_backward_guard_recompilation(device: str) -> None:
    """Dynamic-shape backward must recompile cleanly when a dimension hits size 1."""
    tp.manual_seed(9)
    lin = nn.Linear(16, 16, bias=False).to(device)
    lin_ref = copy.deepcopy(lin)

    def fn(a: tp.Tensor, b: tp.Tensor) -> tp.Tensor:
        return lin(tp.cat([a, b], dim=0))

    def ref_fn(a: tp.Tensor, b: tp.Tensor) -> tp.Tensor:
        return lin_ref(tp.cat([a, b], dim=0))

    compiled = tp.compile(fn, dynamic=True)

    # First call uses sizes >= 2; second call shrinks `b` to size 1.
    for n_a, n_b in ((10, 6), (12, 4), (15, 1), (8, 1)):
        a_e = tp.randn(n_a, 16, device=device, requires_grad=True)
        b_e = tp.randn(n_b, 16, device=device, requires_grad=True)
        a_c = a_e.detach().clone().requires_grad_(True)
        b_c = b_e.detach().clone().requires_grad_(True)
        lin.zero_grad()
        lin_ref.zero_grad()

        y_e = ref_fn(a_e, b_e)
        y_c = compiled(a_c, b_c)
        assert tp.allclose(y_c, y_e, atol=1e-4, rtol=1e-4)
        y_e.sum().backward()
        y_c.sum().backward()
        assert tp.allclose(a_c.grad, a_e.grad, atol=1e-4, rtol=1e-4)
        assert tp.allclose(b_c.grad, b_e.grad, atol=1e-4, rtol=1e-4)
        assert tp.allclose(lin.weight.grad, lin_ref.weight.grad, atol=1e-4, rtol=1e-4)


@pytest.mark.parametrize("device", DEVICES)
def test_dynamic_nonzero_storage_offset_reuses_compiled_artifact(device: str) -> None:
    """Dynamic-shape inputs with varying non-zero storage offsets must reuse one artifact."""
    tp.manual_seed(13)
    base = tp.randn(32, 16, device=device)

    def fn(a: tp.Tensor, b: tp.Tensor) -> tp.Tensor:
        return F.silu(a) * b

    compiled = tp.compile(fn, dynamic=True)
    for off_a, off_b, n in ((2, 10, 5), (4, 16, 7), (1, 8, 4), (6, 20, 6)):
        a = base[off_a : off_a + n]
        b = base[off_b : off_b + n]
        assert a.storage_offset() > 0 and b.storage_offset() > 0
        got = compiled(a, b)
        want = fn(a, b)
        assert tp.allclose(got, want, atol=1e-5, rtol=1e-5)

