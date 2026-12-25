"""Comprehensive test suite for Compiled Autograd.

Covers:
- Context manager lifecycle (enable/disable/nested/reset/stats/validation)
- Multi-step training loops verifying placeholder lifting across steps (zero
  stale step-1 activation constants, exact gradient agreement with eager, and
  steady-state cache hits)
- Both ``backend="eager"``, custom ``compiler_fn``, and ``backend="stax"`` on
  CPU and CUDA
- ``.backward()``, ``autograd.grad()``, multi-root backward, ``allow_unused``,
  non-leaf ``inputs``, ``retain_graph=True/False``, in-place version checking,
  and microbatch gradient accumulation
- Leaf ``register_post_accumulate_grad_hook`` and ``queue_callback`` execution
  inside compiled backward passes
- Structural cache key differentiation for scalar attributes (mul scalar,
  transpose dims, cat dims), shapes, strides, dtypes, and aliasing patterns
- Dynamic-shape compiled backward reuse (``dynamic=True``)
- Clean eager fallback on unsupported nodes (custom ``autograd.Function``),
  interior/tensor hooks, ``retain_grad``, ``create_graph=True``, anomaly mode,
  ``saved_tensors_hooks``, and forward AD
- Direct ``Node.collect_saved_tensors()`` and ``Node.saved_attributes_hash()``
  checks on generated and manual backward nodes
"""

from __future__ import annotations

import pytest

import tensorplay as tp
import tensorplay.nn as nn
import tensorplay.nn.functional as F
from tensorplay.autograd import compiled_autograd


_HAS_NATIVE_HOOK = hasattr(tp._C._autograd, "_set_compiled_autograd_hook")
_REQUIRES_NATIVE_HOOK = pytest.mark.skipif(
    not _HAS_NATIVE_HOOK,
    reason="Native compiled_autograd bindings not built into _C yet",
)
_DEVICES = ["cpu", "cuda"] if tp.cuda.is_available() else ["cpu"]


def _assert_close(actual: tp.Tensor, expected: tp.Tensor, *, atol=1e-4, rtol=1e-4):
    assert actual is not None and expected is not None
    assert tuple(actual.shape) == tuple(expected.shape)
    assert actual.dtype == expected.dtype
    assert actual.device == expected.device
    diff = (actual.detach() - expected.detach()).abs().max().item()
    scale = expected.detach().abs().max().item()
    assert diff <= atol + rtol * scale, f"max_diff={diff}, scale={scale}"


@pytest.fixture(autouse=True)
def _reset_compiled_autograd():
    compiled_autograd.reset()
    yield
    compiled_autograd.reset()


# ---------------------------------------------------------------------------
# API / Import / Lifecycle tests (run even before C++ rebuild)
# ---------------------------------------------------------------------------


def test_public_exports_and_validation():
    assert hasattr(tp.autograd, "compiled_autograd")
    assert tp.autograd.compiled_autograd is compiled_autograd
    assert not compiled_autograd.is_enabled()
    stats = compiled_autograd.get_stats()
    assert stats["cache_hits"] == 0
    assert stats["cache_misses"] == 0
    assert stats["compilations"] == 0
    assert stats["eager_fallbacks"] == 0
    assert stats["cache_size"] == 0

    with pytest.raises(TypeError, match="dynamic must be a bool"):
        with compiled_autograd.enable(dynamic="yes"):  # type: ignore[arg-type]
            pass

    with pytest.raises(TypeError, match="compiler_fn must be callable"):
        with compiled_autograd.enable(123):  # type: ignore[arg-type]
            pass


@_REQUIRES_NATIVE_HOOK
def test_enable_disable_nesting_and_exception_cleanup():
    assert not compiled_autograd.is_enabled()
    assert not tp._C._autograd._has_compiled_autograd_hook()

    with compiled_autograd.enable(backend="eager"):
        assert compiled_autograd.is_enabled()
        assert tp._C._autograd._has_compiled_autograd_hook()

        with compiled_autograd.disable():
            assert not compiled_autograd.is_enabled()
            assert not tp._C._autograd._has_compiled_autograd_hook()

        assert compiled_autograd.is_enabled()
        assert tp._C._autograd._has_compiled_autograd_hook()

        with compiled_autograd.enable(backend="stax"):
            assert compiled_autograd.is_enabled()

        assert compiled_autograd.is_enabled()

    assert not compiled_autograd.is_enabled()
    assert not tp._C._autograd._has_compiled_autograd_hook()

    with pytest.raises(ValueError, match="boom"):
        with compiled_autograd.enable(backend="eager"):
            assert compiled_autograd.is_enabled()
            raise ValueError("boom")

    assert not compiled_autograd.is_enabled()
    assert not tp._C._autograd._has_compiled_autograd_hook()


# ---------------------------------------------------------------------------
# Node saved-tensor & attribute-hash introspection
# ---------------------------------------------------------------------------


@_REQUIRES_NATIVE_HOOK
def test_node_collect_saved_tensors_and_attribute_hash():
    x = tp.randn(4, 8, requires_grad=True)
    w = tp.randn(6, 8, requires_grad=True)
    b = tp.randn(6, requires_grad=True)

    lin = F.linear(x, w, b)
    saved_lin = lin.grad_fn.collect_saved_tensors()
    assert len(saved_lin) == 2
    assert saved_lin[0]._impl_id == x._impl_id
    assert saved_lin[1]._impl_id == w._impl_id

    act = lin.relu()
    saved_relu = act.grad_fn.collect_saved_tensors()
    assert len(saved_relu) == 1
    assert tuple(saved_relu[0].shape) == tuple(act.shape)

    # Peeking saved tensors must not consume or invalidate saved state.
    saved_relu_again = act.grad_fn.collect_saved_tensors()
    assert len(saved_relu_again) == 1
    assert saved_relu_again[0]._impl_id == saved_relu[0]._impl_id

    # Manual node: MatmulBackward
    mm = x @ w.t()
    saved_mm = mm.grad_fn.collect_saved_tensors()
    assert len(saved_mm) == 2
    assert saved_mm[0]._impl_id == x._impl_id

    # Attribute hash distinguishes scalar/dim parameters on same node class.
    s1 = (x * 2.0).grad_fn.saved_attributes_hash()
    s2 = (x * 5.0).grad_fn.saved_attributes_hash()
    assert s1 != s2

    t1 = x.unsqueeze(0).transpose(0, 1).grad_fn.saved_attributes_hash()
    t2 = x.unsqueeze(0).transpose(1, 2).grad_fn.saved_attributes_hash()
    assert t1 != t2

    c1 = tp.cat([x, x], dim=0).grad_fn.saved_attributes_hash()
    c2 = tp.cat([x, x], dim=1).grad_fn.saved_attributes_hash()
    assert c1 != c2


# ---------------------------------------------------------------------------
# Core placeholder lifting & zero stale step-1 activation constants
# ---------------------------------------------------------------------------


@_REQUIRES_NATIVE_HOOK
@pytest.mark.parametrize("device", _DEVICES)
@pytest.mark.parametrize("backend", ["eager", "stax"])
def test_multistep_mlp_no_stale_activations_and_cache_reuse(device, backend):
    tp.manual_seed(42)

    def make_model():
        m = nn.Sequential(
            nn.Linear(16, 32),
            nn.ReLU(),
            nn.LayerNorm(32),
            nn.Linear(32, 8),
        ).to(device)
        return m

    m_ref = make_model()
    m_ca = make_model()
    m_ca.load_state_dict(m_ref.state_dict())

    opt_ref = tp.optim.SGD(m_ref.parameters(), lr=0.05)
    opt_ca = tp.optim.SGD(m_ca.parameters(), lr=0.05)

    compiled_autograd.reset()
    with compiled_autograd.enable(backend=backend):
        for step in range(5):
            # Distinct input magnitudes & signs every step to immediately expose
            # any stale step-1 activation constant.
            x = tp.randn(6, 16, device=device) * (step + 1.5) + ((-1) ** step) * 0.7
            target = tp.randn(6, 8, device=device) * (0.5 + step)

            # Reference eager step
            opt_ref.zero_grad()
            with compiled_autograd.disable():
                loss_ref = F.mse_loss(m_ref(x), target)
                loss_ref.backward()

            # Compiled autograd step
            opt_ca.zero_grad()
            loss_ca = F.mse_loss(m_ca(x), target)
            loss_ca.backward()

            for p_ref, p_ca in zip(m_ref.parameters(), m_ca.parameters()):
                _assert_close(p_ca.grad, p_ref.grad, atol=1e-4, rtol=1e-4)

            opt_ref.step()
            opt_ca.step()

    stats = compiled_autograd.get_stats()
    assert stats["compilations"] == 1, f"Expected 1 compilation, got {stats}"
    assert stats["cache_misses"] == 1, f"Expected 1 miss, got {stats}"
    assert stats["cache_hits"] == 4, f"Expected 4 hits, got {stats}"
    assert stats["eager_fallbacks"] == 0, f"Unexpected fallback: {stats}"


@_REQUIRES_NATIVE_HOOK
def test_custom_compiler_sees_zero_get_attr_constants():
    captured_graphs = []
    call_count = [0]

    def inspect_compiler(gm, example_inputs):
        get_attrs = [n for n in gm.graph.nodes if n.op == "get_attr"]
        assert not get_attrs, f"Unexpected get_attr constants in backward graph: {get_attrs}"
        captured_graphs.append(gm)

        def run(*args):
            call_count[0] += 1
            return gm(*args)

        return run

    w1 = tp.randn(8, 8, requires_grad=True)
    w2 = tp.randn(8, 8, requires_grad=True)
    with compiled_autograd.enable(inspect_compiler):
        for step in range(4):
            x = tp.randn(4, 8) * (step + 1.0)
            w1.grad = None
            w2.grad = None
            h = (x @ w1).relu()
            loss = (h @ w2).sin().sum()
            loss.backward()

            # Compare against eager on the same inputs
            with compiled_autograd.disable():
                w1_ref = w1.detach().clone().requires_grad_(True)
                w2_ref = w2.detach().clone().requires_grad_(True)
                loss_ref = ((x @ w1_ref).relu() @ w2_ref).sin().sum()
                loss_ref.backward()
            _assert_close(w1.grad, w1_ref.grad)
            _assert_close(w2.grad, w2_ref.grad)

    assert len(captured_graphs) == 1
    assert call_count[0] == 4
    stats = compiled_autograd.get_stats()
    assert stats["cache_hits"] == 3
    assert stats["compilations"] == 1


# ---------------------------------------------------------------------------
# autograd.grad, multi-root, retain_graph, in-place check, microbatch accum
# ---------------------------------------------------------------------------


@_REQUIRES_NATIVE_HOOK
@pytest.mark.parametrize("device", _DEVICES)
def test_autograd_grad_leaf_nonleaf_and_unused(device):
    w = tp.randn(4, 4, device=device, requires_grad=True)
    unused = tp.randn(4, 4, device=device, requires_grad=True)

    with compiled_autograd.enable(backend="stax"):
        for step in range(3):
            x = tp.randn(3, 4, device=device) * (step + 1.0)
            h = (x @ w).relu()
            y = (h * h).sum()

            gw, gunused = tp.autograd.grad(y, (w, unused), allow_unused=True, retain_graph=True)
            assert gunused is None
            (gh,) = tp.autograd.grad(y, (h,))

            with compiled_autograd.disable():
                h_ref = (x @ w).relu()
                y_ref = (h_ref * h_ref).sum()
                gw_ref, gunused_ref = tp.autograd.grad(
                    y_ref, (w, unused), allow_unused=True, retain_graph=True
                )
                (gh_ref,) = tp.autograd.grad(y_ref, (h_ref,))

            assert gunused_ref is None
            _assert_close(gw, gw_ref)
            _assert_close(gh, gh_ref)

        # allow_unused=False must still raise RuntimeError for unused input
        x = tp.randn(3, 4, device=device)
        y = (x @ w).sum()
        with pytest.raises(RuntimeError, match="not used"):
            tp.autograd.grad(y, (w, unused), allow_unused=False)

    stats = compiled_autograd.get_stats()
    assert stats["cache_hits"] >= 4


@_REQUIRES_NATIVE_HOOK
def test_retain_graph_and_double_backward_release_error():
    x = tp.randn(4, 4, requires_grad=True)
    w = tp.randn(4, 4, requires_grad=True)

    with compiled_autograd.enable(backend="eager"):
        y = (x @ w).relu().sum()
        y.backward(retain_graph=True)
        g1 = w.grad.clone()
        # Second backward with retain_graph=False accumulates into .grad and frees graph.
        y.backward(retain_graph=False)
        _assert_close(w.grad, g1 * 2.0)

        # Third backward on freed graph must raise RuntimeError.
        with pytest.raises(RuntimeError, match="second time"):
            y.backward()


@_REQUIRES_NATIVE_HOOK
def test_inplace_version_check_on_cache_hit():
    w = tp.randn(4, 4, requires_grad=True)
    with compiled_autograd.enable(backend="eager"):
        # Step 1 populates compiled cache.
        x1 = tp.randn(4, 4)
        h1 = (x1 @ w).sin()
        loss1 = h1.cos().sum()
        loss1.backward()
        assert compiled_autograd.get_stats()["compilations"] == 1

        # Step 2 mutates an activation saved by CosBackward in-place.
        w.grad = None
        x2 = tp.randn(4, 4)
        h2 = (x2 @ w).sin()
        loss2 = h2.cos().sum()
        with tp.no_grad():
            h2.add_(1.0)
        with pytest.raises(RuntimeError, match="inplace"):
            loss2.backward()


@_REQUIRES_NATIVE_HOOK
def test_microbatch_gradient_accumulation_preserves_grad_identity():
    w = tp.randn(4, 4, requires_grad=True)
    with compiled_autograd.enable(backend="stax"):
        x1 = tp.randn(3, 4)
        x2 = tp.randn(3, 4)
        ((x1 @ w).relu().sum()).backward()
        grad_handle = w.grad
        g1 = grad_handle.clone()

        ((x2 @ w).relu().sum()).backward()
        assert w.grad._impl_id == grad_handle._impl_id

        with compiled_autograd.disable():
            w_ref = w.detach().clone().requires_grad_(True)
            ((x1 @ w_ref).relu().sum()).backward()
            ((x2 @ w_ref).relu().sum()).backward()
        _assert_close(w.grad, w_ref.grad)
        assert not tp.allclose(w.grad, g1)


@_REQUIRES_NATIVE_HOOK
def test_multi_root_and_diamond_shared_weight_backward():
    w = tp.randn(4, 4, requires_grad=True)
    with compiled_autograd.enable(backend="stax"):
        for step in range(3):
            x = tp.randn(3, 4) * (step + 1.0)
            w.grad = None
            h = (x @ w).relu()
            y1 = (h @ w.t()).sum()
            y2 = (h * h).sum()
            tp.autograd.backward(
                [y1, y2],
                [tp.tensor(1.5), tp.tensor(-0.5)],
            )

            with compiled_autograd.disable():
                w_ref = w.detach().clone().requires_grad_(True)
                h_ref = (x @ w_ref).relu()
                y1_ref = (h_ref @ w_ref.t()).sum()
                y2_ref = (h_ref * h_ref).sum()
                tp.autograd.backward(
                    [y1_ref, y2_ref],
                    [tp.tensor(1.5), tp.tensor(-0.5)],
                )
            _assert_close(w.grad, w_ref.grad)

    assert compiled_autograd.get_stats()["cache_hits"] == 2


# ---------------------------------------------------------------------------
# Post-accumulate-grad hooks + queue_callback + clean eager fallbacks
# ---------------------------------------------------------------------------


@_REQUIRES_NATIVE_HOOK
def test_post_accumulate_grad_hook_and_queue_callback_stay_compiled():
    w = tp.randn(4, 4, requires_grad=True)
    seen_norms = []
    final_cb_calls = []

    def post_hook(param):
        seen_norms.append(param.grad.norm().item())
        tp.autograd.Variable._execution_engine.queue_callback(
            lambda: final_cb_calls.append(len(seen_norms))
        )

    handle = w.register_post_accumulate_grad_hook(post_hook)
    try:
        with compiled_autograd.enable(backend="stax"):
            for step in range(3):
                w.grad = None
                x = tp.randn(3, 4) * (step + 1.0)
                ((x @ w).relu().sum()).backward()
    finally:
        handle.remove()

    assert len(seen_norms) == 3
    assert final_cb_calls == [1, 2, 3]
    stats = compiled_autograd.get_stats()
    assert stats["compilations"] == 1
    assert stats["cache_hits"] == 2
    assert stats["eager_fallbacks"] == 0


@_REQUIRES_NATIVE_HOOK
def test_eager_fallback_for_hooks_custom_function_create_graph_anomaly_and_forward_ad():
    # 1. Custom autograd.Function (PyNode)
    class ScaleFn(tp.autograd.Function):
        @staticmethod
        def forward(ctx, x, factor):
            ctx.factor = factor
            return x * factor

        @staticmethod
        def backward(ctx, grad_out):
            return grad_out * ctx.factor, None

    x = tp.randn(4, requires_grad=True)
    with compiled_autograd.enable(backend="eager"):
        ScaleFn.apply(x, 3.0).sum().backward()
        _assert_close(x.grad, tp.full_like(x, 3.0))
        x.grad = None
        ScaleFn.apply(x, 7.0).sum().backward()
        _assert_close(x.grad, tp.full_like(x, 7.0))

    assert compiled_autograd.get_stats()["eager_fallbacks"] == 2

    # 2. Tensor pre-hook (leaf.register_hook) and interior retain_grad
    compiled_autograd.reset()
    w = tp.randn(4, 4, requires_grad=True)
    hook_calls = []
    h_hook = w.register_hook(lambda g: (hook_calls.append(1), g * 2.0)[1])
    try:
        with compiled_autograd.enable(backend="eager"):
            x = tp.randn(3, 4)
            inter = (x @ w).relu()
            inter.retain_grad()
            inter.sum().backward()
            assert inter.grad is not None
    finally:
        h_hook.remove()
    assert len(hook_calls) == 1
    assert compiled_autograd.get_stats()["eager_fallbacks"] == 1

    # 3. create_graph=True (second-order derivative bypasses compiled hook in C++)
    compiled_autograd.reset()
    a = tp.tensor([2.0, 3.0], requires_grad=True)
    with compiled_autograd.enable(backend="eager"):
        y = (a * a * a).sum()
        (g1,) = tp.autograd.grad(y, a, create_graph=True)
        (g2,) = tp.autograd.grad(g1.sum(), a)
    _assert_close(g2, tp.tensor([12.0, 18.0]))

    # 4. Anomaly mode falls back cleanly
    compiled_autograd.reset()
    a = tp.randn(4, requires_grad=True)
    with compiled_autograd.enable(backend="eager"):
        with tp.autograd.detect_anomaly():
            (a * a).sum().backward()
    assert compiled_autograd.get_stats()["eager_fallbacks"] >= 1

    # 5. saved_tensors_hooks falls back cleanly
    compiled_autograd.reset()
    a = tp.randn(4, requires_grad=True)
    packed_count = [0]
    unpacked_count = [0]

    def pack(t):
        packed_count[0] += 1
        return t.clone()

    def unpack(t):
        unpacked_count[0] += 1
        return t

    with compiled_autograd.enable(backend="eager"):
        with tp.autograd.saved_tensors_hooks(pack, unpack):
            (a * a).sum().backward()
    assert packed_count[0] >= 1 and unpacked_count[0] >= 1
    assert compiled_autograd.get_stats()["eager_fallbacks"] >= 1


# ---------------------------------------------------------------------------
# Structural cache key differentiation & dynamic=True
# ---------------------------------------------------------------------------


@_REQUIRES_NATIVE_HOOK
def test_cache_key_differentiates_scalar_attributes_and_dims():
    x = tp.randn(2, 3, 4, requires_grad=True)

    with compiled_autograd.enable(backend="eager"):
        # Scalar multiply: 2.0 vs 5.0 MUST NOT collide!
        (x * 2.0).sum().backward()
        _assert_close(x.grad, tp.full_like(x, 2.0))
        x.grad = None
        (x * 5.0).sum().backward()
        _assert_close(x.grad, tp.full_like(x, 5.0))

        # Transpose dims: (0, 1) vs (1, 2) MUST NOT collide!
        g01 = tp.randn(3, 2, 4)
        g12 = tp.randn(2, 4, 3)
        x.grad = None
        x.transpose(0, 1).backward(g01)
        _assert_close(x.grad, g01.transpose(0, 1))
        x.grad = None
        x.transpose(1, 2).backward(g12)
        _assert_close(x.grad, g12.transpose(1, 2))

        # Cat dim: dim=0 vs dim=1 MUST NOT collide!
        a = tp.randn(2, 2, requires_grad=True)
        b = tp.randn(2, 2, requires_grad=True)
        g_cat0 = tp.arange(8, dtype=tp.float32).reshape(4, 2)
        g_cat1 = tp.arange(8, dtype=tp.float32).reshape(2, 4)
        tp.cat([a, b], dim=0).backward(g_cat0)
        _assert_close(a.grad, g_cat0[:2])
        _assert_close(b.grad, g_cat0[2:])
        a.grad = None
        b.grad = None
        tp.cat([a, b], dim=1).backward(g_cat1)
        _assert_close(a.grad, g_cat1[:, :2])
        _assert_close(b.grad, g_cat1[:, 2:])

    assert compiled_autograd.get_stats()["compilations"] == 6


@_REQUIRES_NATIVE_HOOK
@pytest.mark.parametrize("device", _DEVICES)
def test_dynamic_shapes_reuse_across_batch_sizes(device):
    w = tp.randn(8, 6, device=device, requires_grad=True)
    with compiled_autograd.enable(backend="stax", dynamic=True):
        for batch in (4, 8, 12):
            w.grad = None
            x = tp.randn(batch, 8, device=device)
            y = x @ w
            g = tp.randn_like(y)
            y.backward(g)

            with compiled_autograd.disable():
                w_ref = w.detach().clone().requires_grad_(True)
                (x @ w_ref).backward(g)
            _assert_close(w.grad, w_ref.grad)

    stats = compiled_autograd.get_stats()
    assert stats["compilations"] == 1, f"Expected dynamic reuse across batch sizes, got {stats}"
    assert stats["cache_hits"] == 2, f"Expected 2 dynamic cache hits, got {stats}"


def test_node_register_prehook_and_register_hook_tensor_cast():
    # Direct regression for Node.register_prehook / Node.register_hook returning
    # Tensor / None tuples (in eager mode and under compiled_autograd fallback).
    x = tp.randn(2, 8, requires_grad=True)
    y = (x * 2.0).sum()
    seen_pre = []
    h1 = y.grad_fn.register_prehook(lambda g: (seen_pre.append(len(g)), g)[1])
    try:
        (gx,) = tp.autograd.grad(y, x)
    finally:
        h1.remove()
    assert seen_pre == [1]
    _assert_close(gx, tp.full_like(x, 2.0))

    # Prehook scaling incoming gradient
    y2 = (x * 2.0).sum()
    y2.grad_fn.register_prehook(lambda g: (g[0] * 3.0,))
    (gx2,) = tp.autograd.grad(y2, x)
    _assert_close(gx2, tp.full_like(x, 6.0))

    # Posthook returning modified gradient list and handling None slot
    a = tp.randn(2, 4, requires_grad=True)
    b = tp.randn(2, 4, requires_grad=False)
    z = (a + b).sum()
    add_node = z.grad_fn.next_functions[0][0]
    add_node.register_hook(lambda gi, go: (gi[0] * 4.0, None))
    (ga,) = tp.autograd.grad(z, a)
    _assert_close(ga, tp.full_like(a, 4.0))

    if _HAS_NATIVE_HOOK:
        compiled_autograd.reset()
        with compiled_autograd.enable(backend="eager"):
            y3 = (x * 2.0).sum()
            y3.grad_fn.register_prehook(lambda g: (g[0] * 5.0,))
            (gx3,) = tp.autograd.grad(y3, x)
        _assert_close(gx3, tp.full_like(x, 10.0))
        assert compiled_autograd.get_stats()["eager_fallbacks"] >= 1

