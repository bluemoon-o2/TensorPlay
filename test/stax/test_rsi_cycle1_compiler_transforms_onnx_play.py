"""Integration tests for compiler frontend, functional transforms, ONNX ops, and .play quantized serialization."""

from __future__ import annotations

import io
import math
import pickle

import numpy as np
import onnx
import pytest

import tensorplay as tp
import tensorplay.nn.functional as F
from tensorplay.compiler.backends.stax.backend import stax
from tensorplay.export import export as tp_export
from tensorplay.export.dynamic_shapes import Dim
from tensorplay.export.play import inspect_play, load_play, save_play
from tensorplay.func import grad, hessian, jacfwd, jacrev, jvp, vjp, vmap
from tensorplay.graph._utils import GraphCaptureError

try:
    import onnxruntime as ort
except ImportError:
    ort = None


def _counting_backend(artifacts: list):
    def backend(gm, inputs, **kwargs):
        artifact = stax(gm, inputs, **kwargs)
        artifacts.append(artifact)
        return artifact

    backend.lowers_operator_graphs = True
    backend.supports_symbolic_shapes = True
    backend.trace_decompositions = stax.trace_decompositions
    return backend


# ---------------------------------------------------------------------------
# 1. Compiler frontend: mark_dynamic
# ---------------------------------------------------------------------------


class TestMarkDynamic:
    def test_mark_dynamic_single_dim_reuses_artifact_without_dynamic_true(self):
        artifacts = []
        prev_auto = tp.compiler.config.automatic_dynamic_shapes
        tp.compiler.config.automatic_dynamic_shapes = False
        try:
            compiled = tp.compile(
                lambda x: x * 2.0 + 1.0,
                backend=_counting_backend(artifacts),
                strict_native=True,
            )
            x0 = tp.randn(4, 8)
            tp.compiler.mark_dynamic(x0, 0)
            assert tp.allclose(compiled(x0), x0 * 2.0 + 1.0)
            for rows in (6, 10, 16):
                val = tp.randn(rows, 8)
                assert tp.allclose(compiled(val), val * 2.0 + 1.0)
            assert len(artifacts) == 1

            # Changing the unmarked static dimension triggers a new artifact.
            changed = tp.randn(6, 12)
            assert tp.allclose(compiled(changed), changed * 2.0 + 1.0)
            assert len(artifacts) == 2
        finally:
            tp.compiler.config.automatic_dynamic_shapes = prev_auto

    def test_mark_dynamic_with_min_max_bounds(self):
        artifacts = []
        prev_auto = tp.compiler.config.automatic_dynamic_shapes
        tp.compiler.config.automatic_dynamic_shapes = False
        try:
            compiled = tp.compile(
                lambda x: x.relu() + 3.0,
                backend=_counting_backend(artifacts),
                strict_native=True,
            )
            x0 = tp.randn(4, 6)
            tp.compiler.mark_dynamic(x0, 0, min=2, max=16)
            assert tp.allclose(compiled(x0), x0.relu() + 3.0)
            for rows in (2, 8, 16):
                val = tp.randn(rows, 6)
                assert tp.allclose(compiled(val), val.relu() + 3.0)
            assert len(artifacts) == 1

            # Exceeding max=16 misses the bounded guard and compiles a new variant.
            over = tp.randn(20, 6)
            assert tp.allclose(compiled(over), over.relu() + 3.0)
            assert len(artifacts) == 2
        finally:
            tp.compiler.config.automatic_dynamic_shapes = prev_auto

    def test_mark_dynamic_rejects_example_violating_bounds(self):
        compiled = tp.compile(
            lambda x: x + 1.0,
            backend=_counting_backend([]),
        )
        x = tp.randn(2, 4)
        tp.compiler.mark_dynamic(x, 0, min=4, max=12)
        with pytest.raises(ValueError, match="violates min=4"):
            compiled(x)

    def test_mark_dynamic_multiple_and_negative_axes(self):
        artifacts = []
        prev_auto = tp.compiler.config.automatic_dynamic_shapes
        tp.compiler.config.automatic_dynamic_shapes = False
        try:
            compiled = tp.compile(
                lambda x: (x + 1.0) * 0.5,
                backend=_counting_backend(artifacts),
            )
            x0 = tp.randn(3, 5, 7)
            tp.compiler.mark_dynamic(x0, [0, -1])
            assert tp.allclose(compiled(x0), (x0 + 1.0) * 0.5)
            x1 = tp.randn(6, 5, 11)
            assert tp.allclose(compiled(x1), (x1 + 1.0) * 0.5)
            assert len(artifacts) == 1
        finally:
            tp.compiler.config.automatic_dynamic_shapes = prev_auto

    def test_mark_dynamic_overrides_mark_static(self):
        artifacts = []
        x0 = tp.randn(4, 6)
        tp.compiler.mark_static(x0, 0)
        tp.compiler.mark_dynamic(x0, 0)
        compiled = tp.compile(
            lambda x: x * 3.0,
            backend=_counting_backend(artifacts),
        )
        assert tp.allclose(compiled(x0), x0 * 3.0)
        x1 = tp.randn(9, 6)
        assert tp.allclose(compiled(x1), x1 * 3.0)
        assert len(artifacts) == 1

    def test_mark_dynamic_validation_errors(self):
        x = tp.randn(4, 4)
        with pytest.raises(TypeError):
            tp.compiler.mark_dynamic(123, 0)
        with pytest.raises(IndexError):
            tp.compiler.mark_dynamic(x, 5)
        with pytest.raises(ValueError):
            tp.compiler.mark_dynamic(x, 0, min=10, max=5)
        with pytest.raises(ValueError):
            tp.compiler.mark_dynamic(x, 0, min=-1)

        tp.compiler.mark_dynamic(x, 0)
        compiled_static = tp.compile(
            lambda t: t + 1.0,
            backend=_counting_backend([]),
            dynamic=False,
        )
        with pytest.raises(RuntimeError, match="dynamic=False"):
            compiled_static(x)

        def bad_inside_capture(t):
            tp.compiler.mark_dynamic(t, 0)
            return t + 1.0

        compiled_bad = tp.compile(
            bad_inside_capture,
            backend=_counting_backend([]),
            dynamic=True,
        )
        with pytest.raises(GraphCaptureError, match="mark_dynamic"):
            compiled_bad(tp.randn(4, 4))

    @pytest.mark.skipif(not tp.cuda.is_available(), reason="CUDA required")
    def test_mark_dynamic_cuda_multiple_sizes_no_recompile(self):
        artifacts = []
        prev_auto = tp.compiler.config.automatic_dynamic_shapes
        tp.compiler.config.automatic_dynamic_shapes = False
        try:
            compiled = tp.compile(
                lambda x: x.sin() + x * 0.5,
                backend=_counting_backend(artifacts),
                strict_native=True,
            )
            x0 = tp.randn(4, 16, device="cuda")
            tp.compiler.mark_dynamic(x0, 0, min=2, max=64)
            assert tp.allclose(compiled(x0), x0.sin() + x0 * 0.5, atol=1e-5)
            for rows in (8, 16, 32):
                val = tp.randn(rows, 16, device="cuda")
                assert tp.allclose(compiled(val), val.sin() + val * 0.5, atol=1e-5)
            assert len(artifacts) == 1
        finally:
            tp.compiler.config.automatic_dynamic_shapes = prev_auto


# ---------------------------------------------------------------------------
# 2. CUDAGraphTrees: cudagraph_mark_step_begin
# ---------------------------------------------------------------------------


class TestCudagraphMarkStepBegin:
    def test_step_counter_and_tree_root_reset(self):
        from tensorplay.compiler.backends import cudagraph_trees

        class _FakeGraph:
            def capture_begin(self, *args, **kwargs):
                pass

            def capture_end(self):
                pass

            def replay(self):
                pass

            def reset(self):
                pass

        class _FakeNative:
            CUDAGraph = _FakeGraph

            @staticmethod
            def graph_pool_handle():
                return 7

        manager = cudagraph_trees.CUDAGraphTreeManager(native=_FakeNative())
        a = tp.randn(2, 3)
        b = tp.randn(4, 3)

        before_epoch = cudagraph_trees.current_step_epoch()
        n1 = manager.capture("k1", lambda t: t + 1.0, a)
        assert n1.parent is manager._root

        # Without a step boundary, a second capture chains beneath n1.
        n2 = manager.capture("k2", lambda t: t * 2.0, b)
        assert n2.parent is n1

        # Marking a new step resets the cursor to root for subsequent recordings.
        tp.compiler.cudagraph_mark_step_begin()
        assert cudagraph_trees.current_step_epoch() == before_epoch + 1
        assert manager._last is None

        c = tp.randn(3, 3)
        n3 = manager.capture("k3", lambda t: t - 1.0, c)
        assert n3.parent is manager._root

    @pytest.mark.skipif(not tp.cuda.is_available(), reason="CUDA required")
    def test_cuda_multistep_inference_with_mark_step_begin(self):
        model = tp.nn.Sequential(
            tp.nn.Linear(16, 32),
            tp.nn.ReLU(),
            tp.nn.Linear(32, 8),
        ).to("cuda").eval()

        compiled = tp.compile(model, backend="stax", mode="reduce-overhead")
        with tp.no_grad():
            for _ in range(6):
                tp.compiler.cudagraph_mark_step_begin()
                x = tp.randn(4, 16, device="cuda")
                y_compiled = compiled(x)
                y_eager = model(x)
                assert tp.allclose(y_compiled, y_eager, atol=1e-4, rtol=1e-4)

    @pytest.mark.skipif(not tp.cuda.is_available(), reason="CUDA required")
    def test_cuda_multistep_training_with_mark_step_begin(self):
        tp.manual_seed(42)
        eager_model = tp.nn.Sequential(
            tp.nn.Linear(16, 32),
            tp.nn.ReLU(),
            tp.nn.Linear(32, 4),
        ).to("cuda")
        compiled_model = tp.nn.Sequential(
            tp.nn.Linear(16, 32),
            tp.nn.ReLU(),
            tp.nn.Linear(32, 4),
        ).to("cuda")
        compiled_model.load_state_dict(eager_model.state_dict())

        opt_eager = tp.optim.SGD(eager_model.parameters(), lr=0.05)
        opt_compiled = tp.optim.SGD(compiled_model.parameters(), lr=0.05)
        step_fn = tp.compile(compiled_model, backend="stax", mode="reduce-overhead")

        for _ in range(5):
            tp.compiler.cudagraph_mark_step_begin()
            x = tp.randn(8, 16, device="cuda")
            target = tp.randn(8, 4, device="cuda")

            opt_eager.zero_grad()
            loss_eager = ((eager_model(x) - target) ** 2).mean()
            loss_eager.backward()
            opt_eager.step()

            opt_compiled.zero_grad()
            loss_compiled = ((step_fn(x) - target) ** 2).mean()
            loss_compiled.backward()
            opt_compiled.step()

            assert tp.allclose(loss_compiled, loss_eager, atol=1e-4, rtol=1e-4)


# ---------------------------------------------------------------------------
# 3. Stax conv.py lowering registration
# ---------------------------------------------------------------------------


class TestConvLoweringRegistration:
    def test_convolution_default_not_shadowed_by_13arg_underscore_conv(self):
        from tensorplay.compiler.backends.stax.op_lowerings import LOWERINGS
        from tensorplay.compiler.backends.stax.templates import conv

        assert LOWERINGS["convolution.default"] is conv.convolution
        assert LOWERINGS["_convolution.default"] is conv._convolution
        assert LOWERINGS["convolution.default"] is not LOWERINGS["_convolution.default"]

    @pytest.mark.parametrize(
        "device",
        ["cpu"] + (["cuda"] if tp.cuda.is_available() else []),
    )
    def test_conv2d_compiles_cleanly_forward_and_backward(self, device):
        layer = tp.nn.Conv2d(3, 6, kernel_size=3, padding=1).to(device)
        compiled = tp.compile(layer, backend="stax")

        x = tp.randn(2, 3, 8, 8, device=device, requires_grad=True)
        y_compiled = compiled(x)
        x_ref = x.detach().clone().requires_grad_(True)
        y_eager = layer(x_ref)
        assert tp.allclose(y_compiled, y_eager, atol=1e-4, rtol=1e-4)

        y_compiled.sum().backward()
        gx_compiled = x.grad.detach().clone()
        gw_compiled = layer.weight.grad.detach().clone()

        layer.zero_grad()
        y_eager.sum().backward()
        assert tp.allclose(gx_compiled, x_ref.grad, atol=1e-4, rtol=1e-4)
        assert tp.allclose(gw_compiled, layer.weight.grad, atol=1e-4, rtol=1e-4)


# ---------------------------------------------------------------------------
# 4. Functional transforms: hessian, saved_tensors_hooks guard, Function.vmap
# ---------------------------------------------------------------------------


class TestFunctionalTransformsAndAutogradVmap:
    def test_hessian_uses_forward_over_reverse_by_default(self):
        jvp_calls = []

        class TrackedCube(tp.autograd.Function):
            generate_vmap_rule = True

            @staticmethod
            def forward(x):
                return x * x * x

            @staticmethod
            def setup_context(ctx, inputs, output):
                (x,) = inputs
                ctx.save_for_backward(x)

            @staticmethod
            def backward(ctx, g):
                (x,) = ctx.saved_tensors
                return g * 3.0 * x * x

            @staticmethod
            def jvp(ctx, gx):
                jvp_calls.append(True)
                (x,) = ctx.saved_tensors
                return gx * 3.0 * x * x

        x = tp.tensor([1.0, -2.0, 3.0])
        h = hessian(lambda t: TrackedCube.apply(t).sum())(x)
        expected = tp.diag(6.0 * x)
        assert tp.allclose(h, expected, atol=1e-5)
        assert len(jvp_calls) >= 1

    def test_hessian_falls_back_when_forward_ad_not_implemented(self):
        fallback_triggered = []

        class ReverseOnlyCube(tp.autograd.Function):
            generate_vmap_rule = True

            @staticmethod
            def forward(ctx, x):
                ctx.save_for_backward(x)
                return x * x * x

            @staticmethod
            def backward(ctx, g):
                (x,) = ctx.saved_tensors
                return g * 3.0 * x * x

            @staticmethod
            def jvp(ctx, gx):
                fallback_triggered.append(True)
                raise NotImplementedError("forward AD not implemented")

        x = tp.tensor([1.5, -2.5, 0.5])
        h = hessian(lambda t: ReverseOnlyCube.apply(t).sum())(x)
        expected = tp.diag(6.0 * x)
        assert tp.allclose(h, expected, atol=1e-5)
        assert len(fallback_triggered) >= 1

    def test_hessian_analytic_coupled_and_multi_arg(self):
        def f(x, y):
            return (x * x * y).sum() + (x[0] * y[1]) * 2.0

        x = tp.tensor([1.0, 2.0])
        y = tp.tensor([3.0, -1.0])
        (h_xx, h_xy), (h_yx, h_yy) = hessian(f, argnums=(0, 1))(x, y)
        assert tp.allclose(h_xx, tp.tensor([[6.0, 0.0], [0.0, -2.0]]))
        assert tp.allclose(h_xy, tp.tensor([[2.0, 2.0], [0.0, 4.0]]))
        assert tp.allclose(h_yx, h_xy.t())
        assert tp.allclose(h_yy, tp.zeros(2, 2))

    def test_saved_tensors_hooks_rejected_under_grad_and_vjp(self):
        x = tp.tensor([1.0, 2.0, 3.0])
        with tp.autograd.graph.saved_tensors_hooks(lambda t: t, lambda t: t):
            with pytest.raises(RuntimeError, match="saved tensor hooks"):
                grad(lambda t: (t * t).sum())(x)
            with pytest.raises(RuntimeError, match="saved tensor hooks"):
                vjp(lambda t: t * t, x)

    def test_custom_function_overridden_vmap_and_vmap_grad(self):
        seen_infos = []

        class CustomSinShift(tp.autograd.Function):
            @staticmethod
            def forward(ctx, x, shift):
                ctx.save_for_backward(x)
                ctx.shift = shift
                return x.sin() + shift

            @staticmethod
            def backward(ctx, g):
                (x,) = ctx.saved_tensors
                return g * x.cos(), None

            @staticmethod
            def vmap(info, in_dims, x, shift):
                seen_infos.append((info.batch_size, info.randomness, in_dims))
                return CustomSinShift.apply(x, shift), in_dims[0]

        x = tp.randn(5, 4)
        for randomness in ("error", "same", "different"):
            y = vmap(lambda t: CustomSinShift.apply(t, 2.0), randomness=randomness)(x)
            assert tp.allclose(y, x.sin() + 2.0)
        assert [item[:2] for item in seen_infos] == [
            (5, "error"),
            (5, "same"),
            (5, "different"),
        ]
        assert all(item[2] == (0, None) for item in seen_infos)

        # Non-zero batch dimension and composition with grad
        xt = tp.randn(4, 5)
        y_dim1 = vmap(lambda t: CustomSinShift.apply(t, 1.5), in_dims=1, out_dims=1)(xt)
        assert tp.allclose(y_dim1, xt.sin() + 1.5)

        g_vmap_grad = vmap(grad(lambda t: CustomSinShift.apply(t, 2.0).sum()))(x)
        assert tp.allclose(g_vmap_grad, x.cos())

        g_grad_vmap = grad(lambda t: vmap(lambda r: CustomSinShift.apply(r, 2.0))(t).sum())(x)
        assert tp.allclose(g_grad_vmap, x.cos())

    def test_custom_function_generate_vmap_rule_setup_context(self):
        class AutoAffine(tp.autograd.Function):
            generate_vmap_rule = True

            @staticmethod
            def forward(x, w):
                return x * w + (x ** 2) * 0.5

            @staticmethod
            def setup_context(ctx, inputs, output):
                x, w = inputs
                ctx.save_for_backward(x, w)

            @staticmethod
            def backward(ctx, g):
                x, w = ctx.saved_tensors
                return g * (w + x), g * x

            @staticmethod
            def jvp(ctx, gx, gw):
                x, w = ctx.saved_tensors
                return gx * (w + x) + gw * x

        x = tp.randn(6, 4)
        w = tp.randn(4)
        expected_out = x * w + (x ** 2) * 0.5

        assert tp.allclose(vmap(AutoAffine.apply, in_dims=(0, None))(x, w), expected_out)

        # vmap(grad(...)) produces per-sample gradients for both x and unbatched w.
        gx, gw = vmap(
            grad(lambda a, b: AutoAffine.apply(a, b).sum(), argnums=(0, 1)),
            in_dims=(0, None),
        )(x, w)
        assert tp.allclose(gx, w.unsqueeze(0) + x)
        assert tp.allclose(gw, x)

        # grad(vmap(...)) reduces the unbatched w gradient over the batch dimension.
        gx2, gw2 = grad(
            lambda a, b: vmap(AutoAffine.apply, in_dims=(0, None))(a, b).sum(),
            argnums=(0, 1),
        )(x, w)
        assert tp.allclose(gx2, w.unsqueeze(0) + x)
        assert tp.allclose(gw2, x.sum(0))

        # Nested vmap(vmap(...))
        z = tp.randn(2, 3, 4)
        assert tp.allclose(
            vmap(vmap(AutoAffine.apply, in_dims=(0, None)), in_dims=(0, None))(z, w),
            z * w + (z ** 2) * 0.5,
        )

        # Forward-mode AD under vmap
        tx = tp.randn(6, 4)
        tw = tp.randn(4)
        primal_out, tangent_out = vmap(
            lambda a, b, da, db: jvp(AutoAffine.apply, (a, b), (da, db)),
            in_dims=(0, None, 0, None),
        )(x, w, tx, tw)
        assert tp.allclose(primal_out, expected_out)
        assert tp.allclose(tangent_out, tx * (w.unsqueeze(0) + x) + tw.unsqueeze(0) * x)

    def test_custom_function_generate_vmap_rule_legacy_style(self):
        class LegacyScaleSq(tp.autograd.Function):
            generate_vmap_rule = True

            @staticmethod
            def forward(ctx, x):
                ctx.save_for_backward(x)
                return x * x * 0.5

            @staticmethod
            def backward(ctx, g):
                (x,) = ctx.saved_tensors
                return g * x

        x = tp.randn(5, 3)
        assert tp.allclose(vmap(LegacyScaleSq.apply)(x), x * x * 0.5)
        assert tp.allclose(vmap(grad(lambda t: LegacyScaleSq.apply(t).sum()))(x), x)

    def test_custom_function_vmap_error_handling_and_empty_layer_skip(self):
        class NoVmap(tp.autograd.Function):
            @staticmethod
            def forward(ctx, x):
                return x + 1.0

            @staticmethod
            def backward(ctx, g):
                return g

        with pytest.raises(RuntimeError, match="does not have vmap support"):
            vmap(NoVmap.apply)(tp.randn(3, 2))

        class BothRules(tp.autograd.Function):
            generate_vmap_rule = True

            @staticmethod
            def forward(x):
                return x

            @staticmethod
            def setup_context(ctx, inputs, output):
                pass

            @staticmethod
            def vmap(info, in_dims, x):
                return x, in_dims[0]

        with pytest.raises(RuntimeError, match="generate_vmap_rule=True"):
            vmap(BothRules.apply)(tp.randn(3, 2))

        class SkipWhenUnbatched(tp.autograd.Function):
            @staticmethod
            def forward(ctx, x):
                return x * 2.0

            @staticmethod
            def backward(ctx, g):
                return g * 2.0

            @staticmethod
            def vmap(info, in_dims, x):
                raise AssertionError("vmap should not run when no input is batched")

        const = tp.tensor([3.0, 4.0])
        out = vmap(lambda row: row + SkipWhenUnbatched.apply(const))(tp.ones(2, 2))
        assert tp.allclose(out, tp.tensor([[7.0, 9.0], [7.0, 9.0]]))


# ---------------------------------------------------------------------------
# 5. ONNX modern ML operators
# ---------------------------------------------------------------------------


def _export_and_verify_onnx(
    module: tp.nn.Module,
    inputs: tuple[tp.Tensor, ...],
    *,
    dynamic_shapes=None,
    extra_inputs: tuple[tp.Tensor, ...] | None = None,
    atol: float = 1e-5,
    rtol: float = 1e-4,
) -> onnx.ModelProto:
    buf = io.BytesIO()
    module = module.eval()
    with tp.no_grad():
        ep = tp_export(module, *inputs, dynamic_shapes=dynamic_shapes)
        tp.onnx.export(ep, buf, opset_version=18, check_model=True)
        expected = module(*inputs)
    model = onnx.load_from_string(buf.getvalue())
    onnx.checker.check_model(model)

    if ort is not None:
        sess = ort.InferenceSession(buf.getvalue())
        input_names = [inp.name for inp in sess.get_inputs()]
        feed = {
            name: tensor.detach().cpu().numpy()
            for name, tensor in zip(input_names, inputs)
        }
        outputs = sess.run(None, feed)
        if isinstance(expected, tuple):
            assert len(outputs) == len(expected)
            for got, ref in zip(outputs, expected):
                np.testing.assert_allclose(
                    got, ref.detach().cpu().numpy(), atol=atol, rtol=rtol
                )
        else:
            np.testing.assert_allclose(
                outputs[0], expected.detach().cpu().numpy(), atol=atol, rtol=rtol
            )
        if extra_inputs is not None:
            with tp.no_grad():
                expected2 = module(*extra_inputs)
            feed2 = {
                name: tensor.detach().cpu().numpy()
                for name, tensor in zip(input_names, extra_inputs)
            }
            outputs2 = sess.run(None, feed2)
            np.testing.assert_allclose(
                outputs2[0], expected2.detach().cpu().numpy(), atol=atol, rtol=rtol
            )
    return model


class TestOnnxModernOps:
    def test_onnx_scaled_dot_product_attention_variants(self):
        class SdpaCausal(tp.nn.Module):
            def forward(self, q, k, v):
                return F.scaled_dot_product_attention(q, k, v, is_causal=True)

        q = tp.randn(2, 4, 6, 8)
        k = tp.randn(2, 4, 6, 8)
        v = tp.randn(2, 4, 6, 8)
        m_causal = _export_and_verify_onnx(SdpaCausal(), (q, k, v))
        ops = [n.op_type for n in m_causal.graph.node]
        assert "MatMul" in ops and "Softmax" in ops and "Trilu" in ops

        class SdpaMaskScale(tp.nn.Module):
            def forward(self, q, k, v, mask):
                return F.scaled_dot_product_attention(
                    q, k, v, attn_mask=mask, scale=0.25
                )

        # Boolean mask including a fully masked row to verify NaN-safe softmax.
        bool_mask = tp.tensor(
            [
                [True, True, False, False],
                [False, False, False, False],
                [True, False, True, True],
            ],
            dtype=tp.bool,
        )
        _export_and_verify_onnx(
            SdpaMaskScale(),
            (tp.randn(2, 3, 3, 8), tp.randn(2, 3, 4, 8), tp.randn(2, 3, 4, 8), bool_mask),
        )
        # Float additive mask.
        float_mask = tp.randn(3, 4)
        _export_and_verify_onnx(
            SdpaMaskScale(),
            (tp.randn(2, 3, 3, 8), tp.randn(2, 3, 4, 8), tp.randn(2, 3, 4, 8), float_mask),
        )

        # Grouped-query attention (enable_gqa=True)
        class SdpaGqa(tp.nn.Module):
            def forward(self, q, k, v):
                return F.scaled_dot_product_attention(
                    q, k, v, is_causal=True, enable_gqa=True
                )

        m_gqa = _export_and_verify_onnx(
            SdpaGqa(),
            (tp.randn(2, 8, 5, 16), tp.randn(2, 2, 5, 16), tp.randn(2, 2, 5, 16)),
        )
        assert "Tile" in [n.op_type for n in m_gqa.graph.node]

    def test_onnx_rms_norm(self):
        class RmsWeighted(tp.nn.Module):
            def __init__(self):
                super().__init__()
                self.weight = tp.nn.Parameter(tp.randn(8))

            def forward(self, x):
                return F.rms_norm(x, [8], self.weight, 1e-6)

        m = _export_and_verify_onnx(RmsWeighted(), (tp.randn(2, 5, 8),))
        ops = [n.op_type for n in m.graph.node]
        assert ops == ["Mul", "ReduceMean", "Add", "Sqrt", "Div", "Mul"]

        class RmsNoWeightDefaultEps(tp.nn.Module):
            def forward(self, x):
                return F.rms_norm(x, [8], None, None)

        m2 = _export_and_verify_onnx(RmsNoWeightDefaultEps(), (tp.randn(2, 5, 8),))
        assert [n.op_type for n in m2.graph.node] == [
            "Mul",
            "ReduceMean",
            "Add",
            "Sqrt",
            "Div",
        ]

    def test_onnx_scatter_family(self):
        class ScatterAll(tp.nn.Module):
            def forward(self, x, idx, src):
                s_none = x.scatter(1, idx, src)
                s_scalar = x.scatter(1, idx, 2.5)
                s_add = x.scatter_add(1, idx, src)
                s_sum = x.scatter_reduce(1, idx, src, reduce="sum", include_self=True)
                s_mul = x.scatter_reduce(1, idx, src, reduce="prod", include_self=True)
                s_max = x.scatter_reduce(1, idx, src, reduce="amax", include_self=True)
                s_min = x.scatter_reduce(1, idx, src, reduce="amin", include_self=True)
                return s_none, s_scalar, s_add, s_sum, s_mul, s_max, s_min

        x = tp.randn(3, 5)
        idx = tp.tensor([[0, 1, 2], [2, 3, 4], [1, 1, 0]])
        src = tp.randn(3, 3)
        m = _export_and_verify_onnx(ScatterAll(), (x, idx, src))
        scatter_nodes = [n for n in m.graph.node if n.op_type == "ScatterElements"]
        assert len(scatter_nodes) == 7

    def test_onnx_einsum(self):
        class EinsumMod(tp.nn.Module):
            def forward(self, a, b, u, v):
                batched = tp.einsum("bik,bkj->bij", a, b)
                outer = tp.einsum("i,j->ij", u, v)
                return batched, outer

        m = _export_and_verify_onnx(
            EinsumMod(),
            (tp.randn(2, 3, 4), tp.randn(2, 4, 5), tp.randn(4), tp.randn(5)),
        )
        assert sum(1 for n in m.graph.node if n.op_type == "Einsum") == 2

    def test_onnx_argsort(self):
        class ArgsortMod(tp.nn.Module):
            def forward(self, x):
                asc = tp.argsort(x, dim=-1, descending=False)
                desc = tp.argsort(x, dim=-1, descending=True)
                return asc, desc

        x = tp.tensor([[3.5, 1.2, 4.8, 2.1], [9.0, 5.5, 8.2, 7.3]])
        m = _export_and_verify_onnx(ArgsortMod(), (x,))
        assert sum(1 for n in m.graph.node if n.op_type == "TopK") == 2

    def test_onnx_cumprod_rank1_and_rank2_with_zeros_and_negatives(self):
        class Cumprod2D(tp.nn.Module):
            def forward(self, x):
                return tp.cumprod(x, dim=-1), tp.cumprod(x, dim=0)

        x2 = tp.tensor([[2.0, -3.0, 0.0, 4.0], [-1.0, 2.0, -3.0, 5.0]])
        m2 = _export_and_verify_onnx(Cumprod2D(), (x2,))
        assert sum(1 for n in m2.graph.node if n.op_type == "Scan") == 2

        class Cumprod1D(tp.nn.Module):
            def forward(self, x):
                return tp.cumprod(x, dim=0)

        x1 = tp.tensor([2.0, -3.0, 0.5, 4.0])
        m1 = _export_and_verify_onnx(Cumprod1D(), (x1,))
        assert any(n.op_type == "Scan" for n in m1.graph.node)

    def test_onnx_quantize_and_dequantize(self):
        class QuantPerTensor(tp.nn.Module):
            def forward(self, x):
                q_s8 = tp.quantize_per_tensor(x, 0.1, 0, tp.qint8)
                q_u8 = tp.quantize_per_tensor(x, 0.05, 128, tp.quint8)
                return tp.dequantize(q_s8), tp.dequantize(q_u8)

        x = tp.tensor([[0.12, -0.34, 0.56, -0.78], [1.23, -2.11, 0.0, 0.44]])
        m = _export_and_verify_onnx(QuantPerTensor(), (x,), atol=1e-5)
        ops = [n.op_type for n in m.graph.node]
        assert ops.count("QuantizeLinear") == 2
        assert ops.count("DequantizeLinear") == 2

        class QuantPerChannel(tp.nn.Module):
            def __init__(self):
                super().__init__()
                self.register_buffer("scales", tp.tensor([0.1, 0.05], dtype=tp.float32))
                self.register_buffer("zps", tp.tensor([0, 2], dtype=tp.int64))

            def forward(self, x):
                q = tp.quantize_per_channel(x, self.scales, self.zps, 0, tp.qint8)
                return tp.dequantize(q)

        m_ch = _export_and_verify_onnx(QuantPerChannel(), (x,), atol=1e-5)
        ops_ch = [n.op_type for n in m_ch.graph.node]
        assert "QuantizeLinear" in ops_ch and "DequantizeLinear" in ops_ch

    def test_onnx_dynamic_arange(self):
        class DynamicArange(tp.nn.Module):
            def forward(self, x):
                idx = tp.arange(0, x.shape[0], dtype=tp.float32)
                return idx + x[:, 0]

        m = _export_and_verify_onnx(
            DynamicArange(),
            (tp.randn(5, 3),),
            dynamic_shapes={"x": {0: Dim("n")}},
            extra_inputs=(tp.randn(11, 3),),
        )
        assert "Range" in [n.op_type for n in m.graph.node]


# ---------------------------------------------------------------------------
# 6. .play archive quantized tensor serialization
# ---------------------------------------------------------------------------


class TestPlayQuantizedSerde:
    def test_play_roundtrip_per_tensor_and_per_channel_zero_pickle(self, monkeypatch):
        class QuantizedBufferModel(tp.nn.Module):
            def __init__(self):
                super().__init__()
                w_s8 = tp.randn(4, 6)
                w_u8 = tp.randn(4, 6)
                w_pc = tp.randn(4, 6)
                self.register_buffer(
                    "qw_s8", tp.quantize_per_tensor(w_s8, 0.05, -2, tp.qint8)
                )
                self.register_buffer(
                    "qw_u8", tp.quantize_per_tensor(w_u8, 0.04, 120, tp.quint8)
                )
                scales = tp.tensor([0.1, 0.2, 0.05, 0.15], dtype=tp.float64)
                zps = tp.tensor([0, 2, -1, 3], dtype=tp.int64)
                self.register_buffer(
                    "qw_pc", tp.quantize_per_channel(w_pc, scales, zps, 0, tp.qint8)
                )

            def forward(self, x):
                return (
                    x @ self.qw_s8.dequantize().t()
                    + x @ self.qw_u8.dequantize().t()
                    + x @ self.qw_pc.dequantize().t()
                )

        model = QuantizedBufferModel()
        x = tp.randn(3, 6)
        ep = tp_export(model, x)

        # Confirm zero pickle usage during both save_play and load_play.
        def _forbid_pickle(*args, **kwargs):
            raise AssertionError("pickle must not be used by .play codec")

        monkeypatch.setattr(pickle, "dumps", _forbid_pickle)
        monkeypatch.setattr(pickle, "dump", _forbid_pickle)
        monkeypatch.setattr(pickle, "loads", _forbid_pickle)
        monkeypatch.setattr(pickle, "load", _forbid_pickle)

        buf = io.BytesIO()
        save_play(ep, buf)
        raw = buf.getvalue()

        manifest = inspect_play(io.BytesIO(raw), verify=True)
        weights_meta = manifest.models["model"]["weights"]
        assert weights_meta["qw_s8"]["is_quantized"] is True
        assert weights_meta["qw_s8"]["qscheme"] == "per_tensor_affine"
        assert math.isclose(weights_meta["qw_s8"]["q_scale"], 0.05, rel_tol=1e-6)
        assert weights_meta["qw_s8"]["q_zero_point"] == -2

        assert weights_meta["qw_u8"]["is_quantized"] is True
        assert weights_meta["qw_u8"]["dtype"] == "quint8"
        assert weights_meta["qw_u8"]["q_zero_point"] == 120

        assert weights_meta["qw_pc"]["is_quantized"] is True
        assert weights_meta["qw_pc"]["qscheme"] == "per_channel_affine"
        assert weights_meta["qw_pc"]["q_per_channel_axis"] == 0

        runner = load_play(io.BytesIO(raw), verify=True)
        assert tp.allclose(runner(x), model(x), atol=1e-6)

        loaded_sd = runner.exported_program.state_dict
        for name in ("qw_s8", "qw_u8", "qw_pc"):
            orig = getattr(model, name)
            loaded = loaded_sd[name]
            assert loaded.is_quantized()
            assert loaded.dtype == orig.dtype
            assert loaded.qscheme() == orig.qscheme()
            assert tp.equal(loaded.int_repr(), orig.int_repr())
            assert tp.allclose(loaded.dequantize(), orig.dequantize())

        assert math.isclose(loaded_sd["qw_s8"].q_scale(), model.qw_s8.q_scale())
        assert loaded_sd["qw_s8"].q_zero_point() == model.qw_s8.q_zero_point()
        assert tp.allclose(
            loaded_sd["qw_pc"].q_per_channel_scales(),
            model.qw_pc.q_per_channel_scales(),
        )
        assert tp.equal(
            loaded_sd["qw_pc"].q_per_channel_zero_points(),
            model.qw_pc.q_per_channel_zero_points(),
        )
        assert loaded_sd["qw_pc"].q_per_channel_axis() == model.qw_pc.q_per_channel_axis()


# ---------------------------------------------------------------------------
# 7. Adversarial QA regressions (all 13 findings)
# ---------------------------------------------------------------------------


class TestQARegressions:
    def test_mark_dynamic_warm_cache_dynamic_false_raises(self):
        artifacts = []
        compiled = tp.compile(
            lambda x: x * 2.0 + 1.0,
            backend=_counting_backend(artifacts),
            dynamic=False,
        )
        x1 = tp.randn(4, 8)
        assert tp.allclose(compiled(x1), x1 * 2.0 + 1.0)
        assert len(artifacts) == 1

        # Fresh tensor of identical shape marked after warm static hit.
        x2 = tp.randn(4, 8)
        tp.compiler.mark_dynamic(x2, 0)
        with pytest.raises(RuntimeError, match="dynamic=False"):
            compiled(x2)

        # Same tensor object marked after warm static hit.
        tp.compiler.mark_dynamic(x1, 0)
        with pytest.raises(RuntimeError, match="dynamic=False"):
            compiled(x1)

        # Pre-marked tensor used after warming a fresh compiled region.
        x_pre = tp.randn(4, 8)
        tp.compiler.mark_dynamic(x_pre, 0)
        compiled2 = tp.compile(
            lambda x: x + 3.0,
            backend=_counting_backend([]),
            dynamic=False,
        )
        compiled2(tp.randn(4, 8))
        with pytest.raises(RuntimeError, match="dynamic=False"):
            compiled2(x_pre)

    def test_mark_dynamic_bypasses_warm_static_cache_and_compiles_dynamically(self):
        artifacts = []
        prev_auto = tp.compiler.config.automatic_dynamic_shapes
        tp.compiler.config.automatic_dynamic_shapes = False
        try:
            compiled = tp.compile(
                lambda x: x * 2.0 - 1.0,
                backend=_counting_backend(artifacts),
                strict_native=True,
            )
            # Warm the static cache first.
            x0 = tp.randn(4, 8)
            assert tp.allclose(compiled(x0), x0 * 2.0 - 1.0)
            assert len(artifacts) == 1

            # Same shape with mark_dynamic must bypass static hit and compile dynamically.
            x1 = tp.randn(4, 8)
            tp.compiler.mark_dynamic(x1, 0)
            assert tp.allclose(compiled(x1), x1 * 2.0 - 1.0)
            assert len(artifacts) == 2

            # Subsequent varying shapes reuse the dynamic artifact without recompile.
            for rows in (6, 10, 14):
                v = tp.randn(rows, 8)
                assert tp.allclose(compiled(v), v * 2.0 - 1.0)
            assert len(artifacts) == 2
        finally:
            tp.compiler.config.automatic_dynamic_shapes = prev_auto

    def test_merge_marked_dynamic_spec_nested_containers_and_bounds(self):
        from tensorplay.compiler._core.api import _merge_marked_dynamic_spec

        a = tp.randn(4, 6)
        b = tp.randn(4, 6)
        c = tp.randn(4, 6)
        tp.compiler.mark_dynamic(a, 0, min=2, max=16)
        tp.compiler.mark_dynamic(c, 1, min=4, max=12)

        def fn(xs, pair, mapping):
            return xs[0] + xs[1] + pair[0] + mapping["k"]

        spec = _merge_marked_dynamic_spec(
            fn,
            ([a, b], (c, 7), {"k": a, "u": b}),
            {},
            None,
            dynamic_policy=None,
        )
        assert isinstance(spec["xs"], list) and len(spec["xs"]) == 2
        assert 0 in spec["xs"][0] and spec["xs"][0][0].min == 2 and spec["xs"][0][0].max == 16
        assert spec["xs"][1] is None
        assert isinstance(spec["pair"], tuple) and len(spec["pair"]) == 2
        assert 1 in spec["pair"][0] and spec["pair"][0][1].min == 4 and spec["pair"][0][1].max == 12
        assert spec["pair"][1] is None
        assert isinstance(spec["mapping"], dict)
        assert 0 in spec["mapping"]["k"]
        assert spec["mapping"]["u"] is None

        # End-to-end compile enforces bounds on nested tensors inside list/dict.
        bad_list_t = tp.randn(1, 6)
        tp.compiler.mark_dynamic(bad_list_t, 0, min=3, max=10)
        compiled_list = tp.compile(
            lambda xs: xs[0] + xs[1],
            backend=_counting_backend([]),
        )
        with pytest.raises(ValueError, match="violates min=3"):
            compiled_list([bad_list_t, tp.randn(1, 6)])

        bad_dict_t = tp.randn(20, 6)
        tp.compiler.mark_dynamic(bad_dict_t, 0, min=2, max=10)
        compiled_dict = tp.compile(
            lambda d: d["a"] + 1.0,
            backend=_counting_backend([]),
        )
        with pytest.raises(ValueError, match="violates max=10"):
            compiled_dict({"a": bad_dict_t})

    def test_cudagraph_reset_no_epoch_collision_on_live_managers(self):
        from tensorplay.compiler.backends import cudagraph_trees
        from tensorplay.compiler.backends.cudagraphs import CudagraphsBackend

        class _FakeGraph:
            def capture_begin(self, *args, **kwargs):
                pass

            def capture_end(self):
                pass

            def replay(self):
                pass

            def reset(self):
                pass

        class _FakeNative:
            CUDAGraph = _FakeGraph

            @staticmethod
            def graph_pool_handle():
                return 11

        manager = cudagraph_trees.CUDAGraphTreeManager(native=_FakeNative())
        tp.compiler.cudagraph_mark_step_begin()
        CudagraphsBackend.reset()

        a = tp.randn(2, 3)
        b = tp.randn(4, 3)
        c = tp.randn(3, 3)
        n1 = manager.capture("r1", lambda t: t + 1.0, a)
        n2 = manager.capture("r2", lambda t: t * 2.0, b)
        assert n2.parent is n1

        # Next mark_step_begin must NOT collide with stale epoch after reset().
        tp.compiler.cudagraph_mark_step_begin()
        assert manager._last is None
        n3 = manager.capture("r3", lambda t: t - 1.0, c)
        assert n3.parent is manager._root

        # Explicit reset_step_counter() must also keep live managers synchronized.
        n4 = manager.capture("r4", lambda t: t + 2.0, tp.randn(5, 3))
        assert n4.parent is n3
        cudagraph_trees.reset_step_counter()
        assert manager._step_epoch == 0
        assert manager._last is None
        n5 = manager.capture("r5", lambda t: t + 3.0, tp.randn(6, 3))
        n6 = manager.capture("r6", lambda t: t + 4.0, tp.randn(7, 3))
        assert n6.parent is n5
        tp.compiler.cudagraph_mark_step_begin()
        assert manager._last is None

    def test_jacfwd_over_hessian_third_order_exact(self):
        def f(x):
            return (x ** 3).sum() + x[0] * x[1] * x[2]

        x = tp.tensor([1.0, -2.0, 3.0])
        h3_fwd = jacfwd(hessian(f))(x)
        h3_rev = jacrev(hessian(f))(x)
        assert h3_fwd.shape == (3, 3, 3)
        assert tp.allclose(h3_fwd, h3_rev, atol=1e-5)

        v = tp.tensor([0.5, -1.0, 2.0])
        primal, tangent = jvp(hessian(f), (x,), (v,))
        assert tp.allclose(primal, hessian(f)(x), atol=1e-5)
        assert tp.allclose(tangent, (h3_rev * v).sum(dim=-1), atol=1e-5)

    def test_generate_vmap_rule_forwards_kwargs(self):
        class ScaleShiftLegacy(tp.autograd.Function):
            generate_vmap_rule = True

            @staticmethod
            def forward(ctx, x, *, scale=1.0, bias=0.0):
                ctx.scale = scale
                return x * scale + bias

            @staticmethod
            def backward(ctx, g):
                return g * ctx.scale

        class ScaleShiftSetup(tp.autograd.Function):
            generate_vmap_rule = True

            @staticmethod
            def forward(x, *, scale=1.0, bias=0.0):
                return x * scale + bias

            @staticmethod
            def setup_context(ctx, inputs, output):
                (x,) = inputs
                ctx.save_for_backward(x)

            @staticmethod
            def backward(ctx, g):
                return g * 3.5

        xs = tp.randn(4, 3, requires_grad=True)
        out_legacy = vmap(lambda t: ScaleShiftLegacy.apply(t, scale=2.5, bias=1.25))(xs)
        assert tp.allclose(out_legacy, xs * 2.5 + 1.25)
        out_legacy.sum().backward()
        assert tp.allclose(xs.grad, tp.full_like(xs, 2.5))

        xs2 = tp.randn(2, 3, 4)
        out_nested = vmap(
            vmap(lambda t: ScaleShiftLegacy.apply(t, scale=4.0, bias=-0.5))
        )(xs2)
        assert tp.allclose(out_nested, xs2 * 4.0 - 0.5)

        out_setup = vmap(lambda t: ScaleShiftSetup.apply(t, scale=3.5, bias=0.5))(xs2[0])
        assert tp.allclose(out_setup, xs2[0] * 3.5 + 0.5)

    def test_generate_vmap_rule_mark_non_differentiable_and_mark_dirty(self):
        class MaskedReluLegacy(tp.autograd.Function):
            generate_vmap_rule = True

            @staticmethod
            def forward(ctx, x):
                mask = (x > 0).to(tp.int64)
                aux_float = (x.detach() * 0.0) + 1.0
                ctx.save_for_backward(mask)
                ctx.mark_non_differentiable(mask, aux_float)
                return x * mask.to(x.dtype), mask, aux_float

            @staticmethod
            def backward(ctx, grad_out, grad_mask, grad_aux):
                (mask,) = ctx.saved_tensors
                return grad_out * mask.to(grad_out.dtype)

        class MaskedReluSetup(tp.autograd.Function):
            generate_vmap_rule = True

            @staticmethod
            def forward(x):
                mask = (x > 0).to(tp.int64)
                return x * mask.to(x.dtype), mask

            @staticmethod
            def setup_context(ctx, inputs, output):
                _, mask = output
                ctx.save_for_backward(mask)
                ctx.mark_non_differentiable(mask)

            @staticmethod
            def backward(ctx, grad_out, grad_mask):
                (mask,) = ctx.saved_tensors
                return grad_out * mask.to(grad_out.dtype)

        x = tp.tensor([[-1.0, 2.0, -3.0], [4.0, -5.0, 6.0]], requires_grad=True)
        y, mask, aux = vmap(MaskedReluLegacy.apply)(x)
        assert y.requires_grad is True
        assert mask.requires_grad is False
        assert mask.dtype == tp.int64
        assert aux.requires_grad is False
        assert tp.allclose(y, x.relu())
        y.sum().backward()
        assert tp.allclose(x.grad, (x > 0).to(x.dtype))

        # Nested vmap with mark_non_differentiable.
        xx = tp.randn(2, 3, 4, requires_grad=True)
        yy, mm, aa = vmap(vmap(MaskedReluLegacy.apply))(xx)
        assert yy.requires_grad is True
        assert mm.requires_grad is False
        assert aa.requires_grad is False
        yy.sum().backward()
        assert tp.allclose(xx.grad, (xx > 0).to(xx.dtype))

        # setup_context style with mark_non_differentiable.
        x_s = tp.tensor([[-1.0, 2.0], [3.0, -4.0]], requires_grad=True)
        y_s, m_s = vmap(MaskedReluSetup.apply)(x_s)
        assert y_s.requires_grad is True
        assert m_s.requires_grad is False
        y_s.sum().backward()
        assert tp.allclose(x_s.grad, (x_s > 0).to(x_s.dtype))

        # mark_dirty unwraps batched tensors cleanly.
        class InplaceAddOne(tp.autograd.Function):
            generate_vmap_rule = True

            @staticmethod
            def forward(ctx, x):
                x.add_(1.0)
                ctx.mark_dirty(x)
                return x

            @staticmethod
            def backward(ctx, g):
                return g

        buf = tp.tensor([[1.0, 2.0], [3.0, 4.0]])
        before_v = buf._version
        out_dirty = vmap(InplaceAddOne.apply)(buf)
        assert tp.allclose(out_dirty, tp.tensor([[2.0, 3.0], [4.0, 5.0]]))
        assert buf._version > before_v

    def test_nested_vmap_randomness_metadata_matches_target_level(self):
        seen_randomness: list[str] = []

        class ProbeVmap(tp.autograd.Function):
            @staticmethod
            def forward(ctx, x):
                return x + 1.0

            @staticmethod
            def backward(ctx, g):
                return g

            @staticmethod
            def vmap(info, in_dims, x):
                seen_randomness.append(info.randomness)
                return x + 1.0, in_dims[0]

        outer_x = tp.randn(3, 4)
        inner_y = tp.randn(5, 4)

        def f(a):
            # Inside inner vmap(randomness="same"), ProbeVmap only sees `a`,
            # which belongs to the outer vmap(randomness="different") layer.
            return vmap(
                lambda b: ProbeVmap.apply(a) + b,
                randomness="same",
            )(inner_y)

        out = vmap(f, randomness="different")(outer_x)
        assert out.shape == (3, 5, 4)
        assert seen_randomness == ["different"]

    def test_onnx_sdpa_float_all_neginf_mask_no_nan_and_opset13_causal_error(self):
        from tensorplay.onnx import UnsupportedOperatorError

        class SdpaFloatMask(tp.nn.Module):
            def forward(self, q, k, v, mask):
                return F.scaled_dot_product_attention(q, k, v, attn_mask=mask)

        float_mask = tp.zeros(3, 4)
        float_mask[1, :] = float("-inf")
        q = tp.randn(2, 3, 3, 8)
        k = tp.randn(2, 3, 4, 8)
        v = tp.randn(2, 3, 4, 8)
        m = _export_and_verify_onnx(SdpaFloatMask(), (q, k, v, float_mask))
        onnx.checker.check_model(m, full_check=True)
        assert any(n.op_type == "IsNaN" for n in m.graph.node)

        class SdpaCausal(tp.nn.Module):
            def forward(self, q, k, v):
                return F.scaled_dot_product_attention(q, k, v, is_causal=True)

        ep = tp_export(SdpaCausal().eval(), q, k, v)
        with pytest.raises(UnsupportedOperatorError, match="opset >= 14"):
            tp.onnx.export(ep, io.BytesIO(), opset_version=13, check_model=True)

    def test_onnx_cumsum_and_cumprod_dtypes_scalar_and_empty_axis(self):
        # Integer / bool dtype promotion to int64 must pass full_check & ORT.
        for dt, sample in [
            (tp.int32, tp.tensor([[1, 2, 3], [4, 5, 6]], dtype=tp.int32)),
            (tp.int16, tp.tensor([2, 3, 4], dtype=tp.int16)),
            (tp.int8, tp.tensor([1, -2, 3], dtype=tp.int8)),
            (tp.uint8, tp.tensor([1, 2, 3], dtype=tp.uint8)),
            (tp.bool, tp.tensor([True, True, False], dtype=tp.bool)),
        ]:
            class CumOps(tp.nn.Module):
                def forward(self, x):
                    return tp.cumsum(x, dim=-1), tp.cumprod(x, dim=-1)

            m = _export_and_verify_onnx(CumOps(), (sample,))
            onnx.checker.check_model(m, full_check=True)

        # 0D scalar input for both cumsum and cumprod.
        class CumScalar(tp.nn.Module):
            def forward(self, x):
                return tp.cumsum(x, dim=0), tp.cumprod(x, dim=0)

        m_scalar = _export_and_verify_onnx(CumScalar(), (tp.tensor(5.0),))
        onnx.checker.check_model(m_scalar, full_check=True)
        assert not any(n.op_type == "Scan" for n in m_scalar.graph.node)

        # Static empty scan axis (dim_size == 0).
        class CumEmpty(tp.nn.Module):
            def forward(self, x):
                return tp.cumsum(x, dim=1), tp.cumprod(x, dim=1)

        m_empty = _export_and_verify_onnx(CumEmpty(), (tp.empty(2, 0, 3),))
        onnx.checker.check_model(m_empty, full_check=True)
        assert not any(n.op_type == "Scan" for n in m_empty.graph.node)

        # Dynamic scan axis evaluated with runtime length 0.
        class CumprodDyn(tp.nn.Module):
            def forward(self, x):
                return tp.cumprod(x, dim=0)

        m_dyn = _export_and_verify_onnx(
            CumprodDyn(),
            (tp.tensor([2.0, 3.0, 4.0]),),
            dynamic_shapes={"x": {0: Dim("n", min=0)}},
            extra_inputs=(tp.empty(0),),
        )
        onnx.checker.check_model(m_dyn, full_check=True)

    def test_onnx_quantize_rejects_qint32(self):
        from tensorplay.onnx import UnsupportedOperatorError

        class QuantPT32(tp.nn.Module):
            def forward(self, x):
                return tp.quantize_per_tensor(x, 0.1, 0, tp.qint32)

        class QuantPC32(tp.nn.Module):
            def __init__(self):
                super().__init__()
                self.register_buffer("scales", tp.tensor([0.1, 0.2], dtype=tp.float32))
                self.register_buffer("zps", tp.tensor([0, 0], dtype=tp.int64))

            def forward(self, x):
                return tp.quantize_per_channel(x, self.scales, self.zps, 0, tp.qint32)

        x = tp.randn(2, 4)
        ep_pt = tp_export(QuantPT32().eval(), x)
        with pytest.raises(UnsupportedOperatorError, match="quantized dtype"):
            tp.onnx.export(ep_pt, io.BytesIO(), opset_version=18, check_model=True)

        ep_pc = tp_export(QuantPC32().eval(), x)
        with pytest.raises(UnsupportedOperatorError, match="quantized dtype"):
            tp.onnx.export(ep_pc, io.BytesIO(), opset_version=18, check_model=True)

    def test_play_quint4x2_per_channel_affine_and_float_qparams_roundtrip(self):
        from tensorplay.export.play._archive import (
            _decode_quantized_tensor_record,
            _encode_quantized_tensor_record,
        )
        from tensorplay.export.play._container import PlayReader, PlayWriter

        # 1) per_channel_affine quint4x2
        scales_f64 = tp.tensor([0.1, 0.2, 0.05, 0.15], dtype=tp.float64)
        zps_i64 = tp.tensor([0, 2, 1, 3], dtype=tp.int64)
        q_aff = tp._C._empty_per_channel_affine_quantized(
            [4, 6],
            scales=scales_f64,
            zero_points=zps_i64,
            axis=0,
            dtype=tp.quint4x2,
            device="cpu",
        )
        raw_view = tp.empty((0,), dtype=tp.uint8)
        raw_view.set_(
            q_aff.untyped_storage(), 0, (q_aff.untyped_storage().nbytes(),), (1,)
        )
        raw_view.copy_(tp.arange(raw_view.numel(), dtype=tp.uint8))

        # 2) per_channel_affine_float_qparams quint4x2
        scales_f32 = tp.tensor([0.1, 0.2, 0.05, 0.15], dtype=tp.float32)
        zps_f32 = tp.tensor([0.5, 2.0, 1.5, 3.0], dtype=tp.float32)
        q_flt = tp.quantize_per_channel(
            tp.randn(4, 6), scales_f32, zps_f32, 0, tp.quint4x2
        )

        buf = io.BytesIO()
        writer = PlayWriter(buf)
        rec_aff = _encode_quantized_tensor_record(writer, q_aff, role="weight")
        rec_flt = _encode_quantized_tensor_record(writer, q_flt, role="weight")
        writer.finalize({"version": 1, "records": [rec_aff, rec_flt]})

        reader = PlayReader(io.BytesIO(buf.getvalue()))
        dec_aff = _decode_quantized_tensor_record(reader, rec_aff, verify=True)
        dec_flt = _decode_quantized_tensor_record(reader, rec_flt, verify=True)

        assert dec_aff.is_quantized()
        assert dec_aff.dtype == tp.quint4x2
        assert dec_aff.qscheme() == tp.per_channel_affine
        assert dec_aff.q_per_channel_axis() == 0
        assert tp.allclose(dec_aff.q_per_channel_scales(), scales_f64)
        assert tp.equal(dec_aff.q_per_channel_zero_points(), zps_i64)
        dec_aff_bytes = tp.empty((0,), dtype=tp.uint8)
        dec_aff_bytes.set_(
            dec_aff.untyped_storage(),
            0,
            (dec_aff.untyped_storage().nbytes(),),
            (1,),
        )
        assert tp.equal(dec_aff_bytes, raw_view)

        assert dec_flt.is_quantized()
        assert dec_flt.dtype == tp.quint4x2
        assert dec_flt.qscheme() == tp.per_channel_affine_float_qparams
        assert dec_flt.q_per_channel_axis() == 0
        assert tp.allclose(dec_flt.q_per_channel_scales(), scales_f32)
        assert tp.allclose(dec_flt.q_per_channel_zero_points(), zps_f32)
        assert tp.allclose(dec_flt.dequantize(), q_flt.dequantize())
