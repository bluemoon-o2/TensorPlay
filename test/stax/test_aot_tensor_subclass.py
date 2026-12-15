"""AOT compilation across traceable tensor wrapper boundaries."""

import pytest

import tensorplay as tp
import tensorplay.nn as nn
from tensorplay.ao.quantization.bitnet import (
    BitNetPacked2bitLinearWeight,
    BitNetTrainingLinearWeight,
    pack_ternary,
)
from tensorplay.ao.quantization.int8_mixed_precision import (
    Int8MixedPrecisionTrainingLinearWeight,
)
from tensorplay.ao.quantization.int8_weight_only import (
    Int8QuantizedTrainingLinearWeight,
)
from tensorplay.compiler.backends.stax.backend import stax
from tensorplay.export.dynamic_shapes import Dim
from tensorplay.nn import functional as F

BACKENDS = ["aot_eager", "stax"]


class _PairBox(tp.Tensor):
    """Wrapper holding one tensor in its storage and a side tensor."""

    def __init__(self, data, aux):
        super().__init__(data)
        self.weight_data = data
        self.aux_tensor = aux

    def __tensor_flatten__(self):
        return ["weight_data", "aux_tensor"], {"kind": "pair"}

    @classmethod
    def __tensor_unflatten__(
        cls, parts, ctx, outer_size=None, outer_stride=None
    ):
        assert ctx == {"kind": "pair"}
        return cls(parts["weight_data"], parts["aux_tensor"])


class _NestBox(tp.Tensor):
    """Wrapper whose only inner tensor is another wrapper."""

    def __init__(self, payload):
        super().__init__(payload)
        self.payload = payload

    def __tensor_flatten__(self):
        return ["payload"], {"kind": "nest"}

    @classmethod
    def __tensor_unflatten__(
        cls, parts, ctx, outer_size=None, outer_stride=None
    ):
        assert ctx == {"kind": "nest"}
        return cls(parts["payload"])


class _WeightLinear(nn.Module):
    def __init__(self, weight_class):
        super().__init__()
        self.weight = weight_class(tp.randn(4, 5))
        self.bias = nn.Parameter(tp.randn(4))

    def forward(self, x):
        return F.linear(x, self.weight, self.bias)


class _PackedLinear(nn.Module):
    def __init__(self, packed, scale):
        super().__init__()
        self.weight = BitNetPacked2bitLinearWeight(packed, scale)
        self.bias = nn.Parameter(tp.randn(4))

    def forward(self, x):
        return F.linear(x, self.weight, self.bias)


def _max_diff(a, b):
    return (a - b).abs().max().item()


def _copy_weights(target, source):
    with tp.no_grad():
        target.weight._data.copy_(source.weight._data)
        target.bias.copy_(source.bias)


@pytest.mark.parametrize("backend", BACKENDS)
@pytest.mark.parametrize(
    "weight_class",
    [
        BitNetTrainingLinearWeight,
        Int8QuantizedTrainingLinearWeight,
        Int8MixedPrecisionTrainingLinearWeight,
    ],
)
def test_compiled_quantized_weight_module_matches_eager(backend, weight_class):
    tp.manual_seed(0)
    eager = _WeightLinear(weight_class)
    compiled_module = _WeightLinear(weight_class)
    _copy_weights(compiled_module, eager)

    x_eager = tp.randn(3, 5, requires_grad=True)
    x_compiled = x_eager.detach().clone().requires_grad_(True)
    expected = eager(x_eager)
    expected.square().sum().backward()

    compiled = tp.compile(compiled_module, backend=backend)
    assert isinstance(compiled_module.weight, weight_class)
    actual = compiled(x_compiled)
    actual.square().sum().backward()

    assert _max_diff(actual, expected) < 1e-5
    assert _max_diff(x_compiled.grad, x_eager.grad) < 1e-5
    assert _max_diff(
        compiled_module.bias.grad, eager.bias.grad
    ) < 1e-5
    assert isinstance(compiled_module.weight, weight_class)
    assert compiled_module.weight.grad is not None
    assert compiled_module.weight._data.grad is not None
    assert _max_diff(
        compiled_module.weight.grad, eager.weight.grad
    ) < 1e-5
    assert _max_diff(
        compiled_module.weight._data.grad, eager.weight._data.grad
    ) < 1e-5

    with tp.no_grad():
        expected_eval = eager(x_eager.detach())
        actual_eval = compiled(x_compiled.detach())
    assert not actual_eval.requires_grad
    assert _max_diff(actual_eval, expected_eval) < 1e-5


@pytest.mark.parametrize("backend", BACKENDS)
def test_compiled_wrapper_parameter_stays_live_for_updates(backend):
    tp.manual_seed(1)
    eager = _WeightLinear(BitNetTrainingLinearWeight)
    compiled_module = _WeightLinear(BitNetTrainingLinearWeight)
    _copy_weights(compiled_module, eager)
    eager_opt = tp.optim.SGD(eager.parameters(), lr=0.05)
    compiled_opt = tp.optim.SGD(compiled_module.parameters(), lr=0.05)
    compiled = tp.compile(compiled_module, backend=backend)

    x = tp.randn(3, 5)
    for _ in range(2):
        eager_opt.zero_grad()
        compiled_opt.zero_grad()
        expected = eager(x)
        expected.square().sum().backward()
        actual = compiled(x)
        actual.square().sum().backward()
        assert _max_diff(actual, expected) < 1e-5
        assert _max_diff(
            compiled_module.weight._data.grad,
            eager.weight._data.grad,
        ) < 1e-4
        eager_opt.step()
        compiled_opt.step()
        assert _max_diff(
            compiled_module.weight._data, eager.weight._data
        ) < 1e-5

    replacement = BitNetTrainingLinearWeight(tp.randn(4, 5))
    replacement_eager = BitNetTrainingLinearWeight(
        replacement._data.detach().clone()
    )
    with tp.no_grad():
        replacement_eager._data.copy_(replacement._data)
    compiled_module.weight = replacement
    eager.weight = replacement_eager
    actual = compiled(x)
    expected = eager(x)
    assert _max_diff(actual, expected) < 1e-5


@pytest.mark.parametrize("backend", BACKENDS)
def test_compiled_function_with_quantized_weight_argument(backend):
    tp.manual_seed(2)
    weight_data = tp.randn(4, 5)

    def fn(weight, value):
        return F.linear(value, weight)

    eager_weight = BitNetTrainingLinearWeight(weight_data.detach().clone())
    eager_x = tp.randn(3, 5, requires_grad=True)
    expected = fn(eager_weight, eager_x)
    expected.square().sum().backward()

    compiled = tp.compile(fn, backend=backend)
    weight = BitNetTrainingLinearWeight(weight_data.detach().clone())
    x = eager_x.detach().clone().requires_grad_(True)
    actual = compiled(weight, x)
    actual.square().sum().backward()

    assert _max_diff(actual, expected) < 1e-5
    assert _max_diff(x.grad, eager_x.grad) < 1e-5
    assert weight.grad is not None and weight._data.grad is not None
    assert _max_diff(weight.grad, eager_weight.grad) < 1e-5
    assert _max_diff(weight._data.grad, eager_weight._data.grad) < 1e-5

    weight_eval = BitNetTrainingLinearWeight(weight_data.detach().clone())
    weight_eval.requires_grad_(False)
    weight_eval._data.requires_grad_(False)
    eager_eval_weight = BitNetTrainingLinearWeight(
        weight_data.detach().clone()
    )
    eager_eval_weight.requires_grad_(False)
    eager_eval_weight._data.requires_grad_(False)
    with tp.no_grad():
        expected_inference = fn(
            eager_eval_weight, eager_x.detach()
        )
        actual_inference = compiled(weight_eval, eager_x.detach())
    assert _max_diff(actual_inference, expected_inference) < 1e-5


@pytest.mark.parametrize("backend", BACKENDS)
def test_compiled_function_rebuilds_wrapper_outputs(backend):
    tp.manual_seed(3)
    weight_data = tp.randn(4, 5)
    x_data = tp.randn(2, 5)

    def fn(weight, value):
        return F.linear(value, weight), weight.clone()

    eager_weight = Int8QuantizedTrainingLinearWeight(
        weight_data.detach().clone()
    )
    eager_x = x_data.detach().clone().requires_grad_(True)
    expected_linear, expected_clone = fn(eager_weight, eager_x)
    (
        expected_linear.square().sum()
        + (expected_clone * 2.0).sum()
    ).backward()

    compiled = tp.compile(fn, backend=backend)
    weight = Int8QuantizedTrainingLinearWeight(
        weight_data.detach().clone()
    )
    x = x_data.detach().clone().requires_grad_(True)
    linear_out, clone_out = compiled(weight, x)
    assert type(clone_out) is Int8QuantizedTrainingLinearWeight
    assert _max_diff(linear_out, expected_linear) < 1e-5
    assert _max_diff(
        clone_out.detach(), expected_clone.detach()
    ) < 1e-5
    assert clone_out.requires_grad

    (
        linear_out.square().sum() + (clone_out * 2.0).sum()
    ).backward()
    assert _max_diff(x.grad, eager_x.grad) < 1e-5
    assert _max_diff(weight._data.grad, eager_weight._data.grad) < 1e-5
    assert weight.grad is not None


@pytest.mark.parametrize("backend", BACKENDS)
@pytest.mark.parametrize("training", [False, True])
def test_compiled_packed_bitnet_wrapper(backend, training):
    tp.manual_seed(4)
    source = tp.randn(4, 12)
    scale = source.abs().mean().clamp(min=1e-5)
    packed = pack_ternary(
        (source / scale).round().clamp(-1, 1).to(tp.int8)
    )
    bias = tp.randn(4)
    x_data = tp.randn(3, 12)

    def make_module():
        module = _PackedLinear(packed.detach().clone(), scale.detach().clone())
        with tp.no_grad():
            module.bias.copy_(bias)
        return module

    eager = make_module()
    compiled_module = make_module()
    assert tuple(compiled_module.weight.shape) == (4, 12)
    compiled = tp.compile(compiled_module, backend=backend)
    assert tuple(compiled_module.weight.shape) == (4, 12)
    assert type(compiled_module.weight) is BitNetPacked2bitLinearWeight

    if training:
        x_eager = x_data.detach().clone().requires_grad_(True)
        x_compiled = x_data.detach().clone().requires_grad_(True)
        expected = eager(x_eager)
        expected.square().sum().backward()
        actual = compiled(x_compiled)
        actual.square().sum().backward()
        assert _max_diff(actual, expected) < 1e-5
        assert _max_diff(x_compiled.grad, x_eager.grad) < 1e-5
        assert _max_diff(
            compiled_module.bias.grad, eager.bias.grad
        ) < 1e-5
    else:
        with tp.no_grad():
            expected = eager(x_data)
            actual = compiled(x_data)
        assert not actual.requires_grad
        assert _max_diff(actual, expected) < 1e-5

    def packed_fn(weight, value):
        return F.linear(value, weight)

    weight = BitNetPacked2bitLinearWeight(
        packed.detach().clone(), scale.detach().clone()
    )
    eager_weight = BitNetPacked2bitLinearWeight(
        packed.detach().clone(), scale.detach().clone()
    )
    x = x_data.detach().clone().requires_grad_(training)
    x_ref = x_data.detach().clone().requires_grad_(training)
    compiled_fn = tp.compile(packed_fn, backend=backend)
    if training:
        expected = packed_fn(eager_weight, x_ref)
        expected.square().sum().backward()
        actual = compiled_fn(weight, x)
        actual.square().sum().backward()
        assert _max_diff(x.grad, x_ref.grad) < 1e-5
    else:
        with tp.no_grad():
            expected = packed_fn(eager_weight, x_ref)
            actual = compiled_fn(weight, x)
    assert _max_diff(actual, expected) < 1e-5


@pytest.mark.parametrize("backend", BACKENDS)
def test_compiled_nested_and_multi_inner_wrappers(backend):
    tp.manual_seed(5)
    weight_data = tp.randn(4, 5)
    aux_data = tp.randn(4)
    x_data = tp.randn(3, 5)

    def make_pair():
        return _PairBox(
            weight_data.detach().clone().requires_grad_(True),
            aux_data.detach().clone().requires_grad_(True),
        )

    def make_nested():
        return _NestBox(make_pair())

    def pair_fn(box, value):
        scale = box.aux_tensor.sum() * 0.1 + 1.0
        return F.linear(value, box.weight_data) * scale

    def nested_fn(box, value):
        inner = box.payload
        return (
            F.linear(value, inner.weight_data)
            + inner.aux_tensor.sum()
        )

    for fn, make, unwrap in (
        (pair_fn, make_pair, lambda box: box),
        (nested_fn, make_nested, lambda box: box.payload),
    ):
        eager_box = make()
        eager_x = x_data.detach().clone().requires_grad_(True)
        expected = fn(eager_box, eager_x)
        expected.square().sum().backward()

        box = make()
        x = x_data.detach().clone().requires_grad_(True)
        compiled = tp.compile(fn, backend=backend)
        actual = compiled(box, x)
        actual.square().sum().backward()

        eager_inner = unwrap(eager_box)
        inner = unwrap(box)
        assert _max_diff(actual, expected) < 1e-5
        assert _max_diff(x.grad, eager_x.grad) < 1e-5
        assert _max_diff(
            inner.weight_data.grad, eager_inner.weight_data.grad
        ) < 1e-5
        assert _max_diff(
            inner.aux_tensor.grad, eager_inner.aux_tensor.grad
        ) < 1e-5


def _counting_symbolic_backend(artifacts, captured_inputs=None):
    def backend(graph_module, example_inputs, **kwargs):
        if captured_inputs is not None:
            captured_inputs.append(
                [
                    (type(value), tuple(value.shape), value.dtype)
                    for value in example_inputs
                ]
            )
        artifact = stax(graph_module, example_inputs, **kwargs)
        artifacts.append(artifact)
        return artifact

    backend.lowers_operator_graphs = True
    backend.supports_symbolic_shapes = True
    backend.trace_decompositions = stax.trace_decompositions
    return backend


def test_dense_symbolic_region_keeps_shared_artifact():
    artifacts = []
    compiled = tp.compile(
        lambda x: x + 1,
        backend=_counting_symbolic_backend(artifacts),
        dynamic_shapes={"x": {0: Dim("batch")}},
        strict_native=True,
    )
    for rows in (3, 5, 7):
        value = tp.randn(rows, 4)
        assert tp.allclose(compiled(value), value + 1)
    assert len(artifacts) == 1


def test_wrapper_symbolic_region_falls_back_to_flattened_autograd():
    class Module(nn.Module):
        def __init__(self):
            super().__init__()
            self.weight = BitNetTrainingLinearWeight(tp.randn(4, 5))
            self.bias = nn.Parameter(tp.randn(4))

        def forward(self, x):
            return F.linear(x, self.weight, self.bias)

    tp.manual_seed(6)
    module = Module().eval()
    module.weight.requires_grad_(False)
    module.weight._data.requires_grad_(False)
    module.bias.requires_grad_(False)
    artifacts = []
    compiled = tp.compile(
        module,
        backend=_counting_symbolic_backend(artifacts),
        dynamic_shapes={"x": {0: Dim("batch")}},
        strict_native=True,
    )
    for rows in (3, 5):
        x = tp.randn(rows, 5)
        with tp.no_grad():
            expected = module(x)
            actual = compiled(x)
        assert _max_diff(actual, expected) < 1e-5
    assert len(artifacts) == 1


@pytest.mark.parametrize(
    "weight_class",
    [
        BitNetTrainingLinearWeight,
        Int8QuantizedTrainingLinearWeight,
        Int8MixedPrecisionTrainingLinearWeight,
    ],
)
@pytest.mark.parametrize("training", [False, True])
def test_stax_quantized_wrapper_dynamic_shapes_share_artifacts(
    weight_class, training
):
    tp.manual_seed(7)
    eager = _WeightLinear(weight_class)
    module = _WeightLinear(weight_class)
    _copy_weights(module, eager)
    artifacts = []
    compiled = tp.compile(
        module,
        backend=_counting_symbolic_backend(artifacts),
        dynamic_shapes={"x": {0: Dim("batch")}},
        strict_native=True,
    )
    if not training:
        eager.eval()
        module.eval()
        for model in (eager, module):
            model.weight.requires_grad_(False)
            model.weight._data.requires_grad_(False)
            model.bias.requires_grad_(False)
    for rows in (3, 5, 2):
        x_eager = tp.randn(rows, 5, requires_grad=training)
        x_compiled = x_eager.detach().clone().requires_grad_(training)
        if training:
            expected = eager(x_eager)
            expected.square().sum().backward()
            actual = compiled(x_compiled)
            actual.square().sum().backward()
            assert _max_diff(actual, expected) < 1e-5
            assert _max_diff(x_compiled.grad, x_eager.grad) < 1e-5
            assert _max_diff(module.bias.grad, eager.bias.grad) < 1e-5
            assert module.weight.grad is not None
            assert module.weight._data.grad is not None
            assert _max_diff(
                module.weight.grad, eager.weight.grad
            ) < 1e-5
            assert _max_diff(
                module.weight._data.grad, eager.weight._data.grad
            ) < 1e-5
        else:
            with tp.no_grad():
                expected = eager(x_eager)
                actual = compiled(x_compiled)
            assert not actual.requires_grad
            assert _max_diff(actual, expected) < 1e-5
    assert len(artifacts) == (2 if training else 1)


@pytest.mark.parametrize("training", [False, True])
def test_stax_packed_wrapper_dynamic_shapes_share_artifacts(training):
    tp.manual_seed(8)
    source = tp.randn(4, 12)
    scale = source.abs().mean().clamp(min=1e-5)
    packed = pack_ternary(
        (source / scale).round().clamp(-1, 1).to(tp.int8)
    )
    bias = tp.randn(4)

    def make_module():
        module = _PackedLinear(
            packed.detach().clone(), scale.detach().clone()
        )
        with tp.no_grad():
            module.bias.copy_(bias)
        return module

    eager = make_module()
    module = make_module()
    artifacts = []
    captured_inputs = []
    compiled = tp.compile(
        module,
        backend=_counting_symbolic_backend(artifacts, captured_inputs),
        dynamic_shapes={"x": {0: Dim("batch")}},
        strict_native=True,
    )
    if not training:
        eager.eval()
        module.eval()
        eager.bias.requires_grad_(False)
        module.bias.requires_grad_(False)
    for rows in (3, 5, 2):
        x_eager = tp.randn(rows, 12, requires_grad=training)
        x_compiled = x_eager.detach().clone().requires_grad_(training)
        if training:
            expected = eager(x_eager)
            expected.square().sum().backward()
            actual = compiled(x_compiled)
            actual.square().sum().backward()
            assert _max_diff(actual, expected) < 1e-5
            assert _max_diff(x_compiled.grad, x_eager.grad) < 1e-5
            assert _max_diff(module.bias.grad, eager.bias.grad) < 1e-5
        else:
            with tp.no_grad():
                expected = eager(x_eager)
                actual = compiled(x_compiled)
            assert not actual.requires_grad
            assert _max_diff(actual, expected) < 1e-5
    assert len(artifacts) == (2 if training else 1)
    assert captured_inputs
    descriptors = captured_inputs[0]
    assert len(descriptors) == 4
    assert {
        shape: dtype for _, shape, dtype in descriptors
    } == {
        (4, 3): tp.uint8,
        (): tp.float32,
        (4,): tp.float32,
        (3, 12): tp.float32,
    }
    assert all(
        not issubclass(kind, BitNetPacked2bitLinearWeight)
        for kind, _, _ in descriptors
    )


@pytest.mark.parametrize("nested", [False, True])
@pytest.mark.parametrize("training", [False, True])
def test_stax_custom_wrapper_dynamic_shapes_share_artifacts(
    nested, training
):
    tp.manual_seed(9)
    weight_data = tp.randn(4, 5)
    aux_data = tp.randn(4)

    class BoxFn:
        def __call__(self, box, x):
            inner = box.payload if nested else box
            scale = inner.aux_tensor.sum() * 0.1 + 1.0
            return F.linear(x, inner.weight_data) * scale

    def make_box():
        pair = _PairBox(
            weight_data.detach().clone().requires_grad_(training),
            aux_data.detach().clone().requires_grad_(training),
        )
        return _NestBox(pair) if nested else pair

    def unwrap(box):
        return box.payload if nested else box

    artifacts = []
    compiled = tp.compile(
        BoxFn(),
        backend=_counting_symbolic_backend(artifacts),
        dynamic_shapes={"x": {0: Dim("batch")}},
        strict_native=True,
    )
    for rows in (3, 5, 2):
        x_eager = tp.randn(rows, 5, requires_grad=training)
        x_compiled = x_eager.detach().clone().requires_grad_(training)
        eager_box = make_box()
        box = make_box()
        if training:
            expected = BoxFn()(eager_box, x_eager)
            expected.square().sum().backward()
            actual = compiled(box, x_compiled)
            actual.square().sum().backward()
            assert _max_diff(actual, expected) < 1e-5
            assert _max_diff(x_compiled.grad, x_eager.grad) < 1e-5
            eager_inner = unwrap(eager_box)
            inner = unwrap(box)
            assert _max_diff(
                inner.weight_data.grad, eager_inner.weight_data.grad
            ) < 1e-5
            assert _max_diff(
                inner.aux_tensor.grad, eager_inner.aux_tensor.grad
            ) < 1e-5
        else:
            with tp.no_grad():
                expected = BoxFn()(eager_box, x_eager)
                actual = compiled(box, x_compiled)
            assert not actual.requires_grad
            assert _max_diff(actual, expected) < 1e-5
    assert len(artifacts) == (2 if training else 1)


@pytest.mark.parametrize("backend", BACKENDS)
def test_wrapper_regions_trace_dense_graphs_without_direct_inference(backend):
    dense = tp.compile(lambda x: x + 1, backend=backend)
    with tp.no_grad():
        dense(tp.randn(3, 4))
    dense_value = next(iter(dense._tensorplay_cache.values()))
    assert getattr(dense_value, "_region", None) is not None
    assert getattr(dense_value._compiled, "_replay_entry", None) is not None
    assert (
        getattr(
            dense_value._compiled,
            "_tensorplay_region_callable",
            None,
        )
        is not None
    )
    assert any(
        graph.meta.get("aot_inference_leaf")
        for graph in dense_value._tensorplay_aot_graphs
    )

    class Module(nn.Module):
        def __init__(self):
            super().__init__()
            self.weight = BitNetTrainingLinearWeight(tp.randn(4, 5))
            self.bias = nn.Parameter(tp.randn(4))

        def forward(self, x):
            return F.linear(x, self.weight, self.bias)

    module = Module()
    compiled = tp.compile(module, backend=backend)
    with tp.no_grad():
        compiled(tp.randn(3, 5))
    value = next(iter(compiled._tensorplay_cache.values()))
    inner = getattr(value, "_compiled", None)
    assert getattr(value, "_region", None) is None
    assert getattr(inner, "_replay_entry", None) is None
    assert (
        getattr(inner, "_tensorplay_region_callable", None) is None
    )
    graphs = value._tensorplay_aot_graphs
    assert len(graphs) == 1
    graph = graphs[0]
    assert graph.meta.get("aot_inference_leaf") is None
    placeholders = [
        node for node in graph.graph.nodes if node.op == "placeholder"
    ]
    assert len(placeholders) == 3
    targets = [
        getattr(node.target, "__name__", str(node.target))
        for node in graph.graph.nodes
        if node.op in ("call_function", "call_method")
    ]
    assert "linear" not in targets
    assert "linear.default" not in targets
    assert "_quantized_packed_run.default" in targets


@pytest.mark.parametrize("backend", BACKENDS)
@pytest.mark.parametrize("kind", ["training", "packed"])
def test_compiled_wrapper_clone_and_detach_outputs(backend, kind):
    tp.manual_seed(11)
    if kind == "training":
        weight_data = tp.randn(4, 5)

        def make_weight():
            return BitNetTrainingLinearWeight(weight_data.detach().clone())

        width = 5
    else:
        source = tp.randn(4, 12)
        scale = source.abs().mean().clamp(min=1e-5)
        packed = pack_ternary(
            (source / scale).round().clamp(-1, 1).to(tp.int8)
        )

        def make_weight():
            return BitNetPacked2bitLinearWeight(
                packed.detach().clone(), scale.detach().clone()
            )

        width = 12

    def fn(weight, value):
        return F.linear(value, weight), weight.clone(), weight.detach()

    eager_weight = make_weight()
    compiled_weight = make_weight()
    x_eager = tp.randn(3, width, requires_grad=True)
    x_compiled = x_eager.detach().clone().requires_grad_(True)
    expected = fn(eager_weight, x_eager)
    compiled = tp.compile(fn, backend=backend)
    actual = compiled(compiled_weight, x_compiled)

    assert _max_diff(actual[0], expected[0]) < 1e-5
    assert type(actual[1]) is type(compiled_weight)
    assert type(expected[1]) is type(eager_weight)
    if kind == "training":
        assert _max_diff(actual[1]._data, expected[1]._data) < 1e-5
        assert tp.equal(actual[2], compiled_weight._data)
        assert tp.equal(expected[2], eager_weight._data)
        assert not hasattr(actual[2], "int_data")
        (
            expected[0].square().sum() + (expected[1] * 2.0).sum()
        ).backward()
        (
            actual[0].square().sum() + (actual[1] * 2.0).sum()
        ).backward()
        assert _max_diff(x_compiled.grad, x_eager.grad) < 1e-5
        assert _max_diff(
            compiled_weight._data.grad, eager_weight._data.grad
        ) < 1e-5
    else:
        assert tp.equal(actual[1].int_data, compiled_weight.int_data)
        assert tp.equal(expected[1].int_data, eager_weight.int_data)
        assert _max_diff(actual[1].scale, compiled_weight.scale) < 1e-6
        assert tp.equal(actual[2], compiled_weight.int_data)
        assert tp.equal(expected[2], eager_weight.int_data)
        assert not hasattr(actual[2], "int_data")
