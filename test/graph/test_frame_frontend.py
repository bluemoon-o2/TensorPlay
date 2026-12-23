"""Frame-level capture: side-effect replay and opaque graph calls."""

from __future__ import annotations

import numpy as np
import pytest

import tensorplay as tp
from tensorplay.compiler import config as compiler_config


_calls = []
_slots = {}
_history = []


class _Holder:
    pass


class _Recorder:
    def __init__(self) -> None:
        self.items = []

    def record(self, value) -> None:
        self.items.append(value)


_holder = _Holder()
_recorder = _Recorder()
_module_value = None


def _reset_effects() -> None:
    _calls.clear()
    _slots.clear()
    _history.clear()
    _holder.__dict__.clear()
    _recorder.items.clear()


def _effect_stream(x):
    y = x * 2
    _calls.append(y)
    _calls[0] = y + 1
    _slots["value"] = y + 2
    _slots["value"] += 1
    _holder.value = y + 3
    _holder.value += 2
    return y


def _delete_effects(x):
    y = x + 5
    _slots["keep"] = y
    _slots["drop"] = y
    del _slots["drop"]
    _holder.temp = y
    del _holder.temp
    return y


def _print_effect(x):
    y = x + 1
    print("frame-print", y.shape[0], y.numel())
    return y


def _append_helper(values, value):
    values.append(value)


def _helper_effect(x):
    y = x * 3
    _append_helper(_calls, y)
    return y + 1


def _method_effect(x):
    y = x * 4
    _recorder.record(y)
    return y + 1


class _ChildModule(tp.nn.Module):
    def forward(self, x):
        _history.append(("child", x.shape[0]))
        return x + 1


class _ParentModule(tp.nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.child = _ChildModule()

    def forward(self, x):
        y = self.child(x) * 2
        _holder.value = y
        return y


class _StrictBox:
    def __init__(self, value) -> None:
        if not isinstance(value, tp.Tensor):
            raise TypeError("concrete tensor required")
        self.value = value

    def plus(self, other):
        return _StrictBox(self.value + other)

    def unwrap(self):
        return self.value


def _box_break(x):
    boxed = _StrictBox(x * 2)
    return boxed.plus(3).unwrap() + 1


def _make_scaled_lambda():
    scale = tp.tensor([2.0])
    return lambda x: (_history.append(("lambda", x.shape[0])), x * scale)[1]


class _BoundAdder:
    def apply(self, x):
        return x * 2 + 1


def _numpy_break(x):
    y = x * 2
    array = np.array(y)
    z = tp.as_tensor(array)
    return z + 1


def _make_lifted_effect():
    scale = tp.tensor([2.0])

    def lifted(x):
        y = x * scale
        _calls.append(y)
        return y + 1

    return lifted


def _make_lifted_opaque():
    bias = tp.tensor([1.0])

    def lifted(x):
        boxed = _StrictBox(x * 2 + bias)
        return boxed.plus(3).unwrap()

    return lifted


def _read_back_effect(x):
    y = x * 3
    slots = {}
    slots["value"] = y
    _calls.append(slots["value"])
    return slots["value"] + 1


def _append_read_back_effect(x):
    y = x * 5
    items = []
    items.append(y)
    _holder.items = items
    return _holder.items[0] + 1


def _module_attribute_effect(x):
    y = x * 4
    import sys

    module = sys.modules[__name__]
    module._module_value = y
    return module._module_value + 1


def _plain_add(x):
    return x + 1


def _data_dependent_length(x):
    selected = x[x > 0]
    return x + 1 if selected.numel() > 0 else x - 1


@pytest.mark.parametrize("backend", ["eager", "stax"])
def test_container_and_attribute_effects_replay(backend):
    _reset_effects()
    compiled = tp.compile(_effect_stream, backend=backend)
    out = compiled(tp.tensor([1.0, 2.0]))
    assert out.tolist() == [2.0, 4.0]
    assert [item.tolist() for item in _calls] == [[3.0, 5.0]]
    assert _slots["value"].tolist() == [5.0, 7.0]
    assert _holder.value.tolist() == [7.0, 9.0]

    _reset_effects()
    out2 = compiled(tp.tensor([3.0, 4.0]))
    assert out2.tolist() == [6.0, 8.0]
    assert [item.tolist() for item in _calls] == [[7.0, 9.0]]
    assert _slots["value"].tolist() == [9.0, 11.0]
    assert _holder.value.tolist() == [11.0, 13.0]


@pytest.mark.parametrize("backend", ["eager", "stax"])
def test_mutated_state_is_readable_in_graph_and_replayed(backend):
    _reset_effects()
    compiled = tp.compile(_read_back_effect, backend=backend)
    assert compiled(tp.tensor([1.0, 2.0])).tolist() == [4.0, 7.0]
    assert [item.tolist() for item in _calls] == [[3.0, 6.0]]
    assert compiled(tp.tensor([3.0, 4.0])).tolist() == [10.0, 13.0]
    assert [item.tolist() for item in _calls][-1] == [9.0, 12.0]

    _reset_effects()
    module_compiled = tp.compile(_module_attribute_effect, backend=backend)
    assert module_compiled(tp.tensor([1.0, 2.0])).tolist() == [5.0, 9.0]
    assert _module_value.tolist() == [4.0, 8.0]
    assert module_compiled(tp.tensor([3.0, 4.0])).tolist() == [13.0, 17.0]
    assert _module_value.tolist() == [12.0, 16.0]


@pytest.mark.parametrize("backend", ["eager", "stax"])
def test_appended_values_remain_traceable_and_materialize(backend):
    _reset_effects()
    compiled = tp.compile(_append_read_back_effect, backend=backend)
    assert compiled(tp.tensor([1.0, 2.0])).tolist() == [6.0, 11.0]
    assert [item.tolist() for item in _holder.items] == [[5.0, 10.0]]
    assert compiled(tp.tensor([3.0, 4.0])).tolist() == [16.0, 21.0]
    assert all(item.shape == (2,) for item in _holder.items)


@pytest.mark.parametrize("backend", ["eager", "stax"])
def test_delete_actions_replay(backend):
    _reset_effects()
    compiled = tp.compile(_delete_effects, backend=backend)
    out = compiled(tp.tensor([1.0, 2.0]))
    assert out.tolist() == [6.0, 7.0]
    assert set(_slots) == {"keep"}
    assert _slots["keep"].tolist() == [6.0, 7.0]
    assert not hasattr(_holder, "temp")

    _reset_effects()
    out2 = compiled(tp.tensor([3.0, 4.0]))
    assert out2.tolist() == [8.0, 9.0]
    assert _slots["keep"].tolist() == [8.0, 9.0]
    assert "drop" not in _slots
    assert not hasattr(_holder, "temp")


def test_print_effect_replays_once_per_call(capsys):
    _reset_effects()
    compiled = tp.compile(_print_effect, backend="eager")
    out = compiled(tp.tensor([1.0, 2.0]))
    assert out.tolist() == [2.0, 3.0]
    assert capsys.readouterr().out.count("frame-print") == 1

    out2 = compiled(tp.tensor([3.0, 4.0]))
    assert out2.tolist() == [4.0, 5.0]
    assert capsys.readouterr().out.count("frame-print") == 1


@pytest.mark.parametrize("backend", ["eager", "stax"])
def test_helper_function_and_bound_method_effects_replay(backend):
    _reset_effects()
    helper = tp.compile(_helper_effect, backend=backend)
    assert helper(tp.tensor([1.0, 2.0])).tolist() == [4.0, 7.0]
    assert [item.tolist() for item in _calls] == [[3.0, 6.0]]
    _reset_effects()
    assert helper(tp.tensor([3.0, 4.0])).tolist() == [10.0, 13.0]
    assert [item.tolist() for item in _calls] == [[9.0, 12.0]]

    _reset_effects()
    method = tp.compile(_method_effect, backend=backend)
    assert method(tp.tensor([1.0, 2.0])).tolist() == [5.0, 9.0]
    assert [item.tolist() for item in _recorder.items] == [[4.0, 8.0]]
    _reset_effects()
    assert method(tp.tensor([3.0, 4.0])).tolist() == [13.0, 17.0]
    assert [item.tolist() for item in _recorder.items] == [[12.0, 16.0]]


@pytest.mark.parametrize("backend", ["eager", "stax"])
def test_module_and_child_module_effects_replay(backend):
    _reset_effects()
    compiled = tp.compile(_ParentModule(), backend=backend)
    assert compiled(tp.tensor([1.0, 2.0])).tolist() == [4.0, 6.0]
    assert _history == [("child", 2)]
    assert _holder.value.tolist() == [4.0, 6.0]

    _reset_effects()
    assert compiled(tp.tensor([3.0, 4.0])).tolist() == [8.0, 10.0]
    assert _history == [("child", 2)]
    assert _holder.value.tolist() == [8.0, 10.0]


@pytest.mark.parametrize("backend", ["eager", "stax"])
def test_opaque_wrapper_construction_is_a_graph_call(backend):
    _reset_effects()
    compiled = tp.compile(_box_break, backend=backend)
    assert compiled(tp.tensor([1.0, 2.0])).tolist() == [6.0, 8.0]
    assert compiled(tp.tensor([3.0, 4.0])).tolist() == [10.0, 12.0]
    assert compiled(tp.tensor([5.0, 6.0])).tolist() == [14.0, 16.0]


@pytest.mark.parametrize("backend", ["eager", "stax"])
def test_numpy_graph_break_tracks_runtime_values(backend):
    _reset_effects()
    compiled = tp.compile(_numpy_break, backend=backend)
    assert compiled(tp.ones(3)).tolist() == [3.0, 3.0, 3.0]
    assert compiled(tp.tensor([2.0, 3.0, 4.0])).tolist() == [5.0, 7.0, 9.0]
    assert compiled(tp.tensor([5.0, 6.0, 7.0])).tolist() == [11.0, 13.0, 15.0]


@pytest.mark.parametrize("backend", ["eager", "stax"])
def test_lifted_free_tensor_effects_and_opaques(backend):
    _reset_effects()
    effect = tp.compile(_make_lifted_effect(), backend=backend)
    assert effect(tp.tensor([1.0, 2.0])).tolist() == [3.0, 5.0]
    assert [item.tolist() for item in _calls] == [[2.0, 4.0]]
    _reset_effects()
    assert effect(tp.tensor([3.0, 4.0])).tolist() == [7.0, 9.0]
    assert [item.tolist() for item in _calls] == [[6.0, 8.0]]

    opaque = tp.compile(_make_lifted_opaque(), backend=backend)
    assert opaque(tp.tensor([1.0, 2.0])).tolist() == [6.0, 8.0]
    assert opaque(tp.tensor([3.0, 4.0])).tolist() == [10.0, 12.0]


def test_frontend_config_selection_and_validation(monkeypatch):
    captured = []

    @tp._stax.register_backend(name="frame_meta_probe")
    def probe(graph_module, example_inputs, **kwargs):
        captured.append(graph_module.meta.get("frontend"))
        return graph_module.forward

    try:
        _reset_effects()
        monkeypatch.setattr(compiler_config, "frontend", "auto")
        compiled = tp.compile(_effect_stream, backend="frame_meta_probe")
        assert compiled(tp.tensor([1.0, 2.0])).tolist() == [2.0, 4.0]
        assert captured[-1] == "frame"

        _reset_effects()
        captured.clear()
        monkeypatch.setattr(compiler_config, "frontend", "graph")
        compiled_graph = tp.compile(_effect_stream, backend="frame_meta_probe")
        assert compiled_graph(tp.tensor([1.0, 2.0])).tolist() == [2.0, 4.0]
        assert captured[-1] is None
        _reset_effects()

        captured.clear()
        monkeypatch.setattr(compiler_config, "frontend", "frame")
        compiled_auto = tp.compile(_plain_add, backend="frame_meta_probe")
        assert compiled_auto(tp.tensor([1.0, 2.0])).tolist() == [2.0, 3.0]
        assert captured[-1] == "frame"

        captured.clear()
        compiled_lambda = tp.compile(
            lambda x: x * 2 + 1, backend="frame_meta_probe"
        )
        assert compiled_lambda(tp.tensor([1.0, 2.0])).tolist() == [3.0, 5.0]
        assert captured[-1] == "frame"

        captured.clear()
        adder = _BoundAdder()
        compiled_bound = tp.compile(adder.apply, backend="frame_meta_probe")
        assert compiled_bound(tp.tensor([1.0, 2.0])).tolist() == [3.0, 5.0]
        assert captured[-1] == "frame"

        monkeypatch.setattr(compiler_config, "frontend", "unknown")
        with pytest.raises(ValueError, match="frontend"):
            tp.compile(_plain_add, backend="frame_meta_probe")(tp.ones(2))
    finally:
        tp._stax.unregister_backend("frame_meta_probe")


@pytest.mark.parametrize("backend", ["eager", "stax"])
def test_closure_lambda_replays_effects(backend):
    _reset_effects()
    fn = _make_scaled_lambda()
    compiled = tp.compile(fn, backend=backend)
    assert compiled(tp.tensor([1.0, 2.0])).tolist() == [2.0, 4.0]
    assert _history == [("lambda", 2)]
    _reset_effects()
    assert compiled(tp.tensor([3.0, 4.0])).tolist() == [6.0, 8.0]
    assert _history == [("lambda", 2)]


def test_uninspectable_callable_falls_back_to_graph(monkeypatch):
    namespace = {}
    exec("def generated(x):\n    return x + 2\n", namespace)
    monkeypatch.setattr(compiler_config, "frontend", "frame")
    compiled = tp.compile(namespace["generated"], backend="eager")
    assert compiled(tp.tensor([1.0, 2.0])).tolist() == [3.0, 4.0]


@pytest.mark.parametrize("backend", ["eager", "stax"])
@pytest.mark.parametrize("frontend", ["auto", "frame"])
def test_data_dependent_extent_branch_is_guarded_in_frame_capture(
    monkeypatch, frontend, backend
):
    monkeypatch.setattr(compiler_config, "frontend", frontend)
    compiled = tp.compile(_data_dependent_length, backend=backend)
    for values in (
        [-1.0, 2.0, -3.0, 4.0],
        [-1.0, -2.0, -3.0],
        [5.0, 6.0, 7.0],
        [1.0, 2.0, 3.0, 4.0],
    ):
        x = tp.tensor(values)
        assert compiled(x).tolist() == _data_dependent_length(x).tolist()
