"""Frame-level capture of Python code around graph operations.

The proxy tracer records operations by handing stand-ins to the program.
That works while every value in a call is a stand-in, but a Python effect
(calling a mutating method, writing an attribute or invoking a helper that
does either) and an operation that rejects stand-ins cannot be represented
by the call itself.  This module instruments the user program at the Python
frame level so those boundaries become explicit:

* Every call is routed through a per-capture runtime.  Pure operations still
  run on the graph stand-ins exactly as before.  A call that cannot accept a
  stand-in is evaluated on the recorded examples and kept in the graph as a
  single ordinary call node, together with the example it produced.
* Python-side effects are evaluated while the frame runs so control flow sees
  their result, and are also scheduled as runtime actions.  Actions are
  replayed after the compiled graph on every later call.  The capture pass
  already executed them once, so the first invocation of the freshly built
  artifact skips those that ran during capture.
* Stores to attributes and mapping entries are instrumented as well, so
  mutations performed without a call are replayed with the rest.

Source positions come from :mod:`ast`, which is stable across the supported
Python versions.  The bytecode helper at the bottom is only used to spot
mutating calls when deciding whether a callable benefits from this frontend;
capture semantics never depend on numeric opcodes.
"""

from __future__ import annotations

import ast
import builtins
import collections
import contextlib
import contextvars
import inspect
import io
import operator
import textwrap
import threading
import types
from collections.abc import Callable, Mapping
from typing import Any

import tensorplay

from ._utils import GraphCaptureError, _capture_disabled, _executing_sample
from .node import Node
from .proxy import Proxy, _apply_preserved_node_meta
from .tracer import _UNRESOLVED


_MISSING = object()
_IO_TYPES = (io.TextIOBase, io.BufferedIOBase, io.RawIOBase)
_MUTABLE_CONTAINER_TYPES = (list, dict, set, bytearray, collections.deque, *_IO_TYPES)
_LOCAL_CONTAINER_CONSTRUCTORS = frozenset(
    {
        builtins.list,
        builtins.dict,
        builtins.set,
        builtins.bytearray,
        collections.deque,
    }
)

# Methods whose invocation mutates a Python container or external sink.
_MUTATING_METHODS = frozenset(
    {
        "append",
        "appendleft",
        "add",
        "clear",
        "discard",
        "extend",
        "extendleft",
        "insert",
        "pop",
        "popleft",
        "popitem",
        "remove",
        "reverse",
        "setdefault",
        "sort",
        "update",
        "write",
        "writelines",
        "__setitem__",
        "__delitem__",
        "setitem",
        "delitem",
    }
)

# Plain functions that perform a Python-level effect.
_SIDE_EFFECT_FUNCTIONS = frozenset(
    {
        builtins.print,
        builtins.setattr,
        builtins.delattr,
    }
)

# Pure builtins a call can safely go straight through the interpreter for.
_PURE_BUILTINS = frozenset(
    {
        builtins.abs,
        builtins.all,
        builtins.any,
        builtins.bool,
        builtins.callable,
        builtins.chr,
        builtins.complex,
        builtins.dict,
        builtins.divmod,
        builtins.enumerate,
        builtins.filter,
        builtins.float,
        builtins.format,
        builtins.frozenset,
        builtins.getattr,
        builtins.globals,
        builtins.hasattr,
        builtins.hash,
        builtins.id,
        builtins.int,
        builtins.isinstance,
        builtins.issubclass,
        builtins.iter,
        builtins.len,
        builtins.list,
        builtins.map,
        builtins.max,
        builtins.min,
        builtins.next,
        builtins.ord,
        builtins.pow,
        builtins.range,
        builtins.repr,
        builtins.round,
        builtins.set,
        builtins.slice,
        builtins.sorted,
        builtins.str,
        builtins.sum,
        builtins.tuple,
        builtins.type,
        builtins.zip,
    }
)


_fullgraph_mode: contextvars.ContextVar[bool] = contextvars.ContextVar(
    "_tp_fullgraph_mode", default=False
)
_active_graph_tracer: contextvars.ContextVar[Any] = contextvars.ContextVar(
    "_tp_active_graph_tracer", default=None
)


class _GraphBreakMarker:
    """Graph IR marker emitted by :func:`tensorplay.compiler.graph_break`."""

    __slots__ = ("reason", "__name__")

    def __init__(self, reason: str | None = None) -> None:
        self.reason = reason
        self.__name__ = "graph_break"

    def __call__(self, *args: Any, **kwargs: Any) -> None:
        return None

    def __repr__(self) -> str:
        if self.reason:
            return f"GraphBreak({self.reason!r})"
        return "GraphBreak()"


class _EffectMarker:
    """Chronological side-effect marker kept inside break-partitioned graphs."""

    __slots__ = ("action_index", "action", "__name__")

    def __init__(self, action_index: int, action: Any) -> None:
        self.action_index = action_index
        self.action = action
        self.__name__ = f"effect_{action_index}"

    def __call__(self, *args: Any, **kwargs: Any) -> None:
        return None

    def __repr__(self) -> str:
        return f"EffectMarker({self.action_index})"


def graph_break(reason: str | None = None) -> None:
    """Explicitly partition the compiled graph at this point.

    Outside compilation this is a zero-cost no-op.  Inside ``tp.compile(...,
    fullgraph=False)`` it forces the region splitter to compile the pure tensor
    computations before and after this point as independent subgraphs.  Inside
    ``fullgraph=True`` it raises :class:`GraphCaptureError`.
    """

    tracer = _active_graph_tracer.get()
    if tracer is None or _capture_disabled.get():
        return None
    if _fullgraph_mode.get():
        detail = f" ({reason})" if reason else ""
        raise GraphCaptureError(
            f"graph break requested via tensorplay.compiler.graph_break(){detail} "
            "under fullgraph=True"
        )
    marker = _GraphBreakMarker(reason=reason)
    node = tracer.graph.create_node(
        "call_function",
        marker,
        (),
        {},
        name="graph_break",
    )
    _apply_preserved_node_meta(node)
    node.meta["side_effect"] = True
    node.meta["is_impure"] = True
    node.meta["tp_sample_is_tensor"] = True
    return None


class _OpaqueCall:
    """A graph target that runs an arbitrary callable at execution time.

    The wrapped callable stays a single node with the original tensor
    arguments in their original positions, so graph transforms and backends
    see the operands as ordinary inputs.  An array-like result can be brought
    into the tensor value domain without changing the call's arguments.
    """

    def __init__(
        self,
        target: Any,
        *,
        convert_tensor: bool = False,
        reuse_capture_output: bool = True,
        is_pure_leaf: bool = False,
    ) -> None:
        self.target = target
        self.convert_tensor = convert_tensor
        self.reuse_capture_output = reuse_capture_output
        self.is_pure_leaf = is_pure_leaf
        self.__name__ = getattr(target, "__name__", None) or type(target).__name__

    def __call__(self, *args: Any, **kwargs: Any) -> Any:
        from tensorplay.graph.experimental._dispatch_trace import active_dispatch_tracer
        from tensorplay.utils._dispatch import _disable_current_modes

        tracer = active_dispatch_tracer()
        if tracer is None:
            result = self.target(*args, **kwargs)
            if self.convert_tensor:
                return tensorplay.as_tensor(result)
            return result
        # A later compilation stage traces the captured graph on real values.
        # The call stays one node over the traced inputs; running its body
        # with the dispatch modes lifted keeps internal operators out of that
        # graph, where they would name the example values rather than the
        # node's inputs.
        with _disable_current_modes():
            result = self.target(*args, **kwargs)
            if self.convert_tensor:
                result = tensorplay.as_tensor(result)
        tracer.record(self, args, kwargs, result)
        return result

    def __repr__(self) -> str:
        return f"OpaqueCall({self.target!r})"


def _is_traceable_tensor_leaf(target: Any) -> bool:
    """Return True for pure tensorplay leaf kernels safe to keep inside a compiled graph."""

    mod = getattr(target, "__module__", "") or ""
    name = getattr(target, "__name__", "") or ""
    if mod == "tensorplay.nvfp4" and name == "gemv":
        return True
    if mod == "tensorplay.fp8kv" and name == "attention":
        return True
    c_mod = getattr(tensorplay, "_C", None)
    if c_mod is not None and name in (
        "_nvfp4_gemv",
        "_fp8_kv_attention",
        "_weight_int4pack_mm",
    ):
        return getattr(c_mod, name, None) is target
    return False


def _is_proxy(value: Any) -> bool:
    return isinstance(value, Proxy)


def _contains_proxy(value: Any, seen: set[int] | None = None) -> bool:
    if _is_proxy(value):
        return True
    if value is None or isinstance(value, (bool, int, float, complex, str, bytes)):
        return False
    if seen is None:
        seen = set()
    marker = id(value)
    if marker in seen:
        return False
    seen.add(marker)
    if isinstance(value, (tuple, list, set, frozenset)):
        return any(_contains_proxy(item, seen) for item in value)
    if isinstance(value, Mapping):
        return any(
            _contains_proxy(key, seen) or _contains_proxy(item, seen)
            for key, item in value.items()
        )
    if isinstance(value, slice):
        return any(
            _contains_proxy(item, seen)
            for item in (value.start, value.stop, value.step)
        )
    return False


class _Const:
    __slots__ = ("value",)

    def __init__(self, value: Any) -> None:
        self.value = value


class _NodeRef:
    __slots__ = ("node", "output_index")

    def __init__(self, node: Node) -> None:
        self.node = node
        self.output_index: int | None = None


class _ObjectRef:
    """A runtime value that is resolved to the same Python object."""

    __slots__ = ("value",)

    def __init__(self, value: Any) -> None:
        self.value = value


class _Action:
    __slots__ = ("target", "args_spec", "kwargs_spec", "executed")

    def __init__(
        self,
        target: Any,
        args_spec: Any,
        kwargs_spec: Any,
        *,
        executed: bool,
    ) -> None:
        self.target = target
        self.args_spec = args_spec
        self.kwargs_spec = kwargs_spec
        self.executed = executed


def _augmented_attr(object_: Any, name: str, binary_op: Any, value: Any) -> None:
    setattr(object_, name, binary_op(getattr(object_, name), value))


def _augmented_item(object_: Any, key: Any, binary_op: Any, value: Any) -> None:
    object_[key] = binary_op(object_[key], value)


def _encode_spec(
    value: Any,
    *,
    preserve_identity: bool = False,
    state_containers: set[int] | None = None,
) -> Any:
    """Describe a runtime argument using constants and graph output slots.

    A concrete container with no graph values in it stays one constant, so
    its object identity and any future mutation on it are preserved.  A
    container that has already been used as an effect receiver keeps that
    identity too, because later actions observe its mutations.  Any other
    container carrying a stand-in is rebuilt leaf by leaf at runtime.
    """

    if preserve_identity:
        return _ObjectRef(value)
    if _is_proxy(value):
        return _NodeRef(value.node)
    if isinstance(value, Node):
        return _NodeRef(value)
    if (
        state_containers is not None
        and isinstance(value, _MUTABLE_CONTAINER_TYPES)
        and id(value) in state_containers
    ):
        return _ObjectRef(value)
    if not _contains_proxy(value):
        return _Const(value)
    if isinstance(value, tuple):
        return (
            "tuple",
            tuple(
                _encode_spec(
                    item,
                    state_containers=state_containers,
                )
                for item in value
            ),
        )
    if isinstance(value, list):
        return (
            "list",
            [
                _encode_spec(
                    item,
                    state_containers=state_containers,
                )
                for item in value
            ],
        )
    if isinstance(value, dict):
        return (
            "dict",
            tuple(
                (
                    _encode_spec(
                        key,
                        state_containers=state_containers,
                    ),
                    _encode_spec(
                        item,
                        state_containers=state_containers,
                    ),
                )
                for key, item in value.items()
            ),
        )
    if isinstance(value, slice):
        return (
            "slice",
            _encode_spec(
                value.start,
                state_containers=state_containers,
            ),
            _encode_spec(
                value.stop,
                state_containers=state_containers,
            ),
            _encode_spec(
                value.step,
                state_containers=state_containers,
            ),
        )
    return _Const(value)


def _resolve_spec(spec: Any, extra_values: tuple[Any, ...]) -> Any:
    if isinstance(spec, (_Const, _ObjectRef)):
        return spec.value
    if isinstance(spec, _NodeRef):
        if spec.output_index is None:
            raise RuntimeError("frame action refers to an unresolved graph value")
        return extra_values[spec.output_index]
    kind = spec[0]
    if kind == "tuple":
        return tuple(_resolve_spec(item, extra_values) for item in spec[1])
    if kind == "list":
        return [_resolve_spec(item, extra_values) for item in spec[1]]
    if kind == "dict":
        return {
            _resolve_spec(key, extra_values): _resolve_spec(item, extra_values)
            for key, item in spec[1]
        }
    if kind == "slice":
        return slice(
            _resolve_spec(spec[1], extra_values),
            _resolve_spec(spec[2], extra_values),
            _resolve_spec(spec[3], extra_values),
        )
    raise RuntimeError(f"unknown frame action value kind {kind!r}")


def _collect_node_refs(spec: Any, out: list[_NodeRef]) -> None:
    if isinstance(spec, _NodeRef):
        out.append(spec)
        return
    if not isinstance(spec, tuple) or not spec:
        return
    kind = spec[0]
    if kind in ("tuple", "list"):
        for item in spec[1]:
            _collect_node_refs(item, out)
    elif kind == "dict":
        for key, item in spec[1]:
            _collect_node_refs(key, out)
            _collect_node_refs(item, out)
    elif kind == "slice":
        for item in spec[1:]:
            _collect_node_refs(item, out)


def _collect_object_refs(spec: Any, out: list[Any]) -> None:
    if isinstance(spec, _ObjectRef):
        out.append(spec.value)
        return
    if not isinstance(spec, tuple) or not spec:
        return
    kind = spec[0]
    if kind in ("tuple", "list"):
        for item in spec[1]:
            _collect_object_refs(item, out)
    elif kind == "dict":
        for key, item in spec[1]:
            _collect_object_refs(key, out)
            _collect_object_refs(item, out)
    elif kind == "slice":
        for item in spec[1:]:
            _collect_object_refs(item, out)


def _collect_container_ids(
    value: Any,
    local_ids: set[int],
    out: set[int],
    seen: set[int] | None = None,
) -> None:
    if seen is None:
        seen = set()
    if isinstance(value, (_ObjectRef, _Const)):
        _collect_container_ids(value.value, local_ids, out, seen)
        return
    if isinstance(value, _NodeRef):
        return
    if isinstance(value, tuple) and value and value[0] in ("tuple", "list", "dict", "slice"):
        kind = value[0]
        if kind in ("tuple", "list"):
            for item in value[1]:
                _collect_container_ids(item, local_ids, out, seen)
        elif kind == "dict":
            for key, item in value[1]:
                _collect_container_ids(key, local_ids, out, seen)
                _collect_container_ids(item, local_ids, out, seen)
        elif kind == "slice":
            for item in value[1:]:
                _collect_container_ids(item, local_ids, out, seen)
        return
    if value is None or isinstance(
        value, (bool, int, float, complex, str, bytes, range, type, Node, Proxy, tensorplay.Tensor)
    ):
        return
    marker = id(value)
    if marker in seen:
        return
    seen.add(marker)
    if marker in local_ids:
        out.add(marker)
    if isinstance(value, (tuple, list, set, frozenset, collections.deque)):
        for item in value:
            _collect_container_ids(item, local_ids, out, seen)
    elif isinstance(value, Mapping):
        for key, item in value.items():
            _collect_container_ids(key, local_ids, out, seen)
            _collect_container_ids(item, local_ids, out, seen)


def _action_receiver(action: _Action) -> Any:
    owner = getattr(action.target, "__self__", None)
    if owner is not None:
        return owner
    idx = _receiver_argument_index(action.target)
    if idx is not None:
        args_spec = action.args_spec
        if (
            isinstance(args_spec, tuple)
            and len(args_spec) == 2
            and args_spec[0] == "tuple"
            and idx < len(args_spec[1])
        ):
            receiver_spec = args_spec[1][idx]
            if isinstance(receiver_spec, (_ObjectRef, _Const)):
                return receiver_spec.value
    return _MISSING


def _receiver_argument_index(target: Any) -> int | None:
    if target in (
        operator.setitem,
        operator.delitem,
        builtins.setattr,
        builtins.delattr,
        _augmented_attr,
        _augmented_item,
    ):
        return 0
    if getattr(target, "__self__", None) is not None:
        return None
    owner_class = getattr(target, "__objclass__", None)
    name = getattr(target, "__name__", None)
    if (
        isinstance(owner_class, type)
        and issubclass(owner_class, _MUTABLE_CONTAINER_TYPES)
        and name in _MUTATING_METHODS
    ):
        return 0
    return None


def _is_feedback_mutation(target: Any) -> bool:
    if target in (
        operator.setitem,
        operator.delitem,
        builtins.setattr,
        builtins.delattr,
        _augmented_attr,
        _augmented_item,
    ):
        return True
    owner = getattr(target, "__self__", None)
    if owner is not None:
        return isinstance(owner, _MUTABLE_CONTAINER_TYPES) and not isinstance(
            owner, _IO_TYPES
        )
    owner_class = getattr(target, "__objclass__", None)
    return (
        isinstance(owner_class, type)
        and issubclass(owner_class, _MUTABLE_CONTAINER_TYPES)
        and not issubclass(owner_class, _IO_TYPES)
    )


def _materialize_captured_value(
    value: Any,
    tracer: Any,
    seen: set[int],
) -> Any:
    """Replace graph stand-ins left in user state by their example values."""

    if isinstance(value, (Proxy, Node)):
        sample = tracer.resolve_sample(value)
        return value if sample is _UNRESOLVED else sample
    if isinstance(value, tensorplay.Tensor):
        return value
    if value is None or isinstance(
        value,
        (
            bool,
            int,
            float,
            complex,
            str,
            bytes,
            bytearray,
            range,
            slice,
            type,
            types.FunctionType,
            types.BuiltinFunctionType,
        ),
    ):
        return value
    marker = id(value)
    if marker in seen:
        return value
    seen.add(marker)
    if isinstance(value, list):
        for index in range(len(value)):
            item = value[index]
            replacement = _materialize_captured_value(item, tracer, seen)
            if replacement is not item:
                value[index] = replacement
        return value
    if isinstance(value, collections.deque):
        items = list(value)
        replacements = [
            _materialize_captured_value(item, tracer, seen) for item in items
        ]
        if any(new is not old for new, old in zip(replacements, items)):
            value.clear()
            value.extend(replacements)
        return value
    if isinstance(value, dict):
        items = list(value.items())
        replacements = [
            (
                _materialize_captured_value(key, tracer, seen),
                _materialize_captured_value(item, tracer, seen),
            )
            for key, item in items
        ]
        if any(
            new_key is not old_key or new_item is not old_item
            for (new_key, new_item), (old_key, old_item) in zip(
                replacements, items
            )
        ):
            value.clear()
            value.update(replacements)
        return value
    if isinstance(value, set):
        items = list(value)
        replacements = [
            _materialize_captured_value(item, tracer, seen) for item in items
        ]
        if any(new is not old for new, old in zip(replacements, items)):
            value.clear()
            value.update(replacements)
        return value
    if isinstance(value, tuple):
        replacements = tuple(
            _materialize_captured_value(item, tracer, seen) for item in value
        )
        if any(new is not old for new, old in zip(replacements, value)):
            return replacements
        return value
    if isinstance(value, frozenset):
        replacements = frozenset(
            _materialize_captured_value(item, tracer, seen) for item in value
        )
        return replacements
    if isinstance(value, types.ModuleType):
        for name, attribute in list(vars(value).items()):
            if name == "__builtins__":
                continue
            if not isinstance(attribute, (Proxy, Node)) and not (
                isinstance(attribute, _MUTABLE_CONTAINER_TYPES)
                and _contains_proxy(attribute)
            ):
                continue
            replacement = _materialize_captured_value(
                attribute, tracer, seen
            )
            if replacement is not attribute:
                try:
                    setattr(value, name, replacement)
                except Exception:  # noqa: BLE001 - read-only attribute
                    pass
        return value
    attributes = getattr(value, "__dict__", None)
    if isinstance(attributes, dict):
        for name, attribute in list(attributes.items()):
            replacement = _materialize_captured_value(
                attribute, tracer, seen
            )
            if replacement is not attribute:
                try:
                    setattr(value, name, replacement)
                except Exception:  # noqa: BLE001 - read-only attribute
                    pass
    return value


def _is_module(value: Any) -> bool:
    return callable(getattr(value, "forward", None)) and callable(
        getattr(value, "named_children", None)
    )


def _is_instrumentable_function(target: Any) -> bool:
    if not isinstance(target, types.FunctionType):
        return False
    module_name = getattr(target, "__module__", "") or ""
    if module_name == "tensorplay" or module_name.startswith("tensorplay."):
        return False
    import sys

    if module_name in getattr(sys, "stdlib_module_names", ()):
        return False
    if inspect.isgeneratorfunction(target) or inspect.iscoroutinefunction(target):
        return False
    return True


def _callable_function(model: Any) -> Any:
    target = model.forward if _is_module(model) else model
    if inspect.ismethod(target):
        target = target.__func__
    return target


def _source_function(node: ast.FunctionDef | ast.AsyncFunctionDef, fn: Any) -> bool:
    code = getattr(fn, "__code__", None)
    name = getattr(code, "co_name", None) or getattr(fn, "__name__", None)
    return node.name == name


class _FrameRuntime:
    """Per-capture coordinator behind the instrumented Python frame."""

    def __init__(self, tracer: Any) -> None:
        self.tracer = tracer
        self.actions: list[_Action] = []
        self.extra_nodes: list[Node] = []
        self.extra_count = 0
        self._transformed: dict[int, Any] = {}
        self._originals: dict[int, Any] = {}
        self._state_containers: set[int] = set()
        self._local_containers: set[int] = set()
        self._local_container_refs: list[Any] = []
        self._opaque_samples: dict[str, Any] = {}
        self._used_opaque = False
        self._lock = threading.RLock()
        self._finalized = False
        # Bound helper name is injected as a closure free variable so user
        # globals are never modified by the frontend.
        self._closure_name = "__tp_frame_runtime__"

    def track_local(self, obj: Any) -> Any:
        if isinstance(obj, _MUTABLE_CONTAINER_TYPES) and not isinstance(obj, _IO_TYPES):
            self._local_containers.add(id(obj))
            self._local_container_refs.append(obj)
        return obj

    # -- call routing -------------------------------------------------------

    def call(self, target: Any, args: tuple[Any, ...], kwargs: dict[str, Any]) -> Any:
        if self._is_side_effect_call(target):
            if (
                target is operator.setitem
                and args
                and isinstance(args[0], Proxy)
                and args[0].tracer is self.tracer
            ):
                return operator.setitem(*args, **kwargs)
            return self._record_action(target, args, kwargs)

        transformed_target = None
        if self._should_instrument_target(target):
            if isinstance(target, types.MethodType):
                transformed = self._transform_callable(target.__func__)
                if transformed is not None:
                    transformed_target = types.MethodType(transformed, target.__self__)
            else:
                transformed_target = self._transform_callable(target)

        try:
            if transformed_target is not None:
                result = transformed_target(*args, **kwargs)
            else:
                result = target(*args, **kwargs)
            if (
                isinstance(result, _MUTABLE_CONTAINER_TYPES)
                and not isinstance(result, _IO_TYPES)
                and not isinstance(target, (Proxy, Node))
                and (
                    (isinstance(target, type) and target in _LOCAL_CONTAINER_CONSTRUCTORS)
                    or (
                        getattr(target, "__name__", None) == "copy"
                        and isinstance(getattr(target, "__self__", None), _MUTABLE_CONTAINER_TYPES)
                    )
                )
            ):
                return self.track_local(result)
            return result
        except GraphCaptureError:
            raise
        except Exception as error:  # noqa: BLE001 - converted below
            if not _contains_proxy((args, kwargs)):
                raise
            return self._fallback_to_example(target, args, kwargs, error)

    def setattr(self, obj: Any, name: str, value: Any) -> None:
        self._record_action(builtins.setattr, (obj, name, value), {})

    def delattr(self, obj: Any, name: str) -> None:
        self._record_action(builtins.delattr, (obj, name), {})

    def setitem(self, obj: Any, key: Any, value: Any) -> None:
        if isinstance(obj, Proxy) and obj.tracer is self.tracer:
            operator.setitem(obj, key, value)
            return
        self._record_action(operator.setitem, (obj, key, value), {})

    def delitem(self, obj: Any, key: Any) -> None:
        self._record_action(operator.delitem, (obj, key), {})

    def aug_attr(self, obj: Any, name: str, op_name: str, value: Any) -> None:
        self._record_action(
            _augmented_attr,
            (obj, name, getattr(operator, op_name), value),
            {},
        )

    def aug_item(self, obj: Any, key: Any, op_name: str, value: Any) -> None:
        self._record_action(
            _augmented_item,
            (obj, key, getattr(operator, op_name), value),
            {},
        )

    # -- classification -----------------------------------------------------

    @staticmethod
    def _is_side_effect_call(target: Any) -> bool:
        if isinstance(target, (Proxy, Node)):
            return False
        try:
            if target in _SIDE_EFFECT_FUNCTIONS:
                return True
        except TypeError:
            pass
        if target is operator.setitem or target is operator.delitem:
            return True
        name = getattr(target, "__name__", None)
        if not isinstance(name, str) or name not in _MUTATING_METHODS:
            return False
        owner = getattr(target, "__self__", None)
        if owner is not None and isinstance(owner, _MUTABLE_CONTAINER_TYPES):
            return True
        owner_class = getattr(target, "__objclass__", None)
        return isinstance(owner_class, type) and issubclass(
            owner_class, _MUTABLE_CONTAINER_TYPES
        )

    @staticmethod
    def _should_instrument_function(target: Any) -> bool:
        if not isinstance(target, types.FunctionType):
            return False
        if not _is_instrumentable_function(target):
            return False
        if target in _PURE_BUILTINS:
            return False
        return True

    @classmethod
    def _should_instrument_target(cls, target: Any) -> bool:
        if isinstance(target, types.MethodType):
            return cls._should_instrument_function(target.__func__)
        return cls._should_instrument_function(target)

    # -- action recording ---------------------------------------------------

    def _resolve_sample(self, value: Any) -> Any:
        """Resolve graph stand-ins while keeping effect receivers identical.

        A container with no stand-in in it is passed through as itself: a
        mutation of it recorded during capture has to land on the same object
        the replay will name.
        """

        if isinstance(value, (Proxy, Node)):
            return self.tracer.resolve_sample(value)
        if not _contains_proxy(value):
            return value
        if isinstance(value, tuple):
            resolved = [self._resolve_sample(item) for item in value]
            return (
                _UNRESOLVED if any(item is _UNRESOLVED for item in resolved)
                else tuple(resolved)
            )
        if isinstance(value, list):
            resolved = [self._resolve_sample(item) for item in value]
            return (
                _UNRESOLVED if any(item is _UNRESOLVED for item in resolved)
                else resolved
            )
        if isinstance(value, dict):
            resolved = {
                key: self._resolve_sample(item) for key, item in value.items()
            }
            return (
                _UNRESOLVED
                if any(item is _UNRESOLVED for item in resolved.values())
                else resolved
            )
        if isinstance(value, slice):
            start = self._resolve_sample(value.start)
            stop = self._resolve_sample(value.stop)
            step = self._resolve_sample(value.step)
            if (
                start is _UNRESOLVED
                or stop is _UNRESOLVED
                or step is _UNRESOLVED
            ):
                return _UNRESOLVED
            return slice(start, stop, step)
        return value

    def _record_action(
        self,
        target: Any,
        args: tuple[Any, ...],
        kwargs: dict[str, Any],
    ) -> Any:
        feedback = _is_feedback_mutation(target)
        receiver_index = _receiver_argument_index(target)
        if feedback:
            if receiver_index is not None and receiver_index < len(args):
                receiver = args[receiver_index]
                if isinstance(receiver, _MUTABLE_CONTAINER_TYPES):
                    self._state_containers.add(id(receiver))
            owner = getattr(target, "__self__", None)
            if isinstance(owner, _MUTABLE_CONTAINER_TYPES):
                self._state_containers.add(id(owner))
        encoded_args = tuple(
            _encode_spec(
                arg,
                preserve_identity=index == receiver_index,
                state_containers=self._state_containers,
            )
            for index, arg in enumerate(args)
        )
        spec_args = ("tuple", encoded_args)
        spec_kwargs = _encode_spec(
            kwargs,
            state_containers=self._state_containers,
        )
        sample_args = self._resolve_sample(args)
        sample_kwargs = self._resolve_sample(kwargs)
        if sample_args is _UNRESOLVED or sample_kwargs is _UNRESOLVED:
            raise RuntimeError(
                "side-effecting call needs concrete examples for every argument"
            )
        action_index = len(self.actions)
        action = _Action(target, spec_args, spec_kwargs, executed=True)
        self.actions.append(action)
        if self.tracer is not None and not _capture_disabled.get():
            refs: list[_NodeRef] = []
            _collect_node_refs(spec_args, refs)
            _collect_node_refs(spec_kwargs, refs)
            seen_nodes: list[Node] = []
            seen_ids: set[int] = set()
            for ref in refs:
                if id(ref.node) not in seen_ids:
                    seen_ids.add(id(ref.node))
                    seen_nodes.append(ref.node)
            marker = _EffectMarker(action_index, action)
            eff_node = self.tracer.graph.create_node(
                "call_function",
                marker,
                tuple(seen_nodes),
                {},
                name=f"effect_{action_index}",
            )
            _apply_preserved_node_meta(eff_node)
            eff_node.meta["side_effect"] = True
            eff_node.meta["is_impure"] = True
            eff_node.meta["tp_sample_is_tensor"] = True

        if feedback:
            # Mutations feed later reads in the frame, so they act on the
            # graph stand-ins the frame is using.  Their leftover stand-ins
            # are replaced with the example values once capture finishes.
            with tensorplay.no_grad():
                return target(*args, **kwargs)

        disabled = _capture_disabled.set(True)
        executing = _executing_sample.set(True)
        try:
            with tensorplay.no_grad():
                return target(*sample_args, **sample_kwargs)
        finally:
            _executing_sample.reset(executing)
            _capture_disabled.reset(disabled)

    def _fallback_to_example(
        self,
        target: Any,
        args: tuple[Any, ...],
        kwargs: dict[str, Any],
        error: Exception,
    ) -> Any:
        sample_args = self._resolve_sample(args)
        sample_kwargs = self._resolve_sample(kwargs)
        if sample_args is _UNRESOLVED or sample_kwargs is _UNRESOLVED:
            raise error
        disabled = _capture_disabled.set(True)
        executing = _executing_sample.set(True)
        try:
            with tensorplay.no_grad():
                sample_output = target(*sample_args, **sample_kwargs)
        except Exception:
            raise error
        finally:
            _executing_sample.reset(executing)
            _capture_disabled.reset(disabled)

        if sample_output is None:
            return None
        convert_tensor = False
        recorded_output = sample_output
        if not isinstance(sample_output, (tensorplay.Tensor, tuple, list, dict)):
            if hasattr(sample_output, "shape") and hasattr(sample_output, "dtype"):
                convert_tensor = True
                recorded_output = tensorplay.as_tensor(sample_output)
        return self._record_fallback_node(
            target,
            args,
            kwargs,
            recorded_output,
            convert_tensor=convert_tensor,
        )

    def _record_fallback_node(
        self,
        target: Any,
        args: tuple[Any, ...],
        kwargs: dict[str, Any],
        sample_output: Any,
        *,
        convert_tensor: bool = False,
    ) -> Any:
        tracer = self.tracer
        if _capture_disabled.get():
            raise RuntimeError("cannot record a fallback call while capture is off")
        pure_leaf = _is_traceable_tensor_leaf(target) and isinstance(
            sample_output, tensorplay.Tensor
        )
        if not pure_leaf and _fullgraph_mode.get():
            raise GraphCaptureError(
                f"graph break on opaque callable {target!r} under fullgraph=True"
            )
        if not pure_leaf:
            self._used_opaque = True
        graph_target = _OpaqueCall(
            target, convert_tensor=convert_tensor, is_pure_leaf=pure_leaf
        )
        graph_args = tracer.create_arg(args)
        graph_kwargs = tracer.create_arg(kwargs)
        node = tracer.graph.create_node(
            "call_function",
            graph_target,
            graph_args,
            graph_kwargs,
            name=getattr(target, "__name__", None) or type(target).__name__,
        )
        _apply_preserved_node_meta(node)
        if not pure_leaf:
            node.meta["side_effect"] = True
            node.meta["is_impure"] = True
        node.meta["tp_sample_is_tensor"] = isinstance(sample_output, tensorplay.Tensor)
        proxy = Proxy(node, tracer)
        tracer._node_samples[node.name] = sample_output
        self._opaque_samples[node.name] = sample_output
        node.meta["val"] = sample_output
        example_run = getattr(tracer, "example_run", None)
        if example_run is not None:
            from tensorplay.export._shape_rules import Data

            if isinstance(sample_output, tensorplay.Tensor):
                example_run._values[node.name] = example_run._wrap_fixed(
                    sample_output, copy=False
                )
            else:
                example_run._values[node.name] = Data(sample_output)
        return proxy

    # -- source instrumentation --------------------------------------------

    def _transform_callable(self, target: Any) -> Any:
        marker = id(target)
        with self._lock:
            cached = self._transformed.get(marker)
            if cached is not None and self._originals.get(marker) is target:
                return cached
            transformed = _transform_function(target, self)
            self._originals[marker] = target
            self._transformed[marker] = transformed
            return transformed

    @contextlib.contextmanager
    def active(self, model: Any) -> Any:
        """Run a capture with the target frame routed through this runtime."""

        patches: list[tuple[Any, str, Any]] = []
        try:
            if _is_module(model):
                for _name, module in model.named_modules():
                    bound = getattr(module, "forward", None)
                    if not inspect.ismethod(bound):
                        continue
                    original_func = bound.__func__
                    transformed = self._transform_callable(original_func)
                    if transformed is None:
                        continue
                    method = types.MethodType(transformed, module)
                    previous = module.__dict__.get("forward", _MISSING)
                    module.__dict__["forward"] = method
                    patches.append((module, "forward", previous))
                yield model
            elif isinstance(model, types.MethodType):
                transformed = self._transform_callable(model.__func__)
                if transformed is None:
                    raise TypeError("callable has no transformable Python frame")
                yield types.MethodType(transformed, model.__self__)
            else:
                transformed = self._transform_callable(model)
                if transformed is None:
                    raise TypeError("callable has no transformable Python frame")
                yield transformed
        finally:
            for module, name, previous in reversed(patches):
                if previous is _MISSING:
                    module.__dict__.pop(name, None)
                else:
                    module.__dict__[name] = previous

    # -- graph finalization and replay wrapping ----------------------------

    def _materialize_side_effects(self) -> None:
        if self.tracer is None:
            return
        roots: list[Any] = []
        for action in self.actions:
            _collect_object_refs(action.args_spec, roots)
            _collect_object_refs(action.kwargs_spec, roots)
            owner = getattr(action.target, "__self__", None)
            if isinstance(owner, _MUTABLE_CONTAINER_TYPES) and not isinstance(
                owner, _IO_TYPES
            ):
                roots.append(owner)
        seen: set[int] = set()
        for root in roots:
            _materialize_captured_value(root, self.tracer, seen)

    def can_cache_graph(self) -> bool:
        """Whether a stored capture reproduces this region without the runtime.

        A graph whose extra outputs exist only to feed runtime actions is not
        self-contained: loading it without the wrapper would change its
        result shape.  Constant-only actions and opaque calls leave the
        graph shape intact, so an explicitly requested capture cache can
        still store and reload it.
        """

        return not self._used_opaque and self.extra_count == 0

    def _prune_non_escaping_local_actions(self, graph: Any) -> None:
        if not self.actions or not self._local_containers:
            return
        local_ids = self._local_containers
        receivers = [_action_receiver(action) for action in self.actions]

        escaped_actions: set[int] = set()
        escaped_containers: set[int] = set()

        # Any local container returned directly as a constant in the graph
        # output is observable by the caller and counts as escaped.
        output_node = graph.output_node
        if output_node is not None:
            _collect_container_ids(output_node.args, local_ids, escaped_containers)

        # Seed with every action whose receiver is external (not a local
        # container created inside the traced frame).
        for idx, receiver in enumerate(receivers):
            if receiver is _MISSING or id(receiver) not in local_ids:
                escaped_actions.add(idx)

        # Fixed-point propagation: any local container referenced by an
        # escaped action escapes as well, pulling in mutations on it.
        worklist = list(escaped_actions)
        while worklist:
            idx = worklist.pop()
            action = self.actions[idx]
            newly_found: set[int] = set()
            _collect_container_ids(action.args_spec, local_ids, newly_found)
            _collect_container_ids(action.kwargs_spec, local_ids, newly_found)
            newly_found -= escaped_containers
            if newly_found:
                escaped_containers.update(newly_found)
                for other_idx, receiver in enumerate(receivers):
                    if (
                        other_idx not in escaped_actions
                        and receiver is not _MISSING
                        and id(receiver) in newly_found
                    ):
                        escaped_actions.add(other_idx)
                        worklist.append(other_idx)

        if len(escaped_actions) == len(self.actions):
            return

        keep_indices = sorted(escaped_actions)
        old_to_new = {old: new for new, old in enumerate(keep_indices)}
        self.actions = [self.actions[i] for i in keep_indices]
        for node in list(graph.nodes):
            if node.op == "call_function" and isinstance(node.target, _EffectMarker):
                new_idx = old_to_new.get(node.target.action_index)
                if new_idx is None:
                    graph.erase_node(node)
                else:
                    node.target.action_index = new_idx

    def finalize_graph(self, graph_module: Any) -> None:
        if self._finalized:
            return
        graph = graph_module.graph
        self._prune_non_escaping_local_actions(graph)
        self._local_container_refs.clear()
        self._local_containers.clear()
        self._materialize_side_effects()

        # Stamp sample tensor-ness before tracer._node_samples is cleared so
        # region_splitter knows exact Tensor vs non-Tensor break boundaries.
        node_samples = getattr(self.tracer, "_node_samples", None)
        if node_samples:
            for node in graph.nodes:
                if "tp_sample_is_tensor" not in node.meta and node.name in node_samples:
                    sample_val = node_samples[node.name]
                    node.meta["tp_sample_is_tensor"] = isinstance(
                        sample_val, tensorplay.Tensor
                    )

        from .region_splitter import has_graph_breaks

        if has_graph_breaks(graph_module):
            # Keep _EffectMarker nodes in their exact chronological positions
            # so region_splitter interleaves them faithfully between subgraphs
            # and breaks.  Save captured node samples so opaque calls are not
            # re-executed during compilation or on the first runtime call.
            self.extra_count = 0
            self.extra_nodes = []
            self._finalized = True
            graph_module.meta["frontend"] = "frame"
            graph_module.meta["has_graph_breaks"] = True
            graph_module.meta["frame_actions"] = list(self.actions)
            if node_samples or self._opaque_samples:
                merged_samples = dict(node_samples or {})
                merged_samples.update(self._opaque_samples)
                graph_module.meta["_capture_node_samples"] = merged_samples
                self._opaque_samples.clear()
            if self.actions:
                graph_module.meta["frame_action_count"] = len(self.actions)
            self.tracer = None
            return

        # Pure single-graph path: strip chronological _EffectMarker nodes and
        # use the trailing-action fast path so the backend fuses the full graph.
        for node in list(graph.nodes):
            if node.op == "call_function" and isinstance(node.target, _EffectMarker):
                graph.erase_node(node)

        node_by_name = {node.name: node for node in graph.nodes}
        ordered: dict[str, _NodeRef] = {}
        for action in self.actions:
            refs: list[_NodeRef] = []
            _collect_node_refs(action.args_spec, refs)
            _collect_node_refs(action.kwargs_spec, refs)
            for ref in refs:
                node = ref.node
                if node.name not in node_by_name:
                    raise RuntimeError(
                        f"frame action references a node {node.name!r} that is "
                        "not part of the captured graph"
                    )
                ordered.setdefault(node.name, ref)
        name_to_index = {name: index for index, name in enumerate(ordered)}
        all_refs: list[_NodeRef] = []
        for action in self.actions:
            _collect_node_refs(action.args_spec, all_refs)
            _collect_node_refs(action.kwargs_spec, all_refs)
        for ref in all_refs:
            ref.output_index = name_to_index.get(ref.node.name)
        if ordered:
            output_node = graph.output_node
            if len(output_node.args) != 1:
                raise RuntimeError("captured graph output shape changed unexpectedly")
            original_output = output_node.args[0]
            extra_nodes = [node_by_name[name] for name in ordered]
            output_node.args = ((original_output, *extra_nodes),)
        self.extra_count = len(ordered)
        self.extra_nodes = [node_by_name[name] for name in ordered]
        self._finalized = True
        graph_module.meta["frontend"] = "frame"
        if self.extra_count:
            graph_module.meta["frame_extra_output_count"] = self.extra_count
        if self.actions:
            graph_module.meta["frame_action_count"] = len(self.actions)
        self.tracer = None

    def wrap_compiled(self, compiled: Callable[..., Any]) -> Callable[..., Any]:
        if getattr(compiled, "_tensorplay_segmented", False):
            return compiled
        if not self.actions and self.extra_count == 0:
            return compiled
        return _FrameCompiled(compiled, list(self.actions), self.extra_count)


class _FrameCompiled:
    """Execute a compiled graph and replay its Python side-effect actions."""

    def __init__(
        self,
        compiled: Callable[..., Any],
        actions: list[_Action],
        extra_count: int,
    ) -> None:
        self._compiled = compiled
        self._actions = actions
        self._extra_count = extra_count
        self._first_call = True

    def __call__(self, *args: Any, **kwargs: Any) -> Any:
        combined = self._compiled(*args, **kwargs)
        if self._extra_count:
            user_output = combined[0]
            extras = tuple(combined[1 : 1 + self._extra_count])
        else:
            user_output = combined
            extras = ()
        first = self._first_call
        if first:
            self._first_call = False
        for action in self._actions:
            if first and action.executed:
                continue
            action_args = _resolve_spec(action.args_spec, extras)
            action_kwargs = _resolve_spec(action.kwargs_spec, extras)
            action.target(*action_args, **action_kwargs)
        return user_output

    def __getattr__(self, name: str) -> Any:
        if name in ("_steady_state_entry", "_fast_call"):
            # A native trampoline would call the compiled graph directly and
            # skip the runtime actions this wrapper exists to replay.
            raise AttributeError(name)
        return getattr(self._compiled, name)


def _cell_map(fn: types.FunctionType, runtime: _FrameRuntime, code: types.CodeType, closure: tuple[Any, ...]) -> tuple[Any, ...]:
    original_freevars = fn.__code__.co_freevars
    original_closure = fn.__closure__ or ()
    by_name: dict[str, Any] = {}
    for name, cell in zip(original_freevars, original_closure):
        by_name[name] = cell
    result: list[Any] = []
    for name in code.co_freevars:
        if name == runtime._closure_name:
            result.append(types.CellType(runtime))
        elif name in by_name:
            result.append(by_name[name])
        else:
            result.append(types.CellType(None))
    return tuple(result)


def _runtime_call_ast(node: ast.Call) -> ast.AST:
    runtime = ast.Name(id="__tp_frame_runtime__", ctx=ast.Load())
    method = ast.Attribute(value=runtime, attr="call", ctx=ast.Load())
    args_elts = list(node.args)
    keywords = node.keywords
    dict_keys: list[ast.expr | None] = []
    dict_values: list[ast.expr] = []
    for keyword in keywords:
        if keyword.arg is None:
            dict_keys.append(None)
            dict_values.append(keyword.value)
        else:
            dict_keys.append(ast.Constant(keyword.arg))
            dict_values.append(keyword.value)
    tuple_node = ast.Tuple(elts=args_elts, ctx=ast.Load())
    dict_node = ast.Dict(keys=dict_keys, values=dict_values)
    return ast.Call(
        func=method,
        args=[node.func, tuple_node, dict_node],
        keywords=[],
    )


def _runtime_stmt_call(runtime_attr: str, args: list[ast.expr]) -> ast.Expr:
    runtime = ast.Name(id="__tp_frame_runtime__", ctx=ast.Load())
    method = ast.Attribute(value=runtime, attr=runtime_attr, ctx=ast.Load())
    return ast.Expr(
        value=ast.Call(func=method, args=args, keywords=[]),
    )


_AUGMENTED_OP_NAMES = {
    ast.Add: "iadd",
    ast.Sub: "isub",
    ast.Mult: "imul",
    ast.MatMult: "imatmul",
    ast.Div: "itruediv",
    ast.FloorDiv: "ifloordiv",
    ast.Mod: "imod",
    ast.Pow: "ipow",
    ast.LShift: "ilshift",
    ast.RShift: "irshift",
    ast.BitOr: "ior",
    ast.BitXor: "ixor",
    ast.BitAnd: "iand",
}


def _runtime_track_local_ast(node: ast.expr) -> ast.Call:
    runtime = ast.Name(id="__tp_frame_runtime__", ctx=ast.Load())
    method = ast.Attribute(value=runtime, attr="track_local", ctx=ast.Load())
    return ast.Call(func=method, args=[node], keywords=[])


class _FrameTransformer(ast.NodeTransformer):
    def visit_List(self, node: ast.List) -> ast.AST:
        node = self.generic_visit(node)
        if isinstance(node.ctx, ast.Load):
            return _runtime_track_local_ast(node)
        return node

    def visit_Dict(self, node: ast.Dict) -> ast.AST:
        node = self.generic_visit(node)
        return _runtime_track_local_ast(node)

    def visit_Set(self, node: ast.Set) -> ast.AST:
        node = self.generic_visit(node)
        return _runtime_track_local_ast(node)

    def visit_ListComp(self, node: ast.ListComp) -> ast.AST:
        node = self.generic_visit(node)
        return _runtime_track_local_ast(node)

    def visit_DictComp(self, node: ast.DictComp) -> ast.AST:
        node = self.generic_visit(node)
        return _runtime_track_local_ast(node)

    def visit_SetComp(self, node: ast.SetComp) -> ast.AST:
        node = self.generic_visit(node)
        return _runtime_track_local_ast(node)

    def visit_Call(self, node: ast.Call) -> ast.AST:
        node = self.generic_visit(node)
        return _runtime_call_ast(node)

    def _assignment(self, target: ast.AST, value: ast.expr) -> ast.AST | None:
        if isinstance(target, ast.Attribute):
            return _runtime_stmt_call(
                "setattr",
                [target.value, ast.Constant(target.attr), value],
            )
        if isinstance(target, ast.Subscript):
            if isinstance(target.slice, ast.Slice):
                return None
            return _runtime_stmt_call(
                "setitem",
                [target.value, target.slice, value],
            )
        return None

    def visit_Assign(self, node: ast.Assign) -> ast.AST:
        node = self.generic_visit(node)
        if len(node.targets) != 1:
            return node
        replacement = self._assignment(node.targets[0], node.value)
        return node if replacement is None else replacement

    def visit_AnnAssign(self, node: ast.AnnAssign) -> ast.AST:
        node = self.generic_visit(node)
        if node.value is None:
            return node
        replacement = self._assignment(node.target, node.value)
        return node if replacement is None else replacement

    def visit_AugAssign(self, node: ast.AugAssign) -> ast.AST:
        node = self.generic_visit(node)
        op_name = _AUGMENTED_OP_NAMES.get(type(node.op))
        if op_name is None:
            return node
        target = node.target
        if isinstance(target, ast.Attribute):
            return _runtime_stmt_call(
                "aug_attr",
                [
                    target.value,
                    ast.Constant(target.attr),
                    ast.Constant(op_name),
                    node.value,
                ],
            )
        if isinstance(target, ast.Subscript) and not isinstance(
            target.slice, ast.Slice
        ):
            return _runtime_stmt_call(
                "aug_item",
                [
                    target.value,
                    target.slice,
                    ast.Constant(op_name),
                    node.value,
                ],
            )
        return node

    def visit_Delete(self, node: ast.Delete) -> ast.AST:
        node = self.generic_visit(node)
        if len(node.targets) != 1:
            return node
        target = node.targets[0]
        if isinstance(target, ast.Attribute):
            return _runtime_stmt_call(
                "delattr",
                [target.value, ast.Constant(target.attr)],
            )
        if isinstance(target, ast.Subscript):
            if isinstance(target.slice, ast.Slice):
                return node
            return _runtime_stmt_call(
                "delitem",
                [target.value, target.slice],
            )
        return node


def _strip_function_metadata(function: ast.FunctionDef) -> ast.FunctionDef:
    function.decorator_list = []
    function.returns = None
    function.type_comment = None
    for arg in (
        *function.args.posonlyargs,
        *function.args.args,
        *function.args.kwonlyargs,
    ):
        arg.annotation = None
    if function.args.vararg is not None:
        function.args.vararg.annotation = None
    if function.args.kwarg is not None:
        function.args.kwarg.annotation = None
    function.args.defaults = [ast.Constant(None) for _ in function.args.defaults]
    function.args.kw_defaults = [
        ast.Constant(None) if default is not None else None
        for default in function.args.kw_defaults
    ]
    return function


def _lambda_arguments(node: ast.Lambda) -> list[str]:
    arguments = node.args
    names = [
        item.arg
        for item in (
            *arguments.posonlyargs,
            *arguments.args,
            *arguments.kwonlyargs,
        )
    ]
    if arguments.vararg is not None:
        names.append(arguments.vararg.arg)
    if arguments.kwarg is not None:
        names.append(arguments.kwarg.arg)
    return names


def _lambda_function(node: ast.Lambda, name: str) -> ast.FunctionDef:
    function = ast.FunctionDef(
        name=name,
        args=node.args,
        body=[ast.Return(value=node.body)],
        decorator_list=[],
        returns=None,
        type_comment=None,
    )
    return ast.copy_location(function, node)


def _lambda_matches_code(node: ast.Lambda, code: types.CodeType) -> bool:
    arguments = node.args
    positional = [item.arg for item in (*arguments.posonlyargs, *arguments.args)]
    expected_positional = list(code.co_varnames[: code.co_argcount])
    if positional != expected_positional:
        return False
    keyword_only = [item.arg for item in arguments.kwonlyargs]
    expected_keyword_only = list(
        code.co_varnames[
            code.co_argcount : code.co_argcount + code.co_kwonlyargcount
        ]
    )
    if keyword_only != expected_keyword_only:
        return False
    if bool(arguments.vararg) != bool(code.co_flags & inspect.CO_VARARGS):
        return False
    if bool(arguments.kwarg) != bool(code.co_flags & inspect.CO_VARKEYWORDS):
        return False
    return True


def _function_ast(
    fn: types.FunctionType,
) -> ast.FunctionDef | ast.AsyncFunctionDef | None:
    """Parse the source block belonging to ``fn``'s own code object.

    The lookup goes through the code object rather than the function object
    so a wrapper carrying a ``__wrapped__`` attribute is read as the wrapper
    it is, not unwrapped to a differently shaped callable.
    """

    if not isinstance(fn, types.FunctionType):
        return None
    if not _is_instrumentable_function(fn):
        return None
    try:
        lines, start = inspect.findsource(fn.__code__)
    except (OSError, TypeError, ValueError):
        return None
    code = fn.__code__
    if code.co_name == "<lambda>":
        # A lambda can sit inside a call or a multi-line expression, where a
        # block slice starting at its first line would not parse on its own.
        # Parse the enclosing module so the expression is found in context.
        candidates = []
        try:
            whole_module = ast.parse("".join(lines))
        except (IndentationError, SyntaxError, ValueError):
            whole_module = None
        if whole_module is not None:
            candidates = [
                node
                for node in ast.walk(whole_module)
                if isinstance(node, ast.Lambda)
                and node.lineno == code.co_firstlineno
                and _lambda_matches_code(node, code)
            ]
        if not candidates:
            try:
                block = inspect.getblock(lines[start:])
                module = ast.parse(textwrap.dedent("".join(block)))
            except (IndentationError, SyntaxError, ValueError):
                return None
            candidates = [
                node
                for node in ast.walk(module)
                if isinstance(node, ast.Lambda)
                and node.lineno + start == code.co_firstlineno
                and _lambda_matches_code(node, code)
            ]
        if len(candidates) != 1:
            return None
        return _lambda_function(candidates[0], "__tp_lambda__")
    try:
        block = inspect.getblock(lines[start:])
        module = ast.parse(textwrap.dedent("".join(block)))
    except (IndentationError, SyntaxError, ValueError):
        return None
    for node in ast.walk(module):
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)) and _source_function(node, fn):
            return node
    return None


def _transform_function(fn: types.FunctionType, runtime: _FrameRuntime) -> Any:
    if not _is_instrumentable_function(fn):
        return None
    code = fn.__code__
    function_node = _function_ast(fn)
    if isinstance(function_node, ast.AsyncFunctionDef):
        return None
    if function_node is None:
        return None

    function_node = _strip_function_metadata(function_node)
    function_node.body = [
        _FrameTransformer().visit(statement)
        for statement in function_node.body
    ]

    # Define the transformed function inside a factory whose parameters are
    # the original closure cells and the runtime helper.  The compiler turns
    # those parameters into cells the inner function closes over; original
    # closure cells are then restored so mutations through nonlocal stay
    # shared with the caller.
    outer_name = "__tp_frame_factory__"
    outer_args = [runtime._closure_name, *code.co_freevars]
    outer = ast.FunctionDef(
        name=outer_name,
        args=ast.arguments(
            posonlyargs=[],
            args=[ast.arg(arg=name) for name in outer_args],
            kwonlyargs=[],
            kw_defaults=[],
            defaults=[],
        ),
        body=[function_node, ast.Return(value=ast.Name(id=function_node.name, ctx=ast.Load()))],
        decorator_list=[],
        returns=None,
        type_comment=None,
    )
    outer_module = ast.Module(body=[outer], type_ignores=[])
    ast.fix_missing_locations(outer_module)
    namespace: dict[str, Any] = {
        "getattr": getattr,
        "setattr": setattr,
        "delattr": delattr,
        "len": len,
        "isinstance": isinstance,
        "super": super,
        "property": property,
        "staticmethod": staticmethod,
        "classmethod": classmethod,
    }
    try:
        module_code = compile(outer_module, code.co_filename, "exec")
        exec(module_code, namespace)
        factory = namespace[outer_name]
        values = []
        for name in code.co_freevars:
            cell = None
            if fn.__closure__:
                for freevar, candidate in zip(code.co_freevars, fn.__closure__):
                    if freevar == name:
                        cell = candidate
                        break
            try:
                values.append(cell.cell_contents if cell is not None else None)
            except ValueError:
                values.append(None)
        inner = factory(runtime, *values)
    except Exception:
        return None
    try:
        closure = _cell_map(fn, runtime, inner.__code__, fn.__closure__ or ())
        rebuilt = types.FunctionType(
            inner.__code__,
            fn.__globals__,
            fn.__name__,
            fn.__defaults__,
            closure,
        )
    except Exception:
        return None
    rebuilt.__kwdefaults__ = fn.__kwdefaults__
    rebuilt.__annotations__ = dict(getattr(fn, "__annotations__", {}))
    rebuilt.__doc__ = fn.__doc__
    rebuilt.__module__ = fn.__module__
    rebuilt.__qualname__ = fn.__qualname__
    rebuilt.__dict__.update(fn.__dict__)
    return rebuilt


def _callable_ast(model: Any) -> ast.FunctionDef | ast.AsyncFunctionDef | None:
    fn = _callable_function(model)
    if not isinstance(fn, types.FunctionType):
        return None
    return _function_ast(fn)


def _static_side_effects_callable(
    model: Any,
    *,
    instance: Any = None,
    seen: set[int] | None = None,
) -> bool:
    fn = _callable_function(model)
    if getattr(fn, "_tensorplay_lifted", False):
        wrapped = getattr(fn, "__wrapped__", None)
        if isinstance(wrapped, types.FunctionType):
            fn = wrapped
    if not isinstance(fn, types.FunctionType):
        return False
    if seen is None:
        seen = set()
    marker = id(fn)
    if marker in seen:
        return False
    seen.add(marker)
    node = _function_ast(fn)
    if node is None or not isinstance(node, ast.FunctionDef):
        return False
    if has_side_effecting_opcode(fn.__code__):
        return True
    globals_ = getattr(fn, "__globals__", {}) or {}
    local_names = {
        item.arg
        for item in (
            *node.args.posonlyargs,
            *node.args.args,
            *node.args.kwonlyargs,
        )
    }
    if node.args.vararg is not None:
        local_names.add(node.args.vararg.arg)
    if node.args.kwarg is not None:
        local_names.add(node.args.kwarg.arg)

    def resolve_object(expr: ast.expr) -> Any:
        if isinstance(expr, ast.Name):
            if expr.id == "self" and instance is not None:
                return instance
            if expr.id in local_names:
                return None
            return globals_.get(expr.id)
        if isinstance(expr, ast.Attribute):
            base = resolve_object(expr.value)
            if base is None:
                return None
            value = inspect.getattr_static(base, expr.attr, None)
            return value
        return None

    def underlying_function(value: Any) -> types.FunctionType | None:
        if isinstance(value, (staticmethod, classmethod)):
            value = value.__func__
        return value if isinstance(value, types.FunctionType) else None

    for statement in ast.walk(node):
        if isinstance(statement, (ast.Assign, ast.AnnAssign, ast.AugAssign)):
            targets = (
                statement.targets
                if isinstance(statement, (ast.Assign, ast.AugAssign))
                else [statement.target]
            )
            for target in targets:
                if isinstance(target, (ast.Attribute, ast.Subscript)):
                    return True
        if isinstance(statement, ast.Delete):
            for target in statement.targets:
                if isinstance(target, (ast.Attribute, ast.Subscript)):
                    return True
        if isinstance(statement, ast.Call):
            func = statement.func
            if isinstance(func, ast.Attribute):
                if func.attr in _MUTATING_METHODS:
                    return True
                owner = resolve_object(func.value)
                if owner is not None:
                    method = inspect.getattr_static(owner, func.attr, None)
                    if method is None:
                        method = getattr(owner, func.attr, None)
                    target = underlying_function(method)
                    if target is not None:
                        module_name = getattr(target, "__module__", "") or ""
                        if module_name and not module_name.startswith("tensorplay"):
                            method_instance = (
                                owner
                                if not isinstance(owner, (type, types.ModuleType))
                                and not _is_module(owner)
                                else None
                            )
                            if _static_side_effects_callable(
                                target,
                                instance=method_instance,
                                seen=seen,
                            ):
                                return True
            if isinstance(func, ast.Name):
                if func.id in _SIDE_EFFECT_NAMES:
                    return True
                if func.id not in local_names and func.id not in _PURE_BUILTIN_NAMES:
                    value = globals_.get(func.id)
                    if isinstance(value, types.FunctionType):
                        module_name = getattr(value, "__module__", "") or ""
                        if module_name and not module_name.startswith("tensorplay"):
                            return True
    return False


_PURE_BUILTIN_NAMES = frozenset(getattr(item, "__name__", "") for item in _PURE_BUILTINS)
_SIDE_EFFECT_NAMES = _MUTATING_METHODS | frozenset(
    getattr(item, "__name__", "") for item in _SIDE_EFFECT_FUNCTIONS
)


def _static_side_effects(model: Any) -> bool:
    """Whether a frame carries Python effects that must be replayed."""

    if _is_module(model):
        return any(
            _static_side_effects_callable(module, instance=module)
            for _name, module in model.named_modules()
        )
    return _static_side_effects_callable(model)


def make_runtime(tracer: Any) -> _FrameRuntime:
    return _FrameRuntime(tracer)


def should_use_frame_frontend(model: Any) -> bool:
    """Whether the frame frontend can and should capture ``model``."""

    if _callable_ast(model) is None:
        return False
    return _static_side_effects(model)


def can_use_frame_frontend(model: Any) -> bool:
    if _is_module(model):
        for _name, module in model.named_modules():
            bound = getattr(module, "forward", None)
            fn = bound.__func__ if inspect.ismethod(bound) else bound
            if isinstance(fn, types.FunctionType) and _callable_ast(module) is not None:
                return True
        return False
    return _callable_ast(model) is not None


def has_side_effecting_opcode(code: types.CodeType) -> bool:
    """Bytecode-level check for Python effects, keyed by opname.

    Used only to decide whether a callable benefits from the frame frontend;
    the capture semantics themselves come from the source transformation and
    never branch on numeric opcode values.
    """

    import dis

    load_names = {"LOAD_METHOD", "LOAD_ATTR", "LOAD_GLOBAL", "LOAD_NAME"}
    for instruction in dis.get_instructions(code):
        if (
            instruction.opname in load_names
            and instruction.argval in _SIDE_EFFECT_NAMES
        ):
            return True
    return False


__all__ = [
    "can_use_frame_frontend",
    "has_side_effecting_opcode",
    "make_runtime",
    "should_use_frame_frontend",
]
