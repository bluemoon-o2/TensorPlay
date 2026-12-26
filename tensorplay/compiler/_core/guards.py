"""Guard expressions for compiled specializations (L6).

set of guard conditions over its inputs, and a failed cache lookup can be
explained condition-by-condition ("why did this recompile happen?").

TensorPlay keeps its specialization cache keyed on structured metadata
signatures (type, shape, dtype, device, requires_grad, and stride).  This module derives *expression objects*
from those signatures so that

* each condition is introspectable (``guard.expr`` renders like
  ``x.dtype == 'tensorplay.float32'`` or ``x.shape[0] == 4``),
* evaluation is a memoized compiled comparison rather than ad-hoc tuple
  building on every miss, and
* a miss can be explained against every stored chain, yielding the exact
  failing expressions.

The cache key itself is unchanged; guards are a projection of it.
"""

from __future__ import annotations

import inspect
from dataclasses import dataclass
from typing import Any, Callable, Dict, List, Sequence, Tuple

try:
    from tensorplay._C._graph import (
        CompiledFrameDispatcher as _CFrameDispatcher,
        GuardEvaluator as _CGuardEvaluator,
    )
except Exception:
    _CFrameDispatcher = None
    _CGuardEvaluator = None


@dataclass(frozen=True)
class Guard:
    """One specialization condition over one input (sub)value.

    ``path`` is a user-facing location ("x", "x[0]", "kw:training"),
    ``expr`` renders the condition, and ``expected``/``actual`` hold the
    signature components compared for this condition.
    """

    path: str
    expr: str
    expected: Any
    actual: Any = None


def _render(value: Any) -> str:
    if isinstance(value, tuple):
        return "(" + ", ".join(_render(item) for item in value) + (
            "," if len(value) == 1 else ""
        ) + ")"
    return repr(value)


def _diff_guards(expected: Any, actual: Any, path: str, out: List[Guard]) -> None:
    """Collect the leaf-level conditions where two signatures disagree."""

    if type(expected) is not type(actual):
        out.append(Guard(path, f"type({path}) == {type(expected).__name__}",
                         expected, actual))
        return
    if isinstance(expected, tuple) and isinstance(actual, tuple):
        if len(expected) != len(actual) or (
            expected and isinstance(expected[0], str) and expected[0] == "dynamic"
        ):
            out.append(Guard(path, f"{path} == {_render(expected)}",
                             expected, actual))
            return
        for index, (exp_item, act_item) in enumerate(zip(expected, actual)):
            _diff_guards(exp_item, act_item, f"{path}[{index}]", out)
        return
    if expected != actual:
        out.append(Guard(path, f"{path} == {_render(expected)}", expected, actual))


def _summarize_guards(expected: Any, path: str, out: List[Guard], depth: int) -> None:
    """Render the leading conditions of a signature as Guard expressions."""

    if depth <= 0 or not isinstance(expected, tuple):
        out.append(Guard(path, f"{path} == {_render(expected)}", expected))
        return
    if expected and isinstance(expected[0], str):
        # Tagged component ("tensor", type, shape, dtype, ...): name the
        # Name the individual tensor signature fields explicitly.
        tag = expected[0]
        rest = expected[1:]
        names = {
            "tensor": ("pytype", "shape", "dtype", "device", "requires_grad", "stride"),
        }.get(tag)
        for index, item in enumerate(rest):
            name = names[index] if names and index < len(names) else f"field{index}"
            sub_path = f"{path}.{name}"
            if isinstance(item, tuple):
                _summarize_guards(item, sub_path, out, depth - 1)
            else:
                out.append(Guard(sub_path, f"{sub_path} == {_render(item)}", item))
        return
    for index, item in enumerate(expected):
        _summarize_guards(item, f"{path}[{index}]", out, depth - 1)


class GuardChain:
    """The guard set of one cached specialization.

    ``key`` is the specialization's structured signature (identical to the
    cache key component it was built from), ``evaluate`` is a memoized
    compiled comparison against live arguments, and ``explain`` returns the
    failing conditions as :class:`Guard` expressions.
    """

    def __init__(
        self,
        key: Any,
        *,
        param_names: Sequence[str],
        dynamic: bool,
        target: Any = None,
        gate_evaluator: Callable[..., Tuple] | None = None,
        module_evaluator: Callable[..., Tuple] | None = None,
    ) -> None:
        self.key = key
        self.param_names = tuple(param_names)
        self.gate_evaluator = gate_evaluator
        self.module_evaluator = module_evaluator
        self.dynamic = dynamic
        self._target = target
        components: Tuple[Any, ...] = key if isinstance(key, tuple) else (key,)
        self._signature = components[0] if components else key
        self._guard_component = (
            components[1] if len(components) > 1 and isinstance(key, tuple) else ()
        )
        self._data_component = (
            components[2] if len(components) > 2 and isinstance(key, tuple) else ()
        )
        self._state_component = (
            components[3] if len(components) > 3 and isinstance(key, tuple) else ()
        )
        self._module_component = (
            components[4]
            if len(components) > 4 and module_evaluator is not None
            else ()
        )
        self._evaluate: Callable[..., bool] | None = None
        self._c_guard: Any = None
        self.hits = 0

    def _attach_fast_guard(self, args: Tuple[Any, ...], kwargs: Dict[str, Any]) -> None:
        """Compile a C++ GuardEvaluator when all inputs are plain positional tensors."""

        if (
            _CGuardEvaluator is None
            or kwargs
            or self._guard_component
            or self._data_component
            or self._module_component
        ):
            return
        grad_mode = -1
        if self._state_component:
            if (
                isinstance(self._state_component, tuple)
                and len(self._state_component) == 1
                and isinstance(self._state_component[0], bool)
            ):
                grad_mode = 1 if self._state_component[0] else 0
            elif (
                isinstance(self._state_component, tuple)
                and len(self._state_component) >= 2
                and isinstance(self._state_component[0], bool)
                and self._state_component[1] is False
            ):
                grad_mode = 1 if self._state_component[0] else 0
            else:
                return
        ev = _CGuardEvaluator(len(args), grad_mode)
        for idx, val in enumerate(args):
            if not ev.add_tensor_guard(
                idx,
                val,
                dynamic=self.dynamic,
                check_strides=not self.dynamic,
                check_requires_grad=True,
            ):
                return
        self._c_guard = ev

    # -- introspection -------------------------------------------------------

    @property
    def guards(self) -> List[Guard]:
        """Leading guard expressions of this specialization (for display)."""

        rendered: List[Guard] = []
        _summarize_guards(self._signature, "inputs", rendered, depth=3)
        if self._guard_component:
            rendered.append(Guard(
                "shape-guards",
                f"shape-guards == {_render(self._guard_component)}",
                self._guard_component,
            ))
        if self._data_component:
            rendered.append(Guard(
                "gate-guards",
                "control-flow gate outcomes match the traced branch",
                self._data_component,
            ))
        if self._state_component:
            rendered.append(Guard(
                "grad-state",
                "ambient autograd state matches the captured state",
                self._state_component,
            ))
        if self._module_component:
            rendered.append(Guard(
                "module-state",
                "module identities, training modes and child bindings match the captured state",
                self._module_component,
            ))
        return rendered

    @property
    def source(self) -> str:
        """Human-readable source for the structured guard check."""

        return "def guard(" + ", ".join(self.param_names) + "):\n" + "\n".join(
            f"    # {guard.expr}" for guard in self.guards
        ) + "\n    return _signature_matches(args, kwargs)  # structured check"

    # -- evaluation ----------------------------------------------------------

    def _live_signature(self, args: Tuple[Any, ...], kwargs: Dict[str, Any]) -> Any:
        from .api import _grad_state_component, _input_signature

        return (
            _input_signature(args, kwargs, dynamic=self.dynamic),
            self._live_guard_component(args, kwargs),
            self._live_data_component(args, kwargs),
            self._state_component and _grad_state_component(),
            self._module_component and self._live_module_component(),
        )

    def _bind_arguments(
        self, args: Tuple[Any, ...], kwargs: Dict[str, Any]
    ) -> dict[str, Any] | None:
        if not self.param_names or self._target is None:
            return None
        try:
            bound = inspect.signature(self._target).bind_partial(*args, **kwargs)
            bound.apply_defaults()
        except (TypeError, ValueError):
            return None
        return bound.arguments

    def _live_guard_component(self, args: Tuple[Any, ...], kwargs: Dict[str, Any]) -> Tuple:
        from .api import _value_signature

        arguments = self._bind_arguments(args, kwargs)
        if arguments is None:
            return ("shape-guards", "unbound") if self.param_names else ()
        return (
            "shape-guards",
            tuple(
                _value_signature(arguments.get(name), dynamic=False)
                for name in self.param_names
            ),
        )

    def _live_data_component(self, args: Tuple[Any, ...], kwargs: Dict[str, Any]) -> Tuple:
        if self.gate_evaluator is None:
            return ()
        return self.gate_evaluator(args, kwargs)

    def _live_module_component(self) -> Tuple:
        if self.module_evaluator is None:
            return ()
        return self.module_evaluator()

    def evaluate(self, args: Tuple[Any, ...], kwargs: Dict[str, Any]) -> bool:
        c_guard = self._c_guard
        if c_guard is not None and not kwargs:
            if c_guard.check_tuple(args):
                self.hits += 1
                return True
            return False
        if self._evaluate is None:
            # Compile once: bind this chain into a closure so the hot path is
            # a single structured-signature comparison.
            chain = self

            def _compiled(args_: Tuple[Any, ...], kwargs_: Dict[str, Any],
                          _chain: GuardChain = chain) -> bool:
                return _chain._live_signature(args_, kwargs_) == (
                    _chain._signature,
                    _chain._guard_component,
                    _chain._data_component,
                    _chain._state_component,
                    _chain._module_component,
                )

            self._evaluate = _compiled
        result = self._evaluate(args, kwargs)
        if result:
            self.hits += 1
        return result

    def fails_only_on_tensor_sizes(
        self, args: Tuple[Any, ...], kwargs: Dict[str, Any]
    ) -> bool:
        """Whether this chain misses only because a tensor size moved.

        Data-dependent branch outcomes, ambient autograd state, module state
        and metadata other than sizes must all still agree; otherwise the
        miss is about something a symbolic recapture cannot serve.
        """

        from .api import _differs_only_in_tensor_shapes

        expected = (
            self._signature,
            self._guard_component,
            self._data_component,
            self._state_component,
            self._module_component,
        )
        live = self._live_signature(args, kwargs)
        if expected[0] == live[0] and expected[1] == live[1]:
            return False
        if expected[2:] != live[2:]:
            return False
        return _differs_only_in_tensor_shapes(
            expected[0], live[0]
        ) and _differs_only_in_tensor_shapes(expected[1], live[1])

    def explain(self, args: Tuple[Any, ...], kwargs: Dict[str, Any]) -> List[Guard]:
        """Guards this chain would fail against the given live arguments."""

        expected_sig = (
            self._signature,
            self._guard_component,
            self._data_component,
            self._state_component,
            self._module_component,
        )
        live_sig = self._live_signature(args, kwargs)
        if expected_sig == live_sig:
            return []
        failures: List[Guard] = []
        _diff_guards(expected_sig[0], live_sig[0], "inputs", failures)
        _diff_guards(expected_sig[1], live_sig[1], "shape-guards", failures)
        if expected_sig[2] != live_sig[2]:
            failures.append(Guard(
                "gate-guards",
                "control-flow gate outcomes match the traced branch",
                expected_sig[2],
                live_sig[2],
            ))
        if self._state_component and expected_sig[3] != live_sig[3]:
            failures.append(Guard(
                "grad-state",
                "ambient autograd state matches the captured state",
                expected_sig[3],
                live_sig[3],
            ))
        if self._module_component and expected_sig[4] != live_sig[4]:
            failures.append(Guard(
                "module-state",
                "module identities, training modes and child bindings match the captured state",
                expected_sig[4],
                live_sig[4],
            ))
        return failures


def build_guard_chain(
    key: Any,
    *,
    args: Tuple[Any, ...],
    kwargs: Dict[str, Any],
    dynamic: bool,
    target: Any,
    gate_evaluator: Callable[..., Tuple] | None = None,
    module_evaluator: Callable[[], Tuple] | None = None,
) -> GuardChain:
    """Create the GuardChain stored alongside one compiled specialization."""

    param_names: Tuple[str, ...] = ()
    if isinstance(key, tuple) and len(key) >= 2 and key[1]:
        component = key[1]
        if (
            isinstance(component, tuple)
            and len(component) == 2
            and component[0] == "shape-guards"
            and isinstance(component[1], tuple)
        ):
            param_names = tuple(f"arg{index}" for index in range(len(component[1])))
    chain = GuardChain(
        key,
        param_names=param_names,
        dynamic=dynamic,
        target=target,
        gate_evaluator=gate_evaluator,
        module_evaluator=module_evaluator,
    )
    chain._attach_fast_guard(args, kwargs)
    return chain


def has_active_backend_guard(artifact: Any) -> bool:
    """Return True if ``artifact`` carries an active custom Python guard."""

    guard = getattr(artifact, "_tensorplay_guard", None)
    if guard is None:
        return False
    # An instance-level override (e.g. shape guard or aliasing guard attached by
    # _compile_region) is always active even when the underlying wrapper's own
    # internal _guard_fn slot is None.
    inst_dict = getattr(artifact, "__dict__", None)
    if isinstance(inst_dict, dict) and inst_dict.get("_tensorplay_guard") is not None:
        return True
    if hasattr(artifact, "_guard_fn") and artifact._guard_fn is None:
        return False
    return True


def build_fast_frame_guard(
    model: Any,
    args: Tuple[Any, ...],
    *,
    dynamic: bool,
    grad_mode: int,
    state_roots_fn: Callable[[Any], Tuple[List[Any], List[Any]]] | None = None,
) -> Any:
    """Build a C++ GuardEvaluator covering tensors, scalars, globals, closures, and modules.

    Returns ``None`` when any argument or captured state cannot be certified
    entirely in C++ (e.g. arbitrary container inputs or custom Python objects).
    """

    if _CGuardEvaluator is None:
        return None
    import types
    import tensorplay
    from .api import (
        _constant_attribute_names,
        _constant_attribute_names_of_type,
        _loaded_global_names_of_code,
    )

    ev = _CGuardEvaluator(len(args), grad_mode)
    for idx, val in enumerate(args):
        if isinstance(val, tensorplay.Tensor):
            if not ev.add_tensor_guard(
                idx,
                val,
                dynamic=dynamic,
                check_strides=not dynamic,
                check_requires_grad=True,
            ):
                return None
        elif val is None or isinstance(val, (bool, int, float, str)):
            if not ev.add_scalar_guard(idx, val):
                return None
        else:
            return None

    # Watch every reachable global dict (only if the function actually loads
    # globals), closure cell, and nn.Module state dict via CPython PyDict_Watch
    # (1-ns atomic uint64_t version compare).
    modules: List[Any] = []
    functions: List[Any] = []
    if state_roots_fn is not None:
        try:
            modules, functions = state_roots_fn(model)
        except Exception:
            return None
    elif isinstance(model, types.FunctionType):
        functions = [model]
    elif isinstance(model, types.MethodType):
        if isinstance(model.__self__, tensorplay.nn.Module):
            modules = [model.__self__]
        if isinstance(model.__func__, types.FunctionType):
            functions = [model.__func__]
    elif isinstance(model, tensorplay.nn.Module):
        modules = list(model.modules())

    watched_dicts: set[int] = set()
    watched_modules: set[int] = {id(m) for m in modules}

    def _watch_dict(d: Any) -> bool:
        if not isinstance(d, dict):
            return True
        if type(d) is not dict:
            return False
        did = id(d)
        if did in watched_dicts:
            return True
        watched_dicts.add(did)
        return bool(ev.add_dict_version_guard(d))

    _max_watch_depth = 8
    _max_watch_nodes = 256
    _seen_values: set[int] = set()
    _visited_nodes = [0]

    _extra_leaf_types = tuple(
        t
        for t in (
            getattr(tensorplay, "dtype", None),
            getattr(tensorplay, "device", None),
            getattr(tensorplay, "layout", None),
            getattr(tensorplay, "memory_format", None),
        )
        if isinstance(t, type)
    )
    _immutable_leaf_types = (
        bool,
        int,
        float,
        str,
        bytes,
        complex,
        range,
        slice,
        type,
        staticmethod,
        classmethod,
        property,
        types.ModuleType,
        types.FunctionType,
        types.MethodType,
        types.BuiltinFunctionType,
        types.BuiltinMethodType,
        types.WrapperDescriptorType,
        types.MethodWrapperType,
        types.MethodDescriptorType,
        types.GetSetDescriptorType,
        types.MemberDescriptorType,
        types.CodeType,
        tensorplay.Tensor,
    ) + _extra_leaf_types

    def _has_mutable_slots(obj: Any) -> bool:
        for cls in type(obj).__mro__:
            slots = cls.__dict__.get("__slots__")
            if not slots:
                continue
            if isinstance(slots, str):
                slots = (slots,)
            for slot in slots:
                if slot not in ("__dict__", "__weakref__"):
                    return True
        return False

    def _watch_value(val: Any, depth: int = 0) -> bool:
        if val is None or val is Ellipsis or val is NotImplemented:
            return True
        if isinstance(val, tensorplay.nn.Module):
            return id(val) in watched_modules
        if isinstance(val, _immutable_leaf_types):
            return True
        if depth >= _max_watch_depth:
            return False
        oid = id(val)
        if oid in _seen_values:
            return True
        _visited_nodes[0] += 1
        if _visited_nodes[0] > _max_watch_nodes:
            return False
        _seen_values.add(oid)

        # Plain dicts are watched via CPython PyDict_Watch (1-ns version
        # compare), and their keys/values are walked recursively so nested
        # mutable containers are either watched too or fall back cleanly to
        # the Python guard evaluator.
        if type(val) is dict:
            if not _watch_dict(val):
                return False
            for k, v in val.items():
                if not _watch_value(k, depth + 1):
                    return False
                if not _watch_value(v, depth + 1):
                    return False
            return True

        # Immutable sequence/set containers can still hold mutable elements
        # (e.g. ([2.0],) or ({"scale": 2.0},)); validate every element.
        if type(val) is tuple or type(val) is frozenset:
            for item in val:
                if not _watch_value(item, depth + 1):
                    return False
            return True

        # Tuple subclasses without instance dicts or mutable slots (such as
        # namedtuple or Size) are immutable over their elements.
        if isinstance(val, tuple):
            if getattr(val, "__dict__", None) is not None or _has_mutable_slots(val):
                return False
            for item in val:
                if not _watch_value(item, depth + 1):
                    return False
            return True

        # Lists, sets, bytearrays, memoryviews, and dict subclasses have no
        # C++ version watch hook: bail out to Python state guards.
        if isinstance(val, (list, set, bytearray, memoryview, dict)):
            return False

        # Plain Python objects with a watchable __dict__ and no mutable
        # __slots__ are watched via PyDict_Watch on __dict__ plus recursive
        # validation of all stored attribute values.
        obj_dict = getattr(val, "__dict__", None)
        if type(obj_dict) is dict and not _has_mutable_slots(val):
            if not _watch_dict(obj_dict):
                return False
            for v in obj_dict.values():
                if not _watch_value(v, depth + 1):
                    return False
            return True

        return False

    for fn in functions:
        if not isinstance(fn, types.FunctionType):
            continue
        loaded_globals = _loaded_global_names_of_code(fn.__code__)
        if loaded_globals:
            if not _watch_dict(fn.__globals__):
                return None
            for gname in loaded_globals:
                if gname in fn.__globals__:
                    if not _watch_value(fn.__globals__[gname]):
                        return None
        for cell in fn.__closure__ or ():
            try:
                val = cell.cell_contents
            except ValueError:
                return None
            # Guard cell rebinding (identity for containers/objects, exact
            # equality for scalars) and watch/validate nested container values.
            identity_only = not (
                val is None or isinstance(val, (bool, int, float, str))
            )
            if not ev.add_cell_guard(cell, identity_only=identity_only):
                return None
            if not _watch_value(val):
                return None

    if modules:
        from tensorplay.nn.modules.module import _module_hook_epoch
        if not _watch_dict(_module_hook_epoch):
            return None

    for mod in modules:
        mod_dict = getattr(mod, "__dict__", None)
        if not _watch_dict(mod_dict):
            return None
        if not _watch_dict(getattr(mod, "_modules", None)):
            return None
        if not _watch_dict(getattr(mod, "_parameters", None)):
            return None
        if not _watch_dict(getattr(mod, "_buffers", None)):
            return None
        if hasattr(mod, "training"):
            if not ev.add_attr_guard(mod, "training", identity_only=True):
                return None
        if type(mod_dict) is dict:
            if mod_dict.get("forward") is not None:
                attr_names = _constant_attribute_names(type(mod), mod.forward)
            else:
                attr_names = _constant_attribute_names_of_type(type(mod))
            for attr_name in attr_names:
                if attr_name in mod_dict:
                    if not _watch_value(mod_dict[attr_name]):
                        return None
                else:
                    cls_val = getattr(type(mod), attr_name, None)
                    if cls_val is not None and not _watch_value(cls_val):
                        return None

    return ev


def format_recompile_reasons(reasons: Sequence[Guard], limit: int = 4) -> str:
    """Render failing guard expressions for logs/warnings."""

    if not reasons:
        return "no failing guards recorded"
    shown = "; ".join(guard.expr for guard in reasons[:limit])
    extra = len(reasons) - min(len(reasons), limit)
    return shown + (f" (+{extra} more)" if extra > 0 else "")
