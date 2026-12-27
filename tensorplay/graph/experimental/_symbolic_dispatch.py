"""Keep native symbolic metadata as scalar values in a dispatcher graph."""

from __future__ import annotations

import ast
import contextvars
import operator
import threading
from typing import Any

import tensorplay as tp

from ._dispatch_trace import ProxyTensorDispatchMode
from ..interpreter import Interpreter


# ---------------------------------------------------------------------------
# Python-visible metadata while a dispatcher trace is recording
# ---------------------------------------------------------------------------
#
# A dispatcher trace runs the decorated program on real tensors, so a Python
# decomposition that reads ``tensor.shape`` or passes the result to a
# shape-taking method would otherwise bake the example's extents into the
# graph.  While a symbolic trace is active, shape reads on tracked tensors
# yield symbolic sizes and shape-taking methods route symbolic arguments
# through the operator contract, so the recorded graph expresses the shape in
# terms of the inputs instead of the example.

_ACTIVE_MODES: contextvars.ContextVar[tuple[Any, ...]] = contextvars.ContextVar(
    "tensorplay_symbolic_dispatch_modes", default=()
)
_HOOK_LOCK = threading.Lock()
_HOOK_DEPTH = 0
_HOOK_ORIGINALS: dict[str, Any] = {}


def _current_symbolic_mode() -> "SymbolicDispatchMode | None":
    stack = _ACTIVE_MODES.get()
    return stack[-1] if stack else None


def _contains_symbolic(value: Any) -> bool:
    if isinstance(value, tp.SymInt):
        return True
    if isinstance(value, (tuple, list)):
        return any(_contains_symbolic(item) for item in value)
    if isinstance(value, dict):
        return any(_contains_symbolic(item) for item in value.values())
    return False


def _symbolic_shape_of(mode: "SymbolicDispatchMode", value: Any) -> Any:
    tracer = mode.tracer
    try:
        entry = tracer._tracked.get(value._impl_id)
    except Exception:
        return None
    if entry is None:
        return None
    if not tracer.record_values and entry[0].expired():
        return None
    if value._impl_id in getattr(tracer, "static_tensors", ()):
        return None
    try:
        rank = int(value.dim())
    except Exception:
        return None
    return tp.Size(tuple(tp.ops.tp.sym_size.int(value, axis) for axis in range(rank)))


def _as_sizes(value: Any) -> list[Any] | None:
    if isinstance(value, (int, tp.SymInt)) and not isinstance(value, bool):
        return [value]
    if isinstance(value, (list, tuple)):
        return list(value)
    return None


def _size_call_args(name: str, args: tuple[Any, ...], kwargs: dict[str, Any]):
    key = {"reshape": "shape", "view": "size", "expand": "size", "repeat": "repeats"}.get(name)
    if key is None:
        return None
    if kwargs:
        if args or set(kwargs) != {key}:
            return None
        sizes = _as_sizes(kwargs[key])
    elif len(args) == 1 and isinstance(args[0], (list, tuple)):
        sizes = list(args[0])
    else:
        sizes = list(args)
    if sizes is None:
        return None
    return sizes


def _symbolic_method_call(name: str, self: Any, args: tuple[Any, ...], kwargs: dict[str, Any]):
    if name in ("reshape", "view", "expand", "repeat"):
        sizes = _size_call_args(name, args, kwargs)
        if sizes is None:
            return NotImplemented
        packet = getattr(tp.ops.tp, name)
        return packet.default(self, sizes)
    if name in ("new_zeros", "new_empty", "new_ones", "new_full"):
        if args and isinstance(args[0], (list, tuple)):
            sizes = list(args[0])
            rest = args[1:]
        else:
            sizes = list(args)
            rest = ()
        call_kwargs = dict(kwargs)
        if rest:
            if name == "new_full":
                call_kwargs.setdefault("fill_value", rest[0])
            else:
                return NotImplemented
        return getattr(tp.ops.tp, name).default(self, sizes, **call_kwargs)
    if name == "as_strided":
        if len(args) >= 2:
            size, stride = args[0], args[1]
            offset = args[2] if len(args) > 2 else kwargs.get("storage_offset")
            return tp.ops.tp.as_strided.default(self, list(size), list(stride), offset)
        return NotImplemented
    if name == "__getitem__":
        return _symbolic_index(self, args[0])
    return NotImplemented


def _symbolic_index(value: Any, index: Any):
    items = index if isinstance(index, tuple) else (index,)
    integer_types = (int, tp.SymInt)
    if any(
        isinstance(item, bool)
        or not isinstance(item, (*integer_types, slice, type(None), type(Ellipsis)))
        for item in items
    ):
        return NotImplemented
    if any(
        bound is not None and not isinstance(bound, integer_types)
        for item in items
        if isinstance(item, slice)
        for bound in (item.start, item.stop, item.step)
    ):
        return NotImplemented
    consumed = sum(item is not None and item is not Ellipsis for item in items)
    if consumed > value.ndim or sum(item is Ellipsis for item in items) > 1:
        return NotImplemented
    ellipsis_axes = int(value.ndim) - consumed
    axis = 0
    for item in items:
        if item is Ellipsis:
            axis += ellipsis_axes
        elif item is None:
            value = tp.ops.tp.unsqueeze.default(value, axis)
            axis += 1
        elif isinstance(item, slice):
            value = tp.ops.tp.slice.Tensor(
                value,
                axis,
                item.start,
                item.stop,
                1 if item.step is None else item.step,
            )
            axis += 1
        else:
            value = tp.ops.tp.select.int(value, axis, item)
    return value


def _method_hook(name: str, original: Any) -> Any:
    def method(self: Any, *args: Any, **kwargs: Any) -> Any:
        if _current_symbolic_mode() is not None and _contains_symbolic((args, kwargs)):
            result = _symbolic_method_call(name, self, args, kwargs)
            if result is not NotImplemented:
                return result
        return original.__get__(self, type(self))(*args, **kwargs)

    method.__name__ = f"_symbolic_{name}"
    return method


def _factory_hook(name: str, original: Any) -> Any:
    def factory(*args: Any, **kwargs: Any) -> Any:
        if _current_symbolic_mode() is not None and _contains_symbolic((args, kwargs)):
            result = _symbolic_factory_call(name, args, kwargs)
            if result is not NotImplemented:
                return result
        return original(*args, **kwargs)

    factory.__name__ = getattr(original, "__name__", name)
    return factory


def _symbolic_factory_call(name: str, args: tuple[Any, ...], kwargs: dict[str, Any]):
    if name == "reshape":
        if args:
            input = args[0]
            shape = args[1] if len(args) > 1 else kwargs.get("shape")
        else:
            input = kwargs.get("input")
            shape = kwargs.get("shape")
        sizes = _as_sizes(shape)
        if input is None or sizes is None:
            return NotImplemented
        return tp.ops.tp.reshape.default(input, sizes)
    if name in ("zeros", "ones", "empty"):
        if kwargs.get("out") is not None:
            return NotImplemented
        if len(args) == 1 and isinstance(args[0], (list, tuple)):
            sizes = list(args[0])
        else:
            sizes = list(args)
        if not sizes:
            sizes = [0]
        call_kwargs = {
            k: v
            for k, v in kwargs.items()
            if k in ("dtype", "device", "pin_memory", "requires_grad")
        }
        device = call_kwargs.get("device")
        if isinstance(device, str):
            call_kwargs["device"] = tp.device(device)
        if call_kwargs.get("dtype") is None:
            call_kwargs.pop("dtype", None)
        return getattr(tp.ops.tp, name).default(sizes, **call_kwargs)
    if name == "full":
        if kwargs.get("out") is not None:
            return NotImplemented
        if args:
            size = args[0]
            fill_value = args[1] if len(args) > 1 else kwargs.get("fill_value")
        else:
            size = kwargs.get("size")
            fill_value = kwargs.get("fill_value")
        sizes = _as_sizes(size)
        if sizes is None:
            return NotImplemented
        call_kwargs = {
            k: v
            for k, v in kwargs.items()
            if k in ("dtype", "device", "pin_memory", "requires_grad")
        }
        device = call_kwargs.get("device")
        if isinstance(device, str):
            call_kwargs["device"] = tp.device(device)
        if call_kwargs.get("dtype") is None:
            call_kwargs.pop("dtype", None)
        return tp.ops.tp.full.default(sizes, fill_value, **call_kwargs)
    return NotImplemented


def _size_hook(original: Any) -> Any:
    def size(self: Any, *args: Any, **kwargs: Any) -> Any:
        mode = _current_symbolic_mode()
        if mode is not None:
            if not args and not kwargs:
                shape = _symbolic_shape_of(mode, self)
                if shape is not None:
                    return shape
            elif len(args) == 1 and not kwargs:
                dim = args[0]
                if not isinstance(dim, bool) and isinstance(dim, int):
                    rank = int(self.dim())
                    if -rank <= dim < rank:
                        shape = _symbolic_shape_of(mode, self)
                        if shape is not None:
                            return shape[dim % rank]
        return original.__get__(self, type(self))(*args, **kwargs)

    return size


_original_shape_getter = tp.Tensor.__dict__["shape"]


def _shape_hook(self: Any) -> Any:
    mode = _current_symbolic_mode()
    if mode is not None:
        shape = _symbolic_shape_of(mode, self)
        if shape is not None:
            return shape
    return _original_shape_getter.__get__(self, type(self))


def _install_shape_hooks() -> None:
    global _HOOK_DEPTH
    with _HOOK_LOCK:
        _HOOK_DEPTH += 1
        if _HOOK_DEPTH != 1:
            return
        descriptors = {"shape": property(_shape_hook)}
        descriptors["size"] = _size_hook(tp.Tensor.__dict__["size"])
        for name in (
            "reshape",
            "view",
            "expand",
            "repeat",
            "new_zeros",
            "new_empty",
            "new_ones",
            "new_full",
            "as_strided",
            "__getitem__",
        ):
            descriptor = tp.Tensor.__dict__.get(name)
            if descriptor is None:
                continue
            descriptors[name] = _method_hook(name, descriptor)
        for name in ("reshape", "zeros", "ones", "full", "empty"):
            original = getattr(tp, name, None)
            if original is None:
                continue
            _HOOK_ORIGINALS[f"tensorplay.{name}"] = original
            setattr(tp, name, _factory_hook(name, original))
            try:
                import tensorplay.functional as functional

                functional_original = getattr(functional, name, None)
                if functional_original is not None:
                    _HOOK_ORIGINALS[f"functional.{name}"] = functional_original
                    setattr(functional, name, _factory_hook(name, functional_original))
            except Exception:
                pass
        for name, hook in descriptors.items():
            _HOOK_ORIGINALS[f"Tensor.{name}"] = tp.Tensor.__dict__[name]
            setattr(tp.Tensor, name, hook)


def _uninstall_shape_hooks() -> None:
    global _HOOK_DEPTH
    with _HOOK_LOCK:
        _HOOK_DEPTH -= 1
        if _HOOK_DEPTH != 0:
            return
        try:
            import tensorplay.functional as functional
        except Exception:
            functional = None
        for name in list(_HOOK_ORIGINALS):
            value = _HOOK_ORIGINALS.pop(name)
            if name.startswith("Tensor."):
                setattr(tp.Tensor, name.split(".", 1)[1], value)
            elif name.startswith("functional."):
                if functional is not None:
                    setattr(functional, name.split(".", 1)[1], value)
            elif name.startswith("tensorplay."):
                setattr(tp, name.split(".", 1)[1], value)


class SymbolicGraphInterpreter(Interpreter):
    """Execute shape methods through operators that preserve scalar expressions."""

    def call_function(self, target, args, kwargs):
        if target is operator.getitem and isinstance(args[0], tp.Tensor):
            result = self.basic_index(*args)
            if result is not NotImplemented:
                return result
        scalar_ops = {operator.add: "add", operator.sub: "sub", operator.mul: "mul", operator.truediv: "div"}
        scalar_op = next((name for func, name in scalar_ops.items() if target is func), None)
        if scalar_op is not None and len(args) == 2:
            left, right = args
            if isinstance(left, tp.Tensor) and isinstance(right, tp.SymInt):
                return getattr(tp.ops.tp, scalar_op).Scalar(left, right, **kwargs)
            if isinstance(right, tp.Tensor) and isinstance(left, tp.SymInt):
                if target in (operator.add, operator.mul):
                    return getattr(tp.ops.tp, scalar_op).Scalar(right, left, **kwargs)
                if target is operator.sub:
                    return tp.ops.tp.rsub.Scalar(right, left, **kwargs)
        reshape_target = (
            target is tp.reshape
            or target is _HOOK_ORIGINALS.get("tensorplay.reshape")
            or target is _HOOK_ORIGINALS.get("functional.reshape")
        )
        if reshape_target:
            if not args:
                kwargs = dict(kwargs)
                args = (kwargs.pop("input"),)
            return self.call_method("reshape", args, kwargs)
        if target is tp.flatten:
            return self.call_method("flatten", args, kwargs)
        cat_targets = (
            tp.cat,
            getattr(tp, "concat", None),
            getattr(tp, "concatenate", None),
            getattr(getattr(tp.ops.tp, "cat", None), "default", None),
        )
        if target in cat_targets and tp.is_grad_enabled() and not kwargs.get("out"):
            tensors = args[0] if args else kwargs.get("tensors", ())
            dim = args[1] if len(args) > 1 else kwargs.get("dim", 0)
            if (
                isinstance(tensors, (list, tuple))
                and len(tensors) > 1
                and any(isinstance(t, tp.Tensor) and t.requires_grad for t in tensors)
            ):
                norm_dim = int(dim)
                if norm_dim < 0:
                    norm_dim += tensors[0].dim()
                sizes = tuple(
                    tp.ops.tp.sym_size.int(t, norm_dim) for t in tensors
                )
                return _SymbolicCat.apply(norm_dim, sizes, *tensors)
        return super().call_function(target, args, kwargs)

    def basic_index(self, value, index):
        items = index if isinstance(index, tuple) else (index,)
        integer_types = (int, tp.SymInt)
        if any(
            isinstance(item, bool) or not isinstance(item, (*integer_types, slice, type(None), type(Ellipsis)))
            for item in items
        ):
            return NotImplemented
        if any(
            bound is not None and not isinstance(bound, integer_types)
            for item in items if isinstance(item, slice)
            for bound in (item.start, item.stop, item.step)
        ):
            return NotImplemented
        consumed = sum(item is not None and item is not Ellipsis for item in items)
        if consumed > value.ndim or sum(item is Ellipsis for item in items) > 1:
            return NotImplemented
        ellipsis_axes = value.ndim - consumed
        axis = 0
        for item in items:
            if item is Ellipsis:
                axis += ellipsis_axes
            elif item is None:
                value = tp.ops.tp.unsqueeze.default(value, axis)
                axis += 1
            elif isinstance(item, slice):
                value = tp.ops.tp.slice.Tensor(value, axis, item.start, item.stop, 1 if item.step is None else item.step)
                axis += 1
            else:
                value = tp.ops.tp.select.int(value, axis, item)
        return value

    def call_method(self, target, args, kwargs):
        value, *rest = args
        if isinstance(value, tp.Tensor):
            if target == "repeat":
                repeats = rest[0] if len(rest) == 1 and isinstance(rest[0], (list, tuple)) else rest
                return tp.ops.tp.repeat.default(value, repeats, **kwargs)
            if target in ("reshape_as", "view_as", "expand_as"):
                other = rest[0]
                sizes = [tp.ops.tp.sym_size.int(other, axis) for axis in range(other.ndim)]
                return getattr(tp.ops.tp, target.removesuffix("_as")).default(value, sizes, **kwargs)
            if target in ("reshape", "view", "expand"):
                kwargs = dict(kwargs)
                if not rest:
                    sizes = kwargs.pop("shape" if target == "reshape" else "size")
                else:
                    sizes = rest[0] if len(rest) == 1 and isinstance(rest[0], (list, tuple)) else rest
                return getattr(tp.ops.tp, target).default(value, sizes, **kwargs)
            if target == "flatten":
                start = kwargs.get("start_dim", rest[0] if rest else 0)
                end = kwargs.get("end_dim", rest[1] if len(rest) > 1 else -1)
                rank = value.ndim
                if rank == 0:
                    return tp.ops.tp.reshape.default(value, [1])
                if not (-rank <= start < rank and -rank <= end < rank):
                    return super().call_method(target, args, kwargs)
                start, end = start % rank, end % rank
                if start > end:
                    return super().call_method(target, args, kwargs)
                if start == end:
                    return value
                shape = [tp.ops.tp.sym_size.int(value, axis) for axis in range(rank)]
                extent = 1
                for size in shape[start : end + 1]:
                    extent *= size
                return tp.ops.tp.reshape.default(value, [*shape[:start], extent, *shape[end + 1 :]])
        return super().call_method(target, args, kwargs)


def map_native_symbol(tracer, value):
    """Materialize a scalar expression using the metadata nodes it reads."""
    text = str(value)
    known = tracer.native_shape_nodes.get(text)
    if known is not None:
        return known
    operators = {
        ast.Add: operator.add,
        ast.Sub: operator.sub,
        ast.Mult: operator.mul,
        ast.FloorDiv: operator.floordiv,
        ast.Mod: operator.mod,
    }

    def emit(expr):
        if isinstance(expr, ast.Name):
            return tracer.native_shape_nodes[expr.id]
        if isinstance(expr, ast.Constant) and isinstance(expr.value, int):
            return expr.value
        if isinstance(expr, ast.BinOp) and type(expr.op) in operators:
            node = tracer.graph.call_function(operators[type(expr.op)], (emit(expr.left), emit(expr.right)))
        elif isinstance(expr, ast.UnaryOp) and isinstance(expr.op, ast.USub):
            node = tracer.graph.call_function(operator.neg, (emit(expr.operand),))
        else:
            raise NotImplementedError("unsupported native shape arithmetic")
        node.meta["symbolic_scalar"] = True
        if tracer.backward:
            node.meta["is_backward"] = True
        return node

    result = emit(ast.parse(text, mode="eval").body)
    tracer.native_shape_nodes[text] = result
    return result


class _SymbolicCat(tp.autograd.Function):
    """Preserve symbolic slice bounds across cat backward under dynamic tracing."""

    @staticmethod
    def forward(ctx, dim, sizes, *tensors):
        ctx.dim = dim
        ctx.sizes = sizes
        return tp.ops.tp.cat.default(list(tensors), dim)

    @staticmethod
    def backward(ctx, grad_output):
        dim = ctx.dim
        offset = 0
        grads = []
        for index, sz in enumerate(ctx.sizes):
            end = offset + sz
            if ctx.needs_input_grad[index + 2]:
                grads.append(
                    tp.ops.tp.slice.Tensor(grad_output, dim, offset, end, 1)
                )
            else:
                grads.append(None)
            offset = end
        return (None, None, *grads)


class SymbolicDispatchMode(ProxyTensorDispatchMode):
    def __enter__(self):
        from tensorplay._ops import _symbolic_call_mode

        super().__enter__()
        if not hasattr(self, "_call_tokens"):
            self._call_tokens = []
            self._pending_calls = []
            self._active_tokens = []
        self._call_tokens.append(_symbolic_call_mode.set(self))
        self._active_tokens.append(_ACTIVE_MODES.set(_ACTIVE_MODES.get() + (self,)))
        _install_shape_hooks()
        return self

    def __exit__(self, exc_type, exc_value, traceback):
        from tensorplay._ops import _symbolic_call_mode

        try:
            _symbolic_call_mode.reset(self._call_tokens.pop())
        finally:
            try:
                _ACTIVE_MODES.reset(self._active_tokens.pop())
            finally:
                _uninstall_shape_hooks()
                super().__exit__(exc_type, exc_value, traceback)

    def call_with_symbolic_args(self, func, args, kwargs):
        from ..node import map_aggregate

        symbolic = []
        map_aggregate(
            (args, kwargs), lambda x: symbolic.append(x) if isinstance(x, tp.SymInt) and x.is_symbolic() else None
        )
        if not symbolic:
            return tp._C._call_overload(func._key, args, kwargs)
        if not self.tracer.backward:
            tensors = []
            map_aggregate((args, kwargs), lambda x: tensors.append(x) if isinstance(x, tp.Tensor) else None)
            if any(value.requires_grad for value in tensors):
                for index, argument in enumerate(func._schema.arguments):
                    value = args[index] if index < len(args) else kwargs.get(argument.name)
                    if str(argument.type) == "Scalar" or f"autograd_saved_arg:{argument.name}" in func._tags:
                        saved_symbols = []
                        map_aggregate(
                            value,
                            lambda x: saved_symbols.append(x) if isinstance(x, tp.SymInt) and x.is_symbolic() else None,
                        )
                        if saved_symbols:
                            self.tracer.static_autograd_metadata = True
        pending = [func, args, kwargs, False]
        self._pending_calls.append(pending)
        try:

            def concrete(value):
                return value.guard_int("", 0) if isinstance(value, tp.SymInt) else value

            return tp._C._call_overload(func._key, map_aggregate(args, concrete), map_aggregate(kwargs, concrete))
        finally:
            self._pending_calls.pop()

    def __tensorplay_dispatch__(self, func, types, args=(), kwargs=None):
        from ..node import map_aggregate

        kwargs = kwargs or {}
        if self._pending_calls:
            pending = self._pending_calls[-1]
            if pending[0] is func and not pending[3]:
                args, kwargs = pending[1:3]
                pending[3] = True
        if not self.tracer.backward and "static_autograd_metadata" in func._tags:
            tensors = []
            map_aggregate((args, kwargs), lambda x: tensors.append(x) if isinstance(x, tp.Tensor) else None)
            if any(value.requires_grad for value in tensors):
                self.tracer.static_autograd_metadata = True
        if (
            not self.tracer.backward
            and "autograd_variance_count" in func._tags
            and any(isinstance(value, tp.Tensor) and value.requires_grad for value in args)
        ):
            for index, argument in enumerate(func._schema.arguments):
                if argument.name == "correction":
                    correction = args[index] if index < len(args) else kwargs.get(argument.name, 1)
                    if correction is not None and (not isinstance(correction, int) or correction > 1):
                        self.tracer.static_autograd_metadata = True
        if func is tp.ops.tp.sym_size.int:
            source = self.tracer.node_for(args[0])
            key = (source, args[1])
            cached = self.tracer.native_shape_values.get(key)
            if cached is not None:
                return cached
            hint = int(args[0].size(args[1]))
            if hint in (0, 1):
                return hint
            node = self.tracer.record(func, args, kwargs, hint)
            node.meta["symbolic_scalar"] = True
            value = tp.SymInt.symbolic(node.name, hint)
            self.tracer.native_shape_nodes[node.name] = node
            self.tracer.native_shape_values[key] = value
            return value

        def concrete(value):
            return value.guard_int("", 0) if isinstance(value, tp.SymInt) else value

        decomposition = self.decomposition_table.get(func)
        if decomposition is not None:
            with self:
                result = decomposition(*args, **kwargs)
            if result is not NotImplemented:
                return result
        out = func(*map_aggregate(args, concrete), **map_aggregate(kwargs, concrete))
        self.tracer.record(func, args, kwargs, out)
        return out
