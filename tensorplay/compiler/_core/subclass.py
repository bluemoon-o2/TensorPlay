"""Flatten and rebuild traceable tensor wrappers at AOT graph boundaries.

A wrapper subclass turns operators on itself into operators on the dense
tensors it holds.  Tracing therefore runs on a rebuilt wrapper while the
graph's inputs and outputs stay dense: each wrapper is flattened into its
inner tensors on the way in and rebuilt from the dense results on the way
out.  The metadata kept here is everything ``__tensor_unflatten__`` needs to
rebuild the wrapper (its class, unflatten context, inner attribute layout and
outer geometry).
"""

from __future__ import annotations

from typing import Any

import tensorplay
from tensorplay.graph._pytree import tree_flatten, tree_unflatten
from tensorplay.utils._dispatch import is_traceable_wrapper_subclass


def _is_tensor(value: Any) -> bool:
    return isinstance(value, tensorplay.Tensor)


class _PlainPlan:
    """One dense value (a plain tensor or a non-tensor leaf)."""

    __slots__ = ("is_tensor",)
    has_wrapper = False

    def __init__(self, value: Any) -> None:
        self.is_tensor = _is_tensor(value)


class _WrapperPlan:
    """A traceable wrapper rebuilt from recursively flattened inner attrs."""

    __slots__ = ("cls", "ctx", "attrs", "outer_size", "outer_stride")
    has_wrapper = True

    def __init__(
        self,
        cls: type,
        ctx: Any,
        attrs: dict[str, Any],
        outer_size: Any,
        outer_stride: Any,
    ) -> None:
        self.cls = cls
        self.ctx = ctx
        self.attrs = attrs
        self.outer_size = outer_size
        self.outer_stride = outer_stride


def _flatten_leaf(value: Any, out: list[Any]) -> Any:
    if is_traceable_wrapper_subclass(value):
        attrs, ctx = value.__tensor_flatten__()
        attr_plans: dict[str, Any] = {}
        for name in attrs:
            inner = getattr(value, name)
            if not _is_tensor(inner):
                raise TypeError(
                    f"{type(value).__name__}.__tensor_flatten__() attr {name!r} "
                    f"must be a tensor, got {type(inner).__name__}"
                )
            attr_plans[name] = _flatten_leaf(inner, out)
        try:
            outer_size: Any = tuple(value.shape)
        except Exception:  # noqa: BLE001 - keep whatever geometry object it exposes
            outer_size = value.shape
        try:
            outer_stride: Any = tuple(value.stride())
        except Exception:  # noqa: BLE001 - some wrappers don't expose strides
            outer_stride = None
        return _WrapperPlan(
            type(value), ctx, attr_plans, outer_size, outer_stride
        )
    out.append(value)
    return _PlainPlan(value)


def _unwrap_plan(plan: Any, value: Any, out: list[Any]) -> None:
    if isinstance(plan, _WrapperPlan):
        if not is_traceable_wrapper_subclass(value) or type(value) is not plan.cls:
            raise TypeError(
                "compiled region expected a traceable wrapper of type "
                f"{plan.cls.__name__}, got {type(value).__name__}"
            )
        for name, attr_plan in plan.attrs.items():
            try:
                inner = getattr(value, name)
            except AttributeError as exc:
                raise TypeError(
                    f"{plan.cls.__name__} is missing flattened attr {name!r}"
                ) from exc
            _unwrap_plan(attr_plan, inner, out)
    else:
        out.append(value)


def _flat_count(plan: Any) -> int:
    if isinstance(plan, _WrapperPlan):
        return sum(_flat_count(attr) for attr in plan.attrs.values())
    return 1


def _rebuild_plan(plan: Any, values: Any) -> Any:
    if isinstance(plan, _WrapperPlan):
        inner: dict[str, Any] = {}
        for name, attr_plan in plan.attrs.items():
            inner[name] = _rebuild_plan(attr_plan, values)
        return plan.cls.__tensor_unflatten__(
            inner, plan.ctx, plan.outer_size, plan.outer_stride
        )
    return next(values)


class FlattenPlan:
    """Flatten/unflatten plan for a flat sequence of argument values."""

    __slots__ = ("plans", "has_wrapper")

    def __init__(self, plans: list[Any], has_wrapper: bool) -> None:
        self.plans = plans
        self.has_wrapper = has_wrapper

    def unwrap_values(self, values: Any) -> list[Any]:
        """Runtime outer values -> flat dense graph inputs."""

        if len(values) != len(self.plans):
            raise TypeError(
                f"compiled region expected {len(self.plans)} arguments, "
                f"got {len(values)}"
            )
        out: list[Any] = []
        for plan, value in zip(self.plans, values):
            _unwrap_plan(plan, value, out)
        return out

    def flat_count(self, outer_count: int | None = None) -> int:
        plans = self.plans if outer_count is None else self.plans[:outer_count]
        return sum(_flat_count(plan) for plan in plans)

    def rebuild_all(self, flat_values: list[Any]) -> list[Any]:
        """Flat dense values -> outer values (used to run the traced call)."""

        values = iter(flat_values)
        rebuilt = [_rebuild_plan(plan, values) for plan in self.plans]
        try:
            next(values)
        except StopIteration:
            return rebuilt
        raise RuntimeError("flattened values were not fully consumed")


def flatten_values(values: Any) -> tuple[list[Any], FlattenPlan]:
    """Flatten a sequence of outer argument values into dense leaves."""

    flat: list[Any] = []
    plans: list[Any] = []
    has_wrapper = False
    for value in values:
        plan = _flatten_leaf(value, flat)
        plans.append(plan)
        has_wrapper = has_wrapper or plan.has_wrapper
    return flat, FlattenPlan(plans, has_wrapper)


class OutputPlan:
    """Container spec plus per-leaf plans for a traced call's result."""

    __slots__ = ("spec", "plans", "has_wrapper")

    def __init__(self, spec: Any, plans: list[Any], has_wrapper: bool) -> None:
        self.spec = spec
        self.plans = plans
        self.has_wrapper = has_wrapper

    def reconstruct(self, flat_values: Any) -> Any:
        values = iter(flat_values)
        leaves = [_rebuild_plan(plan, values) for plan in self.plans]
        try:
            next(values)
        except StopIteration:
            return tree_unflatten(leaves, self.spec)
        raise RuntimeError("flattened output values were not fully consumed")


def flatten_output(value: Any) -> tuple[list[Any], OutputPlan]:
    leaves, spec = tree_flatten(value)
    flat: list[Any] = []
    plans: list[Any] = []
    has_wrapper = False
    for leaf in leaves:
        plan = _flatten_leaf(leaf, flat)
        plans.append(plan)
        has_wrapper = has_wrapper or plan.has_wrapper
    return flat, OutputPlan(spec, plans, has_wrapper)


def _contains_wrapper(value: Any, seen: set[int]) -> bool:
    if is_traceable_wrapper_subclass(value):
        return True
    if isinstance(value, tensorplay.Tensor) or value is None:
        return False
    if isinstance(value, tensorplay.nn.Module):
        marker = id(value)
        if marker in seen:
            return False
        seen.add(marker)
        for _, child in value._modules.items():
            if child is not None and _contains_wrapper(child, seen):
                return True
        for table in (value._parameters, value._buffers):
            for child in table.values():
                if child is not None and _contains_wrapper(child, seen):
                    return True
        return False
    if isinstance(value, (tuple, list, set)):
        return any(_contains_wrapper(item, seen) for item in value)
    if isinstance(value, dict):
        return any(_contains_wrapper(item, seen) for item in value.values())
    return False


def has_traceable_wrapper(value: Any) -> bool:
    """Whether ``value`` or anything nested in it is a traceable wrapper."""

    return _contains_wrapper(value, set())


def graph_uses_traceable_wrapper(
    graph_module: Any,
    example_inputs: Any = (),
    example_kwargs: Any = None,
) -> bool:
    """Whether a captured region carries a traceable wrapper anywhere.

    Such a region cannot be lowered directly: the wrapper's operator semantics
    live in its dispatch hook, so the graph has to pass through the boundary
    that flattens it into its inner dense tensors first.
    """

    if has_traceable_wrapper(example_inputs):
        return True
    if example_kwargs and has_traceable_wrapper(example_kwargs):
        return True
    graph = getattr(graph_module, "graph", None)
    if graph is None:
        return False
    for node in graph.nodes:
        if node.op == "get_attr":
            try:
                value = graph_module._get_attr(node.target)
            except Exception:  # noqa: BLE001 - an unreadable attribute is not a wrapper
                continue
            if has_traceable_wrapper(value):
                return True
        if _contains_wrapper(node.args, set()) or _contains_wrapper(
            node.kwargs, set()
        ):
            return True
    return False
