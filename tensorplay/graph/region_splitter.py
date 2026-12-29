"""Multi-subgraph Graph Break partitioner and chronological runtime.

When a captured graph contains explicit graph breaks
(:func:`tensorplay.compiler.graph_break`), opaque Python/NumPy calls
(:class:`_OpaqueCall`), domain-leaving tensor methods (``.numpy()``,
``.tolist()``), or chronologically interleaved Python side effects
(:class:`_EffectMarker`), this module partitions the graph into an ordered
execution plan of:

* **Pure tensor subgraphs** — each extracted as a self-contained
  :class:`~tensorplay.graph.GraphModule` and compiled independently by the
  active backend (Stax Triton/CUDA fusion, CUDA Graphs, AOTAutograd forward +
  backward).
* **Break steps** — opaque Python/NumPy calls or explicit break boundaries
  evaluated directly on live runtime values.
* **Effect steps** — Python side effects executed at their exact original
  chronological position between subgraphs and breaks.

Backward liveness analysis ensures only live boundary values cross segments
and dead intermediates are released immediately to keep peak memory low.
Autograd flows transparently across breaks because each pure training segment
is wrapped by AOTAutograd on its own live tensor boundary.
"""

from __future__ import annotations

import inspect
import operator
from dataclasses import dataclass, field
from typing import Any, Callable

import tensorplay

from .graph import Graph
from .graph_module import GraphModule
from .node import Node, map_arg


_DOMAIN_LEAVING_METHODS = frozenset({"numpy", "tolist"})


def _is_break_marker_target(target: Any) -> bool:
    from .frame_frontend import _EffectMarker, _GraphBreakMarker, _OpaqueCall

    return isinstance(target, (_GraphBreakMarker, _OpaqueCall, _EffectMarker))


def _is_tensor_like_sample(val: Any) -> bool:
    if isinstance(val, tensorplay.Tensor):
        return True
    if isinstance(val, (tuple, list)) and val:
        return any(_is_tensor_like_sample(item) for item in val)
    return False


def _node_is_pure_get_attr(node: Node) -> bool:
    return node.op == "get_attr"


_HOISTABLE_PURE_BREAK_FUNCS = frozenset(
    {
        operator.getitem,
        operator.add,
        operator.sub,
        operator.mul,
        operator.floordiv,
        operator.truediv,
        operator.mod,
        operator.neg,
        operator.pos,
        operator.lt,
        operator.le,
        operator.gt,
        operator.ge,
        operator.eq,
        operator.ne,
        len,
        int,
        float,
        bool,
    }
)

_SCALAR_AUGMENTED_BREAK_FUNCS = frozenset({operator.iadd, operator.isub})


def _node_may_mutate(node: Node) -> bool:
    if node.op not in ("call_function", "call_method"):
        return False
    target = node.target
    if target in _PURE_PYTHON_UNDERSCORE_OPS:
        return False
    name = (
        getattr(target, "_opname", None)
        or getattr(target, "__name__", None)
        or (target if isinstance(target, str) else "")
    )
    if not isinstance(name, str):
        return False
    base = name.split(".", 1)[0]
    if base == "batch_norm":
        return True
    return base.endswith("_") and not base.endswith("__")


def _node_is_hoistable_pure_break(
    node: Node,
    non_tensor_nodes: set[Node],
    scalar_nodes: set[Node],
) -> bool:
    """Whether ``node`` is a side-effect-free break (scalar index/arithmetic or
    zero-copy tensor slice) that can be scheduled ahead of independent pure
    tensor ops so subsequent compute merges into one compiled subgraph.
    """

    if node.op != "call_function" or node.kwargs:
        return False
    target = node.target
    if target in _HOISTABLE_PURE_BREAK_FUNCS:
        return True
    if target in _SCALAR_AUGMENTED_BREAK_FUNCS and len(node.args) == 2:
        lhs = node.args[0]
        if isinstance(lhs, (int, float)):
            return True
        if isinstance(lhs, Node) and lhs in scalar_nodes:
            return True
    return False


def _classify_break_nodes(graph: Graph) -> tuple[set[Node], list[str], set[Node]]:
    """Return ``(break_nodes, reasons, non_tensor_nodes)`` for ``graph``."""

    from .frame_frontend import _EffectMarker, _GraphBreakMarker, _OpaqueCall

    break_nodes: set[Node] = set()
    non_tensor_nodes: set[Node] = set()
    reasons: list[str] = []

    for node in graph.nodes:
        if node.op in ("placeholder", "output", "get_attr"):
            continue

        is_break = False
        reason: str | None = None

        if node.op == "call_function" and isinstance(node.target, _GraphBreakMarker):
            is_break = True
            reason = node.target.reason or "explicit graph_break()"
        elif node.op == "call_function" and isinstance(node.target, _OpaqueCall):
            if not getattr(node.target, "is_pure_leaf", False):
                is_break = True
                reason = f"opaque call {node.target!r}"
        elif node.op == "call_function" and isinstance(node.target, _EffectMarker):
            is_break = True
            reason = None  # side-effect marker only triggers split if real breaks exist
        elif node.op == "call_method" and node.target in _DOMAIN_LEAVING_METHODS:
            is_break = True
            reason = f"domain-leaving tensor method .{node.target}()"
        else:
            # Any node consuming a non-tensor value from an earlier break must
            # also run outside pure tensor subgraphs.
            depends_non_tensor = False

            def _check_dep(arg: Any) -> Any:
                nonlocal depends_non_tensor
                if isinstance(arg, Node) and arg in non_tensor_nodes:
                    depends_non_tensor = True
                return arg

            map_arg(node.args, _check_dep)
            map_arg(node.kwargs, _check_dep)
            if depends_non_tensor:
                is_break = True
                reason = f"depends on non-tensor value from graph break ({node.name})"

        if is_break:
            break_nodes.add(node)
            if reason is not None:
                reasons.append(reason)
            meta = node.meta or {}
            if node.op == "call_method" and node.target in _DOMAIN_LEAVING_METHODS:
                is_tensor_out = False
            elif node.op == "call_function" and isinstance(
                node.target, (_GraphBreakMarker, _EffectMarker)
            ):
                is_tensor_out = True
            elif node.op == "call_function" and node.target in (
                tensorplay.as_tensor,
                tensorplay.from_numpy,
                tensorplay.tensor,
            ):
                is_tensor_out = True
            elif (
                node.op == "call_function"
                and node.target is operator.getitem
                and len(node.args) == 2
                and isinstance(node.args[0], Node)
                and node.args[0] not in non_tensor_nodes
                and isinstance(node.args[1], slice)
            ):
                is_tensor_out = True
            elif "tp_sample_is_tensor" in meta:
                is_tensor_out = bool(meta["tp_sample_is_tensor"])
            elif "val" in meta and meta["val"] is not None:
                is_tensor_out = _is_tensor_like_sample(meta["val"])
            else:
                # Conservative: an untyped break result stays in break space
                # until a known Tensor producer restores the Tensor domain.
                is_tensor_out = False
            if not is_tensor_out:
                non_tensor_nodes.add(node)

    return break_nodes, reasons, non_tensor_nodes


def has_graph_breaks(graph_module: GraphModule) -> bool:
    """Return True if ``graph_module`` contains any real graph break."""

    _break_nodes, reasons, _non_tensor = _classify_break_nodes(graph_module.graph)
    return bool(reasons)


def graph_break_reasons(graph_module: GraphModule) -> list[str]:
    """Return human-readable reasons for all graph breaks in ``graph_module``."""

    _break_nodes, reasons, _non_tensor = _classify_break_nodes(graph_module.graph)
    return reasons


@dataclass
class _SubgraphPlan:
    nodes: list[Node]
    inputs: list[Node] = field(default_factory=list)
    outputs: list[Node] = field(default_factory=list)
    graph_module: GraphModule | None = None


@dataclass
class _BreakPlan:
    node: Node
    inputs: list[Node] = field(default_factory=list)


@dataclass
class _EffectPlan:
    node: Node
    action_index: int
    action: Any
    inputs: list[Node] = field(default_factory=list)


def _direct_node_inputs(node: Node) -> list[Node]:
    seen: set[Node] = set()
    ordered: list[Node] = []

    def _visit(arg: Any) -> Any:
        if isinstance(arg, Node) and arg not in seen:
            seen.add(arg)
            ordered.append(arg)
        return arg

    map_arg(node.args, _visit)
    map_arg(node.kwargs, _visit)
    return ordered


def _collect_plan_steps(
    graph_module: GraphModule,
) -> tuple[list[Node], list[_SubgraphPlan | _BreakPlan | _EffectPlan], Node]:
    """Partition ``graph_module`` into pure subgraph plans, breaks, and effects."""

    from .frame_frontend import _EffectMarker

    graph = graph_module.graph
    break_nodes, _reasons, non_tensor_nodes = _classify_break_nodes(graph)
    actions = graph_module.meta.get("frame_actions") or []

    placeholders: list[Node] = []
    output_node: Node | None = None
    steps: list[_SubgraphPlan | _BreakPlan | _EffectPlan] = []
    pending_pure: list[Node] = []
    pending_pure_set: set[Node] = set()
    pending_has_mutation = False
    scalar_nodes: set[Node] = set()
    get_attr_nodes: dict[Node, Node] = {}

    def flush_pure() -> None:
        nonlocal pending_pure, pending_pure_set, pending_has_mutation
        # Only emit a subgraph if it contains real compute (not solely get_attr)
        if any(not _node_is_pure_get_attr(n) for n in pending_pure):
            steps.append(_SubgraphPlan(nodes=list(pending_pure)))
        pending_pure = []
        pending_pure_set = set()
        pending_has_mutation = False

    for node in graph.nodes:
        if node.op == "placeholder":
            placeholders.append(node)
        elif node.op == "output":
            output_node = node
        elif node.op == "get_attr":
            get_attr_nodes[node] = node
            # get_attr nodes are cloned lazily into whichever subgraph/break needs them
        elif node in break_nodes:
            deps = _direct_node_inputs(node)
            is_effect = node.op == "call_function" and isinstance(node.target, _EffectMarker)
            can_hoist = (
                bool(pending_pure)
                and not pending_has_mutation
                and not is_effect
                and _node_is_hoistable_pure_break(node, non_tensor_nodes, scalar_nodes)
                and all(d not in pending_pure_set for d in deps)
            )
            if not can_hoist:
                flush_pure()
            if is_effect:
                idx = node.target.action_index
                action = actions[idx] if 0 <= idx < len(actions) else node.target.action
                steps.append(
                    _EffectPlan(
                        node=node,
                        action_index=idx,
                        action=action,
                        inputs=deps,
                    )
                )
            else:
                steps.append(_BreakPlan(node=node, inputs=deps))
                if (
                    node in non_tensor_nodes
                    and node.op == "call_function"
                    and node.target in (_HOISTABLE_PURE_BREAK_FUNCS | _SCALAR_AUGMENTED_BREAK_FUNCS)
                ):
                    scalar_nodes.add(node)
        else:
            pending_pure.append(node)
            pending_pure_set.add(node)
            if not pending_has_mutation and _node_may_mutate(node):
                pending_has_mutation = True

    flush_pure()
    if output_node is None:
        raise RuntimeError("cannot split graph without an output node")

    # Backward liveness across steps + final output_node
    live: set[Node] = set(_direct_node_inputs(output_node))
    live_after: list[set[Node]] = [set() for _ in steps]

    for i in range(len(steps) - 1, -1, -1):
        live_after[i] = set(live)
        step = steps[i]
        if isinstance(step, _SubgraphPlan):
            defined = set(step.nodes)
            step_inputs: list[Node] = []
            seen_in: set[Node] = set()
            for n in step.nodes:
                for dep in _direct_node_inputs(n):
                    if dep not in defined and dep not in get_attr_nodes and dep not in seen_in:
                        seen_in.add(dep)
                        step_inputs.append(dep)
            step.inputs = step_inputs
            step.outputs = [n for n in step.nodes if n in live_after[i]]
            live = (live - defined) | set(step.inputs)
        elif isinstance(step, _BreakPlan):
            live.discard(step.node)
            for dep in step.inputs:
                if dep not in get_attr_nodes:
                    live.add(dep)
        elif isinstance(step, _EffectPlan):
            live.discard(step.node)
            for dep in step.inputs:
                if dep not in get_attr_nodes:
                    live.add(dep)

    # Filter out dead subgraphs (no live outputs) and build standalone GraphModules
    final_steps: list[_SubgraphPlan | _BreakPlan | _EffectPlan] = []
    for step in steps:
        if isinstance(step, _SubgraphPlan):
            if not step.outputs:
                continue
            step.graph_module = _build_subgraph_module(
                graph_module.root, step.inputs, step.nodes, step.outputs, get_attr_nodes
            )
        final_steps.append(step)

    return placeholders, final_steps, output_node


def _build_subgraph_module(
    root: Any,
    inputs: list[Node],
    nodes: list[Node],
    outputs: list[Node],
    get_attr_nodes: dict[Node, Node],
) -> GraphModule:
    """Materialize a pure tensor segment as a standalone :class:`GraphModule`."""

    sub_graph = Graph()
    env: dict[Node, Node] = {}

    for idx, inp in enumerate(inputs):
        ph_name = f"seg_in_{idx}"
        ph = sub_graph.placeholder(ph_name)
        if inp.meta:
            ph.meta = dict(inp.meta)
        env[inp] = ph

    # Lazily clone any get_attr dependencies used by nodes in this segment
    cloned_attrs: set[Node] = set()
    for n in nodes:
        for dep in _direct_node_inputs(n):
            if dep in get_attr_nodes and dep not in cloned_attrs:
                cloned_attrs.add(dep)
                ga = sub_graph.get_attr(dep.target, name=dep.name)
                if dep.meta:
                    ga.meta = dict(dep.meta)
                env[dep] = ga

    for n in nodes:
        new_node = sub_graph.node_copy(n, lambda arg: env.get(arg, arg))
        if n.meta:
            new_node.meta = dict(n.meta)
        env[n] = new_node

    if len(outputs) == 1:
        sub_graph.output(env[outputs[0]])
    else:
        sub_graph.output(tuple(env[out] for out in outputs))

    sub_graph.lint()
    return GraphModule(root, sub_graph)


def _eval_node_from_env(node: Node, root: Any, env: dict[Node, Any]) -> Any:
    """Evaluate a single graph node directly against concrete values in ``env``."""

    def resolve(arg: Any) -> Any:
        if isinstance(arg, Node):
            if arg.op == "get_attr" and arg not in env:
                return _fetch_attr(root, arg.target)
            return env[arg]
        return arg

    args = map_arg(node.args, resolve)
    kwargs = map_arg(node.kwargs, resolve)

    if node.op == "call_function":
        return node.target(*args, **kwargs)
    if node.op == "call_method":
        self_obj, *rest = args
        return getattr(self_obj, node.target)(*rest, **kwargs)
    if node.op == "call_module":
        submod = _fetch_attr(root, node.target)
        return submod(*args, **kwargs)
    if node.op == "get_attr":
        return _fetch_attr(root, node.target)
    raise RuntimeError(f"unsupported break node op: {node.op!r}")


def _fetch_attr(root: Any, target: str) -> Any:
    cur = root
    for atom in target.split("."):
        cur = getattr(cur, atom)
    return cur


def _seg_input_sig(seg_args: list[Any]) -> tuple[Any, ...]:
    sig: list[Any] = []
    for arg in seg_args:
        if isinstance(arg, tensorplay.Tensor):
            sig.append((tuple(arg.shape), arg.dtype, arg.device, arg.requires_grad))
        else:
            sig.append((type(arg), arg))
    return tuple(sig)


class _CompiledSubgraphStep:
    __slots__ = (
        "compiled",
        "graph_module",
        "in_slots",
        "out_slots",
        "single_out",
        "free_slots",
        "is_dynamic",
        "last_sig",
        "shape_cache",
        "dynamic_compiled",
        "dynamic_failed",
        "compiler_fn",
        "backend_kwargs",
        "adapt_backend_fn",
    )

    def __init__(
        self,
        compiled: Callable[..., Any],
        graph_module: GraphModule,
        in_slots: tuple[int, ...],
        out_slots: tuple[int, ...],
        free_slots: tuple[int, ...],
        *,
        initial_sig: tuple[Any, ...] = (),
        compiler_fn: Callable[..., Any] | None = None,
        backend_kwargs: dict[str, Any] | None = None,
        adapt_backend_fn: Callable[..., Callable[..., Any]] | None = None,
    ) -> None:
        self.compiled = compiled
        self.graph_module = graph_module
        self.in_slots = in_slots
        self.out_slots = out_slots
        self.single_out = len(out_slots) == 1
        self.free_slots = free_slots
        self.is_dynamic = bool((backend_kwargs or {}).get("dynamic"))
        self.last_sig = initial_sig
        self.shape_cache: dict[tuple[Any, ...], Callable[..., Any]] = {
            initial_sig: compiled
        }
        self.dynamic_compiled: Callable[..., Any] | None = (
            compiled if self.is_dynamic else None
        )
        self.dynamic_failed = False
        self.compiler_fn = compiler_fn
        self.backend_kwargs = dict(backend_kwargs or {})
        self.adapt_backend_fn = adapt_backend_fn

    def _compile_variant(self, seg_args: list[Any], *, dynamic: bool) -> Callable[..., Any]:
        assert self.compiler_fn is not None and self.adapt_backend_fn is not None
        kw = dict(self.backend_kwargs)
        kw["dynamic"] = dynamic
        sub_gm = self.graph_module
        advisory_device = next(
            (v.device for v in seg_args if isinstance(v, tensorplay.Tensor)),
            None,
        )
        devices = sorted(
            {
                v.device.index or 0
                for v in seg_args
                if isinstance(v, tensorplay.Tensor) and v.device.type == "cuda"
            }
        )
        from .passes.shape_prop import ShapeProp
        from tensorplay._subclasses import FakeTensorMode
        from tensorplay.compiler._core.api import (
            _compiler_context,
            _preserve_input_values,
            _preserve_module_state,
        )

        # Tracing and lowering execute the subgraph on sample inputs; preserve
        # module buffers, input tensors, and RNG state so runtime recompilation
        # never leaks mutations or double-applies in-place updates.
        with (
            _compiler_context(),
            _preserve_module_state(sub_gm.root),
            _preserve_input_values(*seg_args),
            tensorplay.random.fork_rng(devices=devices),
        ):
            try:
                with tensorplay.no_grad():
                    ShapeProp(seg_args, FakeTensorMode(advisory_device))(sub_gm)
            except Exception:
                try:
                    with tensorplay.no_grad():
                        ShapeProp(seg_args)(sub_gm)
                except Exception:
                    pass
            adapted = self.adapt_backend_fn(
                self.compiler_fn,
                tuple(seg_args),
                {},
                sub_gm,
                kw,
            )
            return adapted(sub_gm, seg_args, **kw)

    def run(self, seg_args: list[Any]) -> Any:
        if self.is_dynamic:
            try:
                return self.compiled(*seg_args)
            except AssertionError:
                pass
            except RuntimeError as exc:
                if "compiled shape constraints do not hold" not in str(exc):
                    raise
            return self.graph_module(*seg_args)

        sig = _seg_input_sig(seg_args)
        if sig == self.last_sig:
            return self.compiled(*seg_args)
        cached = self.shape_cache.get(sig)
        if cached is not None:
            return cached(*seg_args)
        if self.dynamic_compiled is not None:
            guard = getattr(self.dynamic_compiled, "_tensorplay_guard", None)
            if guard is None or guard(*seg_args):
                try:
                    return self.dynamic_compiled(*seg_args)
                except AssertionError:
                    pass
            return self.graph_module(*seg_args)
        if (
            not self.dynamic_failed
            and self.compiler_fn is not None
            and getattr(self.compiler_fn, "supports_symbolic_shapes", False)
            and self.adapt_backend_fn is not None
        ):
            try:
                dyn = self._compile_variant(seg_args, dynamic=True)
                self.dynamic_compiled = dyn
                self.compiled = dyn
                self.is_dynamic = True
                return dyn(*seg_args)
            except Exception:
                self.dynamic_failed = True
        if (
            len(self.shape_cache) < 8
            and self.compiler_fn is not None
            and self.adapt_backend_fn is not None
        ):
            try:
                variant = self._compile_variant(seg_args, dynamic=False)
                self.shape_cache[sig] = variant
                return variant(*seg_args)
            except Exception:
                pass
        return self.graph_module(*seg_args)


class _InlineGateMismatch(Exception):
    """Raised when an inline control-flow gate disagrees with the specialization."""


_PURE_ALLOC_TARGETS = frozenset(
    {
        "zeros",
        "zeros_like",
        "ones",
        "ones_like",
        "empty",
        "empty_like",
        "empty_strided",
        "full",
        "full_like",
        "new_zeros",
        "new_empty",
        "new_ones",
        "new_full",
        "clone",
        "cat",
        "stack",
        "arange",
        "linspace",
    }
)


_PURE_PYTHON_UNDERSCORE_OPS = frozenset(
    {
        operator.and_,
        operator.or_,
        operator.not_,
        operator.is_,
        operator.is_not,
    }
)


def _collect_rollback_attrs(
    graph_module: GraphModule,
    plan_steps: list[Any],
) -> tuple[str, ...] | None:
    """Return dotted attribute names of restorable module buffers mutated by
    ``graph_module``, or ``None`` if any non-restorable external side effect
    exists (Python effects, input-tensor mutations, or large/grad tensors).

    When all external mutations target small non-differentiable module buffers
    (e.g., running statistics or routing load-balancing biases), aborting
    mid-graph on an inline gate mismatch can restore those buffers to their
    pre-call values before re-dispatching, avoiding a redundant full-graph
    guard replay on every steady-state call.
    """

    for step in plan_steps:
        if isinstance(step, _EffectPlan):
            return None

    rollback: list[str] = []
    seen: set[str] = set()

    def _record_target(dst: Any) -> bool:
        if (
            not isinstance(dst, Node)
            or dst.op != "get_attr"
            or not isinstance(dst.target, str)
        ):
            return False
        if dst.target not in seen:
            try:
                val = _fetch_attr(graph_module.root, dst.target)
            except Exception:
                return False
            is_sparse = getattr(val, "is_sparse", False)
            if callable(is_sparse):
                is_sparse = is_sparse()
            is_nested = getattr(val, "is_nested", False)
            if callable(is_nested):
                is_nested = is_nested()
            if (
                not isinstance(val, tensorplay.Tensor)
                or val.requires_grad
                or bool(is_sparse)
                or bool(is_nested)
                or val.numel() > 1_048_576
            ):
                return False
            seen.add(dst.target)
            rollback.append(dst.target)
        return True

    for node in graph_module.graph.nodes:
        if node.op not in ("call_function", "call_method"):
            continue
        target = node.target
        name = (
            getattr(target, "_opname", None)
            or getattr(target, "__name__", None)
            or (target if isinstance(target, str) else "")
        )
        if not isinstance(name, str):
            continue
        base_name = name.split(".", 1)[0]
        if base_name == "batch_norm":
            training = node.args[5] if len(node.args) > 5 else node.kwargs.get("training", False)
            rm = node.args[3] if len(node.args) > 3 else node.kwargs.get("running_mean", None)
            rv = node.args[4] if len(node.args) > 4 else node.kwargs.get("running_var", None)
            if training is not False:
                if rm is not None and not _record_target(rm):
                    return None
                if rv is not None and not _record_target(rv):
                    return None
            continue
        if base_name.endswith("_") and not base_name.endswith("__"):
            if target in _PURE_PYTHON_UNDERSCORE_OPS:
                continue
            if not node.args or not isinstance(node.args[0], Node):
                return None
            dst = node.args[0]
            if dst.op == "call_function":
                dst_name = (
                    getattr(dst.target, "_opname", None)
                    or getattr(dst.target, "__name__", None)
                    or ""
                )
                if str(dst_name).split(".", 1)[0] in _PURE_ALLOC_TARGETS:
                    continue
            if not _record_target(dst):
                return None
    return tuple(rollback)


def _has_external_mutation(
    graph_module: GraphModule,
    plan_steps: list[Any],
) -> bool:
    """Return True if aborting execution mid-graph could leave observable mutations."""

    attrs = _collect_rollback_attrs(graph_module, plan_steps)
    return attrs is None or bool(attrs)


class _CompiledBreakStep:
    __slots__ = (
        "node",
        "root",
        "is_noop",
        "op",
        "target",
        "args_template",
        "kwargs_template",
        "flat_args",
        "no_kwargs",
        "bound_module",
        "out_slot",
        "free_slots",
        "has_first_call_output",
        "first_call_output",
    )

    def __init__(
        self,
        node: Node,
        root: Any,
        is_noop: bool,
        args_template: Any,
        kwargs_template: Any,
        out_slot: int,
        free_slots: tuple[int, ...],
        *,
        has_first_call_output: bool = False,
        first_call_output: Any = None,
    ) -> None:
        self.node = node
        self.root = root
        self.is_noop = is_noop
        self.op = node.op
        self.target = node.target
        self.args_template = args_template
        self.kwargs_template = kwargs_template
        self.no_kwargs = not kwargs_template
        # Pre-resolve flat arg tuples (including flat slice objects) so common
        # break steps avoid recursive template traversal and dotted Module walks.
        def _flatten_item(x: Any) -> Any:
            if isinstance(x, _AttrRef):
                return _make_fast_attr(root, x.target)
            if isinstance(x, slice) and not any(
                isinstance(p, (tuple, list, dict, slice))
                for p in (x.start, x.stop, x.step)
            ):
                return _SliceRef(
                    _make_fast_attr(root, x.start.target) if isinstance(x.start, _AttrRef) else x.start,
                    _make_fast_attr(root, x.stop.target) if isinstance(x.stop, _AttrRef) else x.stop,
                    _make_fast_attr(root, x.step.target) if isinstance(x.step, _AttrRef) else x.step,
                )
            return x

        if isinstance(args_template, tuple) and all(
            not isinstance(x, (tuple, list, dict))
            and (
                not isinstance(x, slice)
                or not any(
                    isinstance(p, (tuple, list, dict, slice))
                    for p in (x.start, x.stop, x.step)
                )
            )
            for x in args_template
        ):
            self.flat_args = tuple(_flatten_item(x) for x in args_template)
        else:
            self.flat_args = None
        self.bound_module = (
            _make_fast_attr(root, node.target)
            if node.op == "call_module" and isinstance(node.target, str)
            else None
        )
        self.out_slot = out_slot
        self.free_slots = free_slots
        self.has_first_call_output = has_first_call_output
        self.first_call_output = first_call_output


class _CompiledEffectStep:
    __slots__ = ("action", "node_to_slot", "free_slots")

    def __init__(
        self,
        action: Any,
        node_to_slot: dict[Node, int],
        free_slots: tuple[int, ...],
    ) -> None:
        self.action = action
        self.node_to_slot = node_to_slot
        self.free_slots = free_slots


class _SlotRef:
    __slots__ = ("slot",)

    def __init__(self, slot: int) -> None:
        self.slot = slot


class _AttrRef:
    __slots__ = ("target",)

    def __init__(self, target: str) -> None:
        self.target = target


class _FastAttrRef:
    __slots__ = ("owner", "attr")

    def __init__(self, owner: Any, attr: str) -> None:
        self.owner = owner
        self.attr = attr


class _SliceRef:
    __slots__ = ("start", "stop", "step")

    def __init__(self, start: Any, stop: Any, step: Any) -> None:
        self.start = start
        self.stop = stop
        self.step = step


def _make_fast_attr(root: Any, target: str) -> Any:
    parts = target.split(".")
    owner = root
    for part in parts[:-1]:
        try:
            owner = getattr(owner, part)
        except Exception:
            return _AttrRef(target)
    return _FastAttrRef(owner, parts[-1])


class _MiniCallExpr:
    __slots__ = ("op", "target", "args_tmpl", "kwargs_tmpl")

    def __init__(self, op: str, target: Any, args_tmpl: Any, kwargs_tmpl: Any) -> None:
        self.op = op
        self.target = target
        self.args_tmpl = args_tmpl
        self.kwargs_tmpl = kwargs_tmpl


_PURE_INLINE_GATE_FUNCS = frozenset(
    {
        len,
        int,
        float,
        bool,
        abs,
        min,
        max,
        getattr,
        operator.add,
        operator.sub,
        operator.mul,
        operator.floordiv,
        operator.truediv,
        operator.mod,
        operator.neg,
        operator.pos,
        operator.eq,
        operator.ne,
        operator.lt,
        operator.le,
        operator.gt,
        operator.ge,
        operator.not_,
        operator.and_,
        operator.or_,
        operator.getitem,
    }
)


def _is_pure_inline_gate_op(node: Node) -> bool:
    if node.op == "call_function":
        if node.target in _PURE_INLINE_GATE_FUNCS:
            return True
        name = getattr(node.target, "_opname", None) or getattr(node.target, "__name__", "")
        return str(name).split(".", 1)[0] in ("sym_size", "sym_stride", "sym_numel")
    if node.op == "call_method":
        return node.target in ("size", "dim", "numel", "stride")
    return False


def _eval_inline_expr(tmpl: Any, slots: list[Any], root: Any) -> Any:
    t = type(tmpl)
    if t is _SlotRef:
        return slots[tmpl.slot]
    if t is _MiniCallExpr:
        g_args = _eval_inline_expr(tmpl.args_tmpl, slots, root)
        if tmpl.kwargs_tmpl:
            g_kwargs = _eval_inline_expr(tmpl.kwargs_tmpl, slots, root)
            if tmpl.op == "call_function":
                return tmpl.target(*g_args, **g_kwargs)
            return getattr(g_args[0], tmpl.target)(*g_args[1:], **g_kwargs)
        if tmpl.op == "call_function":
            return tmpl.target(*g_args)
        return getattr(g_args[0], tmpl.target)(*g_args[1:])
    if t is _AttrRef:
        return _fetch_attr(root, tmpl.target)
    if t is tuple:
        return tuple(_eval_inline_expr(x, slots, root) for x in tmpl)
    if t is list:
        return [_eval_inline_expr(x, slots, root) for x in tmpl]
    if t is dict:
        return {k: _eval_inline_expr(v, slots, root) for k, v in tmpl.items()}
    if t is slice:
        return slice(
            _eval_inline_expr(tmpl.start, slots, root),
            _eval_inline_expr(tmpl.stop, slots, root),
            _eval_inline_expr(tmpl.step, slots, root),
        )
    return tmpl


def _resolve_flat_item(item: Any, slots: list[Any], root: Any) -> Any:
    t = type(item)
    if t is _SlotRef:
        return slots[item.slot]
    if t is _FastAttrRef:
        return getattr(item.owner, item.attr)
    if t is _AttrRef:
        return _fetch_attr(root, item.target)
    return item


def _resolve_flat_args(flat_args: tuple[Any, ...], slots: list[Any], root: Any) -> list[Any]:
    out: list[Any] = []
    for item in flat_args:
        t = type(item)
        if t is _SlotRef:
            out.append(slots[item.slot])
        elif t is _FastAttrRef:
            out.append(getattr(item.owner, item.attr))
        elif t is _SliceRef:
            out.append(
                slice(
                    _resolve_flat_item(item.start, slots, root),
                    _resolve_flat_item(item.stop, slots, root),
                    _resolve_flat_item(item.step, slots, root),
                )
            )
        elif t is _AttrRef:
            out.append(_fetch_attr(root, item.target))
        else:
            out.append(item)
    return out


def _templatize(arg: Any, node_to_slot: dict[Node, int]) -> Any:
    if isinstance(arg, Node):
        if arg.op == "get_attr" and arg not in node_to_slot:
            return _AttrRef(arg.target)
        return _SlotRef(node_to_slot[arg])
    if isinstance(arg, tuple):
        return tuple(_templatize(x, node_to_slot) for x in arg)
    if isinstance(arg, list):
        return [_templatize(x, node_to_slot) for x in arg]
    if isinstance(arg, dict):
        return {k: _templatize(v, node_to_slot) for k, v in arg.items()}
    if isinstance(arg, slice):
        return slice(
            _templatize(arg.start, node_to_slot),
            _templatize(arg.stop, node_to_slot),
            _templatize(arg.step, node_to_slot),
        )
    return arg


def _resolve_template(tmpl: Any, slots: list[Any], root: Any) -> Any:
    if isinstance(tmpl, _SlotRef):
        return slots[tmpl.slot]
    if isinstance(tmpl, _AttrRef):
        return _fetch_attr(root, tmpl.target)
    if isinstance(tmpl, tuple):
        return tuple(_resolve_template(x, slots, root) for x in tmpl)
    if isinstance(tmpl, list):
        return [_resolve_template(x, slots, root) for x in tmpl]
    if isinstance(tmpl, dict):
        return {k: _resolve_template(v, slots, root) for k, v in tmpl.items()}
    if isinstance(tmpl, slice):
        return slice(
            _resolve_template(tmpl.start, slots, root),
            _resolve_template(tmpl.stop, slots, root),
            _resolve_template(tmpl.step, slots, root),
        )
    return tmpl


def _resolve_action_spec_slots(spec: Any, slots: list[Any], node_to_slot: dict[Node, int]) -> Any:
    from .frame_frontend import _Const, _NodeRef, _ObjectRef

    if isinstance(spec, (_Const, _ObjectRef)):
        return spec.value
    if isinstance(spec, _NodeRef):
        return slots[node_to_slot[spec.node]]
    kind = spec[0]
    if kind == "tuple":
        return tuple(_resolve_action_spec_slots(x, slots, node_to_slot) for x in spec[1])
    if kind == "list":
        return [_resolve_action_spec_slots(x, slots, node_to_slot) for x in spec[1]]
    if kind == "dict":
        return {
            _resolve_action_spec_slots(k, slots, node_to_slot): _resolve_action_spec_slots(
                v, slots, node_to_slot
            )
            for k, v in spec[1]
        }
    if kind == "slice":
        return slice(
            _resolve_action_spec_slots(spec[1], slots, node_to_slot),
            _resolve_action_spec_slots(spec[2], slots, node_to_slot),
            _resolve_action_spec_slots(spec[3], slots, node_to_slot),
        )
    raise RuntimeError(f"unknown action spec kind: {kind!r}")


class SegmentedGraphRunner:
    """Fast flat-slot executor for a break-partitioned multi-subgraph program."""

    def __init__(
        self,
        *,
        signature: inspect.Signature,
        placeholder_names: tuple[str, ...],
        num_slots: int,
        steps: list[_CompiledSubgraphStep | _CompiledBreakStep | _CompiledEffectStep],
        output_template: Any,
        root: Any,
        break_reasons: list[str],
        inline_gates: dict[int, tuple[tuple[Any, ...], ...]] | None = None,
        inline_gate_verified: bool = False,
        rollback_attrs: tuple[str, ...] = (),
    ) -> None:
        self._signature = signature
        self._placeholder_names = placeholder_names
        self._num_slots = num_slots
        self._steps = tuple(steps)
        self._output_template = output_template
        self._root = root
        self._first_call = True
        self._n_placeholders = len(placeholder_names)
        self.break_reasons = tuple(break_reasons)
        self.subgraphs = tuple(
            s for s in steps if isinstance(s, _CompiledSubgraphStep)
        )
        self.break_count = sum(
            1 for s in steps if isinstance(s, _CompiledBreakStep)
        )
        self._tensorplay_segmented = True
        self._inline_gates = inline_gates or {}
        self._inline_gate_verified = inline_gate_verified
        self._rollback_refs = (
            tuple(_make_fast_attr(root, target) for target in rollback_attrs)
            if (inline_gate_verified and rollback_attrs)
            else ()
        )

    def _check_inline_gates(
        self,
        step_idx: int,
        slots: list[Any],
        root: Any,
    ) -> None:
        checks = self._inline_gates.get(step_idx)
        if not checks:
            return
        from .tracer import gate_outcome

        for op, target, args_tmpl, kwargs_tmpl, kind, expected in checks:
            if op is None:
                val = slots[target]
            elif op == "call_function":
                g_args = _eval_inline_expr(args_tmpl, slots, root)
                if kwargs_tmpl:
                    g_kwargs = _eval_inline_expr(kwargs_tmpl, slots, root)
                    val = target(*g_args, **g_kwargs)
                else:
                    val = target(*g_args)
            elif op == "call_method":
                g_args = _eval_inline_expr(args_tmpl, slots, root)
                if kwargs_tmpl:
                    g_kwargs = _eval_inline_expr(kwargs_tmpl, slots, root)
                    val = getattr(g_args[0], target)(*g_args[1:], **g_kwargs)
                else:
                    val = getattr(g_args[0], target)(*g_args[1:])
            else:
                raise _InlineGateMismatch()
            if gate_outcome(kind, val) != expected:
                raise _InlineGateMismatch()

    def __call__(self, *args: Any, **kwargs: Any) -> Any:
        slots: list[Any] = [None] * self._num_slots
        if not kwargs and len(args) == self._n_placeholders:
            for i in range(self._n_placeholders):
                slots[i] = args[i]
        else:
            bound = self._signature.bind(*args, **kwargs)
            bound.apply_defaults()
            for i, name in enumerate(self._placeholder_names):
                slots[i] = bound.arguments[name]

        first = self._first_call
        if first:
            self._first_call = False

        root = self._root
        has_inline_gates = bool(self._inline_gates)
        rollback_snaps: list[tuple[Any, Any, int]] | None = None
        if has_inline_gates and self._rollback_refs:
            with tensorplay.no_grad():
                rollback_snaps = []
                for ref in self._rollback_refs:
                    buf = (
                        getattr(ref.owner, ref.attr)
                        if isinstance(ref, _FastAttrRef)
                        else _fetch_attr(root, ref.target)
                    )
                    if isinstance(buf, tensorplay.Tensor):
                        rollback_snaps.append(
                            (buf, buf.detach().clone(), getattr(buf, "_version", -1))
                        )

        try:
            if has_inline_gates and -1 in self._inline_gates:
                self._check_inline_gates(-1, slots, root)

            for step_idx, step in enumerate(self._steps):
                if isinstance(step, _CompiledSubgraphStep):
                    seg_args = [slots[i] for i in step.in_slots]
                    res = step.run(seg_args)
                    if step.single_out:
                        slots[step.out_slots[0]] = res
                    else:
                        for idx, s in enumerate(step.out_slots):
                            slots[s] = res[idx]
                    if has_inline_gates and step_idx in self._inline_gates:
                        self._check_inline_gates(step_idx, slots, root)
                    for fs in step.free_slots:
                        slots[fs] = None
                elif isinstance(step, _CompiledBreakStep):
                    if not step.is_noop:
                        if first and step.has_first_call_output:
                            val = step.first_call_output
                            step.first_call_output = None
                            step.has_first_call_output = False
                        else:
                            if step.flat_args is not None:
                                b_args = _resolve_flat_args(step.flat_args, slots, root)
                            else:
                                b_args = _resolve_template(step.args_template, slots, root)
                            if step.no_kwargs:
                                if step.op == "call_function":
                                    val = step.target(*b_args)
                                elif step.op == "call_method":
                                    val = getattr(b_args[0], step.target)(*b_args[1:])
                                elif step.op == "call_module":
                                    mod = (
                                        getattr(step.bound_module.owner, step.bound_module.attr)
                                        if isinstance(step.bound_module, _FastAttrRef)
                                        else _fetch_attr(root, step.target)
                                    )
                                    val = mod(*b_args)
                                else:
                                    val = None
                            else:
                                b_kwargs = _resolve_template(step.kwargs_template, slots, root)
                                if step.op == "call_function":
                                    val = step.target(*b_args, **b_kwargs)
                                elif step.op == "call_method":
                                    val = getattr(b_args[0], step.target)(*b_args[1:], **b_kwargs)
                                elif step.op == "call_module":
                                    mod = (
                                        getattr(step.bound_module.owner, step.bound_module.attr)
                                        if isinstance(step.bound_module, _FastAttrRef)
                                        else _fetch_attr(root, step.target)
                                    )
                                    val = mod(*b_args, **b_kwargs)
                                else:
                                    val = None
                        if step.out_slot >= 0:
                            slots[step.out_slot] = val
                    if has_inline_gates and step_idx in self._inline_gates:
                        self._check_inline_gates(step_idx, slots, root)
                    for fs in step.free_slots:
                        slots[fs] = None
                else:
                    # _CompiledEffectStep
                    action = step.action
                    if not (first and action.executed):
                        a_args = _resolve_action_spec_slots(
                            action.args_spec, slots, step.node_to_slot
                        )
                        a_kwargs = _resolve_action_spec_slots(
                            action.kwargs_spec, slots, step.node_to_slot
                        )
                        action.target(*a_args, **a_kwargs)
                    if has_inline_gates and step_idx in self._inline_gates:
                        self._check_inline_gates(step_idx, slots, root)
                    for fs in step.free_slots:
                        slots[fs] = None
        except _InlineGateMismatch:
            if rollback_snaps:
                with tensorplay.no_grad():
                    for buf, snap, orig_ver in rollback_snaps:
                        if getattr(buf, "_version", None) != orig_ver:
                            buf.copy_(snap)
            raise

        return _resolve_template(self._output_template, slots, root)


def compile_segmented_graph(
    graph_module: GraphModule,
    backend_inputs: list[Any],
    *,
    compiler_fn: Callable[..., Any],
    backend_kwargs: dict[str, Any],
    adapt_backend_fn: Callable[..., Callable[..., Any]],
    model: Any = None,
) -> SegmentedGraphRunner:
    """Split ``graph_module`` on breaks and compile every pure segment independently."""

    from .frame_frontend import _GraphBreakMarker
    from .passes.shape_prop import ShapeProp
    from tensorplay._subclasses import FakeTensorMode

    placeholders, plan_steps, output_node = _collect_plan_steps(graph_module)
    reasons = graph_break_reasons(graph_module)

    # Assign flat runtime slots to every placeholder and step output
    node_to_slot: dict[Node, int] = {}
    for ph in placeholders:
        node_to_slot[ph] = len(node_to_slot)

    for step in plan_steps:
        if isinstance(step, _SubgraphPlan):
            for out_n in step.outputs:
                if out_n not in node_to_slot:
                    node_to_slot[out_n] = len(node_to_slot)
        elif isinstance(step, _BreakPlan):
            if step.node.users and step.node not in node_to_slot:
                node_to_slot[step.node] = len(node_to_slot)

    num_slots = len(node_to_slot)

    # Compute last-use step index per slot so dead tensors are freed promptly
    last_use: dict[int, int] = {}

    def mark_use(node: Node, step_idx: int) -> None:
        if node in node_to_slot:
            slot = node_to_slot[node]
            if step_idx > last_use.get(slot, -1):
                last_use[slot] = step_idx

    # Map each slot to the step index that defines it (-1 for placeholders).
    slot_def_step: dict[int, int] = {node_to_slot[ph]: -1 for ph in placeholders}
    for idx, step in enumerate(plan_steps):
        if isinstance(step, _SubgraphPlan):
            for out_n in step.outputs:
                slot_def_step.setdefault(node_to_slot[out_n], idx)
        elif isinstance(step, _BreakPlan):
            if step.node in node_to_slot:
                slot_def_step.setdefault(node_to_slot[step.node], idx)

    for idx, step in enumerate(plan_steps):
        if isinstance(step, (_SubgraphPlan, _BreakPlan, _EffectPlan)):
            for dep in step.inputs:
                mark_use(dep, idx)
    output_sentinel = len(plan_steps)
    for dep in _direct_node_inputs(output_node):
        mark_use(dep, output_sentinel)

    # Attempt to attach control-flow guard checks inline at the step where each
    # gate's inputs are already computed, avoiding a full duplicate replay of
    # the model before execution when the graph has no external mutations.
    inline_gates_list: dict[int, list[tuple[Any, ...]]] = {}
    inline_gate_verified = False
    guard_replay = graph_module.meta.get("guard_replay")
    rollback_attrs = (
        _collect_rollback_attrs(graph_module, plan_steps)
        if guard_replay is not None
        else None
    )
    if guard_replay is not None and rollback_attrs is not None:
        mini_graph = guard_replay.get("graph")
        gates = guard_replay.get("gates") or ()
        expected_vals = guard_replay.get("values") or ()
        symbolic_gates = set(guard_replay.get("symbolic") or ())
        if mini_graph is not None and len(gates) == len(expected_vals):
            mini_by_name = {n.name: n for n in mini_graph.nodes}
            gm_by_name = {n.name: n for n in graph_module.graph.nodes}
            all_attached = True
            pending_uses: list[tuple[Node, int]] = []
            for (g_name, kind), expected in zip(gates, expected_vals):
                if kind in ("int", "float", "index") and g_name in symbolic_gates:
                    continue
                gm_node = gm_by_name.get(g_name)
                if gm_node is not None and gm_node in node_to_slot:
                    slot = node_to_slot[gm_node]
                    def_idx = slot_def_step.get(slot, -1)
                    inline_gates_list.setdefault(def_idx, []).append(
                        (None, slot, None, None, kind, expected)
                    )
                    pending_uses.append((gm_node, def_idx))
                    continue
                mini_node = mini_by_name.get(g_name)
                if (
                    mini_node is None
                    or mini_node.op not in ("call_function", "call_method")
                ):
                    all_attached = False
                    break
                dep_nodes: list[Node] = []
                dep_ok = True

                def _map_mini_arg(arg: Any, depth: int = 0) -> Any:
                    nonlocal dep_ok
                    if not dep_ok or depth > 8:
                        dep_ok = False
                        return arg
                    if isinstance(arg, Node):
                        orig_n = gm_by_name.get(arg.name)
                        if orig_n is not None and orig_n in node_to_slot:
                            dep_nodes.append(orig_n)
                            return _SlotRef(node_to_slot[orig_n])
                        sub_mini = mini_by_name.get(arg.name)
                        if sub_mini is not None and _is_pure_inline_gate_op(sub_mini):
                            sub_a = _map_mini_arg(sub_mini.args, depth + 1)
                            sub_k = _map_mini_arg(sub_mini.kwargs, depth + 1)
                            if dep_ok:
                                return _MiniCallExpr(sub_mini.op, sub_mini.target, sub_a, sub_k)
                        dep_ok = False
                        return arg
                    if isinstance(arg, tuple):
                        return tuple(_map_mini_arg(x, depth) for x in arg)
                    if isinstance(arg, list):
                        return [_map_mini_arg(x, depth) for x in arg]
                    if isinstance(arg, dict):
                        return {k: _map_mini_arg(v, depth) for k, v in arg.items()}
                    if isinstance(arg, slice):
                        return slice(
                            _map_mini_arg(arg.start, depth),
                            _map_mini_arg(arg.stop, depth),
                            _map_mini_arg(arg.step, depth),
                        )
                    return arg

                args_tmpl = _map_mini_arg(mini_node.args)
                kwargs_tmpl = _map_mini_arg(mini_node.kwargs)
                if not dep_ok or not dep_nodes:
                    all_attached = False
                    break
                check_idx = max(slot_def_step.get(node_to_slot[d], -1) for d in dep_nodes)
                inline_gates_list.setdefault(check_idx, []).append(
                    (mini_node.op, mini_node.target, args_tmpl, kwargs_tmpl, kind, expected)
                )
                for d in dep_nodes:
                    pending_uses.append((d, check_idx))
            if all_attached and inline_gates_list:
                inline_gate_verified = True
                for dep_n, u_idx in pending_uses:
                    mark_use(dep_n, u_idx)
            else:
                inline_gates_list.clear()

    # Walk plan steps on live example values to compile every pure subgraph
    captured_samples = graph_module.meta.pop("_capture_node_samples", None) or {}
    sample_env: dict[Node, Any] = {}
    for ph, val in zip(placeholders, backend_inputs):
        sample_env[ph] = val

    compiled_steps: list[_CompiledSubgraphStep | _CompiledBreakStep | _CompiledEffectStep] = []

    for idx, step in enumerate(plan_steps):
        free_slots = tuple(
            slot for slot, last in last_use.items() if last == idx
        )

        if isinstance(step, _SubgraphPlan):
            sub_gm = step.graph_module
            assert sub_gm is not None
            sub_inputs = [sample_env[inp] for inp in step.inputs]

            # Advisory shape propagation on the pure subgraph
            advisory_device = next(
                (v.device for v in sub_inputs if isinstance(v, tensorplay.Tensor)),
                None,
            )
            sub_devices = sorted(
                {
                    v.device.index or 0
                    for v in sub_inputs
                    if isinstance(v, tensorplay.Tensor) and v.device.type == "cuda"
                }
            )
            from tensorplay.compiler._core.api import (
                _preserve_input_values,
                _preserve_module_state,
            )

            # Isolate compilation-time tracing from the single eager sample
            # evaluation below so in-place buffer updates advance once per
            # segment and downstream segment signatures match real execution.
            with (
                _preserve_module_state(sub_gm.root),
                _preserve_input_values(*sub_inputs),
                tensorplay.random.fork_rng(devices=sub_devices),
            ):
                try:
                    with tensorplay.no_grad():
                        ShapeProp(sub_inputs, FakeTensorMode(advisory_device))(sub_gm)
                except Exception:
                    try:
                        with tensorplay.no_grad():
                            ShapeProp(sub_inputs)(sub_gm)
                    except Exception:
                        pass

                adapted = adapt_backend_fn(
                    compiler_fn,
                    tuple(sub_inputs),
                    {},
                    sub_gm,
                    backend_kwargs,
                )
                sub_compiled = adapted(sub_gm, sub_inputs, **backend_kwargs)

            # Produce live sample outputs (preserving requires_grad!) for downstream segments
            sub_out = sub_gm(*sub_inputs)
            if len(step.outputs) == 1:
                sample_env[step.outputs[0]] = sub_out
            else:
                for out_n, out_v in zip(step.outputs, sub_out):
                    sample_env[out_n] = out_v

            compiled_steps.append(
                _CompiledSubgraphStep(
                    compiled=sub_compiled,
                    graph_module=sub_gm,
                    in_slots=tuple(node_to_slot[inp] for inp in step.inputs),
                    out_slots=tuple(node_to_slot[out] for out in step.outputs),
                    free_slots=free_slots,
                    initial_sig=_seg_input_sig(sub_inputs),
                    compiler_fn=compiler_fn,
                    backend_kwargs=backend_kwargs,
                    adapt_backend_fn=adapt_backend_fn,
                )
            )
        elif isinstance(step, _BreakPlan):
            from .frame_frontend import _OpaqueCall

            is_noop = (
                step.node.op == "call_function"
                and isinstance(step.node.target, _GraphBreakMarker)
            )
            has_first_out = False
            first_out: Any = None
            if not is_noop:
                if (
                    step.node.op == "call_function"
                    and isinstance(step.node.target, _OpaqueCall)
                    and getattr(step.node.target, "reuse_capture_output", True)
                    and step.node.name in captured_samples
                ):
                    # Reuse the exact sample produced during capture so opaque
                    # calls with side effects do not execute multiple times on
                    # the initial compile+run call.
                    val = captured_samples[step.node.name]
                    has_first_out = True
                    first_out = val
                else:
                    val = _eval_node_from_env(step.node, graph_module.root, sample_env)
                sample_env[step.node] = val
            else:
                sample_env[step.node] = None

            out_slot = node_to_slot.get(step.node, -1)
            compiled_steps.append(
                _CompiledBreakStep(
                    node=step.node,
                    root=graph_module.root,
                    is_noop=is_noop,
                    args_template=_templatize(step.node.args, node_to_slot),
                    kwargs_template=_templatize(step.node.kwargs, node_to_slot),
                    out_slot=out_slot,
                    free_slots=free_slots,
                    has_first_call_output=has_first_out,
                    first_call_output=first_out,
                )
            )
        else:
            # _EffectPlan — already executed during capture if action.executed is True
            compiled_steps.append(
                _CompiledEffectStep(
                    action=step.action,
                    node_to_slot=node_to_slot,
                    free_slots=free_slots,
                )
            )

    output_arg = output_node.args[0] if output_node.args else None
    output_template = _templatize(output_arg, node_to_slot)
    placeholder_names = tuple(
        ph.target if isinstance(ph.target, str) else ph.name
        for ph in placeholders
    )

    return SegmentedGraphRunner(
        signature=graph_module.signature,
        placeholder_names=placeholder_names,
        num_slots=num_slots,
        steps=compiled_steps,
        output_template=output_template,
        root=graph_module.root,
        break_reasons=reasons,
        inline_gates={k: tuple(v) for k, v in inline_gates_list.items()},
        inline_gate_verified=inline_gate_verified,
        rollback_attrs=rollback_attrs or (),
    )


__all__ = [
    "SegmentedGraphRunner",
    "_InlineGateMismatch",
    "compile_segmented_graph",
    "graph_break_reasons",
    "has_graph_breaks",
]
