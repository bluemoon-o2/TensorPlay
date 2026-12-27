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


def _classify_break_nodes(graph: Graph) -> tuple[set[Node], list[str]]:
    """Return ``(break_nodes, reasons)`` for ``graph`` using forward dataflow."""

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

    return break_nodes, reasons


def has_graph_breaks(graph_module: GraphModule) -> bool:
    """Return True if ``graph_module`` contains any real graph break."""

    _break_nodes, reasons = _classify_break_nodes(graph_module.graph)
    return bool(reasons)


def graph_break_reasons(graph_module: GraphModule) -> list[str]:
    """Return human-readable reasons for all graph breaks in ``graph_module``."""

    _break_nodes, reasons = _classify_break_nodes(graph_module.graph)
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
    break_nodes, _reasons = _classify_break_nodes(graph)
    actions = graph_module.meta.get("frame_actions") or []

    placeholders: list[Node] = []
    output_node: Node | None = None
    steps: list[_SubgraphPlan | _BreakPlan | _EffectPlan] = []
    pending_pure: list[Node] = []
    get_attr_nodes: dict[Node, Node] = {}

    def flush_pure() -> None:
        nonlocal pending_pure
        # Only emit a subgraph if it contains real compute (not solely get_attr)
        if any(not _node_is_pure_get_attr(n) for n in pending_pure):
            steps.append(_SubgraphPlan(nodes=list(pending_pure)))
        pending_pure = []

    for node in graph.nodes:
        if node.op == "placeholder":
            placeholders.append(node)
        elif node.op == "output":
            output_node = node
        elif node.op == "get_attr":
            get_attr_nodes[node] = node
            # get_attr nodes are cloned lazily into whichever subgraph/break needs them
        elif node in break_nodes:
            flush_pure()
            if node.op == "call_function" and isinstance(node.target, _EffectMarker):
                idx = node.target.action_index
                action = actions[idx] if 0 <= idx < len(actions) else node.target.action
                steps.append(
                    _EffectPlan(
                        node=node,
                        action_index=idx,
                        action=action,
                        inputs=_direct_node_inputs(node),
                    )
                )
            else:
                steps.append(_BreakPlan(node=node, inputs=_direct_node_inputs(node)))
        else:
            pending_pure.append(node)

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
        from .passes.shape_prop import ShapeProp
        from tensorplay._subclasses import FakeTensorMode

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
            guard = getattr(self.compiled, "_tensorplay_guard", None)
            if guard is None or guard(*seg_args):
                try:
                    return self.compiled(*seg_args)
                except AssertionError:
                    pass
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


class _CompiledBreakStep:
    __slots__ = (
        "node",
        "root",
        "is_noop",
        "op",
        "target",
        "args_template",
        "kwargs_template",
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
        for step in self._steps:
            if isinstance(step, _CompiledSubgraphStep):
                seg_args = [slots[i] for i in step.in_slots]
                res = step.run(seg_args)
                if step.single_out:
                    slots[step.out_slots[0]] = res
                else:
                    for idx, s in enumerate(step.out_slots):
                        slots[s] = res[idx]
                for fs in step.free_slots:
                    slots[fs] = None
            elif isinstance(step, _CompiledBreakStep):
                if not step.is_noop:
                    if first and step.has_first_call_output:
                        val = step.first_call_output
                        step.first_call_output = None
                        step.has_first_call_output = False
                    else:
                        b_args = _resolve_template(step.args_template, slots, root)
                        b_kwargs = _resolve_template(step.kwargs_template, slots, root)
                        if step.op == "call_function":
                            val = step.target(*b_args, **b_kwargs)
                        elif step.op == "call_method":
                            val = getattr(b_args[0], step.target)(*b_args[1:], **b_kwargs)
                        elif step.op == "call_module":
                            val = _fetch_attr(root, step.target)(*b_args, **b_kwargs)
                        else:
                            val = None
                    if step.out_slot >= 0:
                        slots[step.out_slot] = val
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
                for fs in step.free_slots:
                    slots[fs] = None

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

    for idx, step in enumerate(plan_steps):
        if isinstance(step, (_SubgraphPlan, _BreakPlan, _EffectPlan)):
            for dep in step.inputs:
                mark_use(dep, idx)
    output_sentinel = len(plan_steps)
    for dep in _direct_node_inputs(output_node):
        mark_use(dep, output_sentinel)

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
    )


__all__ = [
    "SegmentedGraphRunner",
    "compile_segmented_graph",
    "graph_break_reasons",
    "has_graph_breaks",
]
