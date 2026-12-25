"""Compiled autograd runtime for TensorPlay.

Captures dynamic backward passes into canonical operator-level graphs via
``DispatchTracer`` / ``ProxyTensorDispatchMode`` with explicit placeholder
lifting for incoming gradients, live saved node tensors, and leaf parameters.
Compiled graphs are cached by structural backward DAG signature (node names,
saved attribute digests, edge topology, aliasing classes, and tensor metadata)
so steady-state training steps reuse compiled artifacts across iterations with
fresh runtime activations and zero stale constants.
"""

from __future__ import annotations

import atexit
import collections
import contextlib
import inspect
import threading
import warnings
from collections.abc import Callable, Iterator, Sequence
from dataclasses import dataclass
from typing import Any

import tensorplay
import tensorplay._C._autograd as _native_autograd

__all__ = [
    "enable",
    "disable",
    "is_enabled",
    "reset",
    "get_stats",
    "_enable",
    "_disable",
]

_MAX_CACHE_ENTRIES = 256
_MAX_GUARD_VARIANTS_PER_KEY = 8

# Nodes whose backward logic relies on opaque Python closures or forward
# replay and therefore must execute through the eager engine.
_UNSUPPORTED_NODE_NAMES = frozenset(
    {
        "ActivationCheckpointBackward",
        "PyNode",
    }
)


def _is_tensor(value: Any) -> bool:
    return isinstance(value, tensorplay.Tensor)


def _tensor_meta_key(tensor: Any, *, dynamic: bool) -> tuple[Any, ...]:
    shape = tuple(int(s) for s in tensor.shape)
    dtype_str = str(tensor.dtype)
    dev = tensor.device
    dev_str = f"{dev.type}:{dev.index if dev.index is not None else -1}"
    if dynamic:
        sym_shape = tuple(s if s in (0, 1) else -1 for s in shape)
        return (
            len(shape),
            sym_shape,
            bool(tensor.is_contiguous()),
            dtype_str,
            dev_str,
        )
    stride = tuple(int(s) for s in tensor.stride())
    try:
        offset = int(tensor.storage_offset())
    except Exception:
        offset = 0
    return (shape, stride, offset, dtype_str, dev_str)


@dataclass(frozen=True)
class _CompilerConfig:
    compiler_fn: Callable[[Any, list[Any]], Callable[..., Any]]
    decompositions_fn: Callable[[], Any] | None
    backend_key: Any
    dynamic: bool
    is_custom_compiler: bool


@dataclass
class _CompiledBackwardEntry:
    compiled_fn: Callable[..., Any]
    active_input_indices: tuple[int, ...]
    defined_output_mask: tuple[bool, ...]
    num_defined_outputs: int
    accumulate_grad: bool
    graph_module: Any = None


def _make_compiled_autograd_tracer(*, record_values: bool = False) -> Any:
    """Create a DispatchTracer that lifts all external tensors via placeholders.

    Any tensor reaching an operator or graph output without an existing tracked
    producer (neither a lifted placeholder nor an op result produced during the
    traced backward) is recorded in ``untracked_tensors`` so compilation can
    cleanly abort and fall back to eager execution rather than baking stale
    activations into a cached graph.
    """
    from tensorplay.graph.experimental._dispatch_trace import DispatchTracer

    class _CompiledAutogradTracer(DispatchTracer):
        def __init__(self) -> None:
            super().__init__(record_values=record_values)
            self.untracked_tensors: list[Any] = []

        def map_operands(self, value: Any) -> Any:
            if _is_tensor(value):
                node = self._producer(value)
                if node is None:
                    self.untracked_tensors.append(value)
                    return value
                return node
            if isinstance(value, tuple):
                return tuple(self.map_operands(item) for item in value)
            if isinstance(value, list):
                return [self.map_operands(item) for item in value]
            if isinstance(value, dict):
                return {k: self.map_operands(v) for k, v in value.items()}
            return super().map_operands(value)

        def map_output_tensor(self, value: Any) -> Any:
            if not _is_tensor(value):
                return value
            node = self._producer(value)
            if node is None:
                self.untracked_tensors.append(value)
                return value
            return node

    return _CompiledAutogradTracer()


_lock = threading.RLock()
_config_stack: list[_CompilerConfig | None] = []
_cache: collections.OrderedDict[Any, list[_CompiledBackwardEntry]] = (
    collections.OrderedDict()
)
_unsupported_keys: set[Any] = set()
_stats: dict[str, int] = {
    "cache_hits": 0,
    "cache_misses": 0,
    "compilations": 0,
    "eager_fallbacks": 0,
}


def _current_config() -> _CompilerConfig | None:
    with _lock:
        return _config_stack[-1] if _config_stack else None


def is_enabled() -> bool:
    """Return whether compiled autograd is currently active."""
    return _current_config() is not None


def get_stats() -> dict[str, int]:
    """Return diagnostic counters for compiled autograd cache activity."""
    with _lock:
        out = dict(_stats)
        out["cache_size"] = sum(len(entries) for entries in _cache.values())
        return out


def reset() -> None:
    """Clear compiled backward caches and reset diagnostic counters."""
    with _lock:
        _cache.clear()
        _unsupported_keys.clear()
        for key in _stats:
            _stats[key] = 0
        if not _config_stack:
            setter = getattr(_native_autograd, "_set_compiled_autograd_hook", None)
            if setter is not None:
                setter(None)


def _inc_stat(name: str) -> None:
    with _lock:
        _stats[name] = _stats.get(name, 0) + 1


def _resolve_compiler(
    compiler_fn: Callable[..., Any] | None,
    *,
    backend: str | Callable[..., Any],
    dynamic: bool,
) -> _CompilerConfig:
    if type(dynamic) is not bool:
        raise TypeError(f"dynamic must be a bool, got {type(dynamic).__name__}")

    is_custom = compiler_fn is not None
    if compiler_fn is None:
        from tensorplay.compiler import lookup_backend

        backend_fn = lookup_backend(backend)
        backend_key = (
            ("backend_name", backend)
            if isinstance(backend, str)
            else ("backend_callable", id(backend_fn))
        )
        raw_fn = backend_fn
    else:
        if not callable(compiler_fn):
            raise TypeError(
                f"compiler_fn must be callable or None, got {type(compiler_fn).__name__}"
            )
        raw_fn = compiler_fn
        backend_key = ("custom_compiler", id(compiler_fn))

    accepts_dynamic = False
    accepts_two_args = True
    try:
        sig = inspect.signature(raw_fn)
        params = list(sig.parameters.values())
        has_var_pos = any(
            p.kind == inspect.Parameter.VAR_POSITIONAL for p in params
        )
        has_var_kw = any(
            p.kind == inspect.Parameter.VAR_KEYWORD for p in params
        )
        pos_params = [
            p
            for p in params
            if p.kind
            in (
                inspect.Parameter.POSITIONAL_ONLY,
                inspect.Parameter.POSITIONAL_OR_KEYWORD,
            )
        ]
        accepts_two_args = has_var_pos or len(pos_params) >= 2
        accepts_dynamic = has_var_kw or any(p.name == "dynamic" for p in params)
    except (TypeError, ValueError):
        accepts_two_args = True
        accepts_dynamic = False

    def invoke_compiler(gm: Any, example_inputs: list[Any]) -> Callable[..., Any]:
        if accepts_two_args:
            if accepts_dynamic:
                return raw_fn(gm, example_inputs, dynamic=dynamic)
            return raw_fn(gm, example_inputs)
        return raw_fn(gm)

    decompositions_fn = getattr(raw_fn, "trace_decompositions", None)
    if not callable(decompositions_fn):
        decompositions_fn = None

    return _CompilerConfig(
        compiler_fn=invoke_compiler,
        decompositions_fn=decompositions_fn,
        backend_key=backend_key,
        dynamic=dynamic,
        is_custom_compiler=is_custom,
    )


def _sync_native_hook() -> None:
    setter = getattr(_native_autograd, "_set_compiled_autograd_hook", None)
    if setter is None:
        raise RuntimeError(
            "Compiled autograd native hook bindings are unavailable in this build "
            "(missing tensorplay._C._autograd._set_compiled_autograd_hook)."
        )
    active = _current_config() is not None
    setter(_compiled_autograd_dispatch if active else None)


@contextlib.contextmanager
def enable(
    compiler_fn: Callable[..., Any] | None = None,
    *,
    backend: str | Callable[..., Any] = "stax",
    dynamic: bool = False,
) -> Iterator[None]:
    """Enable compiled autograd within the enclosed scope.

    Args:
        compiler_fn: Optional callable ``(graph_module, example_inputs) -> callable``
            (or single-argument ``(graph_module) -> callable``) that compiles
            captured backward graphs.  When ``None``, the backend named by
            ``backend`` is looked up from ``tensorplay.compiler``.
        backend: Compiler backend name or callable used when ``compiler_fn`` is
            ``None``.  Defaults to ``"stax"``.
        dynamic: Whether to generalize non-unit tensor dimensions in the
            compiled backward cache key and pass ``dynamic=True`` to backends
            that accept it.
    """
    cfg = _resolve_compiler(compiler_fn, backend=backend, dynamic=dynamic)
    with _lock:
        _config_stack.append(cfg)
        try:
            _sync_native_hook()
        except Exception:
            _config_stack.pop()
            raise
    try:
        yield
    finally:
        with _lock:
            _config_stack.pop()
            setter = getattr(_native_autograd, "_set_compiled_autograd_hook", None)
            if setter is not None:
                setter(_compiled_autograd_dispatch if _current_config() is not None else None)


@contextlib.contextmanager
def disable() -> Iterator[None]:
    """Temporarily disable compiled autograd within an enclosing ``enable`` block."""
    with _lock:
        _config_stack.append(None)
        setter = getattr(_native_autograd, "_set_compiled_autograd_hook", None)
        if setter is not None:
            setter(None)
    try:
        yield
    finally:
        with _lock:
            _config_stack.pop()
            setter = getattr(_native_autograd, "_set_compiled_autograd_hook", None)
            if setter is not None:
                setter(_compiled_autograd_dispatch if _current_config() is not None else None)


_enable = enable
_disable = disable


def _cleanup_at_exit() -> None:
    try:
        setter = getattr(_native_autograd, "_set_compiled_autograd_hook", None)
        if setter is not None:
            setter(None)
    except Exception:
        pass


atexit.register(_cleanup_at_exit)


def _eager_fallback(
    root_nodes: Sequence[Any],
    root_input_nrs: Sequence[int],
    inputs: Sequence[Any],
    keep_graph: bool,
    create_graph: bool,
    accumulate_grad: bool,
    output_nodes: Sequence[Any],
    output_input_nrs: Sequence[int],
) -> list[Any]:
    _inc_stat("eager_fallbacks")
    return list(
        _native_autograd._execute_eager_bypass(
            list(root_nodes),
            list(root_input_nrs),
            list(inputs),
            bool(keep_graph),
            bool(create_graph),
            bool(accumulate_grad),
            list(output_nodes),
            list(output_input_nrs),
        )
    )


def _is_py_node(node: Any) -> bool:
    py_node_cls = getattr(_native_autograd, "PyNode", None)
    if py_node_cls is not None and isinstance(node, py_node_cls):
        return True
    return hasattr(node, "_py_ctx")


def _forward_ad_active() -> bool:
    fn = getattr(tensorplay._C, "_current_dual_level", None)
    if fn is None:
        return False
    try:
        return int(fn()) >= 0
    except Exception:
        return False


def _saved_tensors_hooks_active() -> bool:
    from . import graph as _ag_graph

    return bool(getattr(_ag_graph, "_hook_stack", ()))


@dataclass
class _GraphInspection:
    cache_key: Any
    ordered_nodes: list[Any]
    non_leaf_nodes: list[Any]
    leaf_acc_nodes: list[Any]
    target_nodes: list[Any]
    target_input_nrs: list[int]
    unique_inputs: list[Any]
    placeholder_names: list[str]


def _inspect_backward_dag(
    root_nodes: Sequence[Any],
    root_input_nrs: Sequence[int],
    inputs: Sequence[Any],
    accumulate_grad: bool,
    output_nodes: Sequence[Any],
    output_input_nrs: Sequence[int],
    cfg: _CompilerConfig,
) -> _GraphInspection | None:
    """Walk the live backward DAG, extract live tensors, and build a cache key.

    Returns ``None`` when the graph contains an unsupported node or hook and
    must fall back to eager execution.
    """
    node_to_id: dict[int, int] = {}
    ordered_nodes: list[Any] = []
    stack: list[Any] = []

    for root in reversed(root_nodes):
        if root is not None:
            stack.append(root)

    # Deterministic pre-order DFS from roots.
    while stack:
        node = stack.pop()
        ptr = int(node._raw_ptr())
        if ptr in node_to_id:
            continue
        node_to_id[ptr] = len(ordered_nodes)
        ordered_nodes.append(node)
        next_fns = node.next_functions
        for nxt, _in_nr in reversed(next_fns):
            if nxt is not None and int(nxt._raw_ptr()) not in node_to_id:
                stack.append(nxt)

    if not ordered_nodes:
        return None

    # When specific output_nodes are requested (grad() or backward(inputs=...)),
    # compute exact reverse reachability matching GraphTask::init_to_execute so
    # dead branches are neither unpacked nor released.
    if output_nodes:
        target_ptrs = {int(o._raw_ptr()) for o in output_nodes if o is not None}
        # Compute post-order from roots so children are finalized before parents.
        needed_ptrs: set[int] = set()
        post_seen: set[int] = set()
        post_order: list[Any] = []
        dfs_stack: list[tuple[Any, bool]] = [
            (r, False) for r in reversed(root_nodes) if r is not None
        ]
        while dfs_stack:
            node, expanded = dfs_stack.pop()
            ptr = int(node._raw_ptr())
            if expanded:
                post_order.append(node)
                continue
            if ptr in post_seen:
                continue
            post_seen.add(ptr)
            dfs_stack.append((node, True))
            for nxt, _in_nr in reversed(node.next_functions):
                if nxt is not None and int(nxt._raw_ptr()) not in post_seen:
                    dfs_stack.append((nxt, False))
        for node in post_order:
            ptr = int(node._raw_ptr())
            if any(
                nxt is not None
                and (
                    int(nxt._raw_ptr()) in needed_ptrs
                    or int(nxt._raw_ptr()) in target_ptrs
                )
                for nxt, _in_nr in node.next_functions
            ):
                needed_ptrs.add(ptr)
        active_ptrs = needed_ptrs | target_ptrs
        ordered_nodes = [n for n in ordered_nodes if int(n._raw_ptr()) in active_ptrs]
        node_to_id = {int(n._raw_ptr()): idx for idx, n in enumerate(ordered_nodes)}
    else:
        needed_ptrs = {int(n._raw_ptr()) for n in ordered_nodes}
        target_ptrs = set()

    non_leaf_nodes: list[Any] = []
    leaf_acc_nodes: list[Any] = []
    node_signatures: list[tuple[Any, ...]] = []

    raw_tensors: list[Any] = []
    raw_names: list[str] = []

    defined_root_mask: list[bool] = []
    for idx, inp in enumerate(inputs):
        if inp is not None:
            defined_root_mask.append(True)
            raw_tensors.append(inp)
            raw_names.append(f"grad_in_{idx}")
        else:
            defined_root_mask.append(False)

    saved_counter = 0
    leaf_counter = 0

    for node in ordered_nodes:
        ptr = int(node._raw_ptr())
        is_needed = ptr in needed_ptrs
        if is_needed and _is_py_node(node):
            return None
        node_name = str(node.name())
        if is_needed and node_name in _UNSUPPORTED_NODE_NAMES:
            return None
        if node.has_hooks():
            # Interior tensor pre-hooks, retains-grad hooks, node pre-hooks,
            # node post-hooks, and leaf tensor pre-hooks fall back to eager
            # so side effects and dynamic closures execute with exact semantics.
            return None

        next_fns = node.next_functions
        edge_sig = tuple(
            (node_to_id.get(int(nxt._raw_ptr()), -1), int(in_nr))
            if nxt is not None
            else (-1, -1)
            for nxt, in_nr in next_fns
        )

        attr_hash = int(node.saved_attributes_hash()) if is_needed else 0
        var = node.variable
        if var is not None:
            leaf_acc_nodes.append(node)
            leaf_sig: tuple[Any, ...] = (
                True,
                bool(var.requires_grad),
                _tensor_meta_key(var, dynamic=cfg.dynamic),
            )
            num_saved = 0
        elif is_needed:
            non_leaf_nodes.append(node)
            saved = node.collect_saved_tensors()
            num_saved = len(saved)
            for t in saved:
                raw_tensors.append(t)
                raw_names.append(f"saved_{saved_counter}")
                saved_counter += 1
            leaf_sig = (False, True)
        else:
            # Target-only non-leaf capture node (e.g. grad(y, intermediate)):
            # its apply() does not execute, so neither unpack nor release it.
            num_saved = 0
            leaf_sig = (False, False)

        node_signatures.append((node_name, attr_hash, edge_sig, num_saved, leaf_sig))

    # Append leaf parameters after saved tensors so any backward op referencing
    # a leaf parameter directly also resolves to a lifted placeholder.
    for acc_node in leaf_acc_nodes:
        var = acc_node.variable
        if var is not None:
            raw_tensors.append(var)
            raw_names.append(f"leaf_{leaf_counter}")
            leaf_counter += 1

    # Determine target capture edges for tracing & execution.
    if accumulate_grad:
        if output_nodes:
            # backward(..., inputs=...): every target must be a leaf
            # AccumulateGrad (non-leaf targets carry retains_grad hooks and
            # already fell back above).
            for out_node in output_nodes:
                if out_node is None or out_node.variable is None:
                    return None
            target_nodes = list(output_nodes)
            target_input_nrs = [int(nr) for nr in output_input_nrs]
        else:
            if not leaf_acc_nodes:
                return None
            target_nodes = list(leaf_acc_nodes)
            target_input_nrs = [0] * len(leaf_acc_nodes)
    else:
        if not output_nodes:
            return None
        target_nodes = list(output_nodes)
        target_input_nrs = [int(nr) for nr in output_input_nrs]

    # Deduplicate live runtime tensors by TensorImpl identity and record the
    # aliasing equivalence map in the cache key.
    impl_to_idx: dict[int, int] = {}
    unique_inputs: list[Any] = []
    placeholder_names: list[str] = []
    alias_map: list[int] = []
    for tensor, name in zip(raw_tensors, raw_names):
        iid = int(tensor._impl_id)
        arg_idx = impl_to_idx.get(iid)
        if arg_idx is None:
            arg_idx = len(unique_inputs)
            impl_to_idx[iid] = arg_idx
            unique_inputs.append(tensor)
            placeholder_names.append(name)
        alias_map.append(arg_idx)

    root_edge_key = tuple(
        (node_to_id.get(int(r._raw_ptr()), -1), int(nr)) if r is not None else (-1, -1)
        for r, nr in zip(root_nodes, root_input_nrs)
    )
    output_edge_key = tuple(
        (node_to_id.get(int(o._raw_ptr()), -1), int(nr))
        if o is not None
        else (-1, -1)
        for o, nr in zip(output_nodes, output_input_nrs)
    )
    input_meta_key = tuple(
        _tensor_meta_key(t, dynamic=cfg.dynamic) for t in unique_inputs
    )

    cache_key = (
        cfg.backend_key,
        cfg.dynamic,
        bool(accumulate_grad),
        root_edge_key,
        tuple(defined_root_mask),
        output_edge_key,
        tuple(node_signatures),
        tuple(alias_map),
        input_meta_key,
    )

    return _GraphInspection(
        cache_key=cache_key,
        ordered_nodes=ordered_nodes,
        non_leaf_nodes=non_leaf_nodes,
        leaf_acc_nodes=leaf_acc_nodes,
        target_nodes=target_nodes,
        target_input_nrs=target_input_nrs,
        unique_inputs=unique_inputs,
        placeholder_names=placeholder_names,
    )


def _call_compiled(
    compiled: Callable[..., Any], args: list[Any], num_outputs: int
) -> tuple[Any, ...]:
    if num_outputs == 0:
        compiled(*args)
        return ()
    boxed = getattr(compiled, "_tensorplay_boxed_call", None)
    if boxed is not None:
        result = boxed(list(args))
    elif getattr(compiled, "_boxed_call", False):
        result = compiled(list(args))
    else:
        result = compiled(*args)
    if isinstance(result, (tuple, list)):
        return tuple(result)
    return (result,)


def _check_input_guard(compiled: Callable[..., Any], args: list[Any]) -> bool:
    guard = getattr(compiled, "_tensorplay_input_guard", None)
    if guard is None:
        return True
    try:
        return bool(guard(args))
    except Exception:
        return False


def _trace_and_compile(
    inspection: _GraphInspection,
    root_nodes: Sequence[Any],
    root_input_nrs: Sequence[int],
    inputs: Sequence[Any],
    accumulate_grad: bool,
    cfg: _CompilerConfig,
) -> _CompiledBackwardEntry | None:
    """Trace the backward DAG under ProxyTensorDispatchMode and compile it.

    Returns ``None`` if any untracked tensor or unsupported constant is
    detected during tracing so the caller can cleanly fall back to eager.
    """
    from tensorplay.graph import GraphModule
    from tensorplay.graph.experimental._dispatch_trace import (
        ProxyTensorDispatchMode,
    )

    tracer = _make_compiled_autograd_tracer(record_values=False)
    placeholder_nodes = []
    for name, tensor in zip(inspection.placeholder_names, inspection.unique_inputs):
        ph = tracer.graph.placeholder(name)
        tracer.track(tensor, ph)
        placeholder_nodes.append(ph)

    decompositions = (
        cfg.decompositions_fn() if cfg.decompositions_fn is not None else None
    )

    # Trace via eager engine with keep_graph=True and accumulate_grad=False so
    # saved variables remain intact for execution/fallback and leaf .grad /
    # post-accumulate hooks are never mutated or fired during tracing.
    with tensorplay.no_grad():
        with ProxyTensorDispatchMode(tracer, decompositions):
            traced_outputs = _native_autograd._execute_eager_bypass(
                list(root_nodes),
                list(root_input_nrs),
                list(inputs),
                True,  # keep_graph
                False,  # create_graph
                False,  # accumulate_grad
                list(inspection.target_nodes),
                list(inspection.target_input_nrs),
            )

    if tracer.untracked_tensors:
        return None

    defined_mask: list[bool] = []
    output_graph_nodes: list[Any] = []
    for out_tensor in traced_outputs:
        if out_tensor is not None:
            defined_mask.append(True)
            mapped = tracer.map_output_tensor(out_tensor)
            output_graph_nodes.append(mapped)
        else:
            defined_mask.append(False)

    if tracer.untracked_tensors:
        return None

    # Reject any graph that captured tensor constants as get_attr nodes so
    # stale step-1 activations can never leak into a cached artifact.
    if any(n.op == "get_attr" for n in tracer.graph.nodes):
        return None

    num_defined = len(output_graph_nodes)
    if num_defined == 0:
        tracer._tracked.clear()
        return _CompiledBackwardEntry(
            compiled_fn=lambda *_args: (),
            active_input_indices=(),
            defined_output_mask=tuple(defined_mask),
            num_defined_outputs=0,
            accumulate_grad=bool(accumulate_grad),
            graph_module=None,
        )

    tracer.graph.output(tuple(output_graph_nodes))
    tracer.graph.eliminate_dead_code()

    active_input_indices: list[int] = []
    for idx, ph in enumerate(placeholder_nodes):
        if ph.users:
            active_input_indices.append(idx)
        else:
            tracer.graph.erase_node(ph)

    tracer._tracked.clear()

    gm = GraphModule(tracer.root, tracer.graph)
    gm.meta["aot_backward"] = True
    gm.meta["compiled_autograd"] = True

    example_inputs = [
        inspection.unique_inputs[i].detach() for i in active_input_indices
    ]

    # Functionalize any in-place backward ops and populate shape/dtype metadata
    # required by lowering backends such as Stax.
    from tensorplay.compiler._core.aot_autograd import _mark_user_outputs
    from tensorplay.compiler._core.api import _release_recorded_values
    from tensorplay.graph.passes.functionalize import (
        FunctionalizationError,
        functionalize,
    )
    from tensorplay.graph.passes.shape_prop import ShapeProp

    with tensorplay.no_grad():
        try:
            gm = functionalize(gm)
        except FunctionalizationError:
            return None
        _release_recorded_values(gm)
        try:
            ShapeProp(list(example_inputs), record_values=False)(gm)
        except Exception:
            if not cfg.is_custom_compiler:
                return None
    gm.meta["aot_backward"] = True
    gm.meta["compiled_autograd"] = True
    _mark_user_outputs(gm, 0)
    gm.recompile()

    if any(n.op == "get_attr" for n in gm.graph.nodes):
        return None

    try:
        with tensorplay.no_grad():
            compiled_fn = cfg.compiler_fn(gm, example_inputs)
    except Exception:
        if cfg.is_custom_compiler:
            raise
        warnings.warn(
            "Compiled autograd backend compilation failed; falling back to eager.",
            stacklevel=3,
        )
        return None
    finally:
        _release_recorded_values(gm)

    _inc_stat("compilations")
    return _CompiledBackwardEntry(
        compiled_fn=compiled_fn,
        active_input_indices=tuple(active_input_indices),
        defined_output_mask=tuple(defined_mask),
        num_defined_outputs=num_defined,
        accumulate_grad=bool(accumulate_grad),
        graph_module=gm,
    )


def _execute_entry(
    entry: _CompiledBackwardEntry,
    inspection: _GraphInspection,
    keep_graph: bool,
) -> list[Any]:
    runtime_args = [
        inspection.unique_inputs[i] for i in entry.active_input_indices
    ]
    with tensorplay.no_grad():
        raw_outputs = _call_compiled(
            entry.compiled_fn, runtime_args, entry.num_defined_outputs
        )

        # Reconstruct full slot list corresponding to target_nodes.
        full_outputs: list[Any] = []
        pos = 0
        for is_defined in entry.defined_output_mask:
            if is_defined:
                full_outputs.append(raw_outputs[pos])
                pos += 1
            else:
                full_outputs.append(None)

        if entry.accumulate_grad:
            for acc_node, grad in zip(inspection.target_nodes, full_outputs):
                if grad is not None:
                    acc_node._accumulate_grad(grad)
            result: list[Any] = []
        else:
            result = full_outputs

    if not keep_graph:
        for node in inspection.non_leaf_nodes:
            node.release_variables()

    return result


def _cache_lookup(
    key: Any, inspection: _GraphInspection
) -> _CompiledBackwardEntry | None:
    with _lock:
        entries = _cache.get(key)
        if not entries:
            return None
        _cache.move_to_end(key)
        snapshot = list(entries)
    for entry in snapshot:
        runtime_args = [
            inspection.unique_inputs[i] for i in entry.active_input_indices
        ]
        if _check_input_guard(entry.compiled_fn, runtime_args):
            return entry
    return None


def _cache_put(key: Any, entry: _CompiledBackwardEntry) -> None:
    with _lock:
        entries = _cache.get(key)
        if entries is None:
            _cache[key] = [entry]
        else:
            entries.append(entry)
            if len(entries) > _MAX_GUARD_VARIANTS_PER_KEY:
                del entries[0]
        _cache.move_to_end(key)
        while len(_cache) > _MAX_CACHE_ENTRIES:
            _cache.popitem(last=False)


def _compiled_autograd_dispatch(
    root_nodes: list[Any],
    root_input_nrs: list[int],
    inputs: list[Any],
    keep_graph: bool,
    create_graph: bool,
    accumulate_grad: bool,
    output_nodes: list[Any],
    output_input_nrs: list[int],
) -> list[Any]:
    cfg = _current_config()
    if (
        cfg is None
        or create_graph
        or not root_nodes
        or len(root_nodes) != len(inputs)
        or tensorplay.autograd.is_anomaly_enabled()
        or tensorplay.autograd.is_inference_mode_enabled()
        or _forward_ad_active()
        or _saved_tensors_hooks_active()
    ):
        return _eager_fallback(
            root_nodes,
            root_input_nrs,
            inputs,
            keep_graph,
            create_graph,
            accumulate_grad,
            output_nodes,
            output_input_nrs,
        )

    inspection = _inspect_backward_dag(
        root_nodes,
        root_input_nrs,
        inputs,
        accumulate_grad,
        output_nodes,
        output_input_nrs,
        cfg,
    )
    if inspection is None:
        return _eager_fallback(
            root_nodes,
            root_input_nrs,
            inputs,
            keep_graph,
            create_graph,
            accumulate_grad,
            output_nodes,
            output_input_nrs,
        )

    key = inspection.cache_key
    with _lock:
        known_unsupported = key in _unsupported_keys
    if known_unsupported:
        return _eager_fallback(
            root_nodes,
            root_input_nrs,
            inputs,
            keep_graph,
            create_graph,
            accumulate_grad,
            output_nodes,
            output_input_nrs,
        )

    entry = _cache_lookup(key, inspection)
    if entry is not None:
        _inc_stat("cache_hits")
        return _execute_entry(entry, inspection, keep_graph)

    _inc_stat("cache_misses")
    entry = _trace_and_compile(
        inspection,
        root_nodes,
        root_input_nrs,
        inputs,
        accumulate_grad,
        cfg,
    )
    if entry is None:
        with _lock:
            if len(_unsupported_keys) < _MAX_CACHE_ENTRIES * 2:
                _unsupported_keys.add(key)
        return _eager_fallback(
            root_nodes,
            root_input_nrs,
            inputs,
            keep_graph,
            create_graph,
            accumulate_grad,
            output_nodes,
            output_input_nrs,
        )

    _cache_put(key, entry)
    return _execute_entry(entry, inspection, keep_graph)
