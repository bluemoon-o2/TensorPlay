"""Structural conditional operator.

``cond`` selects between two branch functions under a predicate tensor.
The operator is registry-based: the composite eager registration picks a
branch and runs it, the autograd registration routes through a
:class:`CondAutogradOp` formula whose backward is itself a ``cond`` over
per-branch vector-Jacobian closures, and a graph capture records the call
as one opaque node carrying both traced branch subgraphs.
"""

from __future__ import annotations

from collections.abc import Callable, Sequence
from typing import Any

import tensorplay
from tensorplay import Tensor
from tensorplay._higher_order_ops._hop_base import (
    HigherOrderOperator,
    _AutoDispatchBelowAutograd,
    recording_whole_call,
    register_fake,
)
from tensorplay._higher_order_ops.utils import (
    UnsupportedAliasMutationException,
    _has_potential_branch_input_mutation,
    _maybe_run_with_interpreter,
    _resolve_real_sample,
    check_meta_consistency,
    create_bw_fn,
    create_fn_remove_none,
    fill_none_with_masks,
    lift_closed_over_tensors,
    _maybe_reenter_make_graph,
    save_values_for_backward,
    saved_values,
    unique_graph_id,
    validate_subgraph_args_types,
)
from tensorplay.graph.experimental.proxy_tensor import (
    disable_proxy_modes_tracing,
    get_proxy_mode,
    track_tensor_tree,
    unwrap_proxy,
)


def _is_capture_value(value: Any) -> bool:
    """Whether ``value`` is a symbolic argument of an active graph capture."""
    from tensorplay.graph.node import Node
    from tensorplay.graph.proxy import Proxy

    return isinstance(value, (Proxy, Node))


def _any_requires_grad(values: Any) -> bool:
    return any(isinstance(t, Tensor) and t.requires_grad for t in values)


class CondOp(HigherOrderOperator):
    """``cond(pred, true_fn, false_fn, operands)`` as a registered operator."""

    def __init__(self) -> None:
        super().__init__("cond")

    def __call__(
        self,
        pred: Any,
        true_fn: Callable,
        false_fn: Callable,
        operands: tuple[Any, ...],
    ) -> Any:
        if get_proxy_mode() is None:
            # Under a capture the operands arrive as symbolic proxies; the
            # concrete types are checked by the eager entry point instead.
            validate_subgraph_args_types(operands)
        return super().__call__(pred, true_fn, false_fn, operands)

    def traced_arguments(self, args: tuple, kwargs: dict) -> tuple[tuple, dict]:
        # The gradient of a choice is a choice between the branches'
        # gradients, built as plain functions; each is traced on the operands
        # whichever one this run takes, since the node keeps both.
        # They are traced at the dispatcher, the level a gradient formula's
        # own operations reach -- detaching, recomputing, differentiating --
        # and each graph takes its inputs positionally, so that the tensors
        # the branches close over can follow as further inputs.
        from tensorplay.graph.experimental._dispatch_trace import dispatch_make_graph
        from tensorplay.graph.graph import CodeGen
        from tensorplay.graph.graph_module import GraphModule

        pred, true_fn, false_fn, operands = args
        if isinstance(true_fn, GraphModule) and isinstance(false_fn, GraphModule):
            return args, kwargs
        graphs = []
        for branch in (true_fn, false_fn):
            graph = dispatch_make_graph(branch)(*operands)
            graph.graph._codegen = CodeGen()
            graph.recompile()
            graphs.append(graph)
        true_graph, false_graph = graphs
        closed_over = lift_closed_over_tensors([true_graph, false_graph])
        return (pred, true_graph, false_graph, (*operands, *closed_over)), kwargs


cond_op = CondOp()


def _is_tracer_proxy(value: Any) -> bool:
    from tensorplay.graph.proxy import Proxy

    return isinstance(value, Proxy)


def _resolve_proxy_sample(tracer: Any, item: Any) -> Any:
    """Resolve a Tracer Proxy (including intermediate/state nodes) to its concrete sample."""
    if not _is_tracer_proxy(item):
        return item
    sample = item._sample()
    if isinstance(sample, (Tensor, int, float, bool, tuple, list)):
        return sample
    er = getattr(tracer, "example_run", None)
    if er is not None:
        val = er.value(item.node)
        if isinstance(val, (Tensor, int, float, bool, tuple, list)):
            return val
    return None


class _PauseTracerCapture:
    """Temporarily suspend outer FX Tracer state while tracing a HOP subgraph."""

    def __init__(self, tracer: Any = None) -> None:
        self._tracer = tracer
        self._injected_keys: list[str] = []

    def __enter__(self) -> "_PauseTracerCapture":
        from tensorplay.graph import _utils, tracer as tracer_mod

        self._saved_depth = _utils._TRACE_DEPTH
        _utils._TRACE_DEPTH = 0
        self._tracer_token = tracer_mod._active_tracer.set(None)
        self._enclosing_token = _utils._reading_enclosing_values.set(True)
        # Ensure lifted module parameters/buffers and example_run intermediates
        # are visible to Tracer._enclosing_samples during subgraph tracing.
        if self._tracer is not None:
            samples = getattr(self._tracer, "_node_samples", None)
            state_values = getattr(self._tracer, "_state_values", None)
            if isinstance(samples, dict) and isinstance(state_values, dict):
                for sname, svalue in state_values.items():
                    if sname not in samples and isinstance(svalue, Tensor):
                        samples[sname] = svalue
                        self._injected_keys.append(sname)
            er = getattr(self._tracer, "example_run", None)
            if isinstance(samples, dict) and er is not None:
                er_vals = getattr(er, "_values", None)
                if isinstance(er_vals, dict):
                    for k, v in er_vals.items():
                        if k not in samples and isinstance(v, Tensor):
                            samples[k] = v
                            self._injected_keys.append(k)
        return self

    def __exit__(self, *exc: Any) -> None:
        from tensorplay.graph import _utils, tracer as tracer_mod

        if self._tracer is not None and self._injected_keys:
            samples = getattr(self._tracer, "_node_samples", None)
            if isinstance(samples, dict):
                for k in self._injected_keys:
                    samples.pop(k, None)
            self._injected_keys.clear()
        _utils._reading_enclosing_values.reset(self._enclosing_token)
        tracer_mod._active_tracer.reset(self._tracer_token)
        _utils._TRACE_DEPTH = self._saved_depth


def _lift_proxy_closures(
    fns: Sequence[Callable], tracer: Any
) -> tuple[list[Callable], list[Any], list[Any]]:
    """Lift outer Tracer Proxies closed over by any function in ``fns`` into trailing args.

    Returns ``(wrapped_fns, extra_proxies, extra_samples)`` where each wrapped
    function expects ``(*orig_args, *extra_values)`` and rebinds its closure
    cells from the lifted Proxies to the corresponding positional arguments.
    """
    import types

    extra_proxies: list[Any] = []
    extra_samples: list[Any] = []
    proxy_index: dict[int, int] = {}

    def _scan(val: Any) -> None:
        if _is_tracer_proxy(val) and getattr(val, "tracer", None) is tracer:
            key = id(val)
            if key not in proxy_index:
                proxy_index[key] = len(extra_proxies)
                extra_proxies.append(val)
                extra_samples.append(_resolve_proxy_sample(tracer, val))
        elif isinstance(val, (tuple, list)):
            for item in val:
                _scan(item)
        elif isinstance(val, dict):
            for item in val.values():
                _scan(item)

    for fn in fns:
        closure = getattr(fn, "__closure__", None)
        if closure and isinstance(fn, types.FunctionType):
            for cell in closure:
                try:
                    _scan(cell.cell_contents)
                except ValueError:
                    pass

    if not extra_proxies:
        return list(fns), [], []

    def _substitute(val: Any, extras: tuple[Any, ...]) -> Any:
        if _is_tracer_proxy(val) and id(val) in proxy_index:
            return extras[proxy_index[id(val)]]
        if isinstance(val, tuple):
            return tuple(_substitute(x, extras) for x in val)
        if isinstance(val, list):
            return [_substitute(x, extras) for x in val]
        if isinstance(val, dict):
            return {k: _substitute(v, extras) for k, v in val.items()}
        return val

    num_extra = len(extra_proxies)
    wrapped_fns: list[Callable] = []
    for fn in fns:
        closure = getattr(fn, "__closure__", None)
        if not closure or not isinstance(fn, types.FunctionType):
            def _drop_extra(*all_args: Any, _fn=fn, _n=num_extra) -> Any:
                return _fn(*all_args[:-_n])

            wrapped_fns.append(_drop_extra)
            continue

        def _make_wrapper(_fn: types.FunctionType, _n: int) -> Callable:
            def _wrapped(*all_args: Any) -> Any:
                orig_args = all_args[:-_n]
                extras = all_args[-_n:]
                new_cells = []
                for cell in _fn.__closure__ or ():
                    try:
                        c = cell.cell_contents
                    except ValueError:
                        new_cells.append(cell)
                        continue
                    new_cells.append(types.CellType(_substitute(c, extras)))
                rebound = types.FunctionType(
                    _fn.__code__,
                    _fn.__globals__,
                    _fn.__name__,
                    _fn.__defaults__,
                    tuple(new_cells),
                )
                return rebound(*orig_args)

            return _wrapped

        wrapped_fns.append(_make_wrapper(fn, num_extra))

    return wrapped_fns, extra_proxies, extra_samples


def _capture_cond_with_tracer(
    pred: Any,
    true_fn: Callable,
    false_fn: Callable,
    operands: tuple[Any, ...],
) -> Any:
    import operator
    from tensorplay.graph.experimental._dispatch_trace import dispatch_make_graph

    tracer = None
    if _is_tracer_proxy(pred):
        tracer = pred.tracer
    else:
        for item in operands:
            if _is_tracer_proxy(item):
                tracer = item.tracer
                break
    assert tracer is not None

    real_operands = tuple(
        _resolve_proxy_sample(tracer, item) for item in operands
    )
    (t_fn, f_fn), extra_proxies, extra_samples = _lift_proxy_closures(
        [true_fn, false_fn], tracer
    )

    graphs = []
    with _PauseTracerCapture(tracer), tensorplay.no_grad():
        for branch in (t_fn, f_fn):
            gm = dispatch_make_graph(branch)(*real_operands, *extra_samples)
            graphs.append(gm)
    true_graph, false_graph = graphs

    closed_over = lift_closed_over_tensors([true_graph, false_graph], tracer)
    all_operands = (*operands, *extra_proxies, *closed_over)
    out_proxy = tracer.create_proxy(
        "call_function",
        cond_op,
        (pred, true_graph, false_graph, all_operands),
        {},
    )
    out_sample = _resolve_proxy_sample(tracer, out_proxy)
    if out_sample is None:
        real_pred = _resolve_proxy_sample(tracer, pred)
        real_all = tuple(
            _resolve_proxy_sample(tracer, item)
            for item in all_operands
        )
        with _PauseTracerCapture(tracer), tensorplay.no_grad():
            out_sample = cond_op_dense(real_pred, true_graph, false_graph, real_all)
        tracer._node_samples[out_proxy.node.name] = out_sample
    if isinstance(out_sample, (tuple, list)):
        items = [
            tracer.create_proxy(
                "call_function", operator.getitem, (out_proxy, idx), {}
            )
            for idx in range(len(out_sample))
        ]
        for idx, item_proxy in enumerate(items):
            tracer._node_samples[item_proxy.node.name] = out_sample[idx]
        return tuple(items) if isinstance(out_sample, tuple) else items
    return out_proxy


def cond(
    pred: bool | int | float | Tensor,
    true_fn: Callable,
    false_fn: Callable,
    operands: tuple | list = (),
) -> Any:
    """Conditionally applies ``true_fn`` or ``false_fn``.

    ``cond`` is a structural control flow operator: like a Python
    if-statement, but with restrictions on the branches and operands that
    make the choice capturable as a single graph node.

    Assuming the constraints on the arguments are met, ``cond`` is
    equivalent to the following::

        def cond(pred, true_fn, false_fn, operands):
            if pred:
                return true_fn(*operands)
            else:
                return false_fn(*operands)

    Args:
        pred (bool, int, float or Tensor): A boolean expression, or a
          single-element boolean ``Tensor`` selecting the branch.
        true_fn (Callable): The branch applied when the predicate holds.
        false_fn (Callable): The branch applied otherwise.  Both branches
          must take ``operands`` and return values of the same tree
          structure, with matching tensor dtypes, devices and shapes.
        operands (tuple of Tensors): Inputs handed to the selected branch.
          Defaults to ``()``.

    Example::

        def true_fn(x):
            return x.cos()

        def false_fn(x):
            return x.sin()

        result = cond(x.sum() > 0, true_fn, false_fn, (x,))

    Restrictions:
        - The predicate must be a Python boolean or a single-element
          boolean ``Tensor``.
        - A Python-constant predicate runs (or traces) only the selected
          branch; pass a tensor predicate to keep both branches alive in a
          captured graph.
        - The branch functions must not mutate their operands; intermediate
          in-place results inside a branch are fine.
    """
    if not callable(true_fn) or not callable(false_fn):
        raise RuntimeError("Expect both branches to be callable.")
    if not isinstance(operands, (tuple, list)):
        raise RuntimeError(
            "Expect operands to be a tuple of tensors, but got "
            f"{type(operands)}."
        )
    if isinstance(pred, (bool, int, float)):
        # Constant predicate: only the selected branch is evaluated (and,
        # under a capture, only that branch is inlined).
        return true_fn(*operands) if pred else false_fn(*operands)

    if get_proxy_mode() is None and (
        _is_tracer_proxy(pred) or any(_is_tracer_proxy(op) for op in operands)
    ):
        return _capture_cond_with_tracer(pred, true_fn, false_fn, tuple(operands))

    _validate_input(pred, operands)

    return cond_op(pred, true_fn, false_fn, tuple(operands))


def _validate_input(pred: Any, operands: Any) -> None:
    if not isinstance(pred, Tensor) and not _is_capture_value(pred):
        raise RuntimeError(f"Expected pred to be bool or tensor, but got {pred}.")
    if isinstance(pred, Tensor):
        if pred.dtype != tensorplay.bool:
            raise RuntimeError(
                f"Expected pred to be a boolean tensor, but got dtype {pred.dtype}."
            )
        if pred.numel() != 1:
            raise RuntimeError(
                f"Expected pred to be bool or single-element tensor, but got {pred}."
            )
    if get_proxy_mode() is None:
        pytree = tensorplay.utils._pytree
        if pytree.tree_any(lambda t: not isinstance(t, Tensor), operands):
            raise RuntimeError(
                "Expect operands to be a tuple of tensors, but got "
                f"{operands}."
            )


@cond_op.py_impl("CompositeExplicitAutograd")
def cond_op_dense(pred: Any, true_fn: Callable, false_fn: Callable, operands: tuple):
    if not isinstance(operands, (tuple, list)):
        raise AssertionError(
            f"Cond operands must be a list or tuple of tensors and ints {operands}"
        )
    for operand in operands:
        if not isinstance(operand, (Tensor, int)) and not _is_capture_value(operand):
            raise AssertionError(
                f"Dense implementation operands must be a list of tensors and ints {operands}"
            )
    if isinstance(pred, Tensor):
        if pred.numel() != 1:
            raise RuntimeError(
                f"Expected pred to be a single-element tensor, but got {pred}."
            )
        take_true = bool(pred.item())
    else:
        take_true = bool(pred)
    if take_true:
        return true_fn(*operands)
    return false_fn(*operands)


class CondAutogradOp(tensorplay.autograd.Function):
    @staticmethod
    def forward(
        ctx: Any,
        pred: Any,
        true_fn: Callable,
        false_fn: Callable,
        *operands: Tensor,
    ) -> Any:
        ctx._pred = pred
        ctx._true_bw_fn = create_bw_fn(true_fn, operands)
        ctx._false_bw_fn = create_bw_fn(false_fn, operands)
        save_values_for_backward(ctx, operands)
        with _AutoDispatchBelowAutograd():
            return cond_op(pred, true_fn, false_fn, operands)

    @staticmethod
    def backward(ctx: Any, *flat_grads: Any) -> tuple[Any, ...]:
        operands = saved_values(ctx)
        args = tuple(operands) + tuple(flat_grads)
        # Each wrapper drops the non-Tensor leaves of its branch's gradient
        # tree; the mask of whichever branch the predicate selects is the
        # one populated at run time, and both share the output signature.
        true_wrapped, true_mask = create_fn_remove_none(ctx._true_bw_fn)
        false_wrapped, false_mask = create_fn_remove_none(ctx._false_bw_fn)
        grads = cond_op(ctx._pred, true_wrapped, false_wrapped, args)
        mask = true_mask if len(true_mask) else false_mask
        return (None, None, None, *fill_none_with_masks(grads, mask))


@cond_op.py_autograd_impl
def cond_autograd(pred: Any, true_fn: Callable, false_fn: Callable, operands: tuple):
    if (
        not tensorplay.is_grad_enabled()
        or not _any_requires_grad(operands)
        or not recording_whole_call()
    ):
        # Run the selected branch itself.  Its operations record their own
        # gradients, which reach every tensor the branch reads -- including
        # one it closes over rather than takes as an operand, which a formula
        # over the operands alone would leave without one.  Only a trace that
        # keeps the call whole needs the formula, so that the backward is a
        # choice between branches too and not the branch this run took.
        return cond_op_dense(pred, true_fn, false_fn, operands)
    return CondAutogradOp.apply(pred, true_fn, false_fn, *operands)


def trace_cond(
    proxy_mode: Any,
    func_overload: Callable,
    pred: Any,
    true_fn: Callable,
    false_fn: Callable,
    operands: tuple,
) -> Any:
    """Capture a ``cond`` call as one node carrying both branch subgraphs."""
    if not isinstance(operands, (list, tuple)):
        raise AssertionError(
            f"Cond operands must be a list or tuple of tensors and ints {operands}"
        )

    tracer = proxy_mode.tracer
    real_pred = _resolve_real_sample(pred, tracer)
    real_operands = tuple(
        _resolve_real_sample(o, tracer) for o in operands
    )
    # Concrete samples let the branch bodies trace against executable
    # metadata and give the node a real example output; unresolvable
    # intermediate proxies still trace (the sub-tracer hands the body fresh
    # placeholders) but skip the example.
    have_samples = real_pred is not None and not any(
        _is_capture_value(orig) and resolved is None
        for orig, resolved in zip(operands, real_operands)
    )

    with disable_proxy_modes_tracing():
        trace_operands = (
            real_operands if all(o is not None for o in real_operands) else tuple(operands)
        )
        true_graph = _maybe_reenter_make_graph(true_fn)(*trace_operands)
        false_graph = _maybe_reenter_make_graph(false_fn)(*trace_operands)

    flat_true_outs = _flat_graph_outputs(true_graph)
    flat_false_outs = _flat_graph_outputs(false_graph)
    if len(flat_true_outs) != len(flat_false_outs):
        raise RuntimeError(
            "Expected cond branches to return the same number of outputs "
            f"but got: true branch returns {len(flat_true_outs)} item(s), "
            f"false branch returns {len(flat_false_outs)} item(s)."
        )

    i, true_name = unique_graph_id(proxy_mode, prefix="true_graph")
    false_name = f"false_graph_{i}"
    true_graph.meta["hop_graph_name"] = true_name
    false_graph.meta["hop_graph_name"] = false_name

    closed_over = lift_closed_over_tensors([true_graph, false_graph], tracer)
    args = (pred, true_graph, false_graph, (*operands, *closed_over))
    proxy_args = unwrap_proxy(args)
    out_proxy = tracer.create_proxy("call_function", func_overload, proxy_args, {})

    if have_samples:
        take_true = (
            bool(real_pred.item()) if isinstance(real_pred, Tensor) else bool(real_pred)
        )
        branch = true_fn if take_true else false_fn
        with disable_proxy_modes_tracing():
            example = branch(*real_operands)
        if isinstance(example, Tensor):
            return track_tensor_tree(
                example, out_proxy, constant=None, tracer=proxy_mode.tracer
            )
    return out_proxy


def _flat_graph_outputs(graph: Any) -> list[Any]:
    """The flattened output leaves recorded by a traced subgraph."""
    pytree = tensorplay.utils._pytree
    from tensorplay.graph.node import Node

    output_node = next((n for n in graph.graph.nodes if n.op == "output"), None)
    if output_node is None:
        raise AssertionError("no output node found in traced subgraph")
    return [
        leaf
        for leaf in pytree.tree_flatten(output_node.args[0])[0]
        if isinstance(leaf, (Node, Tensor))
    ]


@cond_op.py_impl("ProxyDispatchMode")
def _cond_proxy_mode(
    mode: Any, pred: Any, true_fn: Callable, false_fn: Callable, operands: tuple
) -> Any:
    if mode is None:
        raise AssertionError("Mode should always be enabled for python fallback key")
    return trace_cond(mode, cond_op, pred, true_fn, false_fn, operands)


@cond_op.py_functionalize_impl
def cond_func(
    ctx: Any, pred: Any, true_fn: Callable, false_fn: Callable, inputs: tuple
) -> Any:
    """Functionalization rule: unwrap, check for input mutation, redispatch."""
    unwrapped_inputs = ctx.unwrap_tensors(inputs)
    unwrapped_pred = ctx.unwrap_tensors(pred)
    with ctx.redispatch_to_next():
        functional_true = ctx.functionalize(_maybe_run_with_interpreter(true_fn))
        functional_false = ctx.functionalize(_maybe_run_with_interpreter(false_fn))
        pre_dispatch = getattr(ctx, "mode", None) is not None and ctx.mode.pre_dispatch
        for branch, branch_name in [(true_fn, "cond_true"), (false_fn, "cond_false")]:
            mutates = _has_potential_branch_input_mutation(
                branch, unwrapped_inputs, pre_dispatch
            )
            if mutates:
                raise UnsupportedAliasMutationException(
                    f"Mutations detected in {branch_name}"
                )
        cond_return = cond_op(
            unwrapped_pred, functional_true, functional_false, unwrapped_inputs
        )
        return ctx.wrap_tensors(cond_return)


@register_fake(cond_op)
def cond_fake(
    pred: Any, true_fn: Callable, false_fn: Callable, operands: tuple
) -> Any:
    """Abstract evaluation: both branches run and their outputs must agree."""
    pytree = tensorplay.utils._pytree
    flat_true_outs, true_spec = pytree.tree_flatten(true_fn(*operands))
    flat_false_outs, false_spec = pytree.tree_flatten(false_fn(*operands))
    if str(true_spec) != str(false_spec):
        raise RuntimeError(
            "Unmatched output spec from cond branches: true branch tree_spec "
            f"{true_spec} vs false branch tree_spec {false_spec}."
        )
    check_meta_consistency(flat_true_outs, flat_false_outs, "true branch", "false branch")
    return pytree.tree_unflatten(flat_true_outs, true_spec)
