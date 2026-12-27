import functools
import sys
from typing import Any, NamedTuple
import warnings
import weakref

import tensorplay
import tensorplay._C._autograd as _autograd


# The fused entry handles flat positional calls.
_FAST_GRAPH = hasattr(_autograd, "setup_custom_function_graph")
_FAST_ATTACH = hasattr(_autograd, "PyNode") and hasattr(
    getattr(_autograd, "PyNode", None), "attach_outputs"
)
_PyNode = _autograd.PyNode
_setup_graph = getattr(_autograd, "setup_custom_function_graph", None)
_APPLY_ALL = getattr(_autograd, "custom_function_apply", None)
_RUN_FWD = getattr(_autograd, "run_custom_function_forward", None)

# Native transform probes cached at module load so non-vmap apply pays one
# C call and zero attribute lookups.
_TRANSFORM_CURRENT = getattr(tensorplay._C, "_transform_current", None)
_TRANSFORM_IS_BATCHED = getattr(tensorplay._C, "_transform_is_batched", None)
_TRANSFORM_BATCH_LEVEL = getattr(tensorplay._C, "_transform_batch_level", None)
_TRANSFORM_MAKE_BATCHED = getattr(tensorplay._C, "_transform_make_batched", None)
_VMAP_RANDOMNESS_NAMES = {0: "error", 1: "same", 2: "different"}


class VmapInfo(NamedTuple):
    """Metadata passed to :meth:`Function.vmap`."""

    batch_size: int
    randomness: str


def _max_batch_level(data: Any) -> int | None:
    """Highest active batch level found across tensor leaves in ``data``."""

    if _TRANSFORM_IS_BATCHED is None:
        return None
    best: int | None = None
    stack = [data]
    while stack:
        item = stack.pop()
        if isinstance(item, tensorplay.Tensor):
            if _TRANSFORM_IS_BATCHED(item):
                lvl = int(_TRANSFORM_BATCH_LEVEL(item))
                if best is None or lvl > best:
                    best = lvl
        elif isinstance(item, (list, tuple)):
            stack.extend(item)
        elif isinstance(item, dict):
            stack.extend(item.values())
    return best


def _layer_metadata(level: int, current: tuple) -> tuple[int, str]:
    """Return ``(batch_size, randomness)`` for an active vmap ``level``."""

    randomness = _VMAP_RANDOMNESS_NAMES.get(int(current[3]), "error")
    if int(current[1]) == level:
        return int(current[2]), randomness

    # For outer enclosing vmap layers, resolve both batch_size and randomness
    # from the active vmap execution frame owning ``level``.
    import sys

    frame = sys._getframe(1)
    while frame is not None:
        if frame.f_globals.get("__name__") == "tensorplay._transforms.vmap":
            loc = frame.f_locals
            if (
                "level" in loc
                and "randomness" in loc
                and "batch_size" in loc
                and isinstance(loc["level"], int)
                and int(loc["level"]) == level
            ):
                return int(loc["batch_size"]), str(loc["randomness"])
        frame = frame.f_back

    from tensorplay._transforms.vmap import active_vmap_layers

    for layer_info in reversed(active_vmap_layers()):
        if int(layer_info[0]) == level:
            layer_rand = (
                str(layer_info[2]) if len(layer_info) >= 3 else randomness
            )
            return int(layer_info[1]), layer_rand
    return int(current[2]), randomness


def _validate_vmap_returns(result: Any) -> None:
    base_msg = (
        "Expected the vmap staticmethod to have two returns, an output "
        "and out_dims with pytree structure compatible with the output. "
    )
    if not isinstance(result, tuple):
        raise RuntimeError(base_msg + f"Got a {type(result)} instead")
    if len(result) != 2:
        raise RuntimeError(base_msg + f"Got {len(result)} returns instead")


def _wrap_outputs_maintaining_identity(
    outputs: Any,
    unwrapped_inputs: Any,
    orig_inputs: Any,
    level: int,
    out_dims: Any,
) -> Any:
    """Rewrap vmap outputs at ``level``, preserving returned-input identity."""

    from tensorplay.utils._pytree import (
        _broadcast_to_and_flatten,
        arg_tree_leaves,
        tree_flatten,
        tree_unflatten,
    )

    flat_unwrapped = arg_tree_leaves(*unwrapped_inputs)
    flat_orig = arg_tree_leaves(*orig_inputs)
    unwrapped_to_orig = {
        id(unwrapped): orig
        for unwrapped, orig in zip(flat_unwrapped, flat_orig)
    }

    flat_outputs, spec = tree_flatten(outputs)
    flat_out_dims = _broadcast_to_and_flatten(out_dims, spec)
    if flat_out_dims is None:
        raise RuntimeError(
            "The autograd.Function's vmap staticmethod returned an "
            f"incompatible (output, out_dims) tuple. Expected out_dims={out_dims} "
            f"to be compatible with the structure of output ({spec})."
        )

    wrapped = []
    for output, out_dim in zip(flat_outputs, flat_out_dims):
        if not isinstance(output, tensorplay.Tensor):
            wrapped.append(output)
            continue
        if id(output) in unwrapped_to_orig:
            wrapped.append(unwrapped_to_orig[id(output)])
            continue
        if out_dim is None:
            wrapped.append(output)
            continue
        dim = int(out_dim)
        if dim < 0:
            dim += output.dim()
        if dim < 0 or dim >= output.dim():
            raise ValueError(
                f"out_dim={out_dim} is out of range for output with "
                f"{output.dim()} dimensions"
            )
        wrapped.append(_TRANSFORM_MAKE_BATCHED(output, dim, level))
    return tree_unflatten(wrapped, spec)


class _WrappedCtx:
    """Proxy context forwarding user attributes while isolating internal keys."""

    _tp_reserved_attrs: tuple[str, ...] = ("_tp_reserved_attrs", "_tp_inner_ctx")

    def __init__(self, ctx: Any) -> None:
        self._tp_inner_ctx = ctx

    def __getattr__(self, name: str) -> Any:
        return getattr(self._tp_inner_ctx, name)

    def __setattr__(self, name: str, value: Any) -> None:
        if name in type(self)._tp_reserved_attrs:
            self.__dict__[name] = value
            return
        setattr(self._tp_inner_ctx, name, value)


class _CtxWithSavedTensors(_WrappedCtx):
    """Context wrapper supplying vmapped views of saved tensors."""

    _tp_reserved_attrs = (
        "_tp_new_saved_tensors",
        "_tp_new_saved_for_forward",
        *_WrappedCtx._tp_reserved_attrs,
    )

    def __init__(
        self,
        ctx: Any,
        new_saved_tensors: Any,
        new_saved_for_forward: Any = None,
    ) -> None:
        super().__init__(ctx)
        self._tp_new_saved_tensors = new_saved_tensors
        self._tp_new_saved_for_forward = new_saved_for_forward

    @property
    def saved_tensors(self):
        return self._tp_new_saved_tensors

    @property
    def saved_for_forward(self):
        if self._tp_new_saved_for_forward is not None:
            return tuple(self._tp_new_saved_for_forward)
        return self._tp_inner_ctx.saved_for_forward


class _CtxCustomSave(_WrappedCtx):
    """Context wrapper that unwraps batched tensors when saving or marking."""

    _tp_reserved_attrs = (
        "_tp_saved_tensors_bdims",
        "_tp_saved_for_forward_bdims",
        "_tp_current_level",
        "_tp_non_diff_ids",
        "_tp_dirty_ids",
        *_WrappedCtx._tp_reserved_attrs,
    )

    def __init__(self, ctx: Any, current_level: int) -> None:
        super().__init__(ctx)
        self._tp_saved_tensors_bdims: tuple[Any, ...] = ()
        self._tp_saved_for_forward_bdims: tuple[Any, ...] = ()
        self._tp_current_level = current_level
        self._tp_non_diff_ids: set[int] = set()
        self._tp_dirty_ids: set[int] = set()

    def save_for_backward(self, *tensors) -> None:
        from tensorplay._transforms.vmap import unwrap_batched

        unwrapped, bdims = unwrap_batched(tensors, self._tp_current_level)
        self._tp_inner_ctx.save_for_backward(*unwrapped)
        self._tp_saved_tensors_bdims = bdims

    def save_for_forward(self, *tensors) -> None:
        from tensorplay._transforms.vmap import unwrap_batched

        unwrapped, bdims = unwrap_batched(tensors, self._tp_current_level)
        self._tp_inner_ctx.save_for_forward(*unwrapped)
        self._tp_saved_for_forward_bdims = bdims

    def mark_non_differentiable(self, *args) -> None:
        for arg in args:
            if not isinstance(arg, tensorplay.Tensor):
                raise RuntimeError("mark_non_differentiable only accepts Tensors")
        from tensorplay._transforms.vmap import unwrap_batched

        unwrapped, _ = unwrap_batched(args, self._tp_current_level)
        self._tp_non_diff_ids.update(id(arg) for arg in args)
        self._tp_inner_ctx.mark_non_differentiable(*unwrapped)

    def mark_dirty(self, *args) -> None:
        for arg in args:
            if not isinstance(arg, tensorplay.Tensor):
                raise RuntimeError("mark_dirty only accepts Tensor arguments")
        from tensorplay._transforms.vmap import unwrap_batched

        unwrapped, _ = unwrap_batched(args, self._tp_current_level)
        self._tp_dirty_ids.update(id(arg) for arg in args)
        self._tp_inner_ctx.mark_dirty(*unwrapped)


def _record_dirty_output(ctx: Any, tensor: Any) -> None:
    """Record a post-unwrap output tensor in ``dirty_tensors`` without re-bumping."""

    if isinstance(ctx, _CtxCustomSave):
        from tensorplay._transforms.vmap import unwrap_batched

        ctx._tp_dirty_ids.add(id(tensor))
        unwrapped, _ = unwrap_batched((tensor,), ctx._tp_current_level)
        _record_dirty_output(ctx._tp_inner_ctx, unwrapped[0])
    else:
        ctx.dirty_tensors.add(id(tensor))


def _reductify_leaf(
    grad_input: Any,
    grad_input_bdim: int | None,
    input_bdim: int | None,
    batch_size: int,
    target_shape: Any = None,
) -> Any:
    if grad_input is None:
        return None
    if grad_input_bdim is None and input_bdim is None:
        return grad_input
    if grad_input_bdim is not None and input_bdim is None:
        return grad_input.sum(grad_input_bdim)
    if grad_input_bdim is None:
        grad_input = grad_input.unsqueeze(input_bdim)
        new_shape = list(grad_input.shape)
        new_shape[input_bdim] = batch_size
        grad_input = grad_input.expand(new_shape)
        grad_input_bdim = input_bdim
    if target_shape is not None:
        unbatched_shape = tuple(
            grad_input.shape[i]
            for i in range(grad_input.dim())
            if i != grad_input_bdim
        )
        if unbatched_shape != tuple(target_shape):
            from tensorplay._transforms.apis import vmap

            return vmap(
                lambda t: t.sum_to_size(target_shape),
                in_dims=grad_input_bdim,
                out_dims=input_bdim,
            )(grad_input)
    if input_bdim != grad_input_bdim:
        grad_input = grad_input.movedim(grad_input_bdim, input_bdim)
    return grad_input


def _reductify(
    grad_input: Any,
    grad_input_bdim: Any,
    input_bdim: Any,
    batch_size: int,
    target_shapes: Any = None,
) -> tuple[Any, ...]:
    if not isinstance(grad_input, tuple):
        grad_input = (grad_input,)
    if not isinstance(grad_input_bdim, tuple):
        grad_input_bdim = (grad_input_bdim,)
    if not isinstance(input_bdim, tuple):
        input_bdim = (input_bdim,)
    if target_shapes is None:
        target_shapes = (None,) * len(grad_input)
    return tuple(
        _reductify_leaf(gi, gi_bdim, i_bdim, batch_size, maybe_shape)
        for gi, gi_bdim, i_bdim, maybe_shape in zip(
            grad_input, grad_input_bdim, input_bdim, target_shapes
        )
    )


def _unpack_vmap_outputs(outputs: tuple[Any, ...]) -> tuple[Any, Any]:
    out_dims = outputs[-1]
    if isinstance(out_dims, tuple):
        return outputs[:-1], out_dims
    return outputs[0], out_dims


def _all_dims_none(dims: Any) -> bool:
    from tensorplay.utils._pytree import tree_leaves

    return all(d is None for d in tree_leaves(dims))


def _get_tangents_in_dims(input_dims: Any, tangents: tuple[Any, ...]) -> Any:
    from tensorplay.utils._pytree import (
        arg_tree_leaves,
        tree_flatten,
        tree_unflatten,
    )

    flat_in_dims, spec = tree_flatten(input_dims)
    flat_tangents = arg_tree_leaves(*tangents)
    result = [
        None if tangent is None else in_dim
        for in_dim, tangent in zip(flat_in_dims, flat_tangents)
    ]
    return tree_unflatten(result, spec)


def _vmapify_autograd_function(
    autograd_function: type,
    in_dims: Any,
    batch_size: int,
    randomness: str,
) -> type:
    """Build a vectorized Function subclass for ``generate_vmap_rule=True``."""

    from tensorplay._transforms.vmap import restore_vmap
    from tensorplay.utils._pytree import tree_map

    uses_setup_context = autograd_function.setup_context is not _BASE_SETUP_CONTEXT
    has_jvp = autograd_function.jvp is not _BASE_JVP

    def _current_level() -> int:
        cur = _TRANSFORM_CURRENT()
        if cur is None:
            raise RuntimeError("expected an active vmap layer")
        return int(cur[1])

    def _pack_outputs(outputs: Any, out_dims: Any) -> tuple[Any, ...]:
        if isinstance(outputs, tuple):
            return (*outputs, out_dims)
        return (outputs, out_dims)

    def _backward_body(ctx: Any, key: int, grad_outputs: tuple[Any, ...]) -> tuple[Any, ...]:
        grad_outputs_ = grad_outputs[:-1]
        grad_outputs_in_dims = ctx._tp_out_dims[key]
        if not isinstance(grad_outputs_in_dims, tuple):
            grad_outputs_in_dims = (grad_outputs_in_dims,)
        grad_outputs_in_dims = tuple(
            in_dim if grad_output is not None else None
            for grad_output, in_dim in zip(grad_outputs_, grad_outputs_in_dims)
        )
        saved = ctx.saved_tensors
        saved_bdims = ctx._tp_saved_tensors_bdims_stack[key]

        def backward_no_context(inputs: Any) -> Any:
            saved_tensors, grad_outs = inputs
            wrapped_ctx = _CtxWithSavedTensors(ctx, saved_tensors)
            return autograd_function.backward(wrapped_ctx, *grad_outs)

        if _all_dims_none((saved_bdims, grad_outputs_in_dims)):
            grad_ins = backward_no_context((saved, grad_outputs_))
            grad_ins_dims = tree_map(lambda _: None, grad_ins)
        else:
            grad_ins, grad_ins_dims = restore_vmap(
                backward_no_context,
                ((saved_bdims, grad_outputs_in_dims),),
                batch_size,
                randomness,
            )((saved, grad_outputs_))
        return _reductify(
            grad_ins, grad_ins_dims, in_dims, batch_size, ctx._tp_input_shapes[key]
        )

    def _jvp_body(ctx: Any, key: int, tangents: tuple[Any, ...]) -> tuple[Any, ...]:
        saved_bwd = ctx.saved_tensors
        saved_bwd_bdims = ctx._tp_saved_tensors_bdims_stack[key]
        saved_fwd = ctx.saved_for_forward
        saved_fwd_bdims = ctx._tp_saved_for_forward_bdims_stack[key]
        tangent_in_dims = _get_tangents_in_dims(in_dims, tangents)

        def jvp_no_context(s_bwd: Any, s_fwd: Any, tgs: Any) -> Any:
            wrapped_ctx = _CtxWithSavedTensors(ctx, s_bwd, s_fwd)
            return autograd_function.jvp(wrapped_ctx, *tgs)

        if _all_dims_none((saved_bwd_bdims, saved_fwd_bdims, tangent_in_dims)):
            out_tangents = jvp_no_context(saved_bwd, saved_fwd, tangents)
            out_tangents_dims = tree_map(lambda _: None, out_tangents)
        else:
            out_tangents, out_tangents_dims = restore_vmap(
                jvp_no_context,
                (saved_bwd_bdims, saved_fwd_bdims, tangent_in_dims),
                batch_size,
                randomness,
            )(saved_bwd, saved_fwd, tangents)

        out_dims_val = ctx._tp_out_dims[key]
        reduced = _reductify(out_tangents, out_tangents_dims, out_dims_val, batch_size)
        if not isinstance(out_dims_val, tuple):
            return (reduced[0], None)
        return (*reduced, None)

    attrs: dict[str, Any] = {
        "generate_vmap_rule": True,
        "_tensorplay_python_apply": True,
    }

    if uses_setup_context:

        def forward(*operands: Any, **fwd_kwargs: Any) -> Any:
            outputs, out_dims = restore_vmap(
                autograd_function.forward, in_dims, batch_size, randomness
            )(*operands, **fwd_kwargs)
            return _pack_outputs(outputs, out_dims)

        def setup_context(ctx: Any, inputs: Any, outputs: Any) -> None:
            outputs, out_dims = _unpack_vmap_outputs(outputs)
            key = id(Generated)

            def inner(inps: Any, outs: Any) -> None:
                wrapped_ctx = _CtxCustomSave(ctx, _current_level())
                autograd_function.setup_context(wrapped_ctx, inps, outs)
                input_shapes = tuple(
                    inp.shape if isinstance(inp, tensorplay.Tensor) else None
                    for inp in inps
                )
                if not hasattr(ctx, "_tp_input_shapes"):
                    ctx._tp_input_shapes = {}
                ctx._tp_input_shapes[key] = input_shapes
                if not hasattr(ctx, "_tp_saved_tensors_bdims_stack"):
                    ctx._tp_saved_tensors_bdims_stack = {}
                ctx._tp_saved_tensors_bdims_stack[key] = (
                    wrapped_ctx._tp_saved_tensors_bdims
                )
                if not hasattr(ctx, "_tp_saved_for_forward_bdims_stack"):
                    ctx._tp_saved_for_forward_bdims_stack = {}
                ctx._tp_saved_for_forward_bdims_stack[key] = (
                    wrapped_ctx._tp_saved_for_forward_bdims
                )

            restore_vmap(inner, (in_dims, out_dims), batch_size, randomness)(
                inputs, outputs
            )
            if not hasattr(ctx, "_tp_out_dims"):
                ctx._tp_out_dims = {}
            ctx._tp_out_dims[key] = out_dims

        attrs["forward"] = staticmethod(forward)
        attrs["setup_context"] = staticmethod(setup_context)
    else:

        def forward(ctx: Any, *operands: Any, **fwd_kwargs: Any) -> Any:
            from tensorplay.utils._pytree import tree_flatten

            key = id(Generated)
            non_diff_indices: list[int] = []
            dirty_indices: list[int] = []

            def inner(*inps: Any, **inner_kwargs: Any) -> Any:
                wrapped_ctx = _CtxCustomSave(ctx, _current_level())
                result = autograd_function.forward(
                    wrapped_ctx, *inps, **inner_kwargs
                )
                input_shapes = tuple(
                    inp.shape if isinstance(inp, tensorplay.Tensor) else None
                    for inp in inps
                )
                if not hasattr(ctx, "_tp_input_shapes"):
                    ctx._tp_input_shapes = {}
                ctx._tp_input_shapes[key] = input_shapes
                if not hasattr(ctx, "_tp_saved_tensors_bdims_stack"):
                    ctx._tp_saved_tensors_bdims_stack = {}
                ctx._tp_saved_tensors_bdims_stack[key] = (
                    wrapped_ctx._tp_saved_tensors_bdims
                )
                if not hasattr(ctx, "_tp_saved_for_forward_bdims_stack"):
                    ctx._tp_saved_for_forward_bdims_stack = {}
                ctx._tp_saved_for_forward_bdims_stack[key] = (
                    wrapped_ctx._tp_saved_for_forward_bdims
                )
                if wrapped_ctx._tp_non_diff_ids or wrapped_ctx._tp_dirty_ids:
                    flat_res, _ = tree_flatten(result)
                    for idx, leaf in enumerate(flat_res):
                        if not isinstance(leaf, tensorplay.Tensor):
                            continue
                        if id(leaf) in wrapped_ctx._tp_non_diff_ids:
                            non_diff_indices.append(idx)
                        if id(leaf) in wrapped_ctx._tp_dirty_ids:
                            dirty_indices.append(idx)
                return result

            outputs, out_dims = restore_vmap(
                inner, in_dims, batch_size, randomness
            )(*operands, **fwd_kwargs)
            if non_diff_indices or dirty_indices:
                flat_outs, _ = tree_flatten(outputs)
                if non_diff_indices:
                    ctx.mark_non_differentiable(
                        *(
                            flat_outs[idx]
                            for idx in non_diff_indices
                            if isinstance(flat_outs[idx], tensorplay.Tensor)
                        )
                    )
                if dirty_indices:
                    for idx in dirty_indices:
                        out_leaf = flat_outs[idx]
                        if isinstance(out_leaf, tensorplay.Tensor):
                            _record_dirty_output(ctx, out_leaf)
            if not hasattr(ctx, "_tp_out_dims"):
                ctx._tp_out_dims = {}
            ctx._tp_out_dims[key] = out_dims
            return _pack_outputs(outputs, out_dims)

        attrs["forward"] = staticmethod(forward)

    def backward(ctx: Any, *grad_outputs: Any) -> Any:
        return _backward_body(ctx, id(Generated), grad_outputs)

    attrs["backward"] = staticmethod(backward)

    if has_jvp:

        def jvp(ctx: Any, *tangents: Any) -> Any:
            return _jvp_body(ctx, id(Generated), tangents)

        attrs["jvp"] = staticmethod(jvp)

    name = f"Vmapped{autograd_function.__name__}"
    Generated = type(name, (Function,), attrs)
    return Generated


def _apply_under_vmap(
    cls: type,
    current: tuple,
    max_level: int,
    args: tuple[Any, ...],
    kwargs: dict[str, Any],
) -> Any:
    """Dispatch ``cls.apply`` across an active vmap layer at ``max_level``."""

    from tensorplay._transforms.vmap import unwrap_batched, wrap_batched

    if kwargs and _contains_tensor(kwargs):
        raise NotImplementedError(
            "vmap on autograd.Function with kwarg-only Tensor args is not "
            f"supported. Got kwargs: {kwargs}"
        )

    has_custom_vmap = cls.vmap is not _BASE_VMAP
    if cls.generate_vmap_rule:
        if has_custom_vmap:
            raise RuntimeError(
                f"You tried to vmap over {cls.__name__}, but it has both "
                "generate_vmap_rule=True and an overridden vmap staticmethod. "
                "Please set generate_vmap_rule=False or delete the overridden "
                "vmap staticmethod to avoid ambiguity."
            )
        batch_size, randomness = _layer_metadata(max_level, current)
        unwrapped_operands, in_dims = unwrap_batched(args, max_level)
        vmapped_cls = _vmapify_autograd_function(
            cls, in_dims, batch_size, randomness
        )
        outputs = vmapped_cls.apply(*unwrapped_operands, **kwargs)
        if not isinstance(outputs, tuple):
            raise AssertionError(
                f"expected vmapped outputs to be a tuple, got {type(outputs)}"
            )
        unwrapped_out, out_dims = _unpack_vmap_outputs(outputs)
        return wrap_batched(unwrapped_out, out_dims, max_level)

    if not has_custom_vmap:
        raise RuntimeError(
            f"You tried to vmap over {cls.__name__}, but it does not have "
            "vmap support. Please override and implement the vmap "
            "staticmethod or set generate_vmap_rule=True."
        )

    batch_size, randomness = _layer_metadata(max_level, current)
    unwrapped_operands, in_dims = unwrap_batched(args, max_level)
    info = VmapInfo(batch_size=batch_size, randomness=randomness)
    result = cls.vmap(info, in_dims, *unwrapped_operands, **kwargs)
    _validate_vmap_returns(result)
    unwrapped_output, out_dims = result
    return _wrap_outputs_maintaining_identity(
        unwrapped_output, unwrapped_operands, args, max_level, out_dims
    )


def _fast_capable():
    return _FAST_GRAPH and _RUN_FWD is not None and _FAST_ATTACH


def _collect_edges(t):
    return _autograd.collect_next_edges(t)


def _materialize(ctx, grads):
    """Zero-fill missing output gradients using lazily captured outputs."""
    outputs = getattr(ctx, "_outputs", None)
    out = []
    metas = ctx._output_grad_metas
    for i, g in enumerate(grads):
        if g is not None:
            out.append(g)
            continue
        if i < len(metas):
            shape, dtype, device = metas[i]
            out.append(tensorplay.zeros(shape, dtype=dtype, device=device))
        elif outputs is not None and i < len(outputs) and outputs[i] is not None:
            o = outputs[i]
            meta = (tuple(o.shape), o.dtype, o.device)
            while len(metas) <= i:
                metas.append(None)
            metas[i] = meta
            out.append(tensorplay.zeros(shape=meta[0], dtype=meta[1],
                                        device=meta[2]))
        else:
            out.append(None)
    return out


def _make_direct_backward(ctx, cls):
    """Bind a fixed custom backward without retaining its context cycle."""

    context_ref = weakref.ref(ctx)

    def backward(*grads):
        context = context_ref()
        if context is None:
            raise RuntimeError("autograd context was released before backward")
        return cls.backward(context, *grads)

    return backward


def _is_proxy(value: Any) -> bool:
    proxy_mod = sys.modules.get("tensorplay.graph.proxy")
    if proxy_mod is None:
        return False
    proxy_cls = getattr(proxy_mod, "Proxy", None)
    return proxy_cls is not None and isinstance(value, proxy_cls)


def _find_proxy(args: tuple[Any, ...], kwargs: dict[str, Any]) -> Any:
    utils_mod = sys.modules.get("tensorplay.graph._utils")
    if utils_mod is None or getattr(utils_mod, "_TRACE_DEPTH", 0) <= 0:
        return None
    iter_proxies = getattr(utils_mod, "_iter_proxies", None)
    if iter_proxies is None:
        return None
    for proxy in iter_proxies(args):
        return proxy
    if kwargs:
        for proxy in iter_proxies(kwargs):
            return proxy
    return None


def _contains_tensor(data) -> bool:
    if isinstance(data, tensorplay.Tensor):
        return True
    if isinstance(data, dict):
        return any(_contains_tensor(v) for v in data.values())
    if isinstance(data, (list, tuple)):
        return any(_contains_tensor(item) for item in data)
    return False


def _collect_needs(data, out: list) -> None:
    """Append ``requires_grad`` per input position, recursing only into
    containers that actually hold Tensors."""
    if isinstance(data, tensorplay.Tensor):
        out.append(bool(data.requires_grad))
    elif isinstance(data, dict) and _contains_tensor(data):
        for value in data.values():
            _collect_needs(value, out)
    elif isinstance(data, (list, tuple)) and _contains_tensor(data):
        for item in data:
            _collect_needs(item, out)
    else:
        out.append(False)


class _Context:
    """
    Records information needed for computing gradients.
    """

    # Immutable per-apply defaults live on the class so the constructor
    # only allocates the mutable holders (hooks, gradient metas, sets);
    # instance assignment shadows these on first write.
    materialize_grads = True
    backward = None
    backward_fn = None
    _metadata = None
    requires_grad = False
    next_functions: tuple = ()
    _saved_values = None
    _saved_released: bool = False
    _to_save_for_backward: tuple = ()
    _to_save_for_forward: tuple = ()
    _outputs: tuple = ()

    def __init__(self):
        self.dirty_tensors = set()
        self._non_differentiable = set()
        # Outputs captured lazily for gradient materialization; metas are
        # only computed if a None grad actually arrives in backward.
        self._output_grad_metas: list = []
        # Kept as real lists: the C++ PyNode register_hook bindings append
        # into them directly.
        self._hooks: list = []
        self._prehooks: list = []

    @property
    def metadata(self):
        if self._metadata is None:
            self._metadata = {}
        return self._metadata

    @property
    def non_differentiable(self):
        return self._non_differentiable

    def release_saved(self) -> None:
        """Release saved values when the engine stops retaining the graph."""
        self._saved_released = True
        self._saved_values = None
        self._to_save_for_backward = ()

    def maybe_clear_saved_tensors(self) -> None:
        """Release saved values when this backward does not retain its graph."""
        if not _autograd._get_current_graph_task_keep_graph():
            self.release_saved()

    @property
    def to_save(self):
        return self._to_save_for_backward

    @to_save.setter
    def to_save(self, tensors):
        if not isinstance(tensors, (tuple, list)):
            raise TypeError(
                "to_save attribute is expected to be a tuple but is "
                f"{type(tensors)}")
        self.save_for_backward(*tensors)

    def register_hook(self, hook):
        """
        ``(grad_inputs, grad_outputs)`` after :meth:`Function.backward`;
        may return a replacement for ``grad_inputs``."""
        self._hooks.append(hook)

    def register_prehook(self, hook):
        """
        ``hook(grad_outputs)`` before :meth:`Function.backward` runs, where
        ``grad_outputs`` is the tuple of incoming gradients; may return a
        replacement tuple of the same length."""
        self._prehooks.append(hook)

    def _backward_entry(self, *grads):
        """Run gradient materialization, hooks, and the backward formula."""
        n_out = getattr(self, "_n_outputs", None)
        if n_out is None:
            n_out = len(self._outputs)
        if n_out == 0:
            n_out = 1
        if len(grads) > n_out:
            grads = grads[:n_out]
        if len(grads) < n_out:
            grads = grads + (None,) * (n_out - len(grads))
        for ph in self._prehooks:
            replaced = ph(grads)
            if replaced is not None:
                grads = tuple(replaced)
        engine_materializes = getattr(self, "_engine_materializes", False)
        if self.materialize_grads and not engine_materializes \
                and any(g is None for g in grads):
            grads = tuple(_materialize(self, grads))
        results = self.backward_fn(self, *grads)
        if not isinstance(results, tuple):
            results = (results,)
        n = len(results)
        n_in = len(self.needs_input_grad)
        if n != n_in and not (n > n_in and all(r is None for r in results[n_in:])):
            raise RuntimeError(
                f"function {getattr(self, '_node_name', 'Function')} returned "
                f"an incorrect number of gradients (expected {n_in}, got {n})")
        if n > n_in:
            results = results[:n_in]
        for hk in self._hooks:
            replaced = hk(results, grads)
            if replaced is not None:
                results = tuple(replaced)
        return results

    def save_for_backward(self, *tensors):
        """Save tensors or None for backward after the forward pass completes."""
        for tensor in tensors:
            if (
                tensor is not None
                and not isinstance(tensor, tensorplay.Tensor)
                and not _is_proxy(tensor)
            ):
                raise TypeError("save_for_backward only accepts Tensors or None")
        self._to_save_for_backward = tensors

    @property
    def saved_tensors(self):
        """Return the saved tensors, checking their versions when unpacked."""
        if self._saved_released:
            raise RuntimeError(_autograd._backward_twice_message())
        if self._saved_values is None:
            return self._to_save_for_backward
        return self._saved_values.unpack()

    def save_for_forward(self, *tensors):
        r"""Saves given tensors for use in the ``vjp`` computation."""
        self._to_save_for_forward = tensors

    @property
    def saved_for_forward(self):
        r"""Returns tensors saved via :meth:`save_for_forward`."""
        return tuple(self._to_save_for_forward)

    def set_materialize_grads(self, value: bool):
        r"""Sets whether None output gradients are materialized into zero tensors."""
        self.materialize_grads = value

    def mark_dirty(self, *args):
        """Increment the version of tensors modified in place during forward."""
        for arg in args:
            if not isinstance(arg, tensorplay.Tensor):
                raise RuntimeError("mark_dirty only accepts Tensor arguments")
            arg._bump_version()
            self.dirty_tensors.add(id(arg))

    def mark_non_differentiable(self, *args):
        r"""Marks outputs as non-differentiable."""
        for arg in args:
            if not isinstance(arg, tensorplay.Tensor):
                raise RuntimeError("mark_non_differentiable only accepts Tensors")
            self._non_differentiable.add(id(arg))

def once_differentiable(fn):
    r"""Decorator to make a custom autograd Function's backward run once,
    with gradients detached and grad-mode disabled inside."""

    @functools.wraps(fn)
    def wrapper(ctx, *grad_inputs):
        prev = _autograd.is_grad_enabled()
        _autograd.set_grad_enabled(False)
        try:
            detached = tuple(
                g.detach() if isinstance(g, tensorplay.Tensor) else g
                for g in grad_inputs
            )
            return fn(ctx, *detached)
        finally:
            _autograd.set_grad_enabled(prev)

    return wrapper


class FunctionMeta(type):
    """
    the ``name`` classproperty (``"<Cls>Backward"``, used for node naming)
    and a friendlier repr for subclasses."""

    def __new__(mcls, name, bases, namespace, **kwds):
        cls = super().__new__(mcls, name, bases, namespace, **kwds)
        cls._node_name = f"{name}Backward"
        return cls

    @property
    def name(cls):
        return cls._node_name


def _maybe_process_forward_ad(cls, ctx, args, output):
    """Forward-mode AD for custom Functions.

    Processes every active forward level on the current thread (outermost to
    innermost): when any input carries a tangent at a level, ``cls.jvp``
    computes the output tangents while that level is hidden so outer-level
    tangents propagate into higher-order derivatives without re-entering the
    same level.
    """
    levels = tensorplay._C._active_dual_levels()
    if not levels:
        return output

    from .forward_ad import _hide_top_dual_level, _set_fwd_grad_enabled

    outs = output if isinstance(output, (tuple, list)) else (output,)

    def _run_level(idx: int) -> None:
        lvl = levels[idx]
        grad_inputs = []
        any_fw = False

        def collect(a):
            nonlocal any_fw
            if isinstance(a, tensorplay.Tensor):
                g = tensorplay._C._fw_grad(a, lvl)
                if g.defined():
                    any_fw = True
                    grad_inputs.append(g)
                else:
                    grad_inputs.append(None)
            elif isinstance(a, (list, tuple)):
                for item in a:
                    collect(item)
            elif isinstance(a, dict):
                for v in a.values():
                    collect(v)
            else:
                grad_inputs.append(None)

        for a in args:
            collect(a)

        # Hide `lvl` while recursing into outer levels and while evaluating
        # cls.jvp for `lvl` so outer tangents flow cleanly into inner tangents.
        with _hide_top_dual_level():
            if idx > 0:
                _run_level(idx - 1)
            if not any_fw:
                return
            if idx == 0:
                with _set_fwd_grad_enabled(False):
                    tangent_outs = cls.jvp(ctx, *grad_inputs)
            else:
                tangent_outs = cls.jvp(ctx, *grad_inputs)

        if not isinstance(tangent_outs, (tuple, list)):
            tangent_outs = (tangent_outs,)
        if len(tangent_outs) != len(outs):
            raise RuntimeError(
                f"jvp for {cls.__name__} returned {len(tangent_outs)} tangents "
                f"but the forward returned {len(outs)} outputs")
        for out, t in zip(outs, tangent_outs):
            if (isinstance(out, tensorplay.Tensor) and t is not None
                    and out.defined() and t.defined()
                    and not tensorplay._C._fw_grad(out, lvl).defined()):
                tensorplay._C._set_fw_grad(out, t, lvl, False)

    _run_level(len(levels) - 1)
    return output


class Function(metaclass=FunctionMeta):
    r"""Records operation history and defines formulas for differentiating ops.


    1. Legacy style: ``forward(ctx, ...)`` / ``backward(ctx, ...)``
       (forward receives a context object).
    2. Combined-forward style: define ``forward(*args, **kwargs)``,
       ``setup_context(ctx, inputs, output)`` and use
       ``save_for_backward``/``save_for_forward`` inside ``setup_context``
       instead of receiving a ``ctx`` argument in ``forward``.
    """

    generate_vmap_rule = False

    auto_setup_ctx = False

    @staticmethod
    def forward(ctx, *args, **kwargs):
        r"""Performs the operation.

        This function is to be overridden by all subclasses. There are two ways
        to define forward:

        Usage 1 (Combined forward and ctx)::

            @staticmethod
            def forward(ctx, input1, input2):
                ...
                return output

        Usage 2 (Separated forward and ctx)::

            @staticmethod
            def forward(input1, input2):
                ...
                return output

            @staticmethod
            def setup_context(ctx, inputs, output):
                ...
        """
        raise NotImplementedError(
            "You must implement the forward function for your custom autograd Function."
        )

    @staticmethod
    def setup_context(ctx, inputs, output):
        r"""Sets up the context object (Usage 2 above).

        Arguments:
            ctx (_Context): context object to modify in-place
            inputs (tuple): inputs to :meth:`forward`
            output (Any): output of :meth:`forward`
        """
        raise NotImplementedError(
            "You must implement the setup_context function for your custom "
            "autograd Function if you define forward without a ctx argument."
        )

    @staticmethod
    def backward(ctx, *grad_outputs):
        r"""Defines a formula for differentiating the operation."""
        raise NotImplementedError(
            "You must implement either the backward or vjp method "
            "for your custom autograd Function to use it with autograd."
        )

    @staticmethod
    def jvp(ctx, *grad_inputs):
        r"""Defines a formula for computing the jacobian-vector product.

        Called by forward-mode AD when at least one input of this Function
        carries a tangent: ``grad_inputs`` holds the tangent of each input
        (``None`` for inputs without one), and the returned tangents are
        attached to the outputs one-for-one.
        """
        raise NotImplementedError(
            "You must implement the jvp method for your custom autograd "
            "Function to use it with forward-mode AD."
        )

    @staticmethod
    def vmap(info, in_dims, *args):
        r"""Defines a formula for vectorizing the operation under ``vmap``.

        Subclasses may either override this staticmethod or set
        ``generate_vmap_rule = True`` (not both).  When overridden, it receives
        a :class:`VmapInfo` ``info`` (``batch_size``, ``randomness``), an
        ``in_dims`` tuple matching ``args``, and the unwrapped ``*args``, and
        must return ``(output, out_dims)``.
        """
        raise RuntimeError(
            "You tried to vmap over a custom Function that does not have "
            "vmap support. Please override and implement the vmap "
            "staticmethod or set generate_vmap_rule=True."
        )

    @classmethod
    def apply(cls, *args, **kwargs):
        r"""Runs the operation and attaches gradient bookkeeping to outputs.

        flat arguments computes ``needs_input_grad`` and wires next-edges
        BEFORE forward; outputs are marked and attached AFTER
        ``setup_context``.  When the fused C++ apply is present the hot
        path makes a single pybind crossing that also wires the backward
        entry; otherwise a generic Python fallback runs.
        """
        proxy = _find_proxy(args, kwargs)
        if proxy is not None:
            return proxy.tracer.create_proxy("call_function", cls.apply, args, kwargs)

        if _TRANSFORM_CURRENT is not None:
            current = _TRANSFORM_CURRENT()
            if current is not None and int(current[0]) == 0:
                max_level = _max_batch_level(args)
                if max_level is not None:
                    return _apply_under_vmap(cls, current, max_level, args, kwargs)
                if kwargs and _max_batch_level(kwargs) is not None:
                    raise NotImplementedError(
                        "vmap on autograd.Function with kwarg-only Tensor "
                        f"args is not supported. Got kwargs: {kwargs}"
                    )

        uses_setup_context = cls.setup_context is not _BASE_SETUP_CONTEXT
        has_jvp = cls.jvp is not _BASE_JVP
        grad_enabled = _autograd.is_grad_enabled()

        # Containers holding Tensors need the flattening fallback below; pure
        # non-tensor containers (e.g. shape/split tuples) occupy one slot each.
        flat = True
        for a in args:
            if isinstance(a, (list, tuple, dict)) and _contains_tensor(a):
                flat = False
                break

        # ---- C++ boundary: ONE crossing ----
        # Outputs that exclude some tensor slots from tracking need the
        # Python attachment path, which honors the marked output set.
        python_apply = getattr(cls, "_tensorplay_python_apply", False)
        if (
            _APPLY_ALL is not None
            and flat
            and not kwargs
            and grad_enabled
            and not python_apply
        ):
            direct_backward = getattr(cls, "_tensorplay_direct_backward", False)
            applied = _APPLY_ALL(
                _Context,
                cls.forward,
                cls.setup_context if uses_setup_context else None,
                args,
                cls.backward,
                cls._node_name,
                has_jvp,
                direct_backward)
            if not has_jvp and not direct_backward:
                return applied
            output, ctx, _, executable, fn = applied
            if executable and direct_backward:
                ctx.backward = _make_direct_backward(ctx, cls)
            if has_jvp:
                output = _maybe_process_forward_ad(cls, ctx, args, output)
                if executable:
                    fn._save_tensors()
            return output

        fast = (
            _FAST_GRAPH and _RUN_FWD is not None and _FAST_ATTACH
            and flat and not kwargs and grad_enabled
            and not python_apply
        )

        ctx = _Context()

        # ---- unpack_input path: needs bits + next_edges pre-forward ----
        if fast:
            fn = _PyNode(ctx)
            needs, any_rg = _setup_graph(fn, args)
            needs = tuple(needs)
        else:
            needs_l: list[bool] = []
            for a in args:
                _collect_needs(a, needs_l)
            needs = tuple(needs_l)
            any_rg = any(needs)
            fn = _PyNode(ctx) if any_rg else None
        ctx.needs_input_grad = needs

        executable = grad_enabled and any_rg
        if not grad_enabled and any_rg:
            warnings.warn(
                "An output of the user-provided Function seems to not "
                "require grad while at least one input requires grad. "
                "The autograd engine will not track this op.",
                stacklevel=2,
            )

        if executable:
            ctx.requires_grad = True
            ctx.backward_fn = cls.backward
            ctx._node_name = f"{cls.__name__}Backward"

        # Run forward with grad disabled (engine semantics).  The fused
        # Crossing the C++ autograd boundary disables gradient recording for
        # the forward call, then restores the previous state.
        if fast:
            output = _RUN_FWD(
                ctx, cls.forward,
                cls.setup_context if uses_setup_context else None,
                args,
            )
        else:
            if grad_enabled:
                _autograd.set_grad_enabled(False)
            try:
                if uses_setup_context:
                    output = cls.forward(*args, **kwargs)
                else:
                    output = cls.forward(ctx, *args, **kwargs)
            finally:
                if grad_enabled:
                    _autograd.set_grad_enabled(True)

            if uses_setup_context:
                cls.setup_context(ctx, args, output)

        if not executable:
            if has_jvp:
                output = _maybe_process_forward_ad(cls, ctx, args, output)
            return output

        # choice (possibly set inside setup_context) to the ENGINE, so
        # zero-filling of missing gradient slots happens in C++.
        if fn is not None and hasattr(fn, "set_materialize_grads"):
            fn.set_materialize_grads(bool(ctx.materialize_grads))
            ctx._engine_materializes = bool(ctx.materialize_grads)

        # ---- _wrap_outputs path: mark + attach in one pass ----
        if isinstance(output, tuple):
            n_out = len(output)
        elif isinstance(output, list):
            n_out = len(output)
        else:
            n_out = 1
        ctx._n_outputs = n_out
        # The fused attach assumes edges were already wired by the fused
        # setup above; never mix fast-attach with slow wiring (or vice
        # versa) or the node reaches the engine with a wrong input arity.
        if fast:
            fn.attach_outputs(output)
        else:
            next_fns: list = []

            def connect(arg):
                if isinstance(arg, tensorplay.Tensor):
                    if arg.requires_grad:
                        edges = _collect_edges(arg)
                        if edges:
                            for e in edges:
                                fn.add_next_edge(e[0], e[1])
                                next_fns.append(e)
                        else:
                            fn.add_next_edge(None)
                            next_fns.append(None)
                    else:
                        fn.add_next_edge(None)
                        next_fns.append(None)
                elif isinstance(arg, dict) and _contains_tensor(arg):
                    for v in arg.values():
                        connect(v)
                elif isinstance(arg, (list, tuple)) and _contains_tensor(arg):
                    for item in arg:
                        connect(item)
                else:
                    fn.add_next_edge(None)
                    next_fns.append(None)

            for arg in args:
                connect(arg)
            ctx.next_functions = tuple(next_fns)

            idx = 0

            def attach_all(obj):
                nonlocal idx
                if isinstance(obj, tensorplay.Tensor):
                    if id(obj) not in ctx._non_differentiable and (
                        obj.is_floating_point() or obj.is_complex()
                    ):
                        obj.requires_grad = True
                        obj._set_grad_fn(fn, idx)
                    idx += 1
                elif isinstance(obj, (list, tuple)):
                    for o in obj:
                        attach_all(o)

            attach_all(output)

        if getattr(cls, "_tensorplay_direct_backward", False):
            ctx.backward = _make_direct_backward(ctx, cls)
        if has_jvp:
            output = _maybe_process_forward_ad(cls, ctx, args, output)
        fn._save_tensors()
        return output


# Base-class markers for the per-call style checks in apply; module-level
# so the hot path compares against a plain global instead of walking the
# base class each time.
_BASE_SETUP_CONTEXT = Function.setup_context
_BASE_JVP = Function.jvp
_BASE_VMAP = Function.vmap


class InplaceFunction(Function):
    """

    In-place operations must call ``ctx.mark_dirty`` on the mutated inputs
    inside ``forward``; this subclass exists only so historical code that
    subclasses it keeps working.
    """


class NestedIOFunction(Function):
    """

    Kept only for import compatibility; the modern contract is to define
    ``forward`` + ``backward`` on :class:`Function` directly.
    """

    def _nested_io(self, *inputs):
        raise RuntimeError("NestedIOFunction is legacy and unsupported")

    forward = _nested_io
    backward = _nested_io
