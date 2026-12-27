"""Composable function transforms, evaluated eagerly.

Every transform here takes a callable and returns a callable -- the derivative
of a function is itself a function -- which is what lets them nest.

``grad`` and ``vjp`` read the reverse-mode graph directly.  ``jvp`` and the
transforms layered on it (``jacfwd``, ``linearize``, ``hessian``) get
directional derivatives from that same graph: the vector-Jacobian product is
*linear* in its cotangent, so differentiating it with respect to that cotangent
recovers the Jacobian-vector product.  One evaluation rule set therefore serves
both directions.

Tensors handed to a transform are re-seeded as graph leaves for the duration of
the call.  Whether the results stay attached to the caller's graph depends on
whether the caller's own inputs were already differentiable -- which is what
makes ``grad(grad(f))`` compose while ``grad(f)`` applied to a plain tensor
still hands back plain tensors.
"""

from __future__ import annotations

import functools
import contextlib
import contextvars
from typing import Any, Callable, Optional, Union

import tensorplay
from tensorplay.utils._pytree import tree_flatten, tree_leaves, tree_map, tree_unflatten

from .utils import argnums_t, exposed_in
from .vmap import (
    doesnt_support_saved_tensors_hooks,
    get_chunk_sizes,
    vmap_impl,
)

__all__ = [
    "vjp",
    "jvp",
    "jacrev",
    "jacfwd",
    "hessian",
    "linearize",
    "functionalize",
    "debug_unwrap",
]

_transform_depth = contextvars.ContextVar("tensorplay_transform_depth", default=0)
_temp_leaf_scope: contextvars.ContextVar[Optional[set[int]]] = contextvars.ContextVar(
    "tensorplay_transform_temp_leaf_scope", default=None
)


@contextlib.contextmanager
def transform_increment_nesting():
    """Tracks transform nesting without changing ordinary grad mode."""
    token = _transform_depth.set(_transform_depth.get() + 1)
    try:
        yield _transform_depth.get()
    finally:
        _transform_depth.reset(token)


@contextlib.contextmanager
def _transform_temp_leaf_scope():
    """Tracks temporary leaf tensors created within one transform invocation.

    An inner transform sees only its own temporary leaves, so an enclosing
    transform's temporary leaves appear as external autograd leaves and stay
    connected to the outer graph.  On exit, the inner scope merges its
    temporary leaves into the enclosing scope so the outer transform recognizes
    them as internal ephemeral leaves rather than caller-owned parameters.
    """
    parent_scope = _temp_leaf_scope.get()
    local_scope: set[int] = set()
    token = _temp_leaf_scope.set(local_scope)
    try:
        yield local_scope
    finally:
        _temp_leaf_scope.reset(token)
        if parent_scope is not None:
            parent_scope.update(local_scope)


def _wraps_without_transform_attrs(func: Callable) -> Callable:
    """Copies user metadata while omitting transform bookkeeping fields."""

    def decorator(wrapper: Callable) -> Callable:
        result = functools.wraps(func)(wrapper)
        for name in tuple(result.__dict__):
            if name.startswith("_tensorplay_transform"):
                result.__dict__.pop(name, None)
        return result

    return decorator


def _is_differentiable(value: object) -> bool:
    return isinstance(value, tensorplay.Tensor) and value.requires_grad


def _any_differentiable(value: Any) -> bool:
    return any(_is_differentiable(leaf) for leaf in tree_leaves(value))


def _set_tensor_requires_grad(value: tensorplay.Tensor) -> tensorplay.Tensor:
    return value.requires_grad_(True)


def _wrap_tensor_for_grad(value: Any, level: int) -> Any:
    del level
    return value


def _wrap_all_tensors(value: Any, level: int) -> Any:
    return tree_map(lambda leaf: _wrap_tensor_for_grad(leaf, level), value)


def _as_tuple(value: Any) -> tuple[Any, ...]:
    return value if isinstance(value, tuple) else (value,)


def _safe_zero_index(value: tuple[Any, ...]) -> Any:
    if len(value) != 1:
        raise AssertionError(f"expected tuple of length 1, got length {len(value)}")
    return value[0]


def assert_flat_tuple_of_tensors(values: Any, api: str, argname: str) -> None:
    if not isinstance(values, tuple):
        raise RuntimeError(f"{api}: Expected {argname} to be a tuple of Tensors.")
    assert_non_empty_list_of_tensors(values, api, argname)


def safe_unpack_dual(value: Any, strict: bool = False) -> tuple[Any, Any]:
    """Unpacks a native forward-AD value, materializing an independent zero."""
    if not isinstance(value, tensorplay.Tensor):
        raise RuntimeError(
            f"jvp(f, primals, tangents): expected f(*args) to return only "
            f"tensors, got unsupported type {type(value)}"
        )
    tangent, primal = tensorplay.autograd.forward_ad.unpack_dual(value)
    if tangent is None:
        if strict:
            raise RuntimeError(
                "jvp(f, primals, tangents, strict=True): The output of f is "
                "independent of the inputs. This is not allowed with strict=True."
            )
        tangent = tensorplay.zeros_like(primal)
    return primal, tangent


# ---------------------------------------------------------------- argnums --


def _validate_and_wrap_argnum(argnum: Any, num_args: int) -> int:
    if not isinstance(argnum, int) or isinstance(argnum, bool):
        raise RuntimeError(f"argnum must be int, got: {type(argnum)}")
    if 0 <= argnum < num_args:
        return argnum
    if -num_args <= argnum < 0:
        return argnum + num_args
    raise RuntimeError(f"Got argnum={argnum}, but only {num_args} positional inputs")


def _check_unique_non_empty(argnums: argnums_t) -> None:
    if isinstance(argnums, tuple):
        if len(argnums) == 0:
            raise RuntimeError("argnums must be non-empty")
        if len(set(argnums)) != len(argnums):
            raise RuntimeError(f"argnums elements must be unique, got {argnums}")


def _validate_and_wrap_argnums(argnums: argnums_t, num_args: int) -> argnums_t:
    if isinstance(argnums, int):
        return _validate_and_wrap_argnum(argnums, num_args)
    if isinstance(argnums, tuple):
        return tuple(_validate_and_wrap_argnum(argnum, num_args) for argnum in argnums)
    raise RuntimeError(f"argnums must be int or Tuple[int, ...], got: {type(argnums)}")


def _normalize_argnums(argnums: argnums_t, num_args: int) -> argnums_t:
    """Resolves negative indices once, so slicing and substitution agree."""
    if not isinstance(argnums, (int, tuple)) or isinstance(argnums, bool):
        raise RuntimeError(f"argnums must be int or Tuple[int, ...], got: {type(argnums)}")
    argnums = _validate_and_wrap_argnums(argnums, num_args)
    _check_unique_non_empty(argnums)
    return argnums


def _slice_argnums(args: tuple[Any, ...], argnums: argnums_t, as_tuple: bool = True):
    argnums = _normalize_argnums(argnums, len(args))
    if isinstance(argnums, int):
        return (args[argnums],) if as_tuple else args[argnums]
    return tuple(args[i] for i in argnums)


def _replace_args(old_args, new_args, argnums: argnums_t):
    """Substitutes ``new_args`` back into the positions named by ``argnums``."""
    if isinstance(argnums, int):
        if len(new_args) != 1:
            raise RuntimeError(
                f"new_args should be of size 1, was of size {len(new_args)}"
            )
        return tuple(
            new_args[0] if i == argnums else old_args[i] for i in range(len(old_args))
        )
    if isinstance(argnums, tuple):
        if len(new_args) != len(argnums):
            raise RuntimeError(
                "new_args should have the same size as argnums. "
                f"Argnums size {len(argnums)}, new_args size {len(new_args)}"
            )
        replaced = list(old_args)
        for position, argnum in enumerate(argnums):
            replaced[argnum] = new_args[position]
        return tuple(replaced)
    raise RuntimeError(f"argnums must be int or Tuple[int, ...], got: {type(argnums)}")


def _as_tuple_for_replace(diff_args, argnums: argnums_t) -> tuple[Any, ...]:
    return (diff_args,) if isinstance(argnums, int) else diff_args


# ------------------------------------------------------------ graph seeding --


def _unwrap_transform_layers(value: Any) -> tuple[Any, list[tuple[int, int]]]:
    """Return the physical value and its transform layers.

    Each entry is ``(physical_dim, level)``, with the dimension measured in
    the fully unwrapped physical tensor and the layers ordered outermost
    (highest level) first.  Physical mode works on that tensor directly, so
    layer dimensions must refer to its layout rather than to the intermediate
    public shapes of the nested wrappers.
    """

    stages: list[tuple[int, int]] = []
    while isinstance(value, tensorplay.Tensor) and tensorplay._C._transform_is_batched(value):
        level = tensorplay._C._transform_batch_level(value)
        unwrapped, batch_dim = tensorplay._C._transform_unwrap(value, level)
        if batch_dim is None:
            break
        stages.append((int(batch_dim), int(level)))
        value = unwrapped
    if not stages:
        return value, []
    ndim = value.dim()
    layers: list[tuple[int, int]] = [(0, 0)] * len(stages)
    removed: list[int] = []
    for index in range(len(stages) - 1, -1, -1):
        dim, level = stages[index]
        remaining = [d for d in range(ndim) if d not in removed]
        if dim < -len(remaining) or dim >= len(remaining):
            raise RuntimeError("transform layer dimension is out of range")
        physical_dim = remaining[dim]
        layers[index] = (physical_dim, level)
        removed.append(physical_dim)
    return value, layers


def _rewrap_transform_layers(
    value: tensorplay.Tensor, layers: list[tuple[int, int]]
) -> tensorplay.Tensor:
    """Restore transform wrappers after a physical autograd operation.

    ``layers`` holds ``(physical_dim, level)`` entries for ``value``'s
    physical layout.  They are wrapped from the lowest level up, translating
    each physical dimension into the public shape of the partially rewrapped
    tensor.
    """

    if not layers:
        return value
    ordered = sorted(layers, key=lambda item: item[1], reverse=True)
    ndim = value.dim()
    # Process bottom-up (lowest level first) to find each wrapper's dimension
    # in the public shape it is applied to.
    stage_dims: list[int] = [0] * len(ordered)
    removed: list[int] = []
    for index in range(len(ordered) - 1, -1, -1):
        physical_dim, _ = ordered[index]
        if physical_dim < 0:
            physical_dim += ndim
        remaining = [d for d in range(ndim) if d not in removed]
        if physical_dim not in remaining:
            raise RuntimeError("transform layer dimension is out of range")
        stage_dims[index] = remaining.index(physical_dim)
        removed.append(physical_dim)
    for stage_dim, (_, level) in zip(reversed(stage_dims), reversed(ordered)):
        value = tensorplay._C._transform_make_batched(value, stage_dim, level)
    return value


def _forward_tangent(value: tensorplay.Tensor):
    """The value's tangent at the active forward-AD level, or ``None``."""

    from tensorplay.autograd import forward_ad

    if forward_ad.current_dual_level() < 0:
        return None
    try:
        return forward_ad.unpack_dual(value).tangent
    except RuntimeError:
        return None


def _seed_preserving_tangent(
    physical: tensorplay.Tensor,
    temp_leaf_ids: Optional[set[int]] = None,
) -> tensorplay.Tensor:
    """A fresh reverse-mode leaf that keeps the value's forward tangent.

    Detaching drops a dual's tangent along with its history, which would make
    ``jvp(grad(f))`` differentiate a function of a constant.  The tangent is
    re-attached to the fresh leaf at the same level instead, so forward mode
    sees the leaf move exactly as the value did.
    """

    tangent = _forward_tangent(physical)
    leaf = physical.detach().requires_grad_(True)
    if temp_leaf_ids is not None:
        temp_leaf_ids.add(leaf._impl_id)
    if tangent is None:
        return leaf
    from tensorplay.autograd import forward_ad

    dual_leaf = forward_ad.make_dual(leaf, tangent)
    if temp_leaf_ids is not None:
        temp_leaf_ids.add(dual_leaf._impl_id)
    return dual_leaf


def _create_differentiable(
    inps,
    api: str = "transform",
    temp_leaf_ids: Optional[set[int]] = None,
):
    """Re-seeds every tensor leaf so it can be differentiated against.

    A tensor that already requires grad is handed back untouched: it belongs to
    an enclosing graph, and detaching it would sever the composition that makes
    nested transforms work.  A forward-mode tangent is carried over to the
    fresh leaf, so a reverse transform nested inside ``jvp`` still moves with
    the tangent.
    """

    def create_differentiable(x):
        if isinstance(x, tensorplay.Tensor):
            physical, layers = _unwrap_transform_layers(x)
            if physical.requires_grad:
                differentiable = physical
            else:
                differentiable = _seed_preserving_tangent(
                    physical, temp_leaf_ids=temp_leaf_ids
                )
            return _batch_over_open_layers(differentiable, layers)
        raise ValueError(
            f"{api}: Expected all inputs to be Tensors, got {type(x)} instead"
        )

    return tree_map(create_differentiable, inps)


def _batch_over_open_layers(
    physical: tensorplay.Tensor, layers: list[tuple[int, int]]
) -> tensorplay.Tensor:
    """Rewrap a differentiable input so it is batched at every open vmap layer.

    Reverse mode runs on physical tensors.  An input that is not batched at a
    layer its outputs are batched at would receive the *sum* of every
    sample's gradient -- ``vmap(grad(loss), in_dims=(None, 0))`` would hand
    back one summed gradient instead of one per sample.  Expanding the input
    over the layer first (a view, no copy) gives each sample its own slot, so
    the physical gradient is already per sample.
    """

    from .vmap import active_vmap_layers

    open_layers = active_vmap_layers()
    present = {level for _, level in layers}
    if not open_layers or all(level in present for level, _ in open_layers):
        return _rewrap_transform_layers(physical, layers)
    value = physical
    physical_layers = list(layers)
    for level, batch_size in open_layers:
        if level in present:
            continue
        # Insert the missing batch at the front of the physical tensor; every
        # existing layer dimension moves with it.
        value = value.unsqueeze(0).expand([batch_size] + list(value.shape))
        physical_layers = [
            (dim + 1, layer_level) for dim, layer_level in physical_layers
        ]
        physical_layers.append((0, level))
    return _rewrap_transform_layers(value, physical_layers)


def _any_requires_grad(inps) -> bool:
    for leaf in tree_leaves(inps):
        if not isinstance(leaf, tensorplay.Tensor):
            continue
        physical, _ = _unwrap_transform_layers(leaf)
        if physical.requires_grad:
            return True
    return False


def _keeps_graph_for_transform(inps) -> bool:
    """Whether results must stay attached to the caller's graph/tangents.

    An enclosing reverse transform keeps its inputs differentiable; an
    enclosing forward transform carries a tangent on them that a detached
    result would lose.
    """

    from tensorplay.autograd import forward_ad

    return _any_requires_grad(inps) or forward_ad.current_dual_level() >= 0


def _has_outer_grad_dependency(
    physical: tensorplay.Tensor, temp_leaf_ids: set[int]
) -> bool:
    """Return True if ``physical`` depends on any autograd leaf outside ``temp_leaf_ids``."""
    if not physical.requires_grad:
        return False
    if not temp_leaf_ids:
        return True
    grad_fn = physical.grad_fn
    if grad_fn is None:
        return physical._impl_id not in temp_leaf_ids
    seen: set[int] = set()
    stack = [grad_fn]
    while stack:
        node = stack.pop()
        if node is None:
            continue
        ptr = node._raw_ptr()
        if ptr in seen:
            continue
        seen.add(ptr)
        var = node.variable
        if var is not None:
            if var._impl_id not in temp_leaf_ids:
                return True
            continue
        for nxt, _ in node.next_functions:
            if nxt is not None:
                stack.append(nxt)
    return False


def _undo_create_differentiable(
    inps,
    keep_graph: bool,
    *,
    temp_leaf_ids: Optional[set[int]] = None,
    preserve_outer_graph: bool = False,
):
    """Detaches results that depend solely on temporary transform leaves.

    When ``keep_graph`` is True (e.g. an active forward-AD dual level), results
    are returned untouched.  When ``preserve_outer_graph`` is True and
    ``temp_leaf_ids`` is given, any tensor whose autograd history reaches a
    leaf outside ``temp_leaf_ids`` (such as closed-over parameters, non-argnums
    differentiable arguments, or an enclosing transform's inputs) keeps its
    autograd graph intact; tensors depending only on temporary leaves are
    detached.
    """
    if keep_graph:
        return inps

    def unwrap(x):
        if not isinstance(x, tensorplay.Tensor):
            return x
        physical, layers = _unwrap_transform_layers(x)
        if (
            preserve_outer_graph
            and temp_leaf_ids is not None
            and _has_outer_grad_dependency(physical, temp_leaf_ids)
        ):
            return x
        return _rewrap_transform_layers(physical.detach(), layers)

    return tree_map(unwrap, inps)


def _broadcast_cotangent(cotangent, output):
    """The cotangent batched at every layer its output is batched at."""

    if cotangent is None or not isinstance(output, tensorplay.Tensor):
        return cotangent
    output_levels = {level for _, level in _unwrap_transform_layers(output)[1]}
    cotangent_levels = {level for _, level in _unwrap_transform_layers(cotangent)[1]}
    if output_levels <= cotangent_levels:
        return cotangent
    with tensorplay.enable_grad():
        return cotangent + tensorplay.zeros_like(_forward_free(output))


def _forward_free(value: tensorplay.Tensor) -> tensorplay.Tensor:
    """``value`` without history, keeping its transform layers."""

    physical, layers = _unwrap_transform_layers(value)
    return _rewrap_transform_layers(physical.detach(), layers)


def _autograd_grad(
    outputs,
    inputs,
    grad_outputs=None,
    retain_graph: bool = True,
    create_graph: bool = True,
):
    """``autograd.grad`` with unused inputs and non-differentiable outputs
    reported as explicit zeros instead of ``None``."""
    if grad_outputs is not None:
        # A cotangent is the same for every sample of a layer its output is
        # batched at and it is not; broadcasting it over the output (at the
        # logical level, where layers combine) gives it that layer's batch.
        grad_outputs = tuple(
            _broadcast_cotangent(cotangent, output)
            for cotangent, output in zip(grad_outputs, outputs)
        )
    physical_outputs_and_layers = tuple(_unwrap_transform_layers(out) for out in outputs)
    physical_outputs = tuple(item[0] for item in physical_outputs_and_layers)
    physical_inputs_and_layers = tuple(_unwrap_transform_layers(inp) for inp in inputs)
    physical_inputs = tuple(item[0] for item in physical_inputs_and_layers)

    if grad_outputs is None:
        diff_outputs = tuple(out for out in physical_outputs if out.requires_grad)
        physical_grad_outputs = tuple(
            tensorplay.ones_like(output)
            if original.numel() == 1 and output.numel() != 1
            else None
            for original, output in zip(outputs, physical_outputs)
            if output.requires_grad
        )
        cotangent_layers = tuple(() for _ in diff_outputs)
        diff_output_layers = tuple(
            output_layers
            for output, (_, output_layers) in zip(
                physical_outputs, physical_outputs_and_layers
            )
            if output.requires_grad
        )
    else:
        physical_cotangents_and_layers = tuple(
            (None, [])
            if cotangent is None
            else _unwrap_transform_layers(cotangent)
            for cotangent in grad_outputs
        )
        pairs = tuple(
            (out, cotangent, output_layers, cotangent_layers_for_output)
            for out, (_, output_layers), (cotangent, cotangent_layers_for_output) in zip(
                physical_outputs,
                physical_outputs_and_layers,
                physical_cotangents_and_layers,
            )
            if out.requires_grad
        )
        if len(pairs) == 0:
            diff_outputs = ()
            physical_grad_outputs = ()
            cotangent_layers = ()
            diff_output_layers = ()
        else:
            diff_outputs = tuple(pair[0] for pair in pairs)
            physical_grad_outputs = tuple(pair[1] for pair in pairs)
            cotangent_layers = tuple(pair[3] for pair in pairs)
            diff_output_layers = tuple(pair[2] for pair in pairs)

    if len(diff_outputs) == 0:
        return tuple(
            _rewrap_transform_layers(tensorplay.zeros_like(inp), layers)
            for inp, layers in physical_inputs_and_layers
        )

    output_levels = tuple(
        {level for _, level in output_layers} for output_layers in diff_output_layers
    )

    def _next_extra_level(layers):
        for output_level_set, cotangent_layer_set in zip(output_levels, layers):
            for _, level in cotangent_layer_set:
                if level not in output_level_set:
                    return level
        return None

    def _native_grad(cotangents):
        return tensorplay.autograd.grad(
            diff_outputs,
            physical_inputs,
            cotangents,
            retain_graph=retain_graph,
            create_graph=create_graph,
            allow_unused=True,
        )

    def _batched_grad(cotangents, layers):
        level = _next_extra_level(layers)
        if level is None:
            return _native_grad(cotangents)

        batch_dim = next(
            dim
            for cotangent_layers_for_output in layers
            for dim, layer_level in cotangent_layers_for_output
            if layer_level == level
        )
        batch_size = next(
            cotangent.size(batch_dim)
            for cotangent, cotangent_layers_for_output in zip(cotangents, layers)
            if cotangent is not None
            and any(layer_level == level for _, layer_level in cotangent_layers_for_output)
        )
        gradients = [[] for _ in physical_inputs]
        for index in range(batch_size):
            sliced_cotangents = []
            sliced_layers = []
            for cotangent, cotangent_layers_for_output in zip(cotangents, layers):
                matching_dim = next(
                    (
                        dim
                        for dim, layer_level in cotangent_layers_for_output
                        if layer_level == level
                    ),
                    None,
                )
                if matching_dim is None:
                    sliced_cotangents.append(cotangent)
                    sliced_layers.append(cotangent_layers_for_output)
                    continue
                sliced_cotangents.append(
                    None
                    if cotangent is None
                    else cotangent.select(matching_dim, index)
                )
                sliced_layers.append(
                    tuple(
                        (
                            dim - 1
                            if dim > matching_dim
                            else dim,
                            layer_level,
                        )
                        for dim, layer_level in cotangent_layers_for_output
                        if layer_level != level
                    )
                )
            per_sample = _batched_grad(tuple(sliced_cotangents), tuple(sliced_layers))
            for slot, gradient in zip(gradients, per_sample):
                slot.append(gradient)

        return tuple(
            tensorplay.stack(
                [
                    tensorplay.zeros_like(inp) if gradient is None else gradient
                    for gradient in per_input
                ],
                dim=0,
            )
            for per_input, (inp, _) in zip(gradients, physical_inputs_and_layers)
        )

    grad_inputs = _batched_grad(physical_grad_outputs, cotangent_layers)

    # Each extra layer is sliced sample by sample and its per-sample results
    # stacked at the front of the physical gradient; the input's own layers
    # shift right accordingly.
    extra_levels: list[int] = []
    for output_level_set, cotangent_layer_set in zip(
        output_levels, cotangent_layers
    ):
        for _, level in cotangent_layer_set:
            if level not in output_level_set and level not in extra_levels:
                extra_levels.append(level)
    extra_layer_count = len(extra_levels)
    extra_physical_layers = [
        (index, level) for index, level in enumerate(extra_levels)
    ]
    return tuple(
        _rewrap_transform_layers(
            tensorplay.zeros_like(inp) if grad_input is None else grad_input,
            extra_physical_layers
            + [
                (dim + extra_layer_count, level)
                for dim, level in layers
            ],
        )
        for grad_input, (inp, layers) in zip(
            grad_inputs, physical_inputs_and_layers
        )
    )


# ------------------------------------------------------------- assertions --


def assert_non_empty_tensor_output(output, api: str) -> None:
    if (len(output) == 1 and output[0] is None) or len(output) < 1:
        raise RuntimeError(
            f"{api}: Expected f to be a function that has non-empty output (got "
            f"output = {output})"
        )
    for out in output:
        if not isinstance(out, tensorplay.Tensor):
            raise RuntimeError(
                f"{api}: expected f(*primals) to return only tensors, got "
                f"unsupported type {type(out)}"
            )


def assert_non_empty_list_of_tensors(output, api: str, argname: str) -> None:
    if len(output) == 0:
        raise RuntimeError(f"{api}: Expected {argname} to contain at least one Tensor.")
    for out in output:
        if isinstance(out, tensorplay.Tensor):
            continue
        raise RuntimeError(f"{api}: Expected {argname} to only contain Tensors, got {type(out)}")


def assert_output_is_tensor_or_tensors(output, api: str) -> None:
    if isinstance(output, tensorplay.Tensor):
        return
    if not isinstance(output, tuple):
        raise RuntimeError(
            f"{api}: Expected output of f to be a Tensor or Tensors, got {type(output)}"
        )
    if len(output) == 0:
        raise RuntimeError(f"{api}: Expected output of f to be a non-empty tuple of Tensors.")
    for out in output:
        if isinstance(out, tensorplay.Tensor):
            continue
        raise RuntimeError(
            f"{api}: Expected output of f to be a Tensor or Tensors, got {type(out)}"
        )


def error_if_complex(func_name: str, args, is_input: bool) -> None:
    flat_args = tree_leaves(args)
    for idx, arg in enumerate(flat_args):
        if isinstance(arg, tensorplay.Tensor) and arg.is_complex():
            input_or_output = "inputs" if is_input else "outputs"
            raise RuntimeError(
                f"{func_name}: Expected all {input_or_output} to be real but "
                f"received complex tensor at flattened input idx: {idx}"
            )


def safe_unflatten(tensor, dim: int, shape):
    """``unflatten`` that also handles the zero-dimensional case."""
    if len(shape) == 0:
        if tensor.shape[dim] != 1:
            raise AssertionError("expected a singleton dimension to squeeze")
        return tensor.squeeze(dim)
    return tensor.unflatten(dim, list(shape))


def _vmap(func, in_dims=0, out_dims=0, randomness="error", *, chunk_size=None):
    @functools.wraps(func)
    def wrapped(*args, **kwargs):
        return vmap_impl(func, in_dims, out_dims, randomness, chunk_size, *args, **kwargs)

    return wrapped


# --------------------------------------------------------------------- vjp --


@exposed_in("tensorplay.func")
def vjp(func: Callable, *primals, has_aux: bool = False):
    """Evaluates ``func`` at ``primals`` and returns a function computing the
    vector-Jacobian product.

    Args:
        func (Callable): a Python function taking one or more tensor arguments.
        primals (Tensors): positional arguments to evaluate ``func`` at.  The
            returned function differentiates with respect to all of them.
        has_aux (bool): whether ``func`` returns ``(output, aux)``, where
            ``aux`` is carried through undifferentiated.

    Returns:
        ``(output, vjp_fn)``, or ``(output, vjp_fn, aux)`` when ``has_aux``.
        ``vjp_fn`` takes a cotangent with the same structure as ``output`` and
        returns the gradients with respect to ``primals``.

    Example:

        >>> x = tensorplay.randn(5)
        >>> out, vjp_fn = vjp(tensorplay.sin, x)
        >>> (grad,) = vjp_fn(tensorplay.ones_like(out))
    """
    with transform_increment_nesting():
        return _vjp_with_argnums(func, *primals, has_aux=has_aux)


@doesnt_support_saved_tensors_hooks
def _vjp_with_argnums(
    func: Callable,
    *primals,
    argnums: Optional[argnums_t] = None,
    has_aux: bool = False,
):
    from tensorplay.autograd import forward_ad

    aux: Any = None
    outer_grad_enabled = tensorplay.is_grad_enabled()
    has_dual = forward_ad.current_dual_level() >= 0
    if argnums is not None:
        argnums = _normalize_argnums(argnums, len(primals))

    with _transform_temp_leaf_scope() as temp_leaf_ids:
        with tensorplay.enable_grad():
            if argnums is None:
                diff_primals = _create_differentiable(
                    primals, "vjp(f, *primals)", temp_leaf_ids=temp_leaf_ids
                )
                call_args = diff_primals
            else:
                diff_primals = _create_differentiable(
                    _slice_argnums(primals, argnums, as_tuple=False),
                    "vjp(f, *primals)",
                    temp_leaf_ids=temp_leaf_ids,
                )
                call_args = _replace_args(
                    primals, _as_tuple_for_replace(diff_primals, argnums), argnums
                )
            primals_out = func(*call_args)

            if has_aux:
                if not (isinstance(primals_out, tuple) and len(primals_out) == 2):
                    raise RuntimeError(
                        "vjp(f, *primals): output of function f should be a tuple: "
                        "(output, aux) if has_aux is True"
                    )
                primals_out, aux = primals_out
                aux = _undo_create_differentiable(
                    aux,
                    has_dual,
                    temp_leaf_ids=temp_leaf_ids,
                    preserve_outer_graph=outer_grad_enabled,
                )

            flat_primals_out, primals_out_spec = tree_flatten(primals_out)
            assert_non_empty_tensor_output(flat_primals_out, "vjp(f, *primals)")
            flat_diff_primals, primals_spec = tree_flatten(diff_primals)
            results = _undo_create_differentiable(
                primals_out,
                has_dual,
                temp_leaf_ids=temp_leaf_ids,
                preserve_outer_graph=outer_grad_enabled,
            )

            for primal_out in flat_primals_out:
                if primal_out.is_floating_point() or primal_out.is_complex():
                    continue
                raise RuntimeError(
                    "vjp(f, ...): All outputs of f must be floating-point or complex "
                    f"Tensors, got Tensor with dtype {primal_out.dtype}"
                )

    def wrapper(cotangents, retain_graph: bool = True, create_graph: Optional[bool] = None):
        wrapper_has_dual = forward_ad.current_dual_level() >= 0
        if create_graph is None:
            effective_create_graph = tensorplay.is_grad_enabled() or wrapper_has_dual
        else:
            effective_create_graph = bool(create_graph)
        flat_cotangents, cotangents_spec = tree_flatten(cotangents)
        if primals_out_spec != cotangents_spec:
            raise RuntimeError(
                "Expected pytree structure of cotangents to be the same as "
                f"pytree structure of outputs to the function. cotangents: "
                f"{cotangents_spec}, primal output: {primals_out_spec}"
            )
        result = _autograd_grad(
            flat_primals_out,
            flat_diff_primals,
            flat_cotangents,
            retain_graph=retain_graph,
            create_graph=effective_create_graph,
        )
        result = _undo_create_differentiable(
            result,
            wrapper_has_dual,
            temp_leaf_ids=temp_leaf_ids,
            preserve_outer_graph=effective_create_graph,
        )
        return tree_unflatten(result, primals_spec)

    if has_aux:
        return results, wrapper, aux
    return results, wrapper


# ------------------------------------------------------------ basis vectors --


def _chunked_standard_basis_for_(tensors, tensor_numels, chunk_size: Optional[int] = None):
    """Yields the identity basis over the concatenated flattened ``tensors``.

    Each yielded chunk holds ``chunk`` rows of that identity, reshaped so that
    row ``i`` has the shape of the tensor it belongs to.  Splitting the basis
    into chunks bounds the peak memory of a Jacobian computation without
    changing its result.
    """
    if len(tensors) != len(tensor_numels):
        raise AssertionError("tensors and tensor_numels must have the same length")
    if len(tensors) == 0:
        raise AssertionError("expected at least one tensor")
    if chunk_size is not None and chunk_size <= 0:
        raise AssertionError("chunk_size must be positive")

    total_numel = sum(tensor_numels)
    if chunk_size is not None and chunk_size < total_numel:
        chunk_numels = get_chunk_sizes(total_numel, chunk_size)
    else:
        chunk_size = total_numel
        chunk_numels = [total_numel]

    starts = []
    running = 0
    for numel in tensor_numels:
        starts.append(running)
        running += numel

    for chunk_idx, chunk_numel in enumerate(chunk_numels):
        row_offset = chunk_idx * chunk_size
        chunks = []
        for tensor, numel, start in zip(tensors, tensor_numels, starts):
            rows = tensorplay.arange(
                row_offset, row_offset + chunk_numel, device=tensor.device
            ).reshape([chunk_numel, 1])
            cols = tensorplay.arange(
                start, start + numel, device=tensor.device
            ).reshape([1, numel])
            block = (rows == cols).to(tensor.dtype)
            chunks.append(block.reshape([chunk_numel] + list(tensor.shape)))
        yield tuple(chunks)


def _construct_standard_basis_for(tensors, tensor_numels):
    """The whole identity basis in one chunk."""
    for chunk in _chunked_standard_basis_for_(tensors, tensor_numels, chunk_size=None):
        return chunk
    raise AssertionError("unreachable: the basis generator always yields once")


def _regroup_jacobians(flat_jac, flat_primals, flat_output, flat_output_numels):
    """Turns one stacked Jacobian per input into one Jacobian per (output, input).

    ``flat_jac[i]`` arrives with shape ``(sum(output numels), *primal_i.shape)``:
    every basis cotangent stacked along the leading axis.  Splitting that axis
    per output and restoring each output's own shape gives the usual
    ``(*out.shape, *in.shape)`` layout.
    """
    per_input = []
    for primal, jac in zip(flat_primals, flat_jac):
        pieces = jac.split(list(flat_output_numels), dim=0)
        per_input.append(
            [
                safe_unflatten(piece, 0, out.shape)
                for out, piece in zip(flat_output, pieces)
            ]
        )
    return tuple(
        tuple(per_input[i][o] for i in range(len(flat_primals)))
        for o in range(len(flat_output))
    )


# ------------------------------------------------------------------ jacrev --


@exposed_in("tensorplay.func")
def jacrev(
    func: Callable,
    argnums: Union[int, tuple[int, ...]] = 0,
    *,
    has_aux: bool = False,
    chunk_size: Optional[int] = None,
    _preallocate_and_copy: bool = False,
):
    """Returns a function computing the Jacobian of ``func`` by reverse mode.

    Reverse mode costs one backward pass per *output* element, so ``jacrev`` is
    the cheaper direction when the output is smaller than the input.

    Args:
        func (Callable): a Python function returning one or more tensors.
        argnums (int or Tuple[int]): which positional arguments to
            differentiate with respect to.  Default: 0.
        has_aux (bool): whether ``func`` returns ``(output, aux)``.
        chunk_size (int, optional): compute the Jacobian ``chunk_size`` rows at
            a time to bound peak memory.  ``None`` computes it in one shot.

    Example:

        >>> jacobian = jacrev(tensorplay.sin)(tensorplay.randn(5))
        >>> jacobian.shape
        tensorplay.Size(5, 5)
    """
    if not (chunk_size is None or chunk_size > 0):
        raise ValueError("jacrev: `chunk_size` should be greater than 0.")

    @_wraps_without_transform_attrs(func)
    def wrapper_fn(*args):
        from tensorplay.autograd import forward_ad

        with transform_increment_nesting(), _transform_temp_leaf_scope():
            create_graph = (
                tensorplay.is_grad_enabled() or forward_ad.current_dual_level() >= 0
            )
            error_if_complex("jacrev", args, is_input=True)
            vjp_out = _vjp_with_argnums(func, *args, argnums=argnums, has_aux=has_aux)
            if has_aux:
                output, vjp_fn, aux = vjp_out
            else:
                output, vjp_fn = vjp_out

            flat_output, output_spec = tree_flatten(output)
            error_if_complex("jacrev", flat_output, is_input=False)
            flat_output_numels = tuple(out.numel() for out in flat_output)

            primals = _slice_argnums(args, argnums)
            flat_primals, primals_spec = tree_flatten(primals)

            def cotangent_pass(basis_chunk):
                basis = tree_unflatten(list(basis_chunk), output_spec)
                return vjp_fn(basis, retain_graph=True, create_graph=create_graph)

            stacked = None
            for basis_chunk in _chunked_standard_basis_for_(
                flat_output, flat_output_numels, chunk_size=chunk_size
            ):
                if chunk_size == 1:
                    basis = tree_unflatten(
                        [piece.squeeze(0) for piece in basis_chunk], output_spec
                    )
                    chunk_jac = tree_leaves(
                        vjp_fn(basis, retain_graph=True, create_graph=create_graph)
                    )
                    chunk_jac = [piece.unsqueeze(0) for piece in chunk_jac]
                else:
                    chunk_jac = tree_leaves(_vmap(cotangent_pass)(tuple(basis_chunk)))
                if stacked is None:
                    stacked = [[piece] for piece in chunk_jac]
                else:
                    for slot, piece in zip(stacked, chunk_jac):
                        slot.append(piece)
            if stacked is None:
                raise RuntimeError("jacrev: unable to construct an output basis")
            if _preallocate_and_copy and len(stacked) > 0 and len(stacked[0]) > 1:
                flat_jac = []
                for pieces, primal in zip(stacked, flat_primals):
                    total_rows = sum(piece.shape[0] for piece in pieces)
                    result = tensorplay.zeros(
                        [total_rows] + list(primal.shape),
                        dtype=primal.dtype,
                        device=primal.device,
                    )
                    offset = 0
                    for piece in pieces:
                        width = piece.shape[0]
                        result[offset : offset + width].copy_(piece)
                        offset += width
                    flat_jac.append(result)
            else:
                flat_jac = [
                    pieces[0] if len(pieces) == 1 else tensorplay.cat(pieces, dim=0)
                    for pieces in stacked
                ]

            jac_outs_ins = _regroup_jacobians(
                flat_jac, flat_primals, flat_output, flat_output_numels
            )
            jac_outs_ins = tuple(
                tree_unflatten(list(jac_ins), primals_spec) for jac_ins in jac_outs_ins
            )
            if isinstance(argnums, int):
                jac_outs_ins = tuple(jac_ins[0] for jac_ins in jac_outs_ins)

            result = tree_unflatten(list(jac_outs_ins), output_spec)
            if has_aux:
                return result, aux
            return result

    return wrapper_fn


# --------------------------------------------------------------------- jvp --


@exposed_in("tensorplay.func")
def jvp(
    func: Callable,
    primals: Any,
    tangents: Any,
    *,
    strict: bool = False,
    has_aux: bool = False,
):
    """Evaluates ``func`` at ``primals`` together with its directional
    derivative along ``tangents``.

    Args:
        func (Callable): a Python function taking one or more tensor arguments.
        primals (Tensors): a tuple of positional arguments to evaluate at.
        tangents (Tensors): the direction to differentiate along.  Must have
            the same python structure, shapes and dtypes as ``primals``.
        strict (bool): raise instead of returning zeros when the output turns
            out to be independent of the inputs.
        has_aux (bool): whether ``func`` returns ``(output, aux)``.

    Returns:
        ``(output, jvp_out)``, or ``(output, jvp_out, aux)`` when ``has_aux``.

    Example:

        >>> x = tensorplay.randn(5)
        >>> out, tangent_out = jvp(tensorplay.sin, (x,), (tensorplay.ones(5),))
    """
    if not isinstance(primals, tuple):
        raise RuntimeError(
            f"jvp(f, primals, tangents): Expected primals to be a tuple. "
            f"E.g. it should be valid to call f(*primals)."
        )
    diff_args = primals
    flat_primals, primals_spec = tree_flatten(diff_args)
    flat_tangents, tangents_spec = tree_flatten(tangents)
    if primals_spec != tangents_spec:
        raise RuntimeError(
            "jvp(f, primals, tangents): Expected primals and tangents to have "
            "the same python structure. For example, if primals is a tuple of "
            "3 tensors, tangents also must be. Got primals with structure "
            f"{primals_spec} and tangents with structure {tangents_spec}"
        )
    with transform_increment_nesting():
        return _jvp_with_argnums(
            func,
            *primals,
            tangents=tangents,
            argnums=None,
            strict=strict,
            has_aux=has_aux,
        )


def _jvp_with_argnums(
    func: Callable,
    *primals,
    tangents,
    argnums: Optional[argnums_t] = None,
    strict: bool = False,
    has_aux: bool = False,
):
    """The Jacobian-vector product, computed in true forward mode.

    Every differentiable primal is paired with its tangent as a dual tensor
    inside an active forward-AD level; the function then runs on the duals
    and each output's forward gradient is the Jacobian-vector product.  A
    single pass over ``func`` computes both the primal outputs and their
    tangents -- no backward graph and no second evaluation is needed.
    """
    from tensorplay.autograd.forward_ad import (
        _set_fwd_grad_enabled,
        dual_level,
        make_dual,
        unpack_dual,
    )

    if not isinstance(tangents, tuple):
        raise RuntimeError(
            "jvp(f, primals, tangents): Expected tangents to be a tuple of Tensors"
        )
    aux: Any = None

    if argnums is None:
        diff_primals = primals
    else:
        argnums = _normalize_argnums(argnums, len(primals))
        # as_tuple keeps the structure the same whether argnums is an int or a
        # tuple, so the tangents supplied by jacfwd always line up.
        diff_primals = _slice_argnums(primals, argnums)
    flat_primals, primals_spec = tree_flatten(diff_primals)
    flat_tangents, tangents_spec = tree_flatten(tangents)
    if primals_spec != tangents_spec:
        raise RuntimeError(
            "jvp(f, primals, tangents): Expected primals and tangents to have "
            f"the same python structure. Got primals with structure "
            f"{primals_spec} and tangents with structure {tangents_spec}"
        )
    assert_non_empty_list_of_tensors(flat_primals, "jvp(f, primals, tangents)", "primals")
    assert_non_empty_list_of_tensors(flat_tangents, "jvp(f, primals, tangents)", "tangents")

    for index, (primal, tangent) in enumerate(zip(flat_primals, flat_tangents)):
        if primal.shape != tangent.shape:
            raise RuntimeError(
                f"jvp(f, primals, tangents): tangent at flattened index {index} "
                f"has shape {tangent.shape}, but the corresponding primal has "
                f"shape {primal.shape}"
            )
        if primal.dtype != tangent.dtype:
            raise RuntimeError(
                f"jvp(f, primals, tangents): tangent at flattened index {index} "
                f"has dtype {tangent.dtype}, but the corresponding primal has "
                f"dtype {primal.dtype}"
            )

    from tensorplay.autograd import forward_ad as _forward_ad

    if _forward_ad.current_dual_level() >= 0:
        # A forward level is already open (``jvp(jvp(f))``, ``jacfwd(jacfwd)``):
        # the inner product is taken in reverse mode, where it nests freely,
        # and the enclosing forward level differentiates that computation.
        return _jvp_by_double_vjp(
            func, primals, flat_primals, primals_spec, flat_tangents,
            argnums=argnums, strict=strict, has_aux=has_aux,
        )

    with dual_level(), _set_fwd_grad_enabled(True):
        duals = tuple(
            make_dual(primal, tangent)
            for primal, tangent in zip(flat_primals, flat_tangents)
        )
        if argnums is None:
            call_args = duals
        else:
            call_args = _replace_args(primals, duals, argnums)
        results = func(*call_args)

        if has_aux:
            if not (isinstance(results, tuple) and len(results) == 2):
                raise RuntimeError(
                    "jvp(f, primals, tangents): output of function f should be a "
                    "tuple: (output, aux) if has_aux is True"
                )
            results, aux = results
            aux = tree_map(
                lambda x: unpack_dual(x).primal
                if isinstance(x, tensorplay.Tensor) else x,
                aux,
            )

        flat_results, results_spec = tree_flatten(results)
        assert_non_empty_tensor_output(flat_results, "jvp(f, primals, tangents)")

        primal_outs = []
        tangent_outs = []
        independent = []
        for out in flat_results:
            primal, tangent = unpack_dual(out)
            independent.append(tangent is None)
            if tangent is None:
                # The output does not depend on any dual input, so its
                # Jacobian-vector product is zero.
                tangent = tensorplay.zeros_like(primal)
            primal_outs.append(primal)
            tangent_outs.append(tangent)

        if strict and any(independent):
            raise RuntimeError(
                "jvp(f, primals, tangents, strict=True): The output of f is "
                "independent of the inputs. This is not allowed with strict=True."
            )

        primals_out = tree_unflatten(primal_outs, results_spec)
        jvp_out = tree_unflatten(tangent_outs, results_spec)

    if has_aux:
        return primals_out, jvp_out, aux
    return primals_out, jvp_out


# ------------------------------------------------------------------ jacfwd --


def _physical_zeros_like(value: tensorplay.Tensor, *, requires_grad: bool) -> tensorplay.Tensor:
    """Zeros laid out like ``value``, carrying the same transform layers."""

    physical, layers = _unwrap_transform_layers(value)
    zeros = tensorplay.zeros_like(_forward_primal(physical))
    if requires_grad:
        zeros.requires_grad_(True)
    return _rewrap_transform_layers(zeros, layers)


def _forward_primal(value: tensorplay.Tensor) -> tensorplay.Tensor:
    from tensorplay.autograd import forward_ad

    if forward_ad.current_dual_level() < 0:
        return value.detach()
    try:
        return forward_ad.unpack_dual(value).primal.detach()
    except RuntimeError:
        return value.detach()


def _jvp_by_double_vjp(
    func: Callable,
    primals: tuple,
    flat_primals: list,
    primals_spec: Any,
    flat_tangents: list,
    *,
    argnums: Optional[argnums_t],
    strict: bool,
    has_aux: bool,
):
    """The Jacobian-vector product as the transpose of a vector-Jacobian product.

    ``g(u) = J^T u`` is linear in ``u``, so its own vector-Jacobian product
    against the tangent is ``(J^T)^T t = J t``.  Both products are reverse-mode
    passes, which nest under any number of enclosing transforms -- an open
    forward level included, since forward tangents flow through the backward
    operations as through any other.  The primals are shifted by a zero that
    requires grad rather than detached, so whatever tangent or history they
    already carry for an enclosing transform stays attached.
    """

    aux: Any = None
    with tensorplay.enable_grad():
        seeds = [_physical_zeros_like(p, requires_grad=True) for p in flat_primals]
        shifted = [p + s for p, s in zip(flat_primals, seeds)]
        shifted_tree = tree_unflatten(shifted, primals_spec)
        if argnums is None:
            call_args = tuple(shifted_tree)
        else:
            call_args = _replace_args(
                primals, _as_tuple_for_replace(
                    shifted_tree if isinstance(argnums, tuple) else shifted_tree[0],
                    argnums,
                ), argnums,
            )
        results = func(*call_args)
        if has_aux:
            if not (isinstance(results, tuple) and len(results) == 2):
                raise RuntimeError(
                    "jvp(f, primals, tangents): output of function f should be a "
                    "tuple: (output, aux) if has_aux is True"
                )
            results, aux = results
        flat_results, results_spec = tree_flatten(results)
        assert_non_empty_tensor_output(flat_results, "jvp(f, primals, tangents)")
        dependent = [
            _unwrap_transform_layers(out)[0].requires_grad for out in flat_results
        ]
        if strict and not all(dependent):
            raise RuntimeError(
                "jvp(f, primals, tangents, strict=True): The output of f is "
                "independent of the inputs. This is not allowed with strict=True."
            )
        cotangents = [
            _physical_zeros_like(out, requires_grad=True) for out in flat_results
        ]
        transposed = _autograd_grad(
            tuple(flat_results), tuple(seeds), tuple(cotangents),
            retain_graph=True, create_graph=True,
        )
        tangent_outs = _autograd_grad(
            tuple(transposed), tuple(cotangents), tuple(flat_tangents),
            retain_graph=True, create_graph=True,
        )
    primals_out = tree_unflatten(list(flat_results), results_spec)
    jvp_out = tree_unflatten(list(tangent_outs), results_spec)
    if has_aux:
        return primals_out, jvp_out, aux
    return primals_out, jvp_out


@exposed_in("tensorplay.func")
def jacfwd(
    func: Callable,
    argnums: argnums_t = 0,
    has_aux: bool = False,
    *,
    randomness: str = "error",
):
    """Returns a function computing the Jacobian of ``func`` by forward mode.

    Forward mode costs one pass per *input* element, so ``jacfwd`` is the
    cheaper direction when the input is smaller than the output -- the mirror
    image of :func:`jacrev`.

    Args:
        func (Callable): a Python function returning one or more tensors.
        argnums (int or Tuple[int]): which positional arguments to
            differentiate with respect to.  Default: 0.
        has_aux (bool): whether ``func`` returns ``(output, aux)``.
        randomness (str): how the underlying map treats random operations;
            one of ``"error"``, ``"different"`` or ``"same"``.

    Example:

        >>> jacobian = jacfwd(tensorplay.sin)(tensorplay.randn(5))
    """

    @_wraps_without_transform_attrs(func)
    def wrapper_fn(*args):
        with transform_increment_nesting():
            error_if_complex("jacfwd", args, is_input=True)
            primals = args if argnums is None else _slice_argnums(args, argnums)
            flat_primals, primals_spec = tree_flatten(primals)
            flat_primals_numels = tuple(primal.numel() for primal in flat_primals)
            flat_basis = _construct_standard_basis_for(flat_primals, flat_primals_numels)
            basis = tree_unflatten(list(flat_basis), primals_spec)

            def push_jvp(basis):
                output = _jvp_with_argnums(
                    func, *args, tangents=basis, argnums=argnums, has_aux=has_aux
                )
                if has_aux:
                    _, jvp_out, aux = output
                    return jvp_out, aux
                _, jvp_out = output
                return jvp_out

            results = _vmap(push_jvp, randomness=randomness)(basis)
            if has_aux:
                results, aux = results
                aux = tree_map(lambda first_el: first_el[0], aux)

            jac_outs, spec = tree_flatten(results)
            error_if_complex("jacfwd", jac_outs, is_input=False)
            jac_outs_ins = tuple(
                tuple(
                    safe_unflatten(jac_out_in, -1, primal.shape)
                    for primal, jac_out_in in zip(
                        flat_primals,
                        jac_out.movedim(0, -1).split(list(flat_primals_numels), dim=-1),
                    )
                )
                for jac_out in jac_outs
            )
            jac_outs_ins = tuple(
                tree_unflatten(list(jac_ins), primals_spec) for jac_ins in jac_outs_ins
            )
            if isinstance(argnums, int):
                jac_outs_ins = tuple(jac_ins[0] for jac_ins in jac_outs_ins)

            result = tree_unflatten(list(jac_outs_ins), spec)
            if has_aux:
                return result, aux
            return result

    return wrapper_fn


# ----------------------------------------------------------------- hessian --


@exposed_in("tensorplay.func")
def hessian(func: Callable, argnums: argnums_t = 0):
    """Returns a function computing the Hessian of ``func``.

    Uses forward-over-reverse differentiation (``jacfwd(jacrev(func))``) by
    default and falls back to reverse-over-reverse (``jacrev(jacrev(func))``)
    when forward-mode AD raises :exc:`NotImplementedError`.

    Example:

        >>> def f(x):
        ...     return x.sin().sum()
        >>> hess = hessian(f)(tensorplay.randn(5))
        >>> hess.shape
        tensorplay.Size(5, 5)
    """
    fwd_over_rev = jacfwd(jacrev(func, argnums), argnums)
    rev_over_rev = jacrev(jacrev(func, argnums), argnums)

    @_wraps_without_transform_attrs(func)
    def wrapper_fn(*args):
        from tensorplay.autograd import forward_ad as _forward_ad

        if _forward_ad.current_dual_level() >= 0 or _any_requires_grad(
            _slice_argnums(args, argnums)
        ):
            return rev_over_rev(*args)
        try:
            return fwd_over_rev(*args)
        except NotImplementedError:
            return rev_over_rev(*args)

    return wrapper_fn


# --------------------------------------------------------------- linearize --


@exposed_in("tensorplay.func")
def linearize(func: Callable, *primals) -> tuple[Any, Callable]:
    """Evaluates ``func`` at ``primals`` and returns its linear approximation
    there.

    The primal evaluation happens once, here; the returned ``jvp_fn`` reuses
    that linearization, so applying it to many tangents costs only the tangent
    passes.  Use it in place of repeated :func:`jvp` calls at a fixed point.

    Returns:
        ``(output, jvp_fn)``.  ``jvp_fn`` takes tangents matching the structure
        of ``primals`` and returns the directional derivative of the output.

    Example:

        >>> x = tensorplay.randn(5)
        >>> out, jvp_fn = linearize(tensorplay.sin, x)
        >>> tangent_out = jvp_fn(tensorplay.ones(5))
    """
    from tensorplay.autograd import forward_ad

    flat_primals, primals_spec = tree_flatten(primals)
    assert_non_empty_list_of_tensors(flat_primals, "linearize(f, *primals)", "primals")
    outer_grad_enabled = tensorplay.is_grad_enabled()
    has_dual = forward_ad.current_dual_level() >= 0

    with transform_increment_nesting(), _transform_temp_leaf_scope() as temp_leaf_ids:
        with tensorplay.enable_grad():
            flat_diff_primals = list(
                _create_differentiable(
                    flat_primals,
                    "linearize(f, *primals)",
                    temp_leaf_ids=temp_leaf_ids,
                )
            )
            primals_out = func(*tree_unflatten(flat_diff_primals, primals_spec))
            flat_primals_out, primals_out_spec = tree_flatten(primals_out)
            assert_non_empty_tensor_output(flat_primals_out, "linearize(f, *primals)")
            placeholders = tuple(
                tensorplay.zeros_like(out).requires_grad_(True)
                for out in flat_primals_out
            )
            for placeholder in placeholders:
                temp_leaf_ids.add(placeholder._impl_id)
            cotangent_map = _autograd_grad(
                flat_primals_out, flat_diff_primals, placeholders, create_graph=True
            )
        output = _undo_create_differentiable(
            primals_out,
            has_dual,
            temp_leaf_ids=temp_leaf_ids,
            preserve_outer_graph=outer_grad_enabled,
        )

    def jvp_fn(*tangents):
        flat_tangents, tangents_spec = tree_flatten(tangents)
        if tangents_spec != primals_spec:
            raise RuntimeError(
                "linearize(f, *primals)(*tangents): Expected tangents to have "
                f"the same python structure as primals. Got primals with "
                f"structure {primals_spec} and tangents with structure "
                f"{tangents_spec}"
            )
        for primal, tangent in zip(flat_primals, flat_tangents):
            if primal.shape != tangent.shape:
                raise RuntimeError(
                    "linearize(f, *primals)(*tangents): Expected tangents to "
                    f"have the same shape as primals. Got shape {tangent.shape} "
                    f"for a primal of shape {primal.shape}"
                )
        jvp_has_dual = forward_ad.current_dual_level() >= 0
        jvp_grad_enabled = tensorplay.is_grad_enabled()
        need_create_graph = jvp_grad_enabled or jvp_has_dual
        with tensorplay.enable_grad():
            flat_jvp_out = _autograd_grad(
                cotangent_map,
                placeholders,
                flat_tangents,
                retain_graph=True,
                create_graph=need_create_graph,
            )
        return _undo_create_differentiable(
            tree_unflatten(list(flat_jvp_out), primals_out_spec),
            jvp_has_dual,
            temp_leaf_ids=temp_leaf_ids,
            preserve_outer_graph=jvp_grad_enabled,
        )

    return output, jvp_fn


# ---------------------------------------------------------- functionalize --


import inspect as _inspect
import operator as _operator


_active_functionalize_modes: contextvars.ContextVar[tuple[Any, ...]] = (
    contextvars.ContextVar("tensorplay_active_functionalize_modes", default=())
)


class _AliasBox:
    """Mutable cell holding the latest functional tensor for one logical buffer."""

    __slots__ = ("current", "gen", "handles")

    def __init__(self, tensor: tensorplay.Tensor) -> None:
        self.current = tensor
        self.gen = 0
        self.handles: list[Any] = []


def _is_batched_tensor(value: Any) -> bool:
    return isinstance(value, tensorplay.Tensor) and bool(
        tensorplay._C._transform_is_batched(value)
    )


def _logical_to_physical_dim(
    dim: int,
    logical_ndim: int,
    layers: list[tuple[int, int]],
    physical_ndim: int,
) -> int:
    norm = dim + logical_ndim if dim < 0 else dim
    if norm < 0 or norm >= logical_ndim:
        raise IndexError(
            f"Dimension out of range (expected to be in range of "
            f"[{-logical_ndim}, {logical_ndim - 1}], but got {dim})"
        )
    bdims = {bdim for bdim, _ in layers}
    non_batch = [d for d in range(physical_ndim) if d not in bdims]
    return non_batch[norm]


def _align_batched_pair(
    parent: tensorplay.Tensor, other: tensorplay.Tensor
) -> tuple[tensorplay.Tensor, tensorplay.Tensor, list[tuple[int, int]]]:
    """Unwrap both tensors and align their batch dimensions at front axes ``0..k-1``."""
    p_phys, p_layers = _unwrap_transform_layers(parent)
    s_phys, s_layers = _unwrap_transform_layers(other)

    level_sizes: dict[int, int] = {}
    for bdim, lvl in p_layers:
        level_sizes[lvl] = int(p_phys.shape[bdim])
    for bdim, lvl in s_layers:
        level_sizes.setdefault(lvl, int(s_phys.shape[bdim]))
    ordered = sorted(level_sizes.items(), key=lambda item: item[0], reverse=True)

    def _move_to_front(
        phys: tensorplay.Tensor, layers: list[tuple[int, int]]
    ) -> tensorplay.Tensor:
        cur = phys
        cur_map = {lvl: bdim for bdim, lvl in layers}
        for target_pos, (lvl, bsz) in enumerate(ordered):
            if lvl in cur_map:
                src_pos = cur_map[lvl]
                if src_pos != target_pos:
                    cur = tensorplay.movedim(cur, src_pos, target_pos)
                    for k_lvl, pos in list(cur_map.items()):
                        if k_lvl == lvl:
                            cur_map[k_lvl] = target_pos
                        elif target_pos <= pos < src_pos:
                            cur_map[k_lvl] = pos + 1
                        elif src_pos < pos <= target_pos:
                            cur_map[k_lvl] = pos - 1
            else:
                cur = cur.unsqueeze(target_pos)
                new_shape = list(cur.shape)
                new_shape[target_pos] = bsz
                cur = cur.expand(new_shape)
                for k_lvl, pos in list(cur_map.items()):
                    if pos >= target_pos:
                        cur_map[k_lvl] = pos + 1
                cur_map[lvl] = target_pos
        return cur

    p_front = _move_to_front(p_phys, p_layers)
    s_front = _move_to_front(s_phys, s_layers)
    out_layers = [(idx, lvl) for idx, (lvl, _) in enumerate(ordered)]
    return p_front, s_front, out_layers


def _batch_safe_full_like(
    target: tensorplay.Tensor, fill_value: Any
) -> tensorplay.Tensor:
    if _is_batched_tensor(target):
        phys, layers = _unwrap_transform_layers(target)
        return _rewrap_transform_layers(
            tensorplay.full_like(phys, fill_value), layers
        )
    return tensorplay.full_like(target, fill_value)


def _can_cast_inplace(src_dtype: Any, dst_dtype: Any) -> bool:
    if src_dtype == dst_dtype:
        return True
    if tensorplay.can_cast(src_dtype, dst_dtype):
        return True
    # Same-category narrowing (e.g. float32 -> float16, int64 -> int32) is
    # valid for in-place updates, while cross-kind lossy conversions
    # (complex -> real, floating -> integer/bool, integer -> bool) are rejected.
    if src_dtype.is_floating_point and dst_dtype.is_floating_point:
        return True
    if src_dtype.is_complex and dst_dtype.is_complex:
        return True
    if (
        not src_dtype.is_floating_point
        and not src_dtype.is_complex
        and src_dtype != tensorplay.bool
        and not dst_dtype.is_floating_point
        and not dst_dtype.is_complex
        and dst_dtype != tensorplay.bool
    ):
        return True
    return False


def _validate_inplace_result(
    target: tensorplay.Tensor,
    new_val: tensorplay.Tensor,
    *,
    allow_any_cast: bool = False,
) -> tensorplay.Tensor:
    if tuple(new_val.shape) != tuple(target.shape):
        raise RuntimeError(
            f"output with shape {tuple(target.shape)} doesn't match the "
            f"broadcast shape {tuple(new_val.shape)}"
        )
    if new_val.dtype != target.dtype:
        if not allow_any_cast and not _can_cast_inplace(new_val.dtype, target.dtype):
            raise RuntimeError(
                f"result type {new_val.dtype} can't be cast to the desired "
                f"output type {target.dtype}"
            )
        new_val = new_val.to(target.dtype)
    return new_val


class _ViewStep:
    """One recorded view transformation linking a parent tensor to a child view."""

    __slots__ = ("opname", "args", "kwargs", "in_shape", "out_shape")

    def __init__(
        self,
        opname: str,
        args: tuple[Any, ...],
        kwargs: dict[str, Any],
        in_shape: tuple[int, ...],
        out_shape: tuple[int, ...],
    ) -> None:
        self.opname = opname
        self.args = args
        self.kwargs = kwargs
        self.in_shape = in_shape
        self.out_shape = out_shape

    def apply_forward(
        self, parent: tensorplay.Tensor, *, remove_views: bool = False
    ) -> tensorplay.Tensor:
        op = self.opname
        args = self.args
        kwargs = self.kwargs
        if op == "view_dtype":
            res = parent.view(args[0])
            return res.clone() if remove_views else res
        if _is_batched_tensor(parent):
            if op == "select":
                dim = kwargs.get("dim", args[0])
                index = kwargs.get("index", args[1])
                phys, layers = _unwrap_transform_layers(parent)
                phys_d = _logical_to_physical_dim(
                    dim, parent.dim(), layers, phys.dim()
                )
                res_p = phys.select(phys_d, index)
                if remove_views:
                    res_p = res_p.clone()
                new_layers = [
                    (b - 1 if b > phys_d else b, lvl) for b, lvl in layers
                ]
                return _rewrap_transform_layers(res_p, new_layers)
            if op == "slice":
                dim = kwargs.get("dim", args[0] if len(args) > 0 else 0)
                start = kwargs.get("start", args[1] if len(args) > 1 else None)
                end = kwargs.get("end", args[2] if len(args) > 2 else None)
                step = kwargs.get("step", args[3] if len(args) > 3 else 1)
                phys, layers = _unwrap_transform_layers(parent)
                phys_d = _logical_to_physical_dim(
                    dim, parent.dim(), layers, phys.dim()
                )
                res_p = tensorplay.ops.tp.slice.Tensor(
                    phys, phys_d, start, end, step
                )
                if remove_views:
                    res_p = res_p.clone()
                return _rewrap_transform_layers(res_p, layers)
            if op == "narrow":
                dim = kwargs.get("dim", args[0])
                start = kwargs.get("start", args[1])
                length = kwargs.get("length", args[2])
                phys, layers = _unwrap_transform_layers(parent)
                phys_d = _logical_to_physical_dim(
                    dim, parent.dim(), layers, phys.dim()
                )
                res_p = phys.narrow(phys_d, start, length)
                if remove_views:
                    res_p = res_p.clone()
                return _rewrap_transform_layers(res_p, layers)
            if op == "unsqueeze":
                dim = kwargs.get("dim", args[0])
                phys, layers = _unwrap_transform_layers(parent)
                norm = dim + parent.dim() + 1 if dim < 0 else dim
                bdims = {b for b, _ in layers}
                non_batch = [d for d in range(phys.dim()) if d not in bdims]
                phys_d = non_batch[norm] if norm < len(non_batch) else phys.dim()
                res_p = phys.unsqueeze(phys_d)
                if remove_views:
                    res_p = res_p.clone()
                new_layers = [
                    (b + 1 if b >= phys_d else b, lvl) for b, lvl in layers
                ]
                return _rewrap_transform_layers(res_p, new_layers)
            if op == "diagonal":
                offset = kwargs.get("offset", args[0] if len(args) > 0 else 0)
                dim1 = kwargs.get("dim1", args[1] if len(args) > 1 else 0)
                dim2 = kwargs.get("dim2", args[2] if len(args) > 2 else 1)
                phys, layers = _unwrap_transform_layers(parent)
                pd1 = _logical_to_physical_dim(
                    dim1, parent.dim(), layers, phys.dim()
                )
                pd2 = _logical_to_physical_dim(
                    dim2, parent.dim(), layers, phys.dim()
                )
                res_p = phys.diagonal(offset, pd1, pd2)
                if remove_views:
                    res_p = res_p.clone()
                new_layers = [
                    (
                        b - (1 if b > pd1 else 0) - (1 if b > pd2 else 0),
                        lvl,
                    )
                    for b, lvl in layers
                ]
                return _rewrap_transform_layers(res_p, new_layers)
        if remove_views:
            copy_pkt = getattr(tensorplay.ops.tp, f"{op}_copy", None)
            if copy_pkt is not None:
                try:
                    return copy_pkt(parent, *args, **kwargs)
                except (TypeError, RuntimeError):
                    pass
        pkt = getattr(tensorplay.ops.tp, op, None)
        if pkt is not None:
            result = pkt(parent, *args, **kwargs)
            return result.clone() if remove_views else result
        method = getattr(parent, op, None)
        if callable(method):
            result = method(*args, **kwargs)
            return result.clone() if remove_views else result
        raise RuntimeError(f"functionalize: cannot replay view op {op!r}")

    def apply_reverse(
        self,
        parent: tensorplay.Tensor,
        new_view: tensorplay.Tensor,
        *,
        remove_views: bool = False,
    ) -> tensorplay.Tensor:
        op = self.opname
        args = self.args
        kwargs = self.kwargs
        if op == "view_dtype":
            res = new_view.view(parent.dtype)
            return res.clone() if remove_views else res
        if op in (
            "view",
            "reshape",
            "_reshape_alias",
            "unsafe_view",
            "flatten",
            "unflatten",
            "ravel",
        ):
            res = (
                tensorplay.ops.tp.view_copy.default(new_view, list(parent.shape))
                if remove_views and new_view.is_contiguous()
                else new_view.reshape(parent.shape)
            )
            return res.clone() if remove_views else res
        if op in ("alias", "contiguous"):
            return new_view.clone() if remove_views else new_view
        if op == "t":
            res = (
                tensorplay.ops.tp.t_copy.default(new_view)
                if remove_views and hasattr(tensorplay.ops.tp, "t_copy")
                else new_view.t()
            )
            return res.clone() if remove_views else res
        if op in ("transpose", "swapdims", "swapaxes"):
            dim0 = kwargs.get("dim0", args[0])
            dim1 = kwargs.get("dim1", args[1])
            if remove_views and hasattr(tensorplay.ops.tp, "transpose_copy"):
                return tensorplay.ops.tp.transpose_copy.int(new_view, dim0, dim1)
            res = new_view.transpose(dim0, dim1)
            return res.clone() if remove_views else res
        if op == "permute":
            dims = list(kwargs.get("dims", args[0]))
            ndim = len(dims)
            norm = [d + ndim if d < 0 else d for d in dims]
            inv = [0] * ndim
            for out_idx, in_idx in enumerate(norm):
                inv[in_idx] = out_idx
            if remove_views and hasattr(tensorplay.ops.tp, "permute_copy"):
                return tensorplay.ops.tp.permute_copy.default(new_view, inv)
            res = new_view.permute(inv)
            return res.clone() if remove_views else res
        if op == "unsqueeze":
            dim = kwargs.get("dim", args[0])
            if remove_views and hasattr(tensorplay.ops.tp, "squeeze_copy"):
                return tensorplay.ops.tp.squeeze_copy.dim(new_view, dim)
            res = new_view.squeeze(dim)
            return res.clone() if remove_views else res
        if op == "squeeze":
            res = new_view.reshape(parent.shape)
            return res.clone() if remove_views else res
        if op in ("movedim", "moveaxis"):
            src = kwargs.get("source", args[0])
            dst = kwargs.get("destination", args[1])
            res = tensorplay.movedim(new_view, dst, src)
            return res.clone() if remove_views else res
        if op == "select":
            dim = kwargs.get("dim", args[0])
            index = kwargs.get("index", args[1])
            if _is_batched_tensor(parent) or _is_batched_tensor(new_view):
                p_front, s_front, out_layers = _align_batched_pair(parent, new_view)
                norm_dim = dim + parent.dim() if dim < 0 else dim
                res_p = tensorplay.ops.tp.select_scatter.default(
                    p_front, s_front, len(out_layers) + norm_dim, index
                )
                return _rewrap_transform_layers(res_p, out_layers)
            return tensorplay.ops.tp.select_scatter.default(parent, new_view, dim, index)
        if op == "slice":
            dim = kwargs.get("dim", args[0] if len(args) > 0 else 0)
            start = kwargs.get("start", args[1] if len(args) > 1 else None)
            end = kwargs.get("end", args[2] if len(args) > 2 else None)
            step = kwargs.get("step", args[3] if len(args) > 3 else 1)
            if _is_batched_tensor(parent) or _is_batched_tensor(new_view):
                p_front, s_front, out_layers = _align_batched_pair(parent, new_view)
                norm_dim = dim + parent.dim() if dim < 0 else dim
                res_p = tensorplay.ops.tp.slice_scatter.default(
                    p_front, s_front, len(out_layers) + norm_dim, start, end, step
                )
                return _rewrap_transform_layers(res_p, out_layers)
            return tensorplay.ops.tp.slice_scatter.default(
                parent, new_view, dim, start, end, step
            )
        if op == "narrow":
            dim = kwargs.get("dim", args[0])
            start = kwargs.get("start", args[1])
            length = kwargs.get("length", args[2])
            if isinstance(start, tensorplay.Tensor):
                start = int(start.item())
            if _is_batched_tensor(parent) or _is_batched_tensor(new_view):
                p_front, s_front, out_layers = _align_batched_pair(parent, new_view)
                norm_dim = dim + parent.dim() if dim < 0 else dim
                res_p = tensorplay.ops.tp.slice_scatter.default(
                    p_front, s_front, len(out_layers) + norm_dim, start, start + length, 1
                )
                return _rewrap_transform_layers(res_p, out_layers)
            return tensorplay.ops.tp.slice_scatter.default(
                parent, new_view, dim, start, start + length, 1
            )
        if op == "diagonal":
            offset = kwargs.get("offset", args[0] if len(args) > 0 else 0)
            dim1 = kwargs.get("dim1", args[1] if len(args) > 1 else 0)
            dim2 = kwargs.get("dim2", args[2] if len(args) > 2 else 1)
            if _is_batched_tensor(parent) or _is_batched_tensor(new_view):
                p_front, s_front, out_layers = _align_batched_pair(parent, new_view)
                k = len(out_layers)
                nd1 = dim1 + parent.dim() if dim1 < 0 else dim1
                nd2 = dim2 + parent.dim() if dim2 < 0 else dim2
                res_p = tensorplay.ops.tp.diagonal_scatter.default(
                    p_front, s_front, offset, k + nd1, k + nd2
                )
                return _rewrap_transform_layers(res_p, out_layers)
            return tensorplay.ops.tp.diagonal_scatter.default(
                parent, new_view, offset, dim1, dim2
            )
        if op == "as_strided":
            size = kwargs.get("size", args[0])
            stride = kwargs.get("stride", args[1])
            storage_offset = kwargs.get(
                "storage_offset", args[2] if len(args) > 2 else None
            )
            return tensorplay.ops.tp.as_strided_scatter.default(
                parent, new_view, size, stride, storage_offset
            )
        if op == "expand":
            if tuple(new_view.shape) == tuple(parent.shape):
                return new_view.clone() if remove_views else new_view
            raise RuntimeError(
                "functionalize: mutating a broadcast-expanded view is not supported"
            )
        raise RuntimeError(
            f"functionalize: mutating through view op {op!r} is not supported"
        )


class _TensorRecord:
    """Tracks one tensor handle's alias box, view chain, and synced value."""

    __slots__ = ("box", "chain", "synced_gen", "cached", "handle")

    def __init__(
        self,
        box: _AliasBox,
        chain: tuple[_ViewStep, ...],
        synced_gen: int,
        cached: tensorplay.Tensor,
        handle: Any,
    ) -> None:
        self.box = box
        self.chain = chain
        self.synced_gen = synced_gen
        self.cached = cached
        # Keep a strong reference to the handle so Python cannot recycle id(handle)
        # for a different temporary tensor while this functionalization scope is live.
        self.handle = handle


_VIEW_OP_NAMES = frozenset(
    {
        "view",
        "reshape",
        "_reshape_alias",
        "unsafe_view",
        "transpose",
        "t",
        "permute",
        "slice",
        "select",
        "narrow",
        "unsqueeze",
        "squeeze",
        "diagonal",
        "as_strided",
        "expand",
        "alias",
        "movedim",
        "moveaxis",
        "swapdims",
        "swapaxes",
        "flatten",
        "unflatten",
        "ravel",
    }
)

_INPLACE_VIEW_OP_NAMES = frozenset(
    {
        "unsqueeze_",
        "squeeze_",
        "t_",
        "transpose_",
        "swapdims_",
        "swapaxes_",
    }
)


def _functional_copy(
    dst: tensorplay.Tensor, src: tensorplay.Tensor
) -> tensorplay.Tensor:
    """Out-of-place differentiable copy preserving autograd through ``src``."""
    if _is_batched_tensor(dst) or _is_batched_tensor(src):
        d_front, s_front, out_layers = _align_batched_pair(dst, src)
        val = s_front
        if val.dtype != d_front.dtype or val.device != d_front.device:
            val = val.to(dtype=d_front.dtype, device=d_front.device)
        if tuple(val.shape) != tuple(d_front.shape):
            val = val.expand(d_front.shape)
        return _rewrap_transform_layers(val.clone(), out_layers)
    val = src
    if val.dtype != dst.dtype or val.device != dst.device:
        val = val.to(dtype=dst.dtype, device=dst.device)
    if tuple(val.shape) != tuple(dst.shape):
        val = val.expand(dst.shape)
    return val.clone()


def _parse_basic_index(
    shape: tuple[int, ...], idx: Any
) -> list[_ViewStep] | None:
    """Decompose basic indexing into ``_ViewStep``s, or return ``None`` for fancy indexing."""
    items = idx if isinstance(idx, tuple) else (idx,)
    ellipsis_pos: int | None = None
    non_none_count = 0
    for pos, item in enumerate(items):
        if item is Ellipsis:
            if ellipsis_pos is not None:
                return None
            ellipsis_pos = pos
        elif item is None:
            continue
        elif isinstance(item, bool):
            return None
        elif isinstance(item, int):
            non_none_count += 1
        elif isinstance(item, slice):
            if item.step is not None and item.step <= 0:
                return None
            non_none_count += 1
        else:
            return None

    ndim = len(shape)
    if non_none_count > ndim:
        return None
    if ellipsis_pos is not None:
        fill = (slice(None),) * (ndim - non_none_count)
        items = items[:ellipsis_pos] + fill + items[ellipsis_pos + 1 :]

    steps: list[_ViewStep] = []
    cur_shape = list(shape)
    cur_dim = 0
    for item in items:
        if item is None:
            in_sh = tuple(cur_shape)
            cur_shape.insert(cur_dim, 1)
            steps.append(
                _ViewStep("unsqueeze", (cur_dim,), {}, in_sh, tuple(cur_shape))
            )
            cur_dim += 1
        elif isinstance(item, int):
            dim_size = cur_shape[cur_dim]
            norm_idx = item + dim_size if item < 0 else item
            if norm_idx < 0 or norm_idx >= dim_size:
                raise IndexError(
                    f"index {item} is out of bounds for dimension {cur_dim} with size {dim_size}"
                )
            in_sh = tuple(cur_shape)
            cur_shape.pop(cur_dim)
            steps.append(
                _ViewStep(
                    "select", (cur_dim, norm_idx), {}, in_sh, tuple(cur_shape)
                )
            )
        else:
            # slice with positive or default step
            dim_size = cur_shape[cur_dim]
            if item == slice(None):
                cur_dim += 1
                continue
            start, stop, step = item.indices(dim_size)
            new_len = max(0, (stop - start + step - 1) // step)
            in_sh = tuple(cur_shape)
            cur_shape[cur_dim] = new_len
            steps.append(
                _ViewStep(
                    "slice",
                    (cur_dim, start, stop, step),
                    {},
                    in_sh,
                    tuple(cur_shape),
                )
            )
            cur_dim += 1
    return steps


class _FunctionalTensor(tensorplay.Tensor):
    """Tensor wrapper routing Python slots (``+=``, ``__setitem__``,
    ``__getitem__``, ``view``, ``slice``, ``as_strided``) through the active
    functionalization alias table above autograd.
    """

    def __init__(
        self, state: "_FunctionalizeState", rec: _TensorRecord
    ) -> None:
        super().__init__()
        self._ft_state = state
        self._ft_rec = rec
        rec.box.handles.append(self)
        self._sync_meta()

    def _sync_meta(self) -> None:
        val = self._ft_rec.cached
        try:
            tensorplay._C._set_detached_data(self, val.detach())
        except Exception:
            pass

    def _resolve(self) -> tensorplay.Tensor:
        prev_gen = self._ft_rec.synced_gen
        val = self._ft_state.resolve_record(self._ft_rec)
        if self._ft_rec.synced_gen != prev_gen:
            self._sync_meta()
        return val

    @property
    def requires_grad(self) -> bool:
        return bool(self._resolve().requires_grad)

    @requires_grad.setter
    def requires_grad(self, mode: bool) -> None:
        self.requires_grad_(bool(mode))

    @property
    def grad_fn(self):
        return self._resolve().grad_fn

    @property
    def is_leaf(self) -> bool:
        return bool(self._resolve().is_leaf)

    @property
    def data(self) -> tensorplay.Tensor:
        return self._resolve().detach()

    @data.setter
    def data(self, value: tensorplay.Tensor) -> None:
        resolved = self._ft_state.resolve(value)
        if not isinstance(resolved, tensorplay.Tensor):
            raise TypeError(f"Expected Tensor for data assignment, got {type(value)}")
        self._ft_state.commit_record(self._ft_rec, resolved.detach())
        self._sync_meta()

    @property
    def T(self) -> "_FunctionalTensor":
        ndim = self.ndim
        if ndim < 2:
            return self
        return self.permute(*range(ndim - 1, -1, -1))

    @property
    def mT(self) -> "_FunctionalTensor":
        return self.transpose(-2, -1)

    def __repr__(self) -> str:
        return repr(self._resolve())

    def __str__(self) -> str:
        return str(self._resolve())

    def item(self):
        return self._resolve().item()

    def tolist(self):
        return self._resolve().tolist()

    def numpy(self, *, force: bool = False):
        return self._resolve().numpy(force=force)

    def __bool__(self) -> bool:
        return bool(self._resolve())

    def __int__(self) -> int:
        return int(self._resolve())

    def __float__(self) -> float:
        return float(self._resolve())

    def __index__(self) -> int:
        return int(self._resolve().item())

    def __len__(self) -> int:
        return len(self._resolve())

    def __iter__(self):
        n = len(self)
        for i in range(n):
            yield self[i]

    def requires_grad_(self, requires_grad: bool = True) -> "_FunctionalTensor":
        flag = bool(requires_grad)
        state = self._ft_state
        cur = self._resolve()
        if bool(cur.requires_grad) == flag:
            return self
        state.in_internal_op += 1
        try:
            if flag:
                new_val = cur.clone().requires_grad_(True)
            else:
                new_val = cur.detach()
        finally:
            state.in_internal_op -= 1
        state.commit_record(self._ft_rec, new_val)
        self._sync_meta()
        return self

    def detach_(self) -> "_FunctionalTensor":
        state = self._ft_state
        cur = self._resolve()
        state.in_internal_op += 1
        try:
            new_val = cur.detach()
        finally:
            state.in_internal_op -= 1
        state.commit_record(self._ft_rec, new_val)
        self._sync_meta()
        return self

    # -- augmented assignments (intercepted above autograd) -----------------

    def _inplace_binop(self, other: Any, fn: Callable[[Any, Any], Any]) -> "_FunctionalTensor":
        state = self._ft_state
        lhs = self._resolve()
        rhs = state.resolve_tree(other)
        state.in_internal_op += 1
        try:
            new_val = fn(lhs, rhs)
            new_val = _validate_inplace_result(lhs, new_val)
        finally:
            state.in_internal_op -= 1
        state.commit_record(self._ft_rec, new_val)
        self._sync_meta()
        return self

    def __iadd__(self, other):
        return self._inplace_binop(other, _operator.add)

    def __isub__(self, other):
        return self._inplace_binop(other, _operator.sub)

    def __imul__(self, other):
        return self._inplace_binop(other, _operator.mul)

    def __itruediv__(self, other):
        return self._inplace_binop(other, _operator.truediv)

    def __ifloordiv__(self, other):
        return self._inplace_binop(other, _operator.floordiv)

    def __imod__(self, other):
        return self._inplace_binop(other, _operator.mod)

    def __ipow__(self, other):
        return self._inplace_binop(other, _operator.pow)

    def __iand__(self, other):
        return self._inplace_binop(other, _operator.and_)

    def __ior__(self, other):
        return self._inplace_binop(other, _operator.or_)

    def __ixor__(self, other):
        return self._inplace_binop(other, _operator.xor)

    def __ilshift__(self, other):
        return self._inplace_binop(other, _operator.lshift)

    def __irshift__(self, other):
        return self._inplace_binop(other, _operator.rshift)

    def __imatmul__(self, other):
        return self._inplace_binop(other, _operator.matmul)

    # -- C++-bound view & indexing slots (intercepted above autograd) -------

    def view(self, *shape):
        state = self._ft_state
        resolved = self._resolve()
        if len(shape) == 1 and isinstance(shape[0], tensorplay.dtype):
            dtype = shape[0]
            state.in_internal_op += 1
            try:
                res = resolved.view(dtype)
                if state.remove_views:
                    res = res.clone()
            finally:
                state.in_internal_op -= 1
            step = _ViewStep(
                "view_dtype",
                (dtype,),
                {},
                tuple(resolved.shape),
                tuple(res.shape),
            )
            return state.make_view_handle(self._ft_rec, (step,), res)

        if len(shape) == 1 and isinstance(shape[0], (tuple, list)):
            target_shape = list(shape[0])
        else:
            target_shape = list(shape)
        state.in_internal_op += 1
        try:
            if state.remove_views and hasattr(tensorplay.ops.tp, "view_copy"):
                res = tensorplay.ops.tp.view_copy.default(resolved, target_shape)
            else:
                res = resolved.view(*target_shape)
                if state.remove_views:
                    res = res.clone()
        finally:
            state.in_internal_op -= 1
        step = _ViewStep(
            "view",
            (target_shape,),
            {},
            tuple(resolved.shape),
            tuple(res.shape),
        )
        return state.make_view_handle(self._ft_rec, (step,), res)

    def slice(self, dim: int = 0, start=None, end=None, step: int = 1):
        state = self._ft_state
        resolved = self._resolve()
        vstep = _ViewStep(
            "slice",
            (dim, start, end, step),
            {},
            tuple(resolved.shape),
            (),
        )
        state.in_internal_op += 1
        try:
            res = vstep.apply_forward(resolved, remove_views=state.remove_views)
        finally:
            state.in_internal_op -= 1
        vstep.out_shape = tuple(res.shape)
        return state.make_view_handle(self._ft_rec, (vstep,), res)

    def as_strided(self, size, stride, storage_offset=None):
        state = self._ft_state
        resolved = self._resolve()
        state.in_internal_op += 1
        try:
            if state.remove_views and hasattr(tensorplay.ops.tp, "as_strided_copy"):
                res = tensorplay.ops.tp.as_strided_copy.default(
                    resolved, list(size), list(stride), storage_offset
                )
            else:
                if storage_offset is None:
                    res = resolved.as_strided(list(size), list(stride))
                else:
                    res = resolved.as_strided(
                        list(size), list(stride), storage_offset
                    )
                if state.remove_views:
                    res = res.clone()
        finally:
            state.in_internal_op -= 1
        vstep = _ViewStep(
            "as_strided",
            (list(size), list(stride), storage_offset),
            {},
            tuple(resolved.shape),
            tuple(res.shape),
        )
        return state.make_view_handle(self._ft_rec, (vstep,), res)

    def __getitem__(self, idx):
        state = self._ft_state
        resolved = self._resolve()
        resolved_idx = state.resolve_tree(idx)
        steps = _parse_basic_index(tuple(resolved.shape), resolved_idx)
        if steps is not None:
            state.in_internal_op += 1
            try:
                cur = resolved
                for step in steps:
                    cur = step.apply_forward(cur, remove_views=state.remove_views)
            finally:
                state.in_internal_op -= 1
            return state.make_view_handle(self._ft_rec, tuple(steps), cur)
        # Fancy indexing returns a copy, not a view.
        state.in_internal_op += 1
        try:
            res = resolved[resolved_idx]
        finally:
            state.in_internal_op -= 1
        return state.wrap_fresh(res) if isinstance(res, tensorplay.Tensor) else res

    def __setitem__(self, idx, value) -> None:
        state = self._ft_state
        base = self._resolve()
        resolved_idx = state.resolve_tree(idx)
        resolved_val = state.resolve_tree(value)
        steps = _parse_basic_index(tuple(base.shape), resolved_idx)
        state.in_internal_op += 1
        try:
            if steps is not None:
                parents: list[tensorplay.Tensor] = [base]
                for step in steps:
                    parents.append(
                        step.apply_forward(
                            parents[-1], remove_views=state.remove_views
                        )
                    )
                target_view = parents[-1]
                if isinstance(resolved_val, tensorplay.Tensor):
                    cur = _functional_copy(target_view, resolved_val)
                else:
                    cur = _batch_safe_full_like(target_view, resolved_val)
                for parent, step in zip(reversed(parents[:-1]), reversed(steps)):
                    cur = step.apply_reverse(
                        parent, cur, remove_views=state.remove_views
                    )
                new_base = cur
            else:
                # Boolean mask or fancy tensor indexing
                raw_items = (
                    resolved_idx
                    if isinstance(resolved_idx, tuple)
                    else (resolved_idx,)
                )
                if (
                    len(raw_items) == 1
                    and isinstance(raw_items[0], tensorplay.Tensor)
                    and raw_items[0].dtype == tensorplay.bool
                ):
                    mask = raw_items[0]
                    if isinstance(resolved_val, tensorplay.Tensor):
                        val_t = resolved_val.to(
                            dtype=base.dtype, device=base.device
                        )
                    else:
                        val_t = tensorplay.tensor(
                            resolved_val, dtype=base.dtype, device=base.device
                        )
                    if val_t.dim() == 0 or tuple(val_t.shape) == tuple(base.shape):
                        new_base = tensorplay.where(mask, val_t, base)
                    else:
                        new_base = tensorplay.ops.tp.index_put.default(
                            base, [mask], val_t, False
                        )
                else:
                    idx_list: list[tensorplay.Tensor | None] = []
                    for item in raw_items:
                        if isinstance(item, tensorplay.Tensor):
                            idx_list.append(item)
                        elif isinstance(item, slice) and item == slice(None):
                            idx_list.append(None)
                        elif isinstance(item, int) and not isinstance(item, bool):
                            idx_list.append(
                                tensorplay.tensor(
                                    item, dtype=tensorplay.int64, device=base.device
                                )
                            )
                        elif isinstance(item, (list, tuple)):
                            idx_list.append(
                                tensorplay.tensor(
                                    item, dtype=tensorplay.int64, device=base.device
                                )
                            )
                        else:
                            raise RuntimeError(
                                f"functionalize: unsupported index element {type(item)} in __setitem__"
                            )
                    if isinstance(resolved_val, tensorplay.Tensor):
                        val_t = resolved_val.to(
                            dtype=base.dtype, device=base.device
                        )
                    else:
                        val_t = tensorplay.tensor(
                            resolved_val, dtype=base.dtype, device=base.device
                        )
                    new_base = tensorplay.ops.tp.index_put.default(
                        base, idx_list, val_t, False
                    )
        finally:
            state.in_internal_op -= 1
        state.commit_record(self._ft_rec, new_base)
        self._sync_meta()


class _FunctionalizeState:
    """Shared alias/view table backing _FunctionalTensor, FunctionMode, and DispatchMode."""

    def __init__(self, *, remove_views: bool = False) -> None:
        self.remove_views = bool(remove_views)
        self.records: dict[int, _TensorRecord] = {}
        self.suppress_dispatch_view: int = 0
        self.in_internal_op: int = 0
        self.outer_grad_enabled: bool = bool(tensorplay.is_grad_enabled())

    def register_base(self, tensor: tensorplay.Tensor) -> _TensorRecord:
        if isinstance(tensor, _FunctionalTensor) and tensor._ft_state is self:
            return tensor._ft_rec
        tid = id(tensor)
        rec = self.records.get(tid)
        if rec is None:
            box = _AliasBox(tensor)
            rec = _TensorRecord(box, (), 0, tensor, tensor)
            self.records[tid] = rec
        return rec

    def wrap_fresh(self, tensor: tensorplay.Tensor) -> _FunctionalTensor:
        if isinstance(tensor, _FunctionalTensor) and tensor._ft_state is self:
            return tensor
        box = _AliasBox(tensor)
        rec = _TensorRecord(box, (), 0, tensor, None)
        ft = _FunctionalTensor(self, rec)
        rec.handle = ft
        self.records[id(ft)] = rec
        return ft

    def wrap_tree(self, obj: Any) -> Any:
        if isinstance(obj, _FunctionalTensor) and obj._ft_state is self:
            return obj
        if isinstance(obj, tensorplay.Tensor):
            return self.wrap_fresh(obj)
        if isinstance(obj, tuple):
            wrapped_items = tuple(self.wrap_tree(item) for item in obj)
            if hasattr(obj, "_fields"):
                try:
                    return type(obj)(*wrapped_items)
                except Exception:
                    return wrapped_items
            return wrapped_items
        if isinstance(obj, list):
            return [self.wrap_tree(item) for item in obj]
        if isinstance(obj, dict):
            return {k: self.wrap_tree(v) for k, v in obj.items()}
        return obj

    def make_view_handle(
        self,
        parent_rec: _TensorRecord,
        extra_steps: tuple[_ViewStep, ...],
        result: tensorplay.Tensor,
    ) -> _FunctionalTensor:
        rec = _TensorRecord(
            parent_rec.box,
            parent_rec.chain + extra_steps,
            parent_rec.box.gen,
            result,
            None,
        )
        ft = _FunctionalTensor(self, rec)
        rec.handle = ft
        self.records[id(ft)] = rec
        return ft

    def resolve_record(self, rec: _TensorRecord) -> tensorplay.Tensor:
        if rec.synced_gen != rec.box.gen:
            self.in_internal_op += 1
            try:
                cur = rec.box.current
                for step in rec.chain:
                    cur = step.apply_forward(cur, remove_views=self.remove_views)
                rec.cached = cur
                rec.synced_gen = rec.box.gen
            finally:
                self.in_internal_op -= 1
        return rec.cached

    def resolve(self, value: Any) -> Any:
        if isinstance(value, _FunctionalTensor) and value._ft_state is self:
            return value._resolve()
        if not isinstance(value, tensorplay.Tensor):
            return value
        rec = self.records.get(id(value))
        if rec is None:
            return value
        return self.resolve_record(rec)

    def resolve_tree(self, obj: Any) -> Any:
        if isinstance(obj, tensorplay.Tensor):
            return self.resolve(obj)
        if isinstance(obj, tuple):
            return tuple(self.resolve_tree(item) for item in obj)
        if isinstance(obj, list):
            return [self.resolve_tree(item) for item in obj]
        if isinstance(obj, dict):
            return {k: self.resolve_tree(v) for k, v in obj.items()}
        return obj

    def _sync_box_handles_if_batched(self, box: _AliasBox) -> None:
        from .vmap import active_vmap_layers

        if not active_vmap_layers():
            return
        for handle in box.handles:
            if isinstance(handle, _FunctionalTensor):
                self.resolve_record(handle._ft_rec)
                handle._sync_meta()

    def commit_record(
        self, rec: _TensorRecord, new_value: tensorplay.Tensor
    ) -> None:
        if not rec.chain:
            rec.box.current = new_value
            rec.box.gen += 1
            rec.cached = new_value
            rec.synced_gen = rec.box.gen
            self._sync_box_handles_if_batched(rec.box)
            return

        self.in_internal_op += 1
        try:
            parents: list[tensorplay.Tensor] = [rec.box.current]
            for step in rec.chain[:-1]:
                parents.append(
                    step.apply_forward(
                        parents[-1], remove_views=self.remove_views
                    )
                )
            cur = new_value
            for parent, step in zip(reversed(parents), reversed(rec.chain)):
                cur = step.apply_reverse(
                    parent, cur, remove_views=self.remove_views
                )
        finally:
            self.in_internal_op -= 1
        rec.box.current = cur
        rec.box.gen += 1
        rec.cached = new_value
        rec.synced_gen = rec.box.gen
        self._sync_box_handles_if_batched(rec.box)

    def commit_mutation(
        self, target: tensorplay.Tensor, new_value: tensorplay.Tensor
    ) -> tensorplay.Tensor:
        rec = self.register_base(target)
        self.commit_record(rec, new_value)
        if isinstance(target, _FunctionalTensor):
            target._sync_meta()
        return target

    def apply_inplace_view(
        self,
        target: tensorplay.Tensor,
        opname: str,
        resolved_args: tuple[Any, ...],
        resolved_kwargs: dict[str, Any],
    ) -> tensorplay.Tensor:
        base_op = opname[:-1]
        rec = self.register_base(target)
        resolved_parent = resolved_args[0]
        self.in_internal_op += 1
        try:
            if self.remove_views:
                copy_pkt = getattr(tensorplay.ops.tp, f"{base_op}_copy", None)
                result = None
                if copy_pkt is not None:
                    try:
                        result = copy_pkt(*resolved_args, **resolved_kwargs)
                    except (TypeError, RuntimeError):
                        result = None
                if result is None:
                    pkt = getattr(tensorplay.ops.tp, base_op, None)
                    raw = (
                        pkt(*resolved_args, **resolved_kwargs)
                        if pkt is not None
                        else getattr(resolved_parent, base_op)(
                            *resolved_args[1:], **resolved_kwargs
                        )
                    )
                    result = raw.clone()
            else:
                pkt = getattr(tensorplay.ops.tp, base_op, None)
                result = (
                    pkt(*resolved_args, **resolved_kwargs)
                    if pkt is not None
                    else getattr(resolved_parent, base_op)(
                        *resolved_args[1:], **resolved_kwargs
                    )
                )
        finally:
            self.in_internal_op -= 1
        step = _ViewStep(
            base_op,
            tuple(resolved_args[1:]),
            dict(resolved_kwargs),
            tuple(resolved_parent.shape),
            tuple(result.shape),
        )
        rec.chain = rec.chain + (step,)
        rec.cached = result
        rec.synced_gen = rec.box.gen
        if isinstance(target, _FunctionalTensor):
            target._sync_meta()
        return target

    def run_functional_inplace(
        self,
        func: Any,
        opname: str,
        overload_name: str,
        resolved_args: tuple[Any, ...],
        resolved_kwargs: dict[str, Any],
    ) -> tensorplay.Tensor:
        target = resolved_args[0]
        if opname == "zero_":
            return _batch_safe_full_like(target, 0)
        if opname == "fill_":
            val = resolved_args[1]
            if isinstance(val, tensorplay.Tensor):
                return _functional_copy(target, val)
            return _batch_safe_full_like(target, val)
        if opname == "copy_":
            return _functional_copy(target, resolved_args[1])
        if opname == "index_put_":
            return _validate_inplace_result(
                target,
                tensorplay.ops.tp.index_put.default(
                    *resolved_args, **resolved_kwargs
                ),
            )
        if opname == "masked_fill_":
            val = resolved_args[2]
            if isinstance(val, tensorplay.Tensor):
                raw = tensorplay.ops.tp.masked_fill.Tensor(
                    *resolved_args, **resolved_kwargs
                )
            else:
                raw = tensorplay.ops.tp.masked_fill.Scalar(
                    *resolved_args, **resolved_kwargs
                )
            return _validate_inplace_result(target, raw)

        base_name = opname[:-1]
        out_pkt = getattr(tensorplay.ops.tp, base_name, None)
        if out_pkt is not None:
            if overload_name:
                out_ov = getattr(out_pkt, overload_name, None)
                if out_ov is not None:
                    try:
                        raw = out_ov(*resolved_args, **resolved_kwargs)
                    except (TypeError, RuntimeError):
                        raw = None
                    if raw is not None:
                        return _validate_inplace_result(target, raw)
            try:
                raw = out_pkt(*resolved_args, **resolved_kwargs)
            except (TypeError, RuntimeError):
                raw = None
            if raw is not None:
                return _validate_inplace_result(target, raw)
        tp_fn = getattr(tensorplay, base_name, None)
        if callable(tp_fn):
            try:
                raw = tp_fn(*resolved_args, **resolved_kwargs)
            except (TypeError, RuntimeError):
                raw = None
            if raw is not None:
                return _validate_inplace_result(target, raw)
        method_fn = getattr(target, base_name, None)
        if callable(method_fn):
            try:
                raw = method_fn(*resolved_args[1:], **resolved_kwargs)
            except (TypeError, RuntimeError):
                raw = None
            if raw is not None:
                return _validate_inplace_result(target, raw)

        # Fallback for stateful in-place-only ops (e.g. uniform_/normal_):
        # clone privately first so no external storage or saved tensor mutates.
        private_clone = target.clone()
        return _validate_inplace_result(
            target, func(private_clone, *resolved_args[1:], **resolved_kwargs)
        )

    def register_single_view(
        self,
        opname: str,
        parent_handle: tensorplay.Tensor,
        resolved_parent: tensorplay.Tensor,
        result: tensorplay.Tensor,
        view_args: tuple[Any, ...],
        view_kwargs: dict[str, Any],
        *,
        wrap_handle: bool = True,
    ) -> tensorplay.Tensor:
        parent_rec = self.register_base(parent_handle)
        step = _ViewStep(
            opname,
            view_args,
            view_kwargs,
            tuple(resolved_parent.shape),
            tuple(result.shape),
        )
        if wrap_handle:
            return self.make_view_handle(parent_rec, (step,), result)
        self.records[id(result)] = _TensorRecord(
            parent_rec.box,
            parent_rec.chain + (step,),
            parent_rec.box.gen,
            result,
            result,
        )
        return result

    def register_multi_view(
        self,
        opname: str,
        parent_handle: tensorplay.Tensor,
        resolved_parent: tensorplay.Tensor,
        results: tuple[Any, ...],
        args: tuple[Any, ...],
        kwargs: dict[str, Any],
        *,
        wrap_handle: bool = True,
    ) -> tuple[Any, ...]:
        parent_rec = self.register_base(parent_handle)
        parent_shape = tuple(resolved_parent.shape)
        wrapped: list[Any] = []
        if opname == "unbind":
            dim = kwargs.get("dim", args[1] if len(args) > 1 else 0)
            for idx, item in enumerate(results):
                if isinstance(item, tensorplay.Tensor):
                    out_item = item.clone() if self.remove_views else item
                    step = _ViewStep(
                        "select", (dim, idx), {}, parent_shape, tuple(out_item.shape)
                    )
                    if wrap_handle:
                        wrapped.append(
                            self.make_view_handle(parent_rec, (step,), out_item)
                        )
                    else:
                        self.records[id(out_item)] = _TensorRecord(
                            parent_rec.box,
                            parent_rec.chain + (step,),
                            parent_rec.box.gen,
                            out_item,
                            out_item,
                        )
                        wrapped.append(out_item)
                else:
                    wrapped.append(item)
            return tuple(wrapped)

        dim = kwargs.get("dim", args[2] if len(args) > 2 else 0)
        offset = 0
        for item in results:
            if isinstance(item, tensorplay.Tensor):
                length = int(item.shape[dim])
                out_item = item.clone() if self.remove_views else item
                step = _ViewStep(
                    "slice",
                    (dim, offset, offset + length, 1),
                    {},
                    parent_shape,
                    tuple(out_item.shape),
                )
                if wrap_handle:
                    wrapped.append(
                        self.make_view_handle(parent_rec, (step,), out_item)
                    )
                else:
                    self.records[id(out_item)] = _TensorRecord(
                        parent_rec.box,
                        parent_rec.chain + (step,),
                        parent_rec.box.gen,
                        out_item,
                        out_item,
                    )
                    wrapped.append(out_item)
                offset += length
            else:
                wrapped.append(item)
        return tuple(wrapped)


def _normalize_function_opname(func: Any) -> str:
    return getattr(func, "__name__", "") or ""


class _FunctionalizeFunctionMode(tensorplay.overrides.TensorPlayFunctionMode):
    """Above-autograd mode intercepting Python/method in-place, out=, and view calls.

    Intercepting above autograd guarantees that in-place writes on leaf
    variables or tensors saved for backward are replaced by pure out-of-place
    functional operations before autograd records version bumps or leaf checks.
    """

    def __init__(self, state: _FunctionalizeState) -> None:
        self._state = state

    def __tensorplay_function__(self, func, types_, args=(), kwargs=None):
        del types_
        state = self._state
        kwargs = {} if kwargs is None else dict(kwargs)
        if state.in_internal_op > 0:
            return func(*args, **kwargs)

        opname = _normalize_function_opname(func)
        resolved_args = state.resolve_tree(args)
        resolved_kwargs = state.resolve_tree(kwargs)

        # 0. In-place view/metadata ops (`unsqueeze_`, `squeeze_`, `t_`, `transpose_`).
        if (
            opname in _INPLACE_VIEW_OP_NAMES
            and len(args) >= 1
            and isinstance(args[0], tensorplay.Tensor)
        ):
            return state.apply_inplace_view(
                args[0], opname, resolved_args, resolved_kwargs
            )

        # 1. In-place method / op (`add_`, `relu_`, `copy_`, `zero_`, `fill_`, etc.)
        if (
            opname.endswith("_")
            and not opname.endswith("__")
            and len(args) >= 1
            and isinstance(args[0], tensorplay.Tensor)
        ):
            state.in_internal_op += 1
            try:
                new_val = state.run_functional_inplace(
                    func, opname, "", resolved_args, resolved_kwargs
                )
            finally:
                state.in_internal_op -= 1
            return state.commit_mutation(args[0], new_val)

        # 1b. Functional ops with `inplace=True` (e.g. `F.relu(x, inplace=True)`).
        if (
            kwargs.get("inplace") is True
            and len(args) >= 1
            and isinstance(args[0], tensorplay.Tensor)
        ):
            non_inplace_kwargs = dict(resolved_kwargs)
            non_inplace_kwargs["inplace"] = False
            state.in_internal_op += 1
            try:
                new_val = func(*resolved_args, **non_inplace_kwargs)
            finally:
                state.in_internal_op -= 1
            if isinstance(new_val, tensorplay.Tensor):
                return state.commit_mutation(args[0], new_val)
            return new_val

        # 2. `out=` mutation ops (`tp.add(a, b, out=c)`).
        if "out" in kwargs and isinstance(kwargs["out"], tensorplay.Tensor):
            out_target = kwargs["out"]
            no_out_kwargs = {
                k: v for k, v in resolved_kwargs.items() if k != "out"
            }
            state.in_internal_op += 1
            try:
                new_val = func(*resolved_args, **no_out_kwargs)
            except (TypeError, RuntimeError):
                private_out = resolved_kwargs["out"].clone()
                no_out_kwargs["out"] = private_out
                new_val = func(*resolved_args, **no_out_kwargs)
            finally:
                state.in_internal_op -= 1
            return state.commit_mutation(out_target, new_val)

        # 3. Multi-output view ops (unbind / split / chunk / tensor_split).
        if (
            opname in ("unbind", "split", "split_with_sizes", "chunk", "tensor_split")
            and len(args) >= 1
            and isinstance(args[0], tensorplay.Tensor)
        ):
            state.in_internal_op += 1
            try:
                raw = func(*resolved_args, **resolved_kwargs)
            finally:
                state.in_internal_op -= 1
            if isinstance(raw, (tuple, list)):
                res = state.register_multi_view(
                    opname,
                    args[0],
                    resolved_args[0],
                    tuple(raw),
                    resolved_args,
                    resolved_kwargs,
                    wrap_handle=True,
                )
                return list(res) if isinstance(raw, list) else res
            return raw

        # 4. Single-output view ops (`reshape`, `transpose`, `t`, `permute`, `narrow`, ...).
        if (
            opname in _VIEW_OP_NAMES
            and len(args) >= 1
            and isinstance(args[0], tensorplay.Tensor)
        ):
            state.in_internal_op += 1
            try:
                if _is_batched_tensor(resolved_args[0]) and opname in (
                    "select",
                    "slice",
                    "narrow",
                    "unsqueeze",
                    "diagonal",
                ):
                    step = _ViewStep(
                        opname,
                        tuple(resolved_args[1:]),
                        dict(resolved_kwargs),
                        tuple(resolved_args[0].shape),
                        (),
                    )
                    result = step.apply_forward(
                        resolved_args[0], remove_views=state.remove_views
                    )
                elif state.remove_views:
                    copy_pkt = getattr(tensorplay.ops.tp, f"{opname}_copy", None)
                    result = None
                    if copy_pkt is not None:
                        try:
                            result = copy_pkt(*resolved_args, **resolved_kwargs)
                        except (TypeError, RuntimeError):
                            result = None
                    if result is None:
                        raw = func(*resolved_args, **resolved_kwargs)
                        result = (
                            raw.clone()
                            if isinstance(raw, tensorplay.Tensor)
                            else raw
                        )
                else:
                    result = func(*resolved_args, **resolved_kwargs)
            finally:
                state.in_internal_op -= 1
            if isinstance(result, tensorplay.Tensor):
                return state.register_single_view(
                    opname,
                    args[0],
                    resolved_args[0],
                    result,
                    tuple(resolved_args[1:]),
                    dict(resolved_kwargs),
                    wrap_handle=True,
                )
            return result

        # 5. Ordinary functional operator: pass resolved tensors through and
        #    wrap returned tensors in _FunctionalTensor so subsequent `+=`,
        #    `__setitem__`, `__getitem__`, and `.view()` are intercepted above
        #    autograd.
        state.suppress_dispatch_view += 1
        try:
            out = func(*resolved_args, **resolved_kwargs)
        finally:
            state.suppress_dispatch_view -= 1
        return state.wrap_tree(out)


class _FunctionalizeDispatchMode(tensorplay.utils._dispatch.TensorPlayDispatchMode):
    """Dispatch mode converting lower-level in-place, view, and indexing ops.

    Catches operators that operate on plain tensors (e.g. tensors produced by
    factory functions like ``tp.zeros``) while sharing the same alias/view table
    as :class:`_FunctionalizeFunctionMode`.
    """

    def __init__(
        self,
        state: _FunctionalizeState | None = None,
        *,
        remove_views: bool = False,
    ) -> None:
        super().__init__()
        self._state = (
            state if state is not None else _FunctionalizeState(remove_views=remove_views)
        )
        self._mode_token: Any = None

    def __enter__(self):
        super().__enter__()
        current = _active_functionalize_modes.get()
        self._mode_token = _active_functionalize_modes.set((*current, self))
        return self

    def __exit__(self, exc_type, exc_val, exc_tb):
        if self._mode_token is not None:
            _active_functionalize_modes.reset(self._mode_token)
            self._mode_token = None
        return super().__exit__(exc_type, exc_val, exc_tb)

    def _resolve(self, value: Any) -> Any:
        return self._state.resolve(value)

    def __tensorplay_dispatch__(self, func, types, args=(), kwargs=None):
        del types
        state = self._state
        kwargs = {} if kwargs is None else dict(kwargs)
        if state.in_internal_op > 0:
            return func(*args, **kwargs)

        opname = getattr(func, "_opname", "")
        overload_name = getattr(func, "_overloadname", "")
        resolved_args = state.resolve_tree(args)
        resolved_kwargs = state.resolve_tree(kwargs)
        restore_grad = state.outer_grad_enabled and any(
            isinstance(leaf, tensorplay.Tensor) and leaf.requires_grad
            for leaf in (*tree_leaves(resolved_args), *tree_leaves(resolved_kwargs))
        )

        # 0. In-place view/metadata ops on plain tensors.
        if (
            opname in _INPLACE_VIEW_OP_NAMES
            and len(args) >= 1
            and isinstance(args[0], tensorplay.Tensor)
        ):
            with tensorplay.set_grad_enabled(restore_grad):
                return state.apply_inplace_view(
                    args[0], opname, resolved_args, resolved_kwargs
                )

        # 1. In-place mutation ops (`foo_`) on plain tensors.
        if (
            opname.endswith("_")
            and not opname.endswith("__")
            and len(args) >= 1
            and isinstance(args[0], tensorplay.Tensor)
        ):
            with tensorplay.set_grad_enabled(restore_grad):
                state.in_internal_op += 1
                try:
                    new_val = state.run_functional_inplace(
                        func, opname, overload_name, resolved_args, resolved_kwargs
                    )
                finally:
                    state.in_internal_op -= 1
                return state.commit_mutation(args[0], new_val)

        # 2. `out=` mutation ops.
        if "out" in kwargs and isinstance(kwargs["out"], tensorplay.Tensor):
            out_target = kwargs["out"]
            no_out_kwargs = {
                k: v for k, v in resolved_kwargs.items() if k != "out"
            }
            with tensorplay.set_grad_enabled(restore_grad):
                state.in_internal_op += 1
                try:
                    out_pkt = getattr(tensorplay.ops.tp, opname, None)
                    if out_pkt is not None:
                        try:
                            new_val = out_pkt(*resolved_args, **no_out_kwargs)
                        except (TypeError, RuntimeError):
                            private_out = resolved_kwargs["out"].clone()
                            no_out_kwargs["out"] = private_out
                            new_val = func(*resolved_args, **no_out_kwargs)
                    else:
                        private_out = resolved_kwargs["out"].clone()
                        no_out_kwargs["out"] = private_out
                        new_val = func(*resolved_args, **no_out_kwargs)
                finally:
                    state.in_internal_op -= 1
                return state.commit_mutation(out_target, new_val)

        # 3. Multi-output view ops.
        if (
            state.suppress_dispatch_view == 0
            and opname in ("unbind", "split", "split_with_sizes", "chunk", "tensor_split")
            and len(args) >= 1
            and isinstance(args[0], tensorplay.Tensor)
        ):
            with tensorplay.set_grad_enabled(restore_grad):
                state.in_internal_op += 1
                try:
                    raw = func(*resolved_args, **resolved_kwargs)
                finally:
                    state.in_internal_op -= 1
                if isinstance(raw, (tuple, list)):
                    res = state.register_multi_view(
                        opname,
                        args[0],
                        resolved_args[0],
                        tuple(raw),
                        resolved_args,
                        resolved_kwargs,
                        wrap_handle=False,
                    )
                    return list(res) if isinstance(raw, list) else res
                return raw

        # 4. Single-output view ops on plain tensors.
        is_view = bool(getattr(func, "is_view", False)) or opname in _VIEW_OP_NAMES
        if (
            state.suppress_dispatch_view == 0
            and is_view
            and not overload_name.endswith("out")
            and len(args) >= 1
            and isinstance(args[0], tensorplay.Tensor)
        ):
            parent_handle = args[0]
            resolved_parent = resolved_args[0]
            with tensorplay.set_grad_enabled(restore_grad):
                state.in_internal_op += 1
                try:
                    if state.remove_views:
                        copy_pkt = getattr(tensorplay.ops.tp, f"{opname}_copy", None)
                        result = None
                        if copy_pkt is not None:
                            try:
                                result = copy_pkt(*resolved_args, **resolved_kwargs)
                            except (TypeError, RuntimeError):
                                result = None
                        if result is None:
                            raw = func(*resolved_args, **resolved_kwargs)
                            result = (
                                raw.clone()
                                if isinstance(raw, tensorplay.Tensor)
                                else raw
                            )
                    else:
                        result = func(*resolved_args, **resolved_kwargs)
                finally:
                    state.in_internal_op -= 1
            if isinstance(result, tensorplay.Tensor):
                state.register_single_view(
                    opname,
                    parent_handle,
                    resolved_parent,
                    result,
                    tuple(resolved_args[1:]),
                    dict(resolved_kwargs),
                    wrap_handle=False,
                )
            return result

        # 5. Ordinary functional operator on plain tensors.
        if restore_grad and any(
            a is not b
            for a, b in zip(tree_leaves(args), tree_leaves(resolved_args))
            if isinstance(a, tensorplay.Tensor)
        ):
            with tensorplay.set_grad_enabled(True):
                state.in_internal_op += 1
                try:
                    return func(*resolved_args, **resolved_kwargs)
                finally:
                    state.in_internal_op -= 1
        return func(*resolved_args, **resolved_kwargs)


def _ensure_distinct_outputs(outputs: Any, input_ptrs: set[int]) -> Any:
    """Clone any output tensor that aliases an input or a sibling output."""
    seen_ptrs = set(input_ptrs)

    def _dedup(leaf: Any) -> Any:
        if not isinstance(leaf, tensorplay.Tensor) or leaf.numel() == 0:
            return leaf
        ptr = int(leaf.data_ptr())
        if ptr in seen_ptrs:
            leaf = leaf.clone()
            ptr = int(leaf.data_ptr())
        seen_ptrs.add(ptr)
        return leaf

    return tree_map(_dedup, outputs)


def _try_commute_transform(func: Callable, remove: str) -> Callable | None:
    """Push ``functionalize`` inside direct ``vmap``/``grad`` wrappers so
    native batch/grad unwrapping sees fully resolved functional tensors.
    """
    code = getattr(func, "__code__", None)
    if code is None or not getattr(func, "__closure__", None):
        return None
    if not code.co_filename.endswith("apis.py"):
        return None
    try:
        nonlocals = _inspect.getclosurevars(func).nonlocals
    except Exception:
        return None

    inner = nonlocals.get("func")
    if not callable(inner):
        return None

    remove_views = remove == "mutations_and_views"

    if code.co_name == "wrapped" and {
        "in_dims",
        "out_dims",
        "randomness",
        "chunk_size",
    }.issubset(nonlocals):
        in_dims = nonlocals["in_dims"]
        out_dims = nonlocals["out_dims"]
        randomness = nonlocals["randomness"]
        chunk_size = nonlocals["chunk_size"]
        fn_inner = functionalize(inner, remove=remove)

        @functools.wraps(func)
        def wrapped_vmap(*args, **kwargs):
            in_ptrs = (
                {
                    int(t.data_ptr())
                    for t in tree_leaves((args, kwargs))
                    if isinstance(t, tensorplay.Tensor) and t.numel() > 0
                }
                if remove_views
                else set()
            )
            out = vmap_impl(
                fn_inner, in_dims, out_dims, randomness, chunk_size, *args, **kwargs
            )
            return _ensure_distinct_outputs(out, in_ptrs) if remove_views else out

        return wrapped_vmap

    if code.co_name == "wrapper" and {"argnums", "has_aux"}.issubset(nonlocals):
        qual = getattr(code, "co_qualname", "")
        argnums = nonlocals["argnums"]
        has_aux = nonlocals["has_aux"]
        fn_inner = functionalize(inner, remove=remove)
        if "grad_and_value" in qual:

            @functools.wraps(func)
            def wrapped_gav(*args, **kwargs):
                return grad_and_value_impl(fn_inner, argnums, has_aux, args, kwargs)

            return wrapped_gav
        if "grad" in qual:

            @functools.wraps(func)
            def wrapped_grad(*args, **kwargs):
                return grad_impl(fn_inner, argnums, has_aux, args, kwargs)

            return wrapped_grad

    return None


@exposed_in("tensorplay.func")
def functionalize(func: Callable, *, remove: str = "mutations") -> Callable:
    """Returns a version of ``func`` with in-place mutations removed.

    Inside the wrapped call, functional tensor handles and active function and
    dispatch modes intercept in-place operators (``add_``, ``mul_``, ``relu_``,
    ``copy_``, ``zero_``, ``fill_``, ``scatter_``, ``index_put_``,
    ``masked_fill_``, augmented assignments, item assignments, in-place view
    updates, and ``out=`` writes) and replace them with out-of-place functional
    equivalents while tracking storage aliases and view chains.  Original input
    tensors are never mutated, mutations through views remain visible through
    their base and sibling views, and autograd history is preserved end-to-end
    (including ``grad(functionalize(f))``, ``vmap(functionalize(f))``, and
    ``functionalize(vmap(f))``).

    Args:
        func (Callable): the function to make side-effect free.
        remove (str): ``"mutations"`` removes in-place and ``out=`` mutations.
            ``"mutations_and_views"`` additionally replaces aliasing view
            operators with non-aliasing copies.

    Example:

        >>> def f(x):
        ...     x.add_(1)
        ...     return x
        >>> x = tensorplay.zeros(3)
        >>> out = functionalize(f)(x)
        >>> x  # unchanged
        tensor([0., 0., 0.])
    """
    if remove not in ("mutations", "mutations_and_views"):
        raise RuntimeError(
            f"functionalize(f, remove='{remove}'): remove must be one of "
            f"'mutations' or 'mutations_and_views'"
        )
    commuted = _try_commute_transform(func, remove)
    if commuted is not None:
        return commuted

    remove_views = remove == "mutations_and_views"

    @functools.wraps(func)
    def wrapped(*args, **kwargs):
        state = _FunctionalizeState(remove_views=remove_views)
        input_ptrs: set[int] = set()
        if remove_views:
            for leaf in tree_leaves((args, kwargs)):
                if isinstance(leaf, tensorplay.Tensor) and leaf.numel() > 0:
                    input_ptrs.add(int(leaf.data_ptr()))

        def _prepare_input(leaf: Any) -> Any:
            if not isinstance(leaf, tensorplay.Tensor):
                return leaf
            return state.wrap_fresh(leaf)

        prep_args = tree_map(_prepare_input, args)
        prep_kwargs = tree_map(_prepare_input, kwargs)
        dispatch_mode = _FunctionalizeDispatchMode(state)
        fn_mode = _FunctionalizeFunctionMode(state)
        with dispatch_mode, fn_mode:
            outputs = func(*prep_args, **prep_kwargs)
        resolved_outputs = tree_map(state.resolve, outputs)
        if remove_views:
            return _ensure_distinct_outputs(resolved_outputs, input_ptrs)
        return resolved_outputs

    return wrapped


@exposed_in("tensorplay.func")
def debug_unwrap(tensor: Any, *, recurse: bool = True) -> Any:
    """Returns the plain tensor underlying a transform's temporary wrapper.

    Unwraps active functionalization handles/aliases, batched transform tensors,
    and forward-AD dual tensors.  Intended for debugging and inspection only.
    """
    if not isinstance(tensor, tensorplay.Tensor):
        return tensor

    def _unwrap_once(value: tensorplay.Tensor) -> tuple[tensorplay.Tensor, bool]:
        if isinstance(value, _FunctionalTensor):
            return value._resolve(), True
        modes = _active_functionalize_modes.get()
        for mode in reversed(modes):
            resolved = mode._resolve(value)
            if resolved is not value:
                return resolved, True
        is_batched = getattr(tensorplay._C, "_transform_is_batched", None)
        if callable(is_batched) and is_batched(value):
            unwrap_all = getattr(tensorplay._C, "_transform_unwrap_all", None)
            if recurse and callable(unwrap_all):
                unwrapped = unwrap_all(value)
                if unwrapped is not value:
                    return unwrapped, True
            unwrap_one = getattr(tensorplay._C, "_transform_unwrap", None)
            if callable(unwrap_one):
                for level in range(32, 0, -1):
                    try:
                        unwrapped, bdim = unwrap_one(value, level)
                        if bdim is not None:
                            return unwrapped, True
                    except Exception:
                        continue
        active_dual = getattr(tensorplay._C, "_visible_dual_level", None)
        if callable(active_dual) and active_dual() >= 0:
            primal, tangent = tensorplay.autograd.forward_ad.unpack_dual(value)
            if tangent is not None:
                return primal, True
        return value, False

    current = tensor
    while True:
        next_val, changed = _unwrap_once(current)
        current = next_val
        if not changed or not recurse:
            return current


# ------------------------------------------------------------------- grad --


@doesnt_support_saved_tensors_hooks
def grad_and_value_impl(func: Callable, argnums, has_aux, args, kwargs) -> Callable:
    from tensorplay.autograd import forward_ad

    outer_grad_enabled = tensorplay.is_grad_enabled()
    has_dual = forward_ad.current_dual_level() >= 0
    need_create_graph = outer_grad_enabled or has_dual
    with transform_increment_nesting(), _transform_temp_leaf_scope() as temp_leaf_ids:
        with tensorplay.enable_grad():
            argnums = _normalize_argnums(argnums, len(args))
            diff_args = _slice_argnums(args, argnums, as_tuple=False)
            diff_args = _create_differentiable(
                diff_args, "grad", temp_leaf_ids=temp_leaf_ids
            )
            args = _replace_args(
                args, _as_tuple_for_replace(diff_args, argnums), argnums
            )

            output = func(*args, **kwargs)
            aux: Any = None
            if has_aux:
                if not (isinstance(output, tuple) and len(output) == 2):
                    raise RuntimeError(
                        "grad_and_value(f)(*args): output of function f should be a "
                        "tuple: (output, aux) if has_aux is True"
                    )
                output, aux = output

            if not isinstance(output, tensorplay.Tensor):
                raise RuntimeError(
                    "grad_and_value(f)(*args): Expected f(*args) to return a Tensor, "
                    f"got {type(output)}"
                )
            if output.dim() != 0:
                raise RuntimeError(
                    "grad_and_value(f)(*args): Expected f(*args) to return a scalar "
                    f"Tensor, got tensor with {output.dim()} dims. Maybe you wanted "
                    "to use the vjp or jacrev APIs instead?"
                )

            flat_diff_args, spec = tree_flatten(diff_args)
            flat_grad_input = _autograd_grad(
                (output,), flat_diff_args, create_graph=need_create_graph
            )
            grad_input = tree_unflatten(list(flat_grad_input), spec)

            grad_input = _undo_create_differentiable(
                grad_input,
                has_dual,
                temp_leaf_ids=temp_leaf_ids,
                preserve_outer_graph=outer_grad_enabled,
            )
            output = _undo_create_differentiable(
                output,
                has_dual,
                temp_leaf_ids=temp_leaf_ids,
                preserve_outer_graph=outer_grad_enabled,
            )
            if has_aux:
                aux = _undo_create_differentiable(
                    aux,
                    has_dual,
                    temp_leaf_ids=temp_leaf_ids,
                    preserve_outer_graph=outer_grad_enabled,
                )

    if has_aux:
        return grad_input, (output, aux)
    return grad_input, output


def grad_impl(func: Callable, argnums, has_aux, args, kwargs):
    results = grad_and_value_impl(func, argnums, has_aux, args, kwargs)
    if has_aux:
        grad_input, (_, aux) = results
        return grad_input, aux
    grad_input, _ = results
    return grad_input
