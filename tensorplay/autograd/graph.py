"""autograd.graph -- graph introspection and context managers.

pack hooks run when tensors are stashed via ``save_for_backward``; the
matching unpack hook runs when ``saved_tensors`` is later read (typically
inside ``backward``, after the pack context has exited).

``register_multi_grad_hook`` composes per-tensor hooks into one callback that
fires once every requested gradient exists (``mode="all"``) or as soon as the
first one does (``mode="any"``).
"""

import functools
import threading
from collections import defaultdict
from contextlib import contextmanager
from typing import Any, Callable, Literal, NamedTuple, Optional, Sequence

import tensorplay
import tensorplay._C._autograd as _native_autograd

__all__ = [
    "GradientEdge",
    "Node",
    "disable_saved_tensors_hooks",
    "get_gradient_edge",
    "increment_version",
    "register_multi_grad_hook",
    "saved_tensors_hooks",
    "save_on_cpu",
]

# Every backward node the Python graph can observe.  The C++ nodes are the
# same objects the engine walks; ``Node`` is the type for isinstance checks.
Node = tensorplay._C.Node


class GradientEdge(NamedTuple):
    """Represents a specific input slot on a backward :class:`Node`."""

    node: Any
    output_nr: int


def get_gradient_edge(tensor) -> GradientEdge:
    """Return the :class:`GradientEdge` identifying ``tensor`` in the autograd graph."""
    if not tensor.requires_grad:
        raise RuntimeError(
            "It is not possible to get the gradient edge for a Tensor that does not require grad."
        )
    if tensor.grad_fn is not None:
        return GradientEdge(tensor.grad_fn, int(getattr(tensor, "_output_nr", 0)))
    edges = _native_autograd.collect_next_edges(tensor)
    if not edges or edges[0][0] is None:
        raise RuntimeError("Could not determine gradient edge for tensor")
    return GradientEdge(edges[0][0], int(edges[0][1]))

# Active (pack_fn, unpack_fn) pairs, innermost last.  The pair captured at
# save time travels with the node's context so unpack works post-exit.
_hook_stack: list = []


def _get_grad_fn_or_grad_acc(tensor):
    """Node producing ``tensor``'s gradient: its grad_fn, or for a leaf the
    accumulator the engine queues for it."""
    if tensor.requires_grad and tensor.grad_fn is None:
        edges = _native_autograd.collect_next_edges(tensor)
        node = edges[0][0] if edges else None
    else:
        node = tensor.grad_fn
    if node is None:
        raise AssertionError("Expected gradient function to be set")
    return node


def increment_version(tensor):
    """Bump ``tensor``'s version counter without touching its data.

    A value stored for backward observes the version it was saved at; bumping
    it is how an in-place write performed outside the autograd engine
    invalidates that stored copy's assumption instead of silently rewriting
    the gradient it feeds.
    """
    _native_autograd._unsafe_set_version_counter(
        [tensor], [tensor._version + 1])


class _MultiHandle:
    """Handle removing a group of per-tensor hooks together."""

    def __init__(self, handles):
        self.handles = tuple(handles)

    def remove(self):
        for handle in self.handles:
            handle.remove()

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.remove()


def register_multi_grad_hook(
    tensors: Sequence,
    fn: Callable,
    *,
    mode: Literal["all", "any"] = "all",
):
    """Register one hook over several tensors at once.

    ``mode="all"`` calls ``fn(grads)`` after the last gradient among the
    tensors the current pass will compute has arrived; entries whose tensor
    takes no part in the pass stay ``None``.  ``mode="any"`` calls
    ``fn(grad)`` on the first of them, once per pass.

    The hook must not modify its arguments.  Returns a handle whose
    ``remove()`` unregisters every underlying hook.
    """
    supported_modes = ("all", "any")
    if mode not in supported_modes:
        raise ValueError(
            f"Expects mode to be one of {supported_modes} but got {mode}")

    lock = threading.Lock()

    if mode == "all":
        # Per-pass state: a pass id from the engine keys the call counter,
        # expected call count, and gradient buffer, so concurrent or nested
        # passes stay separate without races across worker threads.
        count: dict = {}
        nb_calls_by_pass: dict = {}
        buffer: dict = {}

        grad_fns = list(map(_get_grad_fn_or_grad_acc, tensors))
        len_tensors = len(tensors)

        def get_inner_hook(idx):
            def inner_hook(grad):
                pass_id = _native_autograd._current_graph_task_id()
                if pass_id == -1:
                    raise AssertionError(
                        "expected this hook to be called inside a backward call")

                ready_grads = None
                with lock:
                    curr_count = count.get(pass_id, 0)
                    buf = buffer.get(pass_id)
                    if buf is None:
                        buf = [None] * len_tensors
                        buffer[pass_id] = buf
                    buf[idx] = grad
                    count[pass_id] = curr_count + 1
                    if curr_count == 0:
                        nb_calls_by_pass[pass_id] = sum(
                            _native_autograd._will_engine_execute_node(node)
                            for node in grad_fns
                            if node is not None)
                    nb_calls = nb_calls_by_pass.get(pass_id)
                    if nb_calls is None:
                        raise AssertionError("Expected nb_calls to be set")
                    if curr_count + 1 >= nb_calls:
                        ready_grads = buffer.pop(pass_id)
                        count.pop(pass_id, None)
                        nb_calls_by_pass.pop(pass_id, None)

                if ready_grads is not None:
                    fn(ready_grads)

            return inner_hook

        handles = tuple(
            tensor.register_hook(get_inner_hook(i))
            for i, tensor in enumerate(tensors))
    else:
        ran_hook: dict = {}

        @functools.wraps(fn)
        def wrapped_fn(grad):
            pass_id = _native_autograd._current_graph_task_id()
            if pass_id == -1:
                raise AssertionError(
                    "expected this hook to be called inside a backward call")
            with lock:
                if pass_id in ran_hook:
                    return
                if len(ran_hook) > 1024:
                    # Evict oldest completed pass ids to bound memory across
                    # long-running training loops.
                    for old_id in list(ran_hook.keys())[:-256]:
                        ran_hook.pop(old_id, None)
                ran_hook[pass_id] = True
            fn(grad)

        handles = tuple(
            tensor.register_hook(wrapped_fn)
            for tensor in tensors
            if tensor.requires_grad)

    return _MultiHandle(handles)



@contextmanager
def saved_tensor_hooks(pack_hook, unpack_hook):
    """Context manager that installs a (pack, unpack) pair for every tensor
    saved via :meth:`~tensorplay.autograd.Function`'s ``save_for_backward``
    while active.

    * ``pack_hook(tensor)`` runs once per saved tensor at save time and may
      return any object (e.g. a CPU copy, a key into external storage).
    * ``unpack_hook(packed)`` runs when ``ctx.saved_tensors`` reads it back
      and must return an equivalent :class:`tensorplay.Tensor`.

    If either hook raises, the exception is surfaced from the corresponding
    operation.
    """
    _hook_stack.append((pack_hook, unpack_hook))
    native_push = getattr(_native_autograd, "_push_saved_tensors_hooks", None)
    native_pop = getattr(_native_autograd, "_pop_saved_tensors_hooks", None)
    native_active = False
    try:
        if native_push is not None:
            native_push(pack_hook, unpack_hook)
            native_active = True
        yield
    finally:
        if native_active:
            native_pop()
        _hook_stack.pop()


saved_tensors_hooks = saved_tensor_hooks


@contextmanager
def save_on_cpu(pin_memory: bool = False, device_type: str = "cuda"):
    """Store saved values in host memory and restore their original device."""
    del device_type

    def pack(tensor):
        device = tensor.device
        if str(device.type) == "cpu":
            return tensor, device
        host = tensor.to(tensorplay.Device(tensorplay.DeviceType.CPU),
                         non_blocking=False, copy=True)
        if pin_memory:
            host = host.pin_memory()
        return host, device

    def unpack(packed):
        host, device = packed
        if str(device.type) == "cpu":
            return host
        return host.to(device, non_blocking=pin_memory, copy=True)

    with saved_tensor_hooks(pack, unpack):
        yield


@contextmanager
def disable_saved_tensors_hooks():
    """Suppress every enclosing ``saved_tensors_hooks`` pair inside this
    block: saved tensors are stored as-is, with no pack or unpack call.

    A ``None`` marker turns the Python side off while identity hooks keep the
    native path in its own no-op mode, so a pair installed outside cannot
    resurface for a save made in here.
    """
    def identity(tensor):
        return tensor

    _hook_stack.append(None)
    _native_autograd._push_saved_tensors_hooks(identity, identity)
    try:
        yield
    finally:
        _native_autograd._pop_saved_tensors_hooks()
        _hook_stack.pop()


def _current_pair():
    pair = _hook_stack[-1] if _hook_stack else None
    return pair
