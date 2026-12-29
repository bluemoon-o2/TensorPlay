# mypy: allow-untyped-defs
"""Device-agnostic accelerator helpers.

The accelerator is the non-host device the runtime selects for tensor
work (``None`` on a host-only build). Queries delegate to native hooks
when they match the active accelerator and otherwise dispatch through
the active accelerator's device module.
"""

import inspect
from functools import cache
from typing import Any

import tensorplay

from ._utils import (
    _device_module_for_accelerator,
    _native,
    _native_accelerator,
    _require_accelerator,
    _resolve_device,
)
from .graphs import (
    Graph,
    graph,
    graph_pool_handle,
    is_current_stream_capturing,
    is_graph_supported,
    register_graph_backend,
    unregister_graph_backend,
)
from .memory import (
    empty_cache,
    empty_host_cache,
    get_memory_info,
    max_memory_allocated,
    max_memory_reserved,
    memory_allocated,
    memory_reserved,
    memory_stats,
    reset_accumulated_memory_stats,
    reset_peak_memory_stats,
)
from . import graphs as graphs
from . import memory as memory
from . import random as random

_FALLBACK_BACKENDS = ("cuda", "mps", "vulkan")

__all__ = [
    "Graph",
    "graph",
    "graph_pool_handle",
    "is_current_stream_capturing",
    "is_graph_supported",
    "register_graph_backend",
    "unregister_graph_backend",
    "current_accelerator",
    "current_device_index",
    "get_device_capability",
    "device_count",
    "device_index",
    "empty_cache",
    "empty_host_cache",
    "get_memory_info",
    "graphs",
    "is_available",
    "max_memory_allocated",
    "max_memory_reserved",
    "memory",
    "memory_allocated",
    "memory_reserved",
    "memory_stats",
    "random",
    "reset_accumulated_memory_stats",
    "reset_peak_memory_stats",
    "set_device_index",
    "set_stream",
    "current_stream",
    "synchronize",
]


def _candidate_backends() -> tuple[str, ...]:
    candidates = list(_FALLBACK_BACKENDS)
    mod = _native()
    getter = getattr(mod, "_get_privateuse1_backend_name", None) if mod is not None else None
    if callable(getter):
        try:
            custom = getter()
            if isinstance(custom, str) and custom and custom not in candidates:
                candidates.append(custom)
        except Exception:
            pass
    if "privateuseone" not in candidates:
        candidates.append("privateuseone")
    return tuple(candidates)


def _native_matches_current() -> bool:
    native_acc = _native_accelerator()
    if native_acc is None:
        return False
    acc = current_accelerator()
    return acc is not None and acc.type == native_acc.type


def _takes_zero_args(fn: Any) -> bool:
    try:
        params = [
            p
            for p in inspect.signature(fn).parameters.values()
            if p.kind
            in (
                inspect.Parameter.POSITIONAL_ONLY,
                inspect.Parameter.POSITIONAL_OR_KEYWORD,
                inspect.Parameter.VAR_POSITIONAL,
            )
        ]
        return len(params) == 0
    except (TypeError, ValueError):
        return False


def current_accelerator(check_available: bool = False):
    """Return the active accelerator device type, if one is configured.

    Queries the native runtime first and falls back to probing registered
    accelerator device modules (CUDA, MPS, Vulkan, and PrivateUse1 backends).

    Args:
        check_available (bool, optional): If ``True``, also verify at runtime
            that at least one accelerator device is visible via
            :func:`is_available`. Defaults to ``False``.

    Returns:
        tensorplay.device | None: The active accelerator device (without a
        specific index), or ``None`` on a host-only build or when
        ``check_available=True`` and no device is available.

    Example::

        >>> acc = tensorplay.accelerator.current_accelerator(check_available=True)
        >>> if acc is not None:
        ...     x = tensorplay.empty(4, device=acc)
    """
    acc = _native_accelerator()
    if acc is None:
        for backend_type in _candidate_backends():
            try:
                dev_mod = tensorplay.get_device_module(backend_type)
                probe = getattr(dev_mod, "is_available", None)
                if callable(probe) and probe():
                    acc = tensorplay.device(backend_type)
                    break
            except Exception:
                continue
        if acc is None:
            return None
    if check_available and not is_available():
        return None
    return acc


def device_count() -> int:
    """Return the number of visible devices for the current accelerator.

    Returns:
        int: Number of accelerator devices available to the process, or ``0``
        when no accelerator backend is active.

    Example::

        >>> n = tensorplay.accelerator.device_count()
    """
    if current_accelerator() is None:
        return 0
    dev_mod = _device_module_for_accelerator()
    fn = getattr(dev_mod, "device_count", None)
    if callable(fn):
        return int(fn())
    return 1 if is_available() else 0


def is_available() -> bool:
    """Return whether an accelerator backend is active with at least one visible device.

    Returns:
        bool: ``True`` if :func:`current_accelerator` resolves to a backend and
        that backend reports at least one usable device, otherwise ``False``.

    Example::

        >>> if tensorplay.accelerator.is_available():
        ...     dev = tensorplay.accelerator.current_accelerator()
    """
    if current_accelerator() is None:
        return False
    dev_mod = _device_module_for_accelerator()
    fn = getattr(dev_mod, "is_available", None)
    return bool(fn()) if callable(fn) else False


def current_device_index() -> int:
    """Return the integer index of the currently selected accelerator device.

    Returns:
        int: Zero-based device index for the active accelerator backend.

    Raises:
        RuntimeError: If no accelerator backend is available.
        NotImplementedError: If a multi-device backend does not expose
            ``current_device``.
    """
    if _native_matches_current():
        mod = _native()
        probe = getattr(mod, "_accelerator_getDeviceIndex", None) if mod is not None else None
        if callable(probe):
            return int(probe())
    acc = _require_accelerator()
    dev_mod = _device_module_for_accelerator()
    fn = getattr(dev_mod, "current_device", None)
    if callable(fn):
        return int(fn())
    if device_count() <= 1:
        return 0
    raise NotImplementedError(
        f"Accelerator '{acc.type}' does not implement current_device"
    )


def set_device_index(device) -> None:
    """Select the active device index for the current accelerator.

    Args:
        device (int | str | tensorplay.device): Target device index or device
            specification. Negative integer indices are treated as no-ops.

    Raises:
        RuntimeError: If no accelerator backend is available.
        NotImplementedError: If a multi-device backend does not implement
            ``set_device``.

    Example::

        >>> if tensorplay.accelerator.device_count() > 1:
        ...     tensorplay.accelerator.set_device_index(1)
    """
    index = device if isinstance(device, int) else _resolve_device(
        device, optional=False
    )
    if index < 0:
        return
    if _native_matches_current():
        mod = _native()
        probe = getattr(mod, "_accelerator_setDeviceIndex", None) if mod is not None else None
        if callable(probe):
            probe(index)
            return
    acc = _require_accelerator()
    dev_mod = _device_module_for_accelerator()
    fn = getattr(dev_mod, "set_device", None)
    if callable(fn):
        fn(index)
        return
    if index == 0 and device_count() <= 1:
        return
    raise NotImplementedError(
        f"Accelerator '{acc.type}' does not implement set_device"
    )


@cache
def _default_supported_dtypes() -> frozenset[Any]:
    return frozenset(
        {
            tensorplay.uint8,
            tensorplay.int8,
            tensorplay.int16,
            tensorplay.int32,
            tensorplay.int64,
            tensorplay.uint16,
            tensorplay.bool,
            tensorplay.float16,
            tensorplay.bfloat16,
            tensorplay.float32,
            tensorplay.float64,
            tensorplay.complex64,
            tensorplay.complex128,
        }
    )


@cache
def _cached_native_capability(acc_type: str, index: int) -> dict[str, Any]:
    del acc_type
    mod = _native()
    probe = (
        getattr(mod, "_accelerator_getDeviceCapability", None)
        if mod is not None
        else None
    )
    if callable(probe):
        return dict(probe(index))
    return {"supported_dtypes": set(_default_supported_dtypes())}


def get_device_capability(device=None) -> dict[str, Any]:
    """Return the capability dictionary for an accelerator device.

    Args:
        device (int | str | tensorplay.device | None, optional): Target device,
            device string (e.g. ``"cuda:0"``), integer index, or ``None`` for
            the currently selected device.

    Returns:
        dict[str, Any]: Capability metadata for the device. Always contains a
        ``"supported_dtypes"`` entry mapping to the set of
        :class:`tensorplay.dtype` values supported on the device.

    Raises:
        RuntimeError: If no accelerator backend is available.
    """
    acc = _require_accelerator()
    index = _resolve_device(device, optional=True)
    if _native_matches_current():
        return dict(_cached_native_capability(acc.type, index))
    dev_mod = _device_module_for_accelerator()
    fn = getattr(dev_mod, "get_device_capability", None)
    if callable(fn):
        try:
            raw = fn() if _takes_zero_args(fn) else fn(index)
        except TypeError:
            raw = fn()
        if isinstance(raw, dict):
            return dict(raw)
    return {"supported_dtypes": set(_default_supported_dtypes())}


def current_stream(device=None):
    """Return the currently selected execution stream for an accelerator device.

    Args:
        device (int | str | tensorplay.device | None, optional): Target device
            or ``None`` for the currently selected device.

    Returns:
        Any: Backend stream object currently active on ``device``.

    Raises:
        RuntimeError: If no accelerator is available or the active backend does
            not expose a stream API.
    """
    index = _resolve_device(device, optional=True)
    entry = _stream_entry("current_stream")
    if _takes_zero_args(entry):
        return entry()
    try:
        return entry(index)
    except TypeError:
        return entry()


def set_stream(stream) -> None:
    """Select the current execution stream for the active accelerator device.

    Args:
        stream: Backend stream object compatible with the active accelerator.

    Raises:
        RuntimeError: If no accelerator is available or the active backend does
            not expose a stream API.
    """
    _stream_entry("set_stream")(stream)


def _stream_entry(name: str):
    """``name`` from the accelerator's device module; a backend without
    streams (the default out-of-tree module) says so instead of failing
    somewhere inside another device's runtime."""
    module = _device_module_for_accelerator()
    entry = getattr(module, name, None)
    if entry is None:
        raise RuntimeError(
            f"the {_require_accelerator().type} device module does not provide "
            f"{name}; its backend has no stream API"
        )
    return entry


def synchronize(device=None) -> None:
    """Block until all queued work on an accelerator device has completed.

    This is a no-op when no accelerator backend is active or the active backend
    does not require explicit synchronization.

    Args:
        device (int | str | tensorplay.device | None, optional): Target device,
            integer index, or ``None`` for the currently selected device.
    """
    if current_accelerator() is None:
        return
    index = _resolve_device(device, optional=True)
    if _native_matches_current():
        mod = _native()
        probe = (
            getattr(mod, "_accelerator_synchronizeDevice", None)
            if mod is not None
            else None
        )
        if callable(probe):
            probe(index)
            return
    dev_mod = _device_module_for_accelerator()
    fn = getattr(dev_mod, "synchronize", None)
    if not callable(fn):
        return
    if _takes_zero_args(fn):
        fn()
        return
    try:
        fn(index)
    except TypeError:
        fn()


class device_index:
    """Context manager that temporarily selects an accelerator device index.

    On entry, switches the active device to ``device`` and records the previous
    index; on exit, restores the prior device index. Passing ``None`` makes the
    context manager a no-op.

    Args:
        device (int | str | tensorplay.device | None): Target device or index
            to activate within the ``with`` block, or ``None`` for a no-op.

    Example::

        >>> with tensorplay.accelerator.device_index(0):
        ...     x = tensorplay.ones(4, device=tensorplay.accelerator.current_accelerator())
    """

    def __init__(self, device) -> None:
        self.idx = None if device is None else _resolve_device(device, optional=True)
        self.prev_idx = -1

    def __enter__(self) -> None:
        if self.idx is not None:
            if _native_matches_current():
                mod = _native()
                probe = (
                    getattr(mod, "_accelerator_exchangeDevice", None)
                    if mod is not None
                    else None
                )
                if callable(probe):
                    self.prev_idx = int(probe(self.idx))
                    return
            self.prev_idx = int(current_device_index())
            set_device_index(self.idx)

    def __exit__(self, *exc_info: object) -> None:
        if self.idx is not None:
            if _native_matches_current():
                mod = _native()
                probe = (
                    getattr(mod, "_accelerator_maybeExchangeDevice", None)
                    if mod is not None
                    else None
                )
                if callable(probe):
                    probe(int(self.prev_idx))
                    return
            set_device_index(int(self.prev_idx))
