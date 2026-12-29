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
    """The accelerator device selected at build time, if any.

    Returns ``None`` on a host-only build. With ``check_available``
    set, a runtime availability probe is also required before the
    device is reported.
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
    """Number of devices for the current accelerator, or zero without one."""
    if current_accelerator() is None:
        return 0
    dev_mod = _device_module_for_accelerator()
    fn = getattr(dev_mod, "device_count", None)
    if callable(fn):
        return int(fn())
    return 1 if is_available() else 0


def is_available() -> bool:
    """Whether an accelerator was built and at least one device is visible."""
    if current_accelerator() is None:
        return False
    dev_mod = _device_module_for_accelerator()
    fn = getattr(dev_mod, "is_available", None)
    return bool(fn()) if callable(fn) else False


def current_device_index() -> int:
    """Index of the currently selected accelerator device."""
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
    """Select the accelerator device by index; negative indices are no-ops."""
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
    """Capability map for an accelerator device.

    The map carries a ``supported_dtypes`` set listing the data types
    that can be allocated on the device.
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
    """The currently selected stream for an accelerator device."""
    index = _resolve_device(device, optional=True)
    entry = _stream_entry("current_stream")
    if _takes_zero_args(entry):
        return entry()
    try:
        return entry(index)
    except TypeError:
        return entry()


def set_stream(stream) -> None:
    """Select the current stream for the accelerator device."""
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
    """Wait for all work on an accelerator device to complete."""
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
    """Temporarily select an accelerator device index."""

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
