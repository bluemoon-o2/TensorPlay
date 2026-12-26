# mypy: allow-untyped-defs
"""Device-agnostic memory queries for the current accelerator.

Every function below targets the active accelerator backend and accepts
a device object, a spelling such as ``"cuda:1"``, an integer index, or
``None`` for the current device.
"""

import inspect
from typing import Any

from ._utils import (
    _device_module_for_accelerator,
    _native,
    _native_accelerator,
    _require_accelerator,
    _resolve_device,
)

__all__ = [
    "empty_cache",
    "empty_host_cache",
    "get_memory_info",
    "max_memory_allocated",
    "max_memory_reserved",
    "memory_allocated",
    "memory_reserved",
    "memory_stats",
    "reset_accumulated_memory_stats",
    "reset_peak_memory_stats",
]


def _current_accelerator():
    from . import current_accelerator

    return current_accelerator()


def _has_accelerator() -> bool:
    try:
        return _current_accelerator() is not None
    except Exception:
        return False


def _native_matches_current() -> bool:
    native_acc = _native_accelerator()
    if native_acc is None:
        return False
    acc = _current_accelerator()
    return acc is not None and acc.type == native_acc.type


def _resolve_backend_fn(name: str):
    dev_mod = _device_module_for_accelerator()
    mem_mod = getattr(dev_mod, "memory", None)
    if mem_mod is not None:
        fn = getattr(mem_mod, name, None)
        if callable(fn):
            return fn
    fn = getattr(dev_mod, name, None)
    return fn if callable(fn) else None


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


def _call_memory_fn(
    name: str, device: Any = None, *, required: bool = True
) -> Any:
    acc = _require_accelerator()
    index = _resolve_device(device, optional=True)
    fn = _resolve_backend_fn(name)
    if fn is None:
        if not required:
            return None
        raise NotImplementedError(
            f"Memory API '{name}' is not supported for accelerator '{acc.type}'"
        )
    if _takes_zero_args(fn):
        if index > 0:
            raise ValueError(
                f"Accelerator '{acc.type}' only supports device index 0 for "
                f"'{name}', got {index}"
            )
        return fn()
    try:
        return fn(device)
    except TypeError:
        if index <= 0:
            return fn()
        raise


def empty_cache() -> None:
    """Release unoccupied cached device memory held by the allocator."""
    if not _has_accelerator():
        return
    fn = _resolve_backend_fn("empty_cache")
    if callable(fn):
        fn()


def empty_host_cache() -> None:
    """Release unoccupied cached host memory."""
    acc = _current_accelerator()
    if acc is None:
        return
    if _native_matches_current():
        mod = _native()
        native_generic = (
            getattr(mod, "_accelerator_emptyHostCache", None)
            if mod is not None
            else None
        )
        if callable(native_generic):
            native_generic()
            return
    fn = _resolve_backend_fn("empty_host_cache")
    if callable(fn):
        fn()
        return
    if acc.type == "cuda" and _native_matches_current():
        mod = _native()
        native_fn = (
            getattr(mod, "_cuda_emptyHostCache", None) if mod is not None else None
        )
        if callable(native_fn):
            native_fn()


def get_memory_info(device: Any = None) -> tuple[int, int]:
    """Free and total device memory in bytes for the given device."""
    acc = _require_accelerator()
    index = _resolve_device(device, optional=True)
    if _native_matches_current():
        mod = _native()
        probe = (
            getattr(mod, "_accelerator_getMemoryInfo", None)
            if mod is not None
            else None
        )
        if callable(probe):
            free, total = probe(index)
            return (int(free), int(total))

    for candidate in ("mem_get_info", "get_memory_info"):
        fn = _resolve_backend_fn(candidate)
        if fn is not None:
            if _takes_zero_args(fn):
                free, total = fn()
            else:
                try:
                    free, total = fn(device)
                except TypeError:
                    free, total = fn()
            return (int(free), int(total))

    rec_max = _resolve_backend_fn("recommended_max_memory")
    if rec_max is not None:
        total = int(rec_max())
        used = 0
        for used_name in (
            "driver_allocated_memory",
            "current_allocated_memory",
            "memory_allocated",
        ):
            used_fn = _resolve_backend_fn(used_name)
            if used_fn is not None:
                used = int(used_fn() if _takes_zero_args(used_fn) else used_fn(device))
                break
        return (max(0, total - used), total)

    raise NotImplementedError(
        f"Memory API 'get_memory_info' is not supported for accelerator '{acc.type}'"
    )


def memory_stats(device: Any = None) -> dict[str, Any]:
    """Allocator statistics for the given device."""
    return dict(_call_memory_fn("memory_stats", device, required=True))


def memory_allocated(device: Any = None) -> int:
    """Bytes currently occupied by live tensors on the given device."""
    return int(_call_memory_fn("memory_allocated", device, required=True))


def max_memory_allocated(device: Any = None) -> int:
    """Peak bytes occupied by live tensors on the given device."""
    return int(_call_memory_fn("max_memory_allocated", device, required=True))


def memory_reserved(device: Any = None) -> int:
    """Bytes currently managed by the allocator on the given device."""
    return int(_call_memory_fn("memory_reserved", device, required=True))


def max_memory_reserved(device: Any = None) -> int:
    """Peak bytes managed by the allocator on the given device."""
    return int(_call_memory_fn("max_memory_reserved", device, required=True))


def reset_accumulated_memory_stats(device: Any = None) -> None:
    """Reset historical accumulation counters on the given device."""
    if not _has_accelerator():
        return
    _call_memory_fn("reset_accumulated_memory_stats", device, required=False)


def reset_peak_memory_stats(device: Any = None) -> None:
    """Reset peak counters on the given device."""
    if not _has_accelerator():
        return
    _call_memory_fn("reset_peak_memory_stats", device, required=False)
