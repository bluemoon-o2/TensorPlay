# Copyright 2026 TensorPlay Authors
# SPDX-License-Identifier: Apache-2.0
"""Backend registry and ``backend="auto"`` negotiation for ``GraphRuntime``.

Out-of-tree accelerator plugins (such as Ascend NPU, Moore Threads MUSA,
Cambricon MLU MagicMind, or TensorRT) register a compile adapter once here so
``GraphRuntime`` selects the highest-priority compatible compiler backend on
the active device without hardcoding vendor imports in upper runtimes.
"""

from __future__ import annotations

import importlib.util
import threading
from dataclasses import dataclass
from typing import Any, Callable

import tensorplay as tp
from tensorplay.ops.mega import detect_backend

__all__ = [
    "BackendRegistration",
    "register_serve_backend",
    "unregister_serve_backend",
    "list_serve_backends",
    "resolve_serve_backend",
]


@dataclass(frozen=True)
class BackendRegistration:
    """Descriptor for one compiled-graph backend usable by :class:`GraphRuntime`."""

    name: str
    compile_fn: Callable[..., Any]
    is_available_fn: Callable[[str], bool]
    priority: int = 0
    device_types: tuple[str, ...] = ()
    supports_refit: bool = False
    supports_graph_capture: bool = False


_BACKENDS: dict[str, BackendRegistration] = {}
_BACKENDS_LOCK = threading.RLock()

# Default backend ordering per accelerator family (all 12 backends) when backend="auto".
_DEFAULT_DEVICE_ORDER: dict[str, tuple[str, ...]] = {
    "cuda": ("tensorrt", "stax", "eager"),
    "metax": ("stax", "eager"),
    "corex": ("stax", "eager"),
    "rocm": ("stax", "eager"),
    "dcu": ("stax", "eager"),
    "npu": ("npu", "stax", "eager"),
    "musa": ("musa", "stax", "eager"),
    "mlu": ("magicmind", "mlu", "stax", "eager"),
    "gcu": ("gcu", "stax", "eager"),
    "mps": ("stax", "eager"),
    "vulkan": ("stax", "eager"),
    "cpu": ("stax", "eager"),
}


def _module_present(mod_name: str) -> bool:
    try:
        return importlib.util.find_spec(mod_name) is not None
    except Exception:
        return False


def register_serve_backend(
    name: str,
    *,
    compile_fn: Callable[..., Any],
    is_available_fn: Callable[[str], bool],
    priority: int = 0,
    device_types: tuple[str, ...] = (),
    supports_refit: bool = False,
    supports_graph_capture: bool = False,
) -> BackendRegistration:
    """Register a compilation backend for :class:`GraphRuntime`.

    Args:
        name (str): Case-insensitive backend identifier (e.g. ``"tensorrt"``).
        compile_fn (Callable[..., Any]): Adapter callable with signature
            ``compile_fn(module, *, dynamic=False, options=None)``.
        is_available_fn (Callable[[str], bool]): Predicate accepting a
            normalized device type string (e.g. ``"cuda"``) and returning
            whether the backend can run on that device.
        priority (int, optional): Tie-breaking priority used during
            ``backend="auto"`` negotiation (higher wins). Defaults to ``0``.
        device_types (tuple[str, ...], optional): Restrict backend eligibility
            to these normalized device types; empty tuple means any device.
        supports_refit (bool, optional): Whether compiled artifacts support
            in-place weight refitting without invalidating buckets.
        supports_graph_capture (bool, optional): Whether compiled callables can
            be safely captured inside :class:`tensorplay.accelerator.Graph`.

    Returns:
        BackendRegistration: The stored registration descriptor.

    Raises:
        ValueError: If ``name`` is empty after stripping whitespace.
        TypeError: If ``compile_fn`` or ``is_available_fn`` is not callable.
    """
    key = str(name).strip().lower()
    if not key:
        raise ValueError("backend name must be non-empty")
    if not callable(compile_fn):
        raise TypeError("compile_fn must be callable")
    if not callable(is_available_fn):
        raise TypeError("is_available_fn must be callable")
    reg = BackendRegistration(
        name=key,
        compile_fn=compile_fn,
        is_available_fn=is_available_fn,
        priority=int(priority),
        device_types=tuple(d.strip().lower() for d in device_types),
        supports_refit=bool(supports_refit),
        supports_graph_capture=bool(supports_graph_capture),
    )
    with _BACKENDS_LOCK:
        _BACKENDS[key] = reg
    return reg


def unregister_serve_backend(name: str) -> bool:
    """Unregister a previously registered serve backend.

    Args:
        name (str): Case-insensitive backend name to remove.

    Returns:
        bool: ``True`` if a backend was removed, ``False`` if ``name`` was not
        registered.
    """
    key = str(name).strip().lower()
    with _BACKENDS_LOCK:
        return _BACKENDS.pop(key, None) is not None


def list_serve_backends(device: Any = None) -> tuple[str, ...]:
    """Return sorted names of registered :class:`GraphRuntime` backends.

    Args:
        device (Any, optional): If provided, filter the list to backends
            compatible with and currently available on ``device``.

    Returns:
        tuple[str, ...]: Alphabetically sorted backend names.
    """
    with _BACKENDS_LOCK:
        entries = list(_BACKENDS.values())
    if device is None:
        return tuple(sorted(e.name for e in entries))
    dev_type = detect_backend(device)
    avail = []
    for reg in entries:
        if reg.device_types and dev_type not in reg.device_types:
            continue
        try:
            if reg.is_available_fn(dev_type):
                avail.append(reg.name)
        except Exception:
            continue
    return tuple(sorted(avail))


def resolve_serve_backend(
    backend: str = "auto",
    *,
    device: Any = None,
    preference: tuple[str, ...] | None = None,
) -> BackendRegistration:
    """Resolve the active :class:`BackendRegistration` for ``backend`` and ``device``.

    When ``backend="auto"``, tries ``preference`` first, then the built-in
    per-device ordering (excluding ``"eager"``), then remaining registered
    backends by descending priority, falling back to ``"eager"`` last.

    Args:
        backend (str, optional): Explicit backend name or ``"auto"``. Defaults
            to ``"auto"``.
        device (Any, optional): Target device used to determine backend
            availability.
        preference (tuple[str, ...] | None, optional): Optional ordered backend
            names preferred ahead of the default per-device order.

    Returns:
        BackendRegistration: Selected backend descriptor.

    Raises:
        KeyError: If an explicit non-``"auto"`` backend name is unknown.
        RuntimeError: If an explicit backend is registered but unavailable on
            ``device``.
    """
    dev_type = detect_backend(device)
    requested = str(backend).strip().lower()
    with _BACKENDS_LOCK:
        snapshot = dict(_BACKENDS)

    if requested and requested != "auto":
        reg = snapshot.get(requested)
        if reg is None:
            raise KeyError(
                f"Unknown GraphRuntime backend {requested!r}; registered: {sorted(snapshot)}"
            )
        if not reg.is_available_fn(dev_type):
            raise RuntimeError(
                f"GraphRuntime backend {requested!r} is not available on device '{dev_type}'"
            )
        return reg

    # Auto-selection: explicit preference -> device default order (excluding eager)
    # -> remaining backends sorted by descending priority -> eager fallback last.
    ordered_names: list[str] = []
    if preference:
        ordered_names.extend(p.strip().lower() for p in preference)
    for item in _DEFAULT_DEVICE_ORDER.get(dev_type, ("stax",)):
        if item != "eager":
            ordered_names.append(item)
    remaining = sorted(
        (r for r in snapshot.values() if r.name not in ordered_names and r.name != "eager"),
        key=lambda r: r.priority,
        reverse=True,
    )
    ordered_names.extend(r.name for r in remaining)
    ordered_names.append("eager")

    seen: set[str] = set()
    for name in ordered_names:
        if name in seen:
            continue
        seen.add(name)
        reg = snapshot.get(name)
        if reg is None:
            continue
        if reg.device_types and dev_type not in reg.device_types:
            continue
        try:
            if reg.is_available_fn(dev_type):
                return reg
        except Exception:
            continue

    return snapshot["eager"]


# ---------------------------------------------------------------------------
# Built-in backend registrations
# ---------------------------------------------------------------------------


def _compile_eager(module: Any, *, dynamic: bool = False, options: dict[str, Any] | None = None) -> Any:
    del dynamic, options
    return module


def _compile_stax(module: Any, *, dynamic: bool = False, options: dict[str, Any] | None = None) -> Any:
    opts = dict(options) if options else {}
    return tp.compile(module, backend="stax", dynamic=dynamic, options=opts or None)


_ALL_STAX_DEVICE_TYPES: tuple[str, ...] = (
    "cuda",
    "metax",
    "corex",
    "rocm",
    "dcu",
    "cpu",
    "mps",
    "vulkan",
    "npu",
    "musa",
    "mlu",
    "gcu",
)


def _stax_available(dev_type: str) -> bool:
    if dev_type not in _ALL_STAX_DEVICE_TYPES:
        return False
    try:
        from tensorplay.compiler.backends import stax as _stax_mod

        fn = getattr(_stax_mod, "is_available", None)
        return bool(fn()) if callable(fn) else True
    except Exception:
        return False


def _compile_tensorrt(module: Any, *, dynamic: bool = False, options: dict[str, Any] | None = None) -> Any:
    opts = dict(options) if options else {}
    return tp.compile(module, backend="tensorrt", dynamic=dynamic, options=opts or None)


def _tensorrt_available(dev_type: str) -> bool:
    if dev_type != "cuda" or not tp.cuda.is_available():
        return False
    return _module_present("tensorplay_tensorrt") and _module_present("tensorrt")


def _compile_named_compiler(backend_name: str) -> Callable[..., Any]:
    def _compile(module: Any, *, dynamic: bool = False, options: dict[str, Any] | None = None) -> Any:
        opts = dict(options) if options else {}
        return tp.compile(module, backend=backend_name, dynamic=dynamic, options=opts or None)

    return _compile


def _npu_available(dev_type: str) -> bool:
    return dev_type == "npu" and _module_present("tensorplay_npu")


def _musa_available(dev_type: str) -> bool:
    return dev_type == "musa" and _module_present("tensorplay_musa")


def _magicmind_available(dev_type: str) -> bool:
    return dev_type == "mlu" and _module_present("tensorplay_mlu")


def _gcu_available(dev_type: str) -> bool:
    return dev_type == "gcu" and _module_present("tensorplay_gcu")


register_serve_backend(
    "tensorrt",
    compile_fn=_compile_tensorrt,
    is_available_fn=_tensorrt_available,
    priority=50,
    device_types=("cuda",),
    supports_refit=True,
    supports_graph_capture=True,
)
register_serve_backend(
    "npu",
    compile_fn=_compile_named_compiler("npu"),
    is_available_fn=_npu_available,
    priority=40,
    device_types=("npu",),
    supports_graph_capture=True,
)
register_serve_backend(
    "musa",
    compile_fn=_compile_named_compiler("musa"),
    is_available_fn=_musa_available,
    priority=40,
    device_types=("musa",),
    supports_graph_capture=True,
)
register_serve_backend(
    "magicmind",
    compile_fn=_compile_named_compiler("magicmind"),
    is_available_fn=_magicmind_available,
    priority=40,
    device_types=("mlu",),
)
register_serve_backend(
    "gcu",
    compile_fn=_compile_eager,
    is_available_fn=_gcu_available,
    priority=30,
    device_types=("gcu",),
    supports_graph_capture=True,
)
register_serve_backend(
    "stax",
    compile_fn=_compile_stax,
    is_available_fn=_stax_available,
    priority=20,
    device_types=_ALL_STAX_DEVICE_TYPES,
    supports_graph_capture=True,
)
register_serve_backend(
    "eager",
    compile_fn=_compile_eager,
    is_available_fn=lambda _dev: True,
    priority=-100,
    supports_refit=True,
    supports_graph_capture=True,
)
