# mypy: allow-untyped-defs
"""Device-agnostic capture/replay graphs for the current accelerator.

``Graph`` records a sequence of operations on the active accelerator
backend and replays it with reduced launch overhead. Out-of-tree backends
(such as Ascend NPU ``ACLGraph`` or Moore Threads ``MUSAGraph``) can either
expose a graph class on their device module or register explicitly via
:func:`register_graph_backend`.
"""

from __future__ import annotations

import contextlib
import threading
from dataclasses import dataclass
from typing import Any, Callable, Iterator

import tensorplay

from ._utils import _device_module_for_accelerator, _require_accelerator

__all__ = [
    "Graph",
    "graph",
    "graph_pool_handle",
    "is_current_stream_capturing",
    "is_graph_supported",
    "register_graph_backend",
    "unregister_graph_backend",
]


@dataclass(frozen=True)
class _GraphBackendEntry:
    graph_cls: type
    pool_handle_fn: Callable[[], Any] | None = None
    is_capturing_fn: Callable[[], bool] | None = None
    context_fn: Callable[..., Any] | None = None


_GRAPH_BACKENDS: dict[str, _GraphBackendEntry] = {}
_GRAPH_LOCK = threading.RLock()
_GRAPH_ATTR_NAMES = (
    "Graph",
    "CUDAGraph",
    "MPSGraph",
    "ACLGraph",
    "NPUGraph",
    "MUSAGraph",
    "GCUGraph",
)


def _normalize_backend_name(backend: Any) -> str:
    if isinstance(backend, tensorplay.device):
        name = backend.type
    else:
        name = str(backend).strip().lower()
        if ":" in name:
            name = name.split(":", 1)[0]
    if name == "privateuseone":
        mod = getattr(tensorplay, "_C", None)
        getter = getattr(mod, "_get_privateuse1_backend_name", None) if mod is not None else None
        if callable(getter):
            try:
                custom = getter()
                if isinstance(custom, str) and custom:
                    return custom.strip().lower()
            except Exception:
                pass
    return name


def register_graph_backend(
    backend: str,
    graph_cls: type,
    *,
    pool_handle_fn: Callable[[], Any] | None = None,
    is_capturing_fn: Callable[[], bool] | None = None,
    context_fn: Callable[..., Any] | None = None,
) -> None:
    """Register a backend graph implementation for ``tp.accelerator.Graph``."""
    key = _normalize_backend_name(backend)
    if not key:
        raise ValueError("backend must be a non-empty string")
    if not isinstance(graph_cls, type):
        raise TypeError(f"graph_cls must be a class, got {type(graph_cls).__name__}")
    with _GRAPH_LOCK:
        _GRAPH_BACKENDS[key] = _GraphBackendEntry(
            graph_cls=graph_cls,
            pool_handle_fn=pool_handle_fn,
            is_capturing_fn=is_capturing_fn,
            context_fn=context_fn,
        )


def unregister_graph_backend(backend: str) -> bool:
    """Remove an explicit graph backend registration."""
    key = _normalize_backend_name(backend)
    with _GRAPH_LOCK:
        return _GRAPH_BACKENDS.pop(key, None) is not None


def _lookup_registered(acc_name: str) -> _GraphBackendEntry | None:
    with _GRAPH_LOCK:
        return _GRAPH_BACKENDS.get(acc_name)


def _device_module_for_name(acc_name: str | None) -> Any:
    if acc_name:
        try:
            return tensorplay.get_device_module(acc_name)
        except Exception:
            pass
    try:
        return _device_module_for_accelerator()
    except Exception:
        return None


def _resolve_backend_name(device: Any = None) -> str:
    if device is not None:
        return _normalize_backend_name(device)
    acc = _require_accelerator()
    return _normalize_backend_name(acc)


def _resolve_graph_cls(acc: Any):
    acc_name = _normalize_backend_name(acc)
    entry = _lookup_registered(acc_name)
    if entry is not None:
        return entry.graph_cls
    dev_mod = _device_module_for_name(acc_name)
    graphs_mod = getattr(dev_mod, "graphs", None) if dev_mod is not None else None
    for container in (graphs_mod, dev_mod):
        if container is None:
            continue
        for attr in _GRAPH_ATTR_NAMES:
            cls = getattr(container, attr, None)
            if isinstance(cls, type):
                return cls
    raise NotImplementedError(
        f"Graph capture is not supported for accelerator '{acc_name}'"
    )


def is_graph_supported(device: Any = None) -> bool:
    """Return ``True`` if capture/replay graphs are available for ``device``."""
    try:
        acc_name = _resolve_backend_name(device)
    except Exception:
        return False
    if acc_name == "cpu":
        return False
    try:
        _resolve_graph_cls(acc_name)
        return True
    except Exception:
        return False


def graph_pool_handle(device: Any = None) -> Any:
    """Return a backend graph memory-pool token, or ``None`` if unsupported."""
    try:
        acc_name = _resolve_backend_name(device)
    except Exception:
        return None
    entry = _lookup_registered(acc_name)
    if entry is not None and entry.pool_handle_fn is not None:
        return entry.pool_handle_fn()
    dev_mod = _device_module_for_name(acc_name)
    graphs_mod = getattr(dev_mod, "graphs", None) if dev_mod is not None else None
    for container in (graphs_mod, dev_mod):
        if container is None:
            continue
        fn = getattr(container, "graph_pool_handle", None)
        if callable(fn):
            return fn()
    return None


def is_current_stream_capturing(device: Any = None) -> bool:
    """Return ``True`` when the active stream is currently capturing a graph."""
    try:
        acc_name = _resolve_backend_name(device)
    except Exception:
        return False
    entry = _lookup_registered(acc_name)
    if entry is not None and entry.is_capturing_fn is not None:
        return bool(entry.is_capturing_fn())
    dev_mod = _device_module_for_name(acc_name)
    graphs_mod = getattr(dev_mod, "graphs", None) if dev_mod is not None else None
    for container in (graphs_mod, dev_mod):
        if container is None:
            continue
        fn = getattr(container, "is_current_stream_capturing", None)
        if callable(fn):
            try:
                return bool(fn())
            except Exception:
                return False
    return False


def _unwrap_pool(pool: Any) -> Any:
    if isinstance(pool, Graph):
        return pool.pool()
    return pool


class Graph:
    """Capture/replay graph on the current accelerator device.

    Args:
        keep_graph: accepted for generic code; the executable is
            compiled when capture ends in backends that eagerly instantiate.
        pool: ``None`` captures into a fresh private pool, otherwise a
            pool id from the backend's pool handle, another graph, or
            another graph's pool id shares that pool.
        capture_error_mode: ``"global"`` fails the capture on unsafe
            calls anywhere in the process, ``"thread_local"`` only
            watches this thread, ``"relaxed"`` skips the guards.
        device: optional accelerator type/device override (defaults to active
            accelerator).
    """

    def __init__(
        self,
        keep_graph: bool = False,
        *,
        pool: Any = None,
        capture_error_mode: str = "global",
        device: Any = None,
    ) -> None:
        acc_name = _resolve_backend_name(device)
        graph_cls = _resolve_graph_cls(acc_name)
        self._accelerator = tensorplay.device(acc_name) if device is None else device
        self._backend_name = acc_name
        self._graph = graph_cls()
        self.keep_graph = keep_graph
        self.graph_pool = pool
        self.capture_error_mode = capture_error_mode

    def capture_begin(
        self,
        pool: Any = "__unset__",
        capture_error_mode: Any = "__unset__",
        stream: Any = None,
    ) -> None:
        """Begin capture on the current stream with the stored settings."""
        resolved_pool = _unwrap_pool(
            self.graph_pool if pool == "__unset__" else pool
        )
        resolved_mode = (
            self.capture_error_mode
            if capture_error_mode == "__unset__"
            else capture_error_mode
        )
        begin = self._graph.capture_begin
        if stream is not None:
            begin(resolved_pool, resolved_mode, stream)
        else:
            try:
                begin(resolved_pool, resolved_mode, None)
            except TypeError:
                try:
                    begin(resolved_pool, resolved_mode)
                except TypeError:
                    begin()

    def capture_end(self) -> None:
        """End capture and compile the executable."""
        self._graph.capture_end()

    def instantiate(self) -> None:
        """Instantiate the captured executable if the backend defers it."""
        fn = getattr(self._graph, "instantiate", None)
        if callable(fn):
            fn()

    def replay(self, *args: Any, **kwargs: Any) -> None:
        """Replay the captured graph."""
        self._graph.replay(*args, **kwargs)

    def reset(self) -> None:
        """Release resources held by the captured graph."""
        fn = getattr(self._graph, "reset", None)
        if callable(fn):
            fn()

    def pool(self):
        """Opaque id of this graph's memory pool, shareable with others."""
        fn = getattr(self._graph, "pool", None)
        if callable(fn):
            return fn()
        return getattr(self._graph, "pool_id", None)

    def enable_debug_mode(self) -> None:
        """Enable backend graph debug reporting if supported."""
        fn = getattr(self._graph, "enable_debug_mode", None)
        if not callable(fn):
            raise NotImplementedError(
                f"Graph debug mode is not supported for accelerator "
                f"'{self._backend_name}'"
            )
        fn()

    def debug_dump(self, debug_path: str) -> None:
        """Dump captured graph diagnostics to ``debug_path`` if supported."""
        fn = getattr(self._graph, "debug_dump", None)
        if not callable(fn):
            raise NotImplementedError(
                f"Graph debug dump is not supported for accelerator "
                f"'{self._backend_name}'"
            )
        fn(debug_path)

    def __getattr__(self, name: str) -> Any:
        graph_obj = self.__dict__.get("_graph")
        if graph_obj is not None:
            return getattr(graph_obj, name)
        raise AttributeError(name)

    def __enter__(self):
        from . import empty_cache, empty_host_cache, synchronize

        try:
            synchronize()
            empty_cache()
            empty_host_cache()
        except Exception:
            pass
        self.capture_begin()
        return self

    def __exit__(self, *exc_info: object) -> None:
        if exc_info and exc_info[0] is not None and self._backend_name == "mps":
            self.reset()
            return
        self.capture_end()


@contextlib.contextmanager
def graph(
    graph_obj: Graph,
    pool: Any = None,
    stream: Any = None,
    capture_error_mode: str = "global",
) -> Iterator[Graph]:
    """Device-agnostic context manager capturing work into ``graph_obj``."""
    entry = _lookup_registered(graph_obj._backend_name)
    if entry is not None and entry.context_fn is not None:
        with entry.context_fn(
            graph_obj._graph,
            pool=_unwrap_pool(pool),
            stream=stream,
            capture_error_mode=capture_error_mode,
        ):
            yield graph_obj
        return

    graph_obj.capture_begin(
        pool=pool if pool is not None else graph_obj.graph_pool,
        capture_error_mode=capture_error_mode,
        stream=stream,
    )
    try:
        yield graph_obj
    finally:
        graph_obj.capture_end()


def _register_builtin_graph_backends() -> None:
    try:
        from tensorplay.mps import graphs as mps_graphs

        register_graph_backend(
            "mps",
            mps_graphs.MPSGraph,
            pool_handle_fn=mps_graphs.graph_pool_handle,
            is_capturing_fn=mps_graphs.is_current_stream_capturing,
            context_fn=mps_graphs.graph,
        )
    except Exception:
        pass


_register_builtin_graph_backends()
