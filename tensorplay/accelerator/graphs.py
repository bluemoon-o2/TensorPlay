# mypy: allow-untyped-defs
"""Device-agnostic capture/replay graphs for the current accelerator.

``Graph`` records a sequence of operations on the active accelerator
backend and replays it with reduced launch overhead.
"""

from typing import Any

from ._utils import _device_module_for_accelerator, _require_accelerator

__all__ = ["Graph"]


def _resolve_graph_cls(acc: Any):
    dev_mod = _device_module_for_accelerator()
    graphs_mod = getattr(dev_mod, "graphs", None)
    for container in (graphs_mod, dev_mod):
        if container is None:
            continue
        for attr in ("Graph", "CUDAGraph"):
            cls = getattr(container, attr, None)
            if isinstance(cls, type):
                return cls
    raise NotImplementedError(
        f"Graph capture is not supported for accelerator '{acc.type}'"
    )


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
    """

    def __init__(
        self,
        keep_graph: bool = False,
        *,
        pool: Any = None,
        capture_error_mode: str = "global",
    ) -> None:
        acc = _require_accelerator()
        graph_cls = _resolve_graph_cls(acc)
        self._accelerator = acc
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
                begin(resolved_pool, resolved_mode)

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
                f"'{self._accelerator.type}'"
            )
        fn()

    def debug_dump(self, debug_path: str) -> None:
        """Dump captured graph diagnostics to ``debug_path`` if supported."""
        fn = getattr(self._graph, "debug_dump", None)
        if not callable(fn):
            raise NotImplementedError(
                f"Graph debug dump is not supported for accelerator "
                f"'{self._accelerator.type}'"
            )
        fn(debug_path)

    def __getattr__(self, name: str) -> Any:
        graph = self.__dict__.get("_graph")
        if graph is not None:
            return getattr(graph, name)
        raise AttributeError(name)

    def __enter__(self):
        from . import empty_cache, empty_host_cache, synchronize

        synchronize()
        empty_cache()
        empty_host_cache()
        self.capture_begin()
        return self

    def __exit__(self, *exc_info: object) -> None:
        self.capture_end()
