# mypy: allow-untyped-defs
r"""MPS command graph capture and replay helpers.

Backed by the native :class:`tensorplay._C._mps.Graph` class, capturing
compute dispatches and buffer blits into a replayable Metal 4 command buffer
(using ``MTL4CommandBuffer``, pooled ``MTL4CommandAllocator``s,
``MTL4ArgumentTable``, unified ``MTL4ComputeCommandEncoder``, and
``MTLResidencySet``) with coalesced Metal 3.2 fallback.

Example::

    g = tensorplay.mps.MPSGraph()
    static_input = x.clone()
    with tensorplay.mps.graph(g):
        static_output = model(static_input)
    static_input.copy_(new_batch)
    g.replay()
"""

from __future__ import annotations

import contextlib
from typing import Any, Iterator

__all__ = [
    "MPSGraph",
    "Graph",
    "MPSCommandGraph",
    "graph",
    "graph_pool_handle",
    "is_current_stream_capturing",
]


def _native():
    from .. import _C

    mps_mod = getattr(_C, "_mps", None)
    if mps_mod is None or not hasattr(mps_mod, "Graph"):
        raise RuntimeError(
            "MPS command graphs are not available in this TensorPlay build"
        )
    return mps_mod


def graph_pool_handle() -> int:
    r"""Return an opaque graph memory-pool id shareable across MPS graphs."""
    return int(_native().graph_pool_handle())


def is_current_stream_capturing() -> bool:
    r"""Return ``True`` if the calling thread's current MPS stream is capturing."""
    from .. import _C

    mps_mod = getattr(_C, "_mps", None)
    if mps_mod is None or not hasattr(mps_mod, "is_current_stream_capturing"):
        return False
    return bool(mps_mod.is_current_stream_capturing())


def _resolve_pool(pool: Any) -> int:
    if pool is None:
        return 0
    if isinstance(pool, MPSGraph):
        return pool.pool_id
    if isinstance(pool, int):
        return pool
    if isinstance(pool, (tuple, list)) and len(pool) >= 1 and isinstance(pool[0], int):
        return pool[0]
    pool_attr = getattr(pool, "pool_id", None)
    if isinstance(pool_attr, int):
        return pool_attr
    id_attr = getattr(pool, "id", None)
    if isinstance(id_attr, (tuple, list)) and len(id_attr) >= 1 and isinstance(id_attr[0], int):
        return id_attr[0]
    if isinstance(id_attr, int):
        return id_attr
    raise TypeError(
        "pool must be None, an int from graph_pool_handle(), or another "
        f"MPSGraph; got {type(pool).__name__}"
    )


def _resolve_stream_id(stream: Any) -> int:
    if stream is None:
        return -1
    if isinstance(stream, int):
        return stream
    stream_id = getattr(stream, "stream_id", None)
    if isinstance(stream_id, int):
        return stream_id
    raise TypeError(
        f"stream must be None, an int, or a tensorplay.mps.Stream; got "
        f"{type(stream).__name__}"
    )


class MPSGraph:
    r"""Replayable Metal command graph for Apple Silicon MPS streams."""

    def __init__(self) -> None:
        self._c = _native().Graph()

    def capture_begin(
        self,
        pool: Any = None,
        capture_error_mode: str = "global",
        stream: Any = None,
    ) -> None:
        """Begin capturing GPU work on ``stream`` (or the current stream)."""
        self._c.capture_begin(
            _resolve_pool(pool),
            str(capture_error_mode),
            _resolve_stream_id(stream),
        )

    def capture_end(self) -> None:
        """End capture and finalize the replayable graph executable."""
        self._c.capture_end()

    def instantiate(self) -> None:
        """No-op once finalized at ``capture_end``."""
        self._c.instantiate()

    def replay(self, stream: Any = None) -> None:
        """Replay the captured graph on ``stream`` (or the current stream)."""
        self._c.replay(_resolve_stream_id(stream))

    def stage_and_launch(
        self,
        static_inputs: Any,
        inputs: Any,
        stream: Any = None,
    ) -> None:
        """Copy fresh inputs into static buffers asynchronously and replay."""
        self._c.stage_and_launch(
            list(static_inputs), list(inputs), _resolve_stream_id(stream)
        )

    def reset(self) -> None:
        """Release all captured commands and Metal resources held by this graph."""
        self._c.reset()

    def pool(self) -> int:
        """Return the memory-pool id associated with this graph."""
        return int(self._c.pool_id())

    @property
    def pool_id(self) -> int:
        """Memory-pool id associated with this graph."""
        return int(self._c.pool_id())

    def is_captured(self) -> bool:
        return bool(self._c.is_captured())

    def is_capturing(self) -> bool:
        return bool(self._c.is_capturing())

    def num_nodes(self) -> int:
        return int(self._c.num_nodes())

    def uses_metal4_replay(self) -> bool:
        return bool(self._c.uses_metal4_replay())

    def enable_debug_mode(self) -> None:
        self._c.enable_debug_mode()

    def debug_dump(self, path: str) -> None:
        """Write a Graphviz DOT description of captured nodes to ``path``."""
        self._c.debug_dump(str(path))

    def __del__(self) -> None:
        c_obj = self.__dict__.get("_c")
        if c_obj is not None:
            try:
                c_obj.reset()
            except Exception:
                pass


Graph = MPSGraph
MPSCommandGraph = MPSGraph


@contextlib.contextmanager
def graph(
    mps_graph: MPSGraph,
    pool: Any = None,
    stream: Any = None,
    capture_error_mode: str = "global",
) -> Iterator[MPSGraph]:
    r"""Context manager capturing MPS operations into ``mps_graph``."""
    from . import empty_cache, stream as stream_ctx, synchronize

    synchronize()
    empty_cache()

    cm = stream_ctx(stream) if stream is not None else contextlib.nullcontext()
    with cm:
        mps_graph.capture_begin(
            pool=pool,
            capture_error_mode=capture_error_mode,
            stream=stream,
        )
        succeeded = False
        try:
            yield mps_graph
            succeeded = True
        finally:
            if succeeded:
                mps_graph.capture_end()
            else:
                # Abort cleanly on exception so the stream never stays stuck in
                # capture mode and the original exception propagates intact.
                mps_graph.reset()
