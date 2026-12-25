"""Recorded CUDA graphs as a tree of input paths over one memory pool.

A recording captures the addresses of the tensors it was recorded against, so
a call whose tensors live elsewhere cannot replay it.  The manager here gives
a recording private input buffers for the arguments that move, copies a call's
moving tensors onto them and replays: a moved input costs a copy instead of a
fall back to the uncaptured artifact.  Once a call shows that an argument
stays at the same address, a later recording reads it there directly and
stages only the rest, so state and saved values cost no copy per replay.
Outputs are copied out for the same reason, so a caller may keep the result
of one call while the next one runs.

Each distinct input layout is a node below the path that produced it.  A
layout that has been recorded before replays its node; a layout that has not
records a child, so alternating between shapes keeps both recordings.  Every
recording captures into one allocator pool, so memory released by an evicted
node can serve a later recording.

What is not here: the allocator-side checkpointing that would let a live node
release its memory back to the shared pool while its outputs stay readable.
Until that exists every live node holds its own static outputs, and memory is
reclaimed when a node is evicted.
"""

from __future__ import annotations

import threading
import weakref
from typing import Any, Optional, Sequence

from .cudagraphs import (
    CudaGraphError,
    CudaGraphInputDrift,
    _input_data_ptr as _input_ptr,
    _looks_tensor,
    _output_structure,
    _pin_launch_stream_to_capture,
    _shape_signature,
    _stage_input,
)

#: Stable input bytes below which binding them instead of copying is not
#: worth the one extra recording it takes to learn they stay in place.
_STABLE_BIND_MIN_BYTES = 64 * 1024


class MarkStepBox:
    """Process-wide counter advanced by :func:`mark_step_begin`."""

    mark_step_counter: int = 0


_step_lock = threading.Lock()
_tree_managers: "weakref.WeakSet[CUDAGraphTreeManager]" = weakref.WeakSet()


def current_step_epoch() -> int:
    """Return the current CUDA graph step generation."""

    return MarkStepBox.mark_step_counter


def mark_step_begin() -> None:
    """Mark the beginning of a new training or inference iteration.

    Resets every active tree manager's execution cursor back to the root so
    the next recorded or replayed path does not chain onto a previous step's
    leaf node, and notifies compiled CUDA-graph callables to drop stale
    per-step output-liveness state.
    """

    with _step_lock:
        MarkStepBox.mark_step_counter += 1
        epoch = MarkStepBox.mark_step_counter
        managers = list(_tree_managers)
    for manager in managers:
        manager._on_step_begin(epoch)
    from .cudagraphs import CudagraphsBackend

    CudagraphsBackend.mark_step_begin(epoch)


def reset_step_counter() -> None:
    """Reset the step generation counter and synchronize live instances."""

    with _step_lock:
        MarkStepBox.mark_step_counter = 0
        managers = list(_tree_managers)
    for manager in managers:
        manager._step_epoch = 0
        manager._last = None
    from .cudagraphs import CudagraphsBackend

    for callable_ in list(CudagraphsBackend._callables):
        callable_._step_epoch = 0
        callable_._last_output_refs = ()
        callable_._drifts = 0
    for manager in list(CudagraphsBackend._managers):
        if hasattr(manager, "_step_epoch"):
            manager._step_epoch = 0
        if hasattr(manager, "_last"):
            manager._last = None


def _input_nbytes(value: Any) -> int:
    """Byte size of a tensor-like value, including test stand-ins."""

    numel = getattr(value, "numel", None)
    if callable(numel):
        try:
            return int(numel()) * int(value.element_size())
        except Exception:  # noqa: BLE001 - stand-in without those methods
            pass
    count = 1
    for extent in getattr(value, "shape", ()):
        count *= int(extent)
    dtype = getattr(value, "dtype", None)
    return count * int(getattr(dtype, "itemsize", 4))


class GraphNode:
    """One recorded path: a graph and the inputs it was recorded against."""

    __slots__ = (
        "key",
        "signature",
        "parent",
        "children",
        "graph",
        "static_inputs",
        "static_outputs",
        "tensor_positions",
        "warmup_structure",
        "replays",
        "last_used",
        "bound_positions",
        "layout_bound",
        "seen_ptrs",
        "fn",
        "bound_checks",
        "staged_positions",
        "staged_set",
        "staged_static",
        "stage_fn",
        "all_tensor_inputs",
    )

    def __init__(
        self,
        key: str,
        signature: tuple,
        parent: Optional["GraphNode"],
        graph: Any,
        static_inputs: list[Any],
        static_outputs: list[Any],
        tensor_positions: tuple[int, ...],
        warmup_structure: tuple,
        bound_positions: frozenset = frozenset(),
        *,
        layout_bound: frozenset = frozenset(),
        fn: Any = None,
    ) -> None:
        self.key = key
        self.signature = signature
        self.parent = parent
        self.children: dict[tuple, GraphNode] = {}
        self.graph = graph
        self.static_inputs = static_inputs
        self.static_outputs = static_outputs
        self.tensor_positions = tensor_positions
        self.warmup_structure = warmup_structure
        self.replays = 0
        self.last_used = 0
        # Arguments whose layout has no private buffer: the recording reads
        # them where the caller keeps them, so a replay checks their address
        # instead of copying.
        self.bound_positions = bound_positions
        # The subset of bound arguments that cannot be staged at all.  A
        # caller that learns which moving inputs need private buffers keeps
        # these bound regardless.
        self.layout_bound = layout_bound
        # Input addresses seen on the previous call.  ``None`` until a call
        # follows the recording, so the capture call itself teaches nothing.
        self.seen_ptrs: Optional[tuple[Any, ...]] = None
        # The recorded body, kept so a caller can re-record with a different
        # set of bound inputs without running the body through the caller.
        self.fn = fn
        # The replay-time questions below do not change once a node has been
        # recorded.  Answer them here rather than rebuilding sorted positions
        # and static-input address lists on every replay.
        self.bound_checks = tuple(
            (position, _input_ptr(static_inputs[position]))
            for position in sorted(bound_positions)
        )
        self.staged_positions = tuple(
            position for position in tensor_positions
            if position not in bound_positions
        )
        self.staged_set = frozenset(self.staged_positions)
        self.staged_static = tuple(
            static_inputs[position] for position in self.staged_positions
        )
        self.stage_fn = getattr(graph, "stage_and_launch", None)
        # When every argument is a tensor the positions name the arguments in
        # order, so a replay can read the address it already collected by
        # position instead of asking the tensor again.
        self.all_tensor_inputs = len(tensor_positions) == len(static_inputs)

    def path(self) -> tuple[tuple, ...]:
        """The signatures from the root down to this node."""

        path: list[tuple] = []
        node: Optional[GraphNode] = self
        while node is not None and node.parent is not None:
            path.append(node.signature)
            node = node.parent
        path.reverse()
        return tuple(path)


class CUDAGraphTreeManager:
    """Record a graph per input path, sharing one memory pool.

    ``capture`` records ``fn`` against private copies of the sample arguments;
    ``replay`` copies a call's tensors onto those copies and replays.  A key
    names one recording: capturing it again returns the node recorded first.
    """

    def __init__(
        self,
        native: Optional[Any] = None,
        max_entries: int = 8,
        copy_outputs: Optional[Sequence[int]] = None,
        *,
        bind_stable: bool = False,
    ) -> None:
        self._native_module = native
        self.max_entries = max_entries
        # A caller that keeps some inputs at the same address across calls
        # (module state, values handed on from another recording) would pay a
        # copy of them on every replay for nothing: the recording can read
        # their storage live while only the inputs that move get buffers.
        # Learning which is which costs one extra recording per path.
        self._bind_stable = bool(bind_stable)
        # Which results a caller keeps: ``None`` copies every one (the safe
        # default for a caller that hands them all out), a sequence names the
        # positions that must survive the next replay, and an empty sequence
        # leaves the caller to take its own copies of what it keeps.
        self._copy_outputs: Optional[frozenset[int]] = (
            None if copy_outputs is None else frozenset(int(i) for i in copy_outputs)
        )
        self._nodes: dict[str, GraphNode] = {}
        self._root = GraphNode("", (), None, None, [], [], (), ())
        self._last: Optional[GraphNode] = None
        self._pool_handle: Optional[int] = None
        self._tick = 0
        self._step_epoch = current_step_epoch()
        self._step_count = 0
        self.capturing: Optional[str] = None
        with _step_lock:
            _tree_managers.add(self)

    def _on_step_begin(self, epoch: int) -> None:
        """Reset per-step path state for step generation ``epoch``."""

        if self._step_epoch == epoch:
            return
        self._step_epoch = epoch
        self._step_count += 1
        # A new iteration begins at the tree root rather than chaining beneath
        # the previous step's leaf recording.
        self._last = None

    def mark_step_begin(self) -> None:
        """Advance this manager to the current step boundary."""

        self._on_step_begin(current_step_epoch())

    def _sync_step_epoch(self) -> None:
        epoch = current_step_epoch()
        if self._step_epoch != epoch:
            self._on_step_begin(epoch)

    # -- native plumbing ------------------------------------------------------

    @property
    def native(self) -> Any:
        if self._native_module is None:
            from .cudagraphs import _default_native

            self._native_module = _default_native()
        return self._native_module

    def _new_graph(self) -> Any:
        return self.native.CUDAGraph()

    def _new_capture_stream(self) -> Any:
        """A dedicated stream to warm up and capture a node on, or ``None``.

        The warmup and the capture share it so that a library workspace first
        allocated during warmup (a cuBLASLt GEMM scratch) is already present
        when the capture runs, rather than being cudaMalloc'd inside the
        capture window.  A stand-in native (tests) with no stream facility
        yields ``None``.
        """

        try:
            import tensorplay

            return tensorplay.cuda.Stream()
        except Exception:  # noqa: BLE001 - no CUDA runtime: default side stream
            return None

    def _pool(self) -> int:
        """The one pool every recording of this manager captures into."""

        if self._pool_handle is None:
            handle = getattr(self.native, "graph_pool_handle", None)
            self._pool_handle = int(handle()) if handle is not None else 0
        return self._pool_handle

    def _next_tick(self) -> int:
        self._tick += 1
        return self._tick

    # -- API ------------------------------------------------------------------

    def has(self, key: str) -> bool:
        return key in self._nodes

    def capture(
        self,
        key: str,
        fn: Any,
        *sample_args: Any,
        bound_positions: Sequence[int] = (),
        replace: bool = False,
    ) -> GraphNode:
        if self.capturing is not None:
            raise CudaGraphError(
                f"nested capture attempted ({self.capturing!r} already active)"
            )
        self._sync_step_epoch()
        signature = _shape_signature(sample_args)
        existing = self._nodes.get(key)
        if existing is not None:
            if existing.signature != signature:
                raise CudaGraphError(
                    f"node {key!r} was recorded for {existing.signature}, "
                    f"refusing to re-record it for {signature}"
                )
            if not replace:
                # Re-entering a recorded node is a use: it becomes the path any
                # node recorded next hangs below.
                existing.last_used = self._next_tick()
                self._last = existing
                return existing
        else:
            while len(self._nodes) >= self.max_entries and self._nodes:
                self._evict_one()

        # Recording against the call's own tensors would bake their addresses
        # in; private buffers stay with the node and are written before each
        # replay, so the graph sees a stable address and fresh values.  An
        # input the caller knows stays in place -- or whose layout cannot be
        # reproduced (an expanded view) -- is read where the caller keeps it
        # instead and checked by address on replay.
        requested_bound = frozenset(int(index) for index in bound_positions)
        static_inputs: list[Any] = []
        bound: set[int] = set()
        layout_bound: set[int] = set()
        for index, arg in enumerate(sample_args):
            if not _looks_tensor(arg):
                static_inputs.append(arg)
                continue
            if index in requested_bound:
                bound.add(index)
                static_inputs.append(arg)
                continue
            buffer = _stage_input(arg)
            if buffer is None:
                bound.add(index)
                layout_bound.add(index)
                static_inputs.append(arg)
            else:
                static_inputs.append(buffer)
        if existing is not None:
            # Layouts that could not be staged stay that way across
            # re-recording; only learned bindings are reconsidered.
            layout_bound |= set(existing.layout_bound)
        tensor_positions = tuple(
            index for index, arg in enumerate(sample_args) if _looks_tensor(arg)
        )
        graph = self._new_graph()
        structure: tuple = ("unsupported",)
        try:
            # Warmup runs lazy initialisations outside the capture (cuBLAS
            # workspaces and the like), on the very stream the capture uses:
            # a workspace first allocated inside a live capture is an illegal
            # cudaMalloc that aborts it.
            capture_stream = self._new_capture_stream()
            if capture_stream is None:
                warmup_output = fn(*static_inputs)
                structure = _output_structure(warmup_output)
                self.capturing = key
                graph.capture_begin(self._pool())
                restore_stream = _pin_launch_stream_to_capture()
                try:
                    try:
                        outputs = fn(*static_inputs)
                    except BaseException:
                        # A raising body must still close the capture window;
                        # capture_end also clears the sticky driver error.
                        try:
                            graph.capture_end()
                        except Exception:
                            pass
                        raise
                finally:
                    if restore_stream is not None:
                        restore_stream()
                graph.capture_end()
            else:
                import tensorplay

                with tensorplay.cuda.stream(capture_stream):
                    warmup_output = fn(*static_inputs)
                    structure = _output_structure(warmup_output)
                    self.capturing = key
                    graph.capture_begin(self._pool(), "global", capture_stream._stream)
                    restore_stream = _pin_launch_stream_to_capture()
                    try:
                        try:
                            outputs = fn(*static_inputs)
                        except BaseException:
                            # A raising body must still close the capture window;
                            # capture_end also clears the sticky driver error.
                            try:
                                graph.capture_end()
                            except Exception:
                                pass
                            raise
                    finally:
                        if restore_stream is not None:
                            restore_stream()
                    graph.capture_end()
        finally:
            self.capturing = None

        static_outputs = list(outputs) if isinstance(outputs, (list, tuple)) else [outputs]
        if existing is not None:
            parent = existing.parent if existing.parent is not None else self._root
            children = existing.children
        else:
            parent = self._last if self._last is not None else self._root
            children = {}
        node = GraphNode(
            key,
            signature,
            parent,
            graph,
            static_inputs,
            static_outputs,
            tensor_positions,
            structure,
            frozenset(bound),
            layout_bound=frozenset(layout_bound),
            fn=fn,
        )
        node.children = children
        for child in children.values():
            child.parent = node
        node.last_used = self._next_tick()
        parent.children[signature] = node
        self._nodes[key] = node
        self._last = node
        if existing is not None:
            reset = getattr(existing.graph, "reset", None)
            if reset is not None:
                reset()
        return node

    def _learn_input_binding(
        self,
        node: GraphNode,
        args: Sequence[Any],
        ptrs: Optional[tuple] = None,
    ) -> tuple[GraphNode, tuple]:
        """Bind inputs that stay put and stage the ones that move.

        A recording made with every input staged copies the whole argument
        list on every replay, which for a training region is most of the
        model state and its saved values.  Once one call follows the
        recording, the addresses that did not move are known to be readable
        where the caller keeps them; one new recording reads those live and
        keeps private buffers only for the moving positions.  An input bound
        this way that later moves is staged again by another recording, so
        the binding only ever reflects what the calls have shown.

        The caller hands over the addresses it already collected for replay's
        own check, so no second scan of the arguments is needed here.
        """

        if ptrs is None:
            ptrs = tuple(
                _input_ptr(args[position]) for position in node.tensor_positions
            )
        if not self._bind_stable or node.fn is None:
            return node, ptrs
        tensor_positions = node.tensor_positions
        seen = node.seen_ptrs
        node.seen_ptrs = ptrs
        if seen is None:
            return node, ptrs
        if ptrs == seen:
            # Nothing has moved since the previous call.  A recording that
            # already reads every argument where the caller keeps it has
            # nothing left to learn; otherwise the usual path below binds the
            # rest of them.
            if not node.staged_positions:
                return node, ptrs
            changed: set[int] = set()
        else:
            changed = {
                position
                for position, previous, current in zip(
                    tensor_positions, seen, ptrs
                )
                if previous != current
            }
            # The common training step moves exactly the arguments that are
            # already staged (a new gradient), so the binding stays as it is.
            if changed == node.staged_set:
                return node, ptrs
        # A layout that cannot be staged stays bound; a moved one of those
        # keeps the existing drift answer rather than re-recording forever.
        if node.layout_bound & changed:
            return node, ptrs
        stable = set(tensor_positions) - changed
        desired_bound = frozenset(node.layout_bound | stable)
        if desired_bound == node.bound_positions:
            return node, ptrs
        promoting = any(
            position in node.bound_positions
            and position not in node.layout_bound
            and position not in desired_bound
            for position in tensor_positions
        )
        if not promoting:
            stable_bytes = sum(_input_nbytes(args[position]) for position in stable)
            if stable_bytes < _STABLE_BIND_MIN_BYTES:
                return node, ptrs
        rebound = self.capture(
            node.key,
            node.fn,
            *args,
            bound_positions=desired_bound,
            replace=True,
        )
        rebound.seen_ptrs = ptrs
        return rebound, ptrs

    def replay(
        self, key: str, *args: Any, verify: bool = True, layout_checked: bool = False
    ) -> list[Any]:
        self._sync_step_epoch()
        node = self._nodes.get(key)
        if node is None:
            raise CudaGraphError(f"no recorded graph under key {key!r}")
        if len(args) != len(node.static_inputs):
            raise CudaGraphInputDrift(
                f"node {key!r} expects {len(node.static_inputs)} inputs, "
                f"got {len(args)}"
            )
        if verify and not layout_checked:
            signature = _shape_signature(args)
            if signature != node.signature:
                raise CudaGraphInputDrift(
                    f"node {key!r} recorded for {node.signature}, replay args "
                    f"are {signature}"
                )
        ptrs = tuple(
            _input_ptr(args[position]) for position in node.tensor_positions
        )
        node, ptrs = self._learn_input_binding(node, args, ptrs)
        if node.bound_checks:
            # A bound argument is read where the recording found it, so it
            # must still be there; every other argument is copied below.  The
            # recording's side of the comparison is fixed, and the caller's
            # addresses were collected above for the binding check already.
            all_tensors = node.all_tensor_inputs
            for position, recorded in node.bound_checks:
                actual = ptrs[position] if all_tensors else _input_ptr(args[position])
                if actual != recorded:
                    raise CudaGraphInputDrift(
                        f"node {key!r} input at position {position} lives at "
                        f"{actual!r}, but the recording reads it at "
                        f"{recorded!r}",
                        (position,),
                    )
        staged_positions = node.staged_positions
        stage = node.stage_fn
        if stage is not None:
            # One native call stages the moving inputs and launches the graph.
            if staged_positions:
                stage(
                    node.staged_static,
                    [args[position] for position in staged_positions],
                )
            else:
                node.graph.replay()
        else:
            for position in staged_positions:
                node.static_inputs[position].copy_(args[position])
            node.graph.replay()
        node.replays += 1
        node.last_used = self._next_tick()
        self._last = node
        # The recording's own outputs are overwritten by the next replay, so a
        # caller that keeps a value gets a buffer of its own.  A caller that
        # knows which of the results are read (see ``copy_outputs``) can have
        # the rest handed over as they lie: they are dead once the call ends.
        copy = self._copy_outputs
        if copy is None:
            copy = range(len(node.static_outputs))
        elif not copy:
            return list(node.static_outputs)
        return [
            value.clone() if _looks_tensor(value) and index in copy else value
            for index, value in enumerate(node.static_outputs)
        ]

    def clear(self, key: Optional[str] = None) -> None:
        if key is None:
            nodes = list(self._nodes.values())
            self._nodes.clear()
            self._last = None
            self._root.children.clear()
        else:
            node = self._nodes.pop(key, None)
            nodes = [] if node is None else [node]
            if self._last is not None and self._last.key == key:
                self._last = None
        for node in nodes:
            if node.parent is not None:
                node.parent.children.pop(node.signature, None)
            for child in node.children.values():
                child.parent = None
            node.children.clear()
            reset = getattr(node.graph, "reset", None)
            if reset is not None:
                reset()

    def tree(self) -> list[tuple[tuple, ...]]:
        """The recorded paths, each from the root to one node."""

        return [node.path() for node in self._nodes.values()]

    def _evict_one(self) -> None:
        victim = min(self._nodes.values(), key=lambda node: node.last_used)
        self.clear(victim.key)
