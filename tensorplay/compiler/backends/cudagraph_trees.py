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


_step_lock = threading.RLock()
_tree_managers: "weakref.WeakSet[CUDAGraphTreeManager]" = weakref.WeakSet()
_shared_tree_managers: "dict[int, CUDAGraphTreeManager]" = {}


def get_shared_tree_manager(
    device_index: Optional[int] = None,
) -> "CUDAGraphTreeManager":
    """Return the shared per-device tree manager so regions reuse one pool."""

    if device_index is None:
        try:
            import tensorplay

            device_index = (
                int(tensorplay.cuda.current_device())
                if tensorplay.cuda.is_available()
                else 0
            )
        except Exception:  # noqa: BLE001 - CPU-only or stand-in build
            device_index = 0
    device_index = int(device_index)
    with _step_lock:
        manager = _shared_tree_managers.get(device_index)
        if manager is None:
            manager = CUDAGraphTreeManager(
                native=None,
                max_entries=256,
                copy_outputs=(),
                bind_stable=True,
                device_index=device_index,
            )
            _shared_tree_managers[device_index] = manager
        return manager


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


def _storage_ptr(value: Any) -> Optional[int]:
    """Backing storage address of a tensor-like value, or None."""

    try:
        ptr = value.untyped_storage().data_ptr()
        if ptr:
            return int(ptr)
    except Exception:  # noqa: BLE001 - stand-in without untyped_storage
        pass
    ptr = _input_ptr(value)
    return int(ptr) if ptr else None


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
        "binding_settled",
        "bound_pos_tuple",
        "bound_ptr_tuple",
        "pool_handle",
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
        self.bound_pos_tuple = tuple(p for p, _ in self.bound_checks)
        self.bound_ptr_tuple = tuple(r for _, r in self.bound_checks)
        self.binding_settled = False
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
        self.pool_handle: Optional[int] = None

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
        device_index: Optional[int] = None,
    ) -> None:
        self._native_module = native
        self.max_entries = max_entries
        self._device_index = device_index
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
        self._capture_stream: Any = None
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
        if self._native_module is not None:
            return self._native_module
        from .cudagraphs import _default_native

        return _default_native()

    def _new_graph(self) -> Any:
        return self.native.CUDAGraph()

    def _new_capture_stream(self) -> Any:
        """A dedicated stream to warm up and capture nodes on, or ``None``.

        The caching allocator keys free blocks in a graph pool by their
        allocation stream, so all warmups and captures sharing this manager's
        pool must run on the same side stream for segments to be reused across
        forward, backward, and re-recorded graphs.  A stand-in native (tests)
        with no stream facility yields ``None``.
        """

        try:
            import tensorplay

            if self._device_index is not None:
                return tensorplay.cuda.Stream(device=self._device_index)
            return tensorplay.cuda.Stream()
        except Exception:  # noqa: BLE001 - no CUDA runtime: default side stream
            return None

    def _get_capture_stream(self) -> Any:
        """Return this manager's single persistent capture stream."""

        if self._capture_stream is None:
            self._capture_stream = self._new_capture_stream()
        return self._capture_stream

    def _pool(self) -> int:
        """Default pool handle for this manager."""

        if self._pool_handle is None:
            handle = getattr(self.native, "graph_pool_handle", None)
            self._pool_handle = int(handle()) if handle is not None else 0
        return self._pool_handle

    def _node_pool(self, prev_pool: Optional[int] = None) -> int:
        """Allocator pool handle for one recorded graph node.

        When every output is copied out on replay (``self._copy_outputs is
        None``), nodes can safely share the manager's single pool. When live
        outputs remain in pool storage across interleaved calls (e.g. saved
        forward activations with ``copy_outputs=()``), temporary intermediates
        freed during one capture could otherwise be handed out as another live
        node's static outputs and overwritten on replay; giving each distinct
        node its own pool handle (reused on in-place replacement) keeps live
        outputs isolated.
        """

        if self._copy_outputs is None:
            return self._pool()
        if prev_pool is not None:
            return prev_pool
        handle = getattr(self.native, "graph_pool_handle", None)
        return int(handle()) if handle is not None else 0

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
        is_replace = False
        parent = self._last if self._last is not None else self._root
        children: dict[Any, GraphNode] = {}
        prev_layout_bound: frozenset[int] = frozenset()
        prev_structure: tuple = ("unsupported",)
        prev_pool: Optional[int] = None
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
            # Release the prior recording BEFORE allocating new staged inputs
            # or starting re-capture so its graph-pool blocks and staged input
            # buffers return to the allocator immediately rather than pinning
            # both graphs simultaneously.
            is_replace = True
            parent = existing.parent if existing.parent is not None else self._root
            children = dict(existing.children)
            prev_layout_bound = existing.layout_bound
            prev_structure = existing.warmup_structure
            prev_pool = existing.pool_handle
            self._nodes.pop(key, None)
            if self._last is existing:
                self._last = None
            if existing.parent is not None:
                existing.parent.children.pop(existing.key, None)
            existing.children.clear()
            existing.static_inputs = []
            existing.static_outputs = []
            existing.staged_static = ()
            existing.fn = None
            reset = getattr(existing.graph, "reset", None)
            if reset is not None:
                reset()
            existing.graph = None
            existing = None
        else:
            while len(self._nodes) >= self.max_entries and self._nodes:
                self._evict_one()

        # Recording against the call's own tensors would bake their addresses
        # in; private buffers stay with the node and are written before each
        # replay, so the graph sees a stable address and fresh values.  An
        # input the caller knows stays in place -- or whose layout cannot be
        # reproduced (an expanded view) -- is read where the caller keeps it
        # instead and checked by address on replay.
        requested_bound = set(int(index) for index in bound_positions)
        if self._bind_stable and not is_replace:
            # Pre-bind parameters and tensors already living in this tree's
            # recorded outputs (e.g. forward saved activations consumed by
            # backward) so the initial capture avoids cloning gigabytes of
            # static inputs and avoids re-capturing on subsequent steps.
            known_output_storages: set[int] = set()
            for prev_node in self._nodes.values():
                for out_val in prev_node.static_outputs:
                    sptr = _storage_ptr(out_val)
                    if sptr is not None:
                        known_output_storages.add(sptr)
            param_type: Any = None
            try:
                from ...nn import Parameter as param_type
            except Exception:  # noqa: BLE001
                param_type = None
            for index, arg in enumerate(sample_args):
                if index in requested_bound or not _looks_tensor(arg):
                    continue
                if param_type is not None and isinstance(arg, param_type):
                    requested_bound.add(index)
                elif known_output_storages:
                    sptr = _storage_ptr(arg)
                    if sptr is not None and sptr in known_output_storages:
                        requested_bound.add(index)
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
        if is_replace:
            # Layouts that could not be staged stay that way across
            # re-recording; only learned bindings are reconsidered.
            layout_bound |= set(prev_layout_bound)
        tensor_positions = tuple(
            index for index, arg in enumerate(sample_args) if _looks_tensor(arg)
        )
        node_pool = self._node_pool(prev_pool)
        graph = self._new_graph()
        structure: tuple = prev_structure if is_replace else ("unsupported",)
        try:
            # Warmup runs lazy initialisations outside the capture (cuBLAS
            # workspaces and the like), on the very stream the capture uses:
            # a workspace first allocated inside a live capture is an illegal
            # cudaMalloc that aborts it.  Re-captures (replace=True) reuse the
            # same callable, signature, and stream, so warmup is already done.
            capture_stream = self._get_capture_stream()
            if capture_stream is None:
                if not is_replace:
                    warmup_output = fn(*static_inputs)
                    structure = _output_structure(warmup_output)
                    del warmup_output
                self.capturing = key
                graph.capture_begin(node_pool)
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
                if is_replace:
                    structure = _output_structure(outputs)
            else:
                import tensorplay

                has_real_cuda = any(
                    isinstance(arg, tensorplay.Tensor) and arg.device.is_cuda()
                    for arg in static_inputs
                )
                if has_real_cuda:
                    capture_stream.wait_stream(tensorplay.cuda.current_stream())
                with tensorplay.cuda.stream(capture_stream):
                    restore_stream = _pin_launch_stream_to_capture()
                    try:
                        if not is_replace:
                            warmup_output = fn(*static_inputs)
                            structure = _output_structure(warmup_output)
                            del warmup_output
                        if has_real_cuda:
                            # Flush unused normal-allocator blocks from warmup or
                            # torn-down staged inputs before allocating into the
                            # graph-private pool so segments are not stranded.
                            capture_stream.synchronize()
                            tensorplay.cuda.empty_cache()
                        self.capturing = key
                        graph.capture_begin(node_pool, "global", capture_stream._stream)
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
                        graph.capture_end()
                    finally:
                        if restore_stream is not None:
                            restore_stream()
                if is_replace:
                    structure = _output_structure(outputs)
        finally:
            self.capturing = None

        static_outputs = list(outputs) if isinstance(outputs, (list, tuple)) else [outputs]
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
        node.pool_handle = node_pool
        node.children = children
        for child in children.values():
            child.parent = node
        node.last_used = self._next_tick()
        parent.children[key] = node
        self._nodes[key] = node
        self._last = node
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
                node.binding_settled = True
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
                node.binding_settled = True
                return node, ptrs
        # A layout that cannot be staged stays bound; a moved one of those
        # keeps the existing drift answer rather than re-recording forever.
        if node.layout_bound & changed:
            return node, ptrs
        # Inputs whose backing storage belongs to another live recorded node's
        # static outputs (e.g. saved activations from a forward node that was
        # just re-recorded) stay bound rather than being cloned into staged
        # buffers; re-recording rebinds them to the producer's new addresses.
        pool_outputs: set[int] = set()
        if changed:
            other_output_storages: set[int] = set()
            for other_key, other_node in self._nodes.items():
                if other_key == node.key:
                    continue
                for out_val in other_node.static_outputs:
                    sptr = _storage_ptr(out_val)
                    if sptr is not None:
                        other_output_storages.add(sptr)
            if other_output_storages:
                for pos in changed:
                    sptr = _storage_ptr(args[pos])
                    if sptr is not None and sptr in other_output_storages:
                        pool_outputs.add(pos)
        stable = (set(tensor_positions) - changed) | pool_outputs
        desired_bound = frozenset(node.layout_bound | stable)
        if desired_bound == node.bound_positions and not pool_outputs:
            return node, ptrs
        promoting = bool(pool_outputs) or any(
            position in node.bound_positions
            and position not in node.layout_bound
            and position not in desired_bound
            for position in tensor_positions
        )
        if not promoting:
            newly_bound = desired_bound - node.bound_positions
            stable_bytes = sum(
                _input_nbytes(args[position]) for position in newly_bound
            )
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
        if node.binding_settled or not self._bind_stable or node.fn is None:
            if node.bound_checks:
                for position, recorded in node.bound_checks:
                    actual = _input_ptr(args[position])
                    if actual != recorded:
                        # A previously bound tensor moved: un-settle and fall
                        # back to learning / drift handling.
                        node.binding_settled = False
                        ptrs = tuple(
                            _input_ptr(args[pos]) for pos in node.tensor_positions
                        )
                        node, ptrs = self._learn_input_binding(node, args, ptrs)
                        all_tensors = node.all_tensor_inputs
                        for bpos, brec in node.bound_checks:
                            bact = ptrs[bpos] if all_tensors else _input_ptr(args[bpos])
                            if bact != brec:
                                raise CudaGraphInputDrift(
                                    f"node {key!r} input at position {bpos} lives at "
                                    f"{bact!r}, but the recording reads it at "
                                    f"{brec!r}",
                                    (bpos,),
                                )
                        break
        else:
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
                node.parent.children.pop(node.key, None)
            for child in node.children.values():
                child.parent = None
            node.children.clear()
            node.static_inputs = []
            node.static_outputs = []
            node.staged_static = ()
            node.fn = None
            reset = getattr(node.graph, "reset", None)
            if reset is not None:
                reset()
            node.graph = None

    def tree(self) -> list[tuple[tuple, ...]]:
        """The recorded paths, each from the root to one node."""

        return [node.path() for node in self._nodes.values()]

    def _evict_one(self) -> None:
        victim = min(self._nodes.values(), key=lambda node: node.last_used)
        self.clear(victim.key)
