"""Heterogeneous cross-accelerator collective bridge (``"hetero"`` backend).

Provides a device-agnostic collective communication layer so ranks running on
different accelerator families (for example, CUDA + CPU, CUDA + Ascend NPU,
CUDA + MUSA, MetaX + Hygon DCU) can join one process group and run standard
``tensorplay.distributed`` collectives without device-type mismatch failures.

Architecture:
    - **Pluggable transport plane** (:class:`HeteroTransport` +
      :func:`register_hetero_transport`): external zero-copy RDMA / IPC / UCX /
      C2C plugins can register higher-priority transports without modifying
      core ``tensorplay.distributed``.
    - **Built-in universal transport** (:class:`GlooHostStagedTransport`):
      stages non-CPU device tensors through contiguous host buffers (using
      Layer 0 :func:`tensorplay.ops.mega.pinned_host_alloc` when available),
      executes the cross-rank collective over ``ProcessGroupGloo``, and copies
      results back to each rank's original device upon completion.
    - **Cluster device topology discovery & telemetry**
      (:func:`get_hetero_stats`): each rank advertises its active device family
      through the rendezvous store so callers can inspect whether a group spans
      heterogeneous hardware and track staged bytes.
"""

from __future__ import annotations

import os
import threading
from dataclasses import dataclass
from typing import Any, Callable, List, Optional, Protocol, Sequence

import tensorplay as tp
from tensorplay._C import _distributed as _C

from . import distributed_core as _dc
from ._store import PrefixStore

__all__ = [
    "GlooHostStagedTransport",
    "TBHeteroTransport",
    "HeteroTransport",
    "HeteroTransportStats",
    "HeterogeneousProcessGroup",
    "create_hetero_process_group",
    "get_hetero_stats",
    "list_hetero_transports",
    "register_hetero_backend",
    "register_hetero_transport",
    "unregister_hetero_transport",
]


class HeteroTransport(Protocol):
    """Protocol for pluggable heterogeneous collective transports."""

    name: str

    def allreduce(self, tensors: List[tp.Tensor], op: int, timeout_ms: int): ...
    def allreduce_coalesced(
        self, tensors: List[tp.Tensor], op: int, timeout_ms: int
    ): ...
    def broadcast(
        self,
        tensors: List[tp.Tensor],
        root: int,
        root_tensor: int,
        timeout_ms: int,
    ): ...
    def reduce(
        self,
        tensors: List[tp.Tensor],
        root: int,
        op: int,
        root_tensor: int,
        timeout_ms: int,
    ): ...
    def allgather(
        self,
        output_tensors: List[List[tp.Tensor]],
        input_tensors: List[tp.Tensor],
        timeout_ms: int,
    ): ...
    def allgather_coalesced(
        self,
        output_lists: List[List[tp.Tensor]],
        input_tensors: List[tp.Tensor],
        timeout_ms: int,
    ): ...
    def all_gather_single(
        self, output: tp.Tensor, input_tensor: tp.Tensor, timeout_ms: int
    ): ...
    def all_gather_single_coalesced(
        self,
        outputs: List[tp.Tensor],
        inputs: List[tp.Tensor],
        timeout_ms: int,
    ): ...
    def reduce_scatter(
        self,
        outputs: List[tp.Tensor],
        input_lists: List[List[tp.Tensor]],
        op: int,
        timeout_ms: int,
    ): ...
    def reduce_scatter_single(
        self,
        output: tp.Tensor,
        input_tensor: tp.Tensor,
        op: int,
        timeout_ms: int,
    ): ...
    def reduce_scatter_single_coalesced(
        self,
        outputs: List[tp.Tensor],
        inputs: List[tp.Tensor],
        op: int,
        timeout_ms: int,
    ): ...
    def gather(
        self,
        outputs: List[List[tp.Tensor]],
        inputs: List[tp.Tensor],
        dst: int,
        timeout_ms: int,
    ): ...
    def scatter(
        self,
        outputs: List[tp.Tensor],
        inputs: List[List[tp.Tensor]],
        src: int,
        timeout_ms: int,
    ): ...
    def alltoall(
        self,
        outputs: List[tp.Tensor],
        inputs: List[tp.Tensor],
        timeout_ms: int,
    ): ...
    def all_to_all_single(
        self,
        output: tp.Tensor,
        input_tensor: tp.Tensor,
        output_split_sizes: List[int],
        input_split_sizes: List[int],
        timeout_ms: int,
    ): ...
    def send(self, tensors: List[tp.Tensor], dst: int, tag: int): ...
    def recv(self, tensors: List[tp.Tensor], src: int, tag: int): ...
    def recv_anysource(self, tensors: List[tp.Tensor], tag: int): ...
    def barrier(self, timeout_ms: int): ...
    def monitored_barrier(self, timeout_ms: int, wait_all_ranks: bool): ...
    def destroy(self) -> None: ...


@dataclass
class HeteroTransportStats:
    """Runtime telemetry for a :class:`HeterogeneousProcessGroup`."""

    transport: str
    rank: int
    world_size: int
    local_device: str
    rank_devices: dict[int, str]
    collectives: int = 0
    bytes_staged_d2h: int = 0
    bytes_staged_h2d: int = 0
    pinned_staging_hits: int = 0
    wire_transport: str = ""

    @property
    def is_heterogeneous_cluster(self) -> bool:
        return len(set(self.rank_devices.values())) > 1

    def as_dict(self) -> dict[str, Any]:
        return {
            "transport": self.transport,
            "wire_transport": self.wire_transport,
            "rank": self.rank,
            "world_size": self.world_size,
            "local_device": self.local_device,
            "rank_devices": dict(self.rank_devices),
            "is_heterogeneous_cluster": self.is_heterogeneous_cluster,
            "collectives": self.collectives,
            "bytes_staged_d2h": self.bytes_staged_d2h,
            "bytes_staged_h2d": self.bytes_staged_h2d,
            "pinned_staging_hits": self.pinned_staging_hits,
        }


_TransportFactory = Callable[[_dc.ProcessGroup, Any, int, int], Any]
_TRANSPORT_LOCK = threading.Lock()
_TRANSPORTS: dict[str, tuple[int, _TransportFactory]] = {}


def register_hetero_transport(
    name: str,
    factory: _TransportFactory,
    *,
    priority: int = 10,
) -> None:
    """Register a pluggable transport factory for the ``"hetero"`` backend.

    Higher ``priority`` transports are tried before lower ones (the built-in
    Gloo host-staged transport runs at priority ``0``).  The environment
    variable ``TP_HETERO_TRANSPORT=<name>`` forces a specific transport.
    """
    normalized = str(name).strip().lower()
    if not normalized:
        raise ValueError("transport name must be non-empty")
    if not callable(factory):
        raise TypeError("transport factory must be callable")
    with _TRANSPORT_LOCK:
        _TRANSPORTS[normalized] = (int(priority), factory)


def unregister_hetero_transport(name: str) -> None:
    """Remove a previously registered heterogeneous transport by name."""
    normalized = str(name).strip().lower()
    with _TRANSPORT_LOCK:
        _TRANSPORTS.pop(normalized, None)


def list_hetero_transports() -> list[str]:
    """List available heterogeneous transports ordered by descending priority."""
    with _TRANSPORT_LOCK:
        items = sorted(
            _TRANSPORTS.items(), key=lambda kv: (-kv[1][0], kv[0])
        )
    return [name for name, _ in items]


def _tensor_nbytes(tensor: tp.Tensor) -> int:
    try:
        return int(tensor.numel()) * int(tensor.element_size())
    except Exception:
        return 0


def _alloc_host_stage(
    shape: Sequence[int],
    dtype: tp.dtype,
    *,
    use_pinned: bool,
) -> tuple[tp.Tensor, bool]:
    """Allocate a contiguous host staging buffer, preferring pinned memory."""
    if use_pinned:
        try:
            from tensorplay.ops import mega as _mega

            if _mega.is_pinned_host_supported():
                buf = _mega.pinned_host_alloc(tuple(shape), dtype)
                return buf, True
        except Exception:
            pass
    return tp.empty(tuple(shape), dtype=dtype, device="cpu"), False


def _stage_to_host(
    tensor: tp.Tensor,
    stats: HeteroTransportStats,
    *,
    copy_data: bool,
    use_pinned: bool,
    direct_device_types: frozenset[str] = frozenset({"cpu"}),
) -> tuple[tp.Tensor, Optional[Callable[[], None]]]:
    """Return a transport-ready contiguous tensor and optional writeback."""
    if tensor.device.type in direct_device_types:
        if tensor.is_contiguous():
            return tensor, None
        contig = tensor.contiguous()

        def _copy_back_direct() -> None:
            tensor.copy_(contig)

        return contig, _copy_back_direct

    host_buf, pinned = _alloc_host_stage(
        tensor.shape, tensor.dtype, use_pinned=use_pinned
    )
    if pinned:
        stats.pinned_staging_hits += 1
    nbytes = _tensor_nbytes(tensor)
    if copy_data and nbytes > 0:
        host_buf.copy_(tensor.contiguous() if not tensor.is_contiguous() else tensor)
        stats.bytes_staged_d2h += nbytes

    def _copy_back_device() -> None:
        if nbytes > 0:
            tensor.copy_(host_buf)
            stats.bytes_staged_h2d += nbytes

    return host_buf, _copy_back_device


class _StagedWork:
    """Wrap an underlying transport work object and run host->device writebacks."""

    def __init__(
        self,
        inner_work: Any,
        writebacks: Sequence[Optional[Callable[[], None]]],
        keepalive: Sequence[Any] = (),
    ) -> None:
        self._inner = inner_work
        self._writebacks = [cb for cb in writebacks if cb is not None]
        self._keepalive = list(keepalive)
        self._applied = False

    def _apply_writebacks(self) -> None:
        if self._applied:
            return
        self._applied = True
        for cb in self._writebacks:
            cb()

    def is_completed(self) -> bool:
        done = bool(self._inner.is_completed())
        if done:
            self._apply_writebacks()
        return done

    def wait(self, timeout_ms: int = -1) -> bool:
        completed = bool(self._inner.wait(timeout_ms))
        if completed:
            self._apply_writebacks()
        return completed

    def source_rank(self) -> int:
        fn = getattr(self._inner, "source_rank", None)
        return int(fn()) if callable(fn) else -1

    def abort(self) -> None:
        fn = getattr(self._inner, "abort", None)
        if callable(fn):
            fn()


class GlooHostStagedTransport:
    """Built-in heterogeneous transport backed by C++ ``ProcessGroupGloo``."""

    name = "gloo_host_staged"
    direct_device_types = frozenset({"cpu"})

    def __init__(
        self,
        pg: _dc.ProcessGroup,
        store: Any,
        rank: int,
        world_size: int,
    ) -> None:
        if not _dc.is_gloo_available():
            raise RuntimeError(
                "GlooHostStagedTransport requires ProcessGroupGloo to be built"
            )
        opts = _C.GlooOptions()
        opts.timeout_ms = int(pg._timeout_s * 1000)
        opts.add_device(_dc._default_gloo_device())
        prefixed = PrefixStore(f"tp_hetero_gloo/{pg.group_name}", store)
        self._gloo = _C.ProcessGroupGloo(
            store=prefixed,
            rank=rank,
            size=world_size,
            options=opts,
        )

    def __getattr__(self, item: str) -> Any:
        return getattr(self._gloo, item)

    def destroy(self) -> None:
        self._gloo = None


class TBHeteroTransport:
    """Cross-OS heterogeneous transport backed by C++ ``ProcessGroupTB``.

    Connects Linux/macOS and x86_64/arm64 hosts over POSIX TCP (and Thunderbolt
    5 RDMA between Apple Silicon peers). Apple Silicon ``mps`` tensors run
    directly in unified memory without a CPU staging copy, while discrete
    accelerators (e.g. CUDA) stage through pinned host buffers.
    """

    name = "tb"
    direct_device_types = frozenset({"cpu", "mps"})

    def __init__(
        self,
        pg: _dc.ProcessGroup,
        store: Any,
        rank: int,
        world_size: int,
    ) -> None:
        if not _dc.is_tb_available():
            raise RuntimeError(
                "TBHeteroTransport requires ProcessGroupTB to be built"
            )
        opts = _C.TBOptions()
        opts.timeout_ms = max(1, int(pg._timeout_s * 1000))
        opts.group_name = f"tp_hetero_tb/{pg.group_name}"
        transport_env = os.environ.get("TP_TB_TRANSPORT", "").strip().lower()
        if transport_env in ("auto", "rdma", "tcp"):
            opts.transport = transport_env
        addr_env = os.environ.get("TP_TB_ADDR", "").strip()
        if addr_env:
            opts.interface_addr = addr_env
        prefixed = PrefixStore(f"tp_hetero_tb/{pg.group_name}", store)
        self._tb = _C.ProcessGroupTB(
            store=prefixed,
            rank=rank,
            size=world_size,
            options=opts,
        )

    def __getattr__(self, item: str) -> Any:
        return getattr(self._tb, item)

    def destroy(self) -> None:
        tb = self._tb
        self._tb = None
        if tb is not None:
            destroy = getattr(tb, "destroy", None)
            if callable(destroy):
                destroy()


def _detect_local_device_tag() -> str:
    env_override = os.environ.get("TP_HETERO_LOCAL_DEVICE", "").strip()
    if env_override:
        return env_override.lower()
    try:
        return str(_dc._active_device_type()).lower()
    except Exception:
        return "cpu"


def _exchange_rank_devices(
    store: Any,
    group_name: str,
    rank: int,
    world_size: int,
    local_device: str,
    timeout_s: float,
) -> dict[int, str]:
    """Advertise each rank's device family via the rendezvous store."""
    prefix = f"tp_hetero_meta/{group_name}/dev/"
    try:
        store.set(f"{prefix}{rank}", local_device)
        devices: dict[int, str] = {}
        for r in range(world_size):
            raw = store.get(f"{prefix}{r}", timeout=timeout_s)
            devices[r] = raw.decode("utf-8") if isinstance(raw, bytes) else str(raw)
        return devices
    except Exception:
        return {rank: local_device}


def _negotiate_common_transports(
    store: Any,
    group_name: str,
    rank: int,
    world_size: int,
    local_names: Sequence[str],
    timeout_s: float,
) -> list[str]:
    """Intersect locally registered transports across all ranks via the store.

    Guarantees that cross-OS clusters (e.g. Linux with ``[gloo_host_staged, tb]``
    and macOS with ``[tb]``) deterministically agree on the highest-priority
    transport available on every rank.
    """
    prefix = f"tp_hetero_meta/{group_name}/transports/"
    try:
        store.set(f"{prefix}{rank}", ",".join(local_names))
        common = set(local_names)
        for r in range(world_size):
            raw = store.get(f"{prefix}{r}", timeout=timeout_s)
            decoded = raw.decode("utf-8") if isinstance(raw, bytes) else str(raw)
            peer_set = {
                tok.strip().lower() for tok in decoded.split(",") if tok.strip()
            }
            common &= peer_set
        return [name for name in local_names if name in common]
    except Exception:
        return list(local_names)


def _select_transport(
    pg: _dc.ProcessGroup,
    store: Any,
    rank: int,
    world_size: int,
) -> Any:
    requested = os.environ.get("TP_HETERO_TRANSPORT", "").strip().lower()
    with _TRANSPORT_LOCK:
        if requested:
            entry = _TRANSPORTS.get(requested)
            if entry is None:
                raise RuntimeError(
                    f"Requested TP_HETERO_TRANSPORT='{requested}' is not registered "
                    f"(available: {sorted(_TRANSPORTS)})"
                )
            candidates = [(requested, entry[1])]
        else:
            ordered = sorted(
                _TRANSPORTS.items(), key=lambda kv: (-kv[1][0], kv[0])
            )
            local_names = [name for name, _ in ordered]
            common_names = _negotiate_common_transports(
                store,
                pg.group_name,
                rank,
                world_size,
                local_names,
                timeout_s=pg._timeout_s,
            )
            if not common_names:
                raise RuntimeError(
                    "No common heterogeneous transport across ranks "
                    f"(local={local_names})"
                )
            common_set = set(common_names)
            candidates = [
                (name, fn)
                for name, (_, fn) in ordered
                if name in common_set
            ]

    errors: list[str] = []
    for name, factory in candidates:
        try:
            return factory(pg, store, rank, world_size)
        except Exception as exc:
            errors.append(f"{name}: {exc}")
    raise RuntimeError(
        "No heterogeneous collective transport could be initialized: "
        + "; ".join(errors)
    )


class HeterogeneousProcessGroup:
    """Cross-accelerator collective provider compatible with ``distributed_core``."""

    def __init__(self, pg: _dc.ProcessGroup) -> None:
        store = _dc._current_store()
        rank = pg.group_rank(_dc._global_rank())
        world_size = pg.size()
        local_device = _detect_local_device_tag()
        rank_devices = _exchange_rank_devices(
            store,
            pg.group_name,
            rank,
            world_size,
            local_device,
            timeout_s=pg._timeout_s,
        )
        self._transport = _select_transport(pg, store, rank, world_size)
        self._direct_devices = frozenset(
            getattr(self._transport, "direct_device_types", ("cpu",))
        )
        self._use_pinned = os.environ.get("TP_HETERO_PINNED", "1") != "0"
        self._rank = rank
        self._world_size = world_size
        active_fn = getattr(self._transport, "active_transport", None)
        wire_transport = (
            str(active_fn())
            if callable(active_fn)
            else str(getattr(self._transport, "name", "custom"))
        )
        self.stats = HeteroTransportStats(
            transport=str(getattr(self._transport, "name", "custom")),
            wire_transport=wire_transport,
            rank=rank,
            world_size=world_size,
            local_device=local_device,
            rank_devices=rank_devices,
        )

    def _stage_inout(
        self, tensors: Sequence[tp.Tensor]
    ) -> tuple[list[tp.Tensor], list[Optional[Callable[[], None]]]]:
        staged: list[tp.Tensor] = []
        writebacks: list[Optional[Callable[[], None]]] = []
        for t in tensors:
            buf, wb = _stage_to_host(
                t,
                self.stats,
                copy_data=True,
                use_pinned=self._use_pinned,
                direct_device_types=self._direct_devices,
            )
            staged.append(buf)
            writebacks.append(wb)
        return staged, writebacks

    def _stage_in(self, tensors: Sequence[tp.Tensor]) -> list[tp.Tensor]:
        staged: list[tp.Tensor] = []
        for t in tensors:
            buf, _ = _stage_to_host(
                t,
                self.stats,
                copy_data=True,
                use_pinned=self._use_pinned,
                direct_device_types=self._direct_devices,
            )
            staged.append(buf)
        return staged

    def _stage_out(
        self, tensors: Sequence[tp.Tensor]
    ) -> tuple[list[tp.Tensor], list[Optional[Callable[[], None]]]]:
        staged: list[tp.Tensor] = []
        writebacks: list[Optional[Callable[[], None]]] = []
        for t in tensors:
            buf, wb = _stage_to_host(
                t,
                self.stats,
                copy_data=False,
                use_pinned=self._use_pinned,
                direct_device_types=self._direct_devices,
            )
            staged.append(buf)
            writebacks.append(wb)
        return staged, writebacks

    def allreduce(self, tensors: List[tp.Tensor], op: int, timeout_ms: int = 0):
        self.stats.collectives += 1
        staged, writebacks = self._stage_inout(tensors)
        work = self._transport.allreduce(staged, op, timeout_ms)
        return _StagedWork(work, writebacks, keepalive=staged)

    def allreduce_coalesced(
        self, tensors: List[tp.Tensor], op: int, timeout_ms: int = 0
    ):
        self.stats.collectives += 1
        staged, writebacks = self._stage_inout(tensors)
        work = self._transport.allreduce_coalesced(staged, op, timeout_ms)
        return _StagedWork(work, writebacks, keepalive=staged)

    def broadcast(
        self,
        tensors: List[tp.Tensor],
        root: int,
        root_tensor: int = 0,
        timeout_ms: int = 0,
    ):
        self.stats.collectives += 1
        if self._rank == root:
            staged = self._stage_in(tensors)
            writebacks: list[Optional[Callable[[], None]]] = []
        else:
            staged, writebacks = self._stage_out(tensors)
        work = self._transport.broadcast(staged, root, root_tensor, timeout_ms)
        return _StagedWork(work, writebacks, keepalive=staged)

    def reduce(
        self,
        tensors: List[tp.Tensor],
        root: int,
        op: int,
        root_tensor: int = 0,
        timeout_ms: int = 0,
    ):
        self.stats.collectives += 1
        staged, writebacks = self._stage_inout(tensors)
        if self._rank != root:
            writebacks = []
        work = self._transport.reduce(staged, root, op, root_tensor, timeout_ms)
        return _StagedWork(work, writebacks, keepalive=staged)

    def allgather(
        self,
        output_tensors: List[List[tp.Tensor]],
        input_tensors: List[tp.Tensor],
        timeout_ms: int = 0,
    ):
        self.stats.collectives += 1
        staged_in = self._stage_in(input_tensors)
        staged_outs: list[list[tp.Tensor]] = []
        writebacks: list[Optional[Callable[[], None]]] = []
        for group_out in output_tensors:
            bufs, wbs = self._stage_out(group_out)
            staged_outs.append(bufs)
            writebacks.extend(wbs)
        work = self._transport.allgather(staged_outs, staged_in, timeout_ms)
        return _StagedWork(work, writebacks, keepalive=(staged_in, staged_outs))

    def allgather_coalesced(
        self,
        output_lists: List[List[tp.Tensor]],
        input_tensors: List[tp.Tensor],
        timeout_ms: int = 0,
    ):
        self.stats.collectives += 1
        staged_in = self._stage_in(input_tensors)
        staged_outs: list[list[tp.Tensor]] = []
        writebacks: list[Optional[Callable[[], None]]] = []
        for rank_outs in output_lists:
            bufs, wbs = self._stage_out(rank_outs)
            staged_outs.append(bufs)
            writebacks.extend(wbs)
        work = self._transport.allgather_coalesced(
            staged_outs, staged_in, timeout_ms
        )
        return _StagedWork(work, writebacks, keepalive=(staged_in, staged_outs))

    def all_gather_single(
        self, output: tp.Tensor, input_tensor: tp.Tensor, timeout_ms: int = 0
    ):
        self.stats.collectives += 1
        staged_in, _ = _stage_to_host(
            input_tensor,
            self.stats,
            copy_data=True,
            use_pinned=self._use_pinned,
            direct_device_types=self._direct_devices,
        )
        staged_out, wb = _stage_to_host(
            output,
            self.stats,
            copy_data=False,
            use_pinned=self._use_pinned,
            direct_device_types=self._direct_devices,
        )
        work = self._transport.all_gather_single(staged_out, staged_in, timeout_ms)
        return _StagedWork(work, [wb], keepalive=(staged_in, staged_out))

    def all_gather_single_coalesced(
        self,
        outputs: List[tp.Tensor],
        inputs: List[tp.Tensor],
        timeout_ms: int = 0,
    ):
        self.stats.collectives += 1
        staged_in = self._stage_in(inputs)
        staged_out, writebacks = self._stage_out(outputs)
        work = self._transport.all_gather_single_coalesced(
            staged_out, staged_in, timeout_ms
        )
        return _StagedWork(work, writebacks, keepalive=(staged_in, staged_out))

    def reduce_scatter(
        self,
        outputs: List[tp.Tensor],
        input_lists: List[List[tp.Tensor]],
        op: int,
        timeout_ms: int = 0,
    ):
        self.stats.collectives += 1
        staged_out, writebacks = self._stage_out(outputs)
        staged_ins = [self._stage_in(lst) for lst in input_lists]
        work = self._transport.reduce_scatter(
            staged_out, staged_ins, op, timeout_ms
        )
        return _StagedWork(work, writebacks, keepalive=(staged_out, staged_ins))

    def reduce_scatter_single(
        self,
        output: tp.Tensor,
        input_tensor: tp.Tensor,
        op: int,
        timeout_ms: int = 0,
    ):
        self.stats.collectives += 1
        staged_in, _ = _stage_to_host(
            input_tensor,
            self.stats,
            copy_data=True,
            use_pinned=self._use_pinned,
            direct_device_types=self._direct_devices,
        )
        staged_out, wb = _stage_to_host(
            output,
            self.stats,
            copy_data=False,
            use_pinned=self._use_pinned,
            direct_device_types=self._direct_devices,
        )
        work = self._transport.reduce_scatter_single(
            staged_out, staged_in, op, timeout_ms
        )
        return _StagedWork(work, [wb], keepalive=(staged_in, staged_out))

    def reduce_scatter_single_coalesced(
        self,
        outputs: List[tp.Tensor],
        inputs: List[tp.Tensor],
        op: int,
        timeout_ms: int = 0,
    ):
        self.stats.collectives += 1
        staged_in = self._stage_in(inputs)
        staged_out, writebacks = self._stage_out(outputs)
        work = self._transport.reduce_scatter_single_coalesced(
            staged_out, staged_in, op, timeout_ms
        )
        return _StagedWork(work, writebacks, keepalive=(staged_in, staged_out))

    def gather(
        self,
        outputs: List[List[tp.Tensor]],
        inputs: List[tp.Tensor],
        dst: int,
        timeout_ms: int = 0,
    ):
        self.stats.collectives += 1
        staged_in = self._stage_in(inputs)
        staged_outs: list[list[tp.Tensor]] = []
        writebacks: list[Optional[Callable[[], None]]] = []
        for group_out in outputs:
            bufs, wbs = self._stage_out(group_out)
            staged_outs.append(bufs)
            writebacks.extend(wbs)
        work = self._transport.gather(staged_outs, staged_in, dst, timeout_ms)
        return _StagedWork(work, writebacks, keepalive=(staged_in, staged_outs))

    def scatter(
        self,
        outputs: List[tp.Tensor],
        inputs: List[List[tp.Tensor]],
        src: int,
        timeout_ms: int = 0,
    ):
        self.stats.collectives += 1
        staged_out, writebacks = self._stage_out(outputs)
        staged_ins = [self._stage_in(lst) for lst in inputs]
        work = self._transport.scatter(staged_out, staged_ins, src, timeout_ms)
        return _StagedWork(work, writebacks, keepalive=(staged_out, staged_ins))

    def alltoall(
        self,
        outputs: List[tp.Tensor],
        inputs: List[tp.Tensor],
        timeout_ms: int = 0,
    ):
        self.stats.collectives += 1
        staged_in = self._stage_in(inputs)
        staged_out, writebacks = self._stage_out(outputs)
        work = self._transport.alltoall(staged_out, staged_in, timeout_ms)
        return _StagedWork(work, writebacks, keepalive=(staged_in, staged_out))

    def all_to_all_single(
        self,
        output: tp.Tensor,
        input_tensor: tp.Tensor,
        output_split_sizes: List[int],
        input_split_sizes: List[int],
        timeout_ms: int = 0,
    ):
        self.stats.collectives += 1
        staged_in, _ = _stage_to_host(
            input_tensor,
            self.stats,
            copy_data=True,
            use_pinned=self._use_pinned,
            direct_device_types=self._direct_devices,
        )
        staged_out, wb = _stage_to_host(
            output,
            self.stats,
            copy_data=False,
            use_pinned=self._use_pinned,
            direct_device_types=self._direct_devices,
        )
        work = self._transport.all_to_all_single(
            staged_out,
            staged_in,
            output_split_sizes,
            input_split_sizes,
            timeout_ms,
        )
        return _StagedWork(work, [wb], keepalive=(staged_in, staged_out))

    def send(self, tensors: List[tp.Tensor], dst: int, tag: int = 0):
        self.stats.collectives += 1
        staged = self._stage_in(tensors)
        work = self._transport.send(staged, dst, tag)
        return _StagedWork(work, [], keepalive=staged)

    def recv(self, tensors: List[tp.Tensor], src: int, tag: int = 0):
        self.stats.collectives += 1
        staged, writebacks = self._stage_out(tensors)
        work = self._transport.recv(staged, src, tag)
        return _StagedWork(work, writebacks, keepalive=staged)

    def recv_anysource(self, tensors: List[tp.Tensor], tag: int = 0):
        self.stats.collectives += 1
        staged, writebacks = self._stage_out(tensors)
        work = self._transport.recv_anysource(staged, tag)
        return _StagedWork(work, writebacks, keepalive=staged)

    def barrier(self, timeout_ms: int = 0):
        self.stats.collectives += 1
        return self._transport.barrier(timeout_ms)

    def monitored_barrier(
        self, timeout_ms: int = 0, wait_all_ranks: bool = False
    ):
        self.stats.collectives += 1
        return self._transport.monitored_barrier(timeout_ms, wait_all_ranks)

    def destroy(self) -> None:
        destroy = getattr(self._transport, "destroy", None)
        if callable(destroy):
            destroy()


def create_hetero_process_group(pg: _dc.ProcessGroup) -> HeterogeneousProcessGroup:
    """Factory used by ``tensorplay.distributed`` for backend ``"hetero"``."""
    return HeterogeneousProcessGroup(pg)


def get_hetero_stats(group=None) -> Optional[dict[str, Any]]:
    """Return telemetry for a ``"hetero"`` process group, or ``None`` otherwise."""
    pg = _dc._resolve_group(group)
    if str(pg.backend).lower() != "hetero":
        return None
    impl = pg.device_pg
    if impl is None:
        impl = _dc._cpu_pg(pg)
    stats = getattr(impl, "stats", None)
    return stats.as_dict() if stats is not None else None


def register_hetero_backend() -> None:
    """Register built-in heterogeneous transports (Gloo / TB) and ``"hetero"``."""
    if _dc.is_gloo_available() and "gloo_host_staged" not in _TRANSPORTS:
        register_hetero_transport(
            "gloo_host_staged",
            GlooHostStagedTransport,
            priority=0,
        )
    if _dc.is_tb_available() and "tb" not in _TRANSPORTS:
        register_hetero_transport(
            "tb",
            TBHeteroTransport,
            priority=-1,
        )
    if not _TRANSPORTS:
        return
    if "hetero" not in _dc.Backend.backend_list:
        _dc.Backend.register_backend(
            "hetero",
            create_hetero_process_group,
            devices=["cpu", "cuda", "mps"],
            _backend_type="hetero",
        )
    _dc.register_device_backend("hetero", create_hetero_process_group)
