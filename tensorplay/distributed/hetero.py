"""Next-generation Layer-0 heterogeneous distributed runtime (``"hetero"`` backend).

Wafer-thin Python surface delegating directly to the native C++ Layer-0
``ProcessGroupHetero`` engine (zero Python staging or copy-back loops):
    - **Native Layer-0 engine** (:class:`NativeHeteroTransport`, priority ``10``):
      executes CPU and Apple Silicon MPS unified-memory collectives zero-copy,
      runs persistent multi-slot pinned-host 3-stage async chunked pipelining
      outside the Python GIL for discrete accelerators (CUDA / NPU / MUSA / DCU
      / ROCm), provides vectorized adaptive wire compression (``INT8_BLOCK`` and
      ``FP8_E4M3`` with automatic 16 KiB link-bandwidth probing), native
      disaggregated KV-cache transfer (:func:`kv_send` / :func:`kv_recv`),
      non-blocking elastic liveness (:func:`check_hetero_health`), and runtime
      zero-link-dependency IB/RoCEv2/UCX RDMA capability probing
      (:func:`probe_rdma_ucx_capabilities`).
    - **Pluggable transport plane** (:class:`HeteroTransport` +
      :func:`register_hetero_transport` + cross-rank transport intersection):
      allows external custom interconnects to register higher-priority
      transports cleanly without modifying core ``tensorplay.distributed``.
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
    "NativeHeteroTransport",
    "HeteroTransport",
    "HeteroTransportStats",
    "HeterogeneousProcessGroup",
    "check_hetero_health",
    "create_hetero_process_group",
    "get_hetero_stats",
    "is_hetero_available",
    "kv_recv",
    "kv_send",
    "list_hetero_transports",
    "probe_rdma_ucx_capabilities",
    "register_hetero_backend",
    "register_hetero_transport",
    "set_hetero_wire_compress",
    "unregister_hetero_transport",
]


def is_hetero_available() -> bool:
    """Return ``True`` when the native C++ ``ProcessGroupHetero`` engine is built."""
    return hasattr(_C, "ProcessGroupHetero")


def probe_rdma_ucx_capabilities() -> dict[str, Any]:
    """Probe Linux IB/RoCEv2, UCX, and macOS TB5 RDMA runtime capabilities."""
    fn = getattr(_C, "probe_rdma_ucx_capabilities", None)
    if callable(fn):
        return dict(fn())
    return {
        "available": False,
        "ibverbs_loaded": False,
        "ucx_loaded": False,
        "active_provider": "none",
        "devices": [],
    }


def list_hetero_device_adapters() -> list[dict[str, Any]]:
    """Return all registered Layer-0 multi-vendor async DMA device adapters."""
    fn = getattr(_C, "list_hetero_device_adapters", None)
    if callable(fn):
        return [dict(item) for item in fn()]
    return []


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
    """Cluster-level metadata merged with native C++ ``HeteroNativeStats``."""

    transport: str
    rank: int
    world_size: int
    local_device: str
    rank_devices: dict[int, str]
    wire_transport: str = ""

    @property
    def is_heterogeneous_cluster(self) -> bool:
        return len(set(self.rank_devices.values())) > 1

    def as_dict(self, native: Any = None) -> dict[str, Any]:
        out: dict[str, Any] = {
            "transport": self.transport,
            "wire_transport": self.wire_transport,
            "active_transport": self.wire_transport,
            "active_codec": "off",
            "link_rtt_ms": 0.0,
            "link_bw_mbps": 0.0,
            "rank": self.rank,
            "world_size": self.world_size,
            "local_device": self.local_device,
            "rank_devices": dict(self.rank_devices),
            "is_heterogeneous_cluster": self.is_heterogeneous_cluster,
            "collectives": 0,
            "pipeline_chunks": 0,
            "bytes_staged_d2h": 0,
            "bytes_staged_h2d": 0,
            "pinned_staging_hits": 0,
            "bytes_wire_raw": 0,
            "bytes_wire_compressed": 0,
            "kv_transfers": 0,
            "rdma_ucx_available": False,
            "rdma_devices": [],
        }
        if native is not None:
            active_tr = str(native.active_transport)
            out.update(
                {
                    "wire_transport": active_tr,
                    "active_transport": active_tr,
                    "active_codec": str(native.active_codec),
                    "link_rtt_ms": float(native.link_rtt_ms),
                    "link_bw_mbps": float(native.link_bw_mbps),
                    "collectives": int(native.collectives),
                    "pipeline_chunks": int(native.pipeline_chunks),
                    "bytes_staged_d2h": int(native.bytes_staged_d2h),
                    "bytes_staged_h2d": int(native.bytes_staged_h2d),
                    "pinned_staging_hits": int(native.pinned_staging_hits),
                    "bytes_wire_raw": int(native.bytes_wire_raw),
                    "bytes_wire_compressed": int(native.bytes_wire_compressed),
                    "kv_transfers": int(native.kv_transfers),
                    "rdma_ucx_available": bool(native.rdma_ucx_available),
                    "rdma_devices": list(native.rdma_devices),
                    "hierarchical_active": bool(
                        getattr(native, "hierarchical_active", False)
                    ),
                    "num_vendor_domains": int(
                        getattr(native, "num_vendor_domains", 1)
                    ),
                    "domain_device": str(
                        getattr(native, "domain_device", self.local_device)
                    ),
                    "domain_size": int(
                        getattr(native, "domain_size", self.world_size)
                    ),
                    "is_domain_leader": bool(
                        getattr(native, "is_domain_leader", True)
                    ),
                    "rdma_data_plane_provider": str(
                        getattr(native, "rdma_data_plane_provider", "none")
                    ),
                    "gpudirect_rdma_active": bool(
                        getattr(native, "gpudirect_rdma_active", False)
                    ),
                    "intra_collectives": int(
                        getattr(native, "intra_collectives", 0)
                    ),
                    "c2c_collectives": int(
                        getattr(native, "c2c_collectives", 0)
                    ),
                    "onesided_kv_puts": int(
                        getattr(native, "onesided_kv_puts", 0)
                    ),
                    "bytes_onesided_kv": int(
                        getattr(native, "bytes_onesided_kv", 0)
                    ),
                    "bytes_gpudirect_rdma": int(
                        getattr(native, "bytes_gpudirect_rdma", 0)
                    ),
                }
            )
        return out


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
    native C++ ``ProcessGroupHetero`` transport runs at priority ``10``).
    The environment variable ``TP_HETERO_TRANSPORT=<name>`` selects a specific
    registered transport.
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


def _parse_codec_option(value: Any) -> Any:
    if isinstance(value, _C.HeteroWireCodec):
        return value
    norm = str(value or "auto").strip().lower()
    if norm in ("off", "none", "0", "false"):
        return _C.HeteroWireCodec.NONE
    if norm in ("int8", "int8_block", "1"):
        return _C.HeteroWireCodec.INT8_BLOCK
    if norm in ("fp8", "fp8_e4m3", "e4m3", "2"):
        return _C.HeteroWireCodec.FP8_E4M3
    if norm in ("auto", "3"):
        return _C.HeteroWireCodec.AUTO
    raise ValueError(
        f"Unsupported hetero wire codec {value!r} (expected off|int8|fp8|auto)"
    )


def _detect_local_device_tag() -> str:
    env_override = os.environ.get("TP_HETERO_LOCAL_DEVICE", "").strip()
    if env_override:
        return env_override.lower()
    try:
        dev_type = str(_dc._active_device_type()).lower()
        if dev_type == "cuda" and hasattr(tp, "cuda") and tp.cuda.is_available():
            try:
                name = str(tp.cuda.get_device_name(0)).lower()
                if any(tok in name for tok in ("mars", "metax", "c500", "c550", "mx")):
                    return "metax"
            except Exception:
                pass
        return dev_type
    except (AttributeError, RuntimeError):
        return "cpu"


class NativeHeteroTransport:
    """Primary built-in Layer-0 transport backed directly by C++ ``ProcessGroupHetero``."""

    name = "native"
    direct_device_types = frozenset(
        {"cpu", "cuda", "mps", "npu", "musa", "dcu", "rocm"}
    )

    def __init__(
        self,
        pg: _dc.ProcessGroup,
        store: Any,
        rank: int,
        world_size: int,
    ) -> None:
        if not is_hetero_available():
            raise RuntimeError(
                "NativeHeteroTransport requires C++ ProcessGroupHetero to be built"
            )
        opts = _C.HeteroOptions()
        opts.timeout_ms = max(1, int(pg._timeout_s * 1000))
        opts.group_name = f"tp_hetero_native/{pg.group_name}"
        opts.local_device = _detect_local_device_tag()
        transport_env = os.environ.get("TP_TB_TRANSPORT", "").strip().lower()
        if transport_env in ("auto", "rdma", "tcp"):
            opts.transport = transport_env
        addr_env = os.environ.get("TP_TB_ADDR", "").strip()
        if addr_env:
            opts.interface_addr = addr_env
        chunk_env = os.environ.get("TP_HETERO_CHUNK_BYTES", "").strip()
        if chunk_env:
            opts.chunk_bytes = int(chunk_env)
        codec_env = os.environ.get("TP_HETERO_WIRE_COMPRESS", "").strip()
        if codec_env:
            opts.wire_codec = _parse_codec_option(codec_env)
        ar_comp_env = os.environ.get("TP_HETERO_COMPRESS_ALLREDUCE", "").strip().lower()
        if ar_comp_env in ("1", "true", "yes", "on"):
            opts.compress_allreduce = True
        if os.environ.get("TP_HETERO_PINNED", "1") == "0":
            opts.use_pinned_staging = False
        if os.environ.get("TP_HETERO_HIERARCHICAL", "1").strip().lower() in (
            "0",
            "false",
            "off",
            "no",
        ):
            opts.enable_hierarchical = False
        rdma_prov_env = os.environ.get("TP_HETERO_RDMA_PROVIDER", "").strip().lower()
        if rdma_prov_env:
            opts.rdma_provider = rdma_prov_env

        prefixed = PrefixStore(f"tp_hetero_native/{pg.group_name}", store)
        self._native = _C.ProcessGroupHetero(
            store=prefixed,
            rank=rank,
            size=world_size,
            options=opts,
        )

    def __getattr__(self, item: str) -> Any:
        return getattr(self._native, item)

    def destroy(self) -> None:
        native = self._native
        self._native = None
        if native is not None:
            native.destroy()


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
    store.set(f"{prefix}{rank}", local_device)
    devices: dict[int, str] = {}
    for r in range(world_size):
        raw = store.get(f"{prefix}{r}", timeout=timeout_s)
        devices[r] = raw.decode("utf-8") if isinstance(raw, bytes) else str(raw)
    return devices


def _negotiate_common_transports(
    store: Any,
    group_name: str,
    rank: int,
    world_size: int,
    local_names: Sequence[str],
    timeout_s: float,
) -> list[str]:
    """Intersect locally registered transports across all ranks via the store."""
    prefix = f"tp_hetero_meta/{group_name}/transports/"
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


def _exchange_boot_metadata(
    store: Any,
    group_name: str,
    rank: int,
    world_size: int,
    local_device: str,
    local_transports: Sequence[str],
    timeout_s: float,
) -> tuple[dict[int, str], list[str]]:
    """Single-roundtrip Store handshake exchanging devices and transports together."""
    prefix = f"tp_hetero_meta/{group_name}/boot/"
    payload = f"{local_device}|{','.join(local_transports)}"
    store.set(f"{prefix}{rank}", payload)
    peer_keys = [f"{prefix}{r}" for r in range(world_size) if r != rank]
    if peer_keys and hasattr(store, "wait"):
        try:
            store.wait(peer_keys, timeout=timeout_s)
        except TypeError:
            store.wait(peer_keys)

    devices: dict[int, str] = {rank: local_device}
    common = set(local_transports)
    for r in range(world_size):
        if r == rank:
            continue
        raw = store.get(f"{prefix}{r}", timeout=timeout_s)
        decoded = raw.decode("utf-8") if isinstance(raw, bytes) else str(raw)
        dev_str, _, tr_str = decoded.partition("|")
        devices[r] = dev_str.strip().lower() or "cpu"
        peer_set = {
            tok.strip().lower() for tok in tr_str.split(",") if tok.strip()
        }
        common &= peer_set
    return devices, [name for name in local_transports if name in common]


def _select_transport(
    pg: _dc.ProcessGroup,
    store: Any,
    rank: int,
    world_size: int,
    prenegotiated_common: Optional[Sequence[str]] = None,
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
            common_names = (
                list(prenegotiated_common)
                if prenegotiated_common is not None
                else _negotiate_common_transports(
                    store,
                    pg.group_name,
                    rank,
                    world_size,
                    local_names,
                    timeout_s=pg._timeout_s,
                )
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
        except RuntimeError as exc:
            errors.append(f"{name}: {exc}")
    raise RuntimeError(
        "No heterogeneous collective transport could be initialized: "
        + "; ".join(errors)
    )


class HeterogeneousProcessGroup:
    """Wafer-thin process group delegating directly to C++ ``ProcessGroupHetero``."""

    def __init__(self, pg: _dc.ProcessGroup) -> None:
        store = _dc._current_store()
        rank = pg.group_rank(_dc._global_rank())
        world_size = pg.size()
        local_device = _detect_local_device_tag()
        with _TRANSPORT_LOCK:
            local_names = [
                name
                for name, _ in sorted(
                    _TRANSPORTS.items(), key=lambda kv: (-kv[1][0], kv[0])
                )
            ]
        rank_devices, common_transports = _exchange_boot_metadata(
            store,
            pg.group_name,
            rank,
            world_size,
            local_device,
            local_names,
            timeout_s=pg._timeout_s,
        )
        self._transport = _select_transport(
            pg,
            store,
            rank,
            world_size,
            prenegotiated_common=common_transports,
        )
        self._rank = rank
        self._world_size = world_size
        self._pg = pg
        self._intra_pg: Optional[_dc.ProcessGroup] = None
        self._intra_backend: str = ""
        self._intra_local_ranks: list[int] = [rank]
        self._topo: dict[str, Any] = self._init_topology_and_native_intra(
            pg, store, rank, world_size, local_device, rank_devices
        )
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

    def _init_topology_and_native_intra(
        self,
        pg: _dc.ProcessGroup,
        store: Any,
        rank: int,
        world_size: int,
        local_device: str,
        rank_devices: dict[int, str],
    ) -> dict[str, Any]:
        topo_fn = getattr(self._transport, "topology", None)
        if callable(topo_fn):
            topo = dict(topo_fn())
        else:
            topo = {
                "rank": rank,
                "world_size": world_size,
                "local_device": local_device,
                "rank_devices": dict(rank_devices),
                "domain_id": 0,
                "num_domains": 1,
                "domain_device": local_device,
                "domain_ranks": list(range(world_size)),
                "domain_local_rank": rank,
                "domain_leader": 0,
                "is_domain_leader": rank == 0,
                "leader_ranks": [0],
                "preferred_intra_backend": "tb",
                "hierarchical_active": False,
            }

        domain_ranks = [int(r) for r in topo.get("domain_ranks", [rank])]
        self._intra_local_ranks = domain_ranks
        preferred = str(topo.get("preferred_intra_backend", "tb")).lower()
        hier_env = os.environ.get("TP_HETERO_HIERARCHICAL", "1").strip().lower()
        hier_enabled = hier_env not in ("0", "false", "off", "no")

        # Attach native intra-vendor xCCL subgroup (NCCL / HCCL / MCCL / CNCL / ECCL)
        # when multiple ranks belong to the same discrete vendor domain AND no two
        # domain ranks collide on the same physical GPU on the same host.
        if (
            hier_enabled
            and len(domain_ranks) > 1
            and preferred in ("nccl", "hccl", "mccl", "cncl", "eccl")
            and _dc.is_backend_available(preferred)
        ):
            import socket

            host_key = socket.gethostname()
            dev_idx = 0
            if preferred == "nccl" and hasattr(tp, "cuda") and tp.cuda.is_available():
                dev_idx = int(tp.cuda.current_device())
            id_pfx = f"tp_hetero_intra_dev/{pg.group_name}/d{topo['domain_id']}/"
            store.set(f"{id_pfx}{rank}", f"{host_key}:{dev_idx}")
            seen_slots: set[str] = set()
            collision = False
            for r in domain_ranks:
                raw = store.get(f"{id_pfx}{r}", timeout=pg._timeout_s)
                slot = raw.decode("utf-8") if isinstance(raw, bytes) else str(raw)
                if slot in seen_slots:
                    collision = True
                seen_slots.add(slot)

            if not collision:
                try:
                    global_ranks = [pg.ranks[r] for r in domain_ranks]
                    sub_pg = _dc.ProcessGroup(
                        global_ranks,
                        group_name=f"tp_hetero_intra/{pg.group_name}/d{topo['domain_id']}/{preferred}",
                        backend=preferred,
                    )
                    sub_pg._timeout_s = pg._timeout_s
                    _dc._ensure_comm(sub_pg, sub_pg._timeout_s)
                    self._intra_pg = sub_pg
                    self._intra_backend = preferred
                    topo["intra_native_backend"] = preferred
                    if int(topo.get("num_domains", 1)) > 1:
                        topo["hierarchical_active"] = True
                except Exception:
                    self._intra_pg = None
                    self._intra_backend = ""
        topo.setdefault(
            "intra_native_backend",
            "tb" if topo.get("hierarchical_active") else "",
        )
        return topo

    def topology(self) -> dict[str, Any]:
        return dict(self._topo)

    def stats_dict(self) -> dict[str, Any]:
        native_fn = getattr(self._transport, "stats", None)
        native_stats = native_fn() if callable(native_fn) else None
        out = self.stats.as_dict(native=native_stats)
        out["intra_native_backend"] = self._intra_backend or out.get(
            "intra_native_backend", ""
        )
        return out

    def set_timeout(self, timeout_ms: int) -> None:
        setter = getattr(self._transport, "set_timeout", None)
        if callable(setter):
            setter(int(timeout_ms))

    def set_wire_codec(self, codec: Any) -> str:
        setter = getattr(self._transport, "set_wire_codec", None)
        if not callable(setter):
            raise RuntimeError(
                f"Hetero transport '{self.stats.transport}' does not support wire compression"
            )
        setter(codec)
        getter = getattr(self._transport, "active_codec", None)
        return str(getter()) if callable(getter) else str(codec)

    def kv_send(
        self,
        k_cache: tp.Tensor,
        v_cache: tp.Tensor,
        dst: int,
        tag: int = 0,
        codec: Any = "auto",
    ):
        fn = getattr(self._transport, "kv_send", None)
        if not callable(fn):
            raise RuntimeError(
                f"Hetero transport '{self.stats.transport}' does not support native kv_send"
            )
        return fn(k_cache, v_cache, int(dst), int(tag), codec)

    def kv_recv(
        self,
        k_cache: tp.Tensor,
        v_cache: tp.Tensor,
        src: int,
        tag: int = 0,
    ):
        fn = getattr(self._transport, "kv_recv", None)
        if not callable(fn):
            raise RuntimeError(
                f"Hetero transport '{self.stats.transport}' does not support native kv_recv"
            )
        return fn(k_cache, v_cache, int(src), int(tag))

    def kv_register_buffer(self, tensor: tp.Tensor) -> dict[str, Any]:
        fn = getattr(self._transport, "kv_register_buffer", None)
        if not callable(fn):
            return {
                "handle": 0,
                "addr": 0,
                "length": 0,
                "rkey": 0,
                "gpudirect": False,
                "has_ucx_rkey": False,
            }
        return dict(fn(tensor))

    def kv_deregister_buffer(self, handle: int) -> None:
        fn = getattr(self._transport, "kv_deregister_buffer", None)
        if callable(fn):
            fn(int(handle))

    def kv_put_batch(
        self,
        src_tensors: List[tp.Tensor],
        dst: int,
        tag: int = 0,
        codec: Any = "auto",
    ):
        fn = getattr(self._transport, "kv_put_batch", None)
        if not callable(fn):
            raise RuntimeError(
                f"Hetero transport '{self.stats.transport}' does not support native kv_put_batch"
            )
        return fn(list(src_tensors), int(dst), int(tag), codec)

    def kv_recv_batch(
        self,
        dst_tensors: List[tp.Tensor],
        src: int,
        tag: int = 0,
    ):
        fn = getattr(self._transport, "kv_recv_batch", None)
        if not callable(fn):
            raise RuntimeError(
                f"Hetero transport '{self.stats.transport}' does not support native kv_recv_batch"
            )
        return fn(list(dst_tensors), int(src), int(tag))

    def _completed_work(self) -> Any:
        class _DoneWork:
            def wait(self, timeout_ms: int = -1) -> bool:
                return True

            def is_completed(self) -> bool:
                return True

        return _DoneWork()

    def _intra_device_matches(self, tensors: List[tp.Tensor]) -> bool:
        if self._intra_pg is None or not tensors:
            return False
        dom_dev = str(self._topo.get("domain_device", "")).lower()
        accepted = {"cuda"} if dom_dev in ("cuda", "metax", "rocm", "dcu") else {dom_dev}
        return all(str(t.device.type).lower() in accepted for t in tensors)

    def check_health(self, timeout_ms: int = 5000) -> bool:
        fn = getattr(self._transport, "check_health", None)
        if callable(fn):
            return bool(fn(int(timeout_ms)))
        self._transport.barrier(int(timeout_ms)).wait()
        return True

    def peer_liveness(self, timeout_ms: int = 5000) -> dict[int, dict[str, Any]]:
        fn = getattr(self._transport, "peer_liveness", None)
        if callable(fn):
            return dict(fn(int(timeout_ms)))
        return {
            r: {"alive": True, "device": dev, "rtt_ms": 0.0}
            for r, dev in self.stats.rank_devices.items()
        }

    def allreduce(self, tensors: List[tp.Tensor], op: int, timeout_ms: int = -1):
        # Two-level native vendor xCCL + C2C hierarchical path when an intra-vendor
        # xCCL communicator (NCCL/HCCL/MCCL/CNCL/ECCL) is active for this domain.
        if self._intra_device_matches(tensors) and op in (
            _dc.ReduceOp.SUM,
            _dc.ReduceOp.AVG,
            _dc.ReduceOp.PRODUCT,
            _dc.ReduceOp.MIN,
            _dc.ReduceOp.MAX,
        ):
            num_domains = int(self._topo.get("num_domains", 1))
            if num_domains == 1:
                for t in tensors:
                    _dc.all_reduce(t, op=op, group=self._intra_pg)
                return self._completed_work()
            leader_global = self._pg.ranks[int(self._topo["domain_leader"])]
            is_avg = op == _dc.ReduceOp.AVG
            wire_op = _dc.ReduceOp.SUM if is_avg else op
            for t in tensors:
                _dc.reduce(t, dst=leader_global, op=wire_op, group=self._intra_pg)
            if bool(self._topo.get("is_domain_leader", False)):
                self._transport.c2c_allreduce(tensors, wire_op, timeout_ms).wait()
            for t in tensors:
                _dc.broadcast(t, src=leader_global, group=self._intra_pg)
                if is_avg and self._world_size > 1:
                    t.mul_(1.0 / float(self._world_size))
            return self._completed_work()
        return self._transport.allreduce(tensors, op, timeout_ms)

    def allreduce_coalesced(
        self, tensors: List[tp.Tensor], op: int, timeout_ms: int = -1
    ):
        return self._transport.allreduce_coalesced(tensors, op, timeout_ms)

    def broadcast(
        self,
        tensors: List[tp.Tensor],
        root: int,
        root_tensor: int = 0,
        timeout_ms: int = -1,
    ):
        num_domains = int(self._topo.get("num_domains", 1))
        if root_tensor == 0 and num_domains == 1 and self._intra_device_matches(tensors):
            root_global = self._pg.ranks[root]
            for t in tensors:
                _dc.broadcast(t, src=root_global, group=self._intra_pg)
            return self._completed_work()

        # Two-level hierarchical broadcast: all domain leaders exchange across
        # vendors over `c2c_broadcast`, while multi-rank accelerator domains use
        # their native intra-vendor xCCL communicator (NCCL/HCCL/MCCL/...).
        if root_tensor == 0 and num_domains > 1 and bool(self._topo.get("hierarchical_active", False)):
            rank_devices = self._topo.get("rank_devices", {})
            by_dev: dict[str, list[int]] = {}
            for r_k, d_v in rank_devices.items():
                by_dev.setdefault(str(d_v).lower(), []).append(int(r_k))
            multi_all_native_capable = all(
                d_k in ("cuda", "metax", "rocm", "dcu", "npu", "mlu", "musa")
                for d_k, r_list in by_dev.items()
                if len(r_list) > 1
            )
            local_ready = (len(self._intra_local_ranks) == 1) or self._intra_device_matches(tensors)
            if multi_all_native_capable and local_ready:
                root_dev = str(rank_devices.get(root, ""))
                domain_dev = str(self._topo.get("domain_device", ""))
                leader_ranks = [int(r) for r in self._topo.get("leader_ranks", [0])]
                root_domain_idx = 0
                for idx, lr in enumerate(leader_ranks):
                    if str(rank_devices.get(lr, "")) == root_dev:
                        root_domain_idx = idx
                        break
                if len(self._intra_local_ranks) > 1 and root_dev == domain_dev:
                    root_global = self._pg.ranks[root]
                    for t in tensors:
                        _dc.broadcast(t, src=root_global, group=self._intra_pg)
                if bool(self._topo.get("is_domain_leader", False)):
                    self._transport.c2c_broadcast(
                        tensors, root_domain_idx, timeout_ms
                    ).wait()
                if len(self._intra_local_ranks) > 1 and root_dev != domain_dev:
                    leader_global = self._pg.ranks[int(self._topo["domain_leader"])]
                    for t in tensors:
                        _dc.broadcast(t, src=leader_global, group=self._intra_pg)
                return self._completed_work()
        return self._transport.broadcast(tensors, root, root_tensor, timeout_ms)

    def reduce(
        self,
        tensors: List[tp.Tensor],
        root: int,
        op: int,
        root_tensor: int = 0,
        timeout_ms: int = -1,
    ):
        return self._transport.reduce(tensors, root, op, root_tensor, timeout_ms)

    def allgather(
        self,
        output_tensors: List[List[tp.Tensor]],
        input_tensors: List[tp.Tensor],
        timeout_ms: int = -1,
    ):
        return self._transport.allgather(output_tensors, input_tensors, timeout_ms)

    def allgather_coalesced(
        self,
        output_lists: List[List[tp.Tensor]],
        input_tensors: List[tp.Tensor],
        timeout_ms: int = -1,
    ):
        return self._transport.allgather_coalesced(
            output_lists, input_tensors, timeout_ms
        )

    def all_gather_single(
        self, output: tp.Tensor, input_tensor: tp.Tensor, timeout_ms: int = -1
    ):
        return self._transport.all_gather_single(output, input_tensor, timeout_ms)

    def all_gather_into_tensor(
        self, output: tp.Tensor, input_tensor: tp.Tensor, timeout_ms: int = -1
    ):
        return self._transport.all_gather_into_tensor(
            output, input_tensor, timeout_ms
        )

    def all_gather_single_coalesced(
        self,
        outputs: List[tp.Tensor],
        inputs: List[tp.Tensor],
        timeout_ms: int = -1,
    ):
        return self._transport.all_gather_single_coalesced(
            outputs, inputs, timeout_ms
        )

    def reduce_scatter(
        self,
        outputs: List[tp.Tensor],
        input_lists: List[List[tp.Tensor]],
        op: int,
        timeout_ms: int = -1,
    ):
        return self._transport.reduce_scatter(outputs, input_lists, op, timeout_ms)

    def reduce_scatter_single(
        self,
        output: tp.Tensor,
        input_tensor: tp.Tensor,
        op: int,
        timeout_ms: int = -1,
    ):
        return self._transport.reduce_scatter_single(
            output, input_tensor, op, timeout_ms
        )

    def reduce_scatter_tensor(
        self,
        output: tp.Tensor,
        input_tensor: tp.Tensor,
        op: int,
        timeout_ms: int = -1,
    ):
        return self._transport.reduce_scatter_tensor(
            output, input_tensor, op, timeout_ms
        )

    def reduce_scatter_single_coalesced(
        self,
        outputs: List[tp.Tensor],
        inputs: List[tp.Tensor],
        op: int,
        timeout_ms: int = -1,
    ):
        return self._transport.reduce_scatter_single_coalesced(
            outputs, inputs, op, timeout_ms
        )

    def gather(
        self,
        outputs: List[List[tp.Tensor]],
        inputs: List[tp.Tensor],
        dst: int,
        timeout_ms: int = -1,
    ):
        return self._transport.gather(outputs, inputs, dst, timeout_ms)

    def gather_single(
        self,
        output: tp.Tensor,
        input_tensor: tp.Tensor,
        dst: int,
        timeout_ms: int = -1,
    ):
        return self._transport.gather_single(output, input_tensor, dst, timeout_ms)

    def scatter(
        self,
        outputs: List[tp.Tensor],
        inputs: List[List[tp.Tensor]],
        src: int,
        timeout_ms: int = -1,
    ):
        return self._transport.scatter(outputs, inputs, src, timeout_ms)

    def alltoall(
        self,
        outputs: List[tp.Tensor],
        inputs: List[tp.Tensor],
        timeout_ms: int = -1,
    ):
        return self._transport.alltoall(outputs, inputs, timeout_ms)

    def all_to_all_single(
        self,
        output: tp.Tensor,
        input_tensor: tp.Tensor,
        output_split_sizes: List[int],
        input_split_sizes: List[int],
        timeout_ms: int = -1,
    ):
        return self._transport.all_to_all_single(
            output,
            input_tensor,
            output_split_sizes,
            input_split_sizes,
            timeout_ms,
        )

    def send(self, tensors: List[tp.Tensor], dst: int, tag: int = 0):
        return self._transport.send(tensors, dst, tag)

    def recv(self, tensors: List[tp.Tensor], src: int, tag: int = 0):
        return self._transport.recv(tensors, src, tag)

    def recv_anysource(self, tensors: List[tp.Tensor], tag: int = 0):
        return self._transport.recv_anysource(tensors, tag)

    def barrier(self, timeout_ms: int = -1):
        return self._transport.barrier(timeout_ms)

    def monitored_barrier(
        self, timeout_ms: int = -1, wait_all_ranks: bool = False
    ):
        return self._transport.monitored_barrier(timeout_ms, wait_all_ranks)

    def destroy(self) -> None:
        if self._intra_pg is not None:
            try:
                if self._intra_pg.comm is not None:
                    self._intra_pg.comm.shutdown()
                    self._intra_pg.comm = None
            except Exception:
                pass
            self._intra_pg = None
        destroy = getattr(self._transport, "destroy", None)
        if callable(destroy):
            destroy()


def _resolve_hetero_impl(group=None) -> Optional[HeterogeneousProcessGroup]:
    pg = _dc._resolve_group(group)
    if str(pg.backend).lower() != "hetero":
        return None
    impl = pg.device_pg
    if impl is None:
        impl = _dc._cpu_pg(pg)
    return impl


def create_hetero_process_group(pg: _dc.ProcessGroup) -> HeterogeneousProcessGroup:
    """Factory used by ``tensorplay.distributed`` for backend ``"hetero"``."""
    return HeterogeneousProcessGroup(pg)


def get_hetero_stats(group=None) -> Optional[dict[str, Any]]:
    """Return Layer-0 telemetry for a ``"hetero"`` process group, or ``None``."""
    impl = _resolve_hetero_impl(group)
    if impl is None:
        return None
    stats_dict = getattr(impl, "stats_dict", None)
    if callable(stats_dict):
        return stats_dict()
    stats = getattr(impl, "stats", None)
    return stats.as_dict() if stats is not None else None


def set_hetero_wire_compress(codec: Any, group=None) -> str:
    """Set adaptive wire compression codec (``"off"``, ``"int8"``, ``"fp8"``, ``"auto"``)."""
    impl = _resolve_hetero_impl(group)
    if impl is None:
        raise RuntimeError(
            "set_hetero_wire_compress requires an active 'hetero' process group"
        )
    return impl.set_wire_codec(codec)


def kv_send(
    k_cache: tp.Tensor,
    v_cache: tp.Tensor,
    dst: int,
    tag: int = 0,
    codec: Any = "auto",
    group=None,
    async_op: bool = False,
):
    """Send disaggregated K/V cache tensors via Layer-0 ``ProcessGroupHetero``."""
    pg = _dc._resolve_group(group)
    impl = _resolve_hetero_impl(pg)
    if impl is None:
        raise RuntimeError("kv_send requires an active 'hetero' process group")
    _, group_dst = _dc._canonicalize_group_rank(pg, dst, None)
    work = impl.kv_send(k_cache, v_cache, group_dst, tag=int(tag), codec=codec)
    if async_op:
        return pg._retain_p2p_work(_dc._BackendWork(work))
    work.wait()
    return None


def kv_recv(
    k_cache: tp.Tensor,
    v_cache: tp.Tensor,
    src: int,
    tag: int = 0,
    group=None,
    async_op: bool = False,
):
    """Receive disaggregated K/V cache tensors via Layer-0 ``ProcessGroupHetero``."""
    pg = _dc._resolve_group(group)
    impl = _resolve_hetero_impl(pg)
    if impl is None:
        raise RuntimeError("kv_recv requires an active 'hetero' process group")
    _, group_src = _dc._canonicalize_group_rank(pg, src, None)
    work = impl.kv_recv(k_cache, v_cache, group_src, tag=int(tag))
    if async_op:
        return pg._retain_p2p_work(_dc._BackendWork(work))
    work.wait()
    return None


def check_hetero_health(
    timeout_ms: int = 5000, group=None
) -> dict[int, dict[str, Any]]:
    """Query non-blocking per-peer elastic liveness ``{rank: {alive, device, rtt_ms}}``."""
    impl = _resolve_hetero_impl(group)
    if impl is None:
        raise RuntimeError(
            "check_hetero_health requires an active 'hetero' process group"
        )
    return impl.peer_liveness(timeout_ms=int(timeout_ms))


def get_hetero_topology(group=None) -> Optional[dict[str, Any]]:
    """Return hierarchical cross-vendor domain topology for a ``"hetero"`` group."""
    impl = _resolve_hetero_impl(group)
    if impl is None:
        return None
    fn = getattr(impl, "topology", None)
    return fn() if callable(fn) else None


def kv_register_buffer(tensor: tp.Tensor, group=None) -> dict[str, Any]:
    """Register a contiguous KV/tensor buffer for GPUDirect RDMA / UCX one-sided PUT."""
    impl = _resolve_hetero_impl(group)
    if impl is None:
        raise RuntimeError(
            "kv_register_buffer requires an active 'hetero' process group"
        )
    return impl.kv_register_buffer(tensor)


def kv_deregister_buffer(handle: int, group=None) -> None:
    """Release a registered KV buffer handle."""
    impl = _resolve_hetero_impl(group)
    if impl is None:
        return
    impl.kv_deregister_buffer(int(handle))


def kv_put_batch(
    src_tensors: List[tp.Tensor],
    dst: int,
    tag: int = 0,
    codec: Any = "auto",
    group=None,
    async_op: bool = False,
):
    """One-sided RDMA/UCX batched KV transfer with automatic pipelined fallback."""
    pg = _dc._resolve_group(group)
    impl = _resolve_hetero_impl(pg)
    if impl is None:
        raise RuntimeError("kv_put_batch requires an active 'hetero' process group")
    _, group_dst = _dc._canonicalize_group_rank(pg, dst, None)
    work = impl.kv_put_batch(src_tensors, group_dst, tag=int(tag), codec=codec)
    if async_op:
        return pg._retain_p2p_work(_dc._BackendWork(work))
    work.wait()
    return None


def kv_recv_batch(
    dst_tensors: List[tp.Tensor],
    src: int,
    tag: int = 0,
    group=None,
    async_op: bool = False,
):
    """Receive one-sided RDMA/UCX batched KV transfer (paired with ``kv_put_batch``)."""
    pg = _dc._resolve_group(group)
    impl = _resolve_hetero_impl(pg)
    if impl is None:
        raise RuntimeError("kv_recv_batch requires an active 'hetero' process group")
    _, group_src = _dc._canonicalize_group_rank(pg, src, None)
    work = impl.kv_recv_batch(dst_tensors, group_src, tag=int(tag))
    if async_op:
        return pg._retain_p2p_work(_dc._BackendWork(work))
    work.wait()
    return None


def register_hetero_backend() -> None:
    """Register the native Layer-0 ``ProcessGroupHetero`` transport and ``"hetero"`` backend."""
    if is_hetero_available() and "native" not in _TRANSPORTS:
        register_hetero_transport(
            "native",
            NativeHeteroTransport,
            priority=10,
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
