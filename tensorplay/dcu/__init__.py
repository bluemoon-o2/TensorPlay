# mypy: allow-untyped-defs
r"""Hygon DCU (DTK/HIP) runtime namespace.

On builds compiled with ``-DUSE_DCU=ON``, this module provides a first-class
namespace over the native accelerator runtime alongside the unified
``tensorplay.cuda`` surface.  On non-DCU builds it imports cleanly and reports
:func:`is_available` as ``False`` and :func:`device_count` as ``0``.
"""

from __future__ import annotations

from typing import Any, Optional

import tensorplay._C as _C
from tensorplay import cuda as _cuda
from tensorplay import version as _version


def _is_dcu_build() -> bool:
    return bool(getattr(_version, "dcu", None))


def is_available() -> bool:
    r"""Return ``True`` when TensorPlay was built with DCU support and a DCU device is accessible."""
    return _is_dcu_build() and _cuda.is_available()


def dtk_version() -> Optional[str]:
    r"""Return the DTK toolkit version string this package was built against, or ``None``."""
    return getattr(_version, "dcu", None)


def arch() -> Optional[str]:
    r"""Return the target DCU architecture string (e.g. ``'gfx936'``), or ``None``."""
    configured = getattr(_version, "dcu_arch", None)
    if configured:
        return configured
    if is_available():
        full = gcn_arch()
        return full.split(":", 1)[0] if full else None
    return None


def gcn_arch(device: Any = None) -> str:
    r"""Return the full ``gcnArchName`` of ``device`` (e.g. ``'gfx936:sramecc+:xnack-'``)."""
    if not is_available():
        return ""
    prop = _cuda.get_device_properties(device)
    return str(getattr(prop, "gcnArchName", "") or "")


def device_count() -> int:
    r"""Return the number of visible DCU devices (``0`` on non-DCU builds)."""
    if not _is_dcu_build():
        return 0
    return _cuda.device_count()


def is_bf16_supported(including_emulation: bool = True) -> bool:
    r"""Return whether the current DCU device supports ``bfloat16``."""
    if not is_available():
        return False
    return _cuda.is_bf16_supported(including_emulation=including_emulation)


def is_tf32_supported() -> bool:
    r"""Return whether the current DCU device supports TF32 matrix math."""
    if not is_available():
        return False
    return _cuda.is_tf32_supported()


def mem_get_info(device: Any = None) -> tuple[int, int]:
    r"""Return ``(free_bytes, total_bytes)`` of global device memory on ``device``."""
    if not is_available():
        raise RuntimeError("DCU is not available")
    idx = _cuda._get_device_index(device, optional=True)
    getter = getattr(_C, "_accelerator_getMemoryInfo", None)
    if getter is not None:
        free_bytes, total_bytes = getter(idx)
        return int(free_bytes), int(total_bytes)
    return _cuda.mem_get_info(idx)


# Runtime surface re-exports from tensorplay.cuda
AcceleratorError = _cuda.AcceleratorError
OutOfMemoryError = _cuda.OutOfMemoryError

init = _cuda.init
is_initialized = _cuda.is_initialized
current_device = _cuda.current_device
set_device = _cuda.set_device
device = _cuda.device
device_of = _cuda.device_of
get_device_name = _cuda.get_device_name
get_device_properties = _cuda.get_device_properties
get_device_capability = _cuda.get_device_capability
get_compute_capability = _cuda.get_compute_capability
can_device_access_peer = _cuda.can_device_access_peer
synchronize = _cuda.synchronize

Stream = _cuda.Stream
Event = _cuda.Event
StreamContext = _cuda.StreamContext
current_stream = _cuda.current_stream
default_stream = _cuda.default_stream
stream = _cuda.stream
set_stream = _cuda.set_stream

empty_cache = _cuda.empty_cache
empty_host_cache = _cuda.empty_host_cache
memory_allocated = _cuda.memory_allocated
max_memory_allocated = _cuda.max_memory_allocated
memory_reserved = _cuda.memory_reserved
max_memory_reserved = _cuda.max_memory_reserved
reset_peak_memory_stats = _cuda.reset_peak_memory_stats
reset_accumulated_memory_stats = _cuda.reset_accumulated_memory_stats
memory_stats = _cuda.memory_stats
memory_stats_as_nested_dict = _cuda.memory_stats_as_nested_dict
memory_summary = _cuda.memory_summary
memory_snapshot = _cuda.memory_snapshot
host_memory_stats = _cuda.host_memory_stats
host_memory_stats_as_nested_dict = _cuda.host_memory_stats_as_nested_dict
reset_peak_host_memory_stats = _cuda.reset_peak_host_memory_stats
reset_accumulated_host_memory_stats = _cuda.reset_accumulated_host_memory_stats
set_per_process_memory_fraction = _cuda.set_per_process_memory_fraction
get_per_process_memory_fraction = _cuda.get_per_process_memory_fraction
get_allocator_backend = _cuda.get_allocator_backend
CUDAPluggableAllocator = _cuda.CUDAPluggableAllocator
NCCLMemAllocator = _cuda.NCCLMemAllocator
change_current_allocator = _cuda.change_current_allocator
MemPool = _cuda.MemPool
use_mem_pool = _cuda.use_mem_pool
ipc_collect = _cuda.ipc_collect

VMMArena = _cuda.VMMArena
VMMRegion = _cuda.VMMRegion
VMMRegionInfo = _cuda.VMMRegionInfo

DCUGraph = _cuda.CUDAGraph
CUDAGraph = _cuda.CUDAGraph
graph = _cuda.graph
graph_pool_handle = _cuda.graph_pool_handle
is_current_stream_capturing = _cuda.is_current_stream_capturing
make_graphed_callables = _cuda.make_graphed_callables
export_dot = _cuda.export_dot

manual_seed = _cuda.manual_seed
manual_seed_all = _cuda.manual_seed_all
seed = _cuda.seed
seed_all = _cuda.seed_all
initial_seed = _cuda.initial_seed
get_rng_state = _cuda.get_rng_state
get_rng_state_all = _cuda.get_rng_state_all
set_rng_state = _cuda.set_rng_state
set_rng_state_all = _cuda.set_rng_state_all


__all__ = [
    "AcceleratorError",
    "CUDAGraph",
    "CUDAPluggableAllocator",
    "DCUGraph",
    "Event",
    "MemPool",
    "NCCLMemAllocator",
    "OutOfMemoryError",
    "Stream",
    "StreamContext",
    "VMMArena",
    "VMMRegion",
    "VMMRegionInfo",
    "arch",
    "can_device_access_peer",
    "change_current_allocator",
    "current_device",
    "current_stream",
    "default_stream",
    "device",
    "device_count",
    "device_of",
    "dtk_version",
    "empty_cache",
    "empty_host_cache",
    "export_dot",
    "gcn_arch",
    "get_allocator_backend",
    "get_compute_capability",
    "get_device_capability",
    "get_device_name",
    "get_device_properties",
    "get_per_process_memory_fraction",
    "get_rng_state",
    "get_rng_state_all",
    "graph",
    "graph_pool_handle",
    "host_memory_stats",
    "host_memory_stats_as_nested_dict",
    "init",
    "initial_seed",
    "ipc_collect",
    "is_available",
    "is_bf16_supported",
    "is_current_stream_capturing",
    "is_initialized",
    "is_tf32_supported",
    "make_graphed_callables",
    "manual_seed",
    "manual_seed_all",
    "max_memory_allocated",
    "max_memory_reserved",
    "mem_get_info",
    "memory_allocated",
    "memory_reserved",
    "memory_snapshot",
    "memory_stats",
    "memory_stats_as_nested_dict",
    "memory_summary",
    "reset_accumulated_host_memory_stats",
    "reset_accumulated_memory_stats",
    "reset_peak_host_memory_stats",
    "reset_peak_memory_stats",
    "seed",
    "seed_all",
    "set_device",
    "set_per_process_memory_fraction",
    "set_rng_state",
    "set_rng_state_all",
    "set_stream",
    "stream",
    "synchronize",
    "use_mem_pool",
]
