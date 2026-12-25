"""Optional zero-fork consumer adapter for Triton Language Extensions (TLE).

Probes ``triton.experimental.tle`` dynamically when present in the active
environment and translates its per-backend primitive whitelist into Stax
``BackendCapabilitySpec`` flags.  Never patches upstream Triton and degrades
cleanly when stock Triton is installed.
"""

from __future__ import annotations

import functools
from typing import Any, Iterable

from .base import KernelProvider
from ..target_registry import BackendCapabilitySpec, TargetSpec


_PRIMITIVE_TO_CAPABILITY: dict[str, str] = {
    "gpu.alloc": "smem_alloc",
    "gpu.local_ptr": "smem_local_ptr",
    "pipe.create": "async_pipe",
    "pipe": "async_pipe",
    "gpu.warp_specialize": "warp_specialize",
    "gpu.wgmma": "async_mma",
    "gpu.copy": "tma_descriptor",
    "gpu.reinterpret_tensor_map": "raw_tensor_map_table",
    "gpu.tensor_map_fenceproxy_acquire": "raw_tensor_map_table",
    "gpu.set_layout": "explicit_layout",
    "distributed_barrier": "cooperative_grid",
    "remote": "device_remote_comm",
    "signal": "device_remote_comm",
    "signal_wait": "device_remote_comm",
    "dsa.alloc": "dsa_explicit_buffers",
    "dsa.copy": "dsa_explicit_buffers",
    "raw.call": "raw_inline_dialect",
    "raw.call_smem": "raw_inline_dialect",
}


def _normalize_primitive_name(name: str) -> str:
    s = name.strip()
    for prefix in (
        "triton.experimental.tle.language.",
        "triton.experimental.tle.",
        "tle.language.",
        "tle.",
        "language.",
    ):
        if s.startswith(prefix):
            s = s[len(prefix):]
    for old, new in (
        ("gpu.core.", "gpu."),
        ("gpu.types.", "gpu."),
        ("raw.core.", "raw."),
        ("core.", ""),
        ("distributed.", ""),
    ):
        if s.startswith(old):
            s = new + s[len(old):]
    return s


@functools.lru_cache(maxsize=16)
def probe_tle_capabilities(backend_name: str | None = None) -> dict[str, Any]:
    """Inspect whether TLE is installed and which primitives are supported."""
    try:
        import triton.experimental.tle as tle  # type: ignore[import-not-found]
    except Exception:
        return {
            "available": False,
            "backend": backend_name,
            "primitives": (),
            "capabilities": BackendCapabilitySpec(),
        }

    supported_set: set[str] = set()
    getter = getattr(tle, "supported_primitives", None)
    if callable(getter):
        try:
            raw = getter(backend_name) if backend_name else getter()
            supported_set = {_normalize_primitive_name(str(item)) for item in raw}
        except Exception:
            supported_set = set()
    else:
        checker = getattr(tle, "is_tle_supported", None)
        if callable(checker):
            for prim in _PRIMITIVE_TO_CAPABILITY:
                try:
                    if checker([prim]):
                        supported_set.add(prim)
                except Exception:
                    continue

    flags: dict[str, bool] = {}
    for prim in supported_set:
        cap = _PRIMITIVE_TO_CAPABILITY.get(prim)
        if cap:
            flags[cap] = True

    return {
        "available": True,
        "backend": backend_name,
        "primitives": tuple(sorted(supported_set)),
        "capabilities": BackendCapabilitySpec(**flags),
    }


def has_tle_primitives(
    primitives: Iterable[str],
    *,
    backend_name: str | None = None,
) -> bool:
    """Return True iff TLE is installed and supports every named primitive."""
    info = probe_tle_capabilities(backend_name)
    if not info["available"]:
        return False
    supported = set(info["primitives"])
    normalized = {_normalize_primitive_name(p) for p in primitives}
    return normalized.issubset(supported)


def get_native_raw_stream(device_type: str = "cuda", device_idx: int | None = None) -> int:
    """Fetch a raw hardware stream handle directly from TensorPlay's runtime.

    Avoids coupling kernel launchers to external framework stream wrappers.
    """
    from ..runtime.device_interface import get_device_interface

    iface = get_device_interface(device_type)
    idx = iface.current_device() if device_idx is None else int(device_idx)
    return int(iface.get_raw_stream(idx))


class TleKernelProvider(KernelProvider):
    """Optional Triton-TLE provider activated automatically when available."""

    name = "tle"
    priority = 100

    def _backend_key(self, target: TargetSpec) -> str:
        vendor_map = {
            "nvidia": "nvidia",
            "amd": "amd",
            "metax": "metax",
            "iluvatar": "iluvatar",
            "ascend": "ascend",
            "mthreads": "mthreads",
            "enflame": "enflame",
            "hygon": "hcu",
            "kunlunxin": "xpu",
            "thead": "ppu",
            "tsingmicro": "tsingmicro",
            "damo": "thrive",
            "sunrise": "sunrise",
            "huixi": "rpu",
            "evas": "evas",
            "spacemit": "spacemit",
        }
        if target.topology.backend_kind == "tileir":
            return "tileir"
        return vendor_map.get(target.topology.vendor, target.topology.backend_kind)

    def is_available(self, target: TargetSpec) -> bool:
        if target.topology.backend_kind in ("cpu", "hexagon", "mcu"):
            return False
        info = probe_tle_capabilities(self._backend_key(target))
        return bool(info["available"] and info["primitives"])

    def capabilities(self, target: TargetSpec) -> BackendCapabilitySpec:
        info = probe_tle_capabilities(self._backend_key(target))
        if not info["available"]:
            return BackendCapabilitySpec()
        return target.capabilities.intersect(info["capabilities"])


__all__ = [
    "TleKernelProvider",
    "get_native_raw_stream",
    "has_tle_primitives",
    "probe_tle_capabilities",
]
