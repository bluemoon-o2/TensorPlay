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


def emit_tle_moe_align_source(num_experts: int, block_size: int = 128) -> str:
    """Emit a zero-fork TLE ``local_ptr`` MoE token-alignment kernel source."""
    return f'''# Auto-generated TensorPlay Stax TLE kernel (local_ptr shared-memory histogram)
import triton
import triton.language as tl
import triton.experimental.tle.language as tle

@triton.jit
def stax_tle_moe_align_kernel(
    topk_ids_ptr,
    expert_counts_ptr,
    expert_offsets_ptr,
    num_tokens,
    NUM_EXPERTS: tl.constexpr = {int(num_experts)},
    BLOCK_SIZE: tl.constexpr = {int(block_size)},
):
    smem_hist = tle.gpu.alloc((NUM_EXPERTS,), dtype=tl.int32, scope="cta")
    hist_ptr = tle.gpu.local_ptr(smem_hist)
    e_offs = tl.arange(0, NUM_EXPERTS)
    tl.store(hist_ptr + e_offs, 0)
    tl.debug_barrier()

    pid = tl.program_id(0)
    offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offs < num_tokens
    eid = tl.load(topk_ids_ptr + offs, mask=mask, other=0)
    tl.atomic_add(hist_ptr + eid, 1, mask=mask)
    tl.debug_barrier()

    cnt = tl.load(hist_ptr + e_offs)
    tl.atomic_add(expert_counts_ptr + e_offs, cnt)
'''


def emit_tle_pipelined_attention_source(head_dim: int = 128, stages: int = 3) -> str:
    """Emit a zero-fork TLE ``pipe`` + ``warp_specialize`` + ``wgmma`` FlashAttention template."""
    return f'''# Auto-generated TensorPlay Stax TLE kernel (pipelined warp-specialized attention)
import triton
import triton.language as tl
import triton.experimental.tle.language as tle

@triton.jit
def stax_tle_pipelined_attn_kernel(
    q_ptr, k_ptr, v_ptr, out_ptr,
    seq_len, sm_scale,
    HEAD_DIM: tl.constexpr = {int(head_dim)},
    NUM_STAGES: tl.constexpr = {int(stages)},
    BLOCK_M: tl.constexpr = 64,
    BLOCK_N: tl.constexpr = 64,
):
    k_pipe = tle.pipe.create(shape=(BLOCK_N, HEAD_DIM), dtype=tl.bfloat16, stages=NUM_STAGES)
    v_pipe = tle.pipe.create(shape=(BLOCK_N, HEAD_DIM), dtype=tl.bfloat16, stages=NUM_STAGES)
    with tle.gpu.warp_specialize(num_producer_warps=4, num_consumer_warps=4) as role:
        if role == 0:
            for t0 in range(0, seq_len, BLOCK_N):
                tle.gpu.copy(k_ptr, k_pipe.produce())
                tle.gpu.copy(v_ptr, v_pipe.produce())
        else:
            acc = tl.zeros((BLOCK_M, HEAD_DIM), dtype=tl.float32)
            for t0 in range(0, seq_len, BLOCK_N):
                k_buf = k_pipe.consume()
                v_buf = v_pipe.consume()
                scores = tle.gpu.wgmma(q_ptr, k_buf) * sm_scale
                acc = tle.gpu.wgmma(scores.to(tl.bfloat16), v_buf, acc)
            tl.store(out_ptr, acc.to(tl.bfloat16))
'''


def emit_tle_remote_allreduce_source(num_ranks: int = 4, block_n: int = 256) -> str:
    """Emit a zero-fork TLE ``remote`` + ``signal`` fused comm-compute all-reduce template."""
    return f'''# Auto-generated TensorPlay Stax TLE kernel (device-initiated remote all-reduce)
import triton
import triton.language as tl
import triton.experimental.tle.language as tle

@triton.jit
def stax_tle_remote_allreduce_kernel(
    local_ptr, peer_ptrs, signal_ptrs, out_ptr, n_elems, rank,
    NUM_RANKS: tl.constexpr = {int(num_ranks)},
    BLOCK_N: tl.constexpr = {int(block_n)},
):
    pid = tl.program_id(0)
    offs = pid * BLOCK_N + tl.arange(0, BLOCK_N)
    mask = offs < n_elems
    acc = tl.load(local_ptr + offs, mask=mask, other=0.0).to(tl.float32)
    tle.signal(signal_ptrs, rank, pid)
    tle.signal_wait(signal_ptrs, NUM_RANKS, pid)
    for r in range(NUM_RANKS):
        if r != rank:
            peer_val = tle.remote.load(peer_ptrs, r, offs, mask=mask).to(tl.float32)
            acc += peer_val
    tl.store(out_ptr + offs, acc.to(tl.bfloat16), mask=mask)
'''


__all__ = [
    "TleKernelProvider",
    "emit_tle_moe_align_source",
    "emit_tle_pipelined_attention_source",
    "emit_tle_remote_allreduce_source",
    "get_native_raw_stream",
    "has_tle_primitives",
    "probe_tle_capabilities",
]
