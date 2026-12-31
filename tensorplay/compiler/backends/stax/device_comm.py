"""Stax × Layer-0 Device-Initiated Communication & Compute-Comm Fusion Pass.

Integrates Layer-0 symmetric device-initiated communication primitives
(:mod:`tensorplay.distributed.device_comm`) into the Stax compiler pipeline:

1. **Triton Device-Comm Codegen** (:func:`emit_triton_put_signal_source`,
   :func:`emit_triton_fused_mm_put_source`): emits standalone Triton kernel
   source that performs GPU-initiated one-sided global-coherence writes and
   atomic release signals directly from the device kernel epilogue.
2. **Graph Fusion Pass** (:func:`fuse_compute_and_device_comm`): rewrites
   ``mm / matmul / addmm -> all_reduce`` and ``mm / matmul -> reduce_scatter``
   subgraphs in FX/Stax GraphModules into tile-pipelined fused compute-comm
   operations (:func:`fused_mm_all_reduce`, :func:`fused_mm_reduce_scatter`).
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import tensorplay as tp
from tensorplay.distributed.device_comm import (
    DeviceCommContext,
    SymmetricBuffer,
    fused_mm_all_reduce,
    fused_mm_reduce_scatter,
    is_triton_device_comm_available,
)


@dataclass
class FuseDeviceCommStats:
    """Summary of compute-communication fusions applied by Stax."""

    fused_mm_all_reduce: int = 0
    fused_mm_reduce_scatter: int = 0
    num_tiles: int = 4

    @property
    def total_fused(self) -> int:
        return self.fused_mm_all_reduce + self.fused_mm_reduce_scatter


def emit_triton_put_signal_source(
    kernel_name: str = "stax_device_put_signal",
    block_size: int = 1024,
) -> str:
    """Emit Triton kernel source for GPU-initiated one-sided put + atomic signal."""
    return f"""import triton
import triton.language as tl

@triton.jit
def {kernel_name}(
    src_ptr,
    dst_ptr,
    sig_ptr,
    n_elements,
    dst_offset,
    sig_idx,
    sig_val,
    BLOCK_SIZE: tl.constexpr = {int(block_size)},
):
    pid = tl.program_id(0)
    offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offs < n_elements
    vals = tl.load(src_ptr + offs, mask=mask)
    tl.store(dst_ptr + dst_offset + offs, vals, mask=mask, cache_modifier=".cg")
    if pid == tl.num_programs(0) - 1:
        tl.atomic_xchg(sig_ptr + sig_idx, sig_val)
"""


def emit_triton_fused_mm_put_source(
    kernel_name: str = "stax_fused_mm_put_signal",
    block_m: int = 64,
    block_n: int = 64,
    block_k: int = 32,
) -> str:
    """Emit Triton kernel source for GEMM with fused peer epilogue put + signal."""
    return f"""import triton
import triton.language as tl

@triton.jit
def {kernel_name}(
    a_ptr,
    b_ptr,
    dst_ptr,
    sig_ptr,
    M,
    N,
    K,
    stride_am,
    stride_ak,
    stride_bk,
    stride_bn,
    stride_dm,
    stride_dn,
    sig_idx,
    BLOCK_M: tl.constexpr = {int(block_m)},
    BLOCK_N: tl.constexpr = {int(block_n)},
    BLOCK_K: tl.constexpr = {int(block_k)},
):
    pid_m = tl.program_id(0)
    pid_n = tl.program_id(1)
    offs_m = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
    offs_n = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
    offs_k = tl.arange(0, BLOCK_K)
    a_ptrs = a_ptr + offs_m[:, None] * stride_am + offs_k[None, :] * stride_ak
    b_ptrs = b_ptr + offs_k[:, None] * stride_bk + offs_n[None, :] * stride_bn
    acc = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.float32)
    for k in range(0, K, BLOCK_K):
        k_mask = (k + offs_k) < K
        a_tile = tl.load(a_ptrs, mask=(offs_m[:, None] < M) & k_mask[None, :], other=0.0)
        b_tile = tl.load(b_ptrs, mask=k_mask[:, None] & (offs_n[None, :] < N), other=0.0)
        acc += tl.dot(a_tile, b_tile, input_precision="ieee")
        a_ptrs += BLOCK_K * stride_ak
        b_ptrs += BLOCK_K * stride_bk
    d_ptrs = dst_ptr + offs_m[:, None] * stride_dm + offs_n[None, :] * stride_dn
    d_mask = (offs_m[:, None] < M) & (offs_n[None, :] < N)
    tl.store(d_ptrs, acc, mask=d_mask, cache_modifier=".cg")
    tl.atomic_add(sig_ptr + sig_idx, 1)
"""


def _target_name(target: Any) -> str:
    if isinstance(target, str):
        return target
    name = getattr(target, "__name__", "")
    mod = getattr(target, "__module__", "")
    if mod and name:
        return f"{mod}.{name}"
    return str(target)


def _is_mm_node(node: Any) -> bool:
    if getattr(node, "op", None) != "call_function":
        return False
    t = node.target
    if t in (tp.mm, tp.matmul):
        return True
    name = _target_name(t)
    return name.endswith((".mm", ".matmul", "::mm", "::matmul"))


def _collective_kind(node: Any) -> str:
    if getattr(node, "op", None) != "call_function":
        return ""
    name = _target_name(node.target)
    if (
        "all_reduce" in name
        or "allreduce" in name
        or name.endswith("tp_collectives::all_reduce")
    ):
        return "all_reduce"
    if (
        "reduce_scatter" in name
        or name.endswith("tp_collectives::reduce_scatter")
    ):
        return "reduce_scatter"
    return ""


def fuse_compute_and_device_comm(
    gm: Any,
    *,
    num_tiles: int = 4,
) -> FuseDeviceCommStats:
    """Rewrite ``mm/matmul -> all_reduce|reduce_scatter`` into Stax fused ops.

    Operates in-place on an FX / Stax ``GraphModule`` (or any graph object
    exposing ``.graph`` and ``.recompile()``). Safe when the ``mm`` output has
    only the single collective consumer.
    """
    stats = FuseDeviceCommStats(num_tiles=int(num_tiles))
    graph = getattr(gm, "graph", None)
    if graph is None:
        return stats

    nodes = list(graph.nodes)
    for node in nodes:
        kind = _collective_kind(node)
        if not kind or not node.args:
            continue
        producer = node.args[0]
        if not _is_mm_node(producer):
            continue
        if len(getattr(producer, "users", {})) != 1:
            continue
        if len(producer.args) < 2:
            continue

        a_arg, b_arg = producer.args[0], producer.args[1]
        fused_kwargs: dict[str, Any] = {"num_tiles": int(num_tiles)}
        if "group" in node.kwargs:
            fused_kwargs["group"] = node.kwargs["group"]
        if "op" in node.kwargs:
            fused_kwargs["op"] = node.kwargs["op"]

        fused_fn = (
            fused_mm_all_reduce
            if kind == "all_reduce"
            else fused_mm_reduce_scatter
        )
        with graph.inserting_after(node):
            fused_node = graph.call_function(
                fused_fn,
                args=(a_arg, b_arg),
                kwargs=fused_kwargs,
            )
            node.replace_all_uses_with(fused_node)
        graph.erase_node(node)
        graph.erase_node(producer)
        if kind == "all_reduce":
            stats.fused_mm_all_reduce += 1
        else:
            stats.fused_mm_reduce_scatter += 1

    if stats.total_fused > 0:
        graph.lint()
        if hasattr(gm, "recompile"):
            gm.recompile()
    return stats


__all__ = [
    "DeviceCommContext",
    "FuseDeviceCommStats",
    "SymmetricBuffer",
    "emit_triton_fused_mm_put_source",
    "emit_triton_put_signal_source",
    "fuse_compute_and_device_comm",
    "fused_mm_all_reduce",
    "fused_mm_reduce_scatter",
    "is_triton_device_comm_available",
]
