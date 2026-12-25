"""Create typed tensor views into a preallocated or shared cross-bucket byte pool."""

from __future__ import annotations

import math
from typing import Any

import tensorplay as tp


def alloc_from_pool(
    pool: tp.Tensor,
    offset_bytes: int,
    dtype: tp.dtype,
    shape: Any,
    stride: Any,
) -> tp.Tensor:
    if pool.storage_offset() != 0:
        raise AssertionError("pool tensor must have a zero storage offset")
    return tp.empty(0, dtype=dtype, device=pool.device).set_(
        pool.untyped_storage(),
        int(offset_bytes) // dtype.itemsize,
        shape,
        stride,
    )


def alloc_shared_workspace(
    offset_bytes: int,
    shape: Any,
    stride: Any,
    dtype: tp.dtype,
    device: Any = "cuda",
    *,
    pool_key: str = "stax_shared_workspace",
) -> tp.Tensor:
    """Slice a typed view from a process-wide cross-bucket ``SharedScratchArena``.

    All compiled regions and shape buckets on the same device share one
    high-water byte slab instead of reserving independent per-bucket scratch
    allocations.  When warmup runs before CUDA Graph capture, the slab is
    already sized and capture/replay performs zero device allocations.
    """
    from ..memory_plan import align_up, get_shared_scratch_arena

    shape_tuple = tuple(int(s) for s in shape)
    stride_tuple = tuple(int(s) for s in stride)
    itemsize = int(dtype.itemsize)
    if any(s == 0 for s in shape_tuple):
        storage_elems = 0
    else:
        max_elem = sum((dim - 1) * st for dim, st in zip(shape_tuple, stride_tuple))
        storage_elems = max_elem + 1
    aligned_off = align_up(int(offset_bytes), max(256, itemsize))
    required_bytes = align_up(aligned_off + storage_elems * itemsize, 256)
    dev_str = str(device)
    arena = get_shared_scratch_arena(required_bytes, device=dev_str, pool_key=pool_key)
    arena.ensure_capacity(required_bytes)
    buf = arena._buffer
    raw_slice = buf[aligned_off : aligned_off + storage_elems * itemsize]
    typed = raw_slice.view(dtype)
    expected_contiguous_stride: list[int] = [1] * len(shape_tuple)
    for i in range(len(shape_tuple) - 2, -1, -1):
        expected_contiguous_stride[i] = expected_contiguous_stride[i + 1] * max(
            1, shape_tuple[i + 1]
        )
    if tuple(expected_contiguous_stride) == stride_tuple or storage_elems == 0:
        return typed.reshape(shape_tuple)
    return tp.as_strided(typed, shape_tuple, stride_tuple, 0)


def shared_workspace_pool_stats() -> dict[str, int]:
    """Return current high-water byte capacities of all active shared arenas."""
    from ..memory_plan import _ARENA_REGISTRY

    return {f"{dev}:{key}": arena.capacity_bytes for (dev, key), arena in _ARENA_REGISTRY.items()}


__all__ = [
    "alloc_from_pool",
    "alloc_shared_workspace",
    "shared_workspace_pool_stats",
]
