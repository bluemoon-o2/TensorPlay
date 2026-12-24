# Copyright 2026 TensorPlay Authors
# SPDX-License-Identifier: Apache-2.0
"""Non-causal spatial and geometric domain parallelism primitives.

Designed for continuous physical fields, unstructured meshes, million-scale
point clouds, and multi-dimensional structured PDE grids where activations are
sharded across spatial points or grid subdomains rather than causal text
sequences:

* :func:`local_domain_bounds` / :func:`shard_domain` / :func:`gather_domain`
  partition arbitrary point counts (including counts not divisible by world
  size) along a spatial axis with differentiable scatter/gather semantics.
* :func:`domain_parallel_reduce_slices` performs exact FP32-accumulated
  all-reduce over compact latent physics slices ``(slice_num, slice_den)`` so
  each rank keeps its local mesh/point shard without materializing global
  point-level activations.
* :func:`halo_exchange` exchanges spatial boundary strips (zero, periodic, or
  replicate boundary conditions) between neighboring subdomain ranks with
  differentiable reverse-halo gradient accumulation.
"""

from __future__ import annotations

import tensorplay as tp
from tensorplay.autograd.function import Function

from .tensor_parallel import (
    _dist,
    _group_rank,
    _group_size,
    _sequence_dim,
)

__all__ = [
    "domain_parallel_reduce_slices",
    "gather_domain",
    "halo_exchange",
    "local_domain_bounds",
    "shard_domain",
]


def _bounds_for_rank(rank: int, world: int, full_size: int) -> tuple[int, int]:
    if full_size < 0:
        raise ValueError(f"full_size must be non-negative, got {full_size}")
    base = full_size // world
    rem = full_size % world
    start = rank * base + min(rank, rem)
    length = base + (1 if rank < rem else 0)
    return start, start + length


def local_domain_bounds(group, full_points: int) -> tuple[int, int]:
    """Return the half-open ``[start, end)`` spatial range owned by this rank.

    Unlike causal sequence splitting, unstructured meshes rarely have vertex
    counts divisible by world size; remainder points are distributed evenly
    across the first ``full_points % world`` ranks.
    """
    world = _group_size(group)
    rank = _group_rank(group)
    return _bounds_for_rank(rank, world, int(full_points))


def _all_gather_variable_dim(tensor: tp.Tensor, group, dim: int, global_size: int | None):
    world = _group_size(group)
    if world == 1:
        return tensor
    moved = tensor.movedim(dim, 0).contiguous()
    local_len = int(moved.shape[0])
    if global_size is not None:
        max_len = (int(global_size) + world - 1) // world
        lengths = [
            _bounds_for_rank(r, world, int(global_size))[1]
            - _bounds_for_rank(r, world, int(global_size))[0]
            for r in range(world)
        ]
    else:
        len_t = tp.tensor([local_len], dtype=tp.int64, device=moved.device)
        len_parts = [tp.empty_like(len_t) for _ in range(world)]
        _dist().all_gather(len_parts, len_t, group=group)
        lengths = [int(p.item()) for p in len_parts]
        max_len = max(lengths) if lengths else 0

    if local_len < max_len:
        pad_shape = (max_len - local_len, *moved.shape[1:])
        padded = tp.cat((moved, tp.zeros(pad_shape, dtype=moved.dtype, device=moved.device)), dim=0)
    else:
        padded = moved

    parts = [tp.empty_like(padded) for _ in range(world)]
    _dist().all_gather(parts, padded.contiguous(), group=group)
    trimmed = [parts[r].narrow(0, 0, lengths[r]) for r in range(world) if lengths[r] > 0]
    if not trimmed:
        return moved.narrow(0, 0, 0).movedim(0, dim)
    return tp.cat(trimmed, dim=0).movedim(0, dim)


class _ShardDomain(Function):
    """Slice a replicated spatial tensor to this rank's shard; backward gathers."""

    @staticmethod
    def forward(ctx, tensor, group, dim):
        axis = _sequence_dim(dim, tensor.dim())
        full_size = int(tensor.shape[axis])
        start, end = local_domain_bounds(group, full_size)
        ctx.group = group
        ctx.dim = axis
        ctx.full_size = full_size
        return tensor.narrow(axis, start, end - start).contiguous()

    @staticmethod
    def backward(ctx, grad):
        if _group_size(ctx.group) == 1:
            return grad, None, None
        full_grad = _all_gather_variable_dim(grad, ctx.group, ctx.dim, ctx.full_size)
        return full_grad, None, None


class _GatherDomain(Function):
    """Gather spatial shards across the domain group; backward routes local slice."""

    @staticmethod
    def forward(ctx, tensor, group, dim, global_size):
        axis = _sequence_dim(dim, tensor.dim())
        world = _group_size(group)
        ctx.group = group
        ctx.dim = axis
        ctx.world = world
        ctx.local_len = int(tensor.shape[axis])
        if world == 1:
            ctx.start = 0
            return tensor
        if global_size is not None:
            start, _ = local_domain_bounds(group, int(global_size))
            ctx.start = start
            return _all_gather_variable_dim(tensor, group, axis, int(global_size))
        len_t = tp.tensor([ctx.local_len], dtype=tp.int64, device=tensor.device)
        len_parts = [tp.empty_like(len_t) for _ in range(world)]
        _dist().all_gather(len_parts, len_t, group=group)
        lengths = [int(p.item()) for p in len_parts]
        rank = _group_rank(group)
        ctx.start = sum(lengths[:rank])
        return _all_gather_variable_dim(tensor, group, axis, sum(lengths))

    @staticmethod
    def backward(ctx, grad):
        if ctx.world == 1:
            return grad, None, None, None
        # Each rank consumes the gathered tensor; sum gradients across ranks
        # before taking this rank's owned spatial slice.
        grad_sum = grad.clone()
        _dist().all_reduce(grad_sum, op=_dist().ReduceOp.SUM, group=ctx.group)
        return grad_sum.narrow(ctx.dim, ctx.start, ctx.local_len), None, None, None


def shard_domain(tensor: tp.Tensor, group=None, *, dim: int = 1) -> tp.Tensor:
    """Partition ``tensor`` along spatial axis ``dim`` across ``group``."""
    return _ShardDomain.apply(tensor, group, int(dim))


def gather_domain(
    tensor: tp.Tensor,
    group=None,
    *,
    dim: int = 1,
    global_size: int | None = None,
) -> tp.Tensor:
    """Gather spatial shards along ``dim`` across ``group``."""
    return _GatherDomain.apply(tensor, group, int(dim), global_size)


class _AllReduceSumSym(Function):
    """Symmetric all-reduce sum in both forward and backward.

    When every rank aggregates local spatial contributions into a shared global
    representation (such as global physics-slice tokens) and then uses that
    shared representation to produce its local spatial output:

        S_global = sum_r S_r,   L = sum_r L_r(S_global)
        dL / dS_k = sum_r (dL_r / dS_global)

    Both forward and backward therefore perform an all-reduce SUM across the
    domain-parallel group.
    """

    @staticmethod
    def forward(ctx, tensor, group):
        ctx.group = group
        if _group_size(group) == 1:
            return tensor
        out = tensor.clone()
        _dist().all_reduce(out, op=_dist().ReduceOp.SUM, group=group)
        return out

    @staticmethod
    def backward(ctx, grad):
        if _group_size(ctx.group) == 1:
            return grad, None
        out = grad.clone()
        _dist().all_reduce(out, op=_dist().ReduceOp.SUM, group=ctx.group)
        return out, None


def domain_parallel_reduce_slices(
    slice_num: tp.Tensor,
    slice_den: tp.Tensor,
    group=None,
    *,
    fp32_reduce: bool = True,
) -> tuple[tp.Tensor, tp.Tensor]:
    """Differentiably reduce local physics-slice numerators and denominators.

    Args:
        slice_num: Local weighted feature sums, shape ``[B, H, M, D]``.
        slice_den: Local slice weight sums, shape ``[B, H, M, 1]`` or ``[B, H, M]``.
        group: Optional domain-parallel process group.
        fp32_reduce: Promote lower-precision inputs (fp16/bf16) to float32
            during reduction to preserve scientific accumulation accuracy.

    Returns:
        ``(global_slice_num, global_slice_den)`` with full autograd support.
    """
    orig_dtype = slice_num.dtype
    promote = fp32_reduce and orig_dtype in (tp.float16, tp.bfloat16)
    num_in = slice_num.float() if promote else slice_num
    den_in = slice_den.float() if promote else slice_den
    num_out = _AllReduceSumSym.apply(num_in, group)
    den_out = _AllReduceSumSym.apply(den_in, group)
    return num_out, den_out


def _boundary_pad_1d(tensor: tp.Tensor, halo: int, dim: int, pad_mode: str) -> tuple[tp.Tensor, tp.Tensor]:
    length = int(tensor.shape[dim])
    if halo > length:
        raise ValueError(f"halo_width ({halo}) cannot exceed local axis length ({length})")
    if pad_mode == "zero":
        pad_shape = list(tensor.shape)
        pad_shape[dim] = halo
        z = tp.zeros(pad_shape, dtype=tensor.dtype, device=tensor.device)
        return z, z.clone()
    if pad_mode == "periodic":
        left = tensor.narrow(dim, length - halo, halo)
        right = tensor.narrow(dim, 0, halo)
        return left, right
    if pad_mode == "replicate":
        left_edge = tensor.narrow(dim, 0, 1).expand(
            *[halo if i == dim else s for i, s in enumerate(tensor.shape)]
        )
        right_edge = tensor.narrow(dim, length - 1, 1).expand(
            *[halo if i == dim else s for i, s in enumerate(tensor.shape)]
        )
        return left_edge.contiguous(), right_edge.contiguous()
    raise ValueError(
        f"unsupported pad_mode {pad_mode!r}; expected 'zero', 'periodic', or 'replicate'"
    )


class _HaloExchange(Function):
    """Differentiable halo exchange along one spatial dimension."""

    @staticmethod
    def forward(ctx, tensor, halo_width, group, dim, pad_mode):
        axis = _sequence_dim(dim, tensor.dim())
        world = _group_size(group)
        rank = _group_rank(group)
        length = int(tensor.shape[axis])
        if halo_width < 0:
            raise ValueError(f"halo_width must be >= 0, got {halo_width}")
        if halo_width == 0:
            ctx.halo_width = 0
            return tensor
        if halo_width > length:
            raise ValueError(f"halo_width ({halo_width}) > local axis length ({length})")

        ctx.halo_width = halo_width
        ctx.group = group
        ctx.dim = axis
        ctx.world = world
        ctx.rank = rank
        ctx.length = length
        ctx.pad_mode = pad_mode

        if world == 1:
            left_halo, right_halo = _boundary_pad_1d(tensor, halo_width, axis, pad_mode)
            return tp.cat((left_halo, tensor, right_halo), dim=axis)

        # Multi-rank halo exchange via all-gather of boundary strips (portable across
        # every process group backend without requiring point-to-point P2P support).
        left_strip = tensor.narrow(axis, 0, halo_width).contiguous()
        right_strip = tensor.narrow(axis, length - halo_width, halo_width).contiguous()
        all_left = [tp.empty_like(left_strip) for _ in range(world)]
        all_right = [tp.empty_like(right_strip) for _ in range(world)]
        _dist().all_gather(all_left, left_strip, group=group)
        _dist().all_gather(all_right, right_strip, group=group)

        if rank > 0:
            left_halo = all_right[rank - 1]
        elif pad_mode == "periodic":
            left_halo = all_right[world - 1]
        else:
            left_halo, _ = _boundary_pad_1d(tensor, halo_width, axis, pad_mode)

        if rank < world - 1:
            right_halo = all_left[rank + 1]
        elif pad_mode == "periodic":
            right_halo = all_left[0]
        else:
            _, right_halo = _boundary_pad_1d(tensor, halo_width, axis, pad_mode)

        return tp.cat((left_halo, tensor, right_halo), dim=axis)

    @staticmethod
    def backward(ctx, grad):
        halo = ctx.halo_width
        if halo == 0:
            return grad, None, None, None, None
        axis = ctx.dim
        length = ctx.length
        pad_mode = ctx.pad_mode

        grad_left = grad.narrow(axis, 0, halo)
        grad_mid = grad.narrow(axis, halo, length).clone()
        grad_right = grad.narrow(axis, halo + length, halo)

        if ctx.world == 1:
            if pad_mode == "periodic":
                grad_mid.narrow(axis, length - halo, halo).add_(grad_left)
                grad_mid.narrow(axis, 0, halo).add_(grad_right)
            elif pad_mode == "replicate":
                grad_mid.narrow(axis, 0, 1).add_(grad_left.sum(dim=axis, keepdim=True))
                grad_mid.narrow(axis, length - 1, 1).add_(grad_right.sum(dim=axis, keepdim=True))
            return grad_mid, None, None, None, None

        world = ctx.world
        rank = ctx.rank
        all_g_left = [tp.empty_like(grad_left.contiguous()) for _ in range(world)]
        all_g_right = [tp.empty_like(grad_right.contiguous()) for _ in range(world)]
        _dist().all_gather(all_g_left, grad_left.contiguous(), group=ctx.group)
        _dist().all_gather(all_g_right, grad_right.contiguous(), group=ctx.group)

        # Rank r's right boundary was sent as left_halo of rank r+1 (or rank 0 if periodic).
        if rank < world - 1:
            grad_mid.narrow(axis, length - halo, halo).add_(all_g_left[rank + 1])
        elif pad_mode == "periodic":
            grad_mid.narrow(axis, length - halo, halo).add_(all_g_left[0])
        elif pad_mode == "replicate":
            grad_mid.narrow(axis, length - 1, 1).add_(grad_right.sum(dim=axis, keepdim=True))

        # Rank r's left boundary was sent as right_halo of rank r-1 (or rank world-1 if periodic).
        if rank > 0:
            grad_mid.narrow(axis, 0, halo).add_(all_g_right[rank - 1])
        elif pad_mode == "periodic":
            grad_mid.narrow(axis, 0, halo).add_(all_g_right[world - 1])
        elif pad_mode == "replicate":
            grad_mid.narrow(axis, 0, 1).add_(grad_left.sum(dim=axis, keepdim=True))

        return grad_mid, None, None, None, None


def halo_exchange(
    tensor: tp.Tensor,
    halo_width: int,
    group=None,
    *,
    dim: int = 2,
    pad_mode: str = "zero",
) -> tp.Tensor:
    """Exchange ``halo_width`` spatial boundary cells along ``dim`` across ``group``.

    Supports ``pad_mode`` in ``{"zero", "periodic", "replicate"}`` for external
    domain boundaries, and exchanges interior strips between adjacent ranks
    with exact reverse-halo gradient accumulation in backward.
    """
    return _HaloExchange.apply(tensor, int(halo_width), group, int(dim), str(pad_mode))
