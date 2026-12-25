from __future__ import annotations

import tensorplay as tp

__all__ = ["reduce_partials_first_dim_kernel"]

try:
    import triton
    import triton.language as tl

    _HAS_TRITON = True
except ImportError:
    triton = None  # type: ignore[assignment]
    tl = None  # type: ignore[assignment]
    _HAS_TRITON = False


if _HAS_TRITON:

    @triton.jit
    def _reduce_partials_first_dim_triton_kernel(
        partials_ptr,
        out_ptr,
        shard_elems,
        group_size: tl.constexpr,
        do_avg: tl.constexpr,
        BLOCK: tl.constexpr,
    ):
        offsets = (
            tl.program_id(0).to(tl.int64) * BLOCK
            + tl.arange(0, BLOCK).to(tl.int64)
        )
        shard_elems_i64 = tl.cast(shard_elems, tl.int64)
        mask = offsets < shard_elems_i64
        acc = tl.zeros((BLOCK,), tl.float32)
        for rank in tl.static_range(0, group_size):
            vals = tl.load(
                partials_ptr + rank * shard_elems_i64 + offsets,
                mask=mask,
                other=0.0,
            )
            acc += vals.to(tl.float32)
        if do_avg:
            acc /= group_size
        # Accumulate in fp32 and round once when storing to the output dtype.
        tl.store(out_ptr + offsets, acc.to(out_ptr.dtype.element_ty), mask=mask)


_TRITON_SUPPORTED_DTYPES = (tp.float16, tp.bfloat16, tp.float32)


def reduce_partials_first_dim_kernel(
    partials: tp.Tensor,
    output: tp.Tensor,
    group_size: int,
    average: bool = False,
) -> tp.Tensor:
    """Reduce the leading peer dimension into a preallocated output tensor.

    Uses a fused Triton kernel on CUDA devices when Triton is available,
    accumulating in fp32 and rounding once on store, with a tensor fallback
    on CPU or unsupported dtypes.
    """
    group_size = int(group_size)
    if group_size <= 0:
        raise ValueError("group_size must be positive")
    if partials.dim() < 1 or int(partials.shape[0]) != group_size:
        raise ValueError(
            f"partials leading dimension must match group_size ({group_size}), "
            f"got shape {tuple(partials.shape)}"
        )
    if tuple(output.shape) != tuple(partials.shape[1:]):
        raise ValueError(
            f"output shape {tuple(output.shape)} must match "
            f"partials.shape[1:] {tuple(partials.shape[1:])}"
        )

    shard_elems = int(output.numel())
    if (
        _HAS_TRITON
        and shard_elems > 0
        and partials.device.type == "cuda"
        and output.device.type == "cuda"
        and partials.dtype in _TRITON_SUPPORTED_DTYPES
        and output.dtype in _TRITON_SUPPORTED_DTYPES
    ):
        src = partials.contiguous()
        dst = output if output.is_contiguous() else tp.empty_like(output)
        block = 1024
        grid = (triton.cdiv(shard_elems, block),)
        _reduce_partials_first_dim_triton_kernel[grid](
            src,
            dst,
            shard_elems,
            group_size,
            bool(average),
            BLOCK=block,
        )
        if dst is not output:
            output.copy_(dst)
        return output

    if partials.dtype in (tp.float16, tp.bfloat16) or output.dtype in (
        tp.float16,
        tp.bfloat16,
    ):
        reduced = partials.to(tp.float32).sum(dim=0)
        if average:
            reduced = reduced / group_size
        reduced = reduced.to(output.dtype)
    else:
        reduced = partials.sum(dim=0)
        if average:
            reduced = reduced / group_size
        if reduced.dtype != output.dtype:
            reduced = reduced.to(output.dtype)
    output.copy_(reduced)
    return output
