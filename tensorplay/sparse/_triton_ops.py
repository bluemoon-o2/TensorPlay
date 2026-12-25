"""Block-sparse matrix operations with Triton GPU kernels and dense fallbacks."""

from __future__ import annotations

import itertools
import math
import weakref
from typing import Any

import tensorplay

from ._triton_ops_meta import _get_device_name, get_meta

try:
    import triton
    import triton.language as tl

    _HAS_TRITON = True
except ImportError:
    triton = None  # type: ignore[assignment]
    tl = None  # type: ignore[assignment]
    _HAS_TRITON = False

# Launch counters exposed for diagnostics and testing.
_TRITON_BSR_MM_LAUNCHES = 0
_TRITON_BSR_SAMPLED_ADDMM_LAUNCHES = 0

__all__ = [
    "TensorAsKey",
    "as1Dbatch",
    "broadcast_batch_dims",
    "broadcast_batch_dims_bsr",
    "bsr_dense_addmm",
    "bsr_dense_addmm_meta",
    "bsr_dense_mm",
    "bsr_scatter_mm",
    "bsr_scatter_mm_indices_data",
    "check",
    "check_blocksize",
    "check_bsr_layout",
    "check_device",
    "check_dtype",
    "check_mm_compatible_shapes",
    "grid_partitioner",
    "has_triton",
    "launch_kernel",
    "make_triton_contiguous",
    "multidim_slicer",
    "prepare_inputs",
    "ptr_stride_extractor",
    "sampled_addmm",
    "scatter_mm",
    "scatter_mm_meta",
    "slicer",
    "tile_to_blocksize",
]


def has_triton() -> bool:
    return _HAS_TRITON


def _is_power_of_two(value: int) -> bool:
    return value > 0 and (value & (value - 1)) == 0


def _next_power_of_two(value: int) -> int:
    if value <= 1:
        return 1
    return 1 << (value - 1).bit_length()


def check(condition: Any, message: str) -> None:
    if not condition:
        raise ValueError(message)


def check_bsr_layout(function_name: str, value: Any) -> None:
    check(
        getattr(value, "layout", None) == tensorplay.sparse_bsr,
        f"{function_name}(): only BSR sparse format is supported for the sparse argument.",
    )


def check_device(function_name: str, value: Any, device: Any) -> None:
    check(
        getattr(value, "device", None) == device,
        f"{function_name}(): inputs must share one device.",
    )


def check_mm_compatible_shapes(function_name: str, left: Any, right: Any) -> None:
    check(
        getattr(left, "ndim", len(getattr(left, "shape", ()))) >= 2,
        f"{function_name}(): left input must be at least 2-D.",
    )
    check(
        getattr(right, "ndim", len(getattr(right, "shape", ()))) >= 2,
        f"{function_name}(): right input must be at least 2-D.",
    )
    check(
        left.shape[-1] == right.shape[-2],
        f"{function_name}(): matrix dimensions are incompatible ({left.shape[-1]} vs {right.shape[-2]}).",
    )


def check_dtype(function_name: str, value: Any, dtype: Any, *additional_dtypes: Any) -> None:
    allowed = (dtype,)
    for item in additional_dtypes:
        if isinstance(item, (tuple, list, set)):
            allowed = allowed + tuple(item)
        else:
            allowed = allowed + (item,)
    check(
        getattr(value, "dtype", None) in allowed,
        f"{function_name}(): received unsupported dtype {getattr(value, 'dtype', None)}.",
    )


def check_blocksize(function_name: str, blocksize: tuple[int, int]) -> None:
    if len(blocksize) != 2:
        raise ValueError(f"{function_name}(): blocksize must have two entries.")
    check(
        all(value >= 16 and _is_power_of_two(value) for value in blocksize),
        f"{function_name}(): blocksize {blocksize} must be at least 16 and a power of two.",
    )


def make_triton_contiguous(value: Any) -> Any:
    strides = getattr(value, "stride", lambda: ())()
    return value.contiguous() if strides and min(strides) > 1 else value


def _broadcast_shapes(*shapes: tuple[int, ...]) -> tuple[int, ...]:
    max_rank = max((len(s) for s in shapes), default=0)
    result: list[int] = []
    padded = [(1,) * (max_rank - len(s)) + tuple(s) for s in shapes]
    for dims in zip(*padded):
        non_one = {d for d in dims if d != 1}
        if len(non_one) > 1:
            raise ValueError(f"shapes {shapes} are not broadcastable")
        result.append(next(iter(non_one), 1))
    return tuple(result)


def broadcast_batch_dims(function_name: str, *values: Any) -> tuple[int, ...]:
    try:
        return _broadcast_shapes(*(tuple(value.shape[:-2]) for value in values))
    except ValueError as err:
        raise ValueError(
            f"{function_name}(): batch dimensions are not broadcastable."
        ) from err


def slicer(dim: int, slice_range: slice, *values: Any):
    for value in values:
        slices = [slice(None)] * value.ndim
        slices[dim] = slice_range
        yield value[tuple(slices)]


def multidim_slicer(dims: tuple[int | None, ...], slices: tuple[slice, ...], *values: Any):
    for value in values:
        index = [slice(None)] * value.ndim
        for dim, current_slice in zip(dims, slices):
            if dim is not None:
                index[dim] = current_slice
        yield value[tuple(index)]


def ptr_stride_extractor(*values: Any):
    for value in values:
        yield value
        yield from getattr(value, "stride", lambda: ())()


def grid_partitioner(
    full_grid: tuple[int, ...],
    grid_blocks: tuple[int, ...],
    tensor_dims_map: dict[Any, Any],
):
    if not 0 <= len(full_grid) <= 3 or not 0 <= len(grid_blocks) <= 3:
        raise ValueError("grid dimensions must contain at most three entries")
    if len(full_grid) != len(grid_blocks):
        raise ValueError("full_grid and grid_blocks must have the same rank")
    ranges = [range(0, full, max(1, block)) for full, block in zip(full_grid, grid_blocks)]
    for point in itertools.product(*ranges):
        sizes = [
            min(full - start, block)
            for full, start, block in zip(full_grid, point, grid_blocks)
        ]
        slices = tuple(slice(start, start + size) for start, size in zip(point, sizes))
        sliced_tensors = (
            next(multidim_slicer(tensor_dims, slices, tensor))
            for tensor, tensor_dims in tensor_dims_map.items()
        )
        yield tuple(reversed(sizes)), *sliced_tensors


def launch_kernel(
    kernel: Any,
    tensor_dims_map: dict[Any, Any],
    full_grid: tuple[int, ...],
    grid_blocks: tuple[int, ...] | None = None,
) -> None:
    blocks = grid_blocks or tuple(max(1, value) for value in full_grid)
    for grid, *values in grid_partitioner(full_grid, blocks, tensor_dims_map):
        kernel(grid, *values)


def _broadcast_and_flatten_batch(
    tensor: Any, batch_dims: tuple[int, ...], trailing_shape: tuple[int, ...]
) -> Any:
    target = batch_dims + trailing_shape
    if tuple(tensor.shape) != target:
        tensor = tensor.expand(*target)
    batch_size = math.prod(batch_dims) if batch_dims else 1
    if len(batch_dims) == 1:
        return tensor
    # Multi-axis batch dimensions must be contiguous across batch axes to flatten safely.
    if not tensor.is_contiguous():
        tensor = tensor.contiguous()
    return tensor.reshape((batch_size, *trailing_shape))


def prepare_inputs(bsr: Any, *dense_values: Any) -> tuple[Any, ...]:
    """Broadcast batch dimensions of a BSR tensor and dense operands into a 1-D batch."""
    crow_indices = bsr.crow_indices().unsqueeze(0)
    col_indices = bsr.col_indices().unsqueeze(0)
    values = make_triton_contiguous(bsr.values().unsqueeze(0))
    dense_list = [make_triton_contiguous(t.unsqueeze(0)) for t in dense_values]

    batch_dims = _broadcast_shapes(
        tuple(values.shape[:-3]), *(tuple(t.shape[:-2]) for t in dense_list)
    )

    crow_indices = _broadcast_and_flatten_batch(
        crow_indices, batch_dims, (crow_indices.shape[-1],)
    )
    col_indices = _broadcast_and_flatten_batch(
        col_indices, batch_dims, (col_indices.shape[-1],)
    )
    values = _broadcast_and_flatten_batch(values, batch_dims, tuple(values.shape[-3:]))
    dense_out = [
        _broadcast_and_flatten_batch(t, batch_dims, tuple(t.shape[-2:]))
        for t in dense_list
    ]
    return (crow_indices, col_indices, values, *dense_out)


def broadcast_batch_dims_bsr(function_name: str, bsr: Any, *values: Any) -> Any:
    """Broadcast BSR batch dimensions against dense/sparse operands."""
    batch_shape = broadcast_batch_dims(function_name, bsr, *values)
    bsr_batch = tuple(bsr.shape[:-2])
    if batch_shape == bsr_batch:
        return bsr
    crow = bsr.crow_indices().expand(*batch_shape, bsr.crow_indices().shape[-1]).contiguous()
    col = bsr.col_indices().expand(*batch_shape, bsr.col_indices().shape[-1]).contiguous()
    vals = bsr.values().expand(*batch_shape, *bsr.values().shape[-3:]).contiguous()
    size = batch_shape + tuple(bsr.shape[-2:])
    return tensorplay.sparse_bsr_tensor(crow, col, vals, size=size)


def tile_to_blocksize(value: Any, blocksize: tuple[int, int]) -> Any:
    *rest, rows, columns = value.shape
    if rows % blocksize[0] or columns % blocksize[1]:
        raise ValueError("tensor shape is not divisible by blocksize")
    return value.reshape(
        *rest, rows // blocksize[0], blocksize[0], columns // blocksize[1], blocksize[1]
    ).transpose(-3, -2)


def as1Dbatch(value: Any) -> Any:
    while value.ndim < 3:
        value = value.unsqueeze(0)
    if value.ndim > 3:
        value = value.flatten(0, value.ndim - 3)
    return value


def _can_use_triton_bsr(bsr: Any, *dense_tensors: Any) -> bool:
    if not _HAS_TRITON:
        return False
    if getattr(bsr, "layout", None) != tensorplay.sparse_bsr:
        return False
    if getattr(bsr.device, "type", None) != "cuda":
        return False
    if getattr(bsr, "dense_dim", lambda: 0)() != 0:
        return False
    supported_dtypes = (tensorplay.float16, tensorplay.bfloat16, tensorplay.float32)
    if bsr.dtype not in supported_dtypes:
        return False
    vals_shape = tuple(bsr.values().shape)
    if len(vals_shape) < 3:
        return False
    bm, bk = vals_shape[-2], vals_shape[-1]
    if not (bm >= 16 and bk >= 16 and _is_power_of_two(bm) and _is_power_of_two(bk)):
        return False
    for t in dense_tensors:
        if t is None:
            continue
        if getattr(t.device, "type", None) != "cuda" or t.device != bsr.device:
            return False
        if t.dtype != bsr.dtype:
            return False
    return True


def _bsr_to_dense_generic(bsr: Any) -> Any:
    """Materialize a BSR tensor to dense without relying on CUDA BSR to_dense."""
    if bsr.device.type == "cpu":
        return bsr.to_dense()
    batch_shape = tuple(bsr.shape[:-2])
    m, k = bsr.shape[-2], bsr.shape[-1]
    vals = bsr.values()
    bm, bk = vals.shape[-2], vals.shape[-1]
    batch_count = math.prod(batch_shape) if batch_shape else 1
    crow = bsr.crow_indices().reshape(batch_count, -1).to("cpu")
    col = bsr.col_indices().reshape(batch_count, -1).to("cpu")
    vals_3d = vals.reshape(batch_count, -1, bm, bk)
    out = tensorplay.zeros((batch_count, m, k), dtype=bsr.dtype, device=bsr.device)
    n_block_rows = m // bm
    for b in range(batch_count):
        crow_list = crow[b].tolist()
        col_list = col[b].tolist()
        for r in range(n_block_rows):
            start, end = int(crow_list[r]), int(crow_list[r + 1])
            r0 = r * bm
            for p in range(start, end):
                c0 = int(col_list[p]) * bk
                out[b, r0 : r0 + bm, c0 : c0 + bk] = vals_3d[b, p]
    return out.reshape(*batch_shape, m, k)


def _bsr_sampled_addmm_fallback(
    out: Any, mat1: Any, mat2: Any, beta: float, alpha: float
) -> Any:
    """Block-wise sampled addmm fallback without materializing a dense M x N matrix."""
    crow, col, values, m1, m2 = prepare_inputs(out, mat1, mat2)
    batch_count = values.shape[0]
    bm, bn = values.shape[-2], values.shape[-1]
    n_block_rows = crow.shape[-1] - 1
    crow_cpu = crow.to("cpu")
    col_cpu = col.to("cpu")
    out_vals = values.clone()
    for b in range(batch_count):
        crow_list = crow_cpu[b].tolist()
        col_list = col_cpu[b].tolist()
        for r in range(n_block_rows):
            start, end = int(crow_list[r]), int(crow_list[r + 1])
            if start == end:
                continue
            lhs_blk = m1[b, r * bm : (r + 1) * bm, :]
            for p in range(start, end):
                c = int(col_list[p])
                rhs_blk = m2[b, :, c * bn : (c + 1) * bn]
                prod = lhs_blk @ rhs_blk
                if beta == 0:
                    out_vals[b, p] = alpha * prod
                else:
                    out_vals[b, p] = beta * values[b, p] + alpha * prod
    out.values().copy_(out_vals.reshape(out.values().shape))
    return out


if _HAS_TRITON:

    @triton.jit
    def _bsr_dense_mm_kernel(
        # BSR values: (B, nnz, BM, BK)
        values_ptr,
        values_batch_stride,
        values_nnz_stride,
        values_row_stride,
        values_col_stride,
        # BSR crow_indices: (B, n_block_rows + 1)
        crow_ptr,
        crow_batch_stride,
        crow_stride,
        # BSR col_indices: (B, nnz)
        col_ptr,
        col_batch_stride,
        col_stride,
        # Dense RHS: (B, K, N)
        dense_ptr,
        dense_batch_stride,
        dense_row_stride,
        dense_col_stride,
        # Optional addend input: (B, M, N)
        input_ptr,
        input_batch_stride,
        input_row_stride,
        input_col_stride,
        # Optional left_alpha: (B, M)
        left_alpha_ptr,
        left_alpha_batch_stride,
        left_alpha_row_stride,
        # Optional right_alpha: (B, N)
        right_alpha_ptr,
        right_alpha_batch_stride,
        right_alpha_col_stride,
        # Dense output: (B, M, N)
        out_ptr,
        out_batch_stride,
        out_row_stride,
        out_col_stride,
        # Matrix N extent & scalars
        N,
        alpha,
        beta,
        # Compile-time constants
        BM: tl.constexpr,
        BK: tl.constexpr,
        BN: tl.constexpr,
        GROUP_SIZE_ROW: tl.constexpr,
        EVEN_N: tl.constexpr,
        ALPHA_IS_ONE: tl.constexpr,
        BETA_IS_NONZERO: tl.constexpr,
        BETA_IS_ONE: tl.constexpr,
        HAS_LEFT_ALPHA: tl.constexpr,
        HAS_RIGHT_ALPHA: tl.constexpr,
        ALLOW_TF32: tl.constexpr,
    ):
        row_block_pid = tl.program_id(axis=0)
        col_block_pid = tl.program_id(axis=1)
        batch_pid = tl.program_id(axis=2)
        n_block_rows = tl.num_programs(axis=0)
        n_block_cols = tl.num_programs(axis=1)

        row_block_pid, col_block_pid = tl.swizzle2d(
            row_block_pid, col_block_pid, n_block_rows, n_block_cols, GROUP_SIZE_ROW
        )

        crow_off_ptr = crow_ptr + crow_batch_stride * batch_pid + crow_stride * row_block_pid
        nnz_start = tl.load(crow_off_ptr)
        nnz_end = tl.load(crow_off_ptr + crow_stride)
        row_nnz = nnz_end - nnz_start

        rm = tl.arange(0, BM)
        rk = tl.arange(0, BK)
        rn = tl.arange(0, BN)

        row_offs = row_block_pid * BM + rm
        col_offs = col_block_pid * BN + rn
        col_mask = col_offs < N

        values_block_ptrs = (
            values_ptr
            + values_batch_stride * batch_pid
            + values_nnz_stride * nnz_start
            + values_row_stride * rm[:, None]
            + values_col_stride * rk[None, :]
        )
        col_idx_ptr = col_ptr + col_batch_stride * batch_pid + col_stride * nnz_start
        dense_base_ptrs = (
            dense_ptr
            + dense_batch_stride * batch_pid
            + dense_row_stride * rk[:, None]
            + dense_col_stride * col_offs[None, :]
        )

        acc = tl.zeros((BM, BN), dtype=tl.float32)

        for _ in range(row_nnz):
            val_blk = tl.load(values_block_ptrs)
            col_blk_idx = tl.load(col_idx_ptr)
            dense_ptrs = dense_base_ptrs + (col_blk_idx * BK) * dense_row_stride
            if EVEN_N:
                dense_blk = tl.load(dense_ptrs)
            else:
                dense_blk = tl.load(dense_ptrs, mask=col_mask[None, :], other=0.0)
            acc += tl.dot(val_blk, dense_blk, out_dtype=tl.float32, allow_tf32=ALLOW_TF32)
            values_block_ptrs += values_nnz_stride
            col_idx_ptr += col_stride

        if not ALPHA_IS_ONE:
            acc = acc * alpha

        if HAS_LEFT_ALPHA:
            la_ptrs = (
                left_alpha_ptr
                + left_alpha_batch_stride * batch_pid
                + left_alpha_row_stride * row_offs[:, None]
            )
            acc = acc * tl.load(la_ptrs).to(tl.float32)

        if HAS_RIGHT_ALPHA:
            ra_ptrs = (
                right_alpha_ptr
                + right_alpha_batch_stride * batch_pid
                + right_alpha_col_stride * col_offs[None, :]
            )
            if EVEN_N:
                acc = acc * tl.load(ra_ptrs).to(tl.float32)
            else:
                acc = acc * tl.load(ra_ptrs, mask=col_mask[None, :], other=1.0).to(tl.float32)

        if BETA_IS_NONZERO:
            inp_ptrs = (
                input_ptr
                + input_batch_stride * batch_pid
                + input_row_stride * row_offs[:, None]
                + input_col_stride * col_offs[None, :]
            )
            if EVEN_N:
                inp_blk = tl.load(inp_ptrs).to(tl.float32)
            else:
                inp_blk = tl.load(inp_ptrs, mask=col_mask[None, :], other=0.0).to(tl.float32)
            if BETA_IS_ONE:
                acc = acc + inp_blk
            else:
                acc = acc + beta * inp_blk

        out_ptrs = (
            out_ptr
            + out_batch_stride * batch_pid
            + out_row_stride * row_offs[:, None]
            + out_col_stride * col_offs[None, :]
        )
        if EVEN_N:
            tl.store(out_ptrs, acc.to(out_ptr.dtype.element_ty))
        else:
            tl.store(out_ptrs, acc.to(out_ptr.dtype.element_ty), mask=col_mask[None, :])

    @triton.jit
    def _bsr_sampled_addmm_kernel(
        # BSR values (updated in place): (B, nnz, BM, BN)
        values_ptr,
        values_batch_stride,
        values_nnz_stride,
        values_row_stride,
        values_col_stride,
        # BSR crow_indices: (B, n_block_rows + 1)
        crow_ptr,
        crow_batch_stride,
        crow_stride,
        # BSR col_indices: (B, nnz)
        col_ptr,
        col_batch_stride,
        col_stride,
        # mat1: (B, M, K)
        mat1_ptr,
        mat1_batch_stride,
        mat1_row_stride,
        mat1_col_stride,
        # mat2: (B, K, N)
        mat2_ptr,
        mat2_batch_stride,
        mat2_row_stride,
        mat2_col_stride,
        # Contraction extent & scalars
        K,
        alpha,
        beta,
        # Compile-time constants
        BM: tl.constexpr,
        BN: tl.constexpr,
        TILE_K: tl.constexpr,
        IS_BETA_ZERO: tl.constexpr,
        ALLOW_TF32: tl.constexpr,
    ):
        row_block_pid = tl.program_id(axis=0)
        batch_pid = tl.program_id(axis=1)

        crow_off_ptr = crow_ptr + crow_batch_stride * batch_pid + crow_stride * row_block_pid
        nnz_start = tl.load(crow_off_ptr)
        nnz_end = tl.load(crow_off_ptr + crow_stride)
        row_nnz = nnz_end - nnz_start
        if row_nnz == 0:
            return

        rm = tl.arange(0, BM)
        rn = tl.arange(0, BN)
        rk = tl.arange(0, TILE_K)

        values_block_ptrs = (
            values_ptr
            + values_batch_stride * batch_pid
            + values_nnz_stride * nnz_start
            + values_row_stride * rm[:, None]
            + values_col_stride * rn[None, :]
        )
        col_idx_ptr = col_ptr + col_batch_stride * batch_pid + col_stride * nnz_start

        mat1_row_base = (
            mat1_ptr
            + mat1_batch_stride * batch_pid
            + mat1_row_stride * (row_block_pid * BM + rm[:, None])
        )
        mat2_batch_base = mat2_ptr + mat2_batch_stride * batch_pid

        for _ in range(row_nnz):
            col_blk_idx = tl.load(col_idx_ptr)
            mat2_col_base = (
                mat2_batch_base
                + mat2_col_stride * (col_blk_idx * BN + rn[None, :])
            )
            acc = tl.zeros((BM, BN), dtype=tl.float32)

            for k_tile in range(0, K, TILE_K):
                k_offs = k_tile + rk
                k_mask = k_offs < K
                m1_blk = tl.load(
                    mat1_row_base + mat1_col_stride * k_offs[None, :],
                    mask=k_mask[None, :],
                    other=0.0,
                )
                m2_blk = tl.load(
                    mat2_col_base + mat2_row_stride * k_offs[:, None],
                    mask=k_mask[:, None],
                    other=0.0,
                )
                acc += tl.dot(m1_blk, m2_blk, out_dtype=tl.float32, allow_tf32=ALLOW_TF32)

            if IS_BETA_ZERO:
                acc = alpha * acc
            else:
                prev = tl.load(values_block_ptrs).to(tl.float32)
                acc = alpha * acc + beta * prev

            tl.store(values_block_ptrs, acc.to(values_ptr.dtype.element_ty))
            values_block_ptrs += values_nnz_stride
            col_idx_ptr += col_stride

else:
    _bsr_dense_mm_kernel = None
    _bsr_sampled_addmm_kernel = None


def _launch_triton_bsr_dense_addmm(
    input: Any,
    bsr: Any,
    dense: Any,
    *,
    beta: float = 1.0,
    alpha: float = 1.0,
    left_alpha: Any = None,
    right_alpha: Any = None,
    out: Any = None,
    meta: dict[str, Any] | None = None,
) -> Any:
    global _TRITON_BSR_MM_LAUNCHES
    f_name = "bsr_dense_addmm"
    m, k = bsr.shape[-2], bsr.shape[-1]
    n = dense.shape[-1]
    bm, bk = bsr.values().shape[-2], bsr.values().shape[-1]

    batch_dims = broadcast_batch_dims(f_name, bsr, dense)
    if beta != 0 and input is not None:
        batch_dims = _broadcast_shapes(batch_dims, tuple(input.shape[:-2]))

    if out is None:
        out = tensorplay.empty((*batch_dims, m, n), dtype=dense.dtype, device=dense.device)

    if bsr._nnz() == 0 or alpha == 0 or m == 0 or k == 0 or n == 0:
        if beta == 0:
            out.zero_()
        else:
            out.copy_(input.expand(*batch_dims, m, n))
            if beta != 1:
                out.mul_(beta)
        return out

    # Prepare optional addend / scaling tensors so pointer/stride extraction stays uniform.
    beta_is_nonzero = beta != 0
    if not beta_is_nonzero or input is None:
        input_eff = out
    else:
        input_eff = input.expand(*batch_dims, m, n)

    has_left_alpha = left_alpha is not None
    if has_left_alpha:
        la_eff = left_alpha.reshape(*batch_dims, m, 1).expand(*batch_dims, m, 1)
    else:
        la_eff = tensorplay.empty((*batch_dims, m, 1), dtype=dense.dtype, device=dense.device)

    has_right_alpha = right_alpha is not None
    if has_right_alpha:
        ra_eff = right_alpha.reshape(*batch_dims, 1, n).expand(*batch_dims, 1, n)
    else:
        ra_eff = tensorplay.empty((*batch_dims, 1, n), dtype=dense.dtype, device=dense.device)

    out_backup = out
    crow, col, vals, dense_b, input_b, la_b, ra_b, out_b = prepare_inputs(
        bsr, dense, input_eff, la_eff, ra_eff, out
    )

    batch_size = dense_b.shape[0]
    n_block_rows = m // bm

    # Choose power-of-two BN >= 16 (bounded by 64 for register pressure).
    if meta and "BN" in meta and _is_power_of_two(int(meta["BN"])) and int(meta["BN"]) >= 16:
        bn = int(meta["BN"])
    else:
        bn = max(16, min(64, _next_power_of_two(n)))
    n_block_cols = (n + bn - 1) // bn
    group_size_row = int((meta or {}).get("GROUP_SIZE_ROW", 4))
    num_warps = int((meta or {}).get("num_warps", 4))
    num_stages = int((meta or {}).get("num_stages", 2))
    allow_tf32 = dense.dtype in (tensorplay.float16, tensorplay.bfloat16)

    grid = (n_block_rows, n_block_cols, batch_size)
    _bsr_dense_mm_kernel[grid](
        vals,
        vals.stride(0),
        vals.stride(1),
        vals.stride(2),
        vals.stride(3),
        crow,
        crow.stride(0),
        crow.stride(1),
        col,
        col.stride(0),
        col.stride(1),
        dense_b,
        dense_b.stride(0),
        dense_b.stride(1),
        dense_b.stride(2),
        input_b,
        input_b.stride(0),
        input_b.stride(1),
        input_b.stride(2),
        la_b,
        la_b.stride(0),
        la_b.stride(1),
        ra_b,
        ra_b.stride(0),
        ra_b.stride(2),
        out_b,
        out_b.stride(0),
        out_b.stride(1),
        out_b.stride(2),
        n,
        float(alpha),
        float(beta),
        BM=bm,
        BK=bk,
        BN=bn,
        GROUP_SIZE_ROW=group_size_row,
        EVEN_N=(n % bn == 0),
        ALPHA_IS_ONE=(alpha == 1),
        BETA_IS_NONZERO=beta_is_nonzero,
        BETA_IS_ONE=(beta == 1),
        HAS_LEFT_ALPHA=has_left_alpha,
        HAS_RIGHT_ALPHA=has_right_alpha,
        ALLOW_TF32=allow_tf32,
        num_warps=num_warps,
        num_stages=num_stages,
    )
    _TRITON_BSR_MM_LAUNCHES += 1

    if out_b.data_ptr() != out_backup.data_ptr():
        out_backup.copy_(out_b.reshape(out_backup.shape))
    return out_backup


def sampled_addmm(
    input: Any,
    mat1: Any,
    mat2: Any,
    *,
    beta: float = 1.0,
    alpha: float = 1.0,
    out: Any = None,
    skip_checks: bool = False,
    max_grid: tuple[int | None, int | None, int | None] | None = None,
) -> Any:
    """Computes ``beta * input + alpha * (mat1 @ mat2)`` on BSR block coordinates."""
    global _TRITON_BSR_SAMPLED_ADDMM_LAUNCHES
    del max_grid
    f_name = "sampled_addmm"
    check_bsr_layout(f_name, input)
    input_bc = broadcast_batch_dims_bsr(f_name, input, mat1, mat2)

    if not skip_checks:
        check_device(f_name, mat1, input.device)
        check_device(f_name, mat2, input.device)
        check_mm_compatible_shapes(f_name, mat1, mat2)
        check(
            input_bc.shape[-2] == mat1.shape[-2] and input_bc.shape[-1] == mat2.shape[-1],
            f"{f_name}(): input shape {tuple(input_bc.shape)} does not match mat1 @ mat2.",
        )

    if out is None:
        out = tensorplay.sparse_bsr_tensor(
            input_bc.crow_indices().clone(),
            input_bc.col_indices().clone(),
            input_bc.values().to(mat1.dtype).clone(),
            size=tuple(input_bc.shape),
        )
    else:
        check_bsr_layout(f_name, out)
        out.values().copy_(input_bc.values().to(out.dtype))

    if out.numel() == 0 or out._nnz() == 0:
        return out

    k = mat1.shape[-1]
    if alpha == 0.0 or k == 0:
        out.values().mul_(beta)
        return out

    if not _can_use_triton_bsr(out, mat1, mat2):
        return _bsr_sampled_addmm_fallback(out, mat1, mat2, float(beta), float(alpha))

    out_backup = out
    crow, col, values, m1, m2 = prepare_inputs(out, mat1, mat2)
    bm, bn = values.shape[-2], values.shape[-1]
    batch_size = values.shape[0]
    n_block_rows = crow.shape[-1] - 1
    tile_k = max(16, min(64, _next_power_of_two(k)))
    allow_tf32 = out.dtype in (tensorplay.float16, tensorplay.bfloat16)

    grid = (n_block_rows, batch_size)
    _bsr_sampled_addmm_kernel[grid](
        values,
        values.stride(0),
        values.stride(1),
        values.stride(2),
        values.stride(3),
        crow,
        crow.stride(0),
        crow.stride(1),
        col,
        col.stride(0),
        col.stride(1),
        m1,
        m1.stride(0),
        m1.stride(1),
        m1.stride(2),
        m2,
        m2.stride(0),
        m2.stride(1),
        m2.stride(2),
        k,
        float(alpha),
        float(beta),
        BM=bm,
        BN=bn,
        TILE_K=tile_k,
        IS_BETA_ZERO=(beta == 0.0),
        ALLOW_TF32=allow_tf32,
        num_warps=4,
        num_stages=2,
    )
    _TRITON_BSR_SAMPLED_ADDMM_LAUNCHES += 1

    if values.data_ptr() != out_backup.values().data_ptr():
        out_backup.values().copy_(values.reshape(out_backup.values().shape))
    return out_backup


def scatter_mm(blocks: Any, others: Any, indices_data: Any, *, accumulators: Any = None) -> Any:
    if accumulators is None:
        return blocks @ others
    if not indices_data:
        return accumulators
    if indices_data[0] == "scatter_mm" and len(indices_data) >= 3:
        offsets, pairs = indices_data[1:3]
        for row in range(len(offsets) - 1):
            for index in range(int(offsets[row]), int(offsets[row + 1])):
                left, right = pairs[index]
                accumulators[row] = accumulators[row] + blocks[left] @ others[right]
        return accumulators
    return accumulators


def scatter_mm_meta(M: int, K: int, N: int, Ms: int, Ks: int, **kwargs: Any) -> dict[str, Any]:
    del K, kwargs
    if min(M, N, Ms, Ks) <= 0 or Ms > M:
        raise ValueError("matrix and block dimensions must be positive and compatible")
    return {
        "TILE_M": Ms,
        "TILE_N": min(N, 32),
        "GROUP_SIZE": 1,
        "num_stages": 1,
        "num_warps": 4,
        "SPLIT_N": max(1, N // max(Ms, 1)),
    }


def bsr_dense_addmm_meta(M: int, K: int, N: int, Ms: int, Ks: int, **kwargs: Any) -> dict[str, Any]:
    meta = get_meta("bsr_dense_addmm", (M, K, N, Ms, Ks), _get_device_name())
    if meta is not None:
        return dict(meta)
    return scatter_mm_meta(M, K, N, Ms, Ks, **kwargs)


class TensorAsKey:
    def __init__(self, value: Any) -> None:
        self._ref = weakref.ref(value)
        self.key = (
            getattr(value, "data_ptr", lambda: id(value))(),
            getattr(value, "storage_offset", lambda: 0)(),
            tuple(value.shape),
            tuple(getattr(value, "stride", lambda: ())()),
            getattr(value, "dtype", None),
        )

    def __hash__(self) -> int:
        return hash(self.key)

    def __eq__(self, other: Any) -> bool:
        return isinstance(other, TensorAsKey) and self.key == other.key

    @property
    def value(self) -> Any:
        value = self._ref()
        if value is None:
            raise ReferenceError("the keyed tensor was released")
        return value


def bsr_scatter_mm_indices_data(
    bsr: Any,
    other: Any,
    indices_format: str = "bsr_strided_mm_compressed",
    **meta_input: Any,
) -> tuple[Any, ...]:
    check_mm_compatible_shapes("bsr_scatter_mm", bsr, other)
    M, K = bsr.shape[-2:]
    N = other.shape[-1]
    meta = scatter_mm_meta(M, K, N, *bsr.values().shape[-2:], **meta_input)
    return (indices_format, meta)


def bsr_dense_mm(
    bsr: Any,
    dense: Any,
    *,
    out: Any = None,
    skip_checks: bool = False,
    max_grid: tuple[int | None, int | None, int | None] | None = None,
    meta: dict[str, Any] | None = None,
) -> Any:
    """Computes ``bsr @ dense`` using Triton on CUDA when eligible."""
    del max_grid
    if not skip_checks:
        check_bsr_layout("bsr_dense_mm", bsr)
        check_mm_compatible_shapes("bsr_dense_mm", bsr, dense)
    if _can_use_triton_bsr(bsr, dense):
        return _launch_triton_bsr_dense_addmm(
            out, bsr, dense, beta=0.0, alpha=1.0, out=out, meta=meta
        )
    dense_lhs = _bsr_to_dense_generic(bsr)
    result = dense_lhs @ dense
    if out is not None:
        out.copy_(result)
        return out
    return result


def bsr_scatter_mm(bsr: Any, other: Any, indices_data: Any = None, out: Any = None) -> Any:
    """Computes ``bsr @ other`` via Triton on CUDA or dense fallback."""
    meta = indices_data[-1] if isinstance(indices_data, tuple) and indices_data and isinstance(indices_data[-1], dict) else None
    if getattr(bsr, "layout", None) == tensorplay.sparse_bsr:
        return bsr_dense_mm(bsr, other, out=out, meta=meta)
    dense = bsr.to_dense() if hasattr(bsr, "to_dense") else bsr
    result = dense @ other
    if out is not None:
        out.copy_(result)
        return out
    return result


def _int_bsr_dense_addmm(input: Any, bsr: Any, dense: Any, **kwargs: Any) -> Any:
    return bsr_dense_addmm(input, bsr, dense, **kwargs)


def bsr_dense_addmm(
    input: Any,
    bsr: Any,
    dense: Any,
    *,
    beta: Any = 1,
    alpha: Any = 1,
    left_alpha: Any = None,
    right_alpha: Any = None,
    out: Any = None,
    meta: dict[str, Any] | None = None,
    **kwargs: Any,
) -> Any:
    """Computes ``beta * input + left_alpha * (alpha * (bsr @ dense)) * right_alpha``."""
    del kwargs
    if _can_use_triton_bsr(bsr, dense, input if beta != 0 else None, left_alpha, right_alpha):
        return _launch_triton_bsr_dense_addmm(
            input,
            bsr,
            dense,
            beta=float(beta),
            alpha=float(alpha),
            left_alpha=left_alpha,
            right_alpha=right_alpha,
            out=out,
            meta=meta,
        )
    result = bsr_scatter_mm(bsr, dense)
    if left_alpha is not None:
        result = result * left_alpha.reshape(*left_alpha.shape[:-1], -1, 1)
    if right_alpha is not None:
        result = result * right_alpha.reshape(*right_alpha.shape[:-1], 1, -1)
    if beta == 0:
        result = alpha * result
    else:
        result = alpha * result + beta * input
    if out is not None:
        out.copy_(result)
        return out
    return result
