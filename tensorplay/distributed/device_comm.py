"""Layer-0 Device-Initiated Communication & Compute-Comm Fusion Primitives.

Provides symmetric heap / signal buffers, Triton GPU-initiated one-sided
``put + atomic signal`` and ``fused matmul + put + signal`` kernels on CUDA,
plus tile-pipelined ``fused_mm_all_reduce`` and ``fused_mm_reduce_scatter``
that overlap GEMM compute tiles with asynchronous collective communication
across CUDA, Apple Silicon MPS, and CPU backends.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Optional, Sequence

import tensorplay as tp
from tensorplay.distributed import distributed_core as _dc


def _try_import_triton():
    try:
        import triton
        import triton.language as tl

        return triton, tl
    except Exception:
        return None, None


_TRITON, _TL = _try_import_triton()
_TRITON_PUT_SIGNAL_KERNEL = None
_TRITON_FUSED_MM_PUT_KERNEL = None


def is_triton_device_comm_available() -> bool:
    """Return True when Triton GPU-initiated device-comm kernels can run."""
    return (
        _TRITON is not None
        and _TL is not None
        and hasattr(tp, "cuda")
        and tp.cuda.is_available()
    )


def _get_triton_put_signal_kernel():
    global _TRITON_PUT_SIGNAL_KERNEL
    if _TRITON_PUT_SIGNAL_KERNEL is not None:
        return _TRITON_PUT_SIGNAL_KERNEL
    if _TRITON is None or _TL is None:
        raise RuntimeError("Triton is required for GPU-initiated put+signal kernels")
    triton, tl = _TRITON, _TL

    @triton.jit
    def _tp_device_put_signal_kernel(
        src_ptr,
        dst_ptr,
        sig_ptr,
        n_elements,
        dst_offset,
        sig_idx,
        sig_val,
        BLOCK_SIZE: tl.constexpr,
    ):
        pid = tl.program_id(0)
        offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
        mask = offs < n_elements
        vals = tl.load(src_ptr + offs, mask=mask)
        # Global-coherence store ensures peer/NIC visibility without L1 caching.
        tl.store(dst_ptr + dst_offset + offs, vals, mask=mask, cache_modifier=".cg")
        # Last program atomically increments/sets the completion signal counter
        # after its tile stores are issued.
        if pid == tl.num_programs(0) - 1:
            tl.atomic_xchg(sig_ptr + sig_idx, sig_val)

    _TRITON_PUT_SIGNAL_KERNEL = _tp_device_put_signal_kernel
    return _TRITON_PUT_SIGNAL_KERNEL


def _get_triton_fused_mm_put_kernel():
    global _TRITON_FUSED_MM_PUT_KERNEL
    if _TRITON_FUSED_MM_PUT_KERNEL is not None:
        return _TRITON_FUSED_MM_PUT_KERNEL
    if _TRITON is None or _TL is None:
        raise RuntimeError("Triton is required for fused matmul+put kernels")
    triton, tl = _TRITON, _TL

    @triton.jit
    def _tp_fused_mm_put_signal_kernel(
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
        BLOCK_M: tl.constexpr,
        BLOCK_N: tl.constexpr,
        BLOCK_K: tl.constexpr,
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
            a_tile = tl.load(
                a_ptrs,
                mask=(offs_m[:, None] < M) & k_mask[None, :],
                other=0.0,
            )
            b_tile = tl.load(
                b_ptrs,
                mask=k_mask[:, None] & (offs_n[None, :] < N),
                other=0.0,
            )
            acc += tl.dot(a_tile, b_tile, input_precision="ieee")
            a_ptrs += BLOCK_K * stride_ak
            b_ptrs += BLOCK_K * stride_bk

        # Epilogue writes directly to the symmetric/peer destination buffer with
        # global-coherence modifier and atomically bumps the per-tile completion
        # signal counter on device without bouncing to the CPU host.
        d_ptrs = dst_ptr + offs_m[:, None] * stride_dm + offs_n[None, :] * stride_dn
        d_mask = (offs_m[:, None] < M) & (offs_n[None, :] < N)
        tl.store(d_ptrs, acc, mask=d_mask, cache_modifier=".cg")
        tl.atomic_add(sig_ptr + sig_idx, 1)

    _TRITON_FUSED_MM_PUT_KERNEL = _tp_fused_mm_put_signal_kernel
    return _TRITON_FUSED_MM_PUT_KERNEL


@dataclass
class DeviceCommStats:
    """Runtime telemetry for Layer-0 device-initiated and fused comm ops."""

    device_puts: int = 0
    fused_mm_puts: int = 0
    fused_mm_all_reduces: int = 0
    fused_mm_reduce_scatters: int = 0
    triton_launches: int = 0
    bytes_transferred: int = 0


class SymmetricBuffer:
    """Symmetric communication tensor paired with an atomic 64-bit signal slab.

    On RDMA/UCX ``hetero`` groups, optionally registers the underlying tensor
    buffer for zero-copy GPUDirect RDMA one-sided puts.
    """

    def __init__(
        self,
        shape: Sequence[int],
        *,
        dtype: Any = tp.float32,
        device: Any = "cpu",
        num_signals: int = 64,
        group: Any = None,
    ) -> None:
        self.tensor = tp.zeros(tuple(shape), dtype=dtype, device=device)
        self.signals = tp.zeros((int(num_signals),), dtype=tp.int32, device=device)
        self.group = group
        self.rdma_handle: int = 0
        self.rdma_desc: dict[str, Any] = {}
        if group is not None:
            try:
                from tensorplay.distributed.hetero import kv_register_buffer

                desc = kv_register_buffer(self.tensor, group=group)
                self.rdma_handle = int(desc.get("handle", 0))
                self.rdma_desc = desc
            except Exception:
                self.rdma_handle = 0

    def reset_signals(self) -> None:
        self.signals.zero_()

    def read_signal(self, signal_idx: int = 0) -> int:
        return int(self.signals[int(signal_idx)].item())

    def close(self) -> None:
        if self.rdma_handle != 0 and self.group is not None:
            try:
                from tensorplay.distributed.hetero import kv_deregister_buffer

                kv_deregister_buffer(self.rdma_handle, group=self.group)
            except Exception:
                pass
            self.rdma_handle = 0


class DeviceCommContext:
    """Manages symmetric buffers, dedicated overlap stream, and device-comm ops."""

    def __init__(self, group: Any = None, device: Any = None) -> None:
        self.group = group
        self.device = (
            tp.device(device)
            if device is not None
            else (
                tp.device(f"cuda:{tp.cuda.current_device()}")
                if hasattr(tp, "cuda") and tp.cuda.is_available()
                else tp.device("cpu")
            )
        )
        self.stats = DeviceCommStats()
        self._comm_stream: Any = None
        if self.device.type == "cuda" and hasattr(tp, "cuda") and tp.cuda.is_available():
            try:
                self._comm_stream = tp.cuda.Stream(device=self.device)
            except Exception:
                self._comm_stream = None

    def alloc_symmetric(
        self,
        shape: Sequence[int],
        *,
        dtype: Any = tp.float32,
        num_signals: int = 64,
    ) -> SymmetricBuffer:
        return SymmetricBuffer(
            shape,
            dtype=dtype,
            device=self.device,
            num_signals=num_signals,
            group=self.group,
        )

    def device_put_signal(
        self,
        src: tp.Tensor,
        dst_buf: SymmetricBuffer,
        *,
        dst_offset: int = 0,
        signal_idx: int = 0,
        signal_val: int = 1,
    ) -> None:
        """One-sided put from ``src`` into ``dst_buf`` with atomic release signal.

        Runs as a single GPU-initiated Triton kernel on CUDA when tensors live on
        CUDA, eliminating host round-trips between data movement and signaling.
        """
        src_c = src.contiguous()
        n_elems = int(src_c.numel())
        n_bytes = n_elems * src_c.element_size()
        if (
            src_c.device.type == "cuda"
            and dst_buf.tensor.device.type == "cuda"
            and is_triton_device_comm_available()
        ):
            kernel = _get_triton_put_signal_kernel()
            block = 1024
            grid = ((n_elems + block - 1) // block,)
            kernel[grid](
                src_c,
                dst_buf.tensor,
                dst_buf.signals,
                n_elems,
                int(dst_offset),
                int(signal_idx),
                int(signal_val),
                BLOCK_SIZE=block,
            )
            self.stats.triton_launches += 1
        else:
            dst_flat = dst_buf.tensor.reshape(-1)
            dst_flat[int(dst_offset) : int(dst_offset) + n_elems].copy_(
                src_c.reshape(-1)
            )
            dst_buf.signals[int(signal_idx)] = int(signal_val)
        self.stats.device_puts += 1
        self.stats.bytes_transferred += n_bytes

    def fused_matmul_put_signal(
        self,
        a: tp.Tensor,
        b: tp.Tensor,
        dst_buf: SymmetricBuffer,
        *,
        signal_idx: int = 0,
        block_m: int = 64,
        block_n: int = 64,
        block_k: int = 32,
    ) -> int:
        """Fused GEMM + direct symmetric-buffer epilogue store + atomic tile signal.

        Returns the expected completion signal count (``grid_m * grid_n``).
        """
        a_c = a.contiguous()
        b_c = b.contiguous()
        M, K = int(a_c.shape[0]), int(a_c.shape[1])
        K2, N = int(b_c.shape[0]), int(b_c.shape[1])
        if K != K2:
            raise ValueError(f"Inner dimension mismatch: {K} vs {K2}")
        if tuple(int(d) for d in dst_buf.tensor.shape) != (M, N):
            raise ValueError(
                f"Destination symmetric buffer shape {tuple(dst_buf.tensor.shape)} != {(M, N)}"
            )
        expected_tiles = ((M + block_m - 1) // block_m) * ((N + block_n - 1) // block_n)

        if (
            a_c.device.type == "cuda"
            and b_c.device.type == "cuda"
            and dst_buf.tensor.device.type == "cuda"
            and dst_buf.tensor.dtype == tp.float32
            and is_triton_device_comm_available()
        ):
            dst_buf.signals[int(signal_idx)] = 0
            kernel = _get_triton_fused_mm_put_kernel()
            grid = ((M + block_m - 1) // block_m, (N + block_n - 1) // block_n)
            kernel[grid](
                a_c,
                b_c,
                dst_buf.tensor,
                dst_buf.signals,
                M,
                N,
                K,
                int(a_c.stride(0)),
                int(a_c.stride(1)),
                int(b_c.stride(0)),
                int(b_c.stride(1)),
                int(dst_buf.tensor.stride(0)),
                int(dst_buf.tensor.stride(1)),
                int(signal_idx),
                BLOCK_M=block_m,
                BLOCK_N=block_n,
                BLOCK_K=block_k,
            )
            self.stats.triton_launches += 1
        else:
            out = tp.matmul(a_c, b_c)
            dst_buf.tensor.copy_(out)
            dst_buf.signals[int(signal_idx)] = expected_tiles

        self.stats.fused_mm_puts += 1
        self.stats.bytes_transferred += M * N * dst_buf.tensor.element_size()
        return expected_tiles

    def fused_mm_all_reduce(
        self,
        a: tp.Tensor,
        b: tp.Tensor,
        *,
        bias: Optional[tp.Tensor] = None,
        op: int = _dc.ReduceOp.SUM,
        num_tiles: int = 4,
    ) -> tp.Tensor:
        """Tile-pipelined GEMM + asynchronous AllReduce overlap.

        Splits ``b`` along columns into ``num_tiles`` slices so Tile ``t`` GEMM
        runs concurrently with Tile ``t-1`` asynchronous AllReduce.
        """
        out = fused_mm_all_reduce(
            a,
            b,
            bias=bias,
            group=self.group,
            op=op,
            num_tiles=num_tiles,
            comm_stream=self._comm_stream,
        )
        self.stats.fused_mm_all_reduces += 1
        self.stats.bytes_transferred += int(out.numel()) * out.element_size()
        return out

    def fused_mm_reduce_scatter(
        self,
        a: tp.Tensor,
        b: tp.Tensor,
        *,
        bias: Optional[tp.Tensor] = None,
        op: int = _dc.ReduceOp.SUM,
        num_tiles: int = 4,
    ) -> tp.Tensor:
        """Tile-pipelined GEMM + asynchronous ReduceScatter overlap."""
        out = fused_mm_reduce_scatter(
            a,
            b,
            bias=bias,
            group=self.group,
            op=op,
            num_tiles=num_tiles,
            comm_stream=self._comm_stream,
        )
        self.stats.fused_mm_reduce_scatters += 1
        self.stats.bytes_transferred += int(out.numel()) * out.element_size()
        return out


def fused_mm_all_reduce(
    a: tp.Tensor,
    b: tp.Tensor,
    *,
    bias: Optional[tp.Tensor] = None,
    group: Any = None,
    op: int = _dc.ReduceOp.SUM,
    num_tiles: int = 4,
    comm_stream: Any = None,
) -> tp.Tensor:
    """Compute ``all_reduce(a @ b) [+ bias]`` with tiled compute-comm overlap."""
    N = int(b.shape[-1])
    M = int(a.shape[0])
    tiles = max(1, min(int(num_tiles), N))
    world_ready = _dc.is_initialized() and _dc.get_world_size(group) > 1

    if tiles == 1 or not world_ready:
        out = tp.matmul(a, b)
        if world_ready:
            _dc.all_reduce(out, op=op, group=group)
        if bias is not None:
            out = out + bias
        return out

    # Partition columns evenly across tiles and pipeline GEMM(t) || AllReduce(t-1).
    base = N // tiles
    rem = N % tiles
    slices: list[tuple[int, int]] = []
    col = 0
    for i in range(tiles):
        w = base + (1 if i < rem else 0)
        if w > 0:
            slices.append((col, col + w))
            col += w

    out = tp.empty((M, N), dtype=a.dtype, device=a.device)
    tile_bufs: list[tp.Tensor] = []
    pending_works: list[Any] = []

    use_cuda_stream = (
        a.device.type == "cuda"
        and comm_stream is not None
        and hasattr(tp, "cuda")
        and tp.cuda.is_available()
    )

    for c0, c1 in slices:
        b_tile = b[:, c0:c1].contiguous()
        t_out = tp.matmul(a, b_tile)
        tile_bufs.append(t_out)
        if use_cuda_stream:
            ev = tp.cuda.Event()
            ev.record()
            with tp.cuda.stream(comm_stream):
                comm_stream.wait_event(ev)
                w = _dc.all_reduce(t_out, op=op, group=group, async_op=True)
                pending_works.append(w)
        else:
            w = _dc.all_reduce(t_out, op=op, group=group, async_op=True)
            pending_works.append(w)

    for (c0, c1), t_out, w in zip(slices, tile_bufs, pending_works):
        if w is not None:
            w.wait()
        out[:, c0:c1].copy_(t_out)

    if use_cuda_stream:
        done_ev = tp.cuda.Event()
        with tp.cuda.stream(comm_stream):
            done_ev.record()
        tp.cuda.current_stream(a.device).wait_event(done_ev)

    if bias is not None:
        out = out + bias
    return out


def fused_mm_reduce_scatter(
    a: tp.Tensor,
    b: tp.Tensor,
    *,
    bias: Optional[tp.Tensor] = None,
    group: Any = None,
    op: int = _dc.ReduceOp.SUM,
    num_tiles: int = 4,
    comm_stream: Any = None,
) -> tp.Tensor:
    """Compute ``reduce_scatter(a @ b) [+ bias]`` with tiled compute-comm overlap."""
    world_ready = _dc.is_initialized() and _dc.get_world_size(group) > 1
    if not world_ready:
        out = tp.matmul(a, b)
        if bias is not None:
            out = out + bias
        return out

    world = _dc.get_world_size(group)
    M, N = int(a.shape[0]), int(b.shape[-1])
    if M % world != 0:
        raise ValueError(
            f"fused_mm_reduce_scatter requires M ({M}) divisible by world_size ({world})"
        )
    local_m = M // world
    tiles = max(1, min(int(num_tiles), N))
    base = N // tiles
    rem = N % tiles
    slices: list[tuple[int, int]] = []
    col = 0
    for i in range(tiles):
        w = base + (1 if i < rem else 0)
        if w > 0:
            slices.append((col, col + w))
            col += w

    out = tp.empty((local_m, N), dtype=a.dtype, device=a.device)
    tile_outs: list[tp.Tensor] = []
    pending_works: list[Any] = []

    use_cuda_stream = (
        a.device.type == "cuda"
        and comm_stream is not None
        and hasattr(tp, "cuda")
        and tp.cuda.is_available()
    )

    for c0, c1 in slices:
        b_tile = b[:, c0:c1].contiguous()
        full_tile = tp.matmul(a, b_tile)
        shard_tile = tp.empty((local_m, c1 - c0), dtype=a.dtype, device=a.device)
        tile_outs.append(shard_tile)
        if use_cuda_stream:
            ev = tp.cuda.Event()
            ev.record()
            with tp.cuda.stream(comm_stream):
                comm_stream.wait_event(ev)
                w = _dc.reduce_scatter_tensor(
                    shard_tile, full_tile, op=op, group=group, async_op=True
                )
                pending_works.append(w)
        else:
            w = _dc.reduce_scatter_tensor(
                shard_tile, full_tile, op=op, group=group, async_op=True
            )
            pending_works.append(w)

    for (c0, c1), shard_tile, w in zip(slices, tile_outs, pending_works):
        if w is not None:
            w.wait()
        out[:, c0:c1].copy_(shard_tile)

    if use_cuda_stream:
        done_ev = tp.cuda.Event()
        with tp.cuda.stream(comm_stream):
            done_ev.record()
        tp.cuda.current_stream(a.device).wait_event(done_ev)

    if bias is not None:
        out = out + bias
    return out


__all__ = [
    "DeviceCommContext",
    "DeviceCommStats",
    "SymmetricBuffer",
    "fused_mm_all_reduce",
    "fused_mm_reduce_scatter",
    "is_triton_device_comm_available",
]
