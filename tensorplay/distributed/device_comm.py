"""Layer-0 Device-Initiated Communication & Compute-Comm Fusion Primitives.

Provides:
1. Symmetric heap & atomic signal slabs (:class:`SymmetricBuffer`) with runtime
   multi-process CUDA IPC handle export/open (zero compile-time cudart dep) and
   optional GPUDirect RDMA/UCX buffer registration on ``hetero`` groups.
2. Autotuned Triton Tensor Core GPU-initiated ``device_put_signal`` and
   L2-swizzled ``fused_matmul_put_signal`` kernels (FP16 / BF16 / FP32) writing
   directly to peer/symmetric global memory with ``.cg`` coherence + atomic
   completion signaling.
3. Cost-model adaptive tile-pipelined :func:`fused_mm_all_reduce` and
   :func:`fused_mm_reduce_scatter` that automatically avoid WAN/small-GEMM
   latency regressions while overlapping large GEMM tiles with async comms.
"""

from __future__ import annotations

import ctypes
from dataclasses import dataclass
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


_TRITON_PROBED = False
_TRITON = None
_TL = None
_TRITON_PUT_SIGNAL_KERNEL = None
_TRITON_FUSED_MM_PUT_KERNEL_LOWP = None
_TRITON_FUSED_MM_PUT_KERNEL_FP32 = None
_CUDART_LIB = None


def _ensure_triton():
    """Import Triton lazily on first GPU device-comm use (keeps import-time clean)."""
    global _TRITON_PROBED, _TRITON, _TL
    if not _TRITON_PROBED:
        _TRITON, _TL = _try_import_triton()
        _TRITON_PROBED = True
    return _TRITON, _TL


def is_triton_device_comm_available() -> bool:
    """Return True when Triton GPU-initiated device-comm kernels can run."""
    if not (hasattr(tp, "cuda") and tp.cuda.is_available()):
        return False
    triton, tl = _ensure_triton()
    return triton is not None and tl is not None


# ---------------------------------------------------------------------------
# Runtime Zero-Link-Dep CUDA IPC Symmetric Memory Helpers (64-byte handle)
# ---------------------------------------------------------------------------


def _load_cudart():
    global _CUDART_LIB
    if _CUDART_LIB is not None:
        return _CUDART_LIB
    for name in (
        "libcudart.so.13",
        "libcudart.so.12",
        "libcudart.so.11.0",
        "libcudart.so",
        "libruntime_cu.so",
    ):
        try:
            lib = ctypes.CDLL(name)
            if hasattr(lib, "cudaIpcGetMemHandle") and hasattr(
                lib, "cudaIpcOpenMemHandle"
            ):
                _CUDART_LIB = lib
                return _CUDART_LIB
        except OSError:
            continue
    return None


def is_cuda_ipc_available() -> bool:
    """Return True when runtime CUDA/HPCC IPC memory handle APIs are present."""
    return (
        hasattr(tp, "cuda")
        and tp.cuda.is_available()
        and _load_cudart() is not None
    )


def export_cuda_ipc_handle(tensor: tp.Tensor) -> bytes:
    """Export a 64-byte CUDA IPC memory handle for a contiguous GPU tensor."""
    if tensor.device.type != "cuda":
        raise ValueError("export_cuda_ipc_handle requires a CUDA/GPU tensor")
    lib = _load_cudart()
    if lib is None:
        raise RuntimeError("CUDA IPC runtime library is not available")
    handle = (ctypes.c_ubyte * 64)()
    ptr = ctypes.c_void_p(int(tensor.data_ptr()))
    rc = lib.cudaIpcGetMemHandle(ctypes.byref(handle), ptr)
    if rc != 0:
        raise RuntimeError(f"cudaIpcGetMemHandle failed with status {rc}")
    return bytes(handle)


def open_cuda_ipc_handle(handle_bytes: bytes) -> int:
    """Open a peer's 64-byte CUDA IPC handle and return the mapped device pointer."""
    if len(handle_bytes) != 64:
        raise ValueError(f"Expected 64-byte CUDA IPC handle, got {len(handle_bytes)}")
    lib = _load_cudart()
    if lib is None:
        raise RuntimeError("CUDA IPC runtime library is not available")
    handle = (ctypes.c_ubyte * 64).from_buffer_copy(handle_bytes)
    dev_ptr = ctypes.c_void_p()
    # cudaIpcMemLazyEnablePeerAccess = 0x1
    rc = lib.cudaIpcOpenMemHandle(
        ctypes.byref(dev_ptr), ctypes.byref(handle), ctypes.c_uint(1)
    )
    if rc != 0:
        raise RuntimeError(f"cudaIpcOpenMemHandle failed with status {rc}")
    return int(dev_ptr.value or 0)


def close_cuda_ipc_handle(dev_ptr: int) -> None:
    """Close a previously mapped CUDA IPC device pointer."""
    if not dev_ptr:
        return
    lib = _load_cudart()
    if lib is not None and hasattr(lib, "cudaIpcCloseMemHandle"):
        lib.cudaIpcCloseMemHandle(ctypes.c_void_p(int(dev_ptr)))


# ---------------------------------------------------------------------------
# Triton GPU-Initiated Kernels (One-Sided Put+Signal & Autotuned Fused GEMM)
# ---------------------------------------------------------------------------


def _get_triton_put_signal_kernel():
    global _TRITON_PUT_SIGNAL_KERNEL
    if _TRITON_PUT_SIGNAL_KERNEL is not None:
        return _TRITON_PUT_SIGNAL_KERNEL
    triton, tl = _ensure_triton()
    if triton is None or tl is None:
        raise RuntimeError("Triton is required for GPU-initiated put+signal kernels")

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
        tl.store(dst_ptr + dst_offset + offs, vals, mask=mask, cache_modifier=".cg")
        if pid == tl.num_programs(0) - 1:
            tl.atomic_xchg(sig_ptr + sig_idx, sig_val)

    _TRITON_PUT_SIGNAL_KERNEL = _tp_device_put_signal_kernel
    return _TRITON_PUT_SIGNAL_KERNEL


def _get_triton_fused_mm_put_kernel_lowp():
    """Autotuned L2-swizzled Tensor Core GEMM + direct `.cg` put + atomic signal."""
    global _TRITON_FUSED_MM_PUT_KERNEL_LOWP
    if _TRITON_FUSED_MM_PUT_KERNEL_LOWP is not None:
        return _TRITON_FUSED_MM_PUT_KERNEL_LOWP
    triton, tl = _ensure_triton()
    if triton is None or tl is None:
        raise RuntimeError("Triton is required for fused matmul+put kernels")

    @triton.autotune(
        configs=[
            triton.Config(
                {"BLOCK_M": 128, "BLOCK_N": 128, "BLOCK_K": 32, "GROUP_M": 8},
                num_stages=3,
                num_warps=8,
            ),
            triton.Config(
                {"BLOCK_M": 128, "BLOCK_N": 64, "BLOCK_K": 64, "GROUP_M": 8},
                num_stages=4,
                num_warps=4,
            ),
            triton.Config(
                {"BLOCK_M": 64, "BLOCK_N": 128, "BLOCK_K": 64, "GROUP_M": 8},
                num_stages=4,
                num_warps=4,
            ),
            triton.Config(
                {"BLOCK_M": 64, "BLOCK_N": 64, "BLOCK_K": 32, "GROUP_M": 8},
                num_stages=3,
                num_warps=4,
            ),
        ],
        key=["M", "N", "K"],
        reset_to_zero=["sig_ptr"],
    )
    @triton.jit
    def _tp_fused_mm_put_lowp_kernel(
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
        GROUP_M: tl.constexpr,
    ):
        pid = tl.program_id(0)
        num_pid_m = tl.cdiv(M, BLOCK_M)
        num_pid_n = tl.cdiv(N, BLOCK_N)
        num_pid_in_group = GROUP_M * num_pid_n
        group_id = pid // num_pid_in_group
        first_pid_m = group_id * GROUP_M
        group_size_m = min(num_pid_m - first_pid_m, GROUP_M)
        pid_m = first_pid_m + ((pid % num_pid_in_group) % group_size_m)
        pid_n = (pid % num_pid_in_group) // group_size_m

        offs_am = (pid_m * BLOCK_M + tl.arange(0, BLOCK_M)) % M
        offs_bn = (pid_n * BLOCK_N + tl.arange(0, BLOCK_N)) % N
        offs_k = tl.arange(0, BLOCK_K)
        a_ptrs = a_ptr + offs_am[:, None] * stride_am + offs_k[None, :] * stride_ak
        b_ptrs = b_ptr + offs_k[:, None] * stride_bk + offs_bn[None, :] * stride_bn

        acc = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.float32)
        for k in range(0, tl.cdiv(K, BLOCK_K)):
            k_rem = K - k * BLOCK_K
            a_tile = tl.load(a_ptrs, mask=offs_k[None, :] < k_rem, other=0.0)
            b_tile = tl.load(b_ptrs, mask=offs_k[:, None] < k_rem, other=0.0)
            acc = tl.dot(a_tile, b_tile, acc)
            a_ptrs += BLOCK_K * stride_ak
            b_ptrs += BLOCK_K * stride_bk

        offs_dm = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
        offs_dn = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
        d_ptrs = dst_ptr + offs_dm[:, None] * stride_dm + offs_dn[None, :] * stride_dn
        d_mask = (offs_dm[:, None] < M) & (offs_dn[None, :] < N)
        tl.store(
            d_ptrs,
            acc.to(dst_ptr.dtype.element_ty),
            mask=d_mask,
            cache_modifier=".cg",
        )
        tl.atomic_add(sig_ptr + sig_idx, 1)

    _TRITON_FUSED_MM_PUT_KERNEL_LOWP = _tp_fused_mm_put_lowp_kernel
    return _TRITON_FUSED_MM_PUT_KERNEL_LOWP


def _get_triton_fused_mm_put_kernel_fp32():
    """Strict IEEE FP32 GEMM + direct `.cg` put + atomic tile completion signal."""
    global _TRITON_FUSED_MM_PUT_KERNEL_FP32
    if _TRITON_FUSED_MM_PUT_KERNEL_FP32 is not None:
        return _TRITON_FUSED_MM_PUT_KERNEL_FP32
    triton, tl = _ensure_triton()
    if triton is None or tl is None:
        raise RuntimeError("Triton is required for fused matmul+put kernels")

    @triton.jit
    def _tp_fused_mm_put_fp32_kernel(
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
                a_ptrs, mask=(offs_m[:, None] < M) & k_mask[None, :], other=0.0
            )
            b_tile = tl.load(
                b_ptrs, mask=k_mask[:, None] & (offs_n[None, :] < N), other=0.0
            )
            acc += tl.dot(a_tile, b_tile, input_precision="ieee")
            a_ptrs += BLOCK_K * stride_ak
            b_ptrs += BLOCK_K * stride_bk
        d_ptrs = dst_ptr + offs_m[:, None] * stride_dm + offs_n[None, :] * stride_dn
        d_mask = (offs_m[:, None] < M) & (offs_n[None, :] < N)
        tl.store(d_ptrs, acc, mask=d_mask, cache_modifier=".cg")
        tl.atomic_add(sig_ptr + sig_idx, 1)

    _TRITON_FUSED_MM_PUT_KERNEL_FP32 = _tp_fused_mm_put_fp32_kernel
    return _TRITON_FUSED_MM_PUT_KERNEL_FP32


@dataclass
class DeviceCommStats:
    """Runtime telemetry for Layer-0 device-initiated and fused comm ops."""

    device_puts: int = 0
    fused_mm_puts: int = 0
    fused_mm_all_reduces: int = 0
    fused_mm_reduce_scatters: int = 0
    triton_launches: int = 0
    ipc_exports: int = 0
    bytes_transferred: int = 0


class SymmetricBuffer:
    """Symmetric communication tensor paired with an atomic signal slab.

    Supports both intra-node multi-process CUDA IPC handle export and
    inter-node GPUDirect RDMA/UCX buffer registration.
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
        self._peer_ipc_ptrs: dict[int, tuple[int, int]] = {}
        if group is not None:
            try:
                from tensorplay.distributed.hetero import kv_register_buffer

                desc = kv_register_buffer(self.tensor, group=group)
                self.rdma_handle = int(desc.get("handle", 0))
                self.rdma_desc = desc
            except Exception:
                self.rdma_handle = 0

    def export_ipc_handles(self) -> tuple[bytes, bytes]:
        """Export 64-byte CUDA IPC handles for ``(tensor, signals)``."""
        return (
            export_cuda_ipc_handle(self.tensor),
            export_cuda_ipc_handle(self.signals),
        )

    def attach_peer_ipc(
        self, peer_rank: int, tensor_handle: bytes, signal_handle: bytes
    ) -> tuple[int, int]:
        """Map a peer process's CUDA IPC tensor + signal buffers into local GPU VA."""
        t_ptr = open_cuda_ipc_handle(tensor_handle)
        s_ptr = open_cuda_ipc_handle(signal_handle)
        self._peer_ipc_ptrs[int(peer_rank)] = (t_ptr, s_ptr)
        return (t_ptr, s_ptr)

    def peer_ipc_pointers(self, peer_rank: int) -> Optional[tuple[int, int]]:
        return self._peer_ipc_ptrs.get(int(peer_rank))

    def reset_signals(self) -> None:
        self.signals.zero_()

    def read_signal(self, signal_idx: int = 0) -> int:
        return int(self.signals[int(signal_idx)].item())

    def close(self) -> None:
        for t_ptr, s_ptr in list(self._peer_ipc_ptrs.values()):
            close_cuda_ipc_handle(t_ptr)
            close_cuda_ipc_handle(s_ptr)
        self._peer_ipc_ptrs.clear()
        if self.rdma_handle != 0 and self.group is not None:
            try:
                from tensorplay.distributed.hetero import kv_deregister_buffer

                kv_deregister_buffer(self.rdma_handle, group=self.group)
            except Exception:
                pass
            self.rdma_handle = 0


def _choose_overlap_tiles(
    M: int,
    K: int,
    N: int,
    elem_bytes: int,
    requested_tiles: int,
    group: Any,
    force_tiles: bool,
) -> int:
    """Cost-model tile selection preventing WAN and small-GEMM latency regressions."""
    tiles = max(1, min(int(requested_tiles), int(N)))
    if tiles == 1 or force_tiles:
        return tiles

    # Query Layer-0 link probe metrics when running on a hetero group.
    rtt_ms = 0.0
    try:
        from tensorplay.distributed.hetero import get_hetero_stats

        st = get_hetero_stats(group)
        if st is not None:
            rtt_ms = float(st.get("link_rtt_ms", 0.0))
    except Exception:
        rtt_ms = 0.0

    # High-RTT WAN links (RTT > 2 ms) incur severe per-launch latency amplification
    # when splitting a collective into multiple sequential launches.
    if rtt_ms > 2.0:
        return 1

    # On fast LAN / intra-node links, only tile when GEMM compute + payload are
    # large enough to amortize multi-launch overhead (>= 2 GFLOPs & >= 8 MiB).
    flops = 2 * int(M) * int(N) * int(K)
    payload_bytes = int(M) * int(N) * int(elem_bytes)
    if flops < 2_000_000_000 or payload_bytes < (8 * 1024 * 1024):
        return 1
    return tiles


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
        """One-sided put from ``src`` into ``dst_buf`` with atomic release signal."""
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
        """Fused GEMM + direct `.cg` symmetric-buffer epilogue + atomic tile signal.

        On FP16/BF16 CUDA inputs, uses the `@triton.autotune` L2-swizzled Tensor
        Core kernel so fused GEMM+put outperforms unfused ``matmul + copy_ + signal``.
        Returns the expected completion tile count written to ``signals[signal_idx]``.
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

        is_cuda_triton = (
            a_c.device.type == "cuda"
            and b_c.device.type == "cuda"
            and dst_buf.tensor.device.type == "cuda"
            and is_triton_device_comm_available()
        )

        if is_cuda_triton and a_c.dtype in (tp.float16, tp.bfloat16) and b_c.dtype == a_c.dtype:
            dst_buf.signals[int(signal_idx)] = 0
            kernel = _get_triton_fused_mm_put_kernel_lowp()
            grid_count_box = [0]

            def _grid(meta):
                n_prog = ((M + meta["BLOCK_M"] - 1) // meta["BLOCK_M"]) * (
                    (N + meta["BLOCK_N"] - 1) // meta["BLOCK_N"]
                )
                grid_count_box[0] = n_prog
                return (n_prog,)

            kernel[_grid](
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
            )
            self.stats.triton_launches += 1
            self.stats.fused_mm_puts += 1
            self.stats.bytes_transferred += M * N * dst_buf.tensor.element_size()
            return int(grid_count_box[0])

        expected_tiles = ((M + block_m - 1) // block_m) * (
            (N + block_n - 1) // block_n
        )
        if is_cuda_triton and a_c.dtype == tp.float32 and dst_buf.tensor.dtype == tp.float32:
            dst_buf.signals[int(signal_idx)] = 0
            kernel = _get_triton_fused_mm_put_kernel_fp32()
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
        force_tiles: bool = False,
    ) -> tp.Tensor:
        out = fused_mm_all_reduce(
            a,
            b,
            bias=bias,
            group=self.group,
            op=op,
            num_tiles=num_tiles,
            comm_stream=self._comm_stream,
            force_tiles=force_tiles,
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
        force_tiles: bool = False,
    ) -> tp.Tensor:
        out = fused_mm_reduce_scatter(
            a,
            b,
            bias=bias,
            group=self.group,
            op=op,
            num_tiles=num_tiles,
            comm_stream=self._comm_stream,
            force_tiles=force_tiles,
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
    force_tiles: bool = False,
) -> tp.Tensor:
    """Compute ``all_reduce(a @ b) [+ bias]`` with cost-model adaptive overlap."""
    M, K = int(a.shape[0]), int(a.shape[-1])
    N = int(b.shape[-1])
    world_ready = _dc.is_initialized() and _dc.get_world_size(group) > 1
    tiles = (
        _choose_overlap_tiles(
            M, K, N, a.element_size(), num_tiles, group, force_tiles
        )
        if world_ready
        else 1
    )

    if tiles == 1 or not world_ready:
        out = tp.matmul(a, b)
        if world_ready:
            _dc.all_reduce(out, op=op, group=group)
        if bias is not None:
            out = out + bias
        return out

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
    force_tiles: bool = False,
) -> tp.Tensor:
    """Compute ``reduce_scatter(a @ b) [+ bias]`` with cost-model adaptive overlap."""
    world_ready = _dc.is_initialized() and _dc.get_world_size(group) > 1
    if not world_ready:
        out = tp.matmul(a, b)
        if bias is not None:
            out = out + bias
        return out

    world = _dc.get_world_size(group)
    M, K = int(a.shape[0]), int(a.shape[-1])
    N = int(b.shape[-1])
    if M % world != 0:
        raise ValueError(
            f"fused_mm_reduce_scatter requires M ({M}) divisible by world_size ({world})"
        )
    local_m = M // world
    tiles = _choose_overlap_tiles(
        M, K, N, a.element_size(), num_tiles, group, force_tiles
    )

    if tiles == 1:
        full = tp.matmul(a, b)
        out = tp.empty((local_m, N), dtype=a.dtype, device=a.device)
        _dc.reduce_scatter_tensor(out, full, op=op, group=group)
        if bias is not None:
            out = out + bias
        return out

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
    "close_cuda_ipc_handle",
    "export_cuda_ipc_handle",
    "fused_mm_all_reduce",
    "fused_mm_reduce_scatter",
    "is_cuda_ipc_available",
    "is_triton_device_comm_available",
    "open_cuda_ipc_handle",
]
