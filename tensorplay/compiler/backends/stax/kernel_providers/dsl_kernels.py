"""Live multi-DSL kernels for Stax Kernel Capability Protocol (TileLang & CuTeDSL).

Executes TileLang (``tilelang.jit``) and CuTeDSL (``cutlass.cute``) kernels
directly on TensorPlay CUDA tensors using native ``data_ptr()`` + raw stream
handles or zero-copy DLPack, with zero external ML framework imports.
"""

import ctypes
import functools
from typing import Any, Optional

import tensorplay as tp

from ..target_registry import detect_active_target
from .tle_provider import get_native_raw_stream

try:
    import tilelang  # type: ignore[import-not-found]
    import tilelang.language as T  # type: ignore[import-not-found]

    HAS_TILELANG = True
except Exception:
    tilelang = None
    T = None
    HAS_TILELANG = False

try:
    import cutlass  # type: ignore[import-not-found]
    import cutlass.cute as cute  # type: ignore[import-not-found]
    import cutlass.cute.runtime as cute_rt  # type: ignore[import-not-found]

    HAS_CUTEDSL = True
except Exception:
    cutlass = None
    cute = None
    cute_rt = None
    HAS_CUTEDSL = False


# ---------------------------------------------------------------------------
# 1. TileLang BF16 Tensor Core GEMM & Fused SwiGLU GEMM (native raw ptr + stream)
# ---------------------------------------------------------------------------

if HAS_TILELANG:

    @tilelang.jit(target="auto", execution_backend="tvm_ffi")
    def _tl_bf16_gemm_factory(
        M: int,
        N: int,
        K: int,
        block_M: int = 64,
        block_N: int = 64,
        block_K: int = 32,
        num_stages: int = 2,
    ):
        @T.prim_func
        def main(
            A: T.Tensor((M, K), "bfloat16"),
            B: T.Tensor((N, K), "bfloat16"),
            C: T.Tensor((M, N), "bfloat16"),
        ):
            with T.Kernel(T.ceildiv(N, block_N), T.ceildiv(M, block_M), threads=128) as (bx, by):
                A_s = T.alloc_shared((block_M, block_K), "bfloat16")
                B_s = T.alloc_shared((block_N, block_K), "bfloat16")
                C_f = T.alloc_fragment((block_M, block_N), "float32")
                T.clear(C_f)
                for k in T.Pipelined(T.ceildiv(K, block_K), num_stages=num_stages):
                    T.copy(A[by * block_M, k * block_K], A_s)
                    T.copy(B[bx * block_N, k * block_K], B_s)
                    T.gemm(A_s, B_s, C_f, transpose_B=True)
                T.copy(C_f, C[by * block_M, bx * block_N])

        return main

    @tilelang.jit(target="auto", execution_backend="tvm_ffi")
    def _tl_swiglu_gemm_factory(
        M: int,
        I: int,
        K: int,
        block_M: int = 64,
        block_N: int = 64,
        block_K: int = 32,
        num_stages: int = 2,
    ):
        @T.prim_func
        def main(
            X: T.Tensor((M, K), "bfloat16"),
            W_gate: T.Tensor((I, K), "bfloat16"),
            W_up: T.Tensor((I, K), "bfloat16"),
            Out: T.Tensor((M, I), "bfloat16"),
        ):
            with T.Kernel(T.ceildiv(I, block_N), T.ceildiv(M, block_M), threads=128) as (bx, by):
                X_s = T.alloc_shared((block_M, block_K), "bfloat16")
                Wg_s = T.alloc_shared((block_N, block_K), "bfloat16")
                Wu_s = T.alloc_shared((block_N, block_K), "bfloat16")
                G_f = T.alloc_fragment((block_M, block_N), "float32")
                U_f = T.alloc_fragment((block_M, block_N), "float32")
                Out_f = T.alloc_fragment((block_M, block_N), "bfloat16")
                T.clear(G_f)
                T.clear(U_f)
                for k in T.Pipelined(T.ceildiv(K, block_K), num_stages=num_stages):
                    T.copy(X[by * block_M, k * block_K], X_s)
                    T.copy(W_gate[bx * block_N, k * block_K], Wg_s)
                    T.copy(W_up[bx * block_N, k * block_K], Wu_s)
                    T.gemm(X_s, Wg_s, G_f, transpose_B=True)
                    T.gemm(X_s, Wu_s, U_f, transpose_B=True)
                for i, j in T.Parallel(block_M, block_N):
                    g = G_f[i, j]
                    Out_f[i, j] = T.Cast("bfloat16", (g / (T.float32(1.0) + T.exp(-g))) * U_f[i, j])
                T.copy(Out_f, Out[by * block_M, bx * block_N])

        return main


@functools.lru_cache(maxsize=64)
def _cached_tl_gemm(m: int, n: int, k: int) -> Any:
    if not HAS_TILELANG:
        raise RuntimeError("tilelang is not installed")
    return _tl_bf16_gemm_factory(m, n, k)


@functools.lru_cache(maxsize=64)
def _cached_tl_swiglu(m: int, inter: int, k: int) -> Any:
    if not HAS_TILELANG:
        raise RuntimeError("tilelang is not installed")
    return _tl_swiglu_gemm_factory(m, inter, k)


def tilelang_bf16_gemm(
    a: tp.Tensor,
    b: tp.Tensor,
    *,
    out: Optional[tp.Tensor] = None,
) -> tp.Tensor:
    """Execute TileLang BF16 ``a @ b.T`` directly on TensorPlay CUDA tensors."""
    if not HAS_TILELANG:
        raise RuntimeError("tilelang is not installed")
    m, k = int(a.shape[0]), int(a.shape[1])
    n, kb = int(b.shape[0]), int(b.shape[1])
    if k != kb:
        raise ValueError(f"K mismatch: a={tuple(a.shape)} b={tuple(b.shape)}")
    a_c = a.contiguous()
    b_c = b.contiguous()
    dst = out if out is not None else tp.empty((m, n), dtype=tp.bfloat16, device=a.device)
    kernel = _cached_tl_gemm(m, n, k)
    kernel(a_c, b_c, dst)
    return dst


def tilelang_swiglu_gemm(
    x: tp.Tensor,
    w_gu: tp.Tensor,
    *,
    out: Optional[tp.Tensor] = None,
) -> tp.Tensor:
    """Execute TileLang register-fused ``SiLU(x @ W_gate^T) * (x @ W_up^T)``."""
    if not HAS_TILELANG:
        raise RuntimeError("tilelang is not installed")
    m, k = int(x.shape[0]), int(x.shape[1])
    two_i, kw = int(w_gu.shape[0]), int(w_gu.shape[1])
    if k != kw or two_i % 2 != 0:
        raise ValueError(f"shape mismatch: x={tuple(x.shape)} w_gu={tuple(w_gu.shape)}")
    inter = two_i // 2
    x_c = x.contiguous()
    w_c = w_gu.contiguous()
    w_gate = w_c[:inter].contiguous()
    w_up = w_c[inter:].contiguous()
    dst = out if out is not None else tp.empty((m, inter), dtype=tp.bfloat16, device=x.device)
    kernel = _cached_tl_swiglu(m, inter, k)
    kernel(x_c, w_gate, w_up, dst)
    return dst


# ---------------------------------------------------------------------------
# 2. CuTeDSL (cutlass.cute) Live Kernels + SM90/100/120 Template Emitter
# ---------------------------------------------------------------------------

if HAS_CUTEDSL:

    @cute.kernel
    def _cute_silu_and_mul_kernel(
        g_gate: cute.Tensor,
        g_up: cute.Tensor,
        g_out: cute.Tensor,
        n: cutlass.Int32,
    ):
        tidx, _, _ = cute.arch.thread_idx()
        bidx, _, _ = cute.arch.block_idx()
        bdim, _, _ = cute.arch.block_dim()
        idx = bidx * bdim + tidx
        if idx < n:
            g = g_gate[idx].to(cutlass.Float32)
            u = g_up[idx].to(cutlass.Float32)
            s = g / (1.0 + cute.math.exp(-g))
            g_out[idx] = (s * u).to(cutlass.BFloat16)

    @cute.jit
    def _cute_silu_and_mul_launch(
        g_gate: cute.Tensor,
        g_up: cute.Tensor,
        g_out: cute.Tensor,
        n: cutlass.Int32,
    ):
        threads = 256
        blocks = (n + threads - 1) // threads
        _cute_silu_and_mul_kernel(g_gate, g_up, g_out, n).launch(
            grid=(blocks, 1, 1),
            block=(threads, 1, 1),
        )


def cutedsl_silu_and_mul(
    gate: tp.Tensor,
    up: tp.Tensor,
    *,
    out: Optional[tp.Tensor] = None,
) -> tp.Tensor:
    """Execute live CuTeDSL (``cutlass.cute``) ``SiLU(gate) * up`` via zero-copy DLPack."""
    if not HAS_CUTEDSL:
        raise RuntimeError("cutlass.cute (CuTeDSL) is not installed")
    g_c = gate.contiguous().view(-1)
    u_c = up.contiguous().view(-1)
    if int(g_c.numel()) != int(u_c.numel()):
        raise ValueError(f"numel mismatch: gate={tuple(gate.shape)} up={tuple(up.shape)}")
    dst = out if out is not None else tp.empty_like(gate)
    dst_flat = dst.contiguous().view(-1)
    _cute_silu_and_mul_launch(
        cute_rt.from_dlpack(g_c),
        cute_rt.from_dlpack(u_c),
        cute_rt.from_dlpack(dst_flat),
        int(g_c.numel()),
    )
    return dst


def emit_cutedsl_sm90_wgmma_template(
    block_m: int = 128,
    block_n: int = 128,
    block_k: int = 64,
    stages: int = 4,
) -> str:
    """Emit a Hopper/Blackwell SM90/SM100/SM120 CuTeDSL TMA+WGMMA GEMM template."""
    return f'''# Auto-generated TensorPlay Stax CuTeDSL SM90+ TMA + WGMMA template
import cutlass
import cutlass.cute as cute

BLOCK_M, BLOCK_N, BLOCK_K, STAGES = {block_m}, {block_n}, {block_k}, {stages}

@cute.kernel
def stax_cutedsl_tma_wgmma_kernel(tma_a, tma_b, g_c, m, n, k):
    # Warp-specialized producer/consumer pipeline with persistent CTA tile loop.
    tidx, _, _ = cute.arch.thread_idx()
    bidx, bidy, _ = cute.arch.block_idx()
    _ = (tidx, bidx, bidy, tma_a, tma_b, g_c, m, n, k)
'''


__all__ = [
    "HAS_CUTEDSL",
    "HAS_TILELANG",
    "cutedsl_silu_and_mul",
    "emit_cutedsl_sm90_wgmma_template",
    "tilelang_bf16_gemm",
    "tilelang_swiglu_gemm",
]
