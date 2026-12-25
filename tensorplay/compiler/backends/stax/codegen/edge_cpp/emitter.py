"""Ahead-of-time C++20 static micro-tensor codegen & native C11 launcher for edge targets."""

from __future__ import annotations

import ctypes
from dataclasses import dataclass
import hashlib
from pathlib import Path
import shutil
import subprocess
import tempfile

import numpy as np


HEADER_PATH = Path(__file__).resolve().parent / "tp_microtensor.hpp"


@dataclass(frozen=True)
class EdgeCppArtifact:
    """Compiled C++20 shared library exposing the C11 ``tp_edge_launch`` ABI."""

    symbol: str
    source_path: Path
    library_path: Path
    source_sha256: str
    isa_tag: str
    scratch_bytes: int
    quantization: str = "fp32"


def quantize_pack_q4_0_numpy(weight: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Quantize FP32 ``[N, K]`` (K % 32 == 0) into Q4_0 ``uint8[N, K//2]`` + ``float32[N, K//32]``."""
    w = np.ascontiguousarray(weight, dtype=np.float32)
    if w.ndim != 2 or w.shape[1] % 32 != 0:
        raise ValueError(f"expected [N, K] with K % 32 == 0, got {w.shape}")
    n, k = w.shape
    blocks = k // 32
    wb = w.reshape(n, blocks, 32)
    scales = np.maximum(np.max(np.abs(wb), axis=-1) / 7.0, 1e-8).astype(np.float32)
    q = np.clip(np.rint(wb / scales[..., None]), -8, 7).astype(np.int32) + 8
    packed = ((q[..., :16] & 0x0F) | ((q[..., 16:] & 0x0F) << 4)).astype(np.uint8)
    return np.ascontiguousarray(packed.reshape(n, k // 2)), np.ascontiguousarray(scales)


def dequantize_q4_0_numpy(packed: np.ndarray, scales: np.ndarray) -> np.ndarray:
    """Reference Q4_0 dequantization into FP32 ``[N, K]``."""
    n, half_k = packed.shape
    blocks = half_k // 16
    p = packed.reshape(n, blocks, 16).astype(np.int32)
    lo = (p & 0x0F) - 8
    hi = ((p >> 4) & 0x0F) - 8
    full = np.concatenate([lo, hi], axis=-1).astype(np.float32)
    return (full * scales[..., None]).reshape(n, half_k * 2)


def emit_edge_cpp_swiglu_source(
    hidden_size: int,
    intermediate_size: int,
    *,
    eps: float = 1e-6,
    has_residual: bool = True,
) -> str:
    """Generate a self-contained FP32 C++20 source file targeting ``tp_microtensor.hpp``."""
    res_lit = "true" if has_residual else "false"
    return f'''// Auto-generated TensorPlay Stax edge_cpp static kernel (FP32, C11 ABI + PlayRuntime)
#include "tp_microtensor.hpp"

namespace {{
const float* g_rms_w = nullptr;
const float* g_w_gu = nullptr;
const float* g_w_down = nullptr;
alignas(64) thread_local float g_scratch[{hidden_size} + {intermediate_size}];
}}  // namespace

extern "C" {{

int tp_edge_abi_version() {{ return 1; }}
const char* tp_edge_isa() {{ return TP_EDGE_ISA; }}
int tp_edge_scratch_bytes() {{ return ({hidden_size} + {intermediate_size}) * static_cast<int>(sizeof(float)); }}

int aoti_set_constants(const void* const* constants) {{
  if (!constants) return -1;
  g_rms_w = static_cast<const float*>(constants[0]);
  g_w_gu = static_cast<const float*>(constants[1]);
  g_w_down = static_cast<const float*>(constants[2]);
  return 0;
}}

int aoti_entry(const void* const* inputs, void* const* outputs, const long* /*sizevars*/) {{
  if (!inputs || !outputs || !g_rms_w || !g_w_gu || !g_w_down) return -1;
  const float* x = static_cast<const float*>(inputs[0]);
  float* out = static_cast<float*>(outputs[0]);
  tensorplay::edge::swiglu_mlp_f32<{hidden_size}, {intermediate_size}>(
      x, g_rms_w, g_w_gu, g_w_down, g_scratch, g_scratch + {hidden_size}, out, {eps!r}f, {res_lit});
  return 0;
}}

int tp_edge_launch(void** args) {{
  if (!args) return -1;
  const float* x = static_cast<const float*>(args[0]);
  const float* rms_w = static_cast<const float*>(args[1]);
  const float* w_gu = static_cast<const float*>(args[2]);
  const float* w_down = static_cast<const float*>(args[3]);
  float* scratch = static_cast<float*>(args[4]);
  float* out = static_cast<float*>(args[5]);
  tensorplay::edge::swiglu_mlp_f32<{hidden_size}, {intermediate_size}>(
      x, rms_w, w_gu, w_down, scratch, scratch + {hidden_size}, out, {eps!r}f, {res_lit});
  return 0;
}}

}}  // extern "C"
'''


def emit_edge_cpp_swiglu_q4_0_source(
    hidden_size: int,
    intermediate_size: int,
    *,
    eps: float = 1e-6,
    has_residual: bool = True,
) -> str:
    """Generate a self-contained Q4_0 C++20 source file targeting ``tp_microtensor.hpp``."""
    res_lit = "true" if has_residual else "false"
    return f'''// Auto-generated TensorPlay Stax edge_cpp static kernel (Q4_0, C11 ABI + PlayRuntime)
#include "tp_microtensor.hpp"

namespace {{
const float* g_rms_w = nullptr;
const uint8_t* g_w_gu_q = nullptr;
const float* g_w_gu_s = nullptr;
const uint8_t* g_w_dn_q = nullptr;
const float* g_w_dn_s = nullptr;
alignas(64) thread_local float g_scratch[{hidden_size} + {intermediate_size}];
}}  // namespace

extern "C" {{

int tp_edge_abi_version() {{ return 1; }}
const char* tp_edge_isa() {{ return TP_EDGE_ISA; }}
int tp_edge_scratch_bytes() {{ return ({hidden_size} + {intermediate_size}) * static_cast<int>(sizeof(float)); }}

int aoti_set_constants(const void* const* constants) {{
  if (!constants) return -1;
  g_rms_w = static_cast<const float*>(constants[0]);
  g_w_gu_q = static_cast<const uint8_t*>(constants[1]);
  g_w_gu_s = static_cast<const float*>(constants[2]);
  g_w_dn_q = static_cast<const uint8_t*>(constants[3]);
  g_w_dn_s = static_cast<const float*>(constants[4]);
  return 0;
}}

int aoti_entry(const void* const* inputs, void* const* outputs, const long* /*sizevars*/) {{
  if (!inputs || !outputs || !g_rms_w || !g_w_gu_q || !g_w_gu_s || !g_w_dn_q || !g_w_dn_s) return -1;
  const float* x = static_cast<const float*>(inputs[0]);
  float* out = static_cast<float*>(outputs[0]);
  tensorplay::edge::swiglu_mlp_q4_0_f32<{hidden_size}, {intermediate_size}>(
      x, g_rms_w, g_w_gu_q, g_w_gu_s, g_w_dn_q, g_w_dn_s, g_scratch, g_scratch + {hidden_size}, out, {eps!r}f, {res_lit});
  return 0;
}}

// args: [0]=x, [1]=rms_w, [2]=w_gu_q, [3]=w_gu_s, [4]=w_dn_q, [5]=w_dn_s, [6]=scratch, [7]=out
int tp_edge_launch(void** args) {{
  if (!args) return -1;
  const float* x = static_cast<const float*>(args[0]);
  const float* rms_w = static_cast<const float*>(args[1]);
  const uint8_t* w_gu_q = static_cast<const uint8_t*>(args[2]);
  const float* w_gu_s = static_cast<const float*>(args[3]);
  const uint8_t* w_dn_q = static_cast<const uint8_t*>(args[4]);
  const float* w_dn_s = static_cast<const float*>(args[5]);
  float* scratch = static_cast<float*>(args[6]);
  float* out = static_cast<float*>(args[7]);
  tensorplay::edge::swiglu_mlp_q4_0_f32<{hidden_size}, {intermediate_size}>(
      x, rms_w, w_gu_q, w_gu_s, w_dn_q, w_dn_s, scratch, scratch + {hidden_size}, out, {eps!r}f, {res_lit});
  return 0;
}}

}}  // extern "C"
'''


def _compile_source(
    src: str,
    prefix: str,
    *,
    output_dir: str | Path | None,
    compiler: str | None,
    extra_flags: tuple[str, ...],
    quantization: str,
) -> EdgeCppArtifact:
    cc = compiler or shutil.which("g++") or shutil.which("clang++") or shutil.which("c++")
    if cc is None:
        raise RuntimeError("no C++20 compiler (g++/clang++) found in PATH")

    out_dir = Path(output_dir) if output_dir is not None else Path(tempfile.mkdtemp(prefix="tp_edge_cpp_"))
    out_dir.mkdir(parents=True, exist_ok=True)
    digest = hashlib.sha256(src.encode("utf-8")).hexdigest()
    src_path = out_dir / f"{prefix}_{digest[:10]}.cpp"
    lib_path = src_path.with_suffix(".so")
    src_path.write_text(src, encoding="utf-8")

    cmd = [
        cc,
        "-std=c++20",
        "-shared",
        "-fPIC",
        f"-I{HEADER_PATH.parent}",
        *extra_flags,
        str(src_path),
        "-o",
        str(lib_path),
    ]
    proc = subprocess.run(cmd, capture_output=True, text=True, check=False)
    if proc.returncode != 0:
        raise RuntimeError(f"edge_cpp compile failed:\n{proc.stderr}")

    lib = ctypes.CDLL(str(lib_path))
    lib.tp_edge_isa.restype = ctypes.c_char_p
    lib.tp_edge_scratch_bytes.restype = ctypes.c_int
    isa = lib.tp_edge_isa().decode("utf-8")
    scratch_bytes = int(lib.tp_edge_scratch_bytes())
    return EdgeCppArtifact(
        symbol="tp_edge_launch",
        source_path=src_path,
        library_path=lib_path,
        source_sha256=digest,
        isa_tag=isa,
        scratch_bytes=scratch_bytes,
        quantization=quantization,
    )


def compile_edge_cpp_swiglu(
    hidden_size: int,
    intermediate_size: int,
    *,
    output_dir: str | Path | None = None,
    eps: float = 1e-6,
    has_residual: bool = True,
    compiler: str | None = None,
    openmp: bool = True,
    extra_flags: tuple[str, ...] = ("-O3", "-march=native", "-ffp-contract=off"),
) -> EdgeCppArtifact:
    """Compile a static FP32 C++20 SwiGLU MLP kernel into a zero-Python C11 `.so`."""
    flags = (*extra_flags, "-fopenmp", "-Wl,-z,nodelete") if openmp else extra_flags
    src = emit_edge_cpp_swiglu_source(
        hidden_size, intermediate_size, eps=eps, has_residual=has_residual
    )
    return _compile_source(
        src,
        f"edge_swiglu_f32_{hidden_size}_{intermediate_size}",
        output_dir=output_dir,
        compiler=compiler,
        extra_flags=flags,
        quantization="fp32",
    )


def compile_edge_cpp_swiglu_q4_0(
    hidden_size: int,
    intermediate_size: int,
    *,
    output_dir: str | Path | None = None,
    eps: float = 1e-6,
    has_residual: bool = True,
    compiler: str | None = None,
    openmp: bool = True,
    extra_flags: tuple[str, ...] = ("-O3", "-march=native", "-ffp-contract=off"),
) -> EdgeCppArtifact:
    """Compile a static Q4_0 C++20 SwiGLU MLP kernel into a zero-Python C11 `.so`."""
    if hidden_size % 32 != 0 or intermediate_size % 32 != 0:
        raise ValueError("Q4_0 requires hidden_size and intermediate_size divisible by 32")
    flags = (*extra_flags, "-fopenmp", "-Wl,-z,nodelete") if openmp else extra_flags
    src = emit_edge_cpp_swiglu_q4_0_source(
        hidden_size, intermediate_size, eps=eps, has_residual=has_residual
    )
    return _compile_source(
        src,
        f"edge_swiglu_q4_{hidden_size}_{intermediate_size}",
        output_dir=output_dir,
        compiler=compiler,
        extra_flags=flags,
        quantization="q4_0",
    )


class EdgeCppRunner:
    """Zero-dependency ctypes runner for an FP32 ``EdgeCppArtifact``."""

    def __init__(self, artifact: EdgeCppArtifact) -> None:
        self.artifact = artifact
        self._lib = ctypes.CDLL(str(artifact.library_path))
        self._lib.tp_edge_launch.argtypes = [ctypes.POINTER(ctypes.c_void_p)]
        self._lib.tp_edge_launch.restype = ctypes.c_int
        self._scratch = np.empty(artifact.scratch_bytes // 4, dtype=np.float32)

    def __call__(
        self,
        x: np.ndarray,
        rms_w: np.ndarray,
        w_gu: np.ndarray,
        w_down: np.ndarray,
    ) -> np.ndarray:
        x_c = np.ascontiguousarray(x, dtype=np.float32)
        rms_c = np.ascontiguousarray(rms_w, dtype=np.float32)
        gu_c = np.ascontiguousarray(w_gu, dtype=np.float32)
        dn_c = np.ascontiguousarray(w_down, dtype=np.float32)
        out = np.empty(x_c.shape, dtype=np.float32)

        ptrs = (ctypes.c_void_p * 6)(
            x_c.ctypes.data,
            rms_c.ctypes.data,
            gu_c.ctypes.data,
            dn_c.ctypes.data,
            self._scratch.ctypes.data,
            out.ctypes.data,
        )
        rc = self._lib.tp_edge_launch(ptrs)
        if rc != 0:
            raise RuntimeError(f"tp_edge_launch failed with code {rc}")
        return out


class EdgeCppQ4Runner:
    """Zero-dependency ctypes runner for a Q4_0 quantized ``EdgeCppArtifact``."""

    def __init__(self, artifact: EdgeCppArtifact) -> None:
        self.artifact = artifact
        self._lib = ctypes.CDLL(str(artifact.library_path))
        self._lib.tp_edge_launch.argtypes = [ctypes.POINTER(ctypes.c_void_p)]
        self._lib.tp_edge_launch.restype = ctypes.c_int
        self._scratch = np.empty(artifact.scratch_bytes // 4, dtype=np.float32)

    def __call__(
        self,
        x: np.ndarray,
        rms_w: np.ndarray,
        w_gu_q: np.ndarray,
        w_gu_s: np.ndarray,
        w_dn_q: np.ndarray,
        w_dn_s: np.ndarray,
    ) -> np.ndarray:
        x_c = np.ascontiguousarray(x, dtype=np.float32)
        rms_c = np.ascontiguousarray(rms_w, dtype=np.float32)
        gu_q = np.ascontiguousarray(w_gu_q, dtype=np.uint8)
        gu_s = np.ascontiguousarray(w_gu_s, dtype=np.float32)
        dn_q = np.ascontiguousarray(w_dn_q, dtype=np.uint8)
        dn_s = np.ascontiguousarray(w_dn_s, dtype=np.float32)
        out = np.empty(x_c.shape, dtype=np.float32)

        ptrs = (ctypes.c_void_p * 8)(
            x_c.ctypes.data,
            rms_c.ctypes.data,
            gu_q.ctypes.data,
            gu_s.ctypes.data,
            dn_q.ctypes.data,
            dn_s.ctypes.data,
            self._scratch.ctypes.data,
            out.ctypes.data,
        )
        rc = self._lib.tp_edge_launch(ptrs)
        if rc != 0:
            raise RuntimeError(f"tp_edge_launch(Q4_0) failed with code {rc}")
        return out


__all__ = [
    "EdgeCppArtifact",
    "EdgeCppQ4Runner",
    "EdgeCppRunner",
    "HEADER_PATH",
    "compile_edge_cpp_swiglu",
    "compile_edge_cpp_swiglu_q4_0",
    "dequantize_q4_0_numpy",
    "emit_edge_cpp_swiglu_q4_0_source",
    "emit_edge_cpp_swiglu_source",
    "quantize_pack_q4_0_numpy",
]
