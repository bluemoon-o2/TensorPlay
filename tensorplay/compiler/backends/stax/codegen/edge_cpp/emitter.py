"""Ahead-of-time C++20 static micro-tensor codegen & native C11 launcher for edge targets."""

from __future__ import annotations

import ctypes
from dataclasses import dataclass
import hashlib
from pathlib import Path
import shutil
import subprocess
import tempfile
from typing import Any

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


def emit_edge_cpp_swiglu_source(
    hidden_size: int,
    intermediate_size: int,
    *,
    eps: float = 1e-6,
    has_residual: bool = True,
) -> str:
    """Generate a self-contained C++20 source file targeting ``tp_microtensor.hpp``."""
    res_lit = "true" if has_residual else "false"
    return f'''// Auto-generated TensorPlay Stax edge_cpp static kernel (C11 ABI)
#include "tp_microtensor.hpp"

extern "C" {{

int tp_edge_abi_version() {{ return 1; }}
const char* tp_edge_isa() {{ return TP_EDGE_ISA; }}
int tp_edge_scratch_bytes() {{ return ({hidden_size} + {intermediate_size}) * static_cast<int>(sizeof(float)); }}

// args: [0]=x(float[H]), [1]=rms_w(float[H]), [2]=w_gu(float[2*I*H]),
//       [3]=w_down(float[H*I]), [4]=scratch(float[H+I]), [5]=out(float[H])
int tp_edge_launch(void** args) {{
  if (!args) return -1;
  const float* x = static_cast<const float*>(args[0]);
  const float* rms_w = static_cast<const float*>(args[1]);
  const float* w_gu = static_cast<const float*>(args[2]);
  const float* w_down = static_cast<const float*>(args[3]);
  float* scratch = static_cast<float*>(args[4]);
  float* out = static_cast<float*>(args[5]);
  tensorplay::edge::swiglu_mlp_f32<{hidden_size}, {intermediate_size}>(
      x,
      rms_w,
      w_gu,
      w_down,
      scratch,
      scratch + {hidden_size},
      out,
      {eps!r}f,
      {res_lit});
  return 0;
}}

}}  // extern "C"
'''


def compile_edge_cpp_swiglu(
    hidden_size: int,
    intermediate_size: int,
    *,
    output_dir: str | Path | None = None,
    eps: float = 1e-6,
    has_residual: bool = True,
    compiler: str | None = None,
    extra_flags: tuple[str, ...] = ("-O3", "-march=native", "-ffp-contract=off"),
) -> EdgeCppArtifact:
    """Compile a static C++20 SwiGLU MLP kernel into a zero-Python C11 `.so`."""
    cc = compiler or shutil.which("g++") or shutil.which("clang++") or shutil.which("c++")
    if cc is None:
        raise RuntimeError("no C++20 compiler (g++/clang++) found in PATH")

    out_dir = Path(output_dir) if output_dir is not None else Path(tempfile.mkdtemp(prefix="tp_edge_cpp_"))
    out_dir.mkdir(parents=True, exist_ok=True)
    src = emit_edge_cpp_swiglu_source(
        hidden_size, intermediate_size, eps=eps, has_residual=has_residual
    )
    digest = hashlib.sha256(src.encode("utf-8")).hexdigest()
    src_path = out_dir / f"edge_swiglu_{hidden_size}_{intermediate_size}_{digest[:10]}.cpp"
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
    )


class EdgeCppRunner:
    """Zero-dependency ctypes runner for a compiled ``EdgeCppArtifact``."""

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


__all__ = [
    "EdgeCppArtifact",
    "EdgeCppRunner",
    "HEADER_PATH",
    "compile_edge_cpp_swiglu",
    "emit_edge_cpp_swiglu_source",
]
