"""Ahead-of-time C++20 static micro-tensor codegen & native C11 launcher for edge targets."""

from __future__ import annotations

import ctypes
from dataclasses import dataclass
import hashlib
import os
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
    target_abi: str = "host"


def detect_android_ndk() -> Path | None:
    """Locate an installed Android NDK root directory, or return ``None``."""
    for env_var in ("ANDROID_NDK_HOME", "ANDROID_NDK_ROOT"):
        raw = os.environ.get(env_var, "").strip()
        if raw and Path(raw).is_dir():
            return Path(raw)
    sdk_candidates = [
        os.environ.get("ANDROID_HOME", "").strip(),
        os.environ.get("ANDROID_SDK_ROOT", "").strip(),
        str(Path.home() / "Android" / "Sdk"),
    ]
    for sdk_raw in sdk_candidates:
        if not sdk_raw:
            continue
        ndk_parent = Path(sdk_raw) / "ndk"
        if not ndk_parent.is_dir():
            continue
        versions = sorted(
            (p for p in ndk_parent.iterdir() if p.is_dir()),
            key=lambda p: tuple(int(tok) if tok.isdigit() else 0 for tok in p.name.split(".")),
        )
        if versions:
            return versions[-1]
    return None


def resolve_android_compiler(
    abi: str = "arm64-v8a",
    api_level: int = 26,
    ndk_root: str | Path | None = None,
) -> tuple[Path, tuple[str, ...], str]:
    """Return ``(compiler_path, arch_flags, isa_tag)`` for Android NDK cross-compilation."""
    ndk = Path(ndk_root) if ndk_root is not None else detect_android_ndk()
    if ndk is None:
        raise RuntimeError(
            "Android NDK not found. Set ANDROID_NDK_HOME or install NDK under $ANDROID_HOME/ndk."
        )
    prebuilt = ndk / "toolchains" / "llvm" / "prebuilt"
    host_dirs = [p for p in prebuilt.iterdir() if p.is_dir()] if prebuilt.is_dir() else []
    if not host_dirs:
        raise RuntimeError(f"No LLVM prebuilt toolchain found under {prebuilt}")
    bin_dir = host_dirs[0] / "bin"

    if abi in ("arm64-v8a", "android-arm64", "arm64"):
        cc = bin_dir / f"aarch64-linux-android{api_level}-clang++"
        flags = (
            "-O3",
            "-march=armv8.2-a+dotprod+fp16",
            "-ffp-contract=off",
            "-fvisibility=hidden",
            "-ffunction-sections",
            "-fdata-sections",
            "-Wl,--gc-sections",
            "-static-libstdc++",
            "-lm",
        )
        isa_tag = "aarch64-neon-dotprod"
    elif abi in ("x86_64", "android-x86_64"):
        cc = bin_dir / f"x86_64-linux-android{api_level}-clang++"
        flags = (
            "-O3",
            "-ffp-contract=off",
            "-fvisibility=hidden",
            "-ffunction-sections",
            "-fdata-sections",
            "-Wl,--gc-sections",
            "-static-libstdc++",
            "-lm",
        )
        isa_tag = "x86_64-android"
    else:
        raise ValueError(f"Unsupported Android ABI '{abi}' (expected 'arm64-v8a' or 'x86_64')")

    if not cc.is_file():
        raise RuntimeError(f"Android NDK compiler not found: {cc}")
    return cc, flags, isa_tag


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

#define TP_EXPORT __attribute__((visibility("default")))

namespace {{
const float* g_rms_w = nullptr;
const float* g_w_gu = nullptr;
const float* g_w_down = nullptr;
alignas(64) thread_local float g_scratch[{hidden_size} + {intermediate_size}];
}}  // namespace

extern "C" {{

TP_EXPORT int tp_edge_abi_version() {{ return 1; }}
TP_EXPORT const char* tp_edge_isa() {{ return TP_EDGE_ISA; }}
TP_EXPORT int tp_edge_scratch_bytes() {{ return ({hidden_size} + {intermediate_size}) * static_cast<int>(sizeof(float)); }}

TP_EXPORT int aoti_set_constants(const void* const* constants) {{
  if (!constants) return -1;
  g_rms_w = static_cast<const float*>(constants[0]);
  g_w_gu = static_cast<const float*>(constants[1]);
  g_w_down = static_cast<const float*>(constants[2]);
  return 0;
}}

TP_EXPORT int aoti_entry(const void* const* inputs, void* const* outputs, const long* /*sizevars*/) {{
  if (!inputs || !outputs || !g_rms_w || !g_w_gu || !g_w_down) return -1;
  const float* x = static_cast<const float*>(inputs[0]);
  float* out = static_cast<float*>(outputs[0]);
  tensorplay::edge::swiglu_mlp_f32<{hidden_size}, {intermediate_size}>(
      x, g_rms_w, g_w_gu, g_w_down, g_scratch, g_scratch + {hidden_size}, out, {eps!r}f, {res_lit});
  return 0;
}}

TP_EXPORT int tp_edge_launch(void** args) {{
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

#define TP_EXPORT __attribute__((visibility("default")))

namespace {{
const float* g_rms_w = nullptr;
const uint8_t* g_w_gu_q = nullptr;
const float* g_w_gu_s = nullptr;
const uint8_t* g_w_dn_q = nullptr;
const float* g_w_dn_s = nullptr;
alignas(64) thread_local float g_scratch[{hidden_size} + {intermediate_size}];
}}  // namespace

extern "C" {{

TP_EXPORT int tp_edge_abi_version() {{ return 1; }}
TP_EXPORT const char* tp_edge_isa() {{ return TP_EDGE_ISA; }}
TP_EXPORT int tp_edge_scratch_bytes() {{ return ({hidden_size} + {intermediate_size}) * static_cast<int>(sizeof(float)); }}

TP_EXPORT int aoti_set_constants(const void* const* constants) {{
  if (!constants) return -1;
  g_rms_w = static_cast<const float*>(constants[0]);
  g_w_gu_q = static_cast<const uint8_t*>(constants[1]);
  g_w_gu_s = static_cast<const float*>(constants[2]);
  g_w_dn_q = static_cast<const uint8_t*>(constants[3]);
  g_w_dn_s = static_cast<const float*>(constants[4]);
  return 0;
}}

TP_EXPORT int aoti_entry(const void* const* inputs, void* const* outputs, const long* /*sizevars*/) {{
  if (!inputs || !outputs || !g_rms_w || !g_w_gu_q || !g_w_gu_s || !g_w_dn_q || !g_w_dn_s) return -1;
  const float* x = static_cast<const float*>(inputs[0]);
  float* out = static_cast<float*>(outputs[0]);
  tensorplay::edge::swiglu_mlp_q4_0_f32<{hidden_size}, {intermediate_size}>(
      x, g_rms_w, g_w_gu_q, g_w_gu_s, g_w_dn_q, g_w_dn_s, g_scratch, g_scratch + {hidden_size}, out, {eps!r}f, {res_lit});
  return 0;
}}

// args: [0]=x, [1]=rms_w, [2]=w_gu_q, [3]=w_gu_s, [4]=w_dn_q, [5]=w_dn_s, [6]=scratch, [7]=out
TP_EXPORT int tp_edge_launch(void** args) {{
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
    target: str = "host",
    api_level: int = 26,
    static_scratch_bytes: int | None = None,
) -> EdgeCppArtifact:
    cross_isa: str | None = None
    target_abi = "host"
    if target in ("android-arm64", "arm64-v8a", "android-x86_64"):
        android_cc, android_flags, cross_isa = resolve_android_compiler(
            abi=target, api_level=api_level
        )
        cc = compiler or str(android_cc)
        flags_to_use = android_flags
        target_abi = "android-arm64" if "arm64" in target else "android-x86_64"
    elif target == "host":
        cc = compiler or shutil.which("g++") or shutil.which("clang++") or shutil.which("c++")
        if cc is None:
            raise RuntimeError("no C++20 compiler (g++/clang++) found in PATH")
        flags_to_use = extra_flags
    else:
        raise ValueError(f"Unsupported edge_cpp target '{target}'")

    out_dir = Path(output_dir) if output_dir is not None else Path(tempfile.mkdtemp(prefix="tp_edge_cpp_"))
    out_dir.mkdir(parents=True, exist_ok=True)
    digest = hashlib.sha256(src.encode("utf-8")).hexdigest()
    suffix_tag = f"_{target_abi}" if target_abi != "host" else ""
    src_path = out_dir / f"{prefix}{suffix_tag}_{digest[:10]}.cpp"
    lib_path = src_path.with_suffix(".so")
    src_path.write_text(src, encoding="utf-8")

    cmd = [
        cc,
        "-std=c++20",
        "-shared",
        "-fPIC",
        f"-I{HEADER_PATH.parent}",
        str(src_path),
        *flags_to_use,
        "-o",
        str(lib_path),
    ]
    proc = subprocess.run(cmd, capture_output=True, text=True, check=False)
    if proc.returncode != 0:
        raise RuntimeError(f"edge_cpp compile failed:\n{proc.stderr}")

    if cross_isa is not None:
        isa = cross_isa
        scratch_bytes = int(static_scratch_bytes or 0)
    else:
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
        target_abi=target_abi,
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
    target: str = "host",
    api_level: int = 26,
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
        target=target,
        api_level=api_level,
        static_scratch_bytes=(hidden_size + intermediate_size) * 4,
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
    target: str = "host",
    api_level: int = 26,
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
        target=target,
        api_level=api_level,
        static_scratch_bytes=(hidden_size + intermediate_size) * 4,
    )


def _decoder_scratch_bytes(
    hidden_size: int,
    intermediate_size: int,
    num_heads: int,
    num_kv_heads: int,
    head_dim: int,
) -> int:
    q_dim = num_heads * head_dim
    kv_dim = num_kv_heads * head_dim
    return (hidden_size + 2 * q_dim + 2 * kv_dim + intermediate_size) * 4


def emit_edge_cpp_decoder_layer_source(
    hidden_size: int,
    intermediate_size: int,
    num_heads: int,
    num_kv_heads: int,
    head_dim: int,
    *,
    eps: float = 1e-6,
    rope_theta: float = 10000.0,
) -> str:
    """Generate a self-contained FP32 full LLM decoder layer C++20 kernel."""
    if num_heads % num_kv_heads != 0 or head_dim % 2 != 0:
        raise ValueError("num_heads must be divisible by num_kv_heads and head_dim even")
    return f'''// Auto-generated TensorPlay Stax edge_cpp mobile LLM decoder layer (FP32, C11 ABI)
#include "tp_microtensor.hpp"

#define TP_EXPORT __attribute__((visibility("default")))

extern "C" {{

TP_EXPORT int tp_edge_abi_version() {{ return 2; }}
TP_EXPORT const char* tp_edge_isa() {{ return TP_EDGE_ISA; }}
TP_EXPORT int tp_edge_scratch_bytes() {{
  return tensorplay::edge::decoder_scratch_floats<{hidden_size}, {intermediate_size}, {num_heads}, {num_kv_heads}, {head_dim}>()
         * static_cast<int>(sizeof(float));
}}

// args: [0]=x, [1]=attn_norm_w, [2]=w_q, [3]=w_k, [4]=w_v, [5]=w_o,
//       [6]=ffn_norm_w, [7]=w_gu, [8]=w_down, [9]=k_cache, [10]=v_cache,
//       [11]=scratch, [12]=out, [13]=meta_i32[2] {{max_seq, pos}}
TP_EXPORT int tp_edge_launch(void** args) {{
  if (!args) return -1;
  const int32_t* meta = static_cast<const int32_t*>(args[13]);
  tensorplay::edge::transformer_decoder_layer_f32<
      {hidden_size}, {intermediate_size}, {num_heads}, {num_kv_heads}, {head_dim}>(
      static_cast<const float*>(args[0]),
      static_cast<const float*>(args[1]),
      static_cast<const float*>(args[2]),
      static_cast<const float*>(args[3]),
      static_cast<const float*>(args[4]),
      static_cast<const float*>(args[5]),
      static_cast<const float*>(args[6]),
      static_cast<const float*>(args[7]),
      static_cast<const float*>(args[8]),
      static_cast<float*>(args[9]),
      static_cast<float*>(args[10]),
      static_cast<float*>(args[11]),
      static_cast<float*>(args[12]),
      meta[0],
      meta[1],
      {eps!r}f,
      {rope_theta!r}f);
  return 0;
}}

}}  // extern "C"
'''


def emit_edge_cpp_decoder_layer_q4_0_source(
    hidden_size: int,
    intermediate_size: int,
    num_heads: int,
    num_kv_heads: int,
    head_dim: int,
    *,
    eps: float = 1e-6,
    rope_theta: float = 10000.0,
) -> str:
    """Generate a self-contained Q4_0 full LLM decoder layer C++20 kernel."""
    q_dim = num_heads * head_dim
    if num_heads % num_kv_heads != 0 or head_dim % 2 != 0:
        raise ValueError("num_heads must be divisible by num_kv_heads and head_dim even")
    if hidden_size % 32 != 0 or intermediate_size % 32 != 0 or q_dim % 32 != 0:
        raise ValueError("Q4_0 decoder layer requires hidden_size, intermediate_size, and q_dim % 32 == 0")
    return f'''// Auto-generated TensorPlay Stax edge_cpp mobile LLM decoder layer (Q4_0, C11 ABI)
#include "tp_microtensor.hpp"

#define TP_EXPORT __attribute__((visibility("default")))

extern "C" {{

TP_EXPORT int tp_edge_abi_version() {{ return 2; }}
TP_EXPORT const char* tp_edge_isa() {{ return TP_EDGE_ISA; }}
TP_EXPORT int tp_edge_scratch_bytes() {{
  return tensorplay::edge::decoder_scratch_floats<{hidden_size}, {intermediate_size}, {num_heads}, {num_kv_heads}, {head_dim}>()
         * static_cast<int>(sizeof(float));
}}

// Also expose Q4_0 x Q8_0 dotprod micro-benchmark symbol for hardware verification.
TP_EXPORT float tp_edge_dot_q4_q8(
    const uint8_t* qw, const float* ws, const float* x, int n) {{
  alignas(64) int8_t xq[4096];
  alignas(64) float xs[128];
  if (n > 4096 || n % 32 != 0) return 0.0f;
  tensorplay::edge::quantize_row_q8_0(x, xq, xs, n);
  return tensorplay::edge::dot_q4_0_q8_0_f32(qw, ws, xq, xs, n);
}}

// args: [0]=x, [1]=attn_norm_w,
//       [2]=w_q_q, [3]=w_q_s, [4]=w_k_q, [5]=w_k_s, [6]=w_v_q, [7]=w_v_s,
//       [8]=w_o_q, [9]=w_o_s, [10]=ffn_norm_w,
//       [11]=w_gu_q, [12]=w_gu_s, [13]=w_dn_q, [14]=w_dn_s,
//       [15]=k_cache, [16]=v_cache, [17]=scratch, [18]=out, [19]=meta_i32[2] {{max_seq, pos}}
TP_EXPORT int tp_edge_launch(void** args) {{
  if (!args) return -1;
  const int32_t* meta = static_cast<const int32_t*>(args[19]);
  tensorplay::edge::transformer_decoder_layer_q4_0_f32<
      {hidden_size}, {intermediate_size}, {num_heads}, {num_kv_heads}, {head_dim}>(
      static_cast<const float*>(args[0]),
      static_cast<const float*>(args[1]),
      static_cast<const uint8_t*>(args[2]), static_cast<const float*>(args[3]),
      static_cast<const uint8_t*>(args[4]), static_cast<const float*>(args[5]),
      static_cast<const uint8_t*>(args[6]), static_cast<const float*>(args[7]),
      static_cast<const uint8_t*>(args[8]), static_cast<const float*>(args[9]),
      static_cast<const float*>(args[10]),
      static_cast<const uint8_t*>(args[11]), static_cast<const float*>(args[12]),
      static_cast<const uint8_t*>(args[13]), static_cast<const float*>(args[14]),
      static_cast<float*>(args[15]),
      static_cast<float*>(args[16]),
      static_cast<float*>(args[17]),
      static_cast<float*>(args[18]),
      meta[0],
      meta[1],
      {eps!r}f,
      {rope_theta!r}f);
  return 0;
}}

}}  // extern "C"
'''


def compile_edge_cpp_decoder_layer(
    hidden_size: int,
    intermediate_size: int,
    num_heads: int,
    num_kv_heads: int,
    head_dim: int,
    *,
    output_dir: str | Path | None = None,
    eps: float = 1e-6,
    rope_theta: float = 10000.0,
    compiler: str | None = None,
    openmp: bool = True,
    extra_flags: tuple[str, ...] = ("-O3", "-march=native", "-ffp-contract=off"),
    target: str = "host",
    api_level: int = 26,
) -> EdgeCppArtifact:
    """Compile a full FP32 mobile LLM decoder layer (host or Android arm64-v8a)."""
    flags = (*extra_flags, "-fopenmp", "-Wl,-z,nodelete") if openmp else extra_flags
    src = emit_edge_cpp_decoder_layer_source(
        hidden_size,
        intermediate_size,
        num_heads,
        num_kv_heads,
        head_dim,
        eps=eps,
        rope_theta=rope_theta,
    )
    return _compile_source(
        src,
        f"edge_decoder_f32_h{hidden_size}_i{intermediate_size}",
        output_dir=output_dir,
        compiler=compiler,
        extra_flags=flags,
        quantization="fp32",
        target=target,
        api_level=api_level,
        static_scratch_bytes=_decoder_scratch_bytes(
            hidden_size, intermediate_size, num_heads, num_kv_heads, head_dim
        ),
    )


def compile_edge_cpp_decoder_layer_q4_0(
    hidden_size: int,
    intermediate_size: int,
    num_heads: int,
    num_kv_heads: int,
    head_dim: int,
    *,
    output_dir: str | Path | None = None,
    eps: float = 1e-6,
    rope_theta: float = 10000.0,
    compiler: str | None = None,
    openmp: bool = True,
    extra_flags: tuple[str, ...] = ("-O3", "-march=native", "-ffp-contract=off"),
    target: str = "host",
    api_level: int = 26,
) -> EdgeCppArtifact:
    """Compile a full Q4_0 mobile LLM decoder layer (host or Android arm64-v8a)."""
    flags = (*extra_flags, "-fopenmp", "-Wl,-z,nodelete") if openmp else extra_flags
    src = emit_edge_cpp_decoder_layer_q4_0_source(
        hidden_size,
        intermediate_size,
        num_heads,
        num_kv_heads,
        head_dim,
        eps=eps,
        rope_theta=rope_theta,
    )
    return _compile_source(
        src,
        f"edge_decoder_q4_h{hidden_size}_i{intermediate_size}",
        output_dir=output_dir,
        compiler=compiler,
        extra_flags=flags,
        quantization="q4_0",
        target=target,
        api_level=api_level,
        static_scratch_bytes=_decoder_scratch_bytes(
            hidden_size, intermediate_size, num_heads, num_kv_heads, head_dim
        ),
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


class EdgeCppDecoderRunner:
    """Zero-dependency ctypes runner for a full FP32 mobile LLM decoder layer."""

    def __init__(self, artifact: EdgeCppArtifact) -> None:
        self.artifact = artifact
        self._lib = ctypes.CDLL(str(artifact.library_path))
        self._lib.tp_edge_launch.argtypes = [ctypes.POINTER(ctypes.c_void_p)]
        self._lib.tp_edge_launch.restype = ctypes.c_int
        self._scratch = np.empty(artifact.scratch_bytes // 4, dtype=np.float32)

    def __call__(
        self,
        x: np.ndarray,
        attn_norm_w: np.ndarray,
        w_q: np.ndarray,
        w_k: np.ndarray,
        w_v: np.ndarray,
        w_o: np.ndarray,
        ffn_norm_w: np.ndarray,
        w_gu: np.ndarray,
        w_down: np.ndarray,
        k_cache: np.ndarray,
        v_cache: np.ndarray,
        *,
        pos: int,
    ) -> np.ndarray:
        x_c = np.ascontiguousarray(x, dtype=np.float32)
        an_c = np.ascontiguousarray(attn_norm_w, dtype=np.float32)
        wq_c = np.ascontiguousarray(w_q, dtype=np.float32)
        wk_c = np.ascontiguousarray(w_k, dtype=np.float32)
        wv_c = np.ascontiguousarray(w_v, dtype=np.float32)
        wo_c = np.ascontiguousarray(w_o, dtype=np.float32)
        fn_c = np.ascontiguousarray(ffn_norm_w, dtype=np.float32)
        gu_c = np.ascontiguousarray(w_gu, dtype=np.float32)
        dn_c = np.ascontiguousarray(w_down, dtype=np.float32)
        if not k_cache.flags["C_CONTIGUOUS"] or not v_cache.flags["C_CONTIGUOUS"]:
            raise ValueError("k_cache and v_cache must be C-contiguous float32 arrays")
        max_seq = int(k_cache.shape[1])
        meta = np.array([max_seq, int(pos)], dtype=np.int32)
        out = np.empty(x_c.shape, dtype=np.float32)

        ptrs = (ctypes.c_void_p * 14)(
            x_c.ctypes.data,
            an_c.ctypes.data,
            wq_c.ctypes.data,
            wk_c.ctypes.data,
            wv_c.ctypes.data,
            wo_c.ctypes.data,
            fn_c.ctypes.data,
            gu_c.ctypes.data,
            dn_c.ctypes.data,
            k_cache.ctypes.data,
            v_cache.ctypes.data,
            self._scratch.ctypes.data,
            out.ctypes.data,
            meta.ctypes.data,
        )
        rc = self._lib.tp_edge_launch(ptrs)
        if rc != 0:
            raise RuntimeError(f"tp_edge_launch(decoder FP32) failed with code {rc}")
        return out


class EdgeCppDecoderQ4Runner:
    """Zero-dependency ctypes runner for a full Q4_0 mobile LLM decoder layer."""

    def __init__(self, artifact: EdgeCppArtifact) -> None:
        self.artifact = artifact
        self._lib = ctypes.CDLL(str(artifact.library_path))
        self._lib.tp_edge_launch.argtypes = [ctypes.POINTER(ctypes.c_void_p)]
        self._lib.tp_edge_launch.restype = ctypes.c_int
        self._lib.tp_edge_dot_q4_q8.argtypes = [
            ctypes.c_void_p,
            ctypes.c_void_p,
            ctypes.c_void_p,
            ctypes.c_int,
        ]
        self._lib.tp_edge_dot_q4_q8.restype = ctypes.c_float
        self._scratch = np.empty(artifact.scratch_bytes // 4, dtype=np.float32)

    def dot_q4_q8(self, qw: np.ndarray, ws: np.ndarray, x: np.ndarray) -> float:
        qw_c = np.ascontiguousarray(qw, dtype=np.uint8)
        ws_c = np.ascontiguousarray(ws, dtype=np.float32)
        x_c = np.ascontiguousarray(x, dtype=np.float32)
        return float(
            self._lib.tp_edge_dot_q4_q8(
                qw_c.ctypes.data, ws_c.ctypes.data, x_c.ctypes.data, int(x_c.size)
            )
        )

    def __call__(
        self,
        x: np.ndarray,
        attn_norm_w: np.ndarray,
        w_q_q: np.ndarray,
        w_q_s: np.ndarray,
        w_k_q: np.ndarray,
        w_k_s: np.ndarray,
        w_v_q: np.ndarray,
        w_v_s: np.ndarray,
        w_o_q: np.ndarray,
        w_o_s: np.ndarray,
        ffn_norm_w: np.ndarray,
        w_gu_q: np.ndarray,
        w_gu_s: np.ndarray,
        w_dn_q: np.ndarray,
        w_dn_s: np.ndarray,
        k_cache: np.ndarray,
        v_cache: np.ndarray,
        *,
        pos: int,
    ) -> np.ndarray:
        x_c = np.ascontiguousarray(x, dtype=np.float32)
        an_c = np.ascontiguousarray(attn_norm_w, dtype=np.float32)
        fn_c = np.ascontiguousarray(ffn_norm_w, dtype=np.float32)
        wq_q = np.ascontiguousarray(w_q_q, dtype=np.uint8)
        wq_s = np.ascontiguousarray(w_q_s, dtype=np.float32)
        wk_q = np.ascontiguousarray(w_k_q, dtype=np.uint8)
        wk_s = np.ascontiguousarray(w_k_s, dtype=np.float32)
        wv_q = np.ascontiguousarray(w_v_q, dtype=np.uint8)
        wv_s = np.ascontiguousarray(w_v_s, dtype=np.float32)
        wo_q = np.ascontiguousarray(w_o_q, dtype=np.uint8)
        wo_s = np.ascontiguousarray(w_o_s, dtype=np.float32)
        gu_q = np.ascontiguousarray(w_gu_q, dtype=np.uint8)
        gu_s = np.ascontiguousarray(w_gu_s, dtype=np.float32)
        dn_q = np.ascontiguousarray(w_dn_q, dtype=np.uint8)
        dn_s = np.ascontiguousarray(w_dn_s, dtype=np.float32)
        if not k_cache.flags["C_CONTIGUOUS"] or not v_cache.flags["C_CONTIGUOUS"]:
            raise ValueError("k_cache and v_cache must be C-contiguous float32 arrays")
        max_seq = int(k_cache.shape[1])
        meta = np.array([max_seq, int(pos)], dtype=np.int32)
        out = np.empty(x_c.shape, dtype=np.float32)

        ptrs = (ctypes.c_void_p * 20)(
            x_c.ctypes.data,
            an_c.ctypes.data,
            wq_q.ctypes.data,
            wq_s.ctypes.data,
            wk_q.ctypes.data,
            wk_s.ctypes.data,
            wv_q.ctypes.data,
            wv_s.ctypes.data,
            wo_q.ctypes.data,
            wo_s.ctypes.data,
            fn_c.ctypes.data,
            gu_q.ctypes.data,
            gu_s.ctypes.data,
            dn_q.ctypes.data,
            dn_s.ctypes.data,
            k_cache.ctypes.data,
            v_cache.ctypes.data,
            self._scratch.ctypes.data,
            out.ctypes.data,
            meta.ctypes.data,
        )
        rc = self._lib.tp_edge_launch(ptrs)
        if rc != 0:
            raise RuntimeError(f"tp_edge_launch(decoder Q4_0) failed with code {rc}")
        return out


__all__ = [
    "EdgeCppArtifact",
    "EdgeCppDecoderQ4Runner",
    "EdgeCppDecoderRunner",
    "EdgeCppQ4Runner",
    "EdgeCppRunner",
    "HEADER_PATH",
    "compile_edge_cpp_decoder_layer",
    "compile_edge_cpp_decoder_layer_q4_0",
    "compile_edge_cpp_swiglu",
    "compile_edge_cpp_swiglu_q4_0",
    "dequantize_q4_0_numpy",
    "detect_android_ndk",
    "emit_edge_cpp_decoder_layer_q4_0_source",
    "emit_edge_cpp_decoder_layer_source",
    "emit_edge_cpp_swiglu_q4_0_source",
    "emit_edge_cpp_swiglu_source",
    "quantize_pack_q4_0_numpy",
    "resolve_android_compiler",
]
