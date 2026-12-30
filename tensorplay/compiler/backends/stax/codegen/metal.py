# Copyright 2026 TensorPlay Authors
# SPDX-License-Identifier: Apache-2.0
"""Stax Gen-3 Metal Shading Language (MSL 3.2 / 4.0) codegen, scheduler, and launcher.

Provides:
  - :class:`MetalCodegen` & :func:`compile_fused_pointwise`: standalone MSL
    vectorized pointwise (``float4``/``half4``/``bfloat4``) kernel emitter.
  - :class:`MetalScheduling`, :class:`MetalKernel`, :class:`MetalOpOverrides`,
    and :class:`StaxMetalKernelRunner`: full Stax ``tp.compile(..., backend="stax")``
    scheduling and MSL codegen backend for Apple Silicon ``"mps"`` devices,
    fusing pointwise and row-reduction subgraphs into vectorized Metal shaders
    compiled via ``tp.mps.compile_shader`` and dispatched via
    ``tp.mps.launch_compiled_shader``.
  - :class:`MetalDeviceOpOverrides`: Apple Silicon MPS stream and guard hooks.
"""

from __future__ import annotations

import contextlib
from dataclasses import dataclass, field
import hashlib
import math
import re
import struct
import threading
from typing import Any, Callable, Sequence

import sympy
from sympy.printing.precedence import PRECEDENCE

import tensorplay as tp

from ..loops import V
from ..scheduler import BaseScheduling, FusedSchedulerNode, SchedulerNode
from ..target_registry import TargetSpec, detect_active_target
from ..utils import IndentedBuffer, OrderedSet, sympy_product
from .common import (
    BackendFeature,
    CSEVariable,
    DeviceOpOverrides,
    Kernel,
    OpOverrides,
    PythonPrinter,
    get_scheduling_for_device,
    register_backend_for_device,
    register_device_op_overrides,
)

__all__ = [
    "CompiledMetalKernel",
    "MetalCodegen",
    "MetalDeviceOpOverrides",
    "MetalKernel",
    "MetalKernelSpec",
    "MetalOpOverrides",
    "MetalScheduling",
    "StaxMetalKernelRunner",
    "UnsupportedMetalKernel",
    "compile_and_cache_msl",
    "compile_fused_pointwise",
    "compile_stax_metal_kernel",
    "has_metal_shader_launcher",
    "register_metal_backend",
]

_MSL_DTYPE_MAP: dict[Any, str] = {
    "float32": "float",
    "float": "float",
    "float16": "half",
    "half": "half",
    "bfloat16": "bfloat",
    "bfloat": "bfloat",
    "int32": "int",
    "int": "int",
    "int64": "long",
    "long": "long",
    "int16": "short",
    "short": "short",
    "uint8": "uchar",
    "int8": "char",
    "uint16": "ushort",
    "uint32": "uint",
    "uint64": "ulong",
    "bool": "bool",
}

_UNSUPPORTED_MSL_DTYPES = frozenset(
    ("float64", "double", "complex64", "complex128", "cfloat", "cdouble")
)

_VECTORIZABLE_MSL_TYPES = frozenset(("float", "half", "bfloat"))

_POINTWISE_UNARY_OPS: dict[str, str] = {
    "neg": "(-({x}))",
    "abs": "metal::abs({x})",
    "exp": "metal::exp({x})",
    "log": "metal::log({x})",
    "sqrt": "metal::sqrt({x})",
    "rsqrt": "metal::rsqrt({x})",
    "sin": "metal::sin({x})",
    "cos": "metal::cos({x})",
    "tanh": "metal::tanh({x})",
    "relu": "metal::max({x}, {zero})",
    "sigmoid": "({one} / ({one} + metal::exp(-({x}))))",
    "silu": "(({x}) / ({one} + metal::exp(-({x}))))",
    "gelu": (
        "(0.5f * ({x}) * ({one} + metal::tanh("
        "0.7978845608f * (({x}) + 0.044715f * ({x}) * ({x}) * ({x})))))"
    ),
    "square": "(({x}) * ({x}))",
    "reciprocal": "({one} / ({x}))",
}

_POINTWISE_BINARY_OPS: dict[str, str] = {
    "add": "(({a}) + ({b}))",
    "sub": "(({a}) - ({b}))",
    "mul": "(({a}) * ({b}))",
    "div": "(({a}) / ({b}))",
    "max": "metal::max({a}, {b})",
    "min": "metal::min({a}, {b})",
    "swiglu": "((({a}) / ({one} + metal::exp(-({a})))) * ({b}))",
}

_COMPILED_CACHE_LOCK = threading.RLock()
_COMPILED_SHADER_CACHE: dict[str, tuple[str, ...]] = {}
_POINTWISE_KERNEL_CACHE: dict[tuple[Any, ...], "CompiledMetalKernel"] = {}
_STAX_RUNNER_CACHE: dict[tuple[Any, ...], "StaxMetalKernelRunner"] = {}

_MSL_HELPERS_PREAMBLE = """#include <metal_stdlib>
using namespace metal;

template <typename A, typename B>
inline auto _stax_max(A a, B b) -> decltype(a + b) {
    using R = decltype(a + b);
    R ra = static_cast<R>(a);
    R rb = static_cast<R>(b);
    return (ra > rb) ? ra : rb;
}

template <typename A, typename B>
inline auto _stax_min(A a, B b) -> decltype(a + b) {
    using R = decltype(a + b);
    R ra = static_cast<R>(a);
    R rb = static_cast<R>(b);
    return (ra < rb) ? ra : rb;
}

template <typename A, typename B>
inline auto _stax_where(bool c, A a, B b) -> decltype(a + b) {
    using R = decltype(a + b);
    return c ? static_cast<R>(a) : static_cast<R>(b);
}

inline float _stax_sigmoid(float x) {
    return 1.0f / (1.0f + metal::exp(-x));
}

inline float _stax_expm1(float x) {
    return (metal::fabs(x) < 1e-4f) ? (x + 0.5f * x * x) : (metal::exp(x) - 1.0f);
}

inline float _stax_log1p(float x) {
    return (metal::fabs(x) < 1e-4f) ? (x - 0.5f * x * x) : metal::log(1.0f + x);
}

inline float _stax_erf(float x) {
    float sign = (x < 0.0f) ? -1.0f : 1.0f;
    float ax = metal::fabs(x);
    float t = 1.0f / (1.0f + 0.3275911f * ax);
    float poly = (((((1.061405429f * t - 1.453152027f) * t) + 1.421413741f) * t
                  - 0.284496736f) * t + 0.254829592f) * t;
    return sign * (1.0f - poly * metal::exp(-ax * ax));
}

inline long _stax_floordiv_i(long a, long b) {
    long q = a / b;
    long r = a % b;
    return (r != 0 && ((r < 0) != (b < 0))) ? (q - 1) : q;
}

inline long _stax_mod_i(long a, long b) {
    long r = a % b;
    return (r != 0 && ((r < 0) != (b < 0))) ? (r + b) : r;
}
"""


class UnsupportedMetalKernel(NotImplementedError):
    """Raised when a Stax IR node cannot be lowered cleanly to MSL."""


def _to_msl_type(dtype: Any) -> str:
    if hasattr(dtype, "__str__"):
        key = str(dtype).split(".")[-1].lower()
    else:
        key = str(dtype).lower()
    if key in _UNSUPPORTED_MSL_DTYPES:
        raise UnsupportedMetalKernel(
            f"Metal Shading Language does not support dtype {dtype!r}"
        )
    msl_t = _MSL_DTYPE_MAP.get(key)
    if msl_t is None:
        raise UnsupportedMetalKernel(
            f"Unsupported dtype for Metal codegen: {dtype!r}"
        )
    return msl_t


def _uses_fp32_accum(msl_type: str) -> bool:
    return msl_type in ("half", "bfloat")


def _msl_compute_type(msl_type: str) -> str:
    return "float" if _uses_fp32_accum(msl_type) else msl_type


def has_metal_shader_launcher() -> bool:
    """Return ``True`` if the native ``launch_compiled_shader`` binding is exposed."""
    mps_c = getattr(getattr(tp, "_C", None), "_mps", None)
    if mps_c is not None and callable(getattr(mps_c, "launch_compiled_shader", None)):
        return True
    mps_py = getattr(tp, "mps", None)
    return mps_py is not None and callable(getattr(mps_py, "launch_compiled_shader", None))


def _resolve_launcher() -> Callable[..., Any] | None:
    mps_c = getattr(getattr(tp, "_C", None), "_mps", None)
    if mps_c is not None:
        fn = getattr(mps_c, "launch_compiled_shader", None)
        if callable(fn):
            return fn
    mps_py = getattr(tp, "mps", None)
    if mps_py is not None:
        fn = getattr(mps_py, "launch_compiled_shader", None)
        if callable(fn):
            return fn
    return None


def compile_and_cache_msl(source: str) -> tuple[str, ...]:
    """Compile MSL source once per unique content hash via ``tp.mps.compile_shader``."""
    digest = hashlib.sha256(source.encode("utf-8")).hexdigest()
    with _COMPILED_CACHE_LOCK:
        cached = _COMPILED_SHADER_CACHE.get(digest)
        if cached is not None:
            return cached
        fn_names = tuple(tp.mps.compile_shader(source))
        _COMPILED_SHADER_CACHE[digest] = fn_names
        return fn_names


def _emit_pointwise_ssa_body(
    ops: Sequence[tuple[str, Sequence[str], str]],
    input_names: Sequence[str],
    calc_t: str,
    *,
    vectorized: bool,
    indent: str,
) -> tuple[list[str], str]:
    """Emit SSA pointwise statements with safe variable resolution & rebinding."""
    zero_lit = "float4(0.0f)" if vectorized else "0.0f"
    one_lit = "float4(1.0f)" if vectorized else "1.0f"

    defined_vars: dict[str, str] = {inp: f"v_{inp}" for inp in input_names}
    declared_c_names: set[str] = set(defined_vars.values())
    last_var = f"v_{input_names[0]}" if input_names else zero_lit
    lines: list[str] = []

    for step_idx, (op_kind, args, dst) in enumerate(ops):
        resolved: list[str] = []
        for a in args:
            if isinstance(a, (int, float)):
                lit = f"{float(a)}f"
                resolved.append(f"float4({lit})" if vectorized else lit)
            elif a in defined_vars:
                resolved.append(defined_vars[a])
            else:
                resolved.append(str(a))

        if op_kind in _POINTWISE_UNARY_OPS:
            expr = _POINTWISE_UNARY_OPS[op_kind].format(
                x=resolved[0], zero=zero_lit, one=one_lit
            )
        elif op_kind in _POINTWISE_BINARY_OPS:
            expr = _POINTWISE_BINARY_OPS[op_kind].format(
                a=resolved[0], b=resolved[1], zero=zero_lit, one=one_lit
            )
        elif op_kind == "fma":
            expr = f"metal::fma({resolved[0]}, {resolved[1]}, {resolved[2]})"
        elif op_kind == "clamp":
            expr = f"metal::clamp({resolved[0]}, {resolved[1]}, {resolved[2]})"
        else:
            raise ValueError(f"Unsupported Metal pointwise op: {op_kind!r}")

        base_name = dst if dst.startswith("t_") else f"t_{dst}"
        if base_name in declared_c_names:
            c_name = f"t_{step_idx}_{dst}"
        else:
            c_name = base_name
        declared_c_names.add(c_name)
        defined_vars[dst] = c_name
        lines.append(f"{indent}{calc_t} {c_name} = {expr};")
        last_var = c_name

    return lines, last_var


@dataclass(frozen=True)
class MetalKernelSpec:
    """Metadata describing a generated Stax Metal compute kernel."""

    function_name: str
    source: str
    kind: str  # "pointwise", "reduction", "gemm_mpp", "gemm_simdgroup", "attention"
    input_names: tuple[str, ...]
    output_names: tuple[str, ...]
    scalar_types: tuple[str, ...] = ("uint",)
    threads_per_threadgroup: tuple[int, int, int] = (256, 1, 1)
    msl_version: str = "3.2"
    uses_metal4_mpp: bool = False
    vector_width: int = 1


@dataclass
class CompiledMetalKernel:
    """Compiled MSL compute shader with cached pipeline registration and launcher."""

    spec: MetalKernelSpec
    compiled_functions: tuple[str, ...] = field(default_factory=tuple)
    eager_fallback: Callable[..., Any] | None = None
    _launcher_cache: Callable[..., Any] | None = field(default=None, init=False, repr=False)
    _cached_numel: int = field(default=-1, init=False, repr=False)
    _cached_numel_bytes: list[bytes] = field(default_factory=list, init=False, repr=False)
    _cached_grid: tuple[int, int, int] = field(default=(1, 1, 1), init=False, repr=False)
    _cached_tg: tuple[int, int, int] = field(default=(256, 1, 1), init=False, repr=False)

    @property
    def name(self) -> str:
        return self.spec.function_name

    def ensure_compiled(self) -> tuple[str, ...]:
        if not self.compiled_functions and hasattr(tp, "mps") and tp.mps.is_available():
            self.compiled_functions = compile_and_cache_msl(self.spec.source)
        return self.compiled_functions

    def _get_launcher(self) -> Callable[..., Any] | None:
        if self._launcher_cache is None:
            self._launcher_cache = _resolve_launcher()
        return self._launcher_cache

    def launch(
        self,
        buffers: Sequence[tp.Tensor],
        scalars: Sequence[bytes | int | float] = (),
        *,
        grid: tuple[int, int, int] | None = None,
        threadgroup: tuple[int, int, int] | None = None,
        dispatch_threadgroups: bool = False,
        stream_id: int | None = None,
    ) -> bool:
        """Dispatch the compiled Metal shader; returns ``False`` if launcher unavailable."""
        launcher = self._get_launcher()
        if launcher is None or not (hasattr(tp, "mps") and tp.mps.is_available()):
            return False

        self.ensure_compiled()
        packed_scalars: list[bytes] = []
        for idx, item in enumerate(scalars):
            if isinstance(item, (bytes, bytearray)):
                packed_scalars.append(bytes(item))
            elif isinstance(item, float):
                packed_scalars.append(struct.pack("<f", item))
            else:
                st = (
                    self.spec.scalar_types[idx]
                    if idx < len(self.spec.scalar_types)
                    else "uint"
                )
                fmt = "<I" if st == "uint" else "<i" if st == "int" else "<q"
                packed_scalars.append(struct.pack(fmt, int(item)))

        tg = threadgroup or self.spec.threads_per_threadgroup
        if grid is None:
            numel = int(buffers[-1].numel()) if buffers else 1
            vw = max(1, int(self.spec.vector_width))
            n_threads = max(1, (numel + vw - 1) // vw)
            grid = (n_threads, 1, 1)
            if not dispatch_threadgroups and tg[0] > n_threads:
                tg = (n_threads, 1, 1)

        sid = -1 if stream_id is None else int(stream_id)
        launcher(
            self.spec.function_name,
            list(buffers),
            packed_scalars,
            grid,
            tg,
            bool(dispatch_threadgroups),
            sid,
        )
        return True

    def run(
        self,
        *inputs: tp.Tensor,
        out: tp.Tensor | None = None,
        stream_id: int = -1,
    ) -> tp.Tensor:
        """Fast low-overhead dispatch for fused pointwise kernels."""
        if not inputs:
            raise ValueError(f"CompiledMetalKernel {self.name!r} requires at least one input tensor")

        first = inputs[0]
        launcher = self._get_launcher()
        if launcher is None or not first.device.is_mps():
            if self.eager_fallback is not None:
                return self.eager_fallback(*inputs)
            raise RuntimeError(
                f"CompiledMetalKernel {self.name!r} cannot launch: native MPS launcher unavailable"
            )

        if not self.compiled_functions:
            self.ensure_compiled()

        numel = int(first.numel())
        vw = max(1, int(self.spec.vector_width))
        result = tp.empty_like(first) if out is None else out
        if numel == 0:
            return result
        if not result.is_contiguous() or (vw > 1 and result.storage_offset() % vw != 0):
            raise ValueError(
                f"CompiledMetalKernel {self.name!r}: 'out' tensor must be contiguous "
                f"with storage_offset divisible by {vw}"
            )

        bufs: list[tp.Tensor] = [
            t if (t.is_contiguous() and (vw == 1 or t.storage_offset() % vw == 0))
            else t.contiguous().clone()
            for t in inputs
        ]
        bufs.append(result)

        if numel != self._cached_numel:
            n_threads = max(1, (numel + vw - 1) // vw)
            max_tg = int(self.spec.threads_per_threadgroup[0])
            tg_x = max(1, min(max_tg, n_threads))
            self._cached_numel = numel
            self._cached_numel_bytes = [struct.pack("<I", numel)]
            self._cached_grid = (n_threads, 1, 1)
            self._cached_tg = (tg_x, 1, 1)

        launcher(
            self.spec.function_name,
            bufs,
            self._cached_numel_bytes,
            self._cached_grid,
            self._cached_tg,
            False,
            int(stream_id),
        )
        return result

    def __call__(self, *args: Any, **kwargs: Any) -> Any:
        if self.spec.kind == "pointwise" and args and isinstance(args[0], tp.Tensor):
            return self.run(*args, **kwargs)
        if self.eager_fallback is not None:
            return self.eager_fallback(*args, **kwargs)
        raise RuntimeError(
            f"CompiledMetalKernel {self.name!r} requires explicit launch() or eager_fallback"
        )


class StaxMetalKernelRunner:
    """Fast runtime callable invoked by Stax-generated Python wrappers on MPS."""

    def __init__(
        self,
        function_name: str,
        source: str,
        *,
        num_buffers: int,
        scalar_types: tuple[str, ...] = ("uint",),
        vector_width: int = 1,
        threads_per_threadgroup: tuple[int, int, int] = (256, 1, 1),
        dispatch_threadgroups: bool = False,
        readonly_buffer_mask: tuple[bool, ...] = (),
    ) -> None:
        self.function_name = function_name
        self.source = source
        self.num_buffers = int(num_buffers)
        self.scalar_types = tuple(scalar_types)
        self.num_scalars = len(self.scalar_types)
        self.vector_width = max(1, int(vector_width))
        self.threads_per_threadgroup = tuple(int(v) for v in threads_per_threadgroup)
        self.dispatch_threadgroups = bool(dispatch_threadgroups)
        self.readonly_buffer_mask = tuple(readonly_buffer_mask)
        self._compiled_fns: tuple[str, ...] = ()
        self._launcher = _resolve_launcher()
        self._last_scalar_key: tuple[int, ...] | None = None
        self._last_packed: list[bytes] = []
        self._last_grid: tuple[int, int, int] = (1, 1, 1)
        self._last_tg: tuple[int, int, int] = self.threads_per_threadgroup

        if hasattr(tp, "mps") and tp.mps.is_available():
            self._compiled_fns = compile_and_cache_msl(source)

    def _pack_and_plan(
        self, scalar_vals: tuple[int, ...]
    ) -> tuple[list[bytes], tuple[int, int, int], tuple[int, int, int], bool]:
        if scalar_vals == self._last_scalar_key:
            empty = (
                scalar_vals[0] <= 0
                if scalar_vals
                else False
            )
            return self._last_packed, self._last_grid, self._last_tg, empty

        packed: list[bytes] = []
        for idx, val in enumerate(scalar_vals):
            st = self.scalar_types[idx] if idx < len(self.scalar_types) else "uint"
            if st == "uint":
                packed.append(struct.pack("<I", max(0, int(val))))
            elif st == "int":
                packed.append(struct.pack("<i", int(val)))
            else:
                packed.append(struct.pack("<q", int(val)))

        max_tg = self.threads_per_threadgroup[0]
        if self.dispatch_threadgroups:
            num_rows = int(scalar_vals[0]) if len(scalar_vals) >= 1 else 1
            rnumel = int(scalar_vals[1]) if len(scalar_vals) >= 2 else 1
            if num_rows <= 0:
                return packed, (0, 1, 1), (32, 1, 1), True
            pow2 = 1 << max(0, rnumel - 1).bit_length()
            tg_x = max(32, min(max_tg, pow2))
            grid = (num_rows, 1, 1)
            tg = (tg_x, 1, 1)
        else:
            numel = int(scalar_vals[0]) if scalar_vals else 1
            if numel <= 0:
                return packed, (0, 1, 1), (1, 1, 1), True
            n_threads = max(1, (numel + self.vector_width - 1) // self.vector_width)
            tg_x = max(1, min(max_tg, n_threads))
            grid = (n_threads, 1, 1)
            tg = (tg_x, 1, 1)

        self._last_scalar_key = scalar_vals
        self._last_packed = packed
        self._last_grid = grid
        self._last_tg = tg
        return packed, grid, tg, False

    def __call__(self, *args: Any) -> None:
        launcher = self._launcher
        if launcher is None:
            launcher = _resolve_launcher()
            if launcher is None:
                raise RuntimeError(
                    f"Stax Metal kernel {self.function_name!r} requires "
                    "tensorplay.mps.launch_compiled_shader"
                )
            self._launcher = launcher

        if not self._compiled_fns:
            self._compiled_fns = compile_and_cache_msl(self.source)

        nb = self.num_buffers
        ns = self.num_scalars
        raw_bufs = args[:nb]
        scalar_vals = tuple(int(v) for v in args[nb : nb + ns])
        stream_id = int(args[nb + ns]) if len(args) > nb + ns else -1

        packed, grid, tg, is_empty = self._pack_and_plan(scalar_vals)
        if is_empty:
            return

        vw = self.vector_width
        bufs: list[tp.Tensor] = []
        for idx, t in enumerate(raw_bufs):
            is_ro = (
                self.readonly_buffer_mask[idx]
                if idx < len(self.readonly_buffer_mask)
                else False
            )
            if t.is_contiguous() and (vw == 1 or t.storage_offset() % vw == 0):
                bufs.append(t)
            elif is_ro:
                bufs.append(t.contiguous().clone())
            else:
                raise ValueError(
                    f"Stax Metal kernel {self.function_name!r}: writable output buffer "
                    f"at slot {idx} must be contiguous with storage_offset divisible by {vw} "
                    f"(got is_contiguous={t.is_contiguous()}, storage_offset={t.storage_offset()})"
                )

        launcher(
            self.function_name,
            bufs,
            packed,
            grid,
            tg,
            self.dispatch_threadgroups,
            stream_id,
        )


def compile_stax_metal_kernel(
    function_name: str,
    source: str,
    *,
    num_buffers: int,
    scalar_types: tuple[str, ...] = ("uint",),
    vector_width: int = 1,
    threads_per_threadgroup: tuple[int, int, int] = (256, 1, 1),
    dispatch_threadgroups: bool = False,
    readonly_buffer_mask: tuple[bool, ...] = (),
) -> StaxMetalKernelRunner:
    """Compile and process-cache a Stax-generated Metal kernel runner."""
    digest = hashlib.sha256(source.encode("utf-8")).hexdigest()
    key = (
        digest,
        function_name,
        int(num_buffers),
        tuple(scalar_types),
        int(vector_width),
        tuple(threads_per_threadgroup),
        bool(dispatch_threadgroups),
        tuple(readonly_buffer_mask),
    )
    with _COMPILED_CACHE_LOCK:
        runner = _STAX_RUNNER_CACHE.get(key)
        if runner is not None:
            return runner
        runner = StaxMetalKernelRunner(
            function_name,
            source,
            num_buffers=num_buffers,
            scalar_types=scalar_types,
            vector_width=vector_width,
            threads_per_threadgroup=threads_per_threadgroup,
            dispatch_threadgroups=dispatch_threadgroups,
            readonly_buffer_mask=readonly_buffer_mask,
        )
        _STAX_RUNNER_CACHE[key] = runner
        return runner


def get_raw_mps_stream(device_idx: int = 0) -> int:
    """Return the active MPS stream id (accepts ``device_idx`` for Stax wrappers)."""
    _ = device_idx
    if not (hasattr(tp, "mps") and tp.mps.is_available()):
        return -1
    mps_c = getattr(getattr(tp, "_C", None), "_mps", None)
    fn = getattr(mps_c, "current_stream", None) if mps_c is not None else None
    if callable(fn):
        return int(fn())
    return -1


class MetalDeviceOpOverrides(DeviceOpOverrides):
    """Stax wrapper device hooks for Apple Silicon MPS streams and guards."""

    def import_get_raw_stream_as(self, name: str) -> str:
        return (
            "from tensorplay.compiler.backends.stax.codegen.metal "
            f"import get_raw_mps_stream as {name}"
        )

    def set_device(self, device_idx: Any) -> str:
        return f"tp.mps.set_device({device_idx})"

    def synchronize(self) -> str:
        return "tp.mps.synchronize()"

    def device_guard(self, device_idx: Any) -> str:
        return f"tp.mps.device({device_idx})"

    def device_guard_sets_device(self) -> bool:
        return True

    def current_device_idx_expr(self) -> str:
        return "tp.mps.current_device()"

    def current_stream(self) -> str:
        return "tp.mps.current_stream()"

    def stream_handle(self, stream_name: str) -> str:
        return f"{stream_name}.stream_id"

    def kernel_header(self) -> str:
        return "from tensorplay.compiler.backends.stax.codegen.metal import MetalCodegen"

    def kernel_driver(self) -> str:
        return "import tensorplay.mps as _tp_mps"


class MetalCodegen:
    """Gen-3 Metal Shading Language code generator for Apple Silicon targets."""

    def __init__(self, target: TargetSpec | None = None) -> None:
        self.target: TargetSpec = target or detect_active_target("mps")
        self._has_metal4: bool = self._detect_metal4()

    def _detect_metal4(self) -> bool:
        arch = str(self.target.topology.arch).lower()
        m = re.match(r"apple(\d+)", arch)
        is_metal4_arch = (m is not None and int(m.group(1)) >= 10)
        if is_metal4_arch:
            mps_c = getattr(getattr(tp, "_C", None), "_mps", None)
            fn = getattr(mps_c, "has_metal4", None) if mps_c is not None else None
            if callable(fn) and hasattr(tp, "mps") and tp.mps.is_available():
                try:
                    return bool(fn())
                except (RuntimeError, AttributeError):
                    return True
            return True
        return False

    @property
    def uses_metal4(self) -> bool:
        return self._has_metal4

    def emit_pointwise_kernel(
        self,
        name: str,
        ops: Sequence[tuple[str, Sequence[str], str]],
        input_names: Sequence[str],
        output_name: str = "out",
        dtype: Any = tp.bfloat16,
        *,
        vector_width: int = 4,
    ) -> MetalKernelSpec:
        """Emit a fused pointwise MSL compute kernel from an SSA op sequence."""
        msl_t = _to_msl_type(dtype)
        use_f32 = _uses_fp32_accum(msl_t)
        eff_vw = 4 if (int(vector_width) == 4 and msl_t in _VECTORIZABLE_MSL_TYPES) else 1

        params: list[str] = []
        for idx, inp in enumerate(input_names):
            params.append(f"    device const {msl_t}* {inp} [[buffer({idx})]]")
        out_slot = len(input_names)
        n_slot = out_slot + 1
        params.append(f"    device {msl_t}* {output_name} [[buffer({out_slot})]]")
        params.append(f"    constant uint& numel [[buffer({n_slot})]]")
        params.append("    uint gid [[thread_position_in_grid]]")

        body: list[str] = []
        if eff_vw == 4:
            vec_t = f"{msl_t}4"
            body.append("    uint base = gid * 4u;")
            body.append("    if (base + 4u <= numel) {")
            for inp in input_names:
                if use_f32:
                    body.append(
                        f"        {vec_t} r_{inp} = *reinterpret_cast<device const {vec_t}*>({inp} + base);"
                    )
                    body.append(
                        f"        float4 v_{inp} = float4(float(r_{inp}.x), float(r_{inp}.y), float(r_{inp}.z), float(r_{inp}.w));"
                    )
                else:
                    body.append(
                        f"        float4 v_{inp} = *reinterpret_cast<device const float4*>({inp} + base);"
                    )
            vec_lines, vec_last = _emit_pointwise_ssa_body(
                ops, input_names, "float4", vectorized=True, indent="        "
            )
            body.extend(vec_lines)
            if use_f32:
                body.append(
                    f"        *reinterpret_cast<device {vec_t}*>({output_name} + base) = "
                    f"{vec_t}({msl_t}({vec_last}.x), {msl_t}({vec_last}.y), "
                    f"{msl_t}({vec_last}.z), {msl_t}({vec_last}.w));"
                )
            else:
                body.append(
                    f"        *reinterpret_cast<device float4*>({output_name} + base) = {vec_last};"
                )
            body.append("    } else if (base < numel) {")
            body.append("        for (uint idx = base; idx < numel; ++idx) {")
            for inp in input_names:
                if use_f32:
                    body.append(f"            float v_{inp} = float({inp}[idx]);")
                else:
                    body.append(f"            float v_{inp} = {inp}[idx];")
            tail_lines, tail_last = _emit_pointwise_ssa_body(
                ops, input_names, "float", vectorized=False, indent="            "
            )
            body.extend(tail_lines)
            if use_f32:
                body.append(f"            {output_name}[idx] = {msl_t}({tail_last});")
            else:
                body.append(f"            {output_name}[idx] = {tail_last};")
            body.append("        }")
            body.append("    }")
        else:
            calc_t = "float" if use_f32 else msl_t
            body.append("    if (gid >= numel) return;")
            for inp in input_names:
                if use_f32:
                    body.append(f"    {calc_t} v_{inp} = {calc_t}({inp}[gid]);")
                else:
                    body.append(f"    {calc_t} v_{inp} = {inp}[gid];")
            scalar_lines, scalar_last = _emit_pointwise_ssa_body(
                ops, input_names, calc_t, vectorized=False, indent="    "
            )
            body.extend(scalar_lines)
            if use_f32:
                body.append(f"    {output_name}[gid] = {msl_t}({scalar_last});")
            else:
                body.append(f"    {output_name}[gid] = {scalar_last};")

        source = "\n".join(
            [
                "#include <metal_stdlib>",
                "using namespace metal;",
                "",
                f"kernel void {name}(",
                ",\n".join(params),
                ") {",
                *body,
                "}",
                "",
            ]
        )
        return MetalKernelSpec(
            function_name=name,
            source=source,
            kind="pointwise",
            input_names=tuple(input_names),
            output_names=(output_name,),
            scalar_types=("uint",),
            threads_per_threadgroup=(256, 1, 1),
            msl_version="4.0" if self._has_metal4 else "3.2",
            vector_width=eff_vw,
        )

    def compile_fused_pointwise(
        self,
        ops: Sequence[tuple[str, Sequence[str], str]],
        input_names: Sequence[str],
        *,
        name: str | None = None,
        output_name: str = "out",
        dtype: Any = tp.bfloat16,
        vector_width: int = 4,
        eager_fallback: Callable[..., Any] | None = None,
    ) -> CompiledMetalKernel:
        """Emit, compile, and process-cache a fused vectorized pointwise Metal kernel."""
        msl_t = _to_msl_type(dtype)
        norm_ops = tuple((str(op), tuple(args), str(dst)) for op, args, dst in ops)
        norm_inputs = tuple(str(n) for n in input_names)
        cache_key = (norm_ops, norm_inputs, str(output_name), msl_t, int(vector_width))

        with _COMPILED_CACHE_LOCK:
            cached = _POINTWISE_KERNEL_CACHE.get(cache_key)
            if cached is not None:
                if eager_fallback is not None and cached.eager_fallback is None:
                    cached.eager_fallback = eager_fallback
                return cached

        if name is None:
            sig = hashlib.sha256(repr(cache_key).encode("utf-8")).hexdigest()[:12]
            fn_name = f"stax_pw_{msl_t}_v{int(vector_width)}_{sig}"
        else:
            fn_name = name

        spec = self.emit_pointwise_kernel(
            fn_name,
            norm_ops,
            norm_inputs,
            output_name=output_name,
            dtype=dtype,
            vector_width=vector_width,
        )
        compiled = self.compile(spec, eager_fallback=eager_fallback)
        with _COMPILED_CACHE_LOCK:
            _POINTWISE_KERNEL_CACHE[cache_key] = compiled
        return compiled

    def compile(
        self,
        spec: MetalKernelSpec,
        *,
        eager_fallback: Callable[..., Any] | None = None,
    ) -> CompiledMetalKernel:
        """Compile a :class:`MetalKernelSpec` and return a dispatchable handle."""
        compiled_fns: tuple[str, ...] = ()
        if hasattr(tp, "mps") and tp.mps.is_available():
            compiled_fns = compile_and_cache_msl(spec.source)
        return CompiledMetalKernel(
            spec=spec,
            compiled_functions=compiled_fns,
            eager_fallback=eager_fallback,
        )


def compile_fused_pointwise(
    ops: Sequence[tuple[str, Sequence[str], str]],
    input_names: Sequence[str],
    *,
    name: str | None = None,
    output_name: str = "out",
    dtype: Any = tp.bfloat16,
    vector_width: int = 4,
    eager_fallback: Callable[..., Any] | None = None,
) -> CompiledMetalKernel:
    """Module-level convenience wrapper around :meth:`MetalCodegen.compile_fused_pointwise`."""
    return MetalCodegen().compile_fused_pointwise(
        ops,
        input_names,
        name=name,
        output_name=output_name,
        dtype=dtype,
        vector_width=vector_width,
        eager_fallback=eager_fallback,
    )


# ---------------------------------------------------------------------------
# Stax MetalScheduling + MetalKernel + MetalOpOverrides (tp.compile on MPS)
# ---------------------------------------------------------------------------


def _msl_float_literal(val: float) -> str:
    if math.isnan(val):
        return "NAN"
    if math.isinf(val):
        return "INFINITY" if val > 0 else "(-INFINITY)"
    text = repr(float(val))
    if "." not in text and "e" not in text and "E" not in text:
        text += ".0"
    return f"{text}f"


class _MslIndexPrinter(sympy.printing.str.StrPrinter):
    """Print Stax sympy index expressions as MSL 64-bit integer arithmetic."""

    def __init__(self, kernel: "MetalKernel") -> None:
        super().__init__()
        self._kernel = kernel

    def _print_Symbol(self, expr: sympy.Symbol) -> str:  # noqa: N802
        name = expr.name
        if name in ("xindex", "rindex"):
            return f"long({name})"
        # Dynamic SymInt size symbol -> bind as kernel scalar arg.
        arg_name = self._kernel.args.size(expr)
        return f"long({arg_name})"

    def _print_Integer(self, expr: sympy.Integer) -> str:  # noqa: N802
        return f"long({int(expr)})"

    def _print_FloorDiv(self, expr: sympy.Expr) -> str:  # noqa: N802
        left, right = (self._print(a) for a in expr.args)
        return f"_stax_floordiv_i(long({left}), long({right}))"

    def _print_ModularIndexing(self, expr: sympy.Expr) -> str:  # noqa: N802
        base, div, mod = (self._print(a) for a in expr.args)
        inner = f"_stax_floordiv_i(long({base}), long({div}))" if div != "long(1)" else f"long({base})"
        return f"_stax_mod_i({inner}, long({mod}))"

    def _print_Mod(self, expr: sympy.Expr) -> str:  # noqa: N802
        left, right = (self._print(a) for a in expr.args)
        return f"_stax_mod_i(long({left}), long({right}))"

    def _print_floor(self, expr: sympy.Expr) -> str:  # noqa: N802
        num, den = sympy.fraction(sympy.together(expr.args[0]))
        if den.is_Integer and int(den) > 0:
            return f"_stax_floordiv_i(long({self._print(num)}), long({int(den)}))"
        return f"long(metal::floor(float({self._print(expr.args[0])})))"

    def _print_Max(self, expr: sympy.Expr) -> str:  # noqa: N802
        acc = self._print(expr.args[0])
        for arg in expr.args[1:]:
            acc = f"_stax_max({acc}, {self._print(arg)})"
        return acc

    def _print_Min(self, expr: sympy.Expr) -> str:  # noqa: N802
        acc = self._print(expr.args[0])
        for arg in expr.args[1:]:
            acc = f"_stax_min({acc}, {self._print(arg)})"
        return acc

    def _print_Pow(self, expr: sympy.Expr) -> str:  # noqa: N802
        base, exp = expr.args
        if exp.is_Integer and int(exp) == 2:
            b = self._print(base)
            return f"(({b}) * ({b}))"
        return f"long(metal::pow(float({self._print(base)}), float({self._print(exp)})))"


class MetalOpOverrides(OpOverrides):
    """Elementwise MSL 3.2/4.0 op lowerings for :class:`MetalKernel`."""

    @staticmethod
    def constant(value, dtype):
        msl_t = _to_msl_type(dtype)
        if msl_t == "bool":
            return "true" if bool(value) else "false"
        if msl_t in ("float", "half", "bfloat"):
            return _msl_float_literal(float(value))
        if msl_t == "long":
            return f"long({int(value)}LL)"
        if msl_t == "int":
            return f"int({int(value)})"
        if msl_t == "short":
            return f"short({int(value)})"
        if msl_t == "uchar":
            return f"uchar({int(value)})"
        if msl_t == "char":
            return f"char({int(value)})"
        return _msl_float_literal(float(value))

    @staticmethod
    def to_dtype(x, dtype, src_dtype=None, use_compute_types=True):
        msl_t = _to_msl_type(dtype)
        if use_compute_types and msl_t in ("half", "bfloat"):
            return f"float({msl_t}({x}))"
        return f"{msl_t}({x})"

    @staticmethod
    def to_dtype_bitcast(x, dtype, src_dtype):
        msl_t = _to_msl_type(dtype)
        return f"as_type<{msl_t}>({x})"

    @staticmethod
    def abs(x):
        return f"metal::abs({x})"

    @staticmethod
    def neg(x):
        return f"(-({x}))"

    @staticmethod
    def add(a, b):
        return f"(({a}) + ({b}))"

    @staticmethod
    def sub(a, b):
        return f"(({a}) - ({b}))"

    @staticmethod
    def mul(a, b):
        return f"(({a}) * ({b}))"

    @staticmethod
    def truediv(a, b):
        return f"(float({a}) / float({b}))"

    @staticmethod
    def floordiv(a, b):
        return f"_stax_floordiv_i(long({a}), long({b}))"

    @staticmethod
    def truncdiv(a, b):
        return f"(long({a}) / long({b}))"

    @staticmethod
    def mod(a, b):
        return f"_stax_mod_i(long({a}), long({b}))"

    @staticmethod
    def remainder(a, b):
        return f"metal::fmod(float({a}), float({b}))"

    @staticmethod
    def fmod(a, b):
        return f"metal::fmod(float({a}), float({b}))"

    @staticmethod
    def pow(a, b):
        return f"metal::pow(float({a}), float({b}))"

    @staticmethod
    def square(x):
        return f"(({x}) * ({x}))"

    @staticmethod
    def reciprocal(x):
        return f"(1.0f / float({x}))"

    @staticmethod
    def fma(a, b, c):
        return f"metal::fma(float({a}), float({b}), float({c}))"

    @staticmethod
    def maximum(a, b):
        return f"_stax_max({a}, {b})"

    @staticmethod
    def fmaximum(a, b):
        return f"metal::fmax(float({a}), float({b}))"

    @staticmethod
    def minimum(a, b):
        return f"_stax_min({a}, {b})"

    @staticmethod
    def fminimum(a, b):
        return f"metal::fmin(float({a}), float({b}))"

    @staticmethod
    def copysign(a, b):
        return f"metal::copysign(float({a}), float({b}))"

    @staticmethod
    def hypot(a, b):
        return f"metal::sqrt(float({a}) * float({a}) + float({b}) * float({b}))"

    @staticmethod
    def atan2(a, b):
        return f"metal::atan2(float({a}), float({b}))"

    @staticmethod
    def ldexp(a, b):
        return f"metal::ldexp(float({a}), int({b}))"

    @staticmethod
    def exp(x):
        return f"metal::exp(float({x}))"

    @staticmethod
    def exp2(x):
        return f"metal::exp2(float({x}))"

    @staticmethod
    def expm1(x):
        return f"_stax_expm1(float({x}))"

    @staticmethod
    def log(x):
        return f"metal::log(float({x}))"

    @staticmethod
    def log2(x):
        return f"metal::log2(float({x}))"

    @staticmethod
    def log10(x):
        return f"metal::log10(float({x}))"

    @staticmethod
    def log1p(x):
        return f"_stax_log1p(float({x}))"

    @staticmethod
    def sqrt(x):
        return f"metal::sqrt(float({x}))"

    @staticmethod
    def rsqrt(x):
        return f"metal::rsqrt(float({x}))"

    @staticmethod
    def sigmoid(x):
        return f"_stax_sigmoid(float({x}))"

    @staticmethod
    def tanh(x):
        return f"metal::tanh(float({x}))"

    @staticmethod
    def erf(x):
        return f"_stax_erf(float({x}))"

    @staticmethod
    def sin(x):
        return f"metal::sin(float({x}))"

    @staticmethod
    def cos(x):
        return f"metal::cos(float({x}))"

    @staticmethod
    def tan(x):
        return f"metal::tan(float({x}))"

    @staticmethod
    def asin(x):
        return f"metal::asin(float({x}))"

    @staticmethod
    def acos(x):
        return f"metal::acos(float({x}))"

    @staticmethod
    def atan(x):
        return f"metal::atan(float({x}))"

    @staticmethod
    def sinh(x):
        return f"metal::sinh(float({x}))"

    @staticmethod
    def cosh(x):
        return f"metal::cosh(float({x}))"

    @staticmethod
    def asinh(x):
        return f"metal::asinh(float({x}))"

    @staticmethod
    def acosh(x):
        return f"metal::acosh(float({x}))"

    @staticmethod
    def atanh(x):
        return f"metal::atanh(float({x}))"

    @staticmethod
    def floor(x):
        return f"metal::floor(float({x}))"

    @staticmethod
    def ceil(x):
        return f"metal::ceil(float({x}))"

    @staticmethod
    def round(x):
        return f"metal::rint(float({x}))"

    @staticmethod
    def trunc(x):
        return f"metal::trunc(float({x}))"

    @staticmethod
    def isnan(x):
        return f"metal::isnan(float({x}))"

    @staticmethod
    def isinf(x):
        return f"metal::isinf(float({x}))"

    @staticmethod
    def isfinite(x):
        return f"metal::isfinite(float({x}))"

    @staticmethod
    def signbit(x):
        return f"metal::signbit(float({x}))"

    @staticmethod
    def sign(x):
        return f"((({x}) > 0) ? 1.0f : ((({x}) < 0) ? -1.0f : 0.0f))"

    @staticmethod
    def relu(x):
        return f"_stax_max(float({x}), 0.0f)"

    @staticmethod
    def eq(a, b):
        return f"(({a}) == ({b}))"

    @staticmethod
    def ne(a, b):
        return f"(({a}) != ({b}))"

    @staticmethod
    def lt(a, b):
        return f"(({a}) < ({b}))"

    @staticmethod
    def le(a, b):
        return f"(({a}) <= ({b}))"

    @staticmethod
    def gt(a, b):
        return f"(({a}) > ({b}))"

    @staticmethod
    def ge(a, b):
        return f"(({a}) >= ({b}))"

    @staticmethod
    def and_(a, b):
        return f"(({a}) & ({b}))"

    @staticmethod
    def or_(a, b):
        return f"(({a}) | ({b}))"

    @staticmethod
    def xor(a, b):
        return f"(({a}) ^ ({b}))"

    @staticmethod
    def logical_and(a, b):
        return f"(bool({a}) && bool({b}))"

    @staticmethod
    def logical_or(a, b):
        return f"(bool({a}) || bool({b}))"

    @staticmethod
    def logical_xor(a, b):
        return f"(bool({a}) != bool({b}))"

    @staticmethod
    def logical_not(a):
        return f"(!bool({a}))"

    @staticmethod
    def bitwise_and(a, b):
        return f"(({a}) & ({b}))"

    @staticmethod
    def bitwise_or(a, b):
        return f"(({a}) | ({b}))"

    @staticmethod
    def bitwise_xor(a, b):
        return f"(({a}) ^ ({b}))"

    @staticmethod
    def bitwise_not(a):
        return f"(~({a}))"

    @staticmethod
    def bitwise_left_shift(a, b):
        return f"(({a}) << ({b}))"

    @staticmethod
    def bitwise_right_shift(a, b):
        return f"(({a}) >> ({b}))"

    @staticmethod
    def lshift(a, b):
        return f"(({a}) << ({b}))"

    @staticmethod
    def rshift(a, b):
        return f"(({a}) >> ({b}))"

    @staticmethod
    def where(condition, a, b):
        return f"_stax_where(bool({condition}), {a}, {b})"

    @staticmethod
    def halide_clamp(value, a, b):
        return f"_stax_min(_stax_max({value}, {a}), {b})"

    @staticmethod
    def index_expr(expr, dtype):
        # Routed to MetalKernel.index_expr via CSEProxy.
        raise NotImplementedError


class MetalKernel(Kernel):
    """Stax IR -> MSL 3.2/4.0 compute kernel emitter (pointwise + row reduction)."""

    newvar_prefix = "auto "
    suffix = ";"
    overrides = MetalOpOverrides

    def __init__(self, numel: Any, rnumel: Any, device: tp.device) -> None:
        super().__init__()
        self.numel = V.graph.sizevars.simplify(numel)
        self.rnumel = V.graph.sizevars.simplify(rnumel)
        self.device = device
        self.has_reduction = self.rnumel != 1
        self._x_sym = sympy.Symbol("xindex", integer=True, nonnegative=True)
        self._r_sym = sympy.Symbol("rindex", integer=True, nonnegative=True)
        self._index_map: dict[sympy.Symbol, sympy.Expr] = {}
        self._var_ranges: dict[sympy.Symbol, sympy.Expr] = {}
        self._printer = _MslIndexPrinter(self)
        self._buffer_dtypes: dict[str, str] = {}
        self._buffer_read_before_write: set[str] = set()
        self._buffer_written: set[str] = set()
        self._all_linear_xindex: bool = True
        self._used_index_expr: bool = False
        self._reduction_records: list[dict[str, Any]] = []
        self._loop_compute: IndentedBuffer = self.compute
        self._post_compute: IndentedBuffer = IndentedBuffer()
        self._in_post_reduction: bool = False
        self._mask_stack: list[tuple[str, str]] = []
        self._active_vector_width: int = 1
        self._ordered_buffer_specs: list[tuple[str, str, str, bool]] = []
        self._ordered_size_syms: list[tuple[str, Any]] = []

    def var_ranges(self):
        return self._var_ranges

    def check_bounds(self, expr, size, lower: bool, upper: bool) -> None:
        return None

    def _decompose_flat_index(
        self, flat_sym: sympy.Symbol, sizes: Sequence[sympy.Expr], prefix: str
    ) -> list[sympy.Symbol]:
        from ..utils import ModularIndexing

        vars_out: list[sympy.Symbol] = []
        n = len(sizes)
        if n == 0:
            return vars_out
        if n == 1:
            s0 = V.graph.sizevars.simplify(sizes[0])
            sym = sympy.Symbol(f"{prefix}0", integer=True, nonnegative=True)
            self._var_ranges[sym] = s0
            self._index_map[sym] = sympy.Integer(0) if s0 == 1 else flat_sym
            return [sym]

        stride = sympy.Integer(1)
        strides: list[sympy.Expr] = [sympy.Integer(1)] * n
        for idx in range(n - 1, -1, -1):
            strides[idx] = stride
            stride = V.graph.sizevars.simplify(stride * sizes[idx])

        for idx, sz in enumerate(sizes):
            s_simp = V.graph.sizevars.simplify(sz)
            sym = sympy.Symbol(f"{prefix}{idx}", integer=True, nonnegative=True)
            self._var_ranges[sym] = s_simp
            if s_simp == 1:
                self._index_map[sym] = sympy.Integer(0)
            else:
                self._index_map[sym] = ModularIndexing(flat_sym, strides[idx], s_simp)
            vars_out.append(sym)
        return vars_out

    def split_and_set_ranges(
        self, ranges: Sequence[Sequence[sympy.Expr]]
    ) -> tuple[list[sympy.Symbol], ...]:
        self._index_map = {}
        self._var_ranges = {}
        p_ranges = list(ranges[0]) if len(ranges) >= 1 else []
        r_ranges = list(ranges[1]) if len(ranges) >= 2 else []
        p_vars = self._decompose_flat_index(self._x_sym, p_ranges, "mx")
        r_vars = self._decompose_flat_index(self._r_sym, r_ranges, "mr")
        return (p_vars, r_vars)

    def _substitute_index(self, index: sympy.Expr) -> sympy.Expr:
        expr = sympy.sympify(index)
        if self._index_map:
            expr = expr.subs(self._index_map)
        return V.graph.sizevars.simplify(expr)

    def index_to_str(self, index: sympy.Expr) -> str:
        expr = self._substitute_index(index)
        return self._printer.doprint(expr)

    def index_expr(self, index: sympy.Expr, dtype: Any) -> CSEVariable:
        self._used_index_expr = True
        self._all_linear_xindex = False
        idx_str = self.index_to_str(index)
        msl_t = _msl_compute_type(_to_msl_type(dtype))
        return self.cse.generate(self.compute, f"{msl_t}({idx_str})")

    def _dtype_of_buffer(self, name: str) -> str:
        cached = self._buffer_dtypes.get(name)
        if cached is not None:
            return cached
        dt = V.graph.get_dtype(name)
        msl_t = _to_msl_type(dt)
        self._buffer_dtypes[name] = msl_t
        return msl_t

    def load(self, name: str, index: sympy.Expr) -> CSEVariable:
        self.num_load += 1
        var_ptr = self.args.input(name)
        msl_t = self._dtype_of_buffer(name)
        if var_ptr not in self._buffer_written:
            self._buffer_read_before_write.add(var_ptr)

        sub_idx = self._substitute_index(index)
        is_linear = sub_idx == self._x_sym
        if not is_linear:
            self._all_linear_xindex = False

        idx_str = self._printer.doprint(sub_idx)
        raw_read = f"{var_ptr}[{idx_str}]"
        if _uses_fp32_accum(msl_t):
            read_expr = f"float({raw_read})"
        else:
            read_expr = raw_read

        if self._mask_stack:
            cond = " && ".join(f"bool({m})" for m, _ in self._mask_stack)
            other_val = self._mask_stack[-1][1]
            read_expr = f"(({cond}) ? ({read_expr}) : ({other_val}))"

        target_buf = self.compute if self._in_post_reduction else self.loads
        return self.cse.generate(target_buf, read_expr)

    def store(self, name: str, index: sympy.Expr, value: Any, mode: str | None = None) -> None:
        if mode is not None:
            raise UnsupportedMetalKernel(f"MetalKernel store mode {mode!r} not supported")
        self.num_store += 1
        var_ptr = self.args.output(name)
        msl_t = self._dtype_of_buffer(name)
        self._buffer_written.add(var_ptr)

        sub_idx = self._substitute_index(index)
        if sub_idx != self._x_sym:
            self._all_linear_xindex = False

        idx_str = self._printer.doprint(sub_idx)
        val_str = str(value)
        cast_val = f"{msl_t}({val_str})"
        stmt = f"{var_ptr}[{idx_str}] = {cast_val};"
        if self._in_post_reduction:
            self._post_compute.writeline(stmt)
        else:
            self.stores.writeline(stmt)

    def store_reduction(self, name: str, index: sympy.Expr, value: Any) -> None:
        self.num_store += 1
        var_ptr = self.args.output(name)
        msl_t = self._dtype_of_buffer(name)
        self._buffer_written.add(var_ptr)
        idx_str = self.index_to_str(index)
        self._post_compute.writeline(f"{var_ptr}[{idx_str}] = {msl_t}({value});")

    def reduction(
        self, dtype: Any, src_dtype: Any, reduction_type: str, value: Any
    ) -> CSEVariable:
        if reduction_type not in ("sum", "prod", "max", "min", "any", "all"):
            raise UnsupportedMetalKernel(
                f"MetalKernel reduction {reduction_type!r} not supported"
            )
        self.num_reduction += 1
        self._all_linear_xindex = False
        idx = len(self._reduction_records)
        res_name = f"_red_res_{idx}"
        self._reduction_records.append(
            {
                "idx": idx,
                "kind": reduction_type,
                "dtype": _msl_compute_type(_to_msl_type(dtype)),
                "value": str(value),
                "res_name": res_name,
            }
        )
        if not self._in_post_reduction:
            self._in_post_reduction = True
            self.compute = self._post_compute
        return CSEVariable(res_name, None)

    def masked(self, mask: Any, body: Callable[[], Any], other: Any) -> CSEVariable:
        self._all_linear_xindex = False
        if isinstance(other, bool):
            other_lit = "true" if other else "false"
        elif isinstance(other, (int, float)):
            other_lit = _msl_float_literal(float(other))
        else:
            other_lit = str(other)
        self._mask_stack.append((str(mask), other_lit))
        try:
            val = body()
        finally:
            self._mask_stack.pop()
        return self.cse.generate(
            self.compute, f"_stax_where(bool({mask}), {val}, {other_lit})"
        )

    def _collect_signature(self) -> tuple[list[tuple[str, str, str, bool]], list[tuple[str, Any]]]:
        """Return ordered buffer specs [(inner_name, outer_name, msl_t, is_readonly)] & sizevars.

        Uses ``self.args.python_argdefs()`` so inplace buffer aliases resolve to
        the surviving outer buffer name emitted by ``PythonWrapperCodegen``.
        """
        _arg_defs, _call_args, precompile_args, _arg_types = self.args.python_argdefs()
        buf_specs: list[tuple[str, str, str, bool]] = []
        seen_inner: set[str] = set()
        input_inners = {
            v for k, v in self.args.input_buffers.items()
            if isinstance(v, str) and k not in self.args.inplace_buffers
        }

        for arg in precompile_args:
            inner = getattr(arg, "name", None)
            outer = getattr(arg, "buffer", None)
            dtype = getattr(arg, "dtype", None)
            if isinstance(inner, str) and isinstance(outer, str) and inner not in seen_inner:
                seen_inner.add(inner)
                is_ro = inner in input_inners and inner not in self._buffer_written
                buf_specs.append((inner, outer, _to_msl_type(dtype), is_ro))

        size_syms: list[tuple[str, Any]] = [
            (inner, sym) for sym, inner in self.args.sizevars.items()
        ]
        self._ordered_buffer_specs = buf_specs
        self._ordered_size_syms = size_syms
        return buf_specs, size_syms

    def _can_vectorize_4(self, buf_specs: list[tuple[str, str, str, bool]]) -> bool:
        if self.has_reduction or self._reduction_records or self._used_index_expr:
            return False
        if not self._all_linear_xindex:
            return False
        if self.args.inplace_buffers:
            return False
        if not buf_specs:
            return False
        return all(msl_t in _VECTORIZABLE_MSL_TYPES for _, _, msl_t, _ in buf_specs)

    def _rewrite_for_vec4_lane(
        self, lines: list[str], buf_specs: list[tuple[str, str, str, bool]]
    ) -> list[str]:
        out: list[str] = []
        for line in lines:
            rewritten = line
            for inner, _, msl_t, _ in buf_specs:
                # Replace `float(ptr[long(xindex)])` or `ptr[long(xindex)]` with `_arr_ptr[_lane]`.
                pat_cast = f"float({inner}[long(xindex)])"
                pat_raw = f"{inner}[long(xindex)]"
                rewritten = rewritten.replace(pat_cast, f"_arr_{inner}[_lane]")
                rewritten = rewritten.replace(pat_raw, f"_arr_{inner}[_lane]")
                # Replace output cast on assignment LHS/RHS cleanly.
                if rewritten.strip().startswith(f"_arr_{inner}[_lane] = {msl_t}(") and rewritten.strip().endswith(");"):
                    prefix, rhs = rewritten.split("=", 1)
                    rhs_inner = rhs.strip()[len(msl_t) + 1 : -2]
                    rewritten = f"{prefix}= float({rhs_inner});"
            out.append(rewritten)
        return out

    def codegen_kernel(self, name: str) -> str:
        buf_specs, size_syms = self._collect_signature()
        params: list[str] = []
        slot = 0
        for inner, _, msl_t, is_ro in buf_specs:
            qual = "device const" if is_ro else "device"
            params.append(f"    {qual} {msl_t}* {inner} [[buffer({slot})]]")
            slot += 1

        if self.has_reduction or self._reduction_records:
            self._active_vector_width = 1
            params.append(f"    constant uint& _num_rows [[buffer({slot})]]")
            slot += 1
            params.append(f"    constant uint& _rnumel [[buffer({slot})]]")
            slot += 1
            for inner_sz, _ in size_syms:
                params.append(f"    constant long& {inner_sz} [[buffer({slot})]]")
                slot += 1
            params.extend(
                [
                    "    uint _tgid [[threadgroup_position_in_grid]]",
                    "    uint _tid [[thread_position_in_threadgroup]]",
                    "    uint _tg_size [[threads_per_threadgroup]]",
                    "    uint _simd_lane [[thread_index_in_simdgroup]]",
                    "    uint _simd_id [[simdgroup_index_in_threadgroup]]",
                ]
            )
            return self._emit_reduction_msl(name, params)

        params.append(f"    constant uint& _numel [[buffer({slot})]]")
        slot += 1
        for inner_sz, _ in size_syms:
            params.append(f"    constant long& {inner_sz} [[buffer({slot})]]")
            slot += 1
        params.append("    uint _gid [[thread_position_in_grid]]")

        scalar_lines = [
            *self.loads.getvalue().splitlines(),
            *self.compute.getvalue().splitlines(),
            *self.stores.getvalue().splitlines(),
        ]
        scalar_lines = [ln.strip() for ln in scalar_lines if ln.strip()]

        if self._can_vectorize_4(buf_specs):
            self._active_vector_width = 4
            vec_body: list[str] = [
                "    uint _base = _gid * 4u;",
                "    if (_base + 4u <= _numel) {",
            ]
            for inner, _, msl_t, _ in buf_specs:
                vec_t = f"{msl_t}4"
                if inner in self._buffer_read_before_write:
                    if _uses_fp32_accum(msl_t):
                        vec_body.append(
                            f"        {vec_t} _v_{inner} = *reinterpret_cast<device const {vec_t}*>({inner} + _base);"
                        )
                        vec_body.append(
                            f"        float _arr_{inner}[4] = {{float(_v_{inner}.x), float(_v_{inner}.y), float(_v_{inner}.z), float(_v_{inner}.w)}};"
                        )
                    else:
                        vec_body.append(
                            f"        float4 _v_{inner} = *reinterpret_cast<device const float4*>({inner} + _base);"
                        )
                        vec_body.append(
                            f"        float _arr_{inner}[4] = {{_v_{inner}.x, _v_{inner}.y, _v_{inner}.z, _v_{inner}.w}};"
                        )
                else:
                    vec_body.append(f"        float _arr_{inner}[4];")

            lane_lines = self._rewrite_for_vec4_lane(scalar_lines, buf_specs)
            vec_body.append("        #pragma unroll")
            vec_body.append("        for (uint _lane = 0u; _lane < 4u; ++_lane) {")
            for ln in lane_lines:
                vec_body.append(f"            {ln}")
            vec_body.append("        }")

            for inner, _, msl_t, is_ro in buf_specs:
                if not is_ro and inner in self._buffer_written:
                    vec_t = f"{msl_t}4"
                    if _uses_fp32_accum(msl_t):
                        vec_body.append(
                            f"        *reinterpret_cast<device {vec_t}*>({inner} + _base) = "
                            f"{vec_t}({msl_t}(_arr_{inner}[0]), {msl_t}(_arr_{inner}[1]), "
                            f"{msl_t}(_arr_{inner}[2]), {msl_t}(_arr_{inner}[3]));"
                        )
                    else:
                        vec_body.append(
                            f"        *reinterpret_cast<device float4*>({inner} + _base) = "
                            f"float4(_arr_{inner}[0], _arr_{inner}[1], _arr_{inner}[2], _arr_{inner}[3]);"
                        )

            vec_body.append("    } else if (_base < _numel) {")
            vec_body.append("        for (uint xindex = _base; xindex < _numel; ++xindex) {")
            for ln in scalar_lines:
                vec_body.append(f"            {ln}")
            vec_body.append("        }")
            vec_body.append("    }")
            body_lines = vec_body
        else:
            self._active_vector_width = 1
            body_lines = [
                "    if (_gid >= _numel) return;",
                "    uint xindex = _gid;",
                *[f"    {ln}" for ln in scalar_lines],
            ]

        return "\n".join(
            [
                _MSL_HELPERS_PREAMBLE,
                f"kernel void {name}(",
                ",\n".join(params),
                ") {",
                *body_lines,
                "}",
                "",
            ]
        )

    def _emit_reduction_msl(self, name: str, params: list[str]) -> str:
        loop_lines = [
            ln.strip()
            for ln in [
                *self.loads.getvalue().splitlines(),
                *self._loop_compute.getvalue().splitlines(),
                *self.stores.getvalue().splitlines(),
            ]
            if ln.strip()
        ]
        epilogue_lines = [
            ln.strip()
            for ln in self._post_compute.getvalue().splitlines()
            if ln.strip()
        ]

        init_map = {
            "sum": "0.0f",
            "prod": "1.0f",
            "max": "-INFINITY",
            "min": "INFINITY",
            "any": "0.0f",
            "all": "1.0f",
        }

        body: list[str] = [
            "    if (_tgid >= _num_rows) return;",
            "    uint xindex = _tgid;",
            "    threadgroup float _tg_red[8];",
        ]
        for rec in self._reduction_records:
            body.append(f"    float _acc_{rec['idx']} = {init_map[rec['kind']]};")

        body.append("    for (uint rindex = _tid; rindex < _rnumel; rindex += _tg_size) {")
        for ln in loop_lines:
            body.append(f"        {ln}")
        for rec in self._reduction_records:
            k = rec["kind"]
            i = rec["idx"]
            v = rec["value"]
            if k == "sum":
                body.append(f"        _acc_{i} += float({v});")
            elif k == "prod":
                body.append(f"        _acc_{i} *= float({v});")
            elif k == "max":
                body.append(f"        _acc_{i} = metal::max(_acc_{i}, float({v}));")
            elif k == "min":
                body.append(f"        _acc_{i} = metal::min(_acc_{i}, float({v}));")
            elif k == "any":
                body.append(f"        _acc_{i} = (bool({v}) || (_acc_{i} != 0.0f)) ? 1.0f : 0.0f;")
            elif k == "all":
                body.append(f"        _acc_{i} = (bool({v}) && (_acc_{i} != 0.0f)) ? 1.0f : 0.0f;")
        body.append("    }")

        for rec in self._reduction_records:
            k = rec["kind"]
            i = rec["idx"]
            rn = rec["res_name"]
            if i > 0:
                body.append("    threadgroup_barrier(mem_flags::mem_threadgroup);")
            if k == "sum":
                body.extend(
                    [
                        f"    _acc_{i} = simd_sum(_acc_{i});",
                        f"    if (_simd_lane == 0u) _tg_red[_simd_id] = _acc_{i};",
                        "    threadgroup_barrier(mem_flags::mem_threadgroup);",
                        "    if (_simd_id == 0u) {",
                        "        uint _n_sg = (_tg_size + 31u) / 32u;",
                        "        float _p = (_simd_lane < _n_sg) ? _tg_red[_simd_lane] : 0.0f;",
                        "        float _tot = simd_sum(_p);",
                        "        if (_simd_lane == 0u) _tg_red[0] = _tot;",
                        "    }",
                    ]
                )
            elif k in ("max", "min"):
                sfn = "simd_max" if k == "max" else "simd_min"
                ident = "-INFINITY" if k == "max" else "INFINITY"
                body.extend(
                    [
                        f"    _acc_{i} = {sfn}(_acc_{i});",
                        f"    if (_simd_lane == 0u) _tg_red[_simd_id] = _acc_{i};",
                        "    threadgroup_barrier(mem_flags::mem_threadgroup);",
                        "    if (_simd_id == 0u) {",
                        "        uint _n_sg = (_tg_size + 31u) / 32u;",
                        f"        float _p = (_simd_lane < _n_sg) ? _tg_red[_simd_lane] : {ident};",
                        f"        float _tot = {sfn}(_p);",
                        "        if (_simd_lane == 0u) _tg_red[0] = _tot;",
                        "    }",
                    ]
                )
            elif k == "prod":
                body.extend(
                    [
                        "    for (ushort _off = 16u; _off > 0u; _off >>= 1u) {",
                        f"        _acc_{i} *= simd_shuffle_down(_acc_{i}, _off);",
                        "    }",
                        f"    if (_simd_lane == 0u) _tg_red[_simd_id] = _acc_{i};",
                        "    threadgroup_barrier(mem_flags::mem_threadgroup);",
                        "    if (_simd_id == 0u) {",
                        "        uint _n_sg = (_tg_size + 31u) / 32u;",
                        "        float _p = (_simd_lane < _n_sg) ? _tg_red[_simd_lane] : 1.0f;",
                        "        for (ushort _off = 16u; _off > 0u; _off >>= 1u) {",
                        "            _p *= simd_shuffle_down(_p, _off);",
                        "        }",
                        "        if (_simd_lane == 0u) _tg_red[0] = _p;",
                        "    }",
                    ]
                )
            else:
                # any / all mapped to max / min over {0.0f, 1.0f}
                sfn = "simd_max" if k == "any" else "simd_min"
                ident = "0.0f" if k == "any" else "1.0f"
                body.extend(
                    [
                        f"    _acc_{i} = {sfn}(_acc_{i});",
                        f"    if (_simd_lane == 0u) _tg_red[_simd_id] = _acc_{i};",
                        "    threadgroup_barrier(mem_flags::mem_threadgroup);",
                        "    if (_simd_id == 0u) {",
                        "        uint _n_sg = (_tg_size + 31u) / 32u;",
                        f"        float _p = (_simd_lane < _n_sg) ? _tg_red[_simd_lane] : {ident};",
                        f"        float _tot = {sfn}(_p);",
                        "        if (_simd_lane == 0u) _tg_red[0] = _tot;",
                        "    }",
                    ]
                )
            body.append("    threadgroup_barrier(mem_flags::mem_threadgroup);")
            if rec["dtype"] == "bool":
                body.append(f"    bool {rn} = (_tg_red[0] != 0.0f);")
            else:
                body.append(f"    {rec['dtype']} {rn} = {rec['dtype']}(_tg_red[0]);")

        body.append("    if (_tid == 0u) {")
        for ln in epilogue_lines:
            body.append(f"        {ln}")
        body.append("    }")

        return "\n".join(
            [
                _MSL_HELPERS_PREAMBLE,
                f"kernel void {name}(",
                ",\n".join(params),
                ") {",
                *body,
                "}",
                "",
            ]
        )

    def call_kernel(self, name: str) -> None:
        wrapper = V.graph.wrapper_code
        p_expr = PythonPrinter().doprint
        call_args: list[str] = [outer for _, outer, _, _ in self._ordered_buffer_specs]
        if self.has_reduction or self._reduction_records:
            call_args.append(p_expr(self.numel))
            call_args.append(p_expr(self.rnumel))
        else:
            call_args.append(p_expr(self.numel))
        for _, sym in self._ordered_size_syms:
            call_args.append(p_expr(sym))
        wrapper.generate_kernel_call(
            name,
            call_args,
            device=self.device,
            triton=False,
        )


class MetalScheduling(BaseScheduling):
    """Stax scheduler backend emitting fused vectorized MSL kernels for MPS."""

    backend_features = OrderedSet([BackendFeature.INPLACE_BUFFERS])

    def get_backend_features(self, device: tp.device) -> OrderedSet[BackendFeature]:
        return self.backend_features

    def group_fn(
        self, sizes: Sequence[Sequence[sympy.Expr]]
    ) -> tuple[tuple[sympy.Expr, ...], ...]:
        return tuple(V.graph.sizevars.simplify(sympy_product(s)) for s in sizes)

    @staticmethod
    def _is_fusible_node(node: Any) -> bool:
        if not isinstance(node, (SchedulerNode, FusedSchedulerNode)):
            return False
        if node.is_template() or node.is_foreach():
            return False
        if getattr(node, "is_split_scan", lambda: False)():
            return False
        return True

    def can_fuse_vertical(self, node1: Any, node2: Any) -> bool:
        if not self._is_fusible_node(node1) or not self._is_fusible_node(node2):
            return False
        _, (numel1, rnumel1) = node1.group
        _, (numel2, rnumel2) = node2.group
        r1 = node1.is_reduction()
        r2 = node2.is_reduction()
        if not r1 and not r2:
            return bool(numel1 == numel2 and rnumel1 == 1 and rnumel2 == 1)
        if not r1 and r2:
            # Fuse pointwise producer into reduction consumer when shapes match.
            return bool(numel1 == V.graph.sizevars.simplify(numel2 * rnumel2))
        if r1 and not r2:
            # Fuse reduction output epilogue (e.g. mean = sum / N, rsqrt(var + eps)).
            return bool(numel1 == numel2 and rnumel2 == 1)
        return False

    def can_fuse_horizontal(self, node1: Any, node2: Any) -> bool:
        if not self._is_fusible_node(node1) or not self._is_fusible_node(node2):
            return False
        if node1.is_reduction() or node2.is_reduction():
            return False
        _, (numel1, rnumel1) = node1.group
        _, (numel2, rnumel2) = node2.group
        return bool(numel1 == numel2 and rnumel1 == 1 and rnumel2 == 1)

    def codegen_node(self, node: FusedSchedulerNode | SchedulerNode) -> None:
        device = V.graph.get_current_device_or_throw()
        parts = list(node.get_nodes())
        is_red = any(part.is_reduction() for part in parts)
        if is_red:
            red_parts = [p for p in parts if p.is_reduction()]
            _, (numel, rnumel) = red_parts[0].group
        else:
            _, (numel, rnumel) = node.group

        kernel = MetalKernel(numel, rnumel, device)
        with kernel:
            for part in parts:
                part.decide_inplace_update()
            for part in parts:
                if part.is_reduction():
                    index_vars = kernel.split_and_set_ranges(part.get_ranges())
                elif is_red and not kernel._in_post_reduction:
                    # Pointwise producer fused into reduction: map its full flattened
                    # range onto `xindex * rnumel + rindex`!
                    flat_expr = kernel._x_sym * kernel.rnumel + kernel._r_sym
                    p_ranges = list(part.get_ranges()[0])
                    kernel._index_map = {}
                    kernel._var_ranges = {}
                    p_vars = kernel._decompose_flat_index(flat_expr, p_ranges, "mx")
                    index_vars = (p_vars, [])
                else:
                    index_vars = kernel.split_and_set_ranges(part.get_ranges())
                with kernel.set_current_node(part.node):
                    part.codegen(index_vars)

        wrapper = V.graph.wrapper_code
        placeholder_name = "__STAX_METAL_KERNEL_NAME__"
        raw_source = kernel.codegen_kernel(placeholder_name)
        name = self.define_kernel(raw_source, kernel)
        kernel.kernel_name = name
        with V.set_kernel_handler(kernel):
            for part in parts:
                part.mark_run()
        V.graph.removed_buffers |= kernel.removed_buffers
        V.graph.inplaced_to_remove |= kernel.inplaced_to_remove
        kernel.call_kernel(name)

    def define_kernel(self, template_source: str, kernel: MetalKernel) -> str:
        wrapper = V.graph.wrapper_code
        existing = wrapper.src_to_kernel.get(template_source)
        if existing is not None:
            return existing

        name = f"metal_{wrapper.next_kernel_suffix()}"
        src_hash = hashlib.sha256(template_source.encode("utf-8")).hexdigest()[:12]
        msl_fn_name = f"stax_{name}_{src_hash}"
        src_code = template_source.replace("__STAX_METAL_KERNEL_NAME__", msl_fn_name)
        wrapper.src_to_kernel[template_source] = name

        imp = (
            "from tensorplay.compiler.backends.stax.codegen.metal "
            "import compile_stax_metal_kernel"
        )
        if not wrapper.imports.contains(imp):
            wrapper.imports.writeline(imp)

        is_red = bool(kernel.has_reduction or kernel._reduction_records)
        scalar_types: list[str] = ["uint", "uint"] if is_red else ["uint"]
        scalar_types.extend("long" for _ in kernel._ordered_size_syms)
        ro_mask = tuple(is_ro for _, _, _, is_ro in kernel._ordered_buffer_specs)

        body = (
            f"compile_stax_metal_kernel(\n"
            f"    {msl_fn_name!r},\n"
            f"    '''\n{src_code}''',\n"
            f"    num_buffers={len(kernel._ordered_buffer_specs)},\n"
            f"    scalar_types={tuple(scalar_types)!r},\n"
            f"    vector_width={kernel._active_vector_width},\n"
            f"    threads_per_threadgroup=(256, 1, 1),\n"
            f"    dispatch_threadgroups={is_red!r},\n"
            f"    readonly_buffer_mask={ro_mask!r},\n"
            f")"
        )
        wrapper.define_kernel(name, body, None, gpu=True)
        return name

    def codegen_sync(self) -> None:
        V.graph.wrapper_code.writeline("tp.mps.synchronize()")

    def flush(self) -> None:
        return None


def register_metal_backend(wrapper_codegen_cls: Any = None) -> None:
    """Register Apple Silicon MPS device-op overrides and MetalScheduling in Stax."""
    register_device_op_overrides("mps", MetalDeviceOpOverrides())
    if get_scheduling_for_device("mps") is None:
        if wrapper_codegen_cls is None:
            from .wrapper import PythonWrapperCodegen

            wrapper_codegen_cls = PythonWrapperCodegen
        register_backend_for_device(
            "mps",
            lambda scheduling: MetalScheduling(scheduling),
            wrapper_codegen_cls,
        )


register_device_op_overrides("mps", MetalDeviceOpOverrides())
