"""Deployment packages for compiled CPU and CUDA regions.

A package is a directory holding everything a compiled region needs to run
without this compiler:

================  ==========================================================
``model.so``      the generated kernels plus the entry point
``weights.bin``   the constants the region reads, packed in slot order
``metadata.json`` the slot table, constant FQNs, device type, and any device
                  kernel metadata (shapes, strides, dtypes)
``aoti_metadata.h`` the same table as C++ ``constexpr`` values
``aoti_entry.cpp`` the C entry point, generated from the table
``kernels/``      compiled device kernel binaries (``.cubin``) for CUDA
================  ==========================================================

The entry points are

.. code-block:: c

    int aoti_entry(const void* const* inputs, void* const* outputs,
                   const long* sizevars);
    int aoti_entry_on_stream(const void* const* inputs, void* const* outputs,
                             const long* sizevars, void* stream);
    int aoti_set_constants(const void* const* constants);
    int aoti_set_device(int device_index);
    int aoti_set_kernels_dir(const char* dir);

``inputs`` are the region's own arguments in order; ``outputs`` are buffers
the caller provides, one per result; ``sizevars`` carries the values of the
symbols the region was built with (none for a package built from concrete
inputs).  Constants the region reads from its program are baked into
``weights.bin`` and handed over once via ``aoti_set_constants``.

Both CPU and CUDA schedules produced by the C++ wrapper (host kernels,
runtime-dispatched extern kernels such as GEMM/attention, and compiled Triton
``.cubin`` kernels) are supported and packaged into zero-copy ``.play``
executables via :func:`tensorplay.export.compile_play` and executed natively
via :func:`tensorplay.export.load_play` or the zero-Python C11 ``tp_play_*``
runtime in ``libp10``.
"""

from __future__ import annotations

import copy
import ctypes
import hashlib
import json
import os
import tempfile
from dataclasses import dataclass
from typing import Any, Optional, Sequence

import sympy

import tensorplay as tp

from .codegen.cpp_wrapper import CppWrapperModule
from .cpp_builder import CppBuilder, CppOptions, cpp_wrapper_build_options

ROLE_INPUT = "input"
ROLE_OUTPUT = "output"
ROLE_CONSTANT = "constant"
ROLE_INTERMEDIATE = "intermediate"

#: Written into every package so a reader can refuse a format it does not
#: know rather than misread it.
PACKAGE_FORMAT = "tensorplay-aot-package"
PACKAGE_VERSION = 1

#: The files a package is made of.
MODEL_LIBRARY = "model.so"
WEIGHTS_FILE = "weights.bin"
METADATA_FILE = "metadata.json"
METADATA_HEADER = "aoti_metadata.h"
ENTRY_SOURCE = "aoti_entry.cpp"
KERNELS_DIR = "kernels"

_ENTRY_SYMBOL = "aoti_entry"
_ENTRY_STREAM_SYMBOL = "aoti_entry_on_stream"
_CONSTANTS_SYMBOL = "aoti_set_constants"
_SET_DEVICE_SYMBOL = "aoti_set_device"
_SET_KERNELS_DIR_SYMBOL = "aoti_set_kernels_dir"
_EVAL_SLOT_LAYOUT_SYMBOL = "aoti_eval_slot_layout"
_QUERY_OUTPUT_SHAPE_SYMBOL = "aoti_query_output_shape"

#: Device types as the entry point's table records them; the numbers are the
#: ones the generated wrapper's ``TpTensorBuffer`` carries.
_DEVICE_CODES = {
    "cpu": 0,
    "cuda": 1,
    "hip": 2,
    "mps": 3,
    "mtia": 4,
    "xpu": 5,
    "hpu": 6,
    "privateuse1": 7,
    "vulkan": 8,
    "meta": 9,
    "unknown": 10,
}

_ROLE_CODES = {
    ROLE_INPUT: 0,
    ROLE_OUTPUT: 1,
    ROLE_CONSTANT: 2,
    ROLE_INTERMEDIATE: 3,
}


def _normalize_device_type(device: Any) -> str:
    dev_type = getattr(device, "type", None)
    if isinstance(dev_type, str):
        return dev_type
    text = str(device)
    return text.split(":", 1)[0]


class PackageError(RuntimeError):
    """A region cannot be written as a package, or a package cannot be read."""


@dataclass(frozen=True)
class PackageSlot:
    """One buffer the entry point's table describes.

    ``offset`` and ``nbytes`` are meaningful for a constant: they say where
    its bytes sit in ``weights.bin``.
    """

    index: int
    name: str
    role: str
    shape: tuple[int, ...]
    stride: tuple[int, ...]
    dtype: str
    dtype_code: int
    itemsize: int
    device: str
    offset: int = 0
    nbytes: int = 0
    sym_shape: tuple[str, ...] = ()
    sym_stride: tuple[str, ...] = ()
    base_shape: tuple[int, ...] = ()
    storage_offset: int = 0
    base_slot: int = -1
    view_byte_offset: int = 0

    @property
    def is_dynamic(self) -> bool:
        return any(int(extent) < 0 for extent in self.shape) or any(
            int(s) < 0 for s in self.stride
        )

    @property
    def numel(self) -> int:
        if any(int(extent) < 0 for extent in self.shape):
            return -1
        result = 1
        for extent in self.shape:
            result *= int(extent)
        return result


@dataclass(frozen=True)
class TritonKernelMeta:
    """One compiled Triton kernel embedded in a CUDA AOT package."""

    index: int
    name: str
    symbol: str
    cubin: str
    block_x: int
    shared: int
    live_mask: int
    extra_null: int
    xblock: int
    yblock: int
    zblock: int


@dataclass(frozen=True)
class PackageSpec:
    """What a package contains, as data."""

    slots: tuple[PackageSlot, ...]
    sizevar_names: tuple[str, ...]
    #: Digest of the generated sources and the flags they were built with.
    source_digest: str
    triton_kernels: tuple[TritonKernelMeta, ...] = ()
    constant_fqns: tuple[str, ...] = ()
    device_type: str = "cpu"
    kernel_sizevar_exprs: tuple[str, ...] = ()

    @property
    def inputs(self) -> tuple[PackageSlot, ...]:
        return tuple(slot for slot in self.slots if slot.role == ROLE_INPUT)

    @property
    def outputs(self) -> tuple[PackageSlot, ...]:
        return tuple(slot for slot in self.slots if slot.role == ROLE_OUTPUT)

    @property
    def constants(self) -> tuple[PackageSlot, ...]:
        return tuple(slot for slot in self.slots if slot.role == ROLE_CONSTANT)

    @property
    def uses_cuda(self) -> bool:
        if self.device_type == "cuda" or self.triton_kernels:
            return True
        return any(_normalize_device_type(slot.device) == "cuda" for slot in self.slots)

    def to_metadata(self) -> dict[str, Any]:
        slots_payload = []
        for slot in self.slots:
            entry_dict: dict[str, Any] = {
                "index": slot.index,
                "name": slot.name,
                "role": slot.role,
                "role_code": _ROLE_CODES[slot.role],
                "shape": list(slot.shape),
                "stride": list(slot.stride),
                "dtype": slot.dtype,
                "dtype_code": slot.dtype_code,
                "itemsize": slot.itemsize,
                "device": slot.device,
                "offset": slot.offset,
                "nbytes": slot.nbytes,
            }
            if slot.sym_shape:
                entry_dict["sym_shape"] = list(slot.sym_shape)
            if slot.sym_stride:
                entry_dict["sym_stride"] = list(slot.sym_stride)
            if slot.base_shape:
                entry_dict["base_shape"] = list(slot.base_shape)
            if slot.storage_offset:
                entry_dict["storage_offset"] = int(slot.storage_offset)
            slots_payload.append(entry_dict)
        payload: dict[str, Any] = {
            "format": PACKAGE_FORMAT,
            "version": PACKAGE_VERSION,
            "entry": _ENTRY_SYMBOL,
            "entry_on_stream": _ENTRY_STREAM_SYMBOL,
            "constants_entry": _CONSTANTS_SYMBOL,
            "eval_slot_layout": _EVAL_SLOT_LAYOUT_SYMBOL,
            "query_output_shape": _QUERY_OUTPUT_SHAPE_SYMBOL,
            "device_type": self.device_type,
            "source_digest": self.source_digest,
            "sizevars": list(self.sizevar_names),
            "constant_fqns": list(self.constant_fqns),
            "slots": slots_payload,
        }
        if self.triton_kernels:
            payload["triton_kernels"] = [
                {
                    "index": k.index,
                    "name": k.name,
                    "symbol": k.symbol,
                    "cubin": k.cubin,
                    "block_x": k.block_x,
                    "shared": k.shared,
                    "live_mask": k.live_mask,
                    "extra_null": k.extra_null,
                    "xblock": k.xblock,
                    "yblock": k.yblock,
                    "zblock": k.zblock,
                }
                for k in self.triton_kernels
            ]
        return payload

    @classmethod
    def from_metadata(cls, payload: dict[str, Any]) -> "PackageSpec":
        if payload.get("format") != PACKAGE_FORMAT:
            raise PackageError(
                f"{METADATA_FILE} declares format {payload.get('format')!r}, "
                f"expected {PACKAGE_FORMAT!r}"
            )
        version = payload.get("version")
        if version != PACKAGE_VERSION:
            raise PackageError(
                f"{METADATA_FILE} declares version {version!r}, this build "
                f"reads {PACKAGE_VERSION}"
            )
        slots = []
        for entry in payload.get("slots", []):
            role = entry.get("role")
            if role not in _ROLE_CODES:
                raise PackageError(f"unknown slot role {role!r} in {METADATA_FILE}")
            slots.append(
                PackageSlot(
                    index=int(entry["index"]),
                    name=str(entry["name"]),
                    role=role,
                    shape=tuple(int(s) for s in entry.get("shape", ())),
                    stride=tuple(int(s) for s in entry.get("stride", ())),
                    dtype=str(entry["dtype"]),
                    dtype_code=int(entry["dtype_code"]),
                    itemsize=int(entry["itemsize"]),
                    device=str(entry["device"]),
                    offset=int(entry.get("offset", 0)),
                    nbytes=int(entry.get("nbytes", 0)),
                    sym_shape=tuple(str(s) for s in entry.get("sym_shape", ())),
                    sym_stride=tuple(str(s) for s in entry.get("sym_stride", ())),
                    base_shape=tuple(int(s) for s in entry.get("base_shape", ())),
                    storage_offset=int(entry.get("storage_offset", 0)),
                )
            )
        slots.sort(key=lambda slot: slot.index)
        triton_kernels = tuple(
            TritonKernelMeta(
                index=int(k["index"]),
                name=str(k["name"]),
                symbol=str(k["symbol"]),
                cubin=str(k["cubin"]),
                block_x=int(k["block_x"]),
                shared=int(k["shared"]),
                live_mask=int(k["live_mask"]),
                extra_null=int(k["extra_null"]),
                xblock=int(k["xblock"]),
                yblock=int(k["yblock"]),
                zblock=int(k["zblock"]),
            )
            for k in payload.get("triton_kernels", ())
        )
        device_type = str(payload.get("device_type") or "")
        if not device_type:
            device_type = (
                "cuda"
                if triton_kernels
                or any(_normalize_device_type(s.device) == "cuda" for s in slots)
                else "cpu"
            )
        return cls(
            slots=tuple(slots),
            sizevar_names=tuple(str(name) for name in payload.get("sizevars", ())),
            source_digest=str(payload.get("source_digest", "")),
            triton_kernels=triton_kernels,
            constant_fqns=tuple(
                str(name) for name in payload.get("constant_fqns", ())
            ),
            device_type=device_type,
        )


# ---------------------------------------------------------------------------
# C++ code generation
# ---------------------------------------------------------------------------

_HEADER_TEMPLATE = """\
// Generated by the TensorPlay AOT package builder.  Do not edit.
#pragma once

#include <algorithm>
#include <cstdint>
#include <cstdlib>

namespace aoti {{

enum Role : int {{
    kInput = {input},
    kOutput = {output},
    kConstant = {constant},
    kIntermediate = {intermediate},
}};

struct Slot {{
    const char* name;
    int role;
    int dim;
    int dtype;
    int itemsize;
    int device;
    const int64_t* sizes;
    const int64_t* strides;
    // Where this slot's bytes sit in weights.bin, for a constant.
    int64_t offset;
    int64_t nbytes;
    // When >= 0, this slot aliases table[base_slot].data + view_byte_offset.
    int base_slot;
    int64_t view_byte_offset;
}};

struct TritonKernel {{
    int index;
    const char* name;
    const char* symbol;
    const char* cubin;
    unsigned block_x;
    unsigned shared;
    uint64_t live_mask;
    int extra_null;
    int xblock;
    int yblock;
    int zblock;
}};

{shape_arrays}

static constexpr Slot kSlots[] = {{
{slot_rows}
}};

{triton_table}

static constexpr int kNumSlots = {num_slots};
static constexpr int kNumInputs = {num_inputs};
static constexpr int kNumOutputs = {num_outputs};
static constexpr int kNumConstants = {num_constants};
static constexpr int kNumIntermediates = {num_intermediates};
static constexpr int kNumTritonKernels = {num_triton_kernels};
static constexpr int kUsesCuda = {uses_cuda};
static constexpr int kNumSizevars = {num_sizevars};
static constexpr int kNumKernelSizevars = {num_kernel_sizevars};
static constexpr int kMaxSlotRank = {max_slot_rank};
static constexpr int kOutputSlotIndices[kNumOutputs > 0 ? kNumOutputs : 1] = {{{output_slot_indices}}};
{sizevar_names}

inline int64_t floor_div(int64_t a, int64_t b) {{
    int64_t q = a / b;
    int64_t r = a % b;
    return (r != 0 && ((r < 0) != (b < 0))) ? (q - 1) : q;
}}

inline int64_t py_mod(int64_t a, int64_t b) {{
    int64_t r = a % b;
    return (r != 0 && ((r < 0) != (b < 0))) ? (r + b) : r;
}}

inline int eval_slot_layout(int slot_idx, const long* sizevars,
                            int64_t* out_sizes, int64_t* out_strides) {{
    if (slot_idx < 0 || slot_idx >= kNumSlots) {{
        return 1;
    }}
    switch (slot_idx) {{
{eval_slot_cases}
        default:
            return 1;
    }}
}}

inline void eval_kernel_sizevars(const long* sizevars, long* out_kernel_sizevars) {{
    (void)sizevars;
    (void)out_kernel_sizevars;
{eval_kernel_sv_body}
}}
}}  // namespace aoti
"""


def _cpp_string(value: str) -> str:
    return '"' + value.replace("\\", "\\\\").replace('"', '\\"') + '"'


def _sym_to_cpp(expr: Any, sym_to_idx: dict[str, int]) -> str:
    """Emit a C++ int64_t expression computing a symbolic shape/stride dim."""

    if isinstance(expr, bool):
        return f"{int(expr)}LL"
    if isinstance(expr, int):
        return f"{expr}LL"
    s = sympy.sympify(expr)
    if s.is_Integer:
        return f"{int(s)}LL"
    if isinstance(s, sympy.Symbol):
        name = str(s)
        if name not in sym_to_idx:
            raise PackageError(
                f"symbolic expression references unknown sizevar {name!r}"
            )
        return f"static_cast<int64_t>(sizevars[{sym_to_idx[name]}])"
    cls_name = type(s).__name__
    if cls_name == "FloorDiv":
        a, b = s.args
        return f"aoti::floor_div({_sym_to_cpp(a, sym_to_idx)}, {_sym_to_cpp(b, sym_to_idx)})"
    if cls_name == "ModularIndexing":
        a, div, mod = s.args
        return (
            f"aoti::py_mod(aoti::floor_div({_sym_to_cpp(a, sym_to_idx)}, "
            f"{_sym_to_cpp(div, sym_to_idx)}), {_sym_to_cpp(mod, sym_to_idx)})"
        )
    if isinstance(s, sympy.Add):
        parts = [_sym_to_cpp(arg, sym_to_idx) for arg in s.args]
        return "(" + " + ".join(parts) + ")"
    if isinstance(s, sympy.Mul):
        num_factors = []
        den_factors = []
        for arg in s.args:
            if isinstance(arg, sympy.Rational) and not arg.is_Integer:
                if int(arg.p) != 1:
                    num_factors.append(f"{int(arg.p)}LL")
                den_factors.append(f"{int(arg.q)}LL")
            else:
                num_factors.append(_sym_to_cpp(arg, sym_to_idx))
        num_expr = "(" + " * ".join(num_factors) + ")" if num_factors else "1LL"
        if den_factors:
            den_expr = "(" + " * ".join(den_factors) + ")"
            return f"aoti::floor_div({num_expr}, {den_expr})"
        return num_expr
    if isinstance(s, sympy.Pow):
        base, exp = s.args
        if exp.is_Integer and int(exp) >= 0:
            k = int(exp)
            if k == 0:
                return "1LL"
            b_cpp = _sym_to_cpp(base, sym_to_idx)
            if k == 1:
                return b_cpp
            return "(" + " * ".join([b_cpp] * k) + ")"
        raise PackageError(f"unsupported symbolic power expression {s!r}")
    if isinstance(s, sympy.Max):
        acc = _sym_to_cpp(s.args[0], sym_to_idx)
        for arg in s.args[1:]:
            acc = f"std::max<int64_t>({acc}, {_sym_to_cpp(arg, sym_to_idx)})"
        return acc
    if isinstance(s, sympy.Min):
        acc = _sym_to_cpp(s.args[0], sym_to_idx)
        for arg in s.args[1:]:
            acc = f"std::min<int64_t>({acc}, {_sym_to_cpp(arg, sym_to_idx)})"
        return acc
    if isinstance(s, sympy.Mod):
        a, b = s.args
        return f"aoti::py_mod({_sym_to_cpp(a, sym_to_idx)}, {_sym_to_cpp(b, sym_to_idx)})"
    if isinstance(s, sympy.Abs):
        return f"std::llabs({_sym_to_cpp(s.args[0], sym_to_idx)})"
    if s.func == sympy.floor:
        return _sym_to_cpp(s.args[0], sym_to_idx)
    if s.func == sympy.ceiling:
        arg = s.args[0]
        if isinstance(arg, sympy.Mul):
            num_factors = []
            den_factors = []
            for factor in arg.args:
                if isinstance(factor, sympy.Rational) and not factor.is_Integer:
                    if int(factor.p) != 1:
                        num_factors.append(f"{int(factor.p)}LL")
                    den_factors.append(f"{int(factor.q)}LL")
                else:
                    num_factors.append(_sym_to_cpp(factor, sym_to_idx))
            if den_factors:
                num_expr = "(" + " * ".join(num_factors) + ")" if num_factors else "1LL"
                den_expr = "(" + " * ".join(den_factors) + ")"
                return f"aoti::floor_div(({num_expr} + {den_expr} - 1LL), {den_expr})"
        return _sym_to_cpp(arg, sym_to_idx)
    raise PackageError(f"unsupported symbolic expression in AOT package: {s!r}")


def _eval_sym_expr_py(expr_str: str, env: dict[str, int]) -> int:
    """Evaluate a serialized symbolic shape/stride expression in Python."""

    try:
        return int(expr_str)
    except ValueError:
        pass
    from .codegen.index_expr import FloorDiv, ModularIndexing

    locals_map: dict[str, Any] = {
        "FloorDiv": FloorDiv,
        "ModularIndexing": ModularIndexing,
        "Max": sympy.Max,
        "Min": sympy.Min,
        "Mod": sympy.Mod,
    }
    for name, val in env.items():
        locals_map[name] = sympy.Integer(int(val))
    expr = sympy.sympify(expr_str, locals=locals_map)
    return int(expr)


def _emit_metadata_header(spec: PackageSpec) -> str:
    shape_arrays = []
    slot_rows = []
    eval_slot_cases = []
    sym_to_idx = {name: i for i, name in enumerate(spec.sizevar_names)}
    output_slot_indices: list[int] = []
    max_slot_rank = 1

    for slot in spec.slots:
        if slot.role == ROLE_OUTPUT:
            output_slot_indices.append(slot.index)
        max_slot_rank = max(max_slot_rank, len(slot.shape))
        # A zero-length C array is not valid C++; a dim-0 buffer is described
        # by a single unused element instead.
        shape_name = f"kSizes{slot.index}"
        stride_name = f"kStrides{slot.index}"
        shape = tuple(slot.shape) or (0,)
        stride = tuple(slot.stride) or (0,)
        shape_arrays.append(
            f"static constexpr int64_t {shape_name}[] = "
            f"{{{', '.join(str(int(s)) for s in shape)}}};"
        )
        shape_arrays.append(
            f"static constexpr int64_t {stride_name}[] = "
            f"{{{', '.join(str(int(s)) for s in stride)}}};"
        )
        dev_code = _DEVICE_CODES.get(_normalize_device_type(slot.device), 10)
        slot_rows.append(
            f"    {{{_cpp_string(slot.name)}, {_ROLE_CODES[slot.role]}, "
            f"{len(slot.shape)}, {slot.dtype_code}, {slot.itemsize}, "
            f"{dev_code}, {shape_name}, {stride_name}, "
            f"{int(slot.offset)}, {int(slot.nbytes)}, "
            f"{int(slot.base_slot)}, {int(slot.view_byte_offset)}}}"
        )
        sym_shape = slot.sym_shape if len(slot.sym_shape) == len(slot.shape) else tuple(str(int(s)) for s in slot.shape)
        sym_stride = slot.sym_stride if len(slot.sym_stride) == len(slot.stride) else tuple(str(int(s)) for s in slot.stride)
        case_lines = [f"        case {slot.index}: {{"]
        if slot.is_dynamic:
            case_lines.append("            if (sizevars == nullptr) return 2;")
        if len(slot.shape) == 0:
            case_lines.append("            if (out_sizes) out_sizes[0] = 0;")
            case_lines.append("            if (out_strides) out_strides[0] = 0;")
        else:
            for d, expr_str in enumerate(sym_shape):
                cpp_expr = _sym_to_cpp(expr_str, sym_to_idx)
                case_lines.append(f"            if (out_sizes) out_sizes[{d}] = {cpp_expr};")
            for d, expr_str in enumerate(sym_stride):
                cpp_expr = _sym_to_cpp(expr_str, sym_to_idx)
                case_lines.append(f"            if (out_strides) out_strides[{d}] = {cpp_expr};")
        case_lines.append("            return 0;")
        case_lines.append("        }")
        eval_slot_cases.append("\n".join(case_lines))

    if spec.triton_kernels:
        triton_rows = [
            f"    {{{int(k.index)}, {_cpp_string(k.name)}, "
            f"{_cpp_string(k.symbol)}, {_cpp_string(k.cubin)}, "
            f"{int(k.block_x)}u, {int(k.shared)}u, "
            f"{int(k.live_mask)}ULL, {int(k.extra_null)}, "
            f"{int(k.xblock)}, {int(k.yblock)}, {int(k.zblock)}}}"
            for k in spec.triton_kernels
        ]
        triton_table = (
            "static constexpr TritonKernel kTritonKernels[] = {\n"
            + ",\n".join(triton_rows)
            + "\n};"
        )
    else:
        triton_table = (
            "static constexpr TritonKernel kTritonKernels[] = {\n"
            '    {0, "", "", "", 0u, 0u, 0ULL, 0, 1, 1, 1}\n};'
        )
    sizevar_names = ""
    if spec.sizevar_names:
        rendered = ", ".join(_cpp_string(name) for name in spec.sizevar_names)
        sizevar_names = f"static constexpr const char* kSizevarNames[] = {{{rendered}}};"

    kernel_sv_exprs = (
        spec.kernel_sizevar_exprs
        if spec.kernel_sizevar_exprs
        else spec.sizevar_names
    )
    eval_kernel_sv_lines = []
    for k_idx, expr_str in enumerate(kernel_sv_exprs):
        cpp_expr = _sym_to_cpp(expr_str, sym_to_idx)
        eval_kernel_sv_lines.append(
            f"    out_kernel_sizevars[{k_idx}] = static_cast<long>({cpp_expr});"
        )

    counts = {role: 0 for role in _ROLE_CODES}
    for slot in spec.slots:
        if slot.role == ROLE_INTERMEDIATE and slot.base_slot >= 0:
            continue
        counts[slot.role] += 1
    out_indices_str = ", ".join(str(idx) for idx in output_slot_indices) if output_slot_indices else "0"
    return _HEADER_TEMPLATE.format(
        input=_ROLE_CODES[ROLE_INPUT],
        output=_ROLE_CODES[ROLE_OUTPUT],
        constant=_ROLE_CODES[ROLE_CONSTANT],
        intermediate=_ROLE_CODES[ROLE_INTERMEDIATE],
        shape_arrays="\n".join(shape_arrays),
        slot_rows=",\n".join(slot_rows),
        triton_table=triton_table,
        num_slots=len(spec.slots),
        num_inputs=counts[ROLE_INPUT],
        num_outputs=counts[ROLE_OUTPUT],
        num_constants=counts[ROLE_CONSTANT],
        num_intermediates=counts[ROLE_INTERMEDIATE],
        num_triton_kernels=len(spec.triton_kernels),
        uses_cuda=1 if spec.uses_cuda else 0,
        num_sizevars=len(spec.sizevar_names),
        num_kernel_sizevars=len(kernel_sv_exprs),
        max_slot_rank=max_slot_rank,
        output_slot_indices=out_indices_str,
        sizevar_names=sizevar_names,
        eval_slot_cases="\n".join(eval_slot_cases),
        eval_kernel_sv_body="\n".join(eval_kernel_sv_lines),
    )


_ENTRY_TEMPLATE = """\
// Generated by the TensorPlay AOT package builder.  Do not edit.
#include "aoti_metadata.h"

#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <dlfcn.h>
#include <mutex>
#include <new>
#include <string>

// The buffer layout the generated wrapper reads.  It is the same plain
// structure the wrapper itself declares; keeping the two in step is the
// package builder's job.
struct TpTensorBuffer {
    void* data;
    const int64_t* sizes;
    const int64_t* strides;
    int64_t dim;
    int32_t dtype;
    int32_t device_type;
    int32_t device_index;
};

extern "C" void call(TpTensorBuffer* tensor_data, long* sizevars);
extern "C" void call_stream(TpTensorBuffer* tensor_data, long* sizevars, void* stream);
extern "C" void tp_set_triton_kernel(
    int idx, void* func, unsigned block_x, unsigned shared_mem,
    uint64_t live_mask, int extra_null_args,
    int xblock, int yblock, int zblock);

using aoti::kSlots;

namespace {

std::mutex g_mutex;
void* g_constants[aoti::kNumConstants > 0 ? aoti::kNumConstants : 1] = {nullptr};
void* g_scratch[aoti::kNumIntermediates > 0 ? aoti::kNumIntermediates : 1] = {nullptr};
std::size_t g_scratch_cap[aoti::kNumIntermediates > 0 ? aoti::kNumIntermediates : 1] = {0};
bool g_scratch_is_cuda[aoti::kNumIntermediates > 0 ? aoti::kNumIntermediates : 1] = {false};
void* g_cu_modules[aoti::kNumTritonKernels > 0 ? aoti::kNumTritonKernels : 1] = {nullptr};
bool g_ready = false;
bool g_triton_ready = false;
int g_device_index = 0;
std::string g_kernels_dir;

struct CudaApi {
    using CuInitFn = int (*)(unsigned);
    using CuDeviceGetFn = int (*)(int*, int);
    using CuDevicePrimaryCtxRetainFn = int (*)(void**, int);
    using CuCtxGetCurrentFn = int (*)(void**);
    using CuCtxSetCurrentFn = int (*)(void*);
    using CuModuleLoadFn = int (*)(void**, const char*);
    using CuModuleUnloadFn = int (*)(void*);
    using CuModuleGetFunctionFn = int (*)(void**, void*, const char*);
    using CuFuncSetAttributeFn = int (*)(void*, int, int);
    using CudaGetDeviceFn = int (*)(int*);
    using CudaSetDeviceFn = int (*)(int);
    using CudaMallocFn = int (*)(void**, std::size_t);
    using CudaFreeFn = int (*)(void*);

    CuInitFn cuInit = nullptr;
    CuDeviceGetFn cuDeviceGet = nullptr;
    CuDevicePrimaryCtxRetainFn cuDevicePrimaryCtxRetain = nullptr;
    CuCtxGetCurrentFn cuCtxGetCurrent = nullptr;
    CuCtxSetCurrentFn cuCtxSetCurrent = nullptr;
    CuModuleLoadFn cuModuleLoad = nullptr;
    CuModuleUnloadFn cuModuleUnload = nullptr;
    CuModuleGetFunctionFn cuModuleGetFunction = nullptr;
    CuFuncSetAttributeFn cuFuncSetAttribute = nullptr;
    CudaGetDeviceFn cudaGetDevice = nullptr;
    CudaSetDeviceFn cudaSetDevice = nullptr;
    CudaMallocFn cudaMalloc = nullptr;
    CudaFreeFn cudaFree = nullptr;
    std::once_flag init_flag;

    static void* resolve_sym(void* handle, const char* name) {
        void* sym = dlsym(RTLD_DEFAULT, name);
        if (!sym && handle) sym = dlsym(handle, name);
        return sym;
    }

    void init() {
        std::call_once(init_flag, [this]() {
            void* h_driver = dlopen("libcuda.so.1", RTLD_LAZY | RTLD_LOCAL);
            void* h_rt = dlopen("libcudart.so", RTLD_LAZY | RTLD_LOCAL);
            if (!h_rt) h_rt = dlopen("libcudart.so.13", RTLD_LAZY | RTLD_LOCAL);
            if (!h_rt) h_rt = dlopen("libcudart.so.12", RTLD_LAZY | RTLD_LOCAL);
            cuInit = reinterpret_cast<CuInitFn>(resolve_sym(h_driver, "cuInit"));
            cuDeviceGet = reinterpret_cast<CuDeviceGetFn>(resolve_sym(h_driver, "cuDeviceGet"));
            cuDevicePrimaryCtxRetain = reinterpret_cast<CuDevicePrimaryCtxRetainFn>(
                resolve_sym(h_driver, "cuDevicePrimaryCtxRetain"));
            cuCtxGetCurrent = reinterpret_cast<CuCtxGetCurrentFn>(
                resolve_sym(h_driver, "cuCtxGetCurrent"));
            cuCtxSetCurrent = reinterpret_cast<CuCtxSetCurrentFn>(
                resolve_sym(h_driver, "cuCtxSetCurrent"));
            cuModuleLoad = reinterpret_cast<CuModuleLoadFn>(
                resolve_sym(h_driver, "cuModuleLoad"));
            cuModuleUnload = reinterpret_cast<CuModuleUnloadFn>(
                resolve_sym(h_driver, "cuModuleUnload"));
            cuModuleGetFunction = reinterpret_cast<CuModuleGetFunctionFn>(
                resolve_sym(h_driver, "cuModuleGetFunction"));
            cuFuncSetAttribute = reinterpret_cast<CuFuncSetAttributeFn>(
                resolve_sym(h_driver, "cuFuncSetAttribute"));
            cudaGetDevice = reinterpret_cast<CudaGetDeviceFn>(
                resolve_sym(h_rt, "cudaGetDevice"));
            cudaSetDevice = reinterpret_cast<CudaSetDeviceFn>(
                resolve_sym(h_rt, "cudaSetDevice"));
            cudaMalloc = reinterpret_cast<CudaMallocFn>(resolve_sym(h_rt, "cudaMalloc"));
            cudaFree = reinterpret_cast<CudaFreeFn>(resolve_sym(h_rt, "cudaFree"));
        });
    }
};

CudaApi& cuda_api() {
    static CudaApi api;
    api.init();
    return api;
}

struct ScopedDeviceGuard {
    int prev_device = -1;
    bool switched = false;
    explicit ScopedDeviceGuard(int dev) {
        if (!aoti::kUsesCuda || dev < 0) return;
        auto& api = cuda_api();
        if (api.cudaGetDevice && api.cudaSetDevice &&
            api.cudaGetDevice(&prev_device) == 0 && prev_device != dev) {
            if (api.cudaSetDevice(dev) == 0) {
                switched = true;
            }
        }
    }
    ~ScopedDeviceGuard() {
        if (switched && prev_device >= 0) {
            auto& api = cuda_api();
            if (api.cudaSetDevice) {
                api.cudaSetDevice(prev_device);
            }
        }
    }
};

std::size_t slot_bytes_from_sizes(const aoti::Slot& slot, const int64_t* sizes) {
    std::size_t elements = 1;
    for (int d = 0; d < slot.dim; ++d) {
        if (sizes[d] < 0) return 0;
        elements *= static_cast<std::size_t>(sizes[d]);
    }
    return elements * static_cast<std::size_t>(slot.itemsize);
}

void* allocate_cpu_scratch(std::size_t bytes) {
    constexpr std::size_t kAlignment = 64;
    const std::size_t rounded = ((bytes + kAlignment - 1) / kAlignment) * kAlignment;
    void* memory = nullptr;
    if (posix_memalign(&memory, kAlignment, rounded == 0 ? kAlignment : rounded) != 0) {
        return nullptr;
    }
    return memory;
}

void* allocate_cuda_scratch(std::size_t bytes) {
    auto& api = cuda_api();
    if (!api.cudaMalloc) return nullptr;
    void* memory = nullptr;
    const std::size_t req = bytes == 0 ? 64 : bytes;
    if (api.cudaMalloc(&memory, req) != 0) {
        return nullptr;
    }
    return memory;
}

// Caller holds g_mutex. Ensures scratch buffer `scratch_index` has at least
// `need_bytes` capacity (high-water-mark growth for dynamic shapes).
bool ensure_scratch_buffer_locked(int scratch_index, const aoti::Slot& slot,
                                  const int64_t* sizes) {
    for (int d = 0; d < slot.dim; ++d) {
        if (sizes[d] < 0) {
            std::fprintf(stderr, "aoti: negative dynamic extent for scratch %s\\n",
                         slot.name);
            return false;
        }
    }
    std::size_t need = slot_bytes_from_sizes(slot, sizes);
    if (need == 0) need = 64;
    const bool is_cuda = (slot.device == 1);
    if (g_scratch[scratch_index] != nullptr &&
        g_scratch_is_cuda[scratch_index] == is_cuda &&
        g_scratch_cap[scratch_index] >= need) {
        return true;
    }
    auto& api = cuda_api();
    if (g_scratch[scratch_index] != nullptr) {
        if (g_scratch_is_cuda[scratch_index]) {
            if (api.cudaFree) api.cudaFree(g_scratch[scratch_index]);
        } else {
            std::free(g_scratch[scratch_index]);
        }
        g_scratch[scratch_index] = nullptr;
        g_scratch_cap[scratch_index] = 0;
    }
    void* mem = is_cuda ? allocate_cuda_scratch(need) : allocate_cpu_scratch(need);
    if (mem == nullptr) {
        std::fprintf(stderr, "aoti: scratch buffer %s could not be allocated\\n",
                     slot.name);
        return false;
    }
    g_scratch[scratch_index] = mem;
    g_scratch_cap[scratch_index] = need;
    g_scratch_is_cuda[scratch_index] = is_cuda;
    return true;
}

void free_scratch_buffers_locked() {
    auto& api = cuda_api();
    for (int i = 0; i < aoti::kNumIntermediates; ++i) {
        if (g_scratch[i] == nullptr) continue;
        if (g_scratch_is_cuda[i]) {
            if (api.cudaFree) api.cudaFree(g_scratch[i]);
        } else {
            std::free(g_scratch[i]);
        }
        g_scratch[i] = nullptr;
        g_scratch_cap[i] = 0;
        g_scratch_is_cuda[i] = false;
    }
    g_ready = false;
}

void unload_triton_modules_locked() {
    auto& api = cuda_api();
    for (int i = 0; i < aoti::kNumTritonKernels; ++i) {
        if (g_cu_modules[i] != nullptr && api.cuModuleUnload) {
            api.cuModuleUnload(g_cu_modules[i]);
        }
        g_cu_modules[i] = nullptr;
    }
    g_triton_ready = false;
}

bool ensure_cuda_context_locked() {
    auto& api = cuda_api();
    if (api.cudaSetDevice) {
        if (api.cudaSetDevice(g_device_index) != 0) {
            std::fprintf(stderr, "aoti: cudaSetDevice(%d) failed\\n", g_device_index);
            return false;
        }
    }
    if (aoti::kNumTritonKernels > 0) {
        if (!api.cuInit || !api.cuCtxGetCurrent || !api.cuDeviceGet ||
            !api.cuDevicePrimaryCtxRetain || !api.cuCtxSetCurrent ||
            !api.cuModuleLoad || !api.cuModuleGetFunction) {
            std::fprintf(stderr, "aoti: CUDA driver symbols could not be resolved\\n");
            return false;
        }
        if (api.cuInit(0) != 0) {
            std::fprintf(stderr, "aoti: cuInit failed\\n");
            return false;
        }
        void* ctx = nullptr;
        if (api.cuCtxGetCurrent(&ctx) != 0 || ctx == nullptr) {
            int dev = 0;
            if (api.cuDeviceGet(&dev, g_device_index) != 0 ||
                api.cuDevicePrimaryCtxRetain(&ctx, dev) != 0 ||
                api.cuCtxSetCurrent(ctx) != 0) {
                std::fprintf(stderr, "aoti: failed to activate primary CUDA context on device %d\\n",
                             g_device_index);
                return false;
            }
        }
    }
    return true;
}

bool prepare_triton_kernels_locked() {
    if (g_triton_ready || aoti::kNumTritonKernels <= 0) {
        g_triton_ready = true;
        return true;
    }
    auto& api = cuda_api();
    constexpr int kAttrMaxDynamicSharedSizeBytes = 8;
    for (int i = 0; i < aoti::kNumTritonKernels; ++i) {
        const aoti::TritonKernel& tk = aoti::kTritonKernels[i];
        std::string path = g_kernels_dir;
        if (!path.empty() && path.back() != '/') {
            path.push_back('/');
        }
        path += tk.cubin;
        void* mod = nullptr;
        if (api.cuModuleLoad(&mod, path.c_str()) != 0) {
            std::fprintf(stderr, "aoti: cuModuleLoad failed for %s\\n", path.c_str());
            return false;
        }
        void* fn = nullptr;
        if (api.cuModuleGetFunction(&fn, mod, tk.symbol) != 0) {
            std::fprintf(stderr, "aoti: cuModuleGetFunction failed for %s\\n", tk.symbol);
            if (api.cuModuleUnload) api.cuModuleUnload(mod);
            return false;
        }
        if (tk.shared > 0 && api.cuFuncSetAttribute) {
            api.cuFuncSetAttribute(fn, kAttrMaxDynamicSharedSizeBytes,
                                   static_cast<int>(tk.shared));
        }
        g_cu_modules[i] = mod;
        tp_set_triton_kernel(
            tk.index, fn, tk.block_x, tk.shared, tk.live_mask,
            tk.extra_null, tk.xblock, tk.yblock, tk.zblock);
    }
    g_triton_ready = true;
    return true;
}

bool prepare_locked() {
    if (g_ready && g_triton_ready) {
        return true;
    }
    if (aoti::kUsesCuda) {
        if (!ensure_cuda_context_locked()) {
            return false;
        }
    }
    if (!g_ready) {
        if (aoti::kNumSizevars == 0) {
            int index = 0;
            for (int i = 0; i < aoti::kNumSlots; ++i) {
                if (kSlots[i].role != aoti::kIntermediate || kSlots[i].base_slot >= 0) {
                    continue;
                }
                if (!ensure_scratch_buffer_locked(index, kSlots[i], kSlots[i].sizes)) {
                    return false;
                }
                ++index;
            }
        }
        g_ready = true;
    }
    if (!prepare_triton_kernels_locked()) {
        return false;
    }
    return true;
}

}  // namespace

extern "C" int aoti_set_device(int device_index) {
    std::lock_guard<std::mutex> lock(g_mutex);
    int target = device_index >= 0 ? device_index : 0;
    if (target != g_device_index) {
        if (aoti::kUsesCuda) {
            unload_triton_modules_locked();
            free_scratch_buffers_locked();
        }
        g_device_index = target;
    }
    return 0;
}

extern "C" int aoti_set_kernels_dir(const char* dir) {
    std::lock_guard<std::mutex> lock(g_mutex);
    std::string next = dir != nullptr ? dir : "";
    if (next != g_kernels_dir) {
        unload_triton_modules_locked();
        g_kernels_dir = next;
    }
    return 0;
}

extern "C" int aoti_set_constants(const void* const* constants) {
    std::lock_guard<std::mutex> lock(g_mutex);
    for (int i = 0; i < aoti::kNumConstants; ++i) {
        g_constants[i] = const_cast<void*>(constants[i]);
    }
    return 0;
}

extern "C" int aoti_eval_slot_layout(int slot_idx,
                                     const long* sizevars,
                                     int64_t* out_sizes,
                                     int64_t* out_strides) {
    return aoti::eval_slot_layout(slot_idx, sizevars, out_sizes, out_strides);
}

extern "C" int aoti_query_output_shape(int out_idx,
                                       const long* sizevars,
                                       int64_t* out_sizes,
                                       int64_t* out_strides,
                                       int64_t* out_nbytes) {
    if (out_idx < 0 || out_idx >= aoti::kNumOutputs) {
        return 1;
    }
    const int slot_idx = aoti::kOutputSlotIndices[out_idx];
    int64_t sizes_buf[aoti::kMaxSlotRank] = {0};
    int64_t strides_buf[aoti::kMaxSlotRank] = {0};
    const int rc = aoti::eval_slot_layout(slot_idx, sizevars, sizes_buf, strides_buf);
    if (rc != 0) {
        return rc;
    }
    const aoti::Slot& slot = kSlots[slot_idx];
    int64_t numel = 1;
    for (int d = 0; d < slot.dim; ++d) {
        if (sizes_buf[d] < 0) {
            return 3;
        }
        numel *= sizes_buf[d];
        if (out_sizes != nullptr) out_sizes[d] = sizes_buf[d];
        if (out_strides != nullptr) out_strides[d] = strides_buf[d];
    }
    if (out_nbytes != nullptr) {
        *out_nbytes = numel * static_cast<int64_t>(slot.itemsize);
    }
    return 0;
}

extern "C" int aoti_entry_on_stream(const void* const* inputs,
                                    void* const* outputs,
                                    const long* sizevars,
                                    void* stream) {
    if (aoti::kNumSizevars > 0 && sizevars == nullptr) {
        std::fprintf(stderr, "aoti: the package was built with %d sizevars "
                             "and none were supplied\\n",
                     aoti::kNumSizevars);
        return 2;
    }

    TpTensorBuffer table[aoti::kNumSlots > 0 ? aoti::kNumSlots : 1];
    int64_t dyn_sizes[aoti::kNumSlots > 0 ? aoti::kNumSlots : 1][aoti::kMaxSlotRank];
    int64_t dyn_strides[aoti::kNumSlots > 0 ? aoti::kNumSlots : 1][aoti::kMaxSlotRank];
    long kernel_sizevars[aoti::kNumKernelSizevars > 0 ? aoti::kNumKernelSizevars : 1] = {0};
    if (aoti::kNumKernelSizevars > 0) {
        aoti::eval_kernel_sizevars(sizevars, kernel_sizevars);
    }

    for (int i = 0; i < aoti::kNumSlots; ++i) {
        if (aoti::kNumSizevars > 0) {
            if (aoti::eval_slot_layout(i, sizevars, dyn_sizes[i], dyn_strides[i]) != 0) {
                return 2;
            }
            table[i].sizes = dyn_sizes[i];
            table[i].strides = dyn_strides[i];
        } else {
            table[i].sizes = kSlots[i].sizes;
            table[i].strides = kSlots[i].strides;
        }
        table[i].dim = kSlots[i].dim;
        table[i].dtype = kSlots[i].dtype;
        table[i].device_type = kSlots[i].device;
        table[i].device_index = -1;
        table[i].data = nullptr;
    }

    void* local_constants[aoti::kNumConstants > 0 ? aoti::kNumConstants : 1] = {nullptr};
    std::unique_lock<std::mutex> lock(g_mutex);
    const int dev_idx = g_device_index;
    ScopedDeviceGuard dev_guard(dev_idx);
    if (!prepare_locked()) {
        return 1;
    }
    for (int i = 0; i < aoti::kNumConstants; ++i) {
        local_constants[i] = g_constants[i];
    }

    int input_index = 0;
    int output_index = 0;
    int constant_index = 0;
    int scratch_index = 0;
    for (int i = 0; i < aoti::kNumSlots; ++i) {
        table[i].device_index = (kSlots[i].device == 1) ? dev_idx : -1;
        if (kSlots[i].base_slot >= 0) {
            continue;
        }
        void* data = nullptr;
        switch (kSlots[i].role) {
            case aoti::kInput:
                data = const_cast<void*>(inputs[input_index++]);
                break;
            case aoti::kOutput:
                data = outputs[output_index++];
                break;
            case aoti::kConstant:
                data = local_constants[constant_index++];
                break;
            default:
                if (aoti::kNumSizevars > 0) {
                    if (!ensure_scratch_buffer_locked(scratch_index, kSlots[i], table[i].sizes)) {
                        return 1;
                    }
                }
                data = g_scratch[scratch_index++];
                break;
        }
        if (data == nullptr) {
            std::fprintf(stderr, "aoti: slot %s was not given a buffer\\n",
                         kSlots[i].name);
            return 3;
        }
        table[i].data = data;
    }
    for (int i = 0; i < aoti::kNumSlots; ++i) {
        if (kSlots[i].base_slot < 0) {
            continue;
        }
        void* base_data = table[kSlots[i].base_slot].data;
        if (base_data == nullptr) {
            std::fprintf(stderr, "aoti: view slot %s base slot %d has no buffer\\n",
                         kSlots[i].name, kSlots[i].base_slot);
            return 3;
        }
        table[i].data = static_cast<char*>(base_data) + kSlots[i].view_byte_offset;
    }

    if (aoti::kNumIntermediates == 0) {
        lock.unlock();
    }
    long* sv_arg = (aoti::kNumKernelSizevars > 0)
        ? kernel_sizevars
        : const_cast<long*>(sizevars);
    call_stream(table, sv_arg, stream);
    return 0;
}

extern "C" int aoti_entry(const void* const* inputs, void* const* outputs,
                          const long* sizevars) {
    return aoti_entry_on_stream(inputs, outputs, sizevars, nullptr);
}
"""


def _emit_entry_source() -> str:
    return _ENTRY_TEMPLATE


# ---------------------------------------------------------------------------
# building
# ---------------------------------------------------------------------------


def _extract_const_symbol_subs(
    module: CppWrapperModule, constants: Sequence[Any]
) -> dict[str, int]:
    """Bind symbolic extents that belong to baked constants to concrete ints."""

    subs: dict[str, int] = {}
    for name, value in zip(module.graph_input_names[: len(constants)], constants):
        meta = module.buffer_meta.get(name)
        if meta is None or meta[0] is None:
            continue
        raw_shape = meta[0]
        if isinstance(raw_shape, int):
            raw_shape = (raw_shape,)
        for dim_expr, concrete_dim in zip(raw_shape, value.shape):
            s = sympy.sympify(dim_expr)
            if isinstance(s, sympy.Symbol) and str(s) not in subs:
                subs[str(s)] = int(concrete_dim)
    return subs


def _apply_const_subs(expr: Any, subs_by_name: dict[str, int]) -> sympy.Expr:
    s = sympy.sympify(expr)
    if not subs_by_name or not s.free_symbols:
        return s
    repl = {
        fs: sympy.Integer(subs_by_name[str(fs)])
        for fs in s.free_symbols
        if str(fs) in subs_by_name
    }
    return s.subs(repl) if repl else s


def _is_contiguous_layout(
    shape: Sequence[int], stride: Sequence[int]
) -> bool:
    """Whether ``stride`` is row-major contiguous for ``shape``."""

    if len(shape) != len(stride):
        return False
    expected = 1
    for dim, step in zip(reversed(shape), reversed(stride)):
        if int(dim) != 1 and int(step) != expected:
            return False
        expected *= int(dim)
    return True


def _resolve_constant_view(
    module: CppWrapperModule,
    name: str,
    constant_names: set[str],
    constants_by_name: dict[str, Any],
    subs: dict[str, int],
) -> Optional[
    tuple[str, tuple[int, ...], tuple[int, ...], int, int, Any, Any, tuple[int, ...]]
]:
    """Resolve a view slot that sits on a baked constant buffer.

    Returns ``(root_base, shape, stride, byte_offset, nbytes, dtype, device,
    base_shape)`` when ``name`` is a static view of a constant (and not a graph
    output), or ``None`` otherwise.
    """

    if name in module.output_names:
        return None
    view_meta = module.view_meta
    if name not in view_meta:
        return None

    first = view_meta[name]
    _, raw_size, raw_stride, _, final_dtype = first
    if isinstance(raw_size, int):
        raw_size = (raw_size,)
    if isinstance(raw_stride, int):
        raw_stride = (raw_stride,)

    size_ints: list[int] = []
    for dim_expr in raw_size:
        resolved = _apply_const_subs(dim_expr, subs)
        if not resolved.is_Integer or int(resolved) < 0:
            return None
        size_ints.append(int(resolved))

    stride_ints: list[int] = []
    for stride_expr in raw_stride:
        resolved = _apply_const_subs(stride_expr, subs)
        if not resolved.is_Integer or int(resolved) < 0:
            return None
        stride_ints.append(int(resolved))

    total_byte_offset = 0
    cur = name
    seen: set[str] = set()
    while cur in view_meta:
        if cur in seen:
            return None
        seen.add(cur)
        base, _, _, off_expr, step_dtype = view_meta[cur]
        resolved_off = _apply_const_subs(off_expr, subs)
        if not resolved_off.is_Integer or int(resolved_off) < 0:
            return None
        total_byte_offset += int(resolved_off) * int(tp.dtype(int(step_dtype)).itemsize)
        cur = base

    root_base = cur
    if root_base not in constant_names:
        return None
    base_value = constants_by_name.get(root_base)
    if base_value is None:
        return None

    base_meta = module.buffer_meta.get(root_base)
    device = base_meta[3] if base_meta is not None else base_value.device
    base_shape = tuple(int(d) for d in base_value.shape)
    base_total_bytes = int(base_value.numel()) * int(base_value.dtype.itemsize)
    final_itemsize = int(tp.dtype(int(final_dtype)).itemsize)

    if any(s == 0 for s in size_ints):
        view_nbytes = 0
    else:
        max_elem = 0
        for s, st in zip(size_ints, stride_ints):
            max_elem += (s - 1) * st
        view_nbytes = (max_elem + 1) * final_itemsize

    if total_byte_offset < 0 or total_byte_offset + view_nbytes > base_total_bytes:
        return None

    return (
        root_base,
        tuple(size_ints),
        tuple(stride_ints),
        total_byte_offset,
        view_nbytes,
        final_dtype,
        device,
        base_shape,
    )


def _resolve_view_chain(
    view_meta: dict[str, tuple[str, tuple[Any, ...], tuple[Any, ...], Any, Any]],
    name: str,
    subs: dict[str, int],
) -> Optional[tuple[str, tuple[Any, ...], tuple[Any, ...], int, Any]]:
    """Walk ``view_meta`` from ``name`` to its root base buffer.

    Returns ``(root_base, raw_size, raw_stride, total_byte_offset, final_dtype)``
    when the offset resolves to a static non-negative integer, or ``None``.
    """

    if name not in view_meta:
        return None
    _, raw_size, raw_stride, _, final_dtype = view_meta[name]
    if isinstance(raw_size, int):
        raw_size = (raw_size,)
    if isinstance(raw_stride, int):
        raw_stride = (raw_stride,)

    total_byte_offset = 0
    cur = name
    seen: set[str] = set()
    while cur in view_meta:
        if cur in seen:
            return None
        seen.add(cur)
        base, _, _, off_expr, step_dtype = view_meta[cur]
        resolved_off = _apply_const_subs(off_expr, subs)
        if not resolved_off.is_Integer or int(resolved_off) < 0:
            return None
        total_byte_offset += int(resolved_off) * int(tp.dtype(int(step_dtype)).itemsize)
        cur = base
    return cur, tuple(raw_size), tuple(raw_stride), total_byte_offset, final_dtype


def _slot_table(
    module: CppWrapperModule,
    constants: Sequence[Any],
    const_subs: Optional[dict[str, int]] = None,
) -> tuple[tuple[PackageSlot, ...], tuple[str, ...], tuple[str, ...]]:
    """Describe every buffer the generated wrapper addresses.

    Returns ``(slots, sizevar_names, kernel_sizevar_exprs)``. Constant-bound
    symbols are substituted with their concrete integers so baked weights
    always carry static extents and only truly dynamic symbols appear in
    ``sizevar_names``.
    """

    subs = const_subs if const_subs is not None else _extract_const_symbol_subs(module, constants)
    input_names = list(module.graph_input_names)
    constant_names = set(input_names[: len(constants)])
    user_input_names = set(input_names[len(constants) :])
    constants_by_name = dict(zip(input_names[: len(constants)], constants))
    names_by_index = {index: name for name, index in module.tensor_index.items()}
    view_meta = module.view_meta

    ordered_syms: list[str] = []
    seen_syms: set[str] = set()

    def _collect_syms(expr: Any) -> None:
        s = sympy.sympify(expr)
        for fs in sorted(s.free_symbols, key=str):
            fname = str(fs)
            if fname not in seen_syms:
                seen_syms.add(fname)
                ordered_syms.append(fname)

    def _resolve_shape_stride(
        raw_shape: Any, raw_stride: Any
    ) -> tuple[tuple[int, ...], tuple[int, ...], tuple[str, ...], tuple[str, ...]]:
        if isinstance(raw_shape, int):
            raw_shape = (raw_shape,)
        if isinstance(raw_stride, int):
            raw_stride = (raw_stride,)
        static_shape: list[int] = []
        sym_shape_list: list[str] = []
        has_dynamic = False
        for dim_expr in raw_shape:
            resolved = _apply_const_subs(dim_expr, subs)
            if resolved.is_Integer:
                val = int(resolved)
                static_shape.append(val)
                sym_shape_list.append(str(val))
            else:
                has_dynamic = True
                _collect_syms(resolved)
                static_shape.append(-1)
                sym_shape_list.append(str(resolved))

        static_stride: list[int] = []
        sym_stride_list: list[str] = []
        for stride_expr in raw_stride:
            resolved = _apply_const_subs(stride_expr, subs)
            if resolved.is_Integer:
                val = int(resolved)
                static_stride.append(val)
                sym_stride_list.append(str(val))
            else:
                has_dynamic = True
                _collect_syms(resolved)
                static_stride.append(-1)
                sym_stride_list.append(str(resolved))
        return (
            tuple(static_shape),
            tuple(static_stride),
            tuple(sym_shape_list) if has_dynamic else (),
            tuple(sym_stride_list) if has_dynamic else (),
        )

    # First collect expressions expected by the generated wrapper's `call_stream`.
    kernel_sv_exprs: list[str] = []
    for sym_key, _sv_idx in sorted(
        module.wrapper_code.sizevar_index.items(), key=lambda item: item[1]
    ):
        resolved = _apply_const_subs(sym_key, subs)
        _collect_syms(resolved)
        kernel_sv_exprs.append(str(resolved))

    # Track zero-offset contiguous output reshape views so the underlying
    # intermediate writes directly into the caller-owned output buffer.
    output_reshape_owner: dict[str, int] = {}
    output_view_slots: dict[str, tuple[str, tuple[Any, ...], tuple[Any, ...], Any, Any]] = {}
    for out_name in module.output_names:
        if out_name not in view_meta or out_name not in module.tensor_index:
            continue
        chain = _resolve_view_chain(view_meta, out_name, subs)
        if chain is None:
            continue
        root_base, raw_size, raw_stride, byte_offset, final_dtype = chain
        if (
            byte_offset != 0
            or root_base in input_names
            or root_base in module.output_names
            or root_base not in module.tensor_index
            or root_base in output_reshape_owner
        ):
            continue
        base_meta = module.buffer_meta.get(root_base)
        if base_meta is None:
            continue
        base_raw_shape, base_raw_stride, base_dtype, base_device = base_meta
        if int(base_dtype) != int(final_dtype):
            continue
        v_shape, v_stride, _, _ = _resolve_shape_stride(raw_size, raw_stride)
        b_shape, b_stride, _, _ = _resolve_shape_stride(base_raw_shape, base_raw_stride)
        if (
            any(d < 0 for d in v_shape)
            or any(d < 0 for d in b_shape)
            or not _is_contiguous_layout(v_shape, v_stride)
            or not _is_contiguous_layout(b_shape, b_stride)
        ):
            continue
        v_numel = 1
        for d in v_shape:
            v_numel *= d
        b_numel = 1
        for d in b_shape:
            b_numel *= d
        if v_numel != b_numel:
            continue
        output_reshape_owner[root_base] = module.tensor_index[out_name]
        output_view_slots[out_name] = (root_base, raw_size, raw_stride, final_dtype, base_device)

    # Extra user-input slots appended after `module.num_tensors` when a user
    # input is only referenced through an internal view.
    extra_input_slots: dict[str, int] = {}
    next_extra_index = module.num_tensors

    def _ensure_user_input_slot(base_name: str) -> Optional[int]:
        nonlocal next_extra_index
        if base_name in module.tensor_index:
            return module.tensor_index[base_name]
        if base_name in extra_input_slots:
            return extra_input_slots[base_name]
        if base_name in user_input_names and base_name in module.buffer_meta:
            idx = next_extra_index
            next_extra_index += 1
            extra_input_slots[base_name] = idx
            return idx
        return None

    slots: list[PackageSlot] = []
    for index in range(module.num_tensors):
        name = names_by_index.get(index)
        if name is None:
            raise PackageError(
                f"buffer {index} has no name; the generated wrapper would "
                "read a slot nothing describes"
            )
        meta = module.buffer_meta.get(name)
        if meta is None:
            if name in module.view_names:
                resolved_view = _resolve_constant_view(
                    module, name, constant_names, constants_by_name, subs
                )
                if resolved_view is not None:
                    (
                        _root_base,
                        view_shape,
                        view_stride,
                        byte_offset,
                        view_nbytes,
                        view_dtype,
                        view_device,
                        base_shape,
                    ) = resolved_view
                    slots.append(
                        PackageSlot(
                            index=index,
                            name=str(name),
                            role=ROLE_CONSTANT,
                            shape=view_shape,
                            stride=view_stride,
                            dtype=str(view_dtype),
                            dtype_code=int(view_dtype),
                            itemsize=int(tp.dtype(int(view_dtype)).itemsize),
                            device=_normalize_device_type(view_device),
                            nbytes=view_nbytes,
                            base_shape=base_shape,
                            storage_offset=byte_offset,
                        )
                    )
                    continue
                if name in output_view_slots:
                    _root_base, raw_size, raw_stride, view_dtype, view_device = output_view_slots[name]
                    v_shape, v_stride, v_sym_shape, v_sym_stride = _resolve_shape_stride(
                        raw_size, raw_stride
                    )
                    slots.append(
                        PackageSlot(
                            index=index,
                            name=str(name),
                            role=ROLE_OUTPUT,
                            shape=v_shape,
                            stride=v_stride,
                            dtype=str(view_dtype),
                            dtype_code=int(view_dtype),
                            itemsize=int(tp.dtype(int(view_dtype)).itemsize),
                            device=_normalize_device_type(view_device),
                            sym_shape=v_sym_shape,
                            sym_stride=v_sym_stride,
                        )
                    )
                    continue
                if name not in module.output_names:
                    chain = _resolve_view_chain(view_meta, name, subs)
                    if chain is not None:
                        root_base, raw_size, raw_stride, byte_offset, view_dtype = chain
                        base_slot_idx = output_reshape_owner.get(root_base)
                        if base_slot_idx is None:
                            base_slot_idx = module.tensor_index.get(root_base)
                        if base_slot_idx is None:
                            base_slot_idx = _ensure_user_input_slot(root_base)
                        base_meta = module.buffer_meta.get(root_base)
                        if base_slot_idx is not None and base_meta is not None:
                            v_shape, v_stride, v_sym_shape, v_sym_stride = _resolve_shape_stride(
                                raw_size, raw_stride
                            )
                            slots.append(
                                PackageSlot(
                                    index=index,
                                    name=str(name),
                                    role=ROLE_INTERMEDIATE,
                                    shape=v_shape,
                                    stride=v_stride,
                                    dtype=str(view_dtype),
                                    dtype_code=int(view_dtype),
                                    itemsize=int(tp.dtype(int(view_dtype)).itemsize),
                                    device=_normalize_device_type(base_meta[3]),
                                    sym_shape=v_sym_shape,
                                    sym_stride=v_sym_stride,
                                    base_slot=base_slot_idx,
                                    view_byte_offset=byte_offset,
                                )
                            )
                            continue
                raise PackageError(
                    f"buffer {name!r} is a view of another buffer; a "
                    "package lays out storage of its own and cannot "
                    "describe one"
                )
            raise PackageError(
                f"buffer {name!r} has no recorded shape; the package could "
                "not describe it"
            )
        raw_shape, raw_stride, dtype, device = meta
        static_shape, static_stride, sym_shape, sym_stride = _resolve_shape_stride(
            raw_shape, raw_stride
        )

        base_slot = -1
        if name in constant_names:
            role = ROLE_CONSTANT
        elif name in input_names:
            role = ROLE_INPUT
        elif name in module.output_names:
            role = ROLE_OUTPUT
        elif name in output_reshape_owner:
            role = ROLE_INTERMEDIATE
            base_slot = output_reshape_owner[name]
        else:
            role = ROLE_INTERMEDIATE
        slots.append(
            PackageSlot(
                index=index,
                name=str(name),
                role=role,
                shape=static_shape,
                stride=static_stride,
                dtype=str(dtype),
                dtype_code=int(dtype),
                itemsize=int(tp.dtype(int(dtype)).itemsize),
                device=_normalize_device_type(device),
                sym_shape=sym_shape,
                sym_stride=sym_stride,
                base_slot=base_slot,
            )
        )

    for base_name, extra_idx in sorted(extra_input_slots.items(), key=lambda kv: kv[1]):
        raw_shape, raw_stride, dtype, device = module.buffer_meta[base_name]
        static_shape, static_stride, sym_shape, sym_stride = _resolve_shape_stride(
            raw_shape, raw_stride
        )
        slots.append(
            PackageSlot(
                index=extra_idx,
                name=str(base_name),
                role=ROLE_INPUT,
                shape=static_shape,
                stride=static_stride,
                dtype=str(dtype),
                dtype_code=int(dtype),
                itemsize=int(tp.dtype(int(dtype)).itemsize),
                device=_normalize_device_type(device),
                sym_shape=sym_shape,
                sym_stride=sym_stride,
            )
        )
    return tuple(slots), tuple(ordered_syms), tuple(kernel_sv_exprs)


def _slots_and_weights(
    module: CppWrapperModule, constants: Sequence[Any]
) -> tuple[tuple[PackageSlot, ...], bytes, tuple[str, ...], tuple[str, ...]]:
    """The slot table, constant bytes, dynamic sizevars, and kernel sizevar exprs.

    Constants arrive contiguous (the builder makes them so) and device
    constants are copied to host bytes before baking into ``weights.bin``.
    Constant views (such as transposed linear weights) reference the raw
    byte span of their base constant buffer so the runtime binds the exact
    strided view without copying or altering layout.
    """

    subs = _extract_const_symbol_subs(module, constants)
    slots, sizevar_names, kernel_sizevar_exprs = _slot_table(
        module, constants, const_subs=subs
    )
    input_names = list(module.graph_input_names)
    constant_names_set = set(input_names[: len(constants)])
    values = dict(zip(input_names[: len(constants)], constants))
    input_order = {name: pos for pos, name in enumerate(input_names[: len(constants)])}

    # Resolve each constant slot to (root_base_name, byte_offset, nbytes).
    slot_sources: dict[str, tuple[str, int, int]] = {}
    for slot in slots:
        if slot.role != ROLE_CONSTANT:
            continue
        if slot.name in values:
            val = values[slot.name]
            nbytes = int(val.numel()) * int(val.dtype.itemsize)
            slot_sources[slot.name] = (slot.name, 0, nbytes)
            continue
        resolved_view = _resolve_constant_view(
            module, slot.name, constant_names_set, values, subs
        )
        if resolved_view is None:
            raise PackageError(
                f"constant {slot.name!r} has no value; the region read more "
                "buffers than it was given"
            )
        root_base, _, _, byte_offset, view_nbytes, _, _, _ = resolved_view
        slot_sources[slot.name] = (root_base, byte_offset, view_nbytes)

    host_cache: dict[str, Any] = {}

    def _host_contiguous(base_name: str) -> Any:
        cached = host_cache.get(base_name)
        if cached is not None:
            return cached
        value = values.get(base_name)
        if value is None:
            raise PackageError(
                f"constant {base_name!r} has no value; the region read more "
                "buffers than it was given"
            )
        if not value.is_contiguous():
            raise PackageError(
                f"constant {base_name!r} is a view; a package can only bake a "
                "buffer of its own"
            )
        host_value = value.detach()
        if host_value.device.type != "cpu":
            host_value = host_value.cpu()
        if not host_value.is_contiguous():
            host_value = host_value.contiguous()
        host_cache[base_name] = host_value
        return host_value

    # Pack constants in deterministic graph_input_names order and deduplicate
    # identical (root_base, byte_offset, nbytes) spans across slots.
    ordered_constant_slots = sorted(
        (slot for slot in slots if slot.role == ROLE_CONSTANT),
        key=lambda s: (
            input_order.get(slot_sources[s.name][0], len(input_order)),
            slot_sources[s.name][1],
            slot_sources[s.name][2],
            s.index,
        ),
    )

    blob = bytearray()
    span_offsets: dict[tuple[str, int, int], tuple[int, int]] = {}
    offsets: dict[str, tuple[int, int]] = {}
    for slot in ordered_constant_slots:
        key = slot_sources[slot.name]
        existing = span_offsets.get(key)
        if existing is not None:
            offsets[slot.name] = existing
            continue
        root_base, byte_offset, nbytes = key
        host_value = _host_contiguous(root_base)
        entry = (len(blob), nbytes)
        span_offsets[key] = entry
        offsets[slot.name] = entry
        if nbytes > 0:
            blob.extend(ctypes.string_at(host_value.data_ptr() + byte_offset, nbytes))

    described: list[PackageSlot] = []
    for slot in slots:
        if slot.role != ROLE_CONSTANT:
            described.append(slot)
            continue
        offset, nbytes = offsets[slot.name]
        described.append(
            PackageSlot(
                index=slot.index,
                name=slot.name,
                role=slot.role,
                shape=slot.shape,
                stride=slot.stride,
                dtype=slot.dtype,
                dtype_code=slot.dtype_code,
                itemsize=slot.itemsize,
                device=slot.device,
                offset=offset,
                nbytes=nbytes,
                sym_shape=slot.sym_shape,
                sym_stride=slot.sym_stride,
                base_shape=slot.base_shape,
                storage_offset=slot.storage_offset,
            )
        )
    return tuple(described), bytes(blob), sizevar_names, kernel_sizevar_exprs


def _package_paths(path: str) -> dict[str, str]:
    return {
        "model": os.path.join(path, MODEL_LIBRARY),
        "weights": os.path.join(path, WEIGHTS_FILE),
        "metadata": os.path.join(path, METADATA_FILE),
        "header": os.path.join(path, METADATA_HEADER),
        "entry": os.path.join(path, ENTRY_SOURCE),
        "kernels": os.path.join(path, KERNELS_DIR),
    }


def _cpp_build_options() -> CppOptions:
    """The compiler invocation a package's shared object is built with.

    A package binds its own symbols: two packages loaded into one process must
    not resolve each other's entry points or tables through the global scope.
    """

    options = cpp_wrapper_build_options()
    options.ldflags.append("-Wl,-Bsymbolic")
    return options


_MISSING_META = object()


def _is_tensor_dim_spec(value: Any) -> bool:
    """Whether ``value`` describes per-axis dynamic dimensions for one tensor."""

    from tensorplay.export.dynamic_shapes import Dim, _DimHint, _StaticDim

    if value is None:
        return True
    if isinstance(value, dict):
        return all(isinstance(k, int) and not isinstance(k, bool) for k in value)
    if isinstance(value, (list, tuple)):
        return all(
            item is None
            or (isinstance(item, int) and not isinstance(item, bool))
            or isinstance(item, (Dim, _DimHint, _StaticDim))
            for item in value
        )
    return False


def _flatten_dynamic_shape_specs(spec: Any, out: list[Any]) -> None:
    """Flatten a nested container of per-argument dynamic shape specs to leaves."""

    if _is_tensor_dim_spec(spec):
        out.append(spec)
        return
    if isinstance(spec, dict):
        for item in spec.values():
            _flatten_dynamic_shape_specs(item, out)
    elif isinstance(spec, (list, tuple)):
        for item in spec:
            _flatten_dynamic_shape_specs(item, out)
    else:
        out.append(None)


def _collect_explicit_dynamic_extents(
    program: Any, user_inputs: Sequence[Any]
) -> tuple[dict[str, list[Optional[str]]], dict[str, int], bool]:
    """Translate ``ExportedProgram.dynamic_shapes`` into per-placeholder extents.

    Returns ``(extents_by_placeholder, hints, has_explicit_dynamic)`` where
    ``extents_by_placeholder`` maps user placeholder names to per-axis symbol
    expressions (``None`` for static axes) and ``hints`` holds concrete example
    extents for optimization heuristics.
    """

    from tensorplay.export.dynamic_shapes import (
        Dim,
        _DerivedDim,
        _DimHint,
        _DimHintType,
        _StaticDim,
    )
    from tensorplay.export.graph_signature import InputKind

    ds = getattr(program, "dynamic_shapes", None)
    if not ds:
        return {}, {}, False

    user_placeholder_names = [
        spec.arg.name
        for spec in program.graph_signature.input_specs
        if spec.kind is InputKind.USER_INPUT
    ]
    if len(user_placeholder_names) != len(user_inputs):
        return {}, {}, False

    gm_meta = getattr(program.graph_module, "meta", {}) or {}
    user_sig = gm_meta.get("user_signature")
    orig_param_names = (
        list(user_sig.parameters) if user_sig is not None else list(user_placeholder_names)
    )

    per_tensor_specs: list[Any] = []
    if isinstance(ds, dict):
        if len(orig_param_names) == len(user_placeholder_names):
            for orig_name, ph_name in zip(orig_param_names, user_placeholder_names):
                arg_spec = ds.get(orig_name, ds.get(ph_name))
                _flatten_dynamic_shape_specs(arg_spec, per_tensor_specs)
        else:
            for orig_name in orig_param_names:
                _flatten_dynamic_shape_specs(ds.get(orig_name), per_tensor_specs)
    elif isinstance(ds, (list, tuple)):
        for item in ds:
            _flatten_dynamic_shape_specs(item, per_tensor_specs)
    else:
        return {}, {}, False

    if len(per_tensor_specs) != len(user_placeholder_names):
        return {}, {}, False

    extents_by_placeholder: dict[str, list[Optional[str]]] = {}
    hints: dict[str, int] = {}
    bound_roots: set[str] = set()
    auto_idx = 0
    has_explicit_dynamic = False

    for ph_name, ex_tensor, dim_spec in zip(
        user_placeholder_names, user_inputs, per_tensor_specs
    ):
        if not dim_spec:
            continue
        rank = len(ex_tensor.shape)
        extents: list[Optional[str]] = [None] * rank
        entries = (
            list(dim_spec.items())
            if isinstance(dim_spec, dict)
            else list(enumerate(dim_spec))
        )
        for raw_dim_idx, spec in entries:
            if spec is None or isinstance(spec, _StaticDim):
                continue
            if isinstance(spec, int) and not isinstance(spec, bool):
                continue
            dim_idx = int(raw_dim_idx)
            if dim_idx < 0:
                dim_idx += rank
            if dim_idx < 0 or dim_idx >= rank:
                continue
            concrete = int(ex_tensor.shape[dim_idx])
            if isinstance(spec, _DimHint):
                if spec.type is _DimHintType.STATIC:
                    continue
                sym_name = f"_tp_dyn_{auto_idx}"
                auto_idx += 1
                extents[dim_idx] = sym_name
                bound_roots.add(sym_name)
                hints[sym_name] = max(concrete, 1)
                has_explicit_dynamic = True
            elif isinstance(spec, _DerivedDim):
                root_name = spec.root.name
                if root_name in bound_roots:
                    base = root_name if spec.scale == 1 else f"{spec.scale}*{root_name}"
                    if spec.offset > 0:
                        expr_text = f"{base} + {spec.offset}"
                    elif spec.offset < 0:
                        expr_text = f"{base} - {abs(spec.offset)}"
                    else:
                        expr_text = base
                    extents[dim_idx] = expr_text
                    if root_name not in hints:
                        root_val = (concrete - spec.offset) // spec.scale
                        hints[root_name] = max(root_val, 1)
                else:
                    # Fallback when a derived dim appears before its root is bound.
                    sym_name = f"_tp_dyn_{auto_idx}"
                    auto_idx += 1
                    extents[dim_idx] = sym_name
                    bound_roots.add(sym_name)
                    hints[sym_name] = max(concrete, 1)
                has_explicit_dynamic = True
            elif isinstance(spec, Dim):
                extents[dim_idx] = spec.name
                bound_roots.add(spec.name)
                hints.setdefault(spec.name, max(concrete, 1))
                has_explicit_dynamic = True
        if any(e is not None for e in extents):
            extents_by_placeholder[ph_name] = extents

    return extents_by_placeholder, hints, has_explicit_dynamic


def _extract_exported_program_inputs(
    program: Any, example_inputs: Optional[Sequence[Any]]
) -> tuple[Any, list[Any], list[str], list[Any]]:
    """Extract (graph_module, constants, constant_fqns, user_inputs) from an ExportedProgram."""

    from tensorplay.export.graph_signature import InputKind
    from tensorplay.graph import GraphModule

    constants: list[Any] = []
    constant_fqns: list[str] = []
    user_placeholder_names: list[str] = []
    state_dict = program.state_dict
    const_dict = program.constants

    for spec in program.graph_signature.input_specs:
        if spec.kind is InputKind.PARAMETER:
            tensor = state_dict[spec.target]
            constants.append(tensor if tensor.is_contiguous() else tensor.contiguous())
            constant_fqns.append(str(spec.target))
        elif spec.kind is InputKind.BUFFER:
            if spec.target in state_dict:
                tensor = state_dict[spec.target]
            elif spec.target in const_dict:
                tensor = const_dict[spec.target]
            else:
                tensor = program._resolve_state_value(spec.target)
            constants.append(tensor if tensor.is_contiguous() else tensor.contiguous())
            constant_fqns.append(str(spec.target))
        elif spec.kind is InputKind.CONSTANT_TENSOR:
            tensor = const_dict[spec.target]
            constants.append(tensor if tensor.is_contiguous() else tensor.contiguous())
            constant_fqns.append(str(spec.target))
        elif spec.kind is InputKind.USER_INPUT:
            user_placeholder_names.append(spec.arg.name)

    graph_module = program.graph_module
    placeholders_by_name = {ph.name: ph for ph in graph_module.graph.placeholders}
    raw_examples = getattr(program, "example_inputs", None)

    def _is_dead_none_placeholder(name: str, supplied: Any = None, has_supplied: bool = False) -> bool:
        ph = placeholders_by_name.get(name)
        if ph is None or ph.users:
            return False
        if has_supplied:
            return supplied is None
        if isinstance(raw_examples, dict) and name in raw_examples:
            return raw_examples[name] is None
        return bool(ph.args) and ph.args[0] is None

    dead_none_names: set[str] = set()
    if example_inputs is None:
        inputs: list[Any] = []
        if isinstance(raw_examples, dict):
            for name in user_placeholder_names:
                if name in raw_examples:
                    val = raw_examples[name]
                    if val is None and _is_dead_none_placeholder(name, val, True):
                        dead_none_names.add(name)
                    else:
                        inputs.append(val)
                elif _is_dead_none_placeholder(name):
                    dead_none_names.add(name)
        elif isinstance(raw_examples, (tuple, list)):
            for idx, name in enumerate(user_placeholder_names):
                if idx < len(raw_examples):
                    val = raw_examples[idx]
                    if val is None and _is_dead_none_placeholder(name, val, True):
                        dead_none_names.add(name)
                    else:
                        inputs.append(val)
                elif _is_dead_none_placeholder(name):
                    dead_none_names.add(name)
    else:
        provided = list(example_inputs)
        inputs = []
        if len(provided) == len(user_placeholder_names):
            for name, val in zip(user_placeholder_names, provided):
                if val is None and _is_dead_none_placeholder(name, val, True):
                    dead_none_names.add(name)
                else:
                    inputs.append(val)
        elif len(provided) < len(user_placeholder_names):
            # Allow omitting trailing unused optional None arguments.
            trailing = user_placeholder_names[len(provided) :]
            if all(_is_dead_none_placeholder(name) for name in trailing):
                dead_none_names.update(trailing)
                for name, val in zip(user_placeholder_names[: len(provided)], provided):
                    if val is None and _is_dead_none_placeholder(name, val, True):
                        dead_none_names.add(name)
                    else:
                        inputs.append(val)
            else:
                inputs = provided
        else:
            inputs = provided

    live_user_names = [n for n in user_placeholder_names if n not in dead_none_names]
    if len(inputs) != len(live_user_names):
        raise PackageError(
            f"ExportedProgram expects {len(live_user_names)} user inputs, "
            f"got {len(inputs)}"
        )

    if dead_none_names:
        cloned_graph = copy.deepcopy(graph_module.graph)
        for ph in list(cloned_graph.placeholders):
            if ph.name in dead_none_names and not ph.users:
                cloned_graph.erase_node(ph)
        cloned_gm = GraphModule(graph_module.root, cloned_graph)
        cloned_gm.meta = dict(getattr(graph_module, "meta", {}) or {})
        graph_module = cloned_gm

    return graph_module, constants, constant_fqns, inputs


def build_package(
    fn: Any,
    example_inputs: Optional[Sequence[Any]],
    path: str,
    *,
    options: Optional[dict[str, bool]] = None,
    overwrite: bool = False,
    dynamic: Optional[bool] = None,
) -> str:
    """Write ``fn`` for ``example_inputs`` as a CPU or CUDA AOT package under ``path``.

    ``fn`` may be a plain callable, a :class:`tensorplay.nn.Module`, or an
    :class:`tensorplay.export.ExportedProgram`.  The region is lowered to the
    C++ wrapper (with embedded Triton ``.cubin`` binaries when running on CUDA
    and runtime-dispatched extern kernels such as GEMM/attention).  Constants
    and module weights are baked into ``weights.bin``; user arguments become
    the package's inputs.

    Returns the package directory.
    """

    from tensorplay.export.exported_program import ExportedProgram

    if not callable(fn) and not isinstance(fn, ExportedProgram):
        raise TypeError(f"build_package() expected a callable, got {type(fn)!r}")
    if os.path.exists(path) and os.listdir(path) and not overwrite:
        raise PackageError(f"{path} already holds a package; pass overwrite=True")

    from tensorplay.graph import Tracer
    from tensorplay.graph.passes import ShapeProp

    from . import backend as stax_backend
    from ... import config as frontend_config
    from ..._core.api import _lift_free_tensors

    constant_fqns: list[str] = []
    if isinstance(fn, ExportedProgram):
        graph_module, constants, constant_fqns, inputs = _extract_exported_program_inputs(
            fn, example_inputs
        )
        for value in inputs:
            if not isinstance(value, tp.Tensor):
                raise PackageError(
                    "a package takes tensor inputs; "
                    f"{type(value).__name__} cannot be described"
                )
    else:
        if example_inputs is None:
            raise PackageError("build_package() requires example_inputs for a callable")
        inputs = list(example_inputs)
        for value in inputs:
            if not isinstance(value, tp.Tensor):
                raise PackageError(
                    "a package takes tensor inputs; "
                    f"{type(value).__name__} cannot be described"
                )
        if isinstance(fn, tp.nn.Module):
            import tensorplay.export as tp_export

            program = tp_export.export(fn, *inputs)
            graph_module, constants, constant_fqns, inputs = (
                _extract_exported_program_inputs(program, inputs)
            )
        else:
            lifted = _lift_free_tensors(fn)
            if lifted is not None:
                program, read_free = lifted
            else:
                program, read_free = fn, lambda: ()
            constants = list(read_free())
            for value in constants:
                if not isinstance(value, tp.Tensor):
                    raise PackageError(
                        "a package can only bake tensor constants; the program reads "
                        f"a {type(value).__name__} from its surroundings"
                    )
            constants = [
                value if value.is_contiguous() else value.contiguous()
                for value in constants
            ]
            sample = [*constants, *inputs]
            graph_module = Tracer().trace(
                program,
                sample_inputs={f"p{i}": value for i, value in enumerate(sample)},
            )

    supported_devices = {"cpu", "cuda"}
    device_types = set()
    for value in [*constants, *inputs]:
        dev_type = value.device.type
        if dev_type not in supported_devices:
            raise PackageError(
                f"a package supports cpu and cuda tensors; got {dev_type}"
            )
        device_types.add(dev_type)
    target_device_type = "cuda" if "cuda" in device_types else "cpu"

    sample = [*constants, *inputs]
    ShapeProp(sample)(graph_module)
    stax_options = {"stax.cuda_codegen": True, "stax.cudagraphs": False}
    stax_options.update(options or {})

    explicit_extents: dict[str, list[Optional[str]]] = {}
    explicit_hints: dict[str, int] = {}
    has_explicit_dynamic = False
    if isinstance(fn, ExportedProgram):
        explicit_extents, explicit_hints, has_explicit_dynamic = (
            _collect_explicit_dynamic_extents(fn, inputs)
        )

    if dynamic is not None:
        use_dynamic = bool(dynamic)
    else:
        use_dynamic = isinstance(fn, ExportedProgram) and (
            has_explicit_dynamic or bool(getattr(fn, "range_constraints", None))
        )

    # Pin baked constant placeholders as static (so weight extents never
    # duck-alias with dynamic user inputs) and forward any explicit
    # ExportedProgram dynamic dimensions directly as placeholder extents.
    placeholders = list(graph_module.graph.placeholders)
    saved_ph_meta: list[tuple[Any, Any, Any]] = []
    gm_meta = getattr(graph_module, "meta", None)
    had_gm_hints = isinstance(gm_meta, dict) and "data_extent_hints" in gm_meta
    saved_gm_hints = gm_meta.get("data_extent_hints") if had_gm_hints else None
    saved_cache_tag = frontend_config.cache_key_tag

    try:
        if use_dynamic:
            spec_sig: list[tuple[str, bool, tuple[Optional[str], ...]]] = []
            num_constants = len(constants)
            for idx, node in enumerate(placeholders):
                node_meta = node.meta
                saved_ph_meta.append(
                    (
                        node,
                        node_meta.get("aot_static_input", _MISSING_META),
                        node_meta.get("data_extents", _MISSING_META),
                    )
                )
                if has_explicit_dynamic:
                    # Every axis starts concrete; only declared dynamic axes
                    # become symbolic so equal static/weight dimensions never
                    # freeze a declared dynamic axis.
                    node_meta["aot_static_input"] = True
                    ext = explicit_extents.get(node.name)
                    if ext is not None:
                        node_meta["data_extents"] = ext
                    else:
                        node_meta.pop("data_extents", None)
                    spec_sig.append((node.name, True, tuple(ext or ())))
                elif idx < num_constants:
                    # Blanket dynamic=True: keep baked constants static so
                    # their dimensions never alias with user input axes.
                    node_meta["aot_static_input"] = True
                    spec_sig.append((node.name, True, ()))
                else:
                    spec_sig.append((node.name, False, ()))
            if has_explicit_dynamic and isinstance(gm_meta, dict):
                merged_hints = dict(saved_gm_hints or {})
                merged_hints.update(explicit_hints)
                gm_meta["data_extent_hints"] = merged_hints
            if spec_sig:
                sig_digest = hashlib.sha256(repr(spec_sig).encode()).hexdigest()[:16]
                frontend_config.cache_key_tag = (
                    f"{saved_cache_tag}|aoti_dyn:{sig_digest}"
                    if saved_cache_tag
                    else f"aoti_dyn:{sig_digest}"
                )
        with tp.no_grad():
            compiled = stax_backend.stax(
                graph_module,
                sample,
                options=stax_options,
                dynamic=use_dynamic if use_dynamic else None,
            )
    finally:
        frontend_config.cache_key_tag = saved_cache_tag
        for node, prev_static, prev_extents in saved_ph_meta:
            if prev_static is _MISSING_META:
                node.meta.pop("aot_static_input", None)
            else:
                node.meta["aot_static_input"] = prev_static
            if prev_extents is _MISSING_META:
                node.meta.pop("data_extents", None)
            else:
                node.meta["data_extents"] = prev_extents
        if isinstance(gm_meta, dict):
            if had_gm_hints:
                gm_meta["data_extent_hints"] = saved_gm_hints
            else:
                gm_meta.pop("data_extent_hints", None)

    module_call = getattr(compiled, "_tensorplay_module_call", None)
    module = getattr(module_call, "__self__", None)
    if not isinstance(module, CppWrapperModule):
        raise PackageError(
            "the region has no C++ wrapper to deploy: its schedule fell back "
            "to the graph executor or an unpackaged runtime"
        )
    if len(module.graph_input_names) != len(sample):
        raise PackageError(
            f"the region reads {len(module.graph_input_names)} buffers but "
            f"{len(sample)} were handed over; a package can only bake what it "
            "was given"
        )
    for name, value in zip(module.graph_input_names, sample):
        meta = module.buffer_meta.get(name)
        if meta is None or len(meta[0]) != len(value.shape):
            raise PackageError(
                f"buffer {name!r} was recorded with a different shape than "
                "the value it stands for"
            )
        for rec_dim, val_dim in zip(meta[0], value.shape):
            s_dim = sympy.sympify(rec_dim)
            if s_dim.is_Integer and int(s_dim) != int(val_dim):
                raise PackageError(
                    f"buffer {name!r} was recorded with a different shape than "
                    "the value it stands for"
                )

    # Materialize and autotune any Triton kernels once so their compiled CUBIN
    # binaries and launch descriptors can be baked into the package.
    triton_specs: list[TritonKernelMeta] = []
    triton_blobs: list[tuple[str, bytes]] = []
    if module._triton_launches:
        with tp.no_grad():
            compiled(*sample)
        for rec in module.triton_kernel_records:
            cubin_bytes = rec.get("cubin", b"")
            if not cubin_bytes:
                raise PackageError(
                    f"Triton kernel {rec['name']!r} has no compiled CUBIN binary"
                )
            cubin_name = f"{rec['index']}_{rec['symbol']}.cubin"
            triton_specs.append(
                TritonKernelMeta(
                    index=int(rec["index"]),
                    name=str(rec["name"]),
                    symbol=str(rec["symbol"]),
                    cubin=cubin_name,
                    block_x=int(rec["block_x"]),
                    shared=int(rec["shared"]),
                    live_mask=int(rec["live_mask"]),
                    extra_null=int(rec["extra_null"]),
                    xblock=int(rec["xblock"]),
                    yblock=int(rec["yblock"]),
                    zblock=int(rec["zblock"]),
                )
            )
            triton_blobs.append((cubin_name, cubin_bytes))

    slots, blob, sizevar_names, kernel_sizevar_exprs = _slots_and_weights(
        module, constants
    )
    constant_slots = [slot for slot in slots if slot.role == ROLE_CONSTANT]
    if not constant_fqns:
        constant_fqns = [slot.name for slot in constant_slots]
    else:
        # Map every constant slot (including constant views) back to its input FQN.
        fqn_by_input = dict(
            zip(module.graph_input_names[: len(constant_fqns)], constant_fqns)
        )
        view_meta = module.view_meta

        def _slot_fqn(slot_name: str) -> str:
            if slot_name in fqn_by_input:
                return fqn_by_input[slot_name]
            cur = slot_name
            seen: set[str] = set()
            while cur in view_meta and cur not in seen:
                seen.add(cur)
                cur = view_meta[cur][0]
            return fqn_by_input.get(cur, slot_name)

        constant_fqns = [_slot_fqn(slot.name) for slot in constant_slots]

    if module.uses_cuda:
        target_device_type = "cuda"

    prelim_spec = PackageSpec(
        slots=slots,
        sizevar_names=sizevar_names,
        source_digest="",
        triton_kernels=tuple(triton_specs),
        constant_fqns=tuple(constant_fqns),
        device_type=target_device_type,
        kernel_sizevar_exprs=kernel_sizevar_exprs,
    )
    header = _emit_metadata_header(prelim_spec)
    entry = _emit_entry_source()
    wrapper_source = module.wrapper_code.value
    digest = hashlib.sha256(
        "\n".join([wrapper_source, header, entry]).encode()
    ).hexdigest()
    spec = PackageSpec(
        slots=slots,
        sizevar_names=sizevar_names,
        source_digest=digest,
        triton_kernels=tuple(triton_specs),
        constant_fqns=tuple(constant_fqns),
        device_type=target_device_type,
        kernel_sizevar_exprs=kernel_sizevar_exprs,
    )

    files = _package_paths(path)
    os.makedirs(path, exist_ok=True)
    if triton_blobs:
        os.makedirs(files["kernels"], exist_ok=True)
        for cubin_name, cubin_bytes in triton_blobs:
            _write_bytes(os.path.join(files["kernels"], cubin_name), cubin_bytes)
    _write_text(files["header"], header)
    _write_text(files["entry"], entry)
    _write_text(os.path.join(path, "model.cpp"), wrapper_source)
    _write_bytes(files["weights"], blob)
    _write_text(files["metadata"], json.dumps(spec.to_metadata(), indent=2) + "\n")

    if not (os.path.exists(files["model"]) and _library_is_current(files, spec)):
        options_cpp = _cpp_build_options()
        builder = CppBuilder(
            name=MODEL_LIBRARY,
            sources=[os.path.join(path, "model.cpp"), files["entry"]],
            options=options_cpp,
            output_dir=path,
        )
        builder.build()
    return path


def _write_text(path: str, text: str) -> None:
    """Write ``text`` unless the file already holds it."""

    try:
        with open(path) as fp:
            if fp.read() == text:
                return
    except (OSError, ValueError):
        pass
    with open(path, "w") as fp:
        fp.write(text)


def _write_bytes(path: str, blob: bytes) -> None:
    try:
        with open(path, "rb") as fp:
            if fp.read() == blob:
                return
    except OSError:
        pass
    with open(path, "wb") as fp:
        fp.write(blob)


def _library_is_current(files: dict[str, str], spec: PackageSpec) -> bool:
    """Whether an already built library matches this package's sources."""

    try:
        with open(files["metadata"]) as fp:
            stored = json.load(fp)
    except (OSError, ValueError):
        return False
    if stored.get("source_digest") != spec.source_digest:
        return False
    built = os.path.getmtime(files["model"])
    return built >= max(
        os.path.getmtime(files[entry])
        for entry in ("metadata", "header", "entry")
        if os.path.exists(files[entry])
    ) and built >= os.path.getmtime(os.path.join(os.path.dirname(files["model"]), "model.cpp"))


# ---------------------------------------------------------------------------
# loading
# ---------------------------------------------------------------------------


class AOTIModule:
    """A compiled CPU or CUDA AOT package, loaded and callable with tensors.

    CPU constants are memory-mapped from ``weights.bin`` once; CUDA constants
    are staged directly onto the selected CUDA device once.  Live weights can
    be hot-swapped via :meth:`load_constants`.
    """

    def __init__(
        self,
        path: str,
        *,
        device_index: int = -1,
        weights_override: tuple[Any, int, int] | None = None,
        defer_weights_load: bool = False,
    ) -> None:
        self.path = os.path.abspath(path)
        files = _package_paths(self.path)
        required_keys = ("model", "metadata") if weights_override is not None else ("model", "weights", "metadata")
        for key in required_keys:
            if not os.path.exists(files[key]):
                raise PackageError(f"{files[key]} is missing; not a package")
        with open(files["metadata"]) as fp:
            self.spec = PackageSpec.from_metadata(json.load(fp))
        self._files = files
        self._weights_override = weights_override
        self._defer_weights_load = bool(defer_weights_load)
        self._zero_copy_external_mmap = False
        self._uses_cuda = self.spec.uses_cuda
        if self._uses_cuda:
            if not tp.cuda.is_available():
                raise PackageError(
                    "Cannot load CUDA AOT package: CUDA runtime is not available"
                )
            self._device_index = (
                int(device_index)
                if device_index is not None and int(device_index) >= 0
                else int(tp.cuda.current_device())
            )
            self._target_device = tp.device("cuda", self._device_index)
        else:
            self._device_index = -1
            self._target_device = tp.device("cpu")
        self._library: Any = None
        self._weights: Any = None
        self._weights_base_offset: int = 0
        self._constant_ptrs: Any = None
        self._constant_tensors: dict[int, tp.Tensor] = {}
        self._entry: Any = None
        self._entry_on_stream: Any = None
        self._set_constants: Any = None
        self._eval_slot_layout: Any = None
        self._query_output_shape: Any = None
        self._load()

    # -- loading ------------------------------------------------------------

    def _slot_device(self, slot: PackageSlot) -> tp.Device:
        if _normalize_device_type(slot.device) == "cuda":
            return tp.device("cuda", self._device_index)
        return tp.device("cpu")

    def _load(self) -> None:
        import mmap

        if self._weights_override is not None:
            buf, base_offset, size = self._weights_override
            self._weights = buf if size > 0 else b""
            self._weights_base_offset = int(base_offset) if size > 0 else 0
            self._zero_copy_external_mmap = isinstance(buf, mmap.mmap) and size > 0
        else:
            with open(self._files["weights"], "rb") as fp:
                if os.path.getsize(self._files["weights"]) == 0:
                    self._weights = b""
                else:
                    self._weights = mmap.mmap(fp.fileno(), 0, access=mmap.ACCESS_COPY)
            self._weights_base_offset = 0
        library = ctypes.CDLL(self._files["model"])
        entry = getattr(library, _ENTRY_SYMBOL)
        entry.restype = ctypes.c_int
        entry.argtypes = [
            ctypes.POINTER(ctypes.c_void_p),
            ctypes.POINTER(ctypes.c_void_p),
            ctypes.POINTER(ctypes.c_long),
        ]
        entry_on_stream = getattr(library, _ENTRY_STREAM_SYMBOL, None)
        if entry_on_stream is not None:
            entry_on_stream.restype = ctypes.c_int
            entry_on_stream.argtypes = [
                ctypes.POINTER(ctypes.c_void_p),
                ctypes.POINTER(ctypes.c_void_p),
                ctypes.POINTER(ctypes.c_long),
                ctypes.c_void_p,
            ]
        set_constants = getattr(library, _CONSTANTS_SYMBOL)
        set_constants.restype = ctypes.c_int
        set_constants.argtypes = [ctypes.POINTER(ctypes.c_void_p)]

        set_device = getattr(library, _SET_DEVICE_SYMBOL, None)
        if set_device is not None and self._uses_cuda:
            set_device.restype = ctypes.c_int
            set_device.argtypes = [ctypes.c_int]
            set_device(self._device_index)

        set_kernels_dir = getattr(library, _SET_KERNELS_DIR_SYMBOL, None)
        if set_kernels_dir is not None and self.spec.triton_kernels:
            set_kernels_dir.restype = ctypes.c_int
            set_kernels_dir.argtypes = [ctypes.c_char_p]
            set_kernels_dir(self._files["kernels"].encode())

        eval_slot_layout = getattr(library, _EVAL_SLOT_LAYOUT_SYMBOL, None)
        if eval_slot_layout is not None:
            eval_slot_layout.restype = ctypes.c_int
            eval_slot_layout.argtypes = [
                ctypes.c_int,
                ctypes.POINTER(ctypes.c_long),
                ctypes.POINTER(ctypes.c_int64),
                ctypes.POINTER(ctypes.c_int64),
            ]
        query_output_shape = getattr(library, _QUERY_OUTPUT_SHAPE_SYMBOL, None)
        if query_output_shape is not None:
            query_output_shape.restype = ctypes.c_int
            query_output_shape.argtypes = [
                ctypes.c_int,
                ctypes.POINTER(ctypes.c_long),
                ctypes.POINTER(ctypes.c_int64),
                ctypes.POINTER(ctypes.c_int64),
                ctypes.POINTER(ctypes.c_int64),
            ]

        self._library = library
        self._entry = entry
        self._entry_on_stream = entry_on_stream
        self._set_constants = set_constants
        self._eval_slot_layout = eval_slot_layout
        self._query_output_shape = query_output_shape

        constants = self.spec.constants
        self._constant_ptrs = (ctypes.c_void_p * max(1, len(constants)))()
        if self._defer_weights_load:
            return
        for position, slot in enumerate(constants):
            abs_offset = self._weights_base_offset + slot.offset
            if _normalize_device_type(slot.device) == "cuda":
                if slot.nbytes > 0:
                    cpu_raw = tp.empty((slot.nbytes,), dtype=tp.uint8, device="cpu")
                    src_addr = ctypes.addressof(
                        ctypes.c_char.from_buffer(self._weights, abs_offset)
                    )
                    ctypes.memmove(cpu_raw.data_ptr(), src_addr, slot.nbytes)
                    dev_t = cpu_raw.to(self._slot_device(slot))
                else:
                    dev_t = tp.empty((0,), dtype=tp.uint8, device=self._slot_device(slot))
                self._constant_tensors[slot.index] = dev_t
                self._constant_ptrs[position] = dev_t.data_ptr()
            else:
                if slot.nbytes > 0:
                    address = ctypes.addressof(
                        ctypes.c_char.from_buffer(self._weights, abs_offset)
                    )
                else:
                    empty_t = tp.empty_strided(
                        tuple(int(s) for s in slot.shape),
                        tuple(int(s) for s in slot.stride),
                        dtype=tp.dtype(slot.dtype_code),
                        device="cpu",
                    )
                    self._constant_tensors[slot.index] = empty_t
                    address = empty_t.data_ptr()
                self._constant_ptrs[position] = address
        if constants:
            self._set_constants(self._constant_ptrs)
        self._has_sizevars = bool(self.spec.sizevar_names)
        self._static_sizevar_array = (ctypes.c_long * 1)(0)
        self._input_ptrs = (ctypes.c_void_p * max(1, len(self.spec.inputs)))()
        self._output_ptrs = (ctypes.c_void_p * max(1, len(self.spec.outputs)))()
        self._static_input_checks = tuple(
            (slot.name, tuple(int(s) for s in slot.shape), _normalize_device_type(slot.device))
            for slot in self.spec.inputs
        )
        self._static_output_specs = tuple(
            (
                tuple(int(s) for s in slot.shape),
                tuple(int(s) for s in slot.stride),
                tp.dtype(slot.dtype_code),
                self._slot_device(slot),
            )
            for slot in self.spec.outputs
        )

    # -- description --------------------------------------------------------

    @property
    def num_inputs(self) -> int:
        return len(self.spec.inputs)

    @property
    def num_outputs(self) -> int:
        return len(self.spec.outputs)

    @property
    def device(self) -> tp.Device:
        return self._target_device

    def get_constant_fqns(self) -> list[str]:
        if self.spec.constant_fqns:
            return list(self.spec.constant_fqns)
        return [slot.name for slot in self.spec.constants]

    def load_constants(
        self,
        constants_map: dict[str, Any],
        *,
        check_full_update: bool = True,
        user_managed: bool = False,
        allow_h2d_copy: bool = False,
    ) -> None:
        """Replace baked constant buffers with new tensors (CPU or CUDA)."""

        constants = self.spec.constants
        fqns = self.get_constant_fqns()
        updated: set[int] = set()
        for pos, (slot, fqn) in enumerate(zip(constants, fqns)):
            tensor = constants_map.get(fqn)
            if tensor is None:
                tensor = constants_map.get(slot.name)
            if tensor is None:
                continue
            if not isinstance(tensor, tp.Tensor):
                raise TypeError(
                    f"constant {fqn!r} must be a Tensor, got {type(tensor).__name__}"
                )
            expected_shape = tuple(int(s) for s in slot.shape)
            expected_stride = tuple(int(s) for s in slot.stride)
            expected_dtype = tp.dtype(slot.dtype_code)
            got_shape = tuple(int(s) for s in tensor.shape)
            is_base_shape_match = bool(slot.base_shape) and got_shape == tuple(
                int(s) for s in slot.base_shape
            )
            if not is_base_shape_match and got_shape != expected_shape:
                raise ValueError(
                    f"constant {fqn!r} shape mismatch: expected {expected_shape}, "
                    f"got {got_shape}"
                )
            if tensor.dtype != expected_dtype:
                raise ValueError(
                    f"constant {fqn!r} dtype mismatch: expected {expected_dtype}, "
                    f"got {tensor.dtype}"
                )
            target_dev = self._slot_device(slot)
            t = tensor.detach()
            if is_base_shape_match:
                if not t.is_contiguous():
                    t = t.contiguous()
                full_nbytes = int(t.numel()) * int(t.dtype.itemsize)
                if slot.storage_offset > 0 or (slot.nbytes > 0 and slot.nbytes < full_nbytes):
                    raw_cpu = t.cpu() if t.device.type != "cpu" else t
                    raw_bytes = tp.empty((slot.nbytes,), dtype=tp.uint8, device="cpu")
                    if slot.nbytes > 0:
                        ctypes.memmove(
                            raw_bytes.data_ptr(),
                            raw_cpu.data_ptr() + slot.storage_offset,
                            slot.nbytes,
                        )
                    t = raw_bytes
            elif not _is_contiguous_layout(expected_shape, expected_stride):
                # Materialize into the slot's strided byte layout before staging.
                src_cpu = t.cpu() if t.device.type != "cpu" else t
                strided_cpu = tp.empty_strided(
                    expected_shape, expected_stride, dtype=expected_dtype, device="cpu"
                )
                strided_cpu.copy_(src_cpu)
                if target_dev.type == "cuda":
                    raw_bytes = tp.empty((slot.nbytes,), dtype=tp.uint8, device="cpu")
                    if slot.nbytes > 0:
                        ctypes.memmove(
                            raw_bytes.data_ptr(), strided_cpu.data_ptr(), slot.nbytes
                        )
                    t = raw_bytes
                else:
                    t = strided_cpu
            elif not t.is_contiguous():
                t = t.contiguous()
            if t.device != target_dev:
                if target_dev.type == "cuda" and (allow_h2d_copy or not user_managed):
                    t = t.to(target_dev)
                elif target_dev.type == "cpu" and not user_managed:
                    t = t.to(target_dev)
                else:
                    raise ValueError(
                        f"constant {fqn!r} lives on {t.device}, expected {target_dev}"
                    )
            elif not user_managed:
                t = t.clone()
            self._constant_tensors[slot.index] = t
            self._constant_ptrs[pos] = t.data_ptr()
            updated.add(pos)

        if check_full_update and len(updated) != len(constants):
            missing = [
                fqn for pos, fqn in enumerate(fqns) if pos not in updated
            ]
            raise KeyError(
                f"load_constants missing required constant(s): {missing}"
            )
        if constants:
            self._set_constants(self._constant_ptrs)
        self._has_sizevars = bool(self.spec.sizevar_names)
        self._static_sizevar_array = (ctypes.c_long * 1)(0)
        self._input_ptrs = (ctypes.c_void_p * max(1, len(self.spec.inputs)))()
        self._output_ptrs = (ctypes.c_void_p * max(1, len(self.spec.outputs)))()
        self._static_input_checks = tuple(
            (slot.name, tuple(int(s) for s in slot.shape), _normalize_device_type(slot.device))
            for slot in self.spec.inputs
        )
        self._static_output_specs = tuple(
            (
                tuple(int(s) for s in slot.shape),
                tuple(int(s) for s in slot.stride),
                tp.dtype(slot.dtype_code),
                self._slot_device(slot),
            )
            for slot in self.spec.outputs
        )

    def __repr__(self) -> str:
        return (
            f"AOTIModule({self.path!r}, device={self._target_device!s}, "
            f"inputs={self.num_inputs}, outputs={self.num_outputs})"
        )

    # -- calling ------------------------------------------------------------

    def __call__(self, *args: Any, sizevars: Optional[dict[str, int]] = None) -> Any:
        return self.run(args, sizevars=sizevars)

    def _resolve_dynamic_sizevars(
        self,
        inputs: Sequence[Any],
        sizevars: Optional[dict[str, int]],
    ) -> dict[str, int]:
        sizevar_names = self.spec.sizevar_names
        if sizevars is not None:
            missing = [name for name in sizevar_names if name not in sizevars]
            if missing:
                raise TypeError(
                    f"package was built with sizevars {list(sizevar_names)}; "
                    f"no value for {missing}"
                )
            return {name: int(sizevars[name]) for name in sizevar_names}

        inferred: dict[str, int] = {}
        sv_set = set(sizevar_names)
        for value, slot in zip(inputs, self.spec.inputs):
            if len(value.shape) != len(slot.shape):
                raise TypeError(
                    f"package input {slot.name!r} expects rank {len(slot.shape)}, "
                    f"got {len(value.shape)}"
                )
            sym_shape = slot.sym_shape or tuple(str(int(s)) for s in slot.shape)
            for dim_val, expr_str in zip(value.shape, sym_shape):
                if expr_str in sv_set:
                    if expr_str in inferred and inferred[expr_str] != int(dim_val):
                        raise TypeError(
                            f"inconsistent dynamic extent for {expr_str!r}: "
                            f"saw {inferred[expr_str]} and {int(dim_val)}"
                        )
                    inferred[expr_str] = int(dim_val)
        missing = [name for name in sizevar_names if name not in inferred]
        if missing:
            raise TypeError(
                f"package was built with sizevars {list(sizevar_names)}; "
                f"could not infer {missing} from input shapes"
            )
        return inferred

    def _eval_slot_shape_stride(
        self,
        slot: PackageSlot,
        sizevar_array: Any,
        resolved_sv: dict[str, int],
    ) -> tuple[tuple[int, ...], tuple[int, ...]]:
        if not slot.is_dynamic:
            return tuple(int(s) for s in slot.shape), tuple(int(s) for s in slot.stride)
        rank = len(slot.shape)
        if self._eval_slot_layout is not None:
            sizes_buf = (ctypes.c_int64 * max(1, rank))()
            strides_buf = (ctypes.c_int64 * max(1, rank))()
            rc = self._eval_slot_layout(
                slot.index, sizevar_array, sizes_buf, strides_buf
            )
            if rc == 0:
                return (
                    tuple(int(sizes_buf[d]) for d in range(rank)),
                    tuple(int(strides_buf[d]) for d in range(rank)),
                )
        sym_shape = slot.sym_shape or tuple(str(int(s)) for s in slot.shape)
        sym_stride = slot.sym_stride or tuple(str(int(s)) for s in slot.stride)
        return (
            tuple(_eval_sym_expr_py(e, resolved_sv) for e in sym_shape),
            tuple(_eval_sym_expr_py(e, resolved_sv) for e in sym_stride),
        )

    def run(
        self,
        inputs: Sequence[Any],
        *,
        outputs: Optional[Sequence[Any]] = None,
        sizevars: Optional[dict[str, int]] = None,
    ) -> Any:
        """Run the region, returning its results.

        ``outputs`` lets a caller provide the result buffers (and keep them
        across calls); otherwise buffers of the recorded (or dynamically
        evaluated) shapes are made for each call.
        """

        if not self._has_sizevars and sizevars is None:
            checks = self._static_input_checks
            if len(inputs) != len(checks):
                raise TypeError(
                    f"package expects {len(checks)} inputs, got {len(inputs)}"
                )
            in_ptrs = self._input_ptrs
            for idx, (value, (slot_name, exp_shape, exp_dev)) in enumerate(
                zip(inputs, checks)
            ):
                if not isinstance(value, tp.Tensor):
                    raise TypeError(
                        f"package input {slot_name!r} needs a tensor, "
                        f"got {type(value).__name__}"
                    )
                if value.device.type != exp_dev:
                    raise TypeError(
                        f"package input {slot_name!r} lives on {value.device.type}, "
                        f"expected {exp_dev}"
                    )
                if tuple(value.shape) != exp_shape:
                    raise TypeError(
                        f"package input {slot_name!r} was recorded as "
                        f"{exp_shape}, got {tuple(value.shape)}"
                    )
                in_ptrs[idx] = value.data_ptr()

            out_ptrs = self._output_ptrs
            if outputs is None:
                out_specs = self._static_output_specs
                if len(out_specs) == 1:
                    oshape, ostride, odtype, odev = out_specs[0]
                    out_t = tp.empty_strided(oshape, ostride, dtype=odtype, device=odev)
                    out_ptrs[0] = out_t.data_ptr()
                    if self._uses_cuda and self._entry_on_stream is not None:
                        raw_stream = tp._C._cuda_getCurrentRawStream(self._device_index)
                        status = self._entry_on_stream(
                            in_ptrs, out_ptrs, self._static_sizevar_array, ctypes.c_void_p(raw_stream)
                        )
                    else:
                        status = self._entry(in_ptrs, out_ptrs, self._static_sizevar_array)
                    if status != 0:
                        raise PackageError(f"the package entry returned {status}")
                    return out_t
                allocated = [
                    tp.empty_strided(oshape, ostride, dtype=odtype, device=odev)
                    for oshape, ostride, odtype, odev in out_specs
                ]
            else:
                allocated = list(outputs)
                if len(allocated) != len(self._static_output_specs):
                    raise TypeError(
                        f"package expects {len(self._static_output_specs)} output buffers, "
                        f"got {len(allocated)}"
                    )
            for idx, value in enumerate(allocated):
                out_ptrs[idx] = value.data_ptr()
            if self._uses_cuda and self._entry_on_stream is not None:
                raw_stream = tp._C._cuda_getCurrentRawStream(self._device_index)
                status = self._entry_on_stream(
                    in_ptrs, out_ptrs, self._static_sizevar_array, ctypes.c_void_p(raw_stream)
                )
            else:
                status = self._entry(in_ptrs, out_ptrs, self._static_sizevar_array)
            if status != 0:
                raise PackageError(f"the package entry returned {status}")
            if len(allocated) == 1:
                return allocated[0]
            return tuple(allocated)

        expected = self.spec.inputs
        if len(inputs) != len(expected):
            raise TypeError(
                f"package expects {len(expected)} inputs, got {len(inputs)}"
            )
        for value, slot in zip(inputs, expected):
            if not isinstance(value, tp.Tensor):
                raise TypeError(
                    f"package input {slot.name!r} needs a tensor, "
                    f"got {type(value).__name__}"
                )
            expected_dev_type = _normalize_device_type(slot.device)
            if value.device.type != expected_dev_type:
                raise TypeError(
                    f"package input {slot.name!r} lives on {value.device.type}, "
                    f"expected {expected_dev_type}"
                )

        sizevar_names = self.spec.sizevar_names
        if sizevar_names:
            resolved_sv = self._resolve_dynamic_sizevars(inputs, sizevars)
            values = [int(resolved_sv[name]) for name in sizevar_names]
            sizevar_array = (ctypes.c_long * max(1, len(values)))(*values)
            for value, slot in zip(inputs, expected):
                exp_shape, _ = self._eval_slot_shape_stride(
                    slot, sizevar_array, resolved_sv
                )
                if tuple(int(s) for s in value.shape) != exp_shape:
                    raise TypeError(
                        f"package input {slot.name!r} was recorded as "
                        f"{exp_shape}, got {tuple(value.shape)}"
                    )
        else:
            resolved_sv = {}
            if sizevars is not None and len(sizevars) > 0:
                resolved_sv = {k: int(v) for k, v in sizevars.items()}
            sizevar_array = (ctypes.c_long * 1)(0)
            for value, slot in zip(inputs, expected):
                if tuple(int(s) for s in value.shape) != tuple(slot.shape):
                    raise TypeError(
                        f"package input {slot.name!r} was recorded as "
                        f"{tuple(slot.shape)}, got {tuple(value.shape)}"
                    )

        if outputs is None:
            allocated = []
            for out_idx, slot in enumerate(self.spec.outputs):
                if sizevar_names and self._query_output_shape is not None:
                    rank = len(slot.shape)
                    sizes_buf = (ctypes.c_int64 * max(1, rank))()
                    strides_buf = (ctypes.c_int64 * max(1, rank))()
                    nbytes_buf = ctypes.c_int64(0)
                    rc = self._query_output_shape(
                        out_idx,
                        sizevar_array,
                        sizes_buf,
                        strides_buf,
                        ctypes.byref(nbytes_buf),
                    )
                    if rc != 0:
                        raise PackageError(
                            f"aoti_query_output_shape returned {rc} for output {out_idx}"
                        )
                    out_shape = tuple(int(sizes_buf[d]) for d in range(rank))
                    out_stride = tuple(int(strides_buf[d]) for d in range(rank))
                else:
                    out_shape, out_stride = self._eval_slot_shape_stride(
                        slot, sizevar_array, resolved_sv
                    )
                allocated.append(
                    tp.empty_strided(
                        out_shape,
                        out_stride,
                        dtype=tp.dtype(slot.dtype_code),
                        device=self._slot_device(slot),
                    )
                )
        else:
            allocated = list(outputs)
            if len(allocated) != len(self.spec.outputs):
                raise TypeError(
                    f"package expects {len(self.spec.outputs)} output buffers, "
                    f"got {len(allocated)}"
                )

        input_ptrs = (ctypes.c_void_p * max(1, len(inputs)))()
        for index, value in enumerate(inputs):
            input_ptrs[index] = value.data_ptr()
        output_ptrs = (ctypes.c_void_p * max(1, len(allocated)))()
        for index, value in enumerate(allocated):
            output_ptrs[index] = value.data_ptr()

        if self._uses_cuda and self._entry_on_stream is not None:
            raw_stream = tp._C._cuda_getCurrentRawStream(self._device_index)
            status = self._entry_on_stream(
                input_ptrs, output_ptrs, sizevar_array, ctypes.c_void_p(raw_stream)
            )
        else:
            status = self._entry(input_ptrs, output_ptrs, sizevar_array)
        if status != 0:
            raise PackageError(f"the package entry returned {status}")

        if len(allocated) == 1:
            return allocated[0]
        return tuple(allocated)


def load_package(path: str, *, device_index: int = -1) -> AOTIModule:
    """Load the package written under ``path`` (CPU or CUDA)."""

    return AOTIModule(path, device_index=device_index)


__all__ = [
    "AOTIModule",
    "PackageError",
    "PackageSlot",
    "PackageSpec",
    "TritonKernelMeta",
    "build_package",
    "load_package",
]
