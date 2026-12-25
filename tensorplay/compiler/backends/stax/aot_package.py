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
``.cubin`` kernels) are supported and can be archived into ``.pt2`` packages
via :func:`aoti_compile_and_package` and executed natively via
:func:`aoti_load_package` or :func:`tensorplay.export.pt2_archive.load_pt2`.
"""

from __future__ import annotations

import ctypes
import hashlib
import json
import os
import tempfile
from dataclasses import dataclass
from typing import Any, Optional, Sequence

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

    @property
    def numel(self) -> int:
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
        payload: dict[str, Any] = {
            "format": PACKAGE_FORMAT,
            "version": PACKAGE_VERSION,
            "entry": _ENTRY_SYMBOL,
            "entry_on_stream": _ENTRY_STREAM_SYMBOL,
            "constants_entry": _CONSTANTS_SYMBOL,
            "device_type": self.device_type,
            "source_digest": self.source_digest,
            "sizevars": list(self.sizevar_names),
            "constant_fqns": list(self.constant_fqns),
            "slots": [
                {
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
                for slot in self.slots
            ],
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

#include <cstdint>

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
{sizevar_names}
}}  // namespace aoti
"""


def _cpp_string(value: str) -> str:
    return '"' + value.replace("\\", "\\\\").replace('"', '\\"') + '"'


def _emit_metadata_header(spec: PackageSpec) -> str:
    shape_arrays = []
    slot_rows = []
    for slot in spec.slots:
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
            f"{int(slot.offset)}, {int(slot.nbytes)}}}"
        )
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
    counts = {role: 0 for role in _ROLE_CODES}
    for slot in spec.slots:
        counts[slot.role] += 1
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
        sizevar_names=sizevar_names,
    )


_ENTRY_TEMPLATE = """\
// Generated by the TensorPlay AOT package builder.  Do not edit.
#include "aoti_metadata.h"

#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <dlfcn.h>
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

TpTensorBuffer g_table[aoti::kNumSlots > 0 ? aoti::kNumSlots : 1];
void* g_constants[aoti::kNumConstants > 0 ? aoti::kNumConstants : 1] = {nullptr};
void* g_scratch[aoti::kNumIntermediates > 0 ? aoti::kNumIntermediates : 1] = {nullptr};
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
    bool loaded = false;

    static void* resolve_sym(void* handle, const char* name) {
        void* sym = dlsym(RTLD_DEFAULT, name);
        if (!sym && handle) sym = dlsym(handle, name);
        return sym;
    }

    void init() {
        if (loaded) return;
        loaded = true;
        void* h_driver = dlopen("libcuda.so.1", RTLD_LAZY | RTLD_LOCAL);
        void* h_rt = dlopen("libcudart.so", RTLD_LAZY | RTLD_LOCAL);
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

std::size_t slot_bytes(const aoti::Slot& slot) {
    std::size_t elements = 1;
    for (int d = 0; d < slot.dim; ++d) {
        elements *= static_cast<std::size_t>(slot.sizes[d]);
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

void free_scratch_buffers() {
    auto& api = cuda_api();
    for (int i = 0; i < aoti::kNumIntermediates; ++i) {
        if (g_scratch[i] == nullptr) continue;
        if (g_scratch_is_cuda[i]) {
            if (api.cudaFree) api.cudaFree(g_scratch[i]);
        } else {
            std::free(g_scratch[i]);
        }
        g_scratch[i] = nullptr;
        g_scratch_is_cuda[i] = false;
    }
    g_ready = false;
}

void unload_triton_modules() {
    auto& api = cuda_api();
    for (int i = 0; i < aoti::kNumTritonKernels; ++i) {
        if (g_cu_modules[i] != nullptr && api.cuModuleUnload) {
            api.cuModuleUnload(g_cu_modules[i]);
        }
        g_cu_modules[i] = nullptr;
    }
    g_triton_ready = false;
}

bool ensure_cuda_context() {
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

bool prepare_triton_kernels() {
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

bool prepare() {
    if (g_ready && g_triton_ready) {
        return true;
    }
    if (aoti::kUsesCuda) {
        if (!ensure_cuda_context()) {
            return false;
        }
    }
    if (!g_ready) {
        int index = 0;
        for (int i = 0; i < aoti::kNumSlots; ++i) {
            if (kSlots[i].role != aoti::kIntermediate) {
                continue;
            }
            const bool is_cuda = (kSlots[i].device == 1);
            g_scratch[index] = is_cuda
                ? allocate_cuda_scratch(slot_bytes(kSlots[i]))
                : allocate_cpu_scratch(slot_bytes(kSlots[i]));
            g_scratch_is_cuda[index] = is_cuda;
            if (g_scratch[index] == nullptr) {
                std::fprintf(stderr, "aoti: scratch buffer %s could not be allocated\\n",
                             kSlots[i].name);
                return false;
            }
            ++index;
        }
        g_ready = true;
    }
    if (!prepare_triton_kernels()) {
        return false;
    }
    return true;
}

}  // namespace

extern "C" int aoti_set_device(int device_index) {
    int target = device_index >= 0 ? device_index : 0;
    if (target != g_device_index) {
        if (aoti::kUsesCuda) {
            unload_triton_modules();
            free_scratch_buffers();
        }
        g_device_index = target;
    }
    return 0;
}

extern "C" int aoti_set_kernels_dir(const char* dir) {
    std::string next = dir != nullptr ? dir : "";
    if (next != g_kernels_dir) {
        unload_triton_modules();
        g_kernels_dir = next;
    }
    return 0;
}

extern "C" int aoti_set_constants(const void* const* constants) {
    for (int i = 0; i < aoti::kNumConstants; ++i) {
        g_constants[i] = const_cast<void*>(constants[i]);
    }
    return 0;
}

extern "C" int aoti_entry_on_stream(const void* const* inputs,
                                    void* const* outputs,
                                    const long* sizevars,
                                    void* stream) {
    ScopedDeviceGuard dev_guard(g_device_index);
    if (!prepare()) {
        return 1;
    }
    if (aoti::kNumSizevars > 0 && sizevars == nullptr) {
        std::fprintf(stderr, "aoti: the package was built with %d sizevars "
                             "and none were supplied\\n",
                     aoti::kNumSizevars);
        return 2;
    }
    for (int i = 0; i < aoti::kNumSlots; ++i) {
        g_table[i].sizes = kSlots[i].sizes;
        g_table[i].strides = kSlots[i].strides;
        g_table[i].dim = kSlots[i].dim;
        g_table[i].dtype = kSlots[i].dtype;
        g_table[i].device_type = kSlots[i].device;
        g_table[i].device_index = (kSlots[i].device == 1) ? g_device_index : -1;
        g_table[i].data = nullptr;
    }
    int input_index = 0;
    int output_index = 0;
    int constant_index = 0;
    int scratch_index = 0;
    for (int i = 0; i < aoti::kNumSlots; ++i) {
        void* data = nullptr;
        switch (kSlots[i].role) {
            case aoti::kInput:
                data = const_cast<void*>(inputs[input_index++]);
                break;
            case aoti::kOutput:
                data = outputs[output_index++];
                break;
            case aoti::kConstant:
                data = g_constants[constant_index++];
                break;
            default:
                data = g_scratch[scratch_index++];
                break;
        }
        if (data == nullptr) {
            std::fprintf(stderr, "aoti: slot %s was not given a buffer\\n",
                         kSlots[i].name);
            return 3;
        }
        g_table[i].data = data;
    }
    call_stream(g_table, const_cast<long*>(sizevars), stream);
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


def _slot_table(
    module: CppWrapperModule, constants: Sequence[Any]
) -> tuple[PackageSlot, ...]:
    """Describe every buffer the generated wrapper addresses.

    The wrapper reads its buffers through one flat array, so the table has to
    cover every index it may touch: the region's arguments first, then
    whatever it allocates for itself.
    """

    input_names = list(module.graph_input_names)
    constant_names = input_names[: len(constants)]
    names_by_index = {index: name for name, index in module.tensor_index.items()}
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
                raise PackageError(
                    f"buffer {name!r} is a view of another buffer; a "
                    "package lays out storage of its own and cannot "
                    "describe one"
                )
            raise PackageError(
                f"buffer {name!r} has no recorded shape; the package could "
                "not describe it"
            )
        shape, stride, dtype, device = meta
        if isinstance(shape, int):
            shape = (shape,)
        if isinstance(stride, int):
            stride = (stride,)
        shape = tuple(int(s) for s in shape)
        stride = tuple(int(s) for s in stride)
        if name in constant_names:
            role = ROLE_CONSTANT
        elif name in input_names:
            role = ROLE_INPUT
        elif name in module.output_names:
            role = ROLE_OUTPUT
        else:
            role = ROLE_INTERMEDIATE
        slots.append(
            PackageSlot(
                index=index,
                name=str(name),
                role=role,
                shape=shape,
                stride=stride,
                dtype=str(dtype),
                dtype_code=int(dtype),
                itemsize=int(tp.dtype(int(dtype)).itemsize),
                device=_normalize_device_type(device),
            )
        )
    return tuple(slots)


def _slots_and_weights(
    module: CppWrapperModule, constants: Sequence[Any]
) -> tuple[tuple[PackageSlot, ...], bytes]:
    """The slot table and the constant bytes it points into.

    Constants arrive contiguous (the builder makes them so) and device
    constants are copied to host bytes before baking into ``weights.bin``.
    """

    slots = _slot_table(module, constants)
    values = dict(zip(module.graph_input_names, constants))
    constant_names = [slot.name for slot in slots if slot.role == ROLE_CONSTANT]
    blob = bytearray()
    offsets: dict[str, tuple[int, int]] = {}
    for name in constant_names:
        value = values.get(name)
        if value is None:
            raise PackageError(
                f"constant {name!r} has no value; the region read more "
                "buffers than it was given"
            )
        if not value.is_contiguous():
            raise PackageError(
                f"constant {name!r} is a view; a package can only bake a "
                "buffer of its own"
            )
        host_value = value.detach()
        if host_value.device.type != "cpu":
            host_value = host_value.cpu()
        if not host_value.is_contiguous():
            host_value = host_value.contiguous()
        nbytes = int(host_value.numel()) * int(host_value.dtype.itemsize)
        offsets[name] = (len(blob), nbytes)
        if nbytes > 0:
            blob.extend(ctypes.string_at(host_value.data_ptr(), nbytes))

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
            )
        )
    return tuple(described), bytes(blob)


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


def _extract_exported_program_inputs(
    program: Any, example_inputs: Optional[Sequence[Any]]
) -> tuple[Any, list[Any], list[str], list[Any]]:
    """Extract (graph_module, constants, constant_fqns, user_inputs) from an ExportedProgram."""

    from tensorplay.export.graph_signature import InputKind

    constants: list[Any] = []
    constant_fqns: list[str] = []
    user_placeholder_names: list[str] = []
    state_dict = program.state_dict
    const_dict = program.constants

    for spec in program.graph_signature.input_specs:
        if spec.kind in (InputKind.PARAMETER, InputKind.BUFFER):
            tensor = state_dict[spec.target]
            constants.append(tensor if tensor.is_contiguous() else tensor.contiguous())
            constant_fqns.append(str(spec.target))
        elif spec.kind is InputKind.CONSTANT_TENSOR:
            tensor = const_dict[spec.target]
            constants.append(tensor if tensor.is_contiguous() else tensor.contiguous())
            constant_fqns.append(str(spec.target))
        elif spec.kind is InputKind.USER_INPUT:
            user_placeholder_names.append(spec.arg.name)

    if example_inputs is None:
        raw_examples = getattr(program, "example_inputs", None)
        if isinstance(raw_examples, dict):
            inputs = [raw_examples[name] for name in user_placeholder_names if name in raw_examples]
        elif isinstance(raw_examples, (tuple, list)):
            inputs = list(raw_examples)
        else:
            inputs = []
    else:
        inputs = list(example_inputs)

    if len(inputs) != len(user_placeholder_names):
        raise PackageError(
            f"ExportedProgram expects {len(user_placeholder_names)} user inputs, "
            f"got {len(inputs)}"
        )
    return program.graph_module, constants, constant_fqns, inputs


def build_package(
    fn: Any,
    example_inputs: Optional[Sequence[Any]],
    path: str,
    *,
    options: Optional[dict[str, bool]] = None,
    overwrite: bool = False,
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
    with tp.no_grad():
        compiled = stax_backend.stax(graph_module, sample, options=stax_options)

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
        if meta is None or tuple(int(s) for s in meta[0]) != tuple(value.shape):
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

    slots, blob = _slots_and_weights(module, constants)
    constant_slots = [slot for slot in slots if slot.role == ROLE_CONSTANT]
    if not constant_fqns:
        constant_fqns = [slot.name for slot in constant_slots]
    elif len(constant_fqns) != len(constant_slots):
        # Re-align FQNs with slot order using graph_input_names mapping.
        fqn_by_input = dict(zip(module.graph_input_names[: len(constant_fqns)], constant_fqns))
        constant_fqns = [fqn_by_input.get(slot.name, slot.name) for slot in constant_slots]

    sizevar_names = tuple(
        str(symbol)
        for symbol, _ in sorted(
            module.wrapper_code.sizevar_index.items(), key=lambda item: item[1]
        )
    )
    if module.uses_cuda:
        target_device_type = "cuda"

    prelim_spec = PackageSpec(
        slots=slots,
        sizevar_names=sizevar_names,
        source_digest="",
        triton_kernels=tuple(triton_specs),
        constant_fqns=tuple(constant_fqns),
        device_type=target_device_type,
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

        self._library = library
        self._entry = entry
        self._entry_on_stream = entry_on_stream
        self._set_constants = set_constants

        constants = self.spec.constants
        self._constant_ptrs = (ctypes.c_void_p * max(1, len(constants)))()
        if self._defer_weights_load:
            return
        for position, slot in enumerate(constants):
            abs_offset = self._weights_base_offset + slot.offset
            if _normalize_device_type(slot.device) == "cuda":
                cpu_t = tp.empty_strided(
                    tuple(int(s) for s in slot.shape),
                    tuple(int(s) for s in slot.stride),
                    dtype=tp.dtype(slot.dtype_code),
                    device="cpu",
                )
                if slot.nbytes > 0:
                    src_addr = ctypes.addressof(
                        ctypes.c_char.from_buffer(self._weights, abs_offset)
                    )
                    ctypes.memmove(cpu_t.data_ptr(), src_addr, slot.nbytes)
                dev_t = cpu_t.to(self._slot_device(slot))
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
            if tuple(int(s) for s in tensor.shape) != expected_shape:
                raise ValueError(
                    f"constant {fqn!r} shape mismatch: expected {expected_shape}, "
                    f"got {tuple(int(s) for s in tensor.shape)}"
                )
            expected_dtype = tp.dtype(slot.dtype_code)
            if tensor.dtype != expected_dtype:
                raise ValueError(
                    f"constant {fqn!r} dtype mismatch: expected {expected_dtype}, "
                    f"got {tensor.dtype}"
                )
            target_dev = self._slot_device(slot)
            t = tensor.detach()
            if not t.is_contiguous():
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

    def __repr__(self) -> str:
        return (
            f"AOTIModule({self.path!r}, device={self._target_device!s}, "
            f"inputs={self.num_inputs}, outputs={self.num_outputs})"
        )

    # -- calling ------------------------------------------------------------

    def __call__(self, *args: Any, sizevars: Optional[dict[str, int]] = None) -> Any:
        return self.run(list(args), sizevars=sizevars)

    def run(
        self,
        inputs: Sequence[Any],
        *,
        outputs: Optional[Sequence[Any]] = None,
        sizevars: Optional[dict[str, int]] = None,
    ) -> Any:
        """Run the region, returning its results.

        ``outputs`` lets a caller provide the result buffers (and keep them
        across calls); otherwise buffers of the recorded shapes are made for
        each call.
        """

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
            if tuple(int(s) for s in value.shape) != tuple(slot.shape):
                raise TypeError(
                    f"package input {slot.name!r} was recorded as "
                    f"{tuple(slot.shape)}, got {tuple(value.shape)}"
                )
            expected_dev_type = _normalize_device_type(slot.device)
            if value.device.type != expected_dev_type:
                raise TypeError(
                    f"package input {slot.name!r} lives on {value.device.type}, "
                    f"expected {expected_dev_type}"
                )

        if outputs is None:
            allocated = [
                tp.empty_strided(
                    tuple(int(s) for s in slot.shape),
                    tuple(int(s) for s in slot.stride),
                    dtype=tp.dtype(slot.dtype_code),
                    device=self._slot_device(slot),
                )
                for slot in self.spec.outputs
            ]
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

        sizevar_names = self.spec.sizevar_names
        if sizevars is None:
            values = [0] * len(sizevar_names)
        else:
            missing = [name for name in sizevar_names if name not in sizevars]
            if missing:
                raise TypeError(
                    f"package was built with sizevars {list(sizevar_names)}; "
                    f"no value for {missing}"
                )
            values = [int(sizevars[name]) for name in sizevar_names]
        sizevar_array = (ctypes.c_long * max(1, len(values)))(*values)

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


def aoti_compile_and_package(
    exported_program_or_fn: Any,
    example_inputs: Optional[Sequence[Any]] = None,
    *,
    package_path: Any = None,
    model_name: str = "model",
    options: Optional[dict[str, bool]] = None,
    extra_files: Optional[dict[str, Any]] = None,
    include_exported_program: bool = False,
) -> Any:
    """Compile a CPU or CUDA model ahead-of-time and archive it as a ``.pt2`` package.

    ``exported_program_or_fn`` may be an :class:`ExportedProgram`, an
    :class:`nn.Module`, or a plain callable.  When ``package_path`` is a file
    path or writable buffer, the ``.pt2`` archive is written there; otherwise a
    new temporary ``.pt2`` file is created and its path is returned.
    """

    from tensorplay.export.exported_program import ExportedProgram
    from tensorplay.export.play import PLAY_EXTENSION, compile_play
    from tensorplay.export.pt2_archive import package_pt2

    if isinstance(package_path, (str, os.PathLike)) and str(package_path).lower().endswith(
        PLAY_EXTENSION
    ):
        return compile_play(
            exported_program_or_fn,
            example_inputs,
            package_path,
            model_name=model_name,
            include_ir=include_exported_program,
            options=options,
            extra_files=extra_files,
        )

    if package_path is None:
        fd, package_path = tempfile.mkstemp(prefix="tp_aoti_", suffix=".pt2")
        os.close(fd)

    with tempfile.TemporaryDirectory(prefix="tp_aoti_build_") as staging:
        build_package(
            exported_program_or_fn,
            example_inputs,
            staging,
            options=options,
            overwrite=True,
        )
        exported_programs = (
            {model_name: exported_program_or_fn}
            if include_exported_program
            and isinstance(exported_program_or_fn, ExportedProgram)
            else None
        )
        package_pt2(
            package_path,
            exported_programs=exported_programs,
            tp_files={model_name: staging},
            extra_files=extra_files,
        )
    return package_path


def aoti_load_package(
    path: Any,
    model_name: str = "model",
    *,
    run_single_threaded: bool = False,
    num_runners: int = 1,
    device_index: int = -1,
) -> Any:
    """Load an executable native runner from a ``.play`` or ``.pt2`` archive."""

    from tensorplay.export.play import is_play_file, load_play
    from tensorplay.export.pt2_archive import load_pt2

    if is_play_file(path):
        return load_play(
            path,
            model_name=model_name,
            device_index=device_index,
        )

    contents = load_pt2(
        path,
        run_single_threaded=run_single_threaded,
        num_runners=num_runners,
        device_index=device_index,
    )
    if model_name not in contents.tp_runners:
        raise KeyError(
            f"compiled model {model_name!r} not found in archive "
            f"(available: {sorted(contents.tp_runners)})"
        )
    return contents.tp_runners[model_name]


__all__ = [
    "AOTIModule",
    "PackageError",
    "PackageSlot",
    "PackageSpec",
    "TritonKernelMeta",
    "aoti_compile_and_package",
    "aoti_load_package",
    "build_package",
    "load_package",
]
