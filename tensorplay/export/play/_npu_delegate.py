"""Hardware NPU delegate compiler and C11 runtime bridge for ``.play`` archives.

Provides:
  * :func:`probe_play_delegate` / :func:`probe_intel_npu`: zero-dependency
    hardware detection backed directly by ``libp10``'s C11 ``tp_play_probe_delegate``.
  * :func:`compile_intel_npu_delegate`: AOT compilation of a TensorPlay model or
    :class:`ExportedProgram` into a page-aligned native Intel NPU ELF graph blob
    (``ZE_GRAPH_FORMAT_NATIVE``) consumable by the zero-Python, zero-OpenVINO
    C11 Level Zero delegate in ``libp10``.
  * :class:`CPlayDelegateRunner`: thin ``ctypes`` bridge executing ``.play``
    delegate targets through the exact same C11 ``tp_play_open`` / ``tp_play_run``
    runtime path used by standalone C/C++/Rust binaries.
"""

from __future__ import annotations

import copy
import ctypes
import io
import json
import os
import platform
import tempfile
from pathlib import Path
from typing import Any, Mapping, Sequence

import tensorplay as tp

from ..exported_program import ExportedProgram
from ._container import PlayFormatError

_TP_PLAY_OK = 0
_TP_PLAY_DEVICE_AUTO = 0
_TP_PLAY_DEVICE_CPU = 1
_TP_PLAY_DEVICE_CUDA = 2
_TP_PLAY_DEVICE_NPU = 3
_TP_PLAY_MAX_RANK = 16


class _TPPlayOpenOptions(ctypes.Structure):
    _fields_ = [
        ("struct_size", ctypes.c_uint32),
        ("model_name", ctypes.c_char_p),
        ("device_preference", ctypes.c_int32),
        ("device_index", ctypes.c_int32),
        ("verify_crc32", ctypes.c_int32),
    ]


class _TPPlaySlotInfo(ctypes.Structure):
    _fields_ = [
        ("name", ctypes.c_char * 64),
        ("role", ctypes.c_int32),
        ("dtype", ctypes.c_int32),
        ("device", ctypes.c_int32),
        ("dim", ctypes.c_int32),
        ("itemsize", ctypes.c_int32),
        ("sizes", ctypes.c_int64 * _TP_PLAY_MAX_RANK),
        ("strides", ctypes.c_int64 * _TP_PLAY_MAX_RANK),
        ("nbytes", ctypes.c_int64),
    ]


class _TPPlayInfo(ctypes.Structure):
    _fields_ = [
        ("format_version", ctypes.c_uint32),
        ("flags", ctypes.c_uint32),
        ("page_alignment", ctypes.c_uint32),
        ("total_file_size", ctypes.c_uint64),
        ("device_type", ctypes.c_int32),
        ("device_index", ctypes.c_int32),
        ("zero_copy_mmap", ctypes.c_int32),
        ("num_inputs", ctypes.c_int32),
        ("num_outputs", ctypes.c_int32),
        ("num_constants", ctypes.c_int32),
        ("num_triton_kernels", ctypes.c_int32),
        ("target_id", ctypes.c_char * 64),
        ("model_name", ctypes.c_char * 64),
    ]


_LIBP10_CACHE: ctypes.CDLL | None = None
_LIBP10_LOADED = False


def _load_libp10() -> ctypes.CDLL | None:
    """Locate and bind ``libp10`` exporting the v1.3 ``tp_play_*`` C11 ABI."""
    global _LIBP10_CACHE, _LIBP10_LOADED
    if _LIBP10_LOADED:
        return _LIBP10_CACHE
    _LIBP10_LOADED = True

    pkg_dir = Path(tp.__file__).resolve().parent
    lib_names = ("libp10.so", "libp10.dylib", "p10.dll")
    candidates: list[Path] = []
    for lname in lib_names:
        candidates.append(pkg_dir / "lib" / lname)
        candidates.append(pkg_dir.parent / "build" / "p10" / lname)

    for cand in candidates:
        if not cand.is_file():
            continue
        try:
            lib = ctypes.CDLL(str(cand))
        except OSError:
            continue
        if not hasattr(lib, "tp_play_open") or not hasattr(lib, "tp_play_probe_delegate"):
            continue

        lib.tp_play_last_error.argtypes = []
        lib.tp_play_last_error.restype = ctypes.c_char_p

        lib.tp_play_probe_delegate.argtypes = [
            ctypes.c_char_p,
            ctypes.c_int32,
            ctypes.POINTER(ctypes.c_int32),
            ctypes.c_char_p,
            ctypes.c_size_t,
        ]
        lib.tp_play_probe_delegate.restype = ctypes.c_int32

        lib.tp_play_open.argtypes = [
            ctypes.c_char_p,
            ctypes.POINTER(_TPPlayOpenOptions),
            ctypes.POINTER(ctypes.c_void_p),
        ]
        lib.tp_play_open.restype = ctypes.c_int32

        lib.tp_play_open_from_memory.argtypes = [
            ctypes.c_void_p,
            ctypes.c_size_t,
            ctypes.POINTER(_TPPlayOpenOptions),
            ctypes.POINTER(ctypes.c_void_p),
        ]
        lib.tp_play_open_from_memory.restype = ctypes.c_int32

        lib.tp_play_get_info.argtypes = [
            ctypes.c_void_p,
            ctypes.POINTER(_TPPlayInfo),
        ]
        lib.tp_play_get_info.restype = ctypes.c_int32

        lib.tp_play_get_input_slot.argtypes = [
            ctypes.c_void_p,
            ctypes.c_int32,
            ctypes.POINTER(_TPPlaySlotInfo),
        ]
        lib.tp_play_get_input_slot.restype = ctypes.c_int32

        lib.tp_play_get_output_slot.argtypes = [
            ctypes.c_void_p,
            ctypes.c_int32,
            ctypes.POINTER(_TPPlaySlotInfo),
        ]
        lib.tp_play_get_output_slot.restype = ctypes.c_int32

        lib.tp_play_run.argtypes = [
            ctypes.c_void_p,
            ctypes.POINTER(ctypes.c_void_p),
            ctypes.POINTER(ctypes.c_void_p),
            ctypes.POINTER(ctypes.c_int64),
            ctypes.c_void_p,
        ]
        lib.tp_play_run.restype = ctypes.c_int32

        lib.tp_play_close.argtypes = [ctypes.c_void_p]
        lib.tp_play_close.restype = None

        _LIBP10_CACHE = lib
        return lib
    return None


def probe_play_delegate(name: str, *, device_index: int = 0) -> dict[str, Any]:
    """Query whether a C11 ``.play`` hardware delegate is available on this host."""
    lib = _load_libp10()
    if lib is None:
        return {
            "delegate": name,
            "available": False,
            "arch": "",
            "device_index": int(device_index),
        }
    avail = ctypes.c_int32(0)
    arch_buf = ctypes.create_string_buffer(64)
    rc = lib.tp_play_probe_delegate(
        name.encode("utf-8"),
        int(device_index),
        ctypes.byref(avail),
        arch_buf,
        ctypes.sizeof(arch_buf),
    )
    if rc != _TP_PLAY_OK:
        return {
            "delegate": name,
            "available": False,
            "arch": "",
            "device_index": int(device_index),
        }
    return {
        "delegate": name,
        "available": bool(avail.value),
        "arch": arch_buf.value.decode("utf-8", errors="replace"),
        "device_index": int(device_index),
    }


def probe_intel_npu(*, device_index: int = 0) -> dict[str, Any]:
    """Check whether an Intel NPU (Level Zero ``ZE_extension_graph``) is usable."""
    return probe_play_delegate("intel_npu", device_index=device_index)


def _contiguous_stride(shape: Sequence[int]) -> list[int]:
    if not shape:
        return []
    strides = [1] * len(shape)
    for idx in range(len(shape) - 2, -1, -1):
        strides[idx] = strides[idx + 1] * max(1, int(shape[idx + 1]))
    return strides


def _normalize_npu_arch_tag(raw_arch: str) -> str:
    s = str(raw_arch).strip().lower()
    if not s or s == "auto":
        return "intel_npu"
    if s.startswith("npu"):
        return s
    if s.isdigit():
        return f"npu{s}"
    return s


def _flatten_tensors(obj: Any) -> tuple[list[tp.Tensor], bool]:
    if isinstance(obj, tp.Tensor):
        return [obj], True
    if isinstance(obj, (tuple, list)):
        out: list[tp.Tensor] = []
        for item in obj:
            if not isinstance(item, tp.Tensor):
                raise PlayFormatError(
                    f"Intel NPU delegate requires tensor outputs, got {type(item).__name__}"
                )
            out.append(item)
        return out, False
    raise PlayFormatError(
        f"Intel NPU delegate requires tensor output(s), got {type(obj).__name__}"
    )


def _slot_dict(index: int, name: str, role: str, tensor: tp.Tensor) -> dict[str, Any]:
    shape = [int(d) for d in tuple(tensor.shape)]
    stride = _contiguous_stride(shape)
    dtype_code = int(tensor.dtype)
    itemsize = int(tensor.dtype.itemsize)
    numel = 1
    for d in shape:
        numel *= d
    return {
        "index": index,
        "name": name,
        "role": role,
        "role_code": 0 if role == "input" else 1,
        "shape": shape,
        "stride": stride,
        "dtype": str(tensor.dtype),
        "dtype_code": dtype_code,
        "itemsize": itemsize,
        "device": "npu",
        "offset": 0,
        "nbytes": numel * itemsize,
    }


def compile_intel_npu_delegate(
    model_or_ep: Any,
    example_inputs: Sequence[Any] | None,
    *,
    arch: str = "auto",
    precision: str | None = None,
    extra_config: Mapping[str, str] | None = None,
) -> dict[str, Any]:
    """AOT-compile a TensorPlay model into a native Intel NPU ELF delegate blob.

    The resulting blob is a raw Level Zero native NPU binary (``\\x7fELF``)
    that executes directly on ``libze_loader.so.1`` in the zero-Python C11
    ``.play`` runtime without OpenVINO installed on the target runtime path.
    """
    try:
        import openvino as ov
    except ImportError as exc:
        raise PlayFormatError(
            "Compiling an Intel NPU .play delegate requires 'openvino' at AOT "
            "compile time (pip install openvino); runtime execution uses pure "
            "Level Zero with zero OpenVINO dependency."
        ) from exc

    from .._trace import export as tp_export
    from ... import onnx as tp_onnx

    # Prepare a CPU ExportedProgram and CPU contiguous example inputs.
    if isinstance(model_or_ep, ExportedProgram):
        unlifted = copy.deepcopy(model_or_ep.module())
        if hasattr(unlifted, "to"):
            unlifted = unlifted.to(tp.device("cpu"))
        if example_inputs is None:
            from ...compiler.backends.stax.aot_package import (
                _extract_exported_program_inputs,
            )

            _, _, _, base_inputs = _extract_exported_program_inputs(model_or_ep, None)
        else:
            base_inputs = list(example_inputs)
        cpu_inputs = [
            t.detach().cpu().contiguous() if isinstance(t, tp.Tensor) else t
            for t in base_inputs
        ]
        ep_cpu = tp_export(unlifted, *cpu_inputs)
    else:
        if example_inputs is None:
            raise PlayFormatError(
                "example_inputs are required to compile an Intel NPU .play delegate"
            )
        if isinstance(model_or_ep, tp.nn.Module):
            cloned = copy.deepcopy(model_or_ep).to(tp.device("cpu")).eval()
        else:
            cloned = model_or_ep
        cpu_inputs = [
            t.detach().cpu().contiguous() if isinstance(t, tp.Tensor) else t
            for t in example_inputs
        ]
        ep_cpu = tp_export(cloned, *cpu_inputs)

    tensor_inputs = [t for t in cpu_inputs if isinstance(t, tp.Tensor)]
    if len(tensor_inputs) != len(cpu_inputs):
        raise PlayFormatError(
            "Intel NPU .play delegate requires all example inputs to be tensors"
        )

    with tp.no_grad():
        ref_out = ep_cpu(*tensor_inputs)
    tensor_outputs, single_output = _flatten_tensors(ref_out)

    core = ov.Core()
    avail_devs = list(core.available_devices)
    if "NPU" not in avail_devs:
        raise PlayFormatError(
            f"Intel NPU device not detected by OpenVINO compiler "
            f"(available_devices={avail_devs}). Ensure intel-level-zero-npu, "
            f"intel-driver-compiler-npu, and /dev/accel/accel0 permissions are configured."
        )

    resolved_arch = arch
    if not resolved_arch or resolved_arch in ("auto", "intel", "intel_npu", "npu"):
        try:
            raw_arch = str(core.get_property("NPU", "DEVICE_ARCHITECTURE"))
        except Exception:
            raw_arch = "intel_npu"
        resolved_arch = _normalize_npu_arch_tag(raw_arch)
    else:
        resolved_arch = _normalize_npu_arch_tag(resolved_arch)

    ov_config: dict[str, str] = {}
    if precision is not None:
        p = precision.lower()
        if p in ("fp32", "f32", "float32"):
            ov_config["INFERENCE_PRECISION_HINT"] = "f32"
        elif p in ("fp16", "f16", "float16"):
            ov_config["INFERENCE_PRECISION_HINT"] = "f16"
        else:
            ov_config["INFERENCE_PRECISION_HINT"] = precision
    if extra_config:
        ov_config.update({str(k): str(v) for k, v in extra_config.items()})

    with tempfile.TemporaryDirectory(prefix="tp_play_intel_npu_") as tmpdir:
        onnx_path = os.path.join(tmpdir, "model.onnx")
        tp_onnx.export(ep_cpu, f=onnx_path, do_constant_folding=True)
        ov_model = core.read_model(onnx_path)
        compiled = core.compile_model(ov_model, "NPU", config=ov_config)
        buf = io.BytesIO()
        compiled.export_model(buf)
        blob_bytes = buf.getvalue()

    if len(blob_bytes) < 4 or blob_bytes[:4] != b"\x7fELF":
        raise PlayFormatError(
            f"Intel NPU compiler did not produce a native ELF graph blob "
            f"(size={len(blob_bytes)}, magic={blob_bytes[:4]!r})"
        )

    slots: list[dict[str, Any]] = []
    idx = 0
    for i, t in enumerate(tensor_inputs):
        slots.append(_slot_dict(idx, f"input_{i}", "input", t))
        idx += 1
    for i, t in enumerate(tensor_outputs):
        slots.append(_slot_dict(idx, f"output_{i}", "output", t))
        idx += 1

    metadata = {
        "format": "tensorplay-play-delegate-v1",
        "version": 1,
        "delegate": "intel_npu",
        "device_type": "npu",
        "arch": resolved_arch,
        "single_output": single_output,
        "slots": slots,
        "sizevars": [],
    }
    metadata_bytes = json.dumps(metadata, sort_keys=True, separators=(",", ":")).encode("utf-8")

    return {
        "delegate": "intel_npu",
        "device_type": "npu",
        "arch": resolved_arch,
        "abi": f"{platform.system().lower() or 'linux'}-{platform.machine().lower() or 'x86_64'}",
        "blob_bytes": blob_bytes,
        "metadata_bytes": metadata_bytes,
        "single_output": single_output,
    }


class CPlayDelegateRunner:
    """Executes a ``.play`` hardware delegate target via ``libp10``'s C11 API."""

    def __init__(
        self,
        *,
        path: str | None = None,
        raw_bytes: bytes | None = None,
        model_name: str = "model",
        device_index: int = 0,
        verify_crc32: bool = True,
        single_output: bool = True,
        delegate_name: str = "intel_npu",
    ) -> None:
        lib = _load_libp10()
        if lib is None:
            raise PlayFormatError(
                "libp10 with C11 .play delegate symbols (tp_play_probe_delegate) "
                "was not found; rebuild p10 to enable native NPU delegate execution."
            )
        self._lib = lib
        self._handle = ctypes.c_void_p(0)
        self._single_output = bool(single_output)
        self.delegate_name = str(delegate_name)
        self.device = tp.device("cpu")

        opts = _TPPlayOpenOptions()
        opts.struct_size = ctypes.sizeof(_TPPlayOpenOptions)
        opts.model_name = model_name.encode("utf-8") if model_name else None
        opts.device_preference = _TP_PLAY_DEVICE_NPU
        opts.device_index = int(device_index)
        opts.verify_crc32 = 1 if verify_crc32 else 0

        if path is not None:
            rc = lib.tp_play_open(
                os.fsencode(path),
                ctypes.byref(opts),
                ctypes.byref(self._handle),
            )
        elif raw_bytes is not None:
            buf = ctypes.create_string_buffer(raw_bytes, len(raw_bytes))
            rc = lib.tp_play_open_from_memory(
                ctypes.cast(buf, ctypes.c_void_p),
                len(raw_bytes),
                ctypes.byref(opts),
                ctypes.byref(self._handle),
            )
        else:
            raise PlayFormatError("CPlayDelegateRunner requires either path or raw_bytes")

        if rc != _TP_PLAY_OK or not self._handle.value:
            err = lib.tp_play_last_error()
            msg = err.decode("utf-8", errors="replace") if err else f"status={rc}"
            raise PlayFormatError(f"tp_play_open(NPU delegate) failed: {msg}")

        info = _TPPlayInfo()
        if lib.tp_play_get_info(self._handle, ctypes.byref(info)) != _TP_PLAY_OK:
            self.close()
            raise PlayFormatError("tp_play_get_info failed on delegate handle")

        self._info = info
        self._zero_copy_external_mmap = bool(info.zero_copy_mmap)
        self.target_id = info.target_id.decode("utf-8", errors="replace")

        self._input_slots: list[tuple[tuple[int, ...], tp.dtype, int]] = []
        for i in range(info.num_inputs):
            s = _TPPlaySlotInfo()
            if lib.tp_play_get_input_slot(self._handle, i, ctypes.byref(s)) != _TP_PLAY_OK:
                self.close()
                raise PlayFormatError(f"tp_play_get_input_slot({i}) failed")
            shape = tuple(int(s.sizes[d]) for d in range(s.dim))
            self._input_slots.append((shape, tp.dtype(int(s.dtype)), int(s.nbytes)))

        self._output_slots: list[tuple[tuple[int, ...], tp.dtype, int]] = []
        for i in range(info.num_outputs):
            s = _TPPlaySlotInfo()
            if lib.tp_play_get_output_slot(self._handle, i, ctypes.byref(s)) != _TP_PLAY_OK:
                self.close()
                raise PlayFormatError(f"tp_play_get_output_slot({i}) failed")
            shape = tuple(int(s.sizes[d]) for d in range(s.dim))
            self._output_slots.append((shape, tp.dtype(int(s.dtype)), int(s.nbytes)))

    def run(
        self,
        inputs: Sequence[Any],
        *,
        outputs: Sequence[Any] | None = None,
        sizevars: dict[str, int] | None = None,
    ) -> Any:
        if not self._handle.value:
            raise PlayFormatError("CPlayDelegateRunner has been closed")
        if len(inputs) != len(self._input_slots):
            raise ValueError(
                f"expected {len(self._input_slots)} input(s), got {len(inputs)}"
            )

        in_tensors: list[tp.Tensor] = []
        in_ptrs_arr = (ctypes.c_void_p * max(1, len(self._input_slots)))()
        for idx, (val, (exp_shape, exp_dtype, exp_nbytes)) in enumerate(
            zip(inputs, self._input_slots)
        ):
            if not isinstance(val, tp.Tensor):
                raise TypeError(f"input {idx} must be a Tensor, got {type(val).__name__}")
            t = val.detach()
            if t.device.type != "cpu":
                t = t.cpu()
            if t.dtype != exp_dtype:
                t = t.to(exp_dtype)
            if not t.is_contiguous():
                t = t.contiguous()
            if tuple(int(d) for d in t.shape) != exp_shape:
                raise ValueError(
                    f"input {idx} shape mismatch: expected {exp_shape}, got {tuple(t.shape)}"
                )
            in_tensors.append(t)
            in_ptrs_arr[idx] = ctypes.c_void_p(int(t.data_ptr()))

        out_tensors: list[tp.Tensor] = []
        out_ptrs_arr = (ctypes.c_void_p * max(1, len(self._output_slots)))()
        if outputs is not None:
            if len(outputs) != len(self._output_slots):
                raise ValueError(
                    f"expected {len(self._output_slots)} output buffer(s), got {len(outputs)}"
                )
            for idx, (buf_t, (exp_shape, exp_dtype, _)) in enumerate(
                zip(outputs, self._output_slots)
            ):
                if not isinstance(buf_t, tp.Tensor) or buf_t.device.type != "cpu" or not buf_t.is_contiguous():
                    raise ValueError(f"output buffer {idx} must be a contiguous CPU Tensor")
                if tuple(int(d) for d in buf_t.shape) != exp_shape or buf_t.dtype != exp_dtype:
                    raise ValueError(
                        f"output buffer {idx} mismatch: expected {(exp_shape, exp_dtype)}, "
                        f"got {(tuple(buf_t.shape), buf_t.dtype)}"
                    )
                out_tensors.append(buf_t)
                out_ptrs_arr[idx] = ctypes.c_void_p(int(buf_t.data_ptr()))
        else:
            for idx, (exp_shape, exp_dtype, _) in enumerate(self._output_slots):
                out_t = tp.empty(exp_shape, dtype=exp_dtype, device="cpu")
                out_tensors.append(out_t)
                out_ptrs_arr[idx] = ctypes.c_void_p(int(out_t.data_ptr()))

        rc = self._lib.tp_play_run(
            self._handle,
            in_ptrs_arr,
            out_ptrs_arr,
            None,
            None,
        )
        if rc != _TP_PLAY_OK:
            err = self._lib.tp_play_last_error()
            msg = err.decode("utf-8", errors="replace") if err else f"status={rc}"
            raise PlayFormatError(f"tp_play_run(NPU delegate) failed: {msg}")

        if self._single_output and len(out_tensors) == 1:
            return out_tensors[0]
        return tuple(out_tensors)

    def __call__(self, *args: Any) -> Any:
        return self.run(args)

    def close(self) -> None:
        if getattr(self, "_handle", None) and self._handle.value:
            self._lib.tp_play_close(self._handle)
            self._handle = ctypes.c_void_p(0)

    def __del__(self) -> None:
        try:
            self.close()
        except Exception:
            pass


__all__ = [
    "CPlayDelegateRunner",
    "compile_intel_npu_delegate",
    "probe_intel_npu",
    "probe_play_delegate",
]
