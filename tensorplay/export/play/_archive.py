"""High-level builder, inspector, fat-binary dispatcher, and zero-copy runner for ``.play``."""

from __future__ import annotations

import copy
import ctypes
import datetime
import hashlib
import io
import json
import os
import platform
import shutil
import tempfile
import weakref
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Mapping, Sequence

import tensorplay as tp

from ..exported_program import ExportedProgram
from ._container import PlayFormatError, PlayReader, PlayWriter, is_play_file
from ._npu_delegate import (
    CPlayDelegateRunner,
    compile_intel_npu_delegate,
    probe_play_delegate,
)
from .constants import (
    DEFAULT_BLOB_ALIGNMENT,
    DEFAULT_MODEL_NAME,
    DEFAULT_PAGE_ALIGNMENT,
    FLAG_FAT_BINARY,
    FLAG_HAS_EXTERNAL_SHARDS,
    PLAY_EXTENSION,
    WeightType,
)


def _utc_now_iso() -> str:
    return datetime.datetime.now(datetime.timezone.utc).isoformat()


def _producer_string() -> str:
    try:
        from ...version import __version__

        return f"tensorplay {__version__}"
    except Exception:
        return "tensorplay"


def _host_abi() -> str:
    sys_name = platform.system().lower() or "linux"
    arch = platform.machine().lower() or "x86_64"
    return f"{sys_name}-{arch}"


def _cuda_arch_tag(device_index: int = 0) -> str:
    try:
        major, minor = tp.cuda.get_device_capability(device_index)
        return f"sm{int(major)}{int(minor)}"
    except Exception:
        return "cuda"


def _sha256_file(path: str | os.PathLike[str]) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fp:
        while True:
            chunk = fp.read(1 << 20)
            if not chunk:
                break
            h.update(chunk)
    return h.hexdigest()


# ---------------------------------------------------------------------------
# Zero-pickle tensor & sample codecs
# ---------------------------------------------------------------------------


def _is_quantized_tensor(tensor: Any) -> bool:
    probe = getattr(tensor, "is_quantized", None)
    if probe is None:
        return False
    return bool(probe() if callable(probe) else probe)


def _quantized_dtype_name(dtype: Any) -> str:
    for name in ("qint8", "quint8", "qint32", "quint2x4", "quint4x2", "quint1x8"):
        if getattr(tp, name, None) == dtype:
            return name
    raise PlayFormatError(
        f"unsupported quantized dtype in .play archive: {dtype!r}"
    )


def _quantized_scheme_name(scheme: Any) -> str:
    if scheme == tp.per_tensor_affine:
        return "per_tensor_affine"
    if scheme == getattr(tp, "per_tensor_symmetric", None):
        return "per_tensor_symmetric"
    if scheme == tp.per_channel_affine:
        return "per_channel_affine"
    if scheme == getattr(tp, "per_channel_affine_float_qparams", None):
        return "per_channel_affine_float_qparams"
    if scheme == getattr(tp, "per_channel_symmetric", None):
        return "per_channel_symmetric"
    raise PlayFormatError(
        f"unsupported quantization scheme in .play archive: {scheme!r}"
    )


def _encode_quantized_tensor_record(
    writer: PlayWriter,
    tensor: tp.Tensor,
    *,
    role: str = "tensor",
    media_type: str = "tensor/raw",
) -> dict[str, Any]:
    from ...serialization.archive import (
        _contiguous_stride,
        _device_string_of,
        _dtype_name_of,
        _tensor_bytes,
    )

    payload = tensor.detach()
    qdtype_name = _quantized_dtype_name(payload.dtype)
    scheme_name = _quantized_scheme_name(payload.qscheme())
    shape = [int(d) for d in tuple(payload.shape)]
    packed = qdtype_name in ("quint2x4", "quint4x2", "quint1x8")

    if packed:
        codes = tp.empty((0,), dtype=tp.uint8, device=payload.device)
        codes.set_(
            payload.untyped_storage(),
            0,
            (payload.untyped_storage().nbytes(),),
            (1,),
        )
        codes_cpu = codes.detach().cpu().contiguous()
        raw = _tensor_bytes(codes_cpu)
        int_dtype_name = "uint8"
        stride = [int(s) for s in tuple(payload.stride())]
        storage_offset = int(payload.storage_offset())
    else:
        int_t = payload.int_repr().detach().cpu().contiguous()
        raw = _tensor_bytes(int_t)
        int_dtype_name = _dtype_name_of(int_t)
        stride = _contiguous_stride(shape)
        storage_offset = 0

    digest = writer.add_blob(
        raw, media_type=media_type, alignment=DEFAULT_PAGE_ALIGNMENT
    )
    record: dict[str, Any] = {
        "kind": "tensor",
        "blob": digest,
        "byte_offset": 0,
        "nbytes": len(raw),
        "dtype": qdtype_name,
        "int_dtype": int_dtype_name,
        "shape": shape,
        "stride": stride,
        "role": role,
        "device_hint": _device_string_of(payload),
        "requires_grad": bool(getattr(tensor, "requires_grad", False)),
        "is_quantized": True,
        "qscheme": scheme_name,
    }
    if packed:
        record["packed_affine"] = True
        record["storage_offset"] = storage_offset

    if scheme_name in ("per_tensor_affine", "per_tensor_symmetric"):
        record["q_scale"] = float(payload.q_scale())
        record["q_zero_point"] = int(payload.q_zero_point())
    else:
        scales_t = payload.q_per_channel_scales().detach().cpu().contiguous()
        zps_t = payload.q_per_channel_zero_points().detach().cpu().contiguous()
        record["q_per_channel_scales"] = _encode_tensor_record(
            writer, scales_t, role="qparams", media_type="tensor/qparams"
        )
        record["q_per_channel_zero_points"] = _encode_tensor_record(
            writer, zps_t, role="qparams", media_type="tensor/qparams"
        )
        record["q_per_channel_axis"] = int(payload.q_per_channel_axis())
    return record


def _decode_quantized_tensor_record(
    reader: PlayReader,
    record: Mapping[str, Any],
    *,
    target_device: tp.Device | None = None,
    verify: bool = False,
) -> tp.Tensor:
    from ...serialization.archive import _tp_dtype

    qdtype_name = str(record["dtype"])
    int_dtype_name = str(record["int_dtype"])
    shape = tuple(int(d) for d in record["shape"])
    stride = tuple(int(s) for s in record["stride"])
    nbytes = int(record["nbytes"])
    qscheme = str(record["qscheme"])

    if record.get("packed_affine"):
        codes = tp.empty((nbytes,), dtype=tp.uint8, device="cpu")
        if nbytes > 0:
            view = reader.blob_view(str(record["blob"]), verify=verify)
            byte_offset = int(record.get("byte_offset", 0))
            slice_bytes = bytes(view[byte_offset : byte_offset + nbytes])
            ctypes.memmove(codes.data_ptr(), slice_bytes, nbytes)
        qdtype = getattr(tp, qdtype_name, None)
        if qdtype is None:
            raise PlayFormatError(
                f"unsupported packed quantized dtype in .play archive: {qdtype_name!r}"
            )
        if qscheme in ("per_tensor_affine", "per_tensor_symmetric"):
            cpu_t = tp._C._empty_affine_quantized(
                list(shape),
                dtype=qdtype,
                device="cpu",
                scale=float(record["q_scale"]),
                zero_point=int(record["q_zero_point"]),
            )
        elif qscheme in (
            "per_channel_affine",
            "per_channel_affine_float_qparams",
            "per_channel_symmetric",
        ):
            scales = _decode_tensor_record(
                reader,
                record["q_per_channel_scales"],
                target_device=tp.device("cpu"),
                verify=verify,
            )
            zps = _decode_tensor_record(
                reader,
                record["q_per_channel_zero_points"],
                target_device=tp.device("cpu"),
                verify=verify,
            )
            if qscheme == "per_channel_affine_float_qparams":
                scales = scales.to(tp.float32)
                zps = zps.to(tp.float32)
            else:
                scales = scales.to(tp.float64)
                zps = zps.to(tp.int64)
            axis = int(record["q_per_channel_axis"])
            cpu_t = tp._C._empty_per_channel_affine_quantized(
                list(shape),
                scales=scales,
                zero_points=zps,
                axis=axis,
                dtype=qdtype,
                device="cpu",
            )
        else:
            raise PlayFormatError(
                f"unsupported packed quantization scheme in .play archive: {qscheme!r}"
            )
        storage_offset = int(record.get("storage_offset", 0))
        cpu_t.set_(codes.untyped_storage(), storage_offset, shape, stride)
    else:
        int_dtype = _tp_dtype(int_dtype_name)
        codes = tp.empty_strided(shape, stride, dtype=int_dtype, device="cpu")
        if nbytes > 0:
            view = reader.blob_view(str(record["blob"]), verify=verify)
            byte_offset = int(record.get("byte_offset", 0))
            slice_bytes = bytes(view[byte_offset : byte_offset + nbytes])
            ctypes.memmove(codes.data_ptr(), slice_bytes, nbytes)
        if qscheme in ("per_tensor_affine", "per_tensor_symmetric"):
            cpu_t = tp._C._make_per_tensor_quantized_tensor(
                codes, float(record["q_scale"]), int(record["q_zero_point"])
            )
        elif qscheme in (
            "per_channel_affine",
            "per_channel_affine_float_qparams",
            "per_channel_symmetric",
        ):
            scales = _decode_tensor_record(
                reader,
                record["q_per_channel_scales"],
                target_device=tp.device("cpu"),
                verify=verify,
            )
            zps = _decode_tensor_record(
                reader,
                record["q_per_channel_zero_points"],
                target_device=tp.device("cpu"),
                verify=verify,
            )
            axis = int(record["q_per_channel_axis"])
            floating = (
                qscheme == "per_channel_affine_float_qparams"
                or zps.is_floating_point()
            )
            scales = scales.to(tp.float32 if floating else tp.float64)
            zps = zps.to(tp.float32 if floating else tp.int64)
            cpu_t = tp._C._make_per_channel_quantized_tensor(
                codes, scales, zps, axis
            )
        else:
            raise PlayFormatError(
                f"unsupported quantization scheme in .play archive: {qscheme!r}"
            )

    tensor = cpu_t
    if target_device is not None and target_device.type != "cpu":
        tensor = cpu_t.to(target_device)
    elif target_device is None:
        hint = str(record.get("device_hint", "cpu"))
        if hint.startswith("cuda") and tp.cuda.is_available():
            tensor = cpu_t.to(tp.device(hint))
    return tensor


def _encode_tensor_record(
    writer: PlayWriter,
    tensor: tp.Tensor,
    *,
    role: str = "tensor",
    media_type: str = "tensor/raw",
) -> dict[str, Any]:
    if _is_quantized_tensor(tensor):
        return _encode_quantized_tensor_record(
            writer, tensor, role=role, media_type=media_type
        )
    from ...serialization.archive import (
        _contiguous_stride,
        _device_string_of,
        _dtype_name_of,
        _tensor_bytes,
    )

    payload = tensor.detach()
    raw = _tensor_bytes(payload)
    digest = writer.add_blob(
        raw, media_type=media_type, alignment=DEFAULT_PAGE_ALIGNMENT
    )
    shape = [int(d) for d in tuple(payload.shape)]
    stride = _contiguous_stride(shape)
    return {
        "kind": "tensor",
        "blob": digest,
        "byte_offset": 0,
        "nbytes": len(raw),
        "dtype": _dtype_name_of(payload),
        "shape": shape,
        "stride": stride,
        "role": role,
        "device_hint": _device_string_of(payload),
        "requires_grad": bool(getattr(tensor, "requires_grad", False)),
    }


def _decode_tensor_record(
    reader: PlayReader,
    record: Mapping[str, Any],
    *,
    target_device: tp.Device | None = None,
    verify: bool = False,
) -> tp.Tensor:
    if record.get("is_quantized"):
        return _decode_quantized_tensor_record(
            reader, record, target_device=target_device, verify=verify
        )
    from ...serialization.archive import _ITEMSIZE, _tp_dtype

    dtype_name = str(record["dtype"])
    shape = tuple(int(d) for d in record["shape"])
    stride = tuple(int(s) for s in record["stride"])
    nbytes = int(record["nbytes"])
    dtype = _tp_dtype(dtype_name)

    cpu_t = tp.empty_strided(shape, stride, dtype=dtype, device="cpu")
    if nbytes > 0:
        view = reader.blob_view(str(record["blob"]), verify=verify)
        byte_offset = int(record.get("byte_offset", 0))
        slice_bytes = bytes(view[byte_offset : byte_offset + nbytes])
        ctypes.memmove(cpu_t.data_ptr(), slice_bytes, nbytes)

    tensor = cpu_t
    if target_device is not None and target_device.type != "cpu":
        tensor = cpu_t.to(target_device)
    elif target_device is None:
        hint = str(record.get("device_hint", "cpu"))
        if hint.startswith("cuda") and tp.cuda.is_available():
            tensor = cpu_t.to(tp.device(hint))

    if record.get("role") == "parameter":
        tensor = tp.nn.Parameter(tensor, requires_grad=bool(record.get("requires_grad", False)))
    elif record.get("requires_grad"):
        tensor.requires_grad_(True)
    return tensor


def _encode_sample_value(writer: PlayWriter, value: Any) -> Any:
    if isinstance(value, tp.Tensor):
        return _encode_tensor_record(
            writer, value, role="sample", media_type="tensor/sample"
        )
    if isinstance(value, (bool, int, float, str)) or value is None:
        return {"kind": "literal", "value": value}
    if isinstance(value, dict):
        return {
            "kind": "dict",
            "items": {str(k): _encode_sample_value(writer, v) for k, v in value.items()},
        }
    if isinstance(value, tuple):
        return {
            "kind": "tuple",
            "items": [_encode_sample_value(writer, v) for v in value],
        }
    if isinstance(value, list):
        return {
            "kind": "list",
            "items": [_encode_sample_value(writer, v) for v in value],
        }
    raise PlayFormatError(
        f".play zero-pickle format cannot encode sample input of type {type(value).__name__}"
    )


def _decode_sample_value(
    reader: PlayReader,
    encoded: Any,
    *,
    target_device: tp.Device | None = None,
    verify: bool = False,
) -> Any:
    if not isinstance(encoded, Mapping):
        return encoded
    kind = encoded.get("kind")
    if kind == "tensor":
        return _decode_tensor_record(
            reader, encoded, target_device=target_device, verify=verify
        )
    if kind == "literal":
        return encoded.get("value")
    if kind == "dict":
        return {
            k: _decode_sample_value(
                reader, v, target_device=target_device, verify=verify
            )
            for k, v in encoded.get("items", {}).items()
        }
    if kind == "tuple":
        return tuple(
            _decode_sample_value(
                reader, v, target_device=target_device, verify=verify
            )
            for v in encoded.get("items", ())
        )
    if kind == "list":
        return [
            _decode_sample_value(
                reader, v, target_device=target_device, verify=verify
            )
            for v in encoded.get("items", ())
        ]
    return encoded


# ---------------------------------------------------------------------------
# Manifest inspection view
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class PlayManifest:
    """Zero-weight summary read in O(1) from a ``.play`` file's header + TOC."""

    format: str
    version: int
    producer: str
    created_utc: str
    total_file_size: int
    page_alignment: int
    flags: int
    blob_count: int
    dedup_saved_bytes: int
    models: dict[str, dict[str, Any]]
    external_shards: dict[str, dict[str, Any]]
    extra: dict[str, Any]
    verified: bool = False

    def model_names(self) -> list[str]:
        return list(self.models.keys())

    def targets(self, model_name: str = DEFAULT_MODEL_NAME) -> list[dict[str, Any]]:
        entry = self.models.get(model_name)
        if entry is None:
            return []
        return list(entry.get("targets", ()))

    def has_ir(self, model_name: str = DEFAULT_MODEL_NAME) -> bool:
        entry = self.models.get(model_name)
        return bool(entry and entry.get("ir_blob"))


def inspect_play(source: Any, *, verify: bool = False) -> PlayManifest:
    """Inspect a ``.play`` executable in O(1) without loading weights or shared libraries."""

    with PlayReader(source) as reader:
        if verify:
            reader.verify_all_blobs()
            # Also verify any external .mega shards if path-backed.
            base_dir = os.path.dirname(os.path.abspath(reader.path)) if reader.path else None
            for shard_id, shard in reader.manifest.get("external_shards", {}).items():
                expected_hash = shard.get("sha256")
                if expected_hash and base_dir is not None:
                    shard_path = os.path.join(base_dir, shard["path"])
                    if not os.path.isfile(shard_path):
                        raise PlayFormatError(
                            f"external shard {shard_id!r} missing at {shard_path!r}"
                        )
                    actual_hash = _sha256_file(shard_path)
                    if actual_hash != expected_hash:
                        raise PlayFormatError(
                            f"external shard {shard_id!r} SHA-256 mismatch"
                        )
        m = reader.manifest
        stats = m.get("stats", {})
        return PlayManifest(
            format=str(m["format"]),
            version=int(m["version"]),
            producer=str(m.get("producer", "")),
            created_utc=str(m.get("created_utc", "")),
            total_file_size=int(reader.header.total_file_size),
            page_alignment=int(reader.header.page_alignment),
            flags=int(reader.header.flags),
            blob_count=int(stats.get("blob_count", len(m.get("blobs", {})))),
            dedup_saved_bytes=int(stats.get("dedup_saved_bytes", 0)),
            models=dict(m.get("models", {})),
            external_shards=dict(m.get("external_shards", {})),
            extra=dict(m.get("extra", {})),
            verified=bool(verify),
        )


# ---------------------------------------------------------------------------
# Building / compiling .play archives
# ---------------------------------------------------------------------------


def _clone_model_and_inputs_for_device(
    fn_or_ep: Any,
    example_inputs: Sequence[Any] | None,
    device_type: str,
) -> tuple[Any, list[Any]]:
    """Prepare a (callable_or_ep, inputs) pair residing on ``device_type``."""

    target_dev = tp.device("cuda", 0) if device_type == "cuda" else tp.device("cpu")

    if isinstance(fn_or_ep, ExportedProgram):
        # Unlift into a fresh module, move weights/inputs to target_dev, and re-export.
        unlifted = copy.deepcopy(fn_or_ep.module())
        if hasattr(unlifted, "to"):
            unlifted = unlifted.to(target_dev)
        if example_inputs is None:
            from ...compiler.backends.stax.aot_package import (
                _extract_exported_program_inputs,
            )

            _, _, _, base_inputs = _extract_exported_program_inputs(fn_or_ep, None)
        else:
            base_inputs = list(example_inputs)
        moved_inputs = [
            t.detach().to(target_dev) if isinstance(t, tp.Tensor) else t
            for t in base_inputs
        ]
        from .._trace import export as tp_export

        ep_target = tp_export(unlifted, *moved_inputs)
        return ep_target, moved_inputs

    if isinstance(fn_or_ep, tp.nn.Module):
        cloned = copy.deepcopy(fn_or_ep).to(target_dev)
        moved_inputs = [
            t.detach().to(target_dev) if isinstance(t, tp.Tensor) else t
            for t in (example_inputs or ())
        ]
        return cloned, moved_inputs

    moved_inputs = [
        t.detach().to(target_dev) if isinstance(t, tp.Tensor) else t
        for t in (example_inputs or ())
    ]
    return fn_or_ep, moved_inputs


def _ingest_aot_dir_as_target(
    writer: PlayWriter,
    aot_dir: str,
    *,
    device_type: str,
    arch: str,
    external_weights: bool,
) -> dict[str, Any]:
    """Pack one compiled AOT package directory into ``writer`` as a fat-binary target."""

    meta_path = os.path.join(aot_dir, "metadata.json")
    so_path = os.path.join(aot_dir, "model.so")
    weights_path = os.path.join(aot_dir, "weights.bin")
    kernels_dir = os.path.join(aot_dir, "kernels")

    with open(meta_path, "rb") as fp:
        meta_bytes = fp.read()
    meta_json = json.loads(meta_bytes.decode("utf-8"))

    entry_so_digest = writer.add_file(
        so_path,
        media_type="application/x-sharedlib",
        alignment=DEFAULT_PAGE_ALIGNMENT,
    )
    metadata_digest = writer.add_blob(
        meta_bytes,
        media_type="application/json",
        alignment=DEFAULT_BLOB_ALIGNMENT,
    )

    weights_digest: str | None = None
    if not external_weights and os.path.isfile(weights_path):
        weights_digest = writer.add_file(
            weights_path,
            media_type="tensor/weights-bin",
            alignment=DEFAULT_PAGE_ALIGNMENT,
        )

    kernels_map: dict[str, str] = {}
    if os.path.isdir(kernels_dir):
        for fname in sorted(os.listdir(kernels_dir)):
            full = os.path.join(kernels_dir, fname)
            if os.path.isfile(full):
                kernels_map[fname] = writer.add_file(
                    full,
                    media_type="application/x-cubin",
                    alignment=DEFAULT_PAGE_ALIGNMENT,
                )

    return {
        "id": f"{device_type}:{arch}",
        "device_type": device_type,
        "arch": arch,
        "abi": _host_abi(),
        "format": str(meta_json.get("format", "tensorplay-aot-package")),
        "entry_so": entry_so_digest,
        "metadata_blob": metadata_digest,
        "weights_blob": weights_digest,
        "external_weights": bool(external_weights),
        "kernels": kernels_map,
        "constant_fqns": list(meta_json.get("constant_fqns", ())),
        "priority": 100 if device_type == "cuda" else 50,
    }


def _export_state_values(
    program: ExportedProgram,
) -> tuple[dict[str, Any], dict[str, Any], dict[str, WeightType]]:
    """Split program state into parameters, buffers, and lifted constants."""

    signature = program.graph_signature
    root = program.graph_module.root
    state: dict[str, Any] = {}
    roles: dict[str, WeightType] = {}

    def fetch(target: str) -> Any:
        value = root
        for atom in target.split("."):
            value = getattr(value, atom)
        return value

    for target in signature.parameters:
        state[target] = fetch(target)
        roles[target] = WeightType.PARAMETER
    for target in signature.buffers:
        state[target] = fetch(target)
        roles[target] = WeightType.BUFFER
    constants: dict[str, Any] = dict(
        getattr(program.graph_module, "meta", {}).get("constants", {})
    )
    for target in signature.lifted_tensor_constants:
        if target not in constants:
            constants[target] = fetch(target)
    return state, constants, roles


def _embed_exported_program(
    writer: PlayWriter,
    program: ExportedProgram,
    *,
    external_shard_id: str | None = None,
    external_state_keys: set[str] | None = None,
) -> dict[str, Any]:
    """Serialize an ExportedProgram into zero-pickle JSON IR + aligned weight blobs."""

    from ..serde import serialize

    state, constants, roles = _export_state_values(program)
    artifact = serialize(program)
    ir_digest = writer.add_blob(
        artifact.exported_program,
        media_type="application/vnd.tensorplay.ir+json",
        alignment=DEFAULT_BLOB_ALIGNMENT,
    )

    weights_index: dict[str, Any] = {}
    for name, tensor in state.items():
        role_str = "parameter" if roles.get(name) is WeightType.PARAMETER else "buffer"
        if (
            external_shard_id is not None
            and external_state_keys is not None
            and name in external_state_keys
            and isinstance(tensor, tp.Tensor)
        ):
            from ...serialization.archive import (
                _contiguous_stride,
                _device_string_of,
                _dtype_name_of,
            )

            shape = [int(d) for d in tuple(tensor.shape)]
            weights_index[name] = {
                "kind": "external_tensor",
                "external_shard": external_shard_id,
                "key": name,
                "dtype": _dtype_name_of(tensor),
                "shape": shape,
                "stride": _contiguous_stride(shape),
                "role": role_str,
                "device_hint": _device_string_of(tensor),
                "requires_grad": bool(getattr(tensor, "requires_grad", False)),
            }
        elif isinstance(tensor, tp.Tensor):
            weights_index[name] = _encode_tensor_record(
                writer, tensor, role=role_str, media_type="tensor/weight"
            )
        else:
            weights_index[name] = _encode_sample_value(writer, tensor)

    constants_index: dict[str, Any] = {}
    for name, value in constants.items():
        if isinstance(value, tp.Tensor):
            constants_index[name] = _encode_tensor_record(
                writer, value, role="constant", media_type="tensor/constant"
            )
        else:
            constants_index[name] = _encode_sample_value(writer, value)

    sample_inputs = _encode_sample_value(writer, dict(program.example_inputs))
    return {
        "ir_blob": ir_digest,
        "weights": weights_index,
        "constants": constants_index,
        "sample_inputs": sample_inputs,
    }


def save_play(
    exported_program: ExportedProgram | Mapping[str, ExportedProgram],
    dest: Any,
    *,
    extra_files: Mapping[str, Any] | None = None,
    external_weights: bool = False,
) -> Any:
    """Save one or more :class:`ExportedProgram`s into a zero-pickle ``.play`` image."""

    programs = (
        dict(exported_program)
        if isinstance(exported_program, Mapping)
        else {DEFAULT_MODEL_NAME: exported_program}
    )
    for name, ep in programs.items():
        if not isinstance(ep, ExportedProgram):
            raise TypeError(
                f"save_play() expected ExportedProgram for {name!r}, got {type(ep).__name__}"
            )

    external_shards: dict[str, dict[str, Any]] = {}
    flags = 0
    mega_keys_by_model: dict[str, set[str]] = {}

    if external_weights:
        if not isinstance(dest, (str, os.PathLike)):
            raise PlayFormatError(
                "external_weights=True requires a filesystem destination path"
            )
        from ...serialization.mega import save_mega

        dest_path = Path(dest)
        dest_path.parent.mkdir(parents=True, exist_ok=True)
        mega_name = f"{dest_path.stem}.weights.mega"
        mega_path = dest_path.parent / mega_name
        flat_weights: dict[str, tp.Tensor] = {}
        for mname, ep in programs.items():
            mkeys: set[str] = set()
            for k, v in ep.state_dict.items():
                if isinstance(v, tp.Tensor):
                    full_k = k if len(programs) == 1 else f"{mname}::{k}"
                    flat_weights[full_k] = v.detach().cpu().contiguous()
                    mkeys.add(k)
            mega_keys_by_model[mname] = mkeys
        save_mega(str(mega_path), flat_weights)
        external_shards["weights_0"] = {
            "path": mega_name,
            "format": "mega",
            "sha256": _sha256_file(mega_path),
            "size": os.path.getsize(mega_path),
            "namespaced": len(programs) > 1,
        }
        flags |= FLAG_HAS_EXTERNAL_SHARDS

    models_manifest: dict[str, Any] = {}
    with PlayWriter(dest) as writer:
        for mname, ep in programs.items():
            ir_entry = _embed_exported_program(
                writer,
                ep,
                external_shard_id="weights_0" if external_weights else None,
                external_state_keys=mega_keys_by_model.get(mname),
            )
            models_manifest[mname] = {
                "ir_blob": ir_entry["ir_blob"],
                "weights": ir_entry["weights"],
                "constants": ir_entry["constants"],
                "sample_inputs": ir_entry["sample_inputs"],
                "targets": [],
            }
        extra_manifest: dict[str, Any] = {}
        for ename, content in (extra_files or {}).items():
            raw = content if isinstance(content, bytes) else str(content).encode("utf-8")
            extra_manifest[str(ename)] = {
                "blob": writer.add_blob(
                    raw,
                    media_type="application/octet-stream",
                    alignment=DEFAULT_BLOB_ALIGNMENT,
                ),
                "is_text": not isinstance(content, bytes),
            }
        writer.finalize(
            {
                "producer": _producer_string(),
                "created_utc": _utc_now_iso(),
                "models": models_manifest,
                "external_shards": external_shards,
                "extra": extra_manifest,
            },
            flags=flags,
        )
    if hasattr(dest, "seek"):
        dest.seek(0)
    return dest


def _is_npu_target_spec(spec: str) -> bool:
    head = spec.strip().lower().split(":", 1)[0]
    return head in ("npu", "intel_npu", "intel-npu")


def _parse_npu_target_spec(spec: str) -> tuple[str, str, str | None]:
    """Parse ``npu`` / ``intel_npu`` / ``intel_npu:fp16`` / ``npu:npu3720`` specs."""
    parts = [p.strip().lower() for p in spec.strip().split(":") if p.strip()]
    delegate = "intel_npu"
    arch = "auto"
    precision: str | None = None
    for part in parts[1:]:
        if part in ("fp16", "f16", "float16", "fp32", "f32", "float32"):
            precision = part
        elif part in ("intel", "intel_npu", "intel-npu"):
            delegate = "intel_npu"
        else:
            arch = part
    return delegate, arch, precision


def compile_play(
    model_or_ep: Any,
    example_inputs: Sequence[Any] | None = None,
    dest: Any = None,
    *,
    model_name: str = DEFAULT_MODEL_NAME,
    targets: str | Sequence[str] = "auto",
    include_ir: bool = True,
    external_weights: bool = False,
    options: Mapping[str, bool] | None = None,
    extra_files: Mapping[str, Any] | None = None,
) -> Any:
    """Compile a model into a next-gen ``.play`` universal executable image.

    Supports single-target compilation (``targets="auto"``) and multi-hardware
    universal fat-binaries (e.g. ``targets=("cuda", "cpu")``), optional
    portable Graph IR fallback (``include_ir=True``), content-addressed SHA-256
    deduplication, and optional external ``.mega`` weight sharding.
    """

    from ...compiler.backends.stax.aot_package import build_package
    from .._trace import export as tp_export

    if dest is None:
        fd, dest = tempfile.mkstemp(prefix="tp_model_", suffix=PLAY_EXTENSION)
        os.close(fd)

    # Determine target list
    if isinstance(targets, str):
        if targets == "auto":
            dev_type = "cpu"
            for val in (example_inputs or ()):
                if isinstance(val, tp.Tensor) and val.device.type == "cuda":
                    dev_type = "cuda"
                    break
            if dev_type == "cpu" and isinstance(model_or_ep, ExportedProgram):
                for v in model_or_ep.state_dict.values():
                    if isinstance(v, tp.Tensor) and v.device.type == "cuda":
                        dev_type = "cuda"
                        break
            target_list = [dev_type]
        else:
            target_list = [targets]
    else:
        target_list = [str(t).lower() for t in targets]

    if not target_list:
        raise ValueError("targets must specify at least one target device")

    # Build a canonical ExportedProgram when requested or needed for external weights
    canonical_ep: ExportedProgram | None = None
    if isinstance(model_or_ep, ExportedProgram):
        canonical_ep = model_or_ep
    elif (include_ir or external_weights) and example_inputs is not None:
        try:
            canonical_ep = tp_export(model_or_ep, *example_inputs)
        except Exception:
            canonical_ep = None

    external_shards: dict[str, dict[str, Any]] = {}
    external_state_keys: set[str] = set()
    flags = 0

    if external_weights:
        if not isinstance(dest, (str, os.PathLike)):
            raise PlayFormatError(
                "external_weights=True requires a filesystem destination path"
            )
        if canonical_ep is None:
            raise PlayFormatError(
                "external_weights=True requires an ExportedProgram or exportable Module"
            )
        from ...serialization.mega import save_mega

        dest_path = Path(dest)
        dest_path.parent.mkdir(parents=True, exist_ok=True)
        mega_name = f"{dest_path.stem}.weights.mega"
        mega_path = dest_path.parent / mega_name
        flat_weights = {
            k: v.detach().cpu().contiguous()
            for k, v in canonical_ep.state_dict.items()
            if isinstance(v, tp.Tensor)
        }
        external_state_keys = set(flat_weights.keys())
        save_mega(str(mega_path), flat_weights)
        external_shards["weights_0"] = {
            "path": mega_name,
            "format": "mega",
            "sha256": _sha256_file(mega_path),
            "size": os.path.getsize(mega_path),
            "namespaced": False,
        }
        flags |= FLAG_HAS_EXTERNAL_SHARDS

    if len(target_list) > 1:
        flags |= FLAG_FAT_BINARY

    target_entries: list[dict[str, Any]] = []
    with PlayWriter(dest) as writer:
        for dev_spec in target_list:
            if _is_npu_target_spec(dev_spec):
                delegate_name, arch_hint, precision_hint = _parse_npu_target_spec(
                    dev_spec
                )
                compiled_del = compile_intel_npu_delegate(
                    model_or_ep,
                    example_inputs,
                    arch=arch_hint,
                    precision=precision_hint,
                )
                blob_digest = writer.add_blob(
                    compiled_del["blob_bytes"],
                    media_type="application/x-tensorplay-delegate-bin",
                    alignment=DEFAULT_PAGE_ALIGNMENT,
                )
                meta_digest = writer.add_blob(
                    compiled_del["metadata_bytes"],
                    media_type="application/json",
                    alignment=DEFAULT_BLOB_ALIGNMENT,
                )
                target_entries.append(
                    {
                        "id": f"npu:{delegate_name}:{compiled_del['arch']}",
                        "device_type": "npu",
                        "delegate": delegate_name,
                        "arch": compiled_del["arch"],
                        "abi": compiled_del["abi"],
                        "format": "tensorplay-play-delegate-v1",
                        "delegate_blob": blob_digest,
                        "metadata_blob": meta_digest,
                        "weights_blob": None,
                        "external_weights": False,
                        "single_output": bool(compiled_del["single_output"]),
                        "kernels": {},
                        "constant_fqns": [],
                        "priority": 80,
                    }
                )
                continue

            dev_type = dev_spec.split(":", 1)[0]
            if dev_type == "cuda" and not tp.cuda.is_available():
                raise PlayFormatError(
                    "cannot compile CUDA target for .play: CUDA is not available"
                )
            arch = (
                _cuda_arch_tag(0)
                if dev_type == "cuda"
                else (platform.machine().lower() or "x86_64")
            )
            if len(target_list) == 1:
                t_fn, t_inputs = model_or_ep, example_inputs
            else:
                t_fn, t_inputs = _clone_model_and_inputs_for_device(
                    model_or_ep, example_inputs, dev_type
                )
            with tempfile.TemporaryDirectory(prefix=f"tp_play_{dev_type}_") as staging:
                build_package(
                    t_fn,
                    t_inputs,
                    staging,
                    options=dict(options) if options else None,
                    overwrite=True,
                )
                target_entries.append(
                    _ingest_aot_dir_as_target(
                        writer,
                        staging,
                        device_type=dev_type,
                        arch=arch,
                        external_weights=external_weights,
                    )
                )

        model_entry: dict[str, Any] = {
            "targets": target_entries,
            "external_shard": "weights_0" if external_weights else None,
        }
        if include_ir and canonical_ep is not None:
            ir_entry = _embed_exported_program(
                writer,
                canonical_ep,
                external_shard_id="weights_0" if external_weights else None,
                external_state_keys=external_state_keys if external_weights else None,
            )
            model_entry.update(ir_entry)

        extra_manifest: dict[str, Any] = {}
        for ename, content in (extra_files or {}).items():
            raw = content if isinstance(content, bytes) else str(content).encode("utf-8")
            extra_manifest[str(ename)] = {
                "blob": writer.add_blob(
                    raw,
                    media_type="application/octet-stream",
                    alignment=DEFAULT_BLOB_ALIGNMENT,
                ),
                "is_text": not isinstance(content, bytes),
            }

        writer.finalize(
            {
                "producer": _producer_string(),
                "created_utc": _utc_now_iso(),
                "models": {model_name: model_entry},
                "external_shards": external_shards,
                "extra": extra_manifest,
            },
            flags=flags,
        )

    if hasattr(dest, "seek"):
        dest.seek(0)
    return dest


# ---------------------------------------------------------------------------
# Loading & hardware-aware fat-binary dispatch
# ---------------------------------------------------------------------------


def _cleanup_runtime_dir(path: str) -> None:
    shutil.rmtree(path, ignore_errors=True)


def _select_target(
    targets: Sequence[Mapping[str, Any]],
    *,
    device: str,
    device_index: int,
) -> Mapping[str, Any] | None:
    """Choose the highest-scoring compatible native target for the current host/GPU."""

    if device == "ir":
        return None

    host_abi = _host_abi()
    has_cuda = tp.cuda.is_available()
    cuda_arch = (
        _cuda_arch_tag(device_index if device_index >= 0 else 0)
        if has_cuda
        else None
    )
    want_type: str | None = None
    want_delegate: str | None = None
    if device != "auto":
        head = device.split(":", 1)[0].lower()
        if head in ("intel_npu", "intel-npu"):
            want_type = "npu"
            want_delegate = "intel_npu"
        else:
            want_type = head

    best: tuple[int, Mapping[str, Any]] | None = None
    for t in targets:
        t_abi = str(t.get("abi", host_abi))
        if t_abi not in (host_abi, "any", ""):
            continue
        t_dev = str(t.get("device_type", "cpu")).lower()
        t_arch = str(t.get("arch", ""))
        t_delegate = str(t.get("delegate", "")).lower()
        if want_type is not None and t_dev != want_type:
            continue
        if want_delegate is not None and t_delegate != want_delegate:
            continue
        if t_dev == "cuda":
            if not has_cuda:
                continue
            # Prefer exact SM match; compatible same-major or earlier SM still works via driver JIT/compat.
            if t_arch != cuda_arch:
                continue
        score = int(t.get("priority", 50))
        if t_dev == "npu" or t_delegate:
            probe = probe_play_delegate(
                t_delegate or "intel_npu",
                device_index=device_index if device_index >= 0 else 0,
            )
            if not probe["available"]:
                continue
            probed_arch = str(probe.get("arch", ""))
            if (
                t_arch
                and t_arch not in ("any", t_delegate)
                and probed_arch
                and t_arch != probed_arch
            ):
                continue
            score += 60 if (t_arch and t_arch == probed_arch) else 40
        elif t_dev == "cuda" and t_arch == cuda_arch:
            score += 100
        elif t_dev == "cpu" and t_arch == (platform.machine().lower() or "x86_64"):
            score += 20
        if best is None or score > best[0]:
            best = (score, t)
    return best[1] if best is not None else None


def _load_external_shard_tensors(
    reader: PlayReader,
    shard_id: str,
    *,
    verify: bool = False,
) -> dict[str, tp.Tensor]:
    from ...serialization.mega import load_mega

    shards = reader.manifest.get("external_shards", {})
    shard = shards.get(shard_id)
    if shard is None:
        raise PlayFormatError(f"external shard {shard_id!r} not found in manifest")
    if reader.path is None:
        raise PlayFormatError(
            "cannot resolve relative external shard from an in-memory .play buffer"
        )
    base_dir = os.path.dirname(os.path.abspath(reader.path))
    shard_path = os.path.join(base_dir, str(shard["path"]))
    if not os.path.isfile(shard_path):
        raise PlayFormatError(
            f"external weight shard missing: {shard_path!r}"
        )
    if verify and shard.get("sha256"):
        actual = _sha256_file(shard_path)
        if actual != shard["sha256"]:
            raise PlayFormatError(
                f"external shard {shard_id!r} failed SHA-256 verification"
            )
    loaded = load_mega(shard_path, map_location="cpu", mmap=True)
    if not isinstance(loaded, Mapping):
        raise PlayFormatError(
            f"expected mapping in external shard {shard_path!r}, got {type(loaded).__name__}"
        )
    return dict(loaded)


def _reconstruct_exported_program(
    reader: PlayReader,
    model_name: str,
    model_entry: Mapping[str, Any],
    *,
    target_device: tp.Device | None = None,
    verify: bool = False,
) -> ExportedProgram:
    from ..serde import deserialize

    ir_bytes = reader.blob_bytes(str(model_entry["ir_blob"]), verify=verify)
    shard_cache: dict[str, dict[str, tp.Tensor]] = {}
    shards_meta = reader.manifest.get("external_shards", {})

    state_dict: dict[str, Any] = {}
    for wname, wmeta in model_entry.get("weights", {}).items():
        if isinstance(wmeta, Mapping) and wmeta.get("kind") == "external_tensor":
            sid = str(wmeta["external_shard"])
            if sid not in shard_cache:
                shard_cache[sid] = _load_external_shard_tensors(
                    reader, sid, verify=verify
                )
            lookup_key = (
                f"{model_name}::{wmeta['key']}"
                if shards_meta.get(sid, {}).get("namespaced")
                else str(wmeta["key"])
            )
            tensor = shard_cache[sid][lookup_key]
            if target_device is not None and target_device.type != "cpu":
                tensor = tensor.to(target_device)
            elif target_device is None:
                hint = str(wmeta.get("device_hint", "cpu"))
                if hint.startswith("cuda") and tp.cuda.is_available():
                    tensor = tensor.to(tp.device(hint))
            if wmeta.get("role") == "parameter":
                tensor = tp.nn.Parameter(
                    tensor, requires_grad=bool(wmeta.get("requires_grad", False))
                )
            state_dict[wname] = tensor
        else:
            state_dict[wname] = _decode_sample_value(
                reader, wmeta, target_device=target_device, verify=verify
            )

    constants = {
        cname: _decode_sample_value(
            reader, cmeta, target_device=target_device, verify=verify
        )
        for cname, cmeta in model_entry.get("constants", {}).items()
    }
    sample_inputs = _decode_sample_value(
        reader,
        model_entry.get("sample_inputs", {}),
        target_device=target_device,
        verify=verify,
    )
    return deserialize(
        ir_bytes,
        state_dict=state_dict,
        constants=constants,
        example_inputs=sample_inputs,
    )


class PlayRunner:
    """Executable model loaded from a ``.play`` universal binary.

    Automatically dispatches to the best native compiled target (zero-copy
    ``mmap`` on CPU, direct slice H2D + Triton cubins on CUDA) or falls back
    seamlessly to the embedded portable Graph IR when running on a target
    architecture without a precompiled native binary.
    """

    def __init__(
        self,
        *,
        model_name: str,
        manifest: PlayManifest,
        execution_mode: str,
        target_id: str,
        device: tp.Device,
        native_module: Any = None,
        exported_program: ExportedProgram | None = None,
        reader: PlayReader | None = None,
        workdir: str | None = None,
        extra_files: dict[str, Any] | None = None,
    ) -> None:
        self.model_name = model_name
        self.manifest = manifest
        self.execution_mode = execution_mode  # "native" or "ir_fallback"
        self.target_id = target_id
        self.device = device
        self._native = native_module
        self._ep = exported_program
        self._reader = reader
        self._workdir = workdir
        self.extra_files = dict(extra_files or {})
        self._finalizer = (
            weakref.finalize(self, _cleanup_runtime_dir, workdir)
            if workdir is not None
            else None
        )

    @property
    def exported_program(self) -> ExportedProgram | None:
        return self._ep

    def __call__(self, *args: Any, **kwargs: Any) -> Any:
        native = self._native
        if native is not None:
            if not kwargs:
                return native.run(args)
            if "sizevars" in kwargs and len(kwargs) == 1:
                return native.run(args, sizevars=kwargs["sizevars"])
            return native(*args, *kwargs.values())
        if self._ep is not None:
            with tp.no_grad():
                return self._ep(*args, **kwargs)
        raise PlayFormatError(f"PlayRunner {self.model_name!r} has been closed")

    def run(
        self,
        inputs: Sequence[Any],
        *,
        outputs: Sequence[Any] | None = None,
        sizevars: dict[str, int] | None = None,
    ) -> Any:
        if self._native is not None:
            return self._native.run(inputs, outputs=outputs, sizevars=sizevars)
        if self._ep is not None:
            with tp.no_grad():
                return self._ep(*inputs)
        raise PlayFormatError(f"PlayRunner {self.model_name!r} has been closed")

    def get_constant_fqns(self) -> list[str]:
        if self._native is not None and hasattr(self._native, "get_constant_fqns"):
            return list(self._native.get_constant_fqns())
        if self._ep is not None:
            return list(self._ep.state_dict.keys())
        return []

    def load_constants(
        self,
        constants_map: Mapping[str, Any],
        *,
        check_full_update: bool = True,
        user_managed: bool = False,
        allow_h2d_copy: bool = False,
    ) -> None:
        if self._native is not None and hasattr(self._native, "load_constants"):
            self._native.load_constants(
                dict(constants_map),
                check_full_update=check_full_update,
                user_managed=user_managed,
                allow_h2d_copy=allow_h2d_copy,
            )
            return
        if self._ep is not None:
            root = self._ep.graph_module.root
            for fqn, tensor in constants_map.items():
                parent = root
                parts = fqn.split(".")
                for atom in parts[:-1]:
                    parent = getattr(parent, atom)
                setattr(parent, parts[-1], tensor)
            self._ep.invalidate_unlifted()

    def get_metadata(self) -> dict[str, str]:
        spec = getattr(self._native, "spec", None)
        triton_kernels = (
            len(getattr(spec, "triton_kernels", ()))
            if spec is not None
            else 0
        )
        delegate_name = getattr(self._native, "delegate_name", "")
        device_type = (
            "npu"
            if (self.execution_mode == "delegate" and self.target_id.startswith("npu:"))
            else str(self.device.type)
        )
        meta = {
            "format": self.manifest.format,
            "version": str(self.manifest.version),
            "model_name": self.model_name,
            "execution_mode": self.execution_mode,
            "target_id": self.target_id,
            "device": str(self.device),
            "device_type": device_type,
            "num_triton_kernels": str(triton_kernels),
            "blob_count": str(self.manifest.blob_count),
            "dedup_saved_bytes": str(self.manifest.dedup_saved_bytes),
            "zero_copy_mmap": "true"
            if (self._native is not None and getattr(self._native, "_zero_copy_external_mmap", False))
            else "false",
        }
        if delegate_name:
            meta["delegate"] = str(delegate_name)
        return meta

    def close(self) -> None:
        if self._native is not None and hasattr(self._native, "close"):
            self._native.close()
        self._native = None
        self._ep = None
        if self._reader is not None:
            self._reader.close()
            self._reader = None
        if self._finalizer is not None and self._finalizer.alive:
            self._finalizer()

    def __repr__(self) -> str:
        return (
            f"PlayRunner(model={self.model_name!r}, mode={self.execution_mode!r}, "
            f"target={self.target_id!r}, device={self.device!s})"
        )


def load_play(
    source: Any,
    *,
    model_name: str = DEFAULT_MODEL_NAME,
    device: str = "auto",
    device_index: int = -1,
    verify: bool = False,
    allow_ir_fallback: bool = True,
) -> PlayRunner:
    """Load a ``.play`` universal executable and select the optimal runtime target.

    On CPU targets, weights are mapped zero-copy straight from the ``.play``
    file's 4KB-aligned ``mmap`` pages without copying ``weights.bin`` to disk.
    On CUDA targets, weights are uploaded straight from the ``.play`` mmap or
    mounted from an external ``.mega`` shard.  If no native binary matches the
    current device/architecture and ``allow_ir_fallback=True``, execution falls
    back transparently to the embedded portable Graph IR.
    """

    reader = PlayReader(source)
    try:
        if verify:
            reader.verify_all_blobs()
        m = reader.manifest
        models = m.get("models", {})
        if model_name not in models:
            if model_name == DEFAULT_MODEL_NAME and len(models) == 1:
                model_name = next(iter(models))
            else:
                raise KeyError(
                    f"model {model_name!r} not found in .play archive "
                    f"(available: {sorted(models)})"
                )
        model_entry = models[model_name]
        stats = m.get("stats", {})
        manifest = PlayManifest(
            format=str(m["format"]),
            version=int(m["version"]),
            producer=str(m.get("producer", "")),
            created_utc=str(m.get("created_utc", "")),
            total_file_size=int(reader.header.total_file_size),
            page_alignment=int(reader.header.page_alignment),
            flags=int(reader.header.flags),
            blob_count=int(stats.get("blob_count", len(m.get("blobs", {})))),
            dedup_saved_bytes=int(stats.get("dedup_saved_bytes", 0)),
            models=dict(models),
            external_shards=dict(m.get("external_shards", {})),
            extra=dict(m.get("extra", {})),
            verified=bool(verify),
        )

        extra_files: dict[str, Any] = {}
        for ename, emeta in m.get("extra", {}).items():
            raw = reader.blob_bytes(str(emeta["blob"]), verify=verify)
            extra_files[ename] = (
                raw.decode("utf-8") if emeta.get("is_text", True) else raw
            )

        # Parse explicit "cuda:1" / "npu:0" device selector if given
        resolved_dev_index = int(device_index)
        if isinstance(device, str) and ":" in device:
            dev_prefix, idx_str = device.split(":", 1)
            if dev_prefix.lower() in ("cuda", "npu", "intel_npu", "intel-npu") and idx_str.isdigit():
                resolved_dev_index = int(idx_str)

        chosen = _select_target(
            model_entry.get("targets", ()),
            device=device,
            device_index=resolved_dev_index,
        )
        if chosen is not None and chosen.get("delegate"):
            single_output = bool(chosen.get("single_output", True))
            if "single_output" not in chosen and chosen.get("metadata_blob"):
                try:
                    tmeta = json.loads(
                        reader.blob_bytes(
                            str(chosen["metadata_blob"]), verify=verify
                        ).decode("utf-8")
                    )
                    single_output = bool(tmeta.get("single_output", True))
                except Exception:
                    single_output = True
            raw_bytes: bytes | None = None
            file_path: str | None = reader.path
            if file_path is None:
                mm_buf, _ = reader.open_mmap_buffer()
                raw_bytes = bytes(mm_buf)
            reader.close()
            delegate_runner = CPlayDelegateRunner(
                path=file_path,
                raw_bytes=raw_bytes,
                model_name=model_name,
                device_index=max(0, resolved_dev_index),
                verify_crc32=verify,
                single_output=single_output,
                delegate_name=str(chosen["delegate"]),
            )
            return PlayRunner(
                model_name=model_name,
                manifest=manifest,
                execution_mode="delegate",
                target_id=str(chosen["id"]),
                device=delegate_runner.device,
                native_module=delegate_runner,
                extra_files=extra_files,
            )

        if chosen is not None:
            from ...compiler.backends.stax.aot_package import AOTIModule

            workdir = tempfile.mkdtemp(prefix=f"tp_play_rt_{model_name}_")
            try:
                so_bytes = reader.blob_bytes(str(chosen["entry_so"]), verify=verify)
                with open(os.path.join(workdir, "model.so"), "wb") as fp:
                    fp.write(so_bytes)
                meta_bytes = reader.blob_bytes(
                    str(chosen["metadata_blob"]), verify=verify
                )
                with open(os.path.join(workdir, "metadata.json"), "wb") as fp:
                    fp.write(meta_bytes)
                kernels_map = chosen.get("kernels", {}) or {}
                if kernels_map:
                    kdir = os.path.join(workdir, "kernels")
                    os.makedirs(kdir, exist_ok=True)
                    for kname, kdigest in kernels_map.items():
                        with open(os.path.join(kdir, kname), "wb") as fp:
                            fp.write(reader.blob_bytes(str(kdigest), verify=verify))

                weights_override: tuple[Any, int, int] | None = None
                external_shard_id = (
                    model_entry.get("external_shard")
                    if chosen.get("external_weights")
                    else None
                )
                if external_shard_id is not None:
                    # External .mega shard supplies live weights; create an empty
                    # placeholder weights.bin and mount tensors via load_constants.
                    weights_override = (b"", 0, 0)
                else:
                    w_digest = chosen.get("weights_blob")
                    if w_digest:
                        w_info = reader.blob_info(str(w_digest))
                        if verify:
                            reader.blob_view(str(w_digest), verify=True)
                        mm_buf, _is_mm = reader.open_mmap_buffer()
                        weights_override = (
                            mm_buf,
                            int(w_info["offset"]),
                            int(w_info["size"]),
                        )
                    else:
                        weights_override = (b"", 0, 0)

                native = AOTIModule(
                    workdir,
                    device_index=resolved_dev_index,
                    weights_override=weights_override,
                    defer_weights_load=external_shard_id is not None,
                )
                if external_shard_id is not None:
                    shard_tensors = _load_external_shard_tensors(
                        reader, str(external_shard_id), verify=verify
                    )
                    native.load_constants(
                        shard_tensors,
                        check_full_update=True,
                        user_managed=False,
                        allow_h2d_copy=True,
                    )
                return PlayRunner(
                    model_name=model_name,
                    manifest=manifest,
                    execution_mode="native",
                    target_id=str(chosen["id"]),
                    device=native.device,
                    native_module=native,
                    reader=reader,
                    workdir=workdir,
                    extra_files=extra_files,
                )
            except Exception:
                shutil.rmtree(workdir, ignore_errors=True)
                raise

        if allow_ir_fallback and model_entry.get("ir_blob"):
            if device == "cpu":
                target_dev = tp.device("cpu")
            elif device.startswith("cuda") and tp.cuda.is_available():
                idx = (
                    resolved_dev_index
                    if resolved_dev_index >= 0
                    else int(tp.cuda.current_device())
                )
                target_dev = tp.device("cuda", idx)
            elif device == "auto" or device == "ir":
                target_dev = None
            else:
                target_dev = tp.device("cpu")
            ep = _reconstruct_exported_program(
                reader,
                model_name,
                model_entry,
                target_device=target_dev,
                verify=verify,
            )
            eff_dev = target_dev
            if eff_dev is None:
                eff_dev = next(
                    (
                        v.device
                        for v in ep.state_dict.values()
                        if isinstance(v, tp.Tensor)
                    ),
                    tp.device("cpu"),
                )
            reader.close()
            return PlayRunner(
                model_name=model_name,
                manifest=manifest,
                execution_mode="ir_fallback",
                target_id="ir:portable",
                device=eff_dev,
                exported_program=ep,
                extra_files=extra_files,
            )

        available = [t.get("id") for t in model_entry.get("targets", ())]
        raise PlayFormatError(
            f"no compatible native target in .play archive for device={device!r} "
            f"(available targets: {available}, has_ir={bool(model_entry.get('ir_blob'))})"
        )
    except Exception:
        reader.close()
        raise


def load_play_programs(
    source: Any,
    *,
    device: str = "auto",
    verify: bool = False,
    extra_files: dict[str, Any] | None = None,
) -> dict[str, ExportedProgram]:
    """Load all portable :class:`ExportedProgram`s stored in a ``.play`` image."""

    with PlayReader(source) as reader:
        if verify:
            reader.verify_all_blobs()
        m = reader.manifest
        if extra_files is not None:
            for ename, emeta in m.get("extra", {}).items():
                raw = reader.blob_bytes(str(emeta["blob"]), verify=verify)
                extra_files[ename] = (
                    raw.decode("utf-8") if emeta.get("is_text", True) else raw
                )
        target_dev: tp.Device | None
        if device == "cpu":
            target_dev = tp.device("cpu")
        elif device.startswith("cuda") and tp.cuda.is_available():
            target_dev = tp.device(device)
        else:
            target_dev = None
        programs: dict[str, ExportedProgram] = {}
        for mname, mentry in m.get("models", {}).items():
            if not mentry.get("ir_blob"):
                continue
            programs[mname] = _reconstruct_exported_program(
                reader,
                mname,
                mentry,
                target_device=target_dev,
                verify=verify,
            )
        return programs


__all__ = [
    "PlayManifest",
    "PlayRunner",
    "compile_play",
    "inspect_play",
    "load_play",
    "load_play_programs",
    "save_play",
]
