"""Reader and writer for the TensorPlay model archive."""

from __future__ import annotations

import io
import json
import os
import pickle
import shutil
import tempfile
import weakref
import zipfile
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from .constants import (
    TP_EXPORT_DIR,
    ARCHIVE_FORMAT_PATH,
    ARCHIVE_FORMAT_VALUE,
    ARCHIVE_VERSION_PATH,
    ARCHIVE_VERSION_VALUE,
    CONSTANTS_CONFIG_FILENAME_FORMAT,
    CONSTANTS_DIR,
    CUSTOM_OBJ_FILENAME_PREFIX,
    EXTRA_DIR,
    MODELS_DIR,
    MODELS_FILENAME_FORMAT,
    SAMPLE_INPUTS_FILENAME_FORMAT,
    WEIGHT_FILENAME_PREFIX,
    WEIGHTS_CONFIG_FILENAME_FORMAT,
    WEIGHTS_DIR,
)
from ._package_weights import WeightType

__all__ = [
    "TPCompiledModel",
    "PT2ArchiveContents",
    "PT2ArchiveReader",
    "PT2ArchiveWriter",
    "is_pt2_package",
    "load_multimodal_pt2",
    "load_pt2",
    "load_weights_to_pt2_contents",
    "package_pt2",
    "save_multimodal_pt2",
]

DEFAULT_PICKLE_PROTOCOL = 4


def _open_source(value: Any, mode: str) -> tuple[Any, bool]:
    if isinstance(value, (str, os.PathLike)):
        return open(value, mode), True
    return value, False


def is_pt2_package(serialized_model: bytes | str | os.PathLike[str]) -> bool:
    """Return whether a file or byte buffer contains a model archive."""

    source: Any = io.BytesIO(serialized_model) if isinstance(serialized_model, bytes) else serialized_model
    handle, owned = _open_source(source, "rb")
    try:
        with zipfile.ZipFile(handle) as archive:
            return (
                ARCHIVE_FORMAT_PATH in archive.namelist()
                and archive.read(ARCHIVE_FORMAT_PATH).decode() == ARCHIVE_FORMAT_VALUE
            )
    except (OSError, zipfile.BadZipFile, KeyError, UnicodeError):
        return False
    finally:
        if owned:
            handle.close()


class PT2ArchiveWriter:
    def __init__(self, archive_path_or_buffer: Any) -> None:
        self.archive_file, self._owned = _open_source(archive_path_or_buffer, "w+b")
        self._archive = zipfile.ZipFile(self.archive_file, "w", compression=zipfile.ZIP_DEFLATED)

    def __enter__(self) -> "PT2ArchiveWriter":
        return self

    def __exit__(self, *args: Any) -> None:
        del args
        if not self.has_record(ARCHIVE_FORMAT_PATH):
            self.write_string(ARCHIVE_FORMAT_PATH, ARCHIVE_FORMAT_VALUE)
        if not self.has_record(ARCHIVE_VERSION_PATH):
            self.write_string(ARCHIVE_VERSION_PATH, ARCHIVE_VERSION_VALUE)
        self.close()

    def has_record(self, name: str) -> bool:
        return name in self._archive.namelist()

    def count_prefix(self, prefix: str) -> int:
        return sum(name.startswith(prefix) for name in self._archive.namelist())

    def write_bytes(self, name: str, data: bytes) -> None:
        self._archive.writestr(name, data)

    def write_string(self, name: str, data: str) -> None:
        self.write_bytes(name, data.encode("utf-8"))

    def write_file(self, name: str, file_path: str | os.PathLike[str]) -> None:
        self._archive.write(file_path, arcname=name)

    def write_folder(self, archive_dir: str, folder_dir: str | os.PathLike[str]) -> None:
        root = Path(folder_dir)
        for file_path in root.rglob("*"):
            if file_path.is_file():
                self.write_file(f"{archive_dir.rstrip('/')}/{file_path.relative_to(root)}", file_path)

    def close(self) -> None:
        if self._archive.fp is None:
            return
        self._archive.close()
        if hasattr(self.archive_file, "flush"):
            self.archive_file.flush()
        if self._owned:
            self.archive_file.close()


class PT2ArchiveReader:
    def __init__(self, archive_path_or_buffer: Any) -> None:
        self.archive_file, self._owned = _open_source(archive_path_or_buffer, "rb")
        self._archive = zipfile.ZipFile(self.archive_file, "r")

    def __enter__(self) -> "PT2ArchiveReader":
        return self

    def __exit__(self, *args: Any) -> None:
        del args
        self._archive.close()
        if self._owned:
            self.archive_file.close()

    def read_bytes(self, name: str) -> bytes:
        return self._archive.read(name)

    def read_string(self, name: str) -> str:
        return self.read_bytes(name).decode("utf-8")

    def archive_version(self) -> int:
        return int(self.read_string(ARCHIVE_VERSION_PATH))

    def get_file_names(self) -> list[str]:
        return self._archive.namelist()


@dataclass
class PT2ArchiveContents:
    exported_programs: dict[str, Any] = field(default_factory=dict)
    tp_runners: dict[str, Any] = field(default_factory=dict)
    extra_files: dict[str, Any] = field(default_factory=dict)


def _cleanup_dir(path: str) -> None:
    shutil.rmtree(path, ignore_errors=True)


class TPCompiledModel:
    """Executable native AOT runner unpacked from a ``.pt2`` archive.

    Supports both CPU and CUDA AOT packages (``aot_package.AOTIModule``) as
    well as standalone GPU cubin packages (``gpu_package``).
    """

    def __init__(
        self,
        model_name: str,
        files: dict[str, bytes] | None = None,
        *,
        workdir: str | None = None,
        device_index: int = -1,
        run_single_threaded: bool = False,
        num_runners: int = 1,
    ) -> None:
        self.model_name = model_name
        self.files = dict(files or {})
        self.constants: dict[str, Any] = {}
        self._workdir = workdir
        self._device_index = int(device_index)
        self._run_single_threaded = bool(run_single_threaded)
        self._num_runners = int(num_runners)
        self._runner: Any = None
        self._finalizer = (
            weakref.finalize(self, _cleanup_dir, workdir)
            if workdir is not None
            else None
        )
        if workdir is not None:
            self._runner = self._load_runner_from_dir(workdir, self._device_index)

    @staticmethod
    def _load_runner_from_dir(directory: str, device_index: int) -> Any:
        meta_path = os.path.join(directory, "metadata.json")
        so_path = os.path.join(directory, "model.so")
        if not (os.path.isfile(meta_path) and os.path.isfile(so_path)):
            return None
        with open(meta_path) as fp:
            meta = json.load(fp)
        if meta.get("format") == "tensorplay-aot-package":
            from ...compiler.backends.stax.aot_package import load_package

            return load_package(directory, device_index=device_index)
        if "kernels" in meta and "slots" in meta:
            from ...compiler.backends.stax.gpu_package import load_gpu_package

            return load_gpu_package(directory, device_index=device_index)
        return None

    def _require_runner(self) -> Any:
        if self._runner is None:
            raise RuntimeError(
                f"compiled runner {self.model_name!r} has no executable native "
                "artifact in this archive"
            )
        return self._runner

    def __call__(self, *args: Any, **kwargs: Any) -> Any:
        runner = self._require_runner()
        if kwargs:
            if "sizevars" in kwargs and len(kwargs) == 1:
                return runner(*args, sizevars=kwargs["sizevars"])
            return runner(*args, *kwargs.values())
        return runner(*args)

    def run(
        self,
        inputs: Any,
        *,
        outputs: Any = None,
        sizevars: dict[str, int] | None = None,
    ) -> Any:
        runner = self._require_runner()
        if hasattr(runner, "run"):
            return runner.run(inputs, outputs=outputs, sizevars=sizevars)
        return runner(*inputs)

    def load_constants(
        self,
        constants_map: dict[str, Any],
        *,
        check_full_update: bool = True,
        user_managed: bool = False,
        allow_h2d_copy: bool = False,
    ) -> None:
        self.constants.update(constants_map)
        if self._runner is not None and hasattr(self._runner, "load_constants"):
            self._runner.load_constants(
                constants_map,
                check_full_update=check_full_update,
                user_managed=user_managed,
                allow_h2d_copy=allow_h2d_copy,
            )

    def get_constant_fqns(self) -> list[str]:
        if self._runner is not None and hasattr(self._runner, "get_constant_fqns"):
            return list(self._runner.get_constant_fqns())
        return list(self.constants.keys())

    def get_metadata(self) -> dict[str, str]:
        meta: dict[str, str] = {
            "model_name": self.model_name,
            "file_count": str(len(self.files)),
            "executable": "true" if self._runner is not None else "false",
        }
        if self._runner is not None:
            dev = getattr(self._runner, "device", None)
            if dev is not None:
                meta["device"] = str(dev)
            spec = getattr(self._runner, "spec", None)
            if spec is not None:
                meta["device_type"] = str(spec.device_type)
                meta["num_inputs"] = str(len(spec.inputs))
                meta["num_outputs"] = str(len(spec.outputs))
                meta["num_constants"] = str(len(spec.constants))
                meta["num_triton_kernels"] = str(len(spec.triton_kernels))
        return meta

    def close(self) -> None:
        self._runner = None
        if self._finalizer is not None and self._finalizer.alive:
            self._finalizer()


def _programs_mapping(programs: Any) -> dict[str, Any]:
    if programs is None:
        return {}
    if isinstance(programs, dict):
        return dict(programs)
    return {"model": programs}


def _tensor_meta(tensor: Any) -> dict[str, Any]:
    from ...serialization.archive import (
        _contiguous_stride,
        _device_string_of,
        _dtype_name_of,
    )

    shape = [int(dim) for dim in tuple(tensor.shape)]
    stride_fn = getattr(tensor, "stride", None)
    stride = (
        [int(step) for step in stride_fn()]
        if callable(stride_fn)
        else _contiguous_stride(shape)
    )
    return {
        "dtype": _dtype_name_of(tensor),
        "sizes": shape,
        "strides": stride,
        "storage_offset": int(getattr(tensor, "storage_offset", lambda: 0)()),
        "requires_grad": bool(getattr(tensor, "requires_grad", False)),
        "device": _device_string_of(tensor),
    }


def _tensor_from_meta(data: bytes, meta: dict[str, Any]) -> Any:
    from ...serialization.archive import (
        _ITEMSIZE,
        _tensor_from_flat_bytes,
        _reshape_or_view,
    )
    import tensorplay as tp

    dtype_name = meta["dtype"]
    numel = len(data) // _ITEMSIZE[dtype_name]
    flat = _tensor_from_flat_bytes(data, dtype_name) if numel > 0 else None
    if flat is None:
        total = 1
        for dim in meta["sizes"]:
            total *= dim
        flat = tp.empty([max(total, 1)])
    return _reshape_or_view(
        flat, list(meta["sizes"]), list(meta["strides"]), meta["storage_offset"]
    )


def _dtype_from_name(name: str) -> Any:
    from ...serialization.archive import _tp_dtype, _NUMPY_DTYPES

    return _tp_dtype(name)


def _package_weights(
    writer: "PT2ArchiveWriter",
    directory: str,
    values: dict[str, Any],
    roles: dict[str, WeightType] | None = None,
    pickle_protocol: int = DEFAULT_PICKLE_PROTOCOL,
) -> dict[str, Any]:
    """Write tensors as raw payloads plus a JSON index; returns the index."""

    from ...serialization.archive import _tensor_bytes

    roles = roles or {}
    config: dict[str, Any] = {}
    for index, (name, tensor) in enumerate(values.items()):
        role = roles.get(name, WeightType.OPTIONAL_STATE)
        if not hasattr(tensor, "shape"):
            path_name = f"{CUSTOM_OBJ_FILENAME_PREFIX}{index}"
            writer.write_bytes(
                f"{directory}{path_name}",
                pickle.dumps(tensor, protocol=pickle_protocol),
            )
            config[name] = {"path_name": path_name, "use_pickle": True}
            continue
        payload = tensor.detach() if hasattr(tensor, "detach") else tensor
        path_name = f"{WEIGHT_FILENAME_PREFIX}{index}"
        writer.write_bytes(f"{directory}{path_name}", _tensor_bytes(payload))
        meta = _tensor_meta(payload)
        meta["path_name"] = path_name
        meta["use_pickle"] = False
        meta["is_param"] = role is WeightType.PARAMETER
        meta["role"] = int(role)
        config[name] = meta
    return config


def _load_weights(
    reader: "PT2ArchiveReader",
    directory: str,
    config: dict[str, Any],
    *,
    device_index: int = -1,
) -> dict[str, Any]:
    values: dict[str, Any] = {}
    import tensorplay as tp

    for name, meta in config.items():
        path_name = meta["path_name"]
        data = reader.read_bytes(f"{directory}{path_name}")
        if meta.get("use_pickle"):
            values[name] = pickle.loads(data)
            continue
        tensor = _tensor_from_meta(data, meta)
        device_str = str(meta.get("device", "cpu"))
        if device_str.startswith("cuda") and tp.cuda.is_available():
            target_dev = (
                tp.device("cuda", device_index)
                if device_index >= 0
                else tp.device(device_str)
            )
            tensor = tensor.to(target_dev)
        is_param = meta.get("is_param", False) or (
            meta.get("role") is not None
            and WeightType(meta.get("role")) is WeightType.PARAMETER
        )
        if is_param:
            tensor = tp.nn.Parameter(tensor, requires_grad=meta.get("requires_grad", False))
        elif meta.get("requires_grad"):
            tensor.requires_grad_(True)
        values[name] = tensor
    return values


def _export_state_values(program: Any) -> tuple[dict[str, Any], dict[str, Any], dict[str, WeightType]]:
    """Split program state into parameters, buffers, and constant values.

    Each state entry is tagged with its archive role so readers can rebuild
    the right module attribute kind without inspecting the tensor.
    """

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
    constants: dict[str, Any] = dict(getattr(program.graph_module, "meta", {}).get("constants", {}))
    for target in signature.lifted_tensor_constants:
        if target not in constants:
            constants[target] = fetch(target)
    return state, constants, roles


def package_pt2(
    f: Any,
    *,
    exported_programs: Any = None,
    tp_files: Any = None,
    extra_files: dict[str, Any] | None = None,
    opset_version: dict[str, int] | None = None,
    pickle_protocol: int = DEFAULT_PICKLE_PROTOCOL,
    executorch_files: dict[str, bytes] | None = None,
) -> Any:
    from ..exported_program import ExportedProgram
    from ..serde import serialize

    if exported_programs is None and tp_files is None and extra_files is None and executorch_files is None:
        raise ValueError("at least one archive artifact is required")
    programs = _programs_mapping(exported_programs)
    for name, program in programs.items():
        if not isinstance(program, ExportedProgram):
            raise TypeError(
                f"exported program {name!r} must be an ExportedProgram, "
                f"got {type(program).__name__}"
            )
    with PT2ArchiveWriter(f) as writer:
        for name, program in programs.items():
            state, constants, roles = _export_state_values(program)
            weights_config = _package_weights(
                writer,
                WEIGHTS_DIR,
                state,
                roles=roles,
                pickle_protocol=pickle_protocol,
            )
            writer.write_string(
                WEIGHTS_CONFIG_FILENAME_FORMAT.format(name),
                json.dumps(weights_config),
            )
            constants_config = _package_weights(
                writer,
                CONSTANTS_DIR,
                constants,
                pickle_protocol=pickle_protocol,
            )
            writer.write_string(
                CONSTANTS_CONFIG_FILENAME_FORMAT.format(name),
                json.dumps(constants_config),
            )
            artifact = serialize(program, opset_version, pickle_protocol)
            writer.write_bytes(
                MODELS_FILENAME_FORMAT.format(name),
                artifact.exported_program,
            )
            writer.write_bytes(
                SAMPLE_INPUTS_FILENAME_FORMAT.format(name),
                artifact.example_inputs,
            )
        if tp_files is not None:
            if isinstance(tp_files, dict):
                files = tp_files
            else:
                files = {"model": tp_files}
            for model_name, model_files in files.items():
                if isinstance(model_files, (str, os.PathLike)):
                    entries = [model_files]
                else:
                    entries = list(model_files)
                prefix = f"{TP_EXPORT_DIR}{model_name}"
                for entry in entries:
                    if not entry:
                        continue
                    path_obj = Path(entry)
                    if path_obj.is_dir():
                        writer.write_folder(prefix, path_obj)
                    else:
                        writer.write_file(f"{prefix}/{path_obj.name}", path_obj)
        for name, content in (extra_files or {}).items():
            data = content if isinstance(content, bytes) else str(content).encode("utf-8")
            writer.write_bytes(f"{EXTRA_DIR}{name}", data)
        for name, content in (executorch_files or {}).items():
            writer.write_bytes(f"data/executorch/{name}", content)
    if hasattr(f, "seek"):
        f.seek(0)
    return f


def load_pt2(
    f: Any,
    *,
    expected_opset_version: dict[str, int] | None = None,
    run_single_threaded: bool = False,
    num_runners: int = 1,
    device_index: int = -1,
    load_weights_from_disk: bool = False,
) -> PT2ArchiveContents:
    from ..serde import deserialize

    del expected_opset_version, load_weights_from_disk
    programs: dict[str, Any] = {}
    tp_runners: dict[str, Any] = {}
    extra: dict[str, Any] = {}
    runner_blobs: dict[str, dict[str, bytes]] = {}
    with PT2ArchiveReader(f) as reader:
        if reader.read_string(ARCHIVE_FORMAT_PATH) != ARCHIVE_FORMAT_VALUE:
            raise ValueError("archive format marker is invalid")
        if reader.read_string(ARCHIVE_VERSION_PATH) != ARCHIVE_VERSION_VALUE:
            raise ValueError("archive version is unsupported")
        file_names = reader.get_file_names()
        model_files = [
            name for name in file_names
            if name.startswith(MODELS_DIR) and name.endswith(".json")
        ]
        for model_file in model_files:
            model_name = Path(model_file).stem
            state = _load_weights(
                reader,
                WEIGHTS_DIR,
                json.loads(reader.read_string(WEIGHTS_CONFIG_FILENAME_FORMAT.format(model_name))),
                device_index=device_index,
            )
            constants = _load_weights(
                reader,
                CONSTANTS_DIR,
                json.loads(reader.read_string(CONSTANTS_CONFIG_FILENAME_FORMAT.format(model_name))),
                device_index=device_index,
            )
            example_inputs = pickle.loads(
                reader.read_bytes(SAMPLE_INPUTS_FILENAME_FORMAT.format(model_name))
            )
            programs[model_name] = deserialize(
                reader.read_bytes(model_file),
                state_dict=state,
                constants=constants,
                example_inputs=example_inputs,
            )
        for name in file_names:
            if name.startswith(TP_EXPORT_DIR) and not name.endswith("/"):
                rel = name[len(TP_EXPORT_DIR):]
                parts = rel.split("/", 1)
                if len(parts) == 2 and parts[0] and parts[1]:
                    m_name, rel_path = parts[0], parts[1]
                    runner_blobs.setdefault(m_name, {})[rel_path] = reader.read_bytes(name)
            elif name.startswith(EXTRA_DIR):
                extra[name[len(EXTRA_DIR):]] = reader.read_string(name)

    for model_name, blobs in runner_blobs.items():
        workdir: str | None = None
        if "model.so" in blobs and "metadata.json" in blobs:
            workdir = tempfile.mkdtemp(prefix=f"tp_pt2_{model_name}_")
            for rel_path, content in blobs.items():
                dest = os.path.normpath(os.path.join(workdir, rel_path))
                if not dest.startswith(os.path.abspath(workdir)):
                    shutil.rmtree(workdir, ignore_errors=True)
                    raise ValueError(f"unsafe archive member path: {rel_path!r}")
                os.makedirs(os.path.dirname(dest), exist_ok=True)
                with open(dest, "wb") as fp:
                    fp.write(content)
        tp_runners[model_name] = TPCompiledModel(
            model_name,
            files=blobs,
            workdir=workdir,
            device_index=device_index,
            run_single_threaded=run_single_threaded,
            num_runners=num_runners,
        )
    return PT2ArchiveContents(programs, tp_runners, extra)


def save_multimodal_pt2(
    f: Any,
    programs: dict[str, Any],
    *,
    extra_files: dict[str, Any] | None = None,
    pickle_protocol: int = DEFAULT_PICKLE_PROTOCOL,
) -> Any:
    """Package several named exported programs into one archive.

    A convenience wrapper over :func:`package_pt2` that requires the mapping
    form, so every program gets an explicit archive name.
    """

    if not isinstance(programs, dict) or not programs:
        raise TypeError("programs must be a non-empty dict of name -> ExportedProgram")
    return package_pt2(
        f,
        exported_programs=programs,
        extra_files=extra_files,
        pickle_protocol=pickle_protocol,
    )


def load_multimodal_pt2(f: Any) -> dict[str, Any]:
    """Load every exported program stored by :func:`save_multimodal_pt2`.

    Returns the name-keyed program mapping; extra files are dropped.  Use
    :func:`load_pt2` when tp runners or extra files matter.
    """

    contents = load_pt2(f)
    if not contents.exported_programs:
        raise ValueError("the archive does not contain an exported program")
    return contents.exported_programs


def load_weights_to_pt2_contents(pt2_contents: PT2ArchiveContents, weights_map: dict[str, Any]) -> None:
    for model_name, weights in weights_map.items():
        runner = pt2_contents.tp_runners.get(model_name)
        if runner is None or not hasattr(runner, "load_constants"):
            raise KeyError(f"model {model_name!r} has no loadable runner")
        runner.load_constants(weights, check_full_update=True, user_managed=True)
