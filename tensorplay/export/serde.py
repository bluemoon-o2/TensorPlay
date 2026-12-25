"""Stable zero-pickle serialization of exported programs.

The program artifact is a pure JSON document describing the graph, nested
subgraphs, signature, and call contract; tensor payloads travel as typed raw
buffers so loading never invokes ``pickle``.
"""

from __future__ import annotations

import base64
import enum
import importlib
import json
from collections.abc import Mapping
from typing import Any

__all__ = ["SerializedArtifact", "deserialize", "serialize"]

SCHEMA_VERSION = 1
_NODE_VALUE: tuple[type, ...] = ()


class SerializedArtifact:
    """Container for the serialized program and its example inputs."""

    def __init__(self, exported_program: bytes, example_inputs: bytes) -> None:
        self.exported_program = exported_program
        self.example_inputs = example_inputs

    def __eq__(self, other: object) -> bool:
        if not isinstance(other, SerializedArtifact):
            return NotImplemented
        return (
            self.exported_program == other.exported_program
            and self.example_inputs == other.example_inputs
        )

    def __repr__(self) -> str:
        return (
            f"SerializedArtifact(exported_program={len(self.exported_program)} bytes, "
            f"example_inputs={len(self.example_inputs)} bytes)"
        )


# -- primitive encodings ----------------------------------------------------


def _b64(data: bytes) -> str:
    return base64.b64encode(data).decode("ascii")


def _unb64(data: str) -> bytes:
    return base64.b64decode(data.encode("ascii"))


def _resolve_reference(module: str, qualname: str) -> Any:
    obj = importlib.import_module(module)
    for atom in qualname.split("."):
        obj = getattr(obj, atom)
    return obj


def _encode_reference(obj: Any) -> dict[str, Any]:
    from tensorplay._ops import OpOverload, OpOverloadPacket

    if isinstance(obj, OpOverload):
        return {
            "kind": "op",
            "module": obj.__module__,
            "qualname": obj.__qualname__,
        }
    if isinstance(obj, OpOverloadPacket):
        return {
            "kind": "op_packet",
            "module": obj.__module__,
            "qualname": obj.__qualname__,
        }
    module = getattr(obj, "__module__", None)
    qualname = getattr(obj, "__qualname__", None) or getattr(obj, "__name__", None)
    if module and qualname and "<" not in qualname:
        try:
            resolved = _resolve_reference(module, qualname)
            if resolved is obj:
                return {"kind": "ref", "module": module, "qualname": qualname}
        except (ImportError, AttributeError):
            pass
    raise ValueError(
        f"cannot serialize non-importable reference {obj!r} ({type(obj).__name__}) "
        "in zero-pickle IR"
    )


def _decode_reference(entry: dict[str, Any]) -> Any:
    kind = entry.get("kind")
    if kind in {"ref", "op", "op_packet"}:
        return _resolve_reference(entry["module"], entry["qualname"])
    if kind == "pickle":
        raise ValueError("pickled references are forbidden in zero-pickle IR")
    raise ValueError(f"unsupported target reference kind {kind!r}")


def _encode_tensor_inline(tensor: Any) -> dict[str, Any]:
    from ..serialization.archive import (
        _device_string_of,
        _dtype_name_of,
        _tensor_bytes,
    )

    cpu_t = tensor.detach().cpu().contiguous()
    raw = _tensor_bytes(cpu_t)
    return {
        "__tensor__": {
            "dtype": _dtype_name_of(cpu_t),
            "shape": [int(d) for d in cpu_t.shape],
            "device": _device_string_of(tensor),
            "requires_grad": bool(getattr(tensor, "requires_grad", False)),
            "data_b64": _b64(raw),
        }
    }


def _decode_tensor_inline(entry: dict[str, Any]) -> Any:
    import tensorplay as tp
    from ..serialization.archive import (
        _contiguous_stride,
        _reshape_or_view,
        _tensor_from_flat_bytes,
        _tp_dtype,
    )

    dtype_name = str(entry["dtype"])
    shape = [int(d) for d in entry["shape"]]
    raw = _unb64(entry["data_b64"])
    flat = _tensor_from_flat_bytes(raw, dtype_name)
    if flat is None:
        tensor = tp.empty(shape, dtype=_tp_dtype(dtype_name))
    else:
        tensor = _reshape_or_view(flat, shape, _contiguous_stride(shape), 0).clone()
    dev_str = str(entry.get("device", "cpu"))
    if dev_str.startswith("cuda") and tp.cuda.is_available():
        tensor = tensor.to(tp.device(dev_str))
    if entry.get("requires_grad", False) and (
        tensor.dtype.is_floating_point or tensor.dtype.is_complex
    ):
        tensor.requires_grad_(True)
    return tensor


def _encode_graph_nodes(graph: Any) -> list[dict[str, Any]]:
    node_names = {node.name for node in graph.nodes}
    nodes_payload = []
    for node in graph.nodes:
        nodes_payload.append(
            {
                "op": node.op,
                "target": _encode_target(node),
                "args": _encode_value(node.args, node_names),
                "kwargs": _encode_value(node.kwargs, node_names),
                "name": node.name,
            }
        )
    return nodes_payload


def _decode_graph_module(entry: dict[str, Any]) -> Any:
    import tensorplay as tp
    from ..graph import Graph, GraphModule

    graph = Graph()
    nodes: dict[str, Any] = {}
    for item in entry["nodes"]:
        op = item["op"]
        target = _decode_target(op, item["target"])
        args = _decode_value(item["args"], nodes)
        kwargs = _decode_value(item["kwargs"], nodes)
        name = item["name"]
        node = graph.create_node(op, target, tuple(args), dict(kwargs), name=name)
        nodes[name] = node
    return GraphModule(tp.nn.Module(), graph, None)


def _encode_value(value: Any, node_names: set[str]) -> Any:
    import tensorplay as tp
    from ..graph import GraphModule

    if isinstance(value, _NODE_VALUE):
        return {"__node__": value.name}
    if value is None or isinstance(value, (bool, int, float, str)):
        return value
    if value is Ellipsis:
        return {"__ellipsis__": True}
    if isinstance(value, complex):
        return {"__complex__": [value.real, value.imag]}
    if isinstance(value, (bytes, bytearray)):
        return {"__bytes__": _b64(bytes(value))}
    if isinstance(value, tp.Size):
        return {"__size__": [int(d) for d in value]}
    if isinstance(value, tp.dtype):
        return {"__dtype__": str(value).split(".")[-1]}
    if isinstance(value, tp.device):
        return {"__device__": str(value)}
    _layout_t = type(tp.strided)
    if isinstance(value, _layout_t):
        return {"__layout__": str(value).split(".")[-1]}
    _mf_t = type(tp.contiguous_format)
    if isinstance(value, _mf_t):
        return {"__memory_format__": str(value).split(".")[-1]}
    if isinstance(value, enum.Enum):
        cls = type(value)
        return {"__enum__": [cls.__module__, cls.__qualname__, value.name]}
    if isinstance(value, GraphModule):
        return {"__graph_module__": {"nodes": _encode_graph_nodes(value.graph)}}
    if isinstance(value, tp.Tensor):
        return _encode_tensor_inline(value)
    if isinstance(value, tuple):
        return {"__tuple__": [_encode_value(item, node_names) for item in value]}
    if isinstance(value, list):
        return {"__list__": [_encode_value(item, node_names) for item in value]}
    if isinstance(value, set):
        return {"__set__": [_encode_value(item, node_names) for item in value]}
    if isinstance(value, frozenset):
        return {"__frozenset__": [_encode_value(item, node_names) for item in value]}
    if isinstance(value, dict):
        return {
            "__dict__": [
                [_encode_value(key, node_names), _encode_value(item, node_names)]
                for key, item in value.items()
            ]
        }
    if isinstance(value, slice):
        return {
            "__slice__": [
                _encode_value(value.start, node_names),
                _encode_value(value.stop, node_names),
                _encode_value(value.step, node_names),
            ]
        }
    from tensorplay._ops import OpOverload, OpOverloadPacket

    if isinstance(value, (OpOverload, OpOverloadPacket)):
        return {"__ref_obj__": _encode_reference(value)}
    if isinstance(value, type) or callable(value):
        return {"__ref_obj__": _encode_reference(value)}
    raise ValueError(
        f"cannot serialize value of type {type(value).__name__} in zero-pickle IR"
    )


def _decode_value(value: Any, nodes: Mapping[str, Any]) -> Any:
    import tensorplay as tp

    if isinstance(value, dict):
        if "__node__" in value:
            return nodes[value["__node__"]]
        if "__ellipsis__" in value:
            return Ellipsis
        if "__complex__" in value:
            r, im = value["__complex__"]
            return complex(r, im)
        if "__bytes__" in value:
            return _unb64(value["__bytes__"])
        if "__size__" in value:
            return tp.Size(int(d) for d in value["__size__"])
        if "__dtype__" in value:
            return getattr(tp, value["__dtype__"])
        if "__device__" in value:
            return tp.device(value["__device__"])
        if "__layout__" in value:
            return getattr(tp, value["__layout__"])
        if "__memory_format__" in value:
            return getattr(tp, value["__memory_format__"])
        if "__enum__" in value:
            mod, qual, member = value["__enum__"]
            return getattr(_resolve_reference(mod, qual), member)
        if "__graph_module__" in value:
            return _decode_graph_module(value["__graph_module__"])
        if "__tensor__" in value:
            return _decode_tensor_inline(value["__tensor__"])
        if "__tuple__" in value:
            return tuple(_decode_value(item, nodes) for item in value["__tuple__"])
        if "__list__" in value:
            return [_decode_value(item, nodes) for item in value["__list__"]]
        if "__set__" in value:
            return {_decode_value(item, nodes) for item in value["__set__"]}
        if "__frozenset__" in value:
            return frozenset(_decode_value(item, nodes) for item in value["__frozenset__"])
        if "__dict__" in value:
            return {
                _decode_value(key, nodes): _decode_value(item, nodes)
                for key, item in value["__dict__"]
            }
        if "__slice__" in value:
            start, stop, step = (_decode_value(item, nodes) for item in value["__slice__"])
            return slice(start, stop, step)
        if "__ref_obj__" in value:
            return _decode_reference(value["__ref_obj__"])
        if "__pickle__" in value:
            raise ValueError("pickled values are forbidden in zero-pickle IR")
    return value


def _encode_target(node: Any) -> dict[str, Any]:
    op = node.op
    target = node.target
    if op in {"placeholder", "output", "get_attr"}:
        return {"kind": "name", "name": str(target)}
    if op == "call_method":
        return {"kind": "method", "name": str(target)}
    if op == "call_module":
        return {"kind": "name", "name": str(target)}
    return _encode_reference(target)


def _decode_target(op: str, entry: dict[str, Any]) -> Any:
    kind = entry.get("kind")
    if kind in {"name", "method"}:
        return entry["name"]
    return _decode_reference(entry)


# -- tree specs ---------------------------------------------------------------


def _treespec_encode(spec: Any) -> dict[str, Any]:
    if spec.type is None:
        return {"t": "leaf"}
    children = [_treespec_encode(child) for child in spec.children_specs]
    spec_type = spec.type
    context = spec.context
    if isinstance(spec_type, type):
        if spec_type in (dict, list, tuple):
            return {"t": spec_type.__name__, "ctx": _plain(context), "c": children}
        entry = _encode_reference(spec_type)
        entry.update({"t": entry["kind"], "ctx": _plain(context), "c": children})
        return entry
    raise ValueError(
        f"cannot serialize TreeSpec type {spec_type!r} in zero-pickle IR"
    )


def _treespec_decode(entry: dict[str, Any]) -> Any:
    from ..graph._pytree import TreeSpec

    kind = entry.get("t")
    children = tuple(_treespec_decode(child) for child in entry.get("c", ()))
    if kind == "leaf":
        return TreeSpec(None)
    context = entry.get("ctx")
    if kind in {"dict", "list", "tuple"}:
        restored = _restore_plain(context)
        if kind == "dict" and isinstance(restored, (list, tuple)):
            restored = tuple(restored)
        container = {"dict": dict, "list": list, "tuple": tuple}[kind]
        return TreeSpec(container, restored, children)
    if kind == "ref":
        spec_type = _resolve_reference(entry["module"], entry["qualname"])
        return TreeSpec(spec_type, _restore_plain(context), children)
    if kind == "pickle":
        raise ValueError("pickled TreeSpec entries are forbidden in zero-pickle IR")
    raise ValueError(f"unsupported TreeSpec entry kind {kind!r}")


def _plain(value: Any) -> Any:
    """Reduce a tree context to pure structured JSON without pickle."""

    if value is None or isinstance(value, (bool, int, float, str)):
        return value
    if isinstance(value, tuple):
        return {"__tuple__": [_plain(item) for item in value]}
    if isinstance(value, list):
        return [_plain(item) for item in value]
    if isinstance(value, dict):
        return {"__map__": [[_plain(key), _plain(item)] for key, item in value.items()]}
    if isinstance(value, slice):
        return {"__slice__": [_plain(value.start), _plain(value.stop), _plain(value.step)]}
    if isinstance(value, enum.Enum):
        cls = type(value)
        return {"__enum__": [cls.__module__, cls.__qualname__, value.name]}
    raise ValueError(
        f"cannot serialize TreeSpec context of type {type(value).__name__} in zero-pickle IR"
    )


def _restore_plain(value: Any) -> Any:
    if isinstance(value, dict):
        if "__tuple__" in value:
            return tuple(_restore_plain(item) for item in value["__tuple__"])
        if "__map__" in value:
            return {
                _restore_plain(key): _restore_plain(item)
                for key, item in value["__map__"]
            }
        if "__slice__" in value:
            start, stop, step = (_restore_plain(item) for item in value["__slice__"])
            return slice(start, stop, step)
        if "__enum__" in value:
            mod, qual, member = value["__enum__"]
            return getattr(_resolve_reference(mod, qual), member)
        if "__pickle__" in value:
            raise ValueError("pickled TreeSpec context is forbidden in zero-pickle IR")
    if isinstance(value, list):
        return [_restore_plain(item) for item in value]
    return value


# -- argument specs and signature ---------------------------------------------


_ARGUMENT_FIELDS = {
    "TensorArgument": ("name",),
    "TokenArgument": ("name",),
    "SymIntArgument": ("name",),
    "SymFloatArgument": ("name",),
    "SymBoolArgument": ("name",),
    "CustomObjArgument": ("name", "class_fqn", "fake_val"),
    "ConstantArgument": ("name", "value"),
}


def _encode_argument(arg: Any) -> dict[str, Any]:
    for type_name, fields in _ARGUMENT_FIELDS.items():
        if type(arg).__name__ == type_name:
            payload: dict[str, Any] = {"t": type_name}
            for field in fields:
                payload[field] = getattr(arg, field, None)
            return payload
    raise TypeError(f"cannot serialize argument spec {type(arg).__name__}")


def _decode_argument(entry: dict[str, Any]) -> Any:
    from . import graph_signature as gs

    type_name = entry["t"]
    cls = getattr(gs, type_name)
    fields = _ARGUMENT_FIELDS[type_name]
    kwargs = {field: entry.get(field) for field in fields}
    if type_name == "CustomObjArgument":
        kwargs["fake_val"] = None
    return cls(**kwargs)


def _encode_spec(spec: Any) -> dict[str, Any]:
    return {
        "kind": spec.kind.name,
        "arg": _encode_argument(spec.arg),
        "target": spec.target,
        "persistent": getattr(spec, "persistent", None),
    }


def _build_spec(entry: dict[str, Any]) -> Any:
    from .graph_signature import InputKind, InputSpec, OutputKind, OutputSpec

    if entry["kind"] in InputKind.__members__:
        return InputSpec(
            InputKind[entry["kind"]],
            _decode_argument(entry["arg"]),
            entry.get("target"),
            entry.get("persistent"),
        )
    return OutputSpec(
        OutputKind[entry["kind"]], _decode_argument(entry["arg"]), entry.get("target")
    )


def _encode_call_signature(signature: Any) -> dict[str, Any]:
    if signature is None:
        return None
    return {
        "inputs": [_encode_argument(arg) for arg in signature.inputs],
        "outputs": [_encode_argument(arg) for arg in signature.outputs],
        "in_spec": _treespec_encode(signature.in_spec) if signature.in_spec else None,
        "out_spec": _treespec_encode(signature.out_spec) if signature.out_spec else None,
        "forward_arg_names": signature.forward_arg_names,
    }


def _decode_call_signature(entry: dict[str, Any]) -> Any:
    from .exported_program import ModuleCallSignature
    from ..graph._pytree import TreeSpec

    if entry is None:
        return None
    leaf = TreeSpec(None)
    return ModuleCallSignature(
        inputs=[_decode_argument(arg) for arg in entry["inputs"]],
        outputs=[_decode_argument(arg) for arg in entry["outputs"]],
        in_spec=_treespec_decode(entry["in_spec"]) if entry.get("in_spec") else leaf,
        out_spec=_treespec_decode(entry["out_spec"]) if entry.get("out_spec") else leaf,
        forward_arg_names=entry.get("forward_arg_names"),
    )


# -- dynamic shapes -----------------------------------------------------------


def _encode_dynamic_shapes(spec: Any) -> Any:
    if isinstance(spec, dict):
        return {
            "__map__": [
                [key, _encode_dynamic_shapes(value)] for key, value in spec.items()
            ]
        }
    if isinstance(spec, (list, tuple)):
        wrapped = [_encode_dynamic_shapes(item) for item in spec]
        return {"__tuple__": wrapped} if isinstance(spec, tuple) else wrapped
    from .dynamic_shapes import Dim, _DerivedDim, _StaticDim

    if isinstance(spec, _DerivedDim):
        return {
            "__derived_dim__": {
                "name": spec.__name__,
                "root": spec.root.__name__,
                "scale": spec.scale,
                "offset": spec.offset,
                "min": spec.min,
                "max": spec.max,
            }
        }
    if isinstance(spec, _StaticDim):
        return {"__static_dim__": spec.value}
    if isinstance(spec, Dim):
        return {
            "__dim__": {
                "name": spec.__name__,
                "min": spec.min,
                "max": spec.max,
            }
        }
    return spec


def _decode_dynamic_shapes(value: Any) -> Any:
    from .dynamic_shapes import Dim, _DerivedDim, _StaticDim

    if isinstance(value, dict):
        if "__dim__" in value:
            entry = value["__dim__"]
            return Dim(entry["name"], min=entry["min"], max=entry["max"])
        if "__derived_dim__" in value:
            entry = value["__derived_dim__"]
            root = Dim(entry["root"], min=entry["min"] or 0, max=entry["max"])
            return _DerivedDim(entry["name"], root, entry["scale"], entry["offset"])
        if "__static_dim__" in value:
            return _StaticDim(value["__static_dim__"])
        if "__map__" in value:
            return {key: _decode_dynamic_shapes(item) for key, item in value["__map__"]}
        if "__tuple__" in value:
            return tuple(_decode_dynamic_shapes(item) for item in value["__tuple__"])
        return {key: _decode_dynamic_shapes(item) for key, item in value.items()}
    if isinstance(value, list):
        return [_decode_dynamic_shapes(item) for item in value]
    return value


# -- program document ----------------------------------------------------------


def serialize(
    program: Any,
    opset_version: Any = None,
    pickle_protocol: int = 4,
    serialize_state_dict: bool = True,
    serialize_constants: bool = True,
) -> SerializedArtifact:
    """Serialize a program into pure zero-pickle JSON IR + JSON example inputs."""

    del pickle_protocol, serialize_state_dict, serialize_constants
    graph_module = program.graph_module
    nodes_payload = _encode_graph_nodes(graph_module.graph)

    document = {
        "schema_version": SCHEMA_VERSION,
        "dialect": getattr(program.verifier, "dialect", "STABLE"),
        "graph": {"nodes": nodes_payload},
        "signature": {
            "input_specs": [_encode_spec(spec) for spec in program.graph_signature.input_specs],
            "output_specs": [_encode_spec(spec) for spec in program.graph_signature.output_specs],
        },
        "module_call_graph": [
            {"fqn": entry.fqn, "signature": _encode_call_signature(entry.signature)}
            for entry in program.module_call_graph
        ],
        "range_constraints": {
            str(name): bounds
            for name, bounds in (program.range_constraints or {}).items()
        },
        "equality_constraints": [
            {
                "sites": [[name, int(dim)] for name, dim in constraint.sites],
                "name": constraint.name,
            }
            for constraint in (program.equality_constraints or [])
        ],
        "dynamic_shapes": _encode_dynamic_shapes(program.dynamic_shapes),
        "meta": {
            "num_mutations": graph_module.meta.get("num_mutations", 0),
            "in_spec": _treespec_encode(graph_module.meta["in_spec"])
            if graph_module.meta.get("in_spec") is not None
            else None,
            "out_spec": _treespec_encode(graph_module.meta["out_spec"])
            if graph_module.meta.get("out_spec") is not None
            else None,
        },
        "opset_version": opset_version or {},
    }
    example_payload = _encode_value(dict(program.example_inputs), set())
    artifact = SerializedArtifact(
        exported_program=json.dumps(document).encode("utf-8"),
        example_inputs=json.dumps(example_payload).encode("utf-8"),
    )
    return artifact


def deserialize(
    artifact: Any,
    state_dict: Mapping[str, Any] | None = None,
    constants: Mapping[str, Any] | None = None,
    example_inputs: Any = None,
) -> Any:
    """Rebuild a program from :func:`serialize` zero-pickle artifacts."""

    import tensorplay as tp
    from ..graph import Graph, GraphModule
    from .exported_program import EqualityConstraint, ExportedProgram, ModuleCallEntry
    from .graph_signature import ExportGraphSignature

    if isinstance(artifact, SerializedArtifact):
        document = json.loads(artifact.exported_program.decode("utf-8"))
        if artifact.example_inputs:
            examples = _decode_value(
                json.loads(artifact.example_inputs.decode("utf-8")), {}
            )
        else:
            examples = {}
    elif isinstance(artifact, (bytes, bytearray)):
        document = json.loads(bytes(artifact).decode("utf-8"))
        examples = dict(example_inputs) if isinstance(example_inputs, Mapping) else {}
    elif isinstance(artifact, Mapping):
        document = artifact
        examples = dict(example_inputs) if isinstance(example_inputs, Mapping) else {}
    else:
        raise TypeError(f"unsupported artifact type {type(artifact).__name__}")

    if int(document.get("schema_version", 0)) != SCHEMA_VERSION:
        raise ValueError(
            f"archive schema version {document.get('schema_version')!r} is not "
            f"supported (expected {SCHEMA_VERSION})"
        )

    state = dict(state_dict or {})
    const_values = dict(constants or {})

    graph = Graph()
    nodes: dict[str, Any] = {}
    state_targets: dict[str, tuple[str, str]] = {}

    for spec_entry in document["signature"]["input_specs"]:
        target = spec_entry.get("target")
        if target and spec_entry["kind"] in {"PARAMETER", "BUFFER", "CONSTANT_TENSOR", "CUSTOM_OBJ"}:
            state_targets[spec_entry["arg"]["name"]] = (
                target,
                spec_entry["kind"],
            )

    for entry in document["graph"]["nodes"]:
        op = entry["op"]
        target = _decode_target(op, entry["target"])
        args = _decode_value(entry["args"], nodes)
        kwargs = _decode_value(entry["kwargs"], nodes)
        name = entry["name"]
        if op == "output":
            node = graph.create_node("output", target, tuple(args), dict(kwargs), name=name)
        elif op == "placeholder" and name in state_targets:
            # flat-lifted capture: state enters as a placeholder
            node = graph.create_node("placeholder", name, tuple(args), dict(kwargs), name=name)
        else:
            node = graph.create_node(op, target, tuple(args), dict(kwargs), name=name)
        nodes[name] = node

    root = tp.nn.Module()
    for entry in document["signature"]["input_specs"]:
        kind = entry["kind"]
        target = entry.get("target")
        if kind not in {"PARAMETER", "BUFFER", "CONSTANT_TENSOR", "CUSTOM_OBJ"}:
            continue
        if not target:
            continue
        if target in state:
            value = state[target]
        elif target in const_values:
            value = const_values[target]
        else:
            raise KeyError(
                f"no serialized value for {kind.lower()} {target!r}; supply it "
                f"via state_dict or constants"
            )
        _assign_state(root, target, value)

    for node in graph.nodes:
        if node.op != "get_attr":
            continue
        target = str(node.target)
        if target in state or target in const_values:
            continue
        raise KeyError(
            f"no serialized value for attribute {target!r}; supply it via "
            f"state_dict or constants"
        )

    graph_module = GraphModule(root, graph, None)
    meta = document.get("meta", {})
    graph_module.meta["num_mutations"] = int(meta.get("num_mutations", 0) or 0)
    if meta.get("in_spec"):
        graph_module.meta["in_spec"] = _treespec_decode(meta["in_spec"])
    if meta.get("out_spec"):
        graph_module.meta["out_spec"] = _treespec_decode(meta["out_spec"])

    signature = ExportGraphSignature(
        input_specs=[_build_spec(entry) for entry in document["signature"]["input_specs"]],
        output_specs=[_build_spec(entry) for entry in document["signature"]["output_specs"]],
    )
    program = ExportedProgram(
        graph_module=graph_module,
        graph_signature=signature,
        example_inputs=examples or {},
        dynamic_shapes=_decode_dynamic_shapes(document.get("dynamic_shapes")),
        module_call_graph=[
            ModuleCallEntry(entry["fqn"], _decode_call_signature(entry["signature"]))
            for entry in document.get("module_call_graph", [])
        ],
        range_constraints={
            key: value for key, value in document.get("range_constraints", {}).items()
        },
        equality_constraints=[
            EqualityConstraint(
                tuple((name, int(dim)) for name, dim in entry["sites"]),
                name=entry.get("name"),
            )
            for entry in document.get("equality_constraints", [])
        ],
    )
    return program


def _assign_state(root: Any, target: str, value: Any) -> None:
    import tensorplay as tp

    parent_name, _, leaf = target.rpartition(".")
    parent: Any = root
    if parent_name:
        parent = _ensure_parent(root, parent_name)
    if isinstance(value, tp.nn.Parameter):
        parent.register_parameter(leaf, value)
    elif hasattr(value, "shape") and hasattr(value, "requires_grad"):
        parent.register_buffer(leaf, value)
    else:
        setattr(parent, leaf, value)


def _ensure_parent(root: Any, path: str) -> Any:
    import tensorplay as tp

    parent: Any = root
    for atom in path.split("."):
        child = getattr(parent, atom, None)
        if child is None:
            child = tp.nn.Module()
            setattr(parent, atom, child)
        parent = child
    return parent


try:
    from ..graph.node import Node as _NodeType
    from ..graph.proxy import Proxy as _ProxyType

    _NODE_VALUE = (_NodeType, _ProxyType)
except Exception:  # pragma: no cover - import ordering safety
    _NODE_VALUE = ()
