"""Module views and argument adapters for exported graphs."""

from __future__ import annotations

import abc
import copy
from typing import Any

from ..graph._pytree import TreeSpec, tree_flatten, tree_unflatten
from ..nn import Module as _Module
from .exported_program import ExportedProgram

__all__ = [
    "FlatArgsAdapter",
    "InterpreterModule",
    "UnflattenedModule",
    "unflatten",
]


class InterpreterModule:
    """A module that executes its graph through the stepwise interpreter.

    Interpreted execution gives precise per-node error reporting, which makes
    unflattened hierarchies easier to debug than generated executors.
    """

    def __init__(self, graph_module: Any, ty: str | None = None) -> None:
        from ..graph import GraphModule

        if not isinstance(graph_module, GraphModule):
            raise TypeError(
                f"expected a GraphModule, got {type(graph_module).__name__}"
            )
        self.graph_module = graph_module
        self.graph = graph_module.graph
        self._ty = ty

    @property
    def ty(self) -> str | None:
        return self._ty

    def forward(self, *args: Any, **kwargs: Any) -> Any:
        from ..graph import Interpreter

        raw = Interpreter(self.graph_module).run(*args)
        from .exported_program import _strip_mutation_outputs

        return _strip_mutation_outputs(self.graph_module, raw)

    def __call__(self, *args: Any, **kwargs: Any) -> Any:
        return self.forward(*args, **kwargs)

    def print_readable(self, print_output: bool = False) -> str:
        text = f"class {type(self).__name__}({self._ty or 'Module'}):" if self._ty else ""
        body = self.graph_module.print_readable()
        text = f"{text}\n{body}" if text else body
        if print_output:
            print(text)
        return text

    def __repr__(self) -> str:
        return f"InterpreterModule(ty={self._ty!r})"


class FlatArgsAdapter(abc.ABC):
    """Adapt one flattened argument layout into another layout."""

    @abc.abstractmethod
    def adapt(
        self,
        target_spec: TreeSpec,
        input_spec: TreeSpec,
        input_args: list[Any],
        metadata: dict[str, Any] | None = None,
        obj: Any | None = None,
    ) -> list[Any]:
        raise NotImplementedError

    def get_flat_arg_paths(self) -> list[str]:
        return []


class _TreeAdapter(FlatArgsAdapter):
    def __init__(self, target_spec: TreeSpec) -> None:
        self.target_spec = target_spec

    def adapt(
        self,
        target_spec: TreeSpec,
        input_spec: TreeSpec,
        input_args: list[Any],
        metadata: dict[str, Any] | None = None,
        obj: Any | None = None,
    ) -> list[Any]:
        del metadata, obj
        value = tree_unflatten(input_args, input_spec)
        flat, actual_spec = tree_flatten(value)
        if actual_spec != input_spec:
            raise ValueError("input values do not match the supplied tree specification")
        if target_spec != self.target_spec:
            raise ValueError("target specification does not match this adapter")
        return list(tree_flatten(tree_unflatten(flat, target_spec))[0])


class _FrameModule(_Module):
    """A reconstructed module whose body is one frame of the flat graph."""

    def __init__(self, graph_module: Any, ty: str | None = None) -> None:
        super().__init__()
        self.graph_module = graph_module
        self._ty = ty
        root = graph_module.root
        for target_mod in (self, graph_module):
            if hasattr(root, "_parameters"):
                target_mod.__dict__["_parameters"] = root._parameters
            if hasattr(root, "_buffers"):
                target_mod.__dict__["_buffers"] = root._buffers
            if hasattr(root, "_non_persistent_buffers_set"):
                target_mod.__dict__["_non_persistent_buffers_set"] = (
                    root._non_persistent_buffers_set
                )

    @property
    def root(self) -> Any:
        return self.graph_module.root

    def __getattr__(self, name: str) -> Any:
        try:
            return super().__getattr__(name)
        except AttributeError:
            graph_module = self.__dict__.get("graph_module")
            if graph_module is not None:
                return getattr(graph_module.root, name)
            raise

    def forward(self, *args: Any, **kwargs: Any) -> Any:
        return self.graph_module(*args, **kwargs)

    def __call__(self, *args: Any, **kwargs: Any) -> Any:
        return self.forward(*args, **kwargs)

    def print_readable(self, print_output: bool = False) -> str:
        text = self.graph_module.print_readable()
        if print_output:
            print(text)
        return text

    def __repr__(self) -> str:
        return f"_FrameModule(ty={self._ty!r})"


def _contains_recorded_node(value: Any, name_to_node: dict[str, Any]) -> bool:
    if isinstance(value, str) and value in name_to_node:
        return True
    if isinstance(value, (tuple, list)):
        return any(_contains_recorded_node(item, name_to_node) for item in value)
    if isinstance(value, dict):
        return any(_contains_recorded_node(item, name_to_node) for item in value.values())
    return False


def _extract_call_literals(
    record: dict[str, Any], name_to_node: dict[str, Any]
) -> tuple[dict[int, Any], dict[str, Any], frozenset[str]]:
    pos_literals: dict[int, Any] = {}
    for idx, val in enumerate(record.get("args", ())):
        if not _contains_recorded_node(val, name_to_node):
            pos_literals[idx] = val
    kw_literals: dict[str, Any] = {}
    kw_keys: set[str] = set()
    for key, val in record.get("kwargs", {}).items():
        kw_keys.add(key)
        if not _contains_recorded_node(val, name_to_node):
            kw_literals[key] = val
    return pos_literals, kw_literals, frozenset(kw_keys)


def _literal_equal(actual: Any, expected: Any) -> bool:
    if isinstance(expected, bool) or isinstance(actual, bool):
        return type(actual) is type(expected) and actual == expected
    if expected is None or actual is None:
        return actual is expected
    try:
        return bool(actual == expected)
    except Exception:
        return False


def _call_matches(
    sig: Any,
    literals: tuple[dict[int, Any], dict[str, Any], frozenset[str]],
    args: tuple[Any, ...],
    kwargs: dict[str, Any],
    *,
    strict_kwargs: bool,
) -> bool:
    if not _signature_accepts(sig, args, kwargs):
        return False
    pos_literals, kw_literals, kw_keys = literals
    if strict_kwargs and frozenset(kwargs.keys()) != kw_keys:
        return False
    for pos, expected in pos_literals.items():
        if pos >= len(args) or not _literal_equal(args[pos], expected):
            return False
    for key, expected in kw_literals.items():
        if key in kwargs:
            if not _literal_equal(kwargs[key], expected):
                return False
        elif strict_kwargs:
            return False
    return True


class _FrameModuleDispatcher(_Module):
    """Dispatches repeated invocations of a submodule to per-call frames.

    When a submodule is called more than once during capture (potentially with
    different argument counts, keyword arguments, or control-flow branches),
    each invocation is reconstructed as its own frame graph while parameters,
    buffers, and child submodules are shared on this container.
    """

    def __init__(
        self,
        call_modules: list[_FrameModule],
        shared_root: Any,
        ty: str | None = None,
        call_literals: list[tuple[dict[int, Any], dict[str, Any], frozenset[str]]] | None = None,
    ) -> None:
        super().__init__()
        self.__dict__["_call_modules"] = list(call_modules)
        self.__dict__["_shared_root"] = shared_root
        self.__dict__["_call_index"] = 0
        self.__dict__["_ty"] = ty
        self.__dict__["_call_signatures"] = [
            _module_call_signature(mod.graph_module) for mod in call_modules
        ]
        self.__dict__["_call_literals"] = (
            list(call_literals)
            if call_literals is not None
            else [({}, {}, frozenset()) for _ in call_modules]
        )
        # Share parameter/buffer storage directly across this dispatcher,
        # shared_root, and every per-call GraphModule so reassignments and
        # load_state_dict(..., assign=True) propagate to every call frame.
        targets = [self]
        for cm in self.__dict__["_call_modules"]:
            targets.append(cm)
            targets.append(cm.graph_module)
            if hasattr(cm.graph_module, "_root"):
                cm.graph_module.__dict__["_root"] = shared_root
        for target_mod in targets:
            if hasattr(shared_root, "_parameters"):
                target_mod.__dict__["_parameters"] = shared_root._parameters
            if hasattr(shared_root, "_buffers"):
                target_mod.__dict__["_buffers"] = shared_root._buffers
            if hasattr(shared_root, "_non_persistent_buffers_set"):
                target_mod.__dict__["_non_persistent_buffers_set"] = (
                    shared_root._non_persistent_buffers_set
                )
        for name, value in shared_root.__dict__.items():
            if name.startswith("_"):
                continue
            if name not in self.__dict__ and name not in self._parameters and name not in self._buffers and name not in self._modules:
                self.__dict__[name] = value

    @property
    def root(self) -> Any:
        return self._shared_root

    @property
    def graph_module(self) -> Any:
        return self._call_modules[0].graph_module

    def _reset_dispatch(self) -> None:
        self.__dict__["_call_index"] = 0

    def __getattr__(self, name: str) -> Any:
        try:
            return super().__getattr__(name)
        except AttributeError:
            shared_root = self.__dict__.get("_shared_root")
            if shared_root is not None and hasattr(shared_root, name):
                return getattr(shared_root, name)
            raise

    def forward(self, *args: Any, **kwargs: Any) -> Any:
        modules = self.__dict__["_call_modules"]
        sigs = self.__dict__["_call_signatures"]
        lits = self.__dict__["_call_literals"]
        idx = self.__dict__["_call_index"]
        n = len(modules)
        order = [(idx + offset) % n for offset in range(n)]
        chosen = None
        for cand in order:
            if _call_matches(sigs[cand], lits[cand], args, kwargs, strict_kwargs=True):
                chosen = cand
                break
        if chosen is None:
            for cand in order:
                if _call_matches(sigs[cand], lits[cand], args, kwargs, strict_kwargs=False):
                    chosen = cand
                    break
        if chosen is None:
            for cand in order:
                if _signature_accepts(sigs[cand], args, kwargs):
                    chosen = cand
                    break
        if chosen is None:
            chosen = idx % n
        self.__dict__["_call_index"] = (chosen + 1) % n
        try:
            return modules[chosen](*args, **kwargs)
        except Exception:
            self.__dict__["_call_index"] = 0
            raise

    def __call__(self, *args: Any, **kwargs: Any) -> Any:
        return self.forward(*args, **kwargs)

    def print_readable(self, print_output: bool = False) -> str:
        sections = [
            f"# call {idx}\n{mod.print_readable(print_output=False)}"
            for idx, mod in enumerate(self.__dict__["_call_modules"])
        ]
        text = "\n".join(sections)
        if print_output:
            print(text)
        return text

    def __repr__(self) -> str:
        return (
            f"_FrameModuleDispatcher(calls={len(self.__dict__['_call_modules'])}, "
            f"ty={self.__dict__['_ty']!r})"
        )


def _module_call_signature(graph_module: Any) -> Any:
    import inspect

    fn = getattr(graph_module, "_compiled_forward", None) or getattr(
        graph_module, "forward", None
    )
    if fn is None:
        return None
    try:
        sig = inspect.signature(fn)
    except (TypeError, ValueError):
        return None
    params = list(sig.parameters.values())
    if params and params[0].name == "self":
        return sig.replace(parameters=params[1:])
    return sig


def _signature_accepts(sig: Any, args: tuple[Any, ...], kwargs: dict[str, Any]) -> bool:
    if sig is None:
        return True
    try:
        sig.bind(*args, **kwargs)
        return True
    except TypeError:
        return False


def _reset_dispatchers(root: Any) -> None:
    seen: set[int] = set()
    stack = [root]
    while stack:
        current = stack.pop()
        obj_id = id(current)
        if obj_id in seen:
            continue
        seen.add(obj_id)
        if isinstance(current, _FrameModuleDispatcher):
            current._reset_dispatch()
            for cm in current.__dict__.get("_call_modules", ()):
                stack.append(cm.root)
        modules = getattr(current, "_modules", None)
        if isinstance(modules, dict):
            stack.extend(m for m in modules.values() if m is not None)
        gm = getattr(current, "graph_module", None)
        if gm is not None and gm is not current:
            stack.append(gm)
        child_root = getattr(current, "root", None)
        if child_root is not None and child_root is not current:
            stack.append(child_root)


def _node_owner(node: Any) -> str:
    """Qualified path of the module whose forward produced ``node``."""

    if node.op == "get_attr":
        return str(node.target).rpartition(".")[0]
    stack = node.meta.get("nn_module_stack")
    return stack[-1] if stack else ""


def _direct_child_for(
    node: Any, fqn: str, calls_by_fqn: dict[str, list[dict[str, Any]]]
) -> str | None:
    """Direct child FQN of ``fqn`` containing ``node``, if recorded."""

    if node.op == "get_attr":
        owner = str(node.target).rpartition(".")[0]
        if owner == fqn:
            return None
        prefix = f"{fqn}." if fqn else ""
        if prefix and not owner.startswith(prefix):
            return None
        rest = owner[len(prefix):]
        parts = rest.split(".")
        acc = fqn
        for part in parts:
            acc = f"{acc}.{part}" if acc else part
            if acc in calls_by_fqn:
                return acc
        return None
    stack = node.meta.get("nn_module_stack") or ()
    if not stack:
        return None
    if not fqn:
        for entry in stack:
            if entry in calls_by_fqn:
                return entry
        return None
    try:
        idx = stack.index(fqn)
    except ValueError:
        return None
    for entry in stack[idx + 1:]:
        if entry in calls_by_fqn:
            return entry
    return None


def _collect_record_nodes(
    value: Any, name_to_node: dict[str, Any], out: list[Any]
) -> None:
    if isinstance(value, str):
        node = name_to_node.get(value)
        if node is not None:
            out.append(node)
    elif isinstance(value, (tuple, list)):
        for item in value:
            _collect_record_nodes(item, name_to_node, out)
    elif isinstance(value, dict):
        for item in value.values():
            _collect_record_nodes(item, name_to_node, out)
    elif hasattr(value, "op") and hasattr(value, "name"):
        out.append(value)


def _find_child_record(
    child_fqn: str,
    requested_name: str,
    calls_by_fqn: dict[str, list[dict[str, Any]]],
) -> tuple[int, dict[str, Any]]:
    records = calls_by_fqn[child_fqn]
    for index, child_record in enumerate(records):
        if requested_name in child_record["result"]:
            return index, child_record
    return 0, records[0]


def _unflatten_nodes(leaves: list[Any], spec: Any) -> Any:
    """Rebuild a node structure shaped like ``spec`` from flat leaves."""

    def build(current: Any, iterator: Any) -> Any:
        if current.type is None:
            return next(iterator)
        children = [build(child, iterator) for child in current.children_specs]
        if current.type is dict:
            return dict(zip(current.context, children))
        if current.type is list:
            return list(children)
        if current.type is tuple:
            return tuple(children)
        if isinstance(current.type, type) and issubclass(current.type, tuple):
            if hasattr(current.type, "_make"):
                return current.type._make(children)
            return current.type(*children)
        raise TypeError(f"cannot rebuild tree node of type {current.type!r}")

    return build(spec, iter(leaves))


def _map_value_tree(value: Any, map_node: Any) -> Any:
    """Apply a node mapping across a structured value tree."""

    if isinstance(value, tuple):
        return tuple(_map_value_tree(item, map_node) for item in value)
    if isinstance(value, list):
        return [_map_value_tree(item, map_node) for item in value]
    if isinstance(value, dict):
        return {key: _map_value_tree(item, map_node) for key, item in value.items()}
    return map_node(value)


def _frame_module_for(
    fqn: str,
    frame_nodes: list[Any],
    record: dict[str, Any],
    calls_by_fqn: dict[str, list[dict[str, Any]]],
    graph: Any,
    name_to_node: dict[str, Any],
    state_root: Any,
    user_signature: Any,
    output_value: Any,
    shared_root: Any | None = None,
) -> Any:
    """Assemble one module frame from one recorded invocation slice of the flat graph.

    ``output_value`` is the structured return value for this frame: the
    output subtree for the root frame, or the recorded result-node names for
    a child frame.
    """

    import operator as _operator

    import tensorplay as tp
    from ..graph import Graph, GraphModule
    from ..graph.node import Node as _NodeType

    _NODE_TYPES = (_NodeType,)

    sub = Graph()
    val_map: dict[Any, Any] = {}
    external: dict[Any, Any] = {}
    child_results: dict[tuple[str, int], tuple[Any, ...]] = {}

    def bind_nested_placeholder(spec_val: Any, ph_node: Any) -> None:
        if isinstance(spec_val, str) and spec_val in name_to_node:
            orig = name_to_node[spec_val]
            if orig not in external:
                external[orig] = ph_node
        elif isinstance(spec_val, (tuple, list)):
            for idx, item in enumerate(spec_val):
                elem = sub.create_node("call_function", _operator.getitem, (ph_node, idx))
                bind_nested_placeholder(item, elem)
        elif isinstance(spec_val, dict):
            for key, item in spec_val.items():
                elem = sub.create_node("call_function", _operator.getitem, (ph_node, key))
                bind_nested_placeholder(item, elem)

    def placeholder_for(node: Any, name: str, default: Any = None, *, has_default: bool = False) -> Any:
        if node not in external:
            args = (default,) if has_default else ()
            external[node] = sub.create_node("placeholder", name, args, name=name)
        return external[node]

    if fqn:
        used_names: set[str] = set()
        for index, value in enumerate(record["args"]):
            ph_name = f"arg_{index}"
            used_names.add(ph_name)
            ph = sub.create_node("placeholder", ph_name, (), name=ph_name)
            bind_nested_placeholder(value, ph)
        for key, value in record["kwargs"].items():
            ph_name = key if key not in used_names else f"{key}_kw"
            used_names.add(ph_name)
            default_val = None if (isinstance(value, str) and value in name_to_node) else value
            ph = sub.create_node("placeholder", ph_name, (default_val,), name=ph_name)
            bind_nested_placeholder(value, ph)
    else:
        for node in graph.placeholders:
            has_def = bool(node.args)
            default = node.args[0] if has_def else None
            placeholder_for(node, node.name, default, has_default=has_def)

    # Identify the exact subset of nodes and direct child calls belonging to
    # this invocation via backward reachability from its outputs to its inputs.
    boundary_nodes = set(external.keys())
    output_roots: list[Any] = []
    _collect_record_nodes(output_value, name_to_node, output_roots)

    owned_nodes: set[Any] = set()
    child_first_result: dict[Any, tuple[str, int]] = {}
    if fqn:
        visited: set[Any] = set()
        queue: list[Any] = list(output_roots)
        while queue:
            cur = queue.pop()
            if cur is None or cur in visited:
                continue
            visited.add(cur)
            if cur in boundary_nodes or cur.op in {"placeholder", "output"}:
                continue
            if _node_owner(cur) == fqn:
                owned_nodes.add(cur)
                for inp in cur.all_input_nodes:
                    if inp not in visited:
                        queue.append(inp)
                continue
            child_fqn = _direct_child_for(cur, fqn, calls_by_fqn)
            if child_fqn is not None:
                rec_idx, child_rec = _find_child_record(child_fqn, cur.name, calls_by_fqn)
                first_res = None
                for res_name in child_rec["result"]:
                    res_node = name_to_node.get(res_name)
                    if res_node is not None:
                        first_res = res_node
                        break
                if first_res is not None and first_res not in child_first_result:
                    child_first_result[first_res] = (child_fqn, rec_idx)
                child_inputs: list[Any] = []
                _collect_record_nodes(child_rec["args"], name_to_node, child_inputs)
                _collect_record_nodes(child_rec["kwargs"], name_to_node, child_inputs)
                for inp in child_inputs:
                    if inp not in visited:
                        queue.append(inp)
    else:
        for node in graph.nodes:
            if node.op in {"output", "placeholder"}:
                continue
            if _node_owner(node) == "":
                owned_nodes.add(node)
        for child_fqn, child_records in calls_by_fqn.items():
            if "." in child_fqn:
                continue
            for rec_idx, child_rec in enumerate(child_records):
                for res_name in child_rec["result"]:
                    res_node = name_to_node.get(res_name)
                    if res_node is None or res_node.op in {"placeholder", "output"}:
                        continue
                    stack = res_node.meta.get("nn_module_stack") or ()
                    if _node_owner(res_node) == child_fqn or child_fqn in stack:
                        child_first_result.setdefault(res_node, (child_fqn, rec_idx))
                        break

    def _map_arg_value(value: Any) -> Any:
        if isinstance(value, _NODE_TYPES):
            return _map_node(value)
        if isinstance(value, str) and value in name_to_node:
            return _map_node(name_to_node[value])
        if isinstance(value, tuple):
            return tuple(_map_arg_value(item) for item in value)
        if isinstance(value, list):
            return [_map_arg_value(item) for item in value]
        if isinstance(value, dict):
            return {k: _map_arg_value(v) for k, v in value.items()}
        return value

    def child_call_for(owner: str, requested: Any, record_index: int | None = None) -> Any:
        """Emit the submodule call site that produced ``requested``.

        A module invoked several times yields one call site per recorded
        invocation; sites are keyed by ``(owner, record_index)``.
        """

        requested_name = requested.name if hasattr(requested, "name") else requested
        if record_index is None:
            record_index, child_record = _find_child_record(
                owner, requested_name, calls_by_fqn
            )
        else:
            child_record = calls_by_fqn[owner][record_index]
        cache_key = (owner, record_index)
        if cache_key in child_results:
            return child_results[cache_key]
        args = tuple(_map_arg_value(value) for value in child_record["args"])
        kwargs = {
            key: _map_arg_value(value)
            for key, value in child_record["kwargs"].items()
        }
        target = owner[len(fqn) + 1:] if fqn else owner
        call_node = sub.create_node("call_module", target, args, kwargs)
        if len(child_record["result"]) > 1:
            results = tuple(
                sub.create_node("call_function", _operator.getitem, (call_node, index))
                for index in range(len(child_record["result"]))
            )
        elif len(child_record["result"]) == 1:
            results = (call_node,)
        else:
            results = ()
        for name, mapped in zip(child_record["result"], results):
            node = name_to_node.get(name)
            if node is not None:
                val_map[node] = mapped
        child_results[cache_key] = results
        return results

    def _map_node(node: Any) -> Any:
        if node in val_map:
            return val_map[node]
        if node in external:
            return external[node]
        child_fqn = _direct_child_for(node, fqn, calls_by_fqn)
        if child_fqn is not None:
            child_call_for(child_fqn, node)
            if node in val_map:
                return val_map[node]
        owner = _node_owner(node)
        descendant = (not fqn) or owner.startswith(f"{fqn}.")
        if owner != fqn and descendant and owner in calls_by_fqn:
            child_call_for(owner, node)
            if node in val_map:
                return val_map[node]
        raise NotImplementedError(
            f"node {node.name!r} (owned by {owner!r}) crosses the boundary of "
            f"module {fqn!r} without passing through its call signature"
        )

    # Emit owned nodes and direct child calls in original topological order so
    # repeated calls to a multi-topology submodule preserve exact invocation
    # order even if downstream consumers reference outputs out of order.
    for node in graph.nodes:
        if node.op in {"output", "placeholder"}:
            continue
        if node in child_first_result:
            child_fqn, rec_idx = child_first_result[node]
            child_call_for(child_fqn, node, record_index=rec_idx)
        if node not in owned_nodes:
            continue
        if node in val_map:
            continue
        target = node.target
        if node.op == "get_attr" and fqn:
            target = str(node.target)[len(fqn) + 1:]
        copied = sub.node_copy(node, _map_node)
        if node.op == "get_attr":
            copied.target = target
        val_map[node] = copied

    def finish(value: Any) -> Any:
        if isinstance(value, _NODE_TYPES):
            return _map_node(value)
        if isinstance(value, str) and value in name_to_node:
            return _map_node(name_to_node[value])
        if isinstance(value, (tuple, list, dict)):
            return _map_value_tree(value, finish)
        return value

    sub.output(finish(output_value))

    frame_root = shared_root if shared_root is not None else tp.nn.Module()
    prefix = f"{fqn}." if fqn else ""
    for node in frame_nodes:
        if node.op != "get_attr":
            continue
        target = str(node.target)
        if not target.startswith(prefix):
            continue
        src_parent: Any = state_root
        atoms = target.split(".")
        for atom in atoms[:-1]:
            src_parent = getattr(src_parent, atom)
        value = getattr(src_parent, atoms[-1])
        is_buffer = atoms[-1] in getattr(src_parent, "_buffers", {})
        is_persistent = atoms[-1] not in getattr(
            src_parent, "_non_persistent_buffers_set", set()
        )
        relative = target[len(prefix):]
        parent_name, _, leaf = relative.rpartition(".")
        parent: Any = frame_root
        if parent_name:
            for atom in parent_name.split("."):
                child = getattr(parent, atom, None)
                if child is None:
                    child = tp.nn.Module()
                    setattr(parent, atom, child)
                parent = child
        if is_buffer and hasattr(parent, "register_buffer"):
            if parent._buffers.get(leaf) is not value:
                parent.register_buffer(leaf, value, persistent=is_persistent)
        elif getattr(parent, leaf, None) is not value:
            setattr(parent, leaf, value)

    # Graph construction needs every direct call target to exist on the
    # frame root.  The hierarchy is attached after all frame graphs compile,
    # so temporary module objects reserve those names during construction.
    for child_fqn in calls_by_fqn:
        if not child_fqn:
            continue
        parent_name, _, leaf = child_fqn.rpartition(".")
        if parent_name != fqn:
            continue
        if getattr(frame_root, leaf, None) is None:
            setattr(frame_root, leaf, tp.nn.Module())

    signature = user_signature if not fqn else None
    graph_module = GraphModule(frame_root, sub, signature)
    return graph_module if not fqn else _FrameModule(graph_module)


def _flat_output_names(graph: Any) -> list[str]:
    leaves: list[str] = []
    stack = [graph.output_node.args[0]]
    while stack:
        item = stack.pop(0)
        if isinstance(item, (tuple, list)):
            stack.extend(item)
        elif isinstance(item, dict):
            stack.extend(item.values())
        elif hasattr(item, "name"):
            leaves.append(item.name)
        else:
            leaves.append(str(item))
    return leaves


def _rebuild_hierarchy(program: ExportedProgram) -> Any:
    """Reconstruct the module hierarchy from recorded call boundaries."""

    import tensorplay as tp

    records = program.graph_module.meta.get("module_calls") or []
    if not records:
        return None
    base = program.module()
    graph = base.graph
    mutation_count = int(program.graph_module.meta.get("num_mutations", 0) or 0)
    if mutation_count > 0:
        graph = copy.deepcopy(graph)
        leaves: list[Any] = []
        stack = [graph.output_node.args[0]]
        while stack:
            item = stack.pop(0)
            if isinstance(item, (tuple, list)):
                stack.extend(item)
            elif isinstance(item, dict):
                stack.extend(item.values())
            else:
                leaves.append(item)
        user_spec = program.graph_module.meta.get("out_spec")
        if user_spec is not None:
            user_value = _unflatten_nodes(leaves[mutation_count:], user_spec)
        else:
            rest = leaves[mutation_count:]
            user_value = rest[0] if len(rest) == 1 else tuple(rest)
        graph.output(user_value)

    calls_by_fqn: dict[str, list[dict[str, Any]]] = {}
    for record in records:
        calls_by_fqn.setdefault(record["fqn"], []).append(record)

    name_to_node = {node.name: node for node in graph.nodes}
    frames: dict[str, list[Any]] = {}
    for node in graph.nodes:
        if node.op in {"output", "placeholder"}:
            continue
        frames.setdefault(_node_owner(node), []).append(node)

    user_signature = program.graph_module.meta.get("user_signature")
    built: dict[str, Any] = {}
    for fqn in sorted(calls_by_fqn, key=lambda f: (f.count("."), f), reverse=True):
        group = calls_by_fqn[fqn]
        if len(group) == 1:
            record = group[0]
            results: Any = record["result"]
            if len(results) == 1:
                results = results[0]
            elif len(results) > 1:
                results = tuple(results)
            built[fqn] = _frame_module_for(
                fqn,
                frames.get(fqn, []),
                record,
                calls_by_fqn,
                graph,
                name_to_node,
                base.root,
                user_signature,
                results,
            )
        else:
            shared_root = tp.nn.Module()
            call_modules: list[_FrameModule] = []
            call_literals: list[tuple[dict[int, Any], dict[str, Any], frozenset[str]]] = []
            for record in group:
                results = record["result"]
                if len(results) == 1:
                    results = results[0]
                elif len(results) > 1:
                    results = tuple(results)
                call_mod = _frame_module_for(
                    fqn,
                    frames.get(fqn, []),
                    record,
                    calls_by_fqn,
                    graph,
                    name_to_node,
                    base.root,
                    user_signature,
                    results,
                    shared_root=shared_root,
                )
                call_modules.append(call_mod)
                call_literals.append(_extract_call_literals(record, name_to_node))
            built[fqn] = _FrameModuleDispatcher(
                call_modules, shared_root, call_literals=call_literals
            )

    root_record = {
        "args": [node.name for node in graph.placeholders],
        "kwargs": {},
        "result": [],
    }
    root_graph_module = _frame_module_for(
        "",
        frames.get("", []),
        root_record,
        calls_by_fqn,
        graph,
        name_to_node,
        base.root,
        user_signature,
        graph.output_node.args[0],
    )

    for fqn in sorted(built, key=lambda f: (f.count("."), f)):
        parent_name, _, leaf = fqn.rpartition(".")
        child = built[fqn]
        if parent_name:
            owner = built.get(parent_name)
            if owner is None:
                continue
            if isinstance(owner, _FrameModuleDispatcher):
                setattr(owner, leaf, child)
                setattr(owner.root, leaf, child)
                for call_mod in owner.__dict__["_call_modules"]:
                    setattr(call_mod.root, leaf, child)
                    setattr(call_mod.graph_module, leaf, child)
            else:
                setattr(owner.root, leaf, child)
                setattr(owner.graph_module, leaf, child)
        else:
            setattr(root_graph_module.root, leaf, child)
            setattr(root_graph_module, leaf, child)
    return root_graph_module


class UnflattenedModule:
    """Executable module view retaining the captured root module hierarchy."""

    def __init__(
        self,
        export_module: ExportedProgram,
        flat_args_adapter: FlatArgsAdapter | None = None,
    ) -> None:
        if not isinstance(export_module, ExportedProgram):
            raise TypeError("unflatten expects an ExportedProgram")
        self.exported_program = export_module
        self.graph_signature = copy.deepcopy(export_module.graph_signature)
        self.module_call_graph = copy.deepcopy(export_module.module_call_graph)
        self.range_constraints = copy.deepcopy(export_module.range_constraints)
        self.flat_args_adapter = flat_args_adapter
        rebuilt = None
        if flat_args_adapter is None:
            rebuilt = _rebuild_hierarchy(export_module)
        if rebuilt is not None:
            # hierarchy view: submodule calls are preserved as call_module
            # nodes and attribute access reaches the reconstructed modules
            self.graph_module = rebuilt
        else:
            # flat view: lifted state folded back into module attributes
            self.graph_module = export_module.module()
        self.graph = self.graph_module.graph
        self.root = self.graph_module.root
        self._hierarchical = rebuilt is not None

    def __getattr__(self, name: str) -> Any:
        if name in {"root", "graph_module", "exported_program"}:
            raise AttributeError(name)
        root = self.__dict__.get("root")
        if root is not None:
            return getattr(root, name)
        raise AttributeError(name)

    def forward(self, *args: Any, **kwargs: Any) -> Any:
        if self._hierarchical:
            _reset_dispatchers(self.root)
            try:
                return self.graph_module(*args, **kwargs)
            finally:
                _reset_dispatchers(self.root)
        if self.flat_args_adapter is None:
            return self.exported_program(*args, **kwargs)
        flat, input_spec = tree_flatten((args, kwargs))
        target_spec = getattr(self.flat_args_adapter, "target_spec", input_spec)
        adapted = self.flat_args_adapter.adapt(target_spec, input_spec, list(flat), obj=self)
        values = tree_unflatten(adapted, target_spec)
        if not isinstance(values, tuple) or len(values) != 2:
            raise ValueError("argument adapter must produce an (args, kwargs) tree")
        call_args, call_kwargs = values
        return self.exported_program(*call_args, **call_kwargs)

    def __call__(self, *args: Any, **kwargs: Any) -> Any:
        return self.forward(*args, **kwargs)

    def recompile(self) -> Any:
        return self.graph_module.recompile()

    def print_readable(self, print_output: bool = False) -> str:
        if self._hierarchical:
            sections = []
            for name, module in sorted(self.root.__dict__.items()):
                if hasattr(module, "print_readable"):
                    sections.append(module.print_readable())
            text = self.graph_module.print_readable()
            if sections:
                text = "\n".join([text, *sections])
        else:
            text = self.exported_program.print_readable()
        if print_output:
            print(text)
        return text

    def __repr__(self) -> str:
        return f"UnflattenedModule({self.graph_module!r})"


def unflatten(
    module: ExportedProgram,
    flat_args_adapter: FlatArgsAdapter | None = None,
    preserve_ops: Any = (),
) -> UnflattenedModule:
    """Build an executable module view from an exported program.

    When the capture recorded module call boundaries, the view reconstructs
    the original module hierarchy (attribute access and submodule calls work
    as in the source model).  Otherwise it falls back to the flat view.
    """

    del preserve_ops
    return UnflattenedModule(module, flat_args_adapter)
