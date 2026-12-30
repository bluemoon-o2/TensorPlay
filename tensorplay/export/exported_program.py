"""Executable graph containers and export-time call metadata."""

from __future__ import annotations

import copy
import dataclasses
from collections.abc import Callable, Iterator
from typing import Any, NamedTuple

from ..graph import GraphCaptureError, Graph, GraphModule
from ..graph._pytree import TreeSpec, tree_flatten, tree_unflatten
from .graph_signature import (
    ArgumentSpec,
    ExportGraphSignature,
    GraphSignature,
    InputKind,
    TensorArgument,
)

__all__ = [
    "EqualityConstraint",
    "ExportedProgram",
    "ModuleCallEntry",
    "ModuleCallSignature",
    "Verifier",
    "default_decompositions",
]


@dataclasses.dataclass
class ModuleCallSignature:
    """Calling convention recorded for a module in an exported call graph.

    Attributes:
        inputs (list[ArgumentSpec]): Flattened input argument descriptors.
        outputs (list[ArgumentSpec]): Flattened output argument descriptors.
        in_spec (TreeSpec | None): PyTree specification for reconstructing
            structured ``forward`` arguments.
        out_spec (TreeSpec | None): PyTree specification for reconstructing the
            structured return value.
        forward_arg_names (list[str] | None): Parameter names of the original
            ``forward`` signature, if captured.
    """

    inputs: list[ArgumentSpec]
    outputs: list[ArgumentSpec]
    in_spec: TreeSpec | None = None
    out_spec: TreeSpec | None = None
    forward_arg_names: list[str] | None = None

    def replace_all_uses_with(self, original_node: Any, new_node: Any) -> None:
        """Rename references to ``original_node`` with ``new_node`` across inputs and outputs.

        Args:
            original_node (tensorplay.graph.Node | str): Original node or node name to replace.
            new_node (tensorplay.graph.Node | str): Replacement node or node name.
        """
        old_name = getattr(original_node, "name", original_node)
        new_name = getattr(new_node, "name", new_node)
        for argument in (*self.inputs, *self.outputs):
            if argument.name == old_name:
                argument.name = new_name


@dataclasses.dataclass
class ModuleCallEntry:
    """One entry in :attr:`ExportedProgram.module_call_graph`.

    Attributes:
        fqn (str): Fully qualified submodule path (``""`` for the root module).
        signature (ModuleCallSignature | None): Recorded call signature for the
            submodule, if preserved.
    """

    fqn: str
    signature: ModuleCallSignature | None = None


@dataclasses.dataclass(frozen=True)
class EqualityConstraint:
    """Ties several input sites to one shared dimension size.

    ``sites`` lists every ``(input placeholder name, dim index)`` pair whose
    runtime sizes must stay equal; ``name`` is the symbolic dimension they
    implement when the tie comes from a shared :class:`Dim`, else ``None``.
    """

    sites: tuple[tuple[str, int], ...]
    name: str | None = None

    def __post_init__(self) -> None:
        object.__setattr__(
            self, "sites", tuple((str(item), int(dim)) for item, dim in self.sites)
        )
        if len(self.sites) < 2:
            raise ValueError("an equality constraint needs at least two sites")

    @property
    def dim_pairs(self) -> tuple[tuple[str, int], ...]:
        """tuple[tuple[str, int], ...]: Alias for :attr:`sites`."""
        return self.sites

    def __repr__(self) -> str:
        return f"EqualityConstraint(sites={self.sites!r}, name={self.name!r})"


def _strip_mutation_outputs(graph_module: GraphModule, value: Any) -> Any:
    """Consume mutation outputs so callers observe the user's return value."""

    meta = getattr(graph_module, "meta", {})
    count = int(meta.get("num_mutations", 0) or 0)
    if count <= 0:
        return value
    flat = list(value) if isinstance(value, (tuple, list)) else [value]
    user_leaves = flat[count:]
    out_spec = meta.get("out_spec")
    if out_spec is None:
        return user_leaves[0] if len(user_leaves) == 1 else tuple(user_leaves)
    return tree_unflatten(user_leaves, out_spec)


def _user_output_count(graph_module: GraphModule) -> int:
    return int(getattr(graph_module, "meta", {}).get("num_mutations", 0) or 0)


def _ensure_parent_module(root: Any, path: str) -> Any:
    import tensorplay as tp

    parent: Any = root
    for atom in path.split("."):
        child = getattr(parent, atom, None)
        if child is None:
            child = tp.nn.Module()
            setattr(parent, atom, child)
        parent = child
    return parent


def _unlift_exported_program_lifted_states(program: "ExportedProgram") -> GraphModule:
    """Fold lifted state back into module attributes on a fresh root."""

    import inspect

    import tensorplay as tp
    from ..graph import Graph, GraphModule

    old_graph = program.graph
    state_specs = program._state_specs()
    state_by_name = {spec.arg.name: spec for spec in state_specs}

    root = tp.nn.Module()
    for spec in state_specs:
        value = program._resolve_state_value(spec.target)
        parent_name, _, leaf = str(spec.target).rpartition(".")
        parent = _ensure_parent_module(root, parent_name) if parent_name else root
        if spec.kind is InputKind.PARAMETER:
            parent.register_parameter(leaf, value)
        elif spec.kind is InputKind.BUFFER:
            parent.register_buffer(leaf, value, persistent=spec.persistent is not False)
        else:
            setattr(parent, leaf, value)

    new_graph = Graph()
    val_map: dict[Any, Any] = {}
    examples = program.example_inputs
    user_signature = program.graph_module.meta.get("user_signature")
    # The unlifted module is called with the callable's own arguments, which
    # the user placeholders follow in order; a placeholder renamed away from a
    # builtin (``input`` -> ``input_0``) receives its argument again.
    arguments = iter(user_signature.parameters if user_signature is not None else ())
    for node in old_graph.placeholders:
        spec = state_by_name.get(node.name)
        if spec is not None:
            val_map[node] = new_graph.create_node(
                "get_attr", str(spec.target), name=node.name
            )
        else:
            default = node.args[0] if node.args else inspect.Parameter.empty
            if node.name in examples:
                default = examples[node.name]
            argument = next(arguments, node.name)
            val_map[node] = new_graph.placeholder(argument, default)
    output_value = new_graph.graph_copy(old_graph, val_map)
    new_graph.output(output_value)

    unlifted = GraphModule(root, new_graph, user_signature)
    unlifted.meta = dict(program.graph_module.meta)
    unlifted.meta.pop("state_targets", None)
    if _user_output_count(unlifted) > 0:
        return _UserFacingModule(unlifted)
    return unlifted


class _UserFacingModule(GraphModule):
    """Executable view whose forward returns user outputs only.

    Mutation outputs stay in the captured graph (they are part of the flat
    contract); this wrapper consumes them so callers observe the same return
    structure as the original callable.
    """

    def __init__(self, graph_module: GraphModule) -> None:
        super().__init__(graph_module.root, graph_module.graph, graph_module.signature)
        self.meta = dict(getattr(graph_module, "meta", {}))
        self._mutation_count = int(self.meta.get("num_mutations", 0) or 0)
        self._out_spec = self.meta.get("out_spec")
        self._compiled_forward = getattr(graph_module, "_compiled_forward", None)
        self.__dict__.pop("forward", None)

    def forward(self, *args: Any, **kwargs: Any) -> Any:
        return _strip_mutation_outputs(self, super().forward(*args, **kwargs))


class _CallSpec(NamedTuple):
    in_spec: TreeSpec | None
    out_spec: TreeSpec | None


class _ProgramBindings(NamedTuple):
    """Precomputed input-layout facts used on every program invocation."""

    key: int
    state_specs: tuple[Any, ...]
    state_names: frozenset[str]
    user_placeholders: tuple[str, ...]


class Verifier:
    """Structural checks every captured program must satisfy."""

    dialect = "STABLE"

    def check(self, program: "ExportedProgram") -> None:
        """Validate structural and signature invariants on ``program``.

        Args:
            program (ExportedProgram): Exported program instance to verify.

        Raises:
            GraphCaptureError: If placeholders, lifted state specs, or graph
                structure violate the verifier's invariants.
        """
        graph = program.graph
        signature = program.graph_signature
        placeholders = {node.name for node in graph.placeholders}
        user_specs = [
            spec for spec in signature.input_specs
            if spec.kind is InputKind.USER_INPUT
        ]
        for spec in user_specs:
            if spec.arg.name not in placeholders:
                raise GraphCaptureError(
                    f"input spec {spec.arg.name!r} has no matching placeholder"
                )
        non_user = [
            spec for spec in signature.input_specs
            if spec.kind is not InputKind.USER_INPUT
        ]
        attr_targets = {
            node.target for node in graph.nodes if node.op == "get_attr"
        }
        for spec in non_user:
            if spec.arg.name in placeholders:
                # flat-lifted capture: state enters as placeholders
                continue
            if isinstance(spec.target, str) and spec.target in attr_targets:
                continue
            raise GraphCaptureError(
                f"{spec.kind.name} spec {spec.target!r} is neither a placeholder "
                f"nor a graph attribute"
            )
        flat_outputs = self._flat_outputs(graph)
        output_specs = signature.output_specs
        if len(flat_outputs) != len(output_specs):
            raise GraphCaptureError(
                f"graph produces {len(flat_outputs)} outputs but the signature "
                f"describes {len(output_specs)}"
            )
        for value, spec in zip(flat_outputs, output_specs):
            name = getattr(value, "name", None)
            if name is not None and name != spec.arg.name:
                raise GraphCaptureError(
                    f"output value {name!r} does not match output spec "
                    f"{spec.arg.name!r}"
                )
        mutation_targets = (
            *signature.buffers_to_mutate.values(),
            *signature.parameters_to_mutate.values(),
        )
        state_targets = set(signature.parameters) | set(signature.buffers)
        for target in mutation_targets:
            if target not in state_targets:
                raise GraphCaptureError(
                    f"mutation target {target!r} is not lifted graph state"
                )

    @staticmethod
    def _flat_outputs(graph: Graph) -> list[Any]:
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
        return leaves


@dataclasses.dataclass
class ExportedProgram:
    """A validated graph together with its state and example bindings."""

    graph_module: GraphModule
    graph_signature: ExportGraphSignature | GraphSignature
    example_inputs: dict[str, Any] = dataclasses.field(default_factory=dict)
    dynamic_shapes: Any = None
    module_call_graph: list[ModuleCallEntry] = dataclasses.field(default_factory=list)
    range_constraints: dict[Any, Any] = dataclasses.field(default_factory=dict)
    equality_constraints: list[EqualityConstraint] = dataclasses.field(default_factory=list)
    verifier: Any = None
    _bindings: Any = dataclasses.field(
        default=None, init=False, repr=False, compare=False
    )
    _unlifted: Any = dataclasses.field(
        default=None, init=False, repr=False, compare=False
    )

    def __post_init__(self) -> None:
        if isinstance(self.graph_signature, GraphSignature):
            self.graph_signature = self.graph_signature.to_export_signature()
        if not isinstance(self.graph_signature, ExportGraphSignature):
            raise TypeError("graph_signature must describe an exported graph")
        self.example_inputs = dict(self.example_inputs)
        if self.dynamic_shapes is None:
            self.dynamic_shapes = {}
        self.module_call_graph = list(self.module_call_graph)
        self.range_constraints = dict(self.range_constraints)
        self.equality_constraints = list(self.equality_constraints)
        if self.verifier is None:
            self.verifier = Verifier()

    @property
    def graph(self):
        """tensorplay.graph.Graph: Underlying IR graph of :attr:`graph_module`."""
        return self.graph_module.graph

    @property
    def code(self) -> str:
        """Python source of the captured graph's generated forward."""
        return self.graph_module.graph.python_code()

    @property
    def call_spec(self) -> _CallSpec:
        """_CallSpec: Input and output PyTree specifications for user calls."""
        meta = getattr(self.graph_module, "meta", {})
        return _CallSpec(meta.get("in_spec"), meta.get("out_spec"))

    @property
    def constants(self) -> dict[str, Any]:
        """dict[str, Any]: Shallow copy of lifted non-parameter, non-buffer constants."""
        constants = getattr(self.graph_module, "meta", {}).get("constants", {})
        return dict(constants)

    @property
    def tensor_constants(self) -> dict[str, Any]:
        """Lifted non-parameter, non-buffer tensor values."""
        return self.constants

    def _mutation_count(self) -> int:
        return int(getattr(self.graph_module, "meta", {}).get("num_mutations", 0) or 0)

    def _user_output(self, value: Any) -> Any:
        """Strip mutation outputs from a flattened graph result."""

        return _strip_mutation_outputs(self.graph_module, value)

    def module(self) -> GraphModule:
        """Return a self-contained module with lifted state folded back in.

        The returned module takes only the user arguments: state placeholders
        are rewritten into attribute reads on a fresh module that owns the
        parameter, buffer, and constant values.  The result is cached; pass
        ``rebind`` to drop state changes made through this program view.
        """
        if self._unlifted is not None:
            return self._unlifted
        state_specs = self._state_specs()
        if not state_specs:
            self.graph_module.recompile()
            result = self.graph_module
        else:
            result = _unlift_exported_program_lifted_states(self)
        self._unlifted = result
        return result

    def invalidate_unlifted(self) -> None:
        """Drop the cached unlifted module so the next call rebuilds it."""
        self._unlifted = None

    def __call__(self, *args: Any, **kwargs: Any) -> Any:
        call_kwargs = self._user_call_kwargs(args, kwargs)
        return self._user_output(self.graph_module(**call_kwargs))

    def validate(self) -> None:
        """Lint the graph and run the configured :class:`Verifier` checks.

        Raises:
            GraphCaptureError: If the graph does not have a single output node
                or fails verifier invariants.
        """
        self.graph.lint()
        if len(self.graph.outputs) != 1:
            raise GraphCaptureError("exported graph must have exactly one output")
        verifier = self.verifier
        if verifier is None:
            verifier = Verifier()
        if callable(verifier) and not hasattr(verifier, "check"):
            verifier(self)
        else:
            verifier.check(self)

    def run_decompositions(self, decomp_table: Any = None) -> "ExportedProgram":
        """Return a copied program after applying registered decompositions.

        Entries may be either:

        - Graph-level builders mapping a target (callable, method name, or
          string) to ``builder(graph, node) -> Node``.
        - Tensor-level decompositions (such as entries from
          :func:`tensorplay._decomp.core_decompositions` or
          :func:`tensorplay._decomp.get_decompositions`) mapping an operator
          overload or callable to ``fn(*tensor_args, **tensor_kwargs)``.

        When ``decomp_table`` is ``None``, :func:`default_decompositions` is
        used (combining graph-level rewrites with the core decomposition
        registry).  Nodes without an applicable entry are left untouched.
        """

        is_default_table = decomp_table is None
        if is_default_table:
            decomp_table = default_decompositions()
        if not hasattr(decomp_table, "get"):
            raise TypeError("decomp_table must provide mapping access")
        result = copy.deepcopy(self)
        graph = result.graph
        sample_values: dict[str, Any] | None = None
        skipped_nodes: set[int] = set()
        for _round in range(8):
            changed = False
            for node in list(graph.nodes):
                if node.op not in {"call_function", "call_method"}:
                    continue
                if id(node) in skipped_nodes:
                    continue
                resolved = _lookup_decomp(decomp_table, node)
                if resolved is None:
                    continue
                kind, replacement = resolved
                if not callable(replacement):
                    raise TypeError(f"decomposition for {node.target!r} is not callable")
                if kind == "graph":
                    with graph.inserting_before(node):
                        new_value = replacement(graph, node)
                else:
                    if sample_values is None:
                        sample_values = _collect_sample_values(result)
                    new_value = _apply_tensor_decomp(
                        graph,
                        node,
                        replacement,
                        sample_values,
                        preserve_dynamic=is_default_table,
                    )
                    if new_value is None:
                        skipped_nodes.add(id(node))
                        continue
                if new_value is None:
                    continue
                if new_value is not node:
                    old_name = node.name
                    new_name = getattr(new_value, "name", None)
                    node.replace_all_uses_with(new_value)
                    if isinstance(new_name, str) and new_name != old_name:
                        result.graph_signature.replace_all_uses(old_name, new_name)
                        for entry in result.module_call_graph:
                            if entry.signature is not None:
                                entry.signature.replace_all_uses_with(old_name, new_name)
                    if sample_values is not None and old_name in sample_values and isinstance(new_name, str):
                        sample_values[new_name] = sample_values[old_name]
                graph.erase_node(node)
                changed = True
            if not changed:
                break
            # Invalidate cached samples so subsequent rounds have concrete
            # values for newly inlined intermediate nodes.
            sample_values = None
        graph.eliminate_dead_code()
        result.invalidate_unlifted()
        result.graph_module.recompile()
        result.validate()
        return result

    @property
    def state_dict(self) -> dict[str, Any]:
        """Tensor values of the lifted parameters and persistent buffers."""

        state: dict[str, Any] = {}
        for spec in self._state_specs():
            if spec.kind not in (InputKind.PARAMETER, InputKind.BUFFER):
                continue
            if spec.persistent is False:
                continue
            if not isinstance(spec.target, str):
                continue
            state[spec.target] = self._resolve_state_value(spec.target)
        return state

    def parameters(self) -> Iterator[Any]:
        """Iterate over the captured module's parameters."""

        for _, param in self.named_parameters():
            yield param

    def named_parameters(self) -> Iterator[tuple[str, Any]]:
        """Yield ``(name, parameter)`` pairs from the captured root module."""
        method = getattr(self.graph_module.root, "named_parameters", None)
        if callable(method):
            yield from method()

    def buffers(self) -> Iterator[Any]:
        """Iterate over the captured module's buffers."""

        for _, buf in self.named_buffers():
            yield buf

    def named_buffers(self) -> Iterator[tuple[str, Any]]:
        """Yield ``(name, buffer)`` pairs from the captured root module."""
        method = getattr(self.graph_module.root, "named_buffers", None)
        if callable(method):
            yield from method()

    def _state_specs(self) -> list[Any]:
        return list(self._layout().state_specs)

    def _layout(self) -> "_ProgramBindings":
        """Cached input-layout facts, keyed by the signature spec list object.

        The cache is refreshed whenever the signature's spec list is replaced
        (deep copies, passes, token removal); in-place arg renames do not
        change the layout, so they keep the cache valid.
        """

        key = id(self.graph_signature.input_specs)
        cached = self._bindings
        if cached is not None and cached.key == key:
            return cached
        state_specs = tuple(
            spec
            for spec in self.graph_signature.input_specs
            if spec.kind is not InputKind.USER_INPUT
        )
        state_names = frozenset(spec.arg.name for spec in state_specs)
        user_placeholders = tuple(
            node.name
            for node in self.graph.placeholders
            if node.name not in state_names
        )
        bindings = _ProgramBindings(key, state_specs, state_names, user_placeholders)
        self._bindings = bindings
        return bindings

    def _resolve_state_value(self, target: str) -> Any:
        value: Any = self.graph_module.root
        for atom in str(target).split("."):
            value = getattr(value, atom)
        return value

    def _user_call_kwargs(self, args: Any, kwargs: Any) -> dict[str, Any]:
        """Bind user arguments by name and fill lifted state values."""

        bindings = self._layout()
        call_kwargs = dict(kwargs)
        placeholders = self.graph.placeholders
        user_names = bindings.user_placeholders
        nodes_by_name = {node.name: node for node in placeholders}
        for index, name in enumerate(user_names):
            if index < len(args):
                if name in call_kwargs:
                    raise TypeError(f"duplicate value for argument {name!r}")
                call_kwargs[name] = args[index]
        for name in user_names:
            if name in call_kwargs:
                continue
            if name not in self.example_inputs:
                raise TypeError(f"missing required export input: {name}")
            call_kwargs[name] = self.example_inputs[name]
        if len(args) > len(user_names):
            raise TypeError(
                f"expected at most {len(user_names)} positional arguments, got {len(args)}"
            )
        for spec in bindings.state_specs:
            call_kwargs[spec.arg.name] = self._resolve_state_value(spec.target)
        return call_kwargs

    def _get_flat_args_with_check(self, args: Any, kwargs: Any) -> tuple[tuple[Any, ...], TreeSpec]:
        flat, spec = tree_flatten((args, kwargs))
        return tuple(flat), spec

    def _graph_module_flat_inputs(self, args: Any, kwargs: Any) -> tuple[Any, ...]:
        """Map user arguments onto the flat input contract.

        The flat graph expects the lifted state values first (in input spec
        order) followed by the flattened user inputs.
        """

        call_kwargs = self._user_call_kwargs(args, kwargs)
        ordered = [
            call_kwargs[node.name]
            for node in self.graph.placeholders
        ]
        return tuple(ordered)

    def _check_input_constraints(self, flat_args_with_path: Any) -> None:
        """Fail fast on structurally invalid inputs.

        Checks the leaf count against the user-input specs and, when the
        capture recorded a call contract, the tree structure of the caller's
        argument container.
        """

        user_specs = [
            spec for spec in self.graph_signature.input_specs
            if spec.kind is InputKind.USER_INPUT
        ]
        flat = [value for _path, value in flat_args_with_path]
        if len(flat) != len(user_specs):
            raise TypeError(
                f"expected {len(user_specs)} flattened user inputs, got {len(flat)}"
            )
        in_spec = self.call_spec.in_spec
        if in_spec is None:
            return
        from ..graph._pytree import tree_flatten as _flatten

        _leaves, actual = _flatten(tuple(flat))
        if actual != in_spec:
            raise TypeError(
                "input tree structure does not match the captured call contract"
            )

    @staticmethod
    def call_exported(program: "ExportedProgram") -> Callable[..., Any]:
        """Return a callable executing the flat contract on user arguments."""

        def runner(*args: Any, **kwargs: Any) -> Any:
            flat_inputs = program._graph_module_flat_inputs(args, kwargs)
            raw = program.graph_module(*flat_inputs)
            return program._user_output(raw)

        return runner

    def _transform_do_not_use(self, *passes: Callable[..., Any]) -> "ExportedProgram":
        """Run graph passes and rebuild the signature for the new node names."""

        transformed = copy.deepcopy(self)
        modified = False
        for pass_fn in passes:
            res = pass_fn(transformed.graph_module)
            if res is None:
                continue
            graph_module, did_modify = res
            modified = modified or did_modify
            transformed.graph_module = graph_module
        if not modified:
            return self
        old = self.graph_signature
        new_inputs = []
        for index, node in enumerate(transformed.graph.placeholders):
            spec = old.input_specs[index]
            arg = spec.arg
            if isinstance(arg, TensorArgument):
                arg = TensorArgument(node.name)
            new_inputs.append(
                type(spec)(spec.kind, arg, spec.target, spec.persistent)
            )
        flat_outputs = Verifier._flat_outputs(transformed.graph)
        new_outputs = []
        for index, value in enumerate(flat_outputs):
            spec = old.output_specs[index]
            arg = spec.arg
            if isinstance(arg, TensorArgument) and getattr(value, "name", None):
                arg = TensorArgument(value.name)
            new_outputs.append(type(spec)(spec.kind, arg, spec.target))
        transformed.graph_signature = ExportGraphSignature(new_inputs, new_outputs)
        transformed.validate()
        return transformed

    def serialize(self, opset_version: Any = None, pickle_protocol: int = 4) -> Any:
        """Return serialized program artifacts (JSON program + example inputs)."""

        from .serde import serialize

        return serialize(self, opset_version, pickle_protocol)

    @classmethod
    def deserialize(
        cls,
        artifact: Any,
        state_dict: Any = None,
        constants: Any = None,
        example_inputs: Any = None,
    ) -> "ExportedProgram":
        """Rebuild a program from :meth:`serialize` artifacts."""

        from .serde import deserialize

        return deserialize(artifact, state_dict, constants, example_inputs)

    def print_readable(self) -> str:
        """Format the generated graph code and signature summary as a readable string.

        Returns:
            str: Multi-line human-readable representation of the exported
            program, including its generated Python forward, user inputs,
            parameters, buffers, and dynamic shapes.
        """
        signature = self.graph_signature
        lines = [self.graph.python_code(), ""]
        lines.append(f"user_inputs            = {list(signature.user_inputs)}")
        lines.append(f"parameters             = {list(signature.parameters)}")
        lines.append(f"buffers                = {list(signature.buffers)}")
        if signature.non_persistent_buffers:
            lines.append(
                f"non_persistent_buffers = {list(signature.non_persistent_buffers)}"
            )
        if self.dynamic_shapes:
            lines.append(f"dynamic_shapes         = {self.dynamic_shapes}")
        return "\n".join(lines)

    def __str__(self) -> str:
        return self.print_readable()

    def __repr__(self) -> str:
        return f"ExportedProgram({self.graph_module!r})"


_SHAPE_BAKING_OPS = frozenset(
    {
        "view",
        "_unsafe_view",
        "reshape",
        "expand",
        "broadcast_to",
        "full",
        "empty",
        "empty_strided",
        "zeros",
        "ones",
        "new_empty",
        "new_zeros",
        "new_ones",
        "new_full",
    }
)


def _is_graph_builder_entry(key: Any, fn: Callable[..., Any]) -> bool:
    """Return True when ``fn`` follows the ``(graph, node) -> Node`` builder protocol."""

    import inspect

    from .._ops import OpOverload, OpOverloadPacket

    if isinstance(key, (OpOverload, OpOverloadPacket)):
        return False
    try:
        from ..graph.passes.decompose import _DECOMP_METHODS

        if fn in _DECOMP_METHODS.values():
            return True
    except Exception:
        pass
    try:
        params = [
            p
            for p in inspect.signature(fn).parameters.values()
            if p.kind
            in (
                inspect.Parameter.POSITIONAL_ONLY,
                inspect.Parameter.POSITIONAL_OR_KEYWORD,
            )
        ]
    except (TypeError, ValueError):
        return isinstance(key, str)
    if len(params) == 2 and params[0].name in {"graph", "g"} and params[1].name in {"node", "n"}:
        return True
    return False


def _candidate_overloads_for_node(node: Any) -> list[Any]:
    """Return matching ``OpOverload`` objects for a graph node target."""

    import tensorplay as tp
    from .._ops import OpOverload, OpOverloadPacket

    target = node.target
    if isinstance(target, OpOverload):
        return [target]
    if isinstance(target, OpOverloadPacket):
        out: list[Any] = []
        default_ov = getattr(target, "default", None)
        if default_ov is not None:
            out.append(default_ov)
        for name in target.overloads():
            ov = getattr(target, name)
            if ov not in out:
                out.append(ov)
        return out

    op_name = target if isinstance(target, str) else getattr(target, "__name__", None)
    if not isinstance(op_name, str) or not op_name:
        return []
    # Skip in-place call_method/function names unless matched explicitly as an overload.
    if op_name.endswith("_"):
        return []
    if node.kwargs.get("inplace", False):
        return []

    ops_ns = getattr(getattr(tp, "ops", None), "tp", None)
    if ops_ns is None:
        return []
    try:
        packet = getattr(ops_ns, op_name)
    except AttributeError:
        return []
    if isinstance(packet, OpOverload):
        return [packet]
    if not isinstance(packet, OpOverloadPacket):
        return []
    candidates: list[Any] = []
    for preferred in ("default", "Tensor", "int", "Scalar"):
        try:
            ov = getattr(packet, preferred)
        except AttributeError:
            continue
        if isinstance(ov, OpOverload) and ov not in candidates:
            candidates.append(ov)
    for name in packet.overloads():
        if name.endswith("out"):
            continue
        ov = getattr(packet, name)
        if isinstance(ov, OpOverload) and ov not in candidates:
            candidates.append(ov)
    return candidates


def _lookup_decomp(decomp_table: Any, node: Any) -> tuple[str, Callable[..., Any]] | None:
    """Resolve the decomposition entry for a node, if one is registered.

    Returns ``("graph", builder)`` for ``(graph, node)`` graph builders or
    ``("tensor", fn)`` for tensor-level decomposition callables.
    """

    target = node.target
    for key in (target, getattr(target, "__name__", None), getattr(target, "name", None)):
        if key is None:
            continue
        try:
            entry = decomp_table.get(key)
        except Exception:
            entry = None
        if entry is not None:
            kind = "graph" if _is_graph_builder_entry(key, entry) else "tensor"
            return (kind, entry)

    for overload in _candidate_overloads_for_node(node):
        try:
            entry = decomp_table.get(overload)
        except Exception:
            entry = None
        if entry is not None:
            return ("tensor", entry)
    return None


def _collect_sample_values(program: ExportedProgram) -> dict[str, Any]:
    """Run the graph once with example inputs to obtain per-node sample tensors."""

    from ..graph.interpreter import Interpreter

    values: dict[str, Any] = {}
    try:
        flat_inputs = program._graph_module_flat_inputs((), {})
    except Exception:
        return values

    class _Recorder(Interpreter):
        def run_node(self, n: Any) -> Any:
            val = super().run_node(n)
            values[n.name] = val
            return val

    try:
        _Recorder(program.graph_module).run(*flat_inputs)
    except Exception:
        pass
    return values


def _extract_node_leaves(
    args: tuple[Any, ...], kwargs: dict[str, Any]
) -> tuple[list[Any], Callable[[tuple[Any, ...]], tuple[tuple[Any, ...], dict[str, Any]]]]:
    """Extract all ``Node`` leaves from ``(args, kwargs)`` and return a rebuilder."""

    from ..graph.node import Node as _NodeType

    node_list: list[Any] = []
    node_to_idx: dict[Any, int] = {}

    def scan(val: Any) -> Any:
        if isinstance(val, _NodeType):
            idx = node_to_idx.get(val)
            if idx is None:
                idx = len(node_list)
                node_to_idx[val] = idx
                node_list.append(val)
            return ("__NODE__", idx)
        if isinstance(val, tuple):
            return ("__TUPLE__", tuple(scan(item) for item in val))
        if isinstance(val, list):
            return ("__LIST__", [scan(item) for item in val])
        if isinstance(val, dict):
            return ("__DICT__", {k: scan(v) for k, v in val.items()})
        return ("__LIT__", val)

    args_template = tuple(scan(a) for a in args)
    kwargs_template = {k: scan(v) for k, v in kwargs.items()}

    def rebuild(values: tuple[Any, ...]) -> tuple[tuple[Any, ...], dict[str, Any]]:
        def fill(tmpl: Any) -> Any:
            tag, payload = tmpl
            if tag == "__NODE__":
                return values[payload]
            if tag == "__TUPLE__":
                return tuple(fill(item) for item in payload)
            if tag == "__LIST__":
                return [fill(item) for item in payload]
            if tag == "__DICT__":
                return {k: fill(v) for k, v in payload.items()}
            return payload

        return (
            tuple(fill(item) for item in args_template),
            {k: fill(v) for k, v in kwargs_template.items()},
        )

    return node_list, rebuild


def _bind_tensor_decomp_kwargs(
    fn: Callable[..., Any],
    call_args: tuple[Any, ...],
    call_kwargs: dict[str, Any],
) -> tuple[tuple[Any, ...], dict[str, Any]] | None:
    """Adapt functional kwargs (such as ``inplace=False``) to ``fn``'s signature."""

    import inspect

    try:
        sig = inspect.signature(fn)
    except (TypeError, ValueError):
        return call_args, call_kwargs

    params = sig.parameters
    has_var_kw = any(p.kind is inspect.Parameter.VAR_KEYWORD for p in params.values())
    cleaned_kwargs = dict(call_kwargs)
    if not has_var_kw and "inplace" in cleaned_kwargs and "inplace" not in params:
        if cleaned_kwargs["inplace"]:
            return None
        cleaned_kwargs.pop("inplace")
    try:
        sig.bind(*call_args, **cleaned_kwargs)
    except TypeError:
        return None
    return call_args, cleaned_kwargs


def _subgraph_bakes_input_dims(
    sub_graph: Graph,
    sample_args: list[Any],
    literal_ints: set[int],
) -> bool:
    """Detect shape-changing ops in ``sub_graph`` that baked concrete input sizes."""

    input_dims: set[int] = set()
    for sample in sample_args:
        shape = getattr(sample, "shape", None)
        if shape is None:
            continue
        prod = 1
        for dim in shape:
            if isinstance(dim, int):
                prod *= dim
                if dim > 1:
                    input_dims.add(dim)
        if prod > 1:
            input_dims.add(prod)
    suspicious = input_dims - literal_ints
    if not suspicious:
        return False

    def contains_baked(val: Any) -> bool:
        if isinstance(val, bool):
            return False
        if isinstance(val, int):
            return val in suspicious
        if isinstance(val, (tuple, list)):
            return any(contains_baked(item) for item in val)
        return False

    for sub_node in sub_graph.nodes:
        if sub_node.op not in {"call_function", "call_method"}:
            continue
        target = sub_node.target
        op_name = target if isinstance(target, str) else getattr(target, "__name__", "")
        packet = getattr(target, "overloadpacket", None)
        if packet is not None:
            op_name = getattr(packet, "_opname", op_name)
        if op_name in _SHAPE_BAKING_OPS:
            if contains_baked(sub_node.args[1:]) or contains_baked(sub_node.kwargs):
                return True
    return False


def _apply_tensor_decomp(
    graph: Graph,
    node: Any,
    fn: Callable[..., Any],
    sample_values: dict[str, Any],
    *,
    preserve_dynamic: bool = True,
) -> Any | None:
    """Trace a tensor-level decomposition and inline its subgraph before ``node``."""

    import inspect

    from ..graph.experimental.proxy_tensor import PythonKeyTracer, dispatch_trace
    from ..graph.node import Node as _NodeType

    node_leaves, rebuild = _extract_node_leaves(node.args, node.kwargs)
    if not node_leaves:
        return None
    sample_inputs: list[Any] = []
    for leaf in node_leaves:
        if leaf.name not in sample_values:
            return None
        sample_inputs.append(sample_values[leaf.name])

    sample_args, sample_kwargs = rebuild(tuple(sample_inputs))
    bound = _bind_tensor_decomp_kwargs(fn, sample_args, sample_kwargs)
    if bound is None:
        return None
    # Re-run bind check on the template structure to determine dropped kwargs.
    dropped_inplace = (
        "inplace" in sample_kwargs and "inplace" not in bound[1]
    )

    def wrapper(*flat_vals: Any) -> Any:
        c_args, c_kwargs = rebuild(flat_vals)
        if dropped_inplace:
            c_kwargs = {k: v for k, v in c_kwargs.items() if k != "inplace"}
        return fn(*c_args, **c_kwargs)

    ph_names = [f"_decomp_arg_{i}" for i in range(len(node_leaves))]
    wrapper.__signature__ = inspect.Signature(  # type: ignore[attr-defined]
        [
            inspect.Parameter(name, inspect.Parameter.POSITIONAL_OR_KEYWORD)
            for name in ph_names
        ]
    )
    tracer = PythonKeyTracer(decomposition_table={}, execute=False)
    try:
        traced = dispatch_trace(wrapper, tracer, dict(zip(ph_names, sample_inputs)))
    except Exception:
        return None

    sub_graph = traced.graph
    body_nodes = [
        n for n in sub_graph.nodes if n.op not in {"placeholder", "output"}
    ]
    # Guard against no-op self-recursion where the decomposition just emitted
    # the exact same operator overload.
    if len(body_nodes) == 1 and body_nodes[0].target == node.target:
        return None

    if preserve_dynamic:
        literal_ints: set[int] = set()

        def collect_ints(val: Any) -> None:
            if isinstance(val, int) and not isinstance(val, bool):
                literal_ints.add(val)
            elif isinstance(val, (tuple, list)):
                for item in val:
                    collect_ints(item)
            elif isinstance(val, dict):
                for item in val.values():
                    collect_ints(item)

        collect_ints(node.args)
        collect_ints(node.kwargs)
        if _subgraph_bakes_input_dims(sub_graph, sample_inputs, literal_ints):
            return None

    output_val = sub_graph.output_node.args[0]
    if not isinstance(output_val, _NodeType):
        return None

    val_map: dict[Any, Any] = {}
    for ph, orig_node in zip(sub_graph.placeholders, node_leaves):
        val_map[ph] = orig_node

    with graph.inserting_before(node):
        for sub_node in body_nodes:
            if sub_node.op == "get_attr":
                return None
            val_map[sub_node] = graph.node_copy(sub_node, lambda n: val_map[n])
    return val_map.get(output_val)


def default_decompositions() -> Any:
    """Return the mutable table of built-in decompositions.

    Combines the graph-level rewrites with the core operator decomposition
    registry from :mod:`tensorplay._decomp`.
    """

    from .decomp_utils import CustomDecompTable, PRESERVED_METHODS

    table = CustomDecompTable(defaults=True)
    try:
        from .._decomp import core_decompositions

        core = core_decompositions()
    except Exception:
        core = {}
    for overload, fn in core.items():
        op_name = getattr(getattr(overload, "overloadpacket", None), "_opname", None)
        if op_name in PRESERVED_METHODS or overload in PRESERVED_METHODS:
            continue
        if overload not in table._defaults:
            table._defaults[overload] = fn
    for name in PRESERVED_METHODS:
        if name in table:
            table.remove(name)
    return table
