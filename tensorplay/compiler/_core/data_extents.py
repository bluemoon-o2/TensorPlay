"""Data-decided extents in a traced region, recovered before it is partitioned.

The dispatcher-level trace runs the program once on concrete values.  An
operation whose result length the data decides -- ``nonzero``, indexing by a
mask, ``masked_select`` -- is recorded as itself, but everything *after* it is
recorded with the sample's length written in: an ``expand(grad, [129])`` from
the backward formula of ``sum``, a ``view(y, [129, 4])`` from user code.  A
compiled region replaying those literals is wrong for every call whose data
selects a different count.

This pass recovers the structure the literals stand for:

1. every data-decided length gets a symbol, minted where the producer runs;
2. every tensor's shape is propagated symbolically by measuring each
   operation on meta tensors under several substitutions of the symbols and
   fitting each extent as an affine function of them;
3. an integer in a ``SymInt[]`` argument that equals a symbol's sample value
   is a *candidate*: it is taken to be that symbol when that is the only
   reading under which the whole graph stays shape-consistent, and is then
   rewritten into a ``sym_size`` read of a tensor that carries the length;
4. every node's data-decided axes are recorded in ``meta["data_extents"]`` so
   the partitioned backward can bind them from its inputs at run time.

When the literals cannot be resolved uniquely the pass raises
:class:`UnresolvedDataExtents`, and the region is run eagerly rather than
replayed with a sample's length.
"""

from __future__ import annotations

import operator
import os
import traceback
from dataclasses import dataclass, field
from typing import Any, Iterable, Sequence

import sympy

import tensorplay as tp


class UnresolvedDataExtents(NotImplementedError):
    """The region records a sample's data-decided length it cannot recover."""


_MASK_DTYPES = None


def _mask_dtypes():
    global _MASK_DTYPES
    if _MASK_DTYPES is None:
        _MASK_DTYPES = (tp.bool, tp.uint8)
    return _MASK_DTYPES


def _name(target: Any) -> str:
    if target is operator.getitem:
        return "getitem"
    name = getattr(target, "__name__", None)
    if name is None:
        name = str(target)
    return str(name)


def _packet(target: Any) -> str:
    return _name(target).split(".")[0]


#: Operations whose results, measured on meta tensors, may not be computable
#: but whose tensor result is always laid out like their first tensor input:
#: they write into it (functionally or in place).
_SELF_SHAPED = frozenset(
    {
        "index_put",
        "index_put_",
        "_index_put_impl_",
        "_unsafe_index_put",
        "index_add",
        "index_add_",
        "index_copy",
        "index_copy_",
        "index_fill",
        "index_fill_",
        "scatter",
        "scatter_",
        "scatter_add",
        "scatter_add_",
        "scatter_reduce",
        "masked_fill",
        "masked_fill_",
        "masked_scatter",
        "masked_scatter_",
        "copy_",
    }
)

#: Producers this pass mints a symbol for.  Anything else whose length the
#: data decides is outside what it can describe.
_OTHER_DATA_DEPENDENT = frozenset(
    {
        "unique",
        "unique2",
        "_unique2",
        "unique_dim",
        "unique_consecutive",
        "unique_dim_consecutive",
        "bincount",
        "repeat_interleave",
    }
)

_PROBE_BASE = 37
_PROBE_MOVED = 53
_PROBE_CHECK = 71


@dataclass
class _Candidate:
    node: Any
    path: tuple
    symbol: sympy.Symbol

    @property
    def key(self) -> tuple:
        return (self.node.name, self.path)


@dataclass
class _Result:
    ok: bool
    shapes: dict = field(default_factory=dict)
    scalars: dict = field(default_factory=dict)
    used: list = field(default_factory=list)
    fail_node: Any = None
    reason: str = ""


class _Failure(Exception):
    pass


def _subs(expr: Any, *mappings: dict) -> Any:
    """``expr`` with symbols replaced, always as a symbolic value."""

    result = sympy.sympify(expr)
    for mapping in mappings:
        result = sympy.sympify(
            result.xreplace({k: sympy.Integer(int(v)) for k, v in mapping.items()})
        )
    return result


def _is_tensor(value: Any) -> bool:
    if isinstance(value, tp.Tensor):
        return True
    # A joint trace keeps descriptions, not values, of what it computed.
    return type(value).__name__ == "_RecordedTensorMetadata"


def _val(node: Any) -> Any:
    return getattr(node, "meta", {}).get("val")


def _schema_size_args(target: Any) -> set:
    """Positions and names of a call's ``SymInt[]`` arguments."""

    schema = getattr(target, "_schema", None)
    found: set = set()
    if schema is None:
        return found
    try:
        for index, argument in enumerate(schema.arguments):
            text = str(argument.type)
            if "SymInt[]" in text or "SymInt?[]" in text:
                found.add(index)
                found.add(argument.name)
    except Exception:  # noqa: BLE001 - a schema we cannot read names nothing
        return set()
    return found


def _iter_ints(value: Any, path: tuple = ()) -> Iterable[tuple[tuple, int]]:
    if isinstance(value, bool):
        return
    if isinstance(value, int):
        yield path, value
    elif isinstance(value, (list, tuple)):
        for index, item in enumerate(value):
            yield from _iter_ints(item, (*path, index))


def _replace_at(value: Any, path: tuple, replacement: Any) -> Any:
    if not path:
        return replacement
    head, rest = path[0], path[1:]
    items = list(value)
    items[head] = _replace_at(items[head], rest, replacement)
    return type(value)(items) if isinstance(value, tuple) else items


class _Analysis:
    def __init__(self, gm: Any, tangent_sources: dict, static_outputs: Sequence[Any]):
        self.gm = gm
        self.graph = gm.graph
        self.nodes = list(self.graph.nodes)
        self.order = {node: index for index, node in enumerate(self.nodes)}
        self.tangent_sources = tangent_sources
        self.static_outputs = list(static_outputs)
        self.symbols: list[sympy.Symbol] = []
        self.hints: dict[sympy.Symbol, int] = {}
        self.producer_of: dict[sympy.Symbol, tuple] = {}
        self._ancestors: dict = {}
        self.minted: dict = {}
        self.seen_candidates = False
        self.unified: dict = {}

    # -- symbols ---------------------------------------------------------
    def mint(self, node: Any, axis: int, hint: int) -> sympy.Symbol:
        key = (node.name, axis)
        symbol = self.minted.get(key)
        if symbol is None:
            symbol = sympy.Symbol(f"d{len(self.symbols)}", integer=True, nonnegative=True)
            self.symbols.append(symbol)
            self.hints[symbol] = int(hint)
            self.producer_of[symbol] = (node, axis)
            self.minted[key] = symbol
        return symbol

    def ancestors(self, node: Any) -> set:
        cached = self._ancestors.get(node)
        if cached is not None:
            return cached
        seen: set = set()
        stack = list(node.all_input_nodes)
        while stack:
            current = stack.pop()
            if current in seen:
                continue
            seen.add(current)
            stack.extend(current.all_input_nodes)
        self._ancestors[node] = seen
        return seen

    # -- propagation -------------------------------------------------------
    def run(self, choice: dict) -> _Result:
        result = _Result(ok=True)
        self.shapes: dict = {}
        self.scalars: dict = {}
        self.used: list = []
        self.unified: dict = {}
        try:
            for node in self.nodes:
                self.visit(node, choice)
        except _Failure as exc:
            result.ok = False
            result.fail_node = self.current
            result.reason = str(exc)
        result.shapes = self.shapes
        result.scalars = self.scalars
        result.used = self.used
        return result

    def shape_of(self, node: Any) -> Any:
        if node in self.tangent_sources and node not in self.shapes:
            source = self.tangent_sources[node]
            source_shape = self.shapes.get(source)
            if source_shape is not None:
                self.shapes[node] = source_shape
        if node in self.shapes:
            shape = self.shapes[node]
            if self.unified:
                shape = self._unify(shape)
            return shape
        val = _val(node)
        if _is_tensor(val):
            return tuple(sympy.Integer(int(s)) for s in val.shape)
        return None

    def _unify(self, shape: Any) -> Any:
        if shape is None:
            return None
        if isinstance(shape, list):
            return [self._unify(item) for item in shape]
        return tuple(sympy.sympify(e).xreplace(self.unified) for e in shape)

    def scalar_of(self, node: Any) -> Any:
        if node in self.scalars:
            return self.scalars[node]
        val = _val(node)
        if isinstance(val, (int, float)) and not isinstance(val, bool):
            return sympy.sympify(val)
        return None

    def symbolic(self, node: Any) -> bool:
        shape = self.shape_of(node)
        if isinstance(shape, tuple) and shape and isinstance(shape[0], tuple):
            return any(
                bool(sympy.sympify(e).free_symbols) for s in shape if s for e in s
            )
        if isinstance(shape, tuple):
            return any(bool(sympy.sympify(e).free_symbols) for e in shape)
        if isinstance(shape, list):
            return any(
                s is not None and any(bool(sympy.sympify(e).free_symbols) for e in s)
                for s in shape
            )
        scalar = self.scalars.get(node)
        return scalar is not None and bool(sympy.sympify(scalar).free_symbols)

    def visit(self, node: Any, choice: dict) -> None:
        self.current = node
        if node.op in ("placeholder", "get_attr"):
            return
        if node.op == "output":
            self.check_outputs(node)
            return
        if node.op != "call_function":
            if any(self.symbolic(n) for n in node.all_input_nodes):
                raise _Failure(f"cannot follow {node.op} {node.target}")
            return
        target = node.target
        name = _name(target)
        packet = _packet(target)
        if name == "getitem" and isinstance(node.args[0], type(node)):
            source = self.shape_of(node.args[0])
            if isinstance(source, list):
                item = source[node.args[1]]
                if item is not None:
                    self.shapes[node] = item
            return
        if packet == "sym_size":
            shape = self.shape_of(node.args[0])
            if shape is not None:
                self.scalars[node] = shape[int(node.args[1])]
            return
        if getattr(target, "__module__", None) in ("operator", "_operator"):
            values = [self.scalar_of(a) if isinstance(a, type(node)) else a for a in node.args]
            if any(v is None for v in values):
                return
            if all(not isinstance(v, sympy.Basic) or not v.free_symbols for v in values):
                return
            if target is operator.floordiv:
                self.scalars[node] = sympy.floor(values[0] / values[1])
            else:
                self.scalars[node] = target(*values)
            return
        if packet in ("nonzero", "masked_select", "index", "_unsafe_index") or (
            packet in _OTHER_DATA_DEPENDENT
        ):
            produced = self.produce(node, packet)
            if produced:
                return
        candidates = self.candidates(node)
        dependent = [c for c in candidates if choice.get(c.key, "dep") == "dep"]
        involved = any(self.symbolic(n) for n in node.all_input_nodes)
        if not involved and not dependent:
            return
        self.used.extend(dependent)
        self.probe(node, dependent)

    def produce(self, node: Any, packet: str) -> bool:
        val = _val(node)
        if packet == "nonzero":
            source = self.shape_of(node.args[0])
            if not _is_tensor(val) or source is None:
                raise _Failure("nonzero without a traced result")
            symbol = self.mint(node, 0, int(val.shape[0]))
            self.shapes[node] = (symbol, sympy.Integer(len(source)))
            return True
        if packet == "masked_select":
            symbol = self.mint(node, 0, int(val.shape[0]))
            self.shapes[node] = (symbol,)
            return True
        if packet == "bincount":
            if isinstance(val, (list, tuple)) or not _is_tensor(val):
                raise _Failure("bincount without a traced tensor result")
            if _proven_bincount_static_length(node) is not None:
                return False
            symbol = self.mint(node, 0, int(val.shape[0]))
            self.shapes[node] = (symbol,)
            return True
        if packet in ("unique", "unique2", "_unique2", "unique_dim",
                      "unique_dim_consecutive", "unique_consecutive"):
            return self._produce_unique(node, packet, val)
        if packet == "repeat_interleave":
            if _is_static_repeat_interleave(node):
                return False
            return self._produce_repeat_interleave(node, val)
        if packet in ("index", "_unsafe_index"):
            indices = node.args[1] if len(node.args) > 1 else []
            masks = [
                i for i in indices
                if isinstance(i, type(node)) and _is_tensor(_val(i))
                and _val(i).dtype in _mask_dtypes()
            ]
            if not masks:
                return False
            if len(masks) != 1 or len([i for i in indices if i is not None]) != 1:
                raise _Failure("indexing by a mask mixed with other indices")
            source = self.shape_of(node.args[0])
            mask = masks[0]
            position = list(indices).index(mask)
            mask_rank = len(_val(mask).shape)
            symbol = self.mint(node, position, int(val.shape[position]))
            self.shapes[node] = (
                *source[:position],
                symbol,
                *source[position + mask_rank:],
            )
            return True
        raise _Failure(f"{packet} decides a length this pass does not describe")

    @staticmethod
    def _arg(node: Any, index: int, name: str, default: Any = None) -> Any:
        if index < len(node.args):
            return node.args[index]
        return node.kwargs.get(name, default)

    @staticmethod
    def _defined(value: Any) -> bool:
        if not _is_tensor(value):
            return False
        defined = getattr(value, "defined", None)
        return not (callable(defined) and not defined())

    @staticmethod
    def _input_shape(shape: Any) -> tuple:
        return tuple(sympy.sympify(extent) for extent in shape)

    def _produce_unique(self, node: Any, packet: str, val: Any) -> bool:
        source_shape = self.shape_of(node.args[0])
        if source_shape is None:
            raise _Failure(f"{packet} without a traced input shape")
        input_shape = self._input_shape(source_shape)
        target = node.target
        wrapper = getattr(target, "_schema", None) is None
        single = _is_tensor(val)
        outputs = list(val) if isinstance(val, (list, tuple)) else [val]
        if packet == "unique_dim":
            dim = self._arg(node, 1, "dim")
            return_inverse = bool(self._arg(node, 3, "return_inverse", False))
            return_counts = bool(self._arg(node, 4, "return_counts", False))
        elif packet == "unique_dim_consecutive":
            dim = self._arg(node, 1, "dim")
            return_inverse = bool(self._arg(node, 2, "return_inverse", False))
            return_counts = bool(self._arg(node, 3, "return_counts", False))
        elif packet == "unique_consecutive":
            return_inverse = bool(self._arg(node, 1, "return_inverse", False))
            return_counts = bool(self._arg(node, 2, "return_counts", False))
            dim = self._arg(node, 3, "dim", None)
        else:
            return_inverse = bool(self._arg(node, 2, "return_inverse", False))
            return_counts = bool(self._arg(node, 3, "return_counts", False))
            dim = None

        if packet == "unique_consecutive" and dim is None:
            pass
        elif dim is not None:
            rank = len(input_shape)
            axis = dim + rank if dim < 0 else dim
            if axis < 0 or axis >= rank:
                raise _Failure(f"{packet}: dim out of range")
            hint_value = int(outputs[0].shape[axis]) if self._defined(outputs[0]) else 0
            symbol = self.mint(node, axis, hint_value)
            values = list(input_shape)
            values[axis] = symbol
            value_shape = tuple(values)
            inverse_shape = (input_shape[axis],)
            counts_shape = (symbol,)
            if wrapper and packet == "unique_consecutive":
                if single:
                    self.shapes[node] = value_shape
                    return True
                result = [value_shape]
                if return_inverse:
                    result.append(inverse_shape)
                if return_counts:
                    result.append(counts_shape)
                self.shapes[node] = result
                return True
            slots: list = [value_shape]
            if len(outputs) > 1 and self._defined(outputs[1]):
                slots.append(inverse_shape)
            elif len(outputs) > 1:
                slots.append(None)
            if len(outputs) > 2:
                if return_counts and self._defined(outputs[2]):
                    slots.append(counts_shape)
                elif self._defined(outputs[2]):
                    slots.append(tuple(sympy.Integer(int(s)) for s in outputs[2].shape))
                else:
                    slots.append(None)
            self.shapes[node] = slots[0] if single else slots
            return True
        else:
            if packet not in ("unique", "unique2", "_unique2", "unique_consecutive"):
                raise _Failure(f"{packet} decides a length this pass does not describe")
            if self._defined(outputs[0]):
                hint_value = int(outputs[0].shape[0])
            else:
                raise _Failure(f"{packet} without a traced values output")
            symbol = self.mint(node, 0, hint_value)
            value_shape = (symbol,)
            inverse_shape = input_shape
            counts_shape = (symbol,)
            if single:
                self.shapes[node] = value_shape
                return True
            if wrapper:
                result = [value_shape]
                if return_inverse:
                    result.append(inverse_shape)
                if return_counts:
                    result.append(counts_shape)
                self.shapes[node] = result
                return True
            slots: list = [value_shape]
            if len(outputs) > 1:
                if self._defined(outputs[1]):
                    slots.append(inverse_shape if return_inverse else (sympy.Integer(0),))
                else:
                    slots.append(None)
            if len(outputs) > 2:
                if return_counts and self._defined(outputs[2]):
                    slots.append(counts_shape)
                elif self._defined(outputs[2]):
                    slots.append(tuple(sympy.Integer(int(s)) for s in outputs[2].shape))
                else:
                    slots.append(None)
            self.shapes[node] = slots
            return True

    def _produce_repeat_interleave(self, node: Any, val: Any) -> bool:
        if not _is_tensor(val) or not self._defined(val):
            raise _Failure("repeat_interleave without a traced tensor result")
        target = node.target
        wrapper = getattr(target, "_schema", None) is None
        source_shape = self.shape_of(node.args[0])
        if source_shape is None:
            raise _Failure("repeat_interleave without a traced input shape")
        input_shape = self._input_shape(source_shape)
        if wrapper:
            repeats = self._arg(node, 1, "repeats", None)
            if repeats is None:
                symbol = self.mint(node, 0, int(val.shape[0]))
                self.shapes[node] = (symbol,)
                return True
            dim = self._arg(node, 2, "dim", None)
            from_node = isinstance(repeats, type(node))
            if not from_node:
                self.shapes[node] = self._produce_repeat_static(
                    input_shape, repeats, dim, val
                )
                return True
            if dim is None:
                symbol = self.mint(node, 0, int(val.shape[0]))
                self.shapes[node] = (symbol,)
                return True
            rank = len(input_shape)
            axis = dim + rank if dim < 0 else dim
            if axis < 0 or axis >= rank:
                raise _Failure("repeat_interleave: dim out of range")
            symbol = self.mint(node, axis, int(val.shape[axis]))
            sizes = list(input_shape)
            sizes[axis] = symbol
            self.shapes[node] = tuple(sizes)
            return True

        overload = str(getattr(target, "__name__", target)).split(".", 1)[-1]
        if overload == "Tensor":
            symbol = self.mint(node, 0, int(val.shape[0]))
            self.shapes[node] = (symbol,)
            return True
        if overload == "self_int":
            repeats = self._arg(node, 1, "repeats")
            dim = self._arg(node, 2, "dim", None)
            self.shapes[node] = self._produce_repeat_static(
                input_shape, repeats, dim, val
            )
            return True
        dim = self._arg(node, 2, "dim", None)
        if dim is None:
            symbol = self.mint(node, 0, int(val.shape[0]))
            self.shapes[node] = (symbol,)
            return True
        rank = len(input_shape)
        axis = dim + rank if dim < 0 else dim
        if axis < 0 or axis >= rank:
            raise _Failure("repeat_interleave: dim out of range")
        symbol = self.mint(node, axis, int(val.shape[axis]))
        sizes = list(input_shape)
        sizes[axis] = symbol
        self.shapes[node] = tuple(sizes)
        return True

    def _produce_repeat_static(self, input_shape, repeats, dim, val):
        if isinstance(repeats, int) and not isinstance(repeats, bool):
            factor = sympy.Integer(repeats)
        else:
            scalar = self.scalar_of(repeats) if hasattr(repeats, "op") else None
            if scalar is None:
                try:
                    factor = sympy.sympify(repeats)
                except Exception:  # noqa: BLE001
                    factor = None
            else:
                factor = scalar
        if factor is not None:
            if dim is None:
                total = sympy.S.One
                for extent in input_shape:
                    total = total * extent
                return (total * factor,)
            rank = len(input_shape)
            axis = dim + rank if dim < 0 else dim
            sizes = list(input_shape)
            sizes[axis] = sizes[axis] * factor
            return tuple(sizes)
        # The repeats value is itself symbolic; its decision is carried by the
        # output length rather than guessed from the traced sample.
        return (tuple(sympy.Integer(int(s)) for s in val.shape),)

    def candidates(self, node: Any) -> list:
        size_args = _schema_size_args(node.target)
        if not size_args or not self.symbols:
            return []
        # Every data-decided extent computed so far, by its sample value: a
        # literal can only stand for a length some earlier value already has.
        by_hint: dict[int, set] = {}
        for shape in list(self.shapes.values()):
            for extent in self._flat_shapes(shape):
                extent = sympy.sympify(extent)
                if not extent.free_symbols:
                    continue
                value = int(_subs(extent, self.hints))
                if value >= 2:
                    by_hint.setdefault(value, set()).add(extent)
        for symbol in self.symbols:
            if self.order[self.producer_of[symbol][0]] < self.order[node]:
                if self.hints[symbol] >= 2:
                    by_hint.setdefault(self.hints[symbol], set()).add(symbol)
        found = []
        schema = node.target._schema
        for index, argument in enumerate(schema.arguments):
            if index not in size_args:
                continue
            if index < len(node.args):
                value, root = node.args[index], ("args", index)
            elif argument.name in node.kwargs:
                value, root = node.kwargs[argument.name], ("kwargs", argument.name)
            else:
                continue
            for path, literal in _iter_ints(value):
                matches = by_hint.get(literal, set())
                if not matches:
                    continue
                if len(matches) > 1:
                    raise UnresolvedDataExtents(
                        f"{node.name}: the literal {literal} matches several "
                        "data-decided lengths with the same sample value"
                    )
                found.append(_Candidate(node, (*root, *path), next(iter(matches))))
        if found:
            self.seen_candidates = True
        return found

    # -- measuring one operation --------------------------------------------
    def probe(self, node: Any, dependent: list) -> None:
        symbols = set()
        for n in node.all_input_nodes:
            shape = self.shape_of(n)
            for s in self._flat_shapes(shape):
                symbols |= sympy.sympify(s).free_symbols
            scalar = self.scalars.get(n)
            if scalar is not None:
                symbols |= sympy.sympify(scalar).free_symbols
        for c in dependent:
            symbols |= sympy.sympify(c.symbol).free_symbols
        symbols = sorted(symbols, key=str)
        val = _val(node)
        outputs = [v for v in (val if isinstance(val, (list, tuple)) else [val])]
        tensor_slots = [i for i, v in enumerate(outputs) if _is_tensor(v)]
        if not tensor_slots:
            # A scalar read out of a value (``item``) carries no extent.
            return

        def run(values: dict) -> list:
            args, kwargs = self._materialize(node, values, dependent)
            with tp.no_grad():
                out = node.target(*args, **kwargs)
            outs = out if isinstance(out, (list, tuple)) else [out]
            return [tuple(int(s) for s in o.shape) if _is_tensor(o) else None for o in outs]

        def measure(groups: list) -> tuple:
            def assign(per_group: list) -> dict:
                return {m: v for group, v in zip(groups, per_group) for m in group}

            base = run(assign([_PROBE_BASE] * len(groups)))
            moved = []
            for index in range(len(groups)):
                per_group = [_PROBE_BASE] * len(groups)
                per_group[index] = _PROBE_MOVED
                moved.append(run(assign(per_group)))
            check_per_group = [_PROBE_CHECK + 2 * i for i in range(len(groups))]
            check = run(assign(check_per_group))
            return base, moved, check, check_per_group

        groups = [[symbol] for symbol in symbols]
        try:
            try:
                base, moved, check, check_per_group = measure(groups)
            except _Failure:
                raise
            except Exception:
                # Two lengths the operation requires to be equal -- the two
                # sides of an elementwise op -- were equal in the trace too;
                # they are read as one length from here on, and the compiled
                # region checks that they agree when it runs.
                by_hint: dict = {}
                for symbol in symbols:
                    by_hint.setdefault(self.hints[symbol], []).append(symbol)
                merged = [members for members in by_hint.values()]
                if len(merged) == len(groups):
                    raise
                base, moved, check, check_per_group = measure(merged)
                groups = merged
                for members in merged:
                    for member in members[1:]:
                        self.unified[member] = members[0]
        except _Failure:
            raise
        except Exception as exc:  # noqa: BLE001 - an inconsistent reading
            if os.environ.get("TP_DATA_EXTENTS_DEBUG"):
                traceback.print_exc()
            if _packet(node.target) in _SELF_SHAPED or (
                _packet(node.target) == "auto_functionalized"
            ):
                self._self_shaped(node, outputs)
                return
            raise _Failure(f"{node.name}: {type(exc).__name__}: {exc}") from exc
        symbols = [group[0] for group in groups]
        check_values = dict(zip(symbols, check_per_group))

        fitted = []
        for slot in range(len(base)):
            if base[slot] is None:
                fitted.append(None)
                continue
            dims = []
            for axis in range(len(base[slot])):
                b = base[slot][axis]
                coefficients = []
                for index in range(len(symbols)):
                    change = moved[index][slot][axis] - b
                    delta = _PROBE_MOVED - _PROBE_BASE
                    if change % delta:
                        raise _Failure(f"{node.name}: extent not affine")
                    coefficients.append(change // delta)
                constant = b - sum(c * _PROBE_BASE for c in coefficients)
                predicted = constant + sum(
                    c * check_values[s] for c, s in zip(coefficients, symbols)
                )
                if predicted != check[slot][axis]:
                    raise _Failure(f"{node.name}: extent not affine")
                expr = sympy.Integer(constant) + sum(
                    (sympy.Integer(c) * s for c, s in zip(coefficients, symbols)),
                    sympy.S.Zero,
                )
                dims.append(expr)
            fitted.append(tuple(dims))
        # The fit has to reproduce what the trace recorded at the sample's
        # lengths, or the reading of the literals is not the traced program.
        for slot, dims in enumerate(fitted):
            if dims is None or slot >= len(outputs) or not _is_tensor(outputs[slot]):
                continue
            at_hint = tuple(int(_subs(e, self.hints)) for e in dims)
            if at_hint != tuple(int(s) for s in outputs[slot].shape):
                raise _Failure(f"{node.name}: does not reproduce the traced shape")
        if _is_tensor(val):
            self.shapes[node] = fitted[0]
        else:
            self.shapes[node] = [fitted[i] if i < len(fitted) else None for i in range(len(outputs))]

    def _self_shaped(self, node: Any, outputs: list) -> None:
        first = next(
            (a for a in node.all_input_nodes if _is_tensor(_val(a))), None
        )
        if first is None:
            raise _Failure(f"{node.name}: no operand to take a layout from")
        shape = self.shape_of(first)
        result = []
        for value in outputs:
            if not _is_tensor(value):
                result.append(None)
                continue
            traced = tuple(int(s) for s in value.shape)
            if traced == tuple(int(_subs(e, self.hints)) for e in shape):
                result.append(shape)
            elif not any(self.symbolic(a) for a in node.all_input_nodes if _is_tensor(_val(a))):
                result.append(tuple(sympy.Integer(s) for s in traced))
            else:
                raise _Failure(f"{node.name}: result laid out unlike its operand")
        self.shapes[node] = result[0] if _is_tensor(_val(node)) else result

    @staticmethod
    def _flat_shapes(shape: Any) -> list:
        if shape is None:
            return []
        if isinstance(shape, list):
            return [e for s in shape if s is not None for e in s]
        return list(shape)

    def _materialize(self, node: Any, values: dict, dependent: list):
        replaced = {c.path: c.symbol for c in dependent}
        Node = type(node)

        def concrete(expr: Any) -> int:
            return int(_subs(expr, values, self.hints))

        def meta(arg: Any) -> Any:
            if isinstance(arg, Node):
                val = _val(arg)
                if _is_tensor(val):
                    shape = self.shape_of(arg)
                    if isinstance(shape, list):
                        raise _Failure(f"{arg.name}: structured value read as one")
                    sizes = [concrete(e) for e in shape]
                    order = sorted(
                        range(len(sizes)),
                        key=lambda d: (val.stride()[d] if len(val.shape) else 0, -d),
                    )
                    strides = [0] * len(sizes)
                    running = 1
                    for d in order:
                        strides[d] = running
                        running *= max(sizes[d], 1)
                    return tp.empty_strided(sizes, strides, dtype=val.dtype, device="meta")
                scalar = self.scalar_of(arg)
                if scalar is not None:
                    return concrete(scalar)
                if isinstance(val, (list, tuple)):
                    raise _Failure(f"{arg.name}: structured value read as one")
                return val
            if isinstance(arg, (list, tuple)):
                return type(arg)(meta(a) for a in arg)
            if isinstance(arg, dict):
                return {k: meta(v) for k, v in arg.items()}
            if isinstance(arg, tp.device):
                return tp.device("meta")
            return arg

        args = list(node.args)
        kwargs = dict(node.kwargs)
        for path, symbol in replaced.items():
            where, key, *rest = path
            if where == "args":
                args[key] = _replace_at(args[key], tuple(rest), _ProbeInt(symbol))
            else:
                kwargs[key] = _replace_at(kwargs[key], tuple(rest), _ProbeInt(symbol))

        def resolve(arg: Any) -> Any:
            if isinstance(arg, _ProbeInt):
                return concrete(arg.symbol)
            if isinstance(arg, (list, tuple)) and not isinstance(arg, Node):
                return type(arg)(resolve(a) for a in arg)
            if isinstance(arg, dict):
                return {k: resolve(v) for k, v in arg.items()}
            return arg

        args = [resolve(meta(a)) for a in args]
        kwargs = {k: resolve(meta(v)) for k, v in kwargs.items()}
        if "device" in kwargs:
            kwargs["device"] = tp.device("meta")
        return args, kwargs

    def check_outputs(self, node: Any) -> None:
        for out in self.static_outputs:
            if out is None or not hasattr(out, "op"):
                continue
            shape = self.shape_of(out)
            if shape is None:
                continue
            if any(sympy.sympify(e).free_symbols for e in self._flat_shapes(shape)):
                raise _Failure(f"gradient {out.name} would depend on a data-decided length")


class _ProbeInt:
    __slots__ = ("symbol",)

    def __init__(self, symbol):
        self.symbol = symbol


_VALUE_PRESERVING_OPS = frozenset(
    {
        "reshape",
        "view",
        "_unsafe_view",
        "flatten",
        "squeeze",
        "unsqueeze",
        "transpose",
        "permute",
        "t",
        "contiguous",
        "expand",
        "slice",
        "select",
        "narrow",
        "clone",
        "detach",
        "alias",
        "to",
        "_to_copy",
        "index_select",
        "gather",
        "take",
    }
)


def _is_static_repeat_interleave(node: Any) -> bool:
    """Return True when ``repeat_interleave`` has a static output shape."""

    target = node.target
    if getattr(target, "_overloadname", None) == "self_int" or str(
        getattr(target, "__name__", target)
    ).endswith(".self_int"):
        return True
    output_size = (
        node.args[3] if len(node.args) >= 4 else node.kwargs.get("output_size", None)
    )
    if isinstance(output_size, int) and not isinstance(output_size, bool):
        return True
    repeats = (
        node.args[1] if len(node.args) >= 2 else node.kwargs.get("repeats", None)
    )
    return isinstance(repeats, int) and not isinstance(repeats, bool)


def _static_int_dim(shape: Any, dim: int) -> int | None:
    try:
        rank = len(shape)
        axis = dim + rank if dim < 0 else dim
        if axis < 0 or axis >= rank:
            return None
        val = int(shape[axis])
        return val if val >= 0 else None
    except Exception:  # noqa: BLE001
        return None


def _proven_nonneg_index_bound(node: Any, depth: int = 0) -> int | None:
    """Return a static upper bound ``D`` when every element of ``node`` is in ``[0, D)``."""

    if depth > 16 or not hasattr(node, "op") or node.op not in ("call_function", "call_method"):
        return None
    pkt = _packet(node.target)
    if pkt in _VALUE_PRESERVING_OPS and node.args:
        src = node.args[0]
        if hasattr(src, "op"):
            return _proven_nonneg_index_bound(src, depth + 1)
        return None
    if pkt == "getitem" and len(node.args) >= 2 and node.args[1] == 1:
        prod = node.args[0]
        if hasattr(prod, "op") and prod.op in ("call_function", "call_method"):
            prod_pkt = _packet(prod.target)
            if prod_pkt == "topk" and prod.args:
                src_val = _val(prod.args[0])
                dim = prod.args[2] if len(prod.args) > 2 else prod.kwargs.get("dim", -1)
                if _is_tensor(src_val) and isinstance(dim, int):
                    return _static_int_dim(src_val.shape, dim)
            if prod_pkt == "sort" and prod.args:
                src_val = _val(prod.args[0])
                dim = prod.args[1] if len(prod.args) > 1 else prod.kwargs.get("dim", -1)
                if _is_tensor(src_val) and isinstance(dim, int):
                    return _static_int_dim(src_val.shape, dim)
        return None
    if pkt in ("argsort", "argmax", "argmin") and node.args:
        src_val = _val(node.args[0])
        dim = node.args[1] if len(node.args) > 1 else node.kwargs.get("dim", -1)
        if _is_tensor(src_val) and isinstance(dim, int):
            return _static_int_dim(src_val.shape, dim)
    if pkt == "clamp":
        lo = node.args[1] if len(node.args) > 1 else node.kwargs.get("min", None)
        hi = node.args[2] if len(node.args) > 2 else node.kwargs.get("max", None)
        if (
            isinstance(lo, int)
            and not isinstance(lo, bool)
            and lo >= 0
            and isinstance(hi, int)
            and not isinstance(hi, bool)
            and hi >= lo
        ):
            return hi + 1
    return None


def _proven_bincount_static_length(node: Any) -> int | None:
    """Return static output length ``M`` when ``bincount(x, minlength=M)`` cannot exceed ``M``."""

    if not node.args:
        return None
    minlength = (
        node.args[2]
        if len(node.args) > 2
        else node.kwargs.get("minlength", 0)
    )
    if not isinstance(minlength, int) or isinstance(minlength, bool) or minlength <= 0:
        return None
    val = _val(node)
    if not _is_tensor(val) or len(val.shape) != 1:
        return None
    try:
        traced_len = int(val.shape[0])
    except Exception:  # noqa: BLE001
        return None
    if traced_len != minlength:
        return None
    bound = _proven_nonneg_index_bound(node.args[0])
    if bound is not None and bound <= minlength:
        return minlength
    return None


def _has_producers(gm: Any) -> bool:
    for node in gm.graph.nodes:
        if node.op != "call_function":
            continue
        packet = _packet(node.target)
        if packet in ("nonzero", "masked_select"):
            return True
        if packet in ("index", "_unsafe_index") and len(node.args) > 1:
            if any(
                isinstance(i, type(node)) and _is_tensor(_val(i))
                and _val(i).dtype in _mask_dtypes()
                for i in node.args[1] or ()
            ):
                return True
        if packet == "bincount" and _proven_bincount_static_length(node) is not None:
            continue
        if packet == "repeat_interleave" and _is_static_repeat_interleave(node):
            continue
        if packet in _OTHER_DATA_DEPENDENT:
            return True
    return False


def recover_data_extents(
    gm: Any,
    *,
    tangent_sources: dict | None = None,
    static_outputs: Sequence[Any] = (),
    max_attempts: int = 64,
    require: bool = True,
) -> bool:
    """Recover and record the data-decided extents of a traced region.

    ``tangent_sources`` maps each tangent placeholder of a joint graph to the
    forward output it is the gradient of; ``static_outputs`` are the output
    nodes whose shapes must not depend on the data (the gradients of the
    inputs).  Returns whether the graph has data-decided extents at all.
    Raises :class:`UnresolvedDataExtents` when a literal cannot be read
    uniquely.  With ``require=False`` (an inference graph, whose compiler
    sizes everything after a producer itself) a graph that cannot be
    described but holds no literal of a data-decided length is left as it is.
    """

    if not _has_producers(gm):
        return False
    analysis = _Analysis(gm, tangent_sources or {}, static_outputs)
    choice: dict = {}
    result = None
    for _ in range(max_attempts):
        result = analysis.run(choice)
        if result.ok:
            break
        fail = result.fail_node
        ancestors = analysis.ancestors(fail) | {fail} if fail is not None else set()
        flippable = [
            c for c in result.used
            if choice.get(c.key, "dep") == "dep" and c.node in ancestors
        ]
        if not flippable:
            if not require and not analysis.seen_candidates:
                return False
            raise UnresolvedDataExtents(
                f"cannot describe the data-decided lengths at "
                f"{getattr(fail, 'name', fail)}: {result.reason}"
            )
        latest = max(flippable, key=lambda c: analysis.order[c.node])
        choice[latest.key] = "static"
    if result is None or not result.ok:
        raise UnresolvedDataExtents("data-decided lengths did not settle")

    decided = [c for c in result.used if choice.get(c.key, "dep") == "dep"]
    # A literal is only rewritten when reading it as the sample's length is
    # the only consistent reading: if keeping the number also works, the
    # program may mean the number, and guessing is not allowed.
    for candidate in decided:
        alternative = dict(choice)
        alternative[candidate.key] = "static"
        if analysis.run(alternative).ok:
            raise UnresolvedDataExtents(
                f"{candidate.node.name}: the literal {int(_subs(candidate.symbol, analysis.hints))} "
                "could be either a data-decided length or a fixed extent"
            )
    result = analysis.run(choice)
    shapes = result.shapes

    # Symbols whose sample value is 0 or 1 are never matched against literals,
    # because those numbers appear everywhere; a size argument holding one
    # downstream of such a symbol is ambiguous.
    small = {s for s in analysis.symbols if analysis.hints[s] < 2}
    if small:
        for node in analysis.nodes:
            if node.op != "call_function":
                continue
            size_args = _schema_size_args(node.target)
            if not size_args:
                continue
            reach = analysis.ancestors(node)
            if not any(analysis.producer_of[s][0] in reach for s in small):
                continue
            for index, argument in enumerate(node.target._schema.arguments):
                if index not in size_args or index >= len(node.args):
                    continue
                for _, literal in _iter_ints(node.args[index]):
                    if any(literal == analysis.hints[s] for s in small):
                        raise UnresolvedDataExtents(
                            f"{node.name}: a size argument may hold a data-decided "
                            "length whose sample value was 0 or 1"
                        )

    _rewrite(gm, analysis, decided, shapes)
    _annotate(gm, analysis, shapes)
    gm.meta["data_extents"] = True
    return True


def _rewrite(gm: Any, analysis: _Analysis, decided: list, shapes: dict) -> None:
    graph = gm.graph
    sym_size = tp.ops.tp.sym_size.int
    for candidate in decided:
        node = candidate.node
        read = _emit_extent(graph, analysis, shapes, node, sympy.sympify(candidate.symbol))
        where, key, *rest = candidate.path
        if where == "args":
            args = list(node.args)
            args[key] = _replace_at(args[key], tuple(rest), read)
            node.args = tuple(args)
        else:
            kwargs = dict(node.kwargs)
            kwargs[key] = _replace_at(kwargs[key], tuple(rest), read)
            node.kwargs = kwargs
    graph.lint()
    gm.recompile()


def _emit_extent(graph: Any, analysis: _Analysis, shapes: dict, node: Any, expr: Any):
    """Graph nodes computing a data-decided extent, inserted before ``node``.

    An extent some earlier tensor has as an axis is read off it directly;
    an affine one is assembled from reads of the symbols it is made of.
    """

    sym_size = tp.ops.tp.sym_size.int
    backward = bool(node.meta.get("is_backward"))

    def mark(created, value):
        created.meta["val"] = int(value)
        created.meta["symbolic_scalar"] = True
        if backward:
            created.meta["is_backward"] = True
        return created

    def read(extent):
        source = _carrier(analysis, shapes, node, extent)
        if source is None:
            return None
        carrier, axis = source
        with graph.inserting_before(node):
            created = graph.call_function(sym_size, (carrier, axis))
        return mark(created, _subs(extent, analysis.hints))

    direct = read(expr)
    if direct is not None:
        return direct
    expanded = sympy.expand(expr)
    constant = int(expanded.as_coeff_add()[0])
    total = None
    for symbol in sorted(expanded.free_symbols, key=str):
        coefficient = expanded.coeff(symbol)
        if coefficient.free_symbols or not coefficient.is_integer:
            raise UnresolvedDataExtents(f"{node.name}: extent {expr} is not affine")
        term = read(symbol)
        if term is None:
            raise UnresolvedDataExtents(
                f"{node.name}: no value before it carries the length {symbol}"
            )
        if int(coefficient) != 1:
            with graph.inserting_before(node):
                term = mark(
                    graph.call_function(operator.mul, (term, int(coefficient))),
                    int(coefficient) * analysis.hints[symbol],
                )
        if total is None:
            total = term
        else:
            with graph.inserting_before(node):
                total = mark(
                    graph.call_function(operator.add, (total, term)),
                    int(_subs(sympy.sympify(total.meta["val"]) + term.meta["val"], {})),
                )
    if total is None:
        raise UnresolvedDataExtents(f"{node.name}: extent {expr} names no length")
    if constant:
        with graph.inserting_before(node):
            total = mark(
                graph.call_function(operator.add, (total, constant)),
                total.meta["val"] + constant,
            )
    return total


def _carrier(analysis: _Analysis, shapes: dict, node: Any, symbol: Any):
    """A tensor before ``node`` with an axis exactly ``symbol`` long.

    One on the same side of the forward/backward cut is preferred, so the
    backward does not keep a forward value alive only to read its length.
    """

    backward = bool(node.meta.get("is_backward"))
    best = None
    for other in analysis.nodes:
        if analysis.order[other] >= analysis.order[node]:
            break
        shape = shapes.get(other)
        if not isinstance(shape, tuple) or not _is_tensor(_val(other)):
            continue
        for axis, extent in enumerate(shape):
            if sympy.sympify(extent) == sympy.sympify(symbol):
                same_side = bool(other.meta.get("is_backward")) == backward
                if best is None or (same_side and not best[2]):
                    best = (other, axis, same_side)
                break
    if best is None:
        if symbol not in analysis.producer_of:
            return None
        producer, axis = analysis.producer_of[symbol]
        if analysis.order[producer] < analysis.order[node]:
            return producer, axis
        return None
    return best[0], best[1]


def _annotate(gm: Any, analysis: _Analysis, shapes: dict) -> None:
    for node in analysis.nodes:
        shape = shapes.get(node)
        if node.op == "placeholder" and node in analysis.tangent_sources:
            shape = shapes.get(analysis.tangent_sources[node], shape)
        if isinstance(shape, tuple):
            extents = [
                str(e) if sympy.sympify(e).free_symbols else None for e in shape
            ]
            if any(extents):
                node.meta["data_extents"] = extents
        elif isinstance(shape, list):
            items = []
            for item in shape:
                if item is None:
                    items.append(None)
                else:
                    extents = [
                        str(e) if sympy.sympify(e).free_symbols else None for e in item
                    ]
                    items.append(extents if any(extents) else None)
            if any(items):
                node.meta["data_extents_items"] = items
        scalar = analysis.scalars.get(node) if hasattr(analysis, "scalars") else None
        if scalar is not None and sympy.sympify(scalar).free_symbols:
            node.meta["data_extent_scalar"] = str(scalar)
    gm.meta["data_extent_hints"] = {str(s): analysis.hints[s] for s in analysis.symbols}


__all__ = ["UnresolvedDataExtents", "recover_data_extents"]
