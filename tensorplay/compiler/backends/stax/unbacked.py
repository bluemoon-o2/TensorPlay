"""Extents the data decides, carried through a compiled region as symbols.

How many positions a mask selects, how many entries of a routing table are
not zero: these lengths are only known once the region runs.  A region that
contains such a call used to be refused, because every later kernel would
have been written against the length the traced example happened to have.

Here such a length becomes an *unbacked* symbol instead.  The call that
produces it is still handed to the framework, which measures the answer as it
runs; the wrapper then reads the length off the result (``u0 =
buf3.size(0)``) and every later kernel takes ``u0`` as an argument, the same
way it takes a dynamic input extent.  Nothing downstream is sized from the
sample, so the compiled form is correct for every call, including calls that
select nothing.

Two things live here:

* the producers -- ``nonzero`` and the forms that reduce to it (indexing by a
  mask, ``masked_select``) -- which mint the symbol and record how the wrapper
  binds it; and
* the shape probe used by calls handed to the framework that *read* a value
  whose extent is such a symbol and have no layout rule of their own: their
  result extents are measured on meta tensors under two different
  substitutions and expressed as affine functions of the symbols, or bound
  from the result at run time when no such function fits.
"""

from __future__ import annotations

import itertools
from typing import Any, Callable, Sequence

import sympy

import tensorplay as tp
from tensorplay.utils import _pytree as pytree

from .virtualized import V


def _shape_env():
    return V.graph.sizevars.shape_env


def is_unbacked(symbol: Any) -> bool:
    """Whether a symbol stands for a length the data decides."""

    if not isinstance(symbol, sympy.Symbol):
        return False
    return symbol.name.startswith("u")


def unbacked_symbols_of(values: Sequence[Any]) -> set:
    """The data-decided symbols any of these extents mention."""

    found: set = set()
    for value in values:
        if isinstance(value, sympy.Basic):
            found.update(s for s in value.free_symbols if is_unbacked(s))
    return found


def node_unbacked_symbols(node: Any) -> set:
    """The data-decided symbols a lowered value's size or strides mention."""

    try:
        return unbacked_symbols_of([*node.get_size(), *node.get_stride()])
    except (AttributeError, NotImplementedError, TypeError):
        try:
            return unbacked_symbols_of(list(node.get_size()))
        except (AttributeError, NotImplementedError, TypeError):
            return set()


def fresh_extent(hint: int | None, upper: Any = None) -> sympy.Symbol:
    """A new symbol for a length the data decides.

    ``hint`` is the length the traced example had.  It is never used to
    decide anything about correctness -- only to choose between equivalent
    kernels (block sizes, autotuning), which is what an optimization hint is
    for.  ``upper`` bounds the symbol when the producer cannot return more
    elements than it reads.
    """

    shape_env = _shape_env()
    symint = shape_env.create_unbacked_symint()
    symbol = getattr(symint, "node", symint)
    symbol = getattr(symbol, "expr", symbol)
    if not isinstance(symbol, sympy.Symbol):
        symbol = sympy.sympify(symbol)
    # The symbol is bound by the producer below, not by a traced value, so it
    # is not left pending for anything that would look for it in one.
    pending = getattr(shape_env, "pending_fresh_unbacked_symbols", None)
    if pending is not None and symbol in pending:
        pending.remove(symbol)
    upper_int: int | None = None
    if upper is not None:
        try:
            upper_int = int(upper)
        except (TypeError, ValueError):
            upper_int = None
    if upper_int is not None:
        try:
            shape_env.constrain_symbol_range(symbol, compiler_min=0, compiler_max=upper_int)
        except Exception:  # noqa: BLE001 - a bound is an optimisation only
            pass
    if hint is not None:
        hint = max(int(hint), 1)
        if upper_int is not None:
            hint = min(hint, max(upper_int, 1))
        shape_env.var_to_hint_override[symbol] = hint
    return symbol


def _numel(sizes: Sequence[Any]) -> Any:
    total = sympy.S.One
    for extent in sizes:
        total = total * sympy.sympify(extent)
    return total


def _traced_hint(position: int = 0) -> int | None:
    """The data-decided length the traced example had, at one axis."""

    node = getattr(V.graph, "current_node", None)
    val = None if node is None else node.meta.get("val")
    if isinstance(val, (list, tuple)):
        val = next((v for v in val if isinstance(v, tp.Tensor)), None)
    if not isinstance(val, tp.Tensor):
        return None
    try:
        return int(val.shape[position])
    except (IndexError, TypeError, ValueError):
        return None


def nonzero(x: Any, hint: int | None = None) -> Any:
    """The positions of a value that are not zero, as a ``(u, ndim)`` table.

    The count ``u`` is a fresh unbacked symbol bound from the result as soon
    as the call has run.
    """

    from . import ir
    from .ir import FallbackKernel, FixedLayout, TensorBox
    from tensorplay.graph.experimental.symbolic_shapes import CallMethodKey

    x = ir.ExternKernel.realize_input(x)
    sizes = list(x.get_size())
    ndim = len(sizes)
    count = fresh_extent(hint, _numel(sizes) if sizes else 1)
    layout = FixedLayout(
        x.get_device(),
        tp.int64,
        (count, ndim),
        _nonzero_strides(x.get_device(), ndim, count),
        0,
    )
    kernel = FallbackKernel(
        layout=layout,
        kernel=tp.ops.tp.nonzero.default,
        tensor_args=(x,),
        nontensor_args=(),
        unflatten_args=lambda tensors, others: ((tensors[0],), {}),
        kwargs={},
        unbacked_bindings={
            count: (CallMethodKey("size"), pytree.SequenceKey(0)),
        },
    )
    return TensorBox.create(kernel)


_NONZERO_ORDER: dict = {}


def _nonzero_strides(device: Any, ndim: int, count: Any) -> tuple:
    """The strides the framework's ``nonzero`` gives its ``(count, ndim)`` table.

    Backends disagree: the host writes the table row by row, a device kernel
    may write it column by column.  Which one a device uses is measured once
    on a small table rather than assumed, because a layout that does not match
    what the call returns would make every later read address the wrong
    element.
    """

    if ndim <= 1:
        return (max(ndim, 1), 1)
    key = (getattr(device, "type", str(device)), ndim)
    order = _NONZERO_ORDER.get(key)
    if order is None:
        try:
            with tp.no_grad():
                table = tp.ones((2,) * ndim, device=device).nonzero()
            rows = int(table.shape[0])
            stride = tuple(int(s) for s in table.stride())
            if stride == (ndim, 1):
                order = "rows"
            elif stride == (1, rows):
                order = "columns"
            else:
                order = "unknown"
        except Exception:  # noqa: BLE001
            order = "unknown"
        _NONZERO_ORDER[key] = order
    if order == "rows":
        return (ndim, 1)
    if order == "columns":
        return (1, count)
    raise NotImplementedError(
        f"nonzero on {key[0]} returns a table in a layout this compiler does not know"
    )


def expand_mask_indices(x: Any, indices: Sequence[Any]) -> list | None:
    """Indices with every mask replaced by the positions it selects.

    ``x[mask]`` is ``x[mask.nonzero().unbind(1)]``: a mask over ``k`` axes
    names the positions where it holds, and those positions are ``k`` ordinary
    index columns of one data-decided length.  Returns ``None`` when no index
    is a mask.
    """

    from .ir import TensorBox
    from .op_lowerings import lower_select, to_dtype

    def select(value: Any, dim: int, position: int) -> Any:
        viewed = lower_select(value, dim, position)
        return viewed if isinstance(viewed, TensorBox) else TensorBox(viewed)

    if not any(
        i is not None and i.get_dtype() in (tp.bool, tp.uint8) for i in indices
    ):
        return None
    x_sizes = list(x.get_size())
    expanded: list = []
    axis = 0
    for index in indices:
        if index is None:
            expanded.append(None)
            axis += 1
            continue
        if index.get_dtype() not in (tp.bool, tp.uint8):
            expanded.append(index)
            axis += 1
            continue
        mask_sizes = list(index.get_size())
        k = len(mask_sizes)
        if k == 0:
            # A zero-dimensional mask selects the whole value or nothing; it
            # adds an axis rather than consuming one, which the gather below
            # does not express.
            raise NotImplementedError("zero-dimensional mask index")
        for offset, extent in enumerate(mask_sizes):
            if axis + offset >= len(x_sizes):
                raise IndexError("too many indices for tensor")
            V.graph.sizevars.check_equals(extent, x_sizes[axis + offset])
        if index.get_dtype() != tp.bool:
            index = to_dtype(index, tp.bool)
        table = nonzero(index, hint=_mask_hint(indices, index))
        for column in range(k):
            expanded.append(select(table, 1, column))
        axis += k
    return expanded


def _mask_hint(indices: Sequence[Any], mask: Any) -> int | None:
    """The traced selection count of a mask index, read off the traced result.

    Advanced indexing puts the gathered axis where the first tensor index was
    when the tensor indices are adjacent, and in front otherwise; either way
    a single mask's count is the extent at that axis of the traced result.
    """

    positions = [p for p, i in enumerate(indices) if i is not None]
    adjacent = positions == list(range(positions[0], positions[-1] + 1))
    return _traced_hint(positions[0] if adjacent else 0)


# -- shape probing -------------------------------------------------------

#: Values substituted for data-decided symbols while measuring a call.  Two
#: distinct primes larger than any small static extent, so an axis that
#: follows a symbol is not confused with one that merely has the same length.
_PROBE_VALUES = (37, 53, 71)


def _meta_operand(node: Any, assignment: dict) -> Any:
    from .ir import is_storage_and_layout

    sizevars = V.graph.sizevars

    def concrete(expr: Any) -> int:
        expr = sympy.sympify(expr)
        if expr.free_symbols:
            expr = expr.xreplace(assignment)
        if expr.free_symbols:
            expr = sympy.sympify(sizevars.optimization_hint(expr, fallback=8192))
        return int(expr)

    sizes = [concrete(s) for s in node.get_size()]
    if is_storage_and_layout(node):
        strides = [concrete(s) for s in node.get_layout().stride]
    else:
        strides = _contiguous(sizes)
    return tp.empty_strided(sizes, strides, dtype=node.get_dtype(), device="meta")


def _contiguous(sizes: Sequence[int]) -> list:
    strides = []
    running = 1
    for extent in reversed(sizes):
        strides.append(running)
        running *= max(int(extent), 1)
    return list(reversed(strides))


def probe_layouts(
    kernel: Callable,
    tensor_args: Sequence[Any],
    other_args: Sequence[Any],
    unflatten: Callable,
) -> list | None:
    """Symbolic result layouts for a call that reads data-decided extents.

    The call is run on meta tensors for two (and, to check, three)
    substitutions of the data-decided symbols.  Each result extent and
    stride is fitted as ``c + sum(a_i * u_i)``; a fit that the check
    substitution confirms is the symbolic value.  Returns one ``(sizes,
    strides)`` per tensor result, or ``None`` when the call cannot be
    measured this way.  An extent with no affine fit is reported as ``None``
    in its slot so the caller can bind it from the result at run time.
    """

    symbols = sorted(
        set().union(*(node_unbacked_symbols(t) for t in tensor_args)), key=str
    )
    if not symbols:
        return None

    def run(values: Sequence[int]):
        assignment = dict(zip(symbols, values))
        metas = [_meta_operand(t, assignment) for t in tensor_args]
        args, kwargs = unflatten(metas, list(other_args))
        with tp.no_grad():
            out = kernel(*args, **kwargs)
        leaves = [
            leaf for leaf in pytree.tree_leaves(out) if isinstance(leaf, tp.Tensor)
        ]
        return [
            (tuple(int(s) for s in leaf.shape), tuple(int(s) for s in leaf.stride()))
            for leaf in leaves
        ]

    # One base run, then one run per symbol with only that symbol moved.
    base_values = [_PROBE_VALUES[0]] * len(symbols)
    try:
        base = run(base_values)
        moved = []
        for index in range(len(symbols)):
            values = list(base_values)
            values[index] = _PROBE_VALUES[1]
            moved.append(run(values))
        check_values = [
            _PROBE_VALUES[2] + 2 * index for index in range(len(symbols))
        ]
        check = run(check_values)
    except Exception:  # noqa: BLE001 - no meta kernel, or not measurable
        return None

    delta = _PROBE_VALUES[1] - _PROBE_VALUES[0]

    def fit(get: Callable[[Any], int]) -> Any:
        b = get(base)
        coefficients = []
        for index in range(len(symbols)):
            change = get(moved[index]) - b
            if change % delta:
                return None
            coefficients.append(change // delta)
        constant = b - sum(c * _PROBE_VALUES[0] for c in coefficients)
        predicted = constant + sum(
            c * v for c, v in zip(coefficients, check_values)
        )
        if predicted != get(check):
            return None
        return sympy.Integer(constant) + sum(
            (sympy.Integer(c) * s for c, s in zip(coefficients, symbols)),
            sympy.S.Zero,
        )

    layouts = []
    for out_index in range(len(base)):
        if any(len(m) != len(base) for m in moved) or len(check) != len(base):
            return None
        rank = len(base[out_index][0])
        sizes = []
        strides = []
        for axis in range(rank):
            sizes.append(
                fit(lambda runs, o=out_index, a=axis: runs[o][0][a])
            )
            strides.append(
                fit(lambda runs, o=out_index, a=axis: runs[o][1][a])
            )
        layouts.append((sizes, strides))
    return layouts


def bind_unfitted(layouts: list, outputs_are_single: bool) -> tuple[list, dict]:
    """Fresh symbols for extents the probe could not express, and their bindings.

    Strides that did not fit are made contiguous over the final sizes, which
    is what every framework call that returns fresh memory produces.
    """

    from tensorplay.graph.experimental.symbolic_shapes import CallMethodKey

    bindings: dict = {}
    resolved = []
    for out_index, (sizes, strides) in enumerate(layouts):
        final_sizes = []
        for axis, extent in enumerate(sizes):
            if extent is None:
                symbol = fresh_extent(None)
                path = (CallMethodKey("size"), pytree.SequenceKey(axis))
                if not outputs_are_single:
                    path = (pytree.SequenceKey(out_index), *path)
                bindings[symbol] = path
                extent = symbol
            final_sizes.append(extent)
        if any(s is None for s in strides):
            running = sympy.S.One
            contiguous = []
            for extent in reversed(final_sizes):
                contiguous.append(running)
                running = running * extent
            strides = list(reversed(contiguous))
        resolved.append((tuple(final_sizes), tuple(strides)))
    return resolved, bindings


def operands_read_unbacked(tensor_args: Sequence[Any]) -> bool:
    return any(node_unbacked_symbols(t) for t in tensor_args)


__all__ = [
    "bind_unfitted",
    "expand_mask_indices",
    "fresh_extent",
    "is_unbacked",
    "node_unbacked_symbols",
    "nonzero",
    "operands_read_unbacked",
    "probe_layouts",
    "unbacked_symbols_of",
]
