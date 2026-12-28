"""Validate the layout relations and constraints used by generated kernels."""

from __future__ import annotations

import math

import sympy
from sympy.printing.pycode import PythonCodePrinter


class _GuardPrinter(PythonCodePrinter):
    def _print_FloorDiv(self, expr):
        left, right = map(self._print, expr.args)
        return f"(({left}) // ({right}))"

    def _print_ModularIndexing(self, expr):
        value, divisor, modulus = map(self._print, expr.args)
        return f"((({value}) // ({divisor})) % ({modulus}))"

    def _exact_quotient(self, expr):
        numerator, denominator = sympy.fraction(sympy.together(expr.args[0]))
        if denominator.is_Integer and int(denominator) > 0:
            return self._print(numerator), int(denominator)
        return None

    def _print_floor(self, expr):
        # Sizes and the quotients derived from them are whole numbers, so a
        # floor is an integer division.  Writing it through floating point
        # (`floor(x / 7)` as `math.floor((1/7) * x)`) can round a sum such as
        # 6/7 + 1/7 below the integer it equals and pick the wrong branch.
        parts = self._exact_quotient(expr)
        if parts is None:
            return super()._print_floor(expr)
        numerator, denominator = parts
        return f"(({numerator}) // {denominator})"

    def _print_ceiling(self, expr):
        parts = self._exact_quotient(expr)
        if parts is None:
            return super()._print_ceiling(expr)
        numerator, denominator = parts
        return f"(-(-({numerator}) // {denominator}))"


class _Readings:
    """How the written-out check reads one value's metadata.

    The check runs on every call, so what it costs is how often it reaches
    into a value: every ``size()`` is a call that also builds a fresh sequence
    to be thrown away, and asking once per dimension pays that once per
    dimension.  Each value's sizes and strides are therefore read once, and
    the relations are written against what was read: a length, an entry, or
    nothing at all when a value's metadata is not consulted.
    """

    def __init__(self) -> None:
        self.declarations: list[str] = []
        self._names: dict[str, str] = {}

    def _declare(self, index: int, kind: str) -> str:
        key = f"{kind}{index}"
        name = self._names.get(key)
        if name is None:
            name = f"_{kind}{index}"
            self._names[key] = name
            self.declarations.append(f"    {name} = args[{index}].{kind}()")
        return name

    def sizes(self, index: int) -> str:
        return self._declare(index, "size")

    def strides(self, index: int) -> str:
        return self._declare(index, "stride")

    def size_at(self, index: int, dim: int) -> str:
        return f"{self.sizes(index)}[{dim}]"

    def stride_at(self, index: int, dim: int) -> str:
        return f"{self.strides(index)}[{dim}]"

    def rank(self, index: int) -> str:
        # The sizes of a value are as long as its rank, so the length of what
        # was read answers it rather than asking the same value again.
        return f"len({self.sizes(index)})"


class _Checks:
    """The conditions of one check, in the order they were found."""

    def __init__(self) -> None:
        self.items: list[str] = []
        self._seen: set[str] = set()

    def add(self, text: str) -> None:
        if text not in self._seen:
            self._seen.add(text)
            self.items.append(text)

    def relation(self, left: str, right: str) -> None:
        """Record ``left == right`` unless both sides are the same reading.

        A relation whose sides are one read of one value holds by
        construction -- the read that gave a dimension its value is the read
        being compared against it -- so recording it would only pay for the
        comparison.  The value is still checked against every other side
        expressed in terms of that dimension.
        """

        if left != right:
            self.add(f"{left} == ({right})")


def _guard_function(readings: _Readings, assignments: list[str], checks: _Checks):
    body = " and ".join(checks.items) or "True"
    source = "\n".join(
        ["def check(args):", *readings.declarations, *assignments, f"    return {body}"]
    )
    namespace = {"math": math}
    exec(compile(source, "<shape-guards>", "exec"), namespace)
    return namespace["check"], source


def build_capture_guard(module):
    """Check the decisions and fixed dimensions used during shape capture."""

    dims = module.meta.get("symbolic_dims")
    if dims is None:
        return None
    printer = _GuardPrinter()
    positions = {node.target: i for i, node in enumerate(module.graph.placeholders)}
    replacements = {}
    assignments = []
    readings = _Readings()
    checks = _Checks()
    for symbol in dims.symbols:
        name, axis, scale, offset = dims.source(symbol)
        replacement = sympy.Symbol(f"capture_{len(replacements)}")
        replacements[symbol] = replacement
        read = readings.size_at(positions[name], axis)
        assignments.append(f"    {replacement} = ({read} - {offset}) // {scale}")
        # The declaration also bounds the symbol and ties every site that
        # reads it to one exact size.  Without these checks a declared max
        # (or an even-size relation such as ``2 * Dim("half")``) would be
        # ignored by a region whose first example happened to satisfy it.
        spec = dims.symbols[symbol].spec
        lower = getattr(spec, "min", None)
        upper = getattr(spec, "max", None)
        if lower:
            checks.add(f"{replacement} >= {lower}")
        if upper is not None:
            checks.add(f"{replacement} <= {upper}")
        for site_name, axes in dims.sites.items():
            if site_name not in positions:
                continue
            for site_axis, (expression, _example) in axes.items():
                if symbol not in expression.free_symbols:
                    continue
                checks.relation(
                    readings.size_at(positions[site_name], site_axis),
                    printer.doprint(expression.xreplace(replacements)),
                )
    for guard in dims.guards:
        expression = guard.fact.xreplace(replacements)
        if expression.free_symbols - set(replacements.values()):
            raise NotImplementedError("shape decision depends on an unbound dimension")
        checks.add(f"({printer.doprint(expression)})")
    for name, axis, size in module.meta.get("static_shape_dims", ()):
        checks.relation(readings.size_at(positions[name], axis), str(size))
    check, source = _guard_function(readings, assignments, checks)
    check.source = source
    return check


def _is_unbacked(symbol) -> bool:
    """Whether a symbol is a length the data decided rather than an input extent."""

    return str(symbol).startswith("u")


def build_input_guard(graph):
    """Compile a check over input metadata, without retaining sample tensors."""

    printer = _GuardPrinter()
    readings = _Readings()
    checks = _Checks()
    bindings = {}
    layouts = []
    scalars = []
    for index, name in enumerate(graph.graph_input_names):
        value = graph.graph_inputs.get(name)
        if isinstance(value, sympy.Symbol):
            bindings.setdefault(value, f"args[{index}]")
        if isinstance(value, sympy.Basic):
            scalars.append((index, value))
        if not hasattr(value, "get_size"):
            continue
        sizes, strides = value.get_size(), value.get_stride()
        all_static_sizes = all(
            isinstance(e, (int, sympy.Integer)) for e in sizes
        )
        all_static_strides = all(
            isinstance(e, (int, sympy.Integer)) for e in strides
        )
        if all_static_sizes and all_static_strides:
            size_tup = tuple(int(e) for e in sizes)
            stride_tup = tuple(int(e) for e in strides)
            checks.add(f"{readings.sizes(index)} == {size_tup!r}")
            checks.add(f"{readings.strides(index)} == {stride_tup!r}")
        else:
            layouts.append((index, sizes, strides))
            checks.relation(readings.rank(index), str(len(sizes)))
            for kind, expressions in (("size", sizes), ("stride", strides)):
                for dim, expr in enumerate(expressions):
                    if isinstance(expr, sympy.Symbol) and expr not in bindings:
                        bindings[expr] = (
                            readings.size_at(index, dim)
                            if kind == "size"
                            else readings.stride_at(index, dim)
                        )
        offset = graph.graph_input_storage_offsets[name]
        if isinstance(offset, sympy.Symbol) and offset not in bindings:
            bindings[offset] = f"args[{index}].storage_offset()"
        else:
            checks.relation(f"args[{index}].storage_offset()", printer.doprint(offset))

    used_symbols: set[sympy.Symbol] = set()

    def rendered(expr):
        syms = sympy.sympify(expr).free_symbols
        missing = syms - bindings.keys()
        if missing:
            raise NotImplementedError(f"shape constraint has unbound symbols: {missing}")
        used_symbols.update(syms)
        return printer.doprint(expr)

    for index, sizes, strides in layouts:
        for kind, expressions in (("size", sizes), ("stride", strides)):
            for dim, expr in enumerate(expressions):
                left = (
                    readings.size_at(index, dim)
                    if kind == "size"
                    else readings.stride_at(index, dim)
                )
                if not (isinstance(expr, sympy.Symbol) and bindings.get(expr) == left):
                    checks.relation(left, rendered(expr))
                size_symbols = sympy.sympify(expr).free_symbols
                if kind == "size" and size_symbols and not any(
                    _is_unbacked(s) for s in size_symbols
                ):
                    # A length the data decided upstream may be zero or one;
                    # only an extent the caller chose is assumed to be wide.
                    checks.add(f"{left} >= 2")
    for index, expression in scalars:
        checks.relation(f"args[{index}]", rendered(expression))
        if expression.free_symbols and not any(
            _is_unbacked(s) for s in expression.free_symbols
        ):
            checks.add(f"args[{index}] >= 2")
    for guard in graph.shape_env.guards:
        checks.add(f"({rendered(guard.expr)})")
    for assertions in graph.shape_env.deferred_runtime_asserts.values():
        for assertion in assertions:
            if sympy.sympify(assertion.expr).free_symbols - bindings.keys():
                # A fact about a length the region only learns while it runs
                # is checked where that length is bound, not on the inputs.
                continue
            checks.add(f"({rendered(assertion.expr)})")
    assignments = [
        f"    {symbol} = {source}"
        for symbol, source in bindings.items()
        if symbol in used_symbols
    ]
    check, source = _guard_function(readings, assignments, checks)
    capture_guard = build_capture_guard(graph.module)

    def validate(args):
        try:
            return bool(check(args)) and (capture_guard is None or bool(capture_guard(args)))
        except (AttributeError, IndexError, TypeError, ValueError, ZeroDivisionError):
            return False

    validate.source = source
    validate.capture_source = getattr(capture_guard, "source", None)
    return validate


def guard_payload(guard):
    """The source a stored artifact needs to rebuild its input guard."""

    if guard is None:
        return None
    return {
        "source": guard.source,
        "capture_source": getattr(guard, "capture_source", None),
    }


def guard_from_payload(payload):
    """Rebuild an input guard from the source stored with an artifact."""

    if payload is None:
        return None
    namespace = {"math": math}
    exec(compile(payload["source"], "<shape-guards>", "exec"), namespace)
    check = namespace["check"]
    capture_source = payload.get("capture_source")
    capture_guard = None
    if capture_source:
        capture_namespace = {"math": math}
        exec(
            compile(capture_source, "<shape-guards>", "exec"),
            capture_namespace,
        )
        capture_guard = capture_namespace["check"]

    def validate(args):
        try:
            return bool(check(args)) and (
                capture_guard is None or bool(capture_guard(args))
            )
        except (AttributeError, IndexError, TypeError, ValueError, ZeroDivisionError):
            return False

    validate.source = payload["source"]
    return validate
