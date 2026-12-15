"""Bind a complete, static inference region to a typed native call."""

from __future__ import annotations

import operator

import tensorplay as tp


def _ints(value):
    return isinstance(value, (tuple, list)) and all(type(i) is int for i in value)


def _matrix_bias(inputs):
    x, w, bias = inputs
    return (
        x.ndim == w.ndim == 2 and bias.ndim == 1
        and x.shape[1] == w.shape[0] and w.shape[1] == bias.shape[0]
    )


def _match(nodes, args, inputs):
    """Match the whole dataflow, including argument order and default values."""
    ops = tp.ops.tp
    first = nodes[0]
    a, kw = first.args, first.kwargs
    if first.target is ops.sum.dim_IntList and len(nodes) == len(args) == 1:
        if (
            len(a) == 3 and a[0] is args[0] and _ints(a[1]) and type(a[2]) is bool
            and not kw.keys() - {"dtype"} and kw.get("dtype") in (None, tp.undefined)
        ):
            return "sum.dim_IntList", (a[1], a[2])
    if kw:
        return None
    if len(nodes) == len(args) == 1:
        if (
            first.target in (ops.softmax.default, ops.log_softmax.default)
            and len(a) == 3 and a[0] is args[0] and type(a[1]) is int
            and a[2] in (None, tp.undefined)
        ):
            name = "softmax" if first.target is ops.softmax.default else "log_softmax"
            return name, (a[1],)
    if first.target is ops.native_layer_norm.default and len(nodes) == 2 and len(args) == 1:
        # Only the normalized output is live. A caller of either statistic
        # needs the full three-result operation.
        use = nodes[1]
        if (
            use.target is operator.getitem and use.args == (first, 0) and not use.kwargs
            and len(a) == 5 and a[0] is args[0] and _ints(a[1])
            and a[2] is None and a[3] is None and type(a[4]) is float
        ):
            return "layer_norm", (a[1], a[4])
    if first.target in (ops.mm.default, ops.matmul.default) and tuple(a) == args[:2]:
        if len(nodes) == 1 and len(args) == 2:
            return ("mm" if first.target is ops.mm.default else "matmul"), ()
        if len(nodes) == 2 and len(args) == 3:
            add = nodes[1]
            if (
                add.target is ops.add.Tensor and add.args == (first, args[2])
                and add.kwargs in ({}, {"alpha": 1}) and _matrix_bias(inputs)
            ):
                return "addmm", ()
    if first.target is ops.addmm.default and len(nodes) == 1 and len(args) == 3:
        if a == (args[2], args[0], args[1]) and _matrix_bias(inputs):
            return "addmm", ()
    if first.target is ops.conv2d.default and len(nodes) == 1 and len(args) == 2:
        if (
            len(a) == 7 and tuple(a[:2]) == args and a[2] is None
            and all(_ints(v) for v in a[3:6]) and type(a[6]) is int
        ):
            return "conv2d", tuple(a[3:])
    return None


def bind_region(gm, inputs):
    """Return a single-output native entry, or leave the region to scheduling."""
    if not 1 <= len(inputs) <= 3 or not all(type(x) is tp.Tensor for x in inputs):
        return None
    device = inputs[0].device
    if device.type not in ("cpu", "cuda") or any(
        x.device != device or x.dtype != tp.float32 or x.layout != tp.strided
        or x.requires_grad or not x.is_contiguous() for x in inputs
    ):
        return None
    nodes = tuple(gm.graph.nodes)
    args = tuple(gm.graph.placeholders)
    if len(args) != len(inputs) or nodes[:len(args)] != args:
        return None
    body = nodes[len(args):-1]
    if not 1 <= len(body) <= 3 or any(n.op != "call_function" for n in body):
        return None
    if nodes[-1].op != "output" or nodes[-1].args != ((body[-1],),):
        return None
    relu = body[-1].target is tp.ops.tp.relu.default
    if relu:
        if len(body) < 2 or body[-1].args != (body[-2],) or body[-1].kwargs:
            return None
        body = body[:-1]
    match = _match(body, args, inputs)
    if match is None:
        return None
    name, constants = match
    call = tp._C._stax.bind_dispatch_call(name, constants, relu)

    def compiled(*values):
        return call(list(values))

    compiled._tensorplay_direct_inference = call
    compiled._tensorplay_boxed_call = call
    compiled._tensorplay_dispatch_op = name
    return compiled
