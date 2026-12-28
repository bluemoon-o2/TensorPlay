"""Pre-grad graph passes run on captured forward graphs before AOT autograd tracing."""

from __future__ import annotations

import operator
from typing import Any

import tensorplay as tp
import tensorplay.nn.functional as F
from tensorplay.graph import GraphModule
from tensorplay.graph.node import Node

tp_ops = tp.ops.tp

_CONV_TARGETS = (
    F.conv1d,
    F.conv2d,
    F.conv3d,
    tp.conv1d,
    tp.conv2d,
    tp.conv3d,
    tp_ops.conv1d.default,
    tp_ops.conv2d.default,
    tp_ops.conv3d.default,
)

_CONV_EXPECTED_RANK = {
    F.conv1d: 3,
    tp.conv1d: 3,
    tp_ops.conv1d.default: 3,
    F.conv2d: 4,
    tp.conv2d: 4,
    tp_ops.conv2d.default: 4,
    F.conv3d: 5,
    tp.conv3d: 5,
    tp_ops.conv3d.default: 5,
}


def _static_shape(val: Any) -> tuple[int, ...] | None:
    if val is None or not hasattr(val, "shape"):
        return None
    try:
        shape = tuple(int(s) for s in val.shape)
    except Exception:
        return None
    if any(s <= 0 for s in shape):
        return None
    return shape


def _is_mutating_node(node: Node) -> bool:
    if node.op == "call_method":
        name = str(node.target)
        return name.endswith("_") and not name.startswith("__")
    if node.op == "call_function":
        name = str(
            getattr(node.target, "_opname", None)
            or getattr(node.target, "__name__", "")
        )
        base = name.split(".", 1)[0]
        return base.endswith("_") and not base.startswith("__")
    return False


def _match_dim0_index(node: Node) -> tuple[Node, int] | None:
    """Return ``(base, idx)`` if ``node`` indexes ``base`` along dim 0 at int ``idx``."""
    if node.op != "call_function" or node.kwargs:
        return None
    if (
        node.target is operator.getitem
        and len(node.args) == 2
        and isinstance(node.args[0], Node)
        and type(node.args[1]) is int
    ):
        return node.args[0], node.args[1]
    if (
        node.target is tp_ops.select.int
        and len(node.args) == 3
        and isinstance(node.args[0], Node)
        and node.args[1] == 0
        and type(node.args[2]) is int
    ):
        return node.args[0], node.args[2]
    return None


def fuse_stacked_conv(gm: GraphModule) -> bool:
    """Batch unrolled ``stack([conv(x[t], w, ...) for t in range(T)], dim=0)`` into one conv.

    When a loop applies the same convolution (identical weight, bias, and
    convolution parameters) across every slice ``x[0], ..., x[T-1]`` of a
    ``(T, N, C_in, *spatial)`` tensor and immediately stacks the results along
    dim 0, folding ``(T, N)`` into the batch axis reduces ``T`` convolution
    launches (and ``T`` backward launches) to one larger batched convolution
    while preserving exact mathematical semantics.
    """
    graph = gm.graph
    nodes_order = {n: i for i, n in enumerate(graph.nodes)}
    all_nodes = list(graph.nodes)
    changed = False

    for stack_node in list(graph.nodes):
        if stack_node.op != "call_function" or stack_node.target not in (
            tp.stack,
            tp_ops.stack.default,
        ):
            continue
        if not stack_node.args or not isinstance(stack_node.args[0], (list, tuple)):
            continue
        # Only match dim=0 stack.
        if len(stack_node.args) == 1:
            dim = stack_node.kwargs.get("dim", 0)
            if len(stack_node.kwargs) > (1 if "dim" in stack_node.kwargs else 0):
                continue
        elif len(stack_node.args) == 2 and not stack_node.kwargs:
            dim = stack_node.args[1]
        else:
            continue
        if dim != 0:
            continue

        conv_nodes = stack_node.args[0]
        T = len(conv_nodes)
        if T < 2 or not all(isinstance(c, Node) for c in conv_nodes):
            continue

        c0 = conv_nodes[0]
        if (
            c0.op != "call_function"
            or c0.target not in _CONV_TARGETS
            or len(c0.args) < 2
        ):
            continue
        expected_rank = _CONV_EXPECTED_RANK[c0.target]
        c0_rest_args = c0.args[1:]
        c0_kwargs = c0.kwargs

        # Every conv in the stack must share the exact same target, weight,
        # bias, and convolution parameters, have stack_node as its sole user,
        # and read contiguous dim-0 slices x[0], x[1], ..., x[T-1] of one tensor.
        base_x: Node | None = None
        slice_nodes: list[Node] = []
        valid = True
        for t, c_node in enumerate(conv_nodes):
            if (
                c_node.op != "call_function"
                or c_node.target is not c0.target
                or len(c_node.users) != 1
                or c_node.args[1:] != c0_rest_args
                or c_node.kwargs != c0_kwargs
            ):
                valid = False
                break
            x_t = c_node.args[0]
            if not isinstance(x_t, Node):
                valid = False
                break
            matched = _match_dim0_index(x_t)
            if matched is None:
                valid = False
                break
            cand_base, idx = matched
            if idx != t:
                valid = False
                break
            if base_x is None:
                base_x = cand_base
            elif cand_base is not base_x:
                valid = False
                break
            slice_nodes.append(x_t)
        if not valid or base_x is None:
            continue

        base_shape = _static_shape(base_x.meta.get("val"))
        out0_shape = _static_shape(c0.meta.get("val"))
        if (
            base_shape is None
            or out0_shape is None
            or len(base_shape) != expected_rank + 1
            or len(out0_shape) != expected_rank
            or base_shape[0] != T
            or base_shape[1] != out0_shape[0]
        ):
            continue

        # Ensure neither base_x nor weight/bias is mutated between the first
        # slice/conv and the stack node.
        watched: set[Node] = {base_x}
        for a in c0_rest_args:
            if isinstance(a, Node):
                watched.add(a)
        for v in c0_kwargs.values():
            if isinstance(v, Node):
                watched.add(v)
        start_pos = min(nodes_order[slice_nodes[0]], nodes_order[c0])
        end_pos = nodes_order[stack_node]
        has_mutation = False
        for mid in all_nodes[start_pos:end_pos]:
            if _is_mutating_node(mid) and mid.args and mid.args[0] in watched:
                has_mutation = True
                break
        if has_mutation:
            continue

        N = base_shape[1]
        in_flat_shape = (T * N, *base_shape[2:])
        out_unflat_shape = (T, *out0_shape)

        with graph.inserting_before(stack_node):
            x_flat = graph.call_method("reshape", (base_x, *in_flat_shape))
            y_flat = graph.call_function(
                c0.target, (x_flat, *c0_rest_args), dict(c0_kwargs)
            )
            y_out = graph.call_method("reshape", (y_flat, *out_unflat_shape))
            y_out.meta.update(stack_node.meta)

        stack_node.replace_all_uses_with(y_out)
        graph.erase_node(stack_node)
        for c_node in reversed(conv_nodes):
            if not c_node.users:
                graph.erase_node(c_node)
        for s_node in reversed(slice_nodes):
            if not s_node.users:
                graph.erase_node(s_node)
        changed = True

    if changed:
        gm.recompile()
    return changed


def pre_grad_passes(gm: GraphModule) -> GraphModule:
    """Run Stax pre-grad graph passes on a captured forward ``GraphModule``."""
    fuse_stacked_conv(gm)
    return gm
