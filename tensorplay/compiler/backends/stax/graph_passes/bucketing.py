import collections
import contextlib
import logging
import operator
from collections import defaultdict
from collections.abc import Callable
from typing import Any, Literal, TYPE_CHECKING, TypeAlias

import sympy

import tensorplay as tp
import tensorplay.distributed as dist
from tensorplay.utils import _pytree as pytree
from ....._higher_order_ops._hop_base import (
    detect_fake_mode,
    disable_proxy_modes_tracing,
)
from ..comm_analysis import (
    get_collective_type_from_kernel_name,
    NCCL_COLL,
)
from .utils import BitsetAncestors, _stable_topological_sort_region
from ..compile_log import timed_block
from ..compile_log import trace_structured
from ....._higher_order_ops.utils import make_graph
from .....graph import Graph, GraphModule, Node
from .....graph.traceback import NodeSource, NodeSourceAction
from .....graph.experimental.sympy_functions import OrderedSet


if TYPE_CHECKING:
    from .....distributed.distributed_core import GroupName


logger: logging.Logger = logging.getLogger(__name__)
logger.setLevel(logging.INFO)

overlap_log = tp.getArtifactLogger(__name__, "overlap")


def _resolve_group_name(group_name: Any) -> "GroupName":
    """Resolve group_name to a GroupName string.

    In compile-on-one-rank graphs, collective ops receive their
    group_name argument as an Graph Node reference (pointing to a
    mesh_get_process_group call) rather than a string literal. For
    bucketing key purposes we resolve via the ProcessGroup stored in
    node.meta["val"].
    """
    if isinstance(group_name, str):
        return group_name  # pyrefly: ignore [bad-return]
    pg = group_name.meta["val"]
    return pg.group_name


BucketMode: TypeAlias = Literal[
    "default", "custom_ops", "custom_ops_multidtype", "coalesced"
]


def _default_bucket_mode() -> BucketMode:
    from .. import config

    return config.tp_distributed_optimizations.bucket_mode or "default"


def _resolve_group_size(
    group_name: Any,
    node: Node | None = None,
    *,
    is_all_gather: bool | None = None,
) -> int:
    if isinstance(group_name, Node):
        pg = group_name.meta.get("val")
        if pg is not None and hasattr(pg, "size"):
            size = pg.size() if callable(pg.size) else pg.size
            return int(size)
    if isinstance(group_name, str):
        try:
            from .....distributed.distributed_core import _resolve_group

            return int(_resolve_group(group_name).size())
        except Exception:
            pass
    if node is not None and "val" in node.meta and node.all_input_nodes:
        out_val = node.meta["val"]
        in_val = node.all_input_nodes[0].meta.get("val")
        if hasattr(out_val, "shape") and hasattr(in_val, "shape"):
            out_n = _numel_hint_or_raise(out_val, context="collective group size")
            in_n = _numel_hint_or_raise(in_val, context="collective group size")
            if is_all_gather is True and in_n > 0 and out_n % in_n == 0:
                return out_n // in_n
            if is_all_gather is False and out_n > 0 and in_n % out_n == 0:
                return in_n // out_n
    return 1


def _extract_ag_args(
    node: Node,
) -> tuple[int, Any, bool, tuple[Any, ...]]:
    if _is_tp_collective_node(node):
        group_name = node.args[1]
        group_size = _resolve_group_size(group_name, node, is_all_gather=True)
        return group_size, group_name, True, tuple(node.args[2:])
    _, group_size, group_name = node.args[:3]
    return int(group_size), group_name, False, ()


def _extract_rs_args(node: Node) -> tuple[str, int, Any, bool]:
    if _is_tp_collective_node(node):
        group_name = node.args[1]
        group_size = _resolve_group_size(group_name, node, is_all_gather=False)
        return "sum", group_size, group_name, True
    _, reduce_op, group_size, group_name = node.args[:4]
    if not isinstance(reduce_op, str):
        raise AssertionError(f"expected reduce_op to be str, got {type(reduce_op)}")
    return reduce_op, int(group_size), group_name, False


def _extract_ar_args(node: Node) -> tuple[str, Any, bool]:
    _, reduce_op, group_name = node.args[:3]
    if not isinstance(reduce_op, str):
        raise AssertionError(f"expected reduce_op to be str, got {type(reduce_op)}")
    return reduce_op, group_name, _is_tp_collective_node(node)


# Helper functions moved to top for better organization
def _ag_group_key(node: Node) -> tuple[Any, ...]:  # type: ignore[name-defined]
    _, group_name, is_tp_coll, extra_args = _extract_ag_args(node)
    dtype = node.meta["val"].dtype
    resolved = _resolve_group_name(group_name)
    if is_tp_coll and extra_args:
        return (resolved, dtype, extra_args)
    return (resolved, dtype)


def _ag_group_key_multidtype(node: Node) -> tuple[Any, ...]:
    _, group_name, is_tp_coll, extra_args = _extract_ag_args(node)
    resolved = _resolve_group_name(group_name)
    if is_tp_coll and extra_args:
        return (resolved, extra_args)
    return (resolved,)


def _rs_group_key(node: Node) -> tuple[str, str, tp.dtype]:  # type: ignore[name-defined]
    reduce_op, _, group_name, _ = _extract_rs_args(node)
    dtype = node.meta["val"].dtype
    return (_resolve_group_name(group_name), reduce_op, dtype)


def _ar_group_key(node: Node) -> tuple[str, str, tp.dtype]:
    reduce_op, group_name, _ = _extract_ar_args(node)
    dtype = node.meta["val"].dtype
    return (_resolve_group_name(group_name), reduce_op, dtype)


def _compute_foreach_groups(
    ag_ins: list[tp.Tensor],
    out_dtypes: list[tp.dtype],  # type: ignore[name-defined]
) -> list[int] | None:
    """
    Compute groups of indices that have the same src/dst dtype and shape.

    Groups tensors by (src_dtype, dst_dtype, shape) to avoid falling back to the foreach slow path.

    Returns a flat list with -1 as group delimiter, or None if only one group exists.
    For example, groups [[0, 2], [1]] would be encoded as [0, 2, -1, 1].
    """
    groups: defaultdict[tuple[tp.dtype, tp.dtype, tuple[int, ...]], list[int]] = (
        defaultdict(list)
    )
    for i, (ag_in, out_dtype) in enumerate(zip(ag_ins, out_dtypes)):
        shape = tuple(
            _hint_int_or_raise(s, context="all-gather foreach grouping")
            for s in ag_in.shape
        )
        key = (ag_in.dtype, out_dtype, shape)
        groups[key].append(i)

    if len(groups) <= 1:
        return None

    # Encode as flat list with -1 as delimiter
    result: list[int] = []
    for i, group_indices in enumerate(groups.values()):
        result.extend(group_indices)
        if i < len(groups) - 1:
            result.append(-1)

    return result


# Bucketing has two separate shape contracts:
#
# 1. Semantic tensor shapes stay symbolic.  The traced bucket merge graph must
#    preserve runtime tensor expressions such as numel(), split sizes,
#    tp.empty extents, narrow offsets/lengths, and reshape shapes.  Those
#    values describe actual tensor semantics and must not be specialized from
#    optimization hints.
#
# 2. Optimization-policy choices may use hints.  Bucket byte accounting and
#    foreach grouping need Python integers to decide how to group collectives.
#    For those policy-only decisions, concrete ints, backed SymInts, hinted
#    unbacked SymInts, and derived expressions from hinted symbols are valid.
#    Unhinted symbolic values fail fast instead of forcing guards or guessing.
#
# In short: hints may decide which bucket/group we choose, but they must never
# replace symbolic sizes in the graph we trace for the bucketed collective.
def _hint_int_or_raise(value: object, *, context: str) -> int:
    if type(value) is int:
        return value

    if not isinstance(value, tp.SymInt):
        raise AssertionError(f"Expected int or SymInt for {context}, got {type(value)}")

    node = value.node
    if node._hint is not None:
        return int(node._hint)
    shape_env = node.shape_env
    if shape_env is None:
        raise AssertionError(f"ShapeEnv is required to hint {context}: {value}")

    expr = sympy.sympify(node.expr).xreplace(shape_env.replacements)
    expr = expr.xreplace(shape_env.backed_var_to_val)
    expr = expr.xreplace(shape_env.var_to_hint_override)
    if isinstance(expr, sympy.Expr):
        expr = expr.expand(identity=True)
    if getattr(expr, "free_symbols", None):
        raise RuntimeError(
            f"Could not extract optimization hint for {context}: {value}. "
            "Collective bucketing requires hinted symbolic sizes for policy "
            "decisions."
        )
    return int(expr)


def _numel_hint_or_raise(tensor: Any, *, context: str) -> int:
    numel_attr = getattr(tensor, "numel", None)
    if callable(numel_attr):
        return _hint_int_or_raise(numel_attr(), context=context)
    total = 1
    for dim in getattr(tensor, "shape", ()):
        total *= _hint_int_or_raise(dim, context=context)
    return total


def _size_bytes_hint_or_raise(
    tensor: Any,
    *,
    dtype: tp.dtype | None = None,
    context: str,
) -> int:
    if dtype is not None:
        element_size = dtype.itemsize
    else:
        elem_fn = getattr(tensor, "element_size", None)
        if callable(elem_fn):
            element_size = int(elem_fn())
        else:
            tensor_dtype = getattr(tensor, "dtype", None)
            element_size = int(getattr(tensor_dtype, "itemsize", 4))
    return _numel_hint_or_raise(tensor, context=context) * element_size


def _get_collective_node_from_wait(node: Node) -> Node | None:
    """Given a wait node, return the collective it waits on.

    Handles both standard (wait -> collective) and coalesced
    (wait -> getitem -> coalesced_collective) patterns.
    Returns None if the node is not a wait on a recognized NCCL collective.
    """
    if not is_wait_tensor(node):
        return None
    arg = node.args[0]
    if not isinstance(arg, Node):
        raise AssertionError(f"expected arg to be a Node, got {type(arg)}")
    if arg.op != "call_function":
        return None
    if arg.target is operator.getitem:
        if not isinstance(arg.args[0], Node):
            raise AssertionError(
                f"expected arg.args[0] to be a Node, got {type(arg.args[0])}"
            )
        arg = arg.args[0]
        if arg.op != "call_function":
            return None
    if not isinstance(arg.target, Callable):
        return None
    target_name = _get_target_name(arg.target)
    if not target_name:
        return None
    coll: NCCL_COLL = get_collective_type_from_kernel_name(target_name)
    if coll == NCCL_COLL.UNSUPPORTED:
        return None
    return arg


def _schedulable_wait_node(node: Node) -> bool:
    """Check if this wait node is schedulable (waits on a recognized NCCL collective)."""
    return _get_collective_node_from_wait(node) is not None


def _populate_node_meta(
    bucket_nodes: list[Node], new_nodes: list[Node]
):
    if bucket_nodes:
        for n in new_nodes:
            # For the following keys, we only store the information of the first node so
            # gm.print_readable shows some information
            # Full information is stored in "bucketing_{key}_sources"
            for key, default in [
                ("nn_module_stack", ""),
                ("fwd_nn_module_stack", ""),
                ("stack_trace", ""),
                ("custom", {}),
            ]:
                n.meta[key] = bucket_nodes[0].meta.get(key, default)

                # Collect sources from all bucket nodes for this metadata key, for debugging purposes only
                bucketing_sources_key = f"bucketing_{key}_sources"
                # Use set to remove duplicates
                if key == "stack_trace":
                    sources = OrderedSet(
                        [
                            node.meta.get(key, default)
                            for node in bucket_nodes
                            if node.meta.get(key, default)
                        ]
                    )
                else:
                    # type might not be hashable
                    sources = [
                        node.meta.get(key, default)
                        for node in bucket_nodes
                        if node.meta.get(key, default)
                    ]
                n.meta[bucketing_sources_key] = sources

            # used by tp provenance tracking
            n.meta["from_node"] = [
                NodeSource(
                    original_node,
                    "bucketing_pass",
                    [NodeSourceAction.CREATE, NodeSourceAction.REPLACE],
                )
                for original_node in bucket_nodes
            ]


def _meta_arg(arg: object) -> object:
    if isinstance(arg, Node):
        return arg.meta.get("val", arg)
    return arg


def _same_tensor_metadata(lhs: tp.Tensor, rhs: tp.Tensor) -> bool:
    def same_dim(lhs_dim: object, rhs_dim: object) -> bool:
        from ..sizevars import statically_known_true

        try:
            return statically_known_true(lhs_dim == rhs_dim)
        except Exception:
            return lhs_dim == rhs_dim

    def same_dims(lhs_dims: tuple[object, ...], rhs_dims: tuple[object, ...]) -> bool:
        return len(lhs_dims) == len(rhs_dims) and all(
            same_dim(lhs_dim, rhs_dim) for lhs_dim, rhs_dim in zip(lhs_dims, rhs_dims)
        )

    return (
        lhs.dtype == rhs.dtype
        and lhs.device == rhs.device
        and lhs.layout == rhs.layout
        and same_dims(tuple(lhs.shape), tuple(rhs.shape))
        and same_dims(tuple(lhs.stride()), tuple(rhs.stride()))
        and same_dim(lhs.storage_offset(), rhs.storage_offset())
    )


def _same_metadata(lhs: object, rhs: object) -> bool:
    lhs_leaves, lhs_spec = pytree.tree_flatten(lhs)
    rhs_leaves, rhs_spec = pytree.tree_flatten(rhs)
    if lhs_spec != rhs_spec or len(lhs_leaves) != len(rhs_leaves):
        return False
    for lhs_leaf, rhs_leaf in zip(lhs_leaves, rhs_leaves):
        if isinstance(lhs_leaf, tp.Tensor) or isinstance(rhs_leaf, tp.Tensor):
            if not isinstance(lhs_leaf, tp.Tensor) or not isinstance(
                rhs_leaf, tp.Tensor
            ):
                return False
            if not _same_tensor_metadata(lhs_leaf, rhs_leaf):
                return False
    return True


def _recompute_changed_user_metadata(start_users: list[Node]) -> None:
    """
    Repair fake metadata after bucketing replaces a value with a layout-different
    equivalent. The replacement is semantically valid, but downstream stride
    metadata is no longer valid until consumers are re-run from metadata.
    """
    worklist = collections.deque(start_users)
    queued: OrderedSet[Node] = OrderedSet(start_users)
    while worklist:
        node = worklist.popleft()
        queued.discard(node)
        if node.op != "call_function" or not callable(node.target):
            continue
        if "val" not in node.meta:
            continue

        args = pytree.tree_map(_meta_arg, node.args)
        kwargs = pytree.tree_map(_meta_arg, node.kwargs)
        if any(
            isinstance(leaf, Node)
            for leaf in pytree.tree_leaves((args, kwargs))
        ):
            continue

        fake_mode = detect_fake_mode((node.meta.get("val"), args, kwargs))
        try:
            with fake_mode if fake_mode is not None else contextlib.nullcontext():
                new_val = node.target(*args, **kwargs)
        except Exception:
            logger.debug(
                "Skipping metadata repair for bucketing user %s",
                node.name,
                exc_info=True,
            )
            continue

        if _same_metadata(node.meta["val"], new_val):
            continue

        node.meta["val"] = new_val
        for user in node.users:
            if user not in queued:
                queued.add(user)
                worklist.append(user)


def bucket_key(node: Node, mode: BucketMode | None = None) -> object | None:
    if is_all_gather_into_tensor(node):
        group_key_fn = (
            _ag_group_key_multidtype if mode and "multidtype" in mode else _ag_group_key
        )
        return group_key_fn(node)
    elif is_reduce_scatter_tensor(node):
        return _rs_group_key(node)
    elif is_all_reduce_tensor(node):
        return _ar_group_key(node)
    else:
        return None


def pick_bucket_dtype(dtypes: list[tp.dtype]) -> tp.dtype:  # type: ignore[name-defined]
    if len(dtypes) == 0:
        raise AssertionError("expected at least one dtype, got empty list")
    return min(dtypes, key=operator.attrgetter("itemsize"))


def bucket_cap_mb_by_bucket_idx_default(bucket_id: int) -> float:
    """
    Determine the size of a bucket based on its ID.

    Args:
    bucket_id (int): The ID of the bucket.

    Returns:
    float: The size of the bucket.
    """
    return 2000.0


def bucket_all_gather(
    gm: GraphModule,
    bucket_cap_mb_by_bucket_idx: Callable[[int], float] | None = None,
    mode: BucketMode | None = None,
) -> None:
    mode = mode or _default_bucket_mode()
    if bucket_cap_mb_by_bucket_idx is None:
        from .bucketing import (
            bucket_cap_mb_by_bucket_idx_default,  # pyrefly: ignore [missing-module-attribute]
        )

        bucket_cap_mb_by_bucket_idx = bucket_cap_mb_by_bucket_idx_default
    ag_buckets = bucket_all_gather_by_mb(gm, bucket_cap_mb_by_bucket_idx, None, mode)
    if len(ag_buckets) == 0:
        return
    merge_all_gather(gm, ag_buckets, mode)
    gm.recompile()


def bucket_reduce_scatter(
    gm: GraphModule,
    bucket_cap_mb_by_bucket_idx: Callable[[int], float] | None = None,
    mode: BucketMode | None = None,
) -> None:
    mode = mode or _default_bucket_mode()
    if bucket_cap_mb_by_bucket_idx is None:
        from .bucketing import (
            bucket_cap_mb_by_bucket_idx_default,  # pyrefly: ignore [missing-module-attribute]
        )

        bucket_cap_mb_by_bucket_idx = bucket_cap_mb_by_bucket_idx_default
    rs_buckets = bucket_reduce_scatter_by_mb(
        gm, bucket_cap_mb_by_bucket_idx, None, mode
    )
    if len(rs_buckets) == 0:
        return
    merge_reduce_scatter(gm, rs_buckets, mode)
    gm.recompile()


def _get_target_name(target: Any) -> str:
    op_def = getattr(target, "_op_def", None)
    if op_def is not None:
        op_name = getattr(op_def, "_name", None)
        if isinstance(op_name, str):
            return op_name
    raw_name = getattr(target, "_name", None)
    if isinstance(raw_name, str):
        return raw_name
    name_attr = getattr(target, "name", None)
    if callable(name_attr):
        try:
            resolved = name_attr()
            if isinstance(resolved, str):
                return resolved
        except Exception:
            pass
    elif isinstance(name_attr, str):
        return name_attr
    dunder_name = getattr(target, "__name__", None)
    return dunder_name if isinstance(dunder_name, str) else ""


def _is_custom_collective(target: Any, expected_name: str) -> bool:
    name = _get_target_name(target)
    if not name:
        return False
    return (
        name == expected_name
        or name == f"{expected_name}.default"
        or name.replace(".", "::", 1) == expected_name
    )


def _is_tp_collective_node(node: Node) -> bool:
    if node.op != "call_function":
        return False
    name = _get_target_name(node.target)
    return name.startswith("tp_collectives::") or name.startswith("tp_collectives.")


def _matches_tp_op(target: Any, op_name: str) -> bool:
    try:
        ns = getattr(tp.ops, "tp", None)
        packet = getattr(ns, op_name, None) if ns is not None else None
        default = getattr(packet, "default", None) if packet is not None else None
        return default is not None and target == default
    except AttributeError:
        return False


def is_all_gather_into_tensor(node: Node) -> bool:  # type: ignore[arg-type]
    return node.op == "call_function" and (
        _is_custom_collective(node.target, "tp_collectives::all_gather")
        or _is_custom_collective(node.target, "tp_collectives::all_gather_async")
        or _matches_tp_op(node.target, "all_gather_into_tensor")
        or _matches_tp_op(node.target, "all_gather_into_tensor_out")
    )


def is_reduce_scatter_tensor(node: Node) -> bool:
    return node.op == "call_function" and (
        _is_custom_collective(node.target, "tp_collectives::reduce_scatter")
        or _is_custom_collective(node.target, "tp_collectives::reduce_scatter_async")
        or _matches_tp_op(node.target, "reduce_scatter_tensor")
    )


def is_wait_tensor(node: Node) -> bool:
    return node.op == "call_function" and (
        _is_custom_collective(node.target, "tp_collectives::wait_tensor")
        or _matches_tp_op(node.target, "wait_tensor")
        or _get_target_name(node.target) == "wait_tensor"
    )


def is_all_reduce_tensor(node: Node) -> bool:
    return node.op == "call_function" and (
        _is_custom_collective(node.target, "tp_collectives::all_reduce")
        or _is_custom_collective(node.target, "tp_collectives::all_reduce_async")
        or _matches_tp_op(node.target, "all_reduce")
    )


def is_all_to_all_tensor(node: Node) -> bool:
    return node.op == "call_function" and _matches_tp_op(
        node.target, "all_to_all_single"
    )


def get_collective_type(node: Node) -> str:
    """Get the collective type name for a node."""
    if is_all_gather_into_tensor(node):
        return "all_gather"
    elif is_reduce_scatter_tensor(node):
        return "reduce_scatter"
    elif is_all_reduce_tensor(node):
        return "all_reduce"
    return ""


def get_full_bucket_key(
    node: Node, bucket_mode: BucketMode | None
) -> tuple[str, Any]:
    """Get the full bucket key including collective type and bucket key."""
    return (get_collective_type(node), bucket_key(node, mode=bucket_mode))


def is_wait_tensor_from_all_gather_into_tensor(node: Node) -> bool:
    return is_wait_tensor(node) and is_all_gather_into_tensor(node.args[0])  # type: ignore[arg-type]


def is_fsdp_all_gather(
    node: Node,
    all_node_ancestors: BitsetAncestors | None = None,
) -> bool:
    """Check if an all_gather derives from exactly one placeholder (parameter).

    A parameter is gathered on its own when it is being sharded across ranks,
    which is what makes the node worth bucketing apart from the rest; a gather
    that reads several parameters, or none, is something else.  When the
    ancestor sets are already built the answer is a lookup, and otherwise the
    inputs are walked here.
    """
    if not is_all_gather_into_tensor(node):
        return False
    if all_node_ancestors is not None:
        phs = (
            a for a in all_node_ancestors.iter_ancestors(node) if a.op == "placeholder"
        )
        return next(phs, None) is not None and next(phs, None) is None

    seen: set[Node] = set()
    placeholders: set[Node] = set()
    stack = list(node.all_input_nodes)
    while stack:
        cur = stack.pop()
        if cur in seen:
            continue
        seen.add(cur)
        if cur.op == "placeholder":
            placeholders.add(cur)
            continue
        stack.extend(cur.all_input_nodes)
    return len(placeholders) == 1


def is_fsdp_reduce_scatter(node: Node) -> bool:
    """
    Check if a reduce_scatter node is FSDP-related by verifying its output flows
    directly to graph outputs through only unary ops (e.g., to_copy, wait).
    """
    if not is_reduce_scatter_tensor(node):
        return False

    visited: OrderedSet[Node] = OrderedSet()
    stack = [node]

    while stack:
        curr = stack.pop()
        if curr in visited:
            continue
        visited.add(curr)

        for user in curr.users:
            if user.op == "output":
                continue
            # Non-unary op means computation with external data
            if len(user.all_input_nodes) != 1:
                return False
            stack.append(user)

    return True


def collect_node_descendants(
    graph: Graph,
) -> dict[Node, OrderedSet[Node]]:
    """
    Collects the descendants of each node in the graph.
    Args:
        graph (Graph): The graph to collect descendants from.
    Returns:
        dict[Node, OrderedSet[Node]]: A dictionary mapping each node to its descendants.
    """
    node_descendants: dict[Node, OrderedSet[Node]] = (
        collections.defaultdict(OrderedSet)
    )
    outdegree = collections.defaultdict(int)
    queue = []

    for node in graph.nodes:
        n_outdegree = len(node.users)
        if n_outdegree == 0:
            queue.append(node)
        else:
            outdegree[node] = len(node.users)

    while queue:
        node = queue.pop()
        for input_node in node.all_input_nodes:
            node_descendants[input_node] |= node_descendants[node]
            node_descendants[input_node].add(node)
            outdegree[input_node] -= 1

            if outdegree[input_node] == 0:
                queue.append(input_node)

    return node_descendants


def greedy_bucket_collective_by_mb(
    gm: GraphModule,
    bucket_cap_mb_by_bucket_idx: Callable[[int], float],
    filter_node: Callable[[Node], bool],
    node_group_key: Callable[[Node], Any],
    filter_wait_node: Callable[[Node], bool] | None = None,
) -> list[list[Node]]:
    """
    Bucketing adjacent collectives with equal node_group_key.
    We can not bucket non adjacent collectives,
    as this will effectively change the order of collectives.
    Reordering can lead to different order on different ranks.
    """
    g = gm.graph
    found_candidates = False
    for node in g.nodes:
        if filter_node(node):
            found_candidates = True
            break
    if not found_candidates:
        return []

    # Build forward adjacency list for incremental descendant tracking
    children: dict[Node, list[Node]] = collections.defaultdict(list)
    for node in g.nodes:
        for inp in node._input_nodes:
            children[inp].append(node)

    nodes_groups: list[list[Node]] = []
    cur_group: list[Node] = []
    cur_group_key = None

    for node in g.nodes:
        if is_wait_tensor(node) and filter_node(node.args[0]):
            if (filter_wait_node is None) or filter_wait_node(node):
                coll_node = node.args[0]
                group_key = node_group_key(coll_node)
                if group_key == cur_group_key:
                    cur_group.append(coll_node)
                else:
                    if len(cur_group) > 1:
                        nodes_groups.append(cur_group)
                    cur_group = [coll_node]
                    cur_group_key = group_key

    if len(cur_group) > 1:
        nodes_groups.append(cur_group)

    def _add_descendants(node: Node, desc: OrderedSet[Node]) -> None:
        """Forward BFS from node, adding all reachable nodes to desc."""
        stack = [node]
        while stack:
            n = stack.pop()
            for child in children[n]:
                if child not in desc:
                    desc.add(child)
                    stack.append(child)

    buckets: list[list[Node]] = []
    for nodes in nodes_groups:
        cur_bucket: list[Node] = []
        cur_bucket_descendents: OrderedSet[Node] = OrderedSet()
        cur_bucket_size_bytes: int = 0
        cur_bucket_id: int = 0
        bucket_size_bytes = int(
            bucket_cap_mb_by_bucket_idx(cur_bucket_id) * 1024 * 1024
        )
        for node in nodes:
            if node in cur_bucket_descendents:
                # if there is a path from node to the current bucket, we cannot horizontally fuse (bucket)
                continue
            if "val" not in node.meta:
                raise AssertionError(f"expected 'val' in node.meta for {node}")
            n_val = node.meta["val"]
            out_size_bytes = _size_bytes_hint_or_raise(
                n_val, context="collective bucket output size"
            )
            n_input_val = node.all_input_nodes[0].meta["val"]
            in_size_bytes = _size_bytes_hint_or_raise(
                n_input_val, context="collective bucket input size"
            )
            size_bytes = max(out_size_bytes, in_size_bytes)
            if cur_bucket_size_bytes + size_bytes > bucket_size_bytes and cur_bucket:
                # Current bucket is full, create new bucket
                if len(cur_bucket) > 1:
                    buckets.append(cur_bucket)
                cur_bucket = []
                cur_bucket_size_bytes = 0
                cur_bucket_id += 1
                cur_bucket_descendents = OrderedSet()
            cur_bucket_size_bytes += size_bytes
            cur_bucket.append(node)
            _add_descendants(node, cur_bucket_descendents)
        if len(cur_bucket) > 1:
            buckets.append(cur_bucket)
    return buckets


def bucket_all_gather_by_mb(
    gm: GraphModule,
    bucket_cap_mb_by_bucket_idx: Callable[[int], float],
    filter_wait_node: Callable[[Node], bool] | None = None,
    mode: BucketMode | None = None,
) -> list[list[Node]]:
    """
    Identifies all all_gather nodes and groups them into buckets,
    based on size limit `bucket_cap_mb_by_bucket_idx`.

    Args:
        gm (GraphModule): GraphModule where to bucket all_gathers.
        bucket_cap_mb_by_bucket_idx (Callable[[int], float]): Callable to specify cap of the bucket
            in megabytes by bucket idx.  The idea of `bucket_cap_mb_by_bucket_idx` is to allow
            to specify different sizes of the buckets at the start,
            as first all_gather is usually exposed.  Interface of bucket_cap_mb_by_bucket_idx
            is `bucket_cap_mb_by_bucket_idx_default` function that is default value for `bucket_cap_mb_by_bucket_idx`.
        filter_wait_node (Callable[[Node], bool] | None): If specified,
            only all_gather nodes with wait_node that satisfy `filter_wait_node` will be bucketed.

    Returns:
        list[list[Node]]: List of buckets, where each bucket is a list of all_gather nodes.
    """
    mode = mode or _default_bucket_mode()

    group_key_fn = (
        _ag_group_key_multidtype if mode and "multidtype" in mode else _ag_group_key
    )

    return greedy_bucket_collective_by_mb(
        gm,
        bucket_cap_mb_by_bucket_idx,
        is_all_gather_into_tensor,
        group_key_fn,
        filter_wait_node,
    )


def bucket_reduce_scatter_by_mb(
    gm: GraphModule,
    bucket_cap_mb_by_bucket_idx: Callable[[int], float],
    filter_wait_node: Callable[[Node], bool] | None = None,
    mode: BucketMode | None = None,
) -> list[list[Node]]:
    """
    Identifies all reduce_scatter nodes and groups them into buckets,
        based on size limit `bucket_cap_mb_by_bucket_idx`.

    Args:
        gm (GraphModule): GraphModule where to bucket reduce_scatters.
        bucket_cap_mb_by_bucket_idx (Callable[[int], float]): Callable to specify cap of the bucket
            in megabytes by bucket idx.  The idea of `bucket_cap_mb_by_bucket_idx` is to allow
            to specify different sizes of the buckets.
        filter_wait_node (Callable[[Node], bool] | None): If specified,
            only reduce_scatter nodes with wait_node that satisfy `filter_wait_node` will be bucketed.

    Returns:
        list[list[Node]]: List of buckets, where each bucket is a list of reduce_scatter nodes.
    """
    mode = mode or _default_bucket_mode()

    if mode is not None and "multidtype" in mode:
        raise AssertionError("reduce scatter bucketing does not support multidtype")

    return greedy_bucket_collective_by_mb(
        gm,
        bucket_cap_mb_by_bucket_idx,
        is_reduce_scatter_tensor,
        _rs_group_key,
        filter_wait_node,
    )


def bucket_all_reduce_by_mb(
    gm: GraphModule,
    bucket_cap_mb_by_bucket_idx: Callable[[int], float],
    filter_wait_node: Callable[[Node], bool] | None = None,
) -> list[list[Node]]:
    return greedy_bucket_collective_by_mb(
        gm,
        bucket_cap_mb_by_bucket_idx,
        is_all_reduce_tensor,
        _ar_group_key,
        filter_wait_node,
    )


def bucket_all_reduce(
    gm: GraphModule,
    bucket_cap_mb_by_bucket_idx: Callable[[int], float] | None = None,
    mode: str | None = None,
) -> None:
    if bucket_cap_mb_by_bucket_idx is None:
        from .bucketing import (
            bucket_cap_mb_by_bucket_idx_default,  # pyrefly: ignore [missing-module-attribute]
        )

        bucket_cap_mb_by_bucket_idx = bucket_cap_mb_by_bucket_idx_default
    ar_buckets = bucket_all_reduce_by_mb(gm, bucket_cap_mb_by_bucket_idx)
    if len(ar_buckets) == 0:
        return
    for bucket in ar_buckets:
        merge_all_reduce_bucket(gm.graph, bucket, mode)
    gm.recompile()


@tp.library.custom_op("bucketing::_pre_bucket_reduce_scatter", mutates_args={})
def _pre_bucket_reduce_scatter(
    rs_ins: list[tp.Tensor],
    group_size: int,
) -> tp.Tensor:
    rs_ins_flattened = [x.reshape(group_size, -1) for x in rs_ins]
    new_rs_in = tp.cat(rs_ins_flattened, dim=1).flatten()
    return new_rs_in


def _pre_bucket_reduce_scatter_fake(
    rs_ins: list[tp.Tensor],
    group_size: int,
) -> tp.Tensor:
    out_numel = sum(rs_in.numel() for rs_in in rs_ins)
    return tp.empty((out_numel,), device=rs_ins[0].device, dtype=rs_ins[0].dtype)


_pre_bucket_reduce_scatter.register_fake(_pre_bucket_reduce_scatter_fake)


def reduce_scatter_merge_fn_to_trace_custom_ops(
    rs_ins: list[tp.Tensor],
    group_name: Any,
    group_size: int,
    reduce_op: str,
    reduce_dtype: tp.dtype,  # type: ignore[name-defined]
    device: tp.device,  # type: ignore[name-defined]
) -> list[tp.Tensor]:  # type: ignore[no-untyped-def]
    new_out_sizes = [(x.shape[0] // group_size,) + x.shape[1:] for x in rs_ins]
    new_out_numels = [x.numel() // group_size for x in rs_ins]

    new_rs_in = tp.ops.tp._pre_bucket_reduce_scatter(rs_ins, group_size)

    # TODO - either use tp.cat or make sure tp foreach codegen
    # fires more reliably
    new_rs_out = tp.ops.tp.wait_tensor(
        tp.ops.tp.reduce_scatter_tensor.default(
            new_rs_in, reduce_op, group_size, group_name
        )
    )
    new_out_flat = new_rs_out.split(new_out_numels, 0)
    new_outs = [x.reshape(s) for x, s in zip(new_out_flat, new_out_sizes)]
    return new_outs


def reduce_scatter_merge_fn_to_trace(
    rs_ins: list[tp.Tensor],
    group_name: Any,
    group_size: int,
    reduce_op: str,
    reduce_dtype: tp.dtype,  # type: ignore[name-defined]
    device: tp.device,  # type: ignore[name-defined]
) -> list[tp.Tensor]:  # type: ignore[no-untyped-def]
    rs_ins_flattened = [x.reshape(group_size, -1) for x in rs_ins]

    new_out_sizes = [(x.shape[0] // group_size,) + x.shape[1:] for x in rs_ins]
    new_out_numels = [x.numel() // group_size for x in rs_ins]

    new_rs_in = tp.cat(rs_ins_flattened, dim=1).flatten()

    new_rs_out = tp.ops.tp.wait_tensor(
        tp.ops.tp.reduce_scatter_tensor.default(
            new_rs_in, reduce_op, group_size, group_name
        )
    )
    new_out_flat = new_rs_out.split(new_out_numels, 0)
    new_outs = [x.reshape(s) for x, s in zip(new_out_flat, new_out_sizes)]
    return new_outs


def reduce_scatter_merge_fn_coalesced(
    rs_ins: list[tp.Tensor],
    group_name: Any,
    group_size: int,
    reduce_op: str,
    reduce_dtype: tp.dtype,
    device: tp.device,
) -> list[tp.Tensor]:
    """Bucketed RS via NCCL's coalesced API (ncclGroupStart/End).

    Avoids cat-ing inputs into one buffer; instead passes the tensor list
    directly to reduce_scatter_tensor_coalesced for zero-copy batching.
    """
    rs_ins_flat = [x.reshape(-1) for x in rs_ins]
    new_out_sizes = [(x.shape[0] // group_size,) + x.shape[1:] for x in rs_ins]

    rs_outs = tp.ops.tp.reduce_scatter_tensor_coalesced(
        rs_ins_flat, reduce_op, group_size, group_name
    )
    rs_outs = [tp.ops.tp.wait_tensor(o) for o in rs_outs]
    return [o.reshape(s) for o, s in zip(rs_outs, new_out_sizes)]


def all_reduce_merge_fn_to_trace(
    ar_ins: list[tp.Tensor],
    group_name: Any,
    reduce_op: str,
    reduce_dtype: tp.dtype,  # type: ignore[name-defined]
    device: tp.device,  # type: ignore[name-defined]
) -> list[tp.Tensor]:  # type: ignore[no-untyped-def]
    ar_ins_flattened = [x.reshape(-1) for x in ar_ins]
    new_ar_in = tp.cat(ar_ins_flattened)
    new_ar_out = tp.ops.tp.wait_tensor(
        tp.ops.tp.all_reduce.default(new_ar_in, reduce_op, group_name)
    )
    split_sizes = [x.numel() for x in ar_ins]
    new_outs_flat = new_ar_out.split(split_sizes)
    new_outs = [x.reshape(ar_in.shape) for x, ar_in in zip(new_outs_flat, ar_ins)]
    return new_outs


# Every dtype, for serialising one through a custom opm ops
# TODO: custom ops support list[dtype] input
_ALL_DTYPES = tuple(
    [
        getattr(tp, attr)
        for attr in dir(tp)
        if isinstance(getattr(tp, attr), tp.dtype)
    ]
)


@tp.library.custom_op("bucketing::_pre_bucket_all_gather", mutates_args={})
def _pre_bucket_all_gather(
    ag_ins: list[tp.Tensor],
    group_size: int,
    dtype: tp.dtype,  # type: ignore[name-defined]
    out_dtype_ints: list[
        int
    ],  # dtype enum values, that inputs are converted to before all_gather
    rank: int,
    foreach_group_indices: list[int] | None = None,
) -> tp.Tensor:
    """
    Pre-bucket all gather operation.

    Args:
        ag_ins: Input tensors to gather
        group_size: Size of the process group
        dtype: Target dtype for the bucket
        out_dtype_ints: Dtype enum values for each input
        rank: Current rank
        foreach_group_indices: Optional flat list of grouped indices with -1 as delimiter.
            E.g., [0, 2, -1, 1] means groups [[0, 2], [1]].
    """
    # Convert int indices back to tp.dtype
    out_dtypes = [_ALL_DTYPES[d] for d in out_dtype_ints]
    ins_split_sizes_bytes = [
        ag_in.numel() * out_dtype.itemsize
        for ag_in, out_dtype in zip(ag_ins, out_dtypes, strict=True)
    ]
    bucket_dtype_size_bytes = dtype.itemsize
    ins_split_sizes = [
        _bytes // bucket_dtype_size_bytes for _bytes in ins_split_sizes_bytes
    ]
    ag_input_numel = sum(ins_split_sizes)
    device = ag_ins[0].device
    new_ag_out = tp.empty(ag_input_numel * group_size, dtype=dtype, device=device)
    new_ag_in = new_ag_out.narrow(0, ag_input_numel * rank, ag_input_numel)
    foreach_copy_dsts = tp.split(new_ag_in, ins_split_sizes)
    # View each destination slice as its output dtype, then copy
    # The copy operation handles dtype conversion from input dtype to output dtype
    foreach_copy_dsts_typed = [
        dst.view(out_dtype)
        for dst, out_dtype in zip(foreach_copy_dsts, out_dtypes, strict=True)
    ]
    ag_ins_flattened = [ag_in.reshape(-1) for ag_in in ag_ins]

    # Parse pre-computed groups from flat list with -1 delimiters
    if foreach_group_indices is not None:
        groups_list: list[list[int]] = []
        current_group: list[int] = []
        for idx in foreach_group_indices:
            if idx == -1:
                if current_group:
                    groups_list.append(current_group)
                    current_group = []
            else:
                current_group.append(idx)
        # Add last group if not empty
        if current_group:
            groups_list.append(current_group)

        # Call foreach_copy_ per group
        for group_indices in groups_list:
            group_dsts = [foreach_copy_dsts_typed[idx] for idx in group_indices]
            group_srcs = [ag_ins_flattened[idx] for idx in group_indices]
            tp._foreach_copy_(group_dsts, group_srcs)
    else:
        # No grouping provided - single foreach_copy_ call
        tp._foreach_copy_(foreach_copy_dsts_typed, ag_ins_flattened)
    return new_ag_out


def _pre_bucket_all_gather_fake(
    ag_ins: list[tp.Tensor],
    group_size: int,
    dtype: tp.dtype,  # type: ignore[name-defined]
    out_dtype_ints: list[int],
    rank: int,
    foreach_group_indices: list[int] | None = None,
) -> tp.Tensor:
    out_dtypes = [_ALL_DTYPES[d] for d in out_dtype_ints]
    ins_split_sizes_bytes = [
        ag_in.numel() * out_dtype.itemsize
        for ag_in, out_dtype in zip(ag_ins, out_dtypes, strict=True)
    ]
    bucket_dtype_size_bytes = dtype.itemsize
    ins_split_sizes = [
        _bytes // bucket_dtype_size_bytes for _bytes in ins_split_sizes_bytes
    ]
    ag_input_numel = sum(ins_split_sizes)
    device = ag_ins[0].device
    new_ag_out = tp.empty(ag_input_numel * group_size, dtype=dtype, device=device)
    return new_ag_out


_pre_bucket_all_gather.register_fake(_pre_bucket_all_gather_fake)


def all_gather_merge_fn_to_trace_custom_ops(
    _ag_ins: list[tp.Tensor],
    group_name: Any,
    group_size: int,
    dtype: tp.dtype,  # type: ignore[name-defined]
    out_dtypes: list[tp.dtype],  # type: ignore[name-defined]
    rank: int,
) -> list[tp.Tensor]:
    # Don't create convert_element_type ops - _pre_bucket_all_gather handles conversion
    # by viewing destination slices as output dtypes and letting copy do the conversion
    ag_ins = _ag_ins
    ins_sizes = [ag_in.shape for ag_in in ag_ins]
    ins_split_sizes_bytes = [
        ag_in.numel() * out_dtype.itemsize
        for ag_in, out_dtype in zip(ag_ins, out_dtypes)
    ]
    bucket_dtype_size_bytes = dtype.itemsize
    ins_split_sizes = [
        _bytes // bucket_dtype_size_bytes for _bytes in ins_split_sizes_bytes
    ]
    ag_input_numel = sum(ins_split_sizes)

    # Convert out_dtypes to indices for custom_op
    # TODO: custom ops support list[dtype] input
    out_dtype_ints = [_ALL_DTYPES.index(dt) for dt in out_dtypes]

    # Pre-compute foreach groups for better foreach_copy_ performance
    foreach_group_indices = _compute_foreach_groups(ag_ins, out_dtypes)

    new_ag_out = tp.ops.tp._pre_bucket_all_gather(
        ag_ins,
        group_size,
        dtype,
        out_dtype_ints,
        rank,
        foreach_group_indices,
    )
    new_ag_in = new_ag_out.narrow(0, ag_input_numel * rank, ag_input_numel)
    wait_tensor = tp.ops.tp.wait_tensor(
        tp.ops.tp.all_gather_into_tensor_out.default(
            new_ag_in, group_size, group_name, out=new_ag_out
        )
    )
    new_ag_out_reshaped = wait_tensor.reshape(group_size, -1)
    outs_bucket_dtype = tp.split_with_sizes(
        new_ag_out_reshaped,
        ins_split_sizes,
        dim=1,
    )
    outs_reshaped = [
        o.view(out_dtype).reshape((shape[0] * group_size,) + shape[1:])
        for o, shape, out_dtype in zip(outs_bucket_dtype, ins_sizes, out_dtypes)
    ]
    return outs_reshaped


def all_gather_merge_fn_to_trace(
    ag_ins: list[tp.Tensor],
    group_name: Any,
    group_size: int,
    dtype: tp.dtype,  # type: ignore[name-defined]
    out_dtypes: list[tp.dtype],  # type: ignore[name-defined]
    rank: int,
) -> list[tp.Tensor]:
    ins_sizes = [ag_in.shape for ag_in in ag_ins]
    ins_split_sizes = [ag_in.numel() for ag_in in ag_ins]
    ag_input_numel = sum(ins_split_sizes)
    device = ag_ins[0].device
    new_ag_out = tp.empty(ag_input_numel * group_size, dtype=dtype, device=device)
    new_ag_in = new_ag_out.narrow(0, ag_input_numel * rank, ag_input_numel)
    ag_ins_flattened = [ag_in.reshape(-1) for ag_in in ag_ins]
    # The compiler fuses copy_(cat(...)) into 1 Triton kernel with no allocation for cat.
    # _foreach_copy_(..., ag_ins_flattened) emits separate kernel per item,
    # resulting in large number of small triton kernels to launch.
    new_ag_in.copy_(tp.cat(ag_ins_flattened))
    wait_tensor = tp.ops.tp.wait_tensor(
        tp.ops.tp.all_gather_into_tensor_out.default(
            new_ag_in, group_size, group_name, out=new_ag_out
        )
    )
    new_ag_out_reshaped = wait_tensor.reshape(group_size, -1)
    outs = tp.split_with_sizes(
        new_ag_out_reshaped,
        ins_split_sizes,
        dim=1,
    )
    outs_reshaped = [
        o.reshape((shape[0] * group_size,) + shape[1:])
        for o, shape in zip(outs, ins_sizes)
    ]
    return outs_reshaped


def all_gather_merge_fn_to_trace_functional(
    ag_ins: list[tp.Tensor],
    group_name: Any,
    group_size: int,
    dtype: tp.dtype,  # type: ignore[name-defined]
    out_dtypes: list[tp.dtype],  # type: ignore[name-defined]
    rank: int,
    use_fsdp_ag_copy_in: bool = False,
) -> list[tp.Tensor]:
    # Implementation that is functional in graph,
    # but uses custom op tp.ops.tp.all_gather_copy_in.
    ins_sizes = [ag_in.shape for ag_in in ag_ins]
    ins_split_sizes = [ag_in.numel() for ag_in in ag_ins]
    ag_input_numel = sum(ins_split_sizes)
    device = ag_ins[0].device
    new_ag_out = tp.empty(ag_input_numel * group_size, dtype=dtype, device=device)
    ag_ins_flattened = [ag_in.reshape(-1) for ag_in in ag_ins]
    if use_fsdp_ag_copy_in:
        new_ag_in, new_ag_out = tp.ops.tp.all_gather_copy_in(
            ag_ins_flattened, new_ag_out, ins_split_sizes, ag_input_numel, rank
        )
    else:
        new_ag_in = tp.cat(ag_ins_flattened, dim=0)
    wait_tensor = tp.ops.tp.wait_tensor(
        tp.ops.tp.all_gather_into_tensor_out.default(
            new_ag_in, group_size, group_name, out=new_ag_out
        )
    )
    new_ag_out_reshaped = wait_tensor.reshape(group_size, -1)
    outs = tp.split_with_sizes(
        new_ag_out_reshaped,
        ins_split_sizes,
        dim=1,
    )
    outs_reshaped = [
        o.reshape((shape[0] * group_size,) + shape[1:])
        for o, shape in zip(outs, ins_sizes)
    ]
    return outs_reshaped


def _trace(fn, inps) -> GraphModule:  # type: ignore[no-untyped-def]
    with timed_block("graph.bucketing._trace"):
        fake_mode = detect_fake_mode(inps)
        if fake_mode is None:
            raise AssertionError("expected a fake mode to be detected, got None")
        shape_env = fake_mode.shape_env
        pending_unbacked = None
        ignorable_unbacked = None
        if shape_env is not None:
            pending_unbacked = list(shape_env.pending_fresh_unbacked_symbols)
            ignorable_unbacked = list(shape_env.ignorable_fresh_unbacked_symbols)
            shape_env.pending_fresh_unbacked_symbols.clear()
            shape_env.ignorable_fresh_unbacked_symbols.clear()
        try:
            with fake_mode, disable_proxy_modes_tracing():
                out = make_graph(fn)(*inps)
        finally:
            if shape_env is not None:
                if pending_unbacked is None:
                    raise AssertionError("expected pending_unbacked to be set")
                if ignorable_unbacked is None:
                    raise AssertionError("expected ignorable_unbacked to be set")
                shape_env.pending_fresh_unbacked_symbols[:] = pending_unbacked
                shape_env.ignorable_fresh_unbacked_symbols[:] = ignorable_unbacked
        for node in out.graph.find_nodes(
            op="call_function", target=tp.ops.tp.detach.default
        ):
            node.replace_all_uses_with(node.args[0])
            out.graph.erase_node(node)
        return out


def _insert_fn_trace_before_node(  # type: ignore[no-untyped-def]
    g: Graph,
    fn_to_trace,
    inps,
    insert_before_node: Node,
    g_fn_inps: list[Node],
    g_fn_outs: list[Node],
) -> tuple[dict[Node, Node], list[Node]]:  # type: ignore[no-untyped-def]
    """
    Helper function that traces :attr:`fn_to_trace` with inputs
    :attr:`inps`.
    The result function graph will be inserted before :attr:`insert_before_node`,
    using :attr:`g_fn_inps` nodes of original graph as inputs of function graph,
    function graph outputs will replace :attr:`g_fn_outs` in original graph.

    Returns:
        (replacements, new_nodes): Dictionary mapping old to new nodes, and list of all newly inserted nodes
    """
    with timed_block(
        "graph.bucketing._insert_fn_trace_before_node"):
        fn_gm = _trace(
            fn_to_trace,
            inps,
        )
        fn_g = fn_gm.graph
        fn_g_ins = fn_g.find_nodes(op="placeholder")
        env = {fn_g_ins[idx]: g_fn_inps[idx] for idx in range(len(g_fn_inps))}
        g_fn_new_outs: list[Node] = []
        new_nodes: list[Node] = []  # Track all newly inserted nodes

        with g.inserting_before(insert_before_node):
            for _n in fn_g.nodes:
                if _n.op == "placeholder":
                    continue
                _new_n = g.node_copy(_n, lambda x: env[x])
                env[_n] = _new_n
                if _n.op == "output":
                    g_fn_new_outs = _new_n.args[0]  # type: ignore[assignment]
                    g.erase_node(_new_n)
                else:
                    new_nodes.append(_new_n)  # Track non-output nodes

        replacements = {  # noqa: C416
            orig_out: new_out for orig_out, new_out in zip(g_fn_outs, g_fn_new_outs)
        }
        replaced_users = []
        for orig_out, new_out in zip(g_fn_outs, g_fn_new_outs):
            replaced_users.extend(orig_out.users)
            orig_out.replace_all_uses_with(new_out)
        _recompute_changed_user_metadata(replaced_users)

        return replacements, new_nodes


def has_mergeable_all_gather_convert_dtype(n: Node) -> bool:
    node_in = n.args[0]
    if not (
        is_all_gather_into_tensor(n)
        and isinstance(node_in, Node)
        and node_in.op == "call_function"
        and len(node_in.users) == 1
    ):
        return False
    to_pkt = getattr(tp.ops.tp, "to", None)
    to_dtype = getattr(to_pkt, "dtype", None) if to_pkt is not None else None
    return (
        _matches_tp_op(node_in.target, "convert_element_type")
        or _matches_tp_op(node_in.target, "_to_copy")
        or (to_dtype is not None and node_in.target == to_dtype)
    )


def _sort_bucket_region(
    g: Graph,
    new_nodes: list[Node],
    new_nodes_inputs: list[Node],
) -> None:
    """Topologically sort the smallest region spanning *new_nodes*, their inputs,
    and any external users that precede the end of *new_nodes*.

    After bucketing inserts *new_nodes*, some *new_nodes_inputs* may sit after
    the new collective, or some users of replaced waits may sit before it.
    Sorting the minimal covering interval restores valid topological order.
    """
    if not new_nodes:
        return

    new_set: OrderedSet[Node] = OrderedSet(new_nodes)
    external_inps: OrderedSet[Node] = OrderedSet(
        [inp for inp in new_nodes_inputs if inp not in new_set]
    )
    external_users: OrderedSet[Node] = OrderedSet(
        [
            user
            for node in new_nodes
            for user in node.users
            if user not in new_set and user.op != "output"
        ]
    )
    if not external_inps and not external_users:
        return

    first = new_nodes[0]
    last = new_nodes[-1]
    rem_back = OrderedSet(external_inps) | OrderedSet(external_users)
    rem_fwd = OrderedSet(external_inps)

    cursor: Node | None = first.prev
    while cursor is not None and cursor.op != "placeholder" and rem_back:
        if cursor in rem_back:
            first = cursor
            rem_back.discard(cursor)
            rem_fwd.discard(cursor)
        cursor = cursor.prev

    cursor = last.next
    while cursor is not None and cursor.op != "output" and rem_fwd:
        if cursor in rem_fwd:
            last = cursor
            rem_fwd.discard(cursor)
        cursor = cursor.next

    if first is last:
        return

    region: OrderedSet[Node] = OrderedSet()
    cursor = first
    while cursor is not None:
        region.add(cursor)
        if cursor is last:
            break
        cursor = cursor.next

    _stable_topological_sort_region(g, region)


def _meta_empty(shape: tuple[int, ...], dtype: tp.dtype, device: Any) -> tp.Tensor:
    return tp.empty(shape, dtype=dtype, device=device)


def _default_direct_insert_before(g: Graph, bucket_ins: list[Node]) -> Node:
    pos = {node: idx for idx, node in enumerate(g.nodes)}
    latest_inp = max(bucket_ins, key=lambda n: pos[n])
    return latest_inp.next


def _move_early_wait_descendants_after(
    g: Graph, bucket_waits: list[Node], anchor: Node
) -> None:
    pos = {node: idx for idx, node in enumerate(g.nodes)}
    anchor_pos = pos[anchor]
    wait_set = set(bucket_waits)
    early_descendants: set[Node] = set()
    stack = [
        user
        for wait_n in bucket_waits
        for user in wait_n.users
        if user.op != "output" and user not in wait_set
    ]
    while stack:
        curr = stack.pop()
        if curr in early_descendants or curr.op == "output":
            continue
        if pos[curr] < anchor_pos:
            early_descendants.add(curr)
            for user in curr.users:
                if user not in early_descendants and user.op != "output":
                    stack.append(user)
    if not early_descendants:
        return
    ordered = sorted(early_descendants, key=lambda n: pos[n])
    insert_before_node = anchor.next
    for node in ordered:
        insert_before_node.prepend(node)


def _finalize_direct_bucket(
    g: Graph,
    bucket_nodes: list[Node],
    bucket_ins: list[Node],
    bucket_waits: list[Node],
    new_nodes: list[Node],
    new_outs: list[Node],
    pre_nodes_map: dict[Node, list[Node]],
    wait_insertion_point: Node | None,
) -> tuple[list[Node], dict[Node, Node]]:
    if new_nodes:
        _move_early_wait_descendants_after(g, bucket_waits, new_nodes[-1])

    replacements = {
        orig_wait: new_out
        for orig_wait, new_out in zip(bucket_waits, new_outs)
    }
    replaced_users: list[Node] = []
    for orig_wait, new_out in zip(bucket_waits, new_outs):
        replaced_users.extend(orig_wait.users)
        orig_wait.replace_all_uses_with(new_out)
    _recompute_changed_user_metadata(replaced_users)

    if wait_insertion_point is not None:
        wait_start_idx = None
        for idx, node in enumerate(new_nodes):
            if is_wait_tensor(node):
                wait_start_idx = idx
                break
        if wait_start_idx is not None:
            for node in new_nodes[wait_start_idx:]:
                wait_insertion_point.prepend(node)

    if bucket_nodes:
        overlap_log.debug(
            "Bucketing nodes: %s, New nodes: %s",
            ",".join([n.name for n in bucket_nodes]),
            ",".join([n.name for n in new_nodes]),
        )
    _populate_node_meta(bucket_nodes, new_nodes)

    for node, wait_n in zip(bucket_nodes, bucket_waits):
        g.erase_node(wait_n)
        g.erase_node(node)
        for pre_node in reversed(pre_nodes_map[node]):
            g.erase_node(pre_node)

    _sort_bucket_region(g, new_nodes, bucket_ins)
    return new_nodes, replacements


def _merge_tp_collectives_all_gather(
    g: Graph,
    ag_nodes: list[Node],
    group_size: int,
    insert_before: Node | None = None,
    wait_insertion_point: Node | None = None,
) -> tuple[list[Node], dict[Node, Node]]:
    ag0 = ag_nodes[0]
    bucket_ins: list[Node] = []
    bucket_waits: list[Node] = []
    pre_nodes_map: dict[Node, list[Node]] = defaultdict(list)

    for n in ag_nodes:
        if len(n.users) != 1:
            raise AssertionError(f"Expected single user for {n}, got {n.users}")
        wait_n = next(iter(n.users))
        node_in = n.args[0]
        if not isinstance(node_in, Node):
            raise AssertionError(f"expected node_in to be a Node, got {type(node_in)}")
        bucket_ins.append(node_in)
        bucket_waits.append(wait_n)

    if insert_before is None:
        insert_before = _default_direct_insert_before(g, bucket_ins)

    ag_target = ag0.target
    wait_target = bucket_waits[0].target
    ag_dtypes = [n.meta["val"].dtype for n in ag_nodes]
    is_multidtype = len(set(ag_dtypes)) > 1
    bucket_dtype = tp.uint8 if is_multidtype else ag_dtypes[0]
    device = ag0.meta["val"].device
    in_numels = [
        _numel_hint_or_raise(inp.meta["val"], context="all-gather bucket split")
        for inp in bucket_ins
    ]
    split_sizes = (
        [
            numel * int(out_dtype.itemsize)
            for numel, out_dtype in zip(in_numels, ag_dtypes)
        ]
        if is_multidtype
        else list(in_numels)
    )
    out_shapes = [tuple(int(d) for d in n.meta["val"].shape) for n in ag_nodes]
    total_in_size = sum(split_sizes)

    new_nodes: list[Node] = []
    flat_nodes: list[Node] = []
    new_outs: list[Node] = []

    with g.inserting_before(insert_before):
        for inp, numel, split_size, out_dtype in zip(
            bucket_ins, in_numels, split_sizes, ag_dtypes
        ):
            src = inp
            if inp.meta["val"].dtype != out_dtype:
                src = g.call_function(
                    tp.ops.tp.to.dtype, (inp, out_dtype), {}
                )
                src.meta["val"] = _meta_empty(
                    tuple(int(d) for d in inp.meta["val"].shape),
                    out_dtype,
                    device,
                )
                new_nodes.append(src)
            flat = g.call_function(tp.ops.tp.reshape.default, (src, [-1]), {})
            flat.meta["val"] = _meta_empty((numel,), out_dtype, device)
            new_nodes.append(flat)
            if is_multidtype and out_dtype != tp.uint8:
                flat_contig = g.call_function(
                    tp.ops.tp.contiguous.default, (flat,), {}
                )
                flat_contig.meta["val"] = _meta_empty(
                    (numel,), out_dtype, device
                )
                new_nodes.append(flat_contig)
                flat = g.call_function(
                    tp.ops.tp.view.dtype, (flat_contig, tp.uint8), {}
                )
                flat.meta["val"] = _meta_empty(
                    (split_size,), tp.uint8, device
                )
                new_nodes.append(flat)
            flat_nodes.append(flat)

        cat_in = g.call_function(tp.ops.tp.cat.default, (flat_nodes, 0), {})
        cat_in.meta["val"] = _meta_empty((total_in_size,), bucket_dtype, device)
        new_nodes.append(cat_in)

        bucket_ag = g.call_function(ag_target, (cat_in, *ag0.args[1:]), dict(ag0.kwargs))
        bucket_ag.meta["val"] = _meta_empty(
            (group_size * total_in_size,), bucket_dtype, device
        )
        new_nodes.append(bucket_ag)

        bucket_wait = g.call_function(wait_target, (bucket_ag,), {})
        bucket_wait.meta["val"] = _meta_empty(
            (group_size * total_in_size,), bucket_dtype, device
        )
        new_nodes.append(bucket_wait)

        reshaped = g.call_function(
            tp.ops.tp.reshape.default,
            (bucket_wait, [group_size, total_in_size]),
            {},
        )
        reshaped.meta["val"] = _meta_empty(
            (group_size, total_in_size), bucket_dtype, device
        )
        new_nodes.append(reshaped)

        splits = g.call_function(
            tp.ops.tp.split_with_sizes.default,
            (reshaped, list(split_sizes), 1),
            {},
        )
        splits.meta["val"] = tuple(
            _meta_empty((group_size, sz), bucket_dtype, device)
            for sz in split_sizes
        )
        new_nodes.append(splits)

        for idx, (numel, split_size, out_dtype, out_shape) in enumerate(
            zip(in_numels, split_sizes, ag_dtypes, out_shapes)
        ):
            part = g.call_function(operator.getitem, (splits, idx), {})
            part.meta["val"] = _meta_empty(
                (group_size, split_size), bucket_dtype, device
            )
            new_nodes.append(part)

            if is_multidtype and out_dtype != tp.uint8:
                part_flat = g.call_function(
                    tp.ops.tp.reshape.default, (part, [-1]), {}
                )
                part_flat.meta["val"] = _meta_empty(
                    (group_size * split_size,), tp.uint8, device
                )
                new_nodes.append(part_flat)
                # Materialize a fresh aligned 1D byte buffer before reinterpreting
                # as out_dtype so preceding unaligned slices never fail view().
                part_aligned = g.call_function(
                    tp.ops.tp.clone.default, (part_flat,), {}
                )
                part_aligned.meta["val"] = _meta_empty(
                    (group_size * split_size,), tp.uint8, device
                )
                new_nodes.append(part_aligned)
                part = g.call_function(
                    tp.ops.tp.view.dtype, (part_aligned, out_dtype), {}
                )
                part.meta["val"] = _meta_empty(
                    (group_size * numel,), out_dtype, device
                )
                new_nodes.append(part)

            out_node = g.call_function(
                tp.ops.tp.reshape.default, (part, list(out_shape)), {}
            )
            out_node.meta["val"] = _meta_empty(out_shape, out_dtype, device)
            new_nodes.append(out_node)
            new_outs.append(out_node)

    return _finalize_direct_bucket(
        g,
        ag_nodes,
        bucket_ins,
        bucket_waits,
        new_nodes,
        new_outs,
        pre_nodes_map,
        wait_insertion_point,
    )


def _merge_tp_collectives_reduce_scatter(
    g: Graph,
    rs_nodes: list[Node],
    group_size: int,
    insert_before: Node | None = None,
    wait_insertion_point: Node | None = None,
) -> tuple[list[Node], dict[Node, Node]]:
    rs0 = rs_nodes[0]
    bucket_ins: list[Node] = []
    bucket_waits: list[Node] = []
    pre_nodes_map: dict[Node, list[Node]] = defaultdict(list)

    for n in rs_nodes:
        if len(n.users) != 1:
            raise AssertionError(f"Expected single user for {n}, got {n.users}")
        wait_n = next(iter(n.users))
        node_in = n.args[0]
        if not isinstance(node_in, Node):
            raise AssertionError(f"expected node_in to be a Node, got {type(node_in)}")
        bucket_ins.append(node_in)
        bucket_waits.append(wait_n)

    if insert_before is None:
        insert_before = _default_direct_insert_before(g, bucket_ins)

    rs_target = rs0.target
    wait_target = bucket_waits[0].target
    reduce_dtype = rs0.meta["val"].dtype
    device = rs0.meta["val"].device
    out_shapes = [tuple(int(d) for d in n.meta["val"].shape) for n in rs_nodes]
    shard_numels = [
        _numel_hint_or_raise(n.meta["val"], context="reduce-scatter bucket split")
        for n in rs_nodes
    ]
    total_shard_numel = sum(shard_numels)

    new_nodes: list[Node] = []
    rs_flat_nodes: list[Node] = []
    new_outs: list[Node] = []

    with g.inserting_before(insert_before):
        for inp, shard_numel in zip(bucket_ins, shard_numels):
            flat_2d = g.call_function(
                tp.ops.tp.reshape.default, (inp, [group_size, shard_numel]), {}
            )
            flat_2d.meta["val"] = _meta_empty(
                (group_size, shard_numel), reduce_dtype, device
            )
            new_nodes.append(flat_2d)
            rs_flat_nodes.append(flat_2d)

        cat_2d = g.call_function(tp.ops.tp.cat.default, (rs_flat_nodes, 1), {})
        cat_2d.meta["val"] = _meta_empty(
            (group_size, total_shard_numel), reduce_dtype, device
        )
        new_nodes.append(cat_2d)

        flat_in = g.call_function(tp.ops.tp.reshape.default, (cat_2d, [-1]), {})
        flat_in.meta["val"] = _meta_empty(
            (group_size * total_shard_numel,), reduce_dtype, device
        )
        new_nodes.append(flat_in)

        bucket_rs = g.call_function(rs_target, (flat_in, *rs0.args[1:]), dict(rs0.kwargs))
        bucket_rs.meta["val"] = _meta_empty(
            (total_shard_numel,), reduce_dtype, device
        )
        new_nodes.append(bucket_rs)

        bucket_wait = g.call_function(wait_target, (bucket_rs,), {})
        bucket_wait.meta["val"] = _meta_empty(
            (total_shard_numel,), reduce_dtype, device
        )
        new_nodes.append(bucket_wait)

        splits = g.call_function(
            tp.ops.tp.split_with_sizes.default,
            (bucket_wait, list(shard_numels), 0),
            {},
        )
        splits.meta["val"] = tuple(
            _meta_empty((numel,), reduce_dtype, device) for numel in shard_numels
        )
        new_nodes.append(splits)

        for idx, (numel, out_shape) in enumerate(zip(shard_numels, out_shapes)):
            part = g.call_function(operator.getitem, (splits, idx), {})
            part.meta["val"] = _meta_empty((numel,), reduce_dtype, device)
            new_nodes.append(part)

            out_node = g.call_function(
                tp.ops.tp.reshape.default, (part, list(out_shape)), {}
            )
            out_node.meta["val"] = _meta_empty(out_shape, reduce_dtype, device)
            new_nodes.append(out_node)
            new_outs.append(out_node)

    return _finalize_direct_bucket(
        g,
        rs_nodes,
        bucket_ins,
        bucket_waits,
        new_nodes,
        new_outs,
        pre_nodes_map,
        wait_insertion_point,
    )


def _merge_tp_collectives_all_reduce(
    g: Graph,
    ar_nodes: list[Node],
    insert_before: Node | None = None,
    wait_insertion_point: Node | None = None,
) -> tuple[list[Node], dict[Node, Node]]:
    ar0 = ar_nodes[0]
    bucket_ins: list[Node] = []
    bucket_waits: list[Node] = []
    pre_nodes_map: dict[Node, list[Node]] = defaultdict(list)

    for n in ar_nodes:
        if len(n.users) != 1:
            raise AssertionError(f"Expected single user for {n}, got {n.users}")
        wait_n = next(iter(n.users))
        node_in = n.args[0]
        if not isinstance(node_in, Node):
            raise AssertionError(f"expected node_in to be a Node, got {type(node_in)}")
        bucket_ins.append(node_in)
        bucket_waits.append(wait_n)

    if insert_before is None:
        insert_before = _default_direct_insert_before(g, bucket_ins)

    ar_target = ar0.target
    wait_target = bucket_waits[0].target
    reduce_dtype = ar0.meta["val"].dtype
    device = ar0.meta["val"].device
    out_shapes = [tuple(int(d) for d in n.meta["val"].shape) for n in ar_nodes]
    numels = [
        _numel_hint_or_raise(n.meta["val"], context="all-reduce bucket split")
        for n in ar_nodes
    ]
    total_numel = sum(numels)

    new_nodes: list[Node] = []
    ar_flat_nodes: list[Node] = []
    new_outs: list[Node] = []

    with g.inserting_before(insert_before):
        for inp, numel in zip(bucket_ins, numels):
            flat = g.call_function(tp.ops.tp.reshape.default, (inp, [-1]), {})
            flat.meta["val"] = _meta_empty((numel,), reduce_dtype, device)
            new_nodes.append(flat)
            ar_flat_nodes.append(flat)

        cat_in = g.call_function(tp.ops.tp.cat.default, (ar_flat_nodes, 0), {})
        cat_in.meta["val"] = _meta_empty((total_numel,), reduce_dtype, device)
        new_nodes.append(cat_in)

        bucket_ar = g.call_function(ar_target, (cat_in, *ar0.args[1:]), dict(ar0.kwargs))
        bucket_ar.meta["val"] = _meta_empty((total_numel,), reduce_dtype, device)
        new_nodes.append(bucket_ar)

        bucket_wait = g.call_function(wait_target, (bucket_ar,), {})
        bucket_wait.meta["val"] = _meta_empty((total_numel,), reduce_dtype, device)
        new_nodes.append(bucket_wait)

        splits = g.call_function(
            tp.ops.tp.split_with_sizes.default,
            (bucket_wait, list(numels), 0),
            {},
        )
        splits.meta["val"] = tuple(
            _meta_empty((numel,), reduce_dtype, device) for numel in numels
        )
        new_nodes.append(splits)

        for idx, (numel, out_shape) in enumerate(zip(numels, out_shapes)):
            part = g.call_function(operator.getitem, (splits, idx), {})
            part.meta["val"] = _meta_empty((numel,), reduce_dtype, device)
            new_nodes.append(part)

            out_node = g.call_function(
                tp.ops.tp.reshape.default, (part, list(out_shape)), {}
            )
            out_node.meta["val"] = _meta_empty(out_shape, reduce_dtype, device)
            new_nodes.append(out_node)
            new_outs.append(out_node)

    return _finalize_direct_bucket(
        g,
        ar_nodes,
        bucket_ins,
        bucket_waits,
        new_nodes,
        new_outs,
        pre_nodes_map,
        wait_insertion_point,
    )


def process_collective_bucket(
    g: Graph,
    bucket_nodes: list[Node],
    fn_to_trace: Callable[..., list[tp.Tensor]],
    trace_args_fn: Callable[[list[Node]], tuple[Any, ...]],
    insert_before: Node | None = None,
    wait_insertion_point: Node | None = None,
    extra_graph_inps: list[Node] | None = None,
) -> tuple[list[Node], dict[Node, Node]]:
    """
    Process a single bucket of collective operation nodes with flexible insertion control.

    Args:
        g: The graph to modify
        bucket_nodes: Nodes in the current bucket to process
        fn_to_trace: Function to trace and insert
        trace_args_fn: Function to create trace arguments from inputs
        insert_before: Where to insert the traced function (default: after last bucket node)
        wait_insertion_point: If provided, move all nodes from wait() onwards to before this node
        extra_graph_inps: Additional non-tensor graph nodes to wire as traced
            inputs (appended after tensor inputs). Used for compile-on-one-rank
            graphs where group_name is a Node reference that make_graph proxies
            as an opaque input.

    Returns:
        new_nodes: List of all newly inserted nodes
        replacements: Dictionary mapping old wait nodes to new output nodes
    """
    # Collect inputs and waits from current bucket
    bucket_ins: list[Node] = []
    bucket_waits: list[Node] = []
    ag_node_to_pre_nodes: dict[Node, list[Node]] = defaultdict(list)

    for n in bucket_nodes:
        if len(n.users) != 1:
            raise AssertionError(f"Expected single user for {n}, got {n.users}")
        wait_n = next(iter(n.users))

        # Handle convert_element_type operations (for all_gather)
        node_in = n.args[0]
        if has_mergeable_all_gather_convert_dtype(n):
            # pyrefly: ignore [bad-argument-type]
            ag_node_to_pre_nodes[n].append(node_in)
            # pyrefly: ignore [missing-attribute]
            node_in = node_in.args[0]

        if not isinstance(node_in, Node):  # Ensure node_in is a Node
            raise AssertionError(f"expected node_in to be a Node, got {type(node_in)}")
        bucket_ins.append(node_in)
        bucket_waits.append(wait_n)

    # Create trace arguments
    trace_args = trace_args_fn(bucket_ins)

    # Determine insertion point
    if insert_before is None:
        insert_before = bucket_nodes[-1].next

    g_fn_inps = bucket_ins + (extra_graph_inps or [])

    # Insert traced function and get replacements + new nodes
    replacements, new_nodes = _insert_fn_trace_before_node(
        g,
        fn_to_trace,
        trace_args,
        insert_before,
        g_fn_inps,
        bucket_waits,
    )

    # If requested, move wait nodes and everything after to specified location
    if wait_insertion_point is not None:
        # Find the first wait node in new_nodes
        wait_start_idx = None
        for i, node in enumerate(new_nodes):
            if is_wait_tensor(node):
                wait_start_idx = i
                break

        # Move all nodes from wait onwards (including the wait)
        if wait_start_idx is not None:
            nodes_to_move = new_nodes[wait_start_idx:]
            for node in nodes_to_move:
                wait_insertion_point.prepend(node)

    # Preserve metadata from original collective nodes to new bucketed nodes
    if bucket_nodes:
        overlap_log.debug(
            "Bucketing nodes: %s, New nodes: %s",
            ",".join([n.name for n in bucket_nodes]),
            ",".join([n.name for n in new_nodes]),
        )
    _populate_node_meta(bucket_nodes, new_nodes)

    # Erase old nodes
    for node, wait_n in zip(bucket_nodes, bucket_waits):
        g.erase_node(wait_n)
        g.erase_node(node)
        # Erase any convert_element_type nodes we tracked
        for pre_node in reversed(ag_node_to_pre_nodes[node]):
            g.erase_node(pre_node)

    _sort_bucket_region(g, new_nodes, g_fn_inps)

    return new_nodes, replacements


def merge_reduce_scatter_bucket(
    g: Graph,
    rs_nodes: list[Node],
    mode: BucketMode | None = None,
    insert_before: Node | None = None,
    wait_insertion_point: Node | None = None,
) -> tuple[list[Node], dict[Node, Node]]:
    mode = mode or _default_bucket_mode()
    # Validate bucket consistency
    rs0 = rs_nodes[0]
    rs0_val = rs0.meta["val"]
    reduce_op, group_size, group_name, is_tp_coll = _extract_rs_args(rs0)
    group_name_str = _resolve_group_name(group_name)
    reduce_dtype = rs0_val.dtype
    device = rs0_val.device

    for n in rs_nodes:
        rs_val = n.meta["val"]
        n_reduce_op, n_group_size, n_group_name, n_is_tp_coll = _extract_rs_args(n)
        if not (
            n_is_tp_coll == is_tp_coll
            and n_reduce_op == reduce_op
            and n_group_size == group_size
            and _resolve_group_name(n_group_name) == group_name_str
            and rs_val.device == device
            and rs_val.dtype == reduce_dtype
        ):
            raise AssertionError(
                f"reduce_scatter node {n} does not match bucket parameters"
            )

    if is_tp_coll:
        return _merge_tp_collectives_reduce_scatter(
            g,
            rs_nodes,
            group_size,
            insert_before=insert_before,
            wait_insertion_point=wait_insertion_point,
        )

    # Choose merge function based on mode
    rs_merge_fn = reduce_scatter_merge_fn_to_trace
    if mode == "coalesced":
        rs_merge_fn = reduce_scatter_merge_fn_coalesced
    elif mode and "custom_ops" in mode:
        rs_merge_fn = reduce_scatter_merge_fn_to_trace_custom_ops

    group_name_val = (
        group_name.meta["val"] if isinstance(group_name, Node) else group_name
    )

    def create_trace_args(bucket_ins: list[Node]) -> tuple[Any, ...]:
        return (
            pytree.tree_map(lambda node: node.meta["val"], bucket_ins),
            group_name_val,
            group_size,
            reduce_op,
            reduce_dtype,
            device,
        )

    return process_collective_bucket(
        g,
        rs_nodes,
        rs_merge_fn,
        create_trace_args,
        insert_before=insert_before,
        wait_insertion_point=wait_insertion_point,
        extra_graph_inps=(
            [group_name] if isinstance(group_name, Node) else None
        ),
    )


def merge_all_reduce_bucket(
    g: Graph,
    ar_nodes: list[Node],
    mode: str | None = None,
    insert_before: Node | None = None,
    wait_insertion_point: Node | None = None,
) -> tuple[list[Node], dict[Node, Node]]:
    ar0 = ar_nodes[0]
    ar0_val = ar0.meta["val"]
    reduce_op, group_name, is_tp_coll = _extract_ar_args(ar0)
    group_name_str = _resolve_group_name(group_name)
    reduce_dtype = ar0_val.dtype
    device = ar0_val.device

    for n in ar_nodes:
        ar_val = n.meta["val"]
        n_reduce_op, n_group_name, n_is_tp_coll = _extract_ar_args(n)
        if not (
            n_is_tp_coll == is_tp_coll
            and n_reduce_op == reduce_op
            and _resolve_group_name(n_group_name) == group_name_str
            and ar_val.device == device
            and ar_val.dtype == reduce_dtype
        ):
            raise AssertionError(
                f"all_reduce node {n} does not match bucket parameters"
            )

    if is_tp_coll:
        return _merge_tp_collectives_all_reduce(
            g,
            ar_nodes,
            insert_before=insert_before,
            wait_insertion_point=wait_insertion_point,
        )

    ar_merge_fn = all_reduce_merge_fn_to_trace

    group_name_val = (
        group_name.meta["val"] if isinstance(group_name, Node) else group_name
    )

    def create_trace_args(bucket_ins: list[Node]) -> tuple[Any, ...]:
        return (
            pytree.tree_map(lambda node: node.meta["val"], bucket_ins),
            group_name_val,
            reduce_op,
            reduce_dtype,
            device,
        )

    return process_collective_bucket(
        g,
        ar_nodes,
        ar_merge_fn,
        create_trace_args,
        insert_before=insert_before,
        wait_insertion_point=wait_insertion_point,
        extra_graph_inps=(
            [group_name] if isinstance(group_name, Node) else None
        ),
    )


def merge_all_gather_bucket(
    g: Graph,
    ag_nodes: list[Node],
    mode: BucketMode | None = None,
    insert_before: Node | None = None,
    wait_insertion_point: Node | None = None,
) -> tuple[list[Node], dict[Node, Node]]:
    mode = mode or _default_bucket_mode()
    from .....distributed.distributed_core import _resolve_group

    ag0 = ag_nodes[0]
    group_size, group_name, is_tp_coll, extra_args = _extract_ag_args(ag0)
    group_name_str = _resolve_group_name(group_name)
    _ag_dtypes: list[tp.dtype] = []  # type: ignore[name-defined]

    for n in ag_nodes:
        n_group_size, n_group_name, n_is_tp_coll, n_extra_args = _extract_ag_args(n)
        if not (
            n_is_tp_coll == is_tp_coll
            and n_group_size == group_size
            and _resolve_group_name(n_group_name) == group_name_str
            and n_extra_args == extra_args
        ):
            raise AssertionError(
                f"all_gather node {n} does not match bucket parameters"
            )
        _ag_dtypes.append(n.meta["val"].dtype)

    if is_tp_coll:
        return _merge_tp_collectives_all_gather(
            g,
            ag_nodes,
            group_size,
            insert_before=insert_before,
            wait_insertion_point=wait_insertion_point,
        )

    bucket_dtype = pick_bucket_dtype(_ag_dtypes)

    # Choose merge function based on mode
    ag_merge_fn = all_gather_merge_fn_to_trace
    if mode == "coalesced":
        logger.info("coalesced bucket_mode not supported for all_gather, using default")
    elif mode and "custom_ops" in mode:
        ag_merge_fn = all_gather_merge_fn_to_trace_custom_ops  # type: ignore[assignment]

    # pyrefly: ignore [bad-argument-type]
    rank: int = dist.get_rank(_resolve_group(group_name_str))

    group_name_val = (
        group_name.meta["val"] if isinstance(group_name, Node) else group_name
    )

    def create_trace_args(bucket_ins: list[Node]) -> tuple[Any, ...]:
        return (
            pytree.tree_map(lambda node: node.meta["val"], bucket_ins),
            group_name_val,
            group_size,
            bucket_dtype,
            _ag_dtypes,
            rank,
        )

    return process_collective_bucket(
        g,
        ag_nodes,
        ag_merge_fn,
        create_trace_args,
        insert_before=insert_before,
        wait_insertion_point=wait_insertion_point,
        extra_graph_inps=(
            [group_name] if isinstance(group_name, Node) else None
        ),
    )


def merge_reduce_scatter(
    gm: GraphModule,
    rs_buckets: list[list[Node]],
    mode: BucketMode | None = None,
) -> None:
    """
    Merges specified buckets of reduce_scatter to joint reduce_scatter.
    """
    mode = mode or _default_bucket_mode()
    with timed_block("graph.bucketing.merge_reduce_scatter"):
        trace_structured(
            "graph_bucketing_passes_reduce_scatter_buckets",
            {"buckets": str(rs_buckets)},
        )

        g = gm.graph

        for rs_nodes in rs_buckets:
            merge_reduce_scatter_bucket(g, rs_nodes, mode)


def merge_all_gather(
    gm: GraphModule,
    ag_buckets: list[list[Node]],
    mode: BucketMode | None = None,
) -> None:
    """
    Merges specified buckets of all_gather to joint all_gather.
    """
    mode = mode or _default_bucket_mode()
    with timed_block("graph.bucketing.merge_all_gather"):
        trace_structured(
            "graph_bucketing_passes_all_gather_buckets",
            {"buckets": str(ag_buckets)},
        )

        g = gm.graph

        for ag_nodes in ag_buckets:
            merge_all_gather_bucket(g, ag_nodes, mode)
