import operator
from typing import Any

import sympy
import tensorplay as tp
from tensorplay.graph import Graph, Node, map_arg
from tensorplay.graph.experimental.symbolic_shapes import statically_known_true, sym_eq
from tensorplay.graph.experimental.sympy_functions import OrderedSet
from tensorplay._decomp import register_decomposition
from tensorplay.primitives.common import (
    is_boolean_dtype,
    is_expandable_to,
    is_integer_dtype,
)

from .. import config
from ..graph_utils import get_fake_args_kwargs, get_node_storage
from ..utils import is_gpu, is_view
from ..pattern_matcher import (
    Arg,
    CallFunction,
    Ignored,
    KeywordArg,
    ListOf,
    Match,
    MULTIPLE,
    PatternMatcherPass,
    get_arg_value,
    get_mutation_region_id,
    register_graph_pattern,
    register_lowering_pattern as _register_lowering_pattern,
)


tp_ops = tp.ops.tp
prims = tp.ops.prims

#: The pattern tables the passes draw from, applied in order: a match found by
#: an earlier table is taken, so a table written later has the first say on
#: which of two ways of writing the same computation is used.
pass_patterns = [
    PatternMatcherPass(),
    PatternMatcherPass(),
    PatternMatcherPass(),
]


def register_lowering_pattern(
    pattern,
    extra_check=lambda match: True,
    pass_number=1,
    *,
    output_metadata_ignores_input_storage: bool = True,
    output_metadata_is_input: int | str | None = None,
    output_metadata_fn=None,
):
    """Register a replacement of one way of writing a computation by another."""

    return _register_lowering_pattern(
        pattern,
        extra_check,
        pass_dict=pass_patterns[pass_number],
        output_metadata_ignores_input_storage=output_metadata_ignores_input_storage,
        output_metadata_is_input=output_metadata_is_input,
        output_metadata_fn=output_metadata_fn,
    )


def same_meta(node1: Node, node2: Node):
    """True if two nodes have the same metadata"""
    val1 = node1.meta.get("val")
    val2 = node2.meta.get("val")
    return (
        val1 is not None
        and val2 is not None
        and isinstance(val1, tp.Tensor)
        and isinstance(val2, tp.Tensor)
        and statically_known_true(sym_eq(val1.size(), val2.size()))
        and val1.layout == val2.layout
        and val1.dtype == val2.dtype
        and val1.device == val2.device
        and (
            val1.layout != tp.strided
            or statically_known_true(sym_eq(val1.stride(), val2.stride()))
        )
        # Check conjugate and negative bits - a clone that resolves these is not a no-op
        and val1.is_conj() == val2.is_conj()
        and val1.is_neg() == val2.is_neg()
    )




noop_registry: dict[Any, Any] = {}


def register_noop_decomp(targets, nop_arg=0):
    def register_fun(cond):
        register_decomposition(targets, registry=noop_registry)(
            (cond, nop_arg)  # type: ignore[arg-type]
        )
        return cond

    return register_fun


def _needs_spmd_graph_preservation() -> bool:
    """Check if SPMD graph preservation is needed for distributed overlap."""
    return (
        config.tp_distributed_optimizations.enable_overlap_scheduling
        or config.reorder_for_compute_comm_overlap
    )


@register_noop_decomp(tp_ops.slice)
def slice_noop(self, dim=0, start=None, end=None, step=1):
    if _needs_spmd_graph_preservation():
        # Keep no-op slices so all ranks produce identical Graph IRs (SPMD)
        # with matching op counts and runtime estimations.
        return False
    if start is None or end is None:
        return False

    slice_dim_size = self.shape[dim]
    if (
        statically_known_true(sym_eq(start, 0))
        and (
            statically_known_true(end >= 2**63 - 1)
            or statically_known_true(end >= slice_dim_size)
        )
        and statically_known_true(sym_eq(step, 1))
    ):
        return True
    return False


@register_noop_decomp(tp_ops.slice_scatter, 1)
def slice_scatter_noop(self, src, dim=0, start=None, end=None, step=1):
    if start is None:
        start = 0
    if end is None:
        end = 2**63 - 1
    slice_scatter_dim_size = self.shape[dim]
    if (
        self.shape == src.shape
        and start == 0
        and (
            statically_known_true(end >= 2**63 - 1)
            or statically_known_true(end >= slice_scatter_dim_size)
        )
        and step == 1
    ):
        return True
    return False


@register_noop_decomp(tp_ops.repeat)
def repeat_noop(self, repeats):
    return all(r == 1 for r in repeats)


@register_noop_decomp(tp_ops.constant_pad_nd)
def constant_pad_nd(x, padding, fill_value=0):
    if _needs_spmd_graph_preservation():
        # Keep no-op pads so all ranks produce identical Graph IRs (SPMD)
        # with matching op counts and runtime estimations.
        return False
    return all(p == 0 for p in padding)


# A change of type and a change of device are not registered here.  Both are
# plain functions here rather than dispatched operations, so a node naming one
# is a call to that function and not a call that a decomposition stands in
# front of -- there is nothing wrapped around it to take off, and a
# registration would have nothing to attach to.


@register_noop_decomp([tp_ops.ceil, tp_ops.floor, tp_ops.round, tp_ops.trunc])
def int_noop(x):
    return is_integer_dtype(x.dtype)


@register_noop_decomp([tp_ops.pow])
def pow_noop(a, b):
    return isinstance(b, int) and b == 1


@register_noop_decomp([tp_ops.cat], lambda args: args[0][0])
def cat_noop(inputs, dim=0):
    return len(inputs) == 1


@register_noop_decomp(tp_ops.view.default)
def view_default_noop(arg, size):
    return statically_known_true(sym_eq(arg.shape, tuple(size)))


@register_noop_decomp(tp_ops.view.dtype)
def view_dtype_noop(arg, dtype):
    return arg.dtype == dtype


# Note, we also always have a check for identical metadata, which is why these
# are safe
@register_noop_decomp([tp_ops.copy], nop_arg=1)
@register_noop_decomp([tp_ops.alias, tp_ops.clone])
def true_noop(*args, **kwargs):
    return True


def remove_noop_ops(graph: Graph):
    """
    Removes both operations that are essentially tp_ops.clone and operations that are essentially tp_ops.alias from the graph.
    """
    inputs = OrderedSet[Node]()
    input_storages = OrderedSet[int | None]()
    output_storages = OrderedSet[int | None]()

    for node in graph.find_nodes(op="placeholder"):
        inputs.add(node)
        input_storages.add(get_node_storage(node))

    output_node = next(iter(reversed(graph.nodes)))
    if output_node.op != "output":
        raise AssertionError(f"expected output node, got {output_node.op}")
    outputs = output_node.args[0]
    if not isinstance(outputs, (list, tuple)):
        # nested subgraphs can have singleton outputs
        outputs = (outputs,)
    for out in outputs:
        if isinstance(out, Node):
            output_storages.add(get_node_storage(out))

    for node in graph.nodes:
        if node.target in noop_registry:
            cond, src_index = noop_registry[node.target]
            if isinstance(src_index, int):
                src = node.args[src_index]
            else:
                src = src_index(node.args)
            if not isinstance(src, Node):
                continue

            if node.target is tp_ops.copy.default:
                dst = node.args[0]
                if (
                    isinstance(dst, Node)
                    and dst.op == "call_function"
                    and dst.kwargs.get("pin_memory") is True
                ):
                    continue

            # Don't introduce new aliasing between inputs and outputs.
            # See graph_passes/README.md for a discussion of why this is
            # necessary.
            node_storage = get_node_storage(node)
            src_storage = get_node_storage(src)
            node_is_view = node_storage == src_storage
            if (
                not node_is_view
                and node_storage in output_storages
                and (src_storage in input_storages or src_storage in output_storages)
            ):
                continue

            # Even if input and outputs are expected to alias,
            # don't make "node is src" True
            if (
                node_is_view
                and node in output_node.args
                and (src in inputs or src in output_node.args)
            ):
                continue

            is_valid, args, kwargs = get_fake_args_kwargs(node)
            if not is_valid:
                continue
            if same_meta(node, src) and cond(*args, **kwargs):
                node.replace_all_uses_with(src)
                graph.erase_node(node)


@register_graph_pattern(
    CallFunction(
        tp_ops.reciprocal.default,
        CallFunction(tp_ops.sqrt.default, KeywordArg("value")),
    ),
    pass_dict=pass_patterns[1],
)
def reciprocal_sqrt_to_rsqrt(match: Match, value):
    """Write the reciprocal of a square root as the one operation it is.

    Dividing one by a square root is the reciprocal square root, which is one
    value per element rather than two.
    """

    def replacement(argument):
        return tp_ops.rsqrt.default(argument)

    match.replace_by_example(replacement, [value])


_cat_before_prefix = CallFunction(tp_ops.cat.default, Arg(), 1, _users=2)


def _prefix_fits_first_cat_input(match: Match) -> bool:
    size = match.kwargs["size"]
    first = match.args[0][0]
    value = first.meta.get("val")
    return (
        isinstance(size, int)
        and size >= 0
        and value is not None
        and statically_known_true(size <= value.size(1))
    )


@register_lowering_pattern(
    CallFunction(
        tp_ops.cat.default,
        [
            _cat_before_prefix,
            CallFunction(
                tp_ops.slice.Tensor,
                _cat_before_prefix,
                1,
                0,
                KeywordArg("size"),
                1,
            ),
        ],
        1,
    ),
    extra_check=_prefix_fits_first_cat_input,
)
def cat_slice_cat(match, cat_input, size):
    from ..op_lowerings import lower_cat, slice_
    from ..ir import ConcatKernel, TensorBox

    first, *rest = cat_input
    inputs = [first, *rest, slice_(first, 1, 0, size)]
    if (
        first.get_device().type == "cpu"
        and all(value.get_dtype() == first.get_dtype() for value in inputs)
        and all(sympy.sympify(value.get_size()[1]).is_positive is True for value in inputs)
    ):
        return TensorBox(ConcatKernel.create(inputs, 1))
    return lower_cat(inputs, 1)


cat_slice_cat._tp_cache_key = "cat_slice_cat_v2"


def _pointless_cumsum_non_scalar(match: Match) -> bool:
    # A cumsum over zero dimensions answers the filled value itself, which
    # the lowering already answers without a walk.
    return len(match.kwargs["shape"]) > 0


@register_graph_pattern(
    CallFunction(
        tp_ops.cumsum.default,
        CallFunction(
            tp_ops.full.default,
            KeywordArg("shape"),
            KeywordArg("fill_value"),
            dtype=Ignored(),
            device=KeywordArg("device"),
            pin_memory=Ignored(),
            _users=MULTIPLE,
        ),
        KeywordArg("dim"),
        # The dtype the scan records itself with rides along as a trailing
        # optional argument; the rewrite answers it through the output node.
        Ignored(),
        _users=MULTIPLE,
    ),
    extra_check=_pointless_cumsum_non_scalar,
    pass_dict=pass_patterns[1],
)
def pointless_cumsum(match: Match, shape, fill_value, device, dim):
    """A ramp of the fill value is what a filled run sums to.

    Reading the pattern from OPTForCausalLM: every row of the filled tensor
    holds one value repeated, so the running total along the summed axis is
    the value times 1..dim_size -- writable as a multiply on an arange, which
    is one kernel instead of a fill followed by a sequential scan.
    """

    filled = match.output_node().args[0]
    dtype = filled.kwargs.get("dtype")
    if dtype is None or not hasattr(dtype, "name"):
        dtype = fill_value.dtype if isinstance(fill_value, tp.Tensor) else tp.float32
    if is_integer_dtype(dtype) or is_boolean_dtype(dtype):
        fill_value = int(bool(fill_value) if is_boolean_dtype(dtype) else fill_value)
        # The running total promotes every integral input to int64.
        dtype = tp.int64

    out_dtype = match.output_node().kwargs.get("dtype") or dtype
    bool_out = out_dtype == tp.bool
    integral_out = bool_out or is_integer_dtype(out_dtype)
    if integral_out:
        fill_value = int(bool(fill_value) if bool_out else fill_value)
    acc_dtype = tp.int64 if integral_out else tp.float64

    # Every ingredient is a constant of the capture -- the shape, the fill,
    # the device -- but the ramp cannot be traced as a factory call (the
    # shape walks refuse symbolic sizes) nor handed over as a constant (the
    # replacement join wants nodes).  It is built as a chain of registered
    # operations inside the graph; the stand-in values the chain needs are
    # refreshed by the propagation at the end of the pass.
    node = match.output_node()
    graph = node.graph
    inter_shape = [1] * len(shape)
    inter_shape[dim] = shape[dim]
    ops = tp.ops.tp
    with graph.inserting_before(node):
        idx = graph.create_node(
            "call_function", ops.arange.start_step,
            (1, shape[dim] + 1),
            kwargs={"device": device, "dtype": acc_dtype},
        )
        mul = graph.create_node(
            "call_function", ops.mul.Tensor, (idx, fill_value)
        )
        view = graph.create_node(
            "call_function", ops.view.default, (mul, inter_shape)
        )
        expanded = graph.create_node(
            "call_function", ops.expand.default, (view, shape)
        )
        if bool_out or integral_out:
            replaced = graph.create_node(
                "call_function", ops.to.dtype, (expanded, out_dtype)
            )
        else:
            replaced = expanded
    node.replace_all_uses_with(replaced)
    graph.erase_node(node)


def view_to_reshape(graph: Graph) -> None:
    """Retarget ``view`` to ``reshape``.

    The lowering answers both spellings with the same kernel, but downstream
    readers -- the fusion decisions above, a serialized deployment form --
    would otherwise see two names for one operation.
    """

    for node in graph.find_nodes(op="call_function", target=tp_ops.view.default):
        node.target = tp_ops.reshape.default
    for node in graph.find_nodes(op="call_method", target="view"):
        # A method call carries the extents as separate arguments; the call
        # form of the same operation carries them as one size.
        extents = node.args[1:]
        if len(extents) != 1 or not isinstance(extents[0], (list, tuple)):
            extents = (tuple(extents),)
        node.args = (node.args[0], *extents)
        node.target = tp_ops.reshape.default
        node.op = "call_function"


def _is_bias_like_addmm_input(inp: Node, output: Node) -> bool:
    # The wider upstream check also accepts computed inputs whose value is a
    # real tensor; the values recorded here are descriptions, so only the
    # shapes a capture read directly qualify.
    return inp.op in ("placeholder", "get_attr")


#: The device the region being rewritten runs on.  The values the patterns
#: see are stand-ins on the meta device, so a decision that depends on where
#: the kernels would run reads the region's device instead.
_region_input_device: str | None = None


def _match_device_type(value: Any) -> str:
    """The device type a match's value would run on.

    The stand-ins the patterns match against all report ``meta``; the region
    itself was opened with a real device, recorded when the pass ran.
    """

    device = getattr(value, "device", None)
    device_type = getattr(device, "type", None)
    if device_type is None or device_type == "meta":
        if _region_input_device is not None:
            return _region_input_device
        return "cuda" if tp.cuda.is_available() else "cpu"
    return device_type


def is_pointwise_use(use: Node) -> bool:
    """Whether every consumer behind ``use`` is a pointwise computation.

    Reads through views and selections: reshaping a value does not change
    what is computed on it.
    """

    if use.op != "call_function":
        return False
    target = use.target
    if target is operator.getitem or is_view(target):
        return all(is_pointwise_use(user) for user in use.users)
    return "pointwise" in getattr(target, "tags", ())


def should_prefer_unfused_addmm(match: Match) -> bool:
    """Whether an addmm is worth reading as a pointwise chain over a matmul.

    Only the GPU fuses the add into the matmul's epilogue; elsewhere the
    fused form is already one kernel and unfusing it adds operations.
    """

    inp = match.kwargs["inp"]
    value = inp.meta.get("val")
    if value is None or not is_gpu(_match_device_type(value)):
        return False
    mat1, mat2 = match.args
    keys = {
        (getattr(v, "dtype", None), getattr(v, "device", None))
        for v in (value, mat1.meta.get("val"), mat2.meta.get("val"))
    }
    if len(keys) != 1:
        return False
    beta = match.kwargs.get("beta", 1)
    # A zero beta ignores the added input outright; expanding its shape to
    # the product's needs an analysis this check does not carry, so the
    # non-CUDA side keeps the fused form.
    if beta == 0 and value.device.type != "cuda":
        return False
    output = match.output_node()
    if not _is_bias_like_addmm_input(inp, output):
        return False
    return all(is_pointwise_use(use) for use in output.users)


@register_graph_pattern(
    CallFunction(
        tp_ops.addmm.default,
        KeywordArg("inp"),
        Arg(),
        Arg(),
        beta=KeywordArg("beta"),
        alpha=KeywordArg("alpha"),
    ),
    extra_check=should_prefer_unfused_addmm,
    pass_dict=pass_patterns[2],
)
def unfuse_bias_add_to_pointwise(match: Match, mat1, mat2, *, inp, alpha, beta):
    def repl(inp, x1, x2, alpha, beta):
        mm_result = x1 @ x2
        if alpha != 1:
            mm_result = alpha * mm_result
        if beta != 1:
            inp = beta * inp
        return inp + mm_result

    match.replace_by_example(repl, [inp, mat1, mat2, alpha, beta])


def should_prefer_unfused_baddbmm(match: Match) -> bool:
    inp = match.kwargs["inp"]
    value = inp.meta.get("val")
    if value is None or not is_gpu(_match_device_type(value)):
        return False
    mat1, mat2 = match.args
    keys = {
        (getattr(v, "dtype", None), getattr(v, "device", None))
        for v in (value, mat1.meta.get("val"), mat2.meta.get("val"))
    }
    if len(keys) != 1:
        return False
    output = match.output_node()
    if not _is_bias_like_addmm_input(inp, output):
        return False
    return all(is_pointwise_use(use) for use in output.users)


@register_graph_pattern(
    CallFunction(
        tp_ops.baddbmm.default,
        KeywordArg("inp"),
        Arg(),
        Arg(),
        beta=KeywordArg("beta"),
        alpha=KeywordArg("alpha"),
    ),
    extra_check=should_prefer_unfused_baddbmm,
    pass_dict=pass_patterns[2],
)
def unfuse_bias_baddbmm_to_pointwise(match: Match, mat1, mat2, *, inp, alpha, beta):
    def repl(inp, x1, x2, alpha, beta):
        bmm_result = x1 @ x2
        if alpha != 1:
            bmm_result = alpha * bmm_result
        if beta != 1:
            inp = beta * inp
        return inp + bmm_result

    match.replace_by_example(repl, [inp, mat1, mat2, alpha, beta])


def _floating_value(value: Any) -> bool:
    """Whether a recorded value, or its description, holds real numbers."""

    flag = getattr(value, "is_floating_point", None)
    if flag is not None:
        return bool(flag() if callable(flag) else flag)
    dtype = getattr(value, "dtype", None)
    return bool(getattr(dtype, "is_floating_point", False))


def is_valid_addmm_fusion(match: Match) -> bool:
    """Whether a product and an added input are worth writing as one call.

    The added input is folded into the product's epilogue, which needs it to
    be broadcastable to the product's shape and to hold the same numbers as
    the operands; a different dtype would make the fused call compute
    something the addition did not.
    """

    inp = match.kwargs["inp"]
    inp_value = inp.meta.get("val")
    if inp_value is None or not hasattr(inp_value, "shape"):
        return False
    mat1, mat2 = match.args
    mat1_value = mat1.meta.get("val")
    mat2_value = mat2.meta.get("val")
    if mat1_value is None or mat2_value is None:
        return False
    mat1_shape = tuple(getattr(mat1_value, "shape", ()))
    mat2_shape = tuple(getattr(mat2_value, "shape", ()))
    if len(mat1_shape) != 2 or len(mat2_shape) != 2:
        return False
    if not is_expandable_to(
        tuple(inp_value.shape), (mat1_shape[0], mat2_shape[1])
    ):
        return False
    if inp_value.dtype != mat1_value.dtype or inp_value.dtype != mat2_value.dtype:
        return False
    # The addition may carry a scale of its own; the single call means the
    # unscaled addition.
    alpha = get_arg_value(match.output_node(), 2, "alpha")
    if alpha is not None and alpha != 1:
        return False
    # Where the fusion would spoil a chain the region could fold into the
    # product's epilogue anyway, the two calls are left as they are.
    return not should_prefer_unfused_addmm(match)


@register_graph_pattern(
    CallFunction(
        tp_ops.add.Tensor,
        CallFunction(tp_ops.mm.default, Arg(), Arg()),
        KeywordArg("inp"),
    ),
    extra_check=is_valid_addmm_fusion,
    pass_dict=pass_patterns[2],
)
@register_graph_pattern(
    CallFunction(
        tp_ops.add.Tensor,
        KeywordArg("inp"),
        CallFunction(tp_ops.mm.default, Arg(), Arg()),
    ),
    extra_check=is_valid_addmm_fusion,
    pass_dict=pass_patterns[2],
)
def fuse_addmm(match: Match, mat1, mat2, *, inp):
    """A product with an added input is the product-with-bias operation.

    Written as two calls, the addition is a pass over the product's result;
    written as one, the bias is folded into the product's own epilogue and
    the intermediate never exists.
    """

    node = match.output_node()
    graph = node.graph
    with graph.inserting_before(node):
        fused = graph.create_node(
            "call_function", tp_ops.addmm.default, (inp, mat1, mat2)
        )
    # The call computes what the addition computed, so the value the node
    # stood for is the value it now stands for.
    fused.meta.update(node.meta)
    node.replace_all_uses_with(fused)
    match.erase_nodes()


def _is_addcdiv_fma_eligible(match: Match) -> bool:
    """Whether a scaled quotient and an addition are worth re-fusing.

    The single-call form rounds the quotient once and takes the product and
    the sum in one step where the device has such a step; a chain of three
    calls rounds between each of them.  Only a device with the step gains
    anything, and the single-call form asks for real numbers throughout.
    """

    inp_value = match.kwargs["inp"].meta.get("val")
    if inp_value is None or not _floating_value(inp_value):
        return False
    out_value = match.output_node().meta.get("val")
    if out_value is None or _match_device_type(out_value) not in ("cuda", "xpu"):
        return False
    for key in ("t1", "t2"):
        node = match.kwargs.get(key)
        value = node.meta.get("val") if isinstance(node, Node) else node
        if value is None or not _floating_value(value):
            return False
    # A quotient rounded toward zero is not the quotient the single call
    # takes; only the unrounded one is.
    quotient = next(
        (n for n in match.nodes if n.target is tp_ops.div.Tensor), None
    )
    if quotient is not None and get_arg_value(
        quotient, 2, "rounding_mode"
    ) not in (None, "None"):
        return False
    # The scale is a number; a tensor there is a different operation.
    return not isinstance(match.kwargs.get("value"), Node)


@register_graph_pattern(
    CallFunction(
        tp_ops.add.Tensor,
        KeywordArg("inp"),
        CallFunction(
            tp_ops.mul.Scalar,
            CallFunction(tp_ops.div.Tensor, KeywordArg("t1"), KeywordArg("t2")),
            KeywordArg("value"),
        ),
    ),
    extra_check=_is_addcdiv_fma_eligible,
    pass_dict=pass_patterns[2],
)
@register_graph_pattern(
    CallFunction(
        tp_ops.add.Tensor,
        KeywordArg("inp"),
        CallFunction(
            tp_ops.mul.Tensor,
            CallFunction(tp_ops.div.Tensor, KeywordArg("t1"), KeywordArg("t2")),
            KeywordArg("value"),
        ),
    ),
    extra_check=_is_addcdiv_fma_eligible,
    pass_dict=pass_patterns[2],
)
def fuse_addcdiv(match: Match, inp, t1, t2, value):
    """This, plus a scaled quotient, is the single call that says so."""

    node = match.output_node()
    graph = node.graph
    with graph.inserting_before(node):
        fused = graph.create_node(
            "call_function", tp_ops.addcdiv.default, (inp, t1, t2),
            {"value": value},
        )
    fused.meta.update(node.meta)
    node.replace_all_uses_with(fused)
    match.erase_nodes()


#: The two ways a value is cut into pieces of given sizes: one takes the sizes
#: as a list, the other takes them by name.
_SPLIT_TARGETS = (tp_ops.split.sizes, tp_ops.split_with_sizes.default)


def _split_and_cat(match: Match) -> tuple[Node | None, Node | None]:
    """The one split and the one cat a match found, or ``(None, None)``."""

    splits = [node for node in match.nodes if node.target in _SPLIT_TARGETS]
    cats = [node for node in match.nodes if node.target is tp_ops.cat.default]
    if len(splits) != 1 or len(cats) != 1:
        return None, None
    return splits[0], cats[0]


def _is_split_rejoined_by_cat(match: Match) -> bool:
    """Whether a cat puts back every piece of a split, in the original order.

    Joining pieces that were just cut from one value gives the value back, so
    the pair is a copy that the program does not need.  Only a cat of every
    piece along the same dimension, in the order the pieces were cut, says that.
    """

    split_node, cat_node = _split_and_cat(match)
    if split_node is None or cat_node is None:
        return False
    if get_arg_value(split_node, 2, "dim") != get_arg_value(cat_node, 1, "dim"):
        return False
    sizes = get_arg_value(split_node, 1, "split_sizes")
    if not isinstance(sizes, (list, tuple)) or not sizes:
        return False
    pieces = get_arg_value(cat_node, 0)
    if not isinstance(pieces, (list, tuple)) or len(pieces) != len(sizes):
        return False
    indices = [get_arg_value(piece, 1) for piece in pieces]
    if any(index is None for index in indices):
        return False
    return indices == list(range(len(sizes)))


@register_graph_pattern(
    CallFunction(
        tp_ops.cat.default,
        ListOf(
            CallFunction(
                operator.getitem,
                CallFunction(
                    [tp_ops.split.sizes, tp_ops.split_with_sizes.default],
                    KeywordArg("source"),
                    Ignored(),
                    Ignored(),
                    _users=MULTIPLE,
                ),
                Ignored(),
            ),
        ),
        Ignored(),
    ),
    extra_check=_is_split_rejoined_by_cat,
    pass_dict=pass_patterns[2],
)
def split_rejoined_by_cat(match: Match, source):
    """Drop a split whose every piece is joined back in the same order."""

    node = match.output_node()
    node.replace_all_uses_with(source)
    for matched in reversed(match.nodes):
        if not matched.users:
            match.graph.erase_node(matched)


def _is_cat_split_back_to_pieces(match: Match) -> bool:
    """Whether a split cuts a cat exactly at the joins between its pieces.

    Cutting a joined value at the sizes of the pieces it was joined from gives
    those pieces back, so the join and the cut can both be dropped.  The cut
    has to be along the joining dimension, and each piece has to be exactly the
    size of the cut that reads it.
    """

    split_node, cat_node = _split_and_cat(match)
    if split_node is None or cat_node is None:
        return False
    dim = get_arg_value(split_node, 2, "dim")
    if dim != get_arg_value(cat_node, 1, "dim"):
        return False
    sizes = get_arg_value(split_node, 1, "split_sizes")
    pieces = get_arg_value(cat_node, 0)
    if not isinstance(sizes, (list, tuple)) or not isinstance(pieces, (list, tuple)):
        return False
    if not sizes or len(sizes) != len(pieces):
        return False
    for piece, size in zip(pieces, sizes):
        if not isinstance(size, int) or not isinstance(dim, int):
            return False
        value = piece.meta.get("val")
        if value is None or not statically_known_true(sym_eq(value.size(dim), size)):
            return False
    # What reads the pieces of the cut has to be the cut itself, so that each
    # reader can be handed the piece it asked for.
    for user in split_node.users:
        if user.target is not operator.getitem:
            return False
        index = get_arg_value(user, 1)
        if not isinstance(index, int) or index < 0 or index >= len(pieces):
            return False
    return True


@register_graph_pattern(
    CallFunction(
        [tp_ops.split.sizes, tp_ops.split_with_sizes.default],
        CallFunction(
            tp_ops.cat.default,
            KeywordArg("cat_input"),
            KeywordArg("cat_dim"),
            _users=MULTIPLE,
        ),
        KeywordArg("sizes"),
        KeywordArg("dim"),
    ),
    extra_check=_is_cat_split_back_to_pieces,
    pass_dict=pass_patterns[2],
)
def cat_split_back_to_pieces(match: Match, cat_input, cat_dim, sizes, dim):
    """Hand each reader of a cut the piece of the join it asked for."""

    split_node = match.output_node()
    graph = match.graph
    for user in list(split_node.users):
        user.replace_all_uses_with(cat_input[get_arg_value(user, 1)])
        graph.erase_node(user)
    for matched in reversed(match.nodes):
        if not matched.users:
            graph.erase_node(matched)


def remove_profiler_ops(graph: Graph) -> None:
    """Drop the spans that only tell the profiler where work happened.

    A span marks a stretch of the program for the profiler and computes
    nothing.  A compiled region is one call from the profiler's point of view,
    so a span inside it labels work that is no longer kept apart; left in, it
    gives every value it touches a second reader to consider, which keeps a
    fusion from seeing that the value's producer could move.
    """

    from tensorplay.profiler.profiler import (
        _record_function_enter,
        _record_function_exit,
    )

    spans = {_record_function_enter, _record_function_exit}
    doomed = [
        node
        for node in graph.nodes
        if node.op == "call_function" and node.target in spans
    ]
    # The end of a span reads its beginning, so the ends go first.
    for node in reversed(doomed):
        graph.erase_node(node)


def remove_assert_ops(graph: Graph) -> None:
    """Drop the promises a graph makes about a value's metadata.

    An assertion about a value's shape, dtype or layout states what the caller
    already promised, and nothing the region computes comes from it.  Left in,
    it gives the value a second reader that is not a computation, which keeps
    a rewrite from moving the value's producer next to the reader that wants
    it.
    """

    packet = getattr(tp_ops, "_assert_tensor_metadata", None)
    if packet is None:
        return
    for node in list(graph.find_nodes(op="call_function", target=packet.default)):
        # The assertion produces no value, so nothing reads it; one that is
        # read is not a promise about a value and is left alone.
        if node.users:
            continue
        graph.erase_node(node)


def reorder_for_locality(graph: Graph) -> None:
    """Move each value's producer next to the read that consumes it.

    A value computed early and read late is carried through everything in
    between: a buffer held, written and read again.  Moving the computation to
    just before its reader keeps the result where the read finds it.

    A producer that draws random numbers stays where it is, because the order
    of the draws is part of what the program computes.  So does a producer on
    the other side of a write to an input: the write is the boundary between
    two orderings of the same values, and moving across it would change which
    values the write sees.
    """

    seen = OrderedSet[Node]()
    # Nothing moves across the write-back that functionalization leaves at the
    # end of a graph, so the walk backwards stops at the first such write.
    first_write = next(
        iter(graph.find_nodes(op="call_function", target=tp_ops.copy_.default)),
        None,
    )
    past_writes = first_write is None

    def move_if_settled(producer: Node, reader: Node) -> None:
        if (
            producer.op == "call_function"
            # A tuple unpacking names positions in a result rather than doing
            # work of its own; it stays beside the call that produced it.
            and producer.target is not operator.getitem
            and all(user in seen for user in producer.users)
            and get_mutation_region_id(graph, reader)
            == get_mutation_region_id(graph, producer)
            and "nondeterministic_seeded" not in getattr(producer.target, "tags", ())
        ):
            reader.prepend(producer)

    for node in reversed(graph.nodes):
        seen.add(node)
        if not past_writes:
            past_writes = node is first_write
            continue
        map_arg((node.args, node.kwargs), lambda producer: move_if_settled(producer, node))


def decompose_auto_functionalized(graph: Graph) -> bool:
    """Each functional stand-in for a mutating operator, as what it does.

    ``auto_functionalized(op, **kwargs)`` stands for ``op`` run on private
    copies of the arguments it writes, returning ``op``'s own fresh outputs
    followed by the copies.  Written out that way -- one copy per written
    argument, then ``op`` writing into the copies -- the copies are values this
    region made, so writing into them is a mutation of the region's own memory
    that the lowering orders like any other.  Left whole, the stand-in would be
    a call returning a tuple that nothing here knows how to take apart.

    Returns whether anything was rewritten.
    """

    from tensorplay._higher_order_ops.auto_functionalize import (
        auto_functionalized,
        get_mutable_args,
        returns_without_aliases,
    )

    clone = tp_ops.clone.default
    changed = False
    for node in list(graph.nodes):
        if node.op != "call_function" or node.target is not auto_functionalized:
            continue
        changed = True
        op = node.args[0]
        schema = op._schema
        kwargs = dict(node.kwargs)
        names, _ = get_mutable_args(op)
        kept = returns_without_aliases(op)
        value = node.meta.get("val")
        values = list(value) if isinstance(value, (tuple, list)) else [value]
        new_value_meta = values[len(kept):]

        def copy_of(arg: Any, meta: Any) -> Node:
            made = graph.call_function(clone, (arg,))
            made.meta["val"] = meta if meta is not None else arg.meta.get("val")
            return made

        with graph.inserting_before(node):
            copies: list[Any] = []
            for position, name in enumerate(names):
                arg = kwargs.get(name)
                meta = new_value_meta[position] if position < len(new_value_meta) else None
                if arg is None:
                    copies.append(None)
                    continue
                if isinstance(arg, (list, tuple)):
                    metas = list(meta) if isinstance(meta, (list, tuple)) else [None] * len(arg)
                    made = [copy_of(a, m) for a, m in zip(arg, metas)]
                else:
                    made = copy_of(arg, meta)
                kwargs[name] = made
                copies.append(made)
            positional = tuple(kwargs[a.name] for a in schema.arguments if not a.kwarg_only)
            keywords = {a.name: kwargs[a.name] for a in schema.arguments if a.kwarg_only}
            call = graph.call_function(op, positional, keywords)

            # What the call returns: its fresh outputs as recorded, and for a
            # return that is one of the written arguments, that argument's copy.
            written = {}
            for name, made in zip(names, copies):
                for argument in schema.mutated_arguments():
                    if argument.name == name:
                        for alias in argument.alias_info.before_set:
                            written[alias] = made
            returns = []
            for index, ret in enumerate(schema.returns):
                if index in kept:
                    returns.append(values[kept.index(index)])
                    continue
                alias = next(iter(ret.alias_info.before_set & set(written)), None)
                target = written.get(alias)
                returns.append(target.meta.get("val") if isinstance(target, Node) else None)
            call.meta["val"] = returns[0] if len(schema.returns) == 1 else tuple(returns)

        for user in list(node.users):
            if user.target is not operator.getitem or user.args[0] is not node:
                raise RuntimeError(f"unexpected reader of {node}: {user}")
            index = user.args[1]
            if index < len(kept):
                if len(schema.returns) == 1:
                    replacement = call
                else:
                    with graph.inserting_after(call):
                        replacement = graph.call_function(
                            operator.getitem, (call, kept[index])
                        )
                    replacement.meta["val"] = values[index]
            else:
                replacement = copies[index - len(kept)]
            if isinstance(replacement, list):
                # A written list of tensors: each element is read on its own.
                for reader in list(user.users):
                    if reader.target is not operator.getitem:
                        raise RuntimeError(f"unexpected reader of {user}: {reader}")
                    reader.replace_all_uses_with(replacement[reader.args[1]])
                    graph.erase_node(reader)
            else:
                user.replace_all_uses_with(replacement)
            graph.erase_node(user)
        graph.erase_node(node)
    return changed


def _contiguous_strides_tuple(shape: tuple[int, ...]) -> tuple[int, ...]:
    strides = [1] * len(shape)
    acc = 1
    for i in range(len(shape) - 1, -1, -1):
        strides[i] = acc
        acc *= shape[i]
    return tuple(strides)


def _meta_with_shape(val: Any, shape: tuple[int, ...], stride: tuple[int, ...] | None = None) -> Any:
    """Create tensor metadata like ``val`` with updated static ``shape``/``stride``."""

    if stride is None:
        stride = _contiguous_strides_tuple(shape)
    if type(val).__name__ == "_RecordedTensorMetadata":
        out = type(val).__new__(type(val))
        out.shape = tuple(shape)
        out.dtype = val.dtype
        out.device = val.device
        out.requires_grad = val.requires_grad
        out._stride = tuple(stride)
        out._defined = True
        out._storage_id = None
        out._storage_offset = 0
        return out
    out = val.new_empty_strided(shape, stride)
    if isinstance(val, tp.Tensor) and val.is_meta:
        from tensorplay._higher_order_ops._hop_base import (
            is_fake_tensor,
            mark_fake_tensor,
            stand_in_device,
        )

        if is_fake_tensor(val):
            mark_fake_tensor(out, stand_in_device(val))
    return out


def _static_positive_shape(val: Any) -> tuple[int, ...] | None:
    if val is None or not hasattr(val, "shape"):
        return None
    try:
        shape = tuple(int(s) for s in val.shape)
    except Exception:
        return None
    if not shape or any(s <= 0 for s in shape):
        return None
    return shape


def _is_contiguous_val(val: Any, shape: tuple[int, ...]) -> bool:
    try:
        stride = tuple(int(s) for s in val.stride())
    except Exception:
        return False
    expected = _contiguous_strides_tuple(shape)
    return all(s == e or dim == 1 for s, e, dim in zip(stride, expected, shape))


def canonicalize_linear_to_mm(graph: Graph) -> bool:
    """Lower static contiguous ``linear(x, w, bias)`` into ``mm`` / ``addmm``.

    Avoids fallback dispatch overhead on ``tp.linear.default`` and enables
    downstream cuBLAS ``addmm`` epilogue fusion on residual projections.
    """

    if _region_input_device != "cuda":
        return False
    supported_dtypes = {tp.float16, tp.bfloat16, tp.float32, tp.float64}
    changed = False
    for node in list(graph.nodes):
        if (
            node.op != "call_function"
            or node.target is not tp_ops.linear.default
            or len(node.args) < 2
            or node.kwargs
        ):
            continue
        x_node = node.args[0]
        w_node = node.args[1]
        bias_node = node.args[2] if len(node.args) >= 3 else None
        if not isinstance(x_node, Node) or not isinstance(w_node, Node):
            continue
        if bias_node is not None and not isinstance(bias_node, Node):
            continue
        x_val = x_node.meta.get("val")
        w_val = w_node.meta.get("val")
        out_val = node.meta.get("val")
        w_shape = _static_positive_shape(w_val)
        if x_val is None or out_val is None or w_shape is None or len(w_shape) != 2:
            continue
        if (
            x_val.dtype not in supported_dtypes
            or w_val.dtype != x_val.dtype
            or out_val.dtype != x_val.dtype
        ):
            continue
        if bias_node is not None:
            b_val = bias_node.meta.get("val")
            b_shape = _static_positive_shape(b_val)
            if (
                b_shape is None
                or len(b_shape) != 1
                or b_shape[0] != w_shape[0]
                or b_val.dtype != x_val.dtype
            ):
                continue

        x_shape = _static_positive_shape(x_val)
        out_shape = _static_positive_shape(out_val)
        if x_shape is None or out_shape is None:
            # Handle 2D symbolic-batch linear(x: [s0, K], w: [N, K]) without reshape.
            if (
                len(x_val.shape) == 2
                and len(out_val.shape) == 2
                and statically_known_true(sym_eq(x_val.shape[1], w_shape[1]))
                and statically_known_true(sym_eq(out_val.shape[1], w_shape[0]))
            ):
                k = w_shape[1]
                n = w_shape[0]
                try:
                    w_stride = tuple(int(s) for s in w_val.stride())
                except Exception:
                    w_stride = _contiguous_strides_tuple(w_shape)
                wt_stride = (w_stride[1], w_stride[0])
                with graph.inserting_before(node):
                    w_t = graph.call_function(tp_ops.transpose.default, (w_node, 0, 1))
                    w_t.meta["val"] = _meta_with_shape(w_val, (k, n), stride=wt_stride)
                    if bias_node is None:
                        mm_node = graph.call_function(tp_ops.mm.default, (x_node, w_t))
                    else:
                        mm_node = graph.call_function(
                            tp_ops.addmm.default, (bias_node, x_node, w_t)
                        )
                    mm_node.meta.update(node.meta)
                node.replace_all_uses_with(mm_node)
                graph.erase_node(node)
                changed = True
            continue
        if len(x_shape) < 2 or x_shape[-1] != w_shape[1]:
            continue
        if len(x_shape) >= 3 and not _is_contiguous_val(x_val, x_shape):
            continue

        rows = 1
        for d in x_shape[:-1]:
            rows *= d
        k = x_shape[-1]
        n = w_shape[0]
        try:
            w_stride = tuple(int(s) for s in w_val.stride())
        except Exception:
            w_stride = _contiguous_strides_tuple(w_shape)
        wt_stride = (w_stride[1], w_stride[0])

        with graph.inserting_before(node):
            x_2d = x_node
            if len(x_shape) >= 3:
                x_2d = graph.call_function(tp_ops.reshape.default, (x_node, [rows, k]))
                x_2d.meta["val"] = _meta_with_shape(x_val, (rows, k))
            w_t = graph.call_function(tp_ops.transpose.default, (w_node, 0, 1))
            w_t.meta["val"] = _meta_with_shape(w_val, (k, n), stride=wt_stride)
            if bias_node is None:
                mm_node = graph.call_function(tp_ops.mm.default, (x_2d, w_t))
            else:
                mm_node = graph.call_function(
                    tp_ops.addmm.default, (bias_node, x_2d, w_t)
                )
            if len(x_shape) == 2:
                mm_node.meta.update(node.meta)
                replacement = mm_node
            else:
                mm_node.meta["val"] = _meta_with_shape(out_val, (rows, n))
                replacement = graph.call_function(
                    tp_ops.reshape.default, (mm_node, list(out_shape))
                )
                replacement.meta.update(node.meta)
        node.replace_all_uses_with(replacement)
        graph.erase_node(node)
        changed = True
    return changed


def _batch_dims_collapsible_stride(
    shape: tuple[int, ...], stride: tuple[int, ...]
) -> tuple[int, int, int] | None:
    """Return 3D strides ``(batch_stride, s_row, s_col)`` if leading batch dims collapse without copy."""

    b_rank = len(shape) - 2
    if b_rank <= 0:
        return None
    if b_rank == 1:
        return (stride[0], stride[-2], stride[-1])
    inner_stride = None
    expected = None
    for i in range(b_rank - 1, -1, -1):
        dim = shape[i]
        st = stride[i]
        if dim == 1:
            continue
        if inner_stride is None:
            inner_stride = st
            expected = dim * st
        else:
            if st != expected:
                return None
            expected = dim * st
    return (0 if inner_stride is None else inner_stride, stride[-2], stride[-1])


def canonicalize_matmul_to_mm(graph: Graph) -> bool:
    """Lower static ``matmul`` into ``mm`` (2D / N-D×2D) or ``bmm`` (3D+×3D+).

    Exposes ``extern_kernels.mm`` / ``extern_kernels.bmm`` directly (avoiding
    Python fallback dispatch) and unlocks ``addmm`` epilogue fusion for
    residual projections and backward gradient accumulations.
    """

    supported_dtypes = {tp.float16, tp.bfloat16, tp.float32, tp.float64}
    changed = False
    for node in list(graph.nodes):
        if (
            node.op != "call_function"
            or node.target is not tp_ops.matmul.default
            or len(node.args) != 2
            or node.kwargs
        ):
            continue
        lhs, rhs = node.args
        if not isinstance(lhs, Node) or not isinstance(rhs, Node):
            continue
        lhs_val = lhs.meta.get("val")
        rhs_val = rhs.meta.get("val")
        out_val = node.meta.get("val")
        if lhs_val is None or rhs_val is None or out_val is None:
            continue
        if (
            lhs_val.dtype not in supported_dtypes
            or rhs_val.dtype != lhs_val.dtype
            or out_val.dtype != lhs_val.dtype
        ):
            continue
        lhs_shape = _static_positive_shape(lhs_val)
        rhs_shape = _static_positive_shape(rhs_val)
        out_shape = _static_positive_shape(out_val)
        if lhs_shape is None or rhs_shape is None or out_shape is None:
            # 2D matmul is always identical to mm even with symbolic extents.
            if (
                len(lhs_val.shape) == 2
                and len(rhs_val.shape) == 2
                and len(out_val.shape) == 2
            ):
                with graph.inserting_before(node):
                    mm_node = graph.call_function(tp_ops.mm.default, (lhs, rhs))
                    mm_node.meta.update(node.meta)
                node.replace_all_uses_with(mm_node)
                graph.erase_node(node)
                changed = True
            continue
        if len(rhs_shape) == 2:
            if len(lhs_shape) == 2:
                with graph.inserting_before(node):
                    mm_node = graph.call_function(tp_ops.mm.default, (lhs, rhs))
                    mm_node.meta.update(node.meta)
                node.replace_all_uses_with(mm_node)
                graph.erase_node(node)
                changed = True
                continue
            if len(lhs_shape) >= 3 and _is_contiguous_val(lhs_val, lhs_shape):
                rows = 1
                for d in lhs_shape[:-1]:
                    rows *= d
                k = lhs_shape[-1]
                n = rhs_shape[1]
                with graph.inserting_before(node):
                    lhs_2d = graph.call_function(
                        tp_ops.reshape.default, (lhs, [rows, k])
                    )
                    lhs_2d.meta["val"] = _meta_with_shape(lhs_val, (rows, k))
                    mm_node = graph.call_function(tp_ops.mm.default, (lhs_2d, rhs))
                    mm_node.meta["val"] = _meta_with_shape(out_val, (rows, n))
                    out_nd = graph.call_function(
                        tp_ops.reshape.default, (mm_node, list(out_shape))
                    )
                    out_nd.meta.update(node.meta)
                node.replace_all_uses_with(out_nd)
                graph.erase_node(node)
                changed = True
                continue
            continue
        if (
            _region_input_device == "cuda"
            and len(lhs_shape) >= 3
            and len(rhs_shape) >= 3
            and len(out_shape) >= 3
            and lhs_shape[-1] == rhs_shape[-2]
            and out_shape[-2] == lhs_shape[-2]
            and out_shape[-1] == rhs_shape[-1]
        ):
            batch_shape = out_shape[:-2]
            batch = 1
            for d in batch_shape:
                batch *= d
            m, k = lhs_shape[-2], lhs_shape[-1]
            n = rhs_shape[-1]

            def _prep_bmm_operand(op_node: Node, op_val: Any, op_shape: tuple[int, ...], r_dim: int, c_dim: int) -> Node:
                cur = op_node
                cur_shape = op_shape
                try:
                    cur_stride = tuple(int(s) for s in op_val.stride())
                except Exception:
                    cur_stride = _contiguous_strides_tuple(op_shape)
                if cur_shape[:-2] != batch_shape:
                    pad = len(batch_shape) - (len(cur_shape) - 2)
                    b_stride = (0,) * pad + tuple(
                        0 if s_dim == 1 and b_dim != 1 else st
                        for s_dim, b_dim, st in zip(
                            cur_shape[:-2], batch_shape[pad:], cur_stride[:-2]
                        )
                    )
                    exp_shape = batch_shape + (r_dim, c_dim)
                    exp_stride = b_stride + cur_stride[-2:]
                    cur = graph.call_function(
                        tp_ops.expand.default, (cur, list(exp_shape))
                    )
                    cur.meta["val"] = _meta_with_shape(op_val, exp_shape, stride=exp_stride)
                    cur_shape = exp_shape
                    cur_stride = exp_stride
                if len(cur_shape) == 3:
                    return cur
                collapsed_stride = _batch_dims_collapsible_stride(cur_shape, cur_stride)
                cur = graph.call_function(
                    tp_ops.reshape.default, (cur, [batch, r_dim, c_dim])
                )
                cur.meta["val"] = _meta_with_shape(
                    op_val, (batch, r_dim, c_dim), stride=collapsed_stride
                )
                return cur

            with graph.inserting_before(node):
                lhs_3d = _prep_bmm_operand(lhs, lhs_val, lhs_shape, m, k)
                rhs_3d = _prep_bmm_operand(rhs, rhs_val, rhs_shape, k, n)
                bmm_node = graph.call_function(tp_ops.bmm.default, (lhs_3d, rhs_3d))
                if len(out_shape) == 3:
                    bmm_node.meta.update(node.meta)
                    replacement = bmm_node
                else:
                    bmm_node.meta["val"] = _meta_with_shape(out_val, (batch, m, n))
                    replacement = graph.call_function(
                        tp_ops.reshape.default, (bmm_node, list(out_shape))
                    )
                    replacement.meta.update(node.meta)
            node.replace_all_uses_with(replacement)
            graph.erase_node(node)
            changed = True
    return changed


def _is_valid_nd_add_matmul_lowering(match: Match) -> bool:
    """Whether ``add(inp, matmul(lhs, rhs))`` can lower directly to ``addmm``.

    Handles symbolic leading dimensions without baking static reshape sizes:
    the lowering reads each operand's symbolic extents at IR time and flattens
    via ``sympy_product``.
    """

    if _region_input_device != "cuda":
        return False
    out_node = match.output_node()
    if out_node.kwargs.get("alpha", 1) != 1:
        return False
    # Leave residual + RMSNorm untouched so fuse_residual_rms_norm claims it.
    if any(
        u.op == "call_function" and u.target is tp_ops._fused_rms_norm.default
        for u in out_node.users
    ):
        return False
    inp = match.kwargs["inp"]
    mat1, mat2 = match.args
    if not (isinstance(inp, Node) and isinstance(mat1, Node) and isinstance(mat2, Node)):
        return False
    out_val = out_node.meta.get("val")
    inp_val = inp.meta.get("val")
    m1_val = mat1.meta.get("val")
    m2_val = mat2.meta.get("val")
    if out_val is None or inp_val is None or m1_val is None or m2_val is None:
        return False
    supported_dtypes = {tp.float16, tp.bfloat16, tp.float32, tp.float64}
    if (
        out_val.dtype not in supported_dtypes
        or inp_val.dtype != out_val.dtype
        or m1_val.dtype != out_val.dtype
        or m2_val.dtype != out_val.dtype
    ):
        return False
    if (
        config.emulate_precision_casts_on_saved_tensors
        and out_val.dtype in (tp.bfloat16, tp.float16)
        and any(u.op == "output" for u in out_node.users)
    ):
        non_out_users = [u for u in out_node.users if u.op != "output"]
        if non_out_users and all(is_pointwise_use(u) for u in non_out_users):
            return False
    m1_shape = tuple(getattr(m1_val, "shape", ()))
    m2_shape = tuple(getattr(m2_val, "shape", ()))
    inp_shape = tuple(getattr(inp_val, "shape", ()))
    out_shape = tuple(getattr(out_val, "shape", ()))
    if len(m1_shape) < 3 or len(m2_shape) != 2 or len(inp_shape) != len(out_shape):
        return False
    if not statically_known_true(sym_eq(inp_shape, out_shape)):
        return False
    if not statically_known_true(sym_eq(out_shape, (*m1_shape[:-1], m2_shape[1]))):
        return False
    mm_node = next(
        (n for n in match.nodes if n.target is tp_ops.matmul.default), None
    )
    if mm_node is None or len(mm_node.users) != 1:
        return False
    if get_mutation_region_id(match.graph, mm_node) != get_mutation_region_id(
        match.graph, out_node
    ):
        return False
    return True


@register_lowering_pattern(
    CallFunction(
        tp_ops.add.Tensor,
        CallFunction(tp_ops.matmul.default, Arg(), Arg()),
        KeywordArg("inp"),
    ),
    extra_check=_is_valid_nd_add_matmul_lowering,
    pass_number=2,
)
@register_lowering_pattern(
    CallFunction(
        tp_ops.add.Tensor,
        KeywordArg("inp"),
        CallFunction(tp_ops.matmul.default, Arg(), Arg()),
    ),
    extra_check=_is_valid_nd_add_matmul_lowering,
    pass_number=2,
)
def fuse_nd_add_matmul(match, mat1, mat2, *, inp):
    from ..op_lowerings import _as_box, view as lower_view
    from ..templates.mm import tuned_addmm
    from ..utils import sympy_product

    a_box = _as_box(mat1)
    b_box = _as_box(mat2)
    inp_box = _as_box(inp)
    size1 = list(a_box.get_size())
    size2 = list(b_box.get_size())
    rows = sympy_product(size1[:-1])
    k = size1[-1]
    n = size2[1]
    a_2d = lower_view(a_box, [rows, k])
    inp_2d = lower_view(inp_box, [rows, n])
    out_2d = tuned_addmm(inp_2d, a_2d, b_box)
    return lower_view(out_2d, [*size1[:-1], n])


fuse_nd_add_matmul._tp_cache_key = "fuse_nd_add_matmul_v1"


def _is_layout_only_copy(node: Node) -> bool:
    if node.op == "call_method" and node.target == "contiguous":
        return True
    if node.op == "call_function" and node.target in (
        tp_ops.clone.default,
        tp_ops.contiguous.default,
    ):
        return True
    if node.op == "call_function" and node.target is tp_ops._to_copy.default:
        if node.kwargs.get("dtype") is not None or node.kwargs.get("device") is not None:
            return False
        return True
    return False


def _is_2d_transpose_node(node: Node) -> bool:
    if node.op == "call_method" and node.target == "t":
        return True
    if node.op == "call_function" and node.target is tp_ops.t.default:
        return True
    if (
        node.op == "call_function"
        and node.target is tp_ops.transpose.default
        and len(node.args) >= 3
        and {node.args[1], node.args[2]} == {0, 1}
    ):
        return True
    return False


def _unwrap_fp8_layout_copy(node: Node) -> tuple[Node, list[Node]]:
    """Strip redundant layout-only FP8 copies that have identical values.

    On pre-Hopper GPUs where ``_scaled_mm`` lowers through FP32 dequant +
    cuBLAS ``mm``, layout repack chains like ``x.t().contiguous().t()`` and
    ``x.contiguous()`` have identical element values to ``x`` and can be
    eliminated before dequantization.
    """

    removed: list[Node] = []
    cur = node
    while True:
        if _is_layout_only_copy(cur) and cur.args and isinstance(cur.args[0], Node):
            removed.append(cur)
            cur = cur.args[0]
            continue
        if (
            _is_2d_transpose_node(cur)
            and cur.args
            and isinstance(cur.args[0], Node)
            and _is_layout_only_copy(cur.args[0])
            and cur.args[0].args
            and isinstance(cur.args[0].args[0], Node)
            and _is_2d_transpose_node(cur.args[0].args[0])
            and cur.args[0].args[0].args
            and isinstance(cur.args[0].args[0].args[0], Node)
        ):
            copy_n = cur.args[0]
            inner_t = copy_n.args[0]
            removed.extend((cur, copy_n, inner_t))
            cur = inner_t.args[0]
            continue
        break
    return cur, removed


def decompose_fp8_scaled_mm_pre_hopper(graph: Graph) -> bool:
    """Lower per-tensor FP8 ``_scaled_mm`` to Triton dequant + cuBLAS ``mm`` on SM < 8.9.

    On GPUs without native FP8 tensor cores (compute capability < 8.9), the
    eager ``_scaled_mm`` kernel allocates intermediate FP32 tensors and runs
    multiple sequential scale/convert kernels per call.  Lowering to
    ``((a.float() @ b.float()) * (scale_a * scale_b) [+ bias]).to(out_dtype)``
    eliminates redundant FP8 ``contiguous()`` repacks, deduplicates shared
    dequantizations via CSE, and fuses the scalar scale epilogue with
    downstream ops.
    """

    if _region_input_device != "cuda":
        return False
    if not tp.cuda.is_available():
        return False
    try:
        if tp.cuda.get_device_capability() >= (8, 9):
            return False
    except Exception:
        return False

    fp8_dtypes = {tp.float8_e4m3fn, tp.float8_e5m2}
    out_dtypes = {tp.float32, tp.bfloat16, tp.float16}
    changed = False

    def _meta_with_dtype(val: Any, dtype: Any, shape: tuple[int, ...] | None = None):
        sh = tuple(val.shape) if shape is None else tuple(shape)
        if type(val).__name__ == "_RecordedTensorMetadata":
            out = type(val).__new__(type(val))
            out.shape = sh
            out.dtype = dtype
            out.device = val.device
            out.requires_grad = val.requires_grad
            out._stride = _contiguous_strides_tuple(sh)
            out._defined = True
            out._storage_id = None
            out._storage_offset = 0
            return out
        from tensorplay._higher_order_ops._hop_base import (
            is_fake_tensor,
            mark_fake_tensor,
            stand_in_device,
        )

        out = tp.empty(sh, dtype=dtype, device="meta")
        if is_fake_tensor(val):
            target_dev = stand_in_device(val)
        else:
            dev = getattr(val, "device", None)
            if dev is None or getattr(dev, "type", None) == "meta":
                target_dev = tp.device(_region_input_device or "cuda")
            else:
                target_dev = dev
        mark_fake_tensor(out, target_dev)
        return out

    convert_op = tp_ops.to.dtype

    for node in list(graph.nodes):
        if (
            node.op != "call_function"
            or node.target is not tp_ops._scaled_mm.default
            or len(node.args) < 4
        ):
            continue
        mat_a, mat_b, scale_a, scale_b = node.args[:4]
        bias = node.args[4] if len(node.args) > 4 else node.kwargs.get("bias")
        scale_result = (
            node.args[5] if len(node.args) > 5 else node.kwargs.get("scale_result")
        )
        if scale_result is not None:
            continue
        if not all(isinstance(x, Node) for x in (mat_a, mat_b, scale_a, scale_b)):
            continue
        if bias is not None and not isinstance(bias, Node):
            continue
        a_val = mat_a.meta.get("val")
        b_val = mat_b.meta.get("val")
        sa_val = scale_a.meta.get("val")
        sb_val = scale_b.meta.get("val")
        out_val = node.meta.get("val")
        if any(v is None for v in (a_val, b_val, sa_val, sb_val, out_val)):
            continue
        if (
            a_val.dtype not in fp8_dtypes
            or b_val.dtype not in fp8_dtypes
            or sa_val.dtype != tp.float32
            or sb_val.dtype != tp.float32
            or out_val.dtype not in out_dtypes
        ):
            continue
        try:
            if int(sa_val.numel()) != 1 or int(sb_val.numel()) != 1:
                continue
        except Exception:
            continue

        a_src, a_dead = _unwrap_fp8_layout_copy(mat_a)
        b_src, b_dead = _unwrap_fp8_layout_copy(mat_b)
        a_src_val = a_src.meta.get("val")
        if a_src_val is None:
            a_src_val = a_val
        b_src_val = b_src.meta.get("val")
        if b_src_val is None:
            b_src_val = b_val

        # Every finite FP8 E4M3FN (3-bit mantissa) and E5M2 (2-bit mantissa)
        # value is exactly representable in BF16 (7-bit mantissa, 8-bit exp).
        # When the target output is BF16, dequantizing directly to BF16 uses
        # BF16 tensor cores (with FP32 accumulation) and halves operand memory
        # bandwidth while preserving lossless operand values.
        gemm_dtype = tp.bfloat16 if out_val.dtype == tp.bfloat16 else tp.float32

        with graph.inserting_before(node):
            # If an operand is a 2D transpose of a contiguous FP8 tensor,
            # dequantize the base tensor first and transpose the view so
            # the Triton dequant kernel performs coalesced row-major writes.
            if (
                _is_2d_transpose_node(a_src)
                and a_src.args
                and isinstance(a_src.args[0], Node)
                and a_src.args[0].meta.get("val") is not None
            ):
                a_base = a_src.args[0]
                a_base_f = graph.call_function(convert_op, (a_base, gemm_dtype))
                a_base_f.meta["val"] = _meta_with_dtype(
                    a_base.meta["val"], gemm_dtype
                )
                a_f = graph.call_function(tp_ops.t.default, (a_base_f,))
                a_f.meta["val"] = _meta_with_dtype(a_src_val, gemm_dtype)
                a_dead = [*a_dead, a_src]
            else:
                a_f = graph.call_function(convert_op, (a_src, gemm_dtype))
                a_f.meta["val"] = _meta_with_dtype(a_src_val, gemm_dtype)

            if (
                _is_2d_transpose_node(b_src)
                and b_src.args
                and isinstance(b_src.args[0], Node)
                and b_src.args[0].meta.get("val") is not None
            ):
                b_base = b_src.args[0]
                b_base_f = graph.call_function(convert_op, (b_base, gemm_dtype))
                b_base_f.meta["val"] = _meta_with_dtype(
                    b_base.meta["val"], gemm_dtype
                )
                b_f = graph.call_function(tp_ops.t.default, (b_base_f,))
                b_f.meta["val"] = _meta_with_dtype(b_src_val, gemm_dtype)
                b_dead = [*b_dead, b_src]
            else:
                b_f = graph.call_function(convert_op, (b_src, gemm_dtype))
                b_f.meta["val"] = _meta_with_dtype(b_src_val, gemm_dtype)

            mm_node = graph.call_function(tp_ops.mm.default, (a_f, b_f))
            mm_node.meta["val"] = _meta_with_dtype(out_val, gemm_dtype)

            mm_f32 = mm_node
            if gemm_dtype != tp.float32:
                mm_f32 = graph.call_function(convert_op, (mm_node, tp.float32))
                mm_f32.meta["val"] = _meta_with_dtype(out_val, tp.float32)

            sa_node = scale_a
            if len(getattr(sa_val, "shape", ())) != 0:
                sa_node = graph.call_function(tp_ops.reshape.default, (scale_a, []))
                sa_node.meta["val"] = _meta_with_dtype(sa_val, tp.float32, ())
            sb_node = scale_b
            if len(getattr(sb_val, "shape", ())) != 0:
                sb_node = graph.call_function(tp_ops.reshape.default, (scale_b, []))
                sb_node.meta["val"] = _meta_with_dtype(sb_val, tp.float32, ())
            scale_prod = graph.call_function(tp_ops.mul.Tensor, (sa_node, sb_node))
            scale_prod.meta["val"] = _meta_with_dtype(sa_val, tp.float32, ())

            scaled = graph.call_function(tp_ops.mul.Tensor, (mm_f32, scale_prod))
            scaled.meta["val"] = _meta_with_dtype(out_val, tp.float32)

            if bias is not None:
                b_bias = bias
                bias_val = bias.meta.get("val")
                if bias_val is not None and bias_val.dtype != tp.float32:
                    b_bias = graph.call_function(convert_op, (bias, tp.float32))
                    b_bias.meta["val"] = _meta_with_dtype(bias_val, tp.float32)
                scaled = graph.call_function(tp_ops.add.Tensor, (scaled, b_bias))
                scaled.meta["val"] = _meta_with_dtype(out_val, tp.float32)

            if out_val.dtype != tp.float32:
                res = graph.call_function(convert_op, (scaled, out_val.dtype))
                res.meta.update(node.meta)
            else:
                scaled.meta.update(node.meta)
                res = scaled

        node.replace_all_uses_with(res)
        graph.erase_node(node)
        for dead in (*a_dead, *b_dead):
            if dead in graph.nodes and not dead.users:
                graph.erase_node(dead)
        changed = True
    return changed


def fuse_nd_addmm(graph: Graph) -> bool:
    """Fuse ``add(inp, reshape(mm(a, b), shape))`` (and scaled variants) into ``addmm``.

    Runs after ``fuse_residual_rms_norm`` so residual+RMSNorm still claims its
    single-pass kernel, while remaining residual projections (e.g. FFN down
    projection ``x + ff @ w_d``), scaled adapter sums (``base + lora * scale``),
    and SwiGLU backward accumulations fold the addition and scalar scaling into
    cuBLAS's GEMM epilogue with zero extra HBM pass.
    """

    if _region_input_device != "cuda":
        return False
    import math as _math

    supported_dtypes = {tp.float16, tp.bfloat16, tp.float32, tp.float64}
    changed = False

    def _unwrap_scalar_mul(cand: Node) -> tuple[Node, float, Node | None]:
        if (
            cand.op == "call_function"
            and cand.target in (tp_ops.mul.Scalar, tp_ops.mul.Tensor)
            and len(cand.args) == 2
            and not cand.kwargs
            and len(cand.users) == 1
        ):
            a0, a1 = cand.args
            if (
                isinstance(a0, Node)
                and isinstance(a1, (int, float))
                and not isinstance(a1, bool)
                and _math.isfinite(float(a1))
            ):
                return a0, float(a1), cand
            if (
                isinstance(a1, Node)
                and isinstance(a0, (int, float))
                and not isinstance(a0, bool)
                and _math.isfinite(float(a0))
            ):
                return a1, float(a0), cand
        return cand, 1.0, None

    def _unwrap_single_mm(cand: Node) -> tuple[Node | None, Node, float, Node | None] | None:
        base, alpha, mul_node = _unwrap_scalar_mul(cand)
        if (
            base.op == "call_function"
            and base.target is tp_ops.mm.default
            and len(base.args) == 2
            and len(base.users) == 1
        ):
            return None, base, alpha, mul_node
        if (
            base.op == "call_function"
            and base.target in (tp_ops.reshape.default, tp_ops.view.default)
            and len(base.args) >= 2
            and len(base.users) == 1
            and isinstance(base.args[0], Node)
        ):
            inner = base.args[0]
            if (
                inner.op == "call_function"
                and inner.target is tp_ops.mm.default
                and len(inner.args) == 2
                and len(inner.users) == 1
            ):
                return base, inner, alpha, mul_node
        return None

    for add_node in list(graph.nodes):
        if (
            add_node.op != "call_function"
            or add_node.target is not tp_ops.add.Tensor
            or len(add_node.args) < 2
        ):
            continue
        if add_node.kwargs.get("alpha", 1) != 1:
            continue
        lhs, rhs = add_node.args[0], add_node.args[1]
        if not isinstance(lhs, Node) or not isinstance(rhs, Node):
            continue
        out_val = add_node.meta.get("val")
        out_shape = _static_positive_shape(out_val)
        if out_shape is None or len(out_shape) < 2:
            continue
        if out_val.dtype not in supported_dtypes:
            continue

        # Prefer fusing the later-produced mm into addmm so both operands
        # already dominate add_node without any reordering.
        pair = _unwrap_single_mm(rhs)
        other_raw = lhs
        if pair is None:
            pair = _unwrap_single_mm(lhs)
            other_raw = rhs
        if pair is None:
            continue
        reshape_node, mm_node, alpha_val, alpha_mul_node = pair
        other, beta_val, beta_mul_node = _unwrap_scalar_mul(other_raw)

        # For 2D shapes, only handle cases with scalar scaling here (plain 2D
        # add(inp, mm) is already handled by earlier pattern tables).
        if len(out_shape) == 2 and alpha_mul_node is None and beta_mul_node is None:
            continue

        # When a low-precision (BF16/FP16) add is both emitted as a graph output
        # (saved for backward) and consumed by pointwise forward ops on GPU, keep
        # it unfused from the GEMM so saved-tensor low-precision rounding applies
        # and the add fuses into the downstream pointwise kernel.
        if (
            config.emulate_precision_casts_on_saved_tensors
            and out_val.dtype in (tp.bfloat16, tp.float16)
            and is_gpu(_match_device_type(out_val))
            and any(u.op == "output" for u in add_node.users)
        ):
            non_out_users = [u for u in add_node.users if u.op != "output"]
            if non_out_users and all(is_pointwise_use(u) for u in non_out_users):
                continue

        if get_mutation_region_id(graph, mm_node) != get_mutation_region_id(
            graph, add_node
        ):
            continue
        if beta_mul_node is not None and get_mutation_region_id(
            graph, other
        ) != get_mutation_region_id(graph, add_node):
            continue
        other_val = other.meta.get("val")
        other_shape = _static_positive_shape(other_val)
        if (
            other_shape != out_shape
            or other_val.dtype != out_val.dtype
            or not _is_contiguous_val(other_val, other_shape)
        ):
            continue
        mat1, mat2 = mm_node.args
        mm_val = mm_node.meta.get("val")
        mm_shape = _static_positive_shape(mm_val)
        if mm_shape is None or len(mm_shape) != 2 or mm_val.dtype != out_val.dtype:
            continue
        rows, cols = mm_shape
        prod_other = 1
        for d in out_shape[:-1]:
            prod_other *= d
        if prod_other != rows or out_shape[-1] != cols:
            continue

        # Reuse an existing 2D source if ``other`` is itself a reshape from [rows, cols].
        reuse_2d = None
        if len(out_shape) == 2:
            reuse_2d = other
        elif (
            other.op == "call_function"
            and other.target in (tp_ops.reshape.default, tp_ops.view.default)
            and len(other.args) >= 2
            and isinstance(other.args[0], Node)
        ):
            src_val = other.args[0].meta.get("val")
            if (
                _static_positive_shape(src_val) == (rows, cols)
                and src_val.dtype == out_val.dtype
                and _is_contiguous_val(src_val, (rows, cols))
            ):
                reuse_2d = other.args[0]

        addmm_kwargs: dict[str, Any] = {}
        if beta_val != 1.0:
            addmm_kwargs["beta"] = beta_val
        if alpha_val != 1.0:
            addmm_kwargs["alpha"] = alpha_val

        with graph.inserting_before(add_node):
            if reuse_2d is not None:
                inp_2d = reuse_2d
            else:
                inp_2d = graph.call_function(
                    tp_ops.reshape.default, (other, [rows, cols])
                )
                inp_2d.meta["val"] = _meta_with_shape(other_val, (rows, cols))
            addmm_node = graph.call_function(
                tp_ops.addmm.default, (inp_2d, mat1, mat2), addmm_kwargs
            )
            if len(out_shape) == 2:
                addmm_node.meta.update(add_node.meta)
                out_nd = addmm_node
            else:
                addmm_node.meta["val"] = _meta_with_shape(out_val, (rows, cols))
                out_nd = graph.call_function(
                    tp_ops.reshape.default, (addmm_node, list(out_shape))
                )
                out_nd.meta.update(add_node.meta)

        add_node.replace_all_uses_with(out_nd)
        graph.erase_node(add_node)
        if alpha_mul_node is not None:
            graph.erase_node(alpha_mul_node)
        if beta_mul_node is not None:
            graph.erase_node(beta_mul_node)
        if reshape_node is not None:
            graph.erase_node(reshape_node)
        graph.erase_node(mm_node)
        if reuse_2d is not None and reuse_2d is not other and not other.users:
            graph.erase_node(other)
        changed = True
    return changed


def fuse_add_rms_norm_backward(graph: Graph) -> bool:
    """Fuse ``dx_total = d_res + rms_norm_backward(dout, x, ...)[0]`` into one CuTeDSL pass."""

    if _region_input_device != "cuda":
        return False
    from ..op_lowerings import _row_kernels_loadable
    if not _row_kernels_loadable():
        return False
    from ..codegen.cutedsl.kernels import _extern

    supported_dtypes = {tp.float16, tp.bfloat16, tp.float32}
    changed = False
    for add_node in list(graph.nodes):
        if (
            add_node.op != "call_function"
            or add_node.target is not tp_ops.add.Tensor
            or len(add_node.args) < 2
            or add_node.kwargs.get("alpha", 1) != 1
        ):
            continue
        lhs, rhs = add_node.args[0], add_node.args[1]
        if not isinstance(lhs, Node) or not isinstance(rhs, Node):
            continue

        # Identify which operand is getitem(_fused_rms_norm_backward, 0).
        dx_get = None
        d_res = None
        for cand, other in ((lhs, rhs), (rhs, lhs)):
            if (
                cand.op == "call_function"
                and cand.target is operator.getitem
                and len(cand.args) >= 2
                and cand.args[1] == 0
                and len(cand.users) == 1
                and isinstance(cand.args[0], Node)
                and cand.args[0].op == "call_function"
                and cand.args[0].target is tp_ops._fused_rms_norm_backward.default
            ):
                dx_get = cand
                d_res = other
                break
        if dx_get is None or d_res is None:
            continue
        bwd_node = dx_get.args[0]
        if len(bwd_node.args) < 6:
            continue
        grad_out, x_node, normalized_shape, rstd_node, weight_node, output_mask = bwd_node.args[:6]
        if (
            not isinstance(grad_out, Node)
            or not isinstance(x_node, Node)
            or not isinstance(rstd_node, Node)
            or not isinstance(weight_node, Node)
            or not isinstance(output_mask, (list, tuple))
            or len(output_mask) != 2
            or not (bool(output_mask[0]) and bool(output_mask[1]))
        ):
            continue
        if get_mutation_region_id(graph, bwd_node) != get_mutation_region_id(
            graph, add_node
        ):
            continue
        x_val = x_node.meta.get("val")
        w_val = weight_node.meta.get("val")
        g_val = grad_out.meta.get("val")
        r_val = rstd_node.meta.get("val")
        res_val = d_res.meta.get("val")
        bwd_val = bwd_node.meta.get("val")
        if (
            x_val is None
            or w_val is None
            or g_val is None
            or r_val is None
            or res_val is None
            or not isinstance(bwd_val, (tuple, list))
            or len(bwd_val) != 2
        ):
            continue
        if (
            x_val.dtype not in supported_dtypes
            or w_val.dtype != x_val.dtype
            or g_val.dtype != x_val.dtype
            or res_val.dtype != x_val.dtype
            or r_val.dtype != tp.float32
        ):
            continue
        x_shape = _static_positive_shape(x_val)
        res_shape = _static_positive_shape(res_val)
        w_shape = _static_positive_shape(w_val)
        try:
            norm_shape = tuple(int(s) for s in normalized_shape)
        except Exception:
            continue
        if (
            x_shape is None
            or res_shape != x_shape
            or w_shape != norm_shape
            or len(norm_shape) != 1
            or norm_shape[0] < 256
            or x_shape[-1] != norm_shape[0]
            or not _is_contiguous_val(x_val, x_shape)
            or not _is_contiguous_val(res_val, res_shape)
        ):
            continue
        # Ensure all other users of bwd_node (dw = getitem(bwd_node, 1)) are
        # valid and safe to schedule at add_node.
        bwd_users = list(bwd_node.users)
        if any(
            u.op != "call_function"
            or u.target is not operator.getitem
            or len(u.args) < 2
            or u.args[1] not in (0, 1)
            for u in bwd_users
        ):
            continue
        # Check that no user of dw appears before add_node.
        dw_users = [u for u in bwd_users if u.args[1] == 1]
        dw_consumers: set[Node] = set()
        for du in dw_users:
            dw_consumers.update(du.users)
        add_seen = False
        dw_used_before_add = False
        for n in graph.nodes:
            if n is add_node:
                add_seen = True
                continue
            if not add_seen and n in dw_consumers:
                dw_used_before_add = True
                break
        if dw_used_before_add:
            continue

        with graph.inserting_before(add_node):
            fused = graph.call_function(
                _extern.add_rms_norm_backward,
                (grad_out, d_res, x_node, weight_node, rstd_node),
            )
            fused.meta["val"] = (add_node.meta.get("val"), bwd_val[1])
            dx_total_get = graph.call_function(operator.getitem, (fused, 0))
            dx_total_get.meta.update(add_node.meta)
            dw_get = graph.call_function(operator.getitem, (fused, 1))
            dw_get.meta["val"] = bwd_val[1]

        add_node.replace_all_uses_with(dx_total_get)
        graph.erase_node(add_node)
        graph.erase_node(dx_get)
        for du in dw_users:
            du.replace_all_uses_with(dw_get)
            graph.erase_node(du)
        graph.erase_node(bwd_node)
        changed = True
    return changed


def fuse_sdpa_backward_qkv_cat(graph: Graph) -> bool:
    """Collapse ``sdpa_backward -> 3×(transpose+reshape) -> cat(-1)`` into zero-copy ``sdpa_backward_qkv``.

    When Q, K, V came from a fused ``[B, S, 3*D]`` projection, FlashAttention
    backward writes ``dQ/dK/dV`` directly into one contiguous ``[B, S, 3, H, D]``
    allocation, so ``cat([dQ, dK, dV], -1)`` becomes a 0-cost ``as_strided`` view
    instead of a 96 MB/layer Triton copy kernel.
    """

    if _region_input_device != "cuda":
        return False
    from ..op_lowerings import _row_kernels_loadable
    if not _row_kernels_loadable():
        return False
    from ..codegen.cutedsl.kernels import _extern

    changed = False
    for cat_node in list(graph.nodes):
        if (
            cat_node.op != "call_function"
            or cat_node.target is not tp_ops.cat.default
            or len(cat_node.args) < 2
        ):
            continue
        tensors = cat_node.args[0]
        dim = cat_node.args[1]
        if (
            not isinstance(tensors, (list, tuple))
            or len(tensors) != 3
            or dim not in (-1, 2)
        ):
            continue
        cat_val = cat_node.meta.get("val")
        cat_shape = _static_positive_shape(cat_val)
        if cat_shape is None or len(cat_shape) != 3:
            continue

        # Each branch must be reshape/view(transpose(getitem(sdpa_bwd, idx), 1, 2), [B, S, HD]).
        sdpa_bwd = None
        branches = []
        valid = True
        for expected_idx, item in enumerate(tensors):
            if (
                not isinstance(item, Node)
                or item.op != "call_function"
                or item.target not in (tp_ops.reshape.default, tp_ops.view.default)
                or len(item.users) != 1
                or not item.args
                or not isinstance(item.args[0], Node)
            ):
                valid = False
                break
            tr = item.args[0]
            if (
                tr.op != "call_function"
                or tr.target is not tp_ops.transpose.default
                or len(tr.args) < 3
                or {tr.args[1], tr.args[2]} != {1, 2}
                or len(tr.users) != 1
                or not isinstance(tr.args[0], Node)
            ):
                valid = False
                break
            gi = tr.args[0]
            if (
                gi.op != "call_function"
                or gi.target is not operator.getitem
                or len(gi.args) < 2
                or gi.args[1] != expected_idx
                or len(gi.users) != 1
                or not isinstance(gi.args[0], Node)
            ):
                valid = False
                break
            src = gi.args[0]
            if (
                src.op != "call_function"
                or src.target is not tp_ops._scaled_dot_product_attention_backward_with_lse.default
                or len(src.args) < 8
            ):
                valid = False
                break
            if sdpa_bwd is None:
                sdpa_bwd = src
            elif sdpa_bwd is not src:
                valid = False
                break
            branches.append((item, tr, gi))
        if not valid or sdpa_bwd is None:
            continue
        if len(sdpa_bwd.users) != 3:
            continue
        if get_mutation_region_id(graph, sdpa_bwd) != get_mutation_region_id(
            graph, cat_node
        ):
            continue
        grad_out, q, k, v, out, lse, is_causal, impl = sdpa_bwd.args[:8]
        q_val = q.meta.get("val") if isinstance(q, Node) else None
        k_val = k.meta.get("val") if isinstance(k, Node) else None
        v_val = v.meta.get("val") if isinstance(v, Node) else None
        q_shape = _static_positive_shape(q_val)
        k_shape = _static_positive_shape(k_val)
        v_shape = _static_positive_shape(v_val)
        if (
            q_shape is None
            or len(q_shape) != 4
            or k_shape != q_shape
            or v_shape != q_shape
            or q_shape[2] <= 1
        ):
            continue
        b, h, s, d = q_shape
        hd = h * d
        if cat_shape != (b, s, 3 * hd):
            continue
        # Only fuse when Q/K/V have the fused-QKV row stride (3*H*D) so
        # FlashAttention backward triggers its single-buffer dQKV allocation.
        try:
            q_st = tuple(int(x) for x in q_val.stride())
            k_st = tuple(int(x) for x in k_val.stride())
            v_st = tuple(int(x) for x in v_val.stride())
        except Exception:
            continue
        if not (
            q_st[1] == d and k_st[1] == d and v_st[1] == d
            and q_st[2] == 3 * hd and k_st[2] == 3 * hd and v_st[2] == 3 * hd
        ):
            continue

        with graph.inserting_before(cat_node):
            fused = graph.call_function(
                _extern.sdpa_backward_qkv,
                (grad_out, q, k, v, out, lse, is_causal, impl),
            )
            fused.meta.update(cat_node.meta)
        cat_node.replace_all_uses_with(fused)
        graph.erase_node(cat_node)
        for item, tr, gi in branches:
            graph.erase_node(item)
            graph.erase_node(tr)
            graph.erase_node(gi)
        graph.erase_node(sdpa_bwd)
        changed = True
    return changed


def fuse_residual_rms_norm(graph: Graph) -> bool:
    """Fuse ``res = a + b; out, rstd = _fused_rms_norm(res, [D], w, eps)``.

    Replaces the two launches with a single CuTeDSL ``add_rms_norm`` call that
    writes ``res``, ``out`` and ``rstd`` from one register-resident pass over
    ``a`` and ``b``.  Remaining users of ``res`` (skip connections, backward
    saved tensors) read slot 0 of the fused tuple.
    """

    if _region_input_device != "cuda":
        return False
    from ..op_lowerings import _row_kernels_loadable
    if not _row_kernels_loadable():
        return False
    from ..codegen.cutedsl.kernels import _extern

    supported_dtypes = {tp.float16, tp.bfloat16, tp.float32}
    changed = False
    for rms_node in list(graph.nodes):
        if (
            rms_node.op != "call_function"
            or rms_node.target is not tp_ops._fused_rms_norm.default
            or len(rms_node.args) < 4
        ):
            continue
        add_node, normalized_shape, weight_node, eps = rms_node.args[:4]
        if (
            not isinstance(add_node, Node)
            or add_node.op != "call_function"
            or add_node.target is not tp_ops.add.Tensor
            or len(add_node.args) < 2
            or weight_node is None
            or not isinstance(eps, (int, float))
        ):
            continue
        alpha = add_node.kwargs.get("alpha", 1)
        if alpha != 1:
            continue
        a_node, b_node = add_node.args[0], add_node.args[1]
        if not isinstance(a_node, Node) or not isinstance(b_node, Node):
            continue
        if get_mutation_region_id(graph, add_node) != get_mutation_region_id(
            graph, rms_node
        ):
            continue
        a_val = a_node.meta.get("val")
        b_val = b_node.meta.get("val")
        w_val = weight_node.meta.get("val") if isinstance(weight_node, Node) else None
        rms_val = rms_node.meta.get("val")
        add_val = add_node.meta.get("val")
        if (
            a_val is None
            or b_val is None
            or w_val is None
            or add_val is None
            or not isinstance(rms_val, (tuple, list))
            or len(rms_val) != 2
        ):
            continue
        if (
            a_val.dtype not in supported_dtypes
            or b_val.dtype not in supported_dtypes
            or w_val.dtype not in supported_dtypes
        ):
            continue
        # Homogeneous dtype (fp32/fp16/bf16) OR mixed-precision AMP residual
        # add (fp32 residual + bf16/fp16 branch -> fp32 RMSNorm).
        if a_val.dtype == b_val.dtype == w_val.dtype == add_val.dtype:
            pass
        elif (
            add_val.dtype == tp.float32
            and w_val.dtype == tp.float32
            and a_val.dtype == tp.float32
            and b_val.dtype in (tp.float16, tp.bfloat16)
        ):
            pass
        elif (
            add_val.dtype == tp.float32
            and w_val.dtype == tp.float32
            and b_val.dtype == tp.float32
            and a_val.dtype in (tp.float16, tp.bfloat16)
        ):
            a_node, b_node = b_node, a_node
            a_val, b_val = b_val, a_val
        else:
            continue
        try:
            a_shape = tuple(int(s) for s in a_val.shape)
            b_shape = tuple(int(s) for s in b_val.shape)
            norm_shape = tuple(int(s) for s in normalized_shape)
            w_shape = tuple(int(s) for s in w_val.shape)
        except Exception:
            continue
        if not a_shape or a_shape != b_shape or len(norm_shape) != 1:
            continue
        if a_shape[-1] != norm_shape[0] or a_shape[-1] <= 0 or w_shape != norm_shape:
            continue
        # Ensure every user of rms_node is a plain getitem(0/1) so rewriting
        # its outputs preserves all downstream consumers cleanly.
        rms_users = list(rms_node.users)
        if any(
            u.op != "call_function"
            or u.target is not operator.getitem
            or len(u.args) < 2
            or u.args[1] not in (0, 1)
            for u in rms_users
        ):
            continue
        # Place the fused call at rms_node only if all other users of add_node
        # appear after rms_node in topological order.
        rms_seen = False
        add_used_before_rms = False
        for n in graph.nodes:
            if n is rms_node:
                rms_seen = True
                continue
            if not rms_seen and n in add_node.users:
                add_used_before_rms = True
                break
        if add_used_before_rms:
            continue

        add_val = add_node.meta.get("val")
        with graph.inserting_before(rms_node):
            fused = graph.call_function(
                _extern.add_rms_norm, (a_node, b_node, weight_node, float(eps))
            )
            fused.meta["val"] = (add_val, rms_val[0], rms_val[1])
            res_get = graph.call_function(operator.getitem, (fused, 0))
            res_get.meta["val"] = add_val
            out_get = graph.call_function(operator.getitem, (fused, 1))
            out_get.meta["val"] = rms_val[0]
            rstd_get = graph.call_function(operator.getitem, (fused, 2))
            rstd_get.meta["val"] = rms_val[1]

        for u in rms_users:
            u.replace_all_uses_with(out_get if u.args[1] == 0 else rstd_get)
            graph.erase_node(u)
        graph.erase_node(rms_node)
        add_node.replace_all_uses_with(res_get)
        graph.erase_node(add_node)
        changed = True
    return changed


def _cast_target_dtype(node: Node, src_val: Any) -> Any:
    """Return the destination dtype if ``node`` is a pure same-device dtype cast."""

    if node.op != "call_function" or not node.args:
        return None
    target = node.target
    dst_val = node.meta.get("val")
    if dst_val is None or src_val is None:
        return None
    src_dev = getattr(src_val, "device", None)
    dst_dev = getattr(dst_val, "device", None)
    if src_dev is not None and dst_dev is not None and src_dev != dst_dev:
        return None
    if target is tp_ops.to.dtype:
        # to.dtype(self, dtype, non_blocking=False, copy=False, memory_format=None)
        if len(node.args) >= 5 and node.args[4] is not None:
            return None
        if node.kwargs.get("memory_format") is not None:
            return None
        return dst_val.dtype
    if target is tp_ops._to_copy.default:
        if node.kwargs.get("device") is not None or node.kwargs.get("layout") is not None:
            return None
        if node.kwargs.get("memory_format") is not None:
            return None
        return dst_val.dtype
    if target is tp.ops.prims.convert_element_type.default:
        return dst_val.dtype
    return None


def fuse_rms_norm_output_cast(graph: Graph) -> bool:
    """Fold downstream fp32 -> bf16/fp16 casts into CuTeDSL RMSNorm forward kernels.

    When every consumer of the normalized output of ``_extern.add_rms_norm`` or
    ``tp._fused_rms_norm`` casts it to the same lower-precision floating dtype
    on the same device, pass ``out_dtype`` directly to the row kernel so it
    stores the narrowed output in one pass without allocating or writing an
    intermediate float32 tensor.
    """

    if _region_input_device != "cuda":
        return False
    from ..op_lowerings import _row_kernels_loadable
    if not _row_kernels_loadable():
        return False
    from ..codegen.cutedsl.kernels import _extern

    narrow_dtypes = {tp.bfloat16, tp.float16}
    output_node = next(iter(reversed(graph.nodes)), None)
    graph_outputs: set[Node] = set()
    if output_node is not None and output_node.op == "output":
        out_arg = output_node.args[0] if output_node.args else ()
        if isinstance(out_arg, (tuple, list)):
            graph_outputs = {x for x in out_arg if isinstance(x, Node)}
        elif isinstance(out_arg, Node):
            graph_outputs = {out_arg}

    changed = False
    for node in list(graph.nodes):
        if node.op != "call_function":
            continue
        is_add_rms = node.target is _extern.add_rms_norm and len(node.args) == 4
        is_plain_rms = (
            node.target is tp_ops._fused_rms_norm.default and len(node.args) >= 4
        )
        if not (is_add_rms or is_plain_rms):
            continue

        out_slot = 1 if is_add_rms else 0
        rstd_slot = 2 if is_add_rms else 1
        out_gets = [
            u for u in node.users
            if u.op == "call_function"
            and u.target is operator.getitem
            and len(u.args) >= 2
            and u.args[1] == out_slot
        ]
        if len(out_gets) != 1:
            continue
        out_get = out_gets[0]
        if out_get in graph_outputs or not out_get.users:
            continue
        out_val = out_get.meta.get("val")
        if out_val is None or getattr(out_val, "dtype", None) != tp.float32:
            continue

        cast_users = list(out_get.users)
        dst_dtypes = {_cast_target_dtype(u, out_val) for u in cast_users}
        if len(dst_dtypes) != 1:
            continue
        dst_dtype = next(iter(dst_dtypes))
        if dst_dtype not in narrow_dtypes:
            continue
        # Merging multiple distinct graph outputs into one buffer would alias them.
        if sum(1 for u in cast_users if u in graph_outputs) > 1:
            continue
        if any(
            get_mutation_region_id(graph, node) != get_mutation_region_id(graph, u)
            for u in cast_users
        ):
            continue

        cast_meta_val = cast_users[0].meta.get("val")
        if is_add_rms:
            a_node, b_node, weight_node, eps = node.args
            a_val = a_node.meta.get("val") if isinstance(a_node, Node) else None
            w_val = weight_node.meta.get("val") if isinstance(weight_node, Node) else None
            if (
                a_val is None
                or w_val is None
                or a_val.dtype != tp.float32
                or w_val.dtype != tp.float32
            ):
                continue
            node.args = (a_node, b_node, weight_node, eps, dst_dtype)
            cur_val = node.meta.get("val")
            if isinstance(cur_val, (tuple, list)) and len(cur_val) == 3:
                node.meta["val"] = (cur_val[0], cast_meta_val, cur_val[2])
            out_get.meta["val"] = cast_meta_val
            for u in cast_users:
                u.replace_all_uses_with(out_get)
                graph.erase_node(u)
            changed = True
        else:
            x_node, normalized_shape, weight_node, eps = node.args[:4]
            if (
                not isinstance(x_node, Node)
                or not isinstance(weight_node, Node)
                or not isinstance(eps, (int, float))
            ):
                continue
            x_val = x_node.meta.get("val")
            w_val = weight_node.meta.get("val")
            rms_val = node.meta.get("val")
            if (
                x_val is None
                or w_val is None
                or x_val.dtype != tp.float32
                or w_val.dtype != tp.float32
                or not isinstance(rms_val, (tuple, list))
                or len(rms_val) != 2
            ):
                continue
            try:
                x_shape = tuple(int(s) for s in x_val.shape)
                norm_shape = tuple(int(s) for s in normalized_shape)
                w_shape = tuple(int(s) for s in w_val.shape)
            except Exception:
                continue
            if not x_shape or len(norm_shape) != 1 or x_shape[-1] != norm_shape[0] or w_shape != norm_shape:
                continue
            rms_users = list(node.users)
            if any(
                u.op != "call_function"
                or u.target is not operator.getitem
                or len(u.args) < 2
                or u.args[1] not in (0, 1)
                for u in rms_users
            ):
                continue
            with graph.inserting_before(node):
                fused = graph.call_function(
                    _extern.rms_norm, (x_node, weight_node, float(eps), dst_dtype)
                )
                fused.meta["val"] = (cast_meta_val, rms_val[1])
                new_out = graph.call_function(operator.getitem, (fused, 0))
                new_out.meta["val"] = cast_meta_val
                new_rstd = graph.call_function(operator.getitem, (fused, 1))
                new_rstd.meta["val"] = rms_val[1]
            for u in cast_users:
                u.replace_all_uses_with(new_out)
                graph.erase_node(u)
            for u in rms_users:
                u.replace_all_uses_with(new_out if u.args[1] == 0 else new_rstd)
                graph.erase_node(u)
            graph.erase_node(node)
            changed = True
    return changed


_POST_GRAD_CSE_SKIP = frozenset({
    "dropout", "_fused_dropout", "_standard_gamma", "bernoulli",
    "multinomial", "native_dropout", "normal", "poisson", "binomial",
    "rrelu", "rand_like", "rand", "randint", "randn", "randperm",
    "uniform", "empty", "empty_like", "empty_strided", "new_empty",
    "new_empty_strided", "record_stream",
})


_INPLACE_NORM_NAMES = frozenset(
    {
        "batch_norm",
        "batch_norm_training_with_stats",
        "native_batch_norm",
        "_native_batch_norm_legit",
        "instance_norm",
    }
)


_VIEW_PROPAGATION_OPS = frozenset(
    {
        "view",
        "reshape",
        "_unsafe_view",
        "slice",
        "select",
        "narrow",
        "as_strided",
        "transpose",
        "permute",
        "t",
        "movedim",
        "moveaxis",
        "swapaxes",
        "swapdims",
        "squeeze",
        "unsqueeze",
        "unflatten",
        "flatten",
        "expand",
        "diagonal",
        "detach",
        "alias",
        "chunk",
        "split",
        "split_with_sizes",
        "tensor_split",
        "unbind",
        "getitem",
    }
)


def _node_mutated_by_schema(user: Node, target_node: Node) -> bool:
    schema = getattr(user.target, "_schema", None)
    arguments = getattr(schema, "arguments", None)
    if not arguments or not getattr(schema, "is_mutable", False):
        return False
    for position, argument in enumerate(arguments):
        alias = getattr(argument, "alias_info", None)
        if alias is None or not getattr(alias, "is_write", False):
            continue
        val = (
            user.args[position]
            if position < len(user.args)
            else user.kwargs.get(argument.name)
        )
        items = val if isinstance(val, (list, tuple)) else (val,)
        if target_node in items:
            return True
    return False


def _has_mutating_user(node: Node, _depth: int = 0) -> bool:
    if _depth > 6:
        return True
    from ..pattern_matcher import is_mutation_op

    for u in node.users:
        if u.op == "output":
            continue
        if u.op != "call_function":
            return True
        if is_mutation_op(u) or _node_mutated_by_schema(u, node):
            return True
        if u.kwargs.get("out") is node:
            return True
        tags = getattr(u.target, "tags", None)
        if tags and "maybe_aliasing_or_mutating" in tags:
            return True
        op_name = str(
            getattr(u.target, "_opname", None) or getattr(u.target, "__name__", "")
        ).split(".", 1)[0]
        if (
            op_name.endswith("_")
            or op_name.startswith("copy_")
            or op_name in _INPLACE_NORM_NAMES
        ):
            return True
        if op_name in _VIEW_PROPAGATION_OPS and _has_mutating_user(u, _depth + 1):
            return True
    return False


def canonicalize_fill_to_full(graph: Graph) -> bool:
    """Rewrite static ``fill.Scalar(x, v)``, ``zeros_like(x)``, and ``ones_like(x)`` into ``full``.

    These ops ignore ``x``'s contents and only read its metadata; rewriting
    to ``full`` lets dead ``empty`` allocations be eliminated and allows CSE
    to deduplicate repeated constant tensors (such as scalar constants and
    read-only zero-initialized buffers).
    """

    changed = False
    for node in list(graph.nodes):
        if node.op != "call_function":
            continue
        if node.target is tp_ops.fill.Scalar:
            if len(node.args) < 2 or node.kwargs:
                continue
            fill_val = node.args[1]
            if not isinstance(fill_val, (int, float, bool)):
                continue
            is_like = False
        elif node.target in (tp_ops.zeros_like.default, tp_ops.ones_like.default):
            if len(node.args) < 1 or _has_mutating_user(node):
                continue
            fill_val = 0 if node.target is tp_ops.zeros_like.default else 1
            is_like = True
        else:
            continue
        val = node.meta.get("val")
        if val is None or not hasattr(val, "shape"):
            continue
        try:
            shape = [int(s) for s in val.shape]
        except Exception:
            continue
        if any(s < 0 for s in shape):
            continue
        if is_like and not _is_contiguous_val(val, tuple(shape)):
            continue
        src_node = node.args[0]
        dev = getattr(val, "device", None)
        if dev is None or str(getattr(dev, "type", dev)) == "meta":
            dev = tp.device(_region_input_device) if _region_input_device else None
        if dev is None:
            continue
        with graph.inserting_before(node):
            full_node = graph.call_function(
                tp_ops.full.default,
                (shape, fill_val),
                {"dtype": val.dtype, "device": dev},
            )
            full_node.meta.update(node.meta)
        node.replace_all_uses_with(full_node)
        graph.erase_node(node)
        if (
            isinstance(src_node, Node)
            and src_node.op == "call_function"
            and src_node.target in (tp_ops.empty.default, tp_ops.empty_strided.default)
            and not src_node.users
        ):
            graph.erase_node(src_node)
        changed = True
    return changed


def cse_constant_full(graph: Graph) -> bool:
    """Deduplicate pure non-mutated ``full.default`` constant nodes in a graph."""

    import math
    import struct

    output_node = next(iter(reversed(graph.nodes)), None)
    output_nodes: set[Node] = set()
    output_storages: set[Any] = set()
    if output_node is not None and output_node.op == "output":
        out_arg = output_node.args[0] if output_node.args else ()
        outs = out_arg if isinstance(out_arg, (tuple, list)) else (out_arg,)
        for out in outs:
            if isinstance(out, Node):
                output_nodes.add(out)
                st = get_node_storage(out)
                if st is not None:
                    output_storages.add(st)

    seen: dict[Any, Node] = {}
    changed = False
    for node in list(graph.nodes):
        if (
            node.op != "call_function"
            or node.target is not tp_ops.full.default
            or node in output_nodes
        ):
            continue
        st = get_node_storage(node)
        if st is not None and st in output_storages:
            continue
        val = node.meta.get("val")
        if val is None or not hasattr(val, "shape"):
            continue
        try:
            shape = tuple(int(s) for s in val.shape)
        except Exception:
            continue
        fill_val = node.args[1] if len(node.args) > 1 else None
        if isinstance(fill_val, bool):
            val_key: Any = ("bool", fill_val)
        elif isinstance(fill_val, int):
            val_key = ("int", fill_val)
        elif type(fill_val) is float:
            if math.isnan(fill_val):
                continue
            val_key = ("float", struct.pack(">d", fill_val))
        else:
            continue
        if _has_mutating_user(node):
            continue
        dev = getattr(val, "device", None)
        key = (
            shape,
            val_key,
            val.dtype,
            str(dev) if dev is not None else None,
            bool(node.meta.get("partitioner_tag") == "is_backward"),
        )
        prev = seen.get(key)
        if prev is None:
            seen[key] = node
        else:
            node.replace_all_uses_with(prev)
            graph.erase_node(node)
            changed = True
    return changed


def _post_grad_cse(graph: Graph) -> bool:
    """Eliminate duplicate pure ops introduced by post-grad canonicalizations."""

    import math
    import struct

    output_node = next(iter(reversed(graph.nodes)), None)
    output_nodes: set[Node] = set()
    output_storages: set[Any] = set()
    if output_node is not None and output_node.op == "output":
        out_arg = output_node.args[0] if output_node.args else ()
        outs = out_arg if isinstance(out_arg, (tuple, list)) else (out_arg,)
        for out in outs:
            if isinstance(out, Node):
                output_nodes.add(out)
                st = get_node_storage(out)
                if st is not None:
                    output_storages.add(st)

    def _norm(val):
        if isinstance(val, Node):
            return True, ("node", id(val))
        if val is None or isinstance(val, (bool, int, str, bytes)):
            return True, (type(val), val)
        if type(val) is float:
            if math.isnan(val):
                return False, None
            return True, ("float", struct.pack(">d", val))
        if isinstance(val, (tuple, list)):
            out = []
            for item in val:
                ok, k = _norm(item)
                if not ok:
                    return False, None
                out.append(k)
            return True, (type(val), tuple(out))
        if isinstance(val, dict):
            out = []
            for k, v in val.items():
                ok1, nk = _norm(k)
                ok2, nv = _norm(v)
                if not (ok1 and ok2):
                    return False, None
                out.append((nk, nv))
            return True, ("dict", tuple(out))
        try:
            hash(val)
        except TypeError:
            return False, None
        return True, (type(val), val)

    seen: dict[Any, Node] = {}
    changed = False
    for node in list(graph.nodes):
        if node.op in ("placeholder", "get_attr", "output") or node in output_nodes:
            continue
        if node.is_impure():
            continue
        if _has_mutating_user(node):
            continue
        name = getattr(node.target, "_opname", None) or getattr(node.target, "__name__", None)
        if name in _POST_GRAD_CSE_SKIP:
            continue
        st = get_node_storage(node)
        if st is not None and st in output_storages:
            continue
        val = node.meta.get("val")
        free_syms = getattr(val, "free_symbols", None) if val is not None else None
        if free_syms and any(str(s).startswith("u") for s in free_syms):
            continue
        ok_a, ka = _norm(node.args)
        if not ok_a:
            continue
        ok_k, kk = _norm(node.kwargs)
        if not ok_k:
            continue
        region = get_mutation_region_id(graph, node)
        if node.target is tp_ops.full.default:
            # Pure constant-fill tensors with no in-place mutations are invariant
            # across mutation regions, allowing identical scalar/constant fills
            # to deduplicate across in-place ops such as BatchNorm stat updates.
            if not _has_mutating_user(node):
                region = -1
        key = (node.op, node.target, ka, kk, region)
        prev = seen.get(key)
        if prev is not None:
            node.replace_all_uses_with(prev)
            graph.erase_node(node)
            changed = True
            continue
        seen[key] = node
    return changed


def _is_zero_init_buffer(node: Node) -> bool:
    if node.op != "call_function":
        return False
    tgt = node.target
    if tgt in (tp_ops.zeros.default, tp_ops.zeros_like.default, tp_ops.new_zeros.default):
        return True
    if tgt is tp_ops.full.default and len(node.args) > 1 and node.args[1] == 0:
        return True
    if tgt is tp_ops.clone.default and node.args and isinstance(node.args[0], Node):
        return _is_zero_init_buffer(node.args[0])
    return False


def _single_accum_index_put_user(buf: Node, add_node: Node) -> Node | None:
    if len(buf.users) != 2 or add_node not in buf.users:
        return None
    other = next((u for u in buf.users if u is not add_node), None)
    if other is None or other.op != "call_function" or other.users:
        return None
    tgt = other.target
    if tgt is tp_ops._index_put_impl_.default:
        if len(other.args) >= 4 and other.args[0] is buf and other.args[3] is True:
            return other
    elif tgt is tp_ops.index_put_.default:
        acc = other.args[3] if len(other.args) >= 4 else other.kwargs.get("accumulate", False)
        if len(other.args) >= 3 and other.args[0] is buf and acc is True:
            return other
    return None


def fuse_paired_index_put_accumulate(graph: Graph) -> bool:
    """Fold ``add(index_put_(zeros1, i1, v1, acc=True), index_put_(zeros2, i2, v2, acc=True))``
    into two sequential accumulations onto ``zeros1``, eliminating the second
    zero-fill kernel, buffer allocation, and final elementwise add.
    """

    changed = False
    while True:
        pos = {n: i for i, n in enumerate(graph.nodes)}
        round_changed = False
        for node in list(graph.nodes):
            if node.op != "call_function" or node.target is not tp_ops.add.Tensor:
                continue
            alpha = node.kwargs.get("alpha", 1)
            if alpha != 1 or len(node.args) < 2:
                continue
            lhs, rhs = node.args[0], node.args[1]
            if (
                not isinstance(lhs, Node)
                or not isinstance(rhs, Node)
                or lhs is rhs
                or not same_meta(lhs, rhs)
                or not _is_zero_init_buffer(lhs)
                or not _is_zero_init_buffer(rhs)
            ):
                continue
            m1 = _single_accum_index_put_user(lhs, node)
            m2 = _single_accum_index_put_user(rhs, node)
            if m1 is None or m2 is None:
                continue
            p_add = pos[node]
            if pos[m1] >= p_add or pos[m2] >= p_add:
                continue
            # Keep the buffer whose mutation runs earlier so it dominates the
            # second mutation without reordering any value inputs.
            if pos[m1] > pos[m2]:
                lhs, rhs = rhs, lhs
                m1, m2 = m2, m1
            if pos[lhs] >= pos[m2]:
                continue
            m2.args = (lhs,) + m2.args[1:]
            node.replace_all_uses_with(lhs)
            graph.erase_node(node)
            if not rhs.users:
                graph.erase_node(rhs)
            round_changed = True
            changed = True
            break
        if not round_changed:
            break
    return changed


def post_grad_passes(
    gm, is_inference: bool, input_device=None, *, dynamic_shapes: bool = False
) -> None:
    """Rewrite a graph whose operations are settled and functional.

    Run once on the forward graph and once on the backward graph.  Every step
    preserves what the program computes; only the way it is written changes,
    so the caller is handed the same results through fewer and cheaper
    operations.

    The rewritten graph is left ready to be read; regenerating the module's
    own code is the business of whoever runs it, and the artifact this region
    is lowered into reads the graph rather than calling it.
    """

    from ..custom_graph_pass import get_custom_graph_passes
    from .group_batch_fusion import group_batch_fusion_passes
    from .joint_graph import lazy_init

    # Registration is shared with the joint-graph rewrites: one table per
    # family, filled once however either side reaches it first.
    lazy_init(input_device)
    # The values the patterns match against are stand-ins on the meta device;
    # decisions that depend on where kernels would run read this instead.
    global _region_input_device
    if input_device is not None:
        _region_input_device = str(getattr(input_device, "type", input_device))
    elif _region_input_device is None:
        _region_input_device = "cuda" if tp.cuda.is_available() else "cpu"
    graph = gm.graph

    if config.dce:
        # What nothing reads costs a kernel and is not part of the result.
        graph.eliminate_dead_code()

    if config.reorder_for_locality and (
        is_inference or config.reorder_for_locality_in_training
    ):
        reorder_for_locality(graph)

    for custom_pass in get_custom_graph_passes(config.post_grad_custom_pre_pass):
        custom_pass(graph)

    # A span the profiler was told about marks work that this region no longer
    # keeps apart, so it is dropped before anything looks for a fusion.
    remove_profiler_ops(graph)

    if config.pattern_matcher:
        # Producers of the same kind next to each other are grouped so that
        # the batch they form is one call rather than several.
        group_batch_fusion_passes(graph, pre_grad=False)
        # Operations whose result is their input, or which cancel out, cost a
        # kernel each until they are gone.
        remove_noop_ops(graph)
        # A promise about a value says nothing about the computation, so it
        # must not stand between a producer and the rewrites that want to
        # move it.
        remove_assert_ops(graph)
        # On pre-Hopper CUDA GPUs without native FP8 tensor cores, lower
        # per-tensor _scaled_mm to Triton dequant + cuBLAS mm before CSE and
        # pattern passes so layout repacks drop and epilogues fuse.
        decompose_fp8_scaled_mm_pre_hopper(graph)
        # Canonicalize 2D and contiguous N-D×2D matmuls/linears to mm/addmm so
        # downstream addmm epilogue fusions and direct extern_kernels.mm fire.
        # Under dynamic shapes these passes must not bake static sample reshapes.
        if not dynamic_shapes:
            canonicalize_linear_to_mm(graph)
            canonicalize_matmul_to_mm(graph)
        # The product's add is pointwise; the fusion wants to see it as one.
        for patterns in pass_patterns:
            patterns.apply(graph)
        # Collapse residual add + RMSNorm (fwd), downstream output casts, and
        # RMSNorm bwd + residual grad add into single-pass CuTeDSL kernels on CUDA.
        # Under dynamic shapes (mode="default", no CUDAGraph), Triton fuses
        # RMSNorm directly with residual adds and casts without extern overhead.
        if not dynamic_shapes:
            fuse_residual_rms_norm(graph)
            fuse_rms_norm_output_cast(graph)
            fuse_add_rms_norm_backward(graph)
        fuse_sdpa_backward_qkv_cat(graph)
        if is_inference:
            from .joint_graph import (
                decompose_fp32_sdpa_joint,
                fuse_cross_entropy_joint,
            )
            fuse_cross_entropy_joint(graph, _region_input_device)
            decompose_fp32_sdpa_joint(graph, _region_input_device)
        # Fold remaining 3D+ residual/gradient adds into cuBLAS addmm epilogue.
        if not dynamic_shapes:
            fuse_nd_addmm(graph)
        # One name for one shape change: readers behind the fusions and the
        # serialized form both want reshape, not view.
        view_to_reshape(graph)
        # Canonicalize fill.Scalar(empty, v) -> full(shape, v) before CSE so
        # dead empty allocs vanish and identical constant fills deduplicate.
        canonicalize_fill_to_full(graph)
        # Deduplicate pure reshape/view/cast/full ops exposed by canonicalization.
        _post_grad_cse(graph)
        # Fuse paired zero-buffer scatter-add backward accumulations.
        fuse_paired_index_put_accumulate(graph)
        # The rewrites a program asks for by name are registered on first use,
        # so a program that asks for none pays nothing for them.
        requested = config.post_grad_fusion_options
        if requested:
            from ..utils import OPTIMUS_EXCLUDE_POST_GRAD
            from .group_batch_fusion import POST_GRAD_FUSIONS
            from .split_cat import POST_GRAD_PATTERNS

            for pass_name in requested:
                # The batch fusions are not pattern tables and are applied above.
                if (
                    pass_name in POST_GRAD_FUSIONS
                    or pass_name in OPTIMUS_EXCLUDE_POST_GRAD
                ):
                    continue
                patterns = POST_GRAD_PATTERNS.get(pass_name)
                if patterns is None:
                    raise RuntimeError(
                        f"unknown post-grad pattern pass {pass_name!r}"
                    )
                patterns.apply(graph)

    for custom_pass in get_custom_graph_passes(config.post_grad_custom_post_pass):
        custom_pass(graph)

