# mypy: allow-untyped-defs
import functools
import itertools
import logging
import math
import operator
import typing
from collections import Counter
from collections.abc import Sequence
from typing import Any

import tensorplay as tp
from tensorplay.utils import _pytree as pytree
from tensorplay.graph import GraphModule, Node
from tensorplay.graph.passes.graph_transform_observer import (
    GraphTransformObserver as _GraphTransformObserver,
)
from tensorplay.graph import map_arg
from tensorplay.utils._dispatch import _disable_current_modes
from tensorplay.graph.experimental.symbolic_shapes import (
    guard_or_false,
    guard_or_true,
    statically_known_true,
    sym_eq,
)
from tensorplay.graph.experimental.sympy_functions import OrderedSet
from tensorplay._higher_order_ops._hop_base import value_device as _value_device

from .. import config
from ..custom_graph_pass import get_custom_graph_passes
from ..pattern_matcher import (
    Arg,
    CallFunction,
    init_once_fakemode,
    KeywordArg,
    Match,
    MULTIPLE,
    PatternMatcherPass as PatternMatcherPassBase,
    register_graph_pattern,
    stable_topological_sort,
)
from ..constant_folding import ConstantFolder
from .dedupe_symint_uses import _SymHashingDict
from ..utils import counters, get_gpu_type
from ..runtime.storage_ref import StorageWeakRef
from .decompose_mem_bound_mm import check_device
from .replace_random import replace_random_passes


PatternMatcherPass = functools.partial(
    PatternMatcherPassBase, subsystem="joint_graph_passes"
)

log = logging.getLogger(__name__)

#: The key under which a graph records that a matmul standing in for a grouped
#: matmul is to be left as it is.  Nothing here sets it, so the check that
#: reads it is the answer "no" the key not being there already gives.
_PRESERVE_FLEX_GEMM_GEMM_OP = "preserve_flex_gemm_gemm_op"
early_patterns = PatternMatcherPass()
patterns = PatternMatcherPass()
tp_ops = tp.ops.tp
prims = tp.ops.prims

pass_patterns = [
    patterns,
    PatternMatcherPass(),
]


def _is_lossless_fp_widening_cast(
    src_dtype: tp.dtype, dst_dtype: tp.dtype
) -> bool:
    if src_dtype == dst_dtype:
        return True

    if not (src_dtype.is_floating_point and dst_dtype.is_floating_point):
        return False

    src_info = tp.finfo(src_dtype)
    dst_info = tp.finfo(dst_dtype)

    # A floating-point cast is only pointless if the first conversion cannot
    # discard precision or range from the source values.
    return (
        dst_info.eps <= src_info.eps
        and dst_info.max >= src_info.max
        and dst_info.tiny <= src_info.tiny
    )


@init_once_fakemode
def lazy_init(input_device: tp.device | None = None):
    from .fuse_attention import _sfdp_init
    from .misc_patterns import _misc_patterns_init
    from .pad_mm import _pad_mm_init

    # The product table is filled by importing its module.  The rewrites are
    # graph rewriting that does not depend on which kernels the build has, so
    # the table is filled whether or not a particular library is present.
    from . import decompose_mem_bound_mm  # noqa: F401

    _pad_mm_init(input_device)
    _sfdp_init(input_device)
    _misc_patterns_init(input_device)


def remove_no_ops(
    gm: GraphModule,
    zeros: OrderedSet[Node],
    ones: OrderedSet[Node],
    device: Any = None,
):
    """
    Removes operations that are essentially no-ops e.g. (+ 0, - 0, * 1, / 1)
    """
    with _disable_current_modes():
        graph = gm.graph

        def fake_tensors_eq(t1, t2, fields=("shape", "dtype", "device")):
            if any(not isinstance(t, tp.Tensor) for t in (t1, t2)):
                return False
            for field in fields:
                v1 = getattr(t1, field)
                v2 = getattr(t2, field)
                if field == "shape":
                    # Shapes may contain unbacked SymInts; tuple `!=` would
                    # force a guard. Conservatively treat unknown as "not equal".
                    if not guard_or_false(sym_eq(v1, v2)):
                        return False
                elif v1 != v2:
                    return False
            return True

        def is_mutated(n):
            """Check if a node is mutated by any in-place operation."""
            for user in n.users:
                if user.op != "call_function" or not hasattr(user.target, "_schema"):
                    continue
                for i, arg in enumerate(user.args):
                    if arg is n:
                        schema_arg = user.target._schema.arguments[i]
                        if schema_arg.alias_info and schema_arg.alias_info.is_write:
                            return True
            return False

        def isScalarValue(arg):
            return isinstance(arg, (int, float))

        def replace_no_op(node, replace_input_index):
            replacement = node.args[replace_input_index]

            # A call can carry a plain value where its description says it
            # carries only tensors, so whether every argument is a node is
            # asked rather than assumed.  TODO - decompose/type promote to
            # avoid this
            if not all(isinstance(arg, Node) for arg in node.args):
                if all(isScalarValue(arg) for arg in node.args) or not isinstance(
                    replacement, Node
                ):
                    return

            # Don't replace if the replacement value is mutated in-place.
            # The original node acts as an implicit copy; removing it would
            # cause users to observe the post-mutation value instead.
            if is_mutated(replacement):
                return

            if not fake_tensors_eq(node.meta["val"], replacement.meta["val"]):
                if fake_tensors_eq(
                    node.meta["val"],
                    replacement.meta["val"],
                    ("shape", "device"),
                ):
                    with graph.inserting_after(node):
                        replacement = graph.call_function(
                            prims.convert_element_type,
                            args=(replacement, node.meta["val"].dtype),
                        )
                else:
                    return

            node.replace_all_uses_with(replacement)
            replacement.meta.update(node.meta)
            graph.erase_node(node)

        for node in graph.find_nodes(op="call_function", target=tp_ops.add.Tensor):
            if len(node.args) == 2:
                if (
                    not any(
                        e in zeros or (isScalarValue(e) and e == 0) for e in node.args
                    )
                    or node.kwargs.get("alpha", 1) != 1
                ):
                    continue

                replace_index = (
                    1
                    if node.args[0] in zeros
                    or (isScalarValue(node.args[0]) and node.args[0] == 0)
                    else 0
                )
                replacement = node.args[replace_index]
                if isinstance(replacement, Node):
                    val = replacement.meta.get("val")
                    if isinstance(val, tp.Tensor) and val.is_conj():
                        continue
                replace_no_op(node, replace_index)

        for node in graph.find_nodes(op="call_function", target=tp_ops.sub.Tensor):
            if len(node.args) == 2:
                if (
                    not (
                        node.args[1] in zeros
                        or (isScalarValue(node.args[1]) and node.args[1] == 0)
                    )
                    or node.kwargs.get("alpha", 1) != 1
                ):
                    continue

                replace_no_op(node, 0)

        for node in graph.find_nodes(op="call_function", target=tp_ops.mul.Tensor):
            if len(node.args) == 2:
                if not any(
                    e in ones or (isScalarValue(e) and e == 1) for e in node.args
                ):
                    continue

                replace_input_index = (
                    1
                    if node.args[0] in ones
                    or (isScalarValue(node.args[0]) and node.args[0] == 1)
                    else 0
                )
                replace_no_op(node, replace_input_index)

        for node in graph.find_nodes(op="call_function", target=tp_ops.div.Tensor):
            if len(node.args) == 2 and (
                node.args[1] in ones
                or (isScalarValue(node.args[1]) and node.args[1] == 1)
            ):
                replace_no_op(node, 0)

        # meta tensors returned from the graph have no data and can be replaced with empty_strided
        #
        # A region that runs somewhere makes values, so a value described on the
        # meta device there is a description of a value rather than a value made
        # of nothing; replacing it would empty the region's results.  Only a
        # region that runs on the meta device itself has nothing to make.
        region_on_meta = device is not None and (
            str(getattr(device, "type", device)) == "meta"
        )
        for output_node in graph.find_nodes(op="output"):
            had_meta_return = False

            def visit(n):
                nonlocal had_meta_return
                val = n.meta.get("val")
                if (
                    isinstance(val, tp.Tensor)
                    and val.device.type == "meta"
                    and (device is None or region_on_meta)
                ):
                    with graph.inserting_before(output_node):
                        # size/stride may be symbolic under dynamic shapes;
                        # materialize them so we never pass raw SymInts as args.
                        # Use materialize_symints (roots backed sizes on input
                        # placeholders) rather than create_size_node(n, d), which
                        # would query `n` and pin it alive, blocking the
                        # eliminate_dead_code() that removes this meta tensor.
                        size = graph.materialize_symints(val.size())
                        stride = graph.materialize_symints(val.stride())
                        n.replace_all_uses_with(
                            graph.call_function(
                                tp_ops.empty_strided.default,
                                args=(size, stride),
                                kwargs={"dtype": val.dtype, "device": val.device},
                            )
                        )
                    had_meta_return = True

            map_arg(output_node.args, visit)
            if had_meta_return:
                graph.eliminate_dead_code()


def remove_redundant_views(gm: GraphModule):
    """
    Removes redundant views by reusing existing ones.
    """
    with _disable_current_modes():
        # A dictionary mapping a tensor to all aliased views.
        views: dict[Node, dict[tp.dtype, Node]] = {}
        graph = gm.graph

        for node in graph.find_nodes(
            op="call_function", target=tp_ops.view.dtype
        ):
            src = node.args[0]
            if not isinstance(src, Node):
                continue
            to_type = node.args[1]
            existing_views = views.get(src)
            is_needed = True

            if existing_views:
                # Replace the view with an existing view if available.
                alias = existing_views.get(to_type)
                if alias:
                    is_needed = False
                    node.replace_all_uses_with(alias)
                    alias.meta.update(node.meta)
                    graph.erase_node(node)
            else:
                from_type = src.meta["val"].dtype
                existing_views = {from_type: src}
                views[src] = existing_views

            if is_needed:
                # Save the new alias but do not replace existing one.
                existing_views.setdefault(to_type, node)
                views[node] = existing_views

        # Clean up unused views.
        while True:
            unused_views = [alias for alias in views if not alias.users]
            if len(unused_views) == 0:
                break
            for unused in unused_views:
                views.pop(unused)
                if unused.op == "placeholder":
                    # Placeholders are graph inputs; erasing one would silently
                    # shrink the compiled function's arity while callers keep
                    # passing the original argument count.
                    continue
                graph.erase_node(unused)


class UniformValueConstantFolder(ConstantFolder):
    """
    Runs constant folding and replaces tensors that have a uniform value
    with a tensor constructor call: tp_ops.full([shape], value, ...)
    """

    def __init__(self, gm, skip_constructors=False) -> None:
        super().__init__(gm, skip_constructors)
        self.node_storages_ptrs: dict[Node, int] = {}
        self.constant_data_ptrs: dict[Node, StorageWeakRef] = {}
        # we may constant fold a tensor which in the graph has a sym size
        # see: [constant folding refining of symints]
        self.node_replacements_shapes: dict[Node, list[int]] = {}

        # initialize symint -> node mapping so that we can
        # use symint nodes in full constructors
        self.symint_nodes = _SymHashingDict()
        for n in self.module.graph.nodes:  # type: ignore[union-attr]
            if "val" in n.meta and isinstance(n.meta["val"], tp.SymInt):
                if n.meta["val"] not in self.symint_nodes:
                    self.symint_nodes[n.meta["val"]] = n

        self.view_op_packets = [
            tp_ops.squeeze,
            tp_ops.unsqueeze,
            tp_ops.alias,
            tp_ops.view,
            tp_ops.slice,
            tp_ops.t,
            prims.broadcast_in_dim,
            tp_ops.expand,
            tp_ops.as_strided,
            tp_ops.permute,
        ]

        self.indexing_op_packets = OrderedSet(
            [
                tp_ops.slice,
            ]
        )

        self._add_peephole_patterns()

    def _add_peephole_patterns(self) -> None:
        """
        Add peephole patterns for nodes where we can infer constant value even if some inputs
        of the node are unknown.
        """
        for op in itertools.chain(
            self.module.graph.find_nodes(  # type: ignore[operator, union-attr]
                op="call_function", target=tp_ops.mul.Tensor
            ),
            self.module.graph.find_nodes(  # type: ignore[operator, union-attr]
                op="call_function", target=tp_ops.mul.Scalar
            ),
        ):
            tensor_val = op.meta.get("val", None)
            if not isinstance(tensor_val, tp.Tensor):
                continue

            def is_zero_int(arg: object) -> bool:
                return isinstance(arg, int) and arg == 0

            if not any(is_zero_int(a) for a in op.args):
                continue

            # x * 0 is only uniformly 0 for integer/bool dtypes. For floating
            # point (and complex) dtypes nan * 0 == nan and (+/-inf) * 0 == nan,
            # so folding x * 0 -> 0 would incorrectly drop NaN/Inf when x is not
            # known to be finite.
            if tensor_val.dtype.is_floating_point or tensor_val.dtype.is_complex:
                continue

            t = tp.full(
                [1],  # shape
                0,  # value
                dtype=tensor_val.dtype,
                device=tensor_val.device,
                pin_memory=False,
            )
            self.add_node_replacement(op, t)

    def _support_dynamic_shape(self):
        return True

    def insertable_tensor_check(self, t: tp.Tensor) -> bool:
        return True

    def add_node_replacement(self, node: Node, tensor: tp.Tensor) -> None:
        self.node_replacements[node] = tensor.flatten()[0].item()
        self.node_replacements_shapes[node] = node.meta["val"].shape
        self.constant_data_ptrs[node] = StorageWeakRef(tensor.untyped_storage())

    def insert_placerholder_values(self, env: dict[Node, Any]) -> None:
        for n in self.module.graph.find_nodes(op="placeholder"):  # type: ignore[operator, union-attr]
            if "val" in n.meta and isinstance(n.meta["val"], tp.SymInt):
                env[n] = n.meta["val"]
            else:
                env[n] = self.unknown_value

    def _deduce_value(self, node: Node):
        # deduce value for full-like nodes
        # 1. for constructors, substitute value is a tensor of size [1]
        # 2. for view ops/indexing, substitute value is the same as the input
        # 3. for pointwise ops, run node to get the substitute value
        # 4. deal with some special ops
        # otherwise, stop deduce value and return unknown value

        # TODO: cat, more indexing
        # TODO - do on cpu to avoid syncs

        # single-elem attrs
        if node.op == "get_attr" or (
            node.op == "call_function"
            and node.target is tp_ops.lift_fresh_copy.default
        ):
            out = super(ConstantFolder, self).run_node(node)
            if isinstance(out, tp.Tensor) and out.numel() == 1:
                return out

        # handle device_put op; an operator written in the namespace is its
        # own target, and one reached through an overload packet is not.
        if node.target is prims.device_put or node.target is getattr(
            prims.device_put, "default", None
        ):
            return super(ConstantFolder, self).run_node(node)

        # constructors ops
        if (
            node.op == "call_function"
            and node.target is tp_ops.full.default
            and len(node.args) == 2
        ):
            args, kwargs = self.fetch_args_kwargs_from_env(node)
            value = args[1]
            # Don't specialize symbolic value.
            if not isinstance(value, (tp.SymInt, tp.SymFloat, tp.SymBool)):
                new_args = [[1], value]
                return tp_ops.full.default(*new_args, **node.kwargs)

        # handle before view ops because this changes value
        if node.target is tp_ops.view.dtype:
            if not isinstance(node.args[0], Node):
                return self.unknown_value
            (input_tensor, output_dtype), kwargs = self.fetch_args_kwargs_from_env(node)
            # view.dtype with different element sizes changes element count
            # (e.g., complex64 [1+0j] viewed as float32 becomes [1.0, 0.0]),
            # making uniform values non-uniform. Also crashes on 0-d tensors.
            if input_tensor.element_size() != output_dtype.itemsize:
                return self.unknown_value
            return super(ConstantFolder, self).run_node(node)

        # view ops, return input tensor, the first argument
        if hasattr(node.target, "overloadpacket") and (
            node.target.overloadpacket in self.view_op_packets
            or node.target.overloadpacket in self.indexing_op_packets
        ):
            if not isinstance(node.args[0], Node):
                return self.unknown_value
            return self.env[node.args[0]]

        # we don't want to return unknown value for symints so that we can
        # still constant fold through their use in constructors or views
        # if we see them in a pointwise node (e.g., tensor * symint)
        # we will bail
        if "val" in node.meta and isinstance(node.meta["val"], tp.SymInt):
            return node.meta["val"]

        # pointwise ops
        if isinstance(node.target, tp._ops.OpOverload) and (
            "pointwise" in node.target.tags
            or node.target is tp_ops.scalar_tensor.default
        ):
            raw_inputs = pytree.arg_tree_leaves(*node.args, **node.kwargs)
            if any(isinstance(inp, tp.Tensor) for inp in raw_inputs):
                return self.unknown_value
            args, kwargs = self.fetch_args_kwargs_from_env(node)
            flattened_inputs = pytree.arg_tree_leaves(*args, **kwargs)

            if any(isinstance(inp, tp.SymInt) for inp in flattened_inputs):
                return self.unknown_value

            # we run the ops with dim 1, so remove memory_format to avoid error
            kwargs = dict(kwargs)
            kwargs.pop("memory_format", None)

            return node.target(*args, **kwargs)

        return self.unknown_value


def _has_self_referential_shape(
    shapes: list[int | Node], node: Node
) -> bool:
    """
    Check if any shape in `shapes` depends on `node`.

    This is used to detect cycles when constant_fold_uniform_value creates a
    replacement full() node whose shape includes a sym_size computed from the
    original tensor being replaced.

    Checks direct args only - shape nodes typically come from sym_size(tensor, dim)
    where tensor is a direct arg.
    """
    for shape_node in shapes:
        if isinstance(shape_node, Node):
            if node in shape_node.args:
                return True
    return False


def constant_fold_uniform_value(gm: GraphModule, device: Any = None):
    """Runs constant folding and replaces constants which can be constructed with a single `full` call. Calls into remove_no_ops.

    ``device`` is where the constant is to be made.  A description of a value
    recorded while the shape was worked out may only say that the value exists,
    which is not somewhere a tensor can be made, so the region's own device is
    passed in and used in preference to what the description says.
    """
    with _disable_current_modes():
        tp_ops = tp.ops.tp

        # Constant folding can leak memory, especially with repeated compilation, so we are only going to
        # remove constants which can be replaced with a constructor.
        cf = UniformValueConstantFolder(gm)
        cf.run()

        node_replacements = cf.node_replacements

        # note: [constant folding refining of symints]
        # constant folding will partially evaluate a graph such that values which have dependencies which
        # are entirely known at compile time may also become compile time constants. in some cases,
        # this will include symints which we had not yet previously deduced are guaranteed a
        # constant value and is then deduced in constant folding. an example is:
        # unbacked_symint_eq_11 = tp.full((), 11).item()
        # tp.full((unbacked_symint_eq_11,), 0)
        node_replacements_shapes = cf.node_replacements_shapes

        graph = gm.graph

        zeros = OrderedSet[Any]()
        ones = OrderedSet[Any]()

        # Got failures in `test_is_set_to_cuda` if we change aliasing on constants,
        # so just constant-ify if a Tensor is unaliased
        constant_data_ptr_count: typing.Counter[StorageWeakRef] = Counter()

        for node in cf.node_replacements:
            constant_data_ptr_count[cf.constant_data_ptrs[node]] += 1

        for node, value in node_replacements.items():
            # we don't have a functional way right now of instantiating a non-contiguous tensor with full/zeros/ones right now
            # hasn't shown up to be important yet
            if "val" not in node.meta:
                # This can only happen in the ahead-of-time export
                continue

            fake_tensor = node.meta["val"]
            target_device = device if device is not None else fake_tensor.device
            if str(getattr(target_device, "type", target_device)) == "meta":
                # Nothing can be made where a description only says the value
                # would live, so the constant is left as the value it was.
                continue
            if not fake_tensor.is_contiguous(memory_format=tp.contiguous_format):
                continue

            # TODO - not sure about lossy uint->python value->uint conversions
            if fake_tensor.dtype in (
                tp.uint8,
                tp.uint16,
                tp.uint32,
                tp.uint64,
            ):
                continue

            if constant_data_ptr_count[cf.constant_data_ptrs[node]] > 1:
                continue

            with graph.inserting_after(node):
                # the conversion from tensor and back to value can be lossy, just use the original full ctor value
                if (
                    node.op == "call_function"
                    and node.target is tp_ops.full.default
                    and len(node.args) == 2
                ):
                    value = node.args[1]

                # refines symints, see [constant folding refining of symints] above
                for runtime_size, compile_time_size in zip(
                    node_replacements_shapes[node], fake_tensor.shape
                ):
                    tp._check(runtime_size == compile_time_size)

                # replace SymInt as Node before creating a new full node
                # e.g. (1, s0) -> (1, arg0_1)
                node_shape = node_replacements_shapes[node]
                if not all(
                    not isinstance(s, tp.SymInt) or s in cf.symint_nodes
                    for s in node_shape
                ):
                    continue

                shapes = [
                    cf.symint_nodes[s] if isinstance(s, tp.SymInt) else s
                    for s in node_replacements_shapes[node]
                ]

                # Check if any shape depends on a symint that was computed from
                # the node being replaced - this would create a cycle
                if _has_self_referential_shape(shapes, node):
                    continue

                # zeros and ones just get traced into full, so we insert those
                new_node = graph.call_function(
                    tp_ops.full.default,
                    args=(shapes, value),
                    kwargs={
                        "dtype": fake_tensor.dtype,
                        "device": target_device,
                        "pin_memory": node.kwargs.get("pin_memory", False),
                    },
                )

                new_node.meta.update(node.meta)
                node.replace_all_uses_with(new_node)
                graph.erase_node(node)

                if value == 0:
                    zeros.add(new_node)
                elif value == 1:
                    ones.add(new_node)

        remove_no_ops(gm, zeros, ones, device=device)
        remove_redundant_views(gm)


def canonicalize_quant_mapping(gm: GraphModule):
    """


    tp.ops.higher_order.invoke_quant_packed(repeated_subgraph0, 'quant_invoke_0_0', (arg0_1, arg1_1));
    ->
    tp.ops.higher_order.invoke_quant(repeated_subgraph0, arg0_1, arg1_1, scheme = 'nf4');
    """
    graph = gm.graph
    packed = getattr(tp.ops.higher_order, "invoke_quant_packed", None)
    if packed is None or not hasattr(tp._higher_order_ops, "InvokeQuant"):
        # The packed form of a quantized call is not part of this build, so
        # there is nothing written in that form to canonicalise.
        return
    invoke_quant_invocations = graph.find_nodes(op="call_function", target=packed)
    for invoke_quant in invoke_quant_invocations:
        kwargs = dict(invoke_quant.kwargs)

        quant_options_node = kwargs.pop("quant_options", None)
        if quant_options_node is not None:
            if not isinstance(quant_options_node, Node):
                raise AssertionError(
                    f"expected graph.Node, got {type(quant_options_node)}"
                )
            quant_options = tp._higher_order_ops.InvokeQuant(
                *invoke_quant.kwargs["quant_options"].args,
                **invoke_quant.kwargs["quant_options"].kwargs,
            )
        else:
            quant_options = tp._higher_order_ops.InvokeQuant()

        subgraph, *args = invoke_quant.args
        with gm.graph.inserting_before(invoke_quant):
            invoke_quant_replacement = graph.call_function(
                tp._higher_order_ops.invoke_quant,
                (subgraph, *args),
                # pyrefly: ignore [bad-argument-type]
                kwargs,
            )
            invoke_quant_replacement.meta.update(subgraph.meta)
            invoke_quant_replacement.meta["quant_options"] = quant_options

            invoke_quant.replace_all_uses_with(invoke_quant_replacement)
            graph.erase_node(invoke_quant)

            if quant_options_node and len(quant_options_node.users) == 0:
                graph.erase_node(quant_options_node)

            first_user = next(iter(invoke_quant_replacement.users))

            if (
                len(invoke_quant_replacement.users) == 1
                and len(subgraph.users) == 1
                and first_user.target is operator.getitem
                and first_user.args[1] == 0
            ):
                subgraph_graph = getattr(gm, subgraph.target)
                output_node = subgraph_graph.output_node
                if not (
                    isinstance(output_node.args[0], (list, tuple))
                    and len(output_node.args[0]) == 1
                ):
                    raise AssertionError(
                        "expected subgraph output to be a single-element list or tuple"
                    )

                unpacked_output = output_node.args[0][0]
                # pyrefly: ignore [bad-argument-type]
                output_node.args = (unpacked_output,)
                if "val" in output_node.meta:
                    output_node.meta["val"] = output_node.meta["val"][0]
                subgraph_graph.recompile()

                invoke_quant_replacement.meta.update(first_user.meta)
                first_user.replace_all_uses_with(invoke_quant_replacement)
                graph.erase_node(first_user)


def lower_permute_backward_to_permute(graph) -> int:
    """Express the adjoint of a permutation without its unused forward input.

    The backward of ``permute(x, dims)`` is ``permute(grad, inverse(dims))``.
    The recorded ``permute_backward`` operation takes the forward input as its
    second operand but never reads it; the partitioner counts every operand of
    a backward node as a value to save, so each permutation would keep its
    forward input alive and return it from the forward graph.  Rewriting the
    node to the ``permute`` it computes removes that dependency while keeping
    the same value and layout, so the forward input is saved only when some
    other backward operation actually reads it.
    """

    count = 0
    target = getattr(tp_ops, "permute_backward", None)
    if target is None:
        return 0
    for node in graph.find_nodes(
        op="call_function", target=target.default
    ):
        if len(node.args) < 3:
            continue
        grad, _self, dims = node.args[:3]
        if not isinstance(grad, Node) or not isinstance(dims, (list, tuple)):
            continue
        if not dims or not all(isinstance(dim, int) for dim in dims):
            continue
        rank = len(dims)
        inverse = [0] * rank
        seen = [False] * rank
        valid = True
        for position, dim in enumerate(dims):
            if dim < 0:
                dim += rank
            if dim < 0 or dim >= rank or seen[dim]:
                valid = False
                break
            seen[dim] = True
            inverse[dim] = position
        if not valid:
            continue
        node.target = tp_ops.permute.default
        node.args = (grad, inverse)
        count += 1
    return count


def split_linear_bias(graph) -> int:
    """Express a biased linear call as a product followed by a broadcast add.

    A linear call is recorded as one operation, and the partitioner treats it
    as an opaque producer it cannot compute twice.  Written as the product it
    is followed by the bias add, the add is cheap enough to recompute in the
    backward, so the forward only keeps the product and the GELU kernel does
    not have to write both the pre-activation and the activation.
    """

    linear = getattr(tp_ops, "linear", None)
    add = getattr(tp_ops, "add", None)
    if linear is None or add is None:
        return 0
    count = 0
    from tensorplay.graph import Node

    for node in list(graph.find_nodes(op="call_function", target=linear.default)):
        if node.meta.get("is_backward"):
            continue
        if len(node.args) < 3:
            continue
        x, weight, bias = node.args[:3]
        if not isinstance(bias, Node):
            continue
        if node.kwargs and any(
            key not in ("biased",) for key in node.kwargs
        ):
            continue
        out_val = node.meta.get("val")
        bias_val = bias.meta.get("val")
        weight_val = getattr(weight, "meta", {}).get("val")
        if not all(
            _is_tensor_like(value) for value in (out_val, bias_val, weight_val)
        ):
            continue
        if (
            out_val.dtype != bias_val.dtype
            or out_val.device != bias_val.device
            or len(bias_val.shape) != 1
            or len(weight_val.shape) != 2
        ):
            continue
        if not statically_known_true(
            sym_eq(bias_val.shape[0], weight_val.shape[0])
        ):
            continue
        with graph.inserting_before(node):
            product = graph.call_function(
                linear.default, (x, weight, None)
            )
            product.meta.update(node.meta)
            added = graph.call_function(add.Tensor, (product, bias))
            added.meta.update(node.meta)
        node.replace_all_uses_with(added)
        graph.erase_node(node)
        count += 1
    return count


def _is_tensor_like(value: Any) -> bool:
    return (
        value is not None
        and hasattr(value, "shape")
        and hasattr(value, "dtype")
        and hasattr(value, "device")
    )


def canonicalize_tp_ir_passes(gm: GraphModule):
    """
    Canonicalization passes that will run immediately after aot autograd
    tracing. Thsis must be run before all other graph passes.
    """
    canonicalize_quant_mapping(gm)


def _make_tensor_meta(like: Any, shape: tuple[int, ...], dtype: Any = None) -> Any:
    """Create metadata matching ``like`` with updated static ``shape`` and optional ``dtype``."""

    if dtype is None:
        dtype = like.dtype
    strides = [1] * len(shape)
    acc = 1
    for i in range(len(shape) - 1, -1, -1):
        strides[i] = acc
        acc *= shape[i]
    stride = tuple(strides)
    if type(like).__name__ == "_RecordedTensorMetadata":
        out = type(like).__new__(type(like))
        out.shape = tuple(shape)
        out.dtype = dtype
        out.device = like.device
        out.requires_grad = False
        out._stride = stride
        out._defined = True
        out._storage_id = None
        out._storage_offset = 0
        return out
    out = like.new_empty_strided(shape, stride, dtype=dtype)
    if isinstance(like, tp.Tensor) and like.is_meta:
        from tensorplay._higher_order_ops._hop_base import (
            is_fake_tensor,
            mark_fake_tensor,
            stand_in_device,
        )

        if is_fake_tensor(like):
            mark_fake_tensor(out, stand_in_device(like))
    return out


def _parse_sdpa_call(node: Node, is_backward: bool):
    """Extract normalized ``(grad_out, q, k, v, attn_mask, dropout_p, is_causal, scale, enable_gqa, softcap)``."""

    args = node.args
    kw = node.kwargs
    if is_backward:
        if len(args) < 4:
            return None
        grad_out, q, k, v = args[0], args[1], args[2], args[3]
        rest = args[4:]
    else:
        if len(args) < 3:
            return None
        grad_out = None
        q, k, v = args[0], args[1], args[2]
        rest = args[3:]
    attn_mask = rest[0] if len(rest) >= 1 else kw.get("attn_mask", None)
    dropout_p = rest[1] if len(rest) >= 2 else kw.get("dropout_p", 0.0)
    is_causal = rest[2] if len(rest) >= 3 else kw.get("is_causal", False)
    scale = rest[3] if len(rest) >= 4 else kw.get("scale", None)
    enable_gqa = rest[4] if len(rest) >= 5 else kw.get("enable_gqa", False)
    softcap = rest[5] if len(rest) >= 6 else kw.get("softcap", None)
    return (
        grad_out,
        q,
        k,
        v,
        attn_mask,
        dropout_p,
        bool(is_causal),
        scale,
        bool(enable_gqa),
        softcap,
    )


def _is_broadcastable_mask_shape(
    mask_shape: tuple[int, ...], target: tuple[int, int, int, int]
) -> bool:
    if not (1 <= len(mask_shape) <= 4):
        return False
    offset = 4 - len(mask_shape)
    for i, dim in enumerate(mask_shape):
        if dim != 1 and dim != target[offset + i]:
            return False
    return True


def _upgrade_dynamic_fp32_sdpa_to_lse(
    graph: tp.graph.Graph,
    input_device: tp.device | None = None,
) -> int:
    """Route dynamic CUDA FP32 unmasked SDPA (fwd + bwd) to the fused LSE kernels.

    When dynamic shapes bypass static math-SDPA decomposition, upgrading
    unmasked FP32 ``scaled_dot_product_attention`` + its paired backward to
    ``_scaled_dot_product_attention_with_lse`` / ``_backward_with_lse`` avoids
    recomputing the forward pass in backward while remaining fully shape-polymorphic.
    """

    dev_type = str(getattr(input_device, "type", input_device or ""))
    if dev_type != "cuda":
        return 0
    if bool(getattr(tp.version, "maca", None)) or bool(getattr(tp.version, "dcu", None)):
        return 0

    lse_fwd_op = getattr(
        getattr(tp_ops, "_scaled_dot_product_attention_with_lse", None),
        "default",
        None,
    )
    lse_bwd_op = getattr(
        getattr(tp_ops, "_scaled_dot_product_attention_backward_with_lse", None),
        "default",
        None,
    )
    if lse_fwd_op is None or lse_bwd_op is None:
        return 0

    bwd_by_key: dict[tuple[Any, ...], list[Node]] = {}
    for node in graph.nodes:
        if (
            node.op != "call_function"
            or node.target is not tp_ops.scaled_dot_product_attention_backward.default
        ):
            continue
        parsed = _parse_sdpa_call(node, is_backward=True)
        if parsed is None:
            continue
        _, qb, kb, vb, maskb, dpb, causalb, scaleb, gqab, softcapb = parsed
        key = (qb, kb, vb, maskb, float(dpb or 0.0), causalb, scaleb, gqab, softcapb)
        bwd_by_key.setdefault(key, []).append(node)

    count = 0
    for fwd_node in list(graph.nodes):
        if (
            fwd_node.op != "call_function"
            or fwd_node.target is not tp_ops.scaled_dot_product_attention.default
            or fwd_node.meta.get("is_backward")
        ):
            continue
        parsed = _parse_sdpa_call(fwd_node, is_backward=False)
        if parsed is None:
            continue
        _, q, k, v, attn_mask, dropout_p, is_causal, scale, enable_gqa, softcap = parsed
        if (
            not isinstance(q, Node)
            or not isinstance(k, Node)
            or not isinstance(v, Node)
            or attn_mask is not None
            or scale is not None
            or softcap is not None
        ):
            continue
        try:
            if float(dropout_p or 0.0) != 0.0:
                continue
        except (TypeError, ValueError):
            continue
        q_val = q.meta.get("val")
        k_val = k.meta.get("val")
        v_val = v.meta.get("val")
        out_val = fwd_node.meta.get("val")
        if (
            q_val is None
            or k_val is None
            or v_val is None
            or out_val is None
            or q_val.dtype != tp.float32
            or k_val.dtype != tp.float32
            or v_val.dtype != tp.float32
            or out_val.dtype != tp.float32
        ):
            continue
        try:
            q_shape = tuple(int(s) for s in q_val.shape)
            k_shape = tuple(int(s) for s in k_val.shape)
            v_shape = tuple(int(s) for s in v_val.shape)
            out_shape = tuple(int(s) for s in out_val.shape)
        except Exception:
            continue
        if len(q_shape) != 4 or len(k_shape) != 4 or len(v_shape) != 4 or len(out_shape) != 4:
            continue
        B, Hq, Lq, D = q_shape
        Bk, Hkv, Lk, Dk = k_shape
        Bv, Hkv2, Lv, Dv = v_shape
        if (
            B <= 0 or Hq <= 0 or Lq <= 0 or D <= 0 or D > 256
            or Bk != B or Bv != B or Hkv != Hkv2 or Dk != D or Dv != D
            or Lk != Lq or Lv != Lq
            or out_shape != (B, Hq, Lq, D)
        ):
            continue
        if Hq != Hkv and not (enable_gqa and Hkv > 0 and Hq % Hkv == 0):
            continue

        key = (q, k, v, None, 0.0, is_causal, None, enable_gqa, None)
        cand_bwds = bwd_by_key.get(key)
        bwd_node = cand_bwds.pop(0) if cand_bwds else None
        if bwd_node is None:
            continue
        grad_out = bwd_node.args[0] if bwd_node.args else None
        if not isinstance(grad_out, Node):
            continue

        lse_meta = _make_tensor_meta(q_val, (B, Hq, Lq), dtype=tp.float32)
        with graph.inserting_before(fwd_node):
            lse_call = graph.call_function(lse_fwd_op, (q, k, v, bool(is_causal), 0))
            lse_call.meta["val"] = (out_val, lse_meta)
            if "recompute" in fwd_node.meta:
                lse_call.meta["recompute"] = fwd_node.meta["recompute"]
            out_get = graph.call_function(operator.getitem, (lse_call, 0))
            out_get.meta.update(fwd_node.meta)
            lse_get = graph.call_function(operator.getitem, (lse_call, 1))
            lse_get.meta["val"] = lse_meta
            if "recompute" in fwd_node.meta:
                lse_get.meta["recompute"] = fwd_node.meta["recompute"]

        with graph.inserting_before(bwd_node):
            bwd_call = graph.call_function(
                lse_bwd_op,
                (grad_out, q, k, v, out_get, lse_get, bool(is_causal), 0),
            )
            bwd_call.meta.update(bwd_node.meta)

        fwd_node.replace_all_uses_with(out_get)
        bwd_node.replace_all_uses_with(bwd_call)
        graph.erase_node(bwd_node)
        graph.erase_node(fwd_node)
        count += 1
    return count


def decompose_fp32_sdpa_joint(
    graph: tp.graph.Graph,
    input_device: tp.device | None = None,
) -> int:
    """Decompose bounded CUDA SDPA (fwd + bwd) into ``bmm`` + fused softmax.

    Unmasked FP16/BF16 attention stays on native fused Flash attention.
    FP32 SDPA (unmasked or additive-mask) and masked FP16/BF16 SDPA (where
    the native backward otherwise recomputes forward via unfused math ops)
    are lowered on bounded score matrices (``Lq * Lk <= 512**2`` and score
    buffer ``<= 32 MiB``) to ``bmm`` + fused Triton/CuTeDSL softmax, reusing
    saved probabilities directly in backward.
    """

    dev_type = str(getattr(input_device, "type", input_device or ""))
    if dev_type != "cuda":
        return 0
    # Decomposing into explicit [B*H, L, D] reshapes freezes batch/seq extents;
    # upgrade dynamic FP32 unmasked SDPA pairs to the fused LSE kernels instead.
    if any(
        n.op == "call_function"
        and getattr(n.target, "_opname", None) == "sym_size"
        for n in graph.nodes
    ):
        return _upgrade_dynamic_fp32_sdpa_to_lse(graph, input_device)

    mask_bwd_target = getattr(
        getattr(tp_ops, "_scaled_dot_product_attention_mask_backward", None),
        "default",
        None,
    )
    mask_bwd_masks: set[Node] = set()
    bwd_by_key: dict[tuple[Any, ...], list[Node]] = {}
    for node in graph.nodes:
        if node.op != "call_function":
            continue
        if mask_bwd_target is not None and node.target is mask_bwd_target:
            if len(node.args) >= 5 and isinstance(node.args[4], Node):
                mask_bwd_masks.add(node.args[4])
            continue
        if node.target is tp_ops.scaled_dot_product_attention_backward.default:
            parsed = _parse_sdpa_call(node, is_backward=True)
            if parsed is None:
                continue
            _, qb, kb, vb, maskb, dpb, causalb, scaleb, gqab, softcapb = parsed
            key = (qb, kb, vb, maskb, float(dpb or 0.0), causalb, scaleb, gqab, softcapb)
            bwd_by_key.setdefault(key, []).append(node)

    count = 0
    for fwd_node in list(graph.nodes):
        if (
            fwd_node.op != "call_function"
            or fwd_node.target is not tp_ops.scaled_dot_product_attention.default
            or fwd_node.meta.get("is_backward")
        ):
            continue
        parsed = _parse_sdpa_call(fwd_node, is_backward=False)
        if parsed is None:
            continue
        _, q, k, v, attn_mask, dropout_p, is_causal, scale, enable_gqa, softcap = parsed
        if (
            not isinstance(q, Node)
            or not isinstance(k, Node)
            or not isinstance(v, Node)
        ):
            continue
        if softcap is not None:
            continue
        if is_causal and attn_mask is not None:
            continue
        try:
            if float(dropout_p or 0.0) != 0.0:
                continue
        except (TypeError, ValueError):
            continue
        q_val = q.meta.get("val")
        k_val = k.meta.get("val")
        v_val = v.meta.get("val")
        out_val = fwd_node.meta.get("val")
        if (
            q_val is None
            or k_val is None
            or v_val is None
            or out_val is None
            or q_val.dtype not in (tp.float32, tp.bfloat16, tp.float16)
            or k_val.dtype != q_val.dtype
            or v_val.dtype != q_val.dtype
            or out_val.dtype != q_val.dtype
        ):
            continue
        compute_dtype = q_val.dtype
        # Unmasked FP16/BF16 stays on native fused Flash attention.
        if compute_dtype != tp.float32 and attn_mask is None:
            continue
        try:
            q_shape = tuple(int(s) for s in q_val.shape)
            k_shape = tuple(int(s) for s in k_val.shape)
            v_shape = tuple(int(s) for s in v_val.shape)
            out_shape = tuple(int(s) for s in out_val.shape)
        except Exception:
            continue
        if len(q_shape) != 4 or len(k_shape) != 4 or len(v_shape) != 4 or len(out_shape) != 4:
            continue
        B, Hq, Lq, D = q_shape
        Bk, Hkv, Lk, Dk = k_shape
        Bv, Hkv2, Lv, Dv = v_shape
        if (
            B <= 0 or Hq <= 0 or Lq <= 0 or D <= 0 or Lk <= 0 or Dv <= 0
            or Bk != B or Bv != B or Hkv != Hkv2 or Dk != D or Lv != Lk
            or out_shape != (B, Hq, Lq, Dv)
        ):
            continue
        if Hq != Hkv and not (enable_gqa and Hkv > 0 and Hq % Hkv == 0):
            continue
        if is_causal and Lq != Lk:
            continue
        mask_dtype = None
        if attn_mask is not None:
            if not isinstance(attn_mask, Node):
                continue
            mask_val = attn_mask.meta.get("val")
            if (
                mask_val is None
                or getattr(mask_val, "requires_grad", False)
                or attn_mask in mask_bwd_masks
                or mask_val.dtype not in (tp.float32, tp.bfloat16, tp.float16)
            ):
                continue
            try:
                mask_shape = tuple(int(s) for s in mask_val.shape)
            except Exception:
                continue
            if not _is_broadcastable_mask_shape(mask_shape, (B, Hq, Lq, Lk)):
                continue
            mask_dtype = mask_val.dtype
        # Keep score matrix bounded so long sequences remain on memory-efficient SDPA.
        if Lq * Lk > 512 * 512 or B * Hq * Lq * Lk * 4 > 32 * 1024 * 1024:
            continue
        rep = Hq // Hkv
        scale_val = float(scale) if scale is not None else (1.0 / math.sqrt(float(D)))
        bh = B * Hq
        dev = _value_device(q_val)

        # Match paired backward node (if training joint graph).
        key = (q, k, v, attn_mask, 0.0, is_causal, scale, enable_gqa, None)
        cand_bwds = bwd_by_key.get(key)
        bwd_node = None
        if cand_bwds:
            bwd_node = cand_bwds.pop(0)
            if any(
                u.op != "call_function"
                or u.target is not operator.getitem
                or len(u.args) < 2
                or u.args[1] not in (0, 1, 2)
                for u in bwd_node.users
            ):
                # Unexpected consumer pattern on backward tuple; skip this pair.
                continue

        def _emit(
            target,
            args=(),
            kwargs=None,
            *,
            shape,
            dtype=compute_dtype,
            is_bw=False,
        ):
            n = graph.call_function(target, args, kwargs or {})
            n.meta["val"] = _make_tensor_meta(q_val, shape, dtype=dtype)
            if is_bw:
                n.meta["is_backward"] = True
            return n

        with graph.inserting_before(fwd_node):
            q3 = _emit(tp_ops.reshape.default, (q, [bh, Lq, D]), shape=(bh, Lq, D))
            if rep > 1:
                k_u = _emit(tp_ops.unsqueeze.default, (k, 2), shape=(B, Hkv, 1, Lk, D))
                k_e = _emit(
                    tp_ops.expand.default, (k_u, [B, Hkv, rep, Lk, D]), shape=(B, Hkv, rep, Lk, D)
                )
                k3 = _emit(tp_ops.reshape.default, (k_e, [bh, Lk, D]), shape=(bh, Lk, D))
                v_u = _emit(tp_ops.unsqueeze.default, (v, 2), shape=(B, Hkv, 1, Lk, Dv))
                v_e = _emit(
                    tp_ops.expand.default, (v_u, [B, Hkv, rep, Lk, Dv]), shape=(B, Hkv, rep, Lk, Dv)
                )
                v3 = _emit(tp_ops.reshape.default, (v_e, [bh, Lk, Dv]), shape=(bh, Lk, Dv))
            else:
                k3 = _emit(tp_ops.reshape.default, (k, [bh, Lk, D]), shape=(bh, Lk, D))
                v3 = _emit(tp_ops.reshape.default, (v, [bh, Lk, Dv]), shape=(bh, Lk, Dv))

            k3_t = _emit(tp_ops.transpose.default, (k3, 1, 2), shape=(bh, D, Lk))
            raw_scores = _emit(tp_ops.bmm.default, (q3, k3_t), shape=(bh, Lq, Lk))
            if compute_dtype != tp.float32:
                scores_f32 = _emit(
                    tp_ops.to.dtype,
                    (raw_scores, tp.float32, False, False, None),
                    shape=(bh, Lq, Lk),
                    dtype=tp.float32,
                )
                scores = _emit(
                    tp_ops.mul.Scalar,
                    (scores_f32, scale_val),
                    shape=(bh, Lq, Lk),
                    dtype=tp.float32,
                )
            else:
                scores = _emit(
                    tp_ops.mul.Scalar,
                    (raw_scores, scale_val),
                    shape=(bh, Lq, Lk),
                    dtype=tp.float32,
                )
            if is_causal:
                row_1d = _emit(
                    tp_ops.arange.start_step,
                    (0, Lq, 1),
                    {"dtype": tp.int64, "device": dev},
                    shape=(Lq,),
                    dtype=tp.int64,
                )
                col_1d = _emit(
                    tp_ops.arange.start_step,
                    (0, Lk, 1),
                    {"dtype": tp.int64, "device": dev},
                    shape=(Lk,),
                    dtype=tp.int64,
                )
                row_2d = _emit(tp_ops.unsqueeze.default, (row_1d, 1), shape=(Lq, 1), dtype=tp.int64)
                col_2d = _emit(tp_ops.unsqueeze.default, (col_1d, 0), shape=(1, Lk), dtype=tp.int64)
                causal_mask = _emit(tp_ops.gt.Tensor, (col_2d, row_2d), shape=(Lq, Lk), dtype=tp.bool)
                scores = _emit(
                    tp_ops.where.ScalarSelf,
                    (causal_mask, float("-inf"), scores),
                    shape=(bh, Lq, Lk),
                    dtype=tp.float32,
                )
            if attn_mask is not None:
                mask_f32 = attn_mask
                if mask_dtype != tp.float32:
                    mask_f32 = _emit(
                        tp_ops.to.dtype,
                        (attn_mask, tp.float32, False, False, None),
                        shape=mask_shape,
                        dtype=tp.float32,
                    )
                scores_4d = _emit(
                    tp_ops.reshape.default,
                    (scores, [B, Hq, Lq, Lk]),
                    shape=(B, Hq, Lq, Lk),
                    dtype=tp.float32,
                )
                masked_4d = _emit(
                    tp_ops.add.Tensor,
                    (scores_4d, mask_f32),
                    shape=(B, Hq, Lq, Lk),
                    dtype=tp.float32,
                )
                scores = _emit(
                    tp_ops.reshape.default,
                    (masked_4d, [bh, Lq, Lk]),
                    shape=(bh, Lq, Lk),
                    dtype=tp.float32,
                )
            probs_f32 = _emit(
                tp_ops._softmax.default,
                (scores, -1, False),
                shape=(bh, Lq, Lk),
                dtype=tp.float32,
            )
            if compute_dtype != tp.float32:
                probs = _emit(
                    tp_ops.to.dtype,
                    (probs_f32, compute_dtype, False, False, None),
                    shape=(bh, Lq, Lk),
                    dtype=compute_dtype,
                )
            else:
                probs = probs_f32
            out3 = _emit(tp_ops.bmm.default, (probs, v3), shape=(bh, Lq, Dv))
            out4 = _emit(tp_ops.reshape.default, (out3, [B, Hq, Lq, Dv]), shape=(B, Hq, Lq, Dv))

        fwd_node.replace_all_uses_with(out4)
        graph.erase_node(fwd_node)

        if bwd_node is not None:
            grad_out = bwd_node.args[0]
            with graph.inserting_before(bwd_node):
                g3 = _emit(
                    tp_ops.reshape.default, (grad_out, [bh, Lq, Dv]), shape=(bh, Lq, Dv), is_bw=True
                )
                v3_t = _emit(tp_ops.transpose.default, (v3, 1, 2), shape=(bh, Dv, Lk), is_bw=True)
                d_probs = _emit(tp_ops.bmm.default, (g3, v3_t), shape=(bh, Lq, Lk), is_bw=True)
                probs_t = _emit(
                    tp_ops.transpose.default, (probs, 1, 2), shape=(bh, Lk, Lq), is_bw=True
                )
                d_v3 = _emit(tp_ops.bmm.default, (probs_t, g3), shape=(bh, Lk, Dv), is_bw=True)
                d_scores_raw = _emit(
                    tp_ops._softmax_backward_data.default,
                    (d_probs, probs, -1, compute_dtype),
                    shape=(bh, Lq, Lk),
                    dtype=compute_dtype,
                    is_bw=True,
                )
                d_scores = _emit(
                    tp_ops.mul.Scalar,
                    (d_scores_raw, scale_val),
                    shape=(bh, Lq, Lk),
                    dtype=compute_dtype,
                    is_bw=True,
                )
                d_q3 = _emit(
                    tp_ops.bmm.default, (d_scores, k3), shape=(bh, Lq, D), is_bw=True
                )
                d_scores_t = _emit(
                    tp_ops.transpose.default, (d_scores, 1, 2), shape=(bh, Lk, Lq), is_bw=True
                )
                d_k3 = _emit(
                    tp_ops.bmm.default, (d_scores_t, q3), shape=(bh, Lk, D), is_bw=True
                )
                d_q = _emit(
                    tp_ops.reshape.default, (d_q3, [B, Hq, Lq, D]), shape=(B, Hq, Lq, D), is_bw=True
                )
                if rep > 1:
                    d_k5 = _emit(
                        tp_ops.reshape.default,
                        (d_k3, [B, Hkv, rep, Lk, D]),
                        shape=(B, Hkv, rep, Lk, D),
                        is_bw=True,
                    )
                    d_k = _emit(
                        tp_ops.sum.dim_IntList, (d_k5, [2], False), shape=(B, Hkv, Lk, D), is_bw=True
                    )
                    d_v5 = _emit(
                        tp_ops.reshape.default,
                        (d_v3, [B, Hkv, rep, Lk, Dv]),
                        shape=(B, Hkv, rep, Lk, Dv),
                        is_bw=True,
                    )
                    d_v = _emit(
                        tp_ops.sum.dim_IntList, (d_v5, [2], False), shape=(B, Hkv, Lk, Dv), is_bw=True
                    )
                else:
                    d_k = _emit(
                        tp_ops.reshape.default,
                        (d_k3, [B, Hkv, Lk, D]),
                        shape=(B, Hkv, Lk, D),
                        is_bw=True,
                    )
                    d_v = _emit(
                        tp_ops.reshape.default,
                        (d_v3, [B, Hkv, Lk, Dv]),
                        shape=(B, Hkv, Lk, Dv),
                        is_bw=True,
                    )

            replacements = (d_q, d_k, d_v)
            for u in list(bwd_node.users):
                u.replace_all_uses_with(replacements[u.args[1]])
                graph.erase_node(u)
            graph.erase_node(bwd_node)
        count += 1
    return count


def _strip_detach(node: Any) -> Any:
    while (
        isinstance(node, Node)
        and node.op == "call_function"
        and node.target is tp_ops.detach.default
        and node.args
    ):
        node = node.args[0]
    return node


def reuse_slogdet_lu_in_backward(graph: tp.graph.Graph) -> int:
    """Reuse the LU factors from forward ``_linalg_slogdet(A)`` in ``linalg_solve(A.mT, B)``.

    ``_linalg_slogdet(A)`` already computes ``(sign, logabsdet, LU, pivots)``
    where ``(LU, pivots)`` is the LU factorization of ``A.mT``.  Reusing those
    factors via ``linalg_lu_solve(LU, pivots, B, left=True, adjoint=False)``
    eliminates a redundant LU factorization in the backward pass while keeping
    identical numerical results for real floating-point matrices.
    """

    slogdet_by_input: dict[Node, tuple[Node, int]] = {}
    node_order: dict[Node, int] = {}
    for idx, node in enumerate(graph.nodes):
        node_order[node] = idx
        if (
            node.op == "call_function"
            and node.target is tp_ops._linalg_slogdet.default
            and not node.meta.get("is_backward")
            and len(node.args) >= 1
            and isinstance(node.args[0], Node)
        ):
            val = node.meta.get("val")
            in_val = node.args[0].meta.get("val")
            if (
                isinstance(val, tuple)
                and len(val) == 4
                and in_val is not None
                and getattr(in_val, "dtype", None) in (tp.float32, tp.float64)
            ):
                base_in = _strip_detach(node.args[0])
                if isinstance(base_in, Node) and base_in not in slogdet_by_input:
                    slogdet_by_input[base_in] = (node, idx)

    if not slogdet_by_input:
        return 0

    count = 0
    for solve_node in list(graph.nodes):
        if (
            solve_node.op != "call_function"
            or solve_node.target is not tp_ops.linalg_solve.default
            or len(solve_node.args) < 2
        ):
            continue
        left = solve_node.kwargs.get("left", True)
        if len(solve_node.args) >= 3:
            left = solve_node.args[2]
        if left is not True:
            continue
        lhs = solve_node.args[0]
        rhs = solve_node.args[1]
        if (
            not isinstance(lhs, Node)
            or not isinstance(rhs, Node)
            or lhs.op != "call_function"
            or lhs.target is not tp_ops.transpose.default
            or len(lhs.args) < 3
        ):
            continue
        raw_a, d0, d1 = lhs.args[0], lhs.args[1], lhs.args[2]
        if not isinstance(raw_a, Node) or not isinstance(d0, int) or not isinstance(d1, int):
            continue
        base_a = _strip_detach(raw_a)
        match = slogdet_by_input.get(base_a) if isinstance(base_a, Node) else None
        if match is None:
            continue
        slogdet_node, slogdet_idx = match
        if slogdet_idx >= node_order.get(solve_node, -1):
            continue
        a_val = base_a.meta.get("val")
        solve_val = solve_node.meta.get("val")
        slogdet_val = slogdet_node.meta.get("val")
        if a_val is None or solve_val is None or not isinstance(slogdet_val, tuple):
            continue
        try:
            ndim = len(a_val.shape)
        except Exception:
            continue
        if ndim < 2:
            continue
        if {d0 % ndim, d1 % ndim} != {ndim - 2, ndim - 1}:
            continue

        lu_node = None
        pivots_node = None
        for user in slogdet_node.users:
            if user.op == "call_function" and user.target is operator.getitem and len(user.args) >= 2:
                if user.args[1] == 2 and lu_node is None:
                    lu_node = user
                elif user.args[1] == 3 and pivots_node is None:
                    pivots_node = user

        with graph.inserting_after(slogdet_node):
            if pivots_node is None:
                pivots_node = graph.call_function(operator.getitem, (slogdet_node, 3))
                pivots_node.meta["val"] = slogdet_val[3]
            if lu_node is None:
                lu_node = graph.call_function(operator.getitem, (slogdet_node, 2))
                lu_node.meta["val"] = slogdet_val[2]

        with graph.inserting_before(solve_node):
            lu_solve = graph.call_function(
                tp_ops.linalg_lu_solve.default,
                (lu_node, pivots_node, rhs),
                {"left": True, "adjoint": False},
            )
            lu_solve.meta["val"] = solve_val
            if solve_node.meta.get("is_backward"):
                lu_solve.meta["is_backward"] = True

        solve_node.replace_all_uses_with(lu_solve)
        graph.erase_node(solve_node)
        if not lhs.users:
            graph.erase_node(lhs)
        count += 1
    return count


def decompose_euclidean_cdist_backward(graph: tp.graph.Graph) -> int:
    """Decompose Euclidean (``p == 2``) ``_cdist_backward`` into pointwise + matmul ops.

    For ``d_ij = ||x1_i - x2_j||_2``, the gradient with respect to ``x1`` is
    ``x1 * sum_j(ratio_ij) - ratio @ x2`` where ``ratio_ij = 0`` if
    ``d_ij == 0`` else ``grad_ij / d_ij``.  Lowering this into standard ops
    lets the compiler fuse the ratio computation with upstream pointwise nodes
    and dispatch the contraction to cuBLAS/MKL.
    """

    real_fp_dtypes = {tp.float16, tp.bfloat16, tp.float32, tp.float64}
    count = 0
    for node in list(graph.nodes):
        if (
            node.op != "call_function"
            or node.target is not tp_ops._cdist_backward.default
            or len(node.args) < 5
        ):
            continue
        grad, x1, x2, p, cdist_out = node.args[:5]
        if (
            not isinstance(grad, Node)
            or not isinstance(x1, Node)
            or not isinstance(x2, Node)
            or not isinstance(cdist_out, Node)
            or not isinstance(p, (int, float))
            or float(p) != 2.0
        ):
            continue
        g_val = grad.meta.get("val")
        x1_val = x1.meta.get("val")
        x2_val = x2.meta.get("val")
        c_val = cdist_out.meta.get("val")
        if g_val is None or x1_val is None or x2_val is None or c_val is None:
            continue
        dt = getattr(x1_val, "dtype", None)
        if (
            dt not in real_fp_dtypes
            or getattr(g_val, "dtype", None) != dt
            or getattr(x2_val, "dtype", None) != dt
            or getattr(c_val, "dtype", None) != dt
        ):
            continue
        try:
            g_shape = tuple(int(s) for s in g_val.shape)
            x1_shape = tuple(int(s) for s in x1_val.shape)
            x2_shape = tuple(int(s) for s in x2_val.shape)
            c_shape = tuple(int(s) for s in c_val.shape)
        except Exception:
            continue
        ndim = len(x1_shape)
        if (
            ndim < 2
            or len(x2_shape) != ndim
            or len(g_shape) != ndim
            or len(c_shape) != ndim
            or x1_shape[:-2] != x2_shape[:-2]
            or g_shape != c_shape
            or g_shape[:-2] != x1_shape[:-2]
            or g_shape[-2] != x1_shape[-2]
            or g_shape[-1] != x2_shape[-2]
            or x1_shape[-1] != x2_shape[-1]
        ):
            continue

        is_bw = bool(node.meta.get("is_backward"))
        row_sum_shape = (*g_shape[:-1], 1)

        def _emit(target, args=(), kwargs=None, *, shape, dtype=dt):
            n = graph.call_function(target, args, kwargs or {})
            n.meta["val"] = _make_tensor_meta(x1_val, shape, dtype=dtype)
            if is_bw:
                n.meta["is_backward"] = True
            return n

        with graph.inserting_before(node):
            zero_mask = _emit(
                tp_ops.eq.Scalar, (cdist_out, 0.0), shape=c_shape, dtype=tp.bool
            )
            quot = _emit(tp_ops.div.Tensor, (grad, cdist_out), shape=g_shape)
            ratio = _emit(
                tp_ops.where.ScalarSelf, (zero_mask, 0.0, quot), shape=g_shape
            )
            row_sum = _emit(
                tp_ops.sum.dim_IntList, (ratio, [-1], True), shape=row_sum_shape
            )
            scaled_x1 = _emit(tp_ops.mul.Tensor, (x1, row_sum), shape=x1_shape)
            if ndim == 2:
                proj = _emit(tp_ops.mm.default, (ratio, x2), shape=x1_shape)
            elif ndim == 3:
                proj = _emit(tp_ops.bmm.default, (ratio, x2), shape=x1_shape)
            else:
                proj = _emit(tp_ops.matmul.default, (ratio, x2), shape=x1_shape)
            out = _emit(tp_ops.sub.Tensor, (scaled_x1, proj), shape=x1_shape)

        node.replace_all_uses_with(out)
        graph.erase_node(node)
        count += 1
    return count


def fuse_cross_entropy_joint(
    graph: tp.graph.Graph,
    input_device: tp.device | None = None,
) -> int:
    """Fuse ``log_softmax + nll_loss`` (fwd + bwd) into single-pass streaming CuTeDSL.

    Runs on the joint graph BEFORE min-cut partitioning so the huge ``[N, V]``
    ``log_softmax`` activation is never materialized or saved for backward —
    only the 1D ``[N]`` float32 log-sum-exp vector crosses the fwd/bwd cut.
    """

    dev_type = str(getattr(input_device, "type", input_device or ""))
    if dev_type != "cuda":
        return 0
    from ..op_lowerings import _row_kernels_loadable
    if not _row_kernels_loadable():
        return 0
    from ..codegen.cutedsl.kernels import _extern

    supported_dtypes = {tp.float16, tp.bfloat16, tp.float32}
    supported_index_dtypes = {tp.int32, tp.int64}
    count = 0

    for ls_node in list(graph.nodes):
        if ls_node.op != "call_function" or ls_node.target not in (
            tp_ops.log_softmax.default,
            tp_ops._log_softmax.default,
        ):
            continue
        if len(ls_node.args) < 2:
            continue
        logits = ls_node.args[0]
        dim = ls_node.args[1]
        if not isinstance(logits, Node) or not isinstance(dim, int):
            continue
        if dim not in (1, -1):
            continue
        logits_val = logits.meta.get("val")
        if logits_val is None or not hasattr(logits_val, "shape"):
            continue
        try:
            shape = tuple(int(s) for s in logits_val.shape)
        except Exception:
            continue
        if len(shape) != 2 or shape[0] <= 0 or shape[1] <= 0:
            continue
        if logits_val.dtype not in supported_dtypes:
            continue
        if ls_node.target is tp_ops.log_softmax.default and len(ls_node.args) >= 3:
            dt = ls_node.args[2]
            if dt is not None and dt != tp.undefined and dt != logits_val.dtype:
                continue
        if ls_node.target is tp_ops._log_softmax.default and len(ls_node.args) >= 3:
            if bool(ls_node.args[2]):
                continue

        # Classify every user of log_softmax. All users must belong to this
        # cross-entropy forward/backward pair so log_softmax can be eliminated.
        gather_node = None
        detach_node = None
        nll_fwd_node = None
        nll_bwd_node = None
        ls_bwd_node = None
        unrecognized = False
        for u in ls_node.users:
            if u.op != "call_function":
                unrecognized = True
                break
            if u.target is tp_ops.gather.default and gather_node is None:
                gather_node = u
            elif u.target is tp_ops.detach.default and detach_node is None:
                detach_node = u
            elif u.target is tp_ops.nll_loss_forward.default and nll_fwd_node is None:
                nll_fwd_node = u
            elif u.target is tp_ops.nll_loss_backward.default and nll_bwd_node is None:
                nll_bwd_node = u
            elif u.target is tp_ops._log_softmax_backward_data.default and ls_bwd_node is None:
                ls_bwd_node = u
            else:
                unrecognized = True
                break
        if unrecognized or gather_node is None:
            continue

        # Validate forward gather -> squeeze -> neg -> where_0 chain from decomposed nll_loss.
        if len(gather_node.args) < 3 or gather_node.args[1] != 1 or len(gather_node.users) != 1:
            continue
        unsq_node = gather_node.args[2]
        if (
            not isinstance(unsq_node, Node)
            or unsq_node.op != "call_function"
            or unsq_node.target is not tp_ops.unsqueeze.default
            or len(unsq_node.args) < 2
            or unsq_node.args[1] != 1
        ):
            continue
        idx_where = unsq_node.args[0]
        if (
            not isinstance(idx_where, Node)
            or idx_where.op != "call_function"
            or idx_where.target is not tp_ops.where.self
            or len(idx_where.args) < 3
        ):
            continue
        ne_node, target_node = idx_where.args[0], idx_where.args[1]
        if (
            not isinstance(ne_node, Node)
            or ne_node.op != "call_function"
            or ne_node.target is not tp_ops.ne.Scalar
            or len(ne_node.args) < 2
            or ne_node.args[0] is not target_node
            or not isinstance(ne_node.args[1], int)
        ):
            continue
        ignore_index = int(ne_node.args[1])
        target_val = target_node.meta.get("val") if isinstance(target_node, Node) else None
        if target_val is None or target_val.dtype not in supported_index_dtypes:
            continue
        try:
            t_shape = tuple(int(s) for s in target_val.shape)
        except Exception:
            continue
        if t_shape != (shape[0],):
            continue

        squeeze_node = next(iter(gather_node.users))
        if (
            squeeze_node.op != "call_function"
            or squeeze_node.target is not tp_ops.squeeze.dim
            or len(squeeze_node.args) < 2
            or squeeze_node.args[1] != 1
        ):
            continue
        neg_node = None
        for su in squeeze_node.users:
            if su.op == "call_function" and su.target is tp_ops.neg.default:
                neg_node = su
            elif su.op == "call_function" and su.target is tp_ops.zeros_like.default:
                continue
            else:
                neg_node = None
                break
        if neg_node is None:
            continue
        # neg_node is used by where_0 (and possibly zeros_like_0).
        where_0 = None
        for nu in neg_node.users:
            if nu.op == "call_function" and nu.target is tp_ops.where.self:
                where_0 = nu
                break
        if (
            where_0 is None
            or len(where_0.args) < 3
            or where_0.args[0] is not ne_node
            or where_0.args[1] is not neg_node
        ):
            continue

        # Validate backward chain if present.
        if detach_node is not None:
            if len(detach_node.users) != 1:
                continue
            cand_bwd = next(iter(detach_node.users))
            if cand_bwd.op != "call_function" or cand_bwd.target is not tp_ops._log_softmax_backward_data.default:
                continue
            ls_bwd_node = cand_bwd

        has_bwd = ls_bwd_node is not None or nll_bwd_node is not None or nll_fwd_node is not None
        red = None
        grad_out = None
        if has_bwd:
            if ls_bwd_node is None or nll_bwd_node is None:
                continue
            if len(nll_bwd_node.args) < 7 or len(nll_bwd_node.users) != 1:
                continue
            if next(iter(nll_bwd_node.users)) is not ls_bwd_node:
                continue
            if ls_bwd_node.args[0] is not nll_bwd_node or ls_bwd_node.args[2] not in (1, -1):
                continue
            grad_out = nll_bwd_node.args[0]
            if (
                nll_bwd_node.args[1] is not ls_node
                or nll_bwd_node.args[2] is not target_node
                or nll_bwd_node.args[3] is not None
                or not isinstance(nll_bwd_node.args[4], int)
                or nll_bwd_node.args[4] not in (0, 1, 2)
                or nll_bwd_node.args[5] != ignore_index
            ):
                continue
            red = int(nll_bwd_node.args[4])
            if nll_fwd_node is not None:
                if (
                    len(nll_fwd_node.args) < 5
                    or nll_fwd_node.args[1] is not target_node
                    or nll_fwd_node.args[2] is not None
                    or nll_fwd_node.args[3] != red
                    or nll_fwd_node.args[4] != ignore_index
                ):
                    continue
                # Ensure nll_fwd_node is only consumed by getitem(1) -> nll_bwd_node.
                ok_fwd = True
                for fu in nll_fwd_node.users:
                    if (
                        fu.op != "call_function"
                        or fu.target is not operator.getitem
                        or len(fu.args) < 2
                        or fu.args[1] != 1
                        or any(gu is not nll_bwd_node for gu in fu.users)
                    ):
                        ok_fwd = False
                        break
                if not ok_fwd:
                    continue

        # Rewrite forward: emit single-pass streaming cross_entropy_forward!
        n_rows = shape[0]
        f32_row_meta = _make_tensor_meta(logits_val, (n_rows,), tp.float32)
        with graph.inserting_before(ls_node):
            ce_out = graph.call_function(
                _extern.cross_entropy_forward, (logits, target_node, ignore_index)
            )
            ce_out.meta["val"] = (f32_row_meta, f32_row_meta)
            row_loss = graph.call_function(operator.getitem, (ce_out, 0))
            row_loss.meta["val"] = f32_row_meta
            lse = graph.call_function(operator.getitem, (ce_out, 1))
            lse.meta["val"] = f32_row_meta
            if logits_val.dtype != tp.float32:
                row_loss_out = graph.call_function(
                    tp_ops.to.dtype, (row_loss, logits_val.dtype, False, False, None)
                )
                row_loss_out.meta["val"] = _make_tensor_meta(
                    logits_val, (n_rows,), logits_val.dtype
                )
            else:
                row_loss_out = row_loss

        where_0.replace_all_uses_with(row_loss_out)

        # Rewrite backward: emit single-pass streaming cross_entropy_backward!
        if has_bwd:
            f32_scalar_meta = _make_tensor_meta(logits_val, (), tp.float32)
            with graph.inserting_before(ls_bwd_node):
                if red == 1:
                    valid_sum = None
                    for u in ne_node.users:
                        if u.op == "call_function" and u.target is tp_ops.sum.default:
                            valid_sum = u
                            break
                    if valid_sum is None:
                        valid_sum = graph.call_function(tp_ops.sum.default, (ne_node,))
                        valid_sum.meta["val"] = _make_tensor_meta(logits_val, (), tp.int64)
                        valid_sum.meta["is_backward"] = True
                    denom_f32 = graph.call_function(
                        tp_ops.to.dtype, (valid_sum, tp.float32, False, False, None)
                    )
                    denom_f32.meta["val"] = f32_scalar_meta
                    denom_f32.meta["is_backward"] = True
                    g_f32 = graph.call_function(
                        tp_ops.to.dtype, (grad_out, tp.float32, False, False, None)
                    )
                    g_f32.meta["val"] = f32_scalar_meta
                    g_f32.meta["is_backward"] = True
                    dloss = graph.call_function(tp_ops.div.Tensor, (g_f32, denom_f32))
                    dloss.meta["val"] = f32_scalar_meta
                    dloss.meta["is_backward"] = True
                elif red == 2:
                    dloss = graph.call_function(
                        tp_ops.to.dtype, (grad_out, tp.float32, False, False, None)
                    )
                    dloss.meta["val"] = f32_scalar_meta
                    dloss.meta["is_backward"] = True
                else:
                    dloss = graph.call_function(
                        tp_ops.to.dtype, (grad_out, tp.float32, False, False, None)
                    )
                    dloss.meta["val"] = f32_row_meta
                    dloss.meta["is_backward"] = True
                # Donate logits buffer in-place when logits is a dead internal
                # forward activation consumed solely by this cross-entropy pair
                # (never a graph input/parameter or returned user output).
                _VIEW_OPS = {
                    tp_ops.view.default,
                    tp_ops.reshape.default,
                    tp_ops.alias.default,
                    tp_ops.squeeze.default,
                    tp_ops.squeeze.dim,
                    tp_ops.unsqueeze.default,
                    tp_ops.detach.default,
                }
                root = logits
                while (
                    root.op == "call_function"
                    and root.target in _VIEW_OPS
                    and root.args
                    and isinstance(root.args[0], Node)
                ):
                    root = root.args[0]
                donate_x = False
                if (
                    root.op == "call_function"
                    and not root.meta.get("is_backward")
                ):
                    # Collect all alias views rooted at `root` and ensure no
                    # node outside this CE forward/backward pair reads them.
                    allowed_users = {ls_node, ce_out}
                    alias_set = {root}
                    work = [root]
                    safe = True
                    while work and safe:
                        cur = work.pop()
                        for u in cur.users:
                            if u in allowed_users:
                                continue
                            if u.op == "output":
                                safe = False
                                break
                            if u.op == "call_function" and u.target in _VIEW_OPS:
                                if u not in alias_set:
                                    alias_set.add(u)
                                    work.append(u)
                            else:
                                safe = False
                                break
                    donate_x = safe
                ce_bwd_args = (
                    (logits, target_node, lse, dloss, ignore_index, True)
                    if donate_x
                    else (logits, target_node, lse, dloss, ignore_index)
                )
                dx = graph.call_function(
                    _extern.cross_entropy_backward,
                    ce_bwd_args,
                )
                dx.meta.update(ls_bwd_node.meta)
                dx.meta["is_backward"] = True
            ls_bwd_node.replace_all_uses_with(dx)

        graph.eliminate_dead_code()
        count += 1

    return count


def fuse_batch_norm_stats_joint(
    graph: tp.graph.Graph,
    input_device: tp.device | None = None,
) -> int:
    """Share forward BatchNorm ``(mean, rstd)`` stats with ``batch_norm_backward``.

    Runs on the joint graph before min-cut partitioning so training BatchNorm
    runs one Welford reduction in forward and saves only two 1D ``[C]`` stat
    vectors across the cut instead of re-running Welford over full activations
    in backward.
    """

    from ..op_lowerings import (
        batch_norm_backward_with_stats,
        batch_norm_training_with_stats,
    )

    nodes_list = list(graph.nodes)
    order = {n: i for i, n in enumerate(nodes_list)}

    # Collect training batch_norm_backward nodes indexed by (x_node, weight_node).
    bwd_by_key: dict[tuple[Node, Any], list[Node]] = {}
    for n in nodes_list:
        if (
            n.op == "call_function"
            and n.target is tp_ops.batch_norm_backward.default
            and len(n.args) >= 7
            and n.args[5] is True
            and isinstance(n.args[1], Node)
        ):
            bwd_by_key.setdefault((n.args[1], n.args[2]), []).append(n)

    if not bwd_by_key:
        return 0

    def _has_inplace_user(n: Node) -> bool:
        for u in n.users:
            if u.op != "call_function":
                continue
            name = getattr(u.target, "_opname", None) or getattr(u.target, "__name__", "")
            if str(name).endswith("_") or str(name).startswith("copy_"):
                if u.args and u.args[0] is n:
                    return True
        return False

    count = 0
    used_bwd: set[Node] = set()
    for bn_node in nodes_list:
        if (
            bn_node.op != "call_function"
            or bn_node.target is not tp_ops.batch_norm.default
            or len(bn_node.args) < 8
        ):
            continue
        x_node, w_node, b_node, rm_node, rv_node, training, momentum, eps = bn_node.args[:8]
        if training is not True or not isinstance(x_node, Node):
            continue
        cands = [
            b for b in bwd_by_key.get((x_node, w_node), ())
            if b not in used_bwd
            and order[b] > order[bn_node]
            and float(b.args[6]) == float(eps)
        ]
        if not cands:
            continue
        x_val = x_node.meta.get("val")
        bn_val = bn_node.meta.get("val")
        if x_val is None or bn_val is None or not hasattr(x_val, "shape"):
            continue
        try:
            shape = tuple(int(s) for s in x_val.shape)
        except Exception:
            continue
        if len(shape) < 2 or any(s <= 0 for s in shape):
            continue
        has_running = rm_node is not None and rv_node is not None
        batch_count = math.prod([shape[0], *shape[2:]])
        if has_running and (momentum is None or batch_count <= 1):
            continue
        if _has_inplace_user(x_node):
            continue

        channels = shape[1]
        acc_dtype = tp.float32 if x_val.dtype in (tp.float16, tp.bfloat16) else x_val.dtype
        stat_meta = _make_tensor_meta(x_val, (channels,), acc_dtype)

        with graph.inserting_before(bn_node):
            bn_stats = graph.call_function(
                batch_norm_training_with_stats,
                (x_node, w_node, b_node, rm_node, rv_node, momentum, eps),
            )
            bn_stats.meta["val"] = (bn_val, stat_meta, stat_meta)
            out_get = graph.call_function(operator.getitem, (bn_stats, 0))
            out_get.meta.update(bn_node.meta)
            mean_get = graph.call_function(operator.getitem, (bn_stats, 1))
            mean_get.meta["val"] = stat_meta
            rstd_get = graph.call_function(operator.getitem, (bn_stats, 2))
            rstd_get.meta["val"] = stat_meta

        bn_node.replace_all_uses_with(out_get)
        graph.erase_node(bn_node)

        for bwd_node in cands:
            used_bwd.add(bwd_node)
            with graph.inserting_before(bwd_node):
                bwd_new = graph.call_function(
                    batch_norm_backward_with_stats,
                    (bwd_node.args[0], x_node, w_node, mean_get, rstd_get, eps),
                )
                bwd_new.meta.update(bwd_node.meta)
                bwd_new.meta["is_backward"] = True
            bwd_node.replace_all_uses_with(bwd_new)
            graph.erase_node(bwd_node)
        count += 1

    return count


def joint_graph_passes(
    graph: GraphModule,
    input_device: tp.device | None = None,
):
    """
    Run Graph transformations on the joint forwards+backwards graph.
    """
    # The class arrives under another name because this very statement rebinds
    # the plain one: a partial over a name the function also assigns to would
    # read the local before it exists.
    GraphTransformObserver = functools.partial(
        _GraphTransformObserver,
        subsystem="joint_graph_passes",
    )

    lazy_init(input_device)
    count = 0

    # must occur before other passes
    canonicalize_tp_ir_passes(graph)

    for joint_custom_pre_pass in get_custom_graph_passes(config.joint_custom_pre_pass):
        GraphTransformObserver(graph, "joint_custom_pre_pass").apply_graph_pass(
            joint_custom_pre_pass
        )
        count += 1

    from .post_grad import canonicalize_fill_to_full, cse_constant_full, remove_noop_ops

    GraphTransformObserver(graph, "remove_noop_ops").apply_graph_pass(remove_noop_ops)
    count += GraphTransformObserver(
        graph, "canonicalize_fill_to_full"
    ).apply_graph_pass(canonicalize_fill_to_full)
    count += GraphTransformObserver(
        graph, "cse_constant_full"
    ).apply_graph_pass(cse_constant_full)
    count += GraphTransformObserver(
        graph, "lower_permute_backward_to_permute"
    ).apply_graph_pass(lower_permute_backward_to_permute)
    count += GraphTransformObserver(
        graph, "split_linear_bias"
    ).apply_graph_pass(split_linear_bias)
    count += GraphTransformObserver(
        graph, "fuse_cross_entropy_joint"
    ).apply_graph_pass(
        functools.partial(fuse_cross_entropy_joint, input_device=input_device)
    )
    count += GraphTransformObserver(
        graph, "fuse_batch_norm_stats_joint"
    ).apply_graph_pass(
        functools.partial(fuse_batch_norm_stats_joint, input_device=input_device)
    )
    count += GraphTransformObserver(
        graph, "decompose_fp32_sdpa_joint"
    ).apply_graph_pass(
        functools.partial(decompose_fp32_sdpa_joint, input_device=input_device)
    )
    count += GraphTransformObserver(
        graph, "reuse_slogdet_lu_in_backward"
    ).apply_graph_pass(reuse_slogdet_lu_in_backward)
    count += GraphTransformObserver(
        graph, "decompose_euclidean_cdist_backward"
    ).apply_graph_pass(decompose_euclidean_cdist_backward)

    if config.joint_graph_constant_folding:
        GraphTransformObserver(graph, "constant_fold_uniform_value").apply_gm_pass(
            functools.partial(constant_fold_uniform_value, device=input_device)
        )

    if config.pattern_matcher:
        count += early_patterns.apply(graph.graph)

    # Chunking has to happen before pad_mm so the chunking search does not have
    # to see padding.  This backend does not cut the graph into chunks, so the
    # request is refused rather than quietly ignored.
    if config.auto_chunker.enable:
        raise NotImplementedError(
            "automatic chunking is not available in this backend: the graph is "
            "compiled as one piece, so leave TP_AUTO_CHUNKER unset"
        )

    if config.pattern_matcher:
        for i, patterns in enumerate(pass_patterns):
            maybe_count = GraphTransformObserver(
                graph, f"pass_pattern_{i}"
            ).apply_graph_pass(patterns.apply)
            count += maybe_count if maybe_count is not None else 0

    if not config.fallback_random:
        # not trying into the bisector because decomps may have already affected rng reproducibility
        # we'll instead explicitly turn off the config
        count += replace_random_passes(graph)

    for joint_custom_post_pass in get_custom_graph_passes(
        config.joint_custom_post_pass
    ):
        GraphTransformObserver(graph, "joint_custom_post_pass").apply_graph_pass(
            joint_custom_post_pass
        )
        count += 1

    if count:
        stable_topological_sort(graph.graph)
        graph.graph.lint()
        graph.recompile()
    return graph


@register_graph_pattern(
    CallFunction(
        prims.iota,
        KeywordArg("length"),
        start=KeywordArg("start"),
        step=KeywordArg("step"),
        dtype=KeywordArg("dtype"),
        device=KeywordArg("device"),
        requires_grad=KeywordArg("requires_grad"),
    ),
    # pyrefly: ignore [bad-argument-type]
    pass_dict=patterns,
)
def fix_iota_device(match: Match, length, start, step, dtype, device, requires_grad):
    """
    Eager supports:

        tp_ops.index(cuda_tensor, tp.arange(..., device="cpu"))

    But this results in an implicit host-device-copy and breaks cudagraphs.
    Rewrite the arange to use CUDA.
    """
    (node,) = match.nodes
    user_devices = OrderedSet[tp.device]()
    for user in node.users:
        if (
            user.op == "call_function"
            and user.target in (tp_ops.index.Tensor, tp_ops.index_put.default)
            and hasattr(user.meta.get("val"), "device")
        ):
            user_devices.add(_value_device(user.meta["val"]))  # type: ignore[union-attr]
        else:
            return  # bail out

    if len(user_devices) == 1 and "val" in node.meta:
        (user_device,) = user_devices
        if device.type != user_device.type:
            repl = match.graph.call_function(
                prims.iota,
                (length,),
                {
                    "start": start,
                    "step": step,
                    "dtype": dtype,
                    "device": user_device,
                    "requires_grad": requires_grad,
                },
            )
            repl.meta.update(node.meta)
            repl.meta["val"] = repl.meta["val"].to(user_device)
            node.replace_all_uses_with(repl)
            match.erase_nodes()


@register_graph_pattern(
    CallFunction(
        prims.convert_element_type,
        CallFunction(
            prims.convert_element_type,
            KeywordArg("arg"),
            KeywordArg("dtype1"),
        ),
        KeywordArg("dtype2"),
    ),
    # pyrefly: ignore [bad-argument-type]
    pass_dict=patterns,
)
def pointless_convert(match: Match, arg, dtype1: tp.dtype, dtype2: tp.dtype):
    """Remove chain of dtype conversions often created by AMP"""
    graph = match.graph
    node = match.output_node()
    allowed = tp.float16, tp.bfloat16, tp.float32, tp.float64
    arg_val = arg.meta.get("val", None)
    if not isinstance(arg_val, tp.Tensor):
        return

    if arg_val.dtype in allowed and dtype1 in allowed and dtype2 in allowed:
        # A narrower intermediate can be worth materializing before upcasting.
        if dtype1.itemsize < dtype2.itemsize:
            return
        if config.emulate_precision_casts and not _is_lossless_fp_widening_cast(
            arg_val.dtype, dtype1
        ):
            return
        repl = graph.call_function(
            prims.convert_element_type, (arg, dtype2)
        )
        repl.meta.update(node.meta)
        node.replace_all_uses_with(repl)
        match.erase_nodes()


def definitely_equal(
    old_sizes: Sequence[tp.SymInt | int],
    new_sizes: Sequence[tp.SymInt | Node | int],
) -> bool:
    """
    Leverage guard_or_true/false to compare if two lists of int/symint are equal.
    Useful to compare sizes, strides etc.

    Can handle -1 in new_sizes which happens in the size arguments of a
    view op. old_sizes is supposed to be the tensor shape and should not
    contain -1.

    new_sizes can contains graph.Node when dynamic shape is enabled. In that
    case new_sizes[i].meta['val'] contains the real tp.SymInt.
    """

    num_neg1 = 0

    if len(old_sizes) != len(new_sizes):
        return False

    for lhs_item, rhs_item in zip(old_sizes, new_sizes):
        if isinstance(rhs_item, Node):
            rhs_item = rhs_item.meta["val"]

        if not isinstance(lhs_item, (int, tp.SymInt)):
            raise AssertionError(type(lhs_item))
        if not isinstance(rhs_item, (int, tp.SymInt)):
            raise AssertionError(type(rhs_item))

        # It still makes sense to call guard_or_true/false since lhs_item
        # rhs_item are tp.SymInt rather than sympy expressions when
        # dynamic shape is enabled.
        if guard_or_false(lhs_item == rhs_item):
            continue

        if guard_or_true(rhs_item != -1):
            return False

        num_neg1 += 1

        if num_neg1 > 1:
            return False
    return True


@register_graph_pattern(
    CallFunction(tp_ops.view.default, KeywordArg("arg"), KeywordArg("size")),
    # pyrefly: ignore [bad-argument-type]
    pass_dict=early_patterns,
)
def pointless_view(match: Match, arg, size):
    """Remove no-op view"""
    node = match.output_node()
    if not isinstance(node.args[0], Node):
        return
    arg_size = list(node.args[0].meta["val"].shape)  # type: ignore[union-attr]
    if definitely_equal(arg_size, size):
        node.replace_all_uses_with(node.args[0])  # type: ignore[arg-type]
        match.erase_nodes()


@register_graph_pattern(
    CallFunction(
        tp_ops.view.default,
        CallFunction(tp_ops.view.default, KeywordArg("arg"), KeywordArg("size1")),
        KeywordArg("size2"),
    ),
    # pyrefly: ignore [bad-argument-type]
    pass_dict=early_patterns,
)
def pointless_view_pair(match: Match, arg, size1, size2):
    """
    Remove a pair of views that are pointless.
    """
    node = match.output_node()
    arg_size = list(arg.meta["val"].shape)
    if definitely_equal(arg_size, size2):
        node.replace_all_uses_with(arg)
        match.erase_nodes()
        counters["tp"]["removed_pointless_view_pair"] += 1


@register_graph_pattern(
    CallFunction(
        tp_ops.permute.default,
        CallFunction(tp_ops.permute.default, KeywordArg("arg"), KeywordArg("perm1")),
        KeywordArg("perm2"),
    ),
    # pyrefly: ignore [bad-argument-type]
    pass_dict=early_patterns,
)
def pointless_permute_pair(match: Match, arg, perm1, perm2):
    rank = len(perm1)
    if len(perm2) != rank:
        raise AssertionError(f"expected len(perm2) == {rank}, got {len(perm2)}")

    for i in range(rank):
        if perm1[perm2[i]] != i:
            return  # bail out
    node = match.output_node()
    node.replace_all_uses_with(arg)
    match.erase_nodes()


@register_graph_pattern(
    CallFunction(
        tp_ops.bmm,
        Arg(),
        Arg(),
    ),
    # pyrefly: ignore [bad-argument-type]
    pass_dict=patterns,
)
def bmm_to_mm(match: Match, mat1: Node, mat2: Node):
    """Convert bmm to mm when batch size is 1"""
    # See Note [Preserving FlexGEMM body GEMMs].
    if match.output_node().meta.get(_PRESERVE_FLEX_GEMM_GEMM_OP):
        return

    def repl(a, b):
        return tp.mm(a.squeeze(0), b.squeeze(0)).unsqueeze(0)

    if (
        check_device(mat1.meta["val"], mat2.meta["val"], get_gpu_type())
        and statically_known_true(mat1.meta["val"].shape[0] == 1)
        and statically_known_true(mat2.meta["val"].shape[0] == 1)
    ):
        # pyrefly: ignore [bad-argument-type]
        match.replace_by_example(repl, [mat1, mat2])


# When softmax is used with temperature or other scaling, we get the pattern
#
#   scale(x) - scale(x).amax(dim, keepdim=True)
#
# which is expected to be at most zero, but we may end up with numerical
# discrepancies # between the recomputed values of scale(x) inside and out
# of the reduction, # depending on compiler optimizations, e.g. use of fma
# instructions.
#
# Here we replace it with the mathematically equivalent,
#
#   scale(x - x.amax(dim, keepdim=True))
#
# which is more stable as we only compute the scaling once.
#
# NOTE: This pattern must come after fused attention matching!


def _partial_softmax_pattern(linear_func, reverse=False, to_dtype=False):
    # Allow matching inp * other and other * input
    if reverse:
        scaled = CallFunction(
            linear_func, KeywordArg("other"), KeywordArg("inp"), _users=MULTIPLE
        )
    else:
        scaled = CallFunction(
            linear_func, KeywordArg("inp"), KeywordArg("other"), _users=MULTIPLE
        )
    if to_dtype:
        scaled = CallFunction(
            prims.convert_element_type, scaled, KeywordArg("dtype"), _users=MULTIPLE
        )
    amax = CallFunction(
        tp_ops.amax.default, scaled, KeywordArg("dim"), KeywordArg("keepdim")
    )
    return CallFunction(tp_ops.sub.Tensor, scaled, amax)


def _preserve_scaled_softmax_nonfinite_semantics(scaled, stable, dim, keepdim):
    # This pattern also matches the raw scaled - amax(scaled) expression.  Only
    # use the stable form when it preserves that expression's nonfinite behavior.
    original = scaled - tp.amax(scaled, dim=dim, keepdim=keepdim)
    finite_scaled = tp.all(tp.isfinite(scaled), dim=dim, keepdim=True)
    return tp.where(finite_scaled, stable, original)


def _other_is_broadcasted_in_dim(match):
    # Check that the scaling factor is constant across the reduction dim,
    # so scaling doesn't change which index corresponds to the maximum value
    other = match.kwargs["other"]
    if isinstance(other, (int, float)):
        return True

    inp = match.kwargs["inp"]
    if not all(isinstance(x, Node) for x in (inp, other)):
        return False

    inp_example = inp.meta["val"]
    other_example = other.meta["val"]
    if isinstance(other_example, (tp.SymInt, tp.SymFloat)):
        return True

    if not all(isinstance(x, tp.Tensor) for x in (inp_example, other_example)):
        return False

    inp_ndim = inp_example.ndim
    other_shape = other_example.shape
    if inp_ndim < len(other_shape):
        return False

    # Pad other_shape to the same ndim as inp
    other_shape = [1] * (inp_ndim - len(other_shape)) + list(other_shape)

    dim = match.kwargs["dim"]
    if isinstance(dim, int):
        dim = (dim,)

    if any(d >= len(other_shape) for d in dim):
        return False

    return all(statically_known_true(other_shape[d] == 1) for d in dim)


def mul_softmax_pattern(match: Match, *, inp, other, dim, keepdim, dtype=None):
    def repl(inp, other):
        scaled = inp * other
        if dtype is not None:
            scaled = scaled.to(dtype)
            inp = inp.to(dtype)

        sign: int | float | tp.Tensor
        if isinstance(other, (int, float, tp.SymInt, tp.SymFloat)):
            sign = 1 if other >= 0 else -1
        else:
            one = tp.scalar_tensor(1, dtype=inp.dtype, device=inp.device)
            sign = tp.where(other >= 0, one, -one)

        inp = inp * sign
        max_ = tp.amax(inp, dim=dim, keepdim=keepdim)

        stable = (inp - max_) * (sign * other)
        return _preserve_scaled_softmax_nonfinite_semantics(
            scaled, stable, dim, keepdim
        )

    # pyrefly: ignore [bad-argument-type]
    match.replace_by_example(repl, [inp, other])


for reverse, to_dtype in itertools.product((False, True), repeat=2):
    register_graph_pattern(
        _partial_softmax_pattern(tp_ops.mul.Tensor, reverse=reverse, to_dtype=to_dtype),
        # pyrefly: ignore [bad-argument-type]
        pass_dict=pass_patterns[1],
        extra_check=_other_is_broadcasted_in_dim,
    )(mul_softmax_pattern)


def div_softmax_pattern(match: Match, *, inp, other, dim, keepdim, dtype=None):
    def repl(inp, other):
        scaled = inp / other
        if dtype is not None:
            scaled = scaled.to(dtype)
            inp = inp.to(dtype)

        sign: int | float | tp.Tensor
        if isinstance(other, (int, float, tp.SymInt, tp.SymFloat)):
            sign = 1 if other >= 0 else -1
        else:
            one = tp.scalar_tensor(1, dtype=inp.dtype, device=inp.device)
            sign = tp.where(other >= 0, one, -one)

        inp = inp * sign
        max_ = tp.amax(inp, dim=dim, keepdim=keepdim)

        stable = (inp - max_) / (sign * other)
        return _preserve_scaled_softmax_nonfinite_semantics(
            scaled, stable, dim, keepdim
        )

    # pyrefly: ignore [bad-argument-type]
    match.replace_by_example(repl, [inp, other])


for to_dtype in (False, True):
    register_graph_pattern(
        _partial_softmax_pattern(tp_ops.div.Tensor, to_dtype=to_dtype),
        # pyrefly: ignore [bad-argument-type]
        pass_dict=pass_patterns[1],
        extra_check=_other_is_broadcasted_in_dim,
    )(div_softmax_pattern)


def scatter_upon_const_tensor_extra_check(m):
    if not config.optimize_scatter_upon_const_tensor:
        return False
    full_shape = m.kwargs["shape"]
    selector = m.kwargs["selector"]
    dim = m.kwargs["dim"]
    if dim < 0:
        dim += len(full_shape)

    selector_ft = selector.meta["val"]
    if selector_ft.dim() != len(full_shape):
        raise AssertionError(
            f"expected selector_ft.dim() == {len(full_shape)}, got {selector_ft.dim()}"
        )

    for idx, select_sz, full_sz in zip(
        itertools.count(), selector_ft.shape, full_shape
    ):
        if idx == dim:
            continue

        # TODO: the pattern can be updated to support the case that index tensor
        # is shorter. But that will need a more complex condition expression
        # especially for multi-dimensional tensors.
        # Skip it for now.
        if isinstance(full_sz, Node):
            full_sz = full_sz.meta["val"]
        if select_sz < full_sz:
            return False

    # Actually we can support small size larger than 1. It would be a bit
    # tedious. E.g., we load all the index values (not many) and compare
    # them with the position in tensor to decide what value to return.
    return selector_ft.size(dim) == 1


@register_graph_pattern(
    CallFunction(
        tp_ops.scatter.value,
        CallFunction(
            tp_ops.full,
            KeywordArg("shape"),
            KeywordArg("background_val"),
            dtype=KeywordArg("dtype"),
        ),
        KeywordArg("dim"),
        KeywordArg("selector"),
        KeywordArg("val"),  # scalar value
    ),
    # pyrefly: ignore [bad-argument-type]
    pass_dict=patterns,
    extra_check=scatter_upon_const_tensor_extra_check,
)
def scatter_upon_const_tensor(
    match: Match, shape, background_val, dtype, dim, selector, val
):
    """
    Match the pattern of full+scatter into a pointwise operation in joint graph.

    TODO: Right now the scatter value must be a scalar. But we could support it
    when it is a tensor as well.
    """
    from .. import metrics

    # pyrefly: ignore  # bad-assignment
    metrics.num_matches_for_scatter_upon_const_tensor += 1

    # Create a replacement that uses tp.where for the pointwise operation
    def repl_fn(shape, background_val, dim, selector, val):
        # Create a tensor of indices for the scatter dimension
        length = shape[dim]
        indices = tp.arange(length, device=selector.device, dtype=tp.int64)

        # Reshape indices to have size 'length' at dim, then broadcast
        view_shape = [1] * len(shape)
        view_shape[dim] = length
        indices_view = indices.view(*view_shape)

        # Broadcast selector to match full tensor shape
        selector_expanded = selector.expand(shape)

        # Create a mask for where to scatter
        mask = selector_expanded == indices_view

        # Use tp.where to implement the scatter pointwise operation.
        # When val and background_val are Python scalars, tp.where promotes
        # the result to the default floating dtype (float32), which loses the
        # const tensor's dtype. Cast back to dtype so the rewrite preserves
        # tp_ops.scatter.value semantics (the result has self's dtype, with the
        # scalar value cast to it).
        return tp.where(mask, val, background_val).to(dtype)

    # replace the scatter operation with pointwise equivalent
    # pyrefly: ignore [bad-argument-type]
    match.replace_by_example(repl_fn, [shape, background_val, dim, selector, val])
