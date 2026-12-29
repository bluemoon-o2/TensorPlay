"""Lower a captured dispatch-level graph into loop IR buffers.

The walk visits the graph once.  Every operator either has a lowering
(which builds unmaterialized loop nests and views) or becomes a library
call on realized inputs.  A loop nest is materialized when something needs
memory: a library call, a graph output, or a value that is re-read by many
consumers or already carries many reads of its own -- recomputing such a
value in each consumer would cost more than storing it once.
"""

from __future__ import annotations

import contextlib
import collections
import functools
import itertools
import logging
import operator
import os
import re
from collections import defaultdict
from typing import Any

import sympy
import tensorplay as tp
from ....graph.experimental.sympy_functions import FloorDiv, OrderedSet
from tensorplay.utils import _pytree as pytree

from . import config, ir
from .graph_utils import count_flops_graph
from .graph_artifact_cache import publish as _publish_graph_artifact
from .loops import compute_required_storage_length, contiguous_strides
from .utils import (
    gather_origins,
    get_sympy_Expr_dtype,
    has_free_symbols,
    normalize_name,
    SUPPORTED_MKLDNN_DEVICES,
    ValueWithLineMap,
)
from ....graph.interpreter import Interpreter
from tensorplay._higher_order_ops._hop_base import value_device as _value_device
from .codegen.common import FileBackedGraphModule, get_device_op_overrides
from .codegen.cpp_wrapper import CppWrapperCode, CppWrapperModule
from .sizevars import SizeVarAllocator
from .virtualized import V
from .ir import (
    get_device_type,
    Buffer,
    BaseView,
    ComputedBuffer,
    StorageBox,
    Subgraph,
    Constant,
    ConstantBuffer,
    EffectfulKernel,
    NoneAsConstantBuffer,
    ShapeAsConstantBuffer,
    OpaqueMultiOutput,
    OpaqueObjectState,
    # The IR-level external-kernel helper, which owns putting a value in
    # memory.  Distinct from the ``ExternKernel`` below, which is the
    # schedulable node standing for a call to something written elsewhere.
    ExternKernel as IrExternKernel,
    FallbackKernel as IrFallbackKernel,
    MultiOutput,
    MultiOutputLayout,
    assign_origin_node,
    InputBuffer,
    IRNode,
    NonTensorObj,
    Layout,
    FixedLayout,
    Loops,
    Pointwise,
    Reduction,
    ReinterpretView,
    TensorBox,
    View,
)
from .loops import (
    DeferredOps,
    dtype_name,
    Value,
    substitute,
    fresh_symbols,
    record_body,
    set_current_node,
    set_graph,
    set_ops_handler,
)
from .op_lowerings import (
    _record_symbolic_input_source,
    fallback_node_due_to_unsupported_type,
    find_lowering,
    load_lowering_modules,
    target_name,
    user_lowerings,
)

#: A multi-user value is stored once it reads more than this many buffers.
REALIZE_READS_THRESHOLD = 4
#: Any value is stored once its inlined body reads more than this many.
REALIZE_ACC_READS_THRESHOLD = 8
#: ... or once its inlined body holds more operations than this.
REALIZE_OPCOUNT_THRESHOLD = 30


#: Operators a template owns, keyed by the name the graph gives them.
#:
#: An operator is in here only when nothing lowerable answers for it.  A product
#: and a product with a bias are *not* in here, because each has a lowering of
#: its own that collects the candidates and measures them; routing them here as
#: well would be two answers to one call, and which one ran would depend on which
#: had been imported first.
_TEMPLATE_OPERATORS = {
    "conv1d.default": "conv",
    "conv2d.default": "conv",
    "conv3d.default": "conv",
    "convolution.default": "conv",
    "convolution_backward.default": "convolution2d_bwd_input",
    "linear.default": "gemm",
    "matmul.default": "gemm",
    "addmv.default": "gemm",
}
_LINEAR_OPERATOR = "linear.default"


def _device_type_of(x):
    """The type of device a value, a node or a device is on, or None."""

    get_device = getattr(x, "get_device", None)
    if get_device is not None:
        return _device_type_of(get_device())
    if isinstance(x, tp.device):
        return x.type
    if isinstance(x, str):
        return x
    return None


class _IndexCapture:
    """Ops handler that records the single load a view resolves to."""

    def __init__(self):
        #: Why graphs stopped being captured into device graphs, when they
        #: did.  Named rather than a bare flag because what a caller wants to
        #: know is which of the reasons it was, and the reasons differ in
        #: whether anything can be done about them.
        self.disable_cudagraphs_reason: str | None = None
        self.loads = []



    def load(self, name, index):
        self.loads.append((name, index))
        return Value("load", (name, index, None), "float32")

    def __getattr__(self, name):
        raise NotImplementedError(name)


def _affine_coeff(expr, var):
    """The coefficient of ``var`` in an expression that is linear in it.

    A strided view reads element ``i`` of the source at a fixed distance per
    axis, so the index has to be a first-degree polynomial in each axis with a
    coefficient that does not itself mention that axis.  Anything of a higher
    degree, or a coefficient that still refers to the axis, is not a strided
    view and is declined.
    """

    try:
        poly = sympy.Poly(sympy.expand(expr), var)
    except (sympy.PolynomialError, TypeError, ValueError):
        return None
    if (poly.free_symbols - {var}) or poly.total_degree() > 1:
        return None
    return int(poly.coeff_monomial(var))


#: What a graph yields before it has been asked, so that a graph which
#: yields nothing is told apart from a graph that has not been run.
_MISSING = object()

#: What a graph is allowed to yield.  A value is a place memory can be given,
#: something already known without computing it, a shape, a non-tensor, or
#: nothing at all.  A node of any other kind is one this walk has no way to
#: account for, and the cheaper place to be told is where the yield happens.
_allowed_output_types = (
    TensorBox,
    # A view is a window onto memory someone else holds rather than a buffer
    # of its own, and is put in memory by whoever reads it out.
    BaseView,
    Constant,
    type(None),
    ConstantBuffer,
    sympy.Expr,
    sympy.logic.boolalg.Boolean,
    int,
    EffectfulKernel,
    ShapeAsConstantBuffer,
    NonTensorObj,
    OpaqueMultiOutput,
    OpaqueObjectState,
)


class _ModuleOfSteps:
    """Several built steps, entered as one.

    A region may print as more than one kernel, and a caller that asks the region
    for one artifact should not have to know how many kernels that was.  So the
    steps are held together and the result of the region is the result of the
    step that produced it, which is the last one to have run.
    """

    def __init__(self, launches) -> None:
        self._launches = list(launches)
        self.key = "-".join(getattr(l, "key", "") for l in self._launches)
        self.__file__ = getattr(self._launches[-1], "__file__", None)

    def call(self, args: list) -> Any:
        """Run every step over the same arguments, and hand back what came out."""

        result = None
        for launch in self._launches:
            result = launch.call(args)
        return result

    def __call__(self, args: list) -> Any:
        return self.call(args)


#: Operators whose inputs are wanted dense, so padding one of them buys
#: nothing and costs a copy.
_DISLIKE_PADDING = frozenset(
    {
        "convolution",
        "convolution_backward",
        "_scaled_mm",
        "_scaled_mm_v2",
    }
)

#: Operators that produce a fresh buffer, where padding the result rather than
#: the input is what helps.
_LIKE_PADDING = frozenset(
    {
        "var_mean",
        "sum",
        "mean",
        "prod",
        "any",
        "amin",
        "amax",
        "min",
        "max",
        "argmin",
        "argmax",
        "scatter_reduce",
    }
)


def _op_packet_name(node) -> str | None:
    """An operation's name without the form it was called in, if it has one."""

    target = getattr(node, "target", None)
    name = getattr(target, "__name__", None)
    if not isinstance(name, str):
        return None
    return name.split(".")[0]


def may_get_constant_buffer_dtype(constant_buffer) -> Any | None:
    """The element type a shape held in a buffer would have, if it has one.

    A shape is a whole number, so a buffer holding one holds whole numbers; a
    value that is a number but not a whole one is a real number.  What comes
    back is nothing when the expression is a number of some other kind, because
    there is then no type to say.
    """

    import sympy

    if not isinstance(
        constant_buffer, (sympy.Symbol, sympy.Expr, sympy.core.numbers.Integer)
    ):
        raise AssertionError(
            "may_get_constant_buffer_dtype only supports a symbol, an "
            "expression or a whole number"
        )
    if isinstance(constant_buffer, sympy.core.numbers.Integer):
        return tp.int64

    if isinstance(constant_buffer, sympy.Expr):
        return get_sympy_Expr_dtype(constant_buffer)

    if constant_buffer.is_integer:
        return tp.int64
    if constant_buffer.is_float:
        return tp.float32
    return None


def getattr_recursive(obj, target: str):
    """What a dotted path names on a module, saying where the path stops.

    A node names a constant by the path at which the module holds it, and the
    path is several attributes deep, so reading it is walking.  When the walk
    cannot go on, saying how far it got turns a question about a name into a
    question about a prefix that can be looked at.
    """

    target_atoms = target.split(".")
    attr_itr = obj
    for i, atom in enumerate(target_atoms):
        if not hasattr(attr_itr, atom):
            raise RuntimeError(
                f"Node referenced nonexistent target {'.'.join(target_atoms[:i])}"
            )
        attr_itr = getattr(attr_itr, atom)
    return attr_itr


def get_user_visible_output_strides(g) -> dict:
    """The strides each output a caller reads is recorded as having had.

    A graph says which of its results a caller reads and what strides those
    had before anything was computed for them, and those strides are what a
    compiled result is measured against: a result that came back with
    different strides is a different result, even where the elements are the
    same.
    """

    ret: dict = {}
    output_nodes = g.find_nodes(op="output")
    if not output_nodes:
        return ret
    output_node = output_nodes[0]
    if "user_visible_output_idxs" not in output_node.meta:
        return ret

    if not hasattr(output_node.args[0], "op"):
        output_node_args = output_node.args[0]
    else:
        output_node_args = output_node.args

    for idx, node in enumerate(output_node_args):
        if hasattr(node, "op") and idx in output_node.meta["user_visible_output_idxs"]:
            ret[node] = output_node.meta["original_output_strides"][idx]
    return ret


def extend_user_visible_output_strides(user_visible_outputs: dict) -> dict:
    """The outputs a caller reads, plus the views leading up to them.

    A caller reads a result, not the chain of windows that produced it, but
    whether the chain may be padded is decided per node, so the nodes on the
    way there are marked as read too.
    """

    result: dict = {**user_visible_outputs}
    queue = [*result.keys()]
    visited = set(queue)
    while queue:
        current = queue.pop()
        if _op_packet_name(current) in _VIEW_PACKETS and current.args:
            base = current.args[0]
            if hasattr(base, "op") and base not in visited:
                result.setdefault(base, None)
                visited.add(base)
                queue.append(base)
    return result


#: Operations that hand back a window onto memory rather than a buffer.
_VIEW_PACKETS = frozenset(
    {
        "view",
        "reshape",
        "permute",
        "transpose",
        "expand",
        "squeeze",
        "unsqueeze",
        "slice",
        "select",
        "flatten",
        "unflatten",
        "t",
    }
)


def mark_nodes_dislike_padding(g, user_visible_output_strides: dict) -> None:
    """Say which nodes must not have their inputs padded.

    A convolution and its backward want their input dense, so padding one costs
    a copy and gains nothing, while padding usually helps a reduction.  Which
    nodes those are is found by walking the graph backwards: a node that dislikes
    padding passes it to everything it reads, except to a reduction, which is
    the thing padding is for.
    """

    if not config.comprehensive_padding:
        return

    extended = extend_user_visible_output_strides(user_visible_output_strides)
    for cur in reversed(g.nodes):
        name = _op_packet_name(cur)
        if name in _DISLIKE_PADDING:
            cur.meta["dislike_padding"] = True
        if cur.meta.get("dislike_padding", False):
            for prior in cur.all_input_nodes:
                prior_name = _op_packet_name(prior)
                if prior_name is None:
                    continue
                if prior_name not in _LIKE_PADDING:
                    prior.meta["dislike_padding"] = True
        # Only a node someone reads is decided this way.  A reduction writes a
        # fresh buffer whose strides are already settled, so marking it would
        # stop its inputs being padded for a reason that does not apply to it.
        if not config.pad_outputs and cur in extended and name not in _LIKE_PADDING:
            cur.meta["dislike_padding"] = True


log = logging.getLogger(__name__)


# A region records a convolution under the name it was called by -- the
# rank-specific forward calls and the gradient calls a backward region is
# made of -- as well as under the general one.
_CONVOLUTION_TARGET_PREFIXES = (
    "tp.convolution.",
    "tp.conv1d.",
    "tp.conv2d.",
    "tp.conv3d.",
    "tp.conv1d_grad_input.",
    "tp.conv1d_grad_weight.",
    "tp.conv2d_grad_input.",
    "tp.conv2d_grad_weight.",
    "tp.conv3d_grad_input.",
    "tp.conv3d_grad_weight.",
)


# Calls run by the framework whose result keeps the order of a channels-last
# operand, so they are handed their activations in that order.
_LAYOUT_KEEPING_FALLBACKS = frozenset({"group_norm", "group_norm_backward"})

# Framework calls that must not be executed speculatively while probing output
# strides (random draws advance generator state, collectives synchronize across
# ranks, host/control calls carry side effects, and index/pivot-driven kernels
# read uninitialized empty device buffers out of bounds).
_UNPROBEABLE_FALLBACK_OPS = frozenset({
    "rand", "rand_like", "randn", "randn_like", "randint", "randint_like",
    "randperm", "bernoulli", "dropout", "native_dropout", "_fused_dropout",
    "normal", "uniform", "exponential", "cauchy", "geometric", "log_normal",
    "multinomial", "poisson", "rrelu", "rrelu_with_noise",
    "all_reduce", "all_gather", "all_gather_into_tensor",
    "reduce_scatter", "reduce_scatter_tensor",
    "all_to_all", "all_to_all_single", "broadcast", "barrier",
    "wait_tensor", "send", "recv",
    "print", "record_stream", "item", "_local_scalar_dense",
    "_assert_scalar", "_assert_tensor_metadata", "_assert_async",
    "_enter_autocast", "_exit_autocast", "_set_grad_enabled", "control_deps",
    "linalg_lu_solve", "lu_solve", "lu_unpack", "linalg_ldl_solve",
    "embedding_bag", "_embedding_bag", "_embedding_bag_forward_only",
    "segment_reduce", "_segment_reduce_backward",
    "ctc_loss", "_ctc_loss", "_ctc_loss_backward",
})


def _is_convolution_node(node) -> bool:
    """Whether a node is a convolution or one of a convolution's gradients."""
    if node.op != "call_function":
        return False
    if node.target is tp.ops.tp.convolution.default:
        return True
    return str(node.target).startswith(_CONVOLUTION_TARGET_PREFIXES)


def _node_device_type(node) -> str | None:
    """The device kind of the value a node stands for, when it is known."""
    val = node.meta.get("val") if hasattr(node, "meta") else None
    device = getattr(val, "device", None)
    return getattr(device, "type", None)


def _load_python_wrapper(wrapper_code: ValueWithLineMap, attrs: dict[str, Any]):
    """Write what was printed, and load it back as something callable.

    The text is written to a file under a key derived from it, and the file is
    found again by that key, so a program printed twice is loaded once.  Which
    source line each part of it came from is carried along with it, so that a
    failure inside the program can be reported against the line of the region
    that produced it rather than against the line of the program it was
    printed into.
    """

    from .codecache import PyCodeCache

    linemap = [(line_no, node.stack_trace) for line_no, node in wrapper_code.line_map]
    key, path = PyCodeCache.write(wrapper_code.value)
    return PyCodeCache.load_by_key_path(key, path, linemap=linemap, attrs=attrs)


def _build_cpp_wrapper(wrapper_code: CppWrapperCode):
    """Compile the generated C++ wrapper into a shared object.

    The wrapper text is written to the code cache under a key derived from its
    content and the compiler flags, built with the same host toolchain used for
    generated host kernels, and loaded with ctypes.  The returned module
    aliases graph input tensors and allocates output and intermediate buffers
    on every call.
    """

    import ctypes
    import os

    from .codecache import write
    from .cpp_builder import CppBuilder, cpp_wrapper_build_options

    options = cpp_wrapper_build_options()
    key, source_path = write(
        wrapper_code.value,
        "cpp",
        extra=options.command(["<sources>"], "<output>").__repr__(),
    )
    output_path = os.path.join(os.path.dirname(source_path), f"{key}.so")
    builder = CppBuilder(
        name=os.path.basename(output_path),
        sources=[source_path],
        options=options,
        output_dir=os.path.dirname(source_path),
    )
    if not os.path.exists(output_path):
        builder.build()

    lib = ctypes.CDLL(output_path)
    call_fn = lib.call
    call_fn.restype = None
    call_fn.argtypes = [ctypes.c_void_p, ctypes.POINTER(ctypes.c_long)]
    call_stream_fn = None
    set_triton_kernel_fn = None
    if wrapper_code.uses_cuda:
        call_stream_fn = lib.call_stream
        call_stream_fn.restype = None
        call_stream_fn.argtypes = [
            ctypes.c_void_p,
            ctypes.POINTER(ctypes.c_long),
            ctypes.c_void_p,
        ]
        set_triton_kernel_fn = lib.tp_set_triton_kernel
        set_triton_kernel_fn.restype = None
        set_triton_kernel_fn.argtypes = [
            ctypes.c_int,
            ctypes.c_void_p,
            ctypes.c_uint,
            ctypes.c_uint,
            ctypes.c_uint64,
            ctypes.c_int,
            ctypes.c_int,
            ctypes.c_int,
            ctypes.c_int,
        ]
    return CppWrapperModule(
        call_fn,
        wrapper_code,
        so_path=output_path,
        call_stream_fn=call_stream_fn,
        set_triton_kernel_fn=set_triton_kernel_fn,
    )


def realize_region(
    wrapper_code: object,
    constants: dict[str, Any] | None = None,
    opaque_value_type_classes: dict[str, Any] | None = None,
    torchbind_constants: dict[str, Any] | None = None,
):
    """The callable module a printed wrapper stands for.

    A wrapper is built through the route its own kind names: a Python wrapper
    is written and imported, a C++ wrapper is compiled and loaded.  The values
    the program reads by name are bound into the module it becomes, which is
    why they travel with the stored artifact rather than being looked up from
    the module again.
    """

    if isinstance(wrapper_code, ValueWithLineMap):
        return _load_python_wrapper(
            wrapper_code,
            {
                **(constants or {}),
                **(torchbind_constants or {}),
                **(opaque_value_type_classes or {}),
            },
        )
    if isinstance(wrapper_code, CppWrapperCode):
        return _build_cpp_wrapper(wrapper_code)
    raise NotImplementedError(f"Unrecognized wrapper code type: {type(wrapper_code)}")


class GraphLowering(Interpreter):
    def __init__(
        self,
        graph_module,
        example_inputs,
        *,
        shape_env=None,
        cpp_wrapper: bool = False,
        aot_mode: Any = None,
        extern_node_serializer: Any = None,
        is_inference: bool = False,
        is_backward: bool = False,
        layout_opt: bool | None = None,
        name: str | None = None,
    ):
        # The walk this region is read by is the ordinary one: a node at a
        # time, each handed to the method named by what it is.  Everything the
        # region's own values need from the walk -- the graph, the module the
        # constants are read out of, where the values so far are kept -- is
        # therefore set up before anything of the region's own is recorded,
        # since a value recorded against a walk that is not this one would be
        # recorded against nothing.
        load_lowering_modules()
        super().__init__(graph_module)
        self.name = "GraphLowering" if name is None else name
        #: The operations a node in the region named is computed by the
        #: framework rather than by a kernel, recorded by the name it is called
        #: under so that a later step can ask whether a given name is one.
        #: Which input has been reached, counting from zero.  What a donated
        #: input is decided by where it falls, so the count is kept rather
        #: than recomputed from the node table each time it is asked for.
        #: The node being lowered right now, or nothing.  A generator that
        #: writes code for a node asks about the region rather than being
        #: handed the node, and a few of its decisions are about the node: a
        #: view the program wrote should not be padded, and a call that came
        #: from a particular place should say so in what is generated.
        self.current_node: Any = None
        self.placeholder_idx = 0
        self.removed_operations: OrderedSet = OrderedSet()
        #: Which input a shape expression was read from, so a wrapper can bind
        #: that expression to the element it was read out of.  Recorded by
        #: expression rather than by input, because the same expression read
        #: from two inputs needs only one of them bound.
        self.symbolic_input_sources: dict = {}
        # Which shape the values are described against, kept rather than taken
        # from whichever graph happens to be current: a region compiled on its
        # own is asked about shapes that the region it came from already knows,
        # and asking the current graph would answer for that one instead.
        self.shape_env = shape_env
        # Whether the region is being compiled to stand on its own rather than to
        # be part of something larger, which decides what it may assume about
        # what surrounds it.
        self.aot_mode = aot_mode
        self.extern_node_serializer = extern_node_serializer
        self.is_inference = is_inference
        self.is_backward = is_backward
        # The name of each value the region is handed, in the order it is handed
        # them.  A caller that compiled symbols knows them by name and a compiled
        # artifact is called with them by position, so the two have to be able to
        # say which is which.
        self.graph_input_names: list[str] = []
        # Which inputs must be checked for the alignment a wide read needs.
        # Named by position rather than left to every caller, because a value
        # that is read several at a time has to be aligned whichever of the
        # ways of reading it is used, and which ways are used is not known when
        # the inputs are first seen.
        self.inputs_to_check: list[int] = []
        # A value a kernel was handed that the kernel reads as a view of
        # something else.  Kept beside the graph rather than passed to the
        # kernel, because the kernel is written against the value and the view
        # is how that value was reached -- and a view that has been flattened
        # into the value is a view of the wrong bytes.
        self._cutedsl_capture_nodes: dict = {}
        #: The graphs read off the program, by the name they were read under.
        #: Kept so that the same graph read twice is lowered once -- two copies
        #: would be two regions computing the same thing, and nothing else in
        #: the region would know they were the same.
        self.seen_subgraphs: dict = {}
        self.graph_module = graph_module
        # The module a constant is read out of.  A node names a constant as an
        # attribute path, and that path means nothing without the module it is
        # relative to -- which is this region's own while this region is being
        # read, and the subgraph's while a subgraph's nodes are being read into
        # this one.
        self.module = graph_module
        # What strides each output a caller reads is recorded as having had, and
        # which nodes must not have their inputs padded because of it.
        self.user_visible_output_strides = get_user_visible_output_strides(
            graph_module.graph
        )
        mark_nodes_dislike_padding(
            graph_module.graph, self.user_visible_output_strides
        )
        self.user_visible_nodes = self._user_visible_nodes(graph_module.graph)
        # The module whose constants a constant node reads, which is this region's
        # own while it is being lowered and the subgraph's while a subgraph's
        # nodes are being lowered into it.  A node names a constant as an
        # attribute path, and the path means nothing without the module it is
        # relative to.
        self.example_inputs = list(example_inputs)
        #: The name this region's finished artifact is stored under, when it
        #: was lowered under one.  A region lowered as part of another region
        #: has none: what is stored belongs to a region a caller can reach.
        self.artifact_key: str | None = None
        #: Source needed to rebuild the dynamic-shape input guard when the
        #: stored artifact is loaded without lowering.
        self.artifact_guard_sources: dict | None = None
        # The buffers in the order they were made, and the same ones by name.
        # Both are kept because one question asks which order things were made
        # in and the other asks what a name refers to, and either can be asked
        # often enough that answering one from the other would be wasteful.
        self.buffers: list[Any] = []
        self.operations: list[Any] = []
        self.graph_inputs: dict = {}
        #: Where in its storage each tensor input starts.  The pointer a region
        #: is handed already points there, so an offset a call names from the
        #: start of the storage has this taken off.
        self.graph_input_storage_offsets: dict[str, Any] = {}
        self.constants: dict[str, Any] = {}
        self._embedded_tensor_constants: dict[int, TensorBox] = {}
        #: What each constant is, described without reading it -- so that two
        #: compilations can be compared without holding the values, and so that
        #: a constant can be recognised as one already compiled.
        self.constant_reprs: dict[str, str] = {}
        #: The name the program gave each constant, by the name it was given
        #: here.  Kept so that a report about a constant can name it the way
        #: the program named it rather than the way this compiler spells it.
        self.allocated_constant_name: dict[str, str] = {}
        # Names of the buffers whose contents are overwritten after the fact,
        # and who reads each.
        self.mutated_buffers: set[str] = set()
        self.name_to_users: dict = collections.defaultdict(list)
        self.name_to_op: dict[str, Any] = {}
        self.lists: dict[str, list] = {}
        # The same buffers by name, which is how anything that was handed a
        # name finds what the name refers to.
        self.name_to_buffer: dict[str, Any] = {}
        self.buffer_layout_constraints: dict[str, Any] = {}
        # What each dependency moves, kept because the same ones are asked
        # about over and over while deciding what to materialize.
        self.dep_size_hint_cache: dict = {}
        # This region's own name, which every name inside it is qualified with.
        # Set from the constructor argument above when one was given.
        # Which devices this region computes on, and which of each, and which
        # node each device was first needed for.
        self.device_types: set = set()
        self.device_idxs: set = set()
        self.device_node_mapping: dict = {}
        self.graph_outputs: list[Any] = []
        # The shape environment of the region, and the questions asked of it.
        self.sizevars = SizeVarAllocator(shape_env)
        # Whether the layouts here may be chosen rather than taken as they are
        # given, which is what makes a call of the kind that gains from a
        # particular layout be laid out for it.
        self.layout_opt = (
            layout_opt
            if layout_opt is not None
            else self.decide_layout_opt(
                graph_module, is_inference=is_inference
            )
        )
        # How many calls were laid out with their channels last because the
        # layouts were being chosen.  Read afterwards to see how much of the
        # program's traffic that choice accounted for, which is the only way to
        # tell whether it was worth making.
        self.num_channels_last_conv = 0
        # The nodes whose values are held channels-last, worked out from the
        # graph before any node is lowered.  A node is on the list when a
        # convolution reads or writes it, or when one of its users is on the
        # list, so that a conv -> norm -> activation -> conv chain keeps one
        # layout throughout instead of copying after every norm and again
        # before the next convolution.
        self.nodes_prefer_channels_last = (
            self._find_nodes_prefer_channels_last()
            if self.layout_opt
            else OrderedSet()
        )
        # Names the region used and then gave up on.  A lookup that finds one
        # of these is a lookup of something that does not exist, which is a
        # mistake in the caller rather than a missing entry.
        self.removed_buffers: set[str] = set()
        self.inplaced_to_remove: set[str] = set()
        # Buffers whose contents are not aligned, so a kernel may not assume
        # an aligned access to one of them.
        self.unaligned_buffers: set[str] = set()
        # The values as they arrived, before anything was written over them: a
        # program that hands over a value it is finished with is recorded that
        # way, and what it handed over is this.
        self.graph_inputs_original: dict = {}
        #: The graph inputs that stand in for a value rather than holding one.
        #: Recorded by name as they are found, because whether one is such is
        #: asked again later and the answer is about the graph, not the call.
        self.zero_dim_cpu_tensor_list: OrderedSet[str] = OrderedSet()
        #: A buffer's extents after it was padded, where something padded it.
        #: A buffer is described by its own extents unless it was made bigger
        #: than what it holds, and then the size asked about is the bigger one.
        self.buffer_to_padded_size: dict[str, list[int]] = {}
        # Values bound from the surrounding program, which are referred to by
        # name rather than copied into the generated code.
        self.torchbind_constants: dict = {}
        # Values that this region writes to, and which of the program's own
        # values those were.
        self.mutated_inputs: set[str] = set()
        self.mutated_input_idxs: list = []
        # Dependencies the program asked for beyond what the arithmetic implies:
        # ones that only say an order, and ones that must be waited for.
        self.additional_buffer_deps: dict = collections.defaultdict(list)
        self.additional_star_deps: dict = collections.defaultdict(list)
        # Buffers whose memory must not be handed to one kernel to write while
        # another reads it, and the group each belongs to.
        self.never_reuse_buffers: set[str] = set()
        self.comm_buffers: dict[str, Any] = {}
        # The last call of each kind that changes something outside its own
        # values, so that the next one of that kind can be placed after it.
        self.effectful_ops: dict = {}
        # Calls that were run through to rather than written out, and the
        # features this backend can be asked whether it has.
        self.fallback_ops: list = []
        # The pieces of this region that are compiled on their own.
        # Whether values made only of constants are made by running the
        # operations rather than while the code is being written.
        self.use_runtime_constant_folding = False
        # Hands out a name per scratch buffer a kernel asks for.
        self.workspace_id = itertools.count()
        # The wrapper the code is emitted for, when there is one.  A kernel
        # that needs a size computed outside itself asks the wrapper to do it.
        self.wrapper_code = None
        # Which kind of wrapper, since what a kernel may ask of it depends:
        # code that is run directly is handed values, and code that is
        # compiled is handed the C++ that stands for them.
        self.cpp_wrapper = cpp_wrapper
        self.graph_wrapper = False
        # The scheduler, once the region has one.  A name that was written in
        # place stands for the buffer that was really written, and the mapping
        # is the scheduler's to answer.
        self.scheduler = None
        self.no_fuse_buffer_names: OrderedSet[str] = OrderedSet()
        #: The names every kernel printed under, kept as they are printed so
        #: that a kernel can be found by the name it actually has.
        self.all_codegen_kernel_names: OrderedSet[str] = OrderedSet()
        #: Values carried alongside the region that the printed program is
        #: handed as module attributes, so that the printed program does not
        #: have to be handed them again by whoever called it.
        self.torchbind_constants: dict[str, Any] = {}
        self.opaque_value_type_classes: dict[str, Any] = {}
        self.mutation_real_name: dict = {}
        # A region whose output node holds one value returns that value, not a
        # one-element sequence, so the compiled region matches its capture.
        self.single_output = True
        self._counter = 0
        self.current_device = None
        # What each node has been lowered to, by the node itself.  Kept on the
        # region rather than inside the walk because a subgraph's nodes are
        # lowered into this same region, and a value produced by one of them
        # is read by a node of the region just as a value produced by the
        # region's own node is.
        self.env: dict[Any, Any] = {}
        # Produces a node's value from the values its arguments name, and is
        # installed by the walk; a caller that lowers nodes itself needs it
        # before the walk has run.
        # The node being lowered right now, published for the duration of a
        # lowering call so that anything below it can ask which one without it
        # being passed down through every call that might want to.
        # Whether the walk has run, so that a second request for a built form
        # does not walk an already settled region again.
        self._walked = False
    def _graph_input_named(self, name: str):
        """The input a name belongs to, if this graph has one by that name.

        The inputs are kept in the order they were declared rather than by
        name, so a name is looked for by walking them; a graph has a handful of
        inputs, and a name that is not one of them was never declared.
        """

        for buf in self.graph_inputs_original.values():
            if buf is not None and getattr(buf, "name", None) == name:
                return buf
        return None

    def try_get_buffer(self, buffer_name: str):
        """What a name refers to, or nothing if it refers to nothing.

        Three kinds of thing can be named here and all three are asked: a
        buffer this region made, a value it was given, and a constant lifted
        out of the program.  A constant is described on the spot rather than
        looked up, because the value it stands for is what describes it and
        asking for that value is cheaper than keeping a second description.
        """

        if buffer_name in self.name_to_buffer:
            return self.name_to_buffer[buffer_name]
        if buffer_name in self.graph_inputs:
            return self.graph_inputs[buffer_name]
        if buffer_name in self.constants:
            data = self.constants[buffer_name]
            return ConstantBuffer(
                name=buffer_name,
                layout=FixedLayout(
                    data.device, data.dtype, *self.static_sizes_strides(data)
                ),
            )
        return None

    def get_buffer(self, buffer_name: str):
        """What a name refers to, and a refusal when it refers to nothing.

        A caller holding a name is about to read through it, so a name that
        names nothing is reported here rather than answered with something
        that would fail further along.
        """

        buf = self.try_get_buffer(buffer_name)
        if buf is not None:
            return buf
        raise RuntimeError(f"Failed to find buffer matching name {buffer_name}")

    def is_unspec_arg(self, name: str) -> bool:
        """Whether this input stands in for a value rather than holding one.

        Asked by name rather than told, because a caller holding a name is
        deciding how to pass the value on, and a kernel handed a stand-in as
        though it were a tensor would read a number out of a shape.
        """

        buf = self._graph_input_named(name)
        if buf is not None and buf.get_numel() == 1 and len(buf.get_size()) == 0:
            if get_device_type(buf) == "cpu":
                return True
        return name in self.zero_dim_cpu_tensor_list



    @contextlib.contextmanager
    def set_current_node(self, node):
        """Say which node is being lowered, and go back to saying none."""

        previous = self.current_node
        self.current_node = node
        try:
            yield node
        finally:
            self.current_node = previous

    # -- registry ---------------------------------------------------------
    def add_device_info(self, device) -> None:
        """Note that this region computes on a device, and which one.

        Which devices and which of each are kept apart, because a wrapper has to
        place things on each device a region touches, and one that touched two
        devices of the same kind is not the same as one that touched the same
        device twice.  The node a device was first seen on is kept as well, so
        that a message about it can say where it came from.
        """

        self.device_types.add(device.type)
        if device.index is not None:
            self.device_idxs.add(device.index)
        if V.graph.current_node and device not in self.device_node_mapping:
            self.device_node_mapping[device] = V.graph.current_node

    def static_sizes_strides(self, ex):
        """The shape and the strides of a value, as whole numbers.

        A value whose shape is already known is described by whole numbers
        rather than by expressions, which is what lets a kernel be written
        against a shape that can be read at compile time.  Chiefly what the
        weights of a region are described by.
        """

        size = [sympy.Integer(i) for i in ex.size()]
        stride = [sympy.Integer(i) for i in ex.stride()]
        return size, stride

    def symbolic_sizes_strides_storage_offset(self, ex, source):
        """Describe an input layout with symbols and inferred stride products."""

        from tensorplay.graph.experimental.sym_node import SymNode

        sizes, strides, offset = self.shape_env.create_symbolic_sizes_strides_storage_offset(ex, source)
        def expression(value):
            return value.expr if isinstance(value, SymNode) else sympy.sympify(value)
        return [expression(v) for v in sizes], [expression(v) for v in strides], expression(offset)

    def get_training_phase(self) -> str:
        """Which of the three passes over a region this is.

        Said by the region rather than worked out where it is needed, because
        what a printer writes depends on it: a region being run is written one
        way, a region being trained is written with what it will be trained
        from, and a region being trained from is written differently again.
        """

        if self.is_inference:
            return "inference"
        if self.is_backward:
            return "backward"
        return "forward"

    @staticmethod
    def decide_layout_opt(gm, *, is_inference: bool) -> bool:
        """Whether this region's layouts are ours to choose.

        A region holding no call of the kind that gains from a particular
        layout is not one where choosing would pay, so the question is asked of
        the region rather than answered once for the process.  What the answer
        turns on is the shape of those calls: how many there are against how
        much work the region holds, whether the shapes are known, and the
        proportions of each call -- grouped calls and calls whose incoming
        channels exceed their outgoing ones are the two that a layout of this
        kind is measured to hurt, and calls with few channels are the one it
        does not help.
        """
        if not config.layout_optimization:
            return False

        if config.force_layout_optimization:
            return True

        conv_nodes = [
            n for n in gm.graph.nodes if n.target is tp.ops.tp.convolution.default
        ]

        if not conv_nodes:
            # A region records a convolution under the name it was called by.
            # On the cpu those calls land on the same engine the general call
            # does, so a region made of them is laid out the same way.
            named = [n for n in gm.graph.nodes if _is_convolution_node(n)]
            if named and all(
                _node_device_type(arg) in SUPPORTED_MKLDNN_DEVICES
                for n in named
                for arg in n.args[:3]
                if isinstance(arg, tp.graph.Node)
            ):
                conv_nodes = named

        nconv = len(conv_nodes)

        if nconv == 0:
            return False

        # For cpu backend and mkldnn enabled, we always use channels_last for better performance.
        if (
            tp.backends.mkldnn.enabled
            and tp.backends.mkldnn.is_available()
            and all(
                _value_device(n.args[idx].meta["val"]).type in SUPPORTED_MKLDNN_DEVICES
                for n in conv_nodes
                for idx in [0, 1]
            )
        ):
            return True

        if (
            not is_inference
            and not config.conv_channels_last_float32_training
            and all(
                getattr(n.args[1].meta.get("val"), "dtype", None) == tp.float32
                for n in conv_nodes
                if len(n.args) > 1
            )
        ):
            log.debug("Skip layout opt for a single-precision training region")
            return False

        # A region holding little besides these calls is one where the layout
        # is not what the time goes on, so it is not chosen.
        if len(list(gm.graph.nodes)) >= 300 * nconv:
            log.debug("Skipped layout opt because only a few conv")
            return False

        if any(
            has_free_symbols(n.args[idx].meta["val"])
            for n in conv_nodes
            for idx in [0, 1]
        ):
            log.debug(
                "Skipped layout opt because the extents are not all known"
            )
            return False

        def is_grouped(n: Any) -> bool:
            meta_val = n.args[1].meta["val"]  # type: ignore[union-attr, operator]
            if not isinstance(meta_val, tp.Tensor):
                raise AssertionError(f"Expected tp.Tensor, got {type(meta_val)}")
            return n.args[-1] > 1 and meta_val.size(1) > 1  # type: ignore[union-attr, operator]

        def is_in_out_channel(n) -> bool:
            return (
                n.args[1].meta["val"].size(0) * 2 <= n.args[1].meta["val"].size(1)  # type: ignore[union-attr, operator]
                and n.args[1].meta["val"].size(2) > 1  # type: ignore[union-attr, operator]
            )

        def is_small_channel(n: Any) -> bool:
            return (
                n.args[1].meta["val"].size(0) <= 64  # type: ignore[union-attr, operator]
                and n.args[1].meta["val"].size(1) <= 64  # type: ignore[union-attr, operator]
            )

        # only grouped convolutions benchmarked as slower in conv samples for inference only
        if is_inference:
            flop_counts: dict[str, float] = defaultdict(float)
            for node in conv_nodes:
                counted_flops = count_flops_graph(node)
                if counted_flops is None:
                    continue

                if is_grouped(node):
                    node_type = "grouped"
                elif is_small_channel(node):
                    node_type = "small"
                elif is_in_out_channel(node):
                    node_type = "in_out"
                else:
                    node_type = "default"

                flop_counts[node_type] += counted_flops
            else:
                log.debug("Conv inputs meta not found")

            # Average measured cost of the channels-last layout against the
            # default one, per kind of call; below one is a speedup.  A whole
            # region's work is weighed by how much of it is each kind, so a
            # region that is mostly calls the layout helps is taken, and one
            # that is mostly calls it hurts is not.
            GROUPED_MULTIPLIER = 1.358
            DEFAULT_MULTIPLIER = 0.823
            IN_OUT_MULTIPLIER = 0.725
            SMALL_MULTIPLIER = 0.783

            total_flops = sum(flop_counts.values())
            # TODO - get different values per hardware
            weighted_flops = (
                flop_counts["grouped"] * GROUPED_MULTIPLIER
                + flop_counts["small"] * SMALL_MULTIPLIER
                + flop_counts["in_out"] * IN_OUT_MULTIPLIER
                + flop_counts["default"] * DEFAULT_MULTIPLIER
            )
            do_layout_opt = weighted_flops <= total_flops
            if not do_layout_opt:
                log.debug(
                    "Skipped layout opt in inference because weighted flops indicate slowdown, default: %d, channels last: %d",
                    total_flops,
                    weighted_flops,
                )
            return do_layout_opt

        # Channels last layout can dramatically hurt grouped conv perf. E.g.
        # Conv with arguments like
        #   {"input_shape": [32, 224, 112, 112], "weight_shape": [224, 112, 3, 3],
        #    "stride": [2, 2], "padding": [1, 1], "groups": 2}
        # slows down 31x using channels last..

        # But a lot of timm models use depthwise separable convolution which will
        # result in grouped convolution with in-channel size == 1.
        # For those grouped convolution, channels last still helps a lot.
        # E.g.
        # Conv with arguments
        #   {"input_shape": [128, 58, 56, 56], "weight_shape": [58, 1, 3, 3],
        #    "stride": [2, 2], "padding": [1, 1], "groups": 58}
        # get 1.86x speedup with channels last layout.
        #
        # The following heuristics skip using channels-last if the model contains
        # grouped convolution with in-channels > 1.
        if any(map(is_grouped, conv_nodes)):
            log.debug(
                "Skip layout opt because found grouped convolution with >1 in_channels!"
            )
            return False

        # For some models that contain convolution with larger in-channel than out-channel, applying
        # channels last hurts performance.
        # A call whose incoming channels exceed its outgoing ones is one this
        # layout is measured to hurt, however few of them there are.
        if any(map(is_in_out_channel, conv_nodes)):
            log.debug(
                "Skip layout opt because some convolutions have smaller out_channel"
            )
            return False

        # Calls this narrow throughout are ones the layout does not help.
        if all(map(is_small_channel, conv_nodes)):
            log.debug("Skip layout opt because all convolution channels are too small")
            return False

        return True

    def _find_nodes_prefer_channels_last(self) -> OrderedSet:
        """The nodes whose values are best held channels-last.

        A node is on the list when a convolution reads or writes it, or when
        one of its users is on the list.  The second rule is what keeps an
        indirect input to a convolution in the same layout: without it, a
        conv -> norm -> activation -> conv chain would copy the norm's output
        back to the default layout and then copy it again into channels-last
        before the next convolution.

        The graph is walked backwards first so that every node feeding a
        convolution is marked, then forwards so that downstream nodes of a
        channels-last producer stay in the same layout instead of mixing
        layouts inside a backward kernel.
        """

        gm = self.graph_module
        blocked = (tp.ops.tp.bmm.default,)
        output_set: OrderedSet = OrderedSet()
        last_conv = None
        for n in reversed(list(gm.graph.nodes)):
            if _is_convolution_node(n):
                output_set.add(n)
                if last_conv is None:
                    last_conv = n
                continue
            if n.target in blocked:
                continue
            for user in n.users:
                if user in output_set:
                    output_set.add(n)
                    break

        # A second pass adds the downstream users of the marked nodes, which
        # keeps mixed layouts out of backward kernels.  Propagation stops at
        # the last convolution, which is where the channels-last chain ends.
        for n in gm.graph.nodes:
            if last_conv is not None and n == last_conv:
                break
            if n in output_set:
                for user in n.users:
                    if user.target in blocked:
                        continue
                    output_set.add(user)
        return output_set

    @property
    def fake_mode(self):
        return V.fake_mode

    def qualify_name(self, name: str) -> str:
        """Put this region's own name in front of a name of a thing inside it.

        Two regions in one program would otherwise both have a buffer zero, and
        the two would be told apart by nothing.
        """

        if self.name is not None:
            return f"{self.name}_{name}"
        return name

    def register_operation(self, op):
        """Record an operation, and give it the name it is referred to by."""

        if op.operation_name is not None:
            raise AssertionError(f"Operation registered twice: {op}")
        name = self.qualify_name(f"op{len(self.operations)}")
        self.operations.append(op)
        self.name_to_op[name] = op
        op.operation_name = name
        return name

    def register_buffer(self, buffer, *, set_name: bool = False) -> str:
        """Record a buffer, and give it the name it is referred to by."""

        name = self.qualify_name(f"buf{len(self.buffers)}")
        self.buffers.append(buffer)
        self.name_to_buffer[name] = buffer
        device = buffer.get_device()
        if (
            device is not None
            and not (
                isinstance(buffer, ComputedBuffer)
                and buffer.is_zero_elements()
                and device == tp.device("cpu")
            )
        ):
            self.add_device_info(device)

        if set_name:
            buffer.name = name
        return name

    def register_operation_list(self, operation_names: list) -> str:
        name = self.qualify_name("list_" + "_".join(operation_names))
        self.lists[name] = operation_names
        return name

    def register_users_of(self, node_output) -> None:
        """Note who reads a value, so that writing over it can wait for them.

        Whoever reads a value has to run before anything overwrites it, and
        that is only knowable if the readers were recorded when the read was
        made.
        """

        def register(value):
            if isinstance(value, (list, tuple)):
                for x in value:
                    register(x)
            if isinstance(value, TensorBox):
                for read_name in value.get_read_names():
                    self.name_to_users[read_name].append(value)

        register(node_output)

    def get_output_names(self) -> list:
        """The names of the values this region hands back.

        What the program is given is not the buffers themselves but the names
        they were given, since it is those names that everything downstream
        refers to.
        """

        return [
            buf.get_name()
            for buf in self.graph_outputs
            if not isinstance(buf, (ir.NoneAsConstantBuffer, ShapeAsConstantBuffer))
        ]

    def has_feature(self, device, feature) -> bool:
        """Whether this backend can do a particular thing on a device.

        A caller asks before relying on something, and an answer of no is a
        legitimate answer rather than a missing one, since a feature is only
        present on the devices and configurations that have it.
        """

        from .codegen.common import BackendFeature

        if not isinstance(feature, BackendFeature):
            raise AssertionError(
                f"Expected BackendFeature, got {type(feature)}"
            )
        return feature in self._backend_features_of(_device_type_of(device))

    @functools.cached_property
    def _backend_features_of(self):
        """What the emitter of each device type can express, asked of it once
        per region."""

        from .codegen.common import get_backend_features

        return functools.lru_cache(None)(get_backend_features)

    def warn_fallback(self, kernel_name: str) -> None:
        """Note that a call is being run through to rather than written out.

        Which calls those were is worth knowing afterwards: each one is a
        place where the shape of the result was worked out by running the
        operation rather than by looking at it.
        """

        self.fallback_ops.append(kernel_name)

    def _collect_written(self) -> tuple[set, set]:
        cached = getattr(self, "_written_cache", None)
        if cached is not None:
            return cached
        from tensorplay.graph import Node

        from .graph_utils import get_node_storage

        from tensorplay.library import CustomOpDef as _CustomOpDef, OpOverload as _OpOverload

        written_storages: set = set()
        written_nodes: set = set()

        def _record(item) -> None:
            if isinstance(item, Node):
                written_nodes.add(item)
                storage = get_node_storage(item)
                if storage is not None:
                    written_storages.add(storage)

        for node in self.module.graph.nodes:
            if node.op not in ("call_function", "call_method"):
                continue
            out_kw = node.kwargs.get("out")
            if out_kw is not None:
                for item in out_kw if isinstance(out_kw, (list, tuple)) else (out_kw,):
                    _record(item)
            if node.op == "call_method":
                mname = str(node.target)
                if mname.endswith("_") and not mname.startswith("__") and node.args:
                    _record(node.args[0])
                continue
            _lib_op = (
                node.target.op_def
                if isinstance(node.target, _OpOverload)
                else node.target
                if isinstance(node.target, _CustomOpDef)
                else None
            )
            if _lib_op is not None and _lib_op.mutates_args:
                import inspect as _inspect

                _k_fn = next(iter(_lib_op._kernels.values()), None)
                _bound_nodes: dict[str, Any] = {}
                if _k_fn is not None:
                    try:
                        _bound_nodes = dict(
                            _inspect.signature(_k_fn)
                            .bind_partial(*node.args, **node.kwargs)
                            .arguments
                        )
                    except TypeError:
                        pass
                _matched = False
                for _mname in _lib_op.mutates_args:
                    _val = _bound_nodes.get(_mname)
                    for item in _val if isinstance(_val, (list, tuple)) else (_val,):
                        if isinstance(item, Node):
                            _record(item)
                            _matched = True
                if not _matched:
                    for item in node.args:
                        if isinstance(item, Node):
                            _record(item)
                            break
                continue
            schema = getattr(node.target, "_schema", None)
            arguments = getattr(schema, "arguments", None)
            if arguments and getattr(schema, "is_mutable", False):
                for position, argument in enumerate(arguments):
                    alias = getattr(argument, "alias_info", None)
                    if alias is None or not getattr(alias, "is_write", False):
                        continue
                    value = (
                        node.args[position]
                        if position < len(node.args)
                        else node.kwargs.get(argument.name)
                    )
                    for item in value if isinstance(value, (list, tuple)) else (value,):
                        _record(item)
                continue
            op_name = str(
                getattr(node.target, "_opname", None)
                or getattr(node.target, "__name__", "")
            ).split(".", 1)[0]
            if (
                op_name.endswith("_")
                and not op_name.startswith("__")
                and node.args
            ):
                _record(node.args[0])
        self._written_cache = (written_storages, written_nodes)
        return self._written_cache

    def written_storages(self) -> set:
        """The memory this region's operations write into, by storage."""

        return self._collect_written()[0]

    def written_nodes(self) -> set:
        """Graph nodes directly written in place within this region."""

        return self._collect_written()[1]

    def mark_buffer_mutated(self, name: str) -> None:
        """Record that a buffer's contents are overwritten, and let its readers finish.

        Everyone who read the value that is about to be replaced has to have run
        first, and realizing them here is what forces that to happen before the
        write rather than after.
        """

        if not isinstance(name, str):
            raise AssertionError(f"Expected str, got {type(name)}")
        self.mutated_buffers.add(name)

        if name not in self.name_to_users:
            return

        for user in self.name_to_users[name]:
            user.realize()

    def get_dep_size_hint(self, dep, count_bytes: bool = True) -> int:
        """How much a dependency moves, guessed where it can be.

        This is a hint and nothing rests on it but a decision about whether
        materializing a value is worth it, so a dependency whose extent is not
        known counts as nothing rather than as a wrong number.  The answers are
        kept, because the same dependencies are asked about repeatedly.
        """

        if (dep, count_bytes) not in self.dep_size_hint_cache:
            res = 0
            inp = self.graph_inputs.get(dep.name)
            if isinstance(inp, NonTensorObj):
                self.dep_size_hint_cache[(dep, count_bytes)] = 0
                return 0
            try:
                if (
                    not dep.has_unbacked_symbols()
                    or self.sizevars.all_unbacked_explicitly_hinted(dep.get_numel())
                ):
                    if count_bytes:
                        res = dep.numbytes_hint()
                    else:
                        res = dep.numel_hint()
            except KeyError:
                # A dependence on something that is not in the region is not an
                # error here; it simply has no size to report.
                pass
            self.dep_size_hint_cache[(dep, count_bytes)] = res
        return self.dep_size_hint_cache[(dep, count_bytes)]

    def get_allocation_size(self, node):
        """The extents a buffer is allocated with.

        These are not always the extents it was described with: a buffer whose
        layout was padded to suit the machine is allocated at the padded size,
        and it is that size the allocator has to satisfy.
        """

        if isinstance(node, TensorBox):
            node = node.data
        if isinstance(node, StorageBox):
            node = node.data
        if (
            isinstance(node, ComputedBuffer)
            and node.name in self.buffer_to_padded_size
        ):
            return self.buffer_to_padded_size[node.name]
        else:
            return node.get_size()

    def get_allocation_storage_size(self, node):
        """How much memory a buffer occupies, given its extents and its strides.

        The extents alone do not say: a buffer may start partway into its
        allocation, and its elements may be spread out rather than packed.  So
        the length is settled from the extents, the stride and the offset
        together, which is the smallest length that covers every element.
        """

        layout = node.get_layout()
        size = self.get_allocation_size(node)  # consider inplace padding
        stride = layout.stride
        offset = layout.offset
        return compute_required_storage_length(size, stride, offset)

    def get_dtype(self, buffer_name: str):
        """The element type of a named buffer, as the code generators see it.

        A generator asks for a type by name because that is all it was handed,
        and the name may belong to a stored result, to something the region was
        given, or to a constant lifted out of the module.  A name that is
        really a view of another buffer is answered from the buffer it views,
        since the view does not carry a type of its own.
        """

        if buffer_name in self.constants:
            return self.constants[buffer_name].dtype
        # A name that was written to rather than read from is answered by what
        # was written to, which is a different name again whenever the write
        # went into a buffer that was already there.
        if (
            hasattr(self.scheduler, "mutation_real_name")
            and buffer_name in self.scheduler.mutation_real_name
        ):
            mutated_buf = self.scheduler.mutation_real_name[buffer_name]
            if mutated_buf in self.name_to_buffer:
                return self.name_to_buffer[mutated_buf].get_dtype()
            if mutated_buf in self.graph_inputs:
                return self.graph_inputs[mutated_buf].get_dtype()
        if buffer_name in self.name_to_buffer:
            return self.name_to_buffer[buffer_name].get_dtype()
        for buf in self.graph_inputs_original.values():
            if buf.get_name() == buffer_name:
                return buf.get_dtype()
        m = re.match(r"(as_strided|reinterpret_tensor)\(([a-zA-Z0-9_]+),", buffer_name)
        if m:
            return self.get_dtype(m.group(1))
        raise KeyError(f"could not find {buffer_name}")

    def get_numel(self, buffer_name: str):
        """How many elements a named buffer holds.

        A buffer this region made is asked directly.  A constant is asked
        through the value it stands for, which is known even where no buffer
        was made for it.  A name that is none of those was never declared, and
        saying so is better than answering zero and letting a kernel be shaped
        to nothing.
        """

        if buffer_name in self.constants:
            return self.constants[buffer_name].numel()
        if buffer_name in self.name_to_buffer:
            buf = self.name_to_buffer[buffer_name]
            if not buf.has_tensor_output():
                return 1
            return buf.get_numel()
        if buffer_name in self.graph_inputs:
            return self.graph_inputs[buffer_name].get_numel()
        raise KeyError(f"could not find {buffer_name}")

    def _get_output_names(self, graph_outputs):
        """What each of a region's outputs is called where it is handed back.

        Most outputs are named after the buffer they were written into, which
        is a name the whole compiler already agrees on.  Two kinds are not: an
        output standing for the absence of a value, and one standing for a
        shape, have no buffer behind them, so each is given a name of its own
        -- counted, so that a region with two of either gives them two names.
        """

        names = []
        shape_counter = itertools.count(0)
        none_counter = itertools.count(0)
        for node in graph_outputs:
            if isinstance(node, NoneAsConstantBuffer):
                names.append(f"{self.name}_none{next(none_counter)}")
            elif isinstance(node, ShapeAsConstantBuffer):
                names.append(f"{self.name}_shape{next(shape_counter)}")
            else:
                names.append(node.get_name())
        return names

    def get_current_device_or_throw(self):
        """The device being emitted for, and a refusal when there is none.

        Code that allocates memory has to know where the memory goes, and a
        region that has not said which device it is on cannot have that
        answered for it.
        """

        if self.current_device is None:
            raise RuntimeError("Trying to get current device but it is not set")
        return self.current_device

    @contextlib.contextmanager
    def set_current_device(self, device):
        """The device a generator is writing code for, for the duration of it.

        A generator emits code without threading a device through every call,
        so the one it is currently emitting for is held here instead, and the
        previous one is put back when it is done.
        """

        previous = self.current_device
        self.current_device = device
        try:
            yield device
        finally:
            self.current_device = previous

    def register_welford(self, reduction: Reduction):
        """One welford loop nest, two stored results: mean and m2."""

        size = tuple(reduction.ranges)
        layout = FixedLayout(reduction.device, reduction.dtype, size, contiguous_strides(size))
        mean = ComputedBuffer(name=None, layout=layout, data=reduction)
        m2 = ComputedBuffer(
            name=None,
            layout=FixedLayout(
                reduction.device, reduction.dtype, size, contiguous_strides(size)
            ),
            data=reduction,
        )
        m2.welford_parent = mean
        m2.welford_index = 1
        mean.welford_siblings = [m2]
        for b in (mean, m2):
            self.register_buffer(b, set_name=True)
        self.register_operation(mean)
        self.register_operation(m2)
        return mean, m2

    # -- realization ------------------------------------------------------
    def realize_input(self, box: TensorBox, *, allow_shared: bool = False):
        """A buffer or a strided view of one, fit for a library call.

        A value that had nowhere to live is given a buffer here, and what
        comes back is that buffer rather than the box it was held in: a
        library call and a caller both want somewhere to read from, and the
        box only says what would be computed, not where it would be.

        When ``allow_shared`` is set, a read-only realization that a library
        call already made for the same value and layout is reused instead of
        computing the value again.
        """

        node = IrExternKernel.realize_input(box, allow_shared=allow_shared)
        # A value that had nowhere to live is given a buffer, and what a
        # caller wants back is where it now lives rather than the box that
        # holds it: a library call and a graph output both read from memory.
        if isinstance(node, TensorBox):
            # Still held in a box, so the box is what has to be given a buffer;
            # a value walked into memory rather than read as a window arrives
            # here, and a caller reading it wants the buffer it landed in.
            node.realize()
            return self.get_buffer(node.get_name())
        inner = node.data if isinstance(node, TensorBox) else node
        if isinstance(inner, StorageBox):
            inner.realize()
            return self.get_buffer(inner.get_name())
        return node

    # -- library calls ----------------------------------------------------
    def _template_for(self, node, realized_args):
        """The template that owns this operator, if any."""

        from .templates import template_for

        name = target_name(node.target)
        if template_for(_TEMPLATE_OPERATORS.get(name, "")) is None:
            return None
        return template_for(_TEMPLATE_OPERATORS[name])

    def _template_meta(self, node, realized_args, kwargs, template_name):
        """What the template needs to know about this call.

        The template owns its result and its validity, so what is recorded here
        is the call's operands and the properties a configuration is matched
        against -- not an inferred output.
        """

        name = target_name(node.target)
        out_val = node.meta.get("val")
        meta: dict[str, Any] = {
            "operator": name,
            "out_size": tuple(int(s) for s in out_val.shape) if _is_tensor(out_val) else (),
            "out_dtype": getattr(out_val, "dtype", None),
            "device": getattr(out_val, "device", None),
            "requires_grad": bool(getattr(out_val, "requires_grad", False)),
            "operand_positions": tuple(
                i for i, a in enumerate(realized_args) if isinstance(a, Buffer)
            ),
            # The arguments that are not tensors, so a probe can be run
            # through the same operator with a different operand feed.
            "arg_templates": tuple(
                a for a in realized_args if not isinstance(a, Buffer)
            ),
            "call_method": node.op == "call_method",
        }
        operands = [
            realized_args[i]
            for i in meta["operand_positions"]
            if i < len(realized_args)
        ]
        if operands:
            first = operands[0]
            meta["operand_dtype"] = dtype_name(first.get_dtype())
            meta["operand_sizes"] = tuple(
                tuple(int(s) for s in buffer.get_size()) for buffer in operands
            )
        # Which feed position holds which operand, and whether the second one
        # arrives the way a linear layer's weight does.
        meta["operand_specs"] = tuple(
            (position, None) for position in range(len(operands))
        )
        if template_name == "conv":
            # A convolution's result depends on its geometry, so the template
            # is told the geometry rather than left to infer the extent.
            meta["stride"] = _ints(kwargs.get("stride"))
            meta["padding"] = _ints(kwargs.get("padding"))
            meta["dilation"] = _ints(kwargs.get("dilation"))
            meta["groups"] = int(kwargs.get("groups", 1))
            meta["transposed"] = bool(kwargs.get("transposed", False))
            weight = operands[1] if len(operands) > 1 else None
            if weight is not None:
                meta["kernel_size"] = tuple(int(k) for k in weight.get_size()[2:])
        if name == _LINEAR_OPERATOR:
            meta["b_transposed"] = True
        if len(operands) > 2:
            meta["bias_spec"] = (2, None)
        return meta

    @staticmethod
    def _layout_of(val, strides=None):
        """Where the elements of a traced result sit.

        ``strides`` replaces the traced strides when the call was run on
        operands laid out the way this region lays them out and answered with
        another arrangement.

        The offset is always zero: the buffer a call's result is held in is
        the tensor the call returned, whose first element is where its data
        begins.  A view returned at an offset into its base already starts
        there, and counting the base's offset again would read past it.
        """

        return FixedLayout(
            _value_device(val), val.dtype,
            tuple(int(s) for s in val.shape),
            tuple(int(s) for s in (val.stride() if strides is None else strides)),
            0,
        )

    @staticmethod
    def _extract_probe_layout(value):
        """Extract lightweight (shape, dtype, stride) metadata from a probe output.

        Strips tensor storage references immediately so probing never retains
        device allocations past the probe call.
        """

        if _is_tensor(value):
            if hasattr(value, "defined") and not value.defined():
                return None
            return (
                tuple(int(s) for s in value.shape),
                value.dtype,
                tuple(int(s) for s in value.stride()),
            )
        if isinstance(value, (list, tuple)):
            return tuple(GraphLowering._extract_probe_layout(v) for v in value)
        return None

    @staticmethod
    def _can_probe_fallback(node) -> bool:
        """Whether calling ``node.target`` on empty inputs is side-effect-free."""

        if node.op != "call_function":
            return False
        target = node.target
        from tensorplay.library import (
            CustomOpDef as _CustomOpDef,
            OpOverload as _LibOpOverload,
        )

        if isinstance(target, (_CustomOpDef, _LibOpOverload)):
            return False
        if hasattr(node, "is_impure") and node.is_impure(impure_random=True):
            return False
        schema = ir._parsed_schema(target)
        if schema is not None and (
            schema.is_mutable or ir._schema_mutates_and_returns_first_arg(schema)
        ):
            return False
        op_name = target_name(target)
        base_name = op_name.split(".", 1)[0]
        if base_name.endswith("_") or base_name in _UNPROBEABLE_FALLBACK_OPS:
            return False
        target_text = str(target)
        if "c10d" in target_text or "distributed" in target_text:
            return False
        namespace = getattr(target, "namespace", None)
        if namespace is not None:
            return namespace in ("tp", "prims", "stax")
        module_name = getattr(target, "__module__", "") or ""
        return module_name == "tensorplay" or module_name.startswith("tensorplay.")

    def _probe_fallback_result(self, node, tensor_args, other_args, unflatten):
        """Determine runtime output strides for a pure framework fallback call.

        Shape propagation may run on meta stand-ins whose backend layout policy
        differs from the target execution device (for example, dense transposed
        meta strides vs. row-major device allocations on non-contiguous inputs),
        and lowering may also realize operands with strides different from the
        traced example. Running a pure built-in operator once on empty operands
        with their realized strides yields exact target-backend output strides
        without retaining the temporary probe tensors.
        """

        if not self._can_probe_fallback(node):
            return None
        from . import unbacked as _unbacked

        if _unbacked.operands_read_unbacked(tensor_args):
            return None
        if tensor_args and all(
            getattr(x.get_device(), "type", None) == "meta" for x in tensor_args
        ):
            return None
        try:
            for x in tensor_args:
                if ir.is_storage_and_layout(x):
                    ir.as_storage_and_layout(x, freeze=True)
            example = []
            for x in tensor_args:
                if not isinstance(x, ir.BaseView) and x.get_name() in self.constants:
                    example.append(self.constants[x.get_name()])
                else:
                    example.append(
                        ir.ir_node_to_tensor(x, replace_symbols_with_hints=True)
                    )
            resolved_other = [
                int(self.sizevars.optimization_hint(a))
                if isinstance(a, sympy.Basic)
                else a
                for a in other_args
            ]
            args, kwargs = unflatten(example, resolved_other)
            from tensorplay.compiler._core.aot_autograd import _disable_autocast

            with tp.no_grad(), _disable_autocast():
                raw_result = node.target(*args, **kwargs)
            return self._extract_probe_layout(raw_result)
        except Exception:
            return None

    @staticmethod
    def _probed_strides(val, probed, item, path=()):
        """The probed strides of one traced result, when the probe has it."""

        cursor = probed
        try:
            for index in path:
                cursor = cursor[index]
        except (TypeError, IndexError, KeyError):
            return None
        if not _is_tensor(item) or cursor is None:
            return None
        if _is_tensor(cursor):
            probed_shape = tuple(int(s) for s in cursor.shape)
            probed_dtype = cursor.dtype
            probed_stride = tuple(int(s) for s in cursor.stride())
        elif (
            isinstance(cursor, tuple)
            and len(cursor) == 3
            and isinstance(cursor[0], tuple)
            and isinstance(cursor[2], tuple)
        ):
            probed_shape, probed_dtype, probed_stride = cursor
        else:
            return None
        if probed_shape != tuple(int(s) for s in item.shape):
            return None
        if probed_dtype != item.dtype:
            return None
        return probed_stride

    def _broadcast_symbolic_sizes(self, left, right):
        """The shape two shapes broadcast to, keeping symbolic extents."""

        output = []
        for x, y in reversed(list(itertools.zip_longest(reversed(left), reversed(right), fillvalue=sympy.S.One))):
            if self.sizevars.is_size_one_or_false(y):
                output.append(x)
            elif self.sizevars.is_size_one_or_false(x):
                output.append(y)
            else:
                self.sizevars.check_equals(x, y)
                output.append(y if len(sympy.expand(y).free_symbols) < len(sympy.expand(x).free_symbols) else x)
        return tuple(output)

    def _matmul_symbolic_sizes(self, left, right):
        """The result shape of a product of two values, keeping symbols."""

        left = list(left)
        right = list(right)
        if not left or not right:
            return None
        if len(left) == 1 and len(right) == 1:
            self.sizevars.check_equals(left[0], right[0])
            return ()
        left_1d = len(left) == 1
        right_1d = len(right) == 1
        if left_1d:
            left = [sympy.S.One, *left]
        if right_1d:
            right = [*right, sympy.S.One]
        self.sizevars.check_equals(left[-1], right[-2])
        left_batch = left[:-2]
        right_batch = right[:-2]
        if left_batch and right_batch:
            batch = self._broadcast_symbolic_sizes(left_batch, right_batch)
        else:
            batch = tuple(left_batch or right_batch)
        sizes = list(batch) + [left[-2], right[-1]]
        if left_1d:
            del sizes[-2]
        if right_1d:
            del sizes[-1]
        return tuple(sizes)

    def _is_statically_contiguous(self, arg) -> bool:
        """Whether ``arg`` is statically known to have dense row-major strides."""

        if not isinstance(arg, IRNode):
            return False
        try:
            sizes = tuple(arg.get_size())
            strides = tuple(arg.get_stride())
        except (AttributeError, NotImplementedError):
            return False
        expected = contiguous_strides(sizes)
        if len(strides) != len(expected):
            return False
        for sz, st, exp in zip(sizes, strides, expected):
            if self.sizevars.statically_known_equals(sz, 1):
                continue
            if not self.sizevars.statically_known_equals(st, exp):
                return False
        return True

    @staticmethod
    def _is_cuda_reduced_precision_sdpa_operand(arg) -> bool:
        """Whether ``arg`` is a CUDA float16/bfloat16 tensor whose fused SDPA
        kernel may emit sequence-major or fused-QKV strides."""

        if not isinstance(arg, IRNode):
            return False
        try:
            dev = arg.get_device()
            dtype = arg.get_dtype()
        except (AttributeError, NotImplementedError):
            return False
        return (
            dev is not None
            and getattr(dev, "type", None) == "cuda"
            and dtype in (tp.float16, tp.bfloat16)
        )

    @staticmethod
    def _has_symbolic_dims(sizes) -> bool:
        return any(
            isinstance(s, sympy.Basic) and bool(s.free_symbols) for s in sizes
        )

    @staticmethod
    def _match_sdpa_symbolic_strides(sym_sizes, concrete_shape, concrete_stride):
        """Infer symbolic SDPA output strides from a concrete hint layout."""

        if (
            len(sym_sizes) != len(concrete_shape)
            or len(concrete_shape) != len(concrete_stride)
        ):
            return None

        def _matches(expected_concrete) -> bool:
            for sz, st, exp in zip(concrete_shape, concrete_stride, expected_concrete):
                if int(sz) == 1:
                    continue
                if int(st) != int(exp):
                    return False
            return True

        c_shape = tuple(int(s) for s in concrete_shape)
        if _matches(contiguous_strides(c_shape)):
            return contiguous_strides(sym_sizes)
        if len(sym_sizes) == 4:
            _, ch, ct, cd = c_shape
            _, sh, st, sd = sym_sizes
            # Sequence-major layout: (B, T, H, D).transpose(1, 2)
            if _matches((ct * ch * cd, cd, ch * cd, 1)):
                return (st * sh * sd, sd, sh * sd, sympy.S.One)
            # Fused QKV slice layout: (B, T, 3, H, D).select(2, i).transpose(1, 2)
            if _matches((3 * ct * ch * cd, cd, 3 * ch * cd, 1)):
                return (3 * st * sh * sd, sd, 3 * sh * sd, sympy.S.One)
        return None

    def _infer_sdpa_symbolic_layouts(
        self, sym_shapes, tensor_outputs, probed_result
    ):
        """Build symbolic ``(sizes, strides)`` tuples for SDPA outputs using
        probed concrete strides when available (falling back to traced values)."""

        if len(sym_shapes) == 1:
            probed_items = (probed_result,)
        elif isinstance(probed_result, (tuple, list)):
            probed_items = tuple(probed_result)
        else:
            probed_items = ()
        layouts = []
        for idx, (sym_sizes, tv) in enumerate(zip(sym_shapes, tensor_outputs)):
            if len(sym_sizes) != len(tv.shape):
                return None
            c_shape = tuple(int(s) for s in tv.shape)
            c_stride = tuple(int(s) for s in tv.stride())
            if idx < len(probed_items) and probed_items[idx] is not None:
                p_entry = probed_items[idx]
                if (
                    isinstance(p_entry, tuple)
                    and len(p_entry) == 3
                    and isinstance(p_entry[0], tuple)
                    and not isinstance(p_entry[1], tuple)
                    and isinstance(p_entry[2], tuple)
                    and len(p_entry[0]) == len(sym_sizes)
                ):
                    c_shape = tuple(int(s) for s in p_entry[0])
                    c_stride = tuple(int(s) for s in p_entry[2])
            sym_strides = self._match_sdpa_symbolic_strides(
                sym_sizes, c_shape, c_stride
            )
            if sym_strides is None:
                return None
            layouts.append((sym_sizes, sym_strides))
        return layouts

    def _fallback_symbolic_layout(
        self, node, realized_args, realized_kwargs=None, probe_fn=None
    ):
        """Symbolic layouts for a call whose result layout is known by rule.

        A call handed to the framework has no lowering to compute its result
        shape, so its recorded example would otherwise fix every axis to the
        size it had while the region was traced. The rules here express those
        axes in terms of the operands instead, keeping an input's symbolic
        extent symbolic through the call. One entry is returned for each tensor
        output, in the order the outputs appear; a call with no rule still uses
        its recorded layout with its operand extents guarded.
        """

        name = target_name(node.target)
        val = node.meta.get("val")
        if name == "_make_per_tensor_quantized_tensor.default":
            if not _is_tensor(val) or not val.is_contiguous():
                return None
            if not realized_args or not isinstance(realized_args[0], IRNode):
                return None
            sizes = tuple(realized_args[0].get_size())
            if len(sizes) != len(val.shape):
                return None
            return [(sizes, contiguous_strides(sizes))]
        if name == "_quantized_weight_prepack.default":
            outputs = val if isinstance(val, (list, tuple)) else (val,)
            tensor_outputs = [v for v in outputs if _is_tensor(v)]
            if len(tensor_outputs) != 2 or not all(
                v.is_contiguous() for v in tensor_outputs
            ):
                return None
            if not realized_args or not isinstance(realized_args[0], IRNode):
                return None
            weight_sizes = tuple(realized_args[0].get_size())
            if not weight_sizes:
                return None
            out_features = weight_sizes[0]
            reduction = sympy.S.One
            for extent in weight_sizes[1:]:
                reduction = reduction * extent
            padded = ((reduction + 31) // 32) * 32
            packed_sizes = (out_features, padded)
            offsets_sizes = (out_features,)
            return [
                (packed_sizes, contiguous_strides(packed_sizes)),
                (offsets_sizes, contiguous_strides(offsets_sizes)),
            ]
        if name in ("matmul.default", "matmul", "bmm.default", "mm.default"):
            if not _is_tensor(val) or not val.is_contiguous():
                return None
            if len(realized_args) < 2 or not all(
                isinstance(arg, IRNode) for arg in realized_args[:2]
            ):
                return None
            sizes = self._matmul_symbolic_sizes(
                realized_args[0].get_size(), realized_args[1].get_size()
            )
            if sizes is None or len(sizes) != len(val.shape):
                return None
            return [(sizes, contiguous_strides(sizes))]
        if name in ("linear.default", "linear"):
            if not _is_tensor(val) or not val.is_contiguous():
                return None
            if len(realized_args) < 2 or not all(
                isinstance(arg, IRNode) for arg in realized_args[:2]
            ):
                return None
            input_sizes = tuple(realized_args[0].get_size())
            weight_sizes = tuple(realized_args[1].get_size())
            if not input_sizes or len(weight_sizes) != 2:
                return None
            self.sizevars.check_equals(input_sizes[-1], weight_sizes[1])
            sizes = (*input_sizes[:-1], weight_sizes[0])
            if len(sizes) != len(val.shape):
                return None
            return [(sizes, contiguous_strides(sizes))]
        if name in ("pad", "pad.default"):
            if not _is_tensor(val) or not val.is_contiguous():
                return None
            if len(realized_args) < 2 or not isinstance(realized_args[0], IRNode):
                return None
            pad = realized_args[1]
            if not isinstance(pad, (list, tuple)) or len(pad) % 2:
                return None
            input_sizes = list(realized_args[0].get_size())
            if len(pad) > 2 * len(input_sizes):
                return None
            sizes = list(input_sizes)
            for offset in range(len(pad) // 2):
                axis = len(sizes) - 1 - offset
                sizes[axis] = sizes[axis] + sympy.sympify(
                    pad[2 * offset]
                ) + sympy.sympify(pad[2 * offset + 1])
            if len(sizes) != len(val.shape):
                return None
            return [(tuple(sizes), contiguous_strides(sizes))]
        if name in ("softmax.default", "softmax", "_softmax"):
            if not _is_tensor(val) or not val.is_contiguous():
                return None
            if not realized_args or not isinstance(realized_args[0], IRNode):
                return None
            sizes = tuple(realized_args[0].get_size())
            if len(sizes) != len(val.shape):
                return None
            return [(sizes, contiguous_strides(sizes))]
        if name in (
            "adaptive_avg_pool2d.default",
            "adaptive_avg_pool2d",
            "_adaptive_avg_pool2d",
        ):
            if not _is_tensor(val) or not val.is_contiguous():
                return None
            if len(realized_args) < 2 or not isinstance(realized_args[0], IRNode):
                return None
            input_sizes = tuple(realized_args[0].get_size())
            output_size = (
                realized_args[1]
                if len(realized_args) > 1
                else (realized_kwargs or {}).get("output_size")
            )
            if isinstance(output_size, int):
                spatial = (output_size, output_size)
            elif isinstance(output_size, (list, tuple)) and len(output_size) == 2:
                spatial = tuple(sympy.sympify(size) for size in output_size)
            else:
                return None
            if len(input_sizes) < 2:
                return None
            sizes = (*input_sizes[:-2], *spatial)
            if len(sizes) != len(val.shape):
                return None
            return [(sizes, contiguous_strides(sizes))]
        if name == "_quantized_packed_run.default":
            if not _is_tensor(val) or not val.is_contiguous():
                return None
            if len(realized_args) < 13 or not isinstance(realized_args[0], IRNode):
                return None
            input_node = realized_args[0]
            weight_sizes = realized_args[6]
            stride, padding, dilation, groups = realized_args[9:13]
            if (
                not isinstance(weight_sizes, (list, tuple))
                or len(weight_sizes) != 2
                or stride or padding or dilation
                or int(groups) != 1
            ):
                return None
            input_sizes = tuple(input_node.get_size())
            if len(input_sizes) != 2 or len(val.shape) != 2:
                return None
            out_features = weight_sizes[0]
            if not isinstance(out_features, sympy.Basic) and int(val.shape[1]) != int(out_features):
                return None
            sizes = (input_sizes[0], out_features)
            return [(sizes, contiguous_strides(sizes))]
        if name in (
            "_scaled_dot_product_attention_with_lse.default",
            "_scaled_dot_product_flash_attention_for_cpu.default",
        ):
            outputs = val if isinstance(val, (list, tuple)) else (val,)
            tensor_outputs = [v for v in outputs if _is_tensor(v)]
            if len(tensor_outputs) != 2:
                return None
            if len(realized_args) < 3 or not all(
                isinstance(arg, IRNode) for arg in realized_args[:3]
            ):
                return None
            q_sizes = tuple(realized_args[0].get_size())
            v_sizes = tuple(realized_args[2].get_size())
            if len(q_sizes) < 3 or len(v_sizes) < 3:
                return None
            out_sizes = (*q_sizes[:-1], v_sizes[-1])
            lse_sizes = q_sizes[:-1]
            if len(out_sizes) != len(tensor_outputs[0].shape) or len(
                lse_sizes
            ) != len(tensor_outputs[1].shape):
                return None
            is_symbolic = self._has_symbolic_dims((*out_sizes, *lse_sizes))
            needs_probe = (
                (
                    name == "_scaled_dot_product_attention_with_lse.default"
                    and self._is_cuda_reduced_precision_sdpa_operand(realized_args[0])
                )
                or not all(v.is_contiguous() for v in tensor_outputs)
                or not self._is_statically_contiguous(realized_args[0])
            )
            if not needs_probe:
                return [
                    (out_sizes, contiguous_strides(out_sizes)),
                    (lse_sizes, contiguous_strides(lse_sizes)),
                ]
            if not is_symbolic:
                return None
            probed = probe_fn() if probe_fn is not None else None
            return self._infer_sdpa_symbolic_layouts(
                (out_sizes, lse_sizes), tensor_outputs, probed
            )
        if name in ("roll", "roll.default"):
            if not _is_tensor(val) or not val.is_contiguous():
                return None
            if not realized_args or not isinstance(realized_args[0], IRNode):
                return None
            sizes = tuple(realized_args[0].get_size())
            if len(sizes) != len(val.shape):
                return None
            return [(sizes, contiguous_strides(sizes))]
        if name in (
            "native_layer_norm.default",
            "native_layer_norm",
            "layer_norm.default",
            "layer_norm",
            "rms_norm.default",
            "rms_norm",
        ):
            if not realized_args or not isinstance(realized_args[0], IRNode):
                return None
            input_sizes = tuple(realized_args[0].get_size())
            outputs = val if isinstance(val, (list, tuple)) else (val,)
            tensor_outputs = [v for v in outputs if _is_tensor(v)]
            if not tensor_outputs:
                return None
            if len(tensor_outputs) == 1:
                if len(input_sizes) != len(tensor_outputs[0].shape):
                    return None
                return [(input_sizes, contiguous_strides(input_sizes))]
            norm_shape = realized_args[1] if len(realized_args) > 1 else None
            if isinstance(norm_shape, (list, tuple)) and len(norm_shape) <= len(input_sizes):
                k = len(norm_shape)
                stats_sizes = (*input_sizes[:-k], *(sympy.S.One for _ in range(k)))
                if len(tensor_outputs) == 3 and len(input_sizes) == len(tensor_outputs[0].shape):
                    return [
                        (input_sizes, contiguous_strides(input_sizes)),
                        (stats_sizes, contiguous_strides(stats_sizes)),
                        (stats_sizes, contiguous_strides(stats_sizes)),
                    ]
            return None
        if name in (
            "native_group_norm.default",
            "native_group_norm",
            "group_norm.default",
            "group_norm",
        ):
            if not realized_args or not isinstance(realized_args[0], IRNode):
                return None
            input_sizes = tuple(realized_args[0].get_size())
            outputs = val if isinstance(val, (list, tuple)) else (val,)
            tensor_outputs = [v for v in outputs if _is_tensor(v)]
            if not tensor_outputs or len(input_sizes) < 2:
                return None
            if len(tensor_outputs) == 1 and len(input_sizes) == len(tensor_outputs[0].shape):
                return [(input_sizes, contiguous_strides(input_sizes))]
            if len(tensor_outputs) == 3 and len(input_sizes) == len(tensor_outputs[0].shape):
                num_groups = tensor_outputs[1].shape[1] if len(tensor_outputs[1].shape) >= 2 else None
                if num_groups is not None:
                    stats_sizes = (input_sizes[0], sympy.Integer(int(num_groups)))
                    return [
                        (input_sizes, contiguous_strides(input_sizes)),
                        (stats_sizes, contiguous_strides(stats_sizes)),
                        (stats_sizes, contiguous_strides(stats_sizes)),
                    ]
            return None
        if name in (
            "scaled_dot_product_attention.default",
            "scaled_dot_product_attention",
        ):
            if not _is_tensor(val):
                return None
            if len(realized_args) < 3 or not all(
                isinstance(arg, IRNode) for arg in realized_args[:3]
            ):
                return None
            q_sizes = tuple(realized_args[0].get_size())
            v_sizes = tuple(realized_args[2].get_size())
            if len(q_sizes) < 3 or len(v_sizes) < 3:
                return None
            out_sizes = (*q_sizes[:-1], v_sizes[-1])
            if len(out_sizes) != len(val.shape):
                return None
            is_symbolic = self._has_symbolic_dims(out_sizes)
            needs_probe = (
                self._is_cuda_reduced_precision_sdpa_operand(realized_args[0])
                or not val.is_contiguous()
                or not self._is_statically_contiguous(realized_args[0])
            )
            if not needs_probe:
                return [(out_sizes, contiguous_strides(out_sizes))]
            if not is_symbolic:
                return None
            probed = probe_fn() if probe_fn is not None else None
            return self._infer_sdpa_symbolic_layouts(
                (out_sizes,), (val,), probed
            )
        if name in (
            "_scaled_dot_product_attention_backward_with_lse.default",
            "scaled_dot_product_attention_backward.default",
        ):
            outputs = val if isinstance(val, (list, tuple)) else (val,)
            tensor_outputs = [v for v in outputs if _is_tensor(v)]
            if len(tensor_outputs) != 3:
                return None
            if len(realized_args) < 4 or not all(
                isinstance(arg, IRNode) for arg in realized_args[1:4]
            ):
                return None
            q_sizes = tuple(realized_args[1].get_size())
            k_sizes = tuple(realized_args[2].get_size())
            v_sizes = tuple(realized_args[3].get_size())
            is_symbolic = self._has_symbolic_dims((*q_sizes, *k_sizes, *v_sizes))
            needs_probe = (
                self._is_cuda_reduced_precision_sdpa_operand(realized_args[1])
                or not all(v.is_contiguous() for v in tensor_outputs)
                or not all(
                    self._is_statically_contiguous(arg) for arg in realized_args[1:4]
                )
            )
            if not needs_probe:
                layouts = [
                    (q_sizes, contiguous_strides(q_sizes)),
                    (k_sizes, contiguous_strides(k_sizes)),
                    (v_sizes, contiguous_strides(v_sizes)),
                ]
                if any(
                    len(sz) != len(tv.shape)
                    for (sz, _), tv in zip(layouts, tensor_outputs)
                ):
                    return None
                return layouts
            if not is_symbolic:
                return None
            probed = probe_fn() if probe_fn is not None else None
            return self._infer_sdpa_symbolic_layouts(
                (q_sizes, k_sizes, v_sizes), tensor_outputs, probed
            )
        if name == "_extern.rms_norm":
            outputs = val if isinstance(val, (list, tuple)) else (val,)
            tensor_outputs = [v for v in outputs if _is_tensor(v)]
            if len(tensor_outputs) != 2 or not all(
                v.is_contiguous() for v in tensor_outputs
            ):
                return None
            if not realized_args or not isinstance(realized_args[0], IRNode):
                return None
            x_sizes = tuple(realized_args[0].get_size())
            if not x_sizes:
                return None
            rstd_sizes = (*x_sizes[:-1], 1)
            if len(x_sizes) != len(tensor_outputs[0].shape) or len(
                rstd_sizes
            ) != len(tensor_outputs[1].shape):
                return None
            return [
                (x_sizes, contiguous_strides(x_sizes)),
                (rstd_sizes, contiguous_strides(rstd_sizes)),
            ]
        if name == "_extern.add_rms_norm":
            outputs = val if isinstance(val, (list, tuple)) else (val,)
            tensor_outputs = [v for v in outputs if _is_tensor(v)]
            if len(tensor_outputs) != 3 or not all(
                v.is_contiguous() for v in tensor_outputs
            ):
                return None
            if not realized_args or not isinstance(realized_args[0], IRNode):
                return None
            a_sizes = tuple(realized_args[0].get_size())
            if not a_sizes:
                return None
            rstd_sizes = (*a_sizes[:-1], 1)
            if (
                len(a_sizes) != len(tensor_outputs[0].shape)
                or len(a_sizes) != len(tensor_outputs[1].shape)
                or len(rstd_sizes) != len(tensor_outputs[2].shape)
            ):
                return None
            a_strides = contiguous_strides(a_sizes)
            return [
                (a_sizes, a_strides),
                (a_sizes, a_strides),
                (rstd_sizes, contiguous_strides(rstd_sizes)),
            ]
        if name in ("_extern.rms_norm_backward", "_extern.add_rms_norm_backward"):
            outputs = val if isinstance(val, (list, tuple)) else (val,)
            tensor_outputs = [v for v in outputs if _is_tensor(v)]
            if len(tensor_outputs) != 2 or not all(
                v.is_contiguous() for v in tensor_outputs
            ):
                return None
            x_idx = 1 if name == "_extern.rms_norm_backward" else 2
            w_idx = 2 if name == "_extern.rms_norm_backward" else 3
            if (
                len(realized_args) <= w_idx
                or not isinstance(realized_args[x_idx], IRNode)
                or not isinstance(realized_args[w_idx], IRNode)
            ):
                return None
            x_sizes = tuple(realized_args[x_idx].get_size())
            w_sizes = tuple(realized_args[w_idx].get_size())
            if len(x_sizes) != len(tensor_outputs[0].shape) or len(
                w_sizes
            ) != len(tensor_outputs[1].shape):
                return None
            return [
                (x_sizes, contiguous_strides(x_sizes)),
                (w_sizes, contiguous_strides(w_sizes)),
            ]
        if name == "_fused_rms_norm.default":
            outputs = val if isinstance(val, (list, tuple)) else (val,)
            tensor_outputs = [v for v in outputs if _is_tensor(v)]
            if len(tensor_outputs) != 2 or not all(
                v.is_contiguous() for v in tensor_outputs
            ):
                return None
            if len(realized_args) < 2 or not isinstance(realized_args[0], IRNode):
                return None
            x_sizes = tuple(realized_args[0].get_size())
            norm_shape = realized_args[1]
            k = len(norm_shape) if isinstance(norm_shape, (list, tuple)) else 1
            rstd_sizes = (*x_sizes[:-k], *(1,) * k) if k > 0 else x_sizes
            if len(x_sizes) != len(tensor_outputs[0].shape) or len(
                rstd_sizes
            ) != len(tensor_outputs[1].shape):
                return None
            return [
                (x_sizes, contiguous_strides(x_sizes)),
                (rstd_sizes, contiguous_strides(rstd_sizes)),
            ]
        if name == "_fused_rms_norm_backward.default":
            outputs = val if isinstance(val, (list, tuple)) else (val,)
            tensor_outputs = [v for v in outputs if _is_tensor(v)]
            if not tensor_outputs or not all(
                v.is_contiguous() for v in tensor_outputs
            ):
                return None
            if len(realized_args) < 5 or not isinstance(realized_args[1], IRNode):
                return None
            x_sizes = tuple(realized_args[1].get_size())
            w_node = realized_args[4]
            layouts = [(x_sizes, contiguous_strides(x_sizes))]
            if len(tensor_outputs) >= 2 and isinstance(w_node, IRNode):
                w_sizes = tuple(w_node.get_size())
                layouts.append((w_sizes, contiguous_strides(w_sizes)))
            if len(layouts) != len(tensor_outputs):
                return None
            if any(
                len(sz) != len(tv.shape) for (sz, _), tv in zip(layouts, tensor_outputs)
            ):
                return None
            return layouts
        if name == "_gdn_chunk_decay.default":
            if not _is_tensor(val) or not val.is_contiguous():
                return None
            if len(realized_args) < 1 or not isinstance(realized_args[0], IRNode):
                return None
            g_sizes = tuple(realized_args[0].get_size())
            out_sizes = (*g_sizes, g_sizes[-1])
            return [(out_sizes, contiguous_strides(out_sizes))]
        if name == "_gdn_chunk_decay_backward.default":
            if not _is_tensor(val) or not val.is_contiguous():
                return None
            if len(realized_args) < 3 or not isinstance(realized_args[2], IRNode):
                return None
            g_sizes = tuple(realized_args[2].get_size())
            return [(g_sizes, contiguous_strides(g_sizes))]
        if name == "_gdn_unit_lower_tri_inv.default":
            if not _is_tensor(val) or not val.is_contiguous():
                return None
            if len(realized_args) < 1 or not isinstance(realized_args[0], IRNode):
                return None
            s_sizes = tuple(realized_args[0].get_size())
            return [(s_sizes, contiguous_strides(s_sizes))]
        if name == "_gdn_unit_lower_tri_inv_backward.default":
            if not _is_tensor(val) or not val.is_contiguous():
                return None
            if len(realized_args) < 2 or not isinstance(realized_args[1], IRNode):
                return None
            s_sizes = tuple(realized_args[1].get_size())
            return [(s_sizes, contiguous_strides(s_sizes))]
        if name == "_gdn_chunk_scan.default":
            outputs = val if isinstance(val, (list, tuple)) else (val,)
            tensor_outputs = [v for v in outputs if _is_tensor(v)]
            if len(tensor_outputs) != 4 or not all(
                v.is_contiguous() for v in tensor_outputs
            ):
                return None
            if (
                len(realized_args) < 2
                or not isinstance(realized_args[0], IRNode)
                or not isinstance(realized_args[1], IRNode)
            ):
                return None
            val_sizes = tuple(realized_args[0].get_size())
            kc_sizes = tuple(realized_args[1].get_size())
            if len(val_sizes) != 4 or len(kc_sizes) != 4:
                return None
            bh, nc, c, dv = val_sizes
            dk = kc_sizes[3]
            return [
                ((bh, nc, c, dv), contiguous_strides((bh, nc, c, dv))),
                ((bh, dk, dv), contiguous_strides((bh, dk, dv))),
                ((nc + 1, bh, dk, dv), contiguous_strides((nc + 1, bh, dk, dv))),
                ((bh, nc, c, dv), contiguous_strides((bh, nc, c, dv))),
            ]
        if name == "_gdn_chunk_scan_backward.default":
            outputs = val if isinstance(val, (list, tuple)) else (val,)
            tensor_outputs = [v for v in outputs if _is_tensor(v)]
            if len(tensor_outputs) != 7 or not all(
                v.is_contiguous() for v in tensor_outputs
            ):
                return None
            if len(realized_args) < 7 or any(
                not isinstance(realized_args[idx], IRNode)
                for idx in (0, 2, 3, 4, 5, 6)
            ):
                return None
            go_sizes = tuple(realized_args[0].get_size())
            kc_sizes = tuple(realized_args[2].get_size())
            qs_sizes = tuple(realized_args[3].get_size())
            att_sizes = tuple(realized_args[4].get_size())
            le_sizes = tuple(realized_args[5].get_size())
            kd_sizes = tuple(realized_args[6].get_size())
            if len(go_sizes) != 4 or len(kc_sizes) != 4:
                return None
            st_sizes = (go_sizes[0], kc_sizes[3], go_sizes[3])
            return [
                (go_sizes, contiguous_strides(go_sizes)),
                (kc_sizes, contiguous_strides(kc_sizes)),
                (qs_sizes, contiguous_strides(qs_sizes)),
                (att_sizes, contiguous_strides(att_sizes)),
                (le_sizes, contiguous_strides(le_sizes)),
                (kd_sizes, contiguous_strides(kd_sizes)),
                (st_sizes, contiguous_strides(st_sizes)),
            ]
        if name in (
            "_weight_int4pack_mm.default",
            "_weight_int4pack_mm_for_cpu.default",
        ):
            if not _is_tensor(val) or not val.is_contiguous():
                return None
            if (
                len(realized_args) < 4
                or not isinstance(realized_args[0], IRNode)
                or not isinstance(realized_args[3], IRNode)
            ):
                return None
            x_sizes = tuple(realized_args[0].get_size())
            scales_sizes = tuple(realized_args[3].get_size())
            if len(x_sizes) != 2 or len(scales_sizes) < 2 or len(val.shape) != 2:
                return None
            out_sizes = (x_sizes[0], scales_sizes[1])
            return [(out_sizes, contiguous_strides(out_sizes))]
        return None

    @staticmethod
    def _operand_symbols(tensor_args, other_args):
        symbols = set()
        for value in tensor_args:
            for expression in (*value.get_size(), *value.get_stride()):
                if isinstance(expression, sympy.Basic):
                    symbols.update(expression.free_symbols)
        for value in other_args:
            if isinstance(value, sympy.Basic):
                symbols.update(value.free_symbols)
        return symbols

    def _make_fallback(self, node, kernel_name, realized_args, kwargs):
        """Describe a call that is run rather than written out.

        What the call is given is split the way a call written later expects
        it: the arguments that name memory are inputs, and the rest travel as
        constants beside them, so that regenerating the call puts each argument
        back in the position it was given in.  A method call names its
        operation with a string and takes the object it is called on first, so
        the receiver leads the inputs and the name is all there is to call by.
        """

        args = list(realized_args)
        call_method = node.op == "call_method"
        if call_method:
            receiver, args = args[0], args[1:]
        else:
            receiver = None
        realized_kwargs = {
            k: self.realize_input(v) if isinstance(v, (TensorBox, IRNode)) else v
            for k, v in (kwargs or {}).items()
        }
        # The arguments are flattened into one list in the order they were
        # given, and which of them name memory is recorded alongside, so that
        # the call can be put back together from the two streams it is
        # described by without anything having to remember the shape of the
        # call's own signature.
        flat, spec = pytree.tree_flatten({"args": args, "kwargs": realized_kwargs})
        is_tensor = [isinstance(a, IRNode) for a in flat]
        tensor_args = [a for a in flat if isinstance(a, IRNode)]
        other_args = [a for a in flat if not isinstance(a, IRNode)]
        # Freeze operand layouts before calculating or probing output strides so
        # later layout decisions cannot diverge from the fallback's result layout.
        freeze_targets = (
            [receiver, *tensor_args]
            if call_method and isinstance(receiver, IRNode)
            else tensor_args
        )
        for x in freeze_targets:
            if ir.is_storage_and_layout(x):
                ir.as_storage_and_layout(x, freeze=True)

        def unflatten(new_tensor_args, new_non_tensor_args):
            """Put the arguments back the way the call was written."""

            rebuilt = []
            from_tensors = iter(new_tensor_args)
            from_others = iter(new_non_tensor_args)
            for flag in is_tensor:
                rebuilt.append(next(from_tensors) if flag else next(from_others))
            bound = pytree.tree_unflatten(rebuilt, spec)
            if call_method:
                return [receiver, *bound["args"]], bound["kwargs"]
            return bound["args"], bound["kwargs"]

        symbolic_layout = self._fallback_symbolic_layout(
            node,
            realized_args,
            realized_kwargs,
            probe_fn=lambda: self._probe_fallback_result(
                node, tensor_args, other_args, unflatten
            ),
        )
        from . import unbacked as _unbacked
        from .op_lowerings import refuse_sized_from_sample

        extra_bindings: dict = {}
        if symbolic_layout is None:
            produced = _unbacked.producer_layouts(node, realized_args, kwargs)
            if produced is not None:
                symbolic_layout, extra_bindings = produced
        if symbolic_layout is None:
            refuse_sized_from_sample(node)
        if (
            symbolic_layout is None
            and call_method
            and isinstance(node.target, str)
            and node.target.endswith("_")
            and isinstance(receiver, IRNode)
            and _unbacked.operands_read_unbacked([receiver, *tensor_args])
        ):
            # An in-place method writes into its receiver and returns it: the
            # result is laid out exactly as the receiver is, whatever the
            # data decided about the other operands.
            symbolic_layout = [
                (tuple(receiver.get_size()), tuple(receiver.get_stride()))
            ]
        if symbolic_layout is None and _unbacked.operands_read_unbacked(tensor_args):
            # The traced example's result was sized by the traced count; the
            # result is measured symbolically instead.
            probe_tensors = list(tensor_args)
            if call_method and isinstance(receiver, IRNode):
                probe_tensors = [receiver, *probe_tensors]

            def _probe_unflatten(new_tensor_args, new_non_tensor_args):
                rebuilt = []
                new_tensor_args = list(new_tensor_args)
                probe_receiver = receiver
                if call_method and isinstance(receiver, IRNode):
                    probe_receiver = new_tensor_args.pop(0)
                from_tensors = iter(new_tensor_args)
                from_others = iter(new_non_tensor_args)
                for flag in is_tensor:
                    rebuilt.append(next(from_tensors) if flag else next(from_others))
                bound = pytree.tree_unflatten(rebuilt, spec)
                if call_method:
                    return [probe_receiver, *bound["args"]], bound["kwargs"]
                return bound["args"], bound["kwargs"]

            target = node.target
            if call_method:
                method_name = target

                def target(receiver_value, *a, **k):
                    return getattr(receiver_value, method_name)(*a, **k)

            probed_layouts = _unbacked.probe_layouts(
                target, probe_tensors, other_args, _probe_unflatten
            )
            if probed_layouts is None:
                raise NotImplementedError(
                    f"cannot size the result of {target_name(node.target)!r} from "
                    "operands whose extent the data decides"
                )
            val_for_probe = node.meta.get("val")
            symbolic_layout, extra_bindings = _unbacked.bind_unfitted(
                probed_layouts, outputs_are_single=_is_tensor(val_for_probe)
            )
        if symbolic_layout is None and self.shape_env is not None:
            # Output metadata for a call-out is obtained from its example.
            # Guard only the extents this call reads until symbolic inference
            # covers its result layout.
            for symbol in sorted(
                self._operand_symbols(tensor_args, other_args), key=str
            ):
                if symbol in self.shape_env.backed_var_to_val:
                    self.shape_env.guarding_hint_or_throw(symbol)

        val = node.meta.get("val")
        outputs = val if isinstance(val, (list, tuple)) else (val,)
        tensor_outputs = [v for v in outputs if _is_tensor(v)]

        # Support mutating or side-effectful CustomOpDef / OpOverload calls
        # that return None (e.g. `@custom_op(..., mutates_args=("x",)) -> None`
        # or `EffectType.ORDERED` / `UNORDERED` ops).
        from tensorplay.library import CustomOpDef as _CustomOpDef, OpOverload as _OpOverload

        _lib_op = (
            node.target.op_def
            if isinstance(node.target, _OpOverload)
            else node.target
            if isinstance(node.target, _CustomOpDef)
            else None
        )
        is_none_custom_effect = (
            not tensor_outputs
            and val is None
            and _lib_op is not None
            and (bool(_lib_op.mutates_args) or _lib_op.effect_type is not None)
        )
        if not tensor_outputs and not is_none_custom_effect:
            # A call whose result is not known cannot be described: there is
            # nothing to say where the result would sit, and a kernel declared
            # without a layout would be declared without a size.  Which call it
            # was is worth reporting, because a call reaching here with no result
            # is a call whose result was never worked out, and that is a question
            # about how it was traced rather than about this function.
            raise NotImplementedError(
                f"cannot run {getattr(node.target, '__name__', node.target)!r}: "
                f"the call's result is not known, so there is nowhere to put it"
            )
        if is_none_custom_effect:
            probed = None
            eff_dev = (
                tensor_args[0].get_device()
                if tensor_args
                else tp.device("cpu")
            )
            layout = ir.NoneLayout(device=eff_dev)
        else:
            probed = (
                None
                if symbolic_layout is not None
                else self._probe_fallback_result(
                    node, tensor_args, other_args, unflatten
                )
            )
            if not _is_tensor(val):
                # A structured result has no tensor storage of its own, even
                # when only one slot holds a tensor. Each tensor is extracted
                # from the structure before it can be used as a buffer.
                layout = MultiOutputLayout(
                    device=_value_device(tensor_outputs[0]),
                )
            elif symbolic_layout is not None:
                sizes, strides = symbolic_layout[0]
                layout = FixedLayout(
                    _value_device(tensor_outputs[0]),
                    tensor_outputs[0].dtype,
                    tuple(sizes),
                    tuple(strides),
                    0,
                )
            else:
                layout = self._layout_of(
                    tensor_outputs[0], self._probed_strides(val, probed, tensor_outputs[0])
                )

        kernel = IrFallbackKernel(
            layout=layout,
            kernel=node.target,
            tensor_args=tuple(tensor_args),
            nontensor_args=tuple(other_args),
            unflatten_args=unflatten,
            kwargs=realized_kwargs,
        )
        kernel.origin_node = node
        kernel.probed_result = probed
        if extra_bindings:
            kernel.unbacked_bindings = {
                **(kernel.unbacked_bindings or {}),
                **extra_bindings,
            }
        if symbolic_layout is not None and not _is_tensor(val):
            kernel.symbolic_output_layouts = tuple(symbolic_layout)
        # A method call that survives to the backend names its operation with
        # a string.  In-place tensor methods carry a trailing underscore: the
        # receiver is mutated and returned, which has to be recorded so memory
        # planning keeps the receiver alive and the scheduler does not drop
        # the call as dead.
        if call_method and isinstance(node.target, str) and node.target.endswith("_"):
            kernel.mutation_names.append(receiver.get_name())
            kernel.alias_names.append(receiver.get_name())
        # Record mutated argument buffers and side-effect flags for CustomOpDef
        # so memory planning keeps mutated inputs alive and DCE/scheduler never
        # drops or reorders mutating/effectful custom ops.
        if _lib_op is not None:
            if _lib_op.mutates_args:
                import inspect as _inspect

                _k_fn = next(iter(_lib_op._kernels.values()), None)
                _bound_names: dict[str, Any] = {}
                if _k_fn is not None:
                    try:
                        _sig = _inspect.signature(_k_fn)
                        _bound = _sig.bind_partial(*args, **realized_kwargs)
                        _bound_names = dict(_bound.arguments)
                    except TypeError:
                        pass
                _mutated_bufs: list[IRNode] = []
                for _mname in _lib_op.mutates_args:
                    _marg = _bound_names.get(_mname)
                    for _item in (
                        _marg if isinstance(_marg, (list, tuple)) else (_marg,)
                    ):
                        if isinstance(_item, (TensorBox, IRNode)):
                            _mutated_bufs.append(_item)
                if not _mutated_bufs and tensor_args:
                    _mutated_bufs.append(tensor_args[0])
                for _mbuf in _mutated_bufs:
                    _bname = _mbuf.get_name()
                    if _bname not in kernel.alias_names:
                        kernel.alias_names.append(_bname)
                    kernel.mutation_outputs.append(
                        ir.MutationOutput(
                            ir.NoneLayout(device=_mbuf.get_device()),
                            _mbuf,
                            kernel,
                        )
                    )
            if _lib_op.effect_type is not None:
                from tensorplay.library import EffectType as _EffectType

                kernel.has_side_effect = True
                kernel.effect_type = _lib_op.effect_type
                if _lib_op.effect_type is _EffectType.ORDERED:
                    prev_ordered = self.effectful_ops.get(_EffectType.ORDERED)
                    if prev_ordered is not None:
                        self.additional_buffer_deps[
                            kernel.get_operation_name()
                        ].append(prev_ordered)
                    self.effectful_ops[_EffectType.ORDERED] = kernel.get_name()
        return kernel

    def _wrap_fallback(self, node, kernel):
        """The values a described call produced, as things a body can read.

        A call that produced one thing is that thing's own buffer, so there is
        nothing to name separately; a call that produced several has one
        buffer per result, each saying where among the results it sits.
        """

        val = node.meta.get("val")

        def count_tensors(item) -> int:
            if _is_tensor(item):
                return 1
            if isinstance(item, (list, tuple)):
                return sum(count_tensors(v) for v in item)
            return 0

        # Only a call that returns a bare tensor returns its result as it is; a
        # lone tensor inside a returned tuple or list is an element of what
        # the call returns, and is taken out of it like any other.
        single_output = _is_tensor(val) and count_tensors(val) == 1
        symbolic_layouts = getattr(kernel, "symbolic_output_layouts", None)
        symbolic_output = 0

        def wrap(item, path):
            nonlocal symbolic_output
            if _is_absent_tensor(item):
                # An output the call was asked not to compute is no value.
                return None
            if _is_tensor(item):
                if single_output:
                    # Boxed the way every value is, so that what holds this
                    # result is a place memory can be given.
                    return TensorBox.create(kernel)
                if symbolic_layouts is not None and symbolic_output < len(symbolic_layouts):
                    sizes, strides = symbolic_layouts[symbolic_output]
                    symbolic_output += 1
                    item_layout = FixedLayout(
                        _value_device(item),
                        item.dtype,
                        tuple(sizes),
                        tuple(strides),
                        0,
                    )
                else:
                    strides = self._probed_strides(
                        val,
                        getattr(kernel, "probed_result", None),
                        item,
                        tuple(index for _, index in path),
                    )
                    item_layout = self._layout_of(item, strides)
                out = MultiOutput(item_layout, kernel, path)
                out.origin_node = node
                kernel.outputs.append(out)
                return TensorBox.create(out)
            if isinstance(item, (list, tuple)):
                return tuple(
                    wrap(v, [*path, (type(item), i)]) for i, v in enumerate(item)
                )
            return item

        wrapped = wrap(val, [])
        kernel.probed_result = None
        return wrapped

    @staticmethod
    def _is_image_box(value) -> bool:
        """Whether a value is a four-dimensional tensor with more than one
        spatial position, the only kind two layouts arrange differently."""

        if not isinstance(value, TensorBox):
            return False
        try:
            size = [int(s) for s in value.get_size()]
        except (NotImplementedError, TypeError, ValueError):
            return False
        return len(size) == 4 and size[2] * size[3] > 1

    def make_extern(self, node, args, kwargs):
        def realize_args(value):
            # Anything that names memory is put in memory before the call sees
            # it, whether it arrived boxed or as a bare node.
            if isinstance(value, (TensorBox, IRNode)):
                return self.realize_input(value)
            if isinstance(value, (list, tuple)):
                return type(value)(realize_args(v) for v in value)
            if isinstance(value, dict):
                return {k: realize_args(v) for k, v in value.items()}
            return value

        if self.layout_opt and target_name(node.target) in _LAYOUT_KEEPING_FALLBACKS:
            # These calls keep a channels-last operand's order in their
            # result.  Handing them their activations in that order -- rather
            # than in whatever order putting an unwritten body in memory
            # happens to settle on -- writes each body once, in the order the
            # convolutions around the call read, instead of row-major first
            # and repacked for each of them afterwards.
            args = tuple(
                ir.ExternKernel.require_channels_last(a)
                if self._is_image_box(a)
                else a
                for a in args
            )
        realized_args = realize_args(args)
        # An operator a template owns is built as that template's kernel, so
        # the operation is named in one place and its implementation is chosen
        # from the template's candidates rather than at the call site.
        template = self._template_for(node, realized_args)
        kernel_name = self.qualify_name(f"kernel{len(self.operations)}")
        kernel = self._make_fallback(node, kernel_name, realized_args, kwargs)
        if template is not None:
            # How the call is carried out, as opposed to what it is: the
            # template owns the candidates and the choice between them.
            kernel.template = template
            kernel.config = None
            kernel.template_meta = self._template_meta(
                node, realized_args, realize_args(kwargs), template.name
            )
        return self._wrap_fallback(node, kernel)

    # -- walk -------------------------------------------------------------
    @staticmethod
    def _get_node_stream(n):
        """Which stream the program asked this node to run on, if it said."""

        return n.meta.get("custom", {}).get("stream")

    @staticmethod
    def _get_node_mempool(n):
        """Which memory pool the program asked this node to allocate from."""

        custom = n.meta.get("custom", {})
        if "mempool" not in custom:
            return None
        return custom["mempool"], custom["mempool_device"]

    def _realize_inputs_at_context_boundaries(self, n) -> None:
        """Put in memory the inputs this node reads under a different context.

        Two values read under different streams, or with memory taken from
        different pools, cannot be folded into one kernel: what that kernel
        would run on is one stream and one pool, and the other reads would have
        to be moved there, which is not a rewrite this compiler does.  So a
        value whose context differs from the node reading it is put in memory
        first, and the two are then separate kernels.  Nothing recorded means
        the default, so it is compared like any other value.
        """

        node_stream = self._get_node_stream(n)
        node_mempool = self._get_node_mempool(n)
        for input_node in n.all_input_nodes:
            if (
                self._get_node_stream(input_node) == node_stream
                and self._get_node_mempool(input_node) == node_mempool
            ):
                continue
            ir_value = self.env.get(input_node)
            if isinstance(ir_value, TensorBox):
                ir_value.realize()

    def run_node(self, n):
        """The value one node stands for, read under the context it was read in.

        What a node is computed against -- which stream it runs on, which pool
        its memory comes from, which graph nodes it came from -- is decided here
        rather than inside whatever the node happens to be, because a value may
        be reused by a later node read under a different context, and what that
        reuse means can only be said where both contexts are in hand.  The node
        being read is also published for the duration, so that anything written
        while it is read can ask which node it is written for.
        """

        # The nodes this one was made from, gathered before the node is read:
        # afterwards the values it was handed may have been put in memory, and
        # a value in memory no longer says what it came from.
        origins: OrderedSet = OrderedSet([n])
        args = kwargs = None
        if n.op == "call_function":
            args, kwargs = self.fetch_args_kwargs_from_env(n)
            origins |= gather_origins(args, kwargs)
            self._realize_inputs_at_context_boundaries(n)
        node_mempool = self._get_node_mempool(n)

        with (
            IRNode.current_origins(origins),
            IRNode.current_stream_idx(self._get_node_stream(n)),
            IRNode.current_mempool(node_mempool),
            self.set_current_node(n),
            V.set_current_node(n),
        ):
            if n.op == "call_function":
                result = self.call_function(n.target, args, kwargs)
            else:
                result = super().run_node(n)
        # A value not yet in memory reads its operands whenever it is finally
        # written, so a later write over one of them has to put it in memory
        # first; that write can only find it if its reads are on record.
        self.register_users_of(result)
        self.env[n] = result
        return result

    def _channels_last_before_realize(self, n, result):
        """This node's result with channels-last strides, when the chain wants it.

        Asked at the point a value read by several consumers is about to be
        put in memory: a value that feeds a convolution, or is fed by one, is
        stored in the order the convolution reads, so it is written once in
        that order rather than stored row-major and repacked for each reader.
        Whether the value is a dense four-dimensional one is read from the
        traced value, since a body that is not in memory yet has no strides
        of its own to ask.  A value the region returns to its caller keeps the
        layout the caller wrote, and one read by explicit strides keeps the
        layout that reader spelled.
        """

        if not self.stores_channels_last(n):
            return result
        try:
            if len(result.get_size()) != 4:
                return result
        except NotImplementedError:
            return result
        return self.in_channels_last_order(result)

    @staticmethod
    def in_channels_last_order(value):
        """A value arranged channels-last, boxed the way a node's value is.

        Arranging a value may answer with the storage it settled rather than
        with a box around it; a node's value is always the box.
        """

        arranged = ir.ExternKernel.require_stride_order(value, ir.NHWC_STRIDE_ORDER)
        if isinstance(arranged, StorageBox):
            arranged = TensorBox(arranged)
        return arranged

    def stores_channels_last(self, n) -> bool:
        """Whether this node's value is one the region stores channels-last.

        It is when the chain wants it there (the node feeds a convolution or
        is fed by one), the program's caller does not read it, no reader
        spells strides of its own, and the traced value is a dense
        four-dimensional one with more than one spatial position.
        """

        if n not in self.nodes_prefer_channels_last:
            return False
        if n in self.user_visible_nodes:
            return False
        if self._is_input_for_as_strided(n):
            return False
        val = n.meta.get("val")
        if not _is_tensor(val):
            return False
        try:
            size = [int(s) for s in val.shape]
            stride = [int(s) for s in val.stride()]
        except (TypeError, ValueError):
            # Extents that are not plain numbers.
            return False
        if len(size) != 4 or size[2] * size[3] == 1:
            # One spatial position: both orders are the same arrangement, so
            # there is nothing to choose and no copy worth making.
            return False
        return self._is_dense_4d(size, stride)

    @staticmethod
    def _user_visible_nodes(g) -> set:
        """The nodes whose values the caller of the region reads.

        A region that says which of its results are the program's own -- the
        rest being values kept for a later pass -- is believed.  A region that
        does not say is taken to hand every result to its caller.
        """

        output_nodes = g.find_nodes(op="output")
        if not output_nodes:
            return set()
        output_node = output_nodes[0]
        args = output_node.args
        if args and isinstance(args[0], (tuple, list)):
            args = args[0]
        visible = output_node.meta.get("user_visible_output_idxs")
        return {
            a
            for i, a in enumerate(args)
            if hasattr(a, "op") and (visible is None or i in visible)
        }

    def _mark_reuse(self, node, result):
        """Record how many consumers read a result, storing it if that pays.

        A body read by several consumers is stored rather than recomputed per
        consumer when it is worth storing; cheap index arithmetic stays inline
        so a shared constant does not inflate every downstream read count.
        The decision belongs to the box.  Where it decides to store, the
        layout the value is stored in is settled first.
        """

        if not isinstance(result, TensorBox):
            return result
        storage = self._storage_box(result)
        if storage is None:
            return result
        users = len(node.users)
        if users > 1 and (
            self._handed_over_to_a_reader(node)
            or any(user.op == "output" for user in node.users)
        ):
            # One of the readers is handed the value itself, so it ends up in
            # memory whatever the others do.  Put there as it is made, the
            # other readers read it from memory; left until that reader is
            # reached, each reader before it would compute the value again
            # inside its own loop and write a copy of its own.
            result = self._channels_last_before_realize(node, result)
            result.realize_hint()
            storage = self._storage_box(result)
            if storage is None:
                return result
        if storage.should_realize_on_reuse(users):
            result = self._channels_last_before_realize(node, result)
            storage = self._storage_box(result)
            if storage is None:
                return result
        storage.mark_reuse(users)
        return result

    @staticmethod
    def _handed_over_to_a_reader(node) -> bool:
        """Whether some reader of this node takes the value rather than a loop.

        A convolution, its gradients, and every operation computed by handing
        the call over are given tensors: what they read has to exist.
        """

        from .op_lowerings import needs_realized_inputs

        return any(
            _is_convolution_node(user)
            or getattr(user, "target", None) in needs_realized_inputs
            for user in node.users
        )

    @staticmethod
    def _storage_box(result):
        """The box that holds a result's memory, under any views of it."""

        storage = result.data
        while not isinstance(storage, StorageBox) and isinstance(storage, (View, TensorBox)):
            storage = storage.data
        return storage if isinstance(storage, StorageBox) else None

    def _is_input_for_as_strided(self, n) -> bool:
        """Whether this node feeds a call that reads by explicit strides.

        Such a call spells the layout it wants itself, so choosing
        channels-last here would fight the caller's own choice.
        """

        for user in n.users:
            target = getattr(user, "target", None)
            name = getattr(target, "__name__", str(target))
            if "as_strided" in name or "resize" in name:
                return True
        return False

    @staticmethod
    def _is_dense_4d(size, stride) -> bool:
        """Whether a 4D value is non-overlapping and dense.

        Every element of a dense non-overlapping tensor has one position of
        its own, which is what makes rearranging its strides a pure
        reordering rather than a gather.  Walking the dimensions from the
        smallest stride up, each stride must equal the number of elements the
        dimensions before it span; a dimension of one element spans nothing
        and may carry any stride.
        """

        if len(size) != 4 or len(stride) != 4:
            return False
        order = sorted(range(4), key=lambda i: stride[i])
        expected = 1
        for i in order:
            if size[i] == 1:
                continue
            if stride[i] != expected:
                return False
            expected *= size[i]
        return True

    def run(self, *args):
        """Read the region, one node at a time, and record what each stands for.

        A node is handed to the method named by what it is -- a placeholder to
        the method that gives it a buffer, a call to the method that knows what
        the operation computes -- and the value that method returns is what the
        node stands for from then on.  The order is the region's own order,
        which is the order in which one value can be computed from another.
        """

        with set_ops_handler(DeferredOps()), set_graph(self):
            return super().run(*args)

    def placeholder(self, target, args, kwargs):
        """The value a named input of the region stands for.

        A tensor input becomes a buffer laid out as the value it stands for,
        held in a box, and recorded twice over: once as the value a later step
        asks about by name, and once as the buffer the bytes are read out of.
        Anything that is not a tensor is recorded as itself, since there are no
        bytes to lay out.
        """

        self.placeholder_idx += 1
        example = super().placeholder(target, args, kwargs)
        name = self.qualify_name(target)

        if not _is_tensor(example):
            if self.shape_env is not None and self.is_backward:
                resolved_scalar = self._resolve_backward_symbolic_scalar(example, name)
                if resolved_scalar is not None:
                    example = resolved_scalar
                elif self.current_node.meta.get("symbolic_scalar"):
                    example = self.shape_env.create_symbol(int(example), name)
            elif self.shape_env is not None and self.current_node.meta.get("symbolic_scalar"):
                example = self.shape_env.create_symbol(int(example), name)
            scalar_text = self.current_node.meta.get("data_extent_scalar")
            if scalar_text is not None:
                # A length the data decided upstream, handed in as a number.
                example = self._data_extent_expr(scalar_text)
            # A value rather than a tensor: recorded so that a step which asks
            # what this input is learns that it is not a tensor, and returned
            # unchanged so that whatever asked for it can use it.
            self.graph_inputs[name] = example
            self.graph_input_names.append(name)
            return example

        static_input = bool(
            getattr(self.current_node, "meta", {}).get("aot_static_input", False)
        )
        if self.shape_env is None or static_input:
            sizes, strides = self.static_sizes_strides(example)
            offset = sympy.Integer(example.storage_offset())
        else:
            bw_resolved = (
                self._resolve_backward_symbolic_tensor(example, name)
                if self.is_backward
                else None
            )
            if bw_resolved is not None:
                sizes, strides, offset = bw_resolved
            else:
                sizes, strides, offset = self.symbolic_sizes_strides_storage_offset(example, name)
        extents = getattr(self.current_node, "meta", {}).get("data_extents")
        if extents:
            sizes, strides = self._data_extent_layout(example, sizes, strides, extents)
        buffer = InputBuffer(
            name=name,
            layout=FixedLayout(_value_device(example), example.dtype, sizes, strides),
        )
        # A value is made out of a box that decides what to do with it, over
        # storage that decides where the bytes are.  An input is not computed,
        # so its storage is a buffer that was handed to us rather than one this
        # region made -- which is the fact that later frees a caller back to
        # being able to go on holding it.
        tensor = TensorBox.create(buffer)

        self.name_to_buffer[buffer.name] = buffer
        self.buffers.append(buffer)
        self.graph_inputs[name] = tensor
        self.graph_input_storage_offsets[name] = offset
        self.graph_inputs_original[name] = buffer
        self.graph_input_names.append(name)
        for kind, expressions in (("size", sizes), ("stride", strides)):
            for dim, expr in enumerate(expressions):
                _record_symbolic_input_source(tensor, dim, expr, kind)
        return tensor

    def _resolve_backward_symbolic_scalar(self, example, name):
        """Reuse forward symbol bindings for backward scalar placeholders."""
        spec = getattr(self.current_node, "meta", {}).get("aot_sym_spec")
        fw_hints = getattr(self.module, "meta", {}).get("aot_fw_sym_hints")
        if not (isinstance(spec, tuple) and len(spec) == 2 and spec[0] == "scalar") or fw_hints is None:
            return None
        if not isinstance(example, int) or isinstance(example, bool):
            return None
        expr_spec = spec[1]
        sym_nodes = getattr(self, "_bw_fw_sym_nodes", None)
        if sym_nodes is None:
            sym_nodes = self._bw_fw_sym_nodes = {}
        if isinstance(expr_spec, int):
            return sympy.Integer(expr_spec) if expr_spec == int(example) else None
        if not isinstance(expr_spec, str):
            return None
        if expr_spec in fw_hints:
            existing = sym_nodes.get(expr_spec)
            if existing is not None:
                return existing.expr if int(existing.hint) == int(example) else None
            sym = self.shape_env.create_symbol(int(example), name)
            sym_nodes[expr_spec] = self.shape_env.create_symintnode(sym, hint=int(example))
            return sym
        try:
            parsed = sympy.sympify(expr_spec)
            free = parsed.free_symbols
            if free and all(str(s) in sym_nodes for s in free):
                subs_expr = {s: sym_nodes[str(s)].expr for s in free}
                subs_val = {s: int(sym_nodes[str(s)].hint) for s in free}
                if int(parsed.subs(subs_val)) == int(example):
                    return sympy.expand(parsed.subs(subs_expr))
        except Exception:
            return None
        return None

    def _resolve_backward_symbolic_tensor(self, example, name):
        """Reuse forward symbol bindings and static dims for backward tensor inputs."""
        spec = getattr(self.current_node, "meta", {}).get("aot_sym_spec")
        fw_hints = getattr(self.module, "meta", {}).get("aot_fw_sym_hints")
        if not (isinstance(spec, tuple) and len(spec) == 2 and spec[0] == "tensor") or fw_hints is None:
            return None
        dim_specs = spec[1]
        ex_sizes = tuple(int(s) for s in example.size())
        ex_strides = tuple(int(s) for s in example.stride())
        if len(dim_specs) != len(ex_sizes):
            return None

        from tensorplay.graph.experimental.sym_node import SymNode
        from tensorplay.graph.experimental.symbolic_shapes import (
            DimDynamic,
            StatelessSymbolicContext,
        )

        sym_nodes = getattr(self, "_bw_fw_sym_nodes", None)
        if sym_nodes is None:
            sym_nodes = self._bw_fw_sym_nodes = {}

        custom_sizes: list[Any] = []
        dim_dynamics: list[DimDynamic] = []
        new_sym_bindings: list[tuple[int, str]] = []
        pending_names: dict[str, int] = {}

        for idx, (dim_spec, concrete) in enumerate(zip(dim_specs, ex_sizes)):
            if isinstance(dim_spec, int):
                if dim_spec != concrete:
                    return None
                custom_sizes.append(concrete)
                dim_dynamics.append(DimDynamic.STATIC)
            elif isinstance(dim_spec, str) and dim_spec in fw_hints:
                existing = sym_nodes.get(dim_spec)
                if existing is not None:
                    if int(existing.hint) != concrete:
                        return None
                    custom_sizes.append(existing)
                    dim_dynamics.append(DimDynamic.STATIC)
                elif dim_spec in pending_names:
                    # Same symbol twice on one placeholder: let first bind it,
                    # fall back if repeated within a single tensor.
                    return None
                else:
                    pending_names[dim_spec] = idx
                    new_sym_bindings.append((idx, dim_spec))
                    custom_sizes.append(concrete)
                    dim_dynamics.append(DimDynamic.DYNAMIC)
            elif isinstance(dim_spec, str):
                try:
                    parsed = sympy.sympify(dim_spec)
                    free = parsed.free_symbols
                    if not free or not all(str(s) in sym_nodes for s in free):
                        return None
                    subs_expr = {s: sym_nodes[str(s)].expr for s in free}
                    subs_val = {s: int(sym_nodes[str(s)].hint) for s in free}
                    if int(parsed.subs(subs_val)) != concrete:
                        return None
                    bound_expr = sympy.expand(parsed.subs(subs_expr))
                    custom_sizes.append(
                        self.shape_env.create_symintnode(bound_expr, hint=concrete)
                    )
                    dim_dynamics.append(DimDynamic.STATIC)
                except Exception:
                    return None
            else:
                return None

        ctx = StatelessSymbolicContext(
            dynamic_sizes=dim_dynamics,
            dynamic_strides=[DimDynamic.INFER_STRIDE] * len(custom_sizes),
        )
        raw_sizes, raw_strides, raw_offset = (
            self.shape_env._create_symbolic_sizes_strides_storage_offset(
                tuple(custom_sizes),
                ex_strides,
                int(example.storage_offset()),
                name,
                ctx,
            )
        )
        for idx, sym_name in new_sym_bindings:
            sym_val = raw_sizes[idx]
            if isinstance(sym_val, SymNode):
                sym_nodes[sym_name] = sym_val

        def _expr(value):
            return value.expr if isinstance(value, SymNode) else sympy.sympify(value)

        return (
            [_expr(v) for v in raw_sizes],
            [_expr(v) for v in raw_strides],
            _expr(raw_offset),
        )

    def _data_extent_expr(self, text: str):
        """A data-decided extent recorded on an input, in this region's symbols.

        The traced region names each data-decided length once (``d0``,
        ``d1`` ...).  Every input axis carrying the same length is given the
        same unbacked symbol here, so the kernels reading them agree on it,
        and the symbol is bound from the first input that has it as an axis.
        """

        from . import unbacked

        table = getattr(self, "_data_extent_symbols", None)
        if table is None:
            table = self._data_extent_symbols = {}
        hints = getattr(self.module, "meta", {}).get("data_extent_hints", {})
        expr = sympy.sympify(text)
        mapping = {}
        for symbol in expr.free_symbols:
            key = str(symbol)
            if key not in table:
                table[key] = unbacked.fresh_extent(hints.get(key))
            mapping[symbol] = table[key]
        return expr.xreplace(mapping)

    def _data_extent_layout(self, example, sizes, strides, extents):
        """An input's layout with its data-decided axes made symbolic.

        The strides of a dense value follow from its sizes and the order of
        its axes in memory; that order is read off the example, and the
        resulting strides must reproduce the example's at the sample length.
        """

        sizes = list(sizes)
        bound = getattr(self, "_data_extent_bound", None)
        if bound is None:
            bound = self._data_extent_bound = set()
        for dim, text in enumerate(extents):
            if not text or dim >= len(sizes):
                continue
            expr = self._data_extent_expr(text)
            if not isinstance(expr, sympy.Symbol) and not (
                expr.free_symbols <= bound
            ):
                raise NotImplementedError(
                    f"input axis {dim} is {expr}, which no input binds on its own"
                )
            if isinstance(expr, sympy.Symbol):
                if expr not in bound:
                    # The example in hand is the best guide for choosing
                    # between kernels; it is never used to decide correctness.
                    self.sizevars.shape_env.var_to_hint_override[expr] = max(
                        int(example.shape[dim]), 1
                    )
                bound.add(expr)
            sizes[dim] = expr
        example_strides = [int(s) for s in example.stride()]
        order = sorted(range(len(sizes)), key=lambda d: (example_strides[d], -d))
        new_strides = [sympy.S.Zero] * len(sizes)
        running = sympy.S.One
        for dim in order:
            new_strides[dim] = running
            running = running * sizes[dim]
        hints = {
            symbol: self.sizevars.optimization_hint(symbol, fallback=1)
            for expr in sizes
            for symbol in sympy.sympify(expr).free_symbols
        }
        at_hint = [int(sympy.sympify(s).xreplace(hints)) for s in new_strides]
        dense = all(
            at_hint[d] == example_strides[d] or int(example.shape[d]) <= 1
            for d in range(len(sizes))
        )
        if not dense:
            raise NotImplementedError(
                "an input whose length the data decides is not laid out densely"
            )
        return sizes, new_strides

    def _materialize_embedded_tensor(self, value):
        """A constant tensor a graph holds is read as a buffer.

        A value that was written into the graph as a constant has no node of
        its own, so the walk gives it a named buffer the first time it is read
        and reuses that buffer for every later read of the same value.
        """

        if isinstance(value, tp.Tensor):
            key = id(value)
            cached = self._embedded_tensor_constants.get(key)
            if cached is None:
                cached = self.add_tensor_constant(value)
                self._embedded_tensor_constants[key] = cached
            return cached
        return value

    def call_module(self, target, args, kwargs):
        """A region is never a call to another region."""

        raise AssertionError

    @classmethod
    def _in_recorded_dtype(cls, val, result):
        """A node's value in the element type the trace recorded for it.

        The recorded value is what the program computed when it ran, so its
        element type is the node's.  A lowering works the type out from the
        operands it was handed, and the operands cannot say that the operation
        changed the type on its own: a mixed-precision run computes some
        operations wider than their operand and others narrower, without a
        conversion appearing in the program.  A value that came out in another
        type is read as the recorded one here, in the loop that computes it,
        so every buffer that holds it and every reader of it agree with what
        the program saw.
        """

        if isinstance(result, (list, tuple)):
            if isinstance(val, (list, tuple)) and len(val) == len(result):
                return type(result)(
                    [cls._in_recorded_dtype(v, r) for v, r in zip(val, result)]
                )
            return result
        if not isinstance(result, TensorBox) or not _is_tensor(val):
            return result
        try:
            have = result.get_dtype()
        except NotImplementedError:
            # A value of several parts has no one type to compare.
            return result
        if have == val.dtype:
            return result
        from .op_lowerings import to_dtype

        return to_dtype(result, val.dtype)

    @staticmethod
    def _has_complex_ir_arg(args, kwargs) -> bool:
        from .op_lowerings import _is_complex

        for item in pytree.tree_leaves((args, kwargs)):
            if isinstance(item, (TensorBox, IRNode)):
                try:
                    dtype = item.get_dtype()
                except Exception:
                    dtype = None
                if dtype is not None and _is_complex(dtype):
                    return True
        return False

    def call_method(self, target, args, kwargs):
        """What the region means by a method call, as a value the rest can be
        written against.

        A method call names its operation with a string and takes the object
        it is called on first.  A lowering is looked up for the method's bare
        name and overload spellings; view-like methods pass their shape as
        varargs while the lowering expects a tuple, so the trailing arguments
        are packed first.  An in-place method (trailing underscore) with no
        lowering is handed to the framework whole -- the receiver leads the
        inputs and the mutation is recorded so the call is not dropped as dead.
        Any other method the backend has no lowering for stays a boundary the
        compiler does not cross, exactly as before.
        """

        if not isinstance(target, str):
            raise AssertionError
        node = V.graph.current_node
        name = target_name(target)
        args = pytree.tree_map(self._materialize_embedded_tensor, args)
        kwargs = pytree.tree_map(self._materialize_embedded_tensor, kwargs)
        in_place = name.endswith("_")
        lowering = None if in_place else (
            user_lowerings.get(node)
            or user_lowerings.get(target)
            or find_lowering(name)
        )
        force_extern = False
        if lowering is not None and (
            fallback_node_due_to_unsupported_type(node)
            or self._has_complex_ir_arg(args, kwargs)
        ):
            lowering = None
            force_extern = True
        with self.set_current_node(node), set_current_node(node):
            if lowering is not None:
                method_args = args[1:]
                if name in {
                    "view", "reshape", "permute", "expand", "repeat",
                    "new_zeros", "new_ones", "new_empty",
                }:
                    if len(method_args) != 1 or not isinstance(
                        method_args[0], (list, tuple)
                    ):
                        method_args = (tuple(method_args),)
                result = lowering(args[0], *method_args, **kwargs)
            elif in_place or force_extern:
                result = self.make_extern(node, args, kwargs)
            else:
                raise AssertionError
            result = self._in_recorded_dtype(node.meta.get("val"), result)

        result = self._mark_reuse(node, result)
        assign_origin_node(result, node)
        return result

    def call_function(self, target, args, kwargs):
        """What the region means by a call, as a value the rest can be written
        against.

        A lowering the program wrote for this operation itself is asked before
        the built-in one for the name the operation happens to be called under,
        because those two describe different operations that share a spelling.
        With neither, the call is handed to the framework whole: slower than a
        kernel and correct, and the only thing left to say.
        """

        node = V.graph.current_node
        args = pytree.tree_map(self._materialize_embedded_tensor, args)
        kwargs = pytree.tree_map(self._materialize_embedded_tensor, kwargs)
        name = target_name(target)
        if getattr(target, "__module__", None) in ("operator", "_operator") and all(
            isinstance(arg, (int, float, bool, sympy.Basic)) for arg in args
        ):
            if target is operator.floordiv and all(sympy.sympify(arg).is_integer for arg in args):
                return FloorDiv(*args)
            return target(*args, **kwargs)
        if name == "getitem" and args and isinstance(args[0], (list, tuple)):
            # Indexing a result tuple is answered here rather than called out
            # to: a value that is already computed is addressed, not recomputed.
            return self._mark_reuse(node, args[0][args[1]])
        if (
            name == "getitem"
            and len(args) == 2
            and isinstance(args[0], (TensorBox, ir.BaseView))
            and not self._has_complex_ir_arg((args[0],), {})
        ):
            # Basic indexing names a window of the value: written as views it
            # is read in place by whatever consumes it.
            from .op_lowerings import _as_box, lower_basic_getitem

            with self.set_current_node(node), set_current_node(node):
                viewed = lower_basic_getitem(_as_box(args[0]), args[1])
            if viewed is not None:
                viewed = self._mark_reuse(node, viewed)
                assign_origin_node(viewed, node)
                return viewed
            if isinstance(args[1], TensorBox) and args[1].get_dtype() in (
                tp.bool,
                tp.uint8,
            ):
                # ``value[mask]`` is the gather of the positions the mask
                # holds; its length is a data-decided symbol.
                from .op_lowerings import _as_box, index_tensor

                with self.set_current_node(node), set_current_node(node):
                    selected = index_tensor(_as_box(args[0]), [args[1]])
                selected = self._mark_reuse(node, selected)
                assign_origin_node(selected, node)
                return selected

        lowering = (
            user_lowerings.get(node)
            or user_lowerings.get(target)
            or (target if getattr(target, "_tp_lowering_function", False) else None)
            or find_lowering(name)
        )
        if lowering is not None:
            from . import unbacked as _unbacked

            if _unbacked.is_producer_wrapper(target):
                lowering = None
        if lowering is not None and (
            fallback_node_due_to_unsupported_type(node)
            or (
                name not in ("view.dtype", "view_as_complex")
                and self._has_complex_ir_arg(args, kwargs)
            )
        ):
            # A value no kernel here can hold is read or written by this call,
            # so the framework runs the call and the region keeps the rest.
            lowering = None
        with self.set_current_node(node), set_current_node(node):
            if lowering is not None:
                result = lowering(*args, **kwargs)
                if result is None and _is_tensor(node.meta.get("val")):
                    # The lowering answered nothing, which is how one says the
                    # call is not a shape it covers -- a product measured under
                    # extents no candidate was written for, say.  The program
                    # computed a value here when it ran, so the call is handed
                    # to the framework rather than left as a name nothing ever
                    # fills.
                    result = self.make_extern(node, args, kwargs)
            else:
                result = self.make_extern(node, args, kwargs)
            result = self._in_recorded_dtype(node.meta.get("val"), result)

        result = self._mark_reuse(node, result)
        # Which node of the region this value was made by, so that a report
        # about it can name where it came from.
        assign_origin_node(result, node)
        return result

    def output(self, target, args, kwargs):
        """What the region hands back, put in memory before it is recorded.

        A caller reads an output out of memory, so however the value was
        arrived at -- still held in a box, or already a bare view -- it is put
        in memory first, and a stride a caller does not read is matched back to
        the stride the region said it had so that the two descriptions of the
        same value agree.
        """

        result = super().output(target, args, kwargs)
        if not isinstance(result, (tuple, list)):
            # A subgraph may hand back a single value without wrapping it.
            result = (result,)

        fx_node_args = self.current_node.args[0] if self.current_node is not None else ()
        if not isinstance(fx_node_args, (tuple, list)):
            fx_node_args = (fx_node_args,)
        has_fx_nodes = len(fx_node_args) == len(result)

        for idx, value in enumerate(result):
            if isinstance(value, tp.SymInt):
                maybe = value.maybe_as_int()
                if maybe is not None:
                    value = sympy.Integer(maybe)
                elif hasattr(value, "node") and hasattr(value.node, "expr"):
                    value = value.node.expr
                elif hasattr(value, "expr"):
                    value = value.expr
                else:
                    value = sympy.sympify(str(value))
            # What an output is allowed to be.  A value is somewhere memory
            # can be given, something already known without computing it, or a
            # shape; anything else is a node type this walk cannot account
            # for, and being told here is far cheaper than being told much
            # later by a kernel that cannot read what it was handed.
            if not isinstance(value, _allowed_output_types):
                raise AssertionError(
                    f"Unexpected output types: {[type(value)]}, full result: {value}"
                )
            if value is None:
                # A result the program returns as nothing: written out as
                # nothing, and named by nothing.
                self.graph_outputs.append(ir.NoneAsConstantBuffer())
                continue
            realized = self.realize_input(value, allow_shared=True)
            if has_fx_nodes and isinstance(realized, (Buffer, ir.BaseView)):
                fx_node = fx_node_args[idx]
                meta_val = fx_node.meta.get("val") if hasattr(fx_node, "meta") else None
                if _is_tensor(meta_val):
                    realized = self._align_output_strides(realized, meta_val)
            self.graph_outputs.append(realized)
        self._separate_aliased_outputs()
        self.single_output = len(self.graph_outputs) == 1
        self.finalize()

    def _align_output_strides(self, realized, meta_val):
        """Preserve dense output strides recorded in graph metadata.

        A region output may be consumed by downstream ``view()`` or backward
        code expecting the traced stride layout (for example a ``contiguous``
        output saved for backward).  Freezing flexible layouts to the recorded
        strides here prevents ``finalize()`` from rewriting them into a
        transposed or padded layout incompatible with ``view()``.
        """

        try:
            raw_strides = meta_val.stride()
        except Exception:
            return realized
        if not raw_strides or len(raw_strides) != len(realized.get_size()):
            return realized
        meta_strides = []
        for s in raw_strides:
            if isinstance(s, tp.SymInt):
                maybe = s.maybe_as_int()
                if maybe is not None:
                    meta_strides.append(int(maybe))
                elif hasattr(s, "node") and hasattr(s.node, "expr"):
                    meta_strides.append(s.node.expr)
                else:
                    return realized
            elif isinstance(s, (int, sympy.Expr)):
                meta_strides.append(s)
            else:
                return realized
        # Skip outputs carrying unbacked symbolic strides or broadcasted
        # zero-stride dimensions, which cannot be enforced as owning strides.
        if any(
            getattr(s, "free_symbols", None)
            and any(str(sym).startswith(("u", "i")) for sym in s.free_symbols)
            for s in meta_strides
        ):
            return realized
        if any(self.sizevars.statically_known_equals(s, 0) for s in meta_strides):
            return realized
        is_view_val = False
        try:
            is_view_val = bool(meta_val._is_view())
        except Exception:
            pass
        has_symbolic_size = any(
            isinstance(dim, sympy.Expr) and bool(dim.free_symbols)
            for dim in realized.get_size()
        )
        is_view_out = is_view_val or isinstance(realized, ir.BaseView)
        try:
            if is_view_out or has_symbolic_size:
                aligned = IrExternKernel.require_stride_order(
                    realized,
                    ir.get_stride_order(meta_strides, self.sizevars.shape_env),
                    allow_padding=False,
                )
            else:
                aligned = IrExternKernel.require_exact_strides(
                    realized, meta_strides, allow_padding=False
                )
        except NotImplementedError:
            return realized
        if isinstance(aligned, TensorBox):
            return self.realize_input(aligned, allow_shared=True)
        return aligned

    @staticmethod
    def _traced_storage(node):
        """Which memory the traced program's value for a node lived in."""

        val = node.meta.get("val") if hasattr(node, "meta") else None
        if _is_tensor(val) and val.defined():
            try:
                # The storage is the memory, so its identity is asked for rather
                # than the address of an element of it: two values over one
                # storage are that memory however they are offset into it, and a
                # value that describes one instead of holding it still names it.
                return val.untyped_storage()._cdata
            except (RuntimeError, AttributeError):
                pass
        # Recorded tensor metadata carries shapes/strides without a live
        # Storage object.  Walk back through pure view operations in the Graph
        # graph so outputs that already aliased in the traced program (such as
        # q/k/v slices from chunk(qkv) or reshaped views of a saved activation)
        # are recognised as intentionally shared rather than redundantly copied.
        # Copying ops (clone, contiguous, copy, arithmetic) stop the walk so
        # outputs that had distinct storages in the traced program remain
        # separated.
        if not hasattr(node, "op"):
            return None
        cur = node
        seen: set[int] = set()
        _VIEW_OPS = frozenset({
            "view", "reshape", "_unsafe_view", "transpose", "permute",
            "slice", "select", "squeeze", "unsqueeze", "expand",
            "detach", "alias", "t", "narrow", "as_strided",
            "diagonal", "movedim", "moveaxis", "swapaxes", "swapdims",
            "unflatten", "flatten", "view_as_real", "view_as_complex",
        })
        _MULTI_VIEW_OPS = frozenset({
            "chunk", "split", "split_with_sizes", "tensor_split", "unbind",
        })
        while hasattr(cur, "op") and id(cur) not in seen:
            seen.add(id(cur))
            if cur.op == "placeholder":
                return ("graph_root", id(cur))
            if cur.op != "call_function" or not cur.args:
                return ("graph_root", id(cur))
            tgt = cur.target
            if tgt is operator.getitem:
                src = cur.args[0]
                if (
                    hasattr(src, "op")
                    and src.op == "call_function"
                    and src.args
                    and target_name(src.target).split(".", 1)[0] in _MULTI_VIEW_OPS
                ):
                    cur = src.args[0]
                    continue
                return ("graph_root", id(cur))
            base_name = target_name(tgt).split(".", 1)[0]
            if base_name in _VIEW_OPS:
                cur = cur.args[0]
                continue
            return ("graph_root", id(cur))
        return ("graph_root", id(cur))

    def _separate_aliased_outputs(self) -> None:
        """Give an output memory of its own where the program gave it some.

        Inside the region a copy that changes nothing may be the value it
        copies, since nothing writes to either.  An output leaves the region,
        though, and a caller may write to it: if it came back as one of the
        region's inputs, or as the same memory as another output, the write
        would reach the other one too.  So an output whose memory is an input's
        or an earlier output's is copied -- unless the traced program itself
        returned that memory, in which case sharing it is what was asked for.
        """

        graph_outputs = self.current_node.args[0] if self.current_node is not None else ()
        if not isinstance(graph_outputs, (tuple, list)):
            graph_outputs = (graph_outputs,)
        if len(graph_outputs) != len(self.graph_outputs):
            return
        placeholder_storage = {}
        for node in self.module.graph.nodes:
            if node.op == "placeholder":
                placeholder_storage[self.qualify_name(node.target)] = self._traced_storage(node)
        claimed: dict = {}
        for position, (out, graph_node) in enumerate(zip(self.graph_outputs, graph_outputs)):
            if not isinstance(out, (Buffer, ReinterpretView)):
                continue
            storage = out.data.get_name() if isinstance(out, ReinterpretView) else out.get_name()
            traced = self._traced_storage(graph_node)
            if storage in placeholder_storage:
                shared = traced is not None and traced == placeholder_storage[storage]
            elif storage in claimed:
                shared = traced is not None and traced == claimed[storage]
            else:
                claimed[storage] = traced
                continue
            if shared:
                continue
            copied = IrExternKernel.copy_input(out)
            self.graph_outputs[position] = self.realize_input(copied)


    def _update_scheduler(self) -> None:
        """(Re)build the scheduler for this region.

        Built with storing of compiled device code switched off: a measurement
        that had already written some would be measuring a program that had
        already paid for writing it, and the schedule it chose would be chosen
        against that rather than against the work.
        """

        from .scheduler import Scheduler

        with config.patch("triton.store_cubin", False):
            self.scheduler = Scheduler(self.operations)

    @property
    def is_dual_wrapper_mode(self) -> bool:
        """Whether both a just-in-time and an ahead-of-time form are written.

        Written when the region is being built ahead of time and at least one
        device in it is written by the kernel-writing printer, since that is the
        case where the just-in-time form is what tunes the kernels.
        """

        from . import ir

        if not self.aot_mode or config.triton.autotune_at_compile_time:
            return False
        return any(ir.is_triton(d) for d in self.device_types)

    def init_wrapper_code(
        self,
        is_subgraph: bool = False,
        subgraph_name: str | None = None,
        parent_wrapper_code=None,
        partition_signatures=None,
    ) -> None:
        """Prepare whatever the code for this region is written into.

        A piece compiled on its own is written into a function of its own rather
        than into the code around it, and what it needs is decided here: that it
        is a piece, what it is called, and the code it will be called from.
        Which printer writes it is the device's own, asked of the device -- and
        a device answers only once it has been equipped, so it is equipped here,
        before anything can ask.
        """

        from .codegen.common import get_wrapper_codegen_for_device, init_backend_registration

        init_backend_registration()

        device_types = self.device_types.copy()
        device_types.discard("cpu")
        device_types.discard("meta")
        if len(device_types) > 1:
            raise AssertionError(
                "Does not support mixing {}".format("+".join(device_types))
            )
        only_cpu = len(device_types) == 0
        self.device_type = "cpu" if only_cpu else device_types.pop()

        # The device this region's code is written for is asked how to spell
        # the things a wrapper cannot spell for itself -- which device to make
        # current, which stream to wait on -- before the wrapper is made, so
        # that the wrapper is never written without them.
        self.device_ops = get_device_op_overrides(self.device_type)

        wrapper_code_gen_cls = get_wrapper_codegen_for_device(
            self.device_type, self.cpp_wrapper, self.graph_wrapper
        )
        if wrapper_code_gen_cls is None:
            raise AssertionError(f"Device {self.device_type} not supported")
        self.wrapper_code = wrapper_code_gen_cls.create(
            is_subgraph,
            subgraph_name,
            parent_wrapper_code,
            partition_signatures,
        )

    def codegen(self):
        """Print this region: the kernels, and the program that calls them."""

        self.init_wrapper_code()

        self._update_scheduler()
        if config.draw_orig_graph:
            V.debug.draw_orig_graph(self.orig_gm, self.scheduler.nodes)

        self.wrapper_code.push_codegened_graph(self)
        self.scheduler.codegen()

        log.debug(
            "Finished codegen for all nodes. The list of kernel names available: %s",
            V.graph.all_codegen_kernel_names,
        )

        result = self.wrapper_code.generate(self.is_inference)
        self.wrapper_code.pop_codegened_graph()
        return result

    def codegen_subgraph(self, parent_graph) -> None:
        """Print this piece into the program of the region that runs it.

        A piece's kernels and calls go into the region's own program, so the
        piece writes with the region's printer and for the region's devices,
        and nothing is finished here: the region finishes the program once
        every piece in it has been printed.
        """

        self.wrapper_code = parent_graph.wrapper_code
        self.device_ops = parent_graph.device_ops
        self.cpp_wrapper = parent_graph.cpp_wrapper
        self.device_types = parent_graph.device_types
        self.device_idxs = parent_graph.device_idxs
        self.device_type = parent_graph.device_type

        self._update_scheduler()
        self.scheduler.codegen()

    def _compile_to_module_lines(self, wrapper_code):
        """Write this region's printed program and load it back."""
        return _load_python_wrapper(
            wrapper_code,
            {
                **self.constants,
                **self.torchbind_constants,
                **self.opaque_value_type_classes,
            },
        )

    def compile_to_module(self):
        """This region as something built, named, and callable on its own.

        What comes back is a built artifact rather than a program object: it
        knows the key it was built under and the file it was written to, so
        the same region asked for again is recognised as the same region and
        the built file is reached rather than rebuilt.

        A region lowered under a key is published under that key, so a later
        process reaches the finished artifact instead of lowering, scheduling,
        printing and building it again.  The builder that runs on the stored
        wrapper is content-addressed on its own, so the stored wrapper reaches
        the binary it built the first time.
        """

        wrapper_code, _ = self.codegen()
        module = realize_region(
            wrapper_code,
            constants=self.constants,
            opaque_value_type_classes=self.opaque_value_type_classes,
            torchbind_constants=self.torchbind_constants,
        )
        _publish_graph_artifact(
            self.artifact_key,
            wrapper_code,
            self.constants,
            self.opaque_value_type_classes,
            self.single_output,
            self.torchbind_constants,
            guard_sources=self.artifact_guard_sources,
            fw_sym_summary=getattr(self, "artifact_fw_sym_summary", None),
        )
        return module

    def _compile_to_cpp_module(self, wrapper_code: CppWrapperCode):
        """Compile this region's C++ wrapper into a shared object."""
        return _build_cpp_wrapper(wrapper_code)

    def finalize(self) -> None:
        """Settle every buffer's layout, now that the region is all known.

        A buffer's layout may still change while the region is being lowered,
        because a later operation can still say what shape it wants.  Once the
        region is complete nothing can, so each one is decided here: what the
        shape is and in what order the elements lie.  Deciding it later, at the
        point a kernel first reads the buffer, is what makes a layout change
        visible to code that has already been written against the old one.
        """

        for buf in self.buffers:
            buf.decide_layout()





    # -- one node ---------------------------------------------------------


    def process_subgraph_nodes(self, graph_module, args):
        """The value a subgraph yields, with its nodes lowered into this region.

        A subgraph is a graph in its own right, and lowering one means running it
        here: each of its nodes is lowered by this region's own lowerings and
        becomes a node of this region, so that what the subgraph computes can be
        fused with what surrounds it rather than being a separate program with
        its own boundary.

        ``args`` holds one value per placeholder.  Placeholders are counted on
        their own rather than indexed by a node's position among all nodes,
        because a graph need not begin with its placeholders -- a decomposition
        that runs across the subgraph can leave operations between them -- and
        indexing by position would then read past the end of ``args``.
        """

        from ....graph import Interpreter as _Interpreter

        output = _MISSING
        placeholder_idx = 0
        for node in graph_module.graph.nodes:
            if node.op == "placeholder":
                if node in self.env:
                    raise AssertionError("expected: node not in env")
                self.env[node] = args[placeholder_idx]
                placeholder_idx += 1
                continue
            if node.op == "output":
                output_args, kwargs = self.fetch_args_kwargs_from_env(node)
                output = _Interpreter.output(self, node, output_args, kwargs)
                continue
            if node in self.env:
                raise AssertionError("expected: node not in env")
            self.env[node] = self.run_node(node)

        if output is _MISSING:
            raise RuntimeError("No output node found in graph")
        return output

    @staticmethod
    def can_inline_constant(t) -> bool:
        """Whether a constant is small enough to be written into the body.

        A handful of numbers, or one short row of them, is cheaper written
        where it is used than carried as a value of its own -- there is no
        buffer to allocate, and no name to keep.  Anything larger is worth a
        buffer, because then it is computed once rather than read out of the
        program text at every use.
        """

        return len(t.shape) == 1 and t.shape[0] <= 8

    def add_tensor_constant(self, data, name: str | None = None):
        """A value held by the program rather than computed, as a buffer.

        It is given a buffer like anything else so that reading it costs the
        same as reading anything else.  The value is recorded under the name
        the buffer got -- which :meth:`allocate_non_dup_const_name` has already
        done, since it is the one that decides the name and the wrapper needs
        the value under exactly that name to fill the buffer in.
        """

        new_name = self.allocate_non_dup_const_name(name, data)
        return TensorBox.create(
            ConstantBuffer(
                name=new_name,
                layout=FixedLayout(
                    data.device,
                    data.dtype,
                    *self.static_sizes_strides(data),
                ),
            )
        )

    def get_attr(self, target: str, args, kwargs):
        """What a name the program read off itself stands for.

        A weight is the common case: a value that is already there before
        anything runs, so nothing computes it and it is simply carried.  A
        value small enough to write into the body is written there instead,
        since a buffer it can fit in would cost more to allocate than the value
        occupies.  A graph read off the program is a region in its own right
        and is lowered as one.
        """

        getter = getattr(self.module, "_get_attr", None)
        value = getter(target) if callable(getter) else getattr_recursive(self.module, target)

        # A graph is recognised by what reading a node from it needs, not by
        # merely carrying one: a module that happens to hold a graph of its own
        # is still a value this region can hold, and refusing to read it as a
        # region is what keeps a weight from being mistaken for one.
        if hasattr(value, "graph") and hasattr(value, "code"):
            if target in self.seen_subgraphs:
                return self.seen_subgraphs[target]
            out = Subgraph(name=target, graph_module=value)
            self.seen_subgraphs[target] = out
            return out

        if not isinstance(value, tp.Tensor):
            raise AssertionError(f"Expected a tensor, got {type(value)}")

        if self.can_inline_constant(value):
            from .op_lowerings import tensor

            return tensor(
                value.tolist(),
                dtype=value.dtype,
                device=value.device,
            )

        return self.add_tensor_constant(value, target)

    def allocate_non_dup_const_name(self, name, data) -> str:
        """A name for a constant that no other constant is already using.

        The name a program gave is not usable as it stands: it may hold a dot,
        and it says nothing about which region of which program it came from.
        So it is given this region's prefix, anything a name cannot hold becomes
        an underscore, and a name already taken gets a number -- because two
        constants under one name would be one constant as far as anything
        reading by name can tell.

        The value itself is recorded under the name decided on here, along with
        a description of it that does not depend on reading the value, and the
        name the program gave, so that a later step can tell which is which.
        """

        if name is None:
            name = f"constant{len(self.constants)}"
        orig_name = name
        if name[0].isdigit():
            # A name may not begin with a digit where it is written as a name.
            name = f"constant_{name}"
        name = normalize_name(self.qualify_name(name))
        prefix = name
        counter = 0
        while name in self.constants:
            name = f"{prefix}_{counter}"
            counter += 1
        self.constants[name] = data
        self.constant_reprs[name] = (
            f"{data.device!r} {data.dtype!r} "
            f"{tuple(data.size())!r} {tuple(data.stride())!r} "
            f"{hash(data):x}"
        )
        self.allocated_constant_name[name] = orig_name
        return name

    def constant_name(self, name: str, device_override: Any) -> str:
        if device_override is None or self.constants[name].device == device_override:
            return name
        non_dup_const_name = self.allocate_non_dup_const_name(
            f"{name}_{device_override.type}{device_override.index or 0}",
            self.constants[name].to(device_override),
        )
        if non_dup_const_name not in self.constants:
            raise AssertionError(
                f"{non_dup_const_name} should be in V.graph.constants already"
            )
        return non_dup_const_name

    @contextlib.contextmanager
    def set_current_wrapper_code(self):
        """Write into a different place for a while, and go back to the old one.

        A piece compiled on its own is written into a function of its own, and
        whatever is written while that happens is not part of the code around it.
        So the place being written into is saved and put back, which is what lets
        one region be written out while another is still open without the two
        writing into each other.
        """

        old = self.wrapper_code
        try:
            yield
        finally:
            self.wrapper_code = old

    def make_subgraph(self, gm, example_inputs, subgraph_name: str):
        """A piece of this region, compiled on its own and called from here.

        Everything the piece shares with the region it came from is passed
        along, so that what is compiled is the piece itself and nothing else.
        Its name is qualified by this region's, so that two regions that each
        contain a piece by the same name do not collide.
        """

        return SubgraphLowering(
            self,
            gm,
            example_inputs,
            shape_env=self.shape_env,
            cpp_wrapper=self.cpp_wrapper,
            aot_mode=self.aot_mode,
            extern_node_serializer=self.extern_node_serializer,
            is_inference=self.is_inference,
            is_backward=self.is_backward,
            name=f"{self.name}_{subgraph_name}" if self.name else subgraph_name,
        )


def _ints(value) -> tuple:
    """An operator argument that may be one int or a sequence of them."""

    if value is None:
        return ()
    if isinstance(value, int):
        return (int(value),)
    return tuple(int(v) for v in value)



def _is_tensor(value) -> bool:
    return (
        hasattr(value, "shape")
        and hasattr(value, "dtype")
        and hasattr(value, "stride")
        and not _is_absent_tensor(value)
    )


def _is_absent_tensor(value) -> bool:
    """Whether a value is the placeholder an operator returns for an output
    it was asked not to compute (a gradient masked off, say): it has no
    elements, no layout and no memory, so it stands for nothing."""

    defined = getattr(value, "defined", None)
    return callable(defined) and hasattr(value, "stride") and not defined()


__all__ = ["GraphLowering", "SubgraphLowering"]


class SubgraphLowering(GraphLowering):
    """A piece of a region, compiled on its own and called from the region.

    What this adds is only that the piece knows it is a piece: it is written
    into a function of its own rather than into the code around it, and the
    constants it was given belong to the region it came from, so they are
    recorded there rather than here.
    """

    def __init__(self, parent, *args, **kwargs) -> None:
        self.parent = parent
        super().__init__(*args, **kwargs)
        # Which inputs may be given over to be written into is stated in terms
        # of the order the surrounding region gave its values in, not this
        # piece's own order, so it is not this piece's to answer.
        self.bw_donated_idxs = None

    def allocate_non_dup_const_name(self, name, data) -> str:
        name = super().allocate_non_dup_const_name(name, data)
        # The code written for this piece shares the surrounding region's
        # module, and the values it was given as constants are attached to that
        # module from the outermost region's record of them.  Recording it here
        # alone would leave it missing there.
        root = self.parent
        while isinstance(root, SubgraphLowering):
            root = root.parent
        root.constants[name] = data
        return name

    def init_wrapper_code(
        self,
        is_subgraph: bool = False,
        subgraph_name: str | None = None,
        parent_wrapper_code=None,
        partition_signatures=None,
    ) -> None:
        super().init_wrapper_code(
            is_subgraph=True,
            subgraph_name=self.name,
            parent_wrapper_code=self.parent.wrapper_code,
        )
