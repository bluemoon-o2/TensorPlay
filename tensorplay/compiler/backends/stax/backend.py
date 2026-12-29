"""Compiler entry for the Stax backend.

The layers below hold the work: :mod:`loops` for the IR every device is
lowered to, :mod:`graph_lowering` for the captured-graph walk, and
and re-exports their names, so ``backend`` stays the single import
surface for the code generators and the tests.
"""
from __future__ import annotations

import gc
import inspect
import os
import sys
import warnings

from typing import Any

import tensorplay as tp

from ....graph import GraphModule
from ..._core.registry import check_backend_kwargs
from . import config
# Option patch each compile ``mode`` selects, keyed by the backend option
# namespace.  ``default`` leaves every knob at its built-in value;
# ``reduce-overhead`` replays the artifact through CUDA graphs;
# ``max-autotune(-no-cudagraphs)`` additionally selects the exhaustive
# search tier: the widened pointwise candidate table plus coordinate-descent
# refinement of every benchmark winner.
_MODE_OPTIONS: dict[str, dict[str, bool]] = {
    "default": {},
    "reduce-overhead": {
        "stax.cudagraphs": True,
    },
    "max-autotune-no-cudagraphs": {
        "stax.max_autotune": True,
        "stax.coordinate_descent_tuning": True,
    },
    "max-autotune": {
        "stax.max_autotune": True,
        "stax.cudagraphs": True,
        "stax.coordinate_descent_tuning": True,
    },
}

# Every backend option key accepted by ``stax`` (and therefore by explicit
# ``options`` dicts and mode patches alike).
_STAX_OPTIONS = (
    "stax.fusion",
    "stax.cuda_codegen",
    "stax.triton",
    "stax.cudagraphs",
    "stax.freezing",
    "stax.max_autotune",
    "stax.coordinate_descent_tuning",
    "stax.megakernel",
)

def _is_scalar(value: Any) -> bool:
    """Whether a captured graph argument is a plain Python number.

    A graph walk has to tell a constant apart from a produced value before it
    can emit one: a constant becomes a literal inside the kernel body, while a
    produced value becomes a load.  Booleans count as numbers here because a
    captured ``True``/``False`` is written into the body as 1.0/0.0, and
    complex is excluded because a kernel body has no complex literal form.
    """

    return isinstance(value, (bool, int, float))


def list_mode_options(mode: str | None = None) -> dict[str, Any]:
    """Return the optimization options each compile ``mode`` selects.

    With ``mode`` set, returns that mode's option patch; with ``mode``
    unset, returns the full mode-to-options mapping.  Unknown modes raise.
    The patch feeds the same validation path as explicit backend options,
    so options supplied by a caller override the mode patch per key.
    """

    try:
        return dict(_MODE_OPTIONS[mode]) if mode else dict(_MODE_OPTIONS)
    except KeyError as exc:
        raise RuntimeError(
            f"Unrecognized mode={mode}, should be one of: "
            f"{', '.join(_MODE_OPTIONS)}"
        ) from exc

def stax(
    graph_module: GraphModule,
    example_inputs: list[Any],
    *,
    mode: str | None = None,
    options: dict[str, Any] | None = None,
    dynamic: bool | None = None,
    strict_native: bool = False,
    **kwargs: Any,
):
    """Compile one canonical graph and return an executable callable.

    ``example_inputs`` and backend options are part of the same contract as
    metadata in the frontend and uses the native graph when its lowering
    contract is satisfied.  ``strict_native`` makes a failed lowering a hard
    compiler error, so a benchmark can never report the Python GraphModule
    executor as compiled performance.
    """
    # Anything handed in that this entry does not name itself is a request
    # nothing would honour.
    check_backend_kwargs("stax", kwargs)
    if mode not in (None, *_MODE_OPTIONS):
        raise RuntimeError(f"unknown Stax optimization mode: {mode!r}")
    # A mode's option patch is applied first; explicit options overlay it
    # per key (a mode selects defaults, an explicit option wins).
    resolved = dict(_MODE_OPTIONS[mode or "default"])
    if options is not None:
        if not isinstance(options, dict):
            raise TypeError(f"options must be a dict, got {type(options)!r}")
        unknown = set(options).difference(_STAX_OPTIONS)
        if unknown:
            raise RuntimeError(
                f"Unexpected Stax optimization option(s): {sorted(unknown)!r}"
            )
        if any(not isinstance(value, bool) for value in options.values()):
            raise RuntimeError("Stax optimization options must be bool values")
        resolved.update(options)
    use_fusion = resolved.get("stax.fusion", True)
    use_cuda_codegen = resolved.get("stax.cuda_codegen", False)
    use_triton = resolved.get("stax.triton", True)
    max_autotune = resolved.get("stax.max_autotune", False)
    coordinate_descent_tuning = resolved.get(
        "stax.coordinate_descent_tuning", False
    )
    freezing = resolved.get("stax.freezing", False)
    cudagraphs_requested = resolved.get("stax.cudagraphs", False)
    use_megakernel = resolved.get("stax.megakernel", False)
    if use_megakernel:
        from .checkpoint import CheckpointSession, snapshot_graph_module_nodes
        from .programs.pattern_elevation import try_elevate_megakernel

        ckpt_pre = CheckpointSession.current()
        if ckpt_pre is not None and not ckpt_pre.stage_already_completed("captured"):
            ckpt_pre.record(
                "captured",
                nodes=snapshot_graph_module_nodes(graph_module),
            )
        training = any(
            isinstance(x, tp.Tensor) and x.requires_grad and not tp.is_inference_mode_enabled()
            for x in example_inputs
        )
        elevated = try_elevate_megakernel(
            graph_module, example_inputs, training=training
        )
        if elevated is not None:
            _publish_codegen(elevated, "stax-megakernel", backward=False)
            if not cudagraphs_requested:
                return elevated
            from ..cudagraphs import cudagraph_wrap

            wrapped, reason = cudagraph_wrap(
                elevated,
                graph_module,
                example_inputs,
                dynamic=dynamic,
                allow_input_mutations=True,
            )
            if reason is not None:
                graph_module._stax_cudagraph_skip_reason = reason
                return elevated
            _publish_codegen(wrapped, "stax-megakernel+cudagraph", backward=False)
            return wrapped
    # ``use_fusion``, ``max_autotune`` and ``coordinate_descent_tuning`` act by
    # the settings patched below: the rewrites and search tiers read those
    # while the region is lowered.  Passing them on as arguments as well would
    # be a second path nothing reads.
    if not use_triton:
        # Every kernel this backend writes for a device that carries Triton is
        # a Triton program; there is no second form to fall back on, so the
        # request cannot be honoured and is refused rather than accepted.
        raise RuntimeError(
            "stax.triton=False is not supported: this backend writes kernels "
            "for this device as Triton programs and has no other form for them"
        )
    # A setting the caller asked for is a setting something reads: the search
    # tiers and the graph rewrites read these while the region is lowered, so
    # they are set for exactly that long and the rest of the run keeps what it
    # had.  Leaving them unset here would accept the option and ignore it.
    settings: dict[str, Any] = {}
    if freezing:
        settings["freezing"] = True
    if max_autotune:
        settings["max_autotune"] = True
    if coordinate_descent_tuning:
        settings["coordinate_descent_tuning"] = True
    if not use_fusion:
        # Rewrites that fuse a sequence of operations, and the grouping of two
        # bodies into one kernel, are both off when fusion is not wanted.
        settings["pattern_matcher"] = False
        settings["max_fusion_size"] = 1
    with config.patch(settings):
        compiled = _lower_stax_region(
            graph_module,
            example_inputs,
            use_cuda_codegen=use_cuda_codegen,
            dynamic=dynamic,
            strict_native=strict_native,
            bind_static_call=not resolved,
        )
    if not cudagraphs_requested or isinstance(compiled, GraphModule):
        return compiled
    from ..cudagraphs import cudagraph_wrap

    wrapped, reason = cudagraph_wrap(
        compiled,
        graph_module,
        example_inputs,
        dynamic=dynamic,
        allow_input_mutations=True,
    )
    if reason is not None:
        graph_module._stax_cudagraph_skip_reason = reason
        return compiled
    return wrapped


# Operator tracing resolves composites and overloads before lowering. Symbolic
# inference also accepts canonical calls so size expressions remain graph values.
stax.lowers_operator_graphs = True
stax.supports_symbolic_shapes = True


def _trace_decompositions():
    from .op_lowerings import trace_decompositions

    return trace_decompositions()


# An operation with no lowering, template or library call of its own is traced
# as the parts it decomposes into, which are lowered, instead of reaching the
# region as a call the framework makes.
stax.trace_decompositions = _trace_decompositions


def _partition_with_joint_passes(
    joint_module, joint_inputs, *, num_fwd_outputs, memory_budget=None
):
    """Cut the joint graph after the rewrites that need both directions.

    A rewrite that reads the forward and the backward together -- gathering the
    producers of one kind, writing a random draw once -- can only run while
    both are still the same graph, so it runs here, just before the cut that
    decides which forward values the backward is handed.
    """
    from ..._core.aot_autograd import min_cut_rematerialization_partition
    from .graph_passes.joint_graph import joint_graph_passes

    input_device = None
    for value in joint_inputs:
        device = getattr(value, "device", None)
        if device is not None:
            input_device = device
            break
    joint_module = joint_graph_passes(joint_module, input_device)
    return min_cut_rematerialization_partition(
        joint_module,
        joint_inputs,
        num_fwd_outputs=num_fwd_outputs,
        memory_budget=memory_budget,
    )


stax.partition_fn = _partition_with_joint_passes


def _pre_grad_passes(graph_module):
    from .graph_passes.pre_grad import pre_grad_passes

    return pre_grad_passes(graph_module)


stax.pre_grad_fn = _pre_grad_passes


def _extract_fw_sym_summary(graph) -> dict[str, Any] | None:
    """Capture symbolic input/output specs of a dynamic forward graph.

    Allows the paired backward lowering to reuse the forward's exact symbol
    structure (keeping static hidden dimensions constant and sharing batch/seq
    symbols across saved activations instead of allocating fresh per-tensor
    symbols).
    """
    if graph is None or getattr(graph, "shape_env", None) is None:
        return None
    import sympy

    hints: dict[str, int] = {}
    for sym, val in getattr(graph.shape_env, "var_to_val", {}).items():
        try:
            hints[str(sym)] = int(val)
        except Exception:
            continue

    def _encode_expr(expr):
        e = sympy.sympify(expr)
        if e.is_Integer:
            return int(e)
        return str(sympy.expand(e))

    def _encode_node(val):
        if isinstance(val, (int, sympy.Expr)):
            return ("scalar", _encode_expr(val))
        if type(val).__name__ == "ShapeAsConstantBuffer":
            return ("scalar", _encode_expr(val.expr))
        if hasattr(val, "get_size"):
            try:
                return ("tensor", tuple(_encode_expr(s) for s in val.get_size()))
            except Exception:
                return None
        return None

    out_specs = [_encode_node(o) for o in getattr(graph, "graph_outputs", ())]
    in_specs = [
        _encode_node(graph.graph_inputs.get(name))
        for name in getattr(graph, "graph_input_names", ())
    ]
    return {"hints": hints, "outputs": out_specs, "inputs": in_specs}


def _publish_codegen(compiled, tag: str, *, backward: bool) -> None:
    """Report on the artifact itself which route produced it.

    One place, so every route's answer is visible the same way, and a caller
    can tell a compiled region from an interpreted one without knowing which
    route claimed it.
    """

    try:
        compiled._tensorplay_codegen = tag  # type: ignore[attr-defined]
        compiled._tensorplay_backward_codegen = tag if backward else None  # type: ignore[attr-defined]
    except AttributeError:  # noqa: BLE001 - an artifact that cannot carry it
        pass


def _lower_stax_region(
    graph_module: GraphModule,
    example_inputs: list[Any],
    *,
    use_cuda_codegen: bool,
    dynamic: bool | None,
    strict_native: bool,
    bind_static_call: bool = False,
):
    """Lower one canonical graph and return an executable callable.

    ``example_inputs`` and backend options are part of the same contract as
    metadata in the frontend and uses the native graph when its lowering
    contract is satisfied.  ``strict_native`` makes a failed lowering a hard
    compiler error, so a benchmark can never report the Python GraphModule
    executor as compiled performance.
    """
    strict = bool(strict_native)
    dynamic_shapes = bool(dynamic is True)
    is_backward = bool(graph_module.meta.get("aot_backward", False))
    # A synthetic root that only carries the region's tensor constants says
    # nothing about the region: the training flag it reports is the base
    # module default, not the traced program's.  A region's mode is decided
    # by the backward marker and by the operands that require grad, which is
    # also where the parameters of a module region appear.
    from tensorplay.graph.experimental._dispatch_trace import _ConstantHolder

    root_training = getattr(graph_module.root, "training", False)
    if isinstance(graph_module.root, _ConstantHolder):
        root_training = False
    training = is_backward or root_training or any(
        getattr(value, "requires_grad", False) for value in example_inputs
    )
    try:
        on_triton_device = example_inputs[0].device.type != "cpu"
    except (AttributeError, IndexError):
        on_triton_device = False

    if strict and training and any(
        getattr(graph_module._get_attr(node.target), "requires_grad", False)
        for node in graph_module.graph.nodes
        if node.op == "get_attr"
    ):
        raise RuntimeError("AOT backward graph for the captured training region")
    # The region is lowered, scheduled and printed, and what that produces is
    # what the caller calls.  A region that cannot be lowered is a region the
    # framework runs itself, which is what falling back is for.
    from .graph_lowering import GraphLowering

    if any(
        getattr(node.target, "__name__", None) == "auto_functionalized"
        for node in graph_module.graph.nodes
        if node.op == "call_function"
    ):
        # A mutating operator with no functional form reaches this backend as
        # its functional stand-in; it is lowered as the copies and the
        # operator writing into them.
        from .graph_passes.post_grad import decompose_auto_functionalized

        decompose_auto_functionalized(graph_module.graph)
        graph_module.recompile()

    # An inference region reads its weights and never writes them.  Making
    # them constants here lets the rewrites below -- and the constant folding
    # before them -- work on values instead of on arguments.  Freezing is a
    # question about the region's use, not about the module's training flag:
    # weights of an evaluation module keep ``requires_grad`` set even though
    # nothing in this call will differentiate through them.
    if config.freezing and not is_backward and not tp.is_grad_enabled():
        from .freezing import freeze

        freeze(graph_module, example_inputs)

    input_device = None
    for value in example_inputs:
        device = getattr(value, "device", None)
        if device is not None:
            input_device = device
            break
    from .graph_passes.post_grad import post_grad_passes

    post_grad_passes(graph_module, not training, input_device, dynamic_shapes=dynamic_shapes)

    if (
        bind_static_call and not training and not dynamic_shapes
        and graph_module.meta.get("aot_inference_leaf")
        and not config.freezing and not config.max_autotune
    ):
        from .dispatch_call import bind_region

        bound = bind_region(graph_module, example_inputs)
        if bound is not None:
            _publish_codegen(bound, "stax-dispatch", backward=False)
            return bound

    from tensorplay.graph.experimental.symbolic_shapes import ShapeEnv

    # A region compiled before is recognised before it is lowered: its key
    # covers the program, the values it reads from its module, the example
    # inputs, the settings in force and the toolchain, which is everything the
    # artifact is decided by.  A symbolic region also stores the input guard
    # it was lowered under, so a loaded artifact enforces the same conditions
    # without lowering anything again.
    from .graph_artifact_cache import lookup as _lookup_artifact
    from .graph_artifact_cache import region_key as _artifact_region_key

    cache_key = _artifact_region_key(
        graph_module,
        example_inputs,
        is_inference=not training,
        is_backward=is_backward,
        aot_mode=training,
        use_cuda_codegen=use_cuda_codegen,
        dynamic=dynamic_shapes,
    )
    artifact = _lookup_artifact(cache_key)
    if dynamic_shapes and artifact is not None and artifact.guard_sources is None:
        artifact = None
    elif dynamic_shapes and artifact is not None:
        from .shape_guards import guard_from_payload

        try:
            cached_guard = guard_from_payload(artifact.guard_sources)
            if cached_guard is not None and not cached_guard(list(example_inputs)):
                artifact = None
        except Exception:
            artifact = None
    from .checkpoint import CheckpointSession as _CkptSess

    if _CkptSess.current() is not None:
        artifact = None

    # Everything from here on is being done about this region, and anything
    # asked along the way -- what a kernel reads, how big an extent is, what a
    # buffer is written into -- is answered by the region it belongs to.  So
    # the region is the one that is current for all of it.
    from .loops import set_graph
    from .loops import set_fake_mode
    from tensorplay._higher_order_ops._hop_base import FakeTensorMode

    from .loops import Debug
    from .virtualized import V as VirtualMachine
    from tensorplay._C import (
        _enter_lowered_graph_scope as _enter_lowered_graph_scope,
        _exit_lowered_graph_scope as _exit_lowered_graph_scope,
    )
    from .graph_lowering import realize_region

    compiled_module = None
    if artifact is not None:
        try:
            # A stored artifact is reached without lowering anything: its
            # wrapper is the printed program and its constants are the values
            # that program reads by name.
            compiled_module = realize_region(
                artifact.wrapper_code,
                artifact.constants,
                artifact.opaque_value_type_classes,
            )
        except Exception as exc:  # noqa: BLE001 - a stale entry is a miss
            # An entry that no longer realizes -- a runtime that changed under
            # it, a class that no longer imports -- is treated as absent: the
            # region is lowered again and the entry is replaced.
            if os.environ.get("TP_STAX_CACHE_DEBUG"):
                import traceback as _tb

                print(
                    f"[stax-cache] unreadable artifact: {type(exc).__name__}: {exc}",
                    file=sys.stderr,
                )
                _tb.print_exc(limit=20, file=sys.stderr)
            compiled_module = None

    graph = None
    lowered_fresh = False
    if compiled_module is None:
        lowered_fresh = True
        graph = GraphLowering(
            graph_module,
            example_inputs,
            shape_env=ShapeEnv(duck_shape=False) if dynamic_shapes else None,
            cpp_wrapper=use_cuda_codegen,
            aot_mode=training,
            extern_node_serializer=None,
            is_inference=not training,
            is_backward=is_backward,
        )
        graph.artifact_key = cache_key

    # Layouts and timings asked of operators while planning are asked under
    # the conditions the written-out code runs them in.
    input_guard = None
    if graph is not None:
        _enter_lowered_graph_scope()
    try:
        # A recorder of what was emitted is current for the whole of the
        # compilation, because both the schedule and the region's own picture
        # are asked of it by name while they are being decided, and neither can
        # say where to write unless something has already said that it wants to
        # be written at all.  The fake mode is entered as well as installed:
        # fallback operators dispatch through the Python layer only while a
        # mode sits on the dispatch stack, and a stack with no mode makes the
        # generated Python-dispatch kernel pop nothing on entry.
        fake_mode = FakeTensorMode(allow_non_fake_inputs=True)
        from .checkpoint import (
            CheckpointSession,
            CheckpointStopRequested,
            snapshot_graph_module_nodes,
        )

        ckpt_session = CheckpointSession.current()
        if graph is not None:
            if ckpt_session is not None and not ckpt_session.stage_already_completed("captured"):
                ckpt_session.record(
                    "captured",
                    nodes=snapshot_graph_module_nodes(graph_module),
                    metadata={"dynamic": bool(dynamic_shapes), "training": bool(training)},
                )
            with (
                set_fake_mode(fake_mode),
                VirtualMachine.set_fake_mode(fake_mode),
                FakeTensorMode(allow_non_fake_inputs=True),
                set_graph(graph),
                VirtualMachine.set_debug_handler(Debug()),
            ):
                graph.run(*example_inputs)
                if ckpt_session is not None:
                    buf_nodes = [
                        {
                            "name": str(getattr(b, "get_name", lambda: f"buf_{i}")()),
                            "op": type(getattr(b, "data", b)).__name__,
                        }
                        for i, b in enumerate(getattr(graph, "buffers", ()))
                    ]
                    ckpt_session.record(
                        "scheduled",
                        nodes=buf_nodes,
                        metadata={"buffer_count": len(buf_nodes)},
                    )
                if dynamic_shapes:
                    from .shape_guards import build_input_guard, guard_payload

                    input_guard = build_input_guard(graph)
                    graph.artifact_guard_sources = guard_payload(input_guard)
                    if not is_backward:
                        graph.artifact_fw_sym_summary = _extract_fw_sym_summary(graph)
                compiled_module = graph.compile_to_module()
                if ckpt_session is not None:
                    src_text = None
                    mod_file = getattr(compiled_module, "__file__", None)
                    if mod_file and os.path.isfile(mod_file):
                        try:
                            with open(mod_file, "r", encoding="utf-8") as _fp:
                                src_text = _fp.read()
                        except OSError:
                            src_text = None
                    ckpt_session.record(
                        "codegen",
                        nodes=[{"name": str(getattr(compiled_module, "__name__", "wrapper")), "op": "module"}],
                        generated_source=src_text,
                    )
    except CheckpointStopRequested:
        raise
    except NotImplementedError as exc:
        if use_cuda_codegen:
            warnings.warn(
                "Stax C++ wrapper lowering failed; falling back to Python wrapper: "
                f"{type(exc).__name__}: {exc}",
                stacklevel=3,
            )
            # Retry with the Python Triton wrapper before giving up on Stax
            # lowering altogether when a graph uses an op the C++ wrapper does
            # not yet emit (e.g. CuTeDSL, TileLang, or HOP subgraphs).
            if graph is not None:
                _exit_lowered_graph_scope()
                graph = None
            try:
                py_graph = GraphLowering(
                    graph_module,
                    example_inputs,
                    shape_env=ShapeEnv(duck_shape=False) if dynamic_shapes else None,
                    cpp_wrapper=False,
                    aot_mode=training,
                    extern_node_serializer=None,
                    is_inference=not training,
                    is_backward=is_backward,
                )
                py_graph.artifact_key = _artifact_region_key(
                    graph_module,
                    example_inputs,
                    is_inference=not training,
                    is_backward=is_backward,
                    aot_mode=training,
                    use_cuda_codegen=False,
                    dynamic=dynamic_shapes,
                )
                _enter_lowered_graph_scope()
                graph = py_graph
                with (
                    set_fake_mode(fake_mode),
                    VirtualMachine.set_fake_mode(fake_mode),
                    FakeTensorMode(allow_non_fake_inputs=True),
                    set_graph(py_graph),
                    VirtualMachine.set_debug_handler(Debug()),
                ):
                    py_graph.run(*example_inputs)
                    if dynamic_shapes:
                        from .shape_guards import build_input_guard, guard_payload

                        input_guard = build_input_guard(py_graph)
                        py_graph.artifact_guard_sources = guard_payload(input_guard)
                        if not is_backward:
                            py_graph.artifact_fw_sym_summary = _extract_fw_sym_summary(py_graph)
                    compiled_module = py_graph.compile_to_module()
            except Exception:
                compiled_module = None
            if compiled_module is None:
                if strict:
                    raise RuntimeError(
                        "strict_native Stax lowering failed: captured graph has no built "
                        f"form ({exc})"
                    ) from exc
                warnings.warn(
                    "Stax lowering failed; falling back to the graph executor: "
                    f"{type(exc).__name__}: {exc}",
                    stacklevel=3,
                )
                return graph_module.recompile()
        else:
            if os.environ.get("TP_STAX_LOWER_DEBUG"):
                import traceback as _tb

                print(
                    f"[stax-lower] uncovered: {type(exc).__name__}: {exc}",
                    file=sys.stderr,
                )
                _tb.print_exc(limit=30, file=sys.stderr)
            if strict:
                raise RuntimeError(
                    "strict_native Stax lowering failed: captured graph has no built "
                    f"form ({exc})"
                ) from exc
            warnings.warn(
                "Stax lowering failed; falling back to the graph executor: "
                f"{type(exc).__name__}: {exc}",
                stacklevel=3,
            )
            return graph_module.recompile()
    except Exception as exc:
        if os.environ.get("TP_STAX_LOWER_DEBUG"):
            import traceback as _tb

            print(
                f"[stax-lower] unbuilt: {type(exc).__name__}: {exc}",
                file=sys.stderr,
            )
            _tb.print_exc(limit=30, file=sys.stderr)
        if strict:
            raise RuntimeError(
                "strict_native Stax lowering failed: captured graph has no built "
                f"form ({exc})"
            ) from exc
        warnings.warn(
            "Stax lowering failed; falling back to the graph executor: "
            f"{type(exc).__name__}: {exc}",
            stacklevel=3,
        )
        return graph_module.recompile()
    finally:
        single_output_from_graph = (
            bool(getattr(graph, "single_output", False))
            if graph is not None
            else None
        )
        fw_sym_summary_from_graph = (
            getattr(graph, "artifact_fw_sym_summary", None)
            if graph is not None
            else None
        )
        if graph is not None:
            _exit_lowered_graph_scope()
            # Release lowering-time references to live example inputs and IR
            # containers immediately so closures on GraphLowering cannot retain
            # Step-0 activations until a cyclic GC pass runs.
            graph.example_inputs = ()
            graph.env = {}
            graph.args_iter = iter(())
            graph._keyword_args = {}
            graph.user_to_last_uses = {}
            graph.submodules = {}
            graph.last_node = None
            if hasattr(graph, "constants"):
                graph.constants = {}
            if hasattr(graph, "graph_inputs"):
                graph.graph_inputs = {}
            if hasattr(graph, "buffers"):
                graph.buffers = []
            graph.scheduler = None
            graph = None
    # The generated entry point takes the region's arguments as one sequence,
    # because that is how the written-out code receives them, and it hands back
    # a sequence of results for the same reason.  Everything that calls a
    # compiled region passes ordinary arguments and expects an ordinary result,
    # so the two conventions are met here rather than making every caller know
    # which one this one happens to use -- and a region that produced one result
    # produces that result, rather than a sequence holding it.
    module_call = compiled_module.call
    if dynamic_shapes and input_guard is None and artifact is not None:
        from .shape_guards import guard_from_payload

        input_guard = guard_from_payload(artifact.guard_sources)
    single_output = (
        single_output_from_graph
        if single_output_from_graph is not None
        else artifact.single_output
    )
    # The generated entry point takes the region's arguments as one sequence,
    # in the order the region's placeholders stand.  The artifact is reached
    # through the same signature the region was captured under, so keyword
    # and default arguments are bound back to their parameter names and
    # re-ordered into that sequence using the captured signature.
    signature = graph_module.signature

    # A call that hands every captured argument by position, in the order
    # the placeholders stand, needs no binding: that is how the autograd
    # wrapper and every compiled caller call a region.
    placeholder_specs = tuple(
        (node.target if isinstance(node.target, str) else node.name, node.name)
        for node in graph_module.graph.placeholders
    )
    placeholder_names = [param_name for param_name, _ in placeholder_specs]
    positional = signature is not None and [
        name for name, parameter in signature.parameters.items()
        if parameter.kind in (
            inspect.Parameter.POSITIONAL_ONLY, inspect.Parameter.POSITIONAL_OR_KEYWORD
        )
    ] == placeholder_names and len(signature.parameters) == len(placeholder_names)
    num_placeholders = len(placeholder_specs)

    def ordered_inputs(args, kwargs):
        if signature is None or (
            positional and not kwargs and len(args) == num_placeholders
        ):
            ordered = list(args)
        else:
            bound = signature.bind_partial(*args, **kwargs)
            bound.apply_defaults()
            ordered = []
            for parameter_name, node_name in placeholder_specs:
                if parameter_name in bound.arguments:
                    ordered.append(bound.arguments[parameter_name])
                elif node_name in bound.arguments:
                    ordered.append(bound.arguments[node_name])
                else:
                    raise TypeError(
                        f"compiled region is missing a value for "
                        f"captured argument {parameter_name!r}"
                    )
        return ordered

    def compiled(*args, **kwargs):
        ordered = ordered_inputs(args, kwargs)
        if input_guard is not None and not input_guard(ordered):
            raise RuntimeError("compiled shape constraints do not hold for these inputs")
        # A list rather than a tuple, because the written-out code empties what
        # it is given once it has taken it -- which is how a caller that holds
        # the same values does not keep them alive for the call.
        #
        # The call runs inside a lowered-graph scope: the written-out code
        # reads every result with the strides recorded when it was planned,
        # so the operators it hands work to take their operands as they lie
        # instead of repacking them into an order of their own choosing.
        _enter_lowered_graph_scope()
        try:
            result = module_call(ordered)
        finally:
            _exit_lowered_graph_scope()
        if single_output and isinstance(result, tuple) and len(result) == 1:
            return result[0]
        return result

    def unchecked_boxed_call(args):
        _enter_lowered_graph_scope()
        try:
            result = module_call(args)
        finally:
            _exit_lowered_graph_scope()
        if single_output and isinstance(result, tuple) and len(result) == 1:
            return result[0]
        return result

    def boxed_call(args):
        if input_guard is not None and not input_guard(args):
            raise RuntimeError("compiled shape constraints do not hold for these inputs")
        return unchecked_boxed_call(args)

    compiled._tensorplay_boxed_call = boxed_call  # type: ignore[attr-defined]
    compiled._tensorplay_unchecked_boxed_call = unchecked_boxed_call  # type: ignore[attr-defined]
    compiled._tensorplay_module_call = module_call  # type: ignore[attr-defined]
    fw_sym_summary = (
        fw_sym_summary_from_graph
        if fw_sym_summary_from_graph is not None
        else getattr(artifact, "fw_sym_summary", None)
    )
    if fw_sym_summary is not None:
        compiled._tensorplay_fw_sym_summary = fw_sym_summary  # type: ignore[attr-defined]
    if input_guard is not None:
        compiled._tensorplay_input_guard = input_guard
        compiled._tensorplay_guard = lambda *args, **kwargs: input_guard(ordered_inputs(args, kwargs))
    # The report is on what the caller actually receives, which is this and not
    # the module behind it -- a caller asking which route produced its callable
    # would otherwise be told nothing, since the module is not what it holds.
    _publish_codegen(compiled, _codegen_tag(on_triton_device), backward=training)
    if lowered_fresh and on_triton_device:
        # Break cyclic Node/IR references created during lowering immediately so
        # example weights and probe activations do not linger in device memory.
        gc.collect()
    return compiled


def _codegen_tag(on_device: bool) -> str:
    """Which writer's kernels a device region was built from.

    The writer is a setting rather than a property of the region, so the answer
    is read from that setting; a region that never reached a device is reported
    as what it is, the processor's own writer.
    """

    if not on_device:
        return "stax-cpu"
    return getattr(config, "cuda_backend", None) or "triton"


#: Everything the layers own, re-exported under one name so the
#: code generators, the lazy ``_stax`` proxy, and the tests keep
#: importing from ``backend``.
__all__ = [
    "list_mode_options",
    "stax",
]
