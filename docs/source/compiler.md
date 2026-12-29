# tensorplay.compiler

`tensorplay.compiler` is TensorPlay's next-generation compilation frontend,
combining a native C++20 PEP 523 frame evaluation engine
(`tensorplay._C._frame_eval`), `PyDict_Watch` sub-microsecond guards
(`GuardEvaluator` v2), zero-Python-frame `tp_vectorcall` dispatch
(`CompiledFrameDispatcher`), and multi-subgraph `Graph Break` partitioning
(`tensorplay.graph.region_splitter`) on top of the **Stax** compiler.

## Native PEP 523 Frame Evaluation (`eval_frame`)

`tensorplay.compiler.eval_frame` installs a CPython PEP 523 native C++ frame
evaluation hook (`_PyInterpreterState_SetEvalFrameFunc`) with per-code-object
`co_extra` O(1) caching:

* **Decorator mode** returns the **original unwrapped Python function object**
  — steady-state calls check `GuardEvaluator` directly against
  `frame->localsplus`, cleanly pop the CPython frame in C++, and jump straight
  to the compiled artifact via `PyObject_Vectorcall` (**68.8 ns** pure dispatch,
  zero Python wrapper frames, zero reference leaks):

  ```python
  import tensorplay as tp

  @tp.compiler.eval_frame(backend="stax")
  def fused_step(x):
      return (x * 2.0 + 1.0).relu()
  ```

* **Context-manager mode** automatically intercepts nested user tensor
  functions called inside the block while skipping pure non-tensor Python
  helpers:

  ```python
  with tp.compiler.eval_frame(backend="stax"):
      out = helper_b(helper_a(x))
  ```

* **Sourceless `exec()` support & recursive `PyDict_Watch` guards**:
  Dynamically generated functions (`exec(...)`) are intercepted and compiled
  without source files.  Global dictionaries, `nn.Module` state dictionaries
  (`__dict__`, `_modules`, `_parameters`, `_buffers`), nested plain dicts,
  closure cells, `module.training`, and scalar arguments are guarded in C++
  via CPython 3.12+ `PyDict_Watch` (1-ns atomic version checks); unwatchable
  mutable containers (`list`, `set`, `dict` subclasses, slotted mutable
  objects) fall back cleanly to Python state snapshots so in-place mutations
  never reuse stale compiled artifacts.
* `tensorplay.compiler.reset()` clears both wrapper caches and all PEP 523 code
  entries in $O(1)$ via an atomic reset epoch.

## Multi-Subgraph Graph Breaks (`graph_break`)

When `fullgraph=False` (the default), TensorPlay partitions graphs across
explicit `tensorplay.compiler.graph_break()` calls, opaque Python/NumPy calls,
and domain-leaving tensor methods (`.numpy()`, `.tolist()`) into independent
pure tensor subgraphs (`tensorplay.graph.region_splitter`):

```python
import tensorplay as tp

@tp.compile(backend="stax")
def train_with_break(x, w1, w2):
    h = (x @ w1).relu()
    tp.compiler.graph_break("midpoint")
    return (h @ w2).sin().sum()
```

* Every pure segment before and after a break is lowered independently by the
  selected backend (full Stax Triton / CuTeDSL fusion, CUDA Graphs, and
  AOTAutograd forward + backward — gradients propagate seamlessly across
  breaks on both CPU and CUDA).
* Python side effects (`list.append`, attribute/item mutations, `print`) are
  replayed at their **exact original chronological position** relative to
  breaks and subgraphs.
* Setting `fullgraph=True` strictly rejects any `graph_break()`, opaque call,
  or domain-leaving break with `GraphCaptureError`.

## Shape policy

A compile call chooses how tensor extents are treated:

* With no shape argument, capture fixes the example sizes.  If a later call
  misses only because a size changed (and nothing else in the guard set did),
  the frontend clears the concrete specialization and captures the region
  again with every extent that is not 0 or 1 symbolic, so one artifact then
  serves the sizes already seen and the ones that follow.  This upgrade needs
  a backend that declares `supports_symbolic_shapes` and is controlled by
  `tensorplay.compiler.config.automatic_dynamic_shapes`.
* `dynamic=True` captures extents symbolically from the first call.  It keeps
  the rank in the specialization key and lets the backend accept the shape
  range.
* `dynamic_shapes` names the axes that may vary, per argument:

  ```python
  tensorplay.compile(
      fn,
      dynamic_shapes={"x": {0: tensorplay.export.Dim("batch")}},
  )
  ```

  Unnamed axes keep the example size and are checked before a cached region
  runs, so changing one creates a new specialization instead of silently
  reusing a region sized for the example.  A dimension may carry `min`/`max`
  bounds; an example outside them is rejected before capture.  The
  specification needs a backend that declares `supports_symbolic_shapes`.

`tensorplay.compiler.mark_static(tensor, dim=None)` pins a tensor's extents (or
one axis) to the example sizes.  Called before `compile`, it removes those axes
from the shape policy; called inside the captured function, it makes reads of
that extent answer with the example size and keeps a condition on it, so a
changed size recompiles rather than reusing a region that assumed the old one.

`tensorplay.compiler.mark_dynamic(tensor, index, *, min=None, max=None)`
marks one or more dimensions of `tensor` as explicitly symbolic ahead of
capture, with optional lower/upper range bounds (`min`/`max`).  Nested tensor
containers (lists, tuples, dicts) preserve per-tensor dynamic annotations when
passed into `compile`.

`tensorplay.compiler.cudagraph_mark_step_begin()` marks the start of a new
training or inference step when using CUDA Graph Trees (`mode="reduce-overhead"`),
allowing the tree manager to reclaim output buffers from the previous step
safely before the next replay.

## AOT `.play` packaging

`tensorplay.compiler.compile_play`, `load_play`, and `inspect_play` (together
with `build_aot_package` and `load_aot_package`) compile a model ahead of time
into TensorPlay's zero-pickle, page-aligned `.play` v2 executable archive for
standalone Python or zero-Python C11 execution (see {doc}`export`).

`tensorplay.compiler.disallow_in_graph(fn)` declares that a callable must not
be absorbed into a captured region.  Unlike `tensorplay.compiler.graph_break()`
(which splits a region into independently compiled subgraphs under
`fullgraph=False`), reaching a disallowed callable always raises
`GraphCaptureError` so forbidden effects cannot silently enter a compiled
region.

## Autograd support

Regions compiled with STAX or an AOT autograd backend support reverse-mode
first-order gradients and compiled second-order gradients (`create_graph=True`
/ double backward) across supported operators — including graphs with mixed
non-grad/unused/used inputs and mixed differentiable/non-differentiable
multi-outputs, with guard validation against in-place tensor metadata
mutations.  For higher-order derivatives beyond second order or operators
without double-backward lowering, run the function eagerly without compilation.

## Classes

```{eval-rst}
.. autosummary::
    :toctree: generated
    :nosignatures:

    tensorplay.compiler.GraphCaptureError
    tensorplay.compiler.InvalidBackend
    tensorplay.compiler.NestedCompileRegionOptions
```

## Functions

```{eval-rst}
.. autosummary::
    :toctree: generated
    :nosignatures:

    tensorplay.compiler.allow_in_graph
    tensorplay.compiler.assume_constant_result
    tensorplay.compiler.build_aot_package
    tensorplay.compiler.compile
    tensorplay.compiler.compile_play
    tensorplay.compiler.cudagraph_mark_step_begin
    tensorplay.compiler.disallow_in_graph
    tensorplay.compiler.disable
    tensorplay.compiler.disable_capture
    tensorplay.compiler.eval_frame
    tensorplay.compiler.export
    tensorplay.compiler.get_backend_capabilities
    tensorplay.compiler.get_default_backend
    tensorplay.compiler.graph_break
    tensorplay.compiler.inspect_play
    tensorplay.compiler.is_compiling
    tensorplay.compiler.is_exporting
    tensorplay.compiler.list_backends
    tensorplay.compiler.list_mode_options
    tensorplay.compiler.load_aot_package
    tensorplay.compiler.load_play
    tensorplay.compiler.lookup_backend
    tensorplay.compiler.mark_dynamic
    tensorplay.compiler.mark_static
    tensorplay.compiler.nested_compile_region
    tensorplay.compiler.nonstrict_trace
    tensorplay.compiler.overload_method
    tensorplay.compiler.register_backend
    tensorplay.compiler.register_debug_backend
    tensorplay.compiler.register_experimental_backend
    tensorplay.compiler.reset
    tensorplay.compiler.set_default_backend
    tensorplay.compiler.substitute_in_graph
    tensorplay.compiler.unregister_backend
    tensorplay.compiler.unused
```

## See Also

- {doc}`stax` — Stax Gen-3 multi-DSL lowering, persistent cooperative megakernels, and `dynamic=True` benchmarks
- {doc}`graph` — native C++20 `GraphCore` IR, `GuardEvaluator`, and `region_splitter` multi-subgraph partitioning
- {doc}`export` — standalone `ExportedProgram` capture and `.play v2` C11 AOT archives
- {doc}`serve` — in-process compiled `GraphRuntime` for stateless/spatial serving
- {doc}`_stax` — private backend registration table and third-party compiler entry points

