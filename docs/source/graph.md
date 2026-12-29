# tensorplay.graph

`tensorplay.graph` is TensorPlay's program capture, graph IR, transformation,
pattern-rewriting, and multi-subgraph partitioning stack. Its core data
structures, traversals, execution engine, pattern matcher, and guard evaluators
are implemented natively in C++20 (`tensorplay._C._graph`), providing
zero-`__dict__` intrusive graph storage and sub-microsecond runtime dispatch
while preserving an idiomatic Python API.

## IR Mental Model: Nodes, Ops & Mutation Lifecycle

A {class}`~tensorplay.graph.Graph` is a topologically ordered sequence of
{class}`~tensorplay.graph.Node`s owned by a
{class}`~tensorplay.graph.GraphModule` (an `nn.Module` subclass whose
`forward()` is generated from the graph). Every `Node` has one of six `op`
kinds:

| `node.op` | `node.target` | Meaning |
| --- | --- | --- |
| `"placeholder"` | Parameter name (`str`) | Function input argument. |
| `"get_attr"` | Qualified attribute path (`str`) | Reads a parameter, buffer, or tensor attribute from the owning module. |
| `"call_function"` | Python callable | Invokes a free function or operator (`tp.relu`, `operator.add`, ...). |
| `"call_method"` | Method name (`str`) | Invokes a method on `args[0]` (`"view"`, `"reshape"`, `"sum"`, ...). |
| `"call_module"` | Qualified submodule path (`str`) | Invokes a child `nn.Module` registered on the owning `GraphModule`. |
| `"output"` | `"output"` | Returns the graph's output value (or nested container of nodes). |

Every graph transformation follows the same safe lifecycle:

1. **Capture** a `GraphModule` with {func}`~tensorplay.graph.symbolic_trace`
   (or a custom {class}`~tensorplay.graph.Tracer` / `NodePathTracer`).
2. **Inspect or mutate** using `graph.inserting_before(node)` /
   `graph.inserting_after(node)`, `node.replace_all_uses_with(new_node)`, and
   `graph.erase_node(old_node)`.
3. **Clean & verify** with `gm.graph.eliminate_dead_code()` and
   `gm.graph.lint()` (checks topological ordering and valid input links).
4. **Regenerate Python code** by calling `gm.recompile()` — mutations to
   `gm.graph` do not take effect in `gm.forward` until `recompile()` runs.

## Native C++20 `GraphCore` IR

* **Intrusive $O(1)$ `Node` and `Graph` storage** (`_CNodeBase`, `_CNodeList`,
  `_CFindNodesLookupTable`): Every `Node` lives in a native CPython GC-tracked
  intrusive doubly-linked list with an incrementally maintained `(op, target)`
  lookup table. `prev`/`next`, `append`, `inserting_after`/`inserting_before`,
  `move_before`/`move_after`, `erase_node`, `find_nodes(op=..., target=...)`,
  and safe iteration-during-erase are all $O(1)$, eliminating Python
  list-rescanning overhead.
* **$O(1)$ C++ `Namespace` and use-def primitives**: Identifier sanitization,
  unique name allocation (`create_name`), name release (`release_name`),
  `update_args_kwargs`, `map_arg`, `iter_nodes`, `replace_input_with`,
  topological `lint`, zero-hashmap epoch-marked `eliminate_dead_code`, and
  `compute_last_uses` all execute natively in C++20.
* **Compiled C++ `Interpreter` executor (`run_graph`)**:
  {class}`~tensorplay.graph.Interpreter` compiles a flat integer-slot execution
  plan cached per graph version and dispatches ops via `PyObject_Vectorcall` /
  `PyObject_VectorcallMethod`, releasing dead intermediates immediately upon
  last use when `garbage_collect_values=True` (the default). Use
  `Interpreter.boxed_run(args_list)` for flat-list invocation and subclass
  {class}`~tensorplay.graph.Transformer` to build graph-to-graph rewrites via
  `transform()`.
* **C++ trail-undo `SubgraphMatcher` and batch `replace_pattern`**:
  {func}`~tensorplay.graph.replace_pattern` (and `replace_pattern_with_filters`
  for predicate-gated rewrites) anchors candidate subgraphs via the
  `(op, target)` table and backtracks with zero-copy trail undo, paired with
  single-pass batch DCE in `subgraph_rewriter`.
* **Sub-microsecond `GuardEvaluator` v2 and `CompiledFrameDispatcher`**:
  {class}`~tensorplay.graph.GuardEvaluator` directly inspects `TensorImpl`
  metadata (rank, shape, strides, dtype, device, `requires_grad`, dynamic
  bounds & dim equalities), `GradMode`, CPython 3.12+ `PyDict_Watch` 1-ns
  global/module dictionary version counters, scalar args, closure cells, and
  object attributes (`module.training`). `CompiledFrameDispatcher` uses
  `tp_vectorcall` to check guards and invoke compiled artifacts with zero
  Python wrapper frames (**34 ns** tensor + global dict guard check,
  **55.6 ns** pure dispatch).

## Multi-Subgraph Partitioning (`region_splitter`)

When a captured graph contains explicit graph breaks
({func}`tensorplay.compiler.graph_break`), opaque Python/NumPy calls, or
domain-leaving tensor methods (`.numpy()`, `.tolist()`),
`tensorplay.graph.region_splitter` (`has_graph_breaks`, `graph_break_reasons`,
`compile_segmented_graph`, `SegmentedGraphRunner`) partitions the graph using
backward liveness analysis into an ordered execution plan:

1. **Pure tensor subgraphs** — each materialized as a standalone `GraphModule`
   and compiled independently by the active backend (Stax Triton/CuTeDSL
   fusion, CUDA Graphs, and AOTAutograd forward + backward so gradients flow
   transparently across breaks).
2. **Break steps** — opaque Python/NumPy calls or explicit break boundaries
   executed directly on live values.
3. **Chronological side-effect steps** — Python mutations (`list.append`,
   attribute/item writes, `print`) replayed at their exact original position
   relative to breaks and subgraphs, with immediate slot release for dead
   intermediates.

## Examples

### Tracing, inspection, DCE, and native guard evaluation

```python
import tensorplay as tp
import tensorplay.graph as tpg

class MLP(tp.nn.Module):
    def __init__(self):
        super().__init__()
        self.fc1 = tp.nn.Linear(64, 64)
        self.fc2 = tp.nn.Linear(64, 64)

    def forward(self, x):
        return self.fc2(tp.relu(self.fc1(x)))

gm = tpg.symbolic_trace(MLP())
gm.graph.eliminate_dead_code()
gm.graph.lint()
gm.recompile()

# Export DOT representation or inspect tabular IR
dot_src = gm.graph.to_dot(show_shapes=True)

# Sub-microsecond native C++ guard evaluation
x = tp.randn(4, 64)
guard = tpg.GuardEvaluator(1, 1)
guard.add_tensor_guard(0, x, dynamic=False, check_strides=True)
assert guard.check(x)
```

### Pattern rewriting & intermediate feature extraction

```python
import tensorplay as tp
import tensorplay.graph as tpg

class Net(tp.nn.Module):
    def __init__(self):
        super().__init__()
        self.fc1 = tp.nn.Linear(16, 16)
        self.fc2 = tp.nn.Linear(16, 8)

    def forward(self, x):
        h = tp.relu(self.fc1(x))
        return self.fc2(h)

net = Net()
train_nodes, eval_nodes = tpg.get_graph_node_names(net)
# Returns a single tensor for 1 return node, or a tuple in return_nodes order for >1
extractor = tpg.create_feature_extractor(net, return_nodes={"fc1": "hidden", "fc2": "logits"})
hidden, logits = extractor(tp.randn(2, 16))
assert hidden.shape == (2, 16) and logits.shape == (2, 8)
```

## Trade-offs, Caveats & Failure Modes

- **Data-dependent control flow under `symbolic_trace`**: Symbolic tracing
  passes {class}`~tensorplay.graph.Proxy` objects instead of real tensors, so
  `if x.sum() > 0:` cannot resolve to a Python `bool` and raises a tracing
  error (`GraphCaptureError` / `TraceError`). Wrap opaque Python helpers with
  {func}`~tensorplay.graph.wrap` (or `script_if_tracing`), express structured
  loops with `tensorplay.graph.while_loop`, or compile with
  `tp.compile(..., fullgraph=False)` ({doc}`compiler`) to split on breaks.
- **Forgetting `gm.recompile()`**: After modifying `gm.graph` (adding,
  rewiring, or erasing nodes), you must call `gm.recompile()` so `gm.code` and
  `gm.forward` reflect the updated graph.
- **Impure and random operations during DCE**: `eliminate_dead_code()`
  preserves nodes whose `node.is_impure()` is `True` (in-place mutations,
  registered effectful ops via `has_side_effect`, and random generators by
  default). Pass a custom `is_impure_node` predicate when you need stricter or
  looser elimination.
- **Train vs eval graph divergence in `create_feature_extractor`**:
  `get_graph_node_names(model)` traces both `train()` and `eval()` modes and
  warns if node sets differ; pass mode-specific `return_nodes` when models
  branch on `self.training`.

## Classes

```{eval-rst}
.. autosummary::
    :toctree: generated
    :nosignatures:

    tensorplay.graph.Graph
    tensorplay.graph.GraphModule
    tensorplay.graph.GuardEvaluator
    tensorplay.graph.Interpreter
    tensorplay.graph.Node
    tensorplay.graph.Proxy
    tensorplay.graph.Tracer
    tensorplay.graph.Transformer
```

## Functions

```{eval-rst}
.. autosummary::
    :toctree: generated
    :nosignatures:

    tensorplay.graph.symbolic_trace
    tensorplay.graph.replace_pattern
    tensorplay.graph.create_feature_extractor
    tensorplay.graph.wrap
```

## See Also

- {doc}`compiler` — PEP 523 `eval_frame`, `graph_break()`, and shape policies
- {doc}`stax` — Stax Gen-3 lowering and persistent cooperative megakernels
- {doc}`export` — sound whole-program capture (`ExportedProgram`) and `.play v2`
