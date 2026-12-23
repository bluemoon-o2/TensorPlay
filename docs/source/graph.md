# tensorplay.graph

`tensorplay.graph` is TensorPlay's next-generation program capture, graph IR,
transformation, and multi-subgraph partitioning stack.  Its core data
structures, traversals, execution engine, pattern matcher, and guard
evaluators are implemented natively in C++20 (`tensorplay._C._graph`),
providing zero-`__dict__` intrusive graph storage and sub-microsecond runtime
dispatch while preserving an idiomatic Python API.

## Native C++20 `GraphCore` IR

* **Intrusive $O(1)$ `Node` and `Graph` storage** (`_CNodeBase`, `_CNodeList`,
  `_CFindNodesLookupTable`): Every `Node` lives in a native CPython GC-tracked
  intrusive doubly-linked list with an incrementally maintained `(op, target)`
  lookup table.  `prev`/`next`, `append`, `inserting_after`/`inserting_before`,
  `move_before`/`move_after`, `erase_node`, and safe iteration-during-erase are
  all $O(1)$, eliminating Python list-rescanning overhead.
* **$O(1)$ C++ `Namespace` and use-def primitives**: Identifier sanitization,
  unique name allocation (`create_name`), name release (`release_name`),
  `update_args_kwargs`, `map_arg`, `iter_nodes`, `replace_input_with`,
  topological `lint`, zero-hashmap epoch-marked `eliminate_dead_code`, and
  `compute_last_uses` all execute natively in C++20.
* **Compiled C++ `Interpreter` executor (`run_graph`)**: `Interpreter.run`
  compiles a flat integer-slot execution plan cached per graph version and
  dispatches ops via `PyObject_Vectorcall` / `PyObject_VectorcallMethod`,
  releasing dead intermediates immediately upon last use.
* **C++ trail-undo `SubgraphMatcher` and batch `replace_pattern`**: Anchors
  candidate subgraphs via the `(op, target)` table and backtracks with
  zero-copy trail undo, paired with single-pass batch DCE in
  `subgraph_rewriter`.
* **Sub-microsecond `GuardEvaluator` v2 and `CompiledFrameDispatcher`**:
  Directly inspects `TensorImpl` metadata (rank, shape, strides, dtype, device,
  `requires_grad`, dynamic bounds & dim equalities), `GradMode`, CPython 3.12+
  `PyDict_Watch` 1-ns global/module dictionary version counters, scalar args,
  closure cells, and object attributes (`module.training`).
  `CompiledFrameDispatcher` uses `tp_vectorcall` to check guards and invoke
  compiled artifacts with zero Python wrapper frames (**34 ns** tensor + global
  dict guard check, **55.6 ns** pure dispatch).

## Multi-Subgraph Partitioning (`region_splitter`)

When a captured graph contains explicit graph breaks
(:func:`tensorplay.compiler.graph_break`), opaque Python/NumPy calls, or
domain-leaving tensor methods (`.numpy()`, `.tolist()`),
`tensorplay.graph.region_splitter` partitions the graph using backward liveness
analysis into an ordered execution plan:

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

## Quick Example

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

# Sub-microsecond native C++ guard evaluation
x = tp.randn(4, 64)
guard = tpg.GuardEvaluator(1, 1)
guard.add_tensor_guard(0, x, dynamic=False, check_strides=True)
assert guard.check(x)
```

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
