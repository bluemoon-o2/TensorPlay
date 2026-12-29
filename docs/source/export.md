# tensorplay.export

`tensorplay.export` captures a standalone, sound computation graph
({class}`~tensorplay.export.ExportedProgram`) with explicit input/output
signatures ({class}`~tensorplay.export.ExportGraphSignature`) and symbolic
shape constraints ({class}`~tensorplay.export.Dim`), provides multi-topology
{func}`~tensorplay.export.unflatten` module reconstruction and a
**635-operator** {func}`~tensorplay.export.default_decompositions` table, and
standardizes serialization and ahead-of-time (AOT) deployment on the **`.play`
v2** executable archive format.

## Mental Model: Choosing the Right Capture Entry Point

| Entry Point | Purpose | When to Use |
| --- | --- | --- |
| {func}`~tensorplay.export.export` | Captures an inference-ready `ExportedProgram` with explicit `ExportGraphSignature` and optional `dynamic_shapes`. | Standard AOT deployment, `.play v2` compilation, ONNX export, and graph-level analysis. |
| {func}`~tensorplay.export.export_for_training` | Captures a training-preserving `ExportedProgram` (keeping training-mode ops such as BatchNorm/Dropout semantics intact). | Quantization-aware training (QAT), pruning, or graph transforms prior to inference lowering. |
| {func}`~tensorplay.export.draft_export` | Best-effort diagnostic export that collects guard and dynamic-shape violations without aborting at the first failure. | Debugging dynamic-shape constraints before switching to strict `export()`. |
| {func}`tensorplay.compile` ({doc}`compiler`) | JIT compilation with automatic multi-subgraph `graph_break()` fallback for dynamic Python control flow. | Interactive training/inference speedups where full-program soundness is not required. |

## Dynamic Shapes & Constraints

By default, `export(model, args)` specializes tensor extents to the example
input sizes. To keep axes symbolic across runtime batch sizes or sequence
lengths, declare symbolic dimensions with {class}`~tensorplay.export.Dim`,
{func}`~tensorplay.export.dims`, or {class}`~tensorplay.export.ShapesCollection`:

- **Bounds & shared dimensions**: `batch = Dim("batch", min=1, max=64)` enforces
  runtime bounds; reusing the same `Dim` object across two inputs records an
  {class}`~tensorplay.export.EqualityConstraint`.
- **Derived dimensions**: Linear affine expressions such as `2 * batch` or
  `seq + 1` produce a {class}`~tensorplay.export.DerivedDim` validated against
  example inputs and preserved through `compile_play`.
- **Multi-example validation**: {class}`~tensorplay.export.AdditionalInputs`
  verifies an `ExportedProgram` across extra input shapes; if constraints fail
  with {class}`~tensorplay.export.ConstraintsExceededError`,
  {func}`~tensorplay.export.refine_dynamic_shapes_from_suggested_fixes` helps
  tighten `dynamic_shapes` automatically.

```python
import tensorplay as tp
from tensorplay.export import Dim, export

class MLP(tp.nn.Module):
    def __init__(self):
        super().__init__()
        self.net = tp.nn.Sequential(tp.nn.Linear(16, 32), tp.nn.ReLU(), tp.nn.Linear(32, 8))

    def forward(self, x):
        return self.net(x)

batch = Dim("batch", min=1, max=128)
ep = export(MLP().eval(), (tp.randn(4, 16),), dynamic_shapes={"x": {0: batch}})

# Run directly on a different batch size within [1, 128]
out = ep.module()(tp.randn(12, 16))
assert out.shape == (12, 8)
```

## Decompositions & Module Reconstruction (`unflatten`)

- **`ep.run_decompositions(decomp_table=None)`**: Lowers composite operators
  using {func}`~tensorplay.export.default_decompositions` (635 operators) or a
  custom {class}`~tensorplay.export.CustomDecompTable` so downstream compilers
  and edge runtimes only need to target core primitives.
- **`unflatten(ep, flat_args_adapter=None, preserve_ops=())`**: Reconstructs an
  {class}`~tensorplay.export.UnflattenedModule` preserving the original
  submodule hierarchy recorded in `ModuleCallEntry` / `ModuleCallSignature`,
  enabling per-submodule inspection, quantization, or selective surgery.

## The `.play` v2 Executable Format

`.play` is TensorPlay's sole export and AOT deployment container:

- **Zero-pickle, page-aligned layout**: IR manifests and graph metadata are
  encoded without pickle (`FLAG_ZERO_PICKLE`); tensor weights and quantized
  payloads (including affine quantized tensors such as `qint8`) are stored
  content-addressed (SHA-256) and 4 KB page-aligned for zero-copy `mmap`
  loading.
- **Portable IR vs compiled fat binaries**:
  - {func}`~tensorplay.export.save` / {func}`~tensorplay.export.load` (backed
    by {func}`~tensorplay.export.save_play` and
    {func}`~tensorplay.export.load_play`) persist and restore portable
    `ExportedProgram`s (supporting `extra_files` and `external_weights=True`
    for external `.mega` weight mounting).
  - {func}`~tensorplay.export.compile_play` compiles a model or
    `ExportedProgram` ahead of time into a single-target or multi-target fat
    `.play` v2 archive (`targets="auto"`, `include_ir=True`, `external_weights=False`),
    forwarding explicit `ExportedProgram` dynamic dimensions (`Dim`, shared
    dims, derived dims) so batch and sequence axes remain truly dynamic even
    when example sizes coincide with weight dimensions.
  - {func}`~tensorplay.export.load_play` returns a
    {class}`~tensorplay.export.PlayRunner` (`__call__`, `run`,
    `get_constant_fqns`, `load_constants` for weight refit, `get_metadata`,
    `close`). Multi-program archives can be unpacked via
    {func}`~tensorplay.export.load_play_programs`.
  - {func}`~tensorplay.export.inspect_play` reads the
    {class}`~tensorplay.export.PlayManifest` without loading weights (`verify=True`
    checks CRC32 and SHA-256 digests), and
    {func}`~tensorplay.export.is_play_file` checks the magic header.
- **Zero-Python C11 runtime**: Compiled `.play` v2 archives (including
  multi-bucket edge C++20 / AVX2 / NEON / RVV `Q4_0` packages created with
  `tensorplay.export.play.save_multi_bucket_play`) execute directly through the
  thread-safe C11 `PlayRuntime` without a Python interpreter, supporting both
  file-backed `mmap` (`tp_play_open`) and in-memory loading
  (`tp_play_open_from_memory`).
- **Self-verification CLI**: Validate header magic, CRC32 checksums, SHA-256
  content-addressed blobs, 4 KB page alignment, and multi-bucket ABI contracts
  offline (exits `0` on success, `20` on verification failure, emitting JSON
  under schema `tensorplay.cli/v1`):

  ```bash
  python3 -m tensorplay.export.play verify model.play
  ```

### End-to-End `.play` Workflow

```python
import tempfile
from pathlib import Path
import tensorplay as tp
from tensorplay.export import export, inspect_play, load, save

model = tp.nn.Linear(8, 4).eval()
example = (tp.randn(2, 8),)
ep = export(model, example)

with tempfile.TemporaryDirectory() as tmp:
    archive = Path(tmp) / "linear.play"
    save(ep, archive)

    manifest = inspect_play(archive, verify=True)
    assert manifest.verified and manifest.has_ir()

    restored = load(archive, verify=True)
    x = tp.randn(2, 8)
    assert tp.allclose(model(x), restored.module()(x))
```

## Trade-offs, Caveats & Failure Modes

- **Soundness vs dynamic Python control flow**: Unlike `tp.compile(...,
  fullgraph=False)`, `export()` captures a single whole-program graph and does
  not insert mid-graph Python breaks. Data-dependent Python `if` branches or
  opaque side-effecting calls fail capture; use `strict=False` (default) for
  non-strict tracing where safe, or rewrite dynamic loops using
  `tensorplay.graph.while_loop`.
- **`save()` requires an `ExportedProgram`**: Passing a raw `nn.Module` to
  `tensorplay.export.save()` raises `TypeError`; call `export(model, args)`
  first (or pass the module directly to `compile_play(model, example_inputs, dest)`).
- **`PlayFormatError` on corrupt or legacy files**: `load_play()` and
  `inspect_play(..., verify=True)` raise
  {class}`~tensorplay.export.PlayFormatError` on truncated files, bad magic
  bytes, or SHA-256/CRC32 mismatches.
- **Release `PlayRunner` handles**: Call `runner.close()` (especially when
  using `mmap`-backed native targets or extracted temporary working
  directories) once inference completes.

## Classes

```{eval-rst}
.. autosummary::
    :toctree: generated
    :nosignatures:

    tensorplay.export.AdditionalInputs
    tensorplay.export.ConstantArgument
    tensorplay.export.Constraint
    tensorplay.export.ConstraintsExceededError
    tensorplay.export.CustomDecompTable
    tensorplay.export.CustomObjArgument
    tensorplay.export.DerivedDim
    tensorplay.export.Dim
    tensorplay.export.EqualityConstraint
    tensorplay.export.ExportBackwardSignature
    tensorplay.export.ExportGraphSignature
    tensorplay.export.ExportedProgram
    tensorplay.export.FlatArgsAdapter
    tensorplay.export.GraphSignature
    tensorplay.export.InputKind
    tensorplay.export.InputSpec
    tensorplay.export.ModuleCallEntry
    tensorplay.export.ModuleCallSignature
    tensorplay.export.OutputKind
    tensorplay.export.OutputSpec
    tensorplay.export.PlayFormatError
    tensorplay.export.PlayManifest
    tensorplay.export.PlayRunner
    tensorplay.export.ShapesCollection
    tensorplay.export.SymBoolArgument
    tensorplay.export.SymFloatArgument
    tensorplay.export.SymIntArgument
    tensorplay.export.TensorArgument
    tensorplay.export.TokenArgument
    tensorplay.export.UnflattenedModule
    tensorplay.export.WeightType
```

## Functions

```{eval-rst}
.. autosummary::
    :toctree: generated
    :nosignatures:

    tensorplay.export.compile_play
    tensorplay.export.default_decompositions
    tensorplay.export.dims
    tensorplay.export.draft_export
    tensorplay.export.export
    tensorplay.export.export_for_training
    tensorplay.export.inspect_play
    tensorplay.export.is_play_file
    tensorplay.export.load
    tensorplay.export.load_play
    tensorplay.export.load_play_programs
    tensorplay.export.refine_dynamic_shapes_from_suggested_fixes
    tensorplay.export.register_dataclass
    tensorplay.export.save
    tensorplay.export.save_play
    tensorplay.export.unflatten
```

## See Also

- {doc}`compiler` — `tp.compile`, `compile_play`, and JIT shape policies
- {doc}`stax` — Stax Gen-3 edge C++20 codegen and `.play v2` fat archives
- {doc}`serve` — `GraphRuntime.export()` unified `.play` / `.engine` / `.onnx` export
- {doc}`onnx` — exporting models to ONNX graphs
- {doc}`serialization` — `.mega` weight and checkpoint serialization
