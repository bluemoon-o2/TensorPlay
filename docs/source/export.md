# tensorplay.export

`tensorplay.export` captures a standalone, sound computation graph
({class}`~tensorplay.export.ExportedProgram`) with explicit input/output
signatures and symbolic shape constraints ({class}`~tensorplay.export.Dim`),
provides multi-topology {func}`~tensorplay.export.unflatten` reconstruction
and a **635-operator** {func}`~tensorplay.export.default_decompositions` table,
and standardizes serialization and ahead-of-time deployment on the **`.play`
v2** executable archive format.

## The `.play` Executable Format

`.play` is TensorPlay's sole export and AOT deployment container:

- **Zero-pickle, page-aligned layout**: IR manifests and graph metadata are
  encoded without pickle; tensor weights and quantized payloads (including
  affine quantized tensors such as `qint8`) are stored page-aligned for
  zero-copy `mmap` loading.
- **Zero-Python C11 runtime (v1.1)**: Compiled `.play` v2 artifacts (including
  multi-bucket edge C++20/AVX2/NEON/RVV `Q4_0` archives) execute directly
  through the thread-safe C11 `PlayRuntime` without a Python interpreter,
  supporting both file-backed loading and in-memory loading via
  `tp_play_open_from_memory`. `compile_play` forwards explicit
  `ExportedProgram` dynamic dimensions (`Dim`, shared dims, derived dims) so
  batch/sequence axes remain truly dynamic even when example sizes coincide
  with weight dimensions.
- **Self-verification CLI**: Validate CRC32 checksums, page alignment,
  zero-copy mmap invariants, and multi-bucket ABI contracts offline via:

  ```bash
  python -m tensorplay.export.play verify model.play
  ```

Use {func}`~tensorplay.export.compile_play`, {func}`~tensorplay.export.load_play`,
{func}`~tensorplay.export.save_play`, {func}`~tensorplay.export.load_play_programs`,
and {func}`~tensorplay.export.inspect_play` (plus `save_multi_bucket_play` and
`verify_play_archive` in `tensorplay.export.play`) to build, inspect, and run
`.play` packages.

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
