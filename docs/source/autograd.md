```{eval-rst}
.. role:: hidden
    :class: hidden-section
```

# Automatic differentiation package - tensorplay.autograd


```{eval-rst}
.. autosummary::
    :toctree: generated
    :nosignatures:

    tensorplay.autograd.backward
    tensorplay.autograd.grad
```

(forward-mode-ad)=

## Forward-mode Automatic Differentiation

TensorPlay supports nested multi-level forward-mode AD (LIFO dual levels)
across **302** forward-derivative operator rules (`config/derivatives.yaml`),
preserving tangent grad edges across view/reshape/movedim/permute operations
for higher-order mixed differentiation (such as 3rd-order
`jacrev(jacfwd(jacrev))`), as well as custom
{class}`~tensorplay.autograd.function.Function` subclasses overriding
`jvp(ctx, *grad_inputs)`.

```{eval-rst}
.. autosummary::
    :toctree: generated
    :nosignatures:

    tensorplay.autograd.forward_ad.make_dual
    tensorplay.autograd.forward_ad.unpack_dual
    tensorplay.autograd.forward_ad.enter_dual_level
    tensorplay.autograd.forward_ad.exit_dual_level
```

## Functional higher level API

```{eval-rst}
.. autosummary::
    :toctree: generated
    :nosignatures:

    tensorplay.autograd.functional.jacobian
    tensorplay.autograd.functional.hessian
    tensorplay.autograd.functional.vjp
    tensorplay.autograd.functional.jvp
    tensorplay.autograd.functional.vhp
    tensorplay.autograd.functional.hvp
```

## {hidden}`Function`

```{eval-rst}
.. autosummary::
    :toctree: generated
    :nosignatures:

    tensorplay.autograd.function.Function
    tensorplay.autograd.jvp
```

## Context method mixins

```{eval-rst}
.. autosummary::
    :toctree: generated
    :nosignatures:

    tensorplay.autograd.function.FunctionMeta
```

## Custom Function utilities

Custom {class}`~tensorplay.autograd.function.Function` subclasses support
reverse-mode `backward`, forward-mode `jvp`, and vectorization under `vmap`
via either a custom `vmap(info, in_dims, *args)` staticmethod or
`generate_vmap_rule = True`.

```{eval-rst}
.. autosummary::
    :toctree: generated
    :nosignatures:

    tensorplay.autograd.function.once_differentiable
    tensorplay.autograd.function.InplaceFunction
    tensorplay.autograd.function.NestedIOFunction
```

## Numerical gradient checking

```{eval-rst}
.. autosummary::
    :toctree: generated
    :nosignatures:

    tensorplay.autograd.gradcheck.gradcheck
    tensorplay.autograd.gradcheck.gradgradcheck
    tensorplay.autograd.gradcheck.GradcheckError
    tensorplay.autograd.gradcheck.get_numerical_jacobian_wrt_specific_input
```

## Profiler

```{eval-rst}
.. autosummary::
    :toctree: generated
    :nosignatures:

    tensorplay.profiler.profiler.profile
    tensorplay.profiler.profiler.record_function
    tensorplay.autograd.profiler_util.EventList
    tensorplay.autograd.profiler_util.FormattedTimesMixin
    tensorplay.autograd.profiler_util.FunctionEvent
    tensorplay.autograd.profiler_util.FunctionEventAvg
    tensorplay.autograd.profiler_util.Interval
    tensorplay.autograd.profiler_util.Kernel
    tensorplay.autograd.profiler_util.MemRecordsAcc
    tensorplay.autograd.profiler_util.StringTable
    tensorplay.profiler.profiler.emit_nvtx
    tensorplay.profiler.profiler.emit_itt
```

## Debugging and anomaly detection

```{eval-rst}
.. autosummary::
    :toctree: generated
    :nosignatures:

    tensorplay.autograd.anomaly_mode.detect_anomaly
    tensorplay.autograd.anomaly_mode.set_detect_anomaly
```

## Compiled Autograd (`tensorplay.autograd.compiled_autograd`)

`tensorplay.autograd.compiled_autograd.enable(compiler_fn=None, *, backend="stax", dynamic=False)`
intercepts the backward pass at the C++ TPX `Engine` entry point, traces the
backward DAG with placeholder lifting for saved activations, gradient inputs,
and leaf parameters (preventing stale step-1 constants), caches compiled
backward graphs by structural DAG topology and saved-attribute hashes, and
falls back cleanly to eager execution for unsupported nodes or hooks.

Control helpers: `enable()`, `disable()`, `is_enabled()`, `reset()`, and
`get_stats()`.

## Autograd graph

`saved_tensors_hooks` and `save_on_cpu` enforce version-counter validation
after pack/unpack hooks and preserve hook semantics across double backward
(`create_graph=True`).

Out-of-place operations whose kernel takes an identity fast path returning an
unchanged input `TensorImpl*` (such as `x.contiguous()` on an already-contiguous
tensor, including `memory_format` no-op paths and C++ callers such as
`_weight_norm`) preserve the input's `is_leaf`, `grad_fn`, `_is_view()`, and
forward-mode dual tangent rather than mutating `AutogradMeta` in place.

```{eval-rst}
.. autosummary::
    :toctree: generated
    :nosignatures:

    tensorplay.autograd.graph.saved_tensors_hooks
    tensorplay.autograd.graph.save_on_cpu
    tensorplay.autograd.variable.Variable
    tensorplay.autograd.variable.VariableMeta
```

