# tensorplay.profiler

## Classes

```{eval-rst}
.. autosummary::
    :toctree: generated
    :nosignatures:

    tensorplay.profiler.EventList
    tensorplay.profiler.FunctionEvent
    tensorplay.profiler.FunctionEventAvg
    tensorplay.profiler.Interval
    tensorplay.profiler.ProfilerAction
    tensorplay.profiler.ProfilerActivity
    tensorplay.profiler.emit_itt
    tensorplay.profiler.emit_nvtx
    tensorplay.profiler.profile
    tensorplay.profiler.record_function
```

## Functions

```{eval-rst}
.. autosummary::
    :toctree: generated
    :nosignatures:

    tensorplay.profiler.merge_distributed_traces
    tensorplay.profiler.schedule
    tensorplay.profiler.supported_activities
    tensorplay.profiler.tensorboard_trace_handler
```

## FLOP Counting (`tensorplay.utils.flop_counter`)

{class}`tensorplay.utils.flop_counter.FlopCounterMode` is a dispatch mode that
tracks theoretical floating-point operation counts per operator and module
hierarchy across matrix multiplications (`mm`, `addmm`, `bmm`, `matmul`,
`linear`, `_scaled_mm`, `_grouped_mm`), convolutions (forward and backward),
and attention (`scaled_dot_product_attention` and variable-length attention).
Custom formulas can be registered with
{func}`tensorplay.utils.flop_counter.register_flop_formula`.

```{eval-rst}
.. autosummary::
    :nosignatures:

    tensorplay.utils.flop_counter.FlopCounterMode
    tensorplay.utils.flop_counter.register_flop_formula
```
