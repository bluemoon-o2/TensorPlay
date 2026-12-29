# tensorplay.accelerator

TensorPlay can run on CPUs and on accelerators such as GPUs. The
`tensorplay.accelerator` module exposes a device-agnostic surface for querying
the active accelerator, managing streams, graphs, RNG state, and allocator
memory statistics across CUDA, ROCm, MetaX, CoreX, MPS, Vulkan, and
`PrivateUse1` plugins without special-casing each backend.

```python
import tensorplay as tp

dev = tp.accelerator.current_accelerator()
print(dev)                      # e.g. 'cuda:0', or None on a CPU-only machine
```

## Functions

```{eval-rst}
.. autosummary::
    :toctree: generated
    :nosignatures:

    tensorplay.accelerator.current_accelerator
    tensorplay.accelerator.device_count
    tensorplay.accelerator.is_available
    tensorplay.accelerator.current_device_index
    tensorplay.accelerator.set_device_index
    tensorplay.accelerator.device_index
    tensorplay.accelerator.get_device_capability
    tensorplay.accelerator.current_stream
    tensorplay.accelerator.set_stream
    tensorplay.accelerator.synchronize
    tensorplay.accelerator.empty_cache
    tensorplay.accelerator.empty_host_cache
    tensorplay.accelerator.get_memory_info
    tensorplay.accelerator.memory_allocated
    tensorplay.accelerator.memory_reserved
    tensorplay.accelerator.max_memory_allocated
    tensorplay.accelerator.max_memory_reserved
    tensorplay.accelerator.memory_stats
    tensorplay.accelerator.reset_accumulated_memory_stats
    tensorplay.accelerator.reset_peak_memory_stats
    tensorplay.accelerator.Graph
    tensorplay.accelerator.graph
    tensorplay.accelerator.graph_pool_handle
    tensorplay.accelerator.is_current_stream_capturing
    tensorplay.accelerator.is_graph_supported
    tensorplay.accelerator.register_graph_backend
    tensorplay.accelerator.unregister_graph_backend
```

## Submodules

```{eval-rst}
.. autosummary::
    :toctree: generated
    :nosignatures:

    tensorplay.accelerator.memory
    tensorplay.accelerator.random
    tensorplay.accelerator.graphs
```

## Where to go next

- [CUDA semantics](cuda.md) — the CUDA backend the accelerator is most often
  backed by, and its device-management functions.
- [Device concepts](tensor_attributes.md) — how device objects are spelled and
  compared.