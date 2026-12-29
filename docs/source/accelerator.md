# tensorplay.accelerator

TensorPlay can run on CPUs and on accelerators such as GPUs. The
`tensorplay.accelerator` module exposes a device-agnostic surface for querying
the active accelerator, managing streams, capture/replay graphs, RNG state, and
allocator memory statistics across CUDA, ROCm, MetaX, CoreX, MPS, Vulkan, and
`PrivateUse1` plugins (such as Ascend NPU, MUSA, GCU, and MLU) without
special-casing each backend.

Most helpers accept a `device` argument as a `tensorplay.device` object, a
string such as `"cuda:1"`, an integer device index, or `None` for the active
device. When a `PrivateUse1` backend is renamed via
`tp.utils.rename_privateuse1_backend(...)`, `"privateuseone"` is automatically
resolved to that registered backend name.

## Quickstart

```python
import tensorplay as tp

dev = tp.accelerator.current_accelerator(check_available=True)
if dev is not None:
    print(dev)  # e.g. device(type='cuda'), or None on a CPU-only build
    with tp.accelerator.device_index(0):
        free, total = tp.accelerator.get_memory_info()
        print(f"allocated={tp.accelerator.memory_allocated()} free={free}/{total}")
        tp.accelerator.synchronize()
```

Note that `memory` helpers (such as `empty_cache`, `get_memory_info`, and
`memory_stats`) are available both under `tp.accelerator.memory` and as
top-level aliases on `tp.accelerator`. RNG helpers (`manual_seed`,
`get_rng_state`, `set_rng_state`, and their `*_all` counterparts) live under
`tp.accelerator.random`.

## Device-agnostic graphs

`Graph` and the `graph()` context manager provide a unified capture/replay
interface across backends:

```python
import tensorplay as tp

dev = tp.accelerator.current_accelerator(check_available=True)
if dev is not None and tp.accelerator.is_graph_supported(dev):
    x = tp.randn(1024, device=dev)
    y = tp.empty_like(x)

    pool = tp.accelerator.graph_pool_handle(dev)
    g = tp.accelerator.Graph(pool=pool, device=dev)
    with tp.accelerator.graph(g, pool=pool):
        y.copy_(x * 2 + 1)

    x.fill_(3.0)
    g.replay()
    tp.accelerator.synchronize(dev)
    g.reset()
```

When using `with g:` directly instead of `with tp.accelerator.graph(g):`,
TensorPlay synchronizes and clears unoccupied device/host caches before calling
`capture_begin()` with the settings stored on `g`.

### Graph backend discovery and registration

When resolving a graph implementation for a backend, `tp.accelerator` first
checks explicit registrations added via {func}`register_graph_backend`, then
falls back to inspecting `<device_module>.graphs` and `<device_module>` for
one of the standard class names (`Graph`, `CUDAGraph`, `MPSGraph`, `ACLGraph`,
`NPUGraph`, `MUSAGraph`, `GCUGraph`).

Out-of-tree backends can register explicitly at import time:

```python
import tensorplay as tp

tp.accelerator.register_graph_backend(
    "myaccel",
    MyAccelGraph,
    pool_handle_fn=myaccel_graph_pool_handle,
    is_capturing_fn=myaccel_is_stream_capturing,
    context_fn=myaccel_graph_ctx,
)
```

Call `tp.accelerator.unregister_graph_backend("myaccel")` to remove the
registration.

## Notes on single-device and minimal backends

- `get_memory_info()` falls back from native hooks to `mem_get_info` /
  `get_memory_info` on the device module, and finally derives `(free, total)`
  from `recommended_max_memory` minus allocated memory on MPS-style backends.
- In `tp.accelerator.random`, `*_all` helpers automatically fall back to
  iterating over `range(device_count())` when a backend only implements
  single-device RNG functions.
- `current_stream()` and `set_stream()` raise `RuntimeError` when the active
  backend's device module does not expose a stream API.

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

- [tensorplay.serve & tensorplay.ops.mega](serve.md) — how `GraphRuntime`
  uses `tp.accelerator.Graph()` for device-agnostic compiled serving.
- [Extending backends](notes/backends.md) — registering out-of-tree
  `PrivateUse1` hooks, allocators, and device modules.
- [CUDA semantics](cuda.md) — the CUDA backend the accelerator is most often
  backed by, and its device-management functions.
- [Device concepts](tensor_attributes.md) — how device objects are spelled and
  compared.
