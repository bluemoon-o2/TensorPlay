# tensorplay.serve & tensorplay.ops.mega

`tensorplay.serve` provides TensorPlay's lean in-process
**`GraphRuntime`** for stateless and bounded-step compiled tensor graphs —
including CNNs (ResNet, ConvNeXt, MobileNet, UNet), hierarchical vision
transformers (Swin, MaxViT), standalone ViTs (CLIP, SigLIP, DINOv2), 5-D
`Conv3d` VLM vision towers, diffusion denoising steps, and policy heads — while
`tensorplay.ops.mega` defines TensorPlay's **Layer 0 canonical accelerator
primitives** shared across all upper Mega runtimes.

## Architectural Mental Model

`GraphRuntime` deliberately decouples **stateless / bounded-step compiled
graph execution** from stateful autoregressive KV-cache token serving
(`MegaInfer`). Rather than embedding vendor SDK imports into application code,
it sits on two pluggable registries:

1. **Serve backend registry (`tensorplay.serve`)**: negotiates the best
   available graph compiler (`tensorrt`, `stax`, `npu`, `musa`, `magicmind`,
   `gcu`, `eager`) for the active device, caches compiled artifacts per input
   shape/dtype signature, and optionally replays them via device-agnostic
   {class}`tensorplay.accelerator.Graph`.
2. **Layer 0 op registry (`tensorplay.ops.mega`)**: hardware backends register
   native fused kernels once via `register_mega_op(...)` so upper inference,
   training, RL, and serving layers call a single canonical Python surface.

---

## `tensorplay.serve.GraphRuntime`

### Configuration (`GraphRuntimeConfig`)

| Field | Default | Meaning |
| --- | --- | --- |
| `backend` | `"auto"` | Explicit backend name or `"auto"` device-order negotiation. |
| `backend_preference` | `None` | Optional tuple overriding the default backend priority order for `"auto"`. |
| `device` | `None` | Target device; when wrapping an `nn.Module`, calls `.eval()` and `.to(device=..., dtype=...)`. |
| `dtype` | `None` | Optional target dtype for module parameters and buffers. |
| `use_accelerator_graph` | `False` | Capture each compiled shape bucket into a {class}`tensorplay.accelerator.Graph` for low-overhead replay. |
| `max_cached_buckets` | `32` | Maximum LRU shape/dtype buckets retained before evicting the least-recently-used bucket and releasing its graph. |
| `dynamic` | `False` | Forward `dynamic=True` symbolic-shape capture to backends that support it (such as `stax`). |
| `fallback_to_eager` | `True` | Fall back transparently to eager execution if a compiled bucket fails at runtime. |
| `compile_options` | `{}` | Backend-specific compiler options forwarded to `compile_fn`. |
| `max_batch_size` | `16` | Maximum coalesced batch size used by `runtime.batcher()` / `runtime.submit()`. |
| `max_wait_ms` | `2.0` | Maximum coalescing delay (ms) for `DynamicBatcher`. |
| `auto_wake` | `False` | If `True`, calling `infer()` while sleeping automatically invokes `wake()`; otherwise `infer()` raises `RuntimeError`. |

### `backend="auto"` Negotiation & Custom Backends

When `backend="auto"`, `resolve_serve_backend` detects the active accelerator
via `tensorplay.ops.mega.detect_backend` and probes the first available
registered backend in device-specific priority order:

| Accelerator Family | Default `"auto"` Priority Order |
| --- | --- |
| `cuda` | `tensorrt` → `stax` → `eager` |
| `npu` (Ascend) | `npu` → `stax` → `eager` |
| `musa` (Moore Threads) | `musa` → `stax` → `eager` |
| `mlu` (Cambricon) | `magicmind` → `mlu` → `stax` → `eager` |
| `gcu` (Enflame) | `gcu` → `stax` → `eager` |
| `metax`, `corex`, `rocm`, `dcu`, `mps`, `vulkan`, `cpu` | `stax` → `eager` |

Out-of-tree plugins register a custom backend once via
`register_serve_backend(name, *, compile_fn, is_available_fn, priority=0, device_types=(), supports_refit=False, supports_graph_capture=False)`
(returning a `BackendRegistration`). Use `list_serve_backends(device=None)`,
`resolve_serve_backend(...)`, and `unregister_serve_backend(name)` to inspect
or manage registrations.

### Lifecycle: `warmup`, `infer`, `refit`, `sleep`/`wake` & `close`

- **`warmup(*args, **kwargs)` & `infer(*args, **kwargs)`** (also callable as
  `runtime(*args, **kwargs)`): executes under `tp.inference_mode()`. Each
  distinct `(shapes, dtypes, devices, scalar_args)` key maps to a cached bucket
  tracked in `runtime.stats` (`GraphExecutionStats`: `backend`,
  `bucket_hits`, `bucket_misses`, `bucket_evictions`, `executions`,
  `graph_replays`, `sleep_count`, `wake_count`, `active_buckets`,
  `is_sleeping`).
- **`sleep(offload_weights=True) -> int` & `wake()`**: releases all captured
  accelerator graphs and cached buckets, and (when `offload_weights=True`)
  copies `nn.Module` parameters into page-locked host buffers allocated via
  `tensorplay.ops.mega.pinned_host_alloc`, returning the number of device bytes
  offloaded. Calling `wake()` restores weights to the device. Register external
  memory-pool callbacks via `register_allocator_hook(on_sleep=..., on_wake=...)`.
- **`refit(state_dict, *, strict=False)`** (alias `update_weights`): updates
  model weights in place, invokes `.refit(state_dict)` on buckets whose backend
  supports in-place refit, and clears cached buckets otherwise.
- **`export(output_path, example_inputs, *, fmt="auto", **kwargs)`**: exports
  to `.play` v2 (`export_play`), TensorRT `.engine` (`export_tensorrt_engine`),
  or `.onnx` (`export_onnx`), also exposed as standalone `export_artifact(...)`.
- **`close()`**: stops any active `DynamicBatcher` and releases captured
  graphs and buckets cleanly.

### Dynamic Batch Coalescing (`DynamicBatcher`)

`DynamicBatcher(run_fn, *, max_batch_size=16, max_wait_ms=2.0)` (also accessed
lazily via `runtime.batcher()` / `runtime.submit(tensor)`) coalesces concurrent
same-shape requests (keyed by non-batch shape, dtype, and device) into a single
batched forward pass and resolves each caller's
`concurrent.futures.Future` with its sliced output. Use it as a context manager
(`with batcher:`) or call `start()` / `stop(wait=True)` explicitly; for
synchronous single-thread batching, call `run_batch(tensors)`.

### Multi-Model DAG Ensembles (`GraphEnsemble`)

`GraphEnsemble(nodes, *, outputs=None, name="ensemble")` composes heterogeneous
stages (`GpuVisionPreprocessor`, `GraphRuntime`, `VisionTowerRunner`, or any
`nn.Module`/callable) declared as `EnsembleNode(name, stage, inputs, outputs=())`:

- Validates acyclicity at construction time using Kahn's topological sort and
  rejects duplicate node names or output keys immediately.
- Hands intermediate device tensors between stages with zero host copies under
  `tp.inference_mode()`.
- Propagates `sleep(offload_weights=True)`, `wake()`, and `close()` atomically
  across all managed stages, and records per-stage latency in
  `ensemble.stats.stage_last_ms` (`EnsembleStats`).
- Provides `GraphEnsemble.sequential(stages, input_name="input")` for linear
  pipelines, and `infer(inputs, return_dict=False)` for single-output or
  dictionary-keyed multi-output retrieval.

```python
import tensorplay as tp
from tensorplay.serve import (
    EnsembleNode,
    GpuVisionPreprocessor,
    GraphEnsemble,
    GraphRuntime,
    GraphRuntimeConfig,
    VisionPreprocessConfig,
)

preproc = GpuVisionPreprocessor(VisionPreprocessConfig(resize_size=(224, 224)))
encoder = GraphRuntime(
    tp.nn.Sequential(tp.nn.Conv2d(3, 16, 3, padding=1), tp.nn.ReLU()),
    config=GraphRuntimeConfig(backend="eager"),
)

pipeline = GraphEnsemble([
    EnsembleNode("prep", preproc, inputs=("raw_image",), outputs=("pixels",)),
    EnsembleNode("enc", encoder, inputs=("pixels",), outputs=("features",)),
])

out = pipeline({"raw_image": tp.randint(0, 255, (1, 3, 256, 256), dtype=tp.uint8)})
print(out.shape, pipeline.stats.stage_last_ms)
pipeline.close()
```

### VLM Vision & 5-D `Conv3d` Spatiotemporal Towers

- **`GpuVisionPreprocessor(config: VisionPreprocessConfig | None = None)`**:
  runs pure tensor resize, center-crop, `uint8 -> float` rescaling, channel
  normalization, and optional spatial/temporal patchification directly on the
  active device, avoiding CPU PIL bottlenecks.
- **`Conv3dVisionTower`** & **`VisionTowerSpec`**: built-in 4-D image and 5-D
  `[B, C, T, H, W]` spatiotemporal patch-tube vision transformer tower with
  optional spatial token merging (`spatial_merge_size`).
- **`VisionTowerRunner(tower, *, projector=None, config=None, name="")`**:
  wraps a vision tower and optional multimodal projector in `GraphRuntime`,
  supporting both `encode(pixel_values, *extra_args, **kwargs)` and
  heterogeneous multi-resolution batches via
  `encode_dynamic(images, *, grid_thw=None)`.

```python
import tensorplay as tp
from tensorplay.serve import Conv3dVisionTower, GraphRuntimeConfig, VisionTowerRunner

tower = Conv3dVisionTower(
    in_channels=3,
    hidden_size=256,
    patch_size=14,
    temporal_patch_size=2,
    spatial_merge_size=2,
)
runner = VisionTowerRunner(
    tower,
    config=GraphRuntimeConfig(backend="auto", use_accelerator_graph=True),
)
tokens = runner.encode(tp.randn(1, 3, 4, 224, 224))
runner.sleep(offload_weights=True)
runner.wake()
runner.close()
```

---

## `tensorplay.ops.mega` (Layer 0 Canonical Primitives)

`tensorplay.ops.mega` is the single hardware-abstraction seam for all 12
canonical backends (`CANONICAL_BACKENDS`: `"cpu"`, `"cuda"`, `"rocm"`,
`"metax"`, `"corex"`, `"dcu"`, `"vulkan"`, `"mps"`, `"mlu"`, `"npu"`, `"musa"`,
`"gcu"`, with automatic alias resolution such as `"maca"` → `"metax"`,
`"ascend"`/`"cann"` → `"npu"`, `"hip"` → `"rocm"`, `"cambricon"` → `"mlu"`,
`"enflame"`/`"tops"` → `"gcu"`, `"hygon"` → `"dcu"`, `"iluvatar"`/`"ix"` →
`"corex"`).

### Registry & Dispatch Functions

- `register_mega_op(op_name, backend, fn=None, *, priority=0, overwrite=True)` —
  register a native fused implementation (callable directly or as a decorator).
- `unregister_mega_op(op_name, backend)` — remove a backend registration.
- `resolve_mega_op(op_name, backend=None, *, tensor=None)` — resolve the
  highest-priority callable for `(op_name, backend)` (cached per pair).
- `has_mega_op(op_name, backend=None)`, `list_mega_ops(backend=None)`,
  `registered_backends(op_name)`, `detect_backend(device=None, *, tensor=None)`,
  `is_pinned_host_supported(backend=None)`.

### Canonical Primitives

The 13 core primitives in `CANONICAL_MEGA_OPS` (plus `quantize_nf4` and
`gated_delta_rule` exported in `tensorplay.ops.mega`):

| Primitive | Role |
| --- | --- |
| `paged_attention` | Paged KV-cache decode/prefill attention (`block_table`, `seqused_k`, sliding window, softcap) |
| `varlen_flash_attn` | Packed variable-length attention (`cu_seqlens_q`/`cu_seqlens_k`, GQA, optional paged KV) |
| `rms_norm` | Root-mean-square layer normalization |
| `fused_rope` | Rotary position embedding (half-rotate and `interleaved=True`) |
| `swiglu` | Fused SiLU-gated linear unit (2-tensor `swiglu(gate, up)` or chunked 1-tensor `swiglu(x)`) |
| `grouped_mm` | Ragged MoE grouped matrix multiplication (`offs`) |
| `w4a16_mm` | Packed 4-bit weight × 16-bit activation matmul (`group_size=128`) |
| `fp8_mm` | Scaled FP8 matrix multiplication (`scale_a`, `scale_b`, `use_fast_accum`) |
| `fused_ce` | Fused linear-head + cross-entropy loss (`linear_weight`, `label_smoothing`, `ignore_index`) |
| `fused_adamw` | Fused multi-tensor AdamW optimizer step (with optional `grad_scale` / `found_inf`) |
| `deform_conv2d` | Deformable 2-D convolution (shared with {mod}`tensorplay.vision.ops`) |
| `pinned_host_alloc` | Native zero-dependency page-locked CPU buffer allocation (`require_pinned=False`) |
| `dequantize_nf4` / `quantize_nf4` | Packed NormalFloat4 (`NF4_CODEBOOK`) double-quantization primitives |
| `gated_delta_rule` | Chunked linear-attention / Gated DeltaNet recurrent state update (`chunk_size=64`) |

```python
from tensorplay.ops import mega

@mega.register_mega_op("rms_norm", "my_accel", priority=10)
def my_accel_rms_norm(x, weight=None, eps=1e-6, *, normalized_shape=None):
    inv_rms = (x.pow(2).mean(dim=-1, keepdim=True) + eps).rsqrt()
    out = x * inv_rms
    return out if weight is None else out * weight
```

## Trade-offs, Caveats & Failure Modes

- **Calling `infer()` while sleeping**: Raises `RuntimeError` unless
  `GraphRuntimeConfig(auto_wake=True)` is set. Always pair `sleep()` with
  `wake()` or enable `auto_wake=True` for lazy wake-on-demand workers.
- **Accelerator graph capture copies inputs and clones outputs**: When
  `use_accelerator_graph=True`, replay copies incoming arguments into static
  buffers and returns cloned outputs so subsequent replays cannot corrupt
  previously returned tensors. Ensure shapes stay within `max_cached_buckets`
  to avoid thrashing graph captures.
- **Bucket eviction on high-cardinality shapes**: By default
  `GraphRuntimeConfig` caches exact input shapes (`dynamic=False`,
  `max_cached_buckets=32`). For highly variable resolutions, set `dynamic=True`
  (when using `stax`) or bucket inputs to fixed shapes before calling
  `infer()`.
- **`refit()` bucket invalidation**: If the active backend's
  `BackendRegistration.supports_refit` is `False`, `refit()` clears compiled
  buckets so the next `infer()` recompiles against the updated weights.

## See Also

- {doc}`accelerator` — device-agnostic `tp.accelerator.Graph()` capture/replay
- {doc}`vision` — `serve_model`, `serve_vision_tower`, and Hub v2 vision backbones
- {doc}`stax` — Stax Gen-3 compilation, persistent megakernels, and `dynamic=True`
- {doc}`export` — `.play v2` ahead-of-time archives
- {doc}`notes/backends` — integrating out-of-tree `PrivateUse1` backends
