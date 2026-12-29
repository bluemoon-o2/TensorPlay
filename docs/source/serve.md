# tensorplay.serve & tensorplay.ops.mega

`tensorplay.serve` provides TensorPlay's lean in-process **`GraphRuntime`** for
stateless and bounded-step compiled tensor graphs (CNN, ConvNeXt, Swin,
standalone ViT, 5-D `Conv3d` VLM vision towers, diffusion denoising steps, and
policy heads), while `tensorplay.ops.mega` defines the **13 canonical Layer 0
accelerator primitives** shared across all upper Mega runtimes.

## `tensorplay.serve.GraphRuntime`

`GraphRuntime` decouples stateless spatial/compiled execution from stateful
autoregressive token serving (`MegaInfer`).

Key capabilities:

- **`backend="auto"` negotiation**: selects the highest-priority compatible
  compiler backend for the active device (`tensorrt | stax | npu | musa |
  magicmind | gcu | eager`), extensible via `register_serve_backend(...)`.
- **LRU multi-shape bucket cache**: caches compiled artifacts and optional
  device-agnostic :class:`tensorplay.accelerator.Graph` captures per input
  shape/dtype signature.
- **Dynamic batch coalescing**: :class:`DynamicBatcher` batches concurrent
  same-shape requests up to `max_batch_size` within `max_wait_ms`.
- **Allocator lifecycle (`sleep()` / `wake()`) & in-place `refit()`**:
  offloads weights to page-locked host memory (`pinned_host_alloc`) and releases
  captured accelerator graphs so co-located RL or multimodal workers reclaim
  device memory cleanly.
- **Dynamic-resolution VLM vision & 5-D `Conv3d` ViT**:
  :class:`GpuVisionPreprocessor` runs pure GPU/accelerator tensor resize,
  center-crop, channel normalization, and optional patchification (eliminating
  CPU PIL bottlenecks); :class:`Conv3dVisionTower` and
  :class:`VisionTowerRunner` natively execute 4-D images, heterogeneous
  multi-resolution image batches (`encode_dynamic`), and 5-D spatiotemporal
  `[B, C, T, H, W]` patch-tube ViTs.
- **Multi-model DAG ensembles (`GraphEnsemble`)**:
  composes preprocessing, encoders, and downstream heads into a validated
  acyclic DAG (`GraphEnsemble.sequential` or arbitrary branching/merging
  `EnsembleNode` graphs) with zero-copy device tensor handoff and unified
  `sleep()`/`wake()` propagation.
- **Unified export hooks**: `runtime.export(path, example_inputs, fmt="auto")`
  emits `.play` v2, TensorRT `.engine`, or `.onnx` artifacts.

```python
import tensorplay as tp
from tensorplay.serve import Conv3dVisionTower, GraphRuntimeConfig, VisionTowerRunner

tower = Conv3dVisionTower(3, 256, patch_size=14, temporal_patch_size=2, spatial_merge_size=2)
runner = VisionTowerRunner(tower, config=GraphRuntimeConfig(backend="auto", use_accelerator_graph=True))
tokens = runner.encode(tp.randn(1, 3, 4, 224, 224))
runner.sleep(offload_weights=True)
runner.wake()
runner.close()
```

## `tensorplay.ops.mega` (Layer 0 Canonical Primitives)

Hardware backends register native fused implementations once via
`register_mega_op(op_name, backend, fn)` and upper runtimes dispatch via
`tensorplay.ops.mega.<op>` (or `tp.ops.mega.<op>`):

| Primitive | Role |
| --- | --- |
| `paged_attention` | Paged KV-cache decode/prefill attention |
| `varlen_flash_attn` | Packed variable-length attention (`cu_seqlens`) |
| `rms_norm` | Root-mean-square layer normalization |
| `fused_rope` | Rotary position embedding (half-rotate and interleaved) |
| `swiglu` | Fused SiLU-gated linear unit (2-tensor or chunked 1-tensor) |
| `grouped_mm` | Ragged MoE grouped matrix multiplication |
| `w4a16_mm` | Packed 4-bit weight × 16-bit activation matmul |
| `fp8_mm` | Scaled FP8 matrix multiplication |
| `fused_ce` | Fused linear-head + cross-entropy loss |
| `fused_adamw` | Fused multi-tensor AdamW optimizer step |
| `deform_conv2d` | Deformable 2-D convolution |
| `pinned_host_alloc` | Native zero-dependency page-locked CPU buffer allocation |
| `dequantize_nf4` / `quantize_nf4` | Packed NormalFloat4 double-quantization primitives |
