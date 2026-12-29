# tensorplay.vision

`tensorplay.vision` is TensorPlay's built-in computer-vision toolkit, covering
image classification, semantic segmentation, video recognition, optical flow,
SIMD/CUDA-accelerated image I/O, native CUDA vision operators, declarative
Hub v2 TOML weight manifests, and in-process compiled serving via
{mod}`tensorplay.serve`.

## Top-Level API

| Symbol | Role |
| --- | --- |
| `to_tensor` | Convert a PIL image or NumPy array into a `float32` CHW tensor in `[0, 1]`. |
| `make_grid` | Arrange a batch of image tensors into a single visualization grid. |
| `save_image` | Save a single image tensor or grid directly to disk. |
| `set_backend` / `get_backend` | Configure or query the image backend (`"PIL"`). |
| `serve_model` | Construct (or wrap) any vision backbone directly inside {class}`tensorplay.serve.GraphRuntime`. |
| `serve_vision_tower` | Wrap a vision backbone + optional multimodal projector inside {class}`tensorplay.serve.VisionTowerRunner`. |

## Native Image I/O (`tensorplay.vision.io`)

{mod}`tensorplay.vision.io` routes decoding and encoding through native C++
codec bindings (`tensorplay._C.io`) when compiled into the extension — using
SIMD-accelerated JPEG IDCT on CPU (and hardware JPEG decode on CUDA) and
decoding directly into CHW channel planes — while falling back transparently to
PIL for unsupported variants or builds without native codecs.

- **Single & file helpers**: `read_file`, `write_file`, `read_image`,
  `decode_image`, `decode_jpeg`, `decode_png`, `encode_jpeg`, `encode_png`,
  `write_jpeg`, `write_png`, and `ImageReadMode` (`UNCHANGED`, `GRAY`,
  `GRAY_ALPHA`, `RGB`, `RGB_ALPHA`).
- **Parallel batch codecs**: `decode_jpeg_batch`, `decode_png_batch`,
  `encode_jpeg_batch`, and `encode_png_batch` decode or encode lists of image
  byte tensors in parallel in input order.

```{note}
**Dtype contract**: `decode_jpeg` and `decode_png` return `uint8` CHW tensors
in `[0, 255]`, whereas `read_image` and `decode_image` return `float32` CHW
tensors scaled to `[0.0, 1.0]`.
```

## Declarative Hub v2 TOML Weight Manifests

All **139** pretrained weight artifacts across **25** model families are
declared as pure data in `tensorplay/vision/models/weights_manifest.toml`
(`schema_version = 2`) using `vision://<artifact_id>` URIs — with zero
hardcoded remote `.pth` URLs and zero code execution on load.

- **Environment overrides**:
  - `TENSORPLAY_VISION_MANIFEST`: path to a custom or air-gapped TOML manifest.
  - `TENSORPLAY_VISION_MIRROR`: override the base fetch URI (supports
    `https://`, `mega://`, or local `file://` `.safetensors` directories).
- **Offline-first defaults**: Task builders (including segmentation models)
  default to `weights=None` and `weights_backbone=None` so constructing
  untrained models never triggers implicit network downloads.
- **Manifest helpers** (`tensorplay.vision.models`):
  - `load_vision_manifest(path=None) -> dict[str, VisionWeightArtifact]`
  - `get_weight_artifact(artifact_id_or_uri, *, manifest_path=None) -> VisionWeightArtifact`
  - `resolve_weight_uri(artifact_id_or_uri, *, mirror=None, manifest_path=None) -> str`
  - `list_weight_artifacts(...)`
  - `clear_manifest_cache()` — call after modifying
    `TENSORPLAY_VISION_MANIFEST` at runtime so the LRU-cached manifest reloads.

```python
from tensorplay.vision.models import (
    get_weight_artifact,
    load_vision_manifest,
    resolve_weight_uri,
)

manifest = load_vision_manifest()
print(f"Registered vision artifacts: {len(manifest)}")

art = get_weight_artifact("vision://convnext_tiny-983f1562")
local_uri = resolve_weight_uri(art.artifact_id, mirror="file:///opt/models/vision")
print(art.model_family, art.sha256_prefix, local_uri)
```

## Serving CNN, Swin & ViT Backbones with `GraphRuntime`

`serve_model` and `serve_vision_tower` bridge `tensorplay.vision.models`
directly to {doc}`serve`, negotiating the best compiler backend
(`backend="auto"`), caching multi-shape buckets, and exposing `sleep()` /
`wake()` weight offloading:

```python
import tensorplay as tp
from tensorplay.vision import serve_model

rt = serve_model(
    "swin_t",
    weights=None,
    backend="auto",
    use_accelerator_graph=False,
    num_classes=1000,
)
logits = rt(tp.randn(1, 3, 224, 224))
rt.sleep(offload_weights=True)  # offload weights to pinned host memory when idle
rt.wake()
rt.close()
```

For multimodal vision towers paired with a projection head:

```python
import tensorplay as tp
from tensorplay.vision import serve_vision_tower

projector = tp.nn.Linear(768, 1024)
runner = serve_vision_tower(
    "vit_b_16",
    projector=projector,
    weights=None,
    backend="auto",
    num_classes=768,
)
tokens = runner.encode(tp.randn(1, 3, 224, 224))
runner.close()
```

## Submodules

- {mod}`tensorplay.vision.models` — 25 model families across four tasks:
  - **Image classification**: `ResNet`, `ConvNeXt`, `Swin` v1/v2, `ViT`,
    `MaxViT`, `EfficientNet`, `MobileNet` v2/v3, `RegNet`, `DenseNet`, `VGG`,
    `AlexNet`, `ShuffleNetV2`, `SqueezeNet`, `MNASNet`, `GoogLeNet`,
    `Inception`.
  - **Semantic segmentation** (`tensorplay.vision.models.segmentation`):
    `FCN`, `DeepLabV3`, `LRASPP`.
  - **Video recognition** (`tensorplay.vision.models.video`): `Swin3D`,
    `MViT`, `R3D`, `MC3`, `R(2+1)D`, `S3D`.
  - **Optical flow** (`tensorplay.vision.models.optical_flow`): `RAFT`.
- {mod}`tensorplay.vision.ops` — native vision operators and reusable blocks:
  - **Deformable convolution & RoI pooling**: `deform_conv2d` / `DeformConv2d`,
    `roi_align` / `RoIAlign`, `roi_pool` / `RoIPool`, `ps_roi_align` /
    `PSRoIAlign`, `ps_roi_pool` / `PSRoIPool`, `MultiScaleRoIAlign`,
    `LevelMapper` — with native CUDA `float32`, `float16`, and `bfloat16`
    kernels. `deform_conv2d` is also wired through Layer 0
    `tensorplay.ops.mega.deform_conv2d` (see {doc}`serve`).
  - **Detection boxes & IoU**: `nms`, `batched_nms`, `remove_small_boxes`,
    `clip_boxes_to_image`, `box_convert`, `box_area`, `box_iou`,
    `generalized_box_iou`, `distance_box_iou`, `complete_box_iou`, and their
    loss variants (`generalized_box_iou_loss`, `distance_box_iou_loss`,
    `complete_box_iou_loss`), plus `masks_to_boxes`.
  - **Building blocks**: `Conv2dNormActivation`, `Conv3dNormActivation`,
    `FrozenBatchNorm2d`, `MLP`, `Permute`, `SqueezeExcitation`,
    `StochasticDepth` / `stochastic_depth`.
- {mod}`tensorplay.vision.datasets` — standard vision datasets (`MNIST`,
  `CIFAR10`/`CIFAR100`, `ImageFolder`, `DatasetFolder`, `UCF101`, ...).
- {mod}`tensorplay.vision.transforms` — composable image/video transforms
  (`Compose`, `ToTensor`, `Normalize`, `Resize`, `CenterCrop`, `RandomCrop`,
  `RandomHorizontalFlip`, ...). See {doc}`guide/transforms` for examples.
- {mod}`tensorplay.vision.io` — native SIMD/CUDA and PIL image codecs.
- {mod}`tensorplay.vision.utils` — `make_grid`, `save_image`, and visualization
  helpers.

## Trade-offs, Caveats & Failure Modes

- **Manifest caching across env changes**: `load_vision_manifest()` caches the
  parsed TOML table (LRU size 8). If tests or deployment scripts modify
  `TENSORPLAY_VISION_MANIFEST` after initial load, call
  `clear_manifest_cache()` before resolving URIs.
- **CPU PIL bottleneck in VLM serving**: For high-throughput multimodal
  serving where images already reside on an accelerator or arrive as raw
  tensors, prefer {class}`tensorplay.serve.GpuVisionPreprocessor` over CPU
  PIL transforms.
- **Static vs dynamic shapes in `serve_model`**: `serve_model` defaults to
  `dynamic=False` with an LRU bucket cache (`max_cached_buckets=32`). For
  arbitrarily varying image resolutions, pass `dynamic=True` or use
  `VisionTowerRunner.encode_dynamic(...)`.

## See Also

- {doc}`serve` — `GraphRuntime`, `GpuVisionPreprocessor`, `Conv3dVisionTower`,
  and `tensorplay.ops.mega.deform_conv2d`
- {doc}`guide/transforms` — hands-on tutorial for `tensorplay.vision.transforms`
- {doc}`export` — packaging trained vision models into `.play v2` archives
