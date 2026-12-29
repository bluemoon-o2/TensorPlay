# tensorplay.vision

`tensorplay.vision` is TensorPlay's built-in computer-vision toolkit, covering
classification, segmentation, video, optical flow, native CUDA vision ops,
declarative Hub v2 TOML weight manifests, and in-process compiled serving via
{mod}`tensorplay.serve`.

## Top-Level Functions

- `to_tensor`, `from_image`, `from_file` — tensor/image conversion
- `make_grid`, `save_image` — visualization helpers
- `set_backend`, `get_backend` — image backend selection (PIL)
- `serve_model`, `serve_vision_tower` — wrap any CNN, ConvNeXt, Swin, or ViT
  backbone directly in :class:`tensorplay.serve.GraphRuntime` or
  :class:`tensorplay.serve.VisionTowerRunner`

## Declarative Hub v2 TOML Weight Manifests

All **139** pretrained weight entries across 25 model families are declared as
pure data in `tensorplay/vision/models/weights_manifest.toml` using
`vision://<artifact_id>` URIs (zero hardcoded remote `.pth` URLs, zero code
execution on load).

- **Environment overrides**:
  - `TENSORPLAY_VISION_MANIFEST`: point to a custom or air-gapped TOML manifest.
  - `TENSORPLAY_VISION_MIRROR`: override the base fetch URI (supports `https://`,
    `mega://`, or local `file://` `.safetensors` directories).
- **Offline-first defaults**: task builders such as segmentation models default
  to `weights=None` and `weights_backbone=None` so constructing random-init
  models never triggers implicit network downloads.
- **Manifest helpers** (`tensorplay.vision.models`):
  `load_vision_manifest()`, `get_weight_artifact()`, `resolve_weight_uri()`,
  `list_weight_artifacts()`, `clear_manifest_cache()`.

## Serving CNN / Swin / ViT with `GraphRuntime`

```python
import tensorplay as tp
from tensorplay.vision import serve_model

rt = serve_model("swin_t", backend="auto", num_classes=1000)
logits = rt(tp.randn(1, 3, 224, 224))
rt.sleep(offload_weights=True)  # release device memory when idle
rt.wake()
rt.close()
```

## Submodules

- {mod}`tensorplay.vision.models` — 17+ backbone families (`ResNet`,
  `ConvNeXt`, `Swin` v1/v2, `ViT`, `MaxViT`, `EfficientNet`, `MobileNet` v2/v3,
  `RegNet`, `DenseNet`, `VGG`, `AlexNet`, `ShuffleNetV2`, `SqueezeNet`,
  `MNASNet`, `GoogLeNet`, `Inception`) plus `segmentation` (`FCN`, `DeepLabV3`,
  `LRASPP`), `video` (`Swin3D`, `MViT`, `R3D`, `MC3`, `R(2+1)D`, `S3D`), and
  `optical_flow` (`RAFT`).
- {mod}`tensorplay.vision.datasets` — 40+ dataset classes (`MNIST`,
  `CIFAR10`/`CIFAR100`, `ImageFolder`, `DatasetFolder`, `UCF101`, ...).
- {mod}`tensorplay.vision.transforms` — composable image/video transforms
  (`Compose`, `ToTensor`, `Normalize`, `Resize`, `CenterCrop`, `RandomCrop`,
  `RandomHorizontalFlip`, ...).
- {mod}`tensorplay.vision.io` — image/video reading and writing backends.
- {mod}`tensorplay.vision.ops` — vision operators (`deform_conv2d`,
  `roi_align`, `roi_pool`, `ps_roi_align`, `ps_roi_pool`, `nms`, `box_iou`),
  with native CUDA `float32`, `float16`, and `bfloat16` kernels (`deform_conv2d`
  is also exposed through `tensorplay.ops.mega.deform_conv2d`).
- {mod}`tensorplay.vision.utils` — shared visualization and tensor utilities.
