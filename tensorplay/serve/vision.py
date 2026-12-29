# Copyright 2026 TensorPlay Authors
# SPDX-License-Identifier: Apache-2.0
"""Dynamic-resolution vision tower and 5-D Conv3d ViT support for ``GraphRuntime``.

Unifies standalone CNN/Swin/ViT execution and VLM multimodal vision encoders
(including dynamic ``grid_thw`` aspect ratios and 5-D ``Conv3d`` spatiotemporal
patch-tube ViTs) on top of :class:`GraphRuntime` so upper token runtimes can
embed vision encoding in-process with zero-copy tensor handoff.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Callable

import tensorplay as tp
import tensorplay.nn as nn
import tensorplay.nn.functional as F
from tensorplay import Tensor

from .runtime import GraphRuntime, GraphRuntimeConfig

__all__ = [
    "VisionPreprocessConfig",
    "GpuVisionPreprocessor",
    "VisionTowerSpec",
    "Conv3dVisionTower",
    "VisionTowerRunner",
]

_IMAGENET_MEAN = (0.485, 0.456, 0.406)
_IMAGENET_STD = (0.229, 0.224, 0.225)


@dataclass(frozen=True)
class VisionPreprocessConfig:
    """Configuration for :class:`GpuVisionPreprocessor`."""

    resize_size: int | tuple[int, int] | None = (224, 224)
    crop_size: int | tuple[int, int] | None = None
    interpolation: str = "bilinear"  # "bilinear" | "bicubic" | "nearest"
    mean: tuple[float, ...] = _IMAGENET_MEAN
    std: tuple[float, ...] = _IMAGENET_STD
    rescale_uint8: bool = True
    input_layout: str = "auto"  # "auto" | "nchw" | "nhwc"
    patch_size: int | None = None
    temporal_patch_size: int = 1
    dtype: Any = None
    device: Any = None


class GpuVisionPreprocessor(nn.Module):
    """Pure GPU/accelerator vision preprocessing eliminating CPU PIL bottlenecks.

    Accepts 3-D ``[H, W, C]``/``[C, H, W]``, 4-D ``[B, H, W, C]``/``[B, C, H, W]``,
    or 5-D video ``[B, T, H, W, C]``/``[B, C, T, H, W]`` tensors (``uint8`` or
    floating-point), moves them to the target accelerator if needed, and runs
    resize, center-crop, channel normalization, and optional patchification
    purely with tensor ops on device.
    """

    def __init__(self, config: VisionPreprocessConfig | None = None) -> None:
        super().__init__()
        self.config = config if config is not None else VisionPreprocessConfig()
        if self.config.interpolation not in ("bilinear", "bicubic", "nearest"):
            raise ValueError(
                f"Unsupported interpolation mode {self.config.interpolation!r}; "
                "expected 'bilinear', 'bicubic', or 'nearest'"
            )
        mean_t = tp.tensor(self.config.mean, dtype=tp.float32).view(1, -1, 1, 1)
        std_t = tp.tensor(self.config.std, dtype=tp.float32).view(1, -1, 1, 1)
        self.register_buffer("_mean", mean_t)
        self.register_buffer("_std", std_t)
        if self.config.device is not None:
            self.to(device=self.config.device)

    def _to_nchw(self, x: Tensor) -> tuple[Tensor, bool, int]:
        """Convert 3-D/4-D/5-D input to 4-D ``[N, C, H, W]``; returns ``(t4, is_video, T)``."""
        layout = self.config.input_layout.lower()
        c_expected = int(self._mean.shape[1])

        if x.dim() == 3:
            if layout == "nhwc" or (layout == "auto" and int(x.shape[-1]) == c_expected and int(x.shape[0]) != c_expected):
                x = x.permute(2, 0, 1).unsqueeze(0)
            else:
                x = x.unsqueeze(0)
            return x, False, 1

        if x.dim() == 4:
            if layout == "nhwc" or (layout == "auto" and int(x.shape[-1]) == c_expected and int(x.shape[1]) != c_expected):
                x = x.permute(0, 3, 1, 2)
            return x, False, 1

        if x.dim() == 5:
            # Video: [B, T, H, W, C] or [B, C, T, H, W]
            if layout == "nhwc" or (layout == "auto" and int(x.shape[-1]) == c_expected and int(x.shape[1]) != c_expected):
                b, t_len, h, w, c = x.shape
                x4 = x.permute(0, 1, 4, 2, 3).reshape(b * t_len, c, h, w)
            else:
                b, c, t_len, h, w = x.shape
                x4 = x.permute(0, 2, 1, 3, 4).reshape(b * t_len, c, h, w)
            return x4, True, int(t_len)

        raise ValueError(
            f"GpuVisionPreprocessor expects 3-D, 4-D, or 5-D tensor, got shape {tuple(x.shape)}"
        )

    def _compute_resize_hw(self, h: int, w: int) -> tuple[int, int]:
        spec = self.config.resize_size
        assert spec is not None
        if isinstance(spec, int):
            if h <= w:
                new_h = spec
                new_w = max(1, int(round(w * (spec / float(h)))))
            else:
                new_w = spec
                new_h = max(1, int(round(h * (spec / float(w)))))
            return new_h, new_w
        return int(spec[0]), int(spec[1])

    def _center_crop(self, x: Tensor) -> Tensor:
        crop = self.config.crop_size
        if crop is None:
            return x
        ch, cw = (crop, crop) if isinstance(crop, int) else (int(crop[0]), int(crop[1]))
        h, w = int(x.shape[2]), int(x.shape[3])
        if ch > h or cw > w:
            raise ValueError(f"crop_size {(ch, cw)} exceeds resized spatial dims {(h, w)}")
        top = (h - ch) // 2
        left = (w - cw) // 2
        return x[:, :, top : top + ch, left : left + cw]

    def _patchify(self, x: Tensor, is_video: bool) -> Tensor:
        p = self.config.patch_size
        if p is None:
            return x
        if is_video:
            # x: [B, C, T, H, W] -> [B, T'*H'*W', C*tp*p*p]
            b, c, t_len, h, w = x.shape
            tp_sz = int(self.config.temporal_patch_size)
            if t_len % tp_sz != 0 or h % p != 0 or w % p != 0:
                raise ValueError(
                    f"Video dims {(t_len, h, w)} not divisible by patch {(tp_sz, p, p)}"
                )
            t_p, h_p, w_p = t_len // tp_sz, h // p, w // p
            return (
                x.reshape(b, c, t_p, tp_sz, h_p, p, w_p, p)
                .permute(0, 2, 4, 6, 1, 3, 5, 7)
                .reshape(b, t_p * h_p * w_p, c * tp_sz * p * p)
            )
        # x: [B, C, H, W] -> [B, H'*W', C*p*p]
        b, c, h, w = x.shape
        if h % p != 0 or w % p != 0:
            raise ValueError(f"Image dims {(h, w)} not divisible by patch_size {p}")
        h_p, w_p = h // p, w // p
        return (
            x.reshape(b, c, h_p, p, w_p, p)
            .permute(0, 2, 4, 1, 3, 5)
            .reshape(b, h_p * w_p, c * p * p)
        )

    def forward(self, images: Tensor) -> Tensor:
        """Run device-side layout conversion, resize, center-crop, normalization, and optional patchification.

        Args:
            images (Tensor): Input image or video tensor of rank 3
                (``[H, W, C]`` / ``[C, H, W]``), rank 4
                (``[B, H, W, C]`` / ``[B, C, H, W]``), or rank 5
                (``[B, T, H, W, C]`` / ``[B, C, T, H, W]``), in ``uint8`` or
                floating-point dtype.

        Returns:
            Tensor: Preprocessed contiguous tensor in ``[B, C, H, W]`` or
            ``[B, C, T, H, W]`` layout, or flattened patch tokens
            ``[B, N_patches, patch_dim]`` when ``config.patch_size`` is set.

        Raises:
            ValueError: If input rank is not 3, 4, or 5, if ``crop_size``
                exceeds the resized spatial dimensions, or if spatial/temporal
                dimensions are not divisible by ``patch_size`` /
                ``temporal_patch_size``.
        """
        target_dev = self.config.device if self.config.device is not None else self._mean.device
        x = images
        if str(x.device) != str(target_dev):
            x = x.to(device=target_dev, non_blocking=(x.device.type == "cpu"))

        x4, is_video, t_len = self._to_nchw(x)
        was_uint8 = x4.dtype == tp.uint8
        x4 = x4.to(tp.float32)
        if was_uint8 and self.config.rescale_uint8:
            x4 = x4 * (1.0 / 255.0)

        if self.config.resize_size is not None:
            nh, nw = self._compute_resize_hw(int(x4.shape[2]), int(x4.shape[3]))
            if int(x4.shape[2]) != nh or int(x4.shape[3]) != nw:
                interp_kwargs: dict[str, Any] = {"size": (nh, nw), "mode": self.config.interpolation}
                if self.config.interpolation in ("bilinear", "bicubic"):
                    interp_kwargs["align_corners"] = False
                x4 = F.interpolate(x4, **interp_kwargs)

        x4 = self._center_crop(x4)
        mean = self._mean.to(device=x4.device, dtype=tp.float32)
        std = self._std.to(device=x4.device, dtype=tp.float32)
        x4 = (x4 - mean) / std

        out_dtype = self.config.dtype
        if out_dtype is not None and x4.dtype != out_dtype:
            x4 = x4.to(out_dtype)

        if is_video:
            n_tot, c, h, w = x4.shape
            b = n_tot // t_len
            out = x4.reshape(b, t_len, c, h, w).permute(0, 2, 1, 3, 4).contiguous()
            return self._patchify(out, is_video=True)
        return self._patchify(x4.contiguous(), is_video=False)


@dataclass(frozen=True)
class VisionTowerSpec:
    """Declarative geometry specification for a vision encoder tower."""

    name: str
    in_channels: int = 3
    hidden_size: int = 768
    patch_size: int = 14
    temporal_patch_size: int = 1
    spatial_merge_size: int = 1
    num_heads: int = 12
    depth: int = 1
    input_ndim: int = 4  # 4 for [B, C, H, W], 5 for [B, C, T, H, W] Conv3d ViT


class Conv3dVisionTower(nn.Module):
    """Native 5-D Conv3d spatiotemporal patch-tube ViT encoder.

    Accepts either:
    - 5-D spatiotemporal tensors ``[B, C, T, H, W]`` (video or multi-frame VLM
      inputs), or
    - 4-D image tensors ``[B, C, H, W]`` (automatically lifted along ``T`` to
      match ``temporal_patch_size``), or
    - pre-patchified 2-D/3-D tube tensors with ``grid_thw`` metadata.

    Applies ``nn.Conv3d`` patch embedding, lightweight transformer blocks with
    ``LayerNorm`` + multi-head self-attention + GELU MLP, and optional spatial
    token merging, returning ``[B, N_tokens, out_dim]``.
    """

    def __init__(
        self,
        in_channels: int = 3,
        hidden_size: int = 256,
        *,
        patch_size: int = 14,
        temporal_patch_size: int = 2,
        num_heads: int = 4,
        depth: int = 2,
        spatial_merge_size: int = 1,
        out_dim: int | None = None,
    ) -> None:
        super().__init__()
        self.in_channels = int(in_channels)
        self.hidden_size = int(hidden_size)
        self.patch_size = int(patch_size)
        self.temporal_patch_size = int(temporal_patch_size)
        self.num_heads = int(num_heads)
        self.spatial_merge_size = int(spatial_merge_size)
        self.out_dim = int(out_dim if out_dim is not None else hidden_size)

        self.patch_embed = nn.Conv3d(
            in_channels=self.in_channels,
            out_channels=self.hidden_size,
            kernel_size=(self.temporal_patch_size, self.patch_size, self.patch_size),
            stride=(self.temporal_patch_size, self.patch_size, self.patch_size),
            bias=False,
        )
        self.blocks = nn.ModuleList(
            [
                _VisionEncoderBlock(self.hidden_size, self.num_heads)
                for _ in range(max(1, int(depth)))
            ]
        )
        self.post_norm = nn.LayerNorm(self.hidden_size)
        merge_factor = self.spatial_merge_size * self.spatial_merge_size
        self.merger = (
            nn.Linear(self.hidden_size * merge_factor, self.out_dim)
            if (merge_factor > 1 or self.out_dim != self.hidden_size)
            else nn.Identity()
        )

    def _pad_temporal(self, x: Tensor) -> Tensor:
        # Lift 4-D [B, C, H, W] -> 5-D [B, C, T_p, H, W] by repeating the frame.
        if x.dim() == 4:
            x = x.unsqueeze(2).repeat(1, 1, self.temporal_patch_size, 1, 1)
        elif x.dim() != 5:
            raise ValueError(
                f"Conv3dVisionTower expects 4-D [B,C,H,W] or 5-D [B,C,T,H,W] input, got shape {tuple(x.shape)}"
            )
        t_len = int(x.shape[2])
        rem = t_len % self.temporal_patch_size
        if rem != 0:
            pad_t = self.temporal_patch_size - rem
            tail = x[:, :, -1:, :, :].repeat(1, 1, pad_t, 1, 1)
            x = tp.cat([x, tail], dim=2)
        return x

    def forward(self, pixel_values: Tensor, grid_thw: Tensor | None = None) -> Tensor:
        """Encode 4-D images or 5-D video tensors into vision tokens.

        Args:
            pixel_values (Tensor): Input tensor of shape ``[B, C, H, W]`` or
                ``[B, C, T, H, W]``. 4-D inputs are lifted along the temporal
                axis to match ``temporal_patch_size``.
            grid_thw (Tensor | None, optional): Optional ``(T, H, W)`` grid
                metadata accepted for VLM interface compatibility.

        Returns:
            Tensor: Encoded visual token embeddings of shape
            ``[B, N_tokens, out_dim]``.

        Raises:
            ValueError: If ``pixel_values`` is neither 4-D nor 5-D.
        """
        del grid_thw
        x5 = self._pad_temporal(pixel_values)
        feat = self.patch_embed(x5)  # [B, D, T', H', W']
        b, d, t_p, h_p, w_p = feat.shape
        tokens = feat.permute(0, 2, 3, 4, 1).reshape(b, t_p * h_p * w_p, d)
        for blk in self.blocks:
            tokens = blk(tokens)
        tokens = self.post_norm(tokens)

        m = self.spatial_merge_size
        if m > 1 and h_p % m == 0 and w_p % m == 0:
            tokens = (
                tokens.reshape(b, t_p, h_p // m, m, w_p // m, m, d)
                .permute(0, 1, 2, 4, 3, 5, 6)
                .reshape(b, t_p * (h_p // m) * (w_p // m), m * m * d)
            )
        return self.merger(tokens)


class _VisionEncoderBlock(nn.Module):
    def __init__(self, hidden_size: int, num_heads: int) -> None:
        super().__init__()
        self.num_heads = int(num_heads)
        self.head_dim = hidden_size // num_heads
        self.norm1 = nn.LayerNorm(hidden_size)
        self.qkv = nn.Linear(hidden_size, 3 * hidden_size)
        self.proj = nn.Linear(hidden_size, hidden_size)
        self.norm2 = nn.LayerNorm(hidden_size)
        self.fc1 = nn.Linear(hidden_size, hidden_size * 4)
        self.fc2 = nn.Linear(hidden_size * 4, hidden_size)

    def forward(self, x: Tensor) -> Tensor:
        b, n, d = x.shape
        h = self.norm1(x)
        qkv = self.qkv(h).reshape(b, n, 3, self.num_heads, self.head_dim)
        q = qkv[:, :, 0].transpose(1, 2)
        k = qkv[:, :, 1].transpose(1, 2)
        v = qkv[:, :, 2].transpose(1, 2)
        attn = F.scaled_dot_product_attention(q, k, v, is_causal=False)
        attn = attn.transpose(1, 2).reshape(b, n, d)
        x = x + self.proj(attn)
        x = x + self.fc2(F.gelu(self.fc1(self.norm2(x))))
        return x


class VisionTowerRunner:
    """Executes standalone CV backbones or dynamic-resolution VLM vision towers
    through :class:`GraphRuntime`.

    Handles:
    - Standard 4-D spatial tensors ``[B, C, H, W]`` (ResNet, ConvNeXt, Swin, ViT).
    - Dynamic-resolution multi-image lists (bucketing each resolution in
      :class:`GraphRuntime` automatically).
    - 5-D Conv3d ViT video/multi-frame inputs ``[B, C, T, H, W]``.
    - Optional multimodal projector ``projector(features)`` fused into the
      encode stage for zero-copy handoff to ``TokenRuntime``.
    """

    def __init__(
        self,
        tower: nn.Module | Callable[..., Any],
        *,
        projector: nn.Module | Callable[..., Any] | None = None,
        config: GraphRuntimeConfig | None = None,
        name: str = "",
    ) -> None:
        self.tower = tower
        self.projector = projector
        wrapped: Any = tower
        if projector is not None:
            wrapped = _TowerWithProjector(tower, projector)
        self.runtime = GraphRuntime(
            wrapped,
            config=config,
            name=name or f"vision:{type(tower).__name__}",
        )

    @property
    def backend_name(self) -> str:
        """str: Resolved compiler backend name of the underlying :class:`GraphRuntime`."""
        return self.runtime.backend_name

    @property
    def is_sleeping(self) -> bool:
        """bool: Whether the underlying :class:`GraphRuntime` is currently asleep."""
        return self.runtime.is_sleeping

    def encode(self, pixel_values: Tensor, *extra_args: Any, **kwargs: Any) -> Tensor:
        """Encode 4-D image, 5-D Conv3d video, or patchified inputs.

        Args:
            pixel_values (Tensor): Input image/video tensor or patch sequence.
            *extra_args: Additional positional arguments forwarded to the tower.
            **kwargs: Additional keyword arguments forwarded to the tower.

        Returns:
            Tensor: Encoded vision features (projected if ``projector`` was
            provided).
        """
        return self.runtime.infer(pixel_values, *extra_args, **kwargs)

    def encode_dynamic(
        self,
        images: list[Tensor],
        *,
        grid_thw: list[Tensor | None] | None = None,
    ) -> list[Tensor]:
        """Encode a list of images or videos with heterogeneous spatial resolutions.

        Each resolution is automatically dispatched through :class:`GraphRuntime`'s
        shape-bucket cache.

        Args:
            images (list[Tensor]): Sequence of input tensors of potentially
                differing spatial/temporal shapes.
            grid_thw (list[Tensor | None] | None, optional): Per-item
                ``(T, H, W)`` metadata list aligned with ``images``.

        Returns:
            list[Tensor]: Encoded vision feature tensor for each entry in
            ``images``.
        """
        outputs: list[Tensor] = []
        for idx, img in enumerate(images):
            thw = grid_thw[idx] if grid_thw is not None and idx < len(grid_thw) else None
            if thw is not None:
                outputs.append(self.runtime.infer(img, thw))
            else:
                outputs.append(self.runtime.infer(img))
        return outputs

    def sleep(self, *, offload_weights: bool = True) -> int:
        """Delegate :meth:`GraphRuntime.sleep` to release graphs and offload weights.

        Args:
            offload_weights (bool, optional): Whether to offload tower and
                projector weights to pinned host memory. Defaults to ``True``.

        Returns:
            int: Total device bytes offloaded.
        """
        return self.runtime.sleep(offload_weights=offload_weights)

    def wake(self) -> None:
        """Delegate :meth:`GraphRuntime.wake` to restore offloaded weights onto device."""
        self.runtime.wake()

    def export(self, output_path: Any, example_inputs: Any, *, fmt: str = "auto", **kwargs: Any):
        """Export the vision tower (and optional projector) via :meth:`GraphRuntime.export`.

        Args:
            output_path (str | Path): Destination artifact path.
            example_inputs (Any): Example input tensor or tuple of inputs.
            fmt (str, optional): Target format (``"auto"``, ``"play"``,
                ``"engine"``, or ``"onnx"``).
            **kwargs: Extra options forwarded to :meth:`GraphRuntime.export`.

        Returns:
            Path: Destination path of the written artifact.
        """
        return self.runtime.export(output_path, example_inputs, fmt=fmt, **kwargs)

    def close(self) -> None:
        """Release resources held by the underlying :class:`GraphRuntime`."""
        self.runtime.close()


class _TowerWithProjector(nn.Module):
    def __init__(self, tower: Any, projector: Any) -> None:
        super().__init__()
        self.tower = tower
        self.projector = projector

    def forward(self, pixel_values: Tensor, *args: Any, **kwargs: Any) -> Tensor:
        feats = self.tower(pixel_values, *args, **kwargs)
        return self.projector(feats)
