# Copyright 2026 TensorPlay Authors
# SPDX-License-Identifier: Apache-2.0
"""``GraphRuntime`` integration helpers for ``tensorplay.vision`` backbones."""

from __future__ import annotations

from typing import Any, Callable

import tensorplay.nn as nn
from tensorplay.serve import (
    GraphRuntime,
    GraphRuntimeConfig,
    VisionTowerRunner,
)

from ._api import get_model

__all__ = ["serve_model", "serve_vision_tower"]


def serve_model(
    name_or_module: str | nn.Module | Callable[..., Any],
    *,
    weights: Any = None,
    backend: str = "auto",
    backend_preference: tuple[str, ...] | None = None,
    device: Any = None,
    dtype: Any = None,
    use_accelerator_graph: bool = False,
    max_cached_buckets: int = 32,
    dynamic: bool = False,
    max_batch_size: int = 16,
    max_wait_ms: float = 2.0,
    compile_options: dict[str, Any] | None = None,
    **model_kwargs: Any,
) -> GraphRuntime:
    """Wrap a ``tensorplay.vision`` model (by name or module) in :class:`GraphRuntime`.

    Examples::

        rt = tp.vision.serve_model("resnet50", backend="auto")
        rt = tp.vision.serve_model("swin_t", backend="auto")
        rt = tp.vision.serve_model("convnext_tiny", backend="auto")
        rt = tp.vision.serve_model("vit_b_16", backend="auto")
    """
    if isinstance(name_or_module, str):
        model_name = name_or_module
        module = get_model(name_or_module, weights=weights, **model_kwargs)
    else:
        module = name_or_module
        model_name = type(module).__name__

    cfg = GraphRuntimeConfig(
        backend=backend,
        backend_preference=backend_preference,
        device=device,
        dtype=dtype,
        use_accelerator_graph=use_accelerator_graph,
        max_cached_buckets=max_cached_buckets,
        dynamic=dynamic,
        max_batch_size=max_batch_size,
        max_wait_ms=max_wait_ms,
        compile_options=dict(compile_options) if compile_options else {},
    )
    return GraphRuntime(module, config=cfg, name=model_name)


def serve_vision_tower(
    name_or_module: str | nn.Module | Callable[..., Any],
    *,
    projector: nn.Module | Callable[..., Any] | None = None,
    weights: Any = None,
    backend: str = "auto",
    device: Any = None,
    dtype: Any = None,
    use_accelerator_graph: bool = False,
    max_cached_buckets: int = 32,
    **model_kwargs: Any,
) -> VisionTowerRunner:
    """Wrap a vision backbone (with optional multimodal projector) in :class:`VisionTowerRunner`."""
    if isinstance(name_or_module, str):
        model_name = name_or_module
        module = get_model(name_or_module, weights=weights, **model_kwargs)
    else:
        module = name_or_module
        model_name = type(module).__name__

    cfg = GraphRuntimeConfig(
        backend=backend,
        device=device,
        dtype=dtype,
        use_accelerator_graph=use_accelerator_graph,
        max_cached_buckets=max_cached_buckets,
    )
    return VisionTowerRunner(module, projector=projector, config=cfg, name=model_name)
