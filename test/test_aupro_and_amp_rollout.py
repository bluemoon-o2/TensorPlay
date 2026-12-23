"""Tests for AUPRO metric, vision create_feature_extractor, and no_grad autocast memory."""

from __future__ import annotations

import gc

import numpy as np
import pytest
import tensorplay as tp
from tensorplay.graph import create_feature_extractor
from tensorplay.metrics import AUPRO, AreaUnderPerRegionOverlap
from tensorplay.metrics.functional.image.aupro import (
    _label_8conn_fallback,
    area_under_per_region_overlap,
    connected_component_labels,
)
from tensorplay.vision.models import wide_resnet50_2


def test_aupro_perfect_and_random_and_class_accumulation() -> None:
    masks = tp.zeros((2, 16, 16), dtype=tp.uint8)
    masks[0, 2:6, 2:6] = 1
    masks[1, 10:14, 10:14] = 1
    perfect_maps = masks.float() * 10.0

    score = float(area_under_per_region_overlap(perfect_maps, masks, fpr_limit=0.3).item())
    assert score > 0.99

    # Stateful metric accumulation across batches matches functional result
    metric = AUPRO(fpr_limit=0.3)
    assert isinstance(metric, AreaUnderPerRegionOverlap)
    metric.update(perfect_maps[:1], masks[:1])
    metric.update(perfect_maps[1:], masks[1:])
    assert abs(float(metric.compute().item()) - score) < 1e-6

    # Pure-Python 8-connected labeling fallback agrees with connected_component_labels
    arr = masks[0].numpy().astype(bool)
    lab_fb, cnt_fb = _label_8conn_fallback(arr)
    lab_ref = connected_component_labels(masks[:1])[0].numpy()
    assert cnt_fb == 1
    assert np.array_equal(lab_fb > 0, lab_ref > 0)


def test_wide_resnet50_2_create_feature_extractor() -> None:
    net = wide_resnet50_2(weights=None).eval()
    extractor = create_feature_extractor(net, return_nodes={"layer2": "l2", "layer3": "l3"}).eval()
    with tp.no_grad():
        l2, l3 = extractor(tp.randn(1, 3, 64, 64))
    assert tuple(l2.shape) == (1, 512, 8, 8)
    assert tuple(l3.shape) == (1, 1024, 4, 4)


@pytest.mark.skipif(not tp.cuda.is_available(), reason="CUDA required")
def test_no_grad_autocast_does_not_leak_transient_activations() -> None:
    """Regression test: repeated bf16 autocast calls under no_grad keep flat VRAM."""

    net = tp.nn.Sequential(
        tp.nn.GroupNorm(8, 64),
        tp.nn.SiLU(),
        tp.nn.Conv2d(64, 64, 3, padding=1),
    ).cuda().eval()
    x = tp.randn(16, 64, 32, 32, device="cuda")

    with tp.no_grad(), tp.autocast("cuda", dtype=tp.bfloat16):
        _ = net(x)
    tp.cuda.synchronize()
    gc.collect()

    allocs = []
    with tp.no_grad(), tp.autocast("cuda", dtype=tp.bfloat16):
        cur = x
        for _ in range(12):
            cur = net(cur)
            allocs.append(tp.cuda.memory_allocated())
    # Memory after step 1 must stay flat (no linear accumulation of dead casts)
    assert allocs[-1] <= allocs[0] + 4 * 1024 * 1024
