# Copyright 2026 TensorPlay Authors
# SPDX-License-Identifier: Apache-2.0
"""Tests for ``GpuVisionPreprocessor`` and ``GraphEnsemble`` (CPU + CUDA)."""

from __future__ import annotations

import gc

import pytest

import tensorplay as tp
import tensorplay.nn as nn
from tensorplay.serve import (
    Conv3dVisionTower,
    EnsembleNode,
    GpuVisionPreprocessor,
    GraphEnsemble,
    GraphRuntime,
    GraphRuntimeConfig,
    VisionPreprocessConfig,
    VisionTowerRunner,
)


def test_gpu_vision_preprocessor_cpu_nhwc_nchw_crop_patchify():
    pre = GpuVisionPreprocessor(
        VisionPreprocessConfig(
            resize_size=(64, 64),
            crop_size=(32, 32),
            interpolation="bilinear",
            mean=(0.5, 0.5, 0.5),
            std=(0.5, 0.5, 0.5),
            device="cpu",
        )
    )
    # 4-D NHWC uint8 input (all 255 -> 1.0 -> normalized (1.0 - 0.5) / 0.5 = 1.0)
    nhwc = tp.full((2, 80, 96, 3), 255, dtype=tp.uint8)
    out = pre(nhwc)
    assert tuple(out.shape) == (2, 3, 32, 32)
    assert out.dtype == tp.float32
    assert tp.allclose(out, tp.ones_like(out), atol=1e-4)

    # 3-D single image HWC -> batched [1, 3, 32, 32]
    single = tp.zeros((48, 48, 3), dtype=tp.uint8)
    out_single = pre(single)
    assert tuple(out_single.shape) == (1, 3, 32, 32)
    assert tp.allclose(out_single, tp.full_like(out_single, -1.0), atol=1e-4)

    # Patchify mode: 32x32 with patch_size=8 -> 16 patches of 3*8*8=192
    pre_patch = GpuVisionPreprocessor(
        VisionPreprocessConfig(
            resize_size=(32, 32),
            patch_size=8,
            device="cpu",
        )
    )
    patches = pre_patch(tp.randint(0, 255, (2, 40, 40, 3), dtype=tp.uint8))
    assert tuple(patches.shape) == (2, 16, 192)

    # 5-D video [B=1, T=4, H=40, W=40, C=3] -> [1, 3, 4, 32, 32]
    pre_vid = GpuVisionPreprocessor(
        VisionPreprocessConfig(resize_size=(32, 32), device="cpu")
    )
    vid = tp.randint(0, 255, (1, 4, 40, 40, 3), dtype=tp.uint8)
    vid_out = pre_vid(vid)
    assert tuple(vid_out.shape) == (1, 3, 4, 32, 32)


def test_graph_ensemble_sequential_branching_cycle_and_sleep_wake():
    pre = GpuVisionPreprocessor(
        VisionPreprocessConfig(resize_size=(32, 32), device="cpu")
    )
    tower = Conv3dVisionTower(
        in_channels=3,
        hidden_size=24,
        patch_size=8,
        temporal_patch_size=2,
        num_heads=4,
        depth=1,
        spatial_merge_size=2,
        out_dim=32,
    )
    enc = VisionTowerRunner(
        tower,
        config=GraphRuntimeConfig(backend="eager", device="cpu"),
        name="vision_enc",
    )
    head = GraphRuntime(
        nn.Linear(32, 16),
        GraphRuntimeConfig(backend="eager", device="cpu"),
        name="proj_head",
    )

    # 1. Sequential pipeline: Preprocessor -> Conv3dVisionTower -> Projector
    seq = GraphEnsemble.sequential(
        [("pre", pre), ("enc", enc), ("head", head)],
        input_name="raw_video",
        name="vlm_vision_pipeline",
    )
    assert seq.execution_order == ("pre", "enc", "head")
    raw_vid = tp.randint(0, 255, (1, 4, 48, 48, 3), dtype=tp.uint8)
    out1 = seq(raw_vid)
    assert tuple(out1.shape) == (1, 8, 16)
    assert seq.stats.executions == 1
    assert set(seq.stats.stage_last_ms.keys()) == {"pre", "enc", "head"}

    # Unified sleep / wake across all managed runtime stages
    freed = seq.sleep(offload_weights=True)
    assert freed > 0
    assert seq.is_sleeping is True
    assert enc.is_sleeping is True
    assert head.is_sleeping is True
    with pytest.raises(RuntimeError, match="sleeping"):
        seq(raw_vid)

    seq.wake()
    assert seq.is_sleeping is False
    out2 = seq(raw_vid)
    assert tp.allclose(out1, out2, atol=1e-5)

    # 2. Branching & merging DAG: pre -> (branch_a, branch_b) -> merge
    dag = GraphEnsemble(
        [
            EnsembleNode("pre", pre, inputs=("img",)),
            EnsembleNode("mean_pool", lambda x: x.mean(dim=(2, 3)), inputs=("pre",)),
            EnsembleNode("max_pool", lambda x: x.amax(dim=(2, 3)), inputs=("pre",)),
            EnsembleNode("merge", lambda a, b: tp.cat([a, b], dim=-1), inputs=("mean_pool", "max_pool")),
        ],
        outputs=("merge",),
        name="branch_dag",
    )
    merged = dag({"img": tp.randint(0, 255, (2, 48, 48, 3), dtype=tp.uint8)})
    assert tuple(merged.shape) == (2, 6)

    # 3. Cycle rejection
    with pytest.raises(ValueError, match="Cycle"):
        GraphEnsemble(
            [
                EnsembleNode("a", lambda x: x, inputs=("b",)),
                EnsembleNode("b", lambda x: x, inputs=("a",)),
            ]
        )
    seq.close()


def test_gpu_vision_preprocessor_and_ensemble_cuda_zero_copy():
    if not tp.cuda.is_available():
        pytest.skip("CUDA not available")

    pre = GpuVisionPreprocessor(
        VisionPreprocessConfig(
            resize_size=(224, 224),
            interpolation="bicubic",
            dtype=tp.float16,
            device="cuda",
        )
    )
    recorded_devices = []

    class _CheckStage(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.conv = nn.Conv2d(3, 8, kernel_size=4, stride=4)

        def forward(self, x: tp.Tensor) -> tp.Tensor:
            recorded_devices.append((x.device.type, x.dtype))
            return self.conv(x).mean(dim=(2, 3))

    enc_rt = GraphRuntime(
        _CheckStage(),
        GraphRuntimeConfig(backend="eager", device="cuda", dtype=tp.float16),
        name="cuda_enc",
    )
    ens = GraphEnsemble.sequential(
        [("pre", pre), ("enc", enc_rt)],
        input_name="raw_images",
        name="cuda_cv_ensemble",
    )
    imgs_gpu = tp.randint(0, 255, (4, 384, 384, 3), dtype=tp.uint8, device="cuda")
    out = ens(imgs_gpu)
    assert out.device.type == "cuda"
    assert tuple(out.shape) == (4, 8)
    assert recorded_devices == [("cuda", tp.float16)]

    freed = ens.sleep(offload_weights=True)
    assert freed > 0
    ens.wake()
    out2 = ens(imgs_gpu)
    assert tp.allclose(out, out2, atol=1e-3)
    ens.close()
    del imgs_gpu, out, out2
    gc.collect()
    tp.cuda.empty_cache()
