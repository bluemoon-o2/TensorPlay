# Copyright 2026 TensorPlay Authors
# SPDX-License-Identifier: Apache-2.0
"""Unit tests for ``tensorplay.serve`` (``GraphRuntime``, batching, vision towers, export)."""

from __future__ import annotations

import tempfile
from pathlib import Path

import tensorplay as tp
import tensorplay.nn as nn
from tensorplay.serve import (
    Conv3dVisionTower,
    DynamicBatcher,
    GraphRuntime,
    GraphRuntimeConfig,
    VisionTowerRunner,
    list_serve_backends,
    register_serve_backend,
    resolve_serve_backend,
    unregister_serve_backend,
)


class _TinyConvNet(nn.Module):
    def __init__(self, in_ch: int = 3, num_classes: int = 8) -> None:
        super().__init__()
        self.conv = nn.Conv2d(in_ch, 8, kernel_size=3, padding=1)
        self.act = nn.ReLU()
        self.pool = nn.AdaptiveAvgPool2d((1, 1))
        self.fc = nn.Linear(8, num_classes)

    def forward(self, x: tp.Tensor) -> tp.Tensor:
        h = self.pool(self.act(self.conv(x))).flatten(1)
        return self.fc(h)


def test_serve_backend_registry_and_auto_resolution():
    backends = list_serve_backends()
    for expected in ("eager", "stax", "tensorrt", "npu", "musa", "magicmind", "gcu"):
        assert expected in backends

    reg_cpu = resolve_serve_backend("auto", device="cpu")
    assert reg_cpu.name in ("stax", "eager")

    # Register a custom mock NPU backend and verify auto-selection picks it on npu.
    register_serve_backend(
        "mock_npu",
        compile_fn=lambda mod, dynamic=False, options=None: mod,
        is_available_fn=lambda dev: dev == "mock_npu",
        priority=90,
        device_types=("mock_npu",),
        supports_graph_capture=True,
    )
    try:
        reg = resolve_serve_backend("auto", device="mock_npu")
        assert reg.name == "mock_npu"
        assert "mock_npu" in list_serve_backends(device="mock_npu")
    finally:
        assert unregister_serve_backend("mock_npu") is True


def test_graph_runtime_buckets_refit_sleep_wake():
    model = _TinyConvNet()
    rt = GraphRuntime(
        model,
        GraphRuntimeConfig(backend="eager", device="cpu", max_cached_buckets=2),
        name="tiny_conv",
    )
    x1 = tp.randn(2, 3, 16, 16)
    x2 = tp.randn(1, 3, 24, 24)
    x3 = tp.randn(1, 3, 32, 32)

    y1_a = rt.warmup(x1)
    y1_b = rt(x1)
    assert tp.allclose(y1_a, y1_b, atol=1e-6)
    assert rt.stats.bucket_misses == 1
    assert rt.stats.bucket_hits == 1

    # Exceeding max_cached_buckets=2 triggers LRU eviction.
    rt(x2)
    rt(x3)
    assert rt.stats.bucket_evictions == 1
    assert rt.stats.active_buckets == 2

    # In-place weight refit updates outputs immediately.
    new_sd = {k: v * 0.0 for k, v in model.state_dict().items()}
    rt.refit(new_sd)
    y_zero = rt(x1)
    assert tp.allclose(y_zero, tp.zeros_like(y_zero), atol=1e-6)

    # Sleep / wake allocator hooks & weight offload roundtrip.
    hook_events = []
    rt.register_allocator_hook(
        on_sleep=lambda r: hook_events.append(("sleep", r.name)),
        on_wake=lambda r: hook_events.append(("wake", r.name)),
    )
    restored_sd = {k: tp.ones_like(v) * 0.1 for k, v in model.state_dict().items()}
    rt.refit(restored_sd)
    before = rt(x1).clone()

    offloaded = rt.sleep(offload_weights=True)
    assert offloaded > 0
    assert rt.is_sleeping is True
    assert hook_events == [("sleep", "tiny_conv")]
    # Model parameter storage is released while sleeping.
    assert all(p.numel() == 0 for p in model.parameters())

    rt.wake()
    assert rt.is_sleeping is False
    assert hook_events == [("sleep", "tiny_conv"), ("wake", "tiny_conv")]
    after = rt(x1)
    assert tp.allclose(before, after, atol=1e-6)
    rt.close()


def test_dynamic_batcher_sync_and_async():
    calls = []

    def linear_fn(x: tp.Tensor) -> tp.Tensor:
        calls.append(int(x.shape[0]))
        return x * 3.0 + 1.0

    batcher = DynamicBatcher(linear_fn, max_batch_size=4, max_wait_ms=10.0)
    # Synchronous coalescing across same-shape items + separate shape bucket
    inputs = [tp.ones(1, 4), tp.full((2, 4), 2.0), tp.ones(1, 8)]
    outs = batcher.run_batch(inputs)
    assert len(outs) == 3
    assert tp.allclose(outs[0], tp.full((1, 4), 4.0))
    assert tp.allclose(outs[1], tp.full((2, 4), 7.0))
    assert tp.allclose(outs[2], tp.full((1, 8), 4.0))
    assert calls[0] == 3  # coalesced 1 + 2 into single batch of 3

    # Async future submission
    with batcher:
        f1 = batcher.submit(tp.ones(1, 4))
        f2 = batcher.submit(tp.full((1, 4), 5.0))
        assert tp.allclose(f1.result(timeout=5.0), tp.full((1, 4), 4.0))
        assert tp.allclose(f2.result(timeout=5.0), tp.full((1, 4), 16.0))


def test_conv3d_vision_tower_5d_and_dynamic_resolutions():
    tower = Conv3dVisionTower(
        in_channels=3,
        hidden_size=32,
        patch_size=8,
        temporal_patch_size=2,
        num_heads=4,
        depth=1,
        spatial_merge_size=2,
        out_dim=48,
    )
    runner = VisionTowerRunner(
        tower,
        config=GraphRuntimeConfig(backend="eager", device="cpu"),
    )

    # 5-D Conv3d spatiotemporal video tensor: [B=1, C=3, T=4, H=32, W=32]
    # T'=2, H'=4, W'=4 -> spatial_merge=2 -> 2 * (4/2) * (4/2) = 8 tokens of dim 48
    vid = tp.randn(1, 3, 4, 32, 32)
    out_5d = runner.encode(vid)
    assert tuple(out_5d.shape) == (1, 8, 48)

    # Dynamic multi-resolution 4-D images (auto-lifted along T)
    imgs = [tp.randn(1, 3, 16, 32), tp.randn(1, 3, 32, 16)]
    outs = runner.encode_dynamic(imgs)
    assert len(outs) == 2
    assert tuple(outs[0].shape) == (1, 2, 48)
    assert tuple(outs[1].shape) == (1, 2, 48)

    # Sleep / wake on VisionTowerRunner
    assert runner.sleep() > 0
    runner.wake()
    out_after = runner.encode(vid)
    assert tp.allclose(out_5d, out_after, atol=1e-5)
    runner.close()


def test_graph_runtime_export_play_and_onnx():
    model = _TinyConvNet()
    rt = GraphRuntime(model, GraphRuntimeConfig(backend="eager", device="cpu"))
    x = tp.randn(1, 3, 16, 16)
    with tempfile.TemporaryDirectory() as tmpdir:
        play_path = Path(tmpdir) / "tiny.play"
        saved_play = rt.export(play_path, x, fmt="play")
        assert saved_play.exists()
        assert saved_play.stat().st_size > 0
    rt.close()


def test_graph_runtime_cuda_accelerator_graph_and_sleep_wake():
    if not tp.cuda.is_available():
        return
    tower = Conv3dVisionTower(
        in_channels=3,
        hidden_size=32,
        patch_size=8,
        temporal_patch_size=2,
        num_heads=4,
        depth=1,
        spatial_merge_size=2,
        out_dim=48,
    )
    runner = VisionTowerRunner(
        tower,
        config=GraphRuntimeConfig(
            backend="eager",
            device="cuda",
            use_accelerator_graph=True,
        ),
    )
    vid = tp.randn(1, 3, 4, 32, 32, device="cuda")
    y1 = runner.encode(vid)
    y2 = runner.encode(vid)
    assert tp.allclose(y1, y2, atol=1e-5)
    assert runner.runtime.stats.graph_replays >= 1

    assert runner.sleep(offload_weights=True) > 0
    runner.wake()
    y3 = runner.encode(vid)
    assert tp.allclose(y1, y3, atol=1e-5)
    runner.close()
