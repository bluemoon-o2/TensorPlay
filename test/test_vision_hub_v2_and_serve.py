# Copyright 2026 TensorPlay Authors
# SPDX-License-Identifier: Apache-2.0
"""Tests for Hub v2 TOML vision manifests and CNN/Swin/ViT ``GraphRuntime`` execution."""

from __future__ import annotations

import tempfile
from pathlib import Path

import pytest

import tensorplay as tp
import tensorplay.vision as vision
from tensorplay.vision.models import (
    ConvNeXt_Tiny_Weights,
    ResNet18_Weights,
    ResNet50_Weights,
    Swin_T_Weights,
    ViT_B_16_Weights,
    clear_manifest_cache,
    get_model_weights,
    list_models,
    list_weight_artifacts,
    load_vision_manifest,
    serve_model,
    serve_vision_tower,
)


def test_vision_toml_manifest_covers_all_model_weights():
    manifest = load_vision_manifest()
    assert len(manifest) == 139
    assert len(list_weight_artifacts()) == 139

    # Verify every registered vision model weight enum resolves through the TOML manifest
    # with zero legacy .pth URLs.
    checked = 0
    for model_name in list_models():
        weights_enum = get_model_weights(model_name)
        for member in weights_enum:
            assert member.artifact_uri.startswith("vision://"), (
                f"{weights_enum.__name__}.{member.name} has non-manifest URI: {member.artifact_uri}"
            )
            assert member.artifact is not None
            resolved = member.url
            assert resolved.endswith(".safetensors")
            assert "download.tensorplay.cn/models/vision/" in resolved
            checked += 1
    assert checked >= 139


def test_vision_manifest_env_overrides_and_local_file_load(monkeypatch):
    # Custom mirror override
    monkeypatch.setenv("TENSORPLAY_VISION_MIRROR", "https://assets.example.org/vision")
    assert ResNet50_Weights.IMAGENET1K_V2.url == (
        "https://assets.example.org/vision/resnet50-11ad3fa6.safetensors"
    )

    # Air-gapped custom TOML manifest + file:// local weight load
    with tempfile.TemporaryDirectory() as tmpdir:
        tmp = Path(tmpdir)
        ckpt_path = tmp / "resnet18-f37072fd.safetensors"
        expected_sd = {"fc.weight": tp.ones(2, 2)}
        tp.save(expected_sd, str(ckpt_path))

        custom_toml = tmp / "custom_weights.toml"
        custom_toml.write_text(
            "\n".join(
                [
                    "schema_version = 2",
                    f'default_mirror = "file://{tmp}"',
                    "",
                    '[artifacts."resnet18-f37072fd"]',
                    'filename = "resnet18-f37072fd.safetensors"',
                    'sha256_prefix = "f37072fd"',
                    'format = "safetensors"',
                    'model_family = "resnet"',
                ]
            ),
            encoding="utf-8",
        )
        monkeypatch.delenv("TENSORPLAY_VISION_MIRROR", raising=False)
        monkeypatch.setenv("TENSORPLAY_VISION_MANIFEST", str(custom_toml))
        clear_manifest_cache()
        try:
            assert ResNet18_Weights.IMAGENET1K_V1.url == f"file://{ckpt_path}"
            loaded = ResNet18_Weights.IMAGENET1K_V1.get_state_dict()
            assert "fc.weight" in loaded
            assert tp.allclose(loaded["fc.weight"], expected_sd["fc.weight"])
        finally:
            monkeypatch.delenv("TENSORPLAY_VISION_MANIFEST", raising=False)
            clear_manifest_cache()


@pytest.mark.parametrize(
    ("model_name", "input_shape", "expected_classes"),
    [
        ("resnet18", (1, 3, 64, 64), 10),
        ("convnext_tiny", (1, 3, 64, 64), 10),
        ("swin_t", (1, 3, 224, 224), 10),
        ("vit_b_16", (1, 3, 224, 224), 10),
    ],
)
def test_vision_cnn_swin_vit_via_graph_runtime(model_name, input_shape, expected_classes):
    rt = serve_model(
        model_name,
        weights=None,
        backend="eager",
        device="cpu",
        num_classes=expected_classes,
    )
    x = tp.randn(*input_shape)
    out = rt(x)
    assert tuple(out.shape) == (input_shape[0], expected_classes)
    assert rt.stats.executions == 1

    # Sleep / wake roundtrip preserves weights cleanly.
    assert rt.sleep(offload_weights=True) > 0
    rt.wake()
    out2 = rt(x)
    assert tp.allclose(out, out2, atol=1e-5)
    rt.close()


def test_vision_tower_runner_with_projector():
    proj = tp.nn.Linear(10, 16)
    runner = serve_vision_tower(
        "resnet18",
        projector=proj,
        weights=None,
        backend="eager",
        device="cpu",
        num_classes=10,
    )
    imgs = [tp.randn(1, 3, 64, 64), tp.randn(1, 3, 96, 96)]
    outs = runner.encode_dynamic(imgs)
    assert len(outs) == 2
    assert tuple(outs[0].shape) == (1, 16)
    assert tuple(outs[1].shape) == (1, 16)
    runner.close()
    assert callable(vision.serve_model)
    assert ConvNeXt_Tiny_Weights.DEFAULT.artifact is not None
    assert Swin_T_Weights.DEFAULT.artifact is not None
    assert ViT_B_16_Weights.DEFAULT.artifact is not None
