# Copyright 2026 TensorPlay Authors
# SPDX-License-Identifier: Apache-2.0
"""Declarative Hub v2 TOML weight manifest loader for ``tensorplay.vision``.

Replaces hardcoded remote checkpoint URLs with pure-data TOML entries
(``weights_manifest.toml``). Supports environment overrides for custom
manifests (``TENSORPLAY_VISION_MANIFEST``) and custom or offline registries
(``TENSORPLAY_VISION_MIRROR``).
"""

from __future__ import annotations

import os
import tomllib
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path
from typing import Any

__all__ = [
    "VISION_URI_SCHEME",
    "DEFAULT_MANIFEST_PATH",
    "VisionWeightArtifact",
    "load_vision_manifest",
    "get_weight_artifact",
    "resolve_weight_uri",
    "list_weight_artifacts",
    "clear_manifest_cache",
]

VISION_URI_SCHEME = "vision://"
DEFAULT_MANIFEST_PATH = Path(__file__).resolve().parent / "weights_manifest.toml"


@dataclass(frozen=True)
class VisionWeightArtifact:
    """Declarative metadata for a single vision pretrained weight artifact."""

    artifact_id: str
    filename: str
    sha256_prefix: str
    format: str = "safetensors"
    model_family: str = ""
    mirror_base: str = "https://download.tensorplay.cn/models/vision"

    def resolve_uri(self, *, mirror: str | None = None) -> str:
        base = (
            mirror
            or os.environ.get("TENSORPLAY_VISION_MIRROR")
            or self.mirror_base
        ).rstrip("/")
        return f"{base}/{self.filename}"


@lru_cache(maxsize=8)
def _load_manifest_from_path(manifest_path: str) -> tuple[str, dict[str, VisionWeightArtifact]]:
    path = Path(manifest_path)
    if not path.is_file():
        raise FileNotFoundError(f"Vision weights TOML manifest not found: {path}")
    with path.open("rb") as fh:
        raw: dict[str, Any] = tomllib.load(fh)

    schema_version = int(raw.get("schema_version", 0))
    if schema_version != 2:
        raise ValueError(
            f"Unsupported vision manifest schema_version={schema_version}; expected 2"
        )
    default_mirror = str(
        raw.get("default_mirror", "https://download.tensorplay.cn/models/vision")
    ).rstrip("/")
    artifacts_raw = raw.get("artifacts", {})
    if not isinstance(artifacts_raw, dict):
        raise ValueError("Vision manifest 'artifacts' section must be a TOML table")

    parsed: dict[str, VisionWeightArtifact] = {}
    for artifact_id, entry in artifacts_raw.items():
        if not isinstance(entry, dict):
            continue
        filename = str(entry.get("filename", f"{artifact_id}.safetensors"))
        sha256_prefix = str(entry.get("sha256_prefix", ""))
        fmt = str(entry.get("format", "safetensors"))
        family = str(entry.get("model_family", ""))
        mirror_base = str(entry.get("mirror", default_mirror)).rstrip("/")
        parsed[str(artifact_id)] = VisionWeightArtifact(
            artifact_id=str(artifact_id),
            filename=filename,
            sha256_prefix=sha256_prefix,
            format=fmt,
            model_family=family,
            mirror_base=mirror_base,
        )
    return default_mirror, parsed


def clear_manifest_cache() -> None:
    """Clear the cached parsed TOML manifest (e.g. after changing env vars)."""
    _load_manifest_from_path.cache_clear()


def _active_manifest_path(path: str | Path | None = None) -> str:
    if path is not None:
        return str(Path(path).resolve())
    env_override = os.environ.get("TENSORPLAY_VISION_MANIFEST")
    if env_override:
        return str(Path(env_override).resolve())
    return str(DEFAULT_MANIFEST_PATH)


def load_vision_manifest(
    path: str | Path | None = None,
) -> dict[str, VisionWeightArtifact]:
    """Load and return all vision weight artifacts declared in the TOML manifest."""
    _, artifacts = _load_manifest_from_path(_active_manifest_path(path))
    return dict(artifacts)


def get_weight_artifact(
    artifact_id_or_uri: str,
    *,
    manifest_path: str | Path | None = None,
) -> VisionWeightArtifact:
    """Look up a :class:`VisionWeightArtifact` by id or ``vision://<id>`` URI."""
    key = (
        artifact_id_or_uri[len(VISION_URI_SCHEME) :]
        if artifact_id_or_uri.startswith(VISION_URI_SCHEME)
        else artifact_id_or_uri
    )
    _, artifacts = _load_manifest_from_path(_active_manifest_path(manifest_path))
    if key not in artifacts:
        raise KeyError(
            f"Vision weight artifact {key!r} is not declared in weights_manifest.toml"
        )
    return artifacts[key]


def resolve_weight_uri(
    artifact_id_or_uri: str,
    *,
    mirror: str | None = None,
    manifest_path: str | Path | None = None,
) -> str:
    """Resolve a ``vision://<artifact_id>`` URI or artifact id to a concrete fetch URI."""
    if not artifact_id_or_uri.startswith(VISION_URI_SCHEME) and "://" in artifact_id_or_uri:
        return artifact_id_or_uri
    artifact = get_weight_artifact(artifact_id_or_uri, manifest_path=manifest_path)
    return artifact.resolve_uri(mirror=mirror)


def list_weight_artifacts(
    *,
    manifest_path: str | Path | None = None,
) -> tuple[str, ...]:
    """Return sorted artifact ids registered in the active vision TOML manifest."""
    _, artifacts = _load_manifest_from_path(_active_manifest_path(manifest_path))
    return tuple(sorted(artifacts.keys()))
