# Copyright 2026 TensorPlay Authors
# SPDX-License-Identifier: Apache-2.0
"""Operator namespaces and canonical Layer 0 accelerator primitives.

Importing ``tensorplay.ops`` or ``tensorplay.ops.mega`` preserves the full
dynamic operator namespace surface (``tensorplay.ops.<ns>.<op>``,
``tensorplay.ops.load_library``, ``tensorplay.ops.loaded_libraries``) while
exposing the canonical ``tensorplay.ops.mega`` registry directly.
"""

from __future__ import annotations

from typing import Any

from tensorplay._ops import ops as _ops_root

from . import mega as mega

__all__ = [
    "mega",
    "load_library",
    "loaded_libraries",
]


def __getattr__(name: str) -> Any:
    if name == "load_library":
        return _ops_root.load_library
    if name == "loaded_libraries":
        return _ops_root.loaded_libraries
    return getattr(_ops_root, name)
