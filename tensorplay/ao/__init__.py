"""Model optimization toolkit.

Hosts the quantization stack (post-training calibration, quantization-aware
training, native quantized modules under :mod:`tensorplay.ao.nn`), the
eager quantization workflow (:mod:`tensorplay.ao.quantization`), weight
pruning (:mod:`tensorplay.ao.pruning`) and numerical comparison utilities for
float versus quantized models (:mod:`tensorplay.ao.ns`).

The subpackages are heavily interdependent, so they load lazily through
module-level ``__getattr__`` instead of eager imports.
"""

from typing import TYPE_CHECKING as _TYPE_CHECKING

if _TYPE_CHECKING:
    from types import ModuleType

    from tensorplay.ao import (
        nn as nn,
        ns as ns,
        optim as optim,
        pruning as pruning,
        quantization as quantization,
    )
    from tensorplay.ao.pruning import sparsify_ as sparsify_
    from tensorplay.ao.quantization import (
        FqnToConfig as FqnToConfig,
        auto_quantize_mixed_precision as auto_quantize_mixed_precision,
        quantize_ as quantize_,
    )

_SUBMODULES = ("nn", "ns", "optim", "pruning", "quantization")
_TOP_LEVEL_FUNCS = {
    "quantize_": ("tensorplay.ao.quantization", "quantize_"),
    "sparsify_": ("tensorplay.ao.pruning", "sparsify_"),
    "FqnToConfig": ("tensorplay.ao.quantization", "FqnToConfig"),
    "auto_quantize_mixed_precision": (
        "tensorplay.ao.quantization",
        "auto_quantize_mixed_precision",
    ),
}

__all__ = [
    "nn",
    "ns",
    "optim",
    "pruning",
    "quantization",
    "quantize_",
    "sparsify_",
    "FqnToConfig",
    "auto_quantize_mixed_precision",
]


def __getattr__(name: str):
    import importlib

    if name in _SUBMODULES:
        return importlib.import_module("." + name, __name__)
    if name in _TOP_LEVEL_FUNCS:
        mod_name, attr = _TOP_LEVEL_FUNCS[name]
        return getattr(importlib.import_module(mod_name), attr)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


def __dir__():
    return sorted(set(globals()) | set(__all__))
