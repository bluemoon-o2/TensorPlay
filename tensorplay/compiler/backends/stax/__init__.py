"""Stax backend: native graph lowering, white-box analysis, multi-backend
target registry, memory planning, and persistent megakernel codegen.

Import-light by design: submodules load on first attribute access so importing
``tensorplay`` never pays for compiler or accelerator probes.
"""

from importlib import import_module
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from .backend import stax

_LAZY_SUBMODULES = frozenset(
    {
        "analyze",
        "checkpoint",
        "kernel_providers",
        "memory_plan",
        "programs",
        "target_registry",
    }
)

__all__ = ["stax", *sorted(_LAZY_SUBMODULES)]


def __getattr__(name: str) -> Any:
    if name == "stax":
        from .backend import stax

        return stax
    if name in _LAZY_SUBMODULES:
        return import_module(f".{name}", __name__)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
