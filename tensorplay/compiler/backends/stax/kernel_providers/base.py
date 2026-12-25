"""Abstract kernel provider protocol and selection record."""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass
from typing import Any

from ..target_registry import BackendCapabilitySpec, TargetSpec


class KernelProvider(ABC):
    """Pluggable kernel lowering/runtime substrate queried during Stax planning."""

    name: str
    priority: int = 0

    @abstractmethod
    def is_available(self, target: TargetSpec) -> bool:
        """Whether this provider is installed and usable on ``target``."""

    @abstractmethod
    def capabilities(self, target: TargetSpec) -> BackendCapabilitySpec:
        """Concrete capability flags available on ``target``."""

    def describe(self, target: TargetSpec) -> dict[str, Any]:
        avail = self.is_available(target)
        caps = self.capabilities(target) if avail else BackendCapabilitySpec()
        return {
            "name": self.name,
            "priority": self.priority,
            "available": avail,
            "capabilities": list(caps.enabled_names()),
        }


@dataclass(frozen=True)
class ProviderSelection:
    """Outcome of negotiating a kernel provider for a set of requirements."""

    provider: KernelProvider
    target: TargetSpec
    required: tuple[str, ...]
    matched: bool
    missing: tuple[str, ...]
    rejected: dict[str, str]

    def to_dict(self) -> dict[str, Any]:
        return {
            "provider": self.provider.name,
            "target": self.target.name,
            "required": list(self.required),
            "matched": self.matched,
            "missing": list(self.missing),
            "rejected": dict(self.rejected),
        }


__all__ = ["KernelProvider", "ProviderSelection"]
