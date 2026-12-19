# mypy: allow-untyped-defs
"""Shared key/value cache protocol base class."""

from __future__ import annotations

from tensorplay import Tensor


class Cache:
    """Protocol surface shared by every key/value cache."""

    def update(self, key: Tensor, value: Tensor, layer_idx: int = 0) -> tuple[Tensor, Tensor]:
        """Store the step's key/value for ``layer_idx`` and return the state
        the layer should attend over."""
        raise NotImplementedError

    def get_seq_length(self, layer_idx: int = 0) -> int:
        raise NotImplementedError

    def reset(self) -> None:
        raise NotImplementedError
