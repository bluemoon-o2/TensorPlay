# mypy: allow-untyped-defs
"""Device-agnostic random-number helpers for the current accelerator.

Seeds and generator states are read and written through the active
accelerator backend. ``device`` accepts a device object, a spelling
such as ``"cuda:1"``, an integer index, or ``None`` for the current
device.
"""

from collections.abc import Iterable
from typing import Any

from ._utils import (
    _device_module_for_accelerator,
    _require_accelerator,
    _resolve_device,
)

__all__ = [
    "get_rng_state",
    "get_rng_state_all",
    "set_rng_state",
    "set_rng_state_all",
    "manual_seed",
    "manual_seed_all",
    "seed",
    "seed_all",
    "initial_seed",
]


def _resolve_rng_fn(name: str):
    dev_mod = _device_module_for_accelerator()
    rng_mod = getattr(dev_mod, "random", None)
    if rng_mod is not None:
        fn = getattr(rng_mod, name, None)
        if callable(fn):
            return fn
    fn = getattr(dev_mod, name, None)
    return fn if callable(fn) else None


def _require_rng_fn(name: str):
    acc = _require_accelerator()
    fn = _resolve_rng_fn(name)
    if fn is None:
        raise NotImplementedError(
            f"Random API '{name}' is not supported for accelerator '{acc.type}'"
        )
    return fn


def _with_device(device: Any, fn):
    index = _resolve_device(device, optional=True)
    if index < 0:
        return fn()
    dev_mod = _device_module_for_accelerator()
    current_fn = getattr(dev_mod, "current_device", None)
    set_fn = getattr(dev_mod, "set_device", None)
    if not callable(current_fn) or not callable(set_fn):
        return fn()
    prev = int(current_fn())
    if prev == index:
        return fn()
    try:
        set_fn(index)
        return fn()
    finally:
        set_fn(prev)


def get_rng_state(device: Any = None):
    """Generator state of the given accelerator device."""
    fn = _require_rng_fn("get_rng_state")
    return _with_device(device, fn)


def get_rng_state_all() -> list:
    """Generator states of every accelerator device."""
    _require_accelerator()
    fn = _resolve_rng_fn("get_rng_state_all")
    if fn is not None:
        return list(fn())
    from . import device_count

    return [get_rng_state(i) for i in range(device_count())]


def set_rng_state(new_state, device: Any = None) -> None:
    """Set the generator state of the given accelerator device."""
    fn = _require_rng_fn("set_rng_state")
    index = _resolve_device(device, optional=True)
    if index < 0:
        fn(new_state)
    else:
        try:
            fn(new_state, index)
        except TypeError:
            _with_device(index, lambda: fn(new_state))


def set_rng_state_all(new_states: Iterable) -> None:
    """Set the generator states of every accelerator device."""
    _require_accelerator()
    fn = _resolve_rng_fn("set_rng_state_all")
    if fn is not None:
        fn(new_states)
        return
    states = list(new_states)
    from . import device_count

    count = device_count()
    if len(states) != count:
        raise ValueError(
            f"Expected {count} RNG states for current accelerator, got {len(states)}"
        )
    for index, state in enumerate(states):
        set_rng_state(state, index)


def manual_seed(seed: int) -> None:
    """Seed the generator of the current accelerator device."""
    _require_rng_fn("manual_seed")(int(seed))


def manual_seed_all(seed: int) -> None:
    """Seed the generators of every accelerator device."""
    _require_accelerator()
    fn = _resolve_rng_fn("manual_seed_all")
    if fn is not None:
        fn(int(seed))
        return
    from . import device_count

    count = device_count()
    if count <= 1:
        manual_seed(seed)
        return
    for index in range(count):
        _with_device(index, lambda: manual_seed(seed))


def seed() -> None:
    """Reseed the generator of the current accelerator device."""
    _require_rng_fn("seed")()


def seed_all() -> None:
    """Reseed the generators of every accelerator device."""
    _require_accelerator()
    fn = _resolve_rng_fn("seed_all")
    if fn is not None:
        fn()
        return
    from . import device_count

    count = device_count()
    if count <= 1:
        seed()
        return
    for index in range(count):
        _with_device(index, seed)


def initial_seed(device: Any = None) -> int:
    """Initial seed of the generator for the given accelerator device."""
    fn = _require_rng_fn("initial_seed")
    return int(_with_device(device, fn))
