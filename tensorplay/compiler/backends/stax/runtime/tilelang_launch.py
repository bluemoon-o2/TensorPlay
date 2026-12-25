"""Stream hand-over helper for the TileLang execution path.

Synchronizes the active compilation stream pointer with TensorPlay's native
device runtime first, avoiding redundant stream object allocations on repeated
launches on the same stream.
"""

from __future__ import annotations

import tensorplay as tp

__all__ = ["enter_stream", "reset_streams"]

#: Last configured (stream_pointer, stream_obj) per (device_kind, device_index).
_frames: dict[tuple[str, int], tuple[int, object]] = {}


def _native_namespace(device_kind: str):
    """Return TensorPlay's native device module when it exposes stream binding."""
    try:
        mod = tp.get_device_module(device_kind)
    except Exception:
        mod = getattr(tp, device_kind, None)
    if mod is None:
        return None
    if hasattr(mod, "ExternalStream") and hasattr(mod, "set_stream"):
        return mod
    return None


def reset_streams() -> None:
    """Clear cached stream hand-over frames."""
    _frames.clear()


def enter_stream(
    stream_pointer: int, device_index: int = 0, device_kind: str = "cuda"
) -> None:
    """Bind the TileLang launch stream to ``stream_pointer`` on ``device_index``."""
    pointer = int(stream_pointer)
    key = (str(device_kind), int(device_index))
    known = _frames.get(key)
    if known is not None and known[0] == pointer:
        return

    namespace = _native_namespace(device_kind)
    if namespace is None:
        _frames.pop(key, None)
        return

    if pointer == 0:
        if known is not None and hasattr(namespace, "default_stream"):
            namespace.set_stream(namespace.default_stream(device_index))
        _frames[key] = (0, None)
        return

    stream = namespace.ExternalStream(pointer, device=device_index)
    namespace.set_stream(stream)
    _frames[key] = (pointer, stream)
