"""Intra-host CUDA peer mappings. Only the rendezvous uses a process group."""

from __future__ import annotations

import tensorplay as tp
from tensorplay.distributed import distributed_core as dist


def _exchange(group, value):
    results = [None] * group.size()
    dist.all_gather_object(results, value, group=group)
    return results


def _raise_peer_error(errors, phase):
    for rank, error in enumerate(errors):
        if error is not None:
            raise RuntimeError(f"Symmetric memory {phase} failed on rank {rank}: {error}")


def _map_peer(local, token):
    storage = tp._C.UntypedStorage._new_shared_cuda(local.device.index, token)
    remote = tp.empty(0, dtype=local.dtype, device=local.device)
    return remote.set_(storage, local.storage_offset(), local.shape, local.stride())


def map_peers(tensor, group, backend, pad_size):
    """Exchange device-local allocations, including an independent signal pad.

    Every rank joins the status exchange even when it fails locally. A
    failed rendezvous cancels only outstanding claims. Already imported
    views keep their mappings until their final storage reference goes away.
    """
    from . import _new_signal_pad

    rank = group.rank()
    size = group.size()
    tokens = []
    try:
        error = None
        try:
            if tensor.device.type != "cuda" or backend != "CUDA":
                raise RuntimeError("Multi-rank symmetric memory requires the CUDA IPC backend")
            if not tensor.is_contiguous():
                raise ValueError("Symmetric memory requires contiguous storage")
            if pad_size < 4 * size or pad_size % 4:
                raise ValueError("The signal pad must contain at least one 32-bit word per rank")
            pad = _new_signal_pad(tensor.device, pad_size)
            for value in (tensor, pad):
                tokens.append(value.untyped_storage()._share_cuda_(size - 1))
        except Exception as exc:
            error = str(exc)
        metadata = (tuple(tensor.shape), str(tensor.dtype), tensor.device.type, pad_size)
        entries = _exchange(group, (metadata, tokens, error))
        if any(other != metadata for other, _, _ in entries):
            raise ValueError("all ranks must rendezvous with matching tensor metadata")
        _raise_peer_error([message for _, _, message in entries], "export")

        buffers, pads = [], []
        try:
            for peer, (_, (data_token, pad_token), _) in enumerate(entries):
                buffers.append(tensor if peer == rank else _map_peer(tensor, data_token))
                pads.append(pad if peer == rank else _map_peer(pad, pad_token))
            # Callers may immediately use the handle from a different stream.
            tp.cuda.current_stream(tensor.device).synchronize()
        except Exception as exc:
            error = str(exc)
        _raise_peer_error(_exchange(group, error), "import")
        return buffers, pads
    except BaseException:
        for token in tokens:
            tp._C._cuda._cancel_ipc_export(token)
        raise
