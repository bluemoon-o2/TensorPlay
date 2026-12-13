"""Check real GPU data exchange independently of the rendezvous backend."""

import gc
import sys

import pytest

import tensorplay as tp
import tensorplay.distributed as dist
from tensorplay.distributed import _symmetric_memory as symmetric

from _cuda_workers import run_workers


pytestmark = pytest.mark.skipif(
    sys.platform != "linux" or not tp.version.cuda or not tp.cuda.is_available(),
    reason="Requires Linux and CUDA",
)


def _exchange(rank):
    peer = 1 - rank
    pg = dist.group.WORLD
    local = symmetric.empty((4, 4), dtype=tp.int32, device="cuda")
    local.fill_(rank + 11)
    pool = symmetric.get_mem_pool(local.device)
    assert pool is symmetric.get_mem_pool("cuda")
    assert pool.id[1] == tp.cuda.current_device()
    assert any(segment["address"] == local.data_ptr() for segment in pool.snapshot())
    handle = symmetric.rendezvous(local, pg)
    assert handle is symmetric.rendezvous(local, pg.group_name)
    assert handle.get_backend() == "CUDA"
    assert (handle.rank, handle.world_size, handle.buffer_size) == (rank, 2, 64)
    assert handle.get_buffer(rank, (16,), tp.int32).data_ptr() == local.data_ptr()
    remote = handle.get_remote_tensor(peer, (4, 4), tp.int32)
    assert remote.device == local.device
    assert remote.data_ptr() != local.data_ptr()
    assert [handle.buffer_ptrs[rank], handle.buffer_ptrs[peer]] == [local.data_ptr(), remote.data_ptr()]
    assert handle.get_buffer(peer, (8,), tp.uint8, 3).data_ptr() == remote.data_ptr() + 3
    with pytest.raises(ValueError, match="exceeds"):
        handle.get_buffer(peer, (9,), tp.int64)
    pad = handle.get_signal_pad(peer, (2, 4))
    assert pad.dtype == tp.uint32 and tuple(pad.shape) == (2, 4)
    assert pad.data_ptr() != remote.data_ptr()
    assert pad.data_ptr() == handle.signal_pad_ptrs[peer]
    assert handle.get_signal_pad(peer, (3,), tp.uint64, 2).data_ptr() == pad.data_ptr() + 16
    with pytest.raises(ValueError, match="channel"):
        handle.barrier(channel=handle.signal_pad_size // 8)
    with pytest.raises(ValueError, match="peer"):
        handle.wait_signal(-1)
    with pytest.raises(ValueError, match="capacity"):
        handle.get_signal_pad(peer, (handle.signal_pad_size,))
    result = tp.empty(3, dtype=tp.int32, device="cuda")
    symmetric.get(result, handle, peer, offset=4)
    assert result.tolist() == [peer + 11] * 3

    # Peer writes, followed only by device-side synchronization. Reusing the
    # same channel also exercises the reset of both signal words.
    handle.barrier(channel=1, timeout_ms=15000)
    for i in range(5):
        handle.get_buffer(peer, (2,), tp.int32, storage_offset=3).fill_(100 * i + rank)
        handle.barrier(channel=1, timeout_ms=15000)
        assert local.view(-1)[2:6].tolist() == [rank + 11, 100 * i + peer, 100 * i + peer, rank + 11]
        handle.barrier(channel=1, timeout_ms=15000)

    if rank == 0:
        symmetric.put_signal(tp.full_like(local, 53), handle, peer)
        handle.wait_signal(peer, timeout_ms=15000)
        assert local.view(-1).tolist() == [54] * 16
    else:
        symmetric.wait_signal(handle, peer)
        assert local.view(-1).tolist() == [53] * 16
        symmetric.put_signal(local + 1, handle, peer)
    handle.barrier(channel=2, timeout_ms=15000)
    tp.cuda.current_stream().synchronize()


def _symmetric_worker(rank):
    symmetric.set_signal_pad_size(128)
    stream = tp.cuda.Stream()
    with tp.cuda.stream(stream):
        # A failed collective rendezvous must release all unclaimed exports
        # and leave the process group usable for a subsequent exchange.
        bad = symmetric.empty(2 + rank, device="cuda")
        with pytest.raises(ValueError, match="matching tensor metadata"):
            symmetric.rendezvous(bad, dist.group.WORLD)
        del bad
        dist.barrier()
        tp.cuda.ipc_collect()
        before = tp.cuda.memory_allocated()
        _exchange(rank)
        gc.collect()
        dist.barrier()
        tp.cuda.ipc_collect()
        assert tp.cuda.memory_allocated() <= before


def test_symmetric_memory_single_gpu(tmp_path):
    if not dist.is_gloo_available():
        pytest.skip("Requires Gloo for a shared GPU")
    run_workers(tmp_path, _symmetric_worker, backend="gloo")


def test_symmetric_memory_two_gpus(tmp_path):
    if tp.cuda.device_count() < 2 or not dist.is_nccl_available():
        pytest.skip("Requires NCCL and two GPUs")
    if not all(tp.cuda.can_device_access_peer(i, 1 - i) for i in range(2)):
        pytest.skip("Requires bidirectional peer access")
    run_workers(tmp_path, _symmetric_worker)
