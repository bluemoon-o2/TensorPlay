"""Native NCCL process group: work handles, deadlines, splitting, tracing.

The deadline checks use a deliberately absent peer: one rank submits a
collective while the other never joins, so the watchdog and the host wait
must both surface the failure instead of hanging.
"""

import json
import sys
import time
from datetime import timedelta

import pytest

import tensorplay as tp
import tensorplay.distributed as dist
from tensorplay.distributed.flight_recorder import (
    clear_flight_recorder,
    dump_flight_recorder,
    start_flight_recorder,
)

from _cuda_workers import run_workers


pytestmark = pytest.mark.skipif(
    sys.platform != "linux" or not tp.version.cuda or not tp.cuda.is_available(),
    reason="Requires Linux and CUDA",
)


def _gpu_count():
    try:
        return tp.cuda.device_count()
    except Exception:
        return 0


def _needs_two_gpus():
    if _gpu_count() < 2:
        pytest.skip("needs >= 2 GPUs; NCCL forbids multiple ranks per device")


def test_single_rank_native_group(tmp_path):
    dist.init_process_group(
        backend="nccl",
        init_method=f"file://{tmp_path / 'rendezvous'}",
        rank=0,
        world_size=1,
        timeout=timedelta(seconds=30),
    )
    try:
        pg = dist.group.WORLD
        native = pg.comm
        assert native is not None
        assert native.rank() == 0 and native.size() == 1
        assert native.device_index == tp.cuda.current_device()
        assert native.error() == ""

        t = tp.ones(4, device="cuda")
        work = dist.all_reduce(t, async_op=True)
        assert work.wait() is True
        assert t.tolist() == [1.0] * 4
        assert work.is_completed() is True
        assert native.sequence_number() >= 1

        # A future resolves with the output tensors after a host wait.
        fut = dist.all_reduce(t, async_op=True).get_future()
        assert fut.wait() == [t]
        assert t.tolist() == [1.0] * 4

        dist.barrier()
        barrier_work = dist.barrier(async_op=True)
        assert barrier_work.wait() is True

        # Non-contiguous buffers are gathered into a dense temporary and
        # copied back once the communication stream completes.
        base = tp.arange(8, dtype=tp.float32, device="cuda").reshape(2, 4)
        view = base[:, ::2]
        dist.all_reduce(view)
        assert view.tolist() == [[0.0, 2.0], [4.0, 6.0]]

        # Communicator splitting produces a usable single-rank child.
        child = dist.split_group(split_ranks=[[0]])
        assert child is not dist.group.NON_GROUP_MEMBER
        assert child.size() == 1
        dist.all_reduce(t, group=child)
        assert t.tolist() == [1.0] * 4
        dist.destroy_process_group(child)

        # The native ring buffer records every collective lifecycle.
        clear_flight_recorder()
        start_flight_recorder()
        traced = dist.all_reduce(t, async_op=True)
        traced.wait()
        deadline = time.monotonic() + 5
        while not traced.is_completed() and time.monotonic() < deadline:
            time.sleep(0.01)
        assert traced.is_completed()
        target = dump_flight_recorder(str(tmp_path / "trace_{rank}.json"))
        assert target is not None
        with open(target) as stream:
            payload = json.load(stream)
        entries = payload["entries"]
        assert any(e["collective"] == "all_reduce" and e["state"] == "completed"
                   for e in entries)

        dist.set_timeout(timedelta(seconds=5))
        assert native.error() == ""
    finally:
        dist.destroy_process_group()


def test_single_rank_graph_capture(tmp_path):
    dist.init_process_group(
        backend="nccl",
        init_method=f"file://{tmp_path / 'rendezvous'}",
        rank=0,
        world_size=1,
        timeout=timedelta(seconds=30),
    )
    try:
        t = tp.full((4,), 5.0, device="cuda")
        dist.all_reduce(t)  # establish the communicator outside capture
        graph = tp.cuda.CUDAGraph()
        with tp.cuda.graph(graph):
            dist.all_reduce(t, async_op=True)
        t.fill_(7.0)
        graph.replay()
        tp.cuda.synchronize()
        assert t.tolist() == [7.0] * 4
    finally:
        dist.destroy_process_group()


def _graph_worker(rank):
    t = tp.full((4,), float(rank + 1), device="cuda")
    dist.all_reduce(t)  # warmup: connection setup cannot be captured
    assert t.tolist() == [3.0] * 4
    graph = tp.cuda.CUDAGraph()
    with tp.cuda.graph(graph):
        dist.all_reduce(t, async_op=True)
    for _ in range(2):
        t.fill_(float(rank + 1))
        graph.replay()
        tp.cuda.synchronize()
        assert t.tolist() == [3.0] * 4


def test_two_rank_graph_capture(tmp_path):
    _needs_two_gpus()
    run_workers(tmp_path, _graph_worker, timeout=120)


def _watchdog_timeout_worker(rank):
    if rank == 1:
        # The absent peer: never join the collective, then leave.
        time.sleep(8)
        return
    dist.set_timeout(timedelta(seconds=3))
    native = dist.group.WORLD.comm
    t = tp.ones(4, device="cuda")
    work = dist.all_reduce(t, async_op=True)
    deadline = time.monotonic() + 20
    while not native.error() and time.monotonic() < deadline:
        time.sleep(0.05)
    assert "timed out" in native.error(), native.error()
    # The failed work reports completion, and waiting surfaces the error.
    assert work.is_completed() is True
    with pytest.raises(RuntimeError, match="timed out"):
        work.wait()
    # A failed group refuses further submissions.
    with pytest.raises(RuntimeError):
        dist.all_reduce(t)


def test_watchdog_timeout_absent_peer(tmp_path):
    _needs_two_gpus()
    run_workers(tmp_path, _watchdog_timeout_worker, timeout=90)


def _wait_timeout_worker(rank):
    if rank == 1:
        time.sleep(8)
        return
    t = tp.ones(4, device="cuda")
    work = dist.all_reduce(t, async_op=True)
    start = time.monotonic()
    with pytest.raises(RuntimeError, match="timed out"):
        work.wait(timedelta(seconds=2))
    assert time.monotonic() - start < 15


def test_wait_timeout_absent_peer(tmp_path):
    _needs_two_gpus()
    run_workers(tmp_path, _wait_timeout_worker, timeout=90)


def _split_ddp_worker(rank, tmp_path):
    from tensorplay.nn.parallel import DistributedDataParallel

    start_flight_recorder()
    peer = 1 - rank

    # Grouped point-to-point exchange through the native batch launch.
    send_t = tp.full((3,), float(rank), device="cuda")
    recv_t = tp.zeros(3, device="cuda")
    reqs = dist.batch_isend_irecv([
        dist.P2POp(dist.isend, send_t, peer),
        dist.P2POp(dist.irecv, recv_t, peer),
    ])
    for req in reqs:
        assert req.wait() is True
    assert recv_t.tolist() == [float(peer)] * 3

    # Every rank passes the same partition; each receives its own child.
    child = dist.split_group(split_ranks=[[0], [1]])
    assert child is not dist.group.NON_GROUP_MEMBER
    assert child.size() == 1 and child.rank() == 0
    t = tp.full((4,), float(rank + 1), device="cuda")
    dist.all_reduce(t, group=child)
    assert t.tolist() == [float(rank + 1)] * 4

    # DDP bucket all-reduces run through the native group.
    model = tp.nn.Linear(4, 4).to("cuda")
    ddp = DistributedDataParallel(model, device_ids=[rank])
    loss = ddp(tp.ones(2, 4, device="cuda")).sum()
    loss.backward()
    grad = model.weight.grad.clone()
    dist.all_reduce(grad)
    assert tp.allclose(grad, model.weight.grad * 2)

    target = dump_flight_recorder(str(tmp_path / f"trace_{rank}.json"))
    assert target is not None
    with open(target) as stream:
        entries = json.load(stream)["entries"]
    names = {e["collective"] for e in entries}
    assert "batch_isend_irecv" in names and "all_reduce" in names

    dist.destroy_process_group(child)


def test_two_rank_split_ddp_and_trace(tmp_path):
    _needs_two_gpus()
    run_workers(tmp_path, _split_ddp_worker, tmp_path, timeout=120)


def test_single_rank_nccl_mem_registration(tmp_path):
    dist.init_process_group(
        backend="nccl",
        init_method=f"file://{tmp_path / 'rendezvous'}",
        rank=0,
        world_size=1,
        timeout=timedelta(seconds=30),
    )
    try:
        native = dist.group.WORLD.comm
        if not native.supports_tensor_alloc():
            pytest.skip("NCCL memory registration requires NCCL 2.19")
        device = tp.device("cuda", tp.cuda.current_device())
        pool = tp.cuda.MemPool(tp.cuda.NCCLMemAllocator(), no_split=True)
        with tp.cuda.use_mem_pool(pool, device=device):
            buffer = tp.arange(8, dtype=tp.float32, device="cuda")
        assert buffer.tolist() == [float(i) for i in range(8)]

        # Tensor registration is idempotent and survives a collective.
        handle = native.register_mem(buffer)
        assert handle > 0
        assert native.register_mem(buffer) == handle
        dist.all_reduce(buffer)
        assert buffer.tolist() == [float(i) for i in range(8)]
        native.deregister_mem(handle)
        with pytest.raises(RuntimeError, match="Unknown"):
            native.deregister_mem(handle)

        # Pool registration covers every buffer the allocator owns.
        native.register_mem_pool(pool)
        dist.all_reduce(buffer)
        assert buffer.tolist() == [float(i) for i in range(8)]
        native.deregister_mem_pool(pool)

        with pytest.raises(RuntimeError, match="CUDA"):
            native.register_mem(tp.ones(4))
        assert native.error() == ""
    finally:
        dist.destroy_process_group()


def _registered_memory_worker(rank):
    comm = dist.group.WORLD.comm
    if not comm.supports_tensor_alloc():
        return
    device = tp.device("cuda", tp.cuda.current_device())
    pool = tp.cuda.MemPool(tp.cuda.NCCLMemAllocator(), no_split=True)
    with tp.cuda.use_mem_pool(pool, device=device):
        buffer = tp.full((16,), float(rank + 1), dtype=tp.float32, device="cuda")

    handle = comm.register_mem(buffer)
    dist.all_reduce(buffer)
    assert buffer.tolist() == [3.0] * 16
    comm.deregister_mem(handle)

    comm.register_mem_pool(pool)
    dist.all_reduce(buffer)
    assert buffer.tolist() == [6.0] * 16
    comm.deregister_mem_pool(pool)
    assert comm.error() == ""


def test_two_rank_registered_memory(tmp_path):
    _needs_two_gpus()
    if not all(tp.cuda.can_device_access_peer(i, 1 - i) for i in range(2)):
        pytest.skip("Requires bidirectional peer access")
    run_workers(tmp_path, _registered_memory_worker)
