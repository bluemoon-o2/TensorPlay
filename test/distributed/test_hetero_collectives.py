"""Multi-process tests for the ``"hetero"`` cross-accelerator collective bridge.

Exercises:
1. Transport plugin registration, priority ordering, and unregistration.
2. Real 2-process heterogeneous collectives using ``FileStore`` + Gloo host
   staging:
   - CPU + CPU (always runs)
   - CUDA (Rank 0) + CPU (Rank 1) when a CUDA device is present locally,
     verifying genuine cross-device-family ``all_reduce`` (sync + async),
     ``broadcast``, ``all_gather``, ``all_gather_into_tensor``,
     ``reduce_scatter_tensor``, ``all_to_all_single``, ``send``/``recv``,
     ``barrier``, ``get_hetero_stats()`` telemetry, and gradient sync.
"""

from __future__ import annotations

import multiprocessing as mp
import os
from pathlib import Path

import pytest

import tensorplay as tp
import tensorplay.distributed as dist

pytestmark = pytest.mark.skipif(
    not dist.is_available() or not dist.is_gloo_available(),
    reason="distributed Gloo runtime required for hetero backend tests",
)


def test_hetero_backend_registered_and_transport_priority():
    assert dist.is_backend_available("hetero")
    assert "gloo_host_staged" in dist.list_hetero_transports()

    def _dummy_factory(pg, store, rank, world_size):
        raise RuntimeError("dummy")

    dist.register_hetero_transport("mock_rdma_high", _dummy_factory, priority=100)
    try:
        transports = dist.list_hetero_transports()
        assert transports[0] == "mock_rdma_high"
        assert "gloo_host_staged" in transports
    finally:
        dist.unregister_hetero_transport("mock_rdma_high")

    assert "mock_rdma_high" not in dist.list_hetero_transports()


def _hetero_worker(
    rank: int,
    world_size: int,
    store_path: str,
    device_str: str,
    result_queue: mp.Queue,
) -> None:
    try:
        os.environ["TP_HETERO_LOCAL_DEVICE"] = device_str.split(":", 1)[0]
        store = dist.FileStore(store_path, world_size)
        dist.init_process_group(
            backend="hetero",
            store=store,
            rank=rank,
            world_size=world_size,
        )
        try:
            dev = tp.device(device_str)

            # 1. Synchronous all_reduce (SUM)
            t = tp.full((4, 4), float(rank + 1), dtype=tp.float32, device=dev)
            dist.all_reduce(t, op=dist.ReduceOp.SUM)
            expected_sum = float(sum(range(1, world_size + 1)))
            assert tp.allclose(t.cpu(), tp.full((4, 4), expected_sum))

            # 2. Asynchronous all_reduce (SUM)
            t_async = tp.full((8,), float(rank + 2), dtype=tp.float32, device=dev)
            work = dist.all_reduce(t_async, op=dist.ReduceOp.SUM, async_op=True)
            assert work is not None
            work.wait()
            assert tp.allclose(
                t_async.cpu(),
                tp.full((8,), float(sum(r + 2 for r in range(world_size)))),
            )

            # 3. Broadcast from rank 0
            b = (
                tp.arange(6, dtype=tp.float32, device=dev) + 10.0
                if rank == 0
                else tp.zeros(6, dtype=tp.float32, device=dev)
            )
            dist.broadcast(b, src=0)
            assert tp.allclose(b.cpu(), tp.arange(6, dtype=tp.float32) + 10.0)

            # 4. all_gather_into_tensor
            local_chunk = tp.full((3,), float(rank * 10 + 1), dtype=tp.float32, device=dev)
            gathered = tp.zeros(3 * world_size, dtype=tp.float32, device=dev)
            dist.all_gather_into_tensor(gathered, local_chunk)
            expected_g = tp.cat(
                [tp.full((3,), float(r * 10 + 1)) for r in range(world_size)]
            )
            assert tp.allclose(gathered.cpu(), expected_g)

            # 5. reduce_scatter_tensor
            rs_in = tp.cat(
                [tp.full((2,), float(r + 1), device=dev) for r in range(world_size)]
            )
            rs_out = tp.zeros(2, dtype=tp.float32, device=dev)
            dist.reduce_scatter_tensor(rs_out, rs_in, op=dist.ReduceOp.SUM)
            assert tp.allclose(
                rs_out.cpu(), tp.full((2,), float(world_size * (rank + 1)))
            )

            # 6. all_to_all_single
            a2a_in = tp.tensor(
                [float(rank * 10 + r) for r in range(world_size)],
                dtype=tp.float32,
                device=dev,
            )
            a2a_out = tp.zeros(world_size, dtype=tp.float32, device=dev)
            dist.all_to_all_single(a2a_out, a2a_in)
            expected_a2a = tp.tensor(
                [float(r * 10 + rank) for r in range(world_size)],
                dtype=tp.float32,
            )
            assert tp.allclose(a2a_out.cpu(), expected_a2a)

            # 7. Point-to-point send / recv
            p2p_val = tp.tensor([1.5, 2.5, 3.5], dtype=tp.float32, device=dev)
            if rank == 0:
                dist.send(p2p_val, dst=1, tag=7)
            else:
                recv_buf = tp.zeros(3, dtype=tp.float32, device=dev)
                dist.recv(recv_buf, src=0, tag=7)
                assert tp.allclose(recv_buf.cpu(), tp.tensor([1.5, 2.5, 3.5]))

            # 8. Heterogeneous gradient sync step
            w = tp.ones((4, 4), dtype=tp.float32, device=dev, requires_grad=True)
            x = tp.full((2, 4), float(rank + 1), dtype=tp.float32, device=dev)
            loss = (x @ w).sum()
            loss.backward()
            assert w.grad is not None
            dist.all_reduce(w.grad, op=dist.ReduceOp.SUM)
            # Each rank contributes 2 * (rank + 1) to every element of w.grad.
            expected_grad = float(sum(2 * (r + 1) for r in range(world_size)))
            assert tp.allclose(w.grad.cpu(), tp.full((4, 4), expected_grad))

            dist.barrier()
            stats = dist.get_hetero_stats()
            result_queue.put((rank, True, stats))
        finally:
            dist.destroy_process_group()
    except Exception as exc:
        import traceback

        result_queue.put((rank, False, f"{exc}\n{traceback.format_exc()}"))


def _run_two_rank(tmp_path: Path, devices: tuple[str, str]) -> dict[int, dict]:
    ctx = mp.get_context("spawn")
    queue: mp.Queue = ctx.Queue()
    store_path = str(tmp_path / "hetero_store")
    procs = [
        ctx.Process(
            target=_hetero_worker,
            args=(rank, 2, store_path, devices[rank], queue),
        )
        for rank in range(2)
    ]
    for p in procs:
        p.start()
    for p in procs:
        p.join(timeout=60)
        assert p.exitcode == 0, f"worker exited with code {p.exitcode}"

    outcomes: dict[int, dict] = {}
    for _ in range(2):
        rank, ok, payload = queue.get(timeout=10)
        assert ok, f"rank {rank} failed: {payload}"
        outcomes[rank] = payload
    return outcomes


def test_hetero_collectives_two_rank_cpu(tmp_path: Path):
    stats_by_rank = _run_two_rank(tmp_path, ("cpu", "cpu"))
    assert stats_by_rank[0]["transport"] == "gloo_host_staged"
    assert stats_by_rank[0]["collectives"] >= 9
    assert stats_by_rank[0]["rank_devices"] == {0: "cpu", 1: "cpu"}
    assert stats_by_rank[0]["is_heterogeneous_cluster"] is False


@pytest.mark.skipif(not tp.cuda.is_available(), reason="CUDA required for CUDA+CPU hetero test")
def test_hetero_collectives_cuda_plus_cpu(tmp_path: Path):
    stats_by_rank = _run_two_rank(tmp_path, ("cuda:0", "cpu"))
    rank0 = stats_by_rank[0]
    rank1 = stats_by_rank[1]
    assert rank0["is_heterogeneous_cluster"] is True
    assert rank1["is_heterogeneous_cluster"] is True
    assert rank0["rank_devices"] == {0: "cuda", 1: "cpu"}
    assert rank0["bytes_staged_d2h"] > 0
    assert rank0["bytes_staged_h2d"] > 0
    assert rank1["bytes_staged_d2h"] == 0
    assert rank1["bytes_staged_h2d"] == 0
