"""Tests for Next-Gen MPS Profiler (MTL4CounterHeap + profile_memory) and
native C++ ProcessGroupTB (Thunderbolt 5 RDMA / POSIX TCP) distributed backend.

Distributed tests execute live via multi-process loopback on MPS (when Apple
Silicon MPS is available) and CPU (on Linux CI / workstations). MPS profiler
tests run live on Apple Silicon MPS and skip cleanly on non-MPS hosts.
"""

from __future__ import annotations

import datetime as dt
import json
import multiprocessing as mp
import os
from pathlib import Path
import socket
import tempfile

import pytest
import tensorplay as tp
import tensorplay.distributed as dist
from tensorplay.distributed.device_mesh import DeviceMesh, init_device_mesh
import tensorplay.nn as nn
from tensorplay.nn.parallel import DistributedDataParallel as DDP
from tensorplay.profiler import ProfilerActivity, profile


def _mps_available() -> bool:
    mps = getattr(tp, "mps", None)
    return bool(mps is not None and callable(getattr(mps, "is_available", None)) and mps.is_available())


def _active_test_device() -> str:
    return "mps" if _mps_available() else "cpu"


def _free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind(("127.0.0.1", 0))
        return int(s.getsockname()[1])


def _spawn_workers(worker_fn, world_size: int, extra_args: tuple = ()) -> list:
    ctx = mp.get_context("spawn")
    q = ctx.Queue()
    port = _free_port()
    procs = [
        ctx.Process(
            target=worker_fn,
            args=(rank, world_size, port, q, *extra_args),
        )
        for rank in range(world_size)
    ]
    for p in procs:
        p.start()
    for p in procs:
        p.join(timeout=60)
    results = {}
    while not q.empty():
        rank, payload = q.get()
        results[rank] = payload
    for idx, p in enumerate(procs):
        if p.is_alive():
            p.terminate()
            p.join(timeout=5)
            raise AssertionError(f"worker rank {idx} timed out")
        assert p.exitcode == 0, f"worker rank {idx} failed with exitcode={p.exitcode}: {results.get(idx)}"
    return [results.get(r) for r in range(world_size)]


# ---------------------------------------------------------------------------
# 1. Native C++ ProcessGroupTB Registration & Helpers
# ---------------------------------------------------------------------------


def test_tb_backend_registration_and_metadata() -> None:
    if not dist.is_tb_available():
        pytest.skip("ProcessGroupTB not compiled in this build")
    assert dist.is_available() is True
    assert dist.is_backend_available("tb") is True
    assert dist.is_backend_available("mps") is True
    assert dist.is_backend_available("metal") is True
    assert dist.get_default_backend_for_device("mps") == "tb"

    pg_tb = tp._C._distributed.ProcessGroupTB
    assert pg_tb.page_aligned_size(1) == 16384
    assert pg_tb.page_aligned_size(16384) == 16384
    assert pg_tb.page_aligned_size(16385) == 32768
    assert pg_tb.select_stripe_count(8192, 4) == 1
    assert pg_tb.select_stripe_count(128 * 1024, 4) == 4
    assert pg_tb.select_stripe_count(128 * 1024, 8) == 4
    assert isinstance(pg_tb.is_rdma_available(), bool)
    assert isinstance(pg_tb.probe_rdma_devices(), list)


# ---------------------------------------------------------------------------
# 2. Multi-Rank Collectives, P2P, Async Work & Objects over ProcessGroupTB
# ---------------------------------------------------------------------------


def _worker_two_rank_collectives(
    rank: int, world_size: int, port: int, q, device_name: str
) -> None:
    try:
        os.environ["MASTER_ADDR"] = "127.0.0.1"
        os.environ["MASTER_PORT"] = str(port)
        dist.init_process_group(
            backend="tb",
            rank=rank,
            world_size=world_size,
            timeout=dt.timedelta(seconds=30),
        )
        device = tp.device(device_name)
        assert dist.get_rank() == rank
        assert dist.get_world_size() == world_size
        assert dist.get_backend() == "tb"

        # 1. all_reduce across FP32, FP16, BF16, Int64, Int32, Bool
        for dtype, atol in (
            (tp.float32, 1e-5),
            (tp.float16, 1e-2),
            (tp.bfloat16, 2e-2),
        ):
            t_sum = tp.full((2, 64), float(rank + 1), dtype=dtype, device=device)
            dist.all_reduce(t_sum, op=dist.ReduceOp.SUM)
            assert tp.allclose(
                t_sum.cpu().float(), tp.full((2, 64), 3.0), atol=atol
            )

            t_avg = tp.full((2, 64), float(rank + 1), dtype=dtype, device=device)
            dist.all_reduce(t_avg, op=dist.ReduceOp.AVG)
            assert tp.allclose(
                t_avg.cpu().float(), tp.full((2, 64), 1.5), atol=atol
            )

            t_max = tp.full((16,), float(rank + 1) * 2.0, dtype=dtype, device=device)
            dist.all_reduce(t_max, op=dist.ReduceOp.MAX)
            assert tp.allclose(
                t_max.cpu().float(), tp.full((16,), 4.0), atol=atol
            )

            t_min = tp.full((16,), float(rank + 1) * 2.0, dtype=dtype, device=device)
            dist.all_reduce(t_min, op=dist.ReduceOp.MIN)
            assert tp.allclose(
                t_min.cpu().float(), tp.full((16,), 2.0), atol=atol
            )

        t_i64 = tp.tensor([rank + 2, rank + 5], dtype=tp.int64, device=device)
        dist.all_reduce(t_i64, op=dist.ReduceOp.PRODUCT)
        assert t_i64.cpu().tolist() == [6, 30]

        t_i32 = tp.tensor([rank + 10, rank + 20], dtype=tp.int32, device=device)
        dist.all_reduce(t_i32, op=dist.ReduceOp.SUM)
        assert t_i32.cpu().tolist() == [21, 41]

        t_bool = tp.tensor([rank == 0, False, True], dtype=tp.bool, device=device)
        dist.all_reduce(t_bool, op=dist.ReduceOp.SUM)
        assert t_bool.cpu().tolist() == [True, False, True]

        # 2. broadcast (from rank 0 and rank 1)
        b0 = tp.full((4, 8), 7.5 if rank == 0 else 0.0, dtype=tp.float32, device=device)
        dist.broadcast(b0, src=0)
        assert tp.allclose(b0.cpu(), tp.full((4, 8), 7.5))

        b1 = tp.full((4, 8), 3.25 if rank == 1 else -1.0, dtype=tp.float32, device=device)
        dist.broadcast(b1, src=1)
        assert tp.allclose(b1.cpu(), tp.full((4, 8), 3.25))

        # 3. reduce to rank 0
        r_t = tp.full((8,), float(rank + 1), dtype=tp.float32, device=device)
        dist.reduce(r_t, dst=0, op=dist.ReduceOp.SUM)
        if rank == 0:
            assert tp.allclose(r_t.cpu(), tp.full((8,), 3.0))

        # 4. all_gather_into_tensor & all_gather
        ag_in = tp.full((3, 4), float(rank + 1), dtype=tp.float32, device=device)
        ag_out = tp.empty((6, 4), dtype=tp.float32, device=device)
        dist.all_gather_into_tensor(ag_out, ag_in)
        assert tp.allclose(ag_out.cpu()[:3], tp.full((3, 4), 1.0))
        assert tp.allclose(ag_out.cpu()[3:], tp.full((3, 4), 2.0))

        ag_list = [tp.empty((3, 4), dtype=tp.float32, device=device) for _ in range(2)]
        dist.all_gather(ag_list, ag_in)
        assert tp.allclose(ag_list[0].cpu(), tp.full((3, 4), 1.0))
        assert tp.allclose(ag_list[1].cpu(), tp.full((3, 4), 2.0))

        # 5. reduce_scatter_tensor & reduce_scatter
        rs_in = tp.tensor(
            [1.0 + rank, 2.0 + rank, 10.0 + rank, 20.0 + rank],
            dtype=tp.float32,
            device=device,
        )
        rs_out = tp.empty((2,), dtype=tp.float32, device=device)
        dist.reduce_scatter_tensor(rs_out, rs_in, op=dist.ReduceOp.SUM)
        expected_rs = [3.0, 5.0] if rank == 0 else [21.0, 41.0]
        assert tp.allclose(rs_out.cpu(), tp.tensor(expected_rs))

        # 6. scatter & gather
        sc_out = tp.empty((2,), dtype=tp.float32, device=device)
        sc_in = (
            [
                tp.tensor([11.0, 12.0], dtype=tp.float32, device=device),
                tp.tensor([21.0, 22.0], dtype=tp.float32, device=device),
            ]
            if rank == 0
            else None
        )
        dist.scatter(sc_out, scatter_list=sc_in, src=0)
        assert tp.allclose(
            sc_out.cpu(), tp.tensor([11.0, 12.0] if rank == 0 else [21.0, 22.0])
        )

        g_list = (
            [tp.empty((2,), dtype=tp.float32, device=device) for _ in range(2)]
            if rank == 0
            else None
        )
        dist.gather(sc_out, gather_list=g_list, dst=0)
        if rank == 0:
            assert tp.allclose(g_list[0].cpu(), tp.tensor([11.0, 12.0]))
            assert tp.allclose(g_list[1].cpu(), tp.tensor([21.0, 22.0]))

        # 7. all_to_all_single (equal & unequal splits)
        a2a_in = tp.tensor(
            [[rank * 10 + 1, rank * 10 + 2], [rank * 10 + 3, rank * 10 + 4]],
            dtype=tp.int64,
            device=device,
        )
        a2a_out = tp.empty_like(a2a_in)
        dist.all_to_all_single(a2a_out, a2a_in)
        expected_a2a = [[1, 2], [11, 12]] if rank == 0 else [[3, 4], [13, 14]]
        assert a2a_out.cpu().tolist() == expected_a2a

        # 8. P2P send/recv + async Work handle (.wait(), .is_completed(), .get_future())
        p2p_send = tp.tensor([float(rank + 100), float(rank + 200)], dtype=tp.float32, device=device)
        p2p_recv = tp.empty((2,), dtype=tp.float32, device=device)
        if rank == 0:
            dist.send(p2p_send, dst=1, tag=42)
            dist.recv(p2p_recv, src=1, tag=43)
            assert tp.allclose(p2p_recv.cpu(), tp.tensor([101.0, 201.0]))
        else:
            dist.recv(p2p_recv, src=0, tag=42)
            assert tp.allclose(p2p_recv.cpu(), tp.tensor([100.0, 200.0]))
            dist.send(p2p_send, dst=0, tag=43)

        async_t = tp.full((8,), float(rank + 1), dtype=tp.float32, device=device)
        work = dist.all_reduce(async_t, op=dist.ReduceOp.SUM, async_op=True)
        fut = work.get_future()
        res_tensors = fut.wait()
        assert work.is_completed() is True
        assert len(res_tensors) == 1
        assert tp.allclose(async_t.cpu(), tp.full((8,), 3.0))

        # 9. batch_isend_irecv (simultaneous bidirectional P2P without deadlock)
        peer = 1 - rank
        b_send = tp.full((32,), float(rank + 10), dtype=tp.float16, device=device)
        b_recv = tp.empty((32,), dtype=tp.float16, device=device)
        works = dist.batch_isend_irecv(
            [
                dist.P2POp(dist.isend, b_send, peer, tag=77),
                dist.P2POp(dist.irecv, b_recv, peer, tag=77),
            ]
        )
        for w in works:
            w.wait()
        assert tp.allclose(b_recv.cpu().float(), tp.full((32,), float(peer + 10)), atol=1e-2)

        # 10. Large pipelined chunked AllReduce (>= 512 KiB) across FP16, BF16, FP32
        for dtype, n_elems, atol in (
            (tp.float16, 262144, 1e-2),   # 512 KiB
            (tp.bfloat16, 262144, 2e-2),  # 512 KiB
            (tp.float32, 131072, 1e-5),   # 512 KiB
        ):
            big = tp.full((n_elems,), float(rank + 1) * 0.5, dtype=dtype, device=device)
            dist.all_reduce(big, op=dist.ReduceOp.SUM)
            assert tp.allclose(big.cpu().float(), tp.full((n_elems,), 1.5), atol=atol)

        # 11. Object collectives, monitored_barrier & native transport telemetry
        obj_box = [{"rank0_payload": [1, 2, 3]} if rank == 0 else None]
        dist.broadcast_object_list(obj_box, src=0)
        assert obj_box[0] == {"rank0_payload": [1, 2, 3]}

        gathered_objs = [None, None]
        dist.all_gather_object(gathered_objs, f"node-{rank}")
        assert gathered_objs == ["node-0", "node-1"]

        stats = dist.get_tb_transport_stats()
        assert stats is not None
        assert stats["active_transport"] in ("tb_tcp", "tb_rdma")
        assert stats["all_reduces"] >= 1
        assert stats["bytes_sent"] > 0
        assert stats["bytes_received"] > 0

        dist.monitored_barrier(timeout=dt.timedelta(seconds=15), wait_all_ranks=True)
        dist.barrier()
        dist.destroy_process_group()
        q.put((rank, "ok"))
    except Exception as exc:
        q.put((rank, f"ERROR: {type(exc).__name__}: {exc}"))
        raise


def test_tb_two_rank_collectives() -> None:
    if not dist.is_tb_available():
        pytest.skip("ProcessGroupTB not compiled in this build")
    res = _spawn_workers(_worker_two_rank_collectives, 2, (_active_test_device(),))
    assert res == ["ok", "ok"]


# ---------------------------------------------------------------------------
# 3. 3-Rank Ring AllReduce, "mps" Backend Alias & DeviceMesh
# ---------------------------------------------------------------------------


def _worker_three_rank_ring_and_mesh(
    rank: int, world_size: int, port: int, q, device_name: str
) -> None:
    try:
        os.environ["MASTER_ADDR"] = "127.0.0.1"
        os.environ["MASTER_PORT"] = str(port)
        # Exercise the "mps" backend alias -> native ProcessGroupTB
        dist.init_process_group(
            backend="mps",
            rank=rank,
            world_size=world_size,
            timeout=dt.timedelta(seconds=30),
        )
        device = tp.device(device_name)

        # Small tensor (direct 1-RTT path) + large tensor (>= 128 KiB Ring AllReduce!)
        small_bf16 = tp.full((16,), float(rank + 1), dtype=tp.bfloat16, device=device)
        dist.all_reduce(small_bf16, op=dist.ReduceOp.SUM)
        assert tp.allclose(small_bf16.cpu().float(), tp.full((16,), 6.0), atol=2e-2)

        large_f32 = tp.full((65536,), float(rank + 1), dtype=tp.float32, device=device)  # 256 KiB
        dist.all_reduce(large_f32, op=dist.ReduceOp.AVG)
        assert tp.allclose(large_f32.cpu(), tp.full((65536,), 2.0), atol=1e-5)

        # 3-rank DeviceMesh + subgroup collective
        mesh = init_device_mesh(device_name, (world_size,), mesh_dim_names=("dp",))
        assert isinstance(mesh, DeviceMesh)
        assert mesh.device_type == device_name
        assert mesh.get_local_rank("dp") == rank
        assert mesh.get_coordinate() == (rank,)
        dp_group = mesh.get_group("dp")

        mesh_t = tp.full((4,), float(rank + 1), dtype=tp.float32, device=device)
        dist.all_reduce(mesh_t, op=dist.ReduceOp.SUM, group=dp_group)
        assert tp.allclose(mesh_t.cpu(), tp.full((4,), 6.0))

        # 3-rank all_gather_into_tensor & reduce_scatter_tensor
        ag_in = tp.full((2, 4), float(rank + 1), dtype=tp.float32, device=device)
        ag_out = tp.empty((6, 4), dtype=tp.float32, device=device)
        dist.all_gather_into_tensor(ag_out, ag_in, group=dp_group)
        for r in range(3):
            assert tp.allclose(ag_out.cpu()[r * 2 : (r + 1) * 2], tp.full((2, 4), float(r + 1)))

        rs_in = tp.tensor([float(r + 1) * (rank + 1) for r in range(3)], dtype=tp.float32, device=device)
        rs_out = tp.empty((1,), dtype=tp.float32, device=device)
        dist.reduce_scatter_tensor(rs_out, rs_in, op=dist.ReduceOp.SUM, group=dp_group)
        assert tp.allclose(rs_out.cpu(), tp.tensor([float(rank + 1) * 6.0]))

        dist.barrier()
        dist.destroy_process_group()
        q.put((rank, "ok"))
    except Exception as exc:
        q.put((rank, f"ERROR: {type(exc).__name__}: {exc}"))
        raise


def test_tb_three_rank_ring_and_mesh() -> None:
    if not dist.is_tb_available():
        pytest.skip("ProcessGroupTB not compiled in this build")
    res = _spawn_workers(_worker_three_rank_ring_and_mesh, 3, (_active_test_device(),))
    assert res == ["ok", "ok", "ok"]


def _worker_four_rank_ring_and_2d_mesh(
    rank: int, world_size: int, port: int, q, device_name: str
) -> None:
    try:
        os.environ["MASTER_ADDR"] = "127.0.0.1"
        os.environ["MASTER_PORT"] = str(port)
        os.environ["TP_TB_TRANSPORT"] = "tcp"
        dist.init_process_group(
            backend="tb",
            rank=rank,
            world_size=world_size,
            timeout=dt.timedelta(seconds=30),
        )
        device = tp.device(device_name)

        # 4-rank small 1-RTT full-mesh (8 KiB BF16) + large chunked Ring (512 KiB FP16/BF16/FP32)
        small_bf16 = tp.full((4096,), float(rank + 1), dtype=tp.bfloat16, device=device)
        dist.all_reduce(small_bf16, op=dist.ReduceOp.SUM)
        assert tp.allclose(small_bf16.cpu().float(), tp.full((4096,), 10.0), atol=2e-2)

        for dtype, n_elems, atol in (
            (tp.float16, 262144, 2e-2),
            (tp.bfloat16, 262144, 5e-2),
            (tp.float32, 131072, 1e-4),
        ):
            large = tp.full((n_elems,), float(rank + 1) * 0.25, dtype=dtype, device=device)
            dist.all_reduce(large, op=dist.ReduceOp.SUM)
            assert tp.allclose(large.cpu().float(), tp.full((n_elems,), 2.5), atol=atol)

        # 2x2 Hybrid ("pp", "tp") DeviceMesh over ProcessGroupTB
        mesh = init_device_mesh(device_name, (2, 2), mesh_dim_names=("pp", "tp"))
        pp_rank, tp_rank = mesh.get_coordinate()
        assert pp_rank == rank // 2 and tp_rank == rank % 2
        tp_group = mesh.get_group("tp")
        pp_group = mesh.get_group("pp")

        t_tp = tp.full((16,), float(rank + 1), dtype=tp.float32, device=device)
        dist.all_reduce(t_tp, op=dist.ReduceOp.SUM, group=tp_group)
        expected_tp = 3.0 if pp_rank == 0 else 7.0
        assert tp.allclose(t_tp.cpu(), tp.full((16,), expected_tp), atol=1e-5)

        t_pp = tp.full((16,), float(rank + 1), dtype=tp.float32, device=device)
        dist.all_reduce(t_pp, op=dist.ReduceOp.SUM, group=pp_group)
        expected_pp = 4.0 if tp_rank == 0 else 6.0
        assert tp.allclose(t_pp.cpu(), tp.full((16,), expected_pp), atol=1e-5)

        dist.barrier()
        dist.destroy_process_group()
        q.put((rank, "ok"))
    except Exception as exc:
        q.put((rank, f"ERROR: {type(exc).__name__}: {exc}"))
        raise


def test_tb_four_rank_ring_and_2d_mesh() -> None:
    if not dist.is_tb_available():
        pytest.skip("ProcessGroupTB not compiled in this build")
    res = _spawn_workers(_worker_four_rank_ring_and_2d_mesh, 4, (_active_test_device(),))
    assert res == ["ok", "ok", "ok", "ok"]


# ---------------------------------------------------------------------------
# 4. 2-Rank DistributedDataParallel Training Step over ProcessGroupTB
# ---------------------------------------------------------------------------


def _worker_ddp_step(
    rank: int, world_size: int, port: int, q, device_name: str
) -> None:
    try:
        os.environ["MASTER_ADDR"] = "127.0.0.1"
        os.environ["MASTER_PORT"] = str(port)
        dist.init_process_group(
            backend="tb",
            rank=rank,
            world_size=world_size,
            timeout=dt.timedelta(seconds=30),
        )
        device = tp.device(device_name)

        # Deliberately different per-rank init seeds so DDP initial broadcast is verified
        tp.manual_seed(100 + rank)
        model = nn.Sequential(
            nn.Linear(16, 32),
            nn.ReLU(),
            nn.Linear(32, 8),
        ).to(device)
        ddp_model = DDP(model)

        opt = tp.optim.SGD(ddp_model.parameters(), lr=0.05)

        # Distinct per-rank inputs -> gradients differ per rank and must be averaged
        tp.manual_seed(200 + rank)
        x = tp.randn((4, 16), device=device)
        target = tp.randn((4, 8), device=device)

        opt.zero_grad()
        out = ddp_model(x)
        loss = ((out - target) ** 2).mean()
        loss.backward()
        opt.step()

        if device_name == "mps":
            tp.mps.synchronize()

        # Verify all ranks converged to identical weights after the DDP step
        flat_params = tp.cat([p.detach().cpu().reshape(-1) for p in ddp_model.parameters()])
        gathered = [tp.empty_like(flat_params) for _ in range(world_size)]
        dist.all_gather(gathered, flat_params)
        assert tp.allclose(gathered[0], gathered[1], atol=1e-5)

        dist.barrier()
        dist.destroy_process_group()
        q.put((rank, float(loss.detach().cpu().item())))
    except Exception as exc:
        q.put((rank, f"ERROR: {type(exc).__name__}: {exc}"))
        raise


def test_tb_two_rank_ddp_training_step() -> None:
    if not dist.is_tb_available():
        pytest.skip("ProcessGroupTB not compiled in this build")
    losses = _spawn_workers(_worker_ddp_step, 2, (_active_test_device(),))
    assert all(isinstance(v, float) and v > 0.0 for v in losses)


# ---------------------------------------------------------------------------
# 5. Next-Gen MPS Profiler (MTL4CounterHeap + profile_memory + Graph Replay)
# ---------------------------------------------------------------------------


@pytest.mark.skipif(not _mps_available(), reason="Requires Apple Silicon MPS")
def test_mps_profiler_gpu_timings_memory_and_chrome_trace(tmp_path: Path) -> None:
    # Warm up Metal pipelines before profiling
    a = tp.randn((256, 256), device="mps")
    b = tp.randn((256, 256), device="mps")
    _ = a @ b
    tp.mps.synchronize()

    with profile(
        activities=[ProfilerActivity.CPU, ProfilerActivity.MPS],
        record_shapes=True,
        profile_memory=True,
    ) as prof:
        x = tp.randn((512, 512), device="mps")
        y = tp.randn((512, 512), device="mps")
        z = (x @ y).relu()
        tp.mps.synchronize()
        del x, y, z

    assert prof.gpu_timed_events > 0
    assert len(prof.mem_events) > 0

    # Verify both MPS alloc and free events were recorded on device 0
    mps_allocs = [e for e in prof.mem_events if e[3] is True and e[4] is True and e[5] == 0]
    mps_frees = [e for e in prof.mem_events if e[3] is False and e[4] is True and e[5] == 0]
    assert len(mps_allocs) > 0
    assert len(mps_frees) > 0

    total_bytes, peak_bytes, timeline = prof.memory_summary()
    assert total_bytes >= 512 * 512 * 4 * 2
    assert peak_bytes > 0
    assert len(timeline) >= 2

    # Export and validate Chrome trace JSON
    trace_path = tmp_path / "mps_prof_trace.json"
    prof.export_chrome_trace(str(trace_path))
    data = json.loads(trace_path.read_text(encoding="utf-8"))
    trace_events = data.get("traceEvents", data) if isinstance(data, dict) else data
    assert any(ev.get("name") == "[memory]" for ev in trace_events)
    assert len(trace_events) > len(mps_allocs)


@pytest.mark.skipif(not _mps_available(), reason="Requires Apple Silicon MPS")
def test_mps_profiler_metal4_graph_replay() -> None:
    if not tp.accelerator.is_graph_supported("mps"):
        pytest.skip("MPS Graph capture not supported on this host")

    x_static = tp.randn((128, 128), device="mps")
    w = tp.randn((128, 128), device="mps")
    # Warmup
    ref = (x_static @ w).relu()
    tp.mps.synchronize()

    g = tp.accelerator.Graph(device="mps")
    with tp.accelerator.graph(g):
        y_static = (x_static @ w).relu()
    tp.mps.synchronize()

    with profile(
        activities=[ProfilerActivity.CPU, ProfilerActivity.MPS],
        profile_memory=True,
    ) as prof:
        for _ in range(3):
            g.replay()
        tp.mps.synchronize()

    assert tp.allclose(y_static.cpu(), ref.cpu(), atol=1e-4)
    # Profiling graph replay must not deadlock or corrupt output
    assert prof.events is not None


@pytest.mark.skipif(not _mps_available(), reason="Requires Apple Silicon MPS")
def test_mps_profiler_memory_toggle_isolation() -> None:
    # Session with profile_memory=False must emit zero memory events
    with profile(
        activities=[ProfilerActivity.CPU, ProfilerActivity.MPS],
        profile_memory=False,
    ) as prof_off:
        t = tp.empty((256, 256), device="mps")
        t.zero_()
        tp.mps.synchronize()
        del t
    assert len(prof_off.mem_events) == 0

    # Immediately following session with profile_memory=True must capture fresh events
    with profile(
        activities=[ProfilerActivity.CPU, ProfilerActivity.MPS],
        profile_memory=True,
    ) as prof_on:
        t = tp.empty((256, 256), device="mps")
        t.zero_()
        tp.mps.synchronize()
        del t
    assert len(prof_on.mem_events) > 0


@pytest.mark.skipif(not _mps_available(), reason="Requires Apple Silicon MPS")
def test_mps_pinned_memory_and_async_copy() -> None:
    pinned = tp.empty((256, 256), dtype=tp.float32, pin_memory=True)
    assert pinned.device.type == "cpu"
    assert pinned.is_pinned() is True
    assert pinned.data_ptr() % 16384 == 0

    src_cpu = tp.randn((256, 256), dtype=tp.float32)
    pinned.copy_(src_cpu)
    pinned2 = src_cpu.pin_memory()
    assert pinned2.is_pinned() is True
    assert tp.allclose(pinned2, src_cpu)

    dst_mps = tp.empty((256, 256), dtype=tp.float32, device="mps")
    dst_mps.copy_(pinned, non_blocking=True)
    tp.mps.synchronize()
    assert tp.allclose(dst_mps.cpu(), src_cpu)
