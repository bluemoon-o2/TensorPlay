# Copyright 2026 TensorPlay Authors
# SPDX-License-Identifier: Apache-2.0
"""Unit tests for synchronous Gloo P2P send/recv and inline barrier fast paths."""

import multiprocessing as mp
import os
import socket

import pytest
import tensorplay as tp
import tensorplay.distributed as dist


def _free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind(("127.0.0.1", 0))
        return int(s.getsockname()[1])


def _gloo_sync_worker(rank: int, world_size: int, port: int, result_q) -> None:
    os.environ["MASTER_ADDR"] = "127.0.0.1"
    os.environ["MASTER_PORT"] = str(port)
    dist.init_process_group(backend="gloo", rank=rank, world_size=world_size)
    try:
        peer = 1 - rank

        # 1. Repeated synchronous send/recv must not accumulate retained P2P works.
        send_t = tp.full((2, 4, 16, 8), float(rank + 1), dtype=tp.float32)
        recv_t = tp.empty_like(send_t)
        for step in range(20):
            if rank == 0:
                dist.send(send_t, dst=peer, tag=step)
                src = dist.recv(recv_t, src=peer, tag=step)
            else:
                src = dist.recv(recv_t, src=peer, tag=step)
                dist.send(send_t, dst=peer, tag=step)
            assert src == peer
            assert (recv_t - float(peer + 1)).abs().max().item() == 0.0

        # 2. Non-contiguous tensor sync send/recv.
        base = tp.arange(64, dtype=tp.float32).reshape(8, 8) + float(rank * 100)
        nc_send = base.t()
        assert not nc_send.is_contiguous()
        nc_recv = tp.empty((8, 8), dtype=tp.float32).t()
        assert not nc_recv.is_contiguous()
        if rank == 0:
            dist.send(nc_send, dst=peer, tag=99)
            dist.recv(nc_recv, src=peer, tag=99)
        else:
            dist.recv(nc_recv, src=peer, tag=99)
            dist.send(nc_send, dst=peer, tag=99)
        want_nc = (tp.arange(64, dtype=tp.float32).reshape(8, 8) + float(peer * 100)).t()
        assert (nc_recv - want_nc).abs().max().item() == 0.0

        # 3. Anysource synchronous recv.
        any_send = tp.tensor([float(rank + 7)], dtype=tp.float32)
        any_recv = tp.zeros(1, dtype=tp.float32)
        if rank == 0:
            dist.send(any_send, dst=peer, tag=101)
            src_any = dist.recv(any_recv, tag=101)
        else:
            src_any = dist.recv(any_recv, tag=101)
            dist.send(any_send, dst=peer, tag=101)
        assert src_any == peer
        assert any_recv.item() == float(peer + 7)

        # 4. Inline barrier after async collective waits for prior work cleanly.
        ar_t = tp.full((16,), float(rank + 1), dtype=tp.float32)
        work = dist.all_reduce(ar_t, async_op=True)
        dist.barrier()
        assert work.is_completed()
        assert (ar_t - 3.0).abs().max().item() == 0.0

        # 5. Async barrier still returns a valid Work handle.
        bwork = dist.barrier(async_op=True)
        assert bwork is not None
        bwork.wait()

        # Verify no unbounded P2P work retention from sync calls.
        pg = dist.distributed_core._world_group
        retained = len(pg._pending_p2p_works) if pg is not None else 0
        result_q.put((rank, True, retained, ""))
    except Exception as exc:
        result_q.put((rank, False, -1, f"{type(exc).__name__}: {exc}"))
    finally:
        dist.destroy_process_group()


def test_gloo_sync_p2p_and_barrier():
    if not dist.is_gloo_available():
        pytest.skip("Gloo backend not available")
    ctx = mp.get_context("spawn")
    q = ctx.Queue()
    port = _free_port()
    procs = [ctx.Process(target=_gloo_sync_worker, args=(r, 2, port, q)) for r in range(2)]
    for p in procs:
        p.start()
    for p in procs:
        p.join(timeout=30)
        assert p.exitcode == 0

    results = [q.get(timeout=5) for _ in range(2)]
    for rank, ok, retained, err in results:
        assert ok, f"rank {rank} failed: {err}"
        assert retained == 0, f"rank {rank} leaked {retained} sync P2P works"
