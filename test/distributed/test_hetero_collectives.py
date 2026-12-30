"""Multi-process tests for the native Layer-0 ``"hetero"`` distributed engine.

Exercises:
1. Native C++ ``ProcessGroupHetero`` registration, transport priority ordering,
   cross-rank transport intersection negotiation, and zero-link-dependency
   IB/RoCEv2/UCX RDMA capability probing.
2. Real 2-process heterogeneous collectives using ``FileStore`` + native C++
   ``ProcessGroupHetero`` (``transport == "native"``):
   - CPU + CPU (always runs)
   - CUDA (Rank 0) + CPU (Rank 1) when CUDA is available (pinned staging)
   - MPS (Rank 0) + CPU (Rank 1) when MPS is available (strict zero-copy)
3. C++ Layer-0 chunked async 3-stage pipeline (``chunk_bytes=64 KiB`` on a
   ``512 KiB`` tensor, verifying ``pipeline_chunks > 1`` and exact values).
4. Adaptive vectorized wire compression (``off``, ``int8``, ``fp8``, ``auto``):
   verifying ``bytes_wire_compressed < bytes_wire_raw`` (~2x on FP16/BF16,
   ~4x on FP32), non-128-multiple tail blocks, NaN/+Inf/-Inf/0 preservation,
   and numerical accuracy.
5. Native disaggregated KV-cache transfer (``dist.kv_send`` / ``dist.kv_recv``)
   across ``off`` (exact), ``int8``, and ``fp8`` codecs (sync & async).
6. Non-blocking elastic liveness (``dist.check_hetero_health``).
"""

from __future__ import annotations

import math
import multiprocessing as mp
import os
from pathlib import Path
from typing import Any

import pytest

import tensorplay as tp
import tensorplay.distributed as dist

pytestmark = pytest.mark.skipif(
    not dist.is_available() or not dist.is_hetero_available(),
    reason="native C++ ProcessGroupHetero runtime required for hetero tests",
)


def _has_mps() -> bool:
    mps_mod = getattr(tp, "mps", None)
    return mps_mod is not None and bool(mps_mod.is_available())


def _sync_device(device: tp.device) -> None:
    if device.type == "cuda":
        tp.cuda.synchronize()
    elif device.type == "mps":
        tp.mps.synchronize()


def _rel_l2_error(actual: tp.Tensor, expected: tp.Tensor) -> float:
    a = actual.to(tp.float32).cpu()
    e = expected.to(tp.float32).cpu()
    denom = float(tp.linalg.vector_norm(e).item())
    if denom == 0.0:
        return float((a - e).abs().max().item())
    return float(tp.linalg.vector_norm(a - e).item()) / denom


def _max_norm_error(actual: tp.Tensor, expected: tp.Tensor) -> float:
    a = actual.to(tp.float32).cpu()
    e = expected.to(tp.float32).cpu()
    scale = max(float(e.abs().max().item()), 1e-12)
    return float((a - e).abs().max().item()) / scale


def test_hetero_backend_registered_and_transport_priority() -> None:
    assert dist.is_hetero_available()
    assert dist.is_backend_available("hetero")
    transports = dist.list_hetero_transports()
    assert transports[0] == "native"

    def _dummy_factory(pg, store, rank, world_size):
        raise RuntimeError("dummy")

    dist.register_hetero_transport("mock_rdma_high", _dummy_factory, priority=100)
    try:
        updated = dist.list_hetero_transports()
        assert updated[0] == "mock_rdma_high"
        assert "native" in updated
    finally:
        dist.unregister_hetero_transport("mock_rdma_high")

    assert "mock_rdma_high" not in dist.list_hetero_transports()
    assert dist.list_hetero_transports()[0] == "native"


def test_hetero_transport_intersection_negotiation() -> None:
    from tensorplay.distributed.hetero import _negotiate_common_transports

    store = dist.HashStore()
    store.set("tp_hetero_meta/g0/transports/1", "native")
    chosen = _negotiate_common_transports(
        store,
        "g0",
        rank=0,
        world_size=2,
        local_names=["custom_rdma", "native"],
        timeout_s=5.0,
    )
    assert chosen == ["native"]


def test_probe_rdma_ucx_capabilities() -> None:
    caps = dist.probe_rdma_ucx_capabilities()
    assert isinstance(caps, dict)
    assert isinstance(caps["available"], bool)
    assert isinstance(caps["ibverbs_loaded"], bool)
    assert isinstance(caps["ucx_loaded"], bool)
    assert isinstance(caps["active_provider"], str)
    assert isinstance(caps["devices"], list)
    for dev in caps["devices"]:
        assert isinstance(dev, str)


def _init_worker_env(
    device_str: str,
    env_overrides: dict[str, str] | None,
) -> None:
    os.environ["TP_HETERO_LOCAL_DEVICE"] = device_str.split(":", 1)[0]
    for key in (
        "TP_HETERO_TRANSPORT",
        "TP_HETERO_CHUNK_BYTES",
        "TP_HETERO_WIRE_COMPRESS",
        "TP_HETERO_COMPRESS_ALLREDUCE",
        "TP_HETERO_PINNED",
    ):
        os.environ.pop(key, None)
    if env_overrides:
        for key, val in env_overrides.items():
            os.environ[key] = val


def _run_two_rank(
    tmp_path: Path,
    worker_fn,
    devices: tuple[str, str],
    env_overrides: dict[str, str] | None = None,
    extra_args: tuple[Any, ...] = (),
    timeout_s: float = 90.0,
) -> dict[int, Any]:
    ctx = mp.get_context("spawn")
    queue: mp.Queue = ctx.Queue()
    store_path = str(tmp_path / f"hetero_store_{worker_fn.__name__}")
    procs = [
        ctx.Process(
            target=worker_fn,
            args=(
                rank,
                2,
                store_path,
                devices[rank],
                env_overrides or {},
                queue,
                *extra_args,
            ),
        )
        for rank in range(2)
    ]
    for p in procs:
        p.start()
    for p in procs:
        p.join(timeout=timeout_s)
        if p.is_alive():
            p.terminate()
            p.join(timeout=5)
            pytest.fail(f"worker process timed out after {timeout_s}s")
        assert p.exitcode == 0, f"worker exited with code {p.exitcode}"

    outcomes: dict[int, Any] = {}
    for _ in range(2):
        rank, ok, payload = queue.get(timeout=10)
        assert ok, f"rank {rank} failed: {payload}"
        outcomes[rank] = payload
    return outcomes


# ---------------------------------------------------------------------------
# 1. Core Collectives + Health Check (CPU+CPU, CUDA+CPU, MPS+CPU)
# ---------------------------------------------------------------------------


def _core_collectives_worker(
    rank: int,
    world_size: int,
    store_path: str,
    device_str: str,
    env_overrides: dict[str, str],
    result_queue: mp.Queue,
) -> None:
    try:
        _init_worker_env(device_str, env_overrides)
        store = dist.FileStore(store_path, world_size)
        dist.init_process_group(
            backend="hetero",
            store=store,
            rank=rank,
            world_size=world_size,
        )
        try:
            dev = tp.device(device_str)
            dist.set_hetero_wire_compress("off")

            # 1. Synchronous all_reduce (SUM)
            t = tp.full((4, 4), float(rank + 1), dtype=tp.float32, device=dev)
            dist.all_reduce(t, op=dist.ReduceOp.SUM)
            _sync_device(dev)
            expected_sum = float(sum(range(1, world_size + 1)))
            assert tp.allclose(t.cpu(), tp.full((4, 4), expected_sum))

            # 2. Asynchronous all_reduce (SUM)
            t_async = tp.full((8,), float(rank + 2), dtype=tp.float32, device=dev)
            work = dist.all_reduce(t_async, op=dist.ReduceOp.SUM, async_op=True)
            assert work is not None
            work.wait()
            _sync_device(dev)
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
            _sync_device(dev)
            assert tp.allclose(b.cpu(), tp.arange(6, dtype=tp.float32) + 10.0)

            # 4. all_gather_into_tensor
            local_chunk = tp.full(
                (3,), float(rank * 10 + 1), dtype=tp.float32, device=dev
            )
            gathered = tp.zeros(3 * world_size, dtype=tp.float32, device=dev)
            dist.all_gather_into_tensor(gathered, local_chunk)
            _sync_device(dev)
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
            _sync_device(dev)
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
            _sync_device(dev)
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
                _sync_device(dev)
                assert tp.allclose(recv_buf.cpu(), tp.tensor([1.5, 2.5, 3.5]))

            # 8. Heterogeneous gradient sync step
            w = tp.ones((4, 4), dtype=tp.float32, device=dev, requires_grad=True)
            x = tp.full((2, 4), float(rank + 1), dtype=tp.float32, device=dev)
            loss = (x @ w).sum()
            loss.backward()
            assert w.grad is not None
            dist.all_reduce(w.grad, op=dist.ReduceOp.SUM)
            _sync_device(dev)
            expected_grad = float(sum(2 * (r + 1) for r in range(world_size)))
            assert tp.allclose(w.grad.cpu(), tp.full((4, 4), expected_grad))

            dist.barrier()
            health = dist.check_hetero_health(timeout_ms=5000)
            stats = dist.get_hetero_stats()
            result_queue.put((rank, True, {"stats": stats, "health": health}))
        finally:
            dist.destroy_process_group()
    except BaseException as exc:
        import traceback

        result_queue.put((rank, False, f"{exc}\n{traceback.format_exc()}"))


def test_hetero_collectives_two_rank_cpu(tmp_path: Path) -> None:
    out = _run_two_rank(tmp_path, _core_collectives_worker, ("cpu", "cpu"))
    r0 = out[0]["stats"]
    assert r0["transport"] == "native"
    assert r0["collectives"] >= 9
    assert r0["rank_devices"] == {0: "cpu", 1: "cpu"}
    assert r0["is_heterogeneous_cluster"] is False
    assert r0["bytes_staged_d2h"] == 0
    assert r0["bytes_staged_h2d"] == 0

    health = out[0]["health"]
    assert set(health.keys()) == {0, 1}
    assert health[0]["alive"] is True and health[1]["alive"] is True
    assert health[0]["device"] == "cpu" and health[1]["device"] == "cpu"
    assert health[0]["rtt_ms"] >= 0.0 and health[1]["rtt_ms"] >= 0.0


@pytest.mark.skipif(
    not tp.cuda.is_available(),
    reason="CUDA required for CUDA+CPU native hetero collectives test",
)
def test_hetero_collectives_cuda_plus_cpu(tmp_path: Path) -> None:
    out = _run_two_rank(tmp_path, _core_collectives_worker, ("cuda:0", "cpu"))
    r0 = out[0]["stats"]
    r1 = out[1]["stats"]
    assert r0["transport"] == "native"
    assert r1["transport"] == "native"
    assert r0["is_heterogeneous_cluster"] is True
    assert r0["rank_devices"] == {0: "cuda", 1: "cpu"}
    assert r0["bytes_staged_d2h"] > 0
    assert r0["bytes_staged_h2d"] > 0
    assert r0["pinned_staging_hits"] > 0
    assert r1["bytes_staged_d2h"] == 0
    assert r1["bytes_staged_h2d"] == 0
    assert out[0]["health"][0]["alive"] is True
    assert out[0]["health"][1]["alive"] is True
    assert out[0]["health"][0]["device"] == "cuda"
    assert out[0]["health"][1]["device"] == "cpu"


@pytest.mark.skipif(
    not _has_mps(),
    reason="MPS required for MPS+CPU zero-copy native hetero collectives test",
)
def test_hetero_collectives_mps_plus_cpu_zero_copy(tmp_path: Path) -> None:
    out = _run_two_rank(tmp_path, _core_collectives_worker, ("mps", "cpu"))
    r0 = out[0]["stats"]
    assert r0["transport"] == "native"
    assert r0["is_heterogeneous_cluster"] is True
    assert r0["rank_devices"] == {0: "mps", 1: "cpu"}
    # Apple Silicon unified memory runs strictly zero-copy without CPU staging.
    assert r0["bytes_staged_d2h"] == 0
    assert r0["bytes_staged_h2d"] == 0
    assert out[0]["health"][0]["alive"] is True
    assert out[0]["health"][1]["alive"] is True
    assert out[0]["health"][0]["device"] == "mps"


# ---------------------------------------------------------------------------
# 2. C++ Layer-0 Chunked Async Pipeline (chunk_bytes=64 KiB on 512 KiB tensor)
# ---------------------------------------------------------------------------


def _chunked_pipeline_worker(
    rank: int,
    world_size: int,
    store_path: str,
    device_str: str,
    env_overrides: dict[str, str],
    result_queue: mp.Queue,
) -> None:
    try:
        _init_worker_env(device_str, env_overrides)
        store = dist.FileStore(store_path, world_size)
        dist.init_process_group(
            backend="hetero",
            store=store,
            rank=rank,
            world_size=world_size,
        )
        try:
            dev = tp.device(device_str)
            # 128 * 1024 * 4 bytes = 512 KiB -> 8 chunks at chunk_bytes=64 KiB.
            shape = (128, 1024)
            base = tp.arange(128 * 1024, dtype=tp.float32).reshape(shape) * 1e-4

            # Sync all_reduce across 8 chunks
            t_ar = (base + float(rank + 1)).to(device=dev).contiguous()
            dist.all_reduce(t_ar, op=dist.ReduceOp.SUM)
            _sync_device(dev)
            expected_ar = base * 2.0 + 3.0
            assert tp.allclose(t_ar.cpu(), expected_ar, atol=1e-4, rtol=1e-5)

            # Async all_reduce across 8 chunks
            t_async = (base * 0.5 + float(rank + 2)).to(device=dev).contiguous()
            work = dist.all_reduce(t_async, op=dist.ReduceOp.SUM, async_op=True)
            assert work is not None
            work.wait()
            _sync_device(dev)
            assert tp.allclose(
                t_async.cpu(), base + 5.0, atol=1e-4, rtol=1e-5
            )

            # Chunked P2P send/recv across 8 chunks
            p2p_ref = (base * 1.25 - 0.5).contiguous()
            if rank == 0:
                dist.send(p2p_ref.to(device=dev), dst=1, tag=42)
            else:
                recv_t = tp.zeros(shape, dtype=tp.float32, device=dev)
                dist.recv(recv_t, src=0, tag=42)
                _sync_device(dev)
                assert tp.allclose(recv_t.cpu(), p2p_ref, atol=1e-5, rtol=1e-5)

            dist.barrier()
            stats = dist.get_hetero_stats()
            result_queue.put((rank, True, stats))
        finally:
            dist.destroy_process_group()
    except BaseException as exc:
        import traceback

        result_queue.put((rank, False, f"{exc}\n{traceback.format_exc()}"))


def test_hetero_chunked_async_pipeline_cpu(tmp_path: Path) -> None:
    out = _run_two_rank(
        tmp_path,
        _chunked_pipeline_worker,
        ("cpu", "cpu"),
        env_overrides={
            "TP_HETERO_CHUNK_BYTES": str(64 * 1024),
            "TP_HETERO_WIRE_COMPRESS": "off",
        },
    )
    assert out[0]["transport"] == "native"
    # 3 ops * 8 chunks = 24 pipeline chunks (plus barrier).
    assert out[0]["pipeline_chunks"] >= 24
    assert out[1]["pipeline_chunks"] >= 24


@pytest.mark.skipif(
    not tp.cuda.is_available(),
    reason="CUDA required for CUDA+CPU chunked pipeline test",
)
def test_hetero_chunked_async_pipeline_cuda_plus_cpu(tmp_path: Path) -> None:
    out = _run_two_rank(
        tmp_path,
        _chunked_pipeline_worker,
        ("cuda:0", "cpu"),
        env_overrides={
            "TP_HETERO_CHUNK_BYTES": str(64 * 1024),
            "TP_HETERO_WIRE_COMPRESS": "off",
        },
    )
    r0 = out[0]
    assert r0["transport"] == "native"
    assert r0["pipeline_chunks"] >= 24
    assert r0["bytes_staged_d2h"] >= 3 * 512 * 1024
    assert r0["bytes_staged_h2d"] >= 2 * 512 * 1024
    assert r0["pinned_staging_hits"] >= 16


@pytest.mark.skipif(
    not _has_mps(),
    reason="MPS required for MPS+CPU chunked pipeline test",
)
def test_hetero_chunked_async_pipeline_mps_plus_cpu(tmp_path: Path) -> None:
    out = _run_two_rank(
        tmp_path,
        _chunked_pipeline_worker,
        ("mps", "cpu"),
        env_overrides={
            "TP_HETERO_CHUNK_BYTES": str(64 * 1024),
            "TP_HETERO_WIRE_COMPRESS": "off",
        },
    )
    r0 = out[0]
    assert r0["transport"] == "native"
    assert r0["pipeline_chunks"] >= 24
    # Unified memory on MPS stays strictly zero-copy across all chunks.
    assert r0["bytes_staged_d2h"] == 0
    assert r0["bytes_staged_h2d"] == 0


# ---------------------------------------------------------------------------
# 3. Adaptive Wire Compression (off, int8, fp8, auto)
# ---------------------------------------------------------------------------


def _wire_compression_worker(
    rank: int,
    world_size: int,
    store_path: str,
    device_str: str,
    env_overrides: dict[str, str],
    result_queue: mp.Queue,
) -> None:
    try:
        _init_worker_env(device_str, env_overrides)
        store = dist.FileStore(store_path, world_size)
        dist.init_process_group(
            backend="hetero",
            store=store,
            rank=rank,
            world_size=world_size,
        )
        try:
            dev = tp.device(device_str)
            init_stats = dist.get_hetero_stats()
            assert init_stats["link_bw_mbps"] > 0.0
            assert init_stats["link_rtt_ms"] >= 0.0
            assert init_stats["active_codec"] in ("off", "int8")

            # Non-multiple-of-128 tail length (32 * 128 + 37 = 4133) exercises tail handling.
            numel = 4096 + 37
            idx = tp.arange(numel, dtype=tp.float32)
            base_f32 = tp.sin(idx * 0.031) * 1.5 + tp.cos(idx * 0.017) * 0.75

            metrics: dict[str, dict[str, float]] = {}
            tag_counter = 100

            for codec in ("off", "int8", "fp8"):
                active = dist.set_hetero_wire_compress(codec)
                assert active == codec
                for dt_name, dtype in (
                    ("fp16", tp.float16),
                    ("bf16", tp.bfloat16),
                    ("fp32", tp.float32),
                ):
                    tag_counter += 1
                    ref_cpu = base_f32.to(dtype)
                    before = dist.get_hetero_stats()
                    if rank == 0:
                        dist.send(ref_cpu.to(device=dev).contiguous(), dst=1, tag=tag_counter)
                        rel_l2 = 0.0
                        max_norm = 0.0
                    else:
                        recv_buf = tp.zeros((numel,), dtype=dtype, device=dev)
                        dist.recv(recv_buf, src=0, tag=tag_counter)
                        _sync_device(dev)
                        rel_l2 = _rel_l2_error(recv_buf, ref_cpu)
                        max_norm = _max_norm_error(recv_buf, ref_cpu)
                    after = dist.get_hetero_stats()
                    d_raw = int(after["bytes_wire_raw"] - before["bytes_wire_raw"])
                    d_comp = int(
                        after["bytes_wire_compressed"] - before["bytes_wire_compressed"]
                    )
                    metrics[f"{codec}_{dt_name}"] = {
                        "raw": float(d_raw),
                        "comp": float(d_comp),
                        "ratio": float(d_raw) / max(float(d_comp), 1.0),
                        "rel_l2": rel_l2,
                        "max_norm": max_norm,
                    }

            # Verify broadcast also respects wire compression cleanly.
            dist.set_hetero_wire_compress("int8")
            bc_ref = base_f32.to(tp.float16)
            bc_before = dist.get_hetero_stats()
            bc_t = (
                bc_ref.to(device=dev).contiguous()
                if rank == 0
                else tp.zeros((numel,), dtype=tp.float16, device=dev)
            )
            dist.broadcast(bc_t, src=0)
            _sync_device(dev)
            bc_after = dist.get_hetero_stats()
            bc_rel = _rel_l2_error(bc_t, bc_ref)
            assert bc_rel < 0.01, f"broadcast int8 rel_l2={bc_rel}"
            assert (
                bc_after["bytes_wire_compressed"] - bc_before["bytes_wire_compressed"]
                < bc_after["bytes_wire_raw"] - bc_before["bytes_wire_raw"]
            )

            # Verify NaN / +Inf / -Inf / 0.0 preservation under int8 block codec.
            special = tp.tensor(
                [0.0, 1.25, -2.5, float("nan"), float("inf"), float("-inf")] + [0.5] * 130,
                dtype=tp.float32,
            )
            if rank == 0:
                dist.send(special.to(device=dev).contiguous(), dst=1, tag=901)
            else:
                got_sp = tp.zeros_like(special, device=dev)
                dist.recv(got_sp, src=0, tag=901)
                _sync_device(dev)
                vals = got_sp.cpu().tolist()
                assert vals[0] == 0.0
                assert abs(vals[1] - 1.25) < 0.03
                assert abs(vals[2] - (-2.5)) < 0.03
                assert math.isnan(vals[3])
                assert math.isinf(vals[4]) and vals[4] > 0.0
                assert math.isinf(vals[5]) and vals[5] < 0.0

            # Verify auto mode re-selection works without error.
            auto_resolved = dist.set_hetero_wire_compress("auto")
            assert auto_resolved in ("off", "int8")

            # Verify FP8 exact power-of-two / smooth accuracy (< 1% rel error).
            dist.set_hetero_wire_compress("fp8")
            smooth_fp8 = tp.tensor(
                [0.5, 1.0, 1.5, -2.0, 2.5, -3.0, 4.0, -0.25] * 512,
                dtype=tp.float16,
            )
            if rank == 0:
                dist.send(smooth_fp8.to(device=dev).contiguous(), dst=1, tag=902)
            else:
                got_sm = tp.zeros_like(smooth_fp8, device=dev)
                dist.recv(got_sm, src=0, tag=902)
                _sync_device(dev)
                assert _rel_l2_error(got_sm, smooth_fp8) < 0.01

            dist.barrier()
            result_queue.put(
                (rank, True, {"init_stats": init_stats, "metrics": metrics})
            )
        finally:
            dist.destroy_process_group()
    except BaseException as exc:
        import traceback

        result_queue.put((rank, False, f"{exc}\n{traceback.format_exc()}"))


def _assert_wire_compression_results(out: dict[int, Any]) -> None:
    r1_m = out[1]["metrics"]
    for dt_name in ("fp16", "bf16", "fp32"):
        off_m = r1_m[f"off_{dt_name}"]
        assert off_m["comp"] == off_m["raw"]
        assert off_m["rel_l2"] == 0.0

        int8_m = r1_m[f"int8_{dt_name}"]
        fp8_m = r1_m[f"fp8_{dt_name}"]
        assert int8_m["comp"] < int8_m["raw"]
        assert fp8_m["comp"] < fp8_m["raw"]
        if dt_name in ("fp16", "bf16"):
            assert int8_m["ratio"] >= 1.85, f"int8 {dt_name} ratio={int8_m['ratio']}"
            assert fp8_m["ratio"] >= 1.90, f"fp8 {dt_name} ratio={fp8_m['ratio']}"
        else:
            assert int8_m["ratio"] >= 3.70, f"int8 {dt_name} ratio={int8_m['ratio']}"
            assert fp8_m["ratio"] >= 3.80, f"fp8 {dt_name} ratio={fp8_m['ratio']}"
        assert int8_m["rel_l2"] < 0.01, f"int8 {dt_name} rel_l2={int8_m['rel_l2']}"
        assert int8_m["max_norm"] < 0.01, f"int8 {dt_name} max_norm={int8_m['max_norm']}"
        # E4M3 has 3 mantissa bits (~2.2% RMS theoretical quantization noise on general floats).
        assert fp8_m["rel_l2"] < 0.035, f"fp8 {dt_name} rel_l2={fp8_m['rel_l2']}"


def test_hetero_wire_compression_modes_cpu(tmp_path: Path) -> None:
    out = _run_two_rank(
        tmp_path,
        _wire_compression_worker,
        ("cpu", "cpu"),
        env_overrides={"TP_HETERO_WIRE_COMPRESS": "auto"},
    )
    _assert_wire_compression_results(out)


@pytest.mark.skipif(
    not tp.cuda.is_available(),
    reason="CUDA required for CUDA+CPU wire compression test",
)
def test_hetero_wire_compression_modes_cuda_plus_cpu(tmp_path: Path) -> None:
    out = _run_two_rank(
        tmp_path,
        _wire_compression_worker,
        ("cuda:0", "cpu"),
        env_overrides={"TP_HETERO_WIRE_COMPRESS": "auto"},
    )
    _assert_wire_compression_results(out)


@pytest.mark.skipif(
    not _has_mps(),
    reason="MPS required for MPS+CPU wire compression test",
)
def test_hetero_wire_compression_modes_mps_plus_cpu(tmp_path: Path) -> None:
    out = _run_two_rank(
        tmp_path,
        _wire_compression_worker,
        ("mps", "cpu"),
        env_overrides={"TP_HETERO_WIRE_COMPRESS": "auto"},
    )
    _assert_wire_compression_results(out)


# ---------------------------------------------------------------------------
# 4. Native Disaggregated KV-Cache Transfer (dist.kv_send / dist.kv_recv)
# ---------------------------------------------------------------------------


def _kv_transfer_worker(
    rank: int,
    world_size: int,
    store_path: str,
    device_str: str,
    env_overrides: dict[str, str],
    result_queue: mp.Queue,
) -> None:
    try:
        _init_worker_env(device_str, env_overrides)
        store = dist.FileStore(store_path, world_size)
        dist.init_process_group(
            backend="hetero",
            store=store,
            rank=rank,
            world_size=world_size,
        )
        try:
            dev = tp.device(device_str)
            # Realistic GQA KV cache slice: [batch=1, kv_heads=2, seq=64, head_dim=128]
            shape = (1, 2, 64, 128)
            n = 1 * 2 * 64 * 128
            k_ref = (
                (tp.sin(tp.arange(n, dtype=tp.float32) * 0.013) * 1.4)
                .reshape(shape)
                .to(tp.float16)
            )
            v_ref = (
                (tp.cos(tp.arange(n, dtype=tp.float32) * 0.019) * 1.1)
                .reshape(shape)
                .to(tp.float16)
            )

            kv_metrics: dict[str, dict[str, float]] = {}
            for idx, (codec, use_async) in enumerate(
                (("off", False), ("int8", False), ("fp8", True))
            ):
                tag = 700 + idx
                before = dist.get_hetero_stats()
                if rank == 0:
                    w = dist.kv_send(
                        k_ref.to(device=dev).contiguous(),
                        v_ref.to(device=dev).contiguous(),
                        dst=1,
                        tag=tag,
                        codec=codec,
                        async_op=use_async,
                    )
                    if w is not None:
                        w.wait()
                    k_err = 0.0
                    v_err = 0.0
                else:
                    k_out = tp.zeros(shape, dtype=tp.float16, device=dev)
                    v_out = tp.zeros(shape, dtype=tp.float16, device=dev)
                    w = dist.kv_recv(
                        k_out, v_out, src=0, tag=tag, async_op=use_async
                    )
                    if w is not None:
                        w.wait()
                    _sync_device(dev)
                    k_err = _rel_l2_error(k_out, k_ref)
                    v_err = _rel_l2_error(v_out, v_ref)
                    if codec == "off":
                        assert tp.equal(k_out.cpu(), k_ref)
                        assert tp.equal(v_out.cpu(), v_ref)
                after = dist.get_hetero_stats()
                d_raw = int(after["bytes_wire_raw"] - before["bytes_wire_raw"])
                d_comp = int(
                    after["bytes_wire_compressed"] - before["bytes_wire_compressed"]
                )
                kv_metrics[codec] = {
                    "raw": float(d_raw),
                    "comp": float(d_comp),
                    "ratio": float(d_raw) / max(float(d_comp), 1.0),
                    "k_rel_l2": k_err,
                    "v_rel_l2": v_err,
                }

            dist.barrier()
            stats = dist.get_hetero_stats()
            result_queue.put((rank, True, {"stats": stats, "kv_metrics": kv_metrics}))
        finally:
            dist.destroy_process_group()
    except BaseException as exc:
        import traceback

        result_queue.put((rank, False, f"{exc}\n{traceback.format_exc()}"))


def _assert_kv_results(out: dict[int, Any]) -> None:
    assert out[0]["stats"]["kv_transfers"] == 3
    assert out[1]["stats"]["kv_transfers"] == 3
    m = out[1]["kv_metrics"]
    assert m["off"]["k_rel_l2"] == 0.0 and m["off"]["v_rel_l2"] == 0.0
    assert m["off"]["comp"] == m["off"]["raw"]
    assert m["int8"]["comp"] < m["int8"]["raw"] and m["int8"]["ratio"] >= 1.90
    assert m["int8"]["k_rel_l2"] < 0.01 and m["int8"]["v_rel_l2"] < 0.01
    assert m["fp8"]["comp"] < m["fp8"]["raw"] and m["fp8"]["ratio"] >= 1.95
    assert m["fp8"]["k_rel_l2"] < 0.035 and m["fp8"]["v_rel_l2"] < 0.035


def test_hetero_kv_send_recv_cpu(tmp_path: Path) -> None:
    out = _run_two_rank(tmp_path, _kv_transfer_worker, ("cpu", "cpu"))
    _assert_kv_results(out)


@pytest.mark.skipif(
    not tp.cuda.is_available(),
    reason="CUDA required for CUDA+CPU KV transfer test",
)
def test_hetero_kv_send_recv_cuda_plus_cpu(tmp_path: Path) -> None:
    out = _run_two_rank(tmp_path, _kv_transfer_worker, ("cuda:0", "cpu"))
    _assert_kv_results(out)
    assert out[0]["stats"]["bytes_staged_d2h"] > 0
    assert out[0]["stats"]["pinned_staging_hits"] > 0


@pytest.mark.skipif(
    not _has_mps(),
    reason="MPS required for MPS+CPU KV transfer test",
)
def test_hetero_kv_send_recv_mps_plus_cpu(tmp_path: Path) -> None:
    out = _run_two_rank(tmp_path, _kv_transfer_worker, ("mps", "cpu"))
    _assert_kv_results(out)
    assert out[0]["stats"]["bytes_staged_d2h"] == 0
    assert out[0]["stats"]["bytes_staged_h2d"] == 0
