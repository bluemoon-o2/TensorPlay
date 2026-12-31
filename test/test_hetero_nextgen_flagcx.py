"""Tests for Layer-0 FlagCX-class Hetero upgrades:

1. Unified Multi-Vendor Async Device DMA Adapter ABI (`HeteroDeviceAdapterV1`)
2. Two-Level Hierarchical Intra-Vendor + Cross-Vendor C2C Collectives
3. Real Linux IB/RoCEv2 GPUDirect RDMA / UCX Data Plane & Batched KV Transfer
4. Stax x Layer-0 Device-Initiated & Compute-Comm Fused Primitives
"""

from __future__ import annotations

import ast
import multiprocessing as mp
import os
import socket
import time

import pytest
import tensorplay as tp
import tensorplay.distributed as dist


def _free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind(("127.0.0.1", 0))
        return int(s.getsockname()[1])


def _set_env(port: int, rank: int, world: int, local_dev: str) -> None:
    os.environ["MASTER_ADDR"] = "127.0.0.1"
    os.environ["MASTER_PORT"] = str(port)
    os.environ["RANK"] = str(rank)
    os.environ["WORLD_SIZE"] = str(world)
    os.environ["TP_TB_ADDR"] = "127.0.0.1"
    os.environ["TP_HETERO_LOCAL_DEVICE"] = local_dev
    os.environ["TP_HETERO_HIERARCHICAL"] = "1"


# ---------------------------------------------------------------------------
# 1. Multi-Vendor Async DMA Adapter ABI
# ---------------------------------------------------------------------------


def test_device_adapter_registry_and_capabilities() -> None:
    assert dist.is_hetero_available()
    adapters = dist.list_hetero_device_adapters()
    by_family = {a["device_family"]: a for a in adapters}
    assert "cpu" in by_family
    assert by_family["cpu"]["unified_memory"] is True
    assert by_family["cpu"]["device_put_signal"] is True
    assert by_family["cpu"]["native_ccl_backend"] == "tb"

    if hasattr(tp, "cuda") and tp.cuda.is_available():
        assert "cuda" in by_family
        cu = by_family["cuda"]
        assert cu["async_dma"] is True
        assert cu["pinned_host_alloc"] is True
        assert cu["gpudirect_rdma"] is True
        assert cu["device_put_signal"] is True
        assert cu["native_ccl_backend"] == "nccl"

    if hasattr(tp, "mps") and tp.mps.is_available():
        assert "mps" in by_family
        assert by_family["mps"]["unified_memory"] is True
        assert by_family["mps"]["native_ccl_backend"] == "tb"


# ---------------------------------------------------------------------------
# 2. Two-Level Hierarchical Intra-Vendor + C2C Collectives (Unequal Domains!)
# ---------------------------------------------------------------------------


def _hier_worker(
    rank: int,
    world: int,
    port: int,
    dev_labels: list[str],
    q: mp.Queue,
) -> None:
    try:
        local_dev = dev_labels[rank]
        _set_env(port, rank, world, local_dev)
        dist.init_process_group(backend="hetero", rank=rank, world_size=world)

        topo = dist.get_hetero_topology()
        assert topo is not None
        assert topo["num_domains"] == len(set(dev_labels))
        assert topo["hierarchical_active"] is True

        use_cuda = local_dev == "cuda" and tp.cuda.is_available()
        dev = tp.device("cuda:0") if use_cuda else tp.device("cpu")

        # 2a. Hierarchical ALLREDUCE SUM across unequal domain sizes
        x = tp.full((64, 64), float(rank + 1), dtype=tp.float32, device=dev)
        dist.all_reduce(x, op=dist.ReduceOp.SUM)
        expected_sum = float(sum(range(1, world + 1)))
        assert float((x.cpu() - expected_sum).abs().max().item()) < 1e-4

        # 2b. Hierarchical ALLREDUCE AVG across UNEQUAL domain sizes (e.g. 3+1)
        y = tp.full((64, 64), float((rank + 1) * 4), dtype=tp.float32, device=dev)
        dist.all_reduce(y, op=dist.ReduceOp.AVG)
        expected_avg = float(sum((r + 1) * 4 for r in range(world))) / float(world)
        assert float((y.cpu() - expected_avg).abs().max().item()) < 1e-4

        # 2c. Hierarchical BROADCAST from non-leader rank 1 and from rank world-1
        b1 = tp.full((32, 32), 77.5 if rank == 1 else -1.0, dtype=tp.float32, device=dev)
        dist.broadcast(b1, src=1)
        assert float((b1.cpu() - 77.5).abs().max().item()) < 1e-4

        b2 = tp.full(
            (32, 32), 19.25 if rank == world - 1 else 0.0, dtype=tp.float32, device=dev
        )
        dist.broadcast(b2, src=world - 1)
        assert float((b2.cpu() - 19.25).abs().max().item()) < 1e-4

        # 2d. Direct leader-only C2C collective API verification
        pg_impl = dist.hetero._resolve_hetero_impl()
        if topo["is_domain_leader"]:
            c2c_t = tp.full(
                (16, 16), float(topo["domain_id"] + 10), dtype=tp.float32, device=dev
            )
            pg_impl._transport.c2c_allreduce([c2c_t], dist.ReduceOp.SUM, -1).wait()
            exp_c2c = float(sum(d + 10 for d in range(topo["num_domains"])))
            assert float((c2c_t.cpu() - exp_c2c).abs().max().item()) < 1e-4

        stats = dist.get_hetero_stats()
        assert stats is not None
        assert stats["hierarchical_active"] is True
        assert stats["num_vendor_domains"] == len(set(dev_labels))
        if topo["is_domain_leader"]:
            assert stats["c2c_collectives"] > 0
        else:
            # Non-leader ranks must NEVER cross the inter-vendor C2C wire!
            assert stats["c2c_collectives"] == 0
        if len(topo["domain_ranks"]) > 1:
            assert stats["intra_collectives"] > 0

        dist.destroy_process_group()
        q.put((rank, True, stats))
    except Exception as exc:
        q.put((rank, False, repr(exc)))


@pytest.mark.parametrize(
    "dev_labels",
    [
        ["cuda", "cuda", "cpu", "cpu"],  # 2xCUDA + 2xCPU balanced multi-domain
        ["cpu", "cpu", "cpu", "cuda"],   # 3xCPU + 1xCUDA unequal domain sizes
    ],
)
def test_hierarchical_multi_domain_collectives(dev_labels: list[str]) -> None:
    if "cuda" in dev_labels and not (hasattr(tp, "cuda") and tp.cuda.is_available()):
        # Exercise the exact same unequal multi-domain hierarchy using logical
        # vendor domain tags ("npu" vs "cpu") on CPU-only / macOS CI hosts.
        dev_labels = ["npu" if d == "cuda" else d for d in dev_labels]
    world = len(dev_labels)
    port = _free_port()
    ctx = mp.get_context("spawn")
    q: mp.Queue = ctx.Queue()
    procs = [
        ctx.Process(target=_hier_worker, args=(r, world, port, dev_labels, q))
        for r in range(world)
    ]
    for p in procs:
        p.start()
    results = {}
    for _ in range(world):
        r, ok, payload = q.get(timeout=45)
        results[r] = (ok, payload)
    for p in procs:
        p.join(timeout=15)
        assert p.exitcode == 0

    for r in range(world):
        ok, payload = results[r]
        assert ok, f"Rank {r} failed: {payload}"


# ---------------------------------------------------------------------------
# 3. Batched Disaggregated KV Transfer & Buffer Registration (RDMA/UCX + Fallback)
# ---------------------------------------------------------------------------


def _kv_batch_worker(rank: int, port: int, use_cuda_r0: bool, q: mp.Queue) -> None:
    try:
        local_dev = "cuda" if (rank == 0 and use_cuda_r0) else "cpu"
        _set_env(port, rank, 2, local_dev)
        dist.init_process_group(backend="hetero", rank=rank, world_size=2)
        dev = tp.device("cuda:0") if local_dev == "cuda" else tp.device("cpu")

        # Test explicit KV buffer registration & deregistration lifecycle
        reg_t = tp.randn((8, 64), dtype=tp.float16, device=dev)
        reg_info = dist.kv_register_buffer(reg_t)
        assert "handle" in reg_info and "gpudirect" in reg_info
        if reg_info["handle"]:
            dist.kv_deregister_buffer(reg_info["handle"])

        # Test multi-layer batched KV transfer (4 layers K/V = 8 tensors)
        num_tensors = 8
        if rank == 0:
            tp.manual_seed(2026)
            src_list = [
                tp.randn((4, 16, 64), dtype=tp.float16, device="cpu").to(dev)
                for _ in range(num_tensors)
            ]
            dist.kv_put_batch(src_list, dst=1, tag=7, codec="off")
            dist.kv_put_batch(src_list, dst=1, tag=19, codec="int8")
            ref_sums = [float(t.float().sum().item()) for t in src_list]
        else:
            dst_exact = [
                tp.zeros((4, 16, 64), dtype=tp.float16, device=dev)
                for _ in range(num_tensors)
            ]
            dist.kv_recv_batch(dst_exact, src=0, tag=7)
            dst_comp = [
                tp.zeros((4, 16, 64), dtype=tp.float16, device=dev)
                for _ in range(num_tensors)
            ]
            dist.kv_recv_batch(dst_comp, src=0, tag=19)
            tp.manual_seed(2026)
            exp_list = [
                tp.randn((4, 16, 64), dtype=tp.float16, device="cpu")
                for _ in range(num_tensors)
            ]
            for got, exp in zip(dst_exact, exp_list):
                assert float((got.cpu() - exp).abs().max().item()) == 0.0
            for got, exp in zip(dst_comp, exp_list):
                cos = float(
                    (got.float().flatten() * exp.float().flatten()).sum().item()
                    / (
                        got.float().norm().item() * exp.float().norm().item()
                        + 1e-8
                    )
                )
                assert cos > 0.999
            ref_sums = [float(t.float().sum().item()) for t in dst_exact]

        stats = dist.get_hetero_stats()
        assert stats is not None
        assert stats["kv_transfers"] >= num_tensors * 2
        assert "rdma_data_plane_provider" in stats
        assert "gpudirect_rdma_active" in stats
        dist.destroy_process_group()
        q.put((rank, True, (ref_sums, stats)))
    except Exception as exc:
        q.put((rank, False, repr(exc)))


def test_kv_put_batch_and_rdma_registration() -> None:
    use_cuda_r0 = hasattr(tp, "cuda") and tp.cuda.is_available()
    port = _free_port()
    ctx = mp.get_context("spawn")
    q: mp.Queue = ctx.Queue()
    procs = [
        ctx.Process(target=_kv_batch_worker, args=(r, port, use_cuda_r0, q))
        for r in range(2)
    ]
    for p in procs:
        p.start()
    results = {}
    for _ in range(2):
        r, ok, payload = q.get(timeout=45)
        results[r] = (ok, payload)
    for p in procs:
        p.join(timeout=15)
        assert p.exitcode == 0
    for r in range(2):
        ok, payload = results[r]
        assert ok, f"Rank {r} failed: {payload}"


# ---------------------------------------------------------------------------
# 4. Stax x Layer-0 Device-Initiated & Compute-Comm Fused Primitives
# ---------------------------------------------------------------------------


def test_stax_device_comm_codegen_and_graph_fusion() -> None:
    from tensorplay.compiler.backends.stax.device_comm import (
        emit_triton_fused_mm_put_source,
        emit_triton_put_signal_source,
        fuse_compute_and_device_comm,
    )

    # Generated Triton device-comm kernels must be valid Python/Triton ASTs.
    src1 = emit_triton_put_signal_source()
    src2 = emit_triton_fused_mm_put_source()
    ast.parse(src1)
    ast.parse(src2)
    assert 'cache_modifier=".cg"' in src1
    assert "tl.atomic_xchg" in src1
    assert "tl.atomic_add" in src2

    # Minimal FX-compatible Graph/Node rewrite test for mm -> all_reduce & reduce_scatter.
    class _FakeNode:
        def __init__(self, op: str, target, args=(), kwargs=None):
            self.op = op
            self.target = target
            self.args = tuple(args)
            self.kwargs = dict(kwargs or {})
            self.users = {}

        def replace_all_uses_with(self, other):
            for u in list(self.users.keys()):
                u.args = tuple(other if a is self else a for a in u.args)
                other.users[u] = None
            self.users.clear()

    class _FakeGraph:
        def __init__(self):
            self.nodes = []
            self._insert_idx = 0

        def add(self, node):
            self.nodes.append(node)
            for a in node.args:
                if isinstance(a, _FakeNode):
                    a.users[node] = None
            return node

        def inserting_after(self, anchor):
            graph = self

            class _Ctx:
                def __enter__(self):
                    graph._insert_idx = graph.nodes.index(anchor) + 1

                def __exit__(self, *exc):
                    pass

            return _Ctx()

        def call_function(self, fn, args=(), kwargs=None):
            n = _FakeNode("call_function", fn, args=args, kwargs=kwargs)
            self.nodes.insert(self._insert_idx, n)
            for a in n.args:
                if isinstance(a, _FakeNode):
                    a.users[n] = None
            return n

        def erase_node(self, node):
            for a in node.args:
                if isinstance(a, _FakeNode):
                    a.users.pop(node, None)
            self.nodes.remove(node)

        def lint(self):
            pass

    class _FakeGM:
        def __init__(self):
            self.graph = _FakeGraph()
            self.recompiled = False

        def recompile(self):
            self.recompiled = True

    gm = _FakeGM()
    a = gm.graph.add(_FakeNode("placeholder", "a"))
    b = gm.graph.add(_FakeNode("placeholder", "b"))
    mm1 = gm.graph.add(_FakeNode("call_function", tp.mm, args=(a, b)))
    ar = gm.graph.add(_FakeNode("call_function", "tp_collectives::all_reduce", args=(mm1,)))
    mm2 = gm.graph.add(_FakeNode("call_function", tp.matmul, args=(ar, b)))
    rs = gm.graph.add(_FakeNode("call_function", "tp_collectives::reduce_scatter", args=(mm2,)))
    gm.graph.add(_FakeNode("output", "output", args=(rs,)))

    stats = fuse_compute_and_device_comm(gm, num_tiles=4)
    assert stats.fused_mm_all_reduce == 1
    assert stats.fused_mm_reduce_scatter == 1
    assert gm.recompiled is True
    targets = [n.target for n in gm.graph.nodes if n.op == "call_function"]
    assert targets == [dist.fused_mm_all_reduce, dist.fused_mm_reduce_scatter]


def test_triton_gpu_device_put_and_fused_matmul_put() -> None:
    dev = (
        tp.device("cuda:0")
        if (hasattr(tp, "cuda") and tp.cuda.is_available())
        else tp.device("cpu")
    )
    ctx = dist.DeviceCommContext(device=dev)

    # 1. One-sided GPU-initiated put + atomic release signal
    src = tp.randn((4096,), dtype=tp.float32, device=dev)
    sym = ctx.alloc_symmetric((4096,), dtype=tp.float32)
    ctx.device_put_signal(src, sym, signal_idx=3, signal_val=42)
    if dev.type == "cuda":
        tp.cuda.synchronize()
    assert sym.read_signal(3) == 42
    assert float((sym.tensor.cpu() - src.cpu()).abs().max().item()) == 0.0

    # 2. Fused Triton GEMM + direct symmetric-buffer epilogue put + atomic signal
    M, K, N = 128, 128, 128
    a = tp.randn((M, K), dtype=tp.float32, device=dev)
    b = tp.randn((K, N), dtype=tp.float32, device=dev)
    sym_mm = ctx.alloc_symmetric((M, N), dtype=tp.float32)
    expected_tiles = ctx.fused_matmul_put_signal(a, b, sym_mm, signal_idx=5)
    if dev.type == "cuda":
        tp.cuda.synchronize()
    assert sym_mm.read_signal(5) == expected_tiles
    ref = tp.matmul(a, b)
    max_err = float((sym_mm.tensor.cpu() - ref.cpu()).abs().max().item())
    assert max_err < 1e-4, f"fused_matmul_put_signal max_err={max_err}"

    # 3. FP16 Tensor Core autotuned fused GEMM+put+signal & CUDA IPC handle export
    if dev.type == "cuda":
        a16 = tp.randn((256, 256), dtype=tp.float16, device=dev)
        b16 = tp.randn((256, 256), dtype=tp.float16, device=dev)
        sym16 = ctx.alloc_symmetric((256, 256), dtype=tp.float16)
        tiles16 = ctx.fused_matmul_put_signal(a16, b16, sym16, signal_idx=7)
        tp.cuda.synchronize()
        assert sym16.read_signal(7) == tiles16
        ref16 = tp.matmul(a16, b16)
        err16 = float((sym16.tensor.cpu().float() - ref16.cpu().float()).abs().max().item())
        assert err16 < 1e-1, f"FP16 fused_matmul_put_signal err={err16}"
        if dist.is_cuda_ipc_available():
            h_t, h_s = sym16.export_ipc_handles()
            assert len(h_t) == 64 and len(h_s) == 64

    if dist.is_triton_device_comm_available():
        assert ctx.stats.triton_launches >= 2


def _fused_comm_worker(rank: int, port: int, use_cuda: bool, q: mp.Queue) -> None:
    try:
        local_dev = "cuda" if (use_cuda and rank == 0) else "cpu"
        _set_env(port, rank, 2, local_dev)
        dist.init_process_group(backend="hetero", rank=rank, world_size=2)
        dev = tp.device("cuda:0") if local_dev == "cuda" else tp.device("cpu")

        tp.manual_seed(100 + rank)
        a = tp.randn((64, 128), dtype=tp.float32, device=dev)
        b = tp.randn((128, 256), dtype=tp.float32, device=dev)
        bias = tp.randn((256,), dtype=tp.float32, device=dev)

        ctx = dist.DeviceCommContext(device=dev)
        out_fused = ctx.fused_mm_all_reduce(a, b, bias=bias, num_tiles=4)

        out_ref = tp.matmul(a, b)
        dist.all_reduce(out_ref, op=dist.ReduceOp.SUM)
        out_ref = out_ref + bias
        assert float((out_fused.cpu() - out_ref.cpu()).abs().max().item()) < 1e-3

        rs_fused = ctx.fused_mm_reduce_scatter(a, b, num_tiles=4)
        rs_full = tp.matmul(a, b)
        rs_ref = tp.empty((32, 256), dtype=tp.float32, device=dev)
        dist.reduce_scatter_tensor(rs_ref, rs_full, op=dist.ReduceOp.SUM)
        assert float((rs_fused.cpu() - rs_ref.cpu()).abs().max().item()) < 1e-3

        dist.destroy_process_group()
        q.put((rank, True, ctx.stats.fused_mm_all_reduces))
    except Exception as exc:
        q.put((rank, False, repr(exc)))


def test_fused_mm_all_reduce_and_reduce_scatter_multi_rank() -> None:
    use_cuda = hasattr(tp, "cuda") and tp.cuda.is_available()
    port = _free_port()
    ctx = mp.get_context("spawn")
    q: mp.Queue = ctx.Queue()
    procs = [
        ctx.Process(target=_fused_comm_worker, args=(r, port, use_cuda, q))
        for r in range(2)
    ]
    for p in procs:
        p.start()
    results = {}
    for _ in range(2):
        r, ok, payload = q.get(timeout=45)
        results[r] = (ok, payload)
    for p in procs:
        p.join(timeout=15)
        assert p.exitcode == 0
    for r in range(2):
        ok, payload = results[r]
        assert ok, f"Rank {r} failed: {payload}"
