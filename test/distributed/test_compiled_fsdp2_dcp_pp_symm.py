"""End-to-end distributed compile, checkpointing, and parallelism tests."""

from __future__ import annotations

import json
import os
import subprocess
import sys
from pathlib import Path

import pytest

import tensorplay as tp
import tensorplay.distributed as dist
import tensorplay.distributed.checkpoint as dcp
import tensorplay.nn as nn
from tensorplay.distributed import _symmetric_memory as symm_mem
from tensorplay.distributed._symmetric_memory import _triton_kernels
from tensorplay.distributed.checkpoint import (
    AsyncSaveResponse,
    FileSystemReader,
    FileSystemWriter,
    state_dict_loader,
    state_dict_saver,
)
from tensorplay.distributed.checkpoint.staging import DefaultStager, StagingOptions


def _run_workers(
    tmp_path: Path,
    script_body: str,
    world_size: int,
    extra_args: list[str] | None = None,
    timeout: int = 90,
) -> list[dict]:
    """Spawn ``world_size`` real worker processes and load their JSON outputs."""
    tmp_path.mkdir(parents=True, exist_ok=True)
    worker_script = tmp_path / "worker.py"
    worker_script.write_text(script_body, encoding="utf-8")
    store_file = str(tmp_path / "gloo_store")
    out_files = [str(tmp_path / f"rank_{r}.json") for r in range(world_size)]

    pkg_parent = os.path.dirname(os.path.dirname(os.path.abspath(tp.__file__)))
    worker_env = dict(os.environ)
    existing_pp = worker_env.get("PYTHONPATH", "")
    worker_env["PYTHONPATH"] = (
        f"{pkg_parent}{os.pathsep}{existing_pp}" if existing_pp else pkg_parent
    )

    extra = list(extra_args or ())
    procs = [
        subprocess.Popen(
            [
                sys.executable,
                str(worker_script),
                str(r),
                str(world_size),
                store_file,
                out_files[r],
                *extra,
            ],
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
            env=worker_env,
        )
        for r in range(world_size)
    ]
    for r, proc in enumerate(procs):
        out, err = proc.communicate(timeout=timeout)
        assert proc.returncode == 0, (
            f"worker rank {r} exited with code {proc.returncode}:\n"
            f"STDOUT:\n{out}\nSTDERR:\n{err}"
        )
    return [json.loads(Path(path).read_text(encoding="utf-8")) for path in out_files]


# ---------------------------------------------------------------------------
# 1. Compiled FSDP2 mixed-precision pre-cast + reduce_dtype + Stax bucketing
# ---------------------------------------------------------------------------


def test_fsdp2_compile_mp_bf16_precast_reduce_dtype_and_bucketing(tmp_path):
    """Verify bf16 pre-cast before all-gather, fp32 reduce_dtype before
    reduce-scatter, async+wait_tensor emission, and AG/RS bucketing trigger.
    """
    body = r'''
import copy, json, sys
import tensorplay as tp
import tensorplay.distributed as dist
import tensorplay.nn as nn
from tensorplay.compiler.backends.stax.graph_passes.bucketing import (
    bucket_all_gather,
    bucket_reduce_scatter,
    is_all_gather_into_tensor,
    is_reduce_scatter_tensor,
    is_wait_tensor,
    _schedulable_wait_node,
)
from tensorplay.distributed.fsdp import MixedPrecisionPolicy, fully_shard
from tensorplay.distributed.tensor import DeviceMesh, DTensor

rank = int(sys.argv[1])
world_size = int(sys.argv[2])
store_path = sys.argv[3]
out_path = sys.argv[4]

store = dist.FileStore(store_path, world_size)
dist.init_process_group("gloo", store=store, rank=rank, world_size=world_size)
try:
    mesh = DeviceMesh("cpu", list(range(world_size)))
    tp.manual_seed(101)
    base = nn.Sequential(nn.Linear(8, 8), nn.ReLU(), nn.Linear(8, 4))
    net_ref = copy.deepcopy(base)
    net_cmp = copy.deepcopy(base)
    mp = MixedPrecisionPolicy(param_dtype=tp.bfloat16, reduce_dtype=tp.float32)

    for net in (net_ref, net_cmp):
        fully_shard(net[0], mesh=mesh, mp_policy=mp)
        fully_shard(net[2], mesh=mesh, mp_policy=mp)
        fully_shard(net, mesh=mesh, mp_policy=mp)

    graph_stats = []
    def bucketing_backend(gm, example_inputs):
        ag_before = [n for n in gm.graph.nodes if is_all_gather_into_tensor(n)]
        rs_before = [n for n in gm.graph.nodes if is_reduce_scatter_tensor(n)]
        waits_before = [n for n in gm.graph.nodes if is_wait_tensor(n)]
        schedulable = [n for n in waits_before if _schedulable_wait_node(n)]
        ag_in_dtypes = [str(n.args[0].meta["val"].dtype) for n in ag_before]
        rs_in_dtypes = [str(n.args[0].meta["val"].dtype) for n in rs_before]

        bucket_all_gather(gm)
        bucket_reduce_scatter(gm)
        gm.graph.lint()

        ag_after = [n for n in gm.graph.nodes if is_all_gather_into_tensor(n)]
        rs_after = [n for n in gm.graph.nodes if is_reduce_scatter_tensor(n)]
        waits_after = [n for n in gm.graph.nodes if is_wait_tensor(n)]
        graph_stats.append({
            "ag_before": len(ag_before),
            "ag_after": len(ag_after),
            "rs_before": len(rs_before),
            "rs_after": len(rs_after),
            "waits_before": len(waits_before),
            "waits_after": len(waits_after),
            "schedulable": len(schedulable),
            "ag_in_dtypes": ag_in_dtypes,
            "rs_in_dtypes": rs_in_dtypes,
        })
        return gm

    cnet = tp.compile(net_cmp, backend=bucketing_backend)
    tp.manual_seed(200 + rank)
    x = tp.randn(3, 8)

    y_ref = net_ref(x)
    y_ref.sum().backward()
    y_cmp = cnet(x)
    y_cmp.sum().backward()

    fwd_diff = float((y_ref.float() - y_cmp.float()).abs().max().item())
    max_grad_diff = 0.0
    for p1, p2 in zip(net_ref.parameters(), net_cmp.parameters()):
        g1 = p1.grad.to_local() if isinstance(p1.grad, DTensor) else p1.grad
        g2 = p2.grad.to_local() if isinstance(p2.grad, DTensor) else p2.grad
        max_grad_diff = max(
            max_grad_diff, float((g1.float() - g2.float()).abs().max().item())
        )

    with open(out_path, "w") as fp:
        json.dump(
            {
                "graph_stats": graph_stats,
                "fwd_diff": fwd_diff,
                "max_grad_diff": max_grad_diff,
            },
            fp,
        )
finally:
    dist.destroy_process_group()
'''
    results = _run_workers(tmp_path, body, world_size=2)
    for res in results:
        fwd_stats, bwd_stats = res["graph_stats"]
        # Forward: 4 bf16 pre-cast all-gathers with schedulable wait_tensors -> bucketed to 1.
        assert fwd_stats["ag_before"] == 4
        assert fwd_stats["ag_after"] == 1
        assert fwd_stats["waits_before"] == 4
        assert fwd_stats["waits_after"] == 1
        assert fwd_stats["schedulable"] == 4
        assert all(dt == "tensorplay.bfloat16" for dt in fwd_stats["ag_in_dtypes"])

        # Backward: 4 fp32 reduce-scatters with schedulable wait_tensors -> bucketed to 1.
        assert bwd_stats["rs_before"] == 4
        assert bwd_stats["rs_after"] == 1
        assert bwd_stats["waits_before"] == 4
        assert bwd_stats["waits_after"] == 1
        assert bwd_stats["schedulable"] == 4
        assert all(dt == "tensorplay.float32" for dt in bwd_stats["rs_in_dtypes"])

        assert res["fwd_diff"] < 1e-5
        assert res["max_grad_diff"] < 1e-2


def test_fsdp2_compile_shard_dim1_and_hsdp_bucketing(tmp_path):
    """Verify compiled FSDP2 supports Shard(dim != 0) and 4-rank HSDP all-reduce bucketing."""
    shard1_body = r'''
import copy, json, sys
import tensorplay as tp
import tensorplay.distributed as dist
import tensorplay.nn as nn
from tensorplay.compiler.backends.stax.graph_passes.bucketing import (
    bucket_all_gather,
    bucket_reduce_scatter,
    is_all_gather_into_tensor,
    is_reduce_scatter_tensor,
)
from tensorplay.distributed.fsdp import fully_shard
from tensorplay.distributed.tensor import DeviceMesh, DTensor, Shard

rank = int(sys.argv[1])
world_size = int(sys.argv[2])
store_path = sys.argv[3]
out_path = sys.argv[4]

store = dist.FileStore(store_path, world_size)
dist.init_process_group("gloo", store=store, rank=rank, world_size=world_size)
try:
    mesh = DeviceMesh("cpu", [0, 1])
    tp.manual_seed(17)
    base = nn.Sequential(
        nn.Linear(8, 6, bias=False),
        nn.ReLU(),
        nn.Linear(6, 4, bias=False),
    )
    net_cmp = copy.deepcopy(base)
    fully_shard(net_cmp[0], mesh=mesh, shard_placement_fn=lambda p: Shard(1))
    fully_shard(net_cmp[2], mesh=mesh, shard_placement_fn=lambda p: Shard(1))
    fully_shard(net_cmp, mesh=mesh, shard_placement_fn=lambda p: Shard(1))

    counts = []
    def backend(gm, ex):
        ag0 = sum(1 for n in gm.graph.nodes if is_all_gather_into_tensor(n))
        rs0 = sum(1 for n in gm.graph.nodes if is_reduce_scatter_tensor(n))
        bucket_all_gather(gm)
        bucket_reduce_scatter(gm)
        gm.graph.lint()
        ag1 = sum(1 for n in gm.graph.nodes if is_all_gather_into_tensor(n))
        rs1 = sum(1 for n in gm.graph.nodes if is_reduce_scatter_tensor(n))
        counts.append({"ag": [ag0, ag1], "rs": [rs0, rs1]})
        return gm

    cnet = tp.compile(net_cmp, backend=backend)

    # Compute exact dense reference averaged across both ranks' distinct batches.
    batches = []
    for r in range(world_size):
        tp.manual_seed(600 + r)
        batches.append(tp.randn(3, 8))
    x_local = batches[rank]

    # Dense forward on local batch
    y_dense_local = base(x_local)

    # Dense averaged gradient across both ranks' batches
    ref_model = copy.deepcopy(base)
    total_loss = sum(ref_model(b).sum() for b in batches) / world_size
    total_loss.backward()

    y_cmp = cnet(x_local)
    y_cmp.sum().backward()

    fwd_diff = float((y_dense_local - y_cmp).abs().max().item())
    max_grad_diff = 0.0
    for p_ref, p_cmp in zip(ref_model.parameters(), net_cmp.parameters()):
        expected_shard = p_ref.grad.chunk(world_size, dim=1)[rank]
        actual_shard = p_cmp.grad.to_local() if isinstance(p_cmp.grad, DTensor) else p_cmp.grad
        max_grad_diff = max(
            max_grad_diff, float((expected_shard - actual_shard).abs().max().item())
        )

    with open(out_path, "w") as fp:
        json.dump(
            {"counts": counts, "fwd_diff": fwd_diff, "max_grad_diff": max_grad_diff},
            fp,
        )
finally:
    dist.destroy_process_group()
'''
    shard1_res = _run_workers(tmp_path / "shard1", shard1_body, world_size=2)
    for res in shard1_res:
        assert res["counts"][0]["ag"] == [2, 1]
        assert res["counts"][1]["rs"] == [2, 1]
        assert res["fwd_diff"] < 1e-5
        assert res["max_grad_diff"] < 1e-5

    hsdp_body = r'''
import copy, json, sys
import tensorplay as tp
import tensorplay.distributed as dist
import tensorplay.nn as nn
from tensorplay.compiler.backends.stax.graph_passes.bucketing import (
    bucket_all_gather,
    bucket_reduce_scatter,
    bucket_all_reduce,
    is_all_gather_into_tensor,
    is_reduce_scatter_tensor,
    is_all_reduce_tensor,
)
from tensorplay.distributed.fsdp import fully_shard
from tensorplay.distributed.tensor import DeviceMesh, DTensor

rank = int(sys.argv[1])
world_size = int(sys.argv[2])
store_path = sys.argv[3]
out_path = sys.argv[4]

store = dist.FileStore(store_path, world_size)
dist.init_process_group("gloo", store=store, rank=rank, world_size=world_size)
try:
    mesh = DeviceMesh("cpu", [[0, 1], [2, 3]], mesh_dim_names=("rep", "shard"))
    tp.manual_seed(29)
    base = nn.Sequential(nn.Linear(8, 6), nn.ReLU(), nn.Linear(6, 4))
    net_ref = copy.deepcopy(base)
    net_cmp = copy.deepcopy(base)
    for net in (net_ref, net_cmp):
        fully_shard(net[0], mesh=mesh)
        fully_shard(net[2], mesh=mesh)
        fully_shard(net, mesh=mesh)

    counts = []
    def backend(gm, ex):
        ag0 = sum(1 for n in gm.graph.nodes if is_all_gather_into_tensor(n))
        rs0 = sum(1 for n in gm.graph.nodes if is_reduce_scatter_tensor(n))
        ar0 = sum(1 for n in gm.graph.nodes if is_all_reduce_tensor(n))
        bucket_all_gather(gm)
        bucket_reduce_scatter(gm)
        bucket_all_reduce(gm)
        gm.graph.lint()
        ag1 = sum(1 for n in gm.graph.nodes if is_all_gather_into_tensor(n))
        rs1 = sum(1 for n in gm.graph.nodes if is_reduce_scatter_tensor(n))
        ar1 = sum(1 for n in gm.graph.nodes if is_all_reduce_tensor(n))
        counts.append({"ag": [ag0, ag1], "rs": [rs0, rs1], "ar": [ar0, ar1]})
        return gm

    cnet = tp.compile(net_cmp, backend=backend)
    tp.manual_seed(700 + rank)
    x = tp.randn(3, 8)
    y_ref = net_ref(x)
    y_ref.sum().backward()
    y_cmp = cnet(x)
    y_cmp.sum().backward()

    fwd_diff = float((y_ref - y_cmp).abs().max().item())
    max_grad_diff = 0.0
    for p1, p2 in zip(net_ref.parameters(), net_cmp.parameters()):
        g1 = p1.grad.to_local() if isinstance(p1.grad, DTensor) else p1.grad
        g2 = p2.grad.to_local() if isinstance(p2.grad, DTensor) else p2.grad
        max_grad_diff = max(max_grad_diff, float((g1 - g2).abs().max().item()))

    with open(out_path, "w") as fp:
        json.dump(
            {"counts": counts, "fwd_diff": fwd_diff, "max_grad_diff": max_grad_diff},
            fp,
        )
finally:
    dist.destroy_process_group()
'''
    hsdp_res = _run_workers(tmp_path / "hsdp", hsdp_body, world_size=4)
    for res in hsdp_res:
        assert res["counts"][0]["ag"] == [4, 1]
        assert res["counts"][1]["rs"] == [4, 1]
        assert res["counts"][1]["ar"] == [4, 1]
        assert res["fwd_diff"] < 1e-5
        assert res["max_grad_diff"] < 1e-5


# ---------------------------------------------------------------------------
# 2. DCP load zero-snapshot default + multi-threaded reader + async_save
# ---------------------------------------------------------------------------


def test_dcp_load_skips_full_snapshot_by_default_and_supports_opt_in_rollback(
    tmp_path, monkeypatch
):
    ckpt_dir = tmp_path / "ckpt"
    source = {
        "w1": tp.arange(16, dtype=tp.float32).reshape(4, 4),
        "w2": tp.linspace(0.0, 1.0, 8),
    }
    dcp.save(source, checkpoint_id=ckpt_dir)

    snapshot_calls = []
    orig_snapshot = state_dict_loader._snapshot_state_dict

    def spy_snapshot(sd):
        snapshot_calls.append(len(sd))
        return orig_snapshot(sd)

    monkeypatch.setattr(state_dict_loader, "_snapshot_state_dict", spy_snapshot)

    target = {"w1": tp.zeros((4, 4)), "w2": tp.zeros((8,))}
    orig_w1_ptr = target["w1"].data_ptr()
    dcp.load(target, checkpoint_id=ckpt_dir)

    assert snapshot_calls == [], "default load must not full-clone state_dict"
    assert target["w1"].data_ptr() == orig_w1_ptr
    assert tp.allclose(target["w1"], source["w1"])
    assert tp.allclose(target["w2"], source["w2"])

    # Opt-in rollback=True snapshots tensors and restores in-place mutations on error.
    class FailingMidReadReader(FileSystemReader):
        def read_data(self, plan, planner):
            t = planner.resolve_tensor(plan.items[0]).detach()
            t.fill_(999.0)
            raise RuntimeError("injected mid-load I/O failure")

    protected = {"w1": tp.full((4, 4), 3.0), "w2": tp.full((8,), 5.0)}
    with pytest.raises(
        (RuntimeError, dcp.CheckpointException),
        match="injected mid-load I/O failure",
    ):
        dcp.load(
            protected,
            storage_reader=FailingMidReadReader(ckpt_dir),
            rollback=True,
        )
    assert len(snapshot_calls) == 1
    assert tp.allclose(protected["w1"], tp.full((4, 4), 3.0))
    assert tp.allclose(protected["w2"], tp.full((8,), 5.0))


def test_dcp_filesystem_reader_multithreaded_roundtrip(tmp_path):
    ckpt_dir = tmp_path / "mt_ckpt"
    tp.manual_seed(1234)
    source = {
        f"layer_{i}.weight": tp.randn(16, 16) for i in range(8)
    }
    source["meta_step"] = {"epoch": 3, "step": 42}
    source["meta_tags"] = ["train", "v1"]

    writer = FileSystemWriter(
        ckpt_dir,
        single_file_per_rank=False,
        thread_count=4,
    )
    dcp.save(source, storage_writer=writer)

    distcp_files = list(ckpt_dir.glob("*.distcp"))
    assert len(distcp_files) >= 8

    with pytest.raises(ValueError, match="thread_count must be positive"):
        FileSystemReader(ckpt_dir, thread_count=0)

    target = {f"layer_{i}.weight": tp.zeros(16, 16) for i in range(8)}
    target["meta_step"] = {"epoch": 0, "step": 0}
    target["meta_tags"] = []

    reader = FileSystemReader(ckpt_dir, thread_count=4)
    assert reader.thread_count == 4
    dcp.load(target, storage_reader=reader)

    for i in range(8):
        assert tp.allclose(target[f"layer_{i}.weight"], source[f"layer_{i}.weight"])
    assert target["meta_step"] == {"epoch": 3, "step": 42}
    assert target["meta_tags"] == ["train", "v1"]


def test_dcp_async_save_roundtrip_cpu_and_cuda(tmp_path):
    # CPU-only default async_save without explicit storage_writer
    cpu_dir = tmp_path / "async_cpu"
    cpu_src = {
        "w": tp.arange(12, dtype=tp.float32).reshape(3, 4),
        "step": 7,
    }
    fut = dcp.async_save(cpu_src, checkpoint_id=cpu_dir)
    md = fut.result(timeout=30)
    assert "w" in md.state_dict_metadata

    cpu_dst = {"w": tp.zeros((3, 4)), "step": 0}
    dcp.load(cpu_dst, checkpoint_id=cpu_dir)
    assert tp.allclose(cpu_dst["w"], cpu_src["w"])
    assert cpu_dst["step"] == 7

    if not tp.cuda.is_available():
        return

    # CUDA default async_save (uses pinned memory + non-blocking copy cleanly)
    cuda_dir = tmp_path / "async_cuda"
    cuda_src = {"w": tp.arange(32, dtype=tp.float32, device="cuda").reshape(4, 8)}
    recorded_opts = []
    orig_opts = state_dict_saver.StagingOptions

    def capture_opts(**kwargs):
        opts = orig_opts(**kwargs)
        recorded_opts.append(opts)
        return opts

    prev_opts = state_dict_saver.StagingOptions
    state_dict_saver.StagingOptions = capture_opts
    try:
        fut_cuda = dcp.async_save(cuda_src, checkpoint_id=cuda_dir)
        fut_cuda.result(timeout=30)
    finally:
        state_dict_saver.StagingOptions = prev_opts

    assert len(recorded_opts) == 1
    assert recorded_opts[0].use_pinned_memory is True
    assert recorded_opts[0].use_non_blocking_copy is True

    cuda_dst = {"w": tp.zeros((4, 8), device="cuda")}
    dcp.load(cuda_dst, checkpoint_id=cuda_dir)
    assert tp.allclose(cuda_dst["w"].cpu(), cuda_src["w"].cpu())

    # Explicit async DefaultStager on CUDA returns AsyncSaveResponse with exact data
    cuda_async_dir = tmp_path / "async_cuda_stager"
    cuda_src2 = {"w": tp.linspace(1.0, 16.0, 16, device="cuda").reshape(4, 4)}
    stager = DefaultStager(
        StagingOptions(
            use_pinned_memory=True,
            use_shared_memory=False,
            use_async_staging=True,
            use_non_blocking_copy=True,
        )
    )
    try:
        resp = dcp.async_save(
            cuda_src2, checkpoint_id=cuda_async_dir, async_stager=stager
        )
        assert isinstance(resp, AsyncSaveResponse)
        resp.staging_completion.result(timeout=30)
        resp.upload_completion.result(timeout=30)
    finally:
        stager.close()

    cuda_dst2 = {"w": tp.zeros((4, 4), device="cuda")}
    dcp.load(cuda_dst2, checkpoint_id=cuda_async_dir)
    assert tp.allclose(cuda_dst2["w"].cpu(), cuda_src2["w"].cpu())


# ---------------------------------------------------------------------------
# 3. SequenceParallel src_data_rank forwarding
# ---------------------------------------------------------------------------


def test_sequence_parallel_forwards_src_data_rank(tmp_path):
    """Verify SequenceParallel._replicate honors custom src_data_rank (1 and None)."""
    body = r'''
import json, sys
import tensorplay as tp
import tensorplay.distributed as dist
import tensorplay.nn as nn
from tensorplay.distributed.tensor import DeviceMesh
from tensorplay.distributed.tensor.parallel import SequenceParallel, parallelize_module

rank = int(sys.argv[1])
world_size = int(sys.argv[2])
store_path = sys.argv[3]
out_path = sys.argv[4]

store = dist.FileStore(store_path, world_size)
dist.init_process_group("gloo", store=store, rank=rank, world_size=world_size)
try:
    mesh = DeviceMesh("cpu", [0, 1])

    # Case 1: src_data_rank=1 broadcasts rank 1's parameters to rank 0.
    mod1 = nn.Module()
    mod1.norm = nn.LayerNorm(4)
    with tp.no_grad():
        mod1.norm.weight.fill_(10.0 + rank)
        mod1.norm.bias.fill_(20.0 + rank)
    parallelize_module(mod1, mesh, {"norm": SequenceParallel()}, src_data_rank=1)
    w1 = mod1.norm.weight.to_local().tolist()
    b1 = mod1.norm.bias.to_local().tolist()

    # Case 2: src_data_rank=None skips broadcast and preserves each rank's local values.
    mod2 = nn.Module()
    mod2.norm = nn.LayerNorm(4)
    with tp.no_grad():
        mod2.norm.weight.fill_(30.0 + rank)
        mod2.norm.bias.fill_(40.0 + rank)
    parallelize_module(mod2, mesh, {"norm": SequenceParallel()}, src_data_rank=None)
    w2 = mod2.norm.weight.to_local().tolist()
    b2 = mod2.norm.bias.to_local().tolist()

    with open(out_path, "w") as fp:
        json.dump({"rank": rank, "w1": w1, "b1": b1, "w2": w2, "b2": b2}, fp)
finally:
    dist.destroy_process_group()
'''
    results = _run_workers(tmp_path, body, world_size=2)
    for res in results:
        assert res["w1"] == [11.0, 11.0, 11.0, 11.0]
        assert res["b1"] == [21.0, 21.0, 21.0, 21.0]
        assert res["w2"] == [30.0 + res["rank"]] * 4
        assert res["b2"] == [40.0 + res["rank"]] * 4


# ---------------------------------------------------------------------------
# 4. Context Parallel _AllGatherRotater async overlap + numerical match
# ---------------------------------------------------------------------------


def test_context_parallel_all_gather_rotater_async_overlap_2rank(tmp_path):
    """Verify _AllGatherRotater issues non-blocking async all-gather and
    ring attention forward + backward match dense SDPA.
    """
    body = r'''
import json, sys
import tensorplay as tp
import tensorplay.distributed as dist
import tensorplay.nn.functional as F
from tensorplay.distributed.tensor import DeviceMesh
from tensorplay.distributed.tensor.experimental._context_parallel._attention import (
    _AllGatherRotater,
    _RotateMethod,
    context_parallel,
    set_rotate_method,
)

rank = int(sys.argv[1])
world_size = int(sys.argv[2])
store_path = sys.argv[3]
out_path = sys.argv[4]

store = dist.FileStore(store_path, world_size)
dist.init_process_group("gloo", store=store, rank=rank, world_size=world_size)
try:
    mesh = DeviceMesh("cpu", [0, 1])
    pg = mesh.get_group()

    # 1. Direct _AllGatherRotater async initiation check.
    rotater = _AllGatherRotater(pg, seq_dim=2)
    local_buf = tp.full((4,), float(rank + 1))
    rotater.exchange_buffers(local_buf)
    launched_async = rotater._work is not None
    peer_chunk = rotater.next_buffer()
    waited_cleanly = rotater._work is None
    expected_peer_val = float((1 - rank) + 1)
    rotater_diff = float((peer_chunk - expected_peer_val).abs().max().item())

    # 2. Full ring attention forward + backward with ALL_GATHER rotater (non-causal & causal).
    set_rotate_method("allgather")
    tp.manual_seed(55)
    q_full = tp.randn(2, 4, 16, 8)
    k_full = tp.randn(2, 4, 16, 8)
    v_full = tp.randn(2, 4, 16, 8)

    max_out_diff = 0.0
    max_grad_diff = 0.0
    for is_causal in (False, True):
        q_ref = q_full.clone().requires_grad_(True)
        k_ref = k_full.clone().requires_grad_(True)
        v_ref = v_full.clone().requires_grad_(True)
        out_ref = F.scaled_dot_product_attention(q_ref, k_ref, v_ref, is_causal=is_causal)
        out_ref.sum().backward()

        q_cp = q_full.clone().requires_grad_(True)
        k_cp = k_full.clone().requires_grad_(True)
        v_cp = v_full.clone().requires_grad_(True)
        with context_parallel(mesh, buffers=[q_cp, k_cp, v_cp], buffer_seq_dims=[2, 2, 2]):
            out_cp = F.scaled_dot_product_attention(q_cp, k_cp, v_cp, is_causal=is_causal)
            out_cp.sum().backward()

        # Gather output & grads from CP shards using unsharding comparison on chunk order.
        # In load-balanced mode, rank 0 holds chunks [0, 3] and rank 1 holds chunks [1, 2].
        if is_causal:
            ref_chunks = out_ref.chunk(4, dim=2)
            expected_out = (
                tp.cat([ref_chunks[0], ref_chunks[3]], dim=2)
                if rank == 0
                else tp.cat([ref_chunks[1], ref_chunks[2]], dim=2)
            )
            dq_chunks = q_ref.grad.chunk(4, dim=2)
            expected_dq = (
                tp.cat([dq_chunks[0], dq_chunks[3]], dim=2)
                if rank == 0
                else tp.cat([dq_chunks[1], dq_chunks[2]], dim=2)
            )
            dk_chunks = k_ref.grad.chunk(4, dim=2)
            expected_dk = (
                tp.cat([dk_chunks[0], dk_chunks[3]], dim=2)
                if rank == 0
                else tp.cat([dk_chunks[1], dk_chunks[2]], dim=2)
            )
            dv_chunks = v_ref.grad.chunk(4, dim=2)
            expected_dv = (
                tp.cat([dv_chunks[0], dv_chunks[3]], dim=2)
                if rank == 0
                else tp.cat([dv_chunks[1], dv_chunks[2]], dim=2)
            )
        else:
            ref_chunks = out_ref.chunk(4, dim=2)
            expected_out = (
                tp.cat([ref_chunks[0], ref_chunks[3]], dim=2)
                if rank == 0
                else tp.cat([ref_chunks[1], ref_chunks[2]], dim=2)
            )
            dq_chunks = q_ref.grad.chunk(4, dim=2)
            expected_dq = (
                tp.cat([dq_chunks[0], dq_chunks[3]], dim=2)
                if rank == 0
                else tp.cat([dq_chunks[1], dq_chunks[2]], dim=2)
            )
            dk_chunks = k_ref.grad.chunk(4, dim=2)
            expected_dk = (
                tp.cat([dk_chunks[0], dk_chunks[3]], dim=2)
                if rank == 0
                else tp.cat([dk_chunks[1], dk_chunks[2]], dim=2)
            )
            dv_chunks = v_ref.grad.chunk(4, dim=2)
            expected_dv = (
                tp.cat([dv_chunks[0], dv_chunks[3]], dim=2)
                if rank == 0
                else tp.cat([dv_chunks[1], dv_chunks[2]], dim=2)
            )

        max_out_diff = max(max_out_diff, float((out_cp - expected_out).abs().max().item()))
        max_grad_diff = max(
            max_grad_diff,
            float((q_cp.grad - expected_dq).abs().max().item()),
            float((k_cp.grad - expected_dk).abs().max().item()),
            float((v_cp.grad - expected_dv).abs().max().item()),
        )

    with open(out_path, "w") as fp:
        json.dump(
            {
                "launched_async": launched_async,
                "waited_cleanly": waited_cleanly,
                "rotater_diff": rotater_diff,
                "max_out_diff": max_out_diff,
                "max_grad_diff": max_grad_diff,
            },
            fp,
        )
finally:
    dist.destroy_process_group()
'''
    results = _run_workers(tmp_path, body, world_size=2)
    for res in results:
        assert res["launched_async"] is True
        assert res["waited_cleanly"] is True
        assert res["rotater_diff"] == 0.0
        assert res["max_out_diff"] < 1e-5
        assert res["max_grad_diff"] < 1e-5


# ---------------------------------------------------------------------------
# 5. Real 2-rank Gloo PP schedules (GPipe / 1F1B / DualPipeV + OVERLAP_F_B)
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("schedule_name", ["GPipe", "1F1B", "DualPipeV"])
def test_pipeline_schedules_2rank_gloo_exact_match_eager(tmp_path, schedule_name):
    """Run real 2-rank Gloo GPipe, 1F1B, and DualPipeV (train + eval) and verify
    exact output and gradient equivalence against an eager single-rank model.
    """
    body = r'''
import json, sys
import tensorplay as tp
import tensorplay.distributed as dist
import tensorplay.nn as nn
from tensorplay.distributed.pipelining import (
    PipelineStage,
    Schedule1F1B,
    ScheduleDualPipeV,
    ScheduleGPipe,
)

rank = int(sys.argv[1])
world_size = int(sys.argv[2])
store_path = sys.argv[3]
out_path = sys.argv[4]
schedule_name = sys.argv[5]

store = dist.FileStore(store_path, world_size)
dist.init_process_group("gloo", store=store, rank=rank, world_size=world_size)
try:
    n_mb = 6 if schedule_name == "DualPipeV" else 4
    loss_fn = lambda out, target: ((out - target) ** 2).mean()

    tp.manual_seed(777)
    if schedule_name in ("GPipe", "1F1B"):
        layers = [
            nn.Sequential(nn.Linear(8, 8), nn.ReLU()),
            nn.Linear(8, 4),
        ]
        stage = PipelineStage(layers[rank], stage_index=rank, num_stages=2, device="cpu")
        sched_cls = ScheduleGPipe if schedule_name == "GPipe" else Schedule1F1B
        sched = sched_cls(stage, n_microbatches=n_mb, loss_fn=loss_fn)

        tp.manual_seed(888)
        x = tp.randn(n_mb * 2, 8)
        target = tp.randn(n_mb * 2, 4)
        losses = []
        out_train = sched.step(x) if rank == 0 else sched.step(target=target, losses=losses)
        grads = {str(rank): [p.grad.tolist() for p in layers[rank].parameters()]}

        out_eval = sched.eval(x) if rank == 0 else sched.eval()
        overlap_count = 0
    else:
        layers = [
            nn.Sequential(nn.Linear(8, 8), nn.ReLU()),
            nn.Sequential(nn.Linear(8, 8), nn.ReLU()),
            nn.Sequential(nn.Linear(8, 8), nn.ReLU()),
            nn.Linear(8, 4),
        ]
        stage_ids = [0, 3] if rank == 0 else [1, 2]
        stages = [
            PipelineStage(layers[sid], stage_index=sid, num_stages=4, device="cpu")
            for sid in stage_ids
        ]
        sched = ScheduleDualPipeV(stages, n_microbatches=n_mb, loss_fn=loss_fn)

        tp.manual_seed(888)
        x = tp.randn(n_mb * 2, 8)
        target = tp.randn(n_mb * 2, 4)
        losses = []
        out_train = (
            sched.step(x, target=target, losses=losses) if rank == 0 else sched.step()
        )
        grads = {
            str(sid): [p.grad.tolist() for p in layers[sid].parameters()]
            for sid in stage_ids
        }
        overlap_count = int(sched._overlap_f_b_executed)
        out_eval = sched.eval(x) if rank == 0 else sched.eval()

    with open(out_path, "w") as fp:
        json.dump(
            {
                "rank": rank,
                "n_mb": n_mb,
                "out_train": out_train.tolist() if out_train is not None else None,
                "out_eval": out_eval.tolist() if out_eval is not None else None,
                "grads": grads,
                "losses": [float(loss.item()) for loss in losses],
                "overlap_count": overlap_count,
            },
            fp,
        )
finally:
    dist.destroy_process_group()
'''
    results = _run_workers(
        tmp_path, body, world_size=2, extra_args=[schedule_name]
    )
    n_mb = results[0]["n_mb"]

    # Build identical single-rank eager reference model
    tp.manual_seed(777)
    if schedule_name in ("GPipe", "1F1B"):
        ref_layers = [
            nn.Sequential(nn.Linear(8, 8), nn.ReLU()),
            nn.Linear(8, 4),
        ]
        last_rank = 1
    else:
        ref_layers = [
            nn.Sequential(nn.Linear(8, 8), nn.ReLU()),
            nn.Sequential(nn.Linear(8, 8), nn.ReLU()),
            nn.Sequential(nn.Linear(8, 8), nn.ReLU()),
            nn.Linear(8, 4),
        ]
        last_rank = 0
    ref_model = nn.Sequential(*ref_layers)

    tp.manual_seed(888)
    x = tp.randn(n_mb * 2, 8)
    target = tp.randn(n_mb * 2, 4)
    y_ref = ref_model(x)
    loss_ref = ((y_ref - target) ** 2).mean()
    loss_ref.backward()

    out_train = tp.tensor(results[last_rank]["out_train"])
    out_eval = tp.tensor(results[last_rank]["out_eval"])
    assert tp.allclose(out_train, y_ref, atol=1e-5, rtol=1e-5)
    assert tp.allclose(out_eval, y_ref, atol=1e-5, rtol=1e-5)
    assert len(results[last_rank]["losses"]) == n_mb
    assert abs(sum(results[last_rank]["losses"]) / n_mb - float(loss_ref.item())) < 1e-5

    combined_grads: dict[str, list] = {}
    for res in results:
        combined_grads.update(res["grads"])
    for sid, layer in enumerate(ref_layers):
        for p_ref, g_pp in zip(layer.parameters(), combined_grads[str(sid)]):
            assert tp.allclose(p_ref.grad, tp.tensor(g_pp), atol=1e-5, rtol=1e-5)

    if schedule_name == "DualPipeV":
        for res in results:
            assert res["overlap_count"] > 0


@pytest.mark.skipif(not tp.cuda.is_available(), reason="requires CUDA")
def test_dualpipev_overlap_f_b_cuda_stream_matches_eager():
    """Verify DualPipeV OVERLAP_F_B executes on CUDA overlap stream with exact results."""
    from tensorplay.distributed.pipelining import PipelineStage, ScheduleDualPipeV

    was_init = dist.is_initialized()
    if not was_init:
        dist.init_process_group("gloo", store=dist.HashStore(), rank=0, world_size=1)
    try:
        tp.manual_seed(321)
        layers_ref = [
            nn.Sequential(nn.Linear(16, 16), nn.ReLU()).cuda(),
            nn.Linear(16, 8).cuda(),
        ]
        ref_model = nn.Sequential(*layers_ref)
        layers_pp = [
            nn.Sequential(nn.Linear(16, 16), nn.ReLU()).cuda(),
            nn.Linear(16, 8).cuda(),
        ]
        for l_ref, l_pp in zip(layers_ref, layers_pp):
            l_pp.load_state_dict(l_ref.state_dict())

        stages = [
            PipelineStage(layers_pp[0], stage_index=0, num_stages=2, device="cuda"),
            PipelineStage(layers_pp[1], stage_index=1, num_stages=2, device="cuda"),
        ]
        loss_fn = lambda out, target: ((out - target) ** 2).mean()
        sched = ScheduleDualPipeV(stages, n_microbatches=4, loss_fn=loss_fn)

        tp.manual_seed(654)
        x = tp.randn(8, 16, device="cuda")
        target = tp.randn(8, 8, device="cuda")

        y_ref = ref_model(x)
        ((y_ref - target) ** 2).mean().backward()

        losses = []
        y_pp = sched.step(x, target=target, losses=losses)

        assert sched._overlap_f_b_executed > 0
        assert len(sched._overlap_streams) >= 1
        assert tp.allclose(y_pp, y_ref, atol=1e-5, rtol=1e-5)
        for l_ref, l_pp in zip(layers_ref, layers_pp):
            for p_ref, p_pp in zip(l_ref.parameters(), l_pp.parameters()):
                assert tp.allclose(p_pp.grad, p_ref.grad, atol=1e-5, rtol=1e-5)
    finally:
        if not was_init and dist.is_initialized():
            dist.destroy_process_group()


# ---------------------------------------------------------------------------
# 6. SymmetricMemory reduce_scatter_offset (multi-rank) + CUDA Triton kernel
# ---------------------------------------------------------------------------


def test_symmetric_memory_reduce_scatter_offset_2rank_no_all_gather(tmp_path):
    """Verify multi-rank reduce_scatter_offset uses reduce_scatter/reduce (never
    all_gather) across dim=0, dim=1, permuted dst_ranks, uneven offsets, and avg.
    """
    body = r'''
import json, sys
import tensorplay as tp
import tensorplay.distributed as dist
from tensorplay.distributed import _symmetric_memory as symm_mem

rank = int(sys.argv[1])
world_size = int(sys.argv[2])
store_path = sys.argv[3]
out_path = sys.argv[4]

store = dist.FileStore(store_path, world_size)
dist.init_process_group("gloo", store=store, rank=rank, world_size=world_size)
try:
    pg = dist.group.WORLD

    # Guard against regression back to O(W) all_gather.
    def forbidden_all_gather(*args, **kwargs):
        raise AssertionError("reduce_scatter_offset must not call dist.all_gather")

    orig_ag = symm_mem.dist.all_gather
    symm_mem.dist.all_gather = forbidden_all_gather
    try:
        # Rank 0 input = base * 1, Rank 1 input = base * 2 -> sum = base * 3, avg = base * 1.5.
        base = tp.arange(16, dtype=tp.float32).reshape(4, 4)
        local_in = base * float(rank + 1)

        # Case 1: dim=0 equal blocks, sum (uses dist.reduce_scatter)
        out_dim0_sum = [tp.zeros((2, 4))]
        symm_mem.reduce_scatter_offset(local_in, out_dim0_sum, pg, dim=0, red_op="sum")
        exp_dim0_sum = (base * 3.0).chunk(2, dim=0)[rank]
        diff_dim0_sum = float((out_dim0_sum[0] - exp_dim0_sum).abs().max().item())

        # Case 2: dim=1 equal blocks, permuted dst_ranks=[1, 0], avg (uses dist.reduce_scatter)
        out_dim1_avg = [tp.zeros((4, 2))]
        symm_mem.reduce_scatter_offset(
            local_in, out_dim1_avg, pg, dim=1, offsets=[2, 4], dst_ranks=[1, 0], red_op="avg"
        )
        # Rank 0 receives block 1 (cols 2..4); Rank 1 receives block 0 (cols 0..2).
        exp_dim1_avg = (base * 1.5).chunk(2, dim=1)[1 - rank]
        diff_dim1_avg = float((out_dim1_avg[0] - exp_dim1_avg).abs().max().item())

        # Case 3: dim=0 uneven offsets [1, 4], sum (uses per-block dist.reduce)
        out_uneven = [tp.zeros((1, 4))] if rank == 0 else [tp.zeros((3, 4))]
        symm_mem.reduce_scatter_offset(
            local_in, out_uneven, pg, dim=0, offsets=[1, 4], dst_ranks=[0, 1], red_op="sum"
        )
        exp_uneven = (base * 3.0).narrow(0, 0, 1) if rank == 0 else (base * 3.0).narrow(0, 1, 3)
        diff_uneven = float((out_uneven[0] - exp_uneven).abs().max().item())

        # Case 4: multi-block routing dst_ranks=[0, 0], dim=1, avg
        out_multi = [tp.zeros((4, 1)), tp.zeros((4, 3))] if rank == 0 else []
        symm_mem.reduce_scatter_offset(
            local_in, out_multi, pg, dim=1, offsets=[1, 4], dst_ranks=[0, 0], red_op="avg"
        )
        if rank == 0:
            diff_multi = max(
                float((out_multi[0] - (base * 1.5).narrow(1, 0, 1)).abs().max().item()),
                float((out_multi[1] - (base * 1.5).narrow(1, 1, 3)).abs().max().item()),
            )
        else:
            diff_multi = 0.0
    finally:
        symm_mem.dist.all_gather = orig_ag

    with open(out_path, "w") as fp:
        json.dump(
            {
                "diff_dim0_sum": diff_dim0_sum,
                "diff_dim1_avg": diff_dim1_avg,
                "diff_uneven": diff_uneven,
                "diff_multi": diff_multi,
            },
            fp,
        )
finally:
    dist.destroy_process_group()
'''
    results = _run_workers(tmp_path, body, world_size=2)
    for res in results:
        assert res["diff_dim0_sum"] == 0.0
        assert res["diff_dim1_avg"] == 0.0
        assert res["diff_uneven"] == 0.0
        assert res["diff_multi"] == 0.0


@pytest.mark.parametrize("dtype", [tp.float16, tp.bfloat16, tp.float32])
@pytest.mark.parametrize("average", [False, True])
def test_reduce_partials_first_dim_kernel_cpu_and_cuda_triton(dtype, average):
    """Verify reduce_partials_first_dim_kernel on CPU fallback and CUDA Triton kernel."""
    tp.manual_seed(99)
    group_size = 4
    shape = (group_size, 17, 131)

    # CPU fallback check
    partials_cpu = tp.randn(shape, dtype=tp.float32).to(dtype)
    out_cpu = tp.empty(shape[1:], dtype=dtype)
    ret_cpu = _triton_kernels.reduce_partials_first_dim_kernel(
        partials_cpu, out_cpu, group_size, average=average
    )
    assert ret_cpu is out_cpu
    ref_cpu = partials_cpu.to(tp.float32).sum(dim=0)
    if average:
        ref_cpu = ref_cpu / group_size
    ref_cpu = ref_cpu.to(dtype)
    assert tp.allclose(out_cpu, ref_cpu, atol=1e-3, rtol=1e-3)

    if not tp.cuda.is_available():
        return

    # CUDA Triton kernel check (also verify triton_reduce_partials_first_dim + reduce_partials)
    assert _triton_kernels._HAS_TRITON is True
    partials_cuda = partials_cpu.cuda()
    out_cuda = tp.empty(shape[1:], dtype=dtype, device="cuda")
    ret_cuda = _triton_kernels.reduce_partials_first_dim_kernel(
        partials_cuda, out_cuda, group_size, average=average
    )
    assert ret_cuda is out_cuda
    assert tp.allclose(out_cuda.cpu(), ref_cpu, atol=1e-3, rtol=1e-3)

    reduce_op = "avg" if average else "sum"
    via_helper = symm_mem.triton_reduce_partials_first_dim(
        partials_cuda, reduce_op=reduce_op, output_dtype=dtype, group_size=group_size
    )
    assert via_helper is not None
    assert tp.allclose(via_helper.cpu(), ref_cpu, atol=1e-3, rtol=1e-3)

    via_reduce = symm_mem.reduce_partials(
        partials_cuda,
        dim=0,
        reduce_op=reduce_op,
        output_dtype=dtype,
        group_size=group_size,
    )
    assert tp.allclose(via_reduce.cpu(), ref_cpu, atol=1e-3, rtol=1e-3)


def test_bucketing_all_gather_multidtype_preserves_dtypes_and_fp32_precision(
    tmp_path,
):
    """Verify mode='custom_ops_multidtype' buckets mixed bf16 + fp32 all_gather_async
    without downcasting fp32, preserving exact dtypes and full fp32 precision
    (including unaligned preceding byte sizes and strided 1D inputs).
    """
    body = r'''
import json, sys
import tensorplay as tp
import tensorplay.distributed as dist
from tensorplay.compiler.backends.stax.graph_passes.bucketing import (
    bucket_all_gather,
    is_all_gather_into_tensor,
    is_wait_tensor,
)
from tensorplay.distributed.fsdp._fully_shard._fsdp_state import (
    _ensure_traceable_collective_ops,
)
from tensorplay.graph import Graph, GraphModule

rank = int(sys.argv[1])
world_size = int(sys.argv[2])
store_path = sys.argv[3]
out_path = sys.argv[4]

store = dist.FileStore(store_path, world_size)
dist.init_process_group("gloo", store=store, rank=rank, world_size=world_size)
try:
    pg = dist.group.WORLD
    group_name = pg.group_name
    ag_op, _, _, wait_op, _ = _ensure_traceable_collective_ops()

    # Build a graph with 3 mixed-dtype all_gather_async ops:
    # - a: bfloat16 shape (3,) -> 6 bytes (not 4-byte aligned!)
    # - b: float32 shape (5,) with values that bfloat16 would corrupt
    # - c: float32 shape (2, 3)
    g = Graph()
    p_bf16 = g.placeholder("a_bf16")
    p_fp32_1d = g.placeholder("b_fp32")
    p_fp32_2d = g.placeholder("c_fp32")

    p_bf16.meta["val"] = tp.empty((3,), dtype=tp.bfloat16)
    p_fp32_1d.meta["val"] = tp.empty((5,), dtype=tp.float32)
    p_fp32_2d.meta["val"] = tp.empty((2, 3), dtype=tp.float32)

    ag0 = g.call_function(ag_op, (p_bf16, group_name, 1.0, "", "", 1.0), {})
    ag0.meta["val"] = tp.empty((3 * world_size,), dtype=tp.bfloat16)
    w0 = g.call_function(wait_op, (ag0,), {})
    w0.meta["val"] = tp.empty((3 * world_size,), dtype=tp.bfloat16)

    ag1 = g.call_function(ag_op, (p_fp32_1d, group_name, 1.0, "", "", 1.0), {})
    ag1.meta["val"] = tp.empty((5 * world_size,), dtype=tp.float32)
    w1 = g.call_function(wait_op, (ag1,), {})
    w1.meta["val"] = tp.empty((5 * world_size,), dtype=tp.float32)

    ag2 = g.call_function(ag_op, (p_fp32_2d, group_name, 1.0, "", "", 1.0), {})
    ag2.meta["val"] = tp.empty((2 * world_size, 3), dtype=tp.float32)
    w2 = g.call_function(wait_op, (ag2,), {})
    w2.meta["val"] = tp.empty((2 * world_size, 3), dtype=tp.float32)

    g.output((w0, w1, w2))
    gm = GraphModule(tp.nn.Module(), g)
    gm.recompile()

    ag_before = sum(1 for n in gm.graph.nodes if is_all_gather_into_tensor(n))
    wait_before = sum(1 for n in gm.graph.nodes if is_wait_tensor(n))

    bucket_all_gather(gm, mode="custom_ops_multidtype")
    gm.graph.lint()

    ag_after = sum(1 for n in gm.graph.nodes if is_all_gather_into_tensor(n))
    wait_after = sum(1 for n in gm.graph.nodes if is_wait_tensor(n))

    # Construct rank-specific inputs; make b_fp32 a non-contiguous 1D strided slice
    # containing values that differ from their bfloat16 rounding by ~1e-6.
    def make_inputs(r: int):
        a = tp.tensor([1.5 + r, -2.25 + r, 3.75 + r], dtype=tp.bfloat16)
        b_full = tp.tensor(
            [
                1.0000012 + r,
                0.0,
                0.12345679 + r,
                0.0,
                -3.1415927 + r,
                0.0,
                2.7182817 + r,
                0.0,
                0.00012345 + r,
                0.0,
            ],
            dtype=tp.float32,
        )
        b = b_full[::2]  # non-contiguous 1D tensor (stride 2)
        c = tp.tensor(
            [
                [1.0000051 + r, 2.0000093 + r, 3.0000042 + r],
                [4.0000076 + r, 5.0000019 + r, 6.0000085 + r],
            ],
            dtype=tp.float32,
        )
        return a, b, c

    a_loc, b_loc, c_loc = make_inputs(rank)
    assert not b_loc.is_contiguous()
    out_a, out_b, out_c = gm(a_loc, b_loc, c_loc)

    a0, b0, c0 = make_inputs(0)
    a1, b1, c1 = make_inputs(1)
    exp_a = tp.cat([a0, a1], dim=0)
    exp_b = tp.cat([b0, b1], dim=0)
    exp_c = tp.cat([c0, c1], dim=0)

    # Confirm bfloat16 round-trip would have corrupted exp_b (guarding test sensitivity).
    bf16_roundtrip_err = float(
        (exp_b - exp_b.to(tp.bfloat16).to(tp.float32)).abs().max().item()
    )

    with open(out_path, "w") as fp:
        json.dump(
            {
                "ag_before": ag_before,
                "ag_after": ag_after,
                "wait_before": wait_before,
                "wait_after": wait_after,
                "dtypes": [str(out_a.dtype), str(out_b.dtype), str(out_c.dtype)],
                "shapes": [list(out_a.shape), list(out_b.shape), list(out_c.shape)],
                "exact_a": bool(tp.equal(out_a, exp_a)),
                "exact_b": bool(tp.equal(out_b, exp_b)),
                "exact_c": bool(tp.equal(out_c, exp_c)),
                "bf16_roundtrip_err": bf16_roundtrip_err,
            },
            fp,
        )
finally:
    dist.destroy_process_group()
'''
    results = _run_workers(tmp_path, body, world_size=2)
    for res in results:
        assert res["ag_before"] == 3
        assert res["ag_after"] == 1
        assert res["wait_before"] == 3
        assert res["wait_after"] == 1
        assert res["dtypes"] == [
            "tensorplay.bfloat16",
            "tensorplay.float32",
            "tensorplay.float32",
        ]
        assert res["shapes"] == [[6], [10], [4, 3]]
        assert res["bf16_roundtrip_err"] > 1e-4
        assert res["exact_a"] is True
        assert res["exact_b"] is True
        assert res["exact_c"] is True


def test_reduce_partials_first_dim_kernel_validates_shape_and_reuses_triton_cache():
    """Verify output shape mismatch raises ValueError before launch and that
    shard_elems is not a Triton constexpr (reusing compiled kernel across sizes).
    """
    # CPU shape mismatch cases: larger output, smaller output, and same-numel different-shape
    for p_shape, o_shape in [
        ((4, 8), (16,)),
        ((4, 8), (4,)),
        ((4, 2, 4), (8,)),
    ]:
        with pytest.raises(ValueError, match="output shape .* must match"):
            _triton_kernels.reduce_partials_first_dim_kernel(
                tp.ones(p_shape), tp.empty(o_shape), 4
            )

    if not tp.cuda.is_available():
        return

    # CUDA shape mismatch must raise before kernel launch (prevents OOB read)
    for p_shape, o_shape in [
        ((4, 8), (64,)),
        ((4, 8), (4,)),
        ((4, 2, 4), (8,)),
    ]:
        with pytest.raises(ValueError, match="output shape .* must match"):
            _triton_kernels.reduce_partials_first_dim_kernel(
                tp.ones(p_shape, device="cuda"),
                tp.empty(o_shape, device="cuda"),
                4,
            )

    # shard_elems (arg index 2) must not be a tl.constexpr; distinct sizes reuse 1 kernel
    kernel = _triton_kernels._reduce_partials_first_dim_triton_kernel
    shard_elems_idx = kernel.arg_names.index("shard_elems")
    assert shard_elems_idx not in kernel.constexprs

    kernel.device_caches.clear()
    for n in (17, 131, 3073, 5009):
        p = tp.randn(4, n, dtype=tp.float16, device="cuda")
        o = tp.empty(n, dtype=tp.float16, device="cuda")
        _triton_kernels.reduce_partials_first_dim_kernel(p, o, 4, average=True)
        ref = (p.to(tp.float32).sum(dim=0) / 4).to(tp.float16)
        assert tp.allclose(o.cpu(), ref.cpu(), atol=1e-3, rtol=1e-3)

    compiled_count = sum(len(entry[0]) for entry in kernel.device_caches.values())
    assert compiled_count == 1

    # 0D scalar output (shard_elems == 1) works accurately under Triton specialization
    p0 = tp.randn(4, dtype=tp.float32, device="cuda")
    o0 = tp.empty((), dtype=tp.float32, device="cuda")
    _triton_kernels.reduce_partials_first_dim_kernel(p0, o0, 4, average=False)
    assert tp.allclose(o0.cpu(), p0.cpu().sum(), atol=1e-5, rtol=1e-5)


def test_symmetric_memory_reduce_scatter_offset_mismatched_out_dtype_and_device(
    tmp_path,
):
    """Verify reduce_scatter_offset uniform 1-to-1 fast path handles mismatched
    output dtype (and output device when CUDA is available) via staging + copy.
    """
    body = r'''
import json, sys
import tensorplay as tp
import tensorplay.distributed as dist
from tensorplay.distributed import _symmetric_memory as symm_mem

rank = int(sys.argv[1])
world_size = int(sys.argv[2])
store_path = sys.argv[3]
out_path = sys.argv[4]

store = dist.FileStore(store_path, world_size)
dist.init_process_group("gloo", store=store, rank=rank, world_size=world_size)
try:
    pg = dist.group.WORLD

    def forbidden_all_gather(*args, **kwargs):
        raise AssertionError("reduce_scatter_offset must not call dist.all_gather")

    orig_ag = symm_mem.dist.all_gather
    symm_mem.dist.all_gather = forbidden_all_gather
    try:
        base = tp.arange(16, dtype=tp.float32).reshape(4, 4)
        local_in = base * float(rank + 1)

        # Mismatched dtype: float32 input -> bfloat16 output (sum)
        out_bf16 = [tp.zeros((2, 4), dtype=tp.bfloat16)]
        symm_mem.reduce_scatter_offset(local_in, out_bf16, pg, dim=0, red_op="sum")
        exp_bf16 = (base * 3.0).chunk(2, dim=0)[rank].to(tp.bfloat16)
        diff_bf16 = float((out_bf16[0].float() - exp_bf16.float()).abs().max().item())

        # Mismatched dtype: float32 input -> float64 output (avg, dim=1)
        out_f64 = [tp.zeros((4, 2), dtype=tp.float64)]
        symm_mem.reduce_scatter_offset(
            local_in, out_f64, pg, dim=1, offsets=[2, 4], dst_ranks=[0, 1], red_op="avg"
        )
        exp_f64 = (base * 1.5).chunk(2, dim=1)[rank].to(tp.float64)
        diff_f64 = float((out_f64[0] - exp_f64).abs().max().item())

        # Mismatched device (when CUDA is available): CPU input -> CUDA output
        diff_cuda = 0.0
        cuda_out_dev = "skipped"
        if tp.cuda.is_available():
            out_cuda = [tp.zeros((2, 4), dtype=tp.float32, device="cuda")]
            symm_mem.reduce_scatter_offset(local_in, out_cuda, pg, dim=0, red_op="sum")
            exp_cpu = (base * 3.0).chunk(2, dim=0)[rank]
            diff_cuda = float((out_cuda[0].cpu() - exp_cpu).abs().max().item())
            cuda_out_dev = out_cuda[0].device.type
    finally:
        symm_mem.dist.all_gather = orig_ag

    with open(out_path, "w") as fp:
        json.dump(
            {
                "bf16_dtype": str(out_bf16[0].dtype),
                "f64_dtype": str(out_f64[0].dtype),
                "diff_bf16": diff_bf16,
                "diff_f64": diff_f64,
                "diff_cuda": diff_cuda,
                "cuda_out_dev": cuda_out_dev,
            },
            fp,
        )
finally:
    dist.destroy_process_group()
'''
    results = _run_workers(tmp_path, body, world_size=2)
    for res in results:
        assert res["bf16_dtype"] == "tensorplay.bfloat16"
        assert res["f64_dtype"] == "tensorplay.float64"
        assert res["diff_bf16"] == 0.0
        assert res["diff_f64"] == 0.0
        if tp.cuda.is_available():
            assert res["cuda_out_dev"] == "cuda"
            assert res["diff_cuda"] == 0.0
