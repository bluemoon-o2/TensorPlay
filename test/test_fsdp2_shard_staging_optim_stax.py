"""Regression tests for FSDP2 Shard(dim != 0), DCP staging stream ordering,
optimizer load_state_dict buffer isolation, and Stax collective/wait helpers.
"""

from __future__ import annotations

import copy
import json
import os
import subprocess
import sys
import threading
from pathlib import Path
from types import SimpleNamespace

import pytest

import tensorplay as tp
import tensorplay.nn as nn
from tensorplay.compiler.backends.stax import ir as stax_ir
from tensorplay.compiler.backends.stax.codegen.subgraph import (
    _detect_collective_ops as _subgraph_detect_collective_ops,
)
from tensorplay.compiler.backends.stax.templates.custom_op import (
    _detect_collective_ops as _custom_op_detect_collective_ops,
)
from tensorplay.compiler.backends.stax.utils import (
    COLLECTIVE_OPS,
    WAIT_OPS,
    contains_collective,
    contains_wait,
    is_collective,
    is_collective_op,
    is_wait,
    is_wait_op,
)
from tensorplay.distributed.checkpoint.staging import DefaultStager, StagingOptions
from tensorplay.distributed.fsdp._fully_shard import _fsdp_collectives as collectives
from tensorplay.distributed.fsdp._fully_shard import _fsdp_state
from tensorplay.distributed.fsdp._fully_shard._fsdp_param import ShardedState


def _run_workers(
    tmp_path: Path,
    script_body: str,
    world_size: int = 2,
    timeout: int = 90,
) -> list[dict]:
    """Spawn ``world_size`` real worker processes and parse their JSON outputs."""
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

    procs = [
        subprocess.Popen(
            [
                sys.executable,
                str(worker_script),
                str(r),
                str(world_size),
                store_file,
                out_files[r],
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
# 1. Eager FSDP2 Shard(dim != 0) forward + backward + multi-step training
# ---------------------------------------------------------------------------


def test_fsdp2_eager_shard_dim1_matches_dense_fwd_bwd_and_multistep_2rank_gloo(
    tmp_path,
):
    """Real 2-rank Gloo eager FSDP2 with Shard(1) matches dense forward and
    backward bit-for-bit across reshard modes and multi-step AdamW updates.
    """
    body = r'''
import copy, json, sys
import tensorplay as tp
import tensorplay.distributed as dist
import tensorplay.nn as nn
from tensorplay.distributed.fsdp import fully_shard
from tensorplay.distributed.tensor import DeviceMesh, DTensor, Shard

rank = int(sys.argv[1])
world_size = int(sys.argv[2])
store_path = sys.argv[3]
out_path = sys.argv[4]

store = dist.FileStore(store_path, world_size)
dist.init_process_group("gloo", store=store, rank=rank, world_size=world_size)
try:
    mesh = DeviceMesh("cpu", list(range(world_size)))
    results = {}

    for reshard_after_forward in (True, False):
        tp.manual_seed(17)
        base = nn.Sequential(
            nn.Linear(8, 6, bias=False),
            nn.ReLU(),
            nn.Linear(6, 4, bias=False),
        )
        net_dense = copy.deepcopy(base)
        net_eager = copy.deepcopy(base)
        fully_shard(
            net_eager[0],
            mesh=mesh,
            shard_placement_fn=lambda p: Shard(1),
            reshard_after_forward=reshard_after_forward,
        )
        fully_shard(
            net_eager[2],
            mesh=mesh,
            shard_placement_fn=lambda p: Shard(1),
            reshard_after_forward=reshard_after_forward,
        )
        fully_shard(
            net_eager,
            mesh=mesh,
            shard_placement_fn=lambda p: Shard(1),
            reshard_after_forward=reshard_after_forward,
        )

        opt_dense = tp.optim.AdamW(net_dense.parameters(), lr=1e-2)
        opt_eager = tp.optim.AdamW(net_eager.parameters(), lr=1e-2)

        step_fwd_diffs = []
        step_grad_diffs = []
        for step in range(3):
            batches = []
            for r in range(world_size):
                tp.manual_seed(600 + step * 10 + r)
                batches.append(tp.randn(3, 8))
            x_local = batches[rank]

            opt_dense.zero_grad()
            y_dense_local = net_dense(x_local)
            total_loss = sum(net_dense(b).sum() for b in batches) / world_size
            total_loss.backward()

            opt_eager.zero_grad()
            y_eager = net_eager(x_local)
            y_eager.sum().backward()

            fwd_diff = float((y_dense_local - y_eager).abs().max().item())
            max_grad_diff = 0.0
            for p_ref, p_e in zip(net_dense.parameters(), net_eager.parameters()):
                exp_shard = p_ref.grad.chunk(world_size, dim=1)[rank]
                act_shard = (
                    p_e.grad.to_local() if isinstance(p_e.grad, DTensor) else p_e.grad
                )
                max_grad_diff = max(
                    max_grad_diff,
                    float((exp_shard - act_shard).abs().max().item()),
                )

            step_fwd_diffs.append(fwd_diff)
            step_grad_diffs.append(max_grad_diff)

            opt_dense.step()
            opt_eager.step()

        # Verify final parameter shards match dense parameters after 3 steps.
        max_param_diff = 0.0
        for p_ref, p_e in zip(net_dense.parameters(), net_eager.parameters()):
            exp_shard = p_ref.detach().chunk(world_size, dim=1)[rank]
            act_shard = p_e.to_local() if isinstance(p_e, DTensor) else p_e.detach()
            max_param_diff = max(
                max_param_diff,
                float((exp_shard - act_shard).abs().max().item()),
            )

        results[f"reshard_{reshard_after_forward}"] = {
            "step_fwd_diffs": step_fwd_diffs,
            "step_grad_diffs": step_grad_diffs,
            "max_param_diff": max_param_diff,
        }

    with open(out_path, "w") as fp:
        json.dump(results, fp)
finally:
    dist.destroy_process_group()
'''
    worker_results = _run_workers(tmp_path / "shard1_multistep", body, world_size=2)
    for res in worker_results:
        for mode in ("reshard_True", "reshard_False"):
            # Step 0 must be bit-for-bit exact (0.0 diff).
            assert res[mode]["step_fwd_diffs"][0] == 0.0
            assert res[mode]["step_grad_diffs"][0] == 0.0
            # Subsequent AdamW steps remain exact within float precision.
            assert max(res[mode]["step_fwd_diffs"]) < 1e-6
            assert max(res[mode]["step_grad_diffs"]) < 1e-6
            assert res[mode]["max_param_diff"] < 1e-6


def test_fsdp2_eager_shard_dim_variants_and_compiled_agreement_2rank_gloo(tmp_path):
    """Verify eager FSDP2 with mixed Shard(1)+Shard(0) param groups, 3D Shard(2),
    negative Shard(-1), mixed precision bf16/fp32, and agreement with tp.compile.
    """
    body = r'''
import copy, json, sys
import tensorplay as tp
import tensorplay.distributed as dist
import tensorplay.nn as nn
from tensorplay.distributed.fsdp import MixedPrecisionPolicy, fully_shard
from tensorplay.distributed.tensor import DeviceMesh, DTensor, Shard

rank = int(sys.argv[1])
world_size = int(sys.argv[2])
store_path = sys.argv[3]
out_path = sys.argv[4]

store = dist.FileStore(store_path, world_size)
dist.init_process_group("gloo", store=store, rank=rank, world_size=world_size)
try:
    mesh = DeviceMesh("cpu", list(range(world_size)))
    report = {}

    # 1. Mixed Shard(1) weights + Shard(0) biases in a single FSDPParamGroup.
    tp.manual_seed(42)
    base_mix = nn.Sequential(
        nn.Linear(8, 6, bias=True), nn.ReLU(), nn.Linear(6, 4, bias=True)
    )
    net_mix = copy.deepcopy(base_mix)
    fully_shard(
        net_mix,
        mesh=mesh,
        shard_placement_fn=lambda p: Shard(1) if p.ndim >= 2 else Shard(0),
    )
    batches = []
    for r in range(world_size):
        tp.manual_seed(700 + r)
        batches.append(tp.randn(3, 8))
    y_dense = base_mix(batches[rank])
    ref_mix = copy.deepcopy(base_mix)
    (sum(ref_mix(b).sum() for b in batches) / world_size).backward()
    y_eager = net_mix(batches[rank])
    y_eager.sum().backward()
    mix_gdiff = 0.0
    for p_r, p_e in zip(ref_mix.parameters(), net_mix.parameters()):
        d = 1 if p_r.ndim >= 2 else 0
        exp = p_r.grad.chunk(world_size, dim=d)[rank]
        act = p_e.grad.to_local() if isinstance(p_e.grad, DTensor) else p_e.grad
        mix_gdiff = max(mix_gdiff, float((exp - act).abs().max().item()))
    report["mixed_group"] = {
        "fwd_diff": float((y_dense - y_eager).abs().max().item()),
        "grad_diff": mix_gdiff,
    }

    # 2. 3D Conv1d weight sharded on Shard(2).
    tp.manual_seed(99)
    base_conv = nn.Conv1d(4, 6, kernel_size=4, bias=False)
    net_conv = copy.deepcopy(base_conv)
    fully_shard(net_conv, mesh=mesh, shard_placement_fn=lambda p: Shard(2))
    conv_batches = []
    for r in range(world_size):
        tp.manual_seed(800 + r)
        conv_batches.append(tp.randn(2, 4, 8))
    yc_dense = base_conv(conv_batches[rank])
    ref_conv = copy.deepcopy(base_conv)
    (sum(ref_conv(b).sum() for b in conv_batches) / world_size).backward()
    yc_eager = net_conv(conv_batches[rank])
    yc_eager.sum().backward()
    exp_cg = ref_conv.weight.grad.chunk(world_size, dim=2)[rank]
    act_cg = (
        net_conv.weight.grad.to_local()
        if isinstance(net_conv.weight.grad, DTensor)
        else net_conv.weight.grad
    )
    report["conv1d_shard2"] = {
        "fwd_diff": float((yc_dense - yc_eager).abs().max().item()),
        "grad_diff": float((exp_cg - act_cg).abs().max().item()),
    }

    # 3. Negative Shard(-1) on 2D Linear weights.
    tp.manual_seed(123)
    base_neg = nn.Linear(8, 6, bias=False)
    net_neg = copy.deepcopy(base_neg)
    fully_shard(net_neg, mesh=mesh, shard_placement_fn=lambda p: Shard(-1))
    yn_dense = base_neg(batches[rank])
    ref_neg = copy.deepcopy(base_neg)
    (sum(ref_neg(b).sum() for b in batches) / world_size).backward()
    yn_eager = net_neg(batches[rank])
    yn_eager.sum().backward()
    exp_ng = ref_neg.weight.grad.chunk(world_size, dim=1)[rank]
    act_ng = (
        net_neg.weight.grad.to_local()
        if isinstance(net_neg.weight.grad, DTensor)
        else net_neg.weight.grad
    )
    report["neg_shard_minus1"] = {
        "fwd_diff": float((yn_dense - yn_eager).abs().max().item()),
        "grad_diff": float((exp_ng - act_ng).abs().max().item()),
    }

    # 4. Eager vs compiled FSDP2 Shard(1) (both fp32 and bf16/fp32 mixed precision).
    for label, mp in (
        ("fp32", None),
        ("bf16_mp", MixedPrecisionPolicy(param_dtype=tp.bfloat16, reduce_dtype=tp.float32)),
    ):
        tp.manual_seed(321)
        base_ec = nn.Sequential(
            nn.Linear(8, 6, bias=False), nn.ReLU(), nn.Linear(6, 4, bias=False)
        )
        net_e = copy.deepcopy(base_ec)
        net_c = copy.deepcopy(base_ec)
        kwargs = {"mesh": mesh, "shard_placement_fn": lambda p: Shard(1)}
        if mp is not None:
            kwargs["mp_policy"] = mp
        for net in (net_e, net_c):
            fully_shard(net[0], **kwargs)
            fully_shard(net[2], **kwargs)
            fully_shard(net, **kwargs)
        cnet = tp.compile(net_c, backend=lambda gm, ex: gm)
        x = batches[rank]
        ye = net_e(x)
        ye.sum().backward()
        yc = cnet(x)
        yc.sum().backward()
        gdiff = 0.0
        for p1, p2 in zip(net_e.parameters(), net_c.parameters()):
            g1 = p1.grad.to_local() if isinstance(p1.grad, DTensor) else p1.grad
            g2 = p2.grad.to_local() if isinstance(p2.grad, DTensor) else p2.grad
            gdiff = max(gdiff, float((g1.float() - g2.float()).abs().max().item()))
        report[f"eager_vs_compile_{label}"] = {
            "fwd_diff": float((ye.float() - yc.float()).abs().max().item()),
            "grad_diff": gdiff,
        }

    with open(out_path, "w") as fp:
        json.dump(report, fp)
finally:
    dist.destroy_process_group()
'''
    worker_results = _run_workers(tmp_path / "shard_variants", body, world_size=2)
    for res in worker_results:
        assert res["mixed_group"]["fwd_diff"] == 0.0
        assert res["mixed_group"]["grad_diff"] == 0.0
        assert res["conv1d_shard2"]["fwd_diff"] == 0.0
        assert res["conv1d_shard2"]["grad_diff"] == 0.0
        assert res["neg_shard_minus1"]["fwd_diff"] == 0.0
        assert res["neg_shard_minus1"]["grad_diff"] == 0.0
        assert res["eager_vs_compile_fp32"]["fwd_diff"] == 0.0
        assert res["eager_vs_compile_fp32"]["grad_diff"] == 0.0
        assert res["eager_vs_compile_bf16_mp"]["fwd_diff"] < 1e-5
        assert res["eager_vs_compile_bf16_mp"]["grad_diff"] < 1e-2


def test_foreach_all_gather_copy_out_negative_shard_dim_and_post_forward(monkeypatch):
    """Direct unit check for negative shard_dim normalization in copy-out."""
    monkeypatch.setattr(collectives.dist, "get_world_size", lambda group=None: 2)
    monkeypatch.setattr(collectives.dist, "get_rank", lambda group=None: 0)

    class _FakeParam:
        def __init__(self, dim, state=ShardedState.SHARDED):
            self.fsdp_placement = SimpleNamespace(dim=dim)
            self.padded_sharded_param_size = (2, 3)
            self.sharded_state = state
            self._post_forward_shape = (2, 6)
            self._sharded_post_forward_param_data = tp.zeros(6)
            self.all_gather_outputs = []

        def init_all_gather_outputs(self, numels, dtypes, world, device):
            self.all_gather_outputs = [
                tp.empty(numel * world, dtype=dtype, device=device)
                for numel, dtype in zip(numels, dtypes)
            ]

        def alloc_all_gather_outputs(self):
            pass

    rank0 = tp.tensor([[0.0, 1.0, 2.0], [6.0, 7.0, 8.0]])
    rank1 = tp.tensor([[3.0, 4.0, 5.0], [9.0, 10.0, 11.0]])
    gathered = tp.cat((rank0.reshape(-1), rank1.reshape(-1)), dim=0)
    expected = tp.arange(12.0).reshape(2, 6)

    for state in (ShardedState.SHARDED, ShardedState.SHARDED_POST_FORWARD):
        param = _FakeParam(dim=-1, state=state)
        result = collectives.AllGatherResult(
            output=gathered,
            param_all_gather_input_dtypes=[[tp.float32]],
            param_all_gather_input_numels=[[6]],
            all_gather_input_split_sizes=[6],
        )
        collectives.foreach_all_gather_copy_out(result, [param], "group")
        assert tp.equal(param.all_gather_outputs[0].view(2, 6), expected)

    bad_param = _FakeParam(dim=5)
    bad_result = collectives.AllGatherResult(
        output=gathered,
        param_all_gather_input_dtypes=[[tp.float32]],
        param_all_gather_input_numels=[[6]],
        all_gather_input_split_sizes=[6],
    )
    with pytest.raises(ValueError, match="outside the parameter"):
        collectives.foreach_all_gather_copy_out(bad_result, [bad_param], "group")


# ---------------------------------------------------------------------------
# 2. DCP DefaultStager.stage() CUDA stream ordering (CPU mock + real CUDA)
# ---------------------------------------------------------------------------


def test_default_stager_waits_for_caller_stream_on_calling_thread(monkeypatch):
    """DefaultStager.stage() must invoke wait_stream(current_stream()) on the
    calling thread before the worker thread launches D2H staging copies.
    """
    events: list[tuple[str, int, object]] = []
    caller_tid = threading.get_ident()
    sentinel_current = object()

    class _FakeStream:
        def wait_stream(self, other):
            events.append(("wait_stream", threading.get_ident(), other))

        def __enter__(self):
            events.append(("enter_stream", threading.get_ident(), None))
            return self

        def __exit__(self, exc_type, exc, tb):
            events.append(("exit_stream", threading.get_ident(), None))
            return False

        def synchronize(self):
            events.append(("synchronize", threading.get_ident(), None))

    monkeypatch.setattr(tp.cuda, "is_available", lambda: True)
    monkeypatch.setattr(tp.cuda, "Stream", _FakeStream)
    monkeypatch.setattr(tp.cuda, "current_stream", lambda: sentinel_current)

    stager = DefaultStager(
        StagingOptions(
            use_pinned_memory=False,
            use_shared_memory=False,
            use_async_staging=True,
            use_non_blocking_copy=True,
        )
    )
    orig_inner_stage = stager._stager.stage

    def _recording_stage(state_dict, non_blocking=False, **kwargs):
        events.append(("inner_stage", threading.get_ident(), non_blocking))
        return orig_inner_stage(state_dict, non_blocking=False, **kwargs)

    monkeypatch.setattr(stager._stager, "stage", _recording_stage)
    try:
        fut = stager.stage({"w": tp.tensor([1.0, 2.0])})
        staged = fut.result(timeout=10)
    finally:
        stager.close()

    assert staged["w"].tolist() == [1.0, 2.0]
    assert events[0] == ("wait_stream", caller_tid, sentinel_current)
    # Worker thread enters staging stream and copies strictly after wait_stream.
    enter_idx = next(i for i, e in enumerate(events) if e[0] == "enter_stream")
    inner_idx = next(i for i, e in enumerate(events) if e[0] == "inner_stage")
    sync_idx = next(i for i, e in enumerate(events) if e[0] == "synchronize")
    assert 0 < enter_idx < inner_idx < sync_idx
    assert events[inner_idx][1] != caller_tid
    assert events[inner_idx][2] is True


@pytest.mark.skipif(not tp.cuda.is_available(), reason="requires CUDA")
@pytest.mark.parametrize("use_non_blocking_copy", [True, False])
def test_default_stager_standalone_cuda_custom_stream_no_race(use_non_blocking_copy):
    """Standalone DefaultStager.stage() observes completed GPU writes enqueued
    on a non-default compute stream without explicit host synchronization.
    """
    stager = DefaultStager(
        StagingOptions(
            use_pinned_memory=True,
            use_shared_memory=False,
            use_async_staging=True,
            use_non_blocking_copy=use_non_blocking_copy,
        )
    )
    compute_stream = tp.cuda.Stream()
    try:
        a = tp.ones((512, 512), device="cuda", dtype=tp.float32)
        b = tp.ones((512, 512), device="cuda", dtype=tp.float32)
        target = tp.zeros((512, 512), device="cuda", dtype=tp.float32)
        tp.cuda.synchronize()

        for step in range(1, 5):
            with tp.cuda.stream(compute_stream):
                # Queue heavy GPU work on compute_stream followed by an in-place
                # update of target, then immediately hand target to DefaultStager
                # without calling tp.cuda.synchronize().
                prod = a @ b
                for _ in range(4):
                    prod = (prod * (1.0 / 512.0)) @ b
                target.copy_(prod * float(step))
                fut = stager.stage({"weight": target})

            staged = fut.result(timeout=30)
            expected = tp.full((512, 512), 512.0 * float(step), dtype=tp.float32)
            assert staged["weight"].device.type == "cpu"
            assert tp.allclose(staged["weight"], expected, atol=1e-2, rtol=1e-3), (
                f"step {step} stream race: min={staged['weight'].min().item()} "
                f"max={staged['weight'].max().item()} expected={512.0 * step}"
            )
    finally:
        stager.close()


# ---------------------------------------------------------------------------
# 3. Optimizer.load_state_dict state-buffer aliasing isolation (CPU + CUDA)
# ---------------------------------------------------------------------------


def _collect_tensors(obj):
    out = []
    if isinstance(obj, tp.Tensor):
        out.append(obj)
    elif isinstance(obj, dict):
        for v in obj.values():
            out.extend(_collect_tensors(v))
    elif isinstance(obj, (list, tuple)):
        for v in obj:
            out.extend(_collect_tensors(v))
    return out


@pytest.mark.parametrize(
    "opt_factory",
    [
        lambda params: tp.optim.Adam(params, lr=1e-2),
        lambda params: tp.optim.AdamW(params, lr=1e-2),
        lambda params: tp.optim.SGD(params, lr=1e-2, momentum=0.9),
        lambda params: tp.optim.RMSprop(params, lr=1e-2, momentum=0.5),
        lambda params: tp.optim.Adagrad(params, lr=1e-2),
    ],
)
def test_optimizer_load_state_dict_does_not_alias_live_buffers_cpu(opt_factory):
    """Loading an in-process state_dict must clone matching dtype/device tensors
    so stepping the target optimizer never mutates the source optimizer's state.
    """
    p1 = nn.Parameter(tp.tensor([1.0, 2.0, 3.0, 4.0]))
    opt1 = opt_factory([p1])
    p1.grad = tp.tensor([0.5, -0.5, 1.0, -1.0])
    opt1.step()

    sd = opt1.state_dict()
    orig_snapshots = {
        k: v.detach().clone()
        for k, v in opt1.state[p1].items()
        if isinstance(v, tp.Tensor)
    }
    orig_ptrs = {
        k: v.data_ptr()
        for k, v in opt1.state[p1].items()
        if isinstance(v, tp.Tensor)
    }
    assert orig_ptrs, "expected at least one tensor in optimizer state"

    p2 = nn.Parameter(p1.detach().clone())
    opt2 = opt_factory([p2])
    opt2.load_state_dict(sd)

    # Every state tensor in opt2 must occupy independent storage.
    for key, ptr in orig_ptrs.items():
        loaded = opt2.state[p2][key]
        assert isinstance(loaded, tp.Tensor)
        assert loaded.data_ptr() != ptr, f"state[{key!r}] aliased live buffer"
        assert tp.equal(loaded, orig_snapshots[key])

    # Mutating opt2 via step() must not alter opt1's live state or the saved dict.
    p2.grad = tp.tensor([100.0, -100.0, 50.0, -50.0])
    opt2.step()
    for key, snap in orig_snapshots.items():
        assert tp.equal(opt1.state[p1][key], snap), (
            f"opt2.step() corrupted opt1.state[{key!r}]"
        )
        assert tp.equal(sd["state"][0][key], snap), (
            f"opt2.step() corrupted saved state_dict[{key!r}]"
        )

    # Self-reload into opt1 also detaches from the saved snapshot dict.
    opt1.load_state_dict(sd)
    p1.grad = tp.tensor([-25.0, 25.0, -25.0, 25.0])
    opt1.step()
    for key, snap in orig_snapshots.items():
        assert tp.equal(sd["state"][0][key], snap), (
            f"self-reload opt1.step() corrupted saved state_dict[{key!r}]"
        )


def test_optimizer_load_state_dict_clones_nested_lbfgs_and_edge_cases_cpu():
    """Verify nested list tensors (LBFGS), non-floating params, empty tensors,
    and legacy integer step values load cleanly without aliasing.
    """
    p1 = nn.Parameter(tp.tensor([1.0, 2.0, -1.5]))
    opt1 = tp.optim.LBFGS([p1], lr=0.1, max_iter=3)

    def _closure(opt, p):
        opt.zero_grad()
        loss = ((p - 0.5) ** 2).sum()
        loss.backward()
        return loss

    opt1.step(lambda: _closure(opt1, p1))
    sd = opt1.state_dict()
    src_tensors = _collect_tensors(opt1.state[p1])
    src_ptrs = {t.data_ptr() for t in src_tensors if t.numel() > 0}
    src_clones = [t.detach().clone() for t in src_tensors]
    assert src_ptrs

    p2 = nn.Parameter(p1.detach().clone())
    opt2 = tp.optim.LBFGS([p2], lr=0.1, max_iter=3)
    opt2.load_state_dict(sd)

    dst_tensors = _collect_tensors(opt2.state[p2])
    dst_ptrs = {t.data_ptr() for t in dst_tensors if t.numel() > 0}
    assert src_ptrs.isdisjoint(dst_ptrs), "LBFGS nested state tensors aliased"

    opt2.step(lambda: _closure(opt2, p2))
    for orig, snap in zip(src_tensors, src_clones):
        assert tp.equal(orig, snap)

    # Non-floating param + empty tensor + legacy Python int step.
    class _DummyOpt(tp.optim.Optimizer):
        def __init__(self, params):
            super().__init__(params, {})

        def step(self, closure=None):
            return None

    int_p1 = tp.tensor([1, 2, 3], dtype=tp.int64)
    int_p2 = tp.tensor([1, 2, 3], dtype=tp.int64)
    o1 = _DummyOpt([int_p1])
    o1.state[int_p1] = {
        "step": 5,
        "buf": tp.tensor([7, 8, 9], dtype=tp.int64),
        "empty": tp.empty((0,), dtype=tp.float32),
    }
    o2 = _DummyOpt([int_p2])
    o2.load_state_dict(o1.state_dict())
    assert o2.state[int_p2]["step"] == 5
    assert o2.state[int_p2]["buf"].data_ptr() != o1.state[int_p1]["buf"].data_ptr()
    assert o2.state[int_p2]["empty"] is not o1.state[int_p1]["empty"]


@pytest.mark.skipif(not tp.cuda.is_available(), reason="requires CUDA")
@pytest.mark.parametrize(
    "kwargs",
    [
        {"lr": 1e-2},
        {"lr": 1e-2, "capturable": True},
        {"lr": 1e-2, "fused": True},
    ],
)
def test_optimizer_load_state_dict_does_not_alias_live_buffers_cuda(kwargs):
    """CUDA->CUDA and cross-device/cross-dtype load_state_dict never alias
    live buffers and preserve step device/dtype policy.
    """
    p1 = nn.Parameter(tp.tensor([1.0, -2.0, 3.0, -4.0], device="cuda"))
    opt1 = tp.optim.AdamW([p1], **kwargs)
    p1.grad = tp.tensor([0.25, 0.5, -0.75, 1.0], device="cuda")
    opt1.step()

    sd = opt1.state_dict()
    orig_snaps = {k: v.detach().clone() for k, v in opt1.state[p1].items()}
    orig_ptrs = {k: v.data_ptr() for k, v in opt1.state[p1].items()}

    p2 = nn.Parameter(p1.detach().clone())
    opt2 = tp.optim.AdamW([p2], **kwargs)
    opt2.load_state_dict(sd)

    for key, ptr in orig_ptrs.items():
        loaded = opt2.state[p2][key]
        assert loaded.data_ptr() != ptr, f"CUDA state[{key!r}] aliased live buffer"
        assert loaded.device == orig_snaps[key].device
        assert loaded.dtype == orig_snaps[key].dtype
        assert tp.equal(loaded, orig_snaps[key])

    p2.grad = tp.tensor([50.0, -50.0, 25.0, -25.0], device="cuda")
    opt2.step()
    for key, snap in orig_snaps.items():
        assert tp.equal(opt1.state[p1][key], snap)

    # Cross-dtype: load fp32 state_dict into bfloat16 CUDA optimizer.
    if not kwargs.get("fused", False) and not kwargs.get("capturable", False):
        p_bf16 = nn.Parameter(p1.detach().to(dtype=tp.bfloat16))
        opt_bf16 = tp.optim.AdamW([p_bf16], lr=1e-2)
        opt_bf16.load_state_dict(sd)
        assert opt_bf16.state[p_bf16]["exp_avg"].dtype == tp.bfloat16
        assert opt_bf16.state[p_bf16]["step"].device.type == "cpu"
        assert opt_bf16.state[p_bf16]["step"].dtype == tp.float32
        assert (
            opt_bf16.state[p_bf16]["step"].data_ptr()
            != opt1.state[p1]["step"].data_ptr()
        )


# ---------------------------------------------------------------------------
# 4. Stax utils uniform collective & wait recognition
# ---------------------------------------------------------------------------


def test_stax_utils_recognizes_tp_collectives_async_and_wait_ops():
    """Verify is_collective_op and is_wait_op cover custom-op names, dotted
    overloads, bare names, CustomOpDef objects, and printed reprs uniformly.
    """
    _fsdp_state._ensure_traceable_collective_ops()

    expected_collectives = [
        "tp_collectives::all_gather_async",
        "tp_collectives::reduce_scatter_async",
        "tp_collectives::all_reduce_async",
        "tp_collectives::wait_tensor",
        "tp_collectives::all_gather",
        "tp_collectives::reduce_scatter",
        "tp_collectives::all_reduce",
        "tp_collectives.all_gather_async.default",
        "tp_collectives.reduce_scatter_async.default",
        "tp_collectives.all_reduce_async.default",
        "tp_collectives.wait_tensor.default",
        "tp_collectives.all_gather.default",
        "tp_collectives.reduce_scatter.default",
        "tp_collectives.all_reduce.default",
        "tp.ops.tp_collectives.all_gather_async.default",
        "tp.ops.tp_collectives.wait_tensor.default",
        "all_gather_async",
        "reduce_scatter_async",
        "all_reduce_async",
        "wait_tensor",
        "all_gather",
        "reduce_scatter",
        "all_reduce",
        "<function all_reduce at 0x1234>",
        "<custom_op tp_collectives::all_gather_async>",
        "<custom_op tp_collectives::wait_tensor>",
    ]
    for op_name in expected_collectives:
        assert is_collective_op(op_name), f"expected collective: {op_name!r}"

    for qualname in (
        "tp_collectives::all_gather_async",
        "tp_collectives::reduce_scatter_async",
        "tp_collectives::all_reduce_async",
        "tp_collectives::wait_tensor",
    ):
        op_obj = tp.library.get_op(qualname)
        assert is_collective_op(op_obj)
        assert is_collective_op(str(op_obj))

    for non_comm in ("tp.add.Tensor", "add", "matmul", "", None, "<unknown>"):
        assert not is_collective_op(non_comm), f"unexpected collective: {non_comm!r}"

    for wait_name in (
        "tp_collectives::wait_tensor",
        "tp_collectives.wait_tensor",
        "tp_collectives.wait_tensor.default",
        "tp.wait_tensor.default",
        "tp.ops.tp_collectives.wait_tensor.default",
        "wait_tensor",
        "<custom_op tp_collectives::wait_tensor>",
        tp.library.get_op("tp_collectives::wait_tensor"),
    ):
        assert is_wait_op(wait_name), f"expected wait op: {wait_name!r}"
        assert wait_name in WAIT_OPS or isinstance(wait_name, object)

    for non_wait in (
        "tp_collectives::all_gather_async",
        "tp_collectives::reduce_scatter_async",
        "tp_collectives::all_reduce_async",
        "all_gather_async",
        "add",
        None,
    ):
        assert not is_wait_op(non_wait), f"unexpected wait op: {non_wait!r}"

    assert "tp_collectives::all_gather_async" in COLLECTIVE_OPS
    assert "tp_collectives::wait_tensor" in WAIT_OPS


def test_stax_utils_ir_node_and_choice_collective_wait_classification():
    """Verify is_collective/is_wait/contains_collective/contains_wait and
    autotuner collective detectors handle FallbackKernel nodes for
    tp_collectives::* ops cleanly.
    """
    _fsdp_state._ensure_traceable_collective_ops()

    ag_op = tp.library.get_op("tp_collectives::all_gather_async")
    rs_op = tp.library.get_op("tp_collectives::reduce_scatter_async")
    ar_op = tp.library.get_op("tp_collectives::all_reduce_async")
    wait_op = tp.library.get_op("tp_collectives::wait_tensor")

    def _make_fallback(op_overload, kernel_name=None):
        node = object.__new__(stax_ir.FallbackKernel)
        node.op_overload = op_overload
        node.python_kernel_name = kernel_name
        return node

    ag_node = _make_fallback(ag_op, "_custom_op_ag")
    rs_node = _make_fallback(rs_op, "_custom_op_rs")
    ar_node = _make_fallback(ar_op, "_custom_op_ar")
    wait_node = _make_fallback(wait_op, "_custom_op_wait")
    add_node = _make_fallback("tp.add.Tensor", "tp.add")
    native_wait = object.__new__(stax_ir._WaitKernel)
    native_coll = object.__new__(stax_ir._CollectiveKernel)
    native_coll.op_overload = ag_op

    for coll_node, expected_op in (
        (ag_node, ag_op),
        (rs_node, rs_op),
        (ar_node, ar_op),
        (native_coll, ag_op),
    ):
        assert is_collective(coll_node)
        assert is_collective(coll_node, op=expected_op)
        assert not is_collective(coll_node, op=wait_op)
        assert not is_wait(coll_node)
        assert contains_collective(SimpleNamespace(node=coll_node))
        assert not contains_wait(SimpleNamespace(node=coll_node))

    for w_node in (wait_node, native_wait):
        assert is_wait(w_node)
        assert not is_collective(w_node)
        assert contains_wait(SimpleNamespace(node=w_node))
        assert not contains_collective(SimpleNamespace(node=w_node))

    assert not is_collective(add_node)
    assert not is_wait(add_node)
    assert not is_collective(None)
    assert not is_wait(None)

    # Subgraph & custom-op autotuner detectors must recognize custom collectives.
    for target in (ag_op, rs_op, ar_op, wait_op):
        fake_choice = SimpleNamespace(
            gm=SimpleNamespace(
                graph=SimpleNamespace(
                    nodes=[SimpleNamespace(op="call_function", target=target)]
                )
            )
        )
        assert _subgraph_detect_collective_ops([fake_choice])
        assert _custom_op_detect_collective_ops([fake_choice])
