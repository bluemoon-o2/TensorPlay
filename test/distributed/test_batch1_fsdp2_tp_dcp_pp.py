"""End-to-end tests for FSDP2+TP (2D), FSDP2+DCP sharded checkpointing, and
PP+FSDP2 / GPipe multi-microbatch gradient accumulation & reduce-scatter.
"""

from __future__ import annotations

import copy
import multiprocessing
import os
import socket
import tempfile

import pytest

import tensorplay as tp
from tensorplay import nn


def _free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind(("127.0.0.1", 0))
        return int(s.getsockname()[1])


def _run_mp(fn, world_size: int, *extra_args):
    port = _free_port()
    ctx = multiprocessing.get_context("spawn")
    errors = ctx.Queue()
    procs = [
        ctx.Process(target=_worker_entry, args=(fn, rank, world_size, port, errors, extra_args))
        for rank in range(world_size)
    ]
    for p in procs:
        p.start()
    for p in procs:
        p.join(timeout=60)
    err_list = []
    while not errors.empty():
        err_list.append(errors.get())
    for p in procs:
        if p.is_alive():
            p.kill()
            p.join()
    assert not err_list, f"worker errors: {err_list}"
    assert all(p.exitcode == 0 for p in procs), f"exitcodes={[p.exitcode for p in procs]}"


def _worker_entry(fn, rank: int, world_size: int, port: int, errors, extra_args):
    import traceback
    import tensorplay.distributed as dist

    os.environ["MASTER_ADDR"] = "127.0.0.1"
    os.environ["MASTER_PORT"] = str(port)
    try:
        dist.init_process_group("gloo", init_method="env://", rank=rank, world_size=world_size)
        try:
            fn(rank, world_size, *extra_args)
        finally:
            dist.destroy_process_group()
    except BaseException:
        errors.put((rank, traceback.format_exc()))
        raise


def _worker_fsdp2_dcp_sharded_and_full_state_dict(rank: int, world_size: int, ckpt_dir: str):
    from tensorplay.distributed.device_mesh import init_device_mesh
    from tensorplay.distributed.fsdp import fully_shard
    from tensorplay.distributed.tensor import DTensor
    from tensorplay.distributed import checkpoint as dcp
    from tensorplay.distributed.checkpoint.state_dict import (
        StateDictOptions,
        get_model_state_dict,
        set_model_state_dict,
    )

    tp.manual_seed(123)
    mesh = init_device_mesh("cpu", (world_size,))

    class TinyMLP(nn.Module):
        def __init__(self):
            super().__init__()
            self.fc1 = nn.Linear(8, 12)
            self.fc2 = nn.Linear(12, 6)

        def forward(self, x):
            return self.fc2(self.fc1(x).relu())

    ref_model = TinyMLP()
    ref_sd = {k: v.detach().clone() for k, v in ref_model.state_dict().items()}

    model = copy.deepcopy(ref_model)
    fully_shard(model, mesh=mesh)

    # 1. model.state_dict() must expose sharded DTensors with global shape
    sd = model.state_dict()
    assert isinstance(sd["fc1.weight"], DTensor), f"expected DTensor, got {type(sd['fc1.weight'])}"
    assert tuple(sd["fc1.weight"].shape) == (12, 8)
    assert tuple(sd["fc1.weight"].to_local().shape) == (6, 8)

    # 2. get_model_state_dict(..., full_state_dict=True) must gather full tensors via full_tensor()
    full_sd = get_model_state_dict(
        model, options=StateDictOptions(full_state_dict=True)
    )
    for k, ref_v in ref_sd.items():
        assert not isinstance(full_sd[k], DTensor), f"full_state_dict kept DTensor for {k}"
        assert tp.allclose(full_sd[k], ref_v, atol=1e-6, rtol=1e-6)

    # 3. DCP save & load roundtrip must preserve BOTH rank 0 and rank 1 shards!
    sharded_sd = get_model_state_dict(model)
    dcp.save({"model": sharded_sd}, checkpoint_id=ckpt_dir)

    tp.manual_seed(999 + rank)
    fresh = TinyMLP()
    fully_shard(fresh, mesh=mesh)
    fresh_sd = get_model_state_dict(fresh)
    dcp.load({"model": fresh_sd}, checkpoint_id=ckpt_dir)
    set_model_state_dict(fresh, fresh_sd)

    # Gather loaded model back to full tensors and verify EVERY row (both ranks!) matches ref_sd
    loaded_full = get_model_state_dict(
        fresh, options=StateDictOptions(full_state_dict=True)
    )
    for k, ref_v in ref_sd.items():
        assert tp.allclose(loaded_full[k], ref_v, atol=1e-6, rtol=1e-6), (
            f"rank {rank} DCP mismatch on {k}"
        )


def test_fsdp2_dcp_sharded_checkpoint_preserves_all_ranks_and_full_state_dict():
    with tempfile.TemporaryDirectory() as tmp:
        _run_mp(_worker_fsdp2_dcp_sharded_and_full_state_dict, 2, tmp)


def _worker_fsdp2_2d_tp_composability(rank: int, world_size: int):
    from tensorplay.distributed.device_mesh import init_device_mesh
    from tensorplay.distributed.fsdp import fully_shard
    from tensorplay.distributed.tensor import DTensor, Replicate, Shard, distribute_tensor

    tp.manual_seed(7)
    mesh_2d = init_device_mesh("cpu", (2, 2), mesh_dim_names=("dp", "tp"))
    dp_mesh = mesh_2d["dp"]
    tp_mesh = mesh_2d["tp"]

    class Block(nn.Module):
        def __init__(self):
            super().__init__()
            self.proj = nn.Linear(8, 8, bias=False)

        def forward(self, x):
            return self.proj(x)

    ref = Block()
    model = copy.deepcopy(ref)

    # Shard weight on TP mesh (Colwise: Shard(0)), then apply FSDP2 on DP mesh
    tp_weight = distribute_tensor(model.proj.weight, tp_mesh, [Shard(0)])
    model.proj._parameters["weight"] = tp_weight
    fully_shard(model, mesh=dp_mesh)

    # Verify unshard() restores DTensor wrapping on the TP mesh
    param_group = model._fsdp_state._all_param_groups()[0]
    param_group.unshard()
    param_group.wait_for_unshard()
    unsharded_w = model.proj._parameters["weight"]
    assert isinstance(unsharded_w, DTensor), (
        f"2D FSDP2+TP unshard dropped DTensor wrapper, got {type(unsharded_w)}"
    )
    assert tuple(unsharded_w.shape) == (8, 8)
    assert tuple(unsharded_w.to_local().shape) == (4, 8)
    param_group.reshard()

    # Run end-to-end forward + backward with DTensor input on TP mesh
    tp.manual_seed(100 + dp_mesh.get_local_rank())
    x_local = tp.randn(3, 8)
    x_dt = DTensor.from_local(x_local, tp_mesh, [Replicate()], run_check=False)
    y_dt = model(x_dt)
    assert isinstance(y_dt, DTensor)
    assert tuple(y_dt.shape) == (3, 8)
    y_full = y_dt.full_tensor()
    y_ref = ref(x_local)
    assert tp.allclose(y_full, y_ref, atol=1e-5, rtol=1e-5)

    y_full.pow(2).sum().backward()
    for p in model.parameters():
        assert p.grad is not None


def test_fsdp2_2d_tp_composability_preserves_dtensor_and_runs_fwd_bwd():
    _run_mp(_worker_fsdp2_2d_tp_composability, 4)


def _worker_pp_fsdp2_gpipe_accum_and_reduce_scatter(rank: int, world_size: int):
    import tensorplay.distributed as dist
    from tensorplay.distributed.device_mesh import init_device_mesh
    from tensorplay.distributed.fsdp import fully_shard
    from tensorplay.distributed.pipelining.stage import _PipelineStageBase

    tp.manual_seed(42)
    mesh = init_device_mesh("cpu", (world_size,))

    class StageMod(nn.Module):
        def __init__(self):
            super().__init__()
            self.fc1 = nn.Linear(8, 8)
            self.fc2 = nn.Linear(8, 4)

        def forward(self, x):
            return self.fc2(self.fc1(x).relu())

    ref = StageMod()
    model = copy.deepcopy(ref)
    fully_shard(model, mesh=mesh)

    # Create a 1-rank PP group orthogonal to the 2-rank DP mesh (in global order)
    pp_group = None
    for r in range(world_size):
        cand = dist.new_group([r])
        if r == rank:
            pp_group = cand
    stage = _PipelineStageBase(
        model, stage_index=0, num_stages=1, device=tp.device("cpu"), group=pp_group
    )

    # Generate 3 distinct microbatches per rank
    num_mb = 3
    mbs = []
    for mb in range(num_mb):
        tp.manual_seed(500 + rank * 10 + mb)
        mbs.append(tp.randn(2, 8, requires_grad=True))

    # Reference: average gradient across all 3 microbatches and all ranks
    for x in mbs:
        y = ref(x.detach())
        y.pow(2).sum().backward()
    for p in ref.parameters():
        dist.all_reduce(p.grad, op=dist.ReduceOp.SUM)
        p.grad.div_(world_size * num_mb)

    # GPipe-style execution: all 3 forwards, then 3 backwards with nosync, then perform_reduce_grad
    outs = [model(x) for x in mbs]
    for idx in range(num_mb):
        stage.backward_maybe_with_nosync(
            "full",
            {
                "stage_output": outs[idx].pow(2).sum(),
                "output_grads": None,
                "input_values": [mbs[idx]],
            },
            last_backward=(idx == num_mb - 1),
        )

    # Before perform_reduce_grad, sharded grads have not been reduced yet
    stage.perform_reduce_grad(float(num_mb))

    # Gather FSDP2 sharded gradients across ranks and verify exact match with reference
    from tensorplay.distributed.tensor import DTensor

    for (name, p_ref), (_, p_fsdp) in zip(ref.named_parameters(), model.named_parameters()):
        assert p_fsdp.grad is not None, f"rank {rank}: missing grad on {name} after perform_reduce_grad"
        if isinstance(p_fsdp.grad, DTensor):
            full_grad = p_fsdp.grad.full_tensor()
        else:
            parts = [tp.empty_like(p_fsdp.grad) for _ in range(world_size)]
            dist.all_gather(parts, p_fsdp.grad.contiguous())
            full_grad = tp.cat(parts, dim=0)
        assert tp.allclose(full_grad, p_ref.grad, atol=1e-5, rtol=1e-5), (
            f"rank {rank}: PP+FSDP2 grad mismatch on {name}, "
            f"max_diff={(full_grad - p_ref.grad).abs().max().item()}"
        )


def test_pp_fsdp2_gpipe_accumulates_all_microbatches_and_reduces_grads():
    _run_mp(_worker_pp_fsdp2_gpipe_accum_and_reduce_scatter, 2)
