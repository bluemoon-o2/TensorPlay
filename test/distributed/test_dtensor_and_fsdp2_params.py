"""Tests for DTensor properties (.T, .mT, .real, .imag, .grad) and FSDP2 DTensor parameters with AdamW."""

from __future__ import annotations

import multiprocessing as mp
import os
import socket
import traceback

import tensorplay as tp
import tensorplay.nn as nn
import tensorplay.nn.functional as F


def _free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind(("127.0.0.1", 0))
        return int(s.getsockname()[1])


def _worker_dtensor_props_and_grad(rank: int, world_size: int, port: int, q) -> None:
    import tensorplay.distributed as dist
    from tensorplay.distributed.device_mesh import init_device_mesh
    from tensorplay.distributed.tensor import DTensor, Replicate, Shard, distribute_tensor

    os.environ["MASTER_ADDR"] = "127.0.0.1"
    os.environ["MASTER_PORT"] = str(port)
    try:
        dist.init_process_group(
            backend="gloo", init_method="env://", rank=rank, world_size=world_size
        )
        mesh = init_device_mesh("cpu", (world_size,))
        tp.manual_seed(123)

        x_raw = tp.randn(4, 8)
        w1_raw = tp.randn(12, 8)
        w2_raw = tp.randn(6, 12)

        x_ref = x_raw.clone().requires_grad_(True)
        w1_ref = w1_raw.clone().requires_grad_(True)
        w2_ref = w2_raw.clone().requires_grad_(True)
        y_ref = F.relu(x_ref @ w1_ref.T) @ w2_ref.T
        y_ref.pow(2).mean().backward()

        x_dt = distribute_tensor(x_raw.clone(), mesh, [Replicate()])
        w1_dt = distribute_tensor(w1_raw.clone(), mesh, [Shard(0)])
        w2_dt = distribute_tensor(w2_raw.clone(), mesh, [Shard(1)])
        x_dt.requires_grad = True
        w1_dt.requires_grad = True
        w2_dt.requires_grad = True

        # .T returns sharded DTensor and composes with @
        w1_T = w1_dt.T
        assert isinstance(w1_T, DTensor)
        assert w1_T.shape == (8, 12)
        assert w1_T.placements == (Shard(1),)

        h_dt = F.relu(x_dt @ w1_T)
        y_dt = h_dt @ w2_dt.T
        y_full = y_dt.full_tensor()
        assert tp.allclose(y_full, y_ref, atol=1e-5, rtol=1e-5)

        # .grad returns DTensor with matching mesh/placements + .full_tensor()
        y_full.pow(2).mean().backward()
        assert isinstance(w1_dt.grad, DTensor)
        assert isinstance(w2_dt.grad, DTensor)
        assert w1_dt.grad.shape == (12, 8)
        assert w1_dt.grad.placements == (Shard(0),)
        assert w2_dt.grad.shape == (6, 12)
        assert w2_dt.grad.placements == (Shard(1),)
        assert tp.allclose(w1_dt.grad.full_tensor(), w1_ref.grad, atol=1e-5, rtol=1e-5)
        assert tp.allclose(w2_dt.grad.full_tensor(), w2_ref.grad, atol=1e-5, rtol=1e-5)

        # .grad setter clears underlying local grad
        w1_dt.grad = None
        assert w1_dt.grad is None
        assert w1_dt.to_local().grad is None

        # 3D .T, .mT, .real, .imag
        a3 = tp.randn(2, 4, 6)
        a3_dt = distribute_tensor(a3, mesh, [Shard(1)])
        assert isinstance(a3_dt.T, DTensor)
        assert a3_dt.T.shape == (6, 4, 2)
        assert a3_dt.T.placements == (Shard(1),)
        assert tp.allclose(a3_dt.T.full_tensor(), a3.T, atol=1e-6, rtol=1e-6)

        assert isinstance(a3_dt.mT, DTensor)
        assert a3_dt.mT.shape == (2, 6, 4)
        assert a3_dt.mT.placements == (Shard(2),)
        assert tp.allclose(a3_dt.mT.full_tensor(), a3.mT, atol=1e-6, rtol=1e-6)

        c_raw = tp.complex(tp.randn(4, 6), tp.randn(4, 6))
        c_dt = distribute_tensor(c_raw, mesh, [Shard(0)])
        assert isinstance(c_dt.real, DTensor)
        assert isinstance(c_dt.imag, DTensor)
        assert c_dt.real.placements == (Shard(0),)
        assert c_dt.imag.placements == (Shard(0),)
        assert tp.allclose(c_dt.real.full_tensor(), c_raw.real, atol=1e-6, rtol=1e-6)
        assert tp.allclose(c_dt.imag.full_tensor(), c_raw.imag, atol=1e-6, rtol=1e-6)

        q.put((rank, None))
    except BaseException:
        q.put((rank, traceback.format_exc()))
    finally:
        if dist.is_initialized():
            dist.destroy_process_group()


def test_dtensor_T_mT_real_imag_and_grad():
    port = _free_port()
    ctx = mp.get_context("spawn")
    q = ctx.Queue()
    procs = [
        ctx.Process(target=_worker_dtensor_props_and_grad, args=(r, 2, port, q))
        for r in range(2)
    ]
    for p in procs:
        p.start()
    errors = []
    for _ in range(2):
        r, err = q.get(timeout=60)
        if err is not None:
            errors.append(f"rank {r}:\n{err}")
    for p in procs:
        p.join(timeout=15)
    assert not errors, "\n".join(errors)


def _worker_fsdp2_named_params_dtensor(rank: int, world_size: int, port: int, q) -> None:
    import copy
    import tensorplay.distributed as dist
    from tensorplay.distributed.checkpoint.state_dict import (
        StateDictOptions,
        get_model_state_dict,
    )
    from tensorplay.distributed.device_mesh import init_device_mesh
    from tensorplay.distributed.fsdp import fully_shard
    from tensorplay.distributed.tensor import DTensor

    os.environ["MASTER_ADDR"] = "127.0.0.1"
    os.environ["MASTER_PORT"] = str(port)
    try:
        dist.init_process_group(
            backend="gloo", init_method="env://", rank=rank, world_size=world_size
        )
        mesh = init_device_mesh("cpu", (world_size,))
        tp.manual_seed(321)

        class TinyNet(nn.Module):
            def __init__(self):
                super().__init__()
                self.fc1 = nn.Linear(8, 12)
                self.fc2 = nn.Linear(12, 4)

            def forward(self, x):
                return self.fc2(self.fc1(x).relu())

        ref = TinyNet()
        model = copy.deepcopy(ref)
        fully_shard(model, mesh=mesh)

        # 1. named_parameters() exposes DTensor-backed Parameters with global shape
        named = dict(model.named_parameters())
        assert len(named) == 4
        for name, p in named.items():
            assert isinstance(p, DTensor), f"{name}: expected DTensor, got {type(p)}"
            assert isinstance(p, nn.Parameter), f"{name}: expected Parameter"
            ref_p = dict(ref.named_parameters())[name]
            assert tuple(p.shape) == tuple(ref_p.shape)
            assert tuple(p.to_local().shape) == (
                ref_p.shape[0] // world_size,
                *ref_p.shape[1:],
            )

        # 2. Training with AdamW & compiled step + DTensor grads and sharded optim state
        opt_ref = tp.optim.AdamW(ref.parameters(), lr=1e-2, weight_decay=1e-2)
        opt = tp.optim.AdamW(model.parameters(), lr=1e-2, weight_decay=1e-2)
        compiled_step = tp.compile(opt.step)

        for step in range(2):
            tp.manual_seed(900 + step * 10 + rank)
            x_local = tp.randn(3, 8)
            x_all = [tp.empty_like(x_local) for _ in range(world_size)]
            dist.all_gather(x_all, x_local)

            opt_ref.zero_grad()
            sum(ref(xb).pow(2).sum() for xb in x_all).div(world_size).backward()
            opt_ref.step()

            opt.zero_grad()
            model(x_local).pow(2).sum().backward()
            for name, p in model.named_parameters():
                assert isinstance(p.grad, DTensor), f"{name}: grad is not DTensor"
                g_full = p.grad.full_tensor()
                ref_g = dict(ref.named_parameters())[name].grad
                assert tp.allclose(g_full, ref_g, atol=1e-5, rtol=1e-5)
            compiled_step()

        # Verify AdamW state holds sharded DTensor moments
        for p in model.parameters():
            st = opt.state[p]
            assert isinstance(st["exp_avg"], DTensor)
            assert isinstance(st["exp_avg_sq"], DTensor)
            assert tuple(st["exp_avg"].to_local().shape) == tuple(p.to_local().shape)

        # 3. Full state dict matches reference weights exactly
        full_sd = get_model_state_dict(
            model, options=StateDictOptions(full_state_dict=True)
        )
        ref_sd = ref.state_dict()
        for k, rv in ref_sd.items():
            assert tp.allclose(full_sd[k], rv, atol=1e-5, rtol=1e-5), f"mismatch on {k}"

        q.put((rank, None))
    except BaseException:
        q.put((rank, traceback.format_exc()))
    finally:
        if dist.is_initialized():
            dist.destroy_process_group()


def test_fsdp2_named_parameters_dtensor_and_compiled_adamw():
    port = _free_port()
    ctx = mp.get_context("spawn")
    q = ctx.Queue()
    procs = [
        ctx.Process(target=_worker_fsdp2_named_params_dtensor, args=(r, 2, port, q))
        for r in range(2)
    ]
    for p in procs:
        p.start()
    errors = []
    for _ in range(2):
        r, err = q.get(timeout=90)
        if err is not None:
            errors.append(f"rank {r}:\n{err}")
    for p in procs:
        p.join(timeout=15)
    assert not errors, "\n".join(errors)
