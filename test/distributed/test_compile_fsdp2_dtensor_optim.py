"""End-to-end tests for DTensor, FSDP2 (single-rank & 2-rank), and optim.step under tp.compile."""

from __future__ import annotations

import copy
import json
import os
import subprocess
import sys

import pytest

import tensorplay as tp
import tensorplay.distributed as dist
import tensorplay.nn as nn
import tensorplay.nn.functional as F
from tensorplay.compiler.backends.stax.graph_passes.bucketing import (
    is_all_gather_into_tensor,
    is_reduce_scatter_tensor,
)
from tensorplay.compiler.backends.stax.utils import is_collective_op
from tensorplay.distributed.fsdp import MixedPrecisionPolicy, fully_shard
from tensorplay.distributed.tensor import (
    DeviceMesh,
    DTensor,
    Partial,
    Replicate,
    Shard,
    distribute_tensor,
)


def _with_single_rank_pg(fn):
    was_init = dist.is_initialized()
    if not was_init:
        dist.init_process_group("gloo", store=dist.HashStore(), rank=0, world_size=1)
    try:
        return fn()
    finally:
        if not was_init and dist.is_initialized():
            dist.destroy_process_group()


# ---------------------------------------------------------------------------
# 1. tp.compile(opt.step) — AdamW & SGD on CPU & CUDA + LR scheduling
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "device",
    ["cpu", pytest.param("cuda", marks=pytest.mark.skipif(not tp.cuda.is_available(), reason="no CUDA"))],
)
@pytest.mark.parametrize("opt_kind", ["adamw", "sgd"])
def test_compile_optimizer_step_matches_eager(device, opt_kind):
    tp.manual_seed(123)
    m_ref = nn.Sequential(nn.Linear(16, 12), nn.ReLU(), nn.Linear(12, 6)).to(device)
    m_cmp = copy.deepcopy(m_ref)

    def make_opt(params):
        if opt_kind == "adamw":
            return tp.optim.AdamW(
                params, lr=1e-2, weight_decay=1e-2, capturable=(device == "cuda")
            )
        return tp.optim.SGD(params, lr=1e-2, momentum=0.9, weight_decay=1e-3)

    opt_ref = make_opt(m_ref.parameters())
    opt_cmp = make_opt(m_cmp.parameters())
    compiled_step = tp.compile(opt_cmp.step)

    for step in range(5):
        if step == 3:
            # Verify dynamic LR schedule updates are respected by compiled step
            for g in opt_ref.param_groups:
                g["lr"] = 5e-3
            for g in opt_cmp.param_groups:
                g["lr"] = 5e-3
        x = tp.randn(4, 16, device=device)
        opt_ref.zero_grad()
        m_ref(x).sum().backward()
        opt_ref.step()

        opt_cmp.zero_grad()
        m_cmp(x).sum().backward()
        compiled_step()

    for p_ref, p_cmp in zip(m_ref.parameters(), m_cmp.parameters()):
        assert tp.allclose(p_ref, p_cmp, atol=1e-5, rtol=1e-5)


@pytest.mark.skipif(not tp.cuda.is_available(), reason="no CUDA")
def test_compile_optimizer_step_cuda_tensor_lr_and_fused():
    tp.manual_seed(42)
    m_ref = nn.Linear(16, 8).cuda()
    m_cmp = copy.deepcopy(m_ref)
    lr_ref = tp.tensor(1e-2, device="cuda")
    lr_cmp = tp.tensor(1e-2, device="cuda")
    opt_ref = tp.optim.AdamW(m_ref.parameters(), lr=lr_ref, capturable=True)
    opt_cmp = tp.optim.AdamW(m_cmp.parameters(), lr=lr_cmp, capturable=True)
    compiled_step = tp.compile(opt_cmp.step)

    for i in range(4):
        if i == 2:
            lr_ref.fill_(2e-3)
            lr_cmp.fill_(2e-3)
        x = tp.randn(4, 16, device="cuda")
        opt_ref.zero_grad()
        m_ref(x).sum().backward()
        opt_ref.step()

        opt_cmp.zero_grad()
        m_cmp(x).sum().backward()
        compiled_step()

    for p_ref, p_cmp in zip(m_ref.parameters(), m_cmp.parameters()):
        assert tp.allclose(p_ref, p_cmp, atol=1e-5, rtol=1e-5)


# ---------------------------------------------------------------------------
# 2. DTensor dunder matmul + SDPA sharding + tp.compile forward/backward
# ---------------------------------------------------------------------------


def test_dtensor_compile_matmul_and_sdpa():
    def _body():
        mesh = DeviceMesh("cpu", [0])
        tp.manual_seed(7)
        x_raw = tp.randn(4, 8)
        w1_raw = tp.randn(8, 12)
        w2_raw = tp.randn(12, 4)

        # Reference dense forward + backward
        x_d = x_raw.clone().requires_grad_(True)
        w1_d = w1_raw.clone().requires_grad_(True)
        w2_d = w2_raw.clone().requires_grad_(True)
        loss_d = (F.relu(x_d @ w1_d) @ w2_d).sum()
        loss_d.backward()

        # ColumnParallel (Replicate @ Shard(1)) -> RowParallel (Shard(1) @ Shard(0))
        x_dt = distribute_tensor(x_raw.clone().requires_grad_(True), mesh, [Replicate()])
        w1_dt = distribute_tensor(w1_raw.clone().requires_grad_(True), mesh, [Shard(1)])
        w2_dt = distribute_tensor(w2_raw.clone().requires_grad_(True), mesh, [Shard(0)])

        compiled_mlp = tp.compile(lambda a, b, c: (F.relu(a @ b) @ c).sum())
        loss_dt = compiled_mlp(x_dt, w1_dt, w2_dt)
        loss_dt.backward()

        def _local(t):
            return t.to_local() if isinstance(t, DTensor) else t

        assert tp.allclose(_local(loss_dt), loss_d, atol=1e-5, rtol=1e-5)
        assert tp.allclose(_local(x_dt.grad), x_d.grad, atol=1e-5, rtol=1e-5)
        assert tp.allclose(_local(w1_dt.grad), w1_d.grad, atol=1e-5, rtol=1e-5)
        assert tp.allclose(_local(w2_dt.grad), w2_d.grad, atol=1e-5, rtol=1e-5)

        # Head-sharded SDPA with causal mask under tp.compile
        q_raw = tp.randn(2, 4, 8, 16)
        k_raw = tp.randn(2, 4, 8, 16)
        v_raw = tp.randn(2, 4, 8, 16)
        q_d = q_raw.clone().requires_grad_(True)
        k_d = k_raw.clone().requires_grad_(True)
        v_d = v_raw.clone().requires_grad_(True)
        out_d = F.scaled_dot_product_attention(q_d, k_d, v_d, is_causal=True)
        out_d.sum().backward()

        q_dt = distribute_tensor(q_raw.clone().requires_grad_(True), mesh, [Shard(1)])
        k_dt = distribute_tensor(k_raw.clone().requires_grad_(True), mesh, [Shard(1)])
        v_dt = distribute_tensor(v_raw.clone().requires_grad_(True), mesh, [Shard(1)])
        compiled_sdpa = tp.compile(
            lambda qq, kk, vv: F.scaled_dot_product_attention(qq, kk, vv, is_causal=True)
        )
        out_dt = compiled_sdpa(q_dt, k_dt, v_dt)
        assert out_dt.placements == (Shard(1),)
        out_dt.sum().backward()

        assert tp.allclose(_local(out_dt), out_d, atol=1e-5, rtol=1e-5)
        assert tp.allclose(_local(q_dt.grad), q_d.grad, atol=1e-5, rtol=1e-5)
        assert tp.allclose(_local(k_dt.grad), k_d.grad, atol=1e-5, rtol=1e-5)
        assert tp.allclose(_local(v_dt.grad), v_d.grad, atol=1e-5, rtol=1e-5)

    _with_single_rank_pg(_body)


# ---------------------------------------------------------------------------
# 3. FSDP2 + tp.compile (single-rank + 2-rank real collective overlap graph)
# ---------------------------------------------------------------------------


def test_fsdp2_compile_single_rank_and_mp_policy():
    def _body():
        mesh = DeviceMesh("cpu", [0])
        tp.manual_seed(99)
        net_ref = nn.Sequential(nn.Linear(12, 16), nn.ReLU(), nn.Linear(16, 6))
        net_cmp = copy.deepcopy(net_ref)
        mp = MixedPrecisionPolicy(param_dtype=tp.float32, output_dtype=tp.float32)

        for net in (net_ref, net_cmp):
            fully_shard(net[0], mesh=mesh, mp_policy=mp)
            fully_shard(net[2], mesh=mesh, mp_policy=mp)
            fully_shard(net, mesh=mesh, mp_policy=mp)

        compiled_net = tp.compile(net_cmp)
        for _ in range(3):
            x = tp.randn(4, 12)
            for p in net_ref.parameters():
                p.grad = None
            for p in net_cmp.parameters():
                p.grad = None
            y_ref = net_ref(x)
            y_ref.sum().backward()
            y_cmp = compiled_net(x)
            y_cmp.sum().backward()

            assert tp.allclose(y_ref, y_cmp, atol=1e-5, rtol=1e-5)
            for p1, p2 in zip(net_ref.parameters(), net_cmp.parameters()):
                g1 = p1.grad.to_local() if isinstance(p1.grad, DTensor) else p1.grad
                g2 = p2.grad.to_local() if isinstance(p2.grad, DTensor) else p2.grad
                assert g1 is not None and g2 is not None
                assert tp.allclose(g1, g2, atol=1e-5, rtol=1e-5)

    _with_single_rank_pg(_body)


def test_stax_collective_recognition_includes_tp_collectives():
    assert is_collective_op("tp_collectives.all_gather.default")
    assert is_collective_op("tp_collectives.reduce_scatter.default")
    assert is_collective_op("tp_collectives.all_reduce.default")


def test_fsdp2_compile_two_rank_gloo_emits_collectives_and_matches_eager(tmp_path):
    """Spawn 2 real Gloo ranks, compile FSDP2 + AdamW.step, and verify exact match vs eager."""
    store_file = str(tmp_path / "fsdp2_compile_store")
    worker_script = tmp_path / "fsdp2_worker.py"
    worker_script.write_text(
        r'''
import copy, json, sys
import tensorplay as tp
import tensorplay.distributed as dist
import tensorplay.nn as nn
from tensorplay.compiler.backends.stax.graph_passes.bucketing import (
    is_all_gather_into_tensor,
)
from tensorplay.distributed.fsdp import fully_shard
from tensorplay.distributed.tensor import DeviceMesh, DTensor

rank = int(sys.argv[1])
store_path = sys.argv[2]
out_path = sys.argv[3]

store = dist.FileStore(store_path, 2)
dist.init_process_group("gloo", store=store, rank=rank, world_size=2)
try:
    mesh = DeviceMesh("cpu", [0, 1])
    tp.manual_seed(2025)
    # Use odd hidden size (7) to exercise uneven-shard padding & unpadding too.
    base = nn.Sequential(nn.Linear(8, 7), nn.ReLU(), nn.Linear(7, 4))
    net_ref = copy.deepcopy(base)
    net_cmp = copy.deepcopy(base)

    for net in (net_ref, net_cmp):
        fully_shard(net[0], mesh=mesh)
        fully_shard(net[2], mesh=mesh)
        fully_shard(net, mesh=mesh)

    captured_ag_count = [0]
    def inspect_backend(gm, example_inputs):
        for node in gm.graph.nodes:
            if is_all_gather_into_tensor(node):
                captured_ag_count[0] += 1
        return gm

    cnet = tp.compile(net_cmp, backend=inspect_backend)
    opt_ref = tp.optim.AdamW(net_ref.parameters(), lr=1e-2)
    opt_cmp = tp.optim.AdamW(net_cmp.parameters(), lr=1e-2)
    compiled_step = tp.compile(opt_cmp.step)

    max_fwd_diff = 0.0
    max_grad_diff = 0.0
    for step in range(3):
        tp.manual_seed(100 + step * 10 + rank)
        x = tp.randn(3, 8)

        opt_ref.zero_grad()
        y_ref = net_ref(x)
        y_ref.sum().backward()
        opt_ref.step()

        opt_cmp.zero_grad()
        y_cmp = cnet(x)
        y_cmp.sum().backward()
        max_fwd_diff = max(max_fwd_diff, float((y_ref - y_cmp).abs().max().item()))
        for p1, p2 in zip(net_ref.parameters(), net_cmp.parameters()):
            g1 = p1.grad.to_local() if isinstance(p1.grad, DTensor) else p1.grad
            g2 = p2.grad.to_local() if isinstance(p2.grad, DTensor) else p2.grad
            max_grad_diff = max(max_grad_diff, float((g1 - g2).abs().max().item()))
        compiled_step()

    max_param_diff = 0.0
    for p1, p2 in zip(net_ref.parameters(), net_cmp.parameters()):
        l1 = p1.to_local() if isinstance(p1, DTensor) else p1
        l2 = p2.to_local() if isinstance(p2, DTensor) else p2
        max_param_diff = max(max_param_diff, float((l1 - l2).abs().max().item()))

    with open(out_path, "w") as fp:
        json.dump(
            {
                "rank": rank,
                "captured_ag_count": captured_ag_count[0],
                "max_fwd_diff": max_fwd_diff,
                "max_grad_diff": max_grad_diff,
                "max_param_diff": max_param_diff,
            },
            fp,
        )
finally:
    dist.destroy_process_group()
''',
        encoding="utf-8",
    )

    out_files = [str(tmp_path / f"rank_{r}.json") for r in range(2)]
    pkg_parent = os.path.dirname(os.path.dirname(os.path.abspath(tp.__file__)))
    worker_env = dict(os.environ)
    existing_pp = worker_env.get("PYTHONPATH", "")
    worker_env["PYTHONPATH"] = (
        f"{pkg_parent}{os.pathsep}{existing_pp}" if existing_pp else pkg_parent
    )
    procs = [
        subprocess.Popen(
            [sys.executable, str(worker_script), str(r), store_file, out_files[r]],
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
            env=worker_env,
        )
        for r in range(2)
    ]
    for r, p in enumerate(procs):
        out, err = p.communicate(timeout=90)
        assert p.returncode == 0, f"rank {r} failed:\nSTDOUT:\n{out}\nSTDERR:\n{err}"

    for r in range(2):
        with open(out_files[r]) as fp:
            res = json.load(fp)
        # 4 parameters (0.weight, 0.bias, 2.weight, 2.bias) all-gathered in 1 unbroken graph
        assert res["captured_ag_count"] == 4, res
        assert res["max_fwd_diff"] < 1e-5, res
        assert res["max_grad_diff"] < 1e-5, res
        assert res["max_param_diff"] < 1e-5, res
