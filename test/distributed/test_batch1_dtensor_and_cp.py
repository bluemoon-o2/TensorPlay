"""End-to-end multi-rank tests for DTensor LLM ops, AllToAll autograd, Ring CP, and Ulysses CP."""

from __future__ import annotations

import multiprocessing as mp
import os
import socket
import traceback

import pytest

import tensorplay as tp
import tensorplay.distributed as dist
import tensorplay.distributed._functional_collectives as ft_c
import tensorplay.nn.functional as F
from tensorplay.distributed.device_mesh import init_device_mesh
from tensorplay.distributed.tensor import DTensor, Partial, Replicate, Shard, distribute_tensor
from tensorplay.distributed.tensor.experimental._context_parallel import (
    context_parallel,
    context_parallel_unshard,
    set_rotate_method,
    ulysses_attention,
)
from tensorplay.nn.modules.rotary import RotaryEmbedding, apply_rotary_emb


def _free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
        sock.bind(("127.0.0.1", 0))
        return int(sock.getsockname()[1])


def _worker_entry(rank: int, world_size: int, port: int, fn, result_queue) -> None:
    os.environ["MASTER_ADDR"] = "127.0.0.1"
    os.environ["MASTER_PORT"] = str(port)
    os.environ["RANK"] = str(rank)
    os.environ["WORLD_SIZE"] = str(world_size)
    try:
        dist.init_process_group(backend="gloo", rank=rank, world_size=world_size)
        fn(rank, world_size)
        result_queue.put((rank, None))
    except BaseException:
        result_queue.put((rank, traceback.format_exc()))
    finally:
        if dist.is_initialized():
            dist.destroy_process_group()


def _run_multi_rank(fn, world_size: int = 2) -> None:
    port = _free_port()
    ctx = mp.get_context("spawn")
    queue = ctx.Queue()
    procs = [
        ctx.Process(target=_worker_entry, args=(r, world_size, port, fn, queue))
        for r in range(world_size)
    ]
    for p in procs:
        p.start()
    errors = []
    for _ in range(world_size):
        rank, err = queue.get(timeout=90)
        if err is not None:
            errors.append(f"Rank {rank}:\n{err}")
    for p in procs:
        p.join(timeout=15)
        if p.exitcode not in (0, None):
            errors.append(f"Process {p.pid} exited with code {p.exitcode}")
    assert not errors, "\n".join(errors)


def _body_linear_and_embedding(rank: int, world_size: int) -> None:
    tp.manual_seed(42)
    mesh = init_device_mesh("cpu", (world_size,), mesh_dim_names=("tp",))

    # 1a. RowwiseParallel linear WITH Replicate bias: forward + backward exactness
    x_full = tp.randn(2, 4, 8, requires_grad=True)
    w_full = tp.randn(6, 8, requires_grad=True)
    b_full = tp.randn(6, requires_grad=True)
    ref_out = F.linear(x_full, w_full, b_full)
    grad_y = tp.randn_like(ref_out)
    ref_out.backward(grad_y)

    x_dt = distribute_tensor(x_full.detach().clone(), mesh, [Shard(-1)])
    x_dt.to_local().requires_grad_(True)
    w_dt = distribute_tensor(w_full.detach().clone(), mesh, [Shard(1)])
    w_dt.to_local().requires_grad_(True)
    b_dt = distribute_tensor(b_full.detach().clone(), mesh, [Replicate()])
    b_dt.to_local().requires_grad_(True)

    y_partial = F.linear(x_dt, w_dt, b_dt)
    assert y_partial.shape == (2, 4, 6)
    assert y_partial.placements == (Partial("sum"),)
    y_rep = y_partial.redistribute(placements=[Replicate()])
    assert tp.allclose(y_rep.to_local(), ref_out, atol=1e-5, rtol=1e-5), (
        f"Rowwise linear bias mismatch: max diff {(y_rep.to_local() - ref_out).abs().max().item()}"
    )
    y_rep.to_local().backward(grad_y)
    # Check x, w, and bias gradients
    x_slice = x_full.grad.chunk(world_size, dim=-1)[rank]
    w_slice = w_full.grad.chunk(world_size, dim=1)[rank]
    assert tp.allclose(x_dt.to_local().grad, x_slice, atol=1e-5, rtol=1e-5)
    assert tp.allclose(w_dt.to_local().grad, w_slice, atol=1e-5, rtol=1e-5)
    assert tp.allclose(b_dt.to_local().grad, b_full.grad, atol=1e-5, rtol=1e-5)

    # 1b. SequenceParallel linear: global shape preserved
    x_sp = distribute_tensor(x_full.detach().clone(), mesh, [Shard(1)])
    w_rep = distribute_tensor(w_full.detach().clone(), mesh, [Replicate()])
    b_rep = distribute_tensor(b_full.detach().clone(), mesh, [Replicate()])
    y_sp = F.linear(x_sp, w_rep, b_rep)
    assert y_sp.shape == (2, 4, 6)
    assert y_sp.placements == (Shard(1),)
    assert tp.allclose(y_sp.full_tensor(), ref_out, atol=1e-5, rtol=1e-5)

    # 1c. Incompatible placement auto-redistribution (input=Shard(-1), weight=Replicate)
    y_inc = F.linear(x_dt, w_rep, b_rep)
    assert tp.allclose(y_inc.full_tensor(), ref_out, atol=1e-5, rtol=1e-5)

    # 2a. Rowwise vocab-parallel embedding (weight=Shard(0)) with padding_idx
    emb_w = tp.randn(10, 6, requires_grad=True)
    idx = tp.tensor([[0, 3, 5, 9], [2, 6, 4, 8]], dtype=tp.int64)
    ref_emb = F.embedding(idx, emb_w, padding_idx=2)
    grad_e = tp.randn_like(ref_emb)
    ref_emb.backward(grad_e)

    w_row = distribute_tensor(emb_w.detach().clone(), mesh, [Shard(0)])
    w_row.to_local().requires_grad_(True)
    out_row = F.embedding(idx, w_row, padding_idx=2)
    assert out_row.placements == (Partial("sum"),)
    assert out_row.shape == (2, 4, 6)
    out_row_rep = out_row.redistribute(placements=[Replicate()])
    assert tp.allclose(out_row_rep.to_local(), ref_emb, atol=1e-5, rtol=1e-5)
    out_row_rep.to_local().backward(grad_e)
    w_grad_slice = emb_w.grad.chunk(world_size, dim=0)[rank]
    assert tp.allclose(w_row.to_local().grad, w_grad_slice, atol=1e-5, rtol=1e-5)

    # 2b. Colwise embedding (weight=Shard(1))
    w_col = distribute_tensor(emb_w.detach().clone(), mesh, [Shard(1)])
    out_col = F.embedding(idx, w_col, padding_idx=2)
    assert out_col.placements == (Shard(2),)
    assert out_col.shape == (2, 4, 6)
    assert tp.allclose(out_col.full_tensor(), ref_emb, atol=1e-5, rtol=1e-5)


def _body_llm_ops_and_conv(rank: int, world_size: int) -> None:
    tp.manual_seed(77)
    mesh = init_device_mesh("cpu", (world_size,), mesh_dim_names=("tp",))

    # 1. RMSNorm under SequenceParallel (Shard(1)) and Shard(-1) redistribution
    x = tp.randn(2, 4, 8)
    w = tp.randn(8)
    ref_rms = F.rms_norm(x, (8,), w, eps=1e-5)
    x_sp = distribute_tensor(x, mesh, [Shard(1)])
    w_rep = distribute_tensor(w, mesh, [Replicate()])
    out_sp = F.rms_norm(x_sp, (8,), w_rep, eps=1e-5)
    assert out_sp.placements == (Shard(1),)
    assert out_sp.shape == (2, 4, 8)
    assert tp.allclose(out_sp.full_tensor(), ref_rms, atol=1e-5, rtol=1e-5)

    x_last = distribute_tensor(x, mesh, [Shard(-1)])
    out_last = F.rms_norm(x_last, (8,), w_rep, eps=1e-5)
    assert tp.allclose(out_last.full_tensor(), ref_rms, atol=1e-5, rtol=1e-5)

    # 2. RoPE with head-sharded Shard(1) and seq-sharded Shard(2) DTensors
    rope = RotaryEmbedding(dim=8)
    q = tp.randn(2, 4, 6, 8)
    k = tp.randn(2, 4, 6, 8)
    pos = tp.arange(6).unsqueeze(0).expand(2, 6)
    cos, sin = rope(q, pos)
    ref_qr, ref_kr = apply_rotary_emb(q, k, cos, sin)

    q_h = distribute_tensor(q, mesh, [Shard(1)])
    k_h = distribute_tensor(k, mesh, [Shard(1)])
    qr_h, kr_h = apply_rotary_emb(q_h, k_h, cos, sin)
    assert qr_h.placements == (Shard(1),)
    assert tp.allclose(qr_h.full_tensor(), ref_qr, atol=1e-5, rtol=1e-5)
    assert tp.allclose(kr_h.full_tensor(), ref_kr, atol=1e-5, rtol=1e-5)

    q_s = distribute_tensor(q, mesh, [Shard(2)])
    k_s = distribute_tensor(k, mesh, [Shard(2)])
    qr_s, kr_s = apply_rotary_emb(q_s, k_s, cos, sin)
    assert qr_s.placements == (Shard(2),)
    assert tp.allclose(qr_s.full_tensor(), ref_qr, atol=1e-5, rtol=1e-5)
    assert tp.allclose(kr_s.full_tensor(), ref_kr, atol=1e-5, rtol=1e-5)

    # 3. SDPA with head-sharded Shard(1) DTensor (verifying _matrix_ops auto-registered)
    v = tp.randn(2, 4, 6, 8)
    ref_sdpa = F.scaled_dot_product_attention(q, k, v, is_causal=True)
    v_h = distribute_tensor(v, mesh, [Shard(1)])
    out_sdpa = F.scaled_dot_product_attention(q_h, k_h, v_h, is_causal=True)
    assert isinstance(out_sdpa, DTensor)
    assert out_sdpa.placements == (Shard(1),)
    assert tp.allclose(out_sdpa.full_tensor(), ref_sdpa, atol=1e-5, rtol=1e-5)

    # 4. Conv1d & Conv2d with batch Shard(0) and output-channel Shard(1)
    cx1 = tp.randn(2, 4, 8)
    cw1 = tp.randn(6, 4, 3)
    cb1 = tp.randn(6)
    ref_c1 = F.conv1d(cx1, cw1, cb1, padding=1)
    out_c1_dp = F.conv1d(
        distribute_tensor(cx1, mesh, [Shard(0)]),
        distribute_tensor(cw1, mesh, [Replicate()]),
        distribute_tensor(cb1, mesh, [Replicate()]),
        padding=1,
    )
    assert out_c1_dp.placements == (Shard(0),)
    assert tp.allclose(out_c1_dp.full_tensor(), ref_c1, atol=1e-5, rtol=1e-5)

    out_c1_oc = F.conv1d(
        distribute_tensor(cx1, mesh, [Replicate()]),
        distribute_tensor(cw1, mesh, [Shard(0)]),
        distribute_tensor(cb1, mesh, [Shard(0)]),
        padding=1,
    )
    assert out_c1_oc.placements == (Shard(1),)
    assert tp.allclose(out_c1_oc.full_tensor(), ref_c1, atol=1e-5, rtol=1e-5)

    cx2 = tp.randn(2, 4, 6, 6)
    cw2 = tp.randn(6, 4, 3, 3)
    ref_c2 = F.conv2d(cx2, cw2, None, padding=1)
    out_c2 = F.conv2d(
        distribute_tensor(cx2, mesh, [Shard(0)]),
        distribute_tensor(cw2, mesh, [Replicate()]),
        None,
        padding=1,
    )
    assert out_c2.placements == (Shard(0),)
    assert tp.allclose(out_c2.full_tensor(), ref_c2, atol=1e-5, rtol=1e-5)

    # 5. grouped_mm and scaled_mm with DTensor
    gm_a = tp.randn(4, 8)
    gm_b = tp.randn(2, 8, 6)
    offs = tp.tensor([2, 4], dtype=tp.int32)
    ref_gm = F.grouped_mm(gm_a, gm_b, offs)
    out_gm = F.grouped_mm(
        distribute_tensor(gm_a, mesh, [Replicate()]),
        distribute_tensor(gm_b, mesh, [Shard(2)]),
        offs,
    )
    assert out_gm.placements == (Shard(1),)
    assert tp.allclose(out_gm.full_tensor(), ref_gm, atol=1e-5, rtol=1e-5)

    sm_a = tp.randn(4, 8).to(tp.float8_e4m3fn)
    sm_b = tp.randn(8, 6).to(tp.float8_e4m3fn)
    sa = tp.tensor(1.0, dtype=tp.float32)
    sb = tp.tensor(1.0, dtype=tp.float32)
    ref_sm = F.scaled_mm(
        sm_a, sm_b, sa, F.ScalingType.TensorWise, sb, F.ScalingType.TensorWise,
        output_dtype=tp.float32,
    )
    out_sm = F.scaled_mm(
        distribute_tensor(sm_a, mesh, [Shard(1)], src_data_rank=None),
        distribute_tensor(sm_b, mesh, [Shard(0)], src_data_rank=None),
        sa,
        F.ScalingType.TensorWise,
        sb,
        F.ScalingType.TensorWise,
        output_dtype=tp.float32,
    )
    assert out_sm.placements == (Partial("sum"),)
    assert tp.allclose(out_sm.full_tensor(), ref_sm, atol=1e-4, rtol=1e-4)


def _body_all_to_all_and_cp(rank: int, world_size: int) -> None:
    tp.manual_seed(123)
    mesh = init_device_mesh("cpu", (world_size,), mesh_dim_names=("cp",))

    # 1. AllToAllSingleWithAutograd forward + backward
    x = tp.full((world_size, 3), float(rank + 1), requires_grad=True)
    y = ft_c.wait_tensor(ft_c.all_to_all_single(x, group=mesh.get_group()))
    assert y[0, 0].item() == 1.0 and y[1, 0].item() == 2.0
    grad_out = tp.tensor([[1.0, 1.0, 1.0], [10.0, 10.0, 10.0]]) * float(rank + 1)
    y.backward(grad_out)
    # Row r of rank's input was sent to dest rank r -> receives dest rank r's grad_out[rank]
    expected_row0 = (1.0 if rank == 0 else 10.0) * 1.0
    expected_row1 = (1.0 if rank == 0 else 10.0) * 2.0
    assert tp.allclose(x.grad[0], tp.full((3,), expected_row0))
    assert tp.allclose(x.grad[1], tp.full((3,), expected_row1))

    # 2. RingAttention CP (causal + non-causal, allgather + alltoall) forward + backward
    B, H, S, D = 2, 4, 8, 16
    for rotate_method in ("allgather", "alltoall"):
        set_rotate_method(rotate_method)
        for is_causal in (True, False):
            tp.manual_seed(321)
            q_ref = tp.randn(B, H, S, D, requires_grad=True)
            k_ref = tp.randn(B, H, S, D, requires_grad=True)
            v_ref = tp.randn(B, H, S, D, requires_grad=True)
            grad_ref = tp.randn(B, H, S, D)
            out_ref = F.scaled_dot_product_attention(q_ref, k_ref, v_ref, is_causal=is_causal)
            out_ref.backward(grad_ref)

            q_cp = q_ref.detach().clone().requires_grad_(True)
            k_cp = k_ref.detach().clone().requires_grad_(True)
            v_cp = v_ref.detach().clone().requires_grad_(True)
            grad_cp = grad_ref.detach().clone()

            with context_parallel(
                mesh,
                buffers=[q_cp, k_cp, v_cp, grad_cp],
                buffer_seq_dims=[2, 2, 2, 2],
                method="ring",
            ):
                out_cp = F.scaled_dot_product_attention(q_cp, k_cp, v_cp, is_causal=is_causal)
                out_cp.backward(grad_cp)
                out_full, dq_full, dk_full, dv_full = context_parallel_unshard(
                    mesh, [out_cp.detach(), q_cp.grad, k_cp.grad, v_cp.grad], [2, 2, 2, 2]
                )

            assert tp.allclose(out_full, out_ref, atol=1e-5, rtol=1e-5), (
                f"Ring CP fwd mismatch (rotate={rotate_method}, causal={is_causal}): "
                f"{(out_full - out_ref).abs().max().item()}"
            )
            assert tp.allclose(dq_full, q_ref.grad, atol=1e-5, rtol=1e-5)
            assert tp.allclose(dk_full, k_ref.grad, atol=1e-5, rtol=1e-5)
            assert tp.allclose(dv_full, v_ref.grad, atol=1e-5, rtol=1e-5)

    # 3. Ulysses CP (via context_parallel(method='ulysses') AND direct ulysses_attention with GQA)
    for is_causal in (True, False):
        tp.manual_seed(456)
        q_ref = tp.randn(B, H, S, D, requires_grad=True)
        k_ref = tp.randn(B, H, S, D, requires_grad=True)
        v_ref = tp.randn(B, H, S, D, requires_grad=True)
        grad_ref = tp.randn(B, H, S, D)
        out_ref = F.scaled_dot_product_attention(q_ref, k_ref, v_ref, is_causal=is_causal)
        out_ref.backward(grad_ref)

        q_u = q_ref.detach().clone().requires_grad_(True)
        k_u = k_ref.detach().clone().requires_grad_(True)
        v_u = v_ref.detach().clone().requires_grad_(True)
        grad_u = grad_ref.detach().clone()

        with context_parallel(
            mesh,
            buffers=[q_u, k_u, v_u, grad_u],
            buffer_seq_dims=[2, 2, 2, 2],
            method="ulysses",
        ):
            out_u = F.scaled_dot_product_attention(q_u, k_u, v_u, is_causal=is_causal)
            out_u.backward(grad_u)
            # Gather contiguous sequence shards (no load-balancer permutation for Ulysses)
            out_full = ft_c.wait_tensor(ft_c.all_gather_single(out_u.detach().contiguous(), 2, mesh))
            dq_full = ft_c.wait_tensor(ft_c.all_gather_single(q_u.grad.contiguous(), 2, mesh))
            dk_full = ft_c.wait_tensor(ft_c.all_gather_single(k_u.grad.contiguous(), 2, mesh))
            dv_full = ft_c.wait_tensor(ft_c.all_gather_single(v_u.grad.contiguous(), 2, mesh))

        assert tp.allclose(out_full, out_ref, atol=1e-5, rtol=1e-5)
        assert tp.allclose(dq_full, q_ref.grad, atol=1e-5, rtol=1e-5)
        assert tp.allclose(dk_full, k_ref.grad, atol=1e-5, rtol=1e-5)
        assert tp.allclose(dv_full, v_ref.grad, atol=1e-5, rtol=1e-5)

    # 3b. Direct ulysses_attention with GQA (4 Q heads, 2 KV heads)
    tp.manual_seed(789)
    q_gqa_ref = tp.randn(B, 4, S, D, requires_grad=True)
    k_gqa_ref = tp.randn(B, 2, S, D, requires_grad=True)
    v_gqa_ref = tp.randn(B, 2, S, D, requires_grad=True)
    grad_gqa = tp.randn(B, 4, S, D)
    out_gqa_ref = F.scaled_dot_product_attention(
        q_gqa_ref, k_gqa_ref, v_gqa_ref, is_causal=True, enable_gqa=True
    )
    out_gqa_ref.backward(grad_gqa)

    q_loc = q_gqa_ref.detach().chunk(world_size, dim=2)[rank].clone().requires_grad_(True)
    k_loc = k_gqa_ref.detach().chunk(world_size, dim=2)[rank].clone().requires_grad_(True)
    v_loc = v_gqa_ref.detach().chunk(world_size, dim=2)[rank].clone().requires_grad_(True)
    g_loc = grad_gqa.chunk(world_size, dim=2)[rank].clone()
    out_loc = ulysses_attention(q_loc, k_loc, v_loc, mesh, is_causal=True, enable_gqa=True)
    out_loc.backward(g_loc)
    assert tp.allclose(
        out_loc.detach(), out_gqa_ref.chunk(world_size, dim=2)[rank], atol=1e-5, rtol=1e-5
    )
    assert tp.allclose(
        q_loc.grad, q_gqa_ref.grad.chunk(world_size, dim=2)[rank], atol=1e-5, rtol=1e-5
    )
    assert tp.allclose(
        k_loc.grad, k_gqa_ref.grad.chunk(world_size, dim=2)[rank], atol=1e-5, rtol=1e-5
    )
    assert tp.allclose(
        v_loc.grad, v_gqa_ref.grad.chunk(world_size, dim=2)[rank], atol=1e-5, rtol=1e-5
    )


def test_dtensor_linear_and_embedding_2rank() -> None:
    _run_multi_rank(_body_linear_and_embedding, world_size=2)


def test_dtensor_llm_ops_and_conv_2rank() -> None:
    _run_multi_rank(_body_llm_ops_and_conv, world_size=2)


def test_all_to_all_ring_and_ulysses_cp_2rank() -> None:
    _run_multi_rank(_body_all_to_all_and_cp, world_size=2)
