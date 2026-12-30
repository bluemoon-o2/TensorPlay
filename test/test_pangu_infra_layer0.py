# Copyright 2026 TensorPlay Authors
# SPDX-License-Identifier: Apache-2.0
"""Tests for Pangu-Infra inspired Layer 0 primitives in tensorplay.ops.mega."""

from __future__ import annotations

import pytest
import tensorplay as tp
import tensorplay.nn.functional as F
from tensorplay.ops.mega import (
    GroupedMMTilingCache,
    fused_ce,
    grouped_mm,
    grouped_mm_tiling_cache,
    grouped_sparse_attention,
    mhc_residual,
)

DEVICES = ["cpu"] + (["cuda"] if tp.cuda.is_available() else [])


def _ref_sparse_attention(query, key_cache, value_cache, selected_pages, page_mask, scale):
    batch, num_heads, head_dim = query.shape
    _, page_size, num_kv_heads, _ = key_cache.shape
    rep = num_heads // num_kv_heads
    out = tp.zeros_like(query)
    for b in range(batch):
        seen = {}
        for k_idx in range(selected_pages.shape[1]):
            pid = int(selected_pages[b, k_idx].item())
            if pid < 0:
                continue
            pm = page_mask[b, k_idx]
            if not bool(pm.any().item()):
                continue
            if pid in seen:
                seen[pid] = seen[pid] | pm
            else:
                seen[pid] = pm.clone()
        if not seen:
            continue
        pids = sorted(seen.keys())
        p_t = tp.tensor(pids, dtype=tp.int64, device=query.device)
        k_sel = key_cache.index_select(0, p_t).repeat_interleave(rep, dim=2).reshape(-1, num_heads, head_dim)
        v_sel = value_cache.index_select(0, p_t).repeat_interleave(rep, dim=2).reshape(-1, num_heads, head_dim)
        mask = tp.cat([seen[p] for p in pids], dim=0)
        q_b = query[b].unsqueeze(1)  # [H, 1, D]
        k_b = k_sel.permute(1, 2, 0)  # [H, D, L]
        v_b = v_sel.permute(1, 0, 2)  # [H, L, D]
        scores = tp.bmm(q_b, k_b).float() * scale
        scores = scores.masked_fill(~mask.reshape(1, 1, -1), float("-inf"))
        probs = F.softmax(scores, dim=-1).to(v_b.dtype)
        out[b] = tp.bmm(probs, v_b).squeeze(1)
    return out


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("group_size", [1, 3, 8])
def test_grouped_sparse_attention_matches_reference(device: str, group_size: int) -> None:
    tp.manual_seed(42)
    batch, num_heads, num_kv_heads, head_dim = 6, 8, 2, 32
    num_pages, page_size, k_pages = 12, 8, 4
    scale = head_dim ** -0.5

    q = tp.randn((batch, num_heads, head_dim), device=device, dtype=tp.float32)
    k_cache = tp.randn((num_pages, page_size, num_kv_heads, head_dim), device=device, dtype=tp.float32)
    v_cache = tp.randn((num_pages, page_size, num_kv_heads, head_dim), device=device, dtype=tp.float32)
    # Deliberately share prefix pages (0, 1) across queries and include duplicate + masked row.
    selected = tp.tensor(
        [
            [0, 1, 3, 5],
            [0, 1, 3, 6],
            [0, 2, 2, 7],
            [1, 4, 8, 9],
            [0, 1, 10, 11],
            [0, 0, 0, 0],
        ],
        dtype=tp.int64,
        device=device,
    )
    page_mask = tp.ones((batch, k_pages, page_size), dtype=tp.bool, device=device)
    page_mask[0, 3, 4:] = False
    page_mask[5, :, :] = False  # all-masked row must produce exact zeros, no NaNs

    got = grouped_sparse_attention(
        q, k_cache, v_cache, selected, page_mask, scale=scale, group_size=group_size
    )
    ref = _ref_sparse_attention(q, k_cache, v_cache, selected, page_mask, scale)
    assert tp.allclose(got, ref, atol=1e-5, rtol=1e-5)
    assert float(got[5].abs().max().item()) == 0.0


@pytest.mark.parametrize("device", DEVICES)
def test_mhc_residual_sinkhorn_and_autograd(device: str) -> None:
    tp.manual_seed(7)
    streams = tp.randn((2, 5, 4, 16), device=device, dtype=tp.float32, requires_grad=True)
    branch = tp.randn((2, 5, 16), device=device, dtype=tp.float32, requires_grad=True)
    h_res = tp.randn((4, 4), device=device, dtype=tp.float32, requires_grad=True)
    h_post = tp.randn((4,), device=device, dtype=tp.float32, requires_grad=True)

    out = mhc_residual(streams, branch, h_res, h_post, sinkhorn_iters=10)
    assert out.shape == streams.shape
    loss = out.pow(2).mean()
    loss.backward()

    for t in (streams, branch, h_res, h_post):
        assert t.grad is not None
        assert bool(tp.isfinite(t.grad).all().item())

    # Verify Sinkhorn-Knopp doubly stochastic property directly via helper.
    from tensorplay.ops.mega import _sinkhorn_knopp

    ds = _sinkhorn_knopp(h_res.detach(), iters=20)
    assert tp.allclose(ds.sum(dim=-1), tp.ones((4,), device=device), atol=1e-4)
    assert tp.allclose(ds.sum(dim=-2), tp.ones((4,), device=device), atol=1e-4)


@pytest.mark.parametrize("device", DEVICES)
def test_swiftgmm_tiling_cache_and_grouped_mm(device: str) -> None:
    cache = grouped_mm_tiling_cache()
    cache.clear()

    # Decode-regime (tiny avg tokens/expert -> gemv)
    p_decode = cache.select_plan("npu", num_experts=16, total_tokens=8, k_dim=64, n_dim=128, dtype=tp.bfloat16)
    assert p_decode["mode"] == "gemv"
    p_decode_hit = cache.select_plan("npu", num_experts=16, total_tokens=8, k_dim=64, n_dim=128, dtype=tp.bfloat16)
    assert p_decode_hit == p_decode
    assert cache.stats()["hits"] >= 1

    # Prefill/train regime (large avg tokens/expert -> gemm)
    p_prefill = cache.select_plan("npu", num_experts=8, total_tokens=256, k_dim=64, n_dim=128, dtype=tp.bfloat16)
    assert p_prefill["mode"] == "gemm"

    # Numerical check with empty experts interspersed
    tp.manual_seed(11)
    x = tp.randn((5, 16), device=device, dtype=tp.float32)
    w = tp.randn((4, 16, 24), device=device, dtype=tp.float32)
    offs = tp.tensor([2, 2, 5, 5], dtype=tp.int32, device=device)  # experts 1 and 3 are empty
    got = grouped_mm(x, w, offs)
    ref = tp.cat([x[0:2] @ w[0], x[2:5] @ w[2]], dim=0)
    assert tp.allclose(got, ref, atol=1e-5, rtol=1e-5)


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("label_smoothing", [0.0, 0.1])
@pytest.mark.parametrize("reduction", ["mean", "sum", "none"])
def test_chunked_fused_ce_exact_fwd_and_bwd(
    device: str, label_smoothing: float, reduction: str
) -> None:
    tp.manual_seed(19)
    n_rows, d_in, vocab = 12, 32, 197  # intentionally non-multiple of chunk_size=64
    h1 = tp.randn((n_rows, d_in), device=device, dtype=tp.float32, requires_grad=True)
    w1 = tp.randn((vocab, d_in), device=device, dtype=tp.float32, requires_grad=True)
    b1 = tp.randn((vocab,), device=device, dtype=tp.float32, requires_grad=True)
    h2 = h1.detach().clone().requires_grad_(True)
    w2 = w1.detach().clone().requires_grad_(True)
    b2 = b1.detach().clone().requires_grad_(True)

    target = tp.randint(0, vocab, (n_rows,), device=device, dtype=tp.int64)
    target[3] = -100
    target[9] = -100

    loss_chunked = fused_ce(
        h1,
        target,
        linear_weight=w1,
        linear_bias=b1,
        reduction=reduction,
        ignore_index=-100,
        label_smoothing=label_smoothing,
        vocab_chunk=64,
    )
    loss_ref = F.cross_entropy(
        F.linear(h2, w2, b2),
        target,
        reduction=reduction,
        ignore_index=-100,
        label_smoothing=label_smoothing,
    )
    assert tp.allclose(loss_chunked, loss_ref, atol=1e-4, rtol=1e-4)

    if reduction == "none":
        grad_in = tp.randn_like(loss_chunked)
        loss_chunked.backward(grad_in)
        loss_ref.backward(grad_in)
    else:
        loss_chunked.backward()
        loss_ref.backward()

    assert tp.allclose(h1.grad, h2.grad, atol=1e-4, rtol=1e-4)
    assert tp.allclose(w1.grad, w2.grad, atol=1e-4, rtol=1e-4)
    assert tp.allclose(b1.grad, b2.grad, atol=1e-4, rtol=1e-4)
