# Copyright 2026 TensorPlay Authors
# SPDX-License-Identifier: Apache-2.0
"""Tests for spatial domain parallelism, fused physics attention, and geometry search."""

from __future__ import annotations

import pytest
import tensorplay as tp
import tensorplay.nn.functional as F
from tensorplay.nn.parallel import (
    domain_parallel_reduce_slices,
    gather_domain,
    halo_exchange,
    local_domain_bounds,
    shard_domain,
)


def _reference_slice_aggregate(features, slice_logits, *, temperature=1.0, eps=1e-5, point_mask=None):
    w = tp.softmax(slice_logits.float() / float(temperature), dim=-1)
    if point_mask is not None:
        w = w * point_mask.float().unsqueeze(1).unsqueeze(-1)
    num = tp.matmul(w.transpose(-2, -1), features.float())
    den = w.sum(dim=-2).unsqueeze(-1)
    return (num / (den + eps)).to(features.dtype), den


def test_local_domain_bounds_and_single_rank_shard_gather():
    assert local_domain_bounds(None, 1003) == (0, 1003)
    x = tp.randn((2, 17, 5), requires_grad=True)
    xs = shard_domain(x, dim=1)
    xg = gather_domain(xs, dim=1, global_size=17)
    assert xg.shape == (2, 17, 5)
    loss = (xg * xg).sum()
    loss.backward()
    assert x.grad is not None
    assert tp.allclose(x.grad, 2.0 * x)


@pytest.mark.parametrize("pad_mode", ["zero", "periodic", "replicate"])
def test_halo_exchange_forward_and_backward(pad_mode: str):
    x = tp.randn((2, 3, 8, 6), requires_grad=True)
    y = halo_exchange(x, halo_width=2, dim=2, pad_mode=pad_mode)
    assert y.shape == (2, 3, 12, 6)
    if pad_mode == "zero":
        assert float(y[:, :, :2, :].abs().max().item()) == 0.0
        assert float(y[:, :, -2:, :].abs().max().item()) == 0.0
    elif pad_mode == "periodic":
        assert tp.allclose(y[:, :, :2, :], x[:, :, -2:, :])
        assert tp.allclose(y[:, :, -2:, :], x[:, :, :2, :])
    elif pad_mode == "replicate":
        assert tp.allclose(y[:, :, 0, :], x[:, :, 0, :])
        assert tp.allclose(y[:, :, -1, :], x[:, :, -1, :])

    # Verify backward accumulates halo gradients back onto interior cells.
    weights = tp.randn(y.shape)
    (y * weights).sum().backward()
    assert x.grad is not None
    expected_interior = weights[:, :, 2:10, :].clone()
    if pad_mode == "periodic":
        expected_interior[:, :, -2:, :] = expected_interior[:, :, -2:, :] + weights[:, :, :2, :]
        expected_interior[:, :, :2, :] = expected_interior[:, :, :2, :] + weights[:, :, -2:, :]
    elif pad_mode == "replicate":
        expected_interior[:, :, :1, :] = expected_interior[:, :, :1, :] + weights[:, :, :2, :].sum(dim=2, keepdim=True)
        expected_interior[:, :, -1:, :] = expected_interior[:, :, -1:, :] + weights[:, :, -2:, :].sum(dim=2, keepdim=True)
    assert tp.allclose(x.grad, expected_interior, atol=1e-5, rtol=1e-5)


def test_domain_parallel_reduce_slices_fp32_promotion():
    num = tp.randn((2, 4, 16, 8), dtype=tp.float32, requires_grad=True)
    den = tp.rand((2, 4, 16, 1), dtype=tp.float32, requires_grad=True)
    g_num, g_den = domain_parallel_reduce_slices(num, den, group=None, fp32_reduce=True)
    assert g_num.dtype == tp.float32
    assert g_den.dtype == tp.float32
    (g_num.sum() + g_den.sum()).backward()
    assert num.grad is not None and den.grad is not None


def test_physics_attention_cpu_and_higher_order_grad():
    tp.manual_seed(7)
    b, h, n, m, d = 2, 4, 33, 12, 16
    feats = tp.randn((b, h, n, d), requires_grad=True)
    logits = tp.randn((b, h, n, m), requires_grad=True)
    mask = tp.ones((b, n))
    mask[0, -5:] = 0.0
    qw = tp.randn((d, d), requires_grad=True) * 0.1
    kw = tp.randn((d, d), requires_grad=True) * 0.1
    vw = tp.randn((d, d), requires_grad=True) * 0.1

    out = F.physics_attention(
        feats,
        logits,
        qw,
        kw,
        vw,
        temperature=0.8,
        point_mask=mask,
    )
    assert out.shape == (b, h, n, d)
    # Padded points must output exact zero.
    assert float(out[0, :, -5:, :].abs().max().item()) == 0.0

    # Higher-order derivative check (PINN / PDE residual compatibility).
    g1 = tp.autograd.grad(out.sum(), feats, create_graph=True)[0]
    g2 = tp.autograd.grad((g1 * g1).sum(), logits)[0]
    assert g2.shape == logits.shape
    assert tp.isfinite(g2).all().item()


@pytest.mark.skipif(not tp.cuda.is_available(), reason="CUDA required for native CUDA path")
@pytest.mark.parametrize("dtype", [tp.float32, tp.bfloat16])
def test_physics_slice_aggregate_native_cuda_matches_reference(dtype):
    tp.manual_seed(42)
    b, h, n, m, d = 2, 4, 257, 32, 32
    feats = tp.randn((b, h, n, d), device="cuda", dtype=dtype, requires_grad=True)
    logits = tp.randn((b, h, n, m), device="cuda", dtype=dtype, requires_grad=True)
    mask = tp.ones((b, n), device="cuda", dtype=tp.float32)
    mask[1, 200:] = 0.0

    feats_ref = feats.detach().clone().requires_grad_(True)
    logits_ref = logits.detach().clone().requires_grad_(True)

    tok_fused, den_fused = F.physics_slice_aggregate(
        feats, logits, temperature=0.75, eps=1e-5, point_mask=mask, fp32_reduce=True
    )
    tok_ref, den_ref = _reference_slice_aggregate(
        feats_ref, logits_ref, temperature=0.75, eps=1e-5, point_mask=mask
    )

    atol = 1e-4 if dtype == tp.float32 else 2e-2
    assert tp.allclose(tok_fused.float(), tok_ref.float(), atol=atol, rtol=1e-3)
    assert tp.allclose(den_fused.float(), den_ref.float(), atol=1e-4, rtol=1e-3)

    g_tok = tp.randn(tok_fused.shape, device="cuda", dtype=tp.float32)
    g_den = tp.randn(den_fused.shape, device="cuda", dtype=tp.float32)
    ((tok_fused.float() * g_tok).sum() + (den_fused.float() * g_den).sum()).backward()
    ((tok_ref.float() * g_tok).sum() + (den_ref.float() * g_den).sum()).backward()

    grad_atol = 1e-3 if dtype == tp.float32 else 5e-2
    assert tp.allclose(feats.grad.float(), feats_ref.grad.float(), atol=grad_atol, rtol=2e-2)
    assert tp.allclose(logits.grad.float(), logits_ref.grad.float(), atol=grad_atol, rtol=2e-2)


def test_knn_and_radius_search_exactness():
    tp.manual_seed(11)
    q = tp.randn((2, 45, 3))
    s = tp.randn((2, 60, 3))

    dists, idx = F.knn_search(q, s, k=5, chunk_size=16)
    assert dists.shape == (2, 45, 5)
    assert idx.shape == (2, 45, 5)

    # Brute-force check against pairwise Euclidean distance.
    diff = q.unsqueeze(2) - s.unsqueeze(1)
    full_d = (diff * diff).sum(dim=-1).sqrt()
    ref_d, ref_i = tp.topk(full_d, k=5, dim=-1, largest=False, sorted=True)
    assert tp.allclose(dists, ref_d, atol=1e-5, rtol=1e-5)
    assert (idx == ref_i).all().item()

    r_dists, r_idx, valid = F.radius_search(q, s, radius=1.2, max_neighbors=8, chunk_size=16)
    assert r_dists.shape == (2, 45, 8)
    assert r_idx.shape == (2, 45, 8)
    assert valid.shape == (2, 45, 8)
    # Every valid entry must satisfy dist <= radius and non-negative index.
    if valid.any().item():
        assert (r_dists[valid] <= 1.2 + 1e-5).all().item()
        assert (r_idx[valid] >= 0).all().item()
    if (~valid).any().item():
        assert (r_idx[~valid] == -1).all().item()


@pytest.mark.parametrize(
    "device,dtype",
    [
        ("cpu", tp.float32),
        ("cpu", tp.float64),
        pytest.param(
            "cuda",
            tp.float32,
            marks=pytest.mark.skipif(not tp.cuda.is_available(), reason="CUDA required"),
        ),
        pytest.param(
            "cuda",
            tp.bfloat16,
            marks=pytest.mark.skipif(not tp.cuda.is_available(), reason="CUDA required"),
        ),
    ],
)
def test_native_fused_cross_entropy_matches_reference(device: str, dtype):
    from tensorplay.nn._fused_ce import fused_cross_entropy

    tp.manual_seed(17)
    rows, vocab = 32, 127
    logits_base = tp.randn((rows, vocab), device=device, dtype=dtype)
    target = tp.randint(0, vocab, (rows,), device=device, dtype=tp.int64)
    target[3] = -100
    target[11] = -100

    logits_fused = logits_base.clone().requires_grad_(True)
    logits_ref = logits_base.clone().requires_grad_(True)

    loss_fused = fused_cross_entropy(logits_fused, target, ignore_index=-100, reduction="mean")
    loss_ref = F.cross_entropy(logits_ref.float(), target, ignore_index=-100, reduction="mean")

    atol = 1e-4 if dtype in (tp.float32, tp.float64) else 2e-2
    assert tp.allclose(loss_fused.float(), loss_ref.float(), atol=atol, rtol=1e-3)

    loss_fused.backward()
    loss_ref.backward()
    grad_atol = 1e-4 if dtype in (tp.float32, tp.float64) else 5e-2
    assert tp.allclose(logits_fused.grad.float(), logits_ref.grad.float(), atol=grad_atol, rtol=2e-2)
    # Ignored rows must have exact zero gradients.
    assert float(logits_fused.grad[3].abs().max().item()) == 0.0
    assert float(logits_fused.grad[11].abs().max().item()) == 0.0


@pytest.mark.skipif(not tp.cuda.is_available(), reason="CUDA required")
def test_native_knn_cuda_matches_cpu():
    tp.manual_seed(23)
    q_cpu = tp.randn((2, 64, 3), dtype=tp.float32)
    s_cpu = tp.randn((2, 96, 3), dtype=tp.float32)
    d_cpu, i_cpu = F.knn_search(q_cpu, s_cpu, k=8)
    d_gpu, i_gpu = F.knn_search(q_cpu.to("cuda"), s_cpu.to("cuda"), k=8)
    assert tp.allclose(d_gpu.to("cpu"), d_cpu, atol=1e-5, rtol=1e-5)
    assert (i_gpu.to("cpu") == i_cpu).all().item()
