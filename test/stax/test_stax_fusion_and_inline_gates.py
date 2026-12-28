"""Tests for joint BatchNorm stats sharing, scaled addmm fusion, constant fill CSE,
symbolic mm lowering, bounded bincount extents, and inline control-flow gate verification.
"""

import copy
import warnings

import pytest
import tensorplay as tp
import tensorplay.nn as nn
import tensorplay.nn.functional as F
from tensorplay.compiler.backends.stax import config
from tensorplay.compiler.backends.stax.templates.mm_common import use_native_matmul


DEVICES = ["cpu"] + (["cuda"] if tp.cuda.is_available() else [])


@pytest.mark.skipif(not tp.cuda.is_available(), reason="requires CUDA")
def test_batch_norm_joint_stats_sharing_bf16_cuda():
    tp.manual_seed(0)
    norm = nn.BatchNorm2d(16).to("cuda")
    nn.init.uniform_(norm.weight, 0.5, 1.5)
    nn.init.uniform_(norm.bias, -0.5, 0.5)
    ref = copy.deepcopy(norm)

    x = (tp.randn(4, 16, 8, 8, device="cuda", dtype=tp.bfloat16) * 2.0).requires_grad_(True)
    x_ref = x.detach().clone().requires_grad_(True)
    grad = tp.randn(4, 16, 8, 8, device="cuda", dtype=tp.bfloat16)

    def fn(t):
        with tp.amp.autocast("cuda", dtype=tp.bfloat16):
            return norm(t)

    def ref_fn(t):
        with tp.amp.autocast("cuda", dtype=tp.bfloat16):
            return ref(t)

    compiled = tp.compile(fn, strict_native=True)
    out = compiled(x)
    want = ref_fn(x_ref)

    got_grads = tp.autograd.grad(out, (x, norm.weight, norm.bias), grad)
    ref_grads = tp.autograd.grad(want, (x_ref, ref.weight, ref.bias), grad)

    assert tp.allclose(out.float(), want.float(), atol=2e-2, rtol=2e-2)
    for g, r in zip(got_grads, ref_grads):
        assert tp.allclose(g.float(), r.float(), atol=5e-2, rtol=5e-2)
    assert tp.allclose(norm.running_mean, ref.running_mean, atol=1e-4, rtol=1e-4)
    assert tp.allclose(norm.running_var, ref.running_var, atol=1e-3, rtol=1e-3)


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("shape", [(16, 32), (4, 8, 32)])
def test_scaled_addmm_fusion_matches_eager(device, shape):
    tp.manual_seed(1)
    x = tp.randn(*shape, device=device, requires_grad=True)
    x_ref = x.detach().clone().requires_grad_(True)
    base = tp.randn(*shape[:-1], 24, device=device, requires_grad=True)
    base_ref = base.detach().clone().requires_grad_(True)
    w = tp.randn(24, 32, device=device, requires_grad=True)
    w_ref = w.detach().clone().requires_grad_(True)

    def fn(a, b, weight):
        return b + F.linear(a, weight) * 0.25

    seen = []

    def record(graph):
        seen.append([node.target for node in graph.nodes])

    with config.patch(post_grad_custom_post_pass=record):
        compiled = tp.compile(fn, strict_native=True)
        out = compiled(x, base, w)

    want = fn(x_ref, base_ref, w_ref)
    grad = tp.randn_like(out)
    got_g = tp.autograd.grad(out, (x, base, w), grad)
    ref_g = tp.autograd.grad(want, (x_ref, base_ref, w_ref), grad)

    if device == "cuda":
        assert any(tp.ops.tp.addmm.default in targets for targets in seen)
    assert tp.allclose(out, want, atol=1e-4, rtol=1e-4)
    for g, r in zip(got_g, ref_g):
        assert tp.allclose(g, r, atol=1e-4, rtol=1e-4)


@pytest.mark.parametrize("device", DEVICES)
def test_fill_scalar_to_full_and_cross_region_cse(device):
    tp.manual_seed(2)
    bn = nn.BatchNorm1d(8).to(device)
    bn_ref = copy.deepcopy(bn)

    def fn(x, norm):
        c1 = tp.empty((), device=x.device, dtype=x.dtype).fill_(0.5)
        y = norm(x + c1)
        c2 = tp.empty((), device=x.device, dtype=x.dtype).fill_(0.5)
        return y + c2

    seen = []

    def record(graph):
        seen.append([node.target for node in graph.nodes])

    x = tp.randn(8, 8, device=device, requires_grad=True)
    x_ref = x.detach().clone().requires_grad_(True)

    with config.patch(post_grad_custom_post_pass=record):
        compiled = tp.compile(lambda t: fn(t, bn), strict_native=True)
        out = compiled(x)

    want = fn(x_ref, bn_ref)
    assert tp.allclose(out, want, atol=1e-5, rtol=1e-5)
    # Forward graph should canonicalize both fill.Scalar calls into a single full.
    fwd_targets = seen[0]
    assert fwd_targets.count(tp.ops.tp.full.default) <= 1


@pytest.mark.skipif(not tp.cuda.is_available(), reason="requires CUDA")
def test_index_propagation_where_and_grid_sampler_3d():
    tp.manual_seed(3)
    vol = tp.randn(2, 4, 4, 4, 4, device="cuda", requires_grad=True)
    vol_ref = vol.detach().clone().requires_grad_(True)
    grid = (tp.rand(2, 2, 2, 2, 3, device="cuda") * 2.0 - 1.0).requires_grad_(True)
    grid_ref = grid.detach().clone().requires_grad_(True)
    table = tp.randn(16, 4, device="cuda", requires_grad=True)
    table_ref = table.detach().clone().requires_grad_(True)
    idx = tp.randint(0, 16, (8,), device="cuda", dtype=tp.int64)

    def fn(v, g, tbl, i):
        sampled = F.grid_sample(v, g, align_corners=True)
        gathered = tbl[i]
        return sampled.reshape(2, 4, -1).sum() + gathered.sum()

    with warnings.catch_warnings(record=True) as w_list:
        warnings.simplefilter("always")
        compiled = tp.compile(fn)
        out = compiled(vol, grid, table, idx)

    want = fn(vol_ref, grid_ref, table_ref, idx)
    got_g = tp.autograd.grad(out, (vol, grid, table))
    ref_g = tp.autograd.grad(want, (vol_ref, grid_ref, table_ref))

    fallback_warns = [str(w.message) for w in w_list if "falling back" in str(w.message)]
    assert not fallback_warns
    assert tp.allclose(out, want, atol=1e-4, rtol=1e-4)
    for g, r in zip(got_g, ref_g):
        assert tp.allclose(g, r, atol=1e-4, rtol=1e-4)


@pytest.mark.parametrize("device", DEVICES)
def test_bounded_bincount_static_extent(device):
    tp.manual_seed(4)
    x = tp.randn(32, 8, device=device, requires_grad=True)
    x_ref = x.detach().clone().requires_grad_(True)

    def fn(logits):
        probs = F.softmax(logits, dim=-1)
        _, topk_idx = tp.topk(probs, k=2, dim=-1)
        counts = tp.bincount(topk_idx.reshape(-1), minlength=8)
        f_i = counts.float() / float(logits.shape[0] * 2)
        p_i = probs.mean(dim=0)
        return (f_i * p_i).sum() * 8.0

    with warnings.catch_warnings(record=True) as w_list:
        warnings.simplefilter("always")
        compiled = tp.compile(fn)
        out = compiled(x)

    want = fn(x_ref)
    out.backward()
    want.backward()

    unresolved = [str(w.message) for w in w_list if "unresolved" in str(w.message).lower()]
    assert not unresolved
    assert tp.allclose(out, want, atol=1e-5, rtol=1e-5)
    assert tp.allclose(x.grad, x_ref.grad, atol=1e-5, rtol=1e-5)


@pytest.mark.parametrize("device", DEVICES)
def test_dynamic_mm_uses_tuned_lowering(device):
    import sympy

    class _FakeSymMat:
        def __init__(self, shape):
            self._shape = shape

        def get_size(self):
            return self._shape

    s0 = sympy.Symbol("s0", integer=True, positive=True)
    assert use_native_matmul(_FakeSymMat((s0, 64)), _FakeSymMat((64, 32))) is False
    assert use_native_matmul(_FakeSymMat((0, 64)), _FakeSymMat((64, 32))) is True

    tp.manual_seed(5)
    w = tp.randn(64, 32, device=device, requires_grad=True)
    w_ref = w.detach().clone().requires_grad_(True)
    compiled = tp.compile(lambda a, b: tp.mm(a, b), dynamic=True)

    for rows in (16, 24, 9):
        x = tp.randn(rows, 64, device=device, requires_grad=True)
        x_ref = x.detach().clone().requires_grad_(True)
        out = compiled(x, w)
        want = tp.mm(x_ref, w_ref)
        grad = tp.randn_like(out)
        gx, gw = tp.autograd.grad(out, (x, w), grad)
        gx_r, gw_r = tp.autograd.grad(want, (x_ref, w_ref), grad)
        assert tp.allclose(out, want, atol=1e-4, rtol=1e-4)
        assert tp.allclose(gx, gx_r, atol=1e-4, rtol=1e-4)
        assert tp.allclose(gw, gw_r, atol=1e-4, rtol=1e-4)


@pytest.mark.parametrize("device", DEVICES)
def test_inline_gate_verification_and_mismatch_fallback(device):
    tp.manual_seed(6)
    w0 = nn.Linear(8, 8).to(device)
    w1 = nn.Linear(8, 8).to(device)

    def routed(x, expert_ids):
        counts = tp.bincount(expert_ids, minlength=2)
        c_list = counts.tolist()
        out = tp.zeros_like(x)
        if c_list[0] > 0:
            out = out + w0(x)
        if c_list[1] > 0:
            out = out + w1(x)
        return out

    compiled = tp.compile(routed)

    x1 = tp.randn(4, 8, device=device, requires_grad=True)
    ids_both = tp.tensor([0, 1, 0, 1], device=device, dtype=tp.int64)
    y1 = compiled(x1, ids_both)
    assert tp.allclose(y1, routed(x1.detach(), ids_both), atol=1e-5, rtol=1e-5)

    # Same branch on new inputs should use inline gate verification.
    x2 = tp.randn(4, 8, device=device, requires_grad=True)
    y2 = compiled(x2, ids_both)
    assert tp.allclose(y2, routed(x2.detach(), ids_both), atol=1e-5, rtol=1e-5)

    # Flipping branch (expert 1 count == 0) must trigger mismatch fallback cleanly.
    x3 = tp.randn(4, 8, device=device, requires_grad=True)
    ids_only0 = tp.tensor([0, 0, 0, 0], device=device, dtype=tp.int64)
    y3 = compiled(x3, ids_only0)
    assert tp.allclose(y3, routed(x3.detach(), ids_only0), atol=1e-5, rtol=1e-5)
    y3.sum().backward()
    assert x3.grad is not None

    # Returning to the dominant branch must still match eager exactly.
    x4 = tp.randn(4, 8, device=device, requires_grad=True)
    y4 = compiled(x4, ids_both)
    assert tp.allclose(y4, routed(x4.detach(), ids_both), atol=1e-5, rtol=1e-5)
