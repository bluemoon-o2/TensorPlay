"""Tests for Stax graph passes, pattern replacements, and operator lowerings."""

from __future__ import annotations

import warnings

import pytest

import tensorplay as tp
import tensorplay.nn as nn
import tensorplay.nn.functional as F

HAS_CUDA = tp.cuda.is_available()


class _OffsetNormModule(nn.Module):
    def __init__(self, dim: int) -> None:
        super().__init__()
        self.weight = nn.Parameter(tp.zeros(dim))

    def forward(self, x: tp.Tensor) -> tp.Tensor:
        inv = 1.0 / (x.square().mean(dim=-1, keepdim=True) + 1e-6).sqrt()
        return inv * (1.0 + self.weight)


def test_reciprocal_sqrt_pattern_with_recorded_metadata():
    """Post-grad reciprocal-sqrt rewrite handles recorded tensor metadata."""
    device = "cuda" if HAS_CUDA else "cpu"
    tp.manual_seed(0)
    mod_eager = _OffsetNormModule(64).to(device)
    mod_comp = _OffsetNormModule(64).to(device)
    mod_comp.load_state_dict(mod_eager.state_dict())

    x_eager = tp.randn(2, 16, 64, device=device, requires_grad=True)
    x_comp = x_eager.detach().clone().requires_grad_(True)

    y_eager = mod_eager(x_eager)
    y_eager.sum().backward()

    compiled = tp.compile(mod_comp, mode="default")
    y_comp = compiled(x_comp)
    y_comp.sum().backward()

    assert tp.allclose(y_comp, y_eager, atol=1e-5, rtol=1e-5)
    assert tp.allclose(x_comp.grad, x_eager.grad, atol=1e-5, rtol=1e-5)
    assert tp.allclose(mod_comp.weight.grad, mod_eager.weight.grad, atol=1e-5, rtol=1e-5)


def test_constant_fold_uniform_value_skips_inline_tensor_slice():
    """Uniform-value constant folding does not crash on non-Node Tensor args."""
    device = "cuda" if HAS_CUDA else "cpu"
    tp.manual_seed(1)
    buf = tp.randn(512, device=device)

    class _SliceBufferFn(tp.autograd.Function):
        @staticmethod
        def forward(ctx, x):
            w = buf[:256].view(16, 16)
            return F.linear(x, w)

        @staticmethod
        def backward(ctx, grad_out):
            w = buf[:256].view(16, 16)
            return grad_out @ w

    x_eager = tp.randn(4, 16, device=device, requires_grad=True)
    x_comp = x_eager.detach().clone().requires_grad_(True)

    y_eager = _SliceBufferFn.apply(x_eager)
    y_eager.sum().backward()

    compiled = tp.compile(lambda t: _SliceBufferFn.apply(t), mode="default")
    y_comp = compiled(x_comp)
    y_comp.sum().backward()

    assert tp.allclose(y_comp, y_eager, atol=1e-5, rtol=1e-5)
    assert tp.allclose(x_comp.grad, x_eager.grad, atol=1e-5, rtol=1e-5)


def test_constant_pad_nd_backward_accepts_unboxed_view():
    """Padding backward handles inputs produced by squeeze/unsqueeze views."""
    device = "cuda" if HAS_CUDA else "cpu"
    tp.manual_seed(2)

    def fn(x: tp.Tensor) -> tp.Tensor:
        padded = F.pad(x, (0, 8))
        return padded.unsqueeze(1).squeeze(1) * 2.0

    x_eager = tp.randn(2, 4, 16, device=device, requires_grad=True)
    x_comp = x_eager.detach().clone().requires_grad_(True)

    y_eager = fn(x_eager)
    y_eager.sum().backward()

    compiled = tp.compile(fn, mode="default")
    y_comp = compiled(x_comp)
    y_comp.sum().backward()

    assert tp.allclose(y_comp, y_eager, atol=1e-5, rtol=1e-5)
    assert tp.allclose(x_comp.grad, x_eager.grad, atol=1e-5, rtol=1e-5)


def test_static_repeat_interleave_and_bounded_bincount_do_not_bail_out():
    """Integer repeat_interleave and bounded bincount stay statically sized."""
    device = "cuda" if HAS_CUDA else "cpu"
    tp.manual_seed(3)

    class _RoutingModule(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.proj = nn.Linear(8, 4, bias=False)

        def forward(self, x: tp.Tensor) -> tp.Tensor:
            rep = x.repeat_interleave(2, dim=1)
            logits = self.proj(rep)
            _, idx = tp.topk(logits, 2, dim=-1)
            flat = idx.reshape(-1)
            order = tp.argsort(flat)
            sorted_idx = flat.index_select(0, order)
            counts = tp.bincount(sorted_idx, minlength=4)
            return logits.sum(dim=-1) + counts.to(logits.dtype).sum()

    mod = _RoutingModule().to(device)
    x = tp.randn(2, 4, 8, device=device, requires_grad=True)
    compiled = tp.compile(mod, mode="default")

    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        out = compiled(x)
        out.sum().backward()

    bailouts = [
        str(w.message)
        for w in caught
        if "data-decided length" in str(w.message)
        or "Stax lowering failed" in str(w.message)
    ]
    assert not bailouts, f"unexpected compiler bailouts: {bailouts}"
    assert x.grad is not None and tp.isfinite(x.grad).all().item()


@pytest.mark.skipif(not HAS_CUDA, reason="CUDA required")
@pytest.mark.parametrize("dtype", [tp.float32, tp.bfloat16])
@pytest.mark.parametrize("mode", ["default", "reduce-overhead"])
def test_cuda_additive_masked_sdpa_joint_decomposition_accuracy(dtype, mode):
    """Joint-graph masked SDPA decomposition matches eager forward and backward."""
    tp.manual_seed(7)
    b, h, s, d = 4, 6, 64, 32
    q0 = tp.randn(b, h, s, d, device="cuda", dtype=dtype)
    k0 = tp.randn(b, h, s, d, device="cuda", dtype=dtype)
    v0 = tp.randn(b, h, s, d, device="cuda", dtype=dtype)
    idx = tp.arange(s, device="cuda")
    blk = idx // 16
    allowed = blk.unsqueeze(1) >= blk.unsqueeze(0)
    mask = tp.where(
        allowed,
        tp.zeros((s, s), device="cuda", dtype=dtype),
        tp.full((s, s), -1e4, device="cuda", dtype=dtype),
    ).unsqueeze(0).unsqueeze(0)
    grad_out = tp.randn(b, h, s, d, device="cuda", dtype=dtype)

    q_e = q0.clone().requires_grad_(True)
    k_e = k0.clone().requires_grad_(True)
    v_e = v0.clone().requires_grad_(True)
    o_e = F.scaled_dot_product_attention(q_e, k_e, v_e, attn_mask=mask, is_causal=False)
    o_e.backward(grad_out)

    q_c = q0.clone().requires_grad_(True)
    k_c = k0.clone().requires_grad_(True)
    v_c = v0.clone().requires_grad_(True)
    compiled = tp.compile(
        lambda q, k, v, m: F.scaled_dot_product_attention(
            q, k, v, attn_mask=m, is_causal=False
        ),
        mode=mode,
    )
    for _ in range(2):
        q_c.grad = k_c.grad = v_c.grad = None
        o_c = compiled(q_c, k_c, v_c, mask)
        o_c.backward(grad_out)

    atol = 2e-2 if dtype == tp.bfloat16 else 1e-4
    rtol = 2e-2 if dtype == tp.bfloat16 else 1e-4
    assert tp.allclose(o_c.float(), o_e.float(), atol=atol, rtol=rtol)
    assert tp.allclose(q_c.grad.float(), q_e.grad.float(), atol=atol, rtol=rtol)
    assert tp.allclose(k_c.grad.float(), k_e.grad.float(), atol=atol, rtol=rtol)
    assert tp.allclose(v_c.grad.float(), v_e.grad.float(), atol=atol, rtol=rtol)


@pytest.mark.skipif(not HAS_CUDA, reason="CUDA required")
def test_saved_low_precision_output_matches_eager_rounding():
    """Low-precision pointwise outputs saved alongside forward consumers round to storage dtype."""
    tp.manual_seed(11)
    a = tp.randn(8, 32, 128, device="cuda", dtype=tp.bfloat16)
    b = tp.randn(8, 32, 128, device="cuda", dtype=tp.bfloat16)
    s = tp.randn(128, device="cuda", dtype=tp.float32)

    def fn(x, y, scale):
        ab = x + y
        return ab, scale * ab

    ab_e, out_e = fn(a, b, s)
    ab_c, out_c = tp.compile(fn, mode="default")(a, b, s)
    assert tp.equal(ab_c, ab_e)
    assert (out_c - out_e).abs().max().item() == 0.0


@pytest.mark.skipif(not HAS_CUDA, reason="CUDA required")
def test_scaled_mm_add_before_pointwise_consumer_preserves_bf16_precision():
    """Scaled matmul add followed by a pointwise multiply stays fused with the pointwise epilogue."""
    tp.manual_seed(13)
    x = tp.randn(4, 16, 32, device="cuda", dtype=tp.bfloat16)
    w_base = tp.randn(64, 32, device="cuda", dtype=tp.bfloat16)
    w_a = tp.randn(8, 32, device="cuda", dtype=tp.bfloat16)
    w_b = tp.randn(64, 8, device="cuda", dtype=tp.bfloat16)
    scale = tp.randn(64, device="cuda", dtype=tp.float32, requires_grad=True)

    def fn(inp, wb, wa, w_out, sc):
        base = F.linear(inp, wb)
        delta = F.linear(F.linear(inp, wa), w_out) * 2.0
        return sc * (base + delta)

    scale_e = scale.detach().clone().requires_grad_(True)
    y_e = fn(x, w_base, w_a, w_b, scale_e)
    y_e.sum().backward()

    scale_c = scale.detach().clone().requires_grad_(True)
    y_c = tp.compile(fn, mode="default")(x, w_base, w_a, w_b, scale_c)
    y_c.sum().backward()

    assert tp.allclose(y_c, y_e, atol=1e-5, rtol=1e-5)
    assert tp.allclose(scale_c.grad, scale_e.grad, atol=1e-4, rtol=1e-4)


def test_min_cut_partitioner_saves_value_reshaped_for_backward_mm():
    """Forward values reshaped into a backward matmul are saved rather than recomputed."""
    from tensorplay.compiler._core.aot import partition_min_cut
    from tensorplay.graph import Graph, GraphModule

    g = Graph()
    x = g.placeholder("x")
    base = g.placeholder("base")
    scale = g.placeholder("scale")
    tangent = g.placeholder("tangent")

    x.meta["val"] = tp.empty((4, 16), dtype=tp.float32)
    base.meta["val"] = tp.empty((8, 4, 4), dtype=tp.float32)
    scale.meta["val"] = tp.empty((8, 4, 1), dtype=tp.float32)
    tangent.meta["val"] = tp.empty((4, 8), dtype=tp.float32)
    tangent.meta["is_backward"] = True

    scaled = g.call_function(tp.ops.tp.mul.Tensor, (base, scale))
    scaled.meta["val"] = tp.empty((8, 4, 4), dtype=tp.float32)
    weight = g.call_function(tp.ops.tp.reshape.default, (scaled, [8, 16]))
    weight.meta["val"] = tp.empty((8, 16), dtype=tp.float32)
    w_t = g.call_function(tp.ops.tp.transpose.default, (weight, 0, 1))
    w_t.meta["val"] = tp.empty((16, 8), dtype=tp.float32)
    out = g.call_function(tp.ops.tp.mm.default, (x, w_t))
    out.meta["val"] = tp.empty((4, 8), dtype=tp.float32)

    dx = g.call_function(tp.ops.tp.mm.default, (tangent, weight))
    dx.meta["val"] = tp.empty((4, 16), dtype=tp.float32)
    dx.meta["is_backward"] = True
    g.output((out, dx))

    _, bw_gm, *_ = partition_min_cut(GraphModule({}, g), num_fwd_outputs=1)
    bw_targets = [n.target for n in bw_gm.graph.nodes if n.op == "call_function"]
    assert tp.ops.tp.mul.Tensor not in bw_targets

