import pytest

import tensorplay as tp
import tensorplay.nn as nn


requires_cuda = pytest.mark.skipif(
    not tp.cuda.is_available(), reason="cuda not available"
)


class _ResidualRmsNormBlock(nn.Module):
    def __init__(self, dim: int = 192) -> None:
        super().__init__()
        self.norm1 = nn.RMSNorm(dim, eps=1e-6)
        self.proj1 = nn.Linear(dim, dim, bias=False)
        self.norm2 = nn.RMSNorm(dim, eps=1e-6)
        self.proj2 = nn.Linear(dim, dim, bias=False)

    def forward(self, x):
        h = x + self.proj1(self.norm1(x))
        y = h + self.proj2(self.norm2(h))
        return tp.softmax(y, dim=-1)


@requires_cuda
@pytest.mark.parametrize("trees", [False, True])
def test_reduce_overhead_captures_cutedsl_kernels_on_side_stream(trees):
    from tensorplay.compiler.backends.stax import config as stax_config

    prev = stax_config.triton.cudagraph_trees
    stax_config.triton.cudagraph_trees = trees
    try:
        tp.manual_seed(7)
        eager = _ResidualRmsNormBlock(192).cuda()
        compiled_mod = _ResidualRmsNormBlock(192).cuda()
        compiled_mod.load_state_dict(eager.state_dict())
        compiled = tp.compile(compiled_mod, mode="reduce-overhead")

        for step in range(3):
            xe = tp.randn(8, 32, 192, device="cuda", requires_grad=True)
            xc = xe.detach().clone().requires_grad_(True)
            eager.zero_grad(set_to_none=True)
            compiled_mod.zero_grad(set_to_none=True)

            ye = eager(xe)
            yc = compiled(xc)
            assert not tp.isnan(yc).any().item(), f"step {step} forward NaN"
            assert (ye - yc).abs().max().item() < 1e-5, f"step {step} forward mismatch"

            ye.sum().backward()
            yc.sum().backward()
            assert not tp.isnan(xc.grad).any().item(), f"step {step} input grad NaN"
            assert (xe.grad - xc.grad).abs().max().item() < 1e-4
            for (name, pe), (_, pc) in zip(
                eager.named_parameters(), compiled_mod.named_parameters()
            ):
                assert pc.grad is not None, name
                assert (pe.grad - pc.grad).abs().max().item() < 1e-4, name
    finally:
        stax_config.triton.cudagraph_trees = prev


@requires_cuda
@pytest.mark.parametrize("mode", ["default", "reduce-overhead"])
def test_repeated_index_backward_does_not_alias_mutated_zero_buffers(mode):
    tp.manual_seed(0)
    src = tp.randint(0, 256, (1600,), device="cuda", dtype=tp.int64)
    dst = tp.randint(0, 256, (1600,), device="cuda", dtype=tp.int64)

    def fn(p, s, d):
        return ((p[s] - p[d]) ** 2).sum()

    pe = tp.randn(256, 3, device="cuda", requires_grad=True)
    pc = pe.detach().clone().requires_grad_(True)

    fn(pe, src, dst).backward()
    compiled = tp.compile(fn, mode=mode)
    compiled(pc, src, dst).backward()

    assert tp.allclose(pc.grad, pe.grad, atol=1e-4, rtol=1e-4)


@requires_cuda
def test_post_grad_cse_preserves_distinct_mutated_full_buffers():
    tp.manual_seed(1)
    idx1 = tp.randint(0, 64, (200,), device="cuda", dtype=tp.int64)
    idx2 = tp.randint(0, 64, (200,), device="cuda", dtype=tp.int64)
    v1 = tp.randn(200, 4, device="cuda")
    v2 = tp.randn(200, 4, device="cuda")

    def fn(a, b, i1, i2):
        z1 = tp.zeros(64, 4, device=a.device, dtype=a.dtype)
        z2 = tp.zeros(64, 4, device=a.device, dtype=a.dtype)
        z1.index_add_(0, i1, a)
        z2.index_add_(0, i2, b)
        return z1 * 3.0 + z2

    eager = fn(v1, v2, idx1, idx2)
    compiled = tp.compile(fn, mode="default")(v1, v2, idx1, idx2)
    assert tp.allclose(compiled, eager, atol=1e-5, rtol=1e-5)


class _SplitSliceLinear(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.l1 = nn.Linear(192, 192, bias=False)
        self.l2 = nn.Linear(192, 128, bias=False)

    def forward(self, x):
        o = x.transpose(1, 2).contiguous().view(16, 65, -1)
        return self.l1(o[:, :48, :]), self.l2(o[:, 48:, :])


@requires_cuda
@pytest.mark.parametrize("mode", ["default", "reduce-overhead"])
def test_saved_contiguous_output_preserves_strides_for_backward_view(mode):
    tp.manual_seed(3)
    eager = _SplitSliceLinear().cuda()
    compiled_mod = _SplitSliceLinear().cuda()
    compiled_mod.load_state_dict(eager.state_dict())
    compiled = tp.compile(compiled_mod, mode=mode)

    xe = tp.randn(16, 4, 65, 48, device="cuda", requires_grad=True)
    xc = xe.detach().clone().requires_grad_(True)

    o1e, o2e = eager(xe)
    (o1e.sum() + o2e.sum()).backward()

    o1c, o2c = compiled(xc)
    (o1c.sum() + o2c.sum()).backward()

    assert tp.allclose(o1c, o1e, atol=1e-5, rtol=1e-5)
    assert tp.allclose(o2c, o2e, atol=1e-5, rtol=1e-5)
    assert tp.allclose(xc.grad, xe.grad, atol=1e-4, rtol=1e-4)
    for (_, pe), (_, pc) in zip(
        eager.named_parameters(), compiled_mod.named_parameters()
    ):
        assert tp.allclose(pc.grad, pe.grad, atol=1e-4, rtol=1e-4)


@requires_cuda
def test_group_norm_bf16_autocast_matches_eager_fp32_output_and_grads():
    tp.manual_seed(11)
    eager = nn.GroupNorm(8, 32).cuda()
    compiled_mod = nn.GroupNorm(8, 32).cuda()
    compiled_mod.load_state_dict(eager.state_dict())
    compiled = tp.compile(compiled_mod, mode="reduce-overhead")

    xe = tp.randn(2, 32, 4, 8, 8, device="cuda", dtype=tp.bfloat16, requires_grad=True)
    xc = xe.detach().clone().requires_grad_(True)
    with tp.amp.autocast("cuda", dtype=tp.bfloat16):
        ye = eager(xe)
        yc = compiled(xc)
    assert yc.dtype == ye.dtype == tp.float32
    assert (ye - yc).abs().max().item() < 1e-4
    ye.pow(2).mean().backward()
    yc.pow(2).mean().backward()
    assert (xe.grad.float() - xc.grad.float()).abs().max().item() < 5e-3
    assert (eager.weight.grad - compiled_mod.weight.grad).abs().max().item() < 5e-3
    assert (eager.bias.grad - compiled_mod.bias.grad).abs().max().item() < 5e-3


@requires_cuda
@pytest.mark.parametrize("with_weight,dim", [(False, 192), (True, 32), (True, 192)])
def test_narrow_and_unweighted_rms_norm_lowering_matches_eager(with_weight, dim):
    tp.manual_seed(13)
    eager = nn.RMSNorm(dim, eps=1e-6, elementwise_affine=with_weight).cuda()
    compiled_mod = nn.RMSNorm(dim, eps=1e-6, elementwise_affine=with_weight).cuda()
    if with_weight:
        compiled_mod.load_state_dict(eager.state_dict())
    compiled = tp.compile(compiled_mod, mode="reduce-overhead")

    xe = tp.randn(4, 16, 6, dim, device="cuda", dtype=tp.bfloat16, requires_grad=True)
    xc = xe.detach().clone().requires_grad_(True)
    ye = eager(xe)
    yc = compiled(xc)
    assert (ye.float() - yc.float()).abs().max().item() < 2e-2
    ye.float().pow(2).mean().backward()
    yc.float().pow(2).mean().backward()
    assert (xe.grad.float() - xc.grad.float()).abs().max().item() < 2e-2
    if with_weight:
        assert (eager.weight.grad.float() - compiled_mod.weight.grad.float()).abs().max().item() < 5e-2


@requires_cuda
def test_small_cuda_pointwise_horizontal_fusion_batches_independent_casts(monkeypatch):
    tp.manual_seed(19)
    from tensorplay.compiler.backends.stax import graph_artifact_cache, metrics

    monkeypatch.setattr(graph_artifact_cache, "lookup", lambda _key: None)

    def cast_many(x0, x1, x2, x3, x4, x5, x6, x7):
        return (
            x0.to(tp.bfloat16),
            x1.to(tp.bfloat16),
            x2.to(tp.bfloat16),
            x3.to(tp.bfloat16),
            x4.to(tp.bfloat16),
            x5.to(tp.bfloat16),
            x6.to(tp.bfloat16),
            x7.to(tp.bfloat16),
        )

    inputs = tuple(tp.randn(192, 192, device="cuda", dtype=tp.float32) for _ in range(8))
    eager_out = cast_many(*inputs)

    metrics.reset()
    compiled = tp.compile(cast_many, mode="default")
    compiled_out = compiled(*inputs)

    for eo, co in zip(eager_out, compiled_out):
        assert co.dtype == tp.bfloat16
        assert (eo - co).abs().max().item() == 0.0

    # All 8 independent same-shape small casts should horizontally fuse into
    # a single Triton kernel rather than 8 separate launches.
    assert metrics.generated_kernel_count == 1, (
        f"expected 8 independent small casts to fuse into 1 kernel, "
        f"got {metrics.generated_kernel_count}"
    )


@requires_cuda
def test_padded_conv3d_backward_lowering_matches_eager():
    tp.manual_seed(17)

    class _CausalConv3dBlock(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.conv = nn.Conv3d(4, 8, kernel_size=3, bias=True)

        def forward(self, x):
            return self.conv(tp.nn.functional.pad(x, (1, 1, 1, 1, 2, 0)))

    eager = _CausalConv3dBlock().cuda()
    compiled_mod = _CausalConv3dBlock().cuda()
    compiled_mod.load_state_dict(eager.state_dict())
    compiled = tp.compile(compiled_mod, mode="reduce-overhead")

    xe = tp.randn(2, 4, 4, 8, 8, device="cuda", requires_grad=True)
    xc = xe.detach().clone().requires_grad_(True)
    ye = eager(xe)
    yc = compiled(xc)
    assert (ye - yc).abs().max().item() < 1e-4
    ye.pow(2).mean().backward()
    yc.pow(2).mean().backward()
    assert (xe.grad - xc.grad).abs().max().item() < 1e-4
    assert (eager.conv.bias.grad - compiled_mod.conv.bias.grad).abs().max().item() < 1e-4
    assert (eager.conv.weight.grad - compiled_mod.conv.weight.grad).abs().max().item() < 1e-4

