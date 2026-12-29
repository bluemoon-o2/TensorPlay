"""Tests for dynamic shape propagation, autocast cache isolation, and backward buffer writes."""

from __future__ import annotations

import warnings

import pytest

import tensorplay as tp
import tensorplay.nn as nn


class _RmsNormRopeBlock(nn.Module):
    def __init__(self, vocab: int = 64, dim: int = 64, heads: int = 2) -> None:
        super().__init__()
        self.emb = nn.Embedding(vocab, dim)
        self.norm = nn.RMSNorm(dim)
        self.lin = nn.Linear(dim, dim, bias=False)
        self.heads = heads
        self.head_dim = dim // heads

    def forward(self, ids: tp.Tensor) -> tp.Tensor:
        x = self.emb(ids)
        b, t, _ = x.shape
        q = self.lin(self.norm(x)).reshape(b, t, self.heads, self.head_dim).transpose(1, 2)
        half = q.shape[-1] // 2
        return q[..., :half] + q[..., half:]


class _DataDependentFallbackModule(nn.Module):
    def __init__(self, dim: int = 32) -> None:
        super().__init__()
        self.lin = nn.Linear(dim, dim, bias=False)

    def forward(self, x: tp.Tensor, mask: tp.Tensor) -> tp.Tensor:
        selected = x[mask]
        y = self.lin(selected)
        count = y.shape[0]
        return y[:count]


class _BufferMutatingFn(tp.autograd.Function):
    @staticmethod
    def forward(ctx, x: tp.Tensor, w: tp.Tensor, buf_x: tp.Tensor, buf_dy: tp.Tensor) -> tp.Tensor:
        x2 = x.reshape(-1, x.shape[-1])
        buf_x.copy_(x2.detach().float().abs().amax().reshape(1))
        ctx.save_for_backward(x2, w, buf_dy)
        ctx.orig_shape = tuple(x.shape)
        return (x2 @ w.t()).reshape(*ctx.orig_shape[:-1], w.shape[0])

    @staticmethod
    def backward(ctx, dy: tp.Tensor):
        x2, w, buf_dy = ctx.saved_tensors
        dy2 = dy.reshape(-1, dy.shape[-1])
        buf_dy.copy_(dy2.detach().float().abs().amax().reshape(1))
        dx = (dy2 @ w).reshape(ctx.orig_shape)
        dw = dy2.t() @ x2
        return dx, dw, None, None


class _BufferMutatingModule(nn.Module):
    def __init__(self, dim: int = 32) -> None:
        super().__init__()
        self.w = nn.Parameter(tp.randn(dim, dim) * 0.05)
        self.register_buffer("buf_x", tp.ones(1))
        self.register_buffer("buf_dy", tp.ones(1))

    def forward(self, x: tp.Tensor) -> tp.Tensor:
        return _BufferMutatingFn.apply(x, self.w, self.buf_x, self.buf_dy)


@pytest.mark.skipif(not tp.cuda.is_available(), reason="CUDA required")
def test_dynamic_compile_rmsnorm_preserves_static_head_dim():
    model = _RmsNormRopeBlock().cuda()
    compiled = tp.compile(model, dynamic=True, mode="default")
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        for b, t in [(4, 16), (2, 24), (3, 12)]:
            model.zero_grad(set_to_none=True)
            ids = tp.randint(0, 64, (b, t), device="cuda", dtype=tp.int64)
            with tp.amp.autocast("cuda", dtype=tp.bfloat16, cache_enabled=True):
                out = compiled(ids)
            out.float().sum().backward()
            assert model.lin.weight.grad is not None
            assert float(model.lin.weight.grad.abs().max().item()) > 0.0
    data_warnings = [w for w in caught if "data-decided" in str(w.message)]
    assert data_warnings == []
    assert len(compiled._tensorplay_cache) == 1


@pytest.mark.skipif(not tp.cuda.is_available(), reason="CUDA required")
def test_compile_autocast_cache_isolation_on_fallback():
    model_cached = _DataDependentFallbackModule().cuda()
    model_uncached = _DataDependentFallbackModule().cuda()
    model_uncached.load_state_dict(model_cached.state_dict())

    compiled_cached = tp.compile(model_cached, dynamic=True, mode="default")
    compiled_uncached = tp.compile(model_uncached, dynamic=True, mode="default")

    x = tp.randn(8, 32, device="cuda")
    mask = tp.tensor([True, False, True, True, False, True, False, True], device="cuda")

    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        xc = x.clone().requires_grad_(True)
        with tp.amp.autocast("cuda", dtype=tp.bfloat16, cache_enabled=True):
            yc = compiled_cached(xc, mask)
        yc.float().sum().backward()

        xu = x.clone().requires_grad_(True)
        with tp.amp.autocast("cuda", dtype=tp.bfloat16, cache_enabled=False):
            yu = compiled_uncached(xu, mask)
        yu.float().sum().backward()

    assert model_cached.lin.weight.grad is not None
    assert model_uncached.lin.weight.grad is not None
    assert (model_cached.lin.weight.grad - model_uncached.lin.weight.grad).abs().max().item() < 1e-4


@pytest.mark.parametrize("device", ["cpu", "cuda"])
def test_aot_backward_buffer_mutation(device: str):
    if device == "cuda" and not tp.cuda.is_available():
        pytest.skip("CUDA required")
    modes = ("default", "reduce-overhead") if device == "cuda" else ("default",)
    for mode in modes:
        eager = _BufferMutatingModule().to(device)
        comp_mod = _BufferMutatingModule().to(device)
        comp_mod.load_state_dict(eager.state_dict())
        compiled = tp.compile(comp_mod, mode=mode)
        for step in range(3):
            x = tp.randn(2, 8, 32, device=device) * (step + 1.5)
            xe = x.clone().requires_grad_(True)
            xc = x.clone().requires_grad_(True)
            eager.zero_grad(set_to_none=True)
            comp_mod.zero_grad(set_to_none=True)

            ye = eager(xe)
            (ye * (step + 1.0)).sum().backward()

            yc = compiled(xc)
            (yc * (step + 1.0)).sum().backward()

            assert (ye - yc).abs().max().item() < 1e-4
            assert (xe.grad - xc.grad).abs().max().item() < 1e-4
            assert (eager.w.grad - comp_mod.w.grad).abs().max().item() < 1e-4
            assert (eager.buf_x - comp_mod.buf_x).abs().max().item() < 1e-5
            assert (eager.buf_dy - comp_mod.buf_dy).abs().max().item() < 1e-5


@pytest.mark.skipif(not tp.cuda.is_available(), reason="CUDA required")
def test_cudagraph_stages_drifting_input_with_detached_buffer_mutations() -> None:
    """reduce-overhead CUDAGraph stays live when inputs drift and buffers mutate."""
    from tensorplay.compiler.backends.cudagraphs import CudagraphsBackend

    tp.manual_seed(21)
    net = _BufferMutatingModule().to("cuda")
    compiled = tp.compile(net, mode="reduce-overhead")
    before = set(CudagraphsBackend._callables)

    for step in range(6):
        x = tp.randn(2, 8, 32, device="cuda", requires_grad=True)
        y = compiled(x)
        (y * y).sum().backward()
        net.zero_grad(set_to_none=True)

    new_callables = [c for c in CudagraphsBackend._callables if c not in before]
    assert new_callables, "expected reduce-overhead to create CUDAGraph callables"
    assert all(c._state == "live" for c in new_callables), (
        f"expected live CUDAGraph state, got {[c._state for c in new_callables]}"
    )
    assert all(c._drifts == 0 for c in new_callables)


@pytest.mark.skipif(not tp.cuda.is_available(), reason="CUDA required")
def test_dynamic_matmul_lowers_to_mm_without_recompilation() -> None:
    """Linear backward matmul under dynamic=True lowers cleanly across varying (B, T)."""

    class _LinearNet(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.fc1 = nn.Linear(32, 48, bias=False)
            self.fc2 = nn.Linear(48, 16, bias=False)

        def forward(self, x: tp.Tensor) -> tp.Tensor:
            return self.fc2(tp.nn.functional.silu(self.fc1(x)))

    tp.manual_seed(23)
    eager = _LinearNet().to("cuda")
    comp_mod = _LinearNet().to("cuda")
    comp_mod.load_state_dict({k: v.detach().clone() for k, v in eager.state_dict().items()})
    compiled = tp.compile(comp_mod, dynamic=True)

    for bsz, seq in ((2, 16), (3, 24), (1, 40), (4, 12)):
        xe = tp.randn(bsz, seq, 32, device="cuda", requires_grad=True)
        xc = xe.detach().clone().requires_grad_(True)
        eager.zero_grad(set_to_none=True)
        comp_mod.zero_grad(set_to_none=True)
        ye = eager(xe)
        ye.sum().backward()
        yc = compiled(xc)
        yc.sum().backward()
        assert float((ye - yc).abs().max().item()) < 1e-4
        assert float((xe.grad - xc.grad).abs().max().item()) < 1e-4
        assert float((eager.fc1.weight.grad - comp_mod.fc1.weight.grad).abs().max().item()) < 1e-4
        assert float((eager.fc2.weight.grad - comp_mod.fc2.weight.grad).abs().max().item()) < 1e-4


@pytest.mark.skipif(not tp.cuda.is_available(), reason="CUDA required")
def test_nvfp4_and_fp8kv_compile_without_graph_breaks() -> None:
    """nvfp4.gemv and fp8kv.attention trace as pure leaf ops with zero graph breaks."""
    from tensorplay import fp8kv, nvfp4

    class _QuantLeafMod(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            w = tp.randn(512, 512, device="cuda", dtype=tp.float32) * 0.02
            packed, scales, gscale = nvfp4.pack_weight(w)
            self.register_buffer("packed", packed)
            self.register_buffer("scales", scales)
            self.register_buffer("gscale", gscale)
            k = tp.randn(2, 1, 16, 128, device="cuda", dtype=tp.float32) * 0.1
            v = tp.randn(2, 1, 16, 128, device="cuda", dtype=tp.float32) * 0.1
            kq, ks = fp8kv.quantize(k)
            vq, vs = fp8kv.quantize(v)
            self.register_buffer("kq", kq)
            self.register_buffer("ks", ks)
            self.register_buffer("vq", vq)
            self.register_buffer("vs", vs)

        def forward(self, x: tp.Tensor) -> tp.Tensor:
            q = nvfp4.gemv(x, self.packed, self.scales, self.gscale).view(2, 4, 1, 128)
            attn = fp8kv.attention(q, self.kq, self.vq, self.ks, self.vs, scale=128.0 ** -0.5)
            return attn.view(2, 512)

    tp.manual_seed(29)
    mod = _QuantLeafMod().eval()
    x = tp.randn(2, 512, device="cuda", dtype=tp.bfloat16)
    with tp.no_grad():
        eager = mod(x)
        compiled = tp.compile(mod, fullgraph=True, mode="reduce-overhead")
        out = compiled(x)
        out2 = compiled(x)
    assert float((out - eager).abs().max().item()) < 1e-3
    assert float((out2 - eager).abs().max().item()) < 1e-3


@pytest.mark.skipif(not tp.cuda.is_available(), reason="CUDA required")
def test_silu_bf16_compiled_matches_eager() -> None:
    """Compiled BF16 silu uses float32 opmath and rounds back to BF16 identically to eager."""
    tp.manual_seed(31)
    x = tp.randn(16, 128, device="cuda", dtype=tp.bfloat16) * 2.5
    eager = tp.nn.functional.silu(x).float()
    compiled = tp.compile(lambda t: tp.nn.functional.silu(t).float())(x)
    assert float((compiled - eager).abs().max().item()) == 0.0


@pytest.mark.skipif(not tp.cuda.is_available(), reason="CUDA required")
def test_dynamic_add_matmul_and_shared_backward_symbols() -> None:
    """Dynamic backward reuses forward symbols and fuses 3D+2D add+matmul into addmm."""

    class _TwoBranchBlock(nn.Module):
        def __init__(self, dim: int = 64, hidden: int = 128) -> None:
            super().__init__()
            self.gate = nn.Linear(dim, hidden, bias=False)
            self.up = nn.Linear(dim, hidden, bias=False)
            self.down = nn.Linear(hidden, dim, bias=False)

        def forward(self, x: tp.Tensor) -> tp.Tensor:
            b, t, d = x.shape
            h = x.reshape(b, t, 2, d // 2).transpose(1, 2).transpose(1, 2).reshape(b, t, d)
            return x + self.down(tp.nn.functional.silu(self.gate(h)) * self.up(h))

    tp.manual_seed(37)
    eager = _TwoBranchBlock().to("cuda")
    comp_mod = _TwoBranchBlock().to("cuda")
    comp_mod.load_state_dict({k: v.detach().clone() for k, v in eager.state_dict().items()})
    compiled = tp.compile(comp_mod, dynamic=True)

    for bsz, seq in ((4, 32), (2, 48), (3, 24), (5, 40)):
        xe = tp.randn(bsz, seq, 64, device="cuda", requires_grad=True)
        xc = xe.detach().clone().requires_grad_(True)
        eager.zero_grad(set_to_none=True)
        comp_mod.zero_grad(set_to_none=True)
        ye = eager(xe)
        (ye * ye).sum().backward()
        yc = compiled(xc)
        (yc * yc).sum().backward()
        assert float((ye - yc).abs().max().item()) < 1e-4
        assert float((xe.grad - xc.grad).abs().max().item()) < 1e-4
        for (_, pe), (_, pc) in zip(eager.named_parameters(), comp_mod.named_parameters()):
            assert pc.grad is not None
            assert float((pe.grad - pc.grad).abs().max().item()) < 1e-4
    assert len(compiled._tensorplay_cache) == 1


@pytest.mark.skipif(not tp.cuda.is_available(), reason="CUDA required")
def test_fp8_scaled_mm_compile_saves_fp8_and_matches_eager() -> None:
    """Custom FP8 autograd linear compiles cleanly under reduce-overhead and matches eager."""

    class _FP8LinearFn(tp.autograd.Function):
        @staticmethod
        def forward(ctx, x, w, sx, sw, sdy, amax_x, amax_dy):
            in_shape = tuple(x.shape)
            x2 = x.reshape(-1, in_shape[-1]).float()
            wf = w.float()
            amax_x.copy_(x2.detach().abs().amax().reshape(1))
            xf8 = (x2 * (1.0 / sx)).clamp(-448.0, 448.0).to(tp.float8_e4m3fn)
            wf8 = (wf * (1.0 / sw)).clamp(-448.0, 448.0).to(tp.float8_e4m3fn)
            out = tp._scaled_mm(
                xf8, wf8.t(), scale_a=sx.squeeze(0), scale_b=sw.squeeze(0), out_dtype=x.dtype
            )
            ctx.save_for_backward(xf8, wf8, sx, sw, sdy, amax_dy)
            ctx.in_shape = in_shape
            ctx.x_dtype = x.dtype
            ctx.w_dtype = w.dtype
            return out.reshape(*in_shape[:-1], w.shape[0])

        @staticmethod
        def backward(ctx, dy):
            xf8, wf8, sx, sw, sdy, amax_dy = ctx.saved_tensors
            dy2 = dy.reshape(-1, dy.shape[-1]).float()
            amax_dy.copy_(dy2.detach().abs().amax().reshape(1))
            dyf8 = (dy2 * (1.0 / sdy)).clamp(-57344.0, 57344.0).to(tp.float8_e5m2)
            dx = tp._scaled_mm(
                dyf8,
                wf8.t().contiguous().t(),
                scale_a=sdy.squeeze(0),
                scale_b=sw.squeeze(0),
                out_dtype=ctx.x_dtype,
            )
            dw = tp._scaled_mm(
                dyf8.t().contiguous(),
                xf8.t().contiguous().t(),
                scale_a=sdy.squeeze(0),
                scale_b=sx.squeeze(0),
                out_dtype=ctx.w_dtype,
            )
            return dx.reshape(ctx.in_shape), dw, None, None, None, None, None

    class _FP8Mod(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.w = nn.Parameter(tp.randn(64, 64) * 0.05)
            self.register_buffer("sx", tp.full((1,), 2.0 / 448.0))
            self.register_buffer("sw", tp.full((1,), 0.5 / 448.0))
            self.register_buffer("sdy", tp.full((1,), 0.5 / 57344.0))
            self.register_buffer("amax_x", tp.ones(1))
            self.register_buffer("amax_dy", tp.ones(1))

        def forward(self, x: tp.Tensor) -> tp.Tensor:
            return _FP8LinearFn.apply(
                x, self.w, self.sx, self.sw, self.sdy, self.amax_x, self.amax_dy
            )

    tp.manual_seed(41)
    eager = _FP8Mod().to("cuda")
    comp_mod = _FP8Mod().to("cuda")
    comp_mod.load_state_dict({k: v.detach().clone() for k, v in eager.state_dict().items()})
    compiled = tp.compile(comp_mod, mode="reduce-overhead")

    for step in range(4):
        xe = (tp.randn(2, 16, 64, device="cuda") * (1.0 + 0.1 * step)).requires_grad_(True)
        xc = xe.detach().clone().requires_grad_(True)
        eager.zero_grad(set_to_none=True)
        comp_mod.zero_grad(set_to_none=True)
        ye = eager(xe)
        (ye * ye).sum().backward()
        yc = compiled(xc)
        (yc * yc).sum().backward()
        assert float((ye - yc).abs().max().item()) < 5e-3
        assert float((xe.grad - xc.grad).abs().max().item()) < 5e-3
        assert float((eager.w.grad - comp_mod.w.grad).abs().max().item()) < 5e-3
        assert float((eager.amax_x - comp_mod.amax_x).abs().max().item()) < 1e-5
        assert float((eager.amax_dy - comp_mod.amax_dy).abs().max().item()) < 1e-5


@pytest.mark.skipif(not tp.cuda.is_available(), reason="CUDA required")
def test_fp8_e4m3fn_triton_quantize_bit_exact() -> None:
    """Compiled FP8 E4M3FN conversion matches eager bit-for-bit on special and random values."""
    tp.manual_seed(43)
    specials = tp.tensor(
        [
            0.0,
            -0.0,
            1e-6,
            1.953125e-3,
            1.5e-2,
            0.015625,
            0.125,
            1.0,
            -1.0,
            1.0625,
            1.1875,
            448.0,
            -448.0,
            449.0,
            500.0,
            -1e10,
            float("inf"),
            float("-inf"),
            float("nan"),
        ],
        device="cuda",
        dtype=tp.float32,
    )
    rand = tp.randn(16384, device="cuda", dtype=tp.float32) * 100.0
    subn = tp.randn(8192, device="cuda", dtype=tp.float32) * 0.02
    x = tp.cat([specials, rand, subn])

    eager_q = x.to(tp.float8_e4m3fn)
    comp_q = tp.compile(lambda t: t.to(tp.float8_e4m3fn))(x)
    assert int((eager_q.view(tp.uint8) != comp_q.view(tp.uint8)).sum().item()) == 0

    eager_bf16 = eager_q.to(tp.bfloat16)
    comp_bf16 = tp.compile(lambda t: t.to(tp.float8_e4m3fn).to(tp.bfloat16))(x)
    finite = ~tp.isnan(eager_bf16)
    assert float((eager_bf16[finite] - comp_bf16[finite]).abs().max().item()) == 0.0


@pytest.mark.skipif(not tp.cuda.is_available(), reason="CUDA required")
def test_cutedsl_rmsnorm_bwd_tall_narrow_matches_eager() -> None:
    """Tall narrow RMSNorm/AddRMSNorm backward matches eager FP32 reference."""
    from tensorplay.compiler.backends.stax.codegen.cutedsl.kernels.rmsnorm import (
        add_rmsnorm_bwd,
        rmsnorm_bwd,
    )

    tp.manual_seed(47)
    x = tp.randn(4096, 256, device="cuda", dtype=tp.float32)
    w = tp.randn(256, device="cuda", dtype=tp.float32)
    dout = tp.randn(4096, 256, device="cuda", dtype=tp.float32)
    dres = tp.randn(4096, 256, device="cuda", dtype=tp.float32)

    rstd = tp.rsqrt((x * x).mean(dim=-1) + 1e-6)
    x_e = x.detach().clone().requires_grad_(True)
    w_e = w.detach().clone().requires_grad_(True)
    y_e = x_e * tp.rsqrt((x_e * x_e).mean(dim=-1, keepdim=True) + 1e-6) * w_e
    (y_e * dout).sum().backward()

    dx, dw = rmsnorm_bwd(x, w, dout, rstd)
    dx_add, dw_add = add_rmsnorm_bwd(x, w, dout, dres, rstd)
    assert float((dx - x_e.grad).abs().max().item()) < 2e-4
    assert float((dw - w_e.grad).abs().max().item()) < 2e-3
    assert float((dx_add - (x_e.grad + dres)).abs().max().item()) < 2e-4
    assert float((dw_add - w_e.grad).abs().max().item()) < 2e-3


@pytest.mark.skipif(not tp.cuda.is_available(), reason="CUDA required")
def test_dynamic_fp32_gqa_sdpa_upgrades_to_lse_and_matches_eager() -> None:
    """Dynamic CUDA FP32 GQA SDPA compiles without recompilation and matches eager."""

    class _GQAAttn(nn.Module):
        def forward(self, q: tp.Tensor, k: tp.Tensor, v: tp.Tensor) -> tp.Tensor:
            return tp.nn.functional.scaled_dot_product_attention(
                q, k, v, is_causal=True, enable_gqa=True
            )

    tp.manual_seed(53)
    mod = _GQAAttn().to("cuda")
    compiled = tp.compile(mod, dynamic=True)
    for bsz, seq in ((2, 48), (4, 96), (3, 64), (4, 128)):
        q = tp.randn(bsz, 6, seq, 32, device="cuda", requires_grad=True)
        k = tp.randn(bsz, 2, seq, 32, device="cuda", requires_grad=True)
        v = tp.randn(bsz, 2, seq, 32, device="cuda", requires_grad=True)
        go = tp.randn(bsz, 6, seq, 32, device="cuda")

        qe = q.detach().clone().requires_grad_(True)
        ke = k.detach().clone().requires_grad_(True)
        ve = v.detach().clone().requires_grad_(True)
        ye = mod(qe, ke, ve)
        ye.backward(go)

        yc = compiled(q, k, v)
        yc.backward(go)
        assert float((ye - yc).abs().max().item()) < 1e-5
        assert float((qe.grad - q.grad).abs().max().item()) < 1e-5
        assert float((ke.grad - k.grad).abs().max().item()) < 1e-5
        assert float((ve.grad - v.grad).abs().max().item()) < 1e-5
    assert len(compiled._tensorplay_cache) == 1


@pytest.mark.skipif(not tp.cuda.is_available(), reason="CUDA required")
@pytest.mark.parametrize("padding_idx", [None, 0])
def test_dynamic_embedding_dense_backward_onehot_matches_eager(padding_idx) -> None:
    """Dynamic-shape small-vocab embedding backward matches eager with and without padding_idx."""
    tp.manual_seed(59)
    eager = nn.Embedding(256, 64, padding_idx=padding_idx).to("cuda")
    comp_mod = nn.Embedding(256, 64, padding_idx=padding_idx).to("cuda")
    comp_mod.load_state_dict({k: v.detach().clone() for k, v in eager.state_dict().items()})
    compiled = tp.compile(comp_mod, dynamic=True)

    for bsz, seq in ((2, 32), (4, 64), (3, 48)):
        idx = tp.randint(0, 256, (bsz, seq), device="cuda", dtype=tp.int64)
        go = tp.randn(bsz, seq, 64, device="cuda")
        eager.zero_grad(set_to_none=True)
        comp_mod.zero_grad(set_to_none=True)
        ye = eager(idx)
        ye.backward(go)
        yc = compiled(idx)
        yc.backward(go)
        assert float((ye - yc).abs().max().item()) < 1e-6
        assert float((eager.weight.grad - comp_mod.weight.grad).abs().max().item()) < 1e-4
    assert len(compiled._tensorplay_cache) == 1


@pytest.mark.skipif(not tp.cuda.is_available(), reason="CUDA required")
@pytest.mark.parametrize("use_bf16", [False, True])
def test_dynamic_qkv_projection_sdpa_zero_recompilation(use_bf16: bool) -> None:
    """Dynamic-shape sequence-major QKV -> SDPA -> O keeps one compiled entry and matches eager."""

    class _ProjAttn(nn.Module):
        def __init__(self, d_model: int = 256, n_heads: int = 4, n_kv_heads: int = 2) -> None:
            super().__init__()
            self.n_heads = n_heads
            self.n_kv_heads = n_kv_heads
            self.head_dim = d_model // n_heads
            kv_dim = n_kv_heads * self.head_dim
            self.qkv = nn.Linear(d_model, d_model + 2 * kv_dim, bias=False)
            self.o_proj = nn.Linear(d_model, d_model, bias=False)
            self.d_model = d_model
            self.kv_dim = kv_dim

        def forward(self, x: tp.Tensor) -> tp.Tensor:
            bsz, seq, _ = x.shape
            qkv = self.qkv(x)
            q = qkv[..., : self.d_model].reshape(bsz, seq, self.n_heads, self.head_dim).transpose(1, 2)
            k = (
                qkv[..., self.d_model : self.d_model + self.kv_dim]
                .reshape(bsz, seq, self.n_kv_heads, self.head_dim)
                .transpose(1, 2)
            )
            v = (
                qkv[..., self.d_model + self.kv_dim :]
                .reshape(bsz, seq, self.n_kv_heads, self.head_dim)
                .transpose(1, 2)
            )
            attn = tp.nn.functional.scaled_dot_product_attention(
                q, k, v, is_causal=True, enable_gqa=True
            )
            return self.o_proj(attn.transpose(1, 2).reshape(bsz, seq, self.d_model))

    tp.manual_seed(61)
    eager = _ProjAttn().to("cuda")
    comp_mod = _ProjAttn().to("cuda")
    comp_mod.load_state_dict({k: v.detach().clone() for k, v in eager.state_dict().items()})
    compiled = tp.compile(comp_mod, dynamic=True)

    for bsz, seq in ((2, 48), (4, 96), (3, 64), (4, 128)):
        xe = tp.randn(bsz, seq, 256, device="cuda", requires_grad=True)
        xc = xe.detach().clone().requires_grad_(True)
        go = tp.randn(bsz, seq, 256, device="cuda")

        eager.zero_grad(set_to_none=True)
        comp_mod.zero_grad(set_to_none=True)
        with tp.amp.autocast("cuda", dtype=tp.bfloat16, enabled=use_bf16):
            ye = eager(xe)
            yc = compiled(xc)
        ye.float().backward(go)
        yc.float().backward(go)

        y_cos = float(
            tp.nn.functional.cosine_similarity(
                ye.detach().float().reshape(1, -1),
                yc.detach().float().reshape(1, -1),
            ).item()
        )
        assert y_cos > 0.999, f"use_bf16={use_bf16} shape={(bsz, seq)} y_cos={y_cos}"
        if not use_bf16:
            assert float((ye - yc).abs().max().item()) < 2e-4
        for (name, pe), (_, pc) in zip(eager.named_parameters(), comp_mod.named_parameters()):
            g_cos = float(
                tp.nn.functional.cosine_similarity(
                    pe.grad.detach().float().reshape(1, -1),
                    pc.grad.detach().float().reshape(1, -1),
                ).item()
            )
            assert g_cos > 0.999, f"use_bf16={use_bf16} shape={(bsz, seq)} {name} g_cos={g_cos}"
        xg_cos = float(
            tp.nn.functional.cosine_similarity(
                xe.grad.detach().float().reshape(1, -1),
                xc.grad.detach().float().reshape(1, -1),
            ).item()
        )
        assert xg_cos > 0.999, f"use_bf16={use_bf16} shape={(bsz, seq)} x_grad cos={xg_cos}"

    assert len(compiled._tensorplay_cache) == 1
