"""Tests for Stax compiler view lowering, Triton/CuTeDSL kernels, metadata propagation, and fast launch."""

from __future__ import annotations

import copy
import logging
import warnings

import pytest
import tensorplay as tp
import tensorplay.nn as nn
import tensorplay.nn.functional as F


CUDA_AVAILABLE = tp.cuda.is_available()
requires_cuda = pytest.mark.skipif(not CUDA_AVAILABLE, reason="CUDA required")


def _cosine_similarity(a: tp.Tensor, b: tp.Tensor) -> float:
    af = a.detach().float().reshape(-1)
    bf = b.detach().float().reshape(-1)
    denom = float(af.norm().item()) * float(bf.norm().item())
    if denom == 0.0:
        return 1.0 if float((af - bf).abs().max().item()) == 0.0 else 0.0
    return float((af * bf).sum().item()) / denom


@requires_cuda
def test_upsample_nearest_compile_exact_and_conv():
    """Nearest upsampling view must not collapse to flat contiguous indexing."""
    x = tp.arange(16, dtype=tp.float32, device="cuda").reshape(1, 1, 4, 4)
    compiled = tp.compile(lambda z: F.interpolate(z, scale_factor=2.0, mode="nearest"))
    ref = F.interpolate(x, scale_factor=2.0, mode="nearest")
    out = compiled(x)
    assert float((ref - out).abs().max().item()) == 0.0

    # Upsample directly feeding conv2d (realizes GenericView via Triton kernel).
    conv = tp.nn.Conv2d(4, 4, 3, padding=1).cuda()
    x2 = tp.randn(2, 4, 8, 8, device="cuda", requires_grad=True)

    def up_conv(z):
        return conv(F.interpolate(z, scale_factor=2.0, mode="nearest"))

    c_up_conv = tp.compile(up_conv)
    y_ref = up_conv(x2)
    y_c = c_up_conv(x2)
    assert float((y_ref - y_c).abs().max().item()) < 1e-4
    y_c.sum().backward()
    assert x2.grad is not None and not tp.isnan(x2.grad).any().item()


@requires_cuda
def test_pad_mm_unaligned_bmm_and_mm():
    """pad_mm pass must materialize real/fake tensors and trace constant_pad_nd cleanly."""
    from tensorplay.compiler.backends.stax import config as stax_config

    prev = stax_config.force_shape_pad
    stax_config.force_shape_pad = True
    try:
        a = tp.randn(8, 1, 10, device="cuda", requires_grad=True)
        b = tp.randn(8, 10, 256, device="cuda", requires_grad=True)
        c_bmm = tp.compile(lambda m1, m2: tp.bmm(m1, m2))
        out = c_bmm(a, b)
        ref = tp.bmm(a, b)
        assert float((out - ref).abs().max().item()) < 1e-4
        out.sum().backward()
        assert a.grad is not None and b.grad is not None

        m1 = tp.randn(10, 10, device="cuda", requires_grad=True)
        m2 = tp.randn(10, 10, device="cuda", requires_grad=True)
        c_mm = tp.compile(lambda x1, x2: tp.mm(x1, x2))
        out_mm = c_mm(m1, m2)
        assert float((out_mm - tp.mm(m1, m2)).abs().max().item()) < 1e-4
        out_mm.sum().backward()
        assert m1.grad is not None and m2.grad is not None
    finally:
        stax_config.force_shape_pad = prev


@requires_cuda
def test_4d_batched_matmul_lowers_without_fallback():
    """4D batched matmul must keep batch dimensions in forward order without lowering fallback."""
    q = tp.randn(2, 6, 17, 64, device="cuda", requires_grad=True)
    k = tp.randn(2, 6, 17, 64, device="cuda", requires_grad=True)
    v = tp.randn(2, 6, 17, 64, device="cuda", requires_grad=True)

    def fn(q_, k_, v_):
        return tp.matmul(tp.matmul(q_, k_.transpose(-2, -1)), v_)

    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        compiled = tp.compile(fn)
        y = compiled(q, k, v)
        ref = fn(q, k, v)
        assert float((y - ref).abs().max().item()) < 1e-4
        y.sum().backward()

    fallbacks = [str(w.message) for w in caught if "Stax lowering failed" in str(w.message)]
    assert not fallbacks, f"Unexpected Stax fallback warnings: {fallbacks}"


def test_device_info_rtx_3090_and_tflops(caplog):
    """Device table must include RTX 3090/3090 Ti/4090/A6000 and avoid roofline warnings."""
    from tensorplay.compiler.backends.stax.analysis.device_info import lookup_device_info
    from tensorplay.compiler.backends.stax.utils import get_device_tflops, get_gpu_dram_gbps

    for name in (
        "NVIDIA GeForce RTX 3090",
        "GeForce RTX 3090",
        "NVIDIA GeForce RTX 3090 Ti",
        "NVIDIA GeForce RTX 4090",
        "NVIDIA RTX A6000",
    ):
        info = lookup_device_info(name)
        assert info is not None, f"Missing device_info entry for {name}"
        assert info.dram_bw_gbs > 500.0
        assert info.tops[tp.float32] > 20.0
        assert info.tops[tp.bfloat16] > 80.0

    if CUDA_AVAILABLE:
        dev_name = tp.cuda.get_device_name(0)
        if "3090" in dev_name or "4090" in dev_name or "A6000" in dev_name:
            with caplog.at_level(logging.WARNING):
                fp32_tflops = get_device_tflops(tp.float32)
                bf16_tflops = get_device_tflops(tp.bfloat16)
                bw = get_gpu_dram_gbps()
            assert fp32_tflops > 20.0
            assert bf16_tflops > 80.0
            assert bw > 500.0
            assert not any("not found" in r.message.lower() for r in caplog.records)


@requires_cuda
@pytest.mark.parametrize("is_causal", [False, True])
@pytest.mark.parametrize("hq,hkv", [(4, 4), (8, 4)])
def test_fp32_sdpa_joint_decomp_causal_and_gqa(is_causal, hq, hkv):
    """CUDA FP32 SDPA joint decomposition must match eager fwd/bwd for MHA and GQA."""
    tp.manual_seed(123)
    B, L, D = 2, 32, 32
    q_e = tp.randn(B, hq, L, D, device="cuda", dtype=tp.float32, requires_grad=True)
    k_e = tp.randn(B, hkv, L, D, device="cuda", dtype=tp.float32, requires_grad=True)
    v_e = tp.randn(B, hkv, L, D, device="cuda", dtype=tp.float32, requires_grad=True)
    q_c = q_e.detach().clone().requires_grad_(True)
    k_c = k_e.detach().clone().requires_grad_(True)
    v_c = v_e.detach().clone().requires_grad_(True)
    g = tp.randn(B, hq, L, D, device="cuda", dtype=tp.float32)

    enable_gqa = hq != hkv

    def fn(q, k, v):
        return F.scaled_dot_product_attention(
            q, k, v, attn_mask=None, dropout_p=0.0, is_causal=is_causal, enable_gqa=enable_gqa
        )

    out_e = fn(q_e, k_e, v_e)
    out_e.backward(g)

    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        compiled = tp.compile(fn)
        out_c = compiled(q_c, k_c, v_c)
        out_c.backward(g)

    fallbacks = [str(w.message) for w in caught if "Stax lowering failed" in str(w.message)]
    assert not fallbacks, f"Unexpected Stax fallback warnings: {fallbacks}"
    assert float((out_e - out_c).abs().max().item()) < 1e-5
    assert float((q_e.grad - q_c.grad).abs().max().item()) < 1e-5
    assert float((k_e.grad - k_c.grad).abs().max().item()) < 1e-5
    assert float((v_e.grad - v_c.grad).abs().max().item()) < 1e-5


@requires_cuda
@pytest.mark.parametrize("narrow_dtype", [tp.bfloat16, tp.float16])
def test_cutedsl_add_rms_norm_mixed_and_out_dtype(narrow_dtype):
    """CuTeDSL rmsnorm/add_rmsnorm must support mixed residual dtypes and narrowed output dtypes."""
    from tensorplay.compiler.backends.stax.op_lowerings import _row_kernels_loadable

    if not _row_kernels_loadable():
        pytest.skip("CuTeDSL row kernels not available")

    from tensorplay.compiler.backends.stax.codegen.cutedsl.kernels.rmsnorm import (
        add_rmsnorm_fwd,
        rmsnorm_fwd,
    )

    tp.manual_seed(7)
    rows, n = 64, 256
    eps = 1e-6
    a = tp.randn(rows, n, device="cuda", dtype=tp.float32)
    b = tp.randn(rows, n, device="cuda", dtype=narrow_dtype)
    w = tp.randn(n, device="cuda", dtype=tp.float32)

    res_ref = a + b.float()
    rstd_ref = tp.rsqrt((res_ref * res_ref).mean(dim=-1) + eps)
    out_ref = (res_ref * rstd_ref.unsqueeze(-1) * w).to(narrow_dtype)

    res, out, rstd = add_rmsnorm_fwd(a, b, w, eps=eps, out_dtype=narrow_dtype)
    assert res.dtype == tp.float32
    assert out.dtype == narrow_dtype
    assert rstd.dtype == tp.float32
    assert float((res - res_ref).abs().max().item()) < 1e-5
    assert float((rstd - rstd_ref).abs().max().item()) < 1e-5
    tol = 2e-2 if narrow_dtype == tp.bfloat16 else 5e-3
    assert float((out.float() - out_ref.float()).abs().max().item()) < tol

    out2, rstd2 = rmsnorm_fwd(res_ref, w, eps=eps, out_dtype=narrow_dtype)
    assert out2.dtype == narrow_dtype
    assert float((rstd2 - rstd_ref).abs().max().item()) < 1e-5
    assert float((out2.float() - out_ref.float()).abs().max().item()) < tol


@requires_cuda
def test_joint_cse_and_fused_amp_rmsnorm_block():
    """Joint CSE + fused residual RMSNorm output cast + canonicalized linear work cleanly under BF16 AMP."""
    tp.manual_seed(11)

    class MiniBlock(nn.Module):
        def __init__(self, d=128):
            super().__init__()
            self.norm1 = nn.RMSNorm(d, eps=1e-6)
            self.q = nn.Linear(d, d, bias=False)
            self.k = nn.Linear(d, d // 2, bias=False)
            self.v = nn.Linear(d, d // 2, bias=False)
            self.o = nn.Linear(d, d, bias=True)
            self.norm2 = nn.RMSNorm(d, eps=1e-6)
            self.fc = nn.Linear(d, d, bias=False)

        def forward(self, x):
            h = self.norm1(x)
            q = self.q(h).view(x.shape[0], x.shape[1], 4, 32).transpose(1, 2)
            k = self.k(h).view(x.shape[0], x.shape[1], 2, 32).transpose(1, 2)
            v = self.v(h).view(x.shape[0], x.shape[1], 2, 32).transpose(1, 2)
            attn = F.scaled_dot_product_attention(q, k, v, is_causal=True, enable_gqa=True)
            attn = attn.transpose(1, 2).reshape(x.shape[0], x.shape[1], -1)
            x = x + self.o(attn)
            x = x + self.fc(self.norm2(x))
            return x

    m_e = MiniBlock().cuda()
    m_c = MiniBlock().cuda()
    m_c.load_state_dict(m_e.state_dict())

    x_e = tp.randn(4, 32, 128, device="cuda", dtype=tp.float32, requires_grad=True)
    x_c = x_e.detach().clone().requires_grad_(True)

    with tp.amp.autocast("cuda", dtype=tp.bfloat16):
        y_e = m_e(x_e)
    y_e.mean().backward()

    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        compiled = tp.compile(m_c)
        with tp.amp.autocast("cuda", dtype=tp.bfloat16):
            y_c = compiled(x_c)
        y_c.mean().backward()

    fallbacks = [str(w.message) for w in caught if "Stax lowering failed" in str(w.message)]
    assert not fallbacks, f"Unexpected Stax fallback warnings: {fallbacks}"
    assert float((y_e.float() - y_c.float()).abs().max().item()) < 5e-2
    assert float((x_e.grad - x_c.grad).abs().max().item()) < 1e-2
    for (ne, pe), (nc, pc) in zip(m_e.named_parameters(), m_c.named_parameters()):
        assert pe.grad is not None and pc.grad is not None, f"Missing grad for {ne}"
        assert float((pe.grad - pc.grad).abs().max().item()) < 2e-2


def test_assert_size_stride_cached_check():
    """Cached metadata check in runtime_utils must validate shape and stride accurately."""
    from tensorplay.compiler.backends.stax.runtime.runtime_utils import assert_size_stride

    t = tp.empty((4, 8), dtype=tp.float32)
    assert_size_stride(t, (4, 8), (8, 1), "test_ok")
    with pytest.raises(AssertionError):
        assert_size_stride(t, (8, 4), (4, 1), "test_bad_shape")
    with pytest.raises(AssertionError):
        assert_size_stride(t, (4, 8), (1, 4), "test_bad_stride")


@requires_cuda
def test_stax_triton_argsort_and_sort_native():
    x = tp.randn(64, 8, device="cuda")
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        got_arg = tp.compile(lambda z: tp.argsort(z, dim=-1))(x)
        got_vals, got_idx = tp.compile(lambda z: tp.sort(z, dim=-1))(x)
    messages = [str(w.message) for w in caught]
    assert not any(
        "Stax lowering failed" in msg or "_tl_constexpr" in msg for msg in messages
    ), messages
    assert tp.equal(got_arg, tp.argsort(x, dim=-1))
    exp_vals, exp_idx = tp.sort(x, dim=-1)
    assert tp.allclose(got_vals, exp_vals)
    assert tp.equal(got_idx, exp_idx)


def test_proxy_real_imag_propagates_metadata_into_rmsnorm():
    class ComplexNorm(nn.Module):
        def __init__(self):
            super().__init__()
            self.norm = nn.RMSNorm(16)

        def forward(self, x):
            z = tp.complex(x, x * 2.0)
            return self.norm(z.real + z.imag)

    dev = "cuda" if CUDA_AVAILABLE else "cpu"
    m = ComplexNorm().to(dev)
    x = tp.randn(2, 8, 16, device=dev, requires_grad=True)
    ref = m(x)
    out = tp.compile(m)(x)
    assert tp.allclose(ref, out, atol=1e-5)
    out.sum().backward()
    assert x.grad is not None and m.norm.weight.grad is not None


def test_post_grad_and_joint_graph_preserve_fake_tensor_meta():
    """Graph pass metadata helpers preserve fake-tensor registration and device."""
    from tensorplay._higher_order_ops._hop_base import is_fake_tensor, stand_in_device
    from tensorplay._subclasses.fake_tensor import FakeTensorMode
    from tensorplay.compiler.backends.stax.graph_passes.joint_graph import (
        _make_tensor_meta,
    )
    from tensorplay.compiler.backends.stax.graph_passes.post_grad import (
        _meta_with_shape,
    )
    from tensorplay.compiler.backends.stax.graph_passes.pad_mm import check_device

    target_dev = tp.device("cuda:0") if CUDA_AVAILABLE else tp.device("cpu")
    mode = FakeTensorMode(target_dev)
    real = tp.randn(2, 4, 8, dtype=tp.float32)
    fake = mode.from_tensor(real)
    assert is_fake_tensor(fake)
    assert stand_in_device(fake) == target_dev

    reshaped = _meta_with_shape(fake, (8, 8))
    assert reshaped.is_meta
    assert is_fake_tensor(reshaped)
    assert stand_in_device(reshaped) == target_dev
    assert tuple(reshaped.shape) == (8, 8)

    cloned_meta = _make_tensor_meta(fake, (4, 16))
    assert cloned_meta.is_meta
    assert is_fake_tensor(cloned_meta)
    assert stand_in_device(cloned_meta) == target_dev
    assert tuple(cloned_meta.shape) == (4, 16)

    assert check_device(reshaped, cloned_meta) is (target_dev.type == "cuda")


@requires_cuda
def test_stax_fast_launcher_and_linear_lowering():
    """Stax lowers 3D linear to mm and uses native fast launch with exact grads."""
    tp.manual_seed(123)

    class MiniConformerBlock(nn.Module):
        def __init__(self, d=64):
            super().__init__()
            self.ln1 = nn.LayerNorm(d)
            self.fc1 = nn.Linear(d, d * 2)
            self.fc2 = nn.Linear(d * 2, d)
            self.ln2 = nn.LayerNorm(d)
            self.attn = nn.MultiheadAttention(d, 4, batch_first=True)
            self.pw1 = nn.Conv1d(d, d * 2, 1)
            self.dw = nn.Conv1d(d, d, 3, padding=1, groups=d, bias=False)
            self.bn = nn.BatchNorm1d(d)
            self.pw2 = nn.Conv1d(d, d, 1)

        def forward(self, x):
            x = x + 0.5 * self.fc2(F.silu(self.fc1(self.ln1(x))))
            h = self.ln2(x)
            a, _ = self.attn(h, h, h, need_weights=False)
            x = x + a
            c = F.glu(self.pw1(x.transpose(1, 2)), dim=1)
            c = self.pw2(F.silu(self.bn(self.dw(c)))).transpose(1, 2)
            return x + c

    m_eager = MiniConformerBlock().to("cuda")
    m_comp = copy.deepcopy(m_eager)
    x1 = tp.randn(4, 12, 64, device="cuda", requires_grad=True)
    x2 = x1.detach().clone().requires_grad_(True)

    y_e = m_eager(x1)
    y_e.sum().backward()

    cm = tp.compile(m_comp)
    y_c = cm(x2)
    y_c.sum().backward()

    assert float((y_e - y_c).abs().max().item()) < 1e-4
    g1 = x1.grad.flatten()
    g2 = x2.grad.flatten()
    cos = float((g1 * g2).sum().item() / (g1.norm().item() * g2.norm().item() + 1e-12))
    assert cos >= 0.99999
    for (_, p1), (_, p2) in zip(m_eager.named_parameters(), m_comp.named_parameters()):
        if p1.grad is None or float(p1.grad.norm().item()) < 1e-6:
            continue
        assert p2.grad is not None
        a = p1.grad.flatten()
        b = p2.grad.flatten()
        pcos = float((a * b).sum().item() / (a.norm().item() * b.norm().item() + 1e-12))
        assert pcos >= 0.99999


@requires_cuda
@pytest.mark.parametrize("dtype", [tp.float32, tp.bfloat16])
def test_list_index_compile_cuda(dtype):
    tp.manual_seed(42)

    def fn(x, plane_xy, plane_xz):
        g_xy = x[..., [0, 1]].unsqueeze(0)
        g_xz = x[..., [0, 2]].unsqueeze(0)
        f_xy = F.grid_sample(plane_xy, g_xy, align_corners=True)
        f_xz = F.grid_sample(plane_xz, g_xz, align_corners=True)
        return (f_xy + f_xz).sum()

    x_base = tp.randn(4, 6, 3, device="cuda", dtype=dtype) * 0.5
    p_xy_base = tp.randn(1, 8, 16, 16, device="cuda", dtype=dtype)
    p_xz_base = tp.randn(1, 8, 16, 16, device="cuda", dtype=dtype)

    x_e = x_base.clone().requires_grad_(True)
    p_xy_e = p_xy_base.clone().requires_grad_(True)
    p_xz_e = p_xz_base.clone().requires_grad_(True)
    loss_e = fn(x_e, p_xy_e, p_xz_e)
    loss_e.backward()

    compiled = tp.compile(fn)
    loss_f32 = float(fn(x_base.float(), p_xy_base.float(), p_xz_base.float()).item())
    for _ in range(2):
        x_c = x_base.clone().requires_grad_(True)
        p_xy_c = p_xy_base.clone().requires_grad_(True)
        p_xz_c = p_xz_base.clone().requires_grad_(True)
        loss_c = compiled(x_c, p_xy_c, p_xz_c)
        loss_c.backward()

        # In BF16, 1 ULP around |2.15| is 0.015625; compiled accumulates the sum in FP32
        # (closer to FP32 reference) while eager sums in BF16 (~2 ULPs difference).
        tol = 1e-4 if dtype == tp.float32 else 5e-2
        assert abs(float(loss_e.item()) - float(loss_c.item())) < tol
        if dtype == tp.bfloat16:
            assert abs(float(loss_c.item()) - loss_f32) < 2e-2
        assert _cosine_similarity(x_e.grad, x_c.grad) > 0.9999
        assert _cosine_similarity(p_xy_e.grad, p_xy_c.grad) > 0.9999
        assert _cosine_similarity(p_xz_e.grad, p_xz_c.grad) > 0.9999


@requires_cuda
def test_list_index_exact_values_compile_cuda():
    def f(x):
        return x[..., [0, 2]]

    x = tp.arange(24, device="cuda", dtype=tp.float32).reshape(2, 4, 3)
    y_e = f(x)
    cf = tp.compile(f)
    for _ in range(3):
        y_c = cf(x)
        assert tuple(y_c.shape) == (2, 4, 2)
        assert float((y_e - y_c).abs().max().item()) == 0.0


@requires_cuda
def test_proxy_setitem_no_side_effect_replay_cuda():
    """Tensor slice assignment on a traced tensor stays inside the graph without action replay."""
    from tensorplay.graph.tracer import Tracer

    def fn(x):
        idx = tp.zeros((x.shape[0], 4), dtype=tp.int64, device=x.device)
        for i in range(4):
            idx[:, i] = (x.detach()[:, i] > 0).to(tp.int64)
        return tp.gather(x, 1, idx).sum()

    x = tp.randn(3, 4, device="cuda", requires_grad=True)
    ref = fn(x)
    ref.backward()
    ref_grad = x.grad.detach().clone()

    compiled = tp.compile(fn)
    for _ in range(2):
        xc = x.detach().clone().requires_grad_(True)
        yc = compiled(xc)
        yc.backward()

    calls = [0]
    orig_create = Tracer.create_proxy

    def _count(self, *a, **kw):
        calls[0] += 1
        return orig_create(self, *a, **kw)

    Tracer.create_proxy = _count
    try:
        xc = x.detach().clone().requires_grad_(True)
        yc = compiled(xc)
        yc.backward()
    finally:
        Tracer.create_proxy = orig_create

    assert calls[0] == 0
    assert float((yc - ref).abs().item()) < 1e-5
    assert float((xc.grad - ref_grad).abs().max().item()) < 1e-5


@requires_cuda
def test_joint_cse_meta_storage_deduplicates_casts_cuda():
    """Joint CSE distinguishes distinct meta tensors of equal size and deduplicates casts."""
    from tensorplay.compiler._core import aot

    counts = []
    orig_cse = aot._cse_joint_graph

    def _spy(joint, user_outputs, bwd_out_args):
        n0 = len(list(joint.nodes))
        orig_cse(joint, user_outputs, bwd_out_args)
        n1 = len(list(joint.nodes))
        counts.append((n0, n1))

    class MultiProj(nn.Module):
        def __init__(self, d=64):
            super().__init__()
            self.norm = nn.RMSNorm(d)
            self.q = nn.Linear(d, d, bias=False)
            self.k = nn.Linear(d, d, bias=False)
            self.v = nn.Linear(d, d, bias=False)

        def forward(self, x):
            h = self.norm(x)
            return self.q(h) + self.k(h) + self.v(h)

    m = MultiProj().cuda()
    x = tp.randn(2, 16, 64, device="cuda", requires_grad=True)
    aot._cse_joint_graph = _spy
    try:
        cm = tp.compile(m)
        with tp.amp.autocast("cuda", dtype=tp.bfloat16):
            y = cm(x)
        y.sum().backward()
    finally:
        aot._cse_joint_graph = orig_cse

    assert counts and counts[0][1] < counts[0][0]


@requires_cuda
def test_fill_scalar_and_5d_matmul_lower_natively_cuda():
    """Out-of-place fill.Scalar and 4D/5D batched matmul lower natively via Stax."""

    def fn(q, k, v):
        s = tp.ops.tp.fill.Scalar(tp.empty((), device=q.device, dtype=q.dtype), 0.25)
        attn = tp.matmul(q, k.transpose(-2, -1))
        return tp.matmul(attn, v) * s

    q = tp.randn(2, 3, 4, 8, 12, device="cuda", requires_grad=True)
    k = tp.randn(2, 3, 4, 8, 12, device="cuda", requires_grad=True)
    v = tp.randn(2, 3, 4, 8, 12, device="cuda", requires_grad=True)

    ref = fn(q, k, v)
    ref.sum().backward()
    gq, gk, gv = q.grad.clone(), k.grad.clone(), v.grad.clone()

    qc = q.detach().clone().requires_grad_(True)
    kc = k.detach().clone().requires_grad_(True)
    vc = v.detach().clone().requires_grad_(True)
    cm = tp.compile(fn)
    out = cm(qc, kc, vc)
    out.sum().backward()

    assert float((out - ref).abs().max().item()) < 1e-4
    assert float((qc.grad - gq).abs().max().item()) < 1e-4
    assert float((kc.grad - gk).abs().max().item()) < 1e-4
    assert float((vc.grad - gv).abs().max().item()) < 1e-4
