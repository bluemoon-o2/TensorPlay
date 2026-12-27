"""Regression tests for Stax compiler & AOT autograd Wave 2 fixes."""

from __future__ import annotations

import logging
import warnings

import pytest
import tensorplay as tp
import tensorplay.nn as nn
import tensorplay.nn.functional as F


CUDA_AVAILABLE = tp.cuda.is_available()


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


@pytest.mark.skipif(not CUDA_AVAILABLE, reason="CUDA required")
def test_compile_lstm_no_proxy_pollution_or_recompilation():
    """Tracing nn.LSTM must not pollute _flat_weights with Proxy objects or recompile every step."""
    from tensorplay.compiler._core import api as core_api
    from tensorplay.graph.proxy import Proxy

    tp.manual_seed(0)
    lstm_e = nn.LSTM(16, 32, num_layers=1, batch_first=True).cuda()
    lstm_c = nn.LSTM(16, 32, num_layers=1, batch_first=True).cuda()
    lstm_c.load_state_dict(lstm_e.state_dict())

    compile_count = 0
    orig_compile_region = core_api._compile_region

    def counting_compile_region(*args, **kwargs):
        nonlocal compile_count
        compile_count += 1
        return orig_compile_region(*args, **kwargs)

    compiled = tp.compile(lstm_c)
    x = tp.randn(4, 6, 16, device="cuda", requires_grad=True)
    x_e = x.detach().clone().requires_grad_(True)

    core_api._compile_region = counting_compile_region
    try:
        for step in range(4):
            for p in lstm_c.parameters():
                p.grad = None
            x.grad = None
            out_c, (hc, cc) = compiled(x)
            (out_c.sum() + hc.sum() + cc.sum()).backward()

            if step == 0:
                out_e, (he, ce) = lstm_e(x_e)
                (out_e.sum() + he.sum() + ce.sum()).backward()
                assert float((out_c - out_e).abs().max().item()) < 1e-4
                assert float((x.grad - x_e.grad).abs().max().item()) < 1e-4
    finally:
        core_api._compile_region = orig_compile_region

    assert compile_count == 1, f"Expected 1 compile across 4 LSTM steps, got {compile_count}"
    for w in lstm_c._flat_weights:
        assert not isinstance(w, Proxy)
        assert isinstance(w, tp.Tensor)
    for ref in lstm_c._flat_weight_refs:
        assert ref is not None and ref() is not None


@pytest.mark.skipif(not CUDA_AVAILABLE, reason="CUDA required")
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


@pytest.mark.skipif(not CUDA_AVAILABLE, reason="CUDA required")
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


@pytest.mark.skipif(not CUDA_AVAILABLE, reason="CUDA required")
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
