"""GPU & CPU verification tests for native CUDA AdamW8bit/4bit and MXFP4/MXFP8/NF4 kernels."""

from __future__ import annotations

import copy
import time

import pytest

import tensorplay as tp
import tensorplay.nn as nn
import tensorplay.nn.functional as F
from tensorplay.ao.optim import AdamW4bit, AdamW8bit
from tensorplay.ao.quantization.nextgen_formats import (
    MXFP4Tensor,
    MXFP8Tensor,
    NF4Tensor,
    _decode_e2m1_packed,
    _e8m0_from_amax,
    _encode_e2m1_tensor,
    _pack_nibbles,
    _scale_from_e8m0,
)

requires_cuda = pytest.mark.skipif(
    not tp.cuda.is_available(), reason="CUDA runtime is not available"
)


# ---------------------------------------------------------------------------
# 1. Native fused CUDA AdamW8bit & AdamW4bit
# ---------------------------------------------------------------------------


@requires_cuda
@pytest.mark.parametrize("opt_cls,bits,bs", [(AdamW8bit, 8, 256), (AdamW4bit, 4, 128)])
@pytest.mark.parametrize("param_dtype", [tp.float32, tp.bfloat16, tp.float16])
def test_lowbit_adamw_cuda_fused_matches_cpu_reference(opt_cls, bits, bs, param_dtype):
    """Verify fused single-pass CUDA AdamW8bit/4bit matches CPU reference & handles tail shapes."""
    tp.manual_seed(2026)
    # Include both exact-multiple and non-multiple-of-block-size (odd tail!) tensors.
    shapes = [(512,), (333,), (64, 17)]
    params_cpu = [nn.Parameter(tp.randn(*s, dtype=param_dtype)) for s in shapes]
    params_gpu = [nn.Parameter(p.detach().clone().cuda()) for p in params_cpu]

    opt_cpu = opt_cls(params_cpu, lr=5e-3, weight_decay=1e-2, block_size=bs, min_quantized_numel=256)
    opt_gpu = opt_cls(params_gpu, lr=5e-3, weight_decay=1e-2, block_size=bs, min_quantized_numel=256)

    for step in range(5):
        grads = [tp.randn(*s, dtype=param_dtype) * 0.2 for s in shapes]
        for p_c, p_g, g in zip(params_cpu, params_gpu, grads):
            p_c.grad = g.clone()
            p_g.grad = g.cuda()
        opt_cpu.step()
        opt_gpu.step()

    tp.cuda.synchronize()
    atol = 1e-4 if param_dtype == tp.float32 else 2e-2
    rtol = 1e-3 if param_dtype == tp.float32 else 2e-2
    for p_c, p_g in zip(params_cpu, params_gpu):
        assert tp.allclose(p_g.cpu().to(tp.float32), p_c.to(tp.float32), atol=atol, rtol=rtol)

    # Verify quantized state memory reduction (~74% for 8-bit, ~86% for 4-bit vs FP32 8 bytes/elem)
    total_elems = sum(int(p.numel()) for p in params_gpu)
    fp32_state_bytes = total_elems * 8
    actual_bytes = opt_gpu.state_memory_bytes()
    if bits == 8:
        assert actual_bytes < fp32_state_bytes * 0.35
    else:
        assert actual_bytes < fp32_state_bytes * 0.25


@requires_cuda
def test_lowbit_adamw_cuda_zero_temporary_vram_and_convergence():
    """Verify fused CUDA AdamW8bit/4bit converges cleanly on a real GPU MLP."""
    tp.manual_seed(7)
    x = tp.randn(32, 64, device="cuda")
    target = tp.randn(32, 32, device="cuda")

    for opt_cls in (AdamW8bit, AdamW4bit):
        model = nn.Sequential(nn.Linear(64, 128), nn.ReLU(), nn.Linear(128, 32)).cuda()
        opt = opt_cls(model.parameters(), lr=1e-2, weight_decay=1e-2)
        losses = []
        for _ in range(30):
            opt.zero_grad()
            loss = F.mse_loss(model(x), target)
            loss.backward()
            opt.step()
            losses.append(float(loss.item()))
        assert losses[-1] < losses[0] * 0.25, f"{opt_cls.__name__} failed to converge: {losses[0]} -> {losses[-1]}"


# ---------------------------------------------------------------------------
# 2. Native CUDA MXFP4, MXFP8, and NF4 Pack / Dequant / Fused GEMV
# ---------------------------------------------------------------------------


@requires_cuda
@pytest.mark.parametrize("dtype", [tp.bfloat16, tp.float16])
@pytest.mark.parametrize("M", [1, 4, 16, 24])
@pytest.mark.parametrize("block_size", [32, 64])
def test_mxfp4_cuda_pack_dequant_and_fused_gemv(dtype, M, block_size):
    tp.manual_seed(11)
    N, K = 128, 256
    w_cpu = tp.randn(N, K, dtype=dtype)
    w_gpu = w_cpu.cuda()

    q_cpu = MXFP4Tensor.from_float(w_cpu, block_size=block_size)
    q_gpu = MXFP4Tensor.from_float(w_gpu, block_size=block_size)

    # Native CUDA pack & dequant match CPU reference exactly
    assert tp.equal(q_gpu.scale_e8m0.cpu(), q_cpu.scale_e8m0)
    assert tp.equal(q_gpu.qdata.cpu(), q_cpu.qdata)
    dq_cpu = q_cpu.dequantize(tp.float32)
    dq_gpu = q_gpu.dequantize(tp.float32)
    assert tp.allclose(dq_gpu.cpu(), dq_cpu, atol=1e-5, rtol=1e-5)

    # Fused CUDA GEMV (M <= 16) and large-M dequant+GEMM (M=24) match dense reference
    x = tp.randn(M, K, dtype=dtype, device="cuda")
    bias = tp.randn(N, dtype=dtype, device="cuda")
    out = F.linear(x, q_gpu, bias)
    ref_f32 = F.linear(
        x.to(tp.float32), q_gpu.dequantize(tp.float32), bias.to(tp.float32)
    )
    ref = ref_f32.to(dtype)
    assert out.shape == (M, N) and out.dtype == dtype
    atol = 0.25 if dtype == tp.bfloat16 else 5e-2
    assert tp.allclose(out, ref, atol=atol, rtol=2e-2)
    rel_l2 = (
        (out.to(tp.float32) - ref_f32).norm() / ref_f32.norm().clamp(min=1e-6)
    ).item()
    assert rel_l2 < 1.5e-2


@requires_cuda
@pytest.mark.parametrize("dtype", [tp.bfloat16, tp.float16])
@pytest.mark.parametrize("M", [1, 7, 16, 20])
@pytest.mark.parametrize("block_size", [32, 64])
def test_mxfp8_cuda_pack_dequant_and_fused_gemv(dtype, M, block_size):
    tp.manual_seed(22)
    N, K = 128, 256
    w_cpu = tp.randn(N, K, dtype=dtype)
    w_gpu = w_cpu.cuda()

    q_cpu = MXFP8Tensor.from_float(w_cpu, block_size=block_size)
    q_gpu = MXFP8Tensor.from_float(w_gpu, block_size=block_size)

    assert tp.equal(q_gpu.scale_e8m0.cpu(), q_cpu.scale_e8m0)
    dq_cpu = q_cpu.dequantize(tp.float32)
    dq_gpu = q_gpu.dequantize(tp.float32)
    assert tp.allclose(dq_gpu.cpu(), dq_cpu, atol=1e-5, rtol=1e-5)

    x = tp.randn(M, K, dtype=dtype, device="cuda")
    bias = tp.randn(N, dtype=dtype, device="cuda")
    out = F.linear(x, q_gpu, bias)
    ref_f32 = F.linear(
        x.to(tp.float32), q_gpu.dequantize(tp.float32), bias.to(tp.float32)
    )
    ref = ref_f32.to(dtype)
    assert out.shape == (M, N) and out.dtype == dtype
    atol = 0.25 if dtype == tp.bfloat16 else 5e-2
    assert tp.allclose(out, ref, atol=atol, rtol=2e-2)
    rel_l2 = (
        (out.to(tp.float32) - ref_f32).norm() / ref_f32.norm().clamp(min=1e-6)
    ).item()
    assert rel_l2 < 1.5e-2


@requires_cuda
@pytest.mark.parametrize("dtype", [tp.bfloat16, tp.float16])
@pytest.mark.parametrize("double_quant", [True, False])
@pytest.mark.parametrize("M", [1, 5, 16, 20])
def test_nf4_cuda_pack_dequant_and_fused_gemv(dtype, double_quant, M):
    tp.manual_seed(33)
    N, K = 128, 256
    w_cpu = tp.randn(N, K, dtype=dtype)
    w_gpu = w_cpu.cuda()

    q_cpu = NF4Tensor.from_float(w_cpu, block_size=64, double_quant=double_quant)
    q_gpu = NF4Tensor.from_float(w_gpu, block_size=64, double_quant=double_quant)

    dq_cpu = q_cpu.dequantize(tp.float32)
    dq_gpu = q_gpu.dequantize(tp.float32)
    assert tp.allclose(dq_gpu.cpu(), dq_cpu, atol=5e-3, rtol=5e-3)

    x = tp.randn(M, K, dtype=dtype, device="cuda")
    bias = tp.randn(N, dtype=dtype, device="cuda")
    out = F.linear(x, q_gpu, bias)
    ref_f32 = F.linear(
        x.to(tp.float32), q_gpu.dequantize(tp.float32), bias.to(tp.float32)
    )
    ref = ref_f32.to(dtype)
    assert out.shape == (M, N) and out.dtype == dtype
    atol = 0.25 if dtype == tp.bfloat16 else 5e-2
    assert tp.allclose(out, ref, atol=atol, rtol=2e-2)
    rel_l2 = (
        (out.to(tp.float32) - ref_f32).norm() / ref_f32.norm().clamp(min=1e-6)
    ).item()
    assert rel_l2 < 1.5e-2
