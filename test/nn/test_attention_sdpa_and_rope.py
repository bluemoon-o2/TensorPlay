"""Tests for scaled_dot_product_attention layouts, tiled FP32 CUDA SDPA, attn_mask gradients, and RoPE/GQA."""

from __future__ import annotations

import math
import pytest

import tensorplay as tp
import tensorplay.nn as nn
import tensorplay.nn.functional as F
from tensorplay.autograd import gradgradcheck
from tensorplay.nn.attention import SDPBackend, sdpa_kernel


CUDA = pytest.mark.skipif(not tp.cuda.is_available(), reason="CUDA unavailable")
DEVICES = ["cpu"] + (["cuda"] if tp.cuda.is_available() else [])


# ---------------------------------------------------------------------------
# Meta SDPA BSHD/BHSD strides & compiled SDPA correctness
# ---------------------------------------------------------------------------


@CUDA
@pytest.mark.parametrize("dtype,head_dim,tol", [
    (tp.float32, 32, 1e-4),
    (tp.float32, 48, 1e-4),
    (tp.float32, 64, 1e-4),
    (tp.float32, 128, 1e-4),
    (tp.bfloat16, 32, 2e-2),
    (tp.bfloat16, 64, 2e-2),
    (tp.bfloat16, 128, 2e-2),
])
def test_compiled_sdpa_transpose_matches_eager_cuda(dtype, head_dim, tol):
    B, L, Hn, Hd = 2, 17, 6, head_dim
    D = Hn * Hd
    x = tp.randn(B, L, D, device="cuda", dtype=dtype)
    w = tp.randn(3 * D, D, device="cuda", dtype=dtype) * 0.02
    b = tp.zeros(3 * D, device="cuda", dtype=dtype)

    def attn(x, w, b):
        q, k, v = [
            t.reshape(B, L, Hn, Hd).transpose(1, 2)
            for t in F.linear(x, w, b).chunk(3, -1)
        ]
        return F.scaled_dot_product_attention(q, k, v).transpose(1, 2)

    ye = attn(x, w, b)
    yc = tp.compile(attn)(x, w, b)
    assert yc.shape == ye.shape
    assert yc.stride() == ye.stride(), f"stride mismatch: eager={ye.stride()} compiled={yc.stride()}"
    max_abs = float((ye - yc).abs().max().item())
    assert max_abs < tol, f"max_abs={max_abs} exceeded tol={tol}"


@CUDA
@pytest.mark.parametrize("dtype,fused_qkv,tol", [
    (tp.float32, True, 1e-3),
    (tp.float32, False, 1e-3),
    (tp.bfloat16, True, 5e-2),
    (tp.bfloat16, False, 5e-2),
])
def test_compiled_sdpa_block_fwd_bwd_cuda(dtype, fused_qkv, tol):
    B, L, Hn, Hd = 2, 17, 6, 64
    D = Hn * Hd
    target = tp.randn(B, L, D, device="cuda", dtype=dtype)

    if fused_qkv:
        x = tp.randn(B, L, D, device="cuda", dtype=dtype, requires_grad=True)
        w = (tp.randn(3 * D, D, device="cuda", dtype=dtype) * 0.02).detach().requires_grad_(True)
        b = tp.zeros(3 * D, device="cuda", dtype=dtype, requires_grad=True)
        wo = (tp.randn(D, D, device="cuda", dtype=dtype) * 0.02).detach().requires_grad_(True)
        params = [x, w, b, wo]

        def fn(x, w, b, wo):
            q, k, v = [
                t.reshape(B, L, Hn, Hd).transpose(1, 2)
                for t in F.linear(x, w, b).chunk(3, -1)
            ]
            a = F.scaled_dot_product_attention(q, k, v).transpose(1, 2).reshape(B, L, D)
            return F.linear(a, wo)
    else:
        x = tp.randn(B, L, D, device="cuda", dtype=dtype, requires_grad=True)
        wq = (tp.randn(D, D, device="cuda", dtype=dtype) * 0.02).detach().requires_grad_(True)
        wk = (tp.randn(D, D, device="cuda", dtype=dtype) * 0.02).detach().requires_grad_(True)
        wv = (tp.randn(D, D, device="cuda", dtype=dtype) * 0.02).detach().requires_grad_(True)
        wo = (tp.randn(D, D, device="cuda", dtype=dtype) * 0.02).detach().requires_grad_(True)
        params = [x, wq, wk, wv, wo]

        def fn(x, wq, wk, wv, wo):
            q = F.linear(x, wq).reshape(B, L, Hn, Hd).transpose(1, 2)
            k = F.linear(x, wk).reshape(B, L, Hn, Hd).transpose(1, 2)
            v = F.linear(x, wv).reshape(B, L, Hn, Hd).transpose(1, 2)
            a = F.scaled_dot_product_attention(q, k, v).transpose(1, 2).reshape(B, L, D)
            return F.linear(a, wo)

    ye = fn(*params)
    ((ye - target) ** 2).mean().backward()
    eager_grads = [p.grad.clone() for p in params]
    for p in params:
        p.grad = None

    yc = tp.compile(fn)(*params)
    ((yc - target) ** 2).mean().backward()
    comp_grads = [p.grad.clone() for p in params]

    assert float((ye - yc).abs().max().item()) < tol
    for idx, (ge, gc) in enumerate(zip(eager_grads, comp_grads)):
        diff = float((ge - gc).abs().max().item())
        assert diff < tol, f"param {idx} grad max_abs={diff} >= {tol}"


@CUDA
def test_compiled_sdpa_gqa_bf16_cuda():
    B, L, Hq, Hkv, Hd = 2, 17, 6, 2, 64
    D = Hq * Hd
    x = tp.randn(B, L, D, device="cuda", dtype=tp.bfloat16)
    wq = tp.randn(Hq * Hd, D, device="cuda", dtype=tp.bfloat16) * 0.02
    wk = tp.randn(Hkv * Hd, D, device="cuda", dtype=tp.bfloat16) * 0.02
    wv = tp.randn(Hkv * Hd, D, device="cuda", dtype=tp.bfloat16) * 0.02

    def gqa_attn(x, wq, wk, wv):
        q = F.linear(x, wq).reshape(B, L, Hq, Hd).transpose(1, 2)
        k = F.linear(x, wk).reshape(B, L, Hkv, Hd).transpose(1, 2)
        v = F.linear(x, wv).reshape(B, L, Hkv, Hd).transpose(1, 2)
        return F.scaled_dot_product_attention(q, k, v, enable_gqa=True).transpose(1, 2)

    ye = gqa_attn(x, wq, wk, wv)
    yc = tp.compile(gqa_attn)(x, wq, wk, wv)
    assert yc.stride() == ye.stride()
    assert float((ye - yc).abs().max().item()) < 2e-2


def test_compiled_sdpa_cpu_no_regression():
    B, L, Hn, Hd = 2, 17, 6, 64
    D = Hn * Hd
    x = tp.randn(B, L, D, device="cpu", dtype=tp.float32)
    w = tp.randn(3 * D, D, device="cpu", dtype=tp.float32) * 0.02
    b = tp.zeros(3 * D, device="cpu", dtype=tp.float32)

    def attn(x, w, b):
        q, k, v = [
            t.reshape(B, L, Hn, Hd).transpose(1, 2)
            for t in F.linear(x, w, b).chunk(3, -1)
        ]
        return F.scaled_dot_product_attention(q, k, v).transpose(1, 2)

    ye = attn(x, w, b)
    yc = tp.compile(attn)(x, w, b)
    assert yc.stride() == ye.stride()
    assert float((ye - yc).abs().max().item()) < 1e-4


# ---------------------------------------------------------------------------
# RotaryEmbedding & GroupedQueryAttention in low precision
# ---------------------------------------------------------------------------


@CUDA
@pytest.mark.parametrize("dtype", [tp.float16, tp.bfloat16])
def test_rotary_embedding_and_gqa_pure_low_precision(dtype):
    """RotaryEmbedding and GroupedQueryAttention work cleanly after model.to(fp16|bf16)."""
    gqa = nn.GroupedQueryAttention(64, 4, 2, 16).cuda().to(dtype)
    x = tp.randn(1, 8, 64, device="cuda", dtype=dtype)
    y = gqa(x)
    assert y.dtype == dtype and tuple(y.shape) == (1, 8, 64)

    rope = nn.RotaryEmbedding(16).cuda().to(dtype)
    pos = tp.arange(8, device="cuda").unsqueeze(0)
    cos_cached, sin_cached = rope(x[:, :, :16], pos, max_position=16)
    cos_direct, sin_direct = rope(x[:, :, :16], pos)
    assert cos_cached.dtype == dtype and cos_direct.dtype == dtype
    assert tp.allclose(cos_cached, cos_direct, atol=1e-2)
    assert tp.allclose(sin_cached, sin_direct, atol=1e-2)


# ---------------------------------------------------------------------------
# O(S) memory-efficient tiled FP32 CUDA SDPA
# ---------------------------------------------------------------------------


def _math_sdpa_backend_ref(q, k, v, is_causal=False, scale=None, enable_gqa=False,
                           softcap=None):
    with sdpa_kernel(SDPBackend.MATH):
        return F.scaled_dot_product_attention(
            q, k, v, is_causal=is_causal, scale=scale,
            enable_gqa=enable_gqa, softcap=softcap,
        )


@CUDA
def test_fp32_sdpa_linear_vram_s4096():
    B, H, S, D = 2, 4, 4096, 64
    tp.manual_seed(0)
    q = tp.randn(B, H, S, D, device="cuda", requires_grad=True)
    k = tp.randn(B, H, S, D, device="cuda", requires_grad=True)
    v = tp.randn(B, H, S, D, device="cuda", requires_grad=True)
    tp.cuda.synchronize()
    tp.cuda.reset_peak_memory_stats()
    base = tp.cuda.memory_allocated()
    o = F.scaled_dot_product_attention(q, k, v, is_causal=True)
    (o * o).mean().backward()
    tp.cuda.synchronize()
    peak = tp.cuda.max_memory_allocated()
    delta_mb = (peak - base) / 1e6
    # Quadratic math needs > 1,073 MB workspace; tiled O(S) needs < 120 MB extra.
    assert delta_mb < 150.0, f"Expected O(S) VRAM delta < 150 MB, got {delta_mb:.1f} MB"
    assert q.grad is not None and k.grad is not None and v.grad is not None
    assert not bool(tp.isnan(o).any().item())
    assert not bool(tp.isnan(q.grad).any().item())
    assert not bool(tp.isnan(k.grad).any().item())
    assert not bool(tp.isnan(v.grad).any().item())


@CUDA
@pytest.mark.parametrize("S", [17, 64, 256, 2048])
@pytest.mark.parametrize("is_causal", [False, True])
def test_fp32_sdpa_fwd_bwd_accuracy(S, is_causal):
    tp.manual_seed(100 + S + int(is_causal))
    B, H, D = 2, 4, 64
    q0 = tp.randn(B, H, S, D, device="cuda") * 0.25
    k0 = tp.randn(B, H, S, D, device="cuda") * 0.25
    v0 = tp.randn(B, H, S, D, device="cuda") * 0.25
    go = tp.randn(B, H, S, D, device="cuda") * 0.25

    q1 = q0.clone().requires_grad_(True)
    k1 = k0.clone().requires_grad_(True)
    v1 = v0.clone().requires_grad_(True)
    o1 = F.scaled_dot_product_attention(q1, k1, v1, is_causal=is_causal)
    o1.backward(go)

    q2 = q0.clone().requires_grad_(True)
    k2 = k0.clone().requires_grad_(True)
    v2 = v0.clone().requires_grad_(True)
    o2 = _math_sdpa_backend_ref(q2, k2, v2, is_causal=is_causal)
    o2.backward(go)

    assert float((o1 - o2).abs().max().item()) < 1e-4
    assert float((q1.grad - q2.grad).abs().max().item()) < 1e-4
    assert float((k1.grad - k2.grad).abs().max().item()) < 1e-4
    assert float((v1.grad - v2.grad).abs().max().item()) < 1e-4


@CUDA
@pytest.mark.parametrize("D", [32, 48, 96, 128, 192])
def test_fp32_sdpa_head_dims_fwd_bwd(D):
    tp.manual_seed(200 + D)
    B, H, S = 2, 2, 73
    q0 = tp.randn(B, H, S, D, device="cuda") * 0.25
    k0 = tp.randn(B, H, S, D, device="cuda") * 0.25
    v0 = tp.randn(B, H, S, D, device="cuda") * 0.25
    go = tp.randn(B, H, S, D, device="cuda") * 0.25

    q1 = q0.clone().requires_grad_(True)
    k1 = k0.clone().requires_grad_(True)
    v1 = v0.clone().requires_grad_(True)
    o1 = F.scaled_dot_product_attention(q1, k1, v1, is_causal=True)
    o1.backward(go)

    q2 = q0.clone().requires_grad_(True)
    k2 = k0.clone().requires_grad_(True)
    v2 = v0.clone().requires_grad_(True)
    o2 = _math_sdpa_backend_ref(q2, k2, v2, is_causal=True)
    o2.backward(go)

    assert float((o1 - o2).abs().max().item()) < 1e-4
    assert float((q1.grad - q2.grad).abs().max().item()) < 1e-4
    assert float((k1.grad - k2.grad).abs().max().item()) < 1e-4
    assert float((v1.grad - v2.grad).abs().max().item()) < 1e-4


@CUDA
@pytest.mark.parametrize("Tq,Tk,Hq,Hkv,scale,softcap,is_causal", [
    (33, 65, 4, 4, None, None, True),
    (65, 33, 4, 4, None, None, True),
    (48, 48, 6, 2, None, None, True),
    (48, 48, 4, 4, 0.15, None, False),
    (48, 48, 4, 4, None, 30.0, True),
])
def test_fp32_sdpa_gqa_nonsquare_scale_softcap(
    Tq, Tk, Hq, Hkv, scale, softcap, is_causal
):
    tp.manual_seed(300 + Tq + Tk + Hq)
    B, D = 2, 64
    enable_gqa = Hq != Hkv
    q0 = tp.randn(B, Hq, Tq, D, device="cuda") * 0.3
    k0 = tp.randn(B, Hkv, Tk, D, device="cuda") * 0.3
    v0 = tp.randn(B, Hkv, Tk, D, device="cuda") * 0.3
    go = tp.randn(B, Hq, Tq, D, device="cuda") * 0.3

    q1 = q0.clone().requires_grad_(True)
    k1 = k0.clone().requires_grad_(True)
    v1 = v0.clone().requires_grad_(True)
    o1 = F.scaled_dot_product_attention(
        q1, k1, v1, is_causal=is_causal, scale=scale,
        enable_gqa=enable_gqa, softcap=softcap,
    )
    o1.backward(go)

    q2 = q0.clone().requires_grad_(True)
    k2 = k0.clone().requires_grad_(True)
    v2 = v0.clone().requires_grad_(True)
    o2 = _math_sdpa_backend_ref(
        q2, k2, v2, is_causal=is_causal, scale=scale,
        enable_gqa=enable_gqa, softcap=softcap,
    )
    o2.backward(go)

    assert float((o1 - o2).abs().max().item()) < 1e-4
    assert float((q1.grad - q2.grad).abs().max().item()) < 1e-4
    assert float((k1.grad - k2.grad).abs().max().item()) < 1e-4
    assert float((v1.grad - v2.grad).abs().max().item()) < 1e-4


@CUDA
def test_backend_toggle_disable_mem_efficient_routes_to_math():
    tp.manual_seed(404)
    B, H, S, D = 2, 4, 64, 64
    q0 = tp.randn(B, H, S, D, device="cuda") * 0.25
    k0 = tp.randn(B, H, S, D, device="cuda") * 0.25
    v0 = tp.randn(B, H, S, D, device="cuda") * 0.25
    go = tp.randn(B, H, S, D, device="cuda") * 0.25

    prev = tp.backends.cuda.mem_efficient_sdp_enabled()
    try:
        tp.backends.cuda.enable_mem_efficient_sdp(False)
        q1 = q0.clone().requires_grad_(True)
        k1 = k0.clone().requires_grad_(True)
        v1 = v0.clone().requires_grad_(True)
        o1 = F.scaled_dot_product_attention(q1, k1, v1, is_causal=True)
        o1.backward(go)

        q2 = q0.clone().requires_grad_(True)
        k2 = k0.clone().requires_grad_(True)
        v2 = v0.clone().requires_grad_(True)
        o2 = _math_sdpa_backend_ref(q2, k2, v2, is_causal=True)
        o2.backward(go)

        assert float((o1 - o2).abs().max().item()) < 1e-6
        assert float((q1.grad - q2.grad).abs().max().item()) < 1e-5
    finally:
        tp.backends.cuda.enable_mem_efficient_sdp(prev)


# ---------------------------------------------------------------------------
# Differentiable floating-point attn_mask backward in scaled_dot_product_attention
# ---------------------------------------------------------------------------


def _math_sdpa_ref(q, k, v, attn_mask=None, scale=None, enable_gqa=False, softcap=None):
    qf = q.float() if q.dtype in (tp.float16, tp.bfloat16) else q
    kf = k.float() if k.dtype in (tp.float16, tp.bfloat16) else k
    vf = v.float() if v.dtype in (tp.float16, tp.bfloat16) else v
    if enable_gqa and qf.shape[-3] != kf.shape[-3]:
        rep = qf.shape[-3] // kf.shape[-3]
        kf = kf.unsqueeze(-3).expand(*kf.shape[:-3], kf.shape[-3], rep, kf.shape[-2], kf.shape[-1]).reshape(
            *kf.shape[:-3], qf.shape[-3], kf.shape[-2], kf.shape[-1]
        )
        vf = vf.unsqueeze(-3).expand(*vf.shape[:-3], vf.shape[-3], rep, vf.shape[-2], vf.shape[-1]).reshape(
            *vf.shape[:-3], qf.shape[-3], vf.shape[-2], vf.shape[-1]
        )
    s = scale if scale is not None else (1.0 / math.sqrt(qf.shape[-1]))
    scores = tp.matmul(qf * s, kf.transpose(-2, -1))
    if softcap is not None and softcap > 0.0:
        scores = softcap * tp.tanh(scores / softcap)
    if attn_mask is not None:
        mf = attn_mask.to(scores.dtype)
        scores = scores + mf
    probs = F.softmax(scores, dim=-1)
    out = tp.matmul(probs, vf)
    return out.to(q.dtype)


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize(
    "mask_shape",
    [
        (2, 4, 8, 8),
        (2, 1, 8, 8),
        (1, 4, 8, 8),
        (8, 8),
        (2, 4, 1, 8),
    ],
)
def test_sdpa_attn_mask_grad_fp32(device, mask_shape):
    tp.manual_seed(101)
    q0 = tp.randn(2, 4, 8, 16, device=device)
    k0 = tp.randn(2, 4, 8, 16, device=device)
    v0 = tp.randn(2, 4, 8, 16, device=device)
    b0 = tp.randn(*mask_shape, device=device)
    g0 = tp.randn(2, 4, 8, 16, device=device)

    q, k, v, b = [t.clone().detach().requires_grad_(True) for t in (q0, k0, v0, b0)]
    out = F.scaled_dot_product_attention(q, k, v, attn_mask=b)
    (out * g0).sum().backward()

    qr, kr, vr, br = [t.clone().detach().requires_grad_(True) for t in (q0, k0, v0, b0)]
    ref = _math_sdpa_ref(qr, kr, vr, attn_mask=br)
    (ref * g0).sum().backward()

    assert b.grad is not None
    assert b.grad.shape == b.shape
    assert b.grad.dtype == b.dtype
    assert tp.allclose(out, ref, atol=1e-5, rtol=1e-5)
    assert tp.allclose(q.grad, qr.grad, atol=1e-5, rtol=1e-5)
    assert tp.allclose(k.grad, kr.grad, atol=1e-5, rtol=1e-5)
    assert tp.allclose(v.grad, vr.grad, atol=1e-5, rtol=1e-5)
    assert tp.allclose(b.grad, br.grad, atol=1e-5, rtol=1e-5)


@CUDA
@pytest.mark.parametrize("dtype", [tp.bfloat16, tp.float16])
def test_sdpa_attn_mask_grad_cuda_low_precision(dtype):
    tp.manual_seed(102)
    q0 = tp.randn(2, 4, 8, 16, device="cuda", dtype=dtype)
    k0 = tp.randn(2, 4, 8, 16, device="cuda", dtype=dtype)
    v0 = tp.randn(2, 4, 8, 16, device="cuda", dtype=dtype)
    b0 = tp.randn(2, 1, 8, 8, device="cuda", dtype=dtype)
    g0 = tp.randn(2, 4, 8, 16, device="cuda", dtype=dtype)

    q, k, v, b = [t.clone().detach().requires_grad_(True) for t in (q0, k0, v0, b0)]
    out = F.scaled_dot_product_attention(q, k, v, attn_mask=b)
    (out * g0).sum().backward()

    qr, kr, vr, br = [t.clone().detach().requires_grad_(True) for t in (q0, k0, v0, b0)]
    ref = _math_sdpa_ref(qr, kr, vr, attn_mask=br)
    (ref * g0).sum().backward()

    assert b.grad is not None
    assert b.grad.shape == b.shape
    assert b.grad.dtype == dtype
    tol = 2e-2 if dtype == tp.bfloat16 else 5e-3
    assert tp.allclose(out.float(), ref.float(), atol=tol, rtol=tol)
    assert tp.allclose(b.grad.float(), br.grad.float(), atol=tol, rtol=tol)


@pytest.mark.parametrize("device", DEVICES)
def test_sdpa_only_attn_mask_requires_grad(device):
    tp.manual_seed(103)
    q = tp.randn(2, 4, 6, 8, device=device)
    k = tp.randn(2, 4, 7, 8, device=device)
    v = tp.randn(2, 4, 7, 8, device=device)
    b = tp.randn(2, 4, 6, 7, device=device, requires_grad=True)
    g = tp.randn(2, 4, 6, 8, device=device)

    out = F.scaled_dot_product_attention(q, k, v, attn_mask=b)
    (out * g).sum().backward()

    br = b.detach().clone().requires_grad_(True)
    ref = _math_sdpa_ref(q, k, v, attn_mask=br)
    (ref * g).sum().backward()

    assert b.grad is not None
    assert tp.allclose(b.grad, br.grad, atol=1e-5, rtol=1e-5)


@pytest.mark.parametrize("device", DEVICES)
def test_sdpa_gqa_and_softcap_with_attn_mask_grad(device):
    tp.manual_seed(104)
    q0 = tp.randn(2, 4, 6, 8, device=device)
    k0 = tp.randn(2, 2, 7, 8, device=device)
    v0 = tp.randn(2, 2, 7, 8, device=device)
    b0 = tp.randn(2, 1, 6, 7, device=device)
    g0 = tp.randn(2, 4, 6, 8, device=device)

    q, k, v, b = [t.clone().detach().requires_grad_(True) for t in (q0, k0, v0, b0)]
    out = F.scaled_dot_product_attention(
        q, k, v, attn_mask=b, enable_gqa=True, softcap=5.0
    )
    (out * g0).sum().backward()

    qr, kr, vr, br = [t.clone().detach().requires_grad_(True) for t in (q0, k0, v0, b0)]
    ref = _math_sdpa_ref(qr, kr, vr, attn_mask=br, enable_gqa=True, softcap=5.0)
    (ref * g0).sum().backward()

    assert b.grad is not None
    assert tp.allclose(out, ref, atol=1e-5, rtol=1e-5)
    assert tp.allclose(b.grad, br.grad, atol=1e-5, rtol=1e-5)


@CUDA
def test_sdpa_attn_mask_grad_cuda_compile():
    tp.manual_seed(105)
    q0 = tp.randn(2, 4, 8, 16, device="cuda")
    k0 = tp.randn(2, 4, 8, 16, device="cuda")
    v0 = tp.randn(2, 4, 8, 16, device="cuda")
    b0 = tp.randn(2, 1, 8, 8, device="cuda")
    g0 = tp.randn(2, 4, 8, 16, device="cuda")

    @tp.compile
    def fn(q, k, v, b):
        return F.scaled_dot_product_attention(q, k, v, attn_mask=b)

    q, k, v, b = [t.clone().detach().requires_grad_(True) for t in (q0, k0, v0, b0)]
    out = fn(q, k, v, b)
    (out * g0).sum().backward()

    qr, kr, vr, br = [t.clone().detach().requires_grad_(True) for t in (q0, k0, v0, b0)]
    ref = _math_sdpa_ref(qr, kr, vr, attn_mask=br)
    (ref * g0).sum().backward()

    assert b.grad is not None
    assert b.grad.shape == b.shape
    assert tp.allclose(out, ref, atol=1e-5, rtol=1e-5)
    assert tp.allclose(q.grad, qr.grad, atol=1e-5, rtol=1e-5)
    assert tp.allclose(k.grad, kr.grad, atol=1e-5, rtol=1e-5)
    assert tp.allclose(v.grad, vr.grad, atol=1e-5, rtol=1e-5)
    assert tp.allclose(b.grad, br.grad, atol=1e-5, rtol=1e-5)


@pytest.mark.parametrize("device", DEVICES)
def test_sdpa_attn_mask_double_backward(device):
    tp.manual_seed(106)
    q = (tp.rand(1, 2, 4, 3, dtype=tp.float64, device=device) * 2 - 1).requires_grad_(True)
    k = (tp.rand(1, 2, 5, 3, dtype=tp.float64, device=device) * 2 - 1).requires_grad_(True)
    v = (tp.rand(1, 2, 5, 3, dtype=tp.float64, device=device) * 2 - 1).requires_grad_(True)
    b = (tp.rand(4, 5, dtype=tp.float64, device=device) * 2 - 1).requires_grad_(True)

    def fn(query, key, value, bias):
        return F.scaled_dot_product_attention(query, key, value, attn_mask=bias)

    assert gradgradcheck(fn, (q, k, v, b), atol=1e-5, rtol=1e-4)


@CUDA
@pytest.mark.parametrize("S", [17, 64, 128])
@pytest.mark.parametrize("Hq,Hkv", [(4, 4), (8, 4)])
@pytest.mark.parametrize("is_causal", [False, True])
def test_fp32_sdpa_d32_tiled_gqa_fwd_bwd(S, Hq, Hkv, is_causal):
    tp.manual_seed(500 + S + Hq + int(is_causal))
    B, D = 2, 32
    enable_gqa = Hq != Hkv
    # Sequence-major [B, S, H, D].transpose(1, 2) inputs matching Transformer projections.
    q0 = (tp.randn(B, S, Hq, D, device="cuda") * 0.25).transpose(1, 2)
    k0 = (tp.randn(B, S, Hkv, D, device="cuda") * 0.25).transpose(1, 2)
    v0 = (tp.randn(B, S, Hkv, D, device="cuda") * 0.25).transpose(1, 2)
    go = tp.randn(B, Hq, S, D, device="cuda") * 0.25

    q1 = q0.clone().detach().requires_grad_(True)
    k1 = k0.clone().detach().requires_grad_(True)
    v1 = v0.clone().detach().requires_grad_(True)
    o1 = F.scaled_dot_product_attention(
        q1, k1, v1, is_causal=is_causal, enable_gqa=enable_gqa
    )
    o1.backward(go)

    q2 = q0.clone().detach().requires_grad_(True)
    k2 = k0.clone().detach().requires_grad_(True)
    v2 = v0.clone().detach().requires_grad_(True)
    o2 = _math_sdpa_backend_ref(
        q2, k2, v2, is_causal=is_causal, enable_gqa=enable_gqa
    )
    o2.backward(go)

    assert float((o1 - o2).abs().max().item()) < 1e-4
    assert float((q1.grad - q2.grad).abs().max().item()) < 1e-4
    assert float((k1.grad - k2.grad).abs().max().item()) < 1e-4
    assert float((v1.grad - v2.grad).abs().max().item()) < 1e-4


@CUDA
@pytest.mark.parametrize("dtype,head_dim,tol", [
    (tp.float32, 32, 1e-3),
    (tp.bfloat16, 32, 5e-2),
    (tp.bfloat16, 64, 5e-2),
])
def test_compiled_sdpa_gqa_fwd_bwd_cuda(dtype, head_dim, tol):
    tp.manual_seed(600 + head_dim)
    B, S, Hq, Hkv = 2, 64, 8, 4
    q0 = (tp.randn(B, S, Hq, head_dim, device="cuda", dtype=dtype) * 0.2).transpose(1, 2)
    k0 = (tp.randn(B, S, Hkv, head_dim, device="cuda", dtype=dtype) * 0.2).transpose(1, 2)
    v0 = (tp.randn(B, S, Hkv, head_dim, device="cuda", dtype=dtype) * 0.2).transpose(1, 2)
    go = tp.randn(B, Hq, S, head_dim, device="cuda", dtype=dtype) * 0.2

    def fn(q, k, v):
        return F.scaled_dot_product_attention(q, k, v, is_causal=True, enable_gqa=True)

    qe = q0.clone().detach().requires_grad_(True)
    ke = k0.clone().detach().requires_grad_(True)
    ve = v0.clone().detach().requires_grad_(True)
    oe = fn(qe, ke, ve)
    oe.backward(go)

    qc = q0.clone().detach().requires_grad_(True)
    kc = k0.clone().detach().requires_grad_(True)
    vc = v0.clone().detach().requires_grad_(True)
    oc = tp.compile(fn)(qc, kc, vc)
    oc.backward(go)

    assert oc.stride() == oe.stride(), f"stride mismatch: eager={oe.stride()} compiled={oc.stride()}"
    assert float((oe - oc).abs().max().item()) < tol
    assert float((qe.grad - qc.grad).abs().max().item()) < tol
    assert float((ke.grad - kc.grad).abs().max().item()) < tol
    assert float((ve.grad - vc.grad).abs().max().item()) < tol
