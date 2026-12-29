import math
import numpy as np
import pytest
import tensorplay as tp
import tensorplay.nn as nn
import tensorplay.nn.functional as F

pytestmark = pytest.mark.skipif(not tp.cuda.is_available(), reason="CUDA required")


def _dense_gqa_attention_ref(q, k, v, is_causal: bool):
    B, Hq, Tq, D = q.shape
    Hkv = k.shape[1]
    rep = Hq // Hkv
    k_rep = k.unsqueeze(2).expand(B, Hkv, rep, k.shape[2], D).reshape(B, Hq, k.shape[2], D)
    v_rep = v.unsqueeze(2).expand(B, Hkv, rep, v.shape[2], D).reshape(B, Hq, v.shape[2], D)
    scores = tp.matmul(q, k_rep.transpose(-2, -1)) * (1.0 / math.sqrt(D))
    if is_causal:
        mask = tp.triu(tp.ones((Tq, k.shape[2]), dtype=tp.bool, device=q.device), diagonal=1)
        scores = scores.masked_fill(mask, float("-inf"))
    probs = F.softmax(scores, dim=-1)
    return tp.matmul(probs, v_rep)


@pytest.mark.parametrize("dtype", [tp.bfloat16, tp.float16])
@pytest.mark.parametrize("hq,hkv,hd,is_causal", [
    (4, 2, 64, True),
    (4, 2, 64, False),
    (8, 2, 64, True),
    (4, 1, 128, True),
])
def test_cuda_gqa_flash_attention_fwd_bwd_and_layout(dtype, hq, hkv, hd, is_causal):
    tp.manual_seed(42)
    B, T = 2, 256
    # Head-major Q/K (as produced by RoPE cat) + sequence-major V (from projection transpose).
    q_ref = tp.randn(B, hq, T, hd, device="cuda", dtype=tp.float32, requires_grad=True)
    k_ref = tp.randn(B, hkv, T, hd, device="cuda", dtype=tp.float32, requires_grad=True)
    v_ref = tp.randn(B, hkv, T, hd, device="cuda", dtype=tp.float32, requires_grad=True)
    go_ref = tp.randn(B, hq, T, hd, device="cuda", dtype=tp.float32)

    o_ref = _dense_gqa_attention_ref(q_ref, k_ref, v_ref, is_causal=is_causal)
    o_ref.backward(go_ref)

    q = q_ref.detach().to(dtype).requires_grad_(True)
    k = k_ref.detach().to(dtype).requires_grad_(True)
    v_seq = v_ref.detach().transpose(1, 2).contiguous().to(dtype).requires_grad_(True)
    v = v_seq.transpose(1, 2)
    go = go_ref.detach().to(dtype)

    out = F.scaled_dot_product_attention(q, k, v, is_causal=is_causal, enable_gqa=True)
    assert out.transpose(1, 2).is_contiguous()
    out.backward(go)

    tol = 5e-2 if dtype == tp.bfloat16 else 1.5e-2
    for got, want in (
        (out.float(), o_ref),
        (q.grad.float(), q_ref.grad),
        (k.grad.float(), k_ref.grad),
        (v_seq.grad.transpose(1, 2).float(), v_ref.grad),
    ):
        diff = (got - want).abs().max().item()
        assert diff < tol, f"dtype={dtype} hq={hq} hkv={hkv} hd={hd} causal={is_causal}: max_abs={diff}"


@pytest.mark.parametrize("dtype", [tp.bfloat16, tp.float16, tp.float32, tp.float64])
@pytest.mark.parametrize("start,end", [(0, 32), (32, 64), (10, 45), (0, 64), (20, 20), (-16, None)])
def test_cuda_slice_backward_lastdim_kernel(dtype, start, end):
    tp.manual_seed(7)
    x = tp.randn(2, 4, 128, 64, device="cuda", dtype=dtype, requires_grad=True)
    y = x[..., start:end]
    go = tp.randn(y.shape, device="cuda", dtype=dtype)
    y.backward(go)

    expected = tp.zeros_like(x)
    expected[..., start:end] = go
    np.testing.assert_allclose(
        x.grad.float().cpu().numpy(), expected.float().cpu().numpy(), rtol=0, atol=0
    )


def test_cuda_autocast_activation_mru_cache_semantics():
    tp.manual_seed(11)
    B, T, D = 1, 256, 128
    norm = nn.RMSNorm(D, eps=1e-6).to("cuda")
    q_proj = nn.Linear(D, D, bias=False).to("cuda")
    k_proj = nn.Linear(D, D // 2, bias=False).to("cuda")
    v_proj = nn.Linear(D, D // 2, bias=False).to("cuda")
    x = tp.randn(B, T, D, device="cuda", dtype=tp.float32, requires_grad=True)

    # 1. Shared activation across Q/K/V under autocast matches cache_enabled=False.
    with tp.amp.autocast("cuda", dtype=tp.bfloat16, cache_enabled=False):
        h0 = norm(x)
        y0 = q_proj(h0).sum() + k_proj(h0).sum() + v_proj(h0).sum()
    y0.backward()
    gx_ref = x.grad.clone()
    gq_ref = q_proj.weight.grad.clone()
    gk_ref = k_proj.weight.grad.clone()
    gv_ref = v_proj.weight.grad.clone()

    x.grad = q_proj.weight.grad = k_proj.weight.grad = v_proj.weight.grad = None
    norm.weight.grad = None
    with tp.amp.autocast("cuda", dtype=tp.bfloat16, cache_enabled=True):
        h1 = norm(x)
        y1 = q_proj(h1).sum() + k_proj(h1).sum() + v_proj(h1).sum()
    y1.backward()

    assert (y1 - y0).abs().item() < 1e-2
    for got, ref in (
        (x.grad, gx_ref),
        (q_proj.weight.grad, gq_ref),
        (k_proj.weight.grad, gk_ref),
        (v_proj.weight.grad, gv_ref),
    ):
        cos = F.cosine_similarity(got.reshape(-1), ref.reshape(-1), dim=0).item()
        assert cos > 0.9999, f"cosine similarity too low: {cos}"

    # 2. In-place mutation invalidates the MRU activation cache entry.
    a = tp.ones(16, D, device="cuda", dtype=tp.float32)
    w = tp.ones(D, D, device="cuda", dtype=tp.float32)
    with tp.amp.autocast("cuda", dtype=tp.bfloat16, cache_enabled=True):
        o1 = F.linear(a, w)
        a.mul_(2.0)
        o2 = F.linear(a, w)
    np.testing.assert_allclose(
        o2.float().cpu().numpy(), (o1 * 2.0).float().cpu().numpy(), rtol=1e-2, atol=1e-2
    )

    # 3. no_grad -> enable_grad transition inside autocast (checkpoint recompute pattern).
    x2 = tp.randn(8, D, device="cuda", dtype=tp.float32, requires_grad=True)
    with tp.amp.autocast("cuda", dtype=tp.bfloat16, cache_enabled=True):
        h_shared = norm(x2)
        with tp.no_grad():
            _ = q_proj(h_shared)
        out_grad = q_proj(h_shared)
    assert out_grad.requires_grad
    out_grad.sum().backward()
    assert x2.grad is not None and tp.isfinite(x2.grad).all().item()
