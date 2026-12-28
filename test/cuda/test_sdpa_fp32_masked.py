"""Tests for FP32 tiled CUDA SDPA with boolean and additive attention masks."""

import math
import pytest
import tensorplay as tp
import tensorplay.nn.functional as F
from tensorplay.nn.attention import SDPBackend, sdpa_kernel


def _ref_masked_sdpa(q, k, v, attn_mask, scale=None, enable_gqa=False):
    with sdpa_kernel([SDPBackend.MATH]):
        return F.scaled_dot_product_attention(
            q, k, v, attn_mask=attn_mask, scale=scale, enable_gqa=enable_gqa
        )


def _tiled_masked_sdpa(q, k, v, attn_mask, scale=None, enable_gqa=False):
    return F.scaled_dot_product_attention(
        q, k, v, attn_mask=attn_mask, scale=scale, enable_gqa=enable_gqa
    )


@pytest.mark.skipif(not tp.cuda.is_available(), reason="CUDA required")
@pytest.mark.parametrize(
    "shape,mask_shape,enable_gqa",
    [
        ((4, 4, 65, 48), (1, 1, 65, 65), False),
        ((4, 4, 100, 48), (1, 1, 100, 100), False),
        ((2, 4, 37, 32), (2, 1, 37, 37), False),
        ((2, 4, 50, 64), (2, 4, 50, 50), False),
        ((2, 4, 33, 96), (33, 45), False),
        ((2, 6, 40, 128), (1, 6, 40, 29), True),
        ((1, 2, 19, 200), (1, 1, 19, 19), False),
    ],
)
def test_sdpa_fp32_bool_mask_fwd_bwd(shape, mask_shape, enable_gqa):
    tp.manual_seed(123)
    B, Hq, Tq, D = shape
    Hkv = Hq // 2 if enable_gqa else Hq
    Tk = mask_shape[-1]

    q_base = tp.randn(B, Hq, Tq, D, device="cuda", dtype=tp.float32)
    k_base = tp.randn(B, Hkv, Tk, D, device="cuda", dtype=tp.float32)
    v_base = tp.randn(B, Hkv, Tk, D, device="cuda", dtype=tp.float32)
    go = tp.randn(B, Hq, Tq, D, device="cuda", dtype=tp.float32)

    # Block-causal style mask with at least one allowed key per row.
    raw = tp.rand(*mask_shape, device="cuda") > 0.45
    mask = raw.clone()
    mask[..., 0] = True

    q1 = q_base.clone().requires_grad_(True)
    k1 = k_base.clone().requires_grad_(True)
    v1 = v_base.clone().requires_grad_(True)
    o1 = _ref_masked_sdpa(q1, k1, v1, mask, enable_gqa=enable_gqa)
    o1.backward(go)

    q2 = q_base.clone().requires_grad_(True)
    k2 = k_base.clone().requires_grad_(True)
    v2 = v_base.clone().requires_grad_(True)
    o2 = _tiled_masked_sdpa(q2, k2, v2, mask, enable_gqa=enable_gqa)
    o2.backward(go)

    assert (o1 - o2).abs().max().item() < 2e-5
    assert (q1.grad - q2.grad).abs().max().item() < 5e-5
    assert (k1.grad - k2.grad).abs().max().item() < 5e-5
    assert (v1.grad - v2.grad).abs().max().item() < 5e-5


@pytest.mark.skipif(not tp.cuda.is_available(), reason="CUDA required")
def test_sdpa_fp32_all_masked_rows_zero_no_nan():
    tp.manual_seed(7)
    B, H, Tq, Tk, D = 2, 4, 70, 70, 48
    q_base = tp.randn(B, H, Tq, D, device="cuda", dtype=tp.float32)
    k_base = tp.randn(B, H, Tk, D, device="cuda", dtype=tp.float32)
    v_base = tp.randn(B, H, Tk, D, device="cuda", dtype=tp.float32)
    go = tp.randn(B, H, Tq, D, device="cuda", dtype=tp.float32)

    # First 5 rows and entire last tile completely masked out.
    mask = tp.tril(tp.ones(Tq, Tk, device="cuda", dtype=tp.bool)).view(1, 1, Tq, Tk)
    mask[:, :, :5, :] = False
    mask[:, :, 64:, :] = False

    q1 = q_base.clone().requires_grad_(True)
    k1 = k_base.clone().requires_grad_(True)
    v1 = v_base.clone().requires_grad_(True)
    o1 = _ref_masked_sdpa(q1, k1, v1, mask)
    o1.backward(go)

    q2 = q_base.clone().requires_grad_(True)
    k2 = k_base.clone().requires_grad_(True)
    v2 = v_base.clone().requires_grad_(True)
    o2 = _tiled_masked_sdpa(q2, k2, v2, mask)
    o2.backward(go)

    assert not tp.isnan(o2).any().item()
    assert not tp.isnan(q2.grad).any().item()
    assert not tp.isnan(k2.grad).any().item()
    assert not tp.isnan(v2.grad).any().item()
    assert o2[:, :, :5, :].abs().max().item() == 0.0
    assert o2[:, :, 64:, :].abs().max().item() == 0.0
    assert (o1 - o2).abs().max().item() < 2e-5
    assert (q1.grad - q2.grad).abs().max().item() < 5e-5
    assert (k1.grad - k2.grad).abs().max().item() < 5e-5
    assert (v1.grad - v2.grad).abs().max().item() < 5e-5


@pytest.mark.skipif(not tp.cuda.is_available(), reason="CUDA required")
def test_sdpa_fp32_additive_float_mask_and_strided_mask():
    tp.manual_seed(99)
    B, H, Tq, Tk, D = 3, 4, 65, 65, 48
    q_base = tp.randn(B, H, Tq, D, device="cuda", dtype=tp.float32)
    k_base = tp.randn(B, H, Tk, D, device="cuda", dtype=tp.float32)
    v_base = tp.randn(B, H, Tk, D, device="cuda", dtype=tp.float32)
    go = tp.randn(B, H, Tq, D, device="cuda", dtype=tp.float32)

    # Non-contiguous transposed additive float mask with -inf entries and a fully masked row.
    fmask_raw = tp.randn(1, 1, Tk, Tq, device="cuda", dtype=tp.float32) * 0.25
    fmask = fmask_raw.transpose(-1, -2)
    fmask = tp.where(
        tp.tril(tp.ones(Tq, Tk, device="cuda", dtype=tp.bool)).view(1, 1, Tq, Tk),
        fmask,
        tp.full((1, 1, Tq, Tk), -math.inf, device="cuda", dtype=tp.float32),
    )
    fmask[:, :, 0, :] = -math.inf

    q1 = q_base.clone().requires_grad_(True)
    k1 = k_base.clone().requires_grad_(True)
    v1 = v_base.clone().requires_grad_(True)
    o1 = _ref_masked_sdpa(q1, k1, v1, fmask, scale=0.1)
    o1.backward(go)

    q2 = q_base.clone().requires_grad_(True)
    k2 = k_base.clone().requires_grad_(True)
    v2 = v_base.clone().requires_grad_(True)
    o2 = _tiled_masked_sdpa(q2, k2, v2, fmask, scale=0.1)
    o2.backward(go)

    assert not tp.isnan(o2).any().item()
    assert not tp.isnan(q2.grad).any().item()
    assert (o1 - o2).abs().max().item() < 2e-5
    assert (q1.grad - q2.grad).abs().max().item() < 5e-5
    assert (k1.grad - k2.grad).abs().max().item() < 5e-5
    assert (v1.grad - v2.grad).abs().max().item() < 5e-5
