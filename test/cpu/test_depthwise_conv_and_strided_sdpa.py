# Copyright 2026 TensorPlay Authors
# SPDX-License-Identifier: Apache-2.0
"""Unit tests for CPU depthwise Conv2d SIMD fast path and strided CPU SDPA."""

import math
import numpy as np
import pytest
import tensorplay as tp
import tensorplay.nn.functional as F


def _reference_depthwise_conv2d(x, w, b, stride=(1, 1), padding=(0, 0), dilation=(1, 1)):
    """Float64 reference depthwise 2D convolution."""
    return F.conv2d(
        x.double(),
        w.double(),
        b.double() if b is not None else None,
        stride=stride,
        padding=padding,
        dilation=dilation,
        groups=x.shape[1],
    ).float()


@pytest.mark.parametrize(
    "shape,k,stride,padding,dilation,with_bias",
    [
        ((4, 128, 8, 8), 7, (1, 1), (3, 3), (1, 1), True),
        ((2, 16, 7, 7), 3, (1, 1), (1, 1), (1, 1), False),
        ((2, 8, 9, 15), 5, (1, 1), (2, 2), (1, 1), True),
        ((1, 8, 16, 17), 7, (2, 1), (3, 3), (1, 1), True),
        ((2, 12, 10, 24), 3, (1, 1), (2, 1), (2, 1), True),
        ((1, 4, 5, 3), 3, (1, 1), (1, 1), (1, 1), False),
        ((2, 8, 12, 33), 5, (1, 1), (0, 2), (1, 1), True),
    ],
)
def test_cpu_depthwise_conv2d_numerical_accuracy(
    shape, k, stride, padding, dilation, with_bias
):
    tp.manual_seed(17)
    n, c, h, w = shape
    x = tp.randn(n, c, h, w, dtype=tp.float32)
    weight = tp.randn(c, 1, k, k, dtype=tp.float32)
    bias = tp.randn(c, dtype=tp.float32) if with_bias else None

    out = F.conv2d(
        x,
        weight,
        bias,
        stride=stride,
        padding=padding,
        dilation=dilation,
        groups=c,
    )
    ref = _reference_depthwise_conv2d(
        x, weight, bias, stride=stride, padding=padding, dilation=dilation
    )
    assert out.shape == ref.shape
    max_diff = (out - ref).abs().max().item()
    assert max_diff < 1e-4, f"max_diff={max_diff} for shape={shape} k={k}"


@pytest.mark.parametrize("is_causal", [False, True])
@pytest.mark.parametrize("use_mask", [False, True])
def test_cpu_sdpa_strided_qkv_matches_contiguous(is_causal, use_mask):
    if is_causal and use_mask:
        pytest.skip("causal and explicit mask are mutually exclusive")
    tp.manual_seed(23)
    B, N, H, D = 4, 64, 4, 32
    qkv = tp.randn(B, N, 3, H, D, dtype=tp.float32).permute(2, 0, 3, 1, 4)
    q_s, k_s, v_s = qkv[0], qkv[1], qkv[2]
    assert not q_s.is_contiguous()
    assert q_s.stride(-1) == 1

    mask = tp.randn(1, 1, N, N, dtype=tp.float32) * 0.1 if use_mask else None
    out_strided = F.scaled_dot_product_attention(
        q_s, k_s, v_s, attn_mask=mask, is_causal=is_causal
    )
    out_contig = F.scaled_dot_product_attention(
        q_s.contiguous(),
        k_s.contiguous(),
        v_s.contiguous(),
        attn_mask=mask,
        is_causal=is_causal,
    )
    max_diff = (out_strided - out_contig).abs().max().item()
    assert max_diff < 1e-5, f"max_diff={max_diff}"

    # Verify against explicit math reference
    scale = 1.0 / math.sqrt(float(D))
    scores = tp.matmul(q_s.contiguous(), k_s.contiguous().transpose(-2, -1)) * scale
    if is_causal:
        cmask = tp.triu(tp.ones((N, N), dtype=tp.bool), diagonal=1)
        scores = scores.masked_fill(cmask, float("-inf"))
    if mask is not None:
        scores = scores + mask
    probs = F.softmax(scores, dim=-1)
    ref = tp.matmul(probs, v_s.contiguous())
    assert (out_strided - ref).abs().max().item() < 1e-5


def test_cpu_sdpa_multi_block_and_gqa_strided():
    tp.manual_seed(31)
    B, T, H, Hkv, D = 2, 600, 4, 2, 32
    q_buf = tp.randn(B, T, H, D, dtype=tp.float32).transpose(1, 2)
    k_buf = tp.randn(B, T, Hkv, D, dtype=tp.float32).transpose(1, 2)
    v_buf = tp.randn(B, T, Hkv, D, dtype=tp.float32).transpose(1, 2)
    assert not q_buf.is_contiguous()

    out = F.scaled_dot_product_attention(
        q_buf, k_buf, v_buf, is_causal=True, enable_gqa=True
    )
    ref = F.scaled_dot_product_attention(
        q_buf.contiguous(),
        k_buf.contiguous(),
        v_buf.contiguous(),
        is_causal=True,
        enable_gqa=True,
    )
    assert (out - ref).abs().max().item() < 1e-5


@pytest.mark.parametrize("shape", [(2, 4, 128, 128), (3, 17), (5, 8), (1, 1), (13,)])
@pytest.mark.parametrize("keepdim", [False, True])
def test_cpu_logsumexp_lastdim_numerical_and_edge_cases(shape, keepdim):
    tp.manual_seed(41)
    x = tp.randn(*shape, dtype=tp.float32) * 5.0
    out = tp.logsumexp(x, dim=-1, keepdim=keepdim)
    ref = tp.logsumexp(x.double(), dim=-1, keepdim=keepdim).float()
    assert out.shape == ref.shape
    assert (out - ref).abs().max().item() < 1e-4


def test_cpu_logsumexp_causal_inf_and_nan():
    # Causal upper-triangular -inf pattern + all -inf + +inf + NaN rows
    x = tp.tensor(
        [
            [1.0, -float("inf"), -float("inf"), -float("inf"), -float("inf"), -float("inf"), -float("inf"), -float("inf"), -float("inf")],
            [-float("inf")] * 9,
            [0.0, 1.0, float("inf"), 2.0, 3.0, 4.0, 5.0, 6.0, 7.0],
            [0.0, float("nan"), 1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0],
            [float("inf"), float("nan"), -float("inf"), 0.0, 0.0, 0.0, 0.0, 0.0, 0.0],
        ],
        dtype=tp.float32,
    )
    out = tp.logsumexp(x, dim=-1)
    assert abs(out[0].item() - 1.0) < 1e-5
    assert math.isinf(out[1].item()) and out[1].item() < 0
    assert math.isinf(out[2].item()) and out[2].item() > 0
    assert math.isnan(out[3].item())
    assert math.isnan(out[4].item())


def test_tensor_method_optional_overload_dispatch():
    # Exercises overloaded 0-min-arity Tensor methods (clamp / sum / mean)
    # with scalar, tensor, positional, and keyword arguments.
    x = tp.tensor([-2.0, -0.5, 0.5, 3.0], dtype=tp.float32)
    assert tp.allclose(x.clamp(min=0.0), tp.tensor([0.0, 0.0, 0.5, 3.0]))
    assert tp.allclose(x.clamp(max=1.0), tp.tensor([-2.0, -0.5, 0.5, 1.0]))
    assert tp.allclose(x.clamp(-1.0, 2.0), tp.tensor([-1.0, -0.5, 0.5, 2.0]))
    lo = tp.tensor([-1.0, -1.0, 0.0, 0.0], dtype=tp.float32)
    hi = tp.tensor([1.0, 1.0, 1.0, 2.0], dtype=tp.float32)
    assert tp.allclose(x.clamp(min=lo), tp.tensor([-1.0, -0.5, 0.5, 3.0]))
    assert tp.allclose(x.clamp(lo, hi), tp.tensor([-1.0, -0.5, 0.5, 2.0]))
    assert abs(x.sum().item() - 1.0) < 1e-6
    assert abs(x.reshape(2, 2).sum(dim=-1, keepdim=True)[0, 0].item() - (-2.5)) < 1e-6


def test_cpu_exp_f32_avx2_and_special_values():
    xs = tp.linspace(-20.0, 20.0, 4099, dtype=tp.float32)
    got = tp.exp(xs)
    ref = np.exp(xs.numpy())
    np.testing.assert_allclose(got.numpy(), ref, rtol=1e-6, atol=1e-6)

    special = tp.tensor(
        [-float("inf"), -120.0, -95.0, -87.34, -0.0, 0.0, 1.0, 88.37, 100.0, float("inf"), float("nan")],
        dtype=tp.float32,
    )
    out = tp.exp(special)
    vals = out.numpy()
    assert vals[0] == 0.0 and vals[1] == 0.0
    assert abs(vals[2] - math.exp(-95.0)) <= 1e-44
    assert abs(vals[4] - 1.0) < 1e-6 and abs(vals[5] - 1.0) < 1e-6
    assert math.isinf(vals[8]) and vals[8] > 0
    assert math.isinf(vals[9]) and vals[9] > 0
    assert math.isnan(vals[10])


def test_cpu_batch_parallel_matmul_and_bmm_transposed():
    tp.manual_seed(7)
    q = tp.randn(2, 4, 128, 32, dtype=tp.float32)
    k = tp.randn(2, 4, 128, 32, dtype=tp.float32)
    v = tp.randn(2, 4, 128, 32, dtype=tp.float32)
    s = tp.matmul(q, k.transpose(-2, -1))
    s_ref = np.matmul(q.numpy(), np.swapaxes(k.numpy(), -2, -1))
    np.testing.assert_allclose(s.numpy(), s_ref, rtol=1e-4, atol=1e-4)

    o = tp.matmul(s, v)
    o_ref = np.matmul(s_ref, v.numpy())
    np.testing.assert_allclose(o.numpy(), o_ref, rtol=1e-4, atol=1e-4)

    b1 = q.reshape(8, 128, 32)
    b2 = k.reshape(8, 128, 32).transpose(-2, -1)
    bo = tp.bmm(b1, b2)
    np.testing.assert_allclose(bo.numpy(), s_ref.reshape(8, 128, 128), rtol=1e-4, atol=1e-4)



