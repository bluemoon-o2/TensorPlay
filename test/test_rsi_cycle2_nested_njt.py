"""End-to-end tests for jagged NestedTensor (NJT), varlen FlashAttention-2
SDPA, full Transformer block autograd, and direct CUDA jagged/padded kernels.
"""

import pytest

import tensorplay as tp
import tensorplay.nn as nn
import tensorplay.nn.functional as F
from tensorplay.nested import (
    as_nested_tensor,
    nested_tensor,
    nested_tensor_from_jagged,
    to_padded_tensor,
)
from tensorplay.nested._internal import (
    NestedTensor,
    jagged_to_padded_dense,
    padded_dense_to_jagged,
)


def _devices():
    devs = ["cpu"]
    if tp.cuda.is_available():
        devs.append("cuda")
    return devs


# ----------------------------------------------------------------------
# Construction, metadata, lifecycle, unbind, to_padded_tensor
# ----------------------------------------------------------------------


@pytest.mark.parametrize("device", _devices())
def test_njt_construction_accessors_and_lifecycle(device):
    parts = [
        tp.randn(3, 8, device=device),
        tp.randn(5, 8, device=device),
        tp.randn(2, 8, device=device),
    ]
    nt = nested_tensor(parts, layout=tp.jagged, requires_grad=True)
    assert isinstance(nt, NestedTensor)
    assert nt.is_nested
    assert nt.is_nested()
    assert tp.is_nested(nt)
    assert nt.layout == tp.jagged
    assert nt.dim() == 3
    assert nt.size(0) == 3
    assert nt.size(1) == 5
    assert nt.size(2) == 8
    assert nt.size(-1) == 8
    assert nt.numel() == (3 + 5 + 2) * 8
    assert nt.is_contiguous()
    assert nt.requires_grad
    assert nt.is_leaf
    assert nt.offsets().tolist() == [0, 3, 8, 10]
    assert nt.lengths() is None
    assert tuple(nt.values().shape) == (10, 8)

    # unbind matches original constituents
    unbound = nt.unbind(0)
    assert len(unbound) == 3
    for u, orig in zip(unbound, parts):
        assert tp.allclose(u, orig)

    # clone / detach / to / contiguous
    cloned = nt.clone()
    assert isinstance(cloned, NestedTensor)
    assert tp.allclose(cloned.values(), nt.values())
    detached = nt.detach()
    assert isinstance(detached, NestedTensor)
    assert not detached.requires_grad
    nt64 = nt.to(tp.float64)
    assert isinstance(nt64, NestedTensor)
    assert nt64.dtype == tp.float64
    assert nt64.offsets().dtype == tp.int64
    assert nt64.device == nt.device
    assert nt.contiguous() is nt

    # nested_tensor_from_jagged with explicit min/max seqlen hints
    vals = tp.cat(parts, dim=0).detach().requires_grad_(True)
    offs = tp.tensor([0, 3, 8, 10], dtype=tp.int64, device=device)
    nt2 = nested_tensor_from_jagged(vals, offs, min_seqlen=2, max_seqlen=5)
    assert isinstance(nt2, NestedTensor)
    assert nt2._maybe_min_seqlen == 2
    assert nt2._maybe_max_seqlen == 5
    assert nt2.requires_grad
    assert nt2.values() is vals

    # as_nested_tensor preserves autograd history back to constituent leaves
    leaf_parts = [p.detach().clone().requires_grad_(True) for p in parts]
    nt_hist = as_nested_tensor(leaf_parts, layout=tp.jagged)
    assert isinstance(nt_hist, NestedTensor)
    assert not nt_hist.is_leaf
    (nt_hist.values() * 2.0).sum().backward()
    for lp in leaf_parts:
        assert lp.grad is not None
        assert tp.allclose(lp.grad, tp.full_like(lp, 2.0))


@pytest.mark.parametrize("device", _devices())
def test_njt_to_padded_tensor_and_autograd(device):
    tp.manual_seed(11)
    lens = [3, 6, 2]
    D = 5
    vals = tp.randn(sum(lens), D, device=device, requires_grad=True)
    offs = tp.tensor([0, 3, 9, 11], dtype=tp.int64, device=device)
    nt = nested_tensor_from_jagged(vals, offs, min_seqlen=2, max_seqlen=6)

    padded = nt.to_padded_tensor(-2.5)
    assert tuple(padded.shape) == (3, 6, D)
    assert tp.allclose(padded[0, :3], vals[0:3])
    assert tp.allclose(padded[0, 3:], tp.full((3, D), -2.5, device=device))
    assert tp.allclose(padded[1, :6], vals[3:9])
    assert tp.allclose(padded[2, :2], vals[9:11])
    assert tp.allclose(padded[2, 2:], tp.full((4, D), -2.5, device=device))

    # Module-level to_padded_tensor with explicit output_size
    padded_big = to_padded_tensor(nt, 0.0, output_size=(3, 8, D))
    assert tuple(padded_big.shape) == (3, 8, D)
    assert tp.allclose(padded_big[:, :6], nt.to_padded_tensor(0.0))
    assert tp.allclose(padded_big[:, 6:], tp.zeros((3, 2, D), device=device))

    # Differentiability through to_padded_tensor
    weight = tp.randn(3, 6, D, device=device)
    loss = (padded * weight).sum()
    loss.backward()
    assert vals.grad is not None
    expected_grad = tp.cat([weight[0, :3], weight[1, :6], weight[2, :2]], dim=0)
    assert tp.allclose(vals.grad, expected_grad, atol=1e-5, rtol=1e-5)
    assert nt.grad is not None
    assert tp.allclose(nt.grad.values(), expected_grad, atol=1e-5, rtol=1e-5)


# ----------------------------------------------------------------------
# Pointwise, transpose, reshape/view, matmul, reductions
# ----------------------------------------------------------------------


@pytest.mark.parametrize("device", _devices())
def test_njt_pointwise_transpose_view_and_matmul(device):
    tp.manual_seed(23)
    lens = [4, 7, 3]
    D = 16
    vals_a = tp.randn(sum(lens), D, device=device, requires_grad=True)
    vals_b = tp.randn(sum(lens), D, device=device, requires_grad=True)
    offs = tp.tensor([0, 4, 11, 14], dtype=tp.int64, device=device)
    a = nested_tensor_from_jagged(vals_a, offs, min_seqlen=3, max_seqlen=7)
    b = nested_tensor_from_jagged(vals_b, offs, min_seqlen=3, max_seqlen=7)

    # Unary ops
    for fn in (
        F.relu,
        F.gelu,
        F.silu,
        tp.sigmoid,
        tp.tanh,
        tp.exp,
        tp.neg,
        tp.abs,
        tp.sin,
        tp.cos,
    ):
        out = fn(a)
        assert isinstance(out, NestedTensor)
        assert tp.allclose(out.values(), fn(vals_a), atol=1e-5, rtol=1e-5)

    pos = a.abs() + 1.0
    assert tp.allclose(tp.log(pos).values(), tp.log(pos.values()), atol=1e-5)
    assert tp.allclose(tp.sqrt(pos).values(), tp.sqrt(pos.values()), atol=1e-5)
    assert tp.allclose(tp.rsqrt(pos).values(), tp.rsqrt(pos.values()), atol=1e-5)

    # Binary ops: NJT+scalar, NJT+NJT, NJT+trailing dense, NJT+batch dense
    assert tp.allclose((a + 2.5).values(), vals_a + 2.5)
    assert tp.allclose((2.5 - a).values(), 2.5 - vals_a)
    assert tp.allclose((a * b).values(), vals_a * vals_b)
    assert tp.allclose((a / (b.abs() + 1.0)).values(), vals_a / (vals_b.abs() + 1.0))
    assert tp.allclose(tp.pow(pos, 2.0).values(), tp.pow(pos.values(), 2.0))
    assert tp.allclose(tp.maximum(a, b).values(), tp.maximum(vals_a, vals_b))
    assert tp.allclose(tp.minimum(a, b).values(), tp.minimum(vals_a, vals_b))

    bias = tp.randn(D, device=device)
    assert tp.allclose((a + bias).values(), vals_a + bias)

    batch_scale = tp.randn(3, 1, D, device=device)
    scaled = a * batch_scale
    assert isinstance(scaled, NestedTensor)
    for i, u in enumerate(scaled.unbind(0)):
        assert tp.allclose(u, a.unbind(0)[i] * batch_scale[i], atol=1e-5)

    # Zero-copy reshape/view + transpose [B, j, H, D_h] <-> [B, H, j, D_h]
    H, D_h = 4, 4
    reshaped = a.reshape(3, -1, H, D_h)
    assert isinstance(reshaped, NestedTensor)
    assert reshaped._ragged_idx == 1
    assert tuple(reshaped.values().shape) == (sum(lens), H, D_h)

    transposed = reshaped.transpose(1, 2)
    assert isinstance(transposed, NestedTensor)
    assert transposed._ragged_idx == 2
    assert transposed.size(1) == H
    assert transposed.size(3) == D_h
    assert tuple(transposed.values().shape) == (H, sum(lens), D_h)

    roundtrip = transposed.transpose(1, 2)
    assert roundtrip._ragged_idx == 1
    assert roundtrip.is_contiguous()
    assert tp.allclose(roundtrip.values(), reshaped.values())

    # Matmul: NJT @ dense (2D and 3D) and NJT @ NJT
    w2d = tp.randn(D, 10, device=device)
    m2d = tp.matmul(a, w2d)
    assert isinstance(m2d, NestedTensor)
    assert tp.allclose(m2d.values(), tp.matmul(vals_a, w2d), atol=1e-5)

    w3d = tp.randn(3, D, 6, device=device)
    m3d = tp.matmul(a, w3d)
    assert isinstance(m3d, NestedTensor)
    for i, u in enumerate(m3d.unbind(0)):
        assert tp.allclose(u, tp.matmul(a.unbind(0)[i], w3d[i]), atol=1e-5)

    # NJT @ NJT contracting over ragged dim: (B, D, j) @ (B, j, D) -> (B, D, D)
    a_t = a.transpose(1, 2)  # [B, D, j], ragged_idx=2
    gram = tp.matmul(a_t, b)
    assert not isinstance(gram, NestedTensor)
    assert tuple(gram.shape) == (3, D, D)
    for i in range(3):
        expected = tp.matmul(a.unbind(0)[i].transpose(0, 1), b.unbind(0)[i])
        assert tp.allclose(gram[i], expected, atol=1e-4, rtol=1e-4)

    # Sum / mean reductions
    assert tp.allclose(a.sum(), vals_a.sum(), atol=1e-5)
    assert tp.allclose(a.mean(), vals_a.mean(), atol=1e-5)
    s_last = a.sum(dim=-1)
    assert isinstance(s_last, NestedTensor)
    assert tp.allclose(s_last.values(), vals_a.sum(dim=-1), atol=1e-5)


# ----------------------------------------------------------------------
# Softmax on non-ragged AND ragged dims + backward
# ----------------------------------------------------------------------


@pytest.mark.parametrize("device", _devices())
@pytest.mark.parametrize("dim", [1, 2, -1])
def test_njt_softmax_ragged_and_non_ragged_backward(device, dim):
    tp.manual_seed(31)
    lens = [3, 6, 4]
    D = 5
    parts_ref = [
        tp.randn(s, D, device=device, requires_grad=True) for s in lens
    ]
    vals = tp.cat([p.detach() for p in parts_ref], dim=0).requires_grad_(True)
    offs = tp.tensor([0, 3, 9, 13], dtype=tp.int64, device=device)
    nt = nested_tensor_from_jagged(vals, offs, min_seqlen=3, max_seqlen=6)

    out_nt = F.softmax(nt, dim=dim)
    assert isinstance(out_nt, NestedTensor)

    # Weight tensor for non-trivial scalar loss (softmax sum is constant 1!)
    w_parts = [tp.randn(s, D, device=device) for s in lens]
    w_nt = nested_tensor_from_jagged(tp.cat(w_parts, dim=0), offs)
    loss_nt = (out_nt * w_nt).sum()
    loss_nt.backward()

    # Exact per-sequence dense reference
    ref_dim = (dim + 3 if dim < 0 else dim) - 1
    ref_outs = [F.softmax(p, dim=ref_dim) for p in parts_ref]
    loss_ref = sum((ro * wp).sum() for ro, wp in zip(ref_outs, w_parts))
    loss_ref.backward()

    for u, ro in zip(out_nt.unbind(0), ref_outs):
        assert tp.allclose(u, ro, atol=1e-5, rtol=1e-5)

    ref_grad = tp.cat([p.grad for p in parts_ref], dim=0)
    assert vals.grad is not None
    assert tp.allclose(vals.grad, ref_grad, atol=1e-5, rtol=1e-5)


# ----------------------------------------------------------------------
# Full Transformer Block on NJT + Varlen FlashAttention-2 SDPA + Backward
# ----------------------------------------------------------------------


def _run_transformer_block_reference(
    x_parts,
    norm1_w,
    q_w,
    q_b,
    k_w,
    k_b,
    v_w,
    v_b,
    o_w,
    o_b,
    ln_w,
    ln_b,
    ff1_w,
    ff1_b,
    ff2_w,
    ff2_b,
    n_heads,
    n_kv_heads,
    head_dim,
    is_causal,
    act_fn,
):
    outs = []
    enable_gqa = n_heads != n_kv_heads
    for x in x_parts:
        s = x.size(0)
        h = F.rms_norm(x, (x.size(-1),), norm1_w, eps=1e-5)
        q = F.linear(h, q_w, q_b).reshape(1, s, n_heads, head_dim).transpose(1, 2)
        k = F.linear(h, k_w, k_b).reshape(1, s, n_kv_heads, head_dim).transpose(1, 2)
        v = F.linear(h, v_w, v_b).reshape(1, s, n_kv_heads, head_dim).transpose(1, 2)
        attn = F.scaled_dot_product_attention(
            q, k, v, is_causal=is_causal, enable_gqa=enable_gqa
        )
        attn = attn.transpose(1, 2).reshape(s, n_heads * head_dim)
        x1 = x + F.linear(attn, o_w, o_b)
        h2 = F.layer_norm(x1, (x1.size(-1),), ln_w, ln_b, eps=1e-5)
        ff = F.linear(act_fn(F.linear(h2, ff1_w, ff1_b)), ff2_w, ff2_b)
        outs.append(x1 + ff)
    return outs


def _run_transformer_block_njt(
    x_nt,
    norm1_w,
    q_w,
    q_b,
    k_w,
    k_b,
    v_w,
    v_b,
    o_w,
    o_b,
    ln_w,
    ln_b,
    ff1_w,
    ff1_b,
    ff2_w,
    ff2_b,
    n_heads,
    n_kv_heads,
    head_dim,
    is_causal,
    act_fn,
):
    B = x_nt.size(0)
    D = x_nt.size(-1)
    enable_gqa = n_heads != n_kv_heads
    h = F.rms_norm(x_nt, (D,), norm1_w, eps=1e-5)
    q = F.linear(h, q_w, q_b).reshape(B, -1, n_heads, head_dim).transpose(1, 2)
    k = F.linear(h, k_w, k_b).reshape(B, -1, n_kv_heads, head_dim).transpose(1, 2)
    v = F.linear(h, v_w, v_b).reshape(B, -1, n_kv_heads, head_dim).transpose(1, 2)
    attn = F.scaled_dot_product_attention(
        q, k, v, is_causal=is_causal, enable_gqa=enable_gqa
    )
    attn = attn.transpose(1, 2).reshape(B, -1, n_heads * head_dim)
    x1 = x_nt + F.linear(attn, o_w, o_b)
    h2 = F.layer_norm(x1, (D,), ln_w, ln_b, eps=1e-5)
    ff = F.linear(act_fn(F.linear(h2, ff1_w, ff1_b)), ff2_w, ff2_b)
    return x1 + ff


_TRANSFORMER_CASES = [
    ("cpu", tp.float32, False, 4, 4, F.gelu),
    ("cpu", tp.float32, True, 4, 2, F.silu),
]
if tp.cuda.is_available():
    _TRANSFORMER_CASES.extend(
        [
            ("cuda", tp.float16, False, 4, 4, F.gelu),
            ("cuda", tp.float16, True, 4, 2, F.silu),
            ("cuda", tp.bfloat16, False, 4, 4, F.relu),
            ("cuda", tp.bfloat16, True, 4, 2, F.gelu),
        ]
    )


@pytest.mark.parametrize(
    "device,dtype,is_causal,n_heads,n_kv_heads,act_fn",
    _TRANSFORMER_CASES,
)
def test_njt_transformer_block_end_to_end_with_varlen_fa2(
    device, dtype, is_causal, n_heads, n_kv_heads, act_fn
):
    tp.manual_seed(101)
    lens = [5, 11, 7, 4]
    head_dim = 32
    d_model = n_heads * head_dim
    d_kv = n_kv_heads * head_dim
    d_ff = d_model * 2

    def make_param(shape, scale=0.1):
        t = (tp.randn(*shape, device=device, dtype=tp.float32) * scale).to(dtype)
        return t.detach().clone().requires_grad_(True)

    # Shared initial weights cloned for NJT vs per-sequence reference.
    base_params = [
        tp.ones(d_model, device=device, dtype=dtype),
        make_param((d_model, d_model)),
        make_param((d_model,)),
        make_param((d_kv, d_model)),
        make_param((d_kv,)),
        make_param((d_kv, d_model)),
        make_param((d_kv,)),
        make_param((d_model, d_model)),
        make_param((d_model,)),
        tp.ones(d_model, device=device, dtype=dtype),
        tp.zeros(d_model, device=device, dtype=dtype),
        make_param((d_ff, d_model)),
        make_param((d_ff,)),
        make_param((d_model, d_ff)),
        make_param((d_model,)),
    ]
    njt_params = [p.detach().clone().requires_grad_(True) for p in base_params]
    ref_params = [p.detach().clone().requires_grad_(True) for p in base_params]

    base_parts = [
        (tp.randn(s, d_model, device=device, dtype=tp.float32) * 0.2).to(dtype)
        for s in lens
    ]
    grad_weights = [
        (tp.randn(s, d_model, device=device, dtype=tp.float32) * 0.2).to(dtype)
        for s in lens
    ]

    # NJT forward + backward
    vals_in = tp.cat(base_parts, dim=0).detach().clone().requires_grad_(True)
    offs = tp.tensor([0, 5, 16, 23, 27], dtype=tp.int64, device=device)
    x_nt = nested_tensor_from_jagged(
        vals_in, offs, min_seqlen=min(lens), max_seqlen=max(lens)
    )
    out_nt = _run_transformer_block_njt(
        x_nt, *njt_params, n_heads, n_kv_heads, head_dim, is_causal, act_fn
    )
    assert isinstance(out_nt, NestedTensor)
    w_nt = nested_tensor_from_jagged(tp.cat(grad_weights, dim=0), offs)
    loss_nt = (out_nt.float() * w_nt.float()).sum()
    loss_nt.backward()

    # Exact per-sequence dense reference forward + backward
    ref_parts = [p.detach().clone().requires_grad_(True) for p in base_parts]
    ref_outs = _run_transformer_block_reference(
        ref_parts, *ref_params, n_heads, n_kv_heads, head_dim, is_causal, act_fn
    )
    loss_ref = sum(
        (ro.float() * gw.float()).sum() for ro, gw in zip(ref_outs, grad_weights)
    )
    loss_ref.backward()

    if dtype == tp.float32:
        atol, rtol = 1e-4, 1e-4
    elif dtype == tp.float16:
        atol, rtol = 2e-2, 2e-2
    else:  # bfloat16
        atol, rtol = 5e-2, 5e-2

    # Verify outputs
    for u, ro in zip(out_nt.unbind(0), ref_outs):
        assert tp.allclose(u.float(), ro.float(), atol=atol, rtol=rtol)

    # Verify input gradient
    ref_dx = tp.cat([p.grad for p in ref_parts], dim=0)
    assert vals_in.grad is not None
    assert tp.allclose(vals_in.grad.float(), ref_dx.float(), atol=atol, rtol=rtol)

    # Verify every parameter gradient (RMSNorm, Q/K/V/O, LayerNorm, FFN)
    for idx, (np_param, rp_param) in enumerate(zip(njt_params, ref_params)):
        assert np_param.grad is not None, f"param {idx} missing NJT grad"
        assert rp_param.grad is not None, f"param {idx} missing ref grad"
        assert tp.allclose(
            np_param.grad.float(), rp_param.grad.float(), atol=atol, rtol=rtol
        ), f"param {idx} grad mismatch"


# ----------------------------------------------------------------------
# Direct _C._jagged_to_padded_dense_forward & _padded_dense_to_jagged_forward
# ----------------------------------------------------------------------


@pytest.mark.parametrize("dtype", [tp.float32, tp.float16, tp.bfloat16, tp.int64, tp.bool])
def test_cpu_jagged_padded_kernels_direct(dtype):
    lens = [0, 4, 2, 0, 5]
    offs = tp.tensor([0, 0, 4, 6, 6, 11], dtype=tp.int64)
    total = sum(lens)
    D = 6
    if dtype == tp.bool:
        vals = tp.arange(0, total * D).reshape(total, D) % 2 == 0
        pad_val = 1.0
    elif dtype == tp.int64:
        vals = tp.arange(1, total * D + 1, dtype=tp.int64).reshape(total, D)
        pad_val = -7.0
    else:
        vals = tp.arange(1, total * D + 1, dtype=tp.float32).reshape(total, D).to(dtype)
        pad_val = -3.5

    max_len = 6
    padded = tp._C._jagged_to_padded_dense_forward(vals, [offs], [max_len], pad_val)
    assert tuple(padded.shape) == (5, max_len, D)
    assert padded.dtype == dtype

    unpadded_explicit = tp._C._padded_dense_to_jagged_forward(padded, [offs], total)
    unpadded_inferred = tp._C._padded_dense_to_jagged_forward(padded, [offs], None)
    assert tp.equal(unpadded_explicit, vals)
    assert tp.equal(unpadded_inferred, vals)


@pytest.mark.skipif(not tp.cuda.is_available(), reason="CUDA unavailable")
@pytest.mark.parametrize("dtype", [tp.float32, tp.float16, tp.bfloat16, tp.int64, tp.bool])
def test_cuda_jagged_padded_kernels_direct(dtype):
    lens = [0, 5, 3, 0, 7]
    offs_cpu = tp.tensor([0, 0, 5, 8, 8, 15], dtype=tp.int64)
    offs_cuda = offs_cpu.cuda()
    total = sum(lens)
    D = 12
    if dtype == tp.bool:
        vals_cpu = tp.arange(0, total * D).reshape(total, D) % 3 == 0
        pad_val = 1.0
    elif dtype == tp.int64:
        vals_cpu = tp.arange(1, total * D + 1, dtype=tp.int64).reshape(total, D)
        pad_val = -9.0
    else:
        vals_cpu = (
            tp.arange(1, total * D + 1, dtype=tp.float32).reshape(total, D).to(dtype)
        )
        pad_val = -2.5
    vals_cuda = vals_cpu.cuda()

    # Exact match against CPU kernel across padding, empty sequences, and truncation
    for max_len in (8, 4):
        padded_cuda = tp._C._jagged_to_padded_dense_forward(
            vals_cuda, [offs_cuda], [max_len], pad_val
        )
        padded_cpu = tp._C._jagged_to_padded_dense_forward(
            vals_cpu, [offs_cpu], [max_len], pad_val
        )
        assert padded_cuda.device.type == "cuda"
        assert padded_cuda.dtype == dtype
        assert tuple(padded_cuda.shape) == tuple(padded_cpu.shape)
        assert tp.equal(padded_cuda.cpu(), padded_cpu)

    # Round-trip with explicit total_L (zero D2H sync) AND inferred total_L (None)
    padded_full = tp._C._jagged_to_padded_dense_forward(
        vals_cuda, [offs_cuda], [8], pad_val
    )
    unpadded_explicit = tp._C._padded_dense_to_jagged_forward(
        padded_full, [offs_cuda], total
    )
    unpadded_inferred = tp._C._padded_dense_to_jagged_forward(
        padded_full, [offs_cuda], None
    )
    assert unpadded_explicit.device.type == "cuda"
    assert unpadded_inferred.device.type == "cuda"
    assert tp.equal(unpadded_explicit.cpu(), vals_cpu)
    assert tp.equal(unpadded_inferred.cpu(), vals_cpu)


@pytest.mark.parametrize("device", _devices())
def test_jagged_padded_autograd_roundtrip(device):
    tp.manual_seed(42)
    lens = [4, 2, 6]
    total = sum(lens)
    D = 7
    offs = tp.tensor([0, 4, 6, 12], dtype=tp.int64, device=device)
    vals = tp.randn(total, D, device=device, requires_grad=True)

    padded = jagged_to_padded_dense(vals, offs, max_length=6, padding_value=0.0)
    repacked = padded_dense_to_jagged(padded * 3.0, offs, total_L=total)
    w = tp.randn(total, D, device=device)
    loss = (repacked * w).sum()
    loss.backward()

    assert tp.allclose(repacked, vals * 3.0, atol=1e-5)
    assert vals.grad is not None
    assert tp.allclose(vals.grad, w * 3.0, atol=1e-5)
