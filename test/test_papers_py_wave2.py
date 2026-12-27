"""Regression tests for Wave 2 Python API, distributions, sparse, rotary, AO, RMSNorm & export fixes."""

from __future__ import annotations

import warnings

import pytest

import tensorplay as tp
import tensorplay.nn as nn
from tensorplay.ao.quantization import (
    float8_weight_only,
    int4_weight_only,
    quantize_,
)

DEVICES = ["cpu"] + (["cuda"] if tp.cuda.is_available() else [])


@pytest.mark.parametrize("device", DEVICES)
def test_distributions_compile_with_default_validate_args(device):
    """Categorical and Normal log_prob compile cleanly with default validate_args=True."""
    f_cat = tp.compile(
        lambda logits, acts: tp.distributions.Categorical(logits=logits)
        .log_prob(acts)
        .mean()
    )
    logits = tp.randn(8, 3, device=device, requires_grad=True)
    acts = tp.randint(0, 3, (8,), device=device)
    out_c = f_cat(logits, acts)
    out_c.backward()
    assert logits.grad is not None
    ref_c = tp.distributions.Categorical(logits=logits.detach()).log_prob(acts).mean()
    assert tp.allclose(out_c, ref_c, atol=1e-5)

    f_norm = tp.compile(
        lambda loc, scale, val: tp.distributions.Normal(loc, scale).log_prob(val).mean()
    )
    loc = tp.randn(8, 2, device=device, requires_grad=True)
    scale = tp.ones(8, 2, device=device, requires_grad=True)
    val = tp.randn(8, 2, device=device)
    out_n = f_norm(loc, scale, val)
    out_n.backward()
    assert loc.grad is not None and scale.grad is not None
    ref_n = tp.distributions.Normal(loc.detach(), scale.detach()).log_prob(val).mean()
    assert tp.allclose(out_n, ref_n, atol=1e-5)


@pytest.mark.parametrize("device", DEVICES)
def test_sparse_coo_mm_returns_dense_and_compiles(device):
    """tp.sparse.mm(coo, dense) returns a dense tensor and tp.compile handles sparse.mm via break."""
    dense_adj = tp.tensor([[0.0, 1.0], [1.0, 0.0]], device=device)
    sp_coo = dense_adj.to_sparse().coalesce()
    rhs = tp.randn(2, 4, device=device, requires_grad=True)
    out = tp.sparse.mm(sp_coo, rhs)
    assert not out.is_sparse
    assert tp.allclose(out, dense_adj @ rhs, atol=1e-5)
    (out + tp.ones(4, device=device)).sum().backward()
    assert rhs.grad is not None

    sp_csr = tp.eye(6, device=device).to_sparse_csr()
    x = tp.randn(6, 4, device=device, requires_grad=True)
    w = tp.randn(4, 3, device=device, requires_grad=True)
    cfn = tp.compile(lambda feat, weight: tp.sparse.mm(sp_csr, feat @ weight).relu().sum())
    loss = cfn(x, w)
    loss.backward()
    assert x.grad is not None and w.grad is not None


@pytest.mark.skipif(not tp.cuda.is_available(), reason="CUDA required")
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


@pytest.mark.parametrize("device", DEVICES)
def test_int4_weight_only_handles_1d_3d_4d_activations(device):
    """int4_weight_only flattens arbitrary leading dims and restores output shape."""
    lin = nn.Linear(64, 32, bias=True).to(device)
    x3 = tp.randn(2, 8, 64, device=device)
    ref3 = lin(x3)
    quantize_(lin, int4_weight_only(groupsize=32))

    y3 = lin(x3)
    assert tuple(y3.shape) == (2, 8, 32)
    cos = float((y3.flatten() * ref3.flatten()).sum() / (y3.norm() * ref3.norm()))
    assert cos > 0.98
    assert tuple(lin(tp.randn(64, device=device)).shape) == (32,)
    assert tuple(lin(tp.randn(2, 3, 4, 64, device=device)).shape) == (2, 3, 4, 32)


@pytest.mark.parametrize("device", DEVICES)
def test_export_rmsnorm_static_and_dynamic(device):
    """tp.export.export works cleanly on tp.nn.RMSNorm without symbolic bool TraceError."""
    mod = nn.RMSNorm(32).to(device)
    x = tp.randn(2, 8, 32, device=device)
    ep = tp.export.export(mod, (x,))
    assert tp.allclose(ep(x), mod(x), atol=1e-5)

    bdim = tp.export.Dim("batch", min=1, max=16)
    ep_dyn = tp.export.export(mod, (x,), dynamic_shapes={"x": {0: bdim}})
    x2 = tp.randn(5, 8, 32, device=device)
    assert tp.allclose(ep_dyn(x2), mod(x2), atol=1e-5)


@pytest.mark.parametrize("device", DEVICES)
def test_float8_weight_only_no_warning_under_no_grad(device):
    """float8_weight_only emits no autograd UserWarning when called under tp.no_grad()."""
    mod = nn.Linear(32, 32).to(device)
    quantize_(mod, float8_weight_only())
    x = tp.randn(2, 4, 32, device=device)
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        with tp.no_grad():
            y = mod(x)
    assert tuple(y.shape) == (2, 4, 32)
    assert not y.requires_grad
    assert len(caught) == 0, [str(w.message) for w in caught]


def test_export_tuple_args_and_unpacked_args_compatibility():
    """tp.export.export accepts both tuple-packed args and unpacked positional args."""

    class MHABlock(nn.Module):
        def __init__(self):
            super().__init__()
            self.mha = nn.MultiheadAttention(32, 4, batch_first=True)
            self.norm = nn.RMSNorm(32)

        def forward(self, x):
            h = self.norm(x)
            out, _ = self.mha(h, h, h, need_weights=False)
            return x + out

    blk = MHABlock().eval()
    x = tp.randn(2, 6, 32)
    x2 = tp.randn(4, 6, 32)
    bdim = tp.export.Dim("batch", min=1, max=16)

    ep_tuple = tp.export.export(blk, (x,))
    assert tp.allclose(ep_tuple(x), blk(x), atol=1e-5)

    ep_tuple_dict_dyn = tp.export.export(blk, (x,), dynamic_shapes={"x": {0: bdim}})
    assert tp.allclose(ep_tuple_dict_dyn(x2), blk(x2), atol=1e-5)

    ep_tuple_seq_dyn = tp.export.export(blk, (x,), dynamic_shapes=({0: bdim},))
    assert tp.allclose(ep_tuple_seq_dyn(x2), blk(x2), atol=1e-5)

    ep_unpacked = tp.export.export(blk, x, dynamic_shapes={"x": {0: bdim}})
    assert tp.allclose(ep_unpacked(x2), blk(x2), atol=1e-5)

    def two_arg(a, b, *, scale=2.0):
        return (a + b) * scale

    ep_two = tp.export.export(two_arg, (tp.ones(3), tp.ones(3)), {"scale": 5.0})
    assert ep_two(tp.ones(3), tp.ones(3)).tolist() == [10.0, 10.0, 10.0]

    ep_two_kw = tp.export.export(two_arg, (tp.ones(3), tp.ones(3)), kwargs={"scale": 3.0})
    assert ep_two_kw(tp.ones(3), tp.ones(3)).tolist() == [6.0, 6.0, 6.0]

    def takes_pair(pair):
        return pair[0] + pair[1]

    ep_pair = tp.export.export(takes_pair, (tp.ones(3), tp.ones(3) * 2))
    assert ep_pair((tp.ones(3), tp.ones(3) * 2)).tolist() == [3.0, 3.0, 3.0]
