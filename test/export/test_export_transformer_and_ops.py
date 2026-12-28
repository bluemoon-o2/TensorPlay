"""Tests for tp.export.export on RMSNorm, argument unpacking, Transformer, and masked TransformerEncoder."""

from __future__ import annotations

import pytest
import tensorplay as tp
import tensorplay.nn as nn


DEVICES = ["cpu"] + (["cuda"] if tp.cuda.is_available() else [])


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
def test_export_rmsnorm_small_hidden_static_and_dynamic(device):
    """tp.export.export traces compact nn.RMSNorm modules in static and dynamic modes."""
    mod = nn.RMSNorm(16).to(device)
    x = tp.randn(2, 6, 16, device=device)
    ep = tp.export.export(mod, (x,))
    assert tp.allclose(ep(x), mod(x), atol=1e-5)

    bdim = tp.export.Dim("batch", min=1, max=16)
    ep_dyn = tp.export.export(mod, (x,), dynamic_shapes={"x": {0: bdim}})
    x2 = tp.randn(5, 6, 16, device=device)
    assert tp.allclose(ep_dyn(x2), mod(x2), atol=1e-5)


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


@pytest.mark.parametrize("device", DEVICES)
def test_export_transformer_and_encoder(device):
    """Exporting nn.Transformer and nn.TransformerEncoder succeeds via Proxy.is_nested."""
    tp.manual_seed(7)
    tr = nn.Transformer(32, 4, 1, 1, 64, dropout=0.0, batch_first=True).to(device).eval()
    src = tp.randn(2, 4, 32, device=device)
    tgt = tp.randn(2, 3, 32, device=device)
    ep = tp.export.export(tr, (src, tgt))
    out_eager = tr(src, tgt)
    out_export = ep.module()(src, tgt)
    assert float((out_eager - out_export).abs().max().item()) < 1e-5

    enc = nn.TransformerEncoder(
        nn.TransformerEncoderLayer(32, 4, 64, dropout=0.0, batch_first=True),
        num_layers=1,
    ).to(device).eval()
    ep_enc = tp.export.export(enc, (src,))
    out_enc_e = enc(src)
    out_enc_x = ep_enc.module()(src)
    assert float((out_enc_e - out_enc_x).abs().max().item()) < 1e-5


@pytest.mark.parametrize("device", DEVICES)
def test_export_transformer_and_masked_encoder(device):
    tp.manual_seed(11)
    tr = nn.Transformer(
        d_model=32,
        nhead=4,
        num_encoder_layers=1,
        num_decoder_layers=1,
        dim_feedforward=64,
        dropout=0.0,
        batch_first=True,
    ).to(device).eval()
    src = tp.randn(2, 4, 32, device=device)
    tgt = tp.randn(2, 3, 32, device=device)
    ep = tp.export.export(tr, (src, tgt))
    out_ref = tr(src, tgt)
    out_exp = ep.module()(src, tgt)
    assert float((out_ref - out_exp).abs().max().item()) < 1e-5

    class MaskedEncoderModule(nn.Module):
        def __init__(self):
            super().__init__()
            self.enc = nn.TransformerEncoder(
                nn.TransformerEncoderLayer(32, 4, 64, dropout=0.0, batch_first=True),
                num_layers=1,
            )
            self.register_buffer(
                "causal_mask",
                tp.triu(tp.full((6, 6), float("-inf")), diagonal=1),
            )

        def forward(self, x):
            return self.enc(x, mask=self.causal_mask[: x.size(1), : x.size(1)])

    me = MaskedEncoderModule().to(device).eval()
    xm = tp.randn(2, 5, 32, device=device)
    ep_m = tp.export.export(me, (xm,))
    assert float((me(xm) - ep_m.module()(xm)).abs().max().item()) < 1e-5
