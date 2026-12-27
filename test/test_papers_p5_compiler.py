"""Regression tests for Phase 5 compiler, graph, and export defects."""

from __future__ import annotations

import copy
import pytest
import tensorplay as tp
import tensorplay.nn as nn


def _has_cuda() -> bool:
    return hasattr(tp, "cuda") and tp.cuda.is_available()


# ---------------------------------------------------------------------------
# P1-31: FakeTensorMode to.device + AOT ShapeProp under autocast (Conv1d bias=False)
# ---------------------------------------------------------------------------


def test_p1_31_fake_tensor_mode_to_device_no_meta_copy():
    """FakeTensorMode handles to.device / to.dtype_layout on meta stand-ins."""
    from tensorplay._higher_order_ops._hop_base import stand_in_device
    from tensorplay._subclasses.fake_tensor import FakeTensorMode
    from tensorplay.graph import Graph, GraphModule
    from tensorplay.graph.passes.shape_prop import ShapeProp

    target_dev = tp.device("cuda:0") if _has_cuda() else tp.device("cpu")
    g = Graph()
    x_node = g.placeholder("x")
    y_node = g.call_function(
        tp.ops.tp.to.device,
        (x_node, target_dev, tp.float32, False, False, None),
    )
    z_node = g.call_function(
        tp.ops.tp.to.dtype_layout,
        (y_node,),
        {"dtype": tp.bfloat16, "device": target_dev},
    )
    g.output(z_node)
    gm = GraphModule(nn.Module(), g)

    sample = tp.randn(2, 8, 5, dtype=tp.bfloat16)
    ShapeProp([sample], FakeTensorMode(target_dev), record_values=True)(gm)

    y_val = y_node.meta["val"]
    z_val = z_node.meta["val"]
    assert y_val.device.type == "meta"
    assert y_val.dtype == tp.float32
    assert stand_in_device(y_val) == target_dev
    assert z_val.device.type == "meta"
    assert z_val.dtype == tp.bfloat16
    assert stand_in_device(z_val) == target_dev


@pytest.mark.skipif(not _has_cuda(), reason="CUDA required")
@pytest.mark.parametrize("amp_dtype", [tp.bfloat16, tp.float16])
def test_p1_31_compile_conv1d_no_bias_batchnorm_autocast(amp_dtype):
    """Compiled Conv1d(bias=False) + BatchNorm1d succeeds under CUDA autocast."""
    tp.manual_seed(42)
    m_eager = nn.Sequential(
        nn.Conv1d(16, 16, 3, padding=1, groups=16, bias=False),
        nn.BatchNorm1d(16),
    ).to("cuda")
    m_comp = copy.deepcopy(m_eager)
    x1 = tp.randn(2, 16, 17, device="cuda", requires_grad=True)
    x2 = x1.detach().clone().requires_grad_(True)

    with tp.amp.autocast("cuda", dtype=amp_dtype):
        y_eager = m_eager(x1)
        y_comp = tp.compile(m_comp)(x2)

    assert float((y_eager.float() - y_comp.float()).abs().max().item()) < 1e-4

    y_eager.sum().backward()
    y_comp.sum().backward()
    assert x2.grad is not None
    assert float((x1.grad.float() - x2.grad.float()).abs().max().item()) < 2e-2
    assert float((m_eager[1].running_var - m_comp[1].running_var).abs().max().item()) < 1e-5

    # Inference path under autocast
    m_e_inf = copy.deepcopy(m_eager).eval()
    m_c_inf = copy.deepcopy(m_e_inf)
    xi = tp.randn(2, 16, 17, device="cuda")
    with tp.no_grad(), tp.amp.autocast("cuda", dtype=amp_dtype):
        yi_e = m_e_inf(xi)
        yi_c = tp.compile(m_c_inf)(xi)
    assert float((yi_e.float() - yi_c.float()).abs().max().item()) < 1e-4


# ---------------------------------------------------------------------------
# P1-32: Preserve module state across backend compilation (no BN double-update)
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "device",
    ["cpu"] + (["cuda"] if _has_cuda() else []),
)
def test_p1_32_batchnorm_no_double_update_on_compile(device):
    """BatchNorm2d running statistics are updated once per step, not twice on compile."""
    tp.manual_seed(0)

    class ConvBnTransformer(nn.Module):
        def __init__(self):
            super().__init__()
            self.conv = nn.Conv2d(3, 16, 3, 2, 1, bias=False)
            self.bn = nn.BatchNorm2d(16)
            self.tr = nn.Transformer(16, 4, 1, 1, 32, dropout=0.0, batch_first=True)

        def forward(self, x):
            s = self.bn(self.conv(x)).flatten(2).transpose(1, 2)
            return self.tr(s, s[:, :4, :])

    m_eager = ConvBnTransformer().to(device)
    m_comp = copy.deepcopy(m_eager)
    compiled = tp.compile(m_comp)

    xs = [tp.randn(4, 3, 16, 16, device=device) * 2.0 for _ in range(5)]
    for x in xs:
        y_e = m_eager(x)
        y_c = compiled(x)
        assert float((y_e - y_c).abs().max().item()) < 1e-4
        assert float((m_eager.bn.running_mean - m_comp.bn.running_mean).abs().max().item()) < 1e-5
        assert float((m_eager.bn.running_var - m_comp.bn.running_var).abs().max().item()) < 1e-5


# ---------------------------------------------------------------------------
# P1-34: Proxy.is_nested returns concrete bool for tp.export on nn.Transformer
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "device",
    ["cpu"] + (["cuda"] if _has_cuda() else []),
)
def test_p1_34_export_transformer_and_encoder(device):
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
