"""Tests for SNN fused LIF backward kernels, parameter grad reductions, compilation, and export."""

from __future__ import annotations

import pytest
import tensorplay as tp
import tensorplay._C as _C
import tensorplay.nn as nn
import tensorplay.nn.functional as F
from tensorplay import snn


DEVICES = ["cpu"] + (["cuda"] if tp.cuda.is_available() else [])


def _ref_lif_step(x, v, decay, threshold, v_reset, surrogate, detach_reset):
    h = decay * v + x
    s = snn.spike(h - threshold, surrogate=surrogate)
    s_rst = s.detach() if detach_reset else s
    if v_reset is None:
        v_new = h - threshold * s_rst
    else:
        v_new = h * (1.0 - s_rst) + v_reset * s_rst
    return s, v_new


def _ref_lif_seq(x, v_init, decay, threshold, v_reset, surrogate, detach_reset):
    v = v_init
    spikes = []
    vs = []
    for t in range(x.shape[0]):
        s, v = _ref_lif_step(
            x[t], v, decay, threshold, v_reset, surrogate, detach_reset
        )
        spikes.append(s)
        vs.append(v)
    return tp.stack(spikes, dim=0), v, tp.stack(vs, dim=0)


# ---------------------------------------------------------------------------
# Fused CPU/CUDA LIF backward with detach_reset=True/False
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("v_reset", [0.0, None])
@pytest.mark.parametrize("detach_reset", [True, False])
def test_lif_step_backward_matches_ref(device, v_reset, detach_reset):
    tp.manual_seed(42)
    x0 = tp.randn(4, 8, device=device)
    v0 = tp.randn(4, 8, device=device) * 0.5
    decay0 = tp.tensor(0.6, device=device)
    th0 = tp.tensor(0.5, device=device)
    vr0 = None if v_reset is None else tp.tensor(v_reset, device=device)
    surrogate = snn.ATanSurrogate(2.0)

    # Fused kernel
    x1 = x0.clone().requires_grad_(True)
    v1 = v0.clone().requires_grad_(True)
    d1 = decay0.clone().requires_grad_(True)
    t1 = th0.clone().requires_grad_(True)
    vr1 = None if vr0 is None else vr0.clone().requires_grad_(True)
    s1, vn1 = snn.lif_step(
        x1, v1, decay=d1, threshold=t1, v_reset=vr1,
        surrogate=surrogate, detach_reset=detach_reset,
    )
    loss1 = (s1 * 1.3).sum() + (vn1 * 0.4).sum()
    loss1.backward()

    # Pure-tensor reference
    x2 = x0.clone().requires_grad_(True)
    v2 = v0.clone().requires_grad_(True)
    d2 = decay0.clone().requires_grad_(True)
    t2 = th0.clone().requires_grad_(True)
    vr2 = None if vr0 is None else vr0.clone().requires_grad_(True)
    s2, vn2 = _ref_lif_step(
        x2, v2, d2, t2, vr2, surrogate=surrogate, detach_reset=detach_reset
    )
    loss2 = (s2 * 1.3).sum() + (vn2 * 0.4).sum()
    loss2.backward()

    assert tp.allclose(s1, s2, atol=1e-6)
    assert tp.allclose(vn1, vn2, atol=1e-6)
    assert float(x1.grad.abs().sum().item()) > 0.0
    assert tp.allclose(x1.grad, x2.grad, atol=1e-5, rtol=1e-5)
    assert tp.allclose(v1.grad, v2.grad, atol=1e-5, rtol=1e-5)
    assert tp.allclose(d1.grad, d2.grad, atol=1e-5, rtol=1e-5)
    assert tp.allclose(t1.grad, t2.grad, atol=1e-5, rtol=1e-5)
    if vr1 is not None:
        assert tp.allclose(vr1.grad, vr2.grad, atol=1e-5, rtol=1e-5)


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("v_reset", [0.0, None])
@pytest.mark.parametrize("detach_reset", [True, False])
def test_lif_seq_spike_only_loss_matches_ref(device, v_reset, detach_reset):
    tp.manual_seed(123)
    x0 = tp.randn(6, 4, 8, device=device)
    v0 = tp.zeros(4, 8, device=device)
    decay0 = tp.tensor(0.6, device=device)
    th0 = tp.tensor(0.5, device=device)
    vr0 = None if v_reset is None else tp.tensor(v_reset, device=device)
    surrogate = snn.ATanSurrogate(2.0)

    x1 = x0.clone().requires_grad_(True)
    v1 = v0.clone().requires_grad_(True)
    d1 = decay0.clone().requires_grad_(True)
    t1 = th0.clone().requires_grad_(True)
    vr1 = None if vr0 is None else vr0.clone().requires_grad_(True)
    s1, vf1 = snn.lif_seq(
        x1, v_init=v1, decay=d1, threshold=t1, v_reset=vr1,
        surrogate=surrogate, detach_reset=detach_reset,
    )
    # Spike-only loss (grad_v_final == 0)
    s1.sum().backward()

    x2 = x0.clone().requires_grad_(True)
    v2 = v0.clone().requires_grad_(True)
    d2 = decay0.clone().requires_grad_(True)
    t2 = th0.clone().requires_grad_(True)
    vr2 = None if vr0 is None else vr0.clone().requires_grad_(True)
    s2, vf2, _ = _ref_lif_seq(
        x2, v2, d2, t2, vr2, surrogate=surrogate, detach_reset=detach_reset
    )
    s2.sum().backward()

    assert tp.allclose(s1, s2, atol=1e-6)
    assert tp.allclose(vf1, vf2, atol=1e-6)
    assert float(x1.grad.abs().sum().item()) > 0.0
    assert tp.allclose(x1.grad, x2.grad, atol=1e-5, rtol=1e-5)
    assert tp.allclose(v1.grad, v2.grad, atol=1e-5, rtol=1e-5)
    assert tp.allclose(d1.grad, d2.grad, atol=1e-5, rtol=1e-5)
    assert tp.allclose(t1.grad, t2.grad, atol=1e-5, rtol=1e-5)
    if vr1 is not None:
        assert tp.allclose(vr1.grad, vr2.grad, atol=1e-5, rtol=1e-5)


@pytest.mark.parametrize("device", DEVICES)
def test_lif_node_default_detach_reset_nonzero_grad(device):
    tp.manual_seed(7)
    x = tp.randn(6, 4, 8, device=device, requires_grad=True)
    lif = snn.LIFNode(
        threshold=0.5, decay=0.6, surrogate=snn.ATanSurrogate(2.0)
    ).to(device)
    lif(x).sum().backward()
    assert x.grad is not None
    assert float(x.grad.abs().sum().item()) > 0.0


# ---------------------------------------------------------------------------
# Direct _C.snn_lif_{step,seq}_backward parameter grad reduction
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("device", DEVICES)
def test_direct_lif_step_backward_param_shapes(device):
    tp.manual_seed(11)
    B, C = 4, 8
    x = tp.randn(B, C, device=device)
    v = tp.randn(B, C, device=device)
    decay = tp.full((1, C), 0.7, device=device)
    threshold = tp.full((C,), 0.5, device=device)
    v_reset = tp.tensor([0.1], device=device)
    spike, v_new = _C.snn_lif_step(x, v, decay, threshold, v_reset, 4, 2.0, True)
    gs = tp.ones_like(spike)
    gv = tp.ones_like(v_new) * 0.5
    gi, gvi, gd, gth, gvr = _C.snn_lif_step_backward(
        gs, gv, x, v, decay, threshold, spike, v_new, v_reset, 4, 2.0, True
    )
    assert tuple(gi.shape) == (B, C)
    assert tuple(gvi.shape) == (B, C)
    assert tuple(gd.shape) == (1, C)
    assert tuple(gth.shape) == (C,)
    assert tuple(gvr.shape) == (1,)

    # Verify scalar 0-D parameters also stay 0-D
    decay_s = tp.tensor(0.7, device=device)
    th_s = tp.tensor(0.5, device=device)
    vr_s = tp.tensor(0.1, device=device)
    _, _, gd_s, gth_s, gvr_s = _C.snn_lif_step_backward(
        gs, gv, x, v, decay_s, th_s, spike, v_new, vr_s, 4, 2.0, True
    )
    assert tuple(gd_s.shape) == ()
    assert tuple(gth_s.shape) == ()
    assert tuple(gvr_s.shape) == ()
    assert tp.allclose(gd_s, gd.sum(), atol=1e-5)
    assert tp.allclose(gth_s, gth.sum(), atol=1e-5)
    assert tp.allclose(gvr_s, gvr.sum(), atol=1e-5)


@pytest.mark.parametrize("device", DEVICES)
def test_direct_lif_seq_backward_param_shapes(device):
    tp.manual_seed(17)
    T, B, C = 5, 4, 8
    x = tp.randn(T, B, C, device=device)
    v_init = tp.zeros(1, C, device=device)
    decay = tp.full((1, C), 0.7, device=device)
    threshold = tp.full((C,), 0.5, device=device)
    v_reset = tp.tensor([0.0], device=device)
    spikes, v_final, v_seq = _C.snn_lif_seq(
        x, v_init, decay, threshold, v_reset, 4, 2.0, True
    )
    gs = tp.ones_like(spikes)
    gvf = tp.ones_like(v_final) * 0.25
    gi, gvi, gd, gth, gvr = _C.snn_lif_seq_backward(
        gs, gvf, None, x, v_init, decay, threshold, spikes, v_final, v_reset,
        4, 2.0, True,
    )
    assert tuple(gi.shape) == (T, B, C)
    assert tuple(gvi.shape) == (1, C)
    assert tuple(gd.shape) == (1, C)
    assert tuple(gth.shape) == (C,)
    assert tuple(gvr.shape) == (1,)

    # Verify scalar 0-D parameters reduce to ()
    decay_s = tp.tensor(0.7, device=device)
    th_s = tp.tensor(0.5, device=device)
    vr_s = tp.tensor(0.0, device=device)
    _, _, gd_s, gth_s, gvr_s = _C.snn_lif_seq_backward(
        gs, gvf, None, x, v_init, decay_s, th_s, spikes, v_final, vr_s,
        4, 2.0, True,
    )
    assert tuple(gd_s.shape) == ()
    assert tuple(gth_s.shape) == ()
    assert tuple(gvr_s.shape) == ()
    assert tp.allclose(gd_s, gd.sum(), atol=1e-5)
    assert tp.allclose(gth_s, gth.sum(), atol=1e-5)
    assert tp.allclose(gvr_s, gvr.sum(), atol=1e-5)


# ---------------------------------------------------------------------------
# tp.snn compile & export (single-step, multi-step ConvNet & Spikformer)
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("device", DEVICES)
def test_snn_lif_compile_and_export(device):
    tp.manual_seed(0)
    m = snn.LIFNode(
        threshold=0.5,
        decay=0.6,
        v_reset=0.0,
        surrogate=snn.ATanSurrogate(2.0),
        detach_reset=False,
        step_mode="m",
    ).to(device)
    m_ref = snn.LIFNode(
        threshold=0.5,
        decay=0.6,
        v_reset=0.0,
        surrogate=snn.ATanSurrogate(2.0),
        detach_reset=False,
        step_mode="m",
    ).to(device)

    x = tp.randn(4, 2, 8, device=device, requires_grad=True)
    x_ref = x.detach().clone().requires_grad_(True)

    cm = tp.compile(m)
    y = cm(x)
    y.sum().backward()

    y_ref = m_ref(x_ref)
    y_ref.sum().backward()

    assert float((y - y_ref).abs().max().item()) == 0.0
    assert float((x.grad - x_ref.grad).abs().max().item()) <= 1e-6

    m_exp = snn.LIFNode(
        threshold=0.5,
        decay=0.6,
        v_reset=0.0,
        surrogate=snn.ATanSurrogate(2.0),
        detach_reset=False,
        step_mode="m",
    ).to(device).eval()
    xe = tp.randn(4, 2, 8, device=device)
    ep = tp.export.export(m_exp, (xe,))
    m_exp.reset()
    ye = m_exp(xe)
    yep = ep.module()(xe)
    assert float((ye - yep).abs().max().item()) == 0.0


@pytest.mark.parametrize("device", DEVICES)
def test_snn_spike_and_lif_step_compile(device):
    tp.manual_seed(1)
    surr = snn.ATanSurrogate(2.0)

    def fn(x, v):
        s, v_new = snn.lif_step(
            x, v, decay=0.6, threshold=0.5, v_reset=0.0, surrogate=surr, detach_reset=False
        )
        s2 = snn.spike(v_new - 0.3, surrogate=surr)
        return (s + s2).sum()

    x = tp.randn(3, 8, device=device, requires_grad=True)
    v = tp.randn(3, 8, device=device, requires_grad=True)
    xr = x.detach().clone().requires_grad_(True)
    vr = v.detach().clone().requires_grad_(True)

    y = tp.compile(fn)(x, v)
    y.backward()
    yr = fn(xr, vr)
    yr.backward()

    assert float((y - yr).abs().item()) <= 1e-6
    assert float((x.grad - xr.grad).abs().max().item()) <= 1e-6
    assert float((v.grad - vr.grad).abs().max().item()) <= 1e-6


class _MiniSpikingConvNet(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.conv1 = snn.SpikingConv2d(
            2,
            4,
            3,
            padding=1,
            neuron=snn.LIFNode(
                threshold=0.5,
                decay=0.5,
                surrogate=snn.ATanSurrogate(2.0),
                detach_reset=False,
                step_mode="m",
            ),
        )
        self.bn1 = snn.SpikingBatchNorm2d(4)
        self.plif = snn.ParametricLIFNode(
            threshold=0.5,
            decay_init=0.5,
            decay_shape=(1, 4, 1, 1),
            surrogate=snn.FastSigmoidSurrogate(4.0),
            detach_reset=False,
            step_mode="m",
        )
        self.head = nn.Linear(4 * 4 * 4, 4)

    def reset_states(self) -> None:
        self.conv1.reset()
        self.plif.reset()

    def forward(self, x: tp.Tensor) -> tp.Tensor:
        self.reset_states()
        h = self.plif(self.bn1(self.conv1(x)))
        rate = snn.spike_rate(h, dim=0)
        return self.head(rate.reshape(rate.shape[0], -1))


class _MiniSpikformer(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.conv = snn.SeqToANNContainer(nn.Conv2d(2, 8, 3, padding=1))
        self.bn = snn.SpikingBatchNorm2d(8)
        self.lif0 = snn.LIFNode(
            threshold=0.5,
            decay=0.5,
            surrogate=snn.ATanSurrogate(2.0),
            detach_reset=False,
            step_mode="m",
        )
        self.q_lin = snn.SpikeLinear(8, 8, bias=False)
        self.k_lin = snn.SpikeLinear(8, 8, bias=False)
        self.v_lin = snn.SpikeLinear(8, 8, bias=False)
        self.q_lif = snn.LIFNode(
            threshold=0.5, decay=0.5, surrogate=snn.ATanSurrogate(2.0), detach_reset=False, step_mode="m"
        )
        self.k_lif = snn.LIFNode(
            threshold=0.5, decay=0.5, surrogate=snn.ATanSurrogate(2.0), detach_reset=False, step_mode="m"
        )
        self.v_lif = snn.LIFNode(
            threshold=0.5, decay=0.5, surrogate=snn.ATanSurrogate(2.0), detach_reset=False, step_mode="m"
        )
        self.attn_lif = snn.LIFNode(
            threshold=0.5, decay=0.5, surrogate=snn.ATanSurrogate(2.0), detach_reset=False, step_mode="m"
        )
        self.head = nn.Linear(8, 4)

    def reset_states(self) -> None:
        for lif in (self.lif0, self.q_lif, self.k_lif, self.v_lif, self.attn_lif):
            lif.reset()

    def forward(self, x: tp.Tensor) -> tp.Tensor:
        self.reset_states()
        h = self.lif0(self.bn(self.conv(x)))
        T, B, D, H, W = h.shape
        tok = h.reshape(T, B, D, H * W).permute(0, 1, 3, 2)
        q = self.q_lif(self.q_lin(tok))
        k = self.k_lif(self.k_lin(tok))
        v = self.v_lif(self.v_lin(tok))
        attn = tp.matmul(q, k.transpose(-2, -1))
        out = self.attn_lif(tp.matmul(attn, v) * 0.125)
        tok = tok + out
        rate = snn.spike_rate(tok.mean(dim=2), dim=0)
        return self.head(rate)


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("model_cls", [_MiniSpikingConvNet, _MiniSpikformer])
def test_snn_multistep_compile_and_export(device, model_cls):
    tp.manual_seed(7)
    m = model_cls().to(device)
    m_ref = model_cls().to(device)
    m_ref.load_state_dict(m.state_dict())

    cm = tp.compile(m)
    opt = tp.optim.AdamW(m.parameters(), lr=1e-3)
    opt_ref = tp.optim.AdamW(m_ref.parameters(), lr=1e-3)
    mon = snn.SpikeMonitor(m.plif if isinstance(m, _MiniSpikingConvNet) else m.lif0)

    for step in range(6):
        x = tp.randn(4, 2, 2, 4, 4, device=device)
        y = tp.randint(0, 4, (2,), device=device)
        opt.zero_grad(set_to_none=True)
        opt_ref.zero_grad(set_to_none=True)
        mon.reset()

        logits = cm(x)
        F.cross_entropy(logits, y).backward()
        logits_r = m_ref(x)
        F.cross_entropy(logits_r, y).backward()

        assert 0.0 <= mon.spike_rate() <= 1.0
        assert float((logits - logits_r).abs().max().item()) <= 1e-4
        for p, pr in zip(m.parameters(), m_ref.parameters()):
            assert p.grad is not None and pr.grad is not None
            assert float((p.grad - pr.grad).abs().max().item()) <= 1e-4
        opt.step()
        opt_ref.step()
    mon.detach()

    m.eval()
    xe = tp.randn(4, 2, 2, 4, 4, device=device)
    ep = tp.export.export(m, (xe,))
    out_eager = m(xe)
    out_exp = ep.module()(xe)
    assert float((out_eager - out_exp).abs().max().item()) <= 1e-5
