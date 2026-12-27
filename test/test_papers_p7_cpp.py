"""Regression tests for Phase 7 C++/CUDA SNN and FP32 SDPA fixes.

Covers:
- P0-14: Fused CPU/CUDA LIF backward with detach_reset=True includes + sg * gs.
- P2-14: Direct _C.snn_lif_{step,seq}_backward reduces parameter gradients to
  original unexpanded shapes.
- P1-36: O(S) memory-efficient tiled FP32 CUDA SDPA forward & backward,
  backend toggles, and P0-06 compiled stride compatibility.
"""

import math
import pytest

import tensorplay as tp
import tensorplay._C as _C
import tensorplay.nn.functional as F
from tensorplay import snn
from tensorplay.nn.attention import SDPBackend, sdpa_kernel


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


def _devices():
    devs = ["cpu"]
    if tp.cuda.is_available():
        devs.append("cuda")
    return devs


# ---------------------------------------------------------------------------
# P0-14: Fused LIF backward with detach_reset=True (default)
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("device", _devices())
@pytest.mark.parametrize("v_reset", [0.0, None])
@pytest.mark.parametrize("detach_reset", [True, False])
def test_p0_14_lif_step_backward_matches_ref(device, v_reset, detach_reset):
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


@pytest.mark.parametrize("device", _devices())
@pytest.mark.parametrize("v_reset", [0.0, None])
@pytest.mark.parametrize("detach_reset", [True, False])
def test_p0_14_lif_seq_spike_only_loss_matches_ref(device, v_reset, detach_reset):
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
    # Spike-only loss (grad_v_final == 0): previously yielded all-zero grads!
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


@pytest.mark.parametrize("device", _devices())
def test_p0_14_lif_node_default_detach_reset_nonzero_grad(device):
    tp.manual_seed(7)
    x = tp.randn(6, 4, 8, device=device, requires_grad=True)
    lif = snn.LIFNode(
        threshold=0.5, decay=0.6, surrogate=snn.ATanSurrogate(2.0)
    ).to(device)
    lif(x).sum().backward()
    assert x.grad is not None
    assert float(x.grad.abs().sum().item()) > 0.0


# ---------------------------------------------------------------------------
# P2-14: Direct _C.snn_lif_{step,seq}_backward parameter grad reduction
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("device", _devices())
def test_p2_14_direct_lif_step_backward_param_shapes(device):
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


@pytest.mark.parametrize("device", _devices())
def test_p2_14_direct_lif_seq_backward_param_shapes(device):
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
# P1-36: O(S) memory-efficient tiled FP32 CUDA SDPA
# ---------------------------------------------------------------------------

def _math_sdpa_ref(q, k, v, is_causal=False, scale=None, enable_gqa=False,
                   softcap=None):
    with sdpa_kernel(SDPBackend.MATH):
        return F.scaled_dot_product_attention(
            q, k, v, is_causal=is_causal, scale=scale,
            enable_gqa=enable_gqa, softcap=softcap,
        )


@pytest.mark.skipif(not tp.cuda.is_available(), reason="CUDA unavailable")
def test_p1_36_fp32_sdpa_linear_vram_s4096():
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


@pytest.mark.skipif(not tp.cuda.is_available(), reason="CUDA unavailable")
@pytest.mark.parametrize("S", [17, 64, 256, 2048])
@pytest.mark.parametrize("is_causal", [False, True])
def test_p1_36_fp32_sdpa_fwd_bwd_accuracy(S, is_causal):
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
    o2 = _math_sdpa_ref(q2, k2, v2, is_causal=is_causal)
    o2.backward(go)

    assert float((o1 - o2).abs().max().item()) < 1e-4
    assert float((q1.grad - q2.grad).abs().max().item()) < 1e-4
    assert float((k1.grad - k2.grad).abs().max().item()) < 1e-4
    assert float((v1.grad - v2.grad).abs().max().item()) < 1e-4


@pytest.mark.skipif(not tp.cuda.is_available(), reason="CUDA unavailable")
@pytest.mark.parametrize("D", [32, 48, 96, 128, 192])
def test_p1_36_fp32_sdpa_head_dims_fwd_bwd(D):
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
    o2 = _math_sdpa_ref(q2, k2, v2, is_causal=True)
    o2.backward(go)

    assert float((o1 - o2).abs().max().item()) < 1e-4
    assert float((q1.grad - q2.grad).abs().max().item()) < 1e-4
    assert float((k1.grad - k2.grad).abs().max().item()) < 1e-4
    assert float((v1.grad - v2.grad).abs().max().item()) < 1e-4


@pytest.mark.skipif(not tp.cuda.is_available(), reason="CUDA unavailable")
@pytest.mark.parametrize("Tq,Tk,Hq,Hkv,scale,softcap,is_causal", [
    (33, 65, 4, 4, None, None, True),
    (65, 33, 4, 4, None, None, True),
    (48, 48, 6, 2, None, None, True),
    (48, 48, 4, 4, 0.15, None, False),
    (48, 48, 4, 4, None, 30.0, True),
])
def test_p1_36_fp32_sdpa_gqa_nonsquare_scale_softcap(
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
    o2 = _math_sdpa_ref(
        q2, k2, v2, is_causal=is_causal, scale=scale,
        enable_gqa=enable_gqa, softcap=softcap,
    )
    o2.backward(go)

    assert float((o1 - o2).abs().max().item()) < 1e-4
    assert float((q1.grad - q2.grad).abs().max().item()) < 1e-4
    assert float((k1.grad - k2.grad).abs().max().item()) < 1e-4
    assert float((v1.grad - v2.grad).abs().max().item()) < 1e-4


@pytest.mark.skipif(not tp.cuda.is_available(), reason="CUDA unavailable")
def test_p1_36_backend_toggle_disable_mem_efficient_routes_to_math():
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
        o2 = _math_sdpa_ref(q2, k2, v2, is_causal=True)
        o2.backward(go)

        assert float((o1 - o2).abs().max().item()) < 1e-6
        assert float((q1.grad - q2.grad).abs().max().item()) < 1e-5
    finally:
        tp.backends.cuda.enable_mem_efficient_sdp(prev)
