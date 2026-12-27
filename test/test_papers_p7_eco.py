"""Regression tests for Phase 7 Python ecosystem fixes.

Covers:
- P1-38: tp.compile and tp.export.export on tp.snn autograd functions
- P1-39: Multi-step compiled SNN (SpikingConvNet & Spikformer) training and export
- P1-40: CUDA multi-qubit Pauli Kronecker products in tp.quantum
- P1-41: tp.compile on tp.quantum circuits and VQE (CPU & CUDA)
- P1-42: tp.lumen LRP and DeepLift stability under CUDA FP16 AMP
- P2-15: tp.lumen IntegratedGradients vectorized path & single-root backward
- P1-43: tp.ao AWQ and SmoothQuant act_pre_scale checkpoint round-trip
- P1-46: tp.compile on BitNetLinear (CUDA & CPU)
- P2-16: BitNetLinear output and gradient dtype preservation under BF16/FP16
"""

from __future__ import annotations

import tempfile
from pathlib import Path

import pytest

import tensorplay as tp
import tensorplay.ao.quantization as aoq
import tensorplay.nn as nn
import tensorplay.nn.functional as F
from tensorplay import lumen, quantum as tq, snn
from tensorplay.ao.quantization.bitnet import (
    BitNetLinear,
    bitnet_linear_packed,
    pack_ternary,
    quantize_bitnet_weight,
)


HAS_CUDA = tp.cuda.is_available()
requires_cuda = pytest.mark.skipif(not HAS_CUDA, reason="CUDA not available")
DEVICES = ["cpu", "cuda"] if HAS_CUDA else ["cpu"]


# ---------------------------------------------------------------------------
# P1-38 & P1-39: tp.snn compile & export
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("device", DEVICES)
def test_p1_38_snn_lif_compile_and_export(device):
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
def test_p1_38_snn_spike_and_lif_step_compile(device):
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
def test_p1_39_snn_multistep_compile_and_export(device, model_cls):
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


# ---------------------------------------------------------------------------
# P1-40: tp.quantum CUDA multi-qubit Pauli Kronecker products
# ---------------------------------------------------------------------------


@requires_cuda
def test_p1_40_quantum_cuda_pauli_kron():
    terms = [(-1.0, "ZZ"), (-0.5, "XY"), (0.25, "IZ"), (0.75, "YX")]
    h = tq.Hamiltonian(terms, n_qubits=2)

    mat_cpu = h.matrix(device="cpu", c_dtype=tp.complex64)
    mat_cuda = h.matrix(device="cuda", c_dtype=tp.complex64)
    assert mat_cuda.device.type == "cuda"
    assert float((mat_cuda.cpu() - mat_cpu).abs().max().item()) <= 1e-6

    s0_cpu = tq.zeros_state(2, 1, device="cpu", dtype=tp.complex64)
    s0_cuda = tq.zeros_state(2, 1, device="cuda", dtype=tp.complex64)
    s1_cpu = tq.matrix_exp_evolve(s0_cpu, h, 0.25)
    s1_cuda = tq.matrix_exp_evolve(s0_cuda, h, 0.25)
    assert s1_cuda.device.type == "cuda"
    assert float((s1_cuda.cpu() - s1_cpu).abs().max().item()) <= 1e-5

    rho_cuda = tq.to_density(s1_cuda)
    e_rho = tq.energy_from_density(rho_cuda, h)
    e_sv = tq.energy(s1_cuda, h)
    assert e_rho.device.type == "cuda"
    assert float((e_rho - e_sv).abs().max().item()) <= 1e-5


# ---------------------------------------------------------------------------
# P1-41: tp.compile on tp.quantum circuits & VQE
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("device", DEVICES)
def test_p1_41_quantum_compile_circuit_and_vqe(device):
    tp.manual_seed(11)
    a = tp.randn(2, device=device, requires_grad=True)
    a_ref = a.detach().clone().requires_grad_(True)

    def f(x):
        c = tq.Circuit(2, batch=1, device=x.device, dtype=tp.complex64)
        c.ry(0, x[0])
        c.cx(0, 1)
        return tq.expectation(c(), "ZZ").sum()

    y = tp.compile(f)(a)
    y.backward()
    y_ref = f(a_ref)
    y_ref.backward()

    assert float((y - y_ref).abs().item()) <= 1e-6
    assert a.grad is not None
    assert float((a.grad - a_ref.grad).abs().max().item()) <= 1e-5

    ham = tq.Hamiltonian([(-1.0, "ZZ"), (-0.5, "XI"), (-0.5, "IX")], n_qubits=2)
    ang = nn.Parameter(tp.randn(2, 2, 2, device=device))
    ang_ref = nn.Parameter(ang.detach().clone())

    def energy_fn(theta):
        c = tq.Circuit(2, batch=1, device=theta.device, dtype=tp.complex64)
        for w in range(2):
            c.ry(w, theta[0, 0, w])
            c.rz(w, theta[0, 1, w])
        c.cx(0, 1)
        for w in range(2):
            c.ry(w, theta[1, 0, w])
            c.rz(w, theta[1, 1, w])
        return tq.energy(c(), ham).squeeze(0)

    cf = tp.compile(energy_fn)
    e = cf(ang)
    assert e.requires_grad
    e.backward()
    e_ref = energy_fn(ang_ref)
    e_ref.backward()

    assert float((e - e_ref).abs().item()) <= 1e-5
    assert ang.grad is not None
    assert float((ang.grad - ang_ref.grad).abs().max().item()) <= 1e-5


# ---------------------------------------------------------------------------
# P1-42: tp.lumen LRP and DeepLift under CUDA FP16 AMP
# ---------------------------------------------------------------------------


@requires_cuda
def test_p1_42_lumen_lrp_and_deeplift_fp16_amp():
    tp.manual_seed(17)
    mlp = nn.Sequential(nn.Linear(8, 12), nn.ReLU(), nn.Linear(12, 4)).cuda().eval()
    x_mlp = tp.randn(4, 8, device="cuda")

    class _MiniCNN(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.conv1 = nn.Conv2d(3, 6, 3, padding=1)
            self.relu1 = nn.ReLU()
            self.pool1 = nn.MaxPool2d(2)
            self.conv2 = nn.Conv2d(6, 8, 3, padding=1)
            self.relu2 = nn.ReLU()
            self.pool2 = nn.AdaptiveAvgPool2d((1, 1))
            self.fc = nn.Linear(8, 4)

        def forward(self, x: tp.Tensor) -> tp.Tensor:
            h = self.pool1(self.relu1(self.conv1(x)))
            h = self.pool2(self.relu2(self.conv2(h)))
            return self.fc(h.flatten(1))

    cnn = _MiniCNN().cuda().eval()
    x_cnn = tp.randn(4, 3, 16, 16, device="cuda")

    with tp.amp.autocast("cuda", dtype=tp.float16):
        lrp_mlp, lrp_mlp_delta = lumen.LRP(mlp).attribute(
            x_mlp, target=0, return_convergence_delta=True
        )
        dl_mlp, dl_mlp_delta = lumen.DeepLift(mlp).attribute(
            x_mlp, baselines=tp.zeros_like(x_mlp), target=0, return_convergence_delta=True
        )
        lrp_cnn, lrp_cnn_delta = lumen.LRP(cnn).attribute(
            x_cnn, target=1, return_convergence_delta=True
        )
        dl_cnn, dl_cnn_delta = lumen.DeepLift(cnn).attribute(
            x_cnn, baselines=tp.zeros_like(x_cnn), target=1, return_convergence_delta=True
        )

    for tensor in (
        lrp_mlp,
        lrp_mlp_delta,
        dl_mlp,
        dl_mlp_delta,
        lrp_cnn,
        lrp_cnn_delta,
        dl_cnn,
        dl_cnn_delta,
    ):
        assert int(tp.isnan(tensor).sum().item()) == 0
        assert int(tp.isinf(tensor).sum().item()) == 0

    assert float(dl_mlp_delta.abs().max().item()) < 5e-2
    assert float(dl_cnn_delta.abs().max().item()) < 5e-2


# ---------------------------------------------------------------------------
# P2-15: tp.lumen IntegratedGradients vectorized accuracy
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("device", DEVICES)
def test_p2_15_lumen_integrated_gradients_exactness(device):
    tp.manual_seed(23)
    m = nn.Sequential(
        nn.Conv2d(3, 8, 3, padding=1),
        nn.ReLU(),
        nn.AdaptiveAvgPool2d((1, 1)),
        nn.Flatten(),
        nn.Linear(8, 4),
    ).to(device).eval()

    x = tp.randn(4, 3, 8, 8, device=device)
    baselines = tp.randn(4, 3, 8, 8, device=device) * 0.1
    targets = tp.tensor([0, 1, 2, 3], device=device, dtype=tp.int64)

    ig = lumen.IntegratedGradients(m)
    attr, delta = ig.attribute(
        x,
        baselines=baselines,
        target=targets,
        n_steps=24,
        method="gausslegendre",
        return_convergence_delta=True,
    )

    assert attr.shape == x.shape
    assert float(delta.abs().max().item()) < 5e-3

    # Verify against explicit step-by-step quadrature reference.
    from tensorplay.lumen._utils.approximation_methods import approximation_parameters

    step_sizes_fn, alphas_fn = approximation_parameters("gausslegendre")
    step_sizes = step_sizes_fn(24)
    alphas = alphas_fn(24)
    total = tp.zeros_like(x)
    for w, a in zip(step_sizes, alphas):
        xi = (baselines + a * (x - baselines)).detach().requires_grad_(True)
        out = m(xi)
        selected = out.gather(1, targets.unsqueeze(1)).squeeze(1)
        (g,) = tp.autograd.grad(selected.sum(), (xi,))
        total = total + w * g
    ref_attr = total * (x - baselines)
    assert float((attr - ref_attr).abs().max().item()) < 1e-5


# ---------------------------------------------------------------------------
# P1-43: AWQ & SmoothQuant act_pre_scale save/load round-trip
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("use_subclass", [False, True])
def test_p1_43_awq_checkpoint_roundtrip(device, use_subclass):
    tp.manual_seed(29)
    dtype = tp.float16 if device == "cuda" else tp.float32
    base = aoq.Int4WeightOnlyConfig(groupsize=64, tensor_subclass=use_subclass)

    def _make_mlp():
        return nn.Sequential(
            nn.Linear(128, 128), nn.SiLU(), nn.Linear(128, 64)
        ).to(device=device, dtype=dtype).eval()

    m = _make_mlp()
    x_cal = tp.randn(8, 128, device=device, dtype=dtype)
    x_eval = tp.randn(4, 128, device=device, dtype=dtype)

    tp.ao.quantize_(m, aoq.AWQConfig(base, step="prepare", scale_search_space_size=10))
    with tp.no_grad():
        _ = m(x_cal)
    tp.ao.quantize_(m, aoq.AWQConfig(base, step="convert"))
    with tp.no_grad():
        y_q = m(x_eval)

    with tempfile.TemporaryDirectory() as td:
        ckpt = Path(td) / "awq.pt"
        sd_saved = m.state_dict()
        if not use_subclass:
            assert any("act_pre_scale" in k for k in sd_saved.keys())
        tp.save(sd_saved, str(ckpt))
        sd_loaded = tp.load(str(ckpt), weights_only=True)

        m2 = _make_mlp()
        tp.ao.quantize_(m2, aoq.AWQConfig(base, step="prepare_for_loading"))
        tp.ao.quantize_(m2, aoq.AWQConfig(base, step="convert"))
        m2.load_state_dict(sd_loaded)
        with tp.no_grad():
            y_rt = m2(x_eval)

    assert float((y_q - y_rt).abs().max().item()) == 0.0
    if use_subclass:
        assert float((m[0].weight._act_pre_scale - m2[0].weight._act_pre_scale).abs().max().item()) == 0.0
        assert float((m[2].weight._act_pre_scale - m2[2].weight._act_pre_scale).abs().max().item()) == 0.0
    else:
        assert float((m[0].act_pre_scale - m2[0].act_pre_scale).abs().max().item()) == 0.0
        assert float((m[2].act_pre_scale - m2[2].act_pre_scale).abs().max().item()) == 0.0


@pytest.mark.parametrize("use_subclass", [False, True])
def test_p1_43_smoothquant_checkpoint_roundtrip(use_subclass):
    tp.manual_seed(31)
    base = aoq.Int4WeightOnlyConfig(groupsize=64, tensor_subclass=use_subclass)

    def _make_mlp():
        return nn.Sequential(nn.Linear(128, 64)).eval()

    m = _make_mlp()
    x_cal = tp.randn(8, 128)
    x_eval = tp.randn(4, 128)

    tp.ao.quantize_(m, aoq.SmoothQuantConfig(base, step="prepare"))
    with tp.no_grad():
        _ = m(x_cal)
    tp.ao.quantize_(m, aoq.SmoothQuantConfig(base, step="convert"))
    with tp.no_grad():
        y_q = m(x_eval)

    with tempfile.TemporaryDirectory() as td:
        ckpt = Path(td) / "sq.pt"
        sd = m.state_dict()
        if not use_subclass:
            assert any("act_pre_scale" in k for k in sd.keys())
        tp.save(sd, str(ckpt))
        sd_loaded = tp.load(str(ckpt), weights_only=True)

        m2 = _make_mlp()
        tp.ao.quantize_(m2, aoq.SmoothQuantConfig(base, step="prepare"))
        with tp.no_grad():
            _ = m2(tp.randn(2, 128))
        tp.ao.quantize_(m2, aoq.SmoothQuantConfig(base, step="convert"))
        m2.load_state_dict(sd_loaded)
        with tp.no_grad():
            y_rt = m2(x_eval)

    assert float((y_q - y_rt).abs().max().item()) == 0.0


# ---------------------------------------------------------------------------
# P1-46 & P2-16: BitNetLinear compile and AMP dtype preservation
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("device", DEVICES)
def test_p1_46_bitnet_linear_compile(device):
    tp.manual_seed(37)
    m = BitNetLinear(64, 32).to(device)
    m_ref = BitNetLinear(64, 32).to(device)
    m_ref.load_state_dict(m.state_dict())

    x = tp.randn(4, 64, device=device, requires_grad=True)
    x_ref = x.detach().clone().requires_grad_(True)

    cm = tp.compile(m)
    y = cm(x)
    y.sum().backward()

    y_ref = m_ref(x_ref)
    y_ref.sum().backward()

    assert float((y - y_ref).abs().max().item()) <= 1e-4
    assert x.grad is not None and m.weight.grad is not None
    assert float((x.grad - x_ref.grad).abs().max().item()) <= 1e-4
    assert float((m.weight.grad - m_ref.weight.grad).abs().max().item()) <= 1e-3


@requires_cuda
@pytest.mark.parametrize("dtype", [tp.bfloat16, tp.float16, tp.float32])
def test_p2_16_bitnet_linear_preserves_input_dtype_cuda(dtype):
    tp.manual_seed(41)
    m = BitNetLinear(64, 32).cuda()
    x = tp.randn(4, 64, device="cuda", dtype=dtype, requires_grad=True)
    y = m(x)
    assert y.dtype == dtype
    y.sum().backward()
    assert x.grad is not None and x.grad.dtype == dtype
    assert m.weight.grad is not None and m.weight.grad.dtype == m.weight.dtype
    assert m.bias.grad is not None and m.bias.grad.dtype == m.bias.dtype


def test_p2_16_bitnet_linear_packed_preserves_dtype_cpu():
    tp.manual_seed(43)
    m = BitNetLinear(64, 32).eval()
    codes, scale = quantize_bitnet_weight(m.weight)
    packed = pack_ternary(codes)
    x = tp.randn(4, 64, dtype=tp.bfloat16)
    y = bitnet_linear_packed(x, packed, scale, 64, bias=m.bias)
    assert y.dtype == tp.bfloat16
