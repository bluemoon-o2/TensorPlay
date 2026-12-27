"""Regression tests for Phase 5 C++ / CUDA / Codegen fixes (P0-09..12, P1-30)."""

from __future__ import annotations

import math
import pytest
import tensorplay as tp
import tensorplay.nn as nn
import tensorplay.nn.functional as F


HAS_CUDA = tp.cuda.is_available()
requires_cuda = pytest.mark.skipif(not HAS_CUDA, reason="CUDA not available")


def _cosine_similarity(a: tp.Tensor, b: tp.Tensor) -> float:
    af = a.detach().float().reshape(-1)
    bf = b.detach().float().reshape(-1)
    denom = float(af.norm().item()) * float(bf.norm().item())
    if denom == 0.0:
        return 1.0 if float((af - bf).abs().max().item()) == 0.0 else 0.0
    return float((af * bf).sum().item()) / denom


# ---------------------------------------------------------------------------
# P0-09: Python list indexing under tp.compile
# ---------------------------------------------------------------------------


@requires_cuda
@pytest.mark.parametrize("dtype", [tp.float32, tp.bfloat16])
def test_p0_09_list_index_compile_cuda(dtype):
    tp.manual_seed(42)

    def fn(x, plane_xy, plane_xz):
        g_xy = x[..., [0, 1]].unsqueeze(0)
        g_xz = x[..., [0, 2]].unsqueeze(0)
        f_xy = F.grid_sample(plane_xy, g_xy, align_corners=True)
        f_xz = F.grid_sample(plane_xz, g_xz, align_corners=True)
        return (f_xy + f_xz).sum()

    x_base = tp.randn(4, 6, 3, device="cuda", dtype=dtype) * 0.5
    p_xy_base = tp.randn(1, 8, 16, 16, device="cuda", dtype=dtype)
    p_xz_base = tp.randn(1, 8, 16, 16, device="cuda", dtype=dtype)

    x_e = x_base.clone().requires_grad_(True)
    p_xy_e = p_xy_base.clone().requires_grad_(True)
    p_xz_e = p_xz_base.clone().requires_grad_(True)
    loss_e = fn(x_e, p_xy_e, p_xz_e)
    loss_e.backward()

    compiled = tp.compile(fn)
    loss_f32 = float(fn(x_base.float(), p_xy_base.float(), p_xz_base.float()).item())
    for _ in range(2):
        x_c = x_base.clone().requires_grad_(True)
        p_xy_c = p_xy_base.clone().requires_grad_(True)
        p_xz_c = p_xz_base.clone().requires_grad_(True)
        loss_c = compiled(x_c, p_xy_c, p_xz_c)
        loss_c.backward()

        # In BF16, 1 ULP around |2.15| is 0.015625; compiled accumulates the sum in FP32
        # (closer to FP32 reference) while eager sums in BF16 (~2 ULPs difference).
        tol = 1e-4 if dtype == tp.float32 else 5e-2
        assert abs(float(loss_e.item()) - float(loss_c.item())) < tol
        if dtype == tp.bfloat16:
            assert abs(float(loss_c.item()) - loss_f32) < 2e-2
        assert _cosine_similarity(x_e.grad, x_c.grad) > 0.9999
        assert _cosine_similarity(p_xy_e.grad, p_xy_c.grad) > 0.9999
        assert _cosine_similarity(p_xz_e.grad, p_xz_c.grad) > 0.9999


@requires_cuda
def test_p0_09_list_index_exact_values_compile_cuda():
    def f(x):
        return x[..., [0, 2]]

    x = tp.arange(24, device="cuda", dtype=tp.float32).reshape(2, 4, 3)
    y_e = f(x)
    cf = tp.compile(f)
    for _ in range(3):
        y_c = cf(x)
        assert tuple(y_c.shape) == (2, 4, 2)
        assert float((y_e - y_c).abs().max().item()) == 0.0


# ---------------------------------------------------------------------------
# P0-10: linalg_vector_norm / tp.linalg.norm autograd under tp.compile
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("device", ["cpu", pytest.param("cuda", marks=requires_cuda)])
@pytest.mark.parametrize("ord_val,dim,keepdim", [
    (2, -1, True),
    (2, -1, False),
    (None, None, False),
    (1, -1, True),
    (float("inf"), -1, True),
])
def test_p0_10_linalg_norm_compile_grads(device, ord_val, dim, keepdim):
    tp.manual_seed(7)
    q_base = tp.tensor(
        [[1.0, -2.0, 3.0, -4.0], [0.5, 1.5, -0.25, 2.0]],
        device=device,
        dtype=tp.float32,
    )

    def f(q):
        n = tp.linalg.norm(q, ord=ord_val, dim=dim, keepdim=keepdim)
        return q / (n + 1e-8) if keepdim or dim is None else n

    q_e = q_base.clone().requires_grad_(True)
    y_e = f(q_e)
    w = tp.linspace(0.1, 1.0, y_e.numel(), device=device, dtype=tp.float32).reshape(y_e.shape)
    (y_e * w).sum().backward()

    q_c = q_base.clone().requires_grad_(True)
    y_c = tp.compile(f)(q_c)
    (y_c * w).sum().backward()

    assert q_c.grad is not None
    assert float((y_e - y_c).abs().max().item()) < 1e-5
    assert float((q_e.grad - q_c.grad).abs().max().item()) < 1e-5
    assert _cosine_similarity(q_e.grad, q_c.grad) > 0.999999


@pytest.mark.parametrize("device", ["cpu", pytest.param("cuda", marks=requires_cuda)])
def test_p0_10_linalg_vector_norm_dim_none_compile(device):
    q_base = tp.tensor(
        [[1.0, -2.0, 3.0, -4.0], [0.5, 1.5, -0.25, 2.0]],
        device=device,
        dtype=tp.float32,
    )
    q_e = q_base.clone().requires_grad_(True)
    tp.linalg.vector_norm(q_e, ord=2, dim=None).backward()
    q_c = q_base.clone().requires_grad_(True)
    tp.compile(lambda x: tp.linalg.vector_norm(x, ord=2, dim=None))(q_c).backward()
    assert q_c.grad is not None
    assert float((q_e.grad - q_c.grad).abs().max().item()) < 1e-6


@requires_cuda
def test_p0_10_standalone_linalg_norm_compile_cuda():
    q = tp.tensor([[1.0, -2.0, 3.0, -4.0]], device="cuda", requires_grad=True)
    cf = tp.compile(lambda x: tp.linalg.norm(x, dim=-1, keepdim=True))
    y = cf(q)
    assert y.requires_grad
    y.sum().backward()
    expected = q.detach() / q.detach().norm(dim=-1, keepdim=True)
    assert float((q.grad - expected).abs().max().item()) < 1e-5


# ---------------------------------------------------------------------------
# P0-11: CUDA LayerNorm under amp.autocast and direct mixed-dtype calls
# ---------------------------------------------------------------------------


@requires_cuda
@pytest.mark.parametrize("amp_dtype", [tp.bfloat16, tp.float16])
def test_p0_11_cuda_layernorm_autocast(amp_dtype):
    tp.manual_seed(123)
    x_f32 = tp.randn(2, 4, 128, device="cuda", dtype=tp.float32)
    x_lp = x_f32.to(amp_dtype).detach().requires_grad_(True)
    ln = nn.LayerNorm(128).to("cuda")
    ln_ref = nn.LayerNorm(128).to("cuda")
    ln_ref.weight.data.copy_(ln.weight.data)
    ln_ref.bias.data.copy_(ln.bias.data)

    with tp.amp.autocast("cuda", dtype=amp_dtype):
        y = ln(x_lp)
    assert y.dtype == tp.float32
    grad_y = tp.randn_like(y)
    y.backward(grad_y)

    x_ref = x_lp.detach().float().requires_grad_(True)
    y_ref = ln_ref(x_ref)
    y_ref.backward(grad_y)

    assert not bool(tp.isnan(y).any().item())
    assert not bool(tp.isnan(x_lp.grad).any().item())
    assert not bool(tp.isnan(ln.weight.grad).any().item())
    assert not bool(tp.isnan(ln.bias.grad).any().item())

    assert float((y - y_ref).abs().max().item()) < 1e-4
    assert _cosine_similarity(y, y_ref) > 0.99999
    assert _cosine_similarity(x_lp.grad, x_ref.grad) > 0.999
    assert _cosine_similarity(ln.weight.grad, ln_ref.weight.grad) > 0.9999
    assert _cosine_similarity(ln.bias.grad, ln_ref.bias.grad) > 0.9999


@requires_cuda
@pytest.mark.parametrize("in_dtype", [tp.bfloat16, tp.float16])
def test_p0_11_cuda_layernorm_direct_mixed_dtype(in_dtype):
    tp.manual_seed(99)
    x = tp.randn(3, 5, 64, device="cuda", dtype=in_dtype).detach().requires_grad_(True)
    w = tp.ones(64, device="cuda", dtype=tp.float32, requires_grad=True)
    b = tp.zeros(64, device="cuda", dtype=tp.float32, requires_grad=True)

    y = F.layer_norm(x, (64,), w, b)
    assert y.dtype == in_dtype
    g = tp.randn_like(y)
    y.backward(g)

    x_ref = x.detach().float().requires_grad_(True)
    w_ref = w.detach().clone().requires_grad_(True)
    b_ref = b.detach().clone().requires_grad_(True)
    y_ref = F.layer_norm(x_ref, (64,), w_ref, b_ref)
    y_ref.backward(g.float())

    assert x.grad.dtype == in_dtype
    assert w.grad.dtype == tp.float32
    assert b.grad.dtype == tp.float32
    assert not bool(tp.isnan(y).any().item())
    assert not bool(tp.isnan(w.grad).any().item())
    assert not bool(tp.isnan(b.grad).any().item())
    assert _cosine_similarity(y, y_ref) > 0.999
    assert _cosine_similarity(x.grad, x_ref.grad) > 0.999
    assert _cosine_similarity(w.grad, w_ref.grad) > 0.999
    assert _cosine_similarity(b.grad, b_ref.grad) > 0.999


# ---------------------------------------------------------------------------
# P0-12: stft(..., return_complex=False).backward() on CPU & CUDA
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("device", ["cpu", pytest.param("cuda", marks=requires_cuda)])
@pytest.mark.parametrize("n_fft,hop,sig_len,batched,dtype", [
    (64, 16, 512, True, tp.float32),   # frames == n_freq == 33 (prior heap overflow case)
    (128, 16, 512, True, tp.float32),  # frames != n_freq
    (64, 16, 256, False, tp.float64),  # 1D float64
])
def test_p0_12_stft_return_complex_false_backward(device, n_fft, hop, sig_len, batched, dtype):
    tp.manual_seed(17)
    shape = (2, sig_len) if batched else (sig_len,)
    wav_base = tp.randn(shape, device=device, dtype=dtype)
    win_base = tp.hann_window(n_fft, device=device, dtype=dtype)

    # Real 4D / 3D output path (return_complex=False)
    wav_r = wav_base.clone().requires_grad_(True)
    win_r = win_base.clone().requires_grad_(True)
    s_real = tp.stft(wav_r, n_fft=n_fft, hop_length=hop, window=win_r, return_complex=False)
    loss_r = (s_real * s_real).mean()
    loss_r.backward()

    # Complex output path (return_complex=True)
    wav_c = wav_base.clone().requires_grad_(True)
    win_c = win_base.clone().requires_grad_(True)
    s_cplx = tp.stft(wav_c, n_fft=n_fft, hop_length=hop, window=win_c, return_complex=True)
    s_cplx_as_real = tp.view_as_real(s_cplx)
    loss_c = (s_cplx_as_real * s_cplx_as_real).mean()
    loss_c.backward()

    tol = 1e-5 if dtype == tp.float32 else 1e-11
    assert float((wav_r.grad - wav_c.grad).abs().max().item()) < tol
    assert float((win_r.grad - win_c.grad).abs().max().item()) < tol


# ---------------------------------------------------------------------------
# P1-30: istft autograd on CPU & CUDA
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("device", ["cpu", pytest.param("cuda", marks=requires_cuda)])
@pytest.mark.parametrize("cfg", [
    dict(shape=(2, 33, 33), n_fft=64, hop=16, win=64, use_win=True, center=True, norm=False, onesided=True, length=512),
    dict(shape=(33, 20), n_fft=64, hop=16, win=48, use_win=True, center=True, norm=True, onesided=True, length=None),
    dict(shape=(2, 32, 15), n_fft=63, hop=15, win=63, use_win=True, center=True, norm=False, onesided=True, length=None),
    dict(shape=(2, 64, 15), n_fft=64, hop=16, win=64, use_win=True, center=True, norm=True, onesided=False, length=None),
    dict(shape=(2, 33, 15), n_fft=64, hop=16, win=64, use_win=False, center=False, norm=False, onesided=True, length=200),
])
def test_p1_30_istft_autograd_finite_diff(device, cfg):
    tp.manual_seed(31)
    re = tp.randn(cfg["shape"], device=device, dtype=tp.float64)
    im = tp.randn(cfg["shape"], device=device, dtype=tp.float64)
    spec = tp.complex(re, im).detach().requires_grad_(True)
    win = tp.hann_window(cfg["win"], device=device, dtype=tp.float64) if cfg["use_win"] else None

    rec = tp.istft(
        spec,
        n_fft=cfg["n_fft"],
        hop_length=cfg["hop"],
        win_length=cfg["win"],
        window=win,
        center=cfg["center"],
        normalized=cfg["norm"],
        onesided=cfg["onesided"],
        length=cfg["length"],
    )
    assert rec.requires_grad
    assert rec.grad_fn is not None

    # Random linear functional L(spec) = <g_out, istft(spec)>
    # Since istft is linear in spec, analytical directional derivative equals
    # Re(<spec.grad, d_spec>) to machine precision.
    g_out = tp.randn_like(rec)
    (rec * g_out).sum().backward()
    assert spec.grad is not None
    assert spec.grad.shape == spec.shape
    assert spec.grad.dtype == spec.dtype

    d_re = tp.randn(cfg["shape"], device=device, dtype=tp.float64)
    d_im = tp.randn(cfg["shape"], device=device, dtype=tp.float64)
    d_spec = tp.complex(d_re, d_im)
    eps = 1e-6
    with tp.no_grad():
        rec_p = tp.istft(
            spec.detach() + eps * d_spec,
            n_fft=cfg["n_fft"],
            hop_length=cfg["hop"],
            win_length=cfg["win"],
            window=win,
            center=cfg["center"],
            normalized=cfg["norm"],
            onesided=cfg["onesided"],
            length=cfg["length"],
        )
        rec_m = tp.istft(
            spec.detach() - eps * d_spec,
            n_fft=cfg["n_fft"],
            hop_length=cfg["hop"],
            win_length=cfg["win"],
            window=win,
            center=cfg["center"],
            normalized=cfg["norm"],
            onesided=cfg["onesided"],
            length=cfg["length"],
        )
        fd = float(((rec_p - rec_m) * g_out).sum().item()) / (2.0 * eps)
        g_real = tp.view_as_real(spec.grad)
        d_real = tp.view_as_real(d_spec)
        analytic = float((g_real * d_real).sum().item())

    assert abs(fd - analytic) < 1e-7 * (1.0 + abs(analytic)), f"fd={fd} vs analytic={analytic}"


@pytest.mark.parametrize("device", ["cpu", pytest.param("cuda", marks=requires_cuda)])
def test_p1_30_istft_real_4d_via_view_as_complex_and_double_backward(device):
    tp.manual_seed(55)
    wav = tp.randn(2, 512, device=device, dtype=tp.float32, requires_grad=True)
    win = tp.hann_window(64, device=device, dtype=tp.float32)
    spec_4d = tp.stft(wav, n_fft=64, hop_length=16, window=win, return_complex=False)
    spec_c = tp.view_as_complex(spec_4d.contiguous())
    rec = tp.istft(spec_c, n_fft=64, hop_length=16, window=win, length=512)
    assert rec.requires_grad
    assert float((rec - wav).abs().max().item()) < 1e-5
    loss = (rec * rec).sum()
    loss.backward()
    assert wav.grad is not None
    # Since rec == wav, d/dwav sum(wav^2) == 2 * wav
    assert float((wav.grad - 2.0 * wav.detach()).abs().max().item()) < 1e-4

    # Double backward check via autograd.grad(..., create_graph=True)
    spec2 = tp.complex(
        tp.randn(2, 33, 33, device=device, dtype=tp.float32),
        tp.randn(2, 33, 33, device=device, dtype=tp.float32),
    ).detach().requires_grad_(True)
    rec2 = tp.istft(spec2, n_fft=64, hop_length=16, window=win, length=512)
    (g_spec,) = tp.autograd.grad((rec2 * rec2).sum(), (spec2,), create_graph=True)
    assert g_spec.requires_grad
    g2_loss = (tp.view_as_real(g_spec) ** 2).sum()
    (h_spec,) = tp.autograd.grad(g2_loss, (spec2,))
    assert h_spec.shape == spec2.shape
    assert not bool(tp.isnan(tp.view_as_real(h_spec)).any().item())
