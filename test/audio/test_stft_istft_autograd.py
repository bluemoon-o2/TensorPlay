"""Tests for STFT (return_complex=False) and ISTFT autograd on CPU and CUDA."""

from __future__ import annotations

import pytest
import tensorplay as tp


HAS_CUDA = tp.cuda.is_available()
requires_cuda = pytest.mark.skipif(not HAS_CUDA, reason="CUDA not available")


@pytest.mark.parametrize("device", ["cpu", pytest.param("cuda", marks=requires_cuda)])
@pytest.mark.parametrize("n_fft,hop,sig_len,batched,dtype", [
    (64, 16, 512, True, tp.float32),   # frames == n_freq == 33
    (128, 16, 512, True, tp.float32),  # frames != n_freq
    (64, 16, 256, False, tp.float64),  # 1D float64
])
def test_stft_return_complex_false_backward(device, n_fft, hop, sig_len, batched, dtype):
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


@pytest.mark.parametrize("device", ["cpu", pytest.param("cuda", marks=requires_cuda)])
@pytest.mark.parametrize("cfg", [
    dict(shape=(2, 33, 33), n_fft=64, hop=16, win=64, use_win=True, center=True, norm=False, onesided=True, length=512),
    dict(shape=(33, 20), n_fft=64, hop=16, win=48, use_win=True, center=True, norm=True, onesided=True, length=None),
    dict(shape=(2, 32, 15), n_fft=63, hop=15, win=63, use_win=True, center=True, norm=False, onesided=True, length=None),
    dict(shape=(2, 64, 15), n_fft=64, hop=16, win=64, use_win=True, center=True, norm=True, onesided=False, length=None),
    dict(shape=(2, 33, 15), n_fft=64, hop=16, win=64, use_win=False, center=False, norm=False, onesided=True, length=200),
])
def test_istft_autograd_finite_diff(device, cfg):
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
def test_istft_real_4d_via_view_as_complex_and_double_backward(device):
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
