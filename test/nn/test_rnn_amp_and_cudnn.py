"""Tests for CUDA AMP autocast and cuDNN sequence-level RNN/LSTM/GRU modules."""

from __future__ import annotations

import pytest
import tensorplay as tp
import tensorplay.nn as nn


# ---------------------------------------------------------------------------
# RNN AMP autocast behavior
# ---------------------------------------------------------------------------


@pytest.mark.skipif(not tp.cuda.is_available(), reason="CUDA required")
@pytest.mark.parametrize("amp_dtype", [tp.bfloat16, tp.float16])
def test_rnn_modules_cuda_amp(amp_dtype):
    lin = nn.Linear(16, 16).cuda()
    lstm = nn.LSTM(16, 24, num_layers=2, batch_first=True, bidirectional=True).cuda()
    gru = nn.GRU(16, 24, num_layers=2, batch_first=True, bidirectional=True).cuda()
    rnn_t = nn.RNN(16, 24, num_layers=2, nonlinearity="tanh", batch_first=True, bidirectional=True).cuda()
    rnn_r = nn.RNN(16, 24, num_layers=2, nonlinearity="relu", batch_first=True, bidirectional=True).cuda()
    cell = nn.LSTMCell(16, 24).cuda()

    x = tp.randn(4, 8, 16, device="cuda", requires_grad=True)
    h0 = tp.randn(4, 4, 24, device="cuda")
    c0 = tp.randn(4, 4, 24, device="cuda")

    with tp.amp.autocast("cuda", dtype=amp_dtype):
        lx = lin(x)
        y_l, (hl, cl) = lstm(lx)
        y_l2, _ = lstm(lx, (h0, c0))
        y_g, hg = gru(lx, h0)
        y_rt, _ = rnn_t(lx, h0)
        y_rr, _ = rnn_r(lx, h0)
        hc, cc = cell(lx[:, 0], (h0[0], c0[0]))
        loss = (
            y_l.float().pow(2).mean()
            + y_l2.float().pow(2).mean()
            + y_g.float().pow(2).mean()
            + y_rt.float().pow(2).mean()
            + y_rr.float().pow(2).mean()
            + hc.float().pow(2).mean()
        )
    loss.backward()

    for out in (y_l, hl, cl, y_l2, y_g, hg, y_rt, y_rr, hc, cc):
        assert out.dtype == amp_dtype
    for mod in (lin, lstm, gru, rnn_t, rnn_r, cell):
        for p in mod.parameters():
            assert p.grad is not None
            assert tp.isfinite(p.grad).all().item()


@pytest.mark.skipif(not tp.cuda.is_available(), reason="CUDA required")
def test_rnn_amp_preserves_float64():
    lstm = nn.LSTM(8, 12, batch_first=True).cuda().double()
    x = tp.randn(2, 5, 8, device="cuda", dtype=tp.float64)
    with tp.amp.autocast("cuda", dtype=tp.bfloat16):
        y, (hn, cn) = lstm(x)
    assert y.dtype == tp.float64
    assert hn.dtype == tp.float64
    assert cn.dtype == tp.float64


# ---------------------------------------------------------------------------
# CUDA cuDNN sequence-level RNNs (LSTM, GRU, RNN tanh/relu)
# ---------------------------------------------------------------------------


def _run_rnn_module(module, x, h0=None, retain_graph=False):
    out, hn = module(x, h0)
    if isinstance(hn, tuple):
        loss = (out * 0.7).sum() + (hn[0] * 0.3).sum() + (hn[1] * 0.2).sum()
    else:
        loss = (out * 0.7).sum() + (hn * 0.3).sum()
    loss.backward(retain_graph=retain_graph)
    grads = [x.grad.detach().cpu().clone()]
    if h0 is not None:
        if isinstance(h0, tuple):
            grads.append(h0[0].grad.detach().cpu().clone())
            grads.append(h0[1].grad.detach().cpu().clone())
        else:
            grads.append(h0.grad.detach().cpu().clone())
    for p in module.parameters():
        grads.append(p.grad.detach().cpu().clone())
    out_cpu = out.detach().cpu().clone()
    hn_cpu = (
        (hn[0].detach().cpu().clone(), hn[1].detach().cpu().clone())
        if isinstance(hn, tuple)
        else hn.detach().cpu().clone()
    )
    return out_cpu, hn_cpu, grads


def _make_rnn(kind, input_size, hidden_size, num_layers, bias, batch_first, bidirectional, dropout=0.0):
    if kind == "lstm":
        return nn.LSTM(
            input_size,
            hidden_size,
            num_layers=num_layers,
            bias=bias,
            batch_first=batch_first,
            dropout=dropout,
            bidirectional=bidirectional,
        )
    if kind == "gru":
        return nn.GRU(
            input_size,
            hidden_size,
            num_layers=num_layers,
            bias=bias,
            batch_first=batch_first,
            dropout=dropout,
            bidirectional=bidirectional,
        )
    return nn.RNN(
        input_size,
        hidden_size,
        num_layers=num_layers,
        nonlinearity=kind,
        bias=bias,
        batch_first=batch_first,
        dropout=dropout,
        bidirectional=bidirectional,
    )


@pytest.mark.skipif(not tp.cuda.is_available(), reason="CUDA required")
@pytest.mark.parametrize("kind", ["lstm", "gru", "tanh", "relu"])
@pytest.mark.parametrize("bias", [True, False])
@pytest.mark.parametrize("batch_first", [False, True])
@pytest.mark.parametrize("bidirectional", [False, True])
def test_cuda_cudnn_rnn_forward_backward_matches_cpu(kind, bias, batch_first, bidirectional):
    tp.manual_seed(1234)
    prev_tf32 = tp.backends.cudnn.allow_tf32
    tp.backends.cudnn.allow_tf32 = False
    try:
        F, H, L, B, T = 12, 16, 2, 4, 5
        dirs = 2 if bidirectional else 1
        m_cpu = _make_rnn(kind, F, H, L, bias, batch_first, bidirectional)
        m_gpu = _make_rnn(kind, F, H, L, bias, batch_first, bidirectional)
        with tp.no_grad():
            for pg, pc in zip(m_gpu.parameters(), m_cpu.parameters()):
                pg.copy_(pc)
        m_gpu = m_gpu.to("cuda")

        x_shape = (B, T, F) if batch_first else (T, B, F)
        x_base = tp.randn(x_shape)
        x_cpu = x_base.clone().requires_grad_(True)
        x_gpu = x_base.to("cuda").detach().requires_grad_(True)

        if kind == "lstm":
            h_base = tp.randn(L * dirs, B, H)
            c_base = tp.randn(L * dirs, B, H)
            h_cpu = (h_base.clone().requires_grad_(True), c_base.clone().requires_grad_(True))
            h_gpu = (
                h_base.to("cuda").detach().requires_grad_(True),
                c_base.to("cuda").detach().requires_grad_(True),
            )
        else:
            h_base = tp.randn(L * dirs, B, H)
            h_cpu = h_base.clone().requires_grad_(True)
            h_gpu = h_base.to("cuda").detach().requires_grad_(True)

        out_cpu, hn_cpu, grads_cpu = _run_rnn_module(m_cpu, x_cpu, h_cpu)
        out_gpu, hn_gpu, grads_gpu = _run_rnn_module(m_gpu, x_gpu, h_gpu)

        assert tp.allclose(out_gpu, out_cpu, rtol=1e-4, atol=1e-4)
        if kind == "lstm":
            assert tp.allclose(hn_gpu[0], hn_cpu[0], rtol=1e-4, atol=1e-4)
            assert tp.allclose(hn_gpu[1], hn_cpu[1], rtol=1e-4, atol=1e-4)
        else:
            assert tp.allclose(hn_gpu, hn_cpu, rtol=1e-4, atol=1e-4)

        assert len(grads_gpu) == len(grads_cpu)
        for gg, gc in zip(grads_gpu, grads_cpu):
            assert tp.allclose(gg, gc, rtol=1e-3, atol=1e-3)
    finally:
        tp.backends.cudnn.allow_tf32 = prev_tf32


@pytest.mark.skipif(not tp.cuda.is_available(), reason="CUDA required")
@pytest.mark.parametrize("dtype", [tp.float32, tp.float16, tp.bfloat16, tp.float64])
def test_cuda_cudnn_lstm_dtypes_and_t1_decoder(dtype):
    tp.manual_seed(42)
    m = nn.LSTM(32, 64, num_layers=1, batch_first=True).to(device="cuda", dtype=dtype)
    # T=1 decoder step (batch_first zero-copy reshape fast path)
    x = tp.randn(8, 1, 32, device="cuda", dtype=dtype, requires_grad=True)
    h0 = tp.randn(1, 8, 64, device="cuda", dtype=dtype, requires_grad=True)
    c0 = tp.randn(1, 8, 64, device="cuda", dtype=dtype, requires_grad=True)
    out, (hy, cy) = m(x, (h0, c0))
    assert out.shape == (8, 1, 64)
    assert out.dtype == dtype
    loss = out.sum() + hy.sum() + cy.sum()
    loss.backward()
    assert x.grad is not None and tp.isfinite(x.grad).all().item()
    assert h0.grad is not None and tp.isfinite(h0.grad).all().item()
    assert c0.grad is not None and tp.isfinite(c0.grad).all().item()
    for p in m.parameters():
        assert p.grad is not None and tp.isfinite(p.grad).all().item()


@pytest.mark.skipif(not tp.cuda.is_available(), reason="CUDA required")
def test_cuda_cudnn_lstm_retain_graph_and_hidden_only_grad():
    tp.manual_seed(7)
    m = nn.LSTM(16, 24, num_layers=2, batch_first=True).to("cuda")
    x = tp.randn(4, 6, 16, device="cuda", requires_grad=True)
    out, (hy, cy) = m(x)
    # Second backward exercises cache-miss forward replay in cudnn_rnn_backward.
    (out.sum() + hy.sum()).backward(retain_graph=True)
    gx1 = x.grad.clone()
    gw1 = m.weight_ih_l0.grad.clone()
    x.grad.zero_()
    for p in m.parameters():
        p.grad.zero_()
    (out.sum() + hy.sum()).backward()
    assert tp.allclose(x.grad, gx1, rtol=1e-4, atol=1e-4)
    assert tp.allclose(m.weight_ih_l0.grad, gw1, rtol=1e-4, atol=1e-4)

    # Hidden-only loss (grad_y undefined, grad_cy undefined)
    x2 = tp.randn(4, 6, 16, device="cuda", requires_grad=True)
    for p in m.parameters():
        p.grad.zero_()
    _, (hy2, _) = m(x2)
    hy2.sum().backward()
    assert x2.grad is not None and tp.isfinite(x2.grad).all().item()
    assert m.weight_ih_l0.grad is not None and tp.isfinite(m.weight_ih_l0.grad).all().item()


@pytest.mark.skipif(not tp.cuda.is_available(), reason="CUDA required")
def test_cuda_cudnn_lstm_dropout_fallback_and_no_grad_no_leak():
    tp.manual_seed(9)
    m = nn.LSTM(16, 24, num_layers=2, dropout=0.2, batch_first=True).to("cuda")
    m.train()
    x = tp.randn(4, 5, 16, device="cuda", requires_grad=True)
    out, (hy, cy) = m(x)
    (out.sum() + hy.sum() + cy.sum()).backward()
    assert x.grad is not None and tp.isfinite(x.grad).all().item()

    # Repeated no_grad forwards should not accumulate reserve cache memory.
    m.eval()
    tp.cuda.synchronize()
    before = tp.cuda.memory_allocated()
    with tp.no_grad():
        for _ in range(30):
            y, _ = m(tp.randn(8, 12, 16, device="cuda"))
            del y
    tp.cuda.synchronize()
    after = tp.cuda.memory_allocated()
    assert after - before < 2 * 1024 * 1024
