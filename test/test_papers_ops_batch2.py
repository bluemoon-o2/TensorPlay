"""Regression tests for P2-04 (cuDNN CUDA RNNs) and P2-01 (CPU scatter/gather/index_add)."""

import pytest
import tensorplay as tp
import tensorplay.nn as nn


# ---------------------------------------------------------------------------
# P2-04: CUDA cuDNN sequence-level RNNs (LSTM, GRU, RNN tanh/relu)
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


# ---------------------------------------------------------------------------
# P2-01: CPU broadcast-inner scatter_add / scatter / gather / scatter_reduce / index_add
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("shape_cfg", [(64, 512, 4, 16), (256, 3000, 4, 24)])
def test_cpu_broadcast_inner_gather_and_scatter_add_match_contiguous(shape_cfg):
    N, E, H, D = shape_cfg
    tp.manual_seed(101)
    edge_dst = tp.randint(0, N, (E,), dtype=tp.int64)
    idx_expand = edge_dst.view(E, 1, 1).expand(E, H, D)
    idx_contig = idx_expand.contiguous()

    # Gather forward
    table = tp.randn(N, H, D)
    g_fast = table.gather(0, idx_expand)
    g_ref = table.gather(0, idx_contig)
    assert tp.equal(g_fast, g_ref)

    # scatter_add forward + backward (both serial and cache-line-parallel sizes)
    src_a = tp.randn(E, H, D, requires_grad=True)
    src_b = src_a.detach().clone().requires_grad_(True)
    base_a = tp.randn(N, H, D, requires_grad=True)
    base_b = base_a.detach().clone().requires_grad_(True)

    y_fast = base_a.scatter_add(0, idx_expand, src_a)
    y_ref = base_b.scatter_add(0, idx_contig, src_b)
    assert tp.allclose(y_fast, y_ref, rtol=1e-5, atol=1e-5)

    w = tp.randn(N, H, D)
    (y_fast * w).sum().backward()
    (y_ref * w).sum().backward()
    assert tp.allclose(base_a.grad, base_b.grad, rtol=1e-5, atol=1e-5)
    assert tp.allclose(src_a.grad, src_b.grad, rtol=1e-5, atol=1e-5)

    # In-place scatter_add_ and scatter_
    buf_fast = base_a.detach().clone()
    buf_ref = base_a.detach().clone()
    buf_fast.scatter_add_(0, idx_expand, src_a.detach())
    buf_ref.scatter_add_(0, idx_contig, src_a.detach())
    assert tp.allclose(buf_fast, buf_ref, rtol=1e-5, atol=1e-5)

    buf_fast2 = base_a.detach().clone()
    buf_ref2 = base_a.detach().clone()
    buf_fast2.scatter_(0, idx_expand, src_a.detach())
    buf_ref2.scatter_(0, idx_contig, src_a.detach())
    assert tp.equal(buf_fast2, buf_ref2)


@pytest.mark.parametrize("reduce", ["amax", "amin", "sum", "mean", "prod"])
@pytest.mark.parametrize("include_self", [True, False])
def test_cpu_broadcast_inner_scatter_reduce_forward_backward_ties(reduce, include_self):
    tp.manual_seed(202)
    N, E, H = 32, 400, 8
    edge_dst = tp.randint(0, N, (E,), dtype=tp.int64)
    idx_expand = edge_dst.unsqueeze(1).expand(E, H)
    idx_contig = idx_expand.contiguous()

    # Quantize to introduce deliberate ties in amax/amin backward (avoid zeros for prod).
    if reduce == "prod":
        raw_src = tp.randint(1, 4, (E, H)).to(tp.float32) * 0.5
        raw_base = tp.randint(1, 4, (N, H)).to(tp.float32) * 0.5
    else:
        raw_src = tp.randint(-3, 4, (E, H)).to(tp.float32) * 0.5
        raw_base = tp.randint(-3, 4, (N, H)).to(tp.float32) * 0.5

    src_a = raw_src.clone().requires_grad_(True)
    src_b = raw_src.clone().requires_grad_(True)
    base_a = raw_base.clone().requires_grad_(True)
    base_b = raw_base.clone().requires_grad_(True)

    y_fast = base_a.scatter_reduce(0, idx_expand, src_a, reduce=reduce, include_self=include_self)
    y_ref = base_b.scatter_reduce(0, idx_contig, src_b, reduce=reduce, include_self=include_self)
    assert tp.allclose(y_fast, y_ref, rtol=1e-5, atol=1e-5)

    w = tp.randn(N, H)
    (y_fast * w).sum().backward()
    (y_ref * w).sum().backward()
    assert tp.allclose(base_a.grad, base_b.grad, rtol=1e-5, atol=1e-5)
    assert tp.allclose(src_a.grad, src_b.grad, rtol=1e-5, atol=1e-5)


@pytest.mark.parametrize("cfg", [(512, 7086, 4), (128, 3000, 64)])
def test_cpu_index_add_small_and_wide_inner(cfg):
    N, E, inner = cfg
    tp.manual_seed(303)
    idx = tp.randint(0, N, (E,), dtype=tp.int64)
    src = tp.randn(E, inner)
    base = tp.randn(N, inner)

    out = base.index_add(0, idx, src)
    ref = base.clone()
    idx_list = idx.tolist()
    # Reference via scatter_add on contiguous index
    ref = base.scatter_add(0, idx.unsqueeze(1).expand(E, inner).contiguous(), src)
    assert tp.allclose(out, ref, rtol=1e-5, atol=1e-5)

    # In-place index_add_
    inplace = base.clone()
    inplace.index_add_(0, idx, src)
    assert tp.allclose(inplace, ref, rtol=1e-5, atol=1e-5)
