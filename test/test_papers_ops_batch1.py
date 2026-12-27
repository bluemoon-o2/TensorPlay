"""Regression tests for RNN AMP (P1-13), sparse COO/coalesce autograd (P1-05),
and sparse mm/matmul/t dispatch (P1-06).
"""

import pytest
import tensorplay as tp
import tensorplay.nn as nn


DEVICES = ["cpu"] + (["cuda"] if tp.cuda.is_available() else [])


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


@pytest.mark.parametrize("device", DEVICES)
def test_sparse_coo_and_coalesce_autograd(device):
    idx = tp.tensor([[0, 0, 1], [0, 1, 1]], dtype=tp.int64, device=device)
    val = tp.tensor([1.0, 2.0, 0.5], dtype=tp.float32, device=device, requires_grad=True)

    s1 = tp.sparse_coo_tensor(idx, val, (2, 2))
    assert s1.requires_grad is True
    assert s1.grad_fn is not None

    s2 = tp.sparse_coo_tensor(idx, val, (2, 2), requires_grad=True).coalesce()
    assert s2.requires_grad is True
    assert s2.is_coalesced() is True

    # Duplicate coordinates: both entries at (0, 0) must receive the gradient.
    idx_dup = tp.tensor([[0, 0, 1], [0, 0, 1]], dtype=tp.int64, device=device)
    val_dup = tp.tensor([1.0, 2.0, 0.5], dtype=tp.float32, device=device, requires_grad=True)
    sd = tp.sparse_coo_tensor(idx_dup, val_dup, (2, 2)).coalesce()
    assert sd.requires_grad is True
    w = tp.tensor([[10.0, 20.0], [30.0, 40.0]], dtype=tp.float32, device=device)
    out = sd @ w
    out.sum().backward()
    assert val_dup.grad is not None
    expected = tp.tensor([30.0, 30.0, 70.0], dtype=tp.float32, device=device)
    assert (val_dup.grad - expected).abs().max().item() < 1e-5

    # Leaf sparse tensor with explicit requires_grad=True keeps grad across coalesce().
    val_plain = tp.tensor([1.0, 2.0, 0.5], dtype=tp.float32, device=device)
    s_leaf = tp.sparse_coo_tensor(idx_dup, val_plain, (2, 2), requires_grad=True)
    assert s_leaf.requires_grad is True
    s_leaf_c = s_leaf.coalesce()
    assert s_leaf_c.requires_grad is True
    s_leaf_c.to_dense().sum().backward()
    assert s_leaf.grad is not None


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("layout", ["coo", "csr"])
def test_sparse_mm_matmul_t_forward_backward(device, layout):
    idx = tp.tensor([[0, 0, 1, 2], [0, 2, 1, 0]], dtype=tp.int64, device=device)
    val = tp.tensor([1.5, -2.0, 3.0, 0.5], dtype=tp.float32, device=device)
    sp = tp.sparse_coo_tensor(idx, val, (3, 3), device=device).coalesce()
    if layout == "csr":
        sp = sp.to_sparse_csr()
    dense_ref = sp.to_dense()

    # Check .t() forward value
    sp_t = sp.t()
    assert (sp_t.to_dense() - dense_ref.t()).abs().max().item() < 1e-6

    for op in (lambda a, b: a @ b, tp.mm):
        x = tp.randn(3, 5, dtype=tp.float32, device=device, requires_grad=True)
        x_ref = x.detach().clone().requires_grad_(True)
        w_out = tp.randn(3, 5, dtype=tp.float32, device=device)

        y = op(sp, x)
        y_ref = op(dense_ref, x_ref)
        assert not y.is_sparse
        assert (y - y_ref).abs().max().item() < 1e-5

        (y * w_out).sum().backward()
        (y_ref * w_out).sum().backward()
        assert x.grad is not None
        assert (x.grad - x_ref.grad).abs().max().item() < 1e-5
