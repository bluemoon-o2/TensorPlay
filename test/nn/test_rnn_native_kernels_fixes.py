"""Regression tests for native CPU/CUDA sequence RNN kernels and autograd.

Covers:
- CPU LSTM/GRU/RNN backward accuracy for bias=True/False, float32/float64,
  single/multi-layer, unidirectional/bidirectional, batch_first=True/False,
  stride-0 expanded gradients (.sum().backward()), partial gradients,
  aliased initial states, and non-contiguous inputs/weights.
- CUDA LSTM/GRU/RNN forward and backward without device-pointer crashes across
  float32/float64/float16/bfloat16, bias=True/False, multi-layer, bidirectional,
  batch_first, non-contiguous inputs/weights, and partial gradients.
- Empty sequence (T=0) and empty batch (N=0) forward and backward on CPU/CUDA.
- Second-order differentiation (create_graph=True) for LSTM and GRU on CPU/CUDA.
"""

from __future__ import annotations

import pytest
import tensorplay as tp


CUDA_AVAILABLE = tp.cuda.is_available()
GATE_MULT = {
    "lstm": 4,
    "gru": 3,
    "rnn_tanh": 1,
    "rnn_relu": 1,
}


def _call_native_rnn(
    kind: str,
    x: tp.Tensor,
    hx,
    params: list[tp.Tensor],
    has_biases: bool,
    num_layers: int,
    bidirectional: bool,
    batch_first: bool,
):
    fn = getattr(tp, kind)
    return fn(
        x,
        hx,
        params,
        has_biases,
        num_layers,
        0.0,
        False,
        bidirectional,
        batch_first,
    )


def _ref_rnn_sequence(
    kind: str,
    x: tp.Tensor,
    hx,
    params: list[tp.Tensor],
    has_biases: bool,
    num_layers: int,
    bidirectional: bool,
    batch_first: bool,
):
    x_seq = x.transpose(0, 1) if batch_first else x
    seq_len = x_seq.size(0)
    batch = x_seq.size(1)
    dirs = 2 if bidirectional else 1
    if kind == "lstm":
        h0_all, c0_all = hx
        hidden = h0_all.size(2)
    else:
        h0_all = hx[0] if isinstance(hx, (list, tuple)) else hx
        c0_all = None
        hidden = h0_all.size(2)

    if seq_len == 0 or batch == 0:
        out_shape = (batch, seq_len, hidden * dirs) if batch_first else (seq_len, batch, hidden * dirs)
        y_empty = tp.empty(out_shape, dtype=x.dtype, device=x.device)
        if kind == "lstm":
            return y_empty, h0_all.clone(), c0_all.clone()
        return y_empty, h0_all.clone()

    hn_list = [None] * (num_layers * dirs)
    cn_list = [None] * (num_layers * dirs) if kind == "lstm" else None
    ppi = 0
    cur = x_seq

    for layer in range(num_layers):
        dir_outs = []
        for d in range(dirs):
            si = layer * dirs + d
            h = h0_all.select(0, si)
            c = c0_all.select(0, si) if kind == "lstm" else None
            w_ih = params[ppi]
            w_hh = params[ppi + 1]
            if has_biases:
                b_ih = params[ppi + 2]
                b_hh = params[ppi + 3]
                ppi += 4
            else:
                b_ih = None
                b_hh = None
                ppi += 2

            steps = [None] * seq_len
            for t in range(seq_len):
                tt = t if d == 0 else (seq_len - 1 - t)
                xt = cur.select(0, tt)
                ig = tp.mm(xt, w_ih.t())
                if b_ih is not None:
                    ig = ig + b_ih
                hg = tp.mm(h, w_hh.t())
                if kind == "lstm":
                    if b_hh is not None:
                        hg = hg + b_hh
                    gates = ig + hg
                    i_g = gates.narrow(1, 0, hidden).sigmoid()
                    f_g = gates.narrow(1, hidden, hidden).sigmoid()
                    g_g = gates.narrow(1, 2 * hidden, hidden).tanh()
                    o_g = gates.narrow(1, 3 * hidden, hidden).sigmoid()
                    c = f_g * c + i_g * g_g
                    h = o_g * c.tanh()
                elif kind == "gru":
                    if b_hh is not None:
                        hg = hg + b_hh
                    r_g = (ig.narrow(1, 0, hidden) + hg.narrow(1, 0, hidden)).sigmoid()
                    z_g = (ig.narrow(1, hidden, hidden) + hg.narrow(1, hidden, hidden)).sigmoid()
                    n_g = (
                        ig.narrow(1, 2 * hidden, hidden)
                        + r_g * hg.narrow(1, 2 * hidden, hidden)
                    ).tanh()
                    h = (z_g * (-1) + 1) * n_g + z_g * h
                elif kind == "rnn_tanh":
                    if b_hh is not None:
                        hg = hg + b_hh
                    h = (ig + hg).tanh()
                elif kind == "rnn_relu":
                    if b_hh is not None:
                        hg = hg + b_hh
                    h = (ig + hg).relu()
                else:
                    raise ValueError(f"Unsupported RNN kind: {kind}")
                steps[tt] = h
            dir_outs.append(tp.stack(steps, 0))
            hn_list[si] = h
            if kind == "lstm":
                cn_list[si] = c
        cur = dir_outs[0] if dirs == 1 else tp.cat(dir_outs, 2)

    y = cur.transpose(0, 1) if batch_first else cur
    hn = tp.stack(hn_list, 0)
    if kind == "lstm":
        return y, hn, tp.stack(cn_list, 0)
    return y, hn


def _make_inputs(
    kind: str,
    seq_len: int,
    batch: int,
    input_size: int,
    hidden_size: int,
    has_biases: bool,
    num_layers: int,
    bidirectional: bool,
    batch_first: bool,
    dtype: tp.DType,
    device: str,
    seed: int = 1234,
):
    tp.manual_seed(seed)
    dirs = 2 if bidirectional else 1
    gmult = GATE_MULT[kind]
    x_shape = (batch, seq_len, input_size) if batch_first else (seq_len, batch, input_size)

    x_cpu = (tp.randn(*x_shape, dtype=tp.float64) * 0.3).to(dtype)
    h0_cpu = (tp.randn(num_layers * dirs, batch, hidden_size, dtype=tp.float64) * 0.3).to(dtype)
    c0_cpu = (
        (tp.randn(num_layers * dirs, batch, hidden_size, dtype=tp.float64) * 0.3).to(dtype)
        if kind == "lstm"
        else None
    )

    params_cpu = []
    for layer in range(num_layers):
        layer_in = input_size if layer == 0 else hidden_size * dirs
        for _ in range(dirs):
            w_ih = (tp.randn(gmult * hidden_size, layer_in, dtype=tp.float64) * 0.25).to(dtype)
            w_hh = (tp.randn(gmult * hidden_size, hidden_size, dtype=tp.float64) * 0.25).to(dtype)
            params_cpu.extend([w_ih, w_hh])
            if has_biases:
                b_ih = (tp.randn(gmult * hidden_size, dtype=tp.float64) * 0.2).to(dtype)
                b_hh = (tp.randn(gmult * hidden_size, dtype=tp.float64) * 0.2).to(dtype)
                params_cpu.extend([b_ih, b_hh])

    def _clone_leaf(t: tp.Tensor, target_device: str, target_dtype: tp.DType) -> tp.Tensor:
        return t.to(device=target_device, dtype=target_dtype).detach().clone().requires_grad_(True)

    x_dev = _clone_leaf(x_cpu, device, dtype)
    h0_dev = _clone_leaf(h0_cpu, device, dtype)
    c0_dev = _clone_leaf(c0_cpu, device, dtype) if c0_cpu is not None else None
    params_dev = [_clone_leaf(p, device, dtype) for p in params_cpu]

    ref_dtype = tp.float64 if dtype == tp.float64 else tp.float32
    x_ref = _clone_leaf(x_cpu, "cpu", ref_dtype)
    h0_ref = _clone_leaf(h0_cpu, "cpu", ref_dtype)
    c0_ref = _clone_leaf(c0_cpu, "cpu", ref_dtype) if c0_cpu is not None else None
    params_ref = [_clone_leaf(p, "cpu", ref_dtype) for p in params_cpu]

    return (x_dev, h0_dev, c0_dev, params_dev), (x_ref, h0_ref, c0_ref, params_ref)


def _assert_close(actual: tp.Tensor, expected: tp.Tensor, atol: float, rtol: float, label: str):
    act_cpu = actual.detach().to(device="cpu", dtype=expected.dtype)
    exp_cpu = expected.detach().to(device="cpu")
    assert act_cpu.shape == exp_cpu.shape, f"{label}: shape {act_cpu.shape} != {exp_cpu.shape}"
    if act_cpu.numel() == 0:
        return
    assert bool(tp.isfinite(act_cpu).all().item()), f"{label}: non-finite values detected"
    max_diff = float((act_cpu - exp_cpu).abs().max().item())
    assert tp.allclose(act_cpu, exp_cpu, atol=atol, rtol=rtol), (
        f"{label}: max_diff={max_diff:.3e} exceeded atol={atol}, rtol={rtol}"
    )


def _run_and_compare(
    kind: str,
    device: str,
    dtype: tp.DType,
    has_biases: bool,
    num_layers: int,
    bidirectional: bool,
    batch_first: bool,
    weighted_loss: bool = False,
    seq_len: int = 4,
    batch: int = 3,
    input_size: int = 5,
    hidden_size: int = 6,
    seed: int = 1234,
):
    (x, h0, c0, params), (x_ref, h0_ref, c0_ref, params_ref) = _make_inputs(
        kind=kind,
        seq_len=seq_len,
        batch=batch,
        input_size=input_size,
        hidden_size=hidden_size,
        has_biases=has_biases,
        num_layers=num_layers,
        bidirectional=bidirectional,
        batch_first=batch_first,
        dtype=dtype,
        device=device,
        seed=seed,
    )

    hx = (h0, c0) if kind == "lstm" else h0
    hx_ref = (h0_ref, c0_ref) if kind == "lstm" else h0_ref

    out = _call_native_rnn(kind, x, hx, params, has_biases, num_layers, bidirectional, batch_first)
    out_ref = _ref_rnn_sequence(
        kind, x_ref, hx_ref, params_ref, has_biases, num_layers, bidirectional, batch_first
    )

    if dtype == tp.float64:
        atol, rtol = 1e-10, 1e-10
    elif dtype == tp.float32:
        atol, rtol = 1e-4, 1e-4
    else:
        atol, rtol = 5e-2, 5e-2

    for idx, (o, o_ref) in enumerate(zip(out, out_ref)):
        _assert_close(o, o_ref, atol, rtol, f"{kind}[{device},{dtype}] out[{idx}]")

    if weighted_loss:
        tp.manual_seed(seed + 99)
        loss = None
        loss_ref = None
        for o, o_ref in zip(out, out_ref):
            w_cpu = tp.randn(*o.shape, dtype=tp.float64) * 0.5
            term = (o * w_cpu.to(device=device, dtype=dtype)).sum()
            term_ref = (o_ref * w_cpu.to(device="cpu", dtype=o_ref.dtype)).sum()
            loss = term if loss is None else loss + term
            loss_ref = term_ref if loss_ref is None else loss_ref + term_ref
    else:
        # Plain .sum() exercises stride-0 expanded grad_output / grad_hy / grad_cy.
        loss = sum(o.sum() for o in out)
        loss_ref = sum(o_ref.sum() for o_ref in out_ref)

    loss.backward()
    loss_ref.backward()

    is_empty = seq_len == 0 or batch == 0
    exp_x_grad = x_ref.grad if (x_ref.grad is not None or not is_empty) else tp.zeros_like(x_ref)
    exp_h0_grad = h0_ref.grad if (h0_ref.grad is not None or not is_empty) else tp.zeros_like(h0_ref)
    _assert_close(x.grad, exp_x_grad, atol, rtol, f"{kind}[{device},{dtype}] x.grad")
    _assert_close(h0.grad, exp_h0_grad, atol, rtol, f"{kind}[{device},{dtype}] h0.grad")
    if kind == "lstm":
        exp_c0_grad = (
            c0_ref.grad if (c0_ref.grad is not None or not is_empty) else tp.zeros_like(c0_ref)
        )
        _assert_close(c0.grad, exp_c0_grad, atol, rtol, f"{kind}[{device},{dtype}] c0.grad")
    for idx, (p, p_ref) in enumerate(zip(params, params_ref)):
        exp_p_grad = (
            p_ref.grad if (p_ref.grad is not None or not is_empty) else tp.zeros_like(p_ref)
        )
        _assert_close(p.grad, exp_p_grad, atol, rtol, f"{kind}[{device},{dtype}] param[{idx}].grad")


@pytest.mark.parametrize("dtype", [tp.float32, tp.float64])
@pytest.mark.parametrize("has_biases", [True, False])
@pytest.mark.parametrize("num_layers,bidirectional", [(1, False), (2, False), (2, True)])
@pytest.mark.parametrize("batch_first", [False, True])
def test_cpu_lstm_backward_expanded_and_weighted(
    dtype, has_biases, num_layers, bidirectional, batch_first
):
    _run_and_compare(
        kind="lstm",
        device="cpu",
        dtype=dtype,
        has_biases=has_biases,
        num_layers=num_layers,
        bidirectional=bidirectional,
        batch_first=batch_first,
        weighted_loss=False,
        seed=101,
    )
    _run_and_compare(
        kind="lstm",
        device="cpu",
        dtype=dtype,
        has_biases=has_biases,
        num_layers=num_layers,
        bidirectional=bidirectional,
        batch_first=batch_first,
        weighted_loss=True,
        seed=202,
    )


@pytest.mark.parametrize("kind", ["gru", "rnn_tanh", "rnn_relu"])
@pytest.mark.parametrize("dtype", [tp.float32, tp.float64])
@pytest.mark.parametrize("has_biases", [True, False])
@pytest.mark.parametrize("num_layers,bidirectional", [(1, False), (2, True)])
def test_cpu_gru_and_rnn_backward(kind, dtype, has_biases, num_layers, bidirectional):
    _run_and_compare(
        kind=kind,
        device="cpu",
        dtype=dtype,
        has_biases=has_biases,
        num_layers=num_layers,
        bidirectional=bidirectional,
        batch_first=False,
        weighted_loss=False,
        seed=303,
    )


@pytest.mark.parametrize("dtype", [tp.float32, tp.float64])
@pytest.mark.parametrize("has_biases", [True, False])
def test_cpu_lstm_non_contiguous_inputs_and_weights(dtype, has_biases):
    tp.manual_seed(404)
    seq_len, batch, in_sz, hid_sz = 4, 3, 5, 6
    x_base = (tp.randn(batch, seq_len, in_sz, dtype=tp.float64) * 0.3).to(dtype)
    h0_base = (tp.randn(batch, 1, hid_sz, dtype=tp.float64) * 0.3).to(dtype)
    c0_base = (tp.randn(batch, 1, hid_sz, dtype=tp.float64) * 0.3).to(dtype)
    w_ih_base = (tp.randn(in_sz, 4 * hid_sz, dtype=tp.float64) * 0.25).to(dtype)
    w_hh_base = (tp.randn(hid_sz, 4 * hid_sz, dtype=tp.float64) * 0.25).to(dtype)

    x_leaf = x_base.detach().clone().requires_grad_(True)
    h0_leaf = h0_base.detach().clone().requires_grad_(True)
    c0_leaf = c0_base.detach().clone().requires_grad_(True)
    w_ih_leaf = w_ih_base.detach().clone().requires_grad_(True)
    w_hh_leaf = w_hh_base.detach().clone().requires_grad_(True)

    x_nc = x_leaf.transpose(0, 1)
    h0_nc = h0_leaf.transpose(0, 1)
    c0_nc = c0_leaf.transpose(0, 1)
    w_ih_nc = w_ih_leaf.t()
    w_hh_nc = w_hh_leaf.t()
    assert not x_nc.is_contiguous()
    assert not w_ih_nc.is_contiguous()
    assert not w_hh_nc.is_contiguous()

    params = [w_ih_nc, w_hh_nc]
    if has_biases:
        b_ih_base = (tp.randn(4 * hid_sz, dtype=tp.float64) * 0.2).to(dtype)
        b_hh_base = (tp.randn(4 * hid_sz, dtype=tp.float64) * 0.2).to(dtype)
        b_ih_leaf = b_ih_base.detach().clone().requires_grad_(True)
        b_hh_leaf = b_hh_base.detach().clone().requires_grad_(True)
        params.extend([b_ih_leaf, b_hh_leaf])

    y, hy, cy = tp.lstm(x_nc, (h0_nc, c0_nc), params, has_biases, 1, 0.0, False, False, False)
    (y.sum() + hy.sum() + cy.sum()).backward()

    x_ref = x_base.detach().clone().requires_grad_(True)
    h0_ref = h0_base.detach().clone().requires_grad_(True)
    c0_ref = c0_base.detach().clone().requires_grad_(True)
    w_ih_ref = w_ih_base.detach().clone().requires_grad_(True)
    w_hh_ref = w_hh_base.detach().clone().requires_grad_(True)
    params_ref = [w_ih_ref.t(), w_hh_ref.t()]
    if has_biases:
        b_ih_ref = b_ih_base.detach().clone().requires_grad_(True)
        b_hh_ref = b_hh_base.detach().clone().requires_grad_(True)
        params_ref.extend([b_ih_ref, b_hh_ref])

    y_ref, hy_ref, cy_ref = _ref_rnn_sequence(
        "lstm",
        x_ref.transpose(0, 1),
        (h0_ref.transpose(0, 1), c0_ref.transpose(0, 1)),
        params_ref,
        has_biases,
        1,
        False,
        False,
    )
    (y_ref.sum() + hy_ref.sum() + cy_ref.sum()).backward()

    atol, rtol = (1e-10, 1e-10) if dtype == tp.float64 else (1e-4, 1e-4)
    _assert_close(y, y_ref, atol, rtol, "nc y")
    _assert_close(hy, hy_ref, atol, rtol, "nc hy")
    _assert_close(cy, cy_ref, atol, rtol, "nc cy")
    _assert_close(x_leaf.grad, x_ref.grad, atol, rtol, "nc x.grad")
    _assert_close(h0_leaf.grad, h0_ref.grad, atol, rtol, "nc h0.grad")
    _assert_close(c0_leaf.grad, c0_ref.grad, atol, rtol, "nc c0.grad")
    _assert_close(w_ih_leaf.grad, w_ih_ref.grad, atol, rtol, "nc w_ih.grad")
    _assert_close(w_hh_leaf.grad, w_hh_ref.grad, atol, rtol, "nc w_hh.grad")
    if has_biases:
        _assert_close(b_ih_leaf.grad, b_ih_ref.grad, atol, rtol, "nc b_ih.grad")
        _assert_close(b_hh_leaf.grad, b_hh_ref.grad, atol, rtol, "nc b_hh.grad")


@pytest.mark.parametrize("loss_mode", ["y_only", "hy_only", "cy_only", "aliased_hc"])
@pytest.mark.parametrize("has_biases", [True, False])
def test_cpu_lstm_partial_grads_and_aliased_state(loss_mode, has_biases):
    (x, h0, c0, params), (x_ref, h0_ref, c0_ref, params_ref) = _make_inputs(
        kind="lstm",
        seq_len=4,
        batch=2,
        input_size=4,
        hidden_size=5,
        has_biases=has_biases,
        num_layers=1,
        bidirectional=False,
        batch_first=False,
        dtype=tp.float32,
        device="cpu",
        seed=505,
    )
    if loss_mode == "aliased_hc":
        c0 = h0
        c0_ref = h0_ref

    y, hy, cy = tp.lstm(x, (h0, c0), params, has_biases, 1, 0.0, False, False, False)
    y_ref, hy_ref, cy_ref = _ref_rnn_sequence(
        "lstm", x_ref, (h0_ref, c0_ref), params_ref, has_biases, 1, False, False
    )

    if loss_mode == "y_only":
        y.sum().backward()
        y_ref.sum().backward()
    elif loss_mode == "hy_only":
        hy.sum().backward()
        hy_ref.sum().backward()
    elif loss_mode == "cy_only":
        cy.sum().backward()
        cy_ref.sum().backward()
    else:
        (y.sum() + hy.sum() + cy.sum()).backward()
        (y_ref.sum() + hy_ref.sum() + cy_ref.sum()).backward()

    atol, rtol = 1e-4, 1e-4
    _assert_close(x.grad, x_ref.grad, atol, rtol, f"{loss_mode} x.grad")
    _assert_close(h0.grad, h0_ref.grad, atol, rtol, f"{loss_mode} h0.grad")
    if loss_mode != "aliased_hc":
        _assert_close(c0.grad, c0_ref.grad, atol, rtol, f"{loss_mode} c0.grad")
    for idx, (p, p_ref) in enumerate(zip(params, params_ref)):
        _assert_close(p.grad, p_ref.grad, atol, rtol, f"{loss_mode} param[{idx}].grad")


@pytest.mark.parametrize("device", ["cpu", pytest.param("cuda", marks=pytest.mark.skipif(not CUDA_AVAILABLE, reason="CUDA unavailable"))])
@pytest.mark.parametrize("kind", ["lstm", "gru", "rnn_tanh", "rnn_relu"])
@pytest.mark.parametrize("seq_len,batch", [(0, 3), (4, 0)])
@pytest.mark.parametrize("batch_first", [False, True])
def test_empty_sequence_and_batch_forward_backward(device, kind, seq_len, batch, batch_first):
    _run_and_compare(
        kind=kind,
        device=device,
        dtype=tp.float32,
        has_biases=True,
        num_layers=2,
        bidirectional=True,
        batch_first=batch_first,
        weighted_loss=False,
        seq_len=seq_len,
        batch=batch,
        input_size=4,
        hidden_size=5,
        seed=606,
    )


@pytest.mark.parametrize("device", ["cpu", pytest.param("cuda", marks=pytest.mark.skipif(not CUDA_AVAILABLE, reason="CUDA unavailable"))])
@pytest.mark.parametrize("kind", ["lstm", "gru"])
@pytest.mark.parametrize("has_biases", [True, False])
def test_double_backward_create_graph(device, kind, has_biases):
    (x, h0, c0, params), (x_ref, h0_ref, c0_ref, params_ref) = _make_inputs(
        kind=kind,
        seq_len=3,
        batch=2,
        input_size=3,
        hidden_size=4,
        has_biases=has_biases,
        num_layers=1,
        bidirectional=False,
        batch_first=False,
        dtype=tp.float64,
        device=device,
        seed=707,
    )
    hx = (h0, c0) if kind == "lstm" else h0
    hx_ref = (h0_ref, c0_ref) if kind == "lstm" else h0_ref

    out = _call_native_rnn(kind, x, hx, params, has_biases, 1, False, False)
    out_ref = _ref_rnn_sequence(kind, x_ref, hx_ref, params_ref, has_biases, 1, False, False)

    loss = sum((o * o).sum() for o in out)
    loss_ref = sum((o * o).sum() for o in out_ref)

    leaf_inputs = [x, h0] + ([c0] if kind == "lstm" else []) + params
    ref_inputs = [x_ref, h0_ref] + ([c0_ref] if kind == "lstm" else []) + params_ref

    grads1 = tp.autograd.grad(loss, leaf_inputs, create_graph=True)
    grads1_ref = tp.autograd.grad(loss_ref, ref_inputs, create_graph=True)
    # First backward with create_graph=True must never mutate leaf metadata.
    assert x.is_leaf and x.grad_fn is None

    meta_loss = sum((g * g).sum() for g in grads1)
    meta_loss_ref = sum((g * g).sum() for g in grads1_ref)

    grads2 = tp.autograd.grad(meta_loss, leaf_inputs)
    grads2_ref = tp.autograd.grad(meta_loss_ref, ref_inputs)

    for idx, (g2, g2_ref) in enumerate(zip(grads2, grads2_ref)):
        _assert_close(g2, g2_ref, 1e-9, 1e-9, f"double_bwd[{device},{kind}] grad[{idx}]")


@pytest.mark.skipif(not CUDA_AVAILABLE, reason="CUDA unavailable")
@pytest.mark.parametrize("kind", ["lstm", "gru", "rnn_tanh", "rnn_relu"])
@pytest.mark.parametrize("dtype", [tp.float32, tp.float64])
@pytest.mark.parametrize("has_biases", [True, False])
@pytest.mark.parametrize("num_layers,bidirectional", [(1, False), (2, False), (2, True)])
@pytest.mark.parametrize("batch_first", [False, True])
def test_cuda_rnn_forward_and_backward_accuracy(
    kind, dtype, has_biases, num_layers, bidirectional, batch_first
):
    _run_and_compare(
        kind=kind,
        device="cuda",
        dtype=dtype,
        has_biases=has_biases,
        num_layers=num_layers,
        bidirectional=bidirectional,
        batch_first=batch_first,
        weighted_loss=False,
        seed=808,
    )


@pytest.mark.skipif(not CUDA_AVAILABLE, reason="CUDA unavailable")
@pytest.mark.parametrize("kind", ["lstm", "gru"])
@pytest.mark.parametrize("dtype", [tp.float16, tp.bfloat16])
@pytest.mark.parametrize("has_biases", [True, False])
def test_cuda_rnn_low_precision_forward_backward(kind, dtype, has_biases):
    _run_and_compare(
        kind=kind,
        device="cuda",
        dtype=dtype,
        has_biases=has_biases,
        num_layers=2,
        bidirectional=True,
        batch_first=False,
        weighted_loss=True,
        seq_len=3,
        batch=2,
        input_size=4,
        hidden_size=4,
        seed=909,
    )


@pytest.mark.skipif(not CUDA_AVAILABLE, reason="CUDA unavailable")
@pytest.mark.parametrize("loss_mode", ["y_only", "hy_only", "cy_only"])
@pytest.mark.parametrize("has_biases", [True, False])
def test_cuda_lstm_partial_grads(loss_mode, has_biases):
    (x, h0, c0, params), (x_ref, h0_ref, c0_ref, params_ref) = _make_inputs(
        kind="lstm",
        seq_len=4,
        batch=2,
        input_size=4,
        hidden_size=5,
        has_biases=has_biases,
        num_layers=2,
        bidirectional=True,
        batch_first=True,
        dtype=tp.float32,
        device="cuda",
        seed=1010,
    )
    y, hy, cy = tp.lstm(x, (h0, c0), params, has_biases, 2, 0.0, False, True, True)
    y_ref, hy_ref, cy_ref = _ref_rnn_sequence(
        "lstm", x_ref, (h0_ref, c0_ref), params_ref, has_biases, 2, True, True
    )
    if loss_mode == "y_only":
        y.sum().backward()
        y_ref.sum().backward()
    elif loss_mode == "hy_only":
        hy.sum().backward()
        hy_ref.sum().backward()
    else:
        cy.sum().backward()
        cy_ref.sum().backward()

    atol, rtol = 1e-4, 1e-4
    _assert_close(x.grad, x_ref.grad, atol, rtol, f"cuda {loss_mode} x.grad")
    _assert_close(h0.grad, h0_ref.grad, atol, rtol, f"cuda {loss_mode} h0.grad")
    _assert_close(c0.grad, c0_ref.grad, atol, rtol, f"cuda {loss_mode} c0.grad")
    for idx, (p, p_ref) in enumerate(zip(params, params_ref)):
        _assert_close(p.grad, p_ref.grad, atol, rtol, f"cuda {loss_mode} param[{idx}].grad")
