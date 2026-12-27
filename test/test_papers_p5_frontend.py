"""Regression tests for Phase 5 frontend, special, and distributed defects."""

from __future__ import annotations

import math
import multiprocessing as mp
import os
import socket
import traceback

import pytest

import tensorplay as tp
import tensorplay.nn as nn
import tensorplay.nn.functional as F


def _has_cuda() -> bool:
    return hasattr(tp, "cuda") and tp.cuda.is_available()


# ---------------------------------------------------------------------------
# P0-13: _none_or_dtype accepts traced Proxy masks under tp.compile
# ---------------------------------------------------------------------------


def test_p0_13_none_or_dtype_accepts_tensor_and_rejects_invalid():
    assert F._none_or_dtype(None) is None
    t = tp.zeros(4, 4, dtype=tp.float32)
    assert F._none_or_dtype(t) == tp.float32
    with pytest.raises(RuntimeError, match="_none_or_dtype"):
        F._none_or_dtype(123)
    with pytest.raises(RuntimeError, match="_none_or_dtype"):
        F._none_or_dtype("invalid")


@pytest.mark.parametrize(
    "device",
    ["cpu"] + (["cuda"] if _has_cuda() else []),
)
def test_p0_13_compile_masked_transformer_encoder(device):
    tp.manual_seed(7)
    enc = nn.TransformerEncoder(
        nn.TransformerEncoderLayer(32, 4, 64, dropout=0.0, batch_first=True),
        num_layers=1,
    ).to(device)
    mask = tp.triu(tp.full((8, 8), float("-inf"), device=device), diagonal=1)
    x_eager = tp.randn(2, 8, 32, device=device, requires_grad=True)
    x_comp = x_eager.detach().clone().requires_grad_(True)

    y_eager = enc(x_eager, mask=mask)
    y_eager.sum().backward()

    compiled = tp.compile(lambda a: enc(a, mask=mask))
    y_comp = compiled(x_comp)
    y_comp.sum().backward()

    assert float((y_eager - y_comp).abs().max().item()) < 1e-4
    assert x_comp.grad is not None
    assert float((x_eager.grad - x_comp.grad).abs().max().item()) < 1e-3


# ---------------------------------------------------------------------------
# P1-31 (_ops.py): optional bias=None guard for conv overloads under autocast
# ---------------------------------------------------------------------------


@pytest.mark.skipif(not _has_cuda(), reason="CUDA required")
def test_p1_31_ops_conv_optional_bias_none_under_autocast():
    x1 = tp.randn(2, 16, 17, device="cuda")
    w1 = tp.randn(16, 1, 3, device="cuda")
    x2 = tp.randn(2, 4, 8, 8, device="cuda")
    w2 = tp.randn(4, 4, 3, 3, device="cuda")
    with tp.amp.autocast("cuda", dtype=tp.bfloat16):
        y1 = tp.ops.tp.conv1d.default(x1, w1, None, [1], [1], [1], 16)
        y1_ref = F.conv1d(x1, w1, None, stride=1, padding=1, dilation=1, groups=16)
        y2 = tp.ops.tp.conv2d.default(x2, w2, None, [1, 1], [1, 1], [1, 1], 1)
        y2_ref = F.conv2d(x2, w2, None, stride=1, padding=1, dilation=1, groups=1)
    assert y1.dtype == tp.bfloat16
    assert y2.dtype == tp.bfloat16
    assert float((y1.float() - y1_ref.float()).abs().max().item()) == 0.0
    assert float((y2.float() - y2_ref.float()).abs().max().item()) == 0.0


# ---------------------------------------------------------------------------
# P1-33: tp.special.multigammaln mathematical formula & autograd
# ---------------------------------------------------------------------------


def _ref_multigammaln(values: list[float], p: int) -> list[float]:
    const = p * (p - 1) / 4.0 * math.log(math.pi)
    out = []
    for a in values:
        total = const
        for j in range(p):
            total += math.lgamma(a - j / 2.0)
        out.append(total)
    return out


@pytest.mark.parametrize(
    "device",
    ["cpu"] + (["cuda"] if _has_cuda() else []),
)
@pytest.mark.parametrize("p", [1, 2, 3, 5])
def test_p1_33_multigammaln_exact_forward_and_backward(device, p):
    vals = [3.0, 4.5, 6.0, 10.0]
    x = tp.tensor(vals, dtype=tp.float64, device=device, requires_grad=True)
    y = tp.special.multigammaln(x, p)
    expected = tp.tensor(_ref_multigammaln(vals, p), dtype=tp.float64, device=device)
    assert float((y - expected).abs().max().item()) < 1e-12

    y.sum().backward()
    # Analytical derivative: d/da log Gamma_p(a) = sum_{j=0..p-1} digamma(a - j/2)
    expected_grad = tp.zeros_like(x)
    for j in range(p):
        expected_grad = expected_grad + tp.digamma(x.detach() - j / 2.0)
    assert x.grad is not None
    assert float((x.grad - expected_grad).abs().max().item()) < 1e-12


# ---------------------------------------------------------------------------
# P1-34: tp.export.export on nn.Transformer and masked nn.TransformerEncoder
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "device",
    ["cpu"] + (["cuda"] if _has_cuda() else []),
)
def test_p1_34_export_transformer_and_masked_encoder(device):
    tp.manual_seed(11)
    tr = nn.Transformer(
        d_model=32,
        nhead=4,
        num_encoder_layers=1,
        num_decoder_layers=1,
        dim_feedforward=64,
        dropout=0.0,
        batch_first=True,
    ).to(device).eval()
    src = tp.randn(2, 4, 32, device=device)
    tgt = tp.randn(2, 3, 32, device=device)
    ep = tp.export.export(tr, (src, tgt))
    out_ref = tr(src, tgt)
    out_exp = ep.module()(src, tgt)
    assert float((out_ref - out_exp).abs().max().item()) < 1e-5

    class MaskedEncoderModule(nn.Module):
        def __init__(self):
            super().__init__()
            self.enc = nn.TransformerEncoder(
                nn.TransformerEncoderLayer(32, 4, 64, dropout=0.0, batch_first=True),
                num_layers=1,
            )
            self.register_buffer(
                "causal_mask",
                tp.triu(tp.full((6, 6), float("-inf")), diagonal=1),
            )

        def forward(self, x):
            return self.enc(x, mask=self.causal_mask[: x.size(1), : x.size(1)])

    me = MaskedEncoderModule().to(device).eval()
    xm = tp.randn(2, 5, 32, device=device)
    ep_m = tp.export.export(me, (xm,))
    assert float((me(xm) - ep_m.module()(xm)).abs().max().item()) < 1e-5


# ---------------------------------------------------------------------------
# P1-35 & P2-13: DTensor .T / .mT / .real / .imag / .grad (2-rank Gloo)
# ---------------------------------------------------------------------------


def _free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind(("127.0.0.1", 0))
        return int(s.getsockname()[1])


def _worker_dtensor_props_and_grad(rank: int, world_size: int, port: int, q) -> None:
    import tensorplay.distributed as dist
    from tensorplay.distributed.device_mesh import init_device_mesh
    from tensorplay.distributed.tensor import DTensor, Replicate, Shard, distribute_tensor

    os.environ["MASTER_ADDR"] = "127.0.0.1"
    os.environ["MASTER_PORT"] = str(port)
    try:
        dist.init_process_group(
            backend="gloo", init_method="env://", rank=rank, world_size=world_size
        )
        mesh = init_device_mesh("cpu", (world_size,))
        tp.manual_seed(123)

        x_raw = tp.randn(4, 8)
        w1_raw = tp.randn(12, 8)
        w2_raw = tp.randn(6, 12)

        x_ref = x_raw.clone().requires_grad_(True)
        w1_ref = w1_raw.clone().requires_grad_(True)
        w2_ref = w2_raw.clone().requires_grad_(True)
        y_ref = F.relu(x_ref @ w1_ref.T) @ w2_ref.T
        y_ref.pow(2).mean().backward()

        x_dt = distribute_tensor(x_raw.clone(), mesh, [Replicate()])
        w1_dt = distribute_tensor(w1_raw.clone(), mesh, [Shard(0)])
        w2_dt = distribute_tensor(w2_raw.clone(), mesh, [Shard(1)])
        x_dt.requires_grad = True
        w1_dt.requires_grad = True
        w2_dt.requires_grad = True

        # P1-35: .T returns sharded DTensor and composes with @
        w1_T = w1_dt.T
        assert isinstance(w1_T, DTensor)
        assert w1_T.shape == (8, 12)
        assert w1_T.placements == (Shard(1),)

        h_dt = F.relu(x_dt @ w1_T)
        y_dt = h_dt @ w2_dt.T
        y_full = y_dt.full_tensor()
        assert tp.allclose(y_full, y_ref, atol=1e-5, rtol=1e-5)

        # P2-13: .grad returns DTensor with matching mesh/placements + .full_tensor()
        y_full.pow(2).mean().backward()
        assert isinstance(w1_dt.grad, DTensor)
        assert isinstance(w2_dt.grad, DTensor)
        assert w1_dt.grad.shape == (12, 8)
        assert w1_dt.grad.placements == (Shard(0),)
        assert w2_dt.grad.shape == (6, 12)
        assert w2_dt.grad.placements == (Shard(1),)
        assert tp.allclose(w1_dt.grad.full_tensor(), w1_ref.grad, atol=1e-5, rtol=1e-5)
        assert tp.allclose(w2_dt.grad.full_tensor(), w2_ref.grad, atol=1e-5, rtol=1e-5)

        # .grad setter clears underlying local grad
        w1_dt.grad = None
        assert w1_dt.grad is None
        assert w1_dt.to_local().grad is None

        # P1-35: 3D .T, .mT, .real, .imag
        a3 = tp.randn(2, 4, 6)
        a3_dt = distribute_tensor(a3, mesh, [Shard(1)])
        assert isinstance(a3_dt.T, DTensor)
        assert a3_dt.T.shape == (6, 4, 2)
        assert a3_dt.T.placements == (Shard(1),)
        assert tp.allclose(a3_dt.T.full_tensor(), a3.T, atol=1e-6, rtol=1e-6)

        assert isinstance(a3_dt.mT, DTensor)
        assert a3_dt.mT.shape == (2, 6, 4)
        assert a3_dt.mT.placements == (Shard(2),)
        assert tp.allclose(a3_dt.mT.full_tensor(), a3.mT, atol=1e-6, rtol=1e-6)

        c_raw = tp.complex(tp.randn(4, 6), tp.randn(4, 6))
        c_dt = distribute_tensor(c_raw, mesh, [Shard(0)])
        assert isinstance(c_dt.real, DTensor)
        assert isinstance(c_dt.imag, DTensor)
        assert c_dt.real.placements == (Shard(0),)
        assert c_dt.imag.placements == (Shard(0),)
        assert tp.allclose(c_dt.real.full_tensor(), c_raw.real, atol=1e-6, rtol=1e-6)
        assert tp.allclose(c_dt.imag.full_tensor(), c_raw.imag, atol=1e-6, rtol=1e-6)

        q.put((rank, None))
    except BaseException:
        q.put((rank, traceback.format_exc()))
    finally:
        if dist.is_initialized():
            dist.destroy_process_group()


def test_p1_35_and_p2_13_dtensor_T_mT_real_imag_and_grad():
    port = _free_port()
    ctx = mp.get_context("spawn")
    q = ctx.Queue()
    procs = [
        ctx.Process(target=_worker_dtensor_props_and_grad, args=(r, 2, port, q))
        for r in range(2)
    ]
    for p in procs:
        p.start()
    errors = []
    for _ in range(2):
        r, err = q.get(timeout=60)
        if err is not None:
            errors.append(f"rank {r}:\n{err}")
    for p in procs:
        p.join(timeout=15)
    assert not errors, "\n".join(errors)
