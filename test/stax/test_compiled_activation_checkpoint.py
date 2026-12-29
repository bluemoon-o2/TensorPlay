"""Tests for compiled activation checkpointing and RMSNorm rstd layout."""

from __future__ import annotations

import gc
import pytest

import tensorplay as tp
import tensorplay.nn as nn
from tensorplay.utils.checkpoint import checkpoint


class _TinyBlock(nn.Module):
    def __init__(self, dim: int, hidden: int) -> None:
        super().__init__()
        self.fc1 = nn.Linear(dim, hidden, bias=False)
        self.fc2 = nn.Linear(hidden, dim, bias=False)

    def forward(self, x: tp.Tensor) -> tp.Tensor:
        return x + self.fc2(tp.nn.functional.silu(self.fc1(x)))


class _TwoBlockNet(nn.Module):
    def __init__(self, dim: int = 32, hidden: int = 64, use_checkpoint: bool = True) -> None:
        super().__init__()
        self.blocks = nn.ModuleList([_TinyBlock(dim, hidden), _TinyBlock(dim, hidden)])
        self.head = nn.Linear(dim, dim, bias=False)
        self.use_checkpoint = use_checkpoint

    def forward(self, x: tp.Tensor) -> tp.Tensor:
        for blk in self.blocks:
            if self.use_checkpoint:
                x = checkpoint(blk, x, use_reentrant=False)
            else:
                x = blk(x)
        return self.head(x)


def test_compiled_checkpoint_recomputes_and_matches_eager_grads(monkeypatch) -> None:
    """Compiled checkpoint(use_reentrant=False) reduces saved tensors and matches eager."""
    from tensorplay.compiler._core import aot, aot_autograd

    tp.manual_seed(7)
    x = tp.randn(4, 16, 32, requires_grad=True)

    ref_net = _TwoBlockNet(32, 64, use_checkpoint=True)
    ckpt_net = _TwoBlockNet(32, 64, use_checkpoint=True)
    plain_net = _TwoBlockNet(32, 64, use_checkpoint=False)
    state = {k: v.detach().clone() for k, v in ref_net.state_dict().items()}
    ckpt_net.load_state_dict(state)
    plain_net.load_state_dict(state)

    y_ref = ref_net(x)
    y_ref.sum().backward()
    ref_x_grad = x.grad.detach().clone()
    ref_p_grads = {k: p.grad.detach().clone() for k, p in ref_net.named_parameters()}

    saved_counts: dict[str, int] = {}
    bwd_ac_order: list[int] = []
    orig_part = aot.partition_min_cut

    def _spy(joint, **kw):
        res = orig_part(joint, **kw)
        fwd, bwd = res[0], res[1]
        n_out = kw.get("num_fwd_outputs", 1)
        out_args = [n for n in fwd.graph.nodes if n.op == "output"][0].args[0]
        n_total = len(out_args) if isinstance(out_args, (tuple, list)) else 1
        saved_counts[current_tag] = n_total - n_out
        if current_tag == "ckpt":
            for node in bwd.graph.nodes:
                ac = node.meta.get("ac_graph_id")
                if (
                    node.op != "placeholder"
                    and ac is not None
                    and not node.meta.get("is_backward")
                ):
                    if not bwd_ac_order or bwd_ac_order[-1] != ac:
                        bwd_ac_order.append(ac)
        return res

    monkeypatch.setattr(aot, "partition_min_cut", _spy)
    monkeypatch.setattr(aot_autograd, "partition_min_cut", _spy, raising=False)
    current_tag = "plain"
    x_plain = x.detach().clone().requires_grad_(True)
    tp.compile(plain_net, mode="default")(x_plain).sum().backward()

    current_tag = "ckpt"
    x_ckpt = x.detach().clone().requires_grad_(True)
    y_ckpt = tp.compile(ckpt_net, mode="default")(x_ckpt)
    y_ckpt.sum().backward()

    assert saved_counts["ckpt"] < saved_counts["plain"], (
        f"expected checkpointed compile to save fewer tensors: {saved_counts}"
    )
    # Later checkpointed block must be recomputed before earlier block in backward.
    assert len(bwd_ac_order) >= 2 and bwd_ac_order[0] > bwd_ac_order[-1], (
        f"expected reverse block recompute order in backward, got {bwd_ac_order}"
    )
    assert float((y_ckpt.detach() - y_ref.detach()).abs().max().item()) < 1e-4
    assert float((x_ckpt.grad - ref_x_grad).abs().max().item()) < 1e-4
    for name, param in ckpt_net.named_parameters():
        assert param.grad is not None
        assert float((param.grad - ref_p_grads[name]).abs().max().item()) < 1e-4


@pytest.mark.skipif(not tp.cuda.is_available(), reason="CUDA required")
def test_compiled_checkpoint_cuda_reduces_saved_vram() -> None:
    """Checkpointed compiled forward holds less activation VRAM than uncheckpointed."""
    tp.manual_seed(11)
    x = tp.randn(2, 1024, 128, device="cuda")

    def _measure_after_fwd_mb(use_checkpoint: bool) -> float:
        gc.collect()
        tp.cuda.empty_cache()
        m = _TwoBlockNet(128, 512, use_checkpoint=use_checkpoint).to("cuda")
        fn = tp.compile(m, mode="default")
        # Warmup compile
        fn(x).sum().backward()
        m.zero_grad(set_to_none=True)
        tp.cuda.synchronize()
        base = tp.cuda.memory_allocated()
        out = fn(x)
        tp.cuda.synchronize()
        delta_mb = (tp.cuda.memory_allocated() - base) / (1024.0 * 1024.0)
        out.sum().backward()
        m.zero_grad(set_to_none=True)
        del out, fn, m
        return delta_mb

    plain_mb = _measure_after_fwd_mb(False)
    ckpt_mb = _measure_after_fwd_mb(True)
    assert ckpt_mb < plain_mb * 0.7, (
        f"expected checkpointed after-fwd VRAM ({ckpt_mb:.2f} MB) << plain ({plain_mb:.2f} MB)"
    )


@pytest.mark.skipif(not tp.cuda.is_available(), reason="CUDA required")
def test_extern_rms_norm_rstd_shape_and_storage_compact() -> None:
    """_extern.rms_norm rstd must preserve leading batch/seq axes without inflated strides."""
    from tensorplay.compiler.backends.stax.codegen.cutedsl.kernels import _extern

    x = tp.randn(1, 2048, 256, device="cuda", dtype=tp.float32)
    w = tp.ones(256, device="cuda", dtype=tp.float32)
    y_ref, rstd_ref = tp._C._fused_rms_norm(x, [256], w, 1e-6)
    y_ext, rstd_ext = _extern.rms_norm(x, w, 1e-6)

    assert tuple(rstd_ext.shape) == (1, 2048, 1)
    assert tuple(rstd_ext.shape) == tuple(rstd_ref.shape)
    assert tuple(rstd_ext.stride()) == tuple(rstd_ref.stride())
    assert rstd_ext.untyped_storage().nbytes() == rstd_ext.numel() * 4
    assert float((y_ext - y_ref).abs().max().item()) < 1e-5
