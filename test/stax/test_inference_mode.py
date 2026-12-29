"""Tests for tp.compile under inference_mode, fake-mode pattern rewrites, and alternating shapes."""

from __future__ import annotations

import pytest

import tensorplay as tp
import tensorplay.nn as nn
import tensorplay.nn.functional as F
from tensorplay._higher_order_ops._hop_base import FakeTensorMode, is_fake_tensor
from tensorplay.compiler.backends.stax.pattern_matcher import fwd_only


class _TinyMLP(nn.Module):
    def __init__(self, dim: int = 32) -> None:
        super().__init__()
        self.fc1 = nn.Linear(dim, dim * 2)
        self.fc2 = nn.Linear(dim * 2, dim)

    def forward(self, x: tp.Tensor) -> tp.Tensor:
        return self.fc2(F.silu(self.fc1(x)))


@pytest.mark.parametrize("mode", ["default", "reduce-overhead"])
def test_compile_inference_mode_cpu(mode):
    """tp.compile works inside tp.inference_mode() without version-counter errors."""
    tp.manual_seed(0)
    mod = _TinyMLP(16).eval()
    compiled = tp.compile(mod, mode=mode)
    with tp.inference_mode():
        for _ in range(3):
            x = tp.randn(4, 16)
            expected = mod(x)
            actual = compiled(x)
            assert tp.allclose(actual, expected, atol=1e-4, rtol=1e-4)


@pytest.mark.skipif(not tp.cuda.is_available(), reason="CUDA required")
@pytest.mark.parametrize("mode", ["default", "reduce-overhead"])
def test_compile_inference_mode_cuda(mode):
    """Compiled CUDA modules execute cleanly inside tp.inference_mode()."""
    tp.manual_seed(1)
    mod = _TinyMLP(32).cuda().to(tp.bfloat16).eval()
    compiled = tp.compile(mod, mode=mode)
    with tp.inference_mode():
        for _ in range(4):
            x = tp.randn(4, 32, device="cuda", dtype=tp.bfloat16)
            expected = mod(x)
            actual = compiled(x)
            assert actual.shape == expected.shape
            assert (actual.float() - expected.float()).abs().max().item() < 2e-2


def test_compile_inference_mode_inplace_input_preservation():
    """Preserving inputs during capture handles inference tensors that mutate in place."""

    def add_inplace(x: tp.Tensor) -> tp.Tensor:
        x.add_(1.0)
        return x * 2.0

    compiled = tp.compile(add_inplace)
    with tp.inference_mode():
        x1 = tp.ones(4)
        out1 = compiled(x1)
        assert tp.allclose(x1, tp.full((4,), 2.0))
        assert tp.allclose(out1, tp.full((4,), 4.0))

        x2 = tp.full((4,), 3.0)
        out2 = compiled(x2)
        assert tp.allclose(x2, tp.full((4,), 4.0))
        assert tp.allclose(out2, tp.full((4,), 8.0))


def test_fwd_only_preserves_fake_tensor_outputs():
    """Pattern replacement tracing retains FakeTensor metadata for fake inputs."""
    fm = FakeTensorMode()
    with fm:
        a = tp.empty((4, 16), dtype=tp.float32, device="cpu")
        b = tp.empty((16, 8), dtype=tp.float32, device="cpu")

    gm = fwd_only(lambda x, y: tp.ops.tp.mm.default(x, y), (a, b))
    mm_nodes = [n for n in gm.graph.nodes if n.op == "call_function"]
    assert len(mm_nodes) == 1
    val = mm_nodes[0].meta.get("val")
    assert isinstance(val, tp.Tensor)
    assert is_fake_tensor(val)


@pytest.mark.skipif(not tp.cuda.is_available(), reason="CUDA required")
def test_reduce_overhead_alternating_shapes_autocast_bf16():
    """Alternating input shapes under reduce-overhead and CUDA autocast BF16 match eager."""
    tp.manual_seed(3)
    mod = _TinyMLP(64).cuda()
    compiled = tp.compile(mod, mode="reduce-overhead")

    for step in range(4):
        seq = 16 if step % 2 == 0 else 24
        x_e = tp.randn(2, seq, 64, device="cuda", requires_grad=True)
        x_c = x_e.detach().clone().requires_grad_(True)

        for p in mod.parameters():
            p.grad = None
        with tp.amp.autocast("cuda", dtype=tp.bfloat16):
            y_e = mod(x_e)
        y_e.float().pow(2).mean().backward()
        xg_e = x_e.grad.detach().clone()

        for p in mod.parameters():
            p.grad = None
        with tp.amp.autocast("cuda", dtype=tp.bfloat16):
            y_c = compiled(x_c)
        y_c.float().pow(2).mean().backward()

        assert (y_e.float() - y_c.float()).abs().max().item() < 2e-2
        assert (xg_e.float() - x_c.grad.float()).abs().max().item() < 2e-2


@pytest.mark.skipif(not tp.cuda.is_available(), reason="CUDA required")
def test_reduce_overhead_interleaved_multishape_backward_isolation():
    """Two live forward graphs of different shapes must not corrupt each other's saved activations."""
    tp.manual_seed(9)
    mod_e = _TinyMLP(64).cuda()
    mod_c = _TinyMLP(64).cuda()
    mod_c.load_state_dict(mod_e.state_dict())
    compiled = tp.compile(mod_c, mode="reduce-overhead")

    shape_pairs = [(31, 30), (34, 31), (31, 30), (34, 31)]
    for step, (s1, s2) in enumerate(shape_pairs):
        tp.manual_seed(50 + step)
        x1_e = tp.randn(4, s1, 64, device="cuda", requires_grad=True)
        x2_e = tp.randn(4, s2, 64, device="cuda", requires_grad=True)
        x1_c = x1_e.detach().clone().requires_grad_(True)
        x2_c = x2_e.detach().clone().requires_grad_(True)

        for p in mod_e.parameters():
            p.grad = None
        loss_e = mod_e(x1_e).pow(2).mean() - 0.5 * mod_e(x2_e).pow(2).mean()
        loss_e.backward()

        for p in mod_c.parameters():
            p.grad = None
        loss_c = compiled(x1_c).pow(2).mean() - 0.5 * compiled(x2_c).pow(2).mean()
        loss_c.backward()

        assert abs(loss_e.item() - loss_c.item()) < 1e-4
        for (ne, pe), (_, pc) in zip(mod_e.named_parameters(), mod_c.named_parameters()):
            diff = (pe.grad - pc.grad).abs().max().item()
            assert diff < 1e-4, f"step {step} param {ne} grad diff {diff}"
