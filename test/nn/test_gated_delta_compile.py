"""Compilation tests for GatedDeltaNet and custom ops saving outputs."""

from __future__ import annotations

import pytest

import tensorplay as tp
from tensorplay.nn.modules.gated_delta import (
    GatedDeltaNet,
    chunk_gated_delta_rule_fast,
)


def _make_gdn(device: str, dtype: tp.dtype) -> GatedDeltaNet:
    tp.manual_seed(42)
    mod = GatedDeltaNet(
        hidden_size=64,
        num_v_heads=4,
        num_k_heads=4,
        head_k_dim=16,
        head_v_dim=16,
    ).to(device=device, dtype=dtype)
    with tp.no_grad():
        mod.conv1d_weight.normal_(0.0, 0.05)
    return mod


def test_custom_op_saved_output_updates_across_steps():
    """Custom ops saving their own output must not freeze step-0 activations."""

    @tp.library.custom_op("gdn_test::exp_scale", mutates_args=())
    def exp_scale(x: tp.Tensor) -> tp.Tensor:
        return tp.exp(x) * 0.5

    @exp_scale.register_fake
    def _(x: tp.Tensor) -> tp.Tensor:
        return tp.empty_like(x)

    def _setup(ctx, inputs, output):
        ctx.save_for_backward(output)

    def _bwd(ctx, grad_out):
        (saved_out,) = ctx.saved_tensors
        return (grad_out * saved_out,)

    exp_scale.register_autograd(_bwd, setup_context=_setup)

    compiled = tp.compile(lambda a: exp_scale(a).sum())
    for seed in (1, 2, 3):
        tp.manual_seed(seed)
        x_eager = tp.randn(8, requires_grad=True)
        x_comp = x_eager.detach().clone().requires_grad_(True)

        y_eager = exp_scale(x_eager).sum()
        y_eager.backward()

        y_comp = compiled(x_comp)
        y_comp.backward()

        assert tp.allclose(y_comp, y_eager, atol=1e-5, rtol=1e-5)
        assert tp.allclose(x_comp.grad, x_eager.grad, atol=1e-5, rtol=1e-5)


@pytest.mark.skipif(not tp.cuda.is_available(), reason="CUDA required")
@pytest.mark.parametrize("dtype", [tp.float32, tp.bfloat16])
def test_gated_delta_net_compile_multistep_cuda(dtype):
    """Compiled GatedDeltaNet stays finite and matches eager over multiple steps."""
    mod = _make_gdn("cuda", dtype)
    compiled = tp.compile(mod)

    tol_y = 1e-4 if dtype == tp.float32 else 2e-2
    tol_g = 1e-4 if dtype == tp.float32 else 2e-2

    for step in range(3):
        tp.manual_seed(100 + step)
        x_eager = tp.randn(2, 32, 64, device="cuda", dtype=dtype, requires_grad=True)
        x_comp = x_eager.detach().clone().requires_grad_(True)

        for p in mod.parameters():
            p.grad = None
        y_eager = mod(x_eager)
        y_eager.float().pow(2).mean().backward()
        eager_grads = {k: p.grad.detach().clone() for k, p in mod.named_parameters()}
        eager_x_grad = x_eager.grad.detach().clone()

        for p in mod.parameters():
            p.grad = None
        y_comp = compiled(x_comp)
        y_comp.float().pow(2).mean().backward()

        assert bool(tp.isfinite(y_comp).all().item())
        assert bool(tp.isfinite(x_comp.grad).all().item())
        assert (y_eager.float() - y_comp.float()).abs().max().item() < tol_y
        assert (eager_x_grad.float() - x_comp.grad.float()).abs().max().item() < tol_g
        for name, param in mod.named_parameters():
            assert bool(tp.isfinite(param.grad).all().item())
            diff = (eager_grads[name].float() - param.grad.float()).abs().max().item()
            assert diff < tol_g, f"step {step} param {name} grad diff {diff}"


@pytest.mark.skipif(not tp.cuda.is_available(), reason="CUDA required")
@pytest.mark.parametrize("return_final_state", [False, True])
def test_chunk_gated_delta_rule_fast_compile_cuda(return_final_state):
    """Compiled chunk_gated_delta_rule_fast matches eager with/without final state."""
    tp.manual_seed(7)
    q = (tp.randn(2, 4, 32, 16, device="cuda", dtype=tp.float32) * 0.25).detach().requires_grad_(True)
    k = (tp.randn(2, 4, 32, 16, device="cuda", dtype=tp.float32) * 0.25).detach().requires_grad_(True)
    v = (tp.randn(2, 4, 32, 16, device="cuda", dtype=tp.float32) * 0.25).detach().requires_grad_(True)
    g = (-tp.rand(2, 4, 32, device="cuda", dtype=tp.float32) * 0.5).detach().requires_grad_(True)
    beta = (tp.rand(2, 4, 32, device="cuda", dtype=tp.float32) * 0.5).detach().requires_grad_(True)

    def fn(q_, k_, v_, g_, beta_):
        res = chunk_gated_delta_rule_fast(
            q_, k_, v_, g_, beta_, chunk_size=16, return_final_state=return_final_state
        )
        if return_final_state:
            out, st = res
            return out.pow(2).mean() + st.pow(2).mean()
        return res.pow(2).mean()

    compiled = tp.compile(fn)

    inputs_e = [t.detach().clone().requires_grad_(True) for t in (q, k, v, g, beta)]
    inputs_c = [t.detach().clone().requires_grad_(True) for t in (q, k, v, g, beta)]

    loss_e = fn(*inputs_e)
    loss_e.backward()

    loss_c = compiled(*inputs_c)
    loss_c.backward()

    assert tp.allclose(loss_c, loss_e, atol=1e-4, rtol=1e-4)
    for ge, gc in zip(inputs_e, inputs_c):
        assert tp.allclose(gc.grad, ge.grad, atol=1e-3, rtol=1e-3)


@pytest.mark.skipif(not tp.cuda.is_available(), reason="CUDA required")
def test_gated_delta_net_compile_reduce_overhead_cuda():
    """GatedDeltaNet compiles and replays cleanly under reduce-overhead mode."""
    mod = _make_gdn("cuda", tp.bfloat16)
    compiled = tp.compile(mod, mode="reduce-overhead")
    for step in range(3):
        tp.manual_seed(20 + step)
        x = tp.randn(2, 16, 64, device="cuda", dtype=tp.bfloat16)
        with tp.no_grad():
            ref = mod(x)
            out = compiled(x)
        assert bool(tp.isfinite(out).all().item())
        assert (ref.float() - out.float()).abs().max().item() < 2e-2
