"""Compilation and native autograd tests for Layer 0 GDN primitives."""

from __future__ import annotations

import pytest

import tensorplay as tp
import tensorplay.nn.functional as F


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
def test_native_gdn_dispatcher_ops_autograd_cuda():
    """Native _gdn_* Dispatcher ops compute exact forward and C++ autograd."""
    tp.manual_seed(11)
    # 1. _gdn_chunk_decay vs reference
    g_ref = (-tp.rand(2, 3, 2, 16, device="cuda", dtype=tp.float32).cumsum(dim=-1)).detach().requires_grad_(True)
    g_nat = g_ref.detach().clone().requires_grad_(True)
    w_dec = tp.randn(2, 3, 2, 16, 16, device="cuda", dtype=tp.float32)

    d_ref = (g_ref.unsqueeze(-1) - g_ref.unsqueeze(-2)).tril().clamp(max=0.0).exp().tril()
    d_nat = tp.ops.tp._gdn_chunk_decay(g_nat)
    assert tp.allclose(d_nat, d_ref, atol=1e-5, rtol=1e-5)
    (d_ref * w_dec).sum().backward()
    (d_nat * w_dec).sum().backward()
    assert tp.allclose(g_nat.grad, g_ref.grad, atol=1e-4, rtol=1e-4)

    # 2. _gdn_unit_lower_tri_inv vs explicit solve (I - tril(L, -1)) @ A = I
    L_nat = (tp.randn(2, 3, 16, 16, device="cuda", dtype=tp.float32) * 0.1).tril(-1).detach().requires_grad_(True)
    A_nat = tp.ops.tp._gdn_unit_lower_tri_inv(L_nat)
    eye = tp.eye(16, device="cuda", dtype=tp.float32)
    residual = (eye - L_nat.detach()) @ A_nat.detach() - eye
    assert residual.abs().max().item() < 1e-5
    w_inv = tp.randn_like(A_nat)
    (A_nat * w_inv).sum().backward()
    expected_grad_L = (A_nat.detach().transpose(-1, -2) @ w_inv @ A_nat.detach().transpose(-1, -2)).tril(-1)
    assert tp.allclose(L_nat.grad, expected_grad_L, atol=1e-4, rtol=1e-4)

    # 3. _gdn_chunk_scan backward when ONLY final_state receives gradient
    bh, nc, c, dk, dv = 4, 2, 8, 6, 8
    val = (tp.randn(bh, nc, c, dv, device="cuda") * 0.2).detach().requires_grad_(True)
    kc = (tp.randn(bh, nc, c, dk, device="cuda") * 0.2).detach().requires_grad_(True)
    qs = (tp.randn(bh, nc, c, dk, device="cuda") * 0.2).detach().requires_grad_(True)
    att = (tp.randn(bh, nc, c, c, device="cuda") * 0.2).detach().requires_grad_(True)
    le = (tp.rand(bh, nc, device="cuda") * 0.5 + 0.5).detach().requires_grad_(True)
    kd = (tp.randn(bh, nc, dk, c, device="cuda") * 0.2).detach().requires_grad_(True)
    st0 = (tp.randn(bh, dk, dv, device="cuda") * 0.2).detach().requires_grad_(True)

    out, final_st, states_hist, v_new_all = tp.ops.tp._gdn_chunk_scan(
        val, kc, qs, att, le, kd, st0
    )
    assert not states_hist.requires_grad
    assert not v_new_all.requires_grad
    final_st.pow(2).mean().backward()
    assert val.grad is not None and bool(tp.isfinite(val.grad).all().item())
    assert st0.grad is not None and bool(tp.isfinite(st0.grad).all().item())


@pytest.mark.skipif(not tp.cuda.is_available(), reason="CUDA required")
@pytest.mark.parametrize("dtype", [tp.float32, tp.bfloat16])
@pytest.mark.parametrize("return_final_state", [False, True])
def test_chunk_gated_delta_rule_fast_compile_multistep_cuda(dtype, return_final_state):
    """Compiled chunk_gated_delta_rule_fast stays finite and matches eager across steps."""
    tol_y = 1e-4 if dtype == tp.float32 else 2e-2
    tol_g = 1e-3 if dtype == tp.float32 else 2e-2

    def fn(q_, k_, v_, g_, beta_):
        res = F.chunk_gated_delta_rule_fast(
            q_, k_, v_, g_, beta_, chunk_size=16, return_final_state=return_final_state
        )
        if return_final_state:
            out, st = res
            return out.float().pow(2).mean() + st.float().pow(2).mean()
        return res.float().pow(2).mean()

    compiled = tp.compile(fn)

    for step in range(3):
        tp.manual_seed(100 + step)
        q = (tp.randn(2, 4, 32, 16, device="cuda", dtype=dtype) * 0.25).detach()
        k = (tp.randn(2, 4, 32, 16, device="cuda", dtype=dtype) * 0.25).detach()
        v = (tp.randn(2, 4, 32, 16, device="cuda", dtype=dtype) * 0.25).detach()
        g = (-tp.rand(2, 4, 32, device="cuda", dtype=tp.float32) * 0.5).detach()
        beta = (tp.rand(2, 4, 32, device="cuda", dtype=dtype) * 0.5).detach()

        inputs_e = [t.clone().requires_grad_(True) for t in (q, k, v, g, beta)]
        inputs_c = [t.clone().requires_grad_(True) for t in (q, k, v, g, beta)]

        loss_e = fn(*inputs_e)
        loss_e.backward()

        loss_c = compiled(*inputs_c)
        loss_c.backward()

        assert bool(tp.isfinite(loss_c).all().item())
        assert abs(loss_c.item() - loss_e.item()) < tol_y
        for ge, gc in zip(inputs_e, inputs_c):
            assert bool(tp.isfinite(gc.grad).all().item())
            diff = (ge.grad.float() - gc.grad.float()).abs().max().item()
            assert diff < tol_g, f"step {step} grad diff {diff}"


@pytest.mark.skipif(not tp.cuda.is_available(), reason="CUDA required")
def test_chunk_gated_delta_rule_compile_reduce_overhead_cuda():
    """chunk_gated_delta_rule compiles and replays cleanly under reduce-overhead mode."""

    def fn(q_, k_, v_, g_, beta_):
        out, _ = F.chunk_gated_delta_rule(
            q_, k_, v_, g_, beta_, chunk_size=16, use_qk_l2norm_in_kernel=True
        )
        return out

    compiled = tp.compile(fn, mode="reduce-overhead")
    for step in range(3):
        tp.manual_seed(20 + step)
        q = tp.randn(2, 32, 4, 16, device="cuda", dtype=tp.bfloat16)
        k = tp.randn(2, 32, 4, 16, device="cuda", dtype=tp.bfloat16)
        v = tp.randn(2, 32, 4, 16, device="cuda", dtype=tp.bfloat16)
        g = -tp.rand(2, 32, 4, device="cuda", dtype=tp.float32) * 0.3
        beta = tp.rand(2, 32, 4, device="cuda", dtype=tp.bfloat16)
        with tp.no_grad():
            ref = fn(q, k, v, g, beta)
            out = compiled(q, k, v, g, beta)
        assert bool(tp.isfinite(out).all().item())
        assert (ref.float() - out.float()).abs().max().item() < 2e-2
