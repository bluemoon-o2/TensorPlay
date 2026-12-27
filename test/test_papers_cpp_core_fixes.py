"""Regression tests for Core C++ / Autograd / MetaAttention / BatchingKernels fixes.

Covers:
- P1-01: Pure-CPU backward must not initialize the CUDA runtime context.
- P0-02: Non-differentiable tensor arguments (such as `other` in `expand_as`)
         must not propagate `requires_grad=True` or crash on int/bool outputs.
- P0-06: Meta SDPA forward/backward output strides must match CUDA fused
         attention BSHD/BHSD/fused-QKV layout decisions so `tp.compile`
         never mis-indexes attention outputs or gradients.
- P1-12: `vmap` batching rules for `F.linear` and `tp.matmul` across 1D/2D/3D
         logical inputs, batched/unbatched weights and biases, and nested vmap.
"""

import os
import subprocess
import sys

import pytest
import tensorplay as tp
import tensorplay.nn.functional as F


# ---------------------------------------------------------------------------
# P1-01: Pure-CPU backward must not initialize CUDA runtime
# ---------------------------------------------------------------------------

def test_p1_01_cpu_backward_does_not_init_cuda():
    code = (
        "import tensorplay as tp\n"
        "before = tp.cuda._is_cpp_initialized()\n"
        "x = tp.randn(2, 3, 16, 16, requires_grad=True)\n"
        "y = tp.nn.Conv2d(3, 8, 3)(x)\n"
        "y.sum().backward()\n"
        "after = tp.cuda._is_cpp_initialized()\n"
        "assert before is False, f'expected before=False, got {before}'\n"
        "assert after is False, f'expected after=False, got {after}'\n"
        "assert x.grad is not None and x.grad.shape == x.shape\n"
        "print('P1_01_OK')\n"
    )
    env = os.environ.copy()
    repo_root = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
    existing_pp = env.get("PYTHONPATH", "")
    env["PYTHONPATH"] = f"{repo_root}:{existing_pp}" if existing_pp else repo_root
    res = subprocess.run(
        [sys.executable, "-c", code],
        env=env,
        capture_output=True,
        text=True,
        check=False,
    )
    assert res.returncode == 0, f"stdout={res.stdout}\nstderr={res.stderr}"
    assert "P1_01_OK" in res.stdout


# ---------------------------------------------------------------------------
# P0-02: expand_as non-differentiable `other` and codegen requires_grad checks
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("device", ["cpu", "cuda"])
def test_p0_02_expand_as_int_and_bool_with_grad_other(device):
    if device == "cuda" and not tp.cuda.is_available():
        pytest.skip("CUDA unavailable")

    msg = tp.randn(3, 4, device=device, requires_grad=True)

    idx = tp.tensor([0, 1, 2], dtype=tp.int64, device=device).unsqueeze(1)
    out_int = idx.expand_as(msg)
    assert out_int.shape == (3, 4)
    assert out_int.dtype == tp.int64
    assert not out_int.requires_grad

    mask = tp.tensor([True, False, True], dtype=tp.bool, device=device).unsqueeze(1)
    out_bool = mask.expand_as(msg)
    assert out_bool.shape == (3, 4)
    assert out_bool.dtype == tp.bool
    assert not out_bool.requires_grad

    # Float `self` without requires_grad must also remain non-requiring when
    # only `other` requires grad.
    const_f = tp.randn(3, 1, device=device)
    out_const = const_f.expand_as(msg)
    assert not out_const.requires_grad

    # Float `self` with requires_grad must still propagate gradient to `self`
    # and never to `other`.
    src_f = tp.randn(3, 1, device=device, requires_grad=True)
    out_diff = src_f.expand_as(msg)
    assert out_diff.requires_grad
    out_diff.sum().backward()
    assert src_f.grad is not None
    assert tp.allclose(src_f.grad, tp.full((3, 1), 4.0, device=device))
    assert msg.grad is None


# ---------------------------------------------------------------------------
# P0-06: MetaAttention BSHD/BHSD strides & compiled SDPA correctness
# ---------------------------------------------------------------------------

@pytest.mark.skipif(not tp.cuda.is_available(), reason="CUDA unavailable")
@pytest.mark.parametrize("dtype,head_dim,tol", [
    (tp.float32, 32, 1e-4),
    (tp.float32, 48, 1e-4),
    (tp.float32, 64, 1e-4),
    (tp.float32, 128, 1e-4),
    (tp.bfloat16, 32, 2e-2),
    (tp.bfloat16, 64, 2e-2),
    (tp.bfloat16, 128, 2e-2),
])
def test_p0_06_compiled_sdpa_transpose_matches_eager_cuda(dtype, head_dim, tol):
    B, L, Hn, Hd = 2, 17, 6, head_dim
    D = Hn * Hd
    x = tp.randn(B, L, D, device="cuda", dtype=dtype)
    w = tp.randn(3 * D, D, device="cuda", dtype=dtype) * 0.02
    b = tp.zeros(3 * D, device="cuda", dtype=dtype)

    def attn(x, w, b):
        q, k, v = [
            t.reshape(B, L, Hn, Hd).transpose(1, 2)
            for t in F.linear(x, w, b).chunk(3, -1)
        ]
        return F.scaled_dot_product_attention(q, k, v).transpose(1, 2)

    ye = attn(x, w, b)
    yc = tp.compile(attn)(x, w, b)
    assert yc.shape == ye.shape
    assert yc.stride() == ye.stride(), f"stride mismatch: eager={ye.stride()} compiled={yc.stride()}"
    max_abs = float((ye - yc).abs().max().item())
    assert max_abs < tol, f"max_abs={max_abs} exceeded tol={tol}"


@pytest.mark.skipif(not tp.cuda.is_available(), reason="CUDA unavailable")
@pytest.mark.parametrize("dtype,fused_qkv,tol", [
    (tp.float32, True, 1e-3),
    (tp.float32, False, 1e-3),
    (tp.bfloat16, True, 5e-2),
    (tp.bfloat16, False, 5e-2),
])
def test_p0_06_compiled_sdpa_block_fwd_bwd_cuda(dtype, fused_qkv, tol):
    B, L, Hn, Hd = 2, 17, 6, 64
    D = Hn * Hd
    target = tp.randn(B, L, D, device="cuda", dtype=dtype)

    if fused_qkv:
        x = tp.randn(B, L, D, device="cuda", dtype=dtype, requires_grad=True)
        w = (tp.randn(3 * D, D, device="cuda", dtype=dtype) * 0.02).detach().requires_grad_(True)
        b = tp.zeros(3 * D, device="cuda", dtype=dtype, requires_grad=True)
        wo = (tp.randn(D, D, device="cuda", dtype=dtype) * 0.02).detach().requires_grad_(True)
        params = [x, w, b, wo]

        def fn(x, w, b, wo):
            q, k, v = [
                t.reshape(B, L, Hn, Hd).transpose(1, 2)
                for t in F.linear(x, w, b).chunk(3, -1)
            ]
            a = F.scaled_dot_product_attention(q, k, v).transpose(1, 2).reshape(B, L, D)
            return F.linear(a, wo)
    else:
        x = tp.randn(B, L, D, device="cuda", dtype=dtype, requires_grad=True)
        wq = (tp.randn(D, D, device="cuda", dtype=dtype) * 0.02).detach().requires_grad_(True)
        wk = (tp.randn(D, D, device="cuda", dtype=dtype) * 0.02).detach().requires_grad_(True)
        wv = (tp.randn(D, D, device="cuda", dtype=dtype) * 0.02).detach().requires_grad_(True)
        wo = (tp.randn(D, D, device="cuda", dtype=dtype) * 0.02).detach().requires_grad_(True)
        params = [x, wq, wk, wv, wo]

        def fn(x, wq, wk, wv, wo):
            q = F.linear(x, wq).reshape(B, L, Hn, Hd).transpose(1, 2)
            k = F.linear(x, wk).reshape(B, L, Hn, Hd).transpose(1, 2)
            v = F.linear(x, wv).reshape(B, L, Hn, Hd).transpose(1, 2)
            a = F.scaled_dot_product_attention(q, k, v).transpose(1, 2).reshape(B, L, D)
            return F.linear(a, wo)

    ye = fn(*params)
    ((ye - target) ** 2).mean().backward()
    eager_grads = [p.grad.clone() for p in params]
    for p in params:
        p.grad = None

    yc = tp.compile(fn)(*params)
    ((yc - target) ** 2).mean().backward()
    comp_grads = [p.grad.clone() for p in params]

    assert float((ye - yc).abs().max().item()) < tol
    for idx, (ge, gc) in enumerate(zip(eager_grads, comp_grads)):
        diff = float((ge - gc).abs().max().item())
        assert diff < tol, f"param {idx} grad max_abs={diff} >= {tol}"


@pytest.mark.skipif(not tp.cuda.is_available(), reason="CUDA unavailable")
def test_p0_06_compiled_sdpa_gqa_bf16_cuda():
    B, L, Hq, Hkv, Hd = 2, 17, 6, 2, 64
    D = Hq * Hd
    x = tp.randn(B, L, D, device="cuda", dtype=tp.bfloat16)
    wq = tp.randn(Hq * Hd, D, device="cuda", dtype=tp.bfloat16) * 0.02
    wk = tp.randn(Hkv * Hd, D, device="cuda", dtype=tp.bfloat16) * 0.02
    wv = tp.randn(Hkv * Hd, D, device="cuda", dtype=tp.bfloat16) * 0.02

    def gqa_attn(x, wq, wk, wv):
        q = F.linear(x, wq).reshape(B, L, Hq, Hd).transpose(1, 2)
        k = F.linear(x, wk).reshape(B, L, Hkv, Hd).transpose(1, 2)
        v = F.linear(x, wv).reshape(B, L, Hkv, Hd).transpose(1, 2)
        return F.scaled_dot_product_attention(q, k, v, enable_gqa=True).transpose(1, 2)

    ye = gqa_attn(x, wq, wk, wv)
    yc = tp.compile(gqa_attn)(x, wq, wk, wv)
    assert yc.stride() == ye.stride()
    assert float((ye - yc).abs().max().item()) < 2e-2


def test_p0_06_compiled_sdpa_cpu_no_regression():
    B, L, Hn, Hd = 2, 17, 6, 64
    D = Hn * Hd
    x = tp.randn(B, L, D, device="cpu", dtype=tp.float32)
    w = tp.randn(3 * D, D, device="cpu", dtype=tp.float32) * 0.02
    b = tp.zeros(3 * D, device="cpu", dtype=tp.float32)

    def attn(x, w, b):
        q, k, v = [
            t.reshape(B, L, Hn, Hd).transpose(1, 2)
            for t in F.linear(x, w, b).chunk(3, -1)
        ]
        return F.scaled_dot_product_attention(q, k, v).transpose(1, 2)

    ye = attn(x, w, b)
    yc = tp.compile(attn)(x, w, b)
    assert yc.stride() == ye.stride()
    assert float((ye - yc).abs().max().item()) < 1e-4


# ---------------------------------------------------------------------------
# P1-12: vmap batching rules for F.linear and tp.matmul
# ---------------------------------------------------------------------------

def test_p1_12_vmap_linear_1d_repro_and_variants():
    B, H_in, H_out = 5, 4, 3
    w = tp.randn(H_out, H_in)
    b = tp.randn(H_out)
    pts = tp.randn(B, H_in)

    # Exact minimal repro: 1D logical input with unbatched weight & bias
    out = tp.func.vmap(lambda z: F.linear(z, w, b))(pts)
    expected = tp.stack([F.linear(pts[i], w, b) for i in range(B)])
    assert tuple(out.shape) == (B, H_out)
    assert tp.allclose(out, expected, atol=1e-5)

    # 1D logical input with unbatched weight & no bias
    out_nob = tp.func.vmap(lambda z: F.linear(z, w, None))(pts)
    expected_nob = tp.stack([F.linear(pts[i], w, None) for i in range(B)])
    assert tuple(out_nob.shape) == (B, H_out)
    assert tp.allclose(out_nob, expected_nob, atol=1e-5)

    # Batched 1D input + batched weight + batched bias
    wb = tp.randn(B, H_out, H_in)
    bb = tp.randn(B, H_out)
    out_all = tp.func.vmap(F.linear)(pts, wb, bb)
    expected_all = tp.stack([F.linear(pts[i], wb[i], bb[i]) for i in range(B)])
    assert tuple(out_all.shape) == (B, H_out)
    assert tp.allclose(out_all, expected_all, atol=1e-5)

    # Unbatched 1D input + batched weight + unbatched bias
    x1 = tp.randn(H_in)
    out_wb = tp.func.vmap(lambda wi: F.linear(x1, wi, b))(wb)
    expected_wb = tp.stack([F.linear(x1, wb[i], b) for i in range(B)])
    assert tuple(out_wb.shape) == (B, H_out)
    assert tp.allclose(out_wb, expected_wb, atol=1e-5)

    # Unbatched 1D input + unbatched weight + batched bias only
    out_bb = tp.func.vmap(lambda bi: F.linear(x1, w, bi))(bb)
    expected_bb = tp.stack([F.linear(x1, w, bb[i]) for i in range(B)])
    assert tuple(out_bb.shape) == (B, H_out)
    assert tp.allclose(out_bb, expected_bb, atol=1e-5)

    # Non-zero in_dims on 1D logical input
    pts_t = pts.transpose(0, 1)  # (H_in, B)
    out_dim1 = tp.func.vmap(lambda z: F.linear(z, w, b), in_dims=1)(pts_t)
    assert tuple(out_dim1.shape) == (B, H_out)
    assert tp.allclose(out_dim1, expected, atol=1e-5)


@pytest.mark.parametrize("logical_shape", [(4,), (3, 4), (2, 3, 4)])
def test_p1_12_vmap_linear_nd_all_batch_combos(logical_shape):
    B, H_in, H_out = 5, 4, 6
    x_unb = tp.randn(*logical_shape)
    x_bat = tp.randn(B, *logical_shape)
    w_unb = tp.randn(H_out, H_in)
    w_bat = tp.randn(B, H_out, H_in)
    b_unb = tp.randn(H_out)
    b_bat = tp.randn(B, H_out)

    combos = [
        ((0, None, None), (x_bat, w_unb, b_unb)),
        ((0, 0, None), (x_bat, w_bat, b_unb)),
        ((0, 0, 0), (x_bat, w_bat, b_bat)),
        ((None, 0, None), (x_unb, w_bat, b_unb)),
        ((None, 0, 0), (x_unb, w_bat, b_bat)),
        ((None, None, 0), (x_unb, w_unb, b_bat)),
        ((0, 0, None), (x_bat, w_bat, None)),
    ]
    for in_dims, (x, w, b) in combos:
        if b is None:
            got = tp.func.vmap(lambda a, m: F.linear(a, m, None), in_dims=in_dims[:2])(x, w)
        else:
            got = tp.func.vmap(F.linear, in_dims=in_dims)(x, w, b)
        ref = tp.stack([
            F.linear(
                x[i] if in_dims[0] is not None else x,
                w[i] if in_dims[1] is not None else w,
                None if b is None else (b[i] if in_dims[2] is not None else b),
            )
            for i in range(B)
        ])
        assert tuple(got.shape) == tuple(ref.shape), f"shape mismatch for {logical_shape} {in_dims}"
        assert tp.allclose(got, ref, atol=1e-5), f"value mismatch for {logical_shape} {in_dims}"


def test_p1_12_vmap_linear_nested_and_grad():
    B1, B2, H_in, H_out = 3, 5, 4, 2
    x = tp.randn(B1, H_in)
    w = tp.randn(B2, H_out, H_in)
    b = tp.randn(H_out)

    # Nested vmap: x outer (B1), w inner (B2)
    out1 = tp.func.vmap(
        tp.func.vmap(lambda xi, wi: F.linear(xi, wi, b), in_dims=(None, 0)),
        in_dims=(0, None),
    )(x, w)
    ref1 = tp.stack([tp.stack([F.linear(x[i], w[j], b) for j in range(B2)]) for i in range(B1)])
    assert tuple(out1.shape) == (B1, B2, H_out)
    assert tp.allclose(out1, ref1, atol=1e-5)

    # Reverse nested vmap: w outer (B2), x inner (B1)
    out2 = tp.func.vmap(
        tp.func.vmap(lambda xi, wi: F.linear(xi, wi, b), in_dims=(0, None)),
        in_dims=(None, 0),
    )(x, w)
    ref2 = tp.stack([tp.stack([F.linear(x[i], w[j], b) for i in range(B1)]) for j in range(B2)])
    assert tuple(out2.shape) == (B2, B1, H_out)
    assert tp.allclose(out2, ref2, atol=1e-5)

    # PINN-style vmap(grad(mlp))(pts) with 1D logical points
    w1 = tp.randn(8, 2) * 0.5
    b1 = tp.randn(8) * 0.1
    w2 = tp.randn(1, 8) * 0.5
    b2 = tp.randn(1) * 0.1
    pts = tp.randn(6, 2)

    def mlp_scalar(z):
        h = tp.tanh(F.linear(z, w1, b1))
        return F.linear(h, w2, b2).squeeze(-1)

    grads = tp.func.vmap(tp.func.grad(mlp_scalar))(pts)
    assert tuple(grads.shape) == (6, 2)
    ref_grads = tp.stack([tp.func.grad(mlp_scalar)(pts[i]) for i in range(6)])
    assert tp.allclose(grads, ref_grads, atol=1e-5)
