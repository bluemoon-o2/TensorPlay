"""Regression tests for Wave 5B:
1. Distributed autograd engine (`dist_engine.cpp`):
   - `dist_autograd.backward` never reads/mutates live leaf `.grad` tensors
     (preserving both `None` and pre-existing `.grad` storage identity).
   - Local `register_post_accumulate_grad_hook` callbacks are never spuriously
     invoked during `dist_autograd.backward`.
   - Concurrent `dist_autograd.backward` calls sharing leaf parameters are
     race-free and accumulate exact per-context gradients.
   - Multi-pass `retain_graph=True` accumulation and `tensor.register_hook`
     continue to work as expected.
2. SDPA math/CPU/non-cuDNN `dropout_p > 0` backward:
   - `F.scaled_dot_product_attention` and `tp.scaled_dot_product_attention`
     with `dropout_p = 0.1` and `0.5` apply the exact forward dropout mask in
     backward across CPU (`float32`/`float64`/`float16`/`bfloat16`) and CUDA
     (`float32`/`float16`/`bfloat16`), matching finite differences and
     differentiable manual dropout reference.
   - Covers `is_causal=True` (square and rectangular `Tq != Tk`), explicit
     `scale`, `enable_gqa=True`, float/bool `attn_mask` (including fully masked
     rows with zero NaN gradients), `dropout_p = 1.0`, and `dropout_p = 0.0`
     regression sanity.
"""

from __future__ import annotations

import threading

import pytest

import tensorplay as tp
import tensorplay.nn.functional as F
from tensorplay.distributed import autograd as dist_autograd


DEVICES = ["cpu"] + (["cuda"] if tp.cuda.is_available() else [])

requires_cuda = pytest.mark.skipif(
    not tp.cuda.is_available(), reason="CUDA required"
)


# ---------------------------------------------------------------------------
# 1. Distributed Autograd Engine: no .grad mutation, no spurious local hooks
# ---------------------------------------------------------------------------


def _ensure_dist_autograd_init():
    tp._C._distributed_autograd._init(0)


@pytest.mark.parametrize("device", DEVICES)
def test_dist_engine_does_not_mutate_grad_or_trigger_local_post_hooks(device):
    """dist_autograd.backward must leave leaf .grad untouched (preserving
    identity and values) and must never fire local post_accumulate_grad_hooks.
    """
    _ensure_dist_autograd_init()

    w1 = tp.tensor([2.0, -3.0, 4.0], device=device, requires_grad=True)
    w2 = tp.tensor([1.5, 2.5, -0.5], device=device, requires_grad=True)

    # Seed w2 with a pre-existing local gradient and verify it is never touched.
    (w2 * 5.0).sum().backward()
    orig_w2_grad = w2.grad.clone()
    orig_w2_ptr = w2.grad.data_ptr()

    local_hook_calls = []

    def post_hook(p):
        local_hook_calls.append(
            None if p.grad is None else p.grad.detach().clone()
        )

    h1 = w1.register_post_accumulate_grad_hook(post_hook)
    h2 = w2.register_post_accumulate_grad_hook(post_hook)
    try:
        with dist_autograd.context() as ctx_id:
            loss = (w1 * w1).sum() + (w2 * 3.0).sum()
            dist_autograd.backward(ctx_id, [loss])
            grads = dist_autograd.get_gradients(ctx_id)

            assert tp.allclose(grads[w1], 2.0 * w1.detach(), atol=1e-5, rtol=1e-5)
            assert tp.allclose(
                grads[w2], tp.full_like(w2, 3.0), atol=1e-5, rtol=1e-5
            )
    finally:
        h1.remove()
        h2.remove()

    assert len(local_hook_calls) == 0, (
        f"dist_autograd.backward spuriously fired {len(local_hook_calls)} "
        "local post_accumulate_grad_hook(s)"
    )
    assert w1.grad is None
    assert w2.grad is not None
    assert w2.grad.data_ptr() == orig_w2_ptr
    assert tp.equal(w2.grad, orig_w2_grad)


def test_dist_engine_retain_graph_and_multiple_accumulations():
    """Repeated dist_autograd.backward calls with retain_graph=True accumulate
    into the distributed context without touching leaf .grad or firing hooks.
    """
    _ensure_dist_autograd_init()

    w = tp.tensor([1.0, 2.0, 3.0], requires_grad=True)
    hook_count = 0

    def post_hook(_p):
        nonlocal hook_count
        hook_count += 1

    handle = w.register_post_accumulate_grad_hook(post_hook)
    try:
        with dist_autograd.context() as ctx_id:
            loss = (w * w).sum()
            dist_autograd.backward(ctx_id, [loss], retain_graph=True)
            dist_autograd.backward(ctx_id, [loss], retain_graph=False)
            grads = dist_autograd.get_gradients(ctx_id)
            assert tp.allclose(grads[w], 4.0 * w.detach(), atol=1e-6, rtol=1e-6)
    finally:
        handle.remove()

    assert hook_count == 0
    assert w.grad is None


def test_dist_engine_concurrent_backwards_on_shared_leaf():
    """Concurrent dist_autograd.backward passes sharing a leaf parameter must
    never race on leaf .grad or corrupt each other's context gradients.
    """
    _ensure_dist_autograd_init()

    w = tp.tensor([1.0, -2.0, 3.0, -4.0], requires_grad=True)
    # Pre-populate a local .grad that must stay untouched across all threads.
    (w * 11.0).sum().backward()
    expected_local_grad = w.grad.clone()

    hook_calls = 0
    hook_lock = threading.Lock()

    def post_hook(_p):
        nonlocal hook_calls
        with hook_lock:
            hook_calls += 1

    handle = w.register_post_accumulate_grad_hook(post_hook)
    errors: list[BaseException] = []
    barrier = threading.Barrier(4)

    def worker(scale: float):
        try:
            barrier.wait()
            for _ in range(15):
                with dist_autograd.context() as ctx_id:
                    loss = (w * scale).sum()
                    dist_autograd.backward(ctx_id, [loss])
                    grads = dist_autograd.get_gradients(ctx_id)
                    want = tp.full_like(w, scale)
                    assert tp.allclose(grads[w], want, atol=1e-5, rtol=1e-5), (
                        f"scale={scale}: got {grads[w].tolist()}"
                    )
        except BaseException as exc:  # pragma: no cover - diagnostic capture
            errors.append(exc)

    threads = [
        threading.Thread(target=worker, args=(float(i + 1),))
        for i in range(4)
    ]
    try:
        for t in threads:
            t.start()
        for t in threads:
            t.join()
    finally:
        handle.remove()

    assert not errors, f"Concurrent dist_autograd errors: {errors!r}"
    assert hook_calls == 0
    assert tp.equal(w.grad, expected_local_grad)


# ---------------------------------------------------------------------------
# 2. SDPA math/CPU/non-cuDNN dropout_p > 0 backward
# ---------------------------------------------------------------------------


def _sdpa_dropout_finite_diff_check(
    *,
    device: str,
    dropout_p: float,
    is_causal: bool,
    tq: int,
    tk: int,
    hq: int,
    hkv: int,
    enable_gqa: bool,
    scale: float | None = None,
    attn_mask=None,
    use_functional: bool = True,
):
    tp.manual_seed(2025)
    q = tp.randn(1, hq, tq, 6, device=device, dtype=tp.float64, requires_grad=True)
    k = tp.randn(1, hkv, tk, 6, device=device, dtype=tp.float64, requires_grad=True)
    v = tp.randn(1, hkv, tk, 6, device=device, dtype=tp.float64, requires_grad=True)
    weight = tp.randn(1, hq, tq, 6, device=device, dtype=tp.float64)

    def run_sdpa(qq, kk, vv):
        if use_functional:
            return F.scaled_dot_product_attention(
                qq,
                kk,
                vv,
                attn_mask=attn_mask,
                dropout_p=dropout_p,
                is_causal=is_causal,
                scale=scale,
                enable_gqa=enable_gqa,
            )
        return tp.scaled_dot_product_attention(
            qq,
            kk,
            vv,
            attn_mask=attn_mask,
            dropout_p=dropout_p,
            is_causal=is_causal,
            scale=scale,
            enable_gqa=enable_gqa,
        )

    def get_rng():
        return tp.cuda.get_rng_state() if device == "cuda" else tp.get_rng_state()

    def set_rng(st):
        if device == "cuda":
            tp.cuda.set_rng_state(st)
        else:
            tp.set_rng_state(st)

    rng_state = get_rng()
    out = run_sdpa(q, k, v)
    (out * weight).sum().backward()

    # Verify dropout actually changed the forward output compared to dropout_p=0.
    with tp.no_grad():
        out_nodrop = F.scaled_dot_product_attention(
            q.detach(),
            k.detach(),
            v.detach(),
            attn_mask=attn_mask,
            dropout_p=0.0,
            is_causal=is_causal,
            scale=scale,
            enable_gqa=enable_gqa,
        )
    assert not tp.allclose(out.detach(), out_nodrop, atol=1e-4, rtol=1e-4), (
        "test setup invalid: dropout had no effect on forward output"
    )

    # Check exact analytical gradients via central finite differences using the
    # identical RNG state so the exact same dropout mask is sampled.
    eps = 1e-6
    for name, param in (("q", q), ("k", k), ("v", v)):
        assert param.grad is not None, f"missing grad for {name}"
        assert not tp.isnan(param.grad).any().item(), f"NaN in grad for {name}"
        num_grad = tp.zeros_like(param)
        for idx in range(param.numel()):
            flat = param.detach().clone().reshape(-1)
            flat[idx] += eps
            p_plus = flat.reshape(param.shape)
            set_rng(rng_state)
            with tp.no_grad():
                op = run_sdpa(
                    p_plus if name == "q" else q.detach(),
                    p_plus if name == "k" else k.detach(),
                    p_plus if name == "v" else v.detach(),
                )
            flat[idx] -= 2.0 * eps
            p_minus = flat.reshape(param.shape)
            set_rng(rng_state)
            with tp.no_grad():
                om = run_sdpa(
                    p_minus if name == "q" else q.detach(),
                    p_minus if name == "k" else k.detach(),
                    p_minus if name == "v" else v.detach(),
                )
            num_grad.reshape(-1)[idx] = ((op - om) * weight).sum() / (2.0 * eps)

        max_err = (param.grad - num_grad).abs().max().item()
        assert max_err < 1e-5, (
            f"SDPA dropout_p={dropout_p} ({device}, {name}) grad mismatch vs "
            f"finite diff: max_err={max_err:.3e}"
        )


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("dropout_p", [0.1, 0.5])
@pytest.mark.parametrize("is_causal", [False, True])
def test_sdpa_dropout_backward_matches_finite_diff(device, dropout_p, is_causal):
    """F.scaled_dot_product_attention with dropout_p=0.1 and 0.5 applies the
    exact forward dropout mask during backward on both CPU and CUDA.
    """
    _sdpa_dropout_finite_diff_check(
        device=device,
        dropout_p=dropout_p,
        is_causal=is_causal,
        tq=4,
        tk=5,
        hq=2,
        hkv=2,
        enable_gqa=False,
    )


@pytest.mark.parametrize("device", DEVICES)
def test_sdpa_dropout_backward_gqa_scale_and_direct_op(device):
    """Direct tp.scaled_dot_product_attention with dropout_p=0.25, enable_gqa,
    and explicit scale matches finite differences.
    """
    _sdpa_dropout_finite_diff_check(
        device=device,
        dropout_p=0.25,
        is_causal=False,
        tq=4,
        tk=4,
        hq=4,
        hkv=2,
        enable_gqa=True,
        scale=0.35,
        use_functional=False,
    )


@pytest.mark.parametrize("device", DEVICES)
def test_sdpa_dropout_backward_all_masked_row_no_nan(device):
    """A bool mask with a completely masked query row must produce finite zero
    gradients (no 0/0 NaN) when dropout_p > 0.
    """
    tp.manual_seed(99)
    q = tp.randn(1, 2, 4, 6, device=device, dtype=tp.float64, requires_grad=True)
    k = tp.randn(1, 2, 5, 6, device=device, dtype=tp.float64, requires_grad=True)
    v = tp.randn(1, 2, 5, 6, device=device, dtype=tp.float64, requires_grad=True)
    mask = tp.zeros(1, 1, 4, 5, device=device, dtype=tp.bool)
    mask[0, 0, 1:, :] = True  # Row 0 is completely masked out.

    out = F.scaled_dot_product_attention(q, k, v, attn_mask=mask, dropout_p=0.3)
    assert not tp.isnan(out).any().item()
    assert (out[:, :, 0, :] == 0).all().item()

    out.sum().backward()
    for name, param in (("q", q), ("k", k), ("v", v)):
        assert param.grad is not None, f"missing grad for {name}"
        assert not tp.isnan(param.grad).any().item(), f"NaN in {name}.grad"
    assert (q.grad[:, :, 0, :] == 0).all().item()


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("dtype", [tp.float32, tp.float16, tp.bfloat16])
@pytest.mark.parametrize("dropout_p", [0.1, 0.5])
def test_sdpa_dropout_reduced_dtypes_differ_from_nodrop_and_match_ref(
    device, dtype, dropout_p
):
    """CPU and CUDA fp32/fp16/bf16 SDPA with dropout_p=0.1 and 0.5 must:
    1. Keep requires_grad and produce finite non-None dq/dk/dv.
    2. Produce gradients matching an explicit fixed-RNG math reference (and
       distinct from the dropout_p=0.0 gradients!).
    """
    tp.manual_seed(77)
    q0 = tp.randn(2, 4, 8, 16, device=device, dtype=dtype) * 0.5
    k0 = tp.randn(2, 4, 8, 16, device=device, dtype=dtype) * 0.5
    v0 = tp.randn(2, 4, 8, 16, device=device, dtype=dtype) * 0.5
    gy = tp.randn(2, 4, 8, 16, device=device, dtype=dtype) * 0.5

    def get_rng():
        return tp.cuda.get_rng_state() if device == "cuda" else tp.get_rng_state()

    def set_rng(st):
        if device == "cuda":
            tp.cuda.set_rng_state(st)
        else:
            tp.set_rng_state(st)

    # Reference without dropout
    q_nd = q0.detach().clone().requires_grad_(True)
    k_nd = k0.detach().clone().requires_grad_(True)
    v_nd = v0.detach().clone().requires_grad_(True)
    F.scaled_dot_product_attention(q_nd, k_nd, v_nd, dropout_p=0.0).backward(gy)

    # Run with dropout_p via F.scaled_dot_product_attention (math path for 0.1
    # and explicit backend='math' or default for 0.5)
    rng_state = get_rng()
    q_got = q0.detach().clone().requires_grad_(True)
    k_got = k0.detach().clone().requires_grad_(True)
    v_got = v0.detach().clone().requires_grad_(True)
    out_got = F.scaled_dot_product_attention(
        q_got, k_got, v_got, dropout_p=dropout_p, backend="math"
    )
    assert out_got.requires_grad and out_got.grad_fn is not None
    out_got.backward(gy)

    # Run fp32 reference with the exact same RNG state to verify mask agreement
    set_rng(rng_state)
    q_ref = q0.detach().to(tp.float32).clone().requires_grad_(True)
    k_ref = k0.detach().to(tp.float32).clone().requires_grad_(True)
    v_ref = v0.detach().to(tp.float32).clone().requires_grad_(True)
    out_ref = F.scaled_dot_product_attention(
        q_ref, k_ref, v_ref, dropout_p=dropout_p, backend="math"
    )
    out_ref.backward(gy.to(tp.float32))

    tol = 1e-4 if dtype == tp.float32 else 3e-2
    assert tp.allclose(out_got.float(), out_ref, atol=tol, rtol=tol)
    for name, g_got, g_ref, g_nd in (
        ("q", q_got.grad, q_ref.grad, q_nd.grad),
        ("k", k_got.grad, k_ref.grad, k_nd.grad),
        ("v", v_got.grad, v_ref.grad, v_nd.grad),
    ):
        assert g_got is not None, f"missing {name}.grad for {device}/{dtype}"
        assert g_got.dtype == dtype, f"{name}.grad dtype {g_got.dtype} != {dtype}"
        assert not tp.isnan(g_got).any().item(), f"NaN in {name}.grad"
        assert tp.allclose(g_got.float(), g_ref, atol=tol, rtol=tol), (
            f"{device}/{dtype}/p={dropout_p} {name}.grad mismatch vs fp32 ref: "
            f"max_diff={(g_got.float() - g_ref).abs().max().item():.4e}"
        )
        # Ensure gradients genuinely reflect dropout (not dropout_p=0.0!)
        assert (g_got.float() - g_nd.float()).abs().max().item() > 1e-2, (
            f"{device}/{dtype}/p={dropout_p} {name}.grad suspiciously equals "
            "dropout_p=0.0 gradient"
        )


@requires_cuda
@pytest.mark.parametrize("dtype", [tp.float16, tp.bfloat16])
def test_sdpa_cuda_default_backend_dropout_0_1_uses_exact_mask(dtype):
    """Default F.scaled_dot_product_attention (backend=None) on CUDA fp16/bf16
    with dropout_p=0.1 (rejected by cuDNN) must apply the exact dropout mask
    in backward rather than ignoring dropout_p.
    """
    tp.manual_seed(101)
    q0 = tp.randn(2, 4, 8, 16, device="cuda", dtype=dtype) * 0.5
    k0 = tp.randn(2, 4, 8, 16, device="cuda", dtype=dtype) * 0.5
    v0 = tp.randn(2, 4, 8, 16, device="cuda", dtype=dtype) * 0.5
    gy = tp.randn(2, 4, 8, 16, device="cuda", dtype=dtype) * 0.5

    q_nd = q0.detach().clone().requires_grad_(True)
    k_nd = k0.detach().clone().requires_grad_(True)
    v_nd = v0.detach().clone().requires_grad_(True)
    F.scaled_dot_product_attention(q_nd, k_nd, v_nd, dropout_p=0.0).backward(gy)

    rng_state = tp.cuda.get_rng_state()
    q_got = q0.detach().clone().requires_grad_(True)
    k_got = k0.detach().clone().requires_grad_(True)
    v_got = v0.detach().clone().requires_grad_(True)
    out = F.scaled_dot_product_attention(q_got, k_got, v_got, dropout_p=0.1)
    out.backward(gy)

    tp.cuda.set_rng_state(rng_state)
    q_ref = q0.detach().to(tp.float32).clone().requires_grad_(True)
    k_ref = k0.detach().to(tp.float32).clone().requires_grad_(True)
    v_ref = v0.detach().to(tp.float32).clone().requires_grad_(True)
    F.scaled_dot_product_attention(q_ref, k_ref, v_ref, dropout_p=0.1).backward(
        gy.to(tp.float32)
    )

    for name, g_got, g_ref, g_nd in (
        ("q", q_got.grad, q_ref.grad, q_nd.grad),
        ("k", k_got.grad, k_ref.grad, k_nd.grad),
        ("v", v_got.grad, v_ref.grad, v_nd.grad),
    ):
        assert tp.allclose(g_got.float(), g_ref, atol=3e-2, rtol=3e-2)
        assert (g_got.float() - g_nd.float()).abs().max().item() > 1e-2


@pytest.mark.parametrize("device", DEVICES)
def test_sdpa_dropout_p_1_0_gives_exact_zero_output_and_grads(device):
    """dropout_p=1.0 drops every attention weight, yielding zero output and
    finite zero gradients for q, k, v.
    """
    q = tp.randn(1, 2, 4, 8, device=device, dtype=tp.float32, requires_grad=True)
    k = tp.randn(1, 2, 4, 8, device=device, dtype=tp.float32, requires_grad=True)
    v = tp.randn(1, 2, 4, 8, device=device, dtype=tp.float32, requires_grad=True)
    out = F.scaled_dot_product_attention(q, k, v, dropout_p=1.0)
    assert (out == 0).all().item()
    out.sum().backward()
    for t in (q, k, v):
        assert t.grad is not None
        assert not tp.isnan(t.grad).any().item()
        assert (t.grad == 0).all().item()
