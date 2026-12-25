"""Tests for Batch 1 Step 3: Stax LOWERINGS shadowing, mm_grouped args, OmniAttention compiled backward, and while_loop backward."""

from __future__ import annotations

import importlib
import warnings

import pytest

import tensorplay as tp
from tensorplay._higher_order_ops.while_loop import while_loop, while_loop_op


def test_stax_lowerings_not_shadowed_by_fallbacks() -> None:
    from tensorplay.compiler.backends.stax import op_lowerings
    # Import template modules that register tuned lowerings over fallbacks
    importlib.import_module("tensorplay.compiler.backends.stax.templates.mm")
    importlib.import_module("tensorplay.compiler.backends.stax.templates.mm_grouped")

    for key in (
        "_scaled_mm.default",
        "_scaled_mm_v2.default",
        "_grouped_mm.default",
        "scatter_reduce_.two",
    ):
        assert key in op_lowerings.LOWERINGS, f"missing lowering for {key}"
        assert key not in op_lowerings.FALLBACK_KEYS, (
            f"{key} was left shadowed in FALLBACK_KEYS"
        )
        fn = op_lowerings.LOWERINGS[key]
        fn_name = getattr(fn, "__name__", "")
        assert "fallback" not in fn_name.lower(), (
            f"{key} resolved to fallback handler {fn_name!r}"
        )


def test_grouped_mm_args_returns_six_tuple_with_aligned_layout() -> None:
    from tensorplay.compiler.backends.stax.ir import FixedLayout, InputBuffer, TensorBox
    from tensorplay.compiler.backends.stax.templates.mm_grouped import grouped_mm_args

    def _tb(name: str, shape: list[int], dtype=tp.bfloat16) -> TensorBox:
        strides = [1] * len(shape)
        for i in range(len(shape) - 2, -1, -1):
            strides[i] = strides[i + 1] * shape[i + 1]
        layout = FixedLayout(tp.device("cpu"), dtype, shape, strides)
        return TensorBox.create(InputBuffer(name=name, layout=layout))

    # 2D x 3D
    m1 = _tb("m1", [16, 32])
    m2 = _tb("m2", [4, 32, 20])
    offs = _tb("offs", [4], dtype=tp.int32)
    m1_size, m2_size, out_layout, a, b, o = grouped_mm_args(m1, m2, offs)
    assert list(m1_size) == [16, 32]
    assert list(m2_size) == [4, 32, 20]
    assert list(out_layout.size) == [16, 20]
    # 16-byte alignment for bf16 (2 bytes) -> stride[0] is multiple of 8
    assert int(out_layout.stride[0]) % 8 == 0
    assert a is not None and b is not None and o is not None

    # 3D x 3D
    m1_3d = _tb("m1_3d", [4, 16, 32])
    m2_3d = _tb("m2_3d", [4, 32, 24])
    s1, s2, out_layout_3d, _, _, _ = grouped_mm_args(m1_3d, m2_3d, None)
    assert list(s1) == [4, 16, 32]
    assert list(s2) == [4, 32, 24]
    assert list(out_layout_3d.size) == [4, 16, 24]

    # 2D x 2D
    m1_2 = _tb("m1_2", [16, 32])
    m2_2 = _tb("m2_2", [32, 24])
    _, _, out_layout_22, _, _, _ = grouped_mm_args(m1_2, m2_2, offs)
    assert list(out_layout_22.size) == [4, 16, 24]


@pytest.mark.skipif(not tp.cuda.is_available(), reason="needs CUDA")
def test_omni_attention_compiled_triton_backward_no_fallback() -> None:
    omni = importlib.import_module("tensorplay.nn.attention.omni_attention")

    def causal(b, h, q_idx, kv_idx):
        return q_idx >= kv_idx

    tp.manual_seed(7)
    length = 128
    mask = omni.create_block_mask(causal, 1, 1, length, length, device="cuda")

    # 1. Causal mask with standard attention (compiled Triton backward, zero fallback!)
    q = tp.randn((1, 2, length, 32), device="cuda", requires_grad=True)
    k = tp.randn((1, 2, length, 32), device="cuda", requires_grad=True)
    v = tp.randn((1, 2, length, 32), device="cuda", requires_grad=True)

    def fn_causal(q_, k_, v_):
        return omni.omni_attention(q_, k_, v_, block_mask=mask)

    with warnings.catch_warnings():
        warnings.filterwarnings("error", message="Stax lowering failed.*")
        compiled = tp.compile(fn_causal, backend="stax")
        out = compiled(q, k, v)
        grad_out = tp.randn_like(out)
        dq, dk, dv = tp.autograd.grad(out, (q, k, v), grad_outputs=grad_out)

    # Exact math reference
    q_ref = q.detach().clone().requires_grad_(True)
    k_ref = k.detach().clone().requires_grad_(True)
    v_ref = v.detach().clone().requires_grad_(True)
    ref_out = tp.nn.functional.scaled_dot_product_attention(
        q_ref, k_ref, v_ref, is_causal=True
    )
    ref_dq, ref_dk, ref_dv = tp.autograd.grad(
        ref_out, (q_ref, k_ref, v_ref), grad_outputs=grad_out
    )
    assert tp.allclose(out.detach(), ref_out.detach(), atol=1e-3, rtol=1e-3)
    assert tp.allclose(dq, ref_dq, atol=1e-3, rtol=1e-3)
    assert tp.allclose(dk, ref_dk, atol=1e-3, rtol=1e-3)
    assert tp.allclose(dv, ref_dv, atol=1e-3, rtol=1e-3)

    # 2. GQA (4 Q heads, 2 KV heads) + custom score_mod compiled backward
    q_g = tp.randn((1, 4, length, 32), device="cuda", requires_grad=True)
    k_g = tp.randn((1, 2, length, 32), device="cuda", requires_grad=True)
    v_g = tp.randn((1, 2, length, 32), device="cuda", requires_grad=True)

    def relative_bias(score, b, h, q_idx, kv_idx):
        return score + (q_idx - kv_idx) * 0.02

    def fn_gqa(q_, k_, v_):
        return omni.omni_attention(
            q_, k_, v_, score_mod=relative_bias, block_mask=mask, enable_gqa=True
        )

    with warnings.catch_warnings():
        warnings.filterwarnings("error", message="Stax lowering failed.*")
        compiled_gqa = tp.compile(fn_gqa, backend="stax")
        out_g = compiled_gqa(q_g, k_g, v_g)
        grad_g = tp.randn_like(out_g)
        dq_g, dk_g, dv_g = tp.autograd.grad(out_g, (q_g, k_g, v_g), grad_outputs=grad_g)

    # Eager reference for GQA + relative_bias
    q_gr = q_g.detach().clone().requires_grad_(True)
    k_gr = k_g.detach().clone().requires_grad_(True)
    v_gr = v_g.detach().clone().requires_grad_(True)
    k_rep = k_gr.repeat_interleave(2, dim=1)
    v_rep = v_gr.repeat_interleave(2, dim=1)
    rows = tp.arange(length, device="cuda").view(length, 1)
    cols = tp.arange(length, device="cuda").view(1, length)
    scores = tp.matmul(q_gr, k_rep.transpose(-2, -1)) / (32**0.5) + (rows - cols).float() * 0.02
    scores = scores.masked_fill(rows < cols, float("-inf"))
    ref_out_g = tp.matmul(scores.softmax(-1), v_rep)
    ref_dq_g, ref_dk_g, ref_dv_g = tp.autograd.grad(
        ref_out_g, (q_gr, k_gr, v_gr), grad_outputs=grad_g
    )
    assert tp.allclose(out_g.detach(), ref_out_g.detach(), atol=2e-3, rtol=2e-3)
    assert tp.allclose(dq_g, ref_dq_g, atol=2e-3, rtol=2e-3)
    assert tp.allclose(dk_g, ref_dk_g, atol=2e-3, rtol=2e-3)
    assert tp.allclose(dv_g, ref_dv_g, atol=2e-3, rtol=2e-3)


def test_while_loop_backward_mixed_carries_and_no_item_sync(monkeypatch) -> None:
    tp.manual_seed(11)
    x0 = tp.randn(4, requires_grad=True)
    w = tp.randn(4, requires_grad=True)

    # Unrolled reference: 3 iterations of x = x * w + 0.5
    x_ref = x0.detach().clone().requires_grad_(True)
    w_ref = w.detach().clone().requires_grad_(True)
    cur = x_ref
    for _ in range(3):
        cur = cur * w_ref + 0.5
    grad_out = tp.randn_like(cur)
    ref_dx, ref_dw = tp.autograd.grad(cur, (x_ref, w_ref), grad_outputs=grad_out)

    # 1. Mixed carries: (int64 tensor loop counter, float state) + additional_input w
    def cond_t(it, x, weight):
        return it < 3

    def body_t(it, x, weight):
        return it + 1, x * weight + 0.5

    it0 = tp.zeros((), dtype=tp.int64)
    _, out_t = while_loop_op(cond_t, body_t, (it0, x0), (w,))

    # Ensure backward does not call Tensor.item() on any index tensor
    orig_item = tp.Tensor.item
    item_calls = []

    def spy_item(self):
        item_calls.append(self.dtype)
        return orig_item(self)

    monkeypatch.setattr(tp.Tensor, "item", spy_item)
    dx, dw = tp.autograd.grad(out_t, (x0, w), grad_outputs=grad_out)
    monkeypatch.setattr(tp.Tensor, "item", orig_item)

    assert not item_calls, f"while_loop backward triggered host sync via .item(): {item_calls}"
    assert tp.allclose(out_t.detach(), cur.detach(), atol=1e-5, rtol=1e-5)
    assert tp.allclose(dx, ref_dx, atol=1e-5, rtol=1e-5)
    assert tp.allclose(dw, ref_dw, atol=1e-5, rtol=1e-5)

    # 2. Mixed carries with Python int loop counter via public while_loop()
    x1 = x0.detach().clone().requires_grad_(True)

    def cond_i(it, x):
        return it < 3

    def body_i(it, x):
        return it + 1, x * 1.5 + 0.25

    _, out_i = while_loop(cond_i, body_i, (0, x1))
    x1_ref = x0.detach().clone().requires_grad_(True)
    r = x1_ref
    for _ in range(3):
        r = r * 1.5 + 0.25
    (dx1,) = tp.autograd.grad(out_i, (x1,), grad_outputs=grad_out)
    (ref_dx1,) = tp.autograd.grad(r, (x1_ref,), grad_outputs=grad_out)
    assert tp.allclose(dx1, ref_dx1, atol=1e-5, rtol=1e-5)
