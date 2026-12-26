"""Tests for eager functionalization, VMM paged/prefix cache hardening & FP8 KV,
and weights-only serialization / FP8 mmap safety.
"""

from __future__ import annotations

import gc
import io
import os
import pickle
from collections import OrderedDict

import numpy as np
import pytest

import tensorplay as tp
import tensorplay.nn.functional as F
from tensorplay.autograd import forward_ad as fwAD
from tensorplay.func import (
    debug_unwrap,
    functionalize,
    grad,
    grad_and_value,
    jacrev,
    jvp,
    vmap,
)
from tensorplay.serialization import archive as ser_arch
from tensorplay.serialization import weights_only as wo
from tensorplay.utils._dispatch import TensorPlayDispatchMode


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


class _InplaceAuditMode(TensorPlayDispatchMode):
    """Records any in-place operator that reaches the backend dispatcher."""

    def __init__(self) -> None:
        super().__init__()
        self.inplace_ops: list[str] = []

    def __tensorplay_dispatch__(self, func, types, args=(), kwargs=None):
        kwargs = {} if kwargs is None else kwargs
        name = getattr(func, "_opname", None) or str(func)
        base = name.split("::")[-1].split(".")[0]
        if base.endswith("_") and not base.endswith("__"):
            self.inplace_ops.append(str(func))
        return func(*args, **kwargs)


def _run_audited(fn, *args, remove: str = "mutations"):
    wrapped = functionalize(fn, remove=remove)
    with _InplaceAuditMode() as audit:
        out = wrapped(*args)
    assert audit.inplace_ops == [], f"In-place ops leaked: {audit.inplace_ops}"
    return out


def _wo_load(buf: io.BytesIO):
    return wo.WeightsOnlyUnpickler(
        buf,
        persistent_load=lambda x: x,
        resolve_global=ser_arch._make_global_resolver(),
    ).load()


def _meta_load(buf: io.BytesIO):
    return wo.StorageMetadataUnpickler(
        buf,
        persistent_load=lambda x: x,
        resolve_global=ser_arch._make_global_resolver(),
    ).load()


def _make_build_payload(global_mod: str, global_name: str, state) -> bytes:
    buf = bytearray(b"\x80\x04")
    buf += b"\x8c" + bytes([len(global_mod)]) + global_mod.encode()
    buf += b"\x8c" + bytes([len(global_name)]) + global_name.encode()
    buf += b"\x93"  # STACK_GLOBAL
    buf += b")R"  # EMPTY_TUPLE, REDUCE
    buf += pickle.dumps(state, protocol=4)[2:-1]
    buf += b"b."  # BUILD, STOP
    return bytes(buf)


# ---------------------------------------------------------------------------
# Section 1: functionalize() and debug_unwrap()
# ---------------------------------------------------------------------------


class TestFunctionalizeAndDebugUnwrap:
    def test_zero_inplace_ops_and_non_mutation(self):
        def f_ops(a, idx, src):
            a.add_(2.0)
            a.sub_(0.5)
            a.mul_(3.0)
            a.div_(1.5)
            a.relu_()
            a.clamp_(0.0, 5.0)
            a.neg_()
            a.exp_()
            a.sin_()
            a.cos_()
            out_buf = tp.empty_like(a)
            tp.add(a, 1.0, out=out_buf)
            out_buf.masked_fill_(a > 0.5, 2.0)
            c = a.clone()
            c.zero_()
            c.fill_(1.5)
            c.copy_(out_buf)
            c.scatter_(0, idx, src)
            c.index_put_((idx,), src * 2.0)
            c += 1.0
            c -= 0.25
            c *= 2.0
            c /= 4.0
            c[1] = 7.5
            F.relu(c, inplace=True)
            return c

        x = tp.tensor([1.0, -2.0, 3.0, -4.0])
        x_snap = x.clone()
        idx = tp.tensor([0, 2], dtype=tp.int64)
        src = tp.tensor([10.0, 20.0])

        actual = _run_audited(f_ops, x, idx, src)
        assert tp.equal(x, x_snap), "Original input must not be mutated"
        expected = f_ops(x_snap.clone(), idx, src)
        assert tp.allclose(actual, expected, atol=1e-6, rtol=1e-6)

    def test_autograd_leaf_saved_and_higher_order(self):
        xg = tp.tensor([1.0, 2.0, 3.0], requires_grad=True)

        # Leaf in-place method and augmented assignment
        def f_leaf_method(x):
            x.add_(3.0)
            return (x * x).sum()

        def f_leaf_iadd(x):
            x += 3.0
            return (x * x).sum()

        expected_leaf_grad = 2.0 * (xg.detach() + 3.0)
        assert tp.allclose(grad(functionalize(f_leaf_method))(xg), expected_leaf_grad)
        assert tp.allclose(grad(functionalize(f_leaf_iadd))(xg), expected_leaf_grad)
        assert tp.equal(xg.detach(), tp.tensor([1.0, 2.0, 3.0]))

        # Saved-for-backward tensor mutated via method, +=, and __setitem__
        def f_saved_ref(x):
            y0 = x * 2.0
            z = y0.sin()
            y1 = y0 + 3.0
            return (z * y1).sum()

        def f_saved_method(x):
            y = x * 2.0
            z = y.sin()
            y.add_(3.0)
            return (z * y).sum()

        def f_saved_iadd(x):
            y = x * 2.0
            z = y.sin()
            y += 3.0
            return (z * y).sum()

        g_ref = grad(f_saved_ref)(xg)
        assert tp.allclose(grad(functionalize(f_saved_method))(xg), g_ref)
        assert tp.allclose(grad(functionalize(f_saved_iadd))(xg), g_ref)

        def f_saved_setitem(x):
            y = x * 2.0
            z = y.sin()
            y[1] = x[0] * 5.0
            return (z * y).sum()

        def f_saved_setitem_ref(x):
            y0 = x * 2.0
            z = y0.sin()
            y1 = tp.stack([y0[0], x[0] * 5.0, y0[2]])
            return (z * y1).sum()

        assert tp.allclose(
            grad(functionalize(f_saved_setitem))(xg),
            grad(f_saved_setitem_ref)(xg),
        )

        # Higher-order derivative: grad(grad(functionalize(f)))
        def f_2nd(x):
            y = x * x
            y += x
            return (y * y).sum()

        def f_2nd_ref(x):
            y = x * x + x
            return (y * y).sum()

        s0 = tp.tensor(2.0, requires_grad=True)
        assert tp.allclose(
            grad(grad(functionalize(f_2nd)))(s0),
            grad(grad(f_2nd_ref))(s0),
        )

        # functionalize(grad(f)) and functionalize(grad_and_value(f))
        assert tp.allclose(functionalize(grad(f_saved_iadd))(xg), g_ref)
        g_val, val = functionalize(grad_and_value(f_saved_method))(xg)
        assert tp.allclose(g_val, g_ref)
        assert tp.allclose(val, f_saved_ref(xg.detach()))

        # jacrev and jvp over functionalized callables
        def f_vec(x):
            y = x.clone()
            y += x * x
            return y

        def f_vec_ref(x):
            return x + x * x

        assert tp.allclose(
            jacrev(functionalize(f_vec))(xg.detach()),
            jacrev(f_vec_ref)(xg.detach()),
        )
        t_vec = tp.tensor([0.5, -1.0, 2.0])
        p_out, j_out = jvp(functionalize(f_vec), (xg.detach(),), (t_vec,))
        p_ref, j_ref = jvp(f_vec_ref, (xg.detach(),), (t_vec,))
        assert tp.allclose(p_out, p_ref)
        assert tp.allclose(j_out, j_ref)

    def test_views_aliasing_and_inplace_view_ops(self):
        def f_chain(a):
            b = a.view(2, 3).transpose(0, 1)
            c = b[1]
            c.mul_(10.0)
            d = a.reshape(3, 2)
            a[0] = -5.0
            return a + d.reshape(6)

        va = tp.arange(6, dtype=tp.float32)
        va_snap = va.clone()
        out = _run_audited(f_chain, va)
        assert tp.equal(va, va_snap)
        assert tp.allclose(out, f_chain(va_snap.clone()))

        # In-place view metadata ops (unsqueeze_, squeeze_) + split + diagonal
        def f_inplace_views(x):
            y = x.view(8)
            z0 = y.reshape(2, 4)
            z1 = z0.transpose(1, 0)
            z1.unsqueeze_(0)
            z1.squeeze_(0)
            z2, _ = z1.split(2)
            z2.add_(tp.ones(2, 2))
            return x

        x0 = tp.zeros(4, 2)
        out_iv = _run_audited(f_inplace_views, x0)
        assert tp.equal(x0, tp.zeros(4, 2))
        assert tp.allclose(out_iv, f_inplace_views(tp.zeros(4, 2)))

        # Diagonal + multi-output unbind/chunk view mutation propagation
        def f_diag(x):
            y1, _ = x.split(2)
            y1.diagonal().add_(tp.tensor([3.0, 4.0]))
            return x

        x_diag = tp.zeros(4, 2)
        out_diag = _run_audited(f_diag, x_diag)
        assert tp.equal(x_diag, tp.zeros(4, 2))
        assert tp.allclose(out_diag, f_diag(tp.zeros(4, 2)))

        # Autograd through view mutation
        def f_view_grad(a):
            b = a.view(2, 3).transpose(0, 1)
            b[1] *= 10.0
            return (a * a).sum()

        def f_view_grad_ref(a):
            scale = tp.tensor([1.0, 10.0, 1.0, 1.0, 10.0, 1.0])
            return ((a * scale) ** 2).sum()

        assert tp.allclose(
            grad(functionalize(f_view_grad))(va_snap),
            grad(f_view_grad_ref)(va_snap),
        )

    def test_remove_mutations_and_views_non_aliasing(self):
        def f_mv(a):
            b = a.view(2, 3)
            b.add_(1.0)
            return a, b

        a_mv = tp.arange(6, dtype=tp.float32)
        a_snap = a_mv.clone()
        o1, o2 = _run_audited(f_mv, a_mv, remove="mutations_and_views")
        assert tp.equal(a_mv, a_snap)
        assert tp.allclose(o1, a_snap + 1.0)
        assert tp.allclose(o2, (a_snap + 1.0).view(2, 3))
        assert o1.data_ptr() != a_mv.data_ptr()
        assert o2.data_ptr() != a_mv.data_ptr()
        assert o2.data_ptr() != o1.data_ptr()

        # Autograd still preserved under remove="mutations_and_views"
        def f_mv_loss(a):
            b = a.view(2, 3)
            b += 2.0
            return (a * a).sum()

        g_mv = grad(functionalize(f_mv_loss, remove="mutations_and_views"))(a_snap)
        assert tp.allclose(g_mv, 2.0 * (a_snap + 2.0))

    @pytest.mark.parametrize(
        "device",
        [
            "cpu",
            pytest.param(
                "cuda",
                marks=pytest.mark.skipif(
                    not tp.cuda.is_available(), reason="CUDA not available"
                ),
            ),
        ],
    )
    def test_vmap_functionalize_composition(self, device):
        def body(x):
            y = x * 2.0
            y.add_(1.0)
            y += 0.5
            return y.relu_()

        bx = tp.randn(4, 5, device=device)
        bx_snap = bx.clone()
        expected = (bx_snap * 2.0 + 1.5).relu()

        out_vf = vmap(functionalize(body))(bx)
        assert tp.allclose(out_vf, expected)
        assert tp.equal(bx, bx_snap)

        out_fv = functionalize(vmap(body))(bx)
        assert tp.allclose(out_fv, expected)
        assert tp.equal(bx, bx_snap)

        # Autograd through functionalize(vmap(body))
        def sum_vmap(t):
            return functionalize(vmap(body))(t).sum()

        g_fv = grad(sum_vmap)(bx_snap)
        g_ref = grad(lambda t: (t * 2.0 + 1.5).relu().sum())(bx_snap)
        assert tp.allclose(g_fv, g_ref)

    def test_debug_unwrap_layers(self):
        captured: list[tp.Tensor] = []

        def f_dbg(x):
            x.add_(5.0)
            u = debug_unwrap(x)
            assert type(u) is tp.Tensor
            captured.append(u.clone())
            return x

        functionalize(f_dbg)(tp.tensor([1.0, 2.0]))
        assert tp.allclose(captured[0], tp.tensor([6.0, 7.0]))

        # Inside vmap
        shapes: list[tuple[int, ...]] = []

        def f_vmap_dbg(x):
            u = debug_unwrap(x)
            shapes.append(tuple(u.shape))
            return x * 2.0

        vmap(f_vmap_dbg)(tp.randn(3, 4))
        assert shapes == [(3, 4)]

        # Inside nested vmap(functionalize(...)): recurse=False peels one layer
        nested_check: list[tuple[bool, tuple[int, ...]]] = []

        def f_nested_dbg(x):
            x.add_(1.0)
            one_step = debug_unwrap(x, recurse=False)
            full = debug_unwrap(x, recurse=True)
            nested_check.append(
                (bool(tp._C._transform_is_batched(one_step)), tuple(full.shape))
            )
            return x

        vmap(functionalize(f_nested_dbg))(tp.randn(3, 4))
        assert nested_check == [(True, (3, 4))]

        # Inside forward-AD dual level
        with fwAD.dual_level():
            dual = fwAD.make_dual(tp.tensor([1.0, 2.0]), tp.tensor([3.0, 4.0]))
            unwrapped = debug_unwrap(dual)
            assert tp.allclose(unwrapped, tp.tensor([1.0, 2.0]))
            _, tangent = fwAD.unpack_dual(unwrapped)
            assert tangent is None

        # Plain tensor and non-tensor pass through unchanged
        plain = tp.tensor([4.0, 5.0])
        assert debug_unwrap(plain) is plain
        assert debug_unwrap("not-a-tensor") == "not-a-tensor"

    def test_inplace_broadcast_shape_and_dtype_cast_validation(self):
        # Broadcast shape expansion must raise RuntimeError like eager
        x = tp.ones(4)
        y = tp.ones(2, 4)
        with pytest.raises(RuntimeError, match="broadcast shape"):
            functionalize(lambda a, b: (a.add_(b), a)[1])(x, y)
        with pytest.raises(RuntimeError, match="broadcast shape"):
            functionalize(lambda a, b: (a.__iadd__(b), a)[1])(x, y)

        # Disallowed float -> int, complex -> float, int -> bool casts must raise
        xi = tp.tensor([1, 2, 3], dtype=tp.int64)
        with pytest.raises(RuntimeError, match="can't be cast"):
            functionalize(lambda a: (a.add_(0.5), a)[1])(xi)
        with pytest.raises(RuntimeError, match="can't be cast"):
            functionalize(lambda a: (a.__iadd__(0.5), a)[1])(xi)
        with pytest.raises(RuntimeError, match="can't be cast"):
            functionalize(lambda a, b: (a.add_(b), a)[1])(
                xi, tp.tensor([0.5, 0.5, 0.5])
            )
        with pytest.raises(RuntimeError, match="can't be cast"):
            functionalize(lambda a, b: (a.add_(b), a)[1])(
                tp.tensor([1.0, 2.0]), tp.tensor([1 + 1j, 2 + 2j], dtype=tp.complex64)
            )
        with pytest.raises(RuntimeError, match="can't be cast"):
            functionalize(lambda a, b: (a.add_(b), a)[1])(
                tp.tensor([True, False]), tp.tensor([1, 1], dtype=tp.int64)
            )

        # Valid same-kind / widening in-place casts and explicit copy_ still succeed
        out_i = functionalize(lambda a, b: (a.add_(b), a)[1])(
            xi, tp.tensor([1, 2, 3], dtype=tp.int32)
        )
        assert out_i.dtype == tp.int64
        assert tp.equal(out_i, tp.tensor([2, 4, 6], dtype=tp.int64))

        out_h = functionalize(lambda a, b: (a.add_(b), a)[1])(
            tp.tensor([1.0, 2.0], dtype=tp.float16),
            tp.tensor([0.5, 0.5], dtype=tp.float32),
        )
        assert out_h.dtype == tp.float16
        assert tp.allclose(out_h, tp.tensor([1.5, 2.5], dtype=tp.float16))

        out_copy = functionalize(lambda a, b: (a.copy_(b), a)[1])(
            xi, tp.tensor([1.5, 2.5, 3.5])
        )
        assert out_copy.dtype == tp.int64
        assert tp.equal(out_copy, tp.tensor([1, 2, 3], dtype=tp.int64))

    @pytest.mark.parametrize(
        "device",
        [
            "cpu",
            pytest.param(
                "cuda",
                marks=pytest.mark.skipif(
                    not tp.cuda.is_available(), reason="CUDA not available"
                ),
            ),
        ],
    )
    def test_vmap_functionalize_indexing_and_view_mutations(self, device):
        def f_idx(x):
            v = x[1:]
            v.add_(2.0)
            x[0] = x[0] * 10.0
            return x

        inp = tp.arange(12, dtype=tp.float32, device=device).reshape(3, 4)
        inp_snap = inp.clone()
        expected = tp.stack([f_idx(row.clone()) for row in inp_snap])

        out_vf = vmap(functionalize(f_idx))(inp)
        assert tp.allclose(out_vf, expected)
        assert tp.equal(inp, inp_snap)

        out_fv = functionalize(vmap(f_idx))(inp)
        assert tp.allclose(out_fv, expected)
        assert tp.equal(inp, inp_snap)

        out_mv = vmap(functionalize(f_idx, remove="mutations_and_views"))(inp)
        assert tp.allclose(out_mv, expected)

        # Autograd through vmap(functionalize(f_idx))
        g_vf = grad(lambda t: vmap(functionalize(f_idx))(t).sum())(inp_snap)
        g_expected = tp.tensor(
            [[10.0, 1.0, 1.0, 1.0]] * 3, dtype=tp.float32, device=device
        )
        assert tp.allclose(g_vf, g_expected)

        # Scalar __setitem__, select, narrow, and nested vmap(vmap(functionalize))
        def f_nested(x):
            x.select(0, 1).add_(3.0)
            x.narrow(0, 2, 2).mul_(2.0)
            x[0] = 5.0
            return x

        inp3 = tp.arange(24, dtype=tp.float32, device=device).reshape(2, 3, 4)
        exp3 = tp.stack(
            [
                tp.stack([f_nested(row.clone()) for row in mat])
                for mat in inp3
            ]
        )
        out3 = vmap(vmap(functionalize(f_nested)))(inp3)
        assert tp.allclose(out3, exp3)

        # Nested vmap(vmap(functionalize(f_idx))) with tensor RHS __setitem__ + grad
        exp_idx3 = tp.stack(
            [tp.stack([f_idx(row.clone()) for row in mat]) for mat in inp3]
        )
        out_idx3 = vmap(vmap(functionalize(f_idx)))(inp3)
        assert tp.allclose(out_idx3, exp_idx3)
        out_idx3_mv = vmap(
            vmap(functionalize(f_idx, remove="mutations_and_views"))
        )(inp3)
        assert tp.allclose(out_idx3_mv, exp_idx3)
        g_idx3 = grad(lambda t: vmap(vmap(functionalize(f_idx)))(t).sum())(inp3)
        g_idx3_expected = tp.tensor(
            [[[10.0, 1.0, 1.0, 1.0]] * 3] * 2, dtype=tp.float32, device=device
        )
        assert tp.allclose(g_idx3, g_idx3_expected)


# ---------------------------------------------------------------------------
# Section 2: VMMPagedCache & VMMPrefixCache Hardening + FP8 KV Cache
# ---------------------------------------------------------------------------


@pytest.mark.skipif(not tp.cuda.is_available(), reason="CUDA not available")
class TestVMMCacheAndPrefixCacheHardening:
    def test_rejects_unsupported_cache_dtype(self):
        from tensorplay.nn.vmm_cache import VMMPagedCache

        with pytest.raises(TypeError, match="does not support dtype"):
            VMMPagedCache(
                block_size=16,
                num_pages=8,
                batch_size=2,
                num_kv_heads=2,
                head_dim=64,
                dtype=tp.int32,
            )

    @pytest.mark.parametrize("fp8_dtype", [tp.float8_e4m3fn, tp.float8_e5m2])
    def test_fp8_kv_cache_attention_and_suspend_resume(self, fp8_dtype):
        from tensorplay.nn.vmm_cache import VMMPagedCache

        cache = VMMPagedCache(
            block_size=16,
            num_pages=16,
            batch_size=2,
            num_kv_heads=2,
            head_dim=64,
            dtype=fp8_dtype,
        )
        k_fp8 = (tp.randn(2, 2, 20, 64, device="cuda", dtype=tp.float16) * 0.5).to(
            fp8_dtype
        )
        v_fp8 = (tp.randn(2, 2, 20, 64, device="cuda", dtype=tp.float16) * 0.5).to(
            fp8_dtype
        )
        cache.append(k_fp8, v_fp8, layer_idx=0)
        gk, gv = cache.gather_row(0, layer_idx=0)
        assert gk.dtype == fp8_dtype and gv.dtype == fp8_dtype
        assert tp.equal(gk.view(tp.uint8), k_fp8[0].view(tp.uint8))
        assert tp.equal(gv.view(tp.uint8), v_fp8[0].view(tp.uint8))

        q = tp.randn(2, 4, 4, 64, device="cuda", dtype=tp.float16) * 0.5
        out_fp8 = cache.attention(
            q, layer_idx=0, window_size=(-1, 0), k_scale=1.25, v_scale=0.75
        )
        out_fp8_lse, lse = cache.attention(
            q,
            layer_idx=0,
            window_size=(-1, 0),
            k_scale=1.25,
            v_scale=0.75,
            return_lse=True,
        )
        assert tp.allclose(out_fp8, out_fp8_lse, atol=1e-3, rtol=1e-3)
        assert lse.shape[0] == 4

        ref_cache = VMMPagedCache(
            block_size=16,
            num_pages=16,
            batch_size=2,
            num_kv_heads=2,
            head_dim=64,
            dtype=tp.float16,
        )
        ref_cache.append(
            k_fp8.to(tp.float16) * 1.25,
            v_fp8.to(tp.float16) * 0.75,
            layer_idx=0,
        )
        out_ref = ref_cache.attention(q, layer_idx=0, window_size=(-1, 0))
        assert (out_fp8 - out_ref).abs().max().item() < 1e-2

        out_row = cache.attention_row(
            1, q[1], layer_idx=0, window_size=(-1, -1), k_scale=1.25, v_scale=0.75
        )
        out_row_ref = ref_cache.attention_row(
            1, q[1], layer_idx=0, window_size=(-1, -1)
        )
        assert (out_row - out_row_ref).abs().max().item() < 1e-2

        cache.suspend()
        with pytest.raises(RuntimeError):
            cache.gather_row(0, layer_idx=0)
        cache.resume()
        gk2, gv2 = cache.gather_row(0, layer_idx=0)
        assert tp.equal(gk2.view(tp.uint8), k_fp8[0].view(tp.uint8))
        assert tp.equal(gv2.view(tp.uint8), v_fp8[0].view(tp.uint8))
        cache.reset()
        ref_cache.reset()

    def test_fp8_kv_cache_per_head_1d_and_4d_scales(self):
        from tensorplay.nn.vmm_cache import VMMPagedCache

        cache = VMMPagedCache(
            block_size=16,
            num_pages=16,
            batch_size=2,
            num_kv_heads=2,
            head_dim=64,
            dtype=tp.float8_e4m3fn,
        )
        k_fp8 = (tp.randn(2, 2, 20, 64, device="cuda", dtype=tp.float16) * 0.5).to(
            tp.float8_e4m3fn
        )
        v_fp8 = (tp.randn(2, 2, 20, 64, device="cuda", dtype=tp.float16) * 0.5).to(
            tp.float8_e4m3fn
        )
        cache.append(k_fp8, v_fp8, layer_idx=0)
        q = tp.randn(2, 4, 4, 64, device="cuda", dtype=tp.float16) * 0.5

        k_scale_1d = tp.tensor([1.5, 0.5], device="cuda", dtype=tp.float32)
        v_scale_1d = tp.tensor([0.75, 1.25], device="cuda", dtype=tp.float32)
        out_1d = cache.attention(
            q,
            layer_idx=0,
            window_size=(-1, 0),
            k_scale=k_scale_1d,
            v_scale=v_scale_1d,
        )
        out_row_1d = cache.attention_row(
            1,
            q[1],
            layer_idx=0,
            window_size=(-1, -1),
            k_scale=k_scale_1d,
            v_scale=v_scale_1d,
        )

        ref_cache = VMMPagedCache(
            block_size=16,
            num_pages=16,
            batch_size=2,
            num_kv_heads=2,
            head_dim=64,
            dtype=tp.float16,
        )
        ref_cache.append(
            k_fp8.to(tp.float16) * k_scale_1d.to(tp.float16).view(1, 2, 1, 1),
            v_fp8.to(tp.float16) * v_scale_1d.to(tp.float16).view(1, 2, 1, 1),
            layer_idx=0,
        )
        out_ref = ref_cache.attention(q, layer_idx=0, window_size=(-1, 0))
        out_row_ref = ref_cache.attention_row(
            1, q[1], layer_idx=0, window_size=(-1, -1)
        )
        assert (out_1d - out_ref).abs().max().item() < 1e-2
        assert (out_row_1d - out_row_ref).abs().max().item() < 1e-2

        # 0-D, (1,), and 4-D broadcastable scales also succeed
        out_4d = cache.attention(
            q,
            layer_idx=0,
            window_size=(-1, 0),
            k_scale=k_scale_1d.view(1, 1, 2, 1),
            v_scale=v_scale_1d.view(1, 1, 2, 1),
        )
        assert tp.allclose(out_1d, out_4d, atol=1e-3, rtol=1e-3)
        out_0d = cache.attention(
            q,
            layer_idx=0,
            window_size=(-1, 0),
            k_scale=tp.tensor(1.0, device="cuda"),
            v_scale=tp.tensor([1.0], device="cuda"),
        )
        assert out_0d.shape == q.shape

        # Mismatched 1-D scale length raises ValueError cleanly
        with pytest.raises(ValueError, match="num_kv_heads"):
            cache.attention(
                q,
                layer_idx=0,
                k_scale=tp.ones(3, device="cuda", dtype=tp.float32),
            )
        cache.reset()
        ref_cache.reset()

    def test_adopt_overlap_bounds_and_cu_seq_q_validation(self):
        from tensorplay.nn.vmm_cache import VMMPagedCache

        cache = VMMPagedCache(
            block_size=16,
            num_pages=16,
            batch_size=4,
            num_kv_heads=2,
            head_dim=64,
            num_layers=2,
            dtype=tp.float16,
        )
        k = tp.randn(1, 2, 32, 64, device="cuda", dtype=tp.float16)
        v = tp.randn(1, 2, 32, 64, device="cuda", dtype=tp.float16)
        cache.append_row(k, v, 0, layer_idx=0)
        p0 = cache.row_block_page(0, 0, layer_idx=0)
        p1 = cache.row_block_page(0, 1, layer_idx=0)
        assert cache.page_refcount(p0, layer_idx=0) == 1
        assert cache.page_refcount(p1, layer_idx=0) == 1

        # Overlapping self-adoption must retain new pages before releasing old ones
        cache.adopt_row_pages(0, [p1, p0], 32, layer_idx=0)
        assert cache.page_refcount(p0, layer_idx=0) == 1
        assert cache.page_refcount(p1, layer_idx=0) == 1
        gk, gv = cache.gather_row(0, layer_idx=0)
        assert tp.allclose(gk[:, :16], k[0, :, 16:32])
        assert tp.allclose(gk[:, 16:32], k[0, :, :16])
        assert tp.allclose(gv[:, :16], v[0, :, 16:32])

        # Bounds and free-list guards
        with pytest.raises(IndexError):
            cache.retain_page(-1, layer_idx=0)
        with pytest.raises(IndexError):
            cache.retain_page(16, layer_idx=0)
        with pytest.raises(RuntimeError):
            cache.retain_page(10, layer_idx=0)
        with pytest.raises(IndexError):
            cache.release_page(-1, layer_idx=0)
        with pytest.raises(IndexError):
            cache.release_page(16, layer_idx=0)
        with pytest.raises(IndexError):
            cache.page_refcount(16, layer_idx=0)
        with pytest.raises(TypeError):
            cache.drop_rows(True)

        # Packed 3D cu_seq_q validation
        q3 = tp.randn(4, 2, 64, device="cuda", dtype=tp.float16)
        for bad_cu in (
            tp.tensor([1, 1, 2, 3, 4], dtype=tp.int32, device="cuda"),
            tp.tensor([0, 1, 2, 2, 3], dtype=tp.int32, device="cuda"),
            tp.tensor([0, 3, 2, 3, 4], dtype=tp.int32, device="cuda"),
        ):
            with pytest.raises(ValueError):
                cache.attention(q3, layer_idx=0, cu_seq_q=bad_cu)
        cache.reset()

    def test_prefix_cache_clear_reset_partial_block_and_multilayer(self):
        from tensorplay.nn.vmm_cache import VMMPagedCache
        from tensorplay.nn.vmm_prefix_cache import VMMPrefixCache

        cache = VMMPagedCache(
            block_size=16,
            num_pages=16,
            batch_size=4,
            num_kv_heads=2,
            head_dim=64,
            num_layers=2,
            dtype=tp.float16,
        )
        prefix = VMMPrefixCache(cache)

        # adopt_prefix validates row and leave_tokens even on empty cache
        with pytest.raises(IndexError):
            prefix.adopt_prefix(-1, list(range(16)))
        with pytest.raises(ValueError):
            prefix.adopt_prefix(0, list(range(16)), leave_tokens=-1)

        k32 = tp.randn(1, 2, 32, 64, device="cuda", dtype=tp.float16)
        v32 = tp.randn(1, 2, 32, 64, device="cuda", dtype=tp.float16)
        cache.append_row(k32, v32, 0, layer_idx=0)
        p0 = cache.row_block_page(0, 0, layer_idx=0)
        p1 = cache.row_block_page(0, 1, layer_idx=0)

        # clear() releases every live refcount held by prefix nodes
        prefix.register_row_blocks(0, list(range(32)), layers=[0])
        assert cache.page_refcount(p0, layer_idx=0) == 2
        assert cache.page_refcount(p1, layer_idx=0) == 2
        prefix.clear()
        assert prefix.num_cached_blocks == 0
        assert cache.page_refcount(p0, layer_idx=0) == 1
        assert cache.page_refcount(p1, layer_idx=0) == 1

        # Partial tail block rejection on layer 1 must NOT leak refcounts on layer 0
        k20 = tp.randn(1, 2, 20, 64, device="cuda", dtype=tp.float16)
        v20 = tp.randn(1, 2, 20, 64, device="cuda", dtype=tp.float16)
        cache.append_row(k20, v20, 0, layer_idx=1)
        with pytest.raises(ValueError):
            prefix.register_row_blocks(0, list(range(32)), layers=[0, 1])
        assert cache.page_refcount(p0, layer_idx=0) == 1
        assert cache.page_refcount(p1, layer_idx=0) == 1

        # Incremental multi-layer registration attaches layer 1 to existing radix node
        prefix.register_row_blocks(0, list(range(16)), layers=[0])
        assert cache.page_refcount(p0, layer_idx=0) == 2
        prefix.register_row_blocks(0, list(range(16)), layers=[1])
        p0_l1 = cache.row_block_page(0, 0, layer_idx=1)
        assert cache.page_refcount(p0_l1, layer_idx=1) == 2

        # Row 1 can adopt both layers cleanly
        adopted = prefix.adopt_prefix(1, list(range(16)), leave_tokens=0)
        assert adopted == 16
        g0_k, _ = cache.gather_row(1, layer_idx=0)
        g1_k, _ = cache.gather_row(1, layer_idx=1)
        assert tp.allclose(g0_k, k32[0, :, :16])
        assert tp.allclose(g1_k, k20[0, :, :16])

        # cache.reset() drops all prefix nodes and allows clean reuse
        cache.reset()
        assert prefix.num_cached_blocks == 0
        assert len(prefix._nodes) == 0
        assert prefix.evict(0) == 0
        assert prefix.evict(-3) == 0

        # Reusable after reset
        cache.append_row(k32, v32, 0, layer_idx=0)
        assert prefix.register_row_blocks(0, list(range(32)), layers=[0]) == 2
        cache.reset()


# ---------------------------------------------------------------------------
# Section 3: Serialization Hardening & FP8 mmap Keepalive
# ---------------------------------------------------------------------------


class TestSerializationHardeningAndFp8Mmap:
    @pytest.mark.parametrize(
        "opcode_name,payload",
        [
            ("ADDITEMS", b"\x80\x04\x8f\x94K\x01\x90."),
            ("EXT1", b"\x80\x04\x82\x01."),
            ("EXT2", b"\x80\x04\x83\x01\x00."),
            ("EXT4", b"\x80\x04\x84\x01\x00\x00\x00."),
            ("NEXT_BUFFER", b"\x80\x05\x97."),
            ("READONLY_BUFFER", b"\x80\x05\x97\x98."),
            ("INST", b"(icollections\nOrderedDict\n."),
            ("OBJ", b"(ccollections\nOrderedDict\no."),
        ],
    )
    def test_blocked_opcodes_in_both_unpicklers(self, opcode_name, payload):
        with pytest.raises(pickle.UnpicklingError):
            _wo_load(io.BytesIO(payload))
        with pytest.raises(pickle.UnpicklingError):
            _meta_load(io.BytesIO(payload))

    def test_load_build_hardening_and_numpy_object_block(self):
        disallowed_builds = [
            _make_build_payload("collections", "Counter", {"a": 1}),
            _make_build_payload("collections", "defaultdict", {"a": 1}),
            _make_build_payload("collections", "OrderedDict", {"__class__": 1}),
            _make_build_payload("collections", "OrderedDict", {"__dict__": {}}),
            _make_build_payload("collections", "OrderedDict", {123: "bad"}),
            _make_build_payload("collections", "OrderedDict", ({"a": 1}, None)),
        ]
        for payload in disallowed_builds:
            with pytest.raises(pickle.UnpicklingError):
                _wo_load(io.BytesIO(payload))

        # Legitimate OrderedDict dict-state BUILD still succeeds
        od_ok = _wo_load(
            io.BytesIO(_make_build_payload("collections", "OrderedDict", {"tag": 7}))
        )
        assert isinstance(od_ok, OrderedDict)
        assert getattr(od_ok, "tag", None) == 7

        # Even when user allowlists numpy globals, object-dtype ndarrays and
        # structured object dtypes must still be rejected by load_build.
        allow = [
            np._core.multiarray._reconstruct,
            np.ndarray,
            np.dtype,
            np.dtypes.ObjectDType,
            np.dtypes.Float32DType,
            np.dtypes.VoidDType,
        ]
        with tp.serialization.safe_globals(allow):
            obj_arr = np.array([{"k": 1}], dtype=object)
            with pytest.raises(pickle.UnpicklingError):
                _wo_load(io.BytesIO(pickle.dumps(obj_arr, protocol=4)))

            struct_obj_arr = np.empty(1, dtype=np.dtype([("x", "O")]))
            with pytest.raises(pickle.UnpicklingError):
                _wo_load(io.BytesIO(pickle.dumps(struct_obj_arr, protocol=4)))

            num_arr = np.arange(6, dtype=np.float32)
            loaded_num = _wo_load(io.BytesIO(pickle.dumps(num_arr, protocol=4)))
            assert np.array_equal(loaded_num, num_arr)

    def test_rebuild_parameter_with_state_guards(self):
        base = tp.randn(2, 2)
        with pytest.raises(pickle.UnpicklingError):
            ser_arch._rebuild_parameter_with_state(
                base, True, OrderedDict(), {"__class__": dict}
            )
        with pytest.raises(pickle.UnpicklingError):
            ser_arch._rebuild_parameter_with_state(
                base, True, OrderedDict(), {123: "bad"}
            )
        param = ser_arch._rebuild_parameter_with_state(
            base, True, OrderedDict(), {"custom_meta": 42}
        )
        assert getattr(param, "custom_meta", None) == 42

    def test_legacy_stream_stored_keys_and_reconstructor_guard(self):
        class _BadKey:
            def __reduce__(self):
                return (eval, ("1+1",))

        buf = io.BytesIO()
        pickle.dump(ser_arch.TORCH_MAGIC_NUMBER, buf, protocol=2)
        pickle.dump(ser_arch.TORCH_PROTOCOL_VERSION, buf, protocol=2)
        pickle.dump(
            {
                "protocol_version": 1001,
                "little_endian": True,
                "type_sizes": {"short": 2, "int": 4, "long": 4},
            },
            buf,
            protocol=2,
        )
        pickle.dump({"ok": 1}, buf, protocol=2)
        pickle.dump([_BadKey()], buf, protocol=2)
        buf.seek(0)
        with pytest.raises(pickle.UnpicklingError):
            ser_arch._read_magic_number_stream(
                buf, map_location=None, weights_only=True
            )

        # copyreg._reconstructor guard rejects metaclasses and disallowed bases
        resolver = ser_arch._make_global_resolver()
        reconstructor = resolver("copyreg", "_reconstructor")
        assert reconstructor is not None
        with pytest.raises(pickle.UnpicklingError):
            reconstructor(type, object, None)
        with pytest.raises(pickle.UnpicklingError):
            reconstructor(int, int, 0)

    @pytest.mark.parametrize(
        "fp8_dtype",
        [
            tp.float8_e4m3fn,
            tp.float8_e4m3fnuz,
            tp.float8_e5m2,
            tp.float8_e5m2fnuz,
            tp.float8_e8m0fnu,
        ],
    )
    def test_fp8_mmap_keepalive_and_roundtrip(self, tmp_path, fp8_dtype):
        raw = tp.arange(24, dtype=tp.uint8).reshape(4, 6).view(fp8_dtype)

        # Bare tensor .pt with mmap=True
        bare_path = os.path.join(str(tmp_path), f"bare_{fp8_dtype}.pt")
        tp.save(raw, bare_path)
        loaded_bare = tp.load(bare_path, weights_only=True, mmap=True)
        gc.collect()
        assert hasattr(loaded_bare, "_serialization_keepalive")
        assert loaded_bare.dtype == fp8_dtype
        assert tp.equal(loaded_bare.view(tp.uint8), raw.view(tp.uint8))

        # Dict + non-contiguous transposed view .pt with mmap=True after dropping container
        dict_path = os.path.join(str(tmp_path), f"dict_{fp8_dtype}.pt")
        tp.save({"w": raw, "v": raw.transpose(0, 1)}, dict_path)
        loaded_dict = tp.load(dict_path, weights_only=True, mmap=True)
        w = loaded_dict["w"]
        v = loaded_dict["v"]
        del loaded_dict
        gc.collect()
        assert hasattr(w, "_serialization_keepalive")
        assert hasattr(v, "_serialization_keepalive")
        assert w.dtype == fp8_dtype and v.dtype == fp8_dtype
        assert tp.equal(w.view(tp.uint8), raw.view(tp.uint8))
        assert tp.equal(
            v.contiguous().view(tp.uint8),
            raw.transpose(0, 1).contiguous().view(tp.uint8),
        )

        # Safetensors FP8 round-trip for supported safetensors FP8 dtypes
        if fp8_dtype in (tp.float8_e4m3fn, tp.float8_e5m2):
            st_path = os.path.join(str(tmp_path), f"weights_{fp8_dtype}.safetensors")
            tp.save({"w": raw}, st_path)
            st_loaded = tp.load(st_path, weights_only=True, mmap=True)
            assert st_loaded["w"].dtype == fp8_dtype
            assert tp.equal(st_loaded["w"].view(tp.uint8), raw.view(tp.uint8))
