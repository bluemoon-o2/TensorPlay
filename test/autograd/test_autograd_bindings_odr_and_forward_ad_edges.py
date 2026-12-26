"""Regression tests for:
1. Distributed RPC / autograd TensorTypeCaster ODR inclusion and Node hook casts.
2. Non-contiguous CPU bfloat16 / complex32 / bcomplex32 .numpy() stride handling.
3. CUDA grouped_mm autograd preservation and backward FLOP counting under
   TensorPlayDispatchMode / FlopCounterMode.
4. Forward AD view/reshape/movedim/permute/narrow/flatten/unflatten tangent
   reverse-mode grad-edge preservation and 3rd-order jacrev(jacfwd(jacrev(f))).
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

import tensorplay as tp
from tensorplay.autograd import forward_ad
from tensorplay.func import jacfwd, jacrev
from tensorplay.utils._dispatch import TensorPlayDispatchMode
from tensorplay.utils.flop_counter import FlopCounterMode


def _find_repo_root() -> Path | None:
    candidates: list[Path] = []
    here = Path(__file__).resolve()
    if len(here.parents) > 2:
        candidates.append(here.parents[2])
    tp_file = getattr(tp, "__file__", None)
    if tp_file:
        tp_path = Path(tp_file).resolve()
        if len(tp_path.parents) > 1:
            candidates.append(tp_path.parents[1])
    for root in candidates:
        if (root / "src" / "distributed").is_dir():
            return root
    return None


REPO_ROOT = _find_repo_root()

DEVICES = ["cpu"] + (["cuda"] if tp.cuda.is_available() else [])

requires_cuda = pytest.mark.skipif(
    not tp.cuda.is_available(), reason="CUDA required"
)


# ---------------------------------------------------------------------------
# 1. TensorTypeCaster.h ODR guard & Node hook tensor cast roundtrip
# ---------------------------------------------------------------------------


def test_distributed_sources_include_tensor_type_caster():
    """Every distributed RPC/autograd file casting Tensor must include
    TensorTypeCaster.h so no translation unit emits a conflicting weak
    pybind11::cast<tensorplay::Tensor> specialization.
    """
    if REPO_ROOT is None:
        pytest.skip("C++ source tree unavailable in flat-copy test environment")
    required_files = [
        "src/distributed/rpc/rpc_runtime.h",
        "src/distributed/rpc/rpc_runtime.cpp",
        "src/distributed/rpc/rref_impl.cpp",
        "src/distributed/rpc/tensorpipe_utils.cpp",
        "src/distributed/autograd/utils.h",
        "src/distributed/autograd/utils.cpp",
        "src/distributed/autograd/rpc_messages/propagate_gradients_req.cpp",
    ]
    for rel in required_files:
        path = REPO_ROOT / rel
        text = path.read_text(encoding="utf-8")
        assert '#include "TensorTypeCaster.h"' in text, (
            f"{rel} is missing #include \"TensorTypeCaster.h\""
        )
        if "#include <pybind11/stl.h>" in text:
            assert text.index('#include "TensorTypeCaster.h"') < text.index(
                "#include <pybind11/stl.h>"
            ), f"{rel} must include TensorTypeCaster.h before <pybind11/stl.h>"


@pytest.mark.parametrize("device", DEVICES)
def test_node_prehook_and_hook_tensor_cast_roundtrip(device):
    """Node.register_prehook and register_hook cleanly cast Tensor tuples."""
    x = tp.tensor([2.0, -3.0, 4.0], device=device, requires_grad=True)
    y = (x * x).sum()

    seen_pre = []
    seen_post = []

    def prehook(grad_outputs):
        seen_pre.append(tuple(g.detach().clone() for g in grad_outputs))
        return tuple(g * 2.0 for g in grad_outputs)

    def posthook(grad_inputs, grad_outputs):
        seen_post.append(len(grad_inputs))
        return tuple(None if g is None else g * 3.0 for g in grad_inputs)

    h_pre = y.grad_fn.register_prehook(prehook)
    h_post = y.grad_fn.register_hook(posthook)
    try:
        y.backward()
    finally:
        h_pre.remove()
        h_post.remove()

    assert len(seen_pre) == 1
    assert len(seen_post) == 1
    expected = 2.0 * x.detach() * 2.0 * 3.0
    assert tp.allclose(x.grad, expected, atol=1e-5, rtol=1e-5)


# ---------------------------------------------------------------------------
# 2. Non-contiguous CPU bfloat16 / complex32 / bcomplex32 .numpy()
# ---------------------------------------------------------------------------


def test_bfloat16_numpy_noncontiguous_views():
    """Non-contiguous CPU bfloat16 views convert to float32 preserving exact
    strided layout values, matching .contiguous().numpy() bit-for-bit.
    """
    base = tp.arange(24, dtype=tp.float32).reshape(4, 6).to(tp.bfloat16)
    base3 = tp.arange(24, dtype=tp.float32).reshape(2, 3, 4).to(tp.bfloat16)

    views = {
        "contiguous": base,
        "transposed": base.t(),
        "col_slice": base[:, 1:4],
        "strided_slice": base[::2, 1::2],
        "offset_rows": base[1:],
        "offset_submatrix": base[1:3, 2:5],
        "expanded_zero_stride": base[0:1, :].expand(4, 6),
        "permuted_3d": base3.permute(2, 0, 1),
        "scalar_0d": base[2, 3],
        "empty_2d": base[:0, :],
        "empty_sliced": base[:, 3:3],
    }

    for name, view in views.items():
        got = view.numpy()
        ref = view.contiguous().numpy()
        assert got.dtype == np.float32, f"{name}: expected float32, got {got.dtype}"
        assert got.shape == tuple(view.shape), (
            f"{name}: shape mismatch {got.shape} != {tuple(view.shape)}"
        )
        np.testing.assert_array_equal(got, ref, err_msg=f"bfloat16 view {name} mismatch")
        np.testing.assert_array_equal(
            np.asarray(view), ref, err_msg=f"np.asarray(bfloat16 {name}) mismatch"
        )


@pytest.mark.parametrize("dtype", [tp.complex32, tp.bcomplex32])
def test_reduced_complex_numpy_noncontiguous_views(dtype):
    """Non-contiguous CPU complex32 / bcomplex32 views match .contiguous().numpy()."""
    r = tp.arange(12, dtype=tp.float32).reshape(3, 4)
    z = tp.complex(r, r * 0.5 - 2.0).to(dtype)

    views = {
        "contiguous": z,
        "transposed": z.t(),
        "col_slice": z[:, 1:3],
        "strided_slice": z[::2, ::2],
        "expanded": z[0:1, :].expand(3, 4),
        "scalar_0d": z[1, 2],
        "empty": z[:0, :],
    }

    for name, view in views.items():
        got = view.numpy()
        ref = view.contiguous().numpy()
        assert got.dtype == np.complex64, f"{dtype}/{name}: got {got.dtype}"
        assert got.shape == tuple(view.shape)
        np.testing.assert_array_equal(got, ref, err_msg=f"{dtype} view {name} mismatch")


@pytest.mark.parametrize("dtype,np_dtype", [(tp.float16, np.float16), (tp.float32, np.float32)])
def test_native_float_numpy_noncontiguous_views(dtype, np_dtype):
    """Native NumPy-backed float16/float32 non-contiguous views stay accurate."""
    base = tp.arange(12, dtype=tp.float32).reshape(3, 4).to(dtype)
    for view in (base.t(), base[:, 1:3], base[::2, ::2], base[0:1, :].expand(3, 4)):
        got = view.numpy()
        ref = view.contiguous().numpy()
        assert got.dtype == np_dtype
        np.testing.assert_array_equal(got, ref)


# ---------------------------------------------------------------------------
# 3. CUDA grouped_mm autograd & backward FLOP counting under DispatchMode
# ---------------------------------------------------------------------------


class _RecordingDispatchMode(TensorPlayDispatchMode):
    def __init__(self):
        super().__init__()
        self.ops: list[str] = []

    def __tensorplay_dispatch__(self, func, types, args=(), kwargs=None):
        kwargs = kwargs or {}
        self.ops.append(str(func))
        return func(*args, **kwargs)


@requires_cuda
@pytest.mark.parametrize("dtype", [tp.float32, tp.bfloat16, tp.float16])
@pytest.mark.parametrize("offs_dtype", [tp.int32, tp.int64])
@pytest.mark.parametrize("transposed_w", [False, True])
def test_grouped_mm_preserves_autograd_under_custom_dispatch_mode(
    dtype, offs_dtype, transposed_w
):
    """CUDA grouped_mm keeps requires_grad/grad_fn and exact gradients under a
    custom TensorPlayDispatchMode.
    """
    tp.manual_seed(41)
    M, K, N, G = 48, 32, 40, 4
    offs = tp.tensor([0, 7, 23, 41], dtype=offs_dtype, device="cuda")

    x_init = tp.randn(M, K, dtype=dtype, device="cuda") * 0.25
    gy = tp.randn(M, N, dtype=dtype, device="cuda") * 0.25

    x_ref = x_init.detach().clone().requires_grad_(True)
    x_got = x_init.detach().clone().requires_grad_(True)

    if transposed_w:
        w_init = tp.randn(G, N, K, dtype=dtype, device="cuda") * 0.25
        w_ref_s = w_init.detach().clone().requires_grad_(True)
        w_got_s = w_init.detach().clone().requires_grad_(True)
        w_ref = w_ref_s.transpose(1, 2)
        w_got = w_got_s.transpose(1, 2)
    else:
        w_init = tp.randn(G, K, N, dtype=dtype, device="cuda") * 0.25
        w_ref_s = w_init.detach().clone().requires_grad_(True)
        w_got_s = w_init.detach().clone().requires_grad_(True)
        w_ref = w_ref_s
        w_got = w_got_s

    y_ref = tp.grouped_mm(x_ref, w_ref, offs)
    y_ref.backward(gy)

    with _RecordingDispatchMode() as mode:
        y_got = tp.grouped_mm(x_got, w_got, offs)
        assert y_got.requires_grad, "grouped_mm dropped requires_grad under dispatch mode"
        assert y_got.grad_fn is not None, "grouped_mm dropped grad_fn under dispatch mode"
        y_got.backward(gy)

    assert any("grouped_mm" in name for name in mode.ops)
    tol = 1e-4 if dtype == tp.float32 else 2e-2
    assert tp.allclose(y_got, y_ref, atol=tol, rtol=tol)
    assert x_got.grad is not None and w_got_s.grad is not None
    assert tp.allclose(x_got.grad, x_ref.grad, atol=tol, rtol=tol)
    assert tp.allclose(w_got_s.grad, w_ref_s.grad, atol=tol, rtol=tol)


@requires_cuda
@pytest.mark.parametrize("dtype", [tp.float32, tp.bfloat16])
def test_grouped_mm_flop_counter_mode_forward_and_backward(dtype):
    """FlopCounterMode counts both forward (1x) and backward (2x -> 3x total)
    FLOPs for CUDA grouped_mm while preserving exact gradients.
    """
    tp.manual_seed(7)
    M, K, N, G = 32, 64, 48, 4
    offs = tp.tensor([8, 16, 24, 32], dtype=tp.int32, device="cuda")
    expected_fwd = 2 * M * N * K

    x = (tp.randn(M, K, dtype=dtype, device="cuda") * 0.25).requires_grad_(True)
    w = (tp.randn(G, K, N, dtype=dtype, device="cuda") * 0.25).requires_grad_(True)
    gy = tp.randn(M, N, dtype=dtype, device="cuda") * 0.25

    x_ref = x.detach().clone().requires_grad_(True)
    w_ref = w.detach().clone().requires_grad_(True)
    tp.grouped_mm(x_ref, w_ref, offs).backward(gy)

    with FlopCounterMode(display=False) as fc:
        y = tp.grouped_mm(x, w, offs)
        assert y.requires_grad and y.grad_fn is not None
        fwd_flops = fc.get_total_flops()
        y.backward(gy)
        total_flops = fc.get_total_flops()

    assert fwd_flops == expected_fwd
    assert total_flops == 3 * expected_fwd
    tol = 1e-4 if dtype == tp.float32 else 2e-2
    assert tp.allclose(x.grad, x_ref.grad, atol=tol, rtol=tol)
    assert tp.allclose(w.grad, w_ref.grad, atol=tol, rtol=tol)

    # Only x requires grad -> 1x fwd + 1x dSelf = 2x total FLOPs
    x2 = x.detach().clone().requires_grad_(True)
    w2 = w.detach().clone().requires_grad_(False)
    with FlopCounterMode(display=False) as fc2:
        y2 = tp.grouped_mm(x2, w2, offs)
        assert y2.requires_grad and y2.grad_fn is not None
        y2.backward(gy)
    assert fc2.get_total_flops() == 2 * expected_fwd
    assert tp.allclose(x2.grad, x_ref.grad, atol=tol, rtol=tol)


@requires_cuda
def test_grouped_mm_no_grad_and_inference_mode_under_dispatch_mode():
    """no_grad and inference_mode still suppress autograd under DispatchMode."""
    M, K, N, G = 16, 32, 24, 2
    x = tp.randn(M, K, dtype=tp.bfloat16, device="cuda", requires_grad=True)
    w = tp.randn(G, K, N, dtype=tp.bfloat16, device="cuda", requires_grad=True)
    offs = tp.tensor([6, 16], dtype=tp.int32, device="cuda")

    with tp.no_grad(), FlopCounterMode(display=False) as fc_ng:
        y_ng = tp.grouped_mm(x, w, offs)
    assert not y_ng.requires_grad and y_ng.grad_fn is None
    assert fc_ng.get_total_flops() == 2 * M * N * K

    with tp.inference_mode(), FlopCounterMode(display=False) as fc_im:
        y_im = tp.grouped_mm(x, w, offs)
    assert not y_im.requires_grad and y_im.grad_fn is None
    assert fc_im.get_total_flops() == 2 * M * N * K


@requires_cuda
def test_grouped_mm_double_backward_under_dispatch_mode():
    """create_graph=True double backward works through grouped_mm inside a mode."""
    tp.manual_seed(11)
    M, K, N, G = 12, 8, 6, 2
    x = (tp.randn(M, K, dtype=tp.float32, device="cuda") * 0.5).requires_grad_(True)
    w = (tp.randn(G, K, N, dtype=tp.float32, device="cuda") * 0.5).requires_grad_(True)
    offs = tp.tensor([5, 12], dtype=tp.int32, device="cuda")

    with _RecordingDispatchMode():
        y = tp.grouped_mm(x, w, offs)
        gx, gw = tp.autograd.grad((y ** 2).sum(), (x, w), create_graph=True)
        assert gx.requires_grad and gw.requires_grad
        ddx, ddw = tp.autograd.grad((gx.sum() + gw.sum()), (x, w))

    # Reference without dispatch mode
    x_r = x.detach().clone().requires_grad_(True)
    w_r = w.detach().clone().requires_grad_(True)
    y_r = tp.grouped_mm(x_r, w_r, offs)
    gx_r, gw_r = tp.autograd.grad((y_r ** 2).sum(), (x_r, w_r), create_graph=True)
    ddx_r, ddw_r = tp.autograd.grad((gx_r.sum() + gw_r.sum()), (x_r, w_r))

    assert tp.allclose(ddx, ddx_r, atol=1e-4, rtol=1e-4)
    assert tp.allclose(ddw, ddw_r, atol=1e-4, rtol=1e-4)


# ---------------------------------------------------------------------------
# 4. Forward AD view/reshape/movedim tangent reverse-mode grad edges
# ---------------------------------------------------------------------------


_VIEW_OPS = [
    ("view", lambda z: z.view(3, 2)),
    ("reshape_contig", lambda z: z.reshape(3, 2)),
    ("reshape_noncontig", lambda z: z.t().reshape(6)),
    ("movedim_int", lambda z: z.movedim(0, 1)),
    ("movedim_list", lambda z: z.movedim([0], [1])),
    ("permute", lambda z: z.permute(1, 0)),
    ("transpose", lambda z: z.transpose(0, 1)),
    ("narrow", lambda z: z.narrow(1, 0, 2)),
    ("slice", lambda z: z[:, :2]),
    ("squeeze", lambda z: z.unsqueeze(0).squeeze(0)),
    ("unsqueeze", lambda z: z.unsqueeze(0)),
    ("flatten", lambda z: z.flatten()),
    ("unflatten", lambda z: z.unflatten(1, (1, 3))),
    ("as_strided", lambda z: z.as_strided((3, 2), (2, 1))),
    ("contiguous_noncontig", lambda z: z.t().contiguous()),
    ("contiguous_already", lambda z: z.contiguous()),
    ("t", lambda z: z.t()),
]


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("op_name,op_fn", _VIEW_OPS, ids=[n for n, _ in _VIEW_OPS])
def test_forward_ad_view_ops_preserve_tangent_grad_edges(device, op_name, op_fn):
    """Forward AD tangents keep reverse-mode grad edges across view/reshape/
    movedim/permute/narrow/flatten/unflatten/as_strided and downstream ops.
    """
    tp.manual_seed(17)
    x = tp.randn(2, 3, device=device, requires_grad=True)
    t = tp.randn(2, 3, device=device, requires_grad=True)

    with forward_ad.dual_level():
        dual = forward_ad.make_dual(x, t)
        y = op_fn(dual)
        _, tan = forward_ad.unpack_dual(y)
        assert tan is not None, f"{op_name}: tangent is None"
        assert tan.requires_grad, f"{op_name}: tangent lost requires_grad"

        # Differentiate through the forward tangent wrt the input tangent `t`
        w = tp.randn(tan.shape, device=device)
        (dt,) = tp.autograd.grad((tan * w).sum(), t, retain_graph=True)
        t_ref = t.detach().clone().requires_grad_(True)
        (dt_ref,) = tp.autograd.grad((op_fn(t_ref) * w).sum(), t_ref)
        assert tp.allclose(dt, dt_ref, atol=1e-5, rtol=1e-5), (
            f"{op_name}: tangent grad wrt t mismatch"
        )

        # Downstream nonlinear op on (possibly non-contiguous) view must also
        # preserve reverse-mode grad edges on its tangent.
        y3 = y ** 3
        _, tan3 = forward_ad.unpack_dual(y3)
        assert tan3 is not None and tan3.requires_grad, (
            f"{op_name}: downstream (y ** 3) tangent lost requires_grad"
        )
        (dx3,) = tp.autograd.grad(tan3.sum(), x, retain_graph=True)
        x_ref = x.detach().clone().requires_grad_(True)
        t_const = t.detach()
        # d/dx sum(3 * op(x)^2 * op(t)) = grad_x of sum(3 * op(x)^2 * op(t))
        ref_tan3 = 3.0 * (op_fn(x_ref) ** 2) * op_fn(t_const)
        (dx3_ref,) = tp.autograd.grad(ref_tan3.sum(), x_ref)
        assert tp.allclose(dx3, dx3_ref, atol=1e-4, rtol=1e-4), (
            f"{op_name}: downstream tangent grad wrt x mismatch"
        )


_THIRD_ORDER_VIEW_OPS = [
    ("view", lambda z: z.view(3, 2), None),
    ("reshape", lambda z: z.reshape(3, 2), None),
    ("movedim_int", lambda z: z.movedim(0, 1), None),
    ("movedim_list", lambda z: z.movedim([0], [1]), None),
    ("permute", lambda z: z.permute(1, 0), None),
    ("transpose", lambda z: z.transpose(0, 1), None),
    ("squeeze", lambda z: z.unsqueeze(0).squeeze(0), None),
    ("unsqueeze", lambda z: z.unsqueeze(0), None),
    ("flatten", lambda z: z.flatten(), None),
    ("unflatten", lambda z: z.unflatten(1, (1, 3)), None),
    ("t", lambda z: z.t(), None),
    ("narrow", lambda z: z.narrow(1, 0, 2), [[6.0, 6.0, 0.0], [6.0, 6.0, 0.0]]),
    ("slice", lambda z: z[:, :2], [[6.0, 6.0, 0.0], [6.0, 6.0, 0.0]]),
]


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize(
    "op_name,op_fn,expected_diag",
    _THIRD_ORDER_VIEW_OPS,
    ids=[n for n, _, _ in _THIRD_ORDER_VIEW_OPS],
)
def test_third_order_jacrev_jacfwd_jacrev_on_view_ops(
    device, op_name, op_fn, expected_diag
):
    """3rd-order jacrev(jacfwd(jacrev(f))) produces exact non-zero third
    derivatives through view/reshape/movedim/permute/narrow/flatten/unflatten.
    """
    tp.manual_seed(29)
    x = tp.randn(2, 3, device=device)

    def f(z):
        return (op_fn(z) ** 3).sum()

    # Check intermediate jacfwd(jacrev(f)) preserves reverse-mode graph
    x_rg = x.detach().clone().requires_grad_(True)
    hess = jacfwd(jacrev(f))(x_rg)
    assert hess.requires_grad, f"{op_name}: jacfwd(jacrev(f)) lost requires_grad"
    assert hess.grad_fn is not None, f"{op_name}: jacfwd(jacrev(f)) lost grad_fn"
    (d_hess_sum,) = tp.autograd.grad(hess.sum(), x_rg)

    if expected_diag is None:
        want_diag = tp.full((2, 3), 6.0, device=device)
    else:
        want_diag = tp.tensor(expected_diag, device=device)
    assert tp.allclose(d_hess_sum, want_diag, atol=1e-4, rtol=1e-4), (
        f"{op_name}: d(hess.sum())/dx mismatch: got {d_hess_sum.tolist()}"
    )

    # Full 3rd-order tensor via jacrev(jacfwd(jacrev(f)))
    third = jacrev(jacfwd(jacrev(f)))(x)
    assert tuple(third.shape) == (2, 3, 2, 3, 2, 3)

    expected_third = tp.zeros((2, 3, 2, 3, 2, 3), device=device)
    want_list = want_diag.tolist()
    for i in range(2):
        for j in range(3):
            expected_third[i, j, i, j, i, j] = want_list[i][j]

    assert tp.allclose(third, expected_third, atol=1e-4, rtol=1e-4), (
        f"{op_name}: jacrev(jacfwd(jacrev(f))) max diff="
        f"{(third - expected_third).abs().max().item()}"
    )


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize(
    "op_name,op_fn",
    [
        ("view", lambda z: z.view(3, 2)),
        ("reshape", lambda z: z.reshape(3, 2)),
        ("movedim_int", lambda z: z.movedim(0, 1)),
        ("movedim_list", lambda z: z.movedim([0], [1])),
        ("permute", lambda z: z.permute(1, 0)),
        ("flatten", lambda z: z.flatten()),
        ("unflatten", lambda z: z.unflatten(1, (1, 3))),
    ],
)
def test_forward_over_reverse_direct_dual_grad_on_views(device, op_name, op_fn):
    """Direct forward-over-reverse (autograd.grad(create_graph=True) inside
    dual_level) keeps tangent grad edges so differentiating the Hessian-vector
    product recovers the exact 3rd derivative.
    """
    tp.manual_seed(31)
    x = tp.randn(2, 3, device=device, requires_grad=True)
    v = tp.ones_like(x)

    with forward_ad.dual_level():
        d = forward_ad.make_dual(x, v)
        loss = (op_fn(d) ** 3).sum()
        (g,) = tp.autograd.grad(loss, d, create_graph=True)
        _, hvp = forward_ad.unpack_dual(g)
        assert hvp is not None and hvp.requires_grad, (
            f"{op_name}: HVP tangent lost requires_grad"
        )
        (g3,) = tp.autograd.grad(hvp.sum(), x)

    expected = tp.full((2, 3), 6.0, device=device)
    assert tp.allclose(g3, expected, atol=1e-4, rtol=1e-4), (
        f"{op_name}: direct 3rd derivative mismatch: got {g3.tolist()}"
    )


# ---------------------------------------------------------------------------
# 5. Same-TensorImpl* identity fast paths must never clobber AutogradMeta
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("device", DEVICES)
def test_contiguous_identity_preserves_leaf_and_grad_fn(device):
    """Identity contiguous fast paths (including 2D channels_last /
    channels_last_3d fallback, 4D already-channels_last, and C++ callers such
    as _weight_norm / flatten_dense_tensors) must never mark an input leaf as a
    view or attach ContiguousBackward onto the input's own TensorImpl.
    """
    for fmt in (tp.contiguous_format, tp.channels_last, tp.channels_last_3d, tp.preserve_format):
        x = tp.randn(3, 4, device=device, requires_grad=True)
        y = x.contiguous(memory_format=fmt)
        assert x.is_leaf, f"fmt={fmt}: leaf mutated to non-leaf"
        assert x.grad_fn is None, f"fmt={fmt}: leaf grad_fn overwritten with {x.grad_fn}"
        assert not x._is_view(), f"fmt={fmt}: leaf marked as view"
        assert y.is_leaf and y.grad_fn is None

        # First and second order autograd through y must still target leaf x.
        (g1,) = tp.autograd.grad((y * y).sum(), x, create_graph=True)
        (g2,) = tp.autograd.grad(g1.sum(), x)
        assert tp.allclose(g1, 2.0 * x, atol=1e-5, rtol=1e-5)
        assert tp.allclose(g2, tp.full_like(x, 2.0), atol=1e-5, rtol=1e-5)

    # Non-leaf already-contiguous tensor keeps its original grad_fn intact.
    base = tp.randn(3, 4, device=device, requires_grad=True)
    non_leaf = base * 3.0
    orig_gf = non_leaf.grad_fn
    assert orig_gf is not None
    y_nl = non_leaf.contiguous(memory_format=tp.channels_last)
    assert non_leaf.grad_fn is orig_gf
    assert not non_leaf._is_view()
    assert y_nl.grad_fn is orig_gf
    (gb,) = tp.autograd.grad((y_nl * 2.0).sum(), base)
    assert tp.allclose(gb, tp.full_like(base, 6.0), atol=1e-5, rtol=1e-5)

    # Non-contiguous view allocates a fresh TensorImpl and still records ContiguousBackward.
    src = tp.randn(3, 4, device=device, requires_grad=True)
    v = src.t()
    assert not v.is_contiguous()
    y_copy = v.contiguous()
    assert src.is_leaf and src.grad_fn is None and not src._is_view()
    assert y_copy.is_contiguous()
    assert y_copy.grad_fn is not None and y_copy.grad_fn is not v.grad_fn
    (g_src,) = tp.autograd.grad((y_copy * 2.0).sum(), src)
    assert tp.allclose(g_src, tp.full_like(src, 2.0), atol=1e-5, rtol=1e-5)

    # Forward AD dual on an identity contiguous path preserves primal leaf and tangent.
    x_fw = tp.randn(3, 4, device=device, requires_grad=True)
    t_fw = tp.randn(3, 4, device=device, requires_grad=True)
    with forward_ad.dual_level():
        dual = forward_ad.make_dual(x_fw, t_fw)
        out_dual = dual.contiguous(memory_format=tp.channels_last)
        primal, tangent = forward_ad.unpack_dual(out_dual)
        assert x_fw.is_leaf and x_fw.grad_fn is None and not x_fw._is_view()
        assert primal.is_leaf and primal.grad_fn is None
        assert tangent is not None and tp.allclose(tangent, t_fw)

    # C++ composite callers of ops::contiguous(leaf, kContiguous) must preserve leaves.
    v_wn = tp.randn(3, 4, device=device, requires_grad=True)
    g_wn = tp.randn(3, 1, device=device, requires_grad=True)
    if hasattr(tp._C, "_weight_norm"):
        w = tp._C._weight_norm(v_wn, g_wn, 0)
        assert v_wn.is_leaf and v_wn.grad_fn is None and not v_wn._is_view()
        assert g_wn.is_leaf and g_wn.grad_fn is None and not g_wn._is_view()
        (gv, gg) = tp.autograd.grad(w.sum(), (v_wn, g_wn))
        assert gv is not None and gg is not None

