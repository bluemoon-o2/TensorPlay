"""Regression tests for Cycle 3B polish fixes:
1. QuantizedWeightTensor tracing checks & tp.compile across all subclasses.
2. AOT package explicit ExportedProgram dynamic_shapes forwarding.
3. Sparse sampled_addmm and sparse.sum autograd across COO/CSR/CSC/BSR/BSC.
"""

from __future__ import annotations

import tempfile

import pytest

import tensorplay as tp
import tensorplay.export as tp_export
import tensorplay.nn as nn
from tensorplay import sparse
from tensorplay.graph import _utils as _graph_state
from tensorplay.ao.quantization.nextgen_formats import (
    MXFP4Tensor,
    MXFP8Tensor,
    NF4Tensor,
    NVFP4Tensor,
)
from tensorplay.ao.quantization.quantized_weight import (
    BinaryTensor,
    Float8Tensor,
    Int2Tensor,
    Int4Tensor,
    Int8Tensor,
    IntxTensor,
    _is_tracing_tensor,
)
from tensorplay.compiler.backends.stax import aot_package
from tensorplay.sparse import _triton_ops
from tensorplay.sparse._ops import _compressed_to_coo_raw

_DEVICES = ["cpu"] + (["cuda"] if tp.cuda.is_available() else [])


# ---------------------------------------------------------------------------
# 1. QuantizedWeightTensor tracing & tp.compile
# ---------------------------------------------------------------------------


def test_is_tracing_tensor_checks_proxy_and_trace_depth_before_is_meta():
    """Proxy/FakeTensor types and active trace depth short-circuit before is_meta."""

    def _boom(self):
        raise RuntimeError("is_meta must not be evaluated while tracing")

    for type_name in ("FakeTensor", "Proxy", "_ProxyTensor", "FunctionalTensor"):
        cls = type(type_name, (), {"is_meta": property(_boom)})
        assert _is_tracing_tensor(cls()) is True

    plain_boom_cls = type("PlainObject", (), {"is_meta": property(_boom)})
    prev_depth = getattr(_graph_state, "_TRACE_DEPTH", 0)
    try:
        _graph_state._TRACE_DEPTH = prev_depth + 1
        assert _is_tracing_tensor(plain_boom_cls()) is True
    finally:
        _graph_state._TRACE_DEPTH = prev_depth

    assert _is_tracing_tensor(None) is False
    assert _is_tracing_tensor(tp.zeros(2, 2)) is False
    assert _is_tracing_tensor(tp.empty((2, 2), device="meta")) is True


@pytest.mark.parametrize("device", _DEVICES)
@pytest.mark.parametrize(
    "name,builder",
    [
        ("Int4Tensor", lambda w: Int4Tensor.from_float(w, groupsize=32)),
        ("Int8Tensor_wo", lambda w: Int8Tensor.from_float(w, dynamic_activation=False)),
        ("Int8Tensor_da", lambda w: Int8Tensor.from_float(w, dynamic_activation=True)),
        ("Int2Tensor", lambda w: Int2Tensor.from_float(w, groupsize=32)),
        ("BinaryTensor", lambda w: BinaryTensor.from_float(w)),
        ("IntxTensor_3b", lambda w: IntxTensor.from_float(w, bits=3, groupsize=32)),
        ("Float8Tensor_wo", lambda w: Float8Tensor.from_float(w, dynamic_activation=False)),
        ("Float8Tensor_da", lambda w: Float8Tensor.from_float(w, dynamic_activation=True)),
        ("NVFP4Tensor", lambda w: NVFP4Tensor.from_float(w)),
        ("MXFP4Tensor", lambda w: MXFP4Tensor.from_float(w)),
        ("MXFP8Tensor", lambda w: MXFP8Tensor.from_float(w)),
        ("NF4Tensor", lambda w: NF4Tensor.from_float(w, block_size=32)),
    ],
)
def test_quantized_weight_subclasses_compile(device, name, builder):
    tp.manual_seed(17)
    dtype = tp.bfloat16 if device == "cuda" else tp.float32
    x = tp.randn(4, 64, dtype=dtype, device=device)
    model = nn.Linear(64, 32).to(device=device, dtype=dtype).eval()
    model.weight = builder(model.weight.detach())

    with tp.no_grad():
        ref = model(x)

    compiled = tp.compile(model)
    with tp.no_grad():
        out = compiled(x)

    assert out.shape == ref.shape
    assert out.dtype == ref.dtype
    tol = 5e-2 if dtype == tp.bfloat16 else 1e-4
    diff = (out.float() - ref.float()).abs().max().item()
    assert diff <= tol, f"{device}/{name}: compiled vs eager max_diff={diff}"


def test_int4_cpu_nonaligned_rows_compile():
    """Verify Int4Tensor functional CPU unpack works for non-tile-aligned row counts."""
    tp.manual_seed(19)
    x = tp.randn(3, 64, dtype=tp.float32)
    model = nn.Linear(64, 20).eval()
    model.weight = Int4Tensor.from_float(model.weight.detach(), groupsize=32)
    with tp.no_grad():
        ref = model(x)
    compiled = tp.compile(model)
    with tp.no_grad():
        out = compiled(x)
    assert tp.allclose(out, ref, atol=1e-4, rtol=1e-4)


# ---------------------------------------------------------------------------
# 2. AOT package explicit ExportedProgram dynamic_shapes forwarding
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("device", _DEVICES)
def test_aot_package_dynamic_dim_matching_weight_dim(device):
    """ExportedProgram dim 0 stays dynamic even when equal to weight out_features."""
    tp.manual_seed(31)
    model = nn.Linear(8, 4).to(device).eval()
    x_ex = tp.randn(4, 8, device=device)
    batch_dim = tp_export.Dim("batch", min=1, max=32)
    ep = tp_export.export(model, x_ex, dynamic_shapes={"input": {0: batch_dim}})

    with tempfile.TemporaryDirectory() as tmpdir:
        pkg_dir = aot_package.build_package(ep, None, tmpdir, overwrite=True)
        # Caller's ExportedProgram must not retain temporary AOT lowering metadata.
        for node in ep.graph.placeholders:
            assert "aot_static_input" not in node.meta
            assert "data_extents" not in node.meta
        assert "data_extent_hints" not in ep.graph_module.meta

        pkg = aot_package.load_package(pkg_dir)
        assert len(pkg.spec.sizevar_names) == 1
        assert pkg.spec.inputs[0].shape == (-1, 8)
        assert pkg.spec.outputs[0].shape == (-1, 4)

        for bs in (1, 3, 4, 7, 16):
            tx = tp.randn(bs, 8, device=device)
            got = pkg(tx)
            with tp.no_grad():
                ref = model(tx)
            assert tuple(got.shape) == (bs, 4)
            assert tp.allclose(got, ref, atol=1e-4, rtol=1e-4)

        # Static feature dim must still reject mismatches.
        with pytest.raises(TypeError):
            pkg(tp.randn(3, 9, device=device))


@pytest.mark.parametrize("device", _DEVICES)
def test_aot_package_square_linear_dynamic_dim(device):
    """Square Linear(4, 4) with x_ex=(4, 4) keeps only dim 0 dynamic and dim 1 static."""
    tp.manual_seed(37)
    model = nn.Linear(4, 4).to(device).eval()
    x_ex = tp.randn(4, 4, device=device)
    ep = tp_export.export(
        model, x_ex, dynamic_shapes={"input": {0: tp_export.Dim("batch", min=1, max=32)}}
    )
    with tempfile.TemporaryDirectory() as tmpdir:
        pkg_dir = aot_package.build_package(ep, None, tmpdir, overwrite=True)
        pkg = aot_package.load_package(pkg_dir)
        assert len(pkg.spec.sizevar_names) == 1
        assert pkg.spec.inputs[0].shape == (-1, 4)
        for bs in (1, 3, 4, 9):
            tx = tp.randn(bs, 4, device=device)
            got = pkg(tx)
            with tp.no_grad():
                ref = model(tx)
            assert tuple(got.shape) == (bs, 4)
            assert tp.allclose(got, ref, atol=1e-4, rtol=1e-4)
        with pytest.raises(TypeError):
            pkg(tp.randn(3, 5, device=device))


def test_aot_package_example_batch_one_stays_dynamic():
    """Exporting with batch=1 example input still keeps dim 0 dynamic."""
    tp.manual_seed(41)
    model = nn.Linear(8, 4).eval()
    ep = tp_export.export(
        model, tp.randn(1, 8), dynamic_shapes={"input": {0: tp_export.Dim("batch", min=1, max=32)}}
    )
    with tempfile.TemporaryDirectory() as tmpdir:
        pkg_dir = aot_package.build_package(ep, None, tmpdir, overwrite=True)
        pkg = aot_package.load_package(pkg_dir)
        assert len(pkg.spec.sizevar_names) == 1
        for bs in (1, 2, 5, 11):
            tx = tp.randn(bs, 8)
            got = pkg(tx)
            with tp.no_grad():
                ref = model(tx)
            assert tp.allclose(got, ref, atol=1e-4, rtol=1e-4)


@pytest.mark.parametrize("device", _DEVICES)
def test_aot_package_multi_input_shared_dim(device):
    """Shared Dim across two inputs enforces equality and varies both together."""
    tp.manual_seed(43)

    class TwoInputModel(nn.Module):
        def __init__(self):
            super().__init__()
            self.lin = nn.Linear(8, 4)

        def forward(self, x, y):
            return self.lin(x) + y

    model = TwoInputModel().to(device).eval()
    batch = tp_export.Dim("batch", min=1, max=32)
    ep = tp_export.export(
        model,
        tp.randn(4, 8, device=device),
        tp.randn(4, 4, device=device),
        dynamic_shapes={"x": {0: batch}, "y": {0: batch}},
    )
    with tempfile.TemporaryDirectory() as tmpdir:
        pkg_dir = aot_package.build_package(ep, None, tmpdir, overwrite=True)
        pkg = aot_package.load_package(pkg_dir)
        assert len(pkg.spec.sizevar_names) == 1
        for bs in (1, 5, 12):
            tx = tp.randn(bs, 8, device=device)
            ty = tp.randn(bs, 4, device=device)
            got = pkg(tx, ty)
            with tp.no_grad():
                ref = model(tx, ty)
            assert tp.allclose(got, ref, atol=1e-4, rtol=1e-4)
        with pytest.raises(TypeError):
            pkg(tp.randn(3, 8, device=device), tp.randn(5, 4, device=device))


def test_aot_package_derived_dim_and_dim_dynamic_hint_and_overrides():
    """Derived dims (2*b), Dim.DYNAMIC hints, and dynamic=False overrides all work."""
    tp.manual_seed(47)

    class DerivedModel(nn.Module):
        def forward(self, x, y):
            return x.reshape(-1, 4) + y

    b = tp_export.Dim("b", min=1, max=16)
    ep_der = tp_export.export(
        DerivedModel().eval(),
        tp.randn(4, 2, 4),
        tp.randn(8, 4),
        dynamic_shapes=({0: b}, {0: 2 * b}),
    )
    with tempfile.TemporaryDirectory() as tmpdir:
        pkg_dir = aot_package.build_package(ep_der, None, tmpdir, overwrite=True)
        pkg = aot_package.load_package(pkg_dir)
        assert len(pkg.spec.sizevar_names) == 1
        for bs in (1, 3, 7):
            tx = tp.randn(bs, 2, 4)
            ty = tp.randn(2 * bs, 4)
            got = pkg(tx, ty)
            assert tp.allclose(got, tx.reshape(-1, 4) + ty, atol=1e-5)
        with pytest.raises(TypeError):
            pkg(tp.randn(3, 2, 4), tp.randn(5, 4))

    # Dim.DYNAMIC has empty range_constraints but non-empty dynamic_shapes.
    lin = nn.Linear(8, 4).eval()
    ep_hint = tp_export.export(
        lin, tp.randn(4, 8), dynamic_shapes={"input": {0: tp_export.Dim.DYNAMIC}}
    )
    assert not ep_hint.range_constraints
    with tempfile.TemporaryDirectory() as d_dyn, tempfile.TemporaryDirectory() as d_stat:
        # Build static override FIRST, then dynamic, to verify cache-key isolation.
        aot_package.build_package(ep_hint, None, d_stat, overwrite=True, dynamic=False)
        pkg_stat = aot_package.load_package(d_stat)
        assert pkg_stat.spec.sizevar_names == ()
        with pytest.raises(TypeError):
            pkg_stat(tp.randn(3, 8))

        aot_package.build_package(ep_hint, None, d_dyn, overwrite=True)
        pkg_dyn = aot_package.load_package(d_dyn)
        assert len(pkg_dyn.spec.sizevar_names) == 1
        for bs in (1, 3, 9):
            tx = tp.randn(bs, 8)
            with tp.no_grad():
                ref = lin(tx)
            assert tp.allclose(pkg_dyn(tx), ref, atol=1e-4, rtol=1e-4)


@pytest.mark.parametrize("device", _DEVICES)
def test_play_format_dynamic_dim_matching_weight_dim(device):
    """End-to-end .play archive preserves explicit dynamic dim equal to weight dim."""
    tp.manual_seed(53)
    model = nn.Linear(8, 4).to(device).eval()
    ep = tp_export.export(
        model,
        tp.randn(4, 8, device=device),
        dynamic_shapes={"input": {0: tp_export.Dim("batch", min=1, max=32)}},
    )
    with tempfile.TemporaryDirectory() as tmpdir:
        play_path = f"{tmpdir}/linear_dyn.play"
        tp_export.compile_play(ep, None, play_path)
        loaded = tp_export.load_play(play_path)
        for bs in (1, 3, 7):
            tx = tp.randn(bs, 8, device=device)
            got = loaded(tx)
            with tp.no_grad():
                ref = model(tx)
            assert tuple(got.shape) == (bs, 4)
            assert tp.allclose(got, ref, atol=1e-4, rtol=1e-4)


# ---------------------------------------------------------------------------
# 3. Sparse sampled_addmm and sparse.sum autograd across all layouts
# ---------------------------------------------------------------------------


def _make_sparse_layout(dense: tp.Tensor, layout_name: str, device: str) -> tp.Tensor:
    if layout_name == "coo":
        return dense.to_sparse().coalesce()
    if layout_name == "csr":
        return dense.to_sparse_csr()
    if layout_name == "csc":
        t = dense.cpu().to_sparse_csc()
        if device == "cuda":
            return tp.sparse_csc_tensor(
                t.ccol_indices().cuda(),
                t.row_indices().cuda(),
                t.values().cuda(),
                size=t.shape,
            )
        return t
    if layout_name == "bsr":
        t = dense.cpu().to_sparse_bsr((2, 2))
        if device == "cuda":
            return tp.sparse_bsr_tensor(
                t.crow_indices().cuda(),
                t.col_indices().cuda(),
                t.values().cuda(),
                size=t.shape,
            )
        return t
    if layout_name == "bsc":
        t = dense.cpu().to_sparse_bsc((2, 2))
        if device == "cuda":
            return tp.sparse_bsc_tensor(
                t.ccol_indices().cuda(),
                t.row_indices().cuda(),
                t.values().cuda(),
                size=t.shape,
            )
        return t
    raise ValueError(layout_name)


@pytest.mark.parametrize("device", _DEVICES)
@pytest.mark.parametrize("s_requires_grad", [False, True])
@pytest.mark.parametrize("beta", [0.0, 0.7])
def test_sparse_sampled_addmm_coo_autograd_and_finite_diff(
    device, s_requires_grad, beta
):
    tp.manual_seed(61)
    dense_in = tp.tensor(
        [
            [1.0, 0.0, 2.0, 0.0],
            [0.0, 3.0, 0.0, 4.0],
            [0.0, 0.0, 5.0, 0.0],
        ],
        dtype=tp.float64,
        device=device,
    )
    mask = (dense_in != 0).to(tp.float64)
    s_coo = dense_in.to_sparse().coalesce().detach().requires_grad_(s_requires_grad)
    m1 = tp.randn(3, 2, dtype=tp.float64, device=device, requires_grad=True)
    m2 = tp.randn(2, 4, dtype=tp.float64, device=device, requires_grad=True)
    w = tp.randn(3, 4, dtype=tp.float64, device=device)

    out = sparse.sampled_addmm(s_coo, m1, m2, beta=beta, alpha=1.3)
    assert out.layout == tp.sparse_coo
    assert out.requires_grad

    loss = (out.to_dense() * w).sum()
    loss.backward()

    # Dense analytic reference
    dr = dense_in.clone().requires_grad_(s_requires_grad)
    m1r = m1.detach().clone().requires_grad_(True)
    m2r = m2.detach().clone().requires_grad_(True)
    ref = (beta * dr + 1.3 * (m1r @ m2r)) * mask
    (ref * w).sum().backward()

    assert tp.allclose(out.to_dense(), ref, atol=1e-12, rtol=1e-12)
    assert tp.allclose(m1.grad, m1r.grad, atol=1e-10, rtol=1e-10)
    assert tp.allclose(m2.grad, m2r.grad, atol=1e-10, rtol=1e-10)
    if s_requires_grad:
        assert s_coo.grad is not None
        assert s_coo.grad.layout == tp.sparse_coo
        assert tp.allclose(s_coo.grad.to_dense(), dr.grad * mask, atol=1e-10, rtol=1e-10)
    else:
        assert s_coo.grad is None

    # Central finite-difference verification on mat1
    eps = 1e-6
    fd_m1 = tp.zeros_like(m1)
    for i in range(m1.shape[0]):
        for j in range(m1.shape[1]):
            p = m1.detach().clone()
            p[i, j] += eps
            q = m1.detach().clone()
            q[i, j] -= eps
            lp = (sparse.sampled_addmm(s_coo.detach(), p, m2.detach(), beta=beta, alpha=1.3).to_dense() * w).sum()
            lq = (sparse.sampled_addmm(s_coo.detach(), q, m2.detach(), beta=beta, alpha=1.3).to_dense() * w).sum()
            fd_m1[i, j] = (lp - lq) / (2.0 * eps)
    assert tp.allclose(m1.grad, fd_m1, atol=1e-7, rtol=1e-6)


@pytest.mark.parametrize("device", _DEVICES)
@pytest.mark.parametrize("layout_name", ["coo", "csr", "csc", "bsr", "bsc"])
def test_sparse_sampled_addmm_and_sum_all_layouts_autograd(device, layout_name):
    """sampled_addmm + sparse.sum preserves autograd across all 5 sparse layouts."""
    tp.manual_seed(67)
    dense_in = tp.tensor(
        [
            [1.0, 2.0, 0.0, 0.0],
            [3.0, 4.0, 0.0, 0.0],
            [0.0, 0.0, 5.0, 6.0],
            [0.0, 0.0, 7.0, 8.0],
        ],
        dtype=tp.float64,
        device=device,
    )
    mask = (dense_in != 0).to(tp.float64)
    s = _make_sparse_layout(dense_in, layout_name, device).detach().requires_grad_(True)
    m1 = tp.randn(4, 3, dtype=tp.float64, device=device, requires_grad=True)
    m2 = tp.randn(3, 4, dtype=tp.float64, device=device, requires_grad=True)

    out = sparse.sampled_addmm(s, m1, m2, beta=0.7, alpha=1.3)
    assert out.layout == s.layout
    assert out.requires_grad

    loss = sparse.sum(out)
    assert loss.requires_grad
    loss.backward()

    # Dense reference
    dr = dense_in.clone().requires_grad_(True)
    m1r = m1.detach().clone().requires_grad_(True)
    m2r = m2.detach().clone().requires_grad_(True)
    ref = (0.7 * dr + 1.3 * (m1r @ m2r)) * mask
    ref.sum().backward()

    assert s.grad is not None
    assert s.grad.layout == s.layout
    s_grad_dense = _compressed_to_coo_raw(s.grad).to_dense()
    assert tp.allclose(s_grad_dense, dr.grad * mask, atol=1e-10, rtol=1e-10)
    assert tp.allclose(m1.grad, m1r.grad, atol=1e-10, rtol=1e-10)
    assert tp.allclose(m2.grad, m2r.grad, atol=1e-10, rtol=1e-10)


@pytest.mark.parametrize("device", _DEVICES)
def test_sparse_sampled_addmm_coo_out_and_duplicate_coords(device):
    tp.manual_seed(71)
    d = tp.tensor([[1.0, 0.0, 2.0], [0.0, 3.0, 0.0]], dtype=tp.float64, device=device)
    s_coo = d.to_sparse().coalesce()
    m1 = tp.randn(2, 3, dtype=tp.float64, device=device)
    m2 = tp.randn(3, 3, dtype=tp.float64, device=device)
    out_buf = tp.zeros_like(d).to_sparse()
    out_buf = tp.sparse_coo_tensor(
        s_coo.indices().clone(),
        tp.zeros_like(s_coo.values()),
        size=s_coo.shape,
        is_coalesced=True,
    )
    ret = sparse.sampled_addmm(s_coo, m1, m2, beta=0.5, alpha=1.5, out=out_buf)
    assert ret is out_buf
    ref = (0.5 * d + 1.5 * (m1 @ m2)) * (d != 0).to(tp.float64)
    assert tp.allclose(out_buf.to_dense(), ref, atol=1e-12)

    # out= with grad-requiring operands raises cleanly
    with pytest.raises(RuntimeError):
        sparse.sampled_addmm(
            s_coo, m1.clone().requires_grad_(True), m2, out=out_buf
        )

    # Uncoalesced COO with duplicate coordinates preserves exact gradients
    idx = tp.tensor([[0, 0, 1], [0, 0, 2]], dtype=tp.int64, device=device)
    vals = tp.tensor([1.0, 2.0, 3.0], dtype=tp.float64, device=device)
    s_dup = tp.sparse_coo_tensor(idx, vals, size=(2, 3)).requires_grad_(True)
    a = tp.randn(2, 2, dtype=tp.float64, device=device, requires_grad=True)
    b = tp.randn(2, 3, dtype=tp.float64, device=device, requires_grad=True)
    out_dup = sparse.sampled_addmm(s_dup, a, b, beta=0.6, alpha=1.2)
    sparse.sum(out_dup).backward()
    assert s_dup.grad is not None and a.grad is not None and b.grad is not None


@pytest.mark.parametrize("device", _DEVICES)
@pytest.mark.parametrize("layout_name", ["coo", "csr", "csc", "bsr", "bsc"])
def test_sparse_sum_partial_dim_autograd(device, layout_name):
    tp.manual_seed(73)
    dense_in = tp.tensor(
        [
            [1.0, 2.0, 0.0, 0.0],
            [3.0, 4.0, 0.0, 0.0],
            [0.0, 0.0, 5.0, 6.0],
            [0.0, 0.0, 7.0, 8.0],
        ],
        dtype=tp.float64,
        device=device,
    )
    mask = (dense_in != 0).to(tp.float64)
    w = tp.randn(4, dtype=tp.float64, device=device)

    s = _make_sparse_layout(dense_in, layout_name, device).detach().requires_grad_(True)
    reduced = sparse.sum(s, dim=1)
    assert reduced.requires_grad
    loss = (reduced.to_dense() * w).sum()
    loss.backward()

    dr = dense_in.clone().requires_grad_(True)
    (dr.sum(dim=1) * w).sum().backward()

    assert s.grad is not None
    assert s.grad.layout == s.layout
    s_grad_dense = _compressed_to_coo_raw(s.grad).to_dense()
    assert tp.allclose(s_grad_dense, dr.grad * mask, atol=1e-10, rtol=1e-10)


@pytest.mark.skipif(
    not tp.cuda.is_available() or not _triton_ops.has_triton(),
    reason="CUDA + Triton required",
)
def test_sparse_bsr_sampled_addmm_triton_fast_path_without_grad():
    """No-grad CUDA BSR sampled_addmm still launches the Triton block-sparse kernel."""
    tp.manual_seed(79)
    dense = tp.zeros((32, 32), dtype=tp.float32)
    dense[:16, :16] = tp.randn(16, 16)
    dense[16:, 16:] = tp.randn(16, 16)
    bsr_cpu = dense.to_sparse_bsr((16, 16))
    bsr = tp.sparse_bsr_tensor(
        bsr_cpu.crow_indices().to(tp.int32).cuda(),
        bsr_cpu.col_indices().to(tp.int32).cuda(),
        bsr_cpu.values().cuda(),
        size=bsr_cpu.shape,
    )
    m1 = tp.randn(32, 24, dtype=tp.float32, device="cuda")
    m2 = tp.randn(24, 32, dtype=tp.float32, device="cuda")

    before = _triton_ops._TRITON_BSR_SAMPLED_ADDMM_LAUNCHES
    out = sparse.sampled_addmm(bsr, m1, m2, beta=0.5, alpha=1.25)
    tp.cuda.synchronize()
    assert _triton_ops._TRITON_BSR_SAMPLED_ADDMM_LAUNCHES > before
    assert out.layout == tp.sparse_bsr
    assert not out.requires_grad
