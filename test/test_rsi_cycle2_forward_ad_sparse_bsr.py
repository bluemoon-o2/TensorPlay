"""Tests for Forward AD expansion, sparse/jagged autograd, Triton BSR kernels, and compressed sparse ops."""

from __future__ import annotations

import pytest
import tensorplay as tp
from tensorplay import sparse
from tensorplay.autograd import forward_ad as fwAD
from tensorplay.sparse import _triton_ops


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _make_random_bsr(
    m: int,
    k: int,
    blocksize: tuple[int, int],
    *,
    batch_shape: tuple[int, ...] = (),
    density: float = 0.5,
    dtype=tp.float32,
    device: str = "cuda",
    seed: int = 0,
):
    """Build a random BSR tensor and its exact dense reference (float32)."""
    tp.manual_seed(seed)
    bm, bk = blocksize
    mb, kb = m // bm, k // bk
    total_blocks = mb * kb
    n_keep = max(1, int(round(total_blocks * density)))
    # Use a deterministic per-batch mask with equal nnz across batches.
    batch_count = 1
    for d in batch_shape:
        batch_count *= d

    crow_list = []
    col_list = []
    val_list = []
    dense_list = []
    for b in range(batch_count):
        perm = tp.randperm(total_blocks)[:n_keep].tolist()
        perm_set = set(perm)
        crow = [0]
        cols = []
        blocks = []
        dense_b = tp.zeros((m, k), dtype=dtype, device="cpu")
        for r in range(mb):
            for c in range(kb):
                if r * kb + c in perm_set:
                    cols.append(c)
                    blk = tp.randn((bm, bk), dtype=tp.float32).to(dtype)
                    blocks.append(blk)
                    dense_b[r * bm : (r + 1) * bm, c * bk : (c + 1) * bk] = blk
            crow.append(len(cols))
        crow_list.append(crow)
        col_list.append(cols)
        val_list.append(tp.stack(blocks, dim=0))
        dense_list.append(dense_b)

    crow_t = tp.tensor(crow_list, dtype=tp.int32, device=device).reshape(*batch_shape, mb + 1)
    col_t = tp.tensor(col_list, dtype=tp.int32, device=device).reshape(*batch_shape, n_keep)
    vals_t = tp.stack(val_list, dim=0).to(device).reshape(*batch_shape, n_keep, bm, bk)
    dense_t = tp.stack(dense_list, dim=0).to(device).reshape(*batch_shape, m, k)
    bsr = tp.sparse_bsr_tensor(crow_t, col_t, vals_t, size=(*batch_shape, m, k))
    return bsr, dense_t


def _tols(dtype):
    if dtype == tp.float16:
        return dict(atol=5e-2, rtol=2e-2)
    if dtype == tp.bfloat16:
        return dict(atol=1e-1, rtol=5e-2)
    return dict(atol=1e-4, rtol=1e-4)


def _check_jvp_fd(fn, primals, tangents, eps=1e-6, atol=1e-4, rtol=1e-4):
    """Compare forward-AD JVP against central finite differences."""
    with fwAD.dual_level():
        duals = [fwAD.make_dual(p, t) for p, t in zip(primals, tangents)]
        out = fn(*duals)
        primal_out, tangent_out = fwAD.unpack_dual(out)
    assert tangent_out is not None, "Expected defined forward tangent"
    plus = fn(*[p + eps * t for p, t in zip(primals, tangents)])
    minus = fn(*[p - eps * t for p, t in zip(primals, tangents)])
    fd = (plus - minus) / (2.0 * eps)
    assert tp.allclose(tangent_out, fd, atol=atol, rtol=rtol), (
        f"JVP mismatch: max diff={(tangent_out - fd).abs().max().item()}"
    )
    return primal_out, tangent_out


# ---------------------------------------------------------------------------
# 1. Real Triton BSR Kernels (CUDA + CPU fallback)
# ---------------------------------------------------------------------------

@pytest.mark.skipif(not tp.cuda.is_available() or not _triton_ops.has_triton(), reason="CUDA + Triton required")
@pytest.mark.parametrize("blocksize", [(16, 16), (32, 32)])
@pytest.mark.parametrize("dtype", [tp.float16, tp.bfloat16, tp.float32])
@pytest.mark.parametrize("n_cols", [48, 50, 64])
def test_bsr_triton_mm_unbatched(blocksize, dtype, n_cols):
    m, k = 64, 64
    bsr, dense_a = _make_random_bsr(m, k, blocksize, density=0.5, dtype=dtype, device="cuda", seed=11)
    rhs = tp.randn((k, n_cols), dtype=tp.float32, device="cuda").to(dtype)

    before = _triton_ops._TRITON_BSR_MM_LAUNCHES
    out = _triton_ops.bsr_scatter_mm(bsr, rhs)
    tp.cuda.synchronize()
    after = _triton_ops._TRITON_BSR_MM_LAUNCHES
    assert after > before, "Expected real Triton BSR matmul kernel to launch on CUDA"

    ref = (dense_a.float() @ rhs.float()).to(dtype)
    assert out.shape == (m, n_cols)
    assert out.dtype == dtype
    assert tp.allclose(out.float(), ref.float(), **_tols(dtype))


@pytest.mark.skipif(not tp.cuda.is_available() or not _triton_ops.has_triton(), reason="CUDA + Triton required")
@pytest.mark.parametrize("blocksize", [(16, 16), (32, 32)])
@pytest.mark.parametrize("dtype", [tp.float16, tp.bfloat16, tp.float32])
def test_bsr_triton_addmm_batched_and_epilogue(blocksize, dtype):
    batch, m, k, n = 3, 64, 64, 48
    bsr, dense_a = _make_random_bsr(
        m, k, blocksize, batch_shape=(batch,), density=0.5, dtype=dtype, device="cuda", seed=23
    )
    rhs = tp.randn((batch, k, n), dtype=tp.float32, device="cuda").to(dtype)
    bias = tp.randn((batch, m, n), dtype=tp.float32, device="cuda").to(dtype)
    left_alpha = tp.randn((batch, m), dtype=tp.float32, device="cuda").to(dtype)
    right_alpha = tp.randn((batch, n), dtype=tp.float32, device="cuda").to(dtype)

    before = _triton_ops._TRITON_BSR_MM_LAUNCHES
    out = _triton_ops.bsr_dense_addmm(
        bias,
        bsr,
        rhs,
        beta=0.75,
        alpha=1.25,
        left_alpha=left_alpha,
        right_alpha=right_alpha,
    )
    tp.cuda.synchronize()
    assert _triton_ops._TRITON_BSR_MM_LAUNCHES > before

    ref = (
        0.75 * bias.float()
        + left_alpha.float().unsqueeze(-1)
        * (1.25 * tp.bmm(dense_a.float(), rhs.float()))
        * right_alpha.float().unsqueeze(-2)
    ).to(dtype)
    assert out.shape == (batch, m, n)
    assert tp.allclose(out.float(), ref.float(), **_tols(dtype))


@pytest.mark.skipif(not tp.cuda.is_available() or not _triton_ops.has_triton(), reason="CUDA + Triton required")
def test_bsr_triton_broadcast_batch_and_out():
    m, k, n = 32, 32, 32
    bsr_2d, dense_a = _make_random_bsr(m, k, (16, 16), density=0.5, dtype=tp.float32, device="cuda", seed=31)
    rhs_3d = tp.randn((4, k, n), dtype=tp.float32, device="cuda")
    out_buf = tp.empty((4, m, n), dtype=tp.float32, device="cuda")

    before = _triton_ops._TRITON_BSR_MM_LAUNCHES
    ret = _triton_ops.bsr_scatter_mm(bsr_2d, rhs_3d, out=out_buf)
    tp.cuda.synchronize()
    assert ret.data_ptr() == out_buf.data_ptr()
    assert _triton_ops._TRITON_BSR_MM_LAUNCHES > before

    ref = dense_a.unsqueeze(0).expand(4, m, k) @ rhs_3d
    assert tp.allclose(out_buf, ref, atol=1e-4, rtol=1e-4)

    # Verify broadcast_batch_dims_bsr explicitly broadcasts batch dims.
    bsr_bc = _triton_ops.broadcast_batch_dims_bsr("test", bsr_2d, rhs_3d)
    assert tuple(bsr_bc.shape) == (4, m, k)
    assert tuple(bsr_bc.values().shape) == (4, bsr_2d._nnz(), 16, 16)


@pytest.mark.skipif(not tp.cuda.is_available() or not _triton_ops.has_triton(), reason="CUDA + Triton required")
@pytest.mark.parametrize("blocksize", [(16, 16), (32, 32)])
@pytest.mark.parametrize("dtype", [tp.float16, tp.bfloat16, tp.float32])
@pytest.mark.parametrize("beta", [0.0, 0.6])
def test_bsr_triton_sampled_addmm(blocksize, dtype, beta):
    m, k, n = 64, 37, 64
    bsr, dense_in = _make_random_bsr(m, n, blocksize, density=0.5, dtype=dtype, device="cuda", seed=41)
    mat1 = tp.randn((m, k), dtype=tp.float32, device="cuda").to(dtype)
    mat2 = tp.randn((k, n), dtype=tp.float32, device="cuda").to(dtype)

    before = _triton_ops._TRITON_BSR_SAMPLED_ADDMM_LAUNCHES
    out = sparse.sampled_addmm(bsr, mat1, mat2, beta=beta, alpha=1.3)
    tp.cuda.synchronize()
    assert _triton_ops._TRITON_BSR_SAMPLED_ADDMM_LAUNCHES > before
    assert out.layout == tp.sparse_bsr
    assert out.shape == bsr.shape

    ref_full = beta * dense_in.float() + 1.3 * (mat1.float() @ mat2.float())
    out_dense = _triton_ops._bsr_to_dense_generic(out).float()
    mask = _triton_ops._bsr_to_dense_generic(
        tp.sparse_bsr_tensor(
            bsr.crow_indices(),
            bsr.col_indices(),
            tp.ones_like(bsr.values()),
            size=bsr.shape,
        )
    ).float()
    assert tp.allclose(out_dense, ref_full * mask, **_tols(dtype))


@pytest.mark.skipif(not tp.cuda.is_available() or not _triton_ops.has_triton(), reason="CUDA + Triton required")
def test_bsr_triton_sampled_addmm_batched():
    batch, m, k, n = 2, 32, 48, 32
    bsr, dense_in = _make_random_bsr(
        m, n, (16, 16), batch_shape=(batch,), density=0.75, dtype=tp.float32, device="cuda", seed=51
    )
    mat1 = tp.randn((batch, m, k), dtype=tp.float32, device="cuda")
    mat2 = tp.randn((batch, k, n), dtype=tp.float32, device="cuda")

    before = _triton_ops._TRITON_BSR_SAMPLED_ADDMM_LAUNCHES
    out = _triton_ops.sampled_addmm(bsr, mat1, mat2, beta=0.5, alpha=2.0)
    tp.cuda.synchronize()
    assert _triton_ops._TRITON_BSR_SAMPLED_ADDMM_LAUNCHES > before

    ref_full = 0.5 * dense_in + 2.0 * tp.bmm(mat1, mat2)
    out_dense = _triton_ops._bsr_to_dense_generic(out)
    mask = _triton_ops._bsr_to_dense_generic(
        tp.sparse_bsr_tensor(
            bsr.crow_indices(),
            bsr.col_indices(),
            tp.ones_like(bsr.values()),
            size=bsr.shape,
        )
    )
    assert tp.allclose(out_dense, ref_full * mask, atol=1e-4, rtol=1e-4)


def test_bsr_cpu_fallbacks():
    bsr, dense_a = _make_random_bsr(8, 8, (2, 2), density=0.5, dtype=tp.float64, device="cpu", seed=61)
    rhs = tp.randn((8, 6), dtype=tp.float64)
    bias = tp.randn((8, 6), dtype=tp.float64)
    mm_out = _triton_ops.bsr_scatter_mm(bsr, rhs)
    assert tp.allclose(mm_out, dense_a @ rhs, atol=1e-12)
    addmm_out = _triton_ops.bsr_dense_addmm(bias, bsr, rhs, beta=0.5, alpha=2.0)
    assert tp.allclose(addmm_out, 0.5 * bias + 2.0 * (dense_a @ rhs), atol=1e-12)

    m1 = tp.randn((8, 5), dtype=tp.float64)
    m2 = tp.randn((5, 8), dtype=tp.float64)
    s_out = sparse.sampled_addmm(bsr, m1, m2, beta=0.25, alpha=1.5)
    assert s_out.layout == tp.sparse_bsr
    mask = tp.sparse_bsr_tensor(
        bsr.crow_indices(), bsr.col_indices(), tp.ones_like(bsr.values()), size=bsr.shape
    ).to_dense()
    ref = (0.25 * dense_a + 1.5 * (m1 @ m2)) * mask
    assert tp.allclose(s_out.to_dense(), ref, atol=1e-12)


# ---------------------------------------------------------------------------
# 2. Compressed Sparse Ops in tensorplay.sparse (CSR / CSC / BSR / BSC)
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("layout_name", ["csr", "csc", "bsr", "bsc"])
def test_sparse_ops_compressed_cpu(layout_name):
    tp.manual_seed(71)
    d1 = tp.tensor(
        [
            [1.0, 2.0, 0.0, 0.0],
            [3.0, 4.0, 0.0, 0.0],
            [0.0, 0.0, 5.0, 6.0],
            [0.0, 0.0, 7.0, 8.0],
        ],
        dtype=tp.float32,
    )
    d2 = tp.tensor(
        [
            [0.5, -1.0, 0.0, 0.0],
            [2.0, 0.5, 0.0, 0.0],
            [0.0, 0.0, 1.5, -2.0],
            [0.0, 0.0, 0.5, 1.0],
        ],
        dtype=tp.float32,
    )

    def to_layout(t):
        if layout_name == "csr":
            return t.to_sparse_csr()
        if layout_name == "csc":
            return t.to_sparse_csc()
        if layout_name == "bsr":
            return t.to_sparse_bsr((2, 2))
        return t.to_sparse_bsc((2, 2))

    s1, s2 = to_layout(d1), to_layout(d2)

    # add
    s_add = sparse.add(s1, s2)
    assert s_add.layout == s1.layout
    assert tp.allclose(s_add.to_dense(), d1 + d2)

    # mul
    s_mul = sparse.mul(s1, s2)
    assert s_mul.layout == s1.layout
    assert tp.allclose(s_mul.to_dense(), d1 * d2)

    # sum (full & dim)
    assert tp.allclose(sparse.sum(s1), d1.sum())
    assert tp.allclose(sparse.sum(s1, dim=1).to_dense(), d1.sum(dim=1))

    # softmax & log_softmax
    s_sm = sparse.softmax(s1, dim=1)
    assert s_sm.layout == s1.layout
    ref_sm = sparse.softmax(d1.to_sparse(), dim=1).to_dense()
    assert tp.allclose(s_sm.to_dense(), ref_sm, atol=1e-5)

    s_lsm = sparse.log_softmax(s1, dim=1)
    assert s_lsm.layout == s1.layout
    ref_lsm = sparse.log_softmax(d1.to_sparse(), dim=1).to_dense()
    assert tp.allclose(s_lsm.to_dense(), ref_lsm, atol=1e-5)

    # mm & addmm
    rhs = tp.randn((4, 3), dtype=tp.float32)
    bias = tp.randn((4, 3), dtype=tp.float32)
    assert tp.allclose(sparse.mm(s1, rhs), d1 @ rhs, atol=1e-5)
    assert tp.allclose(
        sparse.addmm(bias, s1, rhs, beta=0.5, alpha=1.5),
        0.5 * bias + 1.5 * (d1 @ rhs),
        atol=1e-5,
    )

    # sampled_addmm
    m1 = tp.randn((4, 3), dtype=tp.float32)
    m2 = tp.randn((3, 4), dtype=tp.float32)
    s_sa = sparse.sampled_addmm(s1, m1, m2, beta=0.5, alpha=1.25)
    assert s_sa.layout == s1.layout
    mask = (d1 != 0).to(tp.float32)
    assert tp.allclose(s_sa.to_dense(), (0.5 * d1 + 1.25 * (m1 @ m2)) * mask, atol=1e-5)


@pytest.mark.skipif(not tp.cuda.is_available() or not _triton_ops.has_triton(), reason="CUDA + Triton required")
def test_sparse_ops_cuda_bsr_routes_to_triton():
    m, k, n = 32, 32, 32
    bsr, dense_a = _make_random_bsr(m, k, (16, 16), density=0.5, dtype=tp.float16, device="cuda", seed=81)
    rhs = tp.randn((k, n), dtype=tp.float32, device="cuda").to(tp.float16)
    bias = tp.randn((m, n), dtype=tp.float32, device="cuda").to(tp.float16)

    before = _triton_ops._TRITON_BSR_MM_LAUNCHES
    mm_out = sparse.mm(bsr, rhs)
    addmm_out = sparse.addmm(bias, bsr, rhs, beta=0.5, alpha=1.5)
    tp.cuda.synchronize()
    assert _triton_ops._TRITON_BSR_MM_LAUNCHES >= before + 2

    ref_mm = (dense_a.float() @ rhs.float()).to(tp.float16)
    ref_addmm = (0.5 * bias.float() + 1.5 * (dense_a.float() @ rhs.float())).to(tp.float16)
    assert tp.allclose(mm_out.float(), ref_mm.float(), **_tols(tp.float16))
    assert tp.allclose(addmm_out.float(), ref_addmm.float(), **_tols(tp.float16))


# ---------------------------------------------------------------------------
# 3. Forward AD Finite-Difference Verification (~35+ newly added ops)
# ---------------------------------------------------------------------------

def test_forward_ad_elementwise_trig_special_exp_activations():
    tp.manual_seed(101)
    # Domain (-0.7, 0.7) safe for acos, asin, atanh, erfinv, etc.
    x_unit = tp.tensor([-0.6, -0.25, 0.15, 0.55], dtype=tp.float64)
    dx_unit = tp.tensor([0.3, -0.4, 0.5, -0.2], dtype=tp.float64)
    # Positive domain > 1.2 safe for acosh, log*, rsqrt, reciprocal, digamma, polygamma
    x_pos = tp.tensor([1.3, 1.8, 2.4, 3.1], dtype=tp.float64)
    dx_pos = tp.tensor([0.2, -0.3, 0.4, -0.1], dtype=tp.float64)
    # Open (0, 1) domain for logit
    x_prob = tp.tensor([0.15, 0.35, 0.65, 0.85], dtype=tp.float64)
    dx_prob = tp.tensor([0.1, -0.2, 0.3, -0.15], dtype=tp.float64)

    unary_cases = [
        (tp.acos, x_unit, dx_unit),
        (tp.acosh, x_pos, dx_pos),
        (tp.asin, x_unit, dx_unit),
        (tp.asinh, x_unit, dx_unit),
        (tp.atan, x_unit, dx_unit),
        (tp.atanh, x_unit, dx_unit),
        (tp.cosh, x_unit, dx_unit),
        (tp.sinh, x_unit, dx_unit),
        (tp.tan, x_unit, dx_unit),
        (tp.sinc, x_unit, dx_unit),
        (tp.deg2rad, x_unit, dx_unit),
        (tp.rad2deg, x_unit, dx_unit),
        (tp.erf, x_unit, dx_unit),
        (tp.erfc, x_unit, dx_unit),
        (tp.erfinv, x_unit, dx_unit),
        (tp.lgamma, x_pos, dx_pos),
        (tp.digamma, x_pos, dx_pos),
        (tp.i0, x_pos, dx_pos),
        (lambda t: tp.polygamma(1, t), x_pos, dx_pos),
        (tp.exp2, x_unit, dx_unit),
        (tp.expm1, x_unit, dx_unit),
        (tp.log10, x_pos, dx_pos),
        (tp.log1p, x_pos, dx_pos),
        (tp.log2, x_pos, dx_pos),
        (tp.logit, x_prob, dx_prob),
        (tp.rsqrt, x_pos, dx_pos),
        (tp.reciprocal, x_pos, dx_pos),
        (tp.square, x_unit, dx_unit),
        (lambda t: tp.pow(2.5, t), x_unit, dx_unit),
        (lambda t: tp.rsub(t, 3.0, alpha=2.0), x_unit, dx_unit),
        (lambda t: tp.clamp(t, -0.4, 0.4), x_unit, dx_unit),
        (tp.nan_to_num, x_unit, dx_unit),
        (tp.nn.functional.celu, x_unit, dx_unit),
        (tp.nn.functional.elu, x_unit, dx_unit),
        (tp.nn.functional.gelu, x_unit, dx_unit),
        (tp.nn.functional.hardshrink, x_pos, dx_pos),
        (tp.nn.functional.hardsigmoid, x_unit, dx_unit),
        (tp.nn.functional.hardswish, x_unit, dx_unit),
        (tp.nn.functional.hardtanh, x_unit, dx_unit),
        (tp.nn.functional.leaky_relu, x_unit, dx_unit),
        (tp.nn.functional.mish, x_unit, dx_unit),
        (tp.nn.functional.silu, x_unit, dx_unit),
        (tp.nn.functional.softplus, x_unit, dx_unit),
        (tp.nn.functional.softshrink, x_pos, dx_pos),
        (lambda t: tp.nn.functional.threshold(t, 0.0, 0.0), x_unit, dx_unit),
    ]
    for fn, p, t in unary_cases:
        _check_jvp_fd(fn, [p], [t])


def test_forward_ad_linear_structural_pooling_upsample():
    tp.manual_seed(102)
    x = tp.randn((3, 4), dtype=tp.float64)
    dx = tp.randn_like(x)
    idx_gather = tp.tensor([[0, 2], [3, 1], [1, 0]], dtype=tp.int64)
    idx_sel = tp.tensor([2, 0, 2], dtype=tp.int64)
    mask = tp.tensor([[True, False, True, False], [False, True, False, True], [True, True, False, False]])

    _check_jvp_fd(lambda t: tp.diagonal(t), [x], [dx])
    _check_jvp_fd(lambda t: tp.flip(t, [0, 1]), [x], [dx])
    _check_jvp_fd(lambda t: tp.gather(t, 1, idx_gather), [x], [dx])
    _check_jvp_fd(lambda t: tp.index_select(t, 0, idx_sel), [x], [dx])
    _check_jvp_fd(lambda t: tp.masked_select(t, mask), [x], [dx])
    _check_jvp_fd(lambda t: t.repeat(2, 3), [x], [dx])
    _check_jvp_fd(lambda t: tp.rot90(t, 1, [0, 1]), [x], [dx])
    _check_jvp_fd(lambda t: tp.tril(t), [x], [dx])
    _check_jvp_fd(lambda t: tp.triu(t), [x], [dx])
    _check_jvp_fd(lambda t: t.unfold(1, 2, 1), [x], [dx])
    _check_jvp_fd(lambda t: tp.diag_embed(t), [x], [dx])
    _check_jvp_fd(lambda t: tp.mean(t, dim=[1], keepdim=True), [x], [dx])
    _check_jvp_fd(lambda t: tp.cumsum(t, dim=1), [x], [dx])
    _check_jvp_fd(lambda t: tp.trace(t[:3, :3]), [x], [dx])

    w_emb = tp.randn((5, 4), dtype=tp.float64)
    dw_emb = tp.randn_like(w_emb)
    e_idx = tp.tensor([0, 3, 1, 3], dtype=tp.int64)
    _check_jvp_fd(lambda w: tp.nn.functional.embedding(e_idx, w), [w_emb], [dw_emb])

    img = tp.randn((1, 4, 6, 6), dtype=tp.float64)
    dimg = tp.randn_like(img)
    _check_jvp_fd(lambda t: tp.nn.functional.avg_pool2d(t, 2), [img], [dimg])
    _check_jvp_fd(lambda t: tp.nn.functional.pixel_shuffle(t, 2), [img], [dimg])
    _check_jvp_fd(lambda t: tp.nn.functional.pixel_unshuffle(t, 2), [img], [dimg])
    _check_jvp_fd(lambda t: tp.nn.functional.channel_shuffle(t, 2), [img], [dimg])
    _check_jvp_fd(
        lambda t: tp._C.upsample_bilinear2d(t, [8, 8], False), [img], [dimg]
    )
    _check_jvp_fd(
        lambda t: tp.nn.functional.pad(t, (1, 1, 1, 1), mode="reflect"), [img], [dimg]
    )
    _check_jvp_fd(
        lambda t: tp.nn.functional.pad(t, (1, 1, 1, 1), mode="replicate"), [img], [dimg]
    )
    _check_jvp_fd(
        lambda t: tp.nn.functional.pad(t, (1, 2, 1, 2), mode="constant", value=3.0),
        [img],
        [dimg],
    )


def test_forward_ad_explicit_multi_input_and_softmax_conv():
    tp.manual_seed(103)
    s = tp.randn((3, 4), dtype=tp.float64)
    ds = tp.randn_like(s)
    m1 = tp.randn((3, 5), dtype=tp.float64)
    dm1 = tp.randn_like(m1)
    m2 = tp.randn((5, 4), dtype=tp.float64)
    dm2 = tp.randn_like(m2)
    _check_jvp_fd(lambda a, b, c: tp.addmm(a, b, c, beta=0.7, alpha=1.3), [s, m1, m2], [ds, dm1, dm2])

    bs = tp.randn((2, 3, 4), dtype=tp.float64)
    dbs = tp.randn_like(bs)
    bm1 = tp.randn((2, 3, 5), dtype=tp.float64)
    dbm1 = tp.randn_like(bm1)
    bm2 = tp.randn((2, 5, 4), dtype=tp.float64)
    dbm2 = tp.randn_like(bm2)
    _check_jvp_fd(
        lambda a, b, c: tp.baddbmm(a, b, c, beta=0.5, alpha=1.2), [bs, bm1, bm2], [dbs, dbm1, dbm2]
    )
    _check_jvp_fd(
        lambda a, b, c: tp.addbmm(a, b, c, beta=0.5, alpha=1.2), [s, bm1, bm2], [ds, dbm1, dbm2]
    )

    v1 = tp.randn((3,), dtype=tp.float64)
    dv1 = tp.randn_like(v1)
    v2 = tp.randn((5,), dtype=tp.float64)
    dv2 = tp.randn_like(v2)
    _check_jvp_fd(lambda a, m, v: tp.addmv(a, m, v, beta=0.4, alpha=1.5), [v1, m1, v2], [dv1, dm1, dv2])
    _check_jvp_fd(lambda a, u, v: tp.addr(a, u, v, beta=0.4, alpha=1.5), [m1, v1, v2], [dm1, dv1, dv2])
    _check_jvp_fd(lambda u, v: tp.dot(u, v), [v1, v1 + 0.5], [dv1, dv1 * -0.7])
    _check_jvp_fd(lambda u, v: tp.vdot(u, v), [v1, v1 + 0.5], [dv1, dv1 * -0.7])

    c1 = tp.randn((2, 3), dtype=tp.float64)
    dc1 = tp.randn_like(c1)
    c2 = tp.randn((2, 3), dtype=tp.float64)
    dc2 = tp.randn_like(c2)
    _check_jvp_fd(lambda a, b: tp.linalg.cross(a, b, dim=-1), [c1, c2], [dc1, dc2])

    a = tp.randn((3, 4), dtype=tp.float64)
    da = tp.randn_like(a)
    b = tp.randn((3, 4), dtype=tp.float64).abs() + 0.5
    db = tp.randn_like(b)
    w = tp.rand((3, 4), dtype=tp.float64)
    dw = tp.randn_like(w)
    _check_jvp_fd(lambda x, y, z: tp.addcmul(x, y, z, value=1.5), [s, a, b], [ds, da, db])
    _check_jvp_fd(lambda x, y, z: tp.addcdiv(x, y, z, value=1.5), [s, a, b], [ds, da, db])
    _check_jvp_fd(lambda x, y: tp.atan2(x, y), [a, b], [da, db])
    _check_jvp_fd(lambda x, y: tp.pow(x, y), [b, w], [db, dw])
    _check_jvp_fd(lambda x, y: tp.rsub(x, y, alpha=2.0), [a, b], [da, db])
    _check_jvp_fd(lambda x, y, z: tp.lerp(x, y, z), [a, b, w], [da, db, dw])

    cond = a > 0
    _check_jvp_fd(lambda x, y: tp.where(cond, x, y), [a, b], [da, db])
    val_scalar = tp.tensor(2.5, dtype=tp.float64)
    dval_scalar = tp.tensor(-0.7, dtype=tp.float64)
    _check_jvp_fd(lambda x, v: x.masked_fill(cond, v), [a, val_scalar], [da, dval_scalar])

    _check_jvp_fd(lambda x, y: tp.maximum(x, y), [a, b], [da, db])
    _check_jvp_fd(lambda x, y: tp.minimum(x, y), [a, b], [da, db])
    _check_jvp_fd(lambda x, y: tp.clamp_max(x, y), [a, b], [da, db])
    _check_jvp_fd(lambda x, y: tp.clamp_min(x, y), [a, b], [da, db])

    # Scatter / scatter_add / index_add
    idx_sc = tp.tensor([[0, 1], [2, 0], [1, 2]], dtype=tp.int64)
    src_sc = tp.randn((3, 2), dtype=tp.float64)
    dsrc_sc = tp.randn_like(src_sc)
    _check_jvp_fd(lambda x, y: x.scatter(1, idx_sc, y), [a, src_sc], [da, dsrc_sc])
    _check_jvp_fd(lambda x: x.scatter(1, idx_sc, 5.0), [a], [da])
    _check_jvp_fd(lambda x, y: x.scatter_add(1, idx_sc, y), [a, src_sc], [da, dsrc_sc])
    idx_ia = tp.tensor([0, 2], dtype=tp.int64)
    src_ia = tp.randn((2, 4), dtype=tp.float64)
    dsrc_ia = tp.randn_like(src_ia)
    _check_jvp_fd(lambda x, y: x.index_add(0, idx_ia, y), [a, src_ia], [da, dsrc_ia])

    # Complex / view_as_complex
    z_pair = tp.randn((3, 2), dtype=tp.float64)
    dz_pair = tp.randn_like(z_pair)
    with fwAD.dual_level():
        zd = fwAD.make_dual(z_pair, dz_pair)
        zc = tp.view_as_complex(zd)
        _, zc_t = fwAD.unpack_dual(zc)
    assert tp.allclose(zc_t, tp.view_as_complex(dz_pair))

    with fwAD.dual_level():
        rd = fwAD.make_dual(a, da)
        id_ = fwAD.make_dual(b, db)
        cc = tp.complex(rd, id_)
        _, cc_t = fwAD.unpack_dual(cc)
    assert tp.allclose(cc_t, tp.complex(da, db))

    # Softmax / _softmax / log_softmax / _log_softmax / logsumexp
    _check_jvp_fd(lambda x: tp.softmax(x, dim=-1), [a], [da])
    _check_jvp_fd(lambda x: tp._C._softmax(x, -1, False), [a], [da])
    _check_jvp_fd(lambda x: tp.log_softmax(x, dim=-1), [a], [da])
    _check_jvp_fd(lambda x: tp._C._log_softmax(x, -1, False), [a], [da])
    _check_jvp_fd(lambda x: tp.logsumexp(x, dim=-1, keepdim=False), [a], [da])
    _check_jvp_fd(lambda x: tp.logsumexp(x, dim=-1, keepdim=True), [a], [da])

    # Convolution (input, weight, bias all carrying tangents)
    cx = tp.randn((1, 2, 4, 4), dtype=tp.float64)
    dcx = tp.randn_like(cx)
    cw = tp.randn((3, 2, 3, 3), dtype=tp.float64)
    dcw = tp.randn_like(cw)
    cb = tp.randn((3,), dtype=tp.float64)
    dcb = tp.randn_like(cb)
    _check_jvp_fd(
        lambda x, w_, b_: tp._C.convolution(x, w_, b_, [1, 1], [0, 0], [1, 1], False, [0, 0], 1),
        [cx, cw, cb],
        [dcx, dcw, dcb],
    )


# ---------------------------------------------------------------------------
# 4. Jagged & Sparse Autograd Tests
# ---------------------------------------------------------------------------

def test_jagged_autograd_reverse_and_forward():
    tp.manual_seed(201)
    offsets = tp.tensor([0, 2, 5, 6], dtype=tp.int64)
    vals = tp.randn((6, 4), dtype=tp.float64, requires_grad=True)
    padded = tp._C._jagged_to_padded_dense_forward(vals, [offsets], [4], 0.0)
    assert padded.shape == (3, 4, 4)
    weight = tp.randn_like(padded)
    loss = (padded * weight).sum()
    loss.backward()
    expected_grad = tp._C._padded_dense_to_jagged_forward(weight, [offsets], 6)
    assert vals.grad is not None
    assert tp.allclose(vals.grad, expected_grad, atol=1e-12)

    # Reverse through _padded_dense_to_jagged_forward
    dense_in = tp.randn((3, 4, 4), dtype=tp.float64, requires_grad=True)
    jagged_out = tp._C._padded_dense_to_jagged_forward(dense_in, [offsets], 6)
    jw = tp.randn_like(jagged_out)
    (jagged_out * jw).sum().backward()
    expected_dense_grad = tp._C._jagged_to_padded_dense_forward(jw, [offsets], [4], 0.0)
    assert dense_in.grad is not None
    assert tp.allclose(dense_in.grad, expected_dense_grad, atol=1e-12)

    # Forward AD through both jagged ops
    dv = tp.randn((6, 4), dtype=tp.float64)
    _check_jvp_fd(
        lambda v: tp._C._jagged_to_padded_dense_forward(v, [offsets], [4], 1.5),
        [vals.detach()],
        [dv],
    )
    dd = tp.randn((3, 4, 4), dtype=tp.float64)
    _check_jvp_fd(
        lambda d: tp._C._padded_dense_to_jagged_forward(d, [offsets], 6),
        [dense_in.detach()],
        [dd],
    )


@pytest.mark.parametrize("device", ["cpu"] + (["cuda"] if tp.cuda.is_available() else []))
def test_sparse_autograd_sampled_addmm_accuracy(device):
    tp.manual_seed(202)
    m, k, n = 8, 5, 7
    dense_seed = tp.tensor(
        [
            [1.0, 0.0, 2.0, 0.0, 0.0, 0.0, 0.0],
            [0.0, 0.0, 0.0, 3.0, 0.0, 0.0, 0.0],
            [0.0, 4.0, 0.0, 0.0, 0.0, 5.0, 0.0],
            [0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0],
            [6.0, 0.0, 0.0, 0.0, 7.0, 0.0, 0.0],
            [0.0, 0.0, 8.0, 0.0, 0.0, 0.0, 9.0],
            [0.0, 1.5, 0.0, 0.0, 2.5, 0.0, 0.0],
            [0.0, 0.0, 0.0, 3.5, 0.0, 0.0, 4.5],
        ],
        dtype=tp.float64,
        device=device,
    )
    mask = (dense_seed != 0).to(tp.float64)
    csr_base = dense_seed.to_sparse_csr()
    csr_in = tp.sparse_csr_tensor(
        csr_base.crow_indices(),
        csr_base.col_indices(),
        csr_base.values().clone(),
        size=csr_base.shape,
    ).requires_grad_(True)
    mat1 = tp.randn((m, k), dtype=tp.float64, device=device, requires_grad=True)
    mat2 = tp.randn((k, n), dtype=tp.float64, device=device, requires_grad=True)

    out = tp.sparse_sampled_addmm(csr_in, mat1, mat2, beta=0.7, alpha=1.3)
    weight = tp.randn((m, n), dtype=tp.float64, device=device)
    loss = (out.to_dense() * weight).sum()
    loss.backward()

    # Dense reference
    d_in = dense_seed.clone().detach().requires_grad_(True)
    d_m1 = mat1.detach().clone().requires_grad_(True)
    d_m2 = mat2.detach().clone().requires_grad_(True)
    ref_out = (0.7 * d_in + 1.3 * (d_m1 @ d_m2)) * mask
    (ref_out * weight).sum().backward()

    assert tp.allclose(mat1.grad, d_m1.grad, atol=1e-10, rtol=1e-10)
    assert tp.allclose(mat2.grad, d_m2.grad, atol=1e-10, rtol=1e-10)
    assert tp.allclose(csr_in.grad.to_dense(), d_in.grad * mask, atol=1e-10, rtol=1e-10)


def test_sparse_autograd_sampled_addmm_large_no_oom():
    """Verify sparse_sampled_addmm backward runs without materializing dense M x N."""
    # 50000 x 50000 float64 dense would require 20 GB; sparse nnz=100 needs kilobytes.
    m, k, n = 50000, 4, 50000
    nnz = 100
    crow = tp.zeros((m + 1,), dtype=tp.int64)
    # Place 1 non-zero entry in each of the first `nnz` rows.
    crow[1 : nnz + 1] = tp.arange(1, nnz + 1, dtype=tp.int64)
    crow[nnz + 1 :] = nnz
    col = tp.arange(0, nnz, dtype=tp.int64) * 17 % n
    vals = tp.ones((nnz,), dtype=tp.float64)
    csr = tp.sparse_csr_tensor(crow, col, vals, size=(m, n))
    mat1 = tp.randn((m, k), dtype=tp.float64, requires_grad=True)
    mat2 = tp.randn((k, n), dtype=tp.float64, requires_grad=True)

    out = tp.sparse_sampled_addmm(csr, mat1, mat2, beta=1.0, alpha=1.0)
    grad_csr = tp.sparse_csr_tensor(
        out.crow_indices(), out.col_indices(), tp.ones_like(out.values()), size=out.shape
    )
    out.backward(grad_csr)
    assert mat1.grad is not None and mat1.grad.shape == (m, k)
    assert mat2.grad is not None and mat2.grad.shape == (k, n)
    # Row r < nnz receives mat2[:, col[r]]; rows >= nnz receive zero.
    assert tp.allclose(mat1.grad[nnz:], tp.zeros((m - nnz, k), dtype=tp.float64))
    for r in range(5):
        c = int(col[r].item())
        assert tp.allclose(mat1.grad[r], mat2.detach()[:, c], atol=1e-12)


def test_sparse_autograd_mask_and_layout_conversions():
    tp.manual_seed(203)
    d = tp.tensor(
        [
            [1.0, 2.0, 0.0, 0.0],
            [3.0, 4.0, 0.0, 0.0],
            [0.0, 0.0, 5.0, 6.0],
            [0.0, 0.0, 7.0, 8.0],
        ],
        dtype=tp.float64,
    )
    mask_coo = d.to_sparse()
    weight = tp.randn((4, 4), dtype=tp.float64)

    # sparse_mask backward on dense input
    x = tp.randn((4, 4), dtype=tp.float64, requires_grad=True)
    masked = x.sparse_mask(mask_coo)
    (masked.to_dense() * weight).sum().backward()
    expected = weight * (d != 0).to(tp.float64)
    assert x.grad is not None
    assert tp.allclose(x.grad, expected, atol=1e-12)

    # to_sparse_csr / to_sparse_csc / to_sparse_bsr / to_sparse_bsc backward on dense input
    for conv in [
        lambda t: t.to_sparse_csr(),
        lambda t: t.to_sparse_csc(),
        lambda t: t.to_sparse_bsr((2, 2)),
        lambda t: t.to_sparse_bsc((2, 2)),
    ]:
        x_in = d.clone().detach().requires_grad_(True)
        sp = conv(x_in)
        (sp.to_dense() * weight).sum().backward()
        assert x_in.grad is not None
        assert not x_in.grad.is_sparse
        assert tp.allclose(x_in.grad, expected, atol=1e-12)
