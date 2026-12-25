"""Native CUDA cuSPARSE tests covering SpMM, SpMV, SDDMM, and SpGEMM."""

from __future__ import annotations

import math
import time

import pytest

import tensorplay as tp
from tensorplay import sparse

pytestmark = pytest.mark.skipif(
    not tp.cuda.is_available(), reason="CUDA runtime is not available"
)


def _rand_sparse_dense(
    rows: int,
    cols: int,
    density: float,
    dtype: tp.DType,
    *,
    seed: int = 0,
) -> tuple[tp.Tensor, tp.Tensor]:
    g = tp.Generator()
    g.manual_seed(seed)
    mask = tp.rand((rows, cols), generator=g) < density
    if dtype in (tp.complex64, tp.complex128):
        real_dt = tp.float32 if dtype == tp.complex64 else tp.float64
        zeros = tp.zeros((rows, cols), dtype=real_dt)
        re = tp.where(mask, tp.randn((rows, cols), generator=g, dtype=real_dt), zeros)
        im = tp.where(mask, tp.randn((rows, cols), generator=g, dtype=real_dt), zeros)
        dense = tp.complex(re, im).to(device="cuda")
    else:
        zeros = tp.zeros((rows, cols), dtype=tp.float32)
        vals = tp.where(mask, tp.randn((rows, cols), generator=g), zeros).to(dtype)
        dense = vals.to(device="cuda")
    csr = dense.to_sparse_csr()
    return csr, dense


def _rand_dense(shape: tuple[int, ...], dtype: tp.DType, *, seed: int = 1) -> tp.Tensor:
    g = tp.Generator()
    g.manual_seed(seed)
    if dtype in (tp.complex64, tp.complex128):
        real_dt = tp.float32 if dtype == tp.complex64 else tp.float64
        re = tp.randn(shape, generator=g, dtype=real_dt)
        im = tp.randn(shape, generator=g, dtype=real_dt)
        return tp.complex(re, im).to(device="cuda")
    return tp.randn(shape, generator=g).to(dtype).to(device="cuda")


def _tols(dtype: tp.DType) -> tuple[float, float]:
    if dtype == tp.float16:
        return (2e-2, 2e-2)
    if dtype == tp.bfloat16:
        return (8e-2, 5e-2)
    if dtype in (tp.float32, tp.complex64):
        return (1e-4, 1e-4)
    return (1e-10, 1e-10)


@pytest.mark.parametrize(
    "dtype",
    [tp.float16, tp.bfloat16, tp.float32, tp.float64, tp.complex64, tp.complex128],
)
@pytest.mark.parametrize("transposed_rhs", [False, True])
def test_cusparse_spmm_csr_and_coo_dtypes(dtype, transposed_rhs):
    m, k, n = 48, 64, 32
    csr, dense_a = _rand_sparse_dense(m, k, 0.2, dtype, seed=11)
    if transposed_rhs:
        rhs = _rand_dense((n, k), dtype, seed=22).transpose(0, 1)
    else:
        rhs = _rand_dense((k, n), dtype, seed=22)

    atol, rtol = _tols(dtype)
    ref = tp.mm(dense_a, rhs.contiguous())

    # 1. tp.sparse.mm (CSR -> dense via _sparse_mm_reduce_impl sum)
    got_csr = sparse.mm(csr, rhs)
    assert not got_csr.is_sparse
    assert tp.allclose(got_csr, ref, atol=atol, rtol=rtol)

    # 2. tp.sparse_mm (direct dispatcher op)
    got_direct = tp.sparse_mm(csr, rhs)
    assert tp.allclose(got_direct, ref, atol=atol, rtol=rtol)

    # 3. tp.mm(csr, rhs) and @ operator via SparseCUDA
    got_mm = tp.mm(csr, rhs)
    assert tp.allclose(got_mm, ref, atol=atol, rtol=rtol)
    got_at = csr @ rhs
    assert tp.allclose(got_at, ref, atol=atol, rtol=rtol)

    # 4. COO @ dense
    coo = dense_a.to_sparse().coalesce()
    got_coo = tp.sparse_mm(coo, rhs)
    assert tp.allclose(got_coo, ref, atol=atol, rtol=rtol)

    # 5. dense @ sparse (right-hand sparse operand)
    lhs = _rand_dense((n, m), dtype, seed=33)
    ref_right = tp.mm(lhs, dense_a)
    got_right = tp.mm(lhs, csr)
    assert tp.allclose(got_right, ref_right, atol=atol, rtol=rtol)


@pytest.mark.parametrize(
    "dtype",
    [tp.float16, tp.bfloat16, tp.float32, tp.float64, tp.complex64, tp.complex128],
)
@pytest.mark.parametrize("beta,alpha", [(0.0, 1.0), (1.0, 1.0), (0.5, -1.5)])
def test_cusparse_sparse_addmm(dtype, beta, alpha):
    m, k, n = 40, 56, 24
    csr, dense_a = _rand_sparse_dense(m, k, 0.25, dtype, seed=41)
    rhs = _rand_dense((k, n), dtype, seed=42)
    bias = _rand_dense((m, n), dtype, seed=43)
    bias_1d = _rand_dense((n,), dtype, seed=44)

    atol, rtol = _tols(dtype)
    ref = beta * bias + alpha * tp.mm(dense_a, rhs)
    got = sparse.addmm(bias, csr, rhs, beta=beta, alpha=alpha)
    assert tp.allclose(got, ref, atol=atol, rtol=rtol)

    # Also test broadcast 1-D bias and tp.addmm dispatch
    ref_1d = beta * bias_1d.unsqueeze(0).expand(m, n) + alpha * tp.mm(dense_a, rhs)
    got_1d = tp.addmm(bias_1d, csr, rhs, beta=beta, alpha=alpha)
    assert tp.allclose(got_1d, ref_1d, atol=atol, rtol=rtol)


@pytest.mark.parametrize("layout_fn", ["to_sparse_csc", "to_sparse_bsr", "to_sparse_bsc"])
def test_cusparse_addmm_compressed_layouts(layout_fn):
    m, k, n = 32, 32, 16
    _, dense_a = _rand_sparse_dense(m, k, 0.3, tp.float32, seed=51)
    if layout_fn in ("to_sparse_bsr", "to_sparse_bsc"):
        sp = getattr(dense_a.cpu(), layout_fn)((4, 4)).to("cuda")
    else:
        sp = getattr(dense_a.cpu(), layout_fn)().to("cuda")
    rhs = _rand_dense((k, n), tp.float32, seed=52)
    bias = _rand_dense((m, n), tp.float32, seed=53)
    ref = 0.7 * bias + 1.3 * tp.mm(dense_a, rhs)
    got = sparse.addmm(bias, sp, rhs, beta=0.7, alpha=1.3)
    assert tp.allclose(got, ref, atol=1e-4, rtol=1e-4)


@pytest.mark.parametrize(
    "dtype",
    [tp.float16, tp.bfloat16, tp.float32, tp.float64, tp.complex64, tp.complex128],
)
def test_cusparse_spmv_and_col1_spmm(dtype):
    m, k = 64, 48
    csr, dense_a = _rand_sparse_dense(m, k, 0.2, dtype, seed=61)
    vec = _rand_dense((k,), dtype, seed=62)
    atol, rtol = _tols(dtype)

    ref = tp.mm(dense_a, vec.unsqueeze(-1)).squeeze(-1)
    got_mv = tp.mv(csr, vec)
    assert got_mv.shape == (m,)
    assert tp.allclose(got_mv, ref, atol=atol, rtol=rtol)

    got_at = csr @ vec
    assert tp.allclose(got_at, ref, atol=atol, rtol=rtol)

    # Single-column SpMM fast path (N == 1)
    got_col1 = tp.sparse_mm(csr, vec.unsqueeze(-1))
    assert tp.allclose(got_col1.squeeze(-1), ref, atol=atol, rtol=rtol)


@pytest.mark.parametrize(
    "dtype",
    [tp.float16, tp.bfloat16, tp.float32, tp.float64, tp.complex64, tp.complex128],
)
@pytest.mark.parametrize("beta,alpha", [(0.0, 1.0), (1.0, 1.0), (0.25, -2.0)])
def test_cusparse_sddmm_2d_and_batched(dtype, beta, alpha):
    m, k, n = 36, 40, 28
    csr, dense_seed = _rand_sparse_dense(m, n, 0.25, dtype, seed=71)
    mat1 = _rand_dense((m, k), dtype, seed=72)
    mat2 = _rand_dense((k, n), dtype, seed=73)
    atol, rtol = _tols(dtype)

    prod = tp.mm(mat1, mat2)
    mask = dense_seed != 0
    ref_dense = (beta * dense_seed + alpha * prod) * mask.to(dtype)

    got = sparse.sampled_addmm(csr, mat1, mat2, beta=beta, alpha=alpha)
    assert got.is_sparse_csr()
    assert tp.allclose(got.to_dense(), ref_dense, atol=atol, rtol=rtol)

    # Out= overload
    out = tp.sparse_csr_tensor(
        csr.crow_indices().clone(),
        csr.col_indices().clone(),
        csr.values().clone(),
        size=csr.shape,
    )
    ret = sparse.sampled_addmm(csr, mat1, mat2, beta=beta, alpha=alpha, out=out)
    assert ret.is_sparse_csr()
    assert tp.allclose(out.to_dense(), ref_dense, atol=atol, rtol=rtol)

    # 3-D batched CSR SDDMM (uniform nnz per batch)
    if dtype in (tp.float32, tp.float64, tp.float16, tp.bfloat16):
        b = 3
        crow = csr.crow_indices().unsqueeze(0).expand(b, m + 1).contiguous()
        col = csr.col_indices().unsqueeze(0).expand(b, csr._nnz()).contiguous()
        vals = _rand_dense((b, csr._nnz()), dtype, seed=74)
        batched_csr = tp.sparse_csr_tensor(crow, col, vals, size=(b, m, n))
        b_mat1 = _rand_dense((b, m, k), dtype, seed=75)
        b_mat2 = _rand_dense((b, k, n), dtype, seed=76)
        got_b = tp.sparse_sampled_addmm(
            batched_csr, b_mat1, b_mat2, beta=beta, alpha=alpha
        )
        got_vals = got_b.values()
        crow_list = csr.crow_indices().cpu().tolist()
        col_list = csr.col_indices().cpu().tolist()
        for bi in range(b):
            prod_b = tp.mm(b_mat1[bi], b_mat2[bi])
            expected_vals = []
            for r in range(m):
                for idx in range(crow_list[r], crow_list[r + 1]):
                    c = col_list[idx]
                    expected_vals.append(
                        beta * vals[bi, idx] + alpha * prod_b[r, c]
                    )
            if expected_vals:
                ref_v = tp.stack(expected_vals)
                assert tp.allclose(got_vals[bi], ref_v, atol=atol, rtol=rtol)


@pytest.mark.parametrize(
    "dtype",
    [tp.float16, tp.bfloat16, tp.float32, tp.float64, tp.complex64, tp.complex128],
)
def test_cusparse_spgemm_csr_matmul_csr(dtype):
    m, k, n = 40, 48, 36
    csr_a, dense_a = _rand_sparse_dense(m, k, 0.2, dtype, seed=81)
    csr_b, dense_b = _rand_sparse_dense(k, n, 0.2, dtype, seed=82)
    atol, rtol = _tols(dtype)

    ref = tp.mm(dense_a, dense_b)
    got = tp.mm(csr_a, csr_b)
    assert got.is_sparse_csr()
    assert tuple(got.shape) == (m, n)
    assert tp.allclose(got.to_dense(), ref, atol=atol, rtol=rtol)

    # Also via @ operator
    got_at = csr_a @ csr_b
    assert got_at.is_sparse_csr()
    assert tp.allclose(got_at.to_dense(), ref, atol=atol, rtol=rtol)


def test_cusparse_empty_and_zero_nnz_edge_cases():
    # Zero-nnz sparse matrix
    zero_a = tp.zeros((16, 20), dtype=tp.float32, device="cuda").to_sparse_csr()
    zero_b = tp.zeros((20, 12), dtype=tp.float32, device="cuda").to_sparse_csr()
    rhs = _rand_dense((20, 12), tp.float32, seed=91)
    bias = _rand_dense((16, 12), tp.float32, seed=92)
    vec = _rand_dense((20,), tp.float32, seed=93)

    assert tp.equal(tp.sparse_mm(zero_a, rhs), tp.zeros((16, 12), device="cuda"))
    assert tp.allclose(
        sparse.addmm(bias, zero_a, rhs, beta=2.5, alpha=1.0), bias * 2.5
    )
    assert tp.equal(tp.mv(zero_a, vec), tp.zeros((16,), device="cuda"))
    prod_sp = tp.mm(zero_a, zero_b)
    assert prod_sp.is_sparse_csr()
    assert prod_sp._nnz() == 0
    assert tuple(prod_sp.shape) == (16, 12)


@pytest.mark.parametrize("dtype", [tp.float32, tp.float64, tp.float16, tp.bfloat16])
def test_cusparse_spmm_reduce_sum_autograd(dtype):
    m, k, n = 24, 32, 16
    csr_base, dense_a = _rand_sparse_dense(m, k, 0.3, dtype, seed=101)
    rhs = _rand_dense((k, n), dtype, seed=102).requires_grad_(True)
    csr = tp.sparse_csr_tensor(
        csr_base.crow_indices(),
        csr_base.col_indices(),
        csr_base.values().clone(),
        size=csr_base.shape,
    ).requires_grad_(True)
    out = sparse.mm(csr, rhs, reduce="sum")
    grad_out = _rand_dense((m, n), dtype, seed=103)
    out.backward(grad_out)

    # Dense reference backward
    da = dense_a.clone().detach().requires_grad_(True)
    dr = rhs.detach().clone().requires_grad_(True)
    ref_out = tp.mm(da, dr)
    ref_out.backward(grad_out)

    atol, rtol = _tols(dtype)
    assert tp.allclose(out, ref_out, atol=atol, rtol=rtol)
    assert tp.allclose(rhs.grad, dr.grad, atol=atol, rtol=rtol)
    mask = dense_a != 0
    assert tp.allclose(csr.grad.to_dense(), da.grad * mask.to(dtype), atol=atol, rtol=rtol)


def test_cusparse_spmm_throughput_sanity():
    """Verify native cuSPARSE handles 2048x2048 95%-sparse SpMM in milliseconds."""
    m, k, n = 2048, 2048, 512
    csr, _ = _rand_sparse_dense(m, k, 0.05, tp.float32, seed=111)
    rhs = _rand_dense((k, n), tp.float32, seed=112)
    # Warmup
    for _ in range(3):
        _ = tp.mm(csr, rhs)
    tp.cuda.synchronize()
    t0 = time.perf_counter()
    iters = 10
    for _ in range(iters):
        out = tp.mm(csr, rhs)
    tp.cuda.synchronize()
    ms_per_iter = (time.perf_counter() - t0) * 1000.0 / iters
    assert out.shape == (m, n)
    # Native cuSPARSE finishes well under 5 ms/iter on Ampere; naive scalar took >100 ms.
    assert ms_per_iter < 25.0, f"SpMM too slow ({ms_per_iter:.2f} ms/iter)"
