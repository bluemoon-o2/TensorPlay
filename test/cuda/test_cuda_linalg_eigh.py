"""Batched real eigensolves across supported CUDA solver versions."""

import numpy as np
import pytest

import tensorplay as tp


pytestmark = pytest.mark.skipif(not tp.cuda.is_available(), reason="Requires CUDA")


@pytest.mark.parametrize("dtype,tol", [(np.float32, 1e-4), (np.float64, 1e-10)])
@pytest.mark.parametrize("n,triangle", [(4, "L"), (64, "U")])
def test_batched_eigh(dtype, tol, n, triangle):
    raw = np.random.default_rng(42).standard_normal((3, n, n)).astype(dtype)
    a = raw + raw.swapaxes(-1, -2)
    selected = np.tril(a) if triangle == "L" else np.triu(a)
    tensor = tp.from_numpy(selected).cuda()
    values, vectors = tp.linalg.eigh(tensor, UPLO=triangle)
    expected = np.linalg.eigvalsh(a)
    w, v = values.cpu().numpy(), vectors.cpu().numpy()
    np.testing.assert_allclose(w, expected, rtol=tol, atol=tol)
    np.testing.assert_allclose(a @ v, v * w[:, None, :], rtol=tol, atol=tol)
    np.testing.assert_allclose(
        tp.linalg.eigvalsh(tensor, UPLO=triangle).cpu().numpy(), expected, rtol=tol, atol=tol
    )
