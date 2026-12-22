"""Complex dtype support across predicates, logic reductions and linalg.

Every case is checked against the reference framework on the same device.
"""

import unittest

import numpy as np
import torch

import tensorplay as tp


def _to_tp(x, device="cpu"):
    x = np.ascontiguousarray(x)
    t = tp.tensor(np.stack([x.real.copy(), x.imag.copy()], -1)).view_as_complex()
    return t.cpu() if device == "cpu" else t.to(device)


def _to_th(x, device="cpu"):
    return torch.from_numpy(np.array(x, copy=True)).to(device)


def _devices():
    devices = ["cpu"]
    if hasattr(tp, "cuda") and tp.cuda.is_available() and torch.cuda.is_available():
        devices.append("cuda")
    return devices


def _np(t):
    if hasattr(t, "resolve_conj"):
        t = t.resolve_conj()
    if hasattr(t, "cpu"):
        t = t.cpu()
    return t.numpy()


def _close(tc, got, want, atol=2e-5, rtol=1e-4, msg=None):
    got = np.asarray(got)
    want = np.asarray(want)
    tc.assertEqual(got.shape, want.shape, msg)
    tc.assertEqual(got.dtype, want.dtype, msg)
    np.testing.assert_allclose(got, want, atol=atol, rtol=rtol,
                               equal_nan=True, err_msg=msg or "")


class TestComplexPredicates(unittest.TestCase):
    def test_isfinite_isnan_isinf(self):
        spec = np.array(
            [1 + 2j, np.nan + 1j, 1 + np.nan * 1j, np.inf + 2j,
             1 - np.inf * 1j, np.inf * 1j, 0 + 0j, -2j],
            dtype=np.complex64,
        )
        for device in _devices():
            for name in ("isfinite", "isnan", "isinf"):
                got = getattr(tp, name)(_to_tp(spec, device))
                want = getattr(torch, name)(_to_th(spec, device))
                np.testing.assert_array_equal(_np(got), _np(want), err_msg=name)

    def test_rejected_predicates_keep_refusing_complex(self):
        for device in _devices():
            t = _to_tp(np.array([1 + 2j, 0 + 0j], np.complex64), device)
            for name in ("isposinf", "isneginf", "signbit"):
                with self.assertRaises(Exception, msg=name):
                    getattr(tp, name)(t)

    def test_complex_predicates_match_on_complex128(self):
        spec = np.array([3 - 4j, np.inf - 1j, 2 + np.nan * 1j],
                        dtype=np.complex128)
        for device in _devices():
            t = _to_tp(spec, device)
            tt = _to_th(spec, device)
            for name in ("isfinite", "isnan", "isinf"):
                np.testing.assert_array_equal(_np(getattr(tp, name)(t)),
                                              _np(getattr(torch, name)(tt)))


class TestComplexLogic(unittest.TestCase):
    def test_to_bool_inspects_imaginary_part(self):
        values = np.array([0 + 0j, 0 + 1j, -2j, 3 + 0j], np.complex64)
        for device in _devices():
            got = _to_tp(values, device).to(tp.bool)
            want = _to_th(values, device).to(torch.bool)
            np.testing.assert_array_equal(_np(got), _np(want))

    def test_any_all_full(self):
        cases = [
            np.array([0 + 0j, 0 + 0j, 0 + 0j], np.complex64),
            np.array([0 + 0j, 0 + 1j, 0 + 0j], np.complex64),
            np.array([1 + 0j, 0 + 0j, -2j], np.complex128),
            np.array([0 + 0j], np.complex128),
        ]
        for device in _devices():
            for values in cases:
                t = _to_tp(values, device)
                tt = _to_th(values, device)
                for name in ("any", "all"):
                    got = getattr(tp, name)(t)
                    want = getattr(torch, name)(tt)
                    self.assertEqual(_np(got).dtype, _np(want).dtype)
                    np.testing.assert_array_equal(_np(got), _np(want))

    def test_any_all_dims(self):
        values = np.array(
            [[0 + 0j, 0 + 1j, 0 + 0j],
             [1 + 0j, 0 + 0j, -2j]],
            dtype=np.complex64,
        )
        for device in _devices():
            t = _to_tp(values, device)
            tt = _to_th(values, device)
            for name in ("any", "all"):
                for dim in (0, 1, -1):
                    for keepdim in (False, True):
                        got = getattr(tp, name)(t, dim=dim, keepdim=keepdim)
                        want = getattr(torch, name)(tt, dim=dim, keepdim=keepdim)
                        np.testing.assert_array_equal(
                            _np(got), _np(want),
                            err_msg=f"{name} dim={dim} keepdim={keepdim}",
                        )

    def test_any_all_empty_and_scalar(self):
        for device in _devices():
            empty = tp.empty(0, dtype=tp.complex64, device=device)
            self.assertFalse(bool(_np(tp.any(empty))))
            self.assertTrue(bool(_np(tp.all(empty))))
            for value, expected in ((0 + 0j, False), (0 + 2j, True),
                                    (3 + 0j, True)):
                scalar = tp.tensor(value, dtype=tp.complex128, device=device)
                self.assertEqual(bool(_np(tp.any(scalar))), expected)
                self.assertEqual(bool(_np(tp.all(scalar))), expected)


class TestComplexLogSumExp(unittest.TestCase):
    def test_matches_reference(self):
        values = np.array(
            [[1 + 2j, 3 - 1j], [0.5 + 0j, -2j]], dtype=np.complex64
        )
        for device in _devices():
            for dtype in (np.complex64, np.complex128):
                arr = values.astype(dtype)
                t = _to_tp(arr, device)
                tt = _to_th(arr, device)
                for dims in ([0], [1], [0, 1]):
                    for keepdim in (False, True):
                        got = tp.logsumexp(t, dim=dims, keepdim=keepdim)
                        want = torch.logsumexp(tt, dim=dims, keepdim=keepdim)
                        tol = 1e-4 if dtype == np.complex64 else 1e-10
                        _close(self, _np(got), _np(want), atol=tol, rtol=tol)

    def test_special_values_and_empty(self):
        cases = [
            np.array([np.inf + 0j, 1 + 0j], np.complex64),
            np.array([-np.inf + 0j, 1 + 0j], np.complex64),
            np.array([np.nan + 0j, 1 + 0j], np.complex64),
            np.array([complex(1000, 0), complex(1000, 0)], np.complex64),
            np.array([1 + 2j, 1 - 2j], np.complex128),
        ]
        for device in _devices():
            for values in cases:
                got = tp.logsumexp(_to_tp(values, device), dim=0)
                want = torch.logsumexp(_to_th(values, device), dim=0)
                _close(self, _np(got), _np(want), atol=2e-4, rtol=2e-4)
            empty = tp.empty(0, dtype=tp.complex64, device=device)
            empty_ref = torch.empty((0,), dtype=torch.complex64, device=device)
            for keepdim in (False, True):
                got = tp.logsumexp(empty, dim=0, keepdim=keepdim)
                want = torch.logsumexp(empty_ref, dim=0, keepdim=keepdim)
                _close(self, _np(got), _np(want))


class TestComplexTriangular(unittest.TestCase):
    def test_tril_triu(self):
        values = np.array(
            [[1 + 2j, 3 - 1j, 0 + 0j],
             [0.5 + 0j, -2j, 4 + 1j],
             [2j, 1 + 0j, -1j]],
            dtype=np.complex64,
        )
        for device in _devices():
            t = _to_tp(values, device)
            tt = _to_th(values, device)
            for name in ("tril", "triu"):
                for diagonal in (-1, 0, 1):
                    got = getattr(tp, name)(t, diagonal)
                    want = getattr(torch, name)(tt, diagonal)
                    np.testing.assert_array_equal(
                        _np(got), _np(want),
                        err_msg=f"{name} diagonal={diagonal}",
                    )


class TestComplexLinalg(unittest.TestCase):
    def setUp(self):
        self.a64 = np.array(
            [[2 + 1j, 0.5 - 0.2j], [0.3 + 0.4j, 1.5 - 0.5j]],
            dtype=np.complex64,
        )

    def _check_tensor(self, got, want, dtype, msg=""):
        tol = 2e-4 if dtype == np.complex64 else 1e-8
        _close(self, _np(got), _np(want), atol=tol, rtol=tol, msg=msg)

    def test_core_ops_match_reference(self):
        for device in _devices():
            for dtype in (np.complex64, np.complex128):
                a = self.a64.astype(dtype)
                t = _to_tp(a, device)
                tt = _to_th(a, device)
                herm = tt @ tt.mH
                herm_tp = t @ t.mH

                self._check_tensor(tp.det(t), torch.det(tt), dtype, "det")
                for got, want in zip(tp.linalg.slogdet(t), torch.linalg.slogdet(tt)):
                    self._check_tensor(got, want, dtype, "slogdet")
                self._check_tensor(tp.linalg.inv(t), torch.linalg.inv(tt), dtype, "inv")
                self._check_tensor(tp.linalg.solve(t, t),
                                   torch.linalg.solve(tt, tt), dtype, "solve")
                self._check_tensor(tp.linalg.solve(t, t.T, left=False),
                                   torch.linalg.solve(tt, tt.T, left=False),
                                   dtype, "solve left=False")
                self._check_tensor(tp.linalg.cholesky(herm_tp),
                                   torch.linalg.cholesky(herm), dtype, "cholesky")
                self._check_tensor(tp.cholesky_solve(t, herm_tp),
                                   torch.cholesky_solve(tt, herm), dtype,
                                   "cholesky_solve")
                for upper in (False, True):
                    self._check_tensor(
                        tp.cholesky_solve(t, herm_tp, upper=upper),
                        torch.cholesky_solve(tt, herm, upper=upper),
                        dtype, f"cholesky_solve upper={upper}")
                self._check_tensor(tp.linalg.qr(t)[0], torch.linalg.qr(tt)[0], dtype, "qr Q")
                self._check_tensor(tp.linalg.qr(t)[1], torch.linalg.qr(tt)[1], dtype, "qr R")
                self._check_tensor(tp.linalg.lu_factor(t)[0],
                                   torch.linalg.lu_factor(tt)[0], dtype, "lu_factor")
                for got, want in zip(tp.linalg.lu(t), torch.linalg.lu(tt)):
                    self._check_tensor(got, want, dtype, "lu")
                self._check_tensor(tp.linalg.lstsq(t, t).solution,
                                   torch.linalg.lstsq(tt, tt).solution,
                                   dtype, "lstsq solution")
                self._check_tensor(tp.linalg.matrix_exp(t),
                                   torch.linalg.matrix_exp(tt), dtype, "matrix_exp")
                for got, want in zip(tp.linalg.eigvalsh(herm_tp),
                                     torch.linalg.eigvalsh(herm)):
                    self._check_tensor(got, want, dtype, "eigvalsh")
                for got, want in zip(tp.linalg.eigvals(t),
                                     torch.linalg.eigvals(tt)):
                    self._check_tensor(got, want, dtype, "eigvals")
                self._check_tensor(tp.linalg.solve_triangular(t, t, upper=True),
                                   torch.linalg.solve_triangular(tt, tt, upper=True),
                                   dtype, "solve_triangular")

    def test_factorizations_reconstruct(self):
        for device in _devices():
            a = self.a64.astype(np.complex128)
            t = _to_tp(a, device)
            eye = np.eye(a.shape[0], dtype=a.dtype)

            q, r = tp.linalg.qr(t)
            qn, rn = _np(q), _np(r)
            np.testing.assert_allclose(qn @ rn, a, atol=1e-9, rtol=1e-9)
            np.testing.assert_allclose(qn.conj().T @ qn, eye, atol=1e-9, rtol=1e-9)

            p, l, u = tp.linalg.lu(t)
            np.testing.assert_allclose(_np(p) @ _np(l) @ _np(u), a,
                                       atol=1e-9, rtol=1e-9)

            w, v = tp.linalg.eigh(t @ t.mH)
            vn = _np(v)
            np.testing.assert_allclose(
                vn @ np.diag(_np(w)) @ vn.conj().T,
                a @ a.conj().T, atol=1e-9, rtol=1e-9)

            w2, v2 = tp.linalg.eig(t)
            v2n = _np(v2)
            np.testing.assert_allclose(
                a @ v2n, v2n @ np.diag(_np(w2)), atol=1e-9, rtol=1e-9)


class TestComplexMeta(unittest.TestCase):
    def test_meta_shapes_and_dtypes(self):
        z = tp.empty((2, 3), dtype=tp.complex64, device="meta")
        for name in ("isfinite", "isnan", "isinf"):
            out = getattr(tp, name)(z)
            self.assertEqual(out.dtype, tp.bool)
            self.assertEqual(tuple(out.shape), (2, 3))
        for name in ("isposinf", "isneginf", "signbit"):
            with self.assertRaises(Exception, msg=name):
                getattr(tp, name)(z)
        for name in ("any", "all"):
            self.assertEqual(getattr(tp, name)(z).dtype, tp.bool)
            out = getattr(tp, name)(z, dim=1, keepdim=True)
            self.assertEqual(tuple(out.shape), (2, 1))
        out = tp.logsumexp(z, dim=1)
        self.assertEqual(out.dtype, tp.complex64)
        self.assertEqual(tuple(out.shape), (2,))
        z128 = tp.empty((2, 3), dtype=tp.complex128, device="meta")
        self.assertEqual(tp.logsumexp(z128, dim=(0, 1)).dtype, tp.complex128)
        for name in ("tril", "triu"):
            out = getattr(tp, name)(z)
            self.assertEqual(out.dtype, tp.complex64)
            self.assertEqual(tuple(out.shape), (2, 3))


if __name__ == "__main__":
    unittest.main()
