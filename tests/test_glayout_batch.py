#!/usr/bin/env python3
"""CPU fused-layout batches: scalar reference, independent spectra, and buffer safety.

Run with one OpenMP thread for a short check:
  OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 python test_glayout_batch.py
"""
import unittest
import numpy as np
import edc
import edc.lattice.clusters as lattices
from edc.ed.glayout import LayoutEngine
from edc.ed.sub import SubEngine


def model(cl, shells=(1.0, 0.23, 0.0), delta=0.81):
    m = edc.SpinHalfModel(cl.N)
    for sh, strength in enumerate(shells, 1):
        if strength:
            for i, j in cl.bonds(sh):
                m.exchange(i, j, strength)
                m.zz(i, j, strength * delta)
    return m


def scalar_columns(e, X):
    dtype = np.float64 if e.real else np.complex128
    Y = np.empty(X.shape, dtype)
    x = np.empty(e.dim, dtype)
    y = np.empty(e.dim, dtype)
    for r in range(X.shape[1]):
        x[:] = X[:, r]
        e.matvec(x, y)
        Y[:, r] = y
    return Y


def random_batch(e, R, seed=71):
    rng = np.random.default_rng(seed)
    X = rng.standard_normal((e.dim, R)).astype(e.dtype)
    if not e.real:
        X += 1j * rng.standard_normal(X.shape)
    return X


class FusedLayoutBatchTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.cases = []
        for kind, a, b, nup, ki, flip in (
            ('kagome', (2, 0), (0, 2), 6, 0, 1),
            ('kagome', (3, 0), (0, 2), 9, 2, -1),
            ('triangular', (2, 2), (-2, 4), 6, 0, 1),
            ('square', (4, 0), (0, 4), 8, 0, -1),
        ):
            cl = lattices.LatticeCluster(kind, a, b)
            m = model(cl)
            k = cl.momenta()[ki]
            e = LayoutEngine(m, nup, cl, k, 'X0', flip=flip, point_ops=['E'])
            cls.cases.append((cl, m, k, nup, flip, e))

    def test_real_and_complex_widths_accumulation_and_hermiticity(self):
        self.assertTrue(any(e.real for *_, e in self.cases))
        self.assertTrue(any(not e.real for *_, e in self.cases))
        for *_, e in self.cases:
            for R in (0, 1, 2, 3, 4, 8, 16):
                with self.subTest(N=e.N, real=e.real, R=R):
                    apply = e.batched(R)
                    self.assertEqual(apply.allocated_workspace_bytes, 0)
                    X = random_batch(e, R)
                    Z = scalar_columns(e, X)
                    Y = np.full_like(X, np.nan)
                    self.assertIs(apply(X, Y), Y)
                    np.testing.assert_allclose(Y, Z, rtol=2e-14, atol=2e-13)
                    allocation = apply.allocated_workspace_bytes
                    base = random_batch(e, R, 89)
                    Y[:] = base
                    apply(X, Y, accumulate=True)
                    np.testing.assert_allclose(Y, base + Z, rtol=2e-14, atol=2e-13)
                    self.assertEqual(apply.allocated_workspace_bytes, allocation)
                    if R:
                        U = random_batch(e, R, 99)
                        HU = np.empty_like(U)
                        apply(U, HU)
                        lhs = U.conj().T @ Z
                        rhs = HU.conj().T @ X
                        np.testing.assert_allclose(lhs, rhs, rtol=2e-12, atol=2e-11)

    def test_strided_and_aliasing_arrays(self):
        for *_, e in self.cases:
            apply = e.batched(3)
            X = random_batch(e, 3)
            Z = scalar_columns(e, X)
            padded = np.zeros((e.dim * 2, 6), e.dtype)
            strided = padded[::2, ::2]
            strided[:] = X
            out_storage = np.full((e.dim * 2, 6), 17, e.dtype)
            out = out_storage[::2, ::2]
            apply(strided, out)
            np.testing.assert_allclose(out, Z, rtol=2e-14, atol=2e-13)
            self.assertTrue(np.all(out_storage[1::2] == 17))
            for accumulate in (False, True):
                in_place = X.copy()
                apply(in_place, in_place, accumulate=accumulate)
                np.testing.assert_allclose(in_place, Z + X if accumulate else Z, rtol=2e-14, atol=2e-13)
                # Fortran-order input/output also remain safe.
                xf, yf = np.asfortranarray(X), np.asfortranarray(X)
                apply(xf, yf, accumulate=accumulate)
                np.testing.assert_allclose(yf, Z + X if accumulate else Z, rtol=2e-14, atol=2e-13)
            scalar = e.batched(1)
            self.assertEqual(scalar.backend, 'cpu_scalar_layout')
            self.assertEqual(scalar.workspace_bytes, 0)
            in_place = X[:, :1].copy()
            scalar(in_place, in_place, accumulate=True)
            np.testing.assert_allclose(in_place, Z[:, :1] + X[:, :1], rtol=2e-14, atol=2e-13)

    def test_independent_spectrum_in_different_basis(self):
        # SubEngine has a different compact basis: spectra, not vectors, compare.
        for cl, m, k, nup, flip, e in (self.cases[0], self.cases[2]):
            s = SubEngine(m, nup, cl, k, 'X0', flip, point_ops=['E'], stored=0)
            self.assertEqual(e.dim, s.dim)
            H = np.empty((e.dim, e.dim), e.dtype)
            e.batched(e.dim)(np.eye(e.dim, dtype=e.dtype), H)
            Hs = scalar_columns(s, np.eye(s.dim, dtype=np.float64 if s.real else np.complex128))
            np.testing.assert_allclose(H, H.conj().T, rtol=2e-14, atol=2e-13)
            np.testing.assert_allclose(np.linalg.eigvalsh(H), np.linalg.eigvalsh(Hs), rtol=2e-12, atol=2e-12)

    def test_retune_new_layouts_and_zero_operator(self):
        cl = lattices.LatticeCluster('kagome', (2, 0), (0, 2))
        full = model(cl)
        partial = edc.SpinHalfModel(cl.N)
        for (i, j), (jxy, jz) in full.bonds.items():
            if {cl.where(i)[0], cl.where(j)[0]} == {0, 1}:
                partial.exchange(i, j, jxy)
                partial.zz(i, j, jz)
        e = LayoutEngine(partial, 6, cl, (0., 0.), 'X0', flip=1, point_ops=['E'])
        apply = e.batched(4)
        X = random_batch(e, 4)
        Y = np.empty_like(X)
        apply(X, Y)
        initial_layouts = len(e._lays)
        e.retune(model(cl, (1.0, -0.37, 0.19), 1.27))
        self.assertGreater(len(e._lays), initial_layouts)
        apply(X, Y)
        np.testing.assert_allclose(Y, scalar_columns(e, X), rtol=2e-14, atol=2e-13)
        self.assertGreaterEqual(apply.allocated_workspace_bytes, apply.workspace_bytes)
        e.retune(edc.SpinHalfModel(cl.N))
        apply(X, Y)
        self.assertTrue(np.all(Y == 0))
        Y[:] = X
        apply(X, Y, accumulate=True)
        np.testing.assert_array_equal(Y, X)

    def test_empty_sector_and_validation(self):
        cl = lattices.LatticeCluster('kagome', (2, 0), (0, 2))
        e = LayoutEngine(model(cl), 12, cl, cl.momenta()[1], 'X0', point_ops=['E'])
        self.assertEqual(e.dim, 0)
        X = np.empty((0, 3), e.dtype)
        apply = e.batched(3)
        apply(X, X)
        self.assertEqual(apply.allocated_workspace_bytes, 0)
        good = self.cases[0][-1]
        f = good.batched(2)
        with self.assertRaises(ValueError):
            f(np.empty((good.dim, 3)), np.empty((good.dim, 2)))
        with self.assertRaises(ValueError):
            f(np.empty((good.dim, 2)), np.empty((good.dim, 1)))
        with self.assertRaises(ValueError):
            good.batched(-1)
        X = random_batch(good, 2)
        Y = np.empty_like(X)
        Y.flags.writeable = False
        with self.assertRaises(ValueError):
            f(X, Y)

    def test_retune_grows_workspace(self):
        # With the full square group, the J2 diagonal-pair layout is smaller
        # than the J1 nearest-pair layout.  Keep the original compact basis.
        cl = lattices.LatticeCluster('square', (4, 0), (0, 4))
        e = LayoutEngine(cl.heisenberg(0, 1), 8, cl, (0., 0.), 'X0', flip=1)
        apply = e.batched(4)
        X = random_batch(e, 4)
        Y = np.empty_like(X)
        apply(X, Y)
        before = apply.allocated_workspace_bytes
        representatives = e._CE.copy()
        e.retune(cl.heisenberg(1, 0.3))
        apply(X, Y)
        self.assertGreater(apply.allocated_workspace_bytes, before)
        np.testing.assert_array_equal(e._CE, representatives)
        np.testing.assert_allclose(Y, scalar_columns(e, X), rtol=2e-14, atol=2e-13)


if __name__ == '__main__':
    unittest.main(verbosity=2)
