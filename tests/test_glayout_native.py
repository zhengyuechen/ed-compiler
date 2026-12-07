"""Focused correctness checks for opt-in native serial layout products."""
import unittest
import numpy as np

import edc
import edc.ed.glayout as gl
import edc.lattice.clusters as L
from edc.ed.glayout_native import native_batch, native_matvec


def make_engine(complex_sector=False):
    if complex_sector:
        cl = L.LatticeCluster('kagome', (3, 0), (0, 1))
        nup, k, flip = 4, (2*np.pi/3, 0.), 0
    else:
        cl = L.LatticeCluster('kagome', (2, 0), (0, 2))
        nup, k, flip = 6, (0., 0.), 1
    return cl, gl.LayoutEngine(cl.heisenberg(1., .23), nup, cl, k, 'X0', flip,
                               point_ops=['E'])


def random_values(e, shape, seed=7):
    rng = np.random.default_rng(seed)
    x = rng.standard_normal(shape).astype(e.dtype)
    if not e.real:
        x += 1j*rng.standard_normal(shape)
    return x


def scalar_reference(e, X, Y=None, accumulate=False):
    """Use the original scalar accumulation order, even when an adapter is installed."""
    result = np.zeros_like(X) if Y is None else Y.copy()
    for r in range(X.shape[1]):
        x = np.ascontiguousarray(X[:, r])
        y = np.ascontiguousarray(result[:, r])
        gl.LayoutEngine.matvec(e, x, y, accumulate=accumulate)
        result[:, r] = y
    return result


class NativeLayoutTests(unittest.TestCase):
    def test_real_complex_widths_and_exact_accumulation(self):
        for complex_sector in (False, True):
            _, e = make_engine(complex_sector)
            self.assertEqual(e.real, not complex_sector)
            for R in (0, 1, 3, 8):
                with self.subTest(complex_sector=complex_sector, R=R):
                    apply = native_batch(e, R)
                    self.assertEqual(apply.backend, 'cpu_native_serial_layout')
                    self.assertEqual(apply.allocated_workspace_bytes, 0)
                    self.assertEqual(apply.metadata_bytes, 0)
                    self.assertGreaterEqual(apply.preparation_seconds, 0)
                    X = random_values(e, (e.dim, R))
                    for accumulate in (False, True):
                        base = random_values(e, X.shape, 9)
                        expected = scalar_reference(e, X, base, accumulate)
                        Y = base.copy()
                        self.assertIs(apply(X, Y, accumulate), Y)
                        np.testing.assert_array_equal(Y, expected)
                    self.assertEqual(apply.allocated_workspace_bytes, apply.workspace_bytes)
                    if R:
                        self.assertGreater(apply.metadata_bytes, 0)
                        self.assertEqual(apply.metadata_refresh_count, 1)

    def test_strided_aliasing_and_argument_validation(self):
        for complex_sector in (False, True):
            _, e = make_engine(complex_sector)
            apply = native_batch(e, 3)
            X = random_values(e, (e.dim, 3))
            for accumulate in (False, True):
                expected = scalar_reference(e, X, X, accumulate)
                alias = X.copy()
                apply(alias, alias, accumulate)
                np.testing.assert_array_equal(alias, expected)
                xs = np.zeros((2*e.dim, 6), e.dtype)
                ys = np.full((2*e.dim, 6), 17, e.dtype)
                x, y = xs[::2, ::2], ys[::2, ::2]
                x[:] = X
                y[:] = X
                apply(x, y, accumulate)
                np.testing.assert_array_equal(y, expected)
                self.assertTrue(np.all(ys[1::2] == 17))
                self.assertTrue(np.all(ys[:, 1::2] == 17))
            with self.assertRaises(ValueError):
                apply(X[:, :2], np.empty_like(X))
            with self.assertRaises(ValueError):
                apply(X, np.empty((e.dim, 1), e.dtype))
            with self.assertRaises(ValueError):
                native_batch(e, -1)
            y = np.empty_like(X)
            y.flags.writeable = False
            with self.assertRaises(ValueError):
                apply(X, y)

    def test_live_retune_and_shared_buffer_reallocation(self):
        cl = L.LatticeCluster('square', (4, 0), (0, 4))
        e = gl.LayoutEngine(cl.heisenberg(0., 1.), 8, cl, (0., 0.), 'X0', 1)
        apply = native_batch(e, 3)
        X = random_values(e, (e.dim, 3))
        Y = np.empty_like(X)
        apply(X, Y)
        initial = Y.copy()
        bs = e._bs
        initial_workspace = apply.engine_workspace_bytes
        private_workspace = apply.allocated_workspace_bytes
        initial_metadata = apply.metadata_bytes
        representatives = e._CE.copy()
        changed = cl.heisenberg(1., .3)
        # operator() can grow _buf while the Hamiltonian _bs stays identical.
        e.operator(changed)
        self.assertIs(e._bs, bs)
        self.assertGreater(apply.engine_workspace_bytes, initial_workspace)
        apply(X, Y)
        np.testing.assert_array_equal(Y, initial)
        self.assertEqual(apply.metadata_refresh_count, 1)
        e.retune(changed)
        apply(X, Y)
        np.testing.assert_array_equal(Y, scalar_reference(e, X))
        self.assertGreater(float(np.max(abs(Y-initial))), 0.)
        np.testing.assert_array_equal(e._CE, representatives)
        self.assertEqual(apply.metadata_refresh_count, 2)
        self.assertGreater(apply.metadata_bytes, initial_metadata)
        self.assertEqual(apply.allocated_workspace_bytes, private_workspace)
        e.retune(edc.SpinHalfModel(cl.N))
        apply(X, Y)
        np.testing.assert_array_equal(Y, np.zeros_like(Y))
        Y[:] = X
        apply(X, Y, True)
        np.testing.assert_array_equal(Y, X)
        e.retune(cl.heisenberg(.8, -.15))
        apply(X, Y, True)
        np.testing.assert_array_equal(Y, scalar_reference(e, X, X, True))

    def test_empty_sector(self):
        cl = L.LatticeCluster('kagome', (2, 0), (0, 2))
        e = gl.LayoutEngine(cl.heisenberg(1.), 12, cl, cl.momenta()[1], 'X0', point_ops=['E'])
        self.assertEqual(e.dim, 0)
        for R in (0, 1, 3):
            apply = native_batch(e, R)
            X = np.empty((0, R), e.dtype)
            self.assertIs(apply(X, X), X)
            self.assertEqual(apply.allocated_workspace_bytes, 0)
            self.assertEqual(apply.preparation_seconds, 0.)

    def test_scalar_adapter_accumulation_retune_and_no_recursion(self):
        for complex_sector in (False, True):
            cl, e = make_engine(complex_sector)
            apply = native_matvec(e)
            x = random_values(e, (e.dim,))
            base = random_values(e, (e.dim,), 12)
            e.matvec = apply  # An explicit installation must not recurse.
            for model in (cl.heisenberg(1., .23), cl.heisenberg(.73, -.31)):
                e.retune(model)
                for accumulate in (False, True):
                    expected = scalar_reference(e, x[:, None], base[:, None], accumulate)[:, 0]
                    y = base.copy()
                    self.assertIs(e.matvec(x, y, accumulate), y)
                    np.testing.assert_array_equal(y, expected)
                alias = x.copy()
                expected = scalar_reference(e, x[:, None], x[:, None], True)[:, 0]
                apply(alias, alias, True)
                np.testing.assert_array_equal(alias, expected)
            self.assertEqual(apply.batch.metadata_refresh_count, 2)
            with self.assertRaises(ValueError):
                apply(x[:, None], base)


if __name__ == '__main__':
    unittest.main(verbosity=2)
