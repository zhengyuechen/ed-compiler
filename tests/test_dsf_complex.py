"""Complex sources in real translation sectors (kagome 18 sites): the batched two-column product and the phase-real
source dispatch of edc_dsf agree with the split complex path (two scalar products).  CPU; GPU when CuPy and a device
are present."""
import unittest
import numpy as np
import edc_lattices as lattices
import edc_hubbard_sym as hs
import edc_dsf as dsf


def moments(r, n=6):
    return np.array([np.sum(r['weights']*r['poles']**j) for j in range(n)])


def close(a, b, tol=1e-9):
    return np.max(np.abs(a - b)/np.maximum(1.0, np.abs(b))) < tol


class PhaseRealAlgebra(unittest.TestCase):
    def test_phase_real(self):
        rng = np.random.default_rng(0); u = rng.standard_normal(200)
        for th in (0.0, 0.3, np.pi/2, -2.1, np.pi):
            v, rec = dsf.phase_real(np.exp(1j*th)*u)
            self.assertEqual(rec['path'], 'real')
            self.assertLess(min(np.abs(v - u).max(), np.abs(v + u).max()), 1e-12)
            self.assertTrue(np.allclose(v*np.exp(1j*rec['phase']), np.exp(1j*th)*u, atol=1e-12))
        v, rec = dsf.phase_real(u + 1j*rng.standard_normal(200))
        self.assertIsNone(v); self.assertEqual(rec['path'], 'complex'); self.assertGreater(rec['imag_rel'], 0.1)
        v, rec = dsf.phase_real(u.astype(float))
        self.assertEqual(rec['path'], 'real'); self.assertIs(v, v)
        v, rec = dsf.phase_real(np.zeros(5, complex))
        self.assertIsNone(v)
        big = rng.standard_normal(200000)                  # long vectors: the imaginary norm must not lose precision
        for th in (0.7, 2.3):
            v, rec = dsf.phase_real(big*np.exp(1j*th))
            self.assertEqual(rec['path'], 'real'); self.assertLess(rec['imag_rel'], 1e-14)


class ComplexSources(unittest.TestCase):
    device = 'cpu'

    @classmethod
    def setUpClass(cls):
        if cls.device == 'gpu':
            try:
                import cupy as cp
                cp.cuda.runtime.getDeviceCount()
            except Exception as exc:                        # no CuPy or no device
                raise unittest.SkipTest(f'GPU unavailable: {exc}')
        cls.cl = lattices.LatticeCluster('kagome', (3, 0), (0, 2))
        cls.model = cls.cl.heisenberg(1)
        cls.sec = {}
        for k in cls.cl.momenta():
            e = dsf.TranslationSector(cls.model, 9, cls.cl, k, device=cls.device)
            cls.sec[tuple(np.round(k, 12))] = e
        cls.real = [e for e in cls.sec.values() if e.real]
        assert cls.real, 'no real translation sector'

    def vec(self, e, seed, cplx=True):
        rng = np.random.default_rng(seed)
        v = rng.standard_normal(e.dim) + (1j*rng.standard_normal(e.dim) if cplx else 0)
        return e.xp.asarray(v)

    def host(self, a):
        return a.get() if hasattr(a, 'get') else a

    def test_batched_product(self):
        for e in self.real:
            fast, slow = dsf._ComplexEngine(e), dsf._ComplexEngine(e, batched=False)
            self.assertIsNotNone(fast._apply); self.assertIsNone(slow._apply)
            x = self.vec(e, 1); xp = e.xp
            y1 = xp.empty_like(x); y2 = xp.empty_like(x)
            slow.matvec(x, y1); fast.matvec(x, y2)
            ref = self.host(y1)
            self.assertLess(np.abs(self.host(y2) - ref).max()/np.abs(ref).max(), 1e-13)
            r = self.vec(e, 2); y3 = r.copy(); fast.matvec(x, y3, accumulate=True)          # accumulate
            self.assertLess(np.abs(self.host(y3) - self.host(r) - ref).max()/np.abs(ref).max(), 1e-13)
            z = x.copy(); fast.matvec(z, z)                                               # input is the output
            self.assertLess(np.abs(self.host(z) - ref).max()/np.abs(ref).max(), 1e-13)

    def test_spectrum_paths(self):
        e = self.real[0]
        u = self.vec(e, 3, cplx=False)
        cases = [('real input', u, 'real'), ('phase times real', u*np.exp(0.7j), 'real'),
                 ('complex', self.vec(e, 4), 'complex')]
        for name, phi, path in cases:
            a = dsf.spectrum(e, phi, -8.0, steps=25)
            b = dsf.spectrum(e, e.xp.asarray(phi, dtype=e.xp.complex128), -8.0, steps=25, fast=False)
            self.assertEqual(a['source']['path'], path, name)
            if path == 'complex':
                self.assertTrue(a['source']['batched'], name)
            self.assertTrue(close(moments(a), moments(b)), name)
            self.assertAlmostEqual(a['direct_first_moment'], b['direct_first_moment'], delta=1e-9*max(1, abs(b['direct_first_moment'])))

    def test_physical_probe(self):
        zero = tuple(np.round((0.0, 0.0), 12))
        src = self.sec[zero]
        hs.lanczos(src, tol=1e-12, rtol=1e-10, maxit=600, seed=5)
        psi, E0, res = hs.ground_state_vector(src)
        for k, dst in self.sec.items():
            if not dst.real:
                continue
            phi = dsf.sz_q(src, dst, dst.momentum, psi)
            a = dsf.spectrum(dst, phi, E0, steps=30)
            b = dsf.spectrum(dst, phi, E0, steps=30, fast=False)
            self.assertTrue(close(moments(a), moments(b)), str(k))
            self.assertIn(a['source']['path'], ('real', 'complex', 'zero'))   # S^z(q=0) |psi> = 0 at S_z = 0


class ComplexSourcesGPU(ComplexSources):
    device = 'gpu'


if __name__ == '__main__':
    unittest.main()
