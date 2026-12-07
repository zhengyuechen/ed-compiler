#!/usr/bin/env python3
"""Unit test for optional TRLan + FP32 Krylov basis mode in DMRGGPU3g1slab."""
import os
import sys
import unittest
try:
    import cupy as cp
    HAVE_GPU = cp.cuda.runtime.getDeviceCount() > 0
except Exception:
    HAVE_GPU = False

_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), '..'))
sys.path.insert(0, os.path.join(_ROOT, 'src'))

if HAVE_GPU:
    import edc_dmrg as ed  # noqa: E402
    import edc_dmrg_sharedslab as e1s  # noqa: E402


@unittest.skipUnless(HAVE_GPU, 'needs a GPU')
class TestDMRGTRLan(unittest.TestCase):
    def test_default_off_and_trlan_convergence(self):
        lat = ed.kagome_cylinder(3, 3)  # 24-spin YC6
        model = ed.Model(lat)
        nup = lat.N // 2
        K = 0

        eng_base = e1s.DMRGGPU3g1slab(model, nup, K, seed=0)
        self.assertIsNone(eng_base.trlan)
        for Dw in (100, 200):
            eng_base.sweep(Dw, 1e-2, tol=1e-4, noise=1e-4)
        for al in (1e-2, 1e-3, 1e-4, 1e-5):
            eng_base.sweep(400, al, tol=3e-5, noise=0.0)
        for _ in range(2):
            E_base = eng_base.sweep(400, 0.0, tol=1e-6, noise=0.0)
        peak_base = eng_base.peak
        del eng_base
        cp.get_default_memory_pool().free_all_blocks()

        eng_tr = e1s.DMRGGPU3g1slab(model, nup, K, seed=0, trlan=(12, 4), trlan_fp32=True)
        for Dw in (100, 200):
            eng_tr.sweep(Dw, 1e-2, tol=1e-4, noise=1e-4)
        for al in (1e-2, 1e-3, 1e-4, 1e-5):
            eng_tr.sweep(400, al, tol=3e-5, noise=0.0)
        for _ in range(2):
            E_tr = eng_tr.sweep(400, 0.0, tol=1e-6, noise=0.0)
        peak_tr = eng_tr.peak
        _, H, x = eng_tr._dev                 # the Ritz value of the last solve is the FP64 Rayleigh quotient of its vector
        rq = float(x @ H.apply(x)) / float(x @ x)
        del eng_tr, H, x
        cp.get_default_memory_pool().free_all_blocks()

        self.assertLess(abs(E_tr - E_base), 1e-7)
        self.assertLess(abs(E_tr - rq), 1e-10)
        self.assertLess(peak_tr, peak_base)


if __name__ == '__main__':
    unittest.main()
