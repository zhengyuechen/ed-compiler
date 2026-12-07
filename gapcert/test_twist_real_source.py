"""Host-only source and selection checks; no GPU or numerical eigensolves."""
import sys
import types
import unittest

import edc
from gapcert.twist_torus import TwistTorus, lean_source_twist, select_real


class RealSourceTest(unittest.TestCase):
    def test_sources_and_selection(self):
        # Source generation itself must not require a GPU installation.
        original = sys.modules.get('cupy')
        sys.modules['cupy'] = types.ModuleType('cupy')
        count = 0
        try:
            for name in ('12', '18b'):
                for twist in ((0, 0), (0, 1), (1, 0), (1, 1)):
                    tt = TwistTorus(name, twist)
                    self.assertTrue(all(complex(c).imag == 0 for v in tt.model.bonds.values() for c in v))
                    gen = edc.Gen(tt.model, tt.N//2, tt.group, 1, 'static')
                    gen.source()
                    for k in range(tt.g):
                        chars = tt.chars(k)
                        expected = k == 0 or (tt.g % 2 == 0 and k == tt.g//2)
                        self.assertEqual(select_real(tt, chars), expected)
                        self.assertFalse(select_real(tt, chars, 'off'))
                        if not expected:
                            with self.assertRaises(ValueError):
                                select_real(tt, chars, 'on')
                        complex_src = lean_source_twist(gen, chars)
                        real_src = lean_source_twist(gen, chars, real=True)
                        intended = '\n'.join(line for line in complex_src.split('\n')
                                             if not line.startswith('#include <cupy/complex.cuh>')
                                             and not line.startswith('__device__ const double CHI['))
                        intended = intended.replace('complex<double>(CHR[gm], CHI[gm])', 'CHR[gm]')
                        intended = intended.replace('const complex<double>* __restrict__ x, complex<double>* y',
                                                    'const double* __restrict__ x, double* y')
                        intended = intended.replace('complex<double> acc(0.0, 0.0)', 'double acc = 0.0')
                        self.assertEqual(real_src, intended)
                        self.assertNotIn('complex<double>', real_src)
                        self.assertNotIn('CHI[', real_src)
                        count += 1
        finally:
            if original is None:
                del sys.modules['cupy']
            else:
                sys.modules['cupy'] = original
        print(f'Checked {count} sector sources across 2 clusters and 4 twists each')


class ReplayTest(unittest.TestCase):
    def test_replay_real_and_complex(self):
        import importlib
        from unittest.mock import patch
        import numpy as np
        from scipy.linalg import eigh_tridiagonal
        from gapcert.twist_torus import TwistEngine

        class Array(np.ndarray):
            def get(self, out, blocking=False):
                out[:] = self
            def set(self, src):
                self[:] = src

        def array(a):
            return np.asarray(a).view(Array)

        class RandomState:
            def __init__(self, seed):
                self.rs = np.random.RandomState(seed)
            def standard_normal(self, n):
                return array(self.rs.standard_normal(n))

        class Stream:
            def synchronize(self):
                pass

        class Pool:
            def free_all_blocks(self):
                pass

        def elementwise(_inputs, _outputs, _code, name):
            def call(x, a, out, *args):
                if name == 'tw_ritz_accum':
                    out[:] = out + a*x
                else:
                    out[:] = out - a*x
            return call

        def raw_kernel(_code, _name):
            def call(_grid, _block, args):
                u, v, a, partial, n = args
                u[:] = u-a*v
                for j in range(len(partial)):
                    part = u[j*256:min(int(n), (j+1)*256)]
                    partial[j] = np.dot(part, part)
            return call

        cp = types.ModuleType('cupy')
        cp.float64, cp.complex128 = np.float64, np.complex128
        cp.empty = lambda n, dtype: array(np.empty(n, dtype))
        cp.zeros = lambda n, dtype: array(np.zeros(n, dtype))
        cp.sum = np.sum
        cp.random = types.SimpleNamespace(RandomState=RandomState)
        cp.RawKernel = raw_kernel
        cp.ElementwiseKernel = elementwise
        cp.get_default_memory_pool = lambda: Pool()
        cp.cublas = types.SimpleNamespace(dot=np.dot, dotc=np.vdot)
        cp.cuda = types.SimpleNamespace(Stream=types.SimpleNamespace(null=Stream()),
                                       runtime=types.SimpleNamespace(memGetInfo=lambda: (16*2**30, 16*2**30)),
                                       alloc_pinned_memory=lambda n: bytearray(n))
        with patch.dict(sys.modules, {'cupy': cp}):
            # Reload if another test or caller already imported it with another backend.
            sys.modules.pop('edc.ed.gpu', None)
            gpu = importlib.import_module('edc.ed.gpu')
            try:
                rng = np.random.RandomState(23)
                for real in (True, False):
                    matrix = rng.normal(size=(18, 18))
                    if not real:
                        matrix = matrix + 1j*rng.normal(size=(18, 18))
                    matrix = (matrix + matrix.conj().T)/2
                    eng = TwistEngine.__new__(TwistEngine)
                    eng.cp, eng.real, eng.dim = cp, real, len(matrix)
                    def apply(x, y, beta=0.0):
                        y[:] = matrix @ x - beta*y
                        return y
                    eng.apply = apply
                    result = eng.lowest(nev=2, maxit=7, stable=100, seed=7, dense_below=0)
                    w, U = eigh_tridiagonal(result['A'], result['B'][:-1])
                    expected = abs(result['B'][-1]*U[-1, :2])
                    for host in (False, True, None):
                        rr = eng.true_residuals(result, host=host)
                        self.assertTrue(rr['replay_identical'])
                        self.assertEqual(rr['replay_max_diff'], 0.0)
                        np.testing.assert_allclose(rr['energies_rayleigh'], w[:2], rtol=1e-13, atol=1e-13)
                        np.testing.assert_allclose(rr['true_residuals'], expected, rtol=1e-12, atol=1e-13)
                    cp.cuda.runtime.memGetInfo = lambda: (0, 16*2**30)
                    self.assertTrue(eng.true_residuals(result, levels=(0,))['host'])
                    cp.cuda.runtime.memGetInfo = lambda: (16*2**30, 16*2**30)
                    # Deliberately perturb a recorded coefficient to exercise the flag.
                    changed = dict(result, A=result['A'].copy())
                    changed['A'][3] += 1e-8
                    rr = eng.true_residuals(changed, levels=(0,))
                    self.assertFalse(rr['replay_identical'])
                    self.assertAlmostEqual(rr['replay_max_diff'], 1e-8, places=14)
                    print(f"{'real' if real else 'complex'}: replay max diff=0; "
                          f"residuals={expected.tolist()}; host/device/auto passed")
            finally:
                sys.modules.pop('edc.ed.gpu', None)


if __name__ == '__main__':
    unittest.main()
