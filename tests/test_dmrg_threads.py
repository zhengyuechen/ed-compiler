#!/usr/bin/env python3
"""CPU layer DMRG threads: every BLAS library is on one thread inside a sweep (also the sweep of a subclass) and
inside each call of the compiled library, and back to its earlier count after; the compiled loops take
EDC_DMRG_THREADS, else OMP_NUM_THREADS."""
import os
import threadpoolctl
import edc.dmrg.layer as L


def blas_threads():
    return [d['num_threads'] for d in threadpoolctl.threadpool_info() if d['user_api'] == 'blas']


saved = {k: os.environ.pop(k, None) for k in ('EDC_DMRG_THREADS', 'OMP_NUM_THREADS')}
try:
    os.environ['OMP_NUM_THREADS'] = '3'
    assert L._threads() == 3
    os.environ['EDC_DMRG_THREADS'] = '2'
    assert L._threads() == 2
finally:
    for k, v in saved.items():
        os.environ.pop(k, None)
        if v is not None:
            os.environ[k] = v

lat = L.kagome_cylinder(2, 2); model = L.Model(lat)
lib, _ = L.library(model)
seen = []


class Probe(L.DMRG):
    def sweep(self, *a, **k):
        seen.append(blas_threads())
        return super().sweep(*a, **k)


with threadpoolctl.threadpool_limits(limits=2, user_api='blas'):
    outside = blas_threads()
    control = bool(outside) and all(n == 2 for n in outside)       # False where the BLAS has no thread control
    eng = Probe(model, lat.N // 2, 0, seed=0)
    for D in (16, 32):
        E = eng.sweep(D, 1e-2)
    assert len(seen) == 2
    if control:
        assert all(n == 1 for s in seen for n in s), seen
        assert blas_threads() == outside, (blas_threads(), outside)
        with L.one_thread_blas():
            assert all(n == 1 for n in blas_threads())
            with L.one_thread_blas():                               # nested: still one, and the outer restore holds
                pass
            assert all(n == 1 for n in blas_threads())
        assert blas_threads() == outside
    else:
        print('no BLAS library with a thread control: thread counts not checked')
assert getattr(L.DMRG.sweep, '_one_thread_blas', False)
print(f'test_dmrg_threads: all checks passed (E = {E:.8f})')
