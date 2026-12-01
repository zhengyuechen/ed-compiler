#!/usr/bin/env python3
"""Cluster only: exact slab and full-schedule checks with real CuPy or fakecupy.

Defaults are the requested small YC6 cylinder (2,3), D=48, nup=8, K=0,
seed=0, three random vectors per solve. No check is run on import.
EDC_TREE selects the tree; put fakecupy on PYTHONPATH only for CPU emulation.
"""
import os
from pathlib import Path
import sys

TREE = Path(os.environ.get('EDC_TREE', Path(__file__).resolve().parents[3])).resolve()
sys.path.insert(0, str(TREE))

import numpy as np
import cupy as cp
import edc_dmrg as ed
import edc_dmrg_gpu as eg
import edc_dmrg_gpu3g as grouped
from edc_dmrg_gpu3g1slab import ProductG1slab, DMRGGPU3g1slab
from edc_dmrg_gpu3g1slab_lut import ProductG1slabLUT, DMRGGPU3g1slabLUT, _tables, _tables_reference
from edc_dmrg_gpu3g1slab_lut_split import SplitLUTEngine, split_rows


def require(ok, message):
    print(('PASS: ' if ok else 'FAIL: ') + message, flush=True)
    if not ok:
        raise AssertionError(message)


def equal(a, b, message):
    a, b = cp.asnumpy(a), cp.asnumpy(b)
    # array_equal is the requested gate; also check signed zeros bit for bit.
    same = np.array_equal(a, b) and np.array_equal(a.view(np.uint64), b.view(np.uint64))
    if not same:
        diff = float(np.max(np.abs(a - b))) if a.size else 0.0
        print(f'FAIL: {message}; largest absolute difference {diff!r}', flush=True)
        raise AssertionError(message)


def original_sl(h):
    eg._launch('sl_build', h.SL.size,
               (h.Mb, h.SL, np.int64(h.SL.size), np.int32(h.nL), np.int32(h.S), np.int32(h.NTL),
                h.SLoff, h.C, h.DL, h.srcL, h.wstL, h.cst, h.cumc, h.Moff, *h.tL))


def original_sr(h):
    eg._launch('sr_build', h.SR.size,
               (h.U, h.SR, np.int64(h.SR.size), np.int32(h.nR), np.int32(h.S), np.int32(h.NTR),
                h.SRoff, h.WRg, h.DR, h.srcR, h.wstR, h.rst, h.cumr, h.Uoff, *h.tR))


def check_product(eng, r, rng):
    a, b = ProductG1slab(eng, r, {}), ProductG1slabLUT(eng, r, {})
    for left, present, device in ((True, b.hasL, b.lutL), (False, b.hasR, b.lutR)):
        if not present:
            continue
        side = 'SL' if left else 'SR'
        actual, reference = _tables(b.p, left), _tables_reference(b.p, left)
        for index, (table, ref, uploaded) in enumerate(zip(actual, reference, device)):
            require(table.shape == ref.shape and table.dtype == ref.dtype
                    and table.tobytes() == ref.tobytes(),
                    f'layer {r} {side} table {index}: vectorised == loop reference bit for bit')
            uploaded = cp.asnumpy(uploaded)
            require(uploaded.shape == ref.shape and uploaded.dtype == ref.dtype
                    and uploaded.tobytes() == ref.tobytes(),
                    f'layer {r} {side} table {index}: uploaded == loop reference bit for bit')
    for trial in range(3):
        v = cp.asarray(rng.standard_normal(a.n))
        a.Mb[...] = v; b.Mb[...] = v
        if a.hasL:
            a.SL.fill(np.nan); b.SL.fill(np.nan)
            original_sl(a); b.build_sl()
            equal(a.SL, b.SL, f'layer {r} vector {trial} SL')
        # Capture/compare SL above: SR aliases it in both products.
        a.to_u(v); b.U[...] = a.U
        if a.hasR:
            a.SR.fill(np.nan); b.SR.fill(np.nan)
            original_sr(a); b.build_sr()
            equal(a.SR, b.SR, f'layer {r} vector {trial} SR')
        a.SL.fill(np.nan); b.SL.fill(np.nan)
        equal(a.apply(v), b.apply(v), f'layer {r} vector {trial} whole product')
    # Force unmatched terms too: normal stacked plans need not contain holes.
    # These are private Product device tables, so the engine plan is untouched.
    if a.hasL:
        a.srcL.fill(-1); b.lutL[1][:, 0].fill(-1)
        a.SL.fill(np.nan); b.SL.fill(np.nan)
        original_sl(a); b.build_sl()
        equal(a.SL, b.SL, f'layer {r} unmatched SL')
        require(np.all(cp.asnumpy(b.SL) == 0.0), f'layer {r}: unmatched SL overwrites shared slab with zero')
    if a.hasR:
        a.srcR.fill(-1); b.lutR[2][:, 0].fill(-1)
        a.SR.fill(np.nan); b.SR.fill(np.nan)
        original_sr(a); b.build_sr()
        equal(a.SR, b.SR, f'layer {r} unmatched SR')
        require(np.all(cp.asnumpy(b.SR) == 0.0), f'layer {r}: unmatched SR overwrites shared slab with zero')
    require(eg._launch is ORIGINAL_LAUNCH, f'layer {r}: apply restored original launcher')


def print_utilisation(samples):
    """Weight each Product's lane ratio by its number of apply calls."""
    for r in (2, 4, 6):
        for side in ('slab_sl', 'slab_sr'):
            active = [v for row in samples for v in row['visits']
                      if v['r'] == r and v['calls'] and v['lut_utilisation'][side]['tiles']]
            calls = sum(v['calls'] for v in active)
            utilisation = (sum(v['calls']*v['lut_utilisation'][side]['utilisation'] for v in active)/calls
                           if calls else None)
            value = f'{utilisation:.8%}' if utilisation is not None else 'n/a (no active side in small model)'
            print(f'1slablutsplit layer {r} {side}: call-weighted utilisation {value}; calls {calls}', flush=True)


ORIGINAL_LAUNCH = eg._launch


def main():
    emulated = not hasattr(cp.cuda, 'device')
    if emulated:
        grouped._LIB = False
        if not hasattr(cp.cuda, 'memory'):
            cp.cuda.memory = type('memory', (), dict(OutOfMemoryError=MemoryError))
    else:
        require(grouped._cublas() is not None, 'real GPU check uses grouped cuBLAS')
    print('backend: ' + ('fakecupy (CPU)' if emulated else 'real CuPy (GPU)'), flush=True)
    model = ed.Model(ed.kagome_cylinder(2, 3))
    seen = set(); rng = np.random.default_rng(7)

    class CheckedBaseline(DMRGGPU3g1slab):
        def solve(self, r, tol=1e-6, maxit=None):
            # Every layer state at every solve, including after truncation.
            check_product(self, r, rng)
            seen.add(r)
            return super().solve(r, tol, maxit)

    results = {}
    for name, cls in (('1slab', CheckedBaseline), ('1slablut', DMRGGPU3g1slabLUT),
                      ('1slablutsplit', SplitLUTEngine)):
        cp.random.seed(0)
        E, eng, rows = eg.run(model, 48, nup=8, K=0, cls=cls, seed=0, log=None)
        # Snapshot timings before the diagnostic product, as accept_run does.
        if name == '1slablutsplit':
            samples = split_rows(eng.slab_samples)
            for sw in rows:
                visits = [row for row in samples if row['sweep'] == sw['sweep']]
                for key, names in (('copy', ('copy_in', 'copy_out')),
                                   ('slab', ('slab_sl', 'slab_sr', 'slab_hr')),
                                   ('gemm', ('gemm_l', 'gemm_r')),
                                   ('layout', ('layout_m2u', 'layout_u2m'))):
                    timed = sum(row['seconds'][k] for row in visits for k in names)
                    require(abs(timed - sw['gpu'].get(key, 0.0)) < 1e-6,
                            f'split sweep {sw["sweep"]} {key} reconciliation')
                require(sum(row['calls'] for row in visits) == sw['products'],
                        f'split sweep {sw["sweep"]} product count')
            print_utilisation(samples)
        _, h, x = eng._dev
        w = h.apply(x); Eq = float(x @ w)
        residual = float(cp.linalg.norm(w - Eq*x))
        results[name] = dict(E=E, rayleigh=Eq, residual=residual, products=eng.stats['products'],
                             trajectory=[(row['E'], row['products']) for row in rows])
        require(any(row['discarded'] > 0 and row['largest_bond'] == 48 for row in eng.sweep_log),
                f'{name}: truncation exercised at saturated D=48')
        print(f'{name}: {len(rows)} sweeps, {eng.stats["products"]} products, residual {residual!r}', flush=True)
    require(seen == set(range(model.n)), 'SL/SR exact checks covered every layer (three vectors per solve)')
    for name in ('1slablut', '1slablutsplit'):
        for key in ('E', 'rayleigh', 'residual', 'products', 'trajectory'):
            require(results['1slab'][key] == results[name][key], f'1slab vs {name}: identical {key}')
    require(eg._launch is ORIGINAL_LAUNCH, 'original kernels remain installed after checks')
    print('PASS: LUT checks complete', flush=True)


if __name__ == '__main__':
    try:
        main()
    except Exception as exc:
        print(f'FAIL: {type(exc).__name__}: {exc}', flush=True)
        raise
