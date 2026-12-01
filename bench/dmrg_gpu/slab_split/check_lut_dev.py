#!/usr/bin/env python3
"""GPU only: byte-exact device tables and the full saturating YC6 schedule.

Same model as check_lut.py: YC6 (2,3), D=48, nup=8, K=0, seed=0.
EDC_TREE selects the clean tree with the LUT module installed. Real CuPy and
grouped cuBLAS are required; no numerical check is run on import.
"""
import os
from pathlib import Path
import sys
from types import SimpleNamespace

TREE = Path(os.environ.get('EDC_TREE', Path(__file__).resolve().parents[3])).resolve()
sys.path.insert(0, str(TREE))

import numpy as np
import cupy as cp
import edc_dmrg as ed
import edc_dmrg_gpu as eg
import edc_dmrg_gpu3g as grouped
from edc_dmrg_gpu3g1slab import DMRGGPU3g1slab
from edc_dmrg_gpu3g1slab_lut import (
    ProductG1slabLUTDev, DMRGGPU3g1slabLUT, DMRGGPU3g1slabLUTDev,
    _tables, _tables_device,
)
from edc_dmrg_gpu3g1slab_lut_split import SplitLUTDevEngine, split_rows
from lut_pair_assess import reconcile


def require(ok, message):
    print(('PASS: ' if ok else 'FAIL: ') + message, flush=True)
    if not ok:
        raise AssertionError(message)


def check_tables(p, left, message, actual=None):
    reference = _tables(p, left)
    actual = _tables_device(p, left) if actual is None else actual
    require(len(actual) == len(reference), message + ': table count')
    for index, (device, host) in enumerate(zip(actual, reference)):
        table = cp.asnumpy(device)
        require(table.dtype == host.dtype and table.shape == host.shape
                and table.tobytes() == host.tobytes(),
                f'{message} table {index}: dtype, shape and bytes')


def synthetic_checks():
    # Leading/interior/trailing zero-width segments force upper_bound through
    # repeated offsets. Overlapping terms and a negative start force the first
    # matching term rule; gaps and missing sources force all -1 / base zero.
    p = SimpleNamespace(
        WL=np.array([3, 0, 4, 2], np.int32), C=np.array([785, 5, 0, 6], np.int32),
        R=np.array([8, 0, 3, 4], np.int32), WR=np.array([779, 6, 0, 9], np.int32),
        DL=np.array([2, 1, 4, 2], np.int32), DR=np.array([300, 5, 2, 1], np.int32),
        srcL=np.array([[0, 0, -1], [1, -1, -1], [2, 0, -1], [-1, -1, -1]], np.int32),
        wstL=np.array([[1, 0, 0], [0, 0, 0], [-1, 0, 0], [0, 0, 0]], np.int32),
        srcR=np.array([[0, 0, -1], [1, -1, -1], [2, -1, -1], [-1, -1, -1]], np.int32),
        wstR=np.array([[1, 0, 0], [-1, 0, 0], [0, 0, 0], [0, 0, 0]], np.int32),
        cw=[np.array(a, np.int32) for a in ([0, 2, 0, 783, 0], [0, 0, 5, 0, 0],
                                          [0, 0, 0, 0, 0], [0, 1, 0, 5, 0])],
        rh=[np.array(a, np.int32) for a in ([0, 2, 0, 6, 0], [0, 0, 0, 0, 0],
                                          [0, 1, 0, 2, 0], [0, 0, 4, 0, 0])],
        Moff=np.array([0, 2**33, 2**34, 2**35, 2**36], np.int64),
        Uoff=np.array([2**33, 2**34, 2**35, 2**36, 2**37], np.int64))
    for left in (True, False):
        side = 'SL' if left else 'SR'
        check_tables(p, left, f'synthetic {side}: zeros, gaps, overlap, partial/wide tiles, int64 bases')
    # Nonzero rows with no columns, and nonzero columns with no rows: both
    # must discard all records and use exactly the inherited one-element dummy.
    p.C.fill(0); p.WR.fill(0)
    p.cw = [np.zeros(5, np.int32) for _ in range(4)]
    for left in (True, False):
        check_tables(p, left, f'empty zero-width slab left={left}')
    p.C[:] = 5; p.WR[:] = 7; p.WL.fill(0); p.R.fill(0)
    p.cw = [np.array([0, 0, 5, 0, 0], np.int32) for _ in range(4)]
    p.rh = [np.zeros(5, np.int32) for _ in range(4)]
    for left in (True, False):
        check_tables(p, left, f'empty zero-height slab left={left}')


def main():
    require(hasattr(cp.cuda, 'device') and grouped._cublas() is not None,
            'real GPU check uses grouped cuBLAS')
    synthetic_checks()
    model = ed.Model(ed.kagome_cylinder(2, 3))
    seen = set(); solves = 0
    original_launch = eg._launch

    class CheckedBaseline(DMRGGPU3g1slab):
        def solve(self, r, tol=1e-6, maxit=None):
            nonlocal solves
            solves += 1
            # Check both sides even if absent in this Product, plus the path
            # reusing the Product's already uploaded device plan arrays.
            h = ProductG1slabLUTDev(self, r, {})
            for left, present, tables in ((True, h.hasL, h.lutL), (False, h.hasR, h.lutR)):
                message = f'solve {solves} layer {r} left={left}'
                check_tables(h.p, left, message + ' standalone')
                if present:
                    check_tables(h.p, left, message + ' reused plan arrays', tables)
            seen.add(r)
            return super().solve(r, tol, maxit)

    results = {}
    for name, cls in (('1slab', CheckedBaseline), ('1slablut', DMRGGPU3g1slabLUT),
                      ('1slablutdev', DMRGGPU3g1slabLUTDev), ('1slablutdevsplit', SplitLUTDevEngine)):
        cp.random.seed(0)
        E, eng, rows = eg.run(model, 48, nup=8, K=0, cls=cls, seed=0, log=None)
        # Freeze the nine-stage sample before the extra residual matvec.
        if name == '1slablutdevsplit':
            total = {}
            for sw in rows:
                for key, value in sw['gpu'].items():
                    total[key] = total.get(key, 0.0) + value
            run = dict(summary=dict(seconds_by_part=total, products=eng.stats['products']),
                       slab_split=split_rows(eng.slab_samples), sweeps=rows, reslog=eng.reslog)
            for key, ok in reconcile(run).items():
                require(ok, 'device split reconciliation: ' + key)
        _, h, x = eng._dev
        w = h.apply(x); Eq = float(x @ w)
        residual = float(cp.linalg.norm(w - Eq*x))
        results[name] = dict(E=E, rayleigh=Eq, residual=residual, products=eng.stats['products'],
                             trajectory=[(row['E'], row['products']) for row in rows])
        require(any(row['discarded'] > 0 and row['largest_bond'] == 48 for row in eng.sweep_log),
                f'{name}: truncation exercised at saturated D=48')
    require(seen == set(range(model.n)), 'device tables checked at every layer of the full schedule')
    for name in ('1slablut', '1slablutdev', '1slablutdevsplit'):
        for key in ('E', 'rayleigh', 'residual', 'products', 'trajectory'):
            require(results['1slab'][key] == results[name][key], f'1slab vs {name}: identical {key}')
    require(eg._launch is original_launch, 'original kernels remain installed after checks')


if __name__ == '__main__':
    try:
        main()
    except AssertionError:
        raise SystemExit(1)
    except Exception as exc:
        print(f'FAIL: {type(exc).__name__}: {exc}', flush=True)
        raise SystemExit(1)
