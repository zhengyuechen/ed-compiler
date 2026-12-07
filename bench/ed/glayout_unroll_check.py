#!/usr/bin/env python3
"""LayoutEngine on a GPU: whole products with the pair kernel's bond loop unrolled (pair_unroll=True, the default) against
the generic kernel (pair_unroll=False), on the same engine: largest relative difference of H x, the ground-state energy
of a short Lanczos run with each, and the best time of a product.

Usage: glayout_unroll_check.py KIND A1x,A1y,A2x,A2y J ALPHA NUP BLOCK[,BLOCK...] [--precision fp64|fp32] [--real-form]
       [--reps 5] [--fold table|fly|scatter] [--expand table|fly]"""
import sys, os, json, time, argparse
sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))), 'src'))
import numpy as np
import cupy as cp
import edc, edc.lattice.clusters as L, edc.hubbard.sym as hs, edc.ed.glayout as edc_glayout


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('kind'); ap.add_argument('vectors'); ap.add_argument('J'); ap.add_argument('alpha', type=float)
    ap.add_argument('nup', type=int); ap.add_argument('blocks')
    ap.add_argument('--precision', default='fp64'); ap.add_argument('--real-form', action='store_true')
    ap.add_argument('--reps', type=int, default=5); ap.add_argument('--fold'); ap.add_argument('--expand')
    a = ap.parse_args()
    v = [int(t) for t in a.vectors.split(',')]; J = [float(t) for t in a.J.split(',')]
    cl = L.LatticeCluster(a.kind, (v[0], v[1]), (v[2], v[3])); N = cl.N
    model = edc.SpinHalfModel(N)
    for sh, Jv in enumerate(J, start=1):
        if Jv:
            for b0, b1 in cl.bonds(sh):
                model.zz(b0, b1, Jv); model.exchange(b0, b1, Jv*a.alpha)
    blocks = hs.sectors(cl, a.nup, N-a.nup)
    for bi in [int(t) for t in a.blocks.split(',')]:
        k, ir, fl, pops, mult = blocks[bi]
        cp.get_default_memory_pool().free_all_blocks()
        kw = dict(device='gpu', point_ops=pops, precision=a.precision, real_form=a.real_form)
        if a.fold:
            kw['fold'] = a.fold
        if a.expand:
            kw['expand'] = a.expand
        e = edc_glayout.LayoutEngine(model, a.nup, cl, k, ir, fl, **kw)
        rec = dict(kind=a.kind, N=N, nup=a.nup, block=bi, irrep=ir, dim=int(e.dim), real=bool(e.real), antiunitary=bool(e.antiunitary),
                   precision=a.precision, expand=e.expand, fold=e.fold, nb=sorted({int(b['nb']) for b in e._bs.values()}))
        from edc.hubbard.sym import _random_vector
        x = e.project(_random_vector(cp, e.dim, e.real, 7, e.fp32)); y = {}
        for u in (False, True):
            e.pair_unroll = u
            yy = cp.empty_like(x); e.matvec(x, yy); y[u] = yy
            rec[f't_unroll_{int(u)}'] = e.time_matvec(a.reps)
            E = e.ground_energy(tol=1e-10, maxit=300, seed=5)
            rec[f'E0_unroll_{int(u)}'] = float(E[0] if np.ndim(E) else E)
        rec['max_rel_diff'] = float(cp.abs(y[True] - y[False]).max() / cp.abs(y[False]).max())
        rec['speedup'] = rec['t_unroll_0'] / rec['t_unroll_1']
        print(json.dumps(rec), flush=True)
        del e, x, y
        cp.get_default_memory_pool().free_all_blocks()


if __name__ == '__main__':
    main()
