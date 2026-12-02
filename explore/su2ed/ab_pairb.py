#!/usr/bin/env python3
"""CPU point-group product (su2ed_symfast, fused): storage basis against pair-coupled bases for the pairs (0, 2), (1, 2)
(SU2ED_PAIRB), each with q0 off and on; best of R products, relative difference to the first, planned GEMM flops.

    python explore/su2ed/ab_pairb.py A1x A1y A2x A2y S Kname irrep [ops|-] [reps] [cpu|gpu]"""
import sys, os, time, json, gc
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import su2ed_proto as S, su2ed_adapt as AD, su2ed_symfast as SF

a = sys.argv[1:]
A1, A2, St, Kname, irr = (int(a[0]), int(a[1])), (int(a[2]), int(a[3])), int(a[4]), a[5], a[6]
ops = a[7].split(',') if len(a) > 7 and a[7] != '-' else None
R = int(a[8]) if len(a) > 8 else 5
backend = a[9] if len(a) > 9 else 'cpu'
E0 = S.KagomeSU2(A1, A2, Stot=St); P = E0.part
K = P.zero if Kname == 'G' else next(i for i in range(P.nk) if i != P.zero and P.add[i, i] == P.zero)
AB = AD.AdaptedBasis(E0, log=lambda *x: None)
x = y0 = None; out = {}
for pb in (False, True):
    for q0 in (False, True):
        if pb:
            os.environ['SU2ED_PAIRB'] = '1'
        else:
            os.environ.pop('SU2ED_PAIRB', None)
        t0 = time.time()
        M = SF.SU2SymFast(A1, A2, K, St, irr, part=P, AB=AB, ops=ops, backend=backend, q0=q0, orient=False, log=lambda *z: None)
        setup = time.time() - t0
        if x is None:
            x = M.symmetric(np.random.default_rng(5).standard_normal(M.n))
        xp = M.xp
        sync = (lambda: None) if xp is np else xp.cuda.runtime.deviceSynchronize
        y = M.matvec(x); sync(); M.timing = dict(E=0.0, H=0.0, F=0.0, n=0)
        best = np.inf
        for _ in range(R):
            sync(); s = time.time(); y = M.matvec(x); sync(); best = min(best, time.time() - s)
        y = y if xp is np else y.get()
        if y0 is None:
            y0 = y.copy()
        fl = sum(float((2.0 * c['m'] * c['nn'] * c['k']).sum()) for _, c1, c2 in M.eng.exe for c in [c1] + list(c2)) if backend == 'cpu' else float('nan')
        out[f'pairb={int(pb)} q0={int(q0)}'] = dict(product_s=round(best, 4), setup_s=round(setup, 1), Gflop=round(fl / 1e9, 2),
            rel_diff=float(np.abs(y - y0).max() / np.abs(y0).max()), split={k: round(v / M.timing['n'], 4) for k, v in M.timing.items() if k != 'n'})
        del M, y; gc.collect()
        if backend != 'cpu':
            import cupy as cp; cp.get_default_memory_pool().free_all_blocks()
os.environ.pop('SU2ED_PAIRB', None)
print(json.dumps(dict(cluster=[A1, A2], S=St, K=Kname, irrep=irr, ops=ops, results=out)), flush=True)
