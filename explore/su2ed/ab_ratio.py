#!/usr/bin/env python3
"""CPU point-group product with q0 on: no factor-order choice against the choice at several cost ratios (b-first only
when it costs < ratio x a-first), each timed with the stage-2 row tiles off and on (best of R products).

    python explore/su2ed/ab_ratio.py A1x A1y A2x A2y S Kname irrep [ops|-] [reps] [ratios, e.g. 0.98,0.85,0.7,0.5]"""
import sys, os, time, json, gc
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import su2ed_proto as S, su2ed_adapt as AD, su2ed_symfast as SF

a = sys.argv[1:]
A1, A2, St, Kname, irr = (int(a[0]), int(a[1])), (int(a[2]), int(a[3])), int(a[4]), a[5], a[6]
ops = a[7].split(',') if len(a) > 7 and a[7] != '-' else None
R = int(a[8]) if len(a) > 8 else 5
ratios = [float(r) for r in a[9].split(',')] if len(a) > 9 else [0.98, 0.85, 0.7, 0.5]
E0 = S.KagomeSU2(A1, A2, Stot=St); P = E0.part
K = P.zero if Kname == 'G' else next(i for i in range(P.nk) if i != P.zero and P.add[i, i] == P.zero)
AB = AD.AdaptedBasis(E0, log=lambda *x: None)
x = y0 = None; out = {}
for ratio in [None] + ratios:
    if ratio is not None:
        os.environ['SU2ED_ORIENT_RATIO'] = str(ratio)
    M = SF.SU2SymFast(A1, A2, K, St, irr, part=P, AB=AB, ops=ops, backend='cpu', q0=True, orient=ratio is not None, log=lambda *z: None)
    if x is None:
        x = M.symmetric(np.random.default_rng(5).standard_normal(M.n))
    res = {}
    for rt in (False, True):
        M.eng.rowt2 = rt
        y = M.matvec(x); best = np.inf
        for _ in range(R):
            s = time.perf_counter(); y = M.matvec(x); best = min(best, time.perf_counter() - s)
        if y0 is None:
            y0 = y.copy()
        res[f'rowt2={int(rt)}'] = dict(product_s=round(best, 4), rel_diff=float(np.abs(y - y0).max() / np.abs(y0).max()))
    st = getattr(M.eng, 'orient_stats', None)
    res['bfirst'] = None if st is None or ratio is None else [st[0], st[1], round(st[3] / max(st[2], 1), 4)]
    out['none' if ratio is None else f'ratio={ratio}'] = res
    del M; gc.collect()
print(json.dumps(dict(cluster=[A1, A2], S=St, K=Kname, irrep=irr, ops=ops, results=out)), flush=True)
