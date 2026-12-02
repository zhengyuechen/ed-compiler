#!/usr/bin/env python3
"""Time per product of a point-group sector (su2ed_symfast, fused) with the q = 0 diagonal and the cost-chosen factor
order switched off/on (four builds, one after the other), and the largest difference of the products to the plain one.

    python explore/su2ed/ab_q0orient.py A1x A1y A2x A2y S Kname irrep [ops|-] [reps] [backend]"""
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
for q0, ori in ((False, False), (True, False), (False, True), (True, True)):
    t0 = time.time()
    M = SF.SU2SymFast(A1, A2, K, St, irr, part=P, AB=AB, ops=ops, backend=backend, q0=q0, orient=ori, log=lambda *z: None)
    setup = time.time() - t0
    xp = M.xp
    if x is None:
        x = M.symmetric(np.random.default_rng(5).standard_normal(M.n))
    y = M.matvec(x)                                              # first product (kernel generation, compile)
    M.timing = dict(E=0.0, H=0.0, F=0.0, n=0)
    best = np.inf
    for _ in range(R):
        if xp is not np:
            xp.cuda.runtime.deviceSynchronize()
        s = time.time(); y = M.matvec(x)
        if xp is not np:
            xp.cuda.runtime.deviceSynchronize()
        best = min(best, time.time() - s)
    yh = y if xp is np else y.get()
    if y0 is None:
        y0 = yh.copy()
    st = getattr(M.eng, 'orient_stats', None)
    out[f'q0={int(q0)} orient={int(ori)}'] = dict(product_s=round(best, 4), setup_s=round(setup, 1),
        rel_diff=float(np.abs(yh - y0).max() / np.abs(y0).max()),
        split={k: round(v / M.timing['n'], 4) for k, v in M.timing.items() if k != 'n'},
        bfirst=None if st is None else [st[0], st[1], round(st[3] / max(st[2], 1), 4)])
    del M, y; gc.collect()
    if backend != 'cpu':
        import cupy as cp; cp.get_default_memory_pool().free_all_blocks()
print(json.dumps(dict(cluster=[A1, A2], S=St, K=Kname, irrep=irr, ops=ops, backend=backend, results=out)), flush=True)
