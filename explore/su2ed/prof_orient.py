#!/usr/bin/env python3
"""Per-step time of the fused CPU product of a point-group sector (su2ed_symfast), with and without the cost-chosen
factor order: steps tagged a-first (stage 2 reads T as operand B) or b-first (T as operand A), with tasks, GEMMs,
flops and the best time per step over R products.  q = 0 diagonal on in both builds.

    python explore/su2ed/prof_orient.py A1x A1y A2x A2y S Kname irrep [ops|-] [reps]"""
import sys, os, time, json
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import su2ed_proto as S, su2ed_adapt as AD, su2ed_symfast as SF

a = sys.argv[1:]
A1, A2, St, Kname, irr = (int(a[0]), int(a[1])), (int(a[2]), int(a[3])), int(a[4]), a[5], a[6]
ops = a[7].split(',') if len(a) > 7 and a[7] != '-' else None
R = int(a[8]) if len(a) > 8 else 5
E0 = S.KagomeSU2(A1, A2, Stot=St); P = E0.part
K = P.zero if Kname == 'G' else next(i for i in range(P.nk) if i != P.zero and P.add[i, i] == P.zero)
AB = AD.AdaptedBasis(E0, log=lambda *x: None)
out = {}
for ori in (False, True):
    M = SF.SU2SymFast(A1, A2, K, St, irr, part=P, AB=AB, ops=ops, backend='cpu', q0=True, orient=ori, log=lambda *z: None)
    eng = M.eng
    x = M.symmetric(np.random.default_rng(5).standard_normal(M.n))
    M.matvec(x); M.matvec(x)
    Tp = eng.T.ctypes.data; Te = Tp + eng.T.nbytes
    rec = []; orig = eng._run_fused
    def timed(c1, c2, orig=orig, rec=rec):
        s = time.perf_counter(); orig(c1, c2); rec.append(time.perf_counter() - s)
    eng._run_fused = timed
    best = None; tot = np.inf
    for _ in range(R):
        rec.clear(); s = time.perf_counter(); M.matvec(x); tt = time.perf_counter() - s
        v = np.array(rec); best = v if best is None else np.minimum(best, v); tot = min(tot, tt)
    eng._run_fused = orig
    steps = [(pair, t1, t2) for pair, t1, t2 in eng.exe3 if t2 is not None]
    assert len(steps) == len(best), (len(steps), len(best))
    rows = []
    for (pair, t1, t2), tm in zip(steps, best):
        kind = 'b' if np.any((t2['A'] >= Tp) & (t2['A'] < Te)) else 'a'
        f1 = float((2.0 * t1['m'] * t1['nn'] * t1['k']).sum()); f2 = float((2.0 * t2['m'] * t2['nn'] * t2['k']).sum())
        fam1 = float(np.mean(t2['kid'] >= 0)) if len(t2['kid']) else 0.0
        rows.append(dict(kind=kind, pair=list(pair), ntask=int(t1['ntask']), n1=int(len(t1['m'])), n2=int(len(t2['m'])),
                         Gflop=round((f1 + f2) / 1e9, 4), ms=round(tm * 1e3, 3), spec2=round(fam1, 3)))
    summ = {}
    for kd in ('a', 'b'):
        rr = [r for r in rows if r['kind'] == kd]
        if rr:
            t_ = sum(r['ms'] for r in rr); f_ = sum(r['Gflop'] for r in rr)
            summ[kd] = dict(steps=len(rr), ms=round(t_, 2), Gflop=round(f_, 3), GFs=round(f_ / max(t_, 1e-9) * 1e3, 1),
                            median_tasks=float(np.median([r['ntask'] for r in rr])), median_step_ms=float(np.median([r['ms'] for r in rr])))
    worst = sorted(rows, key=lambda r: -r['ms'])[:8]
    out[f'orient={int(ori)}'] = dict(product_s=round(tot, 4), steps=len(rows), summary=summ, slowest=worst)
    del M, eng
print(json.dumps(dict(cluster=[A1, A2], S=St, K=Kname, irrep=irr, ops=ops, threads=os.environ.get('OMP_NUM_THREADS'), results=out)), flush=True)
