#!/usr/bin/env python3
"""Where the time of the CPU point-group product goes with and without the pair-coupled bases (q0 on): engine phases
(relayout = hooks + pair-basis mixing, fill, fused GEMM steps), the mixing calls alone, and per fused step flops/time.

    python explore/su2ed/prof_pairb.py A1x A1y A2x A2y S Kname irrep [ops|-] [reps]"""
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
for pb in (False, True):
    if pb:
        os.environ['SU2ED_PAIRB'] = '1'
    else:
        os.environ.pop('SU2ED_PAIRB', None)
    M = SF.SU2SymFast(A1, A2, K, St, irr, part=P, AB=AB, ops=ops, backend='cpu', q0=True, orient=False, log=lambda *z: None)
    eng = M.eng
    x = M.symmetric(np.random.default_rng(5).standard_normal(M.n))
    M.matvec(x); M.matvec(x)
    tm = {}; mixt = [0.0]; steps = []
    orig_mv, orig_mix, orig_rf = eng.matvec, eng._mix, eng._run_fused
    eng.matvec = lambda x_, y=None, accumulate=False, timing=None, hooks=None: orig_mv(x_, y, accumulate, tm, hooks)
    def mix(pair, v, back):
        s = time.perf_counter(); orig_mix(pair, v, back); mixt[0] += time.perf_counter() - s
    eng._mix = mix
    def rf(c1, c2):
        s = time.perf_counter(); orig_rf(c1, c2); steps.append(time.perf_counter() - s)
    eng._run_fused = rf
    best = np.inf
    for _ in range(R):
        s = time.perf_counter(); M.matvec(x); best = min(best, time.perf_counter() - s)
    eng.matvec, eng._mix, eng._run_fused = orig_mv, orig_mix, orig_rf
    fl1 = sum(float((2.0 * c1['m'] * c1['nn'] * c1['k']).sum()) for _, c1, _ in eng.exe)
    fl2 = sum(float((2.0 * c['m'] * c['nn'] * c['k']).sum()) for _, _, c2 in eng.exe for c in c2)
    n1 = sum(len(c1['m']) for _, c1, _ in eng.exe); n2 = sum(len(c['m']) for _, _, c2 in eng.exe for c in c2)
    st = np.array(steps).reshape(R, -1).min(axis=0) if steps else np.zeros(0)
    out[f'pairb={int(pb)}'] = dict(product_s=round(best, 4), phases_per_product={k: round(v / R, 4) for k, v in tm.items()},
        mix_per_product=round(mixt[0] / R, 4), stage1_Gflop=round(fl1 / 1e9, 1), stage2_Gflop=round(fl2 / 1e9, 1),
        stage1_gemms=n1, stage2_gemms=n2, fused_steps=int(len(st)), fused_sum_s=round(float(st.sum()), 4),
        GFs_fused=round((fl1 + fl2) / 1e9 / max(float(st.sum()), 1e-9), 1),
        fam_tasks={f'{p[0]}{p[1]}-{sd}': int(tb['ntask']) for (p, sd), tb in getattr(eng, '_mixtab', {}).items()})
    del M, eng
os.environ.pop('SU2ED_PAIRB', None)
print(json.dumps(dict(cluster=[A1, A2], S=St, K=Kname, irrep=irr, ops=ops, results=out)), flush=True)
