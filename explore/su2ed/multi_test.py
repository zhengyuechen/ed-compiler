#!/usr/bin/env python3
"""Multi-output stage 2 on the CPU back end (SU2CPU.multi_out): product equal to the default executor, and the time
per product of both, for a momentum sector or a point-group sector (su2ed_symfast, fused hooks).

    python explore/su2ed/multi_test.py A1x A1y A2x A2y S Kname irrep|- [ops|-] [reps]"""
import sys, os, time, json
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import su2ed_proto as S, su2ed_adapt as AD, su2ed_symfast as SF, su2ed_cpu as C

a = sys.argv[1:]
A1, A2, St, Kname, irr = (int(a[0]), int(a[1])), (int(a[2]), int(a[3])), int(a[4]), a[5], a[6]
ops = a[7].split(',') if len(a) > 7 and a[7] != '-' else None
R = int(a[8]) if len(a) > 8 else 5
E0 = S.KagomeSU2(A1, A2, Stot=St); P = E0.part
K = P.zero if Kname == 'G' else next(i for i in range(P.nk) if i != P.zero and P.add[i, i] == P.zero)
if irr == '-':
    eng = C.SU2CPU(A1, A2, K=K, Stot=St, log=lambda *x: None)
    x = eng.random(); y = np.empty(eng.dim)
    mv = lambda: eng.matvec(x, y)
    n = eng.dim
else:
    AB = AD.AdaptedBasis(E0, log=lambda *x: None)
    M = SF.SU2SymFast(A1, A2, K, St, irr, part=P, AB=AB, ops=ops, log=lambda *x: None)
    eng = M.eng
    x = M.symmetric(np.random.default_rng(1).standard_normal(M.n)); y = np.empty(M.n)
    mv = lambda: M.matvec(x, y)
    n = M.n
res = {}
for mode in (False, True, False, True):
    eng.multi_out = mode
    if hasattr(eng, 'exe3'):
        del eng.exe3
    mv()                                                         # builds the fused plan (and groups)
    best = np.inf
    for _ in range(R):
        s = time.time(); mv(); best = min(best, time.time() - s)
    res.setdefault('multi' if mode else 'default', []).append(dict(product_s=round(best, 4), y=y.copy()))
d = float(np.abs(res['multi'][0]['y'] - res['default'][0]['y']).max() / np.abs(res['default'][0]['y']).max())
stats = [t2['multi_stats'] for _, _, t2 in eng.exe3 if t2 is not None and 'multi_stats' in t2]
print(json.dumps(dict(cluster=[A1, A2], S=St, K=Kname, irrep=irr, n=int(n), rel_diff=d,
                      default_s=[r['product_s'] for r in res['default']], multi_s=[r['product_s'] for r in res['multi']],
                      stage2_gemms=int(sum(s_[0] for s_ in stats)), stage2_groups=int(sum(s_[1] for s_ in stats)))), flush=True)
