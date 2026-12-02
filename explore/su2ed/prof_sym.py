#!/usr/bin/env python3
"""Where the time of one point-group product goes (CPU back end): expansion E, the engine's phases (relayout, fill,
fused GEMM tasks) with representative inputs, fold F; and the momentum-sector product of the same engine type.

    python explore/su2ed/prof_sym.py A1x A1y A2x A2y S Kname irrep"""
import sys, os, time, json
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import su2ed_proto as S, su2ed_adapt as AD, su2ed_symprod as SP, su2ed_cpu as C

a = sys.argv[1:]
A1, A2, St, Kname, irr = (int(a[0]), int(a[1])), (int(a[2]), int(a[3])), int(a[4]), a[5], a[6]
E0 = S.KagomeSU2(A1, A2, Stot=St); P = E0.part
K = P.zero if Kname == 'G' else next(i for i in range(P.nk) if i != P.zero and P.add[i, i] == P.zero)
AB = AD.AdaptedBasis(E0)
M = SP.SU2Sym(A1, A2, K, St, irr, backend='cpu', part=P, AB=AB)
c = np.random.default_rng(1).standard_normal(M.n)
for _ in range(3):
    M.matvec(c)
M.timing = None
tm = {}
orig = M.eng.matvec
M.eng.matvec = lambda x, y=None, accumulate=False, timing=None: orig(x, y, accumulate, tm)
R = 5
for _ in range(R):
    M.matvec(c)
out = dict(n=M.n, dim=M.maps.dim, split_s={k: round(v / R, 4) for k, v in M.timing.items() if k != 'n'},
           engine_s={k: round(v / R, 4) for k, v in tm.items()})
# momentum-sector product of the same host, all inputs
F = C.SU2CPU(A1, A2, host=M.eng.host, Stot=St, log=print)
x = F.random(); y = np.empty(F.dim)
for _ in range(3):
    F.matvec(x, y)
tf = {}
s = time.time()
for _ in range(R):
    F.matvec(x, y, timing=tf)
out['full_product_s'] = round((time.time() - s) / R, 4)
out['full_engine_s'] = {k: round(v / R, 4) for k, v in tf.items()}
print(json.dumps(out), flush=True)
