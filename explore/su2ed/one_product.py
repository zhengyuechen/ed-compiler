#!/usr/bin/env python3
"""One product of the CPU back end with the default path, stage by stage, printing progress (diagnosis of crashes).

    python -X faulthandler explore/su2ed/one_product.py A1x A1y A2x A2y S"""
import sys, time
import numpy as np
import su2ed_cpu as C
a = sys.argv[1:]
A1, A2, St = (int(a[0]), int(a[1])), (int(a[2]), int(a[3])), int(a[4])
t = time.time(); E = C.SU2CPU(A1, A2, Stot=St, log=print); print('setup', round(time.time() - t, 1), 'steps', len(E.exe), flush=True)
x = E.random(1); print('random ok', flush=True)
y = np.empty(E.dim); E.zero(y); print('zero ok', flush=True)
cur = None
for i, (pair, c1, c2) in enumerate(E.exe):
    if pair != cur:
        if cur is not None:
            E._relayout(E.yl, y, cur, 1)
        E._relayout(x, E.xl, pair, 0); E.zero(E.yl); cur = pair
        print('relayout', pair, flush=True)
    E._run(c1)
    for c in c2:
        E._run(c)
    if i % 20 == 0:
        print('step', i, 'of', len(E.exe), 'gemms', c1['n'], sum(c['n'] for c in c2), flush=True)
E._relayout(E.yl, y, cur, 1)
print('product ok, norm', float(np.linalg.norm(y)), flush=True)
