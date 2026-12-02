#!/usr/bin/env python3
"""A/B product time of one run-time attribute of the CPU back end (no plan rebuild), one engine, alternating A and B
reps times, best of each, and the largest difference of the products.

    python explore/su2ed/ab_time.py A1x A1y A2x A2y S attr valueA valueB [reps]"""
import sys, os, json, time
import numpy as np
import su2ed_cpu as C
a = sys.argv[1:]
A1, A2, St = (int(a[0]), int(a[1])), (int(a[2]), int(a[3])), int(a[4])
attr, va, vb = a[5], int(a[6]), int(a[7])
reps = int(a[8]) if len(a) > 8 else 3
t0 = time.time(); E = C.SU2CPU(A1, A2, Stot=St, log=lambda *z: None); setup = time.time() - t0
x = E.random(1); ya = np.empty(E.dim); yb = np.empty(E.dim)
s = time.time(); E.matvec(x, ya); first = time.time() - s
best = {va: np.inf, vb: np.inf}
for _ in range(reps):
    for v, y in ((va, ya), (vb, yb)):
        setattr(E, attr, v); s = time.time(); E.matvec(x, y); best[v] = min(best[v], time.time() - s)
d = float(np.abs(ya - yb).max() / np.abs(ya).max())
print(json.dumps(dict(cluster=[A1, A2], S=St, dim=int(E.dim), threads=int(os.environ.get('OMP_NUM_THREADS', 0) or 0), setup_s=round(setup, 1),
                      first_s=round(first, 2), attr=attr, A=va, B=vb, product_A_s=round(best[va], 4), product_B_s=round(best[vb], 4),
                      ratio_A_over_B=round(best[va] / best[vb], 3), rel_diff=d)), flush=True)
