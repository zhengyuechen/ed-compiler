#!/usr/bin/env python3
"""Product time against the flop coverage of the specialised kernels (spec_cover; spec_max raised), one engine: for
each coverage the kernels are regenerated, the fused tasks rebuilt, the first product (incl. compile) and the best of
reps products timed; largest difference to the first coverage's product.

    python explore/su2ed/cover_time.py A1x A1y A2x A2y S cov1,cov2,... [reps] [spec_max]"""
import sys, os, json, time
import numpy as np
import su2ed_cpu as C
a = sys.argv[1:]
A1, A2, St = (int(a[0]), int(a[1])), (int(a[2]), int(a[3])), int(a[4])
covs = [float(v) for v in a[5].split(',')]
reps = int(a[6]) if len(a) > 6 else 3
smax = int(a[7]) if len(a) > 7 else 1000
t0 = time.time(); E = C.SU2CPU(A1, A2, Stot=St, log=lambda *z: None); setup = time.time() - t0
E.spec_max = smax
x = E.random(1); y = np.empty(E.dim); ref = None
for cov in covs:
    for attr in ('_kgen', 'exe3', 'exe2'):
        if hasattr(E, attr):
            delattr(E, attr)
    E.spec_cover = cov
    s = time.time(); E.matvec(x, y); first = time.time() - s
    b = np.inf
    for _ in range(reps):
        s = time.time(); E.matvec(x, y); b = min(b, time.time() - s)
    if ref is None:
        ref = y.copy()
    print(json.dumps(dict(cluster=[A1, A2], S=St, dim=int(E.dim), setup_s=round(setup, 1), cover=cov, spec=E.spec_stats, first_s=round(first, 2),
                          product_s=round(b, 4), rel_diff=float(np.abs(y - ref).max() / np.abs(ref).max()))), flush=True)
