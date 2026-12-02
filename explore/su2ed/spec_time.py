#!/usr/bin/env python3
"""Product time of the CPU back end without and with shape-specialised kernels, one engine (same bases), and the
largest difference of the two products.

    python explore/su2ed/spec_time.py A1x A1y A2x A2y S [reps]"""
import sys, os, json, time
import numpy as np
import su2ed_cpu as C
a = sys.argv[1:]
A1, A2, St = (int(a[0]), int(a[1])), (int(a[2]), int(a[3])), int(a[4])
reps = int(a[5]) if len(a) > 5 else 3
t0 = time.time(); E = C.SU2CPU(A1, A2, Stot=St, log=lambda *z: None); setup = time.time() - t0
E.specialize = False
x = E.random(1); y0 = E.matvec(x)
def best():
    b, ph = np.inf, None
    for _ in range(reps):
        tm = {}; s = time.time(); E.matvec(x, y, timing=tm); s = time.time() - s
        if s < b:
            b, ph = s, tm
    return b, ph
y = np.empty(E.dim); off, ph_off = best()
E.specialize = True
for attr in ('exe3', 'exe2'):
    if hasattr(E, attr):
        delattr(E, attr)
s = time.time(); E.matvec(x, y); first = time.time() - s
on, ph_on = best()
d = float(np.abs(y - y0).max() / np.abs(y0).max())
print(json.dumps(dict(cluster=[A1, A2], S=St, dim=int(E.dim), threads=int(os.environ.get('OMP_NUM_THREADS', 0) or 0), setup_s=round(setup, 1),
                      spec=E.spec_stats, first_with_spec_s=round(first, 2), product_off_s=round(off, 4), product_on_s=round(on, 4),
                      speedup=round(off / on, 3), phases_off={k: round(v, 4) for k, v in ph_off.items()},
                      phases_on={k: round(v, 4) for k, v in ph_on.items()}, rel_diff=d)), flush=True)
