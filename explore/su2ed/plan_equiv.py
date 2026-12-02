#!/usr/bin/env python3
"""The faster plan builder (lexsort row keys, packed stage-2 colours) against the previous one (np.unique, one dict
entry per group): plan time of each and the largest difference of the products of one vector (same BLAS state, CPU).

    python explore/su2ed/plan_equiv.py A1x A1y A2x A2y S"""
import sys, time, json
import numpy as np
import su2ed_cpu as C
import su2ed_gpu as G
a = sys.argv[1:]
A1, A2, St = (int(a[0]), int(a[1])), (int(a[2]), int(a[3])), int(a[4])
def npu(A):
    u, inv = np.unique(A, axis=0, return_inverse=True)
    return u, inv.ravel()
out = {}
for name, f, pk in (('lexsort', G._unique_rows, True), ('np.unique', npu, False)):
    G.UNIQUE_ROWS = f; G.PACKED = pk
    t = time.time(); E = C.SU2CPU(A1, A2, Stot=St, log=lambda *z: None); out[name] = (time.time() - t, E)
x = out['lexsort'][1].random(1)
y1 = out['lexsort'][1].matvec(x); y2 = out['np.unique'][1].matvec(x)
print(json.dumps(dict(cluster=[A1, A2], S=St, dim=int(len(x)), setup_lexsort_s=round(out['lexsort'][0], 1),
                      setup_npunique_s=round(out['np.unique'][0], 1), max_abs_diff=float(np.abs(y1 - y2).max()),
                      rel_diff=float(np.abs(y1 - y2).max() / np.abs(y2).max()))), flush=True)
