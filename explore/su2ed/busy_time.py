#!/usr/bin/env python3
"""Parallel efficiency of the fused product: per-thread busy seconds inside tasks against threads x wall seconds of the
fused phase, and the per-step wall time distribution (steps sorted by wall time).

    python explore/su2ed/busy_time.py A1x A1y A2x A2y S"""
import sys, os, json, time
import numpy as np
import su2ed_cpu as C
a = sys.argv[1:]
A1, A2, St = (int(a[0]), int(a[1])), (int(a[2]), int(a[3])), int(a[4])
E = C.SU2CPU(A1, A2, Stot=St, log=lambda *z: None)
x = E.random(1); y = E.matvec(x); E.matvec(x, y)
L = E._L(); nth = int(L.max_threads())
L.busy_reset(1)
tm = {}; s = time.time(); E.matvec(x, y, timing=tm); wall = time.time() - s
busy = np.array([L.busy_get(i) for i in range(nth)])
L.busy_reset(0)
# per-step wall time of the fused calls
steps = []
for pair, t1, t2 in E.exe3:
    if t2 is None:
        continue
    s = time.perf_counter(); E._run_fused(t1, t2); steps.append((time.perf_counter() - s, int(t1['ntask'])))
st = np.array([v for v, _ in steps]); nt = np.array([n for _, n in steps])
print(json.dumps(dict(cluster=[A1, A2], S=St, dim=int(E.dim), threads=nth, product_s=round(wall, 4), fused_s=round(tm.get('fused', 0.0), 4),
                      busy_sum_s=round(float(busy.sum()), 3), busy_max_s=round(float(busy.max()), 4), busy_min_s=round(float(busy.min()), 4),
                      efficiency=round(float(busy.sum()) / (nth * tm.get('fused', wall)), 3),
                      steps=len(steps), step_ms_median=round(float(np.median(st)) * 1e3, 3), step_ms_max=round(float(st.max()) * 1e3, 3),
                      step_sum_s=round(float(st.sum()), 4), steps_under_1ms=int((st < 1e-3).sum()), tasks_median=int(np.median(nt)),
                      tasks_min=int(nt.min()))), flush=True)
