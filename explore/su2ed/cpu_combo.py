#!/usr/bin/env python3
"""CPU back end: product time for transpose_a (two plans) x stage-2 mode (colours, by_output, fused) (stage 2 as NN on transposed reduced matrices,
set before the plan) and by_output (stage 2 grouped by output block), one engine per transpose_a setting.

    python explore/su2ed/cpu_combo.py A1x A1y A2x A2y S [reps]
One JSON line per combination: setup, best product seconds, phases, max difference to the first combination."""
import sys, os, json, time
import numpy as np
import su2ed_cpu as C
a = sys.argv[1:]
A1, A2, St = (int(a[0]), int(a[1])), (int(a[2]), int(a[3])), int(a[4])
reps = int(a[5]) if len(a) > 5 else 3
ref = None; x = None
for ta in (False, True):
    C.SU2CPU.transpose_a = ta
    t0 = time.time(); E = C.SU2CPU(A1, A2, Stot=St, log=lambda *z: None); setup = time.time() - t0
    if x is None:
        x = E.random(1)
    y = np.empty(E.dim)
    for mode in ('colours', 'by_output', 'fused'):
        E.by_output, E.fused_steps = mode == 'by_output', mode == 'fused'
        bo = mode
        E.matvec(x, y)
        best, ph = np.inf, None
        for _ in range(reps):
            tm = {}; s = time.time(); E.matvec(x, y, timing=tm); s = time.time() - s
            if s < best:
                best, ph = s, tm
        if ref is None:
            ref = y.copy(); d = 0.0
        else:
            d = float(np.abs(y - ref).max() / np.abs(ref).max())
        print(json.dumps(dict(cluster=[A1, A2], S=St, dim=int(E.dim), threads=int(os.environ.get('OMP_NUM_THREADS', 0) or 0),
                              transpose_a=ta, mode=bo, fuse_stats=(getattr(E, 'fuse_stats', None) or [None])[:3] if bo == 'fused' else None, setup_s=round(setup, 1), product_s=round(best, 4),
                              phases={k: round(v, 4) for k, v in ph.items()}, rel_diff=d)), flush=True)
    del E
