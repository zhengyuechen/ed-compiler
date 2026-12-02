#!/usr/bin/env python3
"""CPU back end: product time by phase and by the small-GEMM threshold (inline kernel below it, BLAS above).

    python explore/su2ed/cpu_profile.py A1x A1y A2x A2y S thresholds [variants]   (comma lists, e.g. 0,512,262144 and 0,2)
Prints one JSON line per threshold: best-of-3 product seconds, phase seconds, max difference to threshold 0, and the share
of GEMMs and flops below the threshold."""
import sys, json, time
import numpy as np
import su2ed_cpu as C
a = sys.argv[1:]
A1, A2, St = (int(a[0]), int(a[1])), (int(a[2]), int(a[3])), int(a[4])
ths = [int(t) for t in a[5].split(',')]
vs = [int(v) for v in a[6].split(',')] if len(a) > 6 else [0]
import os
C.SU2CPU.sort_gemms = os.environ.get('SU2CPU_SORT', '0') == '1'
C.SU2CPU.by_output = os.environ.get('SU2CPU_BYOUT', '0') == '1'
C.SU2CPU.transpose_a = os.environ.get('SU2CPU_TRANSA', '0') == '1'
t0 = time.time(); E = C.SU2CPU(A1, A2, Stot=St, log=lambda *x: None); setup = time.time() - t0
calls = [c for _, c1, c2 in E.exe for c in [c1] + list(c2)]
m = np.concatenate([c['m'] for c in calls]); n = np.concatenate([c['nn'] for c in calls]); k = np.concatenate([c['k'] for c in calls])
mnk = m * n * k
x = E.random(1); ref = None
for th, var in [(t, v) for v in vs for t in ths]:
    E.small = th; E.variant = var
    y = E.matvec(x)
    best, ph = np.inf, None
    for _ in range(3):
        tm = {}; s = time.time(); E.matvec(x, y, timing=tm); s = time.time() - s
        if s < best:
            best, ph = s, tm
    if ref is None:
        ref = y.copy(); d = 0.0
    else:
        d = float(np.abs(y - ref).max() / np.abs(ref).max())
    sel = mnk <= th
    print(json.dumps(dict(transpose_a=C.SU2CPU.transpose_a, by_output=C.SU2CPU.by_output, sort=C.SU2CPU.sort_gemms, numa=os.environ.get('SU2CPU_NUMA', ''), blas_threads=C._blas()[3], cluster=[A1, A2], S=St, dim=int(E.dim), setup_s=round(setup, 1), small=th, variant=var, product_s=round(best, 4),
                          phases={kk: round(v, 4) for kk, v in ph.items()}, rel_diff_vs_first=d, gemms=int(len(mnk)),
                          share_gemms_small=float(sel.mean()), share_flops_small=float((2 * mnk[sel]).sum() / (2 * mnk).sum()),
                          gflop=float(2 * mnk.sum() / 1e9))), flush=True)
