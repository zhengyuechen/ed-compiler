#!/usr/bin/env python3
"""CPU census: time of each GEMM shape class of the CPU back end's plan (defaults incl. specialised kernels) when the
class runs alone (all its GEMMs in one parallel call, best of 3), its GFLOP/s, and which path it takes (specialised
kernel, inline loops, OpenBLAS).  Sums by path and by size band, top classes by time.  Values in the buffers are stale
(timing only).

    python explore/su2ed/cpu_census.py A1x A1y A2x A2y S [top]"""
import sys, os, json, time
from collections import defaultdict
import numpy as np
import su2ed_cpu as C
a = sys.argv[1:]
A1, A2, St = (int(a[0]), int(a[1])), (int(a[2]), int(a[3])), int(a[4])
TOP = int(a[5]) if len(a) > 5 else 30
E = C.SU2CPU(A1, A2, Stot=St, log=lambda *z: None)
x = E.random(1); y = E.matvec(x)
best = np.inf
for _ in range(3):
    s = time.time(); E.matvec(x, y); best = min(best, time.time() - s)
cs = [c1 for _, c1, _ in E.exe] + [c for _, _, c2 in E.exe for c in c2]
cs = [c for c in cs if c['n']]
keys = ('ta', 'tb', 'm', 'nn', 'k', 'lda', 'ldb', 'ldc', 'al', 'be', 'A', 'B', 'C', 'kid')
cat = {k_: np.concatenate([c[k_] for c in cs]) for k_ in keys}
m, n, k, kid = cat['m'], cat['nn'], cat['k'], cat['kid']
cls = (m * 100003 + n) * 100003 + k
u, inv = np.unique(cls, return_inverse=True)
order = np.argsort(inv, kind='stable')
starts = np.r_[0, np.cumsum(np.bincount(inv))]
L = E._L(); fp = C._blas()[0]
rows = []
for ci in range(len(u)):
    ix = order[starts[ci]:starts[ci + 1]]
    sub = {k_: np.ascontiguousarray(v[ix]) for k_, v in cat.items()}
    sub['n'] = len(ix)
    run = lambda: L.gemms(sub['n'], *[C._p(sub[k_]) for k_ in keys], fp, int(E.small), int(E.variant))
    run()
    b = np.inf
    for _ in range(3):
        s = time.perf_counter(); run(); b = min(b, time.perf_counter() - s)
    i0 = ix[0]; fl = float(2.0 * m[i0] * n[i0] * k[i0] * len(ix))
    path = 'kernel' if kid[i0] >= 0 else ('inline' if m[i0] * n[i0] * k[i0] <= E.small else 'blas')
    rows.append(dict(m=int(m[i0]), n=int(n[i0]), k=int(k[i0]), count=len(ix), path=path, ms=b * 1e3, gflops=fl / b / 1e9 if b > 0 else 0.0, gflop=fl / 1e9))
tot = sum(r['ms'] for r in rows)
byp = defaultdict(lambda: dict(ms=0.0, gflop=0.0, gemms=0))
band = defaultdict(lambda: dict(ms=0.0, gflop=0.0, gemms=0))
for r in rows:
    for d, key in ((byp, r['path']), (band, '<=8' if min(r['m'], r['n'], r['k']) <= 8 else '<=32' if min(r['m'], r['n'], r['k']) <= 32 else '>32')):
        d[key]['ms'] += r['ms']; d[key]['gflop'] += r['gflop']; d[key]['gemms'] += r['count']
for d in (byp, band):
    for v in d.values():
        v['gflops'] = v['gflop'] / v['ms'] * 1e3 if v['ms'] else 0.0
rows.sort(key=lambda r: -r['ms'])
print(json.dumps(dict(cluster=[A1, A2], S=St, dim=int(E.dim), threads=int(os.environ.get('OMP_NUM_THREADS', 0) or 0), product_s=best,
                      classes=len(rows), sum_alone_s=tot / 1e3, by_path=byp, by_band=band,
                      top=[{k_: (round(v, 3) if isinstance(v, float) else v) for k_, v in r.items()} for r in rows[:TOP]])), flush=True)
