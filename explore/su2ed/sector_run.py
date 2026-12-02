#!/usr/bin/env python3
"""One (S, K) sector of a kagome torus with the two-vector chunked product: set-up, product time, peak memory per card,
and either a fixed number of Lanczos steps (FTLM-like cost sample) or the converged lowest level.

    python explore/su2ed/sector_run.py A1x A1y A2x A2y S K cards chunks steps|converge
Prints one JSON line."""
import sys, os, json, time
import numpy as np, cupy as cp
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import su2ed_dist as D

a = sys.argv[1:]
A1, A2, St, K, P, nK, mode = (int(a[0]), int(a[1])), (int(a[2]), int(a[3])), int(a[4]), int(a[5]), int(a[6]), int(a[7]), a[8]


def mem():
    r = []
    for g in range(P):
        with cp.cuda.Device(g):
            free, total = cp.cuda.runtime.memGetInfo()
            r.append(dict(pool_GB=round(cp.get_default_memory_pool().total_bytes() / 1e9, 3), device_used_GB=round((total - free) / 1e9, 3)))
    return r


t0 = time.time()
M = D.SU2Dist(A1, A2, K=K, Stot=St, devices=list(range(P)), chunks=nK, log=lambda *x: None)
k = M.host.part.ks[M.host.K]
rec = dict(cluster=[A1, A2], S=St, K=K, k=[float(v) for v in k], cards=P, chunks=nK, dim=int(M.dim), setup=M.setup,
           setup_s=time.time() - t0, memory_after_setup=mem())
x = M.empty(); y = M.empty()
for g, cd in enumerate(M.cards):
    with cp.cuda.Device(cd['dev']):
        x[g][:M.home_n[g]] = cp.asarray(np.random.default_rng(g).standard_normal(M.home_n[g]))
M.matvec(x, y)
best = np.inf
for _ in range(2):
    t = {}; s = time.time(); M.matvec(x, y, timing=t); s = time.time() - s
    if s < best:
        best, tm = s, t
rec['product_seconds'] = best; rec['phases'] = {f'{p_[0]}{p_[1]}': round(v_, 3) for p_, v_ in tm.items()}
del x, y
for g in range(P):
    with cp.cuda.Device(g):
        cp.get_default_memory_pool().free_all_blocks()
if mode == 'converge':
    e, n, tl, tmv, al, be = M.lanczos2(tol=1e-12, maxit=700)
else:
    e, n, tl, tmv, al, be = M.lanczos2(steps=int(mode))
rec.update(lowest=float(e), steps=n, lanczos_seconds=tl, product_seconds_in_lanczos=tmv, memory_peak=mem())
print(json.dumps(rec), flush=True)
