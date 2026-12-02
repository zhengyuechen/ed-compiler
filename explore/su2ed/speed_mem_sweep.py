#!/usr/bin/env python3
"""Speed and memory against the number of output chunks K (two-vector su2ed_dist), one engine per K in one process.

    python explore/su2ed/speed_mem_sweep.py A1x A1y A2x A2y S cards K1,K2,...

Per K: set-up seconds, product seconds (best of 3), seconds per Lanczos step (5 steps, two-vector recurrence incl. dot
products), and per card the memory-pool high-water after the steps (the pool is emptied before each K), in GB and in
units of the card's vector piece.  Prints one JSON line per K."""
import sys, os, json, time
import numpy as np, cupy as cp
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import su2ed_dist as D

a = sys.argv[1:]
A1, A2, St, P = (int(a[0]), int(a[1])), (int(a[2]), int(a[3])), int(a[4]), int(a[5])
Ks = [int(k) for k in a[6].split(',')]
for K in Ks:
    for g in range(P):
        with cp.cuda.Device(g):
            cp.get_default_memory_pool().free_all_blocks()
    t0 = time.time()
    M = D.SU2Dist(A1, A2, Stot=St, devices=list(range(P)), chunks=K, log=lambda *x: None)
    setup = time.time() - t0
    v = M.empty(); M._random_fill(v, 100)
    u = M.empty(); M.matvec(v, u)
    best = np.inf
    for _ in range(3):
        s = time.time(); M.matvec(v, u); best = min(best, time.time() - s)
    del u
    s = time.time(); e, n, tl, tmv, al, be = M.lanczos2(steps=5, start=v); step = (time.time() - s) / 5
    peak = []
    for g in range(P):
        with cp.cuda.Device(g):
            free, tot = cp.cuda.runtime.memGetInfo()
            pt = cp.get_default_memory_pool().total_bytes()
            peak.append(dict(pool_GB=round(pt / 1e9, 3), pieces=round(pt / (M.home_n[g] * 8), 3), device_GB=round((tot - free) / 1e9, 3)))
    print(json.dumps(dict(cluster=[A1, A2], S=St, cards=P, chunks=K, dim=int(M.dim), device=cp.cuda.runtime.getDeviceProperties(0)['name'].decode(),
                          setup_s=round(setup, 2), product_s=round(best, 4), lanczos_step_s=round(step, 4), peak=peak)), flush=True)
    del M, v
