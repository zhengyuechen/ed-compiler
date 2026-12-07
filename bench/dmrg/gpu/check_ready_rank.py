#!/usr/bin/env python3
"""Does the selector's timing rank the routes as the normal path does?  (needs a GPU)

While it tunes, DMRGGPU3s times a route with _ready(): every block separately, with the FULL factors built on the
device (U with all n columns, s V^T as n x n).  Once a class is decided, the blocks go through the batched routes of
version 3 and _assemble() builds only the k kept columns (host blocks travel in one transfer, device blocks are not
synchronised one by one).  For a grid of shapes, a batch of equal blocks is timed both ways per route:
    tuning form   _ready(route, blocks)
    normal form   route's batched factorisation, then _assemble(res, new = k, carry = k)
and the winner of each form is compared; where they differ, the loss is the normal-form time of the tuning-form winner
over the best normal-form time.  k = n / 1.2 (a full bond with the sketch of the expansion) and k = n (closing sweeps).

    check_ready_rank.py [out.json]"""
import sys, os, time, json
_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
sys.path.insert(0, os.path.join(_ROOT, 'src'))
sys.path.insert(0, _ROOT)
import numpy as np, cupy as cp, edc_dmrg as ed, edc_dmrg_gpu3 as e3, edc_dmrg_gpu3s as e3s

lat = ed.kagome_cylinder(2, 3, tail=True); eng = e3s.DMRGGPU3s(ed.Model(lat), lat.N//2, 0); cp.random.seed(3); sync = cp.cuda.Device().synchronize
NB = 6; REP = 3; rows = []


def batch(m, n):                                                       # columns spread over four decades, as a block with expansion columns
    s = cp.asarray(np.logspace(0, -4, n))
    return {q: cp.random.standard_normal((m, n))*s[None, :] for q in range(NB)}


def tuning(route, blocks):
    sync(); t = time.perf_counter(); out = eng._ready(route, blocks); sync()
    return time.perf_counter() - t


def normal(route, blocks, k):
    new = np.full(NB, k); sync(); t = time.perf_counter()
    res = eng._factor_device(blocks) if route == 'devd' else eng._factor_host(blocks) if route == 'devh' else eng._host_svds(blocks)
    out, kept = e3.DMRGGPU3._assemble(eng, res, new, new); sync()
    return time.perf_counter() - t


for route in e3s.ROUTES:                                               # start-up (kernel compilation, solver handles), not timed
    tuning(route, batch(256, 32)); normal(route, batch(256, 32), 27)
for n in ((24, 48) if os.environ.get('RANK_QUICK') else (24, 48, 96, 192, 384, 768)):   # RANK_QUICK=1: a short pass (for the stand-in)
    for ratio in (1.5, 3, 6, 12, 24, 48):
        m = int(n*ratio)
        if m*n > 2.5e7:
            continue
        blocks = batch(m, n); routes = [r for r in e3s.ROUTES if r != 'host' or m*n*n <= 4e9]
        for k in (int(round(n/1.2)), n):
            tt = {r: min(tuning(r, blocks) for _ in range(REP)) for r in routes}; tn = {r: min(normal(r, blocks, k) for _ in range(REP)) for r in routes}
            wt = min(tt, key=tt.get); wn = min(tn, key=tn.get); loss = tn[wt]/tn[wn] - 1
            rows.append(dict(m=m, n=n, k=k, tuning_ms={r: 1e3*v/NB for r, v in tt.items()}, normal_ms={r: 1e3*v/NB for r, v in tn.items()}, tuning_winner=wt, normal_winner=wn, loss=loss))
            print(f'{m:6d} x {n:4d}, k = {k:4d}: per block, tuning form ' + ', '.join(f'{r} {1e3*v/NB:8.2f}' for r, v in tt.items()) + ' ms | normal form '
                  + ', '.join(f'{r} {1e3*v/NB:8.2f}' for r, v in tn.items()) + f' ms | winner {wt} / {wn}' + ('' if wt == wn else f'  DIFFER, loss {100*loss:.0f} %'), flush=True)
same = sum(r['tuning_winner'] == r['normal_winner'] for r in rows)
print(f'same winner in {same} of {len(rows)} cases; largest loss where they differ: {100*max([r["loss"] for r in rows if r["tuning_winner"] != r["normal_winner"]] or [0.0]):.0f} %')
if len(sys.argv) > 1:
    json.dump(rows, open(sys.argv[1], 'w'), indent=1)
