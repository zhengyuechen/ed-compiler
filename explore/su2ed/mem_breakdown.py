#!/usr/bin/env python3
"""Per-card GPU memory of su2ed_dist by component, and the memory pool after a short two-vector Lanczos run.

    python explore/su2ed/mem_breakdown.py A1x A1y A2x A2y S cards chunks steps

Components (unique device allocations, per card): the two Lanczos vectors, the chunk buffers xl/yl and buf, the stage-1
buffer T, the grouped-GEMM pointer arrays of the plans, the move tables, and the engine tables (coefficient matrices and
block tables).  The start vector is written in place in pieces, so no temporary of vector size is created.  Prints one
JSON line with bytes per component, the sum, the pool (used, total = high-water of cached blocks) after set-up and after
the run, and the device memory in use."""
import sys, os, json
import numpy as np, cupy as cp
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import su2ed_dist as D

a = sys.argv[1:]
A1, A2, St = (int(a[0]), int(a[1])), (int(a[2]), int(a[3])), int(a[4])
P, K, steps = int(a[5]), int(a[6]), int(a[7])


def alloc(x):
    """(pointer, bytes) of the allocation behind a device array (views map to their base allocation)"""
    try:
        m = x.data.mem
        return m.ptr, m.size
    except AttributeError:
        return id(x), x.nbytes


def collect(objs, seen):
    tot = 0
    stack = list(objs)
    while stack:
        o = stack.pop()
        if isinstance(o, cp.ndarray):
            p, s = alloc(o)
            if p not in seen:
                seen.add(p); tot += s
        elif isinstance(o, dict):
            stack.extend(o.values())
        elif isinstance(o, (list, tuple)):
            if len(o) and not isinstance(o[0], (cp.ndarray, dict, list, tuple)) and len(o) > 64:
                continue                      # host lists of numbers: no device arrays inside
            stack.extend(o)
    return tot


def pool(g):
    with cp.cuda.Device(g):
        mp = cp.get_default_memory_pool()
        free, total = cp.cuda.runtime.memGetInfo()
        return dict(used=mp.used_bytes(), total=mp.total_bytes(), device_used=total - free)


# check that a start vector written in pieces is the same as one drawn at once
r1 = np.random.default_rng(5).standard_normal(1_000_003)
r2 = np.random.default_rng(5); r2 = np.concatenate([r2.standard_normal(m) for m in (300_000, 300_000, 400_003)])
rng_pieces_equal = bool(np.array_equal(r1, r2))

M = D.SU2Dist(A1, A2, Stot=St, devices=list(range(P)), chunks=K, log=lambda *x: None)
after_setup = [pool(g) for g in range(P)]
rec = dict(cluster=[A1, A2], S=St, cards=P, chunks=K, dim=int(M.dim), rng_pieces_equal=rng_pieces_equal, cards_detail=[])
for g, cd in enumerate(M.cards):
    seen = set()
    eng = cd['eng']
    comp = dict(vectors_two=2 * M.home_n[g] * 8, xl_yl=collect([cd['xl'], cd['yl']], seen), buf=collect([cd['buf']], seen),
                T=collect([cd['T']], seen))
    plans = 0
    for exe in cd['exe'].values():
        for step in exe:                      # (pair, stage-1 prepared call, [stage-2 prepared calls])
            for c in [step[1]] + list(step[2]):
                plans += collect([c['PA'], c['PB'], c['PC']], seen)
    comp['plan_pointers'] = plans
    comp['plan_gemms'] = int(sum(c['count'] for exe in cd['exe'].values() for step in exe for c in [step[1]] + list(step[2])))
    mv = 0
    for m in cd['mv'].values():
        mv += collect([m.dims, m.soff, m.doff, m.cblk, m.cstart], seen)
    comp['move_tables'] = mv
    comp['engine_tables'] = collect([v for v in vars(eng).values() if isinstance(v, (cp.ndarray, dict, list, tuple))], seen)
    comp['sum'] = sum(v for k_, v in comp.items() if k_ not in ('plan_gemms', 'sum'))
    comp['home_piece'] = M.home_n[g] * 8
    rec['cards_detail'].append(comp)
rec['pool_after_setup'] = after_setup
# two-vector Lanczos from a start vector written in place
v = M.empty()
for g, cd in enumerate(M.cards):
    with cp.cuda.Device(cd['dev']):
        n = M.home_n[g]; rng = np.random.default_rng(100 + g); CH = 1 << 24
        for s in range(0, n, CH):
            e = min(n, s + CH); v[g][s:e] = cp.asarray(rng.standard_normal(e - s))
e, n, tl, tmv, al, be = M.lanczos2(steps=steps, start=v)
rec['pool_after_lanczos'] = [pool(g) for g in range(P)]
rec['lowest_ritz_after_steps'] = float(e)
print(json.dumps(rec), flush=True)
