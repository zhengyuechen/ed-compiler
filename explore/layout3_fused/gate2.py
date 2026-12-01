#!/usr/bin/env python3
"""Second round on kagome 3 x 4 (189,090,447 states, one H100): Layout3Fly against
  flycanon  Layout3Fly with the pair kernel on canonical entries only,
  fused2    pack records the compact index (4 bytes per entry), fold adds the pair value there: no Y, no unpack,
  panel2    the same a few columns at a time (small X and index buffers),
  fused     the first variant (compact index recomputed in the fold), for reference.
    python explore/layout3_fused/gate2.py [reps] [panel budgets]"""
import sys, os, json, time
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np, cupy as cp
from fused import Layout3Fused

reps = int(sys.argv[1]) if len(sys.argv) > 1 else 10
budgets = [int(b) for b in (sys.argv[2] if len(sys.argv) > 2 else '1048576,4194304,16777216').split(',')]
sync = cp.cuda.Stream.null.synchronize
out = dict(reps=reps)


def timeit(f, n=reps):
    f(); sync(); ts = []
    for _ in range(n):
        sync(); t = time.perf_counter(); f(); sync(); ts.append(time.perf_counter()-t)
    return dict(median=float(np.median(ts)), min=float(min(ts)))


def variants(s, x, budget):
    a = cp.empty_like(x); s.matvec_gpu(x, a); res = {}
    for name, f in (('flycanon', s.matvec_flycanon), ('fused', s.matvec_fused), ('fused2', s.matvec_fused2)):
        s.gX.fill(cp.nan); s.gY.fill(cp.nan)              # no stale values from the reference product
        b = cp.empty_like(x); f(x, b); sync(); res[name] = float(cp.abs(b-a).max()); del b
    s.panel_plan(budget); b = cp.empty_like(x); s.matvec_panel2(x, b); sync(); res['panel2'] = float(cp.abs(b-a).max())
    res['ref'] = float(cp.abs(a).max()); return res


out['small'] = []
for B1, B2 in (((3, 0), (0, 2)), ((4, 0), (0, 2)), ((3, 0), (0, 4))):
    if B2 == (0, 4):
        break
    try:
        s = Layout3Fused(B1, B2); s.to_gpu()
    except ValueError as ex:
        out['small'].append(dict(cluster=[B1, B2], skipped=str(ex))); continue
    xs = cp.asarray(np.random.default_rng(1).standard_normal(s.dim))
    r = dict(cluster=[B1, B2], dim=int(s.dim), **variants(s, xs, 64)); out['small'].append(r); print('small', r, flush=True)
    del s; cp.get_default_memory_pool().free_all_blocks()

lay = Layout3Fused((3, 0), (0, 4)); lay.to_gpu(); n = lay.dim
x = cp.asarray(np.random.default_rng(0).standard_normal(n)); x /= cp.linalg.norm(x); y = cp.empty_like(x)
out['check36'] = variants(lay, x, budgets[0]); print('check 36', out['check36'], flush=True)
lay.times = dict(pack=0.0, pair=0.0, unpack=0.0, scale=0.0); lay.matvec_gpu(x, y, timed=True); out['phases_fly'] = dict(lay.times)
lay.times = {}; lay.matvec_flycanon(x, y, timed=True); out['phases_flycanon'] = dict(lay.times)
lay.times = {}; lay.matvec_fused2(x, y, timed=True); out['phases_fused2'] = dict(lay.times)
print('phases', out['phases_fly'], out['phases_flycanon'], out['phases_fused2'], flush=True)
for name, f in (('fly', lay.matvec_gpu), ('flycanon', lay.matvec_flycanon), ('fused', lay.matvec_fused), ('fused2', lay.matvec_fused2)):
    out[name] = timeit(lambda: f(x, y)); print(name, out[name], flush=True)
out['panel2'] = []
for b in budgets:
    np_, mx = lay.panel_plan(b); lay.gPJC = None
    tm = timeit(lambda: lay.matvec_panel2(x, y)); out['panel2'].append(dict(budget=b, panels=np_, buffer_GiB=mx*12/2**30, **tm))
    print('panel2', b, np_, tm, flush=True)
    del lay.gPanel; lay.gPJC = None; cp.get_default_memory_pool().free_all_blocks()
out['buffers_GiB'] = dict(fly_XY=2*max(lay.nexp)*8/2**30, fused2_XJ=max(lay.nexp)*12/2**30, tables=lay.table_bytes/2**30)
print('JSON', json.dumps(out))
