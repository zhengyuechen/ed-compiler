#!/usr/bin/env python3
"""One H100, kagome 3 x 4 cells (36 sites), S_z = 0, k = 0, trivial irrep, spin flip even (189,090,447 states):
one full H x with the sub engine (on the fly, stored), Layout3Fly, and the folded variants of fused.py.

    python explore/layout3_fused/gate.py [reps] [panel budgets in entries, comma separated]

Prints one JSON line at the end.  Times: every product timed separately (synchronised), median and minimum."""
import sys, os, json, time, math
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np, cupy as cp
import edc_lattices as L, edc_sub as es, edc_layout3 as l3
from fused import Layout3Fused

reps = int(sys.argv[1]) if len(sys.argv) > 1 else 10
budgets = [int(b) for b in (sys.argv[2] if len(sys.argv) > 2 else '1048576,2097152,4194304').split(',')]
A1, A2 = (3, 0), (0, 4)
sync = cp.cuda.Stream.null.synchronize
out = dict(cluster=[A1, A2], reps=reps)


def timeit(f, n=reps):
    f(); sync(); ts = []
    for _ in range(n):
        sync(); t = time.perf_counter(); f(); sync(); ts.append(time.perf_counter()-t)
    return dict(median=float(np.median(ts)), min=float(min(ts)), all=[round(t, 5) for t in ts])


def mem():
    free, total = cp.cuda.runtime.memGetInfo(); pool = cp.get_default_memory_pool()
    return dict(device_used_GiB=(total-free)/2**30, pool_used_GiB=pool.used_bytes()/2**30)


# ---------------------------------------------------------------- small clusters: folded products against Layout3Fly
out['small'] = []
for B1, B2 in (((3, 0), (0, 2)), ((4, 0), (0, 2)), ((2, 0), (0, 4))):
    try:
        s = Layout3Fused(B1, B2); s.to_gpu()
    except ValueError as ex:
        out['small'].append(dict(cluster=[B1, B2], skipped=str(ex))); continue
    xs = cp.asarray(np.random.default_rng(1).standard_normal(s.dim)); a = cp.empty_like(xs); b = cp.empty_like(xs); c = cp.empty_like(xs)
    s.matvec_gpu(xs, a); s.matvec_fused(xs, b); s.panel_plan(64); s.matvec_panel(xs, c); sync()
    r = dict(cluster=[B1, B2], dim=int(s.dim), nexp=[int(v) for v in s.nexp], fused=float(cp.abs(b-a).max()), panel64=float(cp.abs(c-a).max()),
             ref=float(cp.abs(a).max()), counts=s.counts())
    out['small'].append(r); print('small', r, flush=True)
    del s; cp.get_default_memory_pool().free_all_blocks()

# ---------------------------------------------------------------- layouts
t0 = time.perf_counter()
lay = Layout3Fused(A1, A2, log=lambda s: print(' ', s, flush=True)); lay.to_gpu()
out['layout'] = dict(dim=int(lay.dim), nexp=[int(n) for n in lay.nexp], rows_in_stabilised_columns=int(lay.nsel),
                     setup_s=time.perf_counter()-t0, tables_GiB=lay.table_bytes/2**30,
                     xy_buffers_GiB=2*max(lay.nexp)*8/2**30, memory=mem())
print('layout', json.dumps(out['layout']), flush=True)
n = lay.dim
x = cp.asarray(np.random.default_rng(0).standard_normal(n)); x /= cp.linalg.norm(x)
yr = cp.empty_like(x); yf = cp.empty_like(x); yp = cp.empty_like(x)
lay.matvec_gpu(x, yr); lay.matvec_fused(x, yf); sync()
nr = float(cp.abs(yr).max())
out['fused_check'] = dict(max_abs_diff=float(cp.abs(yf-yr).max()), max_abs_ref=nr, rayleigh=float(cp.dot(x, yr)))
print('fused check', out['fused_check'], flush=True)

out['counts'] = lay.counts(); print('counts', out['counts'], flush=True)

lay.times = dict(pack=0.0, pair=0.0, unpack=0.0, scale=0.0); lay.matvec_gpu(x, yr, timed=True); out['fly_phases_s'] = dict(lay.times)
lay.times = {}; lay.matvec_fused(x, yf, timed=True); out['fused_phases_s'] = dict(lay.times)
print('phases fly', out['fly_phases_s'], 'fused', out['fused_phases_s'], flush=True)
out['fly'] = timeit(lambda: lay.matvec_gpu(x, yr)); print('Layout3Fly', out['fly']['median'], flush=True)
out['fused'] = timeit(lambda: lay.matvec_fused(x, yf)); print('fused (full X, no Y)', out['fused']['median'], flush=True)

out['panels'] = []
for b in budgets:
    np_, mx = lay.panel_plan(b)
    lay.matvec_panel(x, yp); sync(); d = float(cp.abs(yp-yr).max())
    tm = timeit(lambda: lay.matvec_panel(x, yp))
    out['panels'].append(dict(budget_entries=b, panels=np_, panel_GiB=mx*8/2**30, max_abs_diff=d, **tm))
    print('panels', b, np_, 'diff', d, 'median', tm['median'], flush=True)
    del lay.gPanel; cp.get_default_memory_pool().free_all_blocks()

# ground state with Layout3Fly and with the folded product (same Lanczos, same start)
E1, it1 = l3.lanczos(lambda a, b: lay.matvec_gpu(a, b), n, cp, tol=1e-13, maxit=400)
E2, it2 = l3.lanczos(lambda a, b: lay.matvec_fused(a, b), n, cp, tol=1e-13, maxit=400)
out['lanczos'] = dict(fly=[E1, it1], fused=[E2, it2]); print('lanczos', out['lanczos'], flush=True)
del lay, x, yr, yf, yp; cp.get_default_memory_pool().free_all_blocks()

# ---------------------------------------------------------------- sub engine: on the fly, then stored
cl = L.LatticeCluster('kagome', A1, A2); model = cl.heisenberg(1.0)
for name, pol in (('sub_fly', False), ('sub_stored', 'auto')):
    t0 = time.perf_counter()
    e = es.SubEngine(model, 18, cl, (0.0, 0.0), 'X0', 1, device='gpu', stored=pol)
    st = time.perf_counter()-t0
    xx = cp.asarray(np.random.default_rng(0).standard_normal(e.dim)); yy = cp.empty_like(xx)
    r = dict(dim=int(e.dim), setup_s=st, stored_GiB=getattr(e, 'stored_bytes', 0)/2**30, stored_rows=getattr(e, 'stored_rows', None),
             memory=mem(), **timeit(lambda: e.matvec(xx, yy)))
    if name == 'sub_stored':
        res = e.ground_energy(tol=1e-13, maxit=400); r['ground'] = repr(res)[:300]
    out[name] = r; print(name, {k: v for k, v in r.items() if k != 'all'}, flush=True)
    del e, xx, yy; cp.get_default_memory_pool().free_all_blocks()

print('JSON', json.dumps(out))
