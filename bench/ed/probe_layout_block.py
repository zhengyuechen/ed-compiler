#!/usr/bin/env python3
"""The steps thermo_run.py takes on one block with the layout engine, with device memory and time after each: engine
construction (mode chosen, memory it assumed), the two Lanczos vectors, then a few products.
Usage: probe_layout_block.py KIND A1x,A1y,A2x,A2y J ALPHA NUP BLOCK [--products 3] [--real-form]"""
import sys, os, time, math, argparse, json
sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))), 'src'))
import numpy as np
import cupy as cp
import edc, edc.lattice.clusters as L, edc.hubbard.sym as hs, edc.ed.glayout as edc_glayout

ap = argparse.ArgumentParser()
ap.add_argument('kind'); ap.add_argument('vectors'); ap.add_argument('J'); ap.add_argument('alpha', type=float)
ap.add_argument('nup', type=int); ap.add_argument('block', type=int)
ap.add_argument('--products', type=int, default=3); ap.add_argument('--real-form', action='store_true')
a = ap.parse_args()
v = [int(t) for t in a.vectors.split(',')]; J = [float(t) for t in a.J.split(',')]
cl = L.LatticeCluster(a.kind, (v[0], v[1]), (v[2], v[3])); N = cl.N
model = edc.SpinHalfModel(N)
for sh, Jv in enumerate(J, start=1):
    if Jv:
        for b0, b1 in cl.bonds(sh):
            model.zz(b0, b1, Jv); model.exchange(b0, b1, Jv*a.alpha)
k, ir, fl, pops, mult = hs.sectors(cl, a.nup, N-a.nup)[a.block]
pool = cp.get_default_memory_pool(); sync = lambda: cp.cuda.Device().synchronize()
T0 = time.perf_counter()


def say(what, **kw):
    sync(); free, tot = cp.cuda.Device().mem_info
    print(json.dumps(dict(t=round(time.perf_counter()-T0, 2), step=what, pool_gib=round(pool.total_bytes()/2**30, 2),
                          used_gib=round((tot-free)/2**30, 2), **kw)), flush=True)


kw = dict(real_form=True) if a.real_form else {}
e = edc_glayout.LayoutEngine(model, a.nup, cl, k, ir, fl, device='gpu', point_ops=pops, **kw)
say('engine', dim=int(e.dim), real=bool(e.real), antiunitary=bool(getattr(e, 'antiunitary', False)), expand=e.expand, fold=e.fold,
    mode_need_gib={k_: round(v_/2**30, 1) for k_, v_ in getattr(e, 'mode_need', {}).items()},
    mode_free_gib=round(getattr(e, 'mode_free', 0)/2**30, 1), setup_s=round(e.setup_seconds, 1))
pool.free_all_blocks(); say('freed')
x = hs._random_vector(cp, e.dim, e.real, 12345, False)
if getattr(e, 'antiunitary', False):
    x = e.project(x)
say('vector 1')
y = cp.zeros(e.dim, x.dtype); say('vector 2')
for i in range(a.products):
    sync(); t = time.perf_counter(); e.matvec(x, y); sync()
    say(f'product {i}', seconds=round(time.perf_counter()-t, 3), ns_per_state=round((time.perf_counter()-t)/e.dim*1e9, 3))
