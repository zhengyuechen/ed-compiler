#!/usr/bin/env python3
"""One product of single symmetry blocks on one GPU: the general three-layout product (glayout.py) against the sub
engine computing matrix elements on the fly and against its stored connectivity (where that fits).
Usage: bench.py A1x,A1y,A2x,A2y J1[,J2] nup:block[:check] ... [lanczos=K] [nosub]
  check: also the lowest level, by both engines (Lanczos to 1e-10); lanczos=K: at most K steps of ours."""
import sys, os, json, time
import numpy as np, cupy as cp
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', '..'))
import edc.lattice.clusters as L, edc.hubbard.sym as hs, edc.ed.sub as edc_sub
from glayout import GLayout, lanczos

a = [int(v) for v in sys.argv[1].split(',')]; J = [float(v) for v in sys.argv[2].split(',')]
cl = L.LatticeCluster('kagome', (a[0], a[1]), (a[2], a[3])); model = cl.heisenberg(*J); N = cl.N
items = [x for x in sys.argv[3:] if x[0].isdigit()]
K = next((int(x.split('=')[1]) for x in sys.argv if x.startswith('lanczos=')), 1000); nosub = 'nosub' in sys.argv
sync = lambda: cp.cuda.Device().synchronize()
pool = cp.get_default_memory_pool()
for item in items:
    f = item.split(':'); nup, bi = int(f[0]), int(f[1]); check = len(f) > 2
    k, ir, fl, pops, mult = hs.sectors(cl, nup, N-nup)[bi]
    out = dict(N=N, J=J, nup=nup, block=bi, irrep=ir, flip=fl, mult=mult)
    try:
        g = GLayout(cl, nup, k, ir, fl, pops, J, xp=cp, chunk=1 << 24, log=lambda *s: print('   ', *s, file=sys.stderr, flush=True)); g.to_gpu()
        out.update(dim=g.dim, real=g.real, layouts=[dict(S=l.S, orbit=len(l.orbit), K=l.nK, entries=l.nexp, bonds=len(l.MASK)) for l in g.lays],
                   setup_layout=g.setup_seconds, table_gib=g.table_bytes/2**30)
        x = cp.asarray(np.random.default_rng(0).standard_normal(g.dim).astype(g.dtype)); y = cp.empty_like(x)
        g.matvec_gpu(x, y); sync(); best = 1e9
        for _ in range(4):
            t = time.perf_counter(); g.matvec_gpu(x, y); sync(); best = min(best, time.perf_counter()-t)
        for key in g.times:
            g.times[key] = 0.0
        for _ in range(3):
            g.matvec_gpu(x, y, timed=True)
        out.update(layout_product=best, layout_split={key: v/3 for key, v in g.times.items()}, layout_pool_gib=pool.total_bytes()/2**30)
        del x, y
        if check or K < 1000:
            t = time.perf_counter(); E, it = lanczos(g.matvec_gpu, g.dim, cp, g.dtype, tol=1e-10, maxit=K); sync()
            out.update(layout_E=E, layout_steps=it, layout_lanczos_seconds=time.perf_counter()-t)
        del g
    except Exception as ex:
        out['layout_error'] = repr(ex)[:200]
    pool.free_all_blocks()
    if not nosub:
        try:
            t0 = time.perf_counter()
            e = edc_sub.SubEngine(model, nup, cl, k, ir, fl, device='gpu', point_ops=pops, stored=0)
            sync(); out.update(sub_dim=e.dim, group_order=e.group_order, setup_fly=time.perf_counter()-t0, fly_product=e.time_matvec(3))
            if check:
                t = time.perf_counter(); r = e.ground_energy(tol=1e-10); sync()
                out.update(sub_E=float(r[0] if isinstance(r, (tuple, list)) else r), sub_lanczos_seconds=time.perf_counter()-t)
            del e
        except Exception as ex:
            out['fly_error'] = repr(ex)[:200]
        pool.free_all_blocks()
        try:
            t0 = time.perf_counter()
            e = edc_sub.SubEngine(model, nup, cl, k, ir, fl, device='gpu', point_ops=pops, stored='partial')
            sync(); st = getattr(e, '_st', None)
            if st is not None:
                out.update(stored_rows=int(st.get('rows', e.dim)), stored_gib=getattr(e, 'stored_bytes', 0)/2**30, setup_stored=time.perf_counter()-t0,
                           stored_product=e.time_matvec(3))
            del e
        except Exception as ex:
            out['stored_error'] = repr(ex)[:200]
        pool.free_all_blocks()
    print(json.dumps(out), flush=True)
