#!/usr/bin/env python3
"""Same sector, one CPU thread: edc_sub computing the connections during every product (on the fly), edc_sub with the
stored connectivity, and the layout engine edc_glayout on the CPU.
    OMP_NUM_THREADS=1 routes.py out.json [a1x a1y a2x a2y nup flip]
Per route: set-up seconds (tables, compilation from a warm cache, stored tables), memory of its tables, H v (median of
interleaved rounds), ground energy of one Lanczos run (tol 1e-12) and its number of products and seconds."""
import os, sys, json, time
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', '..'))
assert os.environ.get('OMP_NUM_THREADS') == '1'
import numpy as np, edc_lattices as L, edc_sub as es, edc_glayout as eg
a1x, a1y, a2x, a2y, NUP, FLIP = (int(v) for v in sys.argv[2:8]) if len(sys.argv) > 7 else (2, 0, 0, 4, 12, 0)
cl = L.LatticeCluster('kagome', (a1x, a1y), (a2x, a2y)); m = cl.heisenberg(1.0); k0 = cl.momenta()[0]
mk = dict(fly=lambda: es.SubEngine(m, NUP, cl, k0, 'X0', FLIP, stored=False), stored=lambda: es.SubEngine(m, NUP, cl, k0, 'X0', FLIP, stored=True),
          layout=lambda: eg.LayoutEngine(m, NUP, cl, k0, 'X0', FLIP, device='cpu'))
for f in mk.values():                                   # compile everything once (warm cache for the timed set-ups)
    f()
E, out = {}, {}
for n, f in mk.items():
    t = time.perf_counter(); e = f(); ts = time.perf_counter() - t
    tab = (sum(a.nbytes for a in e.arrs.values()) + (e.stored_bytes if n == 'stored' else 0)) if n != 'layout' else e.stored_bytes
    E[n] = e; out[n] = dict(setup_seconds=ts, dim=int(e.dim), table_MiB=tab/2**20)
dims = {n: v['dim'] for n, v in out.items()}; assert len(set(dims.values())) == 1, dims
x = {n: np.random.default_rng(1).standard_normal(e.dim) for n, e in E.items()}; y = {n: np.zeros(e.dim) for n, e in E.items()}
T = {n: [] for n in E}
for rnd in range(11):
    for n in (list(E) if rnd % 2 == 0 else list(E)[::-1]):
        t = time.perf_counter()
        for _ in range(8):
            E[n].matvec(x[n], y[n])
        T[n].append((time.perf_counter() - t)/8)
for n, e in E.items():
    out[n]['Hv_median'] = float(np.median(T[n])); out[n]['Hv_q'] = [float(np.percentile(T[n], p)) for p in (25, 75)]
    t = time.perf_counter(); En, it, _ = e.ground_energy(tol=1e-12); out[n].update(E=En, lanczos_steps=it, lanczos_seconds=time.perf_counter() - t)
    print(f'{n:7s}: set-up {out[n]["setup_seconds"]:.3f} s, tables {out[n]["table_MiB"]:.1f} MiB, H v {out[n]["Hv_median"]*1e3:.3f} ms, '
          f'Lanczos {it} steps {out[n]["lanczos_seconds"]:.3f} s, E = {En:.12f}', flush=True)
json.dump(dict(cluster=f'kagome ({a1x},{a1y})x({a2x},{a2y})', N=cl.N, nup=NUP, flip=FLIP, routes=out), open(sys.argv[1], 'w'), indent=1)
