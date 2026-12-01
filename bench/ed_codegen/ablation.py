#!/usr/bin/env python3
"""Where B's gain over A comes from: A, A with the sizes and loop bounds as compile-time
constants (A-const; shift groups, masks and flip masks still read from memory), and B, interleaved, one thread.
    OMP_NUM_THREADS=1 ablation.py out.json [a1x a1y a2x a2y nup flip]"""
import os, sys, json, time, ctypes
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', '..'))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
assert os.environ.get('OMP_NUM_THREADS') == '1'
import numpy as np, edc_lattices as L, edc_sub as es, generic_sub as gs
a1x, a1y, a2x, a2y, NUP, FLIP = (int(v) for v in sys.argv[2:8]) if len(sys.argv) > 7 else (2, 0, 0, 4, 12, 0)
P = lambda a: ctypes.c_void_p(a.ctypes.data)
cl = L.LatticeCluster('kagome', (a1x, a1y), (a2x, a2y)); m = cl.heisenberg(1.0)
B = es.SubEngine(m, NUP, cl, cl.momenta()[0], 'X0', FLIP, stored=False); d = gs.describe(B)
A, _ = gs.build(B.real, B.rank64); C, tc = gs.build(B.real, B.rank64, fixed=d)
x = np.random.default_rng(1).standard_normal(B.dim) if B.real else np.random.default_rng(1).standard_normal(B.dim)*(1+1j); y = np.zeros_like(x); yr = np.zeros_like(x)
B._bind_cpu(); B.lib.mv(P(x), P(yr), ctypes.c_int64(B.dim), ctypes.c_int(0))
libs = dict(A=A, A_const=C, B=B.lib); out = {}
for n in ('A', 'A_const'):
    gs.bind(libs[n], B, d); libs[n].mv(P(x), P(y), ctypes.c_int64(B.dim), ctypes.c_int(0)); out[n + '_diff'] = float(np.abs(y - yr).max())
T = {n: [] for n in libs}
for rnd in range(15):
    order = list(libs) if rnd % 2 == 0 else list(libs)[::-1]
    for n in order:
        f = libs[n].mv; t = time.perf_counter()
        for _ in range(10):
            f(P(x), P(y), ctypes.c_int64(B.dim), ctypes.c_int(0))
        T[n].append((time.perf_counter() - t)/10)
for n in T:
    out[n] = dict(zip(('q25', 'median', 'q75'), (float(np.percentile(T[n], p)) for p in (25, 50, 75))))
print(f'{cl.N} sites, dim {B.dim}: H v median A {out["A"]["median"]*1e3:.3f} ms, A-const {out["A_const"]["median"]*1e3:.3f} ms, B {out["B"]["median"]*1e3:.3f} ms; '
      f'differences from B: A {out["A_diff"]:.1e}, A-const {out["A_const_diff"]:.1e}', flush=True)
json.dump(out, open(sys.argv[1], 'w'), indent=1)
