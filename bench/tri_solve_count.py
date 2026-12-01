#!/usr/bin/env python3
"""How often the shared Lanczos driver solves the tridiagonal problem, and what that costs relative to a product.

`edc_hubbard_sym.lanczos` solves the growing tridiagonal matrix once per iteration when nev = 1 (to test the energy
criterion), and a second time with two Ritz vectors only on iterations where the energy criterion has already been met
and rtol or etol was given.  So "every step solves it twice" (performance audit 2026-11-27, item C2) holds only for
those last few steps.  This script counts instead of guessing: it wraps `scipy.linalg.eigvalsh_tridiagonal` and
`eigh_tridiagonal` (the driver imports both inside the loop, so the module attribute is what is looked up), runs one
ground state through the CPU `sub` engine, and prints the counts with their wall time beside the product count and the
time of the products.  Use it to decide whether to check the criterion every 4 steps (as `edc_rows` already does).

    tri_solve_count.py [kagome|rect] [a1x,a1y,a2x,a2y] [nup] [k1,k2] [irrep] [flip] [rtol]

Defaults: kagome (2,1),(-2,4), nup = 15 (S_z = 0), k = 0,0, irrep X0, flip 0, no rtol.
"""
import sys, os, time, json
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import numpy as np
import scipy.linalg as sla
import edc_lattices as L, edc_lattice as el, edc_sub

kind = sys.argv[1] if len(sys.argv) > 1 else 'kagome'
a = [int(v) for v in (sys.argv[2].split(',') if len(sys.argv) > 2 else '2,1,-2,4'.split(','))]
nup = int(sys.argv[3]) if len(sys.argv) > 3 else 15
k = tuple(float(v)*np.pi for v in (sys.argv[4].split(',') if len(sys.argv) > 4 else '0,0'.split(',')))
ir = sys.argv[5] if len(sys.argv) > 5 else 'X0'
flip = int(sys.argv[6]) if len(sys.argv) > 6 else 0
rtol = float(sys.argv[7]) if len(sys.argv) > 7 and sys.argv[7] != '-' else None

count = {'eigvalsh': 0, 'eigh': 0, 'eigvalsh_s': 0.0, 'eigh_s': 0.0}
_ev, _eh = sla.eigvalsh_tridiagonal, sla.eigh_tridiagonal


def counting(f, name, tkey):
    def g(*args, **kw):
        t0 = time.perf_counter()
        try:
            return f(*args, **kw)
        finally:
            count[name] += 1; count[tkey] += time.perf_counter()-t0
    return g


sla.eigvalsh_tridiagonal = counting(_ev, 'eigvalsh', 'eigvalsh_s')
sla.eigh_tridiagonal = counting(_eh, 'eigh', 'eigh_s')

if kind == 'square':
    cl = el.Cluster((a[0], a[1]), (a[2], a[3])); model = cl.j1j2(1.0)
else:
    cl = L.LatticeCluster(kind, (a[0], a[1]), (a[2], a[3])); model = cl.heisenberg(1.0)
e = edc_sub.SubEngine(model, nup, cl, k, ir, flip, device='cpu')
n = e.dim
x = np.random.default_rng(1).standard_normal(n); y = np.empty_like(x)
e.matvec(x, y); e.matvec(x, y)
prod = min((lambda t0: (e.matvec(x, y), time.perf_counter()-t0)[1])(time.perf_counter()) for _ in range(2))

for r in ((rtol,) if rtol is not None else (None,)):
    count.update(eigvalsh=0, eigh=0, eigvalsh_s=0.0, eigh_s=0.0)
    t0 = time.perf_counter(); E, it, _ = e.ground_energy(tol=1e-12, maxit=4000, rtol=r); wall = time.perf_counter()-t0
    print(json.dumps(dict(lattice=kind, A=a, nup=nup, dim=n, rtol=r, iterations=it, E=E,
                          eigvalsh_calls=count['eigvalsh'], eigh_calls=count['eigh'],
                          eigvalsh_ms=round(1e3*count['eigvalsh_s'], 1), eigh_ms=round(1e3*count['eigh_s'], 1),
                          product_ms=round(1e3*prod, 3), products=it, wall_s=round(wall, 3),
                          solve_share_of_wall=round((count['eigvalsh_s']+count['eigh_s'])/wall, 3))), flush=True)
