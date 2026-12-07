#!/usr/bin/env python3
"""Lowest levels of the XXZ kagome model at every momentum of a torus (translations only), for small anisotropy.

    xxz_lowk.py <out.json> --cluster 2,2,-2,2 --alphas 0.02,0.05,0.1 [--sz 0] [--nev 2] [--device cpu]

H = sum_bonds [S^z S^z + alpha (S^x S^x + S^y S^y)].  Written per alpha: E0 over the momenta, (E0 + N/6)/alpha, and
(E_k - E0)/alpha for the lowest levels of every momentum, to compare with the first-order values of ising_eff.py."""
import sys, os, json, math, argparse
_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.join(_ROOT, 'src'))
sys.path.insert(0, _ROOT)
import numpy as np
import edc, edc.lattice.clusters as L, edc.ed.sub as edc_sub, edc.hubbard.sym as hs

ap = argparse.ArgumentParser()
ap.add_argument('out'); ap.add_argument('--cluster', required=True); ap.add_argument('--alphas', required=True)
ap.add_argument('--sz', type=int, default=0); ap.add_argument('--nev', type=int, default=2); ap.add_argument('--device', default='cpu')
a = ap.parse_args()
A = [int(x) for x in a.cluster.split(',')]
cl = L.LatticeCluster('kagome', (A[0], A[1]), (A[2], A[3])); N = cl.N
out = dict(cluster=A, N=N, Sz=a.sz, runs=[])
for alpha in [float(x) for x in a.alphas.split(',')]:
    model = edc.SpinHalfModel(N)
    for i, j in cl.bonds(1):
        model.zz(i, j, 1.0); model.exchange(i, j, alpha)
    rows = []
    for k in cl.momenta():
        e = edc_sub.SubEngine(model, N//2+a.sz, cl, k, 'X0', 0, device=a.device, point_ops=['E'])
        lev, it, _ = hs.lanczos(e, tol=1e-13, maxit=3000, nev=a.nev, stable=5)
        rows.append(([float(x/math.pi) % 2 for x in k], [float(x) for x in np.atleast_1d(lev)], int(e.dim), int(it)))
        del e
    E0 = min(r[1][0] for r in rows)
    rec = dict(alpha=alpha, E0=E0, eps0=(E0+N/6)/alpha, momenta=[dict(k_over_pi=k, gaps_over_alpha=[(x-E0)/alpha for x in lev], dim=d, steps=it) for k, lev, d, it in rows])
    out['runs'].append(rec)
    print(f"alpha = {alpha}: (E0 + N/6)/alpha = {rec['eps0']:.6f}; (E_k - E0)/alpha: "
          + ', '.join(f"[{m['k_over_pi'][0]:.2f},{m['k_over_pi'][1]:.2f}] " + '/'.join(f'{g:.4f}' for g in m['gaps_over_alpha']) for m in sorted(rec['momenta'], key=lambda m: m['gaps_over_alpha'][0])), flush=True)
    json.dump(out, open(a.out, 'w'))
