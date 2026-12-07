#!/usr/bin/env python3
"""Dynamical structure factor of the XXZ cluster at T = 0 in one S_z sector, for every allowed momentum transfer q.

  H = sum_shells J_s sum_bonds [S^z S^z + alpha (S^x S^x + S^y S^y)] (- h sum S^z: a field along z only shifts sectors;
  S^zz stays in the sector, S^-+ / S^+- connect N_up to N_up -/+ 1 and their poles move by -/+ h).
Ground state of the sector N_up at momentum K0 (given, or the lowest of all momenta when --k0 is omitted: then every
momentum sector is solved first).  Poles and weights per q (edc.ed.dsf.path_spectrum, translation-only sectors).
Usage: sqw_xxz.py KIND A1x,A1y,A2x,A2y J1[,J2] ALPHA NUP PROBE(z|+|-) OUT.json [--k0 kx,ky] [--steps 200] [--device cpu|gpu]"""
import sys, os, json, math, argparse, time
import numpy as np
_HERE = os.path.dirname(os.path.abspath(__file__))
_ROOT = os.path.dirname(os.path.dirname(_HERE))
sys.path.insert(0, os.path.join(_ROOT, 'src'))
sys.path.insert(0, _ROOT)
import edc, edc.lattice.clusters as L, edc.hubbard.sym as hs, edc.ed.dsf as edc_dsf

ap = argparse.ArgumentParser()
ap.add_argument('kind'); ap.add_argument('vectors'); ap.add_argument('J'); ap.add_argument('alpha', type=float)
ap.add_argument('nup', type=int); ap.add_argument('probe'); ap.add_argument('out')
ap.add_argument('--k0', default=''); ap.add_argument('--steps', type=int, default=200); ap.add_argument('--device', default='cpu')
ap.add_argument('--tol', type=float, default=1e-10)
args = ap.parse_args()
a = [int(v) for v in args.vectors.split(',')]; J = [float(v) for v in args.J.split(',')]
cl = L.LatticeCluster(args.kind, (a[0], a[1]), (a[2], a[3])); N = cl.N
model = edc.SpinHalfModel(N)
for sh, Jv in enumerate(J, start=1):
    if Jv:
        for b0, b1 in cl.bonds(sh):
            model.zz(b0, b1, Jv); model.exchange(b0, b1, Jv*args.alpha)
t0 = time.perf_counter()
moms = [tuple(float(x) for x in k) for k in cl.momenta()]
if args.k0:
    k0 = tuple(float(x)*math.pi for x in args.k0.split(','))
    k0 = min(moms, key=lambda k: np.abs(np.exp(1j*np.array(k))-np.exp(1j*np.array(k0))).sum())
    scan = None
else:
    scan = []
    for k in moms:
        e = edc_dsf.TranslationSector(model, args.nup, cl, k, device=args.device)
        hs.lanczos(e, tol=args.tol, rtol=args.tol, maxit=600, seed=1)
        _, E, _ = hs.ground_state_vector(e)
        scan.append(dict(k_over_pi=[x/math.pi for x in k], E=E, dim=e.dim)); del e
    k0 = moms[int(np.argmin([s['E'] for s in scan]))]
res = edc_dsf.path_spectrum(model, cl, k0, moms, probe=args.probe, steps=args.steps, device=args.device, nup=args.nup,
                            solver_tol=args.tol, maxiter=800, seed=3)
out = dict(kind=args.kind, vectors=a, N=N, J=J, alpha=args.alpha, nup=args.nup, probe=args.probe, k0_over_pi=[x/math.pi for x in k0],
           E0=res['E0'], residual=res['residual'], source_dim=res['source_dim'], momentum_scan=scan, seconds=time.perf_counter()-t0,
           q=[dict(q_over_pi=[x/math.pi for x in r['q']], poles=np.asarray(r['poles']).tolist(), weights=np.asarray(r['weights']).tolist(),
                   norm2=r['norm2'], sum_rule_error=r['sum_rule_error'], target_dim=r['target_dim']) for r in res['results']])
json.dump(out, open(args.out, 'w'))
print(f"N {N} alpha {args.alpha} nup {args.nup} probe {args.probe}: K0/pi {out['k0_over_pi']}, E0 {res['E0']:.12f}, "
      f"{len(moms)} q, {out['seconds']:.1f} s", flush=True)
