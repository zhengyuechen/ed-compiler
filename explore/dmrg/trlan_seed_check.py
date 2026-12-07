#!/usr/bin/env python3
"""One run of the converged comparison in bench_trlan_converged.py, through the engine option, with a chosen seed.

usage: trlan_seed_check.py OUT.json Lx c D seed mode       mode: base | trlan32 | trlan64   (trlan = (12, 4), 40 products)

Same schedule as bench_trlan_converged.py (warm sweeps at D/4, D/2 with noise 1e-4, expansion ladder at D, closing sweeps
at alpha = 0, tol = 1e-6 until two sweeps agree to 1e-7).  At the end the Ritz value of the last layer solve is compared
with the FP64 Rayleigh quotient <x|H|x> of the vector that solve stored (one more product)."""
import sys, os, json, time
import cupy as cp
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', '..', 'src'))
import edc_dmrg as ed
import edc_dmrg_sharedslab as e1s

out, Lx, c, D, seed, mode = sys.argv[1], int(sys.argv[2]), int(sys.argv[3]), int(sys.argv[4]), int(sys.argv[5]), sys.argv[6]
kw = dict(base={}, trlan32=dict(trlan=(12, 4), trlan_fp32=True), trlan64=dict(trlan=(12, 4), trlan_fp32=False))[mode]
lat = ed.kagome_cylinder(Lx, c); model = ed.Model(lat)
eng = e1s.DMRGGPU3g1slab(model, lat.N // 2, 0, seed=seed, **kw)
t0 = time.perf_counter(); rec = dict(Lx=Lx, c=c, N=lat.N, D=D, seed=seed, mode=mode, sweeps=[])
for Dw in (D // 4, D // 2):
    rec['sweeps'].append(dict(phase='warm', D=Dw, E=eng.sweep(Dw, 1e-2, tol=1e-4, noise=1e-4)))
for al in (1e-2, 1e-3, 1e-4, 1e-5):
    rec['sweeps'].append(dict(phase='ladder', alpha=al, E=eng.sweep(D, al, tol=3e-5, noise=0.0)))
E_prev = None
for sw in range(25):
    E = eng.sweep(D, 0.0, tol=1e-6, noise=0.0)
    rec['sweeps'].append(dict(phase='close', E=E, products=int(eng.stats['products'])))
    print(json.dumps(rec['sweeps'][-1]), flush=True)
    if E_prev is not None and abs(E - E_prev) < 1e-7:
        break
    E_prev = E
r, H, x = eng._dev
rq = float(x @ H.apply(x)) / float(x @ x)
capped = [e for e in eng.reslog if e['capped']]
rec.update(E=E, rayleigh=rq, ritz_minus_rayleigh=E - rq, products=int(eng.stats['products']),
           seconds=round(time.perf_counter() - t0, 1), peak_gib=round(max(s['pool_gib'] for s in eng.sweep_log), 2),
           capped_solves=len(capped), solves=len(eng.reslog))
print(json.dumps({k: v for k, v in rec.items() if k != 'sweeps'}), flush=True)
json.dump(rec, open(out, 'w'), indent=1)
