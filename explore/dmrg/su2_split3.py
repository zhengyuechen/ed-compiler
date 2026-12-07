"""su2_split.py for the src/ + explore/dmrg layout: (j, k) SU(2) layer DMRG, per sweep wall time and energy.
usage: su2_split3.py REPO Lx c D S2 K out.json [gemm]      (C solve path on unless SU2DMRG_C=0)"""
import sys, os, json, time
REPO = sys.argv[1]; sys.path[:0] = [os.path.join(REPO, 'src'), os.path.join(REPO, 'explore', 'dmrg')]
import numpy as np, edc.dmrg.layer as ed, su2_dmrg as su
Lx, c, D, S2, K = (int(v) for v in sys.argv[2:7]); out = sys.argv[7]
if 'gemm' in sys.argv[8:]:
    import su2_gemm; su2_gemm.install(su); print('moves/environments: chained BLAS products (su2_gemm)', flush=True)
print('solve path:', 'C/OpenMP' if os.environ.get('SU2DMRG_C', '1') != '0' else 'python', flush=True)
lat = ed.kagome_cylinder(Lx, c); model = su.SU2Model(lat)
eng = su.SU2DMRG(model, S2, K, seed=0); alphas = list(su.ALPHAS); tol = 3e-5; rows = []; t0 = time.perf_counter()
sched = [(max(min(D, 64), D//4), 1e-2, tol, 1e-2), (max(min(D, 64), D//2), 1e-2, tol, 1e-2)] + [(D, al, tol if al > 0 else tol/30, 0.0) for al in alphas]
for sw, (Dw, al, tl, noise) in enumerate(sched):
    s0 = dict(eng.stats); ts = time.perf_counter()
    E = eng.sweep(Dw, al, tl, noise)
    te = time.perf_counter(); st = eng.stats
    rows.append(dict(sweep=sw+1, D=Dw, expansion=al, E=E, seconds=te-ts, elapsed=te-t0, products=st['products']-s0['products'],
                     solve=st['t_solve']-s0['t_solve'], move=st['t_move']-s0['t_move'], env=st['t_env']-s0['t_env'],
                     multiplets=max(eng.bond_multiplets()), states=max(eng.bond_states())))
    r = rows[-1]; print(f"sweep {sw+1:2d} D={Dw:4d} exp={al:.0e} E {E:.10f} | {r['seconds']:7.1f} s = solve {r['solve']:6.1f} + move {r['move']:6.1f} + env {r['env']:6.1f} | cum {r['elapsed']:7.1f} s", flush=True)
json.dump(rows, open(out, 'w'), indent=1)
