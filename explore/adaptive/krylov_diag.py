#!/usr/bin/env python3
"""Why do some sectors not converge at D = 2400?  Diagnostic closing sweeps on a saved state (frozen v3r-state).

    krylov_diag.py ENGINE_DIR KG_CODE_DIR STATE.npz Lx c D out.json [plain=2] [restart=4] [R=3]

The layer solve is the Lanczos of edc.dmrg.gpu.DMRGGPU3r (40 reserved vectors, same stopping test), with two
additions, both inside a subclass (the frozen engine is not changed):
  record   for every solve the two lowest Ritz values of its last tridiagonal: their difference is the local level
           spacing seen by the solve; and the residual against the tolerance, as v3r;
  restart  R > 0: a solve that ends at the 40-vector cap above tolerance starts again from its Ritz vector, up to R
           times (same memory: the 40 vectors are reused).
The spacing is a rough estimate (Ritz values of a Lanczos started from the previous tensor), reported only for solves
of at least 10 steps.
Sweeps: `plain` closing sweeps (tolerance 1e-6) without restarts, then `restart` closing sweeps with R restarts.  Per
sweep: energy, time, solves above tolerance, Krylov products, smallest local Ritz spacing (and where).  At the start and
at the end: <S_z> per layer and the energy of every row of bonds (profiles.py)."""
import sys, os, json, time
V, KG = sys.argv[1], sys.argv[2]; sys.path.insert(0, V); sys.path.insert(0, KG)
import numpy as np
import edc.dmrg.layer as ed, edc.dmrg.gpu as eg, edc.dmrg.gpu as e3r, edc.dmrg.state as st
import cupy as cp
from profiles import profiles

path, Lx, c, D, out = sys.argv[3], int(sys.argv[4]), int(sys.argv[5]), int(sys.argv[6]), sys.argv[7]
opt = dict(a.split('=', 1) for a in sys.argv[8:]); NPLAIN, NREST, R = int(opt.get('plain', 2)), int(opt.get('restart', 4)), int(opt.get('R', 3))
pool = cp.get_default_memory_pool()


class Diag(e3r.DMRGGPU3r):
    restarts = 0

    def solve(self, r, tol=1e-6, maxit=40):
        assert not self.host
        t00 = time.perf_counter(); H = eg.Product(self, r, self.prof); n = H.n
        v = self.M[r]/cp.linalg.norm(self.M[r])
        if self.noise > 0:
            xi = cp.random.standard_normal(n); v = v + (self.noise/float(cp.linalg.norm(xi)))*xi; v /= cp.linalg.norm(v)
        m = min(maxit, n); V = cp.empty((m, n)); products = 0
        for rs in range(self.restarts + 1):
            V[0] = v; al = []; be = []; E = None; y = np.array([1.0]); k = 1; ev = np.array([np.nan])
            for it in range(m):
                w = H.apply(V[it]); self.stats['products'] += 1; products += 1
                a = float(V[it] @ w); al.append(a); w -= a*V[it]
                if be:
                    w -= be[-1]*V[it-1]
                w -= V[:k].T @ (V[:k] @ w); b = float(cp.linalg.norm(w))
                ev, Sv = np.linalg.eigh(np.diag(al) + np.diag(be, 1) + np.diag(be, -1)); E = float(ev[0]); y = Sv[:, 0]
                stop = b*abs(y[-1]) < tol*max(1.0, abs(E)) or b < 1e-13 or k == n or k == m
                if not stop:
                    be.append(b); V[k] = w/b; k += 1
                if stop:
                    break
            res = b*abs(y[-1]); ta = tol*max(1.0, abs(E))
            x = cp.asarray(y[:k]) @ V[:k]; x /= cp.linalg.norm(x)
            if res < ta or b < 1e-13 or k == n or m >= n:
                break
            v = x
        self.reslog.append(dict(sweep=self.sweep_no, D=int(self.sweep_D), layer=r, n=int(n), k=k, residual=res, tolerance=ta,
                                capped=bool(k == m and res >= ta and m < n), restarts=rs, products=products,
                                ritz_spacing=float(ev[1]-ev[0]) if len(ev) > 1 else float('nan')))
        self.M[r] = x; self.peak = max(self.peak, pool.total_bytes()); self._dev = (r, H, x)
        del V, v
        self.stats['solves'] += 1; self.stats['t_products'] += time.perf_counter()-t00
        return E


lat = ed.kagome_cylinder(Lx, c); model = ed.Model(lat)
eng = st.load_state(path, model, cls=Diag); nup = int(eng.bond[eng.n].m[0]); K = int(eng.bond[eng.n].k[0]); E0 = float(eng.loaded['energy'])
eng.reslog = []; eng.sweep_no = 0
res = dict(state=os.path.basename(path), lattice=lat.name, D=D, Sz=nup-lat.N//2, K=K, E_file=E0, R=R, sweeps=[], job=os.environ.get('SLURM_JOB_ID', ''))
print(f"{lat.name} D {D} S_z {res['Sz']} K {K}: state {res['state']}, E = {E0:.10f}", flush=True)
for i in range(NPLAIN + NREST):
    eng.restarts = 0 if i < NPLAIN else R
    ts = time.perf_counter(); E = float(eng.sweep(D, 0.0, 1e-6, noise=0.0)); cp.cuda.Device().synchronize(); sec = time.perf_counter()-ts; pool.free_all_blocks()
    es = [e for e in eng.reslog if e['sweep'] == eng.sweep_no]; long = [e for e in es if e['k'] >= 10]   # spacing only from solves of >= 10 steps
    small = min(long, key=lambda e: e['ritz_spacing']) if long else dict(ritz_spacing=float('nan'), layer=-1)
    row = dict(sweep=i+1, restarts=eng.restarts, E=E, seconds=sec, above_tolerance=sum(e['capped'] for e in es), solves=len(es),
               products=sum(e['products'] for e in es), restarts_used=sum(e['restarts'] for e in es), largest_ratio=max(e['residual']/e['tolerance'] for e in es),
               min_ritz_spacing=small['ritz_spacing'], min_spacing_layer=small['layer'], ritz_spacing=[e['ritz_spacing'] for e in es], layers=[e['layer'] for e in es])
    res['sweeps'].append(row)
    print(f"  sweep {i+1} (R={eng.restarts}): E = {E:.10f} ({E-E0:+.2e}), {sec:.1f} s, products {row['products']}, above tolerance {row['above_tolerance']}/{row['solves']}, "
          f"largest residual/tol {row['largest_ratio']:.1f}, smallest Ritz spacing of solves with >= 10 steps {row['min_ritz_spacing']:.2e} (layer {row['min_spacing_layer']})", flush=True)
    json.dump(res, open(out, 'w'), indent=1)
pr = profiles(eng, D, nup, E); res['end'] = dict(E=E, layer_sz=pr['layer_sz'], rows=pr['rows']); res['peak_pool_GiB'] = eng.peak/2**30
json.dump(res, open(out, 'w'), indent=1)
