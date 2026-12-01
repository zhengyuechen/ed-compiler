#!/usr/bin/env python3
"""LayoutEngine on 36d (periods (2,2),(-2,4)), S_z = 0, Gamma, X0, flip = +1: the pair-word loop (the W lists of the
constructor, replicated from edc_glayout.py), the dry=True preparation, and one full block on the GPU (construction,
synchronised product, ground energy to the kq0 tolerance) for scale.

    python lay_prep.py CODE_DIR out.json [reps=5] [full=1]"""
import sys, os, json, time, math
CODE = os.path.abspath(sys.argv[1]); OUT = sys.argv[2]
KW = dict(a.split('=', 1) for a in sys.argv[3:]); REPS = int(KW.get('reps', 5))
sys.path[:0] = [CODE]
import numpy as np
import edc_lattices as L, edc_glayout as G


def wloop(w):                                    # the loop of LayoutEngine.__init__ that builds W (da65813)
    NW = 1 << w; words = np.arange(NW, dtype=np.int64)
    pc = np.zeros(NW, np.int64)
    for c in range(w):
        pc += (words >> c) & 1
    LOWS = [words[pc == n] for n in range(w+1)]
    comb = np.array([math.comb(w, n) for n in range(w+1)], np.int64); P2 = 2*w+1
    t = time.perf_counter(); W = []
    for n2 in range(P2):
        nlo = n2-pc; ok = (nlo >= 0) & (nlo <= w); c = np.where(ok, comb[np.clip(nlo, 0, w)], 0)
        W.append(np.concatenate([LOWS[n2-pc[h]] | (h << w) for h in range(NW) if ok[h]]) if c.sum() else np.zeros(0, np.int64))
    return time.perf_counter()-t, sum(len(x) for x in W)


cl = L.LatticeCluster('kagome', (2, 2), (-2, 4)); H = cl.heisenberg(1.0); N = cl.N; nup = N//2
res = dict(code=CODE, N=N)
ts = [wloop(12)[0] for _ in range(REPS)]; res['w_loop_seconds'] = ts; res['w_entries'] = wloop(12)[1]
dry = []
for _ in range(REPS):
    t = time.perf_counter(); e = G.LayoutEngine(H, nup, cl, (0.0, 0.0), 'X0', 1, device='cpu', dry=True); dry.append(time.perf_counter()-t)
res['dry_seconds'] = dry; res['p'], res['w'] = e.p, e.w
print(f"W loop min {min(ts)*1e3:.2f} ms median {sorted(ts)[len(ts)//2]*1e3:.2f} ms ({res['w_entries']} entries); "
      f"dry=True min {min(dry)*1e3:.2f} ms median {sorted(dry)[len(dry)//2]*1e3:.2f} ms", flush=True)
if int(KW.get('full', 1)):
    import cupy as cp
    t = time.perf_counter(); e = G.LayoutEngine(H, nup, cl, (0.0, 0.0), 'X0', 1, device='gpu'); cp.cuda.Device().synchronize()
    res['gpu_construct_seconds'] = time.perf_counter()-t; res['dim'] = int(e.dim); res['mode'] = [e.expand, e.fold]
    res['hv_seconds'] = e.time_matvec(reps=REPS)
    t = time.perf_counter(); r = e.ground_energy(tol=1e-9, maxit=4000, rtol=1e-8); cp.cuda.Device().synchronize()
    res['solve_seconds'] = time.perf_counter()-t; res['E'] = float(np.atleast_1d(r[0])[0]); res['its'] = int(r[1])
    print(f"GPU block: dim {e.dim}, mode {e.expand}/{e.fold}, construction {res['gpu_construct_seconds']:.2f} s, "
          f"Hv {res['hv_seconds']*1e3:.2f} ms, solve {res['solve_seconds']:.2f} s ({res['its']} its), E {res['E']:.10f}", flush=True)
json.dump(res, open(OUT, 'w'))
