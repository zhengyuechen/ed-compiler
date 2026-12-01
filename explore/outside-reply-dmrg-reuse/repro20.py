"""Independent check of the outside package's 20-spin YC8 finding, with the current local CPU engine (read-only use)."""
import sys, json, time
REPO = sys.argv[1]; sys.path.insert(0, REPO)
import numpy as np
import edc_dmrg as ed, edc_dmrg_state as st, edc_dmrg_vector as vec

lat = ed.kagome_cylinder(2, 4); model = ed.Model(lat); N = lat.N; D = 256
print(lat.name, 'N =', N, flush=True)

def whole(eng, H, E0):
    v = vec.to_vector(eng); E, res = vec.measure(v, H); loc = st.energy(eng, 0)[2]
    return dict(err=E-E0, res=res, local=loc, bond=max(eng.bond_sizes()))

def close(eng, tol, n=10, eps=1e-10):
    prev = None; k = 0
    for k in range(1, n+1):
        E = eng.sweep(D, 0.0, tol)
        if prev is not None and abs(E-prev) < eps: break
        prev = E
    return k

def challenge(eng, tol):
    eng.sweep(D, 1e-4, 3e-5); return 1 + close(eng, tol)

out = []
for sz in (0, 1):
    for K in (0, 1, 2):
        nup = N//2 + sz; w, V, H, proj = vec.exact_states(lat, nup, K, k=3); E0 = float(w[0])
        row = dict(sz=sz, K=K, E0=E0, next=float(w[1]-w[0]))
        # A: standard schedule (two warm-ups, nine sweeps), then production-like closings, then the re-expansion check
        t = time.perf_counter(); E, eng, info = ed.ground_state(model, D, nup=nup, K=K, seed=0)
        row['A_std'] = whole(eng, H, E0); close(eng, 1e-6); row['A_closed'] = whole(eng, H, E0)
        challenge(eng, 1e-6); row['A_chal'] = whole(eng, H, E0)
        # B: continuation from D = 64 with the package's short schedule (1e-3, 1e-4, then closings at 1e-8)
        E, eng, info = ed.ground_state(model, 64, nup=nup, K=K, seed=0)
        eng.sweep(D, 1e-3, 3e-5); eng.sweep(D, 1e-4, 3e-5); nb = close(eng, 1e-8); row['B_short'] = whole(eng, H, E0); row['B_closings'] = nb
        challenge(eng, 1e-8); row['B_chal'] = whole(eng, H, E0)
        challenge(eng, 1e-8); row['B_chal2'] = whole(eng, H, E0)
        row['seconds'] = time.perf_counter()-t; out.append(row)
        f = lambda d: f"err {d['err']:+.2e} res {d['res']:.1e} loc {d['local']:.1e} bond {d['bond']}"
        print(f"Sz={sz} K={K} E0={E0:.10f} gap-to-next {row['next']:.4f} ({row['seconds']:.0f} s)")
        for k in ('A_std', 'A_closed', 'A_chal', 'B_short', 'B_chal', 'B_chal2'):
            print('   ', k.ljust(9), f(row[k]), flush=True)
json.dump(out, open(sys.argv[2], 'w'), indent=1)
