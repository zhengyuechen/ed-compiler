"""(1) 20 spins: re-expansion check with a decaying ladder.  (2) 32-spin YC8 at truncation-limited D: does the check move
energy / layer S_z of a state from the standard schedule, and does the short continuation end higher?"""
import sys, json, time
REPO = sys.argv[1]; sys.path.insert(0, REPO)
import numpy as np
import edc_dmrg as ed, edc_dmrg_state as st, edc_dmrg_vector as vec

def close(eng, D, tol, n=10, eps=1e-9):
    prev = None
    for k in range(1, n+1):
        E = eng.sweep(D, 0.0, tol)
        if prev is not None and abs(E-prev) < eps: break
        prev = E
    return E, k

if 'small' in sys.argv:
    lat = ed.kagome_cylinder(2, 4); model = ed.Model(lat); N = lat.N; D = 256
    for sz, K in ((0, 2), (1, 0), (1, 1), (1, 2)):
        nup = N//2+sz; w, V, H, proj = vec.exact_states(lat, nup, K, k=2); E0 = float(w[0])
        E, eng, info = ed.ground_state(model, D, nup=nup, K=K, seed=0); a = vec.measure(vec.to_vector(eng), H)
        eng.sweep(D, 1e-4, 3e-5); close(eng, D, 1e-6); b = vec.measure(vec.to_vector(eng), H)
        for al in (1e-4, 1e-5, 1e-6): eng.sweep(D, al, 3e-5)
        close(eng, D, 1e-6); c = vec.measure(vec.to_vector(eng), H)
        E, eng, info = ed.ground_state(model, 64, nup=nup, K=K, seed=0); eng.sweep(D, 1e-3, 3e-5); eng.sweep(D, 1e-4, 3e-5); close(eng, D, 1e-8)
        d = vec.measure(vec.to_vector(eng), H)
        for al in (1e-4, 1e-5, 1e-6): eng.sweep(D, al, 3e-5)
        close(eng, D, 1e-8); e = vec.measure(vec.to_vector(eng), H)
        print(f'Sz={sz} K={K}: standard err {a[0]-E0:+.1e} res {a[1]:.1e} | +check(1e-4) {b[0]-E0:+.1e} res {b[1]:.1e} | +ladder {c[0]-E0:+.1e} res {c[1]:.1e}'
              f' || short continuation {d[0]-E0:+.1e} res {d[1]:.1e} | +ladder {e[0]-E0:+.1e} res {e[1]:.1e}', flush=True)
else:
    lat = ed.kagome_cylinder(3, 4); model = ed.Model(lat); N = lat.N; REF = {0: -14.3968464, 1: -14.2397261}; out = []
    print(lat.name, N, flush=True)
    for D in [int(x) for x in sys.argv[3].split(',')]:
        for sz in (0, 1):
            nup = N//2+sz; t = time.perf_counter()
            E, eng, info = ed.ground_state(model, D, nup=nup, K=0, seed=0); t1 = time.perf_counter()-t
            E1, k1 = close(eng, D, 1e-6); m1 = np.array(st.layer_sz(eng)); t2 = time.perf_counter()-t
            row = dict(D=D, sz=sz, E_std=E, E_closed=E1, closings=k1, t_std=t1, checks=[])
            for rep in range(2):                                       # the check twice: its own scatter
                eng.sweep(D, 1e-4, 3e-5); E2, k2 = close(eng, D, 1e-6); m2 = np.array(st.layer_sz(eng))
                row['checks'].append(dict(E=E2, dE=E2-E1, dm=float(abs(m2-m1).max()), closings=k2))
            for al in (1e-4, 1e-5, 1e-6): eng.sweep(D, al, 3e-5)
            E3, k3 = close(eng, D, 1e-6); m3 = np.array(st.layer_sz(eng)); row['ladder'] = dict(E=E3, dE=E3-E1, dm=float(abs(m3-m1).max()))
            # short continuation from D/4 (package's reuse arm), then the check
            E, e2, info = ed.ground_state(model, D//4, nup=nup, K=0, seed=0); e2.sweep(D, 1e-3, 3e-5); e2.sweep(D, 1e-4, 3e-5); E4, k4 = close(e2, D, 1e-6)
            m4 = np.array(st.layer_sz(e2)); e2.sweep(D, 1e-4, 3e-5); E5, k5 = close(e2, D, 1e-6); m5 = np.array(st.layer_sz(e2))
            row['short'] = dict(E=E4, above_std=E4-E1, dm_vs_std=float(abs(m4-m1).max()), closings=k4, E_after_check=E5, dE_check=E5-E4, dm_check=float(abs(m5-m4).max()))
            row['seconds'] = time.perf_counter()-t; out.append(row)
            print(f"D={D} Sz={sz}: standard+closings E={E1:.9f} (ED {REF[sz]}, above by {E1-REF[sz]:.2e}; {k1} closings; {t1:.0f} s standard)\n"
                  f"   check x2: dE {row['checks'][0]['dE']:+.1e}, {row['checks'][1]['dE']:+.1e}; max d<Sz layer> {row['checks'][0]['dm']:.1e}, {row['checks'][1]['dm']:.1e}; ladder dE {row['ladder']['dE']:+.1e} dm {row['ladder']['dm']:.1e}\n"
                  f"   short continuation from D/4: above standard by {E4-E1:+.2e}, d<Sz> {row['short']['dm_vs_std']:.1e}; its check: dE {E5-E4:+.1e}, dm {row['short']['dm_check']:.1e}  [{row['seconds']:.0f} s]", flush=True)
    json.dump(out, open(sys.argv[2], 'w'), indent=1)
