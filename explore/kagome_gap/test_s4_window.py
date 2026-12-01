#!/usr/bin/env python3
"""s4_window.py on the CPU engine against the vector on the spins: YC4, four rings, 22 spins.

    test_s4_window.py [ENGINE_DIR]

Singlet (D = 64, truncating); a spin flip of momentum pi on the middle layer; DMRG in the window of layers 2-4; that
state as the start of the window 0-6 (the whole cylinder).  Checked: the energy the window run reports is <H> of the
vector; S_z = 1 and the translation eigenvalue of momentum pi; <S^2> (printed; 2 for a pure triplet); the start energy
of the large window equals the end energy of the small one (the small-window state lies in the larger space); the
energies are ordered  small window >= large window >= exact lowest level of the sector; the tensors outside the window
are unchanged."""
import sys, os, json, subprocess, tempfile
import numpy as np
here = os.path.dirname(os.path.abspath(__file__)); V = sys.argv[1] if len(sys.argv) > 1 else os.path.join(here, '..', '..'); sys.path.insert(0, here)
import cross_k as ck, excite_state as xs
ed, _ = ck._setup(V)
import edc_dmrg_state as st, edc_dmrg_vector as vec

c, Lx, D = 2, 4, 64; lat = ed.kagome_cylinder(Lx, c); model = ed.Model(lat); N = lat.N; d = tempfile.mkdtemp(prefix='edc_window_'); K = 1
Es, es, _ = ed.ground_state(model, D, nup=N//2, K=0, seed=0); st.save_state(es, os.path.join(d, 's.npz')); S0 = ck.State(ed, model, os.path.join(d, 's.npz'))
B, nrm = xs.excite(ed, model, S0, 3, K, 's'); xs.save(B, os.path.join(d, 'x.npz')); codes, H = vec.sector_hamiltonian(lat, N//2+1); proj = vec.momentum_projector(lat, codes, K)
w, Vx, _, _ = vec.exact_states(lat, N//2+1, K, k=2); idx = np.arange(1 << N, dtype=np.int64)


def run(start, wL, wR, name):
    out = os.path.join(d, name + '.json')
    r = subprocess.run([sys.executable, os.path.join(here, 's4_window.py'), V, str(Lx), str(c), str(D), out, start, str(wL), str(wR), 'cls=host', 'ladders=1', 'close=10', f'save={d}', f'name={name}'],
                       capture_output=True, text=True, env=dict(os.environ, PYTHONDONTWRITEBYTECODE='1')); assert r.returncode == 0, r.stdout[-2000:] + r.stderr[-2000:]
    return json.load(open(out))['runs'][0], os.path.join(d, name + '.npz')


def s2(v):
    f = np.zeros(1 << N, complex); f[codes] = v; g = np.zeros_like(f)
    for a in range(N):
        cl = ((idx >> a) & 1) == 0; g[idx[cl] | (1 << a)] += f[cl]
    return 2.0 + float(np.vdot(g, g).real)                             # S^2 = M(M+1) + |S+ psi|^2, M = 1


small, fs = run(os.path.join(d, 'x.npz'), 2, 4, 'small'); large, fl = run(fs, 0, 6, 'large')
for name, r, f in (('window 2-4', small, fs), ('window 0-6', large, fl)):
    X = ck.State(ed, model, f); v = vec.to_vector(X); E, res = vec.measure(v, H); mom = float(np.vdot(v, proj(v)).real)
    print(f'{name}: <H> reported {r["E"]:.10f}, of the vector {E:.10f}; S_z = {r["Sz"]}, weight on momentum {K}: {mom:.12f}; <S^2> = {s2(v):.6f}; '
          f'S_z inside the window {sum(r["layer_sz"][r_] for r_ in range(*((2, 5) if name.endswith("2-4") else (0, 7)))):+.4f}; outside tensors unchanged: {r["outside_unchanged"]}')
    assert abs(E-r['E']) < 1e-9 and abs(mom-1) < 1e-10 and r['Sz'] == 1 and r['outside_unchanged'] and r['outside_drift'] < 1e-12
print(f'start of the large window {large["E_start"]:.10f} = end of the small one {small["E"]:.10f}; small {small["E"]:.8f} >= large {large["E"]:.8f} >= exact {w[0]:.8f}')
assert abs(large['E_start']-small['E']) < 1e-9 and small['E'] >= large['E']-1e-6 and large['E'] >= w[0]-1e-9   # (a sweep at a truncating D may end 1e-8 above its start)
print('s4_window agrees with the vector on the spins')
