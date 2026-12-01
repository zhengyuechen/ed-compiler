"""The package's total-spin measurement on states of the CURRENT local engine, against S^2 computed on the full vector."""
import sys, importlib.util
REPO, MOD = sys.argv[1], sys.argv[2]; sys.path.insert(0, REPO)
import numpy as np, scipy.sparse as sp
import edc_dmrg as ed, edc_dmrg_vector as vec
spec = importlib.util.spec_from_file_location('reuse_spin', MOD); rs = importlib.util.module_from_spec(spec); spec.loader.exec_module(rs)

def s2_vector(v, codes, N):
    n = len(codes); w = np.zeros(n, dtype=complex)
    for i in range(N):
        for j in range(i+1, N):
            bi, bj = (codes >> i) & 1, (codes >> j) & 1; w += np.where(bi == bj, 0.25, -0.25)*v
            sel = np.nonzero(bi != bj)[0]; w[np.searchsorted(codes, codes[sel] ^ ((1 << i) | (1 << j)))] += 0.5*v[sel]
    return float(0.75*N + 2*np.vdot(v, w).real/np.vdot(v, v).real)

lat = ed.kagome_cylinder(2, 4); model = ed.Model(lat); N = lat.N
for sz in (0, 1, 2):
    for K in (0, 1, 2):
        nup = N//2+sz; E, eng, info = ed.ground_state(model, 256, nup=nup, K=K, seed=0)
        a = rs.total_spin(eng, nup=nup); v = vec.to_vector(eng); b = s2_vector(v, vec.sector_states(N, nup), N)
        print(f'Sz={sz} K={K} E={E:.8f}  S^2 package {a["S2"]:.8f}  vector {b:.8f}  diff {a["S2"]-b:+.1e}  ({a["seconds"]*1e3:.0f} ms)')
