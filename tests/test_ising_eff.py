#!/usr/bin/env python3
"""bench/spectra/ising_eff.py: momentum blocks against the full matrix (12 and 18 sites), and first-order levels against the
exact XXZ spectrum of 12 sites at small alpha."""
import os, sys
sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), 'bench', 'spectra'))
import numpy as np, scipy.sparse as sps
import edc.lattice.clusters as L
import ising_eff as ie

for A in ((2, 0, 0, 2), (2, 0, 0, 3)):
    cl = L.LatticeCluster('kagome', (A[0], A[1]), (A[2], A[3])); N = cl.N
    bonds, tris = ie.triangles(cl); trans = ie.translations(cl); moms = ie.momenta(A, trans)
    conf = ie.manifold(N, tris); nup = ie.popcount(conf)
    brute = [c for c in range(2**N) if all(0 < sum((c >> s) & 1 for s in t) < 3 for t in tris)]
    assert list(conf) == brute
    for n_up in sorted(set(nup)):
        sec = ie.Sector(conf[nup == n_up], bonds, trans)
        F = sec.full().toarray(); assert np.abs(F-F.T).max() == 0
        ref = np.linalg.eigvalsh(F)
        got = np.sort(np.concatenate([ie.levels(sec.block(chi), full=10**6)[0] for _, chi in moms]))
        assert len(got) == len(ref) and np.abs(got-ref).max() < 1e-10, (A, n_up, np.abs(got-ref).max())
    print(f'{N} sites: {len(conf)} configurations, momentum blocks reproduce the full spectrum in every S_z sector')

# exact XXZ spectrum of 12 sites at alpha = 0.002 against -N/6 + alpha eps
cl = L.LatticeCluster('kagome', (2, 0), (0, 2)); N = cl.N; alpha = 0.002
bonds, tris = ie.triangles(cl); trans = ie.translations(cl); moms = ie.momenta((2, 0, 0, 2), trans)
conf = ie.manifold(N, tris); nup = ie.popcount(conf)
states = np.array([s for s in range(2**N) if bin(s).count('1') == N//2], np.int64)
pos = {int(s): i for i, s in enumerate(states)}
rows, cols, vals = [], [], []
for a, s in enumerate(states):
    d = 0.0
    for i, j in bonds:
        if ((s >> i) ^ (s >> j)) & 1:
            d -= 0.25; rows.append(pos[int(s) ^ (1 << i) ^ (1 << j)]); cols.append(a); vals.append(0.5*alpha)
        else:
            d += 0.25
    rows.append(a); cols.append(a); vals.append(d)
H = sps.csr_matrix((vals, (rows, cols)), shape=(len(states),)*2).toarray()
w = np.linalg.eigvalsh(H)
sec = ie.Sector(conf[nup == N//2], bonds, trans)
eps = np.sort(np.concatenate([ie.levels(sec.block(chi), full=10**6)[0] for _, chi in moms]))
m = len(eps)
err = np.abs((w[:m]+N/6)/alpha-eps).max()
assert w[m]-w[m-1] > 0.3 and err < 20*alpha, err
print(f'12 sites, S_z = 0, alpha = {alpha}: the lowest {m} exact levels are -N/6 + alpha eps within {err:.1e} alpha (second order)')
print('test_ising_eff: all checks passed')
