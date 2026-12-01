#!/usr/bin/env python3
"""Zero-temperature NLCE of the ground-state energy per site, kagome Heisenberg, triangle expansion: each cluster needs
only its lowest level (Lanczos), so clusters far beyond full diagonalisation can enter.  A look at whether the series
settles (the infinite-lattice value from DMRG is about -0.4386).
Usage: nlce_t0.py NMAX [out.json]"""
import sys, time, json, itertools
import numpy as np, scipy.sparse as sp, scipy.sparse.linalg as sla
from nlce_kagome import classify, cluster_bonds, coefficients


def ground_energy(N, bonds):
    nup = (N+1)//2
    st = np.array([sum(1 << b for b in c) for c in itertools.combinations(range(N), nup)], np.int64); st.sort(); D = len(st)
    diag = np.zeros(D); rows, cols = [], []
    for i, j in bonds:
        bi, bj = (st >> i) & 1, (st >> j) & 1
        diag += np.where(bi == bj, 0.25, -0.25)
        sel = np.nonzero(bi != bj)[0]; rows.append(np.searchsorted(st, st[sel] ^ ((1 << i) | (1 << j)))); cols.append(sel)
    r = np.concatenate(rows); c = np.concatenate(cols)
    H = sp.csr_matrix((np.full(len(r), 0.5), (r, c)), shape=(D, D)) + sp.diags(diag)
    if D <= 400:
        return float(np.linalg.eigvalsh(H.toarray())[0]), D
    return float(sla.eigsh(H, k=1, which='SA', tol=1e-12)[0][0]), D


if __name__ == '__main__':
    nmax = int(sys.argv[1]); classes = classify(nmax); t0 = time.perf_counter(); E = []
    for ci, c in enumerate(classes):
        N, bonds = cluster_bonds(c['rep']); e, D = ground_energy(N, bonds); E.append(e)
    print(f'{len(classes)} ground states in {time.perf_counter()-t0:.0f} s')
    W = [None]*len(classes); part = np.zeros(nmax+1)
    for ci, c in enumerate(classes):
        W[ci] = E[ci] - sum(m*W[s] for s, m in c['sub'].items())          # the single site has energy 0
        part[c['n']] += (c['fixed']/3.0)*W[ci]
    sums = np.cumsum(part); M, cs = coefficients(classes, nmax)
    for n in range(1, nmax+1):
        cl = [c for c in classes if c['n'] == n]
        print(f'order {n:2d}: {len(cl):4d} classes, up to {max(c["sites"] for c in cl)} sites; increment {part[n]:+.6f}; E0/N = {sums[n]:+.6f}; '
              f'amplification (root of the sum of squared coefficients) {np.sqrt((M[n]**2).sum()):.3g}')
    if len(sys.argv) > 2:
        json.dump(dict(orders=list(range(nmax+1)), E0_per_site=sums.tolist(), increments=part.tolist(),
                       classes=[dict(n=c['n'], sites=c['sites'], fixed=c['fixed'], E0=E[i]) for i, c in enumerate(classes)]), open(sys.argv[2], 'w'))
