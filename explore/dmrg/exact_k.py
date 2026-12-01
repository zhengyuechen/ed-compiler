#!/usr/bin/env python3
"""Exact lowest level of a cylinder in every momentum sector around the ring (reference for ring_dmrg.py).

Product basis at fixed S_z; the translation T around the cylinder is a permutation of that basis; the lowest level with
T = exp(-2 pi i k / Ly) is the lowest eigenvalue of P_k H P_k (P_k the projector), found with Lanczos (ARPACK).
Usage: exact_k.py Lx Ly [J2] [nup]"""
import sys, itertools
import numpy as np, scipy.sparse as sp, scipy.sparse.linalg as sla
from mps_ref import cylinder_bonds


def exact_by_momentum(Lx, Ly, J2=0.0, nup=None, tol=1e-11):
    N = Lx*Ly; nup = N//2 if nup is None else nup
    states = np.array([sum(1 << b for b in c) for c in itertools.combinations(range(N), nup)], dtype=np.int64); states.sort()
    n = len(states); diag = np.zeros(n); rows, cols, vals = [], [], []
    for i, j, J in cylinder_bonds(Lx, Ly, J2=J2):
        bi, bj = (states >> i) & 1, (states >> j) & 1
        diag += J*np.where(bi == bj, 0.25, -0.25)
        sel = np.nonzero(bi != bj)[0]; tgt = np.searchsorted(states, states[sel] ^ ((1 << i) | (1 << j)))
        rows.append(tgt); cols.append(sel); vals.append(np.full(len(sel), 0.5*J))
    H = sp.csr_matrix((np.concatenate(vals), (np.concatenate(rows), np.concatenate(cols))), shape=(n, n)) + sp.diags(diag)
    t = np.zeros(n, dtype=np.int64); ring = (1 << Ly)-1                 # translate every ring by one site
    for x in range(Lx):
        r = (states >> (x*Ly)) & ring
        t |= (((r << 1) | (r >> (Ly-1))) & ring) << (x*Ly)
    perm = np.searchsorted(states, t)                                   # T |s> = |states[perm[s]]>
    out = {}
    for k in range(Ly):
        def proj(v):
            acc = v.astype(complex); w = v
            for s in range(1, Ly):
                u = np.empty_like(w); u[perm] = w; w = u                # w = T^s v
                acc = acc + np.exp(2j*np.pi*k*s/Ly)*w
            return acc/Ly
        rng = np.random.default_rng(k); v0 = proj(rng.standard_normal(n).astype(complex))
        op = sla.LinearOperator((n, n), matvec=lambda v: proj(H @ proj(v)), dtype=complex)
        w = sla.eigsh(op, k=1, which='SA', v0=v0, tol=tol, return_eigenvectors=False)
        out[k] = float(w[0])
    return out


if __name__ == '__main__':
    Lx, Ly = int(sys.argv[1]), int(sys.argv[2]); J2 = float(sys.argv[3]) if len(sys.argv) > 3 else 0.0
    nup = int(sys.argv[4]) if len(sys.argv) > 4 else None
    E = exact_by_momentum(Lx, Ly, J2, nup)
    print(f'cylinder of {Lx} rings x {Ly}' + (f', J2 = {J2}' if J2 else '') + ': lowest level by momentum around the ring')
    for k, e in E.items():
        print(f'  k = {k}: {e:.10f}')
