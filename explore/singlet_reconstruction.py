#!/usr/bin/env python3
"""Experiment 2 for route A (SU(2)): store a singlet only on a subset I of S_z = 0 product states (|I| = dim of the
S = 0 space) and recover every other component from S^+ psi = 0.  How many stored components does one recovered
component depend on?  I = ballot (Dyck) sequences in a given site order.  Dense linear algebra, small N only."""
import itertools, sys
import numpy as np

def states(N):
    return [s for s in range(1 << N) if bin(s).count('1') == N//2]

def ballot(s, N, order):
    h = 0
    for i in order:                          # up = +1, down = -1 along the order; ballot: prefix sums never negative
        h += 1 if (s >> i) & 1 else -1
        if h < 0:
            return False
    return True

def singlet_basis(N):
    st = states(N); idx = {s: i for i, s in enumerate(st)}
    st1 = [s for s in range(1 << N) if bin(s).count('1') == N//2+1]
    Sp = np.zeros((len(st1), len(st)))          # S^+ : S_z=0 -> S_z=1
    i1 = {s: i for i, s in enumerate(st1)}
    for j, s in enumerate(st):
        for b in range(N):
            if not (s >> b) & 1:
                Sp[i1[s | (1 << b)], j] = 1.0
    _, sv, vt = np.linalg.svd(Sp)
    null = vt[np.sum(sv > 1e-10):].T             # orthonormal basis of ker S^+ = singlets
    return st, null

for N in (8, 10, 12, 14):
    st, B = singlet_basis(N)
    order = list(range(N))
    I = [i for i, s in enumerate(st) if ballot(s, N, order)]
    rest = [i for i in range(len(st)) if i not in set(I)]
    BI = B[I]
    assert len(I) == B.shape[1] and np.linalg.matrix_rank(BI) == len(I)
    R = B[rest] @ np.linalg.inv(BI)              # psi_rest = R psi_I
    nnz = (np.abs(R) > 1e-9).sum(axis=1)
    print(f'N={N:2d}: S_z=0 dim {len(st):5d}, singlet dim {len(I):4d}; recovering one non-ballot component needs '
          f'{nnz.mean():.1f} stored components on average (max {nnz.max()}, of {len(I)})', flush=True)
