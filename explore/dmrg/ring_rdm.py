#!/usr/bin/env python3
"""Two more counts from the exact ground state of a small cylinder.
(a) Snake cuts against ring cuts.  A snake MPS has a bond after every site; the bond after a whole ring is the clean cut
    between two rings, the bonds in between cut through a ring.  Entropy S and number of Schmidt states above 1e-6 and
    1e-8 for the cut after the first n sites (sites numbered ring by ring).  A ring-supersite MPS only has the clean cuts.
(b) How many states of one ring matter?  Spectrum of the reduced density matrix of an interior ring: number of ring
    states with weight above 1e-4, 1e-6, 1e-8 out of 2^L (the local dimension an optimised ring basis would need).
Usage: ring_rdm.py Lx Ly [J2] [square|triangular]"""
import sys, itertools, math
import numpy as np, scipy.sparse as sp, scipy.sparse.linalg as sla

Lx, Ly = int(sys.argv[1]), int(sys.argv[2]); J2 = float(sys.argv[3]) if len(sys.argv) > 3 else 0.0
kind = sys.argv[4] if len(sys.argv) > 4 else 'square'
N = Lx*Ly; site = lambda x, y: x*Ly + (y % Ly)
bonds = []
for x in range(Lx):
    for y in range(Ly):
        bonds.append((site(x, y), site(x, y+1), 1.0))
        if x+1 < Lx:
            bonds.append((site(x, y), site(x+1, y), 1.0))
            if kind == 'triangular':
                bonds.append((site(x, y), site(x+1, y+1), 1.0))
            elif J2:
                bonds.append((site(x, y), site(x+1, y+1), J2)); bonds.append((site(x, y), site(x+1, y-1), J2))
nup = N//2
states = np.array([sum(1 << b for b in c) for c in itertools.combinations(range(N), nup)], dtype=np.int64); states.sort()
n = len(states); diag = np.zeros(n); rows, cols, vals = [], [], []
for i, j, J in bonds:
    bi, bj = (states >> i) & 1, (states >> j) & 1
    diag += J*np.where(bi == bj, 0.25, -0.25)
    sel = np.nonzero(bi != bj)[0]; tgt = np.searchsorted(states, states[sel] ^ ((1 << i) | (1 << j)))
    rows.append(tgt); cols.append(sel); vals.append(np.full(len(sel), 0.5*J))
H = sp.csr_matrix((np.concatenate(vals), (np.concatenate(rows), np.concatenate(cols))), shape=(n, n)) + sp.diags(diag)
E, V = sla.eigsh(H, k=1, which='SA', tol=1e-12)
full = np.zeros(1 << N); full[states] = V[:, 0]
print(f'{kind} cylinder {Lx} rings x {Ly} around, J2 = {J2}: E0 = {E[0]:.8f}')
print('(a) cut after n sites:  n | entropy | Schmidt states above 1e-6 | above 1e-8')
for cut in range(Ly, N-Ly+1):
    M = full.reshape(1 << (N-cut), 1 << cut)
    s = np.linalg.svd(M if cut <= N//2 else M.T, compute_uv=False)**2; s = s[s > 1e-16]
    print(f'    {cut:3d}{" (ring cut)" if cut % Ly == 0 else "           "} | {-np.sum(s*np.log(s)):.4f} | {int(np.sum(s > 1e-6)):5d} | {int(np.sum(s > 1e-8)):5d}')
x0 = Lx//2-1
A = full.reshape(1 << (N-(x0+1)*Ly), 1 << Ly, 1 << (x0*Ly))             # (rings above, the ring, rings below)
R = np.einsum('aib,ajb->ij', A, A, optimize=True); w = np.linalg.eigvalsh(R)[::-1]; w = w[w > 1e-16]
print(f'(b) ring {x0} of {Lx}: {1 << Ly} ring states; entropy {-np.sum(w*np.log(w)):.4f}; with weight above 1e-4: {int(np.sum(w > 1e-4))}, 1e-6: {int(np.sum(w > 1e-6))}, 1e-8: {int(np.sum(w > 1e-8))}')
