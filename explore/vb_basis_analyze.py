#!/usr/bin/env python3
"""Analyse a G-invariant valence-bond basis found by vb_invariant_basis.py: how sparse is the Heisenberg Hamiltonian in
it?  For every basis pairing and every nearest-neighbour bond, P_ij |pairing> is either -|pairing> (i, j paired) or
another pairing; expand that pairing in the basis and count terms.  Also the non-crossing (Rumer) basis in site order
for comparison.  Usage: vb_basis_analyze.py <kind|square> <A1x,A1y,A2x,A2y> <basis.npy>"""
import sys, os, itertools, math, json
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import numpy as np
import edc_lattice as el, edc_lattices as L
kind = sys.argv[1]; a = [int(v) for v in sys.argv[2].split(',')]
cl = el.Cluster((a[0], a[1]), (a[2], a[3])) if kind == 'square' else L.LatticeCluster(kind, (a[0], a[1]), (a[2], a[3]))
N = cl.N
basis = [tuple(tuple(int(x) for x in pr) for pr in p) for p in np.load(sys.argv[3])]
states = [s for s in range(1 << N) if bin(s).count('1') == N//2]
sidx = {s: i for i, s in enumerate(states)}

def vb_vector(p):
    v = np.zeros(len(states))
    for bits in itertools.product((0, 1), repeat=len(p)):
        s = 0; sign = 1
        for (x, y), b in zip(p, bits):
            s |= (1 << x) if b == 0 else (1 << y)
            sign = -sign if b else sign
        v[sidx[s]] += sign
    return v

def swap_op(i, j):                      # permutation operator P_ij on the S_z = 0 basis, as an index map
    out = np.empty(len(states), np.int64)
    for k, s in enumerate(states):
        bi, bj = (s >> i) & 1, (s >> j) & 1
        t = s if bi == bj else s ^ ((1 << i) | (1 << j))
        out[k] = sidx[t]
    return out

nn = cl.bonds(1) if hasattr(cl, 'bonds') else sorted({tuple(sorted((s, cl.site(x+dx, y+dy)))) for s, (x, y) in enumerate(cl.coord) for dx, dy in ((1, 0), (0, 1))})

def analyse(name, B):
    V = np.stack([vb_vector(p) for p in B], axis=1)
    assert np.linalg.matrix_rank(V) == len(B)
    Vp = np.linalg.pinv(V)
    per_bond = []; Hm = np.zeros((len(B), len(B)))
    for (i, j) in nn:
        idx = swap_op(i, j)
        W = V[idx, :]                                   # P_ij applied to every basis vector
        C = Vp @ W
        C[np.abs(C) < 1e-9] = 0
        assert np.allclose(V @ C, W, atol=1e-8)
        per_bond.append((C != 0).sum(axis=0))
        Hm += 0.5*C                                     # S_i.S_j = P_ij/2 - 1/4
    per_bond = np.array(per_bond)
    Hm -= 0.25*len(nn)*np.eye(len(B))
    ev = np.sort(np.linalg.eigvals(Hm).real)
    nnz_row = (np.abs(Hm) > 1e-9).sum(axis=0)
    print(json.dumps(dict(basis=name, size=len(B), bonds=len(nn), terms_per_bond_mean=float(per_bond.mean()),
                          terms_per_bond_max=int(per_bond.max()), H_nnz_per_column_mean=float(nnz_row.mean()),
                          H_nnz_per_column_max=int(nnz_row.max()), E0=float(ev[0]),
                          integer_coefficients=bool(np.allclose(C, np.round(C))))), flush=True)

analyse('G-invariant VB basis', basis)
# non-crossing (Rumer) basis in the site order 0..N-1
def noncrossing(sites):
    if not sites:
        yield ()
        return
    a0 = sites[0]
    for k in range(1, len(sites), 2):
        for left in noncrossing(sites[1:k]):
            for right in noncrossing(sites[k+1:]):
                yield ((a0, sites[k]),)+left+right
analyse('non-crossing basis, site order', list(noncrossing(list(range(N)))))
