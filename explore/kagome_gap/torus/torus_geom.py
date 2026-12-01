#!/usr/bin/env python3
"""Kagome gap stage 6 (periodic tori): bond list of the nearest-neighbour kagome lattice on the torus with periodic
vectors T1 = (p, q), T2 = (r, s), in units of the lattice vectors a1, a2 (60 degrees apart, length = two bonds), the
convention of Laeuchli, Sudan, Sorensen 2011: 12 = (2,0),(0,2); 36d = (4,-2),(-2,4); 48 = (4,0),(0,4); 108 = (6,0),(0,6).

    torus_geom.py p,q,r,s out.json [order=rows|fold] [ring=m,n]

Sites: cell (x, y), sublattice 0 at the cell origin, 1 at a1/2, 2 at a2/2.  Up triangle {0, 1, 2} of one cell, down
triangle {0(x, y), 1(x-1, y), 2(x, y-1)}; 2N bonds.
Order of the sites along the chain (for DMRG): the torus lattice gets the basis (A, B) with B = the ring vector (ring=,
default the shortest torus vector, ties: the first found) and A = the shortest vector completing a basis; a site at
alpha A + beta B is sorted by (alpha mod 1, beta mod 1): "rows" = columns in order, "fold" = columns 0, last, 1, ...
(alpha -> the distance to 0 around the circle), which makes every bond short along the chain.
Output: N, vectors, bonds [i, j, 1.0] in chain order, positions, the cell and sublattice of every chain site, the
translation by a1 and by a2 as permutations of the chain sites, checks (every site in 4 bonds; no double bond)."""
import sys, json, itertools
import numpy as np


def torus(T1, T2, order='rows', ring=None):
    (p, q), (r, s) = T1, T2; det = p*s - q*r; D = abs(det); assert D > 0
    def key(x, y):                                                    # canonical label of a cell modulo the torus lattice
        return ((x*s - y*r)*(1 if det > 0 else -1) % D, (p*y - q*x)*(1 if det > 0 else -1) % D)
    cells, seen = [], {}
    for x, y in sorted(itertools.product(range(-2*D, 2*D + 1), repeat=2), key=lambda c: (max(abs(c[0]), abs(c[1])), c[0] < 0, c[1] < 0, c)):   # representatives near the origin
        if len(cells) == D:
            break
        k = key(x, y)
        if k not in seen:
            seen[k] = len(cells); cells.append((x, y))
    cid = lambda x, y: seen[key(x, y)]
    site = lambda x, y, a: 3*cid(x, y) + a
    bonds = set()
    for (x, y) in cells:
        for i, j in ((site(x, y, 0), site(x, y, 1)), (site(x, y, 0), site(x, y, 2)), (site(x, y, 1), site(x, y, 2)),
                     (site(x, y, 0), site(x - 1, y, 1)), (site(x, y, 0), site(x, y - 1, 2)), (site(x - 1, y, 1), site(x, y - 1, 2))):
            assert i != j, 'a bond closes on itself: the torus is too narrow'
            b = (min(i, j), max(i, j)); assert b not in bonds, 'double bond: the torus is too narrow'; bonds.add(b)
    N = 3*D; deg = np.zeros(N, int)
    for i, j in bonds:
        deg[i] += 1; deg[j] += 1
    assert len(bonds) == 2*N and (deg == 4).all()
    g = np.array([[1.0, 0.5], [0.5, 1.0]])                            # metric of (a1, a2), |a| = 1
    length = lambda v: float(np.sqrt(np.array(v) @ g @ np.array(v)))
    vecs = sorted({(m*p + n*r, m*q + n*s) for m in range(-6, 7) for n in range(-6, 7) if (m, n) != (0, 0)}, key=lambda v: (round(length(v), 9), -v[0], -v[1]))
    B = tuple(ring) if ring else vecs[0]
    A = next(v for v in vecs if abs(v[0]*B[1] - v[1]*B[0]) == D)      # completes a basis of the torus lattice
    M = np.array([[A[0], B[0]], [A[1], B[1]]], float); off = [(0.0, 0.0), (0.5, 0.0), (0.0, 0.5)]
    frac = np.array([np.linalg.solve(M, np.array(c, float) + off[a]) % 1.0 for c in cells for a in range(3)]); frac = np.round(frac, 9) % 1.0
    al = frac[:, 0] if order == 'rows' else np.round(np.minimum(frac[:, 0], 1 - frac[:, 0])*2 - 1e-6*(frac[:, 0] > 0.5), 9)
    perm = sorted(range(N), key=lambda i: (al[i], frac[i, 1])); pos = {old: new for new, old in enumerate(perm)}
    tr = lambda dx, dy: [pos[site(cells[o//3][0] + dx, cells[o//3][1] + dy, o % 3)] for o in perm]
    b2 = sorted((min(pos[i], pos[j]), max(pos[i], pos[j])) for i, j in bonds)
    return dict(N=N, T1=list(T1), T2=list(T2), name=f'kagome torus ({p},{q}),({r},{s}), {N} sites', order=order, ring=list(B), across=list(A),
                ring_length=length(B), bonds=[[i, j, 1.0] for i, j in b2], cell=[list(cells[o//3]) for o in perm], sublattice=[o % 3 for o in perm],
                frac=[frac[o].tolist() for o in perm], translate_a1=tr(1, 0), translate_a2=tr(0, 1), max_bond_range=max(j - i for i, j in b2),
                bonds_cut=[sum(1 for i, j in b2 if i <= c < j) for c in range(N - 1)])


if __name__ == '__main__':
    p, q, r, s = map(int, sys.argv[1].split(',')); kw = dict(a.split('=') for a in sys.argv[3:])
    t = torus((p, q), (r, s), kw.get('order', 'rows'), [int(x) for x in kw['ring'].split(',')] if 'ring' in kw else None)
    json.dump(t, open(sys.argv[2], 'w'))
    print(t['name'], 'order', t['order'], 'ring', t['ring'], 'length', round(t['ring_length'], 4), 'across', t['across'], 'longest bond along the chain', t['max_bond_range'], 'most bonds cut', max(t['bonds_cut']))
