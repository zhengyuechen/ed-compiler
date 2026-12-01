#!/usr/bin/env python3
"""Kagome gap stage 6 (periodic tori): what each torus of the size table is, so that the table can be checked.

    torus_check.py out.md [engine_dir]

For every torus (periodic vectors T1, T2 in units of a1, a2; a1.a2 = 1/2): lengths and angle of the periods; the point
operations of the kagome plane (twelve, about a hexagon centre: rotations by 60 degrees, six mirrors) that map the
torus lattice onto itself, hence the order of the space group N_cells x point group; the number of automorphisms of the
bond graph (it can exceed the space group: 27 sites); the shortest loop of bonds that winds around the torus; the
allowed momenta (k.T1, k.T2 multiples of 2 pi): how many, whether Gamma, the three M points and the two K points are
among them, and the number of classes under the retained rotations.  Equivalences checked: two pairs of period vectors
describe the same torus if one lattice is the image of the other under one of the twelve operations.
With engine_dir (the ed-compiler checkout): the bond graph of edc_lattices.LatticeCluster('kagome', (2,2), (-2,4)), the
cluster on which our own ED gave -15.781555119, is compared with the 36d graph used here (graph isomorphism)."""
import sys, itertools, math
from fractions import Fraction as F
import numpy as np, networkx as nx
from torus_geom import torus

ROT = np.array([[0, -1], [1, 1]])                                     # 60 degrees: a1 -> a2, a2 -> a2 - a1, on coordinates (x, y)
MIR = np.array([[0, 1], [1, 0]])                                      # a1 <-> a2
OPS = [(f'C6^{k}', np.linalg.matrix_power(ROT, k)) for k in range(6)] + [(f'mirror {k}', np.linalg.matrix_power(ROT, k) @ MIR) for k in range(6)]
G = np.array([[1.0, 0.5], [0.5, 1.0]])


def inlat(v, T1, T2):
    det = T1[0]*T2[1] - T1[1]*T2[0]; return (v[0]*T2[1] - v[1]*T2[0]) % det == 0 and (T1[0]*v[1] - T1[1]*v[0]) % det == 0


def same_torus(A, B):
    return [n for n, g in OPS if all(inlat(tuple(g @ np.array(t)), *B) for t in A)] if abs(A[0][0]*A[1][1] - A[0][1]*A[1][0]) == abs(B[0][0]*B[1][1] - B[0][1]*B[1][0]) else []


def winding_loop(T1, T2):                                             # shortest closed walk on bonds from a site to one of its periodic images
    return min(_loop(T1, T2, a) for a in range(3))                     # the three sublattices lie on different lines


def _loop(T1, T2, a0):
    start = (0, 0, a0); dist = {start: 0}; frontier = [start]; targets = {(m*T1[0] + n*T2[0], m*T1[1] + n*T2[1], a0) for m in range(-2, 3) for n in range(-2, 3) if (m, n) != (0, 0)}
    def nb(x, y, a):
        if a == 0: return [(x, y, 1), (x, y, 2), (x - 1, y, 1), (x, y - 1, 2)]
        if a == 1: return [(x, y, 0), (x, y, 2), (x + 1, y, 0), (x + 1, y - 1, 2)]
        return [(x, y, 0), (x, y, 1), (x, y + 1, 0), (x - 1, y + 1, 1)]
    for d in range(1, 40):
        new = []
        for s in frontier:
            for t in nb(*s):
                if t not in dist:
                    dist[t] = d; new.append(t)
        if any(t in dist for t in targets): return d
        frontier = new


def describe(name, T1, T2, count_aut=True):
    t = torus(T1, T2); N = t['N']; D = N//3; ops = [n for n, g in OPS if inlat(tuple(g @ np.array(T1)), T1, T2) and inlat(tuple(g @ np.array(T2)), T1, T2)]
    rots = [n for n in ops if n.startswith('C6')]; mir = len(ops) - len(rots)
    pg = {(6, 6): 'D6', (6, 0): 'C6', (3, 3): 'D3', (3, 0): 'C3', (2, 2): 'D2', (2, 0): 'C2', (1, 1): 'one mirror', (1, 0): 'none'}[(len(rots), mir)]
    l1, l2 = (math.sqrt(np.array(T) @ G @ np.array(T)) for T in (T1, T2)); ang = math.degrees(math.acos((np.array(T1) @ G @ np.array(T2))/(l1*l2)))
    gr = nx.Graph(); gr.add_edges_from((i, j) for i, j, _ in t['bonds'])
    aut = sum(1 for _ in nx.algorithms.isomorphism.GraphMatcher(gr, gr).isomorphisms_iter()) if count_aut else None
    det = T1[0]*T2[1] - T1[1]*T2[0]; ks = set()                       # k = (kappa1, kappa2): k.a_j = 2 pi kappa_j; allowed if kappa.T1, kappa.T2 integers
    for n1, n2 in itertools.product(range(abs(det)), repeat=2):
        ks.add(((F(n1*T2[1] - n2*T1[1], det)) % 1, (F(-n1*T2[0] + n2*T1[0], det)) % 1))
    assert len(ks) == D
    Mp = [k for k in [(F(1, 2), F(0)), (F(0), F(1, 2)), (F(1, 2), F(1, 2))] if k in ks]; Kp = [k for k in [(F(2, 3), F(1, 3)), (F(1, 3), F(2, 3))] if k in ks]
    rk = lambda k, g: tuple((np.array(k, dtype=object) @ np.array(np.round(np.linalg.inv(g)).astype(int), dtype=object)) % 1)   # (g k).a = k.(g^-1 a)
    left = set(ks); classes = 0
    while left:
        k = next(iter(left)); orb = {k}
        for n, g in OPS:
            if n in rots: orb.add(tuple(F(x) % 1 for x in rk(k, g)))
        left -= orb; classes += 1
    return dict(name=name, N=N, T1=T1, T2=T2, l1=l1, l2=l2, angle=ang, point_ops=ops, point_group=pg, space_group=D*len(ops), automorphisms=aut, loop=winding_loop(T1, T2),
                nk=D, M=len(Mp), K=len(Kp), classes=classes, graph=gr)


if __name__ == '__main__':
    out = sys.argv[1]
    fam = [('12', (2, 0), (0, 2)), ('18b', (2, -2), (-2, -1)), ('27b', (3, 0), (0, 3)), ('36d', (4, -2), (-2, 4)), ('48', (4, 0), (0, 4)), ('84', (2, 4), (-4, 6)), ('108', (6, 0), (0, 6))]
    rows = [describe(*f, count_aut=f[0] != '108') for f in fam]
    L = ['| name | N | T1, T2 | lengths | angle (degrees) | point operations kept | point group | space group order | bond-graph automorphisms | shortest winding loop (bonds) | momenta | Gamma | M points | K points | classes under the kept rotations |', '|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|']
    for r in rows:
        L.append(f'| {r["name"]} | {r["N"]} | {r["T1"]}, {r["T2"]} | {r["l1"]:.4f}, {r["l2"]:.4f} | {r["angle"]:.1f} | {len(r["point_ops"])} of 12 | {r["point_group"]} | {r["space_group"]} | {r["automorphisms"] if r["automorphisms"] is not None else "not counted"} | {r["loop"]} | {r["nk"]} | yes | {r["M"]} of 3 | {r["K"]} of 2 | {r["classes"]} |')
    L += ['', 'Equivalences (one lattice is the image of the other under a point operation of the kagome plane):']
    for a, A, b, B in [('18: (2,0),(0,3) (our full-spectrum ED of 11-22)', ((2, 0), (0, 3)), '18b (2,-2),(-2,-1)', ((2, -2), (-2, -1))), ('18a (2,-1),(0,3)', ((2, -1), (0, 3)), '18b', ((2, -2), (-2, -1))),
                       ('36: (2,2),(-2,4) (our ED engine)', ((2, 2), (-2, 4)), '36d (4,-2),(-2,4)', ((4, -2), (-2, 4))), ('36: (4,0),(0,3) (our 4x3 torus)', ((4, 0), (0, 3)), '36c (3,0),(-1,4)', ((3, 0), (-1, 4))),
                       ('84: (2,4),(-4,6)', ((2, 4), (-4, 6)), '84 mirror image (4,2),(6,-4)', ((4, 2), (6, -4))), ('48 (4,0),(0,4)', ((4, 0), (0, 4)), '(4,0),(-2,4) (a YC8 stacking closed after four rings)', ((4, 0), (-2, 4)))]:
        ops = same_torus(A, B); L.append(f'- {a} and {b}: ' + (f'the same torus (by {ops[0]}' + (', identical lattices' if 'C6^0' in ops else '') + ')' if ops else 'different tori'))
    if len(sys.argv) > 2:
        sys.path.insert(0, sys.argv[2])
        try:
            import edc_lattices as el
            cl = el.LatticeCluster('kagome', (2, 2), (-2, 4)); g2 = nx.Graph(); g2.add_edges_from((int(b[0]), int(b[1])) for b in cl.bonds(1))
            g1 = next(r['graph'] for r in rows if r['name'] == '36d')
            L += ['', f'Bond graph of edc_lattices.LatticeCluster("kagome", (2,2), (-2,4)) ({g2.number_of_nodes()} sites, {g2.number_of_edges()} bonds) isomorphic to the 36d graph of torus_geom.py: {nx.is_isomorphic(g1, g2)}']
        except Exception as e:
            L += ['', f'engine cluster not compared: {type(e).__name__}: {e}']
    open(out, 'w').write('\n'.join(L) + '\n'); print('\n'.join(L))
