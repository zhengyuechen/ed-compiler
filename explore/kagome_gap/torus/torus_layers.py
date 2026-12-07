#!/usr/bin/env python3
"""Kagome gap stage 6: a kagome torus as an edc.dmrg.layer.Lattice (layers closed under the translation along a1), so that the
layer DMRG of ed-compiler runs on it with the labels (S_z, momentum along a1).

    kagome_torus(c, L, t=0, order='fold') -> edc.dmrg.layer.Lattice

Torus: periodic vectors (c, 0) and (t, L) in units of a1, a2 (60 degrees apart).  Rows y = 0 ... L-1; row y holds a ring
(sublattices 0, 1 of the cells (x, y): 2c spins, a chain along a1) and a single layer (sublattice 2: c spins).  The
cylinder of these 2L layers closes on itself: row L is row 0 shifted by -t cells.  Position of a spin inside its layer =
its real-space coordinate along a1 (x + y/2, + 1/2 for sublattice 1, + 1/4 for sublattice 2), so the translation is +1
and one reflection y -> 1/2 - y serves every layer (if the torus has that mirror; the Lattice checks it: the closing
bonds shift positions by L/2 + t, so the mirror exists when 2 (L/2 + t) is a multiple of c).
Order of the layers along the chain: 'cylinder' = R0 S0 R1 S1 ... (the closing bonds then span the whole chain, not
allowed by the Lattice), 'fold' = 0, 2L-1, 1, 2L-2, 2, ...: every bond within a layer, to the next or to the one after.
Examples: 12 sites (2,0),(0,2) = kagome_torus(2, 2); 48 sites (4,0),(0,4) = kagome_torus(4, 4)."""
import os, sys
from fractions import Fraction as Fr


def kagome_torus(c, L, t=0, order='fold', J=1.0, ed=None):
    if ed is None:
        import edc.dmrg.layer as ed
    n = 2*L; half = Fr(1, 2)
    pos = {}                                                           # (cell x mod c, row y, sublattice) -> (cylinder layer, position)
    for y in range(L):
        for x in range(c):
            pos[(x, y, 0)] = (2*y, (Fr(x) + Fr(y, 2)) % c); pos[(x, y, 1)] = (2*y, (Fr(x) + half + Fr(y, 2)) % c); pos[(x, y, 2)] = (2*y + 1, (Fr(x) + Fr(y, 2) + Fr(1, 4)) % c)

    # (x, y) and (x - t, y - L) are the same cell: shifting a cell by -(t, L) does not change it, so (x, y + kL) ~ (x - k t, y).
    def site(x, y, a):
        k, y0 = divmod(y, L); return pos[((x - k*t) % c, y0, a)]
    bonds = set()
    for y in range(L):
        for x in range(c):
            for u, v in (((x, y, 0), (x, y, 1)), ((x, y, 0), (x, y, 2)), ((x, y, 1), (x, y, 2)),
                         ((x, y, 0), (x - 1, y, 1)), ((x, y, 0), (x, y - 1, 2)), ((x - 1, y, 1), (x, y - 1, 2))):
                a, b = site(*u), site(*v); assert a != b; bonds.add(tuple(sorted((a, b))))
    assert len(bonds) == 6*c*L, 'double bonds: torus too narrow'
    rank = list(range(n)) if order == 'cylinder' else [v for k in range(L) for v in (k, n - 1 - k)]   # chain position -> cylinder layer
    where = {lay: i for i, lay in enumerate(rank)}
    layers = []
    for i, lay in enumerate(rank):
        layers.append(sorted({p for (l, p) in pos.values() if l == lay}))
    index = [{p: j for j, p in enumerate(ys)} for ys in layers]
    out = []
    for (la, pa), (lb, pb) in bonds:
        ia, ib = where[la], where[lb]
        if ia > ib:
            ia, ib, pa, pb = ib, ia, pb, pa
        out.append((ia, index[ia][pa], ib, index[ib][pb], J))
    name = f'kagome torus ({c},0),({t},{L}), {3*c*L} sites, layers in {order} order'
    return ed.Lattice(c, layers, out, Fr(1, 2), name)                  # reflection y -> 1/2 - y maps rings and single layers onto themselves


if __name__ == '__main__':
    sys.path.insert(0, sys.argv[1] if len(sys.argv) > 1 else os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', '..', '..'))
    import edc.dmrg.layer as ed, numpy as np, networkx as nx
    from torus_geom import torus
    for c, L, t, T1, T2 in ((2, 2, 0, (2, 0), (0, 2)), (4, 4, 0, (4, 0), (0, 4)), (4, 4, -2, (4, 0), (-2, 4)), (4, 2, 0, (4, 0), (0, 2)), (4, 3, 0, (4, 0), (0, 3))):
        try:
            lat = kagome_torus(c, L, t, ed=ed)
        except AssertionError as e:
            print(f'({c},0),({t},{L}): not accepted by edc_dmrg.Lattice: {e} (closing shift L/2 + t = {Fr(L, 2) + t} is not its own negative modulo {c}: no mirror y -> 1/2 - y)'); continue
        g1 = nx.Graph(); g1.add_edges_from((i, j) for i, j, _ in lat.global_bonds())
        ref = torus(T1, T2); g2 = nx.Graph(); g2.add_edges_from((i, j) for i, j, _ in ref['bonds'])
        span = max(lb - la for la in range(len(lat.layers)) for lb in range(len(lat.layers)) if (lb == la + 1 and lat.inter[la]) or (lb == la + 2 and la < len(lat.far) and lat.far[la]))
        print(lat.name, '| layers', [len(y) for y in lat.layers], '| same bond graph as torus_geom', nx.is_isomorphic(g1, g2), '| layers spanned by a bond at most', span, flush=True)
