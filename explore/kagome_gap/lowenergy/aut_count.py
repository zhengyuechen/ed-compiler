#!/usr/bin/env python3
"""Space group (translations x lattice point operations) against the full automorphism group of the nearest-neighbour bond graph
for kagome tori: group orders, number of site orbits, and the automorphisms that are not lattice symmetries.  No diagonalisation.
    python aut_count.py NAME=A1x,A1y,A2x,A2y [...] out.json"""
import sys, os, json, time
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, os.path.join(HERE, '..', '..', '..'))
import numpy as np
import edc_lattices as L_


def space_group(cl):
    N = cl.N; T = []
    for j in range(cl.m):
        for i in range(cl.n1):
            p = np.arange(N)
            for _ in range(j): p = np.asarray(cl.ty)[p]
            for _ in range(i): p = np.asarray(cl.tx)[p]
            T.append(p)
    P = {'E': np.arange(N)}
    for name in cl.point_ops():
        try:
            P[name] = np.asarray(cl.point_perm(name))
        except ValueError:
            pass
    G = {tuple(t[p]) for p in P.values() for t in T}
    return [np.array(g) for g in G], len(T), sorted(P)


def automorphisms(N, bonds):
    adj = [set() for _ in range(N)]
    for a, b in bonds:
        adj[a].add(b); adj[b].add(a)
    order = [0]; seen = {0}
    for u in order:
        for w in sorted(adj[u]):
            if w not in seen: seen.add(w); order.append(w)
    found = []; f = {}; used = set()

    def ok(v, img):
        return all((u in adj[v]) == (fu in adj[img]) for u, fu in f.items())

    def rec(k):
        if k == N:
            found.append(np.array([f[i] for i in range(N)])); return
        v = order[k]
        cands = range(N) if k == 0 else {w for u in adj[v] if u in f for w in adj[f[u]]}
        for img in sorted(cands):
            if img not in used and ok(v, img):
                f[v] = img; used.add(img); rec(k + 1); del f[v]; used.discard(img)
    rec(0)
    return found


rows = []
for arg in sys.argv[1:-1]:
    name, v = arg.split('='); v = [int(x) for x in v.split(',')]; t0 = time.time()
    cl = L_.LatticeCluster('kagome', (v[0], v[1]), (v[2], v[3])); bonds = sorted(cl.bonds(1))
    assert len(bonds) == 2*cl.N, (name, len(bonds))
    G, nt, pops = space_group(cl); A = automorphisms(cl.N, bonds); gs = {tuple(g) for g in G}
    orb = lambda grp: len({frozenset(int(g[i]) for g in grp) for i in range(cl.N)})
    row = dict(name=name, A1=v[:2], A2=v[2:], N=cl.N, translations=nt, point_ops=pops, space_group=len(G), automorphisms=len(A),
               hidden=sum(tuple(a) not in gs for a in A), site_orbits_space=orb(G), site_orbits_aut=orb(A), seconds=round(time.time()-t0, 2))
    rows.append(row); print(json.dumps(row), flush=True)
json.dump(rows, open(sys.argv[-1], 'w'), indent=1)
