#!/usr/bin/env python3
"""Route A, check 6: degree-k local rules.  A pairing is k-standard (for bond weights w) if for every choice of up to k
of its bonds, the sub-pairing on their end points is not in the span of strictly lighter pairings of those end points
(k = 2: no strictly heaviest pair of bonds).  Count k-standard pairings for k = 2, 3, 4 against the Catalan number,
for generic random weights and for generic translation-invariant weights on torus clusters; rank of the span.
Usage: three_bond_rule.py"""
import sys, os, itertools, math, json
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import numpy as np
import edc_lattice as el, edc_lattices as L

def pairings(sites):
    if not sites:
        yield ()
        return
    a0 = sites[0]
    for k in range(1, len(sites)):
        for rest in pairings(sites[1:k]+sites[k+1:]):
            yield ((a0, sites[k]),)+rest

_vec_cache = {}
def local_vectors(m):
    """Vectors of all pairings of 2m points (labelled 0..2m-1) in the S_z = 0 space; cached."""
    if m not in _vec_cache:
        n = 2*m
        states = [s for s in range(1 << n) if bin(s).count('1') == m]
        sidx = {s: i for i, s in enumerate(states)}
        ps = list(pairings(list(range(n))))
        V = np.zeros((len(states), len(ps)))
        for c, p in enumerate(ps):
            for bits in itertools.product((0, 1), repeat=m):
                s = 0; sign = 1
                for (x, y), b in zip(p, bits):
                    s |= (1 << x) if b == 0 else (1 << y)
                    sign = -sign if b else sign
                V[sidx[s], c] += sign
        _vec_cache[m] = (ps, V)
    return _vec_cache[m]

def standard_local(points, Wt, EPS=1e-10):
    """Set of pairings of `points` (as frozensets of sorted pairs) that are not in the span of strictly lighter ones."""
    m = len(points)//2
    ps, V = local_vectors(m)
    w = np.array([sum(Wt[points[x], points[y]] for x, y in p) for p in ps])
    order = np.argsort(w)
    keep = set(); Q = np.zeros((V.shape[0], 0)); i = 0
    while i < len(order):
        j = i
        while j < len(order) and w[order[j]] < w[order[i]]+EPS:
            j += 1
        tier = order[i:j]                                   # pairings of equal weight
        Vt = V[:, tier]/np.linalg.norm(V[:, tier], axis=0)
        R = Vt-Q @ (Q.T @ Vt)
        for c, t in enumerate(tier):
            if np.linalg.norm(R[:, c]) > 1e-8:               # not in the span of strictly lighter pairings
                keep.add(frozenset((points[x], points[y]) if points[x] < points[y] else (points[y], points[x]) for x, y in ps[t]))
        u, sv, _ = np.linalg.svd(R, full_matrices=False)
        Q = np.concatenate([Q, u[:, sv > 1e-8]], axis=1)
        i = j
    return keep

def count_k_standard(N, Wt, kmax):
    cache = {}
    def ok(sub):                                            # sub: tuple of bonds
        pts = tuple(sorted(x for pr in sub for x in pr))
        if pts not in cache:
            cache[pts] = standard_local(pts, Wt)
        return frozenset(sub) in cache[pts]
    out = []
    def rec(sites, chosen):
        if not sites:
            out.append(tuple(chosen)); return
        a0 = sites[0]
        for k in range(1, len(sites)):
            pr = (a0, sites[k]); good = True
            for r in range(1, kmax):
                for others in itertools.combinations(chosen, r):
                    if not ok(others+(pr,)):
                        good = False; break
                if not good:
                    break
            if good:
                chosen.append(pr); rec(sites[1:k]+sites[k+1:], chosen); chosen.pop()
    rec(list(range(N)), [])
    return out

def rank_of(N, F):
    ps, V = local_vectors(N//2)
    idx = {frozenset(p): c for c, p in enumerate(ps)}
    cols = [idx[frozenset(p)] for p in F]
    return int(np.linalg.matrix_rank(V[:, cols], tol=1e-8))

cat = lambda N: math.comb(N, N//2)//(N//2+1)
rng = np.random.default_rng(2)
print('(a) generic random weights: number of k-standard pairings')
for N in (8, 10, 12):
    for trial in range(3):
        W = rng.random((N, N)); W = W+W.T
        c = [len(count_k_standard(N, W, k)) for k in (2, 3, 4)]
        print(f'  N={N:2d} trial {trial}: k=2 {c[0]:4d}  k=3 {c[1]:4d}  k=4 {c[2]:4d}   Catalan {cat(N)}', flush=True)
print('(b) generic translation-invariant weights')
for name, cl in [('square 4x3', el.Cluster((4, 0), (0, 3))), ('kagome 12', L.LatticeCluster('kagome', (2, 0), (0, 2))),
                 ('triangular 12', L.LatticeCluster('triangular', (2, 2), (-2, 4)))]:
    N = cl.N
    def compose(p, q):
        return [p[i] for i in q]
    T = []
    for j in range(cl.m):
        for i in range(cl.n1):
            p = list(range(N))
            for _ in range(j):
                p = compose(cl.ty, p)
            for _ in range(i):
                p = compose(cl.tx, p)
            T.append(p)
    W = np.zeros((N, N)); cls = {}
    for i in range(N):
        for j in range(i+1, N):
            key = min(tuple(sorted((t[i], t[j]))) for t in T)
            if key not in cls:
                cls[key] = rng.random()+0.5
            W[i, j] = W[j, i] = cls[key]
    for k in (2, 3, 4):
        F = count_k_standard(N, W, k)
        print(f'  {name}: k={k}: {len(F)} pairings, rank {rank_of(N, F)}, Catalan {cat(N)}', flush=True)
