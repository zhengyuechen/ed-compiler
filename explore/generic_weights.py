#!/usr/bin/env python3
"""Route A, check 5: for bond weights w_ij call a pairing 2-standard if no two of its bonds are the strictly heaviest
of the three pairings of their four end points.  (a) generic random weights: is the number of 2-standard pairings the
Catalan number (i.e. do the three-term Pluecker relations decide a basis)?  (b) generic translation-invariant weights
on a torus cluster (w_ij = f(displacement), f(-d) = f(d)): count, and rank of the span.
Usage: generic_weights.py"""
import sys, os, itertools, math, json
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import numpy as np
import edc_lattice as el, edc_lattices as L

def count_standard(N, Wt, collect=False):
    EPS = 1e-12
    def bad(p1, p2):
        (i, j), (k, l) = p1, p2
        return Wt[i, j]+Wt[k, l] > max(Wt[i, k]+Wt[j, l], Wt[i, l]+Wt[j, k])+EPS
    out = []
    def rec(sites, chosen):
        if not sites:
            out.append(tuple(chosen)); return
        a0 = sites[0]
        for k in range(1, len(sites)):
            pr = (a0, sites[k])
            if any(bad(pr, q) for q in chosen):
                continue
            chosen.append(pr); rec(sites[1:k]+sites[k+1:], chosen); chosen.pop()
    rec(list(range(N)), [])
    return out

def rank_of(N, F):
    states = [s for s in range(1 << N) if bin(s).count('1') == N//2]
    sidx = {s: i for i, s in enumerate(states)}
    V = np.zeros((len(states), len(F)))
    for c, p in enumerate(F):
        for bits in itertools.product((0, 1), repeat=len(p)):
            s = 0; sign = 1
            for (x, y), b in zip(p, bits):
                s |= (1 << x) if b == 0 else (1 << y)
                sign = -sign if b else sign
            V[sidx[s], c] += sign
    return int(np.linalg.matrix_rank(V, tol=1e-8))

cat = lambda N: math.comb(N, N//2)//(N//2+1)
rng = np.random.default_rng(1)
print('(a) generic random symmetric weights')
for N in (6, 8, 10, 12):
    res = []
    for trial in range(6):
        W = rng.random((N, N)); W = W+W.T
        res.append(len(count_standard(N, W)))
    print(f'  N={N:2d}: Catalan {cat(N):5d}; 2-standard counts over 6 random weights: {res}', flush=True)

print('(b) generic translation-invariant weights on torus clusters')
for name, cl in [('square 4x3', el.Cluster((4, 0), (0, 3))), ('kagome 12', L.LatticeCluster('kagome', (2, 0), (0, 2))),
                 ('triangular 12', L.LatticeCluster('triangular', (2, 2), (-2, 4))), ('square 4x4', el.Cluster((4, 0), (0, 4))),
                 ('honeycomb 18 (9 cells)', L.LatticeCluster('honeycomb', (3, 0), (0, 3)))]:
    N = cl.N
    # translation group as permutations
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
    # orbits of unordered pairs under translations -> one random weight per orbit
    W = np.zeros((N, N)); cls = {}
    for i in range(N):
        for j in range(i+1, N):
            key = min(tuple(sorted((t[i], t[j]))) for t in T)
            if key not in cls:
                cls[key] = rng.random()+0.5
            W[i, j] = W[j, i] = cls[key]
    F = count_standard(N, W)
    r = rank_of(N, F) if N <= 16 else None
    print(f'  {name}: N={N}, translations {len(T)}, pair classes {len(cls)}, 2-standard {len(F)}, Catalan {cat(N)}, '
          f'ratio {len(F)/cat(N):.3f}, rank {r}', flush=True)
