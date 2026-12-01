#!/usr/bin/env python3
"""Route A, search 3: the length filtration.  W_l = span of valence-bond states of total bond length <= l (a
G-invariant filtration of the singlet space).  For every length l: how many metric-standard pairings have length l,
how many classes do they form under tie moves (re-pairing four end points between two pairings that tie for the
heaviest, the third being lighter), and what is dim(W_l / W_<l)?  If classes ~ dim, class sums are a G-covariant
(signed-permutation) near-basis.  Small N, exact linear algebra.
Usage: metric_graded.py <kind|square> <A1x,A1y,A2x,A2y>"""
import sys, os, itertools, math, json
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import numpy as np
import edc_lattice as el, edc_lattices as L
kind = sys.argv[1]; a = [int(v) for v in sys.argv[2].split(',')]
cl = el.Cluster((a[0], a[1]), (a[2], a[3])) if kind == 'square' else L.LatticeCluster(kind, (a[0], a[1]), (a[2], a[3]))
N = cl.N
if hasattr(cl, 'cartesian'):
    pos = np.array([cl.cartesian(t) for t in range(N)]); per = [cl.cart @ cl.M[:, c].astype(float) for c in range(2)]
else:
    pos = np.array(cl.coord, float); per = [cl.M[:, c].astype(float) for c in range(2)]
D = np.zeros((N, N))
for i in range(N):
    for j in range(N):
        D[i, j] = min(np.linalg.norm(pos[j]-pos[i]+u*per[0]+v*per[1]) for u in (-2, -1, 0, 1, 2) for v in (-2, -1, 0, 1, 2))
D = np.round(D, 9); EPS = 1e-7

def pairings(sites):
    if not sites:
        yield ()
        return
    a0 = sites[0]
    for k in range(1, len(sites)):
        for rest in pairings(sites[1:k]+sites[k+1:]):
            yield ((a0, sites[k]),)+rest
allp = [tuple(sorted(tuple(sorted(pr)) for pr in p)) for p in pairings(list(range(N)))]
index = {p: i for i, p in enumerate(allp)}
length = np.array([round(sum(D[x, y] for x, y in p), 6) for p in allp])
states = [s for s in range(1 << N) if bin(s).count('1') == N//2]
sidx = {s: i for i, s in enumerate(states)}
def vb_vector(p):
    v = np.zeros(len(states), np.float32)
    for bits in itertools.product((0, 1), repeat=len(p)):
        s = 0; sign = 1
        for (x, y), b in zip(p, bits):
            s |= (1 << x) if b == 0 else (1 << y)
            sign = -sign if b else sign
        v[sidx[s]] += sign
    return v

def repair(p, q1, q2, new1, new2):
    return tuple(sorted([pr for pr in p if pr != q1 and pr != q2]+[tuple(sorted(new1)), tuple(sorted(new2))]))

# classify every pairing: standard (no strictly heaviest pair of bonds), and tie edges between pairings
standard = np.ones(len(allp), bool); edges = []
for pi, p in enumerate(allp):
    for q1, q2 in itertools.combinations(p, 2):
        (i, j), (k, l) = q1, q2
        w1 = D[i, j]+D[k, l]; w2 = D[i, k]+D[j, l]; w3 = D[i, l]+D[j, k]
        if w1 > max(w2, w3)+EPS:
            standard[pi] = False
        elif abs(w1-w2) < EPS and w1 > w3+EPS:
            edges.append((pi, index[repair(p, q1, q2, (i, k), (j, l))]))
        elif abs(w1-w3) < EPS and w1 > w2+EPS:
            edges.append((pi, index[repair(p, q1, q2, (i, l), (j, k))]))
# union-find over standard pairings along tie edges
parent = list(range(len(allp)))
def find(x):
    while parent[x] != x:
        parent[x] = parent[parent[x]]; x = parent[x]
    return x
for x, y in edges:
    if standard[x] and standard[y]:
        parent[find(x)] = find(y)
dimS0 = math.comb(N, N//2)//(N//2+1)
rows = []; Q = np.zeros((len(states), 0)); tot_std = tot_cls = 0
for l in sorted(set(length)):
    idx = [i for i in range(len(allp)) if length[i] == l]
    std = [i for i in idx if standard[i]]
    classes = len({find(i) for i in std})
    V = np.stack([vb_vector(allp[i]) for i in idx], axis=1).astype(np.float64)
    V /= np.linalg.norm(V, axis=0)
    Rm = V-Q @ (Q.T @ V)
    u, sv, _ = np.linalg.svd(Rm, full_matrices=False)
    r = int(np.sum(sv > 1e-7))
    Q = np.concatenate([Q, u[:, :r]], axis=1)
    rows.append(dict(length=float(l), pairings=len(idx), standard=len(std), tie_classes=classes, new_dimensions=r))
    tot_std += len(std); tot_cls += classes
    if Q.shape[1] == dimS0 and not std:
        pass
print(json.dumps(dict(kind=kind, cluster=a, N=N, dim_singlet=dimS0, standard=tot_std, tie_classes=tot_cls,
                      rank_reached=int(Q.shape[1]))), flush=True)
for r in rows:
    if r['standard'] or r['new_dimensions']:
        print('  length %7.3f: pairings %6d  standard %5d  tie classes %4d  new dimensions %4d' %
              (r['length'], r['pairings'], r['standard'], r['tie_classes'], r['new_dimensions']), flush=True)
