#!/usr/bin/env python3
"""Route A, search 2: "metric-standard" valence-bond states.  For four sites the three pairings satisfy one linear
(Pluecker) relation.  With a G-invariant weight w_ij (a function of the torus distance) call a pairing standard if no
two of its bonds form the strictly heaviest of the three pairings of their four end points.  On a circle with chord
lengths this is the non-crossing (Rumer) basis.  The set is G-invariant by construction.  Count it, compare with the
singlet dimension, and (small N) compute the rank of its span.
Usage: metric_standard_pairings.py <kind|square> <A1x,A1y,A2x,A2y> [weight: d | d2 | rank] [rankcheck 0|1]"""
import sys, os, itertools, math, json, time
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import numpy as np
import edc_lattice as el, edc_lattices as L
kind = sys.argv[1]; a = [int(v) for v in sys.argv[2].split(',')]
wkind = sys.argv[3] if len(sys.argv) > 3 else 'd'; rankcheck = (sys.argv[4] == '1') if len(sys.argv) > 4 else True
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
D = np.round(D, 9)
shells = sorted(set(D[np.triu_indices(N, 1)]))
if wkind == 'd':
    Wt = D
elif wkind == 'd2':
    Wt = D**2
else:                                      # 'rank': weight = 4^(shell index): any longer bond outweighs shorter ones
    Wt = np.zeros((N, N))
    for i in range(N):
        for j in range(N):
            if i != j:
                Wt[i, j] = 4.0**shells.index(D[i, j])
EPS = 1e-7

def bad(p1, p2):
    (i, j), (k, l) = p1, p2
    w1 = Wt[i, j]+Wt[k, l]
    return w1 > max(Wt[i, k]+Wt[j, l], Wt[i, l]+Wt[j, k])+EPS

def standard(sites, chosen):
    if not sites:
        yield tuple(chosen)
        return
    a0 = sites[0]
    for k in range(1, len(sites)):
        pr = (a0, sites[k])
        if any(bad(pr, q) for q in chosen):
            continue
        chosen.append(pr)
        yield from standard(sites[1:k]+sites[k+1:], chosen)
        chosen.pop()

t0 = time.time()
F = list(standard(list(range(N)), []))
dimS0 = math.comb(N, N//2)//(N//2+1)
out = dict(kind=kind, cluster=a, N=N, weight=wkind, shells=len(shells), standard_pairings=len(F), dim_singlet=dimS0,
           ratio=len(F)/dimS0, seconds=time.time()-t0)
if rankcheck and N <= 16:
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
    V = np.stack([vb_vector(p) for p in F], axis=1)
    out['rank'] = int(np.linalg.matrix_rank(V, tol=1e-8))
print(json.dumps(out), flush=True)
np.save(os.path.join(os.path.dirname(os.path.abspath(__file__)), f'std_{kind}_{N}_{wkind}.npy'), np.array(F))
