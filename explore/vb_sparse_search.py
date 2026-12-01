#!/usr/bin/env python3
"""Route A, search 4: among G-invariant valence-bond bases (unions of whole G-orbits of pairings that are a basis of the
singlet space), how sparse can the Heisenberg Hamiltonian be?  Simulated annealing over the choice of orbits; objective
= number of non-zeros of H in the basis (H|b> expanded in the basis).  Reference: the non-crossing basis (not invariant).
Usage: vb_sparse_search.py <kind|square> <A1x,A1y,A2x,A2y> <seconds> [seed]"""
import sys, os, itertools, math, json, time
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import numpy as np
import edc_lattice as el, edc_lattices as L
kind = sys.argv[1]; a = [int(v) for v in sys.argv[2].split(',')]; limit = float(sys.argv[3]); seed = int(sys.argv[4]) if len(sys.argv) > 4 else 0
cl = el.Cluster((a[0], a[1]), (a[2], a[3])) if kind == 'square' else L.LatticeCluster(kind, (a[0], a[1]), (a[2], a[3]))
N = cl.N
def compose(p, q):
    return [p[i] for i in q]
perms = set()
for o in cl.point_ops():
    P = cl.point_perm(o) if hasattr(cl, 'point_perm') else cl.perm(o)
    for j in range(cl.m):
        for i in range(cl.n1):
            p = list(P)
            for _ in range(j):
                p = compose(cl.ty, p)
            for _ in range(i):
                p = compose(cl.tx, p)
            perms.add(tuple(p))
perms = sorted(perms)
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
VB = np.stack([vb_vector(p) for p in allp], axis=1)
seen = np.zeros(len(allp), bool); orbits = []
for i, p in enumerate(allp):
    if seen[i]:
        continue
    orb = sorted({index[tuple(sorted(tuple(sorted((g[x], g[y]))) for x, y in p))] for g in perms})
    for j in orb:
        seen[j] = True
    orbits.append(orb)
dimS0 = math.comb(N, N//2)//(N//2+1)
nn = cl.bonds(1) if hasattr(cl, 'bonds') else sorted({tuple(sorted((s, cl.site(x+dx, y+dy)))) for s, (x, y) in enumerate(cl.coord) for dx, dy in ((1, 0), (0, 1))})
# sum of bond permutations as one index-based operator on the S_z = 0 space: (sum_b P_b) v
def swap_idx(i, j):
    out = np.empty(len(states), np.int64)
    for k, s in enumerate(states):
        bi, bj = (s >> i) & 1, (s >> j) & 1
        out[k] = sidx[s if bi == bj else s ^ ((1 << i) | (1 << j))]
    return out
SW = [swap_idx(i, j) for i, j in nn]
def hnnz(cols):
    V = VB[:, cols]
    if np.linalg.matrix_rank(V, tol=1e-8) < len(cols):
        return None
    W = sum(V[idx, :] for idx in SW)
    C = np.linalg.lstsq(V, W, rcond=None)[0]
    return int((np.abs(C) > 1e-8).sum())
usable = [o for o in range(len(orbits)) if np.linalg.matrix_rank(VB[:, orbits[o]], tol=1e-8) == len(orbits[o])]
rng = np.random.default_rng(seed)
def random_basis():
    while True:
        order = rng.permutation(usable); Q = np.zeros((len(states), 0)); ch = []
        for o in order:
            k = len(orbits[o])
            if Q.shape[1]+k > dimS0:
                continue
            V = VB[:, orbits[o]]; V = V/np.linalg.norm(V, axis=0)
            Rm = V-Q @ (Q.T @ V); u, sv, _ = np.linalg.svd(Rm, full_matrices=False)
            if np.sum(sv > 1e-8) == k:
                Q = np.concatenate([Q, u], axis=1); ch.append(int(o))
                if Q.shape[1] == dimS0:
                    return ch
cols = lambda ch: [i for o in ch for i in orbits[o]]
t0 = time.time(); best = (10**9, None); cur = random_basis(); cur_n = hnnz(cols(cur)); T = 200.0; it = 0; restarts = 0
while time.time()-t0 < limit:
    it += 1
    # move: drop one or two orbits, refill with other orbits of matching total size
    drop = list(rng.choice(len(cur), size=min(len(cur), int(rng.integers(1, 3))), replace=False))
    keep = [o for t, o in enumerate(cur) if t not in drop]; need = dimS0-sum(len(orbits[o]) for o in keep)
    cand = [o for o in usable if o not in cur and len(orbits[o]) <= need]
    rng.shuffle(cand); new = list(keep); rem = need
    for o in cand:
        if len(orbits[o]) <= rem:
            new.append(int(o)); rem -= len(orbits[o])
        if rem == 0:
            break
    if rem:
        continue
    n = hnnz(cols(new))
    if n is None:
        continue
    if n < cur_n or rng.random() < math.exp(-(n-cur_n)/T):
        cur, cur_n = new, n
    if cur_n < best[0]:
        best = (cur_n, list(cur))
        print(f'  {time.time()-t0:6.0f} s  it {it}: H non-zeros {cur_n} ({cur_n/dimS0:.1f} per column), orbit sizes {sorted(len(orbits[o]) for o in cur)}', flush=True)
    T = max(5.0, T*0.999)
    if it % 4000 == 0:
        cur = random_basis(); cur_n = hnnz(cols(cur)); T = 200.0; restarts += 1
print(json.dumps(dict(kind=kind, cluster=a, N=N, dim=dimS0, best_H_nnz=best[0], per_column=best[0]/dimS0, iterations=it, restarts=restarts,
                      orbit_sizes=sorted(len(orbits[o]) for o in best[1]))), flush=True)
np.save(os.path.join(os.path.dirname(os.path.abspath(__file__)), f'vb_sparse_{kind}_{N}.npy'), np.array([allp[i] for i in cols(best[1])]))
