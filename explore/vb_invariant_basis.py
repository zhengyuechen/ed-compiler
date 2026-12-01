#!/usr/bin/env python3
"""Route A, search 1: is there a set of valence-bond (pairing) states that is invariant under the lattice group G
and is a basis of the S = 0 space?  On such a basis G acts by signed permutations (orbit representatives work as for
bit strings) and H maps a pairing to pairings.  Enumerate all (N-1)!! pairings, split them into G-orbits, and look
for whole orbits whose union is linearly independent with rank = dim(S = 0) (randomised greedy; orbits with short
bonds first).  Exact linear algebra in the S_z = 0 product basis; small N only.
Usage: vb_invariant_basis.py <kind|square> <A1x,A1y,A2x,A2y> [tries]"""
import sys, os, itertools, math, json
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import numpy as np
import edc_lattice as el, edc_lattices as L

kind = sys.argv[1]; a = [int(v) for v in sys.argv[2].split(',')]; tries = int(sys.argv[3]) if len(sys.argv) > 3 else 20
cl = el.Cluster((a[0], a[1]), (a[2], a[3])) if kind == 'square' else L.LatticeCluster(kind, (a[0], a[1]), (a[2], a[3]))
N = cl.N
# the whole space group as site permutations (translations x all point operations of the cluster)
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

allp = [frozenset(frozenset(pr) for pr in p) for p in pairings(list(range(N)))]
index = {p: i for i, p in enumerate(allp)}
states = [s for s in range(1 << N) if bin(s).count('1') == N//2]
sidx = {s: i for i, s in enumerate(states)}

def vb_vector(p):
    v = np.zeros(len(states))
    pairs = [tuple(sorted(pr)) for pr in p]
    for bits in itertools.product((0, 1), repeat=len(pairs)):
        s = 0; sign = 1
        for (x, y), b in zip(pairs, bits):
            s |= (1 << x) if b == 0 else (1 << y)          # b = 0: up at x, down at y (+); b = 1: reversed (-)
            sign = -sign if b else sign
        v[sidx[s]] += sign
    return v/np.linalg.norm(v)

# orbits
seen = np.zeros(len(allp), bool); orbits = []
for i, p in enumerate(allp):
    if seen[i]:
        continue
    orb = {index[frozenset(frozenset(g[x] for x in pr) for pr in p)] for g in perms}
    for j in orb:
        seen[j] = True
    orbits.append(sorted(orb))
dimS0 = math.comb(N, N//2)//(N//2+1)
# bond length of a pairing: sum over pairs of the graph distance (nearest-neighbour graph)
nn = cl.bonds(1) if hasattr(cl, 'bonds') else [(s, cl.site(x+dx, y+dy)) for s, (x, y) in enumerate(cl.coord) for dx, dy in ((1, 0), (0, 1))]
dist = np.full((N, N), 99); np.fill_diagonal(dist, 0)
for x, y in nn:
    dist[x, y] = dist[y, x] = 1
for k in range(N):
    dist = np.minimum(dist, dist[:, [k]]+dist[[k], :])
length = lambda p: sum(int(dist[tuple(sorted(pr))]) for pr in p)
olen = [length(allp[o[0]]) for o in orbits]
print(json.dumps(dict(kind=kind, cluster=a, N=N, group=len(perms), pairings=len(allp), orbits=len(orbits), dim_singlet=dimS0,
                      orbit_sizes=sorted({len(o) for o in orbits}))), flush=True)

rng = np.random.default_rng(0)
best = (0, None)
for t in range(tries):
    # short-bond orbits first, random order inside equal length (first try: deterministic)
    order = sorted(range(len(orbits)), key=lambda o: (olen[o], rng.random() if t else o))
    if t >= tries//2:
        order = list(rng.permutation(len(orbits)))
    Q = np.zeros((len(states), 0)); chosen = []
    for o in order:
        k = len(orbits[o])
        if Q.shape[1]+k > dimS0:
            continue
        V = np.stack([vb_vector(allp[i]) for i in orbits[o]], axis=1)
        Rm = V-Q @ (Q.T @ V)
        u, sv, _ = np.linalg.svd(Rm, full_matrices=False)
        if np.sum(sv > 1e-8) == k:                       # the whole orbit is independent of what we have
            Q = np.concatenate([Q, u], axis=1); chosen.append(o)
            if Q.shape[1] == dimS0:
                break
    if Q.shape[1] > best[0]:
        best = (Q.shape[1], chosen)
    print(f'try {t}: rank {Q.shape[1]} of {dimS0} with {len(chosen)} orbits', flush=True)
    if Q.shape[1] == dimS0:
        break
r, chosen = best
print(json.dumps(dict(found=bool(r == dimS0), rank=r, dim_singlet=dimS0, orbits_used=len(chosen),
                      sizes=[len(orbits[o]) for o in chosen], lengths=[olen[o] for o in chosen])), flush=True)
if r == dimS0:
    np.save(os.path.join(os.path.dirname(os.path.abspath(__file__)), f'vb_basis_{kind}_{N}.npy'),
            np.array([sorted(tuple(sorted(pr)) for pr in allp[i]) for o in chosen for i in orbits[o]]))

# ---------------------------------------------------------------- exhaustive search with backtracking (DFS_SECONDS set)
if os.environ.get('DFS_SECONDS') and r < dimS0:
    import time
    limit = float(os.environ['DFS_SECONDS']); t0 = time.time()
    vecs = [np.stack([vb_vector(allp[i]) for i in o], axis=1) for o in orbits]
    # an orbit can only be used if its own vectors are independent
    usable = [o for o in range(len(orbits)) if np.linalg.matrix_rank(vecs[o], tol=1e-8) == len(orbits[o])]
    usable.sort(key=lambda o: (-len(orbits[o]), olen[o]))
    sizes = [len(orbits[o]) for o in usable]
    print(f'DFS: {len(usable)} of {len(orbits)} orbits are internally independent; sizes {sorted(set(sizes))}', flush=True)
    bestd = [0, None]; nodes = [0]
    def dfs(start, Q, chosen):
        nodes[0] += 1
        rk = Q.shape[1]
        if rk > bestd[0]:
            bestd[0], bestd[1] = rk, list(chosen)
            print(f'  DFS rank {rk} with sizes {[len(orbits[o]) for o in chosen]} ({time.time()-t0:.0f} s, {nodes[0]} nodes)', flush=True)
        if rk == dimS0 or time.time()-t0 > limit:
            return rk == dimS0
        for pos in range(start, len(usable)):
            o = usable[pos]; k = sizes[pos]
            if rk+k > dimS0:
                continue
            V = vecs[o]; Rm = V-Q @ (Q.T @ V)
            u, sv, _ = np.linalg.svd(Rm, full_matrices=False)
            if np.sum(sv > 1e-8) == k:
                if dfs(pos+1, np.concatenate([Q, u], axis=1), chosen+[o]):
                    return True
            if time.time()-t0 > limit:
                return False
        return False
    ok = dfs(0, np.zeros((len(states), 0)), [])
    print(json.dumps(dict(dfs_found=bool(ok), dfs_best_rank=bestd[0], dim_singlet=dimS0, nodes=nodes[0],
                          sizes=[len(orbits[o]) for o in (bestd[1] or [])], complete=bool(time.time()-t0 <= limit))), flush=True)
    if ok:
        np.save(os.path.join(os.path.dirname(os.path.abspath(__file__)), f'vb_basis_{kind}_{N}.npy'),
                np.array([sorted(tuple(sorted(pr)) for pr in allp[i]) for o in bestd[1] for i in orbits[o]]))
