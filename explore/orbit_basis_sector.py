#!/usr/bin/env python3
"""Route A, search 7: a singlet basis of ONE symmetry sector made of symmetrised valence-bond states.
In the sector of a 1D character of G every G-orbit of pairings gives one vector P_Gamma |pairing>; any maximal
independent set of orbit vectors is a basis of the singlet part of the sector (dimension ~ Catalan/|G|) and is
automatically compatible with G -- no G-invariant basis of pairings is needed.  Orbits are taken in a chosen order and
kept when independent; then the Heisenberg Hamiltonian is expanded in that basis and its non-zeros are counted.
Everything is done inside the symmetric S_z = 0 sector (trivial character), with exact linear algebra.
Orders:  length  best-first by total bond length, moves = all re-pairings of two bonds
         bfs     breadth-first from the nearest-neighbour coverings, moves = action of a lattice bond (what H does)
Usage: orbit_basis_sector.py <kind|square> <A1x,A1y,A2x,A2y> [order] [max_orbits]"""
import sys, os, itertools, math, json, time, heapq
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import numpy as np, scipy.sparse as sp
import edc_lattice as el, edc_lattices as L

kind = sys.argv[1]; a = [int(v) for v in sys.argv[2].split(',')]
order = sys.argv[3] if len(sys.argv) > 3 else 'length'
max_orbits = int(sys.argv[4]) if len(sys.argv) > 4 else 10**7
cl = el.Cluster((a[0], a[1]), (a[2], a[3])) if kind == 'square' else L.LatticeCluster(kind, (a[0], a[1]), (a[2], a[3]))
N = cl.N; n = N//2; t00 = time.time()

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
perms = np.array(sorted(perms)); G = len(perms)

def popcount(x):
    c = np.zeros(x.shape, np.int64)
    for b in range(N):
        c += (x >> b) & 1
    return c

def orbit_reps(st):
    rep = st.copy()
    for p in perms:
        img = np.zeros_like(st)
        for b in range(N):
            img |= ((st >> b) & 1) << int(p[b])
        np.minimum(rep, img, out=rep)
    return rep

allx = np.arange(1 << N, dtype=np.int64); pc = popcount(allx)
states = allx[pc == n]; up1 = allx[pc == n+1]; del allx, pc
reps, inv, counts = np.unique(orbit_reps(states), return_inverse=True, return_counts=True)
nrep = len(reps); osize = counts.astype(float); isq = 1.0/np.sqrt(osize)
dG = nrep-len(np.unique(orbit_reps(up1)))                       # singlets = (S_z = 0 orbits) - (S_z = 1 orbits), trivial character
del up1

if hasattr(cl, 'bonds'):
    nn = cl.bonds(1)
else:
    nn = sorted({tuple(sorted((s, cl.site(x+dx, y+dy)))) for s, (x, y) in enumerate(cl.coord) for dx, dy in ((1, 0), (0, 1))})
# H on normalised symmetric states: <r'|H|r> = sqrt(n_r/n_r') sum_b (1/2) [flip_b(r) in orbit r'] + diagonal
rows, cols, vals = [], [], []; diag = np.zeros(nrep)
for (i, j) in nn:
    anti = (((reps >> i) ^ (reps >> j)) & 1).astype(bool)
    diag += np.where(anti, -0.25, 0.25)
    c = np.nonzero(anti)[0]
    c2 = inv[np.searchsorted(states, reps[c] ^ ((1 << i) | (1 << j)))]
    rows.append(c2); cols.append(c); vals.append(0.5*np.sqrt(osize[c]/osize[c2]))
Hs = sp.coo_matrix((np.concatenate(vals), (np.concatenate(rows), np.concatenate(cols))), shape=(nrep, nrep)).tocsr()+sp.diags(diag)
Hs.sum_duplicates()

# ---- valence-bond states; a pairing is an (n, 2) array with x < y in each row
if hasattr(cl, 'cartesian'):
    pos = np.array([cl.cartesian(t) for t in range(N)]); per = [cl.cart @ cl.M[:, c].astype(float) for c in range(2)]
else:
    pos = np.array(cl.coord, float); per = [cl.M[:, c].astype(float) for c in range(2)]
D = np.zeros((N, N))
for i in range(N):
    for j in range(N):
        D[i, j] = min(np.linalg.norm(pos[j]-pos[i]+u*per[0]+v*per[1]) for u in (-2, -1, 0, 1, 2) for v in (-2, -1, 0, 1, 2))
bits = np.array(list(itertools.product((0, 1), repeat=n)), dtype=np.int64)        # 2^n orientations
sgn = 1.0-2.0*(bits.sum(axis=1) % 2)
NW = (n+5)//6                                                    # 6 bonds (10 bits each) per 64-bit word

def sym_vector(p):
    st = np.zeros(len(bits), np.int64)
    for c, (x, y) in enumerate(p):
        st |= np.where(bits[:, c] == 0, 1 << int(x), 1 << int(y))
    idx = inv[np.searchsorted(states, st)]
    return np.bincount(idx, weights=sgn*isq[idx], minlength=nrep)

def canon_keys(arr):
    """arr: (K, n, 2) pairings -> (K, NW) keys of the lexicographically smallest image under G."""
    m = perms[:, arr]                                            # (G, K, n, 2)
    code = np.sort(m.min(axis=3)*N+m.max(axis=3), axis=2)        # (G, K, n)
    keys = np.zeros((G, arr.shape[0], NW), np.int64)
    for c in range(n):
        keys[:, :, c//6] = keys[:, :, c//6]*1024+code[:, :, c]
    alive = np.ones(keys.shape[:2], bool); out = np.zeros((arr.shape[0], NW), np.int64)
    for w in range(NW):
        kw = np.where(alive, keys[:, :, w], np.iinfo(np.int64).max)
        out[:, w] = kw.min(axis=0); alive &= keys[:, :, w] == out[:, w]
    return out

def decode(key):
    p = []
    for w in range(NW):
        cnt = min(6, n-6*w); k = int(key[w]); part = []
        for _ in range(cnt):
            part.append(k % 1024); k //= 1024
        p += part[::-1]
    return np.array([(c//N, c % N) for c in p], dtype=np.int64)

def length(arr):
    return np.round(D[arr[..., 0], arr[..., 1]].sum(axis=-1), 6)

partner_buf = np.zeros(N, np.int64)
def moves(p):
    out = []
    if order == 'bfs':                                          # a lattice bond (i, j) pairs i with j and their partners with each other
        partner_buf[p[:, 0]] = p[:, 1]; partner_buf[p[:, 1]] = p[:, 0]
        for (i, j) in nn:
            k, l = int(partner_buf[i]), int(partner_buf[j])
            if k == j:
                continue
            q = [r for r in p.tolist() if r != [min(i, k), max(i, k)] and r != [min(j, l), max(j, l)]]
            q += [[min(i, j), max(i, j)], [min(k, l), max(k, l)]]
            out.append(q)
    else:
        pl = p.tolist()
        for u in range(n):
            for v in range(u+1, n):
                (i, j), (k, l) = pl[u], pl[v]
                rest = pl[:u]+pl[u+1:v]+pl[v+1:]
                out.append(rest+[[min(i, k), max(i, k)], [min(j, l), max(j, l)]])
                out.append(rest+[[min(i, l), max(i, l)], [min(j, k), max(j, k)]])
    return np.array(out, dtype=np.int64)

def seed():
    left = set(range(N)); p = []
    adj = {i: [] for i in range(N)}
    for x, y in nn:
        adj[x].append(y); adj[y].append(x)
    def rec():
        if not left:
            return True
        i = min(left)
        for j in adj[i]:
            if j in left:
                left.discard(i); left.discard(j); p.append((min(i, j), max(i, j)))
                if rec():
                    return True
                p.pop(); left.add(i); left.add(j)
        return False
    assert rec()
    return np.array(sorted(p), dtype=np.int64)

heap = []; seen = set()
k0 = tuple(int(v) for v in canon_keys(seed()[None])[0]); seen.add(k0)
heapq.heappush(heap, ((0, float(length(decode(k0)))) if order == 'bfs' else (float(length(decode(k0))),), k0))
Q = np.zeros((nrep, 0)); Qbuf = np.zeros((nrep, dG)); basis = []; bkeys = {}; popped = 0; zero_norm = 0
while heap and len(basis) < dG and popped < max_orbits:
    pri, key = heapq.heappop(heap); popped += 1
    p = decode(key)
    v = sym_vector(p); nv = np.linalg.norm(v)
    if nv > 1e-9:
        v /= nv; nb = len(basis)
        Qv = Qbuf[:, :nb]
        r = v-Qv @ (Qv.T @ v); r -= Qv @ (Qv.T @ r)
        if np.linalg.norm(r) > 1e-7:
            Qbuf[:, nb] = r/np.linalg.norm(r); bkeys[key] = nb; basis.append((pri, key, v))
    else:
        zero_norm += 1
    mv = moves(p)
    if len(mv):
        ck = canon_keys(mv)
        for row in np.unique(ck, axis=0):
            kq = tuple(int(x) for x in row)
            if kq not in seen:
                seen.add(kq); lq = float(length(decode(kq)))
                heapq.heappush(heap, ((pri[0]+1, lq) if order == 'bfs' else (lq,), kq))
    if popped % 2000 == 0:
        print(f'# popped {popped}, basis {len(basis)}/{dG}, heap {len(heap)}, {time.time()-t00:.0f} s', file=sys.stderr, flush=True)
found = len(basis)
out = dict(kind=kind, cluster=a, N=N, order=order, group=G, sym_sz_dim=nrep, singlets_in_sector=dG, basis_found=found,
           orbits_examined=popped, zero_norm_orbits=zero_norm, first=basis[0][0], last=basis[-1][0],
           seconds_build=time.time()-t00, bonds=len(nn), sz_nnz_per_column=float(Hs.nnz/nrep))
if found == dG:
    B = np.stack([b[2] for b in basis], axis=1)                  # normalised orbit vectors
    W = Hs @ B
    C = np.linalg.lstsq(B, W, rcond=None)[0]
    resid = float(np.max(np.abs(B @ C-W)))
    C[np.abs(C) < 1e-8] = 0
    nz = (C != 0).sum(axis=0)
    ev = np.sort(np.linalg.eigvals(C).real)
    import scipy.sparse.linalg as sla
    E0_ref = float(sla.eigsh(Hs, k=1, which='SA')[0][0]) if nrep > 400 else float(np.linalg.eigvalsh(Hs.toarray())[0])
    # how many of the images of H on a basis orbit are basis orbits themselves
    inb = tot = 0
    old = order; order = 'bfs'
    for (_, key, _) in basis:
        mv = moves(decode(key))
        if len(mv):
            ck = canon_keys(mv)
            for row in ck:
                tot += 1; inb += tuple(int(x) for x in row) in bkeys
    order = old
    out.update(H_nnz_per_column_mean=float(nz.mean()), H_nnz_per_column_median=float(np.median(nz)), H_nnz_per_column_max=int(nz.max()),
               H_fill=float(nz.sum()/dG**2), residual=resid, E0=float(ev[0]), E0_reference=E0_ref,
               images_in_basis=inb/max(tot, 1), cond_B=float(np.linalg.cond(B)),
               memory_ratio_vs_sz_flip=float(dG/(nrep/2)), work_ratio_vs_sz=float(nz.sum()/Hs.nnz*2))
    np.save(os.path.join(os.path.dirname(os.path.abspath(__file__)), f'orbit_basis_{kind}_{N}_{order}_nnz.npy'), nz)
print(json.dumps(out), flush=True)
