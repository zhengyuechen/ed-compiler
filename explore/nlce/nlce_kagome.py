#!/usr/bin/env python3
"""Numerical linked-cluster expansion (NLCE) for the spin-1/2 Heisenberg antiferromagnet on the kagome lattice,
triangle-based: a first working version for a look at the method.

The method.  An extensive property P of the infinite lattice, per site, is a sum over all connected clusters c that
can be embedded in the lattice:
        P / N = sum_c L(c) W(c),        W(c) = P(c) - sum_{s subset of c} W(s),
P(c) the property of the finite cluster c with open boundaries, the inner sum over all connected sub-clusters, L(c) the
number of ways to place c on the lattice per site.  Clusters with the same Hamiltonian (the same graph) are solved
once.  Here a cluster is a connected set of n elementary triangles (order n); the single site is order 0.

Triangles of the kagome lattice are the vertices of a honeycomb lattice (two triangles are neighbours when they share
a site), and a site belongs to exactly two triangles, so the graph of a cluster's sites is fixed by the graph of its
triangles.  So: clusters = connected induced subgraphs of the honeycomb lattice; fixed clusters (up to translation)
are counted per unit cell (their numbers are those of the fixed polyiamonds: 2, 3, 6, 14, 36, 94, ...); topological
classes = their isomorphism classes as graphs.

Usage: nlce_kagome.py count NMAX            numbers of clusters, sizes, and the coefficients of the order-n sums
       nlce_kagome.py solve NMAX [out.npz]  full diagonalisation of every class up to order NMAX, thermodynamics
"""
import sys, os, time, math, itertools, json
import numpy as np

# ------------------------------------------------------------------ lattice of triangles
# sites: (s, x, y), s = 0, 1, 2 at lattice coordinates (x + 1/2, y), (x, y + 1/2), (x + 1/2, y + 1/2)
# triangles: (0, x, y) = {A(x,y), B(x,y), C(x,y)};  (1, x, y) = {A(x,y), C(x,y-1), B(x+1,y-1)}


def tri_sites(t):
    k, x, y = t
    return ((0, x, y), (1, x, y), (2, x, y)) if k == 0 else ((0, x, y), (2, x, y-1), (1, x+1, y-1))


def tri_neighbours(t):
    k, x, y = t
    return ((1, x, y), (1, x-1, y+1), (1, x, y+1)) if k == 0 else ((0, x, y), (0, x, y-1), (0, x+1, y-1))


def canonical_fixed(cluster):
    x0 = min(t[1] for t in cluster); y0 = min(t[2] for t in cluster)
    return frozenset((k, x-x0, y-y0) for k, x, y in cluster)


def fixed_clusters(nmax):
    """All connected sets of n triangles up to translation, n = 1..nmax (lists of frozensets)."""
    out = [None, {canonical_fixed([(0, 0, 0)]), canonical_fixed([(1, 0, 0)])}]
    for n in range(2, nmax+1):
        new = set()
        for c in out[n-1]:
            for t in c:
                for u in tri_neighbours(t):
                    if u not in c:
                        new.add(canonical_fixed(list(c)+[u]))
        out.append(new)
    return out


# ------------------------------------------------------------------ graphs of triangles: canonical certificate
def tri_graph(cluster):
    tl = sorted(cluster); idx = {t: i for i, t in enumerate(tl)}
    return [[idx[u] for u in tri_neighbours(t) if u in idx] for t in tl]


def _refine(adj, col):
    n = len(adj)
    while True:
        sig = [(col[v], tuple(sorted(col[u] for u in adj[v]))) for v in range(n)]
        rank = {s: i for i, s in enumerate(sorted(set(sig)))}
        new = [rank[s] for s in sig]
        if len(set(new)) == len(set(col)):
            return new
        col = new


def _dist(adj):
    n = len(adj); D = [[n]*n for _ in range(n)]
    for s in range(n):
        D[s][s] = 0; q = [s]
        for v in q:
            for u in adj[v]:
                if D[s][u] > D[s][v]+1:
                    D[s][u] = D[s][v]+1; q.append(u)
    return D


def certificate(adj):
    """A canonical form of a small connected graph: the same for isomorphic graphs, different otherwise."""
    n = len(adj); D = _dist(adj)
    sig = [tuple(sorted(D[v])) + (len(adj[v]),) for v in range(n)]
    rank = {s: i for i, s in enumerate(sorted(set(sig)))}
    best = [None]

    def search(col):
        col = _refine(adj, col)
        classes = {}
        for v, c in enumerate(col):
            classes.setdefault(c, []).append(v)
        multi = [c for c in sorted(classes) if len(classes[c]) > 1]
        if not multi:
            order = sorted(range(n), key=lambda v: col[v]); pos = {v: i for i, v in enumerate(order)}
            cert = tuple(sorted((min(pos[v], pos[u]), max(pos[v], pos[u])) for v in range(n) for u in adj[v] if v < u))
            if best[0] is None or cert < best[0]:
                best[0] = cert
            return
        c = multi[0]
        for v in classes[c]:                                      # individualise one vertex of the first class with several
            new = [2*x+1 for x in col]; new[v] = 2*col[v]
            search(new)
    search([rank[s] for s in sig])
    return (n,) + best[0]


def connected_subsets(adj):
    """All connected vertex subsets of a small graph (frozensets), every size from 1 to n."""
    seen = {frozenset([v]) for v in range(len(adj))}; layer = set(seen)
    while layer:
        new = set()
        for s in layer:
            for v in s:
                for u in adj[v]:
                    if u not in s:
                        t = s | {u}
                        if t not in seen:
                            seen.add(t); new.add(t)
        layer = new
    return seen


def classify(nmax, log=print):
    """Topological classes up to order nmax: representative, number of fixed embeddings per unit cell, sites, and the
    numbers Y[c][s] of sub-clusters of class s inside c."""
    t0 = time.perf_counter(); fixed = fixed_clusters(nmax); classes = []; key2id = {}
    for n in range(1, nmax+1):
        for c in fixed[n]:
            key = certificate(tri_graph(c))
            if key not in key2id:
                key2id[key] = len(classes)
                classes.append(dict(n=n, rep=sorted(c), key=key, fixed=0, sites=len({s for t in c for s in tri_sites(t)})))
            classes[key2id[key]]['fixed'] += 1
        log(f'order {n}: {len(fixed[n])} fixed clusters per unit cell, {sum(1 for c in classes if c["n"] == n)} topological classes; {time.perf_counter()-t0:.1f} s')
    for ci, c in enumerate(classes):
        adj = tri_graph(c['rep']); Y = {}
        for s in connected_subsets(adj):
            if len(s) == c['n']:
                continue
            sl = sorted(s); idx = {v: i for i, v in enumerate(sl)}
            sid = key2id[certificate([[idx[u] for u in adj[v] if u in idx] for v in sl])]
            Y[sid] = Y.get(sid, 0) + 1
        c['sub'] = Y
    log(f'sub-cluster counts done; {time.perf_counter()-t0:.1f} s')
    return classes


# ------------------------------------------------------------------ exact solution of one cluster
def cluster_bonds(rep):
    sites = sorted({s for t in rep for s in tri_sites(t)}); idx = {s: i for i, s in enumerate(sites)}; bonds = set()
    for t in rep:
        a, b, c = (idx[s] for s in tri_sites(t)); bonds |= {(min(a, b), max(a, b)), (min(a, c), max(a, c)), (min(b, c), max(b, c))}
    return len(sites), sorted(bonds)


def spectrum(N, bonds, xp=np):
    """All levels of the Heisenberg model (J = 1) by S_z sector: list of (2 S_z, levels) for N_up >= N/2; the mirror
    sectors have the same levels."""
    out = []
    for nup in range((N+1)//2, N+1):
        st = np.array([sum(1 << b for b in c) for c in itertools.combinations(range(N), nup)], np.int64); st.sort(); D = len(st)
        H = np.zeros((D, D)); diag = np.zeros(D)
        for i, j in bonds:
            bi, bj = (st >> i) & 1, (st >> j) & 1
            diag += np.where(bi == bj, 0.25, -0.25)
            sel = np.nonzero(bi != bj)[0]; tgt = np.searchsorted(st, st[sel] ^ ((1 << i) | (1 << j)))
            H[tgt, sel] += 0.5
        H[np.arange(D), np.arange(D)] += diag
        if xp is np:
            w = np.linalg.eigvalsh(H)
        else:
            w = xp.asnumpy(xp.linalg.eigvalsh(xp.asarray(H)))
        out.append((2*nup-N, w))
    return out


def thermo(spec, N, T):
    """ln Z, E, C, S, and <M^2> (M = total S_z) of a cluster on the temperature grid T (extensive: for the whole cluster)."""
    E0 = min(float(w[0]) for _, w in spec); beta = 1.0/T
    Z = np.zeros_like(T); E1 = np.zeros_like(T); E2 = np.zeros_like(T); M2 = np.zeros_like(T)
    for twom, w in spec:
        mult = 1 if twom == 0 else 2                                # the sector with -S_z
        x = np.exp(-np.outer(beta, w-E0))
        z = x.sum(axis=1); Z += mult*z; E1 += mult*(x @ w); E2 += mult*(x @ (w*w)); M2 += mult*z*(twom/2.0)**2
    E = E1/Z; C = (E2/Z-E*E)*beta**2; lnZ = np.log(Z)-beta*E0
    return dict(lnZ=lnZ, E=E, C=C, S=lnZ+beta*E, M2=M2/Z)


SITE = lambda T: dict(lnZ=np.full_like(T, math.log(2.0)), E=np.zeros_like(T), C=np.zeros_like(T), S=np.full_like(T, math.log(2.0)), M2=np.full_like(T, 0.25))


def nlce_sums(classes, props, T, nmax):
    """Per-site partial sums of orders 0..nmax for every property: dict name -> array (nmax + 1, len(T))."""
    site = SITE(T); names = list(site); W = [None]*len(classes)
    out = {k: np.zeros((nmax+1, len(T))) for k in names}
    for k in names:
        out[k][0] = site[k]
    for ci, c in enumerate(classes):
        if c['n'] > nmax:
            continue
        W[ci] = {k: props[ci][k] - c['sites']*site[k] - sum(m*W[s][k] for s, m in c['sub'].items()) for k in names}
        for k in names:
            out[k][c['n']] += (c['fixed']/3.0)*W[ci][k]
    for k in names:
        out[k] = np.cumsum(out[k], axis=0)
    return out


def coefficients(classes, nmax):
    """The order-n sum as a linear combination of cluster properties: P/N = c_site P(site) + sum_c M_n[c] P(c).
    Returns M (nmax + 1, number of classes) and c_site (nmax + 1).  Large |M| means the errors of the clusters are
    amplified by that much in the sum."""
    nc = len(classes); A = np.zeros((nc, nc)); ns = np.array([c['sites'] for c in classes], float)   # W = P - Y W - ns P_site
    for ci, c in enumerate(classes):
        for s, m in c['sub'].items():
            A[ci, s] = m
    inv = np.linalg.inv(np.eye(nc)+A)                               # W = inv (P - ns P_site)
    M = np.zeros((nmax+1, nc)); cs = np.zeros(nmax+1)
    for n in range(1, nmax+1):
        Lv = np.array([c['fixed']/3.0 if c['n'] <= n else 0.0 for c in classes])
        M[n] = Lv @ inv; cs[n] = 1.0 - M[n] @ ns
    cs[0] = 1.0
    return M, cs


def euler(partial, start):
    """Euler transform of the alternating tail of a sequence of partial sums (rows = orders), from order `start`."""
    S = np.array(partial); a = np.diff(S, axis=0, prepend=np.zeros((1, S.shape[1])))      # increments
    out = S[start-1].copy() if start > 0 else np.zeros(S.shape[1]); k = len(a)-start; res = []
    d = a[start:].copy()
    for j in range(k):
        out = out + d[0]/2.0**(j+1); res.append(out.copy()); d = d[:-1]+d[1:] if len(d) > 1 else d
        if len(d) == 0:
            break
    return np.array(res)


def wynn(partial):
    """Wynn's epsilon algorithm on the last partial sums (rows = orders); returns the last even-column estimate."""
    S = [np.array(r, float) for r in partial]; n = len(S); e_prev = [np.zeros_like(S[0]) for _ in range(n+1)]; e = S
    best = S[-1]
    for k in range(1, n):
        with np.errstate(divide='ignore', invalid='ignore'):
            new = [e_prev[i+1] + 1.0/(e[i+1]-e[i]) for i in range(len(e)-1)]
        e_prev, e = e, new
        if k % 2 == 0 and len(e):
            best = e[-1]
    return best


if __name__ == '__main__':
    mode, nmax = sys.argv[1], int(sys.argv[2])
    classes = classify(nmax)
    if mode == 'count':
        M, cs = coefficients(classes, nmax)
        for n in range(1, nmax+1):
            cl = [c for c in classes if c['n'] == n]; sizes = sorted({c['sites'] for c in cl})
            print(f'order {n}: classes {len(cl)}, sites of the clusters {sizes[0]}..{sizes[-1]}, embeddings per site {sum(c["fixed"] for c in cl)/3:.3f}, '
                  f'largest |coefficient| in the order-{n} sum {np.abs(M[n]).max():.3g}, root of the sum of squares {np.sqrt((M[n]**2).sum()):.3g}')
    else:
        out = next((a for a in sys.argv[3:] if a.endswith('.npz')), None); xp = np
        if 'gpu' in sys.argv:
            import cupy as xp
        T = np.geomspace(0.02, 100.0, 400); props = []; t0 = time.perf_counter()
        for ci, c in enumerate(classes):
            N, bonds = cluster_bonds(c['rep']); t1 = time.perf_counter()
            props.append(thermo(spectrum(N, bonds, xp), N, T))
            if xp is not np:
                xp.get_default_memory_pool().free_all_blocks()
            if time.perf_counter()-t1 > 5:
                print(f'  class {ci} (order {c["n"]}, {N} sites): {time.perf_counter()-t1:.0f} s', flush=True)
        print(f'{len(classes)} clusters solved in {time.perf_counter()-t0:.0f} s')
        sums = nlce_sums(classes, props, T, nmax)
        if out:
            np.savez(out, T=T, orders=np.array([c['n'] for c in classes]), sites=np.array([c['sites'] for c in classes]),
                     fixed=np.array([c['fixed'] for c in classes]), **{f'{k}': v for k, v in sums.items()},
                     **{f'cluster_{k}': np.array([p_[k] for p_ in props]) for k in props[0]})
        for Tv in (10.0, 2.0, 1.0, 0.7, 0.5, 0.3, 0.2, 0.1):
            i = int(np.argmin(np.abs(T-Tv)))
            print(f'T = {T[i]:.3f}: C/N by order ' + ' '.join(f'{sums["C"][n, i]:+.5f}' for n in range(max(1, nmax-4), nmax+1)) +
                  f' | E/N {sums["E"][nmax, i]:+.6f} | S/N {sums["S"][nmax, i]:.5f}')
