#!/usr/bin/env python3
"""Site-based numerical linked-cluster expansion (NLCE) for spin-1/2 XXZ models on the triangular lattice, in a field
along z: thermodynamics per site in the thermodynamic limit, order by order in the number of sites of the clusters.

Clusters.  A cluster is a connected set of lattice sites with every nearest-neighbour bond between them.  Clusters are
generated order by order by adding one neighbouring site, and identified up to translation and the twelve point-group
operations of the triangular lattice (canonical form: the smallest sorted coordinate tuple over the twelve images, each
translated to its minimum).  The lattice constant L(c), the number of embeddings per site, is the number of distinct
images.  A cluster's subclusters are its connected proper subsets; their canonical forms and multiplicities give the
weights by inclusion-exclusion,
        W(c) = P(c) - sum_{s proper, connected subset of c} W(s),      P/N (thermodynamic limit) = sum_c L(c) W(c),
for every extensive property P: here ln Z, <H_h>, Var(H_h), <M>, Var(M), with H_h = H - h M, M = S^z_total.

Spectra.  H = J_z sum_bonds [S^z S^z + alpha (S^x S^x + S^y S^y)] conserves S^z: each cluster is diagonalised exactly in
every S^z sector (dense, generic bit-string builder: no code generation, so no per-cluster compilation); a field along z
only shifts the levels by -h M, so one set of spectra serves every field.

Resummation.  The partial sums S_n (orders 1..n) are returned together with Wynn's epsilon of the last orders.

Usage (module): run(nmax, alpha, T, h) -> dict with 'orders' (partial sums per order: C, S, m, chi per site), 'counts'.
CLI: edc_nlce.py NMAX ALPHA --out file.json [--T lo:hi:n] [--h lo:hi:n]"""
import sys, json, math, argparse, time
import numpy as np

NEIGH = ((1, 0), (0, 1), (-1, 1), (-1, 0), (0, -1), (1, -1))


def _ops():
    """The twelve point-group operations as integer 2x2 matrices on (a, b) coordinates (a1 = (1, 0), a2 = (1/2, s3/2))."""
    R = np.array([[0, -1], [1, 1]])                # rotation by 60 degrees: (a, b) -> (-b, a + b)
    F = np.array([[0, 1], [1, 0]])                 # reflection exchanging a1 and a2
    ops, M = [], np.eye(2, dtype=int)
    for _ in range(6):
        ops.append(M.copy()); ops.append(M @ F)
        M = R @ M
    return ops


OPS = _ops()


def _norm(pts):
    a = min(p[0] for p in pts); b = min(p[1] for p in pts)
    return tuple(sorted((p[0] - a, p[1] - b) for p in pts))


def canon(pts):
    """(canonical form, number of distinct images) of a set of sites."""
    imgs = set()
    P = np.array(pts)
    for O in OPS:
        Q = P @ O.T
        imgs.add(_norm([tuple(q) for q in Q]))
    return min(imgs), len(imgs)


def clusters(nmax):
    """{n: {canonical: lattice constant}} for n = 1..nmax."""
    out = {1: {((0, 0),): 1}}
    for n in range(2, nmax + 1):
        cur = {}
        for c in out[n - 1]:
            s = set(c)
            for (a, b) in c:
                for da, db in NEIGH:
                    q = (a + da, b + db)
                    if q not in s:
                        cf, L = canon(list(s | {q}))
                        cur[cf] = L
        out[n] = cur
    return out


def bonds_of(c):
    idx = {p: i for i, p in enumerate(c)}; B = []
    for i, (a, b) in enumerate(c):
        for da, db in NEIGH[:3]:
            j = idx.get((a + da, b + db))
            if j is not None:
                B.append((i, j))
    return B


def connected_subsets(c):
    """Canonical forms and multiplicities of the connected proper subsets (size >= 1) of cluster c."""
    n = len(c); B = bonds_of(c); adj = [0] * n
    for i, j in B:
        adj[i] |= 1 << j; adj[j] |= 1 << i
    full = (1 << n) - 1; out = {}
    for m in range(1, full):
        # connectivity of the set m
        start = m & -m; seen = start; frontier = start
        while frontier:
            i = frontier.bit_length() - 1; frontier &= ~(1 << i)
            nb = adj[i] & m & ~seen
            seen |= nb; frontier |= nb
        if seen != m:
            continue
        pts = [c[i] for i in range(n) if (m >> i) & 1]
        cf, _ = canon(pts)
        out[cf] = out.get(cf, 0) + 1
    return out


def spectra(n, B, alpha, Jz=1.0):
    """{M: eigenvalues} of H = Jz sum_bonds [S^z S^z + alpha (S^x S^x + S^y S^y)] on n sites (dense, per S^z sector)."""
    out = {}
    for nup in range(n + 1):
        states = np.array([s for s in range(1 << n) if bin(s).count('1') == nup], dtype=np.int64)
        d = len(states); H = np.zeros((d, d))
        pos = {int(s): k for k, s in enumerate(states)}
        for (i, j) in B:
            bi = (states >> i) & 1; bj = (states >> j) & 1
            H[np.arange(d), np.arange(d)] += Jz * 0.25 * np.where(bi == bj, 1.0, -1.0)
            anti = np.nonzero(bi != bj)[0]
            if alpha != 0.0 and len(anti):
                flipped = states[anti] ^ ((1 << i) | (1 << j))
                cols = np.array([pos[int(f)] for f in flipped])
                H[cols, anti] += Jz * alpha * 0.5
        out[nup - n / 2] = np.linalg.eigvalsh(H) if d > 1 else np.array([H[0, 0]])
    return out


def props(spec, T, h):
    """Extensive properties of one cluster on the (T, h) grid: lnZ, <H_h>, Var(H_h), <M>, Var(M) (arrays nT x nh)."""
    Ms = np.concatenate([np.full(len(v), m) for m, v in spec.items()])
    Es = np.concatenate(list(spec.values()))
    Eh = Es[:, None] - Ms[:, None] * h[None, :]                         # (levels, nh)
    E0 = Eh.min(0)
    x = -(Eh - E0)[:, None, :] / T[None, :, None]                      # (levels, nT, nh)
    w = np.exp(x); Z = w.sum(0); w /= Z
    e1 = (w * Eh[:, None, :]).sum(0); e2 = (w * Eh[:, None, :] ** 2).sum(0)
    m1 = (w * Ms[:, None, None]).sum(0); m2 = (w * Ms[:, None, None] ** 2).sum(0)
    lnZ = np.log(Z) - E0[None, :] / T[:, None]
    return np.stack([lnZ, e1, e2 - e1 ** 2, m1, m2 - m1 ** 2])


def wynn(S):
    """Wynn's epsilon algorithm on partial sums S[0..n-1] (axis 0, elementwise); returns eps_{2l}^{(k)} of the highest
    even column, the estimate that uses the last partial sums.  Columns with a zero difference keep the previous estimate."""
    S = np.asarray(S, float); n = len(S)
    if n < 3:
        return S[-1].copy()
    prev = np.zeros((n + 1,) + S.shape[1:]); cur = S.copy(); best = S[-1].copy(); j = 0
    while len(cur) > 1:
        d = cur[1:] - cur[:-1]
        with np.errstate(divide='ignore', invalid='ignore'):
            nxt = prev[1:len(cur)] + 1.0 / d
        prev, cur = cur, nxt; j += 1
        if j % 2 == 0:
            ok = np.isfinite(cur[-1])
            best = np.where(ok, cur[-1], best)
    return best


def run(nmax, alpha, T, h, log=print):
    t0 = time.perf_counter()
    C = clusters(nmax); log(f'clusters per order: {[len(C[n]) for n in range(1, nmax + 1)]}  ({time.perf_counter() - t0:.1f} s)')
    W = {}; partial = []; total = np.zeros((5, len(T), len(h)))
    for n in range(1, nmax + 1):
        t1 = time.perf_counter(); add = np.zeros_like(total)
        for c, L in C[n].items():
            spec = spectra(n, bonds_of(list(c)), alpha)
            w = props(spec, T, h)
            if n > 1:
                for s, mult in connected_subsets(list(c)).items():
                    w -= mult * W[s]
            W[c] = w; add += L * w
        total = total + add; partial.append(total.copy())
        log(f'order {n}: {len(C[n])} clusters, {time.perf_counter() - t1:.1f} s')
    P = np.array(partial)                                               # (orders, 5, nT, nh)
    lnZ, eh, varh, m1, varm = [P[:, i] for i in range(5)]
    Tg = T[None, :, None]
    out = dict(C=varh / Tg ** 2, S=lnZ + eh / Tg, m=2 * m1, chi=varm / Tg)
    return out, {n: len(C[n]) for n in C}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('nmax', type=int); ap.add_argument('alpha', type=float); ap.add_argument('--out', required=True)
    ap.add_argument('--T', default='0.05:20:80'); ap.add_argument('--h', default='0:9:25')
    a = ap.parse_args()
    lo, hi, n = a.T.split(':'); T = np.geomspace(float(lo), float(hi), int(n))
    lo, hi, n = a.h.split(':'); h = np.linspace(float(lo), float(hi), int(n))
    res, counts = run(a.nmax, a.alpha, T, h, log=lambda *x: print(*x, file=sys.stderr, flush=True))
    out = dict(nmax=a.nmax, alpha=a.alpha, T=T.tolist(), h=h.tolist(), counts=counts,
               orders={k: v.tolist() for k, v in res.items()},
               wynn={k: wynn(v).tolist() for k, v in res.items()})
    json.dump(out, open(a.out, 'w'))


if __name__ == '__main__':
    main()
