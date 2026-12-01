#!/usr/bin/env python3
"""Exact verifier for the gap certificates.  Standalone: numpy (integer arrays only) and the Python
standard library.  It imports nothing else from this package and reads no exact-diagonalisation output.

    python verify.py CERTIFICATE.npz [CERTIFICATE2.npz ...]

What is proved when it prints VERIFIED
--------------------------------------
Model: spin-1/2 sites, H = sum over the listed bonds of S_i.S_j = sum_b (P_b/2 - 1/4), P_b = site exchange.
E0 = lowest eigenvalue of H with total spin 0, E1 = lowest with total spin 1, Dt = E1 - E0.

kind 'upper', value U:  Dt < U.      kind 'lower', value L:  Dt > L.

Proof scheme (upper).  Let rho be the projector on the lowest S=0 eigenspace, normalised.  It is real,
SU(2)-invariant and invariant under every automorphism g of the bond graph, so w(X) = tr(rho X) satisfies
   (s1) w(U_p) = w(U_{g p g^-1}) = w(U_{p^-1}) for site permutations p,
   (s2) w(X Z_k) = 0, Z_k = 2 sum_{j != k} P_kj - (N-4)      [total spin zero: sigma_k . sum_j sigma_j = 0],
   (s3) w([H, X]) = 0,
   (p1) w(A^T A) >= 0,  (p2) w(A^T [H, A]) >= 0 for A a real combination of site permutations
        [A rho-states stay in S=0, where H >= E0],
   (p3) if Dt >= U:  w'(A^T [H, A]) - U w'(A^T A) >= 0 for A = sum_a V^a sigma_anc^a with V a vector operator
        and w' = w (x) (maximally mixed ancilla spin)   [V rho-states have S=1, where H - E0 >= Dt >= U].
Every expectation of a permutation is an explicit rational combination of the dimer correlators
m_M = w(prod_{(i,j) in M} sigma_i.sigma_j) (function `expand`; each expansion is checked by exact Hilbert-
Schmidt inner products on the support, which needs only cycle counts), and |m_M| <= 3^|M|.
The certificate lists operators A (columns of integer matrices W) and multipliers of instances of (s2), (s3)
and of the relations among correlators of 8 points (four vectors in three dimensions are dependent).
The verifier forms, in exact integer arithmetic, the total
        T = sum (p-terms) + sum multipliers * (s-terms)  =  sum_M R_M m_M ,
and checks  R_empty + sum_{M != empty} |R_M| 3^|M| < 0.  Since every p-term is >= 0 under the hypothesis
Dt >= U and every s-term vanishes, T >= 0; but T <= R_empty + sum |R_M| 3^|M| < 0.  Hence Dt < U.

Proof scheme (lower).  Let F be the space of states of N+2 spins (lattice + ancillas a, b) that are total
singlets, have P_ab = 1, and whose lattice part lies in the lowest S=1 eigenspace; rho = normalised projector
on F.  Then (s1) holds with the automorphisms extended by the swap of a and b, w(X D_ab) = w(X) for
D_ab = sigma_a.sigma_b, (s2) holds for every one of the N+2 points with N+2 in place of N, (s3) holds
(H acts on the lattice), w(X (P_ab - 1)) = 0, (p1) holds, and for A symmetric under a<->b, A rho-states have
lattice spin 1, so (p2) holds; for A antisymmetric under a<->b they have lattice spin 0, where
H - E1 >= -Dt, so: if Dt <= L then w(A^T [H, A]) + L w(A^T A) >= 0.  The same total gives Dt > L.

Energy claims.  With the same ingredients and no hypothesis on Dt, the total
        T = sigma * w(H) + sum (p1, p2 terms) + sum multipliers * (s-terms) = sum_M R_M m_M
gives  sigma * E <= R_empty + sum |R_M| 3^|M|  for E = w(H): an upper bound on E0 (kind 'upper', sigma = +1;
this is where "no scalar operator lowers the energy" is used), a lower bound on E0 (sigma = -1) or a lower
bound on E1 (kind 'lower', sigma = -1).  Two such claims give  Dt >= (lower bound on E1) - (upper bound on E0).

No step enumerates spin configurations: the largest objects are the permutations of at most 2*jmax+1 points
and the list of dimer coverings of at most 2*jmax points.
"""
import itertools
import json
import sys
import time
from fractions import Fraction
from math import gcd

import numpy as np

EQ_STAT, EQ_SING, EQ_PAB, EQ_NULL = 0, 1, 2, 3
FAM_NAME = {0: 'S', 1: 'V', 2: 'P', 3: 'X'}


# ----------------------------------------------------------------------------- small combinatorics

def perfect_matchings(points):
    points = list(points)
    if not points:
        return [()]
    i = points[0]
    out = []
    for t in range(1, len(points)):
        rest = points[1:t] + points[t + 1:]
        for m in perfect_matchings(rest):
            out.append(((i, points[t]),) + m)
    return out


def n_loops(m1, m2, npts):
    p1 = [0] * npts
    p2 = [0] * npts
    for a, b in m1:
        p1[a], p1[b] = b, a
    for a, b in m2:
        p2[a], p2[b] = b, a
    seen = [False] * npts
    n = 0
    for s in range(npts):
        if not seen[s]:
            n += 1
            x = s
            while not seen[x]:
                seen[x] = True
                y = p1[x]
                seen[y] = True
                x = p2[y]
    return n


def automorphisms(N, bonds):
    adj = [[False] * N for _ in range(N)]
    for i, j in bonds:
        adj[i][j] = adj[j][i] = True
    order = [0]
    while len(order) < N:
        nxt = [v for v in range(N) if v not in order and any(adj[v][u] for u in order)]
        order.append(nxt[0] if nxt else next(v for v in range(N) if v not in order))
    res = []
    img = {}
    used = [False] * N

    def rec(k):
        if k == N:
            res.append(tuple(img[i] for i in range(N)))
            return
        v = order[k]
        for c in range(N):
            if used[c]:
                continue
            if all(adj[u][v] == adj[img[u]][c] for u in order[:k]):
                img[v] = c
                used[c] = True
                rec(k + 1)
                used[c] = False
                del img[v]
    rec(0)
    return res


# ----------------------------------------------------------------------------- exact Gram inverses

_GRAM = {}


def gram_solver(two_j):
    """perfect matchings of 2j points, their Gram matrix G (3^loops), and an integer matrix Gi with
    G Gi G = d G  (so x = Gi b / d solves G x = b whenever b is in the range of G)."""
    if two_j in _GRAM:
        return _GRAM[two_j]
    pms = perfect_matchings(range(two_j))
    n = len(pms)
    G = np.array([[3 ** n_loops(a, b, two_j) for b in pms] for a in pms], dtype=object).reshape(n, n)
    # eigenvalues of G are products over the boxes (r, c) of a partition of j of (3 + 2(c-1) - (r-1))
    j = two_j // 2

    def partitions(n_, mx):
        if n_ == 0:
            yield ()
            return
        for k in range(min(n_, mx), 0, -1):
            for rest in partitions(n_ - k, k):
                yield (k,) + rest
    ev = set()
    for lam in partitions(j, j):
        v = 1
        for r, ln in enumerate(lam):
            for c in range(ln):
                v *= 3 + 2 * c - r
        ev.add(v)
    ev = sorted(ev)
    nz = [e for e in ev if e != 0]
    I = np.array([[1 if a == b else 0 for b in range(n)] for a in range(n)], dtype=object)
    Gi = np.zeros((n, n), dtype=object)
    Gi_den = 1
    acc = []
    for lam_i in nz:
        Pm = I.copy()
        den = 1
        for lam_j in ev:
            if lam_j != lam_i:
                Pm = Pm.dot(G - lam_j * I)
                den *= (lam_i - lam_j)
        acc.append((Pm, den * lam_i))
    L = 1
    for _, d in acc:
        L = L * abs(d) // gcd(L, abs(d))
    for Pm, d in acc:
        Gi = Gi + Pm * (L // d)
    g = 0
    for x in Gi.ravel():
        g = gcd(g, abs(int(x)))
    g = gcd(g, L)
    Gi = Gi // g
    d = L // g
    # exact check of the defining property (this also validates the eigenvalue list)
    assert (G.dot(Gi).dot(G) == d * G).all(), "Gram pseudo-inverse check failed"
    mx = max(abs(int(x)) for x in Gi.ravel())
    assert mx < 2 ** 40
    _GRAM[two_j] = (pms, G.astype(np.int64), Gi.astype(np.int64), int(d))
    return _GRAM[two_j]


class Local:
    """tables for permutations of k points"""

    def __init__(self, k):
        self.k = k
        invs = []
        for r in range(0, k + 1, 2):
            for sub in itertools.combinations(range(k), r):
                for pm in perfect_matchings(sub):
                    invs.append(pm)
        self.invs = invs
        self.I = len(invs)
        index = {pm: t for t, pm in enumerate(invs)}
        perm = np.tile(np.arange(k, dtype=np.int64), (self.I, 1))
        for t, pm in enumerate(invs):
            for a, b in pm:
                perm[t, a], perm[t, b] = b, a
        self.inv_perm = perm
        self.nd = np.array([len(pm) for pm in invs])
        rows, cols, vals = [], [], []
        for t, pm in enumerate(invs):
            j = len(pm)
            for mask in range(1 << j):
                q = tuple(pm[a] for a in range(j) if mask >> a & 1)
                rows.append(t)
                cols.append(index[q])
                vals.append((2 ** len(q)) * (-1) ** (j - len(q)))
        self.mob = (np.array(rows), np.array(cols), np.array(vals, dtype=np.int64))
        self.blocks = []
        for r in range(0, k + 1, 2):
            pms, G, Gi, d = gram_solver(r)
            for sub in itertools.combinations(range(k), r):
                mem = np.array([index[tuple((sub[a], sub[b]) for a, b in pm)] for pm in pms], dtype=np.int64)
                self.blocks.append((r, mem))
        self.by_j = {}
        for j in range(0, k // 2 + 1):
            sel = np.nonzero(self.nd == j)[0]
            self.by_j[j] = (sel, np.array([invs[t] for t in sel], dtype=np.int64).reshape(len(sel), j, 2))


_LOCAL = {}


def local(k):
    if k not in _LOCAL:
        _LOCAL[k] = Local(k)
    return _LOCAL[k]


def count_cycles(q):
    """q: (..., k) integer array of permutations; number of cycles of each"""
    k = q.shape[-1]
    lab = np.broadcast_to(np.arange(k), q.shape).copy()
    p = q.copy()
    steps = 1
    while steps < k:
        lab = np.minimum(lab, np.take_along_axis(lab, p, axis=-1))
        p = np.take_along_axis(p, p, axis=-1)
        steps *= 2
    lab = np.minimum(lab, np.take_along_axis(lab, p, axis=-1))
    return (lab == np.arange(k)).sum(axis=-1)


def expand_exact(loc, DEN_LOG2, DEN_ODD):
    """loc: (B, k) permutations of range(k).  Returns integer array x (B, I_k) with
         sym(U_p) = sum_t x[t] / (2^DEN_LOG2 * DEN_ODD) * D_{M_t}
    Every row is checked: for all perfect matchings M' of all even subsets, <D_M', sum x D> = <D_M', U_p>."""
    B, k = loc.shape
    T = local(k)
    out = np.zeros((B, T.I), dtype=np.int64)
    q = T.inv_perm[None, :, :][np.zeros(B, int)[:, None], np.arange(T.I)[None, :], :]     # (B, I, k)
    q = np.take_along_axis(np.broadcast_to(T.inv_perm[None], (B, T.I, k)), np.broadcast_to(loc[:, None, :], (B, T.I, k)), axis=2)
    cyc = count_cycles(q)                                   # (B, I)
    c = np.left_shift(np.int64(1), cyc.astype(np.int64))    # 2^cyc  = 2^k * <P_Q, U_p>
    b = np.zeros((B, T.I), dtype=np.int64)                  # 2^k <D_M', U_p>
    np.add.at(b, (slice(None), T.mob[0]), c[:, T.mob[1]] * T.mob[2][None, :])
    for (r, mem) in T.blocks:
        pms, G, Gi, d = gram_solver(r)
        bb = b[:, mem]                                      # (B, n)
        x = bb @ Gi.T                                       # x_true = x / (d 2^k)
        # exact check  G x = d b
        assert ((x @ G.T) == d * bb).all(), "expansion check failed"
        d_odd, e2 = d, 0
        while d_odd % 2 == 0:
            d_odd //= 2
            e2 += 1
        assert DEN_ODD % d_odd == 0 and DEN_LOG2 >= k + e2
        fac = (DEN_ODD // d_odd) << (DEN_LOG2 - k - e2)
        assert np.abs(x).max() * fac < 2 ** 62
        out[:, mem] = x * fac
    return out


# ----------------------------------------------------------------------------- permutations in bulk

def inverse(P):
    r = np.empty_like(P)
    np.put_along_axis(r, P, np.broadcast_to(np.arange(P.shape[1], dtype=P.dtype), P.shape), axis=1)
    return r


def pack(P):
    P = P.astype(np.uint64)
    n = P.shape[1]
    h = min(n, 12)
    lo = (P[:, :h] << (np.uint64(5) * np.arange(h, dtype=np.uint64))).sum(axis=1, dtype=np.uint64)
    hi = (P[:, 12:] << (np.uint64(5) * np.arange(n - h, dtype=np.uint64))).sum(axis=1, dtype=np.uint64) if n > 12 \
        else np.zeros(len(P), np.uint64)
    return hi, lo


def unique_rows(P):
    hi, lo = pack(P)
    key = np.empty(len(P), dtype=[('hi', np.uint64), ('lo', np.uint64)])
    key['hi'], key['lo'] = hi, lo
    _, first, inv = np.unique(key, return_index=True, return_inverse=True)
    return P[first], inv


def canonical(P, G, Ginv):
    """a representative of the class of p under conjugation by the group and inversion (property s1)"""
    best = P.copy()
    bh, bl = pack(best)
    for cand in (P, inverse(P)):
        for g, gi in zip(G, Ginv):
            c = g[cand[:, gi]]
            h, l = pack(c)
            better = (h < bh) | ((h == bh) & (l < bl))
            if better.any():
                best[better] = c[better]
                bh[better] = h[better]
                bl[better] = l[better]
    return best


class Moments:
    """dimer correlators of at most jmax dimers on n points, identified under the group (and, for the
    lower problem, with sigma_a.sigma_b = 1 on the ancilla pair)."""
    BASE = 512

    def __init__(self, n, G, jmax, absorb=None):
        self.n, self.jmax = n, jmax
        keys, nd = [np.zeros(1, np.int64)], [np.zeros(1, np.int64)]
        for j in range(1, jmax + 1):
            if 2 * j > n:
                break
            subs = np.array(list(itertools.combinations(range(n), 2 * j)), dtype=np.int64)
            pms = np.array(perfect_matchings(range(2 * j)), dtype=np.int64)
            a = subs[:, pms[:, :, 0]].reshape(-1, j)
            b = subs[:, pms[:, :, 1]].reshape(-1, j)
            keys.append(self.key(a, b))
            nd.append(np.full(len(keys[-1]), j))
        keys = np.concatenate(keys)
        nd = np.concatenate(nd)
        o = np.argsort(keys)
        self.keys, self.nd = keys[o], nd[o]
        A, Bm = self.decode(self.keys)
        label = np.arange(len(self.keys))
        imgs = []
        if absorb is not None:
            ca = min(absorb) * n + max(absorb)
            has = (A * n + Bm == ca) & (A != Bm)
            imgs.append(np.searchsorted(self.keys, self.key_padded(np.where(has, 0, A), np.where(has, 0, Bm))))
        for g in G:
            g = np.asarray(g, dtype=np.int64)
            imgs.append(np.searchsorted(self.keys, self.key_padded(np.where(A != Bm, g[A], 0), np.where(A != Bm, g[Bm], 0))))
        for img in imgs:
            assert (img < len(self.keys)).all()
        while True:
            new = label[label]
            for img in imgs:
                new = np.minimum(new, new[img])
            if (new == label).all():
                break
            label = new
        reps, var = np.unique(label, return_inverse=True)
        self.var_of_key = var
        self.nvar = len(reps)
        self.rep_nd = self.nd[reps]
        assert var[0] == 0 and self.keys[0] == 0

    def key(self, a, b):
        code = np.sort(np.minimum(a, b) * self.n + np.maximum(a, b), axis=1)
        return (code * (self.BASE ** np.arange(code.shape[1], dtype=np.int64))).sum(axis=1)

    def key_padded(self, a, b):
        lo, hi = np.minimum(a, b), np.maximum(a, b)
        code = np.sort(np.where(lo != hi, lo * self.n + hi, 0), axis=1)
        J = code.shape[1]
        cnt = (code > 0).sum(axis=1)
        col = np.arange(J)[None, :] + (J - cnt)[:, None]
        ok = col < J
        packed = np.where(ok, np.take_along_axis(code, np.where(ok, col, 0), axis=1), 0)
        return (packed * (self.BASE ** np.arange(J, dtype=np.int64))).sum(axis=1)

    def decode(self, keys):
        J = max(1, self.jmax)
        A = np.zeros((len(keys), J), np.int64)
        Bm = np.zeros((len(keys), J), np.int64)
        k = keys.copy()
        for t in range(J):
            c = k % self.BASE
            k //= self.BASE
            A[:, t], Bm[:, t] = c // self.n, c % self.n
        return A, Bm

    def var(self, a, b):
        if a.shape[1] == 0:
            return np.zeros(len(a), np.int64)
        k = self.key(a, b)
        pos = np.searchsorted(self.keys, k)
        assert (self.keys[np.minimum(pos, len(self.keys) - 1)] == k).all()
        return self.var_of_key[pos]


class Accumulator:
    """sum of  weight * w(U_p)  as an exact linear form in the dimer correlators"""

    def __init__(self, mom, G, Ginv, den_log2, den_odd, strip=None):
        self.mom, self.G, self.Ginv = mom, G, Ginv
        self.den_log2, self.den_odd = den_log2, den_odd
        self.strip = strip
        self.R = np.zeros(mom.nvar, dtype=object)
        self.R[:] = 0
        self.nclass = 0
        self.nperm = 0

    def add(self, P, wt):
        """P: (B, npts) permutations, wt: object array of Python integers (numerators).
        For the upper problem the ancilla (maximally mixed, uncorrelated) is traced out: removing it from
        its cycle costs a factor 1/2, which the caller has put into the common denominator, so here a
        permutation that leaves the ancilla alone gets a factor 2 instead."""
        if len(P) == 0:
            return
        P = np.asarray(P, dtype=np.int64)
        wt = np.asarray(wt, dtype=object)
        self.nperm += len(P)
        if self.strip is not None:
            anc = self.strip
            P = P.copy()
            moved = P[:, anc] != anc
            rows_ = np.nonzero(moved)[0]
            if len(rows_):
                pre = np.argmax(P[rows_] == anc, axis=1)
                P[rows_, pre] = P[rows_, anc]
                P[rows_, anc] = anc
            wt = wt * np.where(moved, 1, 2).astype(object)
            P = P[:, :self.mom.n]
        U, inv = unique_rows(P)
        C = canonical(U, self.G, self.Ginv)
        U2, inv2 = unique_rows(C)
        cls = inv2[inv]
        # total weight of every class
        order = np.argsort(cls, kind='stable')
        cs = cls[order]
        starts = np.concatenate([[0], np.nonzero(np.diff(cs))[0] + 1])
        tot = np.add.reduceat(wt[order], starts)
        self.nclass += len(U2)
        n = U2.shape[1]
        moved = U2 != np.arange(n)[None, :]
        ks = moved.sum(axis=1)
        for k in np.unique(ks):
            sel = np.nonzero(ks == k)[0]
            if k == 0:
                self.R[0] += int(sum(tot[sel])) * ((1 << self.den_log2) * self.den_odd)
                continue
            assert k <= 2 * self.mom.jmax + 1, "support too large for the tracked correlators"
            T = local(int(k))
            for c0 in range(0, len(sel), 2000):
                s = sel[c0:c0 + 2000]
                sup = np.sort(np.where(moved[s], np.arange(n)[None, :], n), axis=1)[:, :k]
                rank = np.zeros((len(s), n + 1), np.int64)
                np.put_along_axis(rank, sup, np.broadcast_to(np.arange(k), sup.shape), axis=1)
                loc = np.take_along_axis(rank, np.take_along_axis(U2[s], sup, axis=1), axis=1)
                x = expand_exact(loc, self.den_log2, self.den_odd)
                for j, (tsel, pairs) in T.by_j.items():
                    if j == 0:
                        v = np.zeros((len(s), 1), np.int64)
                    else:
                        a = sup[:, pairs[:, :, 0].reshape(-1)].reshape(-1, j)
                        b = sup[:, pairs[:, :, 1].reshape(-1)].reshape(-1, j)
                        v = self.mom.var(a, b).reshape(len(s), len(tsel))
                    xv = x[:, tsel]
                    nz = np.nonzero(xv)
                    if len(nz[0]) == 0:
                        continue
                    vals = xv[nz].astype(object) * tot[s][nz[0]]
                    np.add.at(self.R, v[nz], vals)


# ----------------------------------------------------------------------------- operators

def op_action(P, C, G, Ginv):
    """idx[g, i], sgn[g, i] with  g B_i g^-1 = sgn * B_idx ; fails if the family is not closed"""
    nops = P.shape[0]

    def key(Pi, Ci):
        items = sorted((p.tobytes(), int(c)) for p, c in zip(Pi, Ci) if c != 0)
        s = 1 if items[0][1] > 0 else -1
        return tuple((b, c * s) for b, c in items), s
    table = {}
    s0 = np.empty(nops, np.int64)
    for i in range(nops):
        k, s = key(P[i], C[i])
        assert k not in table, "operator listed twice"
        table[k] = i
        s0[i] = s
    idx = np.empty((len(G), nops), np.int64)
    sgn = np.empty((len(G), nops), np.int64)
    for a, (g, gi) in enumerate(zip(G, Ginv)):
        Pg = g[P[:, :, gi]]
        for i in range(nops):
            k, s = key(Pg[i], C[i])
            j = table[k]
            idx[a, i] = j
            sgn[a, i] = s * s0[j]
    return idx, sgn


def entry_perms(P, C, reps, bonds, mode, right=None):
    """integer triples (entry, permutation, coefficient) for
         'M': B_r^T B_j        'K': 2 B_r^T [H, B_j]  (H = sum_b P_b / 2 + const)       'R': B_r^T B_j R
       entry = position of r in reps * nops + j"""
    nops, T, n = P.shape
    ent, perms, coefs = [], [], []
    jj = np.arange(nops)
    for pos, r in enumerate(reps):
        for t1 in range(T):
            c1 = int(C[r, t1])
            if c1 == 0:
                continue
            a = np.empty(n, np.int64)
            a[P[r, t1]] = np.arange(n)
            for t2 in range(T):
                ok = C[:, t2] != 0
                if not ok.any():
                    continue
                Rm = P[ok, t2]
                e = pos * nops + jj[ok]
                cc = c1 * C[ok, t2]
                aR = a[Rm]
                if mode == 'M':
                    ent.append(e); perms.append(aR); coefs.append(cc)
                elif mode == 'R':
                    for cr, pr in right:
                        ent.append(e); perms.append(aR[:, pr]); coefs.append(cc * cr)
                else:
                    for (u, v) in bonds:
                        touch = (Rm[:, u] != u) | (Rm[:, v] != v)
                        if not touch.any():
                            continue
                        tau = np.arange(n)
                        tau[u], tau[v] = v, u
                        ent.append(e[touch]); perms.append(a[tau][Rm[touch]]); coefs.append(cc[touch])
                        ent.append(e[touch]); perms.append(aR[touch][:, tau]); coefs.append(-cc[touch])
    if not ent:
        return np.zeros(0, np.int64), np.zeros((0, n), np.int64), np.zeros(0, np.int64)
    return np.concatenate(ent), np.concatenate(perms), np.concatenate(coefs)


def exact_gram_rows(W, idx, sgn, reps):
    """rows (for the representatives) of  sum_g rho(g) W W^T rho(g)^T  in exact integers.
    W: int64 with |entries| < 2^47; split in three limbs so that every partial sum fits in int64."""
    LB = 16
    assert np.abs(W).max() < 2 ** (3 * LB - 1)
    sW = np.sign(W)
    aW = np.abs(W)
    limbs = [((aW >> (LB * t)) & ((1 << LB) - 1)) * sW for t in range(3)]
    ng, nops = idx.shape
    assert ng * W.shape[1] < 2 ** 30
    out = np.zeros((len(reps), nops), dtype=object)
    out[:, :] = 0
    for t1 in range(3):
        for t2 in range(3):
            acc = np.zeros((len(reps), nops), np.int64)
            for g in range(ng):
                A = limbs[t1][idx[g]] * sgn[g][:, None]
                Bm = limbs[t2][idx[g]] * sgn[g][:, None]
                acc += A[reps] @ Bm.T
            out += acc.astype(object) * (1 << (LB * (t1 + t2)))
    return out


# ----------------------------------------------------------------------------- the check

def verify(path, log=print, debug=None):
    t0 = time.time()
    z = np.load(path, allow_pickle=False)
    kind = str(z['kind'])
    N = int(z['N'])
    bonds = [tuple(int(x) for x in b) for b in z['bonds']]
    Delta = Fraction(str(z['Delta']))
    bits = int(z['bits'])
    jmax = int(z['jmax'])
    blocks = json.loads(str(z['blocks']))
    claim = str(z['claim']) if 'claim' in z.files else 'gap'
    sigma = int(z['sigma']) if 'sigma' in z.files else 0
    assert claim in ('gap', 'energy') and (claim == 'gap' or sigma in (1, -1))
    if claim == 'energy':
        assert all(what in ('M', 'K') for _, what in blocks), "an energy claim must not use the gap hypothesis"
        Delta = Fraction(0)
    assert kind in ('upper', 'lower')
    assert all(0 <= i < j < N for i, j in bonds) and len(set(bonds)) == len(bonds)
    G0 = automorphisms(N, bonds)
    log("lattice: %d sites, %d bonds, %d automorphisms; kind %s, Delta = %s" % (N, len(bonds), len(G0), kind, Delta))
    if kind == 'upper':
        npts, anc = N + 1, N
        Gm = np.array(G0, dtype=np.int64)                               # acts on the correlators (lattice)
        Gop = np.array([g + (N,) for g in G0], dtype=np.int64)          # acts on the operators (ancilla fixed)
        mom = Moments(N, Gm, jmax)
        strip = anc
        fams = ('S', 'V')
    else:
        npts, a_, b_ = N + 2, N, N + 1
        Gop = np.array([g + (N, N + 1) for g in G0] + [g + (N + 1, N) for g in G0], dtype=np.int64)
        Gm = Gop
        mom = Moments(npts, Gm, jmax, absorb=(a_, b_))
        strip = None
        fams = ('P', 'X')
    fams = tuple(f for f in fams if 'ops_%s_P' % f in z.files)        # a family may be absent
    Gminv, Gopinv = inverse(Gm), inverse(Gop)
    log("dimer correlators with <= %d dimers: %d matchings, %d unknowns" % (jmax, len(mom.keys), mom.nvar))
    den_odd = 1
    for r in range(0, 2 * jmax + 1, 2):
        d = gram_solver(r)[3]
        den_odd = den_odd * d // gcd(den_odd, d)
    den_log2 = 2 * jmax + 1
    while den_odd % 2 == 0:
        den_odd //= 2
        den_log2 += 1
    # common denominator of all weights:
    #   multipliers W W^T / 4^bits averaged over the group, Delta = p/q, equality multipliers /2^60,
    #   the factor 1/2 of H = sum P_b/2, the factor 1/2 of the traced ancilla (upper)
    ng = len(Gop)
    q = Delta.denominator
    p = Delta.numerator
    acc = Accumulator(mom, Gm, Gminv, den_log2, den_odd, strip=strip)
    ops = {}
    for f in fams:
        P = z['ops_%s_P' % f].astype(np.int64)
        C = z['ops_%s_C' % f].astype(np.int64)
        assert P.shape[2] == npts and (np.sort(P, axis=2) == np.arange(npts)).all()
        if kind == 'upper':
            if f == 'S':
                assert (P[:, :, anc] == anc).all(), "scalar operators must not touch the ancilla"
            else:
                # the partial trace over the ancilla must vanish: sum_terms c * (2 if fixed else 1) * U_{p minus anc} = 0
                for i in range(P.shape[0]):
                    d = {}
                    for pp, c in zip(P[i], C[i]):
                        if c == 0:
                            continue
                        pp = pp.copy()
                        fac = 2
                        if pp[anc] != anc:
                            pre = int(np.argmax(pp == anc))
                            pp[pre] = pp[anc]
                            pp[anc] = anc
                            fac = 1
                        d[pp.tobytes()] = d.get(pp.tobytes(), 0) + int(c) * fac
                    assert all(v == 0 for v in d.values()), "vector operator with a scalar part"
        else:
            sw = np.arange(npts)
            sw[a_], sw[b_] = b_, a_
            want = 1 if f == 'P' else -1
            for i in range(P.shape[0]):
                d = {}
                for pp, c in zip(P[i], C[i]):
                    if c == 0:
                        continue
                    d[pp.tobytes()] = d.get(pp.tobytes(), 0) + int(c)
                    q2 = sw[pp[sw]]
                    d[q2.tobytes()] = d.get(q2.tobytes(), 0) - want * int(c)
                assert all(v == 0 for v in d.values()), "operator with the wrong symmetry under a <-> b"
        idx, sgn = op_action(P, C, Gop, Gopinv)
        rep = idx.min(axis=0)
        reps = np.unique(rep)
        osize = np.array([int((rep == r).sum()) for r in reps], dtype=object)
        ops[f] = (P, C, idx, sgn, reps, osize)
        log("family %s: %d operators, %d orbits" % (f, P.shape[0], len(reps)))
    # ---- positive terms.  Common denominator D = ng * 4^bits * q * 2 (H) * 2 (ancilla, upper only)
    two_anc = 2 if kind == 'upper' else 1
    for f in fams:
        P, C, idx, sgn, reps, osize = ops[f]
        nops = P.shape[0]
        WM = np.zeros((len(reps), nops), dtype=object)
        WK = np.zeros((len(reps), nops), dtype=object)
        WM[:, :] = 0
        WK[:, :] = 0
        for k, (bf, what) in enumerate(blocks):
            if bf != f:
                continue
            W = z['W_%d' % k].astype(np.int64)
            assert W.shape[0] == nops
            Y = exact_gram_rows(W, idx, sgn, reps) * osize[:, None]        # numerators over ng * 4^bits
            if what == 'M':
                WM += Y * (2 * q)
            elif what == 'K':
                assert (kind == 'upper' and f == 'S') or (kind == 'lower' and f == 'P'), "K >= 0 used in the wrong family"
                WK += Y * q                                              # entry_perms('K') carries the factor 2
            elif what == 'KD':
                assert (kind == 'upper' and f == 'V') or (kind == 'lower' and f == 'X'), "target used in the wrong family"
                WK += Y * q
                WM += Y * (2 * p) * (-1 if kind == 'upper' else 1)
            else:
                raise AssertionError(what)
        for mode, Wt in (('M', WM), ('K', WK)):
            for c0 in range(0, len(reps), 4):
                rr = reps[c0:c0 + 4]
                e, perms, coef = entry_perms(P, C, rr, bonds, mode)
                wt = Wt[c0:c0 + 4].ravel()[e] * coef.astype(object)
                keep = wt != 0
                acc.add(perms[keep], wt[keep])
        log("  positive terms of family %s done (%.0f s, %d permutations, %d classes so far)"
            % (f, time.time() - t0, acc.nperm, acc.nclass))
    if debug is not None:
        debug['R_pos'] = np.array([float(Fraction(int(x), ng * (4 ** bits) * q * 2 * (1 << acc.den_log2) * acc.den_odd * two_anc))
                                   for x in acc.R])
    # ---- equalities, multipliers lam (floats, used as the exact dyadic numbers they are)
    lam = z['lam']
    desc = z['eq_desc']
    nullA, nullB = z['nullA'], z['nullB']
    D_pos = ng * (4 ** bits) * q * 2
    lam_int = []
    for x in lam:
        fr = Fraction(float(x)) * D_pos
        assert fr.denominator == 1 or (fr * (1 << 80)).denominator == 1
        lam_int.append(fr)
    L2 = 1
    for fr in lam_int:
        L2 = max(L2, fr.denominator)
    L2 *= 2                                   # so that the multipliers of w([H, X]) = (1/2) sum_b w(P_b X - X P_b) stay integers
    # everything so far has denominator D_pos (times the expansion denominator); rescale the accumulated form
    acc.R = acc.R * L2
    lam_num = np.array([int(fr * L2) for fr in lam_int], dtype=object)
    npts_all = npts
    ident = np.arange(npts)
    for code in (EQ_STAT, EQ_SING, EQ_PAB, EQ_NULL):
        sel = np.nonzero(desc[:, 0] == code)[0]
        if len(sel) == 0:
            continue
        if code == EQ_NULL:
            perms4 = list(itertools.permutations(range(4)))
            for e in sel:
                A, Bv = nullA[desc[e, 2]], nullB[desc[e, 2]]
                assert len(set(A.tolist()) | set(Bv.tolist())) == 8
                for pm in perms4:
                    s = 1
                    for i in range(4):
                        for j in range(i + 1, 4):
                            if pm[i] > pm[j]:
                                s = -s
                    v = mom.var(A[None, :], Bv[list(pm)][None, :])[0]
                    # correlators enter with denominator 1: bring to the common one
                    acc.R[v] += s * lam_num[e] * ((1 << acc.den_log2) * acc.den_odd) * two_anc
            continue
        for fid in np.unique(desc[sel, 1]):
            f = FAM_NAME[int(fid)]
            P, C, idx, sgn, reps, osize = ops[f]
            nops = P.shape[0]
            s2 = sel[desc[sel, 1] == fid]
            extras = np.unique(desc[s2, 4]) if code == EQ_SING else [0]
            for ex in extras:
                s3 = s2[desc[s2, 4] == ex]
                rr = np.unique(desc[s3, 2])
                wtab = np.zeros((len(rr), nops), dtype=object)
                wtab[:, :] = 0
                pos = np.searchsorted(rr, desc[s3, 2])
                wtab[pos, desc[s3, 3]] = lam_num[s3]
                if code == EQ_STAT:
                    # w([H, X]) = (1/2) sum_b w(P_b X - X P_b)  for X = B_i^T B_j
                    e, perms, coef = entry_perms(P, C, rr, bonds, 'M')
                    wt0 = (wtab.ravel()[e] // 2) * coef.astype(object)
                    keep = wt0 != 0
                    perms, wt0 = perms[keep], wt0[keep]
                    for (u, v) in bonds:
                        tau = ident.copy()
                        tau[u], tau[v] = v, u
                        # a bond that X does not touch commutes with X: the two terms cancel identically
                        touch = (perms[:, u] != u) | (perms[:, v] != v)
                        if not touch.any():
                            continue
                        acc.add(tau[perms[touch]], wt0[touch])              # P_b X
                        acc.add(perms[touch][:, tau], -wt0[touch])          # X P_b
                else:
                    if code == EQ_SING:
                        k = int(ex)
                        pts = range(N) if kind == 'upper' else range(npts)
                        nn = N if kind == 'upper' else npts
                        right = []
                        for j in pts:
                            if j != k:
                                tau = ident.copy()
                                tau[k], tau[j] = j, k
                                right.append((2, tau))
                        right.append((-(nn - 4), ident))
                    else:
                        assert kind == 'lower'
                        tau = ident.copy()
                        tau[a_], tau[b_] = b_, a_
                        right = [(1, tau), (-1, ident)]
                    e, perms, coef = entry_perms(P, C, rr, bonds, 'R', right=right)
                    wt = wtab.ravel()[e] * coef.astype(object)
                    keep = wt != 0
                    acc.add(perms[keep], wt[keep])
        log("  equalities of type %d done (%.0f s)" % (code, time.time() - t0))
    Dtot = D_pos * L2 * (1 << acc.den_log2) * acc.den_odd * two_anc
    if claim == 'energy':
        # add  sigma * H = sigma * sum_bonds sigma_i.sigma_j / 4  (exactly; Dtot is divisible by 4)
        for (i, j) in bonds:
            v = mom.var(np.array([[i]]), np.array([[j]]))[0]
            acc.R[v] += sigma * (Dtot // 4)
    # ---- the final inequality (all numerators over one positive denominator)
    R = acc.R
    if debug is not None:
        debug['R_all'] = np.array([float(Fraction(int(x), D_pos * L2 * (1 << acc.den_log2) * acc.den_odd * two_anc)) for x in R])
    bound = int(R[0]) + sum(abs(int(R[v])) * 3 ** int(mom.rep_nd[v]) for v in range(1, mom.nvar))
    const = Fraction(int(R[0]), Dtot)
    slack = Fraction(bound - int(R[0]), Dtot)
    log("constant term %.6e, bound on the rest %.3e" % (float(const), float(slack)))
    if claim == 'energy':
        # sigma * E = (total) - (positive terms) <= R_empty + sum |R_M| 3^|M|
        B = Fraction(bound, Dtot)
        level = 'E0 (lowest S=0 level)' if kind == 'upper' else 'E1 (lowest S=1 level)'
        if sigma > 0:
            log("VERIFIED: %s <= %s  = %.12f  (%d sites; exact arithmetic; %.0f s)" % (level, B.limit_denominator(10**18) if False else '(exact rational)', float(B) + abs(float(B)) * 1e-15, N, time.time() - t0))
        else:
            log("VERIFIED: %s >= %s  = %.12f  (%d sites; exact arithmetic; %.0f s)" % (level, '(exact rational)', -float(B) - abs(float(B)) * 1e-15, N, time.time() - t0))
        return True, sigma * B, float(const), float(slack)
    ok = bound < 0
    if ok:
        log("VERIFIED: Dt %s %s  (kagome-type lattice with %d sites; exact arithmetic; %.0f s)"
            % ('<' if kind == 'upper' else '>', Delta, N, time.time() - t0))
    else:
        log("NOT VERIFIED")
    return ok, Delta, float(const), float(slack)


def main(paths):
    res = []
    for p in paths:
        print("== %s" % p)
        z = np.load(p, allow_pickle=False)
        claim = str(z['claim']) if 'claim' in z.files else 'gap'
        res.append((str(z['kind']), claim, int(z['sigma']) if 'sigma' in z.files else 0) + verify(p))
    ok = all(r[3] for r in res)
    # combine: Dt >= (lower bound on E1) - (upper bound on E0)
    # verify() returns the proved bound itself for energy claims (a lower bound for sigma = -1)
    e1m = [r[4] for r in res if r[0] == 'lower' and r[1] == 'energy' and r[2] == -1 and r[3]]
    e0p = [r[4] for r in res if r[0] == 'upper' and r[1] == 'energy' and r[2] == 1 and r[3]]
    up = [r[4] for r in res if r[0] == 'upper' and r[1] == 'gap' and r[3]]
    lo = [r[4] for r in res if r[0] == 'lower' and r[1] == 'gap' and r[3]]
    if e1m and e0p:
        lo.append(max(e1m) - min(e0p))
    if lo or up:
        print("== combined")
        if e1m and e0p:
            print("   E1 >= %.12f,  E0 <= %.12f" % (float(max(e1m)) - 1e-12, float(min(e0p)) + 1e-12))
        if lo:
            L = max(lo)
            print("   Dt >= %.9f   (exact rational, rounded down)" % (float(L) - 1e-10))
        if up:
            U = min(up)
            print("   Dt <  %s = %.6f" % (U, float(U)))
        if lo and up:
            print("   width %.6f" % float(min(up) - max(lo)))
    return ok


if __name__ == '__main__':
    sys.exit(0 if main(sys.argv[1:]) else 1)
