"""SU(2)-invariant operator algebra of spin-1/2 sites, without Hilbert-space vectors.

Operators are real combinations of site permutations U_p (U_p moves the spin at site i to site p[i];
U_p U_q = U_{p o q}, (p o q)[i] = p[q[i]]).  For a state that is SU(2)-invariant and real
(time-reversal symmetric), the expectation of every U_p is a linear combination of the
"dimer correlators"

        m_M = < prod_{(i,j) in M} sigma_i . sigma_j >,     M = set of disjoint pairs of sites,

with coefficients fixed by counting cycles of permutations on the support of p:

    U_p + U_p^T = 2 sum_{M inside supp(p)} x_M(p) D_M,   D_M = prod_{(i,j) in M} (2 P_ij - 1),
    sum_M <D_M', D_M> x_M = <D_M', U_p>,   <A, B> = 2^-k tr(A^T B)   (k = |supp p|),
    <D_M', D_M> = 3^loops(M' u M) for equal supports (0 otherwise),
    <D_M', U_p> = sum_{Q subset M'} 2^|Q| (-1)^(|M'|-|Q|) 2^(cyc(P_Q o p) - k).

All numbers are rational; this module does the floating-point version (used to set up the
semidefinite programs).  The verifier re-derives the same expansions in exact arithmetic.
"""
import itertools
import numpy as np
from numba import njit


def perfect_matchings(points):
    points = list(points)
    if not points:
        return [()]
    i = points[0]
    res = []
    for t in range(1, len(points)):
        j = points[t]
        rest = points[1:t] + points[t + 1:]
        for m in perfect_matchings(rest):
            res.append(((i, j),) + m)
    return res


def loops(m1, m2, npts):
    """number of loops in the union of two perfect matchings of range(npts)"""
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


_GRAM = {}


def gram(two_j):
    """Gram matrix of the perfect matchings of 2j points, and its pseudo-inverse."""
    if two_j not in _GRAM:
        pms = perfect_matchings(range(two_j))
        G = np.array([[3.0 ** loops(a, b, two_j) for b in pms] for a in pms]) if two_j else np.ones((1, 1))
        _GRAM[two_j] = (pms, G, np.linalg.pinv(G, rcond=1e-10, hermitian=True))
    return _GRAM[two_j]


class LocalTables:
    """Everything needed to expand a permutation of k points in dimer products."""

    def __init__(self, k):
        self.k = k
        invs = []          # list of (subset tuple, matching tuple of pairs)
        for r in range(0, k + 1, 2):
            for sub in itertools.combinations(range(k), r):
                for pm in perfect_matchings(sub):
                    invs.append((sub, pm))
        self.invs = invs
        self.I = len(invs)
        index = {pm: t for t, (sub, pm) in enumerate(invs)}
        perm = np.tile(np.arange(k, dtype=np.int8), (self.I, 1))
        for t, (sub, pm) in enumerate(invs):
            for a, b in pm:
                perm[t, a], perm[t, b] = b, a
        self.inv_perm = perm
        self.ndim = np.array([len(pm) for sub, pm in invs])
        # Moebius: D_M = sum_{Q subset M} 2^|Q| (-1)^(|M|-|Q|) P_Q
        ptr = [0]
        idx = []
        val = []
        for t, (sub, pm) in enumerate(invs):
            j = len(pm)
            for mask in range(1 << j):
                q = tuple(pm[a] for a in range(j) if mask >> a & 1)
                idx.append(index[q])
                val.append(2.0 ** len(q) * (-1.0) ** (j - len(q)))
            ptr.append(len(idx))
        self.mob_ptr = np.array(ptr, np.int64)
        self.mob_idx = np.array(idx, np.int64)
        self.mob_val = np.array(val)
        # blocks: perfect matchings of one subset, in the canonical order of gram()
        bptr = [0]
        bmem = []
        bsize = []
        for r in range(0, k + 1, 2):
            pms, G, Gp = gram(r)
            for sub in itertools.combinations(range(k), r):
                for pm in pms:
                    bmem.append(index[tuple((sub[a], sub[b]) for a, b in pm)])
                bptr.append(len(bmem))
                bsize.append(r)
        self.blk_ptr = np.array(bptr, np.int64)
        self.blk_mem = np.array(bmem, np.int64)
        self.blk_size = np.array(bsize, np.int64)
        maxr = k - (k % 2)
        self.gp = np.zeros((maxr // 2 + 1, len(gram(maxr)[0]), len(gram(maxr)[0])))
        for r in range(0, maxr + 1, 2):
            Gp = gram(r)[2]
            self.gp[r // 2, :Gp.shape[0], :Gp.shape[1]] = Gp
        # pairs of each local matching, padded, grouped by number of dimers
        self.by_j = {}
        for j in range(0, k // 2 + 1):
            sel = np.nonzero(self.ndim == j)[0]
            pairs = np.array([invs[t][1] for t in sel], dtype=np.int64).reshape(len(sel), j, 2)
            self.by_j[j] = (sel, pairs)


_TABLES = {}


def tables(k):
    if k not in _TABLES:
        _TABLES[k] = LocalTables(k)
    return _TABLES[k]


@njit(cache=True)
def _expand_batch(loc, inv_perm, mob_ptr, mob_idx, mob_val, blk_ptr, blk_mem, blk_size, gp, out):
    B, k = loc.shape
    I = inv_perm.shape[0]
    c = np.empty(I)
    b = np.empty(I)
    q = np.empty(k, np.int64)
    seen = np.empty(k, np.bool_)
    for r in range(B):
        for t in range(I):
            for i in range(k):
                q[i] = inv_perm[t, loc[r, i]]
                seen[i] = False
            cyc = 0
            for i in range(k):
                if not seen[i]:
                    cyc += 1
                    x = i
                    while not seen[x]:
                        seen[x] = True
                        x = q[x]
            c[t] = 2.0 ** (cyc - k)
        for t in range(I):
            s = 0.0
            for a in range(mob_ptr[t], mob_ptr[t + 1]):
                s += mob_val[a] * c[mob_idx[a]]
            b[t] = s
        for blk in range(blk_size.shape[0]):
            lo = blk_ptr[blk]
            n = blk_ptr[blk + 1] - lo
            g = gp[blk_size[blk] // 2]
            for a in range(n):
                s = 0.0
                for bb in range(n):
                    s += g[a, bb] * b[blk_mem[lo + bb]]
                out[r, blk_mem[lo + a]] = s


def expand_local(loc):
    """loc: (B, k) local permutations (all points moved or not, any).  Returns (B, I_k) coefficients
    x with  sym(U_p) = sum_t x[t] D_{M_t}."""
    loc = np.ascontiguousarray(loc, dtype=np.int64)
    B, k = loc.shape
    T = tables(k)
    out = np.zeros((B, T.I))
    if k == 0:
        out[:] = 1.0
        return out
    _expand_batch(loc, T.inv_perm.astype(np.int64), T.mob_ptr, T.mob_idx, T.mob_val,
                  T.blk_ptr, T.blk_mem, T.blk_size, T.gp, out)
    return out


# ------------------------------------------------------------------ permutations as arrays

def compose(p, q):
    """(p o q)[i] = p[q[i]] for arrays of permutations (broadcast on the leading axis)."""
    p = np.asarray(p)
    q = np.asarray(q)
    if p.ndim == 1:
        return p[q]
    if q.ndim == 1:
        return p[:, q]
    return np.take_along_axis(p, q, axis=1)


def inverse(p):
    p = np.asarray(p)
    if p.ndim == 1:
        r = np.empty_like(p)
        r[p] = np.arange(len(p))
        return r
    r = np.empty_like(p)
    np.put_along_axis(r, p, np.broadcast_to(np.arange(p.shape[1], dtype=p.dtype), p.shape), axis=1)
    return r


def transposition(n, i, j):
    p = np.arange(n)
    p[i], p[j] = j, i
    return p


def cycle(n, pts):
    """the cycle pts[0] -> pts[1] -> ... -> pts[0]"""
    p = np.arange(n)
    for a in range(len(pts)):
        p[pts[a]] = pts[(a + 1) % len(pts)]
    return p


def pack(P):
    """pack permutations (B, n), n <= 24, into two uint64 keys (5 bits per point)."""
    P = np.asarray(P, dtype=np.uint64)
    n = P.shape[1]
    h = min(n, 12)
    w1 = (np.uint64(32) ** np.arange(h, dtype=np.uint64))
    lo = (P[:, :h] * w1).sum(axis=1, dtype=np.uint64)
    if n > 12:
        w2 = (np.uint64(32) ** np.arange(n - 12, dtype=np.uint64))
        hi = (P[:, 12:] * w2).sum(axis=1, dtype=np.uint64)
    else:
        hi = np.zeros(len(P), np.uint64)
    return hi, lo


def unique_perms(P):
    """unique rows of an array of permutations; returns (unique rows, inverse index)."""
    hi, lo = pack(P)
    key = np.empty(len(P), dtype=[('hi', np.uint64), ('lo', np.uint64)])
    key['hi'] = hi
    key['lo'] = lo
    _, first, inv = np.unique(key, return_index=True, return_inverse=True)
    return P[first], inv


def canonical(P, group):
    """smallest image of each permutation under conjugation by the group and inversion."""
    P = np.asarray(P)
    best = P.copy()
    bh, bl = pack(best)
    for cand0 in (P, inverse(P)):
        for g, gi in zip(group.arr, group.inv_arr):
            # g o p o g^-1
            c = g[cand0[:, gi]]
            h, l = pack(c)
            better = (h < bh) | ((h == bh) & (l < bl))
            if better.any():
                best[better] = c[better]
                bh[better] = h[better]
                bl[better] = l[better]
    return best


# ------------------------------------------------------------------ dimer-correlator variables

class MomentSpace:
    """The unknowns: dimer correlators m_M for sets M of at most jmax disjoint pairs of the points,
    identified under a symmetry group of the points.  `absorb` = a pair (a, b) whose dimer acts as
    the identity on the state (sigma_a . sigma_b = 1), used for the ancilla pair of the triplet problem."""

    BASE = 512

    def __init__(self, n, group, jmax, absorb=None, verbose=False):
        self.n = n
        self.group = group
        self.jmax = jmax
        assert n * n <= self.BASE and jmax <= 6
        keys = [np.zeros(1, np.int64)]
        ndim = [np.zeros(1, np.int64)]
        for j in range(1, jmax + 1):
            if 2 * j > n:
                break
            subs = np.array(list(itertools.combinations(range(n), 2 * j)), dtype=np.int64)
            pms = np.array(perfect_matchings(range(2 * j)), dtype=np.int64)       # (P, j, 2)
            a = subs[:, pms[:, :, 0]]            # (S, P, j)
            b = subs[:, pms[:, :, 1]]
            keys.append(self._key(a.reshape(-1, j), b.reshape(-1, j)))
            ndim.append(np.full(keys[-1].shape, j))
        keys = np.concatenate(keys)
        ndim = np.concatenate(ndim)
        order = np.argsort(keys)
        self.keys = keys[order]
        self.key_ndim = ndim[order]
        assert (np.diff(self.keys) > 0).all()
        nk = len(self.keys)
        label = np.arange(nk)
        # decode pairs once
        A, B = self._decode(self.keys, self.key_ndim)
        if absorb is not None:
            ca = min(absorb) * n + max(absorb)
            code = A * n + B
            has = (code == ca) & (A != B)
            # drop the absorbed dimer
            A2 = np.where(has, 0, A)
            B2 = np.where(has, 0, B)
            k2 = self._key_padded(A2, B2)
            label = np.minimum(label, np.searchsorted(self.keys, k2))
        for g in group.arr:
            g = np.asarray(g, dtype=np.int64)
            k2 = self._key_padded(np.where(A != B, g[A], 0), np.where(A != B, g[B], 0))
            img = np.searchsorted(self.keys, k2)
            assert (self.keys[img] == k2).all()
            label = np.minimum(label, label[img])
        # repeat until the labels are constant on orbits (the absorbed dimer and the group interact)
        imgs = []
        for g in group.arr:
            g = np.asarray(g, dtype=np.int64)
            k2 = self._key_padded(np.where(A != B, g[A], 0), np.where(A != B, g[B], 0))
            imgs.append(np.searchsorted(self.keys, k2))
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
        self.rep_key = self.keys[reps]
        self.rep_ndim = self.key_ndim[reps]
        self.orbit_size = np.bincount(var, minlength=self.nvar)
        assert self.rep_key[0] == 0 and var[0] == 0
        if verbose:
            print("MomentSpace: %d points, <= %d dimers: %d matchings, %d variables" % (n, jmax, nk, self.nvar))

    def _key(self, a, b):
        """a, b: (R, j) arrays with pairs in any order; returns canonical int64 keys"""
        lo = np.minimum(a, b)
        hi = np.maximum(a, b)
        code = np.sort(lo * self.n + hi, axis=1)
        w = self.BASE ** np.arange(code.shape[1], dtype=np.int64)
        return (code * w).sum(axis=1)

    def _key_padded(self, a, b):
        """like _key but entries with a == b (code 0 after masking) are padding"""
        lo = np.minimum(a, b)
        hi = np.maximum(a, b)
        code = np.where(lo != hi, lo * self.n + hi, 0)
        code = np.sort(code, axis=1)
        # move zeros (padding) to the end: sort descending positions of nonzero
        nz = (code > 0)
        cnt = nz.sum(axis=1)
        J = code.shape[1]
        shift = J - cnt
        col = (np.arange(J)[None, :] + shift[:, None])
        valid = col < J
        col = np.where(valid, col, 0)
        packed = np.where(valid, np.take_along_axis(code, col, axis=1), 0)
        w = self.BASE ** np.arange(J, dtype=np.int64)
        return (packed * w).sum(axis=1)

    def _decode(self, keys, ndim):
        J = max(1, self.jmax)
        A = np.zeros((len(keys), J), np.int64)
        B = np.zeros((len(keys), J), np.int64)
        k = keys.copy()
        for t in range(J):
            c = k % self.BASE
            k //= self.BASE
            A[:, t] = c // self.n
            B[:, t] = c % self.n
        return A, B

    def rep_pairs(self, v):
        A, B = self._decode(self.rep_key[[v]], None)
        return [(int(a), int(b)) for a, b in zip(A[0], B[0]) if a != b]

    def vars_of(self, a, b):
        """variable index of matchings given by pair arrays (R, j)"""
        if a.shape[1] == 0:
            return np.zeros(len(a), np.int64)
        k = self._key(a, b)
        pos = np.searchsorted(self.keys, k)
        assert (self.keys[np.minimum(pos, len(self.keys) - 1)] == k).all()
        return self.var_of_key[pos]

    # ---- expectation of permutations as sparse rows over the variables
    def expand(self, P, chunk=4000):
        """P: (B, n) permutations of the points.  Returns scipy CSR (B, nvar): <U_p> = row . m"""
        import scipy.sparse as sp
        P = np.asarray(P, dtype=np.int64)
        Bn, n = P.shape
        moved = P != np.arange(n)[None, :]
        ks = moved.sum(axis=1)
        rows, cols, vals = [], [], []
        for k in np.unique(ks):
            sel = np.nonzero(ks == k)[0]
            if 2 * (k // 2) > 2 * self.jmax:
                raise ValueError("support %d needs more than jmax=%d dimers" % (k, self.jmax))
            if k == 0:
                rows.append(sel); cols.append(np.zeros(len(sel), np.int64)); vals.append(np.ones(len(sel)))
                continue
            T = tables(int(k))
            for c0 in range(0, len(sel), chunk):
                s = sel[c0:c0 + chunk]
                Pk = P[s]
                sup = np.sort(np.where(moved[s], np.arange(n)[None, :], n), axis=1)[:, :k]
                rank = np.zeros((len(s), n + 1), np.int64)
                np.put_along_axis(rank, sup, np.broadcast_to(np.arange(k), sup.shape), axis=1)
                loc = np.take_along_axis(rank, np.take_along_axis(Pk, sup, axis=1), axis=1)
                x = expand_local(loc)                                   # (b, I_k)
                for j, (tsel, pairs) in T.by_j.items():
                    if j == 0:
                        v = np.zeros((len(s), 1), np.int64)
                    else:
                        a = sup[:, pairs[:, :, 0].reshape(-1)]
                        b = sup[:, pairs[:, :, 1].reshape(-1)]
                        v = self.vars_of(a.reshape(-1, j), b.reshape(-1, j)).reshape(len(s), len(tsel))
                    xv = x[:, tsel]
                    nz = np.abs(xv) > 1e-13
                    rr = np.broadcast_to(s[:, None], xv.shape)
                    rows.append(rr[nz]); cols.append(v[nz]); vals.append(xv[nz])
        M = sp.coo_matrix((np.concatenate(vals), (np.concatenate(rows), np.concatenate(cols))),
                          shape=(Bn, self.nvar)).tocsr()
        M.sum_duplicates()
        return M
