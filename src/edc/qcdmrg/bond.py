"""Bond labels (n_up, n_down, k) of the MPS, the sectors reachable from both ends, and the offset tables of the block-sparse
site tensors, two-site wavefunctions and environments (all vectorized; the loops over blocks run in kernels_cpu.c)."""
import numpy as np

from .model import site_charges


def excl(sizes):
    """Exclusive prefix sums (int64) and the total."""
    s = np.asarray(sizes, dtype=np.int64).ravel()
    o = np.zeros(len(s), dtype=np.int64)
    if len(s):
        np.cumsum(s[:-1], out=o[1:])
    return o, int(s.sum())


class Space:
    """The label table of one sector: code (n_up (N_down+1) + n_down) N_c + k for 0 <= n_up <= N_up, 0 <= n_down <= N_down."""

    def __init__(self, mom, nup, ndn, q, kp_site):
        self.mom, self.Nu, self.Nd, self.q = mom, int(nup), int(ndn), int(q)
        self.Nc = mom.n
        self.size = (self.Nu+1)*(self.Nd+1)*self.Nc
        self.K = len(kp_site)
        self.sq = [site_charges(int(k), mom) for k in kp_site]        # (4, 3) charges of each site
        self.allowed, self.cap = self._reach()

    def code(self, nu, nd, k):
        nu, nd, k = np.broadcast_arrays(np.asarray(nu, dtype=np.int64), np.asarray(nd, dtype=np.int64), np.asarray(k, dtype=np.int64))
        ok = (nu >= 0) & (nu <= self.Nu) & (nd >= 0) & (nd <= self.Nd)
        return np.where(ok, (nu*(self.Nd+1)+nd)*self.Nc + k, -1)

    def decode(self, codes):
        codes = np.asarray(codes, dtype=np.int64)
        k = codes % self.Nc; rest = codes // self.Nc
        return rest // (self.Nd+1), rest % (self.Nd+1), k

    def _reach(self):
        """Labels reachable from the vacuum and from the target at every cut, and min(#left states, #right states)."""
        K, big = self.K, 1e300
        nu, nd, k = self.decode(np.arange(self.size))
        fwd = [None]*(K+1); bwd = [None]*(K+1)
        v = np.zeros(self.size); v[self.code(0, 0, 0)] = 1.0; fwd[0] = v
        for p in range(K):
            w = np.zeros(self.size)
            for s in range(4):
                c = self.code(nu+self.sq[p][s, 0], nd+self.sq[p][s, 1], self.mom.add[k, self.sq[p][s, 2]])
                ok = (c >= 0) & (fwd[p] > 0)
                np.add.at(w, c[ok], fwd[p][ok])
            fwd[p+1] = np.minimum(w, big)
        v = np.zeros(self.size); v[self.code(self.Nu, self.Nd, self.q)] = 1.0; bwd[K] = v
        for p in range(K-1, -1, -1):
            w = np.zeros(self.size)
            for s in range(4):
                c = self.code(nu+self.sq[p][s, 0], nd+self.sq[p][s, 1], self.mom.add[k, self.sq[p][s, 2]])
                ok = c >= 0
                w[ok] += bwd[p+1][c[ok]]
            bwd[p] = np.minimum(w, big)
        allowed, cap = [], []
        for c in range(K+1):
            ok = (fwd[c] > 0) & (bwd[c] > 0)
            allowed.append(np.nonzero(ok)[0].astype(np.int64))
            cap.append(np.minimum(fwd[c], bwd[c])[ok])
        if len(allowed[K]) != 1:
            raise ValueError('the target sector is empty')
        return allowed, cap

    def bond(self, codes, dims):
        return Bond(self, codes, dims)

    def full(self, c):
        """Every allowed label of cut c with dimension 1 (a lookup table for the middle bond of a split)."""
        return Bond(self, self.allowed[c], np.ones(len(self.allowed[c]), dtype=np.int64))


class Bond:
    """Labels of one cut (sorted codes, every dimension > 0) with a lookup from code to index."""

    def __init__(self, space, codes, dims):
        codes = np.asarray(codes, dtype=np.int64); dims = np.asarray(dims, dtype=np.int64)
        o = np.argsort(codes); codes, dims = codes[o], dims[o]
        keep = dims > 0
        self.space, self.codes, self.dims = space, np.ascontiguousarray(codes[keep]), np.ascontiguousarray(dims[keep])
        self.n = len(self.codes)
        self.nu, self.nd, self.k = space.decode(self.codes)
        self.table = np.full(space.size, -1, dtype=np.int32)
        self.table[self.codes] = np.arange(self.n, dtype=np.int32)

    def find(self, nu, nd, k):
        c = self.space.code(nu, nd, k)
        return np.where(c >= 0, self.table[np.maximum(c, 0)], -1).astype(np.int32)

    def shift(self, q, sign=1):
        """Index of label + sign q for every charge row of q (n, 3) and every label: (n, self.n), -1 if absent."""
        q = np.asarray(q, dtype=np.int64).reshape(-1, 3)
        mom = self.space.mom
        dk = q[:, 2:3] if sign > 0 else mom.neg[q[:, 2:3]]
        return self.find(self.nu[None, :]+sign*q[:, 0:1], self.nd[None, :]+sign*q[:, 1:2], mom.add[self.k[None, :], dk])


class SiteLayout:
    """Blocks (l, s) -> r of one site tensor: offset off[4 l + s] (-1 if absent), right[4 l + s], left[4 r + s]."""

    def __init__(self, bl, br, sq):
        mom = bl.space.mom
        r = br.find(bl.nu[:, None]+sq[None, :, 0], bl.nd[:, None]+sq[None, :, 1], mom.add[bl.k[:, None], sq[None, :, 2]])
        ok = r >= 0
        size = np.where(ok, bl.dims[:, None]*br.dims[np.maximum(r, 0)], 0)
        off, self.size = excl(size)
        off[~ok.ravel()] = -1
        self.off = off
        self.right = np.ascontiguousarray(np.where(ok, r, -1).ravel(), dtype=np.int32)
        left = np.full((br.n, 4), -1, dtype=np.int32)
        li, si = np.nonzero(ok)
        left[r[li, si], si] = li
        self.left = np.ascontiguousarray(left.ravel())
        self.bl, self.br = bl, br


class ThetaLayout:
    """Blocks (l, s1, s2) -> r of a two-site wavefunction between cuts p and p+2: off[16 l + 4 s1 + s2], right label."""

    def __init__(self, bl, br, sq1, sq2):
        mom = bl.space.mom
        dnu = sq1[:, None, 0]+sq2[None, :, 0]; dnd = sq1[:, None, 1]+sq2[None, :, 1]; dk = mom.add[sq1[:, None, 2], sq2[None, :, 2]]
        r = br.find(bl.nu[:, None, None]+dnu[None], bl.nd[:, None, None]+dnd[None], mom.add[bl.k[:, None, None], dk[None]])
        r = r.reshape(bl.n, 16)
        ok = r >= 0
        cols = np.where(ok, br.dims[np.maximum(r, 0)], 0).astype(np.int64)
        off, self.size = excl(np.where(ok, bl.dims[:, None], 0)*cols)
        off[~ok.ravel()] = -1
        self.off, self.cols = off, np.ascontiguousarray(cols.ravel())
        self.right = np.ascontiguousarray(np.where(ok, r, -1).ravel(), dtype=np.int32)
        self.nt = 16*bl.n
        self.bl, self.br, self.sq1, self.sq2 = bl, br, sq1, sq2


class EnvLayout:
    """Environment blocks (channel, ket label): bra = ket + charge, off[ch n + ket] (-1 if absent); inv[ch n + bra] = the
    ket of a bra (label - charge), -1 if absent."""

    def __init__(self, bond, q):
        self.memo = _shifts(bond, q)                                   # label-only tables, shared by equal labels
        bra, self.inv = self.memo['bra'], self.memo['inv']
        ok = bra >= 0
        size = np.where(ok, bond.dims[np.maximum(bra, 0)]*bond.dims[None, :], 0)
        off, self.size = excl(size)
        off[~ok.ravel()] = -1
        self.off = off
        self.bra = bra.ravel()
        self.nch, self.bond = len(q), bond


def _shifts(bond, q):
    """A dict with bra = bond.shift(q, +1) and inv = bond.shift(q, -1).ravel() (int32), kept per (labels, charges) in a
    small cache on the Space (a sweep meets the same labels at a cut again and again); users add their own label-only
    tables to it (never write into its arrays)."""
    q = np.ascontiguousarray(q, dtype=np.int64)
    cache = bond.space.__dict__.setdefault('_shift_cache', {})
    key = (bond.codes.tobytes(), q.tobytes())
    hit = cache.pop(key, None)
    if hit is None:
        hit = dict(bra=np.ascontiguousarray(bond.shift(q, +1), dtype=np.int32),
                   inv=np.ascontiguousarray(bond.shift(q, -1).ravel(), dtype=np.int32))
        while len(cache) >= 2*(bond.space.K+1):
            cache.pop(next(iter(cache)))
    cache[key] = hit
    return hit


def group_offsets(keys, sizes, nkeys):
    """For flat keys (-1 = none) and sizes: the offset of every item inside its key's group (items in order) and the
    total of every key."""
    keys = np.asarray(keys, dtype=np.int64).ravel(); sizes = np.asarray(sizes, dtype=np.int64).ravel()
    ok = keys >= 0
    tot = np.bincount(keys[ok], weights=sizes[ok], minlength=nkeys).astype(np.int64)
    start, _ = excl(tot)
    idx = np.nonzero(ok)[0]
    o = np.argsort(keys[idx], kind='stable'); idx = idx[o]
    cs, _ = excl(sizes[idx])
    within = np.full(len(keys), -1, dtype=np.int64)
    within[idx] = cs - start[keys[idx]]
    return within, tot


class SplitLayout:
    """The matrices of a two-site split at the middle cut: for each middle label m, rows (l, s1) and columns (s2, r)."""

    def __init__(self, th, mid):
        bl, br, sq1, sq2 = th.bl, th.br, th.sq1, th.sq2
        mom = bl.space.mom
        self.mid = mid
        self.mrow = mid.find(bl.nu[:, None]+sq1[None, :, 0], bl.nd[:, None]+sq1[None, :, 1],
                             mom.add[bl.k[:, None], sq1[None, :, 2]]).ravel()          # (l, s1) -> m
        self.mcol = mid.find(br.nu[:, None]-sq2[None, :, 0], br.nd[:, None]-sq2[None, :, 1],
                             mom.add[br.k[:, None], mom.neg[sq2[None, :, 2]]]).ravel()  # (r, s2) -> m
        self.rowoff, self.rows = group_offsets(self.mrow, np.repeat(bl.dims, 4), mid.n)
        self.coloff, self.cols = group_offsets(self.mcol, np.repeat(br.dims, 4), mid.n)
        self.present = np.nonzero((self.rows > 0) & (self.cols > 0))[0]
        r, c = self.rows[self.present], self.cols[self.present]
        k = np.minimum(r, c)
        self.k = k
        self.aoff, self.asize = excl(r*c)
        self.uoff, self.usize = excl(r*k)
        self.soff, self.ssize = excl(k)
        self.voff, self.vsize = excl(k*c)
        self.slot = np.full(mid.n, -1, dtype=np.int64); self.slot[self.present] = np.arange(len(self.present))
