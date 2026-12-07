#!/usr/bin/env python3
"""Batched transfer steps for edc.umps.vumps and edc.umps.excitations: the per-label products of one layer as two
batched matrix products on zero-padded stacks, with the layout change between them folded into one precomputed
gather.  Five device launches per step instead of a few per label.

Why: on one H100 the infinite YC8 problems up to D ~ 1000 are launch-bound, not arithmetic-bound (YC8, D = 60: one
mixed transfer step 1.1 ms, of which the products are microseconds); the transfer steps are the inner loop of every
linear solve for the environments (VUMPS and the excitations).

    LeftTransfer(T, left, right, ket_flat, ubra_flat, n_out)    new_j = U_bra_j^T  m2u(E_i K_i)_j
    RightTransfer(T, left, right, bra_flat, uket_flat, n_out)   new_i = Bra_i  u2m(U_ket_j F_j^T)_i^T
        .apply(env_flat) -> flat array of the new environment

T is the PlanDev of the plan in which the intermediate tensor lives; `left` lists per left label i of T
(index, env offset, rows a_i, inner k_i, ket or bra offset, C_i, output offset for RightTransfer, its rows b_i),
`right` per right label j (index, U offset of the bra or ket in its own layout, R_j, its columns, env offset or output
offset, columns e_j).  The index maps come from running T's own layout kernels on index arrays, so they are exact.
Tests: test_umps_gpu.py and test_uexc_gpu.py compare with the per-label loops."""
import numpy as np
import cupy as cp


def _maps(T):
    """u_of_m[x] = M-layout position held by U-layout position x; m_of_u its inverse (T.m2u is a pure gather)."""
    u = T.m2u(cp.arange(T.n, dtype=cp.float64)).astype(cp.int64); m = cp.empty(T.n, dtype=cp.int64); m[u] = cp.arange(T.n, dtype=cp.int64)
    return cp.asnumpy(u), cp.asnumpy(m)


def _pad_index(blocks, rmax, cmax, transpose=False):
    """Gather index (len(blocks), rmax, cmax) into a flat array: blocks = [(offset, rows, cols)], -1 for padding.
    transpose: the stack holds the transposed blocks."""
    idx = np.full((len(blocks), rmax, cmax), -1, dtype=np.int64)
    for s, (o, r, c) in enumerate(blocks):
        if r and c:
            blk = o + np.arange(r*c, dtype=np.int64).reshape(r, c)
            if transpose:
                idx[s, :c, :r] = blk.T
            else:
                idx[s, :r, :c] = blk
    return idx


def _take(flat, idx):
    """flat[idx] with -1 -> 0, idx a device int64 array of any shape."""
    ext = cp.concatenate([flat, cp.zeros(1, dtype=flat.dtype)]); return ext[idx]


class _Scatter:
    """Padded stack (n, rmax, cmax) -> blocks of a flat array of length n_out."""
    def __init__(self, blocks, rmax, cmax, n_out):
        src = []; dst = []
        for s, (o, r, c) in enumerate(blocks):
            if r and c:
                src.append((s*rmax*cmax + np.arange(r)[:, None]*cmax + np.arange(c)[None, :]).ravel()); dst.append(o + np.arange(r*c, dtype=np.int64))
        self.src = cp.asarray(np.concatenate(src) if src else np.zeros(0, np.int64)); self.dst = cp.asarray(np.concatenate(dst) if dst else np.zeros(0, np.int64)); self.n_out = n_out

    def __call__(self, pad):
        out = cp.zeros(max(1, self.n_out), dtype=pad.dtype); out[self.dst] = pad.ravel()[self.src]; return out


class LeftTransfer:
    """new_j = U_bra_j^T m2u(E_i K_i)_j.
    left:  (i, env offset, a_i rows of E, k_i columns of E = rows of K, K offset, C_i)
    right: (j, U_bra offset, R_j, d_j columns of U_bra, output offset, e_j columns of T's U block)"""
    def __init__(self, T, left, right, ket_flat=None, ubra_flat=None, n_out=0):
        p = T.p; u_of_m, _ = _maps(T); left = [x for x in left if x[2] and x[3] and x[5]]; right = [x for x in right if x[2] and x[3] and x[5]]
        self.ok = bool(left and right)
        if not self.ok:
            self.n_out = n_out; return
        amax = max(x[2] for x in left); kmax = max(x[3] for x in left); cmax = max(x[5] for x in left); rmax = max(x[2] for x in right); dmax = max(x[3] for x in right); emax = max(x[5] for x in right)
        self.Eidx = cp.asarray(_pad_index([(x[1], x[2], x[3]) for x in left], amax, kmax))
        self.Kidx = cp.asarray(_pad_index([(x[4], x[3], x[5]) for x in left], kmax, cmax))
        slot = {x[0]: s for s, x in enumerate(left)}; Mpos = np.full(T.n, -1, dtype=np.int64)          # M position of T -> index in the padded product
        for x in left:
            i, a, C = x[0], x[2], x[5]; Mpos[int(p.Moff[i]):int(p.Moff[i])+a*C] = slot[i]*amax*cmax + (np.arange(a)[:, None]*cmax + np.arange(C)[None, :]).ravel()
        G = np.full((len(right), rmax, emax), -1, dtype=np.int64)
        for s, x in enumerate(right):
            j, R, e = x[0], x[2], x[5]; upos = int(p.Uoff[j]) + np.arange(R*e, dtype=np.int64); G[s, :R, :e] = Mpos[u_of_m[upos]].reshape(R, e)
        self.G = cp.asarray(G); self.UTidx = cp.asarray(_pad_index([(x[1], x[2], x[3]) for x in right], dmax, rmax, transpose=True))
        self.scatter = _Scatter([(x[4], x[3], x[5]) for x in right], dmax, emax, n_out); self.n_out = n_out
        if ket_flat is not None:
            self.load(ket_flat, ubra_flat)

    def load(self, ket_flat, ubra_flat):
        """The fixed tensors (they change in every VUMPS iteration, the index maps do not)."""
        if self.ok:
            self.K = _take(ket_flat, self.Kidx); self.UT = _take(ubra_flat, self.UTidx)
        return self

    def apply(self, env):
        if not self.ok:
            return cp.zeros(max(1, self.n_out), dtype=env.dtype)
        P = cp.matmul(_take(env, self.Eidx), self.K); U = _take(P.ravel(), self.G); return self.scatter(cp.matmul(self.UT, U))


class RightTransfer:
    """new_i = Bra_i u2m(U_ket_j F_j^T)_i^T.
    right: (j, U_ket offset, R_j, k_j columns of U_ket = columns of F, F offset, e_j rows of F = columns of T's U block)
    left:  (i, bra offset, b_i rows of Bra, C_i, output offset, a_i rows of T's M block)"""
    def __init__(self, T, left, right, bra_flat=None, uket_flat=None, n_out=0):
        p = T.p; _, m_of_u = _maps(T); left = [x for x in left if x[2] and x[3] and x[5]]; right = [x for x in right if x[2] and x[3] and x[5]]
        self.ok = bool(left and right)
        if not self.ok:
            self.n_out = n_out; return
        rmax = max(x[2] for x in right); kmax = max(x[3] for x in right); emax = max(x[5] for x in right); bmax = max(x[2] for x in left); cmax = max(x[3] for x in left); amax = max(x[5] for x in left)
        self.Ukidx = cp.asarray(_pad_index([(x[1], x[2], x[3]) for x in right], rmax, kmax))
        self.Fidx = cp.asarray(_pad_index([(x[4], x[5], x[3]) for x in right], kmax, emax, transpose=True))
        slot = {x[0]: s for s, x in enumerate(right)}; Upos = np.full(T.n, -1, dtype=np.int64)          # U position of T -> index in the padded product
        for x in right:
            j, R, e = x[0], x[2], x[5]; Upos[int(p.Uoff[j]):int(p.Uoff[j])+R*e] = slot[j]*rmax*emax + (np.arange(R)[:, None]*emax + np.arange(e)[None, :]).ravel()
        G = np.full((len(left), cmax, amax), -1, dtype=np.int64)                                       # the transposed M blocks (C_i x a_i)
        for s, x in enumerate(left):
            i, C, a = x[0], x[3], x[5]; mpos = int(p.Moff[i]) + np.arange(a*C, dtype=np.int64); G[s, :C, :a] = Upos[m_of_u[mpos]].reshape(a, C).T
        self.G = cp.asarray(G); self.Braidx = cp.asarray(_pad_index([(x[1], x[2], x[3]) for x in left], bmax, cmax))
        self.scatter = _Scatter([(x[4], x[2], x[5]) for x in left], bmax, amax, n_out); self.n_out = n_out
        if bra_flat is not None:
            self.load(bra_flat, uket_flat)

    def load(self, bra_flat, uket_flat):
        if self.ok:
            self.Bra = _take(bra_flat, self.Braidx); self.Uk = _take(uket_flat, self.Ukidx)
        return self

    def apply(self, env):
        if not self.ok:
            return cp.zeros(max(1, self.n_out), dtype=env.dtype)
        O = cp.matmul(self.Uk, _take(env, self.Fidx)); return self.scatter(cp.matmul(self.Bra, _take(O.ravel(), self.G)))
