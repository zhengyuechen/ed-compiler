#!/usr/bin/env python3
"""Couplings two layers apart in the GPU layer DMRG (needed for tori: with the layers in fold order every closing bond
skips one layer).  stage 6; the frozen engines are not changed, this module subclasses them.

The CPU engine (edc.dmrg.layer.py) already has these couplings: a term X_t on layer r-1 and Y_t on layer r+1 passes layer r
untouched, and the product with the effective Hamiltonian of layer r gets (through_half in its C code)
    out_jt += S^th_jt . PRfar_jt,       S^th_jt block t, row slab s = QLfar_t[it] . (row slab s of U_js),
QL = the projected right stack of the left bond (its far columns, coefficients included), PR = the left stack of the right
bond (its far rows); the environments Q, P themselves are grown by the C library.  Here:
  ProductFar   eg.Product / ProductG (grouped cuBLAS for the near terms, frozen v3g) plus the through term on the device as
               two grouped cuBLAS calls: (A) every (jt, t, s) block of S^th (beta 0, the blocks do not overlap; blocks no
               problem writes stay zero), (B) one product per right label oT_jt = S^th_jt PRfar_jt; then oT goes to the
               M layout and is added to the near part.
  DMRGFar      version 0 of the GPU back end (eg.DMRGGPU: layer solves on the device, moves and environments on the host by
               the C library, which handles the far terms) with ProductFar.
Problems with equal sizes and leading dimensions share one group of the grouped call."""
import time, ctypes, math
import numpy as np
import cupy as cp
import edc.dmrg.layer as ed
import edc.dmrg.gpu as eg
import edc.dmrg.gpu as e3g
import far_lists
import edc.dmrg.gpu as e2
import edc.dmrg.gpu as e3


class GroupedLD:
    """One cublasDgemmGroupedBatched call for row-major blocks given by device pointers and row strides:
    problems = int64 array (n x 9) of (ptrA, ldA, ptrB, ldB, ptrC, ldC, m, n, k), C (m x n) = alpha A (m x k) B (k x n) + beta C.
    groups = None: one problem per group (as edc.dmrg.gpu.Grouped); groups = group sizes of problems already sorted so that
    each group has one (m, n, k, ldA, ldB, ldC, alpha) -- the far term has tens of thousands of equal small products, and
    batching them per shape measured 2.7 x faster (0.29 against 0.78 s per sweep, 48 sites, D = 600).
    The sort is done once per plan (_far)."""
    def __init__(self, problems, beta, alpha=None, groups=None):
        assert e3g._cublas() is not None, 'cublasDgemmGroupedBatched not found'
        A = np.asarray(problems, dtype=np.int64).reshape(-1, 9); al = np.ones(len(A)) if alpha is None else np.asarray(alpha, dtype=np.float64)
        self.n = n = len(A)
        if not n:
            return
        gs = np.ones(n, np.int32) if groups is None else np.asarray(groups, dtype=np.int32); first = np.concatenate([[0], np.cumsum(gs)[:-1]]).astype(np.int64)
        i32 = lambda x: np.ascontiguousarray(x, dtype=np.int32); G = A[first]                # column-major: (m', n', k') = (n, m, k), A' = B, B' = A
        self.ng = len(gs)
        self.h = dict(ta=np.zeros(self.ng, np.int32), tb=np.zeros(self.ng, np.int32), m=i32(G[:, 7]), nn=i32(G[:, 6]), k=i32(G[:, 8]), lda=i32(G[:, 3]), ldb=i32(G[:, 1]),
                      ldc=i32(G[:, 5]), alpha=np.ascontiguousarray(al[first]), beta=np.full(self.ng, float(beta)), gs=i32(gs))
        self.Ap = cp.asarray(A[:, 2].astype(np.uint64)); self.Bp = cp.asarray(A[:, 0].astype(np.uint64)); self.Cp = cp.asarray(A[:, 4].astype(np.uint64))
        self.flops = 2.0*float((A[:, 6]*A[:, 7]*A[:, 8]).sum())

    def __call__(self):
        if not self.n:
            return
        h = self.h; P = lambda a: ctypes.c_void_p(a.ctypes.data)
        st = e3g._LIB.cublasDgemmGroupedBatched(ctypes.c_void_p(cp.cuda.device.get_cublas_handle()), P(h['ta']), P(h['tb']), P(h['m']), P(h['nn']), P(h['k']), P(h['alpha']),
                                                ctypes.c_void_p(self.Ap.data.ptr), P(h['lda']), ctypes.c_void_p(self.Bp.data.ptr), P(h['ldb']), P(h['beta']),
                                                ctypes.c_void_p(self.Cp.data.ptr), P(h['ldc']), self.ng, P(h['gs']))
        if st != 0:
            raise RuntimeError(f'cublasDgemmGroupedBatched returned {st}')


def _by_shape(A, alpha=None):
    """Problems sorted by (m, n, k, ldA, ldB, ldC, alpha) with the group sizes; empty problems dropped.  Plans are new after
    every move, so this runs once per move: two packed integer keys and one lexsort (np.unique over rows was the slow part)."""
    A = np.asarray(A, dtype=np.int64).reshape(-1, 9); al = np.ones(len(A)) if alpha is None else np.asarray(alpha, dtype=np.float64)
    keep = (A[:, 6] > 0) & (A[:, 7] > 0) & (A[:, 8] > 0); A, al = A[keep], al[keep]
    if not len(A):
        return A, al, np.zeros(0, np.int32)
    assert A[:, [6, 7, 8]].max() < 1 << 20 and A[:, [1, 3, 5]].max() < 1 << 21, 'shape keys overflow'
    k1 = (A[:, 6] << 40) | (A[:, 7] << 20) | A[:, 8]; k2 = (A[:, 1] << 42) | (A[:, 3] << 21) | A[:, 5]
    o = np.lexsort((al, k2, k1)); A, al, k1, k2 = A[o], al[o], k1[o], k2[o]
    cut = np.concatenate([[True], (k1[1:] != k1[:-1]) | (k2[1:] != k2[:-1]) | (al[1:] != al[:-1])])
    return A, al, np.diff(np.concatenate([np.nonzero(cut)[0], [len(A)]])).astype(np.int32)


def _far(p):
    """Per plan, made once (as edc.dmrg.gpu._pdev): the layouts and the far-term problems as element offsets from base 0."""
    F = getattr(p, '_far', None)
    if F is None:
        lay = far_lists.layout(p); layq = far_lists.layout_left(p)
        A, B = far_lists.problems(p, lay, 0, 0, 0, 0, 0, d=1) if p.c.NTH else (np.zeros((0, 9), np.int64), np.zeros((0, 9), np.int64))
        Aq, alq = far_lists.thl_problems(p, layq, 0, 0, 0, d=1)
        A, _, gA = _by_shape(A); B, _, gB = _by_shape(B); Aq, alq, gq = _by_shape(Aq, alq)
        F = p._far = dict(lay=lay, layq=layq, A=A, B=B, Aq=Aq, alq=alq, gA=gA, gB=gB, gq=gq)
    return F


def _at(rel, bases):
    """Problems with absolute pointers: column 0, 2, 4 = base + 8 x offset (FP64); the other columns as they are."""
    out = rel.copy()
    for col, b in zip((0, 2, 4), bases):
        out[:, col] = b + 8*rel[:, col]
    return out


class ProductFar(e3g.ProductG):
    """sync (class attribute, default True): synchronise the device at every timing point, as the frozen engines do; with
    False the timing points only read the host clock and record nothing (the device runs ahead until a value is needed on
    the host).  direct (default True): the far part is added to the result by u2m_add directly (no second n-vector)."""
    sync = True; direct = True

    def _t(self, key, t0):
        if self.sync:
            return super()._t(key, t0)
        return time.perf_counter()

    def _slabs(self, nl, nr):
        """S^L, S^R and the far block S^th share one block of device memory (as edc.dmrg.gpu for S^L and S^R): in
        apply() S^L is read only by the left products, S^R is written in full before the right products, and S^th is used
        after both and cleared before its use; the moves rebuild S^R or S^L before reading them."""
        self._shared = cp.empty(max(nl, nr, getattr(self, '_nsb', 0), 1))
        return self._shared[:nl], self._shared[:nr]

    def __init__(self, eng, r, prof):
        p = eng.plan[r]; nth = p.c.NTH
        self._nsb = int(_far(p)['lay']['Sboff'][-1]) if nth else 0
        p.c.NTH = 0                                                    # the base classes refuse far terms; the near part is theirs
        try:
            super().__init__(eng, r, prof)
        finally:
            p.c.NTH = nth
        self.nth = nth
        if not nth:
            return
        t0 = time.perf_counter(); S = p.c.S; NTRp, NTLq, NNR, NNL = p.c.NTRp, p.c.NTLq, p.c.NNR, p.c.NNL
        self.Q = cp.asarray(eng.Q[r]); self.P = cp.asarray(eng.P[r+1]); self.oT = cp.zeros(self.n); self.Ot = None if self.direct else cp.empty(self.n)
        F = _far(p); lay = F['lay']
        nsb = max(1, int(lay['Sboff'][-1]))
        self.Sb = self._shared[:nsb] if hasattr(self, '_shared') else cp.zeros(nsb)   # engines frozen before the _slabs hook: a block of its own
        probA = _at(F['A'], (self.Q.data.ptr, self.U.data.ptr, self.Sb.data.ptr)); probB = _at(F['B'], (self.Sb.data.ptr, self.P.data.ptr, self.oT.data.ptr))
        self.gA = GroupedLD(probA, 0.0, groups=F['gA']); self.gB = GroupedLD(probB, 0.0, groups=F['gB'])
        self._t('upload far', t0)

    def apply(self, v):
        out = super().apply(v)                                         # near terms; leaves the U layout of v in self.U
        if not self.nth:
            return out
        i32, i64 = np.int32, np.int64; t = time.perf_counter()
        self.Sb.fill(0.0); self.gA(); self.gB(); t = self._t('gemm far', t)
        if self.direct:                                                # u2m_add adds into its target: straight into the result
            eg._launch('u2m_add', self.n, (self.oT, out, i64(self.n), i32(self.nL), i32(self.S), self.Moff, self.C, self.cumc, self.mr, self.Uoff, self.DR, self.rst))
        else:
            self.Ot.fill(0.0)
            eg._launch('u2m_add', self.n, (self.oT, self.Ot, i64(self.n), i32(self.nL), i32(self.S), self.Moff, self.C, self.cumc, self.mr, self.Uoff, self.DR, self.rst))
            out += self.Ot
        self._t('layout far', t)
        return out


class DMRGFar(eg.DMRGGPU):
    """Version 0 of the GPU back end with the far terms: layer solves on the device (ProductFar), moves and environments
    on the host (edc.dmrg.layer's C library, which grows the far parts Q, P of the environments)."""
    version = 'dmrg-solve-far'

    def solve(self, r, tol=1e-6, maxit=40):
        saved = eg.Product; eg.Product = ProductFar
        try:
            return super().solve(r, tol, maxit)
        finally:
            eg.Product = saved


def hv_check(eng, seed=1):
    """For every layer r (the centre moved from left to right without solving or expanding): the product with the effective
    Hamiltonian of one random vector, on the device (ProductFar) and by the host C library (heff, far terms included).
    Returns per layer: max |difference| / max |host result|, and whether the layer has far terms.  The engine must be fresh
    from a sweep (centre on layer 0)."""
    rng = np.random.default_rng(seed); out = []
    for r in range(eng.n):
        p = eng.plan[r]; v = rng.standard_normal(p.size); host = np.zeros(p.size); U = np.empty(p.size); oU = np.empty(p.size)
        LH, GL, RH, GR, QL, PR = (ed._p(a) for a in (eng.LH[r], eng.GL[r], eng.RH[r+1], eng.GR[r+1], eng.Q[r], eng.P[r+1]))
        eng.lib.heff(p.ref, LH, GL, RH, GR, QL, PR, ed._p(v), ed._p(host), ed._p(U), ed._p(oU))
        dev = cp.asnumpy(ProductFar(eng, r, {}).apply(cp.asarray(v)))
        out.append(dict(layer=r, size=p.size, far_terms=int(p.c.NTH), relative_difference=float(np.abs(dev - host).max()/max(1e-300, np.abs(host).max()))))
        if r < eng.n - 1:
            eng.move_right(r, max(eng.bond_sizes()), 0.0)
    return out


# ---------------------------------------------------------------- environments on the device, far parts included
def grow_left_far(eng, r, p, Md):
    """As edc.dmrg.gpu.grow_left_dev, plus the far parts (grow_left of edc.dmrg.layer.py): returns LH[r+1] (p.RHoff), GL[r+1]
    (p.GLoffR: per right label D_j x WRp_j = the first wn_j columns of QF, then U_j^T S^th_j) and Q[r+1] = QF (p.QoffR:
    D_j x WR_j, the operators X of this layer with their coefficients)."""
    model, tables = eng.model, eng.tables; LH, GL = cp.asarray(eng.LH[r]), cp.asarray(eng.GL[r])
    T = e3._pdev(p); n = p.size; phi = cp.zeros(n); hasL = model.site_ls[r] >= 0 and r > 0; hasR = model.site_rs[r] >= 0 and r < model.n-1
    SL = T.sl(Md, tables.L[model.site_ls[r]]) if hasL else None
    for i in range(p.nL):
        Di, Ci, W = int(p.DL[i]), int(p.C[i]), int(p.WL[i])
        if not (Di and Ci):
            continue
        a, b = int(p.Moff[i]), int(p.Moff[i+1]); Mi = Md[a:b].reshape(Di, Ci); out = phi[a:b].reshape(Di, Ci)
        if r > 0:
            cp.matmul(LH[int(p.LHoff[i]):int(p.LHoff[i+1])].reshape(Di, Di), Mi, out=out)
        if W and hasL:
            out += GL[int(p.GLoff[i]):int(p.GLoff[i+1])].reshape(Di, W) @ SL[int(T.SLoff_h[i]):int(T.SLoff_h[i+1])].reshape(W, Ci)
    U = T.m2u(Md); pU = T.m2u(phi); T.hr_add(U, pU, tables.H[model.site_kind[r]])
    LHn = cp.zeros(max(1, int(p.RHoff[-1]))); QF = cp.zeros(max(1, int(p.QoffR[-1]))); GLn = cp.zeros(max(1, int(p.GLoffR[-1])))
    SR = T.sr(U, e2._scaled(model)[1][model.site_rs[r]]) if hasR else None
    F = _far(p); lay = F['lay']; wn = lay['wn']
    if p.c.NTH:
        Sb = cp.zeros(max(1, int(lay['Sboff'][-1]))); Qd = cp.asarray(eng.Q[r]); GroupedLD(_at(F['A'], (Qd.data.ptr, U.data.ptr, Sb.data.ptr)), 0.0, groups=F['gA'])()
    for j in range(p.nR):
        Dj, Rj, W, Wp = int(p.DR[j]), int(p.R[j]), int(p.WR[j]), int(p.WRp[j])
        if not (Dj and Rj):
            continue
        a, b = int(p.Uoff[j]), int(p.Uoff[j+1]); Uj = U[a:b].reshape(Rj, Dj); H = Uj.T @ pU[a:b].reshape(Rj, Dj)
        LHn[int(p.RHoff[j]):int(p.RHoff[j+1])] = (0.5*(H + H.T)).ravel()
        G = GLn[int(p.GLoffR[j]):int(p.GLoffR[j+1])].reshape(Dj, Wp) if Wp else None
        if W and hasR:
            Qj = Uj.T @ SR[int(T.SRoff_h[j]):int(T.SRoff_h[j+1])].reshape(Rj, W); QF[int(p.QoffR[j]):int(p.QoffR[j+1])] = Qj.ravel()
            w = int(min(wn[j], W, Wp))
            if w:
                G[:, :w] = Qj[:, :w]
        if p.c.NTH and Wp > wn[j]:
            Wt = int(lay['WTH'][j]); G[:, int(wn[j]):] = Uj.T @ Sb[int(lay['Sboff'][j]):int(lay['Sboff'][j+1])].reshape(Rj, Wt)
    return LHn, GLn, QF


def grow_right_far(eng, r, p, Md):
    """As edc.dmrg.gpu.grow_right_dev, plus the far parts (grow_right of edc.dmrg.layer.py): returns RH[r] (p.LHoff), GR[r]
    (p.GRoffL: per left label WLq_i x D_i = the first wnq_i rows of PF, then S^thL_i M_i^T) and P[r] = PF (p.PoffL)."""
    model, tables = eng.model, eng.tables; RH, GR = cp.asarray(eng.RH[r+1]), cp.asarray(eng.GR[r+1])
    T = e3._pdev(p); n = p.size; U = T.m2u(Md); oU = cp.zeros(n); hasL = model.site_ls[r] >= 0 and r > 0; hasR = model.site_rs[r] >= 0 and r < model.n-1
    SR = T.sr(U, tables.R[model.site_rs[r]]) if hasR else None
    for j in range(p.nR):
        Dj, Rj, W = int(p.DR[j]), int(p.R[j]), int(p.WR[j])
        if not (Dj and Rj):
            continue
        a, b = int(p.Uoff[j]), int(p.Uoff[j+1]); Uj = U[a:b].reshape(Rj, Dj); out = oU[a:b].reshape(Rj, Dj)
        if r < model.n-1:
            cp.matmul(Uj, RH[int(p.RHoff[j]):int(p.RHoff[j+1])].reshape(Dj, Dj), out=out)
        if W and hasR:
            out += SR[int(T.SRoff_h[j]):int(T.SRoff_h[j+1])].reshape(Rj, W) @ GR[int(p.GRoff[j]):int(p.GRoff[j+1])].reshape(W, Dj)
    T.hr_add(U, oU, tables.H[model.site_kind[r]]); phi = cp.zeros(n); T.u2m_add(oU, phi)
    RHn = cp.zeros(max(1, int(p.LHoff[-1]))); PF = cp.zeros(max(1, int(p.PoffL[-1]))); GRn = cp.zeros(max(1, int(p.GRoffL[-1])))
    SLs = T.sl(Md, e2._scaled(model)[0][model.site_ls[r]]) if hasL else None
    F = _far(p); layq = F['layq']; wnq = layq['wnq']
    if p.c.NTH:
        Sbq = cp.zeros(max(1, int(layq['Sbqoff'][-1]))); PR = cp.asarray(eng.P[r+1]); GroupedLD(_at(F['Aq'], (Md.data.ptr, PR.data.ptr, Sbq.data.ptr)), 0.0, F['alq'], groups=F['gq'])()
    for i in range(p.nL):
        Di, Ci, W, Wq = int(p.DL[i]), int(p.C[i]), int(p.WL[i]), int(p.WLq[i])
        if not (Di and Ci):
            continue
        a, b = int(p.Moff[i]), int(p.Moff[i+1]); Mi = Md[a:b].reshape(Di, Ci); H = phi[a:b].reshape(Di, Ci) @ Mi.T
        RHn[int(p.LHoff[i]):int(p.LHoff[i+1])] = (0.5*(H + H.T)).ravel()
        G = GRn[int(p.GRoffL[i]):int(p.GRoffL[i+1])].reshape(Wq, Di) if Wq else None
        if W and hasL:
            Pi = SLs[int(T.SLoff_h[i]):int(T.SLoff_h[i+1])].reshape(W, Ci) @ Mi.T; PF[int(p.PoffL[i]):int(p.PoffL[i+1])] = Pi.ravel()
            w = int(min(wnq[i], W, Wq))
            if w:
                G[:w] = Pi[:w]
        if p.c.NTH and Wq > wnq[i]:
            Wt = int(layq['WTHq'][i]); G[int(wnq[i]):] = Sbq[int(layq['Sbqoff'][i]):int(layq['Sbqoff'][i+1])].reshape(Wt, Ci) @ Mi.T
    return RHn, GRn, PF


class DMRGFar3(e3g.DMRGGPU3g):
    """Version 3g of the GPU back end (solves, moves, environments on the device; grouped products) with the far terms:
    ProductFar in the solves, grow_left_far / grow_right_far for the environments.  The constructors of versions 2 and 3
    are repeated here without version 2's refusal of far couplings; the start is grown on the host as in version 2."""
    version = 'dmrg-grouped-far'

    def __init__(self, model, nup, K=0, D0=2, seed=0):
        eg.DMRGGPU1b.__init__(self, model, nup, K, D0, seed)           # host start (C library, far terms included)
        for lst in (self.LH, self.GL, self.RH, self.GR, self.Q, self.P):
            for r in range(len(lst)):
                if lst[r] is not None:
                    lst[r] = cp.asarray(lst[r])
        self._env_dev = True; cp.random.seed(seed)
        self.M = [cp.asarray(m) if m is not None else None for m in self.M]

    free_pool = True; krylov = 40; krylov_fallback = (24, 16)             # as edc.dmrg.gpu (version gr2): free blocks back before every solve
                                                                       # and move and after every sweep; smaller Krylov reserve on out-of-memory
    def _free(self):
        if self.free_pool:
            cp.get_default_memory_pool().free_all_blocks()

    def solve(self, r, tol=1e-6, maxit=None):
        first = maxit or self.krylov; caps = [first] + [k for k in self.krylov_fallback if k < first]
        saved = eg.Product; eg.Product = ProductFar
        try:
            for i, cap in enumerate(caps):
                self._free()
                try:
                    return e3.DMRGGPU3.solve(self, r, tol, cap)
                except cp.cuda.memory.OutOfMemoryError:
                    if i == len(caps) - 1:
                        raise
                    self.oom = getattr(self, 'oom', []) + [dict(layer=int(r), reserve=int(cap))]
        finally:
            eg.Product = saved

    far_expand = False                                                 # True: the sketch also gets the far terms passing this layer (measured: <= 2e-3, mostly 1e-4, at 48 sites)

    def move_right(self, r, Dmax, alpha, cutoff=1e-12):
        """edc.dmrg.gpu.DMRGGPU3.move_right line by line, with one addition: the expansion directions of right label j are
        random + S^R_j Om + (with far_expand) S^th_j Om' -- the far terms that pass this layer (X on layer r-1, Y on r+1,
        S^th from the product's own problem lists), which the near stack S^R does not contain.  S^R and S^th share one
        block, so the S^R parts are taken first."""
        self._free()
        if not (self.far_expand and getattr(self._dev[1], 'nth', 0)):
            return super().move_right(r, Dmax, alpha, cutoff)
        rr, H, x = self._dev; self._dev = None; assert rr == r and not self.host
        p = self.plan[r]; md = self.model; t0 = time.perf_counter(); i32, i64 = np.int32, np.int64
        kv = self._sketch(p.DR, p.WR, p.R-p.DR, alpha, int(p.DR.sum()) < Dmax); Ud = H.to_u(x); sk = bool(kv.any()) and H.hasR
        if sk:
            ptr, ein, ev = H.tR
            eg._launch('sr_build', H.SR.size, (Ud, H.SR, i64(H.SR.size), i32(H.nR), i32(H.S), i32(H.NTR), H.SRoff, H.WRg, H.DR,
                                               H.srcR, H.wstR, H.rst, H.cumr, H.Uoff, ptr, ein, ev))
        Bs = {}
        for j in np.nonzero((p.R > 0) & (p.DR+kv > 0))[0]:
            Rj, w, W = int(p.R[j]), int(kv[j]), int(p.WR[j])
            if w:
                B = cp.random.standard_normal((Rj, w))*(self.random/math.sqrt(Rj))
                if sk and W:
                    B += (H.SR[int(H.SRoff_h[j]):int(H.SRoff_h[j+1])].reshape(Rj, W) @ cp.random.standard_normal((W, w)))*(1.0/math.sqrt(w))
                Bs[j] = B
        if Bs:                                                         # the far terms passing this layer: S^th of the solved tensor
            lay = _far(p)['lay']; H.Sb.fill(0.0); H.gA()
            for j, B in Bs.items():
                Wt = int(lay['WTH'][j])
                if Wt:
                    B += (H.Sb[int(lay['Sboff'][j]):int(lay['Sboff'][j+1])].reshape(int(p.R[j]), Wt) @ cp.random.standard_normal((Wt, B.shape[1])))*(1.0/math.sqrt(B.shape[1]))
        blocks = {}
        for j in np.nonzero((p.R > 0) & (p.DR+kv > 0))[0]:
            Rj, Dj = int(p.R[j]), int(p.DR[j]); A = Ud[int(p.Uoff[j]):int(p.Uoff[j+1])].reshape(Rj, Dj)
            blocks[j] = cp.concatenate([A, alpha*Bs[j]], axis=1) if j in Bs else A
        self._acc('mv_sketch', t0); res = self._factor_all(blocks)
        keep = self._keep({j: v[1] for j, v in res.items()}, Dmax, cutoff)
        pn = self.plan[r+1]; Mn = self.M[r+1]; old = p.DR.copy(); new = np.zeros_like(old)
        for j, k in keep.items():
            new[j] = k
        t = time.perf_counter(); self.bond[r+1].dims[:] = new; p2 = ed.Plan(md, r, self.bond[r], self.bond[r+1]); pn2 = ed.Plan(md, r+1, self.bond[r+1], self.bond[r+2])
        t = self._acc('mv_plans', t); out, kept = self._assemble(res, new, np.where(pn.C > 0, old, 0))
        U2 = cp.zeros(p2.size); Mn2 = cp.zeros(pn2.size)
        for j, (Uk, Cm) in out.items():
            U2[int(p2.Uoff[j]):int(p2.Uoff[j+1])] = Uk.ravel()
            if Cm is not None:
                Mn2[int(pn2.Moff[j]):int(pn2.Moff[j+1])] = (Cm @ Mn[int(pn.Moff[j]):int(pn.Moff[j+1])].reshape(int(old[j]), int(pn.C[j]))).ravel()
        M2 = cp.zeros(p2.size); e3._pdev(p2).u2m_add(U2, M2); Mn2 /= cp.linalg.norm(Mn2)
        self._acc('mv_assemble', t); del res, out, blocks, H, x, Ud, U2, Bs
        self.stats['truncation'] += max(0.0, 1.0-kept); self.stats['t_svd'] += time.perf_counter()-t0
        self.plan[r] = p2; self.M[r] = M2; self.plan[r+1] = pn2; self.M[r+1] = Mn2
        t0 = time.perf_counter(); self._grow_left(r); self.stats['t_env'] += time.perf_counter()-t0

    def move_left(self, r, Dmax, alpha, cutoff=1e-12):
        """edc.dmrg.gpu.DMRGGPU3.move_left with the mirror addition: the directions of left label i get
        Om' S^thL_i, the far terms passing this layer seen from the right (thl problems of _far, with P[r+1])."""
        self._free()
        if not (self.far_expand and getattr(self._dev[1], 'nth', 0)):
            return super().move_left(r, Dmax, alpha, cutoff)
        rr, H, x = self._dev; self._dev = None; assert rr == r and not self.host
        p = self.plan[r]; md = self.model; t0 = time.perf_counter(); i32, i64 = np.int32, np.int64
        kv = self._sketch(p.DL, p.WL, p.C-p.DL, alpha, int(p.DL.sum()) < Dmax); sk = bool(kv.any()) and H.hasL
        if sk:
            ptr, ein, ev = H.tL
            eg._launch('sl_build', H.SL.size, (x, H.SL, i64(H.SL.size), i32(H.nL), i32(H.S), i32(H.NTL), H.SLoff, H.C, H.DL,
                                               H.srcL, H.wstL, H.cst, H.cumc, H.Moff, ptr, ein, ev))
        Bs = {}
        for i in np.nonzero((p.C > 0) & (p.DL+kv > 0))[0]:
            Ci, w, W = int(p.C[i]), int(kv[i]), int(p.WL[i])
            if w:
                B = cp.random.standard_normal((w, Ci))*(self.random/math.sqrt(Ci))
                if sk and W:
                    B += (cp.random.standard_normal((w, W)) @ H.SL[int(H.SLoff_h[i]):int(H.SLoff_h[i+1])].reshape(W, Ci))*(1.0/math.sqrt(w))
                Bs[i] = B
        if Bs:
            F = _far(p); layq = F['layq']; Sbq = cp.zeros(max(1, int(layq['Sbqoff'][-1]))); PR = cp.asarray(self.P[r+1])
            GroupedLD(_at(F['Aq'], (x.data.ptr, PR.data.ptr, Sbq.data.ptr)), 0.0, F['alq'], groups=F['gq'])()
            for i, B in Bs.items():
                Wt = int(layq['WTHq'][i])
                if Wt:
                    B += (cp.random.standard_normal((B.shape[0], Wt)) @ Sbq[int(layq['Sbqoff'][i]):int(layq['Sbqoff'][i+1])].reshape(Wt, int(p.C[i])))*(1.0/math.sqrt(B.shape[0]))
            del Sbq
        blocks = {}
        for i in np.nonzero((p.C > 0) & (p.DL+kv > 0))[0]:
            Ci, Di = int(p.C[i]), int(p.DL[i]); A = x[int(p.Moff[i]):int(p.Moff[i+1])].reshape(Di, Ci)
            if i in Bs:
                A = cp.concatenate([A, alpha*Bs[i]], axis=0)
            blocks[i] = cp.ascontiguousarray(A.T)
        self._acc('mv_sketch', t0); res = self._factor_all(blocks)
        keep = self._keep({i: v[1] for i, v in res.items()}, Dmax, cutoff)
        pp = self.plan[r-1]; old = p.DL.copy(); new = np.zeros_like(old)
        for i, k in keep.items():
            new[i] = k
        t = time.perf_counter(); self.bond[r].dims[:] = new; p2 = ed.Plan(md, r, self.bond[r], self.bond[r+1]); pp2 = ed.Plan(md, r-1, self.bond[r-1], self.bond[r])
        t = self._acc('mv_plans', t); Up = e3._pdev(pp).m2u(self.M[r-1]); out, kept = self._assemble(res, new, np.where(pp.R > 0, old, 0))
        M2 = cp.zeros(p2.size); Up2 = cp.zeros(pp2.size)
        for i, (Uk, Cm) in out.items():
            M2[int(p2.Moff[i]):int(p2.Moff[i+1])] = cp.ascontiguousarray(Uk.T).ravel()
            if Cm is not None:
                Up2[int(pp2.Uoff[i]):int(pp2.Uoff[i+1])] = (Up[int(pp.Uoff[i]):int(pp.Uoff[i+1])].reshape(int(pp.R[i]), int(old[i])) @ Cm.T).ravel()
        Mp2 = cp.zeros(pp2.size); e3._pdev(pp2).u2m_add(Up2, Mp2); Mp2 /= cp.linalg.norm(Mp2)
        self._acc('mv_assemble', t); del res, out, blocks, H, x, Up, Up2, Bs
        self.stats['truncation'] += max(0.0, 1.0-kept); self.stats['t_svd'] += time.perf_counter()-t0
        self.plan[r] = p2; self.M[r] = M2; self.plan[r-1] = pp2; self.M[r-1] = Mp2
        t0 = time.perf_counter(); self._grow_right(r); self.stats['t_env'] += time.perf_counter()-t0

    def sweep(self, Dmax, alpha, tol=1e-6, noise=0.0):
        self.peak = 0; E = super().sweep(Dmax, alpha, tol, noise); self._free()
        return E

    def _grow_left(self, r):
        if not getattr(self, '_env_dev', False):
            return ed.DMRG._grow_left(self, r)
        t = time.perf_counter(); self.LH[r+1], self.GL[r+1], self.Q[r+1] = grow_left_far(self, r, self.plan[r], cp.asarray(self.M[r])); self._acc('env_device', t)

    def _grow_right(self, r):
        if not getattr(self, '_env_dev', False):
            return ed.DMRG._grow_right(self, r)
        t = time.perf_counter(); self.RH[r], self.GR[r], self.P[r] = grow_right_far(self, r, self.plan[r], cp.asarray(self.M[r])); self._acc('env_device', t)


def env_check(eng, D):
    """eng: a version-0 engine (DMRGFar: environments on the host, grown by the C library) fresh from a sweep.  For every
    layer, the device growth (grow_left_far, then grow_right_far on the way back) against the C library's, from the same
    tensor and environments: largest |difference| / largest |host value| of LH, GL, Q and of RH, GR, P."""
    out = []
    def host_left(r):
        p = eng.plan[r]; M = eng.M[r]; lib = eng.lib; U = np.empty(p.size); phi = np.zeros(p.size); pU = np.empty(p.size)
        lib.left_half(p.ref, ed._p(eng.LH[r]), ed._p(eng.GL[r]), ed._p(M), ed._p(phi)); lib.m2u(p.ref, ed._p(M), ed._p(U)); lib.m2u(p.ref, ed._p(phi), ed._p(pU)); lib.hr_u(p.ref, ed._p(U), ed._p(pU))
        GL = np.zeros(max(1, int(p.GLoffR[-1]))); LH = np.zeros(max(1, int(p.RHoff[-1]))); Q = np.zeros(max(1, int(p.QoffR[-1])))
        lib.grow_left(p.ref, ed._p(U), ed._p(pU), ed._p(eng.Q[r]), ed._p(GL), ed._p(p.GLoffR), ed._p(LH), ed._p(p.RHoff), ed._p(Q), ed._p(p.QoffR))
        return LH, GL, Q
    def host_right(r):
        p = eng.plan[r]; M = eng.M[r]; lib = eng.lib; U = np.empty(p.size); oU = np.empty(p.size); phi = np.empty(p.size)
        lib.m2u(p.ref, ed._p(M), ed._p(U)); lib.right_half(p.ref, ed._p(eng.RH[r+1]), ed._p(eng.GR[r+1]), ed._p(U), ed._p(oU)); lib.hr_u(p.ref, ed._p(U), ed._p(oU)); lib.u2m(p.ref, ed._p(oU), ed._p(phi), 0)
        GR = np.zeros(max(1, int(p.GRoffL[-1]))); RH = np.zeros(max(1, int(p.LHoff[-1]))); P = np.zeros(max(1, int(p.PoffL[-1])))
        lib.grow_right(p.ref, ed._p(M), ed._p(phi), ed._p(eng.P[r+1]), ed._p(GR), ed._p(p.GRoffL), ed._p(RH), ed._p(p.LHoff), ed._p(P), ed._p(p.PoffL))
        return RH, GR, P
    rel = lambda d, h: float(np.abs(cp.asnumpy(d)[:h.size] - h).max()/max(1e-300, np.abs(h).max())) if h.size and np.abs(h).max() > 0 else 0.0
    for r in range(eng.n - 1):
        h = host_left(r); d = grow_left_far(eng, r, eng.plan[r], cp.asarray(eng.M[r]))
        out.append(dict(direction='left', layer=r, far_terms=int(eng.plan[r].c.NTH), LH=rel(d[0], h[0]), GL=rel(d[1], h[1]), Q=rel(d[2], h[2])))
        eng.move_right(r, D, 0.0)
    for r in range(eng.n - 1, 0, -1):
        h = host_right(r); d = grow_right_far(eng, r, eng.plan[r], cp.asarray(eng.M[r]))
        out.append(dict(direction='right', layer=r, far_terms=int(eng.plan[r].c.NTH), RH=rel(d[0], h[0]), GR=rel(d[1], h[1]), P=rel(d[2], h[2])))
        eng.move_left(r, D, 0.0)
    return out
