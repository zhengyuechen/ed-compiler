#!/usr/bin/env python3
"""Momentum-resolved excitations on a uniform state of edc.umps.vumps, on the GPU: the plane-wave
(quasiparticle) ansatz

    |Phi_p(B)> = sum_n exp(i p n) sum_l | ... A_L A_L [B_l on layer l of cell n] A_R A_R ... >

with the excitation carrying sigma = (change of S_z, change of K around the cylinder); p = momentum per unit cell.

    ex = ExcitationGPU(psi, sigma)          psi: converged edc.umps.vumps.UniformGPU
    w, X, info = ex.lowest(p, k=2)          the k lowest excitation energies at cell momentum p (above the background)

How the charge fits the engine.  Labels are those of everything to the left of a bond, so right of the excitation the
ket's labels are shifted by sigma.  MPSKit.jl (read 2026-11-25) carries the charge on an extra one-dimensional leg of X;
here the same thing is a choice of bonds: every cell bond gets ONE label list (the labels of the background and the
same labels shifted by sigma) with two sets of sizes, D (background) and D_s(j) = D(j - sigma).  Three plans per layer
of the engine's ordinary kind then hold everything:
    PN (D, D)     A_L, A_R, A_C, the background environments
    PS (D_s, D_s) A_R relabelled: the ket right of the excitation
    PX (D, D_s)   B (left labels neutral, right labels shifted) and every mixed product
so the engine's slab kernels (layer operators, coupling stacks, layout changes) and one cuBLAS product per label do all
the work, as in the finite DMRG.  Mixed environments pair the bra's label j with the ket's label j (blocks D x D_s).

Gauge: B is kept orthogonal to A_L (A_L^T B = 0 per right label) by projection instead of an explicit null-space basis
V_L (which would need R_j^2 numbers per label: tens of GB on a ring layer of YC8 at D ~ 1000).  The operator solved is
P H P + shift (1 - P); the norm of the plane wave is |B|^2.

B-environments (left: B somewhere to the left; right: B somewhere to the right), with the phases exp(-+ i p) per cell:
one linear problem per sum, (1 - phase T_mixed) X = b, solved by GMRES on the device in every application (as MPSKit).
Energies are measured from E_ref = <A_C|H_AC|A_C>.

Tests: test_uexc_gpu.py (against explore/kagome_inf/uexc.py: ladder, YC4; complex momenta included)."""
import time
import numpy as np
import cupy as cp
import edc.dmrg.layer as ed
import edc.dmrg.gpu as eg
import edc.dmrg.gpu as e2
import edc.umps.vumps as ug
import edc.dmrg.gpu as e3g
import edc.umps.batch as ub
import edc.umps.group as ugr
import edc.umps.slab as us
import edc.umps.excitations_dist as dist

_off = ug._off


# ---------------------------------------------------------------- real kernels on possibly complex arrays
def _re(a):
    return cp.ascontiguousarray(a.real)


def _im(a):
    return cp.ascontiguousarray(a.imag)


def _cplx(f, x):
    """f (real and linear) applied to a complex array: real and imaginary parts written into one complex array."""
    a = f(_re(x)); out = cp.empty(a.shape, dtype=cp.complex128); out.real[...] = a; del a; out.imag[...] = f(_im(x)); return out


def m2u(T, M):
    return _cplx(T.m2u, M) if cp.iscomplexobj(M) else T.m2u(M)


def u2m(T, U):
    def one(x):
        out = cp.zeros(T.n); T.u2m_add(x, out); return out
    return one(_re(U)) + 1j*one(_im(U)) if cp.iscomplexobj(U) else one(U)


def sl(T, M, table):
    return _cplx(lambda x: T.sl(x, table), M) if cp.iscomplexobj(M) else T.sl(M, table)


def sr(T, U, table):
    return _cplx(lambda x: T.sr(x, table), U) if cp.iscomplexobj(U) else T.sr(U, table)


def hr(T, U, table):
    """H_layer U (U layout) as a new array."""
    def one(x):
        out = cp.zeros(T.n); T.hr_add(x, out, table); return out
    return one(_re(U)) + 1j*one(_im(U)) if cp.iscomplexobj(U) else one(U)


def lowest_thick(apply, n, k, dtype, tol=1e-8, maxit=600, seed=0, start=None, project=None, cycle=80, keep=None):
    """The k lowest eigenpairs of a Hermitian device operator together: thick-restart Lanczos (Wu and Simon, SIAM J.
    Matrix Anal. Appl. 22, 602 (2000); the Krylov-Schur restart of ARPACK-type solvers).  At most `cycle` basis vectors;
    at a restart the `keep` lowest Ritz vectors and the residual direction are kept (the projected matrix becomes an
    arrowhead), so a short cycle (merged-layer B at large D, where memory allows only ~13 vectors) does not throw away
    the Krylov information as a restart from one Ritz vector does.  Full re-orthogonalisation; the projected matrix is
    built from the full overlap column, so it stays exact after restarts.  maxit = total operator products.
    Returns (values, vectors, info) as lowest(): info[0] carries all products."""
    rng = cp.random.default_rng(seed); cplx = np.issubdtype(dtype, np.complexfloating)
    if n <= max(k+2, 64):                                                 # tiny problems (decoupled ladder): dense (the operator moves directions outside the projection up)
        A = cp.stack([apply(e) for e in cp.eye(n, dtype=dtype)]).T; A = 0.5*(A + A.conj().T); w, U = cp.linalg.eigh(A); w = cp.asnumpy(w); kq = min(k, n)
        return w[:kq].copy(), [U[:, q] for q in range(kq)], [dict(level=q, applications=n if q == 0 else 0, residual=0.0) for q in range(kq)]
    m = int(min(cycle, n)); keep = int(min(max(k+1, (m+1)//2), m-2)) if keep is None else int(keep); assert m >= k+2, 'cycle too short'
    v = start if start is not None else rng.standard_normal(n) + (1j*rng.standard_normal(n) if cplx else 0)
    v = v.astype(dtype)
    if project is not None:
        v = project(v)
    V = cp.empty((m, n), dtype=dtype); V[0] = v/cp.linalg.norm(v); H = np.zeros((m, m), dtype=np.complex128 if cplx else np.float64)
    j = 0; its = 0; theta = None; resid = None; Y = None
    while True:
        w = apply(V[j]); its += 1
        h = V[:j+1].conj() @ w; w = w - V[:j+1].T @ h; h2 = V[:j+1].conj() @ w; w = w - V[:j+1].T @ h2      # twice: full re-orthogonalisation
        h = cp.asnumpy(h + h2); H[:j+1, j] = h; H[j, :j+1] = h.conj(); b = float(cp.linalg.norm(w)); kk = j+1
        Hs = 0.5*(H[:kk, :kk] + H[:kk, :kk].conj().T); theta, Y = np.linalg.eigh(Hs); kq = min(k, kk)
        resid = b*np.abs(Y[kk-1, :kq]) if b > 0 else np.zeros(kq)
        done = kk >= k and np.all(resid < tol*np.maximum(1.0, np.abs(theta[:kq])))
        if done or b < 1e-13 or its >= maxit or kk == n:
            break
        if kk < m:
            V[kk] = w/b; H[kk, :] = 0; H[:, kk] = 0; j = kk
            continue
        # thick restart: keep the `keep` lowest Ritz vectors, then the residual direction
        Yk = cp.asarray(Y[:, :keep].astype(dtype)); step = max(1, (1 << 27)//max(1, m))       # in column chunks: no second m x n block
        for a in range(0, n, step):
            V[:keep, a:a+step] = Yk.T @ V[:kk, a:a+step]
        V[keep] = w/b; H[:] = 0; H[np.arange(keep), np.arange(keep)] = theta[:keep]
        H[keep, :keep] = b*Y[kk-1, :keep].conj(); H[:keep, keep] = b*Y[kk-1, :keep]; j = keep
        cp.get_default_memory_pool().free_all_blocks()
    kq = min(k, kk); X = cp.asarray(Y[:, :kq].astype(dtype)).T @ V[:kk]; del V; cp.get_default_memory_pool().free_all_blocks()
    X = X/cp.linalg.norm(X, axis=1, keepdims=True)
    info = [dict(level=q, applications=its if q == 0 else 0, residual=float(resid[q])) for q in range(kq)]
    return theta[:kq].copy(), [X[q] for q in range(kq)], info


def lowest(apply, n, k, dtype, tol=1e-8, maxit=300, seed=0, start=None, project=None, deflate=100.0, cycle=80):
    """The k lowest eigenpairs of a Hermitian device operator: Lanczos with full re-orthogonalisation, restarted from
    the Ritz vector every `cycle` steps (memory: cycle vectors, not maxit), for the lowest level; then again with the
    levels found moved up by `deflate` (a projection would give them eigenvalue 0, and rounding brings them back into
    the Krylov space as a spurious lowest level: seen at p = 0 on the ladder).  maxit = total products per level."""
    rng = cp.random.default_rng(seed); found = []; vals = []; info = []
    for q in range(k):
        Q = cp.stack(found) if found else None

        def op(v):
            w = apply(v)
            if Q is not None:
                w = w + deflate*(Q.T @ (Q.conj() @ v))
            return w
        v = start if (start is not None and q == 0) else rng.standard_normal(n) + (1j*rng.standard_normal(n) if np.issubdtype(dtype, np.complexfloating) else 0)
        v = v.astype(dtype)
        if project is not None:
            v = project(v)
        if Q is not None:
            v = v - Q.T @ (Q.conj() @ v)
        v = v/cp.linalg.norm(v); its = 0; E = None; res = np.inf
        while its < maxit:
            m = min(cycle, n, maxit-its); V = cp.empty((m, n), dtype=dtype); V[0] = v; al = []; be = []; kk = 1; y = np.array([1.0])
            for it in range(m):
                w = op(V[it]); its += 1; a = float(cp.real(cp.vdot(V[it], w))); al.append(a); w = w - a*V[it]
                if be:
                    w = w - be[-1]*V[it-1]
                w = w - V[:kk].T @ (V[:kk].conj() @ w); b = float(cp.linalg.norm(w))
                ev, S = np.linalg.eigh(np.diag(al) + np.diag(be, 1) + np.diag(be, -1)); E = float(ev[0]); y = S[:, 0]; res = b*abs(y[-1])
                if res < tol*max(1.0, abs(E)) or b < 1e-13 or kk == m:
                    break
                be.append(b); V[kk] = w/b; kk += 1
            v = cp.asarray(y[:kk].astype(dtype)) @ V[:kk]; v = v/cp.linalg.norm(v); del V
            cp.get_default_memory_pool().free_all_blocks()             # cached blocks of many sizes piled up to 60 GB in complex runs (YC8, D = 240)
            if res < tol*max(1.0, abs(E)) or kk == n:
                break
        found.append(v); vals.append(E); info.append(dict(level=q, applications=its, residual=res))
    order = np.argsort(vals)
    return np.array(vals)[order], [found[i] for i in order], info


class _SharedSlabProduct(ug.Product):
    """Products of the layers of one cell, applied one after another, share their slab buffers S^L and S^R (pure scratch:
    edc.dmrg.gpu.Product.apply returns a copy of its result).  Saves about 2 x (number of coupling terms) parameter
    vectors per extra layer (merged layers on YC8: about 20 of the 33 vectors the products held)."""
    def __init__(self, eng, r, prof, shared, bufs=None, chunked=False):
        self._shared = shared; self._bufs = bufs; self.chunked = False
        if bufs is None:
            super().__init__(eng, r, prof); return
        # edc.dmrg.gpu.Product.__init__ line by line, except that M, O, U, oU are the excitation's four shared work blocks:
        # the engine's constructor allocates four blocks of the layer size first and the subclass could only drop them
        # afterwards, which raised the peak by four layer vectors per product built
        p = self.p = eng.plan[r]; md = eng.model; tb = eng.tables; self.prof = prof; assert p.c.NTH == 0, 'couplings two layers apart'
        self.n = p.size; self.nL, self.nR, self.S = p.nL, p.nR, p.c.S; self.NTL, self.NTR = max(1, p.c.NTL), max(1, p.c.NTR)
        g = lambda a, dt: cp.asarray(np.ascontiguousarray(a, dtype=dt))
        self.DL, self.DR, self.C, self.R = (g(a, np.int32) for a in (p.DL, p.DR, p.C, p.R))
        self.cst, self.rst, self.ul, self.mr = (g(a, np.int32) for a in (p.cst, p.rst, p.ul, p.mr))
        self.cumc = g(np.cumsum(p.cw, axis=1) - p.cw, np.int32); self.cumr = g(np.cumsum(p.rh, axis=1) - p.rh, np.int32)
        self.Moff, self.Uoff = g(p.Moff, np.int64), g(p.Uoff, np.int64)
        self.srcL, self.wstL, self.srcR, self.wstR = (g(a, np.int32) for a in (p.srcL, p.wstL, p.srcR, p.wstR)); self.WRg = g(p.WR, np.int32)
        self.SLoff_h = ed._off(p.WL.astype(np.int64)*p.C); self.SRoff_h = ed._off(p.R.astype(np.int64)*p.WR)
        self.SLoff, self.SRoff = g(self.SLoff_h, np.int64), g(self.SRoff_h, np.int64)
        self.hasL = md.site_ls[r] >= 0 and r > 0; self.hasR = md.site_rs[r] >= 0 and r < md.n-1
        self.tL = tb.L[md.site_ls[r]] if self.hasL else None; self.tR = tb.R[md.site_rs[r]] if self.hasR else None; self.tH = tb.H[md.site_kind[r]]
        self.LH, self.GL, self.RH, self.GR = (cp.asarray(a) for a in (eng.LH[r], eng.GL[r], eng.RH[r+1], eng.GR[r+1]))
        n = self.n; self.Mb, self.Ob, self.U, self.oU = (b[:n] for b in bufs)
        # slabs in label ranges (edc.umps.slab) when the shared block is smaller than this layer's full stacks
        self.chunked = bool(chunked) and max(int(self.SLoff_h[-1]), int(self.SRoff_h[-1])) > shared.size
        self.SL, self.SR = (None, None) if self.chunked else self._slabs(max(1, int(self.SLoff_h[-1])), max(1, int(self.SRoff_h[-1])))
        self.left = []; self.right = []
        for i in range(p.nL):
            Di, Ci, W = int(p.DL[i]), int(p.C[i]), int(p.WL[i])
            if Di and Ci:
                a, b = int(p.Moff[i]), int(p.Moff[i+1]); st = W and self.hasL
                self.left.append((self.LH[int(p.LHoff[i]):int(p.LHoff[i+1])].reshape(Di, Di) if r > 0 else None, self.Mb[a:b].reshape(Di, Ci), self.Ob[a:b].reshape(Di, Ci),
                                  self.GL[int(p.GLoff[i]):int(p.GLoff[i+1])].reshape(Di, W) if st else None,
                                  self.SL[int(self.SLoff_h[i]):int(self.SLoff_h[i+1])].reshape(W, Ci) if st and not self.chunked else None))
        for j in range(p.nR):
            Dj, Rj, W = int(p.DR[j]), int(p.R[j]), int(p.WR[j])
            if Dj and Rj:
                a, b = int(p.Uoff[j]), int(p.Uoff[j+1]); st = W and self.hasR
                self.right.append((self.U[a:b].reshape(Rj, Dj), self.RH[int(p.RHoff[j]):int(p.RHoff[j+1])].reshape(Dj, Dj) if r < md.n-1 else None, self.oU[a:b].reshape(Rj, Dj),
                                   self.SR[int(self.SRoff_h[j]):int(self.SRoff_h[j+1])].reshape(Rj, W) if st and not self.chunked else None,
                                   self.GR[int(p.GRoff[j]):int(p.GRoff[j+1])].reshape(W, Dj) if st else None))
        # edc.dmrg.gpu.ProductG.__init__: the grouped calls on these views
        self.grouped = e3g._cublas() is not None
        if self.grouped:
            self.gL1 = e3g.Grouped([(LH, M, O) for LH, M, O, GL, SL in self.left if LH is not None], 0.0)
            self.gL2 = e3g.Grouped([(GL, SL, O) for LH, M, O, GL, SL in self.left if GL is not None], 1.0)
            self.gR1 = e3g.Grouped([(U, RH, oU) for U, RH, oU, SR, GR in self.right if RH is not None], 0.0)
            self.gR2 = e3g.Grouped([(SR, GR, oU) for U, RH, oU, SR, GR in self.right if SR is not None], 1.0)
        if self.chunked:                                                   # one grouped call per label range, on views of the shared block
            assert self.grouped, 'slabs in label ranges need the grouped calls'
            sh = shared; self.cL = []; self.cR = []
            for i0, i1, base, tot in (us.ranges(self.SLoff_h, sh.size) if self.hasL else []):
                assert tot <= sh.size, 'a single label is larger than the shared slab block'
                pr = []
                for i in range(i0, i1):
                    Di, Ci, W = int(p.DL[i]), int(p.C[i]), int(p.WL[i])
                    if Di and Ci and W:
                        a, b = int(p.Moff[i]), int(p.Moff[i+1]); s0 = int(self.SLoff_h[i]) - base
                        pr.append((self.GL[int(p.GLoff[i]):int(p.GLoff[i+1])].reshape(Di, W), sh[s0:s0+W*Ci].reshape(W, Ci), self.Ob[a:b].reshape(Di, Ci)))
                self.cL.append((i0, i1, e3g.Grouped(pr, 1.0)))
            for j0, j1, base, tot in (us.ranges(self.SRoff_h, sh.size) if self.hasR else []):
                assert tot <= sh.size, 'a single label is larger than the shared slab block'
                pr = []
                for j in range(j0, j1):
                    Dj, Rj, W = int(p.DR[j]), int(p.R[j]), int(p.WR[j])
                    if Dj and Rj and W:
                        a, b = int(p.Uoff[j]), int(p.Uoff[j+1]); s0 = int(self.SRoff_h[j]) - base
                        pr.append((sh[s0:s0+Rj*W].reshape(Rj, W), self.GR[int(p.GRoff[j]):int(p.GRoff[j+1])].reshape(W, Dj), self.oU[a:b].reshape(Rj, Dj)))
                self.cR.append((j0, j1, e3g.Grouped(pr, 1.0)))

    def apply(self, v):
        """edc.dmrg.gpu.ProductG.apply; with chunked slabs the stacks are built and used label range by label range
        (same products per label, same order: LH M first, then GL S^L; U RH first, then S^R GR)."""
        if not self.chunked:
            return super().apply(v)
        i32, i64 = np.int32, np.int64; n = self.n; self.Mb[...] = v; self.Ob.fill(0.0); self.oU.fill(0.0); sh = self._shared
        self.gL1()
        for i0, i1, gc in self.cL:
            us.sl_range(self, self.Mb, sh, self.tL, i0, i1); gc()
        eg._launch('m2u', n, (self.Mb, self.U, i64(n), i32(self.nR), i32(self.S), self.Uoff, self.DR, self.cumr, self.ul, self.Moff, self.C, self.cst))
        self.gR1()
        for j0, j1, gc in self.cR:
            us.sr_range(self, self.U, sh, self.tR, j0, j1); gc()
        ptr, ein, ev = self.tH
        eg._launch('hr_add', n, (self.U, self.oU, i64(n), i32(self.nR), i32(self.S), self.Uoff, self.DR, self.rst, self.cumr, ptr, ein, ev))
        eg._launch('u2m_add', n, (self.oU, self.Ob, i64(n), i32(self.nL), i32(self.S), self.Moff, self.C, self.cumc, self.mr, self.Uoff, self.DR, self.rst))
        return self.Ob.copy()

    def _slabs(self, nl, nr):
        return self._shared[:nl], self._shared[:nr]                    # S^L and S^R in one block too (edc.dmrg.gpu)


class _StepsG:
    """The B-environment steps and the local terms of ExcitationGPU (real arithmetic: p = 0, pi) as grouped calls on
    fixed buffers (the label loops of edc.umps.excitations replaced in the form of the engine's product).  Every
    grouped call has at most one problem per output block.  Scratch: four blocks of the largest layer, shared by the left
    step (phi, pU), the right step (oU1, phi1, oUh, phih) and the local terms (ZU, oU, Zm, o), which never overlap in
    time; the slab temporaries go to the shared slab block of the products.  Problems that read B or U_B are rebuilt per
    vector (B is a view of the current vector); all others are built once."""
    def __init__(self, ex):
        self.ex = ex; L = ex.L; G = ugr.GroupedOp; nmax = max(T.n for T in ex.TX if T is not None); g = ex.g
        self.sa, self.sb, self.sc, self.sd = (w[:nmax] for w in ex._work)                  # the excitation's shared work blocks
        self.LBb = [cp.zeros(int(ex.oLB[l][-1]) or 1) if l in ex.own else None for l in range(L)]; self.LXb = [cp.zeros(int(ex.oLX[l][-1]) or 1) if l in ex.own else None for l in range(L)]
        self.R1b = [cp.zeros(int(ex.oR1[(l+1) % L][-1]) or 1) if l in ex.own else None for l in range(L)]; self.RBb = [cp.zeros(int(ex.oR1[(l+1) % L][-1]) or 1) if l in ex.own else None for l in range(L)]
        self.RYb = [cp.zeros(int(ex.oRY[(l+1) % L][-1]) or 1) if l in ex.own else None for l in range(L)]
        self.outL = [cp.zeros(int(ex.oLB[(l+1) % L][-1]) or 1) if l in ex.own else None for l in range(L)]; self.outX = [cp.zeros(int(ex.oLX[(l+1) % L][-1]) or 1) if l in ex.own else None for l in range(L)]
        self.out1 = [cp.zeros(int(ex.oR1[l][-1]) or 1) if l in ex.own else None for l in range(L)]; self.outh = [cp.zeros(int(ex.oR1[l][-1]) or 1) if l in ex.own else None for l in range(L)]; self.outy = [cp.zeros(int(ex.oRY[l][-1]) or 1) if l in ex.own else None for l in range(L)]
        self.gr = []
        for l in range(L):
            if l not in ex.own:
                self.gr.append(None); continue
            TX = ex.TX[l]; n = TX.n; sl_ = ex._slab; VL, VR = ex.VL[l], ex.VR[l]; ARs, UAL = ex.ARs[l], ex.UAL[l]; n1 = (l+1) % L
            SLs, SRa = (sl_, sl_) if ex.lean else (ex.SLs[l], ex.SRa[l])       # lean: S^L(A_R), S^R(A_L) built into the slab block before use
            a, b, c, d = self.sa[:n], self.sb[:n], self.sc[:n], self.sd[:n]
            M = lambda X, v: X[v['X'][0]:v['X'][1]].reshape(v['Dn'], v['C'])                  # PX M-layout block (D x C)
            U = lambda X, v: X[v['X'][0]:v['X'][1]].reshape(v['R'], v['Ds'])                  # PX U-layout block (R x D_s)
            S = lambda v: ARs[v['S'][0]:v['S'][1]].reshape(v['Ds'], v['C']); A = lambda v: UAL[v['N'][0]:v['N'][1]].reshape(v['R'], v['Dn'])
            blk = lambda X, o, r, c_: X[o:o+r*c_].reshape(r, c_)
            gr = dict(
                L1=G([(blk(self.LBb[l], v['LB'], v['Dn'], v['Ds']), S(v), M(a, v), False, False) for v in VL if v['Dn'] and v['Ds']], 1.0),
                L2=None if ex.chunked else G([(blk(self.LXb[l], v['LX'], v['Dn'], v['Ws']), SLs[v['SLs'][0]:v['SLs'][1]].reshape(v['Ws'], v['C']), M(a, v), False, False) for v in VL if v['Dn'] and v['Ws']], 1.0),
                L4=None if ex.chunked else G([(g.GL[l][v['GL'][0]:v['GL'][1]].reshape(v['Dn'], v['Wn']), sl_[v['SLx'][0]:v['SLx'][1]].reshape(v['Wn'], v['C']), M(a, v), False, False) for v in VL if v['Dn'] and v['Wn']], 1.0),
                L5=G([(A(v), U(b, v), blk(self.outL[l], v['LB'], v['Dn'], v['Ds']), True, False) for v in VR if v['Dn'] and v['Ds']], 0.0),
                L6=None if ex.chunked else G([(A(v), sl_[v['SRx'][0]:v['SRx'][1]].reshape(v['R'], v['Ws']), blk(self.outX[l], v['LX'], v['Dn'], v['Ws']), True, False) for v in VR if v['Dn'] and v['Ws']], 0.0),
                R1=G([(A(v), blk(self.R1b[l], v['R1'], v['Ds'], v['Dn']), U(a, v), False, True) for v in VR if v['Dn'] and v['Ds']], 0.0),
                R2=G([(S(v), M(b, v), blk(self.out1[l], v['R1'], v['Ds'], v['Dn']), False, True) for v in VL if v['Dn'] and v['Ds']], 0.0),
                R3=G([(A(v), blk(self.RBb[l], v['R1'], v['Ds'], v['Dn']), U(c, v), False, True) for v in VR if v['Dn'] and v['Ds']], 1.0),
                R4=None if ex.chunked else G([(SRa[v['SRa'][0]:v['SRa'][1]].reshape(v['R'], v['Wn']), blk(self.RYb[l], v['RY'], v['Wn'], v['Ds']), U(c, v), False, False) for v in VR if v['Wn'] and v['Ds']], 1.0),
                R6=None if ex.chunked else G([(sl_[v['SRx'][0]:v['SRx'][1]].reshape(v['R'], v['Ws']), ex.GRs[n1][v['GRs'][0]:v['GRs'][1]].reshape(v['Ws'], v['Ds']), U(c, v), False, False) for v in VR if v['Ws'] and v['Ds']], 1.0),
                R7=G([(S(v), M(d, v), blk(self.outh[l], v['R1'], v['Ds'], v['Dn']), False, True) for v in VL if v['Dn'] and v['Ds']], 0.0),
                R8=None if ex.chunked else G([(sl_[v['SLx'][0]:v['SLx'][1]].reshape(v['Wn'], v['C']), S(v), blk(self.outy[l], v['RY'], v['Wn'], v['Ds']), False, True) for v in VL if v['Ds'] and v['Wn']], 0.0),
                C1=G([(A(v), blk(self.R1b[l], v['R1'], v['Ds'], v['Dn']), U(a, v), False, True) for v in VR if v['Dn'] and v['Ds']], 0.0),
                C2=G([(A(v), blk(self.RBb[l], v['R1'], v['Ds'], v['Dn']), U(b, v), False, True) for v in VR if v['Dn'] and v['Ds']], 1.0),
                C3=None if ex.chunked else G([(SRa[v['SRa'][0]:v['SRa'][1]].reshape(v['R'], v['Wn']), blk(self.RYb[l], v['RY'], v['Wn'], v['Ds']), U(b, v), False, False) for v in VR if v['Wn'] and v['Ds']], 1.0),
                C4=G([(blk(self.LBb[l], v['LB'], v['Dn'], v['Ds']), S(v), M(d, v), False, False) for v in VL if v['Dn'] and v['Ds']], 1.0),
                C5=None if ex.chunked else G([(blk(self.LXb[l], v['LX'], v['Dn'], v['Ws']), SLs[v['SLs'][0]:v['SLs'][1]].reshape(v['Ws'], v['C']), M(d, v), False, False) for v in VL if v['Dn'] and v['Ws']], 1.0),
                C6=G([(g.LH[l][v['LH']:v['LH']+v['Dn']**2].reshape(v['Dn'], v['Dn']), M(c, v), M(d, v), False, False) for v in VL if v['Dn']], 1.0),
                C7=None if ex.chunked else G([(g.GL[l][v['GL'][0]:v['GL'][1]].reshape(v['Dn'], v['Wn']), sl_[v['SLx'][0]:v['SLx'][1]].reshape(v['Wn'], v['C']), M(d, v), False, False) for v in VL if v['Dn'] and v['Wn']], 1.0))
            if ex.chunked:                                                 # slabs in label ranges: the nine calls that read a slab
                SB = ex._slab; GLv = lambda v: g.GL[l][v['GL'][0]:v['GL'][1]].reshape(v['Dn'], v['Wn'])
                spec = dict(
                    L2=(VL, 'L', ex.TS[l], 'SLs', lambda v: (v['Ws'], v['C']), lambda v, X: (blk(self.LXb[l], v['LX'], v['Dn'], v['Ws']), X, M(a, v), False, False) if v['Dn'] and v['Ws'] else None, 1.0),
                    L4=(VL, 'L', TX, 'SLx', lambda v: (v['Wn'], v['C']), lambda v, X: (GLv(v), X, M(a, v), False, False) if v['Dn'] and v['Wn'] else None, 1.0),
                    L6=(VR, 'R', TX, 'SRx', lambda v: (v['R'], v['Ws']), lambda v, X: (A(v), X, blk(self.outX[l], v['LX'], v['Dn'], v['Ws']), True, False) if v['Dn'] and v['Ws'] else None, 0.0),
                    R4=(VR, 'R', ex.TN[l], 'SRa', lambda v: (v['R'], v['Wn']), lambda v, X: (X, blk(self.RYb[l], v['RY'], v['Wn'], v['Ds']), U(c, v), False, False) if v['Wn'] and v['Ds'] else None, 1.0),
                    R6=(VR, 'R', TX, 'SRx', lambda v: (v['R'], v['Ws']), lambda v, X: (X, ex.GRs[n1][v['GRs'][0]:v['GRs'][1]].reshape(v['Ws'], v['Ds']), U(c, v), False, False) if v['Ws'] and v['Ds'] else None, 1.0),
                    R8=(VL, 'L', TX, 'SLx', lambda v: (v['Wn'], v['C']), lambda v, X: (X, S(v), blk(self.outy[l], v['RY'], v['Wn'], v['Ds']), False, True) if v['Ds'] and v['Wn'] else None, 0.0),
                    C3=(VR, 'R', ex.TN[l], 'SRa', lambda v: (v['R'], v['Wn']), lambda v, X: (X, blk(self.RYb[l], v['RY'], v['Wn'], v['Ds']), U(b, v), False, False) if v['Wn'] and v['Ds'] else None, 1.0),
                    C5=(VL, 'L', ex.TS[l], 'SLs', lambda v: (v['Ws'], v['C']), lambda v, X: (blk(self.LXb[l], v['LX'], v['Dn'], v['Ws']), X, M(d, v), False, False) if v['Dn'] and v['Ws'] else None, 1.0),
                    C7=(VL, 'L', TX, 'SLx', lambda v: (v['Wn'], v['C']), lambda v, X: (GLv(v), X, M(d, v), False, False) if v['Dn'] and v['Wn'] else None, 1.0))
                for name, (vl, side, T, key, shape, make, beta) in spec.items():
                    off = T.SLoff_h if side == 'L' else T.SRoff_h; lab = 'i' if side == 'L' else 'j'; parts = []
                    for i0, i1, base, tot in us.ranges(off, SB.size):
                        assert tot <= SB.size, 'a single label is larger than the shared slab block'
                        pr = [make(v, SB[v[key][0]-base:v[key][1]-base].reshape(*shape(v))) for v in vl if i0 <= v[lab] < i1]
                        parts.append((i0, i1, G([q for q in pr if q is not None], beta)))
                    gr[name] = parts
            self.gr.append(gr)
        self.key = None; self.bdep = None

    def _sop(self, l, name, T, side, src, table):
        """A call that reads a slab, with the slab built range by range into the shared block (chunked mode)."""
        build = us.sl_range if side == 'L' else us.sr_range
        for i0, i1, op in self.gr[l][name]:
            build(T, src, self.ex._slab, table, i0, i1); op()

    def load_vector(self, B, UB):
        """The problems that read B (left step: LH B) or U_B (right step: U_B RHs^T), for the current vector."""
        ex = self.ex; G = ugr.GroupedOp; g = ex.g; self.bdep = []
        for l in range(ex.L):
            if l not in ex.own:
                self.bdep.append(None); continue
            n = ex.TX[l].n; a, c = self.sa[:n], self.sc[:n]; n1 = (l+1) % ex.L
            L3 = G([(g.LH[l][v['LH']:v['LH']+v['Dn']**2].reshape(v['Dn'], v['Dn']), B[l][v['X'][0]:v['X'][1]].reshape(v['Dn'], v['C']), a[v['X'][0]:v['X'][1]].reshape(v['Dn'], v['C']), False, False)
                    for v in ex.VL[l] if v['Dn']], 1.0)
            R5 = G([(UB[l][v['X'][0]:v['X'][1]].reshape(v['R'], v['Ds']), ex.RHs[n1][v['RHs']:v['RHs']+v['Ds']**2].reshape(v['Ds'], v['Ds']), c[v['X'][0]:v['X'][1]].reshape(v['R'], v['Ds']), False, True)
                    for v in ex.VR[l] if v['Ds']], 1.0)
            self.bdep.append((L3, R5, B[l], UB[l]))

    def left(self, l, LB, LX, B, UB, transfer_only, want_open=True):
        ex = self.ex; TX = ex.TX[l]; n = TX.n; gr = self.gr[l]; phi, pU = self.sa[:n], self.sb[:n]; i32, i64 = np.int32, np.int64
        self.LBb[l][...] = LB[:self.LBb[l].size]; phi.fill(0.0); gr['L1']()
        if LX is not None and not transfer_only:
            self.LXb[l][...] = LX[:self.LXb[l].size]
            if ex.chunked:
                self._sop(l, 'L2', ex.TS[l], 'L', ex.ARs[l], ex.tL[l])
            else:
                if ex.lean:
                    ex._fill_SLs(l)
                gr['L2']()
        if B is not None:
            assert self.bdep[l][2] is B, 'load_vector first'; self.bdep[l][0]()
            if ex.chunked:
                self._sop(l, 'L4', TX, 'L', B, ex.tL[l])
            else:
                ex._sl(TX, B, ex.tL[l]); gr['L4']()
        eg._launch('m2u', n, (phi, pU, i64(n), i32(TX.nR), i32(TX.S), TX.Uoff, TX.DR, TX.cumr, TX.ul, TX.Moff, TX.C, TX.cst))
        if B is not None:
            TX.hr_add(UB, pU, ex.tH[l])
        self.outL[l].fill(0.0); gr['L5'](); out = self.outL[l].copy()
        if not want_open:
            return out, None
        return out, (self.open_left(l, UB) if B is not None else cp.zeros(int(ex.oLX[(l+1) % ex.L][-1]) or 1))

    def open_left(self, l, UB):
        ex = self.ex
        if ex.chunked:
            self.outX[l].fill(0.0); self._sop(l, 'L6', ex.TX[l], 'R', UB, ex.tRs[l]); return self.outX[l].copy()
        ex._sr(ex.TX[l], UB, ex.tRs[l]); self.outX[l].fill(0.0); self.gr[l]['L6'](); return self.outX[l].copy()

    def right(self, l, R1, RB, RY, B, UB, overlap_only):
        ex = self.ex; TX = ex.TX[l]; n = TX.n; gr = self.gr[l]; oU1, phi1, oUh, phih = self.sa[:n], self.sb[:n], self.sc[:n], self.sd[:n]
        self.R1b[l][...] = R1[:self.R1b[l].size]; oU1.fill(0.0); gr['R1']()
        if UB is not None:
            oU1 += UB
        phi1.fill(0.0); TX.u2m_add(oU1, phi1); self.out1[l].fill(0.0); gr['R2'](); out1 = self.out1[l].copy()
        if overlap_only:
            return out1, phi1.copy()
        oUh.fill(0.0); TX.hr_add(oU1, oUh, ex.tH[l])
        if RB is not None:
            self.RBb[l][...] = RB[:self.RBb[l].size]; gr['R3']()
        if RY is not None:
            self.RYb[l][...] = RY[:self.RYb[l].size]
            if ex.chunked:
                self._sop(l, 'R4', ex.TN[l], 'R', ex.UAL[l], ex.tR[l])
            else:
                if ex.lean:
                    ex._fill_SRa(l)
                gr['R4']()
        if UB is not None:
            assert self.bdep[l][3] is UB, 'load_vector first'; self.bdep[l][1]()
            if ex.chunked:
                self._sop(l, 'R6', TX, 'R', UB, ex.tR[l])
            else:
                ex._sr(TX, UB, ex.tR[l]); gr['R6']()
        if ex.chunked:
            phih.fill(0.0); TX.u2m_add(oUh, phih); self.outh[l].fill(0.0); self.outy[l].fill(0.0); gr['R7'](); self._sop(l, 'R8', TX, 'L', phi1, ex.tLs[l])
        else:
            phih.fill(0.0); TX.u2m_add(oUh, phih); ex._sl(TX, phi1, ex.tLs[l]); self.outh[l].fill(0.0); self.outy[l].fill(0.0); gr['R7'](); gr['R8']()
        return out1, self.outh[l].copy(), self.outy[l].copy()

    def right_h(self, l, RB, RY):
        """Only the RB/RY part of outh: the layer-0 B and R1 terms were already built for RY0."""
        ex = self.ex; TX = ex.TX[l]; n = TX.n; gr = self.gr[l]; oUh, phih = self.sc[:n], self.sd[:n]
        oUh.fill(0.0); self.RBb[l][...] = RB[:self.RBb[l].size]; gr['R3']()
        if RY is not None:
            self.RYb[l][...] = RY[:self.RYb[l].size]
            if ex.chunked:
                self._sop(l, 'R4', ex.TN[l], 'R', ex.UAL[l], ex.tR[l])
            else:
                if ex.lean:
                    ex._fill_SRa(l)
                gr['R4']()
        phih.fill(0.0); TX.u2m_add(oUh, phih); self.outh[l].fill(0.0); gr['R7']()
        return self.outh[l].copy()

    def local(self, l, o0, LB, LX, R1, RBh, RBY):
        """o0 = (H_layer - E_ref) B on this layer; adds the terms with B to the left and to the right; returns the layer's output."""
        ex = self.ex; TX = ex.TX[l]; n = TX.n; gr = self.gr[l]; ZU, oU, Zm, o = self.sa[:n], self.sb[:n], self.sc[:n], self.sd[:n]
        o[...] = o0; self.R1b[l][...] = R1[:self.R1b[l].size]; self.RBb[l][...] = RBh[:self.RBb[l].size]; self.RYb[l][...] = RBY[:self.RYb[l].size]
        ZU.fill(0.0); oU.fill(0.0); gr['C1'](); gr['C2']()
        if ex.chunked:
            self._sop(l, 'C3', ex.TN[l], 'R', ex.UAL[l], ex.tR[l])
        else:
            if ex.lean:
                ex._fill_SRa(l)
            gr['C3']()
        TX.hr_add(ZU, oU, ex.tH[l]); Zm.fill(0.0); TX.u2m_add(ZU, Zm)
        self.LBb[l][...] = LB[:self.LBb[l].size]; self.LXb[l][...] = LX[:self.LXb[l].size]; gr['C4']()
        if ex.chunked:
            self._sop(l, 'C5', ex.TS[l], 'L', ex.ARs[l], ex.tL[l]); gr['C6'](); self._sop(l, 'C7', TX, 'L', Zm, ex.tL[l])
        else:
            if ex.lean:
                ex._fill_SLs(l)
            gr['C5'](); gr['C6'](); ex._sl(TX, Zm, ex.tL[l]); gr['C7']()
        out = o.copy(); Zm.fill(0.0); TX.u2m_add(oU, Zm); out += Zm
        return out


class _LanczosEngine:
    """What edc.hubbard.sym.lanczos reads from an engine (xp, dim, real, matvec with accumulate, project in place), for
    the effective Hamiltonian of an excitation at momentum p."""
    def __init__(self, ex, p, env_tol, real):
        self.ex = ex; self.p = p; self.env_tol = env_tol; self.xp = cp; self.dim = ex.n; self.real = real; self.products = 0
        if ex.link.size > 1:
            import edc.hubbard.sym as hs
            local_dot = hs._vec_ops(cp, real)[1]
            self.dot = lambda a, b: ex.link.allreduce_sum(local_dot(a, b))
            self.random_vector = lambda seed, fp32=False: dist.random_slice(cp, ex.global_n, ex.vstart, ex.vstop, real, seed, fp32)
            self.global_dim = ex.global_n

    def matvec(self, v, u, accumulate=False):
        self.products += 1
        y = self.ex.apply(v, self.p, self.env_tol)
        if accumulate:
            u += y
        else:
            u[...] = y

    def project(self, v):
        self.ex.project(v, out=v)


class _AdapterX:
    """What edc.dmrg.gpu.Product reads, for the plan PX of one layer: background left environments, shifted right ones."""
    def __init__(self, ex, l):
        g = ex.g.geo; r = g.r0+l; n1 = (l+1) % ex.L
        self.model = g.model; self.tables = g.tables; self.plan = {r: ex.PX[l]}
        self.LH = {r: ex.g.LH[l]}; self.GL = {r: ex.g.GL[l]}; self.RH = {r+1: ex.RHs[n1]}; self.GR = {r+1: ex.GRs[n1]}


class ExcitationGPU:
    def __init__(self, psi, sigma, shift=50.0, batched=None, lean=None, slab_gb=None, dedup=True, own=None, link=None, schedule='sequential'):
        """batched: grouped transfer steps for the B-environments (edc.umps.group: fixed buffers, grouped cuBLAS, the engine's
        layout kernels); False: the per-label loops (kept for checks).  slab_gb: the shared slab block holds at most
        this many GB (at least the largest single label); the stacks are then built and used label range by label range
        (edc.umps.slab ; lean mode, real momenta).  dedup: reuse affine B-environment terms within one product;
        False keeps the original passes for checks.  own/link: split A, rank l owns layer l; n is the local vector
        length, xoff stays global and local_xoff indexes its slice. Omitted: the original allocations and arithmetic.
        Split A runs without dedup (the dedup passes visit every layer; the two were not combined and tested together)."""
        self.dedup = bool(dedup)
        geo = psi.geo; md = geo.model; L = self.L = geo.L; mod = geo.mod; self.geo = geo; self.shift = shift; t0 = time.perf_counter()
        self.own, self.link = dist.ownership(L, own, link); self.schedule = schedule
        if len(self.own) < L:
            self.dedup = False                                             # split A: original passes (see the docstring)
        assert schedule in ('sequential', 'interleaved'), 'unknown split-A schedule'
        sig = self.sigma = (int(sigma[0]), int(sigma[1]) % mod)
        add = lambda a, s: (a[0]+s[0], (a[1]+s[1]) % mod); sub = lambda a, s: (a[0]-s[0], (a[1]-s[1]) % mod)
        dN = [{k: v for k, v in d.items() if v} for d in psi.dims]; lab = [set(d) | {add(k, sig) for k in d} for d in dN]
        dimsU = [{k: d.get(k, 0) for k in lb} for d, lb in zip(dN, lab)]; dimsS = [{k: d.get(sub(k, sig), 0) for k in lb} for d, lb in zip(dN, lab)]
        # background on the common label lists (labels of size 0 added), its environments recomputed there
        lean = (sum(pp.size for pp in psi.P) > 3e7) if lean is None else bool(lean)
        if slab_gb:
            lean = True
        g = self.g = ug.UniformGPU(geo, dimsU, batched=not lean, own=self.own, link=self.link)
        if slab_gb:
            g.slab_cap = int(slab_gb*2**30/8)                              # the environments below grow with slabs in label ranges
        g.AC = [g._flat(l, psi._blocks(l, psi.AC[l])) if l in self.own else None for l in range(L)]; g.AL = [g._flat(l, psi._blocks(l, psi.AL[l])) if l in self.own else None for l in range(L)]
        g.AR = [g._flat(l, psi._blocks(l, psi.AR[l])) if l in self.own else None for l in range(L)]; g.C = [g._cflat(l, psi._cblocks(l, psi.C[l])) if l in self.own else None for l in range(L)]
        g.environments(tol=1e-13); self.e = g.e; g.drop_batched(); g._slabbuf = None
        self.bN = g.bond; self.bS = geo.bonds(dimsS)
        for b in range(L+1):
            assert np.array_equal(self.bN[b].m, self.bS[b].m) and np.array_equal(self.bN[b].k, self.bS[b].k), 'label lists differ'
        self.PN = g.P; self.PS = geo.plans(self.bS); self.PX = [ed.Plan(md, geo.r0+l, self.bN[l], self.bS[l+1]) for l in range(L)]
        self.TN = g.T; self.TS = [e2.PlanDev(p) if l in self.own else None for l, p in enumerate(self.PS)]; self.TX = [e2.PlanDev(p) if l in self.own else None for l, p in enumerate(self.PX)]
        self.n_layer = [p.size for p in self.PX]; self.xoff = _off(self.n_layer); self.n = int(self.xoff[-1])
        self.global_n = self.n; self.vstart = int(self.xoff[min(self.own)]); self.vstop = int(self.xoff[max(self.own)+1])
        self.n = self.vstop-self.vstart; self.local_xoff = self.xoff-self.vstart
        # tables of the layer operators
        sc = e2._scaled(md); r_ = [geo.r0+l for l in range(L)]
        self.tH = [geo.tables.H[md.site_kind[r]] for r in r_]; self.tL = [geo.tables.L[md.site_ls[r]] for r in r_]; self.tR = [geo.tables.R[md.site_rs[r]] for r in r_]
        self.tLs = [sc[0][md.site_ls[r]] for r in r_]; self.tRs = [sc[1][md.site_rs[r]] for r in r_]
        # bond-level sizes and offsets (b = bond left of cell layer b)
        DN = [self.bN[b].dims.astype(np.int64) for b in range(L)]; DS = [self.bS[b].dims.astype(np.int64) for b in range(L)]
        WN = [self.PN[b].WL.astype(np.int64) for b in range(L)]; WS = [self.PS[b].WL.astype(np.int64) for b in range(L)]
        for l in range(L):
            n1 = (l+1) % L; assert np.array_equal(self.PN[l].WR, WN[n1]) and np.array_equal(self.PX[l].WR, WS[n1]) and np.array_equal(self.PX[l].WL, WN[l])
            assert np.array_equal(self.PN[l].R, self.PX[l].R) and np.array_equal(self.PX[l].C, self.PS[l].C)
        self.DN, self.DS = DN, DS
        self.oLB = [_off(DN[b]*DS[b]) for b in range(L)]; self.oLX = [_off(DN[b]*WS[b]) for b in range(L)]
        self.oR1 = [_off(DS[b]*DN[b]) for b in range(L)]; self.oRY = [_off(WN[b]*DS[b]) for b in range(L)]
        # tensors: A_L in both layouts, A_R relabelled by sigma (plan PS), precomputed slab sets
        self.AL = g.AL; self.UAL = [self.TN[l].m2u(g.AL[l]) if l in self.own else None for l in range(L)]
        self.ARs = []
        for l in range(L):
            if l not in self.own:
                self.ARs.append(None); continue
            bl = psi._blocks(l, psi.AR[l]); self.ARs.append(ug.flat(geo, l, self.PS[l], self.bS[l], {(add(i, sig), q): X for (i, q), X in bl.items()}))
        # Y terms of the left bond applied to A_R (relabelled) and X terms of the right bond applied to A_L: stored, or (lean, large
        # problems: about 2 x terms x parameters of memory) built into the shared slab block right before use
        self.lean = lean; self._SLs = self._SRa = None
        if not self.lean:
            self._SLs = [self.TS[l].sl(self.ARs[l], self.tL[l]) if l in self.own else None for l in range(L)]; self._SRa = [self.TN[l].sr(self.UAL[l], self.tR[l]) if l in self.own else None for l in range(L)]
        # background right environments relabelled by sigma (bra and ket both right of the excitation)
        self.RHs = [None]*L; self.GRs = [None]*L
        for b in range(L):
            if (b-1) % L not in self.own:
                continue
            l = (b-1) % L; pN = self.PN[l]; pX = self.PX[l]; idx = {(int(m), int(k)): j for j, (m, k) in enumerate(zip(self.bN[b].m, self.bN[b].k))}
            RH = g.RH[b]; GR = g.GR[b]; RHs = cp.zeros(max(1, int(pX.RHoff[-1]))); GRs = cp.zeros(max(1, int(pX.GRoff[-1])))
            for j in range(self.bS[b].n):
                if not DS[b][j]:
                    continue
                js = idx[(int(self.bS[b].m[j])-sig[0], (int(self.bS[b].k[j])-sig[1]) % mod)]
                assert DN[b][js] == DS[b][j] and pN.GRoff[js+1]-pN.GRoff[js] == pX.GRoff[j+1]-pX.GRoff[j]
                RHs[int(pX.RHoff[j]):int(pX.RHoff[j+1])] = RH[int(g.coff[b][js]):int(g.coff[b][js+1])]
                GRs[int(pX.GRoff[j]):int(pX.GRoff[j+1])] = GR[int(pN.GRoff[js]):int(pN.GRoff[js+1])]
            self.RHs[b] = RHs; self.GRs[b] = GRs
        # views per layer: left labels (PX rows D, PS rows D_s) and right labels (PX columns D_s, PN columns D)
        self.VL = []; self.VR = []
        for l in range(L):
            if l not in self.own:
                self.VL.append(None); self.VR.append(None); continue
            pN, pS, pX, TS, TX, TN = self.PN[l], self.PS[l], self.PX[l], self.TS[l], self.TX[l], self.TN[l]; n1 = (l+1) % L; left = []; right = []
            for i in range(pX.nL):
                Dn, Ds, Cx = int(DN[l][i]), int(DS[l][i]), int(pX.C[i])
                if not Cx or not (Dn or Ds):
                    continue
                left.append(dict(i=i, Dn=Dn, Ds=Ds, C=Cx, X=(int(pX.Moff[i]), int(pX.Moff[i+1])), S=(int(pS.Moff[i]), int(pS.Moff[i+1])), LH=int(g.coff[l][i]), GL=(int(pN.GLoff[i]), int(pN.GLoff[i+1])),
                                 Wn=int(pN.WL[i]), Ws=int(pS.WL[i]), LB=int(self.oLB[l][i]), LX=int(self.oLX[l][i]), R1=int(self.oR1[l][i]), RY=int(self.oRY[l][i]),
                                 SLs=(int(TS.SLoff_h[i]), int(TS.SLoff_h[i+1])), SLx=(int(TX.SLoff_h[i]), int(TX.SLoff_h[i+1]))))
            for j in range(pX.nR):
                Dn, Ds, R = int(DN[n1][j]), int(DS[n1][j]), int(pX.R[j])
                if not R or not (Dn or Ds):
                    continue
                right.append(dict(j=j, Dn=Dn, Ds=Ds, R=R, X=(int(pX.Uoff[j]), int(pX.Uoff[j+1])), N=(int(pN.Uoff[j]), int(pN.Uoff[j+1])), Wn=int(pN.WR[j]), Ws=int(pX.WR[j]),
                                  LB=int(self.oLB[n1][j]), LX=int(self.oLX[n1][j]), R1=int(self.oR1[n1][j]), RY=int(self.oRY[n1][j]),
                                  SRa=(int(TN.SRoff_h[j]), int(TN.SRoff_h[j+1])), SRx=(int(TX.SRoff_h[j]), int(TX.SRoff_h[j+1])), RHs=int(pX.RHoff[j]), GRs=(int(pX.GRoff[j]), int(pX.GRoff[j+1]))))
            self.VL.append(left); self.VR.append(right)
        # batched transfer steps for the linear solves (edc.umps.batch): one padded product per step instead of one per label
        nw = max(pl[l].size for pl in (self.PX, self.PN) for l in self.own); self._work = [cp.empty(max(1, nw)) for _ in range(4)]   # work blocks shared by the layer products,
        # the B-environment steps and the transfer steps (never live at the same time)
        self.batched = True if batched is None else bool(batched)          # grouped transfer steps (edc.umps.group): fixed buffers, no padding
        if not self.batched:
            self.BL = self.BR = None
        else:
            sc = dict(a=self._work[0], b=self._work[1])                      # transfer scratch = two of the shared work blocks
            self.BL = [ugr.LeftTransferG(self.TX[l], [(v['i'], v['LB'], v['Dn'], v['Ds'], v['S'][0], v['C']) for v in self.VL[l]], [(v['j'], v['N'][0], v['R'], v['Dn'], v['LB'], v['Ds']) for v in self.VR[l]],
                                         int(self.oLB[(l+1) % L][-1]), sc).load(self.ARs[l], self.UAL[l]) if l in self.own else None for l in range(L)]
            self.BR = [ugr.RightTransferG(self.TX[l], [(v['i'], v['S'][0], v['Ds'], v['C'], v['R1'], v['Dn']) for v in self.VL[l]], [(v['j'], v['N'][0], v['R'], v['Dn'], v['R1'], v['Ds']) for v in self.VR[l]],
                                          int(self.oR1[l][-1]), sc).load(self.ARs[l], self.UAL[l]) if l in self.own else None for l in range(L)]
        # trivial sector (sigma = 0): the cell transfer matrices of the B-environments have the fixed point C (left map: right and left
        # eigenvector C at bond 0; right map: C^T).  As in MPSKit it is projected out of the linear problems (regularize = True):
        # its component is annihilated by the projection on B orthogonal to A_L (left: C A_R = A_L C; right: A_L C, and the
        # overlap environment has no such component because A_L^T B = 0)
        self.trivial = sig == (0, 0) or (sig[0] == 0 and sig[1] % mod == 0); self.regularize = self.trivial
        if self.trivial and (self.link.size == 1 or self.link.rank == 0):
            C0 = g.C[0]; co = g.coff[0]; rL = cp.zeros(int(self.oLB[0][-1]) or 1); rR = cp.zeros(int(self.oR1[0][-1]) or 1)
            for i in range(self.bN[0].n):
                D = int(DN[0][i])
                if D:
                    Cm = C0[int(co[i]):int(co[i+1])].reshape(D, D); rL[int(self.oLB[0][i]):int(self.oLB[0][i])+D*D] = Cm.ravel(); rR[int(self.oR1[0][i]):int(self.oR1[0][i])+D*D] = Cm.T.ravel()
            self.rL = rL/float(cp.linalg.norm(rL)); self.rR = rR/float(cp.linalg.norm(rR))
        if self.trivial and self.link.size > 1:
            dist.regularizers(self)
        pl = [plans[l] for plans in (self.PX, self.PN, self.PS) for l in sorted(self.own)]
        nl = max(1, max(int((p.WL.astype(np.int64)*p.C).sum()) for p in pl)); nr = max(1, max(int((p.R.astype(np.int64)*p.WR).sum()) for p in pl))
        full = max(nl, nr); self.chunked = False
        if slab_gb:                                                        # a block of slab_gb (at least the largest single label): stacks in label ranges
            need = max(us.largest(ed._off(p.WL.astype(np.int64)*p.C)) for p in pl); need = max(need, max(us.largest(ed._off(p.R.astype(np.int64)*p.WR)) for p in pl))
            size = min(full, max(int(slab_gb*2**30/8), need)); self.chunked = size < full; full = size
        shared = cp.empty(full); self._slab = shared                       # one slab block for S^L, S^R, all layers and the slab temporaries of the steps
        self.E_ref = []
        for l in range(L):                                                 # reference energies with the background products, on the shared slabs
            if l not in self.own:
                self.E_ref.append(None); continue
            Hg = _SharedSlabProduct(ug._Adapter(g, l), geo.r0+l, {}, shared, self._work, chunked=self.chunked); self.E_ref.append(float(g.AC[l] @ Hg.apply(g.AC[l]))); del Hg
        if self.lean:                                                      # A_C, A_R of the copy are not read after this point, nor A_L
            g.AC = g.AR = None; g._gw = None; g.AL = None; self.AL = None; cp.get_default_memory_pool().free_all_blocks()   # (UAL holds it; D = 1238 merged: 3.8 GB)
        self.prof = {}; self.HX = [_SharedSlabProduct(_AdapterX(self, l), geo.r0+l, self.prof, shared, self._work, chunked=self.chunked) if l in self.own else None for l in range(L)]
        self.residuals = []                                                # GMRES residuals of the B-environments (reset by lowest())
        self.split_complex = False                                         # True: complex momenta / vectors through _apply_split also without chunking
        self.loops = False; self.steps = _StepsG(self); self.setup_seconds = time.perf_counter()-t0   # grouped steps; loops = True: the label loops

    # ---------------------------------------------------------------- pieces of B
    def split(self, x):
        return [x[int(self.local_xoff[l]):int(self.local_xoff[l+1])] if l in self.own else None for l in range(self.L)]

    def project(self, x, out=None):
        """B -> B - A_L A_L^T B per right label (left gauge).  out: where to write (may be x itself).  Real x: the U layout
        of each layer in a shared work block and the result written in place (no full-length temporaries)."""
        if cp.iscomplexobj(x):
            res = []
            for l, B in enumerate(self.split(x)):
                if l not in self.own:
                    continue
                U = m2u(self.TX[l], B); UAL = self.UAL[l]
                for v in self.VR[l]:
                    if v['Dn'] and v['Ds']:
                        A = UAL[v['N'][0]:v['N'][1]].reshape(v['R'], v['Dn']); Ub = U[v['X'][0]:v['X'][1]].reshape(v['R'], v['Ds']); Ub -= A @ (A.T @ Ub)
                res.append(u2m(self.TX[l], U))
            res = cp.concatenate(res)
            if out is None:
                return res
            out[...] = res; return out
        out = cp.empty_like(x) if out is None else out; i32, i64 = np.int32, np.int64
        for l in range(self.L):
            if l not in self.own:
                continue
            T = self.TX[l]; n = T.n; B = x[int(self.local_xoff[l]):int(self.local_xoff[l+1])]; U = self._work[0][:n]; UAL = self.UAL[l]
            eg._launch('m2u', n, (B, U, i64(n), i32(T.nR), i32(T.S), T.Uoff, T.DR, T.cumr, T.ul, T.Moff, T.C, T.cst))
            for v in self.VR[l]:
                if v['Dn'] and v['Ds']:
                    A = UAL[v['N'][0]:v['N'][1]].reshape(v['R'], v['Dn']); Ub = U[v['X'][0]:v['X'][1]].reshape(v['R'], v['Ds']); Ub -= A @ (A.T @ Ub)
            o = out[int(self.local_xoff[l]):int(self.local_xoff[l+1])]; o.fill(0.0); T.u2m_add(U, o)
        return out

    # ---------------------------------------------------------------- slab temporaries (no allocation per call)
    def _sl(self, T, M, table):
        """S^L of M into the shared slab block (real M); complex M: a new array (two real builds)."""
        if cp.iscomplexobj(M):
            return sl(T, M, table)
        n = int(T.SLoff_h[-1]); out = self._slab[:max(1, n)]; ptr, ein, ev = table; i32, i64 = np.int32, np.int64
        eg._launch('sl_build', n, (M, out, i64(n), i32(T.nL), i32(T.S), i32(T.NTL), T.SLoff, T.C, T.DL, T.srcL, T.wstL, T.cst, T.cumc, T.Moff, ptr, ein, ev))
        return out

    def _sr(self, T, U, table):
        """S^R of U into the shared slab block (real U); complex U: a new array."""
        if cp.iscomplexobj(U):
            return sr(T, U, table)
        n = int(T.SRoff_h[-1]); out = self._slab[:max(1, n)]; ptr, ein, ev = table; i32, i64 = np.int32, np.int64
        eg._launch('sr_build', n, (U, out, i64(n), i32(T.nR), i32(T.S), i32(T.NTR), T.SRoff, T.WRg, T.DR, T.srcR, T.wstR, T.rst, T.cumr, T.Uoff, ptr, ein, ev))
        return out

    # ---------------------------------------------------------------- transfer steps
    @property
    def SLs(self):
        if self._SLs is None:                                          # lean mode: the label loops (complex momenta) build them once
            self._SLs = [self.TS[l].sl(self.ARs[l], self.tL[l]) if l in self.own else None for l in range(self.L)]
        return self._SLs

    @property
    def SRa(self):
        if self._SRa is None:
            self._SRa = [self.TN[l].sr(self.UAL[l], self.tR[l]) if l in self.own else None for l in range(self.L)]
        return self._SRa

    def _fill_SLs(self, l):
        return self._sl(self.TS[l], self.ARs[l], self.tL[l])

    def _fill_SRa(self, l):
        return self._sr(self.TN[l], self.UAL[l], self.tR[l])

    def _grouped(self, *arrays):
        return not self.loops and all(a is None or not cp.iscomplexobj(a) for a in arrays)

    def _open_left(self, l, UB):
        """Open coupling terms started on B (layer l) with the identity to the left: bra A_L, ket B -> bond l+1 (blocks D x W_s)."""
        if self._grouped(UB):
            return self.steps.open_left(l, UB)
        SR = self._sr(self.TX[l], UB, self.tRs[l]); out = cp.zeros(int(self.oLX[(l+1) % self.L][-1]) or 1, dtype=UB.dtype); UAL = self.UAL[l]
        for v in self.VR[l]:
            if v['Dn'] and v['Ws']:
                out[v['LX']:v['LX']+v['Dn']*v['Ws']] = (UAL[v['N'][0]:v['N'][1]].reshape(v['R'], v['Dn']).T @ SR[v['SRx'][0]:v['SRx'][1]].reshape(v['R'], v['Ws'])).ravel()
        return out

    def _left_step(self, l, LB, LX, B=None, UB=None, transfer_only=False, want_open=True):
        """Mixed left environments from bond l to bond l+1 through layer l.  LB (D x D_s per label), LX (D x W_s) at bond l;
        bra A_L; kets: A_R relabelled (B to the left) and, with B given, B on this layer (background environments)."""
        if self._grouped(LB, LX, B, UB):
            return self.steps.left(l, LB, LX, B, UB, transfer_only, want_open)
        g = self.g; TX = self.TX[l]; dt = np.result_type(LB.dtype, LX.dtype if LX is not None else LB.dtype, B.dtype if B is not None else LB.dtype)
        phi = cp.zeros(TX.n, dtype=dt); ARs = self.ARs[l]; SLs = self.SLs[l]; SLb = self._sl(TX, B, self.tL[l]) if B is not None else None
        for v in self.VL[l]:
            if not v['Dn']:
                continue
            o = phi[v['X'][0]:v['X'][1]].reshape(v['Dn'], v['C'])
            if v['Ds']:
                o += LB[v['LB']:v['LB']+v['Dn']*v['Ds']].reshape(v['Dn'], v['Ds']) @ ARs[v['S'][0]:v['S'][1]].reshape(v['Ds'], v['C'])
            if LX is not None and v['Ws'] and not transfer_only:
                o += LX[v['LX']:v['LX']+v['Dn']*v['Ws']].reshape(v['Dn'], v['Ws']) @ SLs[v['SLs'][0]:v['SLs'][1]].reshape(v['Ws'], v['C'])
            if B is not None:
                Bi = B[v['X'][0]:v['X'][1]].reshape(v['Dn'], v['C']); o += g.LH[l][v['LH']:v['LH']+v['Dn']**2].reshape(v['Dn'], v['Dn']) @ Bi
                if v['Wn']:
                    o += g.GL[l][v['GL'][0]:v['GL'][1]].reshape(v['Dn'], v['Wn']) @ SLb[v['SLx'][0]:v['SLx'][1]].reshape(v['Wn'], v['C'])
        pU = m2u(TX, phi)
        if B is not None:
            pU = pU + hr(TX, UB, self.tH[l])
        n1 = (l+1) % self.L; out = cp.zeros(int(self.oLB[n1][-1]) or 1, dtype=dt); UAL = self.UAL[l]
        for v in self.VR[l]:
            if v['Dn'] and v['Ds']:
                out[v['LB']:v['LB']+v['Dn']*v['Ds']] = (UAL[v['N'][0]:v['N'][1]].reshape(v['R'], v['Dn']).T @ pU[v['X'][0]:v['X'][1]].reshape(v['R'], v['Ds'])).ravel()
        if not want_open:
            return out, None
        return out, (self._open_left(l, UB) if B is not None else cp.zeros(int(self.oLX[n1][-1]) or 1, dtype=dt))

    def _right_step(self, l, R1, RB=None, RY=None, B=None, UB=None, overlap_only=False):
        """Mixed right environments from bond l+1 to bond l through layer l: R1 (overlap), RB (Hamiltonian), RY (open
        terms), blocks D_s x D (RY: W x D_s); bra A_R relabelled; kets A_L (B to the right) and B on this layer."""
        if self._grouped(R1, RB, RY, B, UB):
            return self.steps.right(l, R1, RB, RY, B, UB, overlap_only)
        TX = self.TX[l]; dts = [a.dtype for a in (R1, RB, RY, B) if a is not None]; dt = np.result_type(*dts); UAL = self.UAL[l]
        oU1 = cp.zeros(TX.n, dtype=dt)
        for v in self.VR[l]:
            if not v['Ds']:
                continue
            o = oU1[v['X'][0]:v['X'][1]].reshape(v['R'], v['Ds'])
            if v['Dn']:
                o += UAL[v['N'][0]:v['N'][1]].reshape(v['R'], v['Dn']) @ R1[v['R1']:v['R1']+v['Ds']*v['Dn']].reshape(v['Ds'], v['Dn']).T
            if UB is not None:
                o += UB[v['X'][0]:v['X'][1]].reshape(v['R'], v['Ds'])
        phi1 = u2m(TX, oU1); ARs = self.ARs[l]; out1 = cp.zeros(int(self.oR1[l][-1]) or 1, dtype=dt)
        for v in self.VL[l]:
            if v['Dn'] and v['Ds']:
                out1[v['R1']:v['R1']+v['Ds']*v['Dn']] = (ARs[v['S'][0]:v['S'][1]].reshape(v['Ds'], v['C']) @ phi1[v['X'][0]:v['X'][1]].reshape(v['Dn'], v['C']).T).ravel()
        if overlap_only:
            return out1, phi1
        oUh = hr(TX, oU1, self.tH[l]).astype(dt, copy=False); SRa = self.SRa[l]; SRb = self._sr(TX, UB, self.tR[l]) if UB is not None else None
        for v in self.VR[l]:
            if not v['Ds']:
                continue
            o = oUh[v['X'][0]:v['X'][1]].reshape(v['R'], v['Ds'])
            if v['Dn'] and RB is not None:
                o += UAL[v['N'][0]:v['N'][1]].reshape(v['R'], v['Dn']) @ RB[v['R1']:v['R1']+v['Ds']*v['Dn']].reshape(v['Ds'], v['Dn']).T
            if v['Wn'] and RY is not None:
                o += SRa[v['SRa'][0]:v['SRa'][1]].reshape(v['R'], v['Wn']) @ RY[v['RY']:v['RY']+v['Wn']*v['Ds']].reshape(v['Wn'], v['Ds'])
            if UB is not None:
                Ub = UB[v['X'][0]:v['X'][1]].reshape(v['R'], v['Ds']); o += Ub @ self.RHs[(l+1) % self.L][v['RHs']:v['RHs']+v['Ds']**2].reshape(v['Ds'], v['Ds']).T
                if v['Ws']:
                    o += SRb[v['SRx'][0]:v['SRx'][1]].reshape(v['R'], v['Ws']) @ self.GRs[(l+1) % self.L][v['GRs'][0]:v['GRs'][1]].reshape(v['Ws'], v['Ds'])
        phih = u2m(TX, oUh); outh = cp.zeros(int(self.oR1[l][-1]) or 1, dtype=dt); SLz = self._sl(TX, phi1, self.tLs[l]); outy = cp.zeros(int(self.oRY[l][-1]) or 1, dtype=dt)
        for v in self.VL[l]:
            if not v['Ds']:
                continue
            A = ARs[v['S'][0]:v['S'][1]].reshape(v['Ds'], v['C'])
            if v['Dn']:
                outh[v['R1']:v['R1']+v['Ds']*v['Dn']] = (A @ phih[v['X'][0]:v['X'][1]].reshape(v['Dn'], v['C']).T).ravel()
            if v['Wn']:
                outy[v['RY']:v['RY']+v['Wn']*v['Ds']] = (SLz[v['SLx'][0]:v['SLx'][1]].reshape(v['Wn'], v['C']) @ A.T).ravel()
        return out1, outh, outy

    def _right_h(self, l, RB, RY):
        """RB/RY contribution to outh, without hr, B, overlap or open terms."""
        if self._grouped(RB, RY):
            return self.steps.right_h(l, RB, RY)
        TX = self.TX[l]; dt = np.result_type(RB.dtype, RY.dtype if RY is not None else RB.dtype); oUh = cp.zeros(TX.n, dtype=dt); SRa = self.SRa[l]
        for v in self.VR[l]:
            if not v['Ds']:
                continue
            o = oUh[v['X'][0]:v['X'][1]].reshape(v['R'], v['Ds'])
            if v['Dn']:
                o += self.UAL[l][v['N'][0]:v['N'][1]].reshape(v['R'], v['Dn']) @ RB[v['R1']:v['R1']+v['Ds']*v['Dn']].reshape(v['Ds'], v['Dn']).T
            if v['Wn'] and RY is not None:
                o += SRa[v['SRa'][0]:v['SRa'][1]].reshape(v['R'], v['Wn']) @ RY[v['RY']:v['RY']+v['Wn']*v['Ds']].reshape(v['Wn'], v['Ds'])
        phih = u2m(TX, oUh); out = cp.zeros(int(self.oR1[l][-1]) or 1, dtype=dt)
        for v in self.VL[l]:
            if v['Dn'] and v['Ds']:
                out[v['R1']:v['R1']+v['Ds']*v['Dn']] = (self.ARs[l][v['S'][0]:v['S'][1]].reshape(v['Ds'], v['C']) @ phih[v['X'][0]:v['X'][1]].reshape(v['Dn'], v['C']).T).ravel()
        return out

    # ---------------------------------------------------------------- B-environments for one B at momentum p
    def _left_envs_dedup(self, step, opened, transfer, ph, tol):
        """The B and LX terms are fixed within a product; only the LB transfer changes after the solve."""
        L = self.L; lx = ph*opened(L-1); X = cp.zeros(int(self.oLB[0][-1]) or 1, dtype=lx.dtype)
        ins = []; outs = []; LXs = []
        for l in range(L):
            ins.append(X); LXs.append(lx); X, lx = step(l, X, lx, l < L-1); outs.append(X)
        reg = self.trivial and self.regularize

        def lhs(v):
            Y = v
            for l in range(L):
                Y = transfer(l, Y)
            if reg:
                Y = Y - self.rL*cp.vdot(self.rL, v)
            return v - ph*Y
        rhs = ph*X
        if reg:
            rhs = rhs - self.rL*cp.vdot(self.rL, rhs)
        X, res = ug.gmres(lhs, rhs, None, tol); self.residuals.append(res); LB = []
        for l in range(L):
            LB.append(X)
            if l < L-1:
                X = outs[l] + transfer(l, X-ins[l])
        return LB, LXs

    def _right_envs_dedup(self, step, right_h, transfer, ph, tol, zero):
        """Cache overlap passes and full chain steps; corrections contain only the changed environment blocks."""
        L = self.L; X = zero; ins = [None]*L; overlap = [None]*L
        for l in range(L-1, -1, -1):
            ins[l] = X; X = step(l, X, None, None, True)[0]; overlap[l] = X
        reg = self.trivial and self.regularize

        def lhs(v):
            Y = v
            for l in range(L-1, -1, -1):
                Y = transfer(l, Y)
            if reg:
                Y = Y - self.rR*cp.vdot(self.rR, v)
            return v - ph*Y

        def proj(b):
            return b - self.rR*cp.vdot(self.rR, b) if reg else b
        R1, res = ug.gmres(lhs, proj(ph*X), None, tol); self.residuals.append(res); X = R1
        for l in range(L-1, 0, -1):
            X = overlap[l] + transfer(l, X-ins[l])
        base1, baseh, basey = step(0, X, cp.zeros_like(X), None, False); RY0 = ph*basey
        a, b_, c_ = R1, cp.zeros_like(R1), RY0; chain = [None]*L; rb = [None]*L
        for l in range(L-1, -1, -1):
            if l == 0:
                a, b_, c_ = base1, baseh + right_h(l, b_, c_), basey
            else:
                rb[l] = b_; a, b_, c_ = step(l, a, b_, c_, False); chain[l] = (a, b_, c_)
        Rb, res = ug.gmres(lhs, proj(ph*b_), None, tol); self.residuals.append(res)
        o1 = [None]*L; oh = [None]*L; oy = [None]*L; a, b_, c_ = R1, Rb, RY0
        for l in range(L-1, -1, -1):
            n1 = (l+1) % L; o1[n1], oh[n1], oy[n1] = a, b_, c_
            if l > 0:
                a, h, c_ = chain[l]; b_ = h + transfer(l, b_-rb[l])
        return o1, oh, oy

    def _left_envs(self, B, UB, p, tol):
        L = self.L; ph = np.exp(-1j*p); ph = ph.real if abs(ph.imag) < 1e-15 else ph
        if self.dedup:
            return self._left_envs_dedup(lambda l, a, b, want: self._left_step(l, a, b, B[l], UB[l], want_open=want),
                                         lambda l: self._open_left(l, UB[l]),
                                         lambda l, v: self.BL[l].apply(v) if self.batched else self._left_step(l, v, None, transfer_only=True)[0], ph, tol)
        LX0 = ph*self._open_left(L-1, UB[L-1]); X = cp.zeros(int(self.oLB[0][-1]) or 1, dtype=LX0.dtype); lx = LX0
        for l in range(L):
            X, lx = self._left_step(l, X, lx, B[l], UB[l])

        reg = self.trivial and self.regularize

        def lhs(v):
            Y = v
            for l in range(L):
                Y = self.BL[l].apply(Y) if self.batched else self._left_step(l, Y, None, transfer_only=True)[0]
            if reg:                                                    # T - |C)(C|: the fixed point projected out
                Y = Y - self.rL*cp.vdot(self.rL, v)
            return v - ph*Y
        rhs = ph*X
        if reg:
            rhs = rhs - self.rL*cp.vdot(self.rL, rhs)
        Lb, res = ug.gmres(lhs, rhs, None, tol); self.residuals.append(res)
        LB = [None]*L; LXs = [None]*L; X, lx = Lb, LX0
        for l in range(L):
            LB[l], LXs[l] = X, lx
            if l < L-1:
                X, lx = self._left_step(l, X, lx, B[l], UB[l])
        return LB, LXs

    def _right_envs(self, B, UB, p, tol):
        L = self.L; ph = np.exp(1j*p); ph = ph.real if abs(ph.imag) < 1e-15 else ph; dt = np.result_type(B[0].dtype, np.asarray(ph).dtype)
        zero = cp.zeros(int(self.oR1[0][-1]) or 1, dtype=dt); X = zero
        if self.dedup:
            return self._right_envs_dedup(lambda l, a, b, c, ov: self._right_step(l, a, b, c, B[l], UB[l], overlap_only=ov), self._right_h,
                                          lambda l, v: self.BR[l].apply(v) if self.batched else self._right_step(l, v, overlap_only=True)[0], ph, tol, zero)
        for l in range(L-1, -1, -1):
            X, _ = self._right_step(l, X, B=B[l], UB=UB[l], overlap_only=True)

        reg = self.trivial and self.regularize

        def lhs(v):
            Y = v
            for l in range(L-1, -1, -1):
                Y = self.BR[l].apply(Y) if self.batched else self._right_step(l, Y, overlap_only=True)[0]
            if reg:
                Y = Y - self.rR*cp.vdot(self.rR, v)
            return v - ph*Y

        def proj(b):
            return b - self.rR*cp.vdot(self.rR, b) if reg else b
        R1, res = ug.gmres(lhs, proj(ph*X), None, tol); self.residuals.append(res)
        X = R1
        for l in range(L-1, 0, -1):
            X, _ = self._right_step(l, X, B=B[l], UB=UB[l], overlap_only=True)
        _, _, RY0 = self._right_step(0, X, cp.zeros_like(X), None, B[0], UB[0]); RY0 = ph*RY0
        a, b_, c_ = R1, cp.zeros_like(R1), RY0
        for l in range(L-1, -1, -1):
            a, b_, c_ = self._right_step(l, a, b_, c_, B[l], UB[l])

        lhs_h = lhs                                                    # the same transfer for the Hamiltonian part: no B, no open terms
        Rb, res = ug.gmres(lhs_h, proj(ph*b_), None, tol); self.residuals.append(res)
        o1 = [None]*L; oh = [None]*L; oy = [None]*L; a, b_, c_ = R1, Rb, RY0
        for l in range(L-1, -1, -1):
            n1 = (l+1) % L; o1[n1], oh[n1], oy[n1] = a, b_, c_
            if l > 0:
                a, b_, c_ = self._right_step(l, a, b_, c_, B[l], UB[l])
        return o1, oh, oy

    # ---------------------------------------------------------------- the effective Hamiltonian
    def apply(self, x, p, tol=1e-12, parts=('here', 'left', 'right')):
        """(P H_p P + shift (1 - P) - E_ref) x.  parts: which groups of terms (B on this layer, to the left, to the right; for tests)."""
        if (self.chunked or self.split_complex) and (cp.iscomplexobj(x) or abs(np.sin(p)) >= 1e-14):
            assert tuple(parts) == ('here', 'left', 'right'), 'slabs in label ranges, complex: all terms only'
            return self._apply_split(x, p, tol)
        if not cp.iscomplexobj(x) and abs(np.sin(p)) >= 1e-14:
            x = x.astype(cp.complex128)          # complex momentum: complex environments; a real x took the real-only grouped steps (the tests' timing call)
        L = self.L; xp = self.project(x); B = self.split(xp); UB = [m2u(self.TX[l], B[l]) if l in self.own else None for l in range(L)]
        grouped = self._grouped(xp) and tuple(parts) == ('here', 'left', 'right')
        if self._grouped(xp):
            self.steps.load_vector(B, UB)
        if self.link.size > 1:
            (LB, LXs), (R1, RBh, RBY) = dist.excitation_envs(self, B, UB, p, tol)
        else:
            LB, LXs = self._left_envs(B, UB, p, tol); R1, RBh, RBY = self._right_envs(B, UB, p, tol)
        y = None
        for l in range(L):
            if l not in self.own:
                continue
            TX = self.TX[l]; g = self.g; n1 = (l+1) % L; Bl = B[l]
            Hb = self.HX[l].apply(_re(Bl)) + (1j*self.HX[l].apply(_im(Bl)) if cp.iscomplexobj(Bl) else 0)            # B on this layer
            if grouped:
                piece = self.steps.local(l, Hb - self.E_ref[l]*Bl, LB[l], LXs[l], R1[n1], RBh[n1], RBY[n1]); del Hb
                y = y if y is not None else cp.empty(self.n, dtype=piece.dtype); y[int(self.local_xoff[l]):int(self.local_xoff[l+1])] = piece; del piece; continue
            o = Hb - self.E_ref[l]*Bl if 'here' in parts else cp.zeros_like(Bl)
            o = o.astype(np.result_type(o.dtype, LB[l].dtype, R1[n1].dtype), copy=False)
            ARs = self.ARs[l]; SLs = self.SLs[l]
            # Z = A_L R1^T (B to the right, overlap part), in the U layout of PX
            ZU = cp.zeros(TX.n, dtype=R1[n1].dtype); UAL = self.UAL[l]; SRa = self.SRa[l]; oU = cp.zeros(TX.n, dtype=o.dtype)
            for v in self.VR[l]:
                if not v['Ds']:
                    continue
                t = oU[v['X'][0]:v['X'][1]].reshape(v['R'], v['Ds'])
                if v['Dn']:                                            # A_L R1^T and A_L RBh^T need a right label of A_L
                    A = UAL[v['N'][0]:v['N'][1]].reshape(v['R'], v['Dn'])
                    ZU[v['X'][0]:v['X'][1]] = (A @ R1[n1][v['R1']:v['R1']+v['Ds']*v['Dn']].reshape(v['Ds'], v['Dn']).T).ravel()
                    t += A @ RBh[n1][v['R1']:v['R1']+v['Ds']*v['Dn']].reshape(v['Ds'], v['Dn']).T
                if v['Wn']:                                            # X(A_L) RBY: the coupling moves slabs of other labels into this one
                    t += SRa[v['SRa'][0]:v['SRa'][1]].reshape(v['R'], v['Wn']) @ RBY[n1][v['RY']:v['RY']+v['Wn']*v['Ds']].reshape(v['Wn'], v['Ds'])
            if 'right' not in parts:
                ZU[...] = 0; oU[...] = 0
            oU = oU + hr(TX, ZU, self.tH[l]); Zm = u2m(TX, ZU); SLz = self._sl(TX, Zm, self.tL[l])
            for v in self.VL[l]:
                if not v['Dn']:
                    continue
                oi = o[v['X'][0]:v['X'][1]].reshape(v['Dn'], v['C'])
                if 'left' in parts:                                    # B to the left
                    if v['Ds']:
                        oi += LB[l][v['LB']:v['LB']+v['Dn']*v['Ds']].reshape(v['Dn'], v['Ds']) @ ARs[v['S'][0]:v['S'][1]].reshape(v['Ds'], v['C'])
                    if v['Ws']:                                        # Y(A_R) moves slabs of other labels into this one: no condition on D_s here
                        oi += LXs[l][v['LX']:v['LX']+v['Dn']*v['Ws']].reshape(v['Dn'], v['Ws']) @ SLs[v['SLs'][0]:v['SLs'][1]].reshape(v['Ws'], v['C'])
                oi += g.LH[l][v['LH']:v['LH']+v['Dn']**2].reshape(v['Dn'], v['Dn']) @ Zm[v['X'][0]:v['X'][1]].reshape(v['Dn'], v['C'])      # B to the right
                if v['Wn']:
                    oi += g.GL[l][v['GL'][0]:v['GL'][1]].reshape(v['Dn'], v['Wn']) @ SLz[v['SLx'][0]:v['SLx'][1]].reshape(v['Wn'], v['C'])
            piece = o + u2m(TX, oU); y = y if y is not None else cp.empty(self.n, dtype=piece.dtype); y[int(self.local_xoff[l]):int(self.local_xoff[l+1])] = piece; del piece
        if self._grouped(xp):
            self.steps.bdep = None                                         # the step bindings held B and U_B between products
        del B, UB
        if cp.iscomplexobj(y) or cp.iscomplexobj(x):
            return self.project(y) + self.shift*(x - xp)
        self.project(y, out=y); xp -= x; xp *= -self.shift; y += xp        # P y + shift (x - P x), in place
        return y

    def _apply_split(self, x, p, tol=1e-12):
        """apply() for a complex vector or a complex momentum with the real grouped steps (slabs in label ranges; first written for real input only).  Every step is real-linear in its array arguments (environments, B, U_B), so each
        runs twice, on the real and on the imaginary parts, and the phases e^{-+ip} act on the complex sums: the GMRES
        problems are complex, their transfer maps are two real ones.  Works in the chunked and the unchunked mode (test
        against the complex label loops: test_split_apply.py)."""
        L = self.L; st = self.steps; x = x.astype(cp.complex128, copy=False); xp = self.project(x); B = self.split(xp)
        Bp = ([cp.ascontiguousarray(b.real) for b in B], [cp.ascontiguousarray(b.imag) for b in B]); del B
        UBp = tuple([m2u(self.TX[l], b) for l, b in enumerate(part)] for part in Bp); bound = [None]
        re = lambda a: None if a is None else cp.ascontiguousarray(a.real)
        im = lambda a: None if a is None else cp.ascontiguousarray(a.imag)

        def bind(k):
            if bound[0] != k:
                st.load_vector(Bp[k], UBp[k]); bound[0] = k

        def both(f, *arrs):                                              # f(real parts) + i f(imaginary parts); f(k, *parts)
            bind(0); r = f(0, *[re(a) for a in arrs]); r = tuple(a.copy() for a in r) if isinstance(r, tuple) else r.copy()
            bind(1); i = f(1, *[im(a) for a in arrs])
            return tuple(a + 1j*b for a, b in zip(r, i)) if isinstance(r, tuple) else r + 1j*i

        def transfer(side, l, v):                                        # the grouped transfers take complex vectors (two real calls)
            if self.batched:
                return (self.BL if side == 'L' else self.BR)[l].apply(v)
            if side == 'L':
                return both(lambda k, a: st.left(l, a, None, None, None, True)[0], v)
            return both(lambda k, a: st.right(l, a, None, None, None, None, True)[0], v)
        ph_l = np.exp(-1j*p); ph_r = np.exp(1j*p); reg = self.trivial and self.regularize
        if self.dedup:
            def left_step(l, a, b, want):
                if want:
                    return both(lambda k, u, v: st.left(l, u, v, Bp[k][l], UBp[k][l], False), a, b)
                return both(lambda k, u, v: st.left(l, u, v, Bp[k][l], UBp[k][l], False, False)[0], a, b), None
            LB, LXs = self._left_envs_dedup(
                left_step,
                lambda l: both(lambda k: st.open_left(l, UBp[k][l])), lambda l, v: transfer('L', l, v), ph_l, tol)
            o1, oh, oy = self._right_envs_dedup(
                lambda l, a, b, c, ov: both(lambda k, u, v, w: st.right(l, u, v, w, Bp[k][l], UBp[k][l], ov), a, b, c),
                lambda l, b, c: both(lambda k, v, w: st.right_h(l, v, w), b, c), lambda l, v: transfer('R', l, v), ph_r, tol,
                cp.zeros(int(self.oR1[0][-1]) or 1, dtype=cp.complex128))
        else:
            # left B-environments (as _left_envs)
            LX0 = ph_l*both(lambda k: st.open_left(L-1, UBp[k][L-1])); X = cp.zeros(int(self.oLB[0][-1]) or 1, dtype=cp.complex128); lx = LX0
            for l in range(L):
                X, lx = both(lambda k, a, b: st.left(l, a, b, Bp[k][l], UBp[k][l], False), X, lx)

            def lhs_l(v):
                Y = v
                for l in range(L):
                    Y = transfer('L', l, Y)
                if reg:
                    Y = Y - self.rL*cp.vdot(self.rL, v)
                return v - ph_l*Y
            rhs = ph_l*X
            if reg:
                rhs = rhs - self.rL*cp.vdot(self.rL, rhs)
            Lb, res = ug.gmres(lhs_l, rhs, None, tol); self.residuals.append(res)
            LB = [None]*L; LXs = [None]*L; X, lx = Lb, LX0
            for l in range(L):
                LB[l], LXs[l] = X, lx
                if l < L-1:
                    X, lx = both(lambda k, a, b: st.left(l, a, b, Bp[k][l], UBp[k][l], False), X, lx)
            # right B-environments (as _right_envs)
            X = cp.zeros(int(self.oR1[0][-1]) or 1, dtype=cp.complex128)
            for l in range(L-1, -1, -1):
                X = both(lambda k, a: st.right(l, a, None, None, Bp[k][l], UBp[k][l], True)[0], X)

            def lhs_r(v):
                Y = v
                for l in range(L-1, -1, -1):
                    Y = transfer('R', l, Y)
                if reg:
                    Y = Y - self.rR*cp.vdot(self.rR, v)
                return v - ph_r*Y

            def proj(b):
                return b - self.rR*cp.vdot(self.rR, b) if reg else b
            R1, res = ug.gmres(lhs_r, proj(ph_r*X), None, tol); self.residuals.append(res)
            X = R1
            for l in range(L-1, 0, -1):
                X = both(lambda k, a: st.right(l, a, None, None, Bp[k][l], UBp[k][l], True)[0], X)
            RY0 = ph_r*both(lambda k, a, b: st.right(0, a, b, None, Bp[k][0], UBp[k][0], False)[2], X, cp.zeros_like(X))
            a, b_, c_ = R1, cp.zeros_like(R1), RY0
            for l in range(L-1, -1, -1):
                a, b_, c_ = both(lambda k, u1, u2, u3: st.right(l, u1, u2, u3, Bp[k][l], UBp[k][l], False), a, b_, c_)
            Rb, res = ug.gmres(lhs_r, proj(ph_r*b_), None, tol); self.residuals.append(res)
            o1 = [None]*L; oh = [None]*L; oy = [None]*L; a, b_, c_ = R1, Rb, RY0
            for l in range(L-1, -1, -1):
                n1 = (l+1) % L; o1[n1], oh[n1], oy[n1] = a, b_, c_
                if l > 0:
                    a, b_, c_ = both(lambda k, u1, u2, u3: st.right(l, u1, u2, u3, Bp[k][l], UBp[k][l], False), a, b_, c_)
        # local terms
        y = cp.empty(self.n, dtype=cp.complex128)
        for l in range(L):
            n1 = (l+1) % L; o0 = []
            for k in (0, 1):
                h = self.HX[l].apply(Bp[k][l]).copy(); h -= self.E_ref[l]*Bp[k][l]; o0.append(h)
            piece = both(lambda k, a1, a2, a3, a4, a5: st.local(l, o0[k], a1, a2, a3, a4, a5), LB[l], LXs[l], o1[n1], oh[n1], oy[n1])
            y[int(self.xoff[l]):int(self.xoff[l+1])] = piece; del piece, o0
        st.bdep = None; del Bp, UBp
        return self.project(y) + self.shift*(x - xp)

    def _residuals(self, eng, w, mode, replay='joint', replay_host=True, keep_vectors=False):
        """Residual estimates beta_m |s_m| of the Ritz pairs of the levels w (from the tridiagonal matrix of the last
        two-vector run on eng) and, with mode = 'true', |H x - E x| of their replayed vectors.  Returns (est, true, products)."""
        import edc.hubbard.sym as hs
        from scipy.linalg import eigh_tridiagonal
        if replay not in ('joint', 'separate'):
            raise ValueError('replay must be joint or separate')
        self.replay_info = dict(mode=replay, host=bool(replay_host) if replay == 'joint' else False, overlap=(replay_host != 'sync' and bool(replay_host) and replay == 'joint'),
                                products_replay_counted=0, products_checks_counted=0, seconds_replay=0.0, seconds_checks=0.0, stats={})
        self.ritz_vectors = {}; self.ritz_energies = {}
        ri = self.replay_info; start = eng.products; t0 = time.perf_counter()
        L = eng._lanczos
        if 'dense' in L:
            return [0.0]*len(w), ([0.0]*len(w) if mode == 'true' else None), 0
        A, B = np.array(L['A']), np.array(L['B']); m = len(A); th, U = eigh_tridiagonal(A, B[:m-1]); idx = []
        for e in w:
            i = int(np.argmin(np.abs(th - e))); idx.append(i)
        est = [float(B[m-1]*abs(U[-1, i])) for i in idx]
        if mode != 'true':
            return est, None, 0
        true_ = [None]*len(w); extra = 0; seed = L['seed']; v0 = L.get('v0'); kept = {}
        joint = None
        if replay == 'joint':
            t = time.perf_counter(); before = eng.products
            # level 0 with the coefficients ground_state_vector uses (select_range=(0, 0)): the full decomposition differs in the last digits and may flip the sign (check a test run)
            coef = U[:, idx].copy(); coef[:, 0] = eigh_tridiagonal(A, B[:m-1], select='i', select_range=(0, 0))[1][:, 0]
            joint = hs.lanczos(eng, maxit=m, seed=seed, small=0, _coef=coef, v0=v0, _host=bool(replay_host), _overlap=replay_host != 'sync', _stats=ri['stats'])
            ri['products_replay_counted'] += eng.products-before; ri['seconds_replay'] += time.perf_counter()-t
            if not replay_host:
                joint = [cp.asnumpy(v) for v in joint]          # release all device sums before checking any level
            cp.get_default_memory_pool().free_all_blocks()
        for q in range(1, len(w)):                                     # the higher levels first: ground_state_vector may start new runs
            if replay == 'separate':
                t = time.perf_counter(); before = eng.products
                psi = hs.lanczos(eng, maxit=m, seed=seed, small=0, _coef=U[:, idx[q]], v0=v0); extra += m
                ri['products_replay_counted'] += eng.products-before; ri['seconds_replay'] += time.perf_counter()-t
            else:
                psi = cp.asarray(joint[q]); joint[q] = None
            norm = (lambda v: np.sqrt(eng.dot(v, v).real)) if self.link.size > 1 else cp.linalg.norm
            dot = eng.dot if self.link.size > 1 else cp.vdot
            psi = psi/norm(psi); hp = cp.zeros_like(psi); eng.matvec(psi, hp); E = float(cp.real(dot(psi, hp))); true_[q] = float(norm(hp - E*psi)); extra += 1
            self.ritz_energies[q] = E
            kept[q] = cp.asnumpy(psi); del psi, hp                          # on the host: the overlaps below need all levels at once
            if replay == 'joint':
                cp.get_default_memory_pool().free_all_blocks()
        eng._lanczos = L
        if replay == 'separate':                              # keep the old call, including its replay and refinement memory lifetimes
            psi0, E0, r0 = hs.ground_state_vector(eng, refine=2)
            ri['products_replay_counted'] += m-1; ri['seconds_replay'] += eng._ground_replay_seconds
        else:
            psi0, E0, r0 = hs.ground_state_vector(eng, refine=2, psi=joint.pop(0))   # popped: the host copy dies once it is on the device (no third host vector)
        true_[0] = float(r0); extra += m + 1
        self.ritz_energies[0] = float(E0)
        norm0 = np.sqrt(eng.dot(psi0, psi0).real) if self.link.size > 1 else cp.linalg.norm(psi0)
        kept[0] = cp.asnumpy(psi0/norm0); del psi0; cp.get_default_memory_pool().free_all_blocks()
        ri['products_checks_counted'] = eng.products-start-ri['products_replay_counted']
        ri['seconds_checks'] = time.perf_counter()-t0-ri['seconds_replay']
        if replay == 'joint':
            extra = eng.products-start
        hostdot = lambda a, b: self.link.allreduce_sum(np.vdot(a, b)) if self.link.size > 1 else np.vdot(a, b)
        self.overlaps = {(a, b): float(abs(hostdot(kept[a], kept[b]))) for a in kept for b in kept if a < b}   # |<x_a|x_b>| of the replayed vectors
        xo = self.xoff                                                      # share of each cell layer in the norm of each level (B = V_L X: <Phi|Phi> = sum_l |X_l|^2), a fingerprint for following levels in a parameter
        if self.link.size > 1:
            xo = self.local_xoff
            self.layer_weights = {q: [float(self.link.allreduce_sum(np.vdot(v[xo[l]:xo[l+1]], v[xo[l]:xo[l+1]]).real if l in self.own else 0)) for l in range(self.L)] for q, v in kept.items()}
        else:
            self.layer_weights = {q: [float(np.vdot(v[xo[l]:xo[l+1]], v[xo[l]:xo[l+1]]).real) for l in range(len(xo)-1)] for q, v in kept.items()}
        if keep_vectors:
            self.ritz_vectors = kept
        del kept
        return est, true_, extra

    def lowest(self, p, k=2, tol=1e-8, maxit=300, env_tol=1e-12, seed=0, cycle=80, budget_gb=8.0, method='lanczos2', level_tol=1e-10, residuals='estimate', replay='joint', replay_host=True):
        """method: 'lanczos2' (default; the ED engine's two-vector Lanczos, edc.hubbard.sym.lanczos: Paige form, no
        re-orthogonalisation, the k lowest distinct levels of the tridiagonal matrix, stop when they change by less than
        level_tol for three steps; two vectors of memory; no eigenvectors: X is None), 'thick' (all k levels together,
        thick restart, `cycle` vectors capped by budget_gb; maxit products per level) or 'restart' (level by level,
        restart from one Ritz vector).  As in the fast ED code's solver, not a block-storing one.
        residuals (lanczos2): 'estimate' = beta_m |s_m| of each level's Ritz pair from the tridiagonal matrix of the run (no
        extra products); 'true' = also |H x - E x| of the replayed Ritz vectors (the ED engine's replay: the lowest level by
        edc.hubbard.sym.ground_state_vector with its refinement, the others by replaying the run with their Ritz
        coefficients).  Recorded in info['levels'] (residual, residual_estimate).  replay='joint' sums all levels in one
        replay, by default in host memory with copies and sums overlapped with products; 'separate' keeps the previous per-level replays for checks."""
        real = abs(np.sin(p)) < 1e-14; dt = np.float64 if real else np.complex128; self.residuals = []; t0 = time.perf_counter(); ov = {}; its = extra = None
        assert self.link.size == 1 or method == 'lanczos2', 'split A uses the two-vector Lanczos engine'
        seconds_solve = seconds_residuals = None; counted = None; self.replay_info = None
        cycle = int(max(12, min(cycle, budget_gb*2**30 // (self.n*np.dtype(dt).itemsize))))
        if method == 'lanczos2':
            import edc.hubbard.sym as hs
            eng = _LanczosEngine(self, p, env_tol, real)
            ts = time.perf_counter()
            e, its, _ = hs.lanczos(eng, tol=level_tol, maxit=maxit*k, seed=seed+42, nev=k, stable=3, small=64)
            seconds_solve = time.perf_counter()-ts; solve_products = eng.products
            w = np.array([e] if k == 1 else e, dtype=float); X = None; cycle = 2
            ts = time.perf_counter(); est, true_, extra = self._residuals(eng, w, residuals, replay=replay, replay_host=replay_host)
            seconds_residuals = time.perf_counter()-ts; counted = dict(solve=solve_products, residuals=eng.products-solve_products)
            info = [dict(level=q, applications=(its + extra) if q == 0 else 0, residual=(true_[q] if true_ is not None else est[q]), residual_estimate=est[q],
                         residual_true=(true_[q] if true_ is not None else None)) for q in range(len(w))]
            ov = getattr(self, 'overlaps', {}) if true_ is not None else {}
        elif method == 'thick':
            w, X, info = lowest_thick(lambda v: self.apply(v, p, env_tol), self.n, k, dt, tol, maxit*k, seed, project=self.project, cycle=max(cycle, k+2))
        else:
            w, X, info = lowest(lambda v: self.apply(v, p, env_tol), self.n, k, dt, tol, maxit, seed, project=self.project, cycle=cycle)
        self.info = dict(seconds=time.perf_counter()-t0, applications=sum(i['applications'] for i in info), levels=info, worst_linear_residual=max(self.residuals) if self.residuals else 0.0,
                         peak_gb=cp.get_default_memory_pool().total_bytes()/2**30, parameters=self.n, lanczos_cycle=cycle,
                         products_solve=(its if method == 'lanczos2' else None), products_replay=(extra if method == 'lanczos2' else None),
                         replay=replay, replay_host=replay_host, seconds_solve=seconds_solve, seconds_residuals=seconds_residuals, products_counted=counted, replay_info=self.replay_info,
                         residuals=residuals, level_tol=level_tol,
                         overlaps={f'{a}-{b}': v for (a, b), v in (ov.items() if method == 'lanczos2' else [])})
        return w, X, self.info


def level_record(info):
    """The residual numbers of every level of one `lowest()` call, shaped for a driver's JSON.

    `residual_estimate` = beta_m |s_m| of the Ritz pair from the tridiagonal matrix of the run; it costs nothing and is
    recorded by every run.  `residual_true` = |H x - E x| of the replayed Ritz vector: it costs one more pass over the
    whole run and is None when the run was made with residuals='estimate'.  `true_residuals` is kept as
    the older key with the same value, so an existing reader sees null instead of a number it would misread.

    Why both: a driver that writes `true_residuals=[level['residual']]` while running residuals='estimate' labels the
    estimates as measured residuals.  Two named keys plus `residual_mode` make that impossible.
    """
    lv = sorted(info.get('levels') or [], key=lambda d: d.get('level', 0))
    est = [None if x.get('residual_estimate') is None else float(x['residual_estimate']) for x in lv]
    tru = [x.get('residual_true') for x in lv]
    tru = None if (not tru or any(v is None for v in tru)) else [float(v) for v in tru]
    return dict(residual_mode=info.get('residuals'), residual_estimate=est, residual_true=tru, true_residuals=tru)


def transfer_spectrum(ex, k=4, m=80, seed=0):
    """The k largest eigenvalues (by modulus) of the transfer matrix of one unit cell in the charge sector ex.sigma
    (bra A_L, ket A_R relabelled by sigma: the same spectrum as A_L with A_L, since A_R = C^-1 A_L C up to the relabelling).
    Correlation lengths in unit cells: xi = -1 / ln |lambda|.  In the trivial sector the largest eigenvalue is 1 (the
    state itself).  Two Arnoldi passes of m steps on the device (the second started from the sum of the first pass's k
    leading Ritz vectors); returns the eigenvalues of the second pass and the largest change of a modulus between the
    passes (an estimate of their accuracy)."""
    L = ex.L; n = int(ex.oLB[0][-1]); rng = cp.random.default_rng(seed)

    def T(v):
        for l in range(L):
            v = ex.BL[l].apply(v) if ex.batched else ex._left_step(l, v, None, transfer_only=True)[0]
        return v

    def arnoldi(v):
        mm = min(m, n); V = cp.empty((mm+1, n), dtype=cp.complex128); V[0] = v/cp.linalg.norm(v); H = np.zeros((mm+1, mm), dtype=np.complex128); kk = mm
        for j in range(mm):
            w, c, h = ug.orth2(V, j+1, T(V[j]).astype(cp.complex128)); H[:j+1, j] = c; H[j+1, j] = h
            if h < 1e-14:
                kk = j+1; break
            V[j+1] = w/h
        ev, Y = np.linalg.eig(H[:kk, :kk]); order = np.argsort(-np.abs(ev)); ev, Y = ev[order], Y[:, order]
        start = cp.asarray(Y[:, :k].sum(axis=1)) @ V[:kk]; del V
        return ev[:k], start
    e1, start = arnoldi(rng.standard_normal(n) + 1j*rng.standard_normal(n)); e2, _ = arnoldi(start)
    kk = min(len(e1), len(e2)); return e2, float(np.abs(np.abs(e1[:kk]) - np.abs(e2[:kk])).max()) if kk else 0.0
