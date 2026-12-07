#!/usr/bin/env python3
"""Transfer steps of the infinite-cylinder code (edc.umps.vumps environments, edc.umps.excitations B-environments) in the form of
the production layer product (follow the fast engine): the label products of one step as grouped cuBLAS
calls (cublasDgemmGroupedBatched through edc.dmrg.gpu._cublas, here with transposes), the layout change by the
engine's m2u / u2m_add kernels, every buffer allocated once.  Replaces edc.umps.batch (zero-padded stacks with a gather
per call, about 9 parameter vectors per direction) and the per-label loops.

    LeftTransferG(T, left, right, n_out, scratch)    new_j = U_bra_j^T m2u(E_i K_i)_j
    RightTransferG(T, left, right, n_out, scratch)   new_i = Bra_i u2m(U_ket_j F_j^T)_i^T
        .load(ket_or_bra_flat, u_flat)   the fixed tensors (views, no copies; call again when they are replaced)
        .apply(env_flat) -> new flat array (real or complex environments; complex = two real passes)

`left` and `right` are the tuples of edc.umps.batch (same meaning).  T is the PlanDev of the plan whose M and U layouts the
intermediate lives in.  `scratch` (make_scratch) is shared by the transfers of one object: two blocks of the largest plan size (the
intermediate of a step is consumed before the next step starts).  Tests: test_ugroup.py against the label loops."""
import ctypes
import numpy as np
import cupy as cp
import edc.dmrg.gpu as eg
import edc.dmrg.gpu as e3g


class GroupedOp:
    """C_p (+)= op(A_p) op(B_p) for every problem p in one grouped call (row-major, C-contiguous cupy views);
    op transposes where the flag is set.  edc.dmrg.gpu.Grouped with transposes: row-major C = op(A) op(B) is
    column-major C^T = op(B)^T op(A)^T, so cuBLAS gets (m', n', k') = (cols C, rows C, k), first operand B (op T if
    tb), second A (op T if ta), leading dimensions = row lengths.  Without the grouped call: cupy products."""
    def __init__(self, probs, beta):
        """probs: (A, B, C, ta, tb) or (A, B, C, ta, tb, alpha); A, B, C row-major views whose rows are contiguous
        (column slices of a contiguous matrix are fine: the row stride is the leading dimension)."""
        keep = []; ld = lambda X: max(X.strides[0]//X.itemsize, X.shape[1]) if X.ndim == 2 and X.shape[0] > 1 else max(1, X.shape[1])
        for pr in probs:
            A, B, C, ta, tb = pr[:5]; al = float(pr[5]) if len(pr) > 5 else 1.0
            m, k = (A.shape[1], A.shape[0]) if ta else A.shape; k2, nn = (B.shape[1], B.shape[0]) if tb else B.shape
            assert k == k2 and C.shape == (m, nn)
            for X in (A, B, C):
                assert X.shape[1] <= 1 or X.strides[1] == X.itemsize, 'rows must be contiguous'
            if m and nn and k:
                keep.append((A, B, C, ta, tb, m, nn, k, al))
        self.probs = keep; self.beta = float(beta); self.n = n = len(keep); self.lib = e3g._cublas()
        if not n or self.lib is None:
            return
        I = ctypes.c_int*n; Dd = ctypes.c_double*n
        self.ta = I(*[1 if q[4] else 0 for q in keep]); self.tb = I(*[1 if q[3] else 0 for q in keep])
        self.m = I(*[q[6] for q in keep]); self.nn = I(*[q[5] for q in keep]); self.k = I(*[q[7] for q in keep])
        self.lda = I(*[ld(q[1]) for q in keep]); self.ldb = I(*[ld(q[0]) for q in keep]); self.ldc = I(*[ld(q[2]) for q in keep])
        self.alpha = Dd(*[q[8] for q in keep]); self.betas = Dd(*([self.beta]*n)); self.gs = I(*([1]*n))
        self.Ap = cp.asarray(np.array([B.data.ptr for A, B, *_ in keep], dtype=np.uint64)); self.Bp = cp.asarray(np.array([A.data.ptr for A, *_ in keep], dtype=np.uint64))
        self.Cp = cp.asarray(np.array([C.data.ptr for A, B, C, *_ in keep], dtype=np.uint64))

    def __call__(self):
        if not self.n:
            return
        if self.lib is None:
            for A, B, C, ta, tb, m, nn, k, al in self.probs:
                r = al*((A.T if ta else A) @ (B.T if tb else B))
                if self.beta:
                    C += r
                else:
                    C[...] = r
            return
        r = ctypes.addressof
        st = self.lib.cublasDgemmGroupedBatched(ctypes.c_void_p(cp.cuda.device.get_cublas_handle()), r(self.ta), r(self.tb), r(self.m), r(self.nn), r(self.k), r(self.alpha),
                                                ctypes.c_void_p(self.Ap.data.ptr), r(self.lda), ctypes.c_void_p(self.Bp.data.ptr), r(self.ldb), r(self.betas),
                                                ctypes.c_void_p(self.Cp.data.ptr), r(self.ldc), self.n, r(self.gs))
        if st != 0:
            raise RuntimeError(f'cublasDgemmGroupedBatched returned {st}')


def make_scratch(plans_dev):
    """The two shared blocks for the transfers of one object, sized once for its largest plan (the grouped calls keep
    pointers into them, so they are never reallocated)."""
    n = max([T.n for T in plans_dev] + [1]); return dict(a=cp.empty(n), b=cp.empty(n))


def _scratch(scratch, n):
    assert scratch['a'].size >= n and scratch['b'].size >= n, 'scratch made for smaller plans (make_scratch)'
    return scratch['a'][:n], scratch['b'][:n]


def _m2u(T, M, U):
    i32, i64 = np.int32, np.int64
    eg._launch('m2u', T.n, (M, U, i64(T.n), i32(T.nR), i32(T.S), T.Uoff, T.DR, T.cumr, T.ul, T.Moff, T.C, T.cst))


class LeftTransferG:
    """new_j = U_bra_j^T m2u(E_i K_i)_j.  left: (i, env offset, a_i, k_i, K offset, C_i); right: (j, U_bra offset, R_j, d_j,
    output offset, e_j) as in edc.umps.batch.LeftTransfer."""
    def __init__(self, T, left, right, n_out, scratch):
        p = T.p; self.T = T; self.n_out = n_out; self.scratch = scratch
        self.left = [x for x in left if x[2] and x[3] and x[5]]; self.right = [x for x in right if x[2] and x[3] and x[5]]
        for i, eo, a, k, ko, C in self.left:
            assert a*C == int(p.Moff[i+1]-p.Moff[i]), 'rows of the product differ from the plan'
        for j, uo, R, d, oo, e in self.right:
            assert R*e == int(p.Uoff[j+1]-p.Uoff[j]), 'columns of the product differ from the plan'
        self.n_env = max([eo+a*k for i, eo, a, k, ko, C in self.left] + [1]); self.E = cp.zeros(self.n_env); self.out = cp.zeros(max(1, n_out)); self.ok = False

    def load(self, ket, ubra):
        p = self.T.p; P, PU = _scratch(self.scratch, self.T.n); self.P, self.PU = P, PU
        self.g1 = GroupedOp([(self.E[eo:eo+a*k].reshape(a, k), ket[ko:ko+k*C].reshape(k, C), P[int(p.Moff[i]):int(p.Moff[i+1])].reshape(a, C), False, False)
                             for i, eo, a, k, ko, C in self.left], 0.0)
        self.g2 = GroupedOp([(ubra[uo:uo+R*d].reshape(R, d), PU[int(p.Uoff[j]):int(p.Uoff[j+1])].reshape(R, e), self.out[oo:oo+d*e].reshape(d, e), True, False)
                             for j, uo, R, d, oo, e in self.right], 0.0)
        self._keep = (ket, ubra); self.ok = True
        return self

    def _real(self, env):
        self.E[...] = env[:self.n_env]; self.P.fill(0.0); self.out.fill(0.0); self.g1(); _m2u(self.T, self.P, self.PU); self.g2(); return self.out.copy()

    def apply(self, env):
        if cp.iscomplexobj(env):
            return self._real(cp.ascontiguousarray(env.real)) + 1j*self._real(cp.ascontiguousarray(env.imag))
        return self._real(env)


class RightTransferG:
    """new_i = Bra_i u2m(U_ket_j F_j^T)_i^T.  right: (j, U_ket offset, R_j, k_j, F offset, e_j); left: (i, bra offset, b_i, C_i,
    output offset, a_i) as in edc.umps.batch.RightTransfer."""
    def __init__(self, T, left, right, n_out, scratch):
        p = T.p; self.T = T; self.n_out = n_out; self.scratch = scratch
        self.left = [x for x in left if x[2] and x[3] and x[5]]; self.right = [x for x in right if x[2] and x[3] and x[5]]
        for j, uo, R, k, fo, e in self.right:
            assert R*e == int(p.Uoff[j+1]-p.Uoff[j]), 'rows of the product differ from the plan'
        for i, bo, b, C, oo, a in self.left:
            assert a*C == int(p.Moff[i+1]-p.Moff[i]), 'columns of the product differ from the plan'
        self.n_env = max([fo+e*k for j, uo, R, k, fo, e in self.right] + [1]); self.F = cp.zeros(self.n_env); self.out = cp.zeros(max(1, n_out)); self.ok = False

    def load(self, bra, uket):
        p = self.T.p; OU, OM = _scratch(self.scratch, self.T.n); self.OU, self.OM = OU, OM
        self.g1 = GroupedOp([(uket[uo:uo+R*k].reshape(R, k), self.F[fo:fo+e*k].reshape(e, k), OU[int(p.Uoff[j]):int(p.Uoff[j+1])].reshape(R, e), False, True)
                             for j, uo, R, k, fo, e in self.right], 0.0)
        self.g2 = GroupedOp([(bra[bo:bo+b*C].reshape(b, C), OM[int(p.Moff[i]):int(p.Moff[i+1])].reshape(a, C), self.out[oo:oo+b*a].reshape(b, a), False, True)
                             for i, bo, b, C, oo, a in self.left], 0.0)
        self._keep = (bra, uket); self.ok = True
        return self

    def _real(self, env):
        self.F[...] = env[:self.n_env]; self.OU.fill(0.0); self.OM.fill(0.0); self.out.fill(0.0); self.g1(); self.T.u2m_add(self.OU, self.OM); self.g2(); return self.out.copy()

    def apply(self, env):
        if cp.iscomplexobj(env):
            return self._real(cp.ascontiguousarray(env.real)) + 1j*self._real(cp.ascontiguousarray(env.imag))
        return self._real(env)


class Growth:
    """edc.dmrg.gpu.grow_left_dev / grow_right_dev for one layer of a uniform state, in the form of the product: the
    plan's device tables made once (PlanDev of the caller), the slab stacks of the tensor made once per load (the same
    A_L, A_R pass through the layer several times per environment solve), the label products as grouped calls, the
    inputs copied into fixed buffers.  Same arithmetic as the engine's functions (tests: test_umps_gpu.py)."""
    def __init__(self, model, tables, r, T):
        import edc.dmrg.gpu as e2
        p = T.p; self.p = p; self.T = T; self.r = r; md = model
        self.hasL = md.site_ls[r] >= 0 and r > 0; self.hasR = md.site_rs[r] >= 0 and r < md.n-1; sc = e2._scaled(md)
        self.tL = tables.L[md.site_ls[r]] if self.hasL else None; self.tR = tables.R[md.site_rs[r]] if self.hasR else None
        self.tLs = sc[0][md.site_ls[r]] if self.hasL else None; self.tRs = sc[1][md.site_rs[r]] if self.hasR else None; self.tH = tables.H[md.site_kind[r]]
        self.LHb = cp.zeros(max(1, int(p.LHoff[-1]))); self.GLb = cp.zeros(max(1, int(p.GLoff[-1]))); self.RHb = cp.zeros(max(1, int(p.RHoff[-1]))); self.GRb = cp.zeros(max(1, int(p.GRoff[-1])))
        self.phi = cp.zeros(T.n); self.pU = cp.zeros(T.n); self.oU = cp.zeros(T.n)
        self.LHn = cp.zeros(max(1, int(p.RHoff[-1]))); self.LHt = cp.zeros_like(self.LHn); self.GLn = cp.zeros(max(1, int(p.GLoffR[-1])))
        self.RHn = cp.zeros(max(1, int(p.LHoff[-1]))); self.RHt = cp.zeros_like(self.RHn); self.GRn = cp.zeros(max(1, int(p.GRoffL[-1])))
        self.left = [(i, int(p.DL[i]), int(p.C[i]), int(p.WL[i])) for i in range(p.nL) if p.DL[i] and p.C[i]]
        self.right = [(j, int(p.DR[j]), int(p.R[j]), int(p.WR[j])) for j in range(p.nR) if p.DR[j] and p.R[j]]

    def load_left(self, M):
        """A_L of the layer (M layout): its U layout, S^L (left terms) and scaled S^R, and the grouped calls of grow_left."""
        p, T = self.p, self.T; self.ML = M; self.UL = T.m2u(M)
        self.SL = T.sl(M, self.tL) if self.hasL else None; self.SRs = T.sr(self.UL, self.tRs) if self.hasR else None
        Mv = lambda i: M[int(p.Moff[i]):int(p.Moff[i+1])].reshape(int(p.DL[i]), int(p.C[i])); ph = lambda i: self.phi[int(p.Moff[i]):int(p.Moff[i+1])].reshape(int(p.DL[i]), int(p.C[i]))
        self.gl1 = GroupedOp([(self.LHb[int(p.LHoff[i]):int(p.LHoff[i+1])].reshape(D, D), Mv(i), ph(i), False, False) for i, D, C, W in self.left], 0.0)
        self.gl2 = GroupedOp([(self.GLb[int(p.GLoff[i]):int(p.GLoff[i+1])].reshape(D, W), self.SL[int(T.SLoff_h[i]):int(T.SLoff_h[i+1])].reshape(W, C), ph(i), False, False)
                              for i, D, C, W in self.left if W and self.hasL], 1.0)
        Uv = lambda X, j: X[int(p.Uoff[j]):int(p.Uoff[j+1])].reshape(int(p.R[j]), int(p.DR[j]))
        self.gl3 = GroupedOp([(Uv(self.UL, j), Uv(self.pU, j), self.LHn[int(p.RHoff[j]):int(p.RHoff[j+1])].reshape(D, D), True, False) for j, D, R, W in self.right], 0.0)
        self.gl4 = GroupedOp([(Uv(self.pU, j), Uv(self.UL, j), self.LHt[int(p.RHoff[j]):int(p.RHoff[j+1])].reshape(D, D), True, False) for j, D, R, W in self.right], 0.0)
        self.gl5 = GroupedOp([(Uv(self.UL, j), self.SRs[int(T.SRoff_h[j]):int(T.SRoff_h[j+1])].reshape(R, W), self.GLn[int(p.GLoffR[j]):int(p.GLoffR[j+1])].reshape(D, W), True, False)
                              for j, D, R, W in self.right if W and self.hasR], 0.0)
        return self

    def grow_left(self, LH, GL):
        self.LHb[...] = LH[:self.LHb.size]; self.GLb[...] = GL[:self.GLb.size]; self.phi.fill(0.0); self.gl1(); self.gl2()
        U = self.pU; e3 = self.T; i32, i64 = np.int32, np.int64
        eg._launch('m2u', e3.n, (self.phi, U, i64(e3.n), i32(e3.nR), i32(e3.S), e3.Uoff, e3.DR, e3.cumr, e3.ul, e3.Moff, e3.C, e3.cst)); self.T.hr_add(self.UL, U, self.tH)
        self.LHn.fill(0.0); self.LHt.fill(0.0); self.GLn.fill(0.0); self.gl3(); self.gl4(); self.gl5()
        return 0.5*(self.LHn + self.LHt), self.GLn.copy()

    def load_right(self, M):
        """A_R of the layer (M layout): its U layout, S^R (right terms) and scaled S^L, and the grouped calls of grow_right."""
        p, T = self.p, self.T; self.MR = M; self.UR = T.m2u(M)
        self.SR = T.sr(self.UR, self.tR) if self.hasR else None; self.SLs = T.sl(M, self.tLs) if self.hasL else None
        Uv = lambda X, j: X[int(p.Uoff[j]):int(p.Uoff[j+1])].reshape(int(p.R[j]), int(p.DR[j]))
        self.gr1 = GroupedOp([(Uv(self.UR, j), self.RHb[int(p.RHoff[j]):int(p.RHoff[j+1])].reshape(D, D), Uv(self.oU, j), False, False) for j, D, R, W in self.right], 0.0)
        self.gr2 = GroupedOp([(self.SR[int(T.SRoff_h[j]):int(T.SRoff_h[j+1])].reshape(R, W), self.GRb[int(p.GRoff[j]):int(p.GRoff[j+1])].reshape(W, D), Uv(self.oU, j), False, False)
                              for j, D, R, W in self.right if W and self.hasR], 1.0)
        Mv = lambda X, i: X[int(p.Moff[i]):int(p.Moff[i+1])].reshape(int(p.DL[i]), int(p.C[i]))
        self.gr3 = GroupedOp([(Mv(self.phi, i), Mv(M, i), self.RHn[int(p.LHoff[i]):int(p.LHoff[i+1])].reshape(D, D), False, True) for i, D, C, W in self.left], 0.0)
        self.gr4 = GroupedOp([(Mv(M, i), Mv(self.phi, i), self.RHt[int(p.LHoff[i]):int(p.LHoff[i+1])].reshape(D, D), False, True) for i, D, C, W in self.left], 0.0)
        self.gr5 = GroupedOp([(self.SLs[int(T.SLoff_h[i]):int(T.SLoff_h[i+1])].reshape(W, C), Mv(M, i), self.GRn[int(p.GRoffL[i]):int(p.GRoffL[i+1])].reshape(W, D), False, True)
                              for i, D, C, W in self.left if W and self.hasL], 0.0)
        return self

    def grow_right(self, RH, GR):
        self.RHb[...] = RH[:self.RHb.size]; self.GRb[...] = GR[:self.GRb.size]; self.oU.fill(0.0); self.gr1(); self.gr2()
        self.T.hr_add(self.UR, self.oU, self.tH); self.phi.fill(0.0); self.T.u2m_add(self.oU, self.phi)
        self.RHn.fill(0.0); self.RHt.fill(0.0); self.GRn.fill(0.0); self.gr3(); self.gr4(); self.gr5()
        return 0.5*(self.RHn + self.RHt), self.GRn.copy()


class HCDirect:
    """H_C on one bond from the environments of that bond (edc.umps.vumps.UniformGPU.hc_direct) as four grouped calls:
    out_i = LH_i X_i + X_i RH_i^T + GL_i T_i with T_i (W x D_i) the stack of f_t X_k GR_i[t-block, :] in the column
    order of GL_i.  One problem per output block in every call (problems of one grouped call may run concurrently: two
    of them adding into the same block race; the engine's calls never share an output either).  Environments and the
    vector are copied into fixed buffers, so the pointer arrays are made once per set of plans."""
    def __init__(self, rows, n, nLH, nGL, nGR):
        self.X = cp.zeros(max(1, n)); self.out = cp.zeros(max(1, n)); self.LH = cp.zeros(max(1, nLH)); self.RH = cp.zeros(max(1, nLH))
        self.GL = cp.zeros(max(1, nGL)); self.GR = cp.zeros(max(1, nGR)); self.n = n
        Ws = {}
        for i, Di, oi, terms in rows:
            for k, Dk, ok, gl0, W, wl, gr0, wr, f in terms:
                Ws[i] = (gl0, W)
        to = {}; o = 0
        for i, Di, oi, terms in rows:
            if i in Ws:
                to[i] = o; o += Ws[i][1]*Di
        self.T = cp.zeros(max(1, o))                                       # rows of terms without a source label stay zero
        blk = lambda a, o_, r, c: a[o_:o_+r*c].reshape(r, c); p1, p2, p3, p4 = [], [], [], []
        for i, Di, oi, terms in rows:
            Xi, Oi = blk(self.X, oi, Di, Di), blk(self.out, oi, Di, Di)
            p1.append((blk(self.LH, oi, Di, Di), Xi, Oi, False, False)); p2.append((Xi, blk(self.RH, oi, Di, Di), Oi, False, True))
            if i not in Ws:
                continue
            gl0, W = Ws[i]; Ti = blk(self.T, to[i], W, Di)
            for k, Dk, ok, gl0_, W_, wl, gr0, wr, f in terms:
                p3.append((blk(self.X, ok, Dk, Dk), self.GR[gr0:gr0+W*Di].reshape(W, Di)[wr:wr+Dk, :], Ti[wl:wl+Dk, :], False, False, f))
            p4.append((self.GL[gl0:gl0+Di*W].reshape(Di, W), Ti, Oi, False, False))
        self.g = [GroupedOp(p1, 0.0), GroupedOp(p2, 1.0), GroupedOp(p3, 0.0), GroupedOp(p4, 1.0)]

    def load(self, LH, RH, GL, GR):
        for dst, src in ((self.LH, LH), (self.RH, RH), (self.GL, GL), (self.GR, GR)):
            m = min(dst.size, src.size); dst[:m] = src[:m]
        return self

    def __call__(self, X):
        self.X[:self.n] = X[:self.n]; self.out.fill(0.0)
        for g in self.g:
            g()
        return self.out[:self.n].copy()
