#!/usr/bin/env python3
"""Uniform matrix-product states of the layer engine on the GPU: the singlet background of an
INFINITE cylinder by VUMPS, on the device machinery of the finite layer DMRG (edc.dmrg.gpu*: plans, slab kernels,
products with the effective Hamiltonian of a layer, growth of the environments).

    geo = Geometry(model, L)                    the unit cell = layers r0 ... r0+L-1 of a finite model (r0 = L by default);
                                                the model must hold at least r0 + L + 1 layers and repeat with period L
    psi = UniformGPU(geo, dims)                 dims[l] = {(M, K): size} of the bond left of cell layer l, labels relative to
                                                half filling of everything to the left (as explore/kagome_inf/umps.py)
    psi.from_host(u) / psi.to_host(cell)        exchange with the numpy reference implementation (umps.Uniform)
    psi.vumps(tol, maxit, log)                  A_L, A_R, A_C, C; energy per cell psi.e

Representation.  Every layer tensor is one flat device array in the M layout of the engine's Plan for that layer
(per left label i a matrix D_i x C_i, columns = (layer state, right state)); a bond matrix C is one flat array with a
D_i x D_i block per label.  The bond after the last cell layer is the first bond of the next cell: the same labels
shifted by the spins of one cell, hence the same order and the same flat layouts.

Environments (energy per cell subtracted, as in the numpy code): the left ones LH (Hamiltonian of everything to the
left) and GL (stacked half-finished coupling terms) by edc.dmrg.gpu.grow_left_dev through the cell; the fixed point of
the affine map LH -> T(LH) + b is solved by GMRES on the device, (1 - T + |1)(rho|) X = b - (rho|b) 1.  Same on the
right with grow_right_dev.  This is how mature codes do it too (MPSKit.jl solves its environments with a Krylov linear
solver; read 2026-11-25).

Effective Hamiltonians.  H_AC of a layer: edc.dmrg.gpu.Product with these environments.  H_C of the bond right of
layer l: A_L^T H_AC(l) A_L (exact for a left-orthonormal A_L: the left part becomes the grown environment, the right
part is unchanged; at the end of the cell the grown environment is LH[0] + eL 1, and the difference is subtracted).
VUMPS takes the faster of the two, measured per bond (_hc_choice): the direct form hc_direct (LH X + X RH^T +
couplings from the stacks of the bond) is launch-bound at small D; the two agree to rounding (test_umps_gpu).  Gauge: A_L, A_R from A_C and C by polar
decompositions per label (cuSOLVER SVD).

Tests: test_umps_gpu.py (against explore/kagome_inf/umps.py on the ladder and on YC4)."""
import time, math
import numpy as np
import cupy as cp
import edc.dmrg.layer as ed
import edc.dmrg.gpu as eg
import edc.dmrg.gpu as e2
import edc.dmrg.gpu as e3g
import edc.umps.batch as ub
import edc.umps.group as ugr
import edc.umps.slab as us
import edc.umps.excitations_dist as dist

def orth2(V, k, w):
    """Two passes of classical Gram-Schmidt of w against the rows V[:k] on the device.  Returns (w, c, h): c = V^H w summed
    over both passes (host), h = |w| after them (host), read back in ONE transfer (the step read back three times before).
    V^H w is formed as conj(V conj(w)), so a complex basis is never copied to conjugate it."""
    cplx = cp.iscomplexobj(V)
    proj = (lambda x: (V[:k] @ x.conj()).conj()) if cplx else (lambda x: V[:k] @ x)
    c1 = proj(w); w = w - V[:k].T @ c1; c2 = proj(w); w = w - V[:k].T @ c2
    out = cp.asnumpy(cp.concatenate([c1 + c2, cp.linalg.norm(w).reshape(1).astype(c1.dtype)]))
    return w, out[:k], float(abs(out[k]))


def gmres(apply, b, x0=None, tol=1e-12, restart=60, maxiter=40):
    """Solve apply(x) = b on the device by restarted GMRES (Arnoldi with two passes of classical Gram-Schmidt, the small
    least-squares problem on the host).  An exact breakdown of the Krylov space ends the cycle with the exact solution
    (cupyx's gmres returned NaN there: seen on YC4 at K = 1).  Returns x and the relative residual."""
    n = b.size; nb = float(cp.linalg.norm(b))
    if n == 0 or nb == 0.0:
        return cp.zeros_like(b), 0.0
    x = cp.zeros_like(b) if x0 is None else x0.astype(b.dtype, copy=True); m = min(restart, n); cplx = cp.iscomplexobj(b)
    for cycle in range(maxiter):
        r = b - apply(x) if (cycle or x0 is not None) else b.copy(); beta = float(cp.linalg.norm(r))
        if beta <= tol*nb:
            return x, beta/nb
        V = cp.empty((m+1, n), dtype=b.dtype); V[0] = r/beta; H = np.zeros((m+1, m), dtype=np.complex128 if cplx else np.float64); k = 0
        for j in range(m):
            w, c, h = orth2(V, j+1, apply(V[j])); H[:j+1, j] = c; H[j+1, j] = h; k = j+1      # classical Gram-Schmidt, twice; one read-back
            e = np.zeros(k+1, dtype=H.dtype); e[0] = beta; y, *_ = np.linalg.lstsq(H[:k+1, :k], e, rcond=None); res = float(np.linalg.norm(H[:k+1, :k] @ y - e))
            if h <= 1e-14*beta or res <= tol*nb:
                break
            V[j+1] = w/h
        x = x + V[:k].T @ cp.asarray(y.astype(b.dtype if cplx else np.float64)); del V
        if res <= tol*nb:
            break
    return x, float(cp.linalg.norm(apply(x) - b))/nb


def lanczos(apply, v0, tol=1e-8, maxit=40, restarts=20):
    """Lowest eigenpair of a symmetric device operator: Lanczos with full re-orthogonalisation (as
    edc.dmrg.gpu.DMRGGPU3.solve), restarted from the Ritz vector until the residual is below tol (a single run of
    maxit steps can stop short of the tolerance; VUMPS then stalls: seen on YC4 at D = 32, error 3e-5 after 500
    iterations against 1e-8 with ARPACK's restarted solver in the numpy code)."""
    n = v0.size; v = v0/cp.linalg.norm(v0); count = 0; E = None
    for rs in range(restarts):
        m = min(maxit, n); V = cp.empty((m, n)); V[0] = v; al = []; be = []; y = np.array([1.0]); k = 1; res = 0.0
        for it in range(m):
            w = apply(V[it]); count += 1; a = float(V[it] @ w); al.append(a); w -= a*V[it]
            if be:
                w -= be[-1]*V[it-1]
            w -= V[:k].T @ (V[:k] @ w); b = float(cp.linalg.norm(w))
            ev, Sv = np.linalg.eigh(np.diag(al) + np.diag(be, 1) + np.diag(be, -1)); E = float(ev[0]); y = Sv[:, 0]; res = b*abs(y[-1])
            if res < tol*max(1.0, abs(E)) or b < 1e-13 or k == n or k == m:
                break
            be.append(b); V[k] = w/b; k += 1
        v = cp.asarray(y[:k]) @ V[:k]; v /= cp.linalg.norm(v); del V
        if res < tol*max(1.0, abs(E)) or k == n:
            break
    return E, v, count


class Geometry:
    """The unit cell inside a finite model: layers r0 ... r0+L-1, bonds r0 ... r0+L (the last = the first of the next cell)."""
    def __init__(self, model, L, r0=None):
        r0 = L if r0 is None else r0; self.model = model; self.L = L; self.r0 = r0; self.mod = model.mod; lat = model.lat
        assert r0 >= 1 and r0+L+1 <= model.n, 'the model must hold the cell and one layer on each side'
        assert all(f < 0 for f in model.far_kind), 'couplings two layers apart: not in the GPU back end'
        assert model.site_kind[r0+L] == model.site_kind[r0] and model.bond_kind[r0+L-1] == model.bond_kind[r0-1], 'the model does not repeat with period L'
        assert all(model.site_kind[r0+l] == model.site_kind[r0+l+L] for l in range(L) if r0+l+L < model.n)
        self.offset = [int(lat.offset[r0+l]) for l in range(L+1)]
        assert self.offset[0] % 2 == 0 and (self.offset[L] - self.offset[0]) % 2 == 0, 'the cell must start at an even offset and hold an even number of spins'
        # absolute labels of the bonds: only differences matter to the plans and kernels; a constant H0 keeps every label of
        # an infinite state (|M| can exceed the spins left of the cell in the finite model) inside the tables (0 <= m <= mmax)
        # layers with an odd number of spins (e.g. YC6): bond labels M = up - floor(o/2), so a layer at offset o
        # with n spins has layer labels m - (floor((o+n)/2) - floor(o/2)); for even layers this is m - n/2 as before
        H0 = 256; self.half = [H0 + (o-self.offset[0])//2 for o in self.offset]; self.cell_up = self.half[L]-self.half[0]; self.mmax = 2*H0 + 2*self.cell_up
        self.lhalf = [self.half[l+1] - self.half[l] for l in range(L)]                 # label shift of each cell layer
        self.tables = eg.Tables(model); self.kinds = [model.kinds[model.site_kind[r0+l]] for l in range(L)]
        self.nspin = [k.n for k in self.kinds]

    def bonds(self, dims):
        """Bond objects of the cell (absolute labels of the finite model); bond L is bond 0 shifted by one cell."""
        out = []                                                       # labels with size 0 are kept (a common label list for several bonds)
        for l in range(self.L+1):
            d = dims[l % self.L]; h = self.half[l]; lab = sorted((M+h, K % self.mod) for (M, K), v in d.items())
            assert lab[0][0] >= 0 and lab[-1][0] <= self.mmax, 'a label outside the tables'
            b = ed.Bond(lab, self.mod, self.mmax); b.dims[:] = [d[(m-h, k)] for m, k in lab]; out.append(b)
        return out

    def plans(self, bonds):
        return [ed.Plan(self.model, self.r0+l, bonds[l], bonds[l+1]) for l in range(self.L)]


def _off(sizes):
    return np.concatenate([[0], np.cumsum(np.asarray(sizes, dtype=np.int64))]).astype(np.int64)


def layout(geo, l, p, bl):
    """Blocks of a tensor of cell layer l in plan p with left bond bl: (relative left label, relative layer label, start,
    end, D_i, C_i, first column, n_q, D_j)."""
    kd = geo.kinds[l]; mod = geo.mod; out = []
    for q, idx in kd.blocks.items():
        s0 = int(idx[0]); nq = len(idx)
        for i in range(p.nL):
            Di = int(p.DL[i]); w = int(p.cw[i, s0])
            if not Di or not w:
                continue
            c0 = int(p.cst[i, s0]); out.append(((int(bl.m[i])-geo.half[l], int(bl.k[i])), (int(q[0])-geo.lhalf[l], int(q[1]) % mod), int(p.Moff[i]), int(p.Moff[i+1]), Di, int(p.C[i]), c0, nq, w))
    return out


def flat(geo, l, p, bl, blocks):
    """Block dict {(left label, layer label): (D_i, n_q, D_j)} -> flat M layout of plan p on the device."""
    M = np.zeros(p.size)
    for li, q, o0, o1, Di, Ci, c0, nq, w in layout(geo, l, p, bl):
        X = blocks.get((li, q))
        if X is not None:
            M[o0:o1].reshape(Di, Ci)[:, c0:c0+nq*w] = X.reshape(Di, nq*w)
    return cp.asarray(M)


def blocks(geo, l, p, bl, Md):
    M = cp.asnumpy(Md); return {(li, q): M[o0:o1].reshape(Di, Ci)[:, c0:c0+nq*w].reshape(Di, nq, w).copy() for li, q, o0, o1, Di, Ci, c0, nq, w in layout(geo, l, p, bl)}


class Product(e3g.ProductG):
    """The production product of the layer DMRG (edc.dmrg.gpu.ProductG: the label products as grouped cuBLAS calls,
    pointer arrays built once) with S^L and S^R in one block (as edc.dmrg.gpu) and without the timers, which
    synchronise the device after every step.  Following the fast
    engine's patterns.  Before: edc.dmrg.gpu.Product (one or two cupy matmuls per label from Python)."""
    def _t(self, key, t0):
        return t0

    def _slabs(self, nl, nr):
        buf = cp.empty(max(nl, nr))
        return buf[:nl], buf[:nr]


class _Adapter:
    """What edc.dmrg.gpu.Product reads from an engine: plan, model, tables and the four environments of one layer."""
    def __init__(self, psi, l):
        g = psi.geo; r = g.r0+l; n1 = (l+1) % g.L
        self.model = g.model; self.tables = g.tables; self.plan = {r: psi.P[l]}
        self.LH = {r: psi.LH[l]}; self.GL = {r: psi.GL[l]}; self.RH = {r+1: psi.RH[n1]}; self.GR = {r+1: psi.GR[n1]}


class UniformGPU:
    grouped_growth = True                                                  # edc.umps.group.Growth; False: edc.dmrg.gpu.grow_*_dev
    def __init__(self, geo, dims, batched=True, own=None, link=None):
        """batched=False: no batched transfer steps (they hold about 18 parameter vectors; merged layers at large D)."""
        self.own, self.link = dist.ownership(geo.L, own, link)
        self.geo = geo; self.L = geo.L; self.want_batched = batched; self.set_dims(dims); self.e = None; self.history = []; self.prof = {}

    def set_dims(self, dims):
        g = self.geo; self.dims = [dict(d) for d in dims]; self.bond = g.bonds(self.dims); self.P = g.plans(self.bond); self.T = [e2.PlanDev(p) if l in self.own else None for l, p in enumerate(self.P)]
        self.coff = [_off(self.bond[l].dims.astype(np.int64)**2) for l in range(self.L)]                       # bond matrices C[l]: bond left of layer l
        self._views()
        if not getattr(self, 'want_batched', True):                      # memory-lean (merged layers at large D): no batched buffers, and the
            self.BTL = self.BTR = None; self.batched = False; self.grouped_growth = False; return   # engine's growth (one slab stack at a time)
        sc = ugr.make_scratch([t for t in self.T if t is not None])        # only the owned plans need scratch
        self.BTL = [ugr.LeftTransferG(self.T[l], [(i, lo, Di, Di, a, Ci) for i, Di, Ci, a, b, lo in self.lab_left[l]], [(j, a, Rj, Dj, ro, Dj) for j, Dj, Rj, a, b, ro in self.lab_right[l]],
                                      int(self.P[l].RHoff[-1]), sc) if l in self.own else None for l in range(self.L)]
        self.BTR = [ugr.RightTransferG(self.T[l], [(i, a, Di, Ci, lo, Di) for i, Di, Ci, a, b, lo in self.lab_left[l]], [(j, a, Rj, Dj, ro, Dj) for j, Dj, Rj, a, b, ro in self.lab_right[l]],
                                       int(self.P[l].LHoff[-1]), sc) if l in self.own else None for l in range(self.L)]; self.batched = True

    def release(self):
        """Give back the device memory of this state (tensors, environments, cached products, growth stacks) once a
        host copy exists (to_host): the next stage's expansion then has the card to itself."""
        for name in ('AC', 'AL', 'AR', 'C', 'LH', 'RH', 'GL', 'GR', 'BTL', 'BTR', '_gw', '_hcg', '_left', '_lx0', '_rx0', '_dLH', '_slabbuf'):
            if hasattr(self, name):
                setattr(self, name, None)
        cp.get_default_memory_pool().free_all_blocks()

    def drop_batched(self):
        """Free the batched transfer steps (about 18 parameter vectors for merged layers); the environments then use the
        per-label loops.  For a background whose environments are final (excitation runs on large merged layers)."""
        self.BTL = self.BTR = None; self.batched = False; cp.get_default_memory_pool().free_all_blocks()

    def _views(self):
        """Python lists of (offsets, shapes) per label, made once per set of plans."""
        self.lab_left = []; self.lab_right = []
        for p in self.P:
            self.lab_left.append([(i, int(p.DL[i]), int(p.C[i]), int(p.Moff[i]), int(p.Moff[i+1]), int(p.LHoff[i])) for i in range(p.nL) if p.DL[i] and p.C[i]])
            self.lab_right.append([(j, int(p.DR[j]), int(p.R[j]), int(p.Uoff[j]), int(p.Uoff[j+1]), int(p.RHoff[j])) for j in range(p.nR) if p.DR[j] and p.R[j]])

    # ---------------------------------------------------------------- exchange with the numpy implementation
    def _flat(self, l, blocks_):
        return flat(self.geo, l, self.P[l], self.bond[l], blocks_)

    def _blocks(self, l, Md):
        return blocks(self.geo, l, self.P[l], self.bond[l], Md)

    def _cflat(self, l, Cd):
        b = self.bond[l]; h = self.geo.half[l]; out = np.zeros(int(self.coff[l][-1]))
        for i in range(b.n):
            D = int(b.dims[i])
            if D:
                out[self.coff[l][i]:self.coff[l][i+1]] = Cd[(int(b.m[i])-h, int(b.k[i]))].ravel()
        return cp.asarray(out)

    def _cblocks(self, l, Cf):
        b = self.bond[l]; h = self.geo.half[l]; C = cp.asnumpy(Cf)
        return {(int(b.m[i])-h, int(b.k[i])): C[self.coff[l][i]:self.coff[l][i+1]].reshape(int(b.dims[i]), int(b.dims[i])).copy() for i in range(b.n) if b.dims[i]}

    def from_host(self, u):
        """Tensors of a umps.Uniform with the same sector sizes."""
        assert [dict((k, v) for k, v in d.items() if v) for d in u.dims] == [dict((k, v) for k, v in d.items() if v) for d in self.dims], 'sector sizes differ'
        self.AC = [self._flat(l, u.AC[l]) if l in self.own else None for l in range(self.L)]; self.C = [self._cflat(l, u.C[l]) if l in self.own else None for l in range(self.L)]
        self.AL = [self._flat(l, u.AL[l]) if l in self.own else None for l in range(self.L)]; self.AR = [self._flat(l, u.AR[l]) if l in self.own else None for l in range(self.L)]
        return self

    def to_host(self, cell):
        import umps                                                    # explore/kagome_inf (on sys.path of the caller)
        u = umps.Uniform(cell, self.dims)
        for l in range(self.L):
            u.AC[l] = self._blocks(l, self.AC[l]); u.AL[l] = self._blocks(l, self.AL[l]); u.AR[l] = self._blocks(l, self.AR[l]); u.C[l] = self._cblocks(l, self.C[l])
        u.e = self.e
        return u

    # ---------------------------------------------------------------- gauge
    def _normalise(self):
        for l in range(self.L):
            self.AC[l] /= cp.linalg.norm(self.AC[l]); self.C[l] /= cp.linalg.norm(self.C[l])

    @staticmethod
    def _polar(X):
        xp = cp.get_array_module(X); U, _, Vt = xp.linalg.svd(X, full_matrices=False); return U @ Vt

    def _gauge_layer(self, l, host):
        """Polar decompositions of layer l on the host (LAPACK) or on the device (cuSOLVER); returns (A_L, A_R, errL, errR)."""
        p = self.P[l]; T = self.T[l]; n1 = (l+1) % self.L; xp = np if host else cp; mv = (lambda a: cp.asnumpy(a)) if host else (lambda a: a)
        Cn = mv(self.C[n1]); co = self.coff[n1]; ACU = mv(T.m2u(self.AC[l])); ALU = xp.zeros(p.size); errL = errR = 0.0
        for j, Dj, Rj, a, b, _ in self.lab_right[l]:
            A = ACU[a:b].reshape(Rj, Dj); Cj = Cn[co[j]:co[j+1]].reshape(Dj, Dj); Q = self._polar(A) @ self._polar(Cj).T
            errL = max(errL, float(xp.abs(A - Q @ Cj).max())); ALU[a:b] = Q.ravel()
        AL = cp.zeros(p.size); T.u2m_add(cp.asarray(ALU), AL)
        Cl = mv(self.C[l]); co = self.coff[l]; AR = xp.zeros(p.size); AC = mv(self.AC[l])
        for i, Di, Ci, a, b, _ in self.lab_left[l]:
            A = AC[a:b].reshape(Di, Ci); Ci_ = Cl[co[i]:co[i+1]].reshape(Di, Di); Q = self._polar(Ci_).T @ self._polar(A)
            errR = max(errR, float(xp.abs(A - Ci_ @ Q).max())); AR[a:b] = Q.ravel()
        return AL, cp.asarray(AR), errL, errR

    def _gauge_layer_gram(self, l, cond=1e14):
        """A_L, A_R of layer l as in edc.dmrg.gpu's moves: Gram matrices of all labels with grouped calls
        on the device, the small factorisations (eigh of the Gram matrix, polar factor of the bond matrix) on the host in
        one transfer, the products back on the device with grouped calls, then one refinement pass (the second pass of
        Cholesky QR 2) for orthonormality.  polar(A) = A (A^T A)^-1/2 (tall) or (A A^T)^-1/2 A (wide); a block whose Gram
        matrix has a condition number above `cond` takes the host SVD (as the engine's ill-conditioned blocks)."""
        p = self.P[l]; T = self.T[l]; n1 = (l+1) % self.L; G = ugr.GroupedOp

        def inv_sqrt(Gm):
            w, V = np.linalg.eigh(0.5*(Gm+Gm.T)); ok = w[0] > w[-1]/cond and w[-1] > 0
            return (V*(1.0/np.sqrt(np.maximum(w, 1e-300))))@V.T, ok

        def polar_h(X):
            U, _, Vt = np.linalg.svd(X, full_matrices=False); return U @ Vt

        def blocks_of(flat, offs, shapes):
            return [flat[o:o+a*b].reshape(a, b) for o, (a, b) in zip(offs, shapes)]
        # ---- left: A_j (R_j x D_j, U layout), C_j of bond l+1;  A_L,j = polar(A_j) polar(C_j)^T
        ACU = T.m2u(self.AC[l]); lab = self.lab_right[l]; co = self.coff[n1]
        A = [ACU[a:b].reshape(Rj, Dj) for j, Dj, Rj, a, b, _ in lab]; offs = ed._off(np.array([Dj*Dj for _, Dj, *_ in lab], dtype=np.int64))
        Gb = cp.empty(max(1, int(offs[-1]))); Gv = [Gb[offs[k]:offs[k+1]].reshape(Dj, Dj) for k, (_, Dj, *_) in enumerate(lab)]
        G([(Ak, Ak, Gk, True, False) for Ak, Gk in zip(A, Gv)], 0.0)(); Gh = cp.asnumpy(Gb); Ch = cp.asnumpy(self.C[n1])
        Yh = np.zeros(int(offs[-1])); bad = []
        for k, (j, Dj, Rj, a, b, _) in enumerate(lab):
            Xi, ok = inv_sqrt(Gh[offs[k]:offs[k+1]].reshape(Dj, Dj)); Pc = polar_h(Ch[co[j]:co[j+1]].reshape(Dj, Dj))
            if not ok:
                bad.append(k)
            Yh[offs[k]:offs[k+1]] = (Xi @ Pc.T).ravel()
        Yb = cp.asarray(Yh); Yv = [Yb[offs[k]:offs[k+1]].reshape(Dj, Dj) for k, (_, Dj, *_) in enumerate(lab)]
        QU = cp.zeros(p.size); Qv = [QU[a:b].reshape(Rj, Dj) for j, Dj, Rj, a, b, _ in lab]
        G([(Ak, Yk, Qk, False, False) for Ak, Yk, Qk in zip(A, Yv, Qv)], 0.0)()
        G([(Qk, Qk, Gk, True, False) for Qk, Gk in zip(Qv, Gv)], 0.0)(); Gh = cp.asnumpy(Gb)                  # refinement: Q <- Q (Q^T Q)^-1/2
        for k, (_, Dj, *_) in enumerate(lab):
            Yh[offs[k]:offs[k+1]] = inv_sqrt(Gh[offs[k]:offs[k+1]].reshape(Dj, Dj))[0].ravel()
        Yb[...] = cp.asarray(Yh); Q2 = cp.zeros(p.size); Q2v = [Q2[a:b].reshape(Rj, Dj) for j, Dj, Rj, a, b, _ in lab]
        G([(Qk, Yk, Q2k, False, False) for Qk, Yk, Q2k in zip(Qv, Yv, Q2v)], 0.0)()
        for k in bad:                                                    # ill-conditioned blocks: host SVD
            j, Dj, Rj, a, b, _ = lab[k]; Ah = cp.asnumpy(A[k]); Q2v[k][...] = cp.asarray(polar_h(Ah) @ polar_h(Ch[co[j]:co[j+1]].reshape(Dj, Dj)).T)
        Cv = [self.C[n1][co[j]:co[j+1]].reshape(Dj, Dj) for j, Dj, *_ in lab]; E = cp.zeros(p.size); Ev = [E[a:b].reshape(Rj, Dj) for j, Dj, Rj, a, b, _ in lab]
        G([(Qk, Ck, Ek, False, False) for Qk, Ck, Ek in zip(Q2v, Cv, Ev)], 0.0)(); errL = float(cp.abs(ACU - E).max()) if lab else 0.0
        AL = cp.zeros(p.size); T.u2m_add(Q2, AL)
        # ---- right: A_i (D_i x C_i, M layout), C_i of bond l;  A_R,i = polar(C_i)^T polar(A_i)
        AC = self.AC[l]; lab = self.lab_left[l]; co = self.coff[l]
        A = [AC[a:b].reshape(Di, Ci) for i, Di, Ci, a, b, _ in lab]; offs = ed._off(np.array([Di*Di for _, Di, *_ in lab], dtype=np.int64))
        Gb = cp.empty(max(1, int(offs[-1]))); Gv = [Gb[offs[k]:offs[k+1]].reshape(Di, Di) for k, (_, Di, *_) in enumerate(lab)]
        G([(Ak, Ak, Gk, False, True) for Ak, Gk in zip(A, Gv)], 0.0)(); Gh = cp.asnumpy(Gb); Ch = cp.asnumpy(self.C[l])
        Yh = np.zeros(int(offs[-1])); bad = []
        for k, (i, Di, Ci, a, b, _) in enumerate(lab):
            Xi, ok = inv_sqrt(Gh[offs[k]:offs[k+1]].reshape(Di, Di)); Pc = polar_h(Ch[co[i]:co[i+1]].reshape(Di, Di))
            if not ok:
                bad.append(k)
            Yh[offs[k]:offs[k+1]] = (Pc.T @ Xi).ravel()
        Yb = cp.asarray(Yh); Yv = [Yb[offs[k]:offs[k+1]].reshape(Di, Di) for k, (_, Di, *_) in enumerate(lab)]
        QM = cp.zeros(p.size); Qv = [QM[a:b].reshape(Di, Ci) for i, Di, Ci, a, b, _ in lab]
        G([(Yk, Ak, Qk, False, False) for Ak, Yk, Qk in zip(A, Yv, Qv)], 0.0)()
        G([(Qk, Qk, Gk, False, True) for Qk, Gk in zip(Qv, Gv)], 0.0)(); Gh = cp.asnumpy(Gb)                   # refinement: Q <- (Q Q^T)^-1/2 Q
        for k, (_, Di, *_) in enumerate(lab):
            Yh[offs[k]:offs[k+1]] = inv_sqrt(Gh[offs[k]:offs[k+1]].reshape(Di, Di))[0].ravel()
        Yb[...] = cp.asarray(Yh); AR = cp.zeros(p.size); Rv = [AR[a:b].reshape(Di, Ci) for i, Di, Ci, a, b, _ in lab]
        G([(Yk, Qk, Rk, False, False) for Qk, Yk, Rk in zip(Qv, Yv, Rv)], 0.0)()
        for k in bad:
            i, Di, Ci, a, b, _ = lab[k]; Ah = cp.asnumpy(A[k]); Rv[k][...] = cp.asarray(polar_h(Ch[co[i]:co[i+1]].reshape(Di, Di)).T @ polar_h(Ah))
        Cv = [self.C[l][co[i]:co[i+1]].reshape(Di, Di) for i, Di, *_ in lab]; E = cp.zeros(p.size); Ev = [E[a:b].reshape(Di, Ci) for i, Di, Ci, a, b, _ in lab]
        G([(Ck, Rk, Ek, False, False) for Ck, Rk, Ek in zip(Cv, Rv, Ev)], 0.0)(); errR = float(cp.abs(AC - E).max()) if lab else 0.0
        return AL, AR, errL, errR

    def gauge(self):
        """A_L, A_R from A_C and C; returns the largest |A_C - A_L C| and |A_C - C A_R|.  Each layer goes the faster of the
        host (LAPACK; cuSOLVER takes ~1 ms per small SVD) and the device route, measured on its first call per set of plans
        (YC8: at D = 60 the host route is 17 times faster, at D = 413 it took 0.56 s of a 1 s VUMPS iteration)."""
        ch = getattr(self, '_gch', None)
        if ch is None or ch[0] is not self.P:
            self._gch = ch = (self.P, {})
        errL = errR = 0.0
        for l in range(self.L):
            if l not in ch[1]:
                t = {}
                for route in ('gram', True, False):
                    cp.cuda.Device().synchronize(); t0 = time.perf_counter(); r = self._gauge_layer_gram(l) if route == 'gram' else self._gauge_layer(l, route); cp.cuda.Device().synchronize(); t[route] = time.perf_counter()-t0
                ch[1][l] = min(t, key=t.get); self.gauge_times = getattr(self, 'gauge_times', {}); self.gauge_times[l] = t
            AL, AR, eL, eR = self._gauge_layer_gram(l) if ch[1][l] == 'gram' else self._gauge_layer(l, ch[1][l]); self.AL[l] = AL; self.AR[l] = AR; errL = max(errL, eL); errR = max(errR, eR)
        return errL, errR

    # ---------------------------------------------------------------- environments
    def _tl(self, l, A, X):
        """Transfer of a left bond matrix (bond l, per label D_i x D_i) through layer l with tensor A (bra = ket)."""
        p = self.P[l]; T = self.T[l]; phi = cp.zeros(p.size); out = cp.zeros(max(1, int(p.RHoff[-1])))
        for i, Di, Ci, a, b, lo in self.lab_left[l]:
            phi[a:b] = (X[lo:lo+Di*Di].reshape(Di, Di) @ A[a:b].reshape(Di, Ci)).ravel()
        U = T.m2u(A); pU = T.m2u(phi)
        for j, Dj, Rj, a, b, ro in self.lab_right[l]:
            out[ro:ro+Dj*Dj] = (U[a:b].reshape(Rj, Dj).T @ pU[a:b].reshape(Rj, Dj)).ravel()
        return out

    def _tr(self, l, A, F):
        """Transfer of a right bond matrix (bond l+1) through layer l with tensor A: new_i = A_i F A_i^T (F on the bra side first)."""
        p = self.P[l]; T = self.T[l]; U = T.m2u(A); oU = cp.zeros(p.size); out = cp.zeros(max(1, int(p.LHoff[-1])))
        for j, Dj, Rj, a, b, ro in self.lab_right[l]:
            oU[a:b] = (U[a:b].reshape(Rj, Dj) @ F[ro:ro+Dj*Dj].reshape(Dj, Dj).T).ravel()
        phi = cp.zeros(p.size); T.u2m_add(oU, phi)
        for i, Di, Ci, a, b, lo in self.lab_left[l]:
            out[lo:lo+Di*Di] = (A[a:b].reshape(Di, Ci) @ phi[a:b].reshape(Di, Ci).T).ravel()
        return out

    def _growth(self):
        """Grouped growth per layer (edc.umps.group.Growth), made once per set of plans, loaded once per environment solve."""
        gw = getattr(self, '_gw', None)
        if gw is None or gw[0] is not self.P:
            g = self.geo; self._gw = gw = (self.P, [ugr.Growth(g.model, g.tables, g.r0+l, self.T[l]) if l in self.own else None for l in range(self.L)])
        return gw[1]

    def _slab_buffer(self):
        """One slab buffer of slab_cap numbers (at least the largest single label of any plan, at most the largest full stack),
        for the environment growth without grouped growth (lean merged layers)."""
        buf = getattr(self, '_slabbuf', None)
        if buf is None:
            plans = [self.P[l] for l in sorted(self.own)]
            offs = [ed._off(p.WL.astype(np.int64)*p.C) for p in plans] + [ed._off(p.R.astype(np.int64)*p.WR) for p in plans]
            need = max(us.largest(o) for o in offs); full = max(int(o[-1]) for o in offs)
            self._slabbuf = buf = cp.empty(max(1, min(full, max(int(self.slab_cap), need))))
        return buf

    def _pass_left(self, LH, GL, store=False):
        g = self.geo; out = []; gw = self._growth() if self.grouped_growth else None
        for l in range(self.L):
            if store:
                out.append((LH, GL))
            if gw:
                LH, GL = gw[l].grow_left(LH, GL)
            elif getattr(self, 'slab_cap', None):                         # slabs in label ranges (edc.umps.slab)
                LH, GL = us.grow_left(g.model, g.tables, g.r0+l, self.P[l], self.AL[l], LH, GL, self._slab_buffer())
            else:
                LH, GL = e2.grow_left_dev(g.model, g.tables, g.r0+l, self.P[l], self.AL[l], LH, GL)
        return LH, GL, out

    def _pass_right(self, RH, GR, store=False):
        g = self.geo; out = [None]*self.L; gw = self._growth() if self.grouped_growth else None
        for l in range(self.L-1, -1, -1):
            if store:
                out[(l+1) % self.L] = (RH, GR)
            if gw:
                RH, GR = gw[l].grow_right(RH, GR)
            elif getattr(self, 'slab_cap', None):
                RH, GR = us.grow_right(g.model, g.tables, g.r0+l, self.P[l], self.AR[l], RH, GR, self._slab_buffer())
            else:
                RH, GR = e2.grow_right_dev(g.model, g.tables, g.r0+l, self.P[l], self.AR[l], RH, GR)
        return RH, GR, out

    def _eye(self, l):
        b = self.bond[l]; out = cp.zeros(int(self.coff[l][-1]))
        for i in range(b.n):
            D = int(b.dims[i])
            if D:
                out[self.coff[l][i]:self.coff[l][i+1]] = cp.eye(D).ravel()
        return out

    def _rho(self, left=True):
        C = self.C[0]; co = self.coff[0]; out = cp.zeros_like(C)
        for i in range(self.bond[0].n):
            D = int(self.bond[0].dims[i])
            if D:
                Cm = C[co[i]:co[i+1]].reshape(D, D); out[co[i]:co[i+1]] = (Cm @ Cm.T if left else Cm.T @ Cm).ravel()
        return out

    def environments(self, tol=1e-12):
        """LH[l], GL[l] (bond left of layer l) and RH[l], GR[l] (same bond, from the right); energy per cell."""
        if self.link.size > 1:
            return dist.environments(self, tol)
        L = self.L; p0 = self.P[0]; one = self._eye(0); t0 = time.perf_counter(); self._env_version = getattr(self, '_env_version', 0) + 1
        if self.grouped_growth:
            for l, gw in enumerate(self._growth()):
                gw.load_left(self.AL[l]); gw.load_right(self.AR[l])
        zl = cp.zeros(max(1, int(p0.LHoff[-1]))); _, GL0, _ = self._pass_left(zl, cp.zeros(max(1, int(p0.GLoff[-1]))))       # open terms entering the cell
        bL, _, _ = self._pass_left(zl, GL0); rho = self._rho(True); eL = float(rho @ bL)

        if self.batched:
            for l in range(L):
                self.BTL[l].load(self.AL[l], self.T[l].m2u(self.AL[l])); self.BTR[l].load(self.AR[l], self.T[l].m2u(self.AR[l]))

        def lhs_left(v):
            X = v
            for l in range(L):
                X = self.BTL[l].apply(X) if self.batched else self._tl(l, self.AL[l], X)
            return v - X + one*(rho @ v)
        x0 = getattr(self, '_lx0', None); x0 = x0 if x0 is not None and x0.size == bL.size else None
        Lh0, resL = gmres(lhs_left, bL - eL*one, x0, tol); self._lx0 = Lh0
        LHend, _, self._left = self._pass_left(Lh0, GL0, store=True); self._dLH = LHend - Lh0          # = eL 1 up to the residual of the solve
        pl = self.P[L-1]; zr = cp.zeros(max(1, int(pl.RHoff[-1]))); _, GR0, _ = self._pass_right(zr, cp.zeros(max(1, int(pl.GRoff[-1]))))
        bR, _, _ = self._pass_right(zr, GR0); lam = self._rho(False); eR = float(lam @ bR)

        def lhs_right(v):
            X = v
            for l in range(L-1, -1, -1):
                X = self.BTR[l].apply(X) if self.batched else self._tr(l, self.AR[l], X)
            return v - X + one*(lam @ v)
        x0 = getattr(self, '_rx0', None); x0 = x0 if x0 is not None and x0.size == bR.size else None
        Rh0, resR = gmres(lhs_right, bR - eR*one, x0, tol); self._rx0 = Rh0
        _, _, right = self._pass_right(Rh0, GR0, store=True)
        self.LH = [a for a, _ in self._left]; self.GL = [b for _, b in self._left]; self.RH = [a for a, _ in right]; self.GR = [b for _, b in right]
        self.e = 0.5*(eL+eR); self.env_info = dict(eL=eL, eR=eR, residual_left=resL, residual_right=resR, seconds=time.perf_counter()-t0)
        return self.e

    # ---------------------------------------------------------------- effective Hamiltonians
    def product(self, l):
        return Product(_Adapter(self, l), self.geo.r0+l, self.prof)

    def hc_apply(self, l, H, X):
        """H_C on the bond right of layer l (bond l+1), through H = product(l): A_L^T H_AC (A_L X)."""
        p = self.P[l]; T = self.T[l]; ALU = T.m2u(self.AL[l]); Y = cp.zeros(p.size)
        for j, Dj, Rj, a, b, ro in self.lab_right[l]:
            Y[a:b] = (ALU[a:b].reshape(Rj, Dj) @ X[ro:ro+Dj*Dj].reshape(Dj, Dj)).ravel()
        YM = cp.zeros(p.size); T.u2m_add(Y, YM); Z = T.m2u(H.apply(YM)); out = cp.zeros_like(X)
        for j, Dj, Rj, a, b, ro in self.lab_right[l]:
            out[ro:ro+Dj*Dj] = (ALU[a:b].reshape(Rj, Dj).T @ Z[a:b].reshape(Rj, Dj)).ravel()
        if l == self.L-1:                                              # the grown left environment at the end of the cell is LH[0] + eL 1 (+ the residual of
            for j, Dj, Rj, a, b, ro in self.lab_right[l]:              # the environment solve): subtract it exactly, so that H_C here uses LH[0]
                out[ro:ro+Dj*Dj] -= (self._dLH[ro:ro+Dj*Dj].reshape(Dj, Dj) @ X[ro:ro+Dj*Dj].reshape(Dj, Dj)).ravel()
        return out

    def _hc_tables(self, b):
        """Per label of bond b: the coupling terms across it, (label, source label, columns in GL, rows in GR, 1/cf)."""
        cache = getattr(self, '_hct', None)
        if cache is None or cache[0] is not self.P:
            self._hct = cache = (self.P, {})
        if b in cache[1]:
            return cache[1][b]
        g = self.geo; pl = self.P[b]; pr = self.P[(b-1) % self.L]; st = g.model.lstack(g.r0+b); assert st is not None and st.NT == st.NN, 'couplings two layers apart'
        assert np.array_equal(pl.srcL[:, :st.NT], pr.srcR[:, :st.NT]), 'left and right stacks of a bond disagree'
        co = self.coff[b]; D = self.bond[b].dims; rows = []
        for i in range(self.bond[b].n):
            Di = int(D[i])
            if not Di:
                continue
            terms = []
            for t in range(st.NT):
                k = int(pl.srcL[i, t])
                if k < 0 or not D[k]:
                    continue
                terms.append((k, int(D[k]), int(co[k]), int(pl.GLoff[i]) , int(pl.WL[i]), int(pl.wstL[i, t]), int(pr.GRoff[i]), int(pr.wstR[i, t]), 1.0/float(st.scale[t])))
            rows.append((i, Di, int(co[i]), terms))
        cache[1][b] = rows
        return rows

    def hc_direct(self, b, X):
        """H_C on bond b from the environments of that bond: LH X + X RH^T + sum_t LX_t X RY_t^T (GL and GR both carry
        cf_t, hence the factor 1/cf_t).  The same operator as hc_apply, without a layer product."""
        LH, RH, GL, GR = self.LH[b], self.RH[b], self.GL[b], self.GR[b]; out = cp.empty_like(X)
        for i, Di, oi, terms in self._hc_tables(b):
            Xi = X[oi:oi+Di*Di].reshape(Di, Di); o = LH[oi:oi+Di*Di].reshape(Di, Di) @ Xi + Xi @ RH[oi:oi+Di*Di].reshape(Di, Di).T
            for k, Dk, ok, gl0, W, wl, gr0, wr, f in terms:
                L_ = GL[gl0:gl0+Di*W].reshape(Di, W)[:, wl:wl+Dk]; R_ = GR[gr0:gr0+W*Di].reshape(W, Di)[wr:wr+Dk, :]
                o += f*(L_ @ X[ok:ok+Dk*Dk].reshape(Dk, Dk) @ R_)
            out[oi:oi+Di*Di] = o.ravel()
        return out

    def _hc_grouped(self, b):
        """edc.umps.group.HCDirect of bond b, made once per set of plans and loaded with the environments of this solve."""
        cache = getattr(self, '_hcg', None)
        if cache is None or cache[0] is not self.P:
            self._hcg = cache = (self.P, {}, None)
        key = getattr(self, '_env_version', 0)
        if b not in cache[1]:
            pl = self.P[b]; pr = self.P[(b-1) % self.L]
            cache[1][b] = [ugr.HCDirect(self._hc_tables(b), int(self.coff[b][-1]), int(self.coff[b][-1]), int(pl.GLoff[-1]), int(pr.GRoff[-1])), None]
        h = cache[1][b]
        if h[1] != key:
            h[0].load(self.LH[b], self.RH[b], self.GL[b], self.GR[b]); h[1] = key
        return h[0]

    def _hc_choice(self, l, H, reps=3):
        """Which form of H_C is faster on the bond right of layer l, measured once per set of plans: the direct form
        costs a few small products per label and coupling term (launch-bound at small D), the other one a layer product."""
        ch = getattr(self, '_hcc', None)
        if ch is None or ch[0] is not self.P:
            self._hcc = ch = (self.P, {})
        if l not in ch[1]:
            b = (l+1) % self.L; x = self.C[b]; t = {}
            for name, f in (('grouped', lambda: self._hc_grouped(b)(x)), ('direct', lambda: self.hc_direct(b, x)), ('product', lambda: self.hc_apply(l, H, x))):
                f(); cp.cuda.Device().synchronize(); t0 = time.perf_counter()
                for _ in range(reps):
                    f()
                cp.cuda.Device().synchronize(); t[name] = time.perf_counter()-t0
            ch[1][l] = min(t, key=t.get); self.hc_times = getattr(self, 'hc_times', {}); self.hc_times[l] = t
        return ch[1][l]

    # ---------------------------------------------------------------- VUMPS
    def vumps(self, tol=1e-10, maxit=200, log=None, etol=None, window=20, err_cap=1e-6, krylov=40):
        """VUMPS until the gauge error is below tol; with etol also when the energy per cell changed by less than etol in
        each of the last `window` iterations while the gauge error is below err_cap (at large D the gauge error decays
        slowly in directions with tiny Schmidt values that hardly move the energy: YC8, D = 360, 1500 iterations to 6e-8).
        self.stop records which rule ended the run.  krylov: Lanczos vectors kept per layer for A_C and C (each restart cycle
        stores them; 40 x A_C was 30 GB at YC10, D = 1600 ; warm starts converge with far fewer)."""
        t0 = time.perf_counter(); hist = []; err = 1.0; L = self.L; self.stop = 'iterations'
        for it in range(maxit):
            self.environments(tol=max(1e-13, 1e-3*min(err, 1e-2))); acc = max(1e-13, min(1e-4, 1e-2*err)); newAC = []; newC = [None]*L; napp = 0
            for l in range(L):
                H = self.product(l); _, ac, c1 = lanczos(H.apply, self.AC[l], acc, maxit=krylov); newAC.append(ac)
                b = (l+1) % L; hc = self._hc_choice(l, H)
                fhc = (lambda x, b=b: self.hc_direct(b, x)) if hc == 'direct' else ((lambda x, b=b: self._hc_grouped(b)(x)) if hc == 'grouped' else (lambda x, l=l, H=H: self.hc_apply(l, H, x)))
                _, cm, c2 = lanczos(fhc, self.C[b], acc, maxit=krylov); newC[b] = cm; napp += c1+c2
            for l in range(L):
                self.AC[l] = newAC[l] if float(newAC[l] @ self.AC[l]) >= 0 else -newAC[l]
                self.C[l] = newC[l] if float(newC[l] @ self.C[l]) >= 0 else -newC[l]
            self._normalise(); eL, eR = self.gauge(); err = max(eL, eR); hist.append(dict(it=it+1, e=self.e, error=err, products=napp, seconds=time.perf_counter()-t0))
            if log:
                log(f'  VUMPS {it+1:3d}: energy per cell {self.e:.12f}, |A_C - A_L C| {eL:.2e}, |A_C - C A_R| {eR:.2e}, {napp} products, {time.perf_counter()-t0:.1f} s')
            if err < tol:
                self.stop = 'gauge error'; break
            if etol is not None and len(hist) > window and err < err_cap and all(abs(hist[-k]['e'] - hist[-k-1]['e']) < etol for k in range(1, window+1)):
                self.stop = 'energy'; break
        self.environments(tol=1e-13); self.history = hist; self.peak_gb = cp.get_default_memory_pool().total_bytes()/2**30
        return self.e


def replicate(psi, geo_big):
    """The same uniform state with a unit cell of k times as many layers (geo_big.L = k psi.L): tensors copied layer by
    layer.  The plane-wave B on this state still sits on ONE layer; only its momentum is per k cells, and the levels at
    p_k are those of the one-cell ansatz at p_k / k + 2 pi j / k: a check of the momentum folding, not a larger region
    (for that: edc.umps.block, B on merged layers)."""
    L = psi.L; Lb = geo_big.L; assert Lb % L == 0 and all(geo_big.kinds[l] is not None for l in range(Lb))
    big = UniformGPU(geo_big, [psi.dims[l % L] for l in range(Lb)])
    for name in ('AC', 'AL', 'AR'):
        setattr(big, name, [big._flat(l, psi._blocks(l % L, getattr(psi, name)[l % L])) for l in range(Lb)])
    big.C = [big._cflat(l, psi._cblocks(l % L, psi.C[l % L])) for l in range(Lb)]
    big.environments(tol=1e-13)
    return big
