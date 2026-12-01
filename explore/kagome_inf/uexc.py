#!/usr/bin/env python3
"""Momentum-resolved excitations on top of a uniform state of umps.py: the plane-wave ansatz

    |Phi_p(B)> = sum_n exp(i p n) sum_l | ... A_L A_L  [B_l on layer l of cell n]  A_R A_R ... >

with the excitation carrying the labels sigma = (change of M, change of K); p = momentum per unit cell along the axis.

    ex = Excitation(psi, sigma)            psi: converged umps.Uniform (environments computed)
    w, X = ex.lowest(p, k=2)               the k lowest excitation energies at cell momentum p and their coefficient vectors

Labels are those of everything to the left of a bond, so right of the excitation every bond label of the ket is moved by
sigma: there the tensors are A_R with relabelled blocks (ARs).  B_l has neutral left labels and moved right labels.
Left gauge: for every right label, B_l = V_l X_l with V_l an orthonormal basis of the complement of A_L in the space of
(left state, layer state) pairs; then <A_L|B> vanishes, the norm of |Phi_p(B)> is sum |X|^2 and the excitation energy is
an ordinary Hermitian eigenvalue problem for X.

The effective Hamiltonian on X collects, for the bra's B' on layer l of one cell:
  ket B on the same layer:  the centre-tensor Hamiltonian with the ground-state environments;
  ket B anywhere to the left:  the left environments that contain one B (Hamiltonian finished, or one coupling term
       still open), summed over all positions with the phases exp(-i p) per cell boundary; between B and l the ket
       carries ARs and the bra A_L, and because of the gauge only terms in which the Hamiltonian touches B or lies left
       of it survive;
  ket B anywhere to the right:  the right environments with one B (overlap, Hamiltonian, open coupling), phases
       exp(+i p) per cell boundary; between l and B the ket carries A_L and the bra ARs.
The two half-infinite sums are geometric series of mixed transfer matrices in a charged sector (spectral radius below
one); each is one linear problem (1 - phase x transfer matrix) X = b, solved by GMRES for every application.

Energies are measured from E_ref = <A_C|H_AC|A_C>, which is the same for every layer of the cell (checked).
Tests: test_umps.py (ladder: decoupled rungs exactly J_perp at every momentum; isotropic ladder against exact
diagonalisation of a periodic ladder, with the folding of the momentum by the two-rung cell)."""
import numpy as np
import scipy.sparse.linalg as sla
from umps import add, sub, tm_left, tm_right, eye, axpy, inner, packer, solve_linear


def apply3(L, sL, O, T, R, sR, mod, dims_bra_right=None):
    """Bra-side tensor  L . (O T) . R^T :  L[i] (D_bra(i + sL) x D_i) or None = identity, O = {q: (q2, matrix)} or None,
    R[j] (D_bra(j + sR) x D_j) or None = identity.  Output blocks keyed (i + sL, q2)."""
    out = {}
    for (i, q), X in T.items():
        if L is not None:
            Lm = L.get(i)
            if Lm is None:
                continue
        if O is not None:
            hit = O.get(q)
            if hit is None:
                continue
            q2, Bm = hit; Y = np.tensordot(Bm, X, axes=([1], [1])).transpose(1, 0, 2)
        else:
            q2, Y = q, X
        j = add(i, q, mod)
        if R is not None:
            Rm = R.get(j)
            if Rm is None:
                continue
            Y = Y @ Rm.T
        if L is not None:
            Y = np.tensordot(Lm, Y, axes=([1], [0]))
        key = (add(i, sL, mod), q2); out[key] = out[key] + Y if key in out else Y
    return out


class Excitation:
    def __init__(self, psi, sigma):
        self.psi = psi; self.cell = cell = psi.cell; self.L = L = psi.L; self.mod = mod = psi.mod; self.sigma = sigma = (int(sigma[0]), int(sigma[1]) % mod)
        sh = lambda d: {add(i, sigma, mod): v for i, v in d.items()}
        self.dims_s = [sh(d) for d in psi.dims]; self.ARs = [{(add(i, sigma, mod), q): v for (i, q), v in A.items()} for A in psi.AR]
        self.Rhs = [sh(F) for F in psi.Rh]; self.RYs = [[sh(F) for F in fs] for fs in psi.RY]
        # null spaces of A_L per right label, and the layout of the coefficient vector
        self.V = []; self.slots = []; n = 0
        for l in range(L):
            dl = psi.dims[l]; ds = self.dims_s[(l+1) % L]; dn = psi.dims[(l+1) % L]; rows = {}
            for i, Di in dl.items():
                for q, idx in cell.q[l].items():
                    if Di:
                        rows.setdefault(add(i, q, mod), []).append((i, q, Di, len(idx)))
            Vl = {}
            for j, rl in rows.items():
                if not ds.get(j, 0):
                    continue
                R = sum(Di*nq for _, _, Di, nq in rl); Dj = dn.get(j, 0)
                if Dj:
                    A = np.concatenate([psi.AL[l][(i, q)].reshape(Di*nq, Dj) for i, q, Di, nq in rl], axis=0); Q, _ = np.linalg.qr(A, mode='complete'); Vj = Q[:, Dj:]
                else:
                    Vj = np.eye(R)
                if Vj.shape[1]:
                    Vl[j] = (rl, Vj); self.slots.append((l, j, n, Vj.shape[1], ds[j])); n += Vj.shape[1]*ds[j]
            self.V.append(Vl)
        self.n = n
        self.E_ref = [inner(psi.AC[l], psi.h_ac(l, psi.AC[l])) for l in range(L)]
        d0, s0 = psi.dims[0], self.dims_s[0]; self.residuals = []
        self._pk_left = packer({i: (d0[i], s0[i]) for i in d0 if d0[i] and s0.get(i, 0)}); self._pk_right = packer({i: (s0[i], d0[i]) for i in d0 if d0[i] and s0.get(i, 0)})

    def tensors(self, x):
        """Coefficient vector -> B_l as block dicts."""
        B = [dict() for _ in range(self.L)]
        for l, j, o, nv, dj in self.slots:
            rl, Vj = self.V[l][j]; M = Vj @ x[o:o+nv*dj].reshape(nv, dj); off = 0
            for i, q, Di, nq in rl:
                B[l][(i, q)] = M[off:off+Di*nq].reshape(Di, nq, dj); off += Di*nq
        return B

    def project(self, T):
        """Bra-side tensors T_l (same block structure as B) -> coefficient vector."""
        out = np.zeros(self.n, dtype=complex)
        for l, j, o, nv, dj in self.slots:
            rl, Vj = self.V[l][j]; M = np.concatenate([T[l].get((i, q), np.zeros((Di, nq, dj))).reshape(Di*nq, dj) for i, q, Di, nq in rl], axis=0); out[o:o+nv*dj] = (Vj.T @ M).ravel()
        return out

    def _left(self, B, p, tol=1e-12):
        """LBh[l], LBX[l] at the bond left of layer l, for all positions of B to the left (phases exp(-i p) per cell).
        One pass through a cell is affine in the environment of its left bond, X -> T(X) + b with T the mixed transfer
        matrix (bra A_L, ket shifted A_R); with the phase, (1 - exp(-i p) T) X = exp(-i p) b, solved by GMRES."""
        psi = self.psi; cell = self.cell; L = self.L; mod = self.mod; ph = np.exp(-1j*p)

        def step(Lb, LX, l):
            A = psi.AL[l]; As = self.ARs[l]; one = eye(psi.dims[l]); new = tm_left(Lb, (0, 0), A, As, None, mod)
            axpy(1.0, tm_left(psi.Lh[l], (0, 0), A, B[l], None, mod), new); axpy(1.0, tm_left(one, (0, 0), A, B[l], cell.h[l], mod), new)
            for t, E in zip(cell.terms[(l-1) % L], psi.LX[l]):
                axpy(t['cf'], tm_left(E, t['s'], A, B[l], t['Y'], mod), new)
            for t, E in zip(cell.terms[(l-1) % L], LX):
                axpy(t['cf'], tm_left(E, t['s'], A, As, t['Y'], mod), new)
            return new, [tm_left(one, (0, 0), A, B[l], t['X'], mod) for t in cell.terms[l]]
        LX0 = [{k: ph*v for k, v in tm_left(eye(psi.dims[L-1]), (0, 0), psi.AL[L-1], B[L-1], t['X'], mod).items()} for t in cell.terms[L-1]]      # open terms from B in the last layer of the cell before
        X, lx = {}, LX0
        for l in range(L):
            X, lx = step(X, lx, l)
        pack, unpack, n = self._pk_left

        def lhs(v):
            Y = unpack(v)
            for l in range(L):
                Y = tm_left(Y, (0, 0), psi.AL[l], self.ARs[l], None, mod)
            return v - ph*pack(Y)
        x, res = solve_linear(lhs, (ph*pack(X)).astype(complex), None, tol); self.residuals.append(res); Lb = unpack(x)
        out_h = [None]*L; out_x = [None]*L; X, lx = Lb, LX0
        for l in range(L):
            out_h[l] = X; out_x[l] = lx
            if l < L-1:
                X, lx = step(X, lx, l)
        return out_h, out_x

    def _right(self, B, p, tol=1e-12):
        """RB1, RBh, RBY at the bond right of layer l (index l+1 mod L), for all positions of B to the right (phases
        exp(+i p)).  Two linear problems with the mixed transfer matrix (bra shifted A_R, ket A_L): first the overlap
        environment R1, then, with R1 known, the Hamiltonian environment."""
        psi = self.psi; cell = self.cell; L = self.L; mod = self.mod; ph = np.exp(1j*p)

        def step1(R1, l):
            n1 = tm_right(R1, (0, 0), self.ARs[l], psi.AL[l], None, mod); axpy(1.0, tm_right(eye(self.dims_s[(l+1) % L]), (0, 0), self.ARs[l], B[l], None, mod), n1); return n1

        def step(R1, Rb, RY, l):
            A = psi.AL[l]; As = self.ARs[l]; ones = eye(self.dims_s[(l+1) % L]); n1 = step1(R1, l)
            nh = tm_right(Rb, (0, 0), As, A, None, mod); axpy(1.0, tm_right(R1, (0, 0), As, A, cell.h[l], mod), nh)
            for t, F in zip(cell.terms[l], RY):
                axpy(t['cf'], tm_right(F, t['s'], As, A, t['X'], mod), nh)
            axpy(1.0, tm_right(self.Rhs[(l+1) % L], (0, 0), As, B[l], None, mod), nh); axpy(1.0, tm_right(ones, (0, 0), As, B[l], cell.h[l], mod), nh)
            for t, F in zip(cell.terms[l], self.RYs[(l+1) % L]):
                axpy(t['cf'], tm_right(F, t['s'], As, B[l], t['X'], mod), nh)
            ny = []
            for t in cell.terms[(l-1) % L]:
                y = tm_right(R1, (0, 0), As, A, t['Y'], mod); axpy(1.0, tm_right(ones, (0, 0), As, B[l], t['Y'], mod), y); ny.append(y)
            return n1, nh, ny
        pack, unpack, n = self._pk_right

        def lhs(v):
            Y = unpack(v)
            for l in range(L-1, -1, -1):
                Y = tm_right(Y, (0, 0), self.ARs[l], psi.AL[l], None, mod)
            return v - ph*pack(Y)
        X = {}
        for l in range(L-1, -1, -1):
            X = step1(X, l)
        x, res = solve_linear(lhs, (ph*pack(X)).astype(complex), None, tol); self.residuals.append(res); R1 = unpack(x)
        X = R1                                                         # the open terms of the bond to the next cell: Y on its first layer
        for l in range(L-1, 0, -1):
            X = step1(X, l)
        RY0 = []
        for t in cell.terms[L-1]:
            y = tm_right(X, (0, 0), self.ARs[0], psi.AL[0], t['Y'], mod); axpy(1.0, tm_right(eye(self.dims_s[1 % L]), (0, 0), self.ARs[0], B[0], t['Y'], mod), y); RY0.append({k: ph*v for k, v in y.items()})
        a, b, c_ = R1, {}, RY0
        for l in range(L-1, -1, -1):
            a, b, c_ = step(a, b, c_, l)
        x, res = solve_linear(lhs, (ph*pack(b)).astype(complex), None, tol); self.residuals.append(res); Rb = unpack(x)
        o1 = [None]*L; oh = [None]*L; oy = [None]*L; a, b, c_ = R1, Rb, RY0
        for l in range(L-1, -1, -1):                                   # index (l+1) mod L: the bond right of layer l
            o1[(l+1) % L] = a; oh[(l+1) % L] = b; oy[(l+1) % L] = c_
            if l > 0:
                a, b, c_ = step(a, b, c_, l)
        return o1, oh, oy

    def apply(self, x, p):
        """(H_p - E_ref) x."""
        psi = self.psi; cell = self.cell; L = self.L; mod = self.mod; B = self.tensors(x); LBh, LBX = self._left(B, p); RB1, RBh, RBY = self._right(B, p); T = []
        for l in range(L):
            r = (l+1) % L; A = psi.AL[l]; As = self.ARs[l]; out = {}; acc = lambda d, cf=1.0: axpy(cf, d, out)
            acc(apply3(psi.Lh[l], (0, 0), None, B[l], None, (0, 0), mod)); acc(apply3(None, (0, 0), None, B[l], self.Rhs[r], (0, 0), mod)); acc(apply3(None, (0, 0), cell.h[l], B[l], None, (0, 0), mod))
            for t, E in zip(cell.terms[(l-1) % L], psi.LX[l]):
                acc(apply3(E, t['s'], t['Y'], B[l], None, (0, 0), mod), t['cf'])
            for t, F in zip(cell.terms[l], self.RYs[r]):
                acc(apply3(None, (0, 0), t['X'], B[l], F, t['s'], mod), t['cf'])
            acc(apply3(LBh[l], (0, 0), None, As, None, (0, 0), mod))                       # B to the left
            for t, E in zip(cell.terms[(l-1) % L], LBX[l]):
                acc(apply3(E, t['s'], t['Y'], As, None, (0, 0), mod), t['cf'])
            acc(apply3(psi.Lh[l], (0, 0), None, A, RB1[r], (0, 0), mod)); acc(apply3(None, (0, 0), cell.h[l], A, RB1[r], (0, 0), mod))      # B to the right
            for t, E in zip(cell.terms[(l-1) % L], psi.LX[l]):
                acc(apply3(E, t['s'], t['Y'], A, RB1[r], (0, 0), mod), t['cf'])
            acc(apply3(None, (0, 0), None, A, RBh[r], (0, 0), mod))
            for t, F in zip(cell.terms[l], RBY[r]):
                acc(apply3(None, (0, 0), t['X'], A, F, t['s'], mod), t['cf'])
            T.append(out)
        y = self.project(T); off = np.zeros(self.n)
        for l, j, o, nv, dj in self.slots:
            off[o:o+nv*dj] = self.E_ref[l]
        return y - off*x

    def lowest(self, p, k=2, tol=1e-8, dense=400):
        n = self.n; count = [0]

        def mv(v):
            count[0] += 1; return self.apply(np.asarray(v, dtype=complex).ravel(), p)
        if n <= dense:
            Hm = np.array([mv(e) for e in np.eye(n, dtype=complex)]).T; herm = float(np.abs(Hm-Hm.conj().T).max()); w, Vv = np.linalg.eigh(0.5*(Hm+Hm.conj().T))
            self.info = dict(n=n, hermiticity=herm, dense=True, applications=count[0]); return w[:k], Vv[:, :k]
        op = sla.LinearOperator((n, n), matvec=mv, dtype=complex); w, Vv = sla.eigsh(op, k=k, which='SA', tol=tol, ncv=max(2*k+2, 20)); o = np.argsort(w)
        self.info = dict(n=n, dense=False, applications=count[0]); return w[o], Vv[:, o]
