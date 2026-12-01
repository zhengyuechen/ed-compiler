#!/usr/bin/env python3
"""Uniform matrix-product states of the layer engine on an INFINITE cylinder: the singlet background by
VUMPS, in the engine's own representation (one site = one layer of the cylinder, every bond block labelled by S_z and
the momentum K around the cylinder).  No ends, no cuts.

    cell = Cell(ed, model, layers)      the unit cell: `layers` = consecutive layers of a finite model of the same lattice
                                        (their site kinds, the Hamiltonian inside each, the coupling terms of the bond from
                                        each layer to the next; the bond after the last layer is taken to lead back to the
                                        first: the finite model must hold at least one layer more than the cell)
    psi = Uniform.random(cell, dims, seed)        dims[l] = {bond label (M, K): size} of the bond left of layer l
    psi.vumps(tol, maxit, log)          A_L, A_R, C, A_C of every layer; energy per cell psi.e

Labels.  The label of a bond is (M, K) of everything to its left, M = (number of up spins) - floor(o/2), o the number of
spins to its left (counted from an even offset); K mod c.  A layer state with m up spins of n, the layer starting at
offset o, has the label (m - h, k) with h = floor((o + n)/2) - floor(o/2) (= n/2 for every layer when all layers are even;
 layers with an odd number of spins, e.g. the c = 3 spins between the rings of YC6, alternate floor and
ceiling so that a cell with an even number of spins returns to its labels).  Under the spin flip a bond label M goes
to (o mod 2) - M.  A block of a layer tensor is T[(i, q)] with shape (D_i, n_q, D_j), j = i + q.

Hamiltonian.  As in the engine: inside a layer the block-diagonal matrices h_q; between two neighbouring layers
sum_t cf_t X_t (x) Y_t, X_t on the left layer raising its label by s_t, Y_t on the right layer lowering it by s_t.
Environments of a bond: the Hamiltonian of everything on one side in the kept basis (Lh, Rh), and for every coupling
term of that bond the half-finished term (LX[t]: X_t applied on the left; RY[t]: Y_t applied on the right), stored per
ket label i as matrices (D of the bra label i + s_t) x (D_i).  The sums over the infinite half cylinders converge
geometrically once the energy per cell is subtracted after every pass through the cell.

All tensors are real (the layer bases of the engine are invariant under reflection x complex conjugation).
Tests: test_umps.py (two-leg ladder: decoupled rungs exactly, isotropic ladder against the finite engine)."""
import time
import numpy as np
import scipy.sparse.linalg as sla


def add(a, b, mod):
    return (a[0]+b[0], (a[1]+b[1]) % mod)


def sub(a, b, mod):
    return (a[0]-b[0], (a[1]-b[1]) % mod)


class _Lazy:
    """Indexable list whose items are built on first use (Cell.h, Cell.terms: dense blocks that the GPU code never reads; on
    YC12 merged pairs, 18-spin layers with blocks up to 8110, they grew past 250 GB of host memory)."""
    def __init__(self, n, make):
        self.n = n; self.make = make; self.cache = {}

    def __getitem__(self, i):
        if not -self.n <= i < self.n:
            raise IndexError(i)
        i %= self.n
        if i not in self.cache:
            self.cache[i] = self.make(i)
        return self.cache[i]

    def __len__(self):
        return self.n

    def __iter__(self):
        return (self[i] for i in range(self.n))


class Cell:
    def __init__(self, ed, model, layers):
        self.L = len(layers); self.mod = mod = model.mod; self.c = model.c; self.layers = list(layers); assert layers[-1]+1 < model.n, 'the finite model must hold one layer more than the cell'
        self.kind = []; self.q = []; self.nspin = []; self.lhalf = []; self._bk = []
        off = [int(model.lat.offset[l]) for l in layers] + [int(model.lat.offset[layers[-1]+1])]
        assert off[0] % 2 == 0 and (off[-1] - off[0]) % 2 == 0, 'the cell must start at an even offset and hold an even number of spins'
        for a, l in enumerate(layers):
            kd = model.kinds[model.site_kind[l]]; half = (off[a] + kd.n)//2 - off[a]//2       # = n/2 for even layers at even offsets
            blocks = {(m-half, k % mod): idx for (m, k), idx in kd.blocks.items()}
            for idx in blocks.values():
                assert np.array_equal(idx, np.arange(idx[0], idx[0]+len(idx)))
            self.kind.append(kd); self.q.append(blocks); self.nspin.append(kd.n); self.lhalf.append(half)
        for a, l in enumerate(layers):
            assert model.kinds[model.site_kind[l+1]] is model.kinds[model.site_kind[layers[(a+1) % self.L]]], 'the layer after the cell is not of the kind of its first layer'
            self._bk.append(model.bkinds[model.bond_kind[l]])
        self.h = _Lazy(self.L, lambda a: self._blocks(self.kind[a], self.q[a], self.kind[a].H, (0, 0), self.lhalf[a]))   # h[a]: layer Hamiltonian blocks
        self.terms = _Lazy(self.L, self._terms)                         # terms[a]: bond from layer a to layer a+1 (cyclic)

    def _terms(self, a):
        bk = self._bk[a]; b = (a+1) % self.L; kl, kr = self.kind[a], self.kind[b]; mod = self.mod; tl = []
        for t in range(bk.NT):
            s = (int(bk.dm[t]), int(bk.dk[t]) % mod)
            tl.append(dict(cf=float(bk.cf[t]), s=s, X=self._blocks(kl, self.q[a], bk.X[t], s, self.lhalf[a]), Y=self._blocks(kr, self.q[b], bk.Y[t], sub((0, 0), s, mod), self.lhalf[b])))
        return tl

    def _blocks(self, kd, blocks, nz, shift, half):
        """Non-zeros (out, in, value) of the engine -> {q: (q + shift, dense matrix n_q' x n_q)}."""
        o, i, v = nz; out = {}; mod = self.mod; lab = lambda s: (int(kd.sm[s])-half, int(kd.sk[s]) % mod)
        for q, idx in blocks.items():
            sel = (i >= idx[0]) & (i <= idx[-1])
            if not sel.any():
                continue
            q2 = add(q, shift, mod); tgt = blocks[q2]; Mx = np.zeros((len(tgt), len(idx))); Mx[o[sel]-tgt[0], i[sel]-idx[0]] = np.real(v[sel]); out[q] = (q2, Mx)
        return out


# ---------------------------------------------------------------- block contractions
def tm_left(E, se, Abra, Aket, op, mod):
    """Environment of the next bond.  E[i] (D_bra(i + se) x D_ket(i)); op = None or {q: (q2, matrix)} acting on the ket.
    Returns the new environment keyed by the ket's right label (its bra label is that label + se + shift of op)."""
    new = {}
    for (i, q), T in Aket.items():
        Ei = E.get(i)
        if Ei is None:
            continue
        if op is None:
            q2, Bm = q, None
        else:
            hit = op.get(q)
            if hit is None:
                continue
            q2, Bm = hit
        Ab = Abra.get((add(i, se, mod), q2))
        if Ab is None:
            continue
        Di, nq, Dj = T.shape; X = (Ei @ T.reshape(Di, nq*Dj)).reshape(Ei.shape[0], nq, Dj)
        if Bm is not None:
            X = np.tensordot(Bm, X, axes=([1], [1])).transpose(1, 0, 2)
        j = add(i, q, mod); val = Ab.reshape(-1, Ab.shape[2]).T @ X.reshape(-1, Dj); new[j] = new[j] + val if j in new else val
    return new


def tm_right(F, sf, Abra, Aket, op, mod):
    """Environment of the previous bond.  F[j] (D_bra(j + sf) x D_ket(j)), j = right label of the ket; op on the ket
    with shift so.  Returns the new environment keyed by the ket's left label i (bra label i + sf - so)."""
    new = {}
    for (i, q), T in Aket.items():
        Fj = F.get(add(i, q, mod))
        if Fj is None:
            continue
        if op is None:
            q2, Bm = q, None
        else:
            hit = op.get(q)
            if hit is None:
                continue
            q2, Bm = hit
        ib = sub(add(add(i, q, mod), sf, mod), q2, mod); Ab = Abra.get((ib, q2))
        if Ab is None:
            continue
        Di, nq, Dj = T.shape; X = (T.reshape(Di*nq, Dj) @ Fj.T).reshape(Di, nq, -1)        # (D_i, n_q, D_bra(j'))
        if Bm is not None:
            X = np.tensordot(Bm, X, axes=([1], [1])).transpose(1, 0, 2)
        val = Ab.reshape(Ab.shape[0], -1) @ X.reshape(Di, -1).T; new[i] = new[i] + val if i in new else val
    return new


def eye(dims):
    return {i: np.eye(d) for i, d in dims.items() if d}


def axpy(a, X, Y):
    """Y += a X for dicts of arrays (keys of X missing in Y are created)."""
    for k, v in X.items():
        Y[k] = Y[k] + a*v if k in Y else a*v
    return Y


def inner(X, Y):
    return float(sum(np.vdot(v, Y[k]) for k, v in X.items() if k in Y))


def packer(shapes):
    """Dict of blocks {key: array of shapes[key]} <-> one vector (missing keys are zero blocks)."""
    keys = sorted(shapes); sizes = [int(np.prod(shapes[k])) for k in keys]; off = np.concatenate([[0], np.cumsum(sizes)]).astype(int)
    pack = lambda d: np.concatenate([np.asarray(d[k]).ravel() if k in d else np.zeros(sz) for k, sz in zip(keys, sizes)]) if keys else np.zeros(0)
    unpack = lambda v: {k: v[off[a]:off[a+1]].reshape(shapes[k]) for a, k in enumerate(keys)}
    return pack, unpack, int(off[-1])


def solve_linear(apply, rhs, x0=None, tol=1e-12, restart=60, maxiter=40):
    """(1 - T) x = rhs by GMRES; `apply` is the whole left-hand side.  Returns x and the relative residual."""
    n = len(rhs); nb = float(np.linalg.norm(rhs))
    if n == 0 or nb == 0.0:
        return np.zeros(n, dtype=rhs.dtype), 0.0
    op = sla.LinearOperator((n, n), matvec=apply, dtype=rhs.dtype)
    if n <= 3:
        Am = np.array([apply(e.astype(rhs.dtype)) for e in np.eye(n)]).T; x = np.linalg.solve(Am, rhs)
    else:
        try:
            x, _ = sla.gmres(op, rhs, x0=x0, rtol=tol, atol=0.0, restart=min(restart, n), maxiter=maxiter)
        except TypeError:                                              # older scipy
            x, _ = sla.gmres(op, rhs, x0=x0, tol=tol, atol=0.0, restart=min(restart, n), maxiter=maxiter)
    return x, float(np.linalg.norm(apply(x)-rhs))/nb


class Uniform:
    def __init__(self, cell, dims):
        self.cell = cell; self.L = cell.L; self.mod = cell.mod; self.dims = [dict(d) for d in dims]; self.AL = [None]*self.L; self.AR = [None]*self.L; self.AC = [None]*self.L; self.C = [None]*self.L; self.e = None

    def keys(self, l):
        """Blocks (i, q) of layer l with their shapes."""
        dl, dr = self.dims[l], self.dims[(l+1) % self.L]; out = {}
        for i, Di in dl.items():
            for q, idx in self.cell.q[l].items():
                j = add(i, q, self.mod)
                if Di and dr.get(j, 0):
                    out[(i, q)] = (Di, len(idx), dr[j])
        return out

    @classmethod
    def random(cls, cell, dims, seed=0):
        self = cls(cell, dims); rng = np.random.default_rng(seed)
        for l in range(self.L):
            self.C[l] = {i: np.diag(np.linspace(1.0, 0.3, d)) for i, d in self.dims[l].items() if d}
            self.AC[l] = {k: rng.standard_normal(sh) for k, sh in self.keys(l).items()}
        self._normalise(); self._gauge()
        return self

    def _normalise(self):
        for l in range(self.L):
            n = np.sqrt(sum(float(np.sum(v*v)) for v in self.AC[l].values())); self.AC[l] = {k: v/n for k, v in self.AC[l].items()}
            n = np.sqrt(sum(float(np.sum(v*v)) for v in self.C[l].values())); self.C[l] = {k: v/n for k, v in self.C[l].items()}

    def _gauge(self):
        """A_L, A_R from A_C and C by polar decompositions; returns the largest |A_C - A_L C| and |A_C - C A_R|."""
        mod = self.mod; errL = errR = 0.0
        for l in range(self.L):
            AC = self.AC[l]; Cn = self.C[(l+1) % self.L]; Cl = self.C[l]; AL = {}; AR = {}; byj = {}; byi = {}
            for (i, q) in AC:
                byj.setdefault(add(i, q, mod), []).append((i, q)); byi.setdefault(i, []).append((i, q))
            for j, ks in byj.items():
                Mx = np.concatenate([AC[k].reshape(-1, AC[k].shape[2]) for k in ks], axis=0); U, _, Vt = np.linalg.svd(Mx, full_matrices=False); Uc, _, Vct = np.linalg.svd(Cn[j])
                Q = (U @ Vt) @ (Uc @ Vct).T; errL = max(errL, float(np.abs(Mx - Q @ Cn[j]).max())); off = 0
                for k in ks:
                    Di, nq, Dj = AC[k].shape; AL[k] = Q[off:off+Di*nq].reshape(Di, nq, Dj); off += Di*nq
            for i, ks in byi.items():
                Mx = np.concatenate([AC[k].reshape(AC[k].shape[0], -1) for k in ks], axis=1); U, _, Vt = np.linalg.svd(Mx, full_matrices=False); Uc, _, Vct = np.linalg.svd(Cl[i])
                Q = (Uc @ Vct).T @ (U @ Vt); errR = max(errR, float(np.abs(Mx - Cl[i] @ Q).max())); off = 0
                for k in ks:
                    Di, nq, Dj = AC[k].shape; AR[k] = Q[:, off:off+nq*Dj].reshape(Di, nq, Dj); off += nq*Dj
            self.AL[l] = AL; self.AR[l] = AR
        return errL, errR

    def grow(self, dims, noise=1e-3, seed=0):
        """Enlarge the sectors to `dims` (never smaller): the tensors are embedded in the larger blocks and the new
        directions get small random entries; A_L, A_R are rebuilt.  VUMPS from a random state at large sectors can stop
        in a higher fixed point (seen on the ladder); growing from small sectors keeps the state of the small run."""
        rng = np.random.default_rng(seed); old = self.dims; self.dims = [{k: max(d.get(k, 0), o.get(k, 0)) for k in set(d) | set(o)} for d, o in zip(dims, old)]
        for l in range(self.L):
            Cn = {}
            for i, d in self.dims[l].items():
                if d:
                    Cn[i] = noise*np.diag(rng.uniform(0.2, 1.0, d)); o = self.C[l].get(i)
                    if o is not None:
                        Cn[i][:o.shape[0], :o.shape[1]] = o
            AC = {}
            for k, sh in self.keys(l).items():
                AC[k] = noise*rng.standard_normal(sh); o = self.AC[l].get(k)
                if o is not None:
                    AC[k][:o.shape[0], :, :o.shape[2]] = o
            self.C[l] = Cn; self.AC[l] = AC
        self._normalise(); self._gauge()
        return self

    # ---- environments of the two half cylinders
    def _left_pass(self, Lh, LX, l):
        """Bond l -> l+1 through layer l with A_L.  LX: half-finished terms of the bond left of layer l."""
        cell = self.cell; mod = self.mod; A = self.AL[l]; one = eye(self.dims[l]); new = tm_left(Lh, (0, 0), A, A, None, mod); axpy(1.0, tm_left(one, (0, 0), A, A, cell.h[l], mod), new)
        for t, E in zip(cell.terms[(l-1) % self.L], LX):
            axpy(t['cf'], tm_left(E, t['s'], A, A, t['Y'], mod), new)
        return new, [tm_left(one, (0, 0), A, A, t['X'], mod) for t in cell.terms[l]]

    def _right_pass(self, Rh, RY, l):
        """Bond l+1 -> l through layer l with A_R.  RY: half-finished terms of the bond right of layer l."""
        cell = self.cell; mod = self.mod; A = self.AR[l]; one = eye(self.dims[(l+1) % self.L]); new = tm_right(Rh, (0, 0), A, A, None, mod); axpy(1.0, tm_right(one, (0, 0), A, A, cell.h[l], mod), new)
        for t, F in zip(cell.terms[l], RY):
            axpy(t['cf'], tm_right(F, t['s'], A, A, t['X'], mod), new)
        return new, [tm_right(one, (0, 0), A, A, t['Y'], mod) for t in cell.terms[(l-1) % self.L]]

    def environments(self, tol=1e-12, maxit=2000):
        """Lh[l], LX[l] (left of layer l) and Rh[l], RY[l] (right of layer l-1, i.e. on bond l), l = 0 ... L-1; energy per cell.
        One pass through the cell is affine in the environment, X -> T(X) + b; the fixed point with the energy per cell
        removed, (1 - T + |1)(rho|) X = b - (rho|b) 1, is solved by GMRES (rho: the other fixed point of T)."""
        L = self.L; mod = self.mod; rho = {i: Cm @ Cm.T for i, Cm in self.C[0].items()}; lam = {i: Cm.T @ Cm for i, Cm in self.C[0].items()}
        pack, unpack, n = packer({i: (d, d) for i, d in self.dims[0].items() if d}); one = pack(eye(self.dims[0])); warm = getattr(self, '_env0', None); warm = warm if warm is not None and warm[0] == n else (n, None, None)
        LX = [tm_left(eye(self.dims[L-1]), (0, 0), self.AL[L-1], self.AL[L-1], t['X'], mod) for t in self.cell.terms[L-1]]
        X = {}; lx = LX
        for l in range(L):
            X, lx = self._left_pass(X, lx, l)
        eL = inner(X, rho); vr = pack(rho)

        def lhs_left(v):
            Y = unpack(v)
            for l in range(L):
                Y = tm_left(Y, (0, 0), self.AL[l], self.AL[l], None, mod)
            return v - pack(Y) + one*(vr @ v)
        xl, resL = solve_linear(lhs_left, pack(X)-eL*one, warm[1], tol); Lh = unpack(xl)
        RY = [tm_right(eye(self.dims[1 % L]), (0, 0), self.AR[0], self.AR[0], t['Y'], mod) for t in self.cell.terms[L-1]]
        X = {}; ry = RY
        for l in range(L-1, -1, -1):
            X, ry = self._right_pass(X, ry, l)
        eR = inner(X, lam); vl = pack(lam)

        def lhs_right(v):
            Y = unpack(v)
            for l in range(L-1, -1, -1):
                Y = tm_right(Y, (0, 0), self.AR[l], self.AR[l], None, mod)
            return v - pack(Y) + one*(vl @ v)
        xr, resR = solve_linear(lhs_right, pack(X)-eR*one, warm[2], tol); Rh = unpack(xr); self._env0 = (n, xl, xr)
        self.Lh = [None]*L; self.LX = [None]*L; self.Rh = [None]*L; self.RY = [None]*L; X = Lh; lx = LX
        for l in range(L):
            self.Lh[l] = X; self.LX[l] = lx
            if l < L-1:
                X, lx = self._left_pass(X, lx, l)
        X = Rh; ry = RY
        for l in range(L-1, -1, -1):                                   # Rh[l+1 mod L] is the environment right of layer l
            self.Rh[(l+1) % L] = X; self.RY[(l+1) % L] = ry
            if l > 0:
                X, ry = self._right_pass(X, ry, l)
        self.e = 0.5*(eL+eR); self.env_info = dict(eL=eL, eR=eR, residual_left=resL, residual_right=resR)
        return self.e

    # ---- effective Hamiltonians
    def h_ac(self, l, x):
        """H_eff on the centre tensor of layer l (dict of blocks like A_C[l])."""
        cell = self.cell; mod = self.mod; L = self.L; Lh, LX, Rh, RY = self.Lh[l], self.LX[l], self.Rh[(l+1) % L], self.RY[(l+1) % L]; out = {k: np.zeros_like(v) for k, v in x.items()}
        for (i, q), X in x.items():
            j = add(i, q, mod); Di, nq, Dj = X.shape
            out[(i, q)] += np.tensordot(Lh[i], X, axes=([1], [0])) + X @ Rh[j].T
            hq = cell.h[l].get(q)
            if hq is not None:
                out[(i, q)] += np.tensordot(hq[1], X, axes=([1], [1])).transpose(1, 0, 2)
            for t, E in zip(cell.terms[(l-1) % L], LX):                # X_t on the layer to the left, Y_t here
                hit = t['Y'].get(q); Ei = E.get(i)
                if hit is None or Ei is None:
                    continue
                key = (add(i, t['s'], mod), hit[0])
                if key in out:
                    out[key] += t['cf']*np.tensordot(Ei, np.tensordot(hit[1], X, axes=([1], [1])), axes=([1], [1])).transpose(0, 1, 2)
            for t, F in zip(cell.terms[l], RY):                        # X_t here, Y_t on the layer to the right
                hit = t['X'].get(q); Fj = F.get(j)
                if hit is None or Fj is None:
                    continue
                key = (i, hit[0])
                if key in out:
                    out[key] += t['cf']*(np.tensordot(hit[1], X, axes=([1], [1])).transpose(1, 0, 2) @ Fj.T)
        return out

    def ac_operator(self, l):
        """H_eff of the centre tensor of layer l as a few dense matrices (same operator as h_ac; used by vumps).
        Terms that act on the left bond and the layer leave the right label j alone: for every j one matrix on the
        rows (left state, layer state) of all blocks ending on j.  Terms on the layer and the right bond leave the left
        label i alone: for every i one matrix on the columns (layer state, right state).  One application = one
        matrix product per label instead of one small contraction per block and coupling term.
        Returns matvec on flat vectors, pack, unpack, size."""
        cell = self.cell; mod = self.mod; L = self.L; keys = self.keys(l); byj = {}; byi = {}; pos = {}; rowgroups = []; colgroups = []; off = 0
        Lh, LX, Rh, RY = self.Lh[l], self.LX[l], self.Rh[(l+1) % L], self.RY[(l+1) % L]
        for k in sorted(keys):
            byj.setdefault(add(k[0], k[1], mod), []).append(k); byi.setdefault(k[0], []).append(k)
        for j in sorted(byj):
            ks = byj[j]; Dj = keys[ks[0]][2]; R = sum(keys[k][0]*keys[k][1] for k in ks); idx = np.arange(off, off+R*Dj).reshape(R, Dj); r0 = 0; ro = {}
            for k in ks:
                Di, nq, _ = keys[k]; pos[k] = idx[r0:r0+Di*nq].reshape(Di, nq, Dj); ro[k] = (r0, Di*nq); r0 += Di*nq
            W = np.zeros((R, R))
            for (i, q) in ks:
                c0, w = ro[(i, q)]; W[c0:c0+w, c0:c0+w] += np.kron(Lh[i], np.eye(keys[(i, q)][1]))
                for t, E in zip(cell.terms[(l-1) % L], LX):            # X_t on the layer to the left, Y_t here
                    hit = t['Y'].get(q); Ei = E.get(i)
                    if hit is None or Ei is None:
                        continue
                    k2 = (add(i, t['s'], mod), hit[0])
                    if k2 in ro:
                        r2, w2 = ro[k2]; W[r2:r2+w2, c0:c0+w] += t['cf']*np.kron(Ei, hit[1])
            rowgroups.append((off, R, Dj, W)); off += R*Dj
        n = off
        for i in sorted(byi):
            ks = byi[i]; Di = keys[ks[0]][0]; co = {}; c0 = 0; gi = []
            for k in ks:
                _, nq, Dj = keys[k]; co[k] = (c0, nq*Dj); c0 += nq*Dj; gi.append(pos[k].reshape(Di, nq*Dj))
            W = np.zeros((c0, c0))
            for (_, q) in ks:
                _, nq, Dj = keys[(i, q)]; j = add(i, q, mod); a0, w = co[(i, q)]; W[a0:a0+w, a0:a0+w] += np.kron(np.eye(nq), Rh[j]); hq = cell.h[l].get(q)
                if hq is not None:
                    W[a0:a0+w, a0:a0+w] += np.kron(hq[1], np.eye(Dj))
                for t, F in zip(cell.terms[l], RY):                    # X_t here, Y_t on the layer to the right
                    hit = t['X'].get(q); Fj = F.get(j)
                    if hit is None or Fj is None:
                        continue
                    k2 = (i, hit[0])
                    if k2 in co:
                        r2, w2 = co[k2]; W[r2:r2+w2, a0:a0+w] += t['cf']*np.kron(hit[1], Fj)
            colgroups.append((np.concatenate(gi, axis=1), W.T.copy()))

        def matvec(v):
            v = np.asarray(v).ravel(); out = np.empty(n, dtype=v.dtype)
            for o, R, Dj, W in rowgroups:
                out[o:o+R*Dj] = (W @ v[o:o+R*Dj].reshape(R, Dj)).ravel()
            for g, WT in colgroups:
                out[g] += v[g] @ WT
            return out

        def pack(d):
            v = np.zeros(n)
            for k, p in pos.items():
                v[p] = d[k]
            return v
        return matvec, pack, (lambda v: {k: v[p] for k, p in pos.items()}), n

    @staticmethod
    def _lowest_flat(matvec, x0, tol):
        n = len(x0)
        if n <= 64:
            Hm = np.array([matvec(e) for e in np.eye(n)]).T; w, V = np.linalg.eigh(0.5*(Hm+Hm.T)); return float(w[0]), V[:, 0]
        op = sla.LinearOperator((n, n), matvec=matvec, dtype=float); w, V = sla.eigsh(op, k=1, which='SA', v0=x0, tol=tol, ncv=min(n-1, 24))
        return float(w[0]), V[:, 0]

    def h_c(self, l, x):
        """H_eff on the bond matrix C[l] (bond left of layer l)."""
        mod = self.mod; L = self.L; Lh, LX, Rh, RY = self.Lh[l], self.LX[l], self.Rh[l], self.RY[l]; out = {i: Lh[i] @ X + X @ Rh[i].T for i, X in x.items()}
        for t, E, F in zip(self.cell.terms[(l-1) % L], LX, RY):
            for i, X in x.items():
                Ei, Fi = E.get(i), F.get(i); key = add(i, t['s'], mod)
                if Ei is not None and Fi is not None and key in out:
                    out[key] += t['cf']*(Ei @ X @ Fi.T)
        return out

    @staticmethod
    def _lowest(apply, x0, tol):
        keys = sorted(x0); shapes = [x0[k].shape for k in keys]; sizes = [int(np.prod(s)) for s in shapes]; off = np.concatenate([[0], np.cumsum(sizes)]); n = int(off[-1])
        pack = lambda d: np.concatenate([d[k].ravel() for k in keys]); unpack = lambda v: {k: v[off[a]:off[a+1]].reshape(shapes[a]) for a, k in enumerate(keys)}
        if n <= 64:
            Hm = np.array([pack(apply(unpack(e))) for e in np.eye(n)]).T; w, V = np.linalg.eigh(0.5*(Hm+Hm.T)); return float(w[0]), unpack(V[:, 0])
        op = sla.LinearOperator((n, n), matvec=lambda v: pack(apply(unpack(v))), dtype=float); w, V = sla.eigsh(op, k=1, which='SA', v0=pack(x0), tol=tol, ncv=min(n-1, 24))
        return float(w[0]), unpack(V[:, 0])

    def vumps(self, tol=1e-10, maxit=200, log=None):
        t0 = time.perf_counter(); hist = []
        for it in range(maxit):
            self.environments(tol=max(1e-13, 1e-3*tol)); errs = []; newAC = []; newC = []
            for l in range(self.L):
                acc = max(1e-13, min(1e-4, 1e-2*(hist[-1]['error'] if hist else 1.0)))
                mv, pk, un, _ = self.ac_operator(l); _, v = self._lowest_flat(mv, pk(self.AC[l]), acc); ac = un(v); _, cm = self._lowest(lambda x, l=l: self.h_c(l, x), self.C[l], acc)
                newAC.append(ac); newC.append(cm)
            for l in range(self.L):                                    # fix the signs so that the update is continuous
                self.AC[l] = newAC[l] if inner(newAC[l], self.AC[l]) >= 0 else {k: -v for k, v in newAC[l].items()}
                self.C[l] = newC[l] if inner(newC[l], self.C[l]) >= 0 else {k: -v for k, v in newC[l].items()}
            self._normalise(); eL, eR = self._gauge(); err = max(eL, eR); hist.append(dict(it=it+1, e=self.e, error=err, seconds=time.perf_counter()-t0))
            if log:
                log(f'  VUMPS {it+1:3d}: energy per cell {self.e:.12f}, |A_C - A_L C| {eL:.2e}, |A_C - C A_R| {eR:.2e}, {time.perf_counter()-t0:.1f} s')
            if err < tol:
                break
        self.environments(tol=max(1e-13, 1e-3*tol)); self.history = hist
        return self.e

    # ---- measurements in the converged state
    def layer_expectation(self, l, op):
        """<O> for an operator of layer l given as blocks {q: (q2, matrix)} with zero label shift."""
        AC = self.AC[l]; return float(sum(np.vdot(AC[(i, q)], np.tensordot(op[q][1], AC[(i, q)], axes=([1], [1])).transpose(1, 0, 2)) for (i, q) in AC if q in op))

    def bond_expectation(self, l, X, Y, s):
        """<X (x) Y> with X on layer l (label shift s) and Y on layer l+1 (shift -s)."""
        mod = self.mod; E = tm_left(eye(self.dims[l]), (0, 0), self.AC[l], self.AC[l], X, mod); A = self.AR[(l+1) % self.L]; F = tm_left(E, s, A, A, Y, mod)
        return float(sum(np.trace(v) for v in F.values()))


def symmetric_dims(d):
    """Sector sizes made equal for M and -M (a truncated finite state can keep them unequal by one)."""
    return {(M, K): max(v, d.get((-M, K), 0)) for (M, K), v in d.items()} | {(-M, K): max(v, d.get((-M, K), 0)) for (M, K), v in d.items()}


def dims_from_finite(eng, layer, scale=None, floor=1):
    """Sector sizes of the bond left of `layer` of a finite state (engine or cross_k.State) with labels relative to half filling."""
    lat = eng.model.lat; left = int(lat.offset[layer]); b = eng.bond[layer]; out = {}       # M = up spins - floor(left/2) (odd left)
    for m, k, d in zip(b.m, b.k, b.dims):
        if d:
            out[(int(m)-left//2, int(k))] = int(d) if scale is None else max(floor, int(round(scale*d)))
    return out
