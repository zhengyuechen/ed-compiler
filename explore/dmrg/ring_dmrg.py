#!/usr/bin/env python3
"""Ring DMRG: a matrix product state along the cylinder whose "sites" are whole rings, with two conserved labels on
every bond, S_z and the momentum k around the cylinder.  Prototype for checking and counting.

What is in here
  Ring      the ring as one site: 2^L states with labels (m, k) (m = number of up spins), in a basis where every
            operator is REAL (basis states invariant under reflection times complex conjugation), the ring Hamiltonian,
            and the 3L pairs of operators that couple neighbouring rings,
            sum_j S_j(r).S_j(r+1) = sum_q [ S_q^z S_-q^z + (S_q^+ S_-q^- + S_q^- S_-q^+)/2 ],
            J2 on the diagonals only changes the coefficient to J1 + 2 J2 cos(2 pi q / L).
  RingDMRG  block-sparse single-site DMRG with subspace expansion (the bond can grow and change its labels although
            only one ring is optimised at a time).  Tensors are dictionaries of dense blocks, one per pair of labels.
  counters  multiply-adds of every dense product, split into: effective-Hamiltonian products, environments, expansion.

Conventions.  A bond carries the label of everything to its LEFT.  Site tensor block (ql, qs): array (D_ql, n_qs, D_qr)
with qr = ql + qs.  LH[q], RH[q]: Hamiltonian of the left / right part in the bond basis.  LX[t][q] (D_{q+dq} x D_q):
operator X_t of the last ring of the left part.  RY[t][q] (D_{q+dq} x D_q): its partner Y_t on the first ring of the
right part (Y_t lowers the right part's label by dq, so the bond label, which counts the left, goes up by dq).

Usage: ring_dmrg.py Lx L D1,D2,... [K] [J2] [nomom]"""
import sys, time, math
import numpy as np
from ring_basis import ring_basis, site_ops

F = dict(heff=0, env=0, expand=0, svd=0)                               # multiply-adds


class Ring:
    def __init__(self, L, momentum=True, J1=1.0, J2=0.0):
        self.L = L; self.mod = L if momentum else 1; d = 1 << L
        U, ch = ring_basis(L)
        refl = np.zeros(d, dtype=int)                                  # reflection y -> -y of a product state
        for c in range(d):
            refl[c] = sum(1 << ((-j) % L) for j in range(L) if (c >> j) & 1)
        Ur = np.zeros_like(U); rng = np.random.default_rng(1)
        groups = {}
        for i, q in enumerate(ch):
            groups.setdefault(q, []).append(i)
        for q, idx in groups.items():                                  # make every block invariant under P.conj
            Us = U[:, idx]; PU = np.zeros_like(Us); PU[refl] = Us.conj()
            M = Us.conj().T @ PU                                       # symmetric unitary
            w, O = np.linalg.eigh(M.real + rng.uniform(0.3, 0.7)*M.imag)
            ph = np.einsum('ia,ij,ja->a', O, M, O)
            Ur[:, idx] = Us @ (O*np.exp(0.5j*np.angle(ph)))
        sz, sp, sm = site_ops(L)
        nb = range(L) if L > 2 else range(1)
        Hr = sum(J1*(sz[j] @ sz[(j+1) % L] + 0.5*(sp[j] @ sm[(j+1) % L] + sm[j] @ sp[(j+1) % L])) for j in nb)
        real = lambda A, what: (_ for _ in ()).throw(AssertionError(what)) if np.abs(A.imag).max() > 1e-10 else np.ascontiguousarray(A.real)
        Hr = real(Ur.conj().T @ Hr @ Ur, 'ring Hamiltonian not real')
        ph = lambda q: np.exp(2j*np.pi*q*np.arange(L)/L)/math.sqrt(L)
        Sq = {(c, q): real(Ur.conj().T @ np.tensordot(ph(q), s, axes=(0, 0)) @ Ur, 'ring operator not real')
              for c, s in (('z', sz), ('+', sp), ('-', sm)) for q in range(L)}
        self.charge = [(m, k % self.mod) for m, k in ch]
        self.idx = {}
        for i, q in enumerate(self.charge):
            self.idx.setdefault(q, []).append(i)
        self.idx = {q: np.array(v) for q, v in sorted(self.idx.items())}
        self.n = {q: len(v) for q, v in self.idx.items()}
        self.Hr = {q: Hr[np.ix_(v, v)] for q, v in self.idx.items()}
        off = max(np.abs(Hr[np.ix_(self.idx[a], self.idx[b])]).max() for a in self.idx for b in self.idx if a != b)
        assert off < 1e-10, 'ring Hamiltonian couples different labels'
        dm = {'z': 0, '+': 1, '-': -1}; self.terms = []
        for q in range(L):
            Jq = J1 + 2*J2*math.cos(2*math.pi*q/L)
            for c, cb, cf in (('z', 'z', 1.0), ('+', '-', 0.5), ('-', '+', 0.5)):
                dq = (dm[c], q % self.mod); X, Y = Sq[(c, q)], Sq[(cb, (-q) % L)]
                Xb, Yb = {}, {}
                for qs, v in self.idx.items():
                    up, dn = self.add(qs, dq), self.sub(qs, dq)
                    if up in self.idx and np.abs(X[np.ix_(self.idx[up], v)]).max() > 1e-12:
                        Xb[qs] = np.ascontiguousarray(X[np.ix_(self.idx[up], v)])
                    if dn in self.idx and np.abs(Y[np.ix_(self.idx[dn], v)]).max() > 1e-12:
                        Yb[qs] = np.ascontiguousarray(Y[np.ix_(self.idx[dn], v)])
                self.terms.append((cf*Jq, dq, Xb, Yb))
        tot = sum(cf*sum(np.linalg.norm(b)**2 for b in Xb.values()) for cf, dq, Xb, Yb in self.terms)
        full = sum(abs(cf)*np.linalg.norm(Sq[(c, q)])**2 for q in range(L) for c, cf in (('z', J1 + 2*J2*math.cos(2*math.pi*q/L)),
                   ('+', 0.5*(J1 + 2*J2*math.cos(2*math.pi*q/L))), ('-', 0.5*(J1 + 2*J2*math.cos(2*math.pi*q/L)))))
        assert abs(abs(tot)-full) < 1e-8*max(1, full) or J2, 'ring operators break the selection rule'

    def add(self, a, b):
        return (a[0]+b[0], (a[1]+b[1]) % self.mod)

    def sub(self, a, b):
        return (a[0]-b[0], (a[1]-b[1]) % self.mod)


class RingDMRG:
    def __init__(self, ring, Lx, target, D0=2, seed=0):
        g = self.g = ring; self.Lx = Lx; self.Q = target; rng = np.random.default_rng(seed); zero = (0, 0)
        left = [{zero}]
        for r in range(Lx):
            left.append({g.add(a, q) for a in left[-1] for q in g.idx})
        right = [None]*(Lx+1); right[Lx] = {target}
        for r in range(Lx-1, -1, -1):
            right[r] = {g.sub(b, q) for b in right[r+1] for q in g.idx}
        self.allowed = [left[r] & right[r] for r in range(Lx+1)]
        assert self.allowed[0] == {zero}, 'target label cannot be reached'
        self.D = [dict() for _ in range(Lx+1)]; self.D[Lx] = {target: 1}; self.A = [dict() for _ in range(Lx)]
        for r in range(Lx-1, 0, -1):                                   # random right-orthonormal tensors
            for ql in sorted(self.allowed[r]):
                cols = [(qs, g.add(ql, qs)) for qs in g.idx if g.add(ql, qs) in self.D[r+1]]
                nc = sum(g.n[qs]*self.D[r+1][qr] for qs, qr in cols)
                if nc == 0:
                    continue
                Dl = min(D0, nc); Qm = np.linalg.qr(rng.standard_normal((nc, Dl)))[0].T; o = 0; self.D[r][ql] = Dl
                for qs, qr in cols:
                    w = g.n[qs]*self.D[r+1][qr]; self.A[r][(ql, qs)] = Qm[:, o:o+w].reshape(Dl, g.n[qs], self.D[r+1][qr]).copy(); o += w
        self.D[0] = {zero: 1}
        for qs in g.idx:
            if qs in self.D[1]:
                self.A[0][(zero, qs)] = rng.standard_normal((1, g.n[qs], self.D[1][qs]))
        nrm = math.sqrt(sum(np.sum(M*M) for M in self.A[0].values()))
        for M in self.A[0].values():
            M /= nrm
        nt = len(g.terms)
        self.LH = [None]*(Lx+1); self.RH = [None]*(Lx+1); self.LX = [None]*(Lx+1); self.RY = [None]*(Lx+1)
        self.LH[0] = {zero: np.zeros((1, 1))}; self.LX[0] = [dict() for _ in range(nt)]
        self.RH[Lx] = {target: np.zeros((1, 1))}; self.RY[Lx] = [dict() for _ in range(nt)]
        for r in range(Lx-1, 0, -1):
            self.grow_right(r)
        self.stats = dict(products=0, solves=0, energies=[], truncation=0.0)
        self.cost = [0.0]*Lx

    # ---- the Hamiltonian of (left part + ring) and/or (ring + right part) applied to a set of blocks of ring r
    def apply(self, r, th, left=True, right=True, what='heff'):
        g = self.g; out = {k: np.zeros_like(v) for k, v in th.items()}; fl = 0
        LH, RH, LX, RY = self.LH[r], self.RH[r+1], self.LX[r], self.RY[r+1]
        for (ql, qs), M in th.items():
            Dl, n, Dr = M.shape; o = out[(ql, qs)]
            if left:
                o += np.tensordot(LH[ql], M, axes=(1, 0)); fl += Dl*Dl*n*Dr
            if right:
                o += M @ RH[g.add(ql, qs)].T; fl += Dl*n*Dr*Dr
            o += np.tensordot(g.Hr[qs], M, axes=(1, 1)).transpose(1, 0, 2); fl += n*n*Dl*Dr
        for t, (cf, dq, Xb, Yb) in enumerate(g.terms):
            if left and LX[t]:
                lx = LX[t]
                for (ql, qs), M in th.items():
                    if ql in lx and qs in Yb:
                        key = (g.add(ql, dq), g.sub(qs, dq))
                        if key in out:
                            Y = Yb[qs]; T = np.tensordot(Y, M, axes=(1, 1))               # (n', Dl, Dr)
                            out[key] += cf*np.tensordot(lx[ql], T, axes=(1, 1))             # (Dl', n', Dr)
                            fl += Y.shape[0]*M.size + lx[ql].shape[0]*T.size
            if right and RY[t]:
                ry = RY[t]
                for (ql, qs), M in th.items():
                    qr = g.add(ql, qs)
                    if qr in ry and qs in Xb:
                        key = (ql, g.add(qs, dq))
                        if key in out:
                            X = Xb[qs]; T = np.tensordot(X, M, axes=(1, 1))               # (n', Dl, Dr)
                            out[key] += cf*(T @ ry[qr].T).transpose(1, 0, 2)                # (Dl, n', Dr')
                            fl += X.shape[0]*M.size + T.size*ry[qr].shape[0]
        F[what] += fl
        return out

    def grow_left(self, r):                                            # needs A[r] left-orthonormal
        g = self.g; A = self.A[r]; phi = self.apply(r, A, left=True, right=False, what='env'); LH = {}; fl = 0
        for (ql, qs), M in A.items():
            qr = g.add(ql, qs); Dr = M.shape[2]
            LH[qr] = LH.get(qr, 0) + M.reshape(-1, Dr).T @ phi[(ql, qs)].reshape(-1, Dr); fl += M.size*Dr
        self.LH[r+1] = {q: 0.5*(v+v.T) for q, v in LH.items()}; LX = []
        for cf, dq, Xb, Yb in g.terms:
            d = {}
            for (ql, qs), M in A.items():
                key = (ql, g.add(qs, dq))
                if qs in Xb and key in A:
                    B = A[key]; T = np.tensordot(Xb[qs], M, axes=(1, 1))                   # (n', Dl, Dr)
                    qr = g.add(ql, qs)
                    d[qr] = d.get(qr, 0) + np.tensordot(B, T, axes=([0, 1], [1, 0]))       # (Dr', Dr)
                    fl += Xb[qs].shape[0]*M.size + B.size*M.shape[2]
            LX.append(d)
        self.LX[r+1] = LX; F['env'] += fl

    def grow_right(self, r):                                           # needs A[r] right-orthonormal
        g = self.g; B = self.A[r]; phi = self.apply(r, B, left=False, right=True, what='env'); RH = {}; fl = 0
        for (ql, qs), M in B.items():
            Dl = M.shape[0]
            RH[ql] = RH.get(ql, 0) + M.reshape(Dl, -1) @ phi[(ql, qs)].reshape(Dl, -1).T; fl += M.size*Dl
        self.RH[r] = {q: 0.5*(v+v.T) for q, v in RH.items()}; RY = []
        for cf, dq, Xb, Yb in g.terms:
            d = {}
            for (ql, qs), M in B.items():
                key = (g.add(ql, dq), g.sub(qs, dq))
                if qs in Yb and key in B:
                    C = B[key]; T = np.tensordot(Yb[qs], M, axes=(1, 1))                   # (n', Dl, Dr)
                    d[ql] = d.get(ql, 0) + np.tensordot(C, T, axes=([1, 2], [0, 2]))       # (Dl', Dl)
                    fl += Yb[qs].shape[0]*M.size + C.size*M.shape[0]
            RY.append(d)
        self.RY[r] = RY; F['env'] += fl

    # ---- lowest state of the effective Hamiltonian of ring r (Lanczos, full reorthogonalisation, small subspace)
    def solve(self, r, tol=1e-9, maxit=40):
        th = self.A[r]; keys = sorted(th); shapes = [th[k].shape for k in keys]
        sizes = [int(np.prod(s)) for s in shapes]; offs = np.concatenate([[0], np.cumsum(sizes)]); n = int(offs[-1])
        pack = lambda d: np.concatenate([d[k].reshape(-1) for k in keys])
        unpack = lambda v: {k: v[offs[i]:offs[i+1]].reshape(shapes[i]) for i, k in enumerate(keys)}

        def mv(v):
            self.stats['products'] += 1
            return pack(self.apply(r, unpack(v)))
        v = pack(th); v = v/np.linalg.norm(v); V = [v]; al = []; be = []; E = None; y = np.array([1.0])
        f0 = F['heff']; p0 = self.stats['products']
        for it in range(min(maxit, n)):
            w = mv(V[-1]); a = float(V[-1] @ w); al.append(a)
            w = w - a*V[-1] - (be[-1]*V[-2] if be else 0)
            for u in V:
                w -= (u @ w)*u
            b = float(np.linalg.norm(w))
            T = np.diag(al) + np.diag(be, 1) + np.diag(be, -1); ev, S = np.linalg.eigh(T); E = float(ev[0]); y = S[:, 0]
            if b*abs(y[-1]) < tol*max(1.0, abs(E)) or b < 1e-13 or len(V) == n:
                break
            be.append(b); V.append(w/b)
        x = sum(c*u for c, u in zip(y, V)); x /= np.linalg.norm(x)
        self.A[r] = unpack(x); self.stats['solves'] += 1
        self.cost[r] = (F['heff']-f0)/max(1, self.stats['products']-p0)   # multiply-adds of one product on this ring
        return E

    # ---- move the centre one ring to the right / left, with subspace expansion
    def _truncate(self, svds, Dmax, cutoff):
        allS = np.sort(np.concatenate([s for _, s, _ in svds.values()]))[::-1]
        thr = max(allS[Dmax] if len(allS) > Dmax else 0.0, cutoff*allS[0])
        return {q: int(np.sum(s > thr)) for q, (_, s, _) in svds.items()}

    def move_right(self, r, Dmax, alpha, cutoff=1e-12):
        g = self.g; th = self.A[r]; Dn = self.D[r+1]; ok = self.allowed[r+1]
        rows = {}                                                      # target label -> list of (ql, qs', Dl, n)
        for ql, Dl in self.D[r].items():
            for qs, n in g.n.items():
                q2 = g.add(ql, qs)
                if q2 in ok:
                    rows.setdefault(q2, []).append((ql, qs, Dl, n))
        extra = {}                                                     # target label -> list of {(ql, qs'): (Dl, n, cols)}
        if alpha > 0:
            phi = self.apply(r, th, left=True, right=False, what='expand')
            for (ql, qs), M in phi.items():
                extra.setdefault(g.add(ql, qs), [{}])[0][(ql, qs)] = M
            for cf, dq, Xb, Yb in g.terms:
                grp = {}
                for (ql, qs), M in th.items():
                    q2 = g.add(g.add(ql, qs), dq)
                    if qs in Xb and q2 in ok:
                        grp.setdefault(q2, {})[(ql, g.add(qs, dq))] = np.tensordot(Xb[qs], M, axes=(1, 1)).transpose(1, 0, 2)
                        F['expand'] += Xb[qs].shape[0]*M.size
                for q2, blk in grp.items():
                    extra.setdefault(q2, []).append(blk)
        svds = {}; old = {}
        for q2, rl in rows.items():
            parts = [{(ql, qs): th[(ql, qs)] for ql, qs, _, _ in rl if (ql, qs) in th}] if q2 in Dn else []
            parts += [p for p in extra.get(q2, []) if p]
            mats = []
            for i, p in enumerate(parts):
                w = next(iter(p.values())).shape[2]
                col = np.concatenate([p[(ql, qs)].reshape(Dl*n, w) if (ql, qs) in p else np.zeros((Dl*n, w)) for ql, qs, Dl, n in rl])
                mats.append(col if (i == 0 and q2 in Dn) else alpha*col)
            if not mats:
                continue
            Mx = np.concatenate(mats, axis=1); old[q2] = Dn.get(q2, 0)
            U, S, Vh = np.linalg.svd(Mx, full_matrices=False); F['svd'] += Mx.shape[0]*Mx.shape[1]*min(Mx.shape)
            svds[q2] = (U, S, Vh)
        keep = self._truncate(svds, Dmax, cutoff); newD = {}; B = self.A[r+1]; newA = {}; newB = {}; kept = 0.0
        for q2, (U, S, Vh) in svds.items():
            k = keep[q2]
            if k == 0:
                continue
            newD[q2] = k; o = 0
            for ql, qs, Dl, n in rows[q2]:
                newA[(ql, qs)] = U[o:o+Dl*n, :k].reshape(Dl, n, k).copy(); o += Dl*n
            C = (S[:k, None]*Vh[:k])[:, :old[q2]]; kept += float(np.sum(C*C))
            for qs, n in g.n.items():
                q3 = g.add(q2, qs)
                if q3 in self.D[r+2]:
                    newB[(q2, qs)] = np.tensordot(C, B[(q2, qs)], axes=(1, 0)) if (q2, qs) in B and old[q2] else np.zeros((k, n, self.D[r+2][q3]))
        nrm = math.sqrt(sum(np.sum(M*M) for M in newB.values()))
        for M in newB.values():
            M /= nrm
        self.stats['truncation'] += max(0.0, 1.0-kept)
        self.A[r] = newA; self.A[r+1] = newB; self.D[r+1] = newD
        self.grow_left(r)

    def move_left(self, r, Dmax, alpha, cutoff=1e-12):
        g = self.g; th = self.A[r]; Dn = self.D[r]; ok = self.allowed[r]
        cols = {}                                                      # target left label -> list of (qs', qr, n, Dr)
        for qr, Dr in self.D[r+1].items():
            for qs, n in g.n.items():
                q0 = g.sub(qr, qs)
                if q0 in ok:
                    cols.setdefault(q0, []).append((qs, qr, n, Dr))
        extra = {}
        if alpha > 0:
            phi = self.apply(r, th, left=False, right=True, what='expand')
            for (ql, qs), M in phi.items():
                extra.setdefault(ql, [{}])[0][(qs, g.add(ql, qs))] = M
            for cf, dq, Xb, Yb in g.terms:
                grp = {}
                for (ql, qs), M in th.items():
                    q0 = g.add(ql, dq)
                    if qs in Yb and q0 in ok:
                        grp.setdefault(q0, {})[(g.sub(qs, dq), g.add(ql, qs))] = np.tensordot(Yb[qs], M, axes=(1, 1)).transpose(1, 0, 2)
                        F['expand'] += Yb[qs].shape[0]*M.size
                for q0, blk in grp.items():
                    extra.setdefault(q0, []).append(blk)
        svds = {}; old = {}
        for q0, cl in cols.items():
            parts = [{(qs, qr): th[(q0, qs)] for qs, qr, _, _ in cl if (q0, qs) in th}] if q0 in Dn else []
            parts += [p for p in extra.get(q0, []) if p]
            mats = []
            for i, p in enumerate(parts):
                w = next(iter(p.values())).shape[0]
                row = np.concatenate([p[(qs, qr)].reshape(w, n*Dr) if (qs, qr) in p else np.zeros((w, n*Dr)) for qs, qr, n, Dr in cl], axis=1)
                mats.append(row if (i == 0 and q0 in Dn) else alpha*row)
            if not mats:
                continue
            Mx = np.concatenate(mats, axis=0); old[q0] = Dn.get(q0, 0)
            U, S, Vh = np.linalg.svd(Mx, full_matrices=False); F['svd'] += Mx.shape[0]*Mx.shape[1]*min(Mx.shape)
            svds[q0] = (U, S, Vh)
        keep = self._truncate(svds, Dmax, cutoff); newD = {}; Aprev = self.A[r-1]; newB = {}; newA = {}; kept = 0.0
        for q0, (U, S, Vh) in svds.items():
            k = keep[q0]
            if k == 0:
                continue
            newD[q0] = k; o = 0
            for qs, qr, n, Dr in cols[q0]:
                newB[(q0, qs)] = Vh[:k, o:o+n*Dr].reshape(k, n, Dr).copy(); o += n*Dr
            C = (U[:, :k]*S[:k])[:old[q0], :]; kept += float(np.sum(C*C))
            for qs, n in g.n.items():
                qm = g.sub(q0, qs)
                if qm in self.D[r-1]:
                    newA[(qm, qs)] = Aprev[(qm, qs)] @ C if (qm, qs) in Aprev and old[q0] else np.zeros((self.D[r-1][qm], n, k))
        nrm = math.sqrt(sum(np.sum(M*M) for M in newA.values()))
        for M in newA.values():
            M /= nrm
        self.stats['truncation'] += max(0.0, 1.0-kept)
        self.A[r] = newB; self.A[r-1] = newA; self.D[r] = newD
        self.grow_right(r)

    def sweep(self, Dmax, alpha, tol=1e-9):
        self.stats['truncation'] = 0.0; E = None
        for r in range(self.Lx-1):
            E = self.solve(r, tol); self.move_right(r, Dmax, alpha)
        for r in range(self.Lx-1, 0, -1):
            E = self.solve(r, tol); self.move_left(r, Dmax, alpha)
        E = self.solve(0, tol); self.stats['energies'].append(E)
        return E

    def bond_counts(self, r):
        """Sizes on bond r: total, and the two sums of cubes (with the momentum label, and with S_z alone)."""
        D = self.D[r]; bym = {}
        for (m, k), v in D.items():
            bym[m] = bym.get(m, 0) + v
        return sum(D.values()), sum(v**3 for v in D.values()), sum(v**3 for v in bym.values()), len(D)


def run(Lx, L, Dmax, K=0, J2=0.0, momentum=True, sweeps=None, log=print, D0=2, seed=0, alphas=None):
    for k in F:
        F[k] = 0
    g = Ring(L, momentum=momentum, J2=J2); target = (Lx*L//2, K % g.mod)
    eng = RingDMRG(g, Lx, target, D0=D0, seed=seed)
    alphas = alphas or [1e-2, 1e-2, 1e-3, 1e-3, 1e-4, 1e-5, 1e-6, 0.0, 0.0]
    t0 = time.perf_counter(); E = None
    for sw, al in enumerate(alphas[:sweeps] if sweeps else alphas):
        f0 = dict(F); p0 = eng.stats['products']; E = eng.sweep(Dmax, al)
        tot, c2, c1, ns = eng.bond_counts(Lx//2)
        if log:
            log(f'  sweep {sw+1} (expansion {al:.0e}): E = {E:.10f} | middle bond {tot} states in {ns} sectors | products {eng.stats["products"]-p0} | '
                f'multiply-adds: products {F["heff"]-f0["heff"]:.2e}, environments {F["env"]-f0["env"]:.2e}, expansion {F["expand"]-f0["expand"]:.2e}, '
                f'SVD (m n min) {F["svd"]-f0["svd"]:.2e} | discarded {eng.stats["truncation"]:.1e} | {time.perf_counter()-t0:.0f} s')
    return E, eng


if __name__ == '__main__':
    Lx, L = int(sys.argv[1]), int(sys.argv[2]); Ds = [int(v) for v in sys.argv[3].split(',')]
    K = int(sys.argv[4]) if len(sys.argv) > 4 else 0; J2 = float(sys.argv[5]) if len(sys.argv) > 5 else 0.0
    momentum = not (len(sys.argv) > 6 and sys.argv[6] == 'nomom')
    print(f'ring DMRG, cylinder of {Lx} rings x {L}' + (f', J2 = {J2}' if J2 else '') + f', S_z = 0, momentum label {"on, K = %d" % K if momentum else "off"}')
    for D in Ds:
        E, eng = run(Lx, L, D, K=K, J2=J2, momentum=momentum)
        tot, c2, c1, ns = eng.bond_counts(Lx//2)
        print(f'D = {D}: E = {E:.10f} | middle bond: {tot} states, sum of cubes {c2:.3e} with (S_z, k), {c1:.3e} with S_z alone (ratio {c1/c2:.1f})', flush=True)
        print('   bond sizes ' + str([sum(d.values()) for d in eng.D]) + ' | one product on each ring, multiply-adds: ' + ', '.join(f'{c:.3e}' for c in eng.cost), flush=True)
