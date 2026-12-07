#!/usr/bin/env python3
"""DMRG in the ED compiler: the problem is stated in the EDC language, the kernels are generated for it.

    lattice cylinder Lx=8 Ly=6           # square lattice, open along x, periodic along y
    couplings J1=1 J2=0.5                # J2 on the diagonals (square only); Delta=0.8: XXZ anisotropy
    sector Sz=0 k=0                      # k: momentum around the cylinder in units of pi (k = 2 K / Ly, K integer)
    solve method=dmrg D=512              # sweeps=9 (after two warm-up sweeps at D/4, D/2)  labels=sz,k (default) | sz   seed=0
                                         # contraction=cached | planned: bounded shape reuse, with optional slab specialization; default baseline
                                         # vector_ops=streamed: FP64 Krylov updates without full-size temporary products, bitwise equal to
                                         # vector_ops=mgs (one vector at a time); default numpy (block re-orthogonalisation)
                                         # tol=3e-5: relative residual of the eigensolver on one layer (a thirtieth
                                         # of it in the closing sweeps)

    lattice cylinder cell=kagome Lx=6 Ly=3   # kagome, YC geometry: Ly unit cells around (circumference 2 Ly sites),
    couplings J1=1 J2=0.1 Delta=1            # Lx chain rings along the cylinder; N = Ly (3 Lx - 1) spins; J2: second neighbours
                                             # ends=cell: one more layer after the last ring, N = 3 Ly Lx
    sector Sz=3 k=2/3                        # any S_z (a magnetisation sector), any momentum 2 K / Ly
                                             # Sz=all: every S_z >= 0 and every momentum (magnetisation curve)
    solve method=dmrg D=1000

Layers.  The cylinder is cut into layers, each closed under the translation around it; a layer is one site of the
chain and every bond carries (number of up spins, momentum) of everything to its left.  Square lattice: every ring is a
layer.  Kagome: chain rings of 2 Ly spins alternate with layers of Ly spins (the third sublattice); every cut between
layers is a straight cut through 2 Ly bonds.  Layers with the same geometry share one "site kind", pairs of
neighbouring layers with the same bonds share one "bond kind".

What is generated.  For every site kind a real basis with the two labels (states invariant under a reflection of the
cylinder times complex conjugation) and the Hamiltonian inside the layer; for every bond kind the pairs of operators
that couple the two layers, sum_q X_q (x) Y_-q, with as few pairs as the geometry allows; all as lists of non-zero
elements in a C library (clang, bound with ctypes, as in edc.py).

One product with the effective Hamiltonian.  The tensor of a layer, theta[a, s, b], is kept in two layouts:
  M layout, one matrix per left label i:   M_i[a, (s, b)]   -- columns are slabs, one per layer state
  U layout, one matrix per right label j:  U_j[(s, a), b]   -- rows are slabs, one per layer state
An operator on the layer moves whole slabs (sparse, like a product of exact diagonalisation); an operator on a bond is
a dense matrix product.  All coupling terms of a bond are stacked, so the left half of the product is ONE matrix
product per left label, GL_i . S_i, and the right half one per right label, S_j . GR_j.  Environments are the same
stacks projected on the new basis; the subspace expansion is the same stack times a random matrix (a sketch).

Conventions.  Label code = m * mod + k.  Term t of a bond: X_t acts on the left layer and raises the label by dq_t,
Y_t on the right layer.  LX_t[j], RY_t[j]: (D_{j+dq} x D_j);  GL_i[:, block t] = cf_t LX_t[i-dq],
GR_j[block t, :] = cf_t RY_t[j-dq]^T."""
import os, sys, math, time, ctypes, hashlib, contextlib, functools
from fractions import Fraction
import numpy as np
import scipy.sparse as sp
import edc

PI32 = ctypes.POINTER(ctypes.c_int32); PI64 = ctypes.POINTER(ctypes.c_int64)


# ------------------------------------------------------------------ lattices as stacks of layers
class Lattice:
    """c cells around the cylinder.  layers[l]: positions y (Fractions in [0, c)) of the spins of layer l.
    bonds: (layer, site, layer', site', J) with layer' = layer or layer + 1.  Reflection y -> y0 - y."""
    def __init__(self, c, layers, bonds, y0, name=''):
        self.c = c; self.layers = [[Fraction(y) % c for y in ys] for ys in layers]; self.y0 = Fraction(y0); self.name = name
        self.offset = np.concatenate([[0], np.cumsum([len(ys) for ys in self.layers])]).astype(int); self.N = int(self.offset[-1])
        self.T = []; self.P = []
        for ys in self.layers:
            pos = {y: i for i, y in enumerate(ys)}
            self.T.append([pos[(y+1) % c] for y in ys]); self.P.append([pos[(self.y0-y) % c] for y in ys])
        self.intra = [[] for _ in self.layers]; self.inter = [[] for _ in self.layers[:-1]]; self.far = [[] for _ in self.layers[:-2]]
        for la, a, lb, b, J in bonds:
            if la == lb:
                self.intra[la].append((min(a, b), max(a, b), float(J)))
            elif lb == la+1:
                self.inter[la].append((a, b, float(J)))
            else:
                assert lb == la+2, 'bonds reach two layers ahead at most'
                self.far[la].append((a, b, float(J)))
        for l in range(len(self.layers)):                              # translation and reflection must map bonds to bonds
            for perm in (self.T[l], self.P[l]):
                S0 = sorted(self.intra[l]); S1 = sorted((min(perm[a], perm[b]), max(perm[a], perm[b]), J) for a, b, J in self.intra[l])
                assert S0 == S1, 'the layer is not symmetric under translation / reflection'
            if l+1 < len(self.layers):
                for pa, pb in ((self.T[l], self.T[l+1]), (self.P[l], self.P[l+1])):
                    assert sorted(self.inter[l]) == sorted((pa[a], pb[b], J) for a, b, J in self.inter[l]), 'bonds between layers not symmetric'
            if l+2 < len(self.layers):
                for pa, pb in ((self.T[l], self.T[l+2]), (self.P[l], self.P[l+2])):
                    assert sorted(self.far[l]) == sorted((pa[a], pb[b], J) for a, b, J in self.far[l]), 'bonds two layers apart not symmetric'

    def global_bonds(self):
        out = []
        for l, bl in enumerate(self.intra):
            out += [(int(self.offset[l]+a), int(self.offset[l]+b), J) for a, b, J in bl]
        for l, bl in enumerate(self.inter):
            out += [(int(self.offset[l]+a), int(self.offset[l+1]+b), J) for a, b, J in bl]
        for l, bl in enumerate(self.far):
            out += [(int(self.offset[l]+a), int(self.offset[l+2]+b), J) for a, b, J in bl]
        return out

    def translation(self):
        return [int(self.offset[l]+t) for l in range(len(self.layers)) for t in self.T[l]]


def square_cylinder(Lx, Ly, J1=1.0, J2=0.0):
    layers = [[Fraction(y) for y in range(Ly)] for _ in range(Lx)]; bonds = []
    for x in range(Lx):
        for y in range(Ly):
            if Ly > 2 or y == 0:
                bonds.append((x, y, x, (y+1) % Ly, J1))
            if x+1 < Lx:
                bonds.append((x, y, x+1, y, J1))
                if J2:
                    bonds.append((x, y, x+1, (y+1) % Ly, J2)); bonds.append((x, y, x+1, (y-1) % Ly, J2))
    return Lattice(Ly, layers, bonds, 0, f'square cylinder {Lx} x {Ly}')


def kagome_cylinder(Lx, c, J1=1.0, tail=False, J2=0.0):
    """YC kagome cylinder with c >= 2 unit cells around: Lx chain rings of 2c spins at y = n/2, and between two rings
    a layer of c spins at y = i + 1/4 (after even rings) or i + 3/4 (after odd rings), each bonded to the ring spins at
    y -+ 1/4 on both sides.  N = c (3 Lx - 1).  tail=True adds one more layer of c spins after the last ring, so that
    the cylinder holds Lx whole unit-cell columns: N = 3 c Lx (the plateau fractions 1/9, 1/3, ... then exist)."""
    assert c >= 2; layers = []; bonds = []
    for j in range(Lx):
        lr = len(layers); layers.append([Fraction(n, 2) for n in range(2*c)])
        bonds += [(lr, n, lr, (n+1) % (2*c), J1) for n in range(2*c)]
        if j+1 < Lx or tail:
            off = Fraction(1, 4) if j % 2 == 0 else Fraction(3, 4); layers.append([i+off for i in range(c)])
            for i in range(c):
                for dy in (Fraction(-1, 4), Fraction(1, 4)):
                    n = int(((i+off+dy) % c)*2); bonds.append((lr, n, lr+1, i, J1))
                    if j+1 < Lx:
                        bonds.append((lr+1, i, lr+2, n, J1))
                    if J2:                                             # second neighbours of a single-layer spin: ring spins at y -+ 3/4
                        n2 = int(((i+off+3*dy) % c)*2); bonds.append((lr, n2, lr+1, i, J2))
                        if j+1 < Lx:
                            bonds.append((lr+1, i, lr+2, n2, J2))
        if J2 and j+1 < Lx:                                            # and ring to ring at the same y, across the single layer
            bonds += [(lr, n, lr+2, n, J2) for n in range(2*c)]
    return Lattice(c, layers, bonds, Fraction(1, 2), f'kagome cylinder YC{2*c}, {Lx} rings' + (' and a last layer' if tail else '') + (f', J2 = {J2}' if J2 else ''))


def kagome_cylinder_cells(Lx, c, J1=1.0):
    """The same lattice written from the unit cell (three spins per cell, six bonds per cell), as a plain bond list.
    Used only to check kagome_cylinder: numbering s0(i,j) = 3c j + 2i, s1 = 3c j + 2i + 1, s2 = 3c j + 2c + i."""
    s0 = lambda i, j: 3*c*j + 2*(i % c); s1 = lambda i, j: 3*c*j + 2*(i % c) + 1; s2 = lambda i, j: 3*c*j + 2*c + (i % c); b = []
    for j in range(Lx):
        for i in range(c):
            b += [(s0(i, j), s1(i, j)), (s1(i, j), s0(i+1, j))]
            if j+1 < Lx:
                b += [(s0(i, j), s2(i, j)), (s1(i, j), s2(i, j)), (s2(i, j), s0(i, j+1)), (s2(i, j), s1(i-1, j+1))]
    return [(min(a, d), max(a, d), J1) for a, d in b]


def exact_levels(bonds, N, nup, Delta=1.0, tperm=None, c=1, tol=1e-11):
    """Lowest level of an XXZ model on a bond list at fixed number of up spins; with tperm (site -> site, a translation
    of order c) the lowest level of every momentum sector.  Product basis; a reference for tests, small N only."""
    import itertools, scipy.sparse.linalg as sla
    st = np.array([sum(1 << b for b in cb) for cb in itertools.combinations(range(N), nup)], dtype=np.int64); st.sort(); n = len(st)
    diag = np.zeros(n); rows, cols, vals = [], [], []
    for i, j, J in bonds:
        bi, bj = (st >> i) & 1, (st >> j) & 1; diag += J*Delta*np.where(bi == bj, 0.25, -0.25)
        sel = np.nonzero(bi != bj)[0]; rows.append(np.searchsorted(st, st[sel] ^ ((1 << i) | (1 << j)))); cols.append(sel); vals.append(np.full(len(sel), 0.5*J))
    H = sp.csr_matrix((np.concatenate(vals), (np.concatenate(rows), np.concatenate(cols))), shape=(n, n)) + sp.diags(diag)
    if tperm is None:
        return float(sla.eigsh(H, k=1, which='SA', tol=tol, return_eigenvectors=False)[0]) if n > 600 else float(np.linalg.eigvalsh(H.toarray())[0])
    t = np.zeros(n, dtype=np.int64)
    for a in range(N):
        t |= ((st >> a) & 1) << tperm[a]
    perm = np.searchsorted(st, t); out = {}
    for k in range(c):
        def proj(v):
            acc = v.astype(complex); w = v
            for s in range(1, c):
                u = np.empty_like(w); u[perm] = w; w = u; acc = acc + np.exp(2j*np.pi*k*s/c)*w
            return acc/c
        v0 = proj(np.random.default_rng(k).standard_normal(n).astype(complex))
        if np.linalg.norm(v0) < 1e-12:
            continue
        if n <= 600:
            Hd = H.toarray(); Pm = np.array([proj(e) for e in np.eye(n, dtype=complex)]).T; w, V = np.linalg.eigh(Pm)
            V = V[:, w > 0.5]
            if V.shape[1]:
                out[k] = float(np.linalg.eigvalsh(V.conj().T @ Hd @ V)[0])
        else:
            op = sla.LinearOperator((n, n), matvec=lambda v: proj(H @ proj(v)), dtype=complex)
            out[k] = float(sla.eigsh(op, k=1, which='SA', v0=v0, tol=tol, return_eigenvectors=False)[0])
    return out


# ------------------------------------------------------------------ site kinds and bond kinds
class SiteKind:
    """One kind of layer: n spins, the translation and the reflection as site permutations, its bonds.  Gives the real
    basis with labels (m, k) and operators of the layer as lists of non-zeros in that basis."""
    def __init__(self, ys, c, Tp, Pp, intra, Delta, mod):
        self.n = n = len(ys); self.S = d = 1 << n; self.c = c; codes = np.arange(d, dtype=np.int64)
        assert n <= 10, 'layers of more than 10 spins need a sparse construction of the layer basis (not written)'
        self.cell = [int(math.floor(y)) for y in ys]; self.sub = [y - math.floor(y) for y in ys]
        self.psub = {self.sub[a]: self.sub[Pp[a]] for a in range(n)}  # sublattice -> its image under the reflection

        def lift(perm):
            out = np.zeros(d, dtype=np.int64)
            for a in range(n):
                out |= ((codes >> a) & 1) << perm[a]
            return out
        tmap, refl = lift(Tp), lift(Pp); seen = np.zeros(d, bool); cols = []; ch = []
        for s in range(d):
            if seen[s]:
                continue
            orb = [s]; x = int(tmap[s])
            while x != s:
                orb.append(x); x = int(tmap[x])
            seen[orb] = True; p = len(orb); m = bin(s).count('1')
            for k in range(c):
                if (k*p) % c:
                    continue
                v = np.zeros(d, complex); v[orb] = np.exp(2j*np.pi*k*np.arange(p)/c)/math.sqrt(p)     # T v = exp(-2 pi i k / c) v
                cols.append(v); ch.append((m, k))
        order = sorted(range(d), key=lambda i: ch[i]); U = np.array([cols[i] for i in order]).T; ch = [ch[i] for i in order]
        Ur = np.zeros_like(U); rng = np.random.default_rng(1); self.blocks = {}
        for i, q in enumerate(ch):
            self.blocks.setdefault(q, []).append(i)
        for q, idx in self.blocks.items():                            # every block invariant under reflection x conjugation
            Us = U[:, idx]; PU = np.zeros_like(Us); PU[refl] = Us.conj(); M = Us.conj().T @ PU
            w, O = np.linalg.eigh(M.real + rng.uniform(0.3, 0.7)*M.imag)
            Ur[:, idx] = Us @ (O*np.exp(0.5j*np.angle(np.einsum('ia,ij,ja->a', O, M, O))))
        self.blocks = {q: np.array(v) for q, v in self.blocks.items()}; self.Ur = Ur
        self.sm = np.array([m for m, k in ch], dtype=np.int64); self.sk = np.array([k % mod for m, k in ch], dtype=np.int64)
        self.sectors = sorted(set(zip(self.sm.tolist(), self.sk.tolist())))
        up = [((codes >> a) & 1).astype(bool) for a in range(n)]
        self.sz = [sp.diags(np.where(u, 0.5, -0.5)).tocsr() for u in up]
        self.sp = [sp.csr_matrix((np.ones(int((~u).sum())), (codes[~u] | (1 << a), codes[~u])), shape=(d, d)) for a, u in enumerate(up)]
        self.sm_ = [m.T.tocsr() for m in self.sp]
        H = sp.csr_matrix((d, d))
        for a, b, J in intra:
            H = H + J*(Delta*self.sz[a] @ self.sz[b] + 0.5*(self.sp[a] @ self.sm_[b] + self.sm_[a] @ self.sp[b]))
        o, i, v = self.transform(H, 0, 0)
        assert len(v) == 0 or np.abs(v.imag).max() < 1e-9, 'layer Hamiltonian not real'
        self.H = (o, i, v.real.copy())

    def op(self, comp, a):
        return {'z': self.sz, '+': self.sp, '-': self.sm_}[comp][a]

    def transform(self, O, dm, dq):
        """Product-basis operator -> non-zeros (out, in, value) in the layer basis; it must shift the labels by (dm, dq)."""
        outs, ins, vals = [], [], []
        for (m, k), idx in self.blocks.items():
            tgt = self.blocks.get((m+dm, (k+dq) % self.c)); W = O @ self.Ur[:, idx]
            if tgt is None:
                assert (not W.size) or np.abs(W).max() < 1e-10, 'operator leaves the labelled space'
                continue
            B = self.Ur[:, tgt].conj().T @ W
            assert abs(np.linalg.norm(B)-np.linalg.norm(W)) < 1e-9*max(1.0, np.linalg.norm(W)), 'operator breaks the selection rule'
            r, cc = np.nonzero(np.abs(B) > 1e-12); outs.append(tgt[r]); ins.append(idx[cc]); vals.append(B[r, cc])
        if not outs:
            return np.zeros(0, int), np.zeros(0, int), np.zeros(0, complex)
        o, i, v = np.concatenate(outs), np.concatenate(ins), np.concatenate(vals); s = np.lexsort((i, o))
        return o[s], i[s], v[s]


def _realify(v):
    ph = np.exp(1j*np.angle(v[np.argmax(np.abs(v))])); r = v/ph
    assert np.abs(r.imag).max() < 1e-9, 'operator is not real up to a phase in the reflection-invariant basis'
    return r.real.copy(), ph


class BondKind:
    """Coupling of two neighbouring layers as sum_t cf_t X_t (x) Y_t, each term with definite label shifts."""
    def __init__(self, KL, KR, inter, c, Delta, mod):
        subsL, subsR = sorted(set(KL.sub)), sorted(set(KR.sub)); right = len(subsR) <= len(subsL)
        K0 = KR if right else KL; groups = []; seen = set()
        for sb in (subsR if right else subsL):
            if sb not in seen:
                seen |= {sb, K0.psub[sb]}; groups.append((sb,) if K0.psub[sb] == sb else (sb, K0.psub[sb]))
        self.cf = []; self.dm = []; self.dk = []; self.X = []; self.Y = []
        for comp, cbar, cf, dm in (('z', 'z', Delta, 0), ('+', '-', 0.5, 1), ('-', '+', 0.5, -1)):
            if cf == 0:
                continue
            for q in range(c):
                pair = {}
                for sub in (subsR if right else subsL):
                    X = sp.csr_matrix((KL.S, KL.S), dtype=complex); Y = sp.csr_matrix((KR.S, KR.S), dtype=complex)
                    if right:                                          # spins b of one sublattice of the right layer
                        for b in range(KR.n):
                            if KR.sub[b] != sub:
                                continue
                            f = np.exp(2j*np.pi*q*KR.cell[b]/c)/math.sqrt(c); Y = Y + np.conj(f)*KR.op(cbar, b)
                            for a, b2, J in inter:
                                if b2 == b:
                                    X = X + (f*J)*KL.op(comp, a)
                    else:
                        for a in range(KL.n):
                            if KL.sub[a] != sub:
                                continue
                            f = np.exp(2j*np.pi*q*KL.cell[a]/c)/math.sqrt(c); X = X + f*KL.op(comp, a)
                            for a2, b, J in inter:
                                if a2 == a:
                                    Y = Y + (np.conj(f)*J)*KR.op(cbar, b)
                    pair[sub] = (X, Y)
                combos = []
                for g in groups:                                       # two sublattices that the reflection exchanges: sum and difference
                    combos += [pair[g[0]]] if len(g) == 1 else [((pair[g[0]][0] + sg*pair[g[1]][0])/math.sqrt(2), (pair[g[0]][1] + sg*pair[g[1]][1])/math.sqrt(2))
                                                                for sg in (1, -1)]
                for X, Y in combos:
                    xo, xi, xv = KL.transform(X, dm, q); yo, yi, yv = KR.transform(Y, -dm, -q)
                    if len(xv) == 0 or len(yv) == 0:
                        continue
                    xr, px = _realify(xv); yr, py = _realify(yv); f = cf*px*py
                    assert abs(f.imag) < 1e-9, 'coupling not real'
                    self.cf.append(float(f.real)); self.dm.append(dm); self.dk.append(q % mod); self.X.append((xo, xi, xr)); self.Y.append((yo, yi, yr))
        self.NT = len(self.cf); self.dm = np.array(self.dm, dtype=np.int64); self.dk = np.array(self.dk, dtype=np.int64)


class Model:
    def __init__(self, lat, Delta=1.0, momentum=True):
        self.lat = lat; self.c = c = lat.c; self.mod = c if momentum else 1; self.Delta = Delta; self.n = len(lat.layers)
        self.kinds = []; self.bkinds = []; self.site_kind = []; self.bond_kind = []; sk = {}; bk = {}
        for l, ys in enumerate(lat.layers):
            key = (tuple(ys), tuple(sorted(lat.intra[l])))
            if key not in sk:
                sk[key] = len(self.kinds); self.kinds.append(SiteKind(ys, c, lat.T[l], lat.P[l], lat.intra[l], Delta, self.mod))
            self.site_kind.append(sk[key])
        for l in range(self.n-1):
            key = (self.site_kind[l], self.site_kind[l+1], tuple(sorted(lat.inter[l])))
            if key not in bk:
                bk[key] = len(self.bkinds)
                self.bkinds.append(BondKind(self.kinds[key[0]], self.kinds[key[1]], lat.inter[l], c, Delta, self.mod))
            self.bond_kind.append(bk[key])
        self.fkinds = []; self.far_kind = []; fk = {}                  # couplings two layers apart
        for l in range(self.n-2):
            if not lat.far[l]:
                self.far_kind.append(-1); continue
            key = (self.site_kind[l], self.site_kind[l+2], tuple(sorted(lat.far[l])))
            if key not in fk:
                fk[key] = len(self.fkinds); self.fkinds.append(BondKind(self.kinds[key[0]], self.kinds[key[1]], lat.far[l], c, Delta, self.mod))
            self.far_kind.append(fk[key])
        # the stack a layer contracts with its left environment: terms of the bond to its left (operator Y on this layer)
        # followed by terms that started two layers back; and with its right environment: terms of the bond to its right
        # (operator X on this layer) followed by terms that end two layers ahead
        self.lstacks = []; self.rstacks = []; self.site_ls = []; self.site_rs = []; ls = {}; rs = {}
        for r in range(self.n):
            nb = self.bond_kind[r-1] if r > 0 else -1; fb = self.far_kind[r-2] if r >= 2 else -1
            self.site_ls.append(self._stack(ls, self.lstacks, (self.site_kind[r], nb, fb), 'Y', far_scale=False))
            nb = self.bond_kind[r] if r < self.n-1 else -1; fb = self.far_kind[r] if r <= self.n-3 else -1
            self.site_rs.append(self._stack(rs, self.rstacks, (self.site_kind[r], nb, fb), 'X', far_scale=True))

    def _stack(self, index, stacks, key, which, far_scale):
        _, nb, fb = key
        if nb < 0 and fb < 0:
            return -1
        if key not in index:
            N = self.bkinds[nb] if nb >= 0 else None; Fk = self.fkinds[fb] if fb >= 0 else None; st = type('Stack', (), {})()
            parts = [k for k in (N, Fk) if k is not None]
            st.NN = N.NT if N else 0; st.NT = sum(k.NT for k in parts); st.ops = sum((list(getattr(k, which)) for k in parts), [])
            st.dm = np.concatenate([k.dm for k in parts]); st.dk = np.concatenate([k.dk for k in parts])
            st.scale = (list(N.cf) if N else []) + ([float(x) for x in Fk.cf] if (Fk and far_scale) else [1.0]*(Fk.NT if Fk else 0))
            index[key] = len(stacks); stacks.append(st)
        return index[key]

    def lstack(self, b):                                               # stack kinds of bond b (between layers b-1 and b)
        return self.lstacks[self.site_ls[b]] if 0 < b < self.n and self.site_ls[b] >= 0 else None

    def rstack(self, b):
        return self.rstacks[self.site_rs[b-1]] if 0 < b < self.n and self.site_rs[b-1] >= 0 else None

    def through(self, r):                                              # terms that pass layer r untouched: far kind of layers r-1, r+1
        return self.fkinds[self.far_kind[r-1]] if 1 <= r <= self.n-2 and self.far_kind[r-1] >= 0 else None


# ------------------------------------------------------------------ the generated library
C_BODY = r'''
typedef struct { int nL, nR, S, sk, bl, br, NTL, NTR, NTLq, NTRp, NNL, NNR, NTH; const int *DL, *DR, *cst, *rst, *cw, *rh, *ul, *mr, *C, *R;
                 const int64_t *Moff, *Uoff; const int *srcL, *wstL, *WL, *srcR, *wstR, *WR, *srcLq, *wstLq, *WLq, *srcRp, *wstRp, *WRp;
                 const int64_t *LHoff, *GLoff, *RHoff, *GRoff, *Qoff, *Poff; const double *cfth; void *contract; } plan_t;
typedef void (*dgemm_t)(const char*, const char*, const int*, const int*, const int*, const double*, const double*, const int*,
                        const double*, const int*, const double*, double*, const int*);
static dgemm_t dgemm_f;
typedef struct { double g, s; char pad[48]; } tc_t;
static tc_t TC[1024];
static double *SB_POOL[1024];
static size_t SB_CAP[1024];
static double *get_sb(size_t need, int *owned) {
  int t = omp_get_thread_num();
  if (need < 1) need = 1;
  if (t >= 1024) { *owned = 1; return (double*)malloc(sizeof(double)*need); }
  *owned = 0;
  if (need > SB_CAP[t]) {
    double *p = (double*)realloc(SB_POOL[t], sizeof(double)*need);
    if (!p) return NULL;
    SB_POOL[t] = p; SB_CAP[t] = need;
  }
  return SB_POOL[t];
}
void set_blas(void *p) { dgemm_f = (dgemm_t)p; }
void set_threads(int n) { omp_set_num_threads(n); }
void counts(double *c, int reset) {
  double g = 0.0, s = 0.0;
  for (int i = 0; i < 1024; i++) { g += TC[i].g; s += TC[i].s; if (reset) { TC[i].g = 0.0; TC[i].s = 0.0; } }
  c[0] = g; c[1] = s;
}

/* The NumPy reference rounds alpha*x before subtracting/adding it.  Do not
   contract these two operations into FMA or change their vector order. */
#if defined(__clang__)
#pragma clang fp contract(off)
#elif defined(__GNUC__)
#pragma GCC push_options
#pragma GCC optimize ("fp-contract=off")
#endif
void vector_sub(int64_t n, double alpha, const double *x, double *y) {
  #pragma omp parallel for schedule(static) if (n >= 16384)
  for (int64_t i = 0; i < n; i++) y[i] -= alpha*x[i];
}
void vector_sum(int64_t n, int k, const double *coefficients, const double *const *vectors, double *out) {
  #pragma omp parallel for schedule(static) if (n >= 16384)
  for (int64_t i = 0; i < n; i++) {
    double acc = 0.0;
    for (int j = 0; j < k; j++) acc += coefficients[j]*vectors[j][i];
    out[i] = acc;
  }
}
#if defined(__clang__)
#pragma clang fp contract(fast)
#elif defined(__GNUC__)
#pragma GCC pop_options
#endif

/* row-major C (m x n) = alpha op(A) op(B) + beta C, through the column-major routine: C^T = op(B)^T op(A)^T */
static void gemm(int ta, int tb, int m, int n, int k, double alpha, const double *A, int lda, const double *B, int ldb,
                 double beta, double *C, int ldc) {
  if (m <= 0 || n <= 0) return;
  if (k <= 0) { if (beta == 0.0) for (int i = 0; i < m; i++) memset(C + (int64_t)i*ldc, 0, sizeof(double)*n); return; }
  TC[omp_get_thread_num() & 1023].g += (double)m*n*k;
  dgemm_f(tb ? "T" : "N", ta ? "T" : "N", &n, &m, &k, &alpha, B, &ldb, A, &lda, &beta, C, &ldc);
}

/* Shape-dependent sparse slab schedules.  Tensor values and environments are never cached.
   Records retain the original term/element order, so floating-point additions are unchanged. */
typedef struct { int64_t src, dst; int rows, width, src_stride, dst_stride; double value, scaled; } slab_t;
typedef struct { int64_t *lp, *rp; slab_t *left, *right; double *lw, *rw; } contract_t;

static int64_t slab_schedule(const plan_t *p, int right, int64_t *ptr, slab_t *out, double *work) {
  int nq = right ? p->nR : p->nL, NT = right ? p->NTR : p->NTL, kind = right ? p->br : p->bl;
  int64_t ne = 0; ptr[0] = 0;
  if (!NT) { for (int q = 0; q < nq; q++) { ptr[q+1] = 0; work[q] = 0.0; } return 0; }
  const int *OP = right ? XPb[kind] : YPb[kind], *OO = right ? XOb[kind] : YOb[kind], *OI = right ? XIb[kind] : YIb[kind];
  const double *OV = right ? XVb[kind] : YVb[kind], *CF = right ? XFb[kind] : YFb[kind];
  for (int q = 0; q < nq; q++) {
    work[q] = 0.0;
    for (int t = 0; t < NT; t++) {
      int qs = (right ? p->srcR : p->srcL)[q*NT+t]; if (qs < 0) continue;
      int D = (right ? p->DR : p->DL)[qs]; if (!D) continue;
      int w0 = (right ? p->wstR : p->wstL)[q*NT+t];
      for (int e = OP[t]; e < OP[t+1]; e++) {
        int a = (right ? p->rst : p->cst)[qs*p->S+OI[e]], b = (right ? p->rst : p->cst)[q*p->S+OO[e]];
        if (a < 0 || b < 0) continue;
        int h = right ? p->rh[qs*p->S+OI[e]] : D, w = right ? D : p->cw[qs*p->S+OI[e]];
        if (out) {
          slab_t *z = out + ne;
          z->src = right ? p->Uoff[qs]+(int64_t)a*D : p->Moff[qs]+a;
          z->dst = right ? (int64_t)b*p->WR[q]+w0 : (int64_t)w0*p->C[q]+b;
          z->rows = h; z->width = w; z->src_stride = right ? D : p->C[qs]; z->dst_stride = right ? p->WR[q] : p->C[q];
          z->value = OV[e]; z->scaled = CF[t]*OV[e];
        }
        ne++; work[q] += (double)h*w;
      }
    }
    ptr[q+1] = ne;
  }
  return ne;
}
void free_contract(void *vp) {
  contract_t *c = (contract_t*)vp; if (!c) return;
  free(c->lp); free(c->rp); free(c->left); free(c->right); free(c->lw); free(c->rw); free(c);
}
/* A caller-owned memory limit makes specialization optional even for unusually large layer bases. */
int64_t prepare_contract(plan_t *p, int64_t limit) {
  if (p->contract) return 0;
  contract_t *c = (contract_t*)calloc(1, sizeof(contract_t)); if (!c) return 0;
  c->lp = (int64_t*)malloc(sizeof(int64_t)*(p->nL+1)); c->rp = (int64_t*)malloc(sizeof(int64_t)*(p->nR+1));
  c->lw = (double*)malloc(sizeof(double)*p->nL); c->rw = (double*)malloc(sizeof(double)*p->nR);
  if (!c->lp || !c->rp || !c->lw || !c->rw) { free_contract(c); return 0; }
  int64_t nl = slab_schedule(p, 0, c->lp, NULL, c->lw), nr = slab_schedule(p, 1, c->rp, NULL, c->rw);
  int64_t bytes = sizeof(contract_t) + sizeof(int64_t)*(p->nL+p->nR+2) + sizeof(double)*(p->nL+p->nR) + sizeof(slab_t)*((nl ? nl : 1)+(nr ? nr : 1));
  if (bytes > limit) { free_contract(c); return 0; }
  c->left = (slab_t*)malloc(sizeof(slab_t)*(nl ? nl : 1)); c->right = (slab_t*)malloc(sizeof(slab_t)*(nr ? nr : 1));
  if (!c->left || !c->right) { free_contract(c); return 0; }
  slab_schedule(p, 0, c->lp, c->left, c->lw); slab_schedule(p, 1, c->rp, c->right, c->rw);
  p->contract = c; return bytes;
}
static void scheduled_slabs(const slab_t *ops, int64_t begin, int64_t end, double work, const double *input, double *output, int scale) {
  for (int64_t e = begin; e < end; e++) {
    const slab_t *z = ops + e; double v = scale ? z->scaled : z->value;
    for (int a = 0; a < z->rows; a++) {
      const double *s = input + z->src + (int64_t)a*z->src_stride; double *d = output + z->dst + (int64_t)a*z->dst_stride;
      for (int b = 0; b < z->width; b++) d[b] += v*s[b];
    }
  }
  TC[omp_get_thread_num() & 1023].s += work;
}

/* S^L of target left label it: (WL x C_it); block t = M_src K_t (the operator Y_t of the left bond moves column slabs) */
static void sl_build(const plan_t *p, int it, const double *M, double *Sb, int scale) {
  int S = p->S, NT = p->NTL, Ct = p->C[it], W = p->WL[it];
  const int *YP = YPb[p->bl], *YO = YOb[p->bl], *YI = YIb[p->bl]; const double *YV = YVb[p->bl], *CF = YFb[p->bl];
  memset(Sb, 0, sizeof(double)*(size_t)W*Ct);
  if (p->contract) { const contract_t *c = (const contract_t*)p->contract;
    scheduled_slabs(c->left, c->lp[it], c->lp[it+1], c->lw[it], M, Sb, scale); return; }
  double ns = 0.0;
  for (int t = 0; t < NT; t++) {
    int is = p->srcL[it*NT+t]; if (is < 0) continue;
    int Dis = p->DL[is]; if (!Dis) continue;
    int w0 = p->wstL[it*NT+t], Cs = p->C[is]; const double *Ms = M + p->Moff[is]; double f = scale ? CF[t] : 1.0;
    for (int e = YP[t]; e < YP[t+1]; e++) {
      int cs = p->cst[is*S+YI[e]], ct = p->cst[it*S+YO[e]];
      if (cs < 0 || ct < 0) continue;
      int w = p->cw[is*S+YI[e]]; double v = f*YV[e];
      for (int a = 0; a < Dis; a++) {
        double *d = Sb + (int64_t)(w0+a)*Ct + ct; const double *s = Ms + (int64_t)a*Cs + cs;
        for (int b = 0; b < w; b++) d[b] += v*s[b];
      }
      ns += (double)Dis*w;
    }
  }
  TC[omp_get_thread_num() & 1023].s += ns;
}

/* S^R of target right label jt: (R_jt x WR); block t = K_t U_src (the operator X_t of the right bond moves row slabs) */
static void sr_build(const plan_t *p, int jt, const double *U, double *Sb, int scale) {
  int S = p->S, NT = p->NTR, Rt = p->R[jt], W = p->WR[jt];
  const int *XP = XPb[p->br], *XO = XOb[p->br], *XI = XIb[p->br]; const double *XV = XVb[p->br], *CF = XFb[p->br];
  memset(Sb, 0, sizeof(double)*(size_t)Rt*W);
  if (p->contract) { const contract_t *c = (const contract_t*)p->contract;
    scheduled_slabs(c->right, c->rp[jt], c->rp[jt+1], c->rw[jt], U, Sb, scale); return; }
  double ns = 0.0;
  for (int t = 0; t < NT; t++) {
    int js = p->srcR[jt*NT+t]; if (js < 0) continue;
    int Djs = p->DR[js]; if (!Djs) continue;
    int w0 = p->wstR[jt*NT+t]; const double *Us = U + p->Uoff[js]; double f = scale ? CF[t] : 1.0;
    for (int e = XP[t]; e < XP[t+1]; e++) {
      int rs = p->rst[js*S+XI[e]], rt = p->rst[jt*S+XO[e]];
      if (rs < 0 || rt < 0) continue;
      int h = p->rh[js*S+XI[e]]; double v = f*XV[e];
      for (int a = 0; a < h; a++) {
        double *d = Sb + (int64_t)(rt+a)*W + w0; const double *s = Us + (int64_t)(rs+a)*Djs;
        for (int b = 0; b < Djs; b++) d[b] += v*s[b];
      }
      ns += (double)h*Djs;
    }
  }
  TC[omp_get_thread_num() & 1023].s += ns;
}

/* A coupling between the layers on both sides passes this layer untouched: LX_t (x) 1 (x) RY_t.
   S^th of target right label jt: (R_jt x WTH); block t, row slab s = LX_t . (row slab s of U_src).  LX_t comes from QL, the
   projected right stack of the left bond (its far columns); the block layout is that of the far rows of PR. */
static void th_build(const plan_t *p, int jt, const double *QL, const double *U, double *Sb, int WTH, int wn) {
  int S = p->S, Rt = p->R[jt];
  memset(Sb, 0, sizeof(double)*(size_t)Rt*WTH);
  for (int t = 0; t < p->NTH; t++) {
    int js = p->srcRp[jt*p->NTRp + p->NNR + t]; if (js < 0) continue;
    int Djs = p->DR[js]; if (!Djs) continue;
    int w0 = p->wstRp[jt*p->NTRp + p->NNR + t] - wn;
    for (int s = 0; s < S; s++) {
      int rt = p->rst[jt*S+s], rs = p->rst[js*S+s]; if (rt < 0 || rs < 0) continue;
      int it = p->ul[jt*S+s], is = p->ul[js*S+s];
      if (p->srcLq[it*p->NTLq + p->NNL + t] != is) continue;
      gemm(0, 0, p->DL[it], Djs, p->DL[is], 1.0, QL + p->Qoff[it] + p->wstLq[it*p->NTLq + p->NNL + t], p->WLq[it],
           U + p->Uoff[js] + (int64_t)rs*Djs, Djs, 0.0, Sb + (int64_t)rt*WTH + w0, WTH);
    }
  }
}
/* the mirror image for the right environment: S^thL of target left label it: (WTHq x C_it);
   block t, column slab s = cf_t (column slab s of M_src) . RY_t^T, with RY_t^T from the far rows of PR */
static void thl_build(const plan_t *p, int it, const double *PR, const double *M, double *Sb, int WTHq, int wnq) {
  int S = p->S, Ct = p->C[it];
  memset(Sb, 0, sizeof(double)*(size_t)WTHq*Ct);
  for (int t = 0; t < p->NTH; t++) {
    int is = p->srcLq[it*p->NTLq + p->NNL + t]; if (is < 0) continue;
    int Dis = p->DL[is]; if (!Dis) continue;
    int w0 = p->wstLq[it*p->NTLq + p->NNL + t] - wnq, Cs = p->C[is];
    for (int s = 0; s < S; s++) {
      int ct = p->cst[it*S+s], cs = p->cst[is*S+s]; if (ct < 0 || cs < 0) continue;
      int jt = p->mr[it*S+s], js = p->mr[is*S+s];
      if (p->srcRp[jt*p->NTRp + p->NNR + t] != js) continue;
      int Djt = p->DR[jt], Djs = p->DR[js];
      gemm(0, 0, Dis, Djt, Djs, p->cfth[t], M + p->Moff[is] + cs, Cs, PR + p->Poff[jt] + (int64_t)p->wstRp[jt*p->NTRp + p->NNR + t]*Djt, Djt,
           0.0, Sb + (int64_t)w0*Ct + ct, Ct);
    }
  }
}
static size_t max_th(const plan_t *p) { size_t m = 1; for (int j = 0; j < p->nR; j++) { size_t x = (size_t)p->R[j]*p->WRp[j]; if (x > m) m = x; } return m; }
static size_t max_thl(const plan_t *p) { size_t m = 1; for (int i = 0; i < p->nL; i++) { size_t x = (size_t)p->WLq[i]*p->C[i]; if (x > m) m = x; } return m; }
/* out (U layout) += sum_t (LX_t x 1 x RY_t) U */
void through_half(const plan_t *p, const double *QL, const double *PR, const double *U, double *out) {
  if (!p->NTH) return;
  size_t msz = max_th(p);
  #pragma omp parallel
  { int own = 0; double *Sb = get_sb(msz, &own);
  #pragma omp for schedule(dynamic)
  for (int j = 0; j < p->nR; j++) { int Dj = p->DR[j], Rj = p->R[j]; if (!Dj || !Rj) continue;
    int wn = p->wstRp[j*p->NTRp + p->NNR], WTH = p->WRp[j] - wn; if (WTH <= 0) continue;
    th_build(p, j, QL, U, Sb, WTH, wn);
    gemm(0, 0, Rj, Dj, WTH, 1.0, Sb, WTH, PR + p->Poff[j] + (int64_t)wn*Dj, Dj, 1.0, out + p->Uoff[j], Dj); }
  if (own) free(Sb); }
}

static size_t max_sl(const plan_t *p) { size_t m = 1; for (int i = 0; i < p->nL; i++) { size_t x = (size_t)p->WL[i]*p->C[i]; if (x > m) m = x; } return m; }
static size_t max_sr(const plan_t *p) { size_t m = 1; for (int j = 0; j < p->nR; j++) { size_t x = (size_t)p->R[j]*p->WR[j]; if (x > m) m = x; } return m; }

void m2u(const plan_t *p, const double *M, double *U) {
  int S = p->S;
  #pragma omp parallel for schedule(dynamic)
  for (int j = 0; j < p->nR; j++) { int Dj = p->DR[j]; if (!Dj) continue;
    for (int s = 0; s < S; s++) { int r0 = p->rst[j*S+s]; if (r0 < 0) continue;
      int i = p->ul[j*S+s], Di = p->DL[i], c0 = p->cst[i*S+s];
      for (int a = 0; a < Di; a++) memcpy(U + p->Uoff[j] + (int64_t)(r0+a)*Dj, M + p->Moff[i] + (int64_t)a*p->C[i] + c0, sizeof(double)*Dj); } }
}
void u2m(const plan_t *p, const double *U, double *M, int add) {
  int S = p->S;
  #pragma omp parallel for schedule(dynamic)
  for (int i = 0; i < p->nL; i++) { int Di = p->DL[i], Ci = p->C[i]; if (!Di || !Ci) continue;
    for (int s = 0; s < S; s++) { int c0 = p->cst[i*S+s]; if (c0 < 0) continue;
      int j = p->mr[i*S+s], Dj = p->DR[j], r0 = p->rst[j*S+s];
      for (int a = 0; a < Di; a++) { const double *u = U + p->Uoff[j] + (int64_t)(r0+a)*Dj; double *m = M + p->Moff[i] + (int64_t)a*Ci + c0;
        if (add) for (int b = 0; b < Dj; b++) m[b] += u[b]; else memcpy(m, u, sizeof(double)*Dj); } } }
}

/* out = (H of the left part) M + sum_t cf_t (LX_t x Y_t) M, in the M layout */
void left_half(const plan_t *p, const double *LH, const double *GL, const double *M, double *out) {
  size_t msz = max_sl(p);
  #pragma omp parallel
  { int own = 0; double *Sb = get_sb(msz, &own);
  #pragma omp for schedule(dynamic)
  for (int i = 0; i < p->nL; i++) { int Di = p->DL[i], Ci = p->C[i], W = p->WL[i]; if (!Di || !Ci) continue;
    gemm(0, 0, Di, Ci, Di, 1.0, LH + p->LHoff[i], Di, M + p->Moff[i], Ci, 0.0, out + p->Moff[i], Ci);
    if (W) { sl_build(p, i, M, Sb, 0); gemm(0, 0, Di, Ci, W, 1.0, GL + p->GLoff[i], W, Sb, Ci, 1.0, out + p->Moff[i], Ci); } }
  if (own) free(Sb); }
}
/* out = U (H of the right part) + sum_t cf_t (X_t x RY_t) U, in the U layout */
void right_half(const plan_t *p, const double *RH, const double *GR, const double *U, double *out) {
  size_t msz = max_sr(p);
  #pragma omp parallel
  { int own = 0; double *Sb = get_sb(msz, &own);
  #pragma omp for schedule(dynamic)
  for (int j = 0; j < p->nR; j++) { int Dj = p->DR[j], Rj = p->R[j], W = p->WR[j]; if (!Dj || !Rj) continue;
    gemm(0, 0, Rj, Dj, Dj, 1.0, U + p->Uoff[j], Dj, RH + p->RHoff[j], Dj, 0.0, out + p->Uoff[j], Dj);
    if (W) { sr_build(p, j, U, Sb, 0); gemm(0, 0, Rj, Dj, W, 1.0, Sb, W, GR + p->GRoff[j], Dj, 1.0, out + p->Uoff[j], Dj); } }
  if (own) free(Sb); }
}
/* out += (Hamiltonian inside the layer) U, in the U layout */
void hr_u(const plan_t *p, const double *U, double *out) {
  int S = p->S, NH = NHk[p->sk]; const int *HO = HOk[p->sk], *HI = HIk[p->sk]; const double *HV = HVk[p->sk];
  #pragma omp parallel for schedule(dynamic)
  for (int j = 0; j < p->nR; j++) { int Dj = p->DR[j]; if (!Dj) continue;
    double ns = 0.0;
    for (int e = 0; e < NH; e++) { int rs = p->rst[j*S+HI[e]], rt = p->rst[j*S+HO[e]]; if (rs < 0 || rt < 0) continue;
      int64_t n = (int64_t)p->rh[j*S+HI[e]]*Dj; const double *s = U + p->Uoff[j] + (int64_t)rs*Dj; double *d = out + p->Uoff[j] + (int64_t)rt*Dj, v = HV[e];
      for (int64_t x = 0; x < n; x++) d[x] += v*s[x];
      ns += (double)n; }
    TC[omp_get_thread_num() & 1023].s += ns; }
}
void heff(const plan_t *p, const double *LH, const double *GL, const double *RH, const double *GR, const double *QL, const double *PR,
          const double *M, double *out, double *U, double *oU) {
  left_half(p, LH, GL, M, out); m2u(p, M, U); right_half(p, RH, GR, U, oU); through_half(p, QL, PR, U, oU); hr_u(p, U, oU); u2m(p, oU, out, 1);
}
/* out_i (w_i x C_i) = Mat_i (w_i x WL_i) S^L_i  -- with random Mat: the sketch of the expansion for a move to the left */
void sl_apply(const plan_t *p, const double *Mat, const int64_t *moff, const int *wv, const double *M, double *out, const int64_t *ooff) {
  size_t msz = max_sl(p);
  #pragma omp parallel
  { int own = 0; double *Sb = get_sb(msz, &own);
  #pragma omp for schedule(dynamic)
  for (int i = 0; i < p->nL; i++) { int w = wv[i], Ci = p->C[i], W = p->WL[i]; if (!w || !Ci) continue;
    if (W) sl_build(p, i, M, Sb, 0);
    gemm(0, 0, w, Ci, W, 1.0, Mat + moff[i], W, Sb, Ci, 0.0, out + ooff[i], Ci); }
  if (own) free(Sb); }
}
/* out_j (R_j x w_j) = S^R_j Mat_j (WR_j x w_j) */
void sr_apply(const plan_t *p, const double *Mat, const int64_t *moff, const int *wv, const double *U, double *out, const int64_t *ooff) {
  size_t msz = max_sr(p);
  #pragma omp parallel
  { int own = 0; double *Sb = get_sb(msz, &own);
  #pragma omp for schedule(dynamic)
  for (int j = 0; j < p->nR; j++) { int w = wv[j], Rj = p->R[j], W = p->WR[j]; if (!w || !Rj) continue;
    if (W) sr_build(p, j, U, Sb, 0);
    gemm(0, 0, Rj, w, W, 1.0, Sb, W, Mat + moff[j], w, 0.0, out + ooff[j], w); }
  if (own) free(Sb); }
}
/* new right environment on the left bond.  RH_i = phi_i M_i^T.  PF_i (WL_i x D_i) = S^L_i M_i^T: the operators Y of this
   layer in the new basis (near terms with their coefficient, far-arriving terms without).  GR_i (WLq_i x D_i), in the
   layout of the right stack of that bond: the near rows of PF, then the far terms that pass this layer, from PR. */
void grow_right(const plan_t *p, const double *M, const double *phi, const double *PR, double *GR, const int64_t *goff, double *RH,
                const int64_t *hoff, double *PF, const int64_t *poff) {
  size_t msz = max_sl(p), mt = max_thl(p); if (mt > msz) msz = mt;
  #pragma omp parallel
  { int own = 0; double *Sb = get_sb(msz, &own);
  #pragma omp for schedule(dynamic)
  for (int i = 0; i < p->nL; i++) { int Di = p->DL[i], Ci = p->C[i], W = p->WL[i]; if (!Di) continue;
    double *H = RH + hoff[i];
    gemm(0, 1, Di, Di, Ci, 1.0, phi + p->Moff[i], Ci, M + p->Moff[i], Ci, 0.0, H, Di);
    for (int a = 0; a < Di; a++) for (int b = 0; b < a; b++) { double x = 0.5*(H[a*Di+b] + H[b*Di+a]); H[a*Di+b] = x; H[b*Di+a] = x; }
    if (W) { if (Ci) sl_build(p, i, M, Sb, 1);
      gemm(0, 1, W, Di, Ci, 1.0, Sb, Ci, M + p->Moff[i], Ci, 0.0, PF + poff[i], Di); }
    int Wq = p->WLq[i]; if (!Wq) continue;
    int wn = p->NTH ? p->wstLq[i*p->NTLq + p->NNL] : Wq;
    if (wn) memcpy(GR + goff[i], PF + poff[i], sizeof(double)*(size_t)wn*Di);
    if (Wq > wn) { if (Ci) thl_build(p, i, PR, M, Sb, Wq-wn, wn);
      gemm(0, 1, Wq-wn, Di, Ci, 1.0, Sb, Ci, M + p->Moff[i], Ci, 0.0, GR + goff[i] + (int64_t)wn*Di, Di); } }
  if (own) free(Sb); }
}
/* new left environment on the right bond.  LH_j = U_j^T phi_j.  QF_j (D_j x WR_j) = U_j^T S^R_j: the operators X of this
   layer in the new basis, with their coefficients.  GL_j (D_j x WRp_j), in the layout of the left stack of that bond: the
   near columns of QF, then the far terms that pass this layer, from QL. */
void grow_left(const plan_t *p, const double *U, const double *phi, const double *QL, double *GL, const int64_t *goff, double *LH,
               const int64_t *hoff, double *QF, const int64_t *qoff) {
  size_t msz = max_sr(p), mt = max_th(p); if (mt > msz) msz = mt;
  #pragma omp parallel
  { int own = 0; double *Sb = get_sb(msz, &own);
  #pragma omp for schedule(dynamic)
  for (int j = 0; j < p->nR; j++) { int Dj = p->DR[j], Rj = p->R[j], W = p->WR[j]; if (!Dj) continue;
    double *H = LH + hoff[j];
    gemm(1, 0, Dj, Dj, Rj, 1.0, U + p->Uoff[j], Dj, phi + p->Uoff[j], Dj, 0.0, H, Dj);
    for (int a = 0; a < Dj; a++) for (int b = 0; b < a; b++) { double x = 0.5*(H[a*Dj+b] + H[b*Dj+a]); H[a*Dj+b] = x; H[b*Dj+a] = x; }
    if (W) { if (Rj) sr_build(p, j, U, Sb, 1);
      gemm(1, 0, Dj, W, Rj, 1.0, U + p->Uoff[j], Dj, Sb, W, 0.0, QF + qoff[j], W); }
    int Wp = p->WRp[j]; if (!Wp) continue;
    int wn = p->NTH ? p->wstRp[j*p->NTRp + p->NNR] : Wp;
    for (int a = 0; a < Dj && wn; a++) memcpy(GL + goff[j] + (int64_t)a*Wp, QF + qoff[j] + (int64_t)a*W, sizeof(double)*wn);
    if (Wp > wn) { if (Rj) th_build(p, j, QL, U, Sb, Wp-wn, wn);
      gemm(1, 0, Dj, Wp-wn, Rj, 1.0, U + p->Uoff[j], Dj, Sb, Wp-wn, 0.0, GL + goff[j] + wn, Wp); } }
  if (own) free(Sb); }
}
'''


def emit_c(model):
    fd = lambda v: repr(float(v)); fi = lambda v: str(int(v))

    def table(name, ctype, vals, fmt):
        vals = list(vals)
        return f'static const {ctype} {name}[] = {{' + ','.join(fmt(v) for v in (vals or [0])) + '};\n'
    o = ['#include <stdlib.h>\n#include <string.h>\n#include <stdint.h>\n#include <omp.h>\n']
    for s, kd in enumerate(model.kinds):
        o += [table(f'H{s}O', 'int', kd.H[0], fi), table(f'H{s}I', 'int', kd.H[1], fi), table(f'H{s}V', 'double', kd.H[2], fd)]
    nk = range(len(model.kinds))
    o.append(table('NHk', 'int', [len(kd.H[0]) for kd in model.kinds], fi))
    for nm, ct in (('O', 'int'), ('I', 'int'), ('V', 'double')):
        o.append(f'static const {ct} *H{nm}k[] = {{' + ','.join(f'H{s}{nm}' for s in nk) + '};\n')
    cat = lambda ops, i: np.concatenate([a[i] for a in ops]) if ops else []
    for nm, stacks in (('Y', model.lstacks), ('X', model.rstacks)):   # Y tables: left stacks; X tables: right stacks
        for b, st in enumerate(stacks):
            ptr = np.concatenate([[0], np.cumsum([len(a[0]) for a in st.ops])])
            o += [table(f'{nm}{b}P', 'int', ptr, fi), table(f'{nm}{b}O', 'int', cat(st.ops, 0), fi),
                  table(f'{nm}{b}I', 'int', cat(st.ops, 1), fi), table(f'{nm}{b}V', 'double', cat(st.ops, 2), fd),
                  table(f'{nm}{b}F', 'double', st.scale, fd)]
        for suf, ct in (('P', 'int'), ('O', 'int'), ('I', 'int'), ('V', 'double'), ('F', 'double')):
            o.append(f'static const {ct} *{nm}{suf}b[] = {{' + (','.join(f'{nm}{b}{suf}' for b in range(len(stacks))) or '0') + '};\n')
    return ''.join(o) + C_BODY


class PlanC(ctypes.Structure):
    _fields_ = [(n, ctypes.c_int) for n in ('nL', 'nR', 'S', 'sk', 'bl', 'br', 'NTL', 'NTR', 'NTLq', 'NTRp', 'NNL', 'NNR', 'NTH')] + \
               [(n, PI32) for n in ('DL', 'DR', 'cst', 'rst', 'cw', 'rh', 'ul', 'mr', 'C', 'R')] + [('Moff', PI64), ('Uoff', PI64)] + \
               [(n, PI32) for n in ('srcL', 'wstL', 'WL', 'srcR', 'wstR', 'WR', 'srcLq', 'wstLq', 'WLq', 'srcRp', 'wstRp', 'WRp')] + \
               [(n, PI64) for n in ('LHoff', 'GLoff', 'RHoff', 'GRoff', 'Qoff', 'Poff')] + \
               [('cfth', ctypes.POINTER(ctypes.c_double)), ('contract', ctypes.c_void_p)]


def _blas_pointer():
    import scipy.linalg.cython_blas as cb
    cap = cb.__pyx_capi__['dgemm']; api = ctypes.pythonapi
    api.PyCapsule_GetName.restype = ctypes.c_char_p; api.PyCapsule_GetName.argtypes = [ctypes.py_object]
    api.PyCapsule_GetPointer.restype = ctypes.c_void_p; api.PyCapsule_GetPointer.argtypes = [ctypes.py_object, ctypes.c_char_p]
    return api.PyCapsule_GetPointer(cap, api.PyCapsule_GetName(cap))


_LIBS = {}


_BLAS = None


def _blas_controller():
    """threadpoolctl's controller for the BLAS libraries loaded now (numpy's and scipy's may be two), or False."""
    global _BLAS
    if _BLAS is None:
        try:
            from threadpoolctl import ThreadpoolController
            _BLAS = ThreadpoolController().select(user_api='blas')
        except Exception:                                          # not installed, or an unknown library
            _BLAS = False
    return _BLAS


_DEPTH = 0


@contextlib.contextmanager
def one_thread_blas():
    """Every BLAS library of the process on one thread inside (the previous counts are restored after).  The DMRG
    runs its blocks on the OpenMP threads of the compiled library, and each thread calls dgemm on its own block; a
    multi-threaded BLAS inside would oversubscribe the cores, and its threads keep spinning after the small
    factorisations and products between the calls (51-spin YC6 kagome, D = 1000, 64 cores: 39 s with one BLAS thread,
    more than 200 s with 64).  Nested uses cost nothing."""
    global _DEPTH
    c = _blas_controller() if _DEPTH == 0 else None
    _DEPTH += 1
    try:
        if c:
            with c.limit(limits=1):
                yield
        else:
            yield
    finally:
        _DEPTH -= 1


def _one_thread_method(f):
    @functools.wraps(f)
    def g(*a, **k):
        with one_thread_blas():
            return f(*a, **k)
    g._one_thread_blas = True
    return g


class _OneThreadBLAS:
    """The compiled library with every call inside one_thread_blas() (a call outside a sweep: states, levels)."""

    def __init__(self, lib):
        self._lib = lib

    def __getattr__(self, name):
        f = getattr(self._lib, name)
        if not callable(f) or name.startswith('set_'):
            return f

        def call(*a):
            if _DEPTH:
                return f(*a)
            with one_thread_blas():
                return f(*a)
        object.__setattr__(self, name, call)
        return call


def _threads():
    """Threads for the C loops: EDC_DMRG_THREADS, else OMP_NUM_THREADS, else the CPUs this process may run on."""
    for k in ('EDC_DMRG_THREADS', 'OMP_NUM_THREADS'):
        v = os.environ.get(k, '').split(',')[0].strip()
        if v.isdigit() and int(v) > 0:
            return int(v)
    try:
        return len(os.sched_getaffinity(0))
    except AttributeError:
        return os.cpu_count() or 1


def library(model):
    src = emit_c(model); key = hashlib.sha1(src.encode()).hexdigest()
    if key not in _LIBS:
        lib, dt, so = edc.compile_source(src, 'dmrg')
        V = ctypes.c_void_p; PP = ctypes.POINTER(PlanC)
        for name, args in (('set_blas', [V]), ('set_threads', [ctypes.c_int]), ('counts', [V, ctypes.c_int]), ('m2u', [PP, V, V]),
                           ('u2m', [PP, V, V, ctypes.c_int]), ('left_half', [PP, V, V, V, V]), ('right_half', [PP, V, V, V, V]), ('hr_u', [PP, V, V]),
                           ('heff', [PP]+[V]*10), ('sl_apply', [PP]+[V]*6), ('sr_apply', [PP]+[V]*6),
                           ('grow_right', [PP]+[V]*9), ('grow_left', [PP]+[V]*9)):
            getattr(lib, name).argtypes = args; getattr(lib, name).restype = None
        lib.prepare_contract.argtypes = [PP, ctypes.c_int64]; lib.prepare_contract.restype = ctypes.c_int64
        lib.free_contract.argtypes = [V]; lib.free_contract.restype = None
        lib.vector_sub.argtypes = [ctypes.c_int64, ctypes.c_double, V, V]; lib.vector_sub.restype = None
        lib.vector_sum.argtypes = [ctypes.c_int64, ctypes.c_int, V, V, V]; lib.vector_sum.restype = None
        lib.set_blas(_blas_pointer()); nt = _threads()
        if nt > 1 and not _blas_controller() and os.environ.get('EDC_DMRG_THREADS') is None and \
                os.environ.get('OPENBLAS_NUM_THREADS') != '1':
            # without threadpoolctl the BLAS threads cannot be held at one: the C loops stay on one thread (the
            # earlier default) unless EDC_DMRG_THREADS asks for more
            import warnings
            warnings.warn('edc.dmrg.layer: threadpoolctl is missing, so the BLAS threads cannot be held at one during '
                          'the DMRG; the C loops run on one thread. Install threadpoolctl, or set OPENBLAS_NUM_THREADS=1 '
                          '(and EDC_DMRG_THREADS) for the multi-threaded C loops.')
            nt = 1
        lib.set_threads(nt)
        _LIBS[key] = (_OneThreadBLAS(lib), dt)
    return _LIBS[key]


# ------------------------------------------------------------------ bonds and the layout of one layer tensor
class Bond:
    def __init__(self, labels, mod, mmax):
        lab = sorted(labels); self.n = len(lab); self.mod = mod; self.mmax = mmax
        self.m = np.array([q[0] for q in lab], dtype=np.int64); self.k = np.array([q[1] for q in lab], dtype=np.int64)
        self.table = np.full((mmax+1)*mod, -1, dtype=np.int32); self.table[self.m*mod+self.k] = np.arange(self.n)
        self.dims = np.zeros(self.n, dtype=np.int32)

    def lookup(self, m, k):
        ok = (m >= 0) & (m <= self.mmax)
        return np.where(ok, self.table[np.where(ok, m, 0)*self.mod+k], -1).astype(np.int32)

    def stack(self, bk):
        """For every label of this bond and every term of its bond kind: source label, start of its block, total."""
        if bk is None or bk.NT == 0:
            return np.full((self.n, 1), -1, dtype=np.int32), np.zeros((self.n, 1), dtype=np.int32), np.zeros(self.n, dtype=np.int32)
        src = self.lookup(self.m[:, None]-bk.dm[None, :], (self.k[:, None]-bk.dk[None, :]) % self.mod)
        d = np.where(src >= 0, self.dims[np.maximum(src, 0)], 0).astype(np.int32)
        return np.ascontiguousarray(src), np.ascontiguousarray(np.cumsum(d, axis=1)-d, dtype=np.int32), d.sum(1).astype(np.int32)


def _off(sizes):
    return np.concatenate([[0], np.cumsum(sizes.astype(np.int64))]).astype(np.int64)


class Plan:
    """Every offset of one layer tensor and its environments, from the sector sizes of its two bonds (no loops)."""
    def __init__(self, model, r, bl, br):
        kd = model.kinds[model.site_kind[r]]; mod = model.mod
        mr = br.lookup(bl.m[:, None]+kd.sm[None, :], (bl.k[:, None]+kd.sk[None, :]) % mod)
        cw = np.where(mr >= 0, br.dims[np.maximum(mr, 0)], 0).astype(np.int32); cst = (np.cumsum(cw, axis=1)-cw).astype(np.int32); cst[cw == 0] = -1
        ul = bl.lookup(br.m[:, None]-kd.sm[None, :], (br.k[:, None]-kd.sk[None, :]) % mod)
        rh = np.where(ul >= 0, bl.dims[np.maximum(ul, 0)], 0).astype(np.int32); rst = (np.cumsum(rh, axis=1)-rh).astype(np.int32); rst[rh == 0] = -1
        self.DL = bl.dims.copy(); self.DR = br.dims.copy(); self.C = cw.sum(1).astype(np.int32); self.R = rh.sum(1).astype(np.int32)
        self.cst, self.rst, self.cw, self.rh, self.ul, self.mr = (np.ascontiguousarray(a, dtype=np.int32) for a in (cst, rst, cw, rh, ul, mr))
        self.Moff = _off(self.DL.astype(np.int64)*self.C); self.Uoff = _off(self.R.astype(np.int64)*self.DR)
        # left bond r: the stack this layer contracts (near terms, then terms from two layers back) and the right stack of the
        # same bond (near terms, then terms that end one layer ahead); right bond r+1: the same two, roles exchanged
        sL, sLq, sR, sRp, th = model.lstack(r), model.rstack(r), model.rstack(r+1), model.lstack(r+1), model.through(r)
        self.srcL, self.wstL, self.WL = bl.stack(sL); self.srcLq, self.wstLq, self.WLq = bl.stack(sLq)
        self.srcR, self.wstR, self.WR = br.stack(sR); self.srcRp, self.wstRp, self.WRp = br.stack(sRp)
        i64 = lambda a: a.astype(np.int64)
        self.LHoff = _off(i64(self.DL)**2); self.GLoff = _off(i64(self.DL)*self.WL); self.Qoff = _off(i64(self.DL)*self.WLq)
        self.RHoff = _off(i64(self.DR)**2); self.GRoff = _off(i64(self.WR)*self.DR); self.Poff = _off(i64(self.WRp)*self.DR)
        self.GLoffR = _off(i64(self.DR)*self.WRp); self.QoffR = _off(i64(self.DR)*self.WR)       # environments this layer writes
        self.GRoffL = _off(i64(self.WLq)*self.DL); self.PoffL = _off(i64(self.WL)*self.DL)
        self.cfth = np.array(th.cf if th else [0.0], dtype=np.float64)
        self.size = int(self.Moff[-1]); assert self.size == int(self.Uoff[-1])
        self.nL, self.nR = bl.n, br.n
        c = PlanC(); c.nL, c.nR, c.S, c.sk, c.bl, c.br = bl.n, br.n, kd.S, model.site_kind[r], model.site_ls[r], model.site_rs[r]
        c.NTL, c.NTR, c.NTLq, c.NTRp = (st.NT if st else 0 for st in (sL, sR, sLq, sRp))
        c.NNL = (sL.NN if sL else sLq.NN if sLq else 0); c.NNR = (sR.NN if sR else sRp.NN if sRp else 0); c.NTH = th.NT if th else 0
        assert (not th) or (sLq.NT == sLq.NN+th.NT and sRp.NT == sRp.NN+th.NT)
        for name, typ in PlanC._fields_[13:-1]:
            setattr(c, name, getattr(self, name).ctypes.data_as(typ))
        self.c = c; self.ref = ctypes.byref(c)


def _p(a):
    return a.ctypes.data


def svd(A, full_matrices=False):
    """Fall back to LAPACK gesvd if the divide-and-conquer SVD fails to converge."""
    try:
        return np.linalg.svd(A, full_matrices=full_matrices)
    except np.linalg.LinAlgError:
        import scipy.linalg as _sl
        return _sl.svd(A, full_matrices=full_matrices, lapack_driver='gesvd')


class DMRG:
    def __init_subclass__(cls, **kw):                           # a subclass's own sweep also runs with one-thread BLAS
        super().__init_subclass__(**kw)
        f = cls.__dict__.get('sweep')
        if f is not None and not getattr(f, '_one_thread_blas', False):
            cls.sweep = _one_thread_method(f)

    def __init__(self, model, nup, K=0, D0=2, seed=0, contraction='baseline', vector_ops='numpy'):
        self.model = model; self.n = n = model.n; self.lib, self.compile_time = library(model); self.rng = rng = np.random.default_rng(seed)
        if contraction not in ('baseline', 'cached', 'planned'):
            raise ValueError("contraction must be 'baseline', 'cached', or 'planned'")
        if vector_ops not in ('numpy', 'mgs', 'streamed'):
            raise ValueError("vector_ops must be 'numpy', 'mgs' or 'streamed'")
        self.vector_ops = vector_ops
        self.contraction = contraction; self._contract_planner = None
        if contraction != 'baseline':
            from edc.dmrg.contract import PlanFactory
            self._contract_planner = PlanFactory(model, self.lib, specialize=contraction == 'planned')
        self._plan = self._contract_planner if self._contract_planner else lambda r, bl, br: Plan(model, r, bl, br)
        self.sketch = 0.2                                              # sketch columns per kept state once the bond is full
        self.noise = 0.0                                               # random part added to the start of every layer solve
        self.random = 0.03                                             # random directions in the expansion, relative to the sketch:
                                                                       # an exact eigenstate that the coupling terms annihilate (a magnon
                                                                       # of the kagome flat band inside one ring) is otherwise a fixed point
        mod = model.mod; add = lambda a, q: (a[0]+q[0], (a[1]+q[1]) % mod); sub = lambda a, q: (a[0]-q[0], (a[1]-q[1]) % mod)
        kinds = [model.kinds[s] for s in model.site_kind]; target = (nup, K % mod); left = [{(0, 0)}]
        for r in range(n):
            left.append({add(a, q) for a in left[-1] for q in kinds[r].sectors})
        right = [None]*(n+1); right[n] = {target}
        for r in range(n-1, -1, -1):
            right[r] = {sub(b, q) for b in right[r+1] for q in kinds[r].sectors}
        assert target in left[n], 'this sector does not exist'
        self.bond = [Bond(left[r] & right[r], mod, model.lat.N) for r in range(n+1)]
        self.bond[n].dims[:] = 1; self.bond[0].dims[:] = 1
        self.M = [None]*n; self.plan = [None]*n
        self.LH = [None]*(n+1); self.GL = [None]*(n+1); self.RH = [None]*(n+1); self.GR = [None]*(n+1)
        self.Q = [np.zeros(1)]*(n+1); self.P = [np.zeros(1)]*(n+1)     # projected right stack of a bond (left side), left stack (right side)
        for r in range(n-1, 0, -1):                                    # random right-orthonormal start
            C = self._plan(r, self.bond[r], self.bond[r+1]).C
            self.bond[r].dims[:] = np.minimum(D0, C); p = self.plan[r] = self._plan(r, self.bond[r], self.bond[r+1])
            self.M[r] = np.zeros(p.size)
            for i in np.nonzero(p.DL)[0]:
                self.M[r][p.Moff[i]:p.Moff[i+1]] = np.linalg.qr(rng.standard_normal((p.C[i], p.DL[i])))[0].T.reshape(-1)
        p = self.plan[0] = self._plan(0, self.bond[0], self.bond[1]); v = rng.standard_normal(p.size); self.M[0] = v/np.linalg.norm(v)
        self.LH[0] = np.zeros(1); self.GL[0] = np.zeros(1); self.RH[n] = np.zeros(1); self.GR[n] = np.zeros(1)
        for r in range(n-1, 0, -1):
            self._grow_right(r)
        self.stats = dict(products=0, solves=0, energies=[], truncation=0.0, t_products=0.0, t_svd=0.0, t_env=0.0)

    # ---- environments
    def _grow_right(self, r):                                          # needs M[r] right-orthonormal, RH/GR[r+1]
        p = self.plan[r]; M = self.M[r]; lib = self.lib; U = np.empty(p.size); oU = np.empty(p.size); phi = np.empty(p.size)
        lib.m2u(p.ref, _p(M), _p(U)); lib.right_half(p.ref, _p(self.RH[r+1]), _p(self.GR[r+1]), _p(U), _p(oU)); lib.hr_u(p.ref, _p(U), _p(oU))
        lib.u2m(p.ref, _p(oU), _p(phi), 0)
        self.GR[r] = np.zeros(max(1, int(p.GRoffL[-1]))); self.RH[r] = np.zeros(max(1, int(p.LHoff[-1]))); self.P[r] = np.zeros(max(1, int(p.PoffL[-1])))
        lib.grow_right(p.ref, _p(M), _p(phi), _p(self.P[r+1]), _p(self.GR[r]), _p(p.GRoffL), _p(self.RH[r]), _p(p.LHoff), _p(self.P[r]), _p(p.PoffL))

    def _grow_left(self, r):                                           # needs M[r] left-orthonormal, LH/GL[r]
        p = self.plan[r]; M = self.M[r]; lib = self.lib; U = np.empty(p.size); phi = np.zeros(p.size); pU = np.empty(p.size)
        lib.left_half(p.ref, _p(self.LH[r]), _p(self.GL[r]), _p(M), _p(phi)); lib.m2u(p.ref, _p(M), _p(U)); lib.m2u(p.ref, _p(phi), _p(pU))
        lib.hr_u(p.ref, _p(U), _p(pU))
        self.GL[r+1] = np.zeros(max(1, int(p.GLoffR[-1]))); self.LH[r+1] = np.zeros(max(1, int(p.RHoff[-1]))); self.Q[r+1] = np.zeros(max(1, int(p.QoffR[-1])))
        lib.grow_left(p.ref, _p(U), _p(pU), _p(self.Q[r]), _p(self.GL[r+1]), _p(p.GLoffR), _p(self.LH[r+1]), _p(p.RHoff), _p(self.Q[r+1]), _p(p.QoffR))

    # ---- lowest state of the effective Hamiltonian of layer r
    def solve(self, r, tol=1e-6, maxit=40):
        p = self.plan[r]; lib = self.lib; n = p.size; U = np.empty(n); oU = np.empty(n)
        streamed = self.vector_ops == 'streamed'
        LH, GL, RH, GR, QL, PR = (_p(a) for a in (self.LH[r], self.GL[r], self.RH[r+1], self.GR[r+1], self.Q[r], self.P[r+1]))

        def mv(v):
            out = np.zeros(n); lib.heff(p.ref, LH, GL, RH, GR, QL, PR, _p(v), _p(out), _p(U), _p(oU)); self.stats['products'] += 1
            return out
        t0 = time.perf_counter(); v = self.M[r]/np.linalg.norm(self.M[r])
        if self.noise > 0:                                            # a start that is an exact eigenvector cannot leave its symmetry sector
            xi = self.rng.standard_normal(n); v = v + (self.noise/np.linalg.norm(xi))*xi; v /= np.linalg.norm(v)
        if streamed or self.vector_ops == 'mgs':                      # modified Gram-Schmidt, one Krylov vector at a time;
            V = [v]; al = []; be = []; E = None; y = np.array([1.0])  # 'streamed' runs the same updates in compiled loops
            vp = [_p(v)] if streamed else None
            for it in range(min(maxit, n)):
                w = mv(V[-1]); a = float(V[-1] @ w); al.append(a)
                if streamed:
                    wp = _p(w); lib.vector_sub(n, a, vp[-1], wp)
                    if be:
                        lib.vector_sub(n, be[-1], vp[-2], wp)
                    for u, up in zip(V, vp):
                        lib.vector_sub(n, float(u @ w), up, wp)
                else:
                    w -= a*V[-1]
                    if be:
                        w -= be[-1]*V[-2]
                    for u in V:
                        w -= (u @ w)*u
                b = float(np.linalg.norm(w))
                ev, Sv = np.linalg.eigh(np.diag(al) + np.diag(be, 1) + np.diag(be, -1)); E = float(ev[0]); y = Sv[:, 0]
                if b*abs(y[-1]) < tol*max(1.0, abs(E)) or b < 1e-13 or len(V) == n:
                    break
                be.append(b); V.append(w/b)
                if streamed:
                    vp.append(_p(V[-1]))
            if streamed:                                              # at maxit V may hold one unused vector: the sum runs over len(y)
                coefficients = np.ascontiguousarray(y); pointers = (ctypes.c_void_p*len(vp))(*vp); x = np.empty(n)
                lib.vector_sum(n, len(y), _p(coefficients), pointers, _p(x))
            else:
                x = sum(c*u for c, u in zip(y, V))
        else:
            # Krylov vectors as the rows of one array; full re-orthogonalisation as two matrix-vector products, w -= (V w) V
            m = min(maxit, n); V = np.empty((m, n)); V[0] = v; al = []; be = []; E = None; y = np.array([1.0]); k = 1
            for it in range(m):
                w = mv(V[it]); a = float(V[it] @ w); al.append(a)
                w -= a*V[it]
                if be:
                    w -= be[-1]*V[it-1]
                w -= (V[:k] @ w) @ V[:k]
                b = float(np.linalg.norm(w))
                ev, Sv = np.linalg.eigh(np.diag(al) + np.diag(be, 1) + np.diag(be, -1)); E = float(ev[0]); y = Sv[:, 0]
                if b*abs(y[-1]) < tol*max(1.0, abs(E)) or b < 1e-13 or k == n or k == m:
                    break
                be.append(b); V[k] = w/b; k += 1
            x = y[:k] @ V[:k]
        self.M[r] = x/np.linalg.norm(x)
        self.stats['solves'] += 1; self.stats['t_products'] += time.perf_counter()-t0
        return E

    # ---- moves with a sketched subspace expansion
    def _sketch(self, D, W, room, alpha, grow):
        if alpha <= 0:
            return np.zeros_like(D)
        k = np.maximum(4, D) if grow else np.maximum(2, np.ceil(self.sketch*D).astype(np.int64))
        return np.minimum(k, np.maximum(room, 0)).astype(np.int32)     # also where no coupling term reaches (W = 0): random columns

    @staticmethod
    def _keep(svals, Dmax, cutoff):
        allS = np.sort(np.concatenate([s for s in svals.values()] or [np.zeros(1)]))[::-1]
        thr = max(allS[Dmax] if len(allS) > Dmax else 0.0, cutoff*allS[0])
        return {q: int(np.sum(s > thr)) for q, s in svals.items()}

    def move_right(self, r, Dmax, alpha, cutoff=1e-12):
        p = self.plan[r]; lib = self.lib; md = self.model; t0 = time.perf_counter(); U = np.empty(p.size); lib.m2u(p.ref, _p(self.M[r]), _p(U))
        kv = self._sketch(p.DR, p.WR, p.R-p.DR, alpha, int(p.DR.sum()) < Dmax)
        eoff = _off(p.R.astype(np.int64)*kv); ooff = _off(p.WR.astype(np.int64)*kv)
        Om = self.rng.standard_normal(max(1, int(ooff[-1]))); E = np.zeros(max(1, int(eoff[-1])))
        if kv.any():
            lib.sr_apply(p.ref, _p(Om), _p(ooff), _p(kv), _p(U), _p(E), _p(eoff))
        res = {}
        for j in np.nonzero((p.R > 0) & (p.DR+kv > 0))[0]:
            A = U[p.Uoff[j]:p.Uoff[j+1]].reshape(p.R[j], p.DR[j])
            if kv[j]:
                B = E[eoff[j]:eoff[j+1]].reshape(p.R[j], kv[j])/math.sqrt(kv[j]) + (self.random/math.sqrt(p.R[j]))*self.rng.standard_normal((p.R[j], kv[j]))
                A = np.concatenate([A, alpha*B], axis=1)
            res[j] = svd(A, full_matrices=False)
        keep = self._keep({j: s for j, (_, s, _) in res.items()}, Dmax, cutoff)
        pn = self.plan[r+1]; Mn = self.M[r+1]; old = p.DR.copy(); new = np.zeros_like(old)
        for j, k in keep.items():
            new[j] = k
        self.bond[r+1].dims[:] = new; p2 = self._plan(r, self.bond[r], self.bond[r+1]); pn2 = self._plan(r+1, self.bond[r+1], self.bond[r+2])
        U2 = np.zeros(p2.size); Mn2 = np.zeros(pn2.size); kept = 0.0
        for j, (Us, s, Vh) in res.items():
            k = new[j]
            if not k:
                continue
            U2[p2.Uoff[j]:p2.Uoff[j+1]] = Us[:, :k].reshape(-1)
            if old[j] and pn.C[j]:
                Cm = s[:k, None]*Vh[:k, :old[j]]; kept += float(np.sum(Cm*Cm))
                Mn2[pn2.Moff[j]:pn2.Moff[j+1]] = (Cm @ Mn[pn.Moff[j]:pn.Moff[j+1]].reshape(old[j], pn.C[j])).reshape(-1)
        self.stats['truncation'] += max(0.0, 1.0-kept); self.stats['t_svd'] += time.perf_counter()-t0
        M2 = np.zeros(p2.size); lib.u2m(p2.ref, _p(U2), _p(M2), 0)
        self.plan[r] = p2; self.M[r] = M2; self.plan[r+1] = pn2; self.M[r+1] = Mn2/np.linalg.norm(Mn2)
        t0 = time.perf_counter(); self._grow_left(r); self.stats['t_env'] += time.perf_counter()-t0

    def move_left(self, r, Dmax, alpha, cutoff=1e-12):
        p = self.plan[r]; lib = self.lib; md = self.model; t0 = time.perf_counter(); M = self.M[r]
        kv = self._sketch(p.DL, p.WL, p.C-p.DL, alpha, int(p.DL.sum()) < Dmax)
        eoff = _off(kv.astype(np.int64)*p.C); ooff = _off(kv.astype(np.int64)*p.WL)
        Om = self.rng.standard_normal(max(1, int(ooff[-1]))); E = np.zeros(max(1, int(eoff[-1])))
        if kv.any():
            lib.sl_apply(p.ref, _p(Om), _p(ooff), _p(kv), _p(M), _p(E), _p(eoff))
        res = {}
        for i in np.nonzero((p.C > 0) & (p.DL+kv > 0))[0]:
            A = M[p.Moff[i]:p.Moff[i+1]].reshape(p.DL[i], p.C[i])
            if kv[i]:
                B = E[eoff[i]:eoff[i+1]].reshape(kv[i], p.C[i])/math.sqrt(kv[i]) + (self.random/math.sqrt(p.C[i]))*self.rng.standard_normal((kv[i], p.C[i]))
                A = np.concatenate([A, alpha*B], axis=0)
            res[i] = svd(A, full_matrices=False)
        keep = self._keep({i: s for i, (_, s, _) in res.items()}, Dmax, cutoff)
        pp = self.plan[r-1]; Up = np.empty(pp.size); lib.m2u(pp.ref, _p(self.M[r-1]), _p(Up)); old = p.DL.copy(); new = np.zeros_like(old)
        for i, k in keep.items():
            new[i] = k
        self.bond[r].dims[:] = new; p2 = self._plan(r, self.bond[r], self.bond[r+1]); pp2 = self._plan(r-1, self.bond[r-1], self.bond[r])
        M2 = np.zeros(p2.size); Up2 = np.zeros(pp2.size); kept = 0.0
        for i, (Us, s, Vh) in res.items():
            k = new[i]
            if not k:
                continue
            M2[p2.Moff[i]:p2.Moff[i+1]] = Vh[:k].reshape(-1)
            if old[i] and pp.R[i]:
                Cm = Us[:old[i], :k]*s[:k]; kept += float(np.sum(Cm*Cm))
                Up2[pp2.Uoff[i]:pp2.Uoff[i+1]] = (Up[pp.Uoff[i]:pp.Uoff[i+1]].reshape(pp.R[i], old[i]) @ Cm).reshape(-1)
        self.stats['truncation'] += max(0.0, 1.0-kept); self.stats['t_svd'] += time.perf_counter()-t0
        Mp2 = np.zeros(pp2.size); lib.u2m(pp2.ref, _p(Up2), _p(Mp2), 0)
        self.plan[r] = p2; self.M[r] = M2; self.plan[r-1] = pp2; self.M[r-1] = Mp2/np.linalg.norm(Mp2)
        t0 = time.perf_counter(); self._grow_right(r); self.stats['t_env'] += time.perf_counter()-t0

    @_one_thread_method
    def sweep(self, Dmax, alpha, tol=1e-6, noise=0.0):
        self.stats['truncation'] = 0.0; E = None; self.noise = noise   # random start: only in the warm-up sweeps at small bonds
        for r in range(self.n-1):
            E = self.solve(r, tol); self.move_right(r, Dmax, alpha)
        for r in range(self.n-1, 0, -1):
            E = self.solve(r, tol); self.move_left(r, Dmax, alpha)
        self.noise = 0.0; E = self.solve(0, tol); self.stats['energies'].append(E)
        return E

    def bond_sizes(self):
        return [int(b.dims.sum()) for b in self.bond]


ALPHAS = [1e-2, 1e-2, 1e-3, 1e-3, 1e-4, 1e-5, 1e-6, 0.0, 0.0]


def ground_state(model, D, nup=None, K=0, sweeps=None, alphas=None, tol=3e-5, seed=0, log=None, contraction='baseline', vector_ops='numpy'):
    """Lowest state with nup up spins and momentum 2 pi K / c.  ``contraction='cached'``
    reuses bounded shape plans; ``'planned'`` also specializes sparse slab assembly.
    Both are opt-in; the default ``'baseline'`` keeps the original contraction path.
    ``vector_ops='streamed'`` avoids large temporary products in Krylov updates,
    retaining FP64 precision, projection order, dot/norm operations, and solver tolerances."""
    nup = model.lat.N//2 if nup is None else nup
    eng = DMRG(model, nup, K, seed=seed, contraction=contraction, vector_ops=vector_ops); c = (ctypes.c_double*2)(); eng.lib.counts(c, 1)
    alphas = list(alphas or ALPHAS); alphas = alphas[:sweeps] if sweeps and sweeps <= len(alphas) else alphas + [0.0]*((sweeps or 0)-len(alphas))
    t0 = time.perf_counter(); E = None
    for Dw in (max(min(D, 64), D//4), max(min(D, 64), D//2)):          # two warm-up sweeps at small bonds, with a random start
        eng.sweep(Dw, 1e-2, tol, noise=1e-2); eng.stats['energies'].pop()
    for sw, al in enumerate(alphas):
        p0 = eng.stats['products']; E = eng.sweep(D, al, tol if al > 0 else tol/30)   # the closing sweeps without expansion: tighter
        if log:
            eng.lib.counts(c, 0)
            log(f'  sweep {sw+1} (expansion {al:.0e}): E = {E:.10f} | largest bond {max(eng.bond_sizes())} | products {eng.stats["products"]-p0} | '
                f'discarded {eng.stats["truncation"]:.1e} | {time.perf_counter()-t0:.1f} s (products {eng.stats["t_products"]:.1f}, '
                f'SVD {eng.stats["t_svd"]:.1f}, environments {eng.stats["t_env"]:.1f}) | multiply-adds so far: dense {c[0]:.2e}, slabs {c[1]:.2e}')
    eng.lib.counts(c, 0)
    info = dict(time=time.perf_counter()-t0, compile=eng.compile_time, products=eng.stats['products'], bonds=eng.bond_sizes(),
                dense_multiply_adds=c[0], slab_multiply_adds=c[1], energies=eng.stats['energies'], discarded=eng.stats['truncation'],
                t_products=eng.stats['t_products'], t_svd=eng.stats['t_svd'], t_env=eng.stats['t_env'])
    if eng._contract_planner:
        info['contraction_plan'] = eng._contract_planner.stats()
    return E, eng, info


def magnetisation(model, D, sweeps=None, tol=3e-5, seed=0, log=None, sz2=None, contraction='baseline', vector_ops='numpy'):
    """Lowest level of every S_z >= 0 sector, in every momentum sector K = 0 .. c/2 (K and -K have the same levels).
    Returns rows (2 S_z, {K: E}); the field at which the magnetisation steps from S_z to S_z + 1 is E(S_z+1) - E(S_z)."""
    N = model.lat.N; c = model.mod; rows = []
    for tz in (sz2 if sz2 is not None else range(N % 2, N+1, 2)):
        nup = (N+tz)//2; lev = {}
        for K in range(c//2+1):
            try:
                lev[K] = ground_state(model, D, nup=nup, K=K, sweeps=sweeps, tol=tol, seed=seed, contraction=contraction, vector_ops=vector_ops)[0]
            except AssertionError as e:                                 # a sector that does not exist (e.g. full polarisation, K != 0)
                if 'does not exist' not in str(e):
                    raise
        rows.append((tz, lev))
        if log:
            log(f'  2 S_z = {tz}: ' + ', '.join(f'K={K}: {e:.8f}' for K, e in lev.items()))
    return rows


def lattice_from_spec(kv, cp):
    cell = kv.get('cell', 'square'); Lx, Ly = int(kv['Lx']), int(kv['Ly'])
    if cell == 'square':
        return square_cylinder(Lx, Ly, cp.get('J1', 1.0), cp.get('J2', 0.0))
    assert cell == 'kagome', 'lattice cylinder: cell=square | kagome'
    return kagome_cylinder(Lx, Ly, cp.get('J1', 1.0), tail=kv.get('ends', 'ring') == 'cell', J2=cp.get('J2', 0.0))


def run_spec(spec):
    """Entry from edc.cli.py: `lattice cylinder` with `solve method=dmrg`."""
    kind, kv = spec['lattice']; assert kind == 'cylinder', 'method=dmrg: lattice cylinder [cell=kagome] Lx= Ly='
    cp = spec['couplings']; sec, sol = spec['sector'], spec['solve']
    assert set(cp) <= {'J1', 'J2', 'Delta'}, 'dmrg on a cylinder: couplings J1, J2 (square), Delta'
    lat = lattice_from_spec(kv, cp); momentum = sol.get('labels', 'sz,k') != 'sz'
    if sec.get('Sz') == 'all':                                        # the whole magnetisation curve, every momentum
        model = Model(lat, Delta=cp.get('Delta', 1.0), momentum=True); D = int(sol.get('D', 256)); t0 = time.perf_counter()
        rows = magnetisation(model, D, sweeps=int(sol['sweeps']) if 'sweeps' in sol else None, tol=float(sol.get('tol', 3e-5)),
                             contraction=sol.get('contraction', 'baseline'), vector_ops=sol.get('vector_ops', 'numpy'))
        low = [min(lev.values()) for tz, lev in rows]
        return dict(lattice=lat.name, N=lat.N, model='heisenberg' if model.Delta == 1 else 'xxz', method='dmrg', D=D,
                    Sz=[tz/2 for tz, lev in rows], energy=low, momentum_of_lowest=[min(lev, key=lev.get) for tz, lev in rows],
                    levels_by_momentum=[{str(K): e for K, e in lev.items()} for tz, lev in rows],
                    step_fields=[low[i+1]-low[i] for i in range(len(low)-1)], seconds=round(time.perf_counter()-t0, 1))
    twosz = Fraction(sec.get('Sz', '0'))*2; nup2 = lat.N + twosz; assert nup2.denominator == 1 and nup2 % 2 == 0, f'Sz does not fit {lat.N} spins'
    kf = Fraction(sec.get('k', '0')); K = kf*lat.c/2; assert K.denominator == 1, f'k = 2 K / Ly in units of pi, K integer (Ly = {lat.c})'
    model = Model(lat, Delta=cp.get('Delta', 1.0), momentum=momentum); D = int(sol.get('D', 256))
    E, eng, info = ground_state(model, D, nup=int(nup2)//2, K=int(K), sweeps=int(sol['sweeps']) if 'sweeps' in sol else None,
                                tol=float(sol.get('tol', 3e-5)), seed=int(sol.get('seed', 0)), contraction=sol.get('contraction', 'baseline'),
                                vector_ops=sol.get('vector_ops', 'numpy'))
    return dict(lattice=lat.name, N=lat.N, model='heisenberg' if model.Delta == 1 else 'xxz', method='dmrg', layers=model.n,
                labels='sz,k' if momentum else 'sz', D=D, Sz=float(twosz/2), k=float(kf), energy=E, energies_by_sweep=info['energies'],
                bond_sizes=info['bonds'], products=info['products'], discarded_weight=info['discarded'], seconds=round(info['time'], 3),
                compile_seconds=round(info['compile'], 3), dense_multiply_adds=info['dense_multiply_adds'], slab_multiply_adds=info['slab_multiply_adds'])


if __name__ == '__main__':
    args = [a for a in sys.argv[1:] if a != '-v']                      # [kagome] Lx Ly D1,D2,... [K] [J2 | Delta for kagome] [nup]
    kag = args[0] == 'kagome'; args = args[1:] if kag else args
    Lx, Ly = int(args[0]), int(args[1]); Ds = [int(v) for v in args[2].split(',')]
    K = int(args[3]) if len(args) > 3 else 0; x = float(args[4]) if len(args) > 4 else (1.0 if kag else 0.0); nup = int(args[5]) if len(args) > 5 else None
    model = Model(kagome_cylinder(Lx, Ly), Delta=x) if kag else Model(square_cylinder(Lx, Ly, J2=x))
    for D in Ds:
        E, eng, info = ground_state(model, D, nup=nup, K=K, log=print if '-v' in sys.argv else None)
        print(f'{model.lat.name}, N = {model.lat.N}, K = {K}, D = {D}: E = {E:.10f} | {info["time"]:.1f} s (compile {info["compile"]:.1f} s) | products '
              f'{info["products"]} | bonds {info["bonds"]} | multiply-adds: dense {info["dense_multiply_adds"]:.2e}, slabs {info["slab_multiply_adds"]:.2e}', flush=True)
