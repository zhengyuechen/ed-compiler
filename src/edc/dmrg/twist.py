#!/usr/bin/env python3
"""Spin flux theta through the cylinder (twisted boundary condition) for the layer engine.

Seam gauge: the bonds that cross a cut along the cylinder axis carry exp(+-i theta) on S^+S^-; at theta = pi this is a
real Hamiltonian with the XY sign flipped on the seam, symmetric under the magnetic translation T' = G T (G = (-1)^{number
of up spins in the strip 0 <= y < 1}), with T'^c = (-1)^{N_up}: magnetic momenta q in Z_2c with q = N_up mod 2.
Uniform gauge (used here): U = exp(i theta sum_j y_j S^z_j / c) moves the seam phase onto every bond,
    H(theta) = sum J [ Delta S^z_a S^z_b + (exp(i phi_ab) S^+_a S^-_b + h.c.)/2 ],   phi_ab = theta * short(y_a - y_b) / c,
which commutes with the plain translation T (labels K in Z_c as before) and with reflection x complex conjugation, so the
engine's real (m, K) layer basis, its kernels and the GPU code are unchanged; only the layer Hamiltonians and the bond
terms carry the phases.  The magnetic momentum of a uniform-gauge state (M = N_up - N/2, label K) is checked against the
seam-gauge matrix in twist_check.py.

    TwistModel(lat, theta)       like edc.dmrg.layer.Model (nearest-neighbour bonds; no couplings two layers apart)"""
import math
from fractions import Fraction
import numpy as np
import scipy.sparse as sp
import edc.dmrg.layer as ed


def _short(d, c):
    d = Fraction(d) % c
    return d - c if d > Fraction(c, 2) else d


class TwistSiteKind(ed.SiteKind):
    def __init__(self, ys, c, Tp, Pp, intra, Delta, mod, theta):
        super().__init__(ys, c, Tp, Pp, [], Delta, mod)                # the basis depends only on T and P; the twisted H below
        self.ys = [Fraction(y) for y in ys]; self.theta = theta
        H = sp.csr_matrix((self.S, self.S), dtype=complex)
        for a, b, J in intra:
            ph = np.exp(1j*theta*float(_short(self.ys[a] - self.ys[b], c))/c)
            H = H + J*(Delta*self.sz[a] @ self.sz[b] + 0.5*(ph*(self.sp[a] @ self.sm_[b]) + np.conj(ph)*(self.sm_[a] @ self.sp[b])))
        o, i, v = self.transform(H, 0, 0)
        assert len(v) == 0 or np.abs(v.imag).max() < 1e-9, 'twisted layer Hamiltonian not real in the reflection-invariant basis'
        self.H = (o, i, v.real.copy())


class TwistBondKind:
    """edc.dmrg.layer.BondKind with the phase exp(+-i phi_ab) on the S^+S^- terms of every bond (a left, b right)."""
    def __init__(self, KL, KR, inter, c, Delta, mod, theta):
        subsL, subsR = sorted(set(KL.sub)), sorted(set(KR.sub)); right = len(subsR) <= len(subsL)
        K0 = KR if right else KL; groups = []; seen = set()
        for sb in (subsR if right else subsL):
            if sb not in seen:
                seen |= {sb, K0.psub[sb]}; groups.append((sb,) if K0.psub[sb] == sb else (sb, K0.psub[sb]))
        phase = lambda a, b, sgn: np.exp(1j*sgn*theta*float(_short(KL.ys[a] - KR.ys[b], c))/c)
        self.cf = []; self.dm = []; self.dk = []; self.X = []; self.Y = []
        for comp, cbar, cf, dm, sgn in (('z', 'z', Delta, 0, 0), ('+', '-', 0.5, 1, 1), ('-', '+', 0.5, -1, -1)):
            if cf == 0:
                continue
            for q in range(c):
                pair = {}
                for sub in (subsR if right else subsL):
                    X = sp.csr_matrix((KL.S, KL.S), dtype=complex); Y = sp.csr_matrix((KR.S, KR.S), dtype=complex)
                    if right:
                        for b in range(KR.n):
                            if KR.sub[b] != sub:
                                continue
                            f = np.exp(2j*np.pi*q*KR.cell[b]/c)/math.sqrt(c); Y = Y + np.conj(f)*KR.op(cbar, b)
                            for a, b2, J in inter:
                                if b2 == b:
                                    X = X + (f*J*phase(a, b, sgn))*KL.op(comp, a)
                    else:
                        for a in range(KL.n):
                            if KL.sub[a] != sub:
                                continue
                            f = np.exp(2j*np.pi*q*KL.cell[a]/c)/math.sqrt(c); X = X + f*KL.op(comp, a)
                            for a2, b, J in inter:
                                if a2 == a:
                                    Y = Y + (np.conj(f)*J*phase(a, b, sgn))*KR.op(cbar, b)
                    pair[sub] = (X, Y)
                combos = []
                for g in groups:
                    combos += [pair[g[0]]] if len(g) == 1 else [((pair[g[0]][0] + sg*pair[g[1]][0])/math.sqrt(2), (pair[g[0]][1] + sg*pair[g[1]][1])/math.sqrt(2))
                                                                for sg in (1, -1)]
                for X, Y in combos:
                    xo, xi, xv = KL.transform(X, dm, q); yo, yi, yv = KR.transform(Y, -dm, -q)
                    if len(xv) == 0 or len(yv) == 0:
                        continue
                    xr, px = ed._realify(xv); yr, py = ed._realify(yv); f = cf*px*py
                    assert abs(f.imag) < 1e-9, 'twisted coupling not real'
                    self.cf.append(float(f.real)); self.dm.append(dm); self.dk.append(q % mod); self.X.append((xo, xi, xr)); self.Y.append((yo, yi, yr))
        self.NT = len(self.cf); self.dm = np.array(self.dm, dtype=np.int64); self.dk = np.array(self.dk, dtype=np.int64)


class TwistModel(ed.Model):
    def __init__(self, lat, theta, Delta=1.0, momentum=True):
        assert not any(lat.far), 'couplings two layers apart: not in the twisted model'
        self.lat = lat; self.c = c = lat.c; self.mod = c if momentum else 1; self.Delta = Delta; self.n = len(lat.layers); self.theta = theta
        self.kinds = []; self.bkinds = []; self.site_kind = []; self.bond_kind = []; sk = {}; bk = {}
        for l, ys in enumerate(lat.layers):
            key = (tuple(ys), tuple(sorted(lat.intra[l])))
            if key not in sk:
                sk[key] = len(self.kinds); self.kinds.append(TwistSiteKind(ys, c, lat.T[l], lat.P[l], lat.intra[l], Delta, self.mod, theta))
            self.site_kind.append(sk[key])
        for l in range(self.n-1):
            key = (self.site_kind[l], self.site_kind[l+1], tuple(sorted(lat.inter[l])))
            if key not in bk:
                bk[key] = len(self.bkinds); self.bkinds.append(TwistBondKind(self.kinds[key[0]], self.kinds[key[1]], lat.inter[l], c, Delta, self.mod, theta))
            self.bond_kind.append(bk[key])
        self.fkinds = []; self.far_kind = [-1]*max(0, self.n-2)
        self.lstacks = []; self.rstacks = []; self.site_ls = []; self.site_rs = []; ls = {}; rs = {}
        for r in range(self.n):
            nb = self.bond_kind[r-1] if r > 0 else -1; fb = -1
            self.site_ls.append(self._stack(ls, self.lstacks, (self.site_kind[r], nb, fb), 'Y', far_scale=False))
            nb = self.bond_kind[r] if r < self.n-1 else -1
            self.site_rs.append(self._stack(rs, self.rstacks, (self.site_kind[r], nb, fb), 'X', far_scale=True))


def seam_hamiltonian(lat, nup, theta):
    """Seam-gauge Hamiltonian on the N_up sector (sparse, complex in general, real at theta = 0, pi) with the product
    basis codes; the cut is at y = 0: a bond whose actual difference y_a - y_b differs from the short one wraps."""
    import itertools
    N = lat.N; ys = [Fraction(y) for ys_ in lat.layers for y in ys_]; c = lat.c
    st = np.array(sorted(sum(1 << b for b in cb) for cb in itertools.combinations(range(N), nup)), dtype=np.int64); n = len(st)
    diag = np.zeros(n); rows, cols, vals = [], [], []
    for i, j, J in lat.global_bonds():
        d = ys[i] - ys[j]; wrap = (d != _short(d, c))
        ph = np.exp(1j*theta) if (wrap and d < 0) else (np.exp(-1j*theta) if wrap else 1.0)   # actual vs short: carries the full twist
        bi, bj = (st >> i) & 1, (st >> j) & 1; diag += J*np.where(bi == bj, 0.25, -0.25)
        for src, val in ((np.nonzero((bi == 0) & (bj == 1))[0], 0.5*J*ph), (np.nonzero((bi == 1) & (bj == 0))[0], 0.5*J*np.conj(ph))):   # S^+_i S^-_j, S^-_i S^+_j
            rows.append(np.searchsorted(st, st[src] ^ ((1 << i) | (1 << j)))); cols.append(src); vals.append(np.full(len(src), val, dtype=complex))
    H = sp.csr_matrix((np.concatenate(vals), (np.concatenate(rows), np.concatenate(cols))), shape=(n, n)) + sp.diags(diag)
    return H, st
