#!/usr/bin/env python3
"""SU(2) x momentum exact diagonalization of the kagome Heisenberg model, prototype.

The sites are split into the three sublattices ("parts", n = N/3 sites each); every translation maps each part onto
itself and every nearest-neighbour bond joins two different parts.  A part's states are total-spin multiplets
|S M alpha>, alpha diagonal in the part's momentum.  A state of total spin 0 is
    |Psi> = sum over (S1 a1, S2 a2, S3 a3)  X[S1 a1, S2 a2, S3 a3]  |S1 a1, S2 a2, S3 a3>,
    |S1 a1, S2 a2, S3 a3> = sum_M (S1 S2 S3; M1 M2 M3) |S1 M1 a1>_1 |S2 M2 a2>_2 |S3 M3 a3>_3      (a 3j-coupled singlet),
with total momentum K = k1 + k2 + k3.  The number of coefficients is the number of singlets / |T| (kagome 48: 8.1e10
for one momentum instead of 3.2e13 / 16 states with S_z = 0).

A bond s_i . s_j (i in part a, j in part b) is a scalar product of rank-1 tensors; by Wigner-Eckart its matrix
elements are (recoupling factor W) x <S_a a_a||s_i||S_a' a_a'> <S_b a_b||s_j||S_b' a_b'>, and the sum over the
bonds of the pair (a, b) is   sum_q c_ab(q) [A_q (x) A_-q],   A_q the reduced matrix of s at cell 0 between part
momenta k and k + q, c_ab(q) = sum over bonds J exp(i q.(r_i - r_j)).  So H . X is a sum of dense matrix products
on the three indices of the blocks of X.

Conventions: doubled spins (tS = 2S) everywhere; Edmonds' reduced matrix elements
<j m|T^k_q|j' m'> = (-1)^(j-m) (j k j'; -m q m') <j||T^k||j'>; spherical s_{+1} = -s^+/sqrt2, s_0 = s^z.
Momentum states: T_c |k> = w_k(c) |k>, w_k(c) = exp(i (k1 x_c + k2 y_c)) for the translation by cell c = (x_c, y_c).

This file is the correctness prototype (loops over blocks, numpy or cupy).  test_proto.py checks it against brute force.
"""
import functools, itertools, math, os, sys
import numpy as np
import scipy.linalg as sla
import scipy.sparse as sp
from fractions import Fraction

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', '..'))
import edc.lattice.clusters as L


_F = math.factorial


def _h(t2):
    """t2 / 2 for an even doubled quantity (an integer factorial argument)."""
    assert t2 % 2 == 0, t2
    return t2 // 2


def _delta(a, b, c):
    """Triangle coefficient (a+b-c)!(a-b+c)!(-a+b+c)!/(a+b+c+1)! for doubled a, b, c (exact)."""
    return Fraction(_F(_h(a + b - c)) * _F(_h(a - b + c)) * _F(_h(-a + b + c)), _F(_h(a + b + c) + 1))


@functools.lru_cache(maxsize=None)
def w3j(j1, j2, j3, m1, m2, m3):
    """Wigner 3j symbol with doubled arguments (Racah's formula, exact rational arithmetic until the final root)."""
    if m1 + m2 + m3 != 0 or not (abs(j1 - j2) <= j3 <= j1 + j2) or (j1 + j2 + j3) % 2:
        return 0.0
    if abs(m1) > j1 or abs(m2) > j2 or abs(m3) > j3 or (j1 - m1) % 2 or (j2 - m2) % 2 or (j3 - m3) % 2:
        return 0.0
    pre = _delta(j1, j2, j3) * _F(_h(j1 + m1)) * _F(_h(j1 - m1)) * _F(_h(j2 + m2)) * _F(_h(j2 - m2)) * _F(_h(j3 + m3)) * _F(_h(j3 - m3))
    tot = Fraction(0)
    for k in range(0, _h(j1 + j2 - j3) + 1):
        args = (_h(j3 - j2 + m1) + k, _h(j3 - j1 - m2) + k, _h(j1 + j2 - j3) - k, _h(j1 - m1) - k, _h(j2 + m2) - k)
        if min(args) < 0:
            continue
        den = _F(k)
        for x in args:
            den *= _F(x)
        tot += Fraction((-1) ** k, den)
    sign = -1 if _h(j1 - j2 - m3) % 2 else 1
    return sign * float(tot) * math.sqrt(pre)


@functools.lru_cache(maxsize=None)
def w6j(j1, j2, j3, j4, j5, j6):
    """Wigner 6j symbol {j1 j2 j3; j4 j5 j6} with doubled arguments (Racah's formula)."""
    for a, b, c in ((j1, j2, j3), (j1, j5, j6), (j4, j2, j6), (j4, j5, j3)):
        if not (abs(a - b) <= c <= a + b) or (a + b + c) % 2:
            return 0.0
    pre = _delta(j1, j2, j3) * _delta(j1, j5, j6) * _delta(j4, j2, j6) * _delta(j4, j5, j3)
    lo = max(_h(j1 + j2 + j3), _h(j1 + j5 + j6), _h(j4 + j2 + j6), _h(j4 + j5 + j3))
    hi = min(_h(j1 + j2 + j4 + j5), _h(j2 + j3 + j5 + j6), _h(j3 + j1 + j6 + j4))
    tot = Fraction(0)
    for t in range(lo, hi + 1):
        den = (_F(t - _h(j1 + j2 + j3)) * _F(t - _h(j1 + j5 + j6)) * _F(t - _h(j4 + j2 + j6)) * _F(t - _h(j4 + j5 + j3))
               * _F(_h(j1 + j2 + j4 + j5) - t) * _F(_h(j2 + j3 + j5 + j6) - t) * _F(_h(j3 + j1 + j6 + j4) - t))
        tot += Fraction((-1) ** t * _F(t + 1), den)
    return float(tot) * math.sqrt(pre)


def sgn(t2):
    """(-1)^(t2/2) for an even doubled exponent t2."""
    assert t2 % 2 == 0, t2
    return -1.0 if (t2 // 2) % 2 else 1.0


def triangle(a, b, c):
    return abs(a - b) <= c <= a + b and (a + b + c) % 2 == 0


@functools.lru_cache(maxsize=None)
def cg(j1, m1, j2, m2, J, M):
    """<j1 m1 j2 m2 | J M> (doubled arguments)."""
    return sgn(j1 - j2 + M) * math.sqrt(J + 1) * w3j(j1, j2, J, m1, m2, -M)


@functools.lru_cache(maxsize=None)
def coupled(t1, t2, t3, t12, tS):
    """|((S1 S2) S12, S3) S, M = S> as an array over (m1, m2, m3) (index i <-> m = -t + 2 i)."""
    v = np.zeros((t1 + 1, t2 + 1, t3 + 1))
    for i1, m1 in enumerate(range(-t1, t1 + 1, 2)):
        for i2, m2 in enumerate(range(-t2, t2 + 1, 2)):
            m12 = m1 + m2
            if abs(m12) > t12:
                continue
            c1 = cg(t1, m1, t2, m2, t12, m12)
            m3 = tS - m12
            if abs(m3) > t3 or c1 == 0:
                continue
            v[i1, i2, (m3 + t3) // 2] += c1 * cg(t12, m12, t3, m3, tS, tS)
    return v


@functools.lru_cache(maxsize=None)
def unit_tensor(tS, tSp, q2):
    """Component q = q2/2 of a rank-1 tensor with unit reduced element <S||T||S'> = 1 (Edmonds), a (tS+1) x (tSp+1) matrix."""
    M = np.zeros((tS + 1, tSp + 1))
    for i, m in enumerate(range(-tS, tS + 1, 2)):
        for j, mp in enumerate(range(-tSp, tSp + 1, 2)):
            M[i, j] = sgn(tS - m) * w3j(tS, 2, tSp, -m, q2, mp)
    return M


@functools.lru_cache(maxsize=None)
def wcoup(pair, out, inn, tS):
    """<out| T(a).U(b) |inn> for unit reduced tensors, out/inn = (t1, t2, t3, t12) coupled to total spin tS/2."""
    a, b = pair
    c = 3 - a - b
    if out[c] != inn[c]:
        return 0.0
    vo, vi = coupled(*out, tS), coupled(*inn, tS)
    tot = 0.0
    for q2 in (-2, 0, 2):
        x = np.moveaxis(np.tensordot(unit_tensor(out[a], inn[a], q2), vi, axes=([1], [a])), 0, a)
        x = np.moveaxis(np.tensordot(unit_tensor(out[b], inn[b], -q2), x, axes=([1], [b])), 0, b)
        tot += sgn(q2) * float(np.sum(vo * x))
    return tot


def couplings(t1, t2, t3, tS):
    """Intermediate spins t12 of ((S1 S2) S12, S3) S."""
    return [t12 for t12 in range(abs(t1 - t2), t1 + t2 + 1, 2) if triangle(t12, t3, tS)]


class Part:
    """Multiplets of one part: n sites (cells), translation group acting regularly.
    cells: list of (x, y) lattice coordinates of the cells; red(x, y) -> cell index; ks: momenta (k1, k2)."""

    def __init__(self, cells, red, ks, real=True):
        self.n = n = len(cells)
        self.real = real
        self.cells, self.ks = cells, list(ks)
        # translation by cell c as a permutation of the cells, and its characters
        self.perm = np.array([[red(cells[x][0] + cells[c][0], cells[x][1] + cells[c][1]) for x in range(n)] for c in range(n)])
        self.w = np.array([[np.exp(1j * (k[0] * cells[c][0] + k[1] * cells[c][1])) for c in range(n)] for k in self.ks])
        self.nk = len(self.ks)
        # momentum addition table: w_{k+q} = w_k w_q
        self.add = np.zeros((self.nk, self.nk), int)
        for a in range(self.nk):
            for b in range(self.nk):
                prod = self.w[a] * self.w[b]
                self.add[a, b] = int(np.argmin([np.abs(prod - self.w[c]).max() for c in range(self.nk)]))
                assert np.abs(prod - self.w[self.add[a, b]]).max() < 1e-9
        self.zero = int(np.argmin([np.abs(self.w[c] - 1).max() for c in range(self.nk)]))
        self.inv = np.array([red(-cells[x][0], -cells[x][1]) for x in range(n)])     # cell inversion x -> -x (fixes cell 0)
        self.neg = np.array([int(np.where(self.add[a] == self.zero)[0][0]) for a in range(self.nk)])
        self.sectors = {}
        for u in range(n + 1):
            conf = np.array(sorted(m for m in range(1 << n) if bin(m).count('1') == u), dtype=np.int64) if n <= 22 else None
            self.sectors[u] = (conf, {int(m): i for i, m in enumerate(conf)})
        self.tS = list(range(n % 2, n + 1, 2))
        self.V, self.kslice, self.m = {}, {}, {}
        for tS in self.tS:
            self._highest_weights(tS)

    # ------------------------------------------------------------------ sectors and operators
    def _translate(self, conf, c):
        out = np.zeros_like(conf)
        for x in range(self.n):
            out |= ((conf >> x) & 1) << int(self.perm[c][x])
        return out

    def _momentum_basis(self, u, k):
        """Orthonormal momentum-k states of the sector with u up spins (columns of a sparse D x d matrix)."""
        conf, idx = self.sectors[u]
        D = len(conf)
        img = np.array([[idx[int(v)] for v in self._translate(conf, c)] for c in range(self.n)])     # n x D
        rep = img.min(axis=0)
        reps = np.where(rep == np.arange(D))[0]
        rows, cols, vals = [], [], []
        for j, r in enumerate(reps):
            for c in range(self.n):
                rows.append(img[c, r]); cols.append(j); vals.append(np.conj(self.w[k, c]))
        B = sp.csc_matrix((vals, (rows, cols)), shape=(D, len(reps)), dtype=complex)
        B.sum_duplicates()
        nrm = np.sqrt(np.asarray(abs(B.multiply(B.conj())).sum(axis=0)).ravel())
        keep = np.where(nrm > 1e-9)[0]
        return (B[:, keep] @ sp.diags(1 / nrm[keep])).tocsc()

    def splus(self, u):
        """Total S^+ from the sector with u up spins to u + 1 (sparse)."""
        conf, _ = self.sectors[u]; _, idx1 = self.sectors[u + 1]
        rows, cols = [], []
        for i, m in enumerate(conf):
            for x in range(self.n):
                if not (m >> x) & 1:
                    rows.append(idx1[int(m | (1 << x))]); cols.append(i)
        return sp.csr_matrix((np.ones(len(rows)), (rows, cols)), shape=(len(self.sectors[u + 1][0]), len(conf)))

    def site_ops(self, u, x=0):
        """s^z of cell x on the sector u (diagonal) and s^+ of cell x from u to u + 1."""
        conf, _ = self.sectors[u]
        sz = np.where((conf >> x) & 1, 0.5, -0.5)
        sp_ = None
        if u < self.n:
            _, idx1 = self.sectors[u + 1]
            rows, cols = [], []
            for i, m in enumerate(conf):
                if not (m >> x) & 1:
                    rows.append(idx1[int(m | (1 << x))]); cols.append(i)
            sp_ = sp.csr_matrix((np.ones(len(rows)), (rows, cols)), shape=(len(self.sectors[u + 1][0]), len(conf)))
        return sz, sp_

    def _highest_weights(self, tS):
        """Columns: orthonormal states with S = M = tS/2, grouped by momentum."""
        u = (self.n + tS) // 2
        cols, sl, o = [], {}, 0
        Sp = self.splus(u) if u < self.n else None
        for k in range(self.nk):
            B = self._momentum_basis(u, k)
            if B.shape[1] == 0:
                sl[k] = slice(o, o); continue
            if Sp is None:
                N = np.eye(B.shape[1])
            else:
                B1 = self._momentum_basis(u + 1, k)
                M = (B1.conj().T @ (Sp @ B)).toarray() if B1.shape[1] else np.zeros((0, B.shape[1]))
                N = sla.null_space(M, rcond=1e-10) if M.shape[0] else np.eye(B.shape[1])
            V = np.asarray(B @ N)
            if self.real:
                V = self._theta_adapt(V, u)
            V = self._canonical(V, u, k, tS)
            cols.append(V); sl[k] = slice(o, o + V.shape[1]); o += V.shape[1]
        self.V[tS] = np.hstack(cols) if cols else np.zeros((len(self.sectors[u][0]), 0))
        self.kslice[tS] = sl
        self.m[tS] = o

    def _canonical(self, V, u, k, tS):
        """The orthonormal basis of span(V) fixed by the subspace alone: V polar(V^+ R) with R a fixed (seeded, Theta-
        symmetric) set of probe vectors.  Any rotation V -> V O gives the same result, so the basis no longer depends on
        how null_space / eigh rotated a degenerate subspace (BLAS threading, CPU type); vectors saved by one engine are
        valid in another.  Theta-symmetric R keeps the basis Theta-invariant (real reduced matrices)."""
        m = V.shape[1]
        if m == 0:
            return V
        conf, idx = self.sectors[u]
        rng = np.random.default_rng([self.n, u, k, tS, 7])
        R = rng.standard_normal((len(conf), m))
        if self.real:
            # Theta-invariant probes: s + i t with s inversion-symmetric and t antisymmetric (both real); a Theta-invariant
            # subspace can hold directions i t (zero overlap with every real symmetric probe), so both kinds are needed
            img = np.array([idx[int(v)] for v in self._invert(conf)])
            T = rng.standard_normal((len(conf), m))
            R = 0.5 * (R + R[img, :]) + 0.5j * (T - T[img, :])
        Cm = V.conj().T @ R
        if self.real:
            assert np.abs(Cm.imag).max() < 1e-9 * max(1.0, np.abs(Cm).max())
            Cm = Cm.real
        U, sv, Wh = np.linalg.svd(Cm)
        assert sv.min() > 1e-6 * sv.max(), 'probe vectors nearly orthogonal to the subspace'
        return V @ (U @ Wh)

    def _theta_adapt(self, V, u):
        """Orthonormal basis of span(V) with Theta w = w, Theta = complex conjugation x cell inversion.  Theta commutes with
        S^+, S^-, S^z and keeps every momentum, and Theta s_0 Theta = s_0, so reduced matrices of s_0 are real."""
        m = V.shape[1]
        if m == 0:
            return V
        conf, idx = self.sectors[u]
        img = np.array([idx[int(v)] for v in self._invert(conf)])
        M = V.conj().T @ self._theta(V, img)                 # Theta V = V M ; M symmetric unitary
        E = np.eye(m)
        C = np.hstack([E + M, 1j * (E - M)])                 # Theta-invariant coordinate vectors (real span = invariant space)
        G = (C.conj().T @ C).real
        lam, U = np.linalg.eigh(G)
        keep = np.argsort(lam)[::-1][:m]
        Cn = C @ U[:, keep] / np.sqrt(lam[keep])
        W = V @ Cn
        assert np.abs(W.conj().T @ W - E).max() < 1e-10
        assert np.abs(self._theta(W, img) - W).max() < 1e-10
        return W

    def _invert(self, conf):
        out = np.zeros_like(conf)
        for x in range(self.n):
            out |= ((conf >> x) & 1) << int(self.inv[x])
        return out

    @staticmethod
    def _theta(V, img):
        """(Theta V)[config] = conj(V[inverted config]) (the inversion is an involution)."""
        return np.conj(V[img, :])

    def reduced(self):
        """Reduced matrices <S a||s_0||S' a'> for |S - S'| <= 1 (dense, rows/cols grouped by momentum)."""
        A = {}
        for tS in self.tS:
            u = (self.n + tS) // 2
            sz, _ = self.site_ops(u)
            for tSp in (tS - 2, tS, tS + 2):
                if tSp not in self.m or self.m[tS] == 0 or self.m[tSp] == 0:
                    continue
                if tSp == tS:
                    c = w3j(tS, 2, tS, -tS, 0, tS)
                    if abs(c) < 1e-14:
                        continue
                    el = self.V[tS].conj().T @ (sz[:, None] * self.V[tS])
                elif tSp == tS + 2:                  # <S S| s_0 |S+1, S> with |S+1, S> = S^- |S+1, S+1> / sqrt(2(S+1))
                    c = w3j(tS, 2, tSp, -tS, 0, tS)
                    Sm = self.splus(u).T             # S^- from u + 1 to u
                    low = (Sm @ self.V[tSp]) / math.sqrt(tSp)
                    el = self.V[tS].conj().T @ (sz[:, None] * low)
                else:                                # <S S| s_{+1} |S-1, S-1>, s_{+1} = -s^+ / sqrt2
                    c = w3j(tS, 2, tSp, -tS, 2, tSp)
                    _, spo = self.site_ops(u - 1)
                    el = -(self.V[tS].conj().T @ (spo @ self.V[tSp])) / math.sqrt(2)
                A[tS, tSp] = el / c
        if self.real:
            worst = max(float(np.abs(v.imag).max()) if v.size else 0.0 for v in A.values())
            assert worst < 1e-10, worst
            A = {key: np.ascontiguousarray(v.real) for key, v in A.items()}
        self.A = A
        return A

    def lowered(self, tS):
        """All M components: dict tM -> (D_u(M) x m) array, by lowering the highest weights."""
        out = {tS: self.V[tS]}
        cur = self.V[tS]
        for tM in range(tS, -tS, -2):        # M -> M - 1: S^- |S M> = sqrt((S+M)(S-M+1)) |S, M-1>
            u = (self.n + tM) // 2
            Sm = self.splus(u - 1).T
            cur = (Sm @ cur) / math.sqrt((tS + tM) * (tS - tM + 2) / 4)
            out[tM - 2] = cur
        return out


class KagomeSU2:
    """Singlet sector of momentum K (index into part.ks) of the kagome Heisenberg model on a torus."""

    def __init__(self, A1, A2, K=None, J=1.0, xp=np, real=True, Stot=0, part=None, Apart=None, J2=0.0):
        """Apart: per-part reduced matrices (list of three dicts like Part.A) when the parts use different multiplet bases
        (su2ed_adapt); default: the shared basis of the Part for all three."""
        cl = L.LatticeCluster('kagome', A1, A2)
        self.cl, self.N, self.Nc = cl, cl.N, cl.Nc
        cells = [cl.cell_of[c] for c in range(cl.Nc)]
        ks = cl.momenta()
        self.part = P = part if part is not None else Part(cells, lambda x, y: cl.cells[cl.red(x, y)], ks, real=real)
        self.real = real
        # phases of the part momentum states: phi_a(k) = -k . delta_a (sublattice offset), so that with the Theta-real parts
        # every coefficient of the product is real (bonds between two sublattices come in +- pairs)
        self.phi = np.array([[-(k[0] * float(d[0]) + k[1] * float(d[1])) if real else 0.0 for k in P.ks] for d in cl.basis])
        if not hasattr(P, 'A'):
            P.reduced()
        self.Apart = list(Apart) if Apart is not None else [P.A, P.A, P.A]
        self.K = P.zero if K is None else K
        self.tS = int(round(2 * Stot))          # doubled total spin (Stot may be half-integer for odd N)
        self.xp = xp
        # bonds -> (pair, cell_i, cell_j); coefficient c_ab(q) = sum J w_q(c_i) conj(w_q(c_j))
        self.coef = {}
        self.J2 = J2
        for (i, j), (coupling, _) in cl.heisenberg(J, J2).bonds.items():
            si, ci = divmod(i, cl.Nc); sj, cj = divmod(j, cl.Nc)
            assert si != sj, 'a bond inside one sublattice'
            if si > sj:
                si, sj, ci, cj = sj, si, cj, ci
            c = self.coef.setdefault((si, sj), np.zeros(P.nk, complex))
            c += coupling * P.w[:, ci] * np.conj(P.w[:, cj])
        self._blocks()
        self.dtype = float if real else complex

    def cterm(self, pair, q, kap, kbp):
        """Coefficient of the bond pair (a, b) for the momentum transfer q from (ka', kb') (phases included)."""
        a, b = pair; P = self.part
        ka, kb = P.add[kap, q], P.add[kbp, P.neg[q]]
        v = self.coef[pair][q] * np.exp(-1j * (self.phi[a][ka] - self.phi[a][kap] + self.phi[b][kb] - self.phi[b][kbp]))
        if self.real:
            assert abs(v.imag) < 1e-10 * max(1.0, abs(v)), v
            return float(v.real)
        return v
    def _blocks(self):
        P = self.part
        self.blocks, self.index, o = [], {}, 0
        for t1, t2, t3 in itertools.product(P.tS, repeat=3):
          for t12 in couplings(t1, t2, t3, self.tS):
            for k1 in range(P.nk):
                for k2 in range(P.nk):
                    k3 = P.add[self.K, P.neg[P.add[k1, k2]]]
                    sh = tuple(P.kslice[t][k].stop - P.kslice[t][k].start for t, k in ((t1, k1), (t2, k2), (t3, k3)))
                    if min(sh) == 0:
                        continue
                    lab = ((t1, k1), (t2, k2), (t3, k3), t12)
                    self.index[lab] = len(self.blocks)
                    self.blocks.append((lab, sh, o)); o += sh[0] * sh[1] * sh[2]
        self.dim = o

    @staticmethod
    def W(pair, tS, tSp):
        """Matrix element factor of T(a).U(b) between 3j-coupled singlets with spins tS (out) and tSp (in)."""
        a, b = pair
        c = 3 - a - b
        assert tS[c] == tSp[c]

        def base(j1, j2, J, j1p, j2p):           # Edmonds 7.1.6, ((12) J) coupling, k = 1
            return sgn(j1p + j2 + J) * w6j(j1, j2, J, j2p, j1p, 2)

        def phase(t):                            # |3j(123)> = phase * |((ab) S_c, c) 0>
            if pair == (0, 1):
                return sgn(t[0] - t[1] + t[2])
            if pair == (0, 2):
                return sgn(t[0] + t[1] + t[2]) * sgn(t[0] - t[2] + t[1])
            return sgn(t[1] - t[2] + t[0])
        return phase(tS) * phase(tSp) * base(tS[a], tS[b], tS[c], tSp[a], tSp[b])

    def matvec(self, x):
        xp, P = self.xp, self.part
        y = xp.zeros_like(x)
        Ap = [{key: xp.asarray(v) for key, v in Aa.items()} for Aa in self.Apart]
        for (a, b) in ((0, 1), (0, 2), (1, 2)):
            c = 3 - a - b
            cq = self.coef.get((a, b))
            if cq is None:
                continue
            Ada, Adb = Ap[a], Ap[b]
            for lab, sh, o in self.blocks:
                X = x[o:o + sh[0] * sh[1] * sh[2]].reshape(sh + x.shape[1:])
                (tap, kap), (tbp, kbp) = lab[a], lab[b]
                for q in range(P.nk):
                    if abs(cq[q]) < 1e-14:
                        continue
                    ka, kb = P.add[kap, q], P.add[kbp, P.neg[q]]
                    for ta in (tap - 2, tap, tap + 2):
                        if (ta, tap) not in Ada:
                            continue
                        Aa = Ada[ta, tap][P.kslice[ta][ka], P.kslice[tap][kap]]
                        if Aa.size == 0:
                            continue
                        Y = xp.moveaxis(xp.tensordot(Aa, X, axes=([1], [a])), 0, a)
                        for tb in (tbp - 2, tbp, tbp + 2):
                            if (tb, tbp) not in Adb:
                                continue
                            tS = [0, 0, 0]; tS[a], tS[b], tS[c] = ta, tb, lab[c][0]
                            tSp = [0, 0, 0]; tSp[a], tSp[b], tSp[c] = tap, tbp, lab[c][0]
                            out = [None, None, None]; out[a] = (ta, ka); out[b] = (tb, kb); out[c] = lab[c]
                            Z = None
                            for t12 in couplings(*tS, self.tS):
                                j = self.index.get(tuple(out) + (t12,))
                                if j is None:
                                    continue
                                w = wcoup((a, b), tuple(tS) + (t12,), tuple(tSp) + (lab[3],), self.tS)
                                if w == 0.0:
                                    continue
                                if Z is None:
                                    Bb = Adb[tb, tbp][P.kslice[tb][kb], P.kslice[tbp][kbp]]
                                    Z = xp.moveaxis(xp.tensordot(Bb, Y, axes=([1], [b])), 0, b)
                                _, sh2, o2 = self.blocks[j]
                                y[o2:o2 + sh2[0] * sh2[1] * sh2[2]] += (self.cterm((a, b), q, kap, kbp) * w) * Z.reshape((-1,) + x.shape[1:])
        return y

    def q0_diag(self):
        """Per block the value of the q = 0 terms of the three pairs: for kagome (equal q = 0 coefficient c0 of the three
        pairs) they add up to (c0 / (2 Nc^2)) [S(S+1) - S_A(S_A+1) - S_B(S_B+1) - S_C(S_C+1)], diagonal in the coupled
        blocks (S_a = total spin of part a, a block label).  Returns None if the three c0 differ."""
        P = self.part
        c0 = [complex(self.coef[pr][P.zero]) for pr in ((0, 1), (0, 2), (1, 2))]
        if max(abs(v - c0[0]) for v in c0) > 1e-12 * max(1.0, abs(c0[0])) or abs(c0[0].imag) > 1e-12:
            return None
        cz, Nc, s = c0[0].real, P.n, self.tS / 2
        return np.array([cz / (2.0 * Nc * Nc) * (s * (s + 1) - sum(lab[a][0] / 2 * (lab[a][0] / 2 + 1) for a in range(3)))
                         for lab, _, _ in self.blocks])

    def dense(self):
        """H in the coupled basis (x may be a matrix: matvec acts on its columns)."""
        return self.matvec(self.xp.eye(self.dim, dtype=self.dtype))
