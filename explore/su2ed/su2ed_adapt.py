#!/usr/bin/env python3
"""Point-group adapted part bases for su2ed: every lattice point operation acts on blocks as a signed permutation.

A point operation g maps part a to part sigma(a) and part momentum k to k' (su2ed_pg.PointGroup).  On the multiplets of
spin t it acts by U_{g,a} = V^H Pi_{g,a} V (shared basis V of su2ed_proto.Part), times the momentum phases of the basis
exp(i (phi_a(k) - phi_sigma(a)(k'))).  The nodes (a, k) fall into orbits of the point group.  For each orbit we pick a
representative node (a0, k0) with stabiliser H0 and

  1. split the multiplets of (a0, k0) by the characters of H0 (H0 fixes a sublattice, so H0 is a subgroup of
     {E, C2, two mirrors}: abelian, characters +-1); inside each character space the basis is fixed by a seeded probe
     (polar factor), as in Part._canonical, so it is reproducible across BLAS states;
  2. transport that basis to every other node of the orbit: basis(g (a0, k0)) = U_g basis(a0, k0).

Then for every g, part a, spin t the matrix W[sigma a]^T U_{g,a} W[a] is monomial with entries +-1, i.e. the action
of g on a block of the vector is an axis permutation, a sign per index of each axis, and (S > 0) the recoupling of the
intermediate spin.  The bases differ between the three parts, so the reduced matrices are per part:
A^(a)[t, t'] = W[a][t]^T A[t, t'] W[a][t'] (still real: W is real and the shared basis is Theta-adapted).

KagomeSU2A is the host prototype with per-part reduced matrices (same blocks, same product as su2ed_proto otherwise)."""
import itertools
import numpy as np
import su2ed_proto as S
import su2ed_pg as PGm


def phase_U(PG, g, a, t):
    """U_{g,a} on spin t with the momentum phases of the basis (rows: part sigma(a), cols: part a), complex."""
    E, P = PG.E, PG.P
    U = PG.U(g, a, t)
    sig = PG.maps[g][0]
    out = np.zeros_like(U)
    for k in range(P.nk):
        sl = P.kslice[t][k]
        if sl.stop == sl.start:
            continue
        kk = PG.kimg[g, a, k]
        sl2 = P.kslice[t][kk]
        out[sl2, sl] = np.exp(1j * (E.phi[a][k] - E.phi[sig[a]][kk])) * U[sl2, sl]
    return out


def _real(M, tol, what):
    err = float(np.abs(M.imag).max()) if M.size else 0.0
    assert err < tol, f'{what}: imaginary part {err:.2e}'
    return np.ascontiguousarray(M.real)


def _canon_space(Pr, r, rng):
    """Orthonormal basis of the range of the symmetric projector Pr (rank r), fixed by Pr alone: the eigenvectors of
    Pr G Pr for a seeded random symmetric G (distinct eigenvalues), each with its largest component positive.  (A polar
    factor of Pr R with an m x r random R was used first: at 48 sites one such r x r frame was nearly singular.)"""
    m = Pr.shape[0]
    Gm = rng.standard_normal((m, m)); Gm = Gm + Gm.T
    lam, U = np.linalg.eigh(Pr @ Gm @ Pr)
    # the range of Pr: the r eigenvectors with the largest |Pr u| (the others have Pr u = 0, eigenvalue 0)
    w = np.linalg.norm(Pr @ U, axis=0)
    idx = np.sort(np.argsort(w)[::-1][:r])
    B = U[:, idx]
    assert np.abs(Pr @ B - B).max() < 1e-9, 'character space basis'
    gaps = np.diff(np.sort(lam[idx])) if r > 1 else np.array([1.0])
    assert gaps.min() > 1e-9 * max(1.0, np.abs(lam).max()), 'degenerate canonical eigenvalues'
    j = np.argmax(np.abs(B), axis=0)
    return B * np.sign(B[j, np.arange(r)])


class AdaptedBasis:
    """W[a][t]: real orthogonal m_t x m_t (block diagonal by momentum) giving the adapted basis V W[a][t] of part a."""

    def __init__(self, E, PG=None, tol=1e-9, log=print):
        self.E, self.P = E, E.part
        self.PG = PG = PG if PG is not None else PGm.PointGroup(E, log=lambda *x: None)
        P = self.P
        ops = PG.ops
        act = lambda g, node: (int(PG.maps[g][0][node[0]]), int(PG.kimg[g, node[0], node[1]]))
        self.orbits, seen = [], set()
        for node in itertools.product(range(3), range(P.nk)):
            if node in seen:
                continue
            transport = {}
            for g in ops:
                transport.setdefault(act(g, node), g)
            stab = [h for h in ops if act(h, node) == node]
            seen.update(transport)
            self.orbits.append(dict(rep=node, transport=transport, stab=stab))
        self.W = [{t: np.zeros((P.m[t], P.m[t])) for t in P.tS} for _ in range(3)]
        self.chars = {}                       # (a0, k0, t) -> list of character patterns (one per basis column)
        for orb in self.orbits:
            a0, k0 = orb['rep']
            stab = orb['stab']
            for t in P.tS:
                sl0 = P.kslice[t][k0]
                m = sl0.stop - sl0.start
                if m == 0:
                    continue
                D = {h: _real(phase_U(PG, h, a0, t)[sl0, sl0], tol, f'D({h}) node {(a0, k0)} t={t}') for h in stab}
                for h in stab:
                    assert np.abs(D[h] @ D[h].T - np.eye(m)).max() < tol, 'stabiliser matrix not orthogonal'
                    for h2 in stab:
                        assert np.abs(D[h] @ D[h2] - D[h2] @ D[h]).max() < tol, 'stabiliser not abelian'
                # character patterns from a generic combination, then exact projectors
                rng = np.random.default_rng([P.n, a0, k0, t, 11])
                c = rng.standard_normal(len(stab))
                Mx = sum(ci * D[h] for ci, h in zip(c, stab))
                _, vec = np.linalg.eigh((Mx + Mx.T) / 2)
                pats = sorted({tuple(int(round(float(vec[:, i] @ D[h] @ vec[:, i]))) for h in stab) for i in range(m)},
                              reverse=True)
                cols, colpat = [], []
                for pat in pats:
                    assert all(abs(x) == 1 for x in pat), f'non-real stabiliser character {pat}'
                    Pr = sum(x * D[h] for x, h in zip(pat, stab)) / len(stab)
                    r = int(round(np.trace(Pr)))
                    if r == 0:
                        continue
                    cols.append(_canon_space(Pr, r, rng)); colpat += [pat] * r
                W0 = np.hstack(cols)
                assert W0.shape == (m, m) and np.abs(W0.T @ W0 - np.eye(m)).max() < tol, 'character spaces do not fill'
                self.chars[a0, k0, t] = colpat
                for node, g in orb['transport'].items():
                    a, k = node
                    sl = P.kslice[t][k]
                    Ug = _real(phase_U(PG, g, a0, t)[sl, sl0], tol, f'transport {g} {(a0, k0)} -> {node}')
                    self.W[a][t][sl, sl] = Ug @ W0
        for a in range(3):
            for t in P.tS:
                assert np.abs(self.W[a][t].T @ self.W[a][t] - np.eye(P.m[t])).max() < tol
        log(f'adapted part bases: {len(self.orbits)} node orbits under {len(ops)} point operations')

    def monomial(self, g, a, t, tol=1e-9):
        """W[sigma a]^T U_{g,a} W[a] as (perm, sign): column j goes to row perm[j] with sign[j] (checked monomial +-1)."""
        sig = self.PG.maps[g][0]
        if self.PG.blocked:
            P = self.P
            U = self.PG.U(g, a, t)
            perm = np.empty(P.m[t], int)
            sign = np.empty(P.m[t])
            for k in range(P.nk):
                src = P.kslice[t][k]
                if src.stop == src.start:
                    continue
                kk = self.PG.kimg[g, a, k]
                dst = P.kslice[t][kk]
                phase = np.exp(1j * (self.E.phi[a][k] - self.E.phi[sig[a]][kk]))
                block = self.W[sig[a]][t][dst, dst].T @ (phase * U[dst, src]) @ self.W[a][t][src, src]
                p, s = self._signed(_real(block, tol, 'adapted block'), tol)
                perm[src], sign[src] = p + dst.start, s
            return perm, sign
        M = _real(self.W[sig[a]][t].T @ phase_U(self.PG, g, a, t) @ self.W[a][t], tol, f'adapted U {g} a={a} t={t}')
        return self._signed(M, tol)

    @staticmethod
    def _signed(M, tol):
        m = M.shape[0]
        perm = np.argmax(np.abs(M), axis=0)
        sign = M[perm, np.arange(m)]
        R = np.zeros_like(M); R[perm, np.arange(m)] = sign
        err = float(np.abs(M - R).max()) if m else 0.0
        assert err < tol and np.all(np.abs(np.abs(sign) - 1) < tol), f'not monomial: error {err:.2e}'
        return perm, np.sign(sign)

    def reduced(self):
        """Per-part reduced matrices A^(a)[t, t'] in the adapted bases."""
        P = self.P
        if not hasattr(P, 'A'):
            P.reduced()
        return [{key: np.ascontiguousarray(self.W[a][key[0]].T @ v @ self.W[a][key[1]]) for key, v in P.A.items()}
                for a in range(3)]


def KagomeSU2A(*args, Apart=None, **kw):
    """su2ed_proto.KagomeSU2 with per-part reduced matrices (kept for the check scripts)."""
    return S.KagomeSU2(*args, Apart=Apart, **kw)
