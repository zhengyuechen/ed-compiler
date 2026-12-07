#!/usr/bin/env python3
"""Sparse construction of the layer basis of the layer engine: layers of more than 12 spins (YC12 merged
pairs, ring 12 + layer 6 = 18 spins, 2^18 states), where edc.dmrg.layer.SiteKind builds a dense 2^n x 2^n basis matrix.

The basis is the same kind of basis as SiteKind's: momentum states of translation orbits (labels (m, k), columns sorted
by label, orbits in order of their smallest code), made invariant under reflection x complex conjugation (PK).  PK maps
the momentum state of an orbit a to e^{i alpha} times the momentum state of the reflected orbit b with the same label
((PK)^2 = 1 gives the same phase back).  The invariant combinations are written down directly instead of from an
eigen-decomposition: a = b: e^{i alpha/2} u_a; a != b: (u_a + e^{i alpha} u_b)/sqrt 2 and i (u_a - e^{i alpha} u_b)/sqrt 2.
Each column has at most 2c non-zeros; Ur is a scipy sparse matrix, and transform() works with sparse products.  The
basis differs from SiteKind's by an orthogonal change inside each block (any PK-invariant orthonormal basis of a block
is as good as another): energies and levels are the same, saved states of one construction do not load into the other.

    import edc.dmrg.sparse_layers as esl; esl.enable(ed, nmin=13, nmax=20)   before edc.dmrg.layer.Model(...): layers of nmin ... nmax
                                                                        spins use this construction, smaller ones the dense one
    esl.enable(ed, nmin=1, nmax=20)                                     every layer sparse (tests against the dense basis)

Tests: test_sparse_layers.py (block structure, block spectra of the layer Hamiltonians and singular values of the
coupling operators against the dense basis; finite DMRG energies; merged YC8 levels)."""
import math
import numpy as np
import scipy.sparse as sp

_dense_init = None


def sparse_init(self, ys, c, Tp, Pp, intra, Delta, mod):
    self.n = n = len(ys); self.S = d = 1 << n; self.c = c; codes = np.arange(d, dtype=np.int64)
    self.cell = [int(math.floor(y)) for y in ys]; self.sub = [y - math.floor(y) for y in ys]
    self.psub = {self.sub[a]: self.sub[Pp[a]] for a in range(n)}

    def lift(perm):
        out = np.zeros(d, dtype=np.int64)
        for a in range(n):
            out |= ((codes >> a) & 1) << perm[a]
        return out
    tmap, refl = lift(Tp), lift(Pp)
    orbit_of = np.full(d, -1, dtype=np.int64); pos_of = np.zeros(d, dtype=np.int64); orbits = []
    for s in range(d):                                                 # orbits in order of their smallest code (as SiteKind)
        if orbit_of[s] >= 0:
            continue
        orb = [s]; x = int(tmap[s])
        while x != s:
            orb.append(x); x = int(tmap[x])
        o = len(orbits); orbits.append(np.array(orb, dtype=np.int64)); orbit_of[orb] = o; pos_of[orb] = np.arange(len(orb))
    pc = np.array([bin(int(v)).count('1') for v in range(d)], dtype=np.int64) if n <= 20 else None
    cols = []                                                          # (m, k, orbit), in SiteKind's order before the label sort
    for o, orb in enumerate(orbits):
        p = len(orb); m = int(pc[orb[0]])
        for k in range(c):
            if (k*p) % c == 0:
                cols.append((m, k, o))
    order = sorted(range(len(cols)), key=lambda i: (cols[i][0], cols[i][1])); cols = [cols[i] for i in order]
    col_of = {(o, k): i for i, (m, k, o) in enumerate(cols)}
    rows, cidx, vals = [], [], []
    done = np.zeros(len(cols), bool)

    def u(o, k):                                                       # momentum state of orbit o: codes, coefficients
        orb = orbits[o]; p = len(orb); return orb, np.exp(2j*np.pi*k*np.arange(p)/c)/math.sqrt(p)

    for a, (m, k, o) in enumerate(cols):
        if done[a]:
            continue
        orb, ca = u(o, k); ob = int(orbit_of[refl[orb[0]]]); b = col_of[(ob, k)]
        orbb, cb = u(ob, k); img = refl[orb]                           # (PK u_a)[refl x] = conj(u_a[x])
        ph = np.sum(np.conj(cb[pos_of[img]])*np.conj(ca))              # <u_b | PK u_a>
        assert abs(abs(ph) - 1) < 1e-10, 'PK does not map the momentum state onto the reflected orbit with the same label'
        if b == a:
            rows.append(orb); cidx.append(np.full(len(orb), a)); vals.append(ca*np.exp(0.5j*np.angle(ph)))
        else:
            s2 = 1/math.sqrt(2)
            rows += [orb, orbb, orb, orbb]; cidx += [np.full(len(orb), a), np.full(len(orbb), a), np.full(len(orb), b), np.full(len(orbb), b)]
            vals += [s2*ca, s2*ph*cb, 1j*s2*ca, -1j*s2*ph*cb]
            done[b] = True
        done[a] = True
    Ur = sp.csc_matrix((np.concatenate(vals), (np.concatenate(rows), np.concatenate(cidx))), shape=(d, len(cols)))
    assert Ur.shape[1] == d, 'basis incomplete'
    self.Ur = Ur; self.blocks = {}
    for i, (m, k, o) in enumerate(cols):
        self.blocks.setdefault((m, k), []).append(i)
    self.blocks = {q: np.array(v) for q, v in self.blocks.items()}
    self.sm = np.array([m for m, k, o in cols], dtype=np.int64); self.sk = np.array([k % mod for m, k, o in cols], dtype=np.int64)
    self.sectors = sorted(set(zip(self.sm.tolist(), self.sk.tolist())))
    up = [((codes >> a) & 1).astype(bool) for a in range(n)]
    self.sz = [sp.diags(np.where(uu, 0.5, -0.5)).tocsr() for uu in up]
    self.sp = [sp.csr_matrix((np.ones(int((~uu).sum())), (codes[~uu] | (1 << a), codes[~uu])), shape=(d, d)) for a, uu in enumerate(up)]
    self.sm_ = [mm.T.tocsr() for mm in self.sp]
    H = sp.csr_matrix((d, d))
    for a, b, J in intra:
        H = H + J*(Delta*self.sz[a] @ self.sz[b] + 0.5*(self.sp[a] @ self.sm_[b] + self.sm_[a] @ self.sp[b]))
    o_, i_, v_ = self.transform(H, 0, 0)
    assert len(v_) == 0 or np.abs(v_.imag).max() < 1e-9, 'layer Hamiltonian not real'
    self.H = (o_, i_, v_.real.copy())


def sparse_transform(self, O, dm, dq):
    """SiteKind.transform for a sparse Ur: product-basis operator -> non-zeros (out, in, value) in the layer basis."""
    outs, ins, vals = [], [], []; O = sp.csr_matrix(O)
    for (m, k), idx in self.blocks.items():
        tgt = self.blocks.get((m+dm, (k+dq) % self.c)); W = (O @ self.Ur[:, idx]).tocsc()
        nW = math.sqrt(float(np.sum(np.abs(W.data)**2))) if W.nnz else 0.0
        if tgt is None:
            assert nW < 1e-10, 'operator leaves the labelled space'
            continue
        B = (self.Ur[:, tgt].conj().T @ W).tocoo(); nB = math.sqrt(float(np.sum(np.abs(B.data)**2))) if B.nnz else 0.0
        assert abs(nB - nW) < 1e-9*max(1.0, nW), 'operator breaks the selection rule'
        keep = np.abs(B.data) > 1e-12; outs.append(tgt[B.row[keep]]); ins.append(idx[B.col[keep]]); vals.append(B.data[keep])
    if not outs:
        return np.zeros(0, int), np.zeros(0, int), np.zeros(0, complex)
    o, i, v = np.concatenate(outs), np.concatenate(ins), np.concatenate(vals); s = np.lexsort((i, o))
    return o[s], i[s], v[s]


def enable(ed, nmin=13, nmax=20):
    """Layers of nmin ... nmax spins use the sparse construction; the dense one (with big_layers' limit, if enabled) for the rest."""
    global _dense_init
    if getattr(ed, '_sparse_layers', None) == (nmin, nmax):
        return
    if _dense_init is None:
        _dense_init = ed.SiteKind.__init__
    dense_transform = getattr(ed.SiteKind, '_dense_transform', ed.SiteKind.transform); ed.SiteKind._dense_transform = dense_transform

    def init(self, ys, c, Tp, Pp, intra, Delta, mod):
        if nmin <= len(ys) <= nmax:
            self._sparse = True; sparse_init(self, ys, c, Tp, Pp, intra, Delta, mod)
        else:
            self._sparse = False; _dense_init(self, ys, c, Tp, Pp, intra, Delta, mod)

    def transform(self, O, dm, dq):
        return sparse_transform(self, O, dm, dq) if getattr(self, '_sparse', False) else dense_transform(self, O, dm, dq)
    ed.SiteKind.__init__ = init; ed.SiteKind.transform = transform; ed._sparse_layers = (nmin, nmax)
