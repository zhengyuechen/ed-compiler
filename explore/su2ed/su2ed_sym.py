#!/usr/bin/env python3
"""Symmetric sector of su2ed in compact coordinates (host reference for the production point group).

With the adapted part bases (su2ed_adapt) a point operation g of the little group of K maps the block group of a base
label b = ((t0 k0), (t1 k1), (t2 k2)) (all intermediate spins t12) to the block group of g b by
    Y[t12', i'] = sum_t12 R_g[t12', t12] s_g(i) X[t12, i],   i'_{sigma(a)} = p_{g,a}(i_a)
(an axis permutation, a sign per index, and the recoupling R_g of the intermediate spin).  A vector of the 1D irrep chi
satisfies rho_g x = chi(g) x, so x[g b] = chi(g)* rho_g x[b]: it is fixed by one block group per orbit of base labels,
and inside that block group by one t12-vector per orbit of entries under the stabiliser Stab(b) of b, restricted to the
range of the small projector Q_e = mean_{h in Stab(e)} chi(h)* s_h(e) R_h.  These are the compact coordinates: their
number is the dimension of the symmetric subspace (no redundant stored numbers, no projection step).

Isometry J (compact -> momentum sector):  X[:, e] = B_e c_e / sqrt(|orbit| |O_e|),  X[:, h e] = chi(h)* s_h(e) R_h X[:, e],
x[g b] = chi(g)* rho_g X_b.  Product in compact coordinates  J^T H J  without forming x:
    w = sum_orbits X_b / |Stab(b)|                (input only on representative blocks),
    z = H w                                        (momentum-sector product with inputs restricted to |G| times fewer blocks),
    (H x)[b] = sum_{g in G} chi(g)* rho_g z[g^-1 b]  (fold of every output block onto its representative),
    c'_e = sqrt(|orbit| |O_e|) B_e^T (H x)[b][:, e].
This file loops over blocks in numpy (reference for kagome 12-24); the planned product (CPU/GPU) follows the same steps
with the fold fused into the output relayout."""
import itertools
import numpy as np
import su2ed_proto as S
import su2ed_pg as PGm


class BlockAction:
    """rho_g on block groups in the adapted bases."""

    def __init__(self, E, AB, PG):
        self.E, self.AB, self.PG, self.P = E, AB, PG, E.part
        self._mono, self._rec = {}, {}

    def mono_k(self, g, a, t, k):
        key = (g, a, t)
        if key not in self._mono:
            self._mono[key] = self.AB.monomial(g, a, t)
        perm, sign = self._mono[key]
        P = self.P
        sl = P.kslice[t][k]
        kk = int(self.PG.kimg[g, a, k])
        return kk, perm[sl] - P.kslice[t][kk].start, sign[sl]

    def image(self, g, base):
        sig = self.PG.maps[g][0]
        out = [None, None, None]
        for a in range(3):
            t, k = base[a]
            out[sig[a]] = (t, int(self.PG.kimg[g, a, k]))
        return tuple(out)

    def recouple(self, g, base):
        t_in = tuple(base[a][0] for a in range(3))
        key = (g, t_in)
        if key not in self._rec:
            t12s = S.couplings(*t_in, self.E.tS)
            sig = self.PG.maps[g][0]
            t_out = [0, 0, 0]
            for a in range(3):
                t_out[sig[a]] = t_in[a]
            t12o = S.couplings(*t_out, self.E.tS)
            R = np.zeros((len(t12o), len(t12s)))
            for j, t12 in enumerate(t12s):
                _, r = self.PG.recouple(g, list(t_in), t12)
                for t12p, v in r.items():
                    R[t12o.index(t12p), j] = v
            self._rec[key] = (t12s, t12o, R)
        return self._rec[key]

    def entry_map(self, g, base):
        """Flat entry map of the block of base under g: (dst flat index, sign) per source flat index, and the image shape."""
        sig = self.PG.maps[g][0]
        ps, ss, shp = [], [], []
        for a in range(3):
            t, k = base[a]
            _, p, s = self.mono_k(g, a, t, k)
            ps.append(p); ss.append(s); shp.append(len(p))
        oshape = [0, 0, 0]
        for a in range(3):
            oshape[sig[a]] = shp[a]
        idx = np.indices(shp).reshape(3, -1)
        dst = [None, None, None]
        for a in range(3):
            dst[sig[a]] = ps[a][idx[a]]
        flat = np.ravel_multi_index(dst, oshape)
        sign = ss[0][idx[0]] * ss[1][idx[1]] * ss[2][idx[2]]
        return flat, sign, tuple(oshape)

    def apply(self, g, base, X):
        """X: (n12, m0*m1*m2) block group of base -> (image base, block group of the image)."""
        flat, sign, oshape = self.entry_map(g, base)
        _, _, R = self.recouple(g, base)
        Y = np.zeros((R.shape[0], int(np.prod(oshape))), dtype=X.dtype)
        Y[:, flat] = (R @ X) * sign
        return self.image(g, base), Y


class SymSector:
    """Compact coordinates of the 1D irrep chars ({op: character}, real) of the little group of E.K."""

    def __init__(self, E, AB, chars, PG=None, log=print):
        self.E, self.AB = E, AB
        self.PG = PG = PG if PG is not None else PGm.PointGroup(E, log=lambda *x: None)
        self.G = G = PG.little
        assert all(abs(complex(chars[g]).imag) < 1e-12 for g in G), 'complex characters: not in this reference'
        self.chi = {g: float(complex(chars[g]).real) for g in G}
        self.BA = BA = BlockAction(E, AB, PG)
        bases = {}
        for bi, (lab, sh, o) in enumerate(E.blocks):
            bases.setdefault(lab[:3], []).append((lab[3], bi))
        self.bases = bases
        self.orbits, seen, n = [], set(), 0
        for b in sorted(bases):
            if b in seen:
                continue
            imgs = {BA.image(g, b) for g in G}
            seen.update(imgs)
            stab = [h for h in G if BA.image(h, b) == b]
            t12s = S.couplings(*(b[a][0] for a in range(3)), E.tS)
            assert [t for t, _ in sorted(bases[b])] == sorted(t12s)
            bi_by_t12 = dict(bases[b])
            sh = E.blocks[bi_by_t12[t12s[0]]][1]
            ne = int(np.prod(sh))
            maps = {h: BA.entry_map(h, b)[:2] for h in stab}
            Rs = {h: BA.recouple(h, b)[2] for h in stab}
            # entry orbits under the stabiliser
            done = np.zeros(ne, bool)
            eo = []
            for e in range(ne):
                if done[e]:
                    continue
                pos = {}                                     # f -> h with h e = f
                for h in stab:
                    pos.setdefault(int(maps[h][0][e]), h)
                done[list(pos)] = True
                Se = [h for h in stab if int(maps[h][0][e]) == e]
                Q = sum(self.chi[h] * maps[h][1][e] * Rs[h] for h in Se) / len(Se)
                lam, U = np.linalg.eigh((Q + Q.T) / 2)
                B = U[:, lam > 0.5]
                assert np.abs(Q @ B - B).max() < 1e-10 if B.size else True
                if B.shape[1] == 0:
                    continue
                C = {f: self.chi[h] * maps[h][1][e] * Rs[h] for f, h in pos.items()}
                eo.append(dict(e=e, B=B, C=C, nO=len(pos), off=n))
                n += B.shape[1]
            self.orbits.append(dict(rep=b, size=len(imgs), stab=stab, t12s=t12s, blocks=[bi_by_t12[t] for t in t12s],
                                    ne=ne, entries=eo))
        self.n = n
        log(f'symmetric sector: {len(self.orbits)} base orbits, {n:,} compact coordinates (momentum sector {E.dim:,})')

    # ---------------------------------------------------------------- isometry pieces
    def expand(self, c):
        """Compact -> representative block groups X_b (n12 x ne) for every orbit (scaled as in J)."""
        out = []
        for orb in self.orbits:
            X = np.zeros((len(orb['t12s']), orb['ne']))
            for eo in orb['entries']:
                v = eo['B'] @ c[eo['off']:eo['off'] + eo['B'].shape[1]] / np.sqrt(orb['size'] * eo['nO'])
                for f, Cf in eo['C'].items():
                    X[:, f] = Cf @ v
            out.append(X)
        return out

    def compress(self, Ys):
        c = np.zeros(self.n)
        for orb, Y in zip(self.orbits, Ys):
            for eo in orb['entries']:
                c[eo['off']:eo['off'] + eo['B'].shape[1]] = np.sqrt(orb['size'] * eo['nO']) * (eo['B'].T @ Y[:, eo['e']])
        return c

    def lift(self, c):
        """J c: the whole momentum-sector vector (for checks only)."""
        E, BA = self.E, self.BA
        x = np.zeros(E.dim)
        for orb, X in zip(self.orbits, self.expand(c)):
            done = set()
            for g in self.G:
                b2, Y = BA.apply(g, orb['rep'], X)
                if b2 in done:
                    continue
                done.add(b2)
                t12o = BA.recouple(g, orb['rep'])[1]
                for j, t12 in enumerate(t12o):
                    _, sh, o = E.blocks[E.index[b2 + (t12,)]]
                    x[o:o + Y.shape[1]] = self.chi[g] * Y[j]
        return x

    # ---------------------------------------------------------------- product
    def matvec(self, c):
        E, BA = self.E, self.BA
        w = np.zeros(E.dim)
        for orb, X in zip(self.orbits, self.expand(c)):
            for j, bi in enumerate(orb['blocks']):
                _, sh, o = E.blocks[bi]
                w[o:o + X.shape[1]] = X[j] / len(orb['stab'])
        z = E.matvec(w)
        Ys = []
        for orb in self.orbits:
            b0 = orb['rep']
            Y = np.zeros((len(orb['t12s']), orb['ne']))
            members = {BA.image(g, b0) for g in self.G}
            for g in self.G:
                for b in members:
                    if BA.image(g, b) != b0:
                        continue
                    t12s = BA.recouple(g, b)[0]
                    Z = np.stack([z[E.blocks[E.index[b + (t,)]][2]:E.blocks[E.index[b + (t,)]][2] + orb['ne']] for t in t12s])
                    _, Yg = BA.apply(g, b, Z)
                    Y += self.chi[g] * Yg
            Ys.append(Y)
        return self.compress(Ys)
