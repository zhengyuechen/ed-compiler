#!/usr/bin/env python3
"""Point group of the su2ed basis (reference implementation follow-up).

A lattice point operation g permutes the three parts (sublattices) by sigma and the cells of each part by pi_a.  On a
part's multiplets it acts as U_{g,a} = V^H Pi_{g,a} V (same matrix for every M; momentum k goes to one image k'), and on
the coupled state it re-orders the coupling tree, which is undone by a small real matrix R between intermediate spins.
With the momentum phases of the basis, every block-to-block factor is real (checked against brute force in check_pg.py).

  rho_g X [L'] = sum_t12  f * (U_0 (x) U_1 (x) U_2) X[L]   with the part axes moved to sigma(a).

Symmetric vectors of a 1D irrep chi of the little group of K:  rho_g X = chi(g) X.  The vector is stored on one block per
orbit of block labels (scaled by sqrt(orbit size)); blocks with a stabiliser are kept projected.  This reference lifts the
stored vector to the whole momentum sector, applies the momentum engine and reads the representatives back: it checks
the construction and gives (S, K, irrep) spectra up to ~36 sites; it does not save product memory."""
import itertools, os, time
import numpy as np
import su2ed_proto as S


class PointGroup:
    def __init__(self, E, ops=None, log=print, blocked=None):
        """E: su2ed_proto.KagomeSU2 (momentum sector K, total spin)."""
        t0 = time.time()
        self.E, P, cl = E, E.part, E.cl
        self.P, self.cl, self.Nc = P, cl, cl.Nc
        names = [o for o in (cl.point_ops() if ops is None else ops) if o != 'E']
        # part maps of every operation; keep those that keep K
        self.ops = ['E']; self.maps = {'E': (np.arange(3), [np.arange(self.Nc)] * 3)}
        for g in names:
            p = np.asarray(cl.point_perm(g))
            sig = np.array([p[a * self.Nc] // self.Nc for a in range(3)])
            pis = []
            for a in range(3):
                img = p[a * self.Nc:(a + 1) * self.Nc]
                assert np.all(img // self.Nc == sig[a]), 'a point operation that splits a sublattice'
                pis.append(img - sig[a] * self.Nc)
            self.maps[g] = (sig, pis)
            self.ops.append(g)
        self.blocked = (os.environ.get('SU2ED_BLOCK_ACTION', '0') == '1' if blocked is None else blocked)
        self._U = {}
        self.kimg = {}                         # (g, a, k) -> image momentum of part a
        for g in self.ops:
            for a in range(3):
                if self.blocked:
                    for k, target in enumerate(self._momentum_map(self.maps[g][1][a])):
                        self.kimg[g, a, k] = target
                else:
                    for k in range(P.nk):
                        self.kimg[g, a, k] = self._kimage(g, a, k)
        Kimg = {g: self._total_k_image(g) for g in self.ops}
        self.little = [g for g in self.ops if Kimg[g] == E.K]
        log(f'point group: {len(self.ops)} operations, little group of K: {self.little} ({time.time() - t0:.1f} s)')

    # ------------------------------------------------------------------ part level
    def _momentum_map(self, pi):
        """Conjugate translations by the site permutation, then pull back characters."""
        P = self.P
        # pi T_c = T_d pi. Test the whole permutation to exclude non-affine maps.
        shifts = []
        for trans in P.perm:
            same = np.all(P.perm[:, pi] == pi[trans], axis=1)
            shifts.append(np.flatnonzero(same).item())
        # The target character evaluated on d must equal the source character on c.
        images = [np.flatnonzero(np.max(np.abs(P.w[:, shifts]-w), axis=1) < 1e-9).item()
                  for w in P.w]
        if sorted(images) != list(range(P.nk)):
            raise ValueError('invalid momentum permutation')
        return images

    def _perm_configs(self, conf, pi):
        out = np.zeros_like(conf)
        for x in range(self.P.n):
            out |= ((conf >> x) & 1) << int(pi[x])
        return out

    def U(self, g, a, tS):
        """U_{g,a} on the highest weights of spin tS/2 (m(S) x m(S), complex): rows = image basis, columns = source basis."""
        key = (g, a, tS)
        if key not in self._U:
            P = self.P
            u = (P.n + tS) // 2
            conf, idx = P.sectors[u]
            img = np.array([idx[int(c)] for c in self._perm_configs(conf, self.maps[g][1][a])])
            V = P.V[tS]
            if self.blocked:
                # V^H Pi V vanishes between inequivalent translation characters.
                mat = np.zeros((V.shape[1], V.shape[1]), dtype=V.dtype)
                for k in range(P.nk):
                    src = P.kslice[tS][k]
                    dst = P.kslice[tS][self.kimg[g, a, k]]
                    if src.stop > src.start:
                        mat[dst, src] = V[img, dst].conj().T @ V[:, src]
                self._U[key] = mat
            else:
                PV = np.zeros_like(V); PV[img, :] = V
                self._U[key] = V.conj().T @ PV
        return self._U[key]

    def _kimage(self, g, a, k):
        P = self.P
        for tS in P.tS:
            sl = P.kslice[tS][k]
            if sl.stop > sl.start:
                col = self.U(g, a, tS)[:, sl]
                w = [np.abs(col[P.kslice[tS][kk], :]).sum() for kk in range(P.nk)]
                return int(np.argmax(w))
        return None

    def _total_k_image(self, g):
        P = self.P
        K = self.E.K
        # find part momenta that add to K and map them
        for k1 in range(P.nk):
            for k2 in range(P.nk):
                k3 = P.add[K, P.neg[P.add[k1, k2]]]
                ims = [self.kimg[g, a, kk] for a, kk in enumerate((k1, k2, k3))]
                if None in ims:
                    continue
                return P.add[P.add[ims[0], ims[1]], ims[2]]
        return None

    # ------------------------------------------------------------------ block level
    def recouple(self, g, t_in, t12_in):
        """R[t12_out] for the coupled state of spins t_in (part order 0,1,2) after moving part a to slot sigma(a)."""
        sig = self.maps[g][0]
        tS = self.E.tS
        t_out = [0, 0, 0]
        for a in range(3):
            t_out[sig[a]] = t_in[a]
        c_in = S.coupled(*t_in, t12_in, tS)                     # axes = parts 0,1,2
        perm = [0, 0, 0]
        for a in range(3):
            perm[sig[a]] = a                                     # new axis sigma(a) carries old axis a
        c_mov = np.transpose(c_in, perm)
        return tuple(t_out), {t12: float(np.sum(S.coupled(*t_out, t12, tS) * c_mov)) for t12 in S.couplings(*t_out, tS)}

    def image(self, g, lab):
        """Label of the block that rho_g maps the block lab to, up to the intermediate spin."""
        sig = self.maps[g][0]
        out = [None, None, None]
        for a in range(3):
            t, k = lab[a]
            out[sig[a]] = (t, self.kimg[g, a, k])
        return tuple(out)

    def apply_block(self, g, lab, X, xp=np):
        """rho_g on one block: returns {(label with t12): array} (several t12 for S > 0)."""
        E, P = self.E, self.P
        sig = self.maps[g][0]
        t_in = [lab[a][0] for a in range(3)]
        t_out, R = self.recouple(g, t_in, lab[3])
        base = self.image(g, lab)
        Y = X
        for a in range(3):                                       # U on every axis (still in the old axis order)
            t, k = lab[a]; kk = self.kimg[g, a, k]
            Ub = self.U(g, a, t)[P.kslice[t][kk], P.kslice[t][k]]
            Y = xp.moveaxis(xp.tensordot(xp.asarray(Ub), Y, axes=([1], [a])), 0, a)
        perm = [0, 0, 0]
        for a in range(3):
            perm[sig[a]] = a
        Y = xp.transpose(Y, perm)
        ph_in = sum(E.phi[a][lab[a][1]] for a in range(3))
        ph_out = sum(E.phi[s][base[s][1]] for s in range(3))
        f = np.exp(1j * (ph_in - ph_out))
        out = {}
        for t12, r in R.items():
            if abs(r) > 1e-14:
                out[base + (t12,)] = (f * r) * Y
        return out


class SymmetricSector:
    """Vectors of one 1D irrep (characters chi over the little group) stored on orbit representatives."""

    def __init__(self, E, PG, chars, log=print):
        self.E, self.PG, self.chars = E, PG, chars
        G = PG.little
        labs = [lab for lab, _, _ in E.blocks]
        base_of = {}
        for bi, lab in enumerate(labs):
            base_of.setdefault(lab[:3], []).append(bi)
        seen = set(); self.orbits = []
        for b in sorted(base_of):
            if b in seen:
                continue
            imgs = {}
            for g in G:
                imgs.setdefault(PG.image(g, b), g)
            orb = sorted(imgs)
            seen.update(orb)
            stab = [g for g in G if PG.image(g, b) == b]
            self.orbits.append(dict(rep=b, blocks=base_of[b], coset={o: imgs[o] for o in orb}, stab=stab, size=len(orb)))
        self.dim_stored = sum(sum(E.blocks[bi][1][0] * E.blocks[bi][1][1] * E.blocks[bi][1][2] for bi in o['blocks']) for o in self.orbits)
        self.off, o = [], 0
        for orb in self.orbits:
            self.off.append(o)
            o += sum(int(np.prod(E.blocks[bi][1])) for bi in orb['blocks'])
        self.n = o
        log(f'symmetric sector: {len(self.orbits)} orbits, {self.n:,} stored numbers (momentum sector {E.dim:,})')

    def _rep_blocks(self, r, orb, oi):
        E = self.E; out = {}; o = self.off[oi]
        for bi in orb['blocks']:
            lab, sh, _ = E.blocks[bi]; n = int(np.prod(sh))
            out[lab] = r[o:o + n].reshape(sh); o += n
        return out

    def lift(self, r):
        """Stored vector -> whole momentum-sector vector (complex)."""
        E, PG = self.E, self.PG
        x = np.zeros(E.dim, complex)
        for oi, orb in enumerate(self.orbits):
            rep = self._rep_blocks(r, orb, oi)
            s = 1 / np.sqrt(orb['size'])
            for img, g in orb['coset'].items():
                ch = self.chars[g]
                for lab, X in rep.items():
                    for lab2, Y in PG.apply_block(g, lab, X).items():
                        j = E.index[lab2]; _, sh2, o2 = E.blocks[j]
                        x[o2:o2 + Y.size] += (s / ch) * Y.reshape(-1)
        return x

    def restrict(self, y):
        """Whole symmetric vector -> stored vector (representative blocks times sqrt(orbit size))."""
        E = self.E; r = np.zeros(self.n, complex)
        for oi, orb in enumerate(self.orbits):
            o = self.off[oi]
            for bi in orb['blocks']:
                lab, sh, o2 = E.blocks[bi]; n = int(np.prod(sh))
                r[o:o + n] = np.sqrt(orb['size']) * y[o2:o2 + n]; o += n
        return r

    def project(self, r):
        """Projector onto the symmetric vectors, in stored coordinates (lift, average the representative over the stabiliser)."""
        return self._stab_project(r)

    def _stab_project(self, r):
        E, PG = self.E, self.PG
        out = r.copy()
        for oi, orb in enumerate(self.orbits):
            if len(orb['stab']) == 1:
                continue
            rep = self._rep_blocks(r, orb, oi)
            acc = {lab: np.zeros_like(X, dtype=complex) for lab, X in rep.items()}
            for h in orb['stab']:
                ch = self.chars[h]
                for lab, X in rep.items():
                    for lab2, Y in PG.apply_block(h, lab, X).items():
                        acc[lab2] += Y / ch
            o = self.off[oi]
            for bi in orb['blocks']:
                lab, sh, _ = E.blocks[bi]; n = int(np.prod(sh))
                out[o:o + n] = (acc[lab] / len(orb['stab'])).reshape(-1); o += n
        return out
