#!/usr/bin/env python3
"""Point-group sectors of su2ed with the planned product (CPU back end or GPU): compact coordinates, restricted inputs,
fold of the outputs.  Same mathematics as su2ed_sym (see there), built with array operations.

    H_compact = F . H_plan(owned = representative blocks) . E

E (compact -> momentum-sector vector): nonzero only on the representative block groups, scaled by 1/|Stab|.
F (momentum-sector product -> compact): for every compact coordinate, sum over g of chi(g) times the signed, recoupled
entry of z in the block that g maps onto the representative.  Both are sparse matrices (scipy / cupyx).
The product engine only runs the stage-1 GEMMs of representative input blocks and the stage-2 GEMMs they feed
(SU2GPU owned=...), about 1/|G| of the momentum-sector work.

The adapted part bases (su2ed_adapt) make every block action a signed permutation, so E and F have one coefficient per
(entry, t12 pair); the number of compact coordinates is the dimension of the symmetric subspace.

    python explore/su2ed/su2ed_symprod.py A1x A1y A2x A2y S Kname irreps backend [steps]
        Kname G or M; irreps comma list (X0,...) or all; backend cpu or gpu."""
import sys, os, time, json
import numpy as np
import scipy.sparse as sps
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import su2ed_proto as S
import su2ed_pg as PGm
import su2ed_adapt as AD
import su2ed_sym as SY


class SymMaps:
    """Compact coordinates of the real 1D irrep chars of the little group of E.K, and the sparse maps E, F."""

    def __init__(self, E, AB, chars, PG=None, log=print):
        t0 = time.time()
        self.E = E
        self.PG = PG = PG if PG is not None else PGm.PointGroup(E, log=lambda *x: None)
        G = PG.little
        assert all(abs(complex(chars[g]).imag) < 1e-12 for g in G), 'complex characters: not supported yet'
        chi = {g: float(complex(chars[g]).real) for g in G}
        self.BA = BA = SY.BlockAction(E, AB, PG)
        bases = {}
        for bi, (lab, sh, o) in enumerate(E.blocks):
            bases.setdefault(lab[:3], {})[lab[3]] = bi
        rE, cE, vE, rF, cF, vF = [], [], [], [], [], []
        n, seen, rep_blocks, norb, nstab = 0, set(), [], 0, 0
        for b0 in sorted(bases):
            if b0 in seen:
                continue
            members = sorted({BA.image(g, b0) for g in G})
            seen.update(members); norb += 1
            stab = [h for h in G if BA.image(h, b0) == b0]
            ns, size = len(stab), len(members)
            t12s = S.couplings(*(b0[a][0] for a in range(3)), E.tS)
            n12 = len(t12s)
            boff = np.array([E.blocks[bases[b0][t]][2] for t in t12s], np.int64)
            rep_blocks += [bases[b0][t] for t in t12s]
            ne = int(np.prod(E.blocks[bases[b0][t12s[0]]][1]))
            if ns == 1:
                ent = np.arange(ne)
                Bsig = np.zeros(ne, np.int64); Bs = [np.eye(n12)]; Osz = np.ones(ne)
            else:
                nstab += 1
                maps = [BA.entry_map(h, b0)[:2] for h in stab]
                Rs = [BA.recouple(h, b0)[2] for h in stab]
                M = np.stack([m[0] for m in maps]); Sg = np.stack([m[1] for m in maps])
                ent = np.flatnonzero(M.min(axis=0) == np.arange(ne))
                fix = M[:, ent] == ent[None, :]
                sg = Sg[:, ent]
                Osz = ns / fix.sum(axis=0)
                code = np.zeros(len(ent), np.int64)
                for i in range(ns):                      # signature of each representative entry: which h fix it, with what sign
                    code = code * 3 + np.where(fix[i], np.where(sg[i] > 0, 2, 1), 0)
                ucode, Bsig = np.unique(code, return_inverse=True)
                Bs = []
                for u in range(len(ucode)):
                    j = int(np.flatnonzero(Bsig == u)[0])
                    Q = sum(chi[stab[i]] * sg[i, j] * Rs[i] for i in range(ns) if fix[i, j]) / fix[:, j].sum()
                    lam, U = np.linalg.eigh((Q + Q.T) / 2)
                    Bs.append(U[:, lam > 0.5])
            r_of = np.array([B.shape[1] for B in Bs])[Bsig]
            keep = r_of > 0
            ent, Bsig, Osz, r_of = ent[keep], Bsig[keep], Osz[keep], r_of[keep]
            if len(ent) == 0:
                continue
            coord0 = n + np.concatenate([[0], np.cumsum(r_of)[:-1]])          # first compact coordinate of each entry
            n += int(r_of.sum())
            # ---- E: w[block t12 i, f] = chi(h) s_h(e) (R_h B_e)[i, r] c[coord(e) + r] / (sqrt(size O_e) ns), f = h e
            hs = [None] if ns == 1 else range(ns)
            taken = np.zeros(ne, bool)
            for hi in hs:
                if ns == 1:
                    f, sgn, R, ch = ent, np.ones(len(ent)), np.eye(n12), 1.0
                else:
                    f, sgn, R, ch = M[hi, ent], Sg[hi, ent], Rs[hi], chi[stab[hi]]
                new = ~taken[f]
                taken[f] = True
                if not new.any():
                    continue
                for u, B in enumerate(Bs):
                    sel = np.flatnonzero(new & (Bsig == u))
                    if len(sel) == 0 or B.shape[1] == 0:
                        continue
                    RB = R @ B
                    scale = ch * sgn[sel] / (np.sqrt(size * Osz[sel]) * ns)
                    for i in range(n12):
                        for r in range(B.shape[1]):
                            if RB[i, r] == 0.0:
                                continue
                            rE.append(boff[i] + f[sel]); cE.append(coord0[sel] + r); vE.append(scale * RB[i, r])
            # ---- F: c'[coord(e) + r] = sqrt(size O_e) sum_g chi(g) sum_ij B_e[i, r] s(src) R_g[i, j] z[b, t12_j][src]
            for g in G:
                for b in members:
                    if BA.image(g, b) != b0:
                        continue
                    flat, sgn, _ = BA.entry_map(g, b)
                    t12b, t12o, R = BA.recouple(g, b)
                    assert t12o == t12s
                    inv = np.empty(ne, np.int64); inv[flat] = np.arange(ne)
                    src = inv[ent]
                    zoff = np.array([E.blocks[bases[b][t]][2] for t in t12b], np.int64)
                    for u, B in enumerate(Bs):
                        sel = np.flatnonzero(Bsig == u)
                        if len(sel) == 0 or B.shape[1] == 0:
                            continue
                        BR = B.T @ R                                   # r x j
                        scale = chi[g] * sgn[src[sel]] * np.sqrt(size * Osz[sel])
                        for r in range(B.shape[1]):
                            for j in range(len(t12b)):
                                if BR[r, j] == 0.0:
                                    continue
                                rF.append(coord0[sel] + r); cF.append(zoff[j] + src[sel]); vF.append(scale * BR[r, j])
        cat = lambda L, dt: np.concatenate(L).astype(dt) if L else np.zeros(0, dt)
        self.n, self.dim = n, E.dim
        self.Emat = sps.csr_matrix((cat(vE, np.float64), (cat(rE, np.int64), cat(cE, np.int64))), shape=(E.dim, n))
        self.Fmat = sps.csr_matrix((cat(vF, np.float64), (cat(rF, np.int64), cat(cF, np.int64))), shape=(n, E.dim))
        self.rep_blocks = sorted(rep_blocks)
        self.orbits, self.stabilised = norb, nstab
        self.setup_s = time.time() - t0
        log(f'symmetric sector: {norb} base orbits ({nstab} with a stabiliser), {n:,} compact coordinates '
            f'(momentum sector {E.dim:,}, representative blocks {sum(int(np.prod(E.blocks[b][1])) for b in self.rep_blocks):,}); '
            f'E nnz {self.Emat.nnz:,}, F nnz {self.Fmat.nnz:,}; {self.setup_s:.1f} s')


class SU2Sym:
    """H on one point-group sector: compact vector -> compact vector, product by a planned engine (cpu or gpu)."""

    def __init__(self, A1, A2, K, Stot, irrep, backend='cpu', part=None, AB=None, log=print, eng=None, ops=None):
        """eng: an engine of an earlier SU2Sym of the same (K, S) (the representative blocks do not depend on the irrep)."""
        t0 = time.time()
        E0 = S.KagomeSU2(A1, A2, Stot=Stot, part=part)
        P = E0.part
        if AB is None:
            AB = AD.AdaptedBasis(E0, log=log)
        self.AB = AB
        host = eng.host if eng is not None else S.KagomeSU2(A1, A2, K=K, Stot=Stot, part=P, Apart=AB.reduced())
        PG = PGm.PointGroup(host, log=lambda *x: None)
        if ops is not None:          # a subgroup of the little group (2D irreps: one row lives in a 1D irrep of a subgroup)
            assert ops[0] == 'E' and set(ops) <= set(PG.little), ops
            PG.little = list(ops)
        chars = host.cl.irrep_table(P.ks[K], PG.little)[irrep]
        self.maps = SymMaps(host, AB, chars, PG=PG, log=log)
        owned = set(self.maps.rep_blocks)
        if eng is not None:
            assert set(eng.owned) == owned
        if backend == 'cpu':
            import su2ed_cpu as C
            self.eng = eng if eng is not None else C.SU2CPU(A1, A2, host=host, owned=owned, Stot=Stot, log=log)
            self.xp = np
            self.Em, self.Fm = self.maps.Emat, self.maps.Fmat
            # threaded kernels: E only over its nonzero rows (the representative block entries), F over all compact rows
            Ec = self.Em.tocsr(); nz = np.flatnonzero(np.diff(Ec.indptr) > 0)
            Er = Ec[nz]
            i64 = lambda a: np.ascontiguousarray(a, dtype=np.int64)
            self._E = (len(nz), i64(Er.indptr), i64(Er.indices), np.ascontiguousarray(Er.data), i64(nz))
            Fc = self.Fm.tocsr()
            self._F = (Fc.shape[0], i64(Fc.indptr), i64(Fc.indices), np.ascontiguousarray(Fc.data))
            self._w = np.zeros(host.dim); self._z = np.empty(host.dim)      # w outside the representative blocks is never read
        else:
            import cupy as cp, cupyx.scipy.sparse as cps
            import su2ed_gpu as G
            self.eng = eng if eng is not None else G.SU2GPU(A1, A2, host=host, owned=owned, Stot=Stot, log=log)
            self.xp = cp
            self.Em, self.Fm = cps.csr_matrix(self.maps.Emat), cps.csr_matrix(self.maps.Fmat)
            # E only over its nonzero rows, scattered into a persistent w (a CSR with 4e7 mostly empty rows is slow)
            Ec = self.maps.Emat.tocsr(); nz = np.flatnonzero(np.diff(Ec.indptr) > 0)
            self._Er, self._Erow = cps.csr_matrix(Ec[nz]), cp.asarray(nz)
            self._w = cp.zeros(host.dim)
        self.n = self.maps.n
        self.little, self.irrep = PG.little, irrep
        self.setup_s = time.time() - t0

    def _sync(self):
        if self.xp is not np:
            self.xp.cuda.runtime.deviceSynchronize()

    def matvec(self, c):
        t = getattr(self, 'timing', None)
        if t is None:
            t = self.timing = dict(E=0.0, H=0.0, F=0.0, n=0)
        if self.xp is np:
            import su2ed_cpu as C
            L, P_ = C._lib(), C._p
            c = np.ascontiguousarray(c, dtype=np.float64)
            s0 = time.time(); nr, ip, ix, va, rm = self._E; L.csr_mv(nr, P_(ip), P_(ix), P_(va), P_(c), P_(self._w), P_(rm))
            s1 = time.time(); z = self.eng.matvec(self._w, self._z)
            s2 = time.time(); r = np.empty(self.n); nr, ip, ix, va = self._F; L.csr_mv(nr, P_(ip), P_(ix), P_(va), P_(z), P_(r), None)
            t['E'] += s1 - s0; t['H'] += s2 - s1; t['F'] += time.time() - s2; t['n'] += 1
            return r
        s0 = time.time(); self._w[self._Erow] = self._Er @ c; w = self._w; self._sync()
        s1 = time.time(); z = self.eng.matvec(w); self._sync()
        s2 = time.time(); r = self.Fm @ z; self._sync()
        t['E'] += s1 - s0; t['H'] += s2 - s1; t['F'] += time.time() - s2; t['n'] += 1
        return r

    def lanczos(self, steps=400, tol=1e-12, seed=7, nev=1):
        xp = self.xp
        rng = np.random.default_rng(seed)
        v = xp.asarray(rng.standard_normal(self.n)); v /= xp.linalg.norm(v)
        vp = None; al, be = [], []; b = 0.0; last = None; tm = 0.0
        for it in range(min(steps, self.n)):
            s = time.time(); w = self.matvec(v)
            if xp is not np:
                xp.cuda.runtime.deviceSynchronize()
            tm += time.time() - s
            a = float(xp.dot(v, w)); w = w - a * v
            if vp is not None:
                w = w - b * vp
            al.append(a); b = float(xp.linalg.norm(w)); be.append(b)
            ev = np.linalg.eigvalsh(np.diag(al) + np.diag(be[:-1], 1) + np.diag(be[:-1], -1))[:nev]
            e = ev if nev > 1 else float(ev[0])
            if (last is not None and len(np.atleast_1d(last)) == len(np.atleast_1d(e))
                    and np.max(np.abs(np.atleast_1d(e) - np.atleast_1d(last))) < tol) or b < 1e-12:
                last = e; break
            last = e
            vp, v = v, w / b
        return (list(map(float, last)) if nev > 1 else last), it + 1, tm / (it + 1)

    def ground_state(self, steps=400, tol=1e-12, seed=7):
        """Lowest eigenpair in compact coordinates (Lanczos keeping the Krylov vectors on the host; fine up to ~1e7 x a
        few hundred).  Returns (E, vector, residual |Hv - Ev|, steps)."""
        xp = self.xp
        rng = np.random.default_rng(seed)
        v = xp.asarray(rng.standard_normal(self.n)); v /= xp.linalg.norm(v)
        V, al, be, last = [], [], [], None
        vp, b = None, 0.0
        for it in range(min(steps, self.n)):
            V.append(v)
            w = self.matvec(v)
            a = float(xp.dot(v, w)); w = w - a * v
            if vp is not None:
                w = w - b * vp
            al.append(a); b = float(xp.linalg.norm(w)); be.append(b)
            ev, U = np.linalg.eigh(np.diag(al) + np.diag(be[:-1], 1) + np.diag(be[:-1], -1))
            if (last is not None and abs(ev[0] - last) < tol) or b < 1e-12:
                break
            last = ev[0]
            vp, v = v, w / b
        x = sum(float(U[j, 0]) * V[j] for j in range(len(V)))
        x /= xp.linalg.norm(x)
        r = float(xp.linalg.norm(self.matvec(x) - ev[0] * x))
        return float(ev[0]), x, r, it + 1

    def spectrum(self, start, steps=300):
        """Poles and weights of <start| delta(w - H) |start> from `steps` Lanczos steps (no reorthogonalisation)."""
        xp = self.xp
        W = float(xp.dot(start, start))
        if W == 0.0:
            return W, np.zeros(0), np.zeros(0)
        v = start / np.sqrt(W); vp, b = None, 0.0; al, be = [], []
        for it in range(min(steps, self.n)):
            w = self.matvec(v)
            a = float(xp.dot(v, w)); w = w - a * v
            if vp is not None:
                w = w - b * vp
            al.append(a); b = float(xp.linalg.norm(w)); be.append(b)
            if b < 1e-12:
                break
            vp, v = v, w / b
        ev, U = np.linalg.eigh(np.diag(al) + np.diag(be[:-1], 1) + np.diag(be[:-1], -1))
        return W, ev, W * U[0, :] ** 2


if __name__ == '__main__':
    a = sys.argv[1:]
    A1, A2, St, Kname, irr, backend = (int(a[0]), int(a[1])), (int(a[2]), int(a[3])), int(a[4]), a[5], a[6], a[7]
    steps = int(a[8]) if len(a) > 8 else 400
    ops = a[9].split(',') if len(a) > 9 and a[9] != '-' else None      # subgroup of the little group
    nev = int(a[10]) if len(a) > 10 else 1
    E0 = S.KagomeSU2(A1, A2, Stot=St)
    P = E0.part
    K = P.zero if Kname == 'G' else next(i for i in range(P.nk) if i != P.zero and P.add[i, i] == P.zero)
    AB = AD.AdaptedBasis(E0)
    PG = PGm.PointGroup(S.KagomeSU2(A1, A2, K=K, Stot=St, part=P), log=lambda *x: None)
    if ops is not None:
        PG.little = ops
    tab = E0.cl.irrep_table(P.ks[K], PG.little)
    names = list(tab) if irr == 'all' else irr.split(',')
    eng = None
    for name in names:
        chars = tab[name]
        if any(abs(complex(chars[g]).imag) > 1e-12 for g in PG.little):
            print(json.dumps(dict(irrep=name, skipped='complex characters'))); continue
        t0 = time.time()
        M = SU2Sym(A1, A2, K, St, name, backend=backend, part=P, AB=AB, eng=eng, ops=ops)
        eng = M.eng
        if M.n == 0:
            print(json.dumps(dict(irrep=name, n=0))); continue
        e, it, tstep = M.lanczos(steps=steps, nev=nev)
        print(json.dumps(dict(cluster=[A1, A2], S=St, K=Kname, little=PG.little, irrep=name, n=M.n, dim=M.maps.dim,
                              orbits=M.maps.orbits, E0=e, steps=it, product_s=round(tstep, 4),
                              split_s={k: round(v / M.timing['n'], 4) for k, v in M.timing.items() if k != 'n'},
                              maps_s=round(M.maps.setup_s, 1), setup_s=round(M.setup_s, 1),
                              total_s=round(time.time() - t0, 1))), flush=True)
