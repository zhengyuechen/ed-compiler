#!/usr/bin/env python3
"""Point-group sectors of su2ed with structured expansion and fold (no per-entry index arrays), CPU back end.

Stored coordinates: the whole representative block group of every orbit of base labels (all t12, all entries), times
sqrt(orbit size) -- "redundant" coordinates: entries of a block with a stabiliser that are related by the stabiliser are
all kept (36d Gamma: 4,349,483 numbers for the 3,319,551-dimensional A1 sector; 48 M S=1 1.10x).  Every vector that the
product returns lies in the symmetric subspace (the fold sums over the whole group), so a Lanczos run started in it stays
there; on it the inner product is the plain dot product, and the operator equals the compact J^T H J (su2ed_symprod).

  expand:  w[rep block] = v / (sqrt(size) |Stab|)                    (input of the restricted planned product)
  fold:    v'[o][t12', i'] = sqrt(size) sum_g chi(g) sum_t12 R_g[t12', t12] s_g(i') z[g^-1 b0, t12][pinv_g(i')]
           (gather over the group; tables: per (g, part, spin, momentum) the inverse index permutation and the sign)
Memory besides the plan: the tables (|G| x 3 x number of multiplets) and one descriptor per (orbit, g).

    python explore/su2ed/su2ed_symfast.py A1x A1y A2x A2y S Kname irreps [steps] [ops]"""
import sys, os, time, json, ctypes
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', '..', 'src'))
import edc
import su2ed_proto as S
import su2ed_pg as PGm
import su2ed_adapt as AD
import su2ed_sym as SY

_SRC = r'''
#include <stdint.h>
#include <omp.h>
/* fold: tasks (orbit, entry range); for each output entry of the representative block group, the sum over the group
   descriptors of chi * sign * (R z_src)[pinv(entry)].  accumulate: v += (chunked use), else v = . */
void sym_fold(int64_t ntask, const int64_t* t_orb, const int64_t* t_lo, const int64_t* t_hi,
              const int64_t* optr, const int64_t* odims, const int64_t* on12, const int64_t* ovoff, const double* oscale,
              const int32_t* dsig, const int64_t* dtab, const int64_t* dsrc, const int64_t* dR, const double* dchi,
              const int32_t* pinv, const double* psgn, const double* Rpool, int n12max,
              const double* z, double* v, int accumulate) {
    #pragma omp parallel for schedule(dynamic, 1)
    for (int64_t t = 0; t < ntask; t++) {
        int64_t o = t_orb[t];
        int64_t m0 = odims[3 * o], m1 = odims[3 * o + 1], m2 = odims[3 * o + 2], ne = m0 * m1 * m2;
        int64_t n12 = on12[o];
        double acc[8];
        for (int64_t e = t_lo[t]; e < t_hi[t]; e++) {
            int64_t ip[3]; ip[2] = e % m2; ip[1] = (e / m2) % m1; ip[0] = e / (m1 * m2);
            for (int64_t j = 0; j < n12; j++) acc[j] = 0.0;
            for (int64_t d = optr[o]; d < optr[o + 1]; d++) {
                /* source axis a holds output axis sig[a]: index pinv(ip[sig[a]]), dims of the source block mb[a] = m[sig[a]] */
                const int32_t* sg = dsig + 3 * d; const int64_t* tb = dtab + 3 * d;
                int64_t mb1 = odims[3 * o + sg[1]], mb2 = odims[3 * o + sg[2]];
                int64_t i0 = pinv[tb[0] + ip[sg[0]]], i1 = pinv[tb[1] + ip[sg[1]]], i2 = pinv[tb[2] + ip[sg[2]]];
                double s = dchi[d] * psgn[tb[0] + ip[sg[0]]] * psgn[tb[1] + ip[sg[1]]] * psgn[tb[2] + ip[sg[2]]];
                int64_t flat = (i0 * mb1 + i1) * mb2 + i2;
                const double* R = Rpool + dR[d];
                for (int64_t j = 0; j < n12; j++) {
                    double zj = s * z[dsrc[d * n12max + j] + flat];
                    for (int64_t jp = 0; jp < n12; jp++) acc[jp] += R[jp * n12 + j] * zj;
                }
            }
            double sc = oscale[o];
            for (int64_t jp = 0; jp < n12; jp++) {
                double* dst = v + ovoff[o] + jp * ne + e;
                if (accumulate) *dst += sc * acc[jp]; else *dst = sc * acc[jp];
            }
        }
    }
}
/* expand: w[block j of orbit o] = v[orbit o, t12 j] * f[o] */
void sym_expand(int64_t ntask, const int64_t* t_orb, const int64_t* t_lo, const int64_t* t_hi, const int64_t* odims,
                const int64_t* on12, const int64_t* ovoff, const double* ofac, const int64_t* oblk, int n12max,
                const double* v, double* w) {
    #pragma omp parallel for schedule(dynamic, 1)
    for (int64_t t = 0; t < ntask; t++) {
        int64_t o = t_orb[t], ne = odims[3 * o] * odims[3 * o + 1] * odims[3 * o + 2];
        double f = ofac[o];
        for (int64_t j = 0; j < on12[o]; j++) {
            const double* src = v + ovoff[o] + j * ne; double* dst = w + oblk[o * n12max + j];
            for (int64_t e = t_lo[t]; e < t_hi[t]; e++) dst[e] = f * src[e];
        }
    }
}
'''
_LIB = None


def _lib():
    global _LIB
    if _LIB is None:
        lib, _, _ = edc.compile_source(_SRC, tag='su2sym')
        P, I64 = ctypes.c_void_p, ctypes.c_int64
        lib.sym_fold.argtypes = [I64, P, P, P] + [P] * 5 + [P] * 5 + [P, P, P, ctypes.c_int, P, P, ctypes.c_int]
        lib.sym_expand.argtypes = [I64, P, P, P, P, P, P, P, P, ctypes.c_int, P, P]
        _LIB = lib
    return _LIB


def _p(a):
    return a.ctypes.data if a is not None else None


class SymBlocks:
    """Orbits, redundant stored layout, tables and fold descriptors of one 1D irrep (real characters)."""

    def __init__(self, E, AB, chars, PG, task_entries=1 << 15, log=print):
        t0 = time.time()
        G = PG.little
        chi = {g: float(complex(chars[g]).real) for g in G}
        assert all(abs(complex(chars[g]).imag) < 1e-12 for g in G), 'complex characters'
        BA = SY.BlockAction(E, AB, PG)
        P = E.part
        bases = {}
        for bi, (lab, sh, o) in enumerate(E.blocks):
            bases.setdefault(lab[:3], {})[lab[3]] = bi
        # tables per (g, part, spin, momentum): inverse permutation and sign, indexed by the output (image) index
        tab_off, pinv, psgn, tot = {}, [], [], 0
        def table(g, a, t, k):
            nonlocal tot
            key = (g, a, t, k)
            if key not in tab_off:
                kk, p, s = BA.mono_k(g, a, t, k)
                inv = np.empty(len(p), np.int32); inv[p] = np.arange(len(p), dtype=np.int32)
                sg = np.empty(len(p)); sg[p] = s
                tab_off[key] = tot; pinv.append(inv); psgn.append(sg); tot += len(p)
            return tab_off[key]
        Rpool, Roff = [], {}
        orb_rep, odims, on12, ovoff, oscale, ofac, oblk, optr = [], [], [], [], [], [], [], [0]
        dsig, dtab, dsrc, dR, dchi = [], [], [], [], []
        n12max = max(len(S.couplings(*(b[a][0] for a in range(3)), E.tS)) for b in bases)
        seen, off, rep_blocks = set(), 0, []
        for b0 in sorted(bases):
            if b0 in seen:
                continue
            members = sorted({BA.image(g, b0) for g in G})
            seen.update(members)
            stab = [h for h in G if BA.image(h, b0) == b0]
            t12s = S.couplings(*(b0[a][0] for a in range(3)), E.tS)
            n12 = len(t12s)
            dims = E.blocks[bases[b0][t12s[0]]][1]
            ne = int(np.prod(dims))
            blk = [int(E.blocks[bases[b0][t]][2]) for t in t12s]
            rep_blocks += [bases[b0][t] for t in t12s]
            orb_rep.append(b0); odims.append(dims); on12.append(n12); ovoff.append(off); off += n12 * ne
            oscale.append(np.sqrt(len(members))); ofac.append(1.0 / (np.sqrt(len(members)) * len(stab)))
            oblk.append(blk + [-1] * (n12max - n12))
            for g in G:
                for b in members:
                    if BA.image(g, b) != b0:
                        continue
                    t12b, t12o, R = BA.recouple(g, b)
                    assert t12o == t12s
                    sig = PG.maps[g][0]
                    dsig.append([int(sig[a]) for a in range(3)])
                    dtab.append([table(g, a, b[a][0], b[a][1]) for a in range(3)])
                    src = [int(E.blocks[bases[b][t]][2]) for t in t12b]
                    dsrc.append(src + [-1] * (n12max - n12))
                    key = R.tobytes()
                    if key not in Roff:
                        Roff[key] = sum(r.size for r in Rpool); Rpool.append(np.ascontiguousarray(R).ravel())
                    dR.append(Roff[key]); dchi.append(chi[g])
            optr.append(len(dsig))
        i64 = lambda a: np.ascontiguousarray(np.asarray(a, np.int64))
        self.n, self.norb = off, len(orb_rep)
        self.optr, self.odims, self.on12, self.ovoff = i64(optr), i64(np.asarray(odims).reshape(-1)), i64(on12), i64(ovoff)
        self.oscale, self.ofac, self.oblk = np.asarray(oscale), np.asarray(ofac), i64(np.asarray(oblk).reshape(-1))
        self.dsig = np.ascontiguousarray(np.asarray(dsig, np.int32).reshape(-1))
        self.dtab, self.dsrc, self.dR, self.dchi = i64(np.asarray(dtab).reshape(-1)), i64(np.asarray(dsrc).reshape(-1)), i64(dR), np.asarray(dchi)
        self.pinv, self.psgn = np.ascontiguousarray(np.concatenate(pinv)), np.ascontiguousarray(np.concatenate(psgn))
        self.Rpool, self.n12max = np.ascontiguousarray(np.concatenate(Rpool)), n12max
        assert n12max <= 8
        # tasks: (orbit, entry range) of at most task_entries entries
        to, tl, th = [], [], []
        for o, d in enumerate(odims):
            ne = int(np.prod(d))
            for lo in range(0, ne, task_entries):
                to.append(o); tl.append(lo); th.append(min(ne, lo + task_entries))
        self.t_orb, self.t_lo, self.t_hi = i64(to), i64(tl), i64(th)
        self.rep_blocks = sorted(rep_blocks)
        self.setup_s = time.time() - t0
        log(f'symmetric blocks: {self.norb} orbits, {self.n:,} stored numbers (redundant), {len(dchi):,} fold descriptors, '
            f'tables {tot:,} entries, {len(self.t_orb):,} tasks; {self.setup_s:.1f} s')

    def fold(self, z, v, accumulate=False):
        assert z.flags.c_contiguous and v.flags.c_contiguous and z.dtype == np.float64 and v.dtype == np.float64
        _lib().sym_fold(len(self.t_orb), _p(self.t_orb), _p(self.t_lo), _p(self.t_hi), _p(self.optr), _p(self.odims),
                        _p(self.on12), _p(self.ovoff), _p(self.oscale), _p(self.dsig), _p(self.dtab), _p(self.dsrc), _p(self.dR),
                        _p(self.dchi), _p(self.pinv), _p(self.psgn), _p(self.Rpool), self.n12max, _p(z), _p(v), int(accumulate))

    def expand(self, v, w):
        assert v.flags.c_contiguous and w.flags.c_contiguous and v.dtype == np.float64 and w.dtype == np.float64
        _lib().sym_expand(len(self.t_orb), _p(self.t_orb), _p(self.t_lo), _p(self.t_hi), _p(self.odims), _p(self.on12),
                          _p(self.ovoff), _p(self.ofac), _p(self.oblk), self.n12max, _p(v), _p(w))


class SU2SymFast:
    """H on one point-group sector in redundant coordinates; product by the planned CPU engine with representative inputs."""

    def __init__(self, A1, A2, K, Stot, irrep, part=None, AB=None, eng=None, ops=None, log=print):
        import su2ed_cpu as C
        t0 = time.time()
        E0 = S.KagomeSU2(A1, A2, Stot=Stot, part=part)
        P = E0.part
        self.AB = AB = AB if AB is not None else AD.AdaptedBasis(E0, log=log)
        host = eng.host if eng is not None else S.KagomeSU2(A1, A2, K=K, Stot=Stot, part=P, Apart=AB.reduced())
        PG = PGm.PointGroup(host, log=lambda *x: None)
        if ops is not None:
            assert ops[0] == 'E' and set(ops) <= set(PG.little), ops
            PG.little = list(ops)
        self.little = PG.little
        chars = host.cl.irrep_table(P.ks[K], PG.little)[irrep]
        self.B = SymBlocks(host, AB, chars, PG, log=log)
        owned = set(self.B.rep_blocks)
        if eng is not None:
            assert set(eng.owned) == owned
        self.eng = eng if eng is not None else C.SU2CPU(A1, A2, host=host, owned=owned, Stot=Stot, log=log)
        self.n = self.B.n
        self._w = np.zeros(host.dim); self._z = np.empty(host.dim)
        self.timing = dict(E=0.0, H=0.0, F=0.0, n=0)
        self.setup_s = time.time() - t0

    def matvec(self, v, out=None):
        t = self.timing
        v = np.ascontiguousarray(v, dtype=np.float64)
        s0 = time.time(); self.B.expand(v, self._w)
        s1 = time.time(); z = self.eng.matvec(self._w, self._z)
        s2 = time.time()
        out = np.empty(self.n) if out is None else out
        self.B.fold(z, out)
        t['E'] += s1 - s0; t['H'] += s2 - s1; t['F'] += time.time() - s2; t['n'] += 1
        return out

    def symmetric(self, v):
        """The projection of v onto the symmetric subspace (fold of the expanded v, no Hamiltonian): one product-free pass."""
        self.B.expand(np.ascontiguousarray(v, dtype=np.float64), self._w)
        out = np.empty(self.n); self.B.fold(self._w, out)
        return out

    def lanczos(self, steps=400, tol=1e-12, seed=7):
        rng = np.random.default_rng(seed)
        v = self.symmetric(rng.standard_normal(self.n)); v /= np.linalg.norm(v)
        vp, b, al, be, last = None, 0.0, [], [], None
        for it in range(steps):
            w = self.matvec(v)
            a = float(v @ w); w -= a * v
            if vp is not None:
                w -= b * vp
            al.append(a); b = float(np.linalg.norm(w)); be.append(b)
            e = float(np.linalg.eigvalsh(np.diag(al) + np.diag(be[:-1], 1) + np.diag(be[:-1], -1))[0])
            if (last is not None and abs(e - last) < tol) or b < 1e-12:
                last = e; break
            last = e
            vp, v = v, w / b
        return last, it + 1


if __name__ == '__main__':
    a = sys.argv[1:]
    A1, A2, St, Kname, irr = (int(a[0]), int(a[1])), (int(a[2]), int(a[3])), int(a[4]), a[5], a[6]
    steps = int(a[7]) if len(a) > 7 else 400
    ops = a[8].split(',') if len(a) > 8 else None
    E0 = S.KagomeSU2(A1, A2, Stot=St); P = E0.part
    K = P.zero if Kname == 'G' else next(i for i in range(P.nk) if i != P.zero and P.add[i, i] == P.zero)
    AB = AD.AdaptedBasis(E0)
    eng = None
    for name in irr.split(','):
        t0 = time.time()
        M = SU2SymFast(A1, A2, K, St, name, part=P, AB=AB, eng=eng, ops=ops)
        eng = M.eng
        e, it = M.lanczos(steps=steps)
        tm = {k: round(v / M.timing['n'], 4) for k, v in M.timing.items() if k != 'n'}
        print(json.dumps(dict(cluster=[A1, A2], S=St, K=Kname, little=M.little, irrep=name, stored=M.n, E0=e, steps=it,
                              split_s=tm, product_s=round(sum(tm.values()), 4), blocks_s=round(M.B.setup_s, 1),
                              setup_s=round(M.setup_s, 1), total_s=round(time.time() - t0, 1))), flush=True)
