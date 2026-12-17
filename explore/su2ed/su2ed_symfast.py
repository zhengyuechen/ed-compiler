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
from scipy.linalg import eigvalsh_tridiagonal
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
void sym_fold(int64_t ntask, const int64_t* __restrict__ t_orb, const int64_t* __restrict__ t_lo, const int64_t* __restrict__ t_hi,
              const int64_t* __restrict__ optr, const int64_t* __restrict__ odims, const int64_t* __restrict__ on12, const int64_t* __restrict__ ovoff, const double* __restrict__ oscale,
              const int32_t* __restrict__ dsig, const int64_t* __restrict__ dtab, const int64_t* __restrict__ dsrc, const int64_t* __restrict__ dR, const double* __restrict__ dchi,
              const int32_t* __restrict__ pinv, const double* __restrict__ psgn, const double* __restrict__ Rpool, int n12max,
              const double* __restrict__ z, double* __restrict__ v, int accumulate, int l0, int l1, int l2) {
    /* z blocks stored with their axes in the order (l0, l1, l2) (identity: canonical; (a, c, b): pair layout).
       Row by row along the last output axis: per descriptor the two fixed source indices, the sign of the fixed part and
       the stride of the moving source axis are computed once per row. */
    const int lay[3] = {l0, l1, l2};
    #pragma omp parallel
    {
        double accbuf[8 * 512];
        double ztmp[512];
        #pragma omp for schedule(dynamic, 1)
        for (int64_t t = 0; t < ntask; t++) {
            int64_t o = t_orb[t];
            int64_t m0 = odims[3 * o], m1 = odims[3 * o + 1], m2 = odims[3 * o + 2], ne = m0 * m1 * m2;
            int64_t n12 = on12[o];
            double sc = oscale[o];
            int64_t e0 = t_lo[t], e1 = t_hi[t];
            if (e0 >= e1) continue;
            int64_t ip0 = e0 / (m1 * m2), rem = e0 - ip0 * (m1 * m2);
            int64_t ip1 = rem / m2, ip2s = rem - ip1 * m2;
            while (e0 < e1) {
                int64_t n = m2 - ip2s; if (e0 + n > e1) n = e1 - e0; if (n > 512) n = 512;
                int64_t ipf[3] = {ip0, ip1, 0};
                for (int64_t i = 0; i < n12 * n; i++) accbuf[i] = 0.0;
                for (int64_t d = optr[o]; d < optr[o + 1]; d++) {
                    const int32_t* sg = dsig + 3 * d; const int64_t* tb = dtab + 3 * d;
                    int64_t mb[3] = {odims[3 * o + sg[0]], odims[3 * o + sg[1]], odims[3 * o + sg[2]]};
                    int a2 = (sg[0] == 2) ? 0 : ((sg[1] == 2) ? 1 : 2);
                    int64_t ii[3]; double s = dchi[d];
                    for (int a = 0; a < 3; a++) {
                        if (a == a2) { ii[a] = 0; continue; }
                        int64_t idx = tb[a] + ipf[sg[a]];
                        ii[a] = pinv[idx]; s *= psgn[idx];
                    }
                    int64_t base = (ii[lay[0]] * mb[lay[1]] + ii[lay[1]]) * mb[lay[2]] + ii[lay[2]];
                    int64_t stride = (lay[2] == a2) ? 1 : ((lay[1] == a2) ? mb[lay[2]] : mb[lay[1]] * mb[lay[2]]);
                    const int32_t* __restrict__ pv = pinv + tb[a2] + ip2s;
                    const double* __restrict__ ps = psgn + tb[a2] + ip2s;
                    const double* __restrict__ R = Rpool + dR[d];
                    for (int64_t j = 0; j < n12; j++) {
                        const double* __restrict__ zb = z + dsrc[d * n12max + j] + base;
                        if (n12 == 1) {
                            double* __restrict__ acc = accbuf; double f = s * R[0];
                            if (stride == 1) {
                                for (int64_t i = 0; i < n; i++) acc[i] += f * ps[i] * zb[pv[i]];
                            } else {
                                for (int64_t i = 0; i < n; i++) acc[i] += f * ps[i] * zb[pv[i] * stride];
                            }
                        } else {
                            if (stride == 1) {
                                for (int64_t i = 0; i < n; i++) ztmp[i] = s * ps[i] * zb[pv[i]];
                            } else {
                                for (int64_t i = 0; i < n; i++) ztmp[i] = s * ps[i] * zb[pv[i] * stride];
                            }
                            for (int64_t jp = 0; jp < n12; jp++) {
                                double r = R[jp * n12 + j];
                                double* __restrict__ acc = accbuf + jp * n;
                                for (int64_t i = 0; i < n; i++) acc[i] += r * ztmp[i];
                            }
                        }
                    }
                }
                for (int64_t jp = 0; jp < n12; jp++) {
                    double* __restrict__ dst = v + ovoff[o] + jp * ne + e0; const double* __restrict__ acc = accbuf + jp * n;
                    if (accumulate) { for (int64_t i = 0; i < n; i++) dst[i] += sc * acc[i]; }
                    else { for (int64_t i = 0; i < n; i++) dst[i] = sc * acc[i]; }
                }
                e0 += n; ip2s += n;
                if (ip2s == m2) { ip2s = 0; ip1++; if (ip1 == m1) { ip1 = 0; ip0++; } }
            }
        }
    }
}
/* out[orbit o] += d[o] v[orbit o] (q = 0 terms; one value per orbit) */
void sym_diag(int64_t ntask, const int64_t* __restrict__ t_orb, const int64_t* __restrict__ t_lo, const int64_t* __restrict__ t_hi, const int64_t* __restrict__ odims,
              const int64_t* __restrict__ on12, const int64_t* __restrict__ ovoff, const double* __restrict__ dorb, const double* __restrict__ v, double* __restrict__ out) {
    #pragma omp parallel for schedule(dynamic, 1)
    for (int64_t t = 0; t < ntask; t++) {
        int64_t o = t_orb[t], ne = odims[3 * o] * odims[3 * o + 1] * odims[3 * o + 2]; double d = dorb[o];
        for (int64_t j = 0; j < on12[o]; j++) {
            const double* __restrict__ a = v + ovoff[o] + j * ne; double* __restrict__ b = out + ovoff[o] + j * ne;
            for (int64_t e = t_lo[t]; e < t_hi[t]; e++) b[e] += d * a[e];
        }
    }
}
/* expand: w[block j of orbit o] = v[orbit o, t12 j] * f[o] */
void sym_expand(int64_t ntask, const int64_t* __restrict__ t_orb, const int64_t* __restrict__ t_lo, const int64_t* __restrict__ t_hi, const int64_t* __restrict__ odims,
                const int64_t* __restrict__ on12, const int64_t* __restrict__ ovoff, const double* __restrict__ ofac, const int64_t* __restrict__ oblk, int n12max,
                const double* __restrict__ v, double* __restrict__ w, int l0, int l1, int l2) {
    /* w blocks written with their axes in the order (l0, l1, l2) */
    #pragma omp parallel for schedule(dynamic, 1)
    for (int64_t t = 0; t < ntask; t++) {
        int64_t o = t_orb[t], m[3] = {odims[3 * o], odims[3 * o + 1], odims[3 * o + 2]}, ne = m[0] * m[1] * m[2];
        double f = ofac[o];
        int ident = (l0 == 0 && l1 == 1 && l2 == 2);
        int64_t ds[3]; ds[l0] = m[l1] * m[l2]; ds[l1] = m[l2]; ds[l2] = 1;
        int64_t lo = t_lo[t], hi = t_hi[t];
        if (lo >= hi) continue;
        for (int64_t j = 0; j < on12[o]; j++) {
            const double* __restrict__ src = v + ovoff[o] + j * ne; double* __restrict__ dst = w + oblk[o * n12max + j];
            if (ident) { for (int64_t e = lo; e < hi; e++) dst[e] = f * src[e]; continue; }
            int64_t i0 = lo / (m[1] * m[2]), rem = lo - i0 * (m[1] * m[2]);
            int64_t i1 = rem / m[2], i2 = rem - i1 * m[2];
            int64_t e = lo, d0 = i0 * ds[0] + i1 * ds[1] + i2 * ds[2];
            int64_t s2 = ds[2];
            while (e < hi) {
                int64_t n = m[2] - i2; if (e + n > hi) n = hi - e;
                const double* __restrict__ sp = src + e; double* __restrict__ dp = dst + d0;
                if (s2 == 1) { for (int64_t k = 0; k < n; k++) dp[k] = f * sp[k]; }
                else { for (int64_t k = 0; k < n; k++) dp[k * s2] = f * sp[k]; }
                e += n; i2 += n; d0 += n * s2;
                if (i2 == m[2]) { i2 = 0; i1++; d0 = i0 * ds[0] + i1 * ds[1]; if (i1 == m[1]) { i1 = 0; i0++; d0 = i0 * ds[0]; } }
            }
        }
    }
}
double sym_dot(int64_t n, const double* __restrict__ v, const double* __restrict__ w) {
    double s = 0.0;
    #pragma omp parallel for reduction(+:s) schedule(static)
    for (int64_t i = 0; i < n; i++) s += v[i] * w[i];
    return s;
}
double sym_axpy_nrm2(int64_t n, const double* __restrict__ v, double* __restrict__ w, const double* __restrict__ vp, double a, double b) {
    double s = 0.0;
    if (vp) {
        #pragma omp parallel for reduction(+:s) schedule(static)
        for (int64_t i = 0; i < n; i++) { double r = w[i] - a * v[i] - b * vp[i]; w[i] = r; s += r * r; }
    } else {
        #pragma omp parallel for reduction(+:s) schedule(static)
        for (int64_t i = 0; i < n; i++) { double r = w[i] - a * v[i]; w[i] = r; s += r * r; }
    }
    return s;
}
void sym_scale2(int64_t n, const double* __restrict__ w, double* __restrict__ v, double invb) {
    #pragma omp parallel for schedule(static)
    for (int64_t i = 0; i < n; i++) v[i] = invb * w[i];
}
'''
_CUSRC_BODY = r"""
typedef long long i64;
extern "C" __global__ void sym_fold(const i64* t_orb, const i64* t_lo, const i64* t_hi, const i64* optr, const i64* odims,
        const i64* on12, const i64* ovoff, const double* oscale, const int* dsig, const i64* dtab, const i64* dsrc,
        const i64* dR, const double* dchi, const int* pinv, const double* psgn, const double* Rpool, int n12max,
        const VT* z, VT* v, int accumulate, int l0, int l1, int l2) {
    i64 t = blockIdx.x, o = t_orb[t];
    i64 m0 = odims[3 * o], m1 = odims[3 * o + 1], m2 = odims[3 * o + 2], ne = m0 * m1 * m2, n12 = on12[o];
    double sc = oscale[o];
    for (i64 e = t_lo[t] + threadIdx.x; e < t_hi[t]; e += blockDim.x) {
        i64 ip[3]; ip[2] = e % m2; ip[1] = (e / m2) % m1; ip[0] = e / (m1 * m2);
        double acc[8];
        for (int j = 0; j < 8; j++) acc[j] = 0.0;
        for (i64 d = optr[o]; d < optr[o + 1]; d++) {
            const int* sg = dsig + 3 * d; const i64* tb = dtab + 3 * d;
            i64 mb[3] = {odims[3 * o + sg[0]], odims[3 * o + sg[1]], odims[3 * o + sg[2]]};
            i64 ii[3] = {pinv[tb[0] + ip[sg[0]]], pinv[tb[1] + ip[sg[1]]], pinv[tb[2] + ip[sg[2]]]};
            double s = dchi[d] * psgn[tb[0] + ip[sg[0]]] * psgn[tb[1] + ip[sg[1]]] * psgn[tb[2] + ip[sg[2]]];
            i64 flat = (ii[l0] * mb[l1] + ii[l1]) * mb[l2] + ii[l2];
            const double* R = Rpool + dR[d];
            for (i64 j = 0; j < n12; j++) {
                double zj = s * (double)z[dsrc[d * n12max + j] + flat];
                for (i64 jp = 0; jp < n12; jp++) acc[jp] += R[jp * n12 + j] * zj;
            }
        }
        for (i64 jp = 0; jp < n12; jp++) {
            VT* dst = v + ovoff[o] + jp * ne + e;
            if (accumulate) *dst = (VT)((double)(*dst) + sc * acc[jp]); else *dst = (VT)(sc * acc[jp]);
        }
    }
}
extern "C" __global__ void sym_diag(const i64* t_orb, const i64* t_lo, const i64* t_hi, const i64* odims, const i64* on12,
        const i64* ovoff, const double* dorb, const VT* v, VT* out) {
    i64 t = blockIdx.x, o = t_orb[t], ne = odims[3 * o] * odims[3 * o + 1] * odims[3 * o + 2];
    double d = dorb[o];
    for (i64 e = t_lo[t] + threadIdx.x; e < t_hi[t]; e += blockDim.x)
        for (i64 j = 0; j < on12[o]; j++) {
            i64 idx = ovoff[o] + j * ne + e;
            out[idx] = (VT)((double)out[idx] + d * (double)v[idx]);
        }
}
extern "C" __global__ void sym_expand(const i64* t_orb, const i64* t_lo, const i64* t_hi, const i64* odims, const i64* on12,
        const i64* ovoff, const double* ofac, const i64* oblk, int n12max, const VT* v, VT* w, int l0, int l1, int l2) {
    i64 t = blockIdx.x, o = t_orb[t];
    i64 m[3] = {odims[3 * o], odims[3 * o + 1], odims[3 * o + 2]}, ne = m[0] * m[1] * m[2];
    double f = ofac[o];
    for (i64 e = t_lo[t] + threadIdx.x; e < t_hi[t]; e += blockDim.x) {
        i64 ip[3]; ip[2] = e % m[2]; ip[1] = (e / m[2]) % m[1]; ip[0] = e / (m[1] * m[2]);
        i64 dj = (ip[l0] * m[l1] + ip[l1]) * m[l2] + ip[l2];
        for (i64 j = 0; j < on12[o]; j++) w[oblk[o * n12max + j] + dj] = (VT)(f * (double)v[ovoff[o] + j * ne + e]);
    }
}
"""
_CUK = None
_CUK_MAP = {}


def _cuk(fp32=False):
    global _CUK
    import cupy as cp
    dev = cp.cuda.runtime.getDevice()
    key = (dev, bool(fp32))
    if key not in _CUK_MAP:
        T = 'float' if fp32 else 'double'
        mod = cp.RawModule(code=f'typedef {T} VT;\n' + _CUSRC_BODY)
        _CUK_MAP[key] = (mod.get_function('sym_fold'), mod.get_function('sym_expand'), mod.get_function('sym_diag'))
    if not fp32:
        _CUK = _CUK_MAP[key]
    return _CUK_MAP[key]


_LIB = None


def _lib():
    global _LIB
    if _LIB is None:
        lib, _, _ = edc.compile_source(_SRC, tag='su2sym')
        P, I64, D = ctypes.c_void_p, ctypes.c_int64, ctypes.c_double
        C = ctypes.c_int
        lib.sym_fold.argtypes = [I64, P, P, P] + [P] * 5 + [P] * 5 + [P, P, P, C, P, P, C, C, C, C]
        lib.sym_expand.argtypes = [I64, P, P, P, P, P, P, P, P, C, P, P, C, C, C]
        lib.sym_diag.argtypes = [I64, P, P, P, P, P, P, P, P, P]
        lib.sym_dot.argtypes = [I64, P, P]; lib.sym_dot.restype = D
        lib.sym_axpy_nrm2.argtypes = [I64, P, P, P, D, D]; lib.sym_axpy_nrm2.restype = D
        lib.sym_scale2.argtypes = [I64, P, P, D]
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
        dsig, dtab, dsrc, dR, dchi, dsrcb, oblkb = [], [], [], [], [], [], []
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
            oblkb.append([bases[b0][t] for t in t12s] + [-1] * (n12max - n12))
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
                    dsrcb.append([bases[b][t] for t in t12b] + [-1] * (n12max - n12))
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
        self.dsrcb = np.asarray(dsrcb, np.int64).reshape(-1, n12max)        # block indices (multi-card layouts)
        self.oblkb = np.asarray(oblkb, np.int64).reshape(-1, n12max)
        assert n12max <= 8
        # tasks: (orbit, entry range) of at most task_entries entries
        to, tl, th = [], [], []
        for o, d in enumerate(odims):
            ne = int(np.prod(d))
            for lo in range(0, ne, task_entries):
                to.append(o); tl.append(lo); th.append(min(ne, lo + task_entries))
        self.t_orb, self.t_lo, self.t_hi = i64(to), i64(tl), i64(th)
        self.rep_blocks = sorted(rep_blocks)
        dq = E.q0_diag()                                     # q = 0 diagonal per block (None if not applicable)
        self.dorb = None if dq is None else np.ascontiguousarray([dq[bases[b][min(bases[b])]] for b in orb_rep])
        self.setup_s = time.time() - t0
        log(f'symmetric blocks: {self.norb} orbits, {self.n:,} stored numbers (redundant), {len(dchi):,} fold descriptors, '
            f'tables {tot:,} entries, {len(self.t_orb):,} tasks; {self.setup_s:.1f} s')

    def to_device(self):
        """Copies of the descriptor arrays on the current GPU (for fold_gpu / expand_gpu)."""
        import cupy as cp
        names = ('t_orb', 't_lo', 't_hi', 'optr', 'odims', 'on12', 'ovoff', 'oscale', 'ofac', 'oblk', 'dsig', 'dtab', 'dsrc',
                 'dR', 'dchi', 'pinv', 'psgn', 'Rpool') + (('dorb',) if self.dorb is not None else ())
        self.dev = {k: cp.asarray(getattr(self, k)) for k in names}
        return self

    def fold_gpu(self, z, v, accumulate=False, layout=(0, 1, 2)):
        import cupy as cp
        d = self.dev; I = np.int32
        _cuk()[0]((len(self.t_orb),), (256,), (d['t_orb'], d['t_lo'], d['t_hi'], d['optr'], d['odims'], d['on12'], d['ovoff'],
                  d['oscale'], d['dsig'], d['dtab'], d['dsrc'], d['dR'], d['dchi'], d['pinv'], d['psgn'], d['Rpool'], I(self.n12max),
                  z, v, I(accumulate), I(layout[0]), I(layout[1]), I(layout[2])))

    def expand_gpu(self, v, w, layout=(0, 1, 2)):
        d = self.dev; I = np.int32
        _cuk()[1]((len(self.t_orb),), (256,), (d['t_orb'], d['t_lo'], d['t_hi'], d['odims'], d['on12'], d['ovoff'], d['ofac'],
                  d['oblk'], I(self.n12max), v, w, I(layout[0]), I(layout[1]), I(layout[2])))

    def fold(self, z, v, accumulate=False, layout=(0, 1, 2)):
        """v (=, or += with accumulate) the fold of z; z blocks with axes in the order `layout` (pair layout (a, c, b))."""
        assert z.flags.c_contiguous and v.flags.c_contiguous and z.dtype == np.float64 and v.dtype == np.float64
        _lib().sym_fold(len(self.t_orb), _p(self.t_orb), _p(self.t_lo), _p(self.t_hi), _p(self.optr), _p(self.odims),
                        _p(self.on12), _p(self.ovoff), _p(self.oscale), _p(self.dsig), _p(self.dtab), _p(self.dsrc), _p(self.dR),
                        _p(self.dchi), _p(self.pinv), _p(self.psgn), _p(self.Rpool), self.n12max, _p(z), _p(v), int(accumulate),
                        *layout)

    def diag(self, v, out):
        _lib().sym_diag(len(self.t_orb), _p(self.t_orb), _p(self.t_lo), _p(self.t_hi), _p(self.odims), _p(self.on12),
                        _p(self.ovoff), _p(self.dorb), _p(v), _p(out))

    def diag_gpu(self, v, out):
        d = self.dev
        _cuk()[2]((len(self.t_orb),), (256,), (d['t_orb'], d['t_lo'], d['t_hi'], d['odims'], d['on12'], d['ovoff'], d['dorb'], v, out))

    def expand(self, v, w, layout=(0, 1, 2)):
        """Representative blocks of w (axes in the order `layout`) from v; other blocks untouched."""
        assert v.flags.c_contiguous and w.flags.c_contiguous and v.dtype == np.float64 and w.dtype == np.float64
        _lib().sym_expand(len(self.t_orb), _p(self.t_orb), _p(self.t_lo), _p(self.t_hi), _p(self.odims), _p(self.on12),
                          _p(self.ovoff), _p(self.ofac), _p(self.oblk), self.n12max, _p(v), _p(w), *layout)


class SU2SymFast:
    """H on one point-group sector in redundant coordinates; product by the planned CPU engine with representative inputs."""

    def __init__(self, A1, A2, K, Stot, irrep, part=None, AB=None, eng=None, ops=None, log=print, backend='cpu', q0=None, orient=None, J2=0.0, profile=True):
        t0 = time.time()
        self.backend = backend
        self.profile = profile
        if eng is not None and getattr(eng.host, 'J2', 0.) != J2:
            raise ValueError('a change in J2 requires a new Hamiltonian plan')
        self.q0 = os.environ.get('SU2ED_Q0', '1') != '0' if q0 is None else q0   # q = 0 as a per-orbit diagonal (default on; SU2ED_Q0=0 off)
        self.orient = os.environ.get('SU2ED_ORIENT', '0') != '0' if orient is None else orient   # cost-chosen factor order (off: slower on CPU and H100)
        E0 = S.KagomeSU2(A1, A2, Stot=Stot, part=part)
        P = E0.part
        self.AB = AB = AB if AB is not None else AD.AdaptedBasis(E0, log=log)
        host = eng.host if eng is not None else S.KagomeSU2(A1, A2, K=K, Stot=Stot, part=P, Apart=AB.reduced(), J2=J2)
        PG = PGm.PointGroup(host, log=lambda *x: None)
        if ops is not None:
            assert ops[0] == 'E' and set(ops) <= set(PG.little), ops
            PG.little = list(ops)
        self.little = PG.little
        chars = host.cl.irrep_table(P.ks[K], PG.little)[irrep]
        self.B = SymBlocks(host, AB, chars, PG, log=log)
        owned = set(self.B.rep_blocks)
        if eng is not None:
            assert set(eng.owned) == owned and bool(getattr(eng, 'q0_diag', False)) == self.q0
        if self.q0:
            assert self.B.dorb is not None, 'q = 0 coefficients of the three pairs differ'
        if backend == 'cpu':
            import su2ed_cpu as C
            self.eng = eng if eng is not None else C.SU2CPU(A1, A2, host=host, owned=owned, Stot=Stot, log=log, q0_diag=self.q0, orient=self.orient)
            self.xp = np
        else:
            import cupy as cp, su2ed_gpu as G
            self.eng = eng if eng is not None else G.SU2GPU(A1, A2, host=host, owned=owned, Stot=Stot, log=log, q0_diag=self.q0, orient=self.orient)
            self.xp = cp
            self.B.to_device()
        self.dim = self.n = self.B.n
        self.real = True
        self._w = self.xp.zeros(host.dim); self._z = None      # w: projection and unfused product only; z: unfused only
        self.timing = dict(E=0.0, H=0.0, F=0.0, n=0)
        self.setup_s = time.time() - t0

    fused = True               # expand straight into the pair layouts and fold straight from them (no w, z, relayouts)

    def capture_product(self):
        """Capture a fixed device-resident plan with two additional FP64 buffers.

        Single-device, single-stream use only. Keep the plan and couplings fixed
        for the lifetime of the graph. Validate before switching to replay.
        """
        if self.backend != 'gpu' or self.profile:
            raise ValueError('capture requires backend=gpu and profile=False')
        import cupy as cp
        import su2ed_kernels as sk
        if sk._is_host_staged():
            raise ValueError('capture requires device-resident plans')
        x = cp.zeros(self.n)
        y = cp.empty_like(x)
        stream = cp.cuda.Stream(non_blocking=True)
        cp.cuda.get_current_stream().synchronize()
        with stream:
            self._matvec_gpu(x, y)  # compile and initialize handles before capture
            stream.synchronize()
            stream.begin_capture()
            try:
                self._matvec_gpu(x, y)
            finally:
                graph = stream.end_capture()
            x[:] = cp.random.RandomState(17).standard_normal(self.n)
            reference = self._matvec_gpu(x)
            # Invalidate the output so missing operations cannot reuse the reference.
            y.fill(cp.nan)
            graph.launch(stream=stream)
            error = float(cp.linalg.norm(y-reference)) / max(1., float(cp.linalg.norm(reference)))
            if not error <= 1e-12:
                raise RuntimeError(f'captured action differs by {error}')
        self._captured = (graph, x, y, stream)
        return error

    def project(self, v):
        v[:] = self.symmetric(v)

    def matvec(self, v, out=None, accumulate=False):
        """Apply the operator. Accumulation adds H v to an existing output."""
        if accumulate and out is None:
            raise ValueError('accumulation requires an output')
        if hasattr(self, '_captured') and not self.profile:
            cp = self.xp
            graph, x, y, _ = self._captured
            x[:] = v
            graph.launch(stream=cp.cuda.get_current_stream())
            if out is None:
                return y.copy()
            if accumulate:
                out += y
            else:
                out[:] = y
            return out
        if self.backend != 'cpu':
            return self._matvec_gpu(v, out, accumulate)
        if accumulate and not self.fused:
            out += self.matvec(v)
            return out
        t = self.timing
        v = np.ascontiguousarray(v, dtype=np.float64)
        out = np.empty(self.n) if out is None else out
        if self.fused:
            first = [not accumulate]
            lay = lambda pair: (pair[0], 3 - pair[0] - pair[1], pair[1])
            def fill(pair, xl):
                s = time.time(); self.B.expand(v, xl, lay(pair)); t['E'] += time.time() - s
            def take(pair, yl):
                s = time.time(); self.B.fold(yl, out, accumulate=not first[0], layout=lay(pair)); first[0] = False
                t['F'] += time.time() - s
            s0 = time.time(); e0, f0 = t['E'], t['F']
            self.eng.matvec(None, hooks=(fill, take))
            if self.q0:
                self.B.diag(v, out)
            t['H'] += (time.time() - s0) - (t['E'] - e0) - (t['F'] - f0); t['n'] += 1
            return out
        if self._z is None:
            self._z = np.empty(self.eng.dim)
        s0 = time.time(); self.B.expand(v, self._w)
        s1 = time.time(); z = self.eng.matvec(self._w, self._z)
        s2 = time.time()
        self.B.fold(z, out)
        t['E'] += s1 - s0; t['H'] += s2 - s1; t['F'] += time.time() - s2; t['n'] += 1
        return out

    def _matvec_gpu(self, v, out=None, accumulate=False):
        import cupy as cp
        t = self.timing
        v = cp.ascontiguousarray(cp.asarray(v, dtype=cp.float64))
        out = cp.empty(self.n) if out is None else out
        first = [not accumulate]
        lay = lambda pair: (pair[0], 3 - pair[0] - pair[1], pair[1])
        if not self.profile:
            # Work on one stream. Synchronizing each layout transfer is useful only for profiling.
            def expand(pair, xl):
                self.B.expand_gpu(v, xl, lay(pair))
            def fold(pair, yl):
                self.B.fold_gpu(yl, out, accumulate=not first[0], layout=lay(pair))
                first[0] = False
            self.eng.matvec(None, hooks=(expand, fold))
            if self.q0:
                self.B.diag_gpu(v, out)
            return out
        sync = cp.cuda.runtime.deviceSynchronize
        def fill(pair, xl):
            sync(); s = time.time(); self.B.expand_gpu(v, xl, lay(pair)); sync(); t['E'] += time.time() - s
        def take(pair, yl):
            sync(); s = time.time(); self.B.fold_gpu(yl, out, accumulate=not first[0], layout=lay(pair)); sync(); first[0] = False
            t['F'] += time.time() - s
        sync(); s0 = time.time(); e0, f0 = t['E'], t['F']
        self.eng.matvec(None, hooks=(fill, take))
        if self.q0:
            self.B.diag_gpu(v, out)
        sync()
        t['H'] += (time.time() - s0) - (t['E'] - e0) - (t['F'] - f0); t['n'] += 1
        return out

    def symmetric(self, v):
        """The projection of v onto the symmetric subspace (fold of the expanded v, no Hamiltonian): one product-free pass."""
        if self.backend != 'cpu':
            import cupy as cp
            self.B.expand_gpu(cp.ascontiguousarray(cp.asarray(v, dtype=cp.float64)), self._w)
            out = cp.empty(self.n); self.B.fold_gpu(self._w, out)
            return out
        self.B.expand(np.ascontiguousarray(v, dtype=np.float64), self._w)
        out = np.empty(self.n); self.B.fold(self._w, out)
        return out

    def lanczos(self, steps=400, tol=1e-12, seed=7):
        xp = self.xp
        rng = np.random.default_rng(seed)
        v = self.symmetric(rng.standard_normal(self.n)); v /= xp.linalg.norm(v)
        b, al, be, last = 0.0, [], [], None
        if self.backend == 'cpu':
            lib = _lib()
            n = self.n
            vp = np.empty(n, np.float64); w = np.empty(n, np.float64)
            has_vp = False
            for it in range(steps):
                self.matvec(v, out=w)
                a = float(lib.sym_dot(n, v.ctypes.data, w.ctypes.data))
                nrm2 = float(lib.sym_axpy_nrm2(n, v.ctypes.data, w.ctypes.data, vp.ctypes.data if has_vp else None, a, b))
                b = nrm2 ** 0.5
                al.append(a); be.append(b)
                if it >= 1:
                    e = float(eigvalsh_tridiagonal(np.asarray(al, dtype=np.float64), np.asarray(be[:-1], dtype=np.float64), select='i', select_range=(0, 0))[0])
                else:
                    e = float(al[0])
                if (last is not None and abs(e - last) < tol) or b < 1e-12:
                    last = e; break
                last = e
                vp, v = v, vp
                lib.sym_scale2(n, w.ctypes.data, v.ctypes.data, 1.0 / b)
                has_vp = True
            return last, it + 1
        vp = xp.empty(self.n, np.float64); w = xp.empty(self.n, np.float64)
        has_vp = False
        for it in range(steps):
            self.matvec(v, out=w)
            a = float(xp.dot(v, w)); w -= a * v
            if has_vp:
                w -= b * vp
            al.append(a); b = float(xp.linalg.norm(w)); be.append(b)
            if it >= 1:
                e = float(eigvalsh_tridiagonal(np.asarray(al, dtype=np.float64), np.asarray(be[:-1], dtype=np.float64), select='i', select_range=(0, 0))[0])
            else:
                e = float(al[0])
            if (last is not None and abs(e - last) < tol) or b < 1e-12:
                last = e; break
            last = e
            vp, v = v, vp
            v[...] = w / b
            has_vp = True
        return last, it + 1


if __name__ == '__main__':
    a = sys.argv[1:]
    A1, A2, St, Kname, irr = (int(a[0]), int(a[1])), (int(a[2]), int(a[3])), int(a[4]), a[5], a[6]
    steps = int(a[7]) if len(a) > 7 else 400
    ops = a[8].split(',') if len(a) > 8 and a[8] != '-' else None
    backend = a[9] if len(a) > 9 else 'cpu'
    E0 = S.KagomeSU2(A1, A2, Stot=St); P = E0.part
    K = P.zero if Kname == 'G' else next(i for i in range(P.nk) if i != P.zero and P.add[i, i] == P.zero)
    AB = AD.AdaptedBasis(E0)
    eng = None
    for name in irr.split(','):
        t0 = time.time()
        M = SU2SymFast(A1, A2, K, St, name, part=P, AB=AB, eng=eng, ops=ops, backend=backend)
        eng = M.eng
        e, it = M.lanczos(steps=steps)
        tm = {k: round(v / M.timing['n'], 4) for k, v in M.timing.items() if k != 'n'}
        print(json.dumps(dict(cluster=[A1, A2], S=St, K=Kname, little=M.little, irrep=name, stored=M.n, E0=e, steps=it,
                              split_s=tm, product_s=round(sum(tm.values()), 4), blocks_s=round(M.B.setup_s, 1),
                              setup_s=round(M.setup_s, 1), total_s=round(time.time() - t0, 1))), flush=True)
