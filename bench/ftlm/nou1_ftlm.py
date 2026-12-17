#!/usr/bin/env python3
"""FTLM without S_z conservation: spin-1/2 Hamiltonians made of arbitrary two-site and one-site terms, full 2^N
complex basis (no symmetry), product and vector operations in C/OpenMP; or, for the model below with h along z and
l_pp = 0, symmetry blocks of the magnetic group in the layout engine edc.ed.nou1 (C/OpenMP or CUDA).

H = sum_pairs h_ij (4x4, basis |b_i b_j>, b = 1 for up) + sum_sites h_i (2x2).  The model used here is the triangular
XXZ model with the bond-dependent terms of the triangular-lattice anisotropic exchange (the convention of the request):
  H0    = J_z sum_<ij> [S^z S^z + alpha (S^x S^x + S^y S^y)] - h_z sum S^z - h_x sum S^x
  V_pp  = sum_<ij> (g_ij S+_i S+_j + g_ij^* S-_i S-_j)
  V_zpm = -(i/2) sum_<ij> (g_ij^* S+_i S^z_j - g_ij S-_i S^z_j + (i <-> j))
  g_ij  = 1, exp(2 pi i/3), exp(-2 pi i/3) for bonds along a1, a2, a2 - a1;   H = H0 + l_pp V_pp + l_zpm V_zpm.
FTLM: R random complex vectors over the whole space (seeded: the same vectors for every Hamiltonian, so differences
between runs are correlated), NL Lanczos steps with full reorthogonalisation off (plain three-term recursion, as
thermo_run); stored per vector: Ritz values and the weights |<r|psi_i>|^2, and the static FTLM amplitudes of the
magnetization M = S^z_tot (the observables of the XXZ session's nou1_obs.py, 2026-12-09)
    aM_j = U_0j sum_k U_kj <v_k|M|r>,  aM2_j = U_0j sum_k U_kj <v_k|M^2|r>     (r normalised, v_k the Lanczos vectors)
so that <A> = sum_r sum_j aA_j e^{-theta_j/T} / sum_r sum_j w_j e^{-theta_j/T}.

Symmetry blocks (--sym all): translations, the rotations (with the phase w^(a N_up) that the bond phases need), the
inversion, and the mirrors as antiunitary elements (real form of the blocks they map onto themselves; multiplicities of
the blocks they relate); --sym none: the same engine with the trivial group (the vectors of the full-space run).  Per
block R_b vectors (start vectors keyed by the block and the representative state: the same for every field and coupling;
--R-mult: R times the multiplicity), every field and coupling of the lists --hz, --lzpm on the tables of one block before
the next is built.  The records carry block, mult, Dg (levels the vector samples), Rg and r; nou1_post.py weights them.
--u1-ref: the runs at l_zpm = 0 (H conserves M) for every field from one M-sliced run at h = 0 per vector (one Lanczos
recursion per N_up sector, all in one pass; the record of field h is exact for the same start vector).
--stratify-m: start vectors inside one N_up sector, R_b per sector (Dg = levels of the sector).

Usage: nou1_ftlm.py A1x,A1y,A2x,A2y --alpha 0.595 [--lpp L] [--lzpm L] [--hz H] [--hx H] --R 16 --NL 160 --seed 1 --out F
       nou1_ftlm.py ... --dense --out F      (full diagonalisation, small N: exact levels)
       nou1_ftlm.py ... --check-dense ...    (N <= 14: per vector, the Krylov estimates against dense matrix functions)
       nou1_ftlm.py A1x,A1y,A2x,A2y --sym all [--device gpu] --hz 0,0.7324 --lzpm 0,0.2 [--u1-ref] --out 'f_h{hz}_l{lzpm}.json'
       nou1_ftlm.py ... --sym all --list-blocks | --bench 5 [--bench-only] | --blocks 0,3 --blocks-out part.jsonl | --dense"""
import sys, os, json, time, math, argparse, ctypes, numpy as np
import edc, edc.lattice.clusters as L
if __package__:
    from . import nou1_records as records
else:
    import nou1_records as records

C_SRC = r'''
#include <complex.h>
#include <omp.h>
#include <stdlib.h>
typedef double complex cplx;
/* y = H x.  Pairs: i[p], j[p], h[p*16 + 4*l + l'] with l = 2 b_i + b_j of the target and l' of the source; the diagonal
   (l = l') is folded into diag[] by the caller.  Sites: s[q], g[q*4 + 2 b + b'] (off-diagonal only). */
void hmul(int N, const double *diag, int np, const int *pi, const int *pj, const cplx *h, int ns, const int *si, const cplx *g,
          const cplx *x, cplx *y)
{
    long D = 1L << N;
    #pragma omp parallel for schedule(static)
    for (long s = 0; s < D; s++) {
        cplx acc = diag[s]*x[s];
        for (int p = 0; p < np; p++) {
            int a = pi[p], b = pj[p]; long bi = (s >> a) & 1, bj = (s >> b) & 1; int l = (int)(2*bi + bj);
            long base = s & ~((1L << a) | (1L << b));
            const cplx *row = h + (long)p*16 + 4*l;
            for (int lp = 0; lp < 4; lp++) {
                if (lp == l) continue;
                cplx c = row[lp]; if (c == 0) continue;
                long t = base | ((long)(lp >> 1) << a) | ((long)(lp & 1) << b);
                acc += c*x[t];
            }
        }
        for (int q = 0; q < ns; q++) {
            int a = si[q]; long bi = (s >> a) & 1; cplx c = g[q*4 + 2*bi + (1 - bi)];
            if (c != 0) acc += c*x[s ^ (1L << a)];
        }
        y[s] = acc;
    }
}
void hdiag(int N, int np, const int *pi, const int *pj, const cplx *h, int ns, const int *si, const cplx *g, double *diag)
{
    long D = 1L << N;
    #pragma omp parallel for schedule(static)
    for (long s = 0; s < D; s++) {
        double d = 0;
        for (int p = 0; p < np; p++) { int l = (int)(2*((s >> pi[p]) & 1) + ((s >> pj[p]) & 1)); d += creal(h[(long)p*16 + 5*l]); }
        for (int q = 0; q < ns; q++) { long b = (s >> si[q]) & 1; d += creal(g[q*4 + 3*b]); }
        diag[s] = d;
    }
}
/* <x|y> (conjugate x), fixed static schedule and thread order: reproducible */
double complex zdot(long n, const cplx *x, const cplx *y)
{
    int nt = omp_get_max_threads(); cplx *acc = (cplx*)calloc(nt, sizeof(cplx));
    #pragma omp parallel
    {
        cplx a = 0;
        #pragma omp for schedule(static)
        for (long k = 0; k < n; k++) a += conj(x[k])*y[k];
        acc[omp_get_thread_num()] = a;
    }
    cplx s = 0; for (int t = 0; t < nt; t++) s += acc[t]; free(acc); return s;
}
/* y = y - a x ; then optional scale */
void zaxpy(long n, cplx a, const cplx *x, cplx *y)
{
    #pragma omp parallel for schedule(static)
    for (long k = 0; k < n; k++) y[k] -= a*x[k];
}
void zscal(long n, double a, cplx *x)
{
    #pragma omp parallel for schedule(static)
    for (long k = 0; k < n; k++) x[k] *= a;
}
/* y = (popcount(s) - N/2)^p x  (M = S^z_tot, site bit 1 = up) */
void zmpow(int N, int p, const cplx *x, cplx *y)
{
    long D = 1L << N;
    #pragma omp parallel for schedule(static)
    for (long s = 0; s < D; s++) {
        double m = (double)__builtin_popcountl((unsigned long)s) - 0.5*N, f = 1.0;
        for (int q = 0; q < p; q++) f *= m;
        y[s] = f*x[s];
    }
}
/* random complex Gaussian vector from a counter-based generator (splitmix64 + Box-Muller): reproducible for any thread
   count */
static inline unsigned long long sm64(unsigned long long z) { z += 0x9e3779b97f4a7c15ULL; z = (z ^ (z >> 30))*0xbf58476d1ce4e5b9ULL;
    z = (z ^ (z >> 27))*0x94d049bb133111ebULL; return z ^ (z >> 31); }
void zrandn(long n, unsigned long long seed, cplx *x)
{
    #pragma omp parallel for schedule(static)
    for (long k = 0; k < n; k++) {
        unsigned long long a = sm64(seed*0x100000001b3ULL ^ (2*(unsigned long long)k)), b = sm64(seed*0x100000001b3ULL ^ (2*(unsigned long long)k + 1));
        double u1 = ((a >> 11) + 0.5)*(1.0/9007199254740992.0), u2 = (b >> 11)*(1.0/9007199254740992.0);
        double r = sqrt(-2.0*log(u1)); x[k] = r*cos(6.283185307179586*u2) + I*r*sin(6.283185307179586*u2);
    }
}
'''
_LIB = None
def lib():
    global _LIB
    if _LIB is None:
        _LIB = edc.compile_source('#include <math.h>\n' + C_SRC, 'nou1')[0]
        P = ctypes.POINTER; I, Lg, D, V = ctypes.c_int, ctypes.c_long, ctypes.c_double, ctypes.c_void_p
        _LIB.hmul.argtypes = [I, V, I, V, V, V, I, V, V, V, V]; _LIB.hmul.restype = None
        _LIB.hdiag.argtypes = [I, I, V, V, V, I, V, V, V]; _LIB.hdiag.restype = None
        class Cz(ctypes.Structure): _fields_ = [('re', D), ('im', D)]
        _LIB.Cz = Cz
        _LIB.zdot.argtypes = [Lg, V, V]; _LIB.zdot.restype = Cz
        _LIB.zaxpy.argtypes = [Lg, Cz, V, V]; _LIB.zaxpy.restype = None
        _LIB.zscal.argtypes = [Lg, D, V]; _LIB.zscal.restype = None
        _LIB.zrandn.argtypes = [Lg, ctypes.c_ulonglong, V]; _LIB.zrandn.restype = None
        _LIB.zmpow.argtypes = [I, I, V, V]; _LIB.zmpow.restype = None
    return _LIB

# ---------------------------------------------------------------- model
SP = np.array([[0, 1], [0, 0]], complex)          # S+ in basis (up, down)?  we use index b: b = 1 up, b = 0 down
# basis order inside a site: index b (0 = down, 1 = up); S+ |down> = |up>  -> matrix element [1, 0]
Sp = np.array([[0, 0], [1, 0]], complex); Sm = Sp.T.copy(); Sz = np.diag([-0.5, 0.5]).astype(complex)
Sx = 0.5*(Sp + Sm); Sy = -0.5j*(Sp - Sm); I2 = np.eye(2)

def pair(A, B):
    """4x4 matrix of A_i B_j in the basis l = 2 b_i + b_j"""
    return np.kron(A, B)

def bond_direction(cl, a, b):
    """0, 1, 2 for bonds along a1, a2, a2 - a1 (either orientation), from the nearest periodic image"""
    T1 = cl.cart @ cl.M[:, 0]; T2 = cl.cart @ cl.M[:, 1]
    d0 = cl.cartesian(b) - cl.cartesian(a); best = None
    for m in range(-2, 3):
        for n in range(-2, 3):
            d = d0 + m*T1 + n*T2; r = np.hypot(*d)
            if abs(r - 1) < 1e-9:
                best = d; break
        if best is not None: break
    assert best is not None, (a, b)
    ang = math.degrees(math.atan2(best[1], best[0])) % 180.0
    return {0: 0, 60: 1, 120: 2}[int(round(ang)) % 180]

def terms(cl, alpha, lpp=0.0, lzpm=0.0, hz=0.0, hx=0.0, Jz=1.0):
    gam = [1.0, np.exp(2j*np.pi/3), np.exp(-2j*np.pi/3)]
    P = []
    for a, b in cl.bonds(1):
        g = gam[bond_direction(cl, a, b)]
        h = Jz*(pair(Sz, Sz) + alpha*(pair(Sx, Sx) + pair(Sy, Sy)))
        h = h + lpp*(g*pair(Sp, Sp) + np.conj(g)*pair(Sm, Sm))
        h = h + lzpm*(-0.5j)*(np.conj(g)*pair(Sp, Sz) - g*pair(Sm, Sz) + np.conj(g)*pair(Sz, Sp) - g*pair(Sz, Sm))
        assert np.abs(h - h.conj().T).max() < 1e-14
        P.append((a, b, h))
    S = [(i, -hz*Sz - hx*Sx) for i in range(cl.N)] if (hz or hx) else []
    return P, S

def dense_H(N, P, S):
    D = 1 << N; H = np.zeros((D, D), complex)
    idx = np.arange(D)
    for a, b, h in P:
        bi, bj = (idx >> a) & 1, (idx >> b) & 1; l = 2*bi + bj; base = idx & ~((1 << a) | (1 << b))
        for lp in range(4):
            t = base | ((lp >> 1) << a) | ((lp & 1) << b); H[idx, t] += h[l, lp]
    for a, g in S:
        bi = (idx >> a) & 1
        for bp in range(2):
            t = (idx & ~(1 << a)) | (bp << a); H[idx, t] += g[bi, bp]
    return H

class Op:
    def __init__(self, N, P, S):
        self.N, self.D = N, 1 << N; lb = lib()
        self.pi = np.array([p[0] for p in P] or [0], np.int32); self.pj = np.array([p[1] for p in P] or [0], np.int32)
        self.h = np.ascontiguousarray(np.array([p[2] for p in P] or [np.zeros((4, 4))], complex).reshape(-1))
        self.si = np.array([s[0] for s in S] or [0], np.int32)
        self.g = np.ascontiguousarray(np.array([s[1] for s in S] or [np.zeros((2, 2))], complex).reshape(-1))
        self.np_, self.ns = len(P), len(S)
        self.diag = np.empty(self.D)
        lb.hdiag(N, self.np_, self.pi.ctypes.data, self.pj.ctypes.data, self.h.ctypes.data, self.ns, self.si.ctypes.data,
                 self.g.ctypes.data, self.diag.ctypes.data)
    def __call__(self, x, y):
        lib().hmul(self.N, self.diag.ctypes.data, self.np_, self.pi.ctypes.data, self.pj.ctypes.data, self.h.ctypes.data,
                   self.ns, self.si.ctypes.data, self.g.ctypes.data, x.ctypes.data, y.ctypes.data)

def lanczos(op, seed, NL):
    lb = lib(); D = op.D; Cz = lb.Cz
    v = np.empty(D, complex); lb.zrandn(D, seed, v.ctypes.data)
    nrm = math.sqrt(lb.zdot(D, v.ctypes.data, v.ctypes.data).re); lb.zscal(D, 1.0/nrm, v.ctypes.data)
    w = np.empty(D, complex); vp = np.zeros(D, complex); A, B = [], []; beta = 0.0
    for it in range(min(NL, D)):
        op(v, w)
        if it: lb.zaxpy(D, Cz(beta, 0.0), vp.ctypes.data, w.ctypes.data)
        a = lb.zdot(D, v.ctypes.data, w.ctypes.data).re; A.append(a)
        lb.zaxpy(D, Cz(a, 0.0), v.ctypes.data, w.ctypes.data)
        beta = math.sqrt(max(lb.zdot(D, w.ctypes.data, w.ctypes.data).re, 0.0))
        if it == min(NL, D) - 1 or beta < 1e-13: break
        B.append(beta); lb.zscal(D, 1.0/beta, w.ctypes.data)
        vp, v, w = v, w, vp
    return np.array(A), np.array(B)

def lanczos_obs(op, seed, NL):
    """lanczos() with <v_k|M r>, <v_k|M^2 r> per step (M r, M^2 r kept as two vectors; the recursion is the same)"""
    lb = lib(); D = op.D; Cz = lb.Cz
    v = np.empty(D, complex); lb.zrandn(D, seed, v.ctypes.data)
    nrm = math.sqrt(lb.zdot(D, v.ctypes.data, v.ctypes.data).re); lb.zscal(D, 1.0/nrm, v.ctypes.data)
    m1 = np.empty(D, complex); m2 = np.empty(D, complex)                 # M r and M^2 r (r normalised)
    lb.zmpow(op.N, 1, v.ctypes.data, m1.ctypes.data); lb.zmpow(op.N, 2, v.ctypes.data, m2.ctypes.data)
    d1, d2 = [], []
    w = np.empty(D, complex); vp = np.zeros(D, complex); A, B = [], []; beta = 0.0
    for it in range(min(NL, D)):
        z1 = lb.zdot(D, v.ctypes.data, m1.ctypes.data); z2 = lb.zdot(D, v.ctypes.data, m2.ctypes.data)
        d1.append(complex(z1.re, z1.im)); d2.append(complex(z2.re, z2.im))
        op(v, w)
        if it: lb.zaxpy(D, Cz(beta, 0.0), vp.ctypes.data, w.ctypes.data)
        a = lb.zdot(D, v.ctypes.data, w.ctypes.data).re; A.append(a)
        lb.zaxpy(D, Cz(a, 0.0), v.ctypes.data, w.ctypes.data)
        beta = math.sqrt(max(lb.zdot(D, w.ctypes.data, w.ctypes.data).re, 0.0))
        if it == min(NL, D) - 1 or beta < 1e-13: break
        B.append(beta); lb.zscal(D, 1.0/beta, w.ctypes.data)
        vp, v, w = v, w, vp
    return np.array(A), np.array(B), np.array(d1), np.array(d2)

def obs_record(A, B, d1, d2):
    Tm = np.diag(A) + np.diag(B, 1) + np.diag(B, -1); th, U = np.linalg.eigh(Tm)
    aM = U[0]*(U.T @ d1); aM2 = U[0]*(U.T @ d2)
    return dict(theta=th.tolist(), w=(np.abs(U[0])**2).tolist(), aM=aM.real.tolist(), aM2=aM2.real.tolist(),
                aM_im_max=float(np.abs(aM.imag).max()), aM2_im_max=float(np.abs(aM2.imag).max())), th, U, aM

def floats(s):
    return [float(x) for x in str(s).split(',') if x != '']

def vector_seed(seed, r, block, nsel=-1):
    """the seed of vector r of a block (block -1: the trivial group, the seeds of the full-space run)"""
    return 1000003*seed + r + (0 if block < 0 else 1000000007*(block + 1)) + (0 if nsel < 0 else 7919*(nsel + 1))

def outname(pattern, hz, lzpm, many):
    if not ('{hz}' in pattern or '{lzpm}' in pattern):
        assert not many, '--out: several fields or couplings need {hz} and {lzpm} in the name'
        return pattern
    return pattern.format(hz=f'{hz:g}', lzpm=f'{lzpm:g}')

def run_blocks(a, cl, meta):
    """symmetry blocks in edc.ed.nou1: every field and coupling of the lists on the tables of one block"""
    import edc.ed.nou1 as E
    N = cl.N; hzs, lzs = floats(a.hz), floats(a.lzpm); combos = [(h, l) for l in lzs for h in hzs]; many = len(combos) > 1
    ops = a.ops.split(',') if a.ops else None; nosym = a.sym == 'none'
    blist = E.blocks(cl, ops, nosym=nosym)
    if a.list_blocks:
        for i, b in enumerate(blist):
            print(f'block {i}: k {tuple(round(x, 6) for x in b["k"])} irrep {b["irrep"]} mult {b["mult"]}')
        return
    sel = [int(x) for x in a.blocks.split(',')] if a.blocks else list(range(len(blist)))
    if a.largest:                                                # the first block of the largest multiplicity (the largest blocks)
        sel = [max(range(len(blist)), key=lambda i: (blist[i]['mult'], -i))]
    if not combos or len(set(combos)) != len(combos) or len(sel) != len(set(sel)) or any(i < 0 or i >= len(blist) for i in sel):
        raise ValueError('empty grid, duplicate fields or invalid blocks')
    if a.bench_only and (not a.bench or a.blocks_out):
        raise ValueError('--bench-only requires --bench and does not write checkpoints')
    if min(a.R, a.NL, a.R_min) < 1:
        raise ValueError('R, NL and R_min must be positive')
    records.check_paths([outname(a.out, *c, many) for c in combos], a.blocks_out)
    bonds = [(int(i), int(j), bond_direction(cl, i, j)) for i, j in cl.bonds(1)]
    run = records.identity(a, meta, combos, bonds, len(blist), E.__file__)
    output, done = records.checkpoint(a.blocks_out, run)
    log = lambda *m: print(*m, file=sys.stderr, flush=True)
    out = {c: dict(vectors=[], blocks=[]) for c in combos}; t0 = time.perf_counter()
    for bi in sel:
        b = blist[bi]; bid = -1 if nosym else bi
        todo = [c for c in combos if (bi, c[0], c[1]) not in done]
        for c in combos:
            if c not in todo:
                out[c]['vectors'] += done[(bi, c[0], c[1])]['vectors']; out[c]['blocks'].append(done[(bi, c[0], c[1])]['info'])
        if not todo and not a.bench:
            continue
        eng = E.NoU1LayoutEngine(cl, b['k'], b['irrep'], ops=ops, real_form=not a.no_real_form, nosym=nosym, device=a.device,
                                 Jz=a.Jz, alpha=a.alpha, log=log)
        info = dict(block=bi, k=list(b['k']), irrep=b['irrep'], mult=b['mult'], rows=eng.dim, levels=eng.levels,
                    real_form=eng.antiunitary, conjugating=eng.conjugating, group=eng.ng, setup_seconds=eng.setup_seconds,
                    stored_bytes=eng.stored_bytes, levels_n=[int(x) for x in eng.levels_n])
        if a.bench:
            eng.set_params(a.Jz, a.alpha, hzs[0], max(lzs, key=abs))
            t = eng.time_matvec(a.bench); info.update(matvec_seconds=t, ns_per_row=1e9*t/max(eng.dim, 1), ns_per_level=1e9*t/max(eng.levels, 1))
            if a.device == 'gpu':
                import cupy as cp
                info['device_pool_bytes'] = int(cp.get_default_memory_pool().total_bytes())
            log(f'block {bi}: rows {eng.dim:,d} levels {eng.levels:,d}  matvec {t*1e3:.2f} ms = {info["ns_per_row"]:.3f} ns/row = '
                f'{info["ns_per_level"]:.3f} ns/level  setup {eng.setup_seconds:.1f} s  tables+buffers {eng.stored_bytes/1e9:.2f} GB')
            if a.bench_only:
                for c in combos:
                    out[c]['blocks'].append(info)
                continue
        Rb = max(a.R*(b['mult'] if a.R_mult else 1), a.R_min)
        res = {}
        u1 = [c for c in todo if a.u1_ref and c[1] == 0.0 and a.lpp == 0.0]
        if u1 and not a.dense:                                   # lambda = 0: every field from one M-sliced run at h = 0
            eng.set_params(a.Jz, a.alpha, 0.0, 0.0); fields = [c[0] for c in u1]; recs = {c: [] for c in u1}
            for r in range(Rb):
                t1 = time.perf_counter(); x = eng.start_vector(vector_seed(a.seed, r, bid))
                sl = eng.lanczos_sliced(x, a.NL)
                for c, rec in zip(u1, E.sliced_records(sl, N, fields)):
                    rec.update(block=bi, mult=b['mult'], Dg=int(eng.levels), Rg=Rb, r=r); recs[c].append(rec)
                log(f'block {bi} u1 vector {r}: {len(sl)} sectors, {time.perf_counter()-t1:.1f} s')
            res.update(recs)
        for c in todo:
            if c in res:
                continue
            hz, lz = c; eng.set_params(a.Jz, a.alpha, hz, lz); recs = []
            if a.dense:
                Hm, m, basis = eng.dense(); Ev, U = np.linalg.eigh(Hm); P2 = np.abs(U)**2
                recs.append(dict(block=bi, mult=b['mult'], eigs=Ev.tolist(), m1=(m @ P2).tolist(), m2=((m*m) @ P2).tolist()))
            else:
                groups = [(n, int(eng.levels_n[n])) for n in range(N + 1) if eng.levels_n[n] > 0] if a.stratify_m else [(-1, int(eng.levels))]
                for nsel, Dg in groups:
                    for r in range(Rb):
                        t1 = time.perf_counter(); x = eng.start_vector(vector_seed(a.seed, r, bid, nsel), nsel)
                        A, B, d1, d2 = eng.lanczos_obs(x, a.NL); rec = E.ftlm_record(A, B, d1, d2, eng.antiunitary)
                        rec.update(block=bi, mult=b['mult'], Dg=Dg, Rg=Rb, r=r)
                        if nsel >= 0:
                            rec['nsel'] = nsel
                        recs.append(rec)
                        log(f'block {bi} h {hz:g} l {lz:g} vector {r}{"" if nsel < 0 else f" (N_up {nsel})"}: {len(A)} steps, '
                            f'{time.perf_counter()-t1:.2f} s, lowest {rec["theta"][0]:.10f}')
            res[c] = recs
        for c in todo:
            out[c]['vectors'] += res[c]; out[c]['blocks'].append(info)
            if a.blocks_out:
                records.append(output, run, info, res[c], *c)
        del eng
        if a.device == 'gpu':
            import cupy as cp
            cp.get_default_memory_pool().free_all_blocks()
    complete = sorted(sel) == list(range(len(blist)))
    for c in combos:
        m = dict(meta); m.update(hz=c[0], lzpm=c[1], sym=a.sym, ops=ops, device=a.device, nblocks=len(blist), complete=complete,
                                 blocks=out[c]['blocks'], seconds=time.perf_counter() - t0,
                                 threads=int(os.environ.get('OMP_NUM_THREADS', '0') or 0))
        if a.dense:
            m.update(kind='dense', blocks_data=out[c]['vectors'])
        elif not a.bench_only:
            m.update(kind='ftlm', R=a.R, NL=a.NL, seed=a.seed, R_mult=a.R_mult, R_min=a.R_min, u1_ref=a.u1_ref, stratify_m=a.stratify_m,
                     vectors_data=out[c]['vectors'])
        else:
            m.update(kind='bench')
        records.export(outname(a.out, *c, many), records.seal(dict(m, run=run)))
    if output:
        output.close()
    tot = sum(i['mult']*i['levels'] for i in out[combos[0]]['blocks'])
    log(f'done N {N} {len(sel)} blocks, sum of mult x levels {tot} (2^N = {1 << N}{", all blocks" if complete else ""}), {time.perf_counter()-t0:.1f} s')

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('vectors'); ap.add_argument('--alpha', type=float, default=0.595); ap.add_argument('--Jz', type=float, default=1.0)
    ap.add_argument('--lpp', type=float, default=0.0); ap.add_argument('--lzpm', default='0.0', help='value or comma list (--sym)')
    ap.add_argument('--hz', default='0.0', help='value or comma list (--sym)'); ap.add_argument('--hx', type=float, default=0.0)
    ap.add_argument('--R', type=int, default=16); ap.add_argument('--NL', type=int, default=160); ap.add_argument('--seed', type=int, default=1)
    ap.add_argument('--dense', action='store_true'); ap.add_argument('--out', default=None)
    ap.add_argument('--check-dense', action='store_true', help='N <= 14: compare the Krylov estimates with dense matrix functions')
    ap.add_argument('--sym', choices=('none', 'all'), default=None, help='layout engine edc.ed.nou1: trivial group or symmetry blocks')
    ap.add_argument('--device', choices=('cpu', 'gpu'), default='cpu'); ap.add_argument('--ops', default=None, help='point operations allowed')
    ap.add_argument('--no-real-form', action='store_true'); ap.add_argument('--blocks', default=None); ap.add_argument('--list-blocks', action='store_true')
    ap.add_argument('--largest', action='store_true', help='only the first block of the largest multiplicity (benchmarks)')
    ap.add_argument('--blocks-out', default=None, help='JSONL of finished (block, field, coupling): written as they finish, read to resume')
    ap.add_argument('--R-mult', action='store_true', help='R_b = R times the multiplicity of the block'); ap.add_argument('--R-min', type=int, default=1)
    ap.add_argument('--u1-ref', action='store_true'); ap.add_argument('--stratify-m', action='store_true')
    ap.add_argument('--bench', type=int, default=0, help='time this many products per block'); ap.add_argument('--bench-only', action='store_true')
    a = ap.parse_args(); v = [int(x) for x in a.vectors.split(',')]
    cl = L.LatticeCluster('triangular', (v[0], v[1]), (v[2], v[3])); N = cl.N
    if a.device == 'gpu' and a.sym is None:
        a.sym = 'none'
    if not a.out and not a.list_blocks:
        ap.error('--out is required')
    if a.blocks_out and a.sym is None:
        ap.error('--blocks-out requires --sym')
    if a.sym is not None:
        assert a.lpp == 0.0 and a.hx == 0.0, '--sym: l_pp = 0 and no transverse field (the engine keeps h along z)'
        meta = dict(N=N, vectors=v, alpha=a.alpha, Jz=a.Jz, lpp=a.lpp, hx=a.hx, pairs=len(cl.bonds(1)), D=1 << N)
        return run_blocks(a, cl, meta)
    hz, lzpm = float(a.hz), float(a.lzpm)
    P, S = terms(cl, a.alpha, a.lpp, lzpm, hz, a.hx, a.Jz)
    meta = dict(N=N, vectors=v, alpha=a.alpha, Jz=a.Jz, lpp=a.lpp, lzpm=lzpm, hz=hz, hx=a.hx, pairs=len(P), D=1 << N)
    t0 = time.perf_counter()
    if a.dense:
        E = np.linalg.eigvalsh(dense_H(N, P, S)); meta.update(kind='dense', eigs=E.tolist())
    else:
        op = Op(N, P, S); recs = []
        for r in range(a.R):
            t1 = time.perf_counter(); A, B, d1, d2 = lanczos_obs(op, 1000003*a.seed + r, a.NL)
            rec, th, U, aM = obs_record(A, B, d1, d2); recs.append(rec)
            if a.check_dense:
                assert N <= 14, '--check-dense: N <= 14'
                if r == 0:
                    Hd = dense_H(N, P, S); Ed, Vd = np.linalg.eigh(Hd)
                    mdiag = np.array([bin(s_).count('1') - 0.5*N for s_ in range(1 << N)])
                rv = np.empty(1 << N, complex); lib().zrandn(1 << N, 1000003*a.seed + r, rv.ctypes.data); rv /= np.linalg.norm(rv)
                c = Vd.conj().T @ rv; cm1 = Vd.conj().T @ (mdiag*rv); cm2 = Vd.conj().T @ (mdiag**2*rv)
                worst = 0.0
                for Tq in (0.2, 0.5, 1.0, 3.0):
                    e0 = min(Ed.min(), th.min()); f = np.exp(-(Ed - e0)/Tq); g = np.exp(-(th - e0)/Tq)
                    ex = [np.sum(np.abs(c)**2*f), np.sum(np.conj(c)*f*cm1).real, np.sum(np.conj(c)*f*cm2).real]
                    kr = [np.sum((np.abs(U[0])**2)*g), np.sum(np.array(rec['aM'])*g), np.sum(np.array(rec['aM2'])*g)]
                    worst = max(worst, max(abs(x_ - y_)/max(abs(x_), 1e-300) for x_, y_ in zip(ex, kr)))
                print(f'check-dense vector {r}: max relative deviation (Z, M, M^2 at T 0.2, 0.5, 1, 3) {worst:.2e}', file=sys.stderr, flush=True)
            print(f'vector {r}: {len(A)} steps, {time.perf_counter()-t1:.1f} s, lowest {th[0]:.10f}', file=sys.stderr, flush=True)
        meta.update(kind='ftlm', R=a.R, NL=a.NL, seed=a.seed, vectors_data=recs)
    meta['seconds'] = time.perf_counter() - t0; meta['threads'] = int(os.environ.get('OMP_NUM_THREADS', '0') or 0)
    json.dump(meta, open(a.out, 'w'))
    print(f'done N {N} {meta["kind"]} {meta["seconds"]:.1f} s', file=sys.stderr)

if __name__ == '__main__':
    main()
