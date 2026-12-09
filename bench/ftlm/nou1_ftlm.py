#!/usr/bin/env python3
"""FTLM without S_z conservation: spin-1/2 Hamiltonians made of arbitrary two-site and one-site terms, full 2^N
complex basis (no symmetry), product and vector operations in C/OpenMP.

H = sum_pairs h_ij (4x4, basis |b_i b_j>, b = 1 for up) + sum_sites h_i (2x2).  The model used here is the triangular
XXZ model with the bond-dependent terms of the triangular-lattice anisotropic exchange (the convention of the request):
  H0    = J_z sum_<ij> [S^z S^z + alpha (S^x S^x + S^y S^y)] - h_z sum S^z - h_x sum S^x
  V_pp  = sum_<ij> (g_ij S+_i S+_j + g_ij^* S-_i S-_j)
  V_zpm = -(i/2) sum_<ij> (g_ij^* S+_i S^z_j - g_ij S-_i S^z_j + (i <-> j))
  g_ij  = 1, exp(2 pi i/3), exp(-2 pi i/3) for bonds along a1, a2, a2 - a1;   H = H0 + l_pp V_pp + l_zpm V_zpm.
FTLM: R random complex vectors over the whole space (seeded: the same vectors for every Hamiltonian, so differences
between runs are correlated), NL Lanczos steps with full reorthogonalisation off (plain three-term recursion, as
thermo_run); stored per vector: Ritz values and the weights |<r|psi_i>|^2.

Usage: nou1_ftlm.py A1x,A1y,A2x,A2y --alpha 0.595 [--lpp L] [--lzpm L] [--hz H] [--hx H] --R 16 --NL 160 --seed 1 --out F
       nou1_ftlm.py ... --dense --out F      (full diagonalisation, small N: exact levels)"""
import sys, os, json, time, math, argparse, ctypes, numpy as np
import edc, edc.lattice.clusters as L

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

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('vectors'); ap.add_argument('--alpha', type=float, default=0.595); ap.add_argument('--Jz', type=float, default=1.0)
    ap.add_argument('--lpp', type=float, default=0.0); ap.add_argument('--lzpm', type=float, default=0.0)
    ap.add_argument('--hz', type=float, default=0.0); ap.add_argument('--hx', type=float, default=0.0)
    ap.add_argument('--R', type=int, default=16); ap.add_argument('--NL', type=int, default=160); ap.add_argument('--seed', type=int, default=1)
    ap.add_argument('--dense', action='store_true'); ap.add_argument('--out', required=True)
    a = ap.parse_args(); v = [int(x) for x in a.vectors.split(',')]
    cl = L.LatticeCluster('triangular', (v[0], v[1]), (v[2], v[3])); N = cl.N
    P, S = terms(cl, a.alpha, a.lpp, a.lzpm, a.hz, a.hx, a.Jz)
    meta = dict(N=N, vectors=v, alpha=a.alpha, Jz=a.Jz, lpp=a.lpp, lzpm=a.lzpm, hz=a.hz, hx=a.hx, pairs=len(P), D=1 << N)
    t0 = time.perf_counter()
    if a.dense:
        E = np.linalg.eigvalsh(dense_H(N, P, S)); meta.update(kind='dense', eigs=E.tolist())
    else:
        op = Op(N, P, S); recs = []
        for r in range(a.R):
            t1 = time.perf_counter(); A, B = lanczos(op, 1000003*a.seed + r, a.NL)
            Tm = np.diag(A) + np.diag(B, 1) + np.diag(B, -1); th, U = np.linalg.eigh(Tm)
            recs.append(dict(theta=th.tolist(), w=(np.abs(U[0])**2).tolist()))
            print(f'vector {r}: {len(A)} steps, {time.perf_counter()-t1:.1f} s, lowest {th[0]:.10f}', file=sys.stderr, flush=True)
        meta.update(kind='ftlm', R=a.R, NL=a.NL, seed=a.seed, vectors_data=recs)
    meta['seconds'] = time.perf_counter() - t0; meta['threads'] = int(os.environ.get('OMP_NUM_THREADS', '0') or 0)
    json.dump(meta, open(a.out, 'w'))
    print(f'done N {N} {meta["kind"]} {meta["seconds"]:.1f} s', file=sys.stderr)

if __name__ == '__main__':
    main()
