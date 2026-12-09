#!/usr/bin/env python3
"""Layout engine without S^z conservation: H x of one symmetry block of the triangular XXZ model with the bond-dependent
S^z S^+- term and a field along z (bench/ftlm/nou1_ftlm.py):
    H = J_z sum_<ij> [S^z S^z + alpha (S^x S^x + S^y S^y)] - h sum S^z + l_zpm V_zpm,
    V_zpm = -(i/2) sum_<ij> (g_ij^* S+_i S^z_j - g_ij S-_i S^z_j + (i <-> j)),  g = 1, w, w^* along a1, a2, a2 - a1,
w = exp(2 pi i / 3).  CPU C/OpenMP or CUDA.

This is edc.ed.glayout without the classes of n_up: the sites are split into parts that the group permutes (the three
sublattices), a layout of the pair q holds the vector on the states whose spectator word is the minimum of its K_q-orbit,
with every word of the two parts of q, so a row of a layout is the pair word itself (no OFF/IDX tables).  The expansion
and fold kernels and their phase tables (TE, TF, CJ) are those of glayout; the pair kernel is new:
    pair   zz and exchange of the bonds of the pair, the field on its two parts (weight 1/(p - 1)), and V_zpm summed site
           by site: the six bonds of site i give one coefficient
               c_i(s) = -(i/2) l_zpm (n_0 + n_1 w^* + n_2 w),  n_d = b(i + e_d) + b(i - e_d) - 1  (b = 1 for up),
           the element of S+_i (c_i^* for S-_i) between states that differ in bit i only; it depends on the six
           neighbours only, which lie in the pair word and in the spectator word of the column.  Every site flips in one
           layout of the orbit (or in both parts of a pair with weight 1/2 where an operation of K_q swaps the parts).
Symmetry.  M = S^z_tot is not conserved, but the magnetic group is:
    translations T_r, the rotations R as U = w^(a N_up) P_R (a read off the bonds: g_{R(ij)} = w^-a g_ij; a = 1 for the
    rotation by +120 degrees, 0 for the inversion), and the mirrors S, g_{S(ij)} = w^c g_ij^*, as antiunitary elements
    K exp(i (pi + 2 pi c/3) N_up) P_S (K applied last; c = 0: the design's K (-1)^N_up sigma_y).
In the sector of N_up = n the element U_g = w^(a_g n) P_g is the permutation P_g times a phase, so a vector of the block of
the character chi obeys psi(g s) = chi_n(g)^* psi(s) with chi_n(g) = chi(g) w^(-a_g n): glayout's construction with phase
codes that depend on the number of up spins of the state (code_n(g) = code_0(g) + n tw(g)).  For the real form the
Hamiltonian is rotated about z by theta = pi/2 + pi c/3 (H' = V H V^-1, V = exp(i theta N_up): S+ -> e^{i theta} S+), so
that P_S H' P_S^-1 = H'^*: the mirror is K P_S without a phase and glayout's real form applies unchanged.  Traces of functions of H and of M
are the same for H and H'.
M and M^2 commute with every element: each row has one n_up (m_row), so they are diagonal in every block.

The FTLM helpers (start vectors keyed by the representative state, Lanczos with <v_k|M^p|r> per step, the M-sliced
recursion of lambda = 0) run on the same backend (C/OpenMP or CuPy/CUDA)."""
import os, math, time, cmath, ctypes
import numpy as np
import edc
from edc.ed import glayout as GL

W3 = cmath.exp(2j*math.pi/3)
GAMMA = (1.0+0j, W3, W3.conjugate())            # bonds along a1, a2, a2 - a1
REORTH = 1 << 22                                # full reorthogonalisation when levels x Lanczos steps <= REORTH
REORTH_TOTAL = 4 << 30                          # bytes of kept Lanczos vectors over the small slices of lanczos_sliced
MDOT_GRID = 1024                                # thread blocks of the GPU kernel mdots (fixed, so the order of the sum is fixed)
NONE32 = 0xFFFFFFFF

BUILD = r'''
#ifdef __CUDACC__
typedef long long i64; typedef unsigned int u32; typedef int i32; typedef unsigned char u8;
#define POPC(x) __popc(x)
#define FN static __device__ __forceinline__
#define KERNEL extern "C" __global__ void
#define FOR(i, n) i64 i = (i64)blockIdx.x * blockDim.x + threadIdx.x; if (i < (n))
#else
#include <stdint.h>
typedef int64_t i64; typedef uint32_t u32; typedef int32_t i32; typedef uint8_t u8;
#define POPC(x) __builtin_popcount(x)
#define FN static inline
#define KERNEL void
#define FOR(i, n) _Pragma("omp parallel for schedule(static)") for (i64 i = 0; i < (n); i++)
#endif
/* image of the part words a under element g: part t of the image is WTT[g][t][a[SRC[g][t]]] */
FN void apply_g(const i32* WTT, const i32* SRC, int g, int p, i64 NW, const u32* a, u32* u) {
    for (int t = 0; t < p; t++) u[t] = (u32)WTT[((i64)g * p + t) * NW + a[SRC[g * p + t]]];
}
FN u32 spec_of(const u32* u, const i32* LP, int p, int w) {
    u32 s = 0; for (int j = 0; j < p - 2; j++) s |= u[LP[2 + j]] << (j * w); return s;
}
FN void decode(i64 e, const i32* LP, const u32* LCOLS, i64 LMc, int p, int w, u32* a) {
    i64 pw = e / LMc, col = e - pw * LMc; u32 wm = (1u << w) - 1u, spec = LCOLS[col];
    a[LP[0]] = (u32)pw & wm; a[LP[1]] = (u32)(pw >> w);
    for (int j = 0; j < p - 2; j++) a[LP[2 + j]] = (spec >> (j * w)) & wm;
}
/* per entry e0 + i of a layout: the home entry of the representative of its orbit (the smallest home entry among its
   images), the phase code of an element that reaches it (+ Mr if only antiunitary ones do), the number of elements that
   reach it (+ 1024 (1 + D) if both kinds do, D = code of an antiunitary one - code of a unitary one) and whether two of
   one kind differ in code (then the orbit carries no vector).  As edc.ed.glayout._canon_anti, all elements enumerated;
   code of g on a state with nn up spins: MC0[g] + nn TW[g] (mod Mr). */
KERNEL canon(i64 e0, i64 n, int p, int w, int ng, int Mr, const i32* WTT, const i32* SRC, const i32* MC0, const i32* TW,
             const i32* AN, const i32* LP, const u32* LCOLS, i64 LMc, const i32* HP, const u32* HREP, const i32* HCOL, i64 HMc,
             i64* best, i32* code, i32* cnt, u8* bad) {
    FOR(i, n) {
        u32 a[8], u[8]; decode(e0 + i, LP, LCOLS, LMc, p, w, a);
        int nn = 0; for (int t = 0; t < p; t++) nn += POPC(a[t]);
        i64 NW = (i64)1 << w, bst = 0x7fffffffffffffffLL; int ct = 0, bd = 0, cu = 0, hu = 0, ca = 0, ha = 0;
        for (int g = 0; g < ng; g++) {
            apply_g(WTT, SRC, g, p, NW, a, u); u32 s = spec_of(u, HP, p, w);
            if (HREP[s] == s) {
                i64 ee = (i64)(u[HP[0]] | (u[HP[1]] << w)) * HMc + HCOL[s];
                int cd = (int)(((i64)MC0[g] + (i64)nn * TW[g]) % Mr), an = AN[g];
                if (ee < bst) { bst = ee; ct = 1; bd = 0; hu = !an; ha = an; cu = cd; ca = cd; }
                else if (ee == bst) {
                    ct++;
                    if (an) { if (ha && cd != ca) bd = 1; if (!ha) { ca = cd; ha = 1; } }
                    else { if (hu && cd != cu) bd = 1; if (!hu) { cu = cd; hu = 1; } }
                }
            }
        }
        best[i] = bst; code[i] = hu ? cu : ca + Mr; bad[i] = (u8)bd;
        cnt[i] = ct + ((hu && ha) ? 1024 * (1 + ((ca - cu) % Mr + Mr) % Mr) : 0);
    }
}
/* fold table of the pair t of the orbit of layout L (d brings t onto L): for every row (home entry HE[r]) the entry of
   layout L that holds the image d(state), its spectator brought to the representative by KEL, and the phase code of the
   composite element kel d */
KERNEL foldtab(i64 n, int p, int w, int Mr, int ng, const i64* HE, const i32* HP, const u32* HCOLS, i64 HMc,
               const i32* WTT, const i32* SRC, int d, const i32* LP, const i32* LKEL, const i32* LCOL, i64 LMc,
               const i32* MUL, const i32* MC0, const i32* TW, const i32* AN, u32* F, i32* FCODE) {
    FOR(r, n) {
        u32 a[8], u[8], v[8]; decode(HE[r], HP, HCOLS, HMc, p, w, a);
        int nn = 0; for (int t = 0; t < p; t++) nn += POPC(a[t]);
        i64 NW = (i64)1 << w;
        apply_g(WTT, SRC, d, p, NW, a, u); int kel = LKEL[spec_of(u, LP, p, w)];
        apply_g(WTT, SRC, kel, p, NW, u, v);
        F[r] = (u32)((i64)(v[LP[0]] | (v[LP[1]] << w)) * LMc + LCOL[spec_of(v, LP, p, w)]);
        int c = MUL[kel * ng + d];
        FCODE[r] = (int)(((i64)MC0[c] + (i64)nn * TW[c]) % Mr) + Mr * AN[c];
    }
}
/* representative state of every row (site bits) and its number of up spins */
KERNEL repstate(i64 n, int p, int w, const i64* HE, const i32* HP, const u32* HCOLS, i64 HMc, const unsigned long long* PW2S,
                unsigned long long* key, u8* nup) {
    FOR(r, n) {
        u32 a[8]; decode(HE[r], HP, HCOLS, HMc, p, w, a);
        unsigned long long s = 0; int nn = 0; i64 NW = (i64)1 << w;
        for (int t = 0; t < p; t++) { s |= PW2S[t * NW + a[t]]; nn += POPC(a[t]); }
        key[r] = s; nup[r] = (u8)nn;
    }
}
'''

CPAIR = r'''
#include <stdint.h>
#include <complex.h>
#include <math.h>
#include <omp.h>
#include <string.h>
#include <stdlib.h>
typedef double _Complex cplx;
/* Y = H_q X on one layout: rows = pair words wd (0 .. 2^(2w) - 1), M columns (spectator words COLS) */
void npair(const cplx* restrict X, cplx* restrict Y, const uint32_t* COLS, int64_t M, int64_t nrow, const uint32_t* MASK,
           const double* JXY, const double* JZ, int nb, double dsum, double hf, int w, int nfl, const int32_t* FB,
           const uint32_t* PM, const uint32_t* SM, const cplx* CT, uint32_t ctnz) {
    #pragma omp parallel for schedule(static)
    for (int64_t r = 0; r < nrow; r++) {
        uint32_t wd = (uint32_t)r; double d = dsum - hf * (double)(__builtin_popcount(wd) - w);
        const cplx* xs[64]; double c2[64]; int k = 0;
        for (int b = 0; b < nb; b++) {
            uint32_t m = MASK[b], t = wd & m;
            if (t && t != m) { d -= 0.5 * JZ[b]; xs[k] = X + (int64_t)(wd ^ m) * M; c2[k++] = JXY[b]; }
        }
        int pc[192]; const cplx* xf[64]; int up[64];
        for (int f = 0; f < nfl; f++) {
            for (int q = 0; q < 3; q++) pc[3 * f + q] = __builtin_popcount(wd & PM[3 * f + q]);
            uint32_t bit = 1u << FB[f]; xf[f] = X + (int64_t)(wd ^ bit) * M; up[f] = (wd & bit) != 0;
        }
        const cplx* x = X + r * M; cplx* y = Y + r * M;
        for (int64_t c = 0; c < M; c++) {
            uint32_t sp = COLS[c]; cplx ex = 0, fl = 0;
            for (int j = 0; j < k; j++) ex += c2[j] * xs[j][c];
            for (int f = 0; f < nfl; f++) {
                int idx = 9 * (pc[3 * f] + __builtin_popcount(sp & SM[3 * f])) + 3 * (pc[3 * f + 1] + __builtin_popcount(sp & SM[3 * f + 1]))
                        + (pc[3 * f + 2] + __builtin_popcount(sp & SM[3 * f + 2]));
                if ((ctnz >> idx) & 1u) fl += (up[f] ? CT[idx] : conj(CT[idx])) * xf[f][c];
            }
            y[c] = d * x[c] + 0.5 * ex + fl;
        }
    }
}
/* vector operations, fixed static schedule and per-thread partial sums in thread order: reproducible for a thread count */
static int nthr(void) { int nt = omp_get_max_threads(); return nt > 256 ? 256 : nt; }
void zdotc(int64_t n, const cplx* x, const cplx* y, double* out) {
    int nt = nthr(); double pr[256], pi[256];
    #pragma omp parallel num_threads(nt)
    { int t = omp_get_thread_num(); cplx s = 0;
      #pragma omp for schedule(static) nowait
      for (int64_t k = 0; k < n; k++) s += conj(x[k]) * y[k];
      pr[t] = creal(s); pi[t] = cimag(s); }
    double a = 0, b = 0; for (int t = 0; t < nt; t++) { a += pr[t]; b += pi[t]; } out[0] = a; out[1] = b;
}
void zsub(int64_t n, double a, const cplx* x, cplx* y) {
    #pragma omp parallel for schedule(static)
    for (int64_t k = 0; k < n; k++) y[k] -= a * x[k];
}
void zscal(int64_t n, double a, cplx* x) {
    #pragma omp parallel for schedule(static)
    for (int64_t k = 0; k < n; k++) x[k] *= a;
}
/* out = sum m conj(v) r, sum m^2 conj(v) r (re, im each), m = nup - N/2 per row */
void mdots(int64_t n, const cplx* v, const cplx* r, const uint8_t* nup, double half, double* out) {
    int nt = nthr(); double p[256][4];
    #pragma omp parallel num_threads(nt)
    { int t = omp_get_thread_num(); cplx s1 = 0, s2 = 0;
      #pragma omp for schedule(static) nowait
      for (int64_t k = 0; k < n; k++) { double m = (double)nup[k] - half; cplx z = conj(v[k]) * r[k]; s1 += m * z; s2 += (m * m) * z; }
      p[t][0] = creal(s1); p[t][1] = cimag(s1); p[t][2] = creal(s2); p[t][3] = cimag(s2); }
    for (int q = 0; q < 4; q++) { double s = 0; for (int t = 0; t < nt; t++) s += p[t][q]; out[q] = s; }
}
/* random complex Gaussian per row from the counter of nou1_ftlm.zrandn with the representative state as the counter:
   the vector of the full space where the group is trivial; rows that hold one real number keep the real part; with
   nsel >= 0 only the rows with nsel up spins */
static inline unsigned long long sm64(unsigned long long z) { z += 0x9e3779b97f4a7c15ULL; z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ULL;
    z = (z ^ (z >> 27)) * 0x94d049bb133111ebULL; return z ^ (z >> 31); }
void zrand(int64_t n, unsigned long long seed, const unsigned long long* key, const uint8_t* rr, const uint8_t* nup, int nsel, cplx* x) {
    #pragma omp parallel for schedule(static)
    for (int64_t k = 0; k < n; k++) {
        unsigned long long s = key[k];
        unsigned long long a = sm64(seed * 0x100000001b3ULL ^ (2 * s)), b = sm64(seed * 0x100000001b3ULL ^ (2 * s + 1));
        double u1 = ((a >> 11) + 0.5) * (1.0 / 9007199254740992.0), u2 = (b >> 11) * (1.0 / 9007199254740992.0);
        double rad = sqrt(-2.0 * log(u1)), re = rad * cos(6.283185307179586 * u2), im = rr[k] ? 0.0 : rad * sin(6.283185307179586 * u2);
        if (nsel >= 0 && nup[k] != nsel) { re = 0.0; im = 0.0; }
        x[k] = re + I * im;
    }
}
/* the same per number of up spins (slices, nb of them): out[nb] = Re sum over the slice of conj(x) y */
void sdots(int64_t n, const cplx* x, const cplx* y, const uint8_t* nup, int nb, double* out) {
    int nt = nthr(); double* p = (double*)calloc((size_t)nt * nb, sizeof(double));
    #pragma omp parallel num_threads(nt)
    { int t = omp_get_thread_num(); double* q = p + (size_t)t * nb;
      #pragma omp for schedule(static) nowait
      for (int64_t k = 0; k < n; k++) q[nup[k]] += creal(x[k]) * creal(y[k]) + cimag(x[k]) * cimag(y[k]); }
    for (int s = 0; s < nb; s++) { double a = 0; for (int t = 0; t < nt; t++) a += p[(size_t)t * nb + s]; out[s] = a; }
    free(p);
}
/* reorthogonalisation against k kept vectors (rows of Q, stride ld), in chunks of rows: c = Q^* w with per-thread
   partial sums in thread order, and w -= Q^T c */
#define RCH 256
void qhw(int64_t n, int k, const cplx* Q, int64_t ld, const cplx* w, cplx* c) {
    int nt = nthr(); cplx* p = (cplx*)calloc((size_t)nt * k, sizeof(cplx)); int64_t nc = (n + RCH - 1) / RCH;
    #pragma omp parallel num_threads(nt)
    { int t = omp_get_thread_num(); cplx* q = p + (size_t)t * k;
      #pragma omp for schedule(static) nowait
      for (int64_t b = 0; b < nc; b++) {
          int64_t i0 = b * RCH, i1 = i0 + RCH < n ? i0 + RCH : n;
          for (int j = 0; j < k; j++) { const cplx* r = Q + (int64_t)j * ld; cplx s = 0; for (int64_t i = i0; i < i1; i++) s += conj(r[i]) * w[i]; q[j] += s; }
      } }
    for (int j = 0; j < k; j++) { cplx s = 0; for (int t = 0; t < nt; t++) s += p[(size_t)t * k + j]; c[j] = s; }
    free(p);
}
void wmqc(int64_t n, int k, const cplx* Q, int64_t ld, const cplx* c, cplx* w) {
    int64_t nc = (n + RCH - 1) / RCH;
    #pragma omp parallel for schedule(static)
    for (int64_t b = 0; b < nc; b++) {
        int64_t i0 = b * RCH, i1 = i0 + RCH < n ? i0 + RCH : n; cplx s[RCH];
        for (int64_t i = i0; i < i1; i++) s[i - i0] = 0;
        for (int j = 0; j < k; j++) { const cplx* r = Q + (int64_t)j * ld; cplx cj = c[j]; for (int64_t i = i0; i < i1; i++) s[i - i0] += cj * r[i]; }
        for (int64_t i = i0; i < i1; i++) w[i] -= s[i - i0];
    }
}
void ssub(int64_t n, const double* c, const cplx* x, cplx* y, const uint8_t* nup) {
    #pragma omp parallel for schedule(static)
    for (int64_t k = 0; k < n; k++) y[k] -= c[nup[k]] * x[k];
}
void sscal(int64_t n, const double* c, cplx* x, const uint8_t* nup) {
    #pragma omp parallel for schedule(static)
    for (int64_t k = 0; k < n; k++) x[k] *= c[nup[k]];
}
'''

CUPAIR = r'''
#include <cupy/complex.cuh>
typedef complex<double> Z;
#ifndef NBC
#define NBC 0
#endif
#ifndef NFC
#define NFC 0
#endif
// Y = H_q X on one layout, one entry per thread: row (pair word) i / M, column i % M (columns adjacent in memory)
extern "C" __global__ void npair(const Z* __restrict__ X, Z* __restrict__ Y, const unsigned int* __restrict__ COLS, int M, long long n,
        const unsigned int* __restrict__ MASK, const double* __restrict__ JXY, const double* __restrict__ JZ, int nb, double dsum, double hf,
        int w, int nfl, const int* __restrict__ FB, const unsigned int* __restrict__ PM, const unsigned int* __restrict__ SM,
        const Z* __restrict__ CT, unsigned int ctnz) {
    long long i = (long long)blockIdx.x * blockDim.x + threadIdx.x; if (i >= n) return;
    long long r = i / M; int col = (int)(i - r * M);
    unsigned int wd = (unsigned int)r, sp = COLS[col];
    double d = dsum - hf * (double)(__popc(wd) - w);
    Z ex = 0.0, fl = 0.0;
#if NBC
#pragma unroll
    for (int b = 0; b < NBC; b++) {
#else
    for (int b = 0; b < nb; b++) {
#endif
        unsigned int m = MASK[b], t = wd & m;
        if (t && t != m) { d -= 0.5 * JZ[b]; ex += JXY[b] * X[(long long)(wd ^ m) * M + col]; }
    }
#if NFC
#pragma unroll
    for (int f = 0; f < NFC; f++) {
#else
    for (int f = 0; f < nfl; f++) {
#endif
        int idx = 9 * (__popc(wd & PM[3 * f]) + __popc(sp & SM[3 * f])) + 3 * (__popc(wd & PM[3 * f + 1]) + __popc(sp & SM[3 * f + 1]))
                + (__popc(wd & PM[3 * f + 2]) + __popc(sp & SM[3 * f + 2]));
        if ((ctnz >> idx) & 1u) {
            unsigned int bit = 1u << FB[f]; Z c = CT[idx]; if (!(wd & bit)) c = conj(c);
            fl += c * X[(long long)(wd ^ bit) * M + col];
        }
    }
    Y[i] = d * X[i] + 0.5 * ex + fl;
}
'''

SM64_CU = r'''
__device__ __forceinline__ unsigned long long sm64(unsigned long long z) { z += 0x9e3779b97f4a7c15ULL; z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ULL;
    z = (z ^ (z >> 27)) * 0x94d049bb133111ebULL; return z ^ (z >> 31); }
'''

_CLIB = {}


def _cpu_lib():
    if 'nou1' not in _CLIB:
        lib = edc.compile_source(BUILD + CPAIR, 'nou1lay')[0]
        V, I64, D, I32, U64 = ctypes.c_void_p, ctypes.c_int64, ctypes.c_double, ctypes.c_int, ctypes.c_ulonglong
        lib.zsub.argtypes = [I64, D, V, V]; lib.zscal.argtypes = [I64, D, V]; lib.zdotc.argtypes = [I64, V, V, V]
        lib.mdots.argtypes = [I64, V, V, V, D, V]; lib.zrand.argtypes = [I64, U64, V, V, V, I32, V]
        lib.sdots.argtypes = [I64, V, V, V, I32, V]; lib.ssub.argtypes = [I64, V, V, V, V]; lib.sscal.argtypes = [I64, V, V, V]
        lib.qhw.argtypes = [I64, I32, V, I64, V, V]; lib.wmqc.argtypes = [I64, I32, V, I64, V, V]
        for f in ('zsub', 'zscal', 'zdotc', 'mdots', 'zrand', 'sdots', 'ssub', 'sscal', 'qhw', 'wmqc'):
            getattr(lib, f).restype = None
        _CLIB['nou1'] = lib
    return _CLIB['nou1']


# ---------------------------------------------------------------- geometry and group

def bond_direction(cl, a, b):
    """0, 1, 2 for bonds along a1, a2, a2 - a1 (either orientation), from the nearest periodic image (as nou1_ftlm)"""
    T1 = cl.cart @ cl.M[:, 0]; T2 = cl.cart @ cl.M[:, 1]
    d0 = cl.cartesian(b) - cl.cartesian(a); best = None
    for m in range(-2, 3):
        for n in range(-2, 3):
            d = d0 + m*T1 + n*T2
            if abs(np.hypot(*d) - 1) < 1e-9:
                best = d; break
        if best is not None:
            break
    assert best is not None, (a, b)
    ang = math.degrees(math.atan2(best[1], best[0])) % 180.0
    return {0: 0, 60: 1, 120: 2}[int(round(ang)) % 180]


def bond_table(cl):
    """{(a, b): direction} over the nearest-neighbour bonds, a < b; every site has two neighbours per direction"""
    dirs = {(int(a), int(b)): bond_direction(cl, int(a), int(b)) for a, b in cl.bonds(1)}
    nb = [[[] for _ in range(3)] for _ in range(cl.N)]
    for (a, b), d in dirs.items():
        nb[a][d].append(b); nb[b][d].append(a)
    assert all(len(nb[i][d]) == 2 for i in range(cl.N) for d in range(3)), 'site-factored V_zpm: two neighbours per direction'
    return dirs, nb


def _ratio(dirs, perm, anti):
    """The phase g_{perm(ij)} / g_ij (anti: / g_ij^*) if it is the same cube root of unity on every bond, as an exponent
    c with ratio = w^c; else None"""
    out = None
    for (a, b), d in dirs.items():
        a2, b2 = int(perm[a]), int(perm[b]); d2 = dirs.get((min(a2, b2), max(a2, b2)))
        if d2 is None:
            return None
        r = GAMMA[d2]/(GAMMA[d].conjugate() if anti else GAMMA[d])
        c = next((c for c in range(3) if abs(r - W3**c) < 1e-9), None)
        if c is None or (out is not None and c != out):
            return None
        out = c
    return out


def rotation_ops(cl, ops=None):
    return [o for o in cl.point_ops() if (o == 'E' or o.startswith('R')) and (ops is None or o in ops)]


def mirror_ops(cl, ops=None):
    """Mirrors of the cluster that give an antiunitary symmetry of the model (always, on the triangular lattice:
    g_{S(ij)} = w^c g_ij^*)"""
    dirs, _ = bond_table(cl)
    return [o for o in cl.point_ops() if o.startswith('S') and (ops is None or o in ops) and _ratio(dirs, cl.point_perm(o), True) is not None]


def _kkey(cl, k):
    return tuple(int(round((float(v) % (2*math.pi))/(2*math.pi)*4*cl.Nc)) % (4*cl.Nc) for v in k)


def blocks(cl, ops=None, nosym=False):
    """The distinct blocks of the magnetic group: one momentum of each orbit under the rotations (unitary) and the
    mirrors (antiunitary, k -> -S k), every 1D irrep of the little group of the rotations at it, and the multiplicity (size
    of the orbit: those blocks have the same levels).  ops: the point operations allowed (None: all of the cluster)."""
    if nosym:
        return [dict(k=(0.0, 0.0), irrep=None, mult=1, nosym=True)]
    rot, mir = rotation_ops(cl, ops), mirror_ops(cl, ops); seen = set(); out = []
    for k in cl.momenta():
        if _kkey(cl, k) in seen:
            continue
        orbit = {_kkey(cl, k)}; frontier = [np.array(k, float)]
        while frontier:
            kk = frontier.pop()
            for im in [cl.act_k(o, kk) for o in rot] + [-cl.act_k(o, kk) for o in mir]:
                if _kkey(cl, im) not in orbit:
                    orbit.add(_kkey(cl, im)); frontier.append(im)
        seen |= orbit
        table = cl.irrep_table(k, allowed=tuple(rot))
        for name in sorted(table, key=lambda s: int(s[1:])):
            out.append(dict(k=tuple(float(v) for v in k), irrep=name, chars={o: complex(c) for o, c in table[name].items()},
                            mult=len(orbit), nosym=False))
    return out


class _Lay:
    pass


class NoU1LayoutEngine:
    """One block (k, irrep of the rotations of the little group; real form through a mirror where one conjugates it) of
    the model of this module.  matvec(x, y): y = H x in the compact basis (real-linear in the real form); set_params()
    changes J_z, alpha, h, l_zpm with every table kept (block-outer reuse over fields and couplings)."""

    def __init__(self, cl, k=(0.0, 0.0), irrep='X0', ops=None, real_form=True, nosym=False, device='cpu', Jz=1.0, alpha=0.595,
                 hz=0.0, lzpm=0.0, log=None):
        t0 = time.perf_counter(); log = log or (lambda *a: None); self.log = log
        self.cl, self.N, self.device = cl, cl.N, device; N = cl.N
        assert N <= 63
        if device == 'gpu':
            import cupy as xp
        else:
            xp = np
        self.xp = xp
        self.dirs, self.nbr = bond_table(cl)
        # ---- the unitary group (translations times rotations), the twist exponent of every element
        if nosym:
            perms, chars = [list(range(N))], [1.0+0j]
        else:
            rot = tuple(rotation_ops(cl, ops)); perms, chars, _ = cl.group(k, irrep, allowed=rot)
        perms = np.array(perms, np.int64); chars = np.array(chars, complex); n0 = len(perms)
        a = []
        for q in perms:
            c = _ratio(self.dirs, q, False); assert c is not None, 'a group element does not keep the bond phases up to a cube root of unity'
            a.append((-c) % 3)                                   # g_{g(ij)} = w^-a g_ij, U_g = w^(a N_up) P_g
        a = np.array(a, np.int64)
        # ---- real form: a mirror S with chi(S g S) = chi(g)^* on the block's group
        self.antiunitary, self.conjugating, self.theta = False, None, 0.0
        anti0 = np.zeros(n0, np.int64)
        if real_form and not nosym:
            index = {tuple(int(v) for v in p): complex(c) for p, c in zip(perms, chars)}
            for name in mirror_ops(cl, ops):
                F = np.array(cl.point_perm(name), np.int64); Fi = np.argsort(F)
                if not all(abs(index.get(tuple(int(v) for v in Fi[q[F]]), 9.0) - np.conj(c)) < 1e-9 for q, c in zip(perms, chars)):
                    continue
                c = _ratio(self.dirs, F, True)                      # g_{S(ij)} = w^c g_ij^*: P_S H' P_S^-1 = H'^* for
                self.antiunitary, self.conjugating = True, name; self.theta = math.pi/2 + math.pi*c/3   # S+ -> e^{i theta} S+
                perms = np.concatenate([perms, F[perms]]); chars = np.concatenate([chars, np.conj(chars)])
                anti0 = np.concatenate([anti0, np.ones(n0, np.int64)]); a = np.concatenate([a, a])
                break
        ng = len(perms); self.ng, self.n0 = ng, n0
        assert (perms[0] == np.arange(N)).all() and ng < 1024
        # ---- phase codes: chi_n(g) = chi(g) w^(-a_g n), roots of unity of order Mr
        twist = bool(np.any(a % 3))
        Mr = next((m for m in range(1, 63 if self.antiunitary else 257)
                   if np.abs(chars**m - 1).max() < 1e-8 and (not twist or m % 3 == 0)), None)
        assert Mr is not None, 'characters are not roots of unity of small order'
        mc0 = np.round(np.angle(chars)/(2*np.pi)*Mr).astype(np.int64) % Mr
        assert np.abs(np.exp(2j*np.pi*mc0/Mr) - chars).max() < 1e-8
        mc0 = np.where(anti0 == 1, (-mc0) % Mr, mc0)
        tw = ((-a*(Mr//3)) % Mr) if twist else np.zeros(ng, np.int64)
        self.Mr, self._mc0, self._tw, self._anti, self._a = Mr, mc0, tw, anti0, a
        self._perms = perms; self.chars = chars
        # multiplication table: MUL[g, h] = g h (h first)
        idx = {tuple(int(v) for v in p): i for i, p in enumerate(perms)}
        self._MUL = np.array([[idx[tuple(int(v) for v in perms[g][perms[h]])] for h in range(ng)] for g in range(ng)], np.int64)
        # ---- parts (sublattices) and the action on their words
        intra = lambda q: any(len({t for t in qq if t in (i, j)}) == 2 for i, j in self.dirs for qq in q)
        parts = next((q for q in GL.candidate_parts(cl) if GL.valid_parts(q, perms) and not intra(q)), None)
        assert parts is not None, 'no partition of the sites into parts that this group permutes'
        p, w = len(parts), len(parts[0]); self.p, self.w, self.parts = p, w, [list(q) for q in parts]
        assert 2*w <= 30 and (p - 2)*w <= 24 and p <= 8
        part_of = np.zeros(N, np.int64); bit_of = np.zeros(N, np.int64)
        for s, q in enumerate(parts):
            for b_, t in enumerate(q):
                part_of[t] = s; bit_of[t] = b_
        self._part_of, self._bit_of = part_of, bit_of
        assert all(part_of[i] != part_of[j] for i, j in self.dirs), 'a bond inside one part'
        NW = 1 << w; wm = NW - 1; words = np.arange(NW, dtype=np.int64); self.NW = NW
        PI = np.array([[part_of[perms[g, parts[s][0]]] for s in range(p)] for g in range(ng)])
        SRC = np.zeros((ng, p), np.int64); WTT = np.zeros((ng, p, NW), np.int64)
        for g in range(ng):
            for s in range(p):
                T = PI[g, s]; SRC[g, T] = s; img = np.zeros(NW, np.int64)
                for c in range(w):
                    img |= ((words >> c) & 1) << bit_of[perms[g, parts[s][c]]]
                WTT[g, T] = img
        self._PI, self._SRC, self._WTT = PI, SRC, WTT
        PW2S = np.zeros((p, NW), np.uint64)                      # part word -> site bits
        for s in range(p):
            for c in range(w):
                PW2S[s] |= (((words >> c) & 1) << parts[s][c]).astype(np.uint64)
        # ---- pairs of parts, their orbits, layouts
        rep, orbit = {}, {}
        for q in [(x, y) for x in range(p) for y in range(x + 1, p)]:
            if q in rep:
                continue
            orb = sorted({tuple(sorted((int(PI[g, q[0]]), int(PI[g, q[1]])))) for g in range(ng)})
            for t in orb:
                rep[t] = orb[0]
            orbit[orb[0]] = orb
        self._lays = {q: self._layout_tables(q, orbit[q]) for q in sorted(orbit)}
        nbonds = sum(len(L.bonds)*len(L.D) for L in self._lays.values())
        assert nbonds == len(self.dirs), 'the bonds of the layouts do not add up to the model (not invariant under the group?)'
        self._flip_weights()
        self._home = H = self._lays[sorted(self._lays)[0]]
        # ---- native code
        anti = self.antiunitary
        if device == 'gpu':
            self._cu = xp.RawModule(code=BUILD, options=('-std=c++17',))
            src = GL.CUDA.replace('TYPE', 'complex<double>').replace('ACC_T', 'complex<double>').replace('REALBLOCK', '0')
            src = src.replace('STORE_R', 'double').replace('ANTIU', '1' if anti else '0').replace('HAS_DIAG', '0').replace('ROW_T', 'unsigned int')
            self._glsrc = src
        self._g = dict(WTT=self._dev(WTT.reshape(-1).astype(np.int32)), SRC=self._dev(SRC.reshape(-1).astype(np.int32)),
                       MC0=self._dev(mc0.astype(np.int32)), TW=self._dev(tw.astype(np.int32)), AN=self._dev(anti0.astype(np.int32)),
                       MUL=self._dev(self._MUL.reshape(-1).astype(np.int32)), PW2S=self._dev(PW2S.reshape(-1)))
        # ---- compact basis: home entries that are the smallest of their orbit and carry a vector
        E0 = H.nexp; best, code, cnt, bad = self._canon(H)
        ok = (best == xp.arange(E0, dtype=np.int64)) & (bad == 0)
        cs = xp.cumsum(ok, dtype=np.int64); dim = int(cs[-1]) if E0 else 0
        cid = xp.where(ok, cs - 1, NONE32).astype(np.int64)
        assert dim < 2**32 - 1
        self.dim = dim; self._CE = xp.flatnonzero(ok).astype(np.int64); SGp = cnt[self._CE].astype(np.int64)
        H.P = xp.where(bad == 0, cid[best], NONE32).astype(np.uint32); del cid, cs, ok
        # size classes (glayout): stabiliser size, packed with the self-conjugate phase in a real form
        cnts = np.zeros(65536, np.int64)
        if dim:
            b_ = xp.bincount(SGp, minlength=65536); cnts += b_.get() if xp is not np else b_
        sizes = np.flatnonzero(cnts); sidx = np.zeros(65536, np.int64); sidx[sizes] = np.arange(len(sizes))
        self._SIDX = xp.asarray(sidx); self._SGrow = SGp
        MP = Mr*(2 if anti else 1); ncl = max(len(sizes), 1); self._MP = MP
        self._ctype = np.uint8 if MP*ncl <= 256 else np.uint16; assert MP*ncl <= 65536
        if len(sizes) == 0:
            sz, scd = np.ones(1), np.zeros(1, np.int64)
        elif anti:
            sz, scd = (sizes & 1023).astype(float), sizes >> 10
        else:
            sz, scd = sizes.astype(float), np.zeros(len(sizes), np.int64)
        hf = np.where(scd > 0, np.exp(1j*np.pi*(scd - 1)/Mr), 1.0); pcode = np.arange(MP) % Mr; pan = np.arange(MP) >= Mr
        ph = np.exp(2j*np.pi*pcode/Mr)
        te = (np.sqrt(sz)[:, None]*ph[None, :]*np.where(pan[None, :], np.conj(hf)[:, None], hf[:, None])).ravel()
        tf = (ph[None, :]*(np.conj(hf)/np.sqrt(sz))[:, None]).ravel()
        self._TE, self._TF = self._dev(te.astype(np.complex128)), self._dev(tf.astype(np.complex128))
        self._CJ = self._dev((pan[None, :].astype(np.uint8) + 2*(scd > 0)[:, None].astype(np.uint8)).ravel().copy())
        self._sc_class = scd > 0
        H.PC = self._code(code, H.P); del best, code, cnt, bad
        # rows: representative states (start-vector counters), up spins, self-conjugate rows
        self.keys = xp.zeros(max(dim, 1), np.uint64); self.nup = xp.zeros(max(dim, 1), np.uint8)
        if dim:
            self._launch('repstate', dim, (np.int64(dim), np.int32(p), np.int32(w), self._CE, H.LP, H.COLS, np.int64(H.Mc),
                                           self._g['PW2S'], self.keys, self.nup))
        sc = xp.asarray(self._sc_class)[self._SIDX[SGp]] if (anti and dim) else xp.zeros(max(dim, 1), bool)
        self.realrow = sc.astype(np.uint8) if dim else xp.zeros(1, np.uint8)
        self.selfconjugate = int(sc.sum()) if dim else 0
        self.levels = 2*dim - self.selfconjugate if anti else dim
        nb_ = N + 1
        rows_n = np.bincount(self._host(self.nup[:dim]).astype(np.int64), minlength=nb_)[:nb_] if dim else np.zeros(nb_, np.int64)
        sc_n = np.bincount(self._host(self.nup[:dim][sc]).astype(np.int64), minlength=nb_)[:nb_] if (dim and self.selfconjugate) else np.zeros(nb_, np.int64)
        self.levels_n = (2*rows_n - sc_n) if anti else rows_n
        # ---- the other layouts' expansion tables, the fold tables of every layout
        for q in sorted(self._lays):
            L = self._lays[q]
            if L is not H:
                best, code, cnt, bad = self._canon(L); rows = xp.where(bad == 0, H.P[best], NONE32).astype(np.uint32)
                L.P = rows; L.PC = self._code(code, rows); del best, code, cnt, bad
            L.F, L.FC = [], []
            for d in L.D:
                F = xp.zeros(max(dim, 1), np.uint32); FCODE = xp.zeros(max(dim, 1), np.int32)
                if dim:
                    self._launch('foldtab', dim, (np.int64(dim), np.int32(p), np.int32(w), np.int32(Mr), np.int32(ng), self._CE, H.LP, H.COLS,
                                                  np.int64(H.Mc), self._g['WTT'], self._g['SRC'], np.int32(d), L.LP, L.KEL, L.COL, np.int64(L.Mc),
                                                  self._g['MUL'], self._g['MC0'], self._g['TW'], self._g['AN'], F, FCODE))
                L.F.append(F[:dim] if dim else F[:0])
                L.FC.append((FCODE[:dim].astype(np.int64) + MP*self._SIDX[SGp]).astype(self._ctype) if dim else xp.zeros(0, self._ctype))
            L.FP = L.FCP = None
        self._SG = SGp
        Emax = max(L.nexp for L in self._lays.values())
        self._X = xp.empty(max(Emax, 1), np.complex128); self._Y = xp.empty(max(Emax, 1), np.complex128)
        if device == 'gpu':
            mod = xp.RawModule(code=self._glsrc.replace('CODE_T', 'unsigned char' if self._ctype is np.uint8 else 'unsigned short')
                               .replace('CONJ(', 'conj(').replace('VEC2_T', 'double2')
                               .replace('ATOMIC_ADD(y + j, v);', 'atomicAdd((double*)(y + j), (double)v.real()); atomicAdd((double*)(y + j) + 1, (double)v.imag());'),
                               options=('-std=c++17',))
            self._ke, self._kf, self._kfm = mod.get_function('expand'), mod.get_function('fold'), mod.get_function('foldm')
            self._kpn = {}; self._vk = _gpu_vector_kernels()
        else:
            self._gl = GL._cpu_library(False, self._ctype, antiunitary=anti); self._nl = _cpu_lib()
        self.set_params(Jz, alpha, hz, lzpm)
        if device == 'gpu':
            xp.get_default_memory_pool().free_all_blocks()
        self.setup_seconds = time.perf_counter() - t0
        log(f'nou1 layout engine: {p} parts of {w} sites, group {ng} ({"real form, " + self.conjugating if anti else "complex"}), '
            f'{dim:,d} rows, {self.levels:,d} levels, layouts {[L.nexp for L in self._lays.values()]}, {self.setup_seconds:.1f} s')

    # ------------------------------------------------------------------ helpers
    def _dev(self, a):
        return self.xp.asarray(a)

    def _host(self, a):
        return a.get() if self.xp is not np else a

    def _launch(self, name, n, args):
        """a builder kernel of BUILD over n items: CUDA (one thread each) or C/OpenMP (pointers)"""
        if self.device == 'gpu':
            self._cu.get_function(name)((int((n + 255)//256),), (256,), args)
            return
        conv = []
        for x in args:
            if isinstance(x, np.ndarray):
                assert x.flags.c_contiguous; conv.append(ctypes.c_void_p(x.ctypes.data))
            elif isinstance(x, np.int64):
                conv.append(ctypes.c_int64(int(x)))
            elif isinstance(x, np.int32):
                conv.append(ctypes.c_int(int(x)))
            else:
                raise TypeError(type(x))
        getattr(_cpu_lib(), name)(*conv)

    def _code(self, phase, rows):
        """phase codes and rows (NONE = no row) -> codes that also carry the size class of the row (glayout._code)"""
        xp = self.xp; r = rows.astype(np.int64); ok = r < self.dim
        sg = self._SGrow[xp.where(ok, r, 0)] if self.dim else xp.zeros(len(r), np.int64)
        return (phase.astype(np.int64) + self._MP*xp.where(ok, self._SIDX[sg], 0)).astype(self._ctype)

    def _layout_tables(self, q, orb):
        """Layout of the pair q: K_q, spectator representatives and the element that reaches them, columns, the elements
        d_t (t in the orbit of q) that bring t onto q, the bonds of the pair"""
        p, w, ng, PI = self.p, self.w, self.ng, self._PI; NW = self.NW; xp = self.xp
        L = _Lay(); L.q = q; L.sp = [t for t in range(p) if t not in q]; ns = len(L.sp); NS = 1 << (ns*w)
        K = [g for g in range(ng) if {int(PI[g, q[0]]), int(PI[g, q[1]])} == set(q)]; assert K[0] == 0
        L.swap = any(int(PI[g, q[0]]) == q[1] for g in K)
        specs = np.arange(NS, dtype=np.int64); pw = [(specs >> (j*w)) & (NW - 1) for j in range(ns)]

        def image(g):
            img = np.zeros(NS, np.int64)
            for j, T in enumerate(L.sp):
                img |= self._WTT[g, T][pw[L.sp.index(int(self._SRC[g, T]))]] << (j*w)
            return img
        best = np.full(NS, 1 << 62, np.int64); kel = np.zeros(NS, np.int64)
        for g in K:
            img = image(g); m = img < best; best[m] = img[m]; kel[m] = g
        reps = np.unique(best); COL = np.full(NS, -1, np.int64); COL[reps] = np.arange(len(reps))
        L.Mc = len(reps); L.nexp = (1 << (2*w))*L.Mc; assert L.nexp < 2**32
        L.COLS = self._dev(reps.astype(np.uint32)); L.REP = self._dev(best.astype(np.uint32))
        L.KEL = self._dev(kel.astype(np.int32)); L.COL = self._dev(COL.astype(np.int32))
        L.LP = self._dev(np.array([q[0], q[1]] + L.sp + [0]*(8 - p), np.int32))
        unit = [g for g in range(ng) if not self._anti[g]] + [g for g in range(ng) if self._anti[g]]
        L.D = [next(g for g in unit if {int(PI[g, t[0]]), int(PI[g, t[1]])} == set(q)) for t in orb]
        L.orbit = orb
        pos = lambda i: int(self._bit_of[i]) + (0 if self._part_of[i] == q[0] else w)
        L.bonds = [(i, j) for i, j in self.dirs if {int(self._part_of[i]), int(self._part_of[j])} == set(q)]
        L.MASK = self._dev(np.array([(1 << pos(i)) | (1 << pos(j)) for i, j in L.bonds] or [0], np.uint32))
        assert len(L.bonds) <= 64
        return L

    def _flip_weights(self):
        """Which part of each layout flips its sites in V_zpm: every part once over the orbits; parts swapped by K_q flip
        together.  Exact 0/1 weights where possible, else every part of every layout with weight 1/(p - 1)."""
        import itertools
        reps = sorted(self._lays); p = self.p
        opts = {q: ([(0, 0), (1, 1)] if self._lays[q].swap else [(0, 0), (1, 0), (0, 1), (1, 1)]) for q in reps}

        def cover(choice):
            c = np.zeros(p)
            for q, (f0, f1) in zip(reps, choice):
                L = self._lays[q]
                for d in L.D:
                    inv = {int(self._PI[d, s]): s for s in range(p)}      # part that d maps onto q0, q1
                    c[inv[q[0]]] += f0; c[inv[q[1]]] += f1
            return c
        best = None
        for choice in itertools.product(*[opts[q] for q in reps]):
            if np.allclose(cover(choice), 1.0):
                n = sum(f0 + f1 for f0, f1 in choice)
                if best is None or n < best[0]:
                    best = (n, choice)
        choice = best[1] if best else [(1.0/(p - 1), 1.0/(p - 1))]*len(reps)
        assert np.allclose(cover(choice), 1.0)
        for q, (f0, f1) in zip(reps, choice):
            L = self._lays[q]; fw = f0 if f0 else f1; assert not (f0 and f1) or f0 == f1
            sites = ([s for s in self.parts[q[0]]] if f0 else []) + ([s for s in self.parts[q[1]]] if f1 else [])
            L.fw = float(fw); L.nfl = len(sites); assert L.nfl <= 64
            w = self.w; FB, PM, SM = [], [], []
            for i in sites:
                FB.append(int(self._bit_of[i]) + (0 if self._part_of[i] == q[0] else w))
                for d in range(3):
                    pm = sm = 0
                    for j in self.nbr[i][d]:
                        pj = int(self._part_of[j])
                        if pj in q:
                            pm |= 1 << (int(self._bit_of[j]) + (0 if pj == q[0] else w))
                        else:
                            sm |= 1 << (L.sp.index(pj)*w + int(self._bit_of[j]))
                    PM.append(pm); SM.append(sm)
            L.FB = self._dev(np.array(FB or [0], np.int32)); L.PM = self._dev(np.array(PM or [0], np.uint32))
            L.SM = self._dev(np.array(SM or [0], np.uint32))

    def _canon(self, L):
        xp = self.xp; H = self._home; E = L.nexp
        best = xp.empty(E, np.int64); code = xp.empty(E, np.int32); cnt = xp.empty(E, np.int32); bad = xp.empty(E, np.uint8)
        ch = 1 << 26
        for e0 in range(0, E, ch):
            n = min(ch, E - e0)
            self._launch('canon', n, (np.int64(e0), np.int64(n), np.int32(self.p), np.int32(self.w), np.int32(self.ng), np.int32(self.Mr),
                                      self._g['WTT'], self._g['SRC'], self._g['MC0'], self._g['TW'], self._g['AN'], L.LP, L.COLS,
                                      np.int64(L.Mc), H.LP, H.REP, H.COL, np.int64(H.Mc), best[e0:e0+n], code[e0:e0+n], cnt[e0:e0+n], bad[e0:e0+n]))
        assert self.ng*1 < 1024
        return best, code, cnt, bad

    # ------------------------------------------------------------------ couplings
    def set_params(self, Jz=1.0, alpha=0.595, hz=0.0, lzpm=0.0):
        """Couplings of the product; every table stays"""
        self.params = dict(Jz=float(Jz), alpha=float(alpha), hz=float(hz), lzpm=float(lzpm))
        ph = cmath.exp(1j*self.theta) if self.antiunitary else 1.0
        gs = [GAMMA[d].conjugate() for d in range(3)]
        for L in self._lays.values():
            nb = len(L.bonds); L.nb = nb
            L.JXY = self._dev(np.full(max(nb, 1), Jz*alpha)); L.JZ = self._dev(np.full(max(nb, 1), float(Jz)))
            L.dsum = 0.25*Jz*nb; L.hf = float(hz)/(self.p - 1)
            ct = np.zeros(27, complex); nz = 0
            for c0 in range(3):
                for c1 in range(3):
                    for c2 in range(3):
                        n0, n1, n2 = c0 - 1, c1 - 1, c2 - 1
                        if lzpm == 0 or L.fw == 0 or (n0 == n1 == n2):
                            continue
                        ix = 9*c0 + 3*c1 + c2
                        ct[ix] = L.fw*ph*(-0.5j)*lzpm*(n0*gs[0] + n1*gs[1] + n2*gs[2]); nz |= 1 << ix
            L.CT = self._dev(ct); L.ctnz = nz; L.nfl_run = L.nfl if nz else 0
        return self

    # ------------------------------------------------------------------ product
    def _pair_kernel(self, nb, nfl):
        k = self._kpn.get((nb, nfl))
        if k is None:
            mod = self.xp.RawModule(code=f'#define NBC {nb}\n#define NFC {nfl}\n' + CUPAIR, options=('-std=c++17',))
            k = self._kpn[(nb, nfl)] = mod.get_function('npair')
        return k

    def matvec(self, x, y):
        """y = H x (in the real form: x in the real space of the block)"""
        xp = self.xp; dim = self.dim; assert x.dtype == np.complex128 and y.dtype == np.complex128
        if self.device != 'gpu':
            if np.may_share_memory(x, y):
                x = x.copy()
            self._gl.fill0(ctypes.c_void_p(y.ctypes.data), ctypes.c_int64(dim))
        else:
            y[...] = 0
        if dim == 0:
            return y
        P_ = lambda a: ctypes.c_void_p(a.ctypes.data); I64 = ctypes.c_int64
        for q in sorted(self._lays):
            L = self._lays[q]; n = L.nexp; X, Y = self._X[:n], self._Y[:n]; nrow = 1 << (2*self.w)
            if self.device == 'gpu':
                g = ((n + 255)//256,); b = (256,)
                self._ke(g, b, (x, X, L.P, L.PC, self._TE, np.int64(n), np.int64(dim), self._CJ))
                self._pair_kernel(L.nb, L.nfl_run)(g, b, (X, Y, L.COLS, np.int32(L.Mc), np.int64(n), L.MASK, L.JXY, L.JZ, np.int32(L.nb),
                                                          np.float64(L.dsum), np.float64(L.hf), np.int32(self.w), np.int32(L.nfl_run),
                                                          L.FB, L.PM, L.SM, L.CT, np.uint32(L.ctnz)))
                gd = ((dim + 255)//256,)
                if len(L.F) > 1:
                    if L.FP is None:
                        L.FP = xp.asarray(np.array([f.data.ptr for f in L.F], np.uint64)); L.FCP = xp.asarray(np.array([f.data.ptr for f in L.FC], np.uint64))
                    self._kfm(gd, b, (Y, y, L.FP, L.FCP, np.int32(len(L.F)), self._TF, np.int64(dim), self._CJ))
                else:
                    self._kf(gd, b, (Y, y, L.F[0], L.FC[0], self._TF, np.int64(dim), self._CJ))
            else:
                gl, nl = self._gl, self._nl
                gl.expand(P_(x), P_(X), P_(L.P), P_(L.PC), P_(self._TE), I64(n), I64(dim), P_(self._CJ))
                nl.npair(P_(X), P_(Y), P_(L.COLS), I64(L.Mc), I64(nrow), P_(L.MASK), P_(L.JXY), P_(L.JZ), ctypes.c_int(L.nb),
                         ctypes.c_double(L.dsum), ctypes.c_double(L.hf), ctypes.c_int(self.w), ctypes.c_int(L.nfl_run), P_(L.FB), P_(L.PM),
                         P_(L.SM), P_(L.CT), ctypes.c_uint32(L.ctnz))
                for F, FC in zip(L.F, L.FC):
                    gl.fold(P_(Y), P_(y), P_(F), P_(FC), P_(self._TF), I64(dim), P_(self._CJ))
        return y

    def time_matvec(self, reps=5):
        xp = self.xp; x = self.start_vector(12345); y = xp.empty_like(x); best = np.inf
        sync = (lambda: xp.cuda.Stream.null.synchronize()) if xp is not np else (lambda: None)
        for _ in range(reps + 1):
            sync(); t = time.perf_counter(); self.matvec(x, y); sync(); best = min(best, time.perf_counter() - t)
        return best

    @property
    def stored_bytes(self):
        n = 0
        for L in self._lays.values():
            n += L.P.nbytes + L.PC.nbytes + sum(f.nbytes for f in L.F) + sum(f.nbytes for f in L.FC)
        return int(n + self._X.nbytes + self._Y.nbytes + self.keys.nbytes + self.nup.nbytes + self.realrow.nbytes + self._CE.nbytes)

    # ------------------------------------------------------------------ vectors
    def zeros(self):
        return self.xp.zeros(max(self.dim, 1), np.complex128)[:self.dim]

    def start_vector(self, seed, nsel=-1):
        """complex Gaussian per row, counter = representative state (real part only on self-conjugate rows; with nsel >= 0
        only the rows with nsel up spins); not normalised"""
        x = self.zeros()
        if self.dim == 0:
            return x
        if self.device == 'gpu':
            self._vk['zrand'](self.keys[:self.dim], np.uint64(seed), self.realrow[:self.dim], self.nup[:self.dim], np.int32(nsel), x)
        else:
            P_ = lambda a: ctypes.c_void_p(a.ctypes.data)
            self._nl.zrand(self.dim, ctypes.c_ulonglong(seed), P_(self.keys), P_(self.realrow), P_(self.nup), nsel, P_(x))
        return x

    def dot(self, x, y):
        """<x|y> (complex)"""
        if self.device == 'gpu':
            return complex(self.xp.vdot(x, y))
        out = np.zeros(2); self._nl.zdotc(self.dim, ctypes.c_void_p(x.ctypes.data), ctypes.c_void_p(y.ctypes.data), ctypes.c_void_p(out.ctypes.data))
        return complex(out[0], out[1])

    def sub(self, a, x, y):
        """y -= a x (a real)"""
        if self.device == 'gpu':
            self._vk['zsub'](x, np.float64(a), y)
        else:
            self._nl.zsub(self.dim, float(a), ctypes.c_void_p(x.ctypes.data), ctypes.c_void_p(y.ctypes.data))

    def scal(self, a, x):
        if self.device == 'gpu':
            self._vk['zscal'](np.float64(a), x)
        else:
            self._nl.zscal(self.dim, float(a), ctypes.c_void_p(x.ctypes.data))

    def mdots(self, v, r):
        """(<v|M r>, <v|M^2 r>), M diagonal on the rows"""
        if self.device == 'gpu':
            if getattr(self, '_mdp', None) is None:
                self._mdp = self.xp.empty(4*MDOT_GRID, np.float64)
            self._vk['mdots']((MDOT_GRID,), (256,), (v, r, self.nup[:self.dim], np.int64(self.dim), np.float64(0.5*self.N), self._mdp))
            s = self._mdp.get().reshape(MDOT_GRID, 4).sum(0)
            return complex(s[0], s[1]), complex(s[2], s[3])
        out = np.zeros(4); P_ = lambda a: ctypes.c_void_p(a.ctypes.data)
        self._nl.mdots(self.dim, P_(v), P_(r), P_(self.nup), 0.5*self.N, P_(out))
        return complex(out[0], out[1]), complex(out[2], out[3])

    def sdots(self, x, y):
        """Re <x|y> per number of up spins (N + 1 values)"""
        nb = self.N + 1
        if self.device == 'gpu':
            if getattr(self, '_nup64', None) is None:
                self._nup64 = self.nup[:self.dim].astype(np.int64)
            z = self.xp.empty(self.dim, np.float64); self._vk['redot'](x, y, z)
            return self.xp.bincount(self._nup64, weights=z, minlength=nb)[:nb].get()
        out = np.zeros(nb); P_ = lambda a: ctypes.c_void_p(a.ctypes.data)
        self._nl.sdots(self.dim, P_(x), P_(y), P_(self.nup), nb, P_(out))
        return out

    def ssub(self, c, x, y):
        """y -= c[n_up] x"""
        c = np.ascontiguousarray(c, np.float64)
        if self.device == 'gpu':
            self._vk['ssub'](x, self.xp.asarray(c), self.nup[:self.dim], y)
        else:
            P_ = lambda a: ctypes.c_void_p(a.ctypes.data); self._nl.ssub(self.dim, P_(c), P_(x), P_(y), P_(self.nup))

    def sscal(self, c, x):
        c = np.ascontiguousarray(c, np.float64)
        if self.device == 'gpu':
            self._vk['sscal'](self.xp.asarray(c), self.nup[:self.dim], x)
        else:
            P_ = lambda a: ctypes.c_void_p(a.ctypes.data); self._nl.sscal(self.dim, P_(c), P_(x), P_(self.nup))

    # ------------------------------------------------------------------ FTLM
    def _reorth(self, Q, w):
        """w -= Q^T (Q^* w), twice (classical Gram-Schmidt, two GEMV per pass, nothing copied to the host); Q holds the
        kept vectors as rows; real form: the real part of the coefficients.  CPU: the C/OpenMP kernels qhw, wmqc (numpy's
        threaded BLAS next to the OpenMP threads of the product made the small GEMV of the tests several times slower)"""
        if self.device != 'gpu':
            k, n = Q.shape; c = np.empty(k, np.complex128); P_ = lambda a: ctypes.c_void_p(a.ctypes.data); ld = Q.strides[0]//16
            assert Q.strides[1] == 16 and w.flags.c_contiguous
            for _ in range(2):
                self._nl.qhw(n, k, P_(Q), ld, P_(w), P_(c))
                if self.antiunitary:
                    c.imag = 0.0
                self._nl.wmqc(n, k, P_(Q), ld, P_(c), P_(w))
            return w
        for _ in range(2):
            c = (Q @ w.conj()).conj()
            if self.antiunitary:
                c = c.real.astype(np.complex128)
            w -= c @ Q
        return w

    def lanczos_obs(self, x, NL):
        """Plain three-term Lanczos from x (normalised here, kept as r0) with <v_k|M r0>, <v_k|M^2 r0> per step, the
        recursion of nou1_ftlm.lanczos.  On a small block (D x steps <= REORTH, 64 MB of kept vectors) the Lanczos
        vectors are kept and w is fully reorthogonalised (twice): plain Lanczos that comes close to exhausting the
        space, or starts near an eigenvector (one N_up sector), loses orthogonality and leaves ~1e-9 errors in the
        weights.  Large blocks run the plain recursion.  Returns A, B, d1, d2 (numpy)."""
        nrm = math.sqrt(self.dot(x, x).real); r0 = x; self.scal(1.0/nrm, r0)
        v = r0.copy(); w = self.zeros(); vp = self.zeros(); A, B, d1, d2 = [], [], [], []; beta = 0.0; D = self.levels
        Q = self.xp.empty((min(NL, D), self.dim), np.complex128) if D*min(NL, D) <= REORTH else None
        for it in range(min(NL, D)):
            z1, z2 = self.mdots(v, r0); d1.append(z1); d2.append(z2)
            self.matvec(v, w)
            if it:
                self.sub(beta, vp, w)
            a = self.dot(v, w).real; A.append(a); self.sub(a, v, w)
            if Q is not None:
                Q[it] = v; self._reorth(Q[:it + 1], w)
            beta = math.sqrt(max(self.dot(w, w).real, 0.0))
            if it == min(NL, D) - 1 or beta < 1e-13:
                break
            B.append(beta); self.scal(1.0/beta, w)
            vp, v, w = v, w, vp
        return np.array(A), np.array(B), np.array(d1), np.array(d2)

    def lanczos_sliced(self, x, NL):
        """lambda = 0 (H conserves M): one Lanczos recursion per number of up spins n, all in one pass (one product per
        step).  The slice r_n of x starts recursion n; returns {n: (eta_n, A_n, B_n)} with eta_n = |r_n|^2 / |x|^2.  A small
        slice (levels x steps <= REORTH) is fully reorthogonalised on its own rows, as in lanczos_obs; if the kept vectors of
        the small slices exceed REORTH_TOTAL bytes, the slices with the most levels run unreorthogonalised (warning)."""
        nb = self.N + 1; nrm2 = self.sdots(x, x); tot = nrm2.sum()
        act = [n for n in range(nb) if nrm2[n] > 0 and self.levels_n[n] > 0]
        steps = {n: min(NL, int(self.levels_n[n])) for n in act}
        c = np.zeros(nb)
        for n in act:
            c[n] = 1.0/math.sqrt(nrm2[n])
        v = x; self.sscal(c, v)
        w = self.zeros(); vp = self.zeros(); A = {n: [] for n in act}; B = {n: [] for n in act}; beta = np.zeros(nb); done = set()
        nuph = self._host(self.nup[:self.dim]).astype(np.int64)
        small = {n: np.nonzero(nuph == n)[0] for n in act if self.levels_n[n]*steps[n] <= REORTH}
        nbytes = {n: 16*steps[n]*len(ix) for n, ix in small.items()}; tot_b = sum(nbytes.values())
        for n in sorted(small, key=lambda n: -int(self.levels_n[n])):
            if tot_b <= REORTH_TOTAL:
                break
            tot_b -= nbytes[n]; del small[n]
            self.log(f'warning: lanczos_sliced: slice n_up {n} ({int(self.levels_n[n]):,d} levels) not reorthogonalised (kept vectors over {REORTH_TOTAL >> 30} GB)')
        if small:
            self.log(f'lanczos_sliced: {len(small)} reorthogonalised slices, {tot_b/2**20:.1f} MB of kept vectors')
        Q = {n: self.xp.empty((steps[n], len(ix)), np.complex128) for n, ix in small.items()}
        small = {n: self.xp.asarray(ix) for n, ix in small.items()}
        for it in range(NL):
            live = [n for n in act if n not in done]
            if not live:
                break
            self.matvec(v, w)
            if it:
                self.ssub(beta, vp, w)
            al = self.sdots(v, w); alc = np.zeros(nb)
            for n in live:
                A[n].append(al[n]); alc[n] = al[n]
            self.ssub(alc, v, w)
            for n, ix in small.items():
                if n in live:
                    Q[n][it] = v[ix]; w[ix] = self._reorth(Q[n][:it + 1], w[ix])
            b2 = self.sdots(w, w); sc = np.zeros(nb); beta = np.zeros(nb)
            for n in live:
                bn = math.sqrt(max(b2[n], 0.0))
                if it == steps[n] - 1 or bn < 1e-13:
                    done.add(n)
                else:
                    B[n].append(bn); beta[n] = bn; sc[n] = 1.0/bn
            self.sscal(sc, w)
            vp, v, w = v, w, vp
        return {n: (nrm2[n]/tot, np.array(A[n]), np.array(B[n])) for n in act}

    # ------------------------------------------------------------------ dense (small blocks, checks)
    def dense(self):
        """The block as a dense matrix from products of unit vectors.  Complex block: (H_b, m) with H_b[c, a] = (H e_a)_c.
        Real form: the real symmetric matrix of the real-linear product on the basis e_a, i e_a (i e_a only on rows that
        are not self-conjugate), and m per basis vector.  Returns (matrix, m_values, basis) with basis = [(row, 0 | 1)]."""
        xp = self.xp; dim = self.dim; rr = self._host(self.realrow[:dim]).astype(bool); nup = self._host(self.nup[:dim]).astype(float)
        basis = [(a, 0) for a in range(dim)] + ([(a, 1) for a in range(dim) if not rr[a]] if self.antiunitary else [])
        pos = {b: i for i, b in enumerate(basis)}
        x = self.zeros(); y = self.zeros()
        if not self.antiunitary:
            Hb = np.zeros((dim, dim), complex)
            for a in range(dim):
                x[...] = 0; x[a] = 1.0; self.matvec(x, y); Hb[:, a] = self._host(y)
            return Hb, nup - 0.5*self.N, basis
        n = len(basis); Hr = np.zeros((n, n))
        for j, (a, part) in enumerate(basis):
            x[...] = 0; x[a] = 1.0 if part == 0 else 1j; self.matvec(x, y); yh = self._host(y)
            Hr[:dim, j] = yh.real
            im = [pos[(c, 1)] for c in range(dim) if not rr[c]]
            Hr[im, j] = yh.imag[~rr]
        return Hr, np.array([nup[a] - 0.5*self.N for a, _ in basis]), basis


# <v|M r>, <v|M^2 r> in one pass, two-stage: a grid-stride loop over a fixed grid (MDOT_GRID blocks of 256 threads), a
# fixed tree in shared memory, 4 partial sums per block summed on the host (the result does not depend on the run).
# Replaces two cupy ReductionKernel full reductions per Lanczos step, which made a step of a 2.5M-row block of tri27 on
# the H100 several times slower than the product.
MDOTS_CU = r'''
extern "C" __global__ void nou1_mdots(const double2* __restrict__ v, const double2* __restrict__ r, const unsigned char* __restrict__ nup,
                                      long long n, double half, double* __restrict__ part)
{
    __shared__ double s[4][256];
    double a0 = 0.0, a1 = 0.0, a2 = 0.0, a3 = 0.0;
    for (long long i = (long long)blockIdx.x * blockDim.x + threadIdx.x; i < n; i += (long long)gridDim.x * blockDim.x) {
        double2 a = v[i], b = r[i]; double m = (double)nup[i] - half;
        double re = a.x * b.x + a.y * b.y, im = a.x * b.y - a.y * b.x;
        a0 += m * re; a1 += m * im; a2 += m * m * re; a3 += m * m * im;
    }
    int t = threadIdx.x; s[0][t] = a0; s[1][t] = a1; s[2][t] = a2; s[3][t] = a3;
    __syncthreads();
    for (int h = 128; h > 0; h >>= 1) {
        if (t < h) { s[0][t] += s[0][t + h]; s[1][t] += s[1][t + h]; s[2][t] += s[2][t + h]; s[3][t] += s[3][t + h]; }
        __syncthreads();
    }
    if (t < 4) part[4 * blockIdx.x + t] = s[t][0];
}'''


def _gpu_vector_kernels():
    import cupy as cp
    return dict(
        zrand=cp.ElementwiseKernel('uint64 key, uint64 seed, uint8 rr, uint8 nup, int32 nsel', 'complex128 x', '''
            unsigned long long a_ = sm64(seed * 0x100000001b3ULL ^ (2 * key)), b_ = sm64(seed * 0x100000001b3ULL ^ (2 * key + 1));
            double u1 = ((a_ >> 11) + 0.5) * (1.0 / 9007199254740992.0), u2 = (b_ >> 11) * (1.0 / 9007199254740992.0);
            double rad = sqrt(-2.0 * log(u1)), re = rad * cos(6.283185307179586 * u2), im = rr ? 0.0 : rad * sin(6.283185307179586 * u2);
            if (nsel >= 0 && (int)nup != nsel) { re = 0.0; im = 0.0; }
            x = complex<double>(re, im);''', 'nou1_zrand', preamble=SM64_CU),
        zsub=cp.ElementwiseKernel('complex128 x, float64 a', 'complex128 y', 'y = y - a * x', 'nou1_zsub'),
        zscal=cp.ElementwiseKernel('float64 a', 'complex128 x', 'x = x * a', 'nou1_zscal'),
        mdots=cp.RawKernel(MDOTS_CU, 'nou1_mdots'),
        redot=cp.ElementwiseKernel('complex128 x, complex128 y', 'float64 z', 'z = x.real() * y.real() + x.imag() * y.imag()', 'nou1_redot'),
        ssub=cp.ElementwiseKernel('complex128 x, raw float64 c, uint8 nup', 'complex128 y', 'y = y - c[nup] * x', 'nou1_ssub'),
        sscal=cp.ElementwiseKernel('raw float64 c, uint8 nup', 'complex128 x', 'x = x * c[nup]', 'nou1_sscal'))


def ftlm_record(A, B, d1, d2, real_form=False):
    """Ritz values, weights |<r|psi_j>|^2 and the static FTLM amplitudes of M, M^2 (nou1_obs.py).  real_form: a block of
    the real form, where the inner product is the real part of the complex one and the imaginary parts of d1, d2 are not
    physical; the record then carries real_form instead of aM_im_max, aM2_im_max."""
    Tm = np.diag(A) + np.diag(B, 1) + np.diag(B, -1); th, U = np.linalg.eigh(Tm)
    aM = U[0]*(U.T @ d1); aM2 = U[0]*(U.T @ d2)
    rec = dict(theta=th.tolist(), w=(np.abs(U[0])**2).tolist(), aM=aM.real.tolist(), aM2=aM2.real.tolist())
    if real_form:
        rec['real_form'] = True
    else:
        rec.update(aM_im_max=float(np.abs(aM.imag).max()), aM2_im_max=float(np.abs(aM2.imag).max()))
    return rec


def sliced_records(sl, N, fields):
    """lambda = 0: the record of one start vector at every field h from the M-sliced run at h = 0:
    <r|e^{-beta H(h)} M^p|r> = sum_n eta_n e^{beta h m_n} m_n^p <r_n|e^{-beta H(0)}|r_n>, H(h) = H(0) - h M."""
    parts = []
    for n, (eta, A, B) in sorted(sl.items()):
        Tm = np.diag(A) + np.diag(B, 1) + np.diag(B, -1); th, U = np.linalg.eigh(Tm); parts.append((n - 0.5*N, eta, th, np.abs(U[0])**2))
    out = []
    for h in fields:
        th = np.concatenate([t - h*m for m, e, t, w in parts]); w = np.concatenate([e*w for m, e, t, w in parts])
        mm = np.concatenate([np.full(len(t), m) for m, e, t, w in parts])
        out.append(dict(theta=th.tolist(), w=w.tolist(), aM=(mm*w).tolist(), aM2=(mm*mm*w).tolist(), aM_im_max=0.0, aM2_im_max=0.0))
    return out
