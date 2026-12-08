#!/usr/bin/env python3
"""Layout engine: H x of one symmetry block through layouts of the vector in which the same operator acts on columns that
are adjacent in memory (spin-1/2 models with two-site couplings, S_z conserved; CPU C/OpenMP or CUDA).

Construction.  The sites are split into p parts of equal size that the group G of the block permutes (the three
sublattices of the kagome and of the triangular lattice, the four sublattices of a 2 x 2 cell on the square lattice).
A bond touches one or two parts, so it lies inside a pair of parts and leaves the other p - 2 untouched.  With H_q the
bonds of the pair q, K_q the operations that map q onto itself and d_t one operation that brings the pair t of the
G-orbit of q onto q, a vector of the block (psi(g s) = chi(g)^* psi(s)) obeys
        (H psi)(r) = sum over orbit representatives q, sum over t in the orbit of q:  chi(d_t) (H_q psi)(d_t r).
The layout of q holds psi on the states whose spectator word (the p - 2 other parts) is the minimum of its K_q-orbit,
with every word of the two parts of q.  H_q is the same operator on every spectator column, and columns are adjacent in
memory, so it runs at the streaming rate of the device.  One product:
    expand   every layout entry reads its compact row (one gather, one phase);
    pair     the pair operator, class by class of the number of up spins in the pair;
    fold     every compact row reads one layout entry per pair of the orbit (a gather and a phase each).
The conversions are stored as index tables (4 bytes and a phase byte per entry; about 30 to 45 bytes per row in all),
built on the device from tables of 2^(spectator bits) entries.  The three-layout product of edc.ed.layout3.py is the case
of three parts, k = 0, a group that keeps each part.

Interface: the subset of edc.ed.sub.SubEngine that the solvers use (dim, real, xp, matvec, ground_energy, time_matvec,
batched, retune, operator), so edc.hubbard.sym.lanczos, edc.ed.levels and edc.ed.measure run on it unchanged.  The compact
basis is its own (rows are ordered as the home layout), so vectors cannot be exchanged with a SubEngine.
The fold has three forms (`fold=`): 'table' as above; 'fly' (GPU) computes the entry of a row in the kernel, so the fold
tables go; 'scatter' (GPU) adds every entry to its row with atomic additions, class by class, so both buffers shrink to
one class.  `expand='fly'` (GPU, with fold='scatter') stores no table per entry at all: the row and the code of every
entry are computed in the kernel (representative search, then a rank in a bitmap of the representatives) and used for
the expansion and the fold; a class is handled in pieces of whole columns of at most `buffer_entries` entries, so
beside the two vectors of a product the device holds about a third of a byte per row and buffers of a fixed size.  On a GPU the engine takes the fastest combination that fits in
the free device memory beside `reserve_vectors` vectors.  With the scatter fold a product is not bit-reproducible (the
order of the atomic additions varies), so a replayed Lanczos run can differ from the run;
edc.hubbard.sym.ground_state_vector checks the residual of the replayed vector and repairs it.
`precision='fp32'`: vectors and buffers in single precision (half the device memory of both), every sum and every phase
in double.  The Ritz values of a Lanczos run are then good to about 1e-8; `rayleigh(x)` gives the energy of a vector
with all sums in double and without a second vector, 1e-12 for the Ritz vector of such a run.
`real_form=True`: a complex block in its real form.  The Hamiltonian is real, so complex conjugation K maps the block of
a character chi onto that of chi^*; if a lattice operation f brings it back (chi(f^-1 g f) = chi(g)^*, chi(f^2) = 1), the
vectors with psi(f s) = conj psi(s) form a real space that H maps onto itself and on which it has the levels of the
block.  The group is doubled by the antiunitary elements K f g, so the engine holds half as many (complex) rows and
every layout half as many entries: half the memory and half the work.  `dim` is then the number of rows, `levels` the
number of levels of the block (2 dim - selfconjugate), `antiunitary` says whether the block has such an f (if not, the
option changes nothing).  The product is real-linear only: vectors are combined with real coefficients (Lanczos does),
start vectors go through `project`, and solvers that mix vectors with complex coefficients must not be used.
`pair_unroll=True` (GPU, default): the pair kernel is compiled once per bond count with the bond loop unrolled, and
classes with an even number of columns run two adjacent columns per thread (one bond loop, on real blocks one 2-wide load).
Results bit-identical to the generic kernel; pair step 1.2-1.9x on triangular 36- and 39-site blocks (least on complex FP64).
CPU batched products (`batched(R)`) share the expansion and fold mappings across R interleaved vectors and apply each
pair transition to all columns together (double precision, complex blocks not in real form, folds from tables); in
every other case, and on the GPU, they repeat the scalar product.
Limits: one device; fields are not written; one vector per pass; M-th roots of unity with
M <= 256 as characters; with stored tables fewer than 2^32 rows and fewer than 2^32 entries per layout (expand='fly' has
neither limit: its row numbers take 64 bits where needed).

Measured (one H100, kagome 36 sites (2,2),(-2,4)): 3 to 10 times the on-the-fly product of SubEngine, equal to
its stored connectivity where that fits whole, with a fifth of the memory.
Single precision: a third less device memory with tables, half without, products 8 to 11 % faster; a block of
6.4e9 states (chain of 42 sites) runs on one 80 GB card.
"""
import os, time, math, ctypes
import numpy as np
import edc

CUDA = r'''
#include <cupy/complex.cuh>
typedef TYPE T;                 // storage of the vectors and of the buffers
typedef ACC_T TA;               // every sum and every table of phases: double precision
typedef ROW_T RW;               // row numbers per entry: 32 bits; 64 with expand=fly on blocks of 2^32 rows or more
#if REALBLOCK
static __device__ __forceinline__ TA up(T z) { return (TA)z; }
static __device__ __forceinline__ T dn(TA z) { return (T)z; }
static __device__ __forceinline__ double redot(TA a, TA b) { return a * b; }
#else
static __device__ __forceinline__ TA up(T z) { return TA((double)z.real(), (double)z.imag()); }
static __device__ __forceinline__ T dn(TA z) { return T((STORE_R)z.real(), (STORE_R)z.imag()); }
static __device__ __forceinline__ double redot(TA a, TA b) { return a.real() * b.real() + a.imag() * b.imag(); }
#endif
// NBC: the number of bonds of the pair as a compile-time constant (0: read from nb), so the bond loop is unrolled
// (1.2x on real and single-precision blocks of the triangular lattice; complex FP64 blocks are bandwidth-bound)
#ifndef NBC
#define NBC 0
#endif
// HAS_DIAG: zz couplings without exchange (long-range terms) as six tables per pair of parts (see _diag_tables): their
// energy for the two part words of a row.  Without such couplings the kernels are the same code as before.
#if HAS_DIAG
static __device__ __forceinline__ double diag_lut(unsigned int wd, int w, int hl, const double* __restrict__ DT) {
    unsigned int a = wd & ((1u << w) - 1u), b = wd >> w, hm = (1u << hl) - 1u; int hh = w - hl;
    unsigned int al = a & hm, ah = a >> hl, bl = b & hm, bh = b >> hl;
    long long N = 1ll << w, o00 = 2 * N, o01 = o00 + (1ll << (2 * hl)), o10 = o01 + N, o11 = o10 + N;
    return DT[a] + DT[N + b] + DT[o00 + ((long long)al << hl) + bl] + DT[o01 + ((long long)al << hh) + bh]
         + DT[o10 + ((long long)ah << hl) + bl] + DT[o11 + ((long long)ah << hh) + bh];
}
#define DIAG_PARAMS , const double* __restrict__ DT, int hl
#else
#define DIAG_PARAMS
#endif
extern "C" __global__ void pair(const T* X, T* Y, const unsigned int* W, const int* OFF, const int* IDX,
        const unsigned int* MASK, const double* JXY, const double* JZ, int nb, int M, long long n, int w, double dsum DIAG_PARAMS) {
    long long i = (long long)blockIdx.x * blockDim.x + threadIdx.x; if (i >= n) return;
    long long r = i / M; int col = (int)(i - r * M);
    unsigned int wd = W[r], lom = (1u << w) - 1u; TA acc = 0.0; double d = dsum;
#if NBC
#pragma unroll
    for (int b = 0; b < NBC; b++) {
#else
    for (int b = 0; b < nb; b++) {
#endif
        unsigned int m = MASK[b], t = wd & m;
        if (t && t != m) { d -= 0.5 * JZ[b]; unsigned int v = wd ^ m; long long rr = (long long)OFF[v >> w] + IDX[v & lom]; acc += JXY[b] * up(X[rr * M + col]); }
    }
#if HAS_DIAG
    d += diag_lut(wd, w, hl, DT);
#endif
    Y[i] = dn(d * up(X[i]) + 0.5 * acc);
}
// two adjacent columns per thread (M even): one bond loop for both, and on real blocks one 2-wide load per neighbour row.
// The sums run as in pair(), so the results are bit-identical; 1.2-1.5x on the pair step (triangular 36 and 39 sites).
#if REALBLOCK
typedef VEC2_T T2;
#endif
extern "C" __global__ void pair2(const T* __restrict__ X, T* __restrict__ Y, const unsigned int* __restrict__ W, const int* __restrict__ OFF,
        const int* __restrict__ IDX, const unsigned int* __restrict__ MASK, const double* __restrict__ JXY, const double* __restrict__ JZ,
        int nb, int M, long long n, int w, double dsum DIAG_PARAMS) {
    long long i = 2 * ((long long)blockIdx.x * blockDim.x + threadIdx.x); if (i >= n) return;
    long long r = i / M; int col = (int)(i - r * M);
    unsigned int wd = W[r], lom = (1u << w) - 1u; TA a0 = 0.0, a1 = 0.0; double d = dsum;
#if NBC
#pragma unroll
    for (int b = 0; b < NBC; b++) {
#else
    for (int b = 0; b < nb; b++) {
#endif
        unsigned int m = MASK[b], t = wd & m;
        if (t && t != m) { d -= 0.5 * JZ[b]; unsigned int v = wd ^ m; long long rr = (long long)OFF[v >> w] + IDX[v & lom];
#if REALBLOCK
            T2 x = reinterpret_cast<const T2*>(X)[(rr * M + col) >> 1]; a0 += JXY[b] * (double)x.x; a1 += JXY[b] * (double)x.y;
#else
            const T* p = X + rr * M + col; a0 += JXY[b] * up(p[0]); a1 += JXY[b] * up(p[1]);
#endif
        }
    }
#if HAS_DIAG
    d += diag_lut(wd, w, hl, DT);
#endif
    Y[i] = dn(d * up(X[i]) + 0.5 * a0); Y[i + 1] = dn(d * up(X[i + 1]) + 0.5 * a1);
}
// the same sum, not stored: S[i] = weight of the column * Re(conj(X[i]) (H_q X)[i]) in double precision, the entries X
// expanded here from the vector (not rounded to the storage type).  The sum of S over the entries of all layouts is
// <x|H|x> (the scatter form of the fold, read as a scalar product), so the energy of a vector needs no second vector.
static __device__ __forceinline__ TA entry(const T* x, const RW* P, const CODE_T* PC, const TA* TE, const unsigned char* CJ, long long e, long long dim) {
    unsigned long long j = P[e]; if (j >= (unsigned long long)dim) return TA(0.0);
    TA v = up(x[j]);
#if ANTIU
    if (CJ[PC[e]] & 1) v = conj(v);
#endif
    return TE[PC[e]] * v;
}
extern "C" __global__ void pairdot(const T* x, const RW* P, const CODE_T* PC, const TA* TE, const unsigned char* CJ, long long dim, double* S, const unsigned int* W,
        const int* OFF, const int* IDX, const unsigned int* MASK, const double* JXY, const double* JZ, const double* CW, int nb, int M, long long n, int w,
        double dsum DIAG_PARAMS) {
    long long i = (long long)blockIdx.x * blockDim.x + threadIdx.x; if (i >= n) return;
    long long r = i / M; int col = (int)(i - r * M);
    unsigned int wd = W[r], lom = (1u << w) - 1u; TA acc = 0.0; double d = dsum;
    for (int b = 0; b < nb; b++) {
        unsigned int m = MASK[b], t = wd & m;
        if (t && t != m) { d -= 0.5 * JZ[b]; unsigned int v = wd ^ m; long long rr = (long long)OFF[v >> w] + IDX[v & lom];
                           acc += JXY[b] * entry(x, P, PC, TE, CJ, rr * M + col, dim); }
    }
#if HAS_DIAG
    d += diag_lut(wd, w, hl, DT);
#endif
    TA xi = entry(x, P, PC, TE, CJ, i, dim);
    S[i] = CW[col] * redot(xi, d * xi + 0.5 * acc);
}
// ANTIU: the group of the block has antiunitary elements (complex conjugation times a lattice operation: a complex block
// in its real form).  CJ[code]: bit 0 = the entry is reached through such an element, so the amplitude is conjugated;
// bit 1 = the row's orbit is mapped onto itself by one, so the row holds one real number (its phase is in the tables).
extern "C" __global__ void expand(const T* x, T* X, const RW* P, const CODE_T* PC, const TA* TE, long long n, long long dim, const unsigned char* CJ) {
    long long i = (long long)blockIdx.x * blockDim.x + threadIdx.x; if (i >= n) return;
    unsigned long long j = P[i];                             // all ones: no row
    if (j >= (unsigned long long)dim) { X[i] = dn(TA(0.0)); return; }
    TA v = up(x[j]);
#if ANTIU
    if (CJ[PC[i]] & 1) v = conj(v);
#endif
    X[i] = dn(TE[PC[i]] * v);
}
extern "C" __global__ void fold(const T* Y, T* y, const unsigned int* F, const CODE_T* FC, const TA* TF, long long n, const unsigned char* CJ) {
    long long r = (long long)blockIdx.x * blockDim.x + threadIdx.x; if (r >= n) return;
    TA v = up(Y[F[r]]);
#if ANTIU
    unsigned char cj = CJ[FC[r]]; if (cj & 1) v = conj(v);
#endif
    v = TF[FC[r]] * v;
#if ANTIU
    if (cj & 2) v = TA(v.real(), 0.0);
#endif
    y[r] = dn(up(y[r]) + v);
}
// every fold table of a layout in one pass: y[r] is read and written once, the tables are added in their order with the
// same rounding as one fold launch per table (same bits)
extern "C" __global__ void foldm(const T* Y, T* y, const unsigned long long* FP, const unsigned long long* FCP, int nt, const TA* TF,
                                 long long n, const unsigned char* CJ) {
    long long r = (long long)blockIdx.x * blockDim.x + threadIdx.x; if (r >= n) return;
    T yr = y[r];
    for (int t = 0; t < nt; t++) {
        const unsigned int* F = (const unsigned int*)FP[t]; const CODE_T* FC = (const CODE_T*)FCP[t];
        TA v = up(Y[F[r]]);
#if ANTIU
        unsigned char cj = CJ[FC[r]]; if (cj & 1) v = conj(v);
#endif
        v = TF[FC[r]] * v;
#if ANTIU
        if (cj & 2) v = TA(v.real(), 0.0);
#endif
        yr = dn(up(yr) + v);
    }
    y[r] = yr;
}
// rows and codes of the entries of one class without a stored table: the representative of the state's orbit is the
// smallest home entry among its images (one per pair of the home orbit, more where the spectator has a stabiliser);
// its row is a rank in the bitmap of the representatives
extern "C" __global__ void canon(RW* P, CODE_T* PC, const unsigned int* W, const unsigned int* COLSQ, int M_, long long n,
        const int* WTT, const int* SRC, const int* MCODE, const int* KELH, const int* COLH, const int* STABNH, const int* STROWH, const int* STABLH,
        const long long* BASEH, const long long* MCH, const int* OFFT, const int* IDX, const unsigned long long* BITS, const RW* RANK,
        const unsigned long long* SB, const RW* XR, const int* XS, long long nx, const int* PAR, const int* AN) {
    long long i = (long long)blockIdx.x * blockDim.x + threadIdx.x; if (i >= n) return;
    const int p = PAR[0], w = PAR[1], nf = PAR[2], nup = PAR[3], M = PAR[4], tH = PAR[6], smax = PAR[7], ns = p - 2;
    const int* H = PAR + 8; const int* Q = PAR + 24; const int* DH = PAR + 40;
    const unsigned int wm = (1u << w) - 1u; const long long NW = 1ll << w;
    long long r = i / M_; int col = (int)(i - r * M_);
    unsigned int pw = W[r], spec = COLSQ[col], a[8], u[8], v[8], vv[8];
    a[Q[0]] = pw & wm; a[Q[1]] = pw >> w;
    for (int j = 0; j < ns; j++) a[Q[2 + j]] = (spec >> (j * w)) & wm;
    long long best = 0x7fffffffffffffffLL; int bcode = 0;
    for (int c = 0; c < tH; c++) {
        int d = DH[c], g0 = d / nf; unsigned int fl = (d % nf) ? wm : 0u;
        for (int t = 0; t < p; t++) u[t] = (unsigned int)WTT[((long long)g0 * p + t) * NW + a[SRC[g0 * p + t]]] ^ fl;
        unsigned int s = 0; for (int j = 0; j < ns; j++) s |= u[H[2 + j]] << (j * w);
        int kel = KELH[s]; g0 = kel / nf; fl = (kel % nf) ? wm : 0u;
        for (int t = 0; t < p; t++) v[t] = (unsigned int)WTT[((long long)g0 * p + t) * NW + u[SRC[g0 * p + t]]] ^ fl;
        s = 0; for (int j = 0; j < ns; j++) s |= v[H[2 + j]] << (j * w);
        int q2 = nup - __popc(s); long long mc = MCH[q2], base = BASEH[q2] + COLH[s]; const int* off = OFFT + (long long)q2 * NW;
        long long e = base + ((long long)off[v[H[1]]] + IDX[v[H[0]]]) * mc;
        int an = AN[d], code = (MCODE[d] + (an ? M - MCODE[kel] : MCODE[kel])) % M; an ^= AN[kel];     // an element after an antiunitary one: conjugate phase
        if (e < best) { best = e; bcode = code + M * an; }
        int nst = STABNH[s];
        if (nst > 1) {
            const int* sl = STABLH + (long long)STROWH[s] * smax;
            for (int k = 1; k < nst; k++) {
                int h = sl[k]; g0 = h / nf; fl = (h % nf) ? wm : 0u;
                for (int t = 0; t < p; t++) vv[t] = (unsigned int)WTT[((long long)g0 * p + t) * NW + v[SRC[g0 * p + t]]] ^ fl;
                long long e2 = base + ((long long)off[vv[H[1]]] + IDX[vv[H[0]]]) * mc;
                if (e2 < best) { best = e2; bcode = (code + (an ? M - MCODE[h] : MCODE[h])) % M + M * (an ^ AN[h]); }
            }
        }
    }
    unsigned long long word = BITS[best >> 6]; int bit = (int)(best & 63);
    if (!((word >> bit) & 1ull)) { P[i] = (RW)(-1); PC[i] = 0; return; }
    RW row = RANK[best >> 6] + (RW)__popcll(word & ((1ull << bit) - 1ull));
    int sidx = 0;                                           // rows with a stabiliser are rare: a bit per row, then a sorted list
    if ((SB[row >> 6] >> (row & 63)) & 1ull) {
        long long lo = 0, hi = nx - 1;
        while (lo < hi) { long long mid = (lo + hi) >> 1; if (XR[mid] < row) lo = mid + 1; else hi = mid; }
        sidx = XS[lo];
    }
    P[i] = row; PC[i] = (CODE_T)(bcode + (M << ANTIU) * sidx);
}
// the fold from the layout side, class by class: every entry adds its value to its row.  Several entries reach the
// same row (one per pair of the orbit, more where the spectator word has a stabiliser), hence atomic additions; the
// weight is sqrt(stabiliser of the row) / (stabiliser of the spectator word in K), with the conjugate phase.
extern "C" __global__ void scatter(const T* Yc, T* y, const RW* P, const CODE_T* PC, const TA* TE, const double* CW,
        int M, long long n, long long dim, const unsigned char* CJ) {
    long long i = (long long)blockIdx.x * blockDim.x + threadIdx.x; if (i >= n) return;
    unsigned long long j = P[i]; if (j >= (unsigned long long)dim) return;
    TA v = CONJ(TE[PC[i]]) * up(Yc[i]);
#if ANTIU
    unsigned char cj = CJ[PC[i]]; if (cj & 1) v = conj(v);
    if (cj & 2) v = TA(v.real(), 0.0);
#endif
    v = v * CW[i % M];
    ATOMIC_ADD(y + j, v);
}
// the fold without a table: the row's state from its home entry, the operation d, the spectator brought to its
// representative by one element of K (any K-equivalent entry holds the same value up to the phase), the entry index
extern "C" __global__ void foldfly(const T* Y, T* y, const unsigned int* CE, const unsigned short* SG, long long n,
        const long long* HBASE, const long long* HMC, const unsigned int* WCAT, const long long* WOFF, const unsigned int* HCOLS, const long long* HCOFF,
        const int* WTT, const int* SRC, const int* KEL, const int* COL, const long long* BASE, const long long* MC,
        const int* OFFT, const int* IDX, const int* MCODE, const TA* PH, const int* PAR, const int* AN, const TA* PH2) {
    long long r = (long long)blockIdx.x * blockDim.x + threadIdx.x; if (r >= n) return;
    const int p = PAR[0], w = PAR[1], nf = PAR[2], nup = PAR[3], M = PAR[4], P2 = PAR[5], d = PAR[6], ns = p - 2;
    const int* H = PAR + 8; const int* Q = PAR + 24;
    const unsigned int wm = (1u << w) - 1u; const long long NW = 1ll << w;
    long long e = CE[r]; int n2 = P2 - 1; while (HBASE[n2] > e) n2--;
    long long loc = e - HBASE[n2], mc = HMC[n2], row = loc / mc, col = loc - row * mc;
    unsigned int pw = WCAT[WOFF[n2] + row], spec = HCOLS[HCOFF[n2] + col];
    unsigned int a[8], u[8];
    a[H[0]] = pw & wm; a[H[1]] = pw >> w;
    for (int j = 0; j < ns; j++) a[H[2 + j]] = (spec >> (j * w)) & wm;
    int g0 = d / nf; unsigned int fl = (d % nf) ? wm : 0u;
    for (int t = 0; t < p; t++) u[t] = (unsigned int)WTT[((long long)g0 * p + t) * NW + a[SRC[g0 * p + t]]] ^ fl;
    unsigned int s = 0; for (int j = 0; j < ns; j++) s |= u[Q[2 + j]] << (j * w);
    int kel = KEL[s]; g0 = kel / nf; fl = (kel % nf) ? wm : 0u;
    for (int t = 0; t < p; t++) a[t] = (unsigned int)WTT[((long long)g0 * p + t) * NW + u[SRC[g0 * p + t]]] ^ fl;
    s = 0; for (int j = 0; j < ns; j++) s |= a[Q[2 + j]] << (j * w);
    int q2 = nup - __popc(s);
    long long f = BASE[q2] + ((long long)OFFT[(long long)q2 * NW + a[Q[1]]] + IDX[a[Q[0]]]) * MC[q2] + COL[s];
    int an = AN[d], code = (MCODE[d] + (an ? M - MCODE[kel] : MCODE[kel])) % M; an ^= AN[kel];
    TA v = up(Y[f]);
#if ANTIU
    if (an) v = conj(v);
    v = PH[code] * v;
    unsigned int sg = SG[r], scd = sg >> 10;                 // packed: size of the stabiliser, and 1 + phase code of a self-conjugate row
    if (scd) { v = conj(PH2[scd - 1]) * v; v = TA(v.real(), 0.0); }
    v = v * rsqrt((double)(sg & 1023u));
#else
    v = (PH[code] * v) * rsqrt((double)SG[r]);
#endif
    y[r] = dn(up(y[r]) + v);
}
'''

CSRC = r'''
#include <stdint.h>
#include <math.h>
#include <complex.h>
#include <omp.h>
typedef TYPE T;                 /* storage of the vectors and of the buffers */
typedef ACC_T TA;               /* sums and tables of phases: double precision */
#if REALBLOCK
#define REDOT(a, b) ((a) * (b))
#else
#define REDOT(a, b) (creal(a) * creal(b) + cimag(a) * cimag(b))
#endif
void pair(const T* restrict X, T* restrict Y, const uint32_t* restrict W, const int32_t* restrict OFF, const int32_t* restrict IDX,
          const uint32_t* restrict MASK, const double* restrict JXY, const double* restrict JZ, int nb, int64_t M, int64_t nrow, int w, double dsum) {
    const uint32_t lom = (1u << w) - 1u;
    #pragma omp parallel for schedule(static)
    for (int64_t r = 0; r < nrow; r++) {
        uint32_t wd = W[r]; double d = dsum; T* restrict y = Y + r * M; const T* restrict x = X + r * M;
        const T* xs[nb + 1]; double c2[nb + 1]; int k = 0;
        for (int b = 0; b < nb; b++) {
            uint32_t m = MASK[b], t = wd & m;
            if (t && t != m) { d -= 0.5 * JZ[b]; uint32_t v = wd ^ m; xs[k] = X + ((int64_t)OFF[v >> w] + IDX[v & lom]) * M; c2[k++] = 0.5 * JXY[b]; }
        }
#if !SAMEPREC
        for (int64_t c = 0; c < M; c++) {
            TA acc = d * (TA)x[c];
            for (int j = 0; j < k; j++) acc += c2[j] * (TA)xs[j][c];
            y[c] = (T)acc;
        }
        continue;
#endif
        const int64_t CB = 512;
        for (int64_t c0 = 0; c0 < M; c0 += CB) {
            int64_t c1 = c0 + CB < M ? c0 + CB : M;
            #pragma omp simd
            for (int64_t c = c0; c < c1; c++) y[c] = d * x[c];
            for (int j = 0; j < k; j++) {
                const T* restrict xj = xs[j]; const double cj = c2[j];
                #pragma omp simd
                for (int64_t c = c0; c < c1; c++) y[c] += cj * xj[c];
            }
        }
    }
}
#if ANTIU
#define ENTRY(e) ((int64_t)P[e] < dim ? TE[PC[e]] * ((CJ[PC[e]] & 1) ? conj((TA)x[P[e]]) : (TA)x[P[e]]) : (TA)0)
#else
#define ENTRY(e) ((int64_t)P[e] < dim ? TE[PC[e]] * (TA)x[P[e]] : (TA)0)
#endif
double pairdot(const T* x, const uint32_t* P, const CODE_T* PC, const TA* TE, const uint8_t* CJ, int64_t dim, const uint32_t* W, const int32_t* OFF, const int32_t* IDX,
               const uint32_t* MASK, const double* JXY, const double* JZ, const double* CW, int nb, int64_t M, int64_t nrow, int w, double dsum) {
    /* sum over the class of weight * Re(conj(X) (H_q X)), the entries X expanded here from the vector, all in double */
    const uint32_t lom = (1u << w) - 1u; double E = 0.0;
    #pragma omp parallel for schedule(static) reduction(+:E)
    for (int64_t r = 0; r < nrow; r++) {
        uint32_t wd = W[r]; double d = dsum, e = 0.0; int64_t rs[nb + 1]; double c2[nb + 1]; int k = 0;
        for (int b = 0; b < nb; b++) {
            uint32_t m = MASK[b], t = wd & m;
            if (t && t != m) { d -= 0.5 * JZ[b]; uint32_t v = wd ^ m; rs[k] = ((int64_t)OFF[v >> w] + IDX[v & lom]) * M; c2[k++] = 0.5 * JXY[b]; }
        }
        for (int64_t c = 0; c < M; c++) {
            TA xi = ENTRY(r * M + c), acc = d * xi;
            for (int j = 0; j < k; j++) acc += c2[j] * ENTRY(rs[j] + c);
            e += CW[c] * REDOT(xi, acc);
        }
        E += e;
    }
    return E;
}
void expand(const T* restrict x, T* restrict X, const uint32_t* restrict P, const CODE_T* restrict PC, const TA* restrict TE, int64_t n, int64_t dim, const uint8_t* restrict CJ) {
    #pragma omp parallel for schedule(static)
    for (int64_t i = 0; i < n; i++) {
        int64_t j = P[i]; if (j >= dim) { X[i] = 0; continue; }
        TA v = (TA)x[j];
#if ANTIU
        if (CJ[PC[i]] & 1) v = conj(v);
#endif
        X[i] = (T)(TE[PC[i]] * v);
    }
}
void fold(const T* restrict Y, T* restrict y, const uint32_t* restrict F, const CODE_T* restrict FC, const TA* restrict TF, int64_t n, const uint8_t* restrict CJ) {
    #pragma omp parallel for schedule(static)
    for (int64_t r = 0; r < n; r++) {
        TA v = (TA)Y[F[r]];
#if ANTIU
        uint8_t cj = CJ[FC[r]]; if (cj & 1) v = conj(v);
#endif
        v = TF[FC[r]] * v;
#if ANTIU
        if (cj & 2) v = creal(v);
#endif
        y[r] = (T)((TA)y[r] + v);
    }
}
void fill0(T* restrict y, int64_t n) {
    #pragma omp parallel for schedule(static)
    for (int64_t i = 0; i < n; i++) y[i] = 0;
}
double vdot_re(const double* restrict a, const double* restrict b, int64_t m) {
    double part[256]; int nt = omp_get_max_threads(); if (nt > 256) nt = 256;
    for (int t = 0; t < 256; t++) part[t] = 0.0;
    #pragma omp parallel num_threads(nt)
    { int t = omp_get_thread_num(); double s = 0.0;
      #pragma omp for schedule(static) nowait
      for (int64_t i = 0; i < m; i++) s += a[i] * b[i];
      part[t] = s; }
    double s = 0.0; for (int t = 0; t < nt; t++) s += part[t]; return s;
}
void axpy(double c, const double* restrict x, double* restrict y, int64_t m) {
    #pragma omp parallel for schedule(static)
    for (int64_t i = 0; i < m; i++) y[i] += c * x[i];
}
void scale2(double* restrict u, double cu, double* restrict v, double cv, int64_t m) {
    #pragma omp parallel for schedule(static)
    for (int64_t i = 0; i < m; i++) { u[i] *= cu; v[i] *= cv; }
}
double vdot_re_f32(const float* restrict a, const float* restrict b, int64_t m) {
    double part[256]; int nt = omp_get_max_threads(); if (nt > 256) nt = 256;
    for (int t = 0; t < 256; t++) part[t] = 0.0;
    #pragma omp parallel num_threads(nt)
    { int t = omp_get_thread_num(); double s = 0.0;
      #pragma omp for schedule(static) nowait
      for (int64_t i = 0; i < m; i++) s += (double)a[i] * (double)b[i];
      part[t] = s; }
    double s = 0.0; for (int t = 0; t < nt; t++) s += part[t]; return s;
}
void axpy_f32(double c, const float* restrict x, float* restrict y, int64_t m) {
    #pragma omp parallel for schedule(static)
    for (int64_t i = 0; i < m; i++) y[i] = (float)((double)y[i] + c * (double)x[i]);
}
void scale2_f32(float* restrict u, double cu, float* restrict v, double cv, int64_t m) {
    #pragma omp parallel for schedule(static)
    for (int64_t i = 0; i < m; i++) { u[i] = (float)((double)u[i] * cu); v[i] = (float)((double)v[i] * cv); }
}
// Batch columns are adjacent: one mapping and phase lookup serves all R vectors.
// pair() already streams adjacent columns; passing M*R applies it to the batch.
void expand_batch(const T* restrict x, T* restrict X, const uint32_t* restrict P,
                  const CODE_T* restrict PC, const T* restrict TE, int64_t n, int64_t dim, int64_t R) {
    #pragma omp parallel for schedule(static)
    for (int64_t i = 0; i < n; i++) {
        int64_t j = P[i]; T* dst = X + i * R;
        if (j < dim) {
            const T phase = TE[PC[i]]; const T* src = x + j * R;
            for (int64_t r = 0; r < R; r++) dst[r] = phase * src[r];
        } else {
            for (int64_t r = 0; r < R; r++) dst[r] = 0;
        }
    }
}
void fold_batch(const T* restrict Y, T* restrict y, const uint32_t* restrict F,
                const CODE_T* restrict FC, const T* restrict TF, int64_t n, int64_t R) {
    #pragma omp parallel for schedule(static)
    for (int64_t i = 0; i < n; i++) {
        const T phase = TF[FC[i]]; const T* src = Y + (int64_t)F[i] * R; T* dst = y + i * R;
        for (int64_t r = 0; r < R; r++) dst[r] += phase * src[r];
    }
}
'''


def _cpu_library(real, code_dtype, fp32=False, antiunitary=False):
    """Prepare the shared CPU kernels, independently of a layout's tables."""
    code_dtype = np.dtype(code_dtype)
    if code_dtype not in (np.dtype(np.uint8), np.dtype(np.uint16)):
        raise ValueError('layout engine: phase codes must be uint8 or uint16')
    fl = 'float' if fp32 else 'double'
    src = CSRC.replace('TYPE', fl if real else fl+' _Complex').replace('ACC_T', 'double' if real else 'double _Complex')
    src = src.replace('REALBLOCK', '1' if real else '0').replace('SAMEPREC', '0' if fp32 else '1').replace('ANTIU', '1' if antiunitary else '0')
    src = src.replace('CODE_T', 'uint8_t' if code_dtype == np.dtype(np.uint8) else 'uint16_t')
    lib, _, _ = edc.compile_source(src, 'glay')
    lib.pairdot.restype = ctypes.c_double
    return lib


def candidate_parts(cl, max_spectator_bits=24):
    """Partitions of the sites into parts of equal size: the basis sublattices times classes of cells (one class, the
    three classes of (x + y) or (x - y) mod 3, the four classes of a 2 x 2 cell, the four classes of x or y mod 4 for
    chains and ladders).  Fewest parts first; at least three."""
    N = cl.N; nb = getattr(cl, 'nb', 1)
    pos = [cl.where(t) if hasattr(cl, 'where') else (0,)+tuple(cl.coord[t]) for t in range(N)]
    fns = [lambda x, y: 0, lambda x, y: (x+y) % 3, lambda x, y: (x+2*y) % 3, lambda x, y: (x % 2)+2*(y % 2), lambda x, y: x % 4, lambda x, y: y % 4]
    out = []
    for f in fns:
        keys = sorted({(s, f(x, y)) for s, x, y in pos}); parts = [[t for t in range(N) if (pos[t][0], f(pos[t][1], pos[t][2])) == key] for key in keys]
        p = len(parts)
        if p >= 3 and len({len(q) for q in parts}) == 1 and (p-2)*len(parts[0]) <= max_spectator_bits and 2*len(parts[0]) <= 30:
            out.append(parts)
    return sorted(out, key=len)


def valid_parts(parts, perms):
    part_of = {t: s for s, q in enumerate(parts) for t in q}
    return all(len({part_of[p[t]] for t in q}) == 1 for p in perms for q in parts)


def model_invariant(model, perm, tol=1e-12):
    """True if the site permutation perm maps every two-site coupling of the model onto an equal coupling (and the fields
    onto equal fields).  A check per bond: sums over orbits can agree for a model that the permutation does not keep."""
    b = {(min(i, j), max(i, j)): (float(jxy), float(jz)) for (i, j), (jxy, jz) in model.bonds.items() if jxy or jz}
    for (i, j), (jxy, jz) in b.items():
        t = b.get((min(int(perm[i]), int(perm[j])), max(int(perm[i]), int(perm[j]))))
        if t is None or abs(t[0]-jxy) > tol*max(1.0, abs(jxy)) or abs(t[1]-jz) > tol*max(1.0, abs(jz)):
            return False
    h = np.asarray(model.h, float)
    return not h.any() or np.allclose(h[np.asarray(perm, np.int64)], h, atol=tol)


def conjugating_operation(cl, perms, chars, model=None):
    """A point operation f of the cluster with chi(f^-1 g f) = chi(g)^* for every g of the block's group and chi(f^2) = 1
    (None if there is none, or if the character is real).  With a model, only operations that keep the model are taken
    (2026-11-29: on breathing kagome the inversion, not a symmetry, was taken and every complex block came out wrong).
    The Hamiltonian is real, so complex conjugation K maps the
    block of chi onto the block of chi^*; with such an f, T = K f maps the block onto itself and T^2 = 1, and the
    vectors with T psi = psi (psi(f s) = conj psi(s)) form a real space on which H has the levels of the block."""
    if max(abs(complex(c).imag) for c in chars) < 1e-12 or not (hasattr(cl, 'point_ops') and hasattr(cl, 'point_perm')):
        return None
    index = {tuple(int(v) for v in p): complex(c) for p, c in zip(perms, chars)}; N = len(perms[0])
    for name in cl.point_ops():
        try:
            F = [int(v) for v in cl.point_perm(name)]
        except Exception:
            continue
        if model is not None and not model_invariant(model, F):
            continue
        Fi = [0]*N
        for a, b in enumerate(F):
            Fi[b] = a
        if all(abs(index.get(tuple(Fi[int(p[F[t]])] for t in range(N)), 9.0)-np.conj(complex(c))) < 1e-9 for p, c in zip(perms, chars)) \
                and abs(index.get(tuple(F[F[t]] for t in range(N)), 9.0)-1) < 1e-9:
            return name
    return None


class _Lay:
    pass


class LayoutEngine:
    def __init__(self, model, nup, cl, k, irrep, flip=0, device='cpu', point_ops=None, parts=None, chunk=None, log=None, dry=False, fold=None, reserve_vectors=4, expand=None, buffer_entries=1 << 27,
                 precision='fp64', rows64=None, real_form=False, canon='batched', pair_unroll=True):
        t0 = time.perf_counter(); log = log or (lambda *a: None); self._log = log
        if canon not in ('batched', 'loop'):
            raise ValueError("canon must be 'batched' or 'loop'")
        self.canon = canon; self.pair_unroll = bool(pair_unroll)
        assert precision in ('fp64', 'fp32'); self.fp32 = precision == 'fp32'; self.precision = precision
        N = model.n; assert flip in (0, 1, -1) and (flip == 0 or 2*nup == N)
        assert not np.any(model.h), 'layout engine: fields are not written'
        if point_ops is None:
            perms, chars, ops = cl.group(k, irrep)
        elif hasattr(cl, 'irrep_table'):
            perms, chars, ops = cl.group(k, irrep, allowed=point_ops)
        else:
            import edc.lattice.square as el
            perms, chars, ops = cl.group(k, irrep, [o for o in cl.little_group(k) if o in el.IRREPS[irrep] and o in point_ops])
        # real form of a complex block: the group is doubled by f (a lattice operation that conjugates the character) taken
        # together with complex conjugation; psi(f g s) = chi(g) conj(psi(s)), so half the orbits carry the vector
        anti0 = np.zeros(len(perms), np.int64); self.antiunitary = False; self.conjugating = None
        if real_form:
            fname = conjugating_operation(cl, perms, chars, model)
            if fname is not None and 2*len(perms)*(2 if flip else 1) < 1024:
                F = cl.point_perm(fname); n0 = len(perms)
                perms = [list(q) for q in perms] + [[F[q[t]] for t in range(N)] for q in perms]
                chars = [complex(c) for c in chars] + [np.conj(complex(c)) for c in chars]
                anti0 = np.concatenate([anti0, np.ones(n0, np.int64)]); self.antiunitary = True; self.conjugating = fname
        perms = np.array(perms, np.int64); chars = np.array(chars, complex); ng0 = len(perms)
        bad = next((t for t, q in enumerate(perms) if not model_invariant(model, q)), None)
        assert bad is None, f'the model is not invariant under element {bad} of the group of this block (check point_ops)'
        assert (perms[0] == np.arange(N)).all()
        if parts is None:
            parts = next((q for q in candidate_parts(cl) if valid_parts(q, perms)), None)
            if parts is None:
                raise ValueError('layout engine: no partition of the sites into three or more parts that this group permutes')
        else:
            assert valid_parts(parts, perms), 'the group does not permute these parts'
        p, w = len(parts), len(parts[0]); self.p, self.w, self.N, self.nup, self.flip = p, w, N, nup, flip
        self.device = device; self.reserve_vectors = reserve_vectors; self.buffer_entries = int(buffer_entries)
        self.expand = expand or 'table'; self.fold = fold or ('scatter' if self.expand == 'fly' else 'table')
        self._auto = fold is None and expand is None and device == 'gpu'
        assert self.expand in ('table', 'fly') and not (self.expand == 'fly' and (device != 'gpu' or self.fold != 'scatter')), 'expand=fly: GPU, fold=scatter'
        assert self.fold in ('fly', 'table', 'scatter') and not (self.fold != 'table' and device != 'gpu'), 'fold=fly or scatter: GPU only'
        assert p <= 8
        if device == 'gpu':
            import cupy as xp
        else:
            xp = np
        self.xp = xp; self.chunk = chunk or (1 << 24 if device == 'gpu' else 1 << 20)
        NW = 1 << w; wm = NW-1; self.NW = NW; nf = 2 if flip else 1; nG = ng0*nf; self.nf, self.nG, self.group_order = nf, nG, nG
        ch = np.array([chars[g//nf]*(float(flip) if (g % nf) else 1.0) for g in range(nG)])
        M = next((m for m in range(1, 257) if np.abs(ch**m-1).max() < 1e-8), None)
        assert M is not None, 'characters are not roots of unity of order <= 256'
        self.Mroot = M; mcode = np.round(np.angle(ch)/(2*np.pi)*M).astype(np.int64) % M
        assert np.abs(np.exp(2j*np.pi*mcode/M)-ch).max() < 1e-8
        # psi(s) = w^e(g) (psi(g s))^(a(g)) with w = exp(2 pi i / M), a = 1 for an antiunitary element (then the amplitude is
        # conjugated); e = code of the character for the unitary elements, minus it for the others.  Along a chain of
        # elements the codes add, with the sign flipped after an antiunitary one.
        anti = np.array([anti0[g//nf] for g in range(nG)], np.int64); mcode = np.where(anti == 1, (-mcode) % M, mcode)
        assert not self.antiunitary or M <= 62, 'real form: characters of order <= 62'
        self._anti = anti; self.anti = xp.asarray(anti); self._MP = M*(2 if self.antiunitary else 1)   # phase codes: index + M * conjugated
        self.real = M <= 2; self._adtype = np.float64 if self.real else np.complex128      # sums and phase tables: always double
        self.dtype = self._adtype if not self.fp32 else (np.float32 if self.real else np.complex64)   # vectors and buffers
        PH = np.exp(2j*np.pi*np.arange(M)/M); self._PH = (PH.real.copy() if self.real else PH).astype(self._adtype)
        self._mcode = mcode; self.mcode = xp.asarray(mcode)
        part_of = np.zeros(N, np.int64); bit_of = np.zeros(N, np.int64)
        for s, q in enumerate(parts):
            for b, t in enumerate(q):
                part_of[t] = s; bit_of[t] = b
        self._part_of, self._bit_of, self.parts = part_of, bit_of, [list(q) for q in parts]
        # action of the operations on the words of the parts
        words = np.arange(NW, dtype=np.int64)
        PI = np.array([[part_of[perms[g, parts[s][0]]] for s in range(p)] for g in range(ng0)])
        SRC = np.zeros((ng0, p), np.int64); WTT = np.zeros((ng0, p, NW), np.int64)
        for g in range(ng0):
            for s in range(p):
                T = PI[g, s]; SRC[g, T] = s; img = np.zeros(NW, np.int64)
                for c in range(w):
                    img |= ((words >> c) & 1) << bit_of[perms[g, parts[s][c]]]
                WTT[g, T] = img
        self._PI, self._SRC, self._WTT = PI, SRC, WTT
        self.SRC = xp.asarray(SRC); self.WTT = xp.asarray(WTT.reshape(-1))
        # ranks of the pair words
        pc = np.zeros(NW, np.int64)
        for c in range(w):
            pc += (words >> c) & 1
        IDX = np.zeros(NW, np.int64); LOWS = []
        for n in range(w+1):
            m = pc == n; IDX[m] = np.arange(int(m.sum())); LOWS.append(words[m])
        comb = np.array([math.comb(w, n) for n in range(w+1)], np.int64); P2 = 2*w+1; self.P2 = P2
        OFFT = np.zeros((P2, NW), np.int64); NROW = np.zeros(P2, np.int64); W = []
        for n2 in range(P2):
            nlo = n2-pc; ok = (nlo >= 0) & (nlo <= w); c = np.where(ok, comb[np.clip(nlo, 0, w)], 0)
            OFFT[n2] = np.concatenate([[0], np.cumsum(c)[:-1]]); NROW[n2] = c.sum()
            W.append(np.concatenate([LOWS[n2-pc[h]] | (h << w) for h in range(NW) if ok[h]]) if NROW[n2] else np.zeros(0, np.int64))
        self._pc, self._NROW = pc, NROW
        self.IDX = xp.asarray(IDX); self.OFFT = xp.asarray(OFFT.reshape(-1))
        self.WCAT = xp.asarray(np.concatenate(W)); self.WOFF = xp.asarray(np.concatenate([[0], np.cumsum([len(x) for x in W])]))
        self._kW = [self._dev(x.astype(np.uint32)) for x in W]; self._kOFF = [self._dev(o.astype(np.int32)) for o in OFFT]
        self._kIDX = self._dev(IDX.astype(np.int32)); self._kPH = self._dev(self._PH)
        # pairs of parts and their orbits
        pairs = [(a, b) for a in range(p) for b in range(a+1, p)]; self._pair_rep, self._orbit = {}, {}
        for q in pairs:
            if q in self._pair_rep:
                continue
            orb = sorted({tuple(sorted((int(PI[g, q[0]]), int(PI[g, q[1]])))) for g in range(ng0)})
            for t in orb:
                self._pair_rep[t] = orb[0]
            self._orbit[orb[0]] = orb
        self._lays = {}; self._buf = None; self._OFFT_np = OFFT
        self._bs = self._bondsets(model)
        if not self._bs:
            raise ValueError('layout engine: the model has no couplings')
        self._home = self._tables(sorted(self._bs)[0]); H = self._home
        if dry:                                                  # sizes only: the layouts of the model, no basis
            for q in sorted(self._bs):
                self._tables(q)
            self.dim = None; return
        # compact basis: of the home entries of a G-orbit the one with the smallest index; orbits with a non-trivial
        # character on their stabiliser are left out
        E0 = H.nexp; chunk = self.chunk
        if self._auto:                                           # what fits on the device decides how much is stored
            xp.get_default_memory_pool().free_all_blocks(); self.expand, self.fold = self._choose_mode()
        assert self.expand == 'fly' or all(self._tables(q).nexp < 2**32 for q in self._bs), 'a layout with more than 2^32 entries: expand=fly (GPU)'
        if self.expand == 'fly':                                 # no table per entry: a bitmap of the representatives and its ranks
            bits, rank, xr, xc = [], [], [], []; dim = 0; ch = max(64, (chunk//64)*64); sh = xp.arange(64, dtype=np.uint64)
            for a in range(0, E0, ch):
                e = xp.arange(a, min(a+ch, E0), dtype=np.int64); m, code, cnt, bad = self._canon(self._decode(H, e)); ok = (m == e) & ~bad
                n64 = (len(e)+63)//64; pad = xp.zeros(n64*64, np.uint64); pad[:len(e)] = ok; pad = pad.reshape(n64, 64)
                per = pad.sum(axis=1, dtype=np.int64); c = xp.cumsum(per)
                bits.append((pad << sh).sum(axis=1, dtype=np.uint64)); rank.append(dim+c-per)
                ex = xp.flatnonzero(ok & (cnt > 1))                  # rows with a stabiliser: their numbers and sizes
                if len(ex):
                    xr.append(dim + xp.cumsum(ok, dtype=np.int64)[ex] - 1); xc.append(cnt[ex].astype(np.int64))
                dim += int(c[-1])
            # row numbers: 32 bits up to 2^32 - 2 rows, 64 beyond (rows64=True forces 64, for tests)
            self._rtype = rt = np.uint64 if (rows64 or dim >= 2**32-1) else np.uint32
            self.dim = dim; self._BITS = xp.concatenate(bits); self._RANK = xp.concatenate(rank).astype(rt); self._SG = None
            self._XR = xp.concatenate(xr).astype(rt) if xr else xp.zeros(1, rt); xcnt = xp.concatenate(xc) if xc else xp.zeros(0, np.int64)
            self._nx = int(len(xcnt)); self._CE = xp.zeros(0, np.uint32); del bits, rank, xr, xc; c0 = None
        else:
            assert not rows64, 'rows64: expand=fly'; self._rtype = np.uint32
            m0 = xp.zeros(E0, np.uint32); c0 = xp.zeros(E0, np.uint8); ok = xp.zeros(E0, bool); sg = xp.zeros(E0, np.uint16)
            for a in range(0, E0, chunk):
                e = xp.arange(a, min(a+chunk, E0), dtype=np.int64); m, code, cnt, bad = self._canon(self._decode(H, e))
                m0[a:a+len(e)] = m; c0[a:a+len(e)] = code; ok[a:a+len(e)] = (m == e) & ~bad; sg[a:a+len(e)] = cnt
            cid = xp.empty(E0, np.uint32); dim = 0; ce = []                  # 0xFFFFFFFF marks an entry without a row
            for a in range(0, E0, chunk):
                o = ok[a:a+chunk]; c = xp.cumsum(o, dtype=np.int64); cid[a:a+chunk] = xp.where(o, c-1+dim, 0xFFFFFFFF); dim += int(c[-1])
                ce.append((xp.flatnonzero(o)+a).astype(np.uint32))
            assert dim < 2**32-1, 'more than 2^32 rows'
            self.dim = dim; self._CE = xp.concatenate(ce) if ce else xp.zeros(0, np.uint32); del ce, ok
            self._SG = xp.empty(dim, np.uint16); H.P = xp.empty(E0, np.uint32)
            for a in range(0, dim, chunk):
                self._SG[a:a+chunk] = sg[self._CE[a:a+chunk].astype(np.int64)]
            for a in range(0, E0, chunk):
                H.P[a:a+chunk] = cid[m0[a:a+chunk].astype(np.int64)]
            del m0, sg, cid
        # codes: phase index + M * (index of the stabiliser size of the row); the tables hold phase * sqrt(size) for
        # the expansion and phase / sqrt(size) for the fold, so the kernels read no norm factor
        cnts = np.zeros(65536, np.int64)
        if self.expand == 'fly':
            cnts[1] = 1
            if self._nx:
                b = xp.bincount(xcnt, minlength=65536); cnts += b.get() if xp is not np else b
        else:
            for a in range(0, dim, chunk):
                b = xp.bincount(self._SG[a:a+chunk].astype(np.int64), minlength=65536); cnts += b.get() if xp is not np else b
        sizes = np.flatnonzero(cnts); sidx = np.zeros(65536, np.int64); sidx[sizes] = np.arange(len(sizes)); self._SIDX = xp.asarray(sidx)
        if self.expand == 'fly':                                 # the bitmap of the rows with a stabiliser and their size indices
            self._XS = self._SIDX[xcnt].astype(np.int32) if self._nx else xp.zeros(1, np.int32)
            sb = []; ch = max(64, (chunk//64)*64); sh = xp.arange(64, dtype=np.uint64)
            for a in range(0, max(dim, 1), ch):
                n64 = (min(a+ch, dim)-a+63)//64 if dim else 1; pad = xp.zeros(max(n64, 1)*64, np.uint64)
                if self._nx:
                    lo, hi = (int(v) for v in xp.searchsorted(self._XR, xp.asarray([a, a+ch], dtype=self._XR.dtype if (a+ch < 2**32 or rt is np.uint64) else np.int64)))
                    if hi > lo:
                        pad[self._XR[lo:hi].astype(np.int64)-a] = 1
                sb.append((pad.reshape(-1, 64) << sh).sum(axis=1, dtype=np.uint64))
            self._SB = xp.concatenate(sb); del sb, xcnt
        MP = self._MP; ncl = max(len(sizes), 1)
        self._ctype = np.uint8 if MP*ncl <= 256 else np.uint16; assert MP*ncl <= 65536
        # classes of rows: size of the stabiliser; in a real form also whether an antiunitary element maps the row's state
        # onto itself (then psi(r) = h t with t real and h = exp(i pi D / M), D the phase code of that element; packed as
        # size + 1024 (1 + D)).  Tables: expansion w^e sqrt(size) h (conj h for a conjugated entry), fold w^e conj(h) / sqrt(size).
        if len(sizes) == 0:
            sz, scd = np.ones(1), np.zeros(1, np.int64)
        elif self.antiunitary:
            sz, scd = (sizes & 1023).astype(float), sizes >> 10
        else:
            sz, scd = sizes.astype(float), np.zeros(len(sizes), np.int64)
        hf = np.where(scd > 0, np.exp(1j*np.pi*(scd-1)/M), 1.0); pcode = np.arange(MP) % M; pan = np.arange(MP) >= M
        ph = np.exp(2j*np.pi*pcode/M)
        te = (np.sqrt(sz)[:, None]*ph[None, :]*np.where(pan[None, :], np.conj(hf)[:, None], hf[:, None])).ravel()
        tf = (ph[None, :]*(np.conj(hf)/np.sqrt(sz))[:, None]).ravel()
        self._TE, self._TF = (self._dev((t.real if self.real else t).astype(self._adtype)) for t in (te, tf))
        self._CJ = self._dev((pan[None, :].astype(np.uint8) + 2*(scd > 0)[:, None].astype(np.uint8)).ravel().copy())
        self._PH2 = self._dev(np.exp(1j*np.pi*np.arange(max(M, 1))/M).astype(np.complex128))
        self._sc_class = scd > 0                                 # per class index: rows that hold one real number
        self.selfconjugate = int(cnts[sizes[scd > 0]].sum()) if (self.antiunitary and len(sizes)) else 0
        self.real_dim = (2*dim-self.selfconjugate) if self.antiunitary else (dim if self.real else 2*dim)   # real numbers that fix a vector
        self.levels = (2*dim-self.selfconjugate) if self.antiunitary else dim                                # levels of the block
        if self.expand == 'table':
            H.PC = xp.zeros(E0, self._ctype)
            for a in range(0, E0, chunk):
                H.PC[a:a+chunk] = self._code(c0[a:a+chunk], H.P[a:a+chunk])
        del c0
        if device == 'gpu':
            fl = 'float' if self.fp32 else 'double'
            src = CUDA.replace('TYPE', fl if self.real else f'complex<{fl}>').replace('ACC_T', 'double' if self.real else 'complex<double>')
            src = src.replace('REALBLOCK', '1' if self.real else '0').replace('STORE_R', fl).replace('ANTIU', '1' if self.antiunitary else '0')
            src = src.replace('HAS_DIAG', '1' if self._has_diag else '0')
            src = src.replace('ROW_T', 'unsigned long long' if self._rtype is np.uint64 else 'unsigned int')
            src = src.replace('CODE_T', 'unsigned char' if self._ctype is np.uint8 else 'unsigned short')
            src = src.replace('CONJ(', '(' if self.real else 'conj(').replace('VEC2_T', 'float2' if self.fp32 else 'double2')
            src = src.replace('ATOMIC_ADD(y + j, v);', f'atomicAdd(y + j, ({fl})v);' if self.real else
                              f'atomicAdd(({fl}*)(y + j), ({fl})v.real()); atomicAdd(({fl}*)(y + j) + 1, ({fl})v.imag());')
            self._cuda_src = src; self._kpn = {}
            mod = xp.RawModule(code=src, options=('-std=c++17',))
            self._kp, self._ke, self._kf = mod.get_function('pair'), mod.get_function('expand'), mod.get_function('fold')
            self._kfm = mod.get_function('foldm'); self._fold_fused = os.environ.get('EDC_FOLD_FUSED', '1') != '0'
            self._kpd = mod.get_function('pairdot')
            self._kff = mod.get_function('foldfly'); self._ks = mod.get_function('scatter'); self._kc = mod.get_function('canon')
            self._g = dict(WTT=xp.asarray(self._WTT.reshape(-1).astype(np.int32)), SRC=xp.asarray(self._SRC.reshape(-1).astype(np.int32)),
                           MCODE=xp.asarray(self._mcode.astype(np.int32)), AN=xp.asarray(self._anti.astype(np.int32)), WCAT=self.WCAT.astype(np.uint32), WOFF=self.WOFF.astype(np.int64),
                           OFFT=xp.asarray(self._OFFT_np.reshape(-1).astype(np.int32)), PH=self._kPH, SIDX=self._SIDX.astype(np.int32))
        else:
            self._clib = _cpu_library(self.real, self._ctype, fp32=self.fp32, antiunitary=self.antiunitary)
            self.lib = self._clib
        log(f'layout engine: {p} parts of {w} sites, group {nG}, dimension {dim:,d}; home layout {H.nexp:,d} entries; {time.perf_counter()-t0:.1f} s')
        for q in sorted(self._bs):
            self._layout(q)
        if device != 'gpu':
            if self._buf is not None:
                for b_ in self._buf:
                    edc.advise_hugepage(b_)
            for q in sorted(self._bs):
                lay = self._lays[q]
                if hasattr(lay, 'P'):
                    edc.advise_hugepage(lay.P)
                for F in getattr(lay, 'F', ()):
                    edc.advise_hugepage(F)
        if device == 'gpu':
            xp.get_default_memory_pool().free_all_blocks()
        self.setup_seconds = time.perf_counter()-t0

    # ------------------------------------------------------------------ helpers
    def _dev(self, a):
        return self.xp.asarray(a)

    def mode_needs(self, reserve_vectors=None):
        """Device bytes of each (expand, fold) combination beside reserve_vectors vectors of the block (default: the
        engine's own count), from the layout sizes alone, so also after a dry construction.  Returns (need, forced,
        sizes); forced: entry or row numbers do not fit the tables, only (fly, scatter) is possible."""
        rv = self.reserve_vectors if reserve_vectors is None else reserve_vectors
        vs = (8 if self.real else 16)//(2 if self.fp32 else 1); cs = 5
        lays = [self._tables(q) for q in sorted(self._bs)]; E0 = self._home.nexp; Et = sum(l.nexp for l in lays)
        dim = min(l.nexp//len(l.D) for l in lays)
        cmax = max(int((self._NROW*l._Mc).max()) for l in lays); ymax = max(l.nexp for l in lays); t = sum(len(l.D) for l in lays)
        forced = ymax >= 2**32 or dim >= 0.9*2**32
        res = rv*dim*vs; rows = 6*dim
        need = {('table', 'table'): max(Et*cs + t*dim*cs + (cmax+ymax)*vs + rows + res, 17*E0),
                ('table', 'fly'): max(Et*cs + (cmax+ymax)*vs + rows + res, 17*E0),
                ('table', 'scatter'): max(Et*cs + 2*cmax*vs + rows + res, 17*E0),
                ('fly', 'scatter'): 2*self._chunk_entries(lays)*vs + self._chunk_entries(lays)*cs + E0//5 + dim//6 + res}
        return need, forced, dict(dim=dim, Et=Et, E0=E0, cmax=cmax, ymax=ymax, vector_bytes=dim*vs)

    def _choose_mode(self):
        """(expand, fold): the fastest combination whose tables and buffers fit in the free device memory beside
        reserve_vectors vectors of the block.  (table, table) is the fastest; (table, fly) has no fold tables; (table,
        scatter) holds both buffers class by class; (fly, scatter) stores no table per entry at all.  Decided before the
        basis is built, from the layout sizes: the dimension is at most about (entries of a layout) / (pairs in its orbit).
        Measured on one H100: fold fly 6 to 13 % slower than table, scatter 20 to 32 %."""
        xp = self.xp
        need, forced, _ = self.mode_needs()
        free = xp.cuda.Device().mem_info[0] + xp.get_default_memory_pool().free_bytes()
        if forced:                                               # entry or row numbers do not fit the tables: nothing stored per entry
            return ('fly', 'scatter')
        self.mode_need = {'/'.join(k): int(v) for k, v in need.items()}; self.mode_free = int(free)
        return next((k for k in need if need[k] <= 0.92*free), ('fly', 'scatter'))

    def _chunk_entries(self, lays):
        """Entries of the largest piece handled at once without tables: whole columns of a class, at most buffer_entries
        (at least one column)."""
        best = 0
        for l in lays:
            for n2 in range(self.P2):
                nrow, Mc = int(self._NROW[n2]), int(l._Mc[n2])
                if nrow and Mc:
                    best = max(best, nrow*min(Mc, max(1, self.buffer_entries//nrow)))
        return best

    def _code(self, phase, rows):
        """Phase codes and compact rows (0xFFFFFFFF = none) -> codes that also carry the stabiliser size of the row."""
        xp = self.xp; r = rows.astype(np.int64); ok = r < self.dim
        sg = self._SG[xp.where(ok, r, 0)].astype(np.int64) if self.dim else xp.zeros(len(r), np.int64)
        return (phase.astype(np.int64) + self._MP*xp.where(ok, self._SIDX[sg], 0)).astype(self._ctype)

    @property
    def stored_bytes(self):
        if self.expand == 'fly':
            return int(self._BITS.nbytes + self._RANK.nbytes + self._SB.nbytes + self._XR.nbytes + self._XS.nbytes)
        return int(self._CE.nbytes + self._SG.nbytes + sum(l.P.nbytes+l.PC.nbytes+sum(f.nbytes for f in l.F)+sum(f.nbytes for f in l.FC)
                                                           for l in self._lays.values() if hasattr(l, 'F')))

    @property
    def expanded(self):
        return {q: l.nexp for q, l in self._lays.items()}

    def _bondsets(self, model):
        """Bonds of the model by pair of parts (a bond inside one part is shared equally among the pairs that contain
        the part); only the orbit representatives are kept, and their images must add up to the whole model.
        GPU: zz bonds without exchange (J_xy = 0, e.g. long-range dipolar terms) are not put in the bond loop of the
        pair kernel; their energy is read from six small tables per pair of parts (_diag_tables, kernels built with
        HAS_DIAG).  Whether the kernels have the tables is decided by the first model (EDC_DIAG_LUT=0: never)."""
        p, w, part_of, bit_of = self.p, self.w, self._part_of, self._bit_of; acc = {}; accd = {}; tot = np.zeros(2)
        first = not hasattr(self, '_has_diag')
        lut = (self.device == 'gpu' and os.environ.get('EDC_DIAG_LUT', '1') != '0') if first else self._has_diag
        for (i, j), (jxy, jz) in model.bonds.items():
            if not (jxy or jz):
                continue
            tot += (jxy, jz); s, t = int(part_of[i]), int(part_of[j])
            targets = [((min(s, t), max(s, t)), 1.0)] if s != t else [((min(s, u), max(s, u)), 1.0/(p-1)) for u in range(p) if u != s]
            for q, wt in targets:
                bit = lambda site: int(bit_of[site]) + (0 if part_of[site] == q[0] else w)
                if lut and jxy == 0:
                    key = (min(bit(i), bit(j)), max(bit(i), bit(j))); dq = accd.setdefault(q, {}); dq[key] = dq.get(key, 0.0) + wt*jz
                else:
                    e = acc.setdefault(q, {}).setdefault((1 << bit(i)) | (1 << bit(j)), [0.0, 0.0]); e[0] += wt*jxy; e[1] += wt*jz
        if first:
            self._has_diag = bool(lut and accd)
        sets = {}; cov = np.zeros(2)
        for q in sorted(set(acc) | set(accd)):
            if self._pair_rep[q] == q:
                d = acc.get(q, {})
                ms = sorted(d); jx = np.array([d[m][0] for m in ms], np.float64); jz = np.array([d[m][1] for m in ms], np.float64)
                sets[q] = dict(MASK=self._dev(np.array(ms, np.uint32)), JXY=self._dev(jx), JZ=self._dev(jz), nb=len(ms), dsum=float(0.25*jz.sum()))
                cov += len(self._orbit[q])*np.array([jx.sum(), jz.sum()])
                if self._has_diag:
                    dq = accd.get(q, {})
                    sets[q]['DT'] = self._dev(self._diag_tables(dq)); sets[q]['hl'] = (w+1)//2
                    cov[1] += len(self._orbit[q])*sum(dq.values())
        assert np.allclose(cov, tot, atol=1e-9*max(1.0, np.abs(tot).max())), 'the model is not invariant under the group of this block'
        return sets

    def _diag_tables(self, dq):
        """The zz energy sum V_ab S^z_a S^z_b (S^z = +-1/2) of the couplings dq {(bit a, bit b): V} of one pair of parts,
        bits 0..w-1 of the first part (word a0) and w..2w-1 of the second (a1), as six tables read with the two words split
        into a low half of hl = ceil(w/2) bits and a high half:
        E = ES[a0] + ET[a1] + T00[a0 lo, a1 lo] + T01[a0 lo, a1 hi] + T10[a0 hi, a1 lo] + T11[a0 hi, a1 hi]
        (exact: every coupling joins two bits, so it belongs to one table).  Laid out one after the other, in that order;
        (2 + 2) 2^w + 2^(2 hl) + 2^(2 (w - hl)) doubles (w = 12: 192 KiB, w = 13: 416 KiB)."""
        w = self.w; hl = (w+1)//2; hh = w - hl; N = 1 << w
        z = lambda vals, k: np.where((vals >> k) & 1, 0.5, -0.5)
        full, lo, hi = np.arange(N, dtype=np.int64), np.arange(1 << hl, dtype=np.int64), np.arange(1 << hh, dtype=np.int64)
        ES, ET = np.zeros(N), np.zeros(N)
        T = {('l', 'l'): np.zeros((1 << hl, 1 << hl)), ('l', 'h'): np.zeros((1 << hl, 1 << hh)),
             ('h', 'l'): np.zeros((1 << hh, 1 << hl)), ('h', 'h'): np.zeros((1 << hh, 1 << hh))}
        half = lambda k: ('l', k, lo) if k < hl else ('h', k - hl, hi)
        for (a, b), v in sorted(dq.items()):
            if b < w:                                            # both in the first part
                ES += v*z(full, a)*z(full, b)
            elif a >= w:                                         # both in the second part
                ET += v*z(full, a - w)*z(full, b - w)
            else:                                                # one in each: a in the first part, b in the second
                ha, ka, va = half(a); hb, kb, vb = half(b - w)
                T[(ha, hb)] += v*np.outer(z(va, ka), z(vb, kb))
        return np.concatenate([ES, ET, T[('l', 'l')].ravel(), T[('l', 'h')].ravel(), T[('h', 'l')].ravel(), T[('h', 'h')].ravel()])

    def _tables(self, q):
        """Layout of the pair q: spectator representatives under K_q, their columns, the bases of the classes."""
        if q in self._lays:
            return self._lays[q]
        xp, p, w, nf, NW, nup = self.xp, self.p, self.w, self.nf, self.NW, self.nup; PI, SRC, WTT = self._PI, self._SRC, self._WTT
        lay = _Lay(); lay.q = q; lay.sp = [t for t in range(p) if t not in q]; ns = len(lay.sp); NS = 1 << (ns*w); fullS = NS-1
        ng0 = len(PI); K = [g for g in range(self.nG) if {int(PI[g//nf, q[0]]), int(PI[g//nf, q[1]])} == set(q)]; assert K[0] == 0
        lay.nK = len(K)
        lay.D = [next(g0*nf for g0 in range(ng0) if {int(PI[g0, t[0]]), int(PI[g0, t[1]])} == set(q)) for t in self._orbit[q]]
        specs = np.arange(NS, dtype=np.int64); pw = [(specs >> (j*w)) & (NW-1) for j in range(ns)]

        def image(g):
            g0, f = divmod(g, nf); img = np.zeros(NS, np.int64)
            for j, T in enumerate(lay.sp):
                img |= WTT[g0, T][pw[lay.sp.index(int(SRC[g0, T]))]] << (j*w)
            return img ^ (fullS*f)
        best = np.full(NS, 1 << 62, np.int64); kel = np.zeros(NS, np.int64)
        for g in K:
            img = image(g); m = img < best; best[m] = img[m]; kel[m] = g
        reps = np.unique(best); fixed = np.zeros((len(K), len(reps)), bool)
        for i, g in enumerate(K):
            fixed[i] = image(g)[reps] == reps
        nst = fixed.sum(axis=0); withst = np.flatnonzero(nst > 1); smax = int(nst.max()) if len(reps) else 1
        STABN = np.ones(NS, np.int64); STROW = np.zeros(NS, np.int64); STABL = np.zeros((max(len(withst), 1), smax), np.int64); Ka = np.array(K)
        for row, j in enumerate(withst):
            st = Ka[fixed[:, j]]; STABN[reps[j]] = len(st); STROW[reps[j]] = row; STABL[row, :len(st)] = st
        pcs = np.zeros(NS, np.int64)
        for c in range(ns*w):
            pcs += (specs >> c) & 1
        COL = np.zeros(NS, np.int64); Mc = np.zeros(self.P2, np.int64); cols = []
        for n2 in range(self.P2):
            c = reps[pcs[reps] == nup-n2]; cols.append(c); Mc[n2] = len(c); COL[c] = np.arange(len(c))
        BASE = np.concatenate([[0], np.cumsum(self._NROW*Mc)]); lay.nexp = int(BASE[-1])     # may exceed 2^32 (then no table per entry: expand=fly)
        lay._Mc, lay._BASE, lay.smax = Mc, BASE, smax
        lay.REP, lay.KEL, lay.STABN, lay.STROW, lay.STABL = (xp.asarray(x) for x in (best, kel, STABN, STROW, STABL))
        lay.PCS, lay.COL, lay.Mc, lay.BASE = (xp.asarray(x) for x in (pcs, COL, Mc, BASE))
        lay.COLS = xp.asarray(np.concatenate(cols) if lay.nexp else np.zeros(1, np.int64))
        lay._COFF = np.concatenate([[0], np.cumsum([len(c) for c in cols])]); lay.COFF = xp.asarray(lay._COFF)
        self._lays[q] = lay
        return lay

    def _layout(self, q):
        """The conversion tables of the layout of q (expand: entry -> row; fold: row -> entry, per pair of the orbit)."""
        lay = self._tables(q)
        if hasattr(lay, 'F'):
            return lay
        xp, chunk, dim, M, H = self.xp, self.chunk, self.dim, self.Mroot, self._home
        if self.expand == 'fly':
            assert len(H.D) <= 8, 'expand=fly: at most eight pairs in the orbit of the home pair'
            lay.F, lay.FC = [], []; st = lay.STABN.astype(np.float64); pad = lambda v, n: list(v) + [0]*(n-len(v))
            lay.CW = [1.0/st[lay.COLS[int(lay._COFF[n2]):int(lay._COFF[n2+1])]] if int(lay._Mc[n2]) else None for n2 in range(self.P2)]
            lay.PARC = xp.asarray(np.array([self.p, self.w, self.nf, self.nup, M, self.P2, len(H.D), H.smax] + pad([H.q[0], H.q[1]] + H.sp, 16)
                                           + pad([lay.q[0], lay.q[1]] + lay.sp, 16) + pad(H.D, 8), np.int32))
            for L_ in (lay, H):
                if not hasattr(L_, 'g'):
                    L_.g = dict(KEL=L_.KEL.astype(np.int32), COL=L_.COL.astype(np.int32), BASE=L_.BASE.astype(np.int64), MC=L_.Mc.astype(np.int64),
                                COLS=L_.COLS.astype(np.uint32), COFF=L_.COFF.astype(np.int64), STABN=L_.STABN.astype(np.int32),
                                STROW=L_.STROW.astype(np.int32), STABL=L_.STABL.reshape(-1).astype(np.int32))
            cmax = self._chunk_entries([lay])                     # a class is handled in pieces of whole columns
            if self._buf is None or self._buf[0].size < cmax:
                self._buf = self._pbuf = None
                self._buf = (xp.empty(cmax, self.dtype), xp.empty(cmax, self.dtype)); self._pbuf = (xp.empty(cmax, self._rtype), xp.empty(cmax, self._ctype))
            return lay
        if lay is not H:
            E = lay.nexp; lay.P = xp.zeros(E, np.uint32); lay.PC = xp.zeros(E, self._ctype)
            for a in range(0, E, chunk):
                e = xp.arange(a, min(a+chunk, E), dtype=np.int64); m, code, cnt, bad = self._canon(self._decode(lay, e))
                rows = H.P[m]; lay.P[a:a+len(e)] = rows; lay.PC[a:a+len(e)] = self._code(code, rows)
        if self.fold == 'table':
            lay.F = [xp.zeros(dim, np.uint32) for _ in lay.D]; lay.FC = [xp.zeros(dim, self._ctype) for _ in lay.D]
            for a in range(0, dim, chunk):
                wd = self._decode(H, self._CE[a:a+chunk].astype(np.int64))
                for i, d in enumerate(lay.D):
                    u = self._apply_el(d, wd); kel = lay.KEL[self._spec(lay, u)]; v = self._apply_var(kel, u)
                    lay.F[i][a:a+chunk] = self._entry(lay, v)
                    ad = int(self._anti[d]); pc = (int(self._mcode[d]) + (-self.mcode[kel] if ad else self.mcode[kel])) % M + M*(self.anti[kel] ^ ad)
                    lay.FC[i][a:a+chunk] = (pc + self._MP*self._SIDX[self._SG[a:a+chunk].astype(np.int64)]).astype(self._ctype)
        elif self.fold == 'scatter':
            lay.F, lay.FC = [], []; st = lay.STABN.astype(np.float64)
            lay.CW = [1.0/st[lay.COLS[int(lay.COFF[n2]):int(lay.COFF[n2+1])]] if int(lay._Mc[n2]) else None for n2 in range(self.P2)]
        else:
            lay.F, lay.FC = [], []; hp = [H.q[0], H.q[1]] + H.sp; qp = [lay.q[0], lay.q[1]] + lay.sp
            lay.PAR = [xp.asarray(np.array([self.p, self.w, self.nf, self.nup, M, self.P2, d, 0] + hp + [0]*(16-len(hp)) + qp + [0]*(16-len(qp)), np.int32))
                       for d in lay.D]
        if self.device == 'gpu':
            for L_ in (lay, H):
                if not hasattr(L_, 'g'):
                    L_.g = dict(KEL=L_.KEL.astype(np.int32), COL=L_.COL.astype(np.int32), BASE=L_.BASE.astype(np.int64), MC=L_.Mc.astype(np.int64),
                                COLS=L_.COLS.astype(np.uint32), COFF=L_.COFF.astype(np.int64))
        # buffers: the result of the pair operator for a whole layout; on a GPU its input class by class
        cmax = int((self._NROW*lay._Mc).max()) if self.device == 'gpu' else lay.nexp
        ymax = cmax if self.fold == 'scatter' else lay.nexp               # scatter: the result too is held class by class
        if self._buf is None or self._buf[1].size < ymax or self._buf[0].size < cmax:
            nx = max(cmax, self._buf[0].size if self._buf else 0); ny = max(ymax, self._buf[1].size if self._buf else 0)
            self._buf = None; self._buf = (xp.empty(nx, self.dtype), xp.empty(ny, self.dtype))
        return lay

    def _apply_el(self, g, wd):
        g0, f = divmod(int(g), self.nf); NW = self.NW; fl = (NW-1)*f
        return [self.WTT[(g0*self.p+T)*NW + wd[int(self._SRC[g0, T])]] ^ fl for T in range(self.p)]

    def _apply_var(self, g, wd):
        xp, p, NW = self.xp, self.p, self.NW; g0 = g//self.nf; fl = (g % self.nf)*(NW-1); ws = xp.stack(wd); ar = xp.arange(len(g))
        return [self.WTT[(g0*p+T)*NW + ws[self.SRC[g0, T], ar]] ^ fl for T in range(p)]

    def _spec(self, lay, v):
        s = v[lay.sp[0]]
        for j in range(1, len(lay.sp)):
            s = s | (v[lay.sp[j]] << (j*self.w))
        return s

    def _entry(self, lay, v):
        spec = self._spec(lay, v); n2 = self.nup-lay.PCS[spec]
        return lay.BASE[n2] + (self.OFFT[n2*self.NW + v[lay.q[1]]] + self.IDX[v[lay.q[0]]])*lay.Mc[n2] + lay.COL[spec]

    def _decode(self, lay, e):
        xp, w = self.xp, self.w; n2 = xp.searchsorted(lay.BASE, e, side='right')-1; loc = e-lay.BASE[n2]; Mc = lay.Mc[n2]; row = loc//Mc
        pw = self.WCAT[self.WOFF[n2]+row]; spec = lay.COLS[lay.COFF[n2]+(loc-row*Mc)]; out = [None]*self.p
        out[lay.q[0]] = pw & (self.NW-1); out[lay.q[1]] = pw >> w
        for j, T in enumerate(lay.sp):
            out[T] = (spec >> (j*w)) & (self.NW-1)
        return out

    def _canon(self, wd):
        """Home entry of the representative of the orbit of each state, the phase code of an operation that reaches it,
        the number of operations that do, and whether two of them differ in character (then the block has no such state)."""
        xp, H, M = self.xp, self._home, self.Mroot; n = len(wd[0])
        if self.canon == 'batched':
            return self._canon_batched(wd)
        if self.antiunitary:
            return self._canon_anti(wd)
        best = xp.full(n, 1 << 62, np.int64); bcode = xp.zeros(n, np.int64); cnt = xp.zeros(n, np.int64); bad = xp.zeros(n, bool)

        def upd(idx, e, code):
            b, bc, ct, bd = (best, bcode, cnt, bad) if idx is None else (best[idx], bcode[idx], cnt[idx], bad[idx])
            lt = e < b; eq = e == b
            nb_ = xp.where(lt, e, b); nc = xp.where(lt, code, bc); nt = xp.where(lt, 1, ct+eq); nd = xp.where(lt, False, bd | (eq & (code != bc)))
            if idx is None:
                best[:] = nb_; bcode[:] = nc; cnt[:] = nt; bad[:] = nd
            else:
                best[idx] = nb_; bcode[idx] = nc; cnt[idx] = nt; bad[idx] = nd
        for d in H.D:
            u = self._apply_el(d, wd); su = self._spec(H, u); rep = H.REP[su]; kel = H.KEL[su]; v = self._apply_var(kel, u)
            code = (int(self._mcode[d]) + self.mcode[kel]) % M
            upd(None, self._entry(H, v), code)
            sn = H.STABN[rep]
            for i in range(1, H.smax):
                idx = xp.flatnonzero(sn > i)
                if len(idx) == 0:
                    break
                h = H.STABL[H.STROW[rep[idx]], i]; vv = self._apply_var(h, [x[idx] for x in v])
                upd(idx, self._entry(H, vv), (code[idx] + self.mcode[h]) % M)
        return best, bcode, cnt, bad

    def _canon_batched(self, wd):
        """Reduce contiguous, state-major stabiliser segments, one coset and bounded state chunk at a time."""
        xp, H, M = self.xp, self._home, self.Mroot
        n = len(wd[0]); anti = self.antiunitary
        best = xp.full(n, 1 << 62, np.int64); cnt = xp.zeros(n, np.int64)
        bad = xp.zeros(n, bool); cu = xp.zeros(n, np.int64); ca = xp.zeros(n, np.int64)
        hu = xp.zeros(n, bool); ha = xp.zeros(n, bool)
        # Bound a segment batch by chunk + smax pairs: cuts fall only between
        # states. The candidate and word temporaries are O(p * (chunk+smax));
        # input, output and transformed d-image arrays are O(p*n) separately.
        if xp is not np and not hasattr(self, '_canon_reduce_kernel'):
            self._canon_reduce_kernel = xp.RawKernel(r"""
            extern "C" __global__ void reduce(const long long* off, const long long* e,
                const long long* c, const long long* an, long long* best, long long* cnt,
                bool* bad, long long* cu, bool* hu, long long* ca, bool* ha, long long n) {
              long long j = (long long)blockDim.x * blockIdx.x + threadIdx.x;
              if (j >= n) return;
              long long b=best[j], ct=cnt[j], u=cu[j], a=ca[j];
              bool bd=bad[j], h=hu[j], z=ha[j];
              for (long long t=off[j]; t<off[j+1]; ++t) {
                bool lt=e[t]<b, eq=e[t]==b, un=an[t]==0;
                bd=lt ? false : (bd || (eq && un && h && c[t]!=u) || (eq && !un && z && c[t]!=a));
                ct=lt ? 1 : ct+eq;
                if (lt || (eq && un && !h)) u=c[t];
                if (lt || (eq && !un && !z)) a=c[t];
                h=lt ? un : (h || (eq && un)); z=lt ? !un : (z || (eq && !un));
                if (lt) b=e[t];
              }
              best[j]=b; cnt[j]=ct; bad[j]=bd; cu[j]=u; hu[j]=h; ca[j]=a; ha[j]=z;
            }""", 'reduce')
        for d in H.D:
            ed, ad = int(self._mcode[d]), int(self._anti[d]) if anti else 0
            u = self._apply_el(d, wd); su = self._spec(H, u)
            rep_all = H.REP[su]; kel = H.KEL[su]; v_all = self._apply_var(kel, u)
            code_all = (ed + (-self.mcode[kel] if ad else self.mcode[kel])) % M
            an_all = (self.anti[kel] ^ ad) if anti else xp.zeros(n, np.int64)
            counts_all = H.STABN[rep_all]; offsets = xp.empty(n+1, np.int64); offsets[0] = 0
            offsets[1:] = xp.cumsum(counts_all, dtype=np.int64)
            total = int(offsets[-1])
            cuts = xp.searchsorted(offsets, xp.arange(self.chunk, total, self.chunk, dtype=np.int64), side='right')-1
            cuts = cuts.get() if xp is not np else cuts
            boundaries = np.unique(np.concatenate(([0], cuts, [n])))
            for start, stop in zip(boundaries[:-1], boundaries[1:]):
                start, stop = int(start), int(stop)
                if stop == start:
                    continue
                sl = slice(start, stop); m = stop-start
                rep, v, code, an, counts = rep_all[sl], [x[sl] for x in v_all], code_all[sl], an_all[sl], counts_all[sl]
                off = xp.empty(m+1, np.int64); off[0] = 0; off[1:] = xp.cumsum(counts, dtype=np.int64)
                idx = xp.repeat(xp.arange(m, dtype=np.int64), counts)
                ii = xp.arange(len(idx), dtype=np.int64) - xp.repeat(off[:-1], counts)
                # Stabiliser element zero is the identity, so the d-image is included.
                h = H.STABL[H.STROW[rep[idx]], ii]
                # Rows without a stabiliser use the padded identity at index zero.
                vv = self._apply_var(h, [x[idx] for x in v]); e = self._entry(H, vv)
                ci = (code[idx] + xp.where(an[idx] != 0, -self.mcode[h], self.mcode[h])) % M
                ai = (an[idx] ^ self.anti[h]).astype(np.int64) if anti else xp.zeros(len(idx), np.int64)
                if xp is not np:
                    self._canon_reduce_kernel(((m+255)//256,), (256,), (off, e, ci, ai, best[sl], cnt[sl], bad[sl], cu[sl], hu[sl], ca[sl], ha[sl], np.int64(m)))
                    continue
                starts = off[:-1]; db = np.minimum.reduceat(e, starts); eq = e == db[idx]
                dc = np.add.reduceat(eq.astype(np.int64), starts)
                # First code of each kind, and min/max detect differing equal-min codes.
                first = np.minimum.reduceat(np.where(eq, np.arange(len(idx)), len(idx)), starts)
                values = []
                for kind in (0, 1):
                    mask = eq & (ai == kind)
                    lo = np.minimum.reduceat(np.where(mask, ci, M), starts)
                    hi = np.maximum.reduceat(np.where(mask, ci, -1), starts)
                    present = hi >= 0
                    fi = np.minimum.reduceat(np.where(mask, np.arange(len(idx)), len(idx)), starts)
                    cv = ci[np.minimum(fi, len(idx)-1)]
                    values.append((present, cv, present & (lo != hi)))
                (du, ucode, bu), (da, acode, ba) = values
                b, ct, bd, uc, uh, ac, ah = (x[sl] for x in (best, cnt, bad, cu, hu, ca, ha))
                lt = db < b; same = db == b; initial = ci[first]
                bad[sl] = np.where(lt, bu | ba, bd | (same & (bu | ba | (du & uh & (uc != ucode)) | (da & ah & (ac != acode)))))
                cnt[sl] = np.where(lt, dc, ct + same*dc)
                cu[sl] = np.where(lt, np.where(du, ucode, initial), np.where(same & du & ~uh, ucode, uc))
                ca[sl] = np.where(lt, np.where(da, acode, initial), np.where(same & da & ~ah, acode, ac))
                hu[sl] = np.where(lt, du, uh | (same & du)); ha[sl] = np.where(lt, da, ah | (same & da))
                best[sl] = np.minimum(b, db)
        # The code is unspecified when bad is true. Such states have no row;
        # _code may store their code, but kernels never read the invalid row's code.
        if anti:
            return best, xp.where(hu, cu, ca+M), cnt + 1024*xp.where(hu & ha, 1 + (ca-cu) % M, 0), bad
        return best, cu, cnt, bad

    def _canon_anti(self, wd):
        """_canon for a group with antiunitary elements.  Per state: the home entry of the representative; the phase code
        of an operation that reaches it plus M if that operation conjugates (a unitary one is preferred); the class of the
        orbit, packed as (number of operations that reach the entry) + 1024 (1 + D) if both kinds do, D = code of an
        antiunitary one minus code of a unitary one (then psi of the state lies on a line of phase w^(D/2)); and whether
        two operations of one kind differ in their code (then the block has no such state)."""
        xp, H, M = self.xp, self._home, self.Mroot; n = len(wd[0])
        st = dict(best=xp.full(n, 1 << 62, np.int64), cnt=xp.zeros(n, np.int64), bad=xp.zeros(n, bool), cu=xp.zeros(n, np.int64), hu=xp.zeros(n, bool),
                  ca=xp.zeros(n, np.int64), ha=xp.zeros(n, bool))

        def upd(idx, e, code, an):
            b, ct, bd, cu, hu, ca, ha = (st[k_] if idx is None else st[k_][idx] for k_ in ('best', 'cnt', 'bad', 'cu', 'hu', 'ca', 'ha'))
            lt = e < b; eq = e == b; un = ~an
            new = dict(best=xp.where(lt, e, b), cnt=xp.where(lt, 1, ct+eq),
                       bad=xp.where(lt, False, bd | (eq & un & hu & (code != cu)) | (eq & an & ha & (code != ca))),
                       cu=xp.where(lt | (eq & un & ~hu), code, cu), hu=xp.where(lt, un, hu | (eq & un)),
                       ca=xp.where(lt | (eq & an & ~ha), code, ca), ha=xp.where(lt, an, ha | (eq & an)))
            for k_, v_ in new.items():
                if idx is None:
                    st[k_][:] = v_
                else:
                    st[k_][idx] = v_
        for d in H.D:
            ed, ad = int(self._mcode[d]), int(self._anti[d])
            u = self._apply_el(d, wd); su = self._spec(H, u); rep = H.REP[su]; kel = H.KEL[su]; v = self._apply_var(kel, u)
            code = (ed + (-self.mcode[kel] if ad else self.mcode[kel])) % M; an = (self.anti[kel] ^ ad).astype(bool)
            upd(None, self._entry(H, v), code, an)
            sn = H.STABN[rep]
            for i in range(1, H.smax):
                idx = xp.flatnonzero(sn > i)
                if len(idx) == 0:
                    break
                h = H.STABL[H.STROW[rep[idx]], i]; vv = self._apply_var(h, [x[idx] for x in v]); ci, ai = code[idx], an[idx]
                upd(idx, self._entry(H, vv), (ci + xp.where(ai, -self.mcode[h], self.mcode[h])) % M, ai ^ self.anti[h].astype(bool))
        hu, ha, cu, ca = st['hu'], st['ha'], st['cu'], st['ca']
        return st['best'], xp.where(hu, cu, ca+M), st['cnt'] + 1024*xp.where(hu & ha, 1 + (ca-cu) % M, 0), st['bad']

    def selfconjugate_rows(self):
        """Rows of a real form whose orbit an antiunitary element maps onto itself: they hold one real number."""
        xp = self.xp
        if not hasattr(self, '_scrows'):
            if not self.antiunitary or self.selfconjugate == 0:
                self._scrows = xp.zeros(0, np.int64)
            elif self.expand == 'fly':
                m = xp.asarray(self._sc_class)[self._XS[:self._nx].astype(np.int64)]; self._scrows = self._XR[:self._nx][m].astype(np.int64)
            else:
                scc = xp.asarray(self._sc_class); out = []
                for a in range(0, self.dim, self.chunk):
                    out.append(xp.flatnonzero(scc[self._SIDX[self._SG[a:a+self.chunk].astype(np.int64)]])+a)
                self._scrows = xp.concatenate(out) if out else xp.zeros(0, np.int64)
        return self._scrows

    def project(self, x):
        """Real form: put x into the real space of the block (the self-conjugate rows keep their real part).  The product
        maps that space onto itself; a start vector has to lie in it (edc.hubbard.sym.lanczos calls this)."""
        if self.antiunitary and self.selfconjugate:
            rows = self.selfconjugate_rows(); x[rows] = x[rows].real.astype(x.dtype)
        return x

    # ------------------------------------------------------------------ product
    def _product(self, bs, x, y, accumulate):
        xp = self.xp; assert x.dtype == self.dtype and y.dtype == self.dtype, f'layout engine: vectors of type {np.dtype(self.dtype).name}'
        if self.device != 'gpu' and np.may_share_memory(x, y):
            x = x.copy()
        if not accumulate:
            if self.device != 'gpu':
                self._clib.fill0(y.ctypes.data_as(ctypes.c_void_p), ctypes.c_int64(self.dim))
            else:
                y[...] = 0
        if self.dim == 0:
            return y
        dim = self.dim; w = np.int32(self.w)
        for q in sorted(bs):
            lay = self._layout(q); b = bs[q]; n = lay.nexp; sc = self.fold == 'scatter'; Y = self._buf[1] if sc else self._buf[1][:n]
            if self.device == 'gpu':
                for n2 in range(self.P2):
                    nrow, Mc = int(self._NROW[n2]), int(lay._Mc[n2])
                    if nrow and Mc and self.expand == 'fly':      # pieces of whole columns: rows and codes computed now, used twice
                        g, H = self._g, self._home; cf = int(lay._COFF[n2]); step = max(1, self.buffer_entries//nrow)
                        for c0 in range(0, Mc, step):
                            mc = min(step, Mc-c0); cnt = nrow*mc; X = self._buf[0][:cnt]; Yc = Y[:cnt]; Pc, PCc = self._pbuf[0][:cnt], self._pbuf[1][:cnt]
                            self._kc(((cnt+255)//256,), (256,), (Pc, PCc, self._kW[n2], lay.g['COLS'][cf+c0:cf+c0+mc], np.int32(mc),
                                     np.int64(cnt), g['WTT'], g['SRC'], g['MCODE'], H.g['KEL'], H.g['COL'], H.g['STABN'], H.g['STROW'], H.g['STABL'],
                                     H.g['BASE'], H.g['MC'], g['OFFT'], self._kIDX, self._BITS, self._RANK, self._SB, self._XR, self._XS,
                                     np.int64(self._nx), lay.PARC, g['AN']))
                            self._ke(((cnt+255)//256,), (256,), (x, X, Pc, PCc, self._TE, np.int64(cnt), np.int64(dim), self._CJ))
                            self._pair_launch(b, n2, X, Yc, mc, cnt)
                            self._ks(((cnt+255)//256,), (256,), (Yc, y, Pc, PCc, self._TE, lay.CW[n2][c0:c0+mc], np.int32(mc), np.int64(cnt), np.int64(dim), self._CJ))
                        continue
                    if nrow and Mc:
                        b0 = int(lay._BASE[n2]); cnt = nrow*Mc; X = self._buf[0][:cnt]; Yc = Y[:cnt] if sc else Y[b0:b0+cnt]
                        self._ke(((cnt+255)//256,), (256,), (x, X, lay.P[b0:b0+cnt], lay.PC[b0:b0+cnt], self._TE, np.int64(cnt), np.int64(dim), self._CJ))
                        self._pair_launch(b, n2, X, Yc, Mc, cnt)
                        if sc:
                            self._ks(((cnt+255)//256,), (256,), (Yc, y, lay.P[b0:b0+cnt], lay.PC[b0:b0+cnt], self._TE, lay.CW[n2], np.int32(Mc),
                                     np.int64(cnt), np.int64(dim), self._CJ))
                if len(lay.F) > 1 and self._fold_fused:          # all tables in one pass (same bits)
                    key = tuple(f.data.ptr for f in lay.F) + tuple(f.data.ptr for f in lay.FC)
                    if getattr(lay, '_FPkey', None) != key:          # table pointers, rebuilt whenever the tables are
                        lay._FP = xp.asarray(np.array([f.data.ptr for f in lay.F], np.uint64))
                        lay._FCP = xp.asarray(np.array([f.data.ptr for f in lay.FC], np.uint64)); lay._FPkey = key
                    self._kfm(((dim+255)//256,), (256,), (Y, y, lay._FP, lay._FCP, np.int32(len(lay.F)), self._TF, np.int64(dim), self._CJ))
                else:
                    for F, FC in zip(lay.F, lay.FC):
                        self._kf(((dim+255)//256,), (256,), (Y, y, F, FC, self._TF, np.int64(dim), self._CJ))
                if self.fold == 'fly':
                    g, H = self._g, self._home
                    for par in lay.PAR:
                        self._kff(((dim+255)//256,), (256,), (Y, y, self._CE, self._SG, np.int64(dim), H.g['BASE'], H.g['MC'], g['WCAT'], g['WOFF'], H.g['COLS'],
                                  H.g['COFF'], g['WTT'], g['SRC'], lay.g['KEL'], lay.g['COL'], lay.g['BASE'], lay.g['MC'], g['OFFT'], self._kIDX, g['MCODE'],
                                  g['PH'], par, g['AN'], self._PH2))
            else:
                X = self._buf[0][:n]
                lib = self._clib; P_ = lambda a: a.ctypes.data_as(ctypes.c_void_p); I64 = ctypes.c_int64
                lib.expand(P_(x), P_(X), P_(lay.P), P_(lay.PC), P_(self._TE), I64(n), I64(dim), P_(self._CJ))
                for n2 in range(self.P2):
                    nrow, Mc = int(self._NROW[n2]), int(lay._Mc[n2])
                    if nrow and Mc:
                        b0 = int(lay._BASE[n2]); cnt = nrow*Mc; Xc, Yc = X[b0:b0+cnt], Y[b0:b0+cnt]
                        lib.pair(P_(Xc), P_(Yc), P_(self._kW[n2]), P_(self._kOFF[n2]), P_(self._kIDX), P_(b['MASK']), P_(b['JXY']), P_(b['JZ']),
                                 ctypes.c_int(b['nb']), I64(Mc), I64(nrow), ctypes.c_int(self.w), ctypes.c_double(b['dsum']))
                # one fold per table, as the native batch path does: a fused multi-table fold accumulates in a loop,
                # where GCC's Zen tuning keeps multiply and add apart, so its rounding differed from fold() by 1 ulp
                for F, FC in zip(lay.F, lay.FC):
                    lib.fold(P_(Y), P_(y), P_(F), P_(FC), P_(self._TF), I64(dim), P_(self._CJ))
        return y

    def _pair_kernel(self, nb, two=False):
        """The GPU pair kernel with the bond count of a bond set compiled in (loop unrolled), one column per thread or two
        (`two`); `pair_unroll=False`, or more than 64 bonds, gives the generic one-column kernel."""
        nb = int(nb)
        if not self.pair_unroll or nb > 64 or nb < 1:
            return self._kp
        k = self._kpn.get(nb)
        if k is None:
            mod = self.xp.RawModule(code=f'#define NBC {nb}\n' + self._cuda_src, options=('-std=c++17',))
            k = self._kpn[nb] = (mod.get_function('pair'), mod.get_function('pair2'))
        return k[1] if two else k[0]

    def _pair_launch(self, b, n2, X, Y, M, cnt):
        """H_q on the cnt = rows x M entries of class n2 (columns adjacent in memory): two columns per thread where M is even."""
        args = (X, Y, self._kW[n2], self._kOFF[n2], self._kIDX, b['MASK'], b['JXY'], b['JZ'], np.int32(b['nb']), np.int32(M),
                np.int64(cnt), np.int32(self.w), np.float64(b['dsum']))
        if self._has_diag:
            args += (b['DT'], np.int32(b['hl']))
        if self.pair_unroll and M % 2 == 0 and 1 <= int(b['nb']) <= 64:
            h = cnt // 2; self._pair_kernel(b['nb'], two=True)(((h+255)//256,), (256,), args)
        else:
            self._pair_kernel(b['nb'])(((cnt+255)//256,), (256,), args)

    def matvec(self, x, y, accumulate=False):
        """y (+)= H x."""
        return self._product(self._bs, x, y, accumulate)

    def _cw(self, lay):
        """Weights of the columns of a layout, class by class: 1 / (stabiliser of the spectator word in K)."""
        if not hasattr(lay, 'CW'):
            st = lay.STABN.astype(np.float64)
            lay.CW = [1.0/st[lay.COLS[int(lay._COFF[n2]):int(lay._COFF[n2+1])]] if int(lay._Mc[n2]) else None for n2 in range(self.P2)]
        return lay.CW

    def expectation(self, x, bs=None):
        """(<x|H|x>, <x|x>) with every sum in double precision and no second vector: the entries of the layouts are
        expanded from x in the kernel, and weight * Re(conj(X) (H_q X)) is summed over them (the scatter form of the fold
        read as a scalar product; nothing is rounded to the storage type on the way).  With single-precision vectors this is the energy to double precision: the Ritz value of a
        single-precision Lanczos run is good to about 1e-8, the quotient of its Ritz vector to 1e-12."""
        xp = self.xp; bs = self._bs if bs is None else bs; dim = self.dim; w = np.int32(self.w); assert x.dtype == self.dtype
        ch = 1 << 24; nrm = 0.0
        for a in range(0, dim, ch):
            v = x[a:a+ch].astype(self._adtype); nrm += float(xp.vdot(v, v).real)
        E = 0.0
        for q in sorted(bs):
            lay = self._layout(q); b = bs[q]; CW = self._cw(lay)
            if self.device != 'gpu':
                lib = self._clib; P_ = lambda a: a.ctypes.data_as(ctypes.c_void_p); I64 = ctypes.c_int64
                for n2 in range(self.P2):
                    nrow, Mc = int(self._NROW[n2]), int(lay._Mc[n2])
                    if nrow and Mc:
                        b0 = int(lay._BASE[n2]); cw = np.ascontiguousarray(CW[n2]); cnt = nrow*Mc
                        E += lib.pairdot(P_(x), P_(lay.P[b0:b0+cnt]), P_(lay.PC[b0:b0+cnt]), P_(self._TE), P_(self._CJ), I64(dim), P_(self._kW[n2]), P_(self._kOFF[n2]),
                                         P_(self._kIDX), P_(b['MASK']), P_(b['JXY']), P_(b['JZ']), P_(cw), ctypes.c_int(b['nb']), I64(Mc), I64(nrow),
                                         ctypes.c_int(self.w), ctypes.c_double(b['dsum']))
                continue
            for n2 in range(self.P2):
                nrow, Mc = int(self._NROW[n2]), int(lay._Mc[n2])
                if not (nrow and Mc):
                    continue
                fly = self.expand == 'fly'; step = max(1, self.buffer_entries//nrow) if fly else Mc; cf = int(lay._COFF[n2]); b0 = int(lay._BASE[n2])
                for c0 in range(0, Mc, step):
                    mc = min(step, Mc-c0); cnt = nrow*mc
                    yb = self._buf[1]; S = yb.view(np.float64) if (yb.nbytes % 8 == 0 and yb.nbytes >= 8*cnt) else xp.empty(cnt, np.float64)
                    if fly:
                        g, H = self._g, self._home; Pc, PCc = self._pbuf[0][:cnt], self._pbuf[1][:cnt]
                        self._kc(((cnt+255)//256,), (256,), (Pc, PCc, self._kW[n2], lay.g['COLS'][cf+c0:cf+c0+mc], np.int32(mc),
                                 np.int64(cnt), g['WTT'], g['SRC'], g['MCODE'], H.g['KEL'], H.g['COL'], H.g['STABN'], H.g['STROW'], H.g['STABL'],
                                 H.g['BASE'], H.g['MC'], g['OFFT'], self._kIDX, self._BITS, self._RANK, self._SB, self._XR, self._XS,
                                 np.int64(self._nx), lay.PARC, g['AN']))
                    else:
                        Pc, PCc = lay.P[b0:b0+cnt], lay.PC[b0:b0+cnt]
                    pd = (x, Pc, PCc, self._TE, self._CJ, np.int64(dim), S, self._kW[n2], self._kOFF[n2], self._kIDX, b['MASK'], b['JXY'],
                          b['JZ'], CW[n2][c0:c0+mc], np.int32(b['nb']), np.int32(mc), np.int64(cnt), w, np.float64(b['dsum']))
                    self._kpd(((cnt+255)//256,), (256,), pd + ((b['DT'], np.int32(b['hl'])) if self._has_diag else ()))
                    E += float(S[:cnt].sum()); del S
        return E, nrm

    def rayleigh(self, x):
        """<x|H|x> / <x|x>, summed in double precision (see expectation)."""
        E, nrm = self.expectation(x)
        return E/nrm

    def retune(self, model):
        """Change the couplings; the layouts and the conversion tables stay."""
        assert not np.any(model.h); self._bs = self._bondsets(model)              # zz tables kept if the kernels have them
        for q in sorted(self._bs):
            self._layout(q)
        return self

    def operator(self, op_model):
        """y (+)= O x for another model O on the same sites that is invariant under the group of this block."""
        assert not np.any(op_model.h); bs = self._bondsets(op_model)
        for q in sorted(bs):
            self._layout(q)
        return lambda x, y, accumulate=False: self._product(bs, x, y, accumulate)

    def batched(self, R):
        """Y (+)= H X, shape (dim, R), in this engine's compact basis.

        CPU: expand/fold each mapping once for all R columns; the compiled pair
        product streams the combined spectator/batch columns.  Two work buffers
        of R times the largest layout are allocated on first use and reused.
        R=1 dispatches to scalar matvec without additional layout work buffers.
        The returned callable exposes workspace_bytes (required bytes) and
        allocated_workspace_bytes; neither includes caller-owned X/Y or the
        engine's scalar buffers.  A retune can increase that requirement.

        Strided CPU arrays are copied through contiguous work arrays, and an
        overlapping input is copied before writing the output.  These extra
        transient copies are not included in workspace_bytes.  GPU keeps the
        existing repeated-scalar implementation.
        """
        from operator import index
        R = index(R)
        if R < 0:
            raise ValueError('layout engine: batch width must be nonnegative')
        if self.device == 'cpu' and not self.fp32 and not self.antiunitary and self.fold == 'table':
            return self._batched_cpu(R)
        xp = self.xp; tx = xp.empty(self.dim, self.dtype); ty = xp.empty(self.dim, self.dtype)

        def apply(X, Y, accumulate=False):
            assert X.shape == (self.dim, R)
            for r in range(R):
                tx[:] = X[:, r]; self.matvec(tx, ty)
                if accumulate:
                    Y[:, r] += ty
                else:
                    Y[:, r] = ty
            return Y
        return apply

    def _batched_cpu(self, R, scalar_one=True):
        """Compiled multivector path; scalar matvec and its buffers are unchanged."""
        lib = self._clib; ptr = lambda a: a.ctypes.data_as(ctypes.c_void_p); i64 = ctypes.c_int64
        itemsize = np.dtype(self.dtype).itemsize; buffers = [None, None]
        scalar = scalar_one and R == 1

        def required_entries():
            return R * max((self._tables(q).nexp for q in self._bs), default=0) if self.dim and not scalar else 0

        def apply(X, Y, accumulate=False):
            if X.shape != (self.dim, R) or Y.shape != (self.dim, R):
                raise ValueError(f'layout engine: batch arrays must have shape {(self.dim, R)}')
            if not Y.flags.writeable:
                raise ValueError('layout engine: batch output is read-only')
            # Match the old column copies' conversions without handing a
            # strided or incorrectly typed buffer to the C kernels.
            x = np.ascontiguousarray(X, dtype=self.dtype)
            y = Y if Y.flags.c_contiguous and Y.dtype == self.dtype else np.array(Y, dtype=self.dtype, order='C', copy=True)
            if np.may_share_memory(x, y):
                x = x.copy()
            if scalar:
                self.matvec(x.reshape(self.dim), y.reshape(self.dim), accumulate)
                if y is not Y:
                    Y[...] = y
                return Y
            if not accumulate:
                lib.fill0(ptr(y), i64(y.size))
            entries = required_entries()
            apply.workspace_bytes = 2 * entries * itemsize
            if self.dim and R:
                if buffers[0] is None or buffers[0].size < entries:
                    buffers[:] = [None, None]
                    buffers[:] = [np.empty(entries, self.dtype), np.empty(entries, self.dtype)]
                apply.allocated_workspace_bytes = sum(a.nbytes for a in buffers)
                for q in sorted(self._bs):
                    lay = self._layout(q); b = self._bs[q]; n = lay.nexp
                    xb, yb = buffers[0][:n*R], buffers[1][:n*R]
                    lib.expand_batch(ptr(x), ptr(xb), ptr(lay.P), ptr(lay.PC), ptr(self._TE), i64(n), i64(self.dim), i64(R))
                    for n2 in range(self.P2):
                        nrow, Mc = int(self._NROW[n2]), int(lay._Mc[n2])
                        if nrow and Mc:
                            b0 = int(lay._BASE[n2]) * R; cnt = nrow * Mc * R
                            xc, yc = xb[b0:b0+cnt], yb[b0:b0+cnt]
                            lib.pair(ptr(xc), ptr(yc), ptr(self._kW[n2]), ptr(self._kOFF[n2]), ptr(self._kIDX),
                                     ptr(b['MASK']), ptr(b['JXY']), ptr(b['JZ']), ctypes.c_int(b['nb']),
                                     i64(Mc*R), i64(nrow), ctypes.c_int(self.w), ctypes.c_double(b['dsum']))
                    for F, FC in zip(lay.F, lay.FC):
                        lib.fold_batch(ptr(yb), ptr(y), ptr(F), ptr(FC), ptr(self._TF), i64(self.dim), i64(R))
            if y is not Y:
                Y[...] = y
            return Y

        apply.backend = 'cpu_scalar_layout' if scalar else 'cpu_fused_layout'
        apply.workspace_bytes = 2 * required_entries() * itemsize
        apply.allocated_workspace_bytes = 0
        return apply

    def _relabel(self, model):
        return model                                             # no relabelling: edc.ed.scan reads the coupling table of the model itself

    def scan(self, models, tol=1e-12, warm=False, nev=1):
        """Ground energies along a list of models (retune between points); see edc.ed.sub.SubEngine.scan."""
        import edc.ed.sub as edc_sub
        return edc_sub.SubEngine.scan(self, models, tol=tol, warm=warm, nev=nev)

    def time_matvec(self, reps=3):
        from edc.hubbard.sym import _random_vector
        xp = self.xp; x = self.project(_random_vector(xp, self.dim, self.real, 0, self.fp32)); y = xp.empty_like(x); best = np.inf
        sync = (lambda: xp.cuda.Stream.null.synchronize()) if xp is not np else (lambda: None)
        for _ in range(reps+1):
            sync(); t = time.perf_counter(); self.matvec(x, y); sync(); best = min(best, time.perf_counter()-t)
        return best

    def ground_energy(self, tol=1e-12, maxit=1000, seed=42, nev=1, stable=3, v0=None, keep=False, rtol=None, etol=None):
        from edc.hubbard.sym import lanczos
        if self.antiunitary:                                     # the product is real-linear only: no dense matrix from unit vectors
            return lanczos(self, tol, maxit, seed, nev, stable, small=0, v0=v0, keep=keep, rtol=rtol, etol=etol)
        return lanczos(self, tol, maxit, seed, nev, stable, v0=v0, keep=keep, rtol=rtol, etol=etol)
